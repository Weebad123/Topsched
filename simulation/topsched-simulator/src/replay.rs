//! Replay: a run written down so that it can be run again and held
//! against itself.
//!
//! A run of one scenario is the same run every time. A [`ReplayFile`]
//! is what it takes to check that: the scenario, with nothing left to
//! look up, and the [checkpoints](Checkpoint) of the run — every so
//! many events, the digest of what the event log gained since the
//! checkpoint before. A [`Replayer`] runs the scenario again and
//! compares.
//!
//! ```no_run
//! use topsched_simulator::replay::{ReplayFile, Replayer};
//! use topsched_simulator::runner::Runner;
//! use topsched_simulator::scenario::Scenario;
//!
//! let scenario = Scenario::load("scenarios/failure-heavy.yaml")?;
//! let result = Runner::new(scenario.clone())?.run()?;
//! let file = ReplayFile::new(&scenario, &result)?;
//! file.save("failure-heavy.replay.json")?;
//! // Later, elsewhere:
//! let file = ReplayFile::load("failure-heavy.replay.json")?;
//! Replayer::verify(&file)?;
//! # Ok::<(), topsched_simulator::SimError>(())
//! ```
//!
//! # The digest
//!
//! The digest of a stretch of the log is the FNV-1a hash, 64 bits, of
//! its entries' canonical JSON — compact, keys sorted — each followed
//! by a line feed: [`digest`]. It is over the entries of the
//! [`EventLog`]: the scheduler's submissions, signals, units, decisions
//! and notices, and the world's notes. A checkpoint is taken every
//! [`DEFAULT_CHECKPOINT_EVERY`] events of the simulation, or as often
//! as the [runner](crate::runner::Runner::checkpoint_every) is told,
//! and once more when the run ends.
//!
//! # Where two runs part
//!
//! [`Replayer::verify`] compares checkpoint by checkpoint and stops at
//! the first that differs. The digests say *that* the stretch between
//! two checkpoints — the window — differs, not *where*; to say where,
//! the replayer needs the entries the recorded run wrote in that
//! window, and it looks for them in two places:
//!
//! 1. **The recorded log**, if it is at hand: given to the replayer
//!    ([`Replayer::recorded_log`]), or found beside a replay file that
//!    was [loaded](ReplayFile::load) from a directory a report was
//!    [written to](crate::report::SimReport::write_all).
//! 2. **Another run of the window.** The scenario is run once more,
//!    plainly, as far as the window's end. If that run's digest is the
//!    recording's, its entries are the recording's. That is so when
//!    the replay that parted was given a fault of its own
//!    ([`Replayer::inject`]), and when a run is not the same every
//!    time, which is the bug this is for.
//!
//! With the recorded entries, the window is compared entry by entry,
//! and the [`SimError::Divergence`] says the first entry that differs:
//! its place in the log, the event of the replay that wrote it — its
//! `event_index`, counted from 0 — the time, and both entries. Without
//! them — the code has changed since the recording, and no log was
//! kept — it names the window: its first event, and the two digests.
//!
//! The event named is the replay's: the first event of the replay that
//! wrote something other than the recording has in that place. If the
//! replay wrote nothing there by the end of the window, it is the
//! window's last event.
//!
//! There is no going back to the start of a window: a world cannot be
//! copied, so every run starts at the beginning and is run as far as
//! it is needed.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use topsched_core::cycle::PolicySet;
use topsched_runtime::embedded::{Entry, EventLog};
use topsched_testkit::gen::FaultEvent;
use topsched_testkit::invariants::{canonical_json, Severity, Violation};
use topsched_testkit::Seed;

use crate::runner::{Runner, SimResult};
use crate::scenario::Scenario;
use crate::world::World;
use crate::{Result, SimError};

/// How many events lie between two checkpoints, unless the runner is
/// told otherwise.
pub const DEFAULT_CHECKPOINT_EVERY: u64 = 1_000;

/// The name of the file a report writes the event log to, and beside
/// which a replay file looks for it.
pub const EVENTS_FILE: &str = "events.jsonl";

/// A 64-bit number written as sixteen hexadecimal digits, `0x…`, as a
/// [`Seed`] is: JSON's own numbers do not all survive every reader.
pub(crate) mod hex64 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub(crate) fn text(value: u64) -> String {
        format!("{value:#018x}")
    }

    pub(crate) fn serialize<S: Serializer>(value: &u64, to: S) -> Result<S::Ok, S::Error> {
        to.serialize_str(&text(*value))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<u64, D::Error> {
        let text = String::deserialize(from)?;
        text.strip_prefix("0x")
            .and_then(|digits| u64::from_str_radix(digits, 16).ok())
            .ok_or_else(|| serde::de::Error::custom(format!("{text:?} is not 0x and hex digits")))
    }
}

/// FNV-1a, 64 bits, taken in piece by piece.
#[derive(Clone, Copy, Debug)]
struct Fnv(u64);

impl Fnv {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(Self::PRIME);
        }
    }
}

/// The digest of `entries`: the FNV-1a hash of the canonical JSON of
/// each, followed by a line feed. See the
/// [module documentation](self#the-digest).
///
/// ```
/// use topsched_simulator::replay::digest;
///
/// // Of nothing, it is the hash of nothing.
/// assert_eq!(digest(&[]), 0xcbf2_9ce4_8422_2325);
/// ```
#[must_use]
pub fn digest(entries: &[Entry]) -> u64 {
    let mut hash = Fnv::new();
    for entry in entries {
        hash.write(canonical_json(entry).as_bytes());
        hash.write(b"\n");
    }
    hash.0
}

/// The log at one point of a run: after `event_index` events, at
/// `time_ms`, the digest of what it gained since the checkpoint
/// before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    /// How many events had been carried out.
    pub event_index: u64,
    /// The time of the last of them, in milliseconds from the start.
    pub time_ms: u64,
    /// The [digest] of the entries of the log since the checkpoint
    /// before, or since the start.
    #[serde(with = "hex64")]
    pub digest: u64,
}

/// The versions of the crates a run was made with: the simulator's
/// own and those of the scheduler it ran.
#[must_use]
pub fn versions() -> BTreeMap<String, String> {
    [
        ("topsched-simulator", env!("CARGO_PKG_VERSION")),
        ("topsched-core", topsched_core::VERSION),
        ("topsched-runtime", topsched_runtime::VERSION),
        ("topsched-testkit", topsched_testkit::VERSION),
    ]
    .into_iter()
    .map(|(name, version)| (name.to_owned(), version.to_owned()))
    .collect()
}

/// A run, written down to be run again. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayFile {
    /// The scenario, [resolved](Scenario::resolved): everything it
    /// named in files is written out in it.
    pub scenario: Scenario,
    /// The seed of the run: the scenario's.
    pub seed: Seed,
    /// The fingerprint of [`scenario`](Self::scenario) as it is here.
    /// A file whose scenario has been changed since is refused.
    #[serde(with = "hex64")]
    pub scenario_fingerprint: u64,
    /// The versions of the crates the run was made with, by name.
    pub versions: BTreeMap<String, String>,
    /// The fingerprint of the policy the scheduler ran.
    #[serde(with = "hex64")]
    pub policy_fingerprint: u64,
    /// How many events lie between two checkpoints.
    pub checkpoint_every: u64,
    /// How many events the run carried out.
    pub event_count: u64,
    /// The checkpoints, in the order they were taken.
    pub checkpoints: Vec<Checkpoint>,
    /// The recorded event log, if it is at hand.
    #[serde(skip)]
    log: Option<EventLog>,
}

fn io_error(path: &Path, error: impl std::fmt::Display) -> SimError {
    SimError::Io(format!("{}: {error}", path.display()))
}

impl ReplayFile {
    /// What it takes to run `result`'s run again: `scenario`,
    /// [resolved](Scenario::resolved), and the run's checkpoints.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if `result` is not of `scenario` — the
    /// fingerprints differ — or its run
    /// [kept no checkpoints](Runner::checkpoint_every), and as
    /// [`Scenario::resolved`].
    pub fn new(scenario: &Scenario, result: &SimResult) -> Result<Self> {
        if result.checkpoint_every == 0 {
            return Err(SimError::scenario(
                "checkpoint_every",
                "the run kept no checkpoints: there is nothing to hold a replay against",
            ));
        }
        if scenario.fingerprint() != result.scenario_fingerprint {
            return Err(SimError::scenario(
                "",
                format!(
                    "the result is of a scenario with fingerprint {}, and this one has {}",
                    hex64::text(result.scenario_fingerprint),
                    hex64::text(scenario.fingerprint())
                ),
            ));
        }
        let resolved = scenario.resolved()?;
        Ok(Self {
            seed: resolved.seed,
            scenario_fingerprint: resolved.fingerprint(),
            scenario: resolved,
            versions: versions(),
            policy_fingerprint: result.policy_fingerprint,
            checkpoint_every: result.checkpoint_every,
            event_count: result.event_count,
            checkpoints: result.checkpoints.clone(),
            log: None,
        })
    }

    /// The file, with the event log the recorded run wrote: with it, a
    /// replay that parts from the recording can always say where.
    #[must_use]
    pub fn with_log(mut self, log: EventLog) -> Self {
        self.log = Some(log);
        self
    }

    /// The recorded event log, if it is at hand.
    #[must_use]
    pub fn log(&self) -> Option<&EventLog> {
        self.log.as_ref()
    }

    /// The file as JSON, indented.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut text = serde_json::to_string_pretty(self)
            .expect("a replay file is written as JSON without fail");
        text.push('\n');
        text
    }

    /// Reads a file back from its JSON.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the text is not a replay file, with
    /// the path of the field at fault.
    pub fn from_json(text: &str) -> Result<Self> {
        let mut from = serde_json::Deserializer::from_str(text);
        serde_path_to_error::deserialize(&mut from).map_err(|error| {
            let path = error.path().to_string();
            let path = if path == "." { String::new() } else { path };
            SimError::scenario(
                path,
                format!("not a replay file: {}", error.inner()),
            )
        })
    }

    /// Writes the file to `path`.
    ///
    /// # Errors
    ///
    /// [`SimError::Io`] if it cannot be written.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_json()).map_err(|error| io_error(path, error))
    }

    /// Reads the file at `path`, and the recorded event log if there is
    /// one beside it, in [`EVENTS_FILE`]: as there is in a directory a
    /// report was [written to](crate::report::SimReport::write_all).
    ///
    /// # Errors
    ///
    /// [`SimError::Io`] if a file cannot be read, or the log beside it
    /// is not an event log; [`SimError::Scenario`] as
    /// [`from_json`](Self::from_json).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|error| io_error(path, error))?;
        let mut file = Self::from_json(&text)?;
        let beside: PathBuf = path
            .parent()
            .map_or_else(PathBuf::new, Path::to_path_buf)
            .join(EVENTS_FILE);
        if beside.is_file() {
            let lines =
                std::fs::read_to_string(&beside).map_err(|error| io_error(&beside, error))?;
            let log = EventLog::from_json_lines(&lines).map_err(|why| io_error(&beside, why))?;
            file.log = Some(log);
        }
        Ok(file)
    }

    /// Checks that the file is one a replay can be held against: its
    /// scenario is the one it was recorded with and holds together,
    /// and the crates and the policy are those of the recording.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`], at the field of the file that is off:
    /// `scenario`, `seed`, `versions.<crate>`, `policy_fingerprint` or
    /// `checkpoint_every`.
    pub fn validate(&self) -> Result<()> {
        self.scenario
            .validate()
            .map_err(|error| error.at("scenario"))?;
        let fingerprint = self.scenario.fingerprint();
        if fingerprint != self.scenario_fingerprint {
            return Err(SimError::scenario(
                "scenario",
                format!(
                    "its fingerprint is {} and the run was recorded with {}: the scenario has \
                     been changed",
                    hex64::text(fingerprint),
                    hex64::text(self.scenario_fingerprint)
                ),
            ));
        }
        if self.seed != self.scenario.seed {
            return Err(SimError::scenario(
                "seed",
                format!(
                    "{} is not the scenario's seed, {}",
                    self.seed, self.scenario.seed
                ),
            ));
        }
        let ours = versions();
        for (name, recorded) in &self.versions {
            match ours.get(name) {
                Some(version) if version == recorded => {}
                Some(version) => {
                    return Err(SimError::scenario(
                        format!("versions.{name}"),
                        format!(
                            "the run was recorded with version {recorded}, and this is {version}"
                        ),
                    ));
                }
                None => {
                    return Err(SimError::scenario(
                        format!("versions.{name}"),
                        "this simulator is not built with such a crate",
                    ));
                }
            }
        }
        let policy = PolicySet::builtin(self.scenario.policy()?).fingerprint();
        if policy != self.policy_fingerprint {
            return Err(SimError::scenario(
                "policy_fingerprint",
                format!(
                    "the scenario's policy has fingerprint {} here and had {} when the run was \
                     recorded: policies are no longer read the same way",
                    hex64::text(policy),
                    hex64::text(self.policy_fingerprint)
                ),
            ));
        }
        if self.checkpoint_every == 0 {
            return Err(SimError::scenario(
                "checkpoint_every",
                "must be above zero",
            ));
        }
        Ok(())
    }
}

/// What a replay knows of one event of the window it is in.
#[derive(Clone, Copy, Debug)]
struct Wrote {
    /// The event, counted from 0.
    event: u64,
    time_ms: u64,
    /// How long the log was once the event was carried out.
    entries: usize,
}

/// Runs a recorded run again. See the [module documentation](self).
#[derive(Clone, Debug, Default)]
pub struct Replayer {
    injections: Vec<(u64, FaultEvent)>,
    log: Option<EventLog>,
}

/// An entry as a divergence shows it.
fn shown(entry: Option<&Entry>) -> String {
    entry.map_or_else(|| "nothing".to_owned(), canonical_json)
}

impl Replayer {
    /// A replayer that runs a recording as it was recorded.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The replayer, with a fault of its own: `fault` is carried out
    /// in the replay once `after_events` events have been, as
    /// [`Runner::inject`] does. The replay then parts from the
    /// recording there, and [`check`](Self::check) says where: for
    /// seeing what a failure at that moment would have changed, and
    /// for showing that the replayer finds it.
    #[must_use]
    pub fn inject(mut self, after_events: u64, fault: FaultEvent) -> Self {
        self.injections.push((after_events, fault));
        self
    }

    /// The replayer, with the event log the recorded run wrote, which
    /// is looked at before the one the [`ReplayFile`] has.
    #[must_use]
    pub fn recorded_log(mut self, log: EventLog) -> Self {
        self.log = Some(log);
        self
    }

    /// Runs `file`'s run again as it was recorded and compares it with
    /// the recording, checkpoint by checkpoint.
    ///
    /// # Errors
    ///
    /// [`SimError::Divergence`] at the first place the two differ: see
    /// [the module documentation](self#where-two-runs-part).
    /// [`SimError::Scenario`] if the file does not
    /// [validate](ReplayFile::validate); any other error as the
    /// [runner](Runner::run) has it.
    pub fn verify(file: &ReplayFile) -> Result<()> {
        Self::new().check(file)
    }

    /// As [`verify`](Self::verify), with what this replayer was given:
    /// its faults, and its recorded log.
    ///
    /// # Errors
    ///
    /// As [`verify`](Self::verify).
    pub fn check(&self, file: &ReplayFile) -> Result<()> {
        file.validate()?;
        let mut runner = self.runner(file, true)?;
        let mut window: Vec<Wrote> = Vec::new();
        // The checkpoints that agree, and how long the log was at the
        // last of them.
        let mut agreed = 0;
        let mut agreed_entries = 0;
        loop {
            let event = runner.events();
            let Some((time_ms, _)) = runner.advance()? else {
                break;
            };
            window.push(Wrote {
                event,
                time_ms,
                entries: runner.sync_log(),
            });
            if runner.checkpoints().len() > agreed {
                let got = runner.checkpoints()[agreed];
                if file.checkpoints.get(agreed) != Some(&got) {
                    let log = &runner.world().event_log;
                    return Err(self.parted(file, agreed, agreed_entries, got, log, &window));
                }
                agreed += 1;
                agreed_entries = runner.world().event_log.len();
                window.clear();
            }
        }
        // The end, and the checkpoint taken there.
        let result = runner.finish()?;
        if let Some(got) = result.checkpoints.get(agreed).copied() {
            if file.checkpoints.get(agreed) != Some(&got) {
                return Err(self.parted(
                    file,
                    agreed,
                    agreed_entries,
                    got,
                    &result.event_log,
                    &window,
                ));
            }
            agreed += 1;
        }
        if let Some(missed) = file.checkpoints.get(agreed) {
            return Err(SimError::Divergence {
                event_index: result.event_count,
                detail: format!(
                    "the replay stopped after {} events at {} ms, and the recording goes on to \
                     event {} at {} ms",
                    result.event_count, result.end_ms, missed.event_index, missed.time_ms
                ),
            });
        }
        Ok(())
    }

    /// A runner of `file`'s scenario, with this replayer's faults if
    /// `planted`.
    fn runner(&self, file: &ReplayFile, planted: bool) -> Result<Runner> {
        let mut runner =
            Runner::new(file.scenario.clone())?.checkpoint_every(file.checkpoint_every);
        if planted {
            for (after, fault) in &self.injections {
                runner = runner.inject(*after, fault.clone());
            }
        }
        Ok(runner)
    }

    /// What the recorded run wrote from entry `from` on, as far as it
    /// can be had: from the recorded log, or from a plain run of the
    /// scenario as far as checkpoint `index`, if that comes to the
    /// recording's digests.
    fn recorded(&self, file: &ReplayFile, index: usize, from: usize) -> Option<Vec<Entry>> {
        if let Some(log) = self.log.as_ref().or(file.log.as_ref()) {
            return Some(log.entries().get(from..).unwrap_or_default().to_vec());
        }
        file.checkpoints.get(index)?;
        let mut runner = self.runner(file, false).ok()?;
        while runner.checkpoints().len() <= index {
            if runner.advance().ok()?.is_none() {
                break;
            }
        }
        let (taken, log) = if runner.checkpoints().len() > index {
            (runner.checkpoints().to_vec(), runner.into_world().event_log)
        } else {
            // The window is the run's last: its checkpoint is taken as
            // the run is finished.
            let result = runner.finish().ok()?;
            (result.checkpoints, result.event_log)
        };
        if taken.get(..=index)? != file.checkpoints.get(..=index)? {
            return None;
        }
        Some(log.entries().get(from..).unwrap_or_default().to_vec())
    }

    /// The divergence at checkpoint `index`, where the replay has
    /// `got`: `log` is the replay's, `from` how many of its entries
    /// the checkpoints before cover, and `window` what the replay's
    /// events since then wrote.
    fn parted(
        &self,
        file: &ReplayFile,
        index: usize,
        from: usize,
        got: Checkpoint,
        log: &EventLog,
        window: &[Wrote],
    ) -> SimError {
        let first_event = window.first().map_or(got.event_index, |wrote| wrote.event);
        let want = file.checkpoints.get(index).copied();
        let replayed = log.entries().get(from..).unwrap_or_default();
        let Some(recorded) = self.recorded(file, index, from) else {
            let detail = match want {
                Some(want) => format!(
                    "in events {first_event} to {}, by {} ms, the log's digest is {} and the \
                     recording has {} by event {} at {} ms; the recorded event log is not at \
                     hand, and a plain run of the scenario does not come to the recording \
                     either, so which entry differs cannot be said",
                    got.event_index.saturating_sub(1),
                    got.time_ms,
                    hex64::text(got.digest),
                    hex64::text(want.digest),
                    want.event_index,
                    want.time_ms,
                ),
                None => format!(
                    "the recording ends after {} events, and the replay goes on: it is at \
                     event {} at {} ms",
                    file.event_count, got.event_index, got.time_ms
                ),
            };
            return SimError::Divergence {
                event_index: first_event,
                detail,
            };
        };

        // Entry by entry. Something differs, or the digests would not;
        // if every entry the replay wrote in the window is the
        // recording's, the recording has more, or the run ended
        // elsewhere.
        let place = (0..replayed.len().max(recorded.len()))
            .find(|&place| replayed.get(place) != recorded.get(place));
        let Some(place) = place else {
            let detail = match want {
                Some(want) => format!(
                    "the logs agree, entry for entry, and the checkpoints do not: the replay's \
                     is after {} events at {} ms, the recording's after {} at {} ms",
                    got.event_index, got.time_ms, want.event_index, want.time_ms
                ),
                None => format!(
                    "the recording ends after {} events, and the replay goes on to event {}",
                    file.event_count, got.event_index
                ),
            };
            return SimError::Divergence {
                event_index: got.event_index.saturating_sub(1),
                detail,
            };
        };
        let entry = from + place;
        // The event of the replay that wrote the entry in that place,
        // or the last of the window if none did.
        let wrote = window
            .iter()
            .find(|wrote| wrote.entries > entry)
            .or(window.last());
        let (event_index, time_ms) = wrote.map_or((first_event, got.time_ms), |wrote| {
            (wrote.event, wrote.time_ms)
        });
        SimError::Divergence {
            event_index,
            detail: format!(
                "at {time_ms} ms, entry {entry} of the event log: recorded {}, replayed {}",
                shown(recorded.get(place)),
                shown(replayed.get(place)),
            ),
        }
    }

    /// Runs `file`'s run again as far as `events` events, or as far as
    /// it goes, and returns the world as it then is.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the file does not
    /// [validate](ReplayFile::validate); any other error as the
    /// [runner](Runner::advance) has it.
    pub fn run_to(file: &ReplayFile, events: u64) -> Result<World> {
        file.validate()?;
        let mut runner = Self::new().runner(file, false)?;
        while runner.events() < events && runner.advance()?.is_some() {}
        Ok(runner.into_world())
    }

    /// Runs `file`'s run again until where `violation` was found, and
    /// returns the world as it was then, to be looked into: the
    /// invariant that found the violation finds it there again.
    ///
    /// A violation of the state or of the store says after how many
    /// events it was found, and the run is stopped after as many. One
    /// of liveness is found in the log once the run is over, and says
    /// the step of the engine it is about: the run is stopped once the
    /// engine has taken that step.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the violation does not say where it
    /// was found, or the file does not
    /// [validate](ReplayFile::validate); any other error as the
    /// [runner](Runner::advance) has it.
    pub fn reproduce_violation(file: &ReplayFile, violation: &Violation) -> Result<World> {
        let Some(at) = violation.at else {
            return Err(SimError::scenario(
                "",
                format!("the violation does not say where it was found: {violation}"),
            ));
        };
        if violation.severity != Severity::Liveness {
            return Self::run_to(file, at.step);
        }
        file.validate()?;
        let mut runner = Self::new().runner(file, false)?;
        while runner.world().runtime.steps() < at.step && runner.advance()?.is_some() {}
        Ok(runner.into_world())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::fnv1a;
    use topsched_core::model::ids::Timestamp;
    use topsched_runtime::embedded::Event;

    fn note(step: u64, at: u64, detail: &str) -> Entry {
        Entry {
            step,
            at: Timestamp::from_millis(at),
            event: Event::Note {
                code: "test".into(),
                detail: detail.into(),
            },
        }
    }

    #[test]
    fn the_digest_is_fnv1a_of_the_entries_canonical_json_line_by_line() {
        let entries = [note(1, 10, "a"), note(2, 20, "b"), note(2, 20, "c")];
        let mut text = String::new();
        for entry in &entries {
            text.push_str(&canonical_json(entry));
            text.push('\n');
        }
        assert_eq!(digest(&entries), fnv1a(text.as_bytes()));
        // Canonical: compact, keys in order.
        assert_eq!(
            canonical_json(&entries[0]),
            r#"{"at":10,"event":{"note":{"code":"test","detail":"a"}},"step":1}"#
        );
        // The order counts, and so does every entry.
        let swapped = [entries[1].clone(), entries[0].clone(), entries[2].clone()];
        assert_ne!(digest(&entries), digest(&swapped));
        assert_ne!(digest(&entries), digest(&entries[..2]));
        // Two stretches are not the stretch of both: a digest is of
        // its own window.
        assert_ne!(digest(&entries[..1]), digest(&entries[1..]));
    }

    #[test]
    fn a_checkpoint_is_written_with_its_digest_in_hex() {
        let checkpoint = Checkpoint {
            event_index: 1_000,
            time_ms: 61_250,
            digest: 0xfeed_face_cafe_beef,
        };
        let json = serde_json::to_string(&checkpoint).unwrap();
        assert_eq!(
            json,
            r#"{"event_index":1000,"time_ms":61250,"digest":"0xfeedfacecafebeef"}"#
        );
        assert_eq!(serde_json::from_str::<Checkpoint>(&json).unwrap(), checkpoint);
        // A digest above what a double holds comes back whole.
        let high = Checkpoint {
            digest: u64::MAX,
            ..checkpoint
        };
        let json = serde_json::to_string(&high).unwrap();
        assert_eq!(serde_json::from_str::<Checkpoint>(&json).unwrap(), high);
        for refused in [
            r#"{"event_index":1,"time_ms":1,"digest":12}"#,
            r#"{"event_index":1,"time_ms":1,"digest":"beef"}"#,
            r#"{"event_index":1,"time_ms":1,"digest":"0xzz"}"#,
            r#"{"event_index":1,"time_ms":1,"digest":"0x1","more":1}"#,
        ] {
            assert!(serde_json::from_str::<Checkpoint>(refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn the_versions_are_those_of_the_crates() {
        let versions = versions();
        assert_eq!(
            versions.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "topsched-core",
                "topsched-runtime",
                "topsched-simulator",
                "topsched-testkit"
            ]
        );
        assert_eq!(versions["topsched-simulator"], env!("CARGO_PKG_VERSION"));
        assert!(versions.values().all(|version| !version.is_empty()));
    }
}
