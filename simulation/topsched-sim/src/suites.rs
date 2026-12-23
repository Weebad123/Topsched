//! Suites: named sets of scenarios that are run together, seed by
//! seed, and summed up per scenario.
//!
//! A [`Suite`] is a list of [entries](SuiteEntry), each a scenario of
//! the [catalog](crate::catalog), the seeds to run it with and the
//! [`Overrides`] to run it under. [`run_suite`] runs every pair of an
//! entry and a seed, in parallel, and gives a [`SuiteResult`]: every
//! run's [`SimResult`], and per entry every metric across its seeds —
//! the median, the least and the most, and the 10th and 90th
//! percentiles — with the violations of the invariants counted.
//!
//! # The built-in suites
//!
//! | Suite | Scenarios | Seeds | Horizon |
//! | --- | --- | --- | --- |
//! | [`smoke`](Suite::smoke) | every scenario tagged [`Smoke`](Tag::Smoke) | its own | one hour |
//! | [`regression`](Suite::regression) | every scenario tagged [`Regression`](Tag::Regression) | ten, from [`REGRESSION_ROOT`] by the scenario's name | six hours |
//! | [`scale`](Suite::scale) | `large-20k` | its own | its own: a day |
//! | [`adversarial`](Suite::adversarial) | every scenario tagged [`Adversarial`](Tag::Adversarial) | five, from [`ADVERSARIAL_ROOT`] by the scenario's name | six hours |
//!
//! A suite of one's own is written in TOML:
//!
//! ```
//! use topsched_sim::suites::Suite;
//!
//! let suite = Suite::from_toml_str(
//!     r#"
//! name = "nightly"
//!
//! [[entries]]
//! scenario = "quota-storm"
//! seeds = [1, 2, "0x00000000000000ff"]
//!
//! [[entries]]
//! scenario = "hgx-training-only"
//! seeds = [7]
//! overrides = { horizon_ms = 7200000, fault_multiplier_bp = 50000 }
//! "#,
//! )?;
//! assert_eq!(suite.entries.len(), 2);
//! assert_eq!(suite.runs(), 4);
//! # Ok::<(), topsched_sim::prelude::SimError>(())
//! ```
//!
//! # The numbers
//!
//! The metrics of a run are the simulator's
//! [`metrics_of`]: integers,
//! each in its unit. Across the seeds of an entry each is summed up by
//! *nearest rank*: of `n` values in order, the `p`th percentile is the
//! value at rank ⌈`p` × `n` / 100⌉, counted from one, and at least the
//! first. The median is the 50th percentile so taken — of an even
//! number, the lower of the two in the middle — and so, like every
//! other figure, a value that one of the runs had. A metric that a
//! run does not have, such as the waiting time of a class of which no
//! workload ran, is summed up over the runs that have it.
//!
//! # Order and threads
//!
//! The runs are listed entry by entry and, within an entry, seed by
//! seed, and handed to the threads in that order; each run is the
//! deterministic run of its scenario and its results are gathered by
//! their place in the list. Whatever the number of threads, the
//! [deterministic section](SuiteResult::deterministic_json) of the
//! result is the same, byte for byte.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use topsched_runtime::embedded::Event;
use topsched_simulator::compare::{metric_kind, metrics_of};
use topsched_simulator::replay::digest;
use topsched_simulator::runner::{in_order, Observer, PerfStats, Runner, SimResult};
use topsched_simulator::scenario::{fnv1a, Scenario};
use topsched_simulator::{Result, SimError};
use topsched_testkit::invariants::{canonical_json, Violation};
use topsched_testkit::Seed;

use crate::catalog::{Catalog, Overrides, Tag};

/// The root the regression suite's seeds are derived from: ten for
/// each scenario, by its name.
pub const REGRESSION_ROOT: Seed = Seed::new(0x7265_6772_6573_7331);

/// The root the adversarial suite's seeds are derived from: five for
/// each scenario, by its name.
pub const ADVERSARIAL_ROOT: Seed = Seed::new(0x6164_7665_7273_6531);

/// An hour, in milliseconds.
const HOUR_MS: u64 = 60 * 60 * 1_000;

/// A 64-bit fingerprint, written as sixteen hexadecimal digits,
/// `0x…`, as a [`Seed`] is: JSON's own numbers do not all survive
/// every reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fingerprint(pub u64);

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#018x}", self.0)
    }
}

impl Serialize for Fingerprint {
    fn serialize<S: serde::Serializer>(&self, to: S) -> core::result::Result<S::Ok, S::Error> {
        to.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Fingerprint {
    fn deserialize<D: serde::Deserializer<'de>>(from: D) -> core::result::Result<Self, D::Error> {
        let text = String::deserialize(from)?;
        text.strip_prefix("0x")
            .and_then(|digits| u64::from_str_radix(digits, 16).ok())
            .map(Self)
            .ok_or_else(|| serde::de::Error::custom(format!("{text:?} is not 0x and hex digits")))
    }
}

/// The FNV-1a fingerprint of a list of fingerprints, in its order.
fn combined(fingerprints: impl IntoIterator<Item = u64>) -> Fingerprint {
    let mut text = String::new();
    for fingerprint in fingerprints {
        let _ = writeln!(text, "{fingerprint:016x}");
    }
    Fingerprint(fnv1a(text.as_bytes()))
}

/// The seeds `count` of a suite derives from `root` for the scenario
/// `name`: `root.derive("<name>/<i>")` for `i` from 0.
#[must_use]
pub fn derived_seeds(root: Seed, name: &str, count: u32) -> Vec<Seed> {
    (0..count)
        .map(|index| root.derive(&format!("{name}/{index}")))
        .collect()
}

/// A scenario of a suite: the seeds it runs with and what is set over
/// it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuiteEntry {
    /// The scenario, by its name in the catalog.
    pub scenario: String,
    /// The seeds it runs with, one run each, in this order.
    pub seeds: Vec<Seed>,
    /// What is set over it. The seed of each run is set over these.
    #[serde(default, skip_serializing_if = "Overrides::is_empty")]
    pub overrides: Overrides,
}

/// A named set of scenarios that are run together. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Suite {
    /// What the suite is called.
    pub name: String,
    /// Its scenarios, in the order they are run and reported.
    pub entries: Vec<SuiteEntry>,
}

impl Suite {
    /// The names of the built-in suites.
    pub const BUILTIN: [&'static str; 4] = ["smoke", "regression", "scale", "adversarial"];

    /// The built-in suite `name`, made from `catalog`'s tags; `None`
    /// for a name that is none of [`BUILTIN`](Self::BUILTIN).
    ///
    /// # Errors
    ///
    /// As the suite's own function.
    pub fn builtin(name: &str, catalog: &Catalog) -> Result<Option<Self>> {
        Ok(Some(match name {
            "smoke" => Self::smoke(catalog)?,
            "regression" => Self::regression(catalog),
            "scale" => Self::scale(catalog)?,
            "adversarial" => Self::adversarial(catalog),
            _ => return Ok(None),
        }))
    }

    /// Every scenario tagged [`Smoke`](Tag::Smoke), with its own seed,
    /// for an hour.
    ///
    /// # Errors
    ///
    /// As [`Catalog::load`], if a scenario cannot be read for its seed.
    pub fn smoke(catalog: &Catalog) -> Result<Self> {
        let overrides = Overrides {
            horizon_ms: Some(HOUR_MS),
            ..Overrides::default()
        };
        let entries = catalog
            .list(Some(Tag::Smoke))
            .into_iter()
            .map(|entry| {
                let seed = catalog.load(&entry.name, &Overrides::default())?.seed;
                Ok(SuiteEntry {
                    scenario: entry.name.clone(),
                    seeds: vec![seed],
                    overrides: overrides.clone(),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            name: "smoke".into(),
            entries,
        })
    }

    /// Every scenario tagged [`Regression`](Tag::Regression), with ten
    /// seeds [derived](derived_seeds) from [`REGRESSION_ROOT`] by its
    /// name, for six hours.
    #[must_use]
    pub fn regression(catalog: &Catalog) -> Self {
        Self::tagged("regression", catalog, Tag::Regression, REGRESSION_ROOT, 10)
    }

    /// Every scenario tagged [`Adversarial`](Tag::Adversarial), with
    /// five seeds [derived](derived_seeds) from [`ADVERSARIAL_ROOT`] by
    /// its name, for six hours.
    #[must_use]
    pub fn adversarial(catalog: &Catalog) -> Self {
        Self::tagged(
            "adversarial",
            catalog,
            Tag::Adversarial,
            ADVERSARIAL_ROOT,
            5,
        )
    }

    fn tagged(name: &str, catalog: &Catalog, tag: Tag, root: Seed, seeds: u32) -> Self {
        let overrides = Overrides {
            horizon_ms: Some(6 * HOUR_MS),
            ..Overrides::default()
        };
        let entries = catalog
            .list(Some(tag))
            .into_iter()
            .map(|entry| SuiteEntry {
                scenario: entry.name.clone(),
                seeds: derived_seeds(root, &entry.name, seeds),
                overrides: overrides.clone(),
            })
            .collect();
        Self {
            name: name.into(),
            entries,
        }
    }

    /// `large-20k`, with its own seed, as it is written.
    ///
    /// # Errors
    ///
    /// As [`Catalog::load`], if the catalog has no `large-20k`.
    pub fn scale(catalog: &Catalog) -> Result<Self> {
        let seed = catalog.load("large-20k", &Overrides::default())?.seed;
        Ok(Self {
            name: "scale".into(),
            entries: vec![SuiteEntry {
                scenario: "large-20k".into(),
                seeds: vec![seed],
                overrides: Overrides::default(),
            }],
        })
    }

    /// A suite written in TOML: a `name`, and `[[entries]]` each with a
    /// `scenario`, its `seeds` — numbers, or `"0x…"` for seeds above
    /// what TOML's integers hold — and, if any, `overrides` with the
    /// fields of [`Overrides`]. It is [checked](Self::check) as it is
    /// read.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] with the path of the field at fault: what
    /// is not TOML, not a suite, or does not [check](Self::check).
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let suite: Self = toml::from_str(text).map_err(|error| {
            let at = error.span().map_or_else(String::new, |span| {
                let line = text[..span.start.min(text.len())].lines().count().max(1);
                format!(" (line {line})")
            });
            SimError::scenario("", format!("not a suite{at}: {}", error.message()))
        })?;
        suite.check()?;
        Ok(suite)
    }

    /// The suite as TOML, as [`from_toml_str`](Self::from_toml_str)
    /// reads it.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if it cannot be written: a seed or a
    /// number above what TOML holds.
    pub fn to_toml(&self) -> Result<String> {
        toml::to_string(self).map_err(|error| SimError::scenario("", error.to_string()))
    }

    /// Checks that the suite can be run as it is written, without a
    /// catalog: it has a name and an entry, no entry is without a seed
    /// or has one twice, and no scenario comes twice — an entry is
    /// reported by its scenario's name.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at the field at fault: `name`,
    /// `entries`, `entries[i].scenario` or `entries[i].seeds`.
    pub fn check(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(SimError::scenario("name", "a suite needs a name"));
        }
        if self.entries.is_empty() {
            return Err(SimError::scenario("entries", "a suite needs a scenario"));
        }
        let mut scenarios = BTreeSet::new();
        for (index, entry) in self.entries.iter().enumerate() {
            let at = |field: &str, message: String| {
                SimError::scenario(field, message).at_index("entries", index)
            };
            if !scenarios.insert(&entry.scenario) {
                return Err(at(
                    "scenario",
                    format!(
                        "scenario {:?} comes twice: to run it two ways, give the second a file \
                         of its own",
                        entry.scenario
                    ),
                ));
            }
            if entry.seeds.is_empty() {
                return Err(at("seeds", "an entry needs a seed".into()));
            }
            let distinct: BTreeSet<u64> = entry.seeds.iter().map(|seed| seed.get()).collect();
            if distinct.len() != entry.seeds.len() {
                return Err(at("seeds", "a seed comes twice".into()));
            }
        }
        Ok(())
    }

    /// How many runs the suite is: its entries' seeds.
    #[must_use]
    pub fn runs(&self) -> usize {
        self.entries.iter().map(|entry| entry.seeds.len()).sum()
    }

    /// The runs, as places in the list: entry by entry, and within an
    /// entry seed by seed. The order they are handed out in.
    #[must_use]
    pub fn jobs(&self) -> Vec<(usize, usize)> {
        self.entries
            .iter()
            .enumerate()
            .flat_map(|(entry, suite_entry)| {
                (0..suite_entry.seeds.len()).map(move |seed| (entry, seed))
            })
            .collect()
    }
}

/// A metric across the seeds of an entry, by nearest rank: see the
/// [module documentation](self#the-numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Spread {
    /// How many runs had the metric.
    pub count: u32,
    /// The median.
    pub median: i64,
    /// The least.
    pub min: i64,
    /// The most.
    pub max: i64,
    /// The 10th percentile.
    pub p10: i64,
    /// The 90th percentile.
    pub p90: i64,
}

impl Spread {
    /// The spread of `values`; `None` of none.
    ///
    /// ```
    /// use topsched_sim::suites::Spread;
    ///
    /// let spread = Spread::of(&[5, 1, 4, 2, 3, 10, 9, 8, 7, 6]).unwrap();
    /// // Of ten: the 1st, the 5th, the 9th and the 10th.
    /// assert_eq!((spread.p10, spread.median, spread.p90), (1, 5, 9));
    /// assert_eq!((spread.min, spread.max, spread.count), (1, 10, 10));
    /// ```
    #[must_use]
    pub fn of(values: &[i64]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let mut sorted = values.to_vec();
        sorted.sort_unstable();
        Some(Self {
            count: u32::try_from(sorted.len()).unwrap_or(u32::MAX),
            median: nearest_rank(&sorted, 50),
            min: sorted[0],
            max: sorted[sorted.len() - 1],
            p10: nearest_rank(&sorted, 10),
            p90: nearest_rank(&sorted, 90),
        })
    }
}

/// The `percent`th percentile of `sorted`, which is not empty, by
/// nearest rank.
fn nearest_rank(sorted: &[i64], percent: usize) -> i64 {
    let rank = (percent * sorted.len()).div_ceil(100).max(1);
    sorted[rank.min(sorted.len()) - 1]
}

/// One run of a suite, as its deterministic section has it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RunRecord {
    /// The seed it ran with.
    pub seed: Seed,
    /// The fingerprint of its scenario, overrides and seed set.
    pub scenario_fingerprint: Fingerprint,
    /// The fingerprint of the policy it ran.
    pub policy_fingerprint: Fingerprint,
    /// How many events it carried out.
    pub event_count: u64,
    /// When it stopped, in milliseconds from its start.
    pub end_ms: u64,
    /// The [`digest`] of its event log.
    pub log_digest: Fingerprint,
    /// Its metrics, by name.
    pub metrics: BTreeMap<String, i64>,
    /// What its invariants found.
    pub violations: Vec<Violation>,
}

/// An entry of a suite, summed up over its seeds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct EntryResult {
    /// The scenario.
    pub scenario: String,
    /// What was set over it.
    pub overrides: Overrides,
    /// Its runs, seed by seed.
    pub runs: Vec<RunRecord>,
    /// Every metric any run had, across the runs that had it.
    pub metrics: BTreeMap<String, Spread>,
    /// The violations its runs found, all seeds together.
    pub violations: u64,
}

impl EntryResult {
    /// The fingerprint of the entry: of the scenario fingerprints of
    /// its runs, in the order of its seeds. Another seed, another
    /// override, another scenario file gives another.
    #[must_use]
    pub fn fingerprint(&self) -> Fingerprint {
        combined(self.runs.iter().map(|run| run.scenario_fingerprint.0))
    }

    /// The fingerprint of the policy its runs ran, if they all ran one.
    #[must_use]
    pub fn policy_fingerprint(&self) -> Option<Fingerprint> {
        let first = self.runs.first()?.policy_fingerprint;
        self.runs
            .iter()
            .all(|run| run.policy_fingerprint == first)
            .then_some(first)
    }
}

/// How long a suite took. It differs from run to run, and nothing
/// compares it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SuitePerf {
    /// The whole suite, in milliseconds of wall time.
    pub wall_ms: u64,
    /// On how many threads.
    pub threads: usize,
    /// Each run's own, by its scenario and the place of its seed.
    pub runs: BTreeMap<String, Vec<PerfStats>>,
}

/// What a suite came to. See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct SuiteResult {
    /// The suite's name.
    pub suite: String,
    /// Every entry, summed up, in the suite's order.
    pub entries: Vec<EntryResult>,
    /// Every run whole, by the place of its entry and of its seed.
    pub results: BTreeMap<(usize, usize), SimResult>,
    /// How long it took. Not deterministic.
    pub perf: SuitePerf,
}

/// Something that watches the runs of a suite: called for each run, on
/// the thread that runs it, with the run's scenario and seed, for the
/// observer of that run.
pub type ObserverFactory = dyn Fn(&str, Seed) -> Box<dyn Observer> + Sync;

impl SuiteResult {
    /// The violations of every run, all entries together.
    #[must_use]
    pub fn violations(&self) -> u64 {
        self.entries.iter().map(|entry| entry.violations).sum()
    }

    /// The entry of `scenario`.
    #[must_use]
    pub fn entry(&self, scenario: &str) -> Option<&EntryResult> {
        self.entries.iter().find(|entry| entry.scenario == scenario)
    }

    /// The policy the suite ran: the fingerprint of the one every run
    /// ran, if they all ran one; otherwise the
    /// fingerprint of the entries' own, in their order — the policy of
    /// an entry whose runs differ in it taken as `0`.
    #[must_use]
    pub fn policy_fingerprint(&self) -> Fingerprint {
        let each: Vec<Option<Fingerprint>> = self
            .entries
            .iter()
            .map(EntryResult::policy_fingerprint)
            .collect();
        let distinct: BTreeSet<Option<Fingerprint>> = each.iter().copied().collect();
        match distinct.into_iter().collect::<Vec<_>>()[..] {
            [Some(only)] => only,
            _ => combined(each.into_iter().map(|policy| policy.map_or(0, |p| p.0))),
        }
    }

    fn deterministic(&self) -> Value {
        json!({
            "suite": self.suite,
            "runs": self.results.len(),
            "violations": self.violations(),
            "policy_fingerprint": self.policy_fingerprint(),
            "entries": self.entries.iter().map(|entry| json!({
                "entry": entry,
                "fingerprint": entry.fingerprint(),
            })).collect::<Vec<_>>(),
        })
    }

    /// What follows from the suite and the catalog alone, as canonical
    /// JSON — compact, keys sorted: every entry, its runs, their
    /// metrics and violations, and the spreads. The same, byte for
    /// byte, on any number of threads.
    #[must_use]
    pub fn deterministic_json(&self) -> String {
        canonical_json(&self.deterministic())
    }

    /// The result as canonical JSON, on one line: `deterministic`, as
    /// [`deterministic_json`](Self::deterministic_json), and `perf`,
    /// the wall-clock times of these runs.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut text = canonical_json(&json!({
            "deterministic": self.deterministic(),
            "perf": self.perf,
        }));
        text.push('\n');
        text
    }

    /// The result as Markdown: per entry its seeds, its violations and
    /// a table of every metric's median, least, 10th and 90th
    /// percentiles and most, each in its unit.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Suite: {}\n", self.suite);
        let _ = writeln!(
            out,
            "{} entries, {} runs, {} invariant violations. Policy `{}`.\n",
            self.entries.len(),
            self.results.len(),
            self.violations(),
            self.policy_fingerprint(),
        );
        for entry in &self.entries {
            let _ = writeln!(out, "## {}\n", entry.scenario);
            let seeds: Vec<String> = entry.runs.iter().map(|run| run.seed.to_string()).collect();
            let _ = writeln!(out, "Seeds: {}.", seeds.join(", "));
            if !entry.overrides.is_empty() {
                let overrides = serde_json::to_string(&entry.overrides).unwrap_or_default();
                let _ = writeln!(out, "Overrides: `{overrides}`.");
            }
            let _ = writeln!(
                out,
                "Fingerprint `{}`; {} invariant violations.\n",
                entry.fingerprint(),
                entry.violations
            );
            let _ = writeln!(
                out,
                "| Metric | Median | Min | p10 | p90 | Max | Runs |\n\
                 | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
            );
            for (name, spread) in &entry.metrics {
                let value = |v: i64| shown(name, v);
                let _ = writeln!(
                    out,
                    "| `{name}` | {} | {} | {} | {} | {} | {} |",
                    value(spread.median),
                    value(spread.min),
                    value(spread.p10),
                    value(spread.p90),
                    value(spread.max),
                    spread.count,
                );
            }
            let _ = writeln!(out);
        }
        let _ = writeln!(
            out,
            "Took {} s on {} thread(s): no part of the result.",
            topsched_simulator::report::fixed(self.perf.wall_ms, 3),
            self.perf.threads
        );
        out
    }
}

/// `value` of the metric `name`, in its unit: `7123` of
/// `utilisation_bp` is `71.23 %`.
#[must_use]
pub fn shown(name: &str, value: i64) -> String {
    metric_kind(name).1.value(value)
}

/// A difference of the metric `name`, in its unit, with its sign.
#[must_use]
pub fn shown_change(name: &str, change: i64) -> String {
    metric_kind(name).1.difference(change)
}

/// The record of one run.
fn record(result: &SimResult) -> RunRecord {
    RunRecord {
        seed: result.seed,
        scenario_fingerprint: Fingerprint(result.scenario_fingerprint),
        policy_fingerprint: Fingerprint(result.policy_fingerprint),
        event_count: result.event_count,
        end_ms: result.end_ms,
        log_digest: Fingerprint(digest(result.event_log.entries())),
        metrics: metrics_of(result),
        violations: result.violations.clone(),
    }
}

/// Runs every pair of an entry of `suite` and one of its seeds, on
/// `threads` threads — 0 is taken as 1 — each with an observer from
/// `observer_factory` if there is one, and sums them up. See the
/// [module documentation](self).
///
/// Every scenario is loaded, with its overrides and each seed, before
/// anything runs: a suite that names what the catalog does not have,
/// or sets what a scenario does not take, fails at once.
///
/// A violation of an invariant is no error: it is counted in the
/// result.
///
/// # Errors
///
/// [`SimError::Scenario`] if the suite does not [check](Suite::check)
/// or a scenario cannot be loaded, with `entries[i]` in front of its
/// path; and the error of the first run, in the order of
/// [`Suite::jobs`], that failed.
pub fn run_suite(
    suite: &Suite,
    catalog: &Catalog,
    threads: usize,
    observer_factory: Option<&ObserverFactory>,
) -> Result<SuiteResult> {
    suite.check()?;
    let begun = Instant::now();
    let jobs = suite.jobs();
    let mut scenarios: Vec<Scenario> = Vec::with_capacity(jobs.len());
    for &(entry, seed) in &jobs {
        let suite_entry = &suite.entries[entry];
        let overrides = suite_entry.overrides.with_seed(suite_entry.seeds[seed]);
        let scenario = catalog
            .load(&suite_entry.scenario, &overrides)
            .map_err(|error| error.at_index("entries", entry))?;
        scenarios.push(scenario);
    }

    let ran = run_scenarios(&scenarios, threads, observer_factory, true, |result| result)?;
    let threads = threads.clamp(1, jobs.len().max(1));
    let results: BTreeMap<(usize, usize), SimResult> = jobs.iter().copied().zip(ran).collect();

    let mut entries = Vec::with_capacity(suite.entries.len());
    let mut perf_runs = BTreeMap::new();
    for (index, suite_entry) in suite.entries.iter().enumerate() {
        let runs: Vec<&SimResult> = (0..suite_entry.seeds.len())
            .filter_map(|seed| results.get(&(index, seed)))
            .collect();
        let records: Vec<RunRecord> = runs.iter().map(|result| record(result)).collect();
        let mut values: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        for run in &records {
            for (name, value) in &run.metrics {
                values.entry(name.clone()).or_default().push(*value);
            }
        }
        let metrics = values
            .iter()
            .filter_map(|(name, values)| Some((name.clone(), Spread::of(values)?)))
            .collect();
        let violations = records.iter().map(|run| run.violations.len() as u64).sum();
        perf_runs.insert(
            suite_entry.scenario.clone(),
            runs.iter().map(|result| result.perf).collect(),
        );
        entries.push(EntryResult {
            scenario: suite_entry.scenario.clone(),
            overrides: suite_entry.overrides.clone(),
            runs: records,
            metrics,
            violations,
        });
    }
    Ok(SuiteResult {
        suite: suite.name.clone(),
        entries,
        results,
        perf: SuitePerf {
            wall_ms: u64::try_from(begun.elapsed().as_millis()).unwrap_or(u64::MAX),
            threads,
            runs: perf_runs,
        },
    })
}

/// Runs every one of `scenarios` to its end, on `threads` threads — 0
/// is taken as 1 — each with an observer from `observer_factory` if
/// there is one, and returns what `keep` makes of each result, in the
/// order of the scenarios. It is what [`run_suite`] runs its runs
/// with, and what the studies run theirs with.
///
/// The scenarios are handed out in their order by the simulator's
/// [`in_order`]; each run is the deterministic run of its scenario, so
/// what comes back is the same on any number of threads. `keep` is
/// called on the thread that ran the run: a caller that needs a few
/// numbers of each run keeps those, and the run's event log is given
/// up as soon as it is over. With `replayable` unset the runs keep no
/// checkpoints: no replay file can be made of them, and they are
/// spared the digests of their logs.
///
/// A violation of an invariant is no error: it is in the result.
///
/// # Errors
///
/// The error of the first run, in the order of the scenarios, that
/// failed: as [`Runner::run`].
pub fn run_scenarios<R: Send>(
    scenarios: &[Scenario],
    threads: usize,
    observer_factory: Option<&ObserverFactory>,
    replayable: bool,
    keep: impl Fn(SimResult) -> R + Sync,
) -> Result<Vec<R>> {
    in_order(scenarios, threads, |_, scenario| -> Result<R> {
        let mut runner = Runner::new(scenario.clone())?;
        if !replayable {
            runner = runner.checkpoint_every(0);
        }
        if let Some(factory) = observer_factory {
            runner = runner.observer(factory(&scenario.name, scenario.seed));
        }
        runner.run().map(&keep)
    })
    .into_iter()
    .collect()
}

/// The workloads a run handed in, from its log: for whoever wants to
/// see that two runs met the same day.
#[must_use]
pub fn submissions(result: &SimResult) -> Vec<(u64, String, u64)> {
    result
        .event_log
        .entries()
        .iter()
        .filter_map(|entry| match &entry.event {
            Event::Submission {
                workload,
                spec_hash,
                ..
            } => Some((entry.at.as_millis(), workload.to_string(), *spec_hash)),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_takes_a_value_that_is_there() {
        // One value is every percentile.
        assert_eq!(Spread::of(&[7]).unwrap().p10, 7);
        assert_eq!(Spread::of(&[7]).unwrap().p90, 7);
        assert_eq!(Spread::of(&[]), None);
        // Two: the lower is the 10th and the 50th, the higher the 90th.
        let two = Spread::of(&[9, 3]).unwrap();
        assert_eq!((two.p10, two.median, two.p90), (3, 3, 9));
        // Five: ranks 1, 3 and 5.
        let five = Spread::of(&[50, 10, 40, 20, 30]).unwrap();
        assert_eq!((five.p10, five.median, five.p90), (10, 30, 50));
        // Twenty: ranks 2, 10 and 18.
        let values: Vec<i64> = (1..=20).collect();
        let twenty = Spread::of(&values).unwrap();
        assert_eq!((twenty.p10, twenty.median, twenty.p90), (2, 10, 18));
        assert_eq!((twenty.min, twenty.max, twenty.count), (1, 20, 20));
        // Below zero, too.
        let negative = Spread::of(&[-5, 0, 5]).unwrap();
        assert_eq!((negative.min, negative.median, negative.max), (-5, 0, 5));
    }

    #[test]
    fn a_fingerprint_is_written_in_hex() {
        let print = Fingerprint(0xfeed);
        assert_eq!(print.to_string(), "0x000000000000feed");
        let json = serde_json::to_string(&print).unwrap();
        assert_eq!(json, "\"0x000000000000feed\"");
        assert_eq!(serde_json::from_str::<Fingerprint>(&json).unwrap(), print);
        assert!(serde_json::from_str::<Fingerprint>("12").is_err());
        assert!(serde_json::from_str::<Fingerprint>("\"feed\"").is_err());
        assert_ne!(combined([1, 2]), combined([2, 1]));
    }

    #[test]
    fn seeds_are_derived_by_name_and_place() {
        let seeds = derived_seeds(REGRESSION_ROOT, "quota-storm", 10);
        assert_eq!(seeds.len(), 10);
        let distinct: BTreeSet<u64> = seeds.iter().map(|seed| seed.get()).collect();
        assert_eq!(distinct.len(), 10);
        assert_eq!(seeds, derived_seeds(REGRESSION_ROOT, "quota-storm", 10));
        assert_ne!(
            seeds[0],
            derived_seeds(REGRESSION_ROOT, "starvation-trap", 1)[0]
        );
        assert_ne!(
            seeds[0],
            derived_seeds(ADVERSARIAL_ROOT, "quota-storm", 1)[0]
        );
        // A shorter list is the start of a longer one.
        assert_eq!(derived_seeds(REGRESSION_ROOT, "quota-storm", 3), seeds[..3]);
    }
}
