//! A discrete-event simulator of topsched.
//!
//! The simulator runs the real scheduler — the engine of
//! `topsched-runtime`, stepped through its embedded runtime — against a
//! cluster, workloads, faults and node agents that are simulated around
//! it; the cycles, the store and the engine are the code that runs in
//! production, and only the world outside them is modelled. Time is a
//! count of milliseconds since the start of a run, kept by a
//! [`VirtualClock`](events::VirtualClock) that the scheduler shares: it
//! moves from one event to the next, never by itself and never
//! backwards, and nothing in a run reads the wall clock. Events of one
//! millisecond are taken in the fixed order of their
//! [`EventClass`](events::EventClass) — faults and repairs first, then
//! job ends, checkpoints, agent signals, arrivals, engine wake-ups,
//! samples and the end — and within a class in the order they were
//! scheduled, so a job whose GPU fails in the millisecond it would have
//! finished is counted as failed. An event about a job carries the
//! job's generation, and one older than the job's current generation is
//! passed over, so that a restart never has to search the queue.
//! Everything random follows from the scenario's [`Seed`] through the
//! testkit's labelled streams, so that one scenario gives one run,
//! event for event, on every machine and with any number of threads. A
//! run is described by a [`Scenario`](scenario::Scenario) — cluster,
//! tenancy, policy, workloads, faults, agents and what to check — which
//! is validated, with the path of the field at fault, before anything
//! runs, and whose [fingerprint](scenario::Scenario::fingerprint) every
//! report and replay carries. For remediation the simulator is where a
//! fix is tried before it reaches a cluster: the failure an invariant
//! found is replayed and minimised, a change of policy is run against
//! the bundled scenarios in the workspace's `scenarios/` directory, and
//! two runs are compared. To reproduce a run, load the same scenario
//! file — its seed, or the one `TOPSCHED_SEED` puts in its place as a
//! testkit [`ReproLine`](topsched_testkit::ReproLine) does — and check
//! that its fingerprint is the one the report printed.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`events`] | What happens, when, and in which order: [`SimEvent`](events::SimEvent), [`EventQueue`](events::EventQueue) and the [`VirtualClock`](events::VirtualClock). |
//! | [`scenario`] | What a run is: the [`Scenario`](scenario::Scenario) file, read, checked and fingerprinted. |
//! | [`world`] | Everything a run holds — the scheduler, the clock, the queue, the jobs — and what it does when something happens. |
//! | [`agents`] | The fabric controller and the node agents: the signals an allocation's life is made of, each after its delay. |
//! | [`faults`] | What is down, counted so that overlapping faults heal right, and the [injector](faults::injector) that carries a fault plan out. |
//! | [`metrics`] | What a run is measured by: a histogram, the time of every GPU, samples, outcomes, counters and the summary. |
//! | [`runner`] | A scenario run from its start to its end: the [`Runner`](runner::Runner), who may [watch](runner::Observer) it, and the [`SimResult`](runner::SimResult). |
//! | [`mod@report`] | A run written down: [`SimReport`](report::SimReport), as JSON, Markdown and CSV. |
//! | [`replay`] | A run run again and held against itself: the [`ReplayFile`](replay::ReplayFile) and the [`Replayer`](replay::Replayer). |
//! | [`compare`] | Policies compared on the same days: [`Comparison`](compare::Comparison). |
//! | [`prelude`] | What most uses need, in one import. |
//! | [`workload`] | The workloads of a run: [traces](workload::traces) imported, [arrivals](workload::arrivals) generated, and how a [job](workload::jobs) progresses and accounts for the GPU time it holds. |
//!
//! # A run
//!
//! ```no_run
//! use topsched_simulator::prelude::*;
//!
//! let scenario = Scenario::load("scenarios/nvl72-mixed.yaml")?;
//! let result = Runner::new(scenario.clone())?.run()?;
//! SimReport::from(&result, &scenario).write_all("target/nvl72-mixed")?;
//! # Ok::<(), topsched_simulator::SimError>(())
//! ```
//!
//! The example `simulate` does that for a scenario file, with the seed
//! `TOPSCHED_SEED` names in place of the file's if it is set:
//!
//! ```text
//! cargo run --release -p topsched-simulator --example simulate -- scenarios/nvl72-mixed.yaml --out target/nvl72-mixed
//! ```
//!
//! # Errors
//!
//! What can fail returns [`SimError`]. An error about a scenario names
//! the field at fault by its dotted path, `workloads.synthetic.dist.queue_mix[2]`,
//! as `topsched-proto`'s conversion errors do.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use thiserror::Error;

use topsched_testkit::invariants::{report, Violation};
use topsched_testkit::TestkitError;

pub mod agents;
pub mod compare;
pub mod events;
pub mod faults;
pub mod metrics;
pub mod prelude;
pub mod replay;
pub mod report;
pub mod runner;
pub mod scenario;
pub mod workload;
pub mod world;

pub use topsched_core;
pub use topsched_runtime;
pub use topsched_testkit;
pub use topsched_testkit::Seed;

/// Why a simulation could not do what it was asked.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SimError {
    /// A scenario is malformed or does not hold together. `path` is
    /// the dotted path of the field at fault, such as
    /// `metrics.sample_every_ms`; empty for the scenario as a whole.
    #[error("scenario {}: {message}", shown(path))]
    Scenario {
        /// The field at fault.
        path: String,
        /// What is wrong with it.
        message: String,
    },

    /// A line of a workload trace cannot be read; says which and why.
    #[error("trace line {line}: {message}")]
    Trace {
        /// The line, counted from 1.
        line: u64,
        /// What is wrong with it.
        message: String,
    },

    /// The run itself went wrong: the embedded runtime refused
    /// something, or time was asked to go back.
    #[error("runtime: {0}")]
    Runtime(String),

    /// A generator or another tool of the testkit failed.
    #[error(transparent)]
    Testkit(#[from] TestkitError),

    /// A file could not be read or written; says which and why.
    #[error("i/o: {0}")]
    Io(String),

    /// The run broke an invariant, with every violation found.
    #[error("{}", report(.0))]
    InvariantViolated(Vec<Violation>),

    /// A replay did not do what the run it replays did.
    #[error("replay diverged at event {event_index}: {detail}")]
    Divergence {
        /// The event, counted from 0, at which the two runs parted.
        event_index: u64,
        /// How they differ.
        detail: String,
    },
}

/// `path`, or a word for the whole scenario if it is empty.
fn shown(path: &str) -> &str {
    if path.is_empty() {
        "<scenario>"
    } else {
        path
    }
}

/// `prefix` and `path` joined: `prefix.path`, `prefix[3]` for a path
/// that starts with an index, `prefix` alone for an empty path.
pub(crate) fn joined(prefix: &str, path: &str) -> String {
    if prefix.is_empty() {
        path.to_owned()
    } else if path.is_empty() {
        prefix.to_owned()
    } else if path.starts_with('[') {
        format!("{prefix}{path}")
    } else {
        format!("{prefix}.{path}")
    }
}

impl SimError {
    /// A scenario error at the field `path`.
    #[must_use]
    pub fn scenario(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Scenario {
            path: path.into(),
            message: message.into(),
        }
    }

    /// The same error, one level up, under the field `prefix`:
    /// `at("metrics")` makes `sample_every_ms` into
    /// `metrics.sample_every_ms`. Errors that are not about a scenario
    /// are left as they are.
    ///
    /// ```
    /// use topsched_simulator::SimError;
    ///
    /// let error = SimError::scenario("tp", "is zero")
    ///     .at_index("role_sets", 2)
    ///     .at("workload");
    /// assert_eq!(error.to_string(), "scenario workload.role_sets[2].tp: is zero");
    /// ```
    #[must_use]
    pub fn at(mut self, prefix: &str) -> Self {
        if let Self::Scenario { path, .. } = &mut self {
            *path = joined(prefix, path);
        }
        self
    }

    /// The same error, one level up, in entry `index` of the list
    /// `field`: `at_index("queue_mix", 2)` makes the path
    /// `queue_mix[2]`, and `name` into `queue_mix[2].name`.
    #[must_use]
    pub fn at_index(self, field: &str, index: usize) -> Self {
        self.at(&format!("{field}[{index}]"))
    }

    /// The field path of a scenario error; `None` for any other.
    #[must_use]
    pub fn path(&self) -> Option<&str> {
        match self {
            Self::Scenario { path, .. } => Some(path),
            _ => None,
        }
    }
}

impl From<std::io::Error> for SimError {
    /// The error's text: an [`std::io::Error`] is neither `Clone` nor
    /// `Eq`, which a [`SimError`] is.
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

/// The result of a simulator operation.
pub type Result<T> = core::result::Result<T, SimError>;

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_testkit::invariants::Severity;

    #[test]
    fn errors_say_what_went_wrong() {
        let cases = [
            (
                SimError::scenario("horizon_ms", "must be above zero"),
                "scenario horizon_ms: must be above zero",
            ),
            (
                SimError::scenario("", "is not YAML"),
                "scenario <scenario>: is not YAML",
            ),
            (
                SimError::Trace {
                    line: 12,
                    message: "no submit time".into(),
                },
                "trace line 12: no submit time",
            ),
            (
                SimError::Runtime("the inbox is full".into()),
                "runtime: the inbox is full",
            ),
            (
                SimError::Io("trace.jsonl: not found".into()),
                "i/o: trace.jsonl: not found",
            ),
            (
                SimError::Divergence {
                    event_index: 41,
                    detail: "a fault where an arrival was".into(),
                },
                "replay diverged at event 41: a fault where an arrival was",
            ),
            (
                SimError::Testkit(TestkitError::Unsatisfiable("no GPU".into())),
                "unsatisfiable: no GPU",
            ),
        ];
        for (error, text) in cases {
            assert_eq!(error.to_string(), text);
        }
        let violated = SimError::InvariantViolated(vec![Violation::new(
            "no_double_occupancy",
            Severity::Safety,
            "GPU 3 is held twice",
        )]);
        assert!(violated
            .to_string()
            .contains("[safety] no_double_occupancy: GPU 3 is held twice"));
    }

    #[test]
    fn paths_are_built_as_the_error_travels_up() {
        let error = SimError::scenario("mean_gap_ms", "must be above zero")
            .at("poisson")
            .at("arrivals")
            .at("synthetic")
            .at("workloads");
        assert_eq!(
            error.path(),
            Some("workloads.synthetic.arrivals.poisson.mean_gap_ms")
        );
        assert_eq!(
            SimError::scenario("", "unknown")
                .at_index("queue_mix", 2)
                .path(),
            Some("queue_mix[2]")
        );
        assert_eq!(
            SimError::scenario("[2]", "unknown").at("queue_mix").path(),
            Some("queue_mix[2]")
        );
        assert_eq!(SimError::scenario("x", "y").at("").path(), Some("x"));
        // Other errors have no path, and keep none.
        let other = SimError::Io("gone".into()).at("cluster");
        assert_eq!(other.path(), None);
        assert_eq!(other, SimError::Io("gone".into()));
    }

    #[test]
    fn errors_are_send_sync_and_std_errors() {
        fn check<E: std::error::Error + Send + Sync + Clone + 'static>() {}
        check::<SimError>();
    }
}
