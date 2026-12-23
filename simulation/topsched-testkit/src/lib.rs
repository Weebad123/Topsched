//! The shared testing toolkit of topsched.
//!
//! Everything above the runtime layer tests with the same tools: the
//! simulator, the benchmarks, the command-line tools and whatever is
//! integrated later. This crate is where those tools live.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`seed`] | Repeatable randomness: [`Seed`], which is printed with every failure and read back from the environment; [`Rng`], a generator with the draws tests need; and [`ReproLine`], the command that runs a failed test again. |
//! | [`strategies`] | [proptest](mod@proptest) strategies for the core's types: valid by construction, and shrinking toward small values. |
//! | [`gen`] | Generators that scale: clusters of a family and size, irregular fabrics, background occupancy, health noise, workload streams and adversarial sets, fault plans at measured rates. One root seed, a separate stream for each. |
//! | [`fixtures`] | Small clusters built by hand, with their GPU counts, distances and largest gangs known in advance; and a builder that puts a cluster into a known state through deltas. |
//! | [`golden`] | Golden files: text and canonical JSON held to a file, with a line diff where they differ; a readable map of a placement; and a catalogue of placements pinned that way. |
//! | [`invariants`] | What must always hold: invariants of a cluster's state, of the store and of a run's event log, each worked out from the raw facts; sets of them to check together; and checks that a function is deterministic. |
//!
//! | [`harness`] | [`PropertyRun`](harness::PropertyRun), which runs a property over many seeds and leaves a file and a command for each that fails; and delta debugging, which makes a failing list of events or workloads small. |
//! | [`prelude`] | What most tests use, in one import. |
//!
//! # Randomness that can be repeated
//!
//! Nothing in this crate reads a clock or the system's entropy. Every
//! random choice comes from a [`Seed`]: the same seed, the same
//! choices, on every run and every platform. A test takes its seed
//! from the environment if one is set there and from a default
//! otherwise, and prints it when it fails:
//!
//! ```
//! use topsched_testkit::{ReproLine, Rng, Seed};
//!
//! let seed = Seed::from_env_or(&["TOPSCHED_SEED"], Seed::new(42));
//! let mut rng = Rng::new(seed.derive("arrivals"));
//! let gpus = rng.range_inclusive(1, 64);
//! assert!((1..=64).contains(&gpus), "{}", ReproLine::new(seed, "arrivals", "my-crate"));
//! ```
//!
//! # Errors
//!
//! What can fail returns [`TestkitError`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms)]
#![warn(clippy::all)]

use thiserror::Error;

use topsched_model::error::ModelError;
use topsched_topology::TopologyError;

pub mod seed;
pub mod strategies;

pub mod fixtures;
pub mod gen;
pub mod golden;
pub mod harness;
pub mod invariants;

pub mod prelude;

pub use topsched_core;
pub use topsched_model;
pub use topsched_runtime;
pub use topsched_topology;

pub use crate::seed::{ReproLine, Rng, Seed};

/// The version of the testkit: the version of this crate, which it
/// shares with the workspace.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The examples of the README, compiled and run with the doc tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

/// Why the testkit could not do what it was asked.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum TestkitError {
    /// A generator was given parameters it cannot meet; says which and
    /// why. Nothing was generated.
    #[error("unsatisfiable: {0}")]
    Unsatisfiable(String),

    /// The model refused a value.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// A topology could not be built.
    #[error(transparent)]
    Topology(#[from] TopologyError),

    /// A file could not be read or written; says which and why.
    #[error("i/o: {0}")]
    Io(String),

    /// A golden file is missing, cannot be read, or differs from what
    /// was produced; says which and how.
    #[error("golden file: {0}")]
    Golden(String),
}

impl From<topsched_topology::LoadError> for TestkitError {
    /// A topology that cannot be built is [`TestkitError::Topology`];
    /// a specification that cannot be read, [`TestkitError::Unsatisfiable`].
    fn from(error: topsched_topology::LoadError) -> Self {
        match error {
            topsched_topology::LoadError::Topology(error) => Self::Topology(error),
            other => Self::Unsatisfiable(other.to_string()),
        }
    }
}

impl From<std::io::Error> for TestkitError {
    /// The error's text: an [`std::io::Error`] is neither `Clone` nor
    /// `Eq`, which a [`TestkitError`] is.
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

/// The result of a testkit operation.
pub type Result<T> = core::result::Result<T, TestkitError>;

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_core::topology::generators::{FatTreeParams, GeneratorSpec};

    #[test]
    fn errors_say_what_went_wrong() {
        let cases = [
            (
                TestkitError::Unsatisfiable("8 GPUs of 4 free".into()),
                "unsatisfiable: 8 GPUs of 4 free",
            ),
            (
                TestkitError::Io("cluster.json: not found".into()),
                "i/o: cluster.json: not found",
            ),
            (
                TestkitError::Golden("plan.json differs at line 3".into()),
                "golden file: plan.json differs at line 3",
            ),
        ];
        for (error, text) in cases {
            assert_eq!(error.to_string(), text);
        }
    }

    #[test]
    fn model_and_topology_errors_pass_through() {
        fn model() -> Result<()> {
            "Not A Name".parse::<topsched_model::ids::WorkloadId>()?;
            Ok(())
        }
        fn topology() -> Result<()> {
            let odd = GeneratorSpec::FatTree(FatTreeParams {
                k: 3,
                ..FatTreeParams::default()
            });
            topsched_topology::generators::generate(&odd)?;
            Ok(())
        }
        let model = model().unwrap_err();
        assert!(
            matches!(&model, TestkitError::Model(ModelError::InvalidId { .. })),
            "{model}"
        );
        // Transparent: the text is the model's own.
        let inner = "Not A Name"
            .parse::<topsched_model::ids::WorkloadId>()
            .unwrap_err();
        assert_eq!(model.to_string(), inner.to_string());
        let topology = topology().unwrap_err();
        assert!(matches!(topology, TestkitError::Topology(_)), "{topology}");
    }

    #[test]
    fn an_io_error_keeps_its_text() {
        let missing = std::fs::read("/nonexistent/topsched-testkit").unwrap_err();
        let text = missing.to_string();
        assert_eq!(TestkitError::from(missing), TestkitError::Io(text));
    }

    #[test]
    fn errors_are_send_sync_and_std_errors() {
        fn check<E: std::error::Error + Send + Sync + Clone + 'static>() {}
        check::<TestkitError>();
    }
}
