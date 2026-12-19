//! The engine of the topsched scheduler: the runtime that runs it for
//! real.
//!
//! The scheduling core decides; it never reads a clock, a store or a
//! socket. The engine is what stands between the core and the world. It
//!
//! * mirrors the state of the store into the inputs of a cycle;
//! * holds a leader lease, so that only one scheduler commits;
//! * decides when a cycle runs;
//! * commits each `CommitUnit` as one fenced store transaction;
//! * takes in signals and sends out notices;
//! * reports metrics.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`config`] | [`EngineConfig`]: the settings of an engine, from TOML and the environment, and their validation. |
//! | [`clock`] | [`SystemClock`], the wall clock, beside the core's manual and fixed clocks. |
//! | [`telemetry`] | [`init_tracing`] and [`EngineMetrics`]: logs, traces and the Prometheus metrics. |
//! | [`shutdown`] | [`Shutdown`] and [`ShutdownPlan`]: stopping the engine's tasks, in order and within a grace period. |
//! | [`leader`] | [`Elector`]: the leader lease, the epoch of a term and the fence every commit carries. |
//! | [`snapshot_feed`] | [`Mirror`]: the copy of the store a cycle reads, loaded once and kept current by a watch. |
//! | [`triggers`] | [`TriggerPolicy`]: when a cycle runs. |
//! | [`commit`] | [`commit_cycle`]: each unit of a cycle's output as one fenced store transaction. |
//! | [`lifecycle_driver`] | [`SignalInbox`], [`NoticeSink`], [`submit_workload`] and [`bootstrap`]: signals in, notices out, workloads in. |
//! | [`engine`] | [`EngineCore`], the engine as a step-driven state machine, and [`Engine`], which runs it. |
//!
//! # Errors
//!
//! Everything fallible returns [`EngineError`]. Errors of the store and
//! of the cycle pass through unchanged, in [`EngineError::Store`] and
//! [`EngineError::Cycle`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use thiserror::Error;

pub use topsched_core;
pub use topsched_store;

use topsched_core::cycle::CycleError;
use topsched_store::StoreError;

pub mod clock;
pub mod config;
pub mod shutdown;
pub mod telemetry;

pub mod leader;
pub mod snapshot_feed;
pub mod triggers;

pub mod commit;
pub mod engine;
pub mod lifecycle_driver;

pub use crate::clock::{FixedClock, ManualClock, SharedClock, SystemClock};
pub use crate::commit::{build_txn, commit_cycle, CommitReport};
pub use crate::config::EngineConfig;
pub use crate::engine::{
    open_store, DecisionBroadcast, Engine, EngineCore, EngineEvents, EngineHandle, EngineStatus,
    MirrorView, StepReport,
};
pub use crate::leader::{reap, Elector, LeaderRecord, LeaderState};
pub use crate::lifecycle_driver::{
    bootstrap, submit_workload, withdraw_workload, BroadcastSink, CollectingSink, NoticeId,
    NoticeSink, SignalInbox,
};
pub use crate::shutdown::{install_signal_handlers, Shutdown, ShutdownPlan, ShutdownReport};
pub use crate::snapshot_feed::{Mirror, MirrorChange, MirrorFeed, WorkloadRecord, WorkloadStatus};
pub use crate::telemetry::{init_tracing, EngineMetrics, TelemetryGuard};
pub use crate::triggers::{TriggerPolicy, TriggerReason};

/// Why the engine refused something or could not go on.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum EngineError {
    /// The configuration is invalid; names the field and says why.
    #[error("invalid configuration: {0}")]
    Config(String),

    /// The store refused a request or could not answer it.
    #[error(transparent)]
    Store(#[from] StoreError),

    /// A cycle refused its inputs.
    #[error(transparent)]
    Cycle(#[from] CycleError),

    /// This engine does not hold the leader lease, so it may not commit.
    #[error("not the leader")]
    NotLeader,

    /// A commit was fenced off: the store has moved past the leader
    /// epoch the commit was made under, so another engine leads now.
    #[error("fenced: the leader epoch is no longer {expected_epoch}")]
    Fenced {
        /// The epoch the commit expected to find in the store.
        expected_epoch: u64,
    },

    /// The engine could not start; says what failed.
    #[error("bootstrap failed: {0}")]
    Bootstrap(String),

    /// The mirror of the store is broken or cannot follow it; says how.
    #[error("mirror failed: {0}")]
    Mirror(String),

    /// The engine is shutting down and takes no more work.
    #[error("the engine is shutting down")]
    Shutdown,

    /// A request was refused as it stands: a workload that does not
    /// fit the cluster's queues or is already there, a signal there is
    /// no room for. Says why. Nothing was changed.
    #[error("refused: {0}")]
    Refused(String),

    /// Logging, tracing or metrics could not be set up; says why.
    #[error("telemetry failed: {0}")]
    Telemetry(String),
}

/// The result of an engine operation.
pub type Result<T> = core::result::Result<T, EngineError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_say_what_went_wrong() {
        let cases = [
            (
                EngineError::Config("node_id: must not be empty".into()),
                "invalid configuration: node_id: must not be empty",
            ),
            (EngineError::NotLeader, "not the leader"),
            (
                EngineError::Fenced { expected_epoch: 7 },
                "fenced: the leader epoch is no longer 7",
            ),
            (
                EngineError::Bootstrap("no topology".into()),
                "bootstrap failed: no topology",
            ),
            (
                EngineError::Mirror("revision compacted".into()),
                "mirror failed: revision compacted",
            ),
            (EngineError::Shutdown, "the engine is shutting down"),
            (
                EngineError::Telemetry("already set".into()),
                "telemetry failed: already set",
            ),
        ];
        for (error, text) in cases {
            assert_eq!(error.to_string(), text);
        }
    }

    #[test]
    fn store_and_cycle_errors_pass_through() {
        fn store() -> Result<()> {
            Err(StoreError::KeyInvalid("empty".into()))?;
            Ok(())
        }
        fn cycle() -> Result<()> {
            Err(CycleError::UnknownPolicy("fast@2".into()))?;
            Ok(())
        }
        let store = store().unwrap_err();
        assert_eq!(
            store,
            EngineError::Store(StoreError::KeyInvalid("empty".into()))
        );
        assert_eq!(store.to_string(), "invalid key: empty");
        let cycle = cycle().unwrap_err();
        assert_eq!(
            cycle,
            EngineError::Cycle(CycleError::UnknownPolicy("fast@2".into()))
        );
        assert_eq!(cycle.to_string(), "unknown policy fast@2");
    }

    #[test]
    fn errors_are_send_sync_and_std_errors() {
        fn check<E: std::error::Error + Send + Sync + 'static>() {}
        check::<EngineError>();
    }
}
