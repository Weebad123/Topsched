//! The embedded runtime: store, engine and API inside one process.
//!
//! | Item | Feature | What it is |
//! | --- | --- | --- |
//! | [`SteppedRuntime`] | `embedded` | Store, engine and clock in one value, stepped by hand: deterministic and synchronous, without a thread or a socket. |
//! | [`EventLog`] | `embedded` | Everything that happened in a stepped runtime, as JSON lines that two equal runs write byte for byte the same. |
//! | [`LiveRuntime`] | `embedded` | The real thing on loopback sockets: an API server with its engine, on a store in memory or on disk. |
//! | [`AutoAgent`] | `embedded` or `testing` | A stand-in for the fabric controllers and node agents a real cluster has, so that what is placed also starts, runs and ends. |
//!
//! Which to use: the stepped runtime to test *what the scheduler
//! does*, exactly and repeatably; the live runtime to test *what a
//! client sees*, over real connections and with real time, crashes and
//! failovers.

pub mod agent;

#[cfg(feature = "embedded")]
pub mod live;
#[cfg(feature = "embedded")]
pub mod stepped;

pub use self::agent::{AgentBehaviour, AgentEvent, AgentStats, AutoAgent, DelayRange, SignalKind};
#[cfg(feature = "embedded")]
pub use self::live::{LiveClock, LiveConfig, LiveRuntime, LiveStore, WriteStats};
#[cfg(feature = "embedded")]
pub use self::stepped::{Entry, Event, EventLog, RunSummary, Sender, SteppedRuntime};

/// Why an embedded runtime could not be started or driven.
#[cfg(feature = "embedded")]
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EmbeddedError {
    /// The engine refused: a bootstrap, a submission, a step.
    #[error(transparent)]
    Engine(#[from] topsched_engine::EngineError),

    /// The API server could not be started.
    #[error(transparent)]
    Server(#[from] topsched_api::ServerError),

    /// The settings of the runtime cannot be used; says which and why.
    #[error("invalid configuration: {0}")]
    Config(String),

    /// The runtime's own client could not connect.
    #[cfg(feature = "client")]
    #[error(transparent)]
    Client(#[from] crate::client::ClientError),
}

/// The result of starting or driving an embedded runtime.
#[cfg(feature = "embedded")]
pub type Result<T> = core::result::Result<T, EmbeddedError>;
