//! The types most code needs, for one glob import.
//!
//! ```
//! use topsched_runtime::prelude::*;
//!
//! let store = MemoryStore::default();
//! assert_eq!(store.current_revision(), Revision::ZERO);
//! let config = ApiConfig::default();
//! assert_eq!(config.engine, EngineConfig::default());
//! ```
//!
//! It is the prelude of the scheduling core, whole, and beside it:
//!
//! * of the **store**: the [`KvStore`] contract and its two backends'
//!   common ground, [`MemoryStore`], the keys and the transactions;
//! * of the **engine**: [`Engine`] and [`EngineHandle`], the step-driven
//!   [`EngineCore`], their settings and errors, the clocks, and what
//!   goes into a store before an engine runs on it and after;
//! * of the **wire format**: the generated package [`v1`] and
//!   [`ConvertError`];
//! * of the **API**: [`ApiServer`] and its settings, [`ApiError`], and
//!   who may call;
//! * with the `client` feature, the **client**:
//!   [`RuntimeClient`] and what it is configured with, returns and
//!   fails with.
//!
//! What is left out is one path away: [`store`](crate::store),
//! [`engine`](crate::engine), [`proto`](crate::proto),
//! [`api`](crate::api) and [`core`](crate::core).

// The scheduling core: IDs, times, workloads, queues, decisions,
// signals, notices, policies, clocks.
pub use topsched_engine::topsched_core::prelude::*;

// The store.
pub use topsched_store::{
    CasOutcome, Key, KeyKind, KvStore, MemoryStore, StoreError, TypedStore, Versioned,
};

// The engine.
pub use topsched_engine::{
    bootstrap, open_store, submit_workload, withdraw_workload, CollectingSink, Engine,
    EngineConfig, EngineCore, EngineError, EngineHandle, EngineStatus, MirrorView, NoticeId,
    NoticeSink, SharedClock, Shutdown, StepReport, SystemClock, WorkloadRecord, WorkloadStatus,
};

// The wire format.
pub use topsched_proto::{v1, ConvertError};

// The API.
pub use topsched_api::{
    ApiConfig, ApiError, ApiServer, ApiServerHandle, ApiState, AuthMode, ClusterStatus, Principal,
    Role, ServerError, TokenEntry, WorkloadPhase, WorkloadView,
};

// The client.
#[cfg(feature = "client")]
pub use crate::client::{
    ClientConfig, ClientError, ClientTls, DecisionFilter, DecisionItem, DecisionSubscription,
    Idempotency, NoticeItem, NoticeSubscription, Pages, RetryPolicy, RuntimeClient,
};
