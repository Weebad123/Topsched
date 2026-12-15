//! The names a typical caller uses to set up and run a scheduling cycle.
//!
//! ```
//! use topsched_core::prelude::*;
//!
//! let id: WorkloadId = "train-llm".parse().unwrap();
//! assert_eq!(id.as_str(), "train-llm");
//! ```
//!
//! # What belongs here
//!
//! A name belongs in the prelude if code that *drives* the scheduler
//! writes it down: to describe a cluster, a tenant, a queue or a
//! workload; to build the inputs of a cycle; to run the cycle; and to
//! read and commit what it decided. That is the vocabulary of the model,
//! the topology and its generators' parameters, the snapshot and its
//! deltas, the configuration and error type of each layer, and the
//! cycle's inputs, outputs, policies and clocks.
//!
//! Internal helpers do not belong here: the indexes inside a snapshot,
//! the stages of the placement search, the planners behind admission,
//! the scratch buffers and the random number generators. They stay
//! reachable by their module paths, such as
//! `topsched_core::placement::search`, for the code that needs them.
//!
//! # Rules
//!
//! * **No glob re-exports.** Every item is listed by name, so the
//!   prelude changes only when someone changes this file on purpose,
//!   never because a member crate grew a new public item.
//! * **Exact names.** Every item keeps the name its own crate gives it.
//! * **Collisions get a crate-prefixed alias.** Were two crates to
//!   export one name, one of them would keep it and the other would be
//!   re-exported as `<Crate><Name>`, with the alias documented at the
//!   `use`. No two names listed here collide today, so the prelude
//!   has **no aliases**. The names the member crates do share,
//!   `FULL_SHARE_BP` (index, placement and admission, and not of one
//!   type) and the `Result` alias of the model, are left out on
//!   purpose: use `topsched_core::index::FULL_SHARE_BP` and its
//!   siblings by path.
//!
//! # Where a name differs from its crate's root
//!
//! Every requested name exists under exactly that name. A few are not
//! exported at the root of their crate, or by its own prelude, and are
//! taken from the module that defines them; each such `use` says so.

// ---------------------------------------------------------------------
// model
// ---------------------------------------------------------------------

// Every ID type: the eight numeric IDs and the seven validated names.
// `PriorityClassName` is the ID of a priority class; it is the one name
// ID that does not end in `Id`.
pub use topsched_model::ids::{
    AllocationId, DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, PriorityClassName, ProjectId,
    QueueId, RailId, ReservationId, SwitchId, TenantId, WorkloadId,
};

// Time and counters.
pub use topsched_model::ids::{Attempt, DurationMs, Epoch, Revision, Timestamp};

// GPUs. `GpuSelector` is defined in `constraints`, beside the
// constraints it is part of, not in `gpu`.
pub use topsched_model::constraints::GpuSelector;
pub use topsched_model::gpu::{GpuModel, GpuSlice, GpuSpec};

// Topology levels. The elements of a topology are reached through
// `topsched_core::model::topology`.
pub use topsched_model::topology::TopologyLevel;

// Workloads and their shape. `LifecyclePolicy` is defined in `workload`,
// not in `constraints`.
pub use topsched_model::shape::{Collective, CommProfile, ParallelDim, ParallelismShape};
pub use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};

// Constraints and preferences.
pub use topsched_model::constraints::{Constraints, PlacementBias, Preferences, SparePolicy};

// Tenancy.
pub use topsched_model::tenancy::{PriorityClass, Queue, Quota, Tenant};

// Allocations and reservations.
pub use topsched_model::allocation::{Allocation, AllocationState};
pub use topsched_model::reservation::{Reservation, ReservationState};

// Reasons.
pub use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};

// Health.
pub use topsched_model::health::{ComponentRef, HealthRecord, HealthState};

// The error type. The model's `Result` alias is not re-exported: it
// would shadow `std::result::Result` in every module that globs this
// prelude.
pub use topsched_model::error::ModelError;

// ---------------------------------------------------------------------
// topology
// ---------------------------------------------------------------------

pub use topsched_topology::{Topology, TopologyBuilder, TopologyError};

// The generators' parameters: one type per generator, the fabric
// settings they share, and the spec that names one of them. The
// generator functions themselves are called by path, for example
// `topsched_core::topology::generators::hgx_superpod::generate`.
pub use topsched_topology::generators::{
    DualPlaneParams, FabricParams, FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};

// ---------------------------------------------------------------------
// index
// ---------------------------------------------------------------------

pub use topsched_index::{ClusterSnapshot, Delta, DeltaBatch, DeltaError, IndexConfig, IndexError};

// ---------------------------------------------------------------------
// perfmodel
// ---------------------------------------------------------------------

pub use topsched_perfmodel::{PerfContext, PerfError, PerfParams, StepEstimate};

// ---------------------------------------------------------------------
// placement
// ---------------------------------------------------------------------

pub use topsched_placement::{
    Budget, GangPlacement, PlacementConfig, PlacementError, PlacementOutcome, Placer,
    ReplicaPlacer, Weights,
};

// ---------------------------------------------------------------------
// admission
// ---------------------------------------------------------------------

pub use topsched_admission::{
    AdmissionConfig, AdmissionError, PendingEntry, PriorityRegistry, QueueRegistry, QueueState,
    QuotaLedger, RunningEntry, UsageHistory,
};

// ---------------------------------------------------------------------
// cycle
// ---------------------------------------------------------------------

pub use topsched_cycle::{
    CarryState, Clock, CommitUnit, CycleError, CycleInputs, CycleOutput, DecisionKind,
    DecisionRecord, FixedClock, ManualClock, Notice, PolicyConfig, PolicyRegistry, PolicySet,
    QueueOp, Scheduler, Signal,
};

// `apply_queue_ops` is not exported at the root of `topsched-cycle`; it
// lives in its `decisions` module.
pub use topsched_cycle::decisions::apply_queue_ops;
