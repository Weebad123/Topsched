//! Domain model for the topsched scheduler.
//!
//! This crate defines the vocabulary every other topsched crate speaks:
//! what a cluster is made of, what users ask for, and what the scheduler
//! decided. It holds plain data only — no I/O, no clocks and no scheduling
//! logic — so that it can sit at the bottom of the dependency graph and be
//! used unchanged by the scheduler core, the runtime and the simulator.
//!
//! # Guarantees
//!
//! * **Valid by construction.** Types with rules keep their fields private
//!   and check the rules in `new` *and* during deserialization, so a value
//!   that exists is well formed. Types without rules are plain records with
//!   public fields.
//! * **Self-contained checks only.** Each type checks what it can know
//!   about itself. Rules that need a second object, such as "this GPU
//!   exists" or "this queue belongs to that tenant", belong to the crates
//!   that hold both.
//! * **Deterministic.** Collections are stored sorted, nothing depends on
//!   hash-map order or the wall clock, and arithmetic is checked rather
//!   than wrapping.
//! * **One error type.** Every fallible operation returns
//!   [`error::ModelError`].
//!
//! # Module map
//!
//! Modules are listed in dependency order; each uses only those above it.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`error`] | [`ModelError`](error::ModelError) and the crate's `Result` alias. |
//! | [`ids`] | Numeric IDs, validated name IDs, counters, `Timestamp` and `DurationMs`. |
//! | [`gpu`] | GPU models, per-device specifications and MIG slices. |
//! | [`health`] | Component health states and what they mean for placement. |
//! | [`topology`] | Topology levels, domains, GPUs, NICs, nodes, switches and links. |
//! | [`tenancy`] | Tenants, projects, queues, quotas and priority classes. |
//! | [`shape`] | Parallelism shapes and communication profiles. |
//! | [`constraints`] | Hard placement constraints, soft preferences and spare policy. |
//! | [`workload`] | Workloads, their role sets and lifecycle policy, and the spec hash. |
//! | [`reasons`] | Stable reason codes and the trail explaining a decision. |
//! | [`allocation`] | Allocations: rank-to-GPU assignments and their state machine. |
//! | [`reservation`] | Reservations of future capacity and backfill windows. |
//!
//! # Example
//!
//! ```
//! use topsched_model::constraints::{Constraints, GpuSelector, Preferences, SparePolicy};
//! use topsched_model::prelude::*;
//! use topsched_model::workload::{LifecyclePolicy, WorkloadKind};
//!
//! # fn main() -> Result<()> {
//! // Two workers of four GPUs each: tensor-parallel 4, data-parallel 2.
//! let shape = ParallelismShape::new(4, 1, 2, 1, 1)?;
//! let workers = RoleSet::new("worker", 2, 4, Some(shape), None)?;
//!
//! let workload = Workload::new(
//!     "train-llm".parse()?,
//!     "acme".parse()?,
//!     "research".parse()?,
//!     "gpu-queue".parse()?,
//!     "high".parse()?,
//!     WorkloadKind::Training,
//!     vec![workers],
//!     Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm)),
//!     Preferences::default(),
//!     SparePolicy::new(Some((1, 8)))?,
//!     LifecyclePolicy::default(),
//!     Timestamp::from_millis(1_765_152_000_000),
//! )?;
//!
//! assert_eq!(workload.total_gpus(), 8);
//! assert_eq!(workload.spares().spares_for(workload.total_gpus()), 1);
//!
//! // A shape that does not match the replica counts is rejected.
//! let wrong = ParallelismShape::new(4, 1, 4, 1, 1)?;
//! let workers = RoleSet::new("worker", 2, 4, Some(wrong), None)?;
//! assert!(matches!(
//!     workers.validate_for(WorkloadKind::Training),
//!     Err(ModelError::InvalidShape { .. })
//! ));
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

// Declared in dependency order, one per group so rustfmt leaves it alone.

pub mod error;

pub mod ids;

pub mod gpu;

pub mod health;

pub mod topology;

pub mod tenancy;

pub mod shape;

pub mod constraints;

pub mod workload;

pub mod reasons;

pub mod allocation;

pub mod reservation;

/// The types most code needs, for a single glob import.
///
/// ```
/// use topsched_model::prelude::*;
///
/// fn parse(name: &str) -> Result<WorkloadId> {
///     name.parse()
/// }
/// assert!(parse("train-1024").is_ok());
/// ```
///
/// The [`Result`](crate::error::Result) alias defaults its error to
/// [`ModelError`](crate::error::ModelError) but still accepts a second parameter, so it does not get
/// in the way of `Result<T, OtherError>`.
pub mod prelude {
    pub use crate::allocation::{Allocation, AllocationState};
    pub use crate::constraints::Constraints;
    pub use crate::error::{ModelError, Result};
    pub use crate::gpu::{GpuModel, GpuSpec};
    pub use crate::ids::{
        AllocationId, Attempt, DomainId, DurationMs, Epoch, GpuId, LinkId, NicId, NodeId, PlaneId,
        PriorityClassName, ProjectId, QueueId, RailId, ReservationId, Revision, SwitchId, TenantId,
        Timestamp, WorkloadId,
    };
    pub use crate::reasons::ReasonCode;
    pub use crate::reservation::Reservation;
    pub use crate::shape::ParallelismShape;
    pub use crate::topology::TopologyLevel;
    pub use crate::workload::{RoleSet, Workload};
}
