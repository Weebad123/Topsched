//! The core layer of the topsched scheduler, behind one crate.
//!
//! The core layer decides where GPU workloads run: it models a cluster
//! and the workloads submitted to it, indexes what is free, admits
//! waiting workloads within quota and fair share, places them on the
//! topology and hands the decisions back as units that commit whole or
//! not at all. This crate contains no scheduling logic of its own. It
//! re-exports the seven member crates under stable paths and offers a
//! curated [`prelude`], so that other code depends on `topsched-core`
//! alone.
//!
//! # Layer map
//!
//! | Path | Crate | Role |
//! | --- | --- | --- |
//! | [`model`] | `topsched-model` | The vocabulary: IDs, GPUs, workloads, tenancy, allocations, reservations, reasons and health. |
//! | [`topology`] | `topsched-topology` | The validated cluster graph, its builder, generators and loaders. |
//! | [`index`] | `topsched-index` | Incrementally maintained indexes over a topology, and the cluster snapshot built on them. |
//! | [`perfmodel`] | `topsched-perfmodel` | The estimate of a placement's communication time per training step. |
//! | [`placement`] | `topsched-placement` | The search for the GPUs, NICs, bandwidth and spares of a workload. |
//! | [`admission`] | `topsched-admission` | Queues, quota, fair share, ordering, reservations, backfill and preemption planning. |
//! | [`cycle`] | `topsched-cycle` | The scheduling cycle: its inputs, policies, decisions and the clock it is driven by. |
//!
//! # Dependency direction
//!
//! ```text
//! model → topology → index → perfmodel → placement → admission → cycle
//! ```
//!
//! A crate uses only crates to its left, never one to its right, and
//! this crate sits to the right of them all. [`MEMBER_CRATES`] lists the
//! members in this order.
//!
//! # Purity
//!
//! Every crate of the layer keeps these guarantees, and so does
//! everything reachable through this one:
//!
//! * **No I/O.** Nothing reads or writes files, sockets or the
//!   environment. Loaders take strings, not paths.
//! * **No async.** Every function runs to completion on the caller's
//!   thread; there is no runtime and nothing to await.
//! * **No clock.** Time is an input. A cycle is told `now`; the
//!   [`Clock`](cycle::Clock) trait is what the *driver* of a cycle reads
//!   it from, and the implementations here only hand back what they
//!   were given.
//! * **Deterministic.** The same inputs under the same policy give the
//!   same output on every run and every platform: collections are
//!   ordered, arithmetic is integer and checked, and random choices
//!   come from a seed in the inputs.
//!
//! # Example
//!
//! One cycle on an empty HGX pod: a 64-GPU training workload is taken in
//! and placed.
//!
//! ```
//! use std::collections::BTreeMap;
//! use std::sync::Arc;
//!
//! use topsched_core::prelude::*;
//! use topsched_core::topology::generators;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // 1. An HGX SuperPOD of one scalable unit: 32 nodes of 8 H100s.
//! let params = HgxSuperpodParams { num_sus: 1, ..HgxSuperpodParams::default() };
//! let topology: Arc<Topology> = Arc::new(generators::hgx_superpod::generate(&params)?);
//! assert_eq!(topology.gpu_count(), 256);
//!
//! // 2. A snapshot of the cluster with nothing on it.
//! let snapshot = ClusterSnapshot::empty(
//!     Arc::clone(&topology),
//!     Arc::new(IndexConfig::default()),
//!     Revision::new(1),
//! )?;
//!
//! // 3. One priority class, one tenant and one queue.
//! let class = PriorityClass {
//!     name: "normal".parse()?,
//!     value: 100,
//!     preemptible: true,
//!     can_preempt: false,
//! };
//! let tenant = Tenant { id: "acme".parse()?, display_name: "ACME".into() };
//! let all = BTreeMap::from([(GpuModel::H100Sxm, 256)]);
//! let queue = Queue::new(
//!     "training".parse()?,
//!     tenant.id.clone(),
//!     "research".parse()?,
//!     1,
//!     Quota::new(all.clone(), all)?,
//!     vec![class.name.clone()],
//!     None,
//! )?;
//! let priorities = PriorityRegistry::new(vec![class])?;
//! let queue_registry = QueueRegistry::new(vec![queue], vec![tenant])?;
//!
//! // 4. A 64-GPU training workload: eight data-parallel replicas of
//! //    eight tensor-parallel GPUs each.
//! let shape = ParallelismShape::new(8, 1, 8, 1, 1)?;
//! let workload = Workload::new(
//!     "train-llm".parse()?,
//!     "acme".parse()?,
//!     "research".parse()?,
//!     "training".parse()?,
//!     "normal".parse()?,
//!     WorkloadKind::Training,
//!     vec![RoleSet::new("worker", 8, 8, Some(shape), None)?],
//!     Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm)),
//!     Preferences::default(),
//!     SparePolicy::NONE,
//!     LifecyclePolicy::default(),
//!     Timestamp::from_millis(0),
//! )?;
//! assert_eq!(workload.total_gpus(), 64);
//!
//! // Submitting is handing the cycle the spec; the cycle queues it.
//! let clock = FixedClock(Timestamp::from_millis(60_000));
//! let inputs = CycleInputs {
//!     snapshot,
//!     workloads: BTreeMap::from([(workload.id().clone(), workload)]),
//!     queues: QueueState::new(),
//!     quota: QuotaLedger::new(&queue_registry),
//!     history: UsageHistory::new(&AdmissionConfig::default(), clock.now()),
//!     priorities,
//!     queue_registry,
//!     signals: Vec::new(),
//!     carry: CarryState::default(),
//!     now: clock.now(),
//!     epoch: Epoch::new(1),
//!     seed: 42,
//! };
//!
//! // 5. One cycle under the built-in policy.
//! let policies = PolicyRegistry::new(PolicySet::builtin(PolicyConfig::default()))?;
//! let mut scheduler = Scheduler::new(topology, policies, None)?;
//! let output: CycleOutput = scheduler.run(inputs)?;
//!
//! // 6. Exactly one decision places a workload.
//! let placed: Vec<&CommitUnit> = output
//!     .units
//!     .iter()
//!     .filter(|unit| unit.kind == DecisionKind::Placed)
//!     .collect();
//! assert_eq!(placed.len(), 1);
//! assert_eq!(placed[0].workload, Some("train-llm".parse()?));
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

// Declared in dependency order, one per group so rustfmt leaves it alone.

/// The domain model: IDs, GPUs, workloads, tenancy, allocations, reservations, reasons and health.
pub use topsched_model as model;

/// The cluster topology graph, with its builder, generators and loaders.
pub use topsched_topology as topology;

/// Incrementally maintained indexes over a topology, and the cluster snapshot.
pub use topsched_index as index;

/// The communication performance model that ranks candidate placements.
pub use topsched_perfmodel as perfmodel;

/// Placement: the search for the hardware a workload runs on.
pub use topsched_placement as placement;

/// Admission: queues, quota, fair share, reservations, backfill and preemption planning.
pub use topsched_admission as admission;

/// The scheduling cycle: inputs, policies, decisions and clocks.
pub use topsched_cycle as cycle;

pub mod prelude;

/// The version of the core layer: the version of this crate, which
/// every member crate shares through the workspace.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The package names of the member crates, in dependency order: each
/// depends only on those before it.
pub const MEMBER_CRATES: [&str; 7] = [
    "topsched-model",
    "topsched-topology",
    "topsched-index",
    "topsched-perfmodel",
    "topsched-placement",
    "topsched-admission",
    "topsched-cycle",
];
