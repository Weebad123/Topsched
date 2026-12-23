//! The runtime layer of the topsched scheduler, behind one crate.
//!
//! The scheduling core decides; the runtime layer runs it for real. It
//! is four crates, re-exported here whole, so that depending on
//! `topsched-runtime` is depending on all of them at versions that
//! belong together:
//!
//! | Crate | Here as | What it is |
//! | --- | --- | --- |
//! | `topsched-store` | [`store`] | The cluster state store: a versioned key-value store with transactions, watches and leases. |
//! | `topsched-engine` | [`engine`] | The engine: mirrors the store, holds the leader lease, runs cycles and commits what they decide. |
//! | `topsched-proto` | [`proto`] | The wire format: the gRPC API in protobuf, and its conversions to and from the core types. |
//! | `topsched-api` | [`api`] | The network front door: one service layer over gRPC and over REST with Server-Sent Events. |
//!
//! The scheduling core itself, which the engine re-exports, is here as
//! [`core`]. [`prelude`] has the types most code needs, for one glob
//! import.
//!
//! On top of them this crate adds what no runtime crate owns:
//!
//! | Module | Feature | Contents |
//! | --- | --- | --- |
//! | [`client`] | `client`, on by default | [`RuntimeClient`](client::RuntimeClient): a typed client of the gRPC API, in core types, with retries that are safe and streams that resume. |
//! | `embedded` | `embedded` | Store, engine and API in one process: `SteppedRuntime`, deterministic and stepped by hand, and `LiveRuntime`, with real servers on loopback sockets. Its `AutoAgent`, which stands in for the world outside the scheduler, is there with `testing` alone too. |
//! | `testing` | `testing` | Fixtures for tests of the runtime layer: clusters, tenants and seeded workloads. The feature brings `embedded` with it. |
//!
//! The feature `redb` lets an embedded runtime keep its state in a
//! redb database file.
//!
//! # Example
//!
//! The whole runtime in a few lines, without a socket or a wall clock:
//! a store in memory, bootstrapped with a cluster; an engine stepped by
//! hand on a clock the example moves; and a workload that is placed.
//!
//! ```
//! use std::collections::BTreeMap;
//! use std::sync::Arc;
//!
//! use topsched_runtime::core::model::constraints::{
//!     Constraints, GpuSelector, Preferences, SparePolicy,
//! };
//! use topsched_runtime::core::model::gpu::GpuModel;
//! use topsched_runtime::core::model::workload::{LifecyclePolicy, WorkloadKind};
//! use topsched_runtime::core::topology::generators::{GeneratorSpec, HgxSuperpodParams};
//! use topsched_runtime::core::topology::TopologySpec;
//! use topsched_runtime::prelude::*;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // 1. A store in memory.
//! let store = Arc::new(MemoryStore::default());
//!
//! // 2. A cluster in it: one scalable unit of an HGX SuperPOD, with one
//! //    tenant, one queue and one priority class.
//! let h100 = GpuModel::H100Sxm;
//! let quota = Quota::new(BTreeMap::from([(h100.clone(), 64)]), BTreeMap::from([(h100.clone(), 128)]))?;
//! bootstrap(
//!     &*store,
//!     &TopologySpec::Generated {
//!         generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
//!             num_sus: 1,
//!             ..HgxSuperpodParams::default()
//!         }),
//!     },
//!     &[Tenant { id: "acme".parse()?, display_name: "ACME".into() }],
//!     &[Queue::new(
//!         "training".parse()?,
//!         "acme".parse()?,
//!         "research".parse()?,
//!         1,
//!         quota,
//!         vec!["normal".parse()?],
//!         None,
//!     )?],
//!     &[PriorityClass { name: "normal".parse()?, value: 100, preemptible: true, can_preempt: false }],
//!     &PolicyConfig::default(),
//! )?;
//!
//! // 3. An engine on the store, and a clock for it that only moves
//! //    when it is told to.
//! let clock = ManualClock::new(Timestamp::from_millis(1_000_000));
//! let mut engine = EngineCore::open(
//!     EngineConfig::default(),
//!     store.clone(),
//!     Arc::new(CollectingSink::new()),
//! )?;
//!
//! // 4. A training workload of 16 GPUs: two workers of eight, tensor
//! //    parallel within a worker and data parallel across the two.
//! let shape = ParallelismShape::new(8, 1, 2, 1, 1)?;
//! let workload = Workload::new(
//!     "train-llm".parse()?,
//!     "acme".parse()?,
//!     "research".parse()?,
//!     "training".parse()?,
//!     "normal".parse()?,
//!     WorkloadKind::Training,
//!     vec![RoleSet::new("worker", 2, 8, Some(shape), None)?],
//!     Constraints::for_gpu(GpuSelector::Model(h100)),
//!     Preferences::default(),
//!     SparePolicy::NONE,
//!     LifecyclePolicy::default(),
//!     clock.now(),
//! )?;
//! let id = workload.id().clone();
//! submit_workload(&*store, engine.mirror(), workload, clock.now())?;
//!
//! // 5. Stepped until the workload is placed: the engine takes the
//! //    lead, sees the submission, and runs a cycle.
//! let mut placed = None;
//! for _ in 0..5 {
//!     engine.step(clock.now())?;
//!     if let Some(decision) = engine.explain(&id) {
//!         if decision.kind == DecisionKind::Placed {
//!             placed = Some(decision);
//!             break;
//!         }
//!     }
//!     clock.advance(DurationMs::from_millis(1_000));
//! }
//!
//! // 6. It was, on 16 GPUs. The engine's mirror trails the store by
//! //    a step, so one more step shows it the allocation it made.
//! let decision = placed.expect("the workload is placed within five steps");
//! assert_eq!(decision.workload.as_ref(), Some(&id));
//! engine.step(clock.now())?;
//! let allocation = engine
//!     .mirror()
//!     .snapshot
//!     .allocations()
//!     .values()
//!     .find(|allocation| allocation.workload() == &id)
//!     .expect("an allocation");
//! assert_eq!(allocation.ranks().len(), 16);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

pub use topsched_api;
pub use topsched_engine;
pub use topsched_proto;
pub use topsched_store;

pub use topsched_api as api;
pub use topsched_engine as engine;
pub use topsched_engine::topsched_core as core;
pub use topsched_proto as proto;
pub use topsched_store as store;

pub mod prelude;

/// The version of the runtime layer: the version of this crate, which
/// every member crate shares through the workspace.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(feature = "client")]
pub mod client;

// The agent in it is for `testing` alone too; the runtimes are not.
#[cfg(any(feature = "embedded", feature = "testing"))]
pub mod embedded;

#[cfg(feature = "testing")]
pub mod testing;
