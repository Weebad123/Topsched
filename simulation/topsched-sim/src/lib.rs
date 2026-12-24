//! The simulation layer of the topsched scheduler, behind one crate.
//!
//! The simulation layer runs the real scheduler — the engine of the
//! runtime layer, cycles, store and all — on a virtual clock, against
//! clusters, workloads, faults and node agents that are generated or
//! replayed, and checks what it does against invariants as it goes.
//! It is where a change of policy or of code is tried before it
//! reaches a cluster: one scenario and one seed give one run, event
//! for event, on every machine.
//!
//! # The layer
//!
//! | Crate | Here as | What it is |
//! | --- | --- | --- |
//! | `topsched-testkit` | [`testkit`] | The testing toolkit: seeds and repeatable randomness, generators of clusters, workloads and faults, fixtures, invariants, golden files and a property harness that minimises what fails. |
//! | `topsched-simulator` | [`simulator`] | The discrete-event simulator: scenarios, the world around the scheduler, the runner, reports, replay and the comparison of policies. |
//!
//! The dependency runs one way, testkit → simulator: the simulator is
//! built on the testkit, and the testkit knows nothing of the
//! simulator. Both stand on the runtime layer, which is here whole as
//! [`runtime`], and through it on the scheduling core,
//! [`runtime::core`]. [`MEMBER_CRATES`] names the two in that order.
//!
//! [`prelude`] has what it takes to build, run, compare and study
//! simulations, for one glob import.
//!
//! # Features
//!
//! | Feature | Default | What it adds |
//! | --- | --- | --- |
//! | `studies` | on | The modules `sweep` and `capacity`, and their names in the prelude: studies that run a scenario many times over. Without it the crate is the member crates, the catalog, the suites and the baselines. |
//!
//! # What this crate adds
//!
//! | Module | Feature | Contents |
//! | --- | --- | --- |
//! | [`catalog`] | | The scenarios bundled with the workspace, and those of a directory of one's own, by name, with their tags and costs, loaded with overrides. |
//! | [`suites`] | | Named sets of scenarios, each with its seeds, run together in parallel and summed up across the seeds: the smoke, regression, scale and adversarial suites, and suites written in TOML. |
//! | [`baseline`] | | The regression gate: a suite's medians kept as a baseline, and a later run held to them, metric by metric, within tolerances. |
//! | `sweep` | `studies` | One scenario run over a grid of its parameters — load, faults, cluster, background, policy, cycle interval — every cell with the same seeds, with the load each cell offers beside what was measured. |
//! | `capacity` | `studies` | What-if capacity planning against a service level: the highest load, the smallest cluster and the most faults at which it is still met, each answer with the evidence of every point that was run. |
//!
//! The rule for all of them is that they only *compose* the member crates: they
//! choose scenarios, run them with the simulator's runner and its
//! comparison, and put the results side by side. Nothing in this crate
//! simulates, schedules, generates or checks anything itself — what
//! would is a part of the simulator or the testkit, and belongs there.
//! The root of the crate and the prelude hold no logic at all: no
//! function, type or implementation, only re-exports, module
//! declarations and constants.
//!
//! # Reproducing a run
//!
//! Everything random in a run follows from the scenario's
//! [`Seed`](testkit::Seed), each kind of thing on a stream of its own,
//! and nothing in a run reads the wall clock. To have a run again:
//!
//! 1. Take the same scenario — the same file, or the same value built
//!    in code — with the same seed. A report prints the seed, the
//!    scenario's fingerprint, and the command that runs it again; a
//!    failing test of the testkit's harness prints a
//!    [`ReproLine`](testkit::ReproLine). Both set `TOPSCHED_SEED`,
//!    which takes the place of the seed written in a scenario file.
//! 2. Run it. The deterministic part of the report and the event log
//!    are the same, byte for byte.
//! 3. To be sure of it, or to find where a run that should be the
//!    same is not, keep the run's
//!    [`ReplayFile`](simulator::replay::ReplayFile) and have a
//!    [`Replayer`](simulator::replay::Replayer) verify it: it names
//!    the first event at which the two part.
//!
//! # Example
//!
//! Twenty small training jobs on the smallest cluster, sixteen GPUs,
//! for an hour, with nothing but the prelude:
//!
//! ```
//! use topsched_sim::prelude::*;
//!
//! # fn main() -> Result<(), SimError> {
//! // 1. The workloads: twenty training jobs of one or two GPUs that
//! //    run for one to five minutes, arriving as a Poisson process,
//! //    one a minute on average.
//! let workloads = WorkloadSource::Synthetic {
//!     dist: WorkloadDist {
//!         training_bp: 10_000,
//!         size: SizeDist::Pow2 { min_exp: 0, max_exp: 1, weights: vec![1, 1] },
//!         runtime_ms: LogUniform::new(60_000, 300_000),
//!         spares_bp: 0,
//!         ..WorkloadDist::default()
//!     },
//!     arrivals: ArrivalPattern::Poisson { mean_gap_ms: 60_000 },
//!     count: Some(20),
//! };
//!
//! // 2. The scenario: the tiny cluster, the standard tenancy, no
//! //    faults, a horizon of one hour.
//! let mut scenario = Scenario::new(
//!     "twenty-small-jobs",
//!     Seed::new(42),
//!     60 * 60 * 1_000,
//!     ClusterSource::Preset(ClusterPreset::Tiny),
//!     workloads,
//! );
//! scenario.tenancy = TenancySource::Preset(TenancyPreset::Standard);
//! scenario.faults = FaultSource::None;
//!
//! // 3. Run it.
//! let result: SimResult = Runner::new(scenario)?.run()?;
//!
//! // 4. No invariant was broken, and every job finished.
//! assert!(result.violations.is_empty());
//! let counters = &result.summary.counters;
//! assert_eq!((counters.submitted, counters.completed), (20, 20));
//! assert_eq!(result.outcomes.len(), 20);
//! assert!(result.outcomes.iter().all(|outcome| outcome.completed));
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

// Declared in dependency order, one per group so rustfmt leaves it alone.

/// The testing toolkit: seeds, generators, fixtures, invariants, golden files and the property harness.
pub use topsched_testkit as testkit;

/// The discrete-event simulator: scenarios, the world, the runner, reports, replay and comparison.
pub use topsched_simulator as simulator;

/// The runtime layer the simulation runs: store, engine and API, and through it the scheduling core.
pub use topsched_runtime as runtime;

pub mod prelude;

pub mod catalog;

pub mod suites;

pub mod baseline;

#[cfg(feature = "studies")]
pub mod sweep;

#[cfg(feature = "studies")]
pub mod capacity;

// The README's examples, compiled with the documentation's.
#[cfg(all(doctest, feature = "studies"))]
mod readme;

/// The version of the simulation layer: the version of this crate,
/// which every member crate shares through the workspace.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The package names of the member crates, in dependency order: the
/// simulator depends on the testkit.
pub const MEMBER_CRATES: [&str; 2] = ["topsched-testkit", "topsched-simulator"];
