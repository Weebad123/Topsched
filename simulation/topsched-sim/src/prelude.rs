//! The names it takes to build, run, compare and study simulations,
//! for one glob import.
//!
//! ```
//! use topsched_sim::prelude::*;
//!
//! let scenario = Scenario::new(
//!     "small",
//!     Seed::new(7),
//!     600_000,
//!     ClusterSource::Preset(ClusterPreset::Tiny),
//!     WorkloadSource::Synthetic {
//!         dist: WorkloadDist::default(),
//!         arrivals: ArrivalPattern::Poisson { mean_gap_ms: 30_000 },
//!         count: Some(5),
//!     },
//! );
//! assert!(scenario.validate().is_ok());
//! // The runtime's prelude is here too.
//! assert_eq!(MemoryStore::default().current_revision(), Revision::ZERO);
//! ```
//!
//! # What belongs here
//!
//! A name belongs in the prelude if code that *uses* the simulation
//! layer writes it down:
//!
//! * to **build** a simulation: the [`Scenario`] and what it is made
//!   of — where its cluster, its tenancy, its workloads and its faults
//!   come from, how workloads arrive and how jobs behave — and the
//!   [`Seed`] all of it follows from;
//! * to **run** one: the [`Runner`], who may [watch](Observer) it, the
//!   [`SimResult`] with its [`Summary`], the [`SimReport`], and the
//!   [`SimError`] any of it fails with;
//! * to **watch** one: what an [`Observer`] is shown — every
//!   [`SimEvent`] and every [`Sample`] — and the [`EventLog`] a run
//!   leaves, [`Event`] by event;
//! * to **check** one: the [`InvariantSet`]s with their subjects
//!   ([`StateSubject`], [`StoreSubject`], [`TraceSubject`]) and
//!   [`Violation`]s, the [`Replayer`] and its [`ReplayFile`], and the
//!   property harness, [`PropertyRun`], that finds and
//!   [minimises](minimise) what fails;
//! * to **compare**: [`Comparison`], its [`Variant`]s and its
//!   [`ComparisonReport`], and [`Golden`] files;
//! * to **run many**: the [`Catalog`] of scenarios, with its [`Tag`]s
//!   and the [`Overrides`] a scenario is loaded with, a
//!   [`CatalogEntry`] of it, a [`Suite`] of [entries](SuiteEntry),
//!   [`run_suite`] and its [`SuiteResult`];
//! * to **gate** a change: the [`Baseline`], the [`Gate`] with its
//!   [`MetricSpec`]s and their [`Tolerance`]s, and the [`GateReport`];
//! * to **study**, with the feature `studies`: a `Grid` of `Axis`
//!   values to `Sweep` a scenario over, its `SweepReport` and the
//!   `XAxis` of its curves; and a `CapacityStudy` of a scenario
//!   against an `Slo`, with its `CapacityReport`. (They are not
//!   links: without the feature there is nothing to link to.)
//!
//! What is left out is one path away, in [`testkit`](crate::testkit),
//! [`simulator`](crate::simulator) and [`runtime`](crate::runtime):
//! the event queue, the world, the agents, the job model, the
//! generators' internals, the strategies and the fixtures.
//!
//! # Rules
//!
//! * **One glob, and only one**: the prelude of the runtime layer,
//!   which is itself a list kept by hand, and through it the prelude
//!   of the scheduling core. Everything else is listed by name, so the
//!   prelude changes only when someone changes this file on purpose.
//! * **No name is shadowed silently.** A name listed here that the
//!   runtime's prelude also has, for another thing, would win over the
//!   glob without a word. Such a name is given an alias with the
//!   prefix of the crate it comes from — `Sim…` for the simulator's,
//!   `Testkit…` for the testkit's — and the alias is written down in
//!   the table below. At present there is none: no name listed here
//!   is in the runtime's prelude. `tests/prelude_surface.rs` does not
//!   compile if one ever is.
//! * **Every name is in `tests/prelude_surface.rs`**, which names each
//!   one, so that taking one out or renaming it is a change made on
//!   purpose in two places.
//!
//! # Aliases
//!
//! | Alias | Stands for | Why |
//! | --- | --- | --- |
//! | (none) | | |
//!
//! # This crate's own names
//!
//! Those of the catalog, the suites and the gate — `Catalog`, `Suite`,
//! `SuiteResult`, `Baseline`, `Gate`, `GateReport` and the rest — are
//! here with any features. Those of the studies — `Sweep`, `Grid`,
//! `SweepReport`, `CapacityStudy`, `Slo`, `CapacityReport` and what
//! they are built with — are here with the feature `studies`, as their
//! modules are.

// The runtime layer and the scheduling core: IDs, times, workloads,
// queues, decisions, policies, the store and the engine. The one glob:
// that prelude is a list kept by hand.
pub use topsched_runtime::prelude::*;

// The testkit: seeds and randomness.
pub use topsched_testkit::seed::{ReproLine, Rng, Seed};

// The testkit: what workloads, faults and background jobs are drawn
// from.
pub use topsched_testkit::gen::{
    FaultEvent, FaultModel, FaultPlan, LogUniform, OccupancyPattern, SizeDist, WorkloadDist,
};

// The testkit: invariants, golden files and the property harness.
pub use topsched_testkit::golden::Golden;
pub use topsched_testkit::harness::{minimise, minimise_scenario, Failure, PropertyRun};
pub use topsched_testkit::invariants::{
    InvariantSet, Severity, StateSubject, StoreSubject, TraceSubject, Violation,
};

// The runtime's fixtures a scenario names: the cluster presets and
// the standard tenancy.
pub use topsched_runtime::testing::{ClusterPreset, TenancyPreset};

// The runtime's event log, which a run keeps: what happened, entry by
// entry.
pub use topsched_runtime::embedded::{Event, EventLog};

// The simulator: a scenario and what it is made of.
pub use topsched_simulator::scenario::{
    ArrivalPattern, ClusterSource, FaultSource, JobModelConfig, PolicySource, Scenario,
    TenancySource, WorkloadSource,
};

// The simulator: running, reporting, replaying and comparing.
pub use topsched_simulator::compare::{Comparison, ComparisonReport, Variant};
pub use topsched_simulator::events::SimEvent;
pub use topsched_simulator::metrics::{Sample, Summary};
pub use topsched_simulator::replay::{ReplayFile, Replayer};
pub use topsched_simulator::report::SimReport;
pub use topsched_simulator::runner::{Observer, Runner, SimResult};
pub use topsched_simulator::SimError;

// This crate: the catalog, the suites and the regression gate.
pub use crate::baseline::{Baseline, Gate, GateReport, MetricSpec, Tolerance};
pub use crate::catalog::{Catalog, CatalogEntry, Overrides, Tag};
pub use crate::suites::{run_suite, Suite, SuiteEntry, SuiteResult};

// Behind `studies`: the capacity studies and the sweeps.
#[cfg(feature = "studies")]
pub use crate::capacity::{CapacityReport, CapacityStudy, Slo};
#[cfg(feature = "studies")]
pub use crate::sweep::{Axis, Grid, Sweep, SweepReport, XAxis};
