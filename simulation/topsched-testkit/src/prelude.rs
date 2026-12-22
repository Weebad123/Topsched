//! What most tests use, in one import.
//!
//! ```
//! use topsched_testkit::prelude::*;
//!
//! let seed = Seed::new(7);
//! let (cluster, facts) = two_node_two_rail();
//! let snapshot = SnapshotFixture::new(cluster.clone()).build().unwrap();
//! let nobody = std::collections::BTreeMap::new();
//! let subject = StateSubject::new(&cluster, &snapshot, &nobody);
//! InvariantSet::<StateSubject<'_>>::standard().assert_ok(&subject);
//! assert_eq!(facts.gpus, 4);
//! # let _ = (seed, Rng::new(seed));
//! ```
//!
//! | From | Items |
//! | --- | --- |
//! | [`seed`](crate::seed) | [`Seed`], [`Rng`], [`ReproLine`], [`SEED_ENV`] |
//! | [`gen`] | [`GenConfig`], the cluster generators ([`random_spec`], [`irregular`], [`occupancy`], [`health_noise`]), the workload generators ([`generate`], [`WorkloadCtx`], [`WorkloadDist`], the adversarial sets) and the fault generators ([`generate_plan`], [`FaultModel`], [`FaultPlan`], [`FaultEvent`], [`expand`]) |
//! | [`fixtures`] | The five clusters, [`FixtureFacts`] and [`SnapshotFixture`] |
//! | [`invariants`](crate::invariants) | [`InvariantSet`], [`Invariant`], the subjects [`StateSubject`], [`StoreSubject`] and [`TraceSubject`], [`Violation`], [`Severity`], and the determinism checks |
//! | [`golden`](crate::golden) | [`Golden`], [`render_placement`], [`run_placement_goldens`] |
//! | [`harness`](crate::harness) | [`PropertyRun`], [`Failure`], [`minimise`], [`minimise_scenario`] |
//!
//! The strategies are not here: a test that uses proptest imports
//! [`strategies`](crate::strategies) by name.

pub use crate::fixtures::{
    self, degraded_link, dual_plane_small, one_nvl72_rack, oversubscribed_two_zone,
    two_node_two_rail, FixtureFacts, SnapshotFixture,
};
pub use crate::gen::{
    self, expand, fragmentation_trap, generate, generate_plan, health_noise, irregular, occupancy,
    quota_storm, random_spec, starvation_trap, Family, FaultEvent, FaultModel, FaultPlan,
    GenConfig, OccupancyPattern, ScaleBounds, WorkloadCtx, WorkloadDist,
};
pub use crate::golden::{render_placement, run_placement_goldens, Golden, GoldenScenario};
pub use crate::harness::{
    minimise, minimise_scenario, Failure, Minimised, MinimisedScenario, PropertyRun,
};
pub use crate::invariants::{
    assert_deterministic, assert_thread_independent, canonical_json, Invariant, InvariantSet,
    Severity, StateSubject, StoreSubject, TraceSubject, Violation,
};
pub use crate::seed::{ReproLine, Rng, Seed, SEED_ENV};
pub use crate::{Result as TestkitResult, TestkitError};
