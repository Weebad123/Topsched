//! Placement for the topsched scheduler.
//!
//! Placement turns a [`Workload`](topsched_model::workload::Workload) into
//! concrete hardware: which GPU every rank runs on, which NVLink
//! partitions and link bandwidth go with it, and which GPUs are held as
//! spares. This crate holds the vocabulary of that process and its first
//! stages.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`request`] | [`PlacementRequest`], [`GangRequest`] and [`plan_workload`]: what is to be placed. |
//! | [`shape_planner`] | [`PlacementPlan`]: group sizes, cut order and the levels worth searching. |
//! | [`filters`] | [`FilterSet`]: a request's hard constraints, compiled once and checked per GPU. |
//! | [`candidate`] | [`Candidate`], [`GangPlacement`], [`PlacementOutcome`] and the [`Overlay`] of tentative takes. |
//! | [`rank_map`] | [`Selection`] and [`map_ranks`]: a GPU and a NIC for every rank. |
//! | [`bandwidth`] | The link bandwidth a mapped role set must reserve. |
//! | [`spares`] | Choosing hot spares beside the ranks. |
//! | [`scoring`] | [`score`](scoring::score): how good a mapped candidate is, term by term. |
//! | [`search`] | [`Placer`]: the search for a whole gang, its [`Budget`] and its [`Meter`](search::budget::Meter). |
//! | [`fast_path`] | [`ReplicaPlacer`]: inference replicas, one NVLink domain each. |
//!
//! # From a request to a candidate
//!
//! ```text
//! plan_workload ─► PlacementRequest ─► shape_planner::plan ─► PlacementPlan
//!                        │                                        │
//!                 FilterSet::compile              rank_map::min_cut::split
//!                        │                                        │
//!                        └────────► rank_map::map_ranks ◄─── Selection
//!                                          │
//!                    ┌─────────────────────┼─────────────────────┐
//!          bandwidth::reservations   spares::choose        scoring::score
//!                    └─────────────────────┼─────────────────────┘
//!                                    Candidate::new
//! ```
//!
//! None of these steps changes the snapshot or the overlay. The caller
//! takes the GPUs and bandwidth of the candidate it keeps.
//!
//! [`search::descent::search_role`] runs these steps for one role set,
//! choosing the selections itself; [`Placer::place_gang`] runs it for
//! every role set of a gang, and [`ReplicaPlacer::place_replicas`] places
//! the replicas of an inference workload without a search.
//!
//! # Errors and outcomes
//!
//! A job that cannot be placed is not an error. It is
//! [`PlacementOutcome::Pending`], with a
//! [`ReasonTrail`](topsched_model::reasons::ReasonTrail) saying why, and
//! the functions that can find a job unplaceable return a [`ReasonCode`]
//! or a [`Reason`]. [`PlacementError`] is for requests that are malformed
//! and for bugs in the caller.
//!
//! Some functions here can only return a [`Reason`]. When one of them is
//! handed input that breaks its contract, it says so in a reason whose
//! detail starts with [`MALFORMED_INPUT`], rather than panicking in the
//! middle of a scheduling cycle.
//!
//! # Foreign IDs
//!
//! As in [`topsched_topology`] and [`topsched_index`], plain queries panic
//! when given an ID that is not from the topology they work on.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use serde::{Deserialize, Serialize};
use thiserror::Error;
use topsched_model::error::ModelError;
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::topology::TopologyLevel;

pub mod request;

pub mod candidate;

pub mod shape_planner;

pub mod filters;

pub mod bandwidth;

pub mod spares;

pub mod fast_path;

pub mod search;

pub mod scoring;

pub mod rank_map;

pub use topsched_index;
pub use topsched_model;
pub use topsched_perfmodel;
pub use topsched_topology;

pub use crate::candidate::{
    Candidate, GangPlacement, Overlay, PlacementOutcome, RankSlot, ScoreBreakdown,
};
pub use crate::fast_path::{ReplicaPlacer, Slot, SlotTable};
pub use crate::filters::FilterSet;
pub use crate::rank_map::{map_ranks, MapScratch, Selection, SelectionPart};
pub use crate::request::{plan_workload, GangRequest, PlacementRequest, WorkloadPlan};
pub use crate::scoring::weights::{ScoreTerm, Weights};
pub use crate::search::beam::Beam;
pub use crate::search::budget::Budget;
pub use crate::search::descent::search_role;
pub use crate::search::Placer;
pub use crate::shape_planner::PlacementPlan;

/// One hundred percent, in basis points.
pub const FULL_SHARE_BP: u32 = 10_000;

/// A malformed request or a bug in the caller.
///
/// An unplaceable job is not an error; see the
/// [crate documentation](crate#errors-and-outcomes).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PlacementError {
    /// The request, its workload or the configuration is malformed; says
    /// what and why.
    #[error("invalid placement request: {0}")]
    InvalidRequest(String),

    /// A role was named that the gang does not have.
    #[error("unknown role {0:?}")]
    UnknownRole(String),

    /// A model value was invalid.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// An intermediate value did not fit its integer type.
    #[error("arithmetic overflow while computing {0}")]
    Overflow(&'static str),
}

/// Settings of the placer.
///
/// Deserialization fills in missing fields from [`Default`]. The fields
/// are public, so a value built or changed by hand should be checked with
/// [`validate`](Self::validate).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlacementConfig {
    /// The share of a group's traffic assumed to cross between domains
    /// when bandwidth is reserved for it, in basis points. At most
    /// 10 000. Default 5 000.
    pub cross_domain_share_bp: u32,
    /// Whether GPUs whose health makes them
    /// [`Avoid`](topsched_model::health::Placeability::Avoid) may be used.
    /// Excluded GPUs are never used. Default true.
    pub allow_avoid_gpus: bool,
    /// The widest level a placement may span. Default
    /// [`TopologyLevel::Site`]: the whole cluster.
    pub max_scope_level: TopologyLevel,
}

impl Default for PlacementConfig {
    fn default() -> Self {
        Self {
            cross_domain_share_bp: 5_000,
            allow_avoid_gpus: true,
            max_scope_level: TopologyLevel::Site,
        }
    }
}

impl PlacementConfig {
    /// Checks that `cross_domain_share_bp` is at most 10 000 and that
    /// `max_scope_level` is a level domains exist at, which
    /// [`TopologyLevel::Gpu`] is not.
    ///
    /// # Errors
    ///
    /// Returns [`PlacementError::InvalidRequest`] naming the field.
    pub fn validate(&self) -> Result<(), PlacementError> {
        if self.cross_domain_share_bp > FULL_SHARE_BP {
            return Err(PlacementError::InvalidRequest(format!(
                "cross_domain_share_bp must be at most {FULL_SHARE_BP} basis points, got {}",
                self.cross_domain_share_bp
            )));
        }
        if self.max_scope_level == TopologyLevel::Gpu {
            return Err(PlacementError::InvalidRequest(
                "max_scope_level must be a domain level, not gpu".to_owned(),
            ));
        }
        Ok(())
    }
}

/// The detail of every [`Reason`] that reports a bug in the caller rather
/// than an unplaceable job starts with this.
pub const MALFORMED_INPUT: &str = "malformed input";

/// The reason a function that can only return a [`Reason`] gives for
/// input that breaks its contract: `CONSTRAINT_UNSATISFIABLE`, with a
/// detail that starts with [`MALFORMED_INPUT`] and says what is wrong.
pub(crate) fn malformed(what: impl AsRef<str>) -> Reason {
    Reason::new(ReasonCode::ConstraintUnsatisfiable)
        .with_detail(format!("{MALFORMED_INPUT}: {}", what.as_ref()))
}

/// A fixed-size set of small integers, one bit each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
    /// A set that can hold `0..len`, with every bit equal to `value`.
    pub(crate) fn new(len: usize, value: bool) -> Self {
        let mut words = vec![if value { u64::MAX } else { 0 }; len.div_ceil(64)];
        // Keep the bits past `len` clear, so equal sets compare equal.
        if value && !len.is_multiple_of(64) {
            if let Some(last) = words.last_mut() {
                *last = (1u64 << (len % 64)) - 1;
            }
        }
        Self { words, len }
    }

    /// How many integers the set can hold.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Whether `index` is in the set. Panics if it is out of range.
    #[track_caller]
    pub(crate) fn get(&self, index: u32) -> bool {
        self.check(index);
        self.words[index as usize / 64] & (1u64 << (index % 64)) != 0
    }

    /// Adds `index`. Panics if it is out of range.
    #[track_caller]
    pub(crate) fn set(&mut self, index: u32) {
        self.check(index);
        self.words[index as usize / 64] |= 1u64 << (index % 64);
    }

    /// Removes `index`. Panics if it is out of range.
    #[track_caller]
    pub(crate) fn clear(&mut self, index: u32) {
        self.check(index);
        self.words[index as usize / 64] &= !(1u64 << (index % 64));
    }

    #[track_caller]
    fn check(&self, index: u32) {
        assert!(
            (index as usize) < self.len,
            "ID {index} does not belong to this topology"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults() {
        let config = PlacementConfig::default();
        assert_eq!(config.cross_domain_share_bp, 5_000);
        assert!(config.allow_avoid_gpus);
        assert_eq!(config.max_scope_level, TopologyLevel::Site);
        assert_eq!(config.validate(), Ok(()));
    }

    #[test]
    fn config_validation() {
        let at_limit = PlacementConfig {
            cross_domain_share_bp: 10_000,
            ..PlacementConfig::default()
        };
        assert_eq!(at_limit.validate(), Ok(()));
        let over = PlacementConfig {
            cross_domain_share_bp: 10_001,
            ..PlacementConfig::default()
        };
        assert!(matches!(
            over.validate(),
            Err(PlacementError::InvalidRequest(m)) if m.contains("cross_domain_share_bp")
        ));
        let gpu_scope = PlacementConfig {
            max_scope_level: TopologyLevel::Gpu,
            ..PlacementConfig::default()
        };
        assert!(matches!(
            gpu_scope.validate(),
            Err(PlacementError::InvalidRequest(m)) if m.contains("max_scope_level")
        ));
    }

    #[test]
    fn config_round_trips_and_fills_defaults() {
        let config = PlacementConfig {
            cross_domain_share_bp: 2_500,
            allow_avoid_gpus: false,
            max_scope_level: TopologyLevel::Leaf,
        };
        let json = serde_json::to_string(&config).unwrap();
        assert_eq!(
            json,
            r#"{"cross_domain_share_bp":2500,"allow_avoid_gpus":false,"max_scope_level":"leaf"}"#
        );
        assert_eq!(
            serde_json::from_str::<PlacementConfig>(&json).unwrap(),
            config
        );
        assert_eq!(
            serde_json::from_str::<PlacementConfig>("{}").unwrap(),
            PlacementConfig::default()
        );
        assert!(serde_json::from_str::<PlacementConfig>(r#"{"other": 1}"#).is_err());
    }

    #[test]
    fn errors_name_the_problem() {
        assert_eq!(
            PlacementError::InvalidRequest("no ranks".into()).to_string(),
            "invalid placement request: no ranks"
        );
        assert_eq!(
            PlacementError::UnknownRole("ps".into()).to_string(),
            r#"unknown role "ps""#
        );
        assert_eq!(
            PlacementError::Overflow("rank offsets").to_string(),
            "arithmetic overflow while computing rank offsets"
        );
        let model = ModelError::Inconsistent { reason: "x".into() };
        assert_eq!(
            PlacementError::from(model.clone()).to_string(),
            model.to_string()
        );
    }

    #[test]
    fn bits_set_get_and_clear() {
        let mut bits = Bits::new(130, false);
        assert_eq!(bits.len(), 130);
        for i in [0, 63, 64, 129] {
            assert!(!bits.get(i));
            bits.set(i);
            assert!(bits.get(i));
        }
        assert!(!bits.get(1) && !bits.get(128));
        bits.clear(64);
        assert!(!bits.get(64) && bits.get(63));

        let full = Bits::new(130, true);
        assert!((0..130).all(|i| full.get(i)));
        let mut refilled = Bits::new(130, false);
        (0..130).for_each(|i| refilled.set(i));
        assert_eq!(refilled, full);
        assert_eq!(Bits::new(0, true).len(), 0);
    }

    #[test]
    #[should_panic(expected = "ID 130 does not belong to this topology")]
    fn bits_reject_an_index_out_of_range() {
        let _ = Bits::new(130, true).get(130);
    }
}
