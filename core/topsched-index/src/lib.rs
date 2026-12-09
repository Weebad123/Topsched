//! Incrementally maintained indexes over a [`Topology`].
//!
//! The scheduler asks the same questions many times per cycle: "is this
//! GPU usable?", "how many free H100s are under this leaf?", "how many
//! free GPUs here can reach rail 3?", "is there bandwidth left on this
//! link?". This crate answers them from tables that are built once from
//! the topology and then updated in place, one small change at a time.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`health_view`] | [`HealthView`]: effective placeability and risk of every GPU, NIC, link and switch. |
//! | [`capacity`] | [`CapacityIndex`]: GPU occupancy and per-domain, per-model capacity counters. |
//! | [`rails`] | [`RailIndex`]: free GPUs per domain, plane and rail. |
//! | [`bandwidth`] | [`BandwidthLedger`]: committed and admissible bandwidth per link. |
//! | [`fragmentation`] | How much of the free capacity is usable in groups, computed on demand. |
//! | [`recount`] | [`Indices`], rebuilding them from scratch, and comparing two sets. |
//! | [`delta`] | [`Delta`] and [`DeltaBatch`]: the changes a cluster goes through. |
//! | [`snapshot`] | [`ClusterSnapshot`]: an immutable, cheaply derived view of everything. |
//!
//! # How the indexes fit together
//!
//! [`HealthView`] is the source of truth for health. Applying a record
//! returns a [`Changed`] listing what moved; pass it on to the other three
//! indexes' `on_health_changed`. [`CapacityIndex`] is the source of truth
//! for occupancy; after an `occupy` or `release`, tell the [`RailIndex`]
//! with `on_gpu_changed`.
//!
//! Most callers do none of this by hand. A [`ClusterSnapshot`] owns the
//! four indexes together with the allocations and reservations behind
//! them, and [`ClusterSnapshot::apply`] turns a [`DeltaBatch`] into the
//! next snapshot, keeping everything in step.
//!
//! # Foreign IDs
//!
//! Operations that return a `Result` report an ID the topology does not
//! hold as [`IndexError::UnknownComponent`]. Plain queries follow the
//! convention of [`Topology`] and panic on such an ID.
//!
//! [`Topology`]: topsched_topology::Topology

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use std::collections::BTreeMap;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use topsched_model::allocation::AllocationState;
use topsched_model::error::ModelError;
use topsched_model::ids::{AllocationId, GpuId, LinkId};
use topsched_model::topology::LinkKind;

pub mod bandwidth;
pub mod capacity;
pub mod health_view;
pub mod rails;

pub mod fragmentation;
pub mod recount;

pub mod delta;
pub mod snapshot;

pub use topsched_model;
pub use topsched_topology;

pub use crate::bandwidth::BandwidthLedger;
pub use crate::capacity::{CapacityIndex, Occupancy};
pub use crate::delta::{Delta, DeltaBatch, DeltaError};
pub use crate::fragmentation::FragmentationReport;
pub use crate::health_view::{Changed, HealthView};
pub use crate::rails::RailIndex;
pub use crate::recount::{Indices, Mismatch};
pub use crate::snapshot::ClusterSnapshot;

/// One hundred percent, in basis points.
pub const FULL_SHARE_BP: u32 = 10_000;

/// Whether an allocation in `state` holds its GPUs and bandwidth: every
/// state but the final ones, Released and RolledBack.
#[must_use]
pub const fn occupies(state: AllocationState) -> bool {
    !state.is_terminal()
}

/// Why an index operation was refused.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum IndexError {
    /// The GPU is already held by an allocation.
    #[error("gpu {gpu} is already held by allocation {by}")]
    GpuOccupied {
        /// The GPU that was asked for.
        gpu: GpuId,
        /// The allocation holding it.
        by: AllocationId,
    },

    /// The GPU is not held by the allocation that tried to release it.
    #[error("gpu {gpu} is not held by allocation {expected}")]
    GpuNotHeldBy {
        /// The GPU that was to be released.
        gpu: GpuId,
        /// The allocation that was expected to hold it.
        expected: AllocationId,
    },

    /// The topology has no such component. Holds the component written as
    /// `kind/id`, for example `gpu/7`.
    #[error("unknown component {0}")]
    UnknownComponent(String),

    /// Reserving would push links past their admissible bandwidth.
    #[error("bandwidth exceeded on {} link(s): {links:?}", .links.len())]
    BandwidthExceeded {
        /// Every link that would be exceeded, sorted, with no duplicates.
        links: Vec<LinkId>,
    },

    /// A model value was invalid.
    #[error(transparent)]
    Model(#[from] ModelError),
}

/// Settings of the indexes.
///
/// Shares are in basis points of a link's line rate; 10 000 is all of it.
/// Deserialization fills in missing fields from [`Default`] and refuses a
/// share above 10 000. The fields are public, so a value built or changed
/// by hand should be checked with [`validate`](Self::validate).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "IndexConfigRepr")]
pub struct IndexConfig {
    /// The share of a link's line rate that may be reserved. Default 9 000.
    pub admissible_share_bp: u32,
    /// Overrides of `admissible_share_bp` for particular link kinds. Empty
    /// by default.
    pub per_kind_share_bp: BTreeMap<LinkKind, u32>,
    /// The share of the admissible bandwidth that stays admissible while a
    /// link's effective placeability is `Avoid`. Default 5 000.
    pub degraded_share_bp: u32,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            admissible_share_bp: 9_000,
            per_kind_share_bp: BTreeMap::new(),
            degraded_share_bp: 5_000,
        }
    }
}

impl IndexConfig {
    /// Checks that every share is at most 10 000 basis points.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Model`] holding a
    /// [`ModelError::InvalidQuantity`] that names the first offending
    /// field.
    pub fn validate(&self) -> Result<(), IndexError> {
        let overrides = self.per_kind_share_bp.values().copied();
        let shares = [("admissible_share_bp", self.admissible_share_bp)]
            .into_iter()
            .chain(overrides.map(|share| ("per_kind_share_bp", share)))
            .chain([("degraded_share_bp", self.degraded_share_bp)]);
        for (field, value) in shares {
            if value > FULL_SHARE_BP {
                return Err(ModelError::InvalidQuantity {
                    field,
                    value: u64::from(value),
                    reason: "must be at most 10000 basis points",
                }
                .into());
            }
        }
        Ok(())
    }

    /// The admissible share for links of `kind`: its override if there is
    /// one, otherwise `admissible_share_bp`.
    #[must_use]
    pub fn share_bp(&self, kind: LinkKind) -> u32 {
        self.per_kind_share_bp
            .get(&kind)
            .copied()
            .unwrap_or(self.admissible_share_bp)
    }
}

/// Wire form of [`IndexConfig`], before validation.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct IndexConfigRepr {
    admissible_share_bp: u32,
    per_kind_share_bp: BTreeMap<LinkKind, u32>,
    degraded_share_bp: u32,
}

impl Default for IndexConfigRepr {
    fn default() -> Self {
        let IndexConfig {
            admissible_share_bp,
            per_kind_share_bp,
            degraded_share_bp,
        } = IndexConfig::default();
        Self {
            admissible_share_bp,
            per_kind_share_bp,
            degraded_share_bp,
        }
    }
}

impl TryFrom<IndexConfigRepr> for IndexConfig {
    type Error = IndexError;

    fn try_from(r: IndexConfigRepr) -> Result<Self, IndexError> {
        let config = Self {
            admissible_share_bp: r.admissible_share_bp,
            per_kind_share_bp: r.per_kind_share_bp,
            degraded_share_bp: r.degraded_share_bp,
        };
        config.validate()?;
        Ok(config)
    }
}

/// Rows of variable length stored back to back: row `i` is
/// `items[offsets[i]..offsets[i + 1]]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Rows<T> {
    offsets: Vec<usize>,
    items: Vec<T>,
}

impl<T> Rows<T> {
    pub(crate) fn new(rows: Vec<Vec<T>>) -> Self {
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut items = Vec::with_capacity(rows.iter().map(Vec::len).sum());
        offsets.push(0);
        for row in rows {
            items.extend(row);
            offsets.push(items.len());
        }
        Self { offsets, items }
    }

    /// Where row `index` sits in [`items`](Self::items). Panics if there
    /// is no such row.
    #[track_caller]
    pub(crate) fn range(&self, index: u32) -> Range<usize> {
        let index = index as usize;
        match (self.offsets.get(index), self.offsets.get(index + 1)) {
            (Some(&start), Some(&end)) => start..end,
            _ => panic!("ID {index} does not belong to this topology"),
        }
    }

    /// Row `index`. Panics if there is no such row.
    #[track_caller]
    pub(crate) fn row(&self, index: u32) -> &[T] {
        &self.items[self.range(index)]
    }

    /// Every row's items, back to back.
    pub(crate) fn items(&self) -> &[T] {
        &self.items
    }
}

/// The element of `arena` at `index`. Panics on a foreign ID.
#[track_caller]
pub(crate) fn at<T>(arena: &[T], index: u32) -> &T {
    match arena.get(index as usize) {
        Some(element) => element,
        None => panic!("ID {index} does not belong to this topology"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let config = IndexConfig::default();
        assert_eq!(config.admissible_share_bp, 9_000);
        assert!(config.per_kind_share_bp.is_empty());
        assert_eq!(config.degraded_share_bp, 5_000);
        assert_eq!(config.validate(), Ok(()));
    }

    #[test]
    fn shares_stop_at_ten_thousand() {
        let at_limit = IndexConfig {
            admissible_share_bp: 10_000,
            per_kind_share_bp: BTreeMap::from([(LinkKind::Ethernet, 10_000)]),
            degraded_share_bp: 10_000,
        };
        assert_eq!(at_limit.validate(), Ok(()));

        let field_of = |config: IndexConfig| match config.validate() {
            Err(IndexError::Model(ModelError::InvalidQuantity {
                field,
                value: 10_001,
                ..
            })) => field,
            other => panic!("expected InvalidQuantity, got {other:?}"),
        };
        let with = |change: fn(&mut IndexConfig)| {
            let mut config = IndexConfig::default();
            change(&mut config);
            config
        };
        assert_eq!(
            field_of(with(|c| c.admissible_share_bp = 10_001)),
            "admissible_share_bp"
        );
        assert_eq!(
            field_of(with(|c| c.degraded_share_bp = 10_001)),
            "degraded_share_bp"
        );
        assert_eq!(
            field_of(with(|c| {
                c.per_kind_share_bp.insert(LinkKind::Infiniband, 10_001);
            })),
            "per_kind_share_bp"
        );
    }

    #[test]
    fn override_wins_for_its_kind_only() {
        let config = IndexConfig {
            per_kind_share_bp: BTreeMap::from([(LinkKind::Ethernet, 7_000)]),
            ..IndexConfig::default()
        };
        assert_eq!(config.share_bp(LinkKind::Ethernet), 7_000);
        assert_eq!(config.share_bp(LinkKind::Infiniband), 9_000);
    }

    #[test]
    fn config_round_trips_and_validates_on_the_way_in() {
        let config = IndexConfig {
            admissible_share_bp: 8_000,
            per_kind_share_bp: BTreeMap::from([(LinkKind::Ethernet, 6_000)]),
            degraded_share_bp: 2_500,
        };
        let json = serde_json::to_string(&config).unwrap();
        assert_eq!(serde_json::from_str::<IndexConfig>(&json).unwrap(), config);

        // Missing fields take their defaults.
        assert_eq!(
            serde_json::from_str::<IndexConfig>("{}").unwrap(),
            IndexConfig::default()
        );
        let partial: IndexConfig = serde_json::from_str(r#"{"degraded_share_bp": 0}"#).unwrap();
        assert_eq!(partial.degraded_share_bp, 0);
        assert_eq!(partial.admissible_share_bp, 9_000);

        assert!(serde_json::from_str::<IndexConfig>(r#"{"admissible_share_bp": 10001}"#).is_err());
        assert!(serde_json::from_str::<IndexConfig>(
            r#"{"per_kind_share_bp": {"infiniband": 10001}}"#
        )
        .is_err());
        assert!(serde_json::from_str::<IndexConfig>(r#"{"unknown": 1}"#).is_err());
    }

    #[test]
    fn errors_name_the_problem() {
        let alloc: AllocationId = "job-1".parse().unwrap();
        assert_eq!(
            IndexError::GpuOccupied {
                gpu: GpuId::new(3),
                by: alloc.clone()
            }
            .to_string(),
            "gpu 3 is already held by allocation job-1"
        );
        assert_eq!(
            IndexError::GpuNotHeldBy {
                gpu: GpuId::new(3),
                expected: alloc
            }
            .to_string(),
            "gpu 3 is not held by allocation job-1"
        );
        assert_eq!(
            IndexError::UnknownComponent("gpu/9".into()).to_string(),
            "unknown component gpu/9"
        );
        assert_eq!(
            IndexError::BandwidthExceeded {
                links: vec![LinkId::new(1), LinkId::new(4)]
            }
            .to_string(),
            "bandwidth exceeded on 2 link(s): [LinkId(1), LinkId(4)]"
        );
        let model = ModelError::Inconsistent { reason: "x".into() };
        assert_eq!(
            IndexError::from(model.clone()).to_string(),
            model.to_string()
        );
    }

    #[test]
    fn rows_keep_their_boundaries() {
        let rows = Rows::new(vec![vec![1, 2], vec![], vec![3]]);
        assert_eq!(rows.row(0), [1, 2]);
        assert_eq!(rows.row(1), [0; 0]);
        assert_eq!(rows.row(2), [3]);
        assert_eq!(rows.range(2), 2..3);
        assert_eq!(rows.items(), [1, 2, 3]);
    }
}
