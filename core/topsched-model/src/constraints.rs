//! What a workload requires of its placement, and what it would merely like.
//!
//! [`Constraints`] are hard: a placement that breaks one is invalid.
//! [`Preferences`] are soft: the placer scores them and may trade them away.
//! [`SparePolicy`] says how many hot spares to hold beside the workload.
//!
//! [`Constraints::validate`] catches the conflicts that can be seen without
//! a topology. Whether a constraint can actually be met by a given cluster
//! is for the placer to decide.

use core::fmt;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::gpu::{GpuModel, GpuSlice, GpuSpec};
use crate::ids::{DomainId, PlaneId};
use crate::topology::TopologyLevel;

/// Which GPUs a workload accepts.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuSelector {
    /// Exactly this model.
    Model(GpuModel),
    /// Any of these models. An empty set matches nothing.
    AnyOf(BTreeSet<GpuModel>),
    /// Any model with at least this much memory.
    MinMemory {
        /// Least acceptable device memory, in mebibytes.
        mib: u64,
    },
}

impl GpuSelector {
    /// Whether a GPU with this specification is acceptable.
    #[must_use]
    pub fn matches(&self, spec: &GpuSpec) -> bool {
        match self {
            Self::Model(model) => spec.model() == model,
            Self::AnyOf(models) => models.contains(spec.model()),
            Self::MinMemory { mib } => spec.memory_mib() >= *mib,
        }
    }
}

/// Which topology domains a constraint or preference refers to.
///
/// Sorts with every [`DomainSelector::ById`] first, in ID order, followed
/// by every [`DomainSelector::ByLabel`] in level, key, value order.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DomainSelector {
    /// One specific domain.
    ById(DomainId),
    /// Every domain at `level` whose label `key` equals `value`.
    ByLabel {
        /// The level of the domains to select.
        level: TopologyLevel,
        /// The label key.
        key: String,
        /// The label value.
        value: String,
    },
}

impl fmt::Display for DomainSelector {
    /// Writes `domain/7` or `Leaf[rack=r12]`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ById(id) => write!(f, "domain/{id}"),
            Self::ByLabel { level, key, value } => write!(f, "{level:?}[{key}={value}]"),
        }
    }
}

/// How much of the surrounding hardware a workload keeps to itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IsolationLevel {
    /// Other workloads may use the rest of the node and NVLink domain.
    #[default]
    Shared,
    /// No other workload may run on the nodes used.
    ExclusiveNode,
    /// No other workload may run in the NVLink domains used.
    ExclusiveNvlinkDomain,
}

/// The hard requirements a placement must meet.
///
/// Both domain lists are stored sorted, with duplicates removed.
///
/// A `Constraints` can be built in a self-contradictory state; call
/// [`Constraints::validate`] to find out. Deserialization and
/// [`Workload::new`](crate::workload::Workload::new) both call it for you.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "ConstraintsRepr")]
pub struct Constraints {
    gpu: GpuSelector,
    slice: GpuSlice,
    require_domains: Vec<DomainSelector>,
    forbid_domains: Vec<DomainSelector>,
    plane: Option<PlaneId>,
    isolation: IsolationLevel,
    spread_across: Option<TopologyLevel>,
    min_firmware: Option<String>,
}

impl Constraints {
    /// Creates constraints. The domain lists may be in any order and may
    /// repeat entries; they are stored sorted and deduplicated.
    ///
    /// This does not check for conflicts; see [`Constraints::validate`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        gpu: GpuSelector,
        slice: GpuSlice,
        mut require_domains: Vec<DomainSelector>,
        mut forbid_domains: Vec<DomainSelector>,
        plane: Option<PlaneId>,
        isolation: IsolationLevel,
        spread_across: Option<TopologyLevel>,
        min_firmware: Option<String>,
    ) -> Self {
        for list in [&mut require_domains, &mut forbid_domains] {
            list.sort_unstable();
            list.dedup();
        }
        Self {
            gpu,
            slice,
            require_domains,
            forbid_domains,
            plane,
            isolation,
            spread_across,
            min_firmware,
        }
    }

    /// The loosest constraints for `gpu`: whole GPUs, any domain, any
    /// plane, shared isolation, no spreading and any firmware.
    #[must_use]
    pub fn for_gpu(gpu: GpuSelector) -> Self {
        Self::new(
            gpu,
            GpuSlice::Whole,
            Vec::new(),
            Vec::new(),
            None,
            IsolationLevel::Shared,
            None,
            None,
        )
    }

    /// Checks that the constraints do not contradict themselves.
    ///
    /// Two selectors that are written differently but happen to select the
    /// same domain are not detected here; that needs a topology.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::ConstraintConflict`] if
    ///
    /// * the same selector is both required and forbidden, or
    /// * a MIG slice is combined with [`IsolationLevel::ExclusiveNode`] or
    ///   [`IsolationLevel::ExclusiveNvlinkDomain`].
    pub fn validate(&self) -> Result<()> {
        // Both lists are sorted, so membership is a binary search.
        let both = self
            .require_domains
            .iter()
            .find(|selector| self.forbid_domains.binary_search(selector).is_ok());
        if let Some(selector) = both {
            return Err(ModelError::ConstraintConflict {
                reason: format!("{selector} is both required and forbidden"),
            });
        }
        if !self.slice.is_whole() && self.isolation != IsolationLevel::Shared {
            return Err(ModelError::ConstraintConflict {
                reason: format!(
                    "a MIG slice shares its GPU, so it cannot have {:?} isolation",
                    self.isolation
                ),
            });
        }
        Ok(())
    }

    /// Which GPUs are acceptable.
    #[must_use]
    pub fn gpu(&self) -> &GpuSelector {
        &self.gpu
    }

    /// How much of each GPU the workload gets.
    #[must_use]
    pub fn slice(&self) -> &GpuSlice {
        &self.slice
    }

    /// Domains the placement must stay inside: sorted, with no duplicates.
    #[must_use]
    pub fn require_domains(&self) -> &[DomainSelector] {
        &self.require_domains
    }

    /// Domains the placement must stay out of: sorted, with no duplicates.
    #[must_use]
    pub fn forbid_domains(&self) -> &[DomainSelector] {
        &self.forbid_domains
    }

    /// The fabric plane the placement must use, if it is pinned to one.
    #[must_use]
    pub fn plane(&self) -> Option<PlaneId> {
        self.plane
    }

    /// How much surrounding hardware the workload keeps to itself.
    #[must_use]
    pub fn isolation(&self) -> IsolationLevel {
        self.isolation
    }

    /// Anti-affinity: if set, replicas must land in different domains of
    /// this level.
    #[must_use]
    pub fn spread_across(&self) -> Option<TopologyLevel> {
        self.spread_across
    }

    /// The oldest acceptable firmware version, if any. Free-form text; the
    /// placer decides how versions compare.
    #[must_use]
    pub fn min_firmware(&self) -> Option<&str> {
        self.min_firmware.as_deref()
    }
}

fn whole() -> GpuSlice {
    GpuSlice::Whole
}

/// Wire form of [`Constraints`]. Only `gpu` is mandatory.
#[derive(Deserialize)]
struct ConstraintsRepr {
    gpu: GpuSelector,
    #[serde(default = "whole")]
    slice: GpuSlice,
    #[serde(default)]
    require_domains: Vec<DomainSelector>,
    #[serde(default)]
    forbid_domains: Vec<DomainSelector>,
    #[serde(default)]
    plane: Option<PlaneId>,
    #[serde(default)]
    isolation: IsolationLevel,
    #[serde(default)]
    spread_across: Option<TopologyLevel>,
    #[serde(default)]
    min_firmware: Option<String>,
}

impl TryFrom<ConstraintsRepr> for Constraints {
    type Error = ModelError;

    fn try_from(r: ConstraintsRepr) -> Result<Self> {
        let constraints = Self::new(
            r.gpu,
            r.slice,
            r.require_domains,
            r.forbid_domains,
            r.plane,
            r.isolation,
            r.spread_across,
            r.min_firmware,
        );
        constraints.validate()?;
        Ok(constraints)
    }
}

/// Whether the placer should concentrate a workload or scatter it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlacementBias {
    /// Use as few domains as possible, leaving large holes for large jobs.
    #[default]
    Pack,
    /// Use as many domains as possible, limiting the damage of one failure.
    Spread,
}

/// Soft wishes the placer scores but may trade away.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Preferences {
    /// Whether to concentrate or scatter the workload.
    #[serde(default)]
    pub bias: PlacementBias,
    /// Domains to favour, most preferred first.
    #[serde(default)]
    pub preferred_domains: Vec<DomainSelector>,
    /// Most oversubscribed links the workload's traffic should cross, if
    /// it cares.
    #[serde(default)]
    pub max_oversubscribed_crossings: Option<u32>,
}

/// How many hot spares to hold beside a workload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "SparePolicyRepr")]
pub struct SparePolicy {
    spares_per_gpus: Option<(u32, u32)>,
}

impl SparePolicy {
    /// A policy that holds no spares.
    pub const NONE: Self = Self {
        spares_per_gpus: None,
    };

    /// Creates a policy. `Some((1, 64))` means one spare per 64 GPUs;
    /// `None` means no spares.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidQuantity`] if either number is zero.
    pub fn new(spares_per_gpus: Option<(u32, u32)>) -> Result<Self> {
        if let Some((spares, gpus)) = spares_per_gpus {
            for (field, value) in [("spares", spares), ("gpus", gpus)] {
                if value == 0 {
                    return Err(ModelError::InvalidQuantity {
                        field,
                        value: 0,
                        reason: "a spare ratio needs two numbers above zero",
                    });
                }
            }
        }
        Ok(Self { spares_per_gpus })
    }

    /// The ratio as `(spares, gpus)`, or `None` if no spares are held.
    #[must_use]
    pub fn spares_per_gpus(&self) -> Option<(u32, u32)> {
        self.spares_per_gpus
    }

    /// Spares to hold for a workload of `total_gpus`:
    /// `total_gpus × spares ÷ gpus`, rounded up.
    ///
    /// A result too large for `u32` is returned as `u32::MAX`.
    #[must_use]
    pub fn spares_for(&self, total_gpus: u32) -> u32 {
        let Some((spares, gpus)) = self.spares_per_gpus else {
            return 0;
        };
        // Two u32 factors cannot overflow a u64, and `gpus` is never zero.
        let needed = (u64::from(total_gpus) * u64::from(spares)).div_ceil(u64::from(gpus));
        u32::try_from(needed).unwrap_or(u32::MAX)
    }
}

/// Wire form of [`SparePolicy`].
#[derive(Deserialize)]
struct SparePolicyRepr {
    #[serde(default)]
    spares_per_gpus: Option<(u32, u32)>,
}

impl TryFrom<SparePolicyRepr> for SparePolicy {
    type Error = ModelError;

    fn try_from(r: SparePolicyRepr) -> Result<Self> {
        Self::new(r.spares_per_gpus)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::MigProfile;

    fn spec(model: GpuModel, memory_mib: u64) -> GpuSpec {
        GpuSpec::new(model, memory_mib, 0, true).unwrap()
    }

    fn by_id(id: u32) -> DomainSelector {
        DomainSelector::ById(DomainId::new(id))
    }

    fn by_label(level: TopologyLevel, key: &str, value: &str) -> DomainSelector {
        DomainSelector::ByLabel {
            level,
            key: key.into(),
            value: value.into(),
        }
    }

    fn mig() -> GpuSlice {
        GpuSlice::Mig(MigProfile::new("1g.10gb", 1, 9_728).unwrap())
    }

    fn with_domains(require: Vec<DomainSelector>, forbid: Vec<DomainSelector>) -> Constraints {
        Constraints::new(
            GpuSelector::Model(GpuModel::B200),
            GpuSlice::Whole,
            require,
            forbid,
            None,
            IsolationLevel::Shared,
            None,
            None,
        )
    }

    #[test]
    fn selector_by_model() {
        let selector = GpuSelector::Model(GpuModel::H100Sxm);
        assert!(selector.matches(&spec(GpuModel::H100Sxm, 1)));
        assert!(!selector.matches(&spec(GpuModel::H200Sxm, 1)));
        // A custom model never matches a built-in of the same name.
        assert!(
            !GpuSelector::Model(GpuModel::B200).matches(&spec(GpuModel::other("b200").unwrap(), 1))
        );
    }

    #[test]
    fn selector_any_of() {
        let selector = GpuSelector::AnyOf([GpuModel::B200, GpuModel::Gb200].into());
        assert!(selector.matches(&spec(GpuModel::B200, 1)));
        assert!(selector.matches(&spec(GpuModel::Gb200, 1)));
        assert!(!selector.matches(&spec(GpuModel::B300, 1)));
        assert!(!GpuSelector::AnyOf(BTreeSet::new()).matches(&spec(GpuModel::B200, 1)));
    }

    #[test]
    fn selector_min_memory_boundary() {
        let selector = GpuSelector::MinMemory { mib: 80_000 };
        assert!(!selector.matches(&spec(GpuModel::B200, 79_999)));
        assert!(selector.matches(&spec(GpuModel::B200, 80_000)));
        assert!(selector.matches(&spec(GpuModel::B200, 80_001)));
        assert!(GpuSelector::MinMemory { mib: 0 }.matches(&spec(GpuModel::B200, 1)));
        assert!(
            !GpuSelector::MinMemory { mib: u64::MAX }.matches(&spec(GpuModel::B200, u64::MAX - 1))
        );
    }

    #[test]
    fn domain_lists_are_sorted_and_deduplicated() {
        let label = by_label(TopologyLevel::Leaf, "rack", "r1");
        let c = with_domains(
            vec![label.clone(), by_id(9), by_id(2), by_id(9)],
            vec![by_id(5), by_id(4)],
        );
        assert_eq!(c.require_domains(), [by_id(2), by_id(9), label]);
        assert_eq!(c.forbid_domains(), [by_id(4), by_id(5)]);
    }

    #[test]
    fn required_and_forbidden_selector_conflicts() {
        assert!(with_domains(vec![by_id(1)], vec![by_id(2)])
            .validate()
            .is_ok());
        let err = with_domains(vec![by_id(1), by_id(2)], vec![by_id(3), by_id(2)])
            .validate()
            .unwrap_err();
        assert_eq!(
            err,
            ModelError::ConstraintConflict {
                reason: "domain/2 is both required and forbidden".into()
            }
        );

        let label = by_label(TopologyLevel::Leaf, "rack", "r1");
        let err = with_domains(vec![label.clone()], vec![label])
            .validate()
            .unwrap_err();
        assert_eq!(
            err,
            ModelError::ConstraintConflict {
                reason: "Leaf[rack=r1] is both required and forbidden".into()
            }
        );
        // Same key and value at another level is a different selector.
        assert!(with_domains(
            vec![by_label(TopologyLevel::Leaf, "rack", "r1")],
            vec![by_label(TopologyLevel::Node, "rack", "r1")],
        )
        .validate()
        .is_ok());
    }

    #[test]
    fn mig_slice_conflicts_with_exclusive_isolation() {
        let with = |slice: GpuSlice, isolation| {
            Constraints::new(
                GpuSelector::Model(GpuModel::B200),
                slice,
                vec![],
                vec![],
                None,
                isolation,
                None,
                None,
            )
            .validate()
        };
        use IsolationLevel::*;
        assert!(with(mig(), Shared).is_ok());
        assert!(matches!(
            with(mig(), ExclusiveNode),
            Err(ModelError::ConstraintConflict { .. })
        ));
        assert!(matches!(
            with(mig(), ExclusiveNvlinkDomain),
            Err(ModelError::ConstraintConflict { .. })
        ));
        for isolation in [Shared, ExclusiveNode, ExclusiveNvlinkDomain] {
            assert!(with(GpuSlice::Whole, isolation).is_ok(), "{isolation:?}");
        }
    }

    #[test]
    fn for_gpu_is_unconstrained_and_valid() {
        let c = Constraints::for_gpu(GpuSelector::MinMemory { mib: 1 });
        assert!(c.slice().is_whole());
        assert!(c.require_domains().is_empty() && c.forbid_domains().is_empty());
        assert_eq!(c.plane(), None);
        assert_eq!(c.isolation(), IsolationLevel::Shared);
        assert_eq!(c.spread_across(), None);
        assert_eq!(c.min_firmware(), None);
        assert!(c.validate().is_ok());
    }

    #[test]
    fn spare_policy_rejects_zero() {
        assert!(SparePolicy::new(None).is_ok());
        assert!(SparePolicy::new(Some((1, 1))).is_ok());
        assert!(matches!(
            SparePolicy::new(Some((0, 64))).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "spares",
                value: 0,
                ..
            }
        ));
        assert!(matches!(
            SparePolicy::new(Some((1, 0))).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "gpus",
                value: 0,
                ..
            }
        ));
    }

    #[test]
    fn spares_round_up() {
        let one_per_64 = SparePolicy::new(Some((1, 64))).unwrap();
        for (total, spares) in [
            (0, 0),
            (1, 1),
            (63, 1),
            (64, 1),
            (65, 2),
            (128, 2),
            (129, 3),
        ] {
            assert_eq!(one_per_64.spares_for(total), spares, "{total} GPUs");
        }
        // Proportional: 2 per 64 is 1 per 32.
        let two_per_64 = SparePolicy::new(Some((2, 64))).unwrap();
        assert_eq!(two_per_64.spares_for(32), 1);
        assert_eq!(two_per_64.spares_for(33), 2);
        assert_eq!(SparePolicy::NONE.spares_for(1_000_000), 0);
        assert_eq!(SparePolicy::default(), SparePolicy::NONE);
    }

    #[test]
    fn spares_saturate_instead_of_overflowing() {
        let max = SparePolicy::new(Some((u32::MAX, 1))).unwrap();
        assert_eq!(max.spares_for(1), u32::MAX);
        assert_eq!(max.spares_for(2), u32::MAX);
        assert_eq!(max.spares_for(u32::MAX), u32::MAX);
        assert_eq!(
            SparePolicy::new(Some((1, u32::MAX)))
                .unwrap()
                .spares_for(u32::MAX),
            1
        );
    }
}
