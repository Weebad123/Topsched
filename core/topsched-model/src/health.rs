//! Component health and what it means for placement.
//!
//! Every topology component carries a [`HealthState`]. The scheduler never
//! reasons about states directly; it asks for their [`Placeability`], which
//! collapses the six states into "use", "use only if nothing better" and
//! "never use".

use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, SwitchId, Timestamp};

/// The lifecycle state of a component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HealthState {
    /// Working normally.
    Healthy,
    /// Showing early warning signs; not yet confirmed faulty.
    Suspect,
    /// Working with reduced performance or reliability.
    Degraded,
    /// Removed from service pending diagnosis.
    Quarantined,
    /// Being repaired.
    InRepair,
    /// Repaired and undergoing burn-in before it returns to service.
    BurnIn,
}

impl HealthState {
    /// Every state, in declaration order.
    pub const ALL: [Self; 6] = [
        Self::Healthy,
        Self::Suspect,
        Self::Degraded,
        Self::Quarantined,
        Self::InRepair,
        Self::BurnIn,
    ];

    /// Whether the scheduler may place work on a component in this state.
    #[must_use]
    pub const fn placeability(self) -> Placeability {
        match self {
            Self::Healthy => Placeability::Placeable,
            Self::Suspect | Self::Degraded => Placeability::Avoid,
            Self::Quarantined | Self::InRepair | Self::BurnIn => Placeability::Excluded,
        }
    }
}

/// Whether work may be placed on a component.
///
/// Ordered from most to least placeable, so the [`Ord::max`] of several
/// components' placeability is the placeability of the group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Placeability {
    /// Use freely.
    Placeable,
    /// Use only when no placeable alternative exists.
    Avoid,
    /// Never use.
    Excluded,
}

/// A reference to any topology component that can have a health state.
///
/// Sorts first by kind (in declaration order), then by ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentRef {
    /// A GPU.
    Gpu(GpuId),
    /// A network interface card.
    Nic(NicId),
    /// A compute node.
    Node(NodeId),
    /// A network link.
    Link(LinkId),
    /// A network switch.
    Switch(SwitchId),
    /// A fabric plane.
    Plane(PlaneId),
    /// A topology domain.
    Domain(DomainId),
}

impl fmt::Display for ComponentRef {
    /// Writes `kind/id`, for example `gpu/7`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gpu(id) => write!(f, "gpu/{id}"),
            Self::Nic(id) => write!(f, "nic/{id}"),
            Self::Node(id) => write!(f, "node/{id}"),
            Self::Link(id) => write!(f, "link/{id}"),
            Self::Switch(id) => write!(f, "switch/{id}"),
            Self::Plane(id) => write!(f, "plane/{id}"),
            Self::Domain(id) => write!(f, "domain/{id}"),
        }
    }
}

/// How likely a component is to fail soon, from 0 (no risk) to 1000.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(try_from = "u16", into = "u16")]
pub struct RiskScore(u16);

impl RiskScore {
    /// No known risk.
    pub const MIN: Self = Self(0);

    /// Failure is imminent.
    pub const MAX: Self = Self(1000);

    /// Creates a score.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidQuantity`] if `value` exceeds 1000.
    pub fn new(value: u16) -> Result<Self> {
        if value > Self::MAX.0 {
            return Err(ModelError::InvalidQuantity {
                field: "risk",
                value: u64::from(value),
                reason: "must be at most 1000",
            });
        }
        Ok(Self(value))
    }

    /// Returns the raw score.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

impl TryFrom<u16> for RiskScore {
    type Error = ModelError;

    fn try_from(value: u16) -> Result<Self> {
        Self::new(value)
    }
}

impl From<RiskScore> for u16 {
    fn from(score: RiskScore) -> Self {
        score.0
    }
}

impl fmt::Display for RiskScore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// The health of one component, and why.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "HealthRecordRepr")]
pub struct HealthRecord {
    component: ComponentRef,
    state: HealthState,
    risk: RiskScore,
    reasons: Vec<String>,
    since: Timestamp,
}

impl HealthRecord {
    /// Creates a record. `reasons` is sorted and deduplicated.
    #[must_use]
    pub fn new(
        component: ComponentRef,
        state: HealthState,
        risk: RiskScore,
        mut reasons: Vec<String>,
        since: Timestamp,
    ) -> Self {
        reasons.sort_unstable();
        reasons.dedup();
        Self {
            component,
            state,
            risk,
            reasons,
            since,
        }
    }

    /// The component this record describes.
    #[must_use]
    pub fn component(&self) -> ComponentRef {
        self.component
    }

    /// The component's current state.
    #[must_use]
    pub fn state(&self) -> HealthState {
        self.state
    }

    /// Shorthand for `self.state().placeability()`.
    #[must_use]
    pub fn placeability(&self) -> Placeability {
        self.state.placeability()
    }

    /// The component's failure risk.
    #[must_use]
    pub fn risk(&self) -> RiskScore {
        self.risk
    }

    /// Why the component is in this state: sorted, with no duplicates.
    #[must_use]
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// When the component entered this state.
    #[must_use]
    pub fn since(&self) -> Timestamp {
        self.since
    }
}

/// Wire form of [`HealthRecord`], before its reasons are normalized.
#[derive(Deserialize)]
struct HealthRecordRepr {
    component: ComponentRef,
    state: HealthState,
    risk: RiskScore,
    reasons: Vec<String>,
    since: Timestamp,
}

impl From<HealthRecordRepr> for HealthRecord {
    fn from(r: HealthRecordRepr) -> Self {
        Self::new(r.component, r.state, r.risk, r.reasons, r.since)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeability_of_every_state() {
        use HealthState::*;
        use Placeability::*;

        let expected = [
            (Healthy, Placeable),
            (Suspect, Avoid),
            (Degraded, Avoid),
            (Quarantined, Excluded),
            (InRepair, Excluded),
            (BurnIn, Excluded),
        ];
        // The table must cover every state exactly once.
        assert_eq!(expected.map(|(s, _)| s), HealthState::ALL);
        for (state, placeability) in expected {
            assert_eq!(state.placeability(), placeability, "{state:?}");
        }
    }

    #[test]
    fn placeability_orders_from_best_to_worst() {
        assert!(Placeability::Placeable < Placeability::Avoid);
        assert!(Placeability::Avoid < Placeability::Excluded);
    }

    #[test]
    fn risk_boundary() {
        assert_eq!(RiskScore::new(0).unwrap(), RiskScore::MIN);
        assert_eq!(RiskScore::new(1000).unwrap(), RiskScore::MAX);
        assert_eq!(
            RiskScore::new(1001).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "risk",
                value: 1001,
                reason: "must be at most 1000"
            }
        );
        assert!(RiskScore::new(u16::MAX).is_err());
    }

    #[test]
    fn record_normalizes_reasons() {
        let record = HealthRecord::new(
            ComponentRef::Gpu(GpuId::new(3)),
            HealthState::Suspect,
            RiskScore::new(400).unwrap(),
            vec!["xid-79".into(), "ecc".into(), "xid-79".into()],
            Timestamp::from_millis(5),
        );
        assert_eq!(record.reasons(), ["ecc", "xid-79"]);
        assert_eq!(record.placeability(), Placeability::Avoid);
    }

    #[test]
    fn component_display() {
        assert_eq!(ComponentRef::Gpu(GpuId::new(7)).to_string(), "gpu/7");
        assert_eq!(
            ComponentRef::Domain(DomainId::new(0)).to_string(),
            "domain/0"
        );
    }
}
