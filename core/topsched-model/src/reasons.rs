//! Why a workload was not placed, or not placed where it wanted.
//!
//! Every scheduling decision carries a [`ReasonTrail`]: a compact tally of
//! the obstacles met, each identified by a stable [`ReasonCode`]. The codes
//! are part of the public contract; tools, dashboards and tests match on
//! their text, so an existing code's string never changes.

use core::fmt;
use core::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::ids::DomainId;
use crate::topology::TopologyLevel;

/// A machine-readable cause for a scheduling outcome.
///
/// Serialized as the text returned by [`ReasonCode::as_str`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum ReasonCode {
    /// The queue's quota does not cover the request.
    QuotaExceeded,
    /// Too few free GPUs of an acceptable kind.
    InsufficientCapacity,
    /// No NVLink domain has room for a whole NVLink group.
    NoNvlinkDomainFits,
    /// The ranks cannot be lined up on matching NIC rails.
    RailAlignmentImpossible,
    /// The placement would cross more oversubscribed links than allowed.
    OversubscriptionLimit,
    /// A link lacks the bandwidth the placement would need.
    BandwidthExceeded,
    /// Candidate hardware is excluded by its health state.
    HealthExcluded,
    /// The required fabric plane is unavailable.
    PlaneUnavailable,
    /// No hardware satisfies the workload's hard constraints.
    ConstraintUnsatisfiable,
    /// The requested isolation level cannot be provided.
    IsolationUnavailable,
    /// The capacity is held by another workload's reservation.
    ReservationHeld,
    /// Waiting for lower-priority workloads to be preempted.
    PreemptionPending,
    /// Waiting for a preempted workload to finish checkpointing.
    AwaitingCheckpoint,
    /// Waiting for an external admission check.
    AdmissionCheckPending,
    /// The placement search ran out of time.
    TimeBudgetExceeded,
}

impl ReasonCode {
    /// Every code, in declaration order.
    pub const ALL: [Self; 15] = [
        Self::QuotaExceeded,
        Self::InsufficientCapacity,
        Self::NoNvlinkDomainFits,
        Self::RailAlignmentImpossible,
        Self::OversubscriptionLimit,
        Self::BandwidthExceeded,
        Self::HealthExcluded,
        Self::PlaneUnavailable,
        Self::ConstraintUnsatisfiable,
        Self::IsolationUnavailable,
        Self::ReservationHeld,
        Self::PreemptionPending,
        Self::AwaitingCheckpoint,
        Self::AdmissionCheckPending,
        Self::TimeBudgetExceeded,
    ];

    /// The code's stable text, in `SCREAMING_SNAKE_CASE`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QuotaExceeded => "QUOTA_EXCEEDED",
            Self::InsufficientCapacity => "INSUFFICIENT_CAPACITY",
            Self::NoNvlinkDomainFits => "NO_NVLINK_DOMAIN_FITS",
            Self::RailAlignmentImpossible => "RAIL_ALIGNMENT_IMPOSSIBLE",
            Self::OversubscriptionLimit => "OVERSUBSCRIPTION_LIMIT",
            Self::BandwidthExceeded => "BANDWIDTH_EXCEEDED",
            Self::HealthExcluded => "HEALTH_EXCLUDED",
            Self::PlaneUnavailable => "PLANE_UNAVAILABLE",
            Self::ConstraintUnsatisfiable => "CONSTRAINT_UNSATISFIABLE",
            Self::IsolationUnavailable => "ISOLATION_UNAVAILABLE",
            Self::ReservationHeld => "RESERVATION_HELD",
            Self::PreemptionPending => "PREEMPTION_PENDING",
            Self::AwaitingCheckpoint => "AWAITING_CHECKPOINT",
            Self::AdmissionCheckPending => "ADMISSION_CHECK_PENDING",
            Self::TimeBudgetExceeded => "TIME_BUDGET_EXCEEDED",
        }
    }
}

impl FromStr for ReasonCode {
    type Err = ModelError;

    /// The inverse of [`ReasonCode::as_str`]. Matching is exact: case and
    /// surrounding whitespace matter.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidId`] if `s` is not a known code.
    fn from_str(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|code| code.as_str() == s)
            .ok_or_else(|| ModelError::invalid_id("ReasonCode", s, "is not a known reason code"))
    }
}

impl fmt::Display for ReasonCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One obstacle, where it was met and how often.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Reason {
    /// What went wrong.
    pub code: ReasonCode,
    /// The topology level the obstacle applies to, if any.
    #[serde(default)]
    pub level: Option<TopologyLevel>,
    /// The domain the obstacle applies to, if any.
    #[serde(default)]
    pub domain: Option<DomainId>,
    /// Free-form text for humans. Not part of the reason's identity.
    #[serde(default)]
    pub detail: String,
    /// How many times the obstacle was met.
    pub count: u32,
}

impl Reason {
    /// A reason met once, with no location and no detail.
    #[must_use]
    pub fn new(code: ReasonCode) -> Self {
        Self {
            code,
            level: None,
            domain: None,
            detail: String::new(),
            count: 1,
        }
    }

    /// Sets the topology level.
    #[must_use]
    pub fn at_level(mut self, level: TopologyLevel) -> Self {
        self.level = Some(level);
        self
    }

    /// Sets the domain.
    #[must_use]
    pub fn in_domain(mut self, domain: DomainId) -> Self {
        self.domain = Some(domain);
        self
    }

    /// Sets the human-readable detail.
    #[must_use]
    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = detail.into();
        self
    }

    /// Sets the count.
    #[must_use]
    pub fn with_count(mut self, count: u32) -> Self {
        self.count = count;
        self
    }

    /// Whether `other` describes the same obstacle in the same place: the
    /// same code, level and domain.
    #[must_use]
    pub fn same_key(&self, other: &Self) -> bool {
        self.code == other.code && self.level == other.level && self.domain == other.domain
    }
}

/// The obstacles met while scheduling one workload.
///
/// No two entries share a code, level and domain: pushing a reason whose
/// key is already present adds to that entry's count instead. Entries keep
/// the order in which their keys were first pushed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "Vec<Reason>", into = "Vec<Reason>")]
pub struct ReasonTrail {
    reasons: Vec<Reason>,
}

impl ReasonTrail {
    /// An empty trail.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a reason.
    ///
    /// If an entry with the same code, level and domain exists, its count
    /// grows by `reason.count` (stopping at `u32::MAX`) and it keeps its
    /// own detail. Otherwise the reason becomes a new entry.
    pub fn push(&mut self, reason: Reason) {
        match self.reasons.iter_mut().find(|r| r.same_key(&reason)) {
            Some(existing) => existing.count = existing.count.saturating_add(reason.count),
            None => self.reasons.push(reason),
        }
    }

    /// The `n` entries with the highest counts, highest first. Entries
    /// with equal counts keep the order in which they were first pushed.
    #[must_use]
    pub fn top(&self, n: usize) -> Vec<&Reason> {
        let mut ranked: Vec<&Reason> = self.reasons.iter().collect();
        // The sort is stable, which is what keeps ties in push order.
        ranked.sort_by_key(|reason| core::cmp::Reverse(reason.count));
        ranked.truncate(n);
        ranked
    }

    /// Every entry, in the order its key was first pushed.
    #[must_use]
    pub fn reasons(&self) -> &[Reason] {
        &self.reasons
    }

    /// Number of distinct entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.reasons.len()
    }

    /// Whether nothing has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reasons.is_empty()
    }
}

impl Extend<Reason> for ReasonTrail {
    fn extend<I: IntoIterator<Item = Reason>>(&mut self, reasons: I) {
        for reason in reasons {
            self.push(reason);
        }
    }
}

impl FromIterator<Reason> for ReasonTrail {
    fn from_iter<I: IntoIterator<Item = Reason>>(reasons: I) -> Self {
        let mut trail = Self::new();
        trail.extend(reasons);
        trail
    }
}

impl From<Vec<Reason>> for ReasonTrail {
    /// Builds a trail by pushing each reason, so duplicates are merged.
    fn from(reasons: Vec<Reason>) -> Self {
        reasons.into_iter().collect()
    }
}

impl From<ReasonTrail> for Vec<Reason> {
    fn from(trail: ReasonTrail) -> Self {
        trail.reasons
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reason_code_strings_are_pinned() {
        // These strings are a public contract. Add new lines for new codes;
        // never edit an existing one.
        let pinned = [
            (ReasonCode::QuotaExceeded, "QUOTA_EXCEEDED"),
            (ReasonCode::InsufficientCapacity, "INSUFFICIENT_CAPACITY"),
            (ReasonCode::NoNvlinkDomainFits, "NO_NVLINK_DOMAIN_FITS"),
            (
                ReasonCode::RailAlignmentImpossible,
                "RAIL_ALIGNMENT_IMPOSSIBLE",
            ),
            (ReasonCode::OversubscriptionLimit, "OVERSUBSCRIPTION_LIMIT"),
            (ReasonCode::BandwidthExceeded, "BANDWIDTH_EXCEEDED"),
            (ReasonCode::HealthExcluded, "HEALTH_EXCLUDED"),
            (ReasonCode::PlaneUnavailable, "PLANE_UNAVAILABLE"),
            (
                ReasonCode::ConstraintUnsatisfiable,
                "CONSTRAINT_UNSATISFIABLE",
            ),
            (ReasonCode::IsolationUnavailable, "ISOLATION_UNAVAILABLE"),
            (ReasonCode::ReservationHeld, "RESERVATION_HELD"),
            (ReasonCode::PreemptionPending, "PREEMPTION_PENDING"),
            (ReasonCode::AwaitingCheckpoint, "AWAITING_CHECKPOINT"),
            (ReasonCode::AdmissionCheckPending, "ADMISSION_CHECK_PENDING"),
            (ReasonCode::TimeBudgetExceeded, "TIME_BUDGET_EXCEEDED"),
        ];
        assert_eq!(
            pinned.map(|(code, _)| code),
            ReasonCode::ALL,
            "every code must be pinned"
        );
        for (code, text) in pinned {
            assert_eq!(code.as_str(), text);
            assert_eq!(code.to_string(), text);
            assert_eq!(text.parse::<ReasonCode>().unwrap(), code);
        }
    }

    #[test]
    fn from_str_is_exact() {
        for bad in [
            "",
            "quota_exceeded",
            "QuotaExceeded",
            " QUOTA_EXCEEDED",
            "QUOTA_EXCEEDED\n",
        ] {
            assert!(
                matches!(
                    bad.parse::<ReasonCode>(),
                    Err(ModelError::InvalidId {
                        kind: "ReasonCode",
                        ..
                    })
                ),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn push_merges_on_code_level_and_domain() {
        let mut trail = ReasonTrail::new();
        let base = Reason::new(ReasonCode::HealthExcluded);
        trail.push(base.clone().with_detail("first"));
        trail.push(base.clone().with_detail("second").with_count(4));
        trail.push(base.clone().at_level(TopologyLevel::Node));
        trail.push(base.clone().in_domain(DomainId::new(1)));
        trail.push(base.clone().in_domain(DomainId::new(2)));
        trail.push(Reason::new(ReasonCode::QuotaExceeded));

        let summary: Vec<_> = trail
            .reasons()
            .iter()
            .map(|r| (r.code, r.level, r.domain.map(DomainId::get), r.count))
            .collect();
        assert_eq!(
            summary,
            [
                (ReasonCode::HealthExcluded, None, None, 5),
                (
                    ReasonCode::HealthExcluded,
                    Some(TopologyLevel::Node),
                    None,
                    1
                ),
                (ReasonCode::HealthExcluded, None, Some(1), 1),
                (ReasonCode::HealthExcluded, None, Some(2), 1),
                (ReasonCode::QuotaExceeded, None, None, 1),
            ]
        );
        // The first detail wins.
        assert_eq!(trail.reasons()[0].detail, "first");
    }

    #[test]
    fn push_saturates_the_count() {
        let mut trail = ReasonTrail::new();
        trail.push(Reason::new(ReasonCode::QuotaExceeded).with_count(u32::MAX - 1));
        trail.push(Reason::new(ReasonCode::QuotaExceeded).with_count(5));
        assert_eq!(trail.reasons()[0].count, u32::MAX);
    }

    #[test]
    fn top_ranks_by_count_and_keeps_ties_in_push_order() {
        let trail: ReasonTrail = [
            Reason::new(ReasonCode::QuotaExceeded).with_count(2),
            Reason::new(ReasonCode::HealthExcluded).with_count(9),
            Reason::new(ReasonCode::ReservationHeld).with_count(2),
            Reason::new(ReasonCode::BandwidthExceeded).with_count(5),
        ]
        .into_iter()
        .collect();

        let codes = |n| trail.top(n).into_iter().map(|r| r.code).collect::<Vec<_>>();
        assert_eq!(codes(0), []);
        assert_eq!(codes(1), [ReasonCode::HealthExcluded]);
        assert_eq!(
            codes(3),
            [
                ReasonCode::HealthExcluded,
                ReasonCode::BandwidthExceeded,
                ReasonCode::QuotaExceeded
            ]
        );
        assert_eq!(codes(4).last(), Some(&ReasonCode::ReservationHeld));
        assert_eq!(codes(100).len(), 4);
        assert!(ReasonTrail::new().top(3).is_empty());
    }
}
