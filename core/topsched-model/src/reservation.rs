//! Reservations: capacity held for a workload that cannot start yet.
//!
//! A large job that would otherwise starve is given a [`Reservation`] on
//! the domains it will use and a time by which it is expected to start.
//! Until then the capacity is not idle: a [`BackfillWindow`] says which
//! smaller jobs can run in it and be gone in time.

use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::ids::{DomainId, DurationMs, ReservationId, Timestamp, WorkloadId};

/// Where a reservation is in its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReservationState {
    /// The capacity is being held.
    Active,
    /// The workload started on the reserved capacity. Final.
    Consumed,
    /// The reservation ran out before the workload started. Final.
    Expired,
    /// The reservation was withdrawn. Final.
    Cancelled,
}

impl ReservationState {
    /// Every state, in declaration order.
    pub const ALL: [Self; 4] = [Self::Active, Self::Consumed, Self::Expired, Self::Cancelled];

    /// Whether a reservation in this state may move to `next`: only
    /// [`ReservationState::Active`] may move, and only to another state.
    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(self, Self::Active) && !matches!(next, Self::Active)
    }

    /// Whether no further move is possible: every state but
    /// [`ReservationState::Active`].
    #[must_use]
    pub const fn is_final(self) -> bool {
        !matches!(self, Self::Active)
    }

    /// The state's name as serialized, for example `cancelled`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Consumed => "consumed",
            Self::Expired => "expired",
            Self::Cancelled => "cancelled",
        }
    }
}

impl fmt::Display for ReservationState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// GPUs held in one domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "DomainClaimRepr")]
pub struct DomainClaim {
    domain: DomainId,
    gpus: u32,
}

impl DomainClaim {
    /// Creates a claim.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidQuantity`] if `gpus` is zero.
    pub fn new(domain: DomainId, gpus: u32) -> Result<Self> {
        if gpus == 0 {
            return Err(ModelError::InvalidQuantity {
                field: "gpus",
                value: 0,
                reason: "a domain claim must hold at least one GPU",
            });
        }
        Ok(Self { domain, gpus })
    }

    /// The domain the GPUs are held in.
    #[must_use]
    pub fn domain(&self) -> DomainId {
        self.domain
    }

    /// Number of GPUs held. Never zero.
    #[must_use]
    pub fn gpus(&self) -> u32 {
        self.gpus
    }
}

/// Wire form of [`DomainClaim`].
#[derive(Deserialize)]
struct DomainClaimRepr {
    domain: DomainId,
    gpus: u32,
}

impl TryFrom<DomainClaimRepr> for DomainClaim {
    type Error = ModelError;

    fn try_from(r: DomainClaimRepr) -> Result<Self> {
        Self::new(r.domain, r.gpus)
    }
}

/// Capacity held for one workload until a deadline.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "ReservationRepr")]
pub struct Reservation {
    id: ReservationId,
    workload: WorkloadId,
    claims: Vec<DomainClaim>,
    created_at: Timestamp,
    expected_start: Timestamp,
    expires_at: Timestamp,
    state: ReservationState,
}

impl Reservation {
    /// Creates a reservation. `claims` may be in any order; it is stored
    /// sorted by domain.
    ///
    /// # Errors
    ///
    /// * [`ModelError::InvalidQuantity`] if `claims` is empty or the
    ///   claimed GPUs together overflow `u32`.
    /// * [`ModelError::DuplicateEntry`] if two claims name the same domain.
    /// * [`ModelError::Inconsistent`] unless
    ///   `created_at ≤ expected_start < expires_at`.
    pub fn new(
        id: ReservationId,
        workload: WorkloadId,
        mut claims: Vec<DomainClaim>,
        created_at: Timestamp,
        expected_start: Timestamp,
        expires_at: Timestamp,
        state: ReservationState,
    ) -> Result<Self> {
        if claims.is_empty() {
            return Err(ModelError::InvalidQuantity {
                field: "claims",
                value: 0,
                reason: "a reservation must claim at least one domain",
            });
        }
        claims.sort_unstable_by_key(DomainClaim::domain);
        if let Some(pair) = claims.windows(2).find(|w| w[0].domain == w[1].domain) {
            return Err(ModelError::DuplicateEntry {
                kind: "DomainId",
                value: pair[0].domain.to_string(),
            });
        }
        if claims
            .iter()
            .try_fold(0u32, |sum, claim| sum.checked_add(claim.gpus))
            .is_none()
        {
            return Err(ModelError::InvalidQuantity {
                field: "claims",
                value: u64::from(u32::MAX),
                reason: "total GPUs across claims overflow u32",
            });
        }
        if created_at > expected_start || expected_start >= expires_at {
            return Err(ModelError::Inconsistent {
                reason: format!(
                    "reservation {id}: need created_at ({}) <= expected_start ({}) \
                     < expires_at ({})",
                    created_at.as_millis(),
                    expected_start.as_millis(),
                    expires_at.as_millis(),
                ),
            });
        }
        Ok(Self {
            id,
            workload,
            claims,
            created_at,
            expected_start,
            expires_at,
            state,
        })
    }

    /// The reservation's ID.
    #[must_use]
    pub fn id(&self) -> &ReservationId {
        &self.id
    }

    /// The workload the capacity is held for.
    #[must_use]
    pub fn workload(&self) -> &WorkloadId {
        &self.workload
    }

    /// The capacity held: sorted by domain, one claim per domain, never
    /// empty.
    #[must_use]
    pub fn claims(&self) -> &[DomainClaim] {
        &self.claims
    }

    /// When the reservation was made.
    #[must_use]
    pub fn created_at(&self) -> Timestamp {
        self.created_at
    }

    /// When the workload is expected to start.
    #[must_use]
    pub fn expected_start(&self) -> Timestamp {
        self.expected_start
    }

    /// When the reservation lapses if the workload has not started.
    #[must_use]
    pub fn expires_at(&self) -> Timestamp {
        self.expires_at
    }

    /// The reservation's current state.
    #[must_use]
    pub fn state(&self) -> ReservationState {
        self.state
    }

    /// Whether the reservation is holding capacity at `now`: it is
    /// [`ReservationState::Active`] and `now` is before
    /// [`Reservation::expires_at`].
    #[must_use]
    pub fn is_active_at(&self, now: Timestamp) -> bool {
        self.state == ReservationState::Active && now < self.expires_at
    }

    /// GPUs held across all claims.
    #[must_use]
    pub fn total_gpus(&self) -> u32 {
        // `new` proved with checked arithmetic that the sum fits.
        self.claims
            .iter()
            .fold(0, |sum, claim| sum.saturating_add(claim.gpus))
    }

    /// Whether the two reservations claim a domain in common.
    ///
    /// Only identical domain IDs count. A claim on a domain and a claim on
    /// one of its ancestors also compete for capacity, but seeing that
    /// needs a topology.
    #[must_use]
    pub fn overlaps(&self, other: &Self) -> bool {
        // Both lists are sorted by domain, so walk them together.
        let (mut mine, mut theirs) = (
            self.claims.iter().peekable(),
            other.claims.iter().peekable(),
        );
        while let (Some(a), Some(b)) = (mine.peek(), theirs.peek()) {
            match a.domain.cmp(&b.domain) {
                core::cmp::Ordering::Less => mine.next(),
                core::cmp::Ordering::Greater => theirs.next(),
                core::cmp::Ordering::Equal => return true,
            };
        }
        false
    }

    /// Marks the reservation as used: its workload has started.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidTransition`] unless the reservation is
    /// [`ReservationState::Active`].
    pub fn consume(&mut self) -> Result<()> {
        self.move_to(ReservationState::Consumed)
    }

    /// Marks the reservation as lapsed.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidTransition`] unless the reservation is
    /// [`ReservationState::Active`] and `now` has reached
    /// [`Reservation::expires_at`].
    pub fn expire(&mut self, now: Timestamp) -> Result<()> {
        if self.state == ReservationState::Active && now < self.expires_at {
            return Err(ModelError::InvalidTransition {
                from: self.state.to_string(),
                to: format!(
                    "{} (at {}, before expires_at {})",
                    ReservationState::Expired,
                    now.as_millis(),
                    self.expires_at.as_millis(),
                ),
            });
        }
        self.move_to(ReservationState::Expired)
    }

    /// Withdraws the reservation.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidTransition`] unless the reservation is
    /// [`ReservationState::Active`].
    pub fn cancel(&mut self) -> Result<()> {
        self.move_to(ReservationState::Cancelled)
    }

    fn move_to(&mut self, next: ReservationState) -> Result<()> {
        if !self.state.can_transition_to(next) {
            return Err(ModelError::InvalidTransition {
                from: self.state.to_string(),
                to: next.to_string(),
            });
        }
        self.state = next;
        Ok(())
    }
}

/// Wire form of [`Reservation`].
#[derive(Deserialize)]
struct ReservationRepr {
    id: ReservationId,
    workload: WorkloadId,
    claims: Vec<DomainClaim>,
    created_at: Timestamp,
    expected_start: Timestamp,
    expires_at: Timestamp,
    state: ReservationState,
}

impl TryFrom<ReservationRepr> for Reservation {
    type Error = ModelError;

    fn try_from(r: ReservationRepr) -> Result<Self> {
        Self::new(
            r.id,
            r.workload,
            r.claims,
            r.created_at,
            r.expected_start,
            r.expires_at,
            r.state,
        )
    }
}

/// Capacity in a domain that is free until a known time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BackfillWindow {
    /// The domain with free capacity.
    pub domain: DomainId,
    /// When the capacity must be handed back.
    pub free_until: Timestamp,
    /// Number of GPUs free.
    pub gpus: u32,
}

impl BackfillWindow {
    /// Whether a job needing `gpus` GPUs for `expected_runtime`, started
    /// at `now`, fits in the window: it needs no more GPUs than are free
    /// and finishes no later than [`BackfillWindow::free_until`].
    ///
    /// A finish time too large to represent does not fit.
    #[must_use]
    pub fn admits(&self, expected_runtime: DurationMs, now: Timestamp, gpus: u32) -> bool {
        gpus <= self.gpus
            && now
                .checked_add(expected_runtime)
                .is_some_and(|finish| finish <= self.free_until)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ReservationState::*;

    fn at(ms: u64) -> Timestamp {
        Timestamp::from_millis(ms)
    }

    fn claim(domain: u32, gpus: u32) -> DomainClaim {
        DomainClaim::new(DomainId::new(domain), gpus).unwrap()
    }

    fn reservation(claims: Vec<DomainClaim>, times: (u64, u64, u64)) -> Result<Reservation> {
        Reservation::new(
            "r".parse().unwrap(),
            "w".parse().unwrap(),
            claims,
            at(times.0),
            at(times.1),
            at(times.2),
            Active,
        )
    }

    fn active() -> Reservation {
        reservation(vec![claim(1, 8)], (10, 20, 30)).unwrap()
    }

    #[test]
    fn only_active_can_move() {
        for from in ReservationState::ALL {
            for to in ReservationState::ALL {
                assert_eq!(
                    from.can_transition_to(to),
                    from == Active && to != Active,
                    "{from} -> {to}"
                );
            }
            assert_eq!(from.is_final(), from != Active);
        }
    }

    #[test]
    fn domain_claim_needs_gpus() {
        assert!(matches!(
            DomainClaim::new(DomainId::new(0), 0).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "gpus",
                value: 0,
                ..
            }
        ));
        assert_eq!(claim(0, 1).gpus(), 1);
    }

    #[test]
    fn claims_are_sorted_unique_and_non_empty() {
        let r = reservation(vec![claim(9, 1), claim(2, 4), claim(5, 2)], (0, 0, 1)).unwrap();
        assert_eq!(r.claims(), [claim(2, 4), claim(5, 2), claim(9, 1)]);
        assert_eq!(r.total_gpus(), 7);

        assert!(matches!(
            reservation(vec![], (0, 0, 1)).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "claims",
                value: 0,
                ..
            }
        ));
        assert_eq!(
            reservation(vec![claim(2, 1), claim(2, 3)], (0, 0, 1)).unwrap_err(),
            ModelError::DuplicateEntry {
                kind: "DomainId",
                value: "2".into()
            }
        );
    }

    #[test]
    fn total_gpus_overflow_boundary() {
        let fits = reservation(vec![claim(0, u32::MAX - 1), claim(1, 1)], (0, 0, 1)).unwrap();
        assert_eq!(fits.total_gpus(), u32::MAX);
        assert!(matches!(
            reservation(vec![claim(0, u32::MAX), claim(1, 1)], (0, 0, 1)).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "claims",
                ..
            }
        ));
    }

    #[test]
    fn time_order_boundary() {
        // created_at <= expected_start < expires_at
        assert!(reservation(vec![claim(0, 1)], (10, 10, 11)).is_ok());
        assert!(reservation(vec![claim(0, 1)], (10, 11, 12)).is_ok());
        for bad in [
            (11, 10, 12),
            (10, 10, 10),
            (10, 12, 11),
            (10, 12, 12),
            (0, 0, 0),
        ] {
            assert!(
                matches!(
                    reservation(vec![claim(0, 1)], bad).unwrap_err(),
                    ModelError::Inconsistent { .. }
                ),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn is_active_at_boundary() {
        let mut r = active();
        assert!(r.is_active_at(at(0)));
        assert!(r.is_active_at(at(29)));
        assert!(!r.is_active_at(at(30)));
        assert!(!r.is_active_at(at(31)));
        r.cancel().unwrap();
        assert!(!r.is_active_at(at(0)));
    }

    #[test]
    fn overlaps_means_a_shared_domain() {
        let a = reservation(vec![claim(1, 1), claim(3, 1), claim(5, 1)], (0, 0, 1)).unwrap();
        let b = reservation(vec![claim(2, 1), claim(4, 1), claim(5, 9)], (0, 0, 1)).unwrap();
        let c = reservation(vec![claim(0, 1), claim(2, 1), claim(6, 1)], (0, 0, 1)).unwrap();
        assert!(a.overlaps(&b) && b.overlaps(&a));
        assert!(!a.overlaps(&c) && !c.overlaps(&a));
        assert!(b.overlaps(&c));
        assert!(a.overlaps(&a));
    }

    #[test]
    fn expire_boundary() {
        let mut r = active();
        let err = r.expire(at(29)).unwrap_err();
        assert!(matches!(err, ModelError::InvalidTransition { .. }));
        assert_eq!(
            err.to_string(),
            "invalid transition from active to expired (at 29, before expires_at 30)"
        );
        assert_eq!(r.state(), Active);
        r.expire(at(30)).unwrap();
        assert_eq!(r.state(), Expired);

        let mut late = active();
        late.expire(at(u64::MAX)).unwrap();
        assert_eq!(late.state(), Expired);
    }

    #[test]
    fn final_states_reject_every_move() {
        type Move = fn(&mut Reservation) -> Result<()>;
        let moves: [(&str, Move); 3] = [
            ("consume", |r| r.consume()),
            ("expire", |r| r.expire(at(u64::MAX))),
            ("cancel", |r| r.cancel()),
        ];
        for (first_name, first) in moves {
            for (second_name, second) in moves {
                let mut r = active();
                first(&mut r).unwrap();
                let settled = r.state();
                assert!(settled.is_final());
                let err = second(&mut r).unwrap_err();
                assert!(
                    matches!(err, ModelError::InvalidTransition { .. }),
                    "{first_name} then {second_name}"
                );
                assert_eq!(r.state(), settled, "{first_name} then {second_name}");
            }
        }
    }

    #[test]
    fn expiring_a_final_reservation_early_reports_the_state_not_the_time() {
        let mut r = active();
        r.consume().unwrap();
        assert_eq!(
            r.expire(at(0)).unwrap_err(),
            ModelError::InvalidTransition {
                from: "consumed".into(),
                to: "expired".into()
            }
        );
    }

    #[test]
    fn backfill_admits_boundary() {
        let window = BackfillWindow {
            domain: DomainId::new(0),
            free_until: at(1_000),
            gpus: 4,
        };
        let ms = DurationMs::from_millis;
        // Time: finishing exactly at free_until is allowed.
        assert!(window.admits(ms(100), at(899), 4));
        assert!(window.admits(ms(100), at(900), 4));
        assert!(!window.admits(ms(100), at(901), 4));
        assert!(window.admits(ms(0), at(1_000), 1));
        assert!(!window.admits(ms(0), at(1_001), 1));
        // GPUs.
        assert!(window.admits(ms(1), at(0), 3));
        assert!(window.admits(ms(1), at(0), 4));
        assert!(!window.admits(ms(1), at(0), 5));
        // A finish time past the end of time does not fit.
        let forever = BackfillWindow {
            free_until: at(u64::MAX),
            ..window
        };
        assert!(forever.admits(ms(1), at(u64::MAX - 1), 1));
        assert!(!forever.admits(ms(2), at(u64::MAX - 1), 1));
    }
}
