//! Committed and admissible bandwidth per link.
//!
//! A [`BandwidthLedger`] tracks, for every link, how much bandwidth the
//! allocations occupying the cluster have reserved on it, and refuses a
//! reservation that would push a link past its admissible bandwidth.
//!
//! # Admissible bandwidth
//!
//! ```text
//! admissible(link) = bandwidth_mbps × share / 10 000
//! ```
//!
//! where `share` is the [`IndexConfig`] override for the link's kind if
//! there is one, and `admissible_share_bp` otherwise. Then, by the link's
//! effective placeability in the [`HealthView`]:
//!
//! * Placeable — as above.
//! * Avoid — multiplied by `degraded_share_bp / 10 000`.
//! * Excluded — zero.
//!
//! Each division rounds down. A link's oversubscription plays no part.
//!
//! # Degrading links
//!
//! Health never touches what is committed. When a link degrades, its
//! commitments stay, even if they now exceed what is admissible; the link
//! simply has no headroom until enough is released.

use topsched_model::allocation::BandwidthReservation;
use topsched_model::error::ModelError;
use topsched_model::health::Placeability;
use topsched_model::ids::LinkId;
use topsched_topology::Topology;

use crate::health_view::{Changed, HealthView};
use crate::{at, IndexConfig, IndexError, FULL_SHARE_BP};

/// `amount × share_bp / 10 000`, rounded down. Cannot overflow for a share
/// of at most 10 000.
fn share_of(amount: u64, share_bp: u32) -> u64 {
    let scaled = u128::from(amount) * u128::from(share_bp) / u128::from(FULL_SHARE_BP);
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

/// Committed and admissible bandwidth of every link of a topology.
///
/// See the [module documentation](self) for the rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BandwidthLedger {
    /// Per link: Mbps reserved by occupying allocations.
    committed: Vec<u64>,
    /// Per link: Mbps that may be reserved in its current health.
    admissible: Vec<u64>,
    /// Per link: Mbps that may be reserved while it is Placeable.
    healthy_admissible: Vec<u64>,
    /// The share of `healthy_admissible` left to an Avoid link.
    degraded_share_bp: u32,
}

impl BandwidthLedger {
    /// Builds a ledger for `topology` with nothing committed, taking each
    /// link's placeability from `health`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Model`] if `config` fails
    /// [`IndexConfig::validate`].
    ///
    /// # Panics
    ///
    /// Panics if `health` is not a view of `topology`.
    pub fn new(
        topology: &Topology,
        health: &HealthView,
        config: &IndexConfig,
    ) -> Result<Self, IndexError> {
        config.validate()?;
        let healthy_admissible: Vec<u64> = topology
            .links()
            .map(|link| share_of(link.bandwidth_mbps(), config.share_bp(link.kind())))
            .collect();
        let mut ledger = Self {
            committed: vec![0; healthy_admissible.len()],
            admissible: vec![0; healthy_admissible.len()],
            healthy_admissible,
            degraded_share_bp: config.degraded_share_bp,
        };
        for link in topology.links() {
            ledger.refresh(health, link.id());
        }
        Ok(ledger)
    }

    /// Commits every reservation, or none of them.
    ///
    /// Reservations naming the same link add up.
    ///
    /// # Errors
    ///
    /// * [`IndexError::UnknownComponent`] if a reservation names a link
    ///   the topology does not have.
    /// * [`IndexError::BandwidthExceeded`] listing every link whose
    ///   commitments would exceed its admissible bandwidth.
    ///
    /// Nothing is committed on an error.
    pub fn reserve(&mut self, reservations: &[BandwidthReservation]) -> Result<(), IndexError> {
        if let Some(foreign) = reservations
            .iter()
            .find(|r| r.link().get() as usize >= self.committed.len())
        {
            return Err(IndexError::UnknownComponent(format!(
                "link/{}",
                foreign.link()
            )));
        }
        self.can_reserve(reservations)
            .map_err(|links| IndexError::BandwidthExceeded { links })?;
        for reservation in reservations {
            // Within the admissible bandwidth, so this cannot overflow.
            self.committed[reservation.link().get() as usize] += reservation.mbps();
        }
        Ok(())
    }

    /// Commits every reservation without asking whether it is admissible,
    /// or none of them.
    ///
    /// This is for rebuilding a ledger from allocations that already hold
    /// their bandwidth: a link that degraded after they were admitted keeps
    /// their commitments, so the rebuilt ledger must take them too. New
    /// work goes through [`reserve`](Self::reserve).
    ///
    /// # Errors
    ///
    /// * [`IndexError::UnknownComponent`] if a reservation names a link
    ///   the topology does not have.
    /// * [`IndexError::Model`] if a link's commitments would overflow.
    ///
    /// Nothing is committed on an error.
    pub fn restore(&mut self, reservations: &[BandwidthReservation]) -> Result<(), IndexError> {
        // Check on a running total per link, so that a link named twice
        // is judged on its sum, before anything is written.
        let mut sums: Vec<(LinkId, u64)> = Vec::with_capacity(reservations.len());
        for reservation in reservations {
            let link = reservation.link();
            let committed = *self
                .committed
                .get(link.get() as usize)
                .ok_or_else(|| IndexError::UnknownComponent(format!("link/{link}")))?;
            let position = sums.iter().position(|(other, _)| *other == link);
            let so_far = position.map_or(committed, |at| sums[at].1);
            let sum = so_far.checked_add(reservation.mbps()).ok_or({
                ModelError::InvalidQuantity {
                    field: "mbps",
                    value: reservation.mbps(),
                    reason: "commitments on one link overflow u64",
                }
            })?;
            match position {
                Some(at) => sums[at].1 = sum,
                None => sums.push((link, sum)),
            }
        }
        for (link, sum) in sums {
            self.committed[link.get() as usize] = sum;
        }
        Ok(())
    }

    /// Returns bandwidth committed by [`reserve`](Self::reserve) or
    /// [`restore`](Self::restore).
    ///
    /// Releasing more than a link has committed, or releasing on a link
    /// the topology does not have, is a caller bug: it trips a debug
    /// assertion, and in release builds the commitment stops at zero and
    /// the foreign link is skipped.
    pub fn release(&mut self, reservations: &[BandwidthReservation]) {
        for reservation in reservations {
            let link = reservation.link();
            let Some(committed) = self.committed.get_mut(link.get() as usize) else {
                debug_assert!(false, "releasing bandwidth on unknown link {link}");
                continue;
            };
            debug_assert!(
                *committed >= reservation.mbps(),
                "releasing {} Mbps on link {link}, which has {committed} committed",
                reservation.mbps()
            );
            *committed = committed.saturating_sub(reservation.mbps());
        }
    }

    /// Whether [`reserve`](Self::reserve) would accept `reservations`.
    ///
    /// # Errors
    ///
    /// Returns every link whose commitments would exceed its admissible
    /// bandwidth, sorted, with no duplicates. A link the topology does not
    /// have is among them: nothing can be reserved on it.
    pub fn can_reserve(&self, reservations: &[BandwidthReservation]) -> Result<(), Vec<LinkId>> {
        // Sum the requests per link first, so that a link named twice is
        // judged on its total.
        let mut wanted: Vec<(LinkId, u128)> = reservations
            .iter()
            .map(|r| (r.link(), u128::from(r.mbps())))
            .collect();
        wanted.sort_unstable_by_key(|&(link, _)| link);
        wanted.dedup_by(|next, kept| {
            let same = next.0 == kept.0;
            if same {
                kept.1 += next.1;
            }
            same
        });

        let exceeded: Vec<LinkId> = wanted
            .into_iter()
            .filter(|&(link, mbps)| {
                let index = link.get() as usize;
                match (self.committed.get(index), self.admissible.get(index)) {
                    (Some(&committed), Some(&admissible)) => {
                        u128::from(committed) + mbps > u128::from(admissible)
                    }
                    _ => true,
                }
            })
            .map(|(link, _)| link)
            .collect();
        if exceeded.is_empty() {
            Ok(())
        } else {
            Err(exceeded)
        }
    }

    /// The Mbps that can still be reserved on `link`: admissible minus
    /// committed, stopping at zero.
    ///
    /// # Panics
    ///
    /// Panics if `link` is not from the ledger's topology.
    #[must_use]
    #[track_caller]
    pub fn headroom(&self, link: LinkId) -> u64 {
        self.admissible(link).saturating_sub(self.committed(link))
    }

    /// The Mbps committed on `link`.
    ///
    /// # Panics
    ///
    /// Panics if `link` is not from the ledger's topology.
    #[must_use]
    #[track_caller]
    pub fn committed(&self, link: LinkId) -> u64 {
        *at(&self.committed, link.get())
    }

    /// The Mbps that may be committed on `link` in its current health.
    ///
    /// # Panics
    ///
    /// Panics if `link` is not from the ledger's topology.
    #[must_use]
    #[track_caller]
    pub fn admissible(&self, link: LinkId) -> u64 {
        *at(&self.admissible, link.get())
    }

    /// Picks up the new effective placeability of every link in `changed`.
    /// Commitments are kept as they are.
    ///
    /// # Panics
    ///
    /// Panics if `changed` names a link that is not from the ledger's
    /// topology.
    pub fn on_health_changed(
        &mut self,
        topology: &Topology,
        health: &HealthView,
        changed: &Changed,
    ) {
        debug_assert_eq!(topology.link_count(), self.committed.len());
        for &link in changed.links() {
            self.refresh(health, link);
        }
    }

    /// Recomputes the admissible bandwidth of `link` from its health.
    #[track_caller]
    fn refresh(&mut self, health: &HealthView, link: LinkId) {
        let healthy = *at(&self.healthy_admissible, link.get());
        self.admissible[link.get() as usize] = match health.link(link).0 {
            Placeability::Placeable => healthy,
            Placeability::Avoid => share_of(healthy, self.degraded_share_bp),
            Placeability::Excluded => 0,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_round_down_and_do_not_overflow() {
        assert_eq!(share_of(400_000, 9_000), 360_000);
        assert_eq!(share_of(360_000, 5_000), 180_000);
        assert_eq!(share_of(3, 5_000), 1);
        assert_eq!(share_of(1, 9_999), 0);
        assert_eq!(share_of(7, 0), 0);
        assert_eq!(share_of(u64::MAX, 10_000), u64::MAX);
        assert_eq!(share_of(u64::MAX, 5_000), u64::MAX / 2);
    }
}
