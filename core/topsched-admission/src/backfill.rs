//! Who may use reserved capacity until it is needed.
//!
//! A reservation holds capacity that is, for a while, not in use: the
//! workload it is for starts only when enough has drained. A workload
//! that will be gone by then can run on it meanwhile and delay nobody.
//! [`BackfillAdvisor::grant`] says which reservations a waiting workload
//! may disregard on those terms, and by when it must be finished.
//!
//! # The rule
//!
//! For each reservation that holds at `now`, is not the workload's own
//! and claims a domain with GPUs the workload can run on:
//!
//! * A workload that says how long it runs may disregard the
//!   reservation if it would finish no later than the reservation's
//!   expected start: `now + expected_runtime ≤ expected_start`. One that
//!   would run longer may not, preemptible or not: it has said it needs
//!   the time.
//! * A workload that does not say how long it runs may disregard the
//!   reservation only if it is preemptible, and only before the
//!   expected start: it can be stopped when the capacity is needed.
//!
//! The grant's `must_finish_by` is the earliest expected start among
//! the reservations it disregards: the time at which the first of them
//! needs its capacity back. A workload granted without an expected
//! runtime is to be preempted then.
//!
//! A grant is permission, not capacity. Whether the GPUs are there is
//! for the placer to find, on a view of the cluster without the
//! disregarded reservations. [`BackfillAdvisor::windows`] says how much
//! is free in each reserved domain and until when.

use topsched_index::ClusterSnapshot;
use topsched_model::ids::{DomainId, ReservationId, Timestamp};
use topsched_model::reservation::{BackfillWindow, Reservation};
use topsched_topology::Topology;

use crate::queue::PendingEntry;

/// The reservations a workload may disregard, and until when.
///
/// See the [module documentation](self#the-rule).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BackfillGrant {
    /// The reservations the workload may place as if they were not
    /// there, sorted by ID.
    pub ignore_reservations: Vec<ReservationId>,
    /// When the workload must have given the capacity back: the earliest
    /// expected start among those reservations. `None` if it may
    /// disregard none.
    pub must_finish_by: Option<Timestamp>,
}

impl BackfillGrant {
    /// Whether the grant allows nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ignore_reservations.is_empty()
    }
}

/// Lets workloads use reserved capacity that would otherwise stand idle.
///
/// See the [module documentation](self).
#[derive(Clone, Copy, Debug, Default)]
pub struct BackfillAdvisor;

impl BackfillAdvisor {
    /// The reservations among `reservations` that `entry` may disregard
    /// if it starts at `now`.
    ///
    /// `snapshot` says which reservations concern the entry at all: one
    /// whose domains hold no GPU of a model the entry can run on is not
    /// in its way and is not listed. A claim on a domain the topology
    /// does not have is ignored.
    #[must_use]
    pub fn grant(
        entry: &PendingEntry,
        reservations: &[Reservation],
        snapshot: &ClusterSnapshot,
        now: Timestamp,
    ) -> BackfillGrant {
        let topology: &Topology = snapshot.topology();
        let capacity = snapshot.capacity();
        let in_the_way = |held: &Reservation| {
            held.claims().iter().any(|claim| {
                topology.domain(claim.domain()).is_some()
                    && entry
                        .demand_models
                        .iter()
                        .any(|model| capacity.total(claim.domain(), model) > 0)
            })
        };
        let gone_by = |start: Timestamp| match entry.expected_runtime {
            // The window's own test, for a workload of any size.
            Some(runtime) => BackfillWindow {
                domain: topology.root(),
                free_until: start,
                gpus: 0,
            }
            .admits(runtime, now, 0),
            None => entry.preemptible && now < start,
        };

        let mut grant = BackfillGrant::default();
        for held in reservations {
            if !held.is_active_at(now) || held.workload() == &entry.workload {
                continue;
            }
            if in_the_way(held) && gone_by(held.expected_start()) {
                grant.ignore_reservations.push(held.id().clone());
                let start = held.expected_start();
                grant.must_finish_by = Some(grant.must_finish_by.map_or(start, |by| by.min(start)));
            }
        }
        grant.ignore_reservations.sort_unstable();
        grant.ignore_reservations.dedup();
        grant
    }

    /// The capacity that can be backfilled: one window for every domain
    /// that a reservation holding at `now` claims, sorted by domain.
    ///
    /// A window is free until the earliest expected start among the
    /// reservations that claim its domain, and holds the GPUs, of every
    /// model, that are free in the domain now. A window whose time has
    /// come admits nothing, and is listed all the same. Claims on
    /// domains the topology does not have are left out.
    #[must_use]
    pub fn windows(
        reservations: &[Reservation],
        snapshot: &ClusterSnapshot,
        now: Timestamp,
    ) -> Vec<BackfillWindow> {
        let topology: &Topology = snapshot.topology();
        let mut starts: Vec<(DomainId, Timestamp)> = reservations
            .iter()
            .filter(|held| held.is_active_at(now))
            .flat_map(|held| {
                held.claims()
                    .iter()
                    .map(|claim| (claim.domain(), held.expected_start()))
            })
            .filter(|&(domain, _)| topology.domain(domain).is_some())
            .collect();
        // Sorted by domain and then by start: the first of a domain is
        // its earliest.
        starts.sort_unstable();
        starts.dedup_by_key(|&mut (domain, _)| domain);
        starts
            .into_iter()
            .map(|(domain, free_until)| BackfillWindow {
                domain,
                free_until,
                gpus: snapshot.capacity().free_all_models(domain),
            })
            .collect()
    }
}
