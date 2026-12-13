//! Capacity held for a workload that cannot start yet.
//!
//! A large workload on a busy cluster can wait for ever: whenever a few
//! GPUs come free, something smaller takes them, and the many GPUs it
//! needs are never free at once. [`ReservationPlanner::plan`] ends the
//! wait. It works out where and when enough capacity comes free and
//! returns a [`Reservation`] for it. Once the reservation is in the
//! snapshot, other workloads may not take the capacity it claims, and
//! the workload starts when the GPUs have drained.
//!
//! # Where and when
//!
//! Every domain at the levels of [`SEARCH_LEVELS`] is a candidate. For
//! each:
//!
//! * **Free now** is its [`placeable`](topsched_index::fragmentation::placeable)
//!   GPUs of the model in groups of `group_size`, less what active
//!   reservations of other workloads claim there, in it and around it.
//! * **The release timeline** is the running workloads of that model
//!   with GPUs inside the domain, each with the time it is expected to
//!   give them up ([`release_estimate`]).
//! * **The earliest start** `T` is the first time at which what is free
//!   plus what has been released by then holds the workload. Released
//!   GPUs are counted where they are, so that eight GPUs coming free on
//!   eight nodes do not pass for a group of eight.
//!
//! The domain with the earliest `T` is chosen; of several, the
//! narrowest, then the one with the lowest ID. The reservation claims
//! `entry.gpus` GPUs in it, is expected to start at `T` and lapses at
//! `T +` [`reservation_slip_tolerance`](AdmissionConfig::reservation_slip_tolerance).
//!
//! # What a claim holds, and what it does not
//!
//! A claim is a number of GPUs in a domain: other workloads may not
//! take the domain's free GPUs below it. It does not say *which* GPUs.
//! For a workload that needs its GPUs in groups the estimate counts
//! whole groups, but the claim cannot hold them: a small workload
//! admitted on what is free beyond the claim may land in an NVLink
//! domain that was expected to drain. The start then slips, the
//! reservation stops standing and is replaced. With single GPUs
//! (`group_size` 1) this cannot happen, and a reservation's expected
//! start is met exactly as long as the workloads that run end when they
//! said they would.
//!
//! # Release estimates
//!
//! A running workload is expected to give up its GPUs
//!
//! * when its checkpoint grace is up, if it has been told to stop;
//! * otherwise at its `expected_end`, or, if it did not say how long it
//!   runs, [`default_runtime_estimate`](AdmissionConfig::default_runtime_estimate)
//!   after it started;
//! * and if that time has passed and it is still there, one slip
//!   tolerance from now. The estimate is then renewed every time it is
//!   asked for, so a workload that never ends keeps pushing a
//!   reservation back: reservations cannot make room, only wait for it.
//!   Making room is what the
//!   [preemption planner](crate::preemption) is for.
//!
//! # A workload that already has a reservation
//!
//! The plan is made as if it had none. Then:
//!
//! * **Keep** the reservation if it still stands: it holds at `now`, it
//!   claims the workload's GPUs in one domain, that domain is still
//!   expected to have room before the reservation lapses, and no domain
//!   would start the workload earlier than promised by more than the
//!   slip tolerance.
//! * **Replace** it otherwise: its start has slipped out of reach, a
//!   much earlier start has turned up, or its time is up.
//!
//! Keeping a reservation that still stands, rather than chasing every
//! small improvement, is what makes its expected start a promise: the
//! backfill advisor lets other workloads use the capacity until then.
//!
//! # Reservations of other workloads
//!
//! Only those in `existing` that hold at `now` count. They are read from
//! `existing`, not from the snapshot, so that a caller can plan against
//! reservations it has not committed yet.
//!
//! # Seniority
//!
//! A new reservation is planned around every reservation there is: it
//! claims room beside theirs. So it must not, in turn, hold them up. A
//! reservation is *senior* to those made after it ([`seniority`]), and
//! capacity held by a junior reservation does not count against the
//! workload of a senior one:
//!
//! * whether a workload's reservation still stands is judged against
//!   the reservations senior to it only;
//! * [`standing_against`] gives the reservations that hold capacity
//!   against a workload, which is what the admission decision and the
//!   preemption planner count;
//! * [`ReservationPlanner::yielding`] gives those that do not, for the
//!   scheduling cycle to leave out of the view it places the workload
//!   on.
//!
//! Without this, two large workloads waiting at once would each wait
//! for room beside the other's claim, and the first would start only
//! when there was room for both.
//!
//! Plan the workloads of a cycle one after another, each against the
//! reservations made so far. Of two reservations made at the same
//! instant, the one with the earlier expected start is the senior.

use topsched_index::ClusterSnapshot;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DomainId, ReservationId, Timestamp, WorkloadId};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_topology::Topology;

use crate::domains::{vacated, GroupCapacity, SEARCH_LEVELS};
use crate::queue::{PendingEntry, QueueState, RunningEntry};
use crate::AdmissionConfig;

/// What to do about a workload's reservation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReservationAction {
    /// The workload has no reservation: make this one.
    Create(Reservation),
    /// The workload's reservation still stands.
    Keep(ReservationId),
    /// The workload's reservation no longer fits: cancel `old`, or
    /// expire it if its time is up, and make `new`.
    Replace {
        /// The reservation to end.
        old: ReservationId,
        /// The reservation to make in its place.
        new: Reservation,
    },
    /// Nothing can be reserved, and why. A reservation the workload
    /// already has is left as it is.
    None(Reason),
}

/// What reservations are ranked by, the senior first: when they were
/// made, then their expected start, then their ID. See
/// [the module documentation](self#seniority).
#[must_use]
pub fn seniority(reservation: &Reservation) -> (Timestamp, Timestamp, &ReservationId) {
    (
        reservation.created_at(),
        reservation.expected_start(),
        reservation.id(),
    )
}

/// The reservations among `reservations` that hold capacity against
/// `workload` at `now`: those of other workloads that hold at `now`
/// and, if the workload has a reservation of its own that holds, are
/// senior to it. See [the module documentation](self#seniority).
pub fn standing_against<'a>(
    reservations: impl IntoIterator<Item = &'a Reservation>,
    workload: &WorkloadId,
    now: Timestamp,
) -> Vec<&'a Reservation> {
    let holding: Vec<&Reservation> = reservations
        .into_iter()
        .filter(|held| held.is_active_at(now))
        .collect();
    let own = holding
        .iter()
        .filter(|held| held.workload() == workload)
        .map(|held| seniority(held))
        .min();
    holding
        .iter()
        .copied()
        .filter(|held| held.workload() != workload)
        .filter(|held| own.is_none_or(|own| seniority(held) < own))
        .collect()
}

/// When `running` is expected to give up its GPUs, as seen at `now`. See
/// [the module documentation](self#release-estimates). Never before
/// `now`.
#[must_use]
pub fn release_estimate(
    running: &RunningEntry,
    config: &AdmissionConfig,
    now: Timestamp,
) -> Timestamp {
    let later = |by| {
        now.checked_add(by)
            .unwrap_or(Timestamp::from_millis(u64::MAX))
    };
    let planned = running.expected_end.or_else(|| {
        running
            .started_at
            .checked_add(config.default_runtime_estimate)
    });
    let planned = match planned {
        Some(end) if end > now => end,
        // Overdue, or too far off to say.
        Some(_) => later(config.reservation_slip_tolerance),
        None => Timestamp::from_millis(u64::MAX),
    };
    if running.preemption_pending {
        planned.min(later(running.checkpoint_grace))
    } else {
        planned
    }
}

/// An ID for a reservation of `entry` made at `now` that none of
/// `existing` has: `rsv-<workload>-<now>`, with the workload's name cut
/// short if the ID would be too long, and a number after it if the ID
/// is taken.
#[must_use]
pub fn fresh_id(entry: &PendingEntry, existing: &[Reservation], now: Timestamp) -> ReservationId {
    const LONGEST: usize = topsched_model::ids::MAX_NAME_LEN;
    let name = entry.workload.as_str();
    for attempt in 0u32.. {
        let tail = match attempt {
            0 => format!("-{}", now.as_millis()),
            n => format!("-{}-{n}", now.as_millis()),
        };
        // Names are ASCII, so bytes are characters. Whatever the cut,
        // the ID starts with a letter and ends with a digit.
        let room = LONGEST.saturating_sub("rsv-".len() + tail.len());
        let id = format!("rsv-{}{tail}", &name[..name.len().min(room)]);
        if let Ok(id) = ReservationId::new(id) {
            if existing.iter().all(|held| held.id() != &id) {
                return id;
            }
        }
    }
    unreachable!("some attempt number gives an ID nobody has")
}

/// Plans reservations for workloads that cannot start.
///
/// See the [module documentation](self).
#[derive(Clone, Copy, Debug, Default)]
pub struct ReservationPlanner;

impl ReservationPlanner {
    /// Plans a reservation of `entry.gpus` GPUs of `model`, in groups of
    /// `group_size`, for `entry` at `now`.
    ///
    /// * `running` holds the workloads that run; their allocations are
    ///   looked up in `snapshot`. A running workload whose allocation the
    ///   snapshot does not have is left out of the timeline.
    /// * `existing` holds the reservations there are, the workload's own
    ///   among them if it has one.
    ///
    /// Nothing is changed: the caller commits the action.
    ///
    /// [`ReservationAction::None`] carries
    ///
    /// * `INSUFFICIENT_CAPACITY` if no domain is ever expected to have
    ///   room: with everything that runs gone, too few GPUs of the model
    ///   would be left beside what is reserved for others;
    /// * `CONSTRAINT_UNSATISFIABLE` if a reservation cannot be made for
    ///   the entry at all: it asks for no GPUs, or its start is too far
    ///   off to write down.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn plan(
        entry: &PendingEntry,
        model: &GpuModel,
        group_size: u32,
        snapshot: &ClusterSnapshot,
        running: &QueueState,
        existing: &[Reservation],
        config: &AdmissionConfig,
        now: Timestamp,
    ) -> ReservationAction {
        let topology: &Topology = snapshot.topology();
        let need = entry.gpus;
        let own = existing
            .iter()
            .filter(|held| held.state() == ReservationState::Active)
            .filter(|held| held.workload() == &entry.workload)
            .min_by_key(|held| (held.expected_start(), held.id().clone()));

        // The release timeline, earliest first.
        let mut releases: Vec<(Timestamp, DomainId, u32)> = Vec::new();
        for run in running.running().values() {
            if &run.model != model {
                continue;
            }
            let Some(allocation) = snapshot.allocation(&run.allocation) else {
                continue;
            };
            let at = release_estimate(run, config, now);
            releases.extend(
                vacated(snapshot, allocation, model)
                    .into_iter()
                    .map(|(nvlink, gpus)| (at, nvlink, gpus)),
            );
        }
        releases.sort_unstable();

        // A new reservation is junior to all there are: it is planned
        // beside every claim of another workload that holds.
        let others = existing
            .iter()
            .filter(|held| held.is_active_at(now) && held.workload() != &entry.workload);
        let fresh = Starts::along(snapshot, model, group_size, need, &releases, others, now);
        let best = SEARCH_LEVELS
            .into_iter()
            .flat_map(|level| topology.domains_at(level).iter().map(move |&d| (level, d)))
            .filter_map(|(level, domain)| Some((fresh.start_in(domain)?, level, domain)))
            // The narrowest level is the greatest.
            .min_by_key(|&(start, level, domain)| (start, std::cmp::Reverse(level), domain));
        let Some((start, level, domain)) = best else {
            return ReservationAction::None(
                Reason::new(ReasonCode::InsufficientCapacity).with_detail(format!(
                    "no domain is expected to have {need} GPUs of {model} in groups of {} \
                     beside what is reserved for other workloads",
                    group_size.max(1)
                )),
            );
        };

        if let Some(held) = own {
            // The reservation it has is judged against its seniors only.
            let seniors = standing_against(existing, &entry.workload, now)
                .into_iter()
                .filter(|other| seniority(other) < seniority(held));
            let standing =
                Starts::along(snapshot, model, group_size, need, &releases, seniors, now);
            if Self::still_stands(held, need, start, &standing, config, now) {
                return ReservationAction::Keep(held.id().clone());
            }
        }

        let made = DomainClaim::new(domain, need).and_then(|claim| {
            let expires = start.checked_add(config.reservation_slip_tolerance);
            Reservation::new(
                fresh_id(entry, existing, now),
                entry.workload.clone(),
                vec![claim],
                now,
                start,
                // Too late to write down: refused below as inconsistent.
                expires.unwrap_or(start),
                ReservationState::Active,
            )
        });
        let new = match made {
            Ok(new) => new,
            Err(error) => {
                let mut reason = Reason::new(ReasonCode::ConstraintUnsatisfiable)
                    .with_detail(format!("no reservation can be made: {error}"))
                    .in_domain(domain);
                reason.level = Some(level);
                return ReservationAction::None(reason);
            }
        };
        match own {
            Some(held) => ReservationAction::Replace {
                old: held.id().clone(),
                new,
            },
            None => ReservationAction::Create(new),
        }
    }

    /// Whether the workload's reservation `held` still stands: `standing`
    /// holds the starts with its seniors' claims counted, `best_start`
    /// the start a new reservation would get. See
    /// [the module documentation](self#a-workload-that-already-has-a-reservation).
    fn still_stands(
        held: &Reservation,
        need: u32,
        best_start: Timestamp,
        standing: &Starts<'_>,
        config: &AdmissionConfig,
        now: Timestamp,
    ) -> bool {
        let [claim] = held.claims() else {
            return false;
        };
        if !held.is_active_at(now) || claim.gpus() != need {
            return false;
        }
        let on_time = standing
            .start_in(claim.domain())
            .is_some_and(|start| start <= held.expires_at());
        let much_earlier = best_start
            .checked_add(config.reservation_slip_tolerance)
            .is_some_and(|by| by < held.expected_start());
        on_time && !much_earlier
    }

    /// The reservations among `existing` that hold at `now`, are another
    /// workload's and do not hold capacity against `workload`: those
    /// junior to its own. Sorted by ID; empty for a workload without a
    /// reservation that holds. See
    /// [the module documentation](self#seniority).
    #[must_use]
    pub fn yielding(
        workload: &WorkloadId,
        existing: &[Reservation],
        now: Timestamp,
    ) -> Vec<ReservationId> {
        let standing = standing_against(existing, workload, now);
        let mut yielding: Vec<ReservationId> = existing
            .iter()
            .filter(|held| held.is_active_at(now) && held.workload() != workload)
            .filter(|held| !standing.iter().any(|other| other.id() == held.id()))
            .map(|held| held.id().clone())
            .collect();
        yielding.sort_unstable();
        yielding.dedup();
        yielding
    }
}

/// When each candidate domain first has room for a workload, along a
/// release timeline and beside a set of claims.
struct Starts<'a> {
    topology: &'a Topology,
    now: Timestamp,
    /// Per domain at a search level: when the domain, taken alone,
    /// first has room.
    since: Vec<Option<Timestamp>>,
}

impl<'a> Starts<'a> {
    /// Follows `releases`, which are sorted by time, from what is free
    /// at `now`, with the claims of `others` held against the workload.
    fn along<'r>(
        snapshot: &'a ClusterSnapshot,
        model: &GpuModel,
        group_size: u32,
        need: u32,
        releases: &[(Timestamp, DomainId, u32)],
        others: impl IntoIterator<Item = &'r Reservation>,
        now: Timestamp,
    ) -> Self {
        let topology: &Topology = snapshot.topology();
        let claims = others
            .into_iter()
            .flat_map(|held| held.claims())
            .map(|claim| (claim.domain(), claim.gpus()));
        let mut capacity = GroupCapacity::new(snapshot, model, group_size, claims);
        let mut since: Vec<Option<Timestamp>> = vec![None; topology.domain_count()];
        for level in SEARCH_LEVELS {
            for &domain in topology.domains_at(level) {
                if capacity.has_room(domain, need) {
                    since[domain.get() as usize] = Some(now);
                }
            }
        }
        for &(at, nvlink, gpus) in releases {
            capacity.free_up(nvlink, gpus);
            for domain in capacity.around(nvlink) {
                let first = &mut since[domain.get() as usize];
                if first.is_none() && capacity.has_room(domain, need) {
                    *first = Some(at);
                }
            }
        }
        Self {
            topology,
            now,
            since,
        }
    }

    /// When `domain` can start the workload: once it and every domain
    /// around it have room. Capacity only grows along the timeline, so
    /// that is the latest of their times. `None` if one of them never
    /// has, or the topology has no such domain.
    fn start_in(&self, domain: DomainId) -> Option<Timestamp> {
        self.topology.domain(domain)?;
        let mut start = self.now;
        for level in SEARCH_LEVELS {
            if let Some(holder) = self.topology.ancestor(domain, level) {
                start = start.max(self.since[holder.get() as usize]?);
            }
        }
        Some(start)
    }
}
