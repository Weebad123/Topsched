//! Whom to stop so that a workload can start.
//!
//! [`PreemptionPlanner::plan`] looks for running workloads that may be
//! stopped for a waiting one, and for the fewest of them, of the least
//! account, that make enough room in one domain. It changes nothing: the
//! caller tells the victims to stop.
//!
//! # Who may be stopped
//!
//! A running workload is eligible if it runs on the model asked for, has
//! not already been told to stop, has run for at least
//! [`min_runtime_before_preemption`](AdmissionConfig::min_runtime_before_preemption),
//! and one of these holds:
//!
//! * **Priority.** It is preemptible, its class value is strictly lower
//!   than the requester's, and the requester's class may preempt. A
//!   workload of equal or higher class is never stopped on priority.
//! * **Reclaim.** The requester's queue would still be within its
//!   guarantee with this workload admitted, the victim's queue is
//!   another queue of the same cohort that holds more than its own
//!   guarantee, and the victim may be reclaimed from
//!   ([`RunningEntry::can_be_reclaimed_from`]). A lender takes back what
//!   is its own, whatever the classes involved.
//!
//!   Reclaim stops taking from a queue once the queue is back within
//!   its guarantee: a victim is taken on reclaim only while its queue,
//!   less the victims already chosen from it, still holds more than it
//!   is guaranteed. A borrower can thus lose at most one workload beyond
//!   what it borrowed.
//!
//! # What a victim loses
//!
//! The work since its last checkpoint, or since it started if it has
//! none: `gpus × (now − (last_checkpoint_at or started_at))`, in
//! GPU-milliseconds.
//!
//! # The search
//!
//! For every domain at the levels of [`SEARCH_LEVELS`]:
//!
//! 1. The eligible victims with GPUs inside it are sorted: the lowest
//!    class value first, then the least lost work, then the fewest GPUs,
//!    then the workload ID.
//! 2. Victims are added in that order until the domain has room: its
//!    GPUs of the model in groups of `group_size`, free or given up,
//!    hold the workload beside what is reserved for others, in the
//!    domain and in every domain around it. A victim's GPUs count where
//!    they are: those outside the domain make no room in it, though
//!    they do in the wider domains around it.
//! 3. The victims are walked in reverse, and each one without which the
//!    domain still has room is dropped. What is left is minimal: no
//!    victim can be spared.
//!
//! Among the domains for which that works, the plan is chosen whose
//! highest victim class is lowest; then the one that loses the least
//! work; then the one with the fewest victims; then the narrowest
//! domain; then the lowest domain ID. A domain that has room without
//! stopping anyone therefore always wins, with a plan that has no
//! victims.
//!
//! # GPUs that are already on their way
//!
//! The GPUs of workloads that have been told to stop count as free. A
//! plan made again before its victims have gone names no further
//! victims for the same room.
//!
//! # What the plan does not know
//!
//! Room is counted as the reservation planner counts it: GPUs in whole
//! groups per domain. A plan says that the count works out, not that the
//! placer will find a placement; a plan with no victims says that the
//! count already works out, so stopping workloads would not help by
//! this measure.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use topsched_index::ClusterSnapshot;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{AllocationId, DomainId, DurationMs, QueueId, Timestamp, WorkloadId};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::cohort::CohortView;
use crate::domains::{vacated, GroupCapacity, SEARCH_LEVELS};
use crate::queue::{PendingEntry, PriorityRegistry, QueueState, RunningEntry};
use crate::quota::QuotaLedger;
use crate::reservation::standing_against;
use crate::AdmissionConfig;

/// Why a victim may be stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PreemptionCause {
    /// The requester's class is higher and may preempt.
    Priority,
    /// The requester's queue takes back capacity it lent.
    Reclaim,
}

/// One workload a plan stops.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Victim {
    /// The workload.
    pub workload: WorkloadId,
    /// The allocation it runs on.
    pub allocation: AllocationId,
    /// The queue it is charged to.
    pub queue: QueueId,
    /// The value of its priority class.
    pub class_value: i32,
    /// The GPUs it holds, everywhere.
    pub gpus: u32,
    /// The work it loses, in GPU-milliseconds.
    pub lost_gpu_ms: u64,
    /// How long it gets to checkpoint before it is stopped.
    pub checkpoint_grace: DurationMs,
    /// Why it may be stopped. A victim eligible on both counts is
    /// stopped on priority.
    pub cause: PreemptionCause,
}

/// The workloads to stop, and the domain they make room in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreemptionPlan {
    /// The domain that has room once the victims are gone.
    pub domain: DomainId,
    /// Its level.
    pub level: TopologyLevel,
    /// The workloads to stop, in the order they were chosen: the lowest
    /// class first. Empty if the domain has room as it is.
    pub victims: Vec<Victim>,
    /// The work all victims lose together, in GPU-milliseconds, stopping
    /// at `u64::MAX`.
    pub lost_gpu_ms: u64,
    /// When the room is expected to be there: `now` plus the longest
    /// checkpoint grace among the victims.
    pub ready_by: Timestamp,
}

impl PreemptionPlan {
    /// Whether the plan stops nobody: the domain has room as it is.
    #[must_use]
    pub fn is_noop(&self) -> bool {
        self.victims.is_empty()
    }
}

/// What preemption can do for a workload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreemptionOutcome {
    /// Stopping these workloads makes room.
    Plan(PreemptionPlan),
    /// No set of workloads that may be stopped makes room, and why.
    NotPossible(Reason),
}

/// The work `running` would lose if it were stopped at `now`, in
/// GPU-milliseconds. See
/// [the module documentation](self#what-a-victim-loses). A checkpoint
/// recorded before the run started does not count; the result stops at
/// `u64::MAX`.
#[must_use]
pub fn lost_work(running: &RunningEntry, now: Timestamp) -> u64 {
    let since = running
        .last_checkpoint_at
        .map_or(running.started_at, |at| at.max(running.started_at));
    now.saturating_sub(since)
        .as_millis()
        .saturating_mul(u64::from(running.gpus))
}

/// A running workload that may be stopped.
struct Candidate<'a> {
    run: &'a RunningEntry,
    /// Eligible on priority; otherwise on reclaim only.
    on_priority: bool,
    lost: u64,
    /// Its GPUs of the model, per NVLink domain.
    gpus: Vec<(DomainId, u32)>,
}

impl Candidate<'_> {
    fn key(&self) -> (i32, u64, u32, &WorkloadId) {
        (
            self.run.class_value,
            self.lost,
            self.run.gpus,
            &self.run.workload,
        )
    }
}

/// What a plan is judged by, lowest first.
type Cost = (i64, u128, usize, Reverse<TopologyLevel>, DomainId);

/// Plans preemptions.
///
/// See the [module documentation](self).
#[derive(Clone, Copy, Debug, Default)]
pub struct PreemptionPlanner;

impl PreemptionPlanner {
    /// Plans the preemptions that make room for `entry.gpus` GPUs of
    /// `model`, in groups of `group_size`, at `now`.
    ///
    /// * `state` holds the workloads that run; their allocations are
    ///   looked up in `snapshot`, and one the snapshot does not have
    ///   cannot be a victim. Reservations are read from the snapshot;
    ///   those that hold capacity against the entry at `now` are left
    ///   alone ([`standing_against`]).
    /// * `ledger` and `cohorts` say what the queues hold; `cohorts` must
    ///   be a view of that ledger. `registry` holds the entry's class.
    ///
    /// [`PreemptionOutcome::NotPossible`] carries
    /// `INSUFFICIENT_CAPACITY`: no domain has room even with every
    /// workload gone that may be stopped, within
    /// [`max_preemption_victims`](AdmissionConfig::max_preemption_victims).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn plan(
        entry: &PendingEntry,
        model: &GpuModel,
        group_size: u32,
        snapshot: &ClusterSnapshot,
        state: &QueueState,
        ledger: &QuotaLedger,
        cohorts: &CohortView<'_>,
        registry: &PriorityRegistry,
        config: &AdmissionConfig,
        now: Timestamp,
    ) -> PreemptionOutcome {
        let topology: &Topology = snapshot.topology();
        let need = entry.gpus;
        let held = standing_against(snapshot.reservations().values(), &entry.workload, now);
        let claims = held
            .iter()
            .flat_map(|held| held.claims())
            .map(|claim| (claim.domain(), claim.gpus()));
        let mut capacity = GroupCapacity::new(snapshot, model, group_size, claims);

        let may_preempt = registry
            .get(&entry.class)
            .is_some_and(|class| class.can_preempt);
        let may_reclaim = ledger.guaranteed_headroom(&entry.queue, model) >= need;

        let mut candidates: Vec<Candidate<'_>> = Vec::new();
        for run in state.running().values() {
            if &run.model != model {
                continue;
            }
            let Some(allocation) = snapshot.allocation(&run.allocation) else {
                continue;
            };
            if run.preemption_pending {
                // On its way out: its GPUs are as good as free.
                for (nvlink, gpus) in vacated(snapshot, allocation, model) {
                    capacity.free_up(nvlink, gpus);
                }
                continue;
            }
            if now.saturating_sub(run.started_at) < config.min_runtime_before_preemption {
                continue;
            }
            let on_priority = may_preempt && run.preemptible && run.class_value < entry.class_value;
            let on_reclaim = may_reclaim
                && run.can_be_reclaimed_from
                && cohorts.lends_to(&entry.queue, &run.queue)
                && cohorts.borrowed(&run.queue, model) > 0;
            if !on_priority && !on_reclaim {
                continue;
            }
            let gpus = vacated(snapshot, allocation, model);
            if gpus.is_empty() {
                continue;
            }
            candidates.push(Candidate {
                run,
                on_priority,
                lost: lost_work(run, now),
                gpus,
            });
        }
        candidates.sort_unstable_by(|a, b| a.key().cmp(&b.key()));

        // Per search-level domain: the candidates with GPUs inside it,
        // in the order of the sort.
        let mut inside: BTreeMap<DomainId, Vec<usize>> = BTreeMap::new();
        for (index, candidate) in candidates.iter().enumerate() {
            for &(nvlink, _) in &candidate.gpus {
                for domain in capacity.around(nvlink) {
                    let list = inside.entry(domain).or_default();
                    if list.last() != Some(&index) {
                        list.push(index);
                    }
                }
            }
        }

        let most = config.max_preemption_victims as usize;
        let mut best: Option<(Cost, DomainId, TopologyLevel, Vec<usize>)> = None;
        for level in SEARCH_LEVELS {
            for &domain in topology.domains_at(level) {
                let listed = inside.get(&domain).map_or(&[][..], Vec::as_slice);
                let chosen = Self::choose(
                    &mut capacity,
                    domain,
                    need,
                    listed,
                    &candidates,
                    ledger,
                    model,
                    most,
                );
                let Some(chosen) = chosen else { continue };
                let of = |index: &usize| &candidates[*index];
                let cost: Cost = (
                    chosen
                        .iter()
                        .map(|i| i64::from(of(i).run.class_value))
                        .max()
                        .unwrap_or(i64::MIN),
                    chosen.iter().map(|i| u128::from(of(i).lost)).sum(),
                    chosen.len(),
                    Reverse(level),
                    domain,
                );
                if best.as_ref().is_none_or(|(least, ..)| cost < *least) {
                    best = Some((cost, domain, level, chosen));
                }
            }
        }

        let Some((_, domain, level, chosen)) = best else {
            let detail = if candidates.is_empty() {
                format!(
                    "no running workload may be stopped for {} GPUs of {model}",
                    need
                )
            } else {
                format!(
                    "stopping every workload that may be stopped leaves no domain with {need} \
                     GPUs of {model} in groups of {}",
                    group_size.max(1)
                )
            };
            return PreemptionOutcome::NotPossible(
                Reason::new(ReasonCode::InsufficientCapacity).with_detail(detail),
            );
        };
        let victims: Vec<Victim> = chosen
            .iter()
            .map(|&index| {
                let candidate = &candidates[index];
                let run = candidate.run;
                Victim {
                    workload: run.workload.clone(),
                    allocation: run.allocation.clone(),
                    queue: run.queue.clone(),
                    class_value: run.class_value,
                    gpus: run.gpus,
                    lost_gpu_ms: candidate.lost,
                    checkpoint_grace: run.checkpoint_grace,
                    cause: if candidate.on_priority {
                        PreemptionCause::Priority
                    } else {
                        PreemptionCause::Reclaim
                    },
                }
            })
            .collect();
        let grace = victims
            .iter()
            .map(|victim| victim.checkpoint_grace)
            .max()
            .unwrap_or(DurationMs::ZERO);
        PreemptionOutcome::Plan(PreemptionPlan {
            domain,
            level,
            lost_gpu_ms: victims
                .iter()
                .fold(0u64, |sum, victim| sum.saturating_add(victim.lost_gpu_ms)),
            ready_by: now
                .checked_add(grace)
                .unwrap_or(Timestamp::from_millis(u64::MAX)),
            victims,
        })
    }

    /// The victims that make room in `domain`: steps 2 and 3 of
    /// [the search](self#the-search). `None` if the candidates `listed`
    /// do not make room. `capacity` is left as it was found.
    #[allow(clippy::too_many_arguments)]
    fn choose(
        capacity: &mut GroupCapacity<'_>,
        domain: DomainId,
        need: u32,
        listed: &[usize],
        candidates: &[Candidate<'_>],
        ledger: &QuotaLedger,
        model: &GpuModel,
        most: usize,
    ) -> Option<Vec<usize>> {
        let mut chosen: Vec<usize> = Vec::new();
        // GPUs the victims chosen so far hold, per queue.
        let mut taken: BTreeMap<&QueueId, u32> = BTreeMap::new();
        let mut listed = listed.iter();
        while !capacity.fits(domain, need) {
            if chosen.len() >= most {
                break;
            }
            let Some(&index) = listed.next() else { break };
            let candidate = &candidates[index];
            let queue = &candidate.run.queue;
            let gone = taken.get(queue).copied().unwrap_or(0);
            let borrowing =
                ledger.in_use(queue, model).saturating_sub(gone) > ledger.guaranteed(queue, model);
            if !candidate.on_priority && !borrowing {
                continue;
            }
            for &(nvlink, gpus) in &candidate.gpus {
                capacity.free_up(nvlink, gpus);
            }
            *taken.entry(queue).or_default() += candidate.run.gpus;
            chosen.push(index);
        }
        let enough = capacity.fits(domain, need);

        // Drop every victim the domain has room without, last first.
        // Dropping one only leaves its queue holding more, so those
        // kept on reclaim are still taken from a queue that borrows.
        let mut kept = Vec::with_capacity(chosen.len());
        for &index in chosen.iter().rev() {
            let candidate = &candidates[index];
            for &(nvlink, gpus) in &candidate.gpus {
                capacity.take_back(nvlink, gpus);
            }
            if enough && !capacity.fits(domain, need) {
                for &(nvlink, gpus) in &candidate.gpus {
                    capacity.free_up(nvlink, gpus);
                }
                kept.push(index);
            }
        }
        // Undo the victims kept, so the next domain starts afresh.
        for &index in &kept {
            for &(nvlink, gpus) in &candidates[index].gpus {
                capacity.take_back(nvlink, gpus);
            }
        }
        kept.reverse();
        enough.then_some(kept)
    }
}
