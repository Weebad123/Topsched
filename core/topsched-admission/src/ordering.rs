//! The order in which waiting workloads try placement.
//!
//! [`OrderedQueues::build`] puts every pending entry of a [`QueueState`]
//! in one order:
//!
//! 1. the highest [effective priority](crate::aging::effective_priority)
//!    first;
//! 2. then the entry whose queue has the lowest
//!    [standing](crate::fairshare::standing_bp);
//! 3. then by the [`OrderingPolicy`] of the entry's queue;
//! 4. then by workload ID.
//!
//! [`OrderedQueues::build_ranked`] puts a *tie rank* between the third
//! key and the fourth: a number per workload, given by the caller,
//! that decides between entries equal in everything above it. With
//! ranks drawn at random it breaks ties fairly instead of by name; with
//! the same rank for all, which is what [`OrderedQueues::build`] gives,
//! it changes nothing.
//!
//! Entries with an admission check that has not passed may not try
//! placement at all: they are left out, and listed by
//! [`held_back`](OrderedQueues::held_back).
//!
//! # Progressive filling
//!
//! The order is not fixed when it is built. The caller takes one entry
//! with [`next`](OrderedQueues::next), tries to place it, and reports
//! what came of it with [`on_tried`](OrderedQueues::on_tried). An
//! admission is charged to the entry's queue at once, in a copy of the
//! ledger that the ordering keeps; the queue's standing rises, and its
//! remaining entries fall back behind those of queues that have had
//! less. Capacity that frees up is thereby shared out a workload at a
//! time, each going to the queue that is furthest below its share.
//!
//! # Guarantees come before borrowing
//!
//! Standing alone would let a queue that has had little borrow the
//! unused guarantee of a queue that has had much, cycle after cycle,
//! while the lender's own workloads wait behind it in the order. So an
//! admission that borrows may take only what the lenders cannot use
//! themselves this cycle. For each other queue of the cohort that still
//! has entries waiting in the order, the GPUs of its unused guarantee
//! that those entries ask for are *protected*, provided the smallest of
//! them fits what is unused; a borrower may take
//!
//! ```text
//! available(cohort) − Σ over the other members of protected
//! ```
//!
//! and no more. A queue's own guarantee is never withheld from it. Once
//! a lender's entries have all been tried, what it did not take is free
//! to be borrowed by the entries that come after.
//!
//! [`admissible_models`](OrderedQueues::admissible_models) says which
//! models an entry could be admitted on under these rules, and
//! [`on_tried`](OrderedQueues::on_tried) refuses an admission that
//! breaks them: no admission of the cycle takes a queue above its limit,
//! borrows more than its cohort has to lend, or borrows what a lender is
//! waiting to use.
//!
//! # Cost
//!
//! Building sorts the entries of each queue once: O(n log n) for n
//! entries. Since every entry of a queue has the same standing, only the
//! first remaining entry of each queue competes: taking an entry and
//! reporting on it cost O(log q) for q queues, however many entries
//! there are. Checking an admission that borrows also looks at each
//! queue of the cohort once.
//!
//! # Policies of different queues
//!
//! When two entries of different queues tie on priority and standing,
//! their policy keys are compared as they are, though a FIFO key is a
//! submission time and a least-attained-service key a GPU time. The
//! order is still total and the same on every run.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{QueueId, Timestamp, WorkloadId};

use crate::aging::effective_priority;
use crate::cohort::CohortView;
use crate::fairshare::{standing_bp, UsageHistory};
use crate::queue::{PendingEntry, PriorityRegistry, QueueRegistry, QueueState};
use crate::quota::QuotaLedger;
use crate::{AdmissionConfig, AdmissionError, GpuDemand};

/// How the entries of one queue are ordered among themselves, after
/// priority.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OrderingPolicy {
    /// First come, first served: by submission time, then workload ID.
    #[default]
    Fifo,
    /// The workload that has had the least GPU time first: by
    /// `attained_gpu_ms`, then submission time, then workload ID.
    LeastAttainedService,
}

impl OrderingPolicy {
    /// What the policy orders `entry` by, lowest first. Entries with
    /// equal keys are ordered by workload ID.
    #[must_use]
    pub fn key(self, entry: &PendingEntry) -> (u64, u64) {
        let submitted = entry.submitted_at.as_millis();
        match self {
            Self::Fifo => (submitted, 0),
            Self::LeastAttainedService => (entry.attained_gpu_ms, submitted),
        }
    }
}

/// One entry and what it is ordered by within its queue.
#[derive(Clone, Copy, Debug)]
struct Item<'a> {
    priority: i64,
    key: (u64, u64),
    /// The caller's tie rank: decides between entries equal in the
    /// keys before it.
    tie: u64,
    entry: &'a PendingEntry,
}

/// The entries of one queue, best first, and where the queue stands.
#[derive(Clone, Debug)]
struct Lane<'a> {
    queue: &'a QueueId,
    weight: u32,
    standing: u64,
    items: Vec<Item<'a>>,
    /// The index of the first entry not yet handed out.
    cursor: usize,
    /// `smallest_from[i]` is the fewest GPUs any of `items[i..]` asks
    /// for; `u32::MAX` past the end.
    smallest_from: Vec<u32>,
    /// Per GPU model: the GPUs asked for by the entries that could run
    /// on it and have not been reported on.
    waiting: BTreeMap<&'a GpuModel, u64>,
    /// The GPUs of the entries handed out and not yet reported on.
    flying: Vec<u32>,
}

impl Lane<'_> {
    /// The GPUs of `model` this queue's waiting entries could still take
    /// of an unused guarantee of `headroom`: nothing if even the
    /// smallest of them is larger.
    fn protected(&self, model: &GpuModel, headroom: u32) -> u64 {
        let remaining = self.smallest_from[self.cursor];
        let smallest = self.flying.iter().copied().fold(remaining, u32::min);
        if smallest > headroom {
            return 0;
        }
        let waiting = self.waiting.get(model).copied().unwrap_or(0);
        waiting.min(u64::from(headroom))
    }
}

/// The first remaining entry of a lane, as the lanes are ordered:
/// priority (highest first), standing, policy key, tie rank, workload
/// ID, and the lane's index.
type Head<'a> = (Reverse<i64>, u64, (u64, u64), u64, &'a WorkloadId, usize);

/// The pending entries of a cycle, in the order they try placement.
///
/// See the [module documentation](self). It is also an [`Iterator`] over
/// the entries; `while let Some(entry) = order.next()` leaves room to
/// call [`on_tried`](Self::on_tried) between entries.
#[derive(Clone, Debug)]
pub struct OrderedQueues<'a> {
    queues: &'a QueueRegistry,
    history: &'a UsageHistory,
    capacity: &'a GpuDemand,
    config: &'a AdmissionConfig,
    /// The ledger given to `build`, plus this cycle's admissions.
    ledger: QuotaLedger,
    lanes: Vec<Lane<'a>>,
    /// The lane of each queue that has one.
    lane_of: BTreeMap<&'a QueueId, usize>,
    /// Per cohort: the lanes of its queues.
    cohort_lanes: BTreeMap<&'a str, Vec<usize>>,
    heads: BTreeSet<Head<'a>>,
    /// Entries handed out and not yet reported on, with their lane.
    /// Only looked up, never iterated: its order decides nothing.
    in_flight: HashMap<&'a WorkloadId, (usize, &'a PendingEntry)>,
    held_back: Vec<&'a WorkloadId>,
    remaining: usize,
}

impl<'a> OrderedQueues<'a> {
    /// Orders the pending entries of `state` as of `now`.
    ///
    /// * `priorities` and `config` give each entry its effective
    ///   priority, and `config` each queue its policy.
    /// * `queues`, `ledger`, `history` and `capacity` give each queue its
    ///   standing. `capacity` is the GPUs of each model in the cluster.
    ///
    /// None of them is changed, then or later: the ordering works on a
    /// copy of the ledger.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownQueue`] if an entry waits in a
    /// queue that `queues` or `ledger` does not have.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        state: &'a QueueState,
        priorities: &PriorityRegistry,
        queues: &'a QueueRegistry,
        ledger: &QuotaLedger,
        history: &'a UsageHistory,
        capacity: &'a GpuDemand,
        config: &'a AdmissionConfig,
        now: Timestamp,
    ) -> Result<Self, AdmissionError> {
        Self::build_ranked(
            state,
            priorities,
            queues,
            ledger,
            history,
            capacity,
            config,
            now,
            &|_| 0,
        )
    }

    /// As [`build`](Self::build), with `tie_rank` deciding between
    /// entries that are equal in priority, standing and policy key: the
    /// lower rank goes first, and the workload ID decides only between
    /// equal ranks. See the [module documentation](self).
    ///
    /// # Errors
    ///
    /// As [`build`](Self::build).
    #[allow(clippy::too_many_arguments)]
    pub fn build_ranked(
        state: &'a QueueState,
        priorities: &PriorityRegistry,
        queues: &'a QueueRegistry,
        ledger: &QuotaLedger,
        history: &'a UsageHistory,
        capacity: &'a GpuDemand,
        config: &'a AdmissionConfig,
        now: Timestamp,
        tie_rank: &dyn Fn(&WorkloadId) -> u64,
    ) -> Result<Self, AdmissionError> {
        let mut order = Self {
            queues,
            history,
            capacity,
            config,
            ledger: ledger.clone(),
            lanes: Vec::new(),
            lane_of: BTreeMap::new(),
            cohort_lanes: BTreeMap::new(),
            heads: BTreeSet::new(),
            in_flight: HashMap::new(),
            held_back: Vec::new(),
            remaining: 0,
        };
        // One lane per queue with pending entries, in queue order.
        let mut lanes: Vec<Lane<'a>> = Vec::new();
        let mut policies = Vec::new();
        let mut index: BTreeMap<&QueueId, usize> = BTreeMap::new();
        for (queue, ids) in state.queues_with_pending() {
            let weight = queues.queue(queue)?.fair_share_weight();
            if !ledger.has_queue(queue) {
                return Err(AdmissionError::UnknownQueue(queue.clone()));
            }
            index.insert(queue, lanes.len());
            policies.push(config.policy_for(queue));
            lanes.push(Lane {
                queue,
                weight,
                standing: standing_bp(queue, history, ledger, capacity, config, weight),
                items: Vec::with_capacity(ids.len()),
                cursor: 0,
                smallest_from: Vec::new(),
                waiting: BTreeMap::new(),
                flying: Vec::new(),
            });
        }
        // The entries, in one pass over the state in ID order.
        for entry in state.pending().values() {
            let Some(&lane) = index.get(&entry.queue) else {
                continue;
            };
            if !entry.checks_ready() {
                order.held_back.push(&entry.workload);
                continue;
            }
            lanes[lane].items.push(Item {
                priority: effective_priority(entry, priorities, config, now),
                key: policies[lane].key(entry),
                tie: tie_rank(&entry.workload),
                entry,
            });
        }
        for mut lane in lanes {
            if lane.items.is_empty() {
                continue;
            }
            // The ID makes the order total, so an unstable sort is
            // deterministic all the same.
            lane.items.sort_unstable_by(|a, b| {
                (Reverse(a.priority), a.key, a.tie, &a.entry.workload).cmp(&(
                    Reverse(b.priority),
                    b.key,
                    b.tie,
                    &b.entry.workload,
                ))
            });
            lane.smallest_from = vec![u32::MAX; lane.items.len() + 1];
            for (at, item) in lane.items.iter().enumerate().rev() {
                lane.smallest_from[at] = lane.smallest_from[at + 1].min(item.entry.gpus);
                for model in &item.entry.demand_models {
                    *lane.waiting.entry(model).or_default() += u64::from(item.entry.gpus);
                }
            }
            let position = order.lanes.len();
            order.lane_of.insert(lane.queue, position);
            if let Some(cohort) = queues.cohort_of(lane.queue) {
                order.cohort_lanes.entry(cohort).or_default().push(position);
            }
            order.remaining += lane.items.len();
            order.lanes.push(lane);
        }
        for lane in 0..order.lanes.len() {
            order.heads.extend(order.head(lane));
        }
        Ok(order)
    }

    /// The first remaining entry of `lane`, if it has one.
    fn head(&self, lane: usize) -> Option<Head<'a>> {
        let of = &self.lanes[lane];
        let item = of.items.get(of.cursor)?;
        Some((
            Reverse(item.priority),
            of.standing,
            item.key,
            item.tie,
            &item.entry.workload,
            lane,
        ))
    }

    /// The entry [`next`](Self::next) would hand out, without taking it.
    #[must_use]
    pub fn peek(&self) -> Option<&'a PendingEntry> {
        let &(.., lane) = self.heads.first()?;
        let of = &self.lanes[lane];
        of.items.get(of.cursor).map(|item| item.entry)
    }

    /// Takes the next entry in the order: the one to try placement for
    /// now. `None` when every entry has been handed out.
    ///
    /// Report what came of the attempt with
    /// [`on_tried`](Self::on_tried) before taking the next entry, or the
    /// order will not know of the admission.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<&'a PendingEntry> {
        let (.., lane) = self.heads.pop_first()?;
        let of = &mut self.lanes[lane];
        let entry = of.items.get(of.cursor)?.entry;
        of.cursor += 1;
        of.flying.push(entry.gpus);
        self.heads.extend(self.head(lane));
        self.in_flight.insert(&entry.workload, (lane, entry));
        self.remaining -= 1;
        Some(entry)
    }

    /// Reports what came of trying placement for an entry that
    /// [`next`](Self::next) handed out: `admitted` holds the GPU model
    /// and the number of GPUs it was admitted with, or `None` if it was
    /// not admitted.
    ///
    /// An admission is charged to the entry's queue in the working
    /// ledger, and the queue's remaining entries are put where its new
    /// standing places them.
    ///
    /// # Errors
    ///
    /// * [`AdmissionError::UnknownWorkload`] if `id` is not an entry that
    ///   was handed out and has not been reported on.
    /// * [`AdmissionError::Model`] holding a
    ///   [`ModelError::InvalidQuantity`] if the admission is one the
    ///   queue's quota and cohort do not allow, or one that borrows what
    ///   a lender is waiting to use: see [`CohortView::can_borrow`] and
    ///   [the module documentation](self#guarantees-come-before-borrowing).
    ///   Nothing is charged; the entry counts as tried and not admitted.
    pub fn on_tried(
        &mut self,
        id: &WorkloadId,
        admitted: Option<(GpuModel, u32)>,
    ) -> Result<(), AdmissionError> {
        let (lane, entry) = self
            .in_flight
            .remove(id)
            .ok_or_else(|| AdmissionError::UnknownWorkload(id.clone()))?;
        // Tried, the entry no longer waits for anything this cycle.
        let of = &mut self.lanes[lane];
        if let Some(position) = of.flying.iter().position(|&gpus| gpus == entry.gpus) {
            of.flying.swap_remove(position);
        }
        for model in &entry.demand_models {
            if let Some(waiting) = of.waiting.get_mut(model) {
                *waiting = waiting.saturating_sub(u64::from(entry.gpus));
            }
        }
        let Some((model, gpus)) = admitted else {
            return Ok(());
        };
        let (queue, weight) = (self.lanes[lane].queue, self.lanes[lane].weight);
        if !self.may_take(queue, &model, gpus) {
            return Err(ModelError::InvalidQuantity {
                field: "gpus",
                value: u64::from(gpus),
                reason: "is more than the queue's quota and cohort allow",
            }
            .into());
        }
        self.ledger.charge(queue, &model, gpus)?;
        let standing = standing_bp(
            queue,
            self.history,
            &self.ledger,
            self.capacity,
            self.config,
            weight,
        );
        if standing != self.lanes[lane].standing {
            if let Some(old) = self.head(lane) {
                self.heads.remove(&old);
            }
            self.lanes[lane].standing = standing;
            self.heads.extend(self.head(lane));
        }
        Ok(())
    }

    /// Whether `queue` may take `gpus` more GPUs of `model` now: its
    /// quota and cohort allow it, and what it borrows is not what a
    /// lender is waiting to use.
    fn may_take(&self, queue: &QueueId, model: &GpuModel, gpus: u32) -> bool {
        let cohorts = self.cohorts();
        if !cohorts.can_borrow(queue, model, gpus) {
            return false;
        }
        if gpus <= self.ledger.guaranteed_headroom(queue, model) {
            return true;
        }
        // It borrows, so it is in a cohort.
        let Some(cohort) = self.queues.cohort_of(queue) else {
            return false;
        };
        let own = self.lane_of.get(queue);
        let protected: u64 = self
            .cohort_lanes
            .get(cohort)
            .into_iter()
            .flatten()
            .filter(|&lane| Some(lane) != own)
            .map(|&lane| {
                let of = &self.lanes[lane];
                of.protected(model, self.ledger.guaranteed_headroom(of.queue, model))
            })
            .sum();
        u64::from(gpus) <= u64::from(cohorts.available(cohort, model)).saturating_sub(protected)
    }

    /// The models of `entry.demand_models` that the entry's queue could
    /// take `entry.gpus` GPUs of now, with this cycle's admissions
    /// counted: by its quota and its cohort, and without borrowing what a
    /// lender is waiting to use. Empty if the entry cannot be admitted.
    pub fn admissible_models<'e>(
        &'e self,
        entry: &'e PendingEntry,
    ) -> impl Iterator<Item = &'e GpuModel> + 'e {
        entry
            .demand_models
            .iter()
            .filter(move |model| self.may_take(&entry.queue, model, entry.gpus))
    }

    /// The working ledger: the one given to [`build`](Self::build), plus
    /// the admissions reported since.
    #[must_use]
    pub fn ledger(&self) -> &QuotaLedger {
        &self.ledger
    }

    /// The cohorts as the working ledger shows them.
    #[must_use]
    pub fn cohorts(&self) -> CohortView<'_> {
        CohortView::new(self.queues, &self.ledger)
    }

    /// The current standing of `queue`, if it had an entry in the order
    /// when it was built.
    #[must_use]
    pub fn standing(&self, queue: &QueueId) -> Option<u64> {
        self.lane_of
            .get(queue)
            .map(|&lane| self.lanes[lane].standing)
    }

    /// The entries left out because an admission check has not passed,
    /// by ID.
    #[must_use]
    pub fn held_back(&self) -> &[&'a WorkloadId] {
        &self.held_back
    }

    /// How many entries have not been handed out yet.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Whether every entry has been handed out.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.remaining == 0
    }
}

impl<'a> Iterator for OrderedQueues<'a> {
    type Item = &'a PendingEntry;

    fn next(&mut self) -> Option<Self::Item> {
        OrderedQueues::next(self)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
