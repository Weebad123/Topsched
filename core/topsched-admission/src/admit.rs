//! Whether a workload may try placement now.
//!
//! [`AdmissionController::decide`] answers for one pending entry, from
//! what admission knows without placing anything: the queue's rules, its
//! quota and cohort, the workload's admission checks and a count of the
//! free GPUs. [`admit_cycle`] runs it over the entries of a cycle, in
//! the order [`OrderedQueues`] gives them.
//!
//! # The decision
//!
//! The tests run in this order, and the first to fail decides:
//!
//! 1. **The queue.** The entry's queue is registered and allows its
//!    priority class. If not, the workload is Rejected with
//!    `CONSTRAINT_UNSATISFIABLE`.
//! 2. **The models.** Of the models the workload can run on, those the
//!    cluster has too few GPUs of, in use or not, are dropped. If none
//!    is left the workload can never run here: Rejected with
//!    `INSUFFICIENT_CAPACITY`.
//! 3. **Quota.** On some remaining model the queue stays within its
//!    limit, and either its unused guarantee covers the workload or its
//!    cohort can lend the rest ([`CohortView::can_borrow`]). Otherwise
//!    the workload is Blocked on [`BlockKind::Quota`] with
//!    `QUOTA_EXCEEDED`.
//! 4. **Admission checks.** A check that refused the workload rejects
//!    it; one that has not answered blocks it on [`BlockKind::Check`].
//!    Both carry `ADMISSION_CHECK_PENDING`.
//! 5. **Capacity.** On some model that passed quota, the cluster has
//!    enough free GPUs that are not held for another workload
//!    ([`ClusterSnapshot::available_for`]). Otherwise the workload is
//!    Blocked on [`BlockKind::Capacity`] with `INSUFFICIENT_CAPACITY`.
//! 6. **Admit**, with the models that passed quota and capacity and what
//!    the queue would borrow on each.
//!
//! Rejected is final: nothing that changes from cycle to cycle would
//! change the answer. Blocked is for now.
//!
//! The capacity test is a bound. It counts GPUs across the whole cluster
//! and knows nothing of where they are or how they are grouped, so an
//! admitted workload may still fail to place. A workload that fails the
//! test cannot be placed, whatever the placer tried.
//!
//! # Reservations that do not count
//!
//! The capacity test counts the claims of the reservations that hold
//! capacity against the workload
//! ([`standing_against`]). Two
//! kinds that the snapshot counts are given back:
//!
//! * A reservation whose time is up no longer holds capacity
//!   ([`Reservation::is_active_at`](topsched_model::reservation::Reservation::is_active_at)),
//!   though its claims stay in the snapshot until someone expires it.
//! * A reservation made after the workload's own was planned around
//!   it, and does not hold it up: see
//!   [seniority](crate::reservation#seniority).

use std::collections::BTreeSet;

use serde::Serialize;
use topsched_index::ClusterSnapshot;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{Timestamp, WorkloadId};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::reservation::{Reservation, ReservationState};

use crate::cohort::CohortView;
use crate::ordering::OrderedQueues;
pub use crate::queue::CheckState;
use crate::queue::{PendingEntry, QueueRegistry};
use crate::quota::QuotaLedger;
use crate::reservation::standing_against;
use crate::GpuDemand;

/// What a blocked workload waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BlockKind {
    /// Its queue's quota, or what the queue's cohort can lend.
    Quota,
    /// Free GPUs.
    Capacity,
    /// An admission check that has not answered.
    Check,
}

/// Whether a workload may try placement now.
///
/// See the [module documentation](self#the-decision).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AdmissionDecision {
    /// It may.
    Admit {
        /// The models it may be placed on: those that passed quota and
        /// capacity. Never empty.
        model_candidates: BTreeSet<GpuModel>,
        /// Per candidate on which the queue's unused guarantee does not
        /// cover the workload: the GPUs it would borrow from its cohort.
        borrowed: GpuDemand,
    },
    /// Not now.
    Blocked {
        /// What it waits for.
        kind: BlockKind,
        /// Why, for the workload's reason trail.
        reason: Reason,
    },
    /// Not ever, as things stand.
    Rejected(Reason),
}

impl AdmissionDecision {
    /// Whether the workload was admitted.
    #[must_use]
    pub fn is_admit(&self) -> bool {
        matches!(self, Self::Admit { .. })
    }

    /// The reason the workload was not admitted, if it was not.
    #[must_use]
    pub fn reason(&self) -> Option<&Reason> {
        match self {
            Self::Admit { .. } => None,
            Self::Blocked { reason, .. } | Self::Rejected(reason) => Some(reason),
        }
    }

    /// The candidate to try first: the one on which the queue borrows
    /// least, the first in model order among equals. `None` unless the
    /// workload was admitted.
    #[must_use]
    pub fn preferred_model(&self) -> Option<&GpuModel> {
        let Self::Admit {
            model_candidates,
            borrowed,
        } = self
        else {
            return None;
        };
        model_candidates
            .iter()
            .min_by_key(|&model| borrowed.get(model).copied().unwrap_or(0))
    }
}

fn blocked(kind: BlockKind, code: ReasonCode, detail: String) -> AdmissionDecision {
    AdmissionDecision::Blocked {
        kind,
        reason: Reason::new(code).with_detail(detail),
    }
}

fn rejected(code: ReasonCode, detail: String) -> AdmissionDecision {
    AdmissionDecision::Rejected(Reason::new(code).with_detail(detail))
}

/// The free GPUs of `model` in the whole cluster that `workload` may
/// take at `now`: those not held for another workload by a reservation
/// that holds capacity against it.
fn available(
    snapshot: &ClusterSnapshot,
    model: &GpuModel,
    workload: &WorkloadId,
    now: Timestamp,
) -> u32 {
    let root = snapshot.topology().root();
    let sum = |sum: u32, held: &Reservation| sum.saturating_add(held.total_gpus());
    let counted = standing_against(snapshot.reservations().values(), workload, now)
        .into_iter()
        .fold(0, sum);
    // What the snapshot counts against the workload: every claim of
    // another workload's reservation that has not been ended.
    let in_snapshot = snapshot
        .reservations()
        .values()
        .filter(|held| held.state() == ReservationState::Active && held.workload() != workload)
        .fold(0, sum);
    if counted == in_snapshot {
        return snapshot.available_for(root, model, workload);
    }
    snapshot.free(root, model).saturating_sub(counted)
}

/// Decides whether a pending workload may try placement.
///
/// See the [module documentation](self).
#[derive(Clone, Copy, Debug, Default)]
pub struct AdmissionController;

impl AdmissionController {
    /// Decides for `entry` at `now`.
    ///
    /// * `registry` holds the entry's queue; `ledger` and `cohorts` what
    ///   the queues hold. `cohorts` must be a view of that ledger.
    /// * `snapshot` is the cluster the workload would be placed on.
    ///
    /// Nothing is changed.
    ///
    /// # Panics
    ///
    /// Never for an entry and a snapshot that exist: a model the cluster
    /// does not have counts as having no GPUs.
    #[must_use]
    pub fn decide(
        entry: &PendingEntry,
        registry: &QueueRegistry,
        ledger: &QuotaLedger,
        cohorts: &CohortView<'_>,
        snapshot: &ClusterSnapshot,
        now: Timestamp,
    ) -> AdmissionDecision {
        Self::decide_beside(
            entry,
            registry,
            ledger,
            cohorts,
            snapshot,
            now,
            &GpuDemand::new(),
        )
    }

    /// As [`decide`](Self::decide), with `taken` GPUs of each model
    /// already given to workloads admitted earlier in the cycle.
    pub(crate) fn decide_beside(
        entry: &PendingEntry,
        registry: &QueueRegistry,
        ledger: &QuotaLedger,
        cohorts: &CohortView<'_>,
        snapshot: &ClusterSnapshot,
        now: Timestamp,
        taken: &GpuDemand,
    ) -> AdmissionDecision {
        let gpus = entry.gpus;

        // 1. The queue.
        let Some(queue) = registry.get(&entry.queue) else {
            return rejected(
                ReasonCode::ConstraintUnsatisfiable,
                format!("queue {} is not registered", entry.queue),
            );
        };
        if !queue.allows(&entry.class) {
            return rejected(
                ReasonCode::ConstraintUnsatisfiable,
                format!(
                    "queue {} does not allow priority class {}",
                    entry.queue, entry.class
                ),
            );
        }

        // 2. The models the cluster has enough of.
        let root = snapshot.topology().root();
        let capacity = snapshot.capacity();
        let large_enough: Vec<&GpuModel> = entry
            .demand_models
            .iter()
            .filter(|model| capacity.total(root, model) >= gpus)
            .collect();
        if large_enough.is_empty() {
            return rejected(
                ReasonCode::InsufficientCapacity,
                format!("the cluster does not have {gpus} GPUs of any model the workload accepts"),
            );
        }

        // 3. Quota.
        let within_quota: Vec<&GpuModel> = large_enough
            .into_iter()
            .filter(|model| cohorts.can_borrow(&entry.queue, model, gpus))
            .collect();
        if within_quota.is_empty() {
            let over_limit = entry
                .demand_models
                .iter()
                .all(|model| !ledger.within_limit(&entry.queue, model, gpus));
            let detail = if over_limit {
                format!(
                    "{gpus} more GPUs would take queue {} over its limit",
                    entry.queue
                )
            } else {
                format!(
                    "{gpus} GPUs are more than queue {} is guaranteed and its cohort can lend",
                    entry.queue
                )
            };
            return blocked(BlockKind::Quota, ReasonCode::QuotaExceeded, detail);
        }

        // 4. Admission checks.
        let named = |state: CheckState| {
            entry
                .admission_checks
                .iter()
                .find(|&(_, &found)| found == state)
                .map(|(name, _)| name)
        };
        if let Some(check) = named(CheckState::Rejected) {
            return rejected(
                ReasonCode::AdmissionCheckPending,
                format!("admission check {check} rejected the workload"),
            );
        }
        if let Some(check) = named(CheckState::Pending) {
            return blocked(
                BlockKind::Check,
                ReasonCode::AdmissionCheckPending,
                format!("admission check {check} has not answered"),
            );
        }

        // 5. Capacity.
        let model_candidates: BTreeSet<GpuModel> = within_quota
            .into_iter()
            .filter(|model| {
                let free = available(snapshot, model, &entry.workload, now);
                let given = taken.get(*model).copied().unwrap_or(0);
                free.saturating_sub(given) >= gpus
            })
            .cloned()
            .collect();
        if model_candidates.is_empty() {
            return blocked(
                BlockKind::Capacity,
                ReasonCode::InsufficientCapacity,
                format!("fewer than {gpus} GPUs are free and not held for another workload"),
            );
        }

        // 6. Admit.
        let borrowed = model_candidates
            .iter()
            .map(|model| {
                let covered = ledger.guaranteed_headroom(&entry.queue, model);
                (model, gpus.saturating_sub(covered))
            })
            .filter(|&(_, beyond)| beyond > 0)
            .map(|(model, beyond)| (model.clone(), beyond))
            .collect();
        AdmissionDecision::Admit {
            model_candidates,
            borrowed,
        }
    }
}

/// Decides the entries of a cycle in order, until `limit` have been
/// admitted or none is left, and returns each entry's decision in the
/// order they were made.
///
/// Each entry is decided by [`AdmissionController::decide`] against the
/// ordering's working ledger, so against what the queues hold with this
/// cycle's admissions counted, and against the free GPUs less what this
/// cycle has admitted already. Two further rules are the ordering's:
///
/// * a candidate model on which the queue would borrow what a lender is
///   itself waiting to use is dropped
///   ([`OrderedQueues::admissible_models`]); a workload left with no
///   candidate is Blocked on quota;
/// * an admission is reported to the ordering at once, charged on the
///   decision's [`preferred_model`](AdmissionDecision::preferred_model),
///   so the queue's next entry competes with what the queue now holds.
///
/// Entries that are not admitted are reported to the ordering as tried.
/// Entries past the `limit`-th admission are left in the ordering,
/// untouched. A `limit` of zero decides nothing.
///
/// Nothing but the ordering is changed: the scheduling cycle places the
/// workloads admitted here and commits what comes of it.
pub fn admit_cycle(
    ordered: &mut OrderedQueues<'_>,
    registry: &QueueRegistry,
    snapshot: &ClusterSnapshot,
    now: Timestamp,
    limit: u32,
) -> Vec<(WorkloadId, AdmissionDecision)> {
    let mut decisions = Vec::new();
    let mut taken = GpuDemand::new();
    let mut admitted = 0u32;
    while admitted < limit {
        let Some(entry) = ordered.next() else { break };
        let mut decision = AdmissionController::decide_beside(
            entry,
            registry,
            ordered.ledger(),
            &ordered.cohorts(),
            snapshot,
            now,
            &taken,
        );
        if let AdmissionDecision::Admit {
            model_candidates,
            borrowed,
        } = &mut decision
        {
            let allowed: BTreeSet<&GpuModel> = ordered.admissible_models(entry).collect();
            model_candidates.retain(|model| allowed.contains(model));
            borrowed.retain(|model, _| allowed.contains(model));
            if model_candidates.is_empty() {
                decision = blocked(
                    BlockKind::Quota,
                    ReasonCode::QuotaExceeded,
                    format!(
                        "what queue {} would borrow is held for the queues that lend it",
                        entry.queue
                    ),
                );
            }
        }
        let charge = decision
            .preferred_model()
            .map(|model| (model.clone(), entry.gpus));
        match ordered.on_tried(&entry.workload, charge.clone()) {
            Ok(()) => {
                if let Some((model, gpus)) = charge {
                    let given = taken.entry(model).or_insert(0);
                    *given = given.saturating_add(gpus);
                    admitted += 1;
                }
            }
            // The ordering allowed the model a moment ago, so this is
            // an overflow of the queue's usage: the workload waits.
            Err(error) => {
                decision = blocked(
                    BlockKind::Quota,
                    ReasonCode::QuotaExceeded,
                    error.to_string(),
                );
            }
        }
        decisions.push((entry.workload.clone(), decision));
    }
    decisions
}
