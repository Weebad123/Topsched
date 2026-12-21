//! What a cycle hands back.
//!
//! A cycle changes nothing. It returns a [`CycleOutput`]: a list of
//! [`CommitUnit`]s, each one decision with everything that has to change
//! for it, and the [`CarryState`] for the next cycle.
//!
//! # Commit units
//!
//! One decision usually changes several things at once. Placing a
//! workload adds an allocation to the cluster, moves the workload from
//! waiting to running, charges its queue's quota and may end a
//! reservation. A [`CommitUnit`] holds them together:
//!
//! * `deltas` change the cluster: the [`ClusterSnapshot`];
//! * `queue_ops` change the queues: the [`QueueState`], the
//!   [`QuotaLedger`] and the [`UsageHistory`];
//! * `notices` are for the world outside: requests to checkpoint, to
//!   release, to rebind.
//!
//! A unit is atomic. [`CommitUnit::commit`] applies its deltas and its
//! queue operations together: if any of them is refused, nothing has
//! changed, in the cluster or in the queues. Notices are sent once the
//! unit has committed.
//!
//! Units are numbered from zero in the order they were decided, and
//! commit in that order: a later unit may build on an earlier one.
//!
//! # Queue operations
//!
//! [`apply_queue_ops`] applies a list of [`QueueOp`]s in order, all or
//! none. The usage history is advanced to the time given before the
//! first [`QueueOp::ChargeUsage`] of the list, and not at all if there
//! is none.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use topsched_admission::{
    AdmissionError, CheckState, PendingEntry, QueueState, QuotaLedger, RunningEntry, SavedWorkload,
    UsageHistory,
};
use topsched_index::{ClusterSnapshot, Delta, DeltaBatch};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{
    AllocationId, GpuId, QueueId, ReservationId, Revision, Timestamp, WorkloadId,
};
use topsched_model::reasons::{Reason, ReasonTrail};

use crate::explain::DecisionRecord;
use crate::inputs::CarryState;
use crate::CycleError;

/// One change to the queues, the quota ledger or the usage history.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QueueOp {
    /// A new workload starts waiting.
    Submit(PendingEntry),
    /// Placement was tried for a waiting workload and did not place it.
    RecordAttempt {
        /// The workload.
        workload: WorkloadId,
        /// Why it was not placed.
        trail: ReasonTrail,
        /// When it was tried.
        at: Timestamp,
    },
    /// A waiting workload starts to run.
    Start {
        /// The workload.
        workload: WorkloadId,
        /// How it runs.
        running: RunningEntry,
    },
    /// A running workload ended.
    Finish {
        /// The workload.
        workload: WorkloadId,
        /// When it ended.
        at: Timestamp,
    },
    /// A running workload goes back to waiting: it was preempted, or
    /// its allocation was rolled back.
    Requeue {
        /// The workload.
        workload: WorkloadId,
        /// When its run ended.
        at: Timestamp,
    },
    /// A waiting workload is withdrawn.
    Withdraw {
        /// The workload.
        workload: WorkloadId,
    },
    /// A running workload holds another number of GPUs: it was
    /// resized, or gave up a GPU that failed. The queue's quota is
    /// brought in line by [`ChargeQuota`](Self::ChargeQuota) and
    /// [`ReleaseQuota`](Self::ReleaseQuota) beside it; this keeps the
    /// workload's own entry, which a ledger is recounted from, saying
    /// the same.
    Resize {
        /// The workload.
        workload: WorkloadId,
        /// The GPUs of its model it holds now, hot spares included.
        gpus: u32,
    },
    /// An admission check of a waiting workload answered.
    SetCheck {
        /// The workload.
        workload: WorkloadId,
        /// The check's name.
        check: String,
        /// Its answer.
        state: CheckState,
    },
    /// A queue used GPU time, which counts in its fair-share standing.
    ChargeUsage {
        /// The queue.
        queue: QueueId,
        /// The GPU model used.
        model: GpuModel,
        /// How much, in GPU-milliseconds.
        gpu_ms: u64,
    },
    /// A queue holds more GPUs.
    ChargeQuota {
        /// The queue.
        queue: QueueId,
        /// The GPU model.
        model: GpuModel,
        /// How many more.
        gpus: u32,
    },
    /// A queue holds fewer GPUs.
    ReleaseQuota {
        /// The queue.
        queue: QueueId,
        /// The GPU model.
        model: GpuModel,
        /// How many fewer.
        gpus: u32,
    },
}

impl QueueOp {
    /// The operation's name as serialized, for example
    /// `record-attempt`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Submit(_) => "submit",
            Self::RecordAttempt { .. } => "record-attempt",
            Self::Start { .. } => "start",
            Self::Finish { .. } => "finish",
            Self::Requeue { .. } => "requeue",
            Self::Withdraw { .. } => "withdraw",
            Self::Resize { .. } => "resize",
            Self::SetCheck { .. } => "set-check",
            Self::ChargeUsage { .. } => "charge-usage",
            Self::ChargeQuota { .. } => "charge-quota",
            Self::ReleaseQuota { .. } => "release-quota",
        }
    }

    /// The workload the operation changes, if it changes one.
    #[must_use]
    pub fn workload(&self) -> Option<&WorkloadId> {
        match self {
            Self::Submit(entry) => Some(&entry.workload),
            Self::RecordAttempt { workload, .. }
            | Self::Start { workload, .. }
            | Self::Finish { workload, .. }
            | Self::Requeue { workload, .. }
            | Self::Withdraw { workload }
            | Self::Resize { workload, .. }
            | Self::SetCheck { workload, .. } => Some(workload),
            Self::ChargeUsage { .. } | Self::ChargeQuota { .. } | Self::ReleaseQuota { .. } => None,
        }
    }

    /// The queue the operation charges, if it charges one.
    #[must_use]
    pub fn queue(&self) -> Option<&QueueId> {
        match self {
            Self::ChargeUsage { queue, .. }
            | Self::ChargeQuota { queue, .. }
            | Self::ReleaseQuota { queue, .. } => Some(queue),
            _ => None,
        }
    }
}

impl fmt::Display for QueueOp {
    /// The operation's kind and what it is applied to, for example
    /// `start train-1` or `charge-quota research`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.kind())?;
        if let Some(workload) = self.workload() {
            write!(f, " {workload}")?;
        }
        if let Some(queue) = self.queue() {
            write!(f, " {queue}")?;
        }
        Ok(())
    }
}

/// What was saved of the state before a list of operations, to put
/// back if one of them is refused. Only what the operations touch is
/// saved: the cost does not grow with the queues.
#[derive(Default)]
struct Undo {
    /// Each workload touched, as it was before the first operation on
    /// it.
    workloads: BTreeMap<WorkloadId, SavedWorkload>,
    /// The ledger as it was, if an operation charged or released quota.
    quota: Option<QuotaLedger>,
    /// The history as it was, if an operation charged usage.
    history: Option<UsageHistory>,
}

impl Undo {
    fn roll_back(
        self,
        queues: &mut QueueState,
        quota: &mut QuotaLedger,
        history: &mut UsageHistory,
    ) {
        for (id, saved) in self.workloads {
            queues.restore(&id, saved);
        }
        if let Some(saved) = self.quota {
            *quota = saved;
        }
        if let Some(saved) = self.history {
            *history = saved;
        }
    }
}

/// Applies one operation, saving what it touches in `undo` first.
fn apply_one(
    queues: &mut QueueState,
    quota: &mut QuotaLedger,
    history: &mut UsageHistory,
    op: &QueueOp,
    now: Timestamp,
    undo: &mut Undo,
) -> Result<(), AdmissionError> {
    if let Some(id) = op.workload() {
        if !undo.workloads.contains_key(id) {
            undo.workloads.insert(id.clone(), queues.save(id));
        }
    }
    match op {
        QueueOp::Submit(entry) => queues.submit(entry.clone()),
        QueueOp::RecordAttempt {
            workload,
            trail,
            at,
        } => queues.record_attempt(workload, trail.clone(), *at),
        QueueOp::Start { workload, running } => queues.start(workload, running.clone()),
        QueueOp::Finish { workload, at } => queues.finish(workload, *at).map(|_| ()),
        QueueOp::Requeue { workload, at } => queues.requeue(workload, *at).map(|_| ()),
        QueueOp::Withdraw { workload } => queues.withdraw(workload).map(|_| ()),
        QueueOp::Resize { workload, gpus } => queues.set_held(workload, *gpus),
        QueueOp::SetCheck {
            workload,
            check,
            state,
        } => queues.set_check(workload, check.clone(), *state),
        QueueOp::ChargeUsage {
            queue,
            model,
            gpu_ms,
        } => {
            // The history takes any queue; the ledger knows which exist.
            if !quota.has_queue(queue) {
                return Err(AdmissionError::UnknownQueue(queue.clone()));
            }
            if undo.history.is_none() {
                undo.history = Some(history.clone());
                // Usage counts as of the history's last update.
                history.advance(now);
            }
            history.charge(queue, model, *gpu_ms);
            Ok(())
        }
        QueueOp::ChargeQuota { queue, model, gpus } => {
            undo.quota.get_or_insert_with(|| quota.clone());
            quota.charge(queue, model, *gpus)
        }
        QueueOp::ReleaseQuota { queue, model, gpus } => {
            undo.quota.get_or_insert_with(|| quota.clone());
            quota.release(queue, model, *gpus)
        }
    }
}

/// Applies `ops` in order to the queues, the ledger and the history:
/// all of them, or none.
///
/// `now` is the time usage is charged at: the history is advanced to it
/// before the first [`QueueOp::ChargeUsage`]. Operations that carry a
/// time of their own use that.
///
/// # Errors
///
/// If an operation is refused, everything is put back as it was before
/// the call, and the error says which operation and why:
///
/// * [`CycleError::Overflow`] if a queue's usage would overflow;
/// * [`CycleError::InconsistentInputs`] for every other refusal: a
///   workload that is not in the state the operation needs, a queue
///   that is not known, a release of more than is held. The text
///   starts with the operation's position in `ops` and what it is.
pub fn apply_queue_ops(
    queues: &mut QueueState,
    quota: &mut QuotaLedger,
    history: &mut UsageHistory,
    ops: &[QueueOp],
    now: Timestamp,
) -> Result<(), CycleError> {
    let mut undo = Undo::default();
    for (index, op) in ops.iter().enumerate() {
        if let Err(error) = apply_one(queues, quota, history, op, now, &mut undo) {
            undo.roll_back(queues, quota, history);
            return Err(match error {
                AdmissionError::Overflow(what) => CycleError::Overflow(what),
                other => {
                    CycleError::InconsistentInputs(format!("queue op {index} ({op}): {other}"))
                }
            });
        }
    }
    Ok(())
}

/// Something the world outside the scheduler is asked to do, or told.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Notice {
    /// A workload should checkpoint, and acknowledge it, by a deadline.
    CheckpointRequested {
        /// The workload.
        workload: WorkloadId,
        /// When it is stopped whether it has acknowledged or not.
        deadline: Timestamp,
        /// Why it is asked.
        reason: Reason,
    },
    /// A workload is being preempted for another.
    PreemptRequested {
        /// The workload that is stopped.
        victim: WorkloadId,
        /// The allocation it gives up.
        allocation: AllocationId,
        /// The workload the room is made for.
        requester: WorkloadId,
        /// When the victim is stopped.
        deadline: Timestamp,
    },
    /// The resources of an allocation should be torn down.
    ReleaseRequested {
        /// The allocation.
        allocation: AllocationId,
    },
    /// The processes of an allocation must be bound afresh: its GPUs
    /// changed.
    RebindRequired {
        /// The allocation.
        allocation: AllocationId,
        /// The GPUs it gained.
        added: Vec<GpuId>,
        /// The GPUs it lost.
        removed: Vec<GpuId>,
    },
    /// A reservation was made.
    ReservationCreated(ReservationId),
    /// Something was off and the cycle went on: a signal about
    /// something unknown, a deadline that passed.
    Warning {
        /// A short, stable name for the kind of warning.
        code: String,
        /// What happened.
        detail: String,
    },
}

/// What kind of decision a [`CommitUnit`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecisionKind {
    /// A workload was placed.
    Placed,
    /// A workload stays waiting.
    Pending,
    /// A workload was refused for good.
    Rejected,
    /// Capacity was reserved for a workload.
    Reserved,
    /// A workload was placed on capacity reserved for another.
    Backfilled,
    /// A preemption was planned and its victims told to stop.
    PreemptionPlanned,
    /// The victims of a preemption were stopped.
    PreemptionExecuted,
    /// An allocation was rolled back before its workload ran.
    RolledBack,
    /// An allocation was released.
    Released,
    /// A running workload was resized.
    Resized,
    /// A hot spare took over from a failed GPU.
    SpareSwapped,
    /// A workload was withdrawn.
    Withdrawn,
    /// An allocation moved on in its lifecycle.
    LifecycleAdvanced,
}

impl DecisionKind {
    /// Every kind, in declaration order.
    pub const ALL: [Self; 13] = [
        Self::Placed,
        Self::Pending,
        Self::Rejected,
        Self::Reserved,
        Self::Backfilled,
        Self::PreemptionPlanned,
        Self::PreemptionExecuted,
        Self::RolledBack,
        Self::Released,
        Self::Resized,
        Self::SpareSwapped,
        Self::Withdrawn,
        Self::LifecycleAdvanced,
    ];

    /// The kind's name as serialized, for example `preemption-planned`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Placed => "placed",
            Self::Pending => "pending",
            Self::Rejected => "rejected",
            Self::Reserved => "reserved",
            Self::Backfilled => "backfilled",
            Self::PreemptionPlanned => "preemption-planned",
            Self::PreemptionExecuted => "preemption-executed",
            Self::RolledBack => "rolled-back",
            Self::Released => "released",
            Self::Resized => "resized",
            Self::SpareSwapped => "spare-swapped",
            Self::Withdrawn => "withdrawn",
            Self::LifecycleAdvanced => "lifecycle-advanced",
        }
    }
}

impl fmt::Display for DecisionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One decision, with everything that has to change for it. See
/// [the module documentation](self#commit-units).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitUnit {
    /// The unit's number within its cycle, from zero.
    pub seq: u32,
    /// The workload the decision is about, if it is about one.
    pub workload: Option<WorkloadId>,
    /// What kind of decision it is.
    pub kind: DecisionKind,
    /// The changes to the cluster, in the order they apply.
    pub deltas: Vec<Delta>,
    /// The changes to the queues, in the order they apply.
    pub queue_ops: Vec<QueueOp>,
    /// What to tell the world outside once the unit has committed.
    pub notices: Vec<Notice>,
}

impl CommitUnit {
    /// Commits the unit: applies its deltas to `snapshot`, taking the
    /// cluster to `revision`, and its queue operations to the queues,
    /// the ledger and the history, at `now`. Returns the new snapshot.
    ///
    /// All of it or none: the deltas apply as one
    /// [`DeltaBatch`], which the snapshot takes whole or not at all,
    /// and the queue operations by [`apply_queue_ops`]. If either is
    /// refused, `snapshot` is still the cluster, since no new one is
    /// returned, and the queues are as they were.
    ///
    /// A unit without deltas still takes the cluster to `revision`.
    ///
    /// # Errors
    ///
    /// * [`CycleError::Delta`] if the cluster refused the deltas, or
    ///   `revision` is not above the snapshot's.
    /// * As [`apply_queue_ops`] for the queue operations.
    pub fn commit(
        &self,
        snapshot: &ClusterSnapshot,
        queues: &mut QueueState,
        quota: &mut QuotaLedger,
        history: &mut UsageHistory,
        revision: Revision,
        now: Timestamp,
    ) -> Result<ClusterSnapshot, CycleError> {
        let batch = DeltaBatch {
            revision,
            deltas: self.deltas.clone(),
        };
        // The snapshot is not changed by this: a new one comes back.
        let next = snapshot.apply(&batch)?;
        // If this fails it has undone itself, and `next` is dropped.
        apply_queue_ops(queues, quota, history, &self.queue_ops, now)?;
        Ok(next)
    }
}

/// What a cycle counted while it ran. Every counter stops at
/// `u64::MAX`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CycleMetrics {
    /// The work done, in the units the policy's
    /// [`max_cycle_work_units`](crate::PolicyConfig::max_cycle_work_units)
    /// bounds.
    pub work_units: u64,
    /// Signals that changed something.
    pub signals_applied: u64,
    /// Warnings raised.
    pub warnings: u64,
    /// Workloads admitted to try placement.
    pub admitted: u64,
    /// Workloads placed.
    pub placed: u64,
    /// Workloads left waiting.
    pub pending: u64,
    /// Workloads refused for good.
    pub rejected: u64,
    /// Reservations made or replaced.
    pub reservations: u64,
    /// Workloads placed on reserved capacity.
    pub backfills: u64,
    /// Preemptions planned.
    pub preemptions_planned: u64,
    /// Preemptions carried out.
    pub preemptions_executed: u64,
    /// Allocations rolled back.
    pub rollbacks: u64,
    /// Allocations released.
    pub releases: u64,
    /// Workloads resized.
    pub resizes: u64,
    /// The work done in each phase of the cycle, by the phase's name.
    /// The values add up to `work_units`.
    pub phase_work_units: BTreeMap<&'static str, u64>,
}

impl CycleMetrics {
    /// Counts `units` of work done in `phase`: in `work_units` and in
    /// the phase's own counter.
    pub fn charge(&mut self, phase: &'static str, units: u64) {
        self.work_units = self.work_units.saturating_add(units);
        let of_phase = self.phase_work_units.entry(phase).or_insert(0);
        *of_phase = of_phase.saturating_add(units);
    }
}

/// Everything a cycle hands back. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CycleOutput {
    /// The revision of the snapshot the cycle read: its decisions hold
    /// for a cluster at this revision.
    pub revision_base: Revision,
    /// The decisions, in the order they were made and must commit.
    pub units: Vec<CommitUnit>,
    /// Why each decision came out as it did: one record per unit, in
    /// the same order.
    pub records: Vec<DecisionRecord>,
    /// What is left for the next cycle.
    pub carry: CarryState,
    /// What the cycle counted.
    pub metrics: CycleMetrics,
    /// The [fingerprint](crate::PolicySet::fingerprint) of the policy
    /// the cycle ran under.
    pub policy_fingerprint: u64,
}

impl CycleOutput {
    /// Checks the output's own shape:
    ///
    /// * the units are numbered from zero without gaps, in order;
    /// * there is one record per unit, in the same order, of the same
    ///   kind and about the same workload, made under the output's
    ///   policy and for the output's revision;
    /// * every record passes [`DecisionRecord::validate`]: a Pending,
    ///   Rejected or Reserved decision carries a reason.
    ///
    /// # Errors
    ///
    /// Returns [`CycleError::InconsistentInputs`] naming the first unit
    /// or record that is out of line.
    pub fn validate(&self) -> Result<(), CycleError> {
        let out_of_line = |what: String| Err(CycleError::InconsistentInputs(what));
        for (position, unit) in self.units.iter().enumerate() {
            if u32::try_from(position) != Ok(unit.seq) {
                return out_of_line(format!(
                    "the unit at position {position} has number {}",
                    unit.seq
                ));
            }
        }
        if self.records.len() != self.units.len() {
            return out_of_line(format!(
                "there are {} records for {} units",
                self.records.len(),
                self.units.len()
            ));
        }
        for (unit, record) in self.units.iter().zip(&self.records) {
            if (unit.kind, &unit.workload) != (record.kind, &record.workload) {
                return out_of_line(format!(
                    "the record of unit {} is of another kind or workload than the unit",
                    unit.seq
                ));
            }
            if record.policy_fingerprint != self.policy_fingerprint
                || record.revision != self.revision_base
            {
                return out_of_line(format!(
                    "the record of unit {} is of another policy or revision than the output",
                    unit.seq
                ));
            }
            record.validate()?;
        }
        Ok(())
    }
}
