//! Moving allocations through their lifecycle.
//!
//! An allocation is Committed when the cycle places its workload, and
//! from there on it is the world outside that moves it: the fabric is
//! programmed, the processes are bound, the workload runs, ends and is
//! torn down. The world reports each step with a [`Signal`];
//! [`apply_signal`] turns the signal into the change it means, and
//! [`sweep`] deals with the steps that were never reported.
//!
//! ```text
//!            FabricReady        Bound         Started        JobFinished     ReleaseConfirmed
//! Committed ────────────► FabricReady ───► Bound ───► Running ──────────► Releasing ─────────► Released
//!     │                        │             │                               ▲
//!     └── FabricFailed ────────┴─ BindFailed ┴──► RolledBack                 └── Withdraw, preemption
//! ```
//!
//! Every move goes through [`AllocationState::transition`]: a signal
//! that does not fit the state its allocation is in changes nothing and
//! is answered with a [`Notice::Warning`]. Signals arrive late, twice
//! and out of order; that is normal, and never an error.
//!
//! # What each signal does
//!
//! | Signal | Cluster | Queues |
//! | --- | --- | --- |
//! | `FabricReady` | Committed → FabricReady | |
//! | `Bound` | FabricReady → Bound | |
//! | `Started` | Bound → Running | |
//! | `FabricFailed`, `BindFailed` | → RolledBack | quota released, workload requeued, the failure recorded as its last attempt |
//! | `JobFinished` | Running → Releasing; `ReleaseRequested` | |
//! | `ReleaseConfirmed` | Releasing → Released | workload finished, usage charged, quota released |
//! | `CheckpointAck` | a workload that was asked to stop: Running → Releasing | |
//! | `Withdraw` | a running workload: → Releasing | a waiting workload is removed; a running one is finished at once |
//!
//! A workload that the scheduler asked to stop is not finished when
//! its allocation is released: it goes back to waiting. That holds for
//! the victims of a preemption in flight and for every workload in
//! [`CarryState::requeue_on_release`].
//!
//! Quota and usage follow the allocation, not the queue entry: what is
//! released and charged is counted from the GPUs the allocation holds
//! when it ends, model by model, so that an allocation that was resized
//! is accounted for as it is.
//!
//! # Deadlines
//!
//! The states that wait for a signal have a deadline, kept in
//! [`CarryState::deadlines`]:
//!
//! | State | Timeout | When it passes |
//! | --- | --- | --- |
//! | Committed | [`fabric_ready_timeout`](crate::PolicyConfig::fabric_ready_timeout) | rolled back |
//! | FabricReady | [`bind_timeout`](crate::PolicyConfig::bind_timeout) | rolled back |
//! | Releasing | [`release_timeout`](crate::PolicyConfig::release_timeout) | released by force, with a warning |
//!
//! [`on_commit`] sets the first; each signal sets the next. [`sweep`]
//! acts on those that have passed, gives a deadline to any allocation
//! that should have one and has none, and removes allocations that
//! ended more than
//! [`retain_terminal_for`](crate::PolicyConfig::retain_terminal_for) ago.

use topsched_admission::{GpuDemand, QueueState};
use topsched_index::{ClusterSnapshot, Delta, DeltaBatch};
use topsched_model::allocation::{Allocation, AllocationState};
use topsched_model::ids::{AllocationId, DurationMs, GpuId, Timestamp, WorkloadId};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::reservation::ReservationState;

use crate::decisions::{CommitUnit, DecisionKind, Notice, QueueOp};
use crate::explain::Draft;
use crate::inputs::{CarryState, Signal};
use crate::policy::PolicySet;
use crate::CycleError;

/// The code of the warning for a signal about an allocation the
/// snapshot does not have.
pub const WARN_UNKNOWN_ALLOCATION: &str = "unknown-allocation";
/// The code of the warning for a signal about a workload that neither
/// waits nor runs.
pub const WARN_UNKNOWN_WORKLOAD: &str = "unknown-workload";
/// The code of the warning for a signal that does not fit the state
/// its allocation is in.
pub const WARN_OUT_OF_ORDER: &str = "out-of-order-signal";
/// The code of the warning for an allocation released by force.
pub const WARN_RELEASE_FORCED: &str = "release-forced";

fn later(now: Timestamp, by: DurationMs) -> Timestamp {
    now.checked_add(by)
        .unwrap_or(Timestamp::from_millis(u64::MAX))
}

/// Applies `deltas` to `working` in place, as one batch at the next
/// revision, and hands them back.
pub(crate) fn apply_deltas(
    working: &mut ClusterSnapshot,
    deltas: Vec<Delta>,
) -> Result<Vec<Delta>, CycleError> {
    let revision = working
        .revision()
        .checked_next()
        .ok_or(CycleError::Overflow("revision"))?;
    let batch = DeltaBatch { revision, deltas };
    working.apply_in_place(&batch)?;
    Ok(batch.deltas)
}

/// The GPUs among `gpus` of each model. GPUs the topology does not
/// have are not counted.
pub(crate) fn gpus_by_model(
    snapshot: &ClusterSnapshot,
    gpus: impl IntoIterator<Item = GpuId>,
) -> GpuDemand {
    let topology = snapshot.topology();
    let mut counts = GpuDemand::new();
    for gpu in gpus {
        if let Some(device) = topology.gpu(gpu) {
            *counts.entry(device.spec.model().clone()).or_insert(0) += 1;
        }
    }
    counts
}

/// Registers the first deadline of an allocation that was just
/// committed: it must be reported FabricReady within the policy's
/// [`fabric_ready_timeout`](crate::PolicyConfig::fabric_ready_timeout).
pub fn on_commit(
    carry: &mut CarryState,
    allocation: &AllocationId,
    now: Timestamp,
    policy: &PolicySet,
) {
    let deadline = later(now, policy.config().fabric_ready_timeout);
    carry
        .deadlines
        .insert(allocation.clone(), (AllocationState::Committed, deadline));
}

/// What became of a signal.
pub(crate) enum Handled {
    /// It changed something: here is the unit.
    Unit(Draft),
    /// It did not fit: here is the warning.
    Warning(Draft),
    /// It changed the carried state and nothing else.
    Absorbed,
    /// It changed nothing and needs no answer.
    Nothing,
    /// It is not a lifecycle signal.
    NotMine,
}

pub(crate) fn warning(code: &str, workload: Option<WorkloadId>, detail: String) -> Draft {
    let mut draft = Draft::new(DecisionKind::LifecycleAdvanced, workload).note(detail.clone());
    draft.unit.notices.push(Notice::Warning {
        code: code.to_owned(),
        detail,
    });
    draft
}

/// The live allocation the queues say `workload` runs on.
fn running_allocation<'a>(
    working: &'a ClusterSnapshot,
    queues: &QueueState,
    workload: &WorkloadId,
) -> Option<&'a Allocation> {
    let run = queues.running().get(workload)?;
    working.allocation(&run.allocation)
}

/// Moves `allocation` to `next` in `working`, through
/// [`AllocationState::transition`], and appends the delta to `draft`.
fn move_to(
    working: &mut ClusterSnapshot,
    allocation: &AllocationId,
    next: AllocationState,
    draft: &mut Draft,
) -> Result<(), String> {
    let Some(found) = working.allocation(allocation) else {
        return Err(format!("allocation {allocation} is not in the snapshot"));
    };
    found
        .state()
        .transition(next)
        .map_err(|error| format!("allocation {allocation}: {error}"))?;
    let delta = Delta::SetAllocationState {
        id: allocation.clone(),
        state: next,
    };
    let applied = apply_deltas(working, vec![delta])
        .map_err(|error| format!("allocation {allocation}: {error}"))?;
    draft.unit.deltas.extend(applied);
    Ok(())
}

/// Whether the queues say `allocation` is what its workload runs on.
pub(crate) fn runs_on(queues: &QueueState, allocation: &Allocation) -> bool {
    queues
        .running()
        .get(allocation.workload())
        .is_some_and(|run| &run.allocation == allocation.id())
}

/// The queue operations for a workload whose allocation gives up its
/// GPUs for good: the workload is finished, or requeued; its queue is
/// charged for the GPU time and gets its quota back. Nothing if the
/// queues do not say the workload runs on `allocation`.
fn release_ops(
    working: &ClusterSnapshot,
    queues: &QueueState,
    allocation: &Allocation,
    requeue: bool,
    now: Timestamp,
) -> Vec<QueueOp> {
    if !runs_on(queues, allocation) {
        return Vec::new();
    }
    let workload = allocation.workload().clone();
    let run = &queues.running()[&workload];
    let ran = now.saturating_sub(run.started_at).as_millis();
    let held = gpus_by_model(working, allocation.gpus());
    let mut ops = vec![if requeue {
        QueueOp::Requeue { workload, at: now }
    } else {
        QueueOp::Finish { workload, at: now }
    }];
    for (model, &gpus) in &held {
        ops.push(QueueOp::ChargeUsage {
            queue: run.queue.clone(),
            model: model.clone(),
            gpu_ms: u64::from(gpus).saturating_mul(ran),
        });
    }
    for (model, gpus) in held {
        ops.push(QueueOp::ReleaseQuota {
            queue: run.queue.clone(),
            model,
            gpus,
        });
    }
    ops
}

/// The queue operations for a workload whose allocation is abandoned
/// before it ran: its queue gets its quota back and the workload goes
/// back to waiting, with `reason` as its last attempt; or is finished,
/// if it is `withdrawn`. Nothing if the queues do not say the workload
/// runs on `allocation`.
fn rollback_ops(
    working: &ClusterSnapshot,
    queues: &QueueState,
    allocation: &Allocation,
    reason: &Reason,
    withdrawn: bool,
    now: Timestamp,
) -> Vec<QueueOp> {
    if !runs_on(queues, allocation) {
        return Vec::new();
    }
    let workload = allocation.workload().clone();
    let queue = &queues.running()[&workload].queue;
    let mut ops: Vec<QueueOp> = gpus_by_model(working, allocation.gpus())
        .into_iter()
        .map(|(model, gpus)| QueueOp::ReleaseQuota {
            queue: queue.clone(),
            model,
            gpus,
        })
        .collect();
    if withdrawn {
        ops.push(QueueOp::Finish { workload, at: now });
    } else {
        // A workload has to wait again before an attempt can be
        // recorded for it.
        ops.push(QueueOp::Requeue {
            workload: workload.clone(),
            at: now,
        });
        ops.push(QueueOp::RecordAttempt {
            workload,
            trail: ReasonTrail::from(vec![reason.clone()]),
            at: now,
        });
    }
    ops
}

/// Forgets what is carried about a workload that no longer runs.
fn forget_stops(carry: &mut CarryState, workload: &WorkloadId) {
    carry.stop_deadlines.remove(workload);
    carry.requeue_on_release.remove(workload);
}

/// Rolls `allocation` back into `draft`: the delta, the queue
/// operations and the carried state.
#[allow(clippy::too_many_arguments)]
fn roll_back(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    allocation: &AllocationId,
    reason: &Reason,
    withdrawn: bool,
    now: Timestamp,
    draft: &mut Draft,
) -> Result<(), String> {
    let Some(found) = working.allocation(allocation).cloned() else {
        return Err(format!("allocation {allocation} is not in the snapshot"));
    };
    let ops = rollback_ops(working, queues, &found, reason, withdrawn, now);
    move_to(working, allocation, AllocationState::RolledBack, draft)?;
    if !ops.is_empty() {
        forget_stops(carry, found.workload());
    }
    draft.unit.queue_ops.extend(ops);
    carry.deadlines.remove(allocation);
    carry.terminal_since.insert(allocation.clone(), now);
    Ok(())
}

/// Moves a Running allocation to Releasing into `draft`, with the
/// request to tear it down and its deadline.
fn start_release(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    allocation: &AllocationId,
    now: Timestamp,
    policy: &PolicySet,
    draft: &mut Draft,
) -> Result<(), String> {
    move_to(working, allocation, AllocationState::Releasing, draft)?;
    draft.unit.notices.push(Notice::ReleaseRequested {
        allocation: allocation.clone(),
    });
    let deadline = later(now, policy.config().release_timeout);
    carry
        .deadlines
        .insert(allocation.clone(), (AllocationState::Releasing, deadline));
    Ok(())
}

/// Whether the workload of `allocation` goes back to waiting when the
/// allocation is released: the scheduler asked it to stop.
fn requeues(carry: &CarryState, allocation: &Allocation) -> bool {
    let workload = allocation.workload();
    carry.requeue_on_release.contains(workload)
        || carry.preemptions_in_flight.values().any(|preemption| {
            preemption
                .plan
                .victims
                .iter()
                .any(|victim| &victim.workload == workload)
        })
}

/// Moves a Releasing allocation to Released into `draft`: the delta,
/// the queue operations and the carried state.
fn finish_release(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    allocation: &AllocationId,
    now: Timestamp,
    draft: &mut Draft,
) -> Result<(), String> {
    let Some(found) = working.allocation(allocation).cloned() else {
        return Err(format!("allocation {allocation} is not in the snapshot"));
    };
    let requeue = requeues(carry, &found);
    let ops = release_ops(working, queues, &found, requeue, now);
    move_to(working, allocation, AllocationState::Released, draft)?;
    if !ops.is_empty() {
        forget_stops(carry, found.workload());
        if requeue {
            draft.notes.push(format!(
                "workload {} was asked to stop and waits again",
                found.workload()
            ));
        }
    }
    draft.unit.queue_ops.extend(ops);
    carry.deadlines.remove(allocation);
    carry.terminal_since.insert(allocation.clone(), now);
    Ok(())
}

/// Stops the running workload `workload` for the scheduler's own
/// reasons, into `draft`: its allocation is released if it runs, and
/// rolled back if it has not started yet. Either way the workload goes
/// back to waiting, at once or when the release is done. `reason` is
/// recorded as the last attempt of a workload that is rolled back.
///
/// Returns whether anything was done: nothing is for a workload that
/// does not run or is on its way out already.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stop_running(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    workload: &WorkloadId,
    reason: &Reason,
    now: Timestamp,
    policy: &PolicySet,
    draft: &mut Draft,
) -> bool {
    let Some(found) = running_allocation(working, queues, workload) else {
        return false;
    };
    let id = found.id().clone();
    let done = match found.state() {
        AllocationState::Running => {
            start_release(working, carry, &id, now, policy, draft).map(|()| {
                carry.requeue_on_release.insert(workload.clone());
            })
        }
        AllocationState::Committed | AllocationState::FabricReady | AllocationState::Bound => {
            roll_back(working, carry, queues, &id, reason, false, now, draft)
        }
        AllocationState::Releasing => {
            carry.requeue_on_release.insert(workload.clone());
            return false;
        }
        AllocationState::Released | AllocationState::RolledBack => return false,
    };
    carry.stop_deadlines.remove(workload);
    match done {
        Ok(()) => true,
        Err(detail) => {
            draft.notes.push(detail);
            false
        }
    }
}

/// One step forward on the way to Running.
fn advance(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    signal: &Signal,
    allocation: &AllocationId,
    next: AllocationState,
    timeout: Option<DurationMs>,
    now: Timestamp,
) -> Handled {
    let Some(found) = working.allocation(allocation) else {
        return Handled::Warning(warning(
            WARN_UNKNOWN_ALLOCATION,
            None,
            format!(
                "{}: allocation {allocation} is not in the snapshot",
                signal.kind()
            ),
        ));
    };
    let workload = found.workload().clone();
    let mut draft = Draft::new(DecisionKind::LifecycleAdvanced, Some(workload.clone()));
    if let Err(detail) = move_to(working, allocation, next, &mut draft) {
        return Handled::Warning(warning(
            WARN_OUT_OF_ORDER,
            Some(workload),
            format!("{}: {detail}", signal.kind()),
        ));
    }
    match timeout {
        Some(timeout) => {
            let deadline = (next, later(now, timeout));
            carry.deadlines.insert(allocation.clone(), deadline);
        }
        None => {
            carry.deadlines.remove(allocation);
        }
    }
    Handled::Unit(draft.note(format!("allocation {allocation} is {next}")))
}

/// A failure before the workload ran: the allocation is rolled back.
#[allow(clippy::too_many_arguments)]
fn fail(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    signal: &Signal,
    allocation: &AllocationId,
    what: &str,
    detail: &str,
    now: Timestamp,
) -> Handled {
    let Some(found) = working.allocation(allocation) else {
        return Handled::Warning(warning(
            WARN_UNKNOWN_ALLOCATION,
            None,
            format!(
                "{}: allocation {allocation} is not in the snapshot",
                signal.kind()
            ),
        ));
    };
    let workload = found.workload().clone();
    let reason = Reason::new(ReasonCode::HealthExcluded)
        .with_detail(format!("{what} for allocation {allocation}: {detail}"));
    let mut draft =
        Draft::new(DecisionKind::RolledBack, Some(workload.clone())).reason(reason.clone());
    match roll_back(
        working, carry, queues, allocation, &reason, false, now, &mut draft,
    ) {
        Ok(()) => Handled::Unit(draft),
        Err(detail) => Handled::Warning(warning(
            WARN_OUT_OF_ORDER,
            Some(workload),
            format!("{}: {detail}", signal.kind()),
        )),
    }
}

fn unknown_workload(signal: &Signal, workload: &WorkloadId) -> Handled {
    Handled::Warning(warning(
        WARN_UNKNOWN_WORKLOAD,
        Some(workload.clone()),
        format!(
            "{}: workload {workload} neither waits nor runs",
            signal.kind()
        ),
    ))
}

/// The workload's processes have ended.
fn job_finished(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    signal: &Signal,
    workload: &WorkloadId,
    now: Timestamp,
    policy: &PolicySet,
) -> Handled {
    let Some(found) = running_allocation(working, queues, workload) else {
        return unknown_workload(signal, workload);
    };
    let id = found.id().clone();
    let state = found.state();
    let mut draft = Draft::new(DecisionKind::LifecycleAdvanced, Some(workload.clone()));
    // A workload that ended was running, reported or not.
    let caught_up = match state {
        AllocationState::Bound => move_to(working, &id, AllocationState::Running, &mut draft),
        _ => Ok(()),
    };
    let done = caught_up.and_then(|()| start_release(working, carry, &id, now, policy, &mut draft));
    match done {
        Ok(()) => {
            carry.stop_deadlines.remove(workload);
            Handled::Unit(draft.note(format!("allocation {id} is releasing")))
        }
        Err(detail) => Handled::Warning(warning(
            WARN_OUT_OF_ORDER,
            Some(workload.clone()),
            format!("{}: {detail}", signal.kind()),
        )),
    }
}

/// The resources of a Releasing allocation are torn down.
fn release_confirmed(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    signal: &Signal,
    allocation: &AllocationId,
    now: Timestamp,
) -> Handled {
    let Some(found) = working.allocation(allocation) else {
        return Handled::Warning(warning(
            WARN_UNKNOWN_ALLOCATION,
            None,
            format!(
                "{}: allocation {allocation} is not in the snapshot",
                signal.kind()
            ),
        ));
    };
    let workload = found.workload().clone();
    let mut draft = Draft::new(DecisionKind::Released, Some(workload.clone()));
    match finish_release(working, carry, queues, allocation, now, &mut draft) {
        Ok(()) => Handled::Unit(draft),
        Err(detail) => Handled::Warning(warning(
            WARN_OUT_OF_ORDER,
            Some(workload),
            format!("{}: {detail}", signal.kind()),
        )),
    }
}

/// A workload has checkpointed.
fn checkpoint_ack(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    signal: &Signal,
    workload: &WorkloadId,
    now: Timestamp,
    policy: &PolicySet,
) -> Handled {
    let mut absorbed = false;
    for preemption in carry.preemptions_in_flight.values_mut() {
        let victim = preemption
            .plan
            .victims
            .iter()
            .any(|victim| &victim.workload == workload);
        if victim {
            absorbed |= preemption.acked.insert(workload.clone());
        }
    }
    // A workload that was asked to checkpoint so that it can be placed
    // afresh is stopped as soon as it has.
    if carry.requeue_on_release.contains(workload) {
        let running = running_allocation(working, queues, workload)
            .filter(|found| found.state() == AllocationState::Running)
            .map(|found| found.id().clone());
        if let Some(id) = running {
            let mut draft = Draft::new(DecisionKind::LifecycleAdvanced, Some(workload.clone()));
            if start_release(working, carry, &id, now, policy, &mut draft).is_ok() {
                carry.stop_deadlines.remove(workload);
                return Handled::Unit(draft.note(format!(
                    "workload {workload} has checkpointed; allocation {id} is releasing"
                )));
            }
        }
    }
    if absorbed {
        Handled::Absorbed
    } else if queues.running().contains_key(workload) {
        // A checkpoint nobody asked for: good to have, nothing to do.
        Handled::Nothing
    } else {
        unknown_workload(signal, workload)
    }
}

/// A workload was withdrawn by its owner.
fn withdraw(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    signal: &Signal,
    workload: &WorkloadId,
    now: Timestamp,
    policy: &PolicySet,
) -> Handled {
    let mut draft = Draft::new(DecisionKind::Withdrawn, Some(workload.clone()));
    if queues.pending().contains_key(workload) {
        // Capacity held for it is held for nobody now.
        let cancelled: Vec<Delta> = working
            .reservations()
            .values()
            .filter(|held| held.state() == ReservationState::Active && held.workload() == workload)
            .map(|held| Delta::SetReservationState {
                id: held.id().clone(),
                state: ReservationState::Cancelled,
            })
            .collect();
        if !cancelled.is_empty() {
            match apply_deltas(working, cancelled) {
                Ok(applied) => draft.unit.deltas.extend(applied),
                Err(error) => draft.notes.push(error.to_string()),
            }
        }
        if carry.preemptions_in_flight.remove(workload).is_some() {
            draft
                .notes
                .push("the preemption in flight for it was called off".to_owned());
        }
        draft.unit.queue_ops.push(QueueOp::Withdraw {
            workload: workload.clone(),
        });
        return Handled::Unit(draft);
    }
    let Some(found) = running_allocation(working, queues, workload).cloned() else {
        return unknown_workload(signal, workload);
    };
    let id = found.id().clone();
    let done = match found.state() {
        // The workload is finished at once; its allocation follows.
        AllocationState::Running | AllocationState::Releasing => {
            let ops = release_ops(working, queues, &found, false, now);
            let released = match found.state() {
                AllocationState::Running => {
                    start_release(working, carry, &id, now, policy, &mut draft)
                }
                _ => Ok(()),
            };
            released.map(|()| draft.unit.queue_ops.extend(ops))
        }
        AllocationState::Committed | AllocationState::FabricReady | AllocationState::Bound => {
            let reason = Reason::new(ReasonCode::ConstraintUnsatisfiable)
                .with_detail(format!("workload {workload} was withdrawn"));
            roll_back(working, carry, queues, &id, &reason, true, now, &mut draft).map(|()| {
                draft.unit.notices.push(Notice::ReleaseRequested {
                    allocation: id.clone(),
                });
            })
        }
        AllocationState::Released | AllocationState::RolledBack => Err(format!(
            "allocation {id} of workload {workload} is {}",
            found.state()
        )),
    };
    match done {
        Ok(()) => {
            forget_stops(carry, workload);
            Handled::Unit(draft)
        }
        Err(detail) => Handled::Warning(warning(
            WARN_OUT_OF_ORDER,
            Some(workload.clone()),
            format!("{}: {detail}", signal.kind()),
        )),
    }
}

/// [`apply_signal`], with the material for the unit's record.
pub(crate) fn handle_signal(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    signal: &Signal,
    now: Timestamp,
    policy: &PolicySet,
) -> Handled {
    let config = policy.config();
    match signal {
        Signal::FabricReady { allocation } => advance(
            working,
            carry,
            signal,
            allocation,
            AllocationState::FabricReady,
            Some(config.bind_timeout),
            now,
        ),
        Signal::Bound { allocation } => advance(
            working,
            carry,
            signal,
            allocation,
            AllocationState::Bound,
            None,
            now,
        ),
        Signal::Started { allocation } => advance(
            working,
            carry,
            signal,
            allocation,
            AllocationState::Running,
            None,
            now,
        ),
        Signal::FabricFailed { allocation, detail } => fail(
            working,
            carry,
            queues,
            signal,
            allocation,
            "fabric programming failed",
            detail,
            now,
        ),
        Signal::BindFailed { allocation, detail } => fail(
            working,
            carry,
            queues,
            signal,
            allocation,
            "binding failed",
            detail,
            now,
        ),
        Signal::JobFinished { workload } => {
            job_finished(working, carry, queues, signal, workload, now, policy)
        }
        Signal::ReleaseConfirmed { allocation } => {
            release_confirmed(working, carry, queues, signal, allocation, now)
        }
        Signal::CheckpointAck { workload } => {
            checkpoint_ack(working, carry, queues, signal, workload, now, policy)
        }
        Signal::Withdraw { workload } => {
            withdraw(working, carry, queues, signal, workload, now, policy)
        }
        Signal::AdmissionCheck { .. } | Signal::SpareSwap { .. } | Signal::ScaleReplicas { .. } => {
            Handled::NotMine
        }
    }
}

/// Applies a lifecycle signal: changes `working` and `carry` as the
/// signal means, and returns the unit that makes the same change to
/// the cluster and the queues when it is committed. See the
/// [module documentation](self#what-each-signal-does).
///
/// * `queues` is the queues as they are with every earlier unit of the
///   cycle applied. The unit's queue operations are not applied to it:
///   that is for the caller, before the next signal.
/// * A signal that does not fit, about an allocation or workload that
///   is not there or not in the state the signal needs, changes nothing
///   and returns a unit that holds a [`Notice::Warning`] and nothing
///   else.
/// * `None` is for a signal with nothing to commit: one that only
///   changed `carry`, such as the acknowledgement of a preemption's
///   victim, and one that is not a lifecycle signal at all
///   (`AdmissionCheck`, `SpareSwap`, `ScaleReplicas`).
///
/// The unit's `seq` is zero: the cycle numbers its units.
pub fn apply_signal(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    signal: &Signal,
    now: Timestamp,
    policy: &PolicySet,
) -> Option<CommitUnit> {
    match handle_signal(working, carry, queues, signal, now, policy) {
        Handled::Unit(draft) | Handled::Warning(draft) => Some(draft.unit),
        Handled::Absorbed | Handled::Nothing | Handled::NotMine => None,
    }
}

/// [`sweep`], with the material for the units' records.
pub(crate) fn sweep_drafts(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    now: Timestamp,
    policy: &PolicySet,
) -> Vec<Draft> {
    let config = policy.config();
    let mut drafts = Vec::new();

    // 1. Deadlines that have passed.
    let due: Vec<(AllocationId, AllocationState)> = carry
        .deadlines
        .iter()
        .filter(|(_, (_, deadline))| *deadline <= now)
        .map(|(id, (state, _))| (id.clone(), *state))
        .collect();
    for (id, awaited) in due {
        let found = working
            .allocation(&id)
            .map(|found| (found.workload().clone(), found.state()));
        let Some((workload, state)) = found.filter(|&(_, state)| state == awaited) else {
            // The allocation has moved on, or is gone.
            carry.deadlines.remove(&id);
            continue;
        };
        match state {
            AllocationState::Committed | AllocationState::FabricReady => {
                let reason = Reason::new(ReasonCode::TimeBudgetExceeded).with_detail(format!(
                    "allocation {id} was still {state} when its deadline passed"
                ));
                let mut draft =
                    Draft::new(DecisionKind::RolledBack, Some(workload)).reason(reason.clone());
                match roll_back(working, carry, queues, &id, &reason, false, now, &mut draft) {
                    Ok(()) => drafts.push(draft),
                    Err(_) => {
                        carry.deadlines.remove(&id);
                    }
                }
            }
            AllocationState::Releasing => {
                let mut draft = Draft::new(DecisionKind::Released, Some(workload));
                match finish_release(working, carry, queues, &id, now, &mut draft) {
                    Ok(()) => {
                        let detail = format!(
                            "release forced: allocation {id} was not confirmed released by its \
                             deadline"
                        );
                        draft.unit.notices.push(Notice::Warning {
                            code: WARN_RELEASE_FORCED.to_owned(),
                            detail: detail.clone(),
                        });
                        drafts.push(draft.note(detail));
                    }
                    Err(_) => {
                        carry.deadlines.remove(&id);
                    }
                }
            }
            _ => {
                carry.deadlines.remove(&id);
            }
        }
    }

    // 2. Allocations that should be carried and are not.
    for (id, found) in working.allocations().iter() {
        let timeout = match found.state() {
            AllocationState::Committed => config.fabric_ready_timeout,
            AllocationState::FabricReady => config.bind_timeout,
            AllocationState::Releasing => config.release_timeout,
            AllocationState::Released | AllocationState::RolledBack => {
                if !carry.terminal_since.contains_key(id) {
                    carry.terminal_since.insert(id.clone(), now);
                }
                continue;
            }
            AllocationState::Bound | AllocationState::Running => continue,
        };
        if !carry.deadlines.contains_key(id) {
            let deadline = (found.state(), later(now, timeout));
            carry.deadlines.insert(id.clone(), deadline);
        }
    }

    // 3. Allocations that ended long enough ago.
    let old: Vec<AllocationId> = carry
        .terminal_since
        .iter()
        .filter(|(_, &since)| now.saturating_sub(since) > config.retain_terminal_for)
        .map(|(id, _)| id.clone())
        .collect();
    let mut removed = Vec::new();
    for id in old {
        carry.terminal_since.remove(&id);
        let ended = working
            .allocation(&id)
            .is_some_and(|found| found.state().is_terminal());
        if ended {
            removed.push(Delta::RemoveAllocation(id));
        }
    }
    if !removed.is_empty() {
        let count = removed.len();
        if let Ok(applied) = apply_deltas(working, removed) {
            let mut draft = Draft::new(DecisionKind::LifecycleAdvanced, None)
                .note(format!("{count} allocation(s) that had ended were removed"));
            draft.unit.deltas = applied;
            drafts.push(draft);
        }
    }
    drafts
}

/// Deals with what no signal reported, and returns a unit for each
/// change. See [the module documentation](self#deadlines).
///
/// * An allocation that is Committed or FabricReady past its deadline
///   is rolled back: its workload waits again, with the missed deadline
///   as its last attempt.
/// * An allocation that is Releasing past its deadline is released by
///   force, as if `ReleaseConfirmed` had come, with a warning that says
///   `release forced`.
/// * Allocations that ended more than the policy's
///   [`retain_terminal_for`](crate::PolicyConfig::retain_terminal_for)
///   ago are removed, all in one unit.
///
/// Allocations in a state that has a deadline and are carried without
/// one, and allocations that have ended and are not carried as ended,
/// are given theirs, counted from `now`.
///
/// `working` and `carry` are changed as the units say; `queues` is the
/// queues with every earlier unit of the cycle applied, and is for the
/// caller to bring up to date with each unit returned. The units'
/// `seq` is zero.
pub fn sweep(
    working: &mut ClusterSnapshot,
    carry: &mut CarryState,
    queues: &QueueState,
    now: Timestamp,
    policy: &PolicySet,
) -> Vec<CommitUnit> {
    sweep_drafts(working, carry, queues, now, policy)
        .into_iter()
        .map(|draft| draft.unit)
        .collect()
}
