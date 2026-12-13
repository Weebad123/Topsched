//! The allocation lifecycle: what each signal does, what the sweep
//! does when no signal comes, and that every unit they return commits
//! to exactly the change they made to the working snapshot.

mod common;

use common::{aid, alloc_id, at, qid, wid, Parts, Rng, H100, HOUR, MINUTE, NOW};
use topsched_admission::{QueueState, QuotaLedger, UsageHistory};
use topsched_cycle::decisions::{apply_queue_ops, CommitUnit, DecisionKind, Notice, QueueOp};
use topsched_cycle::inputs::{CarryState, Signal};
use topsched_cycle::lifecycle::{
    apply_signal, on_commit, sweep, WARN_OUT_OF_ORDER, WARN_RELEASE_FORCED,
    WARN_UNKNOWN_ALLOCATION, WARN_UNKNOWN_WORKLOAD,
};
use topsched_cycle::{PolicyConfig, PolicySet};
use topsched_index::{ClusterSnapshot, Delta};
use topsched_model::allocation::AllocationState;
use topsched_model::ids::{AllocationId, GpuId};
use topsched_model::reasons::ReasonCode;
use topsched_model::reservation::{DomainClaim, Reservation, ReservationState};

use AllocationState::{Bound, Committed, FabricReady, Released, Releasing, RolledBack, Running};

/// A working copy of a cluster and its queues, with a second copy that
/// only ever changes by committing the units returned.
struct Bed {
    working: ClusterSnapshot,
    carry: CarryState,
    queues: QueueState,
    quota: QuotaLedger,
    history: UsageHistory,
    policy: PolicySet,
    now: u64,
    /// The cluster and queues as a driver has them.
    committed: ClusterSnapshot,
    committed_queues: QueueState,
    committed_quota: QuotaLedger,
    committed_history: UsageHistory,
}

impl Bed {
    fn of(parts: &Parts) -> Self {
        let inputs = parts.build();
        inputs.validate().unwrap();
        Self {
            working: inputs.snapshot.clone(),
            carry: inputs.carry,
            queues: inputs.queues.clone(),
            quota: inputs.quota.clone(),
            history: inputs.history.clone(),
            policy: PolicySet::default(),
            now: parts.now,
            committed: inputs.snapshot,
            committed_queues: inputs.queues,
            committed_quota: inputs.quota,
            committed_history: inputs.history,
        }
    }

    fn base() -> Self {
        Self::of(&Parts::base())
    }

    /// Takes a unit the lifecycle returned: applies its queue
    /// operations to the working queues, commits it on the driver's
    /// side, and checks that both sides agree.
    fn take(&mut self, unit: &CommitUnit) {
        apply_queue_ops(
            &mut self.queues,
            &mut self.quota,
            &mut self.history,
            &unit.queue_ops,
            at(self.now),
        )
        .unwrap();
        let revision = self.committed.revision().checked_next().unwrap();
        self.committed = unit
            .commit(
                &self.committed,
                &mut self.committed_queues,
                &mut self.committed_quota,
                &mut self.committed_history,
                revision,
                at(self.now),
            )
            .unwrap_or_else(|error| panic!("{:?} did not commit: {error}", unit.kind));
    }

    fn agree(&self) {
        let states = |snapshot: &ClusterSnapshot| -> Vec<(AllocationId, AllocationState)> {
            let all = snapshot.allocations().iter();
            all.map(|(id, found)| (id.clone(), found.state())).collect()
        };
        assert_eq!(states(&self.committed), states(&self.working));
        assert!(self.committed.allocations() == self.working.allocations());
        assert!(self.committed.reservations() == self.working.reservations());
        assert!(self.committed_queues == self.queues, "the queues differ");
        assert!(self.committed_quota == self.quota, "the ledgers differ");
        assert!(self.working.check().is_empty());
        assert!(self.committed.check().is_empty());
    }

    fn signal(&mut self, signal: Signal) -> Option<CommitUnit> {
        let unit = apply_signal(
            &mut self.working,
            &mut self.carry,
            &self.queues,
            &signal,
            at(self.now),
            &self.policy,
        );
        if let Some(unit) = &unit {
            assert_eq!(unit.seq, 0);
            self.take(unit);
        }
        self.agree();
        unit
    }

    fn sweep(&mut self) -> Vec<CommitUnit> {
        let units = sweep(
            &mut self.working,
            &mut self.carry,
            &self.queues,
            at(self.now),
            &self.policy,
        );
        // The units commit in the order they came; the sides agree
        // once all of them have.
        for unit in &units {
            self.take(unit);
        }
        self.agree();
        units
    }

    fn state(&self, workload: &str) -> AllocationState {
        self.working
            .allocation(&alloc_id(workload))
            .unwrap()
            .state()
    }
}

fn fabric_ready(workload: &str) -> Signal {
    Signal::FabricReady {
        allocation: alloc_id(workload),
    }
}

fn bound(workload: &str) -> Signal {
    Signal::Bound {
        allocation: alloc_id(workload),
    }
}

fn started(workload: &str) -> Signal {
    Signal::Started {
        allocation: alloc_id(workload),
    }
}

fn finished(workload: &str) -> Signal {
    Signal::JobFinished {
        workload: wid(workload),
    }
}

fn release_confirmed(workload: &str) -> Signal {
    Signal::ReleaseConfirmed {
        allocation: alloc_id(workload),
    }
}

fn set_state(workload: &str, state: AllocationState) -> Delta {
    Delta::SetAllocationState {
        id: alloc_id(workload),
        state,
    }
}

fn warning_code(unit: &CommitUnit) -> Option<&str> {
    unit.notices.iter().find_map(|notice| match notice {
        Notice::Warning { code, .. } => Some(code.as_str()),
        _ => None,
    })
}

/// A unit that only warns: nothing to commit.
fn assert_warns(unit: &CommitUnit, code: &str) {
    assert_eq!(unit.kind, DecisionKind::LifecycleAdvanced);
    assert!(unit.deltas.is_empty() && unit.queue_ops.is_empty());
    assert_eq!(warning_code(unit), Some(code), "{unit:?}");
}

// ---------------------------------------------------------------------
// The way to Running
// ---------------------------------------------------------------------

#[test]
fn on_commit_registers_the_first_deadline() {
    let mut carry = CarryState::default();
    let policy = PolicySet::default();
    on_commit(&mut carry, &aid("alloc-new"), at(NOW), &policy);
    let timeout = policy.config().fabric_ready_timeout.as_millis();
    assert_eq!(
        carry.deadlines.get(&aid("alloc-new")),
        Some(&(Committed, at(NOW + timeout)))
    );
    // Under another policy, another deadline.
    let quick = PolicySet::builtin(PolicyConfig {
        fabric_ready_timeout: common::ms(7),
        ..PolicyConfig::default()
    });
    on_commit(&mut carry, &aid("alloc-new"), at(NOW), &quick);
    assert_eq!(carry.deadlines[&aid("alloc-new")], (Committed, at(NOW + 7)));
    assert_eq!(carry.deadlines.len(), 1);
}

#[test]
fn signals_walk_an_allocation_to_running() {
    let mut bed = Bed::base();
    let config = PolicyConfig::default();

    let unit = bed.signal(fabric_ready("r-committed")).unwrap();
    assert_eq!(unit.kind, DecisionKind::LifecycleAdvanced);
    assert_eq!(unit.workload, Some(wid("r-committed")));
    assert_eq!(unit.deltas, vec![set_state("r-committed", FabricReady)]);
    assert!(unit.queue_ops.is_empty() && unit.notices.is_empty());
    assert_eq!(bed.state("r-committed"), FabricReady);
    assert_eq!(
        bed.carry.deadlines[&alloc_id("r-committed")],
        (FabricReady, at(NOW + config.bind_timeout.as_millis()))
    );

    let unit = bed.signal(bound("r-committed")).unwrap();
    assert_eq!(unit.deltas, vec![set_state("r-committed", Bound)]);
    assert_eq!(bed.state("r-committed"), Bound);
    // A bound allocation waits for its workload, not for a deadline.
    assert!(!bed.carry.deadlines.contains_key(&alloc_id("r-committed")));

    let unit = bed.signal(started("r-committed")).unwrap();
    assert_eq!(unit.deltas, vec![set_state("r-committed", Running)]);
    assert_eq!(bed.state("r-committed"), Running);
    assert!(!bed.carry.deadlines.contains_key(&alloc_id("r-committed")));
    // The workload ran in the queues all along.
    assert!(bed.queues.running().contains_key(&wid("r-committed")));
}

#[test]
fn a_failure_before_the_start_rolls_back_and_requeues() {
    for (workload, queue, signal) in [
        (
            "r-committed",
            "a",
            Signal::FabricFailed {
                allocation: alloc_id("r-committed"),
                detail: "switch sw-3 refused the partition".into(),
            },
        ),
        (
            "r-fabric",
            "a",
            Signal::BindFailed {
                allocation: alloc_id("r-fabric"),
                detail: "node n-1 is unreachable".into(),
            },
        ),
        (
            "r-bound",
            "b",
            Signal::FabricFailed {
                allocation: alloc_id("r-bound"),
                detail: "late".into(),
            },
        ),
    ] {
        let mut bed = Bed::base();
        let before = bed.quota.in_use(&qid(queue), &H100);
        let unit = bed.signal(signal.clone()).unwrap();
        assert_eq!(unit.kind, DecisionKind::RolledBack);
        assert_eq!(unit.workload, Some(wid(workload)));
        assert_eq!(unit.deltas, vec![set_state(workload, RolledBack)]);
        // Quota back, the workload waiting again, the failure on record.
        assert_eq!(unit.queue_ops.len(), 3, "{:?}", unit.queue_ops);
        assert_eq!(
            unit.queue_ops[0],
            QueueOp::ReleaseQuota {
                queue: qid(queue),
                model: H100,
                gpus: 4
            }
        );
        assert_eq!(
            unit.queue_ops[1],
            QueueOp::Requeue {
                workload: wid(workload),
                at: at(NOW)
            }
        );
        let QueueOp::RecordAttempt { trail, .. } = &unit.queue_ops[2] else {
            panic!("{:?}", unit.queue_ops[2]);
        };
        assert_eq!(trail.len(), 1);
        assert_eq!(trail.reasons()[0].code, ReasonCode::HealthExcluded);
        let detail = match &signal {
            Signal::FabricFailed { detail, .. } | Signal::BindFailed { detail, .. } => detail,
            _ => unreachable!(),
        };
        assert!(trail.reasons()[0].detail.contains(detail.as_str()));

        assert_eq!(bed.state(workload), RolledBack);
        assert_eq!(bed.quota.in_use(&qid(queue), &H100), before - 4);
        let entry = &bed.queues.pending()[&wid(workload)];
        assert_eq!(
            entry.last_reasons.reasons()[0].code,
            ReasonCode::HealthExcluded
        );
        assert_eq!(entry.last_attempt_at, Some(at(NOW)));
        assert!(!bed.queues.running().contains_key(&wid(workload)));
        // Carried as ended, with no deadline left.
        assert_eq!(bed.carry.terminal_since[&alloc_id(workload)], at(NOW));
        assert!(!bed.carry.deadlines.contains_key(&alloc_id(workload)));
        // Its GPUs are free again.
        let gpu = bed.working.allocation(&alloc_id(workload)).unwrap().gpus()[0];
        assert!(bed.working.occupancy(gpu).is_free());
    }
}

#[test]
fn a_failure_reported_for_a_running_workload_changes_nothing() {
    let mut bed = Bed::base();
    let unit = bed
        .signal(Signal::BindFailed {
            allocation: alloc_id("r-running"),
            detail: "stale".into(),
        })
        .unwrap();
    assert_warns(&unit, WARN_OUT_OF_ORDER);
    assert_eq!(bed.state("r-running"), Running);
    assert!(bed.queues.running().contains_key(&wid("r-running")));
}

// ---------------------------------------------------------------------
// The way out
// ---------------------------------------------------------------------

#[test]
fn a_finished_job_is_released_then_finished_charged_and_its_quota_freed() {
    let mut bed = Bed::base();
    let config = PolicyConfig::default();
    let unit = bed.signal(finished("r-running")).unwrap();
    assert_eq!(unit.kind, DecisionKind::LifecycleAdvanced);
    assert_eq!(unit.deltas, vec![set_state("r-running", Releasing)]);
    assert!(unit.queue_ops.is_empty());
    assert_eq!(
        unit.notices,
        vec![Notice::ReleaseRequested {
            allocation: alloc_id("r-running")
        }]
    );
    assert_eq!(
        bed.carry.deadlines[&alloc_id("r-running")],
        (Releasing, at(NOW + config.release_timeout.as_millis()))
    );
    // Still running as far as the queues go: it holds its GPUs.
    assert!(bed.queues.running().contains_key(&wid("r-running")));
    assert_eq!(bed.quota.in_use(&qid("b"), &H100), 12);

    bed.now += 2 * MINUTE;
    let unit = bed.signal(release_confirmed("r-running")).unwrap();
    assert_eq!(unit.kind, DecisionKind::Released);
    assert_eq!(unit.deltas, vec![set_state("r-running", Released)]);
    // It started an hour before the base time and ran two minutes more.
    let ran = HOUR + 2 * MINUTE;
    assert_eq!(
        unit.queue_ops,
        vec![
            QueueOp::Finish {
                workload: wid("r-running"),
                at: at(bed.now)
            },
            QueueOp::ChargeUsage {
                queue: qid("b"),
                model: H100,
                gpu_ms: 4 * ran
            },
            QueueOp::ReleaseQuota {
                queue: qid("b"),
                model: H100,
                gpus: 4
            },
        ]
    );
    assert_eq!(bed.state("r-running"), Released);
    assert!(!bed.queues.running().contains_key(&wid("r-running")));
    assert!(!bed.queues.pending().contains_key(&wid("r-running")));
    assert_eq!(bed.quota.in_use(&qid("b"), &H100), 8);
    assert_eq!(bed.history.decayed(&qid("b"), &H100), 4 * ran);
    assert_eq!(
        bed.carry.terminal_since[&alloc_id("r-running")],
        at(bed.now)
    );
    assert!(!bed.carry.deadlines.contains_key(&alloc_id("r-running")));
}

#[test]
fn a_job_that_finished_before_it_was_reported_started_is_caught_up() {
    let mut bed = Bed::base();
    let unit = bed.signal(finished("r-bound")).unwrap();
    // Two legal steps, not one illegal one.
    assert_eq!(
        unit.deltas,
        vec![
            set_state("r-bound", Running),
            set_state("r-bound", Releasing)
        ]
    );
    assert_eq!(bed.state("r-bound"), Releasing);
    // Before that there is nothing to finish.
    let unit = bed.signal(finished("r-committed")).unwrap();
    assert_warns(&unit, WARN_OUT_OF_ORDER);
    assert_eq!(bed.state("r-committed"), Committed);
}

#[test]
fn a_victim_of_a_preemption_in_flight_is_requeued_not_finished() {
    let mut bed = Bed::base();
    bed.signal(finished("victim-1")).unwrap();
    let unit = bed.signal(release_confirmed("victim-1")).unwrap();
    assert_eq!(unit.kind, DecisionKind::Released);
    assert_eq!(
        unit.queue_ops,
        vec![
            QueueOp::Requeue {
                workload: wid("victim-1"),
                at: at(NOW)
            },
            QueueOp::ChargeUsage {
                queue: qid("b"),
                model: H100,
                gpu_ms: 2 * HOUR
            },
            QueueOp::ReleaseQuota {
                queue: qid("b"),
                model: H100,
                gpus: 2
            },
        ]
    );
    assert!(bed.queues.pending().contains_key(&wid("victim-1")));
    // What it ran counts for it when it waits again.
    assert_eq!(
        bed.queues.pending()[&wid("victim-1")].attained_gpu_ms,
        2 * HOUR
    );
    assert_eq!(bed.quota.in_use(&qid("b"), &H100), 10);
}

#[test]
fn a_workload_asked_to_stop_is_requeued_when_its_release_is_done() {
    let mut bed = Bed::base();
    bed.carry.requeue_on_release.insert(wid("r-running"));
    bed.carry
        .stop_deadlines
        .insert(wid("r-running"), at(NOW + HOUR));
    // Its checkpoint is the moment to stop it.
    let unit = bed
        .signal(Signal::CheckpointAck {
            workload: wid("r-running"),
        })
        .unwrap();
    assert_eq!(unit.kind, DecisionKind::LifecycleAdvanced);
    assert_eq!(unit.deltas, vec![set_state("r-running", Releasing)]);
    assert_eq!(
        unit.notices,
        vec![Notice::ReleaseRequested {
            allocation: alloc_id("r-running")
        }]
    );
    assert!(!bed.carry.stop_deadlines.contains_key(&wid("r-running")));
    let unit = bed.signal(release_confirmed("r-running")).unwrap();
    assert!(matches!(unit.queue_ops[0], QueueOp::Requeue { .. }));
    assert!(bed.queues.pending().contains_key(&wid("r-running")));
    // Asked once, requeued once.
    assert!(bed.carry.requeue_on_release.is_empty());
}

#[test]
fn releasing_an_allocation_nobody_runs_on_changes_the_cluster_only() {
    let mut bed = Bed::base();
    let unit = bed.signal(release_confirmed("gone")).unwrap();
    assert_eq!(unit.kind, DecisionKind::Released);
    assert_eq!(unit.deltas, vec![set_state("gone", Released)]);
    assert!(unit.queue_ops.is_empty());
    assert_eq!(bed.carry.terminal_since[&alloc_id("gone")], at(NOW));
    assert!(!bed.carry.deadlines.contains_key(&alloc_id("gone")));
    // Confirmed twice: the second is late.
    let unit = bed.signal(release_confirmed("gone")).unwrap();
    assert_warns(&unit, WARN_OUT_OF_ORDER);
    // And a release nobody asked for is refused.
    let unit = bed.signal(release_confirmed("r-running")).unwrap();
    assert_warns(&unit, WARN_OUT_OF_ORDER);
    assert_eq!(bed.state("r-running"), Running);
}

// ---------------------------------------------------------------------
// Checkpoints and withdrawals
// ---------------------------------------------------------------------

#[test]
fn a_victims_acknowledgement_is_carried_and_commits_nothing() {
    let mut bed = Bed::base();
    assert!(!bed.carry.preemptions_in_flight[&wid("requester")].all_acked());
    let unit = bed.signal(Signal::CheckpointAck {
        workload: wid("victim-2"),
    });
    assert_eq!(unit, None);
    assert!(bed.carry.preemptions_in_flight[&wid("requester")].all_acked());
    assert_eq!(bed.state("victim-2"), Running);
    // A checkpoint nobody asked for needs no answer; one from nobody
    // gets a warning.
    assert_eq!(
        bed.signal(Signal::CheckpointAck {
            workload: wid("r-running")
        }),
        None
    );
    let unit = bed
        .signal(Signal::CheckpointAck {
            workload: wid("nobody"),
        })
        .unwrap();
    assert_warns(&unit, WARN_UNKNOWN_WORKLOAD);
}

#[test]
fn withdrawing_a_waiting_workload_removes_it_and_what_was_held_for_it() {
    let mut parts = Parts::base();
    let root = parts.topology.root();
    parts.reservations.push(
        Reservation::new(
            "rsv-requester".parse().unwrap(),
            wid("requester"),
            vec![DomainClaim::new(root, 4).unwrap()],
            at(NOW - MINUTE),
            at(NOW + MINUTE),
            at(NOW + HOUR),
            ReservationState::Active,
        )
        .unwrap(),
    );
    let mut bed = Bed::of(&parts);

    let unit = bed
        .signal(Signal::Withdraw {
            workload: wid("p-1"),
        })
        .unwrap();
    assert_eq!(unit.kind, DecisionKind::Withdrawn);
    assert!(unit.deltas.is_empty());
    assert_eq!(
        unit.queue_ops,
        vec![QueueOp::Withdraw {
            workload: wid("p-1")
        }]
    );
    assert!(!bed.queues.pending().contains_key(&wid("p-1")));

    let unit = bed
        .signal(Signal::Withdraw {
            workload: wid("requester"),
        })
        .unwrap();
    assert_eq!(
        unit.deltas,
        vec![Delta::SetReservationState {
            id: "rsv-requester".parse().unwrap(),
            state: ReservationState::Cancelled
        }]
    );
    // Nobody is preempted for a workload that is gone.
    assert!(bed.carry.preemptions_in_flight.is_empty());
    assert!(!bed.queues.pending().contains_key(&wid("requester")));
}

#[test]
fn withdrawing_a_running_workload_finishes_it_and_releases_its_allocation() {
    let mut bed = Bed::base();
    let unit = bed
        .signal(Signal::Withdraw {
            workload: wid("r-running"),
        })
        .unwrap();
    assert_eq!(unit.kind, DecisionKind::Withdrawn);
    assert_eq!(unit.deltas, vec![set_state("r-running", Releasing)]);
    assert_eq!(
        unit.notices,
        vec![Notice::ReleaseRequested {
            allocation: alloc_id("r-running")
        }]
    );
    assert_eq!(
        unit.queue_ops,
        vec![
            QueueOp::Finish {
                workload: wid("r-running"),
                at: at(NOW)
            },
            QueueOp::ChargeUsage {
                queue: qid("b"),
                model: H100,
                gpu_ms: 4 * HOUR
            },
            QueueOp::ReleaseQuota {
                queue: qid("b"),
                model: H100,
                gpus: 4
            },
        ]
    );
    assert!(!bed.queues.running().contains_key(&wid("r-running")));
    assert_eq!(bed.state("r-running"), Releasing);
    assert!(bed.carry.deadlines.contains_key(&alloc_id("r-running")));
    // The release is confirmed later, for the cluster alone.
    let unit = bed.signal(release_confirmed("r-running")).unwrap();
    assert!(unit.queue_ops.is_empty());
    assert_eq!(bed.state("r-running"), Released);

    // Before it started there is nothing to release: it is rolled back.
    let unit = bed
        .signal(Signal::Withdraw {
            workload: wid("r-committed"),
        })
        .unwrap();
    assert_eq!(unit.kind, DecisionKind::Withdrawn);
    assert_eq!(unit.deltas, vec![set_state("r-committed", RolledBack)]);
    assert_eq!(
        unit.queue_ops,
        vec![
            QueueOp::ReleaseQuota {
                queue: qid("a"),
                model: H100,
                gpus: 4
            },
            QueueOp::Finish {
                workload: wid("r-committed"),
                at: at(NOW)
            },
        ]
    );
    assert!(!bed.queues.running().contains_key(&wid("r-committed")));
    assert!(!bed.queues.pending().contains_key(&wid("r-committed")));
    assert_eq!(bed.carry.terminal_since[&alloc_id("r-committed")], at(NOW));

    let unit = bed
        .signal(Signal::Withdraw {
            workload: wid("nobody"),
        })
        .unwrap();
    assert_warns(&unit, WARN_UNKNOWN_WORKLOAD);
}

// ---------------------------------------------------------------------
// Signals that do not fit
// ---------------------------------------------------------------------

#[test]
fn signals_that_do_not_fit_warn_and_change_nothing() {
    let mut bed = Bed::base();
    let before = bed.working.allocations().clone();
    let carry = bed.carry.clone();
    for (signal, code) in [
        // Skipping a step.
        (bound("r-committed"), WARN_OUT_OF_ORDER),
        (started("r-committed"), WARN_OUT_OF_ORDER),
        (started("r-fabric"), WARN_OUT_OF_ORDER),
        // Repeating one.
        (fabric_ready("r-fabric"), WARN_OUT_OF_ORDER),
        (bound("r-bound"), WARN_OUT_OF_ORDER),
        (started("r-running"), WARN_OUT_OF_ORDER),
        // Going back.
        (fabric_ready("r-running"), WARN_OUT_OF_ORDER),
        (started("gone"), WARN_OUT_OF_ORDER),
        // After the end.
        (fabric_ready("old"), WARN_OUT_OF_ORDER),
        (release_confirmed("old"), WARN_OUT_OF_ORDER),
        // About nothing.
        (fabric_ready("nobody"), WARN_UNKNOWN_ALLOCATION),
        (release_confirmed("nobody"), WARN_UNKNOWN_ALLOCATION),
        (
            Signal::FabricFailed {
                allocation: alloc_id("nobody"),
                detail: "x".into(),
            },
            WARN_UNKNOWN_ALLOCATION,
        ),
        (finished("nobody"), WARN_UNKNOWN_WORKLOAD),
        (finished("p-1"), WARN_UNKNOWN_WORKLOAD),
    ] {
        let unit = bed.signal(signal.clone()).unwrap();
        assert_warns(&unit, code);
        assert_eq!(bed.working.allocations(), &before, "{signal:?}");
        assert_eq!(bed.carry, carry, "{signal:?}");
    }
}

#[test]
fn signals_that_are_not_about_the_lifecycle_are_left_alone() {
    let mut bed = Bed::base();
    for signal in [
        Signal::AdmissionCheck {
            workload: wid("p-1"),
            check: "budget".into(),
            state: topsched_admission::CheckState::Ready,
        },
        Signal::SpareSwap {
            allocation: alloc_id("r-running"),
            failed_gpu: GpuId::new(12),
        },
        Signal::ScaleReplicas {
            workload: wid("r-running"),
            replicas: 2,
        },
    ] {
        assert_eq!(bed.signal(signal), None);
    }
}

// ---------------------------------------------------------------------
// The sweep
// ---------------------------------------------------------------------

#[test]
fn a_sweep_in_time_changes_nothing() {
    let mut bed = Bed::base();
    let carry = bed.carry.clone();
    assert!(bed.sweep().is_empty());
    // Everything that waits for a signal had its deadline already,
    // except the one allocation the fixture left out.
    assert_eq!(bed.carry, carry);
}

#[test]
fn the_sweep_rolls_back_what_never_became_ready() {
    let mut bed = Bed::base();
    // r-committed is due two minutes in, r-fabric and gone five.
    bed.now = NOW + 3 * MINUTE;
    let units = bed.sweep();
    assert_eq!(units.len(), 1, "{units:?}");
    let unit = &units[0];
    assert_eq!(unit.kind, DecisionKind::RolledBack);
    assert_eq!(unit.workload, Some(wid("r-committed")));
    assert_eq!(unit.deltas, vec![set_state("r-committed", RolledBack)]);
    assert!(matches!(
        unit.queue_ops[0],
        QueueOp::ReleaseQuota { gpus: 4, .. }
    ));
    assert!(matches!(unit.queue_ops[1], QueueOp::Requeue { .. }));
    let QueueOp::RecordAttempt { trail, .. } = &unit.queue_ops[2] else {
        panic!("{:?}", unit.queue_ops);
    };
    assert_eq!(trail.reasons()[0].code, ReasonCode::TimeBudgetExceeded);
    assert!(bed.queues.pending().contains_key(&wid("r-committed")));
    assert_eq!(
        bed.carry.terminal_since[&alloc_id("r-committed")],
        at(bed.now)
    );
    assert_eq!(bed.state("r-fabric"), FabricReady);

    // At the deadline itself, not after: a deadline is the last moment.
    bed.now = NOW + 5 * MINUTE;
    let units = bed.sweep();
    let kinds: Vec<_> = units
        .iter()
        .map(|unit| (unit.kind, unit.workload.clone()))
        .collect();
    assert_eq!(
        kinds,
        vec![
            (DecisionKind::Released, Some(wid("gone"))),
            (DecisionKind::RolledBack, Some(wid("r-fabric"))),
        ]
    );
    assert_eq!(bed.state("r-fabric"), RolledBack);
    assert_eq!(bed.state("gone"), Released);
    assert!(bed.carry.deadlines.is_empty());
}

#[test]
fn the_sweep_forces_a_release_that_was_never_confirmed() {
    let mut bed = Bed::base();
    bed.signal(finished("r-running")).unwrap();
    bed.now = NOW + PolicyConfig::default().release_timeout.as_millis();
    let units = bed.sweep();
    let forced: Vec<&CommitUnit> = units
        .iter()
        .filter(|unit| unit.kind == DecisionKind::Released)
        .collect();
    assert_eq!(forced.len(), 2, "{units:?}");
    for unit in &forced {
        assert_eq!(warning_code(unit), Some(WARN_RELEASE_FORCED));
        let Some(Notice::Warning { detail, .. }) = unit.notices.first() else {
            panic!("{:?}", unit.notices);
        };
        assert!(detail.starts_with("release forced"), "{detail}");
    }
    // Forced or confirmed, the books are closed the same way.
    let running = forced
        .iter()
        .find(|unit| unit.workload == Some(wid("r-running")))
        .unwrap();
    assert!(matches!(running.queue_ops[0], QueueOp::Finish { .. }));
    assert!(matches!(running.queue_ops[1], QueueOp::ChargeUsage { .. }));
    assert!(matches!(
        running.queue_ops[2],
        QueueOp::ReleaseQuota { gpus: 4, .. }
    ));
    assert_eq!(bed.state("r-running"), Released);
    assert!(!bed.queues.running().contains_key(&wid("r-running")));
    assert!(bed.working.occupancy(GpuId::new(12)).is_free());
}

#[test]
fn the_sweep_removes_allocations_that_ended_long_ago() {
    let mut bed = Bed::base();
    let retain = PolicyConfig::default().retain_terminal_for.as_millis();
    // `old` ended three minutes before the base time.
    bed.now = NOW - 3 * MINUTE + retain;
    bed.carry.deadlines.clear();
    assert!(bed
        .sweep()
        .iter()
        .all(|unit| unit.deltas != vec![Delta::RemoveAllocation(alloc_id("old"))]));
    assert!(bed.working.allocation(&alloc_id("old")).is_some());

    bed.now += 1;
    let units = bed.sweep();
    let removal = units
        .iter()
        .find(|unit| {
            unit.deltas
                .contains(&Delta::RemoveAllocation(alloc_id("old")))
        })
        .expect("old is removed");
    assert_eq!(removal.kind, DecisionKind::LifecycleAdvanced);
    assert_eq!(removal.workload, None);
    assert!(removal.queue_ops.is_empty());
    assert!(bed.working.allocation(&alloc_id("old")).is_none());
    assert!(!bed.carry.terminal_since.contains_key(&alloc_id("old")));
}

#[test]
fn the_sweep_removes_everything_that_is_old_in_one_unit() {
    let mut bed = Bed::base();
    for workload in ["r-committed", "r-fabric", "r-bound"] {
        bed.signal(Signal::FabricFailed {
            allocation: alloc_id(workload),
            detail: "x".into(),
        })
        .unwrap();
    }
    bed.signal(release_confirmed("gone")).unwrap();
    bed.now = NOW + PolicyConfig::default().retain_terminal_for.as_millis() + 1;
    let units = bed.sweep();
    let removals: Vec<&CommitUnit> = units
        .iter()
        .filter(|unit| {
            unit.deltas
                .iter()
                .any(|d| matches!(d, Delta::RemoveAllocation(_)))
        })
        .collect();
    assert_eq!(removals.len(), 1);
    let removed: Vec<AllocationId> = removals[0]
        .deltas
        .iter()
        .map(|delta| match delta {
            Delta::RemoveAllocation(id) => id.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    let mut expected: Vec<AllocationId> = ["gone", "old", "r-bound", "r-committed", "r-fabric"]
        .map(alloc_id)
        .to_vec();
    expected.sort();
    assert_eq!(removed, expected);
    assert!(bed.carry.terminal_since.is_empty());
}

#[test]
fn the_sweep_gives_a_deadline_to_whatever_lacks_one() {
    let mut bed = Bed::base();
    bed.carry = CarryState::default();
    let config = PolicyConfig::default();
    assert!(bed.sweep().is_empty());
    let deadline = |state, timeout: u64| (state, at(NOW + timeout));
    assert_eq!(
        bed.carry.deadlines,
        [
            (
                alloc_id("gone"),
                deadline(Releasing, config.release_timeout.as_millis())
            ),
            (
                alloc_id("r-committed"),
                deadline(Committed, config.fabric_ready_timeout.as_millis())
            ),
            (
                alloc_id("r-fabric"),
                deadline(FabricReady, config.bind_timeout.as_millis())
            ),
        ]
        .into_iter()
        .collect()
    );
    assert_eq!(
        bed.carry.terminal_since,
        [(alloc_id("old"), at(NOW))].into_iter().collect()
    );
    // A deadline for a state the allocation has left is dropped, and
    // the one for its new state set.
    bed.working = bed
        .working
        .apply(&topsched_index::DeltaBatch {
            revision: bed.working.revision().checked_next().unwrap(),
            deltas: vec![set_state("r-committed", FabricReady)],
        })
        .unwrap();
    bed.committed = bed.working.clone();
    bed.now = NOW + config.fabric_ready_timeout.as_millis();
    assert!(bed.sweep().is_empty());
    assert_eq!(
        bed.carry.deadlines[&alloc_id("r-committed")],
        (FabricReady, at(bed.now + config.bind_timeout.as_millis()))
    );
}

// ---------------------------------------------------------------------
// Every transition is a legal one
// ---------------------------------------------------------------------

#[test]
fn whatever_the_signals_every_move_is_a_legal_transition_and_commits() {
    let workloads = [
        "r-committed",
        "r-fabric",
        "r-bound",
        "r-running",
        "victim-1",
        "victim-2",
        "gone",
        "old",
        "p-1",
        "requester",
        "nobody",
    ];
    for seed in 1..=40u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut bed = Bed::base();
        for step in 0..60 {
            let workload = rng.pick(&workloads);
            let before = bed.working.allocations().clone();
            if rng.chance(15) {
                bed.now += u64::from(rng.below(4)) * MINUTE;
                bed.sweep();
            } else {
                let signal = match rng.below(9) {
                    0 => fabric_ready(workload),
                    1 => bound(workload),
                    2 => started(workload),
                    3 => finished(workload),
                    4 => release_confirmed(workload),
                    5 => Signal::FabricFailed {
                        allocation: alloc_id(workload),
                        detail: "f".into(),
                    },
                    6 => Signal::BindFailed {
                        allocation: alloc_id(workload),
                        detail: "b".into(),
                    },
                    7 => Signal::CheckpointAck {
                        workload: wid(workload),
                    },
                    _ => Signal::Withdraw {
                        workload: wid(workload),
                    },
                };
                // `signal` checks that the unit commits to the same
                // cluster and queues the lifecycle left behind.
                bed.signal(signal);
            }
            for (id, was) in before.iter() {
                let Some(is) = bed.working.allocation(id) else {
                    assert!(was.state().is_terminal(), "seed {seed} step {step}: {id}");
                    continue;
                };
                if was.state() == is.state() {
                    continue;
                }
                // One step, or two legal ones through Running.
                let direct = was.state().transition(is.state()).is_ok();
                let caught_up = was.state() == Bound && is.state() == Releasing;
                assert!(
                    direct || caught_up,
                    "seed {seed} step {step}: {id} went from {} to {}",
                    was.state(),
                    is.state()
                );
            }
            // The carried state never points at the wrong thing.
            for (id, (state, _)) in &bed.carry.deadlines {
                let found = bed.working.allocation(id).expect("deadline for nothing");
                assert!(!found.state().is_terminal());
                assert_eq!(*state, found.state(), "seed {seed} step {step}: {id}");
            }
            for id in bed.carry.terminal_since.keys() {
                assert!(bed.working.allocation(id).unwrap().state().is_terminal());
            }
            // The ledger is what the running workloads hold.
            for queue in ["a", "b"] {
                let held: u32 = bed
                    .queues
                    .running()
                    .values()
                    .filter(|run| run.queue == qid(queue))
                    .map(|run| run.gpus)
                    .sum();
                assert_eq!(
                    bed.quota.in_use(&qid(queue), &H100),
                    held,
                    "seed {seed} step {step}"
                );
            }
        }
    }
}
