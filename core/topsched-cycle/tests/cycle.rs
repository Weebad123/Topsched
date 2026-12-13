//! The cycle, end to end: one scheduler, one world, one decision at a
//! time. Each test commits what the cycle returns the way a driver
//! would and checks the world afterwards.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use common::{
    alloc_id, at, cohort_queue, hgx, ms, qid, queue, spec, spec_with, wid, Parts, Rng, World, H100,
    HOUR, MINUTE, NOW,
};
use topsched_admission::CheckState;
use topsched_cycle::cycle::{
    planning_due, PLAN_EAGER_ATTEMPTS, PLAN_RETRY_EVERY, TIE_SHUFFLE_STREAM,
    WARN_PREEMPTION_CALLED_OFF,
};
use topsched_cycle::decisions::{CommitUnit, CycleOutput, DecisionKind, Notice, QueueOp};
use topsched_cycle::inputs::Signal;
use topsched_cycle::policy::{AllowAllGate, FixedLimits, KindWeights, MaxLostWorkGate};
use topsched_cycle::rng::DetRng;
use topsched_cycle::{CycleError, PolicyConfig, PolicyRegistry, PolicySet, Scheduler, SplitMix64};
use topsched_index::{Delta, DeltaError};
use topsched_model::allocation::AllocationState;
use topsched_model::constraints::SparePolicy;
use topsched_model::ids::{Revision, WorkloadId};
use topsched_model::reasons::ReasonCode;
use topsched_model::reservation::ReservationState;
use topsched_model::workload::{LifecyclePolicy, Workload, WorkloadKind};

use DecisionKind::{
    Backfilled, LifecycleAdvanced, Pending, Placed, PreemptionExecuted, PreemptionPlanned,
    Rejected, Released, Reserved, RolledBack, Withdrawn,
};

fn scheduler_with(world: &World, set: PolicySet) -> Scheduler {
    Scheduler::new(
        world.snapshot.topology().clone(),
        PolicyRegistry::new(set).unwrap(),
        None,
    )
    .unwrap()
}

fn scheduler(world: &World, config: PolicyConfig) -> Scheduler {
    scheduler_with(world, PolicySet::builtin(config))
}

/// Thirty-two H100s; queues `a` and `b` may each hold all of them.
fn world() -> World {
    World::new(hgx(2, 2), vec![queue("a", 32, 32), queue("b", 32, 32)])
}

/// A batch job of `gpus` single-GPU ranks that says how long it runs,
/// if `runtime` is given, and gets a minute to checkpoint.
fn job(id: &str, queue: &str, class: &str, gpus: u32, runtime: Option<u64>) -> Workload {
    spec_with(
        id,
        queue,
        class,
        WorkloadKind::Batch,
        gpus,
        1,
        SparePolicy::NONE,
        LifecyclePolicy::new(true, ms(MINUTE), None, None, runtime.map(ms)).unwrap(),
        0,
    )
}

/// The kind and workload of every unit, in order.
fn decisions(output: &CycleOutput) -> Vec<(DecisionKind, Option<&str>)> {
    output
        .units
        .iter()
        .map(|unit| (unit.kind, unit.workload.as_ref().map(WorkloadId::as_str)))
        .collect()
}

fn unit_of<'a>(output: &'a CycleOutput, workload: &str) -> &'a CommitUnit {
    output
        .units
        .iter()
        .find(|unit| unit.workload == Some(wid(workload)))
        .unwrap_or_else(|| panic!("no unit about {workload}: {:?}", decisions(output)))
}

fn record_of<'a>(output: &'a CycleOutput, workload: &str) -> &'a topsched_cycle::DecisionRecord {
    let unit = unit_of(output, workload);
    &output.records[unit.seq as usize]
}

fn codes(output: &CycleOutput, workload: &str) -> Vec<ReasonCode> {
    record_of(output, workload)
        .top_reasons
        .iter()
        .map(|reason| reason.code)
        .collect()
}

/// One cycle with the signals that move every allocation one step on.
fn tick(world: &mut World, scheduler: &mut Scheduler) -> CycleOutput {
    world.now += 1_000;
    let signals = world.progress();
    let output = world.step(scheduler, signals);
    world.check_invariants();
    output
}

// ---------------------------------------------------------------------
// Placing
// ---------------------------------------------------------------------

#[test]
fn a_cycle_with_nothing_to_do_only_counts() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    let output = world.step(&mut scheduler, Vec::new());
    assert!(output.units.is_empty() && output.records.is_empty());
    assert_eq!(output.carry.cycle_counter, 1);
    assert_eq!(output.revision_base, Revision::new(1));
    assert_eq!(
        output.policy_fingerprint,
        PolicySet::default().fingerprint()
    );
    assert_eq!(output.metrics.placed, 0);
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(output.carry.cycle_counter, 2);
    world.check_invariants();
}

#[test]
fn a_new_workload_is_submitted_placed_started_and_charged_in_one_unit() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    world.submit(job("train", "a", "normal", 8, None));
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();

    assert_eq!(decisions(&output), [(Placed, Some("train"))]);
    let unit = &output.units[0];
    assert_eq!(unit.seq, 0);
    // The cluster: one Committed allocation of the whole gang.
    let [Delta::AddAllocation(allocation)] = unit.deltas.as_slice() else {
        panic!("{:?}", unit.deltas);
    };
    assert_eq!(allocation.state(), AllocationState::Committed);
    assert_eq!(allocation.workload(), &wid("train"));
    assert_eq!(allocation.ranks().len(), 8);
    assert_eq!(allocation.id().as_str(), "train-c0");
    assert_eq!(allocation.epoch(), world.epoch);
    // The queues: submitted, started, charged.
    let [QueueOp::Submit(entry), QueueOp::Start { workload, running }, QueueOp::ChargeQuota { queue, model, gpus }] =
        unit.queue_ops.as_slice()
    else {
        panic!("{:?}", unit.queue_ops);
    };
    assert_eq!(entry.workload, wid("train"));
    assert_eq!(workload, &wid("train"));
    assert_eq!(&running.allocation, allocation.id());
    assert_eq!((running.gpus, running.borrowed), (8, 0));
    assert_eq!(running.started_at, at(NOW));
    assert_eq!(running.checkpoint_grace, ms(MINUTE));
    assert_eq!((queue, model, *gpus), (&qid("a"), &H100, 8));
    assert!(unit.notices.is_empty());

    // The record says how it went.
    let record = &output.records[0];
    assert_eq!(record.cycle, 0);
    assert_eq!(record.revision, Revision::new(1));
    assert_eq!(record.policy_fingerprint, output.policy_fingerprint);
    assert_eq!(record.admission.as_deref(), Some("admitted on h100-sxm"));
    assert!(record.scope.is_some());
    assert!(record.score.is_some());
    assert!(record.top_reasons.is_empty());

    // The carried state: a deadline for the fabric, one cycle run.
    let timeout = PolicyConfig::default().fabric_ready_timeout.as_millis();
    assert_eq!(
        output.carry.deadlines[allocation.id()],
        (AllocationState::Committed, at(NOW + timeout))
    );
    assert_eq!(output.carry.cycle_counter, 1);
    assert_eq!(output.metrics.admitted, 1);
    assert_eq!(output.metrics.placed, 1);
    assert!(output.metrics.work_units > 0);
    assert_eq!(
        output.metrics.phase_work_units.values().sum::<u64>(),
        output.metrics.work_units
    );

    // The world after the commit.
    assert_eq!(world.state_of("train"), Some(AllocationState::Committed));
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 8);
    assert!(world.queues.pending().is_empty());
}

#[test]
fn a_gang_is_placed_whole_or_not_at_all() {
    let mut world = world();
    let mut scheduler = scheduler(
        &world,
        PolicyConfig {
            reservations_enabled: false,
            preemption_enabled: false,
            ..PolicyConfig::default()
        },
    );
    world.submit(job("first", "a", "normal", 20, None));
    world.submit(job("second", "b", "normal", 20, None));
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(
        decisions(&output),
        [(Placed, Some("first")), (Pending, Some("second"))]
    );
    // Twelve GPUs are free and twenty are asked for: none is given.
    assert_eq!(world.allocation_of("first").unwrap().ranks().len(), 20);
    assert!(world.allocation_of("second").is_none());
    assert_eq!(
        world.snapshot.free(world.snapshot.topology().root(), &H100),
        12
    );
    assert_eq!(codes(&output, "second"), [ReasonCode::InsufficientCapacity]);
    // The attempt is on record in the queue.
    let unit = unit_of(&output, "second");
    assert!(unit.deltas.is_empty());
    assert!(matches!(unit.queue_ops[0], QueueOp::Submit(_)));
    assert!(matches!(unit.queue_ops[1], QueueOp::RecordAttempt { .. }));
    let waiting = &world.queues.pending()[&wid("second")];
    assert_eq!(waiting.attempts, 1);
    assert_eq!(
        waiting.last_reasons.reasons()[0].code,
        ReasonCode::InsufficientCapacity
    );
}

#[test]
fn inference_goes_first_when_the_policy_says_so() {
    let submit = |world: &mut World| {
        world.submit(spec("a-batch", "a", "high", WorkloadKind::Batch, 4));
        world.submit(spec("m-train", "a", "normal", WorkloadKind::Training, 4));
        world.submit(spec("z-serve", "a", "low", WorkloadKind::Inference, 4));
    };
    let mut first = world();
    submit(&mut first);
    let output = first.step(&mut scheduler(&first, PolicyConfig::default()), Vec::new());
    assert_eq!(
        decisions(&output),
        [
            (Placed, Some("z-serve")),
            (Placed, Some("a-batch")),
            (Placed, Some("m-train"))
        ]
    );
    first.check_invariants();
    // Each replica of the inference workload is its own rank.
    assert_eq!(first.allocation_of("z-serve").unwrap().ranks().len(), 4);

    let mut plain = world();
    submit(&mut plain);
    let config = PolicyConfig {
        inference_first: false,
        ..PolicyConfig::default()
    };
    let output = plain.step(&mut scheduler(&plain, config), Vec::new());
    // By priority, then.
    assert_eq!(
        decisions(&output),
        [
            (Placed, Some("a-batch")),
            (Placed, Some("m-train")),
            (Placed, Some("z-serve"))
        ]
    );
    plain.check_invariants();
}

#[test]
fn signals_of_one_cycle_are_handled_in_lifecycle_order() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    world.submit(job("w", "a", "normal", 4, None));
    world.step(&mut scheduler, Vec::new());
    let allocation = world.allocation_of("w").unwrap().id().clone();
    // All three arrive together, the wrong way round, one twice.
    let output = world.step(
        &mut scheduler,
        vec![
            Signal::Started {
                allocation: allocation.clone(),
            },
            Signal::Bound {
                allocation: allocation.clone(),
            },
            Signal::FabricReady {
                allocation: allocation.clone(),
            },
            Signal::Bound {
                allocation: allocation.clone(),
            },
        ],
    );
    world.check_invariants();
    assert_eq!(world.state_of("w"), Some(AllocationState::Running));
    assert_eq!(decisions(&output), [(LifecycleAdvanced, Some("w")); 3]);
    assert_eq!(output.metrics.signals_applied, 3);
    assert_eq!(output.metrics.warnings, 0);
    assert!(output.carry.deadlines.is_empty());
}

#[test]
fn a_workload_runs_finishes_and_leaves_nothing_behind() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    world.submit(job("w", "a", "normal", 4, None));
    world.step(&mut scheduler, Vec::new());
    world.run_until_running(&mut scheduler, "w");
    let allocation = world.allocation_of("w").unwrap().id().clone();
    let started = world.queues.running()[&wid("w")].started_at;

    world.now += HOUR;
    let output = world.step(
        &mut scheduler,
        vec![Signal::JobFinished { workload: wid("w") }],
    );
    assert_eq!(decisions(&output), [(LifecycleAdvanced, Some("w"))]);
    assert_eq!(
        output.units[0].notices,
        vec![Notice::ReleaseRequested {
            allocation: allocation.clone()
        }]
    );
    world.check_invariants();

    let output = tick(&mut world, &mut scheduler);
    assert_eq!(decisions(&output), [(Released, Some("w"))]);
    assert_eq!(output.metrics.releases, 1);
    let ran = world.now - started.as_millis();
    assert!(output.units[0].queue_ops.contains(&QueueOp::ChargeUsage {
        queue: qid("a"),
        model: H100,
        gpu_ms: 4 * ran
    }));
    // Gone from the queues, the ledger and the specs.
    assert!(world.queues.running().is_empty() && world.queues.pending().is_empty());
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 0);
    assert!(world.specs.is_empty());
    assert_eq!(
        world.snapshot.free(world.snapshot.topology().root(), &H100),
        32
    );

    // The ended allocation is kept for a while, then removed.
    let retain = PolicyConfig::default().retain_terminal_for.as_millis();
    world.now += retain;
    let output = world.step(&mut scheduler, Vec::new());
    assert!(output.units.is_empty());
    world.now += 1;
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(decisions(&output), [(LifecycleAdvanced, None)]);
    assert_eq!(
        output.units[0].deltas,
        vec![Delta::RemoveAllocation(allocation)]
    );
    assert!(world.snapshot.allocations().is_empty());
    assert!(world.carry.terminal_since.is_empty());
    world.check_invariants();
}

#[test]
fn an_allocation_that_never_becomes_ready_is_rolled_back_and_placed_afresh() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    world.submit(job("w", "a", "normal", 4, None));
    world.step(&mut scheduler, Vec::new());
    let first = world.allocation_of("w").unwrap().id().clone();

    world.now += PolicyConfig::default().fabric_ready_timeout.as_millis();
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    // Rolled back by the sweep, and placed again in the same cycle.
    assert_eq!(
        decisions(&output),
        [(RolledBack, Some("w")), (Placed, Some("w"))]
    );
    assert_eq!(output.metrics.rollbacks, 1);
    assert_eq!(codes(&output, "w"), [ReasonCode::TimeBudgetExceeded]);
    let second = world.allocation_of("w").unwrap();
    assert_ne!(second.id(), &first);
    assert_eq!(second.id().as_str(), "w-c1");
    // The second attempt, numbered as such.
    assert_eq!(second.attempt().get(), 1);
    assert_eq!(
        world.snapshot.allocation(&first).unwrap().state(),
        AllocationState::RolledBack
    );
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 4);
}

// ---------------------------------------------------------------------
// Intake, admission checks, withdrawals
// ---------------------------------------------------------------------

#[test]
fn a_spec_that_cannot_be_submitted_is_rejected() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    // A queue nobody registered, and a class the registry does not have.
    world.submit(job("lost", "nowhere", "normal", 4, None));
    world.submit(job("posh", "a", "platinum", 4, None));
    world.submit(job("fine", "a", "normal", 4, None));
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(
        decisions(&output),
        [
            (Rejected, Some("lost")),
            (Rejected, Some("posh")),
            (Placed, Some("fine"))
        ]
    );
    for refused in ["lost", "posh"] {
        let unit = unit_of(&output, refused);
        assert!(unit.deltas.is_empty() && unit.queue_ops.is_empty());
        assert_eq!(
            codes(&output, refused),
            [ReasonCode::ConstraintUnsatisfiable]
        );
        assert!(record_of(&output, refused).top_reasons[0]
            .detail
            .contains("cannot be submitted"));
    }
    assert_eq!(output.metrics.rejected, 2);
    // The driver dropped the specs; they do not come back.
    assert_eq!(world.specs.len(), 1);
    assert!(world.step(&mut scheduler, Vec::new()).units.is_empty());
}

#[test]
fn a_workload_that_can_never_run_here_is_rejected_by_admission() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    // More GPUs than the cluster has.
    world.submit(job("huge", "a", "normal", 33, None));
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(decisions(&output), [(Rejected, Some("huge"))]);
    assert_eq!(codes(&output, "huge"), [ReasonCode::InsufficientCapacity]);
    assert_eq!(
        record_of(&output, "huge").admission.as_deref(),
        Some("rejected")
    );
    let unit = unit_of(&output, "huge");
    assert!(matches!(unit.queue_ops[0], QueueOp::Submit(_)));
    assert!(matches!(unit.queue_ops[1], QueueOp::RecordAttempt { .. }));
    // It stays in its queue, refused again each cycle, until its owner
    // withdraws it.
    assert!(world.queues.pending().contains_key(&wid("huge")));
    let output = world.step(
        &mut scheduler,
        vec![Signal::Withdraw {
            workload: wid("huge"),
        }],
    );
    assert_eq!(decisions(&output), [(Withdrawn, Some("huge"))]);
    assert!(world.queues.pending().is_empty());
    assert!(world.specs.is_empty());
    world.check_invariants();
}

#[test]
fn a_workload_waits_for_its_admission_checks() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    world.submit(job("w", "a", "normal", 4, None));
    let check = |name: &str, state| Signal::AdmissionCheck {
        workload: wid("w"),
        check: name.into(),
        state,
    };
    // Two checks are announced as it is submitted.
    let output = world.step(
        &mut scheduler,
        vec![
            check("budget", CheckState::Pending),
            check("license", CheckState::Pending),
        ],
    );
    world.check_invariants();
    // A unit for each check; admission does not look at a workload
    // whose checks are open.
    assert_eq!(
        decisions(&output),
        [(Pending, Some("w")), (Pending, Some("w"))]
    );
    // The first unit about it submits it.
    assert!(matches!(output.units[0].queue_ops[0], QueueOp::Submit(_)));
    assert!(matches!(
        output.units[0].queue_ops[1],
        QueueOp::SetCheck { .. }
    ));
    assert_eq!(output.units[1].queue_ops.len(), 1);
    assert_eq!(
        record_of(&output, "w").top_reasons[0].code,
        ReasonCode::AdmissionCheckPending
    );
    assert!(world.queues.pending().contains_key(&wid("w")));
    assert_eq!(world.queues.pending()[&wid("w")].admission_checks.len(), 2);

    // One passes: still waiting for the other.
    let output = world.step(&mut scheduler, vec![check("budget", CheckState::Ready)]);
    assert_eq!(decisions(&output), [(Pending, Some("w"))]);
    assert!(output.records[0].top_reasons[0]
        .detail
        .contains("still waits for license"));
    // The other passes: placed in the same cycle.
    let output = world.step(&mut scheduler, vec![check("license", CheckState::Ready)]);
    assert_eq!(
        decisions(&output),
        [(LifecycleAdvanced, Some("w")), (Placed, Some("w"))]
    );
    world.check_invariants();

    // A check that refuses rejects.
    world.submit(job("v", "a", "normal", 4, None));
    let output = world.step(
        &mut scheduler,
        vec![Signal::AdmissionCheck {
            workload: wid("v"),
            check: "budget".into(),
            state: CheckState::Rejected,
        }],
    );
    assert_eq!(decisions(&output), [(Rejected, Some("v"))]);
    assert!(world.queues.pending().contains_key(&wid("v")));
    // And one for a workload that does not wait is answered with a
    // warning.
    let output = world.step(&mut scheduler, vec![check("budget", CheckState::Ready)]);
    assert_eq!(output.metrics.warnings, 1);
    assert_eq!(output.metrics.signals_applied, 0);
}

#[test]
fn a_new_workload_can_be_withdrawn_before_it_was_ever_decided() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    world.submit(job("w", "a", "normal", 4, None));
    let output = world.step(
        &mut scheduler,
        vec![Signal::Withdraw { workload: wid("w") }],
    );
    assert_eq!(decisions(&output), [(Withdrawn, Some("w"))]);
    assert!(matches!(output.units[0].queue_ops[0], QueueOp::Submit(_)));
    assert!(matches!(
        output.units[0].queue_ops[1],
        QueueOp::Withdraw { .. }
    ));
    assert!(world.specs.is_empty() && world.queues.pending().is_empty());
    world.check_invariants();
}

// ---------------------------------------------------------------------
// Limits on the work of a cycle
// ---------------------------------------------------------------------

#[test]
fn a_cycle_admits_no_more_than_the_policy_allows() {
    let mut world = world();
    let set = PolicySet::new(
        PolicyConfig::default(),
        Box::new(KindWeights),
        Box::new(AllowAllGate),
        Box::new(FixedLimits { max: 2 }),
    );
    let mut scheduler = scheduler_with(&world, set);
    for id in ["w1", "w2", "w3", "w4", "w5"] {
        world.submit(job(id, "a", "normal", 2, None));
    }
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(
        decisions(&output),
        [
            (Placed, Some("w1")),
            (Placed, Some("w2")),
            // Submitted, and told to wait their turn.
            (Pending, Some("w3")),
            (Pending, Some("w4")),
            (Pending, Some("w5")),
        ]
    );
    assert_eq!(output.metrics.admitted, 2);
    for waiting in ["w3", "w4", "w5"] {
        let unit = unit_of(&output, waiting);
        assert!(matches!(unit.queue_ops.as_slice(), [QueueOp::Submit(_)]));
        assert_eq!(codes(&output, waiting), [ReasonCode::TimeBudgetExceeded]);
        assert_eq!(world.queues.pending()[&wid(waiting)].attempts, 0);
    }
    // Two more each cycle, and nothing is said about those not reached.
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(
        decisions(&output),
        [(Placed, Some("w3")), (Placed, Some("w4"))]
    );
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(decisions(&output), [(Placed, Some("w5"))]);
    world.check_invariants();
}

#[test]
fn a_cycle_stops_placing_when_its_work_budget_is_spent() {
    let mut world = world();
    let config = PolicyConfig {
        // Taking in three workloads, the sweep and three admission
        // decisions cost seven units: enough is left for one placement
        // to start, and none after it.
        max_cycle_work_units: 8,
        ..PolicyConfig::default()
    };
    let mut scheduler = scheduler(&world, config);
    for id in ["w1", "w2", "w3"] {
        world.submit(job(id, "a", "normal", 2, None));
    }
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(
        decisions(&output),
        [
            (Placed, Some("w1")),
            (Pending, Some("w2")),
            (Pending, Some("w3"))
        ]
    );
    for waiting in ["w2", "w3"] {
        assert_eq!(codes(&output, waiting), [ReasonCode::TimeBudgetExceeded]);
        // Admitted, tried and on record.
        assert_eq!(world.queues.pending()[&wid(waiting)].attempts, 1);
    }
    assert_eq!(output.metrics.admitted, 3);
    assert!(output.metrics.work_units >= 8);
}

// ---------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------

/// A world in the middle of things: the base fixture.
fn busy() -> World {
    World::of(Parts::base().build())
}

#[test]
fn the_base_fixture_runs_and_commits() {
    let mut world = busy();
    let signals = Parts::base().signals;
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    let output = world.step(&mut scheduler, signals);
    world.check_invariants();
    // The two signals about nothing were answered with warnings.
    assert_eq!(output.metrics.warnings, 2);
    // The fabric of r-committed is ready, victim-2 acknowledged, and
    // the allocation that was being released is released.
    assert_eq!(output.metrics.signals_applied, 3);
    assert_eq!(
        world.state_of("r-committed"),
        Some(AllocationState::FabricReady)
    );
    assert_eq!(
        world
            .snapshot
            .allocation(&alloc_id("gone"))
            .unwrap()
            .state(),
        AllocationState::Released
    );
    // Both victims have acknowledged now: the preemption is carried out.
    assert_eq!(output.metrics.preemptions_executed, 1);
    assert_eq!(world.state_of("victim-1"), Some(AllocationState::Releasing));
    assert_eq!(world.state_of("victim-2"), Some(AllocationState::Releasing));
    assert!(world.carry.preemptions_in_flight.is_empty());
    // The new submission was taken in.
    assert!(
        world.queues.pending().contains_key(&wid("fresh"))
            || world.queues.running().contains_key(&wid("fresh"))
    );
    assert_eq!(output.carry.cycle_counter, 8);
    assert!(output.records.iter().all(|record| record.cycle == 7));
}

#[test]
fn the_same_inputs_give_the_same_output() {
    let world = busy();
    let signals = Parts::base().signals;
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    let first = scheduler.run(world.inputs(signals.clone())).unwrap();
    // Again on the same scheduler, whose placers have been used.
    let again = scheduler.run(world.inputs(signals.clone())).unwrap();
    assert_eq!(again, first);
    // On a new scheduler.
    let fresh = self::scheduler(&world, PolicyConfig::default())
        .run(world.inputs(signals.clone()))
        .unwrap();
    assert_eq!(fresh, first);
    // On a scheduler that has done something else in between.
    let mut other = self::world();
    other.submit(job("x", "a", "normal", 8, None));
    let mut used = self::scheduler(&other, PolicyConfig::default());
    other.step(&mut used, Vec::new());
    assert_eq!(used.run(world.inputs(signals.clone())).unwrap(), first);
    // Serialized, byte for byte.
    assert_eq!(
        serde_json::to_string(&again).unwrap(),
        serde_json::to_string(&first).unwrap()
    );
}

#[test]
fn the_order_signals_arrive_in_does_not_matter() {
    let world = busy();
    let mut signals = Parts::base().signals;
    signals.extend([
        Signal::JobFinished {
            workload: wid("r-running"),
        },
        Signal::Bound {
            allocation: alloc_id("r-fabric"),
        },
        Signal::Started {
            allocation: alloc_id("r-bound"),
        },
        Signal::Withdraw {
            workload: wid("p-2"),
        },
        Signal::AdmissionCheck {
            workload: wid("p-1"),
            check: "budget".into(),
            state: CheckState::Ready,
        },
    ]);
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    let expected = scheduler.run(world.inputs(signals.clone())).unwrap();
    let mut rng = Rng(0xC0FFEE);
    for _ in 0..20 {
        // Shuffled, and some of them repeated.
        let mut shuffled = signals.clone();
        for index in (1..shuffled.len()).rev() {
            shuffled.swap(index, rng.below(index as u32 + 1) as usize);
        }
        let repeat = shuffled[rng.below(shuffled.len() as u32) as usize].clone();
        shuffled.push(repeat);
        assert_eq!(scheduler.run(world.inputs(shuffled)).unwrap(), expected);
    }
}

#[test]
fn equal_workloads_go_by_id_or_by_the_seed() {
    let ids: Vec<String> = (0..12).map(|n| format!("w{n:02}")).collect();
    let order = |shuffle: bool, seed: u64| -> Vec<String> {
        let mut world = world();
        world.seed = seed;
        for id in &ids {
            world.submit(job(id, "a", "normal", 1, None));
        }
        let config = PolicyConfig {
            tie_shuffle: shuffle,
            ..PolicyConfig::default()
        };
        let output = world.step(&mut scheduler(&world, config), Vec::new());
        world.check_invariants();
        assert_eq!(output.metrics.placed, 12);
        output
            .units
            .iter()
            .map(|unit| unit.workload.as_ref().unwrap().to_string())
            .collect()
    };
    // Without the shuffle: by ID, whatever the seed.
    assert_eq!(order(false, 1), ids);
    assert_eq!(order(false, 2), ids);

    // With it: the order a SplitMix64 on the tie-shuffle stream of the
    // seed puts the IDs in.
    let expected = |seed: u64| {
        let mut shuffled = ids.clone();
        SplitMix64::for_stream(seed, TIE_SHUFFLE_STREAM).shuffle(&mut shuffled);
        shuffled
    };
    let mut seen = BTreeSet::new();
    for seed in 0..16 {
        let got = order(true, seed);
        assert_eq!(got, expected(seed), "seed {seed}");
        // The same seed, the same order.
        assert_eq!(order(true, seed), got);
        let mut sorted = got.clone();
        sorted.sort();
        assert_eq!(sorted, ids);
        seen.insert(got);
    }
    // Other seeds, other orders.
    assert!(seen.len() > 12, "{} orders from 16 seeds", seen.len());
}

#[test]
fn the_shuffle_only_decides_between_equals() {
    let mut world = world();
    world.seed = 7;
    for (id, class) in [
        ("w1", "low"),
        ("w2", "high"),
        ("w3", "normal"),
        ("w4", "high"),
    ] {
        world.submit(job(id, "a", class, 1, None));
    }
    let config = PolicyConfig {
        tie_shuffle: true,
        ..PolicyConfig::default()
    };
    let output = world.step(&mut scheduler(&world, config), Vec::new());
    let order: Vec<&str> = decisions(&output)
        .iter()
        .map(|(_, id)| id.unwrap())
        .collect();
    // Priority first; only w2 and w4 are equal.
    assert!(
        order[..2].contains(&"w2") && order[..2].contains(&"w4"),
        "{order:?}"
    );
    assert_eq!(&order[2..], ["w3", "w1"]);
}

#[test]
fn the_active_policy_decides_and_signs_the_output() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    let strict = PolicySet::new(
        PolicyConfig {
            name: "strict".into(),
            ..PolicyConfig::default()
        },
        Box::new(KindWeights),
        Box::new(AllowAllGate),
        Box::new(FixedLimits { max: 1 }),
    );
    let fingerprint = strict.fingerprint();
    assert_ne!(fingerprint, PolicySet::default().fingerprint());
    scheduler.policies_mut().register(strict).unwrap();

    world.submit(job("w1", "a", "normal", 2, None));
    world.submit(job("w2", "a", "normal", 2, None));
    world.submit(job("w3", "a", "normal", 2, None));
    // Registered is not active.
    let output = scheduler.run(world.inputs(Vec::new())).unwrap();
    assert_eq!(
        output.policy_fingerprint,
        PolicySet::default().fingerprint()
    );
    assert_eq!(output.metrics.placed, 3);

    scheduler.policies_mut().activate("strict", 1).unwrap();
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(output.policy_fingerprint, fingerprint);
    assert!(output
        .records
        .iter()
        .all(|record| record.policy_fingerprint == fingerprint));
    assert_eq!(output.metrics.placed, 1);
    world.check_invariants();
}

// ---------------------------------------------------------------------
// Snapshot mismatches
// ---------------------------------------------------------------------

fn inconsistent(result: Result<CycleOutput, CycleError>) -> String {
    match result {
        Err(CycleError::InconsistentInputs(text)) => text,
        other => panic!("expected inconsistent inputs, got {other:?}"),
    }
}

#[test]
fn a_snapshot_of_another_topology_is_refused() {
    let world = world();
    // A scheduler for a cluster of another size.
    let mut other = Scheduler::new(hgx(1, 2), PolicyRegistry::default(), None).unwrap();
    let text = inconsistent(other.run(world.inputs(Vec::new())));
    assert!(text.contains("another topology"), "{text}");
    // A topology of the same shape, built separately, is the cluster.
    let mut twin = Scheduler::new(hgx(2, 2), PolicyRegistry::default(), None).unwrap();
    assert!(!Arc::ptr_eq(twin.topology(), world.snapshot.topology()));
    assert!(twin.run(world.inputs(Vec::new())).is_ok());
}

#[test]
fn inputs_whose_parts_disagree_are_refused_and_nothing_is_decided() {
    let base = Parts::base();
    let good = World::of(base.build());
    let mut scheduler = scheduler(&good, PolicyConfig::default());
    let expected = scheduler.run(good.inputs(base.signals.clone())).unwrap();

    type Break = (&'static str, fn(&mut Parts), &'static str);
    let breaks: [Break; 7] = [
        (
            "a running workload whose allocation the snapshot does not have",
            |parts| {
                parts
                    .allocations
                    .retain(|found| found.id() != &alloc_id("r-running"))
            },
            "running-has-allocation",
        ),
        (
            "an allocation held for a workload that does not run",
            |parts| {
                parts
                    .running
                    .retain(|(entry, _)| entry.workload != wid("r-bound"))
            },
            "held-by-running",
        ),
        (
            "a workload without a spec",
            |parts| drop(parts.specs.remove(&wid("p-1"))),
            "workload-has-spec",
        ),
        (
            "a deadline for an allocation that has ended",
            |parts| {
                let deadline = (AllocationState::Releasing, at(NOW));
                parts.carry.deadlines.insert(alloc_id("old"), deadline);
            },
            "deadline-for-live",
        ),
        (
            "an allocation carried as ended that still runs",
            |parts| {
                parts
                    .carry
                    .terminal_since
                    .insert(alloc_id("r-running"), at(NOW));
            },
            "terminal-has-ended",
        ),
        (
            "a queue the ledger does not have",
            |parts| drop(parts.ledger_queues.pop()),
            "ledger-has-queue",
        ),
        (
            "a clock that ran backwards",
            |parts| parts.history_at = parts.now + 1,
            "time-moves-on",
        ),
    ];
    for (what, change, rule) in breaks {
        let mut parts = base.clone();
        change(&mut parts);
        // The ledger is built from the registry's queues in the
        // fixture; a queue it lacks holds nothing.
        let text = inconsistent(scheduler.run(parts.build()));
        assert!(text.starts_with(rule), "{what}: {text}");
        // The scheduler is none the worse for it.
        assert_eq!(
            scheduler.run(good.inputs(base.signals.clone())).unwrap(),
            expected,
            "after {what}"
        );
    }
}

#[test]
fn an_output_holds_for_the_revision_it_read_and_no_other() {
    let mut world = world();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    world.submit(job("w", "a", "normal", 4, None));
    let before = world.clone();
    let output = scheduler.run(world.inputs(Vec::new())).unwrap();
    // It says which revision it read, in the output and in every record.
    assert_eq!(output.revision_base, world.snapshot.revision());
    assert!(output
        .records
        .iter()
        .all(|record| record.revision == output.revision_base));
    world.commit(&output);
    world.check_invariants();
    let unit = &output.units[0];

    // Committed a second time, on the cluster as it is now: refused,
    // and neither the cluster nor the queues change.
    let snapshot = world.snapshot.clone();
    let (queues, quota) = (world.queues.clone(), world.quota.clone());
    let next = world.snapshot.revision().checked_next().unwrap();
    let error = unit
        .commit(
            &world.snapshot,
            &mut world.queues,
            &mut world.quota,
            &mut world.history,
            next,
            at(NOW),
        )
        .unwrap_err();
    assert!(
        matches!(error, CycleError::Delta(DeltaError::DuplicateAllocation(_))),
        "{error:?}"
    );
    assert_eq!(world.snapshot.revision(), snapshot.revision());
    assert_eq!(world.snapshot.allocations(), snapshot.allocations());
    assert!(world.queues == queues && world.quota == quota);

    // Committed at a revision the cluster has passed: refused.
    let mut stale = before.clone();
    let error = unit
        .commit(
            &stale.snapshot,
            &mut stale.queues,
            &mut stale.quota,
            &mut stale.history,
            stale.snapshot.revision(),
            at(NOW),
        )
        .unwrap_err();
    assert!(
        matches!(error, CycleError::Delta(DeltaError::StaleRevision { .. })),
        "{error:?}"
    );
    assert!(stale.queues == before.queues);

    // An output made before the cluster moved on does not fit it any
    // more: its GPUs were given to another workload meanwhile.
    let mut moved = before.clone();
    moved.submit(job("other", "b", "high", 32, None));
    moved.specs.remove(&wid("w"));
    moved.step(&mut scheduler, Vec::new());
    assert_ne!(moved.snapshot.revision(), output.revision_base);
    let next = moved.snapshot.revision().checked_next().unwrap();
    let mut queues = moved.queues.clone();
    let error = unit
        .commit(
            &moved.snapshot,
            &mut queues,
            &mut moved.quota,
            &mut moved.history,
            next,
            at(NOW),
        )
        .unwrap_err();
    assert!(matches!(error, CycleError::Delta(_)), "{error:?}");
    assert!(
        queues == moved.queues,
        "a refused unit left the queues changed"
    );
    moved.check_invariants();
}

#[test]
fn every_unit_commits_to_a_snapshot_that_recounts_clean() {
    // After each unit, not only after each cycle.
    let mut world = busy();
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    for id in ["n1", "n2", "n3"] {
        world.submit(job(id, "a", "normal", 2, Some(HOUR)));
    }
    let output = scheduler.run(world.inputs(Parts::base().signals)).unwrap();
    assert!(output.units.len() > 6);
    for unit in &output.units {
        let revision = world.snapshot.revision().checked_next().unwrap();
        world.snapshot = unit
            .commit(
                &world.snapshot,
                &mut world.queues,
                &mut world.quota,
                &mut world.history,
                revision,
                at(world.now),
            )
            .unwrap();
        let mismatches = world.snapshot.check();
        assert!(
            mismatches.is_empty(),
            "after unit {}: {mismatches:?}",
            unit.seq
        );
    }
    world.carry = output.carry.clone();
    world.check_invariants();
}

// ---------------------------------------------------------------------
// Quota
// ---------------------------------------------------------------------

#[test]
fn a_queue_never_holds_more_than_its_limit() {
    let mut world = World::new(hgx(2, 2), vec![queue("a", 8, 8), queue("b", 32, 32)]);
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    for id in ["w1", "w2", "w3"] {
        world.submit(job(id, "a", "normal", 4, None));
    }
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(
        decisions(&output),
        [
            (Placed, Some("w1")),
            (Placed, Some("w2")),
            (Pending, Some("w3"))
        ]
    );
    assert_eq!(codes(&output, "w3"), [ReasonCode::QuotaExceeded]);
    assert_eq!(
        record_of(&output, "w3").admission.as_deref(),
        Some("blocked on quota")
    );
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 8);
    // Twenty-four GPUs stand free; quota is not capacity.
    assert_eq!(
        world.snapshot.free(world.snapshot.topology().root(), &H100),
        24
    );
    // It stays that way however often the cycle runs.
    for _ in 0..3 {
        let output = tick(&mut world, &mut scheduler);
        assert_eq!(unit_of(&output, "w3").kind, Pending);
        assert_eq!(world.quota.in_use(&qid("a"), &H100), 8);
    }
    // A workload that alone exceeds the limit is no different.
    world.submit(job("w4", "a", "high", 9, None));
    let output = tick(&mut world, &mut scheduler);
    assert_eq!(unit_of(&output, "w4").kind, Pending);
    assert_eq!(codes(&output, "w4"), [ReasonCode::QuotaExceeded]);

    // Quota that is released is quota again.
    world.run_until_running(&mut scheduler, "w1");
    world.step(
        &mut scheduler,
        vec![Signal::JobFinished {
            workload: wid("w1"),
        }],
    );
    let output = tick(&mut world, &mut scheduler);
    assert_eq!(unit_of(&output, "w1").kind, Released);
    assert_eq!(unit_of(&output, "w3").kind, Placed);
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 8);
}

#[test]
fn a_queue_borrows_from_its_cohort_and_no_further() {
    // a and b share a cohort: a is guaranteed 8 and may hold 24, b is
    // guaranteed 16. c stands alone.
    let mut world = World::new(
        hgx(2, 2),
        vec![
            cohort_queue("a", 8, 24, "pool"),
            cohort_queue("b", 16, 16, "pool"),
            queue("c", 8, 32),
        ],
    );
    let mut scheduler = scheduler(
        &world,
        PolicyConfig {
            preemption_enabled: false,
            reservations_enabled: false,
            ..PolicyConfig::default()
        },
    );
    world.submit(job("a1", "a", "normal", 16, None));
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(decisions(&output), [(Placed, Some("a1"))]);
    assert_eq!(
        record_of(&output, "a1").admission.as_deref(),
        Some("admitted on h100-sxm, borrowing 8")
    );
    let running = &world.queues.running()[&wid("a1")];
    assert_eq!((running.gpus, running.borrowed), (16, 8));
    assert!(running.can_be_reclaimed_from);

    // Eight more would be within a's limit, but b has only eight left
    // to lend and a already borrows eight of them.
    world.submit(job("a2", "a", "normal", 8, None));
    world.submit(job("a3", "a", "normal", 9, None));
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(unit_of(&output, "a2").kind, Placed);
    assert_eq!(world.queues.running()[&wid("a2")].borrowed, 8);
    assert_eq!(unit_of(&output, "a3").kind, Pending);
    assert_eq!(codes(&output, "a3"), [ReasonCode::QuotaExceeded]);
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 24);

    // A queue without a cohort cannot go beyond its guarantee, though
    // its limit is higher.
    world.submit(job("c1", "c", "normal", 8, None));
    world.submit(job("c2", "c", "normal", 1, None));
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(unit_of(&output, "c1").kind, Placed);
    assert_eq!(world.queues.running()[&wid("c1")].borrowed, 0);
    assert_eq!(unit_of(&output, "c2").kind, Pending);
    assert_eq!(codes(&output, "c2"), [ReasonCode::QuotaExceeded]);
}

#[test]
fn what_one_cycle_admits_counts_against_the_quota_at_once() {
    let mut world = World::new(hgx(2, 2), vec![queue("a", 16, 16), queue("b", 32, 32)]);
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    for n in 0..8 {
        world.submit(job(&format!("w{n}"), "a", "normal", 3, None));
    }
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    // Five times three fits sixteen; the sixth does not.
    assert_eq!(output.metrics.placed, 5);
    assert_eq!(output.metrics.pending, 3);
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 15);
    for unit in output.units.iter().filter(|unit| unit.kind == Pending) {
        let record = &output.records[unit.seq as usize];
        assert_eq!(record.top_reasons[0].code, ReasonCode::QuotaExceeded);
    }
}

#[test]
fn quota_is_charged_for_what_is_held_and_released_for_what_was() {
    let mut world = World::new(hgx(2, 2), vec![queue("a", 16, 16), queue("b", 16, 16)]);
    let mut scheduler = scheduler(&world, PolicyConfig::default());
    let mut rng = Rng(0xBEEF);
    let mut next = 0u32;
    for round in 0..60 {
        // Submit a few, finish a few, withdraw a few, fail a few.
        for _ in 0..rng.below(3) {
            let queue = rng.pick(&["a", "b"]);
            let gpus = 1 + rng.below(8);
            world.submit(job(&format!("w{next}"), queue, "normal", gpus, None));
            next += 1;
        }
        let mut signals = world.progress();
        let known: Vec<WorkloadId> = world.specs.keys().cloned().collect();
        for id in known {
            let running = world.state_of(id.as_str()) == Some(AllocationState::Running);
            if running && rng.chance(25) {
                signals.push(Signal::JobFinished { workload: id });
            } else if rng.chance(5) {
                signals.push(Signal::Withdraw { workload: id });
            } else if let (Some(allocation), true) =
                (world.allocation_of(id.as_str()), rng.chance(5))
            {
                signals.push(Signal::BindFailed {
                    allocation: allocation.id().clone(),
                    detail: "flaky".into(),
                });
            }
        }
        world.now += MINUTE;
        world.step(&mut scheduler, signals);
        // The ledger equals what the allocations hold, queue by queue;
        // no queue is over its limit. `check_invariants` asserts both.
        world.check_invariants();
        for queue in ["a", "b"] {
            assert!(
                world.quota.in_use(&qid(queue), &H100) <= 16,
                "round {round}"
            );
        }
    }
    assert!(next > 30);
}

// ---------------------------------------------------------------------
// Reservations and backfill
// ---------------------------------------------------------------------

/// A world where `filler` runs on 24 of the 32 GPUs for an hour and
/// `big` wants 16.
fn crowded(config: PolicyConfig) -> (World, Scheduler, CycleOutput) {
    let mut world = world();
    let mut scheduler = scheduler(&world, config);
    world.submit(job("filler", "a", "normal", 24, Some(HOUR)));
    world.step(&mut scheduler, Vec::new());
    world.run_until_running(&mut scheduler, "filler");
    world.submit(job("big", "b", "normal", 16, Some(HOUR)));
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    (world, scheduler, output)
}

#[test]
fn a_large_workload_that_finds_no_room_gets_a_reservation() {
    let (mut world, mut scheduler, output) = crowded(PolicyConfig::default());
    assert_eq!(decisions(&output), [(Reserved, Some("big"))]);
    let unit = &output.units[0];
    let [Delta::AddReservation(reservation)] = unit.deltas.as_slice() else {
        panic!("{:?}", unit.deltas);
    };
    assert_eq!(reservation.workload(), &wid("big"));
    assert_eq!(reservation.total_gpus(), 16);
    assert_eq!(reservation.state(), ReservationState::Active);
    // The room is expected when the filler's hour is up.
    let filler_ends = world.queues.running()[&wid("filler")].expected_end.unwrap();
    assert_eq!(reservation.expected_start(), filler_ends);
    assert!(unit
        .notices
        .contains(&Notice::ReservationCreated(reservation.id().clone())));
    // Reserved says why the workload waits, and the attempt is on record.
    assert_eq!(
        codes(&output, "big"),
        [
            ReasonCode::InsufficientCapacity,
            ReasonCode::ReservationHeld
        ]
    );
    assert!(unit
        .queue_ops
        .iter()
        .any(|op| matches!(op, QueueOp::RecordAttempt { .. })));
    assert_eq!(
        record_of(&output, "big").scope,
        Some(reservation.claims()[0].domain())
    );
    assert_eq!(output.metrics.reservations, 1);
    let id = reservation.id().clone();

    // The reservation stands from cycle to cycle, and while its time
    // has not come nothing is planned again.
    let output = tick(&mut world, &mut scheduler);
    assert_eq!(decisions(&output), [(Pending, Some("big"))]);
    assert!(record_of(&output, "big")
        .notes
        .iter()
        .any(|note| note.contains("stands")));
    assert_eq!(
        codes(&output, "big"),
        [
            ReasonCode::InsufficientCapacity,
            ReasonCode::ReservationHeld
        ]
    );
    assert!(!output.metrics.phase_work_units.contains_key("planning"));
    assert_eq!(world.snapshot.reservations().len(), 1);

    // The filler ends; the room is the reserver's.
    world.now += 50 * MINUTE;
    world.step(
        &mut scheduler,
        vec![Signal::JobFinished {
            workload: wid("filler"),
        }],
    );
    let output = tick(&mut world, &mut scheduler);
    assert_eq!(
        decisions(&output),
        [(Released, Some("filler")), (Placed, Some("big"))]
    );
    // Placing it consumes its reservation, in the same unit.
    assert!(unit_of(&output, "big")
        .deltas
        .contains(&Delta::SetReservationState {
            id: id.clone(),
            state: ReservationState::Consumed
        }));
    // A reservation that has ended is removed by the next cycle.
    let output = tick(&mut world, &mut scheduler);
    assert!(output
        .units
        .iter()
        .any(|unit| unit.deltas == vec![Delta::RemoveReservation(id.clone())]));
    assert!(world.snapshot.reservations().is_empty());
}

#[test]
fn small_workloads_and_policies_without_reservations_get_none() {
    // Below the policy's minimum.
    let config = PolicyConfig {
        reservation_min_gpus: 17,
        preemption_enabled: false,
        ..PolicyConfig::default()
    };
    let (world, _, output) = crowded(config);
    assert_eq!(decisions(&output), [(Pending, Some("big"))]);
    assert!(world.snapshot.reservations().is_empty());
    // At the minimum.
    let config = PolicyConfig {
        reservation_min_gpus: 16,
        preemption_enabled: false,
        ..PolicyConfig::default()
    };
    assert_eq!(decisions(&crowded(config).2), [(Reserved, Some("big"))]);
    // Switched off.
    let config = PolicyConfig {
        reservations_enabled: false,
        preemption_enabled: false,
        ..PolicyConfig::default()
    };
    let (world, _, output) = crowded(config);
    assert_eq!(decisions(&output), [(Pending, Some("big"))]);
    assert_eq!(codes(&output, "big"), [ReasonCode::InsufficientCapacity]);
    assert!(world.snapshot.reservations().is_empty());
}

#[test]
fn reserved_capacity_is_lent_to_workloads_that_are_gone_in_time() {
    let (mut world, mut scheduler, _) = crowded(PolicyConfig::default());
    let reservation = world
        .snapshot
        .reservations()
        .values()
        .next()
        .unwrap()
        .clone();
    // Eight GPUs are free, all of them held for `big`.
    world.submit(job("short", "b", "normal", 4, Some(10 * MINUTE)));
    world.submit(job("long", "b", "normal", 4, Some(3 * HOUR)));
    world.now += MINUTE;
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(unit_of(&output, "short").kind, Backfilled);
    assert_eq!(unit_of(&output, "long").kind, Pending);
    assert_eq!(unit_of(&output, "big").kind, Pending);
    assert_eq!(output.metrics.backfills, 1);
    assert!(record_of(&output, "short")
        .notes
        .iter()
        .any(|note| note.contains(reservation.id().as_str())));
    // The lender's reservation is untouched, and the borrower is given
    // notice: it is stopped when the capacity is due back.
    assert_eq!(
        world
            .snapshot
            .reservation(reservation.id())
            .unwrap()
            .state(),
        ReservationState::Active
    );
    assert_eq!(
        world.carry.stop_deadlines[&wid("short")],
        reservation.expected_start()
    );

    // With backfill off nobody is let onto reserved capacity.
    let config = PolicyConfig {
        backfill_enabled: false,
        ..PolicyConfig::default()
    };
    let (mut world, mut scheduler, _) = crowded(config);
    world.submit(job("short", "b", "normal", 4, Some(10 * MINUTE)));
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(unit_of(&output, "short").kind, Pending);
    assert_eq!(output.metrics.backfills, 0);
}

#[test]
fn a_borrower_that_overstays_is_stopped_and_waits_again() {
    let (mut world, mut scheduler, _) = crowded(PolicyConfig::default());
    world.submit(job("short", "b", "normal", 4, Some(10 * MINUTE)));
    world.now += MINUTE;
    world.step(&mut scheduler, Vec::new());
    world.run_until_running(&mut scheduler, "short");
    let due = world.carry.stop_deadlines[&wid("short")].as_millis();

    // It does not end by itself. At the deadline it is stopped.
    world.now = due;
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    let unit = unit_of(&output, "short");
    assert_eq!(unit.kind, LifecycleAdvanced);
    assert!(matches!(unit.notices[0], Notice::ReleaseRequested { .. }));
    assert_eq!(world.state_of("short"), Some(AllocationState::Releasing));
    assert!(world.carry.stop_deadlines.is_empty());
    assert!(world.carry.requeue_on_release.contains(&wid("short")));
    // Released: back in its queue, not finished.
    let output = tick(&mut world, &mut scheduler);
    let released = output
        .units
        .iter()
        .find(|unit| unit.kind == Released)
        .expect("a release");
    assert!(matches!(released.queue_ops[0], QueueOp::Requeue { .. }));
    assert!(
        world.queues.pending().contains_key(&wid("short"))
            || world.queues.running().contains_key(&wid("short"))
    );
    assert!(world.specs.contains_key(&wid("short")));
    assert!(world.carry.requeue_on_release.is_empty());
}

#[test]
fn reservations_expire_are_cancelled_and_are_cleared_away() {
    let (mut world, mut scheduler, _) = crowded(PolicyConfig {
        preemption_enabled: false,
        ..PolicyConfig::default()
    });
    let id = world.snapshot.reservations().keys().next().unwrap().clone();
    let expires = world.snapshot.reservation(&id).unwrap().expires_at();

    // The filler overruns, and the reservation's time runs out: it is
    // expired, and a new one is planned in the same cycle.
    world.now = expires.as_millis();
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(
        decisions(&output),
        [(LifecycleAdvanced, Some("big")), (Reserved, Some("big"))]
    );
    assert_eq!(
        output.units[0].deltas,
        vec![Delta::SetReservationState {
            id: id.clone(),
            state: ReservationState::Expired
        }]
    );
    let active: Vec<_> = world
        .snapshot
        .reservations()
        .values()
        .filter(|held| held.state() == ReservationState::Active)
        .collect();
    assert_eq!(active.len(), 1);
    let second = active[0].id().clone();
    assert_ne!(second, id);

    // The owner is withdrawn: its reservation goes with it.
    let output = world.step(
        &mut scheduler,
        vec![Signal::Withdraw {
            workload: wid("big"),
        }],
    );
    world.check_invariants();
    let withdrawn = unit_of(&output, "big");
    assert_eq!(withdrawn.kind, Withdrawn);
    assert!(withdrawn.deltas.contains(&Delta::SetReservationState {
        id: second.clone(),
        state: ReservationState::Cancelled
    }));
    // The expired one is removed now, the cancelled one next time.
    assert!(world.snapshot.reservation(&id).is_none());
    world.step(&mut scheduler, Vec::new());
    assert!(world.snapshot.reservations().is_empty());
    world.check_invariants();
}

// ---------------------------------------------------------------------
// Preemption
// ---------------------------------------------------------------------

/// A world where two low-priority workloads have run on all 32 GPUs
/// for an hour, and `urgent`, of class `high`, wants eight.
fn contended(set: PolicySet) -> (World, Scheduler, CycleOutput) {
    let mut world = world();
    let mut scheduler = scheduler_with(&world, set);
    world.submit(job("low1", "a", "low", 16, None));
    world.submit(job("low2", "a", "low", 16, None));
    world.step(&mut scheduler, Vec::new());
    world.run_until_running(&mut scheduler, "low1");
    world.run_until_running(&mut scheduler, "low2");
    world.now += HOUR;
    world.submit(job("urgent", "b", "high", 8, None));
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    (world, scheduler, output)
}

fn no_reservations() -> PolicyConfig {
    PolicyConfig {
        reservations_enabled: false,
        ..PolicyConfig::default()
    }
}

#[test]
fn a_preemption_is_planned_carried_out_and_makes_room() {
    let (mut world, mut scheduler, output) = contended(PolicySet::builtin(no_reservations()));
    assert_eq!(decisions(&output), [(PreemptionPlanned, Some("urgent"))]);
    assert_eq!(output.metrics.preemptions_planned, 1);
    let unit = &output.units[0];
    let preemption = &world.carry.preemptions_in_flight[&wid("urgent")];
    assert_eq!(preemption.plan.victims.len(), 1);
    let victim = preemption.plan.victims[0].clone();
    // The victim gets its checkpoint grace: a minute.
    let deadline = at(world.now + MINUTE);
    assert_eq!(preemption.deadline, deadline);
    assert!(unit.notices.contains(&Notice::PreemptRequested {
        victim: victim.workload.clone(),
        allocation: victim.allocation.clone(),
        requester: wid("urgent"),
        deadline,
    }));
    assert!(unit.notices.iter().any(|notice| matches!(
        notice,
        Notice::CheckpointRequested { workload, deadline: by, .. }
            if workload == &victim.workload && *by == deadline
    )));
    // The room is held for the requester from now on.
    let [Delta::AddReservation(reservation)] = unit.deltas.as_slice() else {
        panic!("{:?}", unit.deltas);
    };
    assert_eq!(reservation.workload(), &wid("urgent"));
    assert_eq!(reservation.claims()[0].domain(), preemption.plan.domain);
    assert_eq!(reservation.total_gpus(), 8);
    assert!(codes(&output, "urgent").contains(&ReasonCode::PreemptionPending));
    // Nothing has been stopped yet.
    assert_eq!(
        world.state_of(victim.workload.as_str()),
        Some(AllocationState::Running)
    );

    // While the victim checkpoints, the requester waits and no second
    // plan is made.
    world.now += 1_000;
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(decisions(&output), [(Pending, Some("urgent"))]);
    assert!(codes(&output, "urgent").contains(&ReasonCode::PreemptionPending));
    assert_eq!(world.carry.preemptions_in_flight.len(), 1);

    // It acknowledges: the preemption is carried out at once.
    world.now += 1_000;
    let output = world.step(
        &mut scheduler,
        vec![Signal::CheckpointAck {
            workload: victim.workload.clone(),
        }],
    );
    world.check_invariants();
    let executed = &output.units[0];
    assert_eq!(executed.kind, PreemptionExecuted);
    assert_eq!(executed.workload, Some(wid("urgent")));
    assert_eq!(
        executed.deltas,
        vec![Delta::SetAllocationState {
            id: victim.allocation.clone(),
            state: AllocationState::Releasing
        }]
    );
    assert_eq!(
        executed.notices,
        vec![Notice::ReleaseRequested {
            allocation: victim.allocation.clone()
        }]
    );
    assert_eq!(output.metrics.preemptions_executed, 1);
    assert!(world.carry.preemptions_in_flight.is_empty());
    // The requester's reservation keeps the room.
    assert_eq!(
        world
            .snapshot
            .reservation(reservation.id())
            .unwrap()
            .state(),
        ReservationState::Active
    );

    // Released: the victim waits again, the requester is placed.
    let output = tick(&mut world, &mut scheduler);
    let released = unit_of(&output, victim.workload.as_str());
    assert_eq!(released.kind, Released);
    assert!(matches!(released.queue_ops[0], QueueOp::Requeue { .. }));
    assert!(output
        .units
        .iter()
        .any(|unit| unit.kind == Placed && unit.workload == Some(wid("urgent"))));
    assert!(world.queues.pending().contains_key(&victim.workload));
    assert!(world.specs.contains_key(&victim.workload));
    // The other low-priority workload was never touched.
    let other = if victim.workload == wid("low1") {
        "low2"
    } else {
        "low1"
    };
    assert_eq!(world.state_of(other), Some(AllocationState::Running));
}

#[test]
fn a_victim_that_does_not_acknowledge_is_stopped_at_the_deadline() {
    let (mut world, mut scheduler, _) = contended(PolicySet::builtin(no_reservations()));
    let preemption = world.carry.preemptions_in_flight[&wid("urgent")].clone();
    let victim = preemption.plan.victims[0].workload.clone();
    world.now = preemption.deadline.as_millis() - 1;
    let output = world.step(&mut scheduler, Vec::new());
    assert!(output
        .units
        .iter()
        .all(|unit| unit.kind != PreemptionExecuted));
    world.now += 1;
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    assert_eq!(output.units[0].kind, PreemptionExecuted);
    assert_eq!(
        world.state_of(victim.as_str()),
        Some(AllocationState::Releasing)
    );
}

#[test]
fn the_gate_of_the_policy_can_refuse_a_plan() {
    // Sixteen GPUs for an hour is far more than the gate lets go.
    let set = PolicySet::new(
        no_reservations(),
        Box::new(KindWeights),
        Box::new(MaxLostWorkGate {
            max_lost_gpu_ms: 1_000,
        }),
        Box::new(FixedLimits::default()),
    );
    let (world, _, output) = contended(set);
    assert_eq!(decisions(&output), [(Pending, Some("urgent"))]);
    let record = record_of(&output, "urgent");
    assert!(record
        .top_reasons
        .iter()
        .any(|reason| reason.code == ReasonCode::PreemptionPending
            && reason.detail.contains("the limit is 1000")));
    assert!(output.units[0].notices.is_empty());
    assert!(world.carry.preemptions_in_flight.is_empty());
    assert!(world.snapshot.reservations().is_empty());
    assert_eq!(output.metrics.preemptions_planned, 0);
}

#[test]
fn without_preemption_or_the_right_to_it_nobody_is_stopped() {
    // Switched off.
    let config = PolicyConfig {
        preemption_enabled: false,
        ..no_reservations()
    };
    let (world, _, output) = contended(PolicySet::builtin(config));
    assert_eq!(decisions(&output), [(Pending, Some("urgent"))]);
    assert!(world.carry.preemptions_in_flight.is_empty());

    // A workload whose class may not preempt, in a queue that lent
    // nothing.
    let mut world = World::new(hgx(2, 2), vec![queue("a", 32, 32), queue("b", 4, 32)]);
    let mut scheduler = scheduler(&world, no_reservations());
    world.submit(job("low1", "a", "low", 32, None));
    world.step(&mut scheduler, Vec::new());
    world.run_until_running(&mut scheduler, "low1");
    world.submit(job("meek", "b", "normal", 4, None));
    let output = world.step(&mut scheduler, Vec::new());
    assert_eq!(decisions(&output), [(Pending, Some("meek"))]);
    assert!(world.carry.preemptions_in_flight.is_empty());
    world.check_invariants();
}

#[test]
fn large_workloads_reserve_rather_than_preempt() {
    // With reservations on, a workload at or above the policy's
    // minimum waits for a reservation and stops nobody.
    let (world, _, output) = contended(PolicySet::builtin(PolicyConfig::default()));
    assert_eq!(decisions(&output), [(Reserved, Some("urgent"))]);
    assert!(world.carry.preemptions_in_flight.is_empty());
    assert!(output.units[0]
        .notices
        .iter()
        .all(|notice| matches!(notice, Notice::ReservationCreated(_))));
    // One GPU below the minimum, the same workload preempts.
    let config = PolicyConfig {
        reservation_min_gpus: 9,
        ..PolicyConfig::default()
    };
    let (world, _, output) = contended(PolicySet::builtin(config));
    assert_eq!(decisions(&output), [(PreemptionPlanned, Some("urgent"))]);
    assert_eq!(world.carry.preemptions_in_flight.len(), 1);
}

#[test]
fn plans_are_made_at_the_first_attempts_and_then_in_turn() {
    // Which attempts are planning attempts.
    for id in ["u", "train-1", "w17"] {
        let id = wid(id);
        let due: Vec<u32> = (0..40).filter(|&n| planning_due(&id, n)).collect();
        assert_eq!(&due[..PLAN_EAGER_ATTEMPTS as usize], [0, 1, 2, 3]);
        let later = &due[PLAN_EAGER_ATTEMPTS as usize..];
        // One attempt in eight, always the same one.
        assert!(later.len() == 4 || later.len() == 5, "{later:?}");
        assert!(later
            .windows(2)
            .all(|pair| pair[1] - pair[0] == PLAN_RETRY_EVERY));
    }
    // Not the same one for every workload.
    let turns: BTreeSet<u32> = (0..64)
        .map(|n| {
            let id = wid(&format!("w{n}"));
            (8..16).find(|&attempt| planning_due(&id, attempt)).unwrap()
        })
        .collect();
    assert!(turns.len() >= 6, "{turns:?}");

    // A cluster full of workloads that may not be preempted: nothing
    // can be planned for `u`, and it is not tried in every cycle.
    let mut world = world();
    let mut scheduler = scheduler(&world, no_reservations());
    world.submit(job("wall", "a", "high", 32, None));
    world.step(&mut scheduler, Vec::new());
    world.run_until_running(&mut scheduler, "wall");
    world.submit(job("u", "b", "high", 4, None));
    let mut planned = Vec::new();
    for attempt in 0..24u32 {
        let output = tick(&mut world, &mut scheduler);
        assert_eq!(decisions(&output), [(Pending, Some("u"))]);
        assert_eq!(world.queues.pending()[&wid("u")].attempts, attempt + 1);
        let did = output.metrics.phase_work_units.contains_key("planning");
        assert_eq!(did, planning_due(&wid("u"), attempt), "attempt {attempt}");
        let said = record_of(&output, "u")
            .notes
            .iter()
            .any(|note| note.starts_with(&format!("nothing was planned at attempt {attempt}")));
        assert_eq!(said, !did, "attempt {attempt}");
        // Planned for or not, it is told why it waits.
        assert_eq!(codes(&output, "u")[0], ReasonCode::InsufficientCapacity);
        if did {
            planned.push(attempt);
        }
    }
    // The first four, and two or three of the twenty after.
    assert!(planned.len() == 6 || planned.len() == 7, "{planned:?}");
    // The moment there is room it is placed, plan or no plan.
    world.step(
        &mut scheduler,
        vec![Signal::JobFinished {
            workload: wid("wall"),
        }],
    );
    let output = tick(&mut world, &mut scheduler);
    assert!(output
        .units
        .iter()
        .any(|unit| unit.kind == Placed && unit.workload == Some(wid("u"))));
}

#[test]
fn a_preemption_whose_requester_is_gone_is_called_off() {
    let (mut world, mut scheduler, _) = contended(PolicySet::builtin(no_reservations()));
    let victim = world.carry.preemptions_in_flight[&wid("urgent")]
        .plan
        .victims[0]
        .workload
        .clone();
    let output = world.step(
        &mut scheduler,
        vec![Signal::Withdraw {
            workload: wid("urgent"),
        }],
    );
    world.check_invariants();
    assert_eq!(unit_of(&output, "urgent").kind, Withdrawn);
    assert!(world.carry.preemptions_in_flight.is_empty());
    // The victim goes on running, and its late acknowledgement is
    // nothing to act on.
    let output = world.step(
        &mut scheduler,
        vec![Signal::CheckpointAck {
            workload: victim.clone(),
        }],
    );
    assert!(output
        .units
        .iter()
        .all(|unit| unit.kind != PreemptionExecuted));
    assert_eq!(
        world.state_of(victim.as_str()),
        Some(AllocationState::Running)
    );
}

#[test]
fn a_carried_preemption_for_a_workload_that_no_longer_waits_is_dropped() {
    let (mut world, mut scheduler, _) = contended(PolicySet::builtin(no_reservations()));
    // The carried state says room is being made for a workload that
    // runs already.
    let mut preemption = world
        .carry
        .preemptions_in_flight
        .remove(&wid("urgent"))
        .unwrap();
    let victim = preemption.plan.victims[0].workload.clone();
    let other = if victim == wid("low1") {
        "low2"
    } else {
        "low1"
    };
    preemption.requester.workload = wid(other);
    world
        .carry
        .preemptions_in_flight
        .insert(wid(other), preemption);
    let output = world.step(&mut scheduler, Vec::new());
    world.check_invariants();
    let unit = unit_of(&output, other);
    assert_eq!(unit.kind, LifecycleAdvanced);
    assert!(unit.deltas.is_empty() && unit.queue_ops.is_empty());
    assert!(matches!(
        unit.notices.as_slice(),
        [Notice::Warning { code, .. }] if code == WARN_PREEMPTION_CALLED_OFF
    ));
    assert!(output
        .units
        .iter()
        .all(|unit| unit.kind != PreemptionExecuted));
    assert_eq!(
        world.state_of(victim.as_str()),
        Some(AllocationState::Running)
    );
    assert!(!world.carry.preemptions_in_flight.contains_key(&wid(other)));
}
