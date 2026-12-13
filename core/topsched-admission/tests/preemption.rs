//! The preemption planner: worked cases, and its safety and correctness
//! measured over random clusters.
//!
//! # The property
//!
//! A preemption plan stops running workloads, which costs them work, so
//! it has to be right in three ways. The last test of this file checks
//! all three on thousands of random clusters, with a validator that
//! shares nothing with the planner but the public API of the cluster:
//!
//! * **Safe.** Every victim may be stopped by the rules: never a
//!   workload of equal or higher class on priority, never one that is
//!   not preemptible, never one already told to stop; on reclaim only
//!   from a queue of the requester's cohort that still holds more than
//!   its guarantee, and only for a requester within its own.
//! * **Sufficient and minimal.** With the victims gone, the plan's
//!   domain really has room: the validator removes their allocations,
//!   builds the cluster afresh and counts. And no victim can be spared:
//!   with any one of them left running, it has not.
//! * **Complete.** When the planner says nothing can be done, stopping
//!   every eligible workload would not have made room in any domain;
//!   and when some domain has room as things are, nobody is stopped.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::cluster::{start_with, Cluster};
use common::{at, entry, h100_queue, ms, qid, registry, wid, Rng, B200, H100, HOUR, MINUTE};
use topsched_admission::preemption::{
    lost_work, PreemptionCause, PreemptionOutcome, PreemptionPlan, PreemptionPlanner,
};
use topsched_admission::{
    AdmissionConfig, CohortView, PendingEntry, PriorityRegistry, QueueRegistry, QueueState,
    QuotaLedger, RunningEntry, SEARCH_LEVELS,
};
use topsched_model::ids::{DomainId, WorkloadId};
use topsched_model::reasons::ReasonCode;
use topsched_model::tenancy::PriorityClass;
use topsched_model::topology::TopologyLevel;

/// `low` 100 and `normal` 200 can be preempted; `normal` and `high`
/// 1 000 may preempt. `polite` 500 can be preempted and may not preempt.
const CLASSES: [(&str, i32, bool, bool); 4] = [
    ("low", 100, true, false),
    ("normal", 200, true, true),
    ("polite", 500, true, false),
    ("high", 1_000, false, true),
];

fn classes() -> PriorityRegistry {
    PriorityRegistry::new(
        CLASSES
            .iter()
            .map(|&(name, value, preemptible, can_preempt)| PriorityClass {
                name: name.parse().unwrap(),
                value,
                preemptible,
                can_preempt,
            })
            .collect(),
    )
    .unwrap()
}

fn class(name: &str) -> (&'static str, i32, bool) {
    let &(name, value, preemptible, _) = CLASSES.iter().find(|c| c.0 == name).unwrap();
    (name, value, preemptible)
}

/// A cluster with workloads running on it and the books that go with
/// them.
struct World {
    cluster: Cluster,
    queues: QueueRegistry,
    state: QueueState,
    ledger: QuotaLedger,
    config: AdmissionConfig,
}

impl World {
    fn new(cluster: Cluster, queues: QueueRegistry) -> Self {
        Self {
            ledger: QuotaLedger::new(&queues),
            state: QueueState::new(),
            config: AdmissionConfig::default(),
            cluster,
            queues,
        }
    }

    /// An HGX pod of 2 units of 2 nodes of 8 H100s, and one queue `a`
    /// whose quota is the cluster.
    fn pod() -> Self {
        Self::new(
            Cluster::hgx(2, 2),
            registry(vec![h100_queue("a", 1, 32, 32, None)]),
        )
    }

    /// Runs workload `id` of `queue` and `class_name` on `gpus` from
    /// `started_ms`. GPUs beyond the queue's unused guarantee are
    /// borrowed.
    fn run(
        &mut self,
        id: &str,
        queue: &str,
        class_name: &str,
        gpus: &[u32],
        started_ms: u64,
    ) -> RunningEntry {
        self.run_with(id, queue, class_name, gpus, started_ms, |_| {})
    }

    fn run_with(
        &mut self,
        id: &str,
        queue: &str,
        class_name: &str,
        gpus: &[u32],
        started_ms: u64,
        tweak: impl FnOnce(&mut RunningEntry),
    ) -> RunningEntry {
        let (name, value, preemptible) = class(class_name);
        let mut waiting = entry(id, queue, (name, value), gpus.len() as u32, 0);
        waiting.preemptible = preemptible;
        let model = self.model_of(gpus[0]);
        let covered = self.ledger.guaranteed_headroom(&qid(queue), &model);
        let borrowed = (gpus.len() as u32).saturating_sub(covered);
        start_with(
            &mut self.cluster,
            &mut self.state,
            &mut self.ledger,
            &waiting,
            gpus,
            borrowed,
            started_ms,
            tweak,
        )
    }

    fn model_of(&self, gpu: u32) -> topsched_model::gpu::GpuModel {
        let gpu = topsched_model::ids::GpuId::new(gpu);
        self.cluster.topology.gpu(gpu).unwrap().spec.model().clone()
    }

    /// One workload per node of the pod, of the classes given.
    fn fill_nodes(&mut self, classes: &[&str]) {
        for (node, class_name) in (0u32..).zip(classes) {
            let gpus: Vec<u32> = (node * 8..node * 8 + 8).collect();
            self.run(&format!("n{node}-{class_name}"), "a", class_name, &gpus, 0);
        }
    }

    fn plan(&self, requester: &PendingEntry, group: u32, now_ms: u64) -> PreemptionOutcome {
        PreemptionPlanner::plan(
            requester,
            &H100,
            group,
            &self.cluster.snapshot(),
            &self.state,
            &self.ledger,
            &CohortView::new(&self.queues, &self.ledger),
            &classes(),
            &self.config,
            at(now_ms),
        )
    }
}

fn requester(queue: &str, class_name: &str, gpus: u32) -> PendingEntry {
    let (name, value, preemptible) = class(class_name);
    let mut waiting = entry("requester", queue, (name, value), gpus, 0);
    waiting.preemptible = preemptible;
    waiting
}

#[track_caller]
fn planned(outcome: &PreemptionOutcome) -> &PreemptionPlan {
    match outcome {
        PreemptionOutcome::Plan(plan) => plan,
        PreemptionOutcome::NotPossible(reason) => panic!("not possible: {reason:?}"),
    }
}

#[track_caller]
fn not_possible(outcome: &PreemptionOutcome) -> &str {
    match outcome {
        PreemptionOutcome::NotPossible(reason) => {
            assert_eq!(reason.code, ReasonCode::InsufficientCapacity);
            &reason.detail
        }
        PreemptionOutcome::Plan(plan) => panic!("planned: {plan:?}"),
    }
}

fn victims(plan: &PreemptionPlan) -> Vec<&str> {
    plan.victims.iter().map(|v| v.workload.as_str()).collect()
}

// ---------------------------------------------------------------------
// Priority
// ---------------------------------------------------------------------

#[test]
fn the_cheapest_victim_of_the_lowest_class_is_stopped() {
    // Nodes 0 and 1 run `low` workloads, node 2 a `normal` one, node 3
    // a `high` one. Node 0's checkpointed ten minutes ago.
    let mut world = World::pod();
    world.fill_nodes(&["low", "low", "normal", "high"]);
    world
        .state
        .record_checkpoint(&wid("n0-low"), at(50 * MINUTE))
        .unwrap();
    let leaves = world.cluster.leaves();
    let outcome = world.plan(&requester("a", "high", 8), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!(victims(plan), ["n0-low"]);
    assert_eq!((plan.domain, plan.level), (leaves[0], TopologyLevel::Leaf));
    assert!(!plan.is_noop());
    let victim = &plan.victims[0];
    assert_eq!(victim.allocation.as_str(), "alloc-n0-low");
    assert_eq!(
        (victim.queue.as_str(), victim.class_value, victim.gpus),
        ("a", 100, 8)
    );
    assert_eq!(victim.cause, PreemptionCause::Priority);
    // 8 GPUs × the 10 minutes since its checkpoint.
    assert_eq!(victim.lost_gpu_ms, 8 * 10 * MINUTE);
    assert_eq!(plan.lost_gpu_ms, 8 * 10 * MINUTE);
    assert_eq!(plan.ready_by, at(HOUR));

    // Two nodes: both `low` ones, the cheaper first. They are in one
    // unit, which is narrower than the site.
    let outcome = world.plan(&requester("a", "high", 16), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!(victims(plan), ["n0-low", "n1-low"]);
    assert_eq!(plan.domain, leaves[0]);
    assert_eq!(plan.lost_gpu_ms, 8 * 10 * MINUTE + 8 * HOUR);
    // Three: the `normal` one too, across the site.
    let outcome = world.plan(&requester("a", "high", 24), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!(victims(plan), ["n0-low", "n1-low", "n2-normal"]);
    assert_eq!(plan.domain, world.cluster.root());
    // Four would need the `high` one, which nobody may stop.
    let detail = not_possible(&world.plan(&requester("a", "high", 32), 8, HOUR)).to_owned();
    assert!(detail.contains("32 GPUs"), "{detail}");
    // Planning stops nobody.
    assert!(world
        .state
        .running()
        .values()
        .all(|run| !run.preemption_pending));
}

#[test]
fn a_workload_of_equal_or_higher_class_is_never_stopped_on_priority() {
    let mut world = World::pod();
    world.fill_nodes(&["normal", "normal", "polite", "high"]);
    // `normal` against `normal`, `polite` and `high`: nobody is lower.
    let detail = not_possible(&world.plan(&requester("a", "normal", 8), 8, HOUR)).to_owned();
    assert!(
        detail.contains("no running workload may be stopped"),
        "{detail}"
    );
    // `high` may stop `normal` and `polite`, never `high`.
    let outcome = world.plan(&requester("a", "high", 32), 8, HOUR);
    assert!(matches!(outcome, PreemptionOutcome::NotPossible(_)));
    let outcome = world.plan(&requester("a", "high", 24), 8, HOUR);
    assert_eq!(
        victims(planned(&outcome)),
        ["n0-normal", "n1-normal", "n2-polite"]
    );
    // `polite` is above `normal` and may not preempt at all.
    not_possible(&world.plan(&requester("a", "polite", 8), 8, HOUR));
    // `low` is below everything.
    not_possible(&world.plan(&requester("a", "low", 8), 8, HOUR));
}

#[test]
fn a_workload_that_is_not_preemptible_is_never_stopped_on_priority() {
    let mut world = World::pod();
    // A `low` workload that opted out of preemption, and one that did
    // not.
    world.run_with("stays", "a", "low", &(0..8).collect::<Vec<_>>(), 0, |run| {
        run.preemptible = false;
    });
    world.run("goes", "a", "low", &(8..16).collect::<Vec<_>>(), 0);
    world.run("fill", "a", "high", &(16..32).collect::<Vec<_>>(), 0);
    let outcome = world.plan(&requester("a", "high", 8), 8, HOUR);
    assert_eq!(victims(planned(&outcome)), ["goes"]);
    not_possible(&world.plan(&requester("a", "high", 16), 8, HOUR));
}

#[test]
fn victims_are_ordered_by_class_lost_work_size_and_id() {
    // Unit 0, 16 GPUs, in eight workloads of 2. The requester wants
    // them one pair at a time, so each plan adds the next in order.
    let mut world = World::pod();
    world.run("fill", "a", "high", &(16..32).collect::<Vec<_>>(), 0);
    // (id, class, started at minute, checkpoint at minute)
    let jobs: [(&str, &str, u64, Option<u64>); 8] = [
        ("e-normal-old", "normal", 0, None),
        ("b-low-fresh", "low", 50, None),
        ("d-low-old", "low", 0, None),
        ("a-low-saved", "low", 0, Some(55)),
        ("c-low-fresh", "low", 50, None),
        ("f-normal-new", "normal", 59, None),
        ("g-polite", "polite", 59, None),
        ("h-polite", "polite", 59, None),
    ];
    for (index, (id, class_name, started, saved)) in (0u32..).zip(jobs) {
        world.run(
            id,
            "a",
            class_name,
            &[index * 2, index * 2 + 1],
            started * MINUTE,
        );
        if let Some(minute) = saved {
            world
                .state
                .record_checkpoint(&wid(id), at(minute * MINUTE))
                .unwrap();
        }
    }
    let order = [
        // `low` first: 5 min lost, then two with 10 min by ID, then 60.
        "a-low-saved",
        "b-low-fresh",
        "c-low-fresh",
        "d-low-old",
        // `normal`: 1 min lost before 60.
        "f-normal-new",
        "e-normal-old",
        "g-polite",
        "h-polite",
    ];
    for count in 1..=8usize {
        let outcome = world.plan(&requester("a", "high", 2 * count as u32), 1, HOUR);
        assert_eq!(victims(planned(&outcome)), order[..count], "{count} pairs");
    }
    // Fewer GPUs come before more, when class and lost work are equal.
    let mut world = World::pod();
    world.run("fill", "a", "high", &(4..32).collect::<Vec<_>>(), 0);
    world.run("a-three", "a", "low", &[0, 1, 2], HOUR);
    world.run("b-one", "a", "low", &[3], HOUR);
    let outcome = world.plan(&requester("a", "high", 1), 1, HOUR);
    assert_eq!(victims(planned(&outcome)), ["b-one"]);
}

#[test]
fn victims_that_turn_out_not_to_be_needed_are_spared() {
    // Unit 0: two `low` pairs that lost little, and a `low` workload of
    // 12 that lost more. The requester wants 12.
    let mut world = World::pod();
    world.run("fill", "a", "high", &(16..32).collect::<Vec<_>>(), 0);
    world.run("pair-1", "a", "low", &[0, 1], 50 * MINUTE);
    world.run("pair-2", "a", "low", &[2, 3], 50 * MINUTE);
    world.run("dozen", "a", "low", &(4..16).collect::<Vec<_>>(), 0);
    // In order, the pairs are added first and free 4; the dozen makes
    // it 16. Walking back, the dozen is needed, the pairs are not.
    let outcome = world.plan(&requester("a", "high", 12), 1, HOUR);
    let plan = planned(&outcome);
    assert_eq!(victims(plan), ["dozen"]);
    assert_eq!(plan.lost_gpu_ms, 12 * HOUR);
    // For 14, one pair is needed beside the dozen: the first is kept,
    // since the walk back drops the later one first.
    let outcome = world.plan(&requester("a", "high", 14), 1, HOUR);
    assert_eq!(victims(planned(&outcome)), ["pair-1", "dozen"]);
    // For 4, the pairs are enough and the dozen is never reached.
    let outcome = world.plan(&requester("a", "high", 4), 1, HOUR);
    assert_eq!(victims(planned(&outcome)), ["pair-1", "pair-2"]);
}

#[test]
fn only_what_a_victim_holds_inside_the_domain_counts_there() {
    // `spread` holds 4 GPUs on node 0 and 4 on node 2: half in each
    // unit. Everything else is `high`.
    let mut world = World::pod();
    world.run("spread", "a", "low", &[0, 1, 2, 3, 16, 17, 18, 19], 0);
    let rest: Vec<u32> = (4..16).chain(20..32).collect();
    world.run("fill", "a", "high", &rest, 0);
    // Four GPUs: either unit has them once `spread` is gone.
    let outcome = world.plan(&requester("a", "high", 4), 1, HOUR);
    let plan = planned(&outcome);
    assert_eq!(
        (victims(plan), plan.domain),
        (vec!["spread"], world.cluster.leaves()[0])
    );
    assert_eq!(plan.victims[0].gpus, 8);
    // Eight: no unit has them, the site has.
    let outcome = world.plan(&requester("a", "high", 8), 1, HOUR);
    assert_eq!(planned(&outcome).domain, world.cluster.root());
    // Eight in one group need one node: stopping `spread` frees no
    // whole node.
    not_possible(&world.plan(&requester("a", "high", 8), 8, HOUR));
    // In groups of 4 it does.
    assert!(matches!(
        world.plan(&requester("a", "high", 8), 4, HOUR),
        PreemptionOutcome::Plan(_)
    ));
}

#[test]
fn the_plan_with_the_lowest_victims_wins_then_the_least_lost_work() {
    // Unit 0 holds a `normal` workload that just started; unit 1 a
    // `low` one that has run for an hour. Stopping the `low` one loses
    // far more work and is still preferred: class comes first.
    let mut world = World::pod();
    world.run(
        "young-normal",
        "a",
        "normal",
        &(0..16).collect::<Vec<_>>(),
        59 * MINUTE,
    );
    world.run("old-low", "a", "low", &(16..32).collect::<Vec<_>>(), 0);
    let leaves = world.cluster.leaves();
    let outcome = world.plan(&requester("a", "high", 16), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!((victims(plan), plan.domain), (vec!["old-low"], leaves[1]));

    // Two `low` workloads: the one that loses less.
    let mut world = World::pod();
    world.run("old-low", "a", "low", &(0..16).collect::<Vec<_>>(), 0);
    world.run(
        "young-low",
        "a",
        "low",
        &(16..32).collect::<Vec<_>>(),
        59 * MINUTE,
    );
    let outcome = world.plan(&requester("a", "high", 16), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!((victims(plan), plan.domain), (vec!["young-low"], leaves[1]));

    // Equal in class and lost work: fewer victims. Unit 0 holds two
    // workloads of 8, unit 1 one of 16, each having lost the same
    // GPU-time in all.
    let mut world = World::pod();
    world.run("half-1", "a", "low", &(0..8).collect::<Vec<_>>(), 0);
    world.run("half-2", "a", "low", &(8..16).collect::<Vec<_>>(), 0);
    world.run("whole", "a", "low", &(16..32).collect::<Vec<_>>(), 0);
    let outcome = world.plan(&requester("a", "high", 16), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!((victims(plan), plan.domain), (vec!["whole"], leaves[1]));
}

// ---------------------------------------------------------------------
// Reclaim
// ---------------------------------------------------------------------

/// `lender` is guaranteed 16 GPUs and `borrower` 8, in one cohort, each
/// allowed all 32. `outsider` is guaranteed 8 and in no cohort.
fn cohort_world() -> World {
    World::new(
        Cluster::hgx(2, 2),
        registry(vec![
            h100_queue("lender", 1, 16, 32, Some("pool")),
            h100_queue("borrower", 1, 8, 32, Some("pool")),
            h100_queue("outsider", 1, 8, 8, None),
        ]),
    )
}

#[test]
fn a_lender_takes_back_what_it_lent_whatever_the_classes() {
    // `borrower` runs three `high` workloads of 8: its guarantee and 16
    // borrowed. `outsider` runs one.
    let mut world = cohort_world();
    for index in 0..3u32 {
        let gpus: Vec<u32> = (index * 8..index * 8 + 8).collect();
        let run = world.run(
            &format!("b{index}"),
            "borrower",
            "high",
            &gpus,
            u64::from(index) * MINUTE,
        );
        // The first is within the guarantee; the others borrow.
        assert_eq!(run.can_be_reclaimed_from, index > 0, "b{index}");
    }
    world.run("o0", "outsider", "low", &(24..32).collect::<Vec<_>>(), 0);
    // A `low` workload of the lender wants 8 of its 16 back. `low` may
    // not preempt, so the `low` outsider is safe; the borrowed `high`
    // workloads are not. Of the two, the one that lost less.
    let outcome = world.plan(&requester("lender", "low", 8), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!(victims(plan), ["b2"]);
    assert_eq!(plan.victims[0].cause, PreemptionCause::Reclaim);
    assert_eq!(plan.victims[0].class_value, 1_000);
    // All 16: both borrowed ones, and no more: the borrower keeps its
    // guarantee.
    let outcome = world.plan(&requester("lender", "low", 16), 8, HOUR);
    assert_eq!(victims(planned(&outcome)), ["b2", "b1"]);
    // 24 are more than the lender is guaranteed: no reclaim at all.
    not_possible(&world.plan(&requester("lender", "low", 24), 8, HOUR));
    // The outsider lends nothing and gets nothing back.
    not_possible(&world.plan(&requester("outsider", "low", 8), 8, HOUR));
    // The borrower cannot reclaim from itself.
    not_possible(&world.plan(&requester("borrower", "low", 8), 8, HOUR));
}

#[test]
fn reclaim_stops_once_the_borrower_is_back_within_its_guarantee() {
    // `borrower`, guaranteed 8, runs 2 + 6 + 8 = 16: it borrows 8.
    let mut world = cohort_world();
    world.run("small", "borrower", "high", &[0, 1], 0);
    world.run(
        "medium",
        "borrower",
        "high",
        &(2..8).collect::<Vec<_>>(),
        30 * MINUTE,
    );
    world.run(
        "large",
        "borrower",
        "high",
        &(8..16).collect::<Vec<_>>(),
        59 * MINUTE,
    );
    world.run("mine", "lender", "high", &(16..32).collect::<Vec<_>>(), 0);
    assert_eq!(world.ledger.in_use(&qid("lender"), &H100), 16);
    // The lender uses all of its guarantee: it has nothing to take
    // back.
    not_possible(&world.plan(&requester("lender", "low", 2), 1, HOUR));

    // With the lender's own workload gone, it may reclaim. Only `large`
    // borrowed when it started; the others ran within the guarantee
    // and may not be reclaimed from.
    let mut world = cohort_world();
    world.run("small", "borrower", "high", &[0, 1], 0);
    world.run(
        "medium",
        "borrower",
        "high",
        &(2..8).collect::<Vec<_>>(),
        30 * MINUTE,
    );
    world.run(
        "large",
        "borrower",
        "high",
        &(8..16).collect::<Vec<_>>(),
        59 * MINUTE,
    );
    world.run(
        "other",
        "outsider",
        "high",
        &(16..24).collect::<Vec<_>>(),
        0,
    );
    world.cluster.hold("unknown", &(24..32).collect::<Vec<_>>());
    let outcome = world.plan(&requester("lender", "low", 8), 1, HOUR);
    assert_eq!(victims(planned(&outcome)), ["large"]);
    not_possible(&world.plan(&requester("lender", "low", 9), 1, HOUR));
}

#[test]
fn a_borrower_loses_at_most_one_workload_beyond_what_it_borrowed() {
    // `borrower`, guaranteed 8, runs 2 + 8 + 6 = 16, all of it open to
    // reclaim. In order of lost work: `small`, `large`, `medium`.
    let mut world = cohort_world();
    let lent = |run: &mut RunningEntry| run.can_be_reclaimed_from = true;
    world.run_with("small", "borrower", "high", &[0, 1], 59 * MINUTE, lent);
    world.run_with(
        "large",
        "borrower",
        "high",
        &(2..10).collect::<Vec<_>>(),
        58 * MINUTE,
        lent,
    );
    world.run_with(
        "medium",
        "borrower",
        "high",
        &(10..16).collect::<Vec<_>>(),
        0,
        lent,
    );
    world.cluster.hold("unknown", &(16..32).collect::<Vec<_>>());
    let wants = |gpus: u32| world.plan(&requester("lender", "low", gpus), 1, HOUR);
    // 2: `small`. The borrower is left with 14.
    assert_eq!(victims(planned(&wants(2))), ["small"]);
    // 8: `small` and `large` are taken in turn, and `small` is then
    // not needed.
    assert_eq!(victims(planned(&wants(8))), ["large"]);
    // 10: both. When `large` was taken the borrower still held 14,
    // more than its 8; it is left with 6, one workload's worth below.
    assert_eq!(victims(planned(&wants(10))), ["small", "large"]);
    // 11 would take `medium` from a queue that no longer borrows.
    not_possible(&wants(11));
}

#[test]
fn a_victim_eligible_on_both_counts_is_stopped_on_priority() {
    let mut world = cohort_world();
    world.run("within", "borrower", "low", &(0..8).collect::<Vec<_>>(), 0);
    world.run("beyond", "borrower", "low", &(8..16).collect::<Vec<_>>(), 0);
    world.cluster.hold("unknown", &(16..32).collect::<Vec<_>>());
    // A `high` workload of the lender, within its guarantee: `beyond`
    // could be reclaimed, and both can be preempted.
    let outcome = world.plan(&requester("lender", "high", 16), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!(victims(plan), ["beyond", "within"]);
    assert!(plan
        .victims
        .iter()
        .all(|v| v.cause == PreemptionCause::Priority));
    // A `low` one can only reclaim.
    let outcome = world.plan(&requester("lender", "low", 8), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!(victims(plan), ["beyond"]);
    assert_eq!(plan.victims[0].cause, PreemptionCause::Reclaim);
}

// ---------------------------------------------------------------------
// What counts as room
// ---------------------------------------------------------------------

#[test]
fn a_domain_with_room_needs_no_victims() {
    let mut world = World::pod();
    world.fill_nodes(&["low", "low", "low"]);
    // Node 3 is free: unit 1 has room for 8 as it is.
    let outcome = world.plan(&requester("a", "high", 8), 8, HOUR);
    let plan = planned(&outcome);
    assert!(plan.is_noop() && plan.victims.is_empty());
    assert_eq!(plan.domain, world.cluster.leaves()[1]);
    assert_eq!((plan.lost_gpu_ms, plan.ready_by), (0, at(HOUR)));
    // Even a requester that may stop nobody is told so.
    assert!(planned(&world.plan(&requester("a", "low", 8), 8, HOUR)).is_noop());
    // For 16, unit 1 needs one victim.
    let outcome = world.plan(&requester("a", "high", 16), 8, HOUR);
    assert_eq!(victims(planned(&outcome)), ["n2-low"]);
}

#[test]
fn workloads_already_told_to_stop_count_as_gone() {
    let mut world = World::pod();
    world.fill_nodes(&["low", "low", "low", "low"]);
    let wanted = requester("a", "high", 16);
    let first = world.plan(&wanted, 8, HOUR);
    let plan = planned(&first).clone();
    assert_eq!(victims(&plan), ["n0-low", "n1-low"]);
    // The plan is carried out: its victims are told to stop.
    for victim in &plan.victims {
        world
            .state
            .set_preemption_pending(&victim.workload, true)
            .unwrap();
    }
    // Planning again, before they have gone, stops nobody else.
    let again = world.plan(&wanted, 8, HOUR + MINUTE);
    let plan = planned(&again);
    assert!(plan.is_noop());
    assert_eq!(plan.domain, world.cluster.leaves()[0]);
    // A larger request counts them as gone and adds to them; they are
    // never victims twice.
    let more = world.plan(&requester("a", "high", 24), 8, HOUR + MINUTE);
    assert_eq!(victims(planned(&more)), ["n2-low"]);
}

#[test]
fn capacity_held_for_another_workload_is_not_room() {
    let mut world = World::pod();
    world.fill_nodes(&["low", "low", "low"]);
    let leaves = world.cluster.leaves();
    // Node 3 is free, and held for another workload.
    world
        .cluster
        .reserve("r-other", "other", leaves[1], 8, (0, 2 * HOUR, 3 * HOUR));
    let wanted = requester("a", "high", 8);
    let outcome = world.plan(&wanted, 8, HOUR);
    let plan = planned(&outcome);
    // Unit 0 has room with one victim; unit 1 would need its node 2
    // beside the claim, which costs the same and comes second.
    assert_eq!((victims(plan), plan.domain), (vec!["n0-low"], leaves[0]));
    // Once the reservation's time is up, the free node is room again.
    assert!(planned(&world.plan(&wanted, 8, 3 * HOUR)).is_noop());
    // The requester's own reservation is no obstacle.
    let mut world = World::pod();
    world.fill_nodes(&["low", "low", "low"]);
    world
        .cluster
        .reserve("r-mine", "requester", leaves[1], 8, (0, 2 * HOUR, 3 * HOUR));
    assert!(planned(&world.plan(&wanted, 8, HOUR)).is_noop());
    // A claim on the site counts against every unit: with 16 of 32
    // held for another, 24 can never be had.
    let mut world = World::pod();
    world.fill_nodes(&["low", "low", "low", "low"]);
    let root = world.cluster.root();
    world
        .cluster
        .reserve("r-other", "other", root, 16, (0, 2 * HOUR, 3 * HOUR));
    let outcome = world.plan(&requester("a", "high", 16), 8, HOUR);
    assert_eq!(planned(&outcome).victims.len(), 4);
    not_possible(&world.plan(&requester("a", "high", 24), 8, HOUR));
}

#[test]
fn a_reservation_made_after_the_requesters_own_is_no_obstacle() {
    // Node 3 is free. The requester reserved it first; then another
    // workload reserved 8 GPUs of the same unit, beside that claim.
    let mut world = World::pod();
    world.fill_nodes(&["low", "low", "low"]);
    let leaves = world.cluster.leaves();
    world
        .cluster
        .reserve("r-mine", "requester", leaves[1], 8, (0, 2 * HOUR, 3 * HOUR));
    world.cluster.reserve(
        "r-later",
        "later",
        leaves[1],
        8,
        (MINUTE, 2 * HOUR, 3 * HOUR),
    );
    let wanted = requester("a", "high", 8);
    assert!(planned(&world.plan(&wanted, 8, HOUR)).is_noop());
    // Made before the requester's own, it would be one: the free node
    // is the other's, and a victim is needed.
    world.cluster.reservations.clear();
    world
        .cluster
        .reserve("r-earlier", "earlier", leaves[1], 8, (0, HOUR, 3 * HOUR));
    world.cluster.reserve(
        "r-mine",
        "requester",
        leaves[1],
        8,
        (MINUTE, 2 * HOUR, 3 * HOUR),
    );
    let outcome = world.plan(&wanted, 8, HOUR);
    assert_eq!(planned(&outcome).victims.len(), 1);
}

#[test]
fn only_gpus_of_the_model_that_can_be_used_count() {
    let mut world = World::new(
        Cluster::hgx_with_b200(1, 2),
        registry(vec![h100_queue("a", 1, 32, 32, None)]),
    );
    world.run("h-low", "a", "low", &(0..16).collect::<Vec<_>>(), 0);
    world.run("b-low", "a", "low", &[16, 17, 18, 19], 0);
    // An H100 request never stops the B200 workload.
    let outcome = world.plan(&requester("a", "high", 8), 8, HOUR);
    assert_eq!(victims(planned(&outcome)), ["h-low"]);
    let b200 = PreemptionPlanner::plan(
        &requester("a", "high", 4),
        &B200,
        1,
        &world.cluster.snapshot(),
        &world.state,
        &world.ledger,
        &CohortView::new(&world.queues, &world.ledger),
        &classes(),
        &world.config,
        at(HOUR),
    );
    assert_eq!(victims(planned(&b200)), ["b-low"]);

    // A GPU out of service does not come back with its workload.
    let mut world = World::pod();
    world.fill_nodes(&["low", "high", "high", "high"]);
    world.cluster.quarantine(5);
    assert_eq!(
        victims(planned(&world.plan(&requester("a", "high", 7), 1, HOUR))),
        ["n0-low"]
    );
    not_possible(&world.plan(&requester("a", "high", 8), 1, HOUR));
    // A workload whose allocation the snapshot does not have cannot be
    // a victim: nobody knows where it is.
    let mut world = World::pod();
    world.fill_nodes(&["low", "high", "high", "high"]);
    world.cluster.release(&wid("n0-low"));
    world.cluster.hold("stranger", &(0..8).collect::<Vec<_>>());
    not_possible(&world.plan(&requester("a", "high", 8), 8, HOUR));
}

// ---------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------

#[test]
fn a_plan_stops_no_more_workloads_than_allowed() {
    // 16 `low` workloads of 2.
    let mut world = World::pod();
    for index in 0..16u32 {
        world.run(
            &format!("w{index:02}"),
            "a",
            "low",
            &[index * 2, index * 2 + 1],
            0,
        );
    }
    world.config.max_preemption_victims = 4;
    assert_eq!(
        planned(&world.plan(&requester("a", "high", 8), 1, HOUR))
            .victims
            .len(),
        4
    );
    not_possible(&world.plan(&requester("a", "high", 10), 1, HOUR));
    world.config.max_preemption_victims = 5;
    assert_eq!(
        planned(&world.plan(&requester("a", "high", 10), 1, HOUR))
            .victims
            .len(),
        5
    );
    // None at all switches preemption off; room that is there is still
    // reported.
    world.config.max_preemption_victims = 0;
    not_possible(&world.plan(&requester("a", "high", 2), 1, HOUR));
    world.cluster.release(&wid("w00"));
    world.state.finish(&wid("w00"), at(HOUR)).unwrap();
    assert!(planned(&world.plan(&requester("a", "high", 2), 1, HOUR)).is_noop());
}

#[test]
fn a_workload_is_not_stopped_the_moment_it_starts() {
    let mut world = World::pod();
    world.run("settled", "a", "low", &(0..8).collect::<Vec<_>>(), 0);
    world.run(
        "fresh",
        "a",
        "low",
        &(8..16).collect::<Vec<_>>(),
        55 * MINUTE,
    );
    world.run("fill", "a", "high", &(16..32).collect::<Vec<_>>(), 0);
    world.config.min_runtime_before_preemption = ms(10 * MINUTE);
    // `fresh` has lost less and would go first; it has run 5 minutes.
    let outcome = world.plan(&requester("a", "high", 8), 8, HOUR);
    assert_eq!(victims(planned(&outcome)), ["settled"]);
    not_possible(&world.plan(&requester("a", "high", 16), 8, HOUR));
    // Five minutes later it has run its ten.
    let outcome = world.plan(&requester("a", "high", 8), 8, HOUR + 5 * MINUTE);
    assert_eq!(victims(planned(&outcome)), ["fresh"]);
}

#[test]
fn lost_work_and_the_time_room_is_ready() {
    let mut world = World::pod();
    let run = world.run_with("w", "a", "low", &[0, 1, 2, 3], 10 * MINUTE, |run| {
        run.checkpoint_grace = ms(2 * MINUTE);
    });
    // Since it started; since its checkpoint; never negative.
    assert_eq!(lost_work(&run, at(HOUR)), 4 * 50 * MINUTE);
    assert_eq!(lost_work(&run, at(10 * MINUTE)), 0);
    assert_eq!(lost_work(&run, at(0)), 0);
    let mut saved = run.clone();
    saved.last_checkpoint_at = Some(at(58 * MINUTE));
    assert_eq!(lost_work(&saved, at(HOUR)), 4 * 2 * MINUTE);
    // A checkpoint from before this run started is not this run's.
    saved.last_checkpoint_at = Some(at(MINUTE));
    assert_eq!(lost_work(&saved, at(HOUR)), 4 * 50 * MINUTE);
    // A checkpoint in the future loses nothing; huge times saturate.
    saved.last_checkpoint_at = Some(at(2 * HOUR));
    assert_eq!(lost_work(&saved, at(HOUR)), 0);
    assert_eq!(lost_work(&run, at(u64::MAX)), u64::MAX);

    // The room is ready when the slowest victim has had its grace.
    world.run_with("x", "a", "low", &[4, 5, 6, 7], 0, |run| {
        run.checkpoint_grace = ms(7 * MINUTE);
    });
    world.run("fill", "a", "high", &(8..32).collect::<Vec<_>>(), 0);
    let outcome = world.plan(&requester("a", "high", 8), 8, HOUR);
    let plan = planned(&outcome);
    assert_eq!(victims(plan), ["w", "x"]);
    assert_eq!(plan.ready_by, at(HOUR + 7 * MINUTE));
    assert_eq!(plan.victims[0].checkpoint_grace, ms(2 * MINUTE));
    assert_eq!(
        serde_json::to_value(&plan.victims[0]).unwrap()["cause"],
        "priority"
    );
}

// ---------------------------------------------------------------------
// Safety and correctness, measured
// ---------------------------------------------------------------------

/// What the validator found wrong with an outcome, in words.
type Violations = Vec<String>;

/// The search-level domains that contain `domain`, itself included.
fn around(cluster: &Cluster, domain: DomainId) -> Vec<DomainId> {
    SEARCH_LEVELS
        .into_iter()
        .filter_map(|level| cluster.topology.ancestor(domain, level))
        .collect()
}

/// A cluster and its snapshot, built afresh: what the validator counts
/// on, with nothing of the planner's in it.
struct Counted {
    cluster: Cluster,
    snapshot: topsched_index::ClusterSnapshot,
}

/// Whether `domain` has room for `need` GPUs in groups of `group`, for
/// the requester: it and every domain around it hold that many in whole
/// groups beyond what is reserved for other workloads.
fn has_room(counted: &Counted, domain: DomainId, group: u32, need: u32, now_ms: u64) -> bool {
    let Counted { cluster, snapshot } = counted;
    around(cluster, domain).into_iter().all(|holder| {
        let level = cluster.topology.domain(holder).unwrap().level();
        let claimed: u32 = cluster
            .reservations
            .iter()
            .filter(|held| held.is_active_at(at(now_ms)) && held.workload() != &wid("requester"))
            .flat_map(|held| held.claims())
            .filter(|claim| cluster.topology.ancestor(claim.domain(), level) == Some(holder))
            .map(|claim| claim.gpus())
            .sum();
        snapshot.placeable(holder, &H100, group) >= claimed + need
    })
}

/// The cluster with the workloads `gone` no longer holding anything.
fn without<'a>(cluster: &Cluster, gone: impl IntoIterator<Item = &'a WorkloadId>) -> Counted {
    let mut after = cluster.clone();
    for workload in gone {
        after.release(workload);
    }
    Counted {
        snapshot: after.snapshot(),
        cluster: after,
    }
}

/// What became of the random scenarios.
#[derive(Debug, Default)]
struct Tally {
    scenarios: u32,
    plans: u32,
    noops: u32,
    not_possible: u32,
    victims: u32,
    on_priority: u32,
    on_reclaim: u32,
    /// Plans whose victims were checked one by one for being needed.
    minimal_checked: u32,
    /// Outcomes checked against the oracle that needs no search.
    complete_checked: u32,
    /// Plans with victims across more than one NVLink group.
    grouped: u32,
    violations: Violations,
}

/// One random cluster, one requester and the planner's outcome, checked.
fn scenario(seed: u64, tally: &mut Tally) {
    let mut rng = Rng(seed);
    tally.scenarios += 1;
    // A fat tree of 64 H100s: 4 pods of 2 edges of 2 nodes of 4.
    // `q0` lends: it is guaranteed half the cluster and runs little.
    let queues = registry(vec![
        h100_queue("q0", 1, 32, 64, Some("pool")),
        h100_queue("q1", 1, 8, 64, Some("pool")),
        h100_queue("q2", 1, 4, 64, Some("pool")),
        h100_queue("q3", 1, 16, 64, None),
    ]);
    let mut world = World::new(Cluster::fat_tree(4), queues);
    world.config.max_preemption_victims = 64;
    if rng.chance(20) {
        world.config.min_runtime_before_preemption = ms(20 * MINUTE);
    }
    let now = 2 * HOUR;
    let class_names = ["low", "low", "normal", "normal", "polite", "high"];
    let running_in = ["q0", "q1", "q1", "q1", "q2", "q2", "q2", "q3"];
    let waiting_in = ["q0", "q0", "q0", "q1", "q2", "q3"];

    // Fill most of the cluster with workloads of 1 to 8 GPUs, each on
    // the lowest free GPUs or scattered.
    let fill = 75 + rng.below(26);
    let mut free: Vec<u32> = (0..64).collect();
    let mut index = 0;
    while free.len() as u32 > 64 * (100 - fill) / 100 {
        let size = (1 + rng.below(8)).min(free.len() as u32) as usize;
        let gpus: Vec<u32> = if rng.chance(70) {
            free.drain(..size).collect()
        } else {
            (0..size)
                .map(|_| free.remove(rng.below(free.len() as u32) as usize))
                .collect()
        };
        let started = u64::from(rng.below(120)) * MINUTE;
        let saved = rng
            .chance(40)
            .then(|| started + u64::from(rng.below(60)) * MINUTE);
        let opted_out = rng.chance(10);
        let pending = rng.chance(8);
        let id = format!("w{index:02}");
        index += 1;
        world.run_with(
            &id,
            rng.pick(&running_in),
            rng.pick(&class_names),
            &gpus,
            started,
            |run| {
                run.last_checkpoint_at = saved.map(at);
                run.checkpoint_grace = ms(u64::from(rng.below(10)) * MINUTE);
                run.preemption_pending = pending;
                if opted_out {
                    run.preemptible = false;
                }
            },
        );
    }
    // Now and then: capacity held for others, and a GPU out of service.
    if rng.chance(30) {
        let level = rng.pick(&[
            TopologyLevel::Leaf,
            TopologyLevel::SpineGroup,
            TopologyLevel::Site,
        ]);
        let domains = world.cluster.domains(level);
        let domain = domains[rng.below(domains.len() as u32) as usize];
        let size = world.cluster.gpus_in(domain).len() as u32;
        let owner = if rng.chance(20) { "requester" } else { "other" };
        let lapses = if rng.chance(15) { now } else { 3 * now };
        world.cluster.reserve(
            "r-0",
            owner,
            domain,
            1 + rng.below(size / 2),
            (0, now / 2, lapses),
        );
    }
    if rng.chance(20) {
        world.cluster.quarantine(rng.below(64));
    }

    let group = rng.pick(&[1, 1, 2, 4]);
    let gpus = group * (1 + rng.below(24 / group));
    let wanted = requester(rng.pick(&waiting_in), rng.pick(&class_names), gpus);
    let outcome = world.plan(&wanted, group, now);

    let fail = |tally: &mut Tally, what: String| {
        tally.violations.push(format!("seed {seed:#x}: {what}"));
    };
    // The same question has the same answer.
    if world.plan(&wanted, group, now) != outcome {
        fail(tally, "planning twice gave two outcomes".into());
    }

    // What the rules allow, worked out from the rules.
    let running = world.state.running();
    let cohorts = CohortView::new(&world.queues, &world.ledger);
    let (_, wanted_value, _) = class(wanted.class.as_str());
    let may_preempt = CLASSES.iter().any(|c| c.0 == wanted.class.as_str() && c.3);
    let within_guarantee = world.ledger.guaranteed_headroom(&wanted.queue, &H100) >= gpus;
    let settled = |run: &RunningEntry| {
        now - run.started_at.as_millis() >= world.config.min_runtime_before_preemption.as_millis()
    };
    let on_priority = |run: &RunningEntry| {
        !run.preemption_pending
            && settled(run)
            && may_preempt
            && run.preemptible
            && run.class_value < wanted_value
    };
    let same_cohort = |run: &RunningEntry| {
        run.queue != wanted.queue
            && world.queues.cohort_of(&run.queue).is_some()
            && world.queues.cohort_of(&run.queue) == world.queues.cohort_of(&wanted.queue)
    };
    let pending: Vec<&WorkloadId> = running
        .values()
        .filter(|run| run.preemption_pending)
        .map(|run| &run.workload)
        .collect();
    let searched: Vec<DomainId> = SEARCH_LEVELS
        .into_iter()
        .flat_map(|level| world.cluster.domains(level))
        .collect();
    // The cluster as it will be when those told to stop have gone.
    let settled_cluster = without(&world.cluster, pending.iter().copied());
    let room_as_it_is = searched
        .iter()
        .any(|&domain| has_room(&settled_cluster, domain, group, gpus, now));

    let plan = match &outcome {
        PreemptionOutcome::NotPossible(reason) => {
            tally.not_possible += 1;
            if reason.code != ReasonCode::InsufficientCapacity || reason.detail.is_empty() {
                fail(tally, format!("an odd reason: {reason:?}"));
            }
            // Complete: stopping everyone who may be stopped on
            // priority makes room nowhere. Reclaim can only add to
            // that, so this is the least the planner must have tried.
            let all: Vec<&WorkloadId> = running
                .values()
                .filter(|run| run.preemption_pending || on_priority(run))
                .map(|run| &run.workload)
                .collect();
            let emptied = without(&world.cluster, all);
            tally.complete_checked += 1;
            if let Some(domain) = searched
                .iter()
                .find(|&&domain| has_room(&emptied, domain, group, gpus, now))
            {
                fail(
                    tally,
                    format!(
                        "not possible, though stopping all lower workloads makes room in {domain}"
                    ),
                );
            }
            return;
        }
        PreemptionOutcome::Plan(plan) => plan,
    };
    tally.plans += 1;
    tally.noops += u32::from(plan.is_noop());
    tally.victims += plan.victims.len() as u32;

    // Complete, the other way: nobody is stopped for room that is
    // there.
    tally.complete_checked += 1;
    if room_as_it_is != plan.is_noop() {
        fail(
            tally,
            format!(
                "room as it is: {room_as_it_is}; victims: {}",
                plan.victims.len()
            ),
        );
    }
    if !searched.contains(&plan.domain)
        || world.cluster.topology.domain(plan.domain).unwrap().level() != plan.level
    {
        fail(
            tally,
            format!("an odd domain: {} at {:?}", plan.domain, plan.level),
        );
    }

    // Safe: every victim, by the rules.
    let mut seen = BTreeSet::new();
    let mut taken: BTreeMap<&str, u32> = BTreeMap::new();
    let mut lost = 0u64;
    let mut grace = 0u64;
    let mut keys = Vec::new();
    for victim in &plan.victims {
        let Some(run) = running.get(&victim.workload) else {
            fail(tally, format!("{} is not running", victim.workload));
            continue;
        };
        let name = victim.workload.as_str();
        if !seen.insert(name) {
            fail(tally, format!("{name} is a victim twice"));
        }
        if run.preemption_pending {
            fail(tally, format!("{name} was already told to stop"));
        }
        if run.model != H100 || !settled(run) {
            fail(
                tally,
                format!("{name} is of another model or has only just started"),
            );
        }
        if (
            victim.allocation.as_str(),
            victim.queue.as_str(),
            victim.class_value,
            victim.gpus,
        ) != (
            run.allocation.as_str(),
            run.queue.as_str(),
            run.class_value,
            run.gpus,
        ) {
            fail(tally, format!("{name} is misdescribed: {victim:?}"));
        }
        let since = run
            .last_checkpoint_at
            .map_or(run.started_at, |c| c.max(run.started_at));
        let expected_loss = u64::from(run.gpus) * now.saturating_sub(since.as_millis());
        if victim.lost_gpu_ms != expected_loss {
            fail(
                tally,
                format!("{name} loses {} not {expected_loss}", victim.lost_gpu_ms),
            );
        }
        lost += expected_loss;
        grace = grace.max(run.checkpoint_grace.as_millis());
        keys.push((run.class_value, expected_loss, run.gpus, name));

        let held = world.ledger.in_use(&run.queue, &H100);
        let before = taken.get(run.queue.as_str()).copied().unwrap_or(0);
        match victim.cause {
            PreemptionCause::Priority => {
                tally.on_priority += 1;
                if run.class_value >= wanted_value {
                    fail(
                        tally,
                        format!(
                            "{name} of class {} stopped for class {wanted_value}",
                            run.class_value
                        ),
                    );
                }
                if !run.preemptible || !may_preempt {
                    fail(
                        tally,
                        format!("{name} stopped on priority against the flags"),
                    );
                }
            }
            PreemptionCause::Reclaim => {
                tally.on_reclaim += 1;
                if on_priority(run) {
                    fail(
                        tally,
                        format!("{name} is eligible on priority and marked reclaim"),
                    );
                }
                if !within_guarantee {
                    fail(
                        tally,
                        format!("{name} reclaimed for a requester beyond its guarantee"),
                    );
                }
                if !run.can_be_reclaimed_from || !same_cohort(run) {
                    fail(
                        tally,
                        format!("{name} reclaimed from outside the cohort, or not lent"),
                    );
                }
                // Its queue still held more than its guarantee when
                // its turn came.
                if held - before <= world.ledger.guaranteed(&run.queue, &H100) {
                    fail(
                        tally,
                        format!("{name} reclaimed from a queue within its guarantee"),
                    );
                }
                if cohorts.borrowed(&run.queue, &H100) == 0 {
                    fail(
                        tally,
                        format!("{name} reclaimed from a queue that borrows nothing"),
                    );
                }
            }
        }
        *taken.entry(run.queue.as_str()).or_default() += run.gpus;
    }
    if !keys.is_sorted() {
        fail(tally, format!("victims out of order: {keys:?}"));
    }
    if plan.lost_gpu_ms != lost || plan.ready_by != at(now + grace) {
        fail(tally, "the plan's totals are wrong".into());
    }
    if plan.victims.len() > world.config.max_preemption_victims as usize {
        fail(tally, "too many victims".into());
    }

    // Sufficient: with the victims gone, the domain has room.
    let gone: Vec<&WorkloadId> = plan
        .victims
        .iter()
        .map(|victim| &victim.workload)
        .chain(pending.iter().copied())
        .collect();
    let after = without(&world.cluster, gone.iter().copied());
    if !has_room(&after, plan.domain, group, gpus, now) {
        fail(
            tally,
            format!(
                "domain {} has no room for {gpus} with the victims gone",
                plan.domain
            ),
        );
    }
    // Minimal: with any one victim still running, it has not.
    if !plan.is_noop() {
        tally.minimal_checked += 1;
        tally.grouped += u32::from(group > 1);
    }
    for spared in &plan.victims {
        let others = gone.iter().copied().filter(|&id| id != &spared.workload);
        let nearly = without(&world.cluster, others);
        if has_room(&nearly, plan.domain, group, gpus, now) {
            fail(
                tally,
                format!("{} need not have been stopped", spared.workload),
            );
        }
    }
}

#[test]
fn random_plans_are_safe_sufficient_minimal_and_complete() {
    const SCENARIOS: u32 = 2_000;
    let mut tally = Tally::default();
    for index in 0..SCENARIOS {
        scenario(0x9E37_79B9_7F4A_7C15 ^ (u64::from(index) + 1), &mut tally);
    }
    println!(
        "{} scenarios: {} plans ({} with nobody to stop), {} not possible; {} victims, {} on \
         priority and {} on reclaim; {} plans checked victim by victim for being needed ({} in \
         groups); {} outcomes checked for completeness; {} violations",
        tally.scenarios,
        tally.plans,
        tally.noops,
        tally.not_possible,
        tally.victims,
        tally.on_priority,
        tally.on_reclaim,
        tally.minimal_checked,
        tally.grouped,
        tally.complete_checked,
        tally.violations.len()
    );
    assert_eq!(tally.scenarios, SCENARIOS);
    assert_eq!(tally.plans + tally.not_possible, SCENARIOS);
    // Each kind of outcome must really have been exercised.
    assert!(
        tally.minimal_checked >= 500,
        "only {} plans with victims",
        tally.minimal_checked
    );
    assert!(
        tally.noops >= 200,
        "only {} plans with nobody to stop",
        tally.noops
    );
    assert!(
        tally.not_possible >= 300,
        "only {} not possible",
        tally.not_possible
    );
    assert!(
        tally.on_priority >= 1_000,
        "only {} priority victims",
        tally.on_priority
    );
    assert!(
        tally.on_reclaim >= 100,
        "only {} reclaim victims",
        tally.on_reclaim
    );
    assert!(
        tally.grouped >= 100,
        "only {} plans in groups",
        tally.grouped
    );
    assert_eq!(
        tally.violations.len(),
        0,
        "violations:\n{}",
        tally.violations.join("\n")
    );
}
