//! The admission decision and the admission cycle.

mod common;

use common::cluster::{start_on, Cluster};
use common::{
    at, class_name, config, demand, entry, h100_queue, models, priorities, qid, queue, quota,
    registry, wid, B200, H100, HOUR, MINUTE,
};
use topsched_admission::admit::{admit_cycle, AdmissionController, AdmissionDecision, BlockKind};
use topsched_admission::{
    CheckState, CohortView, GpuDemand, OrderedQueues, PendingEntry, QueueRegistry, QueueState,
    QuotaLedger, UsageHistory,
};
use topsched_index::ClusterSnapshot;
use topsched_model::reasons::ReasonCode;
use topsched_model::tenancy::Queue;

/// Queues `a` and `b` lend to each other: each guaranteed 8 H100s and
/// allowed 16. `solo` is in no cohort: guaranteed 4, allowed 8.
fn queues() -> QueueRegistry {
    registry(vec![
        h100_queue("a", 1, 8, 16, Some("pool")),
        h100_queue("b", 1, 8, 16, Some("pool")),
        h100_queue("solo", 1, 4, 8, None),
    ])
}

fn decide(
    waiting: &PendingEntry,
    queues: &QueueRegistry,
    ledger: &QuotaLedger,
    snapshot: &ClusterSnapshot,
    now_ms: u64,
) -> AdmissionDecision {
    let cohorts = CohortView::new(queues, ledger);
    AdmissionController::decide(waiting, queues, ledger, &cohorts, snapshot, at(now_ms))
}

#[track_caller]
fn assert_admit(
    decision: &AdmissionDecision,
    candidates: &[topsched_model::gpu::GpuModel],
    borrowed: &GpuDemand,
) {
    match decision {
        AdmissionDecision::Admit {
            model_candidates,
            borrowed: beyond,
        } => {
            assert_eq!(model_candidates, &models(candidates));
            assert_eq!(beyond, borrowed);
        }
        other => panic!("expected an admission, got {other:?}"),
    }
    assert!(decision.is_admit() && decision.reason().is_none());
}

#[track_caller]
fn assert_blocked(decision: &AdmissionDecision, kind: BlockKind, code: ReasonCode, needle: &str) {
    match decision {
        AdmissionDecision::Blocked { kind: got, reason } => {
            assert_eq!((*got, reason.code), (kind, code), "{reason:?}");
            assert!(reason.detail.contains(needle), "{:?}", reason.detail);
        }
        other => panic!("expected a block on {kind:?}, got {other:?}"),
    }
    assert!(!decision.is_admit() && decision.preferred_model().is_none());
}

#[track_caller]
fn assert_rejected(decision: &AdmissionDecision, code: ReasonCode, needle: &str) {
    match decision {
        AdmissionDecision::Rejected(reason) => {
            assert_eq!(reason.code, code, "{reason:?}");
            assert!(reason.detail.contains(needle), "{:?}", reason.detail);
        }
        other => panic!("expected a rejection, got {other:?}"),
    }
    assert_eq!(decision.reason().map(|r| r.code), Some(code));
}

fn normal(id: &str, queue: &str, gpus: u32) -> PendingEntry {
    entry(id, queue, ("normal", 200), gpus, 0)
}

// ---------------------------------------------------------------------
// decide
// ---------------------------------------------------------------------

#[test]
fn a_workload_within_its_guarantee_is_admitted() {
    // 32 H100s, all free.
    let cluster = Cluster::hgx(2, 2);
    let (queues, snapshot) = (queues(), cluster.snapshot());
    let ledger = QuotaLedger::new(&queues);
    let decision = decide(&normal("w", "a", 8), &queues, &ledger, &snapshot, 0);
    assert_admit(&decision, &[H100], &demand(&[]));
    assert_eq!(decision.preferred_model(), Some(&H100));
    // Nothing was changed.
    assert_eq!(ledger, QuotaLedger::new(&queues));
}

#[test]
fn what_the_guarantee_does_not_cover_is_borrowed() {
    let cluster = Cluster::hgx(2, 2);
    let (queues, snapshot) = (queues(), cluster.snapshot());
    let mut ledger = QuotaLedger::new(&queues);
    // 12 GPUs: 8 guaranteed, 4 from `b`.
    let decision = decide(&normal("w", "a", 12), &queues, &ledger, &snapshot, 0);
    assert_admit(&decision, &[H100], &demand(&[(H100, 4)]));
    // With 6 in use, 2 of the guarantee are left: 4 need 2 more.
    ledger.charge(&qid("a"), &H100, 6).unwrap();
    let decision = decide(&normal("w", "a", 4), &queues, &ledger, &snapshot, 0);
    assert_admit(&decision, &[H100], &demand(&[(H100, 2)]));
    // `b` uses its own guarantee: nothing is left to lend.
    ledger.charge(&qid("b"), &H100, 8).unwrap();
    let decision = decide(&normal("w", "a", 4), &queues, &ledger, &snapshot, 0);
    assert_blocked(
        &decision,
        BlockKind::Quota,
        ReasonCode::QuotaExceeded,
        "cohort can lend",
    );
    // What is left of the guarantee is still the queue's.
    let decision = decide(&normal("w", "a", 2), &queues, &ledger, &snapshot, 0);
    assert_admit(&decision, &[H100], &demand(&[]));
}

#[test]
fn a_queue_that_does_not_allow_the_class_rejects_the_workload() {
    let cluster = Cluster::hgx(2, 2);
    let narrow = Queue::new(
        qid("narrow"),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        1,
        quota(&[(H100, 8)], &[(H100, 8)]),
        vec![class_name("low")],
        None,
    )
    .unwrap();
    let queues = registry(vec![narrow]);
    let ledger = QuotaLedger::new(&queues);
    let snapshot = cluster.snapshot();
    let decision = decide(&normal("w", "narrow", 1), &queues, &ledger, &snapshot, 0);
    assert_rejected(
        &decision,
        ReasonCode::ConstraintUnsatisfiable,
        "priority class normal",
    );
    let low = entry("w", "narrow", ("low", 100), 1, 0);
    assert!(decide(&low, &queues, &ledger, &snapshot, 0).is_admit());
    // A queue nobody registered.
    let decision = decide(&normal("w", "gone", 1), &queues, &ledger, &snapshot, 0);
    assert_rejected(&decision, ReasonCode::ConstraintUnsatisfiable, "queue gone");
}

#[test]
fn models_the_cluster_has_too_few_of_are_dropped() {
    // 32 H100s and 4 B200s.
    let cluster = Cluster::hgx_with_b200(2, 2);
    let snapshot = cluster.snapshot();
    let queues = registry(vec![queue(
        "a",
        1,
        quota(&[(H100, 40), (B200, 40)], &[(H100, 40), (B200, 40)]),
        None,
    )]);
    let ledger = QuotaLedger::new(&queues);
    let either = |gpus: u32| {
        let mut waiting = normal("w", "a", gpus);
        waiting.demand_models = models(&[H100, B200]);
        decide(&waiting, &queues, &ledger, &snapshot, 0)
    };
    // 4 fit either model; 5 fit H100s only; 33 fit nothing.
    assert_admit(&either(4), &[H100, B200], &demand(&[]));
    assert_admit(&either(5), &[H100], &demand(&[]));
    assert_admit(&either(32), &[H100], &demand(&[]));
    assert_rejected(&either(33), ReasonCode::InsufficientCapacity, "33 GPUs");
    // Total counts GPUs in use too: a full cluster blocks, it does not
    // reject.
    let mut full = cluster.clone();
    full.hold("other", &full.free_gpus());
    let waiting = normal("w", "a", 8);
    assert_blocked(
        &decide(&waiting, &queues, &ledger, &full.snapshot(), 0),
        BlockKind::Capacity,
        ReasonCode::InsufficientCapacity,
        "8 GPUs",
    );
    // A workload that can run on no model the cluster has.
    let mut nowhere = normal("w", "a", 1);
    nowhere.demand_models = models(&[]);
    assert_rejected(
        &decide(&nowhere, &queues, &ledger, &snapshot, 0),
        ReasonCode::InsufficientCapacity,
        "any model",
    );
}

#[test]
fn quota_decides_per_model_and_says_what_would_be_borrowed() {
    let cluster = Cluster::hgx_with_b200(2, 2);
    let snapshot = cluster.snapshot();
    // `a` is guaranteed 2 H100s of 8 and 4 B200s of 4; `b` lends H100s.
    let queues = registry(vec![
        queue(
            "a",
            1,
            quota(&[(H100, 2), (B200, 4)], &[(H100, 8), (B200, 4)]),
            Some("pool"),
        ),
        h100_queue("b", 1, 8, 8, Some("pool")),
    ]);
    let mut ledger = QuotaLedger::new(&queues);
    let mut waiting = normal("w", "a", 4);
    waiting.demand_models = models(&[H100, B200]);
    // On H100s it borrows 2; on B200s nothing: B200 is tried first.
    let decision = decide(&waiting, &queues, &ledger, &snapshot, 0);
    assert_admit(&decision, &[H100, B200], &demand(&[(H100, 2)]));
    assert_eq!(decision.preferred_model(), Some(&B200));
    // With a B200 in use the queue's limit there is too small: H100
    // only.
    ledger.charge(&qid("a"), &B200, 1).unwrap();
    let decision = decide(&waiting, &queues, &ledger, &snapshot, 0);
    assert_admit(&decision, &[H100], &demand(&[(H100, 2)]));
    assert_eq!(decision.preferred_model(), Some(&H100));
    // And with the lender using all it has, neither.
    ledger.charge(&qid("b"), &H100, 8).unwrap();
    assert_blocked(
        &decide(&waiting, &queues, &ledger, &snapshot, 0),
        BlockKind::Quota,
        ReasonCode::QuotaExceeded,
        "cohort can lend",
    );
}

#[test]
fn quota_blocks_what_neither_guarantee_nor_cohort_covers() {
    let cluster = Cluster::hgx(2, 2);
    let (queues, snapshot) = (queues(), cluster.snapshot());
    let ledger = QuotaLedger::new(&queues);
    // `solo` is guaranteed 4 of 8 and has nobody to borrow from.
    assert!(decide(&normal("w", "solo", 4), &queues, &ledger, &snapshot, 0).is_admit());
    assert_blocked(
        &decide(&normal("w", "solo", 5), &queues, &ledger, &snapshot, 0),
        BlockKind::Quota,
        ReasonCode::QuotaExceeded,
        "cohort can lend",
    );
    assert_blocked(
        &decide(&normal("w", "solo", 9), &queues, &ledger, &snapshot, 0),
        BlockKind::Quota,
        ReasonCode::QuotaExceeded,
        "over its limit",
    );
    // `a` can borrow up to its limit of 16, not beyond.
    assert!(decide(&normal("w", "a", 16), &queues, &ledger, &snapshot, 0).is_admit());
    assert_blocked(
        &decide(&normal("w", "a", 17), &queues, &ledger, &snapshot, 0),
        BlockKind::Quota,
        ReasonCode::QuotaExceeded,
        "over its limit",
    );
}

#[test]
fn admission_checks_reject_or_block() {
    let cluster = Cluster::hgx(2, 2);
    let (queues, snapshot) = (queues(), cluster.snapshot());
    let ledger = QuotaLedger::new(&queues);
    let with = |checks: &[(&str, CheckState)], gpus: u32| {
        let mut waiting = normal("w", "solo", gpus);
        for &(name, state) in checks {
            waiting.admission_checks.insert(name.into(), state);
        }
        decide(&waiting, &queues, &ledger, &snapshot, 0)
    };
    use CheckState::{Pending, Ready, Rejected};
    assert!(with(&[("budget", Ready), ("licence", Ready)], 1).is_admit());
    assert_blocked(
        &with(&[("budget", Ready), ("licence", Pending)], 1),
        BlockKind::Check,
        ReasonCode::AdmissionCheckPending,
        "licence has not answered",
    );
    assert_rejected(
        &with(&[("budget", Rejected), ("licence", Ready)], 1),
        ReasonCode::AdmissionCheckPending,
        "budget rejected",
    );
    // A rejection outweighs a check that has not answered.
    assert_rejected(
        &with(&[("a-first", Pending), ("budget", Rejected)], 1),
        ReasonCode::AdmissionCheckPending,
        "budget rejected",
    );
    // Quota is tested before the checks.
    assert_blocked(
        &with(&[("budget", Rejected)], 5),
        BlockKind::Quota,
        ReasonCode::QuotaExceeded,
        "",
    );
}

#[test]
fn capacity_counts_what_is_free_and_not_held_for_others() {
    let mut cluster = Cluster::hgx(2, 2);
    let queues = queues();
    let ledger = QuotaLedger::new(&queues);
    let waiting = normal("w", "a", 8);
    // 25 of 32 GPUs in use: 7 free.
    cluster.hold("other", &(0..25).collect::<Vec<_>>());
    assert_blocked(
        &decide(&waiting, &queues, &ledger, &cluster.snapshot(), 0),
        BlockKind::Capacity,
        ReasonCode::InsufficientCapacity,
        "8 GPUs",
    );
    cluster.release(&wid("other"));
    cluster.hold("other", &(0..24).collect::<Vec<_>>());
    assert!(decide(&waiting, &queues, &ledger, &cluster.snapshot(), 0).is_admit());

    // 8 free, 3 of them held for another workload until hour 2.
    let leaf = cluster.leaves()[1];
    cluster.reserve("r1", "big", leaf, 3, (0, HOUR, 2 * HOUR));
    assert_blocked(
        &decide(&waiting, &queues, &ledger, &cluster.snapshot(), 0),
        BlockKind::Capacity,
        ReasonCode::InsufficientCapacity,
        "held for another workload",
    );
    assert!(decide(
        &normal("w", "a", 5),
        &queues,
        &ledger,
        &cluster.snapshot(),
        0
    )
    .is_admit());
    // The workload the capacity is held for may have it.
    let big = normal("big", "a", 8);
    assert!(decide(&big, &queues, &ledger, &cluster.snapshot(), 0).is_admit());
    // Once the reservation's time is up it holds nothing, expired in
    // the snapshot or not.
    let snapshot = cluster.snapshot();
    assert!(!decide(&waiting, &queues, &ledger, &snapshot, 2 * HOUR - 1).is_admit());
    assert!(decide(&waiting, &queues, &ledger, &snapshot, 2 * HOUR).is_admit());
    // A second reservation that still holds goes on counting.
    cluster.reserve("r2", "bigger", cluster.root(), 2, (0, HOUR, 9 * HOUR));
    let snapshot = cluster.snapshot();
    assert!(!decide(&waiting, &queues, &ledger, &snapshot, 2 * HOUR).is_admit());
    assert!(decide(&normal("w", "a", 6), &queues, &ledger, &snapshot, 2 * HOUR).is_admit());
    assert!(!decide(&normal("w", "a", 6), &queues, &ledger, &snapshot, HOUR).is_admit());
    // A lapsed reservation of the workload's own changes nothing for
    // it: the 2 GPUs held for `bigger` are still not its to take.
    assert!(!decide(&big, &queues, &ledger, &snapshot, 2 * HOUR).is_admit());
    let smaller = normal("big", "a", 6);
    assert!(decide(&smaller, &queues, &ledger, &snapshot, 2 * HOUR).is_admit());
}

#[test]
fn a_reservation_made_later_does_not_hold_up_an_earlier_one() {
    // 16 GPUs free. `first` holds a reservation for 12 of them; then
    // `second` reserved 8, planned beside the first.
    let mut cluster = Cluster::hgx(2, 2);
    cluster.hold("other", &(0..16).collect::<Vec<_>>());
    let root = cluster.root();
    cluster.reserve("r-first", "first", root, 12, (0, HOUR, 3 * HOUR));
    cluster.reserve("r-second", "second", root, 8, (MINUTE, 2 * HOUR, 3 * HOUR));
    let snapshot = cluster.snapshot();
    let queues = queues();
    let ledger = QuotaLedger::new(&queues);
    let now = 2 * MINUTE;
    // The first is not held up by the second's claim: 16 free.
    let first = normal("first", "a", 12);
    assert!(decide(&first, &queues, &ledger, &snapshot, now).is_admit());
    assert!(decide(&normal("first", "a", 16), &queues, &ledger, &snapshot, now).is_admit());
    // The second gives way to the first: 16 − 12 = 4.
    assert!(!decide(&normal("second", "a", 8), &queues, &ledger, &snapshot, now).is_admit());
    assert!(decide(&normal("second", "a", 4), &queues, &ledger, &snapshot, now).is_admit());
    // A workload with no reservation gives way to both: nothing left.
    assert_blocked(
        &decide(&normal("w", "a", 1), &queues, &ledger, &snapshot, now),
        BlockKind::Capacity,
        ReasonCode::InsufficientCapacity,
        "held for another workload",
    );
}

#[test]
fn the_first_test_to_fail_decides() {
    // A workload that fails everything is rejected for its class; with
    // the class right, for its size; and so on down the list.
    let mut cluster = Cluster::hgx(2, 2);
    cluster.hold("other", &(0..32).collect::<Vec<_>>());
    let snapshot = cluster.snapshot();
    let queues = queues();
    let ledger = QuotaLedger::new(&queues);
    let mut waiting = entry("w", "solo", ("gold", 5_000), 40, 0);
    waiting
        .admission_checks
        .insert("budget".into(), CheckState::Rejected);
    let decide = |waiting: &PendingEntry| decide(waiting, &queues, &ledger, &snapshot, 0);
    assert_rejected(
        &decide(&waiting),
        ReasonCode::ConstraintUnsatisfiable,
        "gold",
    );
    waiting.class = class_name("normal");
    assert_rejected(
        &decide(&waiting),
        ReasonCode::InsufficientCapacity,
        "40 GPUs",
    );
    waiting.gpus = 6;
    assert_blocked(
        &decide(&waiting),
        BlockKind::Quota,
        ReasonCode::QuotaExceeded,
        "",
    );
    waiting.gpus = 4;
    assert_rejected(
        &decide(&waiting),
        ReasonCode::AdmissionCheckPending,
        "budget",
    );
    waiting
        .admission_checks
        .insert("budget".into(), CheckState::Pending);
    assert_blocked(
        &decide(&waiting),
        BlockKind::Check,
        ReasonCode::AdmissionCheckPending,
        "",
    );
    waiting.admission_checks.clear();
    assert_blocked(
        &decide(&waiting),
        BlockKind::Capacity,
        ReasonCode::InsufficientCapacity,
        "",
    );
}

#[test]
fn decisions_serialize_for_the_explain_api() {
    let admit = AdmissionDecision::Admit {
        model_candidates: models(&[H100]),
        borrowed: demand(&[]),
    };
    assert_eq!(
        serde_json::to_string(&admit).unwrap(),
        r#"{"admit":{"model_candidates":["h100-sxm"],"borrowed":{}}}"#
    );
    assert_eq!(
        serde_json::to_string(&BlockKind::Capacity).unwrap(),
        r#""capacity""#
    );
    // The candidate that borrows least is preferred; the first in model
    // order among equals.
    let two = AdmissionDecision::Admit {
        model_candidates: models(&[H100, B200]),
        borrowed: demand(&[(H100, 1), (B200, 1)]),
    };
    assert_eq!(two.preferred_model(), Some(&H100));
}

// ---------------------------------------------------------------------
// admit_cycle
// ---------------------------------------------------------------------

/// Everything a cycle needs.
struct Cycle {
    cluster: Cluster,
    queues: QueueRegistry,
    state: QueueState,
    ledger: QuotaLedger,
    history: UsageHistory,
    capacity: GpuDemand,
    config: topsched_admission::AdmissionConfig,
}

impl Cycle {
    fn new(cluster: Cluster, queues: QueueRegistry) -> Self {
        let config = topsched_admission::AdmissionConfig {
            aging_cap: 0,
            ..config()
        };
        Self {
            capacity: demand(&[(H100, cluster.topology.gpu_count() as u32)]),
            ledger: QuotaLedger::new(&queues),
            history: UsageHistory::new(&config, at(0)),
            state: QueueState::new(),
            cluster,
            queues,
            config,
        }
    }

    fn add(&mut self, id: &str, queue: &str, gpus: u32, submitted_ms: u64) {
        self.state
            .submit(entry(id, queue, ("normal", 200), gpus, submitted_ms))
            .unwrap();
    }

    /// Runs one cycle with `limit` and returns what was decided, each
    /// decision reduced to a word, and the order as it was left.
    fn run(&self, limit: u32) -> (Vec<(String, &'static str)>, OrderedQueues<'_>) {
        let snapshot = self.cluster.snapshot();
        let mut order = OrderedQueues::build(
            &self.state,
            &priorities(),
            &self.queues,
            &self.ledger,
            &self.history,
            &self.capacity,
            &self.config,
            at(0),
        )
        .unwrap();
        let decisions = admit_cycle(&mut order, &self.queues, &snapshot, at(0), limit);
        let words = decisions
            .iter()
            .map(|(id, decision)| {
                let word = match decision {
                    AdmissionDecision::Admit { .. } => "admit",
                    AdmissionDecision::Blocked {
                        kind: BlockKind::Quota,
                        ..
                    } => "quota",
                    AdmissionDecision::Blocked {
                        kind: BlockKind::Capacity,
                        ..
                    } => "capacity",
                    AdmissionDecision::Blocked {
                        kind: BlockKind::Check,
                        ..
                    } => "check",
                    AdmissionDecision::Rejected(_) => "rejected",
                };
                (id.to_string(), word)
            })
            .collect();
        (words, order)
    }
}

fn words(pairs: &[(&str, &'static str)]) -> Vec<(String, &'static str)> {
    pairs
        .iter()
        .map(|&(id, word)| (id.to_owned(), word))
        .collect()
}

/// Two queues guaranteed the whole cluster each, so quota never binds.
fn open_queues(gpus: u32) -> QueueRegistry {
    registry(vec![
        h100_queue("a", 1, gpus, gpus, None),
        h100_queue("b", 1, gpus, gpus, None),
    ])
}

#[test]
fn a_cycle_decides_in_order_and_charges_each_admission() {
    let mut cycle = Cycle::new(Cluster::hgx(2, 2), open_queues(32));
    for i in 0..3 {
        cycle.add(&format!("a{i}"), "a", 4, i);
        cycle.add(&format!("b{i}"), "b", 4, i);
    }
    let (decided, order) = cycle.run(u32::MAX);
    // The queues alternate: each admission puts its queue behind.
    assert_eq!(
        decided,
        words(&[
            ("a0", "admit"),
            ("b0", "admit"),
            ("a1", "admit"),
            ("b1", "admit"),
            ("a2", "admit"),
            ("b2", "admit"),
        ])
    );
    assert!(order.is_empty());
    assert_eq!(order.ledger().in_use(&qid("a"), &H100), 12);
    assert_eq!(order.ledger().in_use(&qid("b"), &H100), 12);
    // The cycle's own inputs are as they were.
    assert_eq!(cycle.ledger, QuotaLedger::new(&cycle.queues));
    assert_eq!(cycle.state.pending().len(), 6);
}

#[test]
fn a_cycle_stops_at_its_limit_and_leaves_the_rest() {
    let mut cycle = Cycle::new(Cluster::hgx(2, 2), open_queues(32));
    for i in 0..3 {
        cycle.add(&format!("a{i}"), "a", 4, i);
        cycle.add(&format!("b{i}"), "b", 4, i);
    }
    let (decided, mut order) = cycle.run(3);
    assert_eq!(
        decided,
        words(&[("a0", "admit"), ("b0", "admit"), ("a1", "admit")])
    );
    // The other three were not touched: they are still in the order.
    assert_eq!(order.remaining(), 3);
    assert_eq!(order.next().unwrap().workload, wid("b1"));
    // A limit of zero decides nothing.
    let (decided, order) = cycle.run(0);
    assert!(decided.is_empty());
    assert_eq!(order.remaining(), 6);
}

#[test]
fn admissions_of_one_cycle_share_the_free_gpus() {
    // 32 GPUs, 22 in use: 10 free.
    let mut cluster = Cluster::hgx(2, 2);
    cluster.hold("other", &(0..22).collect::<Vec<_>>());
    let mut cycle = Cycle::new(cluster, open_queues(32));
    cycle.add("a0", "a", 4, 0);
    cycle.add("b0", "b", 4, 1);
    cycle.add("a1", "a", 4, 2);
    cycle.add("b1", "b", 2, 3);
    cycle.add("a2", "a", 1, 4);
    let (decided, order) = cycle.run(u32::MAX);
    // 4 + 4 leave 2: the third 4 does not fit, the 2 does, and then
    // nothing is left.
    assert_eq!(
        decided,
        words(&[
            ("a0", "admit"),
            ("b0", "admit"),
            ("a1", "capacity"),
            ("b1", "admit"),
            ("a2", "capacity"),
        ])
    );
    // Only the admissions were charged, and none of the blocked
    // entries counts towards a limit.
    assert_eq!(order.ledger().in_use(&qid("a"), &H100), 4);
    assert_eq!(order.ledger().in_use(&qid("b"), &H100), 6);
    let (decided, _) = cycle.run(3);
    assert_eq!(decided.len(), 4);
    assert_eq!(
        decided.iter().filter(|(_, word)| *word == "admit").count(),
        3
    );
}

#[test]
fn a_cycle_reports_every_kind_of_decision() {
    let mut cycle = Cycle::new(Cluster::hgx(2, 2), queues());
    cycle.add("fits", "solo", 4, 0);
    cycle.add("over", "solo", 2, 1);
    cycle.add("huge", "a", 40, 2);
    let mut odd = entry("odd-class", "b", ("gold", 200), 1, 3);
    odd.class = class_name("gold");
    cycle.state.submit(odd).unwrap();
    // An entry whose check has not passed is held back by the order and
    // is not decided at all.
    cycle.add("checked", "b", 1, 4);
    cycle
        .state
        .set_check(&wid("checked"), "budget", CheckState::Pending)
        .unwrap();
    let (mut decided, order) = cycle.run(u32::MAX);
    decided.sort();
    assert_eq!(
        decided,
        words(&[
            ("fits", "admit"),
            ("huge", "rejected"),
            ("odd-class", "rejected"),
            ("over", "quota"),
        ])
    );
    assert_eq!(order.held_back(), [&wid("checked")]);
}

#[test]
fn a_cycle_does_not_lend_what_the_lender_waits_to_use() {
    // `poor` and `rich` are a cohort of 8 + 8. `rich` holds 4 and has
    // a long history, so `poor` goes first; `rich` has three workloads
    // waiting for 3 of its 4 unused GPUs.
    let mut cluster = Cluster::hgx(2, 2);
    let queues = registry(vec![
        h100_queue("poor", 1, 8, 16, Some("pool")),
        h100_queue("rich", 1, 8, 16, Some("pool")),
    ]);
    let mut state = QueueState::new();
    let mut ledger = QuotaLedger::new(&queues);
    let running = entry("rich-runs", "rich", ("normal", 200), 4, 0);
    start_on(
        &mut cluster,
        &mut state,
        &mut ledger,
        &running,
        &[0, 1, 2, 3],
        0,
        0,
    );
    let mut cycle = Cycle::new(cluster, queues);
    cycle.state = state;
    cycle.ledger = ledger;
    cycle.history.charge(&qid("rich"), &H100, 80 * HOUR);
    for i in 0..11 {
        cycle.add(&format!("poor{i:02}"), "poor", 1, i);
    }
    for i in 0..3 {
        cycle.add(&format!("rich{i}"), "rich", 1, i);
    }
    let (decided, order) = cycle.run(u32::MAX);
    let of = |word: &str| -> Vec<&str> {
        decided
            .iter()
            .filter(|(_, got)| *got == word)
            .map(|(id, _)| id.as_str())
            .collect()
    };
    // `poor` takes its 8 and the one GPU `rich` cannot use; the next
    // two are refused; then `rich` takes its three.
    assert_eq!(
        of("admit"),
        [
            "poor00", "poor01", "poor02", "poor03", "poor04", "poor05", "poor06", "poor07",
            "poor08", "rich0", "rich1", "rich2"
        ]
    );
    assert_eq!(of("quota"), ["poor09", "poor10"]);
    let refused = decided.iter().position(|(id, _)| id == "poor09").unwrap();
    assert!(refused < decided.iter().position(|(id, _)| id == "rich0").unwrap());
    assert_eq!(order.ledger().in_use(&qid("rich"), &H100), 7);
    assert_eq!(order.cohorts().borrowed(&qid("poor"), &H100), 1);
}

#[test]
fn a_cycle_charges_the_model_that_borrows_least() {
    let cluster = Cluster::hgx_with_b200(2, 2);
    let queues = registry(vec![
        queue(
            "a",
            1,
            quota(&[(H100, 2), (B200, 4)], &[(H100, 8), (B200, 4)]),
            Some("pool"),
        ),
        h100_queue("b", 1, 8, 8, Some("pool")),
    ]);
    let mut cycle = Cycle::new(cluster, queues);
    cycle.capacity = demand(&[(H100, 32), (B200, 4)]);
    for i in 0..3 {
        let mut waiting = entry(&format!("w{i}"), "a", ("normal", 200), 2, i);
        waiting.demand_models = models(&[H100, B200]);
        cycle.state.submit(waiting).unwrap();
    }
    let (decided, order) = cycle.run(u32::MAX);
    assert_eq!(decided.len(), 3);
    assert!(decided.iter().all(|(_, word)| *word == "admit"));
    // Neither model borrows for the first: H100 is first in model
    // order. The second would borrow on H100: B200. The third likewise.
    assert_eq!(
        order.ledger().usage(&qid("a")),
        demand(&[(H100, 2), (B200, 4)])
    );
}
