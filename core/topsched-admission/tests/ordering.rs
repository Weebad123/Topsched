//! The order of a cycle and progressive filling.

mod common;

use common::{
    at, config, demand, entry, h100_queue, models, priorities, qid, queue, quota, registry, wid,
    B200, H100, HOUR, MINUTE,
};
use topsched_admission::{
    AdmissionConfig, AdmissionError, CheckState, GpuDemand, OrderedQueues, OrderingPolicy,
    PendingEntry, QueueRegistry, QueueState, QuotaLedger, UsageHistory,
};
use topsched_model::error::ModelError;
use topsched_model::tenancy::Queue;

/// Everything `OrderedQueues::build` needs.
struct World {
    state: QueueState,
    queues: QueueRegistry,
    ledger: QuotaLedger,
    history: UsageHistory,
    capacity: GpuDemand,
    config: AdmissionConfig,
}

impl World {
    /// A cluster of 100 H100s with the given queues and nothing in use.
    fn new(queues: Vec<Queue>) -> Self {
        let queues = registry(queues);
        let config = config();
        Self {
            state: QueueState::new(),
            ledger: QuotaLedger::new(&queues),
            history: UsageHistory::new(&config, at(0)),
            capacity: demand(&[(H100, 100)]),
            queues,
            config,
        }
    }

    fn submit(&mut self, entry: PendingEntry) {
        self.state.submit(entry).unwrap();
    }

    /// Submits a `normal` entry of one GPU.
    fn add(&mut self, id: &str, queue: &str, submitted_ms: u64) {
        self.submit(entry(id, queue, ("normal", 200), 1, submitted_ms));
    }

    fn order(&self, now_ms: u64) -> OrderedQueues<'_> {
        OrderedQueues::build(
            &self.state,
            &priorities(),
            &self.queues,
            &self.ledger,
            &self.history,
            &self.capacity,
            &self.config,
            at(now_ms),
        )
        .unwrap()
    }
}

/// Takes every entry, admitting none, and returns the IDs in order.
fn drain(order: &mut OrderedQueues<'_>) -> Vec<String> {
    let mut ids = Vec::new();
    while let Some(entry) = order.next() {
        order.on_tried(&entry.workload, None).unwrap();
        ids.push(entry.workload.to_string());
    }
    ids
}

/// Takes every entry, admitting each on H100 with its GPUs when its
/// quota allows, and returns the IDs admitted, in order.
fn fill(order: &mut OrderedQueues<'_>) -> Vec<String> {
    let mut admitted = Vec::new();
    while let Some(entry) = order.next() {
        let fits = order.admissible_models(entry).any(|model| *model == H100);
        let outcome = fits.then_some((H100, entry.gpus));
        order.on_tried(&entry.workload, outcome).unwrap();
        if fits {
            admitted.push(entry.workload.to_string());
        }
    }
    admitted
}

/// A queue guaranteed the whole cluster: its quota never binds.
fn open(id: &str, weight: u32) -> Queue {
    h100_queue(id, weight, 100, 100, None)
}

// ---------------------------------------------------------------------
// Policies
// ---------------------------------------------------------------------

#[test]
fn policy_keys() {
    let mut e = entry("w", "a", ("normal", 200), 1, 7_000);
    e.attained_gpu_ms = 42;
    assert_eq!(OrderingPolicy::Fifo.key(&e), (7_000, 0));
    assert_eq!(OrderingPolicy::LeastAttainedService.key(&e), (42, 7_000));
    assert_eq!(OrderingPolicy::default(), OrderingPolicy::Fifo);
    assert_eq!(
        serde_json::to_string(&OrderingPolicy::LeastAttainedService).unwrap(),
        r#""least-attained-service""#
    );
    assert_eq!(
        serde_json::from_str::<OrderingPolicy>(r#""fifo""#).unwrap(),
        OrderingPolicy::Fifo
    );
}

#[test]
fn fifo_is_by_submission_then_id() {
    let mut world = World::new(vec![open("a", 1)]);
    world.add("w3", "a", 300);
    world.add("w1", "a", 300);
    world.add("w2", "a", 100);
    world.add("w0", "a", 900);
    assert_eq!(drain(&mut world.order(1_000)), ["w2", "w1", "w3", "w0"]);
}

#[test]
fn least_attained_service_puts_the_well_served_last() {
    let mut world = World::new(vec![open("a", 1)]);
    world
        .config
        .queue_policies
        .insert(qid("a"), OrderingPolicy::LeastAttainedService);
    for (id, attained, submitted) in [
        ("old-served", 9_000, 100),
        ("new-fresh", 0, 900),
        ("old-fresh", 0, 200),
        ("some", 500, 50),
        ("some-too", 500, 50),
    ] {
        let mut e = entry(id, "a", ("normal", 200), 1, submitted);
        e.attained_gpu_ms = attained;
        world.submit(e);
    }
    assert_eq!(
        drain(&mut world.order(1_000)),
        ["old-fresh", "new-fresh", "some", "some-too", "old-served"]
    );
    // Under FIFO the same entries go by submission.
    world.config.queue_policies.clear();
    assert_eq!(
        drain(&mut world.order(1_000)),
        ["some", "some-too", "old-served", "old-fresh", "new-fresh"]
    );
}

// ---------------------------------------------------------------------
// The order across queues
// ---------------------------------------------------------------------

#[test]
fn priority_comes_before_everything() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    // Queue b holds half the cluster: its standing is far worse.
    world.ledger.charge(&qid("b"), &H100, 50).unwrap();
    world.submit(entry("a-low", "a", ("low", 100), 1, 0));
    world.submit(entry("a-normal", "a", ("normal", 200), 1, 0));
    world.submit(entry("b-high", "b", ("high", 1_000), 1, 500));
    world.submit(entry("b-normal", "b", ("normal", 200), 1, 0));
    world.submit(entry("b-low", "b", ("low", 100), 1, 0));
    // By class first; within a class the queue that has had less.
    assert_eq!(
        drain(&mut world.order(0)),
        ["b-high", "a-normal", "b-normal", "a-low", "b-low"]
    );
}

#[test]
fn waiting_lifts_an_entry_within_its_class_only() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.ledger.charge(&qid("b"), &H100, 50).unwrap();
    // Both `normal`. b's entry has waited 30 minutes, a's is new: 230
    // against 200, and b's worse standing does not matter.
    world.submit(entry("b-old", "b", ("normal", 200), 1, 0));
    world.submit(entry("a-new", "a", ("normal", 200), 1, 30 * MINUTE));
    // A `low` entry that has waited for ever stops at 150, by the cap,
    // and would stop at 199 without it: below every `normal`.
    world.submit(entry("a-ancient", "a", ("low", 100), 1, 0));
    world.submit(entry("b-high", "b", ("high", 1_000), 1, 30 * MINUTE));
    let now = 30 * MINUTE;
    assert_eq!(
        drain(&mut world.order(now)),
        ["b-high", "b-old", "a-new", "a-ancient"]
    );
    world.config.aging_cap = u32::MAX;
    assert_eq!(
        drain(&mut world.order(1_000 * HOUR)),
        ["b-high", "a-new", "b-old", "a-ancient"]
    );
    // With aging off, standing decides between the two `normal`s.
    world.config.aging_cap = 0;
    assert_eq!(
        drain(&mut world.order(now)),
        ["b-high", "a-new", "b-old", "a-ancient"]
    );
}

#[test]
fn the_queue_that_has_had_less_goes_first() {
    let mut world = World::new(vec![open("a", 1), open("b", 1), open("c", 1)]);
    world.config.aging_cap = 0;
    // a holds 30 GPUs now; b held 100 for half an hour of history; c
    // has had nothing.
    world.ledger.charge(&qid("a"), &H100, 30).unwrap();
    world.history.charge(&qid("b"), &H100, 100 * HOUR / 2);
    for queue in ["a", "b", "c"] {
        world.add(&format!("{queue}1"), queue, 0);
        world.add(&format!("{queue}2"), queue, 1);
    }
    let mut order = world.order(0);
    // a: 3 000 bp now → 1 500 blended. b: 5 000 bp of history → 2 500.
    assert_eq!(order.standing(&qid("a")), Some(1_500_000));
    assert_eq!(order.standing(&qid("b")), Some(2_500_000));
    assert_eq!(order.standing(&qid("c")), Some(0));
    assert_eq!(order.standing(&qid("z")), None);
    assert_eq!(drain(&mut order), ["c1", "c2", "a1", "a2", "b1", "b2"]);

    // Weight divides standing: with a weight of 2, b is ahead of a.
    let mut world2 = World::new(vec![open("a", 1), open("b", 2), open("c", 1)]);
    world2.config.aging_cap = 0;
    world2.ledger = world.ledger.clone();
    world2.ledger.charge(&qid("a"), &H100, 0).unwrap();
    world2.history = world.history.clone();
    world2.state = world.state.clone();
    let mut order = world2.order(0);
    assert_eq!(order.standing(&qid("b")), Some(1_250_000));
    assert_eq!(drain(&mut order), ["c1", "c2", "b1", "b2", "a1", "a2"]);
}

#[test]
fn equal_standing_falls_back_to_the_policy_key_then_the_id() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.config.aging_cap = 0;
    world.add("x2", "a", 200);
    world.add("x1", "b", 200);
    world.add("y", "b", 100);
    world.add("z", "a", 300);
    // Nothing admitted, so standings stay equal: submission, then ID.
    assert_eq!(drain(&mut world.order(0)), ["y", "x1", "x2", "z"]);
}

#[test]
fn a_tie_rank_decides_between_equals_before_the_id_does() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.config.aging_cap = 0;
    world.add("x2", "a", 200);
    world.add("x1", "b", 200);
    world.add("y", "b", 100);
    world.add("z", "a", 300);
    world.submit(entry("top", "a", ("high", 1_000), 1, 900));
    let ranked = |rank: &dyn Fn(&str) -> u64| {
        let mut order = OrderedQueues::build_ranked(
            &world.state,
            &priorities(),
            &world.queues,
            &world.ledger,
            &world.history,
            &world.capacity,
            &world.config,
            at(0),
            &|id| rank(id.as_str()),
        )
        .unwrap();
        drain(&mut order)
    };
    // Equal ranks: the order `build` gives.
    assert_eq!(ranked(&|_| 0), drain(&mut world.order(0)));
    assert_eq!(ranked(&|_| 7), ["top", "y", "x1", "x2", "z"]);
    // x1 and x2 are equal in everything else: the rank decides.
    let favour_x2 = |id: &str| u64::from(id != "x2");
    assert_eq!(ranked(&favour_x2), ["top", "y", "x2", "x1", "z"]);
    // The rank decides only between equals: priority and the policy
    // key still come first.
    let backwards = |id: &str| match id {
        "top" => 9,
        "y" => 8,
        "x1" => 7,
        "x2" => 6,
        _ => 0,
    };
    assert_eq!(ranked(&backwards), ["top", "y", "x2", "x1", "z"]);
}

#[test]
fn entries_whose_checks_have_not_passed_are_held_back() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.add("free", "a", 0);
    world.add("ready", "a", 1);
    world.add("waiting", "a", 2);
    world.add("rejected", "b", 3);
    let check = |world: &mut World, id: &str, state| {
        world.state.set_check(&wid(id), "budget", state).unwrap();
    };
    check(&mut world, "ready", CheckState::Ready);
    check(&mut world, "waiting", CheckState::Pending);
    check(&mut world, "rejected", CheckState::Rejected);

    let mut order = world.order(0);
    assert_eq!(order.remaining(), 2);
    // By ID.
    assert_eq!(order.held_back(), [&wid("rejected"), &wid("waiting")]);
    // Queue b has nothing that may be tried: it has no standing here.
    assert_eq!(order.standing(&qid("b")), None);
    assert_eq!(drain(&mut order), ["free", "ready"]);

    // Once the check passes, the entry takes its place.
    check(&mut world, "waiting", CheckState::Ready);
    let mut order = world.order(0);
    assert_eq!(order.held_back(), [&wid("rejected")]);
    assert_eq!(drain(&mut order), ["free", "ready", "waiting"]);
}

// ---------------------------------------------------------------------
// Progressive filling
// ---------------------------------------------------------------------

#[test]
fn admissions_alternate_between_equal_queues() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.config.aging_cap = 0;
    for i in 0..4 {
        world.add(&format!("a{i}"), "a", i);
        world.add(&format!("b{i}"), "b", i);
    }
    // Admitting none, queue order is by submission and ID.
    assert_eq!(
        drain(&mut world.order(0)),
        ["a0", "b0", "a1", "b1", "a2", "b2", "a3", "b3"]
    );
    // Admitting each: after a0, a is behind b until b has had one too.
    let mut order = world.order(0);
    assert_eq!(
        fill(&mut order),
        ["a0", "b0", "a1", "b1", "a2", "b2", "a3", "b3"]
    );
    assert_eq!(order.ledger().in_use(&qid("a"), &H100), 4);
    assert_eq!(order.ledger().in_use(&qid("b"), &H100), 4);

    // If only a's entries are admitted, a falls behind and stays there:
    // after a0, all of b is tried before a1.
    let mut order = world.order(0);
    let mut tried = Vec::new();
    while let Some(e) = order.next() {
        let admit = e.queue == qid("a");
        order
            .on_tried(&e.workload, admit.then_some((H100, 1)))
            .unwrap();
        tried.push(e.workload.to_string());
    }
    assert_eq!(tried, ["a0", "b0", "b1", "b2", "b3", "a1", "a2", "a3"]);
}

#[test]
fn a_queue_with_a_head_start_waits_for_the_others_to_catch_up() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.config.aging_cap = 0;
    world.config.history_weight = 0;
    // a already holds 3 GPUs.
    world.ledger.charge(&qid("a"), &H100, 3).unwrap();
    for i in 0..5 {
        world.add(&format!("a{i}"), "a", i);
        world.add(&format!("b{i}"), "b", i);
    }
    // b gets three before a gets any; then they alternate, the earlier
    // submission first when they are level.
    assert_eq!(
        fill(&mut world.order(0)),
        ["b0", "b1", "b2", "a0", "b3", "a1", "b4", "a2", "a3", "a4"]
    );
}

#[test]
fn admissions_follow_the_weights() {
    let mut world = World::new(vec![open("a", 1), open("b", 3)]);
    world.config.aging_cap = 0;
    for i in 0..40 {
        world.add(&format!("a{i:02}"), "a", i);
        world.add(&format!("b{i:02}"), "b", i);
    }
    // Stop when 40 GPUs have been given out: 10 to a and 30 to b.
    let mut order = world.order(0);
    let mut given = 0;
    while given < 40 {
        let e = order.next().unwrap();
        order.on_tried(&e.workload, Some((H100, 1))).unwrap();
        given += 1;
        // At every point the two are within one admission of 1 : 3.
        let (a, b) = (
            order.ledger().in_use(&qid("a"), &H100),
            order.ledger().in_use(&qid("b"), &H100),
        );
        assert!((3 * a).abs_diff(b) <= 3, "after {given}: a {a}, b {b}");
    }
    assert_eq!(order.ledger().in_use(&qid("a"), &H100), 10);
    assert_eq!(order.ledger().in_use(&qid("b"), &H100), 30);
}

#[test]
fn large_workloads_count_for_what_they_take() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.config.aging_cap = 0;
    world.submit(entry("a-big", "a", ("normal", 200), 8, 0));
    world.add("a-small", "a", 1);
    for i in 0..9 {
        world.add(&format!("b{i}"), "b", 10 + i);
    }
    // a's 8 GPUs put it behind b until b has 8 too; at 8 each, a's
    // earlier submission goes first.
    assert_eq!(
        fill(&mut world.order(0)),
        ["a-big", "b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "a-small", "b8"]
    );
}

#[test]
fn an_entry_that_is_not_admitted_changes_nothing() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.config.aging_cap = 0;
    for i in 0..3 {
        world.add(&format!("a{i}"), "a", i);
        world.add(&format!("b{i}"), "b", i);
    }
    let mut order = world.order(0);
    let before = order.ledger().clone();
    let first = order.next().unwrap();
    assert_eq!(first.workload, wid("a0"));
    order.on_tried(&first.workload, None).unwrap();
    assert_eq!(order.ledger(), &before);
    assert_eq!(order.standing(&qid("a")), Some(0));
    // a is still level with b: its next entry is not pushed back.
    assert_eq!(drain(&mut order), ["b0", "a1", "b1", "a2", "b2"]);
}

// ---------------------------------------------------------------------
// Quotas
// ---------------------------------------------------------------------

#[test]
fn admissible_models_are_those_the_quota_and_cohort_allow() {
    // a: 4 H100 guaranteed of 6, 2 B200. b lends 4 more H100s.
    let mut world = World::new(vec![
        queue(
            "a",
            1,
            quota(&[(H100, 4)], &[(H100, 6), (B200, 2)]),
            Some("pool"),
        ),
        h100_queue("b", 1, 4, 8, Some("pool")),
        h100_queue("solo", 1, 2, 8, None),
    ]);
    let mut both = entry("w", "a", ("normal", 200), 2, 0);
    both.demand_models = models(&[H100, B200]);
    world.submit(both);
    world.submit(entry("big", "a", ("normal", 200), 6, 1));
    world.submit(entry("huge", "a", ("normal", 200), 7, 2));
    let mut nothing = entry("nothing", "a", ("normal", 200), 1, 3);
    nothing.demand_models = models(&[]);
    world.submit(nothing);
    world.submit(entry("alone", "solo", ("normal", 200), 3, 4));

    let order = world.order(0);
    let of = |id: &str| {
        let entry = &world.state.pending()[&wid(id)];
        order.admissible_models(entry).cloned().collect::<Vec<_>>()
    };
    // B200s are not guaranteed and a cohort lends none: H100 only.
    assert_eq!(of("w"), [H100]);
    // 6 H100s: 4 of its own and 2 of b's. 7 is over its limit.
    assert_eq!(of("big"), [H100]);
    assert!(of("huge").is_empty());
    assert!(of("nothing").is_empty());
    // A queue in no cohort cannot go beyond its guarantee of 2.
    assert!(of("alone").is_empty());
    assert!(order.cohorts().can_borrow(&qid("solo"), &H100, 2));
}

#[test]
fn an_admission_beyond_the_quota_is_refused_and_not_charged() {
    let mut world = World::new(vec![h100_queue("a", 1, 2, 4, None), open("b", 1)]);
    world.config.aging_cap = 0;
    for i in 0..4 {
        world.add(&format!("a{i}"), "a", i);
    }
    let mut order = world.order(0);
    let refused = |err: AdmissionError| {
        assert!(
            matches!(
                err,
                AdmissionError::Model(ModelError::InvalidQuantity { field: "gpus", .. })
            ),
            "{err:?}"
        );
    };
    // 5 GPUs are over the limit of 4.
    let e = order.next().unwrap();
    refused(order.on_tried(&e.workload, Some((H100, 5))).unwrap_err());
    assert_eq!(order.ledger().in_use(&qid("a"), &H100), 0);
    // The entry counts as tried: reporting on it again is an error.
    assert_eq!(
        order.on_tried(&e.workload, None),
        Err(AdmissionError::UnknownWorkload(e.workload.clone()))
    );
    // 3 are within the limit but beyond the guarantee of 2, and a is in
    // no cohort to borrow from.
    let e = order.next().unwrap();
    refused(order.on_tried(&e.workload, Some((H100, 3))).unwrap_err());
    // A model the queue has no limit for.
    let e = order.next().unwrap();
    refused(order.on_tried(&e.workload, Some((B200, 1))).unwrap_err());
    // 2 are its guarantee.
    let e = order.next().unwrap();
    order.on_tried(&e.workload, Some((H100, 2))).unwrap();
    assert_eq!(order.ledger().in_use(&qid("a"), &H100), 2);
    assert!(order.next().is_none());
}

#[test]
fn a_queue_at_its_limit_admits_no_more_while_others_go_on() {
    let mut world = World::new(vec![h100_queue("a", 1, 3, 3, None), open("b", 1)]);
    world.config.aging_cap = 0;
    world.ledger.charge(&qid("a"), &H100, 1).unwrap();
    for i in 0..5 {
        world.add(&format!("a{i}"), "a", i);
        world.add(&format!("b{i}"), "b", i);
    }
    let mut order = world.order(0);
    let admitted = fill(&mut order);
    // a had 1 and gets 2 more; b gets all 5.
    assert_eq!(admitted, ["b0", "a0", "b1", "a1", "b2", "b3", "b4"]);
    assert_eq!(order.ledger().in_use(&qid("a"), &H100), 3);
    assert!(order.ledger().within_limit(&qid("a"), &H100, 0));
    assert!(!order.ledger().within_limit(&qid("a"), &H100, 1));
}

#[test]
fn a_queue_with_a_limit_and_no_guarantee_needs_a_cohort() {
    // Neither queue is guaranteed anything. `lone` has nobody to borrow
    // from; `member` borrows what `lender` does not use.
    let mut world = World::new(vec![
        h100_queue("lone", 1, 0, 10, None),
        h100_queue("member", 1, 0, 10, Some("pool")),
        h100_queue("lender", 1, 4, 4, Some("pool")),
    ]);
    world.config.aging_cap = 0;
    for i in 0..6 {
        world.add(&format!("lone{i}"), "lone", i);
        world.add(&format!("member{i}"), "member", i);
    }
    let mut order = world.order(0);
    assert_eq!(
        fill(&mut order),
        ["member0", "member1", "member2", "member3"]
    );
    assert_eq!(order.cohorts().borrowed(&qid("member"), &H100), 4);
    assert_eq!(order.cohorts().available("pool", &H100), 0);
}

#[test]
fn a_borrower_may_not_take_what_a_lender_is_waiting_to_use() {
    // `rich` and `poor` are a cohort of 8 + 8 guaranteed. `poor` holds
    // nothing and has had nothing; `rich` holds 4 and has a long
    // history, so `poor` is first in the order.
    let mut world = World::new(vec![
        h100_queue("poor", 1, 8, 16, Some("pool")),
        h100_queue("rich", 1, 8, 16, Some("pool")),
    ]);
    world.config.aging_cap = 0;
    world.ledger.charge(&qid("rich"), &H100, 4).unwrap();
    world.history.charge(&qid("rich"), &H100, 80 * HOUR);
    for i in 0..12 {
        world.add(&format!("poor{i:02}"), "poor", i);
    }
    for i in 0..3 {
        world.add(&format!("rich{i}"), "rich", i);
    }
    let mut order = world.order(0);
    let mut admitted = Vec::new();
    let mut refused = Vec::new();
    while let Some(e) = order.next() {
        let fits = order.admissible_models(e).count() > 0;
        order
            .on_tried(&e.workload, fits.then_some((H100, 1)))
            .unwrap();
        if fits { &mut admitted } else { &mut refused }.push(e.workload.to_string());
    }
    // `poor` takes its own 8. `rich` has 4 of its guarantee unused and 3
    // entries waiting: 3 GPUs are protected, 1 can be borrowed. `poor`
    // borrows it, is refused twice, and then `rich`, whose turn comes
    // only now, takes its 3. Nothing is left for the last of `poor`.
    let poor =
        |range: std::ops::Range<u32>| range.map(|i| format!("poor{i:02}")).collect::<Vec<_>>();
    let mut expected = poor(0..9);
    expected.extend(["rich0", "rich1", "rich2"].map(String::from));
    assert_eq!(admitted, expected);
    assert_eq!(refused, poor(9..12));
    assert_eq!(order.ledger().in_use(&qid("poor"), &H100), 9);
    assert_eq!(order.ledger().in_use(&qid("rich"), &H100), 7);
}

#[test]
fn what_a_lender_cannot_use_can_be_borrowed() {
    let cohort = || {
        vec![
            h100_queue("poor", 1, 8, 16, Some("pool")),
            h100_queue("rich", 1, 8, 16, Some("pool")),
        ]
    };
    // `rich` holds 6 of its 8 and waits with one workload of 4: more
    // than the 2 it has unused, so those 2 are not protected.
    let mut world = World::new(cohort());
    world.config.aging_cap = 0;
    world.ledger.charge(&qid("rich"), &H100, 6).unwrap();
    world.history.charge(&qid("rich"), &H100, 80 * HOUR);
    for i in 0..11 {
        world.add(&format!("poor{i:02}"), "poor", i);
    }
    world.submit(entry("rich-big", "rich", ("normal", 200), 4, 0));
    let mut order = world.order(0);
    let admitted = fill(&mut order);
    // 8 of its own and both of `rich`'s spare GPUs. `rich-big` would
    // have had to borrow 2 itself, and `poor` has none unused.
    assert_eq!(admitted.len(), 10);
    assert!(admitted.iter().all(|id| id.starts_with("poor")));
    assert_eq!(order.cohorts().borrowed(&qid("poor"), &H100), 2);

    // A lender whose entries have all been tried protects nothing more:
    // here `rich` goes first, by priority, takes 1, and `poor` may have
    // the other 7 of its unused guarantee.
    let mut world = World::new(cohort());
    world.config.aging_cap = 0;
    world.submit(entry("rich-high", "rich", ("high", 1_000), 1, 0));
    for i in 0..20 {
        world.add(&format!("poor{i:02}"), "poor", i);
    }
    let mut order = world.order(0);
    assert_eq!(fill(&mut order).len(), 1 + 15);
    assert_eq!(order.cohorts().borrowed(&qid("poor"), &H100), 7);

    // And a lender with nothing waiting at all lends everything.
    let mut world = World::new(cohort());
    for i in 0..20 {
        world.add(&format!("poor{i:02}"), "poor", i);
    }
    let mut order = world.order(0);
    assert_eq!(fill(&mut order).len(), 16);
}

#[test]
fn reporting_a_protected_borrowing_is_refused() {
    let mut world = World::new(vec![
        h100_queue("poor", 1, 2, 16, Some("pool")),
        h100_queue("rich", 1, 8, 16, Some("pool")),
    ]);
    world.config.aging_cap = 0;
    world.history.charge(&qid("rich"), &H100, 80 * HOUR);
    world.submit(entry("poor-big", "poor", ("normal", 200), 6, 0));
    world.submit(entry("poor-small", "poor", ("normal", 200), 3, 1));
    world.submit(entry("rich-a", "rich", ("normal", 200), 4, 0));
    world.submit(entry("rich-b", "rich", ("normal", 200), 2, 1));
    let mut order = world.order(0);
    // `rich` waits for 6 of its 8: 2 can be borrowed. `poor-big` needs
    // 4 beyond its own 2.
    let big = order.next().unwrap();
    assert_eq!(big.workload, wid("poor-big"));
    assert_eq!(order.admissible_models(big).count(), 0);
    let err = order.on_tried(&big.workload, Some((H100, 6))).unwrap_err();
    assert!(
        matches!(
            err,
            AdmissionError::Model(ModelError::InvalidQuantity { field: "gpus", .. })
        ),
        "{err:?}"
    );
    assert_eq!(order.ledger().in_use(&qid("poor"), &H100), 0);
    // `poor-small` needs 1 beyond its own 2, and 2 can be borrowed.
    let small = order.next().unwrap();
    assert_eq!(small.workload, wid("poor-small"));
    assert_eq!(order.admissible_models(small).collect::<Vec<_>>(), [&H100]);
    order.on_tried(&small.workload, Some((H100, 3))).unwrap();
    // The lender's own entries are never refused its guarantee.
    assert_eq!(fill(&mut order), ["rich-a", "rich-b"]);
    assert_eq!(order.ledger().in_use(&qid("rich"), &H100), 6);
}

// ---------------------------------------------------------------------
// The mechanism
// ---------------------------------------------------------------------

#[test]
fn the_order_reports_what_is_left_and_peeks() {
    let mut world = World::new(vec![open("a", 1), open("b", 1)]);
    world.add("a0", "a", 0);
    world.add("b0", "b", 1);
    world.add("a1", "a", 2);
    let mut order = world.order(0);
    assert_eq!((order.remaining(), order.is_empty()), (3, false));
    assert_eq!(order.size_hint(), (3, Some(3)));
    assert_eq!(order.peek().unwrap().workload, wid("a0"));
    // Peeking takes nothing.
    assert_eq!(order.peek().unwrap().workload, wid("a0"));
    let first = order.next().unwrap();
    assert_eq!(first.workload, wid("a0"));
    assert_eq!(order.remaining(), 2);
    order.on_tried(&first.workload, Some((H100, 1))).unwrap();
    // The admission moved b ahead of a's next entry.
    assert_eq!(order.peek().unwrap().workload, wid("b0"));
    // It is an iterator too.
    let rest: Vec<String> = order.by_ref().map(|e| e.workload.to_string()).collect();
    assert_eq!(rest, ["b0", "a1"]);
    assert!(order.is_empty() && order.peek().is_none() && order.next().is_none());

    // An empty state gives an empty order.
    let empty = World::new(vec![open("a", 1)]);
    let mut order = empty.order(0);
    assert!(order.is_empty() && order.next().is_none() && order.held_back().is_empty());
}

#[test]
fn reports_must_name_an_entry_that_was_handed_out() {
    let mut world = World::new(vec![open("a", 1)]);
    world.add("a0", "a", 0);
    world.add("a1", "a", 1);
    let mut order = world.order(0);
    // Not handed out yet; not known at all.
    for id in ["a0", "a1", "nobody"] {
        assert_eq!(
            order.on_tried(&wid(id), None),
            Err(AdmissionError::UnknownWorkload(wid(id)))
        );
    }
    // Entries may be taken in a batch and reported on in any order.
    let (first, second) = (order.next().unwrap(), order.next().unwrap());
    order.on_tried(&second.workload, Some((H100, 1))).unwrap();
    order.on_tried(&first.workload, None).unwrap();
    assert_eq!(
        order.on_tried(&first.workload, None),
        Err(AdmissionError::UnknownWorkload(wid("a0")))
    );
    assert_eq!(order.ledger().in_use(&qid("a"), &H100), 1);
}

#[test]
fn building_and_filling_change_none_of_the_inputs() {
    let mut world = World::new(vec![open("a", 1), open("b", 2)]);
    world.ledger.charge(&qid("a"), &H100, 5).unwrap();
    world.history.charge(&qid("b"), &H100, 1_000_000);
    for i in 0..6 {
        world.add(&format!("a{i}"), "a", i);
        world.add(&format!("b{i}"), "b", i);
    }
    let (state, ledger, history) = (
        world.state.clone(),
        world.ledger.clone(),
        world.history.clone(),
    );
    let first = fill(&mut world.order(0));
    assert_eq!(first.len(), 12);
    assert_eq!(world.state, state);
    assert_eq!(world.ledger, ledger);
    assert_eq!(world.history, history);
    // So a second order built from them fills the same way.
    assert_eq!(fill(&mut world.order(0)), first);
}

#[test]
fn an_entry_of_an_unknown_queue_fails_the_build() {
    let mut world = World::new(vec![open("a", 1)]);
    world.add("a0", "a", 0);
    world.add("lost", "gone", 0);
    let build = |world: &World, ledger: &QuotaLedger| {
        OrderedQueues::build(
            &world.state,
            &priorities(),
            &world.queues,
            ledger,
            &world.history,
            &world.capacity,
            &world.config,
            at(0),
        )
        .map(|_| ())
    };
    assert_eq!(
        build(&world, &world.ledger),
        Err(AdmissionError::UnknownQueue(qid("gone")))
    );
    // A queue the registry has and the ledger does not.
    world.state.withdraw(&wid("lost")).unwrap();
    assert_eq!(build(&world, &world.ledger), Ok(()));
    let other = QuotaLedger::new(&registry(vec![open("b", 1)]));
    assert_eq!(
        build(&world, &other),
        Err(AdmissionError::UnknownQueue(qid("a")))
    );
}
