//! The planners on the 20 480-GPU benchmark: exact, and fast.
//!
//! The cluster is the HGX SuperPOD of the placement benchmarks: 80
//! units of 32 nodes of 8 H100s. Every node runs one workload of 8
//! GPUs, 2 560 in all: node `n` runs `job<n>`, of class `low`, started
//! at time zero and expected to end `n + 1` minutes later.
//!
//! # What is asserted
//!
//! * **Correctness.** Where and when a reservation is planned, whom a
//!   preemption stops and what an admission cycle decides are compared
//!   with values worked out from that layout.
//! * **Speed.** A bound on the median time of a call, as in the other
//!   benchmarks: the median ignores calls that the operating system
//!   interrupted, and the bounds hold in debug builds with room for
//!   slow machines. The measured times are printed.

mod common;

use std::hint::black_box;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use common::cluster::{start_with, Cluster};
use common::{at, demand, entry, h100_queue, ms, priorities, registry, wid, H100, HOUR, MINUTE};
use topsched_admission::admit::{admit_cycle, AdmissionDecision};
use topsched_admission::backfill::BackfillAdvisor;
use topsched_admission::preemption::{PreemptionOutcome, PreemptionPlanner};
use topsched_admission::reservation::{ReservationAction, ReservationPlanner};
use topsched_admission::{
    AdmissionConfig, CohortView, OrderedQueues, PendingEntry, QueueRegistry, QueueState,
    QuotaLedger, UsageHistory,
};
use topsched_index::ClusterSnapshot;
use topsched_model::topology::TopologyLevel;

const GPUS: u32 = 20_480;
const NODES: u32 = 2_560;
const SLIP: u64 = 10 * MINUTE;

/// Timed calls per measurement.
const RUNS: usize = 7;

/// The full cluster, built once for the whole test binary.
struct Bench {
    cluster: Cluster,
    snapshot: ClusterSnapshot,
    queues: QueueRegistry,
    state: QueueState,
    ledger: QuotaLedger,
    config: AdmissionConfig,
}

fn bench() -> &'static Bench {
    static BENCH: OnceLock<Bench> = OnceLock::new();
    BENCH.get_or_init(|| {
        let mut cluster = Cluster::hgx(80, 32);
        assert_eq!(cluster.topology.gpu_count(), GPUS as usize);
        let queues = registry(vec![h100_queue("a", 1, GPUS, GPUS, None)]);
        let mut state = QueueState::new();
        let mut ledger = QuotaLedger::new(&queues);
        for node in 0..NODES {
            let mut job = entry(&format!("job{node:04}"), "a", ("low", 100), 8, 0);
            job.expected_runtime = Some(ms(u64::from(node + 1) * MINUTE));
            let gpus: Vec<u32> = (node * 8..node * 8 + 8).collect();
            start_with(
                &mut cluster,
                &mut state,
                &mut ledger,
                &job,
                &gpus,
                0,
                0,
                |_| {},
            );
        }
        Bench {
            snapshot: cluster.snapshot(),
            cluster,
            queues,
            state,
            ledger,
            config: AdmissionConfig::default(),
        }
    })
}

/// Runs `work` once to warm up and `RUNS` more times on the clock,
/// checking every result, and returns the median and mean time of a
/// call.
fn time<T>(mut work: impl FnMut() -> T, check: impl Fn(T)) -> (Duration, Duration) {
    check(work());
    let mut times = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let start = Instant::now();
        let out = black_box(work());
        times.push(start.elapsed());
        check(out);
    }
    times.sort_unstable();
    (
        times[RUNS / 2],
        times.iter().sum::<Duration>() / RUNS as u32,
    )
}

/// Prints a measurement and asserts its bound.
#[track_caller]
fn assert_fast(what: &str, (median, mean): (Duration, Duration), limit: Duration) {
    println!("{what}: median {median:?}, mean {mean:?} (limit {limit:?})");
    assert!(
        median < limit,
        "{what}: median {median:?} is over the {limit:?} limit"
    );
}

fn large(id: &str, class: (&str, i32), gpus: u32) -> PendingEntry {
    entry(id, "a", class, gpus, 0)
}

// ---------------------------------------------------------------------
// Reservations
// ---------------------------------------------------------------------

#[test]
fn planning_a_reservation_is_exact_and_fast() {
    let b = bench();
    let leaves = b.cluster.leaves();
    let root = b.cluster.root();
    let plan = |waiting: &PendingEntry, existing: &[topsched_model::reservation::Reservation]| {
        ReservationPlanner::plan(
            waiting,
            &H100,
            8,
            &b.snapshot,
            &b.state,
            existing,
            &b.config,
            at(0),
        )
    };
    let facts = |action: ReservationAction| match action {
        ReservationAction::Create(new) => {
            let claim = new.claims()[0];
            (
                claim.domain(),
                claim.gpus(),
                new.expected_start().as_millis(),
                new.expires_at().as_millis(),
            )
        }
        other => panic!("expected a new reservation, got {other:?}"),
    };

    // 32 nodes: unit 0's nodes 0–31 are all free after 32 minutes. So
    // are 32 nodes of the site; the unit is the narrower.
    let waiting = large("big", ("normal", 200), 256);
    let timing = time(
        || plan(&waiting, &[]),
        |action| {
            assert_eq!(
                facts(action),
                (leaves[0], 256, 32 * MINUTE, 32 * MINUTE + SLIP)
            )
        },
    );
    assert_fast(
        "plan a reservation, 2 560 running workloads",
        timing,
        LIMIT_RESERVATION,
    );
    // 64 nodes are more than a unit: the site, after 64 minutes. The
    // whole cluster: when the last node is free.
    assert_eq!(
        facts(plan(&large("big", ("normal", 200), 512), &[])),
        (root, 512, 64 * MINUTE, 64 * MINUTE + SLIP)
    );
    assert_eq!(
        facts(plan(&large("big", ("normal", 200), GPUS), &[])).2,
        u64::from(NODES) * MINUTE
    );

    // Beside 100 reservations of other workloads: 8 GPUs held in each
    // of units 1 to 50, and 50 claims of 4 on the site, 600 GPUs in
    // all. Unit 0 has its 32 nodes at 32 minutes as before; the site
    // has 256 beyond the 600 when 107 nodes are free.
    let mut held = b.cluster.clone();
    for index in 0..50usize {
        held.reserve(
            &format!("r-unit-{index}"),
            &format!("other-{index}"),
            leaves[index + 1],
            8,
            (0, 9 * HOUR, 99 * HOUR),
        );
        held.reserve(
            &format!("r-site-{index}"),
            &format!("another-{index}"),
            root,
            4,
            (0, 9 * HOUR, 99 * HOUR),
        );
    }
    let timing = time(
        || plan(&waiting, &held.reservations),
        |action| {
            assert_eq!(
                facts(action),
                (leaves[0], 256, 107 * MINUTE, 107 * MINUTE + SLIP)
            )
        },
    );
    assert_fast(
        "plan a reservation beside 100 others",
        timing,
        LIMIT_RESERVATION,
    );

    // With a reservation of its own that stands, the plan is made
    // twice over: once afresh, once against its seniors.
    held.reserve(
        "r-big",
        "big",
        leaves[0],
        256,
        (0, 100 * MINUTE, 110 * MINUTE),
    );
    let timing = time(
        || plan(&waiting, &held.reservations),
        |action| assert_eq!(action, ReservationAction::Keep("r-big".parse().unwrap())),
    );
    assert_fast("keep a reservation that stands", timing, LIMIT_KEEP);
}

#[test]
fn backfill_advice_is_exact_and_fast() {
    let b = bench();
    let leaves = b.cluster.leaves();
    // 1 000 reservations: number `i` holds 8 GPUs of unit `i % 80` and
    // is expected to start after `i + 1` minutes.
    let mut held = b.cluster.clone();
    for index in 0..1_000u32 {
        let start = u64::from(index + 1) * MINUTE;
        held.reserve(
            &format!("r-{index:04}"),
            &format!("other-{index}"),
            leaves[(index % 80) as usize],
            8,
            (0, start, start + HOUR),
        );
    }
    let reservations = &held.reservations;
    // A job of 100 minutes is gone before the reservations that start
    // at minute 100 or later: numbers 99 to 999.
    let mut job = entry("job", "a", ("normal", 200), 4, 0);
    job.expected_runtime = Some(ms(100 * MINUTE));
    let timing = time(
        || BackfillAdvisor::grant(&job, reservations, &b.snapshot, at(0)),
        |grant| {
            assert_eq!(grant.ignore_reservations.len(), 901);
            assert_eq!(grant.ignore_reservations[0].as_str(), "r-0099");
            assert_eq!(grant.must_finish_by, Some(at(100 * MINUTE)));
        },
    );
    assert_fast("backfill grant, 1 000 reservations", timing, LIMIT_GRANT);

    // One window per unit, free until its earliest reservation starts:
    // unit `u` until minute `u + 1`. Nothing is free anywhere.
    let timing = time(
        || BackfillAdvisor::windows(reservations, &b.snapshot, at(0)),
        |windows| {
            assert_eq!(windows.len(), 80);
            for (unit, window) in windows.iter().enumerate() {
                assert_eq!(window.domain, leaves[unit]);
                assert_eq!(window.free_until, at((unit as u64 + 1) * MINUTE));
                assert_eq!(window.gpus, 0);
            }
        },
    );
    assert_fast(
        "backfill windows, 1 000 reservations",
        timing,
        LIMIT_WINDOWS,
    );
}

// ---------------------------------------------------------------------
// Preemption
// ---------------------------------------------------------------------

#[test]
fn planning_a_preemption_is_exact_and_fast() {
    let b = bench();
    let classes = priorities();
    let cohorts = CohortView::new(&b.queues, &b.ledger);
    let plan = |waiting: &PendingEntry, config: &AdmissionConfig| {
        PreemptionPlanner::plan(
            waiting,
            &H100,
            8,
            &b.snapshot,
            &b.state,
            &b.ledger,
            &cohorts,
            &classes,
            config,
            at(HOUR),
        )
    };
    // A `high` workload wants 32 nodes. Every running workload is `low`
    // and has lost the same hour of work, so the victims are the first
    // 32 by ID, which fill unit 0: the narrowest domain that 32
    // victims make room in.
    let waiting = large("urgent", ("high", 1_000), 256);
    let timing = time(
        || plan(&waiting, &b.config),
        |outcome| {
            let PreemptionOutcome::Plan(plan) = outcome else {
                panic!("a plan is possible");
            };
            assert_eq!(
                (plan.domain, plan.level),
                (b.cluster.leaves()[0], TopologyLevel::Leaf)
            );
            assert_eq!(plan.victims.len(), 32);
            for (node, victim) in plan.victims.iter().enumerate() {
                assert_eq!(victim.workload, wid(&format!("job{node:04}")));
            }
            assert_eq!(plan.lost_gpu_ms, 32 * 8 * HOUR);
        },
    );
    assert_fast(
        "plan a preemption, 2 560 running workloads",
        timing,
        LIMIT_PREEMPTION,
    );
    // 33 nodes would take 33 victims: one more than a plan may stop.
    let outcome = plan(&large("urgent", ("high", 1_000), 264), &b.config);
    assert!(matches!(outcome, PreemptionOutcome::NotPossible(_)));
    // Allowed 64, the site makes room for 64 nodes with 64 victims.
    let generous = AdmissionConfig {
        max_preemption_victims: 64,
        ..AdmissionConfig::default()
    };
    let PreemptionOutcome::Plan(wide) = plan(&large("urgent", ("high", 1_000), 512), &generous)
    else {
        panic!("a plan is possible");
    };
    assert_eq!((wide.domain, wide.victims.len()), (b.cluster.root(), 64));
    // A workload that may stop nobody is told so, as fast.
    let timing = time(
        || plan(&large("meek", ("low", 100), 256), &b.config),
        |outcome| assert!(matches!(outcome, PreemptionOutcome::NotPossible(_))),
    );
    assert_fast("find that nobody may be stopped", timing, LIMIT_PREEMPTION);
}

// ---------------------------------------------------------------------
// The admission cycle
// ---------------------------------------------------------------------

#[test]
fn an_admission_cycle_is_exact_and_fast() {
    // The cluster with units 0 to 9 empty: 2 560 GPUs free, and 20
    // reservations of 64 GPUs for other workloads, 1 280 in all. 10 000
    // workloads of 1 to 8 GPUs wait.
    let b = bench();
    let mut cluster = b.cluster.clone();
    let mut state = b.state.clone();
    let mut ledger = b.ledger.clone();
    for node in 0..320 {
        let id = wid(&format!("job{node:04}"));
        let done = state.finish(&id, at(0)).unwrap().entry;
        ledger.release(&done.queue, &done.model, done.gpus).unwrap();
        cluster.release(&id);
    }
    for index in 0..20 {
        cluster.reserve(
            &format!("r-{index}"),
            &format!("other-{index}"),
            cluster.root(),
            64,
            (0, 9 * HOUR, 99 * HOUR),
        );
    }
    let mut wanted = 0u32;
    for index in 0..10_000u32 {
        let gpus = 1 + index % 8;
        wanted += gpus;
        state
            .submit(entry(
                &format!("w{index:05}"),
                "a",
                ("normal", 200),
                gpus,
                u64::from(index),
            ))
            .unwrap();
    }
    assert!(wanted > 2_560);
    let snapshot = cluster.snapshot();
    let config = AdmissionConfig::default();
    let history = UsageHistory::new(&config, at(0));
    let capacity = demand(&[(H100, GPUS)]);
    let classes = priorities();

    let timing = time(
        || {
            let mut order = OrderedQueues::build(
                &state,
                &classes,
                &b.queues,
                &ledger,
                &history,
                &capacity,
                &config,
                at(0),
            )
            .unwrap();
            admit_cycle(&mut order, &b.queues, &snapshot, at(0), u32::MAX)
        },
        |decisions| {
            // Every entry was decided, in submission order.
            assert_eq!(decisions.len(), 10_000);
            assert!(decisions.windows(2).all(|pair| pair[0].0 < pair[1].0));
            // 1 280 GPUs are free and not held for others. Workloads
            // are admitted in order while they fit. The sizes run 1, 2,
            // …, 8 and repeat, 36 GPUs a round: 35 rounds make 1 260,
            // and 1 to 5 of the next make 1 275. The 6 that follows is
            // the first that does not fit; the 5 GPUs left go to the
            // small workloads further down the order.
            let admitted: u32 = decisions
                .iter()
                .zip(0u32..)
                .filter(|((_, decision), _)| decision.is_admit())
                .map(|(_, index)| 1 + index % 8)
                .sum();
            assert_eq!(admitted, 1_280);
            let first_blocked = decisions
                .iter()
                .position(|(_, decision)| !decision.is_admit())
                .unwrap();
            assert_eq!(first_blocked, 35 * 8 + 5);
            assert!(matches!(
                decisions[first_blocked].1,
                AdmissionDecision::Blocked { .. }
            ));
        },
    );
    assert_fast(
        "build the order and decide 10 000 workloads",
        timing,
        LIMIT_CYCLE,
    );
}

// The bounds. Each is about ten times the slowest median seen in a debug
// build on the development machine, given in the comment with the release
// figure after it: wide enough for a slow or busy machine, tight enough
// to catch code that has become an order of magnitude slower. The
// machine was not quiet: release medians varied twofold between runs,
// and the slower is given.

/// `ReservationPlanner::plan` for a new reservation. 42 ms; 8 ms.
const LIMIT_RESERVATION: Duration = Duration::from_millis(400);
/// `ReservationPlanner::plan` that keeps a reservation. 45 ms; 17 ms.
const LIMIT_KEEP: Duration = Duration::from_millis(450);
/// `BackfillAdvisor::grant` against 1 000 reservations. 0.9 ms; 0.15 ms.
const LIMIT_GRANT: Duration = Duration::from_millis(10);
/// `BackfillAdvisor::windows` over 1 000 reservations. 2.3 ms; 0.07 ms.
const LIMIT_WINDOWS: Duration = Duration::from_millis(25);
/// `PreemptionPlanner::plan`. 60 ms; 19 ms.
const LIMIT_PREEMPTION: Duration = Duration::from_millis(600);
/// `OrderedQueues::build` and `admit_cycle` over 10 000 entries. 400 ms; 44 ms.
const LIMIT_CYCLE: Duration = Duration::from_millis(4_000);
