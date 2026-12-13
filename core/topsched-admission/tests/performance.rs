//! Building and draining the order at scale: exact, and fast.
//!
//! The cluster is the size of the placement benchmark, 20 480 H100s,
//! with 200 queues and 100 000 workloads waiting in them.
//!
//! # What is asserted
//!
//! * **Correctness.** The order that comes out is compared, entry by
//!   entry, with one worked out independently: a plain sort of every
//!   entry by the documented keys when nothing is admitted, and, when
//!   entries are admitted along the way, a search over all queues for
//!   the best entry left at every step. Nothing may be lost or handed
//!   out twice, and the working ledger must hold exactly what was
//!   admitted.
//! * **Speed.** A bound on the median time of a build and of a drain,
//!   as in the placement benchmarks: the median ignores runs that the
//!   operating system interrupted, and the bounds hold in debug builds
//!   with room for slow machines. The measured times are printed, per
//!   call and per entry.
//! * **Scaling.** Ten times the entries may cost little more per entry:
//!   building is O(n log n) and taking an entry O(log q).

mod common;

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{
    at, demand, entry, h100_queue, models, ms, pending, priorities, qid, registry, run, wid,
    workload, Rng, Spec, H100, HOUR, MINUTE,
};
use topsched_admission::fairshare::standing_bp;
use topsched_admission::{
    AdmissionConfig, GpuDemand, OrderedQueues, OrderingPolicy, PendingEntry, PriorityRegistry,
    QueueRegistry, QueueState, QuotaLedger, UsageHistory,
};
use topsched_model::ids::{QueueId, WorkloadId};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};

const GPUS: u32 = 20_480;
const QUEUES: u32 = 200;
const ENTRIES: u32 = 100_000;
/// The time the orders are built at: a day after the first submission.
const NOW: u64 = 24 * HOUR;

/// Timed calls per measurement.
const RUNS: usize = 5;

/// A cluster with `queues` queues and `entries` workloads waiting.
struct World {
    state: QueueState,
    priorities: PriorityRegistry,
    queues: QueueRegistry,
    ledger: QuotaLedger,
    history: UsageHistory,
    capacity: GpuDemand,
    config: AdmissionConfig,
}

fn queue_name(index: u32) -> String {
    format!("q{index:03}")
}

/// Queues with weights 1 to 8 whose quota is the whole cluster, so that
/// quota never decides; random usage and history; entries of three
/// classes, 1 to 8 GPUs, submitted over the last day. Every tenth queue
/// is ordered by least attained service.
fn world(queues: u32, entries: u32, seed: u64) -> World {
    let mut rng = Rng(seed);
    let registry = registry(
        (0..queues)
            .map(|q| h100_queue(&queue_name(q), 1 + q % 8, GPUS, GPUS, None))
            .collect(),
    );
    let config = AdmissionConfig {
        half_life: ms(HOUR),
        aging_step: ms(30 * MINUTE),
        aging_cap: 30,
        queue_policies: (0..queues)
            .step_by(10)
            .map(|q| (qid(&queue_name(q)), OrderingPolicy::LeastAttainedService))
            .collect(),
        ..AdmissionConfig::default()
    };
    let mut ledger = QuotaLedger::new(&registry);
    let mut history = UsageHistory::new(&config, at(NOW));
    for q in 0..queues {
        let id = qid(&queue_name(q));
        // Several queues share each level of usage, so that standings
        // tie and the later keys get to decide.
        ledger.charge(&id, &H100, rng.below(20) * 4).unwrap();
        history.charge(&id, &H100, u64::from(rng.below(10)) * 50 * HOUR);
    }
    let mut state = QueueState::new();
    let classes = [
        ("low", 100),
        ("normal", 200),
        ("normal", 200),
        ("high", 1_000),
    ];
    for i in 0..entries {
        let queue = queue_name(rng.below(queues));
        // Whole minutes, so that submission times tie too.
        let submitted = u64::from(rng.below(24 * 60)) * MINUTE;
        let mut waiting = entry(
            &format!("w{i:06}"),
            &queue,
            rng.pick(&classes),
            1 + rng.below(8),
            submitted,
        );
        if rng.chance(30) {
            waiting.attained_gpu_ms = u64::from(rng.below(5)) * 1_000;
        }
        // Some were requeued and have waited less than their age.
        if rng.chance(10) {
            waiting.pending_since = at(submitted + (NOW - submitted) / 2);
        }
        state.submit(waiting).unwrap();
    }
    World {
        state,
        priorities: priorities(),
        queues: registry,
        ledger,
        history,
        capacity: demand(&[(H100, GPUS)]),
        config,
    }
}

impl World {
    fn order(&self) -> OrderedQueues<'_> {
        OrderedQueues::build(
            &self.state,
            &self.priorities,
            &self.queues,
            &self.ledger,
            &self.history,
            &self.capacity,
            &self.config,
            at(NOW),
        )
        .unwrap()
    }

    fn standing(&self, queue: &QueueId, ledger: &QuotaLedger) -> u64 {
        let weight = self.queues.queue(queue).unwrap().fair_share_weight();
        standing_bp(
            queue,
            &self.history,
            ledger,
            &self.capacity,
            &self.config,
            weight,
        )
    }
}

/// The priority an entry competes with, worked out from the definition
/// and not by calling the crate: the class value plus a point for every
/// step waited, up to the cap and to one below the next class.
fn priority(world: &World, waiting: &PendingEntry) -> i64 {
    let waited = NOW.saturating_sub(waiting.pending_since.as_millis());
    let steps = waited / world.config.aging_step.as_millis();
    let gain = steps.min(u64::from(world.config.aging_cap)) as i64;
    let gap = match waiting.class_value {
        100 => 100,
        200 => 800,
        _ => i64::MAX,
    };
    i64::from(waiting.class_value) + gain.min(gap - 1)
}

/// What an entry is ordered by within its queue, from the definition.
fn policy_key(world: &World, waiting: &PendingEntry) -> (u64, u64) {
    let submitted = waiting.submitted_at.as_millis();
    match world.config.policy_for(&waiting.queue) {
        OrderingPolicy::Fifo => (submitted, 0),
        OrderingPolicy::LeastAttainedService => (waiting.attained_gpu_ms, submitted),
    }
}

/// An entry's place in the order: priority (highest first), its
/// queue's standing, its policy key and its ID.
type Place<'a> = (Reverse<i64>, u64, (u64, u64), &'a WorkloadId);

/// An entry's place within its queue.
type PlaceInQueue<'a> = (Reverse<i64>, (u64, u64), &'a WorkloadId);

/// Runs `work` once to warm up and `RUNS` more times on the clock, and
/// returns the median and mean time of a call.
fn time<T>(mut work: impl FnMut() -> T) -> (Duration, Duration) {
    black_box(work());
    let mut times = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let start = Instant::now();
        black_box(work());
        times.push(start.elapsed());
    }
    times.sort_unstable();
    (
        times[RUNS / 2],
        times.iter().sum::<Duration>() / RUNS as u32,
    )
}

/// Prints a measurement, per call and per entry, and asserts its bound.
#[track_caller]
fn assert_fast(what: &str, (median, mean): (Duration, Duration), entries: u32, limit: Duration) {
    println!(
        "{what}: median {median:?}, mean {mean:?}, {:?} an entry (limit {limit:?})",
        median / entries
    );
    assert!(
        median < limit,
        "{what}: median {median:?} is over the {limit:?} limit"
    );
}

// ---------------------------------------------------------------------
// Building
// ---------------------------------------------------------------------

#[test]
fn building_the_order_is_exact_and_fast() {
    let world = world(QUEUES, ENTRIES, 0xB01D_0001);

    // The oracle: every entry, sorted by the four documented keys.
    let mut expected: Vec<Place<'_>> = world
        .state
        .pending()
        .values()
        .map(|waiting| {
            (
                Reverse(priority(&world, waiting)),
                world.standing(&waiting.queue, &world.ledger),
                policy_key(&world, waiting),
                &waiting.workload,
            )
        })
        .collect();
    expected.sort_unstable();
    // The data really exercises every key: priorities, standings and
    // policy keys all repeat, and all differ.
    let distinct = |key: &dyn Fn(&Place<'_>) -> u128| {
        let mut values: Vec<u128> = expected.iter().map(key).collect();
        values.sort_unstable();
        values.dedup();
        values.len()
    };
    assert!((30..1_000).contains(&distinct(&|k| k.0 .0 as u128)));
    assert!((50..=200).contains(&distinct(&|k| u128::from(k.1))));
    assert!(distinct(&|k| u128::from(k.2 .0) << 64 | u128::from(k.2 .1)) > 1_000);

    let mut order = world.order();
    assert_eq!(order.remaining(), ENTRIES as usize);
    assert!(order.held_back().is_empty());
    for (position, (.., id)) in expected.iter().enumerate() {
        let got = order.next().expect("the order ran out early");
        assert_eq!(&got.workload, *id, "position {position}");
        order.on_tried(&got.workload, None).unwrap();
    }
    assert!(order.next().is_none() && order.is_empty());
    // Admitting nothing charged nothing.
    assert_eq!(order.ledger(), &world.ledger);

    let timing = time(|| world.order().remaining());
    assert_fast(
        "build, 100 000 entries in 200 queues",
        timing,
        ENTRIES,
        LIMIT_BUILD,
    );
}

#[test]
fn draining_without_admissions_is_fast() {
    let world = world(QUEUES, ENTRIES, 0xB01D_0002);
    let order = world.order();
    let timing = time(|| {
        let mut order = order.clone();
        let mut taken = 0u32;
        while let Some(waiting) = order.next() {
            order.on_tried(&waiting.workload, None).unwrap();
            taken += 1;
        }
        assert_eq!(taken, ENTRIES);
        taken
    });
    assert_fast(
        "clone and drain, 100 000 entries, none admitted",
        timing,
        ENTRIES,
        LIMIT_DRAIN,
    );
}

// ---------------------------------------------------------------------
// Draining with admissions
// ---------------------------------------------------------------------

/// The order worked out the slow way: at every step, the best first
/// entry of any queue, with each queue's standing recomputed from a
/// ledger of its own when the queue is admitted to.
struct Oracle<'a> {
    world: &'a World,
    ledger: QuotaLedger,
    /// Per queue: its standing, its entries, best first, and how many
    /// of them are taken.
    lanes: Vec<(&'a QueueId, u64, Vec<PlaceInQueue<'a>>, usize)>,
}

impl<'a> Oracle<'a> {
    fn new(world: &'a World) -> Self {
        let mut by_queue: BTreeMap<&QueueId, Vec<_>> = BTreeMap::new();
        for waiting in world.state.pending().values() {
            by_queue.entry(&waiting.queue).or_default().push((
                Reverse(priority(world, waiting)),
                policy_key(world, waiting),
                &waiting.workload,
            ));
        }
        let lanes = by_queue
            .into_iter()
            .map(|(queue, mut entries)| {
                entries.sort_unstable();
                (queue, world.standing(queue, &world.ledger), entries, 0)
            })
            .collect();
        Self {
            world,
            ledger: world.ledger.clone(),
            lanes,
        }
    }

    /// Takes the best entry left and returns it with its lane.
    fn next(&mut self) -> Option<(&'a WorkloadId, usize)> {
        let best = self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(lane, (_, standing, entries, taken))| {
                let (priority, key, id) = entries.get(*taken)?;
                Some(((*priority, *standing, *key, *id), lane))
            })
            .min()?;
        self.lanes[best.1].3 += 1;
        Some((best.0 .3, best.1))
    }

    fn admit(&mut self, lane: usize, gpus: u32) {
        let queue = self.lanes[lane].0;
        self.ledger.charge(queue, &H100, gpus).unwrap();
        self.lanes[lane].1 = self.world.standing(queue, &self.ledger);
    }
}

#[test]
fn draining_with_admissions_follows_the_order_exactly() {
    // Fewer entries than elsewhere: the oracle looks at every queue for
    // every entry.
    const N: u32 = 20_000;
    let world = world(100, N, 0xD4A1_0001);
    let mut oracle = Oracle::new(&world);
    let mut order = world.order();
    let mut rng = Rng(0xAD01_7000);
    let mut seen = std::collections::BTreeSet::new();
    let (mut admitted, mut gpus_admitted) = (0u32, 0u64);
    for step in 0..N {
        let got = order.next().expect("the order ran out early");
        let (expected, lane) = oracle.next().expect("the oracle ran out early");
        assert_eq!(&got.workload, expected, "step {step}");
        assert!(
            seen.insert(&got.workload),
            "{} was handed out twice",
            got.workload
        );
        // Two in three are admitted, which moves their queue back.
        let admit = rng.chance(66);
        order
            .on_tried(&got.workload, admit.then_some((H100, got.gpus)))
            .unwrap();
        if admit {
            oracle.admit(lane, got.gpus);
            admitted += 1;
            gpus_admitted += u64::from(got.gpus);
        }
        if step % 1_000 == 0 {
            assert_eq!(order.remaining(), (N - step - 1) as usize);
        }
    }
    assert!(order.next().is_none() && oracle.next().is_none());
    assert_eq!(seen.len(), N as usize);
    println!(
        "{N} entries drained against the oracle, {admitted} admitted with {gpus_admitted} GPUs"
    );
    assert!(admitted > N / 2);
    // The working ledger holds what was there and what was admitted,
    // queue by queue.
    assert_eq!(order.ledger(), &oracle.ledger);
    for queue in world.queues.queues() {
        assert_eq!(
            order.standing(queue.id()),
            Some(world.standing(queue.id(), &oracle.ledger))
        );
    }
    // And the admissions really did reorder things: the same drain
    // with nothing admitted hands the entries out in another order.
    let mut plain = world.order();
    let unmoved = seen
        .iter()
        .zip(std::iter::from_fn(|| plain.next()))
        .filter(|(a, b)| **a == &b.workload)
        .count();
    assert!(unmoved < N as usize);
}

#[test]
fn draining_with_admissions_is_fast() {
    let world = world(QUEUES, ENTRIES, 0xD4A1_0002);
    let order = world.order();
    let timing = time(|| {
        let mut order = order.clone();
        let mut gpus = 0u64;
        let mut index = 0u32;
        while let Some(waiting) = order.next() {
            // Two in three admitted, without a generator on the clock.
            let admit = !index.is_multiple_of(3);
            index += 1;
            order
                .on_tried(&waiting.workload, admit.then_some((H100, waiting.gpus)))
                .unwrap();
            gpus += u64::from(if admit { waiting.gpus } else { 0 });
        }
        assert_eq!(index, ENTRIES);
        gpus
    });
    assert_fast(
        "clone and drain, 100 000 entries, two in three admitted",
        timing,
        ENTRIES,
        LIMIT_DRAIN_ADMITTING,
    );
}

#[test]
fn a_cycle_that_fills_the_cluster_and_stops_is_fast() {
    // What a scheduling cycle does: build, admit until the free GPUs
    // are gone, and leave the rest of the 100 000 untouched.
    let world = world(QUEUES, ENTRIES, 0xC1C1_E000);
    let in_use: u32 = world
        .queues
        .queues()
        .iter()
        .map(|queue| world.ledger.in_use(queue.id(), &H100))
        .sum();
    let free = GPUS - in_use;
    let timing = time(|| {
        let mut order = world.order();
        let mut left = free;
        let mut admitted = 0u32;
        while left > 0 {
            let Some(waiting) = order.next() else { break };
            let fits = waiting.gpus <= left && order.admissible_models(waiting).next().is_some();
            order
                .on_tried(&waiting.workload, fits.then_some((H100, waiting.gpus)))
                .unwrap();
            if fits {
                left -= waiting.gpus;
                admitted += 1;
            }
        }
        assert_eq!(left, 0);
        // The cluster was filled from the top of the order.
        assert!(admitted > 2_000 && order.remaining() > 90_000);
        admitted
    });
    assert_fast(
        "one cycle: build and fill the free GPUs",
        timing,
        ENTRIES,
        LIMIT_CYCLE,
    );
}

// ---------------------------------------------------------------------
// Scaling
// ---------------------------------------------------------------------

#[test]
fn cost_per_entry_barely_grows_with_the_number_of_entries() {
    // 10 000 entries against 100 000, in the same 200 queues. Building
    // sorts, so an entry costs a little more among more; taking one
    // costs the same. The bound of 4 is far from the 10 that a build or
    // a drain quadratic in the entries would show.
    let small = world(QUEUES, ENTRIES / 10, 0x5CA1_E001);
    let large = world(QUEUES, ENTRIES, 0x5CA1_E002);
    let per_entry = |world: &World, entries: u32| {
        let (build, _) = time(|| world.order().remaining());
        let order = world.order();
        let (drain, _) = time(|| {
            let mut order = order.clone();
            let mut index = 0u32;
            while let Some(waiting) = order.next() {
                let admit = !index.is_multiple_of(3);
                index += 1;
                order
                    .on_tried(&waiting.workload, admit.then_some((H100, waiting.gpus)))
                    .unwrap();
            }
            index
        });
        (
            build.as_nanos() / u128::from(entries),
            drain.as_nanos() / u128::from(entries),
        )
    };
    let (small_build, small_drain) = per_entry(&small, ENTRIES / 10);
    let (large_build, large_drain) = per_entry(&large, ENTRIES);
    println!(
        "per entry: build {small_build} ns at 10 000 and {large_build} ns at 100 000; \
         drain {small_drain} ns and {large_drain} ns"
    );
    assert!(
        large_build < 4 * small_build.max(1),
        "building does not scale"
    );
    assert!(
        large_drain < 4 * small_drain.max(1),
        "draining does not scale"
    );
}

// ---------------------------------------------------------------------
// The state, the ledger and the history
// ---------------------------------------------------------------------

#[test]
fn the_state_and_the_ledger_keep_up() {
    const N: u32 = 20_000;
    let queues = registry(
        (0..QUEUES)
            .map(|q| h100_queue(&queue_name(q), 1, GPUS, GPUS, None))
            .collect(),
    );
    let mut rng = Rng(0x57A7_E000);
    let entries: Vec<PendingEntry> = (0..N)
        .map(|i| {
            entry(
                &format!("w{i:06}"),
                &queue_name(rng.below(QUEUES)),
                ("normal", 200),
                1 + rng.below(8),
                u64::from(i),
            )
        })
        .collect();

    // Submitting.
    let timing = time(|| {
        let mut state = QueueState::new();
        for waiting in &entries {
            state.submit(waiting.clone()).unwrap();
        }
        state.pending().len()
    });
    assert_fast(
        "submit 20 000 entries (incl. clone)",
        timing,
        N,
        LIMIT_SUBMIT,
    );

    let mut state = QueueState::new();
    for waiting in &entries {
        state.submit(waiting.clone()).unwrap();
    }
    assert_eq!(state.pending().len(), N as usize);
    let indexed: usize = state.queues_with_pending().map(|(_, ids)| ids.len()).sum();
    assert_eq!(indexed, N as usize);

    // A failed attempt on every entry.
    let trail = ReasonTrail::from(vec![Reason::new(ReasonCode::InsufficientCapacity)]);
    let timing = time(|| {
        for waiting in &entries {
            state
                .record_attempt(&waiting.workload, trail.clone(), at(1))
                .unwrap();
        }
    });
    assert_fast(
        "record an attempt on 20 000 entries",
        timing,
        N,
        LIMIT_ATTEMPTS,
    );
    assert_eq!(state.pending()[&wid("w000000")].attempts, RUNS as u32 + 1);

    // Starting and finishing every one, with the ledger kept alongside.
    let mut ledger = QuotaLedger::new(&queues);
    let pristine = state.clone();
    let timing = time(|| {
        let mut state = pristine.clone();
        let mut ledger = QuotaLedger::new(&queues);
        for waiting in &entries {
            state.start(&waiting.workload, run(waiting, 10)).unwrap();
            ledger.charge(&waiting.queue, &H100, waiting.gpus).unwrap();
        }
        assert!(state.pending().is_empty());
        for waiting in &entries {
            let done = state.finish(&waiting.workload, at(20)).unwrap();
            ledger
                .release(&done.entry.queue, &done.entry.model, done.entry.gpus)
                .unwrap();
        }
        assert!(state.running().is_empty());
        ledger
    });
    assert_fast(
        "start, charge, finish and release 20 000 (incl. clone)",
        timing,
        N,
        LIMIT_LIFECYCLE,
    );

    // Rebuilding the ledger from 20 000 running workloads gives what
    // charging one by one gave.
    for waiting in &entries {
        state.start(&waiting.workload, run(waiting, 10)).unwrap();
        ledger.charge(&waiting.queue, &H100, waiting.gpus).unwrap();
    }
    let timing = time(|| {
        let mut recounted = QuotaLedger::new(&queues);
        recounted.rebuild(&state).unwrap();
        assert_eq!(recounted, ledger);
        recounted
    });
    assert_fast(
        "rebuild the ledger from 20 000 running",
        timing,
        N,
        LIMIT_REBUILD,
    );
    let total: u64 = entries.iter().map(|e| u64::from(e.gpus)).sum();
    let charged: u64 = queues
        .queues()
        .iter()
        .map(|queue| u64::from(ledger.in_use(queue.id(), &H100)))
        .sum();
    assert_eq!(charged, total);
}

#[test]
fn entries_are_made_from_workloads_fast() {
    const N: u32 = 10_000;
    let queues = registry(vec![h100_queue("a", 1, GPUS, GPUS, None)]);
    let cluster = models(&[H100, common::B200]);
    let priorities = priorities();
    let workloads: Vec<_> = (0..N)
        .map(|i| {
            let spec = Spec {
                gpus: 1 + i % 8,
                submitted_ms: u64::from(i),
                ..Spec::default()
            };
            workload(&format!("w{i:05}"), &spec)
        })
        .collect();
    let timing = time(|| {
        let mut gpus = 0u64;
        for workload in &workloads {
            let waiting =
                PendingEntry::from_workload(workload, &priorities, &queues, &cluster).unwrap();
            gpus += u64::from(waiting.gpus);
        }
        gpus
    });
    assert_fast(
        "PendingEntry::from_workload × 10 000",
        timing,
        N,
        LIMIT_FROM_WORKLOAD,
    );
    assert_eq!(pending("w", &Spec::default(), &queues).gpus, 1);
}

#[test]
fn the_history_advances_fast() {
    // 200 queues with use of two models, advanced a cycle at a time for
    // a simulated day: 2 880 calls.
    let config = AdmissionConfig {
        half_life: ms(HOUR),
        ..AdmissionConfig::default()
    };
    let mut seeded = UsageHistory::new(&config, at(0));
    for q in 0..QUEUES {
        let id = qid(&queue_name(q));
        seeded.charge(&id, &H100, 1 << 50);
        seeded.charge(&id, &common::B200, 1 << 45);
    }
    let timing = time(|| {
        let mut history = seeded.clone();
        for cycle in 1..=2_880u64 {
            history.advance(at(cycle * 30_000));
        }
        // 24 half-lives.
        let left = history.decayed(&qid("q000"), &H100);
        assert!(left.abs_diff(1 << 26) < 1 << 12, "{left}");
        left
    });
    assert_fast(
        "advance 200 queues × 2 models through 2 880 cycles",
        timing,
        2_880,
        LIMIT_HISTORY,
    );
}

// The bounds. Each is about ten times the slowest median seen in a debug
// build on the development machine, given in the comment with the slowest
// release figure after it: wide enough for a slow or busy machine, tight
// enough to catch code that has become an order of magnitude slower. The
// machine was not quiet: release medians varied threefold between runs.

/// `OrderedQueues::build` over 100 000 entries. 280 ms; 100 ms.
const LIMIT_BUILD: Duration = Duration::from_millis(2_500);
/// Cloning the order and taking every entry, none admitted. 365 ms; 112 ms.
const LIMIT_DRAIN: Duration = Duration::from_millis(3_500);
/// The same with two in three admitted. 1.05 s; 380 ms.
const LIMIT_DRAIN_ADMITTING: Duration = Duration::from_secs(10);
/// One cycle: a build and about 2 500 admissions. 430 ms; 97 ms.
const LIMIT_CYCLE: Duration = Duration::from_millis(4_000);
/// Cloning and submitting 20 000 entries. 300 ms; 95 ms.
const LIMIT_SUBMIT: Duration = Duration::from_millis(3_000);
/// Recording an attempt on 20 000 entries. 44 ms; 15 ms.
const LIMIT_ATTEMPTS: Duration = Duration::from_millis(450);
/// Starting and finishing 20 000 workloads, ledger included, on a clone
/// of the state. 490 ms; 141 ms.
const LIMIT_LIFECYCLE: Duration = Duration::from_secs(5);
/// `QuotaLedger::rebuild` from 20 000 running workloads. 32 ms; 7 ms.
const LIMIT_REBUILD: Duration = Duration::from_millis(350);
/// `PendingEntry::from_workload` 10 000 times. 28 ms; 6 ms.
const LIMIT_FROM_WORKLOAD: Duration = Duration::from_millis(250);
/// 2 880 advances of a history of 400 entries. 188 ms; 6 ms.
const LIMIT_HISTORY: Duration = Duration::from_millis(1_800);
