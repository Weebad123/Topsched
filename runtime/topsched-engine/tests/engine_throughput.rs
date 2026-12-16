//! How much the whole engine gets through on the 20,480-GPU benchmark
//! cluster: 80 scalable units of 32 HGX nodes of eight H100s.
//!
//! Everything goes the way it goes in production: workloads are handed
//! in through the engine's submission, signals through its inbox, and
//! each [`EngineCore::step`] takes in the watch, runs the scheduler,
//! commits every unit as a fenced transaction and sends the notices.
//! What is timed is the step.
//!
//! Measured, and bounded:
//!
//! * **fill**: an empty cluster is filled to 95 %, 64 workloads a
//!   round;
//! * **steady churn**: every round 16 workloads finish, 16 are
//!   released and 16 of the same mix arrive, on the filled cluster;
//! * **blocked**: 255 workloads wait on the full cluster, and every
//!   cycle writes down an attempt for each;
//! * **burst**: 256 workloads arrive at once on the full cluster;
//! * **commit alone**: units committed per second of commit time;
//! * **intake**: submissions and signals per second.
//!
//! The bounds are for release builds, which is how the engine runs:
//! `cargo test --release -p topsched-engine --test engine_throughput`.
//! In a debug build the tests are ignored.
//!
//! # What is asserted
//!
//! Medians and totals over many rounds, as in the other benchmarks of
//! the workspace: a wall-clock measurement on a machine with other
//! work is interrupted for whole time slices, and a median ignores the
//! rounds that were.

mod common;

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use common::*;
use topsched_engine::lifecycle_driver::SignalInbox;
use topsched_engine::telemetry::EngineMetrics;
use topsched_engine::topsched_core::prelude::*;
use topsched_engine::topsched_store::KvStore;

const GPUS: u32 = 20_480;

/// Limits are about ten times off the worst measured in a release
/// build on the development machine: 4 cores, shared with other work
/// at a load average between 15 and 26 for the slower end of each
/// range. The limits hold on a loaded or slower machine and still
/// catch an engine that has become an order of magnitude slower:
///
/// | What | Measured |
/// | --- | --- |
/// | fill: workloads placed per second of engine time | 205-450 |
/// | fill: GPUs placed per second of engine time | 6,900-15,200 |
/// | steady: one step, cycle and commit | 45-90 ms |
/// | steady: units committed per second of engine time | 560-1,820 |
/// | blocked: one step, 255 units | 29-54 ms |
/// | burst: one step, 511 units | 210-390 ms |
/// | commit alone: units per second of commit time | 4,700-10,800 |
/// | a step with nothing to do | 0.2-0.4 µs |
/// | submissions per second | 43,000-69,000 |
/// | signals pushed and drained per second | 210,000-1,360,000 |
const FILL_WORKLOADS_PER_SECOND: f64 = 20.0;
const FILL_GPUS_PER_SECOND: f64 = 700.0;
const STEADY_STEP_LIMIT: Duration = Duration::from_millis(1_000);
const STEADY_UNITS_PER_SECOND: f64 = 50.0;
const BLOCKED_STEP_LIMIT: Duration = Duration::from_millis(1_000);
const BURST_STEP_LIMIT: Duration = Duration::from_millis(6_000);
const COMMIT_UNITS_PER_SECOND: f64 = 400.0;
const IDLE_STEP_LIMIT: Duration = Duration::from_micros(50);
const SUBMISSIONS_PER_SECOND: f64 = 3_000.0;
const SIGNALS_PER_SECOND: f64 = 20_000.0;

fn median(samples: &[Duration]) -> Duration {
    let mut sorted = samples.to_vec();
    sorted.sort();
    sorted[sorted.len() / 2]
}

fn per_second(count: usize, time: Duration) -> f64 {
    count as f64 / time.as_secs_f64()
}

/// What a run of rounds added up to.
#[derive(Default)]
struct Run {
    steps: Vec<Duration>,
    engine: Duration,
    cycles: usize,
    units: usize,
    commit: Duration,
    committed_in_commit: usize,
}

impl Run {
    fn add(&mut self, node: &Node, took: Duration, ran: bool, units: usize) {
        self.engine += took;
        if ran {
            self.steps.push(took);
            self.cycles += 1;
            self.units += units;
            let last = node.core.status().last_cycle.unwrap();
            self.commit += Duration::from_micros(last.commit_us);
            self.committed_in_commit += last.units_committed;
        }
    }
}

/// One round: the world's signals, a timed step 100 ms on, and a
/// second, timed too, in which the mirror takes in what was committed.
fn round(world: &mut World, node: &mut Node, extra: Vec<Signal>, run: &mut Run) -> usize {
    for signal in progress_of(node.core.mirror()).into_iter().chain(extra) {
        node.core.inbox().push(signal).unwrap();
    }
    world.now += 100;
    let start = Instant::now();
    let report = node.step(world.now);
    let took = start.elapsed();
    assert_eq!(report.conflict, None, "{report:?}");
    run.add(node, took, report.ran_cycle, report.units_committed);
    let start = Instant::now();
    assert!(!node.step(world.now).ran_cycle);
    run.engine += start.elapsed();
    report.units_committed
}

fn held(node: &Node) -> u32 {
    GPUS - node.core.status().free_gpus
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "throughput bounds are for release builds: cargo test --release"
)]
fn the_engine_gets_through_the_20480_gpu_cluster_fast() {
    let mut world = World::new(80, 32);
    let mut node = world.node("node-a");
    assert_eq!(node.core.mirror().topology.gpu_count(), GPUS as usize);
    node.step(world.now);
    assert!(node.leads());

    // Fill: 64 workloads a round, until 95 % of the cluster is held.
    // Whatever does not fit is withdrawn: the cluster is to be filled,
    // not queued for.
    let mut fill = Run::default();
    let target = GPUS / 100 * 95;
    let mut rounds = 0;
    while held(&node) < target {
        world.submit(64, "normal", 256);
        round(&mut world, &mut node, Vec::new(), &mut fill);
        let waiting: Vec<Signal> = node
            .core
            .mirror()
            .queues
            .pending()
            .keys()
            .map(|workload| Signal::Withdraw {
                workload: workload.clone(),
            })
            .collect();
        round(&mut world, &mut node, waiting, &mut fill);
        rounds += 1;
        assert!(rounds < 200, "the cluster does not fill");
    }
    for _ in 0..4 {
        round(&mut world, &mut node, Vec::new(), &mut fill);
    }
    let placed = node.core.status().running;
    let gpus_held = held(&node);
    assert!(placed >= 300, "{placed} workloads run");
    assert_eq!(
        running_of(node.core.mirror()).len(),
        placed,
        "all of them run"
    );
    assert!(node.core.mirror().queues.pending().is_empty());

    // Steady churn on the full cluster.
    let mut steady = Run::default();
    let mut finished = 0;
    for _ in 0..60 {
        let finishing: Vec<Signal> = {
            let mut running = running_of(node.core.mirror());
            for index in (1..running.len()).rev() {
                running.swap(index, world.rng.below(index as u32 + 1) as usize);
            }
            running
                .into_iter()
                .take(16)
                .map(|workload| Signal::JobFinished { workload })
                .collect()
        };
        finished += finishing.len();
        world.submit(16, "normal", 256);
        round(&mut world, &mut node, finishing, &mut steady);
    }
    assert!(
        steady.units >= 60 * 40,
        "{} units in the steady rounds",
        steady.units
    );
    let revision = world.store.current_revision();

    // A step with nothing to do: the mirror is current, no cycle is
    // due.
    let idle: Vec<Duration> = (0..2_000)
        .map(|_| {
            let start = Instant::now();
            let report = node.step(world.now);
            let took = start.elapsed();
            assert!(!report.ran_cycle);
            took
        })
        .collect();
    assert_eq!(world.store.current_revision(), revision);

    // Blocked: 255 workloads that cannot be placed wait, and are tried
    // every cycle.
    let mut blocked = Run::default();
    for _ in 0..6 {
        round(&mut world, &mut node, Vec::new(), &mut blocked);
    }
    let withdraw: Vec<Signal> = node
        .core
        .mirror()
        .queues
        .pending()
        .keys()
        .map(|workload| Signal::Withdraw {
            workload: workload.clone(),
        })
        .collect();
    round(&mut world, &mut node, withdraw, &mut blocked);
    let mut blocked = Run::default();
    for index in 0..255 {
        world.submit_spec(spec(
            &format!("blocked-{index}"),
            ["a", "b"][index % 2],
            "normal",
            WorkloadKind::Training,
            // The whole cluster, or nearly: they wait.
            [GPUS, GPUS - 480][index % 2],
            1,
            world.now,
        ));
    }
    for _ in 0..12 {
        // Nothing changes that would start a cycle: they come at the
        // interval.
        world.now += 900;
        let units = round(&mut world, &mut node, Vec::new(), &mut blocked);
        assert!(units >= 200, "{units} units for 255 waiting workloads");
    }
    assert!(node.core.mirror().queues.pending().len() >= 250);

    // Burst: 256 more arrive at once.
    world.submit(256, "normal", 64);
    let mut burst = Run::default();
    let units = round(&mut world, &mut node, Vec::new(), &mut burst);
    assert!(units >= 256, "{units} units in the burst");

    // What all of that left is sound, and is what the engine's mirror
    // shows.
    assert_eq!(node.core.mirror_reloads(), 0);
    assert_same_as_fresh_load(node.core.mirror(), &world.store);
    assert_store_sound(&world);
    let text = node.core.metrics().encode_text();
    assert!(text.contains("topsched_unit_conflicts_total 0\n"), "{text}");

    let fill_workloads = per_second(placed, fill.engine);
    let fill_gpus = per_second(gpus_held as usize, fill.engine);
    let steady_units = per_second(steady.units, steady.engine);
    let commit_units = per_second(
        fill.committed_in_commit + steady.committed_in_commit + blocked.committed_in_commit,
        fill.commit + steady.commit + blocked.commit,
    );
    println!(
        "engine on the 20,480-GPU cluster, release build, store at revision {}:\n  \
         fill:    {placed} workloads on {gpus_held} GPUs in {:?} of engine time over {} cycles: \
         {fill_workloads:.0} workloads/s, {fill_gpus:.0} GPUs/s\n  \
         steady:  {} cycles, {finished} finished and replaced, {} units: step median {:?}, \
         {steady_units:.0} units/s\n  \
         blocked: {} cycles of {} units each: step median {:?}\n  \
         burst:   {units} units in one step of {:?}\n  \
         commit:  {commit_units:.0} units/s of commit time\n  \
         idle:    step median {:?}",
        world.store.current_revision().get(),
        fill.engine,
        fill.cycles,
        steady.cycles,
        steady.units,
        median(&steady.steps),
        blocked.cycles,
        blocked.units / blocked.cycles,
        median(&blocked.steps),
        burst.steps[0],
        median(&idle),
    );

    assert!(
        fill_workloads >= FILL_WORKLOADS_PER_SECOND,
        "filling placed {fill_workloads:.0} workloads a second"
    );
    assert!(
        fill_gpus >= FILL_GPUS_PER_SECOND,
        "filling placed {fill_gpus:.0} GPUs a second"
    );
    assert!(
        median(&steady.steps) < STEADY_STEP_LIMIT,
        "a steady step took {:?}",
        median(&steady.steps)
    );
    assert!(
        steady_units >= STEADY_UNITS_PER_SECOND,
        "steady churn committed {steady_units:.0} units a second"
    );
    assert!(
        median(&blocked.steps) < BLOCKED_STEP_LIMIT,
        "a blocked step took {:?}",
        median(&blocked.steps)
    );
    assert!(
        burst.steps[0] < BURST_STEP_LIMIT,
        "the burst step took {:?}",
        burst.steps[0]
    );
    assert!(
        commit_units >= COMMIT_UNITS_PER_SECOND,
        "the commit wrote {commit_units:.0} units a second"
    );
    assert!(
        median(&idle) < IDLE_STEP_LIMIT,
        "a step with nothing to do took {:?}",
        median(&idle)
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "throughput bounds are for release builds: cargo test --release"
)]
fn the_intake_keeps_up_on_the_20480_gpu_cluster() {
    let mut world = World::new(80, 32);
    let before = world.store.current_revision();

    // Submissions: each checked against the registries and written if
    // its key is missing.
    let start = Instant::now();
    let ids: BTreeSet<WorkloadId> = world.submit(5_000, "normal", 256).into_iter().collect();
    let submitting = start.elapsed();
    assert_eq!(ids.len(), 5_000);
    assert_eq!(world.store.current_revision().get(), before.get() + 5_000);
    let submissions = per_second(5_000, submitting);

    // A mirror takes them in, and an engine starts on them.
    let start = Instant::now();
    let mut node = world.node("node-a");
    let loading = start.elapsed();
    assert_eq!(node.core.mirror().queues.pending().len(), 5_000);

    // Signals: pushed from four threads while the cycle's side drains.
    let metrics = EngineMetrics::new();
    let inbox = SignalInbox::new(1 << 20, metrics.clone());
    let names: Vec<AllocationId> = (0..10_000).map(|n| aid(&format!("alloc-{n}"))).collect();
    let start = Instant::now();
    let drained = std::thread::scope(|scope| {
        for thread in 0..4 {
            let (inbox, names) = (inbox.clone(), &names);
            scope.spawn(move || {
                for round in 0..25 {
                    for name in names.iter().skip(thread).step_by(4) {
                        let signal = match round % 3 {
                            0 => Signal::FabricReady {
                                allocation: name.clone(),
                            },
                            1 => Signal::Bound {
                                allocation: name.clone(),
                            },
                            _ => Signal::Started {
                                allocation: name.clone(),
                            },
                        };
                        inbox.push(signal).unwrap();
                    }
                }
            });
        }
        let mut drained = 0;
        while drained < 30_000 && start.elapsed() < Duration::from_secs(60) {
            drained += inbox.drain().len();
        }
        drained
    });
    let drained = drained + inbox.drain().len();
    let signalling = start.elapsed();
    // 250,000 pushed; each signal once per drain it was in.
    assert!((30_000..=250_000).contains(&drained), "{drained} drained");
    assert!(metrics
        .encode_text()
        .contains("topsched_signals_received_total 250000\n"));
    let signals = per_second(250_000, signalling);

    // And the first cycle over 5,000 waiting workloads goes through.
    let start = Instant::now();
    let report = node.step(world.now);
    let first = start.elapsed();
    assert!(report.ran_cycle && report.conflict.is_none(), "{report:?}");
    assert!(report.units_committed >= 256, "{report:?}");
    node.step(world.now);
    assert_same_as_fresh_load(node.core.mirror(), &world.store);

    println!(
        "intake on the 20,480-GPU cluster, release build:\n  \
         submissions: 5,000 in {submitting:?}: {submissions:.0}/s\n  \
         an engine starts on them in {loading:?}; its first cycle, over 5,000 waiting \
         workloads, commits {} units in {first:?}\n  \
         signals: 250,000 pushed from four threads and drained in {signalling:?}: {signals:.0}/s",
        report.units_committed,
    );
    assert!(
        submissions >= SUBMISSIONS_PER_SECOND,
        "{submissions:.0} submissions a second"
    );
    assert!(
        signals >= SIGNALS_PER_SECOND,
        "{signals:.0} signals a second"
    );
    assert!(
        first < Duration::from_secs(60),
        "the first cycle took {first:?}"
    );
}
