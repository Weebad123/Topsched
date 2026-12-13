//! How long a cycle takes on the 20,480-GPU benchmark cluster: 80
//! scalable units of 32 HGX nodes of eight H100s.

mod common;

use std::time::{Duration, Instant};

use common::{cohort_queue, hgx, ms, spec_with, wid, Rng, World, H100, HOUR, MINUTE};
use topsched_cycle::decisions::{CycleOutput, DecisionKind};
use topsched_cycle::inputs::Signal;
use topsched_cycle::{PolicyConfig, PolicyRegistry, PolicySet, Scheduler};
use topsched_model::allocation::AllocationState;
use topsched_model::constraints::SparePolicy;
use topsched_model::ids::WorkloadId;
use topsched_model::workload::{LifecyclePolicy, Workload, WorkloadKind};

const GPUS: u32 = 20_480;

/// The benchmark cluster under four queues of one cohort, each
/// guaranteed a quarter of it and allowed all of it.
fn cluster() -> World {
    let queues = ["q0", "q1", "q2", "q3"]
        .map(|id| cohort_queue(id, GPUS / 4, GPUS, "pool"))
        .to_vec();
    let world = World::new(hgx(80, 32), queues);
    assert_eq!(world.snapshot.topology().gpu_count(), GPUS as usize);
    world
}

struct Bench {
    world: World,
    scheduler: Scheduler,
    rng: Rng,
    next_id: u32,
}

impl Bench {
    fn new(config: PolicyConfig) -> Self {
        let world = cluster();
        let scheduler = Scheduler::new(
            world.snapshot.topology().clone(),
            PolicyRegistry::new(PolicySet::builtin(config)).unwrap(),
            None,
        )
        .unwrap();
        Self {
            world,
            scheduler,
            rng: Rng(0x2048_0BE4C4),
            next_id: 0,
        }
    }

    /// A workload of the benchmark mix: training gangs of 8 to 256
    /// GPUs, batch jobs of one to eight, inference services of two to
    /// sixteen replicas of two GPUs.
    fn workload(&mut self, class: &str) -> Workload {
        let id = format!("w{}", self.next_id);
        self.next_id += 1;
        let queue = self.rng.pick(&["q0", "q1", "q2", "q3"]);
        let lifecycle =
            LifecyclePolicy::new(true, ms(MINUTE), Some(1), Some(64), Some(ms(4 * HOUR))).unwrap();
        let (kind, replicas, per_replica) = match self.rng.below(10) {
            0..=4 => (
                WorkloadKind::Training,
                self.rng.pick(&[8, 8, 16, 16, 32, 64, 128, 256]),
                1,
            ),
            5..=7 => (WorkloadKind::Batch, 1 + self.rng.below(8), 1),
            _ => (WorkloadKind::Inference, 2 + self.rng.below(15), 2),
        };
        spec_with(
            &id,
            queue,
            class,
            kind,
            replicas,
            per_replica,
            SparePolicy::NONE,
            lifecycle,
            self.world.now,
        )
    }

    /// Runs one cycle with `signals`, timed, and commits it.
    fn timed(&mut self, signals: Vec<Signal>) -> (CycleOutput, Duration) {
        let inputs = self.world.inputs(signals);
        let start = Instant::now();
        let output = self.scheduler.run(inputs).unwrap();
        let took = start.elapsed();
        self.world.commit(&output);
        self.world.now += 1_000;
        (output, took)
    }

    /// Fills the cluster until `target` GPUs are held, and runs
    /// everything up to Running.
    fn fill(&mut self, target: u32) {
        let root = self.world.snapshot.topology().root();
        loop {
            let held = GPUS - self.world.snapshot.free(root, &H100);
            if held >= target {
                break;
            }
            for _ in 0..64 {
                let spec = self.workload("normal");
                self.world.submit(spec);
            }
            let signals = self.world.progress();
            self.timed(signals);
            // Whatever did not fit is taken back: the cluster is to be
            // filled, not queued for.
            let waiting: Vec<WorkloadId> = self.world.queues.pending().keys().cloned().collect();
            if !waiting.is_empty() {
                let withdraw = waiting
                    .into_iter()
                    .map(|workload| Signal::Withdraw { workload })
                    .collect();
                self.timed(withdraw);
            }
        }
        for _ in 0..4 {
            let signals = self.world.progress();
            self.timed(signals);
        }
        assert!(self
            .world
            .snapshot
            .allocations()
            .values()
            .all(|found| found.state() == AllocationState::Running || found.state().is_terminal()));
        assert!(self.world.queues.pending().is_empty());
    }

    /// Some of the running workloads, chosen at random.
    fn some_running(&mut self, count: usize) -> Vec<WorkloadId> {
        let mut running: Vec<WorkloadId> = self
            .world
            .queues
            .running()
            .iter()
            .filter(|(_, run)| {
                self.world
                    .snapshot
                    .allocation(&run.allocation)
                    .unwrap()
                    .state()
                    == AllocationState::Running
            })
            .map(|(id, _)| id.clone())
            .collect();
        for index in (1..running.len()).rev() {
            running.swap(index, self.rng.below(index as u32 + 1) as usize);
        }
        running.truncate(count);
        running
    }
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

fn count(output: &CycleOutput, kind: DecisionKind) -> usize {
    output.units.iter().filter(|unit| unit.kind == kind).count()
}

/// Limits are about ten times the slowest median measured in a debug
/// build on the development machine, so that they hold on a loaded or
/// slower one and still catch a cycle that has become an order of
/// magnitude slower. Measured medians, debug build (release build):
///
/// | Cycle | Debug | Release |
/// | --- | --- | --- |
/// | idle: 448 workloads running, nothing to decide | 5-24 ms | 1.8 ms |
/// | steady: 16 finish, 16 released, 16 arrive and are placed | 175-250 ms | 30 ms |
/// | blocked: 255 workloads wait on a full cluster | 185-270 ms | 21-37 ms |
/// | burst: 256 workloads arrive at once on a full cluster | 1.5-3.4 s | 140-260 ms |
const IDLE_LIMIT: Duration = Duration::from_millis(250);
const STEADY_LIMIT: Duration = Duration::from_millis(2_500);
const BLOCKED_LIMIT: Duration = Duration::from_millis(3_000);
const BURST_LIMIT: Duration = Duration::from_secs(30);

#[test]
fn a_cycle_on_the_20480_gpu_cluster_is_fast_when_little_changes() {
    let mut bench = Bench::new(PolicyConfig::default());
    bench.fill(GPUS * 7 / 10);
    let running = bench.world.queues.running().len();
    assert!(running >= 300, "{running} workloads run");
    bench.world.check_invariants();

    // Idle: everything runs, nothing arrives.
    let mut idle = Vec::new();
    for _ in 0..9 {
        let (output, took) = bench.timed(Vec::new());
        assert!(output.units.is_empty());
        // The work does not grow with the cluster or with what runs.
        assert!(output.metrics.work_units <= 4, "{:?}", output.metrics);
        idle.push(took);
    }
    let idle = median(idle);
    println!("idle cycle, {running} workloads running: {idle:?}");
    assert!(idle < IDLE_LIMIT, "an idle cycle took {idle:?}");

    // Steady: each cycle sixteen workloads finish, those that finished
    // the cycle before are released, and sixteen arrive and are placed.
    let mut steady = Vec::new();
    let budget = PolicyConfig::default().max_cycle_work_units;
    for _ in 0..9 {
        let mut signals = bench.world.progress();
        for workload in bench.some_running(16) {
            signals.push(Signal::JobFinished { workload });
        }
        for _ in 0..16 {
            let spec = bench.workload("normal");
            bench.world.submit(spec);
        }
        let (output, took) = bench.timed(signals);
        assert_eq!(output.metrics.placed, 16, "{:?}", output.metrics);
        assert_eq!(output.metrics.pending, 0);
        assert!(output.metrics.signals_applied >= 16);
        // Far from the budget: nothing was cut short.
        assert!(
            output.metrics.work_units < budget / 4,
            "{:?}",
            output.metrics
        );
        steady.push(took);
    }
    let steady = median(steady);
    println!("steady cycle, 16 out and 16 in: {steady:?}");
    assert!(steady < STEADY_LIMIT, "a steady cycle took {steady:?}");
    bench.world.check_invariants();
}

#[test]
fn a_cycle_on_the_20480_gpu_cluster_stays_bounded_when_it_is_full() {
    let config = PolicyConfig::default();
    let budget = config.max_cycle_work_units;
    let mut bench = Bench::new(config);
    bench.fill(GPUS - 64);
    let running = bench.world.queues.running().len() as u64;
    // What one plan is charged, at most: see the cycle's work budget.
    let one_plan = running * 24 + 2_560 * 4 + 1_000;

    // Burst: 256 workloads that may preempt arrive at once, and there
    // is room for none. Each of the next cycles plans as much as the
    // budget allows and no more.
    for _ in 0..256 {
        let spec = bench.workload("high");
        bench.world.submit(spec);
    }
    let mut burst = Vec::new();
    for cycle in 0..4 {
        let signals = bench.world.progress();
        let (output, took) = bench.timed(signals);
        assert!(output.metrics.pending >= 250, "{:?}", output.metrics);
        assert!(
            output.metrics.work_units <= budget + one_plan,
            "cycle {cycle} went over its budget: {:?}",
            output.metrics
        );
        assert!(took < BURST_LIMIT, "burst cycle {cycle} took {took:?}");
        burst.push(took);
    }
    // Every one of them got an answer, and those that could be helped
    // were: reservations were made and preemptions ordered.
    let reserved = bench
        .world
        .snapshot
        .reservations()
        .values()
        .filter(|held| held.state() == topsched_model::reservation::ReservationState::Active)
        .count();
    assert!(reserved >= 100, "{reserved} reservations");
    println!("burst cycles, 256 arrivals on a full cluster: {burst:?}");

    // Blocked: the same workloads go on waiting. Placement is tried
    // for each in every cycle; plans are made for a few at a time.
    let mut blocked = Vec::new();
    let mut work = Vec::new();
    for _ in 0..16 {
        let signals = bench.world.progress();
        let (output, took) = bench.timed(signals);
        assert!(output.metrics.pending >= 250, "{:?}", output.metrics);
        assert_eq!(
            count(&output, DecisionKind::Pending),
            output.metrics.pending as usize
        );
        work.push(output.metrics.work_units);
        blocked.push(took);
    }
    let blocked = median(blocked);
    println!("blocked cycle, 255 workloads waiting: {blocked:?}, work {work:?}");
    assert!(blocked < BLOCKED_LIMIT, "a blocked cycle took {blocked:?}");
    // The plans are spread over the cycles: none comes near the
    // budget, and none does more than a third of them all.
    let total: u64 = work.iter().sum();
    for &units in &work {
        assert!(units < budget / 2, "{work:?}");
        assert!(units * 3 <= total, "{work:?}");
    }
    bench.world.check_invariants();
    let _ = wid("unused");
}
