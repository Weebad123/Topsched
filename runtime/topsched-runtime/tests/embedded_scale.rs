//! The stepped runtime on the 20 480-GPU cluster: how long its steps
//! take, measured and held to limits.
//!
//! The limits are for an unoptimised build on a slow machine, and are
//! some fifteen to two hundred times what was measured there (a
//! median idle step of 0.1 ms, a median loaded step of 120 ms, a
//! worst step of 4 s, 6 ms a committed unit): they catch a step that
//! has become slow by orders of magnitude, not by a tenth.

use std::time::{Duration, Instant};

use topsched_runtime::embedded::{AgentBehaviour, SteppedRuntime};
use topsched_runtime::prelude::*;
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory, WorkloadMix};

/// The longest making the runtime may take: the topology of 20 480
/// GPUs generated and stored, and an engine opened on it.
const START_LIMIT: Duration = Duration::from_secs(30);
/// The longest a step with nothing to do may take, at the median.
const IDLE_LIMIT: Duration = Duration::from_millis(20);
/// The longest a step under load may take, at the median.
const LOADED_MEDIAN_LIMIT: Duration = Duration::from_secs(2);
/// The longest any one step may take.
const WORST_LIMIT: Duration = Duration::from_secs(60);
/// The most a committed unit may cost, over a whole run.
const PER_UNIT_LIMIT: Duration = Duration::from_millis(100);

fn large() -> (SteppedRuntime, WorkloadFactory, Duration) {
    let started = Instant::now();
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxLarge);
    let factory = WorkloadFactory::new(&bundle, 20_480);
    let runtime = SteppedRuntime::new(
        bundle,
        EngineConfig::default(),
        Some(AgentBehaviour::default().with_seed(20_480)),
    )
    .unwrap();
    (runtime, factory, started.elapsed())
}

/// The time at the `percent`th hundredth of `times`, which are sorted.
fn at(times: &[Duration], percent: usize) -> Duration {
    times[(times.len() - 1) * percent / 100]
}

#[test]
fn the_cluster_is_the_20_480_gpus_it_says() {
    let (runtime, _, took) = large();
    let mirror = runtime.engine().mirror();
    assert_eq!(mirror.topology.gpu_count(), 20_480);
    assert_eq!(mirror.topology.node_count(), 2_560);
    assert_eq!(ClusterPreset::HgxLarge.gpu_count(), 20_480);
    println!("scale: 20 480 GPUs generated, stored and mirrored in {took:?}");
    assert!(took < START_LIMIT, "{took:?}");
}

#[test]
fn steps_on_20_480_gpus_are_fast_idle_and_under_load() {
    let (mut runtime, mut factory, took) = large();
    assert!(took < START_LIMIT, "{took:?}");

    // Idle: nothing handed in. The first step takes the lead; the
    // rest find nothing to do but the timer's cycle.
    let mut idle = Vec::new();
    for _ in 0..40 {
        let started = Instant::now();
        runtime.step().unwrap();
        idle.push(started.elapsed());
        runtime.advance(500);
    }
    idle.sort();

    // Under load: 1 200 workloads, 60 a step for 20 steps, and the
    // agent starting, finishing and releasing what is placed.
    let mix = WorkloadMix {
        runtime_ms: (2_000, 10_000),
        ..WorkloadMix::default()
    };
    let mut loaded = Vec::new();
    let (mut units, mut cycles, mut gpus) = (0_u64, 0_u64, 0_u64);
    let run = Instant::now();
    for step in 0..80 {
        if step < 20 {
            for _ in 0..60 {
                let workload = factory.at(runtime.now()).random(mix.clone());
                gpus += u64::from(workload.total_gpus());
                runtime.submit(workload).unwrap();
            }
        }
        let started = Instant::now();
        let report = runtime.step().unwrap();
        loaded.push(started.elapsed());
        units += report.units_committed as u64;
        cycles += u64::from(report.ran_cycle);
        runtime.advance(500);
    }
    let run = run.elapsed();
    loaded.sort();
    let stepping: Duration = loaded.iter().sum();

    let counts = runtime.log().counts();
    let agent = runtime.agent().unwrap().stats().clone();
    println!(
        "scale: 20 480 GPUs: idle steps: median {:?}, p90 {:?}, worst {:?}",
        at(&idle, 50),
        at(&idle, 90),
        at(&idle, 100)
    );
    println!(
        "scale: 20 480 GPUs: 80 steps under load: median {:?}, p90 {:?}, worst {:?}; {cycles} \
         cycles committed {units} units in {stepping:?} of stepping ({run:?} in all): {:?} a unit",
        at(&loaded, 50),
        at(&loaded, 90),
        at(&loaded, 100),
        stepping / units.max(1) as u32,
    );
    println!(
        "scale: 1 200 workloads asking for {gpus} GPUs; {} allocations hold GPUs at the end; \
         log {counts:?}; agent sent {} signals",
        runtime.live_allocations().count(),
        agent.total()
    );

    // The work was done: everything handed in was decided on, most
    // of it placed and started.
    assert_eq!(counts["submission"], 1_200);
    assert!(!counts.contains_key("lost"), "{counts:?}");
    assert!(units >= 1_200, "{units} units");
    let placed = runtime
        .log()
        .decisions()
        .filter(|record| record.kind == DecisionKind::Placed)
        .count();
    assert!(placed >= 1_000, "{placed} placed");
    assert!(agent.total() >= 3_000, "{agent:?}");

    // And fast enough.
    assert!(
        at(&idle, 50) < IDLE_LIMIT,
        "idle median {:?}",
        at(&idle, 50)
    );
    assert!(
        at(&loaded, 50) < LOADED_MEDIAN_LIMIT,
        "loaded median {:?}",
        at(&loaded, 50)
    );
    assert!(
        at(&loaded, 100) < WORST_LIMIT,
        "worst {:?}",
        at(&loaded, 100)
    );
    assert!(
        at(&idle, 100) < WORST_LIMIT,
        "worst idle {:?}",
        at(&idle, 100)
    );
    let per_unit = stepping / (units.max(1) as u32);
    assert!(per_unit < PER_UNIT_LIMIT, "{per_unit:?} a unit");

    // What it left is whole.
    let started = Instant::now();
    assert_eq!(runtime.check(), Vec::<String>::new());
    println!(
        "scale: 20 480 GPUs checked against the store in {:?}",
        started.elapsed()
    );
}

#[test]
fn a_step_does_not_slow_down_as_the_log_grows() {
    // The same idle step, early and after tens of thousands of
    // events: taking things down costs nothing that grows.
    let (mut runtime, mut factory, _) = large();
    let step = |runtime: &mut SteppedRuntime, n: usize| -> Duration {
        let mut times: Vec<Duration> = (0..n)
            .map(|_| {
                let started = Instant::now();
                runtime.step().unwrap();
                runtime.advance(500);
                started.elapsed()
            })
            .collect();
        times.sort();
        at(&times, 50)
    };
    let early = step(&mut runtime, 20);
    // Services that run on: placed once, then nothing to decide.
    for _ in 0..300 {
        runtime.submit(factory.inference(1, 8).unwrap()).unwrap();
    }
    runtime.run_for(30_000, 500).unwrap();
    let events = runtime.log().len();
    let late = step(&mut runtime, 20);
    println!(
        "scale: idle step median {early:?} on an empty log, {late:?} after {events} events and \
         with {} allocations holding GPUs",
        runtime.live_allocations().count()
    );
    assert_eq!(runtime.live_allocations().count(), 300);
    assert!(late < IDLE_LIMIT * 2, "{late:?}");
}
