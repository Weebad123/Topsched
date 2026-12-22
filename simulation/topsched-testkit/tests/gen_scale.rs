//! Generation at scale: a 20 480-GPU cluster, 70 % of it occupied,
//! 5 000 workloads and a 30-day fault plan, all in under a second.
//!
//! The limit holds for an optimised build:
//!
//! ```text
//! cargo test --release -p topsched-testkit --test gen_scale -- --nocapture
//! ```
//!
//! An unoptimised build is some twenty to fifty times slower; there the
//! test measures the same and holds it to a limit of 60 seconds, which
//! catches a generator that has become quadratic without failing on the
//! speed of the build.

use std::time::{Duration, Instant};

use topsched_testkit::gen::{
    generate, generate_plan, health_noise, occupancy, FaultModel, GenConfig, OccupancyPattern,
    WorkloadCtx, WorkloadDist,
};
use topsched_testkit::topsched_core::model::ids::Timestamp;
use topsched_testkit::topsched_core::topology::loader::from_spec;
use topsched_testkit::topsched_runtime::testing::{ClusterPreset, TenancyPreset};
use topsched_testkit::Seed;

const THIRTY_DAYS_MS: u64 = 30 * 24 * 60 * 60 * 1_000;

/// The limit of the whole generation.
fn limit() -> Duration {
    if cfg!(debug_assertions) {
        Duration::from_secs(60)
    } else {
        Duration::from_secs(1)
    }
}

#[test]
fn a_20_480_gpu_scenario_is_generated_in_under_a_second() {
    let config = GenConfig::new(Seed::new(20_480));
    // The best of three: the first run pays for what the process has
    // not touched yet.
    let mut best: Option<(Duration, [Duration; 5])> = None;
    let mut sizes = (0, 0, 0, 0, 0);
    for _ in 0..3 {
        let started = Instant::now();
        let topology = from_spec(&ClusterPreset::HgxLarge.topology_spec()).unwrap();
        let t_topology = started.elapsed();

        let at = Instant::now();
        let jobs = occupancy(
            &topology,
            &mut config.occupancy_rng(),
            7_000,
            OccupancyPattern::Uniform,
            Timestamp::from_millis(1_000_000_000),
        )
        .unwrap();
        let t_occupancy = at.elapsed();

        let at = Instant::now();
        let noise = health_noise(&topology, &mut config.topology_rng(), 100, 50).unwrap();
        let t_health = at.elapsed();

        let at = Instant::now();
        let mut ctx = WorkloadCtx::new(&config, &topology, TenancyPreset::Standard).unwrap();
        let workloads = generate(
            &WorkloadDist::default(),
            &mut ctx,
            &mut config.workloads_rng(),
            5_000,
        )
        .unwrap();
        let t_workloads = at.elapsed();

        let at = Instant::now();
        let plan = generate_plan(
            &FaultModel::default(),
            &topology,
            THIRTY_DAYS_MS,
            &mut config.faults_rng(),
        );
        let t_faults = at.elapsed();
        let total = started.elapsed();

        let held: usize = jobs.iter().map(|job| job.allocation.gpus().len()).sum();
        sizes = (
            topology.gpu_count(),
            held,
            noise.len(),
            workloads.len(),
            plan.events.len(),
        );
        if best.is_none_or(|(fastest, _)| total < fastest) {
            best = Some((
                total,
                [t_topology, t_occupancy, t_health, t_workloads, t_faults],
            ));
        }
    }
    let (total, [topology, occupied, health, workloads, faults]) = best.unwrap();
    let (gpus, held, records, made, events) = sizes;
    println!(
        "scale ({}): {gpus} GPUs, {held} held ({:.1} %), {records} health records, {made} \
         workloads, {events} fault events in {total:?}: topology {topology:?}, occupancy \
         {occupied:?}, health {health:?}, workloads {workloads:?}, faults {faults:?}",
        if cfg!(debug_assertions) {
            "unoptimised"
        } else {
            "release"
        },
        held as f64 * 100.0 / gpus as f64,
    );
    assert_eq!(gpus, 20_480);
    assert!((14_336..14_336 + 64).contains(&held), "{held}");
    assert_eq!(made, 5_000);
    assert!(events > 100, "{events}");
    assert!(total < limit(), "{total:?}, the limit is {:?}", limit());
}
