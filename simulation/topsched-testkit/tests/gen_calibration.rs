//! Calibration: the generators draw what they are configured to, in
//! the proportions configured, measured over many seeds.
//!
//! * **Faults.** Over 30-day scenarios on 16 384 GPUs, the scale of
//!   the Llama 3 405B run the default rate comes from, every category
//!   comes within ±5 % of its configured rate. One scenario sees some
//!   236 faults, four of them NIC faults, so one scenario cannot say
//!   whether a rate is right to 5 %: counting noise alone is ±50 % for
//!   the NICs. The test runs 2 000 scenarios, 23.6 billion GPU-hours in
//!   all, some 8 000 faults of the rarest category, which puts counting
//!   noise at 1.1 % for it and below 0.6 % for the rest.
//! * **Workloads.** Over 10 000 seeds of 20 workloads, the share of
//!   training gangs, of every size, queue and class, and of gangs with
//!   spares are within ±5 % of their configured shares.
//! * **Occupancy and health.** Over 10 000 seeds, the share of GPUs
//!   held is the target to within one job, and the health records are
//!   the configured shares exactly.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use topsched_testkit::gen::{
    generate, generate_plan, health_noise, occupancy, FaultCategory, FaultModel, GenConfig,
    OccupancyPattern, SizeDist, WorkloadCtx, WorkloadDist,
};
use topsched_testkit::topsched_core::model::health::{ComponentRef, Placeability};
use topsched_testkit::topsched_core::model::ids::Timestamp;
use topsched_testkit::topsched_core::model::workload::WorkloadKind;
use topsched_testkit::topsched_core::topology::generators::{
    generate as build, GeneratorSpec, HgxSuperpodParams,
};
use topsched_testkit::topsched_core::topology::loader::from_spec;
use topsched_testkit::topsched_core::topology::Topology;
use topsched_testkit::topsched_runtime::testing::{ClusterPreset, TenancyPreset};
use topsched_testkit::Seed;

const THIRTY_DAYS_MS: u64 = 30 * 24 * 60 * 60 * 1_000;

/// Runs `work` for `n` seeds on all cores; each worker folds into its
/// own `T`, and the folds are merged.
fn on_all_cores<T: Default + Send>(
    n: u64,
    work: impl Fn(Seed, &mut T) + Sync,
    merge: impl Fn(&mut T, T),
) -> T {
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    let next = AtomicU64::new(0);
    let parts: Vec<T> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut part = T::default();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break part;
                        }
                        work(Seed::new(i), &mut part);
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let mut all = T::default();
    for part in parts {
        merge(&mut all, part);
    }
    all
}

fn merge_counts<K: Ord>(into: &mut BTreeMap<K, u64>, from: BTreeMap<K, u64>) {
    for (key, value) in from {
        *into.entry(key).or_default() += value;
    }
}

/// How far `measured` is from `expected`, relative to it.
fn off(measured: f64, expected: f64) -> f64 {
    (measured - expected) / expected
}

// ---------------------------------------------------------------------
// Faults
// ---------------------------------------------------------------------

/// The cluster of the Llama 3 run: 16 384 H100s, as 64 scalable units
/// of 32 HGX nodes.
fn llama_cluster() -> Topology {
    build(&GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
        num_sus: 64,
        ..HgxSuperpodParams::default()
    }))
    .unwrap()
}

#[test]
fn every_fault_category_comes_within_five_percent_of_its_rate() {
    const SCENARIOS: u64 = 2_000;
    let topology = llama_cluster();
    assert_eq!(topology.gpu_count(), 16_384);
    let model = FaultModel::default();

    #[derive(Default)]
    struct Tally {
        by_category: BTreeMap<FaultCategory, u64>,
        correlated: u64,
        hardware: u64,
        mass: u64,
        per_scenario: Vec<u64>,
        repairs: u64,
    }
    let started = std::time::Instant::now();
    let tally = on_all_cores(
        SCENARIOS,
        |seed, tally: &mut Tally| {
            let config = GenConfig::new(seed.derive("calibration"));
            let plan = generate_plan(&model, &topology, THIRTY_DAYS_MS, &mut config.faults_rng());
            let mut faults = 0;
            for arrival in &plan.arrivals {
                match arrival.category {
                    Some(category) => {
                        *tally.by_category.entry(category).or_default() += 1;
                        faults += 1;
                        if category.can_correlate() {
                            tally.hardware += 1;
                            tally.correlated += u64::from(arrival.correlated);
                        }
                    }
                    None => tally.mass += 1,
                }
            }
            tally.per_scenario.push(faults);
            tally.repairs += plan
                .events
                .iter()
                .filter(|(_, e)| matches!(e, topsched_testkit::gen::FaultEvent::Repair { .. }))
                .count() as u64;
        },
        |all, part| {
            merge_counts(&mut all.by_category, part.by_category);
            all.correlated += part.correlated;
            all.hardware += part.hardware;
            all.mass += part.mass;
            all.per_scenario.extend(part.per_scenario);
            all.repairs += part.repairs;
        },
    );

    let gpu_hours = 16_384.0 * 30.0 * 24.0 * SCENARIOS as f64;
    let mut report = Vec::new();
    let mut worst: f64 = 0.0;
    for category in FaultCategory::ALL {
        let measured = tally.by_category.get(&category).copied().unwrap_or(0) as f64;
        let expected = model.expected(category, gpu_hours);
        let error = off(measured, expected);
        worst = worst.max(error.abs());
        report.push(format!(
            "{category:?} {measured:.0}/{expected:.0} ({:+.2} %)",
            error * 100.0
        ));
        assert!(
            error.abs() <= 0.05,
            "{category:?}: {measured} faults where {expected:.0} were expected ({:+.2} %)",
            error * 100.0
        );
    }
    // The rate as a whole, per million GPU-hours.
    let total: u64 = tally.by_category.values().sum();
    let rate = total as f64 / gpu_hours * 1e6;
    assert!((rate - 20.0).abs() <= 0.2, "{rate} per million GPU-hours");
    // A single scenario: some 236 faults, give or take counting noise.
    let mean = tally.per_scenario.iter().sum::<u64>() as f64 / SCENARIOS as f64;
    let expected_mean = 20.0 * 16_384.0 * 720.0 / 1e6;
    assert!(off(mean, expected_mean).abs() <= 0.01, "{mean} a scenario");
    // Correlated hardware faults: 2 % of them.
    let share = tally.correlated as f64 / tally.hardware as f64;
    assert!(off(share, 0.02).abs() <= 0.05, "{share} correlated");
    // Firmware waves: 50 per billion GPU-hours, rare, so within 15 %.
    let waves = model.expected_mass_events(gpu_hours);
    assert!(
        off(tally.mass as f64, waves).abs() <= 0.15,
        "{} waves of {waves:.0}",
        tally.mass
    );
    println!(
        "calibration: faults: {SCENARIOS} scenarios of 30 days on 16 384 GPUs ({:.0} million \
         GPU-hours in all) in {:?}: {total} faults, {rate:.3} per million GPU-hours (configured 20), \
         {mean:.1} a scenario; worst category {:.2} % off; {}; correlated {:.3} % (configured \
         2 %); {} firmware waves of {waves:.0} expected; {} repairs",
        gpu_hours / 1e6,
        started.elapsed(),
        worst * 100.0,
        report.join(", "),
        share * 100.0,
        tally.mass,
        tally.repairs,
    );
}

#[test]
fn a_scenario_with_other_weights_follows_them() {
    // All of the rate on two categories, 3:1, and none correlated.
    let topology = llama_cluster();
    let model = FaultModel {
        weights: topsched_testkit::gen::CategoryWeights([0, 0, 7_500, 0, 0, 2_500, 0]),
        correlated_bp: 0,
        ..FaultModel::default()
    };
    let tally = on_all_cores(
        300,
        |seed, tally: &mut BTreeMap<Option<FaultCategory>, u64>| {
            let plan = generate_plan(
                &model,
                &topology,
                THIRTY_DAYS_MS,
                &mut GenConfig::new(seed).faults_rng(),
            );
            for arrival in &plan.arrivals {
                assert!(!arrival.correlated);
                *tally.entry(arrival.category).or_default() += 1;
            }
        },
        merge_counts,
    );
    let nic = tally[&Some(FaultCategory::Nic)] as f64;
    let switch = tally[&Some(FaultCategory::Switch)] as f64;
    let gpu_hours = 16_384.0 * 720.0 * 300.0;
    assert!(
        off(nic, model.expected(FaultCategory::Nic, gpu_hours)).abs() <= 0.05,
        "{nic}"
    );
    assert!(
        off(switch, model.expected(FaultCategory::Switch, gpu_hours)).abs() <= 0.05,
        "{switch}"
    );
    for category in [
        FaultCategory::Gpu,
        FaultCategory::Node,
        FaultCategory::Software,
    ] {
        assert!(!tally.contains_key(&Some(category)), "{category:?}");
    }
}

// ---------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------

#[test]
fn workloads_come_in_the_configured_proportions() {
    const SEEDS: u64 = 10_000;
    const PER_SEED: usize = 20;
    let topology = from_spec(&ClusterPreset::HgxSu.topology_spec()).unwrap();
    let dist = WorkloadDist::default();

    #[derive(Default)]
    struct Tally {
        training: u64,
        inference: u64,
        sizes: BTreeMap<u32, u64>,
        queues: BTreeMap<String, u64>,
        classes: BTreeMap<String, u64>,
        spares: u64,
        replicas: BTreeMap<u32, u64>,
        tp: BTreeMap<u32, u64>,
    }
    let tally = on_all_cores(
        SEEDS,
        |seed, tally: &mut Tally| {
            let config = GenConfig::new(seed);
            let mut ctx = WorkloadCtx::new(&config, &topology, TenancyPreset::Standard).unwrap();
            for workload in
                generate(&dist, &mut ctx, &mut config.workloads_rng(), PER_SEED).unwrap()
            {
                *tally
                    .queues
                    .entry(workload.queue().to_string())
                    .or_default() += 1;
                *tally
                    .classes
                    .entry(workload.priority_class().to_string())
                    .or_default() += 1;
                let set = &workload.role_sets()[0];
                match workload.kind() {
                    WorkloadKind::Training => {
                        tally.training += 1;
                        *tally.sizes.entry(workload.total_gpus()).or_default() += 1;
                        tally.spares += u64::from(workload.spares().spares_per_gpus().is_some());
                    }
                    _ => {
                        tally.inference += 1;
                        *tally.replicas.entry(set.replicas()).or_default() += 1;
                        *tally.tp.entry(set.gpus_per_replica()).or_default() += 1;
                    }
                }
            }
        },
        |all, part| {
            all.training += part.training;
            all.inference += part.inference;
            merge_counts(&mut all.sizes, part.sizes);
            merge_counts(&mut all.queues, part.queues);
            merge_counts(&mut all.classes, part.classes);
            all.spares += part.spares;
            merge_counts(&mut all.replicas, part.replicas);
            merge_counts(&mut all.tp, part.tp);
        },
    );
    let total = (SEEDS * PER_SEED as u64) as f64;
    let mut worst: f64 = 0.0;
    let mut within = |what: String, measured: u64, expected: f64| {
        let error = off(measured as f64, expected);
        worst = worst.max(error.abs());
        assert!(
            error.abs() <= 0.05,
            "{what}: {measured} where {expected:.0} ({:+.2} %)",
            error * 100.0
        );
    };
    within("training".into(), tally.training, total * 0.7);
    within("inference".into(), tally.inference, total * 0.3);
    let training = tally.training as f64;
    let SizeDist::Pow2 {
        min_exp, weights, ..
    } = &dist.size
    else {
        unreachable!()
    };
    let weight_sum: u32 = weights.iter().sum();
    for (i, weight) in weights.iter().enumerate() {
        let gpus = 1_u32 << (min_exp + i as u32);
        let measured = tally.sizes.get(&gpus).copied().unwrap_or(0);
        within(
            format!("{gpus} GPUs"),
            measured,
            training * f64::from(*weight) / f64::from(weight_sum),
        );
    }
    for (queue, weight) in &dist.queue_mix {
        within(
            format!("queue {queue}"),
            tally.queues[queue],
            total * f64::from(*weight) / 3.0,
        );
    }
    for (class, weight) in &dist.priority_mix {
        within(
            format!("class {class}"),
            tally.classes[class],
            total * f64::from(*weight) / 10.0,
        );
    }
    within("spares".into(), tally.spares, training * 0.1);
    let inference = tally.inference as f64;
    for replicas in 1..=8 {
        within(
            format!("{replicas} replicas"),
            tally.replicas[&replicas],
            inference / 8.0,
        );
    }
    for tp in [1, 2, 4, 8] {
        within(format!("tp {tp}"), tally.tp[&tp], inference / 4.0);
    }
    println!(
        "calibration: workloads: {} over {SEEDS} seeds; training {:.2} % (configured 70 %), \
         spares {:.2} % of training (configured 10 %); sizes {:?}; queues {:?}; classes {:?}; \
         worst share {:.2} % off",
        total,
        training * 100.0 / total,
        tally.spares as f64 * 100.0 / training,
        tally.sizes,
        tally.queues,
        tally.classes,
        worst * 100.0
    );
}

// ---------------------------------------------------------------------
// Occupancy and health
// ---------------------------------------------------------------------

#[test]
fn occupancy_meets_its_target_and_health_noise_its_shares() {
    const SEEDS: u64 = 10_000;
    let topology = from_spec(&ClusterPreset::Nvl72Two.topology_spec()).unwrap();
    let total = topology.gpu_count() as u64;
    let worst_over = Mutex::new(0_u64);
    let tally = on_all_cores(
        SEEDS,
        |seed, tally: &mut BTreeMap<&'static str, u64>| {
            let config = GenConfig::new(seed);
            let mut rng = config.occupancy_rng();
            let pattern = [
                OccupancyPattern::Uniform,
                OccupancyPattern::Clustered,
                OccupancyPattern::Fragmented,
            ][(seed.get() % 3) as usize];
            let target_bp = rng.range_inclusive_u32(1_000, 9_500);
            let jobs = occupancy(
                &topology,
                &mut rng,
                target_bp,
                pattern,
                Timestamp::from_millis(1 << 40),
            )
            .unwrap();
            let held: u64 = jobs.iter().map(|j| j.allocation.gpus().len() as u64).sum();
            let target = (total * u64::from(target_bp)).div_ceil(10_000);
            let largest = jobs
                .iter()
                .map(|j| j.allocation.gpus().len() as u64)
                .max()
                .unwrap_or(0);
            assert!(
                held >= target && held - target < largest.max(1),
                "{seed}: {held} for {target}"
            );
            let mut worst = worst_over.lock().unwrap();
            *worst = (*worst).max(held - target);
            *tally.entry("held").or_default() += held;
            *tally.entry("target").or_default() += target;

            let records = health_noise(&topology, &mut config.topology_rng(), 300, 100).unwrap();
            let gpus = |p: Placeability| {
                records
                    .iter()
                    .filter(|r| {
                        matches!(r.component(), ComponentRef::Gpu(_)) && r.placeability() == p
                    })
                    .count() as u64
            };
            assert_eq!(gpus(Placeability::Avoid), total * 300 / 10_000);
            assert_eq!(gpus(Placeability::Excluded), total * 100 / 10_000);
            *tally.entry("records").or_default() += records.len() as u64;
        },
        merge_counts,
    );
    let over = tally["held"] - tally["target"];
    println!(
        "calibration: occupancy: {SEEDS} seeds on {total} GPUs: {} GPUs held for a target of {} \
         ({:.4} % over, at most {} over in one seed, under one job); health noise exact in every \
         seed ({} records)",
        tally["held"],
        tally["target"],
        over as f64 * 100.0 / tally["target"] as f64,
        worst_over.lock().unwrap(),
        tally["records"],
    );
    assert!(*worst_over.lock().unwrap() < 8);
}
