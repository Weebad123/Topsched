//! The speed of a job on its placement: the reference placement the
//! ideal comes from, its cache, and what a worse placement costs.

use std::sync::Arc;

use topsched_simulator::topsched_core::model::allocation::{
    Allocation, AllocationState, RankAssignment,
};
use topsched_simulator::topsched_core::model::constraints::SparePolicy;
use topsched_simulator::topsched_core::model::ids::{
    AllocationId, Attempt, DurationMs, Epoch, GpuId,
};
use topsched_simulator::topsched_core::model::shape::ParallelismShape;
use topsched_simulator::topsched_core::model::workload::{
    LifecyclePolicy, RoleSet, Workload, WorkloadKind,
};
use topsched_simulator::topsched_core::topology::loader::from_spec;
use topsched_simulator::topsched_core::topology::Topology;
use topsched_simulator::topsched_runtime::embedded::{AgentBehaviour, SteppedRuntime};
use topsched_simulator::topsched_runtime::engine::EngineConfig;
use topsched_simulator::topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, WorkloadFactory,
};
use topsched_simulator::workload::jobs::{speed_bp, JobModelConfig, SpeedModel};
use topsched_testkit::fixtures::oversubscribed_two_zone;
use topsched_testkit::gen::comm_profile_for;

fn cluster() -> Arc<Topology> {
    Arc::new(from_spec(&ClusterPreset::HgxSu.topology_spec()).unwrap())
}

/// An allocation of `workload` on `gpus`, rank by rank, in one role.
fn on(workload: &Workload, gpus: &[GpuId], topology: &Topology) -> Allocation {
    let role = workload.role_sets()[0].name().to_owned();
    let ranks = (0_u32..)
        .zip(gpus)
        .map(|(rank, gpu)| RankAssignment {
            rank,
            role: role.clone(),
            gpu: *gpu,
            nic: topology.nics_of(*gpu).first().copied(),
        })
        .collect();
    Allocation::new(
        AllocationId::new(format!("{}-c1", workload.id())).unwrap(),
        workload.id().clone(),
        Attempt::new(1),
        Epoch::new(1),
        ranks,
        Vec::new(),
        None,
        Vec::new(),
        Vec::new(),
        AllocationState::Running,
    )
    .unwrap()
}

/// A training gang with traffic, as the generators and the trace
/// import make them: `tp × pp × dp` GPUs. The factory's own gangs say
/// nothing of what they send, and so cost nothing to place badly.
fn gang(factory: &mut WorkloadFactory, tp: u32, pp: u32, dp: u32) -> Workload {
    let shape = ParallelismShape::new(tp, pp, dp, 1, 1).unwrap();
    let workers = RoleSet::new(
        "worker",
        pp * dp,
        tp,
        Some(shape),
        Some(comm_profile_for(&shape)),
    )
    .unwrap();
    let lifecycle = LifecyclePolicy::new(
        true,
        DurationMs::from_millis(60_000),
        None,
        None,
        Some(DurationMs::from_millis(3_600_000)),
    )
    .unwrap();
    factory
        .custom(
            WorkloadKind::Training,
            workers,
            SparePolicy::NONE,
            lifecycle,
        )
        .unwrap()
}

/// The GPUs of node `node` of an HGX unit: eight to a node.
fn node(node: u32) -> Vec<GpuId> {
    (0..8).map(|gpu| GpuId::new(node * 8 + gpu)).collect()
}

#[test]
fn a_job_the_scheduler_places_on_an_empty_cluster_runs_at_full_speed() {
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
    let mut factory = WorkloadFactory::new(&bundle, 3);
    let topology = cluster();
    let mut model = SpeedModel::new(topology).unwrap();
    let share = JobModelConfig::default().comm_share_bp;
    for (tp, pp, dp) in [
        (8, 1, 1),
        (8, 1, 2),
        (8, 2, 2),
        (4, 1, 16),
        (2, 1, 3),
        (1, 4, 2),
    ] {
        let gpus = tp * pp * dp;
        // A scheduler of its own for each, so that each has the
        // cluster to itself.
        let mut runtime = SteppedRuntime::new(
            bundle.clone(),
            EngineConfig::default(),
            Some(AgentBehaviour::instant()),
        )
        .unwrap();
        let gang = gang(&mut factory, tp, pp, dp);
        runtime.submit(gang.clone()).unwrap();
        let placed = runtime
            .run_until(
                |runtime| runtime.allocation_of(gang.id()).is_some(),
                10,
                1_000,
            )
            .unwrap();
        assert!(placed.is_some(), "{gpus} GPUs are placed");
        let allocation = runtime.allocation_of(gang.id()).unwrap();
        let (actual, ideal) = model.totals(&gang, allocation).unwrap();
        println!(
            "speed: {gpus} GPUs (tp {tp}, pp {pp}, dp {dp}) placed by the scheduler: a step \
             communicates for {actual} ns, the reference for {ideal} ns"
        );
        assert!(actual > 0, "{gpus} GPUs communicate");
        // The reference is the scheduler's own placement of the shape
        // on an empty cluster: what the job got.
        assert_eq!(actual, ideal, "{gpus} GPUs");
        assert_eq!(model.speed(&gang, allocation, share).unwrap(), 10_000);
    }
}

#[test]
fn a_worse_placement_is_slower_and_the_ideal_is_worked_out_once() {
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
    let mut factory = WorkloadFactory::new(&bundle, 4);
    // Two zones of two hosts of four GPUs, joined through spines at
    // two to one.
    let (fixture, facts) = oversubscribed_two_zone();
    let topology = Arc::new(fixture);
    let host = |host: u32| -> Vec<GpuId> {
        (0..4)
            .map(|gpu| facts.gpu(&format!("n{host}g{gpu}")))
            .collect()
    };
    let mut model = SpeedModel::new(topology.clone()).unwrap();
    let gang = gang(&mut factory, 4, 1, 2);

    // Two workers in one zone, under one leaf; and one in each zone,
    // their traffic over the oversubscribed uplinks.
    let near: Vec<GpuId> = host(0).into_iter().chain(host(1)).collect();
    let across: Vec<GpuId> = host(0).into_iter().chain(host(2)).collect();

    let mut speeds = Vec::new();
    for (name, gpus) in [("near", &near), ("across", &across)] {
        let allocation = on(&gang, gpus, &topology);
        let (actual, ideal) = model.totals(&gang, &allocation).unwrap();
        let speed = model.speed(&gang, &allocation, 3_000).unwrap();
        println!("speed: {name}: {actual} ns against {ideal} ns: {speed} bp");
        assert!(actual >= ideal, "{name}");
        // The speed is the formula's, of the two estimates.
        let role = &gang.role_sets()[0];
        let (shape, comm) = (role.shape().unwrap(), role.comm().unwrap());
        let estimate = model.actual(shape, comm, gpus).unwrap();
        let reference = model.ideal(shape, comm, gang.constraints().gpu()).unwrap();
        assert_eq!((estimate.total_ns, reference.total_ns), (actual, ideal));
        assert_eq!(speed_bp(&estimate, &reference, 3_000), speed);
        speeds.push(speed);
    }
    let [at_near, at_across] = speeds[..] else {
        panic!("two speeds");
    };
    // In one zone is what the reference is; across the zones is
    // slower, and not by a trifle.
    assert_eq!(at_near, 10_000);
    assert!((1_000..9_500).contains(&at_across), "{speeds:?}");
    // More of the step communicating: slower still on the same
    // placement; none of it: no slower at all.
    let allocation = on(&gang, &across, &topology);
    assert!(model.speed(&gang, &allocation, 6_000).unwrap() < at_across);
    assert!(model.speed(&gang, &allocation, 1_000).unwrap() > at_across);
    assert_eq!(model.speed(&gang, &allocation, 0).unwrap(), 10_000);

    // The ideal of the shape was asked for many times and worked out
    // once.
    let (asked, worked_out) = model.cache_stats();
    assert!(asked >= 9, "{asked}");
    assert_eq!(worked_out, 1);
    // Another shape is another entry.
    let other = self::gang(&mut factory, 2, 1, 4);
    model
        .speed(&other, &on(&other, &near, &topology), 3_000)
        .unwrap();
    assert_eq!(model.cache_stats().1, 2);

    // An allocation that is not the workload's is refused.
    let short = on(&gang, &near[..4], &topology);
    assert!(model.speed(&gang, &short, 3_000).is_err());
}

#[test]
fn ranks_that_cannot_reach_each_other_make_a_job_crawl() {
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
    let mut factory = WorkloadFactory::new(&bundle, 6);
    let topology = cluster();
    let mut model = SpeedModel::new(topology.clone()).unwrap();
    let gang = gang(&mut factory, 8, 1, 2);
    // In an HGX unit every rail has leaves of its own: two workers
    // whose ranks are on each other's rails turned round share none.
    let aligned: Vec<GpuId> = node(0).into_iter().chain(node(1)).collect();
    let turned: Vec<GpuId> = node(0)
        .into_iter()
        .chain(node(1).into_iter().rev())
        .collect();
    assert_eq!(
        model
            .speed(&gang, &on(&gang, &aligned, &topology), 3_000)
            .unwrap(),
        10_000
    );
    let allocation = on(&gang, &turned, &topology);
    assert_eq!(model.totals(&gang, &allocation).unwrap().0, u64::MAX);
    assert_eq!(model.speed(&gang, &allocation, 3_000).unwrap(), 1);
}

#[test]
fn a_job_that_communicates_nothing_and_a_service_run_at_full_speed_anywhere() {
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
    let mut factory = WorkloadFactory::new(&bundle, 5);
    let topology = cluster();
    let mut model = SpeedModel::new(topology.clone()).unwrap();
    // One GPU: nobody to talk to.
    let single = factory.training(1, 1, 1, None).unwrap();
    let allocation = on(&single, &[GpuId::new(200)], &topology);
    assert_eq!(model.totals(&single, &allocation).unwrap(), (0, 0));
    assert_eq!(model.speed(&single, &allocation, 3_000).unwrap(), 10_000);
    // A gang that says nothing of what it sends: nothing to slow.
    let silent = factory.training(16, 8, 1, None).unwrap();
    let apart: Vec<GpuId> = node(0).into_iter().chain(node(31)).collect();
    assert_eq!(
        model
            .speed(&silent, &on(&silent, &apart, &topology), 3_000)
            .unwrap(),
        10_000
    );
    // A service: every replica by itself, in its NVLink domain, however
    // far the replicas are from each other; and resized to three.
    let service = factory.inference(2, 4).unwrap();
    let spread: Vec<GpuId> = (0..4).chain(248..252).map(GpuId::new).collect();
    assert_eq!(
        model
            .speed(&service, &on(&service, &spread, &topology), 3_000)
            .unwrap(),
        10_000
    );
    let resized: Vec<GpuId> = (0..4)
        .chain(248..252)
        .chain(100..104)
        .map(GpuId::new)
        .collect();
    assert_eq!(
        model
            .speed(&service, &on(&service, &resized, &topology), 3_000)
            .unwrap(),
        10_000
    );
}
