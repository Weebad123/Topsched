//! The 20 480-GPU benchmark: exact results, produced fast.
//!
//! The cluster is an HGX SuperPOD of 80 scalable units × 32 nodes × 8
//! H100s. Its 15 441 domains are the site, 80 units (Leaf level) and, per
//! node, one NVLink domain, one Node domain and four PCIe switches of two
//! GPUs. GPU `g` is GPU `g % 8` of node `g / 8`; node `n` is in unit
//! `n / 32`. GPU `r` of every node has one NIC on plane `r`, so each PCIe
//! switch's two GPUs share the NICs of two planes.
//!
//! # What is asserted
//!
//! Each test checks its result against numbers worked out by hand from
//! that layout, and then asserts a bound on the time one call takes.
//!
//! The bound is on the **median** of several timed calls, because this is
//! a wall-clock measurement: on a busy machine a call is sometimes
//! interrupted for a whole scheduler time slice, which says nothing about
//! the code. The median ignores those calls; code that is really slower
//! is slower in every call and still fails. The bounds hold in debug
//! builds, which is how `cargo test` runs them, with room to spare for
//! slow machines; the measured times are printed.

mod common;

use std::hint::black_box;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use common::{
    any_h100, by_id, empty_snapshot, gpus, profile, record, role, running, shape, snapshot_with,
    training_request, workload, workload_id, Rules, GIB, MIB,
};
use topsched_model::allocation::BandwidthReservation;
use topsched_model::constraints::SparePolicy;
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{Attempt, DomainId, Epoch, GpuId, LinkId, NicId};
use topsched_model::reasons::ReasonCode;
use topsched_model::shape::{Collective, CommProfile, ParallelDim};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::WorkloadKind;
use topsched_placement::shape_planner::plan;
use topsched_placement::{
    plan_workload, Candidate, FilterSet, GangPlacement, Overlay, PlacementConfig, PlacementPlan,
    PlacementRequest, RankSlot, ScoreBreakdown, WorkloadPlan,
};
use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};
use topsched_topology::Topology;

const GPUS: u32 = 20_480;
const UNITS: u32 = 80;
const NODES: u32 = 2_560;
const UNIT_GPUS: u32 = 256;
const DOMAINS: usize = 15_441;
const H100: GpuModel = GpuModel::H100Sxm;

/// Timed calls per measurement.
const RUNS: usize = 15;

/// The cluster, built once for the whole test binary.
fn cluster() -> &'static Arc<Topology> {
    static CLUSTER: OnceLock<Arc<Topology>> = OnceLock::new();
    CLUSTER.get_or_init(|| {
        let params = HgxSuperpodParams {
            num_sus: UNITS,
            nodes_per_su: 32,
            ..HgxSuperpodParams::default()
        };
        let topology = hgx_superpod::generate(&params).unwrap();
        assert_eq!(topology.gpu_count(), GPUS as usize);
        assert_eq!(topology.node_count(), NODES as usize);
        assert_eq!(topology.domain_count(), DOMAINS);
        Arc::new(topology)
    })
}

/// The scalable units, in order.
fn units(topology: &Topology) -> &[DomainId] {
    let units = topology.domains_at(TopologyLevel::Leaf);
    assert_eq!(units.len(), UNITS as usize);
    units
}

/// The Node-level domain of node `n`.
fn node_domain(topology: &Topology, n: u32) -> DomainId {
    let device = topology.gpu(GpuId::new(n * 8)).unwrap();
    topology.node(device.node).unwrap().domain()
}

/// The communication profile of the benchmark job.
fn comm() -> CommProfile {
    profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, GIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, 128 * MIB),
        (ParallelDim::Data, Collective::AllReduce, 2 * GIB),
    ])
}

/// The request of the job that fills the cluster: tp 8 × pp 8 × dp 320.
fn full_request() -> PlacementRequest {
    training_request(shape(8, 8, 320, 1, 1), Some(comm()), any_h100())
}

/// Runs `work` once to warm up and `RUNS` more times on the clock,
/// checking every result, and returns the median and mean time of a call.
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

#[test]
fn planning_the_workload_is_exact_and_fast() {
    // 2 560 replicas of 8 GPUs, one spare per 64 GPUs: 320 spares.
    let job = workload(
        "big",
        WorkloadKind::Training,
        vec![role(
            "worker",
            NODES,
            8,
            Some(shape(8, 8, 320, 1, 1)),
            Some(comm()),
        )],
        any_h100(),
        SparePolicy::new(Some((1, 64))).unwrap(),
    );
    let timing = time(
        || plan_workload(&job).unwrap(),
        |plan| {
            assert_eq!(plan.total_gpus(), GPUS);
            let WorkloadPlan::Gang(gang) = plan else {
                panic!("expected a gang");
            };
            let [request] = gang.requests() else {
                panic!("expected one request");
            };
            assert_eq!(request.total_gpus, GPUS);
            assert_eq!(request.shape.world_size(), GPUS);
            assert_eq!(request.spares, 320);
            assert_eq!(request.ranks(), 0..GPUS);
            assert_eq!(request.comm, comm());
        },
    );
    assert_fast("plan_workload", timing, LIMIT_PLAN_WORKLOAD);
}

#[test]
fn shape_planning_is_exact_and_fast() {
    use TopologyLevel::{Leaf, Node, NvlinkDomain, Site};
    let topology = cluster();
    let config = PlacementConfig::default();
    let expected = |total,
                    required,
                    preferred,
                    groups,
                    rail,
                    cut: &[ParallelDim],
                    levels: &[TopologyLevel]| {
        PlacementPlan {
            total_gpus: total,
            required_group: required,
            preferred_group: preferred,
            group_count: groups,
            rail_aligned: rail,
            cut_order: cut.to_vec(),
            scope_levels: levels.to_vec(),
        }
    };

    // The job that fills the cluster: 2 560 groups of 8, only the site
    // holds it. Pipeline (128 MiB) is cheaper to cut than Data (2 GiB).
    let full = full_request();
    let timing = time(
        || plan(topology, &full, &config),
        |result| {
            assert_eq!(
                result,
                Ok(expected(
                    GPUS,
                    8,
                    8,
                    NODES,
                    true,
                    &[ParallelDim::Pipeline, ParallelDim::Data],
                    &[Site]
                ))
            );
        },
    );
    assert_fast("shape_planner::plan, 20 480 GPUs", timing, LIMIT_PLAN);

    // One unit's worth fits a unit (Leaf level) or the site.
    let unit = training_request(shape(8, 1, 32, 1, 1), Some(comm()), any_h100());
    assert_eq!(
        plan(topology, &unit, &config),
        Ok(expected(
            UNIT_GPUS,
            8,
            8,
            32,
            true,
            &[ParallelDim::Data],
            &[Leaf, Site]
        ))
    );
    // One GPU more than a unit needs the site.
    let over = training_request(shape(1, 1, UNIT_GPUS + 1, 1, 1), None, any_h100());
    assert_eq!(plan(topology, &over, &config).unwrap().scope_levels, [Site]);
    // One node's worth fits from the node up; a PCIe switch has 2 GPUs.
    let node = training_request(shape(8, 1, 1, 1, 1), Some(comm()), any_h100());
    assert_eq!(
        plan(topology, &node, &config),
        Ok(expected(
            8,
            8,
            8,
            1,
            false,
            &[],
            &[Node, NvlinkDomain, Leaf, Site]
        ))
    );
    // Capped at the unit, the full job has nowhere to go.
    let capped = PlacementConfig {
        max_scope_level: Leaf,
        ..PlacementConfig::default()
    };
    assert_eq!(
        plan(topology, &full, &capped),
        Err(ReasonCode::InsufficientCapacity)
    );
    assert_eq!(plan(topology, &unit, &capped).unwrap().scope_levels, [Leaf]);
    // One GPU too many, and a tensor group wider than a node.
    let too_big = training_request(shape(1, 1, GPUS + 1, 1, 1), None, any_h100());
    assert_eq!(
        plan(topology, &too_big, &config),
        Err(ReasonCode::InsufficientCapacity)
    );
    let too_wide = training_request(shape(16, 1, 2, 1, 1), None, any_h100());
    assert_eq!(
        plan(topology, &too_wide, &config),
        Err(ReasonCode::NoNvlinkDomainFits)
    );
}

/// Verdict counts of one sweep over every GPU: ok, held or taken,
/// excluded by health, refused by a constraint, no plane.
fn sweep(
    filters: &FilterSet,
    snapshot: &topsched_index::ClusterSnapshot,
    overlay: &Overlay,
) -> [u32; 5] {
    let mut counts = [0; 5];
    for g in 0..GPUS {
        let slot = match filters.gpu_ok(snapshot, overlay, GpuId::new(g)) {
            Ok(()) => 0,
            Err(ReasonCode::InsufficientCapacity) => 1,
            Err(ReasonCode::HealthExcluded) => 2,
            Err(ReasonCode::ConstraintUnsatisfiable) => 3,
            Err(ReasonCode::PlaneUnavailable) => 4,
            Err(other) => panic!("unexpected reason {other}"),
        };
        counts[slot] += 1;
    }
    counts
}

#[test]
fn filtering_every_gpu_is_exact_and_fast() {
    let topology = cluster();
    let units = units(topology);
    let config = PlacementConfig::default();

    // An idle cluster with no constraints: every GPU passes.
    let idle = empty_snapshot(topology);
    let mut overlay = Overlay::new(topology);
    let open = FilterSet::compile(topology, &full_request(), &config).unwrap();
    let timing = time(
        || sweep(&open, &idle, &overlay),
        |counts| assert_eq!(counts, [GPUS, 0, 0, 0, 0]),
    );
    assert_fast(
        "gpu_ok over 20 480 GPUs, no constraints",
        timing,
        LIMIT_SWEEP,
    );

    // A busy cluster and a constrained request:
    //
    // * unit 0 (256 GPUs) runs another job;
    // * unit 1 (256) is quarantined;
    // * unit 2 (256) is taken in the overlay;
    // * the request must stay inside units 0–39, which rules out the
    //   10 240 GPUs of units 40–79;
    // * and outside node 96, the first node of unit 3 (8 GPUs).
    let busy = snapshot_with(
        topology,
        vec![record(
            ComponentRef::Domain(units[1]),
            HealthState::Quarantined,
        )],
        vec![running("other", &gpus(0..UNIT_GPUS), &[])],
        vec![],
    );
    let h100 = overlay.model_index(&H100).unwrap();
    for g in 2 * UNIT_GPUS..3 * UNIT_GPUS {
        overlay.take(topology, GpuId::new(g), h100);
    }
    let forbidden_node = node_domain(topology, 96);
    let rules = Rules {
        require: units[..40].iter().copied().map(by_id).collect(),
        forbid: vec![by_id(forbidden_node)],
        ..Rules::default()
    };
    let request = training_request(shape(8, 1, 4, 1, 1), None, rules.clone().h100());

    let timing = time(
        || FilterSet::compile(topology, &request, &config).unwrap(),
        |filters| {
            assert_eq!(filters.required(), &units[..40]);
            assert_eq!(filters.forbidden(), [forbidden_node]);
        },
    );
    assert_fast(
        "FilterSet::compile, 40 required units",
        timing,
        LIMIT_COMPILE,
    );

    let filters = FilterSet::compile(topology, &request, &config).unwrap();
    // Ok: 40 units − units 0, 1 and 2 − node 96 = 10 240 − 768 − 8.
    // Held or taken: units 0 and 2. Excluded: unit 1.
    // Constraint: units 40–79 and node 96.
    let expected = [9_464, 512, 256, 10_248, 0];
    assert_eq!(expected.iter().sum::<u32>(), GPUS);
    let timing = time(
        || sweep(&filters, &busy, &overlay),
        |counts| assert_eq!(counts, expected),
    );
    assert_fast(
        "gpu_ok over 20 480 GPUs, busy and constrained",
        timing,
        LIMIT_SWEEP,
    );

    // Pinned to plane 0 as well: only the two GPUs on each node's first
    // PCIe switch have a NIC there. Of the 9 464, a quarter remain; the
    // other three quarters fail on the plane.
    let pinned = Rules {
        plane: Some(topsched_model::ids::PlaneId::new(0)),
        ..rules
    };
    let request = training_request(shape(2, 1, 4, 1, 1), None, pinned.h100());
    let on_plane = FilterSet::compile(topology, &request, &config).unwrap();
    assert_eq!(
        sweep(&on_plane, &busy, &overlay),
        [2_366, 512, 256, 10_248, 7_098]
    );

    // Pruning: of the 15 441 domains, the site, units 0–39 and the six
    // domains of each of their 1 280 nodes are admissible, less node 96
    // and its four PCIe switches: 1 + 40 + 7 680 − 5.
    let timing = time(
        || {
            topology
                .domains()
                .filter(|d| filters.domain_admissible(topology, d.id()).is_ok())
                .count()
        },
        |admissible| assert_eq!(admissible, 7_716),
    );
    assert_fast(
        "domain_admissible over 15 441 domains",
        timing,
        LIMIT_ADMISSIBLE,
    );
}

#[test]
fn the_overlay_is_exact_and_fast() {
    let topology = cluster();
    let units = units(topology);
    let snapshot = empty_snapshot(topology);
    let job = workload_id("job");
    let mut overlay = Overlay::new(topology);
    let h100 = overlay.model_index(&H100).unwrap();

    // Take every GPU, then give them all back.
    let timing = time(
        || {
            for g in 0..GPUS {
                overlay.take(topology, GpuId::new(g), h100);
            }
            let taken = [
                overlay.taken_in(topology.root(), &H100),
                overlay.taken_in(units[0], &H100),
                overlay.taken_in(units[79], &H100),
                overlay.taken_in(node_domain(topology, 1_234), &H100),
                overlay.effective_free(&snapshot, topology.root(), &H100, &job),
            ];
            overlay.reset();
            taken
        },
        |taken| assert_eq!(taken, [GPUS, UNIT_GPUS, UNIT_GPUS, 8, 0]),
    );
    assert_fast("Overlay take × 20 480 and reset", timing, LIMIT_OVERLAY);
    assert_eq!(overlay.taken_in(topology.root(), &H100), 0);
    assert_eq!(
        overlay.effective_free(&snapshot, topology.root(), &H100, &job),
        GPUS
    );

    // A small take must not cost a sweep of the cluster to undo: 64 GPUs
    // taken and reset, a thousand times over.
    let timing = time(
        || {
            let mut seen = 0;
            for round in 0..1_000u32 {
                let first = (round * 64) % (GPUS - 64);
                for g in first..first + 64 {
                    overlay.take(topology, GpuId::new(g), h100);
                }
                seen += overlay.taken_in(topology.root(), &H100);
                overlay.reset();
            }
            seen
        },
        |seen| assert_eq!(seen, 64_000),
    );
    assert_fast(
        "Overlay take × 64 and reset, 1 000 rounds",
        timing,
        LIMIT_OVERLAY_ROUNDS,
    );

    // Every counter agrees with the topology after a partial take: the
    // odd-numbered GPUs of units 10–19.
    for g in (10 * UNIT_GPUS..20 * UNIT_GPUS).filter(|g| g % 2 == 1) {
        overlay.take(topology, GpuId::new(g), h100);
    }
    assert_eq!(overlay.taken_in(topology.root(), &H100), 1_280);
    for (index, &unit) in units.iter().enumerate() {
        let expected = if (10..20).contains(&index) { 128 } else { 0 };
        assert_eq!(overlay.taken_in(unit, &H100), expected, "unit {index}");
        assert_eq!(
            overlay.effective_free(&snapshot, unit, &H100, &job),
            UNIT_GPUS - expected
        );
    }
    for domain in topology.domains() {
        let slow = topology
            .gpus_in(domain.id())
            .iter()
            .filter(|&&g| overlay.is_taken(g))
            .count() as u32;
        assert_eq!(
            overlay.taken_in(domain.id(), &H100),
            slow,
            "{}",
            domain.name()
        );
    }
}

#[test]
fn building_the_allocation_is_exact_and_fast() {
    let topology = cluster();
    // Rank r on GPU r, sending through NIC r: the generator gives GPU r
    // its own NIC, in the same order.
    let slots = || -> Vec<RankSlot> {
        (0..GPUS)
            .map(|r| RankSlot {
                rank: r,
                role: "worker".into(),
                gpu: GpuId::new(r),
                nic: Some(NicId::new(r)),
            })
            .collect()
    };
    let bandwidth = || -> Vec<BandwidthReservation> {
        (0..1_000)
            .map(|l| BandwidthReservation::new(LinkId::new(l % 500), 10).unwrap())
            .collect()
    };

    let timing = time(
        || {
            Candidate::new(
                topology,
                "worker",
                topology.root(),
                slots(),
                bandwidth(),
                Vec::new(),
                ScoreBreakdown::new(),
            )
            .unwrap()
        },
        |candidate| {
            assert_eq!(candidate.ranks().len(), GPUS as usize);
            // One partition per node, each of its 8 GPUs.
            assert_eq!(candidate.partitions().len(), NODES as usize);
            assert!(candidate.partitions().iter().all(|p| p.gpus().len() == 8));
            // 1 000 reservations over 500 links: 20 Mbps on each.
            assert_eq!(candidate.bandwidth().len(), 500);
            assert!(candidate.bandwidth().iter().all(|b| b.mbps() == 20));
        },
    );
    assert_fast("Candidate::new, 20 480 ranks", timing, LIMIT_CANDIDATE);

    // Two roles splitting the cluster in half, into one allocation.
    let half = GPUS / 2;
    let candidate = |role: &str, ranks: std::ops::Range<u32>| {
        let slots = ranks
            .map(|r| RankSlot {
                rank: r,
                role: role.into(),
                gpu: GpuId::new(r),
                nic: Some(NicId::new(r)),
            })
            .collect();
        Candidate::new(
            topology,
            role,
            topology.root(),
            slots,
            bandwidth(),
            Vec::new(),
            ScoreBreakdown::new(),
        )
        .unwrap()
    };
    let placement = GangPlacement {
        workload: workload_id("big"),
        candidates: vec![candidate("b", half..GPUS), candidate("a", 0..half)],
    };
    let timing = time(
        || {
            placement
                .clone()
                .into_allocation("big-1".parse().unwrap(), Attempt::ZERO, Epoch::ZERO)
                .unwrap()
        },
        |allocation| {
            assert_eq!(allocation.ranks().len(), GPUS as usize);
            assert!(allocation
                .ranks()
                .iter()
                .enumerate()
                .all(|(i, r)| r.rank == i as u32 && r.gpu == GpuId::new(i as u32)));
            assert_eq!(allocation.ranks()[half as usize - 1].role, "a");
            assert_eq!(allocation.ranks()[half as usize].role, "b");
            assert_eq!(allocation.partitions().len(), NODES as usize);
            // Both roles reserve on the same 500 links: 40 Mbps on each.
            assert_eq!(allocation.bandwidth().len(), 500);
            assert!(allocation.bandwidth().iter().all(|b| b.mbps() == 40));
        },
    );
    assert_fast(
        "into_allocation, 20 480 ranks (incl. clone)",
        timing,
        LIMIT_ALLOCATION,
    );
}

// The bounds. Each is about ten times the slowest median seen in a debug
// build on the development machine, given in the comment with the release
// figure after it: wide enough for a slow or busy machine, tight enough
// to catch code that has become an order of magnitude slower.

/// `plan_workload` for one 20 480-GPU role set. 2.6 µs; 0.3 µs.
const LIMIT_PLAN_WORKLOAD: Duration = Duration::from_micros(250);
/// `shape_planner::plan`, which counts every GPU. 2.3 ms; 0.16 ms.
const LIMIT_PLAN: Duration = Duration::from_millis(25);
/// `gpu_ok` on all 20 480 GPUs. 3.7 ms, 180 ns a GPU; 0.37 ms.
const LIMIT_SWEEP: Duration = Duration::from_millis(40);
/// `FilterSet::compile` with 40 required units. 0.19 ms; 0.02 ms.
const LIMIT_COMPILE: Duration = Duration::from_millis(5);
/// `domain_admissible` on all 15 441 domains. 13 ms; 0.83 ms.
const LIMIT_ADMISSIBLE: Duration = Duration::from_millis(150);
/// Taking all 20 480 GPUs and resetting. 15 ms, 750 ns a GPU; 1.1 ms.
const LIMIT_OVERLAY: Duration = Duration::from_millis(150);
/// 1 000 rounds of taking 64 GPUs and resetting. 53 ms; 3.7 ms.
const LIMIT_OVERLAY_ROUNDS: Duration = Duration::from_millis(500);
/// `Candidate::new` with 20 480 ranks. 13 ms; 1.8 ms.
const LIMIT_CANDIDATE: Duration = Duration::from_millis(150);
/// Cloning a 20 480-rank placement and merging it. 20 ms; 2.5 ms.
const LIMIT_ALLOCATION: Duration = Duration::from_millis(200);
