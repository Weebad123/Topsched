//! Score terms and totals, against hand-computed values.
//!
//! The cluster is a k = 4 fat tree with 4 GPUs per node: 16 nodes, 64
//! GPUs. GPUs `4n .. 4n + 4` are node `n`, each node its own NVLink
//! domain; nodes `2e` and `2e + 1` are under edge switch `e`, a Leaf-level
//! domain; edges `2p` and `2p + 1` are pod `p`. Two GPUs are 0 switches
//! apart on one node, 1 under one edge, 3 in one pod and 5 otherwise.
//! A node's NICs are all on its one PCIe switch, so every GPU of node `n`
//! is given NIC `4n`, on rail 0.

mod common;

use std::cmp::Ordering;
use std::sync::Arc;

use common::{
    any_h100, data_comm, empty_snapshot, gpu, gpus, job, mini, profile, record_risk, role, running,
    shape, snapshot_with, workload, Job, GIB,
};
use topsched_index::ClusterSnapshot;
use topsched_model::constraints::{PlacementBias, SparePolicy};
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{GpuId, NicId};
use topsched_model::shape::{Collective, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::workload::WorkloadKind;
use topsched_perfmodel::estimate::{estimate, Estimator};
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_placement::rank_map::affinity::choose_nic;
use topsched_placement::scoring::terms;
use topsched_placement::scoring::{better, score, CandidateParts};
use topsched_placement::{
    plan_workload, Candidate, FilterSet, Overlay, PlacementConfig, PlacementRequest, RankSlot,
    ScoreBreakdown, ScoreTerm, Weights, WorkloadPlan,
};
use topsched_topology::generators::{fat_tree, FatTreeParams};
use topsched_topology::Topology;

use ScoreTerm::{
    Fragmentation, HealthRisk, Hops, OversubCrossings, Perf, RailMisalignment, Spread,
};

fn tree() -> Arc<Topology> {
    let params = FatTreeParams {
        gpus_per_node: 4,
        ..FatTreeParams::default()
    };
    Arc::new(fat_tree::generate(&params).unwrap())
}

fn ctx(topology: &Topology) -> PerfContext {
    PerfContext::new(topology, PerfParams::default()).unwrap()
}

/// Rank `i` on `gpu_ids[i]`, each with the NIC `choose_nic` gives it.
fn slots_on(snapshot: &ClusterSnapshot, j: &Job, gpu_ids: &[u32]) -> Vec<RankSlot> {
    (0u32..)
        .zip(gpu_ids)
        .map(|(rank, &g)| RankSlot {
            rank,
            role: "worker".into(),
            gpu: gpu(g),
            nic: choose_nic(snapshot, &j.filters, gpu(g)),
        })
        .collect()
}

/// tp 2, dp 2, with 1 GiB per step in the Tensor and in the Data
/// dimension: each has half the traffic.
fn two_by_two(topology: &Topology) -> Job {
    job(
        topology,
        shape(2, 1, 2, 1, 1),
        Some(data_comm(GIB)),
        any_h100(),
    )
}

/// The four placements of the 2 × 2 job, from most to least compact.
const ONE_NODE: [u32; 4] = [0, 1, 2, 3];
const ONE_EDGE: [u32; 4] = [0, 1, 4, 5];
const ONE_POD: [u32; 4] = [0, 1, 8, 9];
const TWO_PODS: [u32; 4] = [0, 1, 16, 17];

fn default_score(topology: &Arc<Topology>, j: &Job, gpu_ids: &[u32]) -> ScoreBreakdown {
    let snapshot = empty_snapshot(topology);
    let slots = slots_on(&snapshot, j, gpu_ids);
    score(
        &ctx(topology),
        &snapshot,
        &Overlay::new(topology),
        &j.plan,
        &j.request.shape,
        &j.request,
        &CandidateParts {
            ranks: &slots,
            spares: &[],
        },
        &Weights::default(),
        &[],
        None,
    )
}

// ---------------------------------------------------------------------
// The whole score
// ---------------------------------------------------------------------

#[test]
fn golden_scores_of_the_four_placements() {
    let topology = tree();
    let j = two_by_two(&topology);
    let terms = |ids: &[u32]| {
        let s = default_score(&topology, &j, ids);
        (
            [
                s.get(Hops),
                s.get(OversubCrossings),
                s.get(Fragmentation),
                s.get(HealthRisk),
                s.get(RailMisalignment),
            ],
            s.total,
        )
    };
    // Hops: the tensor pairs are on one node (0 hops); the two data
    // pairs are h switches apart; the data dimension has half the bytes:
    // 1 000 × h / 2.
    // OversubCrossings: the two data groups leave their edge switch in
    // the last two placements: 2 × 1 000 / 2.
    // Fragmentation: one node of four taken whole is 1 000; two nodes
    // half taken are 2 × 1 000 + 2 + 2.
    // Total: 100 × Hops + 400 × Crossings + 200 × Fragmentation.
    assert_eq!(terms(&ONE_NODE), ([0, 0, 1_000, 0, 0], 200_000));
    assert_eq!(terms(&ONE_EDGE), ([500, 0, 2_004, 0, 0], 450_800));
    assert_eq!(terms(&ONE_POD), ([1_500, 1_000, 2_004, 0, 0], 950_800));
    assert_eq!(terms(&TWO_PODS), ([2_500, 1_000, 2_004, 0, 0], 1_050_800));
}

#[test]
fn a_more_compact_placement_scores_strictly_better() {
    let topology = tree();
    let j = two_by_two(&topology);
    let snapshot = empty_snapshot(&topology);
    let candidate = |ids: &[u32]| {
        Candidate::new(
            &topology,
            "worker",
            topology.root(),
            slots_on(&snapshot, &j, ids),
            vec![],
            vec![],
            default_score(&topology, &j, ids),
        )
        .unwrap()
    };
    let ladder = [
        candidate(&ONE_NODE),
        candidate(&ONE_EDGE),
        candidate(&ONE_POD),
        candidate(&TWO_PODS),
    ];
    for pair in ladder.windows(2) {
        let (tighter, looser) = (&pair[0], &pair[1]);
        assert!(
            tighter.score().total < looser.score().total,
            "{} is not below {}",
            tighter.score().total,
            looser.score().total
        );
        assert_eq!(better(tighter, looser), Ordering::Less);
        assert_eq!(better(looser, tighter), Ordering::Greater);
        // No term rewards the looser placement.
        for term in ScoreTerm::ALL {
            assert!(
                tighter.score().get(term) <= looser.score().get(term),
                "{term:?}"
            );
        }
    }
    // Sorting by `better` puts them in order of compactness, whatever
    // order they start in.
    let mut shuffled = vec![
        ladder[2].clone(),
        ladder[0].clone(),
        ladder[3].clone(),
        ladder[1].clone(),
    ];
    shuffled.sort_by(better);
    assert_eq!(shuffled, ladder);
}

#[test]
fn compact_wins_on_every_cluster_shape() {
    // A whole-node job: tp 8, dp 2 on an HGX pod. Two nodes of one unit
    // against one node in each of two units.
    let topology = common::hgx(2, 4);
    let j = job(
        &topology,
        shape(8, 1, 2, 1, 1),
        Some(data_comm(GIB)),
        any_h100(),
    );
    let near: Vec<u32> = (0..16).collect();
    let far: Vec<u32> = (0..8).chain(32..40).collect();
    let (near, far) = (
        default_score(&topology, &j, &near),
        default_score(&topology, &j, &far),
    );
    // Data pairs: 1 switch apart in a unit, 3 across units; half the bytes.
    assert_eq!((near.get(Hops), far.get(Hops)), (500, 1_500));
    // The eight data groups leave their unit: 8 × 1 000 / 2.
    assert_eq!(
        (near.get(OversubCrossings), far.get(OversubCrossings)),
        (0, 4_000)
    );
    // Both take two whole nodes.
    assert_eq!(
        (near.get(Fragmentation), far.get(Fragmentation)),
        (2_000, 2_000)
    );
    assert_eq!(near.get(RailMisalignment), 0);
    assert_eq!(far.get(RailMisalignment), 0);
    assert_eq!(near.total, 100 * 500 + 200 * 2_000);
    assert_eq!(far.total, 100 * 1_500 + 400 * 4_000 + 200 * 2_000);
    assert!(near.total < far.total);
}

#[test]
fn weights_scale_the_total_and_zero_weights_skip_terms() {
    let topology = tree();
    let j = two_by_two(&topology);
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let slots = slots_on(&snapshot, &j, &ONE_POD);
    let parts = CandidateParts {
        ranks: &slots,
        spares: &[],
    };
    let with = |weights: &Weights| {
        score(
            &ctx(&topology),
            &snapshot,
            &overlay,
            &j.plan,
            &j.request.shape,
            &j.request,
            &parts,
            weights,
            &[],
            None,
        )
    };

    let default = with(&Weights::default());
    // Spread and Perf have weight 0: not computed, not listed.
    assert_eq!(
        default.terms.keys().copied().collect::<Vec<_>>(),
        [
            Hops,
            OversubCrossings,
            Fragmentation,
            HealthRisk,
            RailMisalignment
        ]
    );
    assert_eq!(default.get(Spread), 0);

    // Only hops.
    let mut only_hops = Weights::default();
    for term in ScoreTerm::ALL {
        only_hops.set(term, 0);
    }
    only_hops.hops = 7;
    let s = with(&only_hops);
    assert_eq!(s.terms.len(), 1);
    assert_eq!((s.get(Hops), s.total), (1_500, 10_500));

    // No weights at all.
    only_hops.hops = 0;
    assert_eq!(with(&only_hops), ScoreBreakdown::new());

    // The Spread bias: Fragmentation at 100 instead of 200, and Spread
    // listed (zero for a training job).
    let spread = with(&Weights::for_bias(PlacementBias::Spread));
    assert_eq!(spread.get(Fragmentation), 2_004);
    assert_eq!(spread.total, 100 * 1_500 + 400 * 1_000 + 100 * 2_004);
    assert_eq!(spread.terms.get(&Spread), Some(&0));

    // A Perf weight without an estimator leaves Perf out.
    let perf = Weights {
        perf: 1,
        ..Weights::default()
    };
    assert_eq!(with(&perf), default);
}

#[test]
fn totals_saturate_instead_of_overflowing() {
    let topology = tree();
    let j = two_by_two(&topology);
    let snapshot = empty_snapshot(&topology);
    let slots = slots_on(&snapshot, &j, &TWO_PODS);
    let mut weights = Weights::default();
    for term in ScoreTerm::ALL {
        weights.set(term, u64::MAX);
    }
    let s = score(
        &ctx(&topology),
        &snapshot,
        &Overlay::new(&topology),
        &j.plan,
        &j.request.shape,
        &j.request,
        &CandidateParts {
            ranks: &slots,
            spares: &[],
        },
        &weights,
        &[],
        None,
    );
    assert_eq!(s.total, u64::MAX);
    // The terms themselves are unweighted and intact.
    assert_eq!((s.get(Hops), s.get(Fragmentation)), (2_500, 2_004));
}

#[test]
fn scoring_changes_nothing_and_is_deterministic() {
    let topology = tree();
    let j = two_by_two(&topology);
    let snapshot = empty_snapshot(&topology);
    let mut overlay = Overlay::new(&topology);
    let h100 = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    overlay.take(&topology, gpu(40), h100);
    let slots = slots_on(&snapshot, &j, &ONE_EDGE);
    let run = || {
        score(
            &ctx(&topology),
            &snapshot,
            &overlay,
            &j.plan,
            &j.request.shape,
            &j.request,
            &CandidateParts {
                ranks: &slots,
                spares: &gpus([6]),
            },
            &Weights::default(),
            &[],
            None,
        )
    };
    let first = run();
    for _ in 0..3 {
        assert_eq!(run(), first);
    }
    assert_eq!(overlay.taken(), gpus([40]));
    assert!(snapshot.check().is_empty());
    // A breakdown survives JSON.
    let json = serde_json::to_string(&first).unwrap();
    assert!(json.contains(r#""oversub-crossings":0"#), "{json}");
    assert_eq!(
        serde_json::from_str::<ScoreBreakdown>(&json).unwrap(),
        first
    );
}

// ---------------------------------------------------------------------
// better
// ---------------------------------------------------------------------

#[test]
fn better_breaks_ties_deterministically() {
    let topology = tree();
    let j = two_by_two(&topology);
    let snapshot = empty_snapshot(&topology);
    let with_total = |ids: &[u32], spares: &[u32], total: u64| {
        let mut s = ScoreBreakdown::new();
        s.add(Hops, total, 1);
        Candidate::new(
            &topology,
            "worker",
            topology.root(),
            slots_on(&snapshot, &j, ids),
            vec![],
            gpus(spares.iter().copied()),
            s,
        )
        .unwrap()
    };
    let low = with_total(&[20, 21, 22, 23], &[], 5);
    let high = with_total(&[0, 1, 2, 3], &[], 6);
    // The total decides first, whatever the GPUs.
    assert_eq!(better(&low, &high), Ordering::Less);

    // Equal totals: the lower GPUs, rank by rank.
    let a = with_total(&[0, 1, 2, 3], &[], 5);
    let b = with_total(&[0, 1, 2, 7], &[], 5);
    assert_eq!(better(&a, &b), Ordering::Less);
    assert_eq!(better(&b, &a), Ordering::Greater);
    // Then the spares.
    let c = with_total(&[0, 1, 2, 3], &[8], 5);
    let e = with_total(&[0, 1, 2, 3], &[9], 5);
    assert_eq!(better(&c, &e), Ordering::Less);
    assert_eq!(better(&a, &c), Ordering::Less);
    // Only the same candidate is equal.
    assert_eq!(better(&a, &a.clone()), Ordering::Equal);
}

// ---------------------------------------------------------------------
// Each term
// ---------------------------------------------------------------------

#[test]
fn hops_weighs_each_dimension_by_its_bytes() {
    let topology = tree();
    let context = ctx(&topology);
    let snapshot = empty_snapshot(&topology);
    let hops = |s: ParallelismShape, comm: CommProfile, ids: &[u32]| {
        let j = job(&topology, s, Some(comm.clone()), any_h100());
        terms::hops(&context, &s, &comm, &slots_on(&snapshot, &j, ids))
    };
    let s = shape(2, 1, 2, 1, 1);
    let split = |tensor, data| {
        profile(&[
            (ParallelDim::Tensor, Collective::AllReduce, tensor),
            (ParallelDim::Data, Collective::AllReduce, data),
        ])
    };
    // Data pairs 3 switches apart; data has a quarter of the bytes.
    assert_eq!(hops(s, split(3 * GIB, GIB), &ONE_POD), 750);
    // All of them.
    assert_eq!(hops(s, split(0, GIB), &ONE_POD), 3_000);
    // None of them: the tensor pairs are on one node.
    assert_eq!(hops(s, split(GIB, 0), &ONE_POD), 0);
    // Nothing moves.
    assert_eq!(hops(s, split(0, 0), &TWO_PODS), 0);
    // A dimension of degree 1 has no pairs and no share: Pipeline's
    // bytes do not dilute Data's.
    let with_idle_pipeline = profile(&[
        (ParallelDim::Data, Collective::AllReduce, GIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, 100 * GIB),
    ]);
    assert_eq!(hops(s, with_idle_pipeline, &ONE_POD), 3_000);
}

#[test]
fn hops_uses_ring_neighbours_or_a_chain() {
    let topology = tree();
    let context = ctx(&topology);
    let snapshot = empty_snapshot(&topology);
    // Three stages on GPUs 0, 4 and 8: 0→4 is 1 switch, 4→8 is 3 and
    // 8→0 is 3.
    let s = shape(1, 3, 1, 1, 1);
    let with = |collective| {
        let comm = profile(&[(ParallelDim::Pipeline, collective, GIB)]);
        let j = job(&topology, s, Some(comm.clone()), any_h100());
        terms::hops(&context, &s, &comm, &slots_on(&snapshot, &j, &[0, 4, 8]))
    };
    // Point to point: stage k to stage k + 1 only. (1 + 3) / 2.
    assert_eq!(with(Collective::PointToPoint), 2_000);
    // A ring closes back: (1 + 3 + 3) / 3 = 2.333.
    assert_eq!(with(Collective::AllGather), 2_333);
}

#[test]
fn hops_charges_unreachable_pairs() {
    // On the mini cluster node 0 is on plane 0 and node 4 on plane 1.
    let m = mini();
    let s = shape(1, 1, 2, 1, 1);
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)]);
    let j = job(&m.topology, s, Some(comm.clone()), any_h100());
    let snapshot = empty_snapshot(&m.topology);
    let context = ctx(&m.topology);
    let hops = |ids: &[u32]| terms::hops(&context, &s, &comm, &slots_on(&snapshot, &j, ids));
    assert_eq!(hops(&[0, 16]), 255_000);
    assert_eq!(terms::UNREACHABLE_HOPS, 255);
    // Reachable: rg0 to rg1 through one spine is 3 switches.
    assert_eq!(hops(&[0, 8]), 3_000);
    // A rank with no slot is charged the same.
    assert_eq!(hops(&[0]), 255_000);
}

#[test]
fn oversub_crossings_counts_groups_that_leave_their_leaf() {
    let topology = tree();
    let snapshot = empty_snapshot(&topology);
    let crossings = |j: &Job, ids: &[u32]| {
        terms::oversub_crossings(
            &topology,
            &j.plan,
            &j.request.shape,
            &j.request.comm,
            &slots_on(&snapshot, j, ids),
        )
    };
    let even = two_by_two(&topology);
    // Under one edge switch nothing crosses, on one node or two.
    assert_eq!(crossings(&even, &ONE_NODE), 0);
    assert_eq!(crossings(&even, &ONE_EDGE), 0);
    // Two data groups cross, with half the bytes.
    assert_eq!(crossings(&even, &ONE_POD), 1_000);
    assert_eq!(crossings(&even, &TWO_PODS), 1_000);

    // Data alone has all the bytes.
    let data_only = job(
        &topology,
        shape(2, 1, 2, 1, 1),
        Some(profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)])),
        any_h100(),
    );
    assert_eq!(crossings(&data_only, &ONE_POD), 2_000);
    // No traffic, no crossings.
    let silent = job(&topology, shape(2, 1, 2, 1, 1), None, any_h100());
    assert_eq!(crossings(&silent, &TWO_PODS), 0);

    // tp 1, dp 4 over two edges: the one data group crosses, however
    // many of its ranks are on each side.
    let ring = job(
        &topology,
        shape(1, 1, 4, 1, 1),
        Some(profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)])),
        any_h100(),
    );
    assert_eq!(crossings(&ring, &[0, 1, 2, 8]), 1_000);
    assert_eq!(crossings(&ring, &[0, 4, 5, 6]), 0);
}

#[test]
fn fragmentation_counts_broken_domains_and_stranded_gpus() {
    let topology = tree();
    let j = two_by_two(&topology);
    let frag = |snapshot: &ClusterSnapshot, overlay: &Overlay, ids: &[u32], spares: &[u32]| {
        terms::fragmentation(
            snapshot,
            overlay,
            &slots_on(snapshot, &j, ids),
            &gpus(spares.iter().copied()),
        )
    };
    let idle = empty_snapshot(&topology);
    let none = Overlay::new(&topology);
    // A fully free node taken whole: broken, nothing stranded.
    assert_eq!(frag(&idle, &none, &[0, 1, 2, 3], &[]), 1_000);
    // Half taken: broken, two stranded.
    assert_eq!(frag(&idle, &none, &[0, 1], &[]), 1_002);
    // A spare breaks a domain as much as a rank does.
    assert_eq!(frag(&idle, &none, &[0, 1], &[4]), 1_002 + 1_003);
    assert_eq!(frag(&idle, &none, &[0, 1], &[2]), 1_001);

    // Node 0 already runs another job on GPU 3: not fully free, so
    // nothing is broken. Three were free; two are taken.
    let busy = snapshot_with(
        &topology,
        vec![],
        vec![running("other", &gpus([3]), &[])],
        vec![],
    );
    assert_eq!(frag(&busy, &none, &[0, 1], &[]), 1);
    // Finishing the node off costs nothing.
    assert_eq!(frag(&busy, &none, &[0, 1, 2], &[]), 0);

    // GPU 2 was taken in the overlay earlier in the cycle.
    let mut overlay = Overlay::new(&topology);
    let h100 = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    overlay.take(&topology, gpu(2), h100);
    assert_eq!(frag(&idle, &overlay, &[0, 1], &[]), 1);
    assert_eq!(frag(&busy, &overlay, &[0, 1], &[]), 0);

    // A node with a quarantined GPU is not fully free either.
    let broken = snapshot_with(
        &topology,
        vec![common::record(
            ComponentRef::Gpu(gpu(3)),
            HealthState::Quarantined,
        )],
        vec![],
        vec![],
    );
    assert_eq!(frag(&broken, &none, &[0, 1], &[]), 1);
    // Nothing chosen, nothing broken.
    assert_eq!(frag(&idle, &none, &[], &[]), 0);
}

#[test]
fn health_risk_adds_up_gpus_and_nics() {
    let topology = tree();
    let j = two_by_two(&topology);
    let snapshot = snapshot_with(
        &topology,
        vec![
            record_risk(ComponentRef::Gpu(gpu(0)), HealthState::Healthy, 10),
            record_risk(ComponentRef::Gpu(gpu(1)), HealthState::Suspect, 20),
            record_risk(ComponentRef::Gpu(gpu(4)), HealthState::Healthy, 7),
            // Every NIC of node 0 carries some risk; NIC 0 the least, so
            // it is still the one chosen.
            record_risk(ComponentRef::Nic(NicId::new(0)), HealthState::Healthy, 5),
            record_risk(ComponentRef::Nic(NicId::new(1)), HealthState::Healthy, 9),
            record_risk(ComponentRef::Nic(NicId::new(2)), HealthState::Healthy, 9),
            record_risk(ComponentRef::Nic(NicId::new(3)), HealthState::Healthy, 9),
        ],
        vec![],
        vec![],
    );
    let slots = slots_on(&snapshot, &j, &ONE_NODE);
    assert!(slots.iter().all(|s| s.nic == Some(NicId::new(0))));
    // GPUs: 10 + 20. NIC 0 serves all four ranks: 4 × 5.
    assert_eq!(terms::health_risk(&snapshot, &slots, &[]), 50);
    // The spare on GPU 4 adds its own risk and no NIC.
    assert_eq!(terms::health_risk(&snapshot, &slots, &gpus([4])), 57);
    assert_eq!(terms::health_risk(&snapshot, &[], &[]), 0);
    // A rank with no NIC adds its GPU only.
    let bare = [common::slot(0, 0, None)];
    assert_eq!(terms::health_risk(&snapshot, &bare, &[]), 10);
}

#[test]
fn rail_misalignment_applies_to_rail_aligned_plans_only() {
    let m = mini();
    let s = shape(1, 1, 2, 1, 1);
    // GPU 0 is on rail 0 and GPU 6 on rail 1, on different nodes.
    let slots = [common::slot(0, 0, Some(0)), common::slot(1, 6, Some(3))];
    let aligned = [common::slot(0, 0, Some(0)), common::slot(1, 4, Some(2))];
    let moving = job(
        &m.topology,
        s,
        Some(profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)])),
        any_h100(),
    );
    assert!(moving.plan.rail_aligned);
    assert_eq!(
        terms::rail_misalignment(&m.topology, &moving.plan, &s, &slots),
        10_000
    );
    assert_eq!(
        terms::rail_misalignment(&m.topology, &moving.plan, &s, &aligned),
        0
    );
    // The same ranks for a job whose data dimension moves nothing.
    let still = job(&m.topology, s, None, any_h100());
    assert!(!still.plan.rail_aligned);
    assert_eq!(
        terms::rail_misalignment(&m.topology, &still.plan, &s, &slots),
        0
    );
}

/// The request of one replica of an inference workload of 2-GPU replicas.
fn replica_request() -> PlacementRequest {
    let serve = workload(
        "serve",
        WorkloadKind::Inference,
        vec![role("replica", 3, 2, Some(shape(2, 1, 1, 1, 1)), None)],
        any_h100(),
        SparePolicy::NONE,
    );
    match plan_workload(&serve).unwrap() {
        WorkloadPlan::Replicas { request, .. } => request,
        other => panic!("expected replicas, got {other:?}"),
    }
}

#[test]
fn spread_counts_sibling_replicas_nearby() {
    let topology = tree();
    let request = replica_request();
    let filters = FilterSet::compile(&topology, &request, &PlacementConfig::default()).unwrap();
    let snapshot = empty_snapshot(&topology);
    let slots: Vec<RankSlot> = [0, 1]
        .into_iter()
        .map(|g| RankSlot {
            rank: g,
            role: "replica".into(),
            gpu: gpu(g),
            nic: choose_nic(&snapshot, &filters, gpu(g)),
        })
        .collect();
    let spread = |request: &PlacementRequest, replicas: &[Vec<GpuId>]| {
        terms::spread(&topology, request, &slots, replicas)
    };

    assert_eq!(spread(&request, &[]), 0);
    // On the same node: same edge and same NVLink domain.
    assert_eq!(spread(&request, &[gpus([2, 3])]), 1_100);
    // On the other node of the edge.
    assert_eq!(spread(&request, &[gpus([4, 5])]), 1_000);
    // Under another edge, or in another pod.
    assert_eq!(spread(&request, &[gpus([8, 9])]), 0);
    assert_eq!(spread(&request, &[gpus([16, 17])]), 0);
    // A replica counts once however many of its GPUs are near; a GPU the
    // topology does not have is ignored.
    assert_eq!(spread(&request, &[gpus([2, 3, 4, 5]), gpus([999])]), 1_100);
    assert_eq!(
        spread(
            &request,
            &[gpus([2, 3]), gpus([4, 5]), gpus([6, 7]), gpus([8, 9])]
        ),
        3_000 + 100
    );

    // Zero for every other kind of workload.
    for kind in [
        WorkloadKind::Training,
        WorkloadKind::Batch,
        WorkloadKind::Interactive,
    ] {
        let mut other = request.clone();
        other.kind = kind;
        assert_eq!(spread(&other, &[gpus([2, 3])]), 0, "{kind:?}");
    }

    // Through `score`, with the Spread bias: weight 300.
    let plan =
        topsched_placement::shape_planner::plan(&topology, &request, &PlacementConfig::default())
            .unwrap();
    let s = score(
        &ctx(&topology),
        &snapshot,
        &Overlay::new(&topology),
        &plan,
        &request.shape,
        &request,
        &CandidateParts {
            ranks: &slots,
            spares: &[],
        },
        &Weights::for_bias(PlacementBias::Spread),
        &[gpus([2, 3]), gpus([4, 5])],
        None,
    );
    assert_eq!(s.get(Spread), 2_100);
    // Fragmentation: node 0 broken, two stranded, at weight 100.
    assert_eq!(s.get(Fragmentation), 1_002);
    assert_eq!(s.total, 300 * 2_100 + 100 * 1_002);
}

#[test]
fn perf_is_the_step_estimate_in_microseconds() {
    let topology = tree();
    let context = ctx(&topology);
    let j = two_by_two(&topology);
    let snapshot = empty_snapshot(&topology);
    let mut estimator = Estimator::new(&context);
    let mut perf = |ids: &[u32]| {
        terms::perf(
            &mut estimator,
            &j.request.shape,
            &j.request.comm,
            &slots_on(&snapshot, &j, ids),
        )
    };
    // One node: both all-reduces are rings of two on NVLink at
    // 7 200 000 Mbps and 80 %: 2 000 + 1 GiB / 720 = 1 493 308 ns each,
    // 2 986 616 ns together.
    assert_eq!(perf(&ONE_NODE), 2_986);
    // It agrees with the performance model everywhere, and compact is
    // strictly faster.
    let mut last = 0;
    for ids in [ONE_NODE, ONE_EDGE, ONE_POD, TWO_PODS] {
        let direct = estimate(&context, &j.request.shape, &j.request.comm, &gpus(ids)).unwrap();
        assert_eq!(perf(&ids), direct.total_ns / 1_000);
        assert!(perf(&ids) > last, "{ids:?}");
        last = perf(&ids);
    }
    // An incomplete placement cannot be estimated.
    assert_eq!(perf(&[0, 1]), u64::MAX);

    // Through `score`: only with a weight and an estimator.
    let slots = slots_on(&snapshot, &j, &ONE_NODE);
    let parts = CandidateParts {
        ranks: &slots,
        spares: &[],
    };
    let weights = Weights {
        perf: 3,
        ..Weights::default()
    };
    let overlay = Overlay::new(&topology);
    let mut estimator = Estimator::new(&context);
    let with = score(
        &context,
        &snapshot,
        &overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        &parts,
        &weights,
        &[],
        Some(&mut estimator),
    );
    assert_eq!(with.get(Perf), 2_986);
    assert_eq!(with.total, 200_000 + 3 * 2_986);
    // An estimator with the default weight of 0: Perf is not computed.
    let without = score(
        &context,
        &snapshot,
        &overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        &parts,
        &Weights::default(),
        &[],
        Some(&mut estimator),
    );
    assert!(!without.terms.contains_key(&Perf));
    assert_eq!(without.total, 200_000);
}

#[test]
fn perf_of_an_unreachable_placement_saturates() {
    let m = mini();
    let s = shape(1, 1, 2, 1, 1);
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)]);
    let j = job(&m.topology, s, Some(comm), any_h100());
    let snapshot = empty_snapshot(&m.topology);
    let context = ctx(&m.topology);
    let mut estimator = Estimator::new(&context);
    let slots = slots_on(&snapshot, &j, &[0, 16]);
    assert_eq!(
        terms::perf(&mut estimator, &j.request.shape, &j.request.comm, &slots),
        u64::MAX
    );
    let weights = Weights {
        perf: 1,
        ..Weights::default()
    };
    let s = score(
        &context,
        &snapshot,
        &Overlay::new(&m.topology),
        &j.plan,
        &j.request.shape,
        &j.request,
        &CandidateParts {
            ranks: &slots,
            spares: &[],
        },
        &weights,
        &[],
        Some(&mut estimator),
    );
    assert_eq!(s.total, u64::MAX);
}
