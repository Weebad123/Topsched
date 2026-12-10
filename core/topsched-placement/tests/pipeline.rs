//! The pipeline end to end: plan, split, map, reserve, spare, score,
//! commit.
//!
//! Three things are asserted here that no single module can show:
//!
//! * **Overflow checks.** Both kinds a pipeline has: blocks of ranks that
//!   overflow a child domain make the splitter move on to another
//!   dimension, and numbers that overflow their integer types are caught
//!   at every stage instead of wrapping.
//! * **Random selections.** Hundreds of random jobs on random cluster
//!   states are split and mapped, and every mapping is checked by a
//!   validator written independently of the mapper. The count of
//!   validator failures must be zero.
//! * **Commit.** What comes out of the pipeline is an allocation the
//!   indexes accept.

mod common;

use std::sync::Arc;

use common::{
    any_h100, data_comm, empty_snapshot, gpu, hgx, job, mini, nvlink_domains_in, profile,
    record_risk, running, selection_of, shape, slot, snapshot_with, split_selection, try_job,
    workload_id, Job, GIB, MIB,
};
use topsched_index::{ClusterSnapshot, IndexConfig};
use topsched_model::allocation::Allocation;
use topsched_model::constraints::{Constraints, GpuSelector, IsolationLevel};
use topsched_model::gpu::{GpuModel, GpuSlice};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability};
use topsched_model::ids::{Attempt, DomainId, Epoch, GpuId, NicId, Revision};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::shape::{Collective, ParallelDim};
use topsched_model::topology::TopologyLevel;
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_placement::bandwidth::reservations;
use topsched_placement::rank_map::affinity::{choose_nic, gpus_per_node};
use topsched_placement::rank_map::min_cut::{crossing_groups, split};
use topsched_placement::rank_map::Axis;
use topsched_placement::scoring::{score, CandidateParts};
use topsched_placement::spares;
use topsched_placement::{
    map_ranks, Candidate, FilterSet, GangPlacement, MapScratch, Overlay, PlacementConfig,
    PlacementError, RankSlot, ScoreTerm, Selection, Weights, MALFORMED_INPUT,
};
use topsched_topology::generators::{
    fat_tree, nvl72_su, FabricParams, FatTreeParams, Nvl72SuParams,
};
use topsched_topology::Topology;

fn share(bp: u32) -> PlacementConfig {
    PlacementConfig {
        cross_domain_share_bp: bp,
        ..PlacementConfig::default()
    }
}

fn map(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    j: &Job,
    selection: &Selection,
) -> Result<Vec<RankSlot>, Reason> {
    map_ranks(
        snapshot,
        overlay,
        &j.filters,
        &j.plan,
        &j.request.shape,
        &j.request,
        selection,
        &mut MapScratch::new(),
    )
}

// ---------------------------------------------------------------------
// End to end
// ---------------------------------------------------------------------

#[test]
fn a_job_goes_from_request_to_committed_allocation() {
    // tp 8 × dp 4 on an HGX pod of 2 units of 4 nodes, with one unit
    // half full: the job has to span both.
    let topology = hgx(2, 4);
    let units = topology.domains_at(TopologyLevel::Leaf).to_vec();
    let other = running("other", &common::gpus(0..16), &[]);
    let snapshot = snapshot_with(&topology, vec![], vec![other.clone()], vec![]);
    let overlay = Overlay::new(&topology);
    let j = job(
        &topology,
        shape(8, 1, 4, 1, 1),
        Some(data_comm(GIB)),
        any_h100(),
    );

    // Split: unit 0 has two nodes free and unit 1 four. Neither holds
    // all 32 GPUs; Data is the only dimension to cut, in blocks of 8.
    let free =
        |unit| overlay.effective_free(&snapshot, unit, &GpuModel::H100Sxm, &j.request.workload);
    assert_eq!((free(units[0]), free(units[1])), (16, 32));
    let selection = split_selection(
        &topology,
        &j,
        topology.root(),
        &[(units[0], 16), (units[1], 32)],
    )
    .unwrap();
    // The larger unit comes first and takes all four blocks it can; the
    // job needs only four, so unit 0 is not used at all.
    assert_eq!(selection.parts.len(), 1);
    assert_eq!(selection.parts[0].child, units[1]);

    // Force the span: give unit 1 room for three blocks only.
    let selection = split_selection(
        &topology,
        &j,
        topology.root(),
        &[(units[0], 16), (units[1], 24)],
    )
    .unwrap();
    assert_eq!(
        selection
            .parts
            .iter()
            .map(|p| (p.child, p.ranks.len()))
            .collect::<Vec<_>>(),
        [(units[1], 24), (units[0], 8)]
    );

    // Map: unit 1's nodes 4–6 take data ranks 0–2; unit 0's first free
    // node, node 2, takes data rank 3.
    let slots = map(&snapshot, &overlay, &j, &selection).unwrap();
    let expected: Vec<u32> = (32..56).chain(16..24).collect();
    assert_eq!(
        slots.iter().map(|s| s.gpu.get()).collect::<Vec<_>>(),
        expected
    );

    // Reserve: every rank has a data peer in the other unit. Unit 1:
    // 24 × 400 000 × 10 % = 960 000 Mbps over 32 uplinks = 30 000 each;
    // unit 0: 8 × 400 000 × 10 % = 320 000 over 32 = 10 000 each.
    let config = share(1_000);
    let bandwidth = reservations(
        &snapshot,
        &overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        &slots,
        &config,
    )
    .unwrap();
    assert_eq!(bandwidth.len(), 64);
    for (unit, mbps) in [(units[0], 10_000), (units[1], 30_000)] {
        for link in topology.uplinks(unit) {
            let held = bandwidth.iter().find(|r| r.link() == link).unwrap();
            assert_eq!(held.mbps(), mbps, "{link}");
        }
    }

    // Spares: unit 1 holds the most ranks; its one node without ranks is
    // node 7, GPUs 56–63.
    let mut chosen = Vec::new();
    spares::choose(
        &snapshot,
        &overlay,
        &j.filters,
        &j.plan,
        &slots,
        2,
        &mut chosen,
    )
    .unwrap();
    assert_eq!(chosen, common::gpus([56, 57]));

    // Score.
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let parts = CandidateParts {
        ranks: &slots,
        spares: &chosen,
    };
    let breakdown = score(
        &ctx,
        &snapshot,
        &overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        &parts,
        &Weights::default(),
        &[],
        None,
    );
    // Data ring per tensor rank: nodes 4→5→6 are 1 switch apart, 6→2 and
    // 2→4 cross units, 3 switches: (1 + 1 + 3 + 3) / 4 = 2, with half
    // the bytes: 1 000.
    assert_eq!(breakdown.get(ScoreTerm::Hops), 1_000);
    // All 8 data groups leave their unit, with half the bytes.
    assert_eq!(breakdown.get(ScoreTerm::OversubCrossings), 4_000);
    // Five fully free nodes are touched (four by ranks, node 7 by the
    // spares, which leave 6 of its GPUs free).
    assert_eq!(breakdown.get(ScoreTerm::Fragmentation), 5_006);
    assert_eq!(breakdown.get(ScoreTerm::RailMisalignment), 0);
    assert_eq!(breakdown.total, 100 * 1_000 + 400 * 4_000 + 200 * 5_006);

    // Candidate, allocation, commit.
    let candidate = Candidate::new(
        &topology,
        "worker",
        topology.root(),
        slots.clone(),
        bandwidth.clone(),
        chosen.clone(),
        breakdown,
    )
    .unwrap();
    assert_eq!(candidate.partitions().len(), 4);
    let placement = GangPlacement {
        workload: workload_id("job"),
        candidates: vec![candidate],
    };
    let allocation = placement
        .into_allocation("job-1".parse().unwrap(), Attempt::ZERO, Epoch::ZERO)
        .unwrap();
    assert_eq!(
        allocation.rank_gpus(),
        expected.iter().map(|&g| gpu(g)).collect::<Vec<_>>()
    );
    assert_eq!(allocation.bandwidth(), bandwidth);
    let committed = snapshot_with(&topology, vec![], vec![other, allocation], vec![]);
    assert!(committed.check().is_empty());
    assert_eq!(
        committed.free(topology.root(), &GpuModel::H100Sxm),
        64 - 16 - 32 - 2
    );
    // Nothing along the way touched the overlay or the first snapshot.
    assert!(overlay.taken().is_empty());
    assert!(snapshot.check().is_empty());
}

// ---------------------------------------------------------------------
// Overflow checks
// ---------------------------------------------------------------------

/// tp 8 × pp 2 × dp 4 = 64 GPUs on four HGX units of two nodes.
fn four_small_units() -> (Arc<Topology>, Job) {
    let topology = hgx(4, 2);
    let comm = profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, GIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, MIB),
        (ParallelDim::Data, Collective::AllReduce, GIB),
    ]);
    let j = job(&topology, shape(8, 2, 4, 1, 1), Some(comm), any_h100());
    (topology, j)
}

#[test]
fn pipeline_overflow_falls_through_to_the_data_dimension() {
    let (topology, j) = four_small_units();
    let units = topology.domains_at(TopologyLevel::Leaf).to_vec();
    let s = j.request.shape;
    // Pipeline moves the fewest bytes, so it is the first dimension to
    // cut. But a pipeline block is 64 / 2 = 32 GPUs and a unit has 16:
    // every block overflows. Data blocks are 64 / 4 = 16: one per unit.
    assert_eq!(j.plan.cut_order, [ParallelDim::Pipeline, ParallelDim::Data]);
    let capacity: Vec<(DomainId, u32)> = units.iter().map(|&u| (u, 16)).collect();
    let parts = split(&j.plan, &s, &capacity).unwrap();
    assert_eq!(parts.len(), 4);
    for (index, (unit, ranks)) in parts.iter().enumerate() {
        assert_eq!(*unit, units[index]);
        assert_eq!(ranks.len(), 16);
        // Data block d: ranks t + 8(d + 4p) for both stages p.
        let d = index as u32;
        let expected: Vec<u32> = (0..2)
            .flat_map(|p| (0..8).map(move |t| t + 8 * (d + 4 * p)))
            .collect();
        assert_eq!(ranks, &expected);
    }
    // The cut left every pipeline pair inside one unit, and split every
    // data group.
    assert_eq!(
        crossing_groups(&j.plan, &s, &parts, ParallelDim::Pipeline),
        0
    );
    assert_eq!(crossing_groups(&j.plan, &s, &parts, ParallelDim::Tensor), 0);
    assert_eq!(crossing_groups(&j.plan, &s, &parts, ParallelDim::Data), 16);

    // The mapping keeps it so: stage 0 and stage 1 of a data rank are
    // neighbouring nodes of one unit.
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let selection = selection_of(&topology, topology.root(), parts);
    let slots = map(&snapshot, &overlay, &j, &selection).unwrap();
    let unit_of = |rank: u32| {
        topology
            .gpu_ancestor(slots[rank as usize].gpu, TopologyLevel::Leaf)
            .unwrap()
    };
    for (a, b) in Axis::of(&s, ParallelDim::Pipeline).pairs(64, false) {
        assert_eq!(unit_of(a), unit_of(b), "stages {a} and {b}");
    }
    for (a, b) in Axis::of(&s, ParallelDim::Data).pairs(64, true) {
        assert_ne!(unit_of(a), unit_of(b), "data ranks {a} and {b}");
    }

    // With one unit's capacity short by a GPU, its data block overflows
    // too, and nothing can be cut: 63 GPUs of room do not hold 64, and
    // even 16 + 16 + 16 + 23 = 71 do not hold a fourth whole block.
    let mut short = capacity.clone();
    short[2].1 = 15;
    assert_eq!(
        split(&j.plan, &s, &short),
        Err(ReasonCode::InsufficientCapacity)
    );
    short[3].1 = 23;
    assert_eq!(
        split(&j.plan, &s, &short),
        Err(ReasonCode::InsufficientCapacity)
    );
    // A unit with room for a second block takes it.
    short[3].1 = 32;
    let uneven = split(&j.plan, &s, &short).unwrap();
    assert_eq!(
        uneven
            .iter()
            .map(|(unit, ranks)| (*unit, ranks.len()))
            .collect::<Vec<_>>(),
        [(units[3], 32), (units[0], 16), (units[1], 16)]
    );
}

#[test]
fn pipeline_blocks_are_used_when_they_fit() {
    // The same job on two units of four nodes: a pipeline block of 32
    // fits a unit, so Pipeline, the cheapest dimension, is the one cut.
    let topology = hgx(2, 4);
    let units = topology.domains_at(TopologyLevel::Leaf).to_vec();
    let (_, j) = four_small_units();
    let s = j.request.shape;
    let parts = split(&j.plan, &s, &[(units[0], 32), (units[1], 32)]).unwrap();
    assert_eq!(
        parts,
        vec![
            (units[0], (0..32).collect()),
            (units[1], (32..64).collect())
        ]
    );
    assert_eq!(
        crossing_groups(&j.plan, &s, &parts, ParallelDim::Pipeline),
        32
    );
    assert_eq!(crossing_groups(&j.plan, &s, &parts, ParallelDim::Data), 0);
}

#[test]
fn rank_offsets_that_overflow_are_caught_by_the_mapper() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    let mut j = job(&m.topology, shape(2, 1, 2, 1, 1), None, any_h100());
    let selection = common::whole(&m.topology, m.site, m.leaves[0], 4);

    // The largest offset that leaves room for four ranks.
    j.request.rank_offset = u32::MAX - 4;
    let slots = map(&snapshot, &overlay, &j, &selection).unwrap();
    assert_eq!(
        slots.iter().map(|s| s.rank).collect::<Vec<_>>(),
        [u32::MAX - 4, u32::MAX - 3, u32::MAX - 2, u32::MAX - 1]
    );
    // One more would wrap the last rank round to zero.
    for offset in [u32::MAX - 3, u32::MAX] {
        j.request.rank_offset = offset;
        let reason = map(&snapshot, &overlay, &j, &selection).unwrap_err();
        assert_eq!(reason.code, ReasonCode::ConstraintUnsatisfiable);
        assert!(
            reason.detail.starts_with(MALFORMED_INPUT),
            "{}",
            reason.detail
        );
        assert!(reason.detail.contains("overflows"), "{}", reason.detail);
        // The request's own validation says the same.
        assert_eq!(
            j.request.validate(),
            Err(PlacementError::Overflow("rank offsets"))
        );
    }

    // Ranks at the top of the integer range in a selection do not wrap
    // into valid ones.
    j.request.rank_offset = 0;
    let mut wild = selection.clone();
    wild.parts[0].ranks = vec![0, 1, u32::MAX - 1, u32::MAX];
    let reason = map(&snapshot, &overlay, &j, &wild).unwrap_err();
    assert!(
        reason.detail.contains("not a whole tensor group"),
        "{}",
        reason.detail
    );
}

#[test]
fn capacities_that_overflow_are_caught_by_the_splitter() {
    let s = shape(2, 2, 4, 1, 1);
    let j = job(&hgx(1, 2), s, None, any_h100());
    let d = DomainId::new;
    // Capacities whose sum overflows a u32, and one that is not a whole
    // number of tensor groups at the very top of the range.
    let parts = split(
        &j.plan,
        &s,
        &[(d(1), u32::MAX), (d(2), u32::MAX), (d(3), u32::MAX)],
    );
    assert_eq!(parts, Ok(vec![(d(1), (0..16).collect())]));
    // Many small children whose capacities add up past the job without
    // any holding a block: no wrap-around makes them look large.
    let crumbs: Vec<(DomainId, u32)> = (0..64).map(|i| (d(i), 3)).collect();
    assert_eq!(
        split(&j.plan, &s, &crumbs),
        Err(ReasonCode::InsufficientCapacity)
    );
}

#[test]
fn bandwidth_that_overflows_is_refused_not_wrapped() {
    // NICs that claim the largest bandwidth a u64 holds. Two ranks under
    // each of two edge switches: the demand of an edge is twice u64::MAX
    // before the share is applied.
    let params = FatTreeParams {
        gpus_per_node: 2,
        fabric: FabricParams {
            nic_bandwidth_mbps: u64::MAX,
            ..FabricParams::default()
        },
        ..FatTreeParams::default()
    };
    let topology = Arc::new(fat_tree::generate(&params).unwrap());
    let edges = topology.domains_at(TopologyLevel::Leaf).to_vec();
    let snapshot = empty_snapshot(&topology);
    let mut overlay = Overlay::new(&topology);
    // GPUs 0, 1 are node 0 (edge 0); GPUs 4, 5 are node 2 (edge 1).
    let slots = [
        slot(0, 0, Some(0)),
        slot(1, 1, Some(0)),
        slot(2, 4, Some(4)),
        slot(3, 5, Some(4)),
    ];
    let j = job(
        &topology,
        shape(1, 1, 4, 1, 1),
        Some(profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)])),
        any_h100(),
    );
    let with = |overlay: &Overlay, bp| {
        reservations(
            &snapshot,
            overlay,
            &j.plan,
            &j.request.shape,
            &j.request,
            &slots,
            &share(bp),
        )
    };

    // Full share: 2 × u64::MAX Mbps over two uplinks is u64::MAX each.
    // It does not wrap to something small; it is refused.
    let reason = with(&overlay, 10_000).unwrap_err();
    assert_eq!(
        (reason.code, reason.level, reason.domain),
        (
            ReasonCode::BandwidthExceeded,
            Some(TopologyLevel::Leaf),
            Some(edges[0])
        )
    );
    assert!(
        reason.detail.contains(&u64::MAX.to_string()),
        "{}",
        reason.detail
    );
    // One basis point of it is still about 3.7 × 10¹⁵ Mbps.
    assert_eq!(
        with(&overlay, 1).unwrap_err().code,
        ReasonCode::BandwidthExceeded
    );
    // A share of zero reserves nothing.
    assert_eq!(with(&overlay, 0), Ok(vec![]));

    // An overlay that has saturated a link leaves no room on it, and the
    // subtraction does not wrap.
    let uplink = topology.uplinks(edges[0])[0];
    let huge = topsched_model::allocation::BandwidthReservation::new(uplink, u64::MAX).unwrap();
    overlay.add_bandwidth(&[huge, huge]);
    assert_eq!(overlay.extra_mbps(uplink), u64::MAX);
    assert_eq!(with(&overlay, 1).unwrap_err().domain, Some(edges[0]));
}

#[test]
fn spares_and_scores_do_not_overflow() {
    let topology = hgx(1, 2);
    let snapshot = snapshot_with(
        &topology,
        // Every GPU and NIC at the highest risk.
        (0..16)
            .flat_map(|i| {
                [
                    record_risk(ComponentRef::Gpu(gpu(i)), HealthState::Healthy, 1_000),
                    record_risk(
                        ComponentRef::Nic(NicId::new(i)),
                        HealthState::Healthy,
                        1_000,
                    ),
                ]
            })
            .collect(),
        vec![],
        vec![],
    );
    let overlay = Overlay::new(&topology);
    let unit = topology.domains_at(TopologyLevel::Leaf)[0];
    let j = job(
        &topology,
        shape(8, 1, 1, 1, 1),
        Some(data_comm(GIB)),
        any_h100(),
    );
    let slots = map(
        &snapshot,
        &overlay,
        &j,
        &common::whole(&topology, unit, unit, 8),
    )
    .unwrap();

    // The most spares that can be asked for: refused, not wrapped, and
    // without trying to make room for four billion GPUs.
    let mut out = Vec::new();
    let reason = spares::choose(
        &snapshot,
        &overlay,
        &j.filters,
        &j.plan,
        &slots,
        u32::MAX,
        &mut out,
    )
    .unwrap_err();
    assert_eq!(
        (reason.code, reason.detail.as_str()),
        (ReasonCode::InsufficientCapacity, "spares")
    );
    assert!(out.is_empty() && out.capacity() < 1_000);

    // Weights at the top of the range: the total stops at u64::MAX.
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let weights = Weights {
        health_risk: u64::MAX,
        ..Weights::default()
    };
    let s = score(
        &ctx,
        &snapshot,
        &overlay,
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
    // 8 GPUs and 8 rank NICs at 1 000 each.
    assert_eq!(s.get(ScoreTerm::HealthRisk), 16_000);
    assert_eq!(s.total, u64::MAX);
}

#[test]
fn bandwidth_summed_across_roles_overflows_into_an_error() {
    // Two roles each reserve more than half a u64 on one link: adding
    // them up when the gang is merged is caught.
    let m = mini();
    let hold =
        |mbps| topsched_model::allocation::BandwidthReservation::new(m.fabric[0], mbps).unwrap();
    let candidate = |role: &str, rank, gpu_id| {
        let mut s = slot(rank, gpu_id, None);
        s.role = role.into();
        Candidate::new(
            &m.topology,
            role,
            m.site,
            vec![s],
            vec![hold(u64::MAX / 2 + 1)],
            vec![],
            Default::default(),
        )
        .unwrap()
    };
    let placement = GangPlacement {
        workload: workload_id("job"),
        candidates: vec![candidate("a", 0, 0), candidate("b", 1, 1)],
    };
    assert_eq!(
        placement.into_allocation("job-1".parse().unwrap(), Attempt::ZERO, Epoch::ZERO),
        Err(PlacementError::Overflow("bandwidth on one link"))
    );
}

// ---------------------------------------------------------------------
// Random selections, checked by an independent validator
// ---------------------------------------------------------------------

/// A small deterministic generator (xorshift64*), so that a failure can
/// be reproduced from its seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 33) as u32 % n
    }

    fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u32) as usize]
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i as u32 + 1) as usize);
        }
    }
}

/// A cluster the random jobs run on, the GPUs they ask for and the
/// tensor degrees worth trying on it.
struct Arena {
    name: &'static str,
    topology: Arc<Topology>,
    selector: GpuSelector,
    tensor_degrees: &'static [u32],
}

fn arenas() -> Vec<Arena> {
    let racks = Nvl72SuParams {
        num_sus: 2,
        racks_per_su: 2,
        trays_per_rack: 3,
        leaves_per_rail: 2,
        spines_per_rail: 2,
        ..Nvl72SuParams::default()
    };
    let tree = FatTreeParams {
        gpus_per_node: 4,
        ..FatTreeParams::default()
    };
    vec![
        Arena {
            name: "hgx: 3 units of 4 nodes of 8",
            topology: hgx(3, 4),
            selector: GpuSelector::Model(GpuModel::H100Sxm),
            tensor_degrees: &[1, 2, 4, 8],
        },
        Arena {
            // A rack is one NVLink domain of 3 trays of 4: tp 8 and 12
            // span trays.
            name: "racks: 2 units of 2 racks of 12",
            topology: Arc::new(nvl72_su::generate(&racks).unwrap()),
            selector: GpuSelector::Model(GpuModel::Gb200),
            tensor_degrees: &[1, 2, 3, 4, 8, 12],
        },
        Arena {
            name: "fat tree: 8 edges of 2 nodes of 4",
            topology: Arc::new(fat_tree::generate(&tree).unwrap()),
            selector: GpuSelector::Model(GpuModel::H100Sxm),
            tensor_degrees: &[1, 2, 4],
        },
        Arena {
            // Two models, two planes and an unlabelled node.
            name: "mini",
            topology: mini().topology,
            selector: GpuSelector::MinMemory { mib: 1 },
            tensor_degrees: &[1, 2, 4],
        },
    ]
}

/// A random cluster state: held GPUs, health records and an overlay.
struct World {
    snapshot: ClusterSnapshot,
    overlay: Overlay,
    records: Vec<HealthRecord>,
    others: Vec<Allocation>,
}

fn world(rng: &mut Rng, topology: &Arc<Topology>) -> World {
    let held_percent = rng.pick(&[0, 0, 10, 30, 60]);
    let sick_percent = rng.pick(&[0, 0, 5, 15]);
    let mut held = Vec::new();
    let mut records = Vec::new();
    for device in topology.gpus() {
        if rng.chance(held_percent) {
            held.push(device.id);
        }
        if rng.chance(sick_percent) {
            let state = rng.pick(&[
                HealthState::Quarantined,
                HealthState::Degraded,
                HealthState::Suspect,
            ]);
            let risk = rng.below(1_001) as u16;
            records.push(record_risk(ComponentRef::Gpu(device.id), state, risk));
        } else if rng.chance(10) {
            let risk = rng.below(200) as u16;
            records.push(record_risk(
                ComponentRef::Gpu(device.id),
                HealthState::Healthy,
                risk,
            ));
        }
    }
    for nic in topology.nics() {
        if rng.chance(sick_percent) {
            let state = rng.pick(&[HealthState::Quarantined, HealthState::Degraded]);
            records.push(record_risk(
                ComponentRef::Nic(nic.id()),
                state,
                rng.below(500) as u16,
            ));
        }
    }
    let others = if held.is_empty() {
        vec![]
    } else {
        vec![running("other", &held, &[])]
    };
    let snapshot = snapshot_with(topology, records.clone(), others.clone(), vec![]);

    // Some free GPUs were taken earlier in the cycle.
    let mut overlay = Overlay::new(topology);
    let taken_percent = rng.pick(&[0, 0, 5, 20]);
    for device in topology.gpus() {
        if snapshot.occupancy(device.id).is_free() && rng.chance(taken_percent) {
            let model = overlay.model_index(device.spec.model()).unwrap();
            overlay.take(topology, device.id, model);
        }
    }
    World {
        snapshot,
        overlay,
        records,
        others,
    }
}

/// The whole tensor groups of `tp` that `domain` has room for, counted
/// the slow, obvious way: usable GPUs per node, in whole groups; or, for
/// a group larger than a node, usable GPUs of the domain.
fn groups_in(world: &World, filters: &FilterSet, domain: DomainId, tp: u32) -> u32 {
    let topology = world.snapshot.topology();
    let isolated = |d| filters.isolation_ok(&world.snapshot, &world.overlay, d);
    if filters.isolation() == IsolationLevel::ExclusiveNvlinkDomain && !isolated(domain) {
        return 0;
    }
    let per_node: Vec<u32> = topology
        .nodes_in(domain)
        .iter()
        .map(|&id| topology.node(id).unwrap())
        .map(|node| {
            if filters.isolation() == IsolationLevel::ExclusiveNode && !isolated(node.domain()) {
                return 0;
            }
            node.gpus()
                .iter()
                .filter(|&&g| filters.gpu_ok(&world.snapshot, &world.overlay, g).is_ok())
                .count() as u32
        })
        .collect();
    if tp as usize <= gpus_per_node(topology, domain) {
        per_node.iter().map(|usable| usable / tp).sum()
    } else {
        per_node.iter().sum::<u32>() / tp
    }
}

/// Everything wrong with a mapping, in words. Empty for a correct one.
///
/// Written against the documented contract of `map_ranks`, not against
/// its code: it shares nothing with the mapper but the filters.
fn validate(world: &World, j: &Job, selection: &Selection, slots: &[RankSlot]) -> Vec<String> {
    let topology = world.snapshot.topology();
    let (total, tp) = (j.plan.total_gpus, j.plan.required_group);
    let offset = j.request.rank_offset;
    let mut wrong = Vec::new();

    // 1. One slot per rank, in order, with the offset and the role.
    if slots.len() != total as usize {
        wrong.push(format!("{} slots for {total} ranks", slots.len()));
        return wrong;
    }
    for (local, slot) in (0u32..).zip(slots) {
        if slot.rank != offset + local {
            wrong.push(format!("slot {local} has rank {}", slot.rank));
        }
        if slot.role != j.request.role {
            wrong.push(format!("rank {local} has role {}", slot.role));
        }
    }

    // 2. No GPU twice.
    let mut seen: Vec<GpuId> = slots.iter().map(|s| s.gpu).collect();
    seen.sort_unstable();
    if seen.windows(2).any(|w| w[0] == w[1]) {
        wrong.push("a GPU is used by two ranks".into());
    }

    // Which part each local rank belongs to.
    let mut part_of = vec![usize::MAX; total as usize];
    for (index, part) in selection.parts.iter().enumerate() {
        for &rank in &part.ranks {
            part_of[rank as usize] = index;
        }
    }

    for (local, slot) in (0u32..).zip(slots) {
        let device = topology.gpu(slot.gpu).unwrap();
        let node = topology.node(device.node).unwrap();
        // 3. Every GPU passes the filters and the isolation.
        if let Err(code) = j.filters.gpu_ok(&world.snapshot, &world.overlay, slot.gpu) {
            wrong.push(format!(
                "rank {local}: GPU {} fails gpu_ok with {code}",
                slot.gpu
            ));
        }
        if !j
            .filters
            .isolation_ok(&world.snapshot, &world.overlay, node.domain())
        {
            wrong.push(format!("rank {local}: GPU {} breaks isolation", slot.gpu));
        }
        // 4. Every GPU is in its part's child, in a listed NVLink domain.
        let part = &selection.parts[part_of[local as usize]];
        let child_level = topology.domain(part.child).unwrap().level();
        if topology.gpu_ancestor(slot.gpu, child_level) != Some(part.child) {
            wrong.push(format!(
                "rank {local}: GPU {} is outside child {}",
                slot.gpu, part.child
            ));
        }
        if !part.nvlink_domains.contains(&device.nvlink_domain) {
            wrong.push(format!(
                "rank {local}: NVLink domain {} was not offered",
                device.nvlink_domain
            ));
        }
        // 5. The NIC is the one choose_nic gives, and is a usable NIC of
        //    the GPU.
        if slot.nic != choose_nic(&world.snapshot, &j.filters, slot.gpu) {
            wrong.push(format!(
                "rank {local}: NIC {:?} is not the chosen one",
                slot.nic
            ));
        }
        if let Some(nic) = slot.nic {
            let own = topology.nics_of(slot.gpu).contains(&nic);
            let alive = world.snapshot.health().nic(nic).0 != Placeability::Excluded;
            let plane_ok = j
                .filters
                .plane()
                .is_none_or(|plane| topology.nic(nic).unwrap().plane() == plane);
            if !(own && alive && plane_ok) {
                wrong.push(format!(
                    "rank {local}: NIC {nic} is not usable by GPU {}",
                    slot.gpu
                ));
            }
        }
    }

    // 6. A tensor group shares an NVLink domain, and a node when it fits
    //    one.
    for (index, group) in slots.chunks(tp as usize).enumerate() {
        let first = topology.gpu(group[0].gpu).unwrap();
        let fits_node = tp as usize <= gpus_per_node(topology, first.nvlink_domain);
        for slot in group {
            let device = topology.gpu(slot.gpu).unwrap();
            if device.nvlink_domain != first.nvlink_domain {
                wrong.push(format!("tensor group {index} spans NVLink domains"));
            }
            if fits_node && device.node != first.node {
                wrong.push(format!(
                    "tensor group {index} spans nodes though it fits one"
                ));
            }
        }
    }

    // 7. Each part fills its NVLink domains in the order given, and
    //    opens the next only when the one before has no room for another
    //    group.
    for part in &selection.parts {
        let position = |rank: u32| {
            let domain = topology
                .gpu(slots[rank as usize].gpu)
                .unwrap()
                .nvlink_domain;
            part.nvlink_domains.iter().position(|&d| d == domain)
        };
        let order: Vec<Option<usize>> = part
            .ranks
            .iter()
            .step_by(tp as usize)
            .map(|&r| position(r))
            .collect();
        if !order.is_sorted() {
            wrong.push(format!(
                "child {}: NVLink domains are not filled in order",
                part.child
            ));
        }
        let Some(&Some(last)) = order.last() else {
            continue;
        };
        for (index, &domain) in part.nvlink_domains[..last].iter().enumerate() {
            let placed = order.iter().filter(|&&p| p == Some(index)).count() as u32;
            let room = groups_in(world, &j.filters, domain, tp);
            if placed != room {
                wrong.push(format!(
                    "child {}: NVLink domain {domain} got {placed} groups and has room for {room}",
                    part.child
                ));
            }
        }
    }
    wrong
}

/// What became of the random jobs on one arena.
#[derive(Debug, Default)]
struct Tally {
    tried: u32,
    /// The planner or the splitter said no: nothing to map.
    unplaceable: u32,
    mapped: u32,
    /// Mapped with rail-aligned offsets in play.
    aligned: u32,
    /// Mapped across more than one child.
    spanning: u32,
    committed: u32,
    failures: Vec<String>,
}

fn run_arena(arena: &Arena, seed: u64, rounds: u32) -> Tally {
    let topology = &arena.topology;
    let mut rng = Rng(seed);
    let mut tally = Tally::default();
    let ctx = PerfContext::new(topology, PerfParams::default()).unwrap();
    let leaves = topology.domains_at(TopologyLevel::Leaf).to_vec();
    let mut scratch = MapScratch::new();

    for round in 0..rounds {
        tally.tried += 1;
        let world = world(&mut rng, topology);
        let fail = |tally: &mut Tally, what: String| {
            tally
                .failures
                .push(format!("{} seed {seed} round {round}: {what}", arena.name));
        };

        // A random job.
        let tp = rng.pick(arena.tensor_degrees);
        let s = shape(
            tp,
            rng.pick(&[1, 1, 2, 3]),
            rng.below(6) + 1,
            1,
            rng.pick(&[1, 1, 2]),
        );
        let comm = profile(&[
            (ParallelDim::Tensor, Collective::AllReduce, GIB),
            (ParallelDim::Context, Collective::AllGather, MIB),
            (
                ParallelDim::Data,
                Collective::AllReduce,
                rng.pick(&[0, GIB]),
            ),
            (
                ParallelDim::Pipeline,
                Collective::PointToPoint,
                rng.pick(&[0, MIB, 4 * GIB]),
            ),
        ]);
        let isolation = rng.pick(&[
            IsolationLevel::Shared,
            IsolationLevel::Shared,
            IsolationLevel::Shared,
            IsolationLevel::ExclusiveNode,
            IsolationLevel::ExclusiveNvlinkDomain,
        ]);
        let constraints = Constraints::new(
            arena.selector.clone(),
            GpuSlice::Whole,
            vec![],
            vec![],
            None,
            isolation,
            None,
            None,
        );
        let Ok(mut j) = try_job(topology, s, Some(comm), constraints) else {
            tally.unplaceable += 1;
            continue;
        };
        j.request.rank_offset = rng.pick(&[0, 0, 0, 5, 1_000]);

        // Split it across the leaf domains by what each has room for.
        let capacity: Vec<(DomainId, u32)> = leaves
            .iter()
            .map(|&leaf| {
                let groups: u32 = nvlink_domains_in(topology, leaf)
                    .iter()
                    .map(|&d| groups_in(&world, &j.filters, d, tp))
                    .sum();
                (leaf, groups * tp)
            })
            .collect();
        let Ok(assignment) = split(&j.plan, &s, &capacity) else {
            tally.unplaceable += 1;
            continue;
        };
        // The split must hand out every rank once, within capacity.
        let mut all: Vec<u32> = assignment.iter().flat_map(|(_, r)| r.clone()).collect();
        all.sort_unstable();
        if all != (0..s.world_size()).collect::<Vec<_>>() {
            fail(&mut tally, "the split lost or repeated ranks".into());
            continue;
        }
        for (child, ranks) in &assignment {
            let room = capacity.iter().find(|(c, _)| c == child).unwrap().1;
            if ranks.len() as u32 > room {
                fail(
                    &mut tally,
                    format!("child {child} got {} ranks for {room}", ranks.len()),
                );
            }
        }

        // The NVLink domains of a child in ID order, or shuffled.
        let mut selection = selection_of(topology, topology.root(), assignment);
        if rng.chance(50) {
            for part in &mut selection.parts {
                rng.shuffle(&mut part.nvlink_domains);
            }
        }

        // Map. The capacities were exact, so mapping must succeed.
        let taken_before = world.overlay.taken().len();
        let mapped = map_ranks(
            &world.snapshot,
            &world.overlay,
            &j.filters,
            &j.plan,
            &s,
            &j.request,
            &selection,
            &mut scratch,
        );
        let slots = match mapped {
            Ok(slots) => slots,
            Err(reason) => {
                fail(
                    &mut tally,
                    format!("mapping failed with room to spare: {reason:?}"),
                );
                continue;
            }
        };
        for what in validate(&world, &j, &selection, &slots) {
            fail(&mut tally, what);
        }
        if world.overlay.taken().len() != taken_before {
            fail(&mut tally, "the mapper took GPUs in the overlay".into());
        }
        // The same inputs give the same mapping, scratch or no scratch.
        if map(&world.snapshot, &world.overlay, &j, &selection).as_ref() != Ok(&slots) {
            fail(&mut tally, "mapping twice gave two answers".into());
        }
        tally.mapped += 1;
        tally.aligned += u32::from(j.plan.rail_aligned);
        tally.spanning += u32::from(selection.parts.len() > 1);

        // The rest of the pipeline accepts the mapping.
        let config = share(rng.pick(&[0, 100, 1_000, 5_000]));
        let bandwidth = reservations(
            &world.snapshot,
            &world.overlay,
            &j.plan,
            &s,
            &j.request,
            &slots,
            &config,
        );
        match &bandwidth {
            Ok(held) => {
                if !held.windows(2).all(|w| w[0].link() < w[1].link()) {
                    fail(&mut tally, "reservations are not sorted by link".into());
                }
                if world.snapshot.bandwidth().can_reserve(held).is_err() {
                    fail(&mut tally, "reservations exceed the ledger".into());
                }
            }
            Err(reason) if reason.code == ReasonCode::BandwidthExceeded => {}
            Err(reason) => fail(&mut tally, format!("bandwidth failed oddly: {reason:?}")),
        }
        let mut chosen = Vec::new();
        let wanted = rng.below(4);
        let spared = spares::choose(
            &world.snapshot,
            &world.overlay,
            &j.filters,
            &j.plan,
            &slots,
            wanted,
            &mut chosen,
        );
        match spared {
            Ok(()) => {
                let bad = chosen.len() != wanted as usize
                    || chosen.iter().any(|&g| {
                        slots.iter().any(|s| s.gpu == g)
                            || world.snapshot.gpu_health(g).0 != Placeability::Placeable
                            || j.filters
                                .gpu_ok(&world.snapshot, &world.overlay, g)
                                .is_err()
                    });
                if bad {
                    fail(&mut tally, format!("bad spares {chosen:?}"));
                }
            }
            Err(reason) if reason.detail == "spares" => chosen.clear(),
            Err(reason) => fail(&mut tally, format!("spares failed oddly: {reason:?}")),
        }
        let breakdown = score(
            &ctx,
            &world.snapshot,
            &world.overlay,
            &j.plan,
            &s,
            &j.request,
            &CandidateParts {
                ranks: &slots,
                spares: &chosen,
            },
            &Weights::default(),
            &[],
            None,
        );
        let candidate = Candidate::new(
            topology,
            "worker",
            topology.root(),
            slots.clone(),
            bandwidth.unwrap_or_default(),
            chosen,
            breakdown,
        );
        let candidate = match candidate {
            Ok(candidate) => candidate,
            Err(error) => {
                fail(&mut tally, format!("the candidate was refused: {error}"));
                continue;
            }
        };

        // Commit it beside what was already running. Ranks must start at
        // zero for an allocation, so only jobs without an offset go on.
        if j.request.rank_offset != 0 {
            continue;
        }
        let placement = GangPlacement {
            workload: workload_id("job"),
            candidates: vec![candidate],
        };
        let allocation =
            match placement.into_allocation("job-1".parse().unwrap(), Attempt::ZERO, Epoch::ZERO) {
                Ok(allocation) => allocation,
                Err(error) => {
                    fail(&mut tally, format!("the allocation was refused: {error}"));
                    continue;
                }
            };
        let mut allocations = world.others.clone();
        allocations.push(allocation);
        let committed = ClusterSnapshot::from_parts(
            Arc::clone(topology),
            Arc::new(IndexConfig::default()),
            Revision::ZERO,
            world.records.clone(),
            allocations,
            vec![],
        );
        match committed {
            Ok(committed) if committed.check().is_empty() => tally.committed += 1,
            Ok(_) => fail(&mut tally, "the committed snapshot is inconsistent".into()),
            Err(error) => fail(
                &mut tally,
                format!("the indexes refused the allocation: {error}"),
            ),
        }
    }
    tally
}

#[test]
fn random_selections_map_with_zero_validator_failures() {
    const ROUNDS: u32 = 400;
    let mut failures = Vec::new();
    let (mut mapped, mut aligned, mut spanning, mut committed) = (0, 0, 0, 0);
    for (index, arena) in arenas().iter().enumerate() {
        let tally = run_arena(arena, 0x9E37_79B9_7F4A_7C15 ^ (index as u64 + 1), ROUNDS);
        println!(
            "{}: {} tried, {} unplaceable, {} mapped ({} rail aligned, {} spanning children), \
             {} committed, {} validator failures",
            arena.name,
            tally.tried,
            tally.unplaceable,
            tally.mapped,
            tally.aligned,
            tally.spanning,
            tally.committed,
            tally.failures.len()
        );
        assert_eq!(tally.tried, ROUNDS);
        // Each arena must really have been exercised.
        assert!(
            tally.mapped >= ROUNDS / 4,
            "{}: only {} mapped",
            arena.name,
            tally.mapped
        );
        mapped += tally.mapped;
        aligned += tally.aligned;
        spanning += tally.spanning;
        committed += tally.committed;
        failures.extend(tally.failures);
    }
    assert!(aligned >= 100, "only {aligned} rail-aligned mappings");
    assert!(spanning >= 100, "only {spanning} mappings across children");
    assert!(committed >= 300, "only {committed} committed allocations");
    println!(
        "{mapped} random selections mapped; {} validator failures",
        failures.len()
    );
    assert_eq!(
        failures.len(),
        0,
        "validator failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn the_validator_catches_broken_mappings() {
    // A validator that never fails proves nothing: break a good mapping
    // in each way and see that it notices.
    let topology = hgx(2, 2);
    let world = World {
        snapshot: snapshot_with(
            &topology,
            vec![],
            vec![running("other", &common::gpus([31]), &[])],
            vec![],
        ),
        overlay: Overlay::new(&topology),
        records: vec![],
        others: vec![],
    };
    let units = topology.domains_at(TopologyLevel::Leaf).to_vec();
    // tp 4 × dp 6 = 24 GPUs. Unit 0 (nodes 0, 1) has room for four groups
    // and unit 1 for three: two on node 2 and, GPU 31 being held, one on
    // node 3. Unit 0 takes data ranks 0–3 and unit 1 data ranks 4–5.
    let j = job(&topology, shape(4, 1, 6, 1, 1), None, any_h100());
    let selection = split_selection(
        &topology,
        &j,
        topology.root(),
        &[(units[0], 16), (units[1], 12)],
    )
    .unwrap();
    let good = map(&world.snapshot, &world.overlay, &j, &selection).unwrap();
    assert_eq!(
        good.iter().map(|s| s.gpu.get()).collect::<Vec<_>>(),
        (0..24).collect::<Vec<_>>()
    );
    assert_eq!(
        validate(&world, &j, &selection, &good),
        Vec::<String>::new()
    );

    let broken = |change: &dyn Fn(&mut Vec<RankSlot>), needle: &str| {
        let mut slots = good.clone();
        change(&mut slots);
        let wrong = validate(&world, &j, &selection, &slots);
        assert!(
            wrong.iter().any(|w| w.contains(needle)),
            "expected {needle:?} among {wrong:?}"
        );
    };
    let set_gpus = |slots: &mut [RankSlot], first: u32| {
        for (slot, id) in slots.iter_mut().zip(first..) {
            slot.gpu = gpu(id);
            slot.nic = Some(NicId::new(id - id % 2));
        }
    };
    broken(
        &|s| {
            s.pop();
        },
        "slots for 24 ranks",
    );
    broken(&|s| s[3].rank = 9, "has rank 9");
    broken(&|s| s[3].role = "ps".into(), "has role ps");
    broken(&|s| s[1].gpu = s[0].gpu, "used by two ranks");
    // GPU 31 is held by another job.
    broken(&|s| s[23].gpu = gpu(31), "fails gpu_ok");
    // Rank 0 belongs to unit 0; GPU 28 is in unit 1.
    broken(&|s| s[0].gpu = gpu(28), "outside child");
    broken(&|s| s[0].nic = None, "not the chosen one");
    broken(&|s| s[0].nic = Some(NicId::new(5)), "not the chosen one");
    broken(&|s| s[0].nic = Some(NicId::new(5)), "not usable by GPU");
    // One GPU of a tensor group on another node.
    broken(&|s| s[3].gpu = gpu(28), "spans NVLink domains");
    // The first group on node 1 and the third on node 0: the part's
    // NVLink domains are visited out of order.
    broken(
        &|s| {
            set_gpus(&mut s[0..4], 8);
            set_gpus(&mut s[8..12], 0);
        },
        "not filled in order",
    );
    // Unit 1's second group on node 3 while node 2 still has a block
    // free: the next domain was opened too early.
    broken(&|s| set_gpus(&mut s[20..24], 24), "has room for 2");
}
