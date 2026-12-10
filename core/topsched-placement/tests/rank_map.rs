//! Picking GPUs and NICs, rail alignment, splitting and mapping.
//!
//! See `common::Mini` and `common::hgx` for the clusters. On the mini
//! cluster GPUs `4n .. 4n + 4` are node `n`; GPUs `4n` and `4n + 1` share
//! NIC `2n` on rail 0, and `4n + 2` and `4n + 3` share NIC `2n + 1` on
//! rail 1.

mod common;

use std::sync::Arc;

use common::{
    any_h100, by_id, data_comm, empty_snapshot, gpu, gpus, hgx, job, mini, nvlink_domains_in,
    profile, record, record_risk, running, shape, slot, snapshot_with, split_selection,
    training_request, whole, Job, Mini, Rules, GIB, MIB,
};
use topsched_index::ClusterSnapshot;
use topsched_model::constraints::{Constraints, GpuSelector, IsolationLevel};
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{DomainId, NicId, PlaneId};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::shape::{Collective, ParallelDim, ParallelismShape};
use topsched_model::topology::TopologyLevel;
use topsched_placement::rank_map::affinity::{choose_nic, local_index, pick_in_nvlink_domain};
use topsched_placement::rank_map::min_cut::{crossing_groups, split};
use topsched_placement::rank_map::rail_align::{offsets_for, rail_alignment_bp};
use topsched_placement::{
    map_ranks, FilterSet, MapScratch, Overlay, PlacementConfig, PlacementPlan, RankSlot, Selection,
    SelectionPart, MALFORMED_INPUT,
};
use topsched_topology::generators::{dual_plane, nvl72_su, DualPlaneParams, Nvl72SuParams};
use topsched_topology::Topology;

fn h100_filters(topology: &Topology, constraints: Constraints) -> FilterSet {
    let request = training_request(shape(1, 1, 1, 1, 1), None, constraints);
    FilterSet::compile(topology, &request, &PlacementConfig::default()).unwrap()
}

/// Three NVL72-style racks of 3 trays of 4 GB200s: GPUs `12r .. 12r + 12`
/// are rack `r`, one NVLink domain; tray `t` of the cluster is GPUs
/// `4t .. 4t + 4`.
fn small_racks() -> Arc<Topology> {
    let params = Nvl72SuParams {
        racks_per_su: 3,
        trays_per_rack: 3,
        leaves_per_rail: 3,
        ..Nvl72SuParams::default()
    };
    Arc::new(nvl72_su::generate(&params).unwrap())
}

fn gb200() -> Constraints {
    Constraints::for_gpu(GpuSelector::Model(GpuModel::Gb200))
}

// ---------------------------------------------------------------------
// affinity::choose_nic and local_index
// ---------------------------------------------------------------------

#[test]
fn choose_nic_takes_the_nic_on_the_gpus_pcie_switch() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let filters = h100_filters(&m.topology, any_h100());
    let chosen: Vec<Option<u32>> = (0..12)
        .map(|g| choose_nic(&snapshot, &filters, gpu(g)).map(NicId::get))
        .collect();
    let expected: Vec<Option<u32>> = (0..12).map(|g| Some(g / 2)).collect();
    assert_eq!(chosen, expected);
}

#[test]
fn choose_nic_respects_health_and_the_plane() {
    let m = mini();
    // NIC 0 (GPUs 0, 1) is out; NIC 1 (GPUs 2, 3) is degraded but usable.
    let snapshot = snapshot_with(
        &m.topology,
        vec![
            record(ComponentRef::Nic(NicId::new(0)), HealthState::Quarantined),
            record(ComponentRef::Nic(NicId::new(1)), HealthState::Degraded),
        ],
        vec![],
        vec![],
    );
    let open = h100_filters(&m.topology, any_h100());
    assert_eq!(choose_nic(&snapshot, &open, gpu(0)), None);
    assert_eq!(choose_nic(&snapshot, &open, gpu(1)), None);
    assert_eq!(choose_nic(&snapshot, &open, gpu(2)), Some(NicId::new(1)));

    // Node 0 is on plane 0 and node 4 on plane 1.
    let plane_1 = h100_filters(
        &m.topology,
        Rules {
            plane: Some(PlaneId::new(1)),
            ..Rules::default()
        }
        .h100(),
    );
    assert_eq!(choose_nic(&snapshot, &plane_1, gpu(4)), None);
    assert_eq!(
        choose_nic(&snapshot, &plane_1, gpu(16)),
        Some(NicId::new(8))
    );
    assert_eq!(choose_nic(&snapshot, &open, gpu(16)), Some(NicId::new(8)));
}

#[test]
fn choose_nic_prefers_placeable_then_risk_then_plane_then_id() {
    // Dual plane: GPU g of a node has NIC 2g on plane 0 and NIC 2g + 1 on
    // plane 1. GPUs 0 and 1 share a PCIe switch, so GPU 0 can use NICs
    // 0 and 2 (plane 0) and 1 and 3 (plane 1).
    let topology = Arc::new(dual_plane::generate(&DualPlaneParams::default()).unwrap());
    let nics: Vec<u32> = topology.nics_of(gpu(0)).iter().map(|n| n.get()).collect();
    assert_eq!(nics, [0, 2, 1, 3]);
    let filters = h100_filters(&topology, any_h100());
    let choose = |records| {
        let snapshot = snapshot_with(&topology, records, vec![], vec![]);
        choose_nic(&snapshot, &filters, gpu(0)).map(NicId::get)
    };
    let nic = |id| ComponentRef::Nic(NicId::new(id));

    // All equal: the lower plane, then the lower ID.
    assert_eq!(choose(vec![]), Some(0));
    // Excluded NICs are skipped.
    assert_eq!(
        choose(vec![record(nic(0), HealthState::Quarantined)]),
        Some(2)
    );
    // Placeable beats Avoid, even on a higher plane.
    assert_eq!(
        choose(vec![
            record(nic(0), HealthState::Degraded),
            record(nic(2), HealthState::Suspect),
        ]),
        Some(1)
    );
    // Lower risk beats lower plane.
    assert_eq!(
        choose(vec![
            record_risk(nic(0), HealthState::Healthy, 30),
            record_risk(nic(2), HealthState::Healthy, 20),
            record_risk(nic(1), HealthState::Healthy, 10),
            record_risk(nic(3), HealthState::Healthy, 10),
        ]),
        Some(1)
    );
    // Lower plane beats lower ID: NIC 2 (plane 0) over NIC 1 (plane 1).
    assert_eq!(
        choose(vec![record_risk(nic(0), HealthState::Healthy, 5)]),
        Some(2)
    );
    // Avoid NICs are still used when nothing better is left.
    assert_eq!(
        choose(vec![
            record(nic(0), HealthState::Quarantined),
            record(nic(2), HealthState::Quarantined),
            record(nic(1), HealthState::Quarantined),
            record(nic(3), HealthState::Degraded),
        ]),
        Some(3)
    );

    // Pinned to plane 1.
    let pinned = h100_filters(
        &topology,
        Rules {
            plane: Some(PlaneId::new(1)),
            ..Rules::default()
        }
        .h100(),
    );
    let snapshot = empty_snapshot(&topology);
    assert_eq!(choose_nic(&snapshot, &pinned, gpu(0)), Some(NicId::new(1)));
}

#[test]
fn local_index_is_the_position_on_the_node() {
    let m = mini();
    let on_mini: Vec<u8> = (0..20).map(|g| local_index(&m.topology, gpu(g))).collect();
    let expected: Vec<u8> = (0..20).map(|g| g % 4).collect();
    assert_eq!(on_mini, expected);

    let pod = hgx(1, 2);
    assert_eq!(local_index(&pod, gpu(0)), 0);
    assert_eq!(local_index(&pod, gpu(7)), 7);
    assert_eq!(local_index(&pod, gpu(13)), 5);
}

#[test]
#[should_panic(expected = "ID 99 does not belong to this topology")]
fn local_index_rejects_a_foreign_gpu() {
    let _ = local_index(&mini().topology, gpu(99));
}

// ---------------------------------------------------------------------
// affinity::pick_in_nvlink_domain
// ---------------------------------------------------------------------

/// Picks on the mini cluster with H100 filters.
fn pick(
    m: &Mini,
    snapshot: &ClusterSnapshot,
    constraints: Constraints,
    domain: DomainId,
    groups: u32,
    size: u32,
    offsets: Option<&[u8]>,
) -> Result<Vec<u32>, ReasonCode> {
    let filters = h100_filters(&m.topology, constraints);
    let overlay = Overlay::new(&m.topology);
    let mut out = Vec::new();
    pick_in_nvlink_domain(
        snapshot, &overlay, &filters, domain, groups, size, offsets, &mut out,
    )?;
    Ok(out.iter().map(|g| g.get()).collect())
}

#[test]
fn pick_fills_whole_groups_in_id_order() {
    let m = mini();
    let idle = empty_snapshot(&m.topology);
    let on = |groups, size| pick(&m, &idle, any_h100(), m.nvl[0], groups, size, None);
    assert_eq!(on(1, 4), Ok(vec![0, 1, 2, 3]));
    assert_eq!(on(2, 2), Ok(vec![0, 1, 2, 3]));
    assert_eq!(on(1, 2), Ok(vec![0, 1]));
    assert_eq!(on(4, 1), Ok(vec![0, 1, 2, 3]));
    assert_eq!(on(1, 3), Ok(vec![0, 1, 2]));
    // Nothing asked, nothing picked.
    assert_eq!(on(0, 4), Ok(vec![]));
    assert_eq!(on(3, 0), Ok(vec![]));
}

#[test]
fn pick_skips_gpus_that_fail_the_filters() {
    let m = mini();
    // GPU 1 is held by another job.
    let busy = snapshot_with(
        &m.topology,
        vec![],
        vec![running("other", &gpus([1]), &[])],
        vec![],
    );
    let on = |groups, size| pick(&m, &busy, any_h100(), m.nvl[0], groups, size, None);
    assert_eq!(on(1, 2), Ok(vec![0, 2]));
    assert_eq!(on(1, 3), Ok(vec![0, 2, 3]));
    // Three usable GPUs make one group of two, not two.
    assert_eq!(on(2, 2), Err(ReasonCode::InsufficientCapacity));
    assert_eq!(on(1, 4), Err(ReasonCode::InsufficientCapacity));

    // The overlay counts as much as an allocation.
    let idle = empty_snapshot(&m.topology);
    let filters = h100_filters(&m.topology, any_h100());
    let mut overlay = Overlay::new(&m.topology);
    let h100 = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    overlay.take(&m.topology, gpu(0), h100);
    let mut out = Vec::new();
    pick_in_nvlink_domain(&idle, &overlay, &filters, m.nvl[0], 1, 3, None, &mut out).unwrap();
    assert_eq!(out, gpus([1, 2, 3]));
}

#[test]
fn pick_prefers_a_usable_nic_then_low_risk_then_low_id() {
    let m = mini();
    // More usable GPUs than needed, so the preference decides.
    let with = |records| snapshot_with(&m.topology, records, vec![], vec![]);
    let two = |snapshot: &ClusterSnapshot| pick(&m, snapshot, any_h100(), m.nvl[0], 1, 2, None);

    // All equal: the lowest IDs.
    assert_eq!(two(&with(vec![])), Ok(vec![0, 1]));
    // GPUs 0 and 1 have no usable NIC: the others first.
    let no_nic = with(vec![record(
        ComponentRef::Nic(NicId::new(0)),
        HealthState::Quarantined,
    )]);
    assert_eq!(two(&no_nic), Ok(vec![2, 3]));
    // They are still used when the group needs them.
    assert_eq!(
        pick(&m, &no_nic, any_h100(), m.nvl[0], 1, 3, None),
        Ok(vec![0, 2, 3])
    );
    // Lower risk first; the group still comes out in ID order.
    let risky = with(vec![
        record_risk(ComponentRef::Gpu(gpu(0)), HealthState::Healthy, 40),
        record_risk(ComponentRef::Gpu(gpu(1)), HealthState::Healthy, 10),
        record_risk(ComponentRef::Gpu(gpu(2)), HealthState::Healthy, 30),
        record_risk(ComponentRef::Gpu(gpu(3)), HealthState::Healthy, 20),
    ]);
    assert_eq!(two(&risky), Ok(vec![1, 3]));
    assert_eq!(
        pick(&m, &risky, any_h100(), m.nvl[0], 1, 3, None),
        Ok(vec![1, 2, 3])
    );
    // A NIC beats risk: GPU 2 and 3 have one, whatever their risk.
    let both = with(vec![
        record(ComponentRef::Nic(NicId::new(0)), HealthState::Quarantined),
        record_risk(ComponentRef::Gpu(gpu(2)), HealthState::Healthy, 900),
        record_risk(ComponentRef::Gpu(gpu(3)), HealthState::Healthy, 900),
    ]);
    assert_eq!(two(&both), Ok(vec![2, 3]));
}

#[test]
fn pick_with_aligned_offsets_takes_exactly_those_positions() {
    let m = mini();
    let idle = empty_snapshot(&m.topology);
    let at = |snapshot: &ClusterSnapshot, offsets: &[u8]| {
        pick(
            &m,
            snapshot,
            any_h100(),
            m.nvl[1],
            1,
            offsets.len() as u32,
            Some(offsets),
        )
    };
    assert_eq!(at(&idle, &[2, 3]), Ok(vec![6, 7]));
    assert_eq!(at(&idle, &[0, 1]), Ok(vec![4, 5]));
    // In the order given, not in ID order.
    assert_eq!(at(&idle, &[3, 0]), Ok(vec![7, 4]));

    // GPU 5 is held: the block that needs it cannot be had, though two
    // other GPUs are free.
    let busy = snapshot_with(
        &m.topology,
        vec![],
        vec![running("other", &gpus([5]), &[])],
        vec![],
    );
    assert_eq!(at(&busy, &[0, 1]), Err(ReasonCode::InsufficientCapacity));
    assert_eq!(at(&busy, &[2, 3]), Ok(vec![6, 7]));
    // A position the node does not have, with nothing refused.
    assert_eq!(at(&idle, &[4, 5]), Err(ReasonCode::RailAlignmentImpossible));
    // The offsets must number the group size.
    assert_eq!(
        pick(&m, &idle, any_h100(), m.nvl[1], 1, 2, Some(&[0, 1, 2])),
        Err(ReasonCode::RailAlignmentImpossible)
    );
    // One node gives one aligned group.
    assert_eq!(
        pick(&m, &idle, any_h100(), m.nvl[1], 2, 2, Some(&[0, 1])),
        Err(ReasonCode::RailAlignmentImpossible)
    );
}

#[test]
fn pick_reports_why_it_fell_short() {
    let m = mini();
    let idle = empty_snapshot(&m.topology);
    // A group larger than the whole domain.
    assert_eq!(
        pick(&m, &idle, any_h100(), m.nvl[0], 1, 5, None),
        Err(ReasonCode::NoNvlinkDomainFits)
    );
    // Node 3 holds B200s: the first refusal is the model.
    assert_eq!(
        pick(&m, &idle, any_h100(), m.nvl[3], 1, 1, None),
        Err(ReasonCode::ConstraintUnsatisfiable)
    );
    // A quarantined node: the first refusal is health.
    let node_0 = m.topology.gpu(gpu(0)).unwrap().node;
    let down = snapshot_with(
        &m.topology,
        vec![record(ComponentRef::Node(node_0), HealthState::InRepair)],
        vec![],
        vec![],
    );
    assert_eq!(
        pick(&m, &down, any_h100(), m.nvl[0], 1, 1, None),
        Err(ReasonCode::HealthExcluded)
    );
    // Node 0 is on plane 0 only.
    let plane_1 = Rules {
        plane: Some(PlaneId::new(1)),
        ..Rules::default()
    }
    .h100();
    assert_eq!(
        pick(&m, &idle, plane_1, m.nvl[0], 1, 1, None),
        Err(ReasonCode::PlaneUnavailable)
    );
    // Outside the required domain.
    let elsewhere = Rules {
        require: vec![by_id(m.leaves[1])],
        ..Rules::default()
    }
    .h100();
    assert_eq!(
        pick(&m, &idle, elsewhere, m.nvl[0], 1, 1, None),
        Err(ReasonCode::ConstraintUnsatisfiable)
    );
}

#[test]
fn pick_honours_isolation() {
    let m = mini();
    let exclusive = |isolation| {
        Rules {
            isolation,
            ..Rules::default()
        }
        .h100()
    };
    // GPU 3 of node 0 runs another job.
    let busy = snapshot_with(
        &m.topology,
        vec![],
        vec![running("other", &gpus([3]), &[])],
        vec![],
    );
    for isolation in [
        IsolationLevel::ExclusiveNode,
        IsolationLevel::ExclusiveNvlinkDomain,
    ] {
        assert_eq!(
            pick(&m, &busy, exclusive(isolation), m.nvl[0], 1, 2, None),
            Err(ReasonCode::IsolationUnavailable),
            "{isolation:?}"
        );
        assert_eq!(
            pick(
                &m,
                &busy,
                exclusive(isolation),
                m.nvl[0],
                1,
                2,
                Some(&[0, 1])
            ),
            Err(ReasonCode::IsolationUnavailable),
            "{isolation:?}"
        );
        // An untouched node is fine.
        assert_eq!(
            pick(&m, &busy, exclusive(isolation), m.nvl[1], 1, 2, None),
            Ok(vec![4, 5]),
            "{isolation:?}"
        );
    }
    // Shared isolation does not mind.
    assert_eq!(
        pick(
            &m,
            &busy,
            exclusive(IsolationLevel::Shared),
            m.nvl[0],
            1,
            2,
            None
        ),
        Ok(vec![0, 1])
    );
}

#[test]
fn pick_appends_and_leaves_out_alone_on_failure() {
    let m = mini();
    let idle = empty_snapshot(&m.topology);
    let filters = h100_filters(&m.topology, any_h100());
    let overlay = Overlay::new(&m.topology);
    let mut out = gpus([90, 91]);
    pick_in_nvlink_domain(&idle, &overlay, &filters, m.nvl[2], 1, 2, None, &mut out).unwrap();
    assert_eq!(out, gpus([90, 91, 8, 9]));
    let failed = pick_in_nvlink_domain(&idle, &overlay, &filters, m.nvl[2], 3, 2, None, &mut out);
    assert_eq!(failed, Err(ReasonCode::InsufficientCapacity));
    assert_eq!(out, gpus([90, 91, 8, 9]));
    let failed = pick_in_nvlink_domain(
        &idle,
        &overlay,
        &filters,
        m.nvl[2],
        1,
        2,
        Some(&[2, 9]),
        &mut out,
    );
    assert_eq!(failed, Err(ReasonCode::RailAlignmentImpossible));
    assert_eq!(out, gpus([90, 91, 8, 9]));
    // Nothing was taken anywhere.
    assert!(overlay.taken().is_empty());
}

#[test]
fn pick_in_a_multi_node_nvlink_domain() {
    let topology = small_racks();
    let racks = topology.domains_at(TopologyLevel::NvlinkDomain).to_vec();
    assert_eq!(racks.len(), 3);
    let filters = h100_filters(&topology, gb200());
    let overlay = Overlay::new(&topology);
    let on = |snapshot: &ClusterSnapshot, rack: usize, groups, size, offsets: Option<&[u8]>| {
        let mut out = Vec::new();
        pick_in_nvlink_domain(
            snapshot,
            &overlay,
            &filters,
            racks[rack],
            groups,
            size,
            offsets,
            &mut out,
        )
        .map(|()| out.iter().map(|g| g.get()).collect::<Vec<u32>>())
    };
    let idle = empty_snapshot(&topology);

    // Groups that fit a tray stay on one tray.
    assert_eq!(on(&idle, 0, 3, 4, None), Ok((0..12).collect()));
    assert_eq!(on(&idle, 1, 2, 4, None), Ok((12..20).collect()));
    assert_eq!(on(&idle, 0, 6, 2, None), Ok((0..12).collect()));
    // A group of three leaves one GPU of each tray unused.
    assert_eq!(
        on(&idle, 0, 3, 3, None),
        Ok(vec![0, 1, 2, 4, 5, 6, 8, 9, 10])
    );
    assert_eq!(
        on(&idle, 0, 4, 3, None),
        Err(ReasonCode::InsufficientCapacity)
    );
    // A group larger than a tray spans trays of the rack.
    assert_eq!(on(&idle, 2, 1, 8, None), Ok((24..32).collect()));
    assert_eq!(on(&idle, 2, 1, 12, None), Ok((24..36).collect()));
    assert_eq!(on(&idle, 2, 2, 6, None), Ok((24..36).collect()));
    assert_eq!(
        on(&idle, 2, 2, 8, None),
        Err(ReasonCode::InsufficientCapacity)
    );
    assert_eq!(
        on(&idle, 2, 1, 13, None),
        Err(ReasonCode::NoNvlinkDomainFits)
    );
    // Aligned: one group per tray, at the same positions on each.
    assert_eq!(
        on(&idle, 0, 3, 2, Some(&[2, 3])),
        Ok(vec![2, 3, 6, 7, 10, 11])
    );
    assert_eq!(on(&idle, 0, 2, 2, Some(&[0, 1])), Ok(vec![0, 1, 4, 5]));

    // GPU 5 (tray 1) is held: tray 1 gives no whole group of four, and
    // its aligned block [0, 1] is gone; the other trays make up for it.
    let busy = snapshot_with(
        &topology,
        vec![],
        vec![running("other", &gpus([5]), &[])],
        vec![],
    );
    assert_eq!(on(&busy, 0, 2, 4, None), Ok(vec![0, 1, 2, 3, 8, 9, 10, 11]));
    assert_eq!(
        on(&busy, 0, 3, 4, None),
        Err(ReasonCode::InsufficientCapacity)
    );
    assert_eq!(on(&busy, 0, 2, 2, Some(&[0, 1])), Ok(vec![0, 1, 8, 9]));
    // Spanning trays, the 11 free GPUs make one group of eight; the
    // lowest IDs are kept.
    assert_eq!(on(&busy, 0, 1, 8, None), Ok(vec![0, 1, 2, 3, 4, 6, 7, 8]));
}

// ---------------------------------------------------------------------
// rail_align
// ---------------------------------------------------------------------

#[test]
fn offsets_are_what_the_mapper_uses() {
    assert_eq!(offsets_for(4, 8, 0), [0, 1, 2, 3]);
    assert_eq!(offsets_for(4, 8, 1), [4, 5, 6, 7]);
    assert!(offsets_for(4, 8, 2).is_empty());
}

#[test]
fn rail_alignment_counts_data_parallel_neighbours() {
    let m = mini();
    let bp = |s: ParallelismShape, slots: &[RankSlot]| rail_alignment_bp(&m.topology, slots, &s);
    let dp2 = shape(1, 1, 2, 1, 1);

    // GPU 0 (NIC 0, rail 0) and GPU 4 (NIC 2, rail 0): aligned.
    assert_eq!(bp(dp2, &[slot(0, 0, Some(0)), slot(1, 4, Some(2))]), 10_000);
    // GPU 0 (rail 0) and GPU 6 (NIC 3, rail 1): not.
    assert_eq!(bp(dp2, &[slot(0, 0, Some(0)), slot(1, 6, Some(3))]), 0);
    // GPUs 0 and 2 are on different rails but in one NVLink domain.
    assert_eq!(bp(dp2, &[slot(0, 0, Some(0)), slot(1, 2, Some(1))]), 10_000);
    // A rank with no NIC cannot be aligned across domains.
    assert_eq!(bp(dp2, &[slot(0, 0, Some(0)), slot(1, 4, None)]), 0);
    assert_eq!(bp(dp2, &[slot(0, 0, None), slot(1, 1, None)]), 10_000);
    // A missing rank counts against.
    assert_eq!(bp(dp2, &[slot(0, 0, Some(0))]), 0);

    // No data parallelism, no pairs.
    assert_eq!(
        bp(
            shape(2, 1, 1, 1, 1),
            &[slot(0, 0, Some(0)), slot(1, 6, Some(3))]
        ),
        10_000
    );
    assert_eq!(
        bp(
            shape(1, 2, 1, 1, 1),
            &[slot(0, 0, Some(0)), slot(1, 6, Some(3))]
        ),
        10_000
    );

    // A ring of four: 0→4 aligned (rail 0), 4→10 not (rail 0, rail 1),
    // 10→2 aligned (rail 1), 2→0 aligned (one node): 3 of 4.
    let ring = [
        slot(0, 0, Some(0)),
        slot(1, 4, Some(2)),
        slot(2, 10, Some(5)),
        slot(3, 2, Some(1)),
    ];
    assert_eq!(bp(shape(1, 1, 4, 1, 1), &ring), 7_500);
    // A ring of three with one aligned pair: 3 333, rounded down.
    let three = [
        slot(0, 0, Some(0)),
        slot(1, 4, Some(2)),
        slot(2, 10, Some(5)),
    ];
    assert_eq!(bp(shape(1, 1, 3, 1, 1), &three), 3_333);

    // tp 2, dp 2: one pair per tensor rank. Ranks 0 and 2 (GPUs 0, 4:
    // rail 0, rail 0) and ranks 1 and 3 (GPUs 2, 5: rail 1, rail 0).
    let two_by_two = [
        slot(0, 0, Some(0)),
        slot(1, 2, Some(1)),
        slot(2, 4, Some(2)),
        slot(3, 5, Some(2)),
    ];
    assert_eq!(bp(shape(2, 1, 2, 1, 1), &two_by_two), 5_000);
}

// ---------------------------------------------------------------------
// min_cut
// ---------------------------------------------------------------------

/// A plan for `s` with the given cut order; the other fields follow.
fn plan_for(s: ParallelismShape, cut_order: &[ParallelDim]) -> PlacementPlan {
    PlacementPlan {
        total_gpus: s.world_size(),
        required_group: s.tp(),
        preferred_group: s.tp() * s.cp(),
        group_count: s.world_size() / s.tp(),
        rail_aligned: false,
        cut_order: cut_order.to_vec(),
        scope_levels: vec![TopologyLevel::Site],
    }
}

fn d(id: u32) -> DomainId {
    DomainId::new(id)
}

use ParallelDim::{Context, Data, Expert, Pipeline, Tensor};

#[test]
fn split_gives_everything_to_one_child_that_fits() {
    let s = shape(2, 2, 2, 1, 1);
    let plan = plan_for(s, &[Pipeline, Data]);
    assert_eq!(
        split(&plan, &s, &[(d(5), 4), (d(7), 8), (d(6), 9)]),
        Ok(vec![(d(6), (0..8).collect())])
    );
    // Capacities round down to whole tensor groups: 9 is 8.
    assert_eq!(
        split(&plan, &s, &[(d(6), 9)]),
        Ok(vec![(d(6), (0..8).collect())])
    );
    // Equal capacities: the lower ID.
    assert_eq!(
        split(&plan, &s, &[(d(9), 8), (d(3), 8)]),
        Ok(vec![(d(3), (0..8).collect())])
    );
    // Nothing to cut, and it fits.
    let lone = shape(4, 1, 1, 1, 1);
    assert_eq!(
        split(&plan_for(lone, &[]), &lone, &[(d(1), 4)]),
        Ok(vec![(d(1), vec![0, 1, 2, 3])])
    );
}

#[test]
fn split_cuts_the_first_dimension_whose_blocks_fit() {
    // tp 2, pp 2, dp 2: rank = t + 2(d + 2p). Pipeline blocks are ranks
    // 0..4 and 4..8; data blocks are {0,1,4,5} and {2,3,6,7}.
    let s = shape(2, 2, 2, 1, 1);
    let children = [(d(1), 4), (d(2), 4)];
    assert_eq!(
        split(&plan_for(s, &[Pipeline, Data]), &s, &children),
        Ok(vec![(d(1), vec![0, 1, 2, 3]), (d(2), vec![4, 5, 6, 7])])
    );
    assert_eq!(
        split(&plan_for(s, &[Data, Pipeline]), &s, &children),
        Ok(vec![(d(1), vec![0, 1, 4, 5]), (d(2), vec![2, 3, 6, 7])])
    );
}

#[test]
fn pipeline_blocks_that_overflow_a_child_fall_through_to_data() {
    // tp 2, pp 2, dp 4: 16 ranks. A pipeline block is 8 ranks and a data
    // block 4. Children of 6 hold no pipeline block, so Data is cut
    // though Pipeline comes first.
    let s = shape(2, 2, 4, 1, 1);
    let plan = plan_for(s, &[Pipeline, Data]);
    let parts = split(&plan, &s, &[(d(1), 6), (d(2), 6), (d(3), 6), (d(4), 6)]).unwrap();
    // Data block j is ranks {2j, 2j + 1, 8 + 2j, 9 + 2j}.
    assert_eq!(
        parts,
        vec![
            (d(1), vec![0, 1, 8, 9]),
            (d(2), vec![2, 3, 10, 11]),
            (d(3), vec![4, 5, 12, 13]),
            (d(4), vec![6, 7, 14, 15]),
        ]
    );
    assert_eq!(crossing_groups(&plan, &s, &parts, Pipeline), 0);
    assert_eq!(crossing_groups(&plan, &s, &parts, Data), 4);

    // With room for a pipeline block each, Pipeline is cut and the data
    // groups stay whole.
    let roomy = split(&plan, &s, &[(d(1), 8), (d(2), 9)]).unwrap();
    assert_eq!(
        roomy,
        vec![(d(1), (0..8).collect()), (d(2), (8..16).collect())]
    );
    assert_eq!(crossing_groups(&plan, &s, &roomy, Pipeline), 8);
    assert_eq!(crossing_groups(&plan, &s, &roomy, Data), 0);

    // One child with room for a pipeline block and one without: the
    // second block overflows, and Data is cut instead, the larger child
    // taking three blocks.
    let uneven = split(&plan, &s, &[(d(1), 4), (d(2), 12)]).unwrap();
    assert_eq!(
        uneven,
        vec![
            (d(2), vec![0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]),
            (d(1), vec![6, 7, 14, 15]),
        ]
    );
}

#[test]
fn split_fills_children_in_capacity_order_with_consecutive_blocks() {
    // dp 6 alone, tp 2: 12 ranks; data block j is ranks {2j, 2j + 1}.
    let s = shape(2, 1, 6, 1, 1);
    let plan = plan_for(s, &[Data]);
    let parts = split(&plan, &s, &[(d(1), 2), (d(2), 6), (d(3), 5), (d(4), 2)]).unwrap();
    // Capacities in whole groups: 2, 6, 4, 2. Largest first: d2 takes
    // blocks 0–2, d3 blocks 3–4, d1 (lower ID than d4) block 5.
    assert_eq!(
        parts,
        vec![
            (d(2), vec![0, 1, 2, 3, 4, 5]),
            (d(3), vec![6, 7, 8, 9]),
            (d(1), vec![10, 11]),
        ]
    );
    // Every rank once, each part ascending, tensor groups whole.
    let mut all: Vec<u32> = parts.iter().flat_map(|(_, ranks)| ranks.clone()).collect();
    all.sort_unstable();
    assert_eq!(all, (0..12).collect::<Vec<_>>());
    assert_eq!(crossing_groups(&plan, &s, &parts, Tensor), 0);
    assert_eq!(crossing_groups(&plan, &s, &parts, Data), 2);
}

#[test]
fn split_cuts_context_and_expert_too() {
    // tp 1, cp 3, pp 2: 6 ranks, rank = c + 3p. Pipeline blocks of 3 do
    // not fit children of 2; context blocks of 2 do.
    let s = shape(1, 2, 1, 1, 3);
    let plan = plan_for(s, &[Pipeline, Context]);
    assert_eq!(
        split(&plan, &s, &[(d(1), 2), (d(2), 2), (d(3), 2)]),
        Ok(vec![
            (d(1), vec![0, 3]),
            (d(2), vec![1, 4]),
            (d(3), vec![2, 5])
        ])
    );

    // dp 4 with ep 2: expert coordinate is d % 2, so the expert blocks
    // are the even and the odd data ranks.
    let e = shape(1, 1, 4, 2, 1);
    let parts = split(&plan_for(e, &[Expert]), &e, &[(d(1), 2), (d(2), 2)]).unwrap();
    assert_eq!(parts, vec![(d(1), vec![0, 2]), (d(2), vec![1, 3])]);
    let plan = plan_for(e, &[Expert]);
    // Both expert groups {0,1} and {2,3} are split, and the data group.
    assert_eq!(crossing_groups(&plan, &e, &parts, Expert), 2);
    assert_eq!(crossing_groups(&plan, &e, &parts, Data), 1);
}

#[test]
fn split_fails_when_no_cut_fits() {
    let s = shape(1, 2, 1, 1, 3);
    let plan = plan_for(s, &[Pipeline, Context]);
    // Six GPUs in all, but 5 + 1 holds neither two blocks of 3 nor three
    // blocks of 2.
    assert_eq!(
        split(&plan, &s, &[(d(1), 5), (d(2), 1)]),
        Err(ReasonCode::InsufficientCapacity)
    );
    // Too few GPUs altogether.
    assert_eq!(
        split(&plan, &s, &[(d(1), 3), (d(2), 2)]),
        Err(ReasonCode::InsufficientCapacity)
    );
    assert_eq!(split(&plan, &s, &[]), Err(ReasonCode::InsufficientCapacity));
    // Nothing may be cut: a tensor group of 4 does not fit 2 + 2, and
    // capacities below a tensor group count for nothing.
    let lone = shape(4, 1, 1, 1, 1);
    assert_eq!(
        split(&plan_for(lone, &[]), &lone, &[(d(1), 2), (d(2), 2)]),
        Err(ReasonCode::InsufficientCapacity)
    );
    // Tensor is never cut, even if a plan names it.
    let pair = shape(2, 1, 2, 1, 1);
    assert_eq!(
        split(&plan_for(pair, &[Tensor]), &pair, &[(d(1), 2), (d(2), 2)]),
        Err(ReasonCode::InsufficientCapacity)
    );
    // A dimension of degree 1 has nothing to cut.
    assert_eq!(
        split(&plan_for(pair, &[Pipeline]), &pair, &[(d(1), 2), (d(2), 2)]),
        Err(ReasonCode::InsufficientCapacity)
    );
}

#[test]
fn split_refuses_inconsistent_input() {
    let s = shape(2, 1, 2, 1, 1);
    let mut wrong_total = plan_for(s, &[Data]);
    wrong_total.total_gpus = 6;
    assert_eq!(
        split(&wrong_total, &s, &[(d(1), 8)]),
        Err(ReasonCode::ConstraintUnsatisfiable)
    );
    assert_eq!(
        split(&plan_for(s, &[Data]), &s, &[(d(1), 2), (d(1), 2)]),
        Err(ReasonCode::ConstraintUnsatisfiable)
    );
}

#[test]
fn split_handles_capacities_near_the_integer_limit() {
    // Capacities that would overflow a u32 if added.
    let s = shape(2, 1, 4, 1, 1);
    let plan = plan_for(s, &[Data]);
    let parts = split(&plan, &s, &[(d(1), u32::MAX), (d(2), u32::MAX)]).unwrap();
    assert_eq!(parts, vec![(d(1), (0..8).collect())]);
    let parts = split(&plan, &s, &[(d(1), 5), (d(2), u32::MAX - 1), (d(3), 0)]).unwrap();
    assert_eq!(parts, vec![(d(2), (0..8).collect())]);
}

#[test]
fn crossing_groups_counts_split_groups() {
    // tp 2, cp 2, dp 2: rank = t + 2(c + 2d); 8 ranks.
    let s = shape(2, 1, 2, 1, 2);
    let plan = plan_for(s, &[Data, Context]);
    let one = [(d(1), (0..8).collect::<Vec<u32>>())];
    for dim in ParallelDim::ALL {
        assert_eq!(crossing_groups(&plan, &s, &one, dim), 0, "{dim:?}");
    }
    // Cut by data: ranks 0..4 and 4..8. The four data groups cross.
    let by_data = [(d(1), vec![0, 1, 2, 3]), (d(2), vec![4, 5, 6, 7])];
    assert_eq!(crossing_groups(&plan, &s, &by_data, Data), 4);
    assert_eq!(crossing_groups(&plan, &s, &by_data, Context), 0);
    assert_eq!(crossing_groups(&plan, &s, &by_data, Tensor), 0);
    // Cut by context: {0,1,4,5} and {2,3,6,7}.
    let by_context = [(d(1), vec![0, 1, 4, 5]), (d(2), vec![2, 3, 6, 7])];
    assert_eq!(crossing_groups(&plan, &s, &by_context, Context), 4);
    assert_eq!(crossing_groups(&plan, &s, &by_context, Data), 0);
    // A lopsided assignment: only rank 7 is elsewhere. Its tensor group,
    // its context group and its data group are split.
    let lopsided = [(d(1), (0..7).collect::<Vec<u32>>()), (d(2), vec![7])];
    assert_eq!(crossing_groups(&plan, &s, &lopsided, Tensor), 1);
    assert_eq!(crossing_groups(&plan, &s, &lopsided, Context), 1);
    assert_eq!(crossing_groups(&plan, &s, &lopsided, Data), 1);
    // A rank no child holds is somewhere else.
    let partial = [(d(1), (0..7).collect::<Vec<u32>>())];
    assert_eq!(crossing_groups(&plan, &s, &partial, Tensor), 1);
    // Dimensions of degree 1 have no groups to split.
    assert_eq!(crossing_groups(&plan, &s, &lopsided, Pipeline), 0);
    // Slices work as well as vectors.
    let borrowed: [(DomainId, &[u32]); 2] = [(d(1), &[0, 1, 2, 3]), (d(2), &[4, 5, 6, 7])];
    assert_eq!(crossing_groups(&plan, &s, &borrowed, Data), 4);
}

// ---------------------------------------------------------------------
// map_ranks
// ---------------------------------------------------------------------

fn map(
    snapshot: &ClusterSnapshot,
    job: &Job,
    selection: &Selection,
) -> Result<Vec<RankSlot>, Reason> {
    let overlay = Overlay::new(snapshot.topology());
    let result = map_ranks(
        snapshot,
        &overlay,
        &job.filters,
        &job.plan,
        &job.request.shape,
        &job.request,
        selection,
        &mut MapScratch::new(),
    );
    assert!(overlay.taken().is_empty(), "mapping must not take GPUs");
    result
}

fn gpu_ids(slots: &[RankSlot]) -> Vec<u32> {
    slots.iter().map(|s| s.gpu.get()).collect()
}

fn nic_ids(slots: &[RankSlot]) -> Vec<Option<u32>> {
    slots.iter().map(|s| s.nic.map(NicId::get)).collect()
}

#[test]
fn map_ranks_places_one_node() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let j = job(&m.topology, shape(2, 1, 2, 1, 1), None, any_h100());
    let slots = map(&snapshot, &j, &whole(&m.topology, m.nvl[1], m.nvl[1], 4)).unwrap();
    assert_eq!(gpu_ids(&slots), [4, 5, 6, 7]);
    assert_eq!(nic_ids(&slots), [Some(2), Some(2), Some(3), Some(3)]);
    assert_eq!(
        slots.iter().map(|s| s.rank).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert!(slots.iter().all(|s| s.role == "worker"));
}

#[test]
fn map_ranks_adds_the_rank_offset() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let mut j = job(&m.topology, shape(2, 1, 2, 1, 1), None, any_h100());
    j.request.rank_offset = 40;
    j.request.role = "ps".into();
    let slots = map(&snapshot, &j, &whole(&m.topology, m.site, m.leaves[1], 4)).unwrap();
    assert_eq!(
        slots.iter().map(|s| s.rank).collect::<Vec<_>>(),
        [40, 41, 42, 43]
    );
    assert_eq!(gpu_ids(&slots), [8, 9, 10, 11]);
    assert!(slots.iter().all(|s| s.role == "ps"));
}

#[test]
fn map_ranks_fills_nvlink_domains_in_the_order_given() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let j = job(&m.topology, shape(4, 1, 2, 1, 1), None, any_h100());
    let forward = whole(&m.topology, m.pods[0], m.leaves[0], 8);
    assert_eq!(forward.parts[0].nvlink_domains, [m.nvl[0], m.nvl[1]]);
    assert_eq!(
        gpu_ids(&map(&snapshot, &j, &forward).unwrap()),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );

    let mut backward = forward.clone();
    backward.parts[0].nvlink_domains.reverse();
    assert_eq!(
        gpu_ids(&map(&snapshot, &j, &backward).unwrap()),
        [4, 5, 6, 7, 0, 1, 2, 3]
    );

    // A domain that is not needed is not opened.
    let j4 = job(&m.topology, shape(4, 1, 1, 1, 1), None, any_h100());
    let roomy = whole(&m.topology, m.pods[0], m.leaves[0], 4);
    assert_eq!(gpu_ids(&map(&snapshot, &j4, &roomy).unwrap()), [0, 1, 2, 3]);
}

#[test]
fn map_ranks_skips_what_is_in_use_and_moves_on() {
    let m = mini();
    // GPU 2 of node 0 runs another job, so node 0 holds one pair.
    let snapshot = snapshot_with(
        &m.topology,
        vec![],
        vec![running("other", &gpus([2]), &[])],
        vec![],
    );
    let j = job(&m.topology, shape(2, 1, 3, 1, 1), None, any_h100());
    let slots = map(
        &snapshot,
        &j,
        &whole(&m.topology, m.pods[0], m.leaves[0], 6),
    )
    .unwrap();
    assert_eq!(gpu_ids(&slots), [0, 1, 4, 5, 6, 7]);
    // Every tensor group shares a node.
    for group in slots.chunks(2) {
        assert!(m.topology.same_nvlink_domain(group[0].gpu, group[1].gpu));
    }
}

#[test]
fn map_ranks_follows_a_split_across_children() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    // tp 4, dp 3: 12 H100s. rg0 holds two data blocks and rg1 one.
    let j = job(&m.topology, shape(4, 1, 3, 1, 1), None, any_h100());
    let children = [(m.leaves[0], 8), (m.leaves[1], 4), (m.leaves[2], 4)];
    let selection = split_selection(&m.topology, &j, m.site, &children).unwrap();
    assert_eq!(
        selection
            .parts
            .iter()
            .map(|p| (p.child, p.ranks.clone()))
            .collect::<Vec<_>>(),
        [
            (m.leaves[0], (0..8).collect()),
            (m.leaves[1], (8..12).collect())
        ]
    );
    let slots = map(&snapshot, &j, &selection).unwrap();
    assert_eq!(gpu_ids(&slots), (0..12).collect::<Vec<_>>());

    // Parts in any order: the slots still come back by rank.
    let mut swapped = selection.clone();
    swapped.parts.reverse();
    assert_eq!(map(&snapshot, &j, &swapped).unwrap(), slots);
}

#[test]
fn map_ranks_gives_no_nic_when_none_is_usable() {
    let m = mini();
    let snapshot = snapshot_with(
        &m.topology,
        vec![record(
            ComponentRef::Nic(NicId::new(1)),
            HealthState::Quarantined,
        )],
        vec![],
        vec![],
    );
    let j = job(&m.topology, shape(4, 1, 1, 1, 1), None, any_h100());
    let slots = map(&snapshot, &j, &whole(&m.topology, m.site, m.nvl[0], 4)).unwrap();
    assert_eq!(gpu_ids(&slots), [0, 1, 2, 3]);
    assert_eq!(nic_ids(&slots), [Some(0), Some(0), None, None]);
}

/// The mapping of a rail-aligned job on one HGX unit of four nodes.
fn aligned_on_hgx(s: ParallelismShape, held: &[u32]) -> (Arc<Topology>, Vec<RankSlot>) {
    let topology = hgx(1, 4);
    let unit = topology.domains_at(TopologyLevel::Leaf)[0];
    let allocations = if held.is_empty() {
        vec![]
    } else {
        vec![running("other", &gpus(held.iter().copied()), &[])]
    };
    let snapshot = snapshot_with(&topology, vec![], allocations, vec![]);
    let j = job(&topology, s, Some(data_comm(GIB)), any_h100());
    assert!(j.plan.rail_aligned);
    let slots = map(&snapshot, &j, &whole(&topology, unit, unit, s.world_size())).unwrap();
    (topology, slots)
}

#[test]
fn aligned_blocks_reverse_from_one_node_to_the_next() {
    // tp 4, dp 4 on 8-GPU nodes: two blocks per node. Node 0 takes blocks
    // 0 then 1; node 1 takes block 1 then 0.
    let s = shape(4, 1, 4, 1, 1);
    let (topology, slots) = aligned_on_hgx(s, &[]);
    assert_eq!(
        gpu_ids(&slots),
        [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11]
    );
    // GPUs 2i and 2i + 1 of a node share the NIC on the lower rail.
    assert_eq!(
        nic_ids(&slots),
        [0, 0, 2, 2, 4, 4, 6, 6, 12, 12, 14, 14, 8, 8, 10, 10].map(Some)
    );
    // Every data-parallel neighbour is on the same rail or the same node,
    assert_eq!(rail_alignment_bp(&topology, &slots, &s), 10_000);
    // and so every one of them can be reached.
    for t in 0..4 {
        for d in 0..4 {
            let (a, b) = (&slots[t + 4 * d], &slots[t + 4 * ((d + 1) % 4)]);
            assert!(topology.network_hops(a.gpu, b.gpu).is_some(), "{t} {d}");
        }
    }
}

#[test]
fn unaligned_mapping_of_the_same_job_misses_half_its_rails() {
    // The same shape with no data traffic is not rail aligned: groups
    // are laid out in ID order, and the neighbours that leave a node
    // change rails.
    let topology = hgx(1, 4);
    let unit = topology.domains_at(TopologyLevel::Leaf)[0];
    let s = shape(4, 1, 4, 1, 1);
    let j = job(&topology, s, None, any_h100());
    assert!(!j.plan.rail_aligned);
    let slots = map(
        &empty_snapshot(&topology),
        &j,
        &whole(&topology, unit, unit, 16),
    )
    .unwrap();
    assert_eq!(gpu_ids(&slots), (0..16).collect::<Vec<_>>());
    assert_eq!(rail_alignment_bp(&topology, &slots, &s), 5_000);
}

#[test]
fn aligned_blocks_keep_context_groups_in_order() {
    // tp 2, cp 2, dp 4: four blocks per node, reversed in runs of cp = 2.
    // Tensor groups in rank order: (c0 d0) (c1 d0) (c0 d1) (c1 d1) on
    // node 0 in blocks 0 1 2 3; (c0 d2) (c1 d2) (c0 d3) (c1 d3) on node 1
    // in blocks 2 3 0 1.
    let s = shape(2, 1, 4, 1, 2);
    let (topology, slots) = aligned_on_hgx(s, &[]);
    assert_eq!(
        gpu_ids(&slots),
        [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11]
    );
    assert_eq!(rail_alignment_bp(&topology, &slots, &s), 10_000);
}

#[test]
fn aligned_single_gpu_groups_snake_too() {
    // tp 1, dp 12: eight blocks of one per node; node 1 runs backwards.
    let s = shape(1, 1, 12, 1, 1);
    let (topology, slots) = aligned_on_hgx(s, &[]);
    assert_eq!(gpu_ids(&slots), [0, 1, 2, 3, 4, 5, 6, 7, 15, 14, 13, 12]);
    // The ring closes from GPU 12 (position 4) to GPU 0 (position 0): one
    // pair of twelve is off its rail.
    assert_eq!(rail_alignment_bp(&topology, &slots, &s), 9_166);
}

#[test]
fn aligned_mapping_falls_back_when_blocks_are_broken() {
    // GPUs 1 and 2 of node 0 are held. Of its blocks of two, [0,1] and
    // [2,3] are broken and [4,5] and [6,7] are whole. The third group
    // comes from the leftovers, GPUs 0 and 3, without alignment.
    let (_, slots) = aligned_on_hgx(shape(2, 1, 3, 1, 1), &[1, 2]);
    assert_eq!(gpu_ids(&slots), [4, 5, 6, 7, 0, 3]);

    // One more group has to come from node 1, which is opened second and
    // so starts from its last block.
    let (_, slots) = aligned_on_hgx(shape(2, 1, 4, 1, 1), &[1, 2]);
    assert_eq!(gpu_ids(&slots), [4, 5, 6, 7, 0, 3, 14, 15]);
}

#[test]
fn aligned_mapping_in_a_multi_node_nvlink_domain() {
    // Racks of 3 trays of 4 GB200s; tp 2 gives two blocks per tray. Block
    // 0 goes to every tray of the rack, then block 1.
    let topology = small_racks();
    let unit = topology.domains_at(TopologyLevel::Leaf)[0];
    let s = shape(2, 1, 8, 1, 1);
    let j = job(&topology, s, Some(data_comm(GIB)), gb200());
    assert!(j.plan.rail_aligned);
    let slots = map(
        &empty_snapshot(&topology),
        &j,
        &whole(&topology, unit, unit, 16),
    )
    .unwrap();
    assert_eq!(
        gpu_ids(&slots),
        // Rack 0: block 0 of trays 0–2, then block 1 of trays 0–2.
        // Rack 1 is opened second: block 1 first, of trays 3 and 4.
        [0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11, 14, 15, 18, 19]
    );
    // Neighbours inside a rack share NVLink, and the step from rack 0 to
    // rack 1 stays in block 1. Only the ring's closing step, from block 1
    // of tray 4 back to block 0 of tray 0, changes rails: 2 pairs of 16.
    assert_eq!(rail_alignment_bp(&topology, &slots, &s), 8_750);
}

#[test]
fn map_ranks_names_the_code_level_and_domain_on_failure() {
    let m = mini();
    let j = job(&m.topology, shape(4, 1, 2, 1, 1), None, any_h100());
    let selection = whole(&m.topology, m.pods[0], m.leaves[0], 8);
    let fail = |snapshot: &ClusterSnapshot, job: &Job, selection: &Selection| {
        let reason = map(snapshot, job, selection).unwrap_err();
        (reason.code, reason.level, reason.domain, reason.detail)
    };

    // GPU 5 is held: node 1 has no whole group of four.
    let busy = snapshot_with(
        &m.topology,
        vec![],
        vec![running("other", &gpus([5]), &[])],
        vec![],
    );
    assert_eq!(
        fail(&busy, &j, &selection),
        (
            ReasonCode::InsufficientCapacity,
            Some(TopologyLevel::Leaf),
            Some(m.leaves[0]),
            "1 of 2 tensor groups of 4 placed".to_owned()
        )
    );

    // Node 1 is in repair.
    let node_1 = m.topology.gpu(gpu(4)).unwrap().node;
    let down = snapshot_with(
        &m.topology,
        vec![record(ComponentRef::Node(node_1), HealthState::InRepair)],
        vec![],
        vec![],
    );
    assert_eq!(fail(&down, &j, &selection).0, ReasonCode::HealthExcluded);

    // Exclusive nodes, and GPU 5 is someone else's.
    let exclusive = job(
        &m.topology,
        shape(2, 1, 4, 1, 1),
        None,
        Rules {
            isolation: IsolationLevel::ExclusiveNode,
            ..Rules::default()
        }
        .h100(),
    );
    assert_eq!(
        fail(&busy, &exclusive, &selection),
        (
            ReasonCode::IsolationUnavailable,
            Some(TopologyLevel::Leaf),
            Some(m.leaves[0]),
            "2 of 4 tensor groups of 2 placed".to_owned()
        )
    );

    // A part with no NVLink domains to draw from.
    let mut nowhere = selection.clone();
    nowhere.parts[0].nvlink_domains.clear();
    let idle = empty_snapshot(&m.topology);
    assert_eq!(
        fail(&idle, &j, &nowhere).0,
        ReasonCode::InsufficientCapacity
    );

    // A child at another level is named at its own level.
    let on_node = whole(&m.topology, m.pods[0], m.nvl[1], 4);
    let j4 = job(&m.topology, shape(4, 1, 1, 1, 1), None, any_h100());
    let (code, level, domain, _) = fail(&busy, &j4, &on_node);
    assert_eq!(
        (code, level, domain),
        (
            ReasonCode::InsufficientCapacity,
            Some(TopologyLevel::NvlinkDomain),
            Some(m.nvl[1])
        )
    );
}

#[test]
fn map_ranks_reports_a_tensor_group_no_nvlink_domain_holds() {
    // The planner refuses tp 8 on nodes of four; a plan made by hand
    // reaches the mapper, which says the same.
    let m = mini();
    let s = shape(8, 1, 1, 1, 1);
    let request = training_request(s, None, any_h100());
    let filters = FilterSet::compile(&m.topology, &request, &PlacementConfig::default()).unwrap();
    let j = Job {
        plan: plan_for(s, &[]),
        request,
        filters,
    };
    let reason = map(
        &empty_snapshot(&m.topology),
        &j,
        &whole(&m.topology, m.pods[0], m.leaves[0], 8),
    )
    .unwrap_err();
    assert_eq!(reason.code, ReasonCode::NoNvlinkDomainFits);
    assert_eq!(reason.domain, Some(m.leaves[0]));
}

#[test]
fn map_ranks_refuses_malformed_selections() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let j = job(&m.topology, shape(2, 1, 4, 1, 1), None, any_h100());
    let good = Selection {
        scope: m.pods[0],
        parts: vec![
            SelectionPart {
                child: m.leaves[0],
                nvlink_domains: vec![m.nvl[0], m.nvl[1]],
                ranks: vec![0, 1, 2, 3, 4, 5],
            },
            SelectionPart {
                child: m.leaves[1],
                nvlink_domains: vec![m.nvl[2]],
                ranks: vec![6, 7],
            },
        ],
    };
    assert!(map(&snapshot, &j, &good).is_ok());

    let malformed = |change: &dyn Fn(&mut Selection), needle: &str| {
        let mut selection = good.clone();
        change(&mut selection);
        let reason = map(&snapshot, &j, &selection).unwrap_err();
        assert_eq!(reason.code, ReasonCode::ConstraintUnsatisfiable, "{needle}");
        assert!(
            reason.detail.starts_with(MALFORMED_INPUT),
            "{}",
            reason.detail
        );
        assert!(
            reason.detail.contains(needle),
            "{} / {needle}",
            reason.detail
        );
        assert_eq!(reason.domain, Some(selection.scope));
    };
    malformed(&|s| s.parts[1].ranks.clear(), "6 of 8 ranks are placed");
    malformed(&|s| s.parts[1].ranks = vec![4, 5], "rank 4 is placed twice");
    malformed(&|s| s.parts[1].ranks = vec![6], "not whole groups of 2");
    malformed(
        &|s| s.parts[1].ranks = vec![7, 8],
        "not a whole tensor group",
    );
    malformed(
        &|s| s.parts[1].ranks = vec![6, 8],
        "not a whole tensor group",
    );
    malformed(
        &|s| s.parts[1].ranks = vec![8, 9],
        "not a whole tensor group",
    );
    malformed(
        &|s| s.parts[0].ranks = vec![2, 3, 0, 1, 4, 5],
        "not ascending",
    );
    malformed(
        &|s| s.parts[1].ranks = vec![u32::MAX - 1, u32::MAX],
        "not a whole tensor group",
    );
    malformed(
        &|s| s.parts[1].nvlink_domains = vec![m.nvl[1]],
        "not an NVLink domain inside",
    );
    malformed(
        &|s| s.parts[1].nvlink_domains = vec![m.node[2]],
        "not an NVLink domain inside",
    );
    malformed(
        &|s| s.parts[0].nvlink_domains = vec![m.nvl[0], m.nvl[1], m.nvl[0]],
        "named twice",
    );
    malformed(&|s| s.parts[1].child = m.leaves[2], "outside scope");
    malformed(
        &|s| s.parts[1].child = m.node[2],
        "narrower than an NVLink domain",
    );
    malformed(
        &|s| s.parts[1].child = DomainId::new(999),
        "not in the topology",
    );
    malformed(&|s| s.scope = DomainId::new(999), "not in the topology");
    malformed(&|s| s.parts.clear(), "0 of 8 ranks are placed");

    // A plan, shape or request that do not belong together.
    let overlay = Overlay::new(&m.topology);
    let mut scratch = MapScratch::new();
    let other_shape = shape(4, 1, 2, 1, 1);
    let reason = map_ranks(
        &snapshot,
        &overlay,
        &j.filters,
        &j.plan,
        &other_shape,
        &j.request,
        &good,
        &mut scratch,
    )
    .unwrap_err();
    assert!(
        reason.detail.starts_with(MALFORMED_INPUT),
        "{}",
        reason.detail
    );
}

#[test]
fn map_ranks_is_the_same_with_a_reused_scratch() {
    let m = mini();
    let pod = hgx(2, 4);
    let unit = pod.domains_at(TopologyLevel::Leaf)[1];
    let mut scratch = MapScratch::new();
    let cases: Vec<(Arc<Topology>, Job, Selection)> = vec![
        {
            let j = job(&pod, shape(4, 1, 4, 1, 1), Some(data_comm(GIB)), any_h100());
            let s = whole(&pod, unit, unit, 16);
            (Arc::clone(&pod), j, s)
        },
        {
            let j = job(&m.topology, shape(2, 1, 3, 1, 1), None, any_h100());
            let s = whole(&m.topology, m.pods[0], m.leaves[0], 6);
            (Arc::clone(&m.topology), j, s)
        },
        {
            let j = job(&pod, shape(1, 2, 8, 1, 2), Some(data_comm(MIB)), any_h100());
            let s = whole(&pod, unit, unit, 32);
            (Arc::clone(&pod), j, s)
        },
    ];
    for _ in 0..3 {
        for (topology, j, selection) in &cases {
            let snapshot = empty_snapshot(topology);
            let overlay = Overlay::new(topology);
            let reused = map_ranks(
                &snapshot,
                &overlay,
                &j.filters,
                &j.plan,
                &j.request.shape,
                &j.request,
                selection,
                &mut scratch,
            );
            assert_eq!(reused, map(&snapshot, j, selection));
            // A failed call leaves the scratch usable.
            let mut broken = selection.clone();
            broken.parts[0].ranks.pop();
            assert!(map_ranks(
                &snapshot,
                &overlay,
                &j.filters,
                &j.plan,
                &j.request.shape,
                &j.request,
                &broken,
                &mut scratch,
            )
            .is_err());
        }
    }
}

#[test]
fn selections_and_slots_round_trip_through_json() {
    let m = mini();
    let selection = whole(&m.topology, m.pods[0], m.leaves[0], 8);
    let json = serde_json::to_string(&selection).unwrap();
    assert_eq!(serde_json::from_str::<Selection>(&json).unwrap(), selection);
    assert_eq!(
        nvlink_domains_in(&m.topology, m.site),
        m.nvl.to_vec(),
        "the fixture lists NVLink domains in ID order"
    );
    let _ = profile(&[(Data, Collective::AllReduce, 1)]);
}
