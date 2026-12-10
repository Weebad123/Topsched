//! Bandwidth reservations for mapped ranks, against hand-computed values.
//!
//! On the mini cluster every NIC and link is 400 000 Mbps and the index
//! admits 90 % of a link: 360 000 Mbps of headroom. Each Leaf-level
//! domain has one uplink: rg0 has L0–S0 (`fabric[0]`), rg1 has L1–S0
//! (`fabric[1]`) and rg2 has L2–S1 (`fabric[2]`).

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::{
    any_h100, data_comm, empty_snapshot, gpus, hgx, job, mini, profile, record, shape, slot,
    snapshot_with, split_selection, Job, Mini, GIB,
};
use topsched_index::ClusterSnapshot;
use topsched_model::allocation::{
    Allocation, AllocationState, BandwidthReservation, RankAssignment,
};
use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{Attempt, DomainId, Epoch, LinkId, PlaneId, RailId};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::shape::{Collective, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::topology::{Endpoint, LinkKind, SwitchRole, TopologyLevel};
use topsched_placement::bandwidth::reservations;
use topsched_placement::{
    map_ranks, MapScratch, Overlay, PlacementConfig, RankSlot, MALFORMED_INPUT,
};
use topsched_topology::generators::{fat_tree, FabricParams, FatTreeParams};
use topsched_topology::{Topology, TopologyBuilder};

fn share(bp: u32) -> PlacementConfig {
    PlacementConfig {
        cross_domain_share_bp: bp,
        ..PlacementConfig::default()
    }
}

fn hold(link: LinkId, mbps: u64) -> BandwidthReservation {
    BandwidthReservation::new(link, mbps).unwrap()
}

/// The reservations of `slots` for an H100 job of shape `s`.
fn reserve(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    s: ParallelismShape,
    comm: Option<CommProfile>,
    slots: &[RankSlot],
    config: &PlacementConfig,
) -> Result<Vec<BandwidthReservation>, Reason> {
    let j = job(snapshot.topology(), s, comm, any_h100());
    reservations(
        snapshot,
        overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        slots,
        config,
    )
}

/// tp 4, dp 2 on the mini cluster: data rank 0 on node 0 (rg0) and data
/// rank 1 on node 2 (rg1). Every rank has its data peer in the other
/// leaf domain.
fn two_leaves(m: &Mini) -> (Job, Vec<RankSlot>) {
    let j = job(
        &m.topology,
        shape(4, 1, 2, 1, 1),
        Some(data_comm(GIB)),
        any_h100(),
    );
    let selection = split_selection(
        &m.topology,
        &j,
        m.pods[0],
        &[(m.leaves[0], 4), (m.leaves[1], 4)],
    )
    .unwrap();
    let snapshot = empty_snapshot(&m.topology);
    let slots = map_ranks(
        &snapshot,
        &Overlay::new(&m.topology),
        &j.filters,
        &j.plan,
        &j.request.shape,
        &j.request,
        &selection,
        &mut MapScratch::new(),
    )
    .unwrap();
    assert_eq!(
        slots.iter().map(|s| s.gpu.get()).collect::<Vec<_>>(),
        [0, 1, 2, 3, 8, 9, 10, 11]
    );
    (j, slots)
}

fn exceeded(reason: &Reason) -> (ReasonCode, Option<TopologyLevel>, Option<DomainId>) {
    (reason.code, reason.level, reason.domain)
}

#[test]
fn a_placement_under_one_leaf_reserves_nothing() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    // tp 4, dp 2 on nodes 0 and 1, both under rg0.
    let slots: Vec<RankSlot> = (0..8).map(|r| slot(r, r, Some(r / 2))).collect();
    let got = reserve(
        &snapshot,
        &overlay,
        shape(4, 1, 2, 1, 1),
        Some(data_comm(GIB)),
        &slots,
        &PlacementConfig::default(),
    );
    assert_eq!(got, Ok(vec![]));
}

#[test]
fn crossing_ranks_reserve_their_share_on_the_uplinks() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    let (j, slots) = two_leaves(&m);
    let with = |bp| {
        reservations(
            &snapshot,
            &overlay,
            &j.plan,
            &j.request.shape,
            &j.request,
            &slots,
            &share(bp),
        )
    };
    // 4 ranks × 400 000 Mbps × 20 % = 320 000 Mbps per leaf domain, on
    // its one uplink.
    assert_eq!(
        with(2_000),
        Ok(vec![hold(m.fabric[0], 320_000), hold(m.fabric[1], 320_000)])
    );
    // 22.5 % is exactly the 360 000 Mbps of headroom.
    assert_eq!(
        with(2_250),
        Ok(vec![hold(m.fabric[0], 360_000), hold(m.fabric[1], 360_000)])
    );
    // A share of zero reserves nothing.
    assert_eq!(with(0), Ok(vec![]));

    // One basis point more does not fit: 360 160 Mbps. The lower of the
    // two failing domains is named.
    let reason = with(2_251).unwrap_err();
    assert_eq!(
        exceeded(&reason),
        (
            ReasonCode::BandwidthExceeded,
            Some(TopologyLevel::Leaf),
            Some(m.leaves[0])
        )
    );
    assert_eq!(
        reason.detail,
        format!(
            "link {} needs 360160 Mbps and has 360000 Mbps of room",
            m.fabric[0]
        )
    );
    // The default share of 50 % is 800 000 Mbps on one uplink.
    assert_eq!(exceeded(&with(5_000).unwrap_err()).2, Some(m.leaves[0]));
}

#[test]
fn only_dimensions_that_move_data_count() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    let (_, slots) = two_leaves(&m);
    let s = shape(4, 1, 2, 1, 1);
    let with = |comm| reserve(&snapshot, &overlay, s, comm, &slots, &share(2_000));

    // The default profile moves no bytes.
    assert_eq!(with(None), Ok(vec![]));
    // Tensor groups stay on their node.
    let tensor_only = profile(&[(ParallelDim::Tensor, Collective::AllReduce, GIB)]);
    assert_eq!(with(Some(tensor_only)), Ok(vec![]));
    // A Data entry of zero bytes.
    let zero = profile(&[(ParallelDim::Data, Collective::AllReduce, 0)]);
    assert_eq!(with(Some(zero)), Ok(vec![]));
    // One byte is enough.
    let one = profile(&[(ParallelDim::Data, Collective::AllReduce, 1)]);
    assert_eq!(with(Some(one)).unwrap().len(), 2);
}

#[test]
fn a_rank_counts_once_however_many_dimensions_cross() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    // tp 1, dp 2, pp 2: rank = d + 2p. Ranks 0 and 3 are in rg0 (GPUs 0
    // and 4), ranks 1 and 2 in rg1 (GPUs 8 and 9). Both data groups
    // {0,1} and {2,3} and both pipeline groups {0,2} and {1,3} cross.
    let slots = [
        slot(0, 0, Some(0)),
        slot(1, 8, Some(4)),
        slot(2, 9, Some(4)),
        slot(3, 4, Some(2)),
    ];
    let both = profile(&[
        (ParallelDim::Data, Collective::AllReduce, GIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, GIB),
    ]);
    // 2 ranks × 400 000 × 25 % = 200 000 per leaf domain, not twice that.
    assert_eq!(
        reserve(
            &snapshot,
            &overlay,
            shape(1, 2, 2, 1, 1),
            Some(both),
            &slots,
            &share(2_500)
        ),
        Ok(vec![hold(m.fabric[0], 200_000), hold(m.fabric[1], 200_000)])
    );

    // With the stages laid out so that only the data groups cross, the
    // answer is the same: every rank still has a peer outside.
    let slots = [
        slot(0, 0, Some(0)),
        slot(1, 8, Some(4)),
        slot(2, 4, Some(2)),
        slot(3, 9, Some(4)),
    ];
    let data = profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)]);
    assert_eq!(
        reserve(
            &snapshot,
            &overlay,
            shape(1, 2, 2, 1, 1),
            Some(data),
            &slots,
            &share(2_500)
        ),
        Ok(vec![hold(m.fabric[0], 200_000), hold(m.fabric[1], 200_000)])
    );
    // Only the pipeline moves data, and its groups {0,2} and {1,3} each
    // stay in one leaf domain: nothing to reserve.
    let pipeline = profile(&[(ParallelDim::Pipeline, Collective::PointToPoint, GIB)]);
    assert_eq!(
        reserve(
            &snapshot,
            &overlay,
            shape(1, 2, 2, 1, 1),
            Some(pipeline),
            &slots,
            &share(2_500)
        ),
        Ok(vec![])
    );
}

#[test]
fn demand_follows_where_the_ranks_are() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    // tp 1, dp 3: two ranks in rg0 and one in rg1. The one group spans
    // both, so all three cross.
    let slots = [
        slot(0, 0, Some(0)),
        slot(1, 4, Some(2)),
        slot(2, 8, Some(4)),
    ];
    let comm = || Some(profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)]));
    assert_eq!(
        reserve(
            &snapshot,
            &overlay,
            shape(1, 1, 3, 1, 1),
            comm(),
            &slots,
            &share(4_000)
        ),
        Ok(vec![hold(m.fabric[0], 320_000), hold(m.fabric[1], 160_000)])
    );
    // A rank with no NIC adds nothing: rg0 has no demand left at all.
    let slots = [slot(0, 0, None), slot(1, 8, Some(4))];
    assert_eq!(
        reserve(
            &snapshot,
            &overlay,
            shape(1, 1, 2, 1, 1),
            comm(),
            &slots,
            &share(5_000)
        ),
        Ok(vec![hold(m.fabric[1], 200_000)])
    );
}

#[test]
fn room_is_headroom_less_the_overlay() {
    let m = mini();
    let (j, slots) = two_leaves(&m);
    let with = |snapshot: &ClusterSnapshot, overlay: &Overlay| {
        reservations(
            snapshot,
            overlay,
            &j.plan,
            &j.request.shape,
            &j.request,
            &slots,
            &share(2_000),
        )
    };
    let idle = empty_snapshot(&m.topology);

    // 320 000 Mbps are needed on each uplink. With 40 000 spoken for on
    // L1–S0, exactly 320 000 are left.
    let mut overlay = Overlay::new(&m.topology);
    overlay.add_bandwidth(&[hold(m.fabric[1], 40_000)]);
    assert!(with(&idle, &overlay).is_ok());
    // One more and rg1 fails.
    overlay.add_bandwidth(&[hold(m.fabric[1], 1)]);
    let reason = with(&idle, &overlay).unwrap_err();
    assert_eq!(
        exceeded(&reason),
        (
            ReasonCode::BandwidthExceeded,
            Some(TopologyLevel::Leaf),
            Some(m.leaves[1])
        )
    );
    assert_eq!(
        reason.detail,
        format!(
            "link {} needs 320000 Mbps and has 319999 Mbps of room",
            m.fabric[1]
        )
    );
    // The overlay was only read.
    assert_eq!(overlay.extra_mbps(m.fabric[1]), 40_001);
    assert_eq!(overlay.extra_mbps(m.fabric[0]), 0);

    // An allocation that already holds 50 000 Mbps on L0–S0.
    let other = Allocation::new(
        "other".parse().unwrap(),
        "w-other".parse().unwrap(),
        Attempt::ZERO,
        Epoch::ZERO,
        vec![RankAssignment {
            rank: 0,
            role: "worker".into(),
            gpu: common::gpu(16),
            nic: None,
        }],
        vec![],
        None,
        vec![hold(m.fabric[0], 50_000)],
        vec![],
        AllocationState::Running,
    )
    .unwrap();
    let committed = snapshot_with(&m.topology, vec![], vec![other], vec![]);
    assert_eq!(committed.headroom(m.fabric[0]), 310_000);
    let reason = with(&committed, &Overlay::new(&m.topology)).unwrap_err();
    assert_eq!(exceeded(&reason).2, Some(m.leaves[0]));
}

#[test]
fn excluded_uplinks_carry_nothing() {
    // The mini cluster's leaf domains have one uplink each: with it out,
    // there is no way out of rg0.
    let m = mini();
    let (j, slots) = two_leaves(&m);
    let down = snapshot_with(
        &m.topology,
        vec![record(
            ComponentRef::Link(m.fabric[0]),
            HealthState::Quarantined,
        )],
        vec![],
        vec![],
    );
    let reason = reservations(
        &down,
        &Overlay::new(&m.topology),
        &j.plan,
        &j.request.shape,
        &j.request,
        &slots,
        &share(1_000),
    )
    .unwrap_err();
    assert_eq!(
        exceeded(&reason),
        (
            ReasonCode::BandwidthExceeded,
            Some(TopologyLevel::Leaf),
            Some(m.leaves[0])
        )
    );
    assert_eq!(reason.detail, "160000 Mbps to carry and no usable uplink");
}

/// tp 8, dp 4 on an HGX pod of 2 units of 2 nodes: two nodes per unit.
fn across_units(topology: &Arc<Topology>) -> (Job, Vec<RankSlot>, [DomainId; 2]) {
    let units = topology.domains_at(TopologyLevel::Leaf);
    let units = [units[0], units[1]];
    let j = job(
        topology,
        shape(8, 1, 4, 1, 1),
        Some(data_comm(GIB)),
        any_h100(),
    );
    let selection = split_selection(
        topology,
        &j,
        topology.root(),
        &[(units[0], 16), (units[1], 16)],
    )
    .unwrap();
    let slots = map_ranks(
        &empty_snapshot(topology),
        &Overlay::new(topology),
        &j.filters,
        &j.plan,
        &j.request.shape,
        &j.request,
        &selection,
        &mut MapScratch::new(),
    )
    .unwrap();
    (j, slots, units)
}

#[test]
fn demand_is_spread_evenly_over_the_uplinks() {
    let topology = hgx(2, 2);
    let (j, slots, units) = across_units(&topology);
    let snapshot = empty_snapshot(&topology);
    let got = reservations(
        &snapshot,
        &Overlay::new(&topology),
        &j.plan,
        &j.request.shape,
        &j.request,
        &slots,
        &PlacementConfig::default(),
    )
    .unwrap();

    // Each unit: 16 ranks × 400 000 × 50 % = 3 200 000 Mbps over its
    // 8 rails × 4 spines = 32 uplinks: 100 000 Mbps each.
    let mut expected: Vec<LinkId> = units
        .iter()
        .flat_map(|&unit| topology.uplinks(unit))
        .collect();
    assert_eq!(expected.len(), 64);
    expected.sort_unstable();
    assert_eq!(got.iter().map(|r| r.link()).collect::<Vec<_>>(), expected);
    assert!(got.iter().all(|r| r.mbps() == 100_000));
    // Sorted by link, one reservation per link.
    assert!(got.windows(2).all(|w| w[0].link() < w[1].link()));
    // The index accepts them.
    assert_eq!(snapshot.bandwidth().can_reserve(&got), Ok(()));
}

#[test]
fn shares_round_up_and_skip_excluded_links() {
    let topology = hgx(2, 2);
    let (j, slots, units) = across_units(&topology);
    let dead = topology.uplinks(units[0])[5];
    let snapshot = snapshot_with(
        &topology,
        vec![record(ComponentRef::Link(dead), HealthState::Quarantined)],
        vec![],
        vec![],
    );
    let got = reservations(
        &snapshot,
        &Overlay::new(&topology),
        &j.plan,
        &j.request.shape,
        &j.request,
        &slots,
        &PlacementConfig::default(),
    )
    .unwrap();
    let per_link: BTreeMap<LinkId, u64> = got.iter().map(|r| (r.link(), r.mbps())).collect();
    assert_eq!(per_link.len(), 63);
    assert!(!per_link.contains_key(&dead));
    // Unit 0: 3 200 000 over 31 links is 103 225.8, rounded up.
    for link in topology.uplinks(units[0]) {
        if link != dead {
            assert_eq!(per_link[&link], 103_226, "{link}");
        }
    }
    for link in topology.uplinks(units[1]) {
        assert_eq!(per_link[&link], 100_000, "{link}");
    }
}

#[test]
fn an_odd_demand_rounds_up_on_each_link() {
    // A fat tree whose NICs run at 100 002 Mbps. GPUs 0 and 2 are under
    // different edge switches of pod 0, each with two uplinks.
    let params = FatTreeParams {
        fabric: FabricParams {
            nic_bandwidth_mbps: 100_002,
            ..FabricParams::default()
        },
        ..FatTreeParams::default()
    };
    let topology = Arc::new(fat_tree::generate(&params).unwrap());
    let snapshot = empty_snapshot(&topology);
    let slots = [slot(0, 0, Some(0)), slot(1, 2, Some(2))];
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)]);
    let got = reserve(
        &snapshot,
        &Overlay::new(&topology),
        shape(1, 1, 2, 1, 1),
        Some(comm),
        &slots,
        &PlacementConfig::default(),
    )
    .unwrap();
    // 100 002 × 50 % = 50 001 Mbps over two uplinks: 25 000.5, so 25 001.
    let edges = topology.domains_at(TopologyLevel::Leaf);
    let mut expected: Vec<LinkId> = [edges[0], edges[1]]
        .iter()
        .flat_map(|&edge| topology.uplinks(edge))
        .collect();
    expected.sort_unstable();
    assert_eq!(expected.len(), 4);
    assert_eq!(
        got,
        expected
            .into_iter()
            .map(|link| hold(link, 25_001))
            .collect::<Vec<_>>()
    );
}

/// Two leaf domains whose leaf switches are cabled straight to each
/// other: the one link leaves both. GPU 0 is under leaf A and GPU 1
/// under leaf B. Returns the topology, the two domains and the link.
fn back_to_back() -> (Arc<Topology>, [DomainId; 2], LinkId) {
    let mut b = TopologyBuilder::new();
    let site = b.add_domain(TopologyLevel::Site, None, "site", BTreeMap::new());
    let spec = GpuSpec::new(GpuModel::H100Sxm, 81_920, 7_200_000, true).unwrap();
    let mut leaves = Vec::new();
    let mut switches = Vec::new();
    for name in ["a", "b"] {
        let leaf = b.add_domain(TopologyLevel::Leaf, Some(site), name, BTreeMap::new());
        let nvl = b.add_domain(
            TopologyLevel::NvlinkDomain,
            Some(leaf),
            format!("{name}/nvl"),
            BTreeMap::new(),
        );
        let node_domain = b.add_domain(
            TopologyLevel::Node,
            Some(nvl),
            format!("{name}/node"),
            BTreeMap::new(),
        );
        let pcie = b.add_domain(
            TopologyLevel::PcieSwitch,
            Some(node_domain),
            format!("{name}/pcie"),
            BTreeMap::new(),
        );
        let node = b.add_node(node_domain);
        b.add_gpu(node, spec.clone(), nvl, pcie, 0);
        let nic = b.add_nic(node, RailId::new(0), PlaneId::new(0), pcie, 0, 400_000);
        let switch = b.add_switch(SwitchRole::Leaf, Some(PlaneId::new(0)), leaf);
        b.add_link(
            Endpoint::Nic(nic),
            Endpoint::Switch(switch),
            LinkKind::Infiniband,
            400_000,
            10_000,
        );
        leaves.push(leaf);
        switches.push(switch);
    }
    let link = b.add_link(
        Endpoint::Switch(switches[0]),
        Endpoint::Switch(switches[1]),
        LinkKind::Infiniband,
        400_000,
        10_000,
    );
    (Arc::new(b.build().unwrap()), [leaves[0], leaves[1]], link)
}

#[test]
fn a_link_that_leaves_two_domains_gets_both_shares() {
    let (topology, leaves, link) = back_to_back();
    assert_eq!(topology.uplinks(leaves[0]), [link]);
    assert_eq!(topology.uplinks(leaves[1]), [link]);
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let slots = [slot(0, 0, Some(0)), slot(1, 1, Some(1))];
    let comm = || Some(profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)]));
    let with = |bp| {
        reserve(
            &snapshot,
            &overlay,
            shape(1, 1, 2, 1, 1),
            comm(),
            &slots,
            &share(bp),
        )
    };

    // Each side: 400 000 × 20 % = 80 000 Mbps, merged into one
    // reservation of 160 000.
    assert_eq!(with(2_000), Ok(vec![hold(link, 160_000)]));
    // 45 % each is 360 000 together: exactly the headroom.
    assert_eq!(with(4_500), Ok(vec![hold(link, 360_000)]));
    // Each share alone would fit; together they do not. The lower domain
    // is named.
    let reason = with(4_501).unwrap_err();
    assert_eq!(
        exceeded(&reason),
        (
            ReasonCode::BandwidthExceeded,
            Some(TopologyLevel::Leaf),
            Some(leaves[0])
        )
    );
    assert_eq!(
        reason.detail,
        format!("link {link} needs 360080 Mbps and has 360000 Mbps of room")
    );
}

#[test]
fn the_uplinks_used_are_those_the_topology_reports() {
    // For every leaf domain of every cluster here, the links a crossing
    // rank reserves on are exactly `Topology::uplinks`.
    let m = mini();
    let pod = hgx(2, 2);
    let (tiny, _, _) = back_to_back();
    for topology in [&m.topology, &pod, &tiny] {
        let snapshot = empty_snapshot(topology);
        let overlay = Overlay::new(topology);
        let leaves = topology.domains_at(TopologyLevel::Leaf);
        for (i, &here) in leaves.iter().enumerate() {
            let there = leaves[(i + 1) % leaves.len()];
            let (a, b) = (topology.gpus_in(here)[0], topology.gpus_in(there)[0]);
            let nic = |g| Some(topology.nics_of(g)[0].get());
            // Only the rank under `here` has a NIC, so only `here` has
            // demand.
            let slots = [slot(0, a.get(), nic(a)), slot(1, b.get(), None)];
            let request = common::training_request(
                shape(1, 1, 2, 1, 1),
                Some(profile(&[(ParallelDim::Data, Collective::AllReduce, GIB)])),
                topsched_model::constraints::Constraints::for_gpu(
                    topsched_model::constraints::GpuSelector::MinMemory { mib: 1 },
                ),
            );
            let plan = topsched_placement::shape_planner::plan(
                topology,
                &request,
                &PlacementConfig::default(),
            )
            .unwrap();
            let got = reservations(
                &snapshot,
                &overlay,
                &plan,
                &request.shape,
                &request,
                &slots,
                &share(1),
            );
            let uplinks = topology.uplinks(here);
            match got {
                Ok(reserved) => assert_eq!(
                    reserved.iter().map(|r| r.link()).collect::<Vec<_>>(),
                    uplinks,
                    "{here}"
                ),
                // rg2's plane-1 NICs sit under a leaf with no uplinks, but
                // the domain itself has one; a domain with none fails.
                Err(reason) => {
                    assert!(uplinks.is_empty(), "{here}: {reason:?}");
                    assert_eq!(reason.domain, Some(here));
                }
            }
        }
    }
}

#[test]
fn reservations_refuse_ranks_that_do_not_match_the_plan() {
    let m = mini();
    let (j, slots) = two_leaves(&m);
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    let reason = reservations(
        &snapshot,
        &overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        &slots[..7],
        &PlacementConfig::default(),
    )
    .unwrap_err();
    assert_eq!(reason.code, ReasonCode::ConstraintUnsatisfiable);
    assert!(
        reason.detail.starts_with(MALFORMED_INPUT),
        "{}",
        reason.detail
    );
}

#[test]
fn reservations_are_deterministic() {
    let topology = hgx(2, 2);
    let (j, slots, _) = across_units(&topology);
    let run = || {
        reservations(
            &empty_snapshot(&topology),
            &Overlay::new(&topology),
            &j.plan,
            &j.request.shape,
            &j.request,
            &slots,
            &PlacementConfig::default(),
        )
    };
    let first = run();
    assert!(first.is_ok());
    for _ in 0..3 {
        assert_eq!(run(), first);
    }
    let _ = gpus([0]);
}
