//! Fixtures shared by the integration tests.

#![allow(dead_code, clippy::needless_range_loop)]

pub mod world;

use std::collections::BTreeMap;

use topsched_model::allocation::{
    Allocation, AllocationState, BandwidthReservation, RankAssignment,
};
use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, Epoch, GpuId, LinkId, NicId, NodeId, PlaneId, RailId,
    ReservationId, SwitchId, Timestamp, WorkloadId,
};
use topsched_model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_model::topology::{
    Endpoint, LinkKind, SwitchRole, TopologyLevel, NO_OVERSUBSCRIPTION_BP,
};
use topsched_topology::generators::{
    dual_plane, fat_tree, hgx_superpod, nvl72_su, DualPlaneParams, FatTreeParams,
    HgxSuperpodParams, Nvl72SuParams,
};
use topsched_topology::{Topology, TopologyBuilder};

/// Line rate of the InfiniBand links of [`Mixed`].
pub const IB_MBPS: u64 = 400_000;

/// Line rate of the Ethernet links of [`Mixed`].
pub const ETH_MBPS: u64 = 100_000;

pub fn alloc(name: &str) -> AllocationId {
    name.parse().unwrap()
}

pub fn risk(value: u16) -> RiskScore {
    RiskScore::new(value).unwrap()
}

pub fn record(component: ComponentRef, state: HealthState, risk_value: u16) -> HealthRecord {
    HealthRecord::new(
        component,
        state,
        risk(risk_value),
        Vec::new(),
        Timestamp::from_millis(0),
    )
}

pub fn workload(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

pub fn reservation_id(name: &str) -> ReservationId {
    name.parse().unwrap()
}

pub fn hold(link: LinkId, mbps: u64) -> BandwidthReservation {
    BandwidthReservation::new(link, mbps).unwrap()
}

/// An allocation of workload `w-<id>` running rank `i` on `ranks[i]`.
pub fn allocation(
    id: &str,
    ranks: &[GpuId],
    spares: &[GpuId],
    bandwidth: &[(LinkId, u64)],
    state: AllocationState,
) -> Allocation {
    let ranks = (0u32..)
        .zip(ranks)
        .map(|(rank, &gpu)| RankAssignment {
            rank,
            role: "worker".into(),
            gpu,
            nic: None,
        })
        .collect();
    Allocation::new(
        alloc(id),
        workload(&format!("w-{id}")),
        Attempt::ZERO,
        Epoch::ZERO,
        ranks,
        Vec::new(),
        None,
        bandwidth
            .iter()
            .map(|&(link, mbps)| hold(link, mbps))
            .collect(),
        spares.to_vec(),
        state,
    )
    .unwrap()
}

/// A reservation held for workload `for_workload`.
pub fn reservation(
    id: &str,
    for_workload: &str,
    claims: &[(DomainId, u32)],
    state: ReservationState,
) -> Reservation {
    Reservation::new(
        reservation_id(id),
        workload(for_workload),
        claims
            .iter()
            .map(|&(domain, gpus)| DomainClaim::new(domain, gpus).unwrap())
            .collect(),
        Timestamp::from_millis(10),
        Timestamp::from_millis(20),
        Timestamp::from_millis(30),
        state,
    )
    .unwrap()
}

/// The default NVL72 cluster: one scalable unit of 8 racks of 72 GB200s.
pub fn nvl72_racks() -> Topology {
    nvl72_su::generate(&Nvl72SuParams::default()).unwrap()
}

fn spec(model: GpuModel) -> GpuSpec {
    GpuSpec::new(model, 81_920, 900_000, true).unwrap()
}

/// A small cluster with three GPU models, two planes, a multi-node NVLink
/// domain and dual-homed NICs.
///
/// ```text
/// site ── spine switch per plane
/// └── spine group
///     ├── leaf 0 ── leaf switches A and B per plane
///     │   ├── nvlink 0 ── node 0   (H100)
///     │   └── nvlink 1 ── node 1   (H100)
///     └── leaf 1 ── leaf switches A and B per plane
///         └── nvlink 2 ── node 2   (B200)
///                      └─ node 3   (GB200)
/// ```
///
/// Every node has two PCIe switches. Each PCIe switch carries two GPUs and
/// two NICs, one per plane, on the rail numbered like the PCIe switch.
/// Every NIC has an InfiniBand link to leaf switch A and an Ethernet link
/// to leaf switch B of its leaf and plane; every leaf switch has an
/// InfiniBand link to the spine switch of its plane.
pub struct Mixed {
    pub topology: Topology,
    pub site: DomainId,
    pub spine_group: DomainId,
    pub leaves: [DomainId; 2],
    pub nvlinks: [DomainId; 3],
    /// Per node: its Node-level domain.
    pub node_domains: [DomainId; 4],
    /// Per node and PCIe switch.
    pub pcie: [[DomainId; 2]; 4],
    pub nodes: [NodeId; 4],
    /// Per node: GPUs 0 and 1 on PCIe switch 0, GPUs 2 and 3 on switch 1.
    pub gpus: [[GpuId; 4]; 4],
    /// Per node, PCIe switch and plane.
    pub nics: [[[NicId; 2]; 2]; 4],
    /// Per node, PCIe switch and plane: the NIC's links to A and to B.
    pub nic_links: [[[[LinkId; 2]; 2]; 2]; 4],
    /// Per leaf and plane: switches A and B.
    pub leaf_switches: [[[SwitchId; 2]; 2]; 2],
    /// Per plane.
    pub spines: [SwitchId; 2],
    /// Per leaf and plane: the uplinks of A and of B.
    pub uplinks: [[[LinkId; 2]; 2]; 2],
}

/// The leaf each node of [`Mixed`] is under.
pub const NODE_LEAF: [usize; 4] = [0, 0, 1, 1];

/// The NVLink domain each node of [`Mixed`] is in.
pub const NODE_NVLINK: [usize; 4] = [0, 1, 2, 2];

pub fn node_model(node: usize) -> GpuModel {
    match node {
        0 | 1 => GpuModel::H100Sxm,
        2 => GpuModel::B200,
        _ => GpuModel::Gb200,
    }
}

pub fn mixed() -> Mixed {
    let mut b = TopologyBuilder::new();
    let domain = |b: &mut TopologyBuilder, level, parent: DomainId, name: &str| {
        b.add_domain(level, Some(parent), name, BTreeMap::new())
    };
    let site = b.add_domain(TopologyLevel::Site, None, "site", BTreeMap::new());
    let spine_group = domain(&mut b, TopologyLevel::SpineGroup, site, "sg");
    let leaves = [0, 1].map(|l| domain(&mut b, TopologyLevel::Leaf, spine_group, &format!("l{l}")));
    let nvlinks =
        [0usize, 0, 1].map(|leaf| domain(&mut b, TopologyLevel::NvlinkDomain, leaves[leaf], "nvl"));
    let node_domains =
        NODE_NVLINK.map(|nvl| domain(&mut b, TopologyLevel::Node, nvlinks[nvl], "node"));
    let pcie = node_domains
        .map(|node| [0, 1].map(|_| domain(&mut b, TopologyLevel::PcieSwitch, node, "pcie")));

    let nodes = node_domains.map(|d| b.add_node(d));
    let mut gpus = [[GpuId::new(0); 4]; 4];
    let mut nics = [[[NicId::new(0); 2]; 2]; 4];
    for n in 0..4 {
        for g in 0..4 {
            let switch = g / 2;
            gpus[n][g] = b.add_gpu(
                nodes[n],
                spec(node_model(n)),
                nvlinks[NODE_NVLINK[n]],
                pcie[n][switch],
                switch as u8,
            );
        }
        for switch in 0..2 {
            for plane in 0..2 {
                nics[n][switch][plane] = b.add_nic(
                    nodes[n],
                    RailId::new(switch as u16),
                    PlaneId::new(plane as u32),
                    pcie[n][switch],
                    switch as u8,
                    IB_MBPS,
                );
            }
        }
    }

    let spines =
        [0, 1].map(|plane| b.add_switch(SwitchRole::Spine, Some(PlaneId::new(plane)), site));
    let leaf_switches = leaves.map(|leaf| {
        [0, 1].map(|plane| {
            [0, 1].map(|_| b.add_switch(SwitchRole::Leaf, Some(PlaneId::new(plane)), leaf))
        })
    });

    let mut nic_links = [[[[LinkId::new(0); 2]; 2]; 2]; 4];
    for n in 0..4 {
        for switch in 0..2 {
            for plane in 0..2 {
                let nic = Endpoint::Nic(nics[n][switch][plane]);
                let [a, z] = leaf_switches[NODE_LEAF[n]][plane];
                nic_links[n][switch][plane] = [
                    b.add_link(
                        nic,
                        Endpoint::Switch(a),
                        LinkKind::Infiniband,
                        IB_MBPS,
                        NO_OVERSUBSCRIPTION_BP,
                    ),
                    b.add_link(
                        nic,
                        Endpoint::Switch(z),
                        LinkKind::Ethernet,
                        ETH_MBPS,
                        NO_OVERSUBSCRIPTION_BP,
                    ),
                ];
            }
        }
    }
    let mut uplinks = [[[LinkId::new(0); 2]; 2]; 2];
    for leaf in 0..2 {
        for plane in 0..2 {
            uplinks[leaf][plane] = leaf_switches[leaf][plane].map(|switch| {
                b.add_link(
                    Endpoint::Switch(switch),
                    Endpoint::Switch(spines[plane]),
                    LinkKind::Infiniband,
                    IB_MBPS,
                    NO_OVERSUBSCRIPTION_BP,
                )
            });
        }
    }

    Mixed {
        topology: b.build().expect("the mixed fixture is valid"),
        site,
        spine_group,
        leaves,
        nvlinks,
        node_domains,
        pcie,
        nodes,
        gpus,
        nics,
        nic_links,
        leaf_switches,
        spines,
        uplinks,
    }
}

/// Small clusters of every generated shape, plus [`mixed`], by name.
pub fn small_clusters() -> Vec<(&'static str, Topology)> {
    vec![
        ("mixed", mixed().topology),
        (
            "hgx_superpod",
            hgx_superpod::generate(&HgxSuperpodParams {
                num_sus: 2,
                nodes_per_su: 3,
                spines_per_rail: 2,
                ..HgxSuperpodParams::default()
            })
            .unwrap(),
        ),
        (
            "nvl72_su",
            nvl72_su::generate(&Nvl72SuParams {
                num_sus: 2,
                racks_per_su: 2,
                trays_per_rack: 3,
                gpus_per_tray: 4,
                leaves_per_rail: 2,
                spines_per_rail: 2,
                cores_per_rail: 1,
                ..Nvl72SuParams::default()
            })
            .unwrap(),
        ),
        (
            "dual_plane",
            dual_plane::generate(&DualPlaneParams {
                segments: 2,
                nodes_per_segment: 3,
                gpus_per_node: 4,
                aggs_per_plane: 2,
                ..DualPlaneParams::default()
            })
            .unwrap(),
        ),
        (
            "fat_tree",
            fat_tree::generate(&FatTreeParams {
                k: 4,
                gpus_per_node: 2,
                ..FatTreeParams::default()
            })
            .unwrap(),
        ),
    ]
}
