//! Fixtures shared by the integration tests.

#![allow(dead_code)]

use std::collections::BTreeMap;

use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, RailId, SwitchId};
use topsched_model::topology::{
    Endpoint, LinkKind, SwitchRole, TopologyLevel, NO_OVERSUBSCRIPTION_BP,
};
use topsched_topology::{Topology, TopologyBuilder, ValidationIssue};

pub const NIC_MBPS: u64 = 400_000;

pub fn spec() -> GpuSpec {
    GpuSpec::new(GpuModel::H100Sxm, 81_920, 900_000, true).unwrap()
}

pub fn domain(
    b: &mut TopologyBuilder,
    level: TopologyLevel,
    parent: DomainId,
    name: &str,
) -> DomainId {
    b.add_domain(level, Some(parent), name, BTreeMap::new())
}

/// Adds a well-formed InfiniBand link.
pub fn link(b: &mut TopologyBuilder, a: Endpoint, z: Endpoint) -> LinkId {
    b.add_link(a, z, LinkKind::Infiniband, NIC_MBPS, NO_OVERSUBSCRIPTION_BP)
}

pub fn sw(id: SwitchId) -> Endpoint {
    Endpoint::Switch(id)
}

pub fn nic(id: NicId) -> Endpoint {
    Endpoint::Nic(id)
}

/// Runs validation both directly and through `build`, checks that the two
/// agree, and returns the issues.
pub fn issues(b: TopologyBuilder) -> Vec<ValidationIssue> {
    let found = topsched_topology::validate(b.parts());
    match b.build() {
        Ok(_) => assert!(found.is_empty(), "build succeeded despite {found:?}"),
        Err(error) => {
            assert!(!found.is_empty(), "build failed without issues: {error}");
            assert_eq!(error.issues(), found);
        }
    }
    found
}

/// The nodes under each leaf, and the spine group above each leaf.
pub const NODE_LEAF: [usize; 4] = [0, 0, 1, 2];
pub const LEAF_SPINE_GROUP: [usize; 3] = [0, 0, 1];

/// A valid two-plane, three-tier cluster of HGX-style nodes.
///
/// ```text
/// site ── core switch per plane
/// ├── spine group 0 ── spine switch per plane
/// │   ├── leaf 0 ── leaf switch per plane
/// │   │   ├── nvlink 0 ── node 0
/// │   │   └── nvlink 1 ── node 1
/// │   └── leaf 1
/// │       └── nvlink 2 ── node 2
/// └── spine group 1
///     └── leaf 2
///         └── nvlink 3 ── node 3
/// ```
///
/// Every node has two PCIe switches. Each PCIe switch carries two GPUs and
/// two NICs, one per plane; the plane-1 NIC is added first, so NIC ID
/// order and plane order disagree. NICs link to the leaf switch of their
/// leaf and plane, leaf switches to the spine switch of their spine group
/// and plane, spine switches to the core switch of their plane.
pub struct Cluster {
    pub b: TopologyBuilder,
    pub site: DomainId,
    pub spine_groups: [DomainId; 2],
    pub leaves: [DomainId; 3],
    /// Per node: its NVLink domain, Node domain and two PCIe switches.
    pub nvlink: [DomainId; 4],
    pub node_domains: [DomainId; 4],
    pub pcie: [[DomainId; 2]; 4],
    pub nodes: [NodeId; 4],
    /// Per node: GPUs 0 and 1 on PCIe switch 0, GPUs 2 and 3 on switch 1.
    pub gpus: [[GpuId; 4]; 4],
    /// Per node, indexed by `2 * pcie + plane`.
    pub nics: [[NicId; 4]; 4],
    /// Indexed like `nics`.
    pub nic_links: [[LinkId; 4]; 4],
    /// Per leaf, per plane.
    pub leaf_switches: [[SwitchId; 2]; 3],
    pub leaf_uplinks: [[LinkId; 2]; 3],
    /// Per spine group, per plane.
    pub spine_switches: [[SwitchId; 2]; 2],
    pub spine_uplinks: [[LinkId; 2]; 2],
    /// Per plane.
    pub core_switches: [SwitchId; 2],
}

pub const PLANES: [PlaneId; 2] = [PlaneId::new(0), PlaneId::new(1)];

impl Cluster {
    pub fn new() -> Self {
        use TopologyLevel as L;
        let mut b = TopologyBuilder::new();
        let site = b.add_domain(L::Site, None, "site", BTreeMap::new());
        let spine_groups = [0, 1].map(|i| domain(&mut b, L::SpineGroup, site, &format!("sg-{i}")));
        let leaves = [0, 1, 2].map(|i| {
            let parent = spine_groups[LEAF_SPINE_GROUP[i]];
            domain(&mut b, L::Leaf, parent, &format!("leaf-{i}"))
        });

        let core_switches = PLANES.map(|p| b.add_switch(SwitchRole::Core, Some(p), site));
        let spine_switches =
            spine_groups.map(|sg| PLANES.map(|p| b.add_switch(SwitchRole::Spine, Some(p), sg)));
        let leaf_switches =
            leaves.map(|leaf| PLANES.map(|p| b.add_switch(SwitchRole::Leaf, Some(p), leaf)));
        let spine_uplinks = [0, 1].map(|sg| {
            [0, 1].map(|p| link(&mut b, sw(spine_switches[sg][p]), sw(core_switches[p])))
        });
        let leaf_uplinks = [0, 1, 2].map(|leaf| {
            let sg = LEAF_SPINE_GROUP[leaf];
            [0, 1].map(|p| {
                link(
                    &mut b,
                    sw(leaf_switches[leaf][p]),
                    sw(spine_switches[sg][p]),
                )
            })
        });

        let mut nvlink = [site; 4];
        let mut node_domains = [site; 4];
        let mut pcie = [[site; 2]; 4];
        let mut nodes = [NodeId::new(0); 4];
        let mut gpus = [[GpuId::new(0); 4]; 4];
        let mut nics = [[NicId::new(0); 4]; 4];
        let mut nic_links = [[LinkId::new(0); 4]; 4];
        for n in 0..4 {
            let leaf = NODE_LEAF[n];
            nvlink[n] = domain(&mut b, L::NvlinkDomain, leaves[leaf], &format!("nvl-{n}"));
            node_domains[n] = domain(&mut b, L::Node, nvlink[n], &format!("node-{n}"));
            nodes[n] = b.add_node(node_domains[n]);
            for s in 0..2 {
                let name = format!("node-{n}-pcie-{s}");
                pcie[n][s] = domain(&mut b, L::PcieSwitch, node_domains[n], &name);
                let numa = s as u8;
                for g in 0..2 {
                    gpus[n][2 * s + g] = b.add_gpu(nodes[n], spec(), nvlink[n], pcie[n][s], numa);
                }
                for p in [1, 0] {
                    let rail = RailId::new(s as u16);
                    let id = b.add_nic(nodes[n], rail, PLANES[p], pcie[n][s], numa, NIC_MBPS);
                    nics[n][2 * s + p] = id;
                    nic_links[n][2 * s + p] = link(&mut b, nic(id), sw(leaf_switches[leaf][p]));
                }
            }
        }

        Self {
            b,
            site,
            spine_groups,
            leaves,
            nvlink,
            node_domains,
            pcie,
            nodes,
            gpus,
            nics,
            nic_links,
            leaf_switches,
            leaf_uplinks,
            spine_switches,
            spine_uplinks,
            core_switches,
        }
    }

    /// Builds the topology, keeping the IDs.
    pub fn build(self) -> (Topology, Ids) {
        let Self {
            b,
            site,
            spine_groups,
            leaves,
            nvlink,
            node_domains,
            pcie,
            nodes,
            gpus,
            nics,
            nic_links,
            leaf_switches,
            leaf_uplinks,
            spine_switches,
            spine_uplinks,
            core_switches,
        } = self;
        let topology = b.build().expect("the fixture is valid");
        let ids = Ids {
            site,
            spine_groups,
            leaves,
            nvlink,
            node_domains,
            pcie,
            nodes,
            gpus,
            nics,
            nic_links,
            leaf_switches,
            leaf_uplinks,
            spine_switches,
            spine_uplinks,
            core_switches,
        };
        (topology, ids)
    }
}

/// The IDs of a built [`Cluster`]; fields as documented there.
pub struct Ids {
    pub site: DomainId,
    pub spine_groups: [DomainId; 2],
    pub leaves: [DomainId; 3],
    pub nvlink: [DomainId; 4],
    pub node_domains: [DomainId; 4],
    pub pcie: [[DomainId; 2]; 4],
    pub nodes: [NodeId; 4],
    pub gpus: [[GpuId; 4]; 4],
    pub nics: [[NicId; 4]; 4],
    pub nic_links: [[LinkId; 4]; 4],
    pub leaf_switches: [[SwitchId; 2]; 3],
    pub leaf_uplinks: [[LinkId; 2]; 3],
    pub spine_switches: [[SwitchId; 2]; 2],
    pub spine_uplinks: [[LinkId; 2]; 2],
    pub core_switches: [SwitchId; 2],
}

/// A one-GPU host added by [`host`].
pub struct Host {
    pub nvlink: DomainId,
    pub node_domain: DomainId,
    pub pcie: DomainId,
    pub node: NodeId,
    pub gpu: GpuId,
    /// One NIC per requested plane, in the order requested.
    pub nics: Vec<NicId>,
}

/// Adds a node with one PCIe switch, one GPU and one NIC per plane in
/// `planes`. The node goes under `nvlink` if given, otherwise under a new
/// NVLink domain below `leaf`. The NICs are left unlinked.
pub fn host(
    b: &mut TopologyBuilder,
    leaf: DomainId,
    nvlink: Option<DomainId>,
    planes: &[u32],
) -> Host {
    use TopologyLevel as L;
    let nvlink = nvlink.unwrap_or_else(|| domain(b, L::NvlinkDomain, leaf, "nvl"));
    let node_domain = domain(b, L::Node, nvlink, "node");
    let pcie = domain(b, L::PcieSwitch, node_domain, "pcie");
    let node = b.add_node(node_domain);
    let gpu = b.add_gpu(node, spec(), nvlink, pcie, 0);
    let nics = planes
        .iter()
        .map(|&p| b.add_nic(node, RailId::new(0), PlaneId::new(p), pcie, 0, NIC_MBPS))
        .collect();
    Host {
        nvlink,
        node_domain,
        pcie,
        node,
        gpu,
        nics,
    }
}
