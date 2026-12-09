//! The physical cluster: domains, GPUs, NICs, nodes, switches and links.
//!
//! These types describe single elements and check only what each element
//! can check about itself. Rules that span elements, such as "a domain's
//! parent is exactly one level wider" or "every GPU a node lists exists",
//! belong to the topology builder, which sees the whole graph.
//!
//! Types with invariants keep their fields private and validate in `new`
//! and during deserialization. Types without invariants are plain records
//! with public fields.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::gpu::GpuSpec;
use crate::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, RailId, SwitchId};

/// A level of the topology hierarchy.
///
/// Ordered from widest to narrowest, so a wider level compares as less than
/// a narrower one: `Site < Plane < … < Gpu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TopologyLevel {
    /// A whole site or data center.
    Site,
    /// A fabric plane.
    Plane,
    /// A group of spine switches.
    SpineGroup,
    /// The nodes under one leaf switch.
    Leaf,
    /// The GPUs joined by one NVLink fabric.
    NvlinkDomain,
    /// One compute node.
    Node,
    /// The devices under one PCIe switch.
    PcieSwitch,
    /// One GPU.
    Gpu,
}

impl TopologyLevel {
    /// Every level, from widest to narrowest.
    pub const ALL: [Self; 8] = [
        Self::Site,
        Self::Plane,
        Self::SpineGroup,
        Self::Leaf,
        Self::NvlinkDomain,
        Self::Node,
        Self::PcieSwitch,
        Self::Gpu,
    ];

    /// The next wider level, or `None` for [`TopologyLevel::Site`].
    #[must_use]
    pub const fn parent_level(self) -> Option<Self> {
        match self {
            Self::Site => None,
            Self::Plane => Some(Self::Site),
            Self::SpineGroup => Some(Self::Plane),
            Self::Leaf => Some(Self::SpineGroup),
            Self::NvlinkDomain => Some(Self::Leaf),
            Self::Node => Some(Self::NvlinkDomain),
            Self::PcieSwitch => Some(Self::Node),
            Self::Gpu => Some(Self::PcieSwitch),
        }
    }

    /// The next narrower level, or `None` for [`TopologyLevel::Gpu`].
    #[must_use]
    pub const fn child_level(self) -> Option<Self> {
        match self {
            Self::Site => Some(Self::Plane),
            Self::Plane => Some(Self::SpineGroup),
            Self::SpineGroup => Some(Self::Leaf),
            Self::Leaf => Some(Self::NvlinkDomain),
            Self::NvlinkDomain => Some(Self::Node),
            Self::Node => Some(Self::PcieSwitch),
            Self::PcieSwitch => Some(Self::Gpu),
            Self::Gpu => None,
        }
    }
}

/// A node in the topology tree: a site, plane, leaf, NVLink domain and so on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "DomainRepr")]
pub struct Domain {
    id: DomainId,
    level: TopologyLevel,
    parent: Option<DomainId>,
    name: String,
    labels: BTreeMap<String, String>,
}

impl Domain {
    /// Creates a domain.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Inconsistent`] if a site has a parent, if any
    /// other level lacks one, or if the domain is its own parent.
    pub fn new(
        id: DomainId,
        level: TopologyLevel,
        parent: Option<DomainId>,
        name: impl Into<String>,
        labels: BTreeMap<String, String>,
    ) -> Result<Self> {
        let problem = match (level, parent) {
            (TopologyLevel::Site, Some(_)) => Some("a site domain must not have a parent"),
            (TopologyLevel::Site, None) => None,
            (_, None) => Some("only a site domain may lack a parent"),
            (_, Some(p)) if p == id => Some("a domain cannot be its own parent"),
            (_, Some(_)) => None,
        };
        if let Some(problem) = problem {
            return Err(ModelError::Inconsistent {
                reason: format!("domain {id}: {problem}"),
            });
        }
        Ok(Self {
            id,
            level,
            parent,
            name: name.into(),
            labels,
        })
    }

    /// The domain's ID.
    #[must_use]
    pub fn id(&self) -> DomainId {
        self.id
    }

    /// The domain's level.
    #[must_use]
    pub fn level(&self) -> TopologyLevel {
        self.level
    }

    /// The enclosing domain. `None` exactly when this is a site.
    #[must_use]
    pub fn parent(&self) -> Option<DomainId> {
        self.parent
    }

    /// A human-readable name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Free-form key/value labels.
    #[must_use]
    pub fn labels(&self) -> &BTreeMap<String, String> {
        &self.labels
    }
}

#[derive(Deserialize)]
struct DomainRepr {
    id: DomainId,
    level: TopologyLevel,
    parent: Option<DomainId>,
    name: String,
    #[serde(default)]
    labels: BTreeMap<String, String>,
}

impl TryFrom<DomainRepr> for Domain {
    type Error = ModelError;

    fn try_from(r: DomainRepr) -> Result<Self> {
        Self::new(r.id, r.level, r.parent, r.name, r.labels)
    }
}

/// One physical GPU and where it sits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gpu {
    /// The GPU's ID.
    pub id: GpuId,
    /// The node the GPU is installed in.
    pub node: NodeId,
    /// The GPU's hardware specification.
    pub spec: GpuSpec,
    /// The NVLink domain the GPU belongs to.
    pub nvlink_domain: DomainId,
    /// The PCIe switch domain the GPU hangs off.
    pub pcie_switch: DomainId,
    /// The NUMA node the GPU is attached to.
    pub numa_node: u8,
}

/// One network interface card and where it sits.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "NicRepr")]
pub struct Nic {
    id: NicId,
    node: NodeId,
    rail: RailId,
    plane: PlaneId,
    pcie_switch: DomainId,
    numa_node: u8,
    bandwidth_mbps: u64,
}

impl Nic {
    /// Creates a NIC.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidQuantity`] if `bandwidth_mbps` is zero.
    pub fn new(
        id: NicId,
        node: NodeId,
        rail: RailId,
        plane: PlaneId,
        pcie_switch: DomainId,
        numa_node: u8,
        bandwidth_mbps: u64,
    ) -> Result<Self> {
        if bandwidth_mbps == 0 {
            return Err(ModelError::InvalidQuantity {
                field: "bandwidth_mbps",
                value: 0,
                reason: "a NIC must have bandwidth",
            });
        }
        Ok(Self {
            id,
            node,
            rail,
            plane,
            pcie_switch,
            numa_node,
            bandwidth_mbps,
        })
    }

    /// The NIC's ID.
    #[must_use]
    pub fn id(&self) -> NicId {
        self.id
    }

    /// The node the NIC is installed in.
    #[must_use]
    pub fn node(&self) -> NodeId {
        self.node
    }

    /// The rail the NIC is cabled to.
    #[must_use]
    pub fn rail(&self) -> RailId {
        self.rail
    }

    /// The fabric plane the NIC is cabled to.
    #[must_use]
    pub fn plane(&self) -> PlaneId {
        self.plane
    }

    /// The PCIe switch domain the NIC hangs off.
    #[must_use]
    pub fn pcie_switch(&self) -> DomainId {
        self.pcie_switch
    }

    /// The NUMA node the NIC is attached to.
    #[must_use]
    pub fn numa_node(&self) -> u8 {
        self.numa_node
    }

    /// Line rate, in megabits per second. Never zero.
    #[must_use]
    pub fn bandwidth_mbps(&self) -> u64 {
        self.bandwidth_mbps
    }
}

#[derive(Deserialize)]
struct NicRepr {
    id: NicId,
    node: NodeId,
    rail: RailId,
    plane: PlaneId,
    pcie_switch: DomainId,
    numa_node: u8,
    bandwidth_mbps: u64,
}

impl TryFrom<NicRepr> for Nic {
    type Error = ModelError;

    fn try_from(r: NicRepr) -> Result<Self> {
        Self::new(
            r.id,
            r.node,
            r.rail,
            r.plane,
            r.pcie_switch,
            r.numa_node,
            r.bandwidth_mbps,
        )
    }
}

/// One compute node and the devices in it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "NodeRepr")]
pub struct Node {
    id: NodeId,
    domain: DomainId,
    gpus: Vec<GpuId>,
    nics: Vec<NicId>,
}

impl Node {
    /// Creates a node. `gpus` and `nics` may be in any order; they are
    /// stored sorted.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::DuplicateEntry`] if either list repeats an ID.
    pub fn new(id: NodeId, domain: DomainId, gpus: Vec<GpuId>, nics: Vec<NicId>) -> Result<Self> {
        Ok(Self {
            id,
            domain,
            gpus: sorted_unique("GpuId", gpus)?,
            nics: sorted_unique("NicId", nics)?,
        })
    }

    /// The node's ID.
    #[must_use]
    pub fn id(&self) -> NodeId {
        self.id
    }

    /// The node-level domain this node corresponds to.
    #[must_use]
    pub fn domain(&self) -> DomainId {
        self.domain
    }

    /// The node's GPUs, sorted, with no duplicates.
    #[must_use]
    pub fn gpus(&self) -> &[GpuId] {
        &self.gpus
    }

    /// The node's NICs, sorted, with no duplicates.
    #[must_use]
    pub fn nics(&self) -> &[NicId] {
        &self.nics
    }
}

/// Sorts `items`, failing with [`ModelError::DuplicateEntry`] on a repeat.
pub(crate) fn sorted_unique<T: Ord + ToString>(
    kind: &'static str,
    mut items: Vec<T>,
) -> Result<Vec<T>> {
    items.sort_unstable();
    if let Some(pair) = items.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(ModelError::DuplicateEntry {
            kind,
            value: pair[0].to_string(),
        });
    }
    Ok(items)
}

#[derive(Deserialize)]
struct NodeRepr {
    id: NodeId,
    domain: DomainId,
    gpus: Vec<GpuId>,
    nics: Vec<NicId>,
}

impl TryFrom<NodeRepr> for Node {
    type Error = ModelError;

    fn try_from(r: NodeRepr) -> Result<Self> {
        Self::new(r.id, r.domain, r.gpus, r.nics)
    }
}

/// What a switch does in the fabric.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SwitchRole {
    /// Top-of-rack switch that nodes connect to.
    Leaf,
    /// Aggregates leaf switches.
    Spine,
    /// Aggregates spine switches.
    Core,
    /// Switch inside an NVLink fabric.
    NvSwitch,
}

/// One network switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Switch {
    /// The switch's ID.
    pub id: SwitchId,
    /// What the switch does.
    pub role: SwitchRole,
    /// The fabric plane it belongs to, if the fabric has planes.
    pub plane: Option<PlaneId>,
    /// The domain the switch serves.
    pub domain: DomainId,
}

/// The physical technology of a link.
///
/// Sorts in declaration order, so it can key an ordered map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LinkKind {
    /// NVLink.
    Nvlink,
    /// InfiniBand.
    Infiniband,
    /// Ethernet, including RoCE.
    Ethernet,
    /// PCIe.
    Pcie,
}

/// One end of a link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Endpoint {
    /// A GPU.
    Gpu(GpuId),
    /// A network interface card.
    Nic(NicId),
    /// A switch.
    Switch(SwitchId),
}

/// Oversubscription in basis points that means 1:1 (none).
pub const NO_OVERSUBSCRIPTION_BP: u32 = 10_000;

/// A link between two endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "LinkRepr")]
pub struct Link {
    id: LinkId,
    a: Endpoint,
    b: Endpoint,
    kind: LinkKind,
    bandwidth_mbps: u64,
    oversubscription_bp: u32,
}

impl Link {
    /// Creates a link.
    ///
    /// # Errors
    ///
    /// * [`ModelError::Inconsistent`] if `a` and `b` are the same endpoint.
    /// * [`ModelError::InvalidQuantity`] if `bandwidth_mbps` is zero or
    ///   `oversubscription_bp` is below [`NO_OVERSUBSCRIPTION_BP`].
    pub fn new(
        id: LinkId,
        a: Endpoint,
        b: Endpoint,
        kind: LinkKind,
        bandwidth_mbps: u64,
        oversubscription_bp: u32,
    ) -> Result<Self> {
        if a == b {
            return Err(ModelError::Inconsistent {
                reason: format!("link {id} joins {a:?} to itself"),
            });
        }
        if bandwidth_mbps == 0 {
            return Err(ModelError::InvalidQuantity {
                field: "bandwidth_mbps",
                value: 0,
                reason: "a link must have bandwidth",
            });
        }
        if oversubscription_bp < NO_OVERSUBSCRIPTION_BP {
            return Err(ModelError::InvalidQuantity {
                field: "oversubscription_bp",
                value: u64::from(oversubscription_bp),
                reason: "must be at least 10000 (1:1)",
            });
        }
        Ok(Self {
            id,
            a,
            b,
            kind,
            bandwidth_mbps,
            oversubscription_bp,
        })
    }

    /// The link's ID.
    #[must_use]
    pub fn id(&self) -> LinkId {
        self.id
    }

    /// The first endpoint.
    #[must_use]
    pub fn a(&self) -> Endpoint {
        self.a
    }

    /// The second endpoint. Never equal to [`Link::a`].
    #[must_use]
    pub fn b(&self) -> Endpoint {
        self.b
    }

    /// The link technology.
    #[must_use]
    pub fn kind(&self) -> LinkKind {
        self.kind
    }

    /// Line rate, in megabits per second. Never zero.
    #[must_use]
    pub fn bandwidth_mbps(&self) -> u64 {
        self.bandwidth_mbps
    }

    /// Oversubscription in basis points; 10 000 means 1:1, 20 000 means 2:1.
    #[must_use]
    pub fn oversubscription_bp(&self) -> u32 {
        self.oversubscription_bp
    }

    /// Whether `endpoint` is one of this link's ends.
    #[must_use]
    pub fn touches(&self, endpoint: Endpoint) -> bool {
        self.a == endpoint || self.b == endpoint
    }
}

#[derive(Deserialize)]
struct LinkRepr {
    id: LinkId,
    a: Endpoint,
    b: Endpoint,
    kind: LinkKind,
    bandwidth_mbps: u64,
    oversubscription_bp: u32,
}

impl TryFrom<LinkRepr> for Link {
    type Error = ModelError;

    fn try_from(r: LinkRepr) -> Result<Self> {
        Self::new(
            r.id,
            r.a,
            r.b,
            r.kind,
            r.bandwidth_mbps,
            r.oversubscription_bp,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use TopologyLevel as L;

    #[test]
    fn levels_sort_from_widest_to_narrowest() {
        let mut shuffled = [
            L::Gpu,
            L::Site,
            L::Node,
            L::Leaf,
            L::PcieSwitch,
            L::Plane,
            L::NvlinkDomain,
            L::SpineGroup,
        ];
        shuffled.sort();
        assert_eq!(shuffled, TopologyLevel::ALL);
        assert!(L::Site < L::Plane && L::Plane < L::SpineGroup && L::SpineGroup < L::Leaf);
        assert!(L::Leaf < L::NvlinkDomain && L::NvlinkDomain < L::Node && L::Node < L::PcieSwitch);
        assert!(L::PcieSwitch < L::Gpu);
    }

    #[test]
    fn parent_and_child_of_every_level() {
        let expected = [
            (L::Site, None, Some(L::Plane)),
            (L::Plane, Some(L::Site), Some(L::SpineGroup)),
            (L::SpineGroup, Some(L::Plane), Some(L::Leaf)),
            (L::Leaf, Some(L::SpineGroup), Some(L::NvlinkDomain)),
            (L::NvlinkDomain, Some(L::Leaf), Some(L::Node)),
            (L::Node, Some(L::NvlinkDomain), Some(L::PcieSwitch)),
            (L::PcieSwitch, Some(L::Node), Some(L::Gpu)),
            (L::Gpu, Some(L::PcieSwitch), None),
        ];
        assert_eq!(expected.map(|(l, _, _)| l), TopologyLevel::ALL);
        for (level, parent, child) in expected {
            assert_eq!(level.parent_level(), parent, "parent of {level:?}");
            assert_eq!(level.child_level(), child, "child of {level:?}");
        }
    }

    #[test]
    fn domain_parent_rules() {
        let d = |level, parent| Domain::new(DomainId::new(1), level, parent, "d", BTreeMap::new());
        assert!(d(L::Site, None).is_ok());
        assert!(d(L::Site, Some(DomainId::new(0))).is_err());
        for level in &TopologyLevel::ALL[1..] {
            assert!(d(*level, Some(DomainId::new(0))).is_ok(), "{level:?}");
            assert!(d(*level, None).is_err(), "{level:?}");
            assert!(
                d(*level, Some(DomainId::new(1))).is_err(),
                "{level:?} self-parent"
            );
        }
    }

    #[test]
    fn node_sorts_and_rejects_duplicates() {
        let node = Node::new(
            NodeId::new(0),
            DomainId::new(0),
            vec![GpuId::new(2), GpuId::new(0), GpuId::new(1)],
            vec![NicId::new(9), NicId::new(4)],
        )
        .unwrap();
        assert_eq!(node.gpus(), [GpuId::new(0), GpuId::new(1), GpuId::new(2)]);
        assert_eq!(node.nics(), [NicId::new(4), NicId::new(9)]);

        let err = Node::new(
            NodeId::new(0),
            DomainId::new(0),
            vec![GpuId::new(3), GpuId::new(3)],
            vec![],
        )
        .unwrap_err();
        assert_eq!(
            err,
            ModelError::DuplicateEntry {
                kind: "GpuId",
                value: "3".into()
            }
        );

        let err = Node::new(
            NodeId::new(0),
            DomainId::new(0),
            vec![],
            vec![NicId::new(1), NicId::new(1)],
        )
        .unwrap_err();
        assert_eq!(
            err,
            ModelError::DuplicateEntry {
                kind: "NicId",
                value: "1".into()
            }
        );
    }

    #[test]
    fn nic_bandwidth_boundary() {
        let nic = |bw| {
            Nic::new(
                NicId::new(0),
                NodeId::new(0),
                RailId::new(0),
                PlaneId::new(0),
                DomainId::new(0),
                0,
                bw,
            )
        };
        assert!(matches!(
            nic(0).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "bandwidth_mbps",
                value: 0,
                ..
            }
        ));
        assert_eq!(nic(1).unwrap().bandwidth_mbps(), 1);
    }

    #[test]
    fn link_rules() {
        let gpu = Endpoint::Gpu(GpuId::new(0));
        let nic = Endpoint::Nic(NicId::new(0));
        let link = |a, b, bw, os| Link::new(LinkId::new(0), a, b, LinkKind::Pcie, bw, os);

        assert!(link(gpu, nic, 1, 10_000).is_ok());
        assert!(matches!(
            link(gpu, gpu, 1, 10_000).unwrap_err(),
            ModelError::Inconsistent { .. }
        ));
        // Same numeric ID on different kinds is a different endpoint.
        assert!(link(gpu, nic, 1, 10_000).unwrap().touches(nic));
        assert!(matches!(
            link(gpu, nic, 1, 9_999).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "oversubscription_bp",
                value: 9_999,
                ..
            }
        ));
        assert!(matches!(
            link(gpu, nic, 0, 10_000).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "bandwidth_mbps",
                ..
            }
        ));
    }
}
