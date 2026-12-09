//! Incremental construction of a [`Topology`].
//!
//! [`TopologyBuilder`] hands out dense IDs as elements are added and never
//! panics on bad input. Anything wrong — a dangling reference, a broken
//! structural rule, a rejected `topsched-model` constructor — is reported
//! by [`TopologyBuilder::build`] as a list of
//! [`ValidationIssue`]s.

use std::collections::BTreeMap;

use topsched_model::error::ModelError;
use topsched_model::gpu::GpuSpec;
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, RailId, SwitchId};
use topsched_model::topology::{
    Domain, Endpoint, Gpu, Link, LinkKind, Nic, Node, Switch, SwitchRole, TopologyLevel,
};

use crate::graph::Topology;
use crate::validate::{validate, ElementId, ValidationIssue};
use crate::TopologyError;

/// A domain as it was handed to the builder.
#[derive(Clone, Debug)]
pub(crate) struct DomainPart {
    pub(crate) level: TopologyLevel,
    pub(crate) parent: Option<DomainId>,
    pub(crate) name: String,
    pub(crate) labels: BTreeMap<String, String>,
}

/// A node, with the device lists the builder accumulates for it.
#[derive(Clone, Debug)]
pub(crate) struct NodePart {
    pub(crate) domain: DomainId,
    pub(crate) gpus: Vec<GpuId>,
    pub(crate) nics: Vec<NicId>,
}

/// A NIC as it was handed to the builder.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NicPart {
    pub(crate) node: NodeId,
    pub(crate) rail: RailId,
    pub(crate) plane: PlaneId,
    pub(crate) pcie_switch: DomainId,
    pub(crate) numa_node: u8,
    pub(crate) bandwidth_mbps: u64,
}

/// A link as it was handed to the builder.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinkPart {
    pub(crate) a: Endpoint,
    pub(crate) b: Endpoint,
    pub(crate) kind: LinkKind,
    pub(crate) bandwidth_mbps: u64,
    pub(crate) oversubscription_bp: u32,
}

/// An unvalidated cluster description: everything a [`TopologyBuilder`] has
/// been given so far.
///
/// Each vector is indexed by the numeric value of the element's ID. The
/// contents are opaque; obtain a value from [`TopologyBuilder::parts`] and
/// pass it to [`validate`].
#[derive(Clone, Debug, Default)]
pub struct TopologyParts {
    pub(crate) domains: Vec<DomainPart>,
    pub(crate) nodes: Vec<NodePart>,
    pub(crate) gpus: Vec<Gpu>,
    pub(crate) nics: Vec<NicPart>,
    pub(crate) switches: Vec<Switch>,
    pub(crate) links: Vec<LinkPart>,
    /// `topsched-model` constructor failures, in the order they happened.
    pub(crate) model_failures: Vec<(ElementId, ModelError)>,
}

/// The model values built from validated [`TopologyParts`].
type ModelParts = (
    Vec<Domain>,
    Vec<Node>,
    Vec<Gpu>,
    Vec<Nic>,
    Vec<Switch>,
    Vec<Link>,
);

impl TopologyParts {
    /// Converts the raw records into model values.
    ///
    /// After a clean [`validate`] every constructor succeeds, because each
    /// one was already tried when its element was added. Should one fail
    /// regardless, it is returned as an issue instead of panicking.
    fn into_model(self) -> Result<ModelParts, Vec<ValidationIssue>> {
        let mut issues = Vec::new();
        let mut keep = |element: ElementId, error: ModelError| {
            issues.push(ValidationIssue::Model { element, error });
        };

        let mut domains = Vec::with_capacity(self.domains.len());
        for (id, part) in (0..).map(DomainId::new).zip(self.domains) {
            match Domain::new(id, part.level, part.parent, part.name, part.labels) {
                Ok(domain) => domains.push(domain),
                Err(error) => keep(ElementId::Domain(id), error),
            }
        }
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for (id, part) in (0..).map(NodeId::new).zip(self.nodes) {
            match Node::new(id, part.domain, part.gpus, part.nics) {
                Ok(node) => nodes.push(node),
                Err(error) => keep(ElementId::Node(id), error),
            }
        }
        let mut nics = Vec::with_capacity(self.nics.len());
        for (id, part) in (0..).map(NicId::new).zip(self.nics) {
            match part.to_model(id) {
                Ok(nic) => nics.push(nic),
                Err(error) => keep(ElementId::Nic(id), error),
            }
        }
        let mut links = Vec::with_capacity(self.links.len());
        for (id, part) in (0..).map(LinkId::new).zip(self.links) {
            match part.to_model(id) {
                Ok(link) => links.push(link),
                Err(error) => keep(ElementId::Link(id), error),
            }
        }

        if issues.is_empty() {
            Ok((domains, nodes, self.gpus, nics, self.switches, links))
        } else {
            Err(issues)
        }
    }
}

impl NicPart {
    fn to_model(self, id: NicId) -> Result<Nic, ModelError> {
        Nic::new(
            id,
            self.node,
            self.rail,
            self.plane,
            self.pcie_switch,
            self.numa_node,
            self.bandwidth_mbps,
        )
    }
}

impl LinkPart {
    fn to_model(self, id: LinkId) -> Result<Link, ModelError> {
        Link::new(
            id,
            self.a,
            self.b,
            self.kind,
            self.bandwidth_mbps,
            self.oversubscription_bp,
        )
    }
}

/// The ID the next element pushed onto an arena of `len` elements gets.
fn next_id(len: usize) -> u32 {
    // An arena of 2^32 elements cannot be allocated in practice.
    u32::try_from(len).expect("topology arenas hold fewer than 2^32 elements")
}

/// Builds a [`Topology`] one element at a time.
///
/// Every `add_*` method returns the new element's ID. IDs are dense and
/// start at zero for each kind, in insertion order. No method checks its
/// arguments: all checking happens in [`build`](Self::build), which reports
/// every problem at once.
///
/// ```
/// use std::collections::BTreeMap;
/// use topsched_model::gpu::{GpuModel, GpuSpec};
/// use topsched_model::ids::{PlaneId, RailId};
/// use topsched_model::topology::{
///     Endpoint, LinkKind, SwitchRole, TopologyLevel, NO_OVERSUBSCRIPTION_BP,
/// };
/// use topsched_topology::TopologyBuilder;
///
/// let mut b = TopologyBuilder::new();
/// let site = b.add_domain(TopologyLevel::Site, None, "site", BTreeMap::new());
/// let leaf = b.add_domain(TopologyLevel::Leaf, Some(site), "leaf-0", BTreeMap::new());
/// let nvl = b.add_domain(TopologyLevel::NvlinkDomain, Some(leaf), "nvl-0", BTreeMap::new());
/// let node_domain = b.add_domain(TopologyLevel::Node, Some(nvl), "node-0", BTreeMap::new());
/// let pcie = b.add_domain(TopologyLevel::PcieSwitch, Some(node_domain), "pcie-0", BTreeMap::new());
///
/// let node = b.add_node(node_domain);
/// let spec = GpuSpec::new(GpuModel::H100Sxm, 81_920, 900_000, true).unwrap();
/// let gpu = b.add_gpu(node, spec, nvl, pcie, 0);
/// let nic = b.add_nic(node, RailId::new(0), PlaneId::new(0), pcie, 0, 400_000);
/// let switch = b.add_switch(SwitchRole::Leaf, Some(PlaneId::new(0)), leaf);
/// b.add_link(
///     Endpoint::Nic(nic),
///     Endpoint::Switch(switch),
///     LinkKind::Infiniband,
///     400_000,
///     NO_OVERSUBSCRIPTION_BP,
/// );
///
/// let topology = b.build().unwrap();
/// assert_eq!(topology.gpus_in(site), [gpu]);
/// assert_eq!(topology.nics_of(gpu), [nic]);
/// ```
#[derive(Clone, Debug, Default)]
pub struct TopologyBuilder {
    parts: TopologyParts,
}

impl TopologyBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a domain at `level` under `parent`.
    ///
    /// Pass `None` as the parent only for the single Site-level root.
    pub fn add_domain(
        &mut self,
        level: TopologyLevel,
        parent: Option<DomainId>,
        name: impl Into<String>,
        labels: BTreeMap<String, String>,
    ) -> DomainId {
        let id = DomainId::new(next_id(self.parts.domains.len()));
        // The constructor's verdict depends only on the ID, level and
        // parent, so try it with an empty name and keep the real one.
        if let Err(error) = Domain::new(id, level, parent, String::new(), BTreeMap::new()) {
            self.fail(ElementId::Domain(id), error);
        }
        self.parts.domains.push(DomainPart {
            level,
            parent,
            name: name.into(),
            labels,
        });
        id
    }

    /// Adds the node that the Node-level `domain` stands for.
    pub fn add_node(&mut self, domain: DomainId) -> NodeId {
        let id = NodeId::new(next_id(self.parts.nodes.len()));
        self.parts.nodes.push(NodePart {
            domain,
            gpus: Vec::new(),
            nics: Vec::new(),
        });
        id
    }

    /// Adds a GPU to `node` and to that node's GPU list.
    ///
    /// `nvlink_domain` is the NvlinkDomain-level domain enclosing the node;
    /// `pcie_switch` is one of the node's PcieSwitch-level children.
    pub fn add_gpu(
        &mut self,
        node: NodeId,
        spec: GpuSpec,
        nvlink_domain: DomainId,
        pcie_switch: DomainId,
        numa_node: u8,
    ) -> GpuId {
        let id = GpuId::new(next_id(self.parts.gpus.len()));
        if let Some(part) = self.parts.nodes.get_mut(node.get() as usize) {
            part.gpus.push(id);
        }
        self.parts.gpus.push(Gpu {
            id,
            node,
            spec,
            nvlink_domain,
            pcie_switch,
            numa_node,
        });
        id
    }

    /// Adds a NIC to `node` and to that node's NIC list.
    ///
    /// `pcie_switch` is one of the node's PcieSwitch-level children.
    pub fn add_nic(
        &mut self,
        node: NodeId,
        rail: RailId,
        plane: PlaneId,
        pcie_switch: DomainId,
        numa_node: u8,
        bandwidth_mbps: u64,
    ) -> NicId {
        let id = NicId::new(next_id(self.parts.nics.len()));
        let part = NicPart {
            node,
            rail,
            plane,
            pcie_switch,
            numa_node,
            bandwidth_mbps,
        };
        if let Err(error) = part.to_model(id) {
            self.fail(ElementId::Nic(id), error);
        }
        if let Some(owner) = self.parts.nodes.get_mut(node.get() as usize) {
            owner.nics.push(id);
        }
        self.parts.nics.push(part);
        id
    }

    /// Adds a fabric switch serving `domain`.
    pub fn add_switch(
        &mut self,
        role: SwitchRole,
        plane: Option<PlaneId>,
        domain: DomainId,
    ) -> SwitchId {
        let id = SwitchId::new(next_id(self.parts.switches.len()));
        self.parts.switches.push(Switch {
            id,
            role,
            plane,
            domain,
        });
        id
    }

    /// Adds a fabric link between `a` and `b`.
    ///
    /// Links describe the network fabric only: NIC to switch and switch to
    /// switch. NVLink and PCIe connectivity follow from domain membership.
    pub fn add_link(
        &mut self,
        a: Endpoint,
        b: Endpoint,
        kind: LinkKind,
        bandwidth_mbps: u64,
        oversubscription_bp: u32,
    ) -> LinkId {
        let id = LinkId::new(next_id(self.parts.links.len()));
        let part = LinkPart {
            a,
            b,
            kind,
            bandwidth_mbps,
            oversubscription_bp,
        };
        if let Err(error) = part.to_model(id) {
            self.fail(ElementId::Link(id), error);
        }
        self.parts.links.push(part);
        id
    }

    /// Everything added so far, for [`validate`].
    #[must_use]
    pub fn parts(&self) -> &TopologyParts {
        &self.parts
    }

    /// Validates the description and builds the topology.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError::Invalid`] carrying every issue [`validate`]
    /// found, if it found any.
    pub fn build(self) -> Result<Topology, TopologyError> {
        let issues = validate(&self.parts);
        if !issues.is_empty() {
            return Err(TopologyError::Invalid(issues));
        }
        let (domains, nodes, gpus, nics, switches, links) =
            self.parts.into_model().map_err(TopologyError::Invalid)?;
        Ok(Topology::from_parts(
            domains, nodes, gpus, nics, switches, links,
        ))
    }

    fn fail(&mut self, element: ElementId, error: ModelError) {
        self.parts.model_failures.push((element, error));
    }
}
