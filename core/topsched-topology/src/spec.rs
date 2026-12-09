//! The declarative topology format.
//!
//! A [`TopologySpec`] describes a cluster as data, so that it can be kept
//! in a JSON or YAML file and turned into a
//! [`Topology`](crate::graph::Topology) by the [`loader`](crate::loader).
//! It has two forms, told apart by a `kind` field:
//!
//! * `Generated` names a [generator](crate::generators) and its parameters.
//! * `Explicit` lists every domain, node, GPU, NIC, switch and link. Its
//!   entries refer to each other by name rather than by ID.
//!
//! ```yaml
//! kind: Generated
//! generator:
//!   kind: hgx_superpod
//!   num_sus: 2
//! ```
//!
//! ```yaml
//! kind: Explicit
//! domains:
//!   - { name: site, level: site }
//!   - { name: leaf0, level: leaf, parent: site }
//!   - { name: nvl0, level: nvlink-domain, parent: leaf0 }
//!   - { name: node0, level: node, parent: nvl0 }
//!   - { name: node0/pcie0, level: pcie-switch, parent: node0 }
//! nodes:
//!   - { name: node0, domain: node0 }
//! gpus:
//!   - node: node0
//!     spec: { model: h100-sxm, memory_mib: 81920, nvlink_bandwidth_mbps: 7200000, mig_capable: true }
//!     nvlink_domain: nvl0
//!     pcie_switch: node0/pcie0
//! nics:
//!   - { name: nic0, node: node0, rail: 0, plane: 0, pcie_switch: node0/pcie0, bandwidth_mbps: 400000 }
//! switches:
//!   - { name: leaf0-sw, role: leaf, plane: 0, domain: leaf0 }
//! links:
//!   - { a: "nic:nic0", b: "switch:leaf0-sw", kind: infiniband, bandwidth_mbps: 400000 }
//! ```
//!
//! # Names
//!
//! Each kind of entry has its own namespace: a domain and a node may share
//! a name, but two domains may not. Names are free-form strings. Levels,
//! switch roles and link kinds are written in kebab case, as
//! `topsched-model` serializes them.
//!
//! # Order
//!
//! IDs follow the order of the file: the first domain listed is
//! `DomainId` 0, the first GPU `GpuId` 0, and so on. An entry may refer to
//! one listed after it.
//!
//! Unknown fields are rejected everywhere, so a misspelt field is an error
//! rather than a silently ignored setting.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use topsched_model::gpu::GpuSpec;
use topsched_model::topology::{LinkKind, SwitchRole, TopologyLevel, NO_OVERSUBSCRIPTION_BP};

use crate::generators::GeneratorSpec;

/// A declarative description of a cluster. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum TopologySpec {
    /// A cluster produced by a generator.
    #[serde(alias = "generated")]
    Generated {
        /// The generator and its parameters.
        generator: GeneratorSpec,
    },
    /// A cluster listed element by element.
    #[serde(alias = "explicit")]
    Explicit {
        /// The domains. Exactly one, at Site level, has no parent.
        #[serde(default)]
        domains: Vec<DomainSpec>,
        /// The compute nodes.
        #[serde(default)]
        nodes: Vec<NodeSpec>,
        /// The GPUs.
        #[serde(default)]
        gpus: Vec<GpuSpecEntry>,
        /// The NICs.
        #[serde(default)]
        nics: Vec<NicSpec>,
        /// The fabric switches.
        #[serde(default)]
        switches: Vec<SwitchSpec>,
        /// The fabric links.
        #[serde(default)]
        links: Vec<LinkSpec>,
    },
}

/// A domain of an explicit spec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomainSpec {
    /// The domain's name, unique among domains.
    pub name: String,
    /// The domain's level.
    pub level: TopologyLevel,
    /// The name of the enclosing domain. Absent only for the root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// Free-form key/value labels.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub labels: BTreeMap<String, String>,
}

/// A compute node of an explicit spec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeSpec {
    /// The node's name, unique among nodes.
    pub name: String,
    /// The name of the Node-level domain the node stands for.
    pub domain: String,
}

/// A GPU of an explicit spec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuSpecEntry {
    /// The GPU's name, unique among named GPUs. Needed only for a GPU
    /// that a link refers to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The name of the node the GPU is installed in.
    pub node: String,
    /// The GPU's hardware specification.
    pub spec: GpuSpec,
    /// The name of the NvlinkDomain-level domain the GPU belongs to.
    pub nvlink_domain: String,
    /// The name of the PcieSwitch-level domain the GPU hangs off.
    pub pcie_switch: String,
    /// The NUMA node the GPU is attached to. Defaults to 0.
    #[serde(default)]
    pub numa_node: u8,
}

/// A NIC of an explicit spec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NicSpec {
    /// The NIC's name, unique among NICs.
    pub name: String,
    /// The name of the node the NIC is installed in.
    pub node: String,
    /// The rail the NIC is cabled to.
    pub rail: u16,
    /// The fabric plane the NIC is cabled to.
    pub plane: u32,
    /// The name of the PcieSwitch-level domain the NIC hangs off.
    pub pcie_switch: String,
    /// The NUMA node the NIC is attached to. Defaults to 0.
    #[serde(default)]
    pub numa_node: u8,
    /// Line rate, in megabits per second. Must not be zero.
    pub bandwidth_mbps: u64,
}

/// A fabric switch of an explicit spec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchSpec {
    /// The switch's name, unique among switches.
    pub name: String,
    /// What the switch does.
    pub role: SwitchRole,
    /// The fabric plane the switch belongs to, if the fabric has planes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane: Option<u32>,
    /// The name of the domain the switch serves.
    pub domain: String,
}

/// A fabric link of an explicit spec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkSpec {
    /// One end: `nic:NAME`, `switch:NAME` or `gpu:NAME`.
    pub a: String,
    /// The other end, in the same form.
    pub b: String,
    /// The link technology.
    pub kind: LinkKind,
    /// Line rate, in megabits per second. Must not be zero.
    pub bandwidth_mbps: u64,
    /// Oversubscription in basis points. Defaults to 10 000, which means
    /// 1:1.
    #[serde(default = "no_oversubscription")]
    pub oversubscription_bp: u32,
}

fn no_oversubscription() -> u32 {
    NO_OVERSUBSCRIPTION_BP
}
