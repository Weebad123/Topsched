//! Parameterised generators for common cluster shapes.
//!
//! | Module | Shape |
//! | --- | --- |
//! | [`fat_tree`] | A k-ary fat tree of single-node NVLink domains. |
//! | [`hgx_superpod`] | Scalable units of 8-GPU HGX nodes on a rail-optimised fabric. |
//! | [`nvl72_su`] | Scalable units of NVL72 racks, each rack one NVLink domain. |
//! | [`dual_plane`] | Segments of nodes on two independent fabric planes. |
//!
//! Each module has a params struct whose [`Default`] is documented on the
//! struct, a `generate` function that returns the built [`Topology`], and
//! a `builder` function that returns the unbuilt [`TopologyBuilder`] for
//! callers that want to add to a generated cluster or validate it
//! themselves. [`GeneratorSpec`] names a generator and its params in one
//! serializable value.
//!
//! # Rules every generator follows
//!
//! * **Parameters are checked first.** A zero count or an impossible
//!   combination is refused with [`TopologyError::InvalidParams`] before
//!   anything is built.
//! * **Insertion order is deterministic**, so equal params give equal IDs.
//!   Domains come first, walking the tree depth-first in index order; then
//!   nodes, GPUs, NICs, switches and links, each in nested-loop order.
//! * **Domain names are paths** relative to the root, which is named
//!   `site`: for example `su0`, `su0/rack3`, `su0/rack3/node12` and
//!   `su0/rack3/node12/pcie1`.
//! * **A NIC's rail is its GPU's local index on the node.** Every GPU gets
//!   exactly one NIC per plane it is cabled to, on its own PCIe switch.
//! * **A NIC and the leaf switch it is cabled to are on the same plane.**
//!   Where rails are separate fabrics that never meet (`hgx_superpod` and
//!   `nvl72_su`), each rail is its own plane, numbered like the rail.
//!   `fat_tree` has the single plane 0 and `dual_plane` has planes 0 and 1.
//! * **GPUs are spread evenly** over a node's PCIe switches in index order,
//!   and the PCIe switches evenly over two NUMA nodes.
//! * NIC and link speeds come from [`FabricParams`].

use std::ops::{Add, Mul};

use serde::{Deserialize, Serialize};
use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::ids::{DomainId, NicId, NodeId, PlaneId, RailId};
use topsched_model::topology::{Endpoint, LinkKind, TopologyLevel, NO_OVERSUBSCRIPTION_BP};

use crate::builder::TopologyBuilder;
use crate::graph::Topology;
use crate::TopologyError;

pub mod dual_plane;
pub mod fat_tree;
pub mod hgx_superpod;
pub mod nvl72_su;

pub use self::dual_plane::DualPlaneParams;
pub use self::fat_tree::FatTreeParams;
pub use self::hgx_superpod::HgxSuperpodParams;
pub use self::nvl72_su::Nvl72SuParams;

/// The default NIC line rate, in megabits per second.
pub const DEFAULT_NIC_BANDWIDTH_MBPS: u64 = 400_000;

/// The default fabric link line rate, in megabits per second.
pub const DEFAULT_LINK_BANDWIDTH_MBPS: u64 = 400_000;

/// The name of every generated root domain.
pub const ROOT_NAME: &str = "site";

/// The most GPUs a generated node can have: one rail per GPU, and rails
/// are numbered with a `u16`.
pub const MAX_GPUS_PER_NODE: u32 = 1 << 16;

/// NIC and link settings shared by every generator.
///
/// Defaults: 400 000 Mbps NICs; 400 000 Mbps InfiniBand links with no
/// oversubscription (10 000 basis points).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FabricParams {
    /// Line rate of every NIC, in megabits per second. Must not be zero.
    pub nic_bandwidth_mbps: u64,
    /// Line rate of every fabric link, NIC-to-switch and switch-to-switch
    /// alike, in megabits per second. Must not be zero.
    pub link_bandwidth_mbps: u64,
    /// Oversubscription of every fabric link, in basis points. Must be at
    /// least 10 000, which means 1:1.
    pub oversubscription_bp: u32,
    /// The technology of every fabric link.
    pub link_kind: LinkKind,
}

impl Default for FabricParams {
    fn default() -> Self {
        Self {
            nic_bandwidth_mbps: DEFAULT_NIC_BANDWIDTH_MBPS,
            link_bandwidth_mbps: DEFAULT_LINK_BANDWIDTH_MBPS,
            oversubscription_bp: NO_OVERSUBSCRIPTION_BP,
            link_kind: LinkKind::Infiniband,
        }
    }
}

impl FabricParams {
    /// Checks the settings on behalf of `generator`.
    pub(crate) fn check(&self, generator: &'static str) -> Result<(), TopologyError> {
        if self.nic_bandwidth_mbps == 0 {
            return Err(invalid(
                generator,
                "fabric.nic_bandwidth_mbps must not be zero",
            ));
        }
        if self.link_bandwidth_mbps == 0 {
            return Err(invalid(
                generator,
                "fabric.link_bandwidth_mbps must not be zero",
            ));
        }
        if self.oversubscription_bp < NO_OVERSUBSCRIPTION_BP {
            return Err(invalid(
                generator,
                format!(
                    "fabric.oversubscription_bp must be at least {NO_OVERSUBSCRIPTION_BP} (1:1), got {}",
                    self.oversubscription_bp
                ),
            ));
        }
        if matches!(self.link_kind, LinkKind::Nvlink | LinkKind::Pcie) {
            return Err(invalid(
                generator,
                "fabric.link_kind must be a network technology: infiniband or ethernet",
            ));
        }
        Ok(())
    }

    /// Adds one fabric link from `a` up to `b`.
    pub(crate) fn connect(&self, b: &mut TopologyBuilder, a: Endpoint, z: Endpoint) {
        b.add_link(
            a,
            z,
            self.link_kind,
            self.link_bandwidth_mbps,
            self.oversubscription_bp,
        );
    }
}

/// A generator and its parameters.
///
/// Serialized with a `kind` tag in snake case, next to the generator's own
/// fields. Fields left out take their defaults:
///
/// ```
/// use topsched_topology::generators::{self, GeneratorSpec};
///
/// let spec: GeneratorSpec = serde_json::from_str(r#"{ "kind": "fat_tree", "k": 6 }"#).unwrap();
/// let topology = generators::generate(&spec).unwrap();
/// assert_eq!(topology.node_count(), 54); // k³ / 4
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GeneratorSpec {
    /// A k-ary fat tree; see [`fat_tree`].
    FatTree(FatTreeParams),
    /// HGX scalable units; see [`hgx_superpod`].
    HgxSuperpod(HgxSuperpodParams),
    /// NVL72 scalable units; see [`nvl72_su`].
    Nvl72Su(Nvl72SuParams),
    /// A dual-plane fabric; see [`dual_plane`].
    DualPlane(DualPlaneParams),
}

/// Generates the topology `spec` describes.
///
/// # Errors
///
/// Returns [`TopologyError::InvalidParams`] if the parameters are refused.
pub fn generate(spec: &GeneratorSpec) -> Result<Topology, TopologyError> {
    builder(spec)?.build()
}

/// Fills a [`TopologyBuilder`] with the cluster `spec` describes, without
/// building it.
///
/// # Errors
///
/// Returns [`TopologyError::InvalidParams`] if the parameters are refused.
pub fn builder(spec: &GeneratorSpec) -> Result<TopologyBuilder, TopologyError> {
    match spec {
        GeneratorSpec::FatTree(params) => fat_tree::builder(params),
        GeneratorSpec::HgxSuperpod(params) => hgx_superpod::builder(params),
        GeneratorSpec::Nvl72Su(params) => nvl72_su::builder(params),
        GeneratorSpec::DualPlane(params) => dual_plane::builder(params),
    }
}

/// The default GPU of the HGX-style generators: an H100 SXM with 81 920 MiB
/// of memory and 7 200 000 Mbps of NVLink, MIG capable.
pub(crate) fn default_h100() -> GpuSpec {
    GpuSpec::new(GpuModel::H100Sxm, 81_920, 7_200_000, true)
        .expect("the default H100 specification is valid")
}

/// An [`TopologyError::InvalidParams`] for `generator`.
pub(crate) fn invalid(generator: &'static str, reason: impl Into<String>) -> TopologyError {
    TopologyError::InvalidParams {
        generator,
        reason: reason.into(),
    }
}

/// Fails if `value` is zero.
pub(crate) fn nonzero(
    generator: &'static str,
    field: &'static str,
    value: u32,
) -> Result<(), TopologyError> {
    if value == 0 {
        return Err(invalid(generator, format!("{field} must not be zero")));
    }
    Ok(())
}

/// Fails unless `1 <= value <= MAX_GPUS_PER_NODE` and `value` is a
/// multiple of `pcie_switches`, the node's number of PCIe switches.
pub(crate) fn check_gpus_per_node(
    generator: &'static str,
    field: &'static str,
    value: u32,
    pcie_switches: u32,
) -> Result<(), TopologyError> {
    nonzero(generator, field, value)?;
    if value > MAX_GPUS_PER_NODE {
        return Err(invalid(
            generator,
            format!("{field} must be at most {MAX_GPUS_PER_NODE}, got {value}"),
        ));
    }
    if !value.is_multiple_of(pcie_switches) {
        return Err(invalid(
            generator,
            format!(
                "{field} must be a multiple of {pcie_switches}, the number of PCIe switches per node, got {value}"
            ),
        ));
    }
    Ok(())
}

/// An element count that remembers whether computing it overflowed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Count(Option<u64>);

impl From<u32> for Count {
    fn from(value: u32) -> Self {
        Self(Some(u64::from(value)))
    }
}

impl Add for Count {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(self.0.zip(other.0).and_then(|(a, b)| a.checked_add(b)))
    }
}

impl Mul for Count {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self(self.0.zip(other.0).and_then(|(a, b)| a.checked_mul(b)))
    }
}

/// Fails if any of the named element counts does not fit a `u32` ID.
pub(crate) fn check_size(
    generator: &'static str,
    counts: &[(&'static str, Count)],
) -> Result<(), TopologyError> {
    for (what, count) in counts {
        if !count.0.is_some_and(|n| n <= u64::from(u32::MAX)) {
            return Err(invalid(
                generator,
                format!(
                    "the cluster is too large: it would have more than {} {what}",
                    u32::MAX
                ),
            ));
        }
    }
    Ok(())
}

/// Adds the root domain.
pub(crate) fn add_root(b: &mut TopologyBuilder) -> DomainId {
    b.add_domain(TopologyLevel::Site, None, ROOT_NAME, Default::default())
}

/// Adds a domain named `path` under `parent`.
pub(crate) fn add_domain(
    b: &mut TopologyBuilder,
    level: TopologyLevel,
    parent: DomainId,
    path: String,
) -> DomainId {
    b.add_domain(level, Some(parent), path, Default::default())
}

/// The domains of every generated node, in node order.
#[derive(Debug)]
pub(crate) struct Hosts {
    pcie_per_node: usize,
    nvlink: Vec<DomainId>,
    domain: Vec<DomainId>,
    /// `pcie_per_node` entries per node.
    pcie: Vec<DomainId>,
}

impl Hosts {
    /// An empty list of nodes that will have `pcie_per_node` PCIe switches
    /// each.
    pub(crate) fn new(pcie_per_node: u32) -> Self {
        Self {
            pcie_per_node: pcie_per_node as usize,
            nvlink: Vec::new(),
            domain: Vec::new(),
            pcie: Vec::new(),
        }
    }

    /// Adds the Node-level domain `path` under the NVLink domain `nvlink`,
    /// then its PCIe switch domains `path/pcie0`, `path/pcie1` and so on.
    pub(crate) fn add(&mut self, b: &mut TopologyBuilder, nvlink: DomainId, path: String) {
        let pcie_paths: Vec<String> = (0..self.pcie_per_node)
            .map(|i| format!("{path}/pcie{i}"))
            .collect();
        let domain = add_domain(b, TopologyLevel::Node, nvlink, path);
        self.nvlink.push(nvlink);
        self.domain.push(domain);
        for pcie_path in pcie_paths {
            let pcie = add_domain(b, TopologyLevel::PcieSwitch, domain, pcie_path);
            self.pcie.push(pcie);
        }
    }

    /// Adds every node, then every GPU, then every NIC, and returns the
    /// NICs in the order added: by node, then GPU, then `0..nics_per_gpu`.
    ///
    /// GPU `g` of a node is on rail `g`. Its `p`-th NIC is on plane
    /// `plane_of(g, p)`.
    pub(crate) fn add_devices(
        &self,
        b: &mut TopologyBuilder,
        gpus_per_node: u32,
        gpu: &GpuSpec,
        nics_per_gpu: u32,
        plane_of: impl Fn(u32, u32) -> u32,
        fabric: &FabricParams,
    ) -> Vec<NicId> {
        let nodes: Vec<NodeId> = self.domain.iter().map(|&d| b.add_node(d)).collect();

        // Both values were checked: `gpus_per_node` is a non-zero multiple
        // of `pcie_per_node`.
        let gpus_per_pcie = gpus_per_node as usize / self.pcie_per_node;
        let place = |node: usize, gpu_index: u32| {
            let pcie_index = gpu_index as usize / gpus_per_pcie;
            let numa_node = (pcie_index * 2 / self.pcie_per_node) as u8;
            (self.pcie[node * self.pcie_per_node + pcie_index], numa_node)
        };

        for (n, &node) in nodes.iter().enumerate() {
            for g in 0..gpus_per_node {
                let (pcie, numa_node) = place(n, g);
                b.add_gpu(node, gpu.clone(), self.nvlink[n], pcie, numa_node);
            }
        }

        let mut nics = Vec::with_capacity(nodes.len() * (gpus_per_node * nics_per_gpu) as usize);
        for (n, &node) in nodes.iter().enumerate() {
            for g in 0..gpus_per_node {
                let (pcie, numa_node) = place(n, g);
                // `g` is below `MAX_GPUS_PER_NODE`, so it fits a rail.
                let rail = RailId::new(g as u16);
                for p in 0..nics_per_gpu {
                    let plane = PlaneId::new(plane_of(g, p));
                    nics.push(b.add_nic(
                        node,
                        rail,
                        plane,
                        pcie,
                        numa_node,
                        fabric.nic_bandwidth_mbps,
                    ));
                }
            }
        }
        nics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fabric_defaults() {
        let fabric = FabricParams::default();
        assert_eq!(fabric.nic_bandwidth_mbps, 400_000);
        assert_eq!(fabric.link_bandwidth_mbps, 400_000);
        assert_eq!(fabric.oversubscription_bp, 10_000);
        assert_eq!(fabric.link_kind, LinkKind::Infiniband);
        assert!(fabric.check("g").is_ok());
    }

    #[test]
    fn fabric_check_names_the_field() {
        let reason = |fabric: FabricParams| match fabric.check("g").unwrap_err() {
            TopologyError::InvalidParams {
                generator: "g",
                reason,
            } => reason,
            other => panic!("unexpected {other:?}"),
        };
        let ok = FabricParams::default();
        assert_eq!(
            reason(FabricParams {
                nic_bandwidth_mbps: 0,
                ..ok
            }),
            "fabric.nic_bandwidth_mbps must not be zero"
        );
        assert_eq!(
            reason(FabricParams {
                link_bandwidth_mbps: 0,
                ..ok
            }),
            "fabric.link_bandwidth_mbps must not be zero"
        );
        assert_eq!(
            reason(FabricParams {
                oversubscription_bp: 9_999,
                ..ok
            }),
            "fabric.oversubscription_bp must be at least 10000 (1:1), got 9999"
        );
        for link_kind in [LinkKind::Nvlink, LinkKind::Pcie] {
            assert!(reason(FabricParams { link_kind, ..ok }).starts_with("fabric.link_kind"));
        }
        let ethernet = FabricParams {
            link_kind: LinkKind::Ethernet,
            oversubscription_bp: 10_000,
            ..ok
        };
        assert!(ethernet.check("g").is_ok());
    }

    #[test]
    fn counts_detect_overflow() {
        let big = Count::from(u32::MAX);
        assert!(check_size("g", &[("things", big)]).is_ok());
        assert!(check_size("g", &[("things", big + Count::from(1))]).is_err());
        assert!(check_size("g", &[("things", big * big * big)]).is_err());
        let err = check_size(
            "g",
            &[("nodes", Count::from(4)), ("links", big * Count::from(2))],
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid g parameters: the cluster is too large: it would have more than 4294967295 links"
        );
    }

    #[test]
    fn gpus_per_node_bounds() {
        let check = |value, pcie| check_gpus_per_node("g", "gpus_per_node", value, pcie);
        assert!(check(1, 1).is_ok());
        assert!(check(MAX_GPUS_PER_NODE, 4).is_ok());
        assert!(check(0, 1).is_err());
        assert!(check(MAX_GPUS_PER_NODE + 1, 1).is_err());
        assert!(check(6, 4).is_err());
        assert!(check(8, 4).is_ok());
    }

    #[test]
    fn default_gpu_is_the_documented_h100() {
        let gpu = default_h100();
        assert_eq!(gpu.model(), &GpuModel::H100Sxm);
        assert_eq!(gpu.memory_mib(), 81_920);
        assert_eq!(gpu.nvlink_bandwidth_mbps(), 7_200_000);
    }
}
