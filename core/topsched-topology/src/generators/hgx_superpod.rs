//! Scalable units of HGX nodes on a rail-optimised fabric.
//!
//! ```text
//! site ──────────────────────── spines_per_rail Spine switches per rail
//! └── su{s}      × num_sus ──── 8 Leaf switches, one per rail
//!     └── nvl{n} × nodes_per_su     one NVLink domain per node
//!         └── node{n}
//!             └── pcie{i} × pcie_switches_per_node ── 8 GPUs spread evenly
//! ```
//!
//! An HGX node has 8 GPUs, and GPU `r` of every node has one NIC on rail
//! `r`. That NIC is cabled to the rail-`r` leaf switch of its scalable
//! unit, and every rail-`r` leaf to every rail-`r` spine. Rails never meet,
//! so each rail is its own plane: a rail-`r` NIC or switch is on plane `r`.
//!
//! GPUs on one node are 0 switches apart. GPUs on different nodes reach
//! each other over the rails of the NICs on their PCIe switches: 1 switch
//! apart in one scalable unit and 3 across units when their PCIe switches
//! have the same index, and not at all over the fabric otherwise.

use serde::{Deserialize, Serialize};
use topsched_model::gpu::GpuSpec;
use topsched_model::ids::{PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, SwitchRole, TopologyLevel};

use super::{
    add_domain, add_root, check_size, default_h100, invalid, nonzero, Count, FabricParams, Hosts,
};
use crate::builder::TopologyBuilder;
use crate::graph::Topology;
use crate::TopologyError;

const NAME: &str = "hgx_superpod";

/// The number of GPUs, and so of rails, in an HGX node.
pub const GPUS_PER_NODE: u32 = 8;

/// Parameters of the HGX SuperPOD generator.
///
/// Defaults: 1 scalable unit of 32 nodes; 8 GPUs per node on 4 PCIe
/// switches; 4 spines per rail; an H100 SXM with 81 920 MiB of memory and
/// 7 200 000 Mbps of NVLink; and the default [`FabricParams`]. That is 256
/// GPUs behind 8 leaf and 32 spine switches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HgxSuperpodParams {
    /// Scalable units. At least 1.
    pub num_sus: u32,
    /// Nodes per scalable unit. At least 1.
    pub nodes_per_su: u32,
    /// GPUs per node. Fixed: must be [`GPUS_PER_NODE`].
    pub gpus_per_node: u32,
    /// PCIe switches per node. Must divide 8: one of 1, 2, 4 or 8.
    pub pcie_switches_per_node: u32,
    /// Spine switches per rail, shared by every scalable unit. At least 1.
    pub spines_per_rail: u32,
    /// The specification of every GPU.
    pub gpu: GpuSpec,
    /// NIC and link settings.
    pub fabric: FabricParams,
}

impl Default for HgxSuperpodParams {
    fn default() -> Self {
        Self {
            num_sus: 1,
            nodes_per_su: 32,
            gpus_per_node: GPUS_PER_NODE,
            pcie_switches_per_node: 4,
            spines_per_rail: 4,
            gpu: default_h100(),
            fabric: FabricParams::default(),
        }
    }
}

impl HgxSuperpodParams {
    fn check(&self) -> Result<(), TopologyError> {
        nonzero(NAME, "num_sus", self.num_sus)?;
        nonzero(NAME, "nodes_per_su", self.nodes_per_su)?;
        if self.gpus_per_node != GPUS_PER_NODE {
            return Err(invalid(
                NAME,
                format!(
                    "gpus_per_node is fixed at {GPUS_PER_NODE} for HGX nodes, got {}",
                    self.gpus_per_node
                ),
            ));
        }
        let pcie = self.pcie_switches_per_node;
        if pcie == 0 || !GPUS_PER_NODE.is_multiple_of(pcie) {
            return Err(invalid(
                NAME,
                format!(
                    "pcie_switches_per_node must divide {GPUS_PER_NODE} (1, 2, 4 or 8), got {pcie}"
                ),
            ));
        }
        nonzero(NAME, "spines_per_rail", self.spines_per_rail)?;
        self.fabric.check(NAME)?;

        let (sus, rails) = (Count::from(self.num_sus), Count::from(GPUS_PER_NODE));
        let nodes = sus * Count::from(self.nodes_per_su);
        let spines = rails * Count::from(self.spines_per_rail);
        check_size(
            NAME,
            &[
                (
                    "domains",
                    Count::from(1) + sus + nodes * (Count::from(2) + Count::from(pcie)),
                ),
                ("NICs", nodes * rails),
                ("switches", sus * rails + spines),
                ("links", nodes * rails + sus * spines),
            ],
        )
    }
}

/// Generates an HGX SuperPOD.
///
/// # Errors
///
/// Returns [`TopologyError::InvalidParams`] if a count is zero, if
/// `gpus_per_node` is not 8, if `pcie_switches_per_node` does not divide
/// 8, if the fabric settings are invalid, or if the cluster would be too
/// large.
pub fn generate(params: &HgxSuperpodParams) -> Result<Topology, TopologyError> {
    builder(params)?.build()
}

/// Fills a [`TopologyBuilder`] with an HGX SuperPOD, without building it.
///
/// # Errors
///
/// As [`generate`].
pub fn builder(params: &HgxSuperpodParams) -> Result<TopologyBuilder, TopologyError> {
    params.check()?;
    let sus = params.num_sus as usize;
    let nodes_per_su = params.nodes_per_su as usize;
    let rails = GPUS_PER_NODE as usize;
    let spines_per_rail = params.spines_per_rail as usize;
    let fabric = &params.fabric;
    let mut b = TopologyBuilder::new();

    // Domains, depth-first.
    let site = add_root(&mut b);
    let mut su_domains = Vec::with_capacity(sus);
    let mut hosts = Hosts::new(params.pcie_switches_per_node);
    for s in 0..sus {
        let su = add_domain(&mut b, TopologyLevel::Leaf, site, format!("su{s}"));
        su_domains.push(su);
        for n in 0..nodes_per_su {
            let nvlink_path = format!("su{s}/nvl{n}");
            let node_path = format!("{nvlink_path}/node{n}");
            let nvlink = add_domain(&mut b, TopologyLevel::NvlinkDomain, su, nvlink_path);
            hosts.add(&mut b, nvlink, node_path);
        }
    }

    // Nodes, GPUs and NICs: one NIC per GPU, on the plane of its rail.
    let nics = hosts.add_devices(
        &mut b,
        GPUS_PER_NODE,
        &params.gpu,
        1,
        |rail, _| rail,
        fabric,
    );

    // Switches: the leaves of every unit, then the spines of every rail.
    let plane = |rail: usize| Some(PlaneId::new(rail as u32));
    let mut leaves: Vec<SwitchId> = Vec::with_capacity(sus * rails);
    for &su in &su_domains {
        for r in 0..rails {
            leaves.push(b.add_switch(SwitchRole::Leaf, plane(r), su));
        }
    }
    let mut spines: Vec<SwitchId> = Vec::with_capacity(rails * spines_per_rail);
    for r in 0..rails {
        for _ in 0..spines_per_rail {
            spines.push(b.add_switch(SwitchRole::Spine, plane(r), site));
        }
    }

    // Links: NIC to leaf, then leaf to spine.
    for (i, &nic) in nics.iter().enumerate() {
        let (node, rail) = (i / rails, i % rails);
        let leaf = leaves[node / nodes_per_su * rails + rail];
        fabric.connect(&mut b, Endpoint::Nic(nic), Endpoint::Switch(leaf));
    }
    for s in 0..sus {
        for r in 0..rails {
            for j in 0..spines_per_rail {
                let (leaf, spine) = (leaves[s * rails + r], spines[r * spines_per_rail + j]);
                fabric.connect(&mut b, Endpoint::Switch(leaf), Endpoint::Switch(spine));
            }
        }
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_model::gpu::GpuModel;

    fn reason(params: HgxSuperpodParams) -> String {
        match generate(&params).unwrap_err() {
            TopologyError::InvalidParams {
                generator: "hgx_superpod",
                reason,
            } => reason,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn documented_defaults() {
        let params = HgxSuperpodParams::default();
        assert_eq!((params.num_sus, params.nodes_per_su), (1, 32));
        assert_eq!(params.gpus_per_node, 8);
        assert_eq!(params.pcie_switches_per_node, 4);
        assert_eq!(params.spines_per_rail, 4);
        assert_eq!(params.gpu.model(), &GpuModel::H100Sxm);
        assert_eq!(params.fabric, FabricParams::default());

        let t = generate(&params).unwrap();
        assert_eq!(
            (t.node_count(), t.gpu_count(), t.switch_count()),
            (32, 256, 40)
        );
    }

    #[test]
    fn rejects_zeros() {
        let ok = HgxSuperpodParams::default;
        assert_eq!(
            reason(HgxSuperpodParams { num_sus: 0, ..ok() }),
            "num_sus must not be zero"
        );
        assert_eq!(
            reason(HgxSuperpodParams {
                nodes_per_su: 0,
                ..ok()
            }),
            "nodes_per_su must not be zero"
        );
        assert_eq!(
            reason(HgxSuperpodParams {
                spines_per_rail: 0,
                ..ok()
            }),
            "spines_per_rail must not be zero"
        );
    }

    #[test]
    fn gpus_per_node_is_fixed_at_eight() {
        for gpus_per_node in [0, 4, 7, 9, 16] {
            let params = HgxSuperpodParams {
                gpus_per_node,
                ..HgxSuperpodParams::default()
            };
            assert_eq!(
                reason(params),
                format!("gpus_per_node is fixed at 8 for HGX nodes, got {gpus_per_node}")
            );
        }
    }

    #[test]
    fn pcie_switches_must_divide_eight() {
        for pcie_switches_per_node in [0, 3, 5, 6, 7, 16] {
            let params = HgxSuperpodParams {
                pcie_switches_per_node,
                ..HgxSuperpodParams::default()
            };
            assert_eq!(
                reason(params),
                format!(
                    "pcie_switches_per_node must divide 8 (1, 2, 4 or 8), got {pcie_switches_per_node}"
                )
            );
        }
        for pcie_switches_per_node in [1, 2, 4, 8] {
            let params = HgxSuperpodParams {
                nodes_per_su: 2,
                pcie_switches_per_node,
                ..HgxSuperpodParams::default()
            };
            let t = generate(&params).unwrap();
            assert_eq!(
                t.domains_at(TopologyLevel::PcieSwitch).len(),
                2 * pcie_switches_per_node as usize
            );
        }
    }

    #[test]
    fn rejects_a_cluster_too_large_for_the_id_space() {
        let huge = HgxSuperpodParams {
            num_sus: u32::MAX,
            nodes_per_su: u32::MAX,
            ..HgxSuperpodParams::default()
        };
        assert!(reason(huge).starts_with("the cluster is too large"));
    }
}
