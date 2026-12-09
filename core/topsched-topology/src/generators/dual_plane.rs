//! Segments of nodes on two independent fabric planes.
//!
//! ```text
//! site ─────────────────────────── per plane: aggs_per_plane Spine switches
//! └── seg{s}     × segments ────── per plane and rail: one Leaf switch
//!     └── nvl{n} × nodes_per_segment   one NVLink domain per node
//!         └── node{n}
//!             └── pcie{0..3} ───── gpus_per_node GPUs, a quarter on each
//! ```
//!
//! GPU `g` of every node has two NICs on rail `g`, both on the GPU's PCIe
//! switch: one on plane 0 and one on plane 1. Each NIC is cabled to its
//! segment's leaf switch for its plane and rail, and every leaf to every
//! aggregation switch of its plane. The planes share no switch, so the
//! cluster survives the loss of either.
//!
//! GPUs on one node are 0 switches apart. On different nodes they are 1
//! apart when they are in one segment and their PCIe switches have the
//! same index, so that they share a rail's leaf, and 3 otherwise.

use serde::{Deserialize, Serialize};
use topsched_model::gpu::GpuSpec;
use topsched_model::ids::{PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, SwitchRole, TopologyLevel};

use super::{
    add_domain, add_root, check_gpus_per_node, check_size, default_h100, nonzero, Count,
    FabricParams, Hosts,
};
use crate::builder::TopologyBuilder;
use crate::graph::Topology;
use crate::TopologyError;

const NAME: &str = "dual_plane";

/// The number of fabric planes.
pub const PLANES: u32 = 2;

/// The number of PCIe switch domains in a node.
pub const PCIE_SWITCHES_PER_NODE: u32 = 4;

/// Parameters of the dual-plane generator.
///
/// Defaults: 2 segments of 16 nodes; 8 GPUs per node; 2 aggregation
/// switches per plane; an H100 SXM with 81 920 MiB of memory and 7 200 000
/// Mbps of NVLink; and the default [`FabricParams`]. That is 256 GPUs and
/// 512 NICs behind 32 leaf and 4 aggregation switches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DualPlaneParams {
    /// Segments. At least 1.
    pub segments: u32,
    /// Nodes per segment. At least 1.
    pub nodes_per_segment: u32,
    /// GPUs per node, a quarter on each of the node's four PCIe switches.
    /// Must be a multiple of 4. Also the number of rails.
    pub gpus_per_node: u32,
    /// Aggregation switches per plane, shared by every segment. At least 1.
    pub aggs_per_plane: u32,
    /// The specification of every GPU.
    pub gpu: GpuSpec,
    /// NIC and link settings.
    pub fabric: FabricParams,
}

impl Default for DualPlaneParams {
    fn default() -> Self {
        Self {
            segments: 2,
            nodes_per_segment: 16,
            gpus_per_node: 8,
            aggs_per_plane: 2,
            gpu: default_h100(),
            fabric: FabricParams::default(),
        }
    }
}

impl DualPlaneParams {
    fn check(&self) -> Result<(), TopologyError> {
        nonzero(NAME, "segments", self.segments)?;
        nonzero(NAME, "nodes_per_segment", self.nodes_per_segment)?;
        check_gpus_per_node(
            NAME,
            "gpus_per_node",
            self.gpus_per_node,
            PCIE_SWITCHES_PER_NODE,
        )?;
        nonzero(NAME, "aggs_per_plane", self.aggs_per_plane)?;
        self.fabric.check(NAME)?;

        let (segments, planes) = (Count::from(self.segments), Count::from(PLANES));
        let nodes = segments * Count::from(self.nodes_per_segment);
        let nics = nodes * Count::from(self.gpus_per_node) * planes;
        let leaves = segments * planes * Count::from(self.gpus_per_node);
        let aggs = Count::from(self.aggs_per_plane);
        check_size(
            NAME,
            &[
                (
                    "domains",
                    Count::from(1) + segments + nodes * Count::from(2 + PCIE_SWITCHES_PER_NODE),
                ),
                ("NICs", nics),
                ("switches", leaves + planes * aggs),
                ("links", nics + leaves * aggs),
            ],
        )
    }
}

/// Generates a dual-plane cluster.
///
/// # Errors
///
/// Returns [`TopologyError::InvalidParams`] if a count is zero, if
/// `gpus_per_node` is not a multiple of 4, if the fabric settings are
/// invalid, or if the cluster would be too large.
pub fn generate(params: &DualPlaneParams) -> Result<Topology, TopologyError> {
    builder(params)?.build()
}

/// Fills a [`TopologyBuilder`] with a dual-plane cluster, without building
/// it.
///
/// # Errors
///
/// As [`generate`].
pub fn builder(params: &DualPlaneParams) -> Result<TopologyBuilder, TopologyError> {
    params.check()?;
    let segments = params.segments as usize;
    let nodes_per_segment = params.nodes_per_segment as usize;
    let rails = params.gpus_per_node as usize;
    let planes = PLANES as usize;
    let aggs_per_plane = params.aggs_per_plane as usize;
    let fabric = &params.fabric;
    let mut b = TopologyBuilder::new();

    // Domains, depth-first.
    let site = add_root(&mut b);
    let mut segment_domains = Vec::with_capacity(segments);
    let mut hosts = Hosts::new(PCIE_SWITCHES_PER_NODE);
    for s in 0..segments {
        let segment = add_domain(&mut b, TopologyLevel::Leaf, site, format!("seg{s}"));
        segment_domains.push(segment);
        for n in 0..nodes_per_segment {
            let nvlink_path = format!("seg{s}/nvl{n}");
            let node_path = format!("{nvlink_path}/node{n}");
            let nvlink = add_domain(&mut b, TopologyLevel::NvlinkDomain, segment, nvlink_path);
            hosts.add(&mut b, nvlink, node_path);
        }
    }

    // Nodes, GPUs and NICs: two NICs per GPU, one per plane.
    let nics = hosts.add_devices(
        &mut b,
        params.gpus_per_node,
        &params.gpu,
        PLANES,
        |_, plane| plane,
        fabric,
    );

    // Switches: every leaf, then every aggregation switch.
    let plane = |p: usize| Some(PlaneId::new(p as u32));
    let mut leaves: Vec<SwitchId> = Vec::with_capacity(segments * planes * rails);
    for &segment in &segment_domains {
        for p in 0..planes {
            for _ in 0..rails {
                leaves.push(b.add_switch(SwitchRole::Leaf, plane(p), segment));
            }
        }
    }
    let mut aggs: Vec<SwitchId> = Vec::with_capacity(planes * aggs_per_plane);
    for p in 0..planes {
        for _ in 0..aggs_per_plane {
            aggs.push(b.add_switch(SwitchRole::Spine, plane(p), site));
        }
    }

    // Links: NIC to leaf, then leaf to aggregation.
    for (i, &nic) in nics.iter().enumerate() {
        let (gpu, p) = (i / planes, i % planes);
        let (node, rail) = (gpu / rails, gpu % rails);
        let leaf = leaves[(node / nodes_per_segment * planes + p) * rails + rail];
        fabric.connect(&mut b, Endpoint::Nic(nic), Endpoint::Switch(leaf));
    }
    for s in 0..segments {
        for p in 0..planes {
            for r in 0..rails {
                for a in 0..aggs_per_plane {
                    let leaf = leaves[(s * planes + p) * rails + r];
                    let agg = aggs[p * aggs_per_plane + a];
                    fabric.connect(&mut b, Endpoint::Switch(leaf), Endpoint::Switch(agg));
                }
            }
        }
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_model::gpu::GpuModel;

    fn reason(params: DualPlaneParams) -> String {
        match generate(&params).unwrap_err() {
            TopologyError::InvalidParams {
                generator: "dual_plane",
                reason,
            } => reason,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn documented_defaults() {
        let params = DualPlaneParams::default();
        assert_eq!((params.segments, params.nodes_per_segment), (2, 16));
        assert_eq!((params.gpus_per_node, params.aggs_per_plane), (8, 2));
        assert_eq!(params.gpu.model(), &GpuModel::H100Sxm);
        assert_eq!(params.fabric, FabricParams::default());

        let t = generate(&params).unwrap();
        assert_eq!(
            (t.gpu_count(), t.nic_count(), t.switch_count()),
            (256, 512, 36)
        );
    }

    #[test]
    fn rejects_zeros() {
        let ok = DualPlaneParams::default;
        let cases = [
            (
                DualPlaneParams {
                    segments: 0,
                    ..ok()
                },
                "segments",
            ),
            (
                DualPlaneParams {
                    nodes_per_segment: 0,
                    ..ok()
                },
                "nodes_per_segment",
            ),
            (
                DualPlaneParams {
                    gpus_per_node: 0,
                    ..ok()
                },
                "gpus_per_node",
            ),
            (
                DualPlaneParams {
                    aggs_per_plane: 0,
                    ..ok()
                },
                "aggs_per_plane",
            ),
        ];
        for (params, field) in cases {
            assert_eq!(reason(params), format!("{field} must not be zero"));
        }
    }

    #[test]
    fn gpus_per_node_must_be_a_multiple_of_four() {
        for gpus_per_node in [1, 2, 3, 6, 10] {
            let params = DualPlaneParams {
                gpus_per_node,
                ..DualPlaneParams::default()
            };
            assert!(reason(params).starts_with("gpus_per_node must be a multiple of 4"));
        }
    }

    #[test]
    fn rejects_a_cluster_too_large_for_the_id_space() {
        let huge = DualPlaneParams {
            segments: u32::MAX,
            nodes_per_segment: u32::MAX,
            ..DualPlaneParams::default()
        };
        assert!(reason(huge).starts_with("the cluster is too large"));
    }
}
