//! A k-ary fat tree.
//!
//! ```text
//! site ─────────────────────── (k/2)² core switches
//! └── pod{p}        × k ────── k/2 aggregation switches (Spine)
//!     └── edge{e}   × k/2 ──── one edge switch (Leaf)
//!         └── nvl{h} × k/2     one NVLink domain per host
//!             └── node{h}
//!                 └── pcie0 ── gpus_per_node GPUs and their NICs
//! ```
//!
//! Every NIC is cabled to its edge switch, every edge switch to every
//! aggregation switch of its pod, and aggregation switch `j` of every pod
//! to core switches `j·k/2` through `j·k/2 + k/2 − 1`. The whole fabric is
//! plane 0.
//!
//! Two GPUs are 0 switches apart on one node, 1 under one edge switch, 3
//! in one pod and 5 otherwise.

use serde::{Deserialize, Serialize};
use topsched_model::gpu::GpuSpec;
use topsched_model::ids::{PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, SwitchRole, TopologyLevel};

use super::{
    add_domain, add_root, check_gpus_per_node, check_size, default_h100, invalid, Count,
    FabricParams, Hosts,
};
use crate::builder::TopologyBuilder;
use crate::graph::Topology;
use crate::TopologyError;

const NAME: &str = "fat_tree";

/// Parameters of the fat tree generator.
///
/// Defaults: `k` = 4, one GPU per node, an H100 SXM with 81 920 MiB of
/// memory and 7 200 000 Mbps of NVLink, and the default [`FabricParams`].
/// That is 16 nodes and 16 GPUs behind 20 switches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FatTreeParams {
    /// The arity: the number of pods and of ports per switch. Must be even
    /// and at least 2. The tree has k³/4 nodes.
    pub k: u32,
    /// GPUs per node, all on the node's one PCIe switch. At least 1.
    pub gpus_per_node: u32,
    /// The specification of every GPU.
    pub gpu: GpuSpec,
    /// NIC and link settings.
    pub fabric: FabricParams,
}

impl Default for FatTreeParams {
    fn default() -> Self {
        Self {
            k: 4,
            gpus_per_node: 1,
            gpu: default_h100(),
            fabric: FabricParams::default(),
        }
    }
}

impl FatTreeParams {
    fn check(&self) -> Result<(), TopologyError> {
        if self.k < 2 || !self.k.is_multiple_of(2) {
            return Err(invalid(
                NAME,
                format!("k must be even and at least 2, got {}", self.k),
            ));
        }
        check_gpus_per_node(NAME, "gpus_per_node", self.gpus_per_node, 1)?;
        self.fabric.check(NAME)?;

        let (k, half) = (Count::from(self.k), Count::from(self.k / 2));
        let hosts = k * half * half;
        let nics = hosts * Count::from(self.gpus_per_node);
        check_size(
            NAME,
            &[
                (
                    "domains",
                    Count::from(1) + k + k * half + hosts * Count::from(3),
                ),
                ("NICs", nics),
                ("switches", k * half + k * half + half * half),
                ("links", nics + k * half * half + k * half * half),
            ],
        )
    }
}

/// Generates a fat tree.
///
/// # Errors
///
/// Returns [`TopologyError::InvalidParams`] if `k` is odd or below 2, if
/// `gpus_per_node` is zero, if the fabric settings are invalid, or if the
/// tree would be too large.
pub fn generate(params: &FatTreeParams) -> Result<Topology, TopologyError> {
    builder(params)?.build()
}

/// Fills a [`TopologyBuilder`] with a fat tree, without building it.
///
/// # Errors
///
/// As [`generate`].
pub fn builder(params: &FatTreeParams) -> Result<TopologyBuilder, TopologyError> {
    params.check()?;
    let pods = params.k as usize;
    let half = pods / 2;
    let fabric = &params.fabric;
    let mut b = TopologyBuilder::new();

    // Domains, depth-first.
    let site = add_root(&mut b);
    let mut pod_domains = Vec::with_capacity(pods);
    let mut edge_domains = Vec::with_capacity(pods * half);
    let mut hosts = Hosts::new(1);
    for p in 0..pods {
        let pod = add_domain(&mut b, TopologyLevel::SpineGroup, site, format!("pod{p}"));
        pod_domains.push(pod);
        for e in 0..half {
            let edge_path = format!("pod{p}/edge{e}");
            let edge = add_domain(&mut b, TopologyLevel::Leaf, pod, edge_path.clone());
            edge_domains.push(edge);
            for h in 0..half {
                let nvlink_path = format!("{edge_path}/nvl{h}");
                let node_path = format!("{nvlink_path}/node{h}");
                let nvlink = add_domain(&mut b, TopologyLevel::NvlinkDomain, edge, nvlink_path);
                hosts.add(&mut b, nvlink, node_path);
            }
        }
    }

    // Nodes, GPUs and NICs.
    let nics = hosts.add_devices(
        &mut b,
        params.gpus_per_node,
        &params.gpu,
        1,
        |_, _| 0,
        fabric,
    );

    // Switches: edge, then aggregation, then core.
    let plane = Some(PlaneId::new(0));
    let edges: Vec<SwitchId> = edge_domains
        .iter()
        .map(|&domain| b.add_switch(SwitchRole::Leaf, plane, domain))
        .collect();
    let mut aggregations = Vec::with_capacity(pods * half);
    for &pod in &pod_domains {
        for _ in 0..half {
            aggregations.push(b.add_switch(SwitchRole::Spine, plane, pod));
        }
    }
    let cores: Vec<SwitchId> = (0..half * half)
        .map(|_| b.add_switch(SwitchRole::Core, plane, site))
        .collect();

    // Links: NIC to edge, edge to aggregation, aggregation to core.
    let nics_per_edge = half * params.gpus_per_node as usize;
    for (i, &nic) in nics.iter().enumerate() {
        let edge = edges[i / nics_per_edge];
        fabric.connect(&mut b, Endpoint::Nic(nic), Endpoint::Switch(edge));
    }
    for p in 0..pods {
        for e in 0..half {
            for j in 0..half {
                let (edge, aggregation) = (edges[p * half + e], aggregations[p * half + j]);
                fabric.connect(
                    &mut b,
                    Endpoint::Switch(edge),
                    Endpoint::Switch(aggregation),
                );
            }
        }
    }
    for p in 0..pods {
        for j in 0..half {
            for c in 0..half {
                let (aggregation, core) = (aggregations[p * half + j], cores[j * half + c]);
                fabric.connect(
                    &mut b,
                    Endpoint::Switch(aggregation),
                    Endpoint::Switch(core),
                );
            }
        }
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_model::gpu::GpuModel;

    fn reason(params: FatTreeParams) -> String {
        match generate(&params).unwrap_err() {
            TopologyError::InvalidParams {
                generator: "fat_tree",
                reason,
            } => reason,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn documented_defaults() {
        let params = FatTreeParams::default();
        assert_eq!((params.k, params.gpus_per_node), (4, 1));
        assert_eq!(params.gpu.model(), &GpuModel::H100Sxm);
        assert_eq!(params.gpu.memory_mib(), 81_920);
        assert_eq!(params.gpu.nvlink_bandwidth_mbps(), 7_200_000);
        assert_eq!(params.fabric, FabricParams::default());

        let t = generate(&params).unwrap();
        assert_eq!(
            (t.node_count(), t.gpu_count(), t.switch_count()),
            (16, 16, 20)
        );
    }

    #[test]
    fn rejects_bad_k() {
        for k in [0, 1, 3, 5, 7] {
            let params = FatTreeParams {
                k,
                ..FatTreeParams::default()
            };
            assert_eq!(
                reason(params),
                format!("k must be even and at least 2, got {k}")
            );
        }
    }

    #[test]
    fn rejects_zero_gpus_and_bad_fabric() {
        let ok = FatTreeParams::default();
        assert_eq!(
            reason(FatTreeParams {
                gpus_per_node: 0,
                ..ok.clone()
            }),
            "gpus_per_node must not be zero"
        );
        let mut slow = ok;
        slow.fabric.link_bandwidth_mbps = 0;
        assert_eq!(reason(slow), "fabric.link_bandwidth_mbps must not be zero");
    }

    #[test]
    fn rejects_a_tree_too_large_for_the_id_space() {
        let huge = FatTreeParams {
            k: 4_000,
            ..FatTreeParams::default()
        };
        assert!(reason(huge).starts_with("the cluster is too large"));
    }

    #[test]
    fn smallest_tree() {
        let params = FatTreeParams {
            k: 2,
            ..FatTreeParams::default()
        };
        let t = generate(&params).unwrap();
        // Two pods of one edge, one aggregation and one host; one core.
        assert_eq!(
            (t.node_count(), t.switch_count(), t.link_count()),
            (2, 5, 6)
        );
    }
}
