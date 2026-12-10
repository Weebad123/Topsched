//! Fixtures shared by the integration tests.

#![allow(dead_code)]

use std::collections::BTreeMap;

use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::ids::{DomainId, GpuId, PlaneId, RailId};
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim};
use topsched_model::topology::{Endpoint, LinkKind, SwitchRole, TopologyLevel};
use topsched_topology::{Topology, TopologyBuilder};

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// A small three-tier cluster with uneven hardware, built by hand so that
/// every path class and bottleneck rule shows up.
///
/// ```text
/// site ─────────────── core C0
/// ├── pod0 ─────────── spine S0          L0–S0 15 000 bp   S0–C0 20 000 bp
/// │   ├── rg0 ──────── leaf L0           L1–S0 10 000 bp
/// │   │   ├── node0: GPU 0, 1   NVLink 7 200 000
/// │   │   └── node1: GPU 2, 3   NVLink 3 600 000
/// │   └── rg1 ──────── leaf L1
/// │       └── node2: GPU 4, 5   NVLink 7 200 000
/// └── pod1 ─────────── spine S1          L2–S1 10 000 bp   S1–C0 10 000 bp
///     └── rg2 ──────── leaf L2 (plane 0), leaf L3 (plane 1, isolated)
///         ├── node3: GPU 6, 7   NVLink 7 200 000; GPU 7's NIC is 200 000
///         └── node4: GPU 8, 9   NICs on plane 1 only
/// ```
///
/// Every node is its own NVLink domain and has two PCIe switches, each
/// with one GPU and one NIC. NICs are 400 000 Mbps unless noted; all are
/// on plane 0 and cabled to their leaf, except node 4's, which are on
/// plane 1 and cabled to L3.
///
/// Leaf distances: L0–L1 is 2 (hops 3, Spine); L0–L2 and L1–L2 are 4
/// (hops 5, Core).
///
/// Oversubscription per leaf: Spine figure L0 15 000, L1 10 000, L2 10 000;
/// Core figure L0 20 000, L1 20 000 (both reach S0, whose uplink is
/// 20 000), L2 10 000.
pub fn mini() -> Topology {
    let mut b = TopologyBuilder::new();
    let dom = |b: &mut TopologyBuilder, level, parent: Option<DomainId>, name: &str| {
        b.add_domain(level, parent, name, BTreeMap::new())
    };
    let site = dom(&mut b, TopologyLevel::Site, None, "site");
    let pod0 = dom(&mut b, TopologyLevel::SpineGroup, Some(site), "pod0");
    let pod1 = dom(&mut b, TopologyLevel::SpineGroup, Some(site), "pod1");
    let rg0 = dom(&mut b, TopologyLevel::Leaf, Some(pod0), "rg0");
    let rg1 = dom(&mut b, TopologyLevel::Leaf, Some(pod0), "rg1");
    let rg2 = dom(&mut b, TopologyLevel::Leaf, Some(pod1), "rg2");

    let l0 = b.add_switch(SwitchRole::Leaf, Some(PlaneId::new(0)), rg0);
    let l1 = b.add_switch(SwitchRole::Leaf, Some(PlaneId::new(0)), rg1);
    let l2 = b.add_switch(SwitchRole::Leaf, Some(PlaneId::new(0)), rg2);
    let l3 = b.add_switch(SwitchRole::Leaf, Some(PlaneId::new(1)), rg2);
    let s0 = b.add_switch(SwitchRole::Spine, Some(PlaneId::new(0)), pod0);
    let s1 = b.add_switch(SwitchRole::Spine, Some(PlaneId::new(0)), pod1);
    let c0 = b.add_switch(SwitchRole::Core, Some(PlaneId::new(0)), site);

    // (leaf domain, leaf switch, plane, NVLink Mbps, NIC Mbps per GPU)
    let nodes = [
        (rg0, l0, 0, 7_200_000, [400_000, 400_000]),
        (rg0, l0, 0, 3_600_000, [400_000, 400_000]),
        (rg1, l1, 0, 7_200_000, [400_000, 400_000]),
        (rg2, l2, 0, 7_200_000, [400_000, 200_000]),
        (rg2, l3, 1, 7_200_000, [400_000, 400_000]),
    ];
    for (n, (rg, leaf, plane, nvlink_mbps, nic_mbps)) in nodes.into_iter().enumerate() {
        let nvl = dom(
            &mut b,
            TopologyLevel::NvlinkDomain,
            Some(rg),
            &format!("nvl{n}"),
        );
        let node_domain = dom(&mut b, TopologyLevel::Node, Some(nvl), &format!("node{n}"));
        let node = b.add_node(node_domain);
        let spec = GpuSpec::new(GpuModel::H100Sxm, 81_920, nvlink_mbps, true).unwrap();
        for (g, mbps) in nic_mbps.into_iter().enumerate() {
            let pcie = dom(
                &mut b,
                TopologyLevel::PcieSwitch,
                Some(node_domain),
                &format!("node{n}/pcie{g}"),
            );
            b.add_gpu(node, spec.clone(), nvl, pcie, 0);
            let nic = b.add_nic(
                node,
                RailId::new(g as u16),
                PlaneId::new(plane),
                pcie,
                0,
                mbps,
            );
            b.add_link(
                Endpoint::Nic(nic),
                Endpoint::Switch(leaf),
                LinkKind::Infiniband,
                mbps,
                10_000,
            );
        }
    }

    let fabric = |b: &mut TopologyBuilder, x, y, bp| {
        b.add_link(
            Endpoint::Switch(x),
            Endpoint::Switch(y),
            LinkKind::Infiniband,
            400_000,
            bp,
        );
    };
    fabric(&mut b, l0, s0, 15_000);
    fabric(&mut b, l1, s0, 10_000);
    fabric(&mut b, l2, s1, 10_000);
    fabric(&mut b, s0, c0, 20_000);
    fabric(&mut b, s1, c0, 10_000);
    b.build().expect("the mini topology is valid")
}

pub fn gpus(ids: &[u32]) -> Vec<GpuId> {
    ids.iter().copied().map(GpuId::new).collect()
}

pub fn profile(entries: &[(ParallelDim, Collective, u64)]) -> CommProfile {
    CommProfile::new(
        entries
            .iter()
            .map(|&(dim, collective, bytes_per_step)| {
                (
                    dim,
                    CommEntry {
                        collective,
                        bytes_per_step,
                    },
                )
            })
            .collect(),
    )
}
