//! Storage, indices and accessors of a built `Topology`.

mod common;

use std::collections::BTreeMap;

use common::{domain, host, link, nic, sw, Cluster, LEAF_SPINE_GROUP, NODE_LEAF, PLANES};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, SwitchId};
use topsched_model::topology::{Endpoint, SwitchRole, TopologyLevel as L};
use topsched_topology::{Topology, TopologyBuilder};

#[test]
fn counts_match_what_was_added() {
    let (t, _) = Cluster::new().build();
    // 1 site + 2 spine groups + 3 leaves + 4 × (nvlink + node + 2 pcie).
    assert_eq!(t.domain_count(), 22);
    assert_eq!(t.node_count(), 4);
    assert_eq!(t.gpu_count(), 16);
    assert_eq!(t.nic_count(), 16);
    // 2 core + 4 spine + 6 leaf.
    assert_eq!(t.switch_count(), 12);
    // 4 spine uplinks + 6 leaf uplinks + 16 NIC links.
    assert_eq!(t.link_count(), 26);
}

#[test]
fn elements_are_stored_at_their_id() {
    let (t, _) = Cluster::new().build();
    for (i, d) in t.domains().enumerate() {
        assert_eq!(d.id().get() as usize, i);
        assert_eq!(t.domain(d.id()), Some(d));
    }
    for (i, n) in t.nodes().enumerate() {
        assert_eq!(n.id().get() as usize, i);
        assert_eq!(t.node(n.id()), Some(n));
    }
    for (i, g) in t.gpus().enumerate() {
        assert_eq!(g.id.get() as usize, i);
        assert_eq!(t.gpu(g.id), Some(g));
    }
    for (i, n) in t.nics().enumerate() {
        assert_eq!(n.id().get() as usize, i);
        assert_eq!(t.nic(n.id()), Some(n));
    }
    for (i, s) in t.switches().enumerate() {
        assert_eq!(s.id.get() as usize, i);
        assert_eq!(t.switch(s.id), Some(s));
    }
    for (i, l) in t.links().enumerate() {
        assert_eq!(l.id().get() as usize, i);
        assert_eq!(t.link(l.id()), Some(l));
    }
    assert_eq!(t.domains().len(), t.domain_count());
    assert_eq!(t.nodes().len(), t.node_count());
    assert_eq!(t.gpus().len(), t.gpu_count());
    assert_eq!(t.nics().len(), t.nic_count());
    assert_eq!(t.switches().len(), t.switch_count());
    assert_eq!(t.links().len(), t.link_count());
}

#[test]
fn lookups_return_none_for_unknown_ids() {
    let (t, _) = Cluster::new().build();
    assert!(t.domain(DomainId::new(22)).is_none());
    assert!(t.node(NodeId::new(4)).is_none());
    assert!(t.gpu(GpuId::new(16)).is_none());
    assert!(t.nic(NicId::new(16)).is_none());
    assert!(t.switch(SwitchId::new(12)).is_none());
    assert!(t.link(LinkId::new(26)).is_none());
    assert!(t.gpu(GpuId::new(u32::MAX)).is_none());
}

#[test]
fn elements_keep_what_the_builder_was_given() {
    let mut c = Cluster::new();
    let labels = BTreeMap::from([("zone".to_owned(), "a".to_owned())]);
    let labelled =
        c.b.add_domain(L::Leaf, Some(c.site), "labelled", labels.clone());
    let (t, ids) = c.build();

    let d = t.domain(labelled).unwrap();
    assert_eq!(
        (d.level(), d.parent(), d.name()),
        (L::Leaf, Some(ids.site), "labelled")
    );
    assert_eq!(d.labels(), &labels);
    assert_eq!(t.domain(ids.site).unwrap().parent(), None);
    assert_eq!(t.domain(ids.pcie[2][1]).unwrap().name(), "node-2-pcie-1");

    let g = t.gpu(ids.gpus[3][2]).unwrap();
    assert_eq!(g.node, ids.nodes[3]);
    assert_eq!(g.nvlink_domain, ids.nvlink[3]);
    assert_eq!(g.pcie_switch, ids.pcie[3][1]);
    assert_eq!(g.numa_node, 1);
    assert_eq!(g.spec, common::spec());

    let n = t.nic(ids.nics[1][3]).unwrap();
    assert_eq!(n.node(), ids.nodes[1]);
    assert_eq!(n.plane(), PLANES[1]);
    assert_eq!(n.pcie_switch(), ids.pcie[1][1]);
    assert_eq!(n.rail().get(), 1);
    assert_eq!(n.bandwidth_mbps(), common::NIC_MBPS);

    let s = t.switch(ids.leaf_switches[2][1]).unwrap();
    assert_eq!(
        (s.role, s.plane, s.domain),
        (SwitchRole::Leaf, Some(PLANES[1]), ids.leaves[2])
    );

    let l = t.link(ids.nic_links[0][0]).unwrap();
    assert_eq!(l.a(), nic(ids.nics[0][0]));
    assert_eq!(l.b(), sw(ids.leaf_switches[0][0]));
}

#[test]
fn builder_fills_each_nodes_device_lists() {
    let (t, ids) = Cluster::new().build();
    for n in 0..4 {
        let node = t.node(ids.nodes[n]).unwrap();
        assert_eq!(node.domain(), ids.node_domains[n]);
        assert_eq!(node.gpus(), ids.gpus[n]);
        let mut nics = ids.nics[n];
        nics.sort();
        assert_eq!(node.nics(), nics);
        for gpu in node.gpus() {
            assert_eq!(t.gpu(*gpu).unwrap().node, node.id());
        }
        for card in node.nics() {
            assert_eq!(t.nic(*card).unwrap().node(), node.id());
        }
    }
}

#[test]
fn root_and_children() {
    let (t, ids) = Cluster::new().build();
    assert_eq!(t.root(), ids.site);
    assert_eq!(t.children(ids.site), ids.spine_groups);
    assert_eq!(
        t.children(ids.spine_groups[0]),
        [ids.leaves[0], ids.leaves[1]]
    );
    assert_eq!(t.children(ids.spine_groups[1]), [ids.leaves[2]]);
    assert_eq!(t.children(ids.leaves[0]), [ids.nvlink[0], ids.nvlink[1]]);
    assert_eq!(t.children(ids.nvlink[2]), [ids.node_domains[2]]);
    assert_eq!(t.children(ids.node_domains[2]), ids.pcie[2]);
    assert_eq!(t.children(ids.pcie[2][0]), []);
}

#[test]
fn children_agree_with_parents() {
    let (t, _) = Cluster::new().build();
    let mut seen = 0;
    for d in t.domains() {
        let children = t.children(d.id());
        assert!(children.is_sorted(), "children of {}", d.id());
        for child in children {
            assert_eq!(t.domain(*child).unwrap().parent(), Some(d.id()));
        }
        seen += children.len();
    }
    // Every domain but the root is somebody's child, exactly once.
    assert_eq!(seen, t.domain_count() - 1);
}

#[test]
fn subtree_gpus_and_nodes() {
    let (t, ids) = Cluster::new().build();
    let all_gpus: Vec<GpuId> = t.gpus().map(|g| g.id).collect();
    let all_nodes: Vec<NodeId> = t.nodes().map(|n| n.id()).collect();
    assert_eq!(t.gpus_in(ids.site), all_gpus);
    assert_eq!(t.nodes_in(ids.site), all_nodes);

    let gpus_of =
        |nodes: &[usize]| -> Vec<GpuId> { nodes.iter().flat_map(|&n| ids.gpus[n]).collect() };
    assert_eq!(t.gpus_in(ids.spine_groups[0]), gpus_of(&[0, 1, 2]));
    assert_eq!(t.gpus_in(ids.spine_groups[1]), gpus_of(&[3]));
    assert_eq!(t.gpus_in(ids.leaves[0]), gpus_of(&[0, 1]));
    assert_eq!(t.gpus_in(ids.leaves[1]), gpus_of(&[2]));
    assert_eq!(t.gpus_in(ids.nvlink[1]), gpus_of(&[1]));
    assert_eq!(t.gpus_in(ids.node_domains[1]), gpus_of(&[1]));
    assert_eq!(t.gpus_in(ids.pcie[1][0]), &ids.gpus[1][..2]);
    assert_eq!(t.gpus_in(ids.pcie[1][1]), &ids.gpus[1][2..]);

    assert_eq!(t.nodes_in(ids.spine_groups[0]), &ids.nodes[..3]);
    assert_eq!(t.nodes_in(ids.leaves[0]), &ids.nodes[..2]);
    assert_eq!(t.nodes_in(ids.nvlink[3]), [ids.nodes[3]]);
    assert_eq!(t.nodes_in(ids.node_domains[3]), [ids.nodes[3]]);
    // A node sits at its Node domain, not below it.
    assert_eq!(t.nodes_in(ids.pcie[3][0]), []);
}

#[test]
fn subtree_lists_are_the_union_of_the_children() {
    let (t, _) = Cluster::new().build();
    for d in t.domains() {
        let gpus = t.gpus_in(d.id());
        assert!(gpus.is_sorted());
        if d.level() != L::PcieSwitch {
            let mut from_children: Vec<GpuId> = t
                .children(d.id())
                .iter()
                .flat_map(|c| t.gpus_in(*c).iter().copied())
                .collect();
            from_children.sort();
            assert_eq!(gpus, from_children, "domain {}", d.id());
        }
    }
}

#[test]
fn domains_grouped_by_level() {
    let (t, ids) = Cluster::new().build();
    assert_eq!(t.domains_at(L::Site), [ids.site]);
    assert_eq!(t.domains_at(L::Plane), []);
    assert_eq!(t.domains_at(L::SpineGroup), ids.spine_groups);
    assert_eq!(t.domains_at(L::Leaf), ids.leaves);
    assert_eq!(t.domains_at(L::NvlinkDomain), ids.nvlink);
    assert_eq!(t.domains_at(L::Node), ids.node_domains);
    assert_eq!(t.domains_at(L::PcieSwitch), ids.pcie.concat());
    assert_eq!(t.domains_at(L::Gpu), []);
    let total: usize = L::ALL.iter().map(|l| t.domains_at(*l).len()).sum();
    assert_eq!(total, t.domain_count());
    for level in L::ALL {
        for d in t.domains_at(level) {
            assert_eq!(t.domain(*d).unwrap().level(), level);
        }
    }
}

#[test]
fn links_per_endpoint() {
    let (t, ids) = Cluster::new().build();
    for n in 0..4 {
        for i in 0..4 {
            assert_eq!(t.links_of(nic(ids.nics[n][i])), [ids.nic_links[n][i]]);
        }
    }
    for p in 0..2 {
        // Core: one link per spine group.
        assert_eq!(
            t.links_of(sw(ids.core_switches[p])),
            [ids.spine_uplinks[0][p], ids.spine_uplinks[1][p]]
        );
        // Spine 0: its uplink and leaves 0 and 1.
        assert_eq!(
            t.links_of(sw(ids.spine_switches[0][p])),
            [
                ids.spine_uplinks[0][p],
                ids.leaf_uplinks[0][p],
                ids.leaf_uplinks[1][p]
            ]
        );
        // Leaf 0: its uplink and the plane-p NICs of nodes 0 and 1.
        let mut expected = vec![ids.leaf_uplinks[0][p]];
        for n in [0, 1] {
            for s in 0..2 {
                expected.push(ids.nic_links[n][2 * s + p]);
            }
        }
        expected.sort();
        assert_eq!(t.links_of(sw(ids.leaf_switches[0][p])), expected);
    }
    // GPUs have no fabric links.
    assert_eq!(t.links_of(Endpoint::Gpu(ids.gpus[0][0])), []);
}

#[test]
fn links_of_lists_exactly_the_links_touching_an_endpoint() {
    let (t, _) = Cluster::new().build();
    let endpoints = (t.nics().map(|n| nic(n.id())))
        .chain(t.switches().map(|s| sw(s.id)))
        .chain(t.gpus().map(|g| Endpoint::Gpu(g.id)));
    let mut total = 0;
    for endpoint in endpoints {
        let expected: Vec<LinkId> = t
            .links()
            .filter(|l| l.touches(endpoint))
            .map(|l| l.id())
            .collect();
        assert_eq!(t.links_of(endpoint), expected, "{endpoint:?}");
        total += expected.len();
    }
    assert_eq!(total, 2 * t.link_count());
}

#[test]
fn nics_of_a_gpu_are_those_on_its_pcie_switch_by_plane_then_id() {
    let (t, ids) = Cluster::new().build();
    for n in 0..4 {
        for g in 0..4 {
            let s = g / 2;
            let expected = [ids.nics[n][2 * s], ids.nics[n][2 * s + 1]];
            assert_eq!(t.nics_of(ids.gpus[n][g]), expected);
            // The fixture adds the plane-1 NIC first, so plane order and ID
            // order disagree and the sort is by plane.
            assert!(expected[0] > expected[1]);
            let planes: Vec<_> = expected
                .iter()
                .map(|id| t.nic(*id).unwrap().plane())
                .collect();
            assert_eq!(planes, PLANES);
        }
    }
}

#[test]
fn nics_of_breaks_plane_ties_by_id() {
    let mut c = Cluster::new();
    let extra = c.b.add_nic(
        c.nodes[0],
        topsched_model::ids::RailId::new(7),
        PLANES[0],
        c.pcie[0][0],
        0,
        common::NIC_MBPS,
    );
    link(&mut c.b, nic(extra), sw(c.leaf_switches[0][0]));
    let (t, ids) = c.build();
    assert_eq!(
        t.nics_of(ids.gpus[0][0]),
        [ids.nics[0][0], extra, ids.nics[0][1]]
    );
    // The other PCIe switch is untouched.
    assert_eq!(t.nics_of(ids.gpus[0][2]), [ids.nics[0][2], ids.nics[0][3]]);
}

#[test]
fn nvl72_style_rack_shares_one_nvlink_domain() {
    let mut b = TopologyBuilder::new();
    let site = b.add_domain(L::Site, None, "site", BTreeMap::new());
    let leaf = domain(&mut b, L::Leaf, site, "leaf");
    let rack = domain(&mut b, L::NvlinkDomain, leaf, "rack");
    let switch = b.add_switch(SwitchRole::Leaf, Some(PLANES[0]), leaf);
    let hosts: Vec<_> = (0..3)
        .map(|_| {
            let added = host(&mut b, leaf, Some(rack), &[0]);
            link(&mut b, nic(added.nics[0]), sw(switch));
            added
        })
        .collect();
    let t = b.build().unwrap();

    let gpus: Vec<GpuId> = hosts.iter().map(|h| h.gpu).collect();
    let nodes: Vec<NodeId> = hosts.iter().map(|h| h.node).collect();
    assert_eq!(t.gpus_in(rack), gpus);
    assert_eq!(t.nodes_in(rack), nodes);
    assert_eq!(t.children(rack).len(), 3);
    assert_eq!(t.domains_at(L::NvlinkDomain), [rack]);
    assert_eq!(t.gpus_in(hosts[1].node_domain), [hosts[1].gpu]);
}

#[test]
fn fixture_layout_constants_match_the_built_tree() {
    let (t, ids) = Cluster::new().build();
    for n in 0..4 {
        let leaf = ids.leaves[NODE_LEAF[n]];
        assert_eq!(t.domain(ids.nvlink[n]).unwrap().parent(), Some(leaf));
        let spine_group = ids.spine_groups[LEAF_SPINE_GROUP[NODE_LEAF[n]]];
        assert_eq!(t.domain(leaf).unwrap().parent(), Some(spine_group));
    }
}

#[test]
fn topology_is_shareable_and_cloneable() {
    fn check<T: Send + Sync + Clone + std::fmt::Debug + 'static>() {}
    check::<Topology>();
    let (t, ids) = Cluster::new().build();
    let copy = t.clone();
    assert_eq!(copy.gpus_in(ids.site), t.gpus_in(ids.site));
    assert_eq!(copy.link_count(), t.link_count());
}

#[test]
fn building_twice_gives_the_same_topology() {
    let (a, _) = Cluster::new().build();
    let (b, _) = Cluster::new().build();
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
}

// ---------------------------------------------------------------------------
// IDs from another topology
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "ID 22 does not belong to this topology")]
fn children_panics_on_a_foreign_domain() {
    let (t, _) = Cluster::new().build();
    let _ = t.children(DomainId::new(22));
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn gpus_in_panics_on_a_foreign_domain() {
    let (t, _) = Cluster::new().build();
    let _ = t.gpus_in(DomainId::new(1_000));
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn nodes_in_panics_on_a_foreign_domain() {
    let (t, _) = Cluster::new().build();
    let _ = t.nodes_in(DomainId::new(1_000));
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn links_of_panics_on_a_foreign_endpoint() {
    let (t, _) = Cluster::new().build();
    let _ = t.links_of(Endpoint::Switch(SwitchId::new(12)));
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn nics_of_panics_on_a_foreign_gpu() {
    let (t, _) = Cluster::new().build();
    let _ = t.nics_of(GpuId::new(16));
}
