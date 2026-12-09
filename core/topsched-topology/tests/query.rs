//! Ancestor, LCA, fabric-distance and uplink queries.
//!
//! The table-driven queries are checked twice: against hand-written
//! expectations for the fixture, and against slow reference
//! implementations that walk parents or search the link graph directly.

mod common;

use std::collections::{BTreeMap, VecDeque};

use common::{domain, host, link, nic, sw, Cluster, Ids, NODE_LEAF, PLANES};
use topsched_model::ids::{DomainId, GpuId, LinkId, SwitchId};
use topsched_model::topology::{Endpoint, SwitchRole, TopologyLevel as L};
use topsched_topology::{Topology, TopologyBuilder};

// ---------------------------------------------------------------------------
// Reference implementations
// ---------------------------------------------------------------------------

/// `domain` and its ancestors, narrowest first, by walking parents.
fn chain(t: &Topology, domain: DomainId) -> Vec<DomainId> {
    let mut path = vec![domain];
    while let Some(parent) = t.domain(*path.last().unwrap()).unwrap().parent() {
        path.push(parent);
    }
    path
}

fn slow_ancestor(t: &Topology, domain: DomainId, level: L) -> Option<DomainId> {
    chain(t, domain)
        .into_iter()
        .find(|d| t.domain(*d).unwrap().level() == level)
}

fn slow_lca(t: &Topology, a: DomainId, b: DomainId) -> DomainId {
    let above_b = chain(t, b);
    chain(t, a)
        .into_iter()
        .find(|d| above_b.contains(d))
        .expect("the root is common to all")
}

/// Switch-to-switch distance by breadth-first search over the links.
fn slow_switch_distance(t: &Topology, from: SwitchId, to: SwitchId) -> Option<u32> {
    let mut depth: BTreeMap<SwitchId, u32> = BTreeMap::from([(from, 0)]);
    let mut queue = VecDeque::from([from]);
    while let Some(at) = queue.pop_front() {
        if at == to {
            return Some(depth[&at]);
        }
        for id in t.links_of(sw(at)) {
            let l = t.link(*id).unwrap();
            if let (Endpoint::Switch(x), Endpoint::Switch(y)) = (l.a(), l.b()) {
                let next = if x == at { y } else { x };
                if !depth.contains_key(&next) {
                    depth.insert(next, depth[&at] + 1);
                    queue.push_back(next);
                }
            }
        }
    }
    None
}

/// The leaf switch a NIC is cabled to.
fn leaf_switch_of(t: &Topology, card: topsched_model::ids::NicId) -> Option<SwitchId> {
    t.links_of(nic(card)).iter().find_map(|id| {
        let l = t.link(*id).unwrap();
        [l.a(), l.b()].into_iter().find_map(|e| match e {
            Endpoint::Switch(s) if t.switch(s).unwrap().role == SwitchRole::Leaf => Some(s),
            _ => None,
        })
    })
}

fn slow_network_hops(t: &Topology, a: GpuId, b: GpuId) -> Option<u32> {
    if t.gpu(a).unwrap().nvlink_domain == t.gpu(b).unwrap().nvlink_domain {
        return Some(0);
    }
    let mut best = None;
    for x in t.nics_of(a) {
        for y in t.nics_of(b) {
            if t.nic(*x).unwrap().plane() != t.nic(*y).unwrap().plane() {
                continue;
            }
            let (Some(from), Some(to)) = (leaf_switch_of(t, *x), leaf_switch_of(t, *y)) else {
                continue;
            };
            if let Some(d) = slow_switch_distance(t, from, to) {
                best = Some(best.map_or(d + 1, |b: u32| b.min(d + 1)));
            }
        }
    }
    best
}

fn slow_uplinks(t: &Topology, domain: DomainId) -> Vec<LinkId> {
    let inside = |e: Endpoint| {
        let home = match e {
            Endpoint::Gpu(g) => t.node(t.gpu(g).unwrap().node).unwrap().domain(),
            Endpoint::Nic(n) => t.node(t.nic(n).unwrap().node()).unwrap().domain(),
            Endpoint::Switch(s) => t.switch(s).unwrap().domain,
        };
        chain(t, home).contains(&domain)
    };
    t.links()
        .filter(|l| inside(l.a()) != inside(l.b()))
        .map(|l| l.id())
        .collect()
}

// ---------------------------------------------------------------------------
// ancestor / gpu_ancestor
// ---------------------------------------------------------------------------

#[test]
fn ancestor_of_a_pcie_switch_at_every_level() {
    let (t, ids) = Cluster::new().build();
    let p = ids.pcie[2][1];
    assert_eq!(t.ancestor(p, L::Site), Some(ids.site));
    assert_eq!(t.ancestor(p, L::Plane), None); // level skipped
    assert_eq!(t.ancestor(p, L::SpineGroup), Some(ids.spine_groups[0]));
    assert_eq!(t.ancestor(p, L::Leaf), Some(ids.leaves[1]));
    assert_eq!(t.ancestor(p, L::NvlinkDomain), Some(ids.nvlink[2]));
    assert_eq!(t.ancestor(p, L::Node), Some(ids.node_domains[2]));
    assert_eq!(t.ancestor(p, L::PcieSwitch), Some(p)); // itself
    assert_eq!(t.ancestor(p, L::Gpu), None);
}

#[test]
fn ancestor_is_none_below_the_domain() {
    let (t, ids) = Cluster::new().build();
    assert_eq!(t.ancestor(ids.site, L::Site), Some(ids.site));
    for level in &L::ALL[1..] {
        assert_eq!(t.ancestor(ids.site, *level), None, "{level:?}");
    }
    assert_eq!(t.ancestor(ids.leaves[2], L::NvlinkDomain), None);
    assert_eq!(
        t.ancestor(ids.leaves[2], L::SpineGroup),
        Some(ids.spine_groups[1])
    );
}

#[test]
fn ancestor_matches_a_parent_walk_everywhere() {
    let (t, _) = Cluster::new().build();
    for d in t.domains() {
        for level in L::ALL {
            assert_eq!(
                t.ancestor(d.id(), level),
                slow_ancestor(&t, d.id(), level),
                "domain {} at {level:?}",
                d.id()
            );
        }
    }
}

#[test]
fn gpu_ancestor_at_every_level() {
    let (t, ids) = Cluster::new().build();
    for n in 0..4 {
        for g in 0..4 {
            let gpu = ids.gpus[n][g];
            let leaf = NODE_LEAF[n];
            assert_eq!(t.gpu_ancestor(gpu, L::Site), Some(ids.site));
            assert_eq!(t.gpu_ancestor(gpu, L::Plane), None);
            assert_eq!(
                t.gpu_ancestor(gpu, L::SpineGroup),
                Some(ids.spine_groups[common::LEAF_SPINE_GROUP[leaf]])
            );
            assert_eq!(t.gpu_ancestor(gpu, L::Leaf), Some(ids.leaves[leaf]));
            assert_eq!(t.gpu_ancestor(gpu, L::NvlinkDomain), Some(ids.nvlink[n]));
            assert_eq!(t.gpu_ancestor(gpu, L::Node), Some(ids.node_domains[n]));
            assert_eq!(t.gpu_ancestor(gpu, L::PcieSwitch), Some(ids.pcie[n][g / 2]));
            assert_eq!(t.gpu_ancestor(gpu, L::Gpu), None);
        }
    }
}

#[test]
fn gpu_ancestor_agrees_with_the_gpu_record_and_the_subtree_index() {
    let (t, _) = Cluster::new().build();
    for g in t.gpus() {
        assert_eq!(t.gpu_ancestor(g.id, L::NvlinkDomain), Some(g.nvlink_domain));
        assert_eq!(t.gpu_ancestor(g.id, L::PcieSwitch), Some(g.pcie_switch));
        assert_eq!(
            t.gpu_ancestor(g.id, L::Node),
            Some(t.node(g.node).unwrap().domain())
        );
        // A GPU is in `gpus_in(d)` exactly for the domains above it.
        for d in t.domains() {
            let above = t.gpu_ancestor(g.id, d.level()) == Some(d.id());
            assert_eq!(t.gpus_in(d.id()).contains(&g.id), above);
        }
    }
}

// ---------------------------------------------------------------------------
// lca / lca_level
// ---------------------------------------------------------------------------

#[test]
fn lca_of_selected_pairs() {
    let (t, ids) = Cluster::new().build();
    let cases = [
        // Same domain.
        (
            ids.pcie[0][0],
            ids.pcie[0][0],
            ids.pcie[0][0],
            L::PcieSwitch,
        ),
        (ids.site, ids.site, ids.site, L::Site),
        // Same node.
        (ids.pcie[0][0], ids.pcie[0][1], ids.node_domains[0], L::Node),
        // Same leaf, different nodes.
        (ids.pcie[0][0], ids.pcie[1][1], ids.leaves[0], L::Leaf),
        (ids.nvlink[0], ids.nvlink[1], ids.leaves[0], L::Leaf),
        // Same spine group, different leaves.
        (
            ids.pcie[0][0],
            ids.pcie[2][0],
            ids.spine_groups[0],
            L::SpineGroup,
        ),
        (
            ids.leaves[0],
            ids.leaves[1],
            ids.spine_groups[0],
            L::SpineGroup,
        ),
        // Different spine groups.
        (ids.pcie[0][0], ids.pcie[3][0], ids.site, L::Site),
        (ids.spine_groups[0], ids.spine_groups[1], ids.site, L::Site),
        // One contains the other.
        (ids.leaves[0], ids.pcie[1][0], ids.leaves[0], L::Leaf),
        (ids.pcie[1][0], ids.leaves[0], ids.leaves[0], L::Leaf),
        (ids.node_domains[3], ids.site, ids.site, L::Site),
        // Different depths, different branches.
        (
            ids.node_domains[2],
            ids.leaves[0],
            ids.spine_groups[0],
            L::SpineGroup,
        ),
    ];
    for (a, b, expected, level) in cases {
        assert_eq!(t.lca(a, b), expected, "lca({a}, {b})");
        assert_eq!(t.lca_level(a, b), level, "lca_level({a}, {b})");
    }
}

#[test]
fn lca_matches_a_parent_walk_for_every_pair() {
    let (t, _) = Cluster::new().build();
    for a in t.domains() {
        for b in t.domains() {
            let expected = slow_lca(&t, a.id(), b.id());
            assert_eq!(
                t.lca(a.id(), b.id()),
                expected,
                "lca({}, {})",
                a.id(),
                b.id()
            );
            assert_eq!(t.lca(b.id(), a.id()), expected);
            assert_eq!(
                t.lca_level(a.id(), b.id()),
                t.domain(expected).unwrap().level()
            );
        }
    }
}

#[test]
fn lca_with_skipped_levels_on_one_side_only() {
    // One branch has a Plane level, the other goes Site -> Leaf directly.
    let mut b = TopologyBuilder::new();
    let site = b.add_domain(L::Site, None, "site", BTreeMap::new());
    let plane = domain(&mut b, L::Plane, site, "plane");
    let deep_leaf = domain(&mut b, L::Leaf, plane, "deep-leaf");
    let flat_leaf = domain(&mut b, L::Leaf, site, "flat-leaf");
    let other_deep_leaf = domain(&mut b, L::Leaf, plane, "deep-leaf-2");
    let t = b.build().unwrap();

    assert_eq!(t.lca(deep_leaf, flat_leaf), site);
    assert_eq!(t.lca_level(deep_leaf, flat_leaf), L::Site);
    assert_eq!(t.lca(deep_leaf, other_deep_leaf), plane);
    assert_eq!(t.lca_level(deep_leaf, other_deep_leaf), L::Plane);
    assert_eq!(t.lca(plane, flat_leaf), site);
    assert_eq!(t.ancestor(flat_leaf, L::Plane), None);
    assert_eq!(t.ancestor(deep_leaf, L::Plane), Some(plane));
}

// ---------------------------------------------------------------------------
// same_nvlink_domain / network_hops
// ---------------------------------------------------------------------------

#[test]
fn same_nvlink_domain_is_per_node_on_hgx() {
    let (t, ids) = Cluster::new().build();
    for a in 0..4 {
        for b in 0..4 {
            for (x, y) in [(0, 0), (0, 3), (2, 1)] {
                assert_eq!(
                    t.same_nvlink_domain(ids.gpus[a][x], ids.gpus[b][y]),
                    a == b,
                    "nodes {a} and {b}"
                );
            }
        }
    }
}

#[test]
fn network_hops_by_tier() {
    let (t, ids) = Cluster::new().build();
    let g = |n: usize, i: usize| ids.gpus[n][i];
    // Same GPU, same PCIe switch, same node: NVLink, no fabric switch.
    assert_eq!(t.network_hops(g(0, 0), g(0, 0)), Some(0));
    assert_eq!(t.network_hops(g(0, 0), g(0, 1)), Some(0));
    assert_eq!(t.network_hops(g(0, 0), g(0, 3)), Some(0));
    // Same leaf: through the one leaf switch.
    assert_eq!(t.network_hops(g(0, 0), g(1, 2)), Some(1));
    // Same spine group: leaf, spine, leaf.
    assert_eq!(t.network_hops(g(0, 0), g(2, 0)), Some(3));
    assert_eq!(t.network_hops(g(1, 3), g(2, 1)), Some(3));
    // Across spine groups: leaf, spine, core, spine, leaf.
    assert_eq!(t.network_hops(g(0, 0), g(3, 0)), Some(5));
    assert_eq!(t.network_hops(g(2, 2), g(3, 3)), Some(5));
}

#[test]
fn network_hops_matches_a_search_of_the_link_graph_for_every_pair() {
    let (t, _) = Cluster::new().build();
    let mut seen = BTreeMap::new();
    for a in t.gpus() {
        for b in t.gpus() {
            let hops = t.network_hops(a.id, b.id);
            assert_eq!(
                hops.map(u32::from),
                slow_network_hops(&t, a.id, b.id),
                "GPUs {} and {}",
                a.id,
                b.id
            );
            assert_eq!(hops, t.network_hops(b.id, a.id), "symmetry");
            *seen.entry(hops).or_insert(0_u32) += 1;
        }
    }
    // 16 GPUs in 4 nodes of 4: 64 same-node pairs; nodes 0 and 1 share a
    // leaf (32); node 2 is in their spine group (64); node 3 is far (96).
    let expected = BTreeMap::from([(Some(0), 64), (Some(1), 32), (Some(3), 64), (Some(5), 96)]);
    assert_eq!(seen, expected);
}

#[test]
fn network_hops_is_zero_across_nodes_of_one_nvl72_rack() {
    let mut c = Cluster::new();
    let rack = domain(&mut c.b, L::NvlinkDomain, c.leaves[2], "rack");
    let first = host(&mut c.b, c.leaves[2], Some(rack), &[0]);
    let second = host(&mut c.b, c.leaves[2], Some(rack), &[0]);
    for h in [&first, &second] {
        link(&mut c.b, nic(h.nics[0]), sw(c.leaf_switches[2][0]));
    }
    let (t, ids) = c.build();
    assert!(t.same_nvlink_domain(first.gpu, second.gpu));
    assert_eq!(t.network_hops(first.gpu, second.gpu), Some(0));
    // Out of the rack it is the fabric again.
    assert!(!t.same_nvlink_domain(first.gpu, ids.gpus[3][0]));
    assert_eq!(t.network_hops(first.gpu, ids.gpus[3][0]), Some(1));
    assert_eq!(t.network_hops(second.gpu, ids.gpus[0][0]), Some(5));
}

#[test]
fn network_hops_never_pairs_nics_of_different_planes() {
    // Two nodes cabled to the very same leaf switch, but one with a
    // plane-0 NIC and the other with a plane-1 NIC. The switches are
    // adjacent in the link graph; the planes still do not talk.
    let mut c = Cluster::new();
    let on_plane_0 = host(&mut c.b, c.leaves[0], None, &[0]);
    let on_plane_1 = host(&mut c.b, c.leaves[0], None, &[1]);
    let shared = c.leaf_switches[0][0];
    link(&mut c.b, nic(on_plane_0.nics[0]), sw(shared));
    link(&mut c.b, nic(on_plane_1.nics[0]), sw(shared));
    let (t, ids) = c.build();
    assert_eq!(t.leaf_distance(shared, shared), Some(0));
    assert_eq!(t.network_hops(on_plane_0.gpu, on_plane_1.gpu), None);
    assert_eq!(t.network_hops(on_plane_1.gpu, on_plane_0.gpu), None);
    // Each still reaches a dual-plane node, whose plane-0 NICs are on
    // that same switch, over the plane its own NIC is on.
    assert_eq!(t.network_hops(on_plane_0.gpu, ids.gpus[0][0]), Some(1));
    assert_eq!(t.network_hops(on_plane_1.gpu, ids.gpus[0][0]), None);
}

#[test]
fn network_hops_is_none_without_a_shared_plane() {
    let mut c = Cluster::new();
    let only_plane_0 = host(&mut c.b, c.leaves[0], None, &[0]);
    let only_plane_1 = host(&mut c.b, c.leaves[0], None, &[1]);
    link(
        &mut c.b,
        nic(only_plane_0.nics[0]),
        sw(c.leaf_switches[0][0]),
    );
    link(
        &mut c.b,
        nic(only_plane_1.nics[0]),
        sw(c.leaf_switches[0][1]),
    );
    let (t, ids) = c.build();
    assert_eq!(t.network_hops(only_plane_0.gpu, only_plane_1.gpu), None);
    assert_eq!(t.network_hops(only_plane_1.gpu, only_plane_0.gpu), None);
    // Each still reaches the dual-plane nodes over its own plane.
    assert_eq!(t.network_hops(only_plane_0.gpu, ids.gpus[1][0]), Some(1));
    assert_eq!(t.network_hops(only_plane_1.gpu, ids.gpus[3][0]), Some(5));
}

#[test]
fn network_hops_takes_the_shortest_plane() {
    // Plane 0 joins the two leaves through spine and core (5 switches);
    // plane 1 joins the two leaf switches directly (2 switches).
    let mut c = Cluster::new();
    link(
        &mut c.b,
        sw(c.leaf_switches[0][1]),
        sw(c.leaf_switches[2][1]),
    );
    let (t, ids) = c.build();
    assert_eq!(t.network_hops(ids.gpus[0][0], ids.gpus[3][0]), Some(2));
    assert_eq!(
        t.leaf_distance(ids.leaf_switches[0][0], ids.leaf_switches[2][0]),
        Some(4)
    );
    assert_eq!(
        t.leaf_distance(ids.leaf_switches[0][1], ids.leaf_switches[2][1]),
        Some(1)
    );
    // Node 2's leaf now has a shortcut on plane 1 too: leaf 1, spine,
    // leaf 0, leaf 2 is four switches against five through the core.
    assert_eq!(t.network_hops(ids.gpus[2][0], ids.gpus[3][0]), Some(4));
}

#[test]
fn network_hops_ignores_a_nic_that_is_not_on_a_leaf_switch() {
    // A node whose only NIC is cabled straight to a spine switch has no
    // leaf switch, so it has no fabric distance.
    let mut c = Cluster::new();
    let odd = host(&mut c.b, c.leaves[0], None, &[0]);
    link(&mut c.b, nic(odd.nics[0]), sw(c.spine_switches[0][0]));
    let (t, ids) = c.build();
    assert_eq!(t.network_hops(odd.gpu, ids.gpus[0][0]), None);
    assert_eq!(t.network_hops(odd.gpu, odd.gpu), Some(0));
}

// ---------------------------------------------------------------------------
// The leaf-distance matrix
// ---------------------------------------------------------------------------

#[test]
fn leaf_distance_between_leaf_switches() {
    let (t, ids) = Cluster::new().build();
    let leaf = ids.leaf_switches;
    for p in 0..2 {
        assert_eq!(t.leaf_distance(leaf[0][p], leaf[0][p]), Some(0));
        assert_eq!(t.leaf_distance(leaf[0][p], leaf[1][p]), Some(2));
        assert_eq!(t.leaf_distance(leaf[1][p], leaf[2][p]), Some(4));
        assert_eq!(t.leaf_distance(leaf[2][p], leaf[0][p]), Some(4));
    }
    // The planes are separate fabrics.
    assert_eq!(t.leaf_distance(leaf[0][0], leaf[0][1]), None);
    assert_eq!(t.leaf_distance(leaf[1][1], leaf[2][0]), None);
    // Only leaf switches have rows.
    assert_eq!(t.leaf_distance(ids.spine_switches[0][0], leaf[0][0]), None);
    assert_eq!(t.leaf_distance(leaf[0][0], ids.core_switches[0]), None);
}

#[test]
fn leaf_distance_matches_a_search_of_the_link_graph() {
    let (t, _) = Cluster::new().build();
    let leaves: Vec<SwitchId> = t
        .switches()
        .filter(|s| s.role == SwitchRole::Leaf)
        .map(|s| s.id)
        .collect();
    assert_eq!(leaves.len(), 6);
    for a in &leaves {
        for b in &leaves {
            assert_eq!(
                t.leaf_distance(*a, *b).map(u32::from),
                slow_switch_distance(&t, *a, *b),
                "{a} to {b}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// uplinks
// ---------------------------------------------------------------------------

fn sorted(mut links: Vec<LinkId>) -> Vec<LinkId> {
    links.sort();
    links
}

fn node_nic_links(ids: &Ids, nodes: &[usize]) -> Vec<LinkId> {
    sorted(nodes.iter().flat_map(|&n| ids.nic_links[n]).collect())
}

#[test]
fn uplinks_of_each_kind_of_domain() {
    let (t, ids) = Cluster::new().build();
    // Nothing leaves the site.
    assert_eq!(t.uplinks(ids.site), []);
    // A spine group is left by its spine switches' links to the core.
    assert_eq!(
        t.uplinks(ids.spine_groups[0]),
        sorted(ids.spine_uplinks[0].to_vec())
    );
    assert_eq!(
        t.uplinks(ids.spine_groups[1]),
        sorted(ids.spine_uplinks[1].to_vec())
    );
    // A leaf holds its leaf switches, so NIC links are internal and the
    // leaf-to-spine links leave it.
    for leaf in 0..3 {
        assert_eq!(
            t.uplinks(ids.leaves[leaf]),
            sorted(ids.leaf_uplinks[leaf].to_vec())
        );
    }
    // NVLink domains and nodes are left by their NICs' links.
    for n in 0..4 {
        assert_eq!(t.uplinks(ids.nvlink[n]), node_nic_links(&ids, &[n]));
        assert_eq!(t.uplinks(ids.node_domains[n]), node_nic_links(&ids, &[n]));
    }
    // A NIC is inside a domain only if its whole node is, so nothing is
    // inside a PCIe switch domain.
    assert_eq!(t.uplinks(ids.pcie[0][0]), []);
}

#[test]
fn uplinks_match_a_parent_walk_for_every_domain() {
    let mut c = Cluster::new();
    // A cross-link between leaf switches of different spine groups, so
    // that some uplinks are not on the tree.
    let cross = link(
        &mut c.b,
        sw(c.leaf_switches[0][1]),
        sw(c.leaf_switches[2][1]),
    );
    let (t, ids) = c.build();
    for d in t.domains() {
        let found = t.uplinks(d.id());
        assert!(found.is_sorted());
        assert_eq!(found, slow_uplinks(&t, d.id()), "domain {}", d.id());
    }
    assert!(t.uplinks(ids.leaves[0]).contains(&cross));
    assert!(t.uplinks(ids.spine_groups[1]).contains(&cross));
    assert!(!t.uplinks(ids.site).contains(&cross));
    assert!(!t.uplinks(ids.leaves[1]).contains(&cross));
}

#[test]
fn uplinks_of_an_nvl72_rack_are_all_its_nodes_nic_links() {
    let mut c = Cluster::new();
    let rack = domain(&mut c.b, L::NvlinkDomain, c.leaves[1], "rack");
    let mut expected = Vec::new();
    for _ in 0..2 {
        let h = host(&mut c.b, c.leaves[1], Some(rack), &[0, 1]);
        for (p, card) in h.nics.iter().enumerate() {
            expected.push(link(&mut c.b, nic(*card), sw(c.leaf_switches[1][p])));
        }
    }
    let (t, _) = c.build();
    assert_eq!(t.uplinks(rack), expected);
}

// ---------------------------------------------------------------------------
// IDs from another topology
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn ancestor_panics_on_a_foreign_domain() {
    let (t, _) = Cluster::new().build();
    let _ = t.ancestor(DomainId::new(500), L::Site);
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn gpu_ancestor_panics_on_a_foreign_gpu() {
    let (t, _) = Cluster::new().build();
    let _ = t.gpu_ancestor(GpuId::new(500), L::Site);
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn lca_panics_on_a_foreign_domain() {
    let (t, ids) = Cluster::new().build();
    let _ = t.lca(ids.site, DomainId::new(500));
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn network_hops_panics_on_a_foreign_gpu() {
    let (t, ids) = Cluster::new().build();
    let _ = t.network_hops(ids.gpus[0][0], GpuId::new(500));
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn uplinks_panics_on_a_foreign_domain() {
    let (t, _) = Cluster::new().build();
    let _ = t.uplinks(DomainId::new(500));
}

#[test]
fn plane_constants_are_the_fixture_planes() {
    let (t, ids) = Cluster::new().build();
    for p in 0..2 {
        assert_eq!(
            t.switch(ids.core_switches[p]).unwrap().plane,
            Some(PLANES[p])
        );
    }
}
