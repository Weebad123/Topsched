//! One group of tests per validation rule.
//!
//! Each test starts from a valid cluster, breaks exactly one thing, and
//! compares the complete list of issues with what the rule should report:
//! the right variant, the right IDs, and nothing else. Where one mistake
//! legitimately breaks two rules, both are listed. Every test also checks,
//! through [`issues`], that `build` fails with the same list that
//! `validate` returns.

mod common;

use std::collections::BTreeMap;

use common::{domain, host, issues, link, nic, spec, sw, Cluster, NIC_MBPS};
use topsched_model::error::ModelError;
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, RailId, SwitchId};
use topsched_model::topology::{
    Endpoint, LinkKind, SwitchRole, TopologyLevel as L, NO_OVERSUBSCRIPTION_BP,
};
use topsched_topology::{ElementId, TopologyBuilder, TopologyError, ValidationIssue as Issue};

const NOWHERE: DomainId = DomainId::new(9_999);
const NO_NODE: NodeId = NodeId::new(9_999);
const PLANE_0: Option<PlaneId> = Some(PlaneId::new(0));

/// Splits off the rule-14 issues, returning `(other issues, model issues)`.
fn split_model(found: Vec<Issue>) -> (Vec<Issue>, Vec<(ElementId, ModelError)>) {
    let mut rest = Vec::new();
    let mut model = Vec::new();
    for issue in found {
        match issue {
            Issue::Model { element, error } => model.push((element, error)),
            other => rest.push(other),
        }
    }
    (rest, model)
}

// ---------------------------------------------------------------------------
// Baseline
// ---------------------------------------------------------------------------

#[test]
fn valid_cluster_has_no_issues() {
    let c = Cluster::new();
    assert_eq!(issues(c.b), []);
}

#[test]
fn build_error_carries_every_issue() {
    let mut c = Cluster::new();
    c.b.add_domain(L::Leaf, Some(NOWHERE), "orphan", BTreeMap::new());
    c.b.add_switch(SwitchRole::Spine, PLANE_0, c.site);
    let error = c.b.build().unwrap_err();
    assert_eq!(error.issues().len(), 2);
    let TopologyError::Invalid(found) = &error else {
        panic!("unexpected {error:?}");
    };
    assert!(matches!(found[0], Issue::InvalidParent { .. }));
    assert!(matches!(found[1], Issue::Unlinked { .. }));
    assert!(error
        .to_string()
        .starts_with("invalid topology: 2 validation issue(s), first: domain"));
}

// ---------------------------------------------------------------------------
// Rule 1: exactly one root domain, at Site level
// ---------------------------------------------------------------------------

#[test]
fn rule_1_no_root() {
    assert_eq!(
        issues(TopologyBuilder::new()),
        [Issue::InvalidRoot { roots: vec![] }]
    );
}

#[test]
fn rule_1_two_roots() {
    let mut c = Cluster::new();
    let second = c.b.add_domain(L::Site, None, "site-2", BTreeMap::new());
    assert_eq!(
        issues(c.b),
        [Issue::InvalidRoot {
            roots: vec![c.site, second]
        }]
    );
}

#[test]
fn rule_1_root_not_at_site_level() {
    for level in &L::ALL[1..] {
        let mut b = TopologyBuilder::new();
        let root = b.add_domain(*level, None, "root", BTreeMap::new());
        let (rest, model) = split_model(issues(b));
        let mut expected = vec![Issue::InvalidRoot { roots: vec![root] }];
        if *level == L::Node {
            // A Node-level domain must also hold a node (rule 4).
            expected.push(Issue::InvalidNodeDomain {
                domain: root,
                nodes: vec![],
            });
        }
        assert_eq!(rest, expected, "{level:?}");
        // The model refuses a parentless non-site domain too (rule 14).
        assert_eq!(model.len(), 1, "{level:?}");
        assert_eq!(model[0].0, ElementId::Domain(root));
    }
}

#[test]
fn rule_1_lone_site_root_is_enough() {
    let mut b = TopologyBuilder::new();
    b.add_domain(L::Site, None, "site", BTreeMap::new());
    assert_eq!(issues(b), []);
}

// ---------------------------------------------------------------------------
// Rule 2: parent exists and is strictly wider
// ---------------------------------------------------------------------------

#[test]
fn rule_2_parent_missing() {
    let mut c = Cluster::new();
    let orphan =
        c.b.add_domain(L::Leaf, Some(NOWHERE), "orphan", BTreeMap::new());
    assert_eq!(
        issues(c.b),
        [Issue::InvalidParent {
            domain: orphan,
            parent: NOWHERE
        }]
    );
}

#[test]
fn rule_2_parent_at_same_level() {
    let mut c = Cluster::new();
    let nested = domain(&mut c.b, L::Leaf, c.leaves[0], "leaf-in-leaf");
    assert_eq!(
        issues(c.b),
        [Issue::InvalidParent {
            domain: nested,
            parent: c.leaves[0]
        }]
    );
}

#[test]
fn rule_2_parent_at_narrower_level() {
    let mut c = Cluster::new();
    let upside_down = domain(&mut c.b, L::Leaf, c.pcie[0][0], "leaf-in-pcie");
    assert_eq!(
        issues(c.b),
        [Issue::InvalidParent {
            domain: upside_down,
            parent: c.pcie[0][0]
        }]
    );
}

#[test]
fn rule_2_site_with_a_parent() {
    let mut c = Cluster::new();
    let inner =
        c.b.add_domain(L::Site, Some(c.site), "inner-site", BTreeMap::new());
    let (rest, model) = split_model(issues(c.b));
    assert_eq!(
        rest,
        [Issue::InvalidParent {
            domain: inner,
            parent: c.site
        }]
    );
    assert_eq!(model.len(), 1);
    assert_eq!(model[0].0, ElementId::Domain(inner));
}

#[test]
fn rule_2_domain_as_its_own_parent() {
    let mut c = Cluster::new();
    // The next domain gets the ID equal to the current domain count.
    let next = DomainId::new(c.b.clone().build().unwrap().domain_count() as u32);
    let own =
        c.b.add_domain(L::Leaf, Some(next), "ouroboros", BTreeMap::new());
    assert_eq!(own, next);
    let (rest, model) = split_model(issues(c.b));
    assert_eq!(
        rest,
        [Issue::InvalidParent {
            domain: own,
            parent: own
        }]
    );
    assert_eq!(model.len(), 1);
    assert_eq!(model[0].0, ElementId::Domain(own));
}

#[test]
fn rule_2_parent_cycle_is_reported_on_both_members() {
    let mut c = Cluster::new();
    let count = c.b.clone().build().unwrap().domain_count() as u32;
    let first = c.b.add_domain(
        L::Leaf,
        Some(DomainId::new(count + 1)),
        "a",
        BTreeMap::new(),
    );
    let second = c.b.add_domain(L::Leaf, Some(first), "b", BTreeMap::new());
    assert_eq!(
        issues(c.b),
        [
            Issue::InvalidParent {
                domain: first,
                parent: second
            },
            Issue::InvalidParent {
                domain: second,
                parent: first
            },
        ]
    );
}

#[test]
fn rule_2_levels_may_be_skipped() {
    let mut c = Cluster::new();
    // Site straight to Leaf, and Leaf straight to Node.
    let leaf = domain(&mut c.b, L::Leaf, c.site, "flat-leaf");
    let node_domain = domain(&mut c.b, L::Node, leaf, "bare-node");
    c.b.add_node(node_domain);
    // Every level in order is fine as well.
    let plane = domain(&mut c.b, L::Plane, c.site, "plane");
    let spine_group = domain(&mut c.b, L::SpineGroup, plane, "sg");
    domain(&mut c.b, L::Leaf, spine_group, "leaf");
    assert_eq!(issues(c.b), []);
}

// ---------------------------------------------------------------------------
// Rule 4: node domains are Node-level and hold exactly one node
// ---------------------------------------------------------------------------

#[test]
fn rule_4_node_in_a_domain_of_another_level() {
    for wrong in [L::Site, L::Leaf, L::NvlinkDomain, L::PcieSwitch] {
        let mut c = Cluster::new();
        let target = match wrong {
            L::Site => c.site,
            L::Leaf => c.leaves[0],
            L::NvlinkDomain => c.nvlink[0],
            _ => c.pcie[0][0],
        };
        let node = c.b.add_node(target);
        assert_eq!(
            issues(c.b),
            [Issue::InvalidNodeDomain {
                domain: target,
                nodes: vec![node]
            }],
            "{wrong:?}"
        );
    }
}

#[test]
fn rule_4_node_in_a_missing_domain() {
    let mut c = Cluster::new();
    let node = c.b.add_node(NOWHERE);
    assert_eq!(
        issues(c.b),
        [Issue::InvalidNodeDomain {
            domain: NOWHERE,
            nodes: vec![node]
        }]
    );
}

#[test]
fn rule_4_two_nodes_in_one_node_domain() {
    let mut c = Cluster::new();
    let twin = c.b.add_node(c.node_domains[2]);
    assert_eq!(
        issues(c.b),
        [Issue::InvalidNodeDomain {
            domain: c.node_domains[2],
            nodes: vec![c.nodes[2], twin]
        }]
    );
}

#[test]
fn rule_4_node_domain_without_a_node() {
    let mut c = Cluster::new();
    let empty = domain(&mut c.b, L::Node, c.nvlink[0], "empty-node");
    assert_eq!(
        issues(c.b),
        [Issue::InvalidNodeDomain {
            domain: empty,
            nodes: vec![]
        }]
    );
}

// ---------------------------------------------------------------------------
// Rule 5: a GPU's node exists
// ---------------------------------------------------------------------------

#[test]
fn rule_5_gpu_on_a_missing_node() {
    let mut c = Cluster::new();
    let gpu = c.b.add_gpu(NO_NODE, spec(), c.nvlink[0], c.pcie[0][0], 0);
    assert_eq!(issues(c.b), [Issue::GpuNodeMissing { gpu, node: NO_NODE }]);
}

#[test]
fn rule_5_each_stray_gpu_is_reported() {
    let mut c = Cluster::new();
    let a = c.b.add_gpu(NO_NODE, spec(), c.nvlink[0], c.pcie[0][0], 0);
    let other = NodeId::new(12_345);
    let b = c.b.add_gpu(other, spec(), c.nvlink[1], c.pcie[1][0], 0);
    assert_eq!(
        issues(c.b),
        [
            Issue::GpuNodeMissing {
                gpu: a,
                node: NO_NODE
            },
            Issue::GpuNodeMissing {
                gpu: b,
                node: other
            },
        ]
    );
}

// ---------------------------------------------------------------------------
// Rule 6: a GPU's NVLink domain is NvlinkDomain-level and above its node
// ---------------------------------------------------------------------------

#[test]
fn rule_6_nvlink_domain_at_another_level() {
    let c = Cluster::new();
    // One is an ancestor of the node's domain and the other is that domain
    // itself, but neither is at NvlinkDomain level.
    for wrong in [c.leaves[0], c.node_domains[0]] {
        let mut b = c.b.clone();
        let gpu = b.add_gpu(c.nodes[0], spec(), wrong, c.pcie[0][0], 0);
        assert_eq!(
            issues(b),
            [Issue::InvalidNvlinkDomain {
                gpu,
                nvlink_domain: wrong
            }]
        );
    }
}

#[test]
fn rule_6_nvlink_domain_of_another_node() {
    let mut c = Cluster::new();
    let gpu =
        c.b.add_gpu(c.nodes[0], spec(), c.nvlink[1], c.pcie[0][0], 0);
    assert_eq!(
        issues(c.b),
        [Issue::InvalidNvlinkDomain {
            gpu,
            nvlink_domain: c.nvlink[1]
        }]
    );
}

#[test]
fn rule_6_nvlink_domain_missing() {
    let mut c = Cluster::new();
    let gpu = c.b.add_gpu(c.nodes[0], spec(), NOWHERE, c.pcie[0][0], 0);
    assert_eq!(
        issues(c.b),
        [Issue::InvalidNvlinkDomain {
            gpu,
            nvlink_domain: NOWHERE
        }]
    );
}

#[test]
fn rule_6_nvlink_domain_may_hold_several_nodes() {
    // NVL72 style: one NVLink domain for a rack of nodes.
    let mut c = Cluster::new();
    let rack = domain(&mut c.b, L::NvlinkDomain, c.leaves[0], "rack");
    for _ in 0..3 {
        let added = host(&mut c.b, c.leaves[0], Some(rack), &[0]);
        link(&mut c.b, nic(added.nics[0]), sw(c.leaf_switches[0][0]));
    }
    assert_eq!(issues(c.b), []);
}

// ---------------------------------------------------------------------------
// Rule 7: a GPU's PCIe switch is PcieSwitch-level, under its node's domain
// ---------------------------------------------------------------------------

#[test]
fn rule_7_pcie_switch_of_another_node() {
    let mut c = Cluster::new();
    let gpu =
        c.b.add_gpu(c.nodes[0], spec(), c.nvlink[0], c.pcie[1][0], 0);
    assert_eq!(
        issues(c.b),
        [Issue::InvalidPcieSwitch {
            gpu,
            pcie_switch: c.pcie[1][0]
        }]
    );
}

#[test]
fn rule_7_pcie_switch_at_another_level() {
    let mut c = Cluster::new();
    let wrong = c.node_domains[0];
    let gpu = c.b.add_gpu(c.nodes[0], spec(), c.nvlink[0], wrong, 0);
    assert_eq!(
        issues(c.b),
        [
            Issue::InvalidPcieSwitch {
                gpu,
                pcie_switch: wrong
            },
            // No NIC hangs off that domain either (rule 9).
            Issue::MissingNic {
                node: c.nodes[0],
                gpu: Some(gpu)
            },
        ]
    );
}

#[test]
fn rule_7_pcie_switch_missing() {
    let mut c = Cluster::new();
    let gpu = c.b.add_gpu(c.nodes[0], spec(), c.nvlink[0], NOWHERE, 0);
    assert_eq!(
        issues(c.b),
        [
            Issue::InvalidPcieSwitch {
                gpu,
                pcie_switch: NOWHERE
            },
            Issue::MissingNic {
                node: c.nodes[0],
                gpu: Some(gpu)
            },
        ]
    );
}

#[test]
fn rule_7_pcie_switch_not_directly_under_the_node() {
    let mut c = Cluster::new();
    // PcieSwitch-level, but hanging off the NVLink domain, not the node.
    let loose = domain(&mut c.b, L::PcieSwitch, c.nvlink[0], "loose-pcie");
    let gpu = c.b.add_gpu(c.nodes[0], spec(), c.nvlink[0], loose, 0);
    assert_eq!(
        issues(c.b),
        [
            Issue::InvalidPcieSwitch {
                gpu,
                pcie_switch: loose
            },
            Issue::MissingNic {
                node: c.nodes[0],
                gpu: Some(gpu)
            },
        ]
    );
}

// ---------------------------------------------------------------------------
// Rule 8: NICs pass the node and PCIe switch checks
// ---------------------------------------------------------------------------

/// Adds a linked plane-0 NIC, so that only rule 8 can object to it.
fn linked_nic(c: &mut Cluster, node: NodeId, pcie_switch: DomainId) -> NicId {
    let id = c.b.add_nic(
        node,
        RailId::new(0),
        PlaneId::new(0),
        pcie_switch,
        0,
        NIC_MBPS,
    );
    link(&mut c.b, nic(id), sw(c.leaf_switches[0][0]));
    id
}

#[test]
fn rule_8_nic_on_a_missing_node() {
    let mut c = Cluster::new();
    let pcie_switch = c.pcie[0][0];
    let id = linked_nic(&mut c, NO_NODE, pcie_switch);
    assert_eq!(
        issues(c.b),
        [Issue::InvalidNic {
            nic: id,
            node: NO_NODE,
            pcie_switch
        }]
    );
}

#[test]
fn rule_8_nic_on_the_pcie_switch_of_another_node() {
    let mut c = Cluster::new();
    let (node, pcie_switch) = (c.nodes[0], c.pcie[1][1]);
    let id = linked_nic(&mut c, node, pcie_switch);
    assert_eq!(
        issues(c.b),
        [Issue::InvalidNic {
            nic: id,
            node,
            pcie_switch
        }]
    );
}

#[test]
fn rule_8_nic_pcie_switch_at_another_level_or_missing() {
    for pick in 0..3 {
        let mut c = Cluster::new();
        let node = c.nodes[0];
        let pcie_switch = [c.node_domains[0], c.leaves[0], NOWHERE][pick];
        let id = linked_nic(&mut c, node, pcie_switch);
        assert_eq!(
            issues(c.b),
            [Issue::InvalidNic {
                nic: id,
                node,
                pcie_switch
            }],
            "case {pick}"
        );
    }
}

#[test]
fn rule_8_extra_well_placed_nic_is_fine() {
    let mut c = Cluster::new();
    let (node, pcie_switch) = (c.nodes[3], c.pcie[3][1]);
    linked_nic(&mut c, node, pcie_switch);
    assert_eq!(issues(c.b), []);
}

// ---------------------------------------------------------------------------
// Rule 9: nodes with GPUs have NICs; every GPU has one on its PCIe switch
// ---------------------------------------------------------------------------

#[test]
fn rule_9_node_with_gpus_but_no_nic() {
    let mut c = Cluster::new();
    let added = host(&mut c.b, c.leaves[0], None, &[]);
    assert_eq!(
        issues(c.b),
        [
            Issue::MissingNic {
                node: added.node,
                gpu: None
            },
            Issue::MissingNic {
                node: added.node,
                gpu: Some(added.gpu)
            },
        ]
    );
}

#[test]
fn rule_9_gpu_on_a_pcie_switch_without_a_nic() {
    let mut c = Cluster::new();
    let bare = domain(&mut c.b, L::PcieSwitch, c.node_domains[1], "bare-pcie");
    let first = c.b.add_gpu(c.nodes[1], spec(), c.nvlink[1], bare, 0);
    let second = c.b.add_gpu(c.nodes[1], spec(), c.nvlink[1], bare, 0);
    assert_eq!(
        issues(c.b),
        [
            Issue::MissingNic {
                node: c.nodes[1],
                gpu: Some(first)
            },
            Issue::MissingNic {
                node: c.nodes[1],
                gpu: Some(second)
            },
        ]
    );
}

#[test]
fn rule_9_adding_the_nic_repairs_it() {
    let mut c = Cluster::new();
    let bare = domain(&mut c.b, L::PcieSwitch, c.node_domains[1], "bare-pcie");
    c.b.add_gpu(c.nodes[1], spec(), c.nvlink[1], bare, 0);
    let node = c.nodes[1];
    linked_nic(&mut c, node, bare);
    assert_eq!(issues(c.b), []);
}

#[test]
fn rule_9_node_without_gpus_needs_no_nic() {
    let mut c = Cluster::new();
    let nvlink = domain(&mut c.b, L::NvlinkDomain, c.leaves[2], "nvl-cpu");
    let node_domain = domain(&mut c.b, L::Node, nvlink, "cpu-node");
    c.b.add_node(node_domain);
    assert_eq!(issues(c.b), []);
}

// ---------------------------------------------------------------------------
// Rule 10: a switch's domain exists
// ---------------------------------------------------------------------------

#[test]
fn rule_10_switch_in_a_missing_domain() {
    let mut c = Cluster::new();
    let stray = c.b.add_switch(SwitchRole::Spine, PLANE_0, NOWHERE);
    link(&mut c.b, sw(stray), sw(c.core_switches[0]));
    assert_eq!(
        issues(c.b),
        [Issue::SwitchDomainMissing {
            switch: stray,
            domain: NOWHERE
        }]
    );
}

#[test]
fn rule_10_switch_may_serve_any_level() {
    let mut c = Cluster::new();
    for target in [c.site, c.spine_groups[1], c.leaves[1], c.nvlink[0]] {
        let extra = c.b.add_switch(SwitchRole::Spine, PLANE_0, target);
        link(&mut c.b, sw(extra), sw(c.core_switches[0]));
    }
    assert_eq!(issues(c.b), []);
}

// ---------------------------------------------------------------------------
// Rule 11: link endpoints exist; no duplicate links of one kind
// ---------------------------------------------------------------------------

#[test]
fn rule_11_missing_endpoints() {
    let ghost_nic = Endpoint::Nic(NicId::new(9_999));
    let ghost_switch = Endpoint::Switch(SwitchId::new(9_999));
    let ghost_gpu = Endpoint::Gpu(GpuId::new(9_999));

    let mut c = Cluster::new();
    let one_end = link(&mut c.b, ghost_nic, sw(c.core_switches[0]));
    let both_ends = link(&mut c.b, ghost_switch, ghost_gpu);
    assert_eq!(
        issues(c.b),
        [
            Issue::InvalidLink {
                link: one_end,
                missing: vec![ghost_nic],
                duplicate_of: None
            },
            Issue::InvalidLink {
                link: both_ends,
                missing: vec![ghost_switch, ghost_gpu],
                duplicate_of: None
            },
        ]
    );
}

#[test]
fn rule_11_duplicate_link_in_either_direction() {
    let mut c = Cluster::new();
    let (leaf, spine) = (c.leaf_switches[1][1], c.spine_switches[0][1]);
    let same_way = link(&mut c.b, sw(leaf), sw(spine));
    let reversed = link(&mut c.b, sw(spine), sw(leaf));
    let original = c.leaf_uplinks[1][1];
    assert_eq!(
        issues(c.b),
        [
            Issue::InvalidLink {
                link: same_way,
                missing: vec![],
                duplicate_of: Some(original)
            },
            Issue::InvalidLink {
                link: reversed,
                missing: vec![],
                duplicate_of: Some(original)
            },
        ]
    );
}

#[test]
fn rule_11_same_pair_with_another_kind_is_not_a_duplicate() {
    let mut c = Cluster::new();
    c.b.add_link(
        sw(c.leaf_switches[1][1]),
        sw(c.spine_switches[0][1]),
        LinkKind::Ethernet,
        NIC_MBPS,
        NO_OVERSUBSCRIPTION_BP,
    );
    assert_eq!(issues(c.b), []);
}

#[test]
fn rule_11_missing_and_duplicate_together() {
    let ghost = Endpoint::Switch(SwitchId::new(9_999));
    let mut c = Cluster::new();
    let first = link(&mut c.b, sw(c.core_switches[1]), ghost);
    let second = link(&mut c.b, ghost, sw(c.core_switches[1]));
    assert_eq!(
        issues(c.b),
        [
            Issue::InvalidLink {
                link: first,
                missing: vec![ghost],
                duplicate_of: None
            },
            Issue::InvalidLink {
                link: second,
                missing: vec![ghost],
                duplicate_of: Some(first)
            },
        ]
    );
}

// ---------------------------------------------------------------------------
// Rule 12: every NIC and every switch has a link
// ---------------------------------------------------------------------------

#[test]
fn rule_12_unlinked_nic() {
    let mut c = Cluster::new();
    let loose = c.b.add_nic(
        c.nodes[2],
        RailId::new(0),
        PlaneId::new(0),
        c.pcie[2][0],
        0,
        NIC_MBPS,
    );
    assert_eq!(
        issues(c.b),
        [Issue::Unlinked {
            endpoint: nic(loose)
        }]
    );
}

#[test]
fn rule_12_unlinked_switch() {
    let mut c = Cluster::new();
    let loose =
        c.b.add_switch(SwitchRole::Spine, PLANE_0, c.spine_groups[0]);
    assert_eq!(
        issues(c.b),
        [Issue::Unlinked {
            endpoint: sw(loose)
        }]
    );
}

#[test]
fn rule_12_nics_are_reported_before_switches() {
    let mut c = Cluster::new();
    let switch = c.b.add_switch(SwitchRole::Core, None, c.site);
    let card = c.b.add_nic(
        c.nodes[0],
        RailId::new(0),
        PlaneId::new(1),
        c.pcie[0][1],
        1,
        NIC_MBPS,
    );
    assert_eq!(
        issues(c.b),
        [
            Issue::Unlinked {
                endpoint: nic(card)
            },
            Issue::Unlinked {
                endpoint: sw(switch)
            },
        ]
    );
}

#[test]
fn rule_12_a_link_to_a_missing_endpoint_still_counts() {
    // The dangling link is rule 11's business; the switch is not unlinked.
    let ghost = Endpoint::Switch(SwitchId::new(9_999));
    let mut c = Cluster::new();
    let switch = c.b.add_switch(SwitchRole::Spine, PLANE_0, c.site);
    let dangling = link(&mut c.b, sw(switch), ghost);
    assert_eq!(
        issues(c.b),
        [Issue::InvalidLink {
            link: dangling,
            missing: vec![ghost],
            duplicate_of: None
        }]
    );
}

// ---------------------------------------------------------------------------
// Rule 13: leaf switches of a plane reach each other
// ---------------------------------------------------------------------------

#[test]
fn rule_13_isolated_leaf_switch() {
    let mut c = Cluster::new();
    let island = c.b.add_switch(SwitchRole::Leaf, PLANE_0, c.leaves[0]);
    assert_eq!(
        issues(c.b),
        [
            Issue::Unlinked {
                endpoint: sw(island)
            },
            Issue::DisconnectedLeaves {
                plane: PLANE_0,
                reference: c.leaf_switches[0][0],
                unreachable: vec![island]
            },
        ]
    );
}

#[test]
fn rule_13_leaf_island_behind_its_own_spine() {
    let mut c = Cluster::new();
    let spine =
        c.b.add_switch(SwitchRole::Spine, PLANE_0, c.spine_groups[1]);
    let first = c.b.add_switch(SwitchRole::Leaf, PLANE_0, c.leaves[2]);
    let second = c.b.add_switch(SwitchRole::Leaf, PLANE_0, c.leaves[2]);
    link(&mut c.b, sw(first), sw(spine));
    link(&mut c.b, sw(second), sw(spine));
    assert_eq!(
        issues(c.b.clone()),
        [Issue::DisconnectedLeaves {
            plane: PLANE_0,
            reference: c.leaf_switches[0][0],
            unreachable: vec![first, second]
        }]
    );
    // Joining the island's spine to the plane's core repairs it.
    link(&mut c.b, sw(spine), sw(c.core_switches[0]));
    assert_eq!(issues(c.b), []);
}

#[test]
fn rule_13_nic_links_do_not_join_switches() {
    let mut c = Cluster::new();
    // The new leaf switch shares a NIC's node with the fabric, but only
    // switch-to-switch links count.
    let island = c.b.add_switch(SwitchRole::Leaf, PLANE_0, c.leaves[0]);
    let card = c.b.add_nic(
        c.nodes[0],
        RailId::new(0),
        PlaneId::new(0),
        c.pcie[0][0],
        0,
        NIC_MBPS,
    );
    link(&mut c.b, nic(card), sw(island));
    assert_eq!(
        issues(c.b),
        [Issue::DisconnectedLeaves {
            plane: PLANE_0,
            reference: c.leaf_switches[0][0],
            unreachable: vec![island]
        }]
    );
}

#[test]
fn rule_13_planes_are_judged_separately() {
    // The fixture's two planes share no switch, and that is fine. Cutting
    // plane 1 in two must be reported for plane 1 only.
    let mut c = Cluster::new();
    let island =
        c.b.add_switch(SwitchRole::Leaf, Some(PlaneId::new(1)), c.leaves[1]);
    let spine =
        c.b.add_switch(SwitchRole::Spine, Some(PlaneId::new(1)), c.spine_groups[0]);
    link(&mut c.b, sw(island), sw(spine));
    assert_eq!(
        issues(c.b),
        [Issue::DisconnectedLeaves {
            plane: Some(PlaneId::new(1)),
            reference: c.leaf_switches[0][1],
            unreachable: vec![island]
        }]
    );
}

#[test]
fn rule_13_switches_without_a_plane_form_their_own_group() {
    let mut c = Cluster::new();
    let pairs = [0, 1].map(|i| {
        let leaf = c.b.add_switch(SwitchRole::Leaf, None, c.leaves[i]);
        let spine = c.b.add_switch(SwitchRole::Spine, None, c.spine_groups[0]);
        link(&mut c.b, sw(leaf), sw(spine));
        (leaf, spine)
    });
    assert_eq!(
        issues(c.b.clone()),
        [Issue::DisconnectedLeaves {
            plane: None,
            reference: pairs[0].0,
            unreachable: vec![pairs[1].0]
        }]
    );
    link(&mut c.b, sw(pairs[0].1), sw(pairs[1].1));
    assert_eq!(issues(c.b), []);
}

#[test]
fn rule_13_two_broken_planes_give_two_issues() {
    let mut c = Cluster::new();
    let islands = [0, 1].map(|p| {
        let plane = Some(PlaneId::new(p));
        let leaf = c.b.add_switch(SwitchRole::Leaf, plane, c.leaves[0]);
        let spine = c.b.add_switch(SwitchRole::Spine, plane, c.spine_groups[0]);
        link(&mut c.b, sw(leaf), sw(spine));
        leaf
    });
    assert_eq!(
        issues(c.b),
        [
            Issue::DisconnectedLeaves {
                plane: PLANE_0,
                reference: c.leaf_switches[0][0],
                unreachable: vec![islands[0]]
            },
            Issue::DisconnectedLeaves {
                plane: Some(PlaneId::new(1)),
                reference: c.leaf_switches[0][1],
                unreachable: vec![islands[1]]
            },
        ]
    );
}

// ---------------------------------------------------------------------------
// Rule 14: model constructor failures are recorded, not panics
// ---------------------------------------------------------------------------

#[test]
fn rule_14_nic_without_bandwidth() {
    let mut c = Cluster::new();
    let card = c.b.add_nic(
        c.nodes[0],
        RailId::new(0),
        PlaneId::new(0),
        c.pcie[0][0],
        0,
        0,
    );
    link(&mut c.b, nic(card), sw(c.leaf_switches[0][0]));
    assert_eq!(
        issues(c.b),
        [Issue::Model {
            element: ElementId::Nic(card),
            error: ModelError::InvalidQuantity {
                field: "bandwidth_mbps",
                value: 0,
                reason: "a NIC must have bandwidth"
            }
        }]
    );
}

#[test]
fn rule_14_link_from_an_endpoint_to_itself() {
    let mut c = Cluster::new();
    let core = sw(c.core_switches[0]);
    let looped = link(&mut c.b, core, core);
    let (rest, model) = split_model(issues(c.b));
    assert_eq!(rest, []);
    assert_eq!(model.len(), 1);
    assert_eq!(model[0].0, ElementId::Link(looped));
    assert!(matches!(model[0].1, ModelError::Inconsistent { .. }));
}

#[test]
fn rule_14_link_without_bandwidth() {
    let mut c = Cluster::new();
    let (leaf, core) = (sw(c.leaf_switches[0][0]), sw(c.core_switches[0]));
    let dead =
        c.b.add_link(leaf, core, LinkKind::Infiniband, 0, NO_OVERSUBSCRIPTION_BP);
    assert_eq!(
        issues(c.b),
        [Issue::Model {
            element: ElementId::Link(dead),
            error: ModelError::InvalidQuantity {
                field: "bandwidth_mbps",
                value: 0,
                reason: "a link must have bandwidth"
            }
        }]
    );
}

#[test]
fn rule_14_link_oversubscription_below_one_to_one() {
    let mut c = Cluster::new();
    let (leaf, core) = (sw(c.leaf_switches[0][0]), sw(c.core_switches[0]));
    let bad =
        c.b.add_link(leaf, core, LinkKind::Infiniband, NIC_MBPS, 9_999);
    let ok =
        c.b.add_link(leaf, core, LinkKind::Ethernet, NIC_MBPS, 10_000);
    let found = issues(c.b);
    assert_eq!(
        found,
        [Issue::Model {
            element: ElementId::Link(bad),
            error: ModelError::InvalidQuantity {
                field: "oversubscription_bp",
                value: 9_999,
                reason: "must be at least 10000 (1:1)"
            }
        }]
    );
    assert_ne!(bad, ok);
}

#[test]
fn rule_14_a_rejected_link_still_links_its_endpoints() {
    // The NIC's only link has no bandwidth. That is one mistake and must
    // be one issue: the NIC is not also reported as unlinked.
    let mut c = Cluster::new();
    let card = c.b.add_nic(
        c.nodes[0],
        RailId::new(0),
        PlaneId::new(0),
        c.pcie[0][0],
        0,
        NIC_MBPS,
    );
    let dead = c.b.add_link(
        nic(card),
        sw(c.leaf_switches[0][0]),
        LinkKind::Infiniband,
        0,
        NO_OVERSUBSCRIPTION_BP,
    );
    let (rest, model) = split_model(issues(c.b));
    assert_eq!(rest, []);
    assert_eq!(model.len(), 1);
    assert_eq!(model[0].0, ElementId::Link(dead));
}

#[test]
fn rule_14_failures_are_reported_in_the_order_they_happened() {
    let mut c = Cluster::new();
    let core = sw(c.core_switches[1]);
    let looped = link(&mut c.b, core, core);
    let card = c.b.add_nic(
        c.nodes[0],
        RailId::new(0),
        PlaneId::new(0),
        c.pcie[0][0],
        0,
        0,
    );
    link(&mut c.b, nic(card), sw(c.leaf_switches[0][0]));
    let (rest, model) = split_model(issues(c.b));
    assert_eq!(rest, []);
    let elements: Vec<ElementId> = model.into_iter().map(|(element, _)| element).collect();
    assert_eq!(elements, [ElementId::Link(looped), ElementId::Nic(card)]);
}

// ---------------------------------------------------------------------------
// Several rules at once
// ---------------------------------------------------------------------------

#[test]
fn every_issue_is_returned_in_rule_order() {
    let mut c = Cluster::new();
    let second_root = c.b.add_domain(L::Site, None, "site-2", BTreeMap::new()); // 1
    let orphan =
        c.b.add_domain(L::Leaf, Some(NOWHERE), "orphan", BTreeMap::new()); // 2
    let misplaced = c.b.add_node(c.leaves[0]); // 4
    let stray_gpu = c.b.add_gpu(NO_NODE, spec(), c.nvlink[0], c.pcie[0][0], 0); // 5
    let wrong_nvlink =
        c.b.add_gpu(c.nodes[0], spec(), c.nvlink[1], c.pcie[0][0], 0); // 6
    let wrong_pcie =
        c.b.add_gpu(c.nodes[0], spec(), c.nvlink[0], c.pcie[1][0], 0); // 7
    let stray_nic =
        c.b.add_nic(NO_NODE, RailId::new(0), PlaneId::new(0), c.pcie[0][0], 0, 0); // 8, 12, 14
    let bare = host(&mut c.b, c.leaves[1], None, &[]); // 9, twice
    let stray_switch = c.b.add_switch(SwitchRole::Leaf, PLANE_0, NOWHERE); // 10, 12, 13
    let ghost = Endpoint::Switch(SwitchId::new(9_999));
    let dangling = link(&mut c.b, sw(c.core_switches[0]), ghost); // 11

    assert_eq!(
        issues(c.b),
        [
            Issue::InvalidRoot {
                roots: vec![c.site, second_root]
            },
            Issue::InvalidParent {
                domain: orphan,
                parent: NOWHERE
            },
            Issue::InvalidNodeDomain {
                domain: c.leaves[0],
                nodes: vec![misplaced]
            },
            Issue::GpuNodeMissing {
                gpu: stray_gpu,
                node: NO_NODE
            },
            Issue::InvalidNvlinkDomain {
                gpu: wrong_nvlink,
                nvlink_domain: c.nvlink[1]
            },
            Issue::InvalidPcieSwitch {
                gpu: wrong_pcie,
                pcie_switch: c.pcie[1][0]
            },
            Issue::InvalidNic {
                nic: stray_nic,
                node: NO_NODE,
                pcie_switch: c.pcie[0][0]
            },
            Issue::MissingNic {
                node: bare.node,
                gpu: None
            },
            Issue::MissingNic {
                node: bare.node,
                gpu: Some(bare.gpu)
            },
            Issue::SwitchDomainMissing {
                switch: stray_switch,
                domain: NOWHERE
            },
            Issue::InvalidLink {
                link: dangling,
                missing: vec![ghost],
                duplicate_of: None
            },
            Issue::Unlinked {
                endpoint: nic(stray_nic)
            },
            Issue::Unlinked {
                endpoint: sw(stray_switch)
            },
            Issue::DisconnectedLeaves {
                plane: PLANE_0,
                reference: c.leaf_switches[0][0],
                unreachable: vec![stray_switch]
            },
            Issue::Model {
                element: ElementId::Nic(stray_nic),
                error: ModelError::InvalidQuantity {
                    field: "bandwidth_mbps",
                    value: 0,
                    reason: "a NIC must have bandwidth"
                }
            },
        ]
    );
}

#[test]
fn validate_does_not_consume_or_change_the_builder() {
    let mut c = Cluster::new();
    let before = topsched_topology::validate(c.b.parts());
    assert_eq!(before, topsched_topology::validate(c.b.parts()));
    let dangling = LinkId::new(c.b.clone().build().unwrap().link_count() as u32);
    let ghost = Endpoint::Switch(SwitchId::new(9_999));
    assert_eq!(link(&mut c.b, sw(c.core_switches[0]), ghost), dangling);
    assert_eq!(topsched_topology::validate(c.b.parts()).len(), 1);
}
