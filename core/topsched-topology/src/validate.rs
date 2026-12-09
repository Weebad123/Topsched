//! Structural validation of an unbuilt topology.
//!
//! [`validate`] checks the rules that span elements and returns every
//! violation it finds, so a broken cluster description can be fixed in one
//! pass. A topology is built only from a description with no issues, which
//! is what lets [`Topology`](crate::graph::Topology) index without checks.
//!
//! Rule numbers below match the variants of [`ValidationIssue`]. There is
//! no rule 3.
//!
//! | Rule | Requirement |
//! | --- | --- |
//! | 1 | Exactly one root domain, at Site level. |
//! | 2 | Every other domain's parent exists and is at a strictly wider level. |
//! | 4 | Every node's domain is Node-level; every Node-level domain holds exactly one node. |
//! | 5 | Every GPU's node exists. |
//! | 6 | Every GPU's NVLink domain is NvlinkDomain-level and an ancestor of its node's domain. |
//! | 7 | Every GPU's PCIe switch is PcieSwitch-level and a child of its node's domain. |
//! | 8 | Every NIC passes the node and PCIe switch checks of rules 5 and 7. |
//! | 9 | Every node with GPUs has a NIC; every GPU has a NIC on its PCIe switch. |
//! | 10 | Every switch's domain exists. |
//! | 11 | Every link endpoint exists; no two links of one kind join the same pair. |
//! | 12 | Every NIC and every switch has a link. |
//! | 13 | Within each plane, all leaf switches reach each other over switch-to-switch links. |
//! | 14 | No `topsched-model` constructor rejected an element. |

use std::collections::{BTreeMap, BTreeSet, HashMap};

use thiserror::Error;
use topsched_model::error::ModelError;
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, LinkKind, SwitchRole, TopologyLevel};

use crate::builder::{DomainPart, TopologyParts};

/// The ID of any topology element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ElementId {
    /// A domain.
    Domain(DomainId),
    /// A node.
    Node(NodeId),
    /// A GPU.
    Gpu(GpuId),
    /// A NIC.
    Nic(NicId),
    /// A switch.
    Switch(SwitchId),
    /// A link.
    Link(LinkId),
}

/// One violated validation rule, with the IDs of the elements at fault.
///
/// There is one variant per rule; see the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ValidationIssue {
    /// Rule 1: there is not exactly one root domain at Site level.
    ///
    /// `roots` lists every domain without a parent. It is empty when there
    /// is no root, holds several IDs when there are several roots, and
    /// holds one ID when the only root is not at Site level.
    #[error("expected exactly one root domain at site level, found roots {roots:?}")]
    InvalidRoot {
        /// Every parentless domain.
        roots: Vec<DomainId>,
    },

    /// Rule 2: a domain's parent does not exist or is not at a strictly
    /// wider level.
    #[error("domain {domain}: parent {parent} is missing or not at a strictly wider level")]
    InvalidParent {
        /// The child domain.
        domain: DomainId,
        /// The parent it names.
        parent: DomainId,
    },

    /// Rule 4: a domain used by nodes is not Node-level, or a Node-level
    /// domain does not hold exactly one node.
    ///
    /// `nodes` lists every node placed in `domain`. With a Node-level
    /// domain it holds zero or several IDs; otherwise the domain is
    /// missing or at another level.
    #[error("domain {domain} must be node-level and hold exactly one node, holds {nodes:?}")]
    InvalidNodeDomain {
        /// The domain.
        domain: DomainId,
        /// The nodes placed in it.
        nodes: Vec<NodeId>,
    },

    /// Rule 5: a GPU's node does not exist.
    #[error("GPU {gpu}: node {node} does not exist")]
    GpuNodeMissing {
        /// The GPU.
        gpu: GpuId,
        /// The node it names.
        node: NodeId,
    },

    /// Rule 6: a GPU's NVLink domain is not NvlinkDomain-level or is not an
    /// ancestor of its node's domain.
    #[error(
        "GPU {gpu}: {nvlink_domain} is not an nvlink-domain-level ancestor of its node's domain"
    )]
    InvalidNvlinkDomain {
        /// The GPU.
        gpu: GpuId,
        /// The domain it names as its NVLink domain.
        nvlink_domain: DomainId,
    },

    /// Rule 7: a GPU's PCIe switch is not PcieSwitch-level or is not a
    /// child of its node's domain.
    #[error("GPU {gpu}: {pcie_switch} is not a pcie-switch-level child of its node's domain")]
    InvalidPcieSwitch {
        /// The GPU.
        gpu: GpuId,
        /// The domain it names as its PCIe switch.
        pcie_switch: DomainId,
    },

    /// Rule 8: a NIC's node does not exist, or its PCIe switch is not a
    /// PcieSwitch-level child of its node's domain.
    #[error(
        "NIC {nic}: node {node} is missing or {pcie_switch} is not a pcie-switch-level child of its domain"
    )]
    InvalidNic {
        /// The NIC.
        nic: NicId,
        /// The node it names.
        node: NodeId,
        /// The domain it names as its PCIe switch.
        pcie_switch: DomainId,
    },

    /// Rule 9: a node with GPUs has no NIC (`gpu` is `None`), or a GPU has
    /// no NIC on its PCIe switch (`gpu` is that GPU).
    #[error("node {node}: no NIC for {}", match .gpu {
        Some(gpu) => format!("the PCIe switch of GPU {gpu}"),
        None => "its GPUs".to_owned(),
    })]
    MissingNic {
        /// The node.
        node: NodeId,
        /// The GPU without a NIC on its PCIe switch, if the issue is about
        /// one GPU rather than the whole node.
        gpu: Option<GpuId>,
    },

    /// Rule 10: a switch's domain does not exist.
    #[error("switch {switch}: domain {domain} does not exist")]
    SwitchDomainMissing {
        /// The switch.
        switch: SwitchId,
        /// The domain it names.
        domain: DomainId,
    },

    /// Rule 11: a link names an endpoint that does not exist, or repeats an
    /// earlier link of the same kind between the same two endpoints.
    #[error("link {link}: missing endpoints {missing:?}, duplicate of {duplicate_of:?}")]
    InvalidLink {
        /// The link.
        link: LinkId,
        /// Its endpoints that do not exist.
        missing: Vec<Endpoint>,
        /// The earlier link it duplicates, if any.
        duplicate_of: Option<LinkId>,
    },

    /// Rule 12: a NIC or a switch has no link.
    #[error("{endpoint:?} has no link")]
    Unlinked {
        /// The NIC or switch.
        endpoint: Endpoint,
    },

    /// Rule 13: some leaf switches of one plane cannot reach each other
    /// over switch-to-switch links.
    ///
    /// Reported once per plane. `reference` is the plane's lowest-numbered
    /// leaf switch and `unreachable` lists the leaf switches of the plane
    /// that it cannot reach. Switches without a plane form a plane of
    /// their own, reported as `None`.
    #[error("plane {plane:?}: leaf switches {unreachable:?} cannot reach leaf switch {reference}")]
    DisconnectedLeaves {
        /// The plane.
        plane: Option<PlaneId>,
        /// The plane's lowest-numbered leaf switch.
        reference: SwitchId,
        /// The leaf switches it cannot reach.
        unreachable: Vec<SwitchId>,
    },

    /// Rule 14: a `topsched-model` constructor rejected an element.
    #[error("{element:?}: {error}")]
    Model {
        /// The rejected element.
        element: ElementId,
        /// Why the model rejected it.
        error: ModelError,
    },
}

/// Checks every rule and returns every issue found.
///
/// Issues are ordered by rule number, then by element ID. An empty result
/// means the description can be built. The function never panics, whatever
/// the description contains.
#[must_use]
pub fn validate(parts: &TopologyParts) -> Vec<ValidationIssue> {
    let mut checker = Checker {
        parts,
        issues: Vec::new(),
    };
    checker.root();
    checker.parents();
    checker.node_domains();
    checker.gpus();
    checker.nics();
    checker.nic_coverage();
    checker.switch_domains();
    checker.links();
    checker.linked();
    checker.plane_connectivity();
    checker.model_failures();
    checker.issues
}

struct Checker<'a> {
    parts: &'a TopologyParts,
    issues: Vec<ValidationIssue>,
}

/// Pairs each element of an arena with its numeric ID.
fn with_ids<T>(items: &[T]) -> impl Iterator<Item = (u32, &T)> {
    (0..).zip(items)
}

impl Checker<'_> {
    fn domain(&self, id: DomainId) -> Option<&DomainPart> {
        self.parts.domains.get(id.get() as usize)
    }

    fn level(&self, id: DomainId) -> Option<TopologyLevel> {
        self.domain(id).map(|d| d.level)
    }

    /// The domain of `node`, if the node exists.
    fn node_domain(&self, node: NodeId) -> Option<DomainId> {
        self.parts.nodes.get(node.get() as usize).map(|n| n.domain)
    }

    /// Whether `ancestor` is reached by following parents from `domain`.
    ///
    /// The walk is bounded, so it terminates even on a parent cycle.
    fn is_strict_ancestor(&self, ancestor: DomainId, domain: DomainId) -> bool {
        let mut current = domain;
        for _ in 0..self.parts.domains.len() {
            match self.domain(current).and_then(|d| d.parent) {
                Some(parent) if parent == ancestor => return true,
                Some(parent) => current = parent,
                None => return false,
            }
        }
        false
    }

    /// Whether `pcie_switch` is PcieSwitch-level and, when the owning node
    /// exists, a child of that node's domain.
    fn pcie_switch_ok(&self, pcie_switch: DomainId, node_domain: Option<DomainId>) -> bool {
        self.domain(pcie_switch).is_some_and(|d| {
            d.level == TopologyLevel::PcieSwitch
                && node_domain.is_none_or(|nd| d.parent == Some(nd))
        })
    }

    fn endpoint_exists(&self, endpoint: Endpoint) -> bool {
        let (index, len) = match endpoint {
            Endpoint::Gpu(id) => (id.get(), self.parts.gpus.len()),
            Endpoint::Nic(id) => (id.get(), self.parts.nics.len()),
            Endpoint::Switch(id) => (id.get(), self.parts.switches.len()),
        };
        (index as usize) < len
    }

    /// Rule 1.
    fn root(&mut self) {
        let roots: Vec<DomainId> = with_ids(&self.parts.domains)
            .filter(|(_, d)| d.parent.is_none())
            .map(|(id, _)| DomainId::new(id))
            .collect();
        let valid = matches!(roots[..], [root] if self.level(root) == Some(TopologyLevel::Site));
        if !valid {
            self.issues.push(ValidationIssue::InvalidRoot { roots });
        }
    }

    /// Rule 2.
    fn parents(&mut self) {
        for (id, domain) in with_ids(&self.parts.domains) {
            let Some(parent) = domain.parent else {
                continue;
            };
            if !self.level(parent).is_some_and(|wider| wider < domain.level) {
                self.issues.push(ValidationIssue::InvalidParent {
                    domain: DomainId::new(id),
                    parent,
                });
            }
        }
    }

    /// Rule 4.
    fn node_domains(&mut self) {
        let mut holds: BTreeMap<DomainId, Vec<NodeId>> = BTreeMap::new();
        for (id, domain) in with_ids(&self.parts.domains) {
            if domain.level == TopologyLevel::Node {
                holds.entry(DomainId::new(id)).or_default();
            }
        }
        for (id, node) in with_ids(&self.parts.nodes) {
            holds.entry(node.domain).or_default().push(NodeId::new(id));
        }
        for (domain, nodes) in holds {
            if self.level(domain) != Some(TopologyLevel::Node) || nodes.len() != 1 {
                self.issues
                    .push(ValidationIssue::InvalidNodeDomain { domain, nodes });
            }
        }
    }

    /// Rules 5, 6 and 7.
    fn gpus(&mut self) {
        let mut missing_node = Vec::new();
        let mut bad_nvlink = Vec::new();
        let mut bad_pcie = Vec::new();
        for gpu in &self.parts.gpus {
            let node_domain = self.node_domain(gpu.node);
            if node_domain.is_none() {
                missing_node.push(ValidationIssue::GpuNodeMissing {
                    gpu: gpu.id,
                    node: gpu.node,
                });
            }
            // Without a node only the level half of rules 6 and 7 can be
            // judged; the missing node is already reported.
            let nvlink_ok = self.level(gpu.nvlink_domain) == Some(TopologyLevel::NvlinkDomain)
                && node_domain.is_none_or(|nd| self.is_strict_ancestor(gpu.nvlink_domain, nd));
            if !nvlink_ok {
                bad_nvlink.push(ValidationIssue::InvalidNvlinkDomain {
                    gpu: gpu.id,
                    nvlink_domain: gpu.nvlink_domain,
                });
            }
            if !self.pcie_switch_ok(gpu.pcie_switch, node_domain) {
                bad_pcie.push(ValidationIssue::InvalidPcieSwitch {
                    gpu: gpu.id,
                    pcie_switch: gpu.pcie_switch,
                });
            }
        }
        self.issues.extend(missing_node);
        self.issues.extend(bad_nvlink);
        self.issues.extend(bad_pcie);
    }

    /// Rule 8.
    fn nics(&mut self) {
        for (id, nic) in with_ids(&self.parts.nics) {
            let node_domain = self.node_domain(nic.node);
            if node_domain.is_none() || !self.pcie_switch_ok(nic.pcie_switch, node_domain) {
                self.issues.push(ValidationIssue::InvalidNic {
                    nic: NicId::new(id),
                    node: nic.node,
                    pcie_switch: nic.pcie_switch,
                });
            }
        }
    }

    /// Rule 9.
    fn nic_coverage(&mut self) {
        let served: BTreeSet<DomainId> = self.parts.nics.iter().map(|n| n.pcie_switch).collect();
        for (id, node) in with_ids(&self.parts.nodes) {
            let node_id = NodeId::new(id);
            if !node.gpus.is_empty() && node.nics.is_empty() {
                self.issues.push(ValidationIssue::MissingNic {
                    node: node_id,
                    gpu: None,
                });
            }
            for &gpu in &node.gpus {
                let Some(gpu_part) = self.parts.gpus.get(gpu.get() as usize) else {
                    continue;
                };
                if !served.contains(&gpu_part.pcie_switch) {
                    self.issues.push(ValidationIssue::MissingNic {
                        node: node_id,
                        gpu: Some(gpu),
                    });
                }
            }
        }
    }

    /// Rule 10.
    fn switch_domains(&mut self) {
        for switch in &self.parts.switches {
            if self.domain(switch.domain).is_none() {
                self.issues.push(ValidationIssue::SwitchDomainMissing {
                    switch: switch.id,
                    domain: switch.domain,
                });
            }
        }
    }

    /// Rule 11.
    fn links(&mut self) {
        let mut first: HashMap<(LinkKind, Endpoint, Endpoint), LinkId> = HashMap::new();
        for (id, link) in with_ids(&self.parts.links) {
            let id = LinkId::new(id);
            let missing: Vec<Endpoint> = [link.a, link.b]
                .into_iter()
                .filter(|&e| !self.endpoint_exists(e))
                .collect();
            let pair = (link.kind, link.a.min(link.b), link.a.max(link.b));
            let duplicate_of = match first.get(&pair) {
                Some(&earlier) => Some(earlier),
                None => {
                    first.insert(pair, id);
                    None
                }
            };
            if !missing.is_empty() || duplicate_of.is_some() {
                self.issues.push(ValidationIssue::InvalidLink {
                    link: id,
                    missing,
                    duplicate_of,
                });
            }
        }
    }

    /// Rule 12.
    fn linked(&mut self) {
        let mut nic_linked = vec![false; self.parts.nics.len()];
        let mut switch_linked = vec![false; self.parts.switches.len()];
        for link in &self.parts.links {
            for endpoint in [link.a, link.b] {
                let slot = match endpoint {
                    Endpoint::Gpu(_) => None,
                    Endpoint::Nic(id) => nic_linked.get_mut(id.get() as usize),
                    Endpoint::Switch(id) => switch_linked.get_mut(id.get() as usize),
                };
                if let Some(slot) = slot {
                    *slot = true;
                }
            }
        }
        let nics = with_ids(&nic_linked).map(|(id, &on)| (Endpoint::Nic(NicId::new(id)), on));
        let switches =
            with_ids(&switch_linked).map(|(id, &on)| (Endpoint::Switch(SwitchId::new(id)), on));
        for (endpoint, linked) in nics.chain(switches) {
            if !linked {
                self.issues.push(ValidationIssue::Unlinked { endpoint });
            }
        }
    }

    /// Rule 13.
    fn plane_connectivity(&mut self) {
        // Union-find over the switches, joined by switch-to-switch links.
        let mut group: Vec<usize> = (0..self.parts.switches.len()).collect();
        fn find(group: &mut [usize], mut x: usize) -> usize {
            while group[x] != x {
                group[x] = group[group[x]];
                x = group[x];
            }
            x
        }
        for link in &self.parts.links {
            if let (Endpoint::Switch(a), Endpoint::Switch(b)) = (link.a, link.b) {
                let (a, b) = (a.get() as usize, b.get() as usize);
                if a < group.len() && b < group.len() {
                    let (a, b) = (find(&mut group, a), find(&mut group, b));
                    group[a] = b;
                }
            }
        }

        let mut leaves: BTreeMap<Option<PlaneId>, Vec<SwitchId>> = BTreeMap::new();
        for switch in &self.parts.switches {
            if switch.role == SwitchRole::Leaf {
                leaves.entry(switch.plane).or_default().push(switch.id);
            }
        }
        for (plane, leaves) in leaves {
            let reference = leaves[0];
            let home = find(&mut group, reference.get() as usize);
            let unreachable: Vec<SwitchId> = leaves
                .into_iter()
                .filter(|leaf| find(&mut group, leaf.get() as usize) != home)
                .collect();
            if !unreachable.is_empty() {
                self.issues.push(ValidationIssue::DisconnectedLeaves {
                    plane,
                    reference,
                    unreachable,
                });
            }
        }
    }

    /// Rule 14.
    fn model_failures(&mut self) {
        let failures = self.parts.model_failures.iter().cloned();
        self.issues
            .extend(failures.map(|(element, error)| ValidationIssue::Model { element, error }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::TopologyBuilder;

    fn domain(level: TopologyLevel, parent: Option<u32>) -> DomainPart {
        DomainPart {
            level,
            parent: parent.map(DomainId::new),
            name: String::new(),
            labels: BTreeMap::new(),
        }
    }

    #[test]
    fn empty_description_has_no_root_and_nothing_else() {
        assert_eq!(
            validate(&TopologyParts::default()),
            [ValidationIssue::InvalidRoot { roots: vec![] }]
        );
    }

    #[test]
    fn ancestor_walk_terminates_on_a_parent_cycle() {
        // 1 and 2 are each other's parent; 0 is a proper root.
        let parts = TopologyParts {
            domains: vec![
                domain(TopologyLevel::Site, None),
                domain(TopologyLevel::Leaf, Some(2)),
                domain(TopologyLevel::Leaf, Some(1)),
            ],
            ..TopologyParts::default()
        };
        let checker = Checker {
            parts: &parts,
            issues: Vec::new(),
        };
        assert!(checker.is_strict_ancestor(DomainId::new(1), DomainId::new(2)));
        assert!(checker.is_strict_ancestor(DomainId::new(1), DomainId::new(1)));
        assert!(!checker.is_strict_ancestor(DomainId::new(0), DomainId::new(1)));
        // The cycle is reported by rule 2 on both members.
        assert_eq!(
            validate(&parts),
            [
                ValidationIssue::InvalidParent {
                    domain: DomainId::new(1),
                    parent: DomainId::new(2),
                },
                ValidationIssue::InvalidParent {
                    domain: DomainId::new(2),
                    parent: DomainId::new(1),
                },
            ]
        );
    }

    #[test]
    fn a_domain_is_not_its_own_strict_ancestor() {
        let parts = TopologyParts {
            domains: vec![
                domain(TopologyLevel::Site, None),
                domain(TopologyLevel::Leaf, Some(0)),
            ],
            ..TopologyParts::default()
        };
        let checker = Checker {
            parts: &parts,
            issues: Vec::new(),
        };
        assert!(checker.is_strict_ancestor(DomainId::new(0), DomainId::new(1)));
        assert!(!checker.is_strict_ancestor(DomainId::new(1), DomainId::new(1)));
        assert!(!checker.is_strict_ancestor(DomainId::new(1), DomainId::new(0)));
        assert!(!checker.is_strict_ancestor(DomainId::new(0), DomainId::new(99)));
    }

    #[test]
    fn issues_are_ordered_by_rule() {
        let mut b = TopologyBuilder::new();
        // No root (1), a switch in a missing domain (10), and a link that
        // names a missing switch (11) and has no bandwidth (14).
        let switch = b.add_switch(SwitchRole::Leaf, None, DomainId::new(7));
        b.add_link(
            Endpoint::Switch(switch),
            Endpoint::Switch(SwitchId::new(9)),
            LinkKind::Ethernet,
            0,
            10_000,
        );
        let rules: Vec<u8> = validate(b.parts())
            .iter()
            .map(|issue| match issue {
                ValidationIssue::InvalidRoot { .. } => 1,
                ValidationIssue::SwitchDomainMissing { .. } => 10,
                ValidationIssue::InvalidLink { .. } => 11,
                ValidationIssue::Model { .. } => 14,
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(rules, [1, 10, 11, 14]);
    }

    #[test]
    fn issue_messages_name_the_elements() {
        let cases = [
            (
                ValidationIssue::InvalidRoot { roots: vec![] },
                "expected exactly one root domain at site level, found roots []",
            ),
            (
                ValidationIssue::MissingNic {
                    node: NodeId::new(2),
                    gpu: None,
                },
                "node 2: no NIC for its GPUs",
            ),
            (
                ValidationIssue::MissingNic {
                    node: NodeId::new(2),
                    gpu: Some(GpuId::new(5)),
                },
                "node 2: no NIC for the PCIe switch of GPU 5",
            ),
            (
                ValidationIssue::Unlinked {
                    endpoint: Endpoint::Nic(NicId::new(3)),
                },
                "Nic(NicId(3)) has no link",
            ),
        ];
        for (issue, expected) in cases {
            assert_eq!(issue.to_string(), expected);
        }
    }
}
