//! The immutable topology graph.
//!
//! A [`Topology`] owns every element of a cluster in arenas indexed by the
//! numeric value of the element's ID, plus the indices the scheduler
//! queries on its hot path. All indices are computed once, when the
//! topology is built; nothing is mutated afterwards.
//!
//! # IDs from another topology
//!
//! Element lookups such as [`Topology::gpu`] return `None` for an ID this
//! topology does not hold. Every other accessor takes IDs that must come
//! from this topology and panics on one that is out of range.

use std::collections::VecDeque;

use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, SwitchId};
use topsched_model::topology::{
    Domain, Endpoint, Gpu, Link, Nic, Node, Switch, SwitchRole, TopologyLevel,
};

/// The number of topology levels.
pub(crate) const LEVELS: usize = TopologyLevel::ALL.len();

/// Marks a switch or NIC that has no row in the leaf-distance matrix.
pub(crate) const NO_ROW: u32 = u32::MAX;

/// The largest finite distance the leaf-distance matrix stores. Longer
/// paths are clamped to it, keeping `u8::MAX` free to mean "unreachable".
pub(crate) const MAX_LEAF_DISTANCE: u8 = u8::MAX - 1;

/// Rows of variable length stored back to back: row `i` is
/// `items[offsets[i]..offsets[i + 1]]`.
#[derive(Clone, Debug)]
pub(crate) struct Rows<T> {
    offsets: Vec<usize>,
    items: Vec<T>,
}

impl<T> Rows<T> {
    fn new(rows: Vec<Vec<T>>) -> Self {
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut items = Vec::with_capacity(rows.iter().map(Vec::len).sum());
        offsets.push(0);
        for row in rows {
            items.extend(row);
            offsets.push(items.len());
        }
        Self { offsets, items }
    }

    /// Row `index`. Panics if there is no such row.
    #[track_caller]
    pub(crate) fn row(&self, index: u32) -> &[T] {
        let index = index as usize;
        match (self.offsets.get(index), self.offsets.get(index + 1)) {
            (Some(&start), Some(&end)) => &self.items[start..end],
            _ => panic!("ID {index} does not belong to this topology"),
        }
    }
}

/// An immutable, validated cluster topology with precomputed indices.
///
/// Built by [`TopologyBuilder`](crate::builder::TopologyBuilder). See the
/// [module documentation](self) for how accessors treat foreign IDs.
#[derive(Clone, Debug)]
pub struct Topology {
    domains: Vec<Domain>,
    nodes: Vec<Node>,
    gpus: Vec<Gpu>,
    nics: Vec<Nic>,
    switches: Vec<Switch>,
    links: Vec<Link>,

    root: DomainId,
    /// Per domain: its direct children, sorted.
    children: Rows<DomainId>,
    /// Per domain: every GPU in its subtree, sorted.
    subtree_gpus: Rows<GpuId>,
    /// Per domain: every node in its subtree, sorted.
    subtree_nodes: Rows<NodeId>,
    /// Per level: the domains at that level, sorted.
    by_level: [Vec<DomainId>; LEVELS],
    gpu_links: Rows<LinkId>,
    nic_links: Rows<LinkId>,
    switch_links: Rows<LinkId>,
    /// Per GPU: the NICs on its PCIe switch, sorted by plane then ID.
    gpu_nics: Rows<NicId>,
    /// Per domain: itself or its ancestor at each level.
    pub(crate) ancestors: Vec<[Option<DomainId>; LEVELS]>,

    /// Per switch: its row in the leaf-distance matrix, or [`NO_ROW`].
    pub(crate) leaf_row: Vec<u32>,
    /// Per NIC: the matrix row of its leaf switch, or [`NO_ROW`].
    pub(crate) nic_leaf_row: Vec<u32>,
    /// The matrix's side length: the number of Leaf-role switches.
    pub(crate) leaf_count: usize,
    /// `leaf_count * leaf_count` distances; `u8::MAX` means unreachable.
    pub(crate) leaf_distance: Vec<u8>,
}

impl Topology {
    /// Assembles a topology and computes every index.
    ///
    /// The arguments must have passed [`validate`](crate::validate::validate):
    /// each vector is indexed by ID and every cross-reference resolves.
    /// Called only by the builder.
    pub(crate) fn from_parts(
        domains: Vec<Domain>,
        nodes: Vec<Node>,
        gpus: Vec<Gpu>,
        nics: Vec<Nic>,
        switches: Vec<Switch>,
        links: Vec<Link>,
    ) -> Self {
        // Domains by level, then the ancestor table widest level first, so
        // a parent's row is complete before its children copy it.
        let mut by_level: [Vec<DomainId>; LEVELS] = Default::default();
        for domain in &domains {
            by_level[domain.level() as usize].push(domain.id());
        }
        let mut ancestors = vec![[None; LEVELS]; domains.len()];
        for id in by_level.iter().flatten() {
            let domain = &domains[id.get() as usize];
            let mut row = match domain.parent() {
                Some(parent) => ancestors[parent.get() as usize],
                None => [None; LEVELS],
            };
            row[domain.level() as usize] = Some(domain.id());
            ancestors[id.get() as usize] = row;
        }
        let root = by_level[TopologyLevel::Site as usize][0];

        let mut children = vec![Vec::new(); domains.len()];
        for domain in &domains {
            if let Some(parent) = domain.parent() {
                children[parent.get() as usize].push(domain.id());
            }
        }

        // Visiting elements in ID order leaves every subtree list sorted.
        let mut subtree_nodes = vec![Vec::new(); domains.len()];
        for node in &nodes {
            for holder in ancestors[node.domain().get() as usize].iter().flatten() {
                subtree_nodes[holder.get() as usize].push(node.id());
            }
        }
        let mut subtree_gpus = vec![Vec::new(); domains.len()];
        for gpu in &gpus {
            for holder in ancestors[gpu.pcie_switch.get() as usize].iter().flatten() {
                subtree_gpus[holder.get() as usize].push(gpu.id);
            }
        }

        let mut gpu_links = vec![Vec::new(); gpus.len()];
        let mut nic_links = vec![Vec::new(); nics.len()];
        let mut switch_links = vec![Vec::new(); switches.len()];
        let mut neighbours = vec![Vec::new(); switches.len()];
        for link in &links {
            for endpoint in [link.a(), link.b()] {
                match endpoint {
                    Endpoint::Gpu(id) => gpu_links[id.get() as usize].push(link.id()),
                    Endpoint::Nic(id) => nic_links[id.get() as usize].push(link.id()),
                    Endpoint::Switch(id) => switch_links[id.get() as usize].push(link.id()),
                }
            }
            if let (Endpoint::Switch(a), Endpoint::Switch(b)) = (link.a(), link.b()) {
                neighbours[a.get() as usize].push(b.get());
                neighbours[b.get() as usize].push(a.get());
            }
        }

        let gpu_nics = gpus
            .iter()
            .map(|gpu| {
                let mut on_switch: Vec<NicId> = nodes[gpu.node.get() as usize]
                    .nics()
                    .iter()
                    .copied()
                    .filter(|nic| nics[nic.get() as usize].pcie_switch() == gpu.pcie_switch)
                    .collect();
                on_switch.sort_by_key(|&nic| (nics[nic.get() as usize].plane(), nic));
                on_switch
            })
            .collect();

        let mut leaf_row = vec![NO_ROW; switches.len()];
        let mut leaf_count = 0;
        for switch in &switches {
            if switch.role == SwitchRole::Leaf {
                leaf_row[switch.id.get() as usize] = leaf_count;
                leaf_count += 1;
            }
        }
        let leaf_count = leaf_count as usize;
        let leaf_distance = leaf_distances(&neighbours, &leaf_row, leaf_count);

        // A NIC's leaf switch is the Leaf-role switch on its lowest-numbered
        // link to one.
        let nic_leaf_row = nic_links
            .iter()
            .map(|of_nic: &Vec<LinkId>| {
                of_nic
                    .iter()
                    .flat_map(|link| {
                        let link = &links[link.get() as usize];
                        [link.a(), link.b()]
                    })
                    .find_map(|endpoint| match endpoint {
                        Endpoint::Switch(id) => {
                            Some(leaf_row[id.get() as usize]).filter(|&row| row != NO_ROW)
                        }
                        _ => None,
                    })
                    .unwrap_or(NO_ROW)
            })
            .collect();

        Self {
            root,
            children: Rows::new(children),
            subtree_gpus: Rows::new(subtree_gpus),
            subtree_nodes: Rows::new(subtree_nodes),
            by_level,
            gpu_links: Rows::new(gpu_links),
            nic_links: Rows::new(nic_links),
            switch_links: Rows::new(switch_links),
            gpu_nics: Rows::new(gpu_nics),
            ancestors,
            leaf_row,
            nic_leaf_row,
            leaf_count,
            leaf_distance,
            domains,
            nodes,
            gpus,
            nics,
            switches,
            links,
        }
    }

    /// The domain with this ID, if the topology has one.
    #[must_use]
    pub fn domain(&self, id: DomainId) -> Option<&Domain> {
        self.domains.get(id.get() as usize)
    }

    /// The node with this ID, if the topology has one.
    #[must_use]
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id.get() as usize)
    }

    /// The GPU with this ID, if the topology has one.
    #[must_use]
    pub fn gpu(&self, id: GpuId) -> Option<&Gpu> {
        self.gpus.get(id.get() as usize)
    }

    /// The NIC with this ID, if the topology has one.
    #[must_use]
    pub fn nic(&self, id: NicId) -> Option<&Nic> {
        self.nics.get(id.get() as usize)
    }

    /// The switch with this ID, if the topology has one.
    #[must_use]
    pub fn switch(&self, id: SwitchId) -> Option<&Switch> {
        self.switches.get(id.get() as usize)
    }

    /// The link with this ID, if the topology has one.
    #[must_use]
    pub fn link(&self, id: LinkId) -> Option<&Link> {
        self.links.get(id.get() as usize)
    }

    /// Every domain, in ID order.
    pub fn domains(&self) -> std::slice::Iter<'_, Domain> {
        self.domains.iter()
    }

    /// Every node, in ID order.
    pub fn nodes(&self) -> std::slice::Iter<'_, Node> {
        self.nodes.iter()
    }

    /// Every GPU, in ID order.
    pub fn gpus(&self) -> std::slice::Iter<'_, Gpu> {
        self.gpus.iter()
    }

    /// Every NIC, in ID order.
    pub fn nics(&self) -> std::slice::Iter<'_, Nic> {
        self.nics.iter()
    }

    /// Every switch, in ID order.
    pub fn switches(&self) -> std::slice::Iter<'_, Switch> {
        self.switches.iter()
    }

    /// Every link, in ID order.
    pub fn links(&self) -> std::slice::Iter<'_, Link> {
        self.links.iter()
    }

    /// The number of domains.
    #[must_use]
    pub fn domain_count(&self) -> usize {
        self.domains.len()
    }

    /// The number of nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// The number of GPUs.
    #[must_use]
    pub fn gpu_count(&self) -> usize {
        self.gpus.len()
    }

    /// The number of NICs.
    #[must_use]
    pub fn nic_count(&self) -> usize {
        self.nics.len()
    }

    /// The number of switches.
    #[must_use]
    pub fn switch_count(&self) -> usize {
        self.switches.len()
    }

    /// The number of links.
    #[must_use]
    pub fn link_count(&self) -> usize {
        self.links.len()
    }

    /// The Site-level domain at the top of the tree.
    #[must_use]
    pub fn root(&self) -> DomainId {
        self.root
    }

    /// The direct children of `domain`, sorted by ID.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn children(&self, domain: DomainId) -> &[DomainId] {
        self.children.row(domain.get())
    }

    /// Every GPU in the subtree of `domain`, sorted by ID.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn gpus_in(&self, domain: DomainId) -> &[GpuId] {
        self.subtree_gpus.row(domain.get())
    }

    /// Every node in the subtree of `domain`, sorted by ID.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn nodes_in(&self, domain: DomainId) -> &[NodeId] {
        self.subtree_nodes.row(domain.get())
    }

    /// The domains at `level`, sorted by ID.
    #[must_use]
    pub fn domains_at(&self, level: TopologyLevel) -> &[DomainId] {
        &self.by_level[level as usize]
    }

    /// The links that touch `endpoint`, sorted by ID.
    ///
    /// # Panics
    ///
    /// Panics if `endpoint` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn links_of(&self, endpoint: Endpoint) -> &[LinkId] {
        match endpoint {
            Endpoint::Gpu(id) => self.gpu_links.row(id.get()),
            Endpoint::Nic(id) => self.nic_links.row(id.get()),
            Endpoint::Switch(id) => self.switch_links.row(id.get()),
        }
    }

    /// The NICs on the same PCIe switch as `gpu`, sorted by plane and then
    /// by ID. Never empty.
    ///
    /// # Panics
    ///
    /// Panics if `gpu` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn nics_of(&self, gpu: GpuId) -> &[NicId] {
        self.gpu_nics.row(gpu.get())
    }

    /// The element at `index` of `arena`. Panics on a foreign ID.
    #[track_caller]
    pub(crate) fn at<T>(arena: &[T], index: u32) -> &T {
        match arena.get(index as usize) {
            Some(element) => element,
            None => panic!("ID {index} does not belong to this topology"),
        }
    }

    /// The domain `id`. Panics on a foreign ID.
    #[track_caller]
    pub(crate) fn domain_at(&self, id: DomainId) -> &Domain {
        Self::at(&self.domains, id.get())
    }

    /// The node `id`. Panics on a foreign ID.
    #[track_caller]
    pub(crate) fn node_at(&self, id: NodeId) -> &Node {
        Self::at(&self.nodes, id.get())
    }

    /// The GPU `id`. Panics on a foreign ID.
    #[track_caller]
    pub(crate) fn gpu_at(&self, id: GpuId) -> &Gpu {
        Self::at(&self.gpus, id.get())
    }

    /// The NIC `id`. Panics on a foreign ID.
    #[track_caller]
    pub(crate) fn nic_at(&self, id: NicId) -> &Nic {
        Self::at(&self.nics, id.get())
    }

    /// The switch `id`. Panics on a foreign ID.
    #[track_caller]
    pub(crate) fn switch_at(&self, id: SwitchId) -> &Switch {
        Self::at(&self.switches, id.get())
    }
}

/// Builds the leaf-distance matrix: a breadth-first search from every
/// Leaf-role switch over the switch-to-switch adjacency `neighbours`.
fn leaf_distances(neighbours: &[Vec<u32>], leaf_row: &[u32], leaf_count: usize) -> Vec<u8> {
    let mut matrix = vec![u8::MAX; leaf_count * leaf_count];
    let mut depth = vec![u32::MAX; neighbours.len()];
    let mut queue = VecDeque::new();
    for (source, &row) in leaf_row.iter().enumerate() {
        if row == NO_ROW {
            continue;
        }
        depth.fill(u32::MAX);
        depth[source] = 0;
        queue.push_back(source);
        while let Some(switch) = queue.pop_front() {
            let column = leaf_row[switch];
            if column != NO_ROW {
                let clamped = depth[switch].min(u32::from(MAX_LEAF_DISTANCE)) as u8;
                matrix[row as usize * leaf_count + column as usize] = clamped;
            }
            for &next in &neighbours[switch] {
                let next = next as usize;
                if depth[next] == u32::MAX {
                    depth[next] = depth[switch] + 1;
                    queue.push_back(next);
                }
            }
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_keep_their_boundaries() {
        let rows = Rows::new(vec![vec![1, 2], vec![], vec![3]]);
        assert_eq!(rows.row(0), [1, 2]);
        assert_eq!(rows.row(1), [0; 0]);
        assert_eq!(rows.row(2), [3]);
        assert_eq!(Rows::<u8>::new(vec![]).offsets, [0]);
    }

    #[test]
    #[should_panic(expected = "ID 3 does not belong to this topology")]
    fn rows_reject_a_foreign_index() {
        let rows = Rows::new(vec![vec![1, 2], vec![], vec![3]]);
        let _ = rows.row(3);
    }

    #[test]
    #[should_panic(expected = "does not belong to this topology")]
    fn rows_reject_the_largest_index() {
        // `index + 1` must not be what decides this.
        let rows = Rows::new(vec![vec![1]]);
        let _ = rows.row(u32::MAX);
    }

    /// Switches 0, 2 and 4 are leaves on a path 0 - 1 - 2; 3 is a spine
    /// joined to nothing and 4 is an isolated leaf.
    #[test]
    fn leaf_distances_follow_shortest_paths() {
        let neighbours = vec![vec![1], vec![0, 2], vec![1], vec![], vec![]];
        let leaf_row = [0, NO_ROW, 1, NO_ROW, 2];
        let matrix = leaf_distances(&neighbours, &leaf_row, 3);
        #[rustfmt::skip]
        assert_eq!(matrix, [
            0,   2,   255,
            2,   0,   255,
            255, 255, 0,
        ]);
    }

    #[test]
    fn leaf_distances_clamp_very_long_paths() {
        // A chain of 300 switches with a leaf at each end.
        let last = 299_u32;
        let neighbours: Vec<Vec<u32>> = (0..=last)
            .map(|i| {
                let mut near = Vec::new();
                if i > 0 {
                    near.push(i - 1);
                }
                if i < last {
                    near.push(i + 1);
                }
                near
            })
            .collect();
        let mut leaf_row = vec![NO_ROW; neighbours.len()];
        leaf_row[0] = 0;
        leaf_row[last as usize] = 1;
        let matrix = leaf_distances(&neighbours, &leaf_row, 2);
        assert_eq!(matrix, [0, MAX_LEAF_DISTANCE, MAX_LEAF_DISTANCE, 0]);
    }
}
