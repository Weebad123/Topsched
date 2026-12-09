//! Relationship queries on a [`Topology`].
//!
//! Everything here reads indices that were computed when the topology was
//! built. Apart from [`Topology::uplinks`], which returns a new vector, no
//! query allocates.
//!
//! # The leaf-distance matrix
//!
//! Fabric distance is answered from a dense `u8` matrix with one row and
//! one column per Leaf-role switch. Entry `(a, b)` is the number of
//! switch-to-switch links on the shortest path from leaf `a` to leaf `b`,
//! found by a breadth-first search from every leaf at construction time;
//! `u8::MAX` means `b` cannot be reached from `a`. Paths longer than 254
//! links are stored as 254.
//!
//! As with the accessors in [`graph`](crate::graph), every method panics
//! when given an ID that is not from this topology.

use topsched_model::ids::{DomainId, GpuId, LinkId, SwitchId};
use topsched_model::topology::{Endpoint, TopologyLevel};

use crate::graph::{Topology, NO_ROW};

impl Topology {
    /// The domain at `level` that contains `domain`, or `domain` itself if
    /// that is its level. `None` if the path from `domain` to the root
    /// skips `level` or `level` is narrower than `domain`. Runs in O(1).
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn ancestor(&self, domain: DomainId, level: TopologyLevel) -> Option<DomainId> {
        Self::at(&self.ancestors, domain.get())[level as usize]
    }

    /// The domain at `level` that contains `gpu`. `None` if the GPU's path
    /// to the root skips `level`, and always `None` for
    /// [`TopologyLevel::Gpu`], since GPUs are not domains. Runs in O(1).
    ///
    /// # Panics
    ///
    /// Panics if `gpu` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn gpu_ancestor(&self, gpu: GpuId, level: TopologyLevel) -> Option<DomainId> {
        self.ancestor(self.gpu_at(gpu).pcie_switch, level)
    }

    /// The lowest common ancestor of `a` and `b`: the narrowest domain
    /// that contains both. A domain contains itself, so `lca(a, a)` is `a`.
    ///
    /// # Panics
    ///
    /// Panics if `a` or `b` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn lca(&self, a: DomainId, b: DomainId) -> DomainId {
        let row_a = Self::at(&self.ancestors, a.get());
        let row_b = Self::at(&self.ancestors, b.get());
        // Two domains share their ancestors from the root down to the LCA
        // and nothing below it, so the narrowest level that agrees is it.
        row_a
            .iter()
            .zip(row_b)
            .rev()
            .find_map(|(x, y)| x.filter(|_| x == y))
            .unwrap_or(self.root())
    }

    /// The level of [`lca(a, b)`](Self::lca).
    ///
    /// # Panics
    ///
    /// Panics if `a` or `b` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn lca_level(&self, a: DomainId, b: DomainId) -> TopologyLevel {
        self.domain_at(self.lca(a, b)).level()
    }

    /// Whether two GPUs are in the same NVLink domain. True for a GPU and
    /// itself.
    ///
    /// # Panics
    ///
    /// Panics if either GPU is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn same_nvlink_domain(&self, gpu_a: GpuId, gpu_b: GpuId) -> bool {
        self.gpu_at(gpu_a).nvlink_domain == self.gpu_at(gpu_b).nvlink_domain
    }

    /// The number of fabric switches on the shortest path between two GPUs.
    ///
    /// * `Some(0)` if the GPUs share an NVLink domain: traffic stays off
    ///   the fabric.
    /// * Otherwise the minimum, over every pair of one NIC of each GPU
    ///   (see [`nics_of`](Self::nics_of)) on the same plane, of one plus
    ///   the distance between the NICs' leaf switches. Two NICs under the
    ///   same leaf switch are therefore one hop apart.
    /// * `None` if no such pair is connected.
    ///
    /// A NIC's leaf switch is the Leaf-role switch on its lowest-numbered
    /// link to one. Does not allocate.
    ///
    /// # Panics
    ///
    /// Panics if either GPU is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn network_hops(&self, gpu_a: GpuId, gpu_b: GpuId) -> Option<u8> {
        if self.same_nvlink_domain(gpu_a, gpu_b) {
            return Some(0);
        }
        let nics_b = self.nics_of(gpu_b);
        let mut best: Option<u8> = None;
        for &nic_a in self.nics_of(gpu_a) {
            let row = self.nic_leaf_row[nic_a.get() as usize];
            if row == NO_ROW {
                continue;
            }
            let plane = self.nic_at(nic_a).plane();
            for &nic_b in nics_b {
                let column = self.nic_leaf_row[nic_b.get() as usize];
                if column == NO_ROW || self.nic_at(nic_b).plane() != plane {
                    continue;
                }
                let distance = self.leaf_distance[row as usize * self.leaf_count + column as usize];
                if distance != u8::MAX {
                    // Stored distances stop at 254, so this cannot overflow.
                    let hops = distance + 1;
                    best = Some(best.map_or(hops, |b| b.min(hops)));
                }
            }
        }
        best
    }

    /// The number of switch-to-switch links on the shortest path between
    /// two Leaf-role switches, straight from the leaf-distance matrix.
    /// `None` if either switch is not a leaf or there is no path.
    ///
    /// # Panics
    ///
    /// Panics if either switch is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn leaf_distance(&self, a: SwitchId, b: SwitchId) -> Option<u8> {
        let row = *Self::at(&self.leaf_row, a.get());
        let column = *Self::at(&self.leaf_row, b.get());
        if row == NO_ROW || column == NO_ROW {
            return None;
        }
        let distance = self.leaf_distance[row as usize * self.leaf_count + column as usize];
        (distance != u8::MAX).then_some(distance)
    }

    /// The links that leave `domain`: those with exactly one endpoint
    /// inside its subtree, sorted by ID.
    ///
    /// A NIC or GPU is inside if its node is; a switch is inside if the
    /// domain it serves is. Takes time proportional to the number of links
    /// in the topology.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from this topology.
    #[must_use]
    #[track_caller]
    pub fn uplinks(&self, domain: DomainId) -> Vec<LinkId> {
        let level = self.domain_at(domain).level();
        let inside = |endpoint: Endpoint| {
            let home = match endpoint {
                Endpoint::Gpu(id) => self.node_at(self.gpu_at(id).node).domain(),
                Endpoint::Nic(id) => self.node_at(self.nic_at(id).node()).domain(),
                Endpoint::Switch(id) => self.switch_at(id).domain,
            };
            self.ancestor(home, level) == Some(domain)
        };
        self.links()
            .filter(|link| inside(link.a()) != inside(link.b()))
            .map(|link| link.id())
            .collect()
    }
}
