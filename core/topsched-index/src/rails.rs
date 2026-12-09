//! Free GPUs per domain, plane and rail.
//!
//! A rail-aligned placement needs, on every rail it uses, a free GPU with
//! a working NIC on that rail. A [`RailIndex`] keeps, for every domain and
//! every (plane, rail) present in it, the number of GPUs in the domain's
//! subtree that
//!
//! * no allocation holds,
//! * are not Excluded, and
//! * have a non-Excluded NIC on that plane and rail.
//!
//! A GPU's NICs are those on its PCIe switch
//! ([`Topology::nics_of`]). A (plane, rail) is present in a domain if some
//! GPU in its subtree has a NIC on it, whatever the NIC's health.
//!
//! # Layout
//!
//! The counts live in one flat vector. Each domain owns a fixed run of
//! slots, one per (plane, rail) present in it, sorted by plane and then by
//! rail; a small directory per domain says where each plane's rails start
//! and end. The layout is computed once from the topology and never
//! changes, so an update is a pair of binary searches and an increment at
//! each of a GPU's ancestor levels.

use std::collections::BTreeSet;

use topsched_model::health::Placeability;
use topsched_model::ids::{DomainId, GpuId, PlaneId, RailId};
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::capacity::CapacityIndex;
use crate::health_view::{Changed, HealthView};
use crate::Rows;

/// One plane's run of slots within a domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlaneSpan {
    plane: PlaneId,
    /// The first slot, in `rails` and `counts`.
    start: u32,
    /// One past the last slot.
    end: u32,
}

/// Free GPUs per domain, plane and rail.
///
/// See the [module documentation](self) for what is counted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RailIndex {
    /// Per domain: the planes present in it, sorted, each with its slots.
    spans: Rows<PlaneSpan>,
    /// Per slot: its rail. Sorted within each span.
    rails: Vec<RailId>,
    /// Per slot: the count.
    counts: Vec<u32>,
    /// Per GPU: the distinct (plane, rail) pairs of its NICs, sorted.
    gpu_keys: Rows<(PlaneId, RailId)>,
    /// Per entry of `gpu_keys`: whether the GPU is counted on that pair.
    counted: Vec<bool>,
}

impl RailIndex {
    /// Builds the index for `topology` from the current health and
    /// occupancy.
    ///
    /// # Panics
    ///
    /// Panics if `health` or `capacity` was not built for `topology`.
    #[must_use]
    pub fn new(topology: &Topology, health: &HealthView, capacity: &CapacityIndex) -> Self {
        let mut domain_keys = vec![BTreeSet::new(); topology.domain_count()];
        let mut gpu_keys = Vec::with_capacity(topology.gpu_count());
        for gpu in topology.gpus() {
            let mut keys: Vec<(PlaneId, RailId)> = topology
                .nics_of(gpu.id)
                .iter()
                .map(|&nic| {
                    let nic = topology.nic(nic).expect("the NIC is from this topology");
                    (nic.plane(), nic.rail())
                })
                .collect();
            keys.sort_unstable();
            keys.dedup();
            for level in TopologyLevel::ALL {
                if let Some(domain) = topology.gpu_ancestor(gpu.id, level) {
                    domain_keys[domain.get() as usize].extend(keys.iter().copied());
                }
            }
            gpu_keys.push(keys);
        }

        let mut rails = Vec::new();
        let mut spans = Vec::with_capacity(domain_keys.len());
        for keys in domain_keys {
            let mut of_domain: Vec<PlaneSpan> = Vec::new();
            for (plane, rail) in keys {
                let slot = u32::try_from(rails.len()).expect("fewer than 2^32 rail slots");
                rails.push(rail);
                match of_domain.last_mut() {
                    Some(span) if span.plane == plane => span.end = slot + 1,
                    _ => of_domain.push(PlaneSpan {
                        plane,
                        start: slot,
                        end: slot + 1,
                    }),
                }
            }
            spans.push(of_domain);
        }

        let gpu_keys = Rows::new(gpu_keys);
        let mut index = Self {
            spans: Rows::new(spans),
            counts: vec![0; rails.len()],
            rails,
            counted: vec![false; gpu_keys.items().len()],
            gpu_keys,
        };
        for gpu in topology.gpus() {
            index.on_gpu_changed(topology, health, capacity, gpu.id);
        }
        index
    }

    /// Recounts one GPU after its occupancy changed. `capacity` must
    /// already hold the new occupancy.
    ///
    /// # Panics
    ///
    /// Panics if `gpu` is not from `topology`.
    pub fn on_gpu_changed(
        &mut self,
        topology: &Topology,
        health: &HealthView,
        capacity: &CapacityIndex,
        gpu: GpuId,
    ) {
        let usable =
            capacity.occupancy(gpu).is_free() && health.gpu(gpu).0 != Placeability::Excluded;
        let nics = topology.nics_of(gpu);
        for entry in self.gpu_keys.range(gpu.get()) {
            let (plane, rail) = self.gpu_keys.items()[entry];
            let now = usable
                && nics.iter().any(|&id| {
                    let nic = topology.nic(id).expect("the NIC is from this topology");
                    nic.plane() == plane
                        && nic.rail() == rail
                        && health.nic(id).0 != Placeability::Excluded
                });
            if now == self.counted[entry] {
                continue;
            }
            self.counted[entry] = now;
            for level in TopologyLevel::ALL {
                let Some(domain) = topology.gpu_ancestor(gpu, level) else {
                    continue;
                };
                let slot = self
                    .slot(domain, plane, rail)
                    .expect("a GPU's rails are present in every domain holding it");
                if now {
                    self.counts[slot] += 1;
                } else {
                    self.counts[slot] -= 1;
                }
            }
        }
    }

    /// Recounts every GPU that `changed` can affect: the GPUs it lists and
    /// the GPUs behind the NICs it lists.
    ///
    /// # Panics
    ///
    /// Panics if `changed` names a GPU or NIC that is not from `topology`.
    pub fn on_health_changed(
        &mut self,
        topology: &Topology,
        health: &HealthView,
        capacity: &CapacityIndex,
        changed: &Changed,
    ) {
        let mut gpus = changed.gpus().to_vec();
        for &nic in changed.nics() {
            let nic = topology
                .nic(nic)
                .unwrap_or_else(|| panic!("ID {nic} does not belong to this topology"));
            // The GPUs a NIC serves are those on its PCIe switch.
            gpus.extend_from_slice(topology.gpus_in(nic.pcie_switch()));
        }
        gpus.sort_unstable();
        gpus.dedup();
        for gpu in gpus {
            self.on_gpu_changed(topology, health, capacity, gpu);
        }
    }

    /// The free, non-Excluded GPUs in `domain` with a non-Excluded NIC on
    /// `plane` and `rail`. Zero if that rail is not present in the domain.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the index's topology.
    #[must_use]
    #[track_caller]
    pub fn free_on_rail(&self, domain: DomainId, plane: PlaneId, rail: RailId) -> u32 {
        self.slot(domain, plane, rail)
            .map_or(0, |slot| self.counts[slot])
    }

    /// The smallest [`free_on_rail`](Self::free_on_rail) over the rails of
    /// `plane` present in `domain`: how many GPUs a placement can take on
    /// every one of those rails at once. Zero if the plane has no rail in
    /// the domain.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the index's topology.
    #[must_use]
    #[track_caller]
    pub fn min_rail_free(&self, domain: DomainId, plane: PlaneId) -> u32 {
        self.span(domain, plane)
            .and_then(|span| {
                self.counts[span.start as usize..span.end as usize]
                    .iter()
                    .copied()
                    .min()
            })
            .unwrap_or(0)
    }

    /// The rails of `plane` present in `domain`, sorted. Empty if there
    /// are none.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the index's topology.
    #[must_use]
    #[track_caller]
    pub fn rails_in(&self, domain: DomainId, plane: PlaneId) -> &[RailId] {
        match self.span(domain, plane) {
            Some(span) => &self.rails[span.start as usize..span.end as usize],
            None => &[],
        }
    }

    /// The planes with a rail present in `domain`, sorted.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the index's topology.
    #[track_caller]
    pub fn planes_in(&self, domain: DomainId) -> impl Iterator<Item = PlaneId> + '_ {
        self.spans.row(domain.get()).iter().map(|span| span.plane)
    }

    #[track_caller]
    fn span(&self, domain: DomainId, plane: PlaneId) -> Option<PlaneSpan> {
        let spans = self.spans.row(domain.get());
        let found = spans.binary_search_by_key(&plane, |span| span.plane).ok()?;
        Some(spans[found])
    }

    #[track_caller]
    fn slot(&self, domain: DomainId, plane: PlaneId, rail: RailId) -> Option<usize> {
        let span = self.span(domain, plane)?;
        let (start, end) = (span.start as usize, span.end as usize);
        let found = self.rails[start..end].binary_search(&rail).ok()?;
        Some(start + found)
    }
}
