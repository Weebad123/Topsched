//! Capacity per domain, in whole groups, for the planners that look for
//! room: the reservation planner and the preemption planner.
//!
//! Both ask the same question of every domain at the levels of
//! [`SEARCH_LEVELS`]: if these GPUs came free, could the domain hold the
//! workload? A [`GroupCapacity`] answers it. It starts from what is free
//! in every NVLink domain, counts GPUs in whole groups as
//! [`fragmentation::placeable`] does, and is told of GPUs coming free one
//! NVLink domain at a time.
//!
//! # Claims
//!
//! Capacity that reservations hold for *other* workloads is not there to
//! be planned with. A claim counts against its own domain and against
//! every domain around it, so a domain has room for a workload only if
//! it, and each wider domain it lies in, has the workload's GPUs beyond
//! what is claimed there.

use topsched_index::{fragmentation, ClusterSnapshot};
use topsched_model::allocation::Allocation;
use topsched_model::gpu::GpuModel;
use topsched_model::health::Placeability;
use topsched_model::ids::DomainId;
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

/// The levels at which the reservation planner and the preemption
/// planner look for a domain to hold a workload, narrowest first.
pub const SEARCH_LEVELS: [TopologyLevel; 4] = [
    TopologyLevel::Leaf,
    TopologyLevel::SpineGroup,
    TopologyLevel::Plane,
    TopologyLevel::Site,
];

/// GPUs of one model usable in whole groups, per domain.
///
/// See the [module documentation](self).
#[derive(Clone, Debug)]
pub(crate) struct GroupCapacity<'a> {
    topology: &'a Topology,
    group: u32,
    /// Per NVLink domain: GPUs of the model that are free or have been
    /// counted as coming free.
    avail: Vec<u32>,
    /// Per domain at a search level: the GPUs usable in whole groups.
    usable: Vec<u64>,
    /// Per domain: GPUs claimed for other workloads, there and below.
    claimed: Vec<u64>,
}

impl<'a> GroupCapacity<'a> {
    /// The capacity of `model` in groups of `group_size` as `snapshot`
    /// has it, with `claims` held for other workloads. A group size of
    /// zero counts as 1. Claims on domains the topology does not have
    /// are ignored.
    pub(crate) fn new(
        snapshot: &'a ClusterSnapshot,
        model: &GpuModel,
        group_size: u32,
        claims: impl IntoIterator<Item = (DomainId, u32)>,
    ) -> Self {
        let topology: &Topology = snapshot.topology();
        let capacity = snapshot.capacity();
        let group = group_size.max(1);
        let domains = topology.domain_count();
        let mut this = Self {
            topology,
            group,
            avail: vec![0; domains],
            usable: vec![0; domains],
            claimed: vec![0; domains],
        };
        for &nvlink in topology.domains_at(TopologyLevel::NvlinkDomain) {
            this.avail[nvlink.get() as usize] = capacity.free(nvlink, model);
            let whole = fragmentation::placeable(topology, capacity, nvlink, model, group);
            for holder in this.holders(nvlink) {
                this.usable[holder.get() as usize] += u64::from(whole);
            }
        }
        for (domain, gpus) in claims {
            if topology.domain(domain).is_none() {
                continue;
            }
            // `ancestor` gives the domain itself at its own level.
            for level in TopologyLevel::ALL {
                if let Some(holder) = topology.ancestor(domain, level) {
                    this.claimed[holder.get() as usize] += u64::from(gpus);
                }
            }
        }
        this
    }

    /// The domains at the search levels that contain `domain`.
    fn holders(&self, domain: DomainId) -> impl Iterator<Item = DomainId> + 'a {
        let topology = self.topology;
        SEARCH_LEVELS
            .into_iter()
            .filter_map(move |level| topology.ancestor(domain, level))
    }

    /// Counts `gpus` more GPUs of the model as free in the NVLink domain
    /// `nvlink`.
    pub(crate) fn free_up(&mut self, nvlink: DomainId, gpus: u32) {
        let group = self.group;
        let slot = &mut self.avail[nvlink.get() as usize];
        let before = *slot / group;
        *slot += gpus;
        let gained = u64::from(*slot / group - before) * u64::from(group);
        if gained > 0 {
            for holder in self.holders(nvlink) {
                self.usable[holder.get() as usize] += gained;
            }
        }
    }

    /// Undoes a [`free_up`](Self::free_up) of the same GPUs.
    pub(crate) fn take_back(&mut self, nvlink: DomainId, gpus: u32) {
        let group = self.group;
        let slot = &mut self.avail[nvlink.get() as usize];
        let before = *slot / group;
        *slot -= gpus;
        let lost = u64::from(before - *slot / group) * u64::from(group);
        if lost > 0 {
            for holder in self.holders(nvlink) {
                self.usable[holder.get() as usize] -= lost;
            }
        }
    }

    /// Whether `domain`, taken alone, has `need` GPUs in whole groups
    /// beyond what is claimed there.
    pub(crate) fn has_room(&self, domain: DomainId, need: u32) -> bool {
        let index = domain.get() as usize;
        self.usable[index] >= self.claimed[index] + u64::from(need)
    }

    /// Whether `domain` and every wider domain around it have room for
    /// `need` GPUs: see [the module documentation](self#claims).
    pub(crate) fn fits(&self, domain: DomainId, need: u32) -> bool {
        self.holders(domain)
            .all(|holder| self.has_room(holder, need))
    }

    /// The search-level domains that contain the NVLink domain `nvlink`,
    /// narrowest first.
    pub(crate) fn around(&self, nvlink: DomainId) -> impl Iterator<Item = DomainId> + 'a {
        self.holders(nvlink)
    }
}

/// The GPUs of `model` that `allocation` would give up, per NVLink
/// domain, in domain order. GPUs whose health is Excluded are left out:
/// nobody can use them once they are free. GPUs the topology does not
/// have are ignored.
pub(crate) fn vacated(
    snapshot: &ClusterSnapshot,
    allocation: &Allocation,
    model: &GpuModel,
) -> Vec<(DomainId, u32)> {
    let topology: &Topology = snapshot.topology();
    let ranks = allocation.ranks().iter().map(|rank| rank.gpu);
    let mut domains: Vec<DomainId> = ranks
        .chain(allocation.spares().iter().copied())
        .filter_map(|gpu| topology.gpu(gpu))
        .filter(|device| device.spec.model() == model)
        .filter(|device| snapshot.gpu_health(device.id).0 != Placeability::Excluded)
        .map(|device| device.nvlink_domain)
        .collect();
    domains.sort_unstable();
    let mut counted: Vec<(DomainId, u32)> = Vec::new();
    for domain in domains {
        match counted.last_mut() {
            Some((last, gpus)) if *last == domain => *gpus += 1,
            _ => counted.push((domain, 1)),
        }
    }
    counted
}
