//! How much of the free capacity is usable in groups.
//!
//! A job that needs its GPUs in groups of `group_size` sharing NVLink
//! cannot use the odd GPUs left over in each NVLink domain. The functions
//! here measure what it can use, from a [`CapacityIndex`], on demand:
//! nothing is stored and nothing is kept up to date.
//!
//! # Cost
//!
//! [`placeable`] walks down from the domain towards its NVLink domains and
//! skips every subtree that cannot hold a single group: one with fewer
//! than `group_size` free GPUs of the model, or whose
//! [`max_free_in_nvlink_domain`](CapacityIndex::max_free_in_nvlink_domain)
//! is below `group_size`. A group size of 1 is answered in O(1).

use serde::{Deserialize, Serialize};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::DomainId;
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::capacity::CapacityIndex;
use crate::FULL_SHARE_BP;

/// The levels a [`FragmentationReport`] covers, widest first.
pub const REPORT_LEVELS: [TopologyLevel; 5] = [
    TopologyLevel::Site,
    TopologyLevel::Plane,
    TopologyLevel::SpineGroup,
    TopologyLevel::Leaf,
    TopologyLevel::NvlinkDomain,
];

/// The group sizes a [`FragmentationReport`] covers: single GPUs, half an
/// HGX node, an HGX node and an NVL72 rack.
pub const REPORT_GROUP_SIZES: [u32; 4] = [1, 4, 8, 72];

/// The free GPUs of `model` in `domain` that a job can use if every group
/// of `group_size` GPUs must sit inside one NVLink domain: the sum, over
/// the NVLink domains in the subtree, of their free GPUs rounded down to a
/// multiple of `group_size`.
///
/// * A group size of 1 is [`CapacityIndex::free`].
/// * A group size of 0 forms no group; the answer is 0.
/// * A domain narrower than an NVLink domain lies inside one, so its own
///   free GPUs are rounded down.
///
/// # Panics
///
/// Panics if `domain` is not from `topology`, or `capacity` was not built
/// for it.
#[must_use]
#[track_caller]
pub fn placeable(
    topology: &Topology,
    capacity: &CapacityIndex,
    domain: DomainId,
    model: &GpuModel,
    group_size: u32,
) -> u32 {
    match group_size {
        0 => 0,
        1 => capacity.free(domain, model),
        _ => groups_in(topology, capacity, domain, model, group_size),
    }
}

#[track_caller]
fn groups_in(
    topology: &Topology,
    capacity: &CapacityIndex,
    domain: DomainId,
    model: &GpuModel,
    group_size: u32,
) -> u32 {
    let free = capacity.free(domain, model);
    if free < group_size {
        return 0;
    }
    let level = topology
        .domain(domain)
        .unwrap_or_else(|| panic!("ID {domain} does not belong to this topology"))
        .level();
    if level >= TopologyLevel::NvlinkDomain {
        return free / group_size * group_size;
    }
    // The aggregate counts every model, so it bounds this model from above.
    if capacity.max_free_in_nvlink_domain(domain) < group_size {
        return 0;
    }
    topology
        .children(domain)
        .iter()
        .map(|&child| groups_in(topology, capacity, child, model, group_size))
        .sum()
}

/// The domain at `level` with the most [`placeable`] GPUs, and how many:
/// the largest job of `group_size` groups that fits in one such domain.
///
/// Of several domains with the same count, the one with the lowest ID is
/// returned. If nothing is placeable anywhere the count is 0 and the
/// domain is the first at `level`; if the topology has no domain at
/// `level` at all, it is the root.
///
/// # Panics
///
/// Panics if `capacity` was not built for `topology`.
#[must_use]
pub fn largest_placeable_gang(
    topology: &Topology,
    capacity: &CapacityIndex,
    level: TopologyLevel,
    model: &GpuModel,
    group_size: u32,
) -> (DomainId, u32) {
    let domains = topology.domains_at(level);
    let mut best = (domains.first().copied().unwrap_or(topology.root()), 0);
    for &domain in domains {
        // No more is placeable than is free, so most domains need no walk.
        if capacity.free(domain, model) <= best.1 {
            continue;
        }
        let gang = placeable(topology, capacity, domain, model, group_size);
        if gang > best.1 {
            best = (domain, gang);
        }
    }
    best
}

/// How far the free capacity of `model` is from being usable by one job
/// in one domain at `level`, in basis points:
///
/// ```text
/// 10 000 × (1 − largest_placeable_gang / total free across the cluster)
/// ```
///
/// rounded down. 0 means one domain can take everything that is free;
/// 10 000 means no domain can take a single group. A cluster with nothing
/// free is not fragmented: the answer is 0.
///
/// # Panics
///
/// Panics if `capacity` was not built for `topology`.
#[must_use]
pub fn fragmentation_bp(
    topology: &Topology,
    capacity: &CapacityIndex,
    level: TopologyLevel,
    model: &GpuModel,
    group_size: u32,
) -> u32 {
    let total = capacity.free(topology.root(), model);
    let (_, gang) = largest_placeable_gang(topology, capacity, level, model, group_size);
    unusable_bp(total, gang)
}

/// `10 000 × (1 − gang / total)`, rounded down; 0 if `total` is 0.
fn unusable_bp(total: u32, gang: u32) -> u32 {
    if total == 0 {
        return 0;
    }
    let unusable = u64::from(total - gang.min(total));
    // At most 10 000, so it fits.
    (unusable * u64::from(FULL_SHARE_BP) / u64::from(total)) as u32
}

/// One line of a [`FragmentationReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FragmentationEntry {
    /// The level whose domains were compared.
    pub level: TopologyLevel,
    /// The group size.
    pub group_size: u32,
    /// The domain with the largest placeable gang.
    pub domain: DomainId,
    /// The largest placeable gang, in GPUs.
    pub largest_gang: u32,
    /// [`fragmentation_bp`] for this level and group size.
    pub fragmentation_bp: u32,
}

/// Fragmentation of one GPU model's free capacity, for every level in
/// [`REPORT_LEVELS`] the topology has a domain at and every group size in
/// [`REPORT_GROUP_SIZES`].
///
/// Entries are ordered by level, widest first, and then by group size.
/// Topologies may skip levels; a skipped level has no entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FragmentationReport {
    /// The model reported on.
    pub model: GpuModel,
    /// Free GPUs of the model across the cluster.
    pub total_free: u32,
    /// One entry per level and group size.
    pub entries: Vec<FragmentationEntry>,
}

impl FragmentationReport {
    /// The entry for `level` and `group_size`, if the report has one.
    #[must_use]
    pub fn entry(&self, level: TopologyLevel, group_size: u32) -> Option<&FragmentationEntry> {
        self.entries
            .iter()
            .find(|entry| entry.level == level && entry.group_size == group_size)
    }
}

/// Builds the [`FragmentationReport`] of `model`.
///
/// # Panics
///
/// Panics if `capacity` was not built for `topology`.
#[must_use]
pub fn report(
    topology: &Topology,
    capacity: &CapacityIndex,
    model: &GpuModel,
) -> FragmentationReport {
    let total_free = capacity.free(topology.root(), model);
    let mut entries = Vec::with_capacity(REPORT_LEVELS.len() * REPORT_GROUP_SIZES.len());
    for level in REPORT_LEVELS {
        if topology.domains_at(level).is_empty() {
            continue;
        }
        for group_size in REPORT_GROUP_SIZES {
            let (domain, largest_gang) =
                largest_placeable_gang(topology, capacity, level, model, group_size);
            entries.push(FragmentationEntry {
                level,
                group_size,
                domain,
                largest_gang,
                fragmentation_bp: unusable_bp(total_free, largest_gang),
            });
        }
    }
    FragmentationReport {
        model: model.clone(),
        total_free,
        entries,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unusable_share_rounds_down_and_stays_in_range() {
        assert_eq!(unusable_bp(0, 0), 0);
        assert_eq!(unusable_bp(100, 100), 0);
        assert_eq!(unusable_bp(100, 0), 10_000);
        assert_eq!(unusable_bp(100, 25), 7_500);
        assert_eq!(unusable_bp(3, 1), 6_666);
        assert_eq!(
            unusable_bp(3, 9),
            0,
            "a gang is never more than what is free"
        );
        assert_eq!(unusable_bp(u32::MAX, 1), 9_999);
    }
}
