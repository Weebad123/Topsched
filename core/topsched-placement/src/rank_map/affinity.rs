//! Picking GPUs inside one NVLink domain, and a NIC for each.
//!
//! [`pick_in_nvlink_domain`] fills whole groups of GPUs from one NVLink
//! domain; [`choose_nic`] picks the NIC a GPU's rank sends through. Both
//! read the snapshot and the overlay and change neither.
//!
//! # Which GPUs a group gets
//!
//! * Every GPU passes [`FilterSet::gpu_ok`], and the hardware it sits on
//!   passes [`FilterSet::isolation_ok`].
//! * A group stays inside one node when it fits one: when the group is no
//!   larger than the domain's largest node. Otherwise groups are carved
//!   from the domain's GPUs as a whole.
//! * With aligned offsets, a group takes the GPUs at exactly those
//!   positions on one node (see [`local_index`]), in that order, so a node
//!   gives at most one group.
//! * Without them, when a node (or the domain) has more usable GPUs than
//!   the groups need, those kept are the ones whose chosen NIC is on their
//!   own PCIe switch, then the ones with the lowest risk, then the lowest
//!   IDs. The GPUs kept are handed out in ID order, so a group is a run of
//!   neighbouring GPUs.
//!
//! Nodes are visited in ID order, so the same inputs always give the same
//! GPUs.

use topsched_index::ClusterSnapshot;
use topsched_model::constraints::IsolationLevel;
use topsched_model::health::Placeability;
use topsched_model::ids::{DomainId, GpuId, NicId};
use topsched_model::reasons::ReasonCode;
use topsched_topology::Topology;

use crate::candidate::Overlay;
use crate::filters::FilterSet;

/// The NIC a rank on `gpu` should send through, if it has a usable one.
///
/// Of the NICs on the GPU's PCIe switch ([`Topology::nics_of`]), those
/// whose health is Excluded are left out, and so are those off the
/// request's plane when it is pinned to one. Among the rest, a Placeable
/// NIC is preferred to an Avoid one, then the lower risk, then the lower
/// plane, then the lower ID. Does not allocate.
///
/// # Panics
///
/// Panics if `gpu` is not from the snapshot's topology.
#[must_use]
#[track_caller]
pub fn choose_nic(snapshot: &ClusterSnapshot, filters: &FilterSet, gpu: GpuId) -> Option<NicId> {
    let topology = snapshot.topology();
    let health = snapshot.health();
    topology
        .nics_of(gpu)
        .iter()
        .filter_map(|&id| {
            let plane = topology.nic(id)?.plane();
            let (placeability, risk) = health.nic(id);
            let usable = placeability != Placeability::Excluded
                && filters.plane().is_none_or(|pinned| pinned == plane);
            usable.then_some((placeability, risk, plane, id))
        })
        .min()
        .map(|(_, _, _, id)| id)
}

/// The position of `gpu` among the GPUs of its node, in ID order. On the
/// generated clusters this is also the rail of the GPU's NIC.
///
/// A position past 255 is returned as 255; such a GPU cannot be named by
/// an aligned offset.
///
/// # Panics
///
/// Panics if `gpu` is not from `topology`.
#[must_use]
#[track_caller]
pub fn local_index(topology: &Topology, gpu: GpuId) -> u8 {
    let node = topology
        .gpu(gpu)
        .and_then(|device| topology.node(device.node))
        .unwrap_or_else(|| panic!("ID {gpu} does not belong to this topology"));
    // A node lists its own GPUs, sorted, so the search always finds it.
    let position = node.gpus().binary_search(&gpu).unwrap_or(usize::MAX);
    u8::try_from(position).unwrap_or(u8::MAX)
}

/// The number of GPUs on the largest node of `domain`: what a group is
/// compared with to decide whether it fits a node. Zero if the domain
/// has no node.
///
/// # Panics
///
/// Panics if `domain` is not from `topology`.
#[must_use]
#[track_caller]
pub fn gpus_per_node(topology: &Topology, domain: DomainId) -> usize {
    widest_node(topology, domain)
}

/// The number of GPUs on the largest node of `domain`.
pub(crate) fn widest_node(topology: &Topology, domain: DomainId) -> usize {
    topology
        .nodes_in(domain)
        .iter()
        .filter_map(|&node| topology.node(node))
        .map(|node| node.gpus().len())
        .max()
        .unwrap_or(0)
}

/// Why a pick fell short.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Blockers {
    /// Isolation ruled a node or the domain out.
    isolation: bool,
    /// The code of the first GPU [`FilterSet::gpu_ok`] refused.
    refusal: Option<ReasonCode>,
}

impl Blockers {
    /// The code that best explains a shortfall. `aligned` says the pick
    /// was for aligned offsets; `too_small` says the domain has fewer GPUs
    /// than one group.
    pub(crate) fn code(&self, aligned: bool, too_small: bool) -> ReasonCode {
        if too_small {
            ReasonCode::NoNvlinkDomainFits
        } else if self.isolation {
            ReasonCode::IsolationUnavailable
        } else if let Some(code) = self.refusal {
            code
        } else if aligned {
            ReasonCode::RailAlignmentImpossible
        } else {
            ReasonCode::InsufficientCapacity
        }
    }
}

/// Fills `groups` groups of `group_size` GPUs from `nvlink_domain`,
/// appending them to `out` one complete group after another.
///
/// See the [module documentation](self#which-gpus-a-group-gets) for which
/// GPUs are chosen. With `aligned_offsets`, which must hold `group_size`
/// offsets, group `i` is the GPUs at those offsets on the `i`-th node
/// that has them all usable.
///
/// The function looks at each GPU of the domain once and does not know
/// about GPUs picked by earlier calls: take those in the overlay first,
/// or ask for one domain once. It allocates nothing beyond what `out`
/// needs to grow; give `out` room for the domain's GPUs and it does not
/// allocate at all.
///
/// # Errors
///
/// If the domain cannot fill every group, `out` is left as it was and the
/// error is
///
/// * [`ReasonCode::NoNvlinkDomainFits`] if the domain has fewer GPUs than
///   one group;
/// * [`ReasonCode::IsolationUnavailable`] if the request's isolation
///   ruled out a node or the domain;
/// * otherwise the code [`FilterSet::gpu_ok`] gave the first GPU it
///   refused;
/// * [`ReasonCode::RailAlignmentImpossible`] if no GPU was refused but
///   the offsets could not be met, or do not number `group_size`;
/// * [`ReasonCode::InsufficientCapacity`] in any other case.
///
/// # Panics
///
/// Panics if `nvlink_domain` is not from the snapshot's topology, or if
/// the filter set or the overlay was made for a different topology.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn pick_in_nvlink_domain(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    filters: &FilterSet,
    nvlink_domain: DomainId,
    groups: u32,
    group_size: u32,
    aligned_offsets: Option<&[u8]>,
    out: &mut Vec<GpuId>,
) -> Result<(), ReasonCode> {
    let start = out.len();
    let domain_gpus = snapshot.topology().gpus_in(nvlink_domain).len();
    if groups == 0 || group_size == 0 {
        return Ok(());
    }
    if aligned_offsets.is_some_and(|offsets| offsets.len() != group_size as usize) {
        return Err(ReasonCode::RailAlignmentImpossible);
    }
    let mut blockers = Blockers::default();
    let filled = pick_up_to(
        snapshot,
        overlay,
        filters,
        nvlink_domain,
        groups,
        group_size,
        aligned_offsets,
        out,
        start,
        &mut blockers,
    );
    if filled == groups {
        return Ok(());
    }
    out.truncate(start);
    Err(blockers.code(aligned_offsets.is_some(), domain_gpus < group_size as usize))
}

/// Fills as many groups as `domain` has room for, up to `max_groups`,
/// appending them to `out`, and returns how many.
///
/// GPUs in `out[exclude_from..]` when the call starts are left alone:
/// they were picked from this domain by earlier calls. What stood in the
/// way of more groups is recorded in `blockers`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_up_to(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    filters: &FilterSet,
    domain: DomainId,
    max_groups: u32,
    group_size: u32,
    aligned_offsets: Option<&[u8]>,
    out: &mut Vec<GpuId>,
    exclude_from: usize,
    blockers: &mut Blockers,
) -> u32 {
    let size = group_size as usize;
    if max_groups == 0 || size == 0 {
        return 0;
    }
    let topology = snapshot.topology();
    let call_start = out.len();
    let exclude_from = exclude_from.min(call_start);

    let isolate_nodes = match filters.isolation() {
        IsolationLevel::Shared => false,
        IsolationLevel::ExclusiveNode => true,
        IsolationLevel::ExclusiveNvlinkDomain => {
            if !filters.isolation_ok(snapshot, overlay, domain) {
                blockers.isolation = true;
                return 0;
            }
            false
        }
    };
    // Whether `gpu` may be picked: not picked before, and acceptable.
    let mut usable = |out: &[GpuId], gpu: GpuId| {
        if out[exclude_from..call_start].contains(&gpu) {
            return false;
        }
        match filters.gpu_ok(snapshot, overlay, gpu) {
            Ok(()) => true,
            Err(code) => {
                blockers.refusal.get_or_insert(code);
                false
            }
        }
    };

    let nodes = topology.nodes_in(domain);
    let mut filled = 0;
    if let Some(offsets) = aligned_offsets {
        if offsets.len() != size {
            return 0;
        }
        for &id in nodes {
            if filled == max_groups {
                break;
            }
            let Some(node) = topology.node(id) else {
                continue;
            };
            if isolate_nodes && !filters.isolation_ok(snapshot, overlay, node.domain()) {
                blockers.isolation = true;
                continue;
            }
            let group_start = out.len();
            let whole = offsets.iter().all(|&offset| {
                let Some(&gpu) = node.gpus().get(usize::from(offset)) else {
                    return false;
                };
                let ok = usable(out, gpu);
                if ok {
                    out.push(gpu);
                }
                ok
            });
            if whole {
                filled += 1;
            } else {
                out.truncate(group_start);
            }
        }
        return filled;
    }

    // Groups that fit a node are carved node by node; larger ones from
    // the whole domain.
    let per_node = size <= widest_node(topology, domain);
    let mut pool_start = out.len();
    for &id in nodes {
        if per_node && filled == max_groups {
            break;
        }
        let Some(node) = topology.node(id) else {
            continue;
        };
        if isolate_nodes && !filters.isolation_ok(snapshot, overlay, node.domain()) {
            blockers.isolation = true;
            continue;
        }
        for &gpu in node.gpus() {
            if usable(out, gpu) {
                out.push(gpu);
            }
        }
        if per_node {
            filled += settle(
                snapshot,
                filters,
                out,
                pool_start,
                size,
                max_groups - filled,
            );
            pool_start = out.len();
        }
    }
    if !per_node {
        filled = settle(snapshot, filters, out, pool_start, size, max_groups);
    }
    filled
}

/// Turns the usable GPUs gathered in `out[start..]` into whole groups:
/// keeps the best `groups × size` of them, in ID order, drops the rest,
/// and returns `groups`, which is at most `max_groups`.
fn settle(
    snapshot: &ClusterSnapshot,
    filters: &FilterSet,
    out: &mut Vec<GpuId>,
    start: usize,
    size: usize,
    max_groups: u32,
) -> u32 {
    let gathered = out.len() - start;
    let groups = u32::try_from(gathered / size)
        .unwrap_or(u32::MAX)
        .min(max_groups);
    let keep = groups as usize * size;
    if keep == 0 {
        out.truncate(start);
        return 0;
    }
    if keep < gathered {
        // An unstable sort does not allocate, and the GPU ID in the key
        // makes the order total, so it is deterministic all the same.
        out[start..].sort_unstable_by_key(|&gpu| {
            (
                !nic_on_own_switch(snapshot, filters, gpu),
                snapshot.gpu_health(gpu).1,
                gpu,
            )
        });
        out.truncate(start + keep);
    }
    out[start..].sort_unstable();
    groups
}

/// Whether the NIC chosen for `gpu` is on the GPU's own PCIe switch.
fn nic_on_own_switch(snapshot: &ClusterSnapshot, filters: &FilterSet, gpu: GpuId) -> bool {
    let topology = snapshot.topology();
    let switch = topology.gpu(gpu).map(|device| device.pcie_switch);
    choose_nic(snapshot, filters, gpu)
        .and_then(|nic| topology.nic(nic))
        .is_some_and(|nic| Some(nic.pcie_switch()) == switch)
}
