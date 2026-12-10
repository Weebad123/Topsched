//! What a request's shape means for where it can go.
//!
//! [`plan`] reads a request's [`ParallelismShape`] and
//! [`CommProfile`] and works out, before any search, the facts the search
//! is built around. It looks at the hardware a cluster *has*, not at what
//! is free: a plan holds for as long as the topology does.
//!
//! # Groups
//!
//! * `required_group` is the tensor degree `tp`. The ranks of one tensor
//!   group must share an NVLink domain; this is the only hard grouping.
//! * `preferred_group` is `tp × cp`: a tensor group together with its
//!   context-parallel peers, which the search tries to keep in one NVLink
//!   domain but may split.
//! * `group_count` is `total_gpus / required_group`.
//!
//! # Cut order
//!
//! `cut_order` lists the dimensions that may be split across domains,
//! cheapest to split first. Tensor is never in it. Of the others, only
//! dimensions of degree above 1 appear:
//!
//! 1. Pipeline, Data and Expert, by the bytes each rank sends per step,
//!    fewest first; a dimension with no profile entry counts as zero.
//!    Equal sizes keep the order Pipeline, Data, Expert.
//! 2. Context, always last: it is the dimension `preferred_group` keeps
//!    together.
//!
//! # Scope levels
//!
//! `scope_levels` lists, from narrowest to widest, the topology levels at
//! which some single domain holds at least `total_gpus` acceptable GPUs:
//! the levels at which a search for a domain to hold the whole request
//! can succeed. Levels wider than
//! [`PlacementConfig::max_scope_level`] are left out. A GPU is acceptable
//! if it suits the request's selector and slice; spares are not counted.
//!
//! # Rail alignment
//!
//! `rail_aligned` is set when the request has data parallelism (`dp > 1`)
//! that actually moves data (`bytes_per_step > 0`): its data-parallel
//! peers should then sit on matching NIC rails.
//!
//! [`ParallelismShape`]: topsched_model::shape::ParallelismShape
//! [`CommProfile`]: topsched_model::shape::CommProfile

use serde::{Deserialize, Serialize};
use topsched_model::reasons::ReasonCode;
use topsched_model::shape::ParallelDim;
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::filters::gpu_acceptable;
use crate::request::PlacementRequest;
use crate::PlacementConfig;

/// The dimensions ordered by size in a cut order, in tie-break order.
const CUT_BY_SIZE: [ParallelDim; 3] = [
    ParallelDim::Pipeline,
    ParallelDim::Data,
    ParallelDim::Expert,
];

/// What a request's shape means for its placement.
///
/// See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlacementPlan {
    /// GPUs to place, spares not included.
    pub total_gpus: u32,
    /// Ranks that must share an NVLink domain: `tp`.
    pub required_group: u32,
    /// Ranks that should share an NVLink domain: `tp × cp`.
    pub preferred_group: u32,
    /// The number of required groups: `total_gpus / required_group`.
    pub group_count: u32,
    /// Whether data-parallel peers should sit on matching NIC rails.
    pub rail_aligned: bool,
    /// The dimensions that may be split across domains, cheapest first.
    pub cut_order: Vec<ParallelDim>,
    /// The levels at which one domain can hold the whole request,
    /// narrowest first. Never empty.
    pub scope_levels: Vec<TopologyLevel>,
}

/// Plans the placement of `request` on `topology`.
///
/// `request` must be valid; see
/// [`PlacementRequest::validate`]. Takes time proportional to the number
/// of GPUs and domains.
///
/// # Errors
///
/// The request can never be placed on this topology:
///
/// * [`ReasonCode::InsufficientCapacity`] if `total_gpus` exceeds the
///   acceptable GPUs of the whole cluster, or of every domain no wider
///   than [`PlacementConfig::max_scope_level`].
/// * [`ReasonCode::NoNvlinkDomainFits`] if `tp` exceeds the acceptable
///   GPUs of every NVLink domain.
///
/// Capacity is checked first, so a request that is too large in both ways
/// reports `INSUFFICIENT_CAPACITY`.
pub fn plan(
    topology: &Topology,
    request: &PlacementRequest,
    config: &PlacementConfig,
) -> Result<PlacementPlan, ReasonCode> {
    let shape = &request.shape;
    let total_gpus = request.total_gpus;
    let required_group = shape.tp();
    debug_assert_eq!(total_gpus, shape.world_size(), "the request is not valid");

    let most = most_acceptable_per_level(topology, request);
    let at = |level: TopologyLevel| most[level as usize];
    if at(TopologyLevel::Site).is_none_or(|cluster| cluster < total_gpus) {
        return Err(ReasonCode::InsufficientCapacity);
    }
    if at(TopologyLevel::NvlinkDomain).is_none_or(|domain| domain < required_group) {
        return Err(ReasonCode::NoNvlinkDomainFits);
    }
    let scope_levels: Vec<TopologyLevel> = TopologyLevel::ALL
        .into_iter()
        .rev()
        .filter(|&level| level >= config.max_scope_level)
        .filter(|&level| at(level).is_some_and(|domain| domain >= total_gpus))
        .collect();
    if scope_levels.is_empty() {
        return Err(ReasonCode::InsufficientCapacity);
    }

    let bytes = |dim| {
        request
            .comm
            .get(dim)
            .map_or(0, |entry| entry.bytes_per_step)
    };
    let mut cut_order: Vec<ParallelDim> = CUT_BY_SIZE
        .into_iter()
        .filter(|&dim| shape.degree(dim) > 1)
        .collect();
    // The sort is stable, which keeps equal sizes in `CUT_BY_SIZE` order.
    cut_order.sort_by_key(|&dim| bytes(dim));
    if shape.cp() > 1 {
        cut_order.push(ParallelDim::Context);
    }

    Ok(PlacementPlan {
        total_gpus,
        required_group,
        // The shape proved that tp x pp x dp x cp fits, so tp x cp does.
        preferred_group: required_group * shape.cp(),
        group_count: total_gpus / required_group,
        rail_aligned: shape.dp() > 1 && bytes(ParallelDim::Data) > 0,
        cut_order,
        scope_levels,
    })
}

/// Per topology level: the largest number of acceptable GPUs in any one
/// domain of that level, or `None` if the level has no domains.
fn most_acceptable_per_level(
    topology: &Topology,
    request: &PlacementRequest,
) -> [Option<u32>; TopologyLevel::ALL.len()] {
    // Count on the PCIe switch domains, where GPUs hang, then add each
    // domain's count to its parent, narrowest level first: a parent is
    // always at a wider level, so every count is complete before it is
    // passed up.
    let mut counts = vec![0u32; topology.domain_count()];
    for gpu in topology.gpus() {
        if gpu_acceptable(&request.gpu, &request.slice, &gpu.spec) {
            counts[gpu.pcie_switch.get() as usize] += 1;
        }
    }
    let mut most = [None; TopologyLevel::ALL.len()];
    for level in TopologyLevel::ALL.into_iter().rev() {
        for &id in topology.domains_at(level) {
            let count = counts[id.get() as usize];
            let best = &mut most[level as usize];
            *best = Some(best.map_or(count, |b: u32| b.max(count)));
            if let Some(parent) = topology.domain(id).and_then(|domain| domain.parent()) {
                counts[parent.get() as usize] += count;
            }
        }
    }
    most
}
