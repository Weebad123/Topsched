//! Mapping ranks onto GPUs.
//!
//! The search decides *where* a role set goes: a [`Selection`] names a
//! scope, the child domains under it, the ranks each child gets and the
//! NVLink domains to draw from. [`map_ranks`] turns that into a GPU and a
//! NIC for every rank.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`min_cut`] | Splitting a gang across child domains along its cheapest dimension. |
//! | [`affinity`] | Picking GPUs inside one NVLink domain, and a NIC for each. |
//! | [`rail_align`] | Rail-aligned GPU offsets, and how well a mapping kept to them. |
//!
//! # The standard rank layout
//!
//! Rank `r` of a role set with shape `(tp, pp, dp, cp)` has coordinates
//!
//! ```text
//! r = tp_i + tp × (cp_i + cp × (dp_i + dp × pp_i))
//! ```
//!
//! so tensor varies fastest and pipeline slowest, as in
//! [`topsched_perfmodel::estimate`]. An [`Axis`] describes how one
//! dimension's groups lie over that layout. Ranks here are *local*: they
//! start at zero for each role set. Only the [`RankSlot`]s that
//! [`map_ranks`] returns carry the request's `rank_offset`.
//!
//! # How ranks are mapped
//!
//! Each part of the selection is filled on its own. Its ranks are taken
//! in ascending order, one tensor group at a time, and its NVLink domains
//! in the order given; each domain takes as many whole tensor groups as it
//! can hold before the next one is opened.
//!
//! ## Rail alignment
//!
//! When the plan is rail aligned and a tensor group is smaller than a
//! node, a node holds several groups, and which GPUs each group gets
//! decides which NIC rails its ranks use. Groups are then given contiguous
//! blocks of GPU offsets ([`rail_align::offsets_for`]): block `k` is
//! offsets `k × tp .. (k + 1) × tp`, so tensor rank `t` of a group in
//! block `k` always sits on offset `k × tp + t`.
//!
//! Data-parallel neighbours are a fixed number of tensor groups apart, so
//! they land in the same block, and on the same rails, only if the blocks
//! are handed out in the right order. Within a domain, block `k` is given
//! to one group on every node before block `k + 1` is started. From one
//! NVLink domain to the next the order of the blocks is reversed, so the
//! last group of one domain and the first of the next share a block. When
//! the context degree divides the blocks per node, whole runs of `cp`
//! blocks are reversed instead, which keeps each context group's blocks
//! in order.
//!
//! Alignment is a preference. Whatever a domain cannot give in aligned
//! blocks, because some of a block's GPUs are in use, is taken from its
//! remaining GPUs without alignment, so a domain always contributes every
//! whole group it has room for.
//! [`rail_align::rail_alignment_bp`] measures the result.

use serde::{Deserialize, Serialize};
use topsched_index::ClusterSnapshot;
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::reasons::Reason;
#[cfg(doc)]
use topsched_model::reasons::ReasonCode;
use topsched_model::shape::{ParallelDim, ParallelismShape};
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::candidate::{Overlay, RankSlot};
use crate::filters::FilterSet;
use crate::malformed;
use crate::request::PlacementRequest;
use crate::shape_planner::PlacementPlan;

pub mod affinity;
pub mod min_cut;
pub mod rail_align;

use affinity::Blockers;

/// How the groups of one parallelism dimension lie over the
/// [standard rank layout](self#the-standard-rank-layout).
///
/// A group's members are `size` ranks, `stride` apart. For every
/// dimension but Expert a group runs the whole length of the dimension's
/// axis; expert groups split the data axis into runs of `ep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Axis {
    stride: u32,
    len: u32,
    size: u32,
}

impl Axis {
    /// The axis of `dim` in `shape`.
    #[must_use]
    pub fn of(shape: &ParallelismShape, dim: ParallelDim) -> Self {
        // The shape proved that tp × pp × dp × cp fits, so these do.
        let (tp, cp, dp) = (shape.tp(), shape.cp(), shape.dp());
        let (stride, len, size) = match dim {
            ParallelDim::Tensor => (1, tp, tp),
            ParallelDim::Context => (tp, cp, cp),
            ParallelDim::Data => (tp * cp, dp, dp),
            ParallelDim::Expert => (tp * cp, dp, shape.ep()),
            ParallelDim::Pipeline => (tp * cp * dp, shape.pp(), shape.pp()),
        };
        Self { stride, len, size }
    }

    /// The rank distance between consecutive members of a group.
    #[must_use]
    pub fn stride(&self) -> u32 {
        self.stride
    }

    /// The number of members in a group: the dimension's degree.
    #[must_use]
    pub fn size(&self) -> u32 {
        self.size
    }

    /// The position of `rank` within its group, from 0 to `size − 1`.
    #[must_use]
    pub fn coordinate(&self, rank: u32) -> u32 {
        (rank / self.stride) % self.len % self.size
    }

    /// Member `k` of the group whose first rank is `start`.
    #[must_use]
    pub fn member(&self, start: u32, k: u32) -> u32 {
        start + k * self.stride
    }

    /// The first rank of the group that holds `rank`.
    #[must_use]
    pub fn group_start(&self, rank: u32) -> u32 {
        rank - self.coordinate(rank) * self.stride
    }

    /// The number of groups among `world` ranks.
    #[must_use]
    pub fn group_count(&self, world: u32) -> u32 {
        world / self.size
    }

    /// The first rank of every group among `world` ranks, ascending.
    pub fn group_starts(self, world: u32) -> impl Iterator<Item = u32> {
        let span = self.stride * self.len;
        (0..world / span).flat_map(move |outer| {
            (0..self.len / self.size).flat_map(move |block| {
                (0..self.stride)
                    .map(move |low| low + self.stride * (block * self.size + self.len * outer))
            })
        })
    }

    /// The neighbouring pairs of every group among `world` ranks: member
    /// `k` with member `k + 1`, and, when `wrap` is set and a group has
    /// more than two members, the last member with the first. A group of
    /// two has one pair; a group of one has none.
    pub fn pairs(self, world: u32, wrap: bool) -> impl Iterator<Item = (u32, u32)> {
        let n = self.size;
        let per_group = match n {
            0 | 1 => 0,
            2 => 1,
            _ if wrap => n,
            _ => n - 1,
        };
        self.group_starts(world).flat_map(move |start| {
            (0..per_group).map(move |k| (self.member(start, k), self.member(start, (k + 1) % n)))
        })
    }
}

/// The ranks one child domain of a [`Selection`] gets, and where in it
/// they go.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SelectionPart {
    /// The child domain, inside the selection's scope and no narrower
    /// than an NVLink domain.
    pub child: DomainId,
    /// The NVLink domains to fill, inside `child`, in the order to fill
    /// them.
    pub nvlink_domains: Vec<DomainId>,
    /// The local ranks placed here: ascending, in whole tensor groups.
    pub ranks: Vec<u32>,
}

/// Where the search decided a role set goes.
///
/// Together the parts hold every local rank exactly once, and no NVLink
/// domain is named twice.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Selection {
    /// The domain that contains the whole placement.
    pub scope: DomainId,
    /// One part per child domain used.
    pub parts: Vec<SelectionPart>,
}

/// Buffers [`map_ranks`] reuses from call to call.
///
/// After the first call for a request of a given size, later calls
/// allocate only the slots they return.
#[derive(Clone, Debug, Default)]
pub struct MapScratch {
    /// The GPUs picked for the part being filled.
    gpus: Vec<GpuId>,
    /// The GPU of each local rank, once its part is filled.
    by_rank: Vec<GpuId>,
    /// GPU offsets `0, 1, 2, …`: block `k` of a tensor group of `tp` is
    /// `offsets[k × tp .. (k + 1) × tp]`.
    offsets: Vec<u8>,
    /// One bit per local rank: named by a part.
    seen_ranks: Vec<u64>,
    /// One bit per domain: named as an NVLink domain by a part.
    seen_domains: Vec<u64>,
}

impl MapScratch {
    /// Empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Sets bit `index` of `bits`, returning whether it was already set.
fn test_and_set(bits: &mut [u64], index: u32) -> bool {
    let (word, mask) = (index as usize / 64, 1u64 << (index % 64));
    let was = bits[word] & mask != 0;
    bits[word] |= mask;
    was
}

/// Clears `bits` and makes it hold `len` bits.
fn reset_bits(bits: &mut Vec<u64>, len: usize) {
    bits.clear();
    bits.resize(len.div_ceil(64), 0);
}

/// Gives every rank of `selection` a GPU and a NIC.
///
/// See the [module documentation](self#how-ranks-are-mapped) for the
/// order ranks are placed in. Every GPU chosen passes
/// [`FilterSet::gpu_ok`] and the request's isolation, each tensor group
/// stays inside one NVLink domain, and inside one node when it fits one.
/// Each rank's NIC is [`affinity::choose_nic`] for its GPU. The slots come
/// back sorted by rank, with the request's `rank_offset` added.
///
/// Nothing is taken in the overlay: the caller takes the GPUs of the
/// mapping it decides to keep.
///
/// # Errors
///
/// A [`Reason`] naming a code, a level and a domain:
///
/// * A part that cannot be filled names its child domain. The code is
///   [`ReasonCode::NoNvlinkDomainFits`] if none of its NVLink domains has
///   as many GPUs as a tensor group, [`ReasonCode::IsolationUnavailable`]
///   if isolation ruled hardware out, otherwise the code
///   [`FilterSet::gpu_ok`] gave the first GPU it refused, and
///   [`ReasonCode::InsufficientCapacity`] if it refused none.
/// * A selection that breaks the rules of [`Selection`] and
///   [`SelectionPart`], or that does not match `plan`, `shape` and `req`,
///   is a bug in the caller. It is reported as
///   [`ReasonCode::ConstraintUnsatisfiable`] on the selection's scope,
///   with a detail that starts `malformed input`.
#[allow(clippy::too_many_arguments)]
pub fn map_ranks(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    filters: &FilterSet,
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    req: &PlacementRequest,
    selection: &Selection,
    scratch: &mut MapScratch,
) -> Result<Vec<RankSlot>, Reason> {
    let topology = snapshot.topology();
    let (total, tp) = (plan.total_gpus, plan.required_group);
    check(topology, plan, shape, req, selection, scratch).map_err(|what| {
        let mut reason = malformed(what).in_domain(selection.scope);
        reason.level = topology.domain(selection.scope).map(|scope| scope.level());
        reason
    })?;

    let MapScratch {
        gpus,
        offsets,
        by_rank,
        ..
    } = scratch;
    // `check` proved that the parts hold every rank exactly once, so
    // every entry is overwritten before it is read.
    by_rank.clear();
    by_rank.resize(total as usize, GpuId::new(0));
    for part in &selection.parts {
        gpus.clear();
        // `check` proved the part holds whole tensor groups.
        let needed = part.ranks.len() as u32 / tp;
        let mut remaining = needed;
        let mut blockers = Blockers::default();
        let mut any_fits = false;
        let mut domains_used = 0u32;
        for &domain in &part.nvlink_domains {
            if remaining == 0 {
                break;
            }
            any_fits |= topology.gpus_in(domain).len() >= tp as usize;
            let before = remaining;
            fill_domain(
                snapshot,
                overlay,
                filters,
                plan,
                shape,
                domain,
                domains_used % 2 == 1,
                offsets,
                gpus,
                &mut remaining,
                &mut blockers,
            );
            if remaining < before {
                domains_used += 1;
            }
        }
        if remaining > 0 {
            let too_small = !part.nvlink_domains.is_empty() && !any_fits;
            let level = topology.domain(part.child).map(|domain| domain.level());
            let mut reason = Reason::new(blockers.code(false, too_small))
                .in_domain(part.child)
                .with_detail(format!(
                    "{} of {needed} tensor groups of {tp} placed",
                    needed - remaining
                ));
            reason.level = level;
            return Err(reason);
        }
        for (&rank, &gpu) in part.ranks.iter().zip(gpus.iter()) {
            by_rank[rank as usize] = gpu;
        }
    }
    // Writing the slots out by rank leaves them sorted without a sort.
    Ok((0..total)
        .zip(by_rank.iter())
        .map(|(rank, &gpu)| RankSlot {
            // `check` proved that the offset leaves room for every rank.
            rank: req.rank_offset + rank,
            role: req.role.clone(),
            gpu,
            nic: affinity::choose_nic(snapshot, filters, gpu),
        })
        .collect())
}

/// Fills one NVLink domain with up to `remaining` tensor groups, appended
/// to `out`: aligned blocks first when the plan asks for them, then
/// whatever else the domain has room for.
#[allow(clippy::too_many_arguments)]
fn fill_domain(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    filters: &FilterSet,
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    domain: DomainId,
    reverse: bool,
    offsets: &mut Vec<u8>,
    out: &mut Vec<GpuId>,
    remaining: &mut u32,
    blockers: &mut Blockers,
) {
    let tp = plan.required_group;
    let start = out.len();
    let widest = affinity::widest_node(snapshot.topology(), domain);
    let blocks = rail_align::blocks_per_node(tp, u32::try_from(widest).unwrap_or(u32::MAX));
    if plan.rail_aligned && (tp as usize) < widest && blocks > 0 {
        let covered = (blocks * tp) as usize;
        if offsets.len() < covered {
            // At most 256 offsets, so each fits a `u8`.
            offsets.clear();
            offsets.extend((0..covered).map(|offset| offset as u8));
        }
        // Blocks are reversed in runs of `unit`; a run the size of the
        // node reverses nothing.
        let cp = shape.cp();
        let unit = if cp < blocks && blocks.is_multiple_of(cp) {
            cp
        } else {
            blocks
        };
        let runs = blocks / unit;
        'blocks: for index in 0..runs {
            let run = if reverse { runs - 1 - index } else { index };
            for within in 0..unit {
                if *remaining == 0 {
                    break 'blocks;
                }
                let first = ((run * unit + within) * tp) as usize;
                *remaining -= affinity::pick_up_to(
                    snapshot,
                    overlay,
                    filters,
                    domain,
                    *remaining,
                    tp,
                    Some(&offsets[first..first + tp as usize]),
                    out,
                    start,
                    blockers,
                );
            }
        }
    }
    if *remaining > 0 {
        *remaining -= affinity::pick_up_to(
            snapshot, overlay, filters, domain, *remaining, tp, None, out, start, blockers,
        );
    }
}

/// Checks `selection` against the rules of [`Selection`] and against the
/// plan, shape and request. Says what is wrong.
fn check(
    topology: &Topology,
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    req: &PlacementRequest,
    selection: &Selection,
    scratch: &mut MapScratch,
) -> Result<(), String> {
    let (total, tp) = (plan.total_gpus, plan.required_group);
    if tp == 0 || shape.tp() != tp || shape.world_size() != total || req.total_gpus != total {
        return Err(format!(
            "the plan ({total} GPUs in groups of {tp}) does not match the shape or the request"
        ));
    }
    if req.rank_offset.checked_add(total).is_none() {
        return Err(format!(
            "rank offset {} plus {total} ranks overflows",
            req.rank_offset
        ));
    }
    let scope_level = topology
        .domain(selection.scope)
        .ok_or_else(|| format!("scope domain {} is not in the topology", selection.scope))?
        .level();

    reset_bits(&mut scratch.seen_ranks, total as usize);
    reset_bits(&mut scratch.seen_domains, topology.domain_count());
    let mut covered = 0u64;
    for part in &selection.parts {
        let child = part.child;
        let child_level = topology
            .domain(child)
            .ok_or_else(|| format!("child domain {child} is not in the topology"))?
            .level();
        if child_level > TopologyLevel::NvlinkDomain {
            return Err(format!(
                "child domain {child} is narrower than an NVLink domain"
            ));
        }
        if topology.ancestor(child, scope_level) != Some(selection.scope) {
            return Err(format!(
                "child domain {child} is outside scope domain {}",
                selection.scope
            ));
        }

        if !part.ranks.len().is_multiple_of(tp as usize) {
            return Err(format!(
                "child domain {child} has {} ranks, which is not whole groups of {tp}",
                part.ranks.len()
            ));
        }
        let mut previous = None;
        for group in part.ranks.chunks_exact(tp as usize) {
            let first = group[0];
            let whole = first.is_multiple_of(tp)
                && first.checked_add(tp).is_some_and(|end| end <= total)
                && (0u32..).zip(group).all(|(i, &rank)| rank == first + i);
            if !whole {
                return Err(format!(
                    "child domain {child}: ranks from {first} are not a whole tensor group"
                ));
            }
            if previous.is_some_and(|earlier| earlier >= first) {
                return Err(format!("child domain {child}: its ranks are not ascending"));
            }
            previous = Some(first);
            // One bit per group is enough: groups never overlap in part.
            if test_and_set(&mut scratch.seen_ranks, first) {
                return Err(format!("rank {first} is placed twice"));
            }
            covered += u64::from(tp);
        }

        for &domain in &part.nvlink_domains {
            let inside = topology.domain(domain).is_some_and(|nvlink| {
                nvlink.level() == TopologyLevel::NvlinkDomain
                    && topology.ancestor(domain, child_level) == Some(child)
            });
            if !inside {
                return Err(format!(
                    "domain {domain} is not an NVLink domain inside child domain {child}"
                ));
            }
            if test_and_set(&mut scratch.seen_domains, domain.get()) {
                return Err(format!("NVLink domain {domain} is named twice"));
            }
        }
    }
    if covered != u64::from(total) {
        return Err(format!("{covered} of {total} ranks are placed"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(tp: u32, pp: u32, dp: u32, ep: u32, cp: u32) -> ParallelismShape {
        ParallelismShape::new(tp, pp, dp, ep, cp).unwrap()
    }

    #[test]
    fn axes_follow_the_standard_layout() {
        // tp 2, cp 3, dp 4 (ep 2), pp 5: rank = t + 2(c + 3(d + 4p)).
        let s = shape(2, 5, 4, 2, 3);
        let rank = |t: u32, c: u32, d: u32, p: u32| t + 2 * (c + 3 * (d + 4 * p));
        let r = rank(1, 2, 3, 4);
        assert_eq!(Axis::of(&s, ParallelDim::Tensor).coordinate(r), 1);
        assert_eq!(Axis::of(&s, ParallelDim::Context).coordinate(r), 2);
        assert_eq!(Axis::of(&s, ParallelDim::Data).coordinate(r), 3);
        assert_eq!(Axis::of(&s, ParallelDim::Pipeline).coordinate(r), 4);
        // Expert groups are runs of 2 data ranks: d = 3 is member 1.
        assert_eq!(Axis::of(&s, ParallelDim::Expert).coordinate(r), 1);

        let data = Axis::of(&s, ParallelDim::Data);
        assert_eq!((data.stride(), data.size()), (6, 4));
        assert_eq!(data.group_start(r), rank(1, 2, 0, 4));
        assert_eq!(data.member(data.group_start(r), 3), r);
        let expert = Axis::of(&s, ParallelDim::Expert);
        assert_eq!(expert.group_start(r), rank(1, 2, 2, 4));
        assert_eq!(expert.group_count(s.world_size()), 60);
        assert_eq!(data.group_count(s.world_size()), 30);
    }

    #[test]
    fn every_rank_is_in_one_group_of_every_dimension() {
        let s = shape(2, 3, 4, 2, 2);
        let world = s.world_size();
        for dim in ParallelDim::ALL {
            let axis = Axis::of(&s, dim);
            let mut hits = vec![0; world as usize];
            let mut starts = Vec::new();
            for start in axis.group_starts(world) {
                starts.push(start);
                for k in 0..axis.size() {
                    let member = axis.member(start, k);
                    hits[member as usize] += 1;
                    assert_eq!(axis.coordinate(member), k, "{dim:?}");
                    assert_eq!(axis.group_start(member), start, "{dim:?}");
                }
            }
            assert!(hits.iter().all(|&h| h == 1), "{dim:?}");
            assert!(starts.is_sorted(), "{dim:?}");
            assert_eq!(starts.len() as u32, axis.group_count(world), "{dim:?}");
        }
    }

    #[test]
    fn pairs_are_ring_or_chain_neighbours() {
        // dp 4 alone: one group, ranks 0..4.
        let ring = Axis::of(&shape(1, 1, 4, 1, 1), ParallelDim::Data);
        assert_eq!(
            ring.pairs(4, true).collect::<Vec<_>>(),
            [(0, 1), (1, 2), (2, 3), (3, 0)]
        );
        assert_eq!(
            ring.pairs(4, false).collect::<Vec<_>>(),
            [(0, 1), (1, 2), (2, 3)]
        );
        // A group of two has one pair either way; a group of one, none.
        let two = Axis::of(&shape(1, 1, 2, 1, 1), ParallelDim::Data);
        assert_eq!(two.pairs(2, true).collect::<Vec<_>>(), [(0, 1)]);
        assert_eq!(two.pairs(2, false).collect::<Vec<_>>(), [(0, 1)]);
        let one = Axis::of(&shape(4, 1, 1, 1, 1), ParallelDim::Data);
        assert_eq!(one.pairs(4, true).count(), 0);
        // tp 2, dp 3: two rings, one per tensor rank, 2 apart.
        let both = Axis::of(&shape(2, 1, 3, 1, 1), ParallelDim::Data);
        assert_eq!(
            both.pairs(6, true).collect::<Vec<_>>(),
            [(0, 2), (2, 4), (4, 0), (1, 3), (3, 5), (5, 1)]
        );
    }

    #[test]
    fn bit_helpers() {
        let mut bits = Vec::new();
        reset_bits(&mut bits, 130);
        assert_eq!(bits.len(), 3);
        assert!(!test_and_set(&mut bits, 129));
        assert!(test_and_set(&mut bits, 129));
        assert!(!test_and_set(&mut bits, 0));
        reset_bits(&mut bits, 10);
        assert_eq!(bits, [0]);
    }
}
