//! Structured partitioning: splitting a gang across child domains.
//!
//! When a role set does not fit one child domain of its scope, its ranks
//! have to be shared out among several. Any split cuts some communication
//! groups; [`split`] chooses one that cuts a single parallelism dimension,
//! the cheapest one that works, and leaves every other dimension's groups
//! whole inside a child.
//!
//! # How a dimension is cut
//!
//! Cutting dimension `d` of degree `n` treats the ranks as `n` *blocks*:
//! block `j` is every rank whose coordinate in `d` is `j`, so a block
//! holds `total / n` ranks, the product of every other dimension. In
//! other words `d` is made the outermost dimension, with the others
//! inside it in their usual order. Whole blocks are then given to the
//! children: the child with the most capacity takes as many consecutive
//! blocks as it has room for, then the next, and so on. The cut works if
//! every block finds a child.
//!
//! Since a child holds whole blocks, every group of every dimension other
//! than `d` lies inside one child, and the tensor groups in particular
//! are never split. Consecutive blocks share a child, so of a ring of `n`
//! along `d` only the neighbours at a child boundary are separated.
//!
//! Dimensions are tried in the plan's
//! [`cut_order`](PlacementPlan::cut_order), cheapest first. Tensor is
//! never cut.

use std::cmp::Reverse;

use topsched_model::ids::DomainId;
use topsched_model::reasons::ReasonCode;
use topsched_model::shape::{ParallelDim, ParallelismShape};

use crate::rank_map::Axis;
use crate::shape_planner::PlacementPlan;

/// Marks a rank that no child holds.
pub(crate) const UNASSIGNED: u32 = u32::MAX;

/// Shares the ranks of a role set out among child domains, cutting one
/// dimension. See the [module documentation](self).
///
/// `child_capacity` gives the usable GPUs of each child; a capacity is
/// rounded down to whole tensor groups. Each child appears once.
///
/// Returns the children used, the one with the most capacity first (the
/// lower ID first among equals), each with its local ranks in ascending
/// order. Together they hold every rank once. If one child has room for
/// everything, it gets everything and nothing is cut.
///
/// # Errors
///
/// * [`ReasonCode::InsufficientCapacity`] if the children together are too
///   small, or if no dimension of the cut order can be cut into blocks
///   that fit.
/// * [`ReasonCode::ConstraintUnsatisfiable`] if the plan does not match
///   the shape or a child is listed twice: a bug in the caller.
pub fn split(
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    child_capacity: &[(DomainId, u32)],
) -> Result<Vec<(DomainId, Vec<u32>)>, ReasonCode> {
    let (total, tp) = (plan.total_gpus, plan.required_group);
    if tp == 0 || shape.tp() != tp || shape.world_size() != total {
        return Err(ReasonCode::ConstraintUnsatisfiable);
    }
    let mut children: Vec<(DomainId, u32)> = child_capacity
        .iter()
        .map(|&(child, capacity)| (child, capacity - capacity % tp))
        .collect();
    children.sort_unstable_by_key(|&(child, capacity)| (Reverse(capacity), child));
    let mut ids: Vec<DomainId> = children.iter().map(|&(child, _)| child).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(ReasonCode::ConstraintUnsatisfiable);
    }

    match children.first() {
        Some(&(child, capacity)) if capacity >= total => {
            return Ok(vec![(child, (0..total).collect())]);
        }
        _ => {}
    }
    let room: u64 = children.iter().map(|&(_, c)| u64::from(c)).sum();
    if room < u64::from(total) {
        return Err(ReasonCode::InsufficientCapacity);
    }

    for &dim in &plan.cut_order {
        let axis = Axis::of(shape, dim);
        let degree = axis.size();
        if dim == ParallelDim::Tensor || degree < 2 {
            continue;
        }
        // The degree divides the world size, so blocks are whole.
        let block = total / degree;
        // Which child, by position in `children`, holds each block.
        let mut owner: Vec<u32> = Vec::with_capacity(degree as usize);
        for (index, &(_, capacity)) in (0u32..).zip(&children) {
            let fits = (capacity / block).min(degree - owner.len() as u32);
            if fits == 0 {
                // Capacities only fall from here on.
                break;
            }
            owner.extend(std::iter::repeat_n(index, fits as usize));
        }
        if owner.len() < degree as usize {
            continue;
        }

        let used = owner.last().map_or(0, |&last| last as usize + 1);
        let mut parts: Vec<(DomainId, Vec<u32>)> = children[..used]
            .iter()
            .map(|&(child, _)| (child, Vec::new()))
            .collect();
        for rank in 0..total {
            parts[owner[axis.coordinate(rank) as usize] as usize]
                .1
                .push(rank);
        }
        return Ok(parts);
    }
    Err(ReasonCode::InsufficientCapacity)
}

/// For each local rank below `total`, the position in `assignment` of the
/// child that holds it, or [`UNASSIGNED`].
pub(crate) fn cells<A: AsRef<[u32]>>(total: u32, assignment: &[(DomainId, A)]) -> Vec<u32> {
    let mut cells = vec![UNASSIGNED; total as usize];
    for (index, (_, ranks)) in (0u32..).zip(assignment) {
        for &rank in ranks.as_ref() {
            if let Some(cell) = cells.get_mut(rank as usize) {
                *cell = index;
            }
        }
    }
    cells
}

/// The number of groups of `dim` whose members are not all in one cell.
pub(crate) fn crossing_groups_in(cells: &[u32], shape: &ParallelismShape, dim: ParallelDim) -> u32 {
    let axis = Axis::of(shape, dim);
    if axis.size() < 2 {
        return 0;
    }
    let cell = |rank: u32| cells.get(rank as usize).copied().unwrap_or(UNASSIGNED);
    let crossing = axis
        .group_starts(shape.world_size())
        .filter(|&start| {
            let first = cell(start);
            (1..axis.size()).any(|k| cell(axis.member(start, k)) != first)
        })
        .count();
    // There are at most `world_size` groups.
    crossing as u32
}

/// The number of groups of `dim` that `assignment` splits: groups whose
/// members are not all given to the same child.
///
/// `assignment` lists each child once with the local ranks it holds, as
/// [`split`] returns them. A rank that no child holds counts as being
/// somewhere else, so its groups are split. For the dimension [`split`]
/// cut, the result is the number of its groups if more than one child was
/// used; for every other dimension it is zero.
#[must_use]
pub fn crossing_groups<A: AsRef<[u32]>>(
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    assignment: &[(DomainId, A)],
    dim: ParallelDim,
) -> u32 {
    crossing_groups_in(&cells(plan.total_gpus, assignment), shape, dim)
}
