//! Rail-aligned GPU offsets, and how well a mapping kept to them.
//!
//! On a rail-optimised fabric, GPU `r` of every node sends through the
//! NIC on rail `r`. Two ranks on different nodes talk cheaply, and on some
//! fabrics at all, only if their NICs are on the same rail. Data-parallel
//! peers are the ranks that most need this.
//!
//! [`offsets_for`] gives a tensor group a contiguous block of GPU offsets
//! on its node, so that tensor rank `t` of every group in block `k` sits
//! on offset `k × group_size + t`. [`rail_alignment_bp`] measures, for a
//! finished mapping, how many data-parallel neighbours ended up aligned.

use topsched_model::shape::{ParallelDim, ParallelismShape};
use topsched_topology::Topology;

use crate::candidate::RankSlot;
use crate::rank_map::Axis;
use crate::FULL_SHARE_BP;

/// The most GPU offsets on a node that can be named: an offset is a `u8`.
pub const MAX_OFFSETS: u32 = 256;

/// The number of whole blocks of `group_size` offsets on a node of
/// `gpus_per_node` GPUs. Zero if `group_size` is zero. Offsets past
/// [`MAX_OFFSETS`] are not counted.
#[must_use]
pub fn blocks_per_node(group_size: u32, gpus_per_node: u32) -> u32 {
    match group_size {
        0 => 0,
        size => gpus_per_node.min(MAX_OFFSETS) / size,
    }
}

/// The GPU offsets of the group with index `group_index_in_node` on a
/// node of `gpus_per_node` GPUs: the contiguous block
/// `index × group_size .. (index + 1) × group_size`.
///
/// Empty if the node has no such block: if `group_index_in_node` is not
/// below [`blocks_per_node`].
#[must_use]
pub fn offsets_for(group_size: u32, gpus_per_node: u32, group_index_in_node: u32) -> Vec<u8> {
    if group_index_in_node >= blocks_per_node(group_size, gpus_per_node) {
        return Vec::new();
    }
    let first = group_index_in_node * group_size;
    // The block ends at or before offset 256, so each offset fits a `u8`.
    (first..first + group_size)
        .map(|offset| offset as u8)
        .collect()
}

/// The share, in basis points, of data-parallel ring-neighbour pairs that
/// are rail aligned.
///
/// `ranks` is one role set's slots in rank order: `ranks[i]` is local
/// rank `i`. The pairs are the neighbours of every data-parallel ring:
/// ranks that differ only in their data coordinate, by one, the last
/// wrapping round to the first. A pair is aligned if
///
/// * both GPUs are in one NVLink domain, so their traffic never reaches a
///   NIC, or
/// * both ranks have a NIC and the two NICs are on the same rail.
///
/// The result rounds down. It is 10 000 when there are no pairs, which is
/// when the data-parallel degree is 1. A pair with a rank missing from
/// `ranks` counts as not aligned.
///
/// # Panics
///
/// Panics if a slot names a GPU or NIC that is not from `topology`.
#[must_use]
#[track_caller]
pub fn rail_alignment_bp(topology: &Topology, ranks: &[RankSlot], shape: &ParallelismShape) -> u32 {
    let rail = |slot: &RankSlot| {
        slot.nic.map(|id| match topology.nic(id) {
            Some(nic) => nic.rail(),
            None => panic!("ID {id} does not belong to this topology"),
        })
    };
    let aligned = |a: &RankSlot, b: &RankSlot| {
        topology.same_nvlink_domain(a.gpu, b.gpu)
            || matches!((rail(a), rail(b)), (Some(x), Some(y)) if x == y)
    };

    let (mut pairs, mut kept) = (0u64, 0u64);
    for (a, b) in Axis::of(shape, ParallelDim::Data).pairs(shape.world_size(), true) {
        pairs += 1;
        if let (Some(a), Some(b)) = (ranks.get(a as usize), ranks.get(b as usize)) {
            kept += u64::from(aligned(a, b));
        }
    }
    if pairs == 0 {
        return FULL_SHARE_BP;
    }
    // At most 10 000, so it fits.
    (kept * u64::from(FULL_SHARE_BP) / pairs) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_contiguous() {
        assert_eq!(offsets_for(4, 8, 0), [0, 1, 2, 3]);
        assert_eq!(offsets_for(4, 8, 1), [4, 5, 6, 7]);
        assert_eq!(offsets_for(2, 8, 3), [6, 7]);
        assert_eq!(offsets_for(1, 4, 2), [2]);
        assert_eq!(offsets_for(8, 8, 0), [0, 1, 2, 3, 4, 5, 6, 7]);
        // A node of 6 has one block of 4; the last two GPUs are in none.
        assert_eq!(offsets_for(4, 6, 0), [0, 1, 2, 3]);
    }

    #[test]
    fn a_block_that_does_not_fit_is_empty() {
        assert!(offsets_for(4, 8, 2).is_empty());
        assert!(offsets_for(4, 6, 1).is_empty());
        assert!(offsets_for(9, 8, 0).is_empty());
        assert!(offsets_for(0, 8, 0).is_empty());
        assert!(offsets_for(4, 0, 0).is_empty());
        assert!(offsets_for(4, 8, u32::MAX).is_empty());
    }

    #[test]
    fn blocks_tile_the_node_without_overlap() {
        for (size, node) in [(1, 8), (2, 8), (4, 8), (3, 8), (4, 72), (2, 4), (5, 256)] {
            let blocks = blocks_per_node(size, node);
            assert_eq!(blocks, node / size);
            let all: Vec<u8> = (0..blocks)
                .flat_map(|k| offsets_for(size, node, k))
                .collect();
            let expected: Vec<u8> = (0..blocks * size).map(|o| o as u8).collect();
            assert_eq!(all, expected, "{size} on {node}");
        }
    }

    #[test]
    fn offsets_stop_at_256() {
        assert_eq!(blocks_per_node(1, 1_000), 256);
        assert_eq!(offsets_for(1, 1_000, 255), [255]);
        assert!(offsets_for(1, 1_000, 256).is_empty());
        assert_eq!(blocks_per_node(100, 1_000), 2);
        assert_eq!(offsets_for(100, 1_000, 1).len(), 100);
        assert!(offsets_for(100, 1_000, 2).is_empty());
        assert_eq!(blocks_per_node(0, 8), 0);
    }
}
