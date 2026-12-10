//! Cost formulas against hand-computed nanosecond values.
//!
//! The transfer rule is `x × 8 × 10⁷ / (B × e)` ns, rounded down once.
//! At Leaf defaults (α = 3 000 ns, e = 9 000 bp) and B = 400 000 Mbps the
//! divisor is 400 000 × 9 000 = 3.6 × 10⁹, so `x` bytes take `x / 45` ns.
//! At NVLink defaults (α = 1 000, e = 8 000) and B = 7 200 000 the
//! divisor is 5.76 × 10¹⁰: `x / 720` ns. At Spine defaults (α = 5 000,
//! e = 9 000) and 400 000 Mbps, `x / 45` ns again.

use topsched_model::shape::Collective;
use topsched_perfmodel::calibration::TierParams;
use topsched_perfmodel::collectives::{
    all_gather, all_to_all, best_all_reduce, cost, hierarchical_all_reduce, point_to_point,
    reduce_scatter, ring_all_reduce, transfer_ns, tree_all_reduce, Stage,
};
use topsched_perfmodel::{PerfParams, Tier};

const GIB: u64 = 1 << 30;
const LEAF_MBPS: u64 = 400_000;

fn tier(t: Tier) -> TierParams {
    *PerfParams::default().tier(t)
}

#[test]
fn transfer_rule() {
    // 1 GiB / 45 = 1 073 741 824 / 45 = 23 860 929.42 → 23 860 929.
    assert_eq!(transfer_ns(u128::from(GIB), LEAF_MBPS, 9_000), 23_860_929);
    // 1 000 bytes at 1 Mbps, 100 %: 1 000 × 8 000 = 8 000 000 ns.
    assert_eq!(transfer_ns(1_000, 1, 10_000), 8_000_000);
    assert_eq!(transfer_ns(0, LEAF_MBPS, 9_000), 0);
}

#[test]
fn ring_all_reduce_golden() {
    // n = 8: 2·7·3 000 = 42 000; 14·S/8 = 1 879 048 192 bytes,
    // / 45 = 41 756 626.49 → 41 756 626. Total 41 798 626.
    assert_eq!(
        ring_all_reduce(8, GIB, &tier(Tier::Leaf), LEAF_MBPS),
        41_798_626
    );
    // n = 2: 2 000 + S/720 = 2 000 + 93 206 (64 MiB on NVLink).
    assert_eq!(
        ring_all_reduce(2, 64 << 20, &tier(Tier::Nvlink), 7_200_000),
        95_206
    );
}

#[test]
fn tree_all_reduce_golden() {
    // n = 8: 2·3·3 000 = 18 000; 2·S / 45 = 47 721 858.84 → 47 721 858.
    assert_eq!(
        tree_all_reduce(8, GIB, &tier(Tier::Leaf), LEAF_MBPS),
        47_739_858
    );
    // n = 5: ⌈log2 5⌉ = 3, the same as n = 8.
    assert_eq!(
        tree_all_reduce(5, GIB, &tier(Tier::Leaf), LEAF_MBPS),
        47_739_858
    );
    // n = 2: 2·1·3 000 = 6 000 + 47 721 858.
    assert_eq!(
        tree_all_reduce(2, GIB, &tier(Tier::Leaf), LEAF_MBPS),
        47_727_858
    );
}

#[test]
fn gather_scatter_and_all_to_all_golden() {
    // n = 8: 7·3 000 = 21 000; 7·S/8 = 939 524 096 / 45 = 20 878 313.24.
    let leaf = tier(Tier::Leaf);
    assert_eq!(all_gather(8, GIB, &leaf, LEAF_MBPS), 20_899_313);
    assert_eq!(reduce_scatter(8, GIB, &leaf, LEAF_MBPS), 20_899_313);
    assert_eq!(all_to_all(8, GIB, &leaf, LEAF_MBPS), 20_899_313);
}

#[test]
fn point_to_point_golden() {
    // 3 000 + 23 860 929.
    assert_eq!(
        point_to_point(2, GIB, &tier(Tier::Leaf), LEAF_MBPS),
        23_863_929
    );
}

#[test]
fn one_rank_costs_nothing() {
    let leaf = tier(Tier::Leaf);
    for n in [0, 1] {
        assert_eq!(ring_all_reduce(n, GIB, &leaf, LEAF_MBPS), 0);
        assert_eq!(tree_all_reduce(n, GIB, &leaf, LEAF_MBPS), 0);
        assert_eq!(all_gather(n, GIB, &leaf, LEAF_MBPS), 0);
        assert_eq!(reduce_scatter(n, GIB, &leaf, LEAF_MBPS), 0);
        assert_eq!(all_to_all(n, GIB, &leaf, LEAF_MBPS), 0);
        assert_eq!(point_to_point(n, GIB, &leaf, LEAF_MBPS), 0);
        assert_eq!(best_all_reduce(n, GIB, &leaf, LEAF_MBPS, 0), 0);
    }
}

#[test]
fn best_all_reduce_switches_at_the_threshold() {
    let leaf = tier(Tier::Leaf);
    // Strictly below the threshold: tree.
    assert_eq!(
        best_all_reduce(8, GIB, &leaf, LEAF_MBPS, GIB + 1),
        47_739_858
    );
    // At or above: ring.
    assert_eq!(best_all_reduce(8, GIB, &leaf, LEAF_MBPS, GIB), 41_798_626);
    assert_eq!(best_all_reduce(8, GIB, &leaf, LEAF_MBPS, 0), 41_798_626);
}

#[test]
fn hierarchical_all_reduce_golden() {
    // g = 8 GPUs per domain, m = 4 domains, S = 1 GiB.
    // Reduce-scatter on NVLink: 7·1 000 + (7·S/8)/720
    //   = 7 000 + 1 304 894.58 → 1 311 894.
    // Inter-domain ring of S/8 = 134 217 728 on Spine at 400 000:
    //   6·5 000 + (6·134 217 728/4)/45 = 30 000 + 4 473 924.27 → 4 503 924.
    // All-gather as reduce-scatter: 1 311 894.
    // Total 1 311 894 + 4 503 924 + 1 311 894 = 7 127 712.
    let (nvlink, spine) = (tier(Tier::Nvlink), tier(Tier::Spine));
    let nv = Stage {
        params: &nvlink,
        bandwidth_mbps: 7_200_000,
    };
    let inter = Stage {
        params: &spine,
        bandwidth_mbps: 400_000,
    };
    assert_eq!(
        hierarchical_all_reduce(8, 4, GIB, nv, inter, 1 << 20),
        7_127_712
    );
    // With a 1 GiB threshold the 128 MiB shard goes by tree:
    //   2·2·5 000 + 2·134 217 728/45 = 20 000 + 5 965 232.36 → 5 985 232,
    //   total 1 311 894·2 + 5 985 232 = 8 609 020.
    assert_eq!(
        hierarchical_all_reduce(8, 4, GIB, nv, inter, GIB),
        8_609_020
    );
    // One GPU per domain: only the inter-domain stage remains.
    assert_eq!(
        hierarchical_all_reduce(1, 4, GIB, nv, inter, 0),
        ring_all_reduce(4, GIB, &spine, 400_000)
    );
    assert_eq!(hierarchical_all_reduce(0, 4, GIB, nv, inter, 0), 0);
}

#[test]
fn cost_dispatches_to_each_formula() {
    let leaf = tier(Tier::Leaf);
    let at = |c| cost(c, 8, GIB, &leaf, LEAF_MBPS);
    assert_eq!(at(Collective::AllReduce), 41_798_626);
    assert_eq!(at(Collective::AllGather), 20_899_313);
    assert_eq!(at(Collective::ReduceScatter), 20_899_313);
    assert_eq!(at(Collective::AllToAll), 20_899_313);
    assert_eq!(at(Collective::PointToPoint), 23_863_929);
}

#[test]
fn zero_bandwidth_saturates() {
    let leaf = tier(Tier::Leaf);
    assert_eq!(ring_all_reduce(8, GIB, &leaf, 0), u64::MAX);
    assert_eq!(ring_all_reduce(8, 0, &leaf, 0), 42_000);
}

#[test]
fn costs_grow_with_size_and_ranks() {
    let leaf = tier(Tier::Leaf);
    for c in [
        Collective::AllReduce,
        Collective::AllGather,
        Collective::ReduceScatter,
        Collective::AllToAll,
    ] {
        let mut last = 0;
        for n in 2..64 {
            let t = cost(c, n, GIB, &leaf, LEAF_MBPS);
            assert!(t >= last, "{c:?} n={n}");
            last = t;
        }
        assert!(cost(c, 8, GIB, &leaf, LEAF_MBPS) > cost(c, 8, GIB / 2, &leaf, LEAF_MBPS));
    }
}
