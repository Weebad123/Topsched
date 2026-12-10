//! Alpha–beta cost formulas for collectives.
//!
//! For `n` ranks moving `S` bytes each, with per-step latency `α`,
//! per-GPU bandwidth `B` (Mbps) and efficiency `e` (basis points):
//!
//! | Collective | Latency | Bytes transferred |
//! | --- | --- | --- |
//! | [`ring_all_reduce`] | 2(n−1)·α | 2(n−1)·S/n |
//! | [`tree_all_reduce`] | 2·⌈log2 n⌉·α | 2·S |
//! | [`all_gather`], [`reduce_scatter`] | (n−1)·α | (n−1)·S/n |
//! | [`all_to_all`] | (n−1)·α | (n−1)·S/n |
//! | [`point_to_point`] | α | S |
//!
//! # The transfer-time rule
//!
//! Moving `x` bytes at `B` Mbps with efficiency `e` takes
//!
//! ```text
//! x × 8 000 × 10 000 / (B × e)   nanoseconds, rounded down
//! ```
//!
//! since `x` bytes are `8x` bits and `B` Mbps is `B / 1 000` bits per ns.
//! A fractional size `k·S/n` is priced as one expression,
//! `k·S × 8 × 10⁷ / (n × B × e)`, so it is rounded once, at the end.
//!
//! With zero bandwidth or zero efficiency, moving any bytes takes forever:
//! the time saturates. Every formula returns 0 for `n ≤ 1`, and saturates
//! at `u64::MAX`.

use topsched_model::shape::Collective;

use crate::calibration::TierParams;

/// Nanoseconds per byte at 1 Mbps and full efficiency, times 10 000:
/// `8 bits × 1 000 ns/µs × 10 000 bp`.
const NS_SCALE: u128 = 8 * 1_000 * 10_000;

/// The shape of a collective's cost: `alpha_steps · α` plus the transfer
/// of `bytes_num · S / bytes_den` bytes.
///
/// This is what [`crate::calibration::fit`] divides samples by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RanksFactor {
    /// Latency steps.
    pub alpha_steps: u64,
    /// Numerator of the multiple of `S` transferred.
    pub bytes_num: u64,
    /// Denominator of the multiple of `S` transferred. Never zero.
    pub bytes_den: u64,
}

impl RanksFactor {
    const NONE: Self = Self {
        alpha_steps: 0,
        bytes_num: 0,
        bytes_den: 1,
    };

    /// The cost of moving `bytes` with this factor.
    #[must_use]
    pub fn cost(&self, bytes: u64, params: &TierParams, bandwidth_mbps: u64) -> u64 {
        let latency = u128::from(self.alpha_steps) * u128::from(params.alpha_ns);
        let moved = u128::from(self.bytes_num) * u128::from(bytes);
        let transfer = transfer_frac(
            moved,
            u128::from(self.bytes_den),
            bandwidth_mbps,
            params.efficiency_bp,
        );
        saturate(latency.saturating_add(transfer))
    }
}

/// `⌈log2 n⌉` for `n ≥ 1`.
fn ceil_log2(n: u32) -> u64 {
    if n <= 1 {
        0
    } else {
        u64::from(u32::BITS - (n - 1).leading_zeros())
    }
}

/// The cost factor of `collective` on `n` ranks. All-reduce is priced as
/// a tree when `tree` is true and as a ring otherwise.
#[must_use]
pub fn ranks_factor(collective: Collective, n: u32, tree: bool) -> RanksFactor {
    if n <= 1 {
        return RanksFactor::NONE;
    }
    let (n, n1) = (u64::from(n), u64::from(n) - 1);
    match collective {
        Collective::AllReduce if tree => RanksFactor {
            alpha_steps: 2 * ceil_log2(n as u32),
            bytes_num: 2,
            bytes_den: 1,
        },
        Collective::AllReduce => RanksFactor {
            alpha_steps: 2 * n1,
            bytes_num: 2 * n1,
            bytes_den: n,
        },
        Collective::AllGather | Collective::ReduceScatter | Collective::AllToAll => RanksFactor {
            alpha_steps: n1,
            bytes_num: n1,
            bytes_den: n,
        },
        Collective::PointToPoint => RanksFactor {
            alpha_steps: 1,
            bytes_num: 1,
            bytes_den: 1,
        },
    }
}

fn saturate(ns: u128) -> u64 {
    u64::try_from(ns).unwrap_or(u64::MAX)
}

/// `num / den` bytes at `b_mbps` and `e_bp`, in nanoseconds, rounded
/// down once. Saturates on overflow, and when `num > 0` with no bandwidth.
fn transfer_frac(num: u128, den: u128, b_mbps: u64, e_bp: u32) -> u128 {
    if num == 0 {
        return 0;
    }
    let rate = u128::from(b_mbps) * u128::from(e_bp);
    let Some(divisor) = den.checked_mul(rate).filter(|&d| d > 0) else {
        return u128::MAX;
    };
    match num.checked_mul(NS_SCALE) {
        Some(scaled) => scaled / divisor,
        // Only for absurd sizes: lose some precision rather than saturate.
        None => (num / divisor).saturating_mul(NS_SCALE),
    }
}

/// The time to move `bytes` at `b_mbps` with efficiency `e_bp`, in
/// nanoseconds: `bytes × 8 × 10⁷ / (b_mbps × e_bp)`, rounded down.
///
/// Zero for zero bytes; `u128::MAX` for nonzero bytes with zero bandwidth
/// or efficiency.
#[must_use]
pub fn transfer_ns(bytes: u128, b_mbps: u64, e_bp: u32) -> u128 {
    transfer_frac(bytes, 1, b_mbps, e_bp)
}

/// Ring all-reduce: `2(n−1)·α + transfer(2(n−1)·S/n)`.
#[must_use]
pub fn ring_all_reduce(n: u32, bytes: u64, params: &TierParams, bandwidth_mbps: u64) -> u64 {
    ranks_factor(Collective::AllReduce, n, false).cost(bytes, params, bandwidth_mbps)
}

/// Tree all-reduce: `2·⌈log2 n⌉·α + transfer(2·S)`.
#[must_use]
pub fn tree_all_reduce(n: u32, bytes: u64, params: &TierParams, bandwidth_mbps: u64) -> u64 {
    ranks_factor(Collective::AllReduce, n, true).cost(bytes, params, bandwidth_mbps)
}

/// All-gather: `(n−1)·α + transfer((n−1)·S/n)`.
#[must_use]
pub fn all_gather(n: u32, bytes: u64, params: &TierParams, bandwidth_mbps: u64) -> u64 {
    ranks_factor(Collective::AllGather, n, false).cost(bytes, params, bandwidth_mbps)
}

/// Reduce-scatter: `(n−1)·α + transfer((n−1)·S/n)`.
#[must_use]
pub fn reduce_scatter(n: u32, bytes: u64, params: &TierParams, bandwidth_mbps: u64) -> u64 {
    ranks_factor(Collective::ReduceScatter, n, false).cost(bytes, params, bandwidth_mbps)
}

/// All-to-all: `(n−1)·α + transfer((n−1)·S/n)`.
#[must_use]
pub fn all_to_all(n: u32, bytes: u64, params: &TierParams, bandwidth_mbps: u64) -> u64 {
    ranks_factor(Collective::AllToAll, n, false).cost(bytes, params, bandwidth_mbps)
}

/// Point-to-point between two ranks: `α + transfer(S)`. Zero when `n ≤ 1`,
/// as there is no one to send to.
#[must_use]
pub fn point_to_point(n: u32, bytes: u64, params: &TierParams, bandwidth_mbps: u64) -> u64 {
    ranks_factor(Collective::PointToPoint, n, false).cost(bytes, params, bandwidth_mbps)
}

/// Whether an all-reduce of `bytes` should use the tree algorithm:
/// strictly below `tree_threshold_bytes`.
#[must_use]
pub fn prefers_tree(bytes: u64, tree_threshold_bytes: u64) -> bool {
    bytes < tree_threshold_bytes
}

/// All-reduce with the algorithm [`prefers_tree`] picks: tree below
/// `tree_threshold_bytes`, ring otherwise.
#[must_use]
pub fn best_all_reduce(
    n: u32,
    bytes: u64,
    params: &TierParams,
    bandwidth_mbps: u64,
    tree_threshold_bytes: u64,
) -> u64 {
    if prefers_tree(bytes, tree_threshold_bytes) {
        tree_all_reduce(n, bytes, params, bandwidth_mbps)
    } else {
        ring_all_reduce(n, bytes, params, bandwidth_mbps)
    }
}

/// One side of a hierarchical all-reduce: a tier's parameters and the
/// bandwidth available on it.
#[derive(Clone, Copy, Debug)]
pub struct Stage<'a> {
    /// The tier's latency and efficiency.
    pub params: &'a TierParams,
    /// Per-GPU bandwidth, in megabits per second.
    pub bandwidth_mbps: u64,
}

/// Hierarchical all-reduce over `m` NVLink domains of `g` ranks each:
///
/// 1. reduce-scatter of `S` across the `g` ranks of each domain, on `nvlink`;
/// 2. [`best_all_reduce`] of `⌊S/g⌋` across the `m` domains, on `inter`;
/// 3. all-gather of `S` across the `g` ranks of each domain, on `nvlink`.
///
/// Saturates at `u64::MAX`. With `g = 0` the group is empty and costs 0.
#[must_use]
pub fn hierarchical_all_reduce(
    g: u32,
    m: u32,
    bytes: u64,
    nvlink: Stage<'_>,
    inter: Stage<'_>,
    tree_threshold_bytes: u64,
) -> u64 {
    if g == 0 {
        return 0;
    }
    let shard = bytes / u64::from(g);
    reduce_scatter(g, bytes, nvlink.params, nvlink.bandwidth_mbps)
        .saturating_add(best_all_reduce(
            m,
            shard,
            inter.params,
            inter.bandwidth_mbps,
            tree_threshold_bytes,
        ))
        .saturating_add(all_gather(g, bytes, nvlink.params, nvlink.bandwidth_mbps))
}

/// The cost of `collective` on `n` ranks moving `bytes` each, with one
/// tier's parameters and bandwidth. All-reduce is priced as a ring; use
/// [`best_all_reduce`] to let the size pick the algorithm.
#[must_use]
pub fn cost(
    collective: Collective,
    n: u32,
    bytes: u64,
    tier_params: &TierParams,
    bandwidth_mbps: u64,
) -> u64 {
    match collective {
        Collective::AllReduce => ring_all_reduce(n, bytes, tier_params, bandwidth_mbps),
        Collective::AllGather => all_gather(n, bytes, tier_params, bandwidth_mbps),
        Collective::ReduceScatter => reduce_scatter(n, bytes, tier_params, bandwidth_mbps),
        Collective::AllToAll => all_to_all(n, bytes, tier_params, bandwidth_mbps),
        Collective::PointToPoint => point_to_point(n, bytes, tier_params, bandwidth_mbps),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceil_log2_small_values() {
        let got: Vec<u64> = (1..=9).map(ceil_log2).collect();
        assert_eq!(got, [0, 1, 2, 2, 3, 3, 3, 3, 4]);
        assert_eq!(ceil_log2(u32::MAX), 32);
    }

    #[test]
    fn transfer_of_a_fraction_rounds_once() {
        // 1 byte × 1/3 at 1 Mbps, 100 %: 8 000 / 3 = 2 666.67 → 2 666.
        // Rounding the size first would give 0 bytes and 0 ns.
        assert_eq!(transfer_frac(1, 3, 1, 10_000), 2_666);
    }

    #[test]
    fn transfer_with_no_rate_saturates() {
        assert_eq!(transfer_ns(1, 0, 10_000), u128::MAX);
        assert_eq!(transfer_ns(1, 1, 0), u128::MAX);
        assert_eq!(transfer_ns(0, 0, 0), 0);
    }

    #[test]
    fn huge_transfers_do_not_panic() {
        let t = transfer_ns(u128::MAX, 1, 1);
        assert_eq!(t, u128::MAX);
        let p = TierParams {
            alpha_ns: u64::MAX,
            efficiency_bp: 1,
        };
        assert_eq!(ring_all_reduce(u32::MAX, u64::MAX, &p, 1), u64::MAX);
    }
}
