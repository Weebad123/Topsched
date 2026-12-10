//! Per-step communication time of a placed job.
//!
//! # Rank layout
//!
//! Rank `r` of a job with shape `(tp, pp, dp, cp)` has coordinates
//!
//! ```text
//! r = tp_i + tp × (cp_i + cp × (dp_i + dp × pp_i))
//! ```
//!
//! so tensor varies fastest and pipeline slowest; `ranks[r]` is its GPU.
//!
//! # Groups
//!
//! A dimension's groups are the sets of ranks that differ only in that
//! dimension's coordinate:
//!
//! | Dimension | Varies | Stride between members | Size |
//! | --- | --- | --- | --- |
//! | Tensor | `tp_i` | 1 | `tp` |
//! | Context | `cp_i` | `tp` | `cp` |
//! | Data | `dp_i` | `tp × cp` | `dp` |
//! | Expert | `dp_i`, in blocks of `ep` | `tp × cp` | `ep` |
//! | Pipeline | `pp_i` | `tp × cp × dp` | `pp` |
//!
//! Expert groups split each data group into `dp / ep` runs of `ep`
//! consecutive data ranks. Groups are numbered from 0 in order of their
//! lowest rank; [`GroupRef::index`] is that number.
//!
//! # Costing a group
//!
//! * **Point-to-point** (the pipeline's default) connects member `k` to
//!   member `k + 1`. The group's time is the largest
//!   [`point_to_point`] time over those pairs, each on its own path.
//! * **Every other collective** runs as a ring over the members in rank
//!   order, closing back to the first. The ring's bandwidth is the least
//!   [`PathClass::bandwidth_mbps`] over neighbouring pairs and its tier is
//!   the slowest of their tiers.
//!   * An **all-reduce** on a group that spans more than one NVLink
//!     domain uses [`hierarchical_all_reduce`] when
//!     [`PerfParams::hierarchical`] is set and every domain the group
//!     touches holds the same number `g` of its members. The NVLink stages
//!     use the smallest NVLink bandwidth among the members; the
//!     inter-domain stage uses the slowest tier and least bandwidth over
//!     the ring pairs that cross domains.
//!   * Otherwise an all-reduce is a flat [`best_all_reduce`] at the
//!     ring's tier and bandwidth: a ring, or a tree for sizes below
//!     [`PerfParams::tree_threshold_bytes`].
//!   * Other collectives use [`cost`] at the ring's tier and bandwidth.
//!
//! A dimension's [`DimCost`] holds the largest group time, the slowest
//! tier and the least bandwidth seen over all its groups. Dimensions of
//! degree 1, and those with no profile entry or zero bytes, are left out.
//!
//! [`PathClass::bandwidth_mbps`]: crate::links::PathClass::bandwidth_mbps
//! [`PerfParams::hierarchical`]: crate::PerfParams::hierarchical
//! [`PerfParams::tree_threshold_bytes`]: crate::PerfParams::tree_threshold_bytes

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use topsched_model::ids::GpuId;
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};

use crate::collectives::{best_all_reduce, cost, hierarchical_all_reduce, point_to_point, Stage};
use crate::links::{PerfContext, Tier};
use crate::PerfError;

/// The cost of one parallelism dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DimCost {
    /// The slowest group's time per step, in nanoseconds.
    pub time_ns: u64,
    /// The slowest tier any group's traffic crosses.
    pub worst_tier: Tier,
    /// The least per-GPU bandwidth any group's traffic gets, in Mbps.
    pub bottleneck_mbps: u64,
}

/// One group of one dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GroupRef {
    /// The dimension.
    pub dim: ParallelDim,
    /// The group's number within the dimension; see the
    /// [module documentation](self).
    pub index: u32,
}

/// The estimated communication time of one step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepEstimate {
    /// Per costed dimension: its time and bottleneck.
    pub per_dim: BTreeMap<ParallelDim, DimCost>,
    /// The sum of the dimensions' times, saturating at `u64::MAX`.
    pub total_ns: u64,
    /// Groups with a Spine or Core pair whose path is oversubscribed
    /// (worse than 1:1), sorted by dimension and then index.
    pub oversubscribed_groups: Vec<GroupRef>,
}

/// How much slower `b` is than `a`, in basis points of `a`:
/// `(b.total − a.total) × 10 000 / a.total`, rounded toward zero.
/// Negative when `b` is faster; 0 when `a.total` is 0. Saturates at the
/// `i64` range.
#[must_use]
pub fn compare_bp(a: &StepEstimate, b: &StepEstimate) -> i64 {
    if a.total_ns == 0 {
        return 0;
    }
    let diff = i128::from(b.total_ns) - i128::from(a.total_ns);
    let bp = diff * 10_000 / i128::from(a.total_ns);
    i64::try_from(bp).unwrap_or(if bp < 0 { i64::MIN } else { i64::MAX })
}

/// Estimates one step of `comm` for `shape` placed on `ranks`.
///
/// A convenience wrapper that builds a fresh [`Estimator`]; reuse an
/// `Estimator` to avoid reallocating its buffers on every call.
///
/// # Errors
///
/// As [`Estimator::estimate`].
pub fn estimate(
    ctx: &PerfContext,
    shape: &ParallelismShape,
    comm: &CommProfile,
    ranks: &[GpuId],
) -> Result<StepEstimate, PerfError> {
    Estimator::new(ctx).estimate(shape, comm, ranks)
}

/// Buffers reused across estimates.
#[derive(Clone, Debug, Default)]
struct Scratch {
    /// One bit per GPU of the topology: seen in the current placement.
    seen: Vec<u64>,
    /// NVLink domains of one group's members.
    domains: Vec<u32>,
    /// Oversubscribed groups found so far.
    oversubscribed: Vec<GroupRef>,
}

/// Makes estimates against one [`PerfContext`], keeping its working
/// buffers between calls.
///
/// After the first call on a placement of a given size, later calls
/// allocate only the [`StepEstimate`] they return.
#[derive(Clone, Debug)]
pub struct Estimator<'a> {
    ctx: &'a PerfContext,
    scratch: Scratch,
}

/// How one dimension's groups lie over the rank space.
#[derive(Clone, Copy, Debug)]
struct Axis {
    /// Rank distance between consecutive members.
    stride: usize,
    /// Length of the dimension's coordinate axis.
    len: usize,
    /// Members per group; divides `len`.
    size: usize,
}

impl Axis {
    fn of(shape: &ParallelismShape, dim: ParallelDim) -> Self {
        let (tp, cp, dp, pp) = (
            shape.tp() as usize,
            shape.cp() as usize,
            shape.dp() as usize,
            shape.pp() as usize,
        );
        let (stride, len, size) = match dim {
            ParallelDim::Tensor => (1, tp, tp),
            ParallelDim::Context => (tp, cp, cp),
            ParallelDim::Data => (tp * cp, dp, dp),
            ParallelDim::Expert => (tp * cp, dp, shape.ep() as usize),
            ParallelDim::Pipeline => (tp * cp * dp, pp, pp),
        };
        Self { stride, len, size }
    }

    /// The first rank of every group, in increasing order.
    fn starts(self, world: usize) -> impl Iterator<Item = usize> {
        let outer = world / (self.stride * self.len);
        (0..outer).flat_map(move |o| {
            (0..self.len / self.size).flat_map(move |block| {
                (0..self.stride).map(move |i| i + self.stride * (block * self.size + self.len * o))
            })
        })
    }
}

/// What a group of one dimension costs.
#[derive(Clone, Copy, Debug)]
struct GroupCost {
    time_ns: u64,
    tier: Tier,
    bandwidth_mbps: u64,
    oversubscribed: bool,
}

impl<'a> Estimator<'a> {
    /// Creates an estimator with empty buffers.
    #[must_use]
    pub fn new(ctx: &'a PerfContext) -> Self {
        Self {
            ctx,
            scratch: Scratch::default(),
        }
    }

    /// The context estimates are made against.
    #[must_use]
    pub fn context(&self) -> &'a PerfContext {
        self.ctx
    }

    /// Estimates one step of `comm` for `shape` placed on `ranks`, where
    /// `ranks[r]` is the GPU of rank `r`. See the
    /// [module documentation](self) for the model.
    ///
    /// # Errors
    ///
    /// * [`PerfError::EmptyGroup`] if `ranks` is empty.
    /// * [`PerfError::ShapeMismatch`] if `ranks.len()` is not the
    ///   shape's world size.
    /// * [`PerfError::InvalidParams`] if a GPU is not in the topology.
    /// * [`PerfError::DuplicateGpu`] if a GPU appears twice.
    /// * [`PerfError::Unreachable`] if two GPUs that must talk cannot.
    pub fn estimate(
        &mut self,
        shape: &ParallelismShape,
        comm: &CommProfile,
        ranks: &[GpuId],
    ) -> Result<StepEstimate, PerfError> {
        self.check_placement(shape, ranks)?;
        self.scratch.oversubscribed.clear();

        let mut per_dim = BTreeMap::new();
        let mut total_ns = 0_u64;
        for (&dim, entry) in comm.entries() {
            if shape.degree(dim) <= 1 || entry.bytes_per_step == 0 {
                continue;
            }
            let dim_cost = self.dimension(shape, dim, entry, ranks)?;
            total_ns = total_ns.saturating_add(dim_cost.time_ns);
            per_dim.insert(dim, dim_cost);
        }
        // Dimensions are visited in order and groups by index, so the
        // list is already sorted.
        Ok(StepEstimate {
            per_dim,
            total_ns,
            oversubscribed_groups: self.scratch.oversubscribed.clone(),
        })
    }

    fn check_placement(
        &mut self,
        shape: &ParallelismShape,
        ranks: &[GpuId],
    ) -> Result<(), PerfError> {
        if ranks.is_empty() {
            return Err(PerfError::EmptyGroup);
        }
        let world = shape.world_size();
        if ranks.len() != world as usize {
            return Err(PerfError::ShapeMismatch {
                expected: world,
                got: u32::try_from(ranks.len()).unwrap_or(u32::MAX),
            });
        }
        let gpus = self.ctx.gpu_count();
        if let Some(foreign) = ranks.iter().find(|g| g.get() as usize >= gpus) {
            return Err(PerfError::InvalidParams(format!(
                "GPU {foreign} is not in the topology"
            )));
        }

        let words = gpus.div_ceil(64);
        let seen = &mut self.scratch.seen;
        if seen.len() < words {
            seen.resize(words, 0);
        }
        let mut duplicate = None;
        for &gpu in ranks {
            let (word, bit) = (gpu.get() as usize / 64, gpu.get() % 64);
            if seen[word] & (1_u64 << bit) != 0 {
                duplicate = Some(gpu);
                break;
            }
            seen[word] |= 1_u64 << bit;
        }
        // Leave the bitmap clear for the next call.
        for &gpu in ranks {
            seen[gpu.get() as usize / 64] = 0;
        }
        duplicate.map_or(Ok(()), |gpu| Err(PerfError::DuplicateGpu(gpu)))
    }

    fn dimension(
        &mut self,
        shape: &ParallelismShape,
        dim: ParallelDim,
        entry: &CommEntry,
        ranks: &[GpuId],
    ) -> Result<DimCost, PerfError> {
        let axis = Axis::of(shape, dim);
        let mut out = DimCost {
            time_ns: 0,
            worst_tier: Tier::Nvlink,
            bottleneck_mbps: u64::MAX,
        };
        for (index, start) in axis.starts(ranks.len()).enumerate() {
            let members = Members {
                ranks,
                start,
                stride: axis.stride,
                size: axis.size,
            };
            let group = if entry.collective == Collective::PointToPoint {
                self.pairs(members, entry.bytes_per_step)?
            } else {
                self.ring(members, entry.collective, entry.bytes_per_step)?
            };
            out.time_ns = out.time_ns.max(group.time_ns);
            out.worst_tier = out.worst_tier.max(group.tier);
            out.bottleneck_mbps = out.bottleneck_mbps.min(group.bandwidth_mbps);
            if group.oversubscribed {
                self.scratch.oversubscribed.push(GroupRef {
                    dim,
                    // Group counts are below the u32 world size.
                    index: index as u32,
                });
            }
        }
        Ok(out)
    }

    /// Point-to-point from each member to the next.
    fn pairs(&self, members: Members<'_>, bytes: u64) -> Result<GroupCost, PerfError> {
        let mut out = GroupCost {
            time_ns: 0,
            tier: Tier::Nvlink,
            bandwidth_mbps: u64::MAX,
            oversubscribed: false,
        };
        for k in 0..members.size - 1 {
            let path = self.ctx.path(members.get(k), members.get(k + 1))?;
            let time = point_to_point(
                2,
                bytes,
                self.ctx.tier_params(path.tier),
                path.bandwidth_mbps,
            );
            out.time_ns = out.time_ns.max(time);
            out.tier = out.tier.max(path.tier);
            out.bandwidth_mbps = out.bandwidth_mbps.min(path.bandwidth_mbps);
            out.oversubscribed |= path.is_oversubscribed();
        }
        Ok(out)
    }

    /// A ring collective over the members in rank order.
    fn ring(
        &mut self,
        members: Members<'_>,
        collective: Collective,
        bytes: u64,
    ) -> Result<GroupCost, PerfError> {
        let n = members.size;
        let mut tier = Tier::Nvlink;
        let mut bandwidth = u64::MAX;
        let mut oversubscribed = false;
        // Over the pairs that cross NVLink domains only.
        let mut inter_tier = Tier::Nvlink;
        let mut inter_bandwidth = u64::MAX;
        for k in 0..n {
            let path = self.ctx.path(members.get(k), members.get((k + 1) % n))?;
            tier = tier.max(path.tier);
            bandwidth = bandwidth.min(path.bandwidth_mbps);
            oversubscribed |= path.is_oversubscribed();
            if path.tier != Tier::Nvlink {
                inter_tier = inter_tier.max(path.tier);
                inter_bandwidth = inter_bandwidth.min(path.bandwidth_mbps);
            }
        }
        let size = n as u32;
        let params = self.ctx.params();

        let time_ns = if collective != Collective::AllReduce {
            cost(collective, size, bytes, params.tier(tier), bandwidth)
        } else if let Some((g, m)) = (tier != Tier::Nvlink && params.hierarchical)
            .then(|| self.even_split(members))
            .flatten()
        {
            let nvlink_mbps = (0..n)
                .filter_map(|k| self.ctx.nvlink_bandwidth(members.get(k)))
                .min()
                .unwrap_or(0);
            hierarchical_all_reduce(
                g,
                m,
                bytes,
                Stage {
                    params: params.tier(Tier::Nvlink),
                    bandwidth_mbps: nvlink_mbps,
                },
                Stage {
                    params: params.tier(inter_tier),
                    bandwidth_mbps: inter_bandwidth,
                },
                params.tree_threshold_bytes,
            )
        } else {
            best_all_reduce(
                size,
                bytes,
                params.tier(tier),
                bandwidth,
                params.tree_threshold_bytes,
            )
        };

        Ok(GroupCost {
            time_ns,
            tier,
            bandwidth_mbps: bandwidth,
            oversubscribed,
        })
    }

    /// `(g, m)` if the members fill `m` NVLink domains with `g` each.
    fn even_split(&mut self, members: Members<'_>) -> Option<(u32, u32)> {
        let domains = &mut self.scratch.domains;
        domains.clear();
        domains.extend((0..members.size).map(|k| self.ctx.nvlink_domain_raw(members.get(k))));
        domains.sort_unstable();
        let mut runs = domains.chunk_by(|a, b| a == b);
        let g = runs.next()?.len();
        let mut m = 1;
        for run in runs {
            if run.len() != g {
                return None;
            }
            m += 1;
        }
        Some((g as u32, m))
    }
}

/// The members of one group: `ranks[start + k × stride]` for `k < size`.
#[derive(Clone, Copy, Debug)]
struct Members<'r> {
    ranks: &'r [GpuId],
    start: usize,
    stride: usize,
    size: usize,
}

impl Members<'_> {
    fn get(&self, k: usize) -> GpuId {
        self.ranks[self.start + k * self.stride]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn starts(shape: (u32, u32, u32, u32, u32), dim: ParallelDim) -> Vec<usize> {
        let (tp, pp, dp, ep, cp) = shape;
        let shape = ParallelismShape::new(tp, pp, dp, ep, cp).unwrap();
        Axis::of(&shape, dim)
            .starts(shape.world_size() as usize)
            .collect()
    }

    #[test]
    fn group_starts_follow_the_rank_layout() {
        // tp = 2, cp = 2, dp = 4 (ep = 2), pp = 2: 32 ranks.
        let shape = (2, 2, 4, 2, 2);
        let tensor: Vec<usize> = (0..16).map(|g| g * 2).collect();
        assert_eq!(starts(shape, ParallelDim::Tensor), tensor);
        // Context: stride 2, axis 2; groups start at tp_i + 4·(dp, pp).
        let context: Vec<usize> = (0..8).flat_map(|o| [4 * o, 4 * o + 1]).collect();
        assert_eq!(starts(shape, ParallelDim::Context), context);
        // Data: stride 4, axis 4; one block per pipeline stage.
        assert_eq!(
            starts(shape, ParallelDim::Data),
            [0, 1, 2, 3, 16, 17, 18, 19]
        );
        // Expert: blocks of 2 data ranks.
        assert_eq!(
            starts(shape, ParallelDim::Expert),
            [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
        );
        // Pipeline: stride 16, one group per (tp, cp, dp) coordinate.
        let pipeline: Vec<usize> = (0..16).collect();
        assert_eq!(starts(shape, ParallelDim::Pipeline), pipeline);
    }

    #[test]
    fn every_rank_is_in_exactly_one_group_per_dimension() {
        let shape = ParallelismShape::new(4, 3, 6, 3, 2).unwrap();
        let world = shape.world_size() as usize;
        for dim in ParallelDim::ALL {
            let axis = Axis::of(&shape, dim);
            let mut hits = vec![0; world];
            for start in axis.starts(world) {
                for k in 0..axis.size {
                    hits[start + k * axis.stride] += 1;
                }
            }
            assert!(hits.iter().all(|&h| h == 1), "{dim:?}");
        }
    }

    #[test]
    fn compare_bp_is_signed_and_safe() {
        let with = |total_ns| StepEstimate {
            per_dim: BTreeMap::new(),
            total_ns,
            oversubscribed_groups: Vec::new(),
        };
        assert_eq!(compare_bp(&with(1_000), &with(1_500)), 5_000);
        assert_eq!(compare_bp(&with(1_000), &with(500)), -5_000);
        assert_eq!(compare_bp(&with(3), &with(4)), 3_333);
        assert_eq!(compare_bp(&with(0), &with(4)), 0);
        assert_eq!(compare_bp(&with(1), &with(u64::MAX)), i64::MAX);
    }
}
