//! What a run is measured by.
//!
//! | Item | What it is |
//! | --- | --- |
//! | [`Histogram`] | Times in milliseconds, in log-linear buckets: quantiles within 1 / 128 of the truth. |
//! | [`Metrics`] | Everything a run counts: the time of every GPU, a sample of the cluster every so often, what became of every workload and every placement, and counters. |
//! | [`Summary`] | What it comes to at the end: utilisation, goodput, waits, completion times, fairness. |
//! | [`Conservation`] | The check that no GPU-millisecond was counted twice or not at all. |
//!
//! Everything here is integers. Ratios are in basis points, times in
//! milliseconds, and GPU time in GPU-milliseconds: two runs of one
//! scenario give the same numbers to the last digit, on every machine.
//!
//! # The time of a GPU
//!
//! At every moment a GPU is in exactly one of three states:
//!
//! * **down**: its health excludes it — its own, its host's, or
//!   whatever else it inherits;
//! * **allocated**: it is not down, and an allocation holds it, as a
//!   rank or a spare, from Committed until Released;
//! * **free**: neither.
//!
//! [`Metrics`] is told when a GPU is taken, given up, goes down or
//! comes back, and keeps for every GPU how long it was in each state.
//! So for every GPU, and whatever happened to it,
//!
//! ```text
//! free + allocated + down = the time of the run
//! ```
//!
//! exactly, and over the cluster `free + allocated + down = GPUs × the
//! time of the run`. Beside the per-GPU sums the cluster's counts of
//! GPUs in each state are integrated over time, which is another way
//! to the same three totals; [`Conservation`] holds the two against
//! each other.
//!
//! ```
//! use topsched_simulator::metrics::{Hold, Metrics};
//! use topsched_simulator::topsched_core::model::ids::GpuId;
//!
//! let mut metrics = Metrics::new(4);
//! let gpu = GpuId::new(2);
//! metrics.set_hold(gpu, Hold::Starting, 1_000);
//! metrics.set_hold(gpu, Hold::Running, 1_500);
//! metrics.set_down(gpu, true, 4_000);
//! metrics.advance(10_000);
//! let conservation = metrics.conservation();
//! assert!(conservation.holds());
//! assert_eq!(conservation.allocated_ms, 3_000);
//! assert_eq!(conservation.down_ms, 6_000);
//! assert_eq!(conservation.free_ms, 4 * 10_000 - 9_000);
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use topsched_core::model::ids::{GpuId, WorkloadId};
use topsched_core::model::workload::WorkloadKind;

use crate::workload::jobs::JobAccounting;

/// All of something, in basis points.
const FULL_BP: u64 = 10_000;

// ---------------------------------------------------------------------
// The histogram
// ---------------------------------------------------------------------

/// The largest value a [`Histogram`] tells apart: 30 days, in
/// milliseconds. Larger values are counted with it.
pub const HISTOGRAM_MAX: u64 = 30 * 24 * 60 * 60 * 1_000;

/// Values below this have a bucket each.
const EXACT_BELOW: u64 = 256;

/// The buckets of each power of two from [`EXACT_BELOW`] on.
const PER_OCTAVE: usize = 128;

/// How many buckets a [`Histogram`] has.
const BUCKETS: usize = bucket_of(HISTOGRAM_MAX) + 1;

/// The bucket `value` falls in.
const fn bucket_of(value: u64) -> usize {
    let value = if value > HISTOGRAM_MAX {
        HISTOGRAM_MAX
    } else {
        value
    };
    if value < EXACT_BELOW {
        return value as usize;
    }
    // The highest bit, and the seven below it.
    let exponent = 63 - value.leading_zeros() as usize;
    let within = (value >> (exponent - 7)) as usize - PER_OCTAVE;
    EXACT_BELOW as usize + (exponent - 8) * PER_OCTAVE + within
}

/// The smallest and the largest value that fall in `bucket`.
const fn bounds_of(bucket: usize) -> (u64, u64) {
    if bucket < EXACT_BELOW as usize {
        return (bucket as u64, bucket as u64);
    }
    let above = bucket - EXACT_BELOW as usize;
    let shift = above / PER_OCTAVE + 1;
    let low = ((above % PER_OCTAVE + PER_OCTAVE) as u64) << shift;
    (low, low + (1 << shift) - 1)
}

/// A histogram of times in milliseconds, in log-linear buckets, as an
/// HDR histogram has them, for two significant decimal digits.
///
/// Values up to 255 have a bucket each. From there on every power of
/// two is cut into 128 buckets of one width: 256 to 511 in twos, 512
/// to 1 023 in fours, and so on up to [`HISTOGRAM_MAX`], 30 days. A
/// bucket is therefore never wider than 1 / 128 of the values in it,
/// 0.79 %.
///
/// # What is exact and what is not
///
/// [`count`](Self::count), [`sum`](Self::sum), [`min`](Self::min) and
/// [`max`](Self::max) are exact. A [`quantile`](Self::quantile) is
/// the largest value of the bucket the sample of that rank fell in,
/// and never above the largest sample: it is at or above the true
/// quantile `q`, by less than `q / 128`, and it *is* `q` wherever `q`
/// is below 256, and for the largest sample. Values above 30 days are
/// counted in the last bucket: a quantile that falls on one of them,
/// short of the largest, is given as that bucket's end.
///
/// ```
/// use topsched_simulator::metrics::Histogram;
///
/// let mut waits = Histogram::new();
/// for ms in 1..=1_000 {
///     waits.record(ms);
/// }
/// assert_eq!(waits.quantile(5_000), Some(501)); // 500, in the bucket 500–501
/// assert_eq!(waits.quantile(9_900), Some(991)); // 990, in the bucket 988–991
/// assert_eq!((waits.min(), waits.max()), (Some(1), Some(1_000)));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "HistogramRepr", into = "HistogramRepr")]
pub struct Histogram {
    counts: Vec<u64>,
    count: u64,
    sum: u128,
    min: u64,
    max: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self::new()
    }
}

impl Histogram {
    /// An empty histogram.
    #[must_use]
    pub fn new() -> Self {
        Self {
            counts: vec![0; BUCKETS],
            count: 0,
            sum: 0,
            min: u64::MAX,
            max: 0,
        }
    }

    /// Counts `value`.
    pub fn record(&mut self, value: u64) {
        self.record_n(value, 1);
    }

    /// Counts `value` `times` times.
    pub fn record_n(&mut self, value: u64, times: u64) {
        if times == 0 {
            return;
        }
        self.counts[bucket_of(value)] += times;
        self.count += times;
        self.sum += u128::from(value) * u128::from(times);
        self.min = self.min.min(value);
        self.max = self.max.max(value);
    }

    /// Adds what `other` counted: the histogram of both together.
    pub fn merge(&mut self, other: &Self) {
        for (count, more) in self.counts.iter_mut().zip(&other.counts) {
            *count += more;
        }
        self.count += other.count;
        self.sum += other.sum;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    /// How many values were counted.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Whether nothing was counted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The values added up.
    #[must_use]
    pub fn sum(&self) -> u128 {
        self.sum
    }

    /// The smallest value; `None` if nothing was counted.
    #[must_use]
    pub fn min(&self) -> Option<u64> {
        (self.count > 0).then_some(self.min)
    }

    /// The largest value; `None` if nothing was counted.
    #[must_use]
    pub fn max(&self) -> Option<u64> {
        (self.count > 0).then_some(self.max)
    }

    /// The mean, rounded down; `None` if nothing was counted.
    #[must_use]
    pub fn mean(&self) -> Option<u64> {
        (self.count > 0)
            .then(|| u64::try_from(self.sum / u128::from(self.count)).unwrap_or(u64::MAX))
    }

    /// The quantile at `bp` basis points — 5 000 for the median, 9 900
    /// for the 99th percentile: the value of the sample of rank
    /// `⌈count × bp / 10 000⌉`, the first at the least, to within its
    /// bucket. See [what is exact](Self#what-is-exact-and-what-is-not).
    /// `None` if nothing was counted.
    #[must_use]
    pub fn quantile(&self, bp: u32) -> Option<u64> {
        if self.count == 0 {
            return None;
        }
        let bp = u128::from(bp).min(u128::from(FULL_BP));
        let rank = (u128::from(self.count) * bp).div_ceil(u128::from(FULL_BP));
        let rank = rank.clamp(1, u128::from(self.count));
        // The largest sample is known exactly.
        if rank == u128::from(self.count) {
            return Some(self.max);
        }
        let mut seen = 0_u128;
        for (bucket, count) in self.counts.iter().enumerate() {
            seen += u128::from(*count);
            if seen >= rank {
                return Some(bounds_of(bucket).1.min(self.max));
            }
        }
        Some(self.max)
    }

    /// The buckets that hold something: the smallest and the largest
    /// value of each, and how many values fell in it.
    pub fn buckets(&self) -> impl Iterator<Item = (u64, u64, u64)> + '_ {
        self.counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0)
            .map(|(bucket, count)| {
                let (low, high) = bounds_of(bucket);
                (low, high, *count)
            })
    }
}

/// A histogram as it is written: the buckets that hold something.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct HistogramRepr {
    count: u64,
    /// The values added up; at the most what 64 bits hold.
    sum: u64,
    min: Option<u64>,
    max: Option<u64>,
    /// The first value of a bucket, and how many values fell in it.
    buckets: Vec<(u64, u64)>,
}

impl From<Histogram> for HistogramRepr {
    fn from(histogram: Histogram) -> Self {
        Self {
            count: histogram.count,
            sum: u64::try_from(histogram.sum).unwrap_or(u64::MAX),
            min: histogram.min(),
            max: histogram.max(),
            buckets: histogram
                .buckets()
                .map(|(low, _, count)| (low, count))
                .collect(),
        }
    }
}

impl TryFrom<HistogramRepr> for Histogram {
    type Error = String;

    fn try_from(repr: HistogramRepr) -> Result<Self, String> {
        let mut histogram = Self::new();
        for (low, count) in &repr.buckets {
            let bucket = bucket_of(*low);
            if bounds_of(bucket).0 != *low {
                return Err(format!("{low} is not the first value of a bucket"));
            }
            histogram.counts[bucket] += count;
        }
        let counted: u64 = repr.buckets.iter().map(|(_, count)| count).sum();
        if counted != repr.count {
            return Err(format!(
                "the buckets hold {counted} values and the count is {}",
                repr.count
            ));
        }
        histogram.count = repr.count;
        histogram.sum = u128::from(repr.sum);
        histogram.min = repr.min.unwrap_or(u64::MAX);
        histogram.max = repr.max.unwrap_or(0);
        Ok(histogram)
    }
}

// ---------------------------------------------------------------------
// The time of a GPU
// ---------------------------------------------------------------------

/// How an allocation holds a GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Hold {
    /// No allocation holds it.
    #[default]
    None,
    /// Its allocation is Committed, FabricReady or Bound: held, and
    /// nothing runs on it yet.
    Starting,
    /// Its allocation is Running.
    Running,
    /// Its allocation is Releasing.
    Releasing,
}

/// One GPU's time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GpuClock {
    down: bool,
    hold: Hold,
    /// Since when it is in the state it is in.
    since: u64,
    free_ms: u64,
    allocated_ms: u64,
    down_ms: u64,
}

impl GpuClock {
    /// Counts the time up to `now` in the state the GPU is in.
    fn close(&mut self, now: u64) {
        let spent = now.saturating_sub(self.since);
        if self.down {
            self.down_ms += spent;
        } else if self.hold != Hold::None {
            self.allocated_ms += spent;
        } else {
            self.free_ms += spent;
        }
        self.since = self.since.max(now);
    }
}

/// How many GPUs are in each state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    free: u64,
    allocated: u64,
    down: u64,
    /// Not down, and of a Running allocation.
    running: u64,
    /// Held by an allocation, down or not.
    held: u64,
    /// Held by a Running allocation, down or not.
    held_running: u64,
    /// Held by an allocation that has not started, down or not.
    held_starting: u64,
}

impl Counts {
    fn change(&mut self, clock: &GpuClock, add: bool) {
        let step = |count: &mut u64| {
            if add {
                *count += 1;
            } else {
                *count -= 1;
            }
        };
        let held = clock.hold != Hold::None;
        if clock.down {
            step(&mut self.down);
        } else if held {
            step(&mut self.allocated);
        } else {
            step(&mut self.free);
        }
        if held {
            step(&mut self.held);
        }
        match clock.hold {
            Hold::Running => {
                step(&mut self.held_running);
                if !clock.down {
                    step(&mut self.running);
                }
            }
            Hold::Starting => step(&mut self.held_starting),
            Hold::None | Hold::Releasing => {}
        }
    }
}

/// The check that every GPU-millisecond of a run was counted once:
/// see [the module documentation](self#the-time-of-a-gpu).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conservation {
    /// The GPUs of the cluster.
    pub gpus: u64,
    /// The time of the run so far.
    pub elapsed_ms: u64,
    /// GPU-milliseconds free: healthy, and held by nothing.
    pub free_ms: u64,
    /// GPU-milliseconds allocated: healthy, and held by an allocation.
    pub allocated_ms: u64,
    /// GPU-milliseconds down.
    pub down_ms: u64,
    /// How many GPUs' own three times do not add up to the time of
    /// the run. None, if the books are right.
    pub gpus_off: u64,
    /// Whether the three totals, added up GPU by GPU, are those of the
    /// cluster's counts integrated over time.
    pub totals_agree: bool,
}

impl Conservation {
    /// What the three totals must come to: GPUs × the time of the run.
    #[must_use]
    pub fn expected(&self) -> u128 {
        u128::from(self.gpus) * u128::from(self.elapsed_ms)
    }

    /// The three totals together.
    #[must_use]
    pub fn accounted(&self) -> u128 {
        u128::from(self.free_ms) + u128::from(self.allocated_ms) + u128::from(self.down_ms)
    }

    /// Whether every GPU's time adds up, the cluster's does, and the
    /// two ways of counting agree.
    #[must_use]
    pub fn holds(&self) -> bool {
        self.gpus_off == 0 && self.totals_agree && self.accounted() == self.expected()
    }
}

// ---------------------------------------------------------------------
// Samples, outcomes, counters
// ---------------------------------------------------------------------

/// The cluster at one moment of a run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sample {
    /// When, in milliseconds from the start.
    pub at_ms: u64,
    /// The GPUs of the cluster.
    pub gpus_total: u32,
    /// Those whose health does not exclude them.
    pub gpus_healthy: u32,
    /// Those an allocation holds, Committed through Releasing.
    pub gpus_allocated: u32,
    /// Those of an allocation that is Running.
    pub gpus_running: u32,
    /// Those held and not started on: of an allocation that is
    /// Committed, FabricReady or Bound.
    pub gpus_idle_allocated: u32,
    /// The workloads that wait, by priority class.
    pub pending: BTreeMap<String, u32>,
    /// How fragmented the free capacity is for groups of 8 GPUs, at
    /// the level of the site, in basis points.
    pub fragmentation_bp_8: u32,
    /// The same for groups of 72.
    pub fragmentation_bp_72: u32,
    /// The GPUs of the largest gang of groups of 8 that could be
    /// placed now.
    pub largest_gang_8: u32,
    /// The same for groups of 72.
    pub largest_gang_72: u32,
}

/// What the scheduler's view adds to a [`Sample`]: what the metrics do
/// not count themselves.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClusterReading {
    /// The workloads that wait, by priority class.
    pub pending: BTreeMap<String, u32>,
    /// Fragmentation at the site, for groups of 8 and of 72.
    pub fragmentation_bp: (u32, u32),
    /// The largest placeable gang, of groups of 8 and of 72.
    pub largest_gang: (u32, u32),
}

/// What became of one workload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadOutcome {
    /// The workload.
    pub workload: WorkloadId,
    /// Its queue.
    pub queue: String,
    /// Its priority class.
    pub class: String,
    /// Its kind.
    pub kind: WorkloadKind,
    /// The GPUs it asked for.
    pub gpus: u32,
    /// When it was handed in.
    pub submitted_ms: u64,
    /// How long it waited: from handed in to the first time it ran.
    /// `None` if it never ran.
    pub wait_ms: Option<u64>,
    /// When it was over.
    pub finished_ms: u64,
    /// From handed in to over.
    pub completion_ms: u64,
    /// Whether it did all its work, rather than being withdrawn,
    /// refused or cut off.
    pub completed: bool,
    /// How much longer it took than its work takes at ideal speed, in
    /// basis points: completion time over target. `None` for a
    /// workload that did not complete, or has no target.
    pub slowdown_bp: Option<u64>,
    /// The speed of its last placement, in basis points of ideal.
    pub speed_bp: u32,
    /// What it did with the GPUs it held.
    pub accounting: JobAccounting,
}

/// What a run counts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counters {
    /// Workloads handed in.
    pub submitted: u64,
    /// Workloads the scheduler refused.
    pub rejected: u64,
    /// Workloads placed, backfilled ones included.
    pub placements: u64,
    /// Placements that were rolled back before they ran.
    pub rollbacks: u64,
    /// Preemptions planned.
    pub preemptions_planned: u64,
    /// Preemptions carried out.
    pub preemptions_executed: u64,
    /// Reservations made.
    pub reservations: u64,
    /// Workloads placed on capacity borrowed from a reservation.
    pub backfills: u64,
    /// Failed GPUs the scheduler dealt with: a spare or a free GPU
    /// took over, or the workload was sent to be placed afresh.
    pub spare_swaps: u64,
    /// Allocations resized.
    pub resizes: u64,
    /// Workloads that ran to their end.
    pub completed: u64,
    /// Jobs that failed, by what failed under them.
    pub failures: BTreeMap<String, u64>,
    /// Faults injected, by kind.
    pub faults: BTreeMap<String, u64>,
    /// Sets of invariants checked.
    pub invariant_checks: u64,
    /// Cycles the scheduler ran.
    pub cycles: u64,
    /// Warnings: the scheduler's, and the simulator's own.
    pub warnings: u64,
}

/// What one job did, as the [`Summary`] needs it: for every job of a
/// run, over or not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobUsage {
    /// The job's queue.
    pub queue: String,
    /// Its kind.
    pub kind: WorkloadKind,
    /// What it did with the GPUs it held.
    pub accounting: JobAccounting,
    /// The GPUs it asked for.
    pub gpus: u32,
    /// From handed in until it was over, or until now.
    pub lifetime_ms: u64,
}

/// Three quantiles of a [`Histogram`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quantiles {
    /// How many values.
    pub count: u64,
    /// The median.
    pub p50: u64,
    /// The 90th percentile.
    pub p90: u64,
    /// The 99th percentile.
    pub p99: u64,
}

impl Quantiles {
    /// The quantiles of `histogram`; all zero if it is empty.
    #[must_use]
    pub fn of(histogram: &Histogram) -> Self {
        Self {
            count: histogram.count(),
            p50: histogram.quantile(5_000).unwrap_or(0),
            p90: histogram.quantile(9_000).unwrap_or(0),
            p99: histogram.quantile(9_900).unwrap_or(0),
        }
    }
}

/// What a run came to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Summary {
    /// The time of the run.
    pub elapsed_ms: u64,
    /// GPU time on which workloads ran, over GPU time that was
    /// healthy, in basis points.
    pub utilisation_bp: u32,
    /// Useful GPU time over allocated GPU time, of all jobs, in basis
    /// points: what the cluster's work came to, of what it held.
    pub goodput_bp: u32,
    /// How long workloads waited before they first ran, by priority
    /// class, in milliseconds.
    pub wait_ms: BTreeMap<String, Quantiles>,
    /// How long workloads that completed took from handed in to over,
    /// in milliseconds.
    pub completion_ms: Quantiles,
    /// The mean of the slowdowns of the workloads that completed, in
    /// basis points; 0 if none did.
    pub mean_slowdown_bp: u64,
    /// The mean of the switch hops of every placement, in thousandths
    /// of a hop; 0 if nothing was placed. The hops are measured on the
    /// placement itself — the mean number of switches between the
    /// ranks that talk to each other, weighted by how much they talk,
    /// as the placer's hops term counts them — and not read from the
    /// placer's score: a policy that gives hops no weight scores none,
    /// and is measured all the same.
    pub mean_hops_milli: u64,
    /// GPU time lost, by cause, in thousandths of a GPU-hour.
    pub lost_gpu_hours_milli: BTreeMap<String, u64>,
    /// Jain's index of fairness over the queues, in basis points:
    /// 10 000 if every queue had GPU time in proportion to its weight.
    pub fairness_bp: u32,
    /// Replica time inference services ran, over replica time they
    /// asked for, in basis points; 10 000 if there were none.
    pub inference_availability_bp: u32,
    /// How long workloads waited, by priority class, in milliseconds,
    /// with those that had not started when the summary was taken
    /// counted as having waited until then: [`wait_ms`](Self::wait_ms)
    /// leaves them out, and so looks the better the more of them
    /// there are. For a workload that still waits this is the least
    /// it will have waited.
    pub censored_wait_ms: BTreeMap<String, Quantiles>,
    /// What all jobs did with the GPUs they held.
    pub accounting: JobAccounting,
    /// The time of every GPU, added up and checked.
    pub conservation: Conservation,
    /// The counters.
    pub counters: Counters,
}

/// `numerator / denominator` in basis points, rounded down, 10 000 at
/// the most; `empty` if the denominator is zero.
fn ratio_bp(numerator: u128, denominator: u128, empty: u32) -> u32 {
    if denominator == 0 {
        return empty;
    }
    let bp = numerator * u128::from(FULL_BP) / denominator;
    u32::try_from(bp.min(u128::from(FULL_BP))).unwrap_or(FULL_BP as u32)
}

/// Jain's index of fairness, in basis points, over `queues`: each
/// queue's GPU time and its weight.
///
/// A queue's *normalised share* is its share of the GPU time over its
/// share of the weights. If every queue had time in proportion to its
/// weight, every normalised share is 1 and the index is 10 000; if
/// one of `n` queues had all of it, the index is 10 000 / `n`:
///
/// ```text
/// J = (Σ xᵢ)² / (n × Σ xᵢ²)
/// ```
///
/// It is worked out in `u128` integers, with the normalised shares in
/// millionths. Queues of weight zero are left out. With no queue, or
/// no GPU time at all, nobody was treated unfairly: 10 000.
///
/// ```
/// use topsched_simulator::metrics::jain_fairness_bp;
///
/// // In proportion to the weights 1 : 2 : 4.
/// assert_eq!(jain_fairness_bp(&[(100, 1), (200, 2), (400, 4)]), 10_000);
/// // One of two had everything.
/// assert_eq!(jain_fairness_bp(&[(500, 1), (0, 1)]), 5_000);
/// ```
#[must_use]
pub fn jain_fairness_bp(queues: &[(u64, u32)]) -> u32 {
    const MILLIONTHS: u128 = 1_000_000;
    let counted: Vec<(u128, u128)> = queues
        .iter()
        .filter(|(_, weight)| *weight > 0)
        .map(|(used, weight)| (u128::from(*used), u128::from(*weight)))
        .collect();
    let total_used: u128 = counted.iter().map(|(used, _)| used).sum();
    let total_weight: u128 = counted.iter().map(|(_, weight)| weight).sum();
    if counted.is_empty() || total_used == 0 {
        return FULL_BP as u32;
    }
    // xᵢ = (usedᵢ / total used) / (weightᵢ / total weight), in millionths.
    let shares = counted.iter().map(|(used, weight)| {
        used.saturating_mul(total_weight).saturating_mul(MILLIONTHS) / (total_used * weight)
    });
    let (mut sum, mut squares) = (0_u128, 0_u128);
    for share in shares {
        sum = sum.saturating_add(share);
        squares = squares.saturating_add(share.saturating_mul(share));
    }
    let n = counted.len() as u128;
    ratio_bp(
        sum.saturating_mul(sum),
        n.saturating_mul(squares),
        FULL_BP as u32,
    )
}

// ---------------------------------------------------------------------
// The metrics
// ---------------------------------------------------------------------

/// Everything a run counts. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metrics {
    clocks: Vec<GpuClock>,
    counts: Counts,
    /// Up to when the counts are integrated.
    now: u64,
    free_ms: u64,
    allocated_ms: u64,
    down_ms: u64,
    running_ms: u64,
    /// The samples, in time.
    pub samples: Vec<Sample>,
    /// What became of every workload that is over, in the order they
    /// were over.
    pub outcomes: Vec<WorkloadOutcome>,
    /// How long workloads waited before they first ran, by class.
    pub wait_ms: BTreeMap<String, Histogram>,
    /// How long workloads that completed took, from handed in to over.
    pub completion_ms: Histogram,
    /// The slowdowns of the workloads that completed, in basis points.
    pub slowdown_bp: Histogram,
    /// The switch hops of every placement, in thousandths of a hop,
    /// measured on the placement.
    pub placement_hops_milli: Histogram,
    /// The groups of every placement that leave their leaf domain, in
    /// thousandths, as the placer scored them.
    pub placement_crossings_milli: Histogram,
    /// GPU-milliseconds of progress thrown away, by cause.
    pub lost_gpu_ms: BTreeMap<String, u64>,
    /// The counters.
    pub counters: Counters,
}

impl Metrics {
    /// The metrics of a cluster of `gpus` GPUs, all free and healthy,
    /// at the start of a run.
    #[must_use]
    pub fn new(gpus: usize) -> Self {
        Self {
            clocks: vec![GpuClock::default(); gpus],
            counts: Counts {
                free: gpus as u64,
                ..Counts::default()
            },
            now: 0,
            free_ms: 0,
            allocated_ms: 0,
            down_ms: 0,
            running_ms: 0,
            samples: Vec::new(),
            outcomes: Vec::new(),
            wait_ms: BTreeMap::new(),
            completion_ms: Histogram::new(),
            slowdown_bp: Histogram::new(),
            placement_hops_milli: Histogram::new(),
            placement_crossings_milli: Histogram::new(),
            lost_gpu_ms: BTreeMap::new(),
            counters: Counters::default(),
        }
    }

    /// The GPUs of the cluster.
    #[must_use]
    pub fn gpus(&self) -> usize {
        self.clocks.len()
    }

    /// Up to when time is counted.
    #[must_use]
    pub fn now(&self) -> u64 {
        self.now
    }

    /// Counts the time up to `now`, with the GPUs as they are. Time
    /// does not go back: an earlier `now` changes nothing.
    pub fn advance(&mut self, now: u64) {
        let Some(spent) = now.checked_sub(self.now).filter(|spent| *spent > 0) else {
            return;
        };
        self.free_ms += self.counts.free * spent;
        self.allocated_ms += self.counts.allocated * spent;
        self.down_ms += self.counts.down * spent;
        self.running_ms += self.counts.running * spent;
        self.now = now;
    }

    /// Changes one GPU, at `now`. A GPU the cluster does not have is
    /// passed over.
    fn change(&mut self, gpu: GpuId, now: u64, change: impl FnOnce(&mut GpuClock)) {
        self.advance(now);
        let now = self.now;
        let Some(clock) = self.clocks.get_mut(gpu.get() as usize) else {
            return;
        };
        clock.close(now);
        self.counts.change(clock, false);
        change(clock);
        self.counts.change(clock, true);
    }

    /// From `now` on, `gpu` is held as `hold` says.
    pub fn set_hold(&mut self, gpu: GpuId, hold: Hold, now: u64) {
        self.change(gpu, now, |clock| clock.hold = hold);
    }

    /// From `now` on, `gpu` is down, or no longer.
    pub fn set_down(&mut self, gpu: GpuId, down: bool, now: u64) {
        self.change(gpu, now, |clock| clock.down = down);
    }

    /// How `gpu` is held, and whether it is down.
    #[must_use]
    pub fn gpu(&self, gpu: GpuId) -> Option<(Hold, bool)> {
        self.clocks
            .get(gpu.get() as usize)
            .map(|clock| (clock.hold, clock.down))
    }

    /// The time of every GPU, as of [`now`](Self::now), added up and
    /// checked: see [`Conservation`].
    #[must_use]
    pub fn conservation(&self) -> Conservation {
        let (mut free, mut allocated, mut down, mut off) = (0_u64, 0_u64, 0_u64, 0_u64);
        for clock in &self.clocks {
            let mut closed = *clock;
            closed.close(self.now);
            free += closed.free_ms;
            allocated += closed.allocated_ms;
            down += closed.down_ms;
            if closed.free_ms + closed.allocated_ms + closed.down_ms != self.now {
                off += 1;
            }
        }
        Conservation {
            gpus: self.clocks.len() as u64,
            elapsed_ms: self.now,
            free_ms: free,
            allocated_ms: allocated,
            down_ms: down,
            gpus_off: off,
            totals_agree: (free, allocated, down)
                == (self.free_ms, self.allocated_ms, self.down_ms),
        }
    }

    /// GPU-milliseconds on which workloads ran: healthy GPUs of
    /// Running allocations.
    #[must_use]
    pub fn running_gpu_ms(&self) -> u64 {
        self.running_ms
    }

    /// GPU-milliseconds that were healthy: free or allocated.
    #[must_use]
    pub fn healthy_gpu_ms(&self) -> u64 {
        self.free_ms + self.allocated_ms
    }

    /// Takes a sample of the cluster at `now`: the GPUs as the metrics
    /// count them, and `reading` for the rest.
    pub fn sample(&mut self, now: u64, reading: ClusterReading) {
        self.advance(now);
        let count = |count: u64| u32::try_from(count).unwrap_or(u32::MAX);
        self.samples.push(Sample {
            at_ms: now,
            gpus_total: count(self.clocks.len() as u64),
            gpus_healthy: count(self.counts.free + self.counts.allocated),
            gpus_allocated: count(self.counts.held),
            gpus_running: count(self.counts.held_running),
            gpus_idle_allocated: count(self.counts.held_starting),
            pending: reading.pending,
            fragmentation_bp_8: reading.fragmentation_bp.0,
            fragmentation_bp_72: reading.fragmentation_bp.1,
            largest_gang_8: reading.largest_gang.0,
            largest_gang_72: reading.largest_gang.1,
        });
    }

    /// A workload of `class` ran for the first time, `wait_ms` after
    /// it was handed in.
    pub fn workload_started(&mut self, class: &str, wait_ms: u64) {
        self.wait_ms
            .entry(class.to_owned())
            .or_default()
            .record(wait_ms);
    }

    /// A workload is over.
    pub fn workload_finished(&mut self, outcome: WorkloadOutcome) {
        if outcome.completed {
            self.counters.completed += 1;
            self.completion_ms.record(outcome.completion_ms);
            if let Some(slowdown) = outcome.slowdown_bp {
                self.slowdown_bp.record(slowdown);
            }
        }
        self.outcomes.push(outcome);
    }

    /// A workload was placed, with `crossings_milli` thousandths of a
    /// group across leaf domains, as the placer scored it.
    pub fn placement(&mut self, crossings_milli: u64) {
        self.counters.placements += 1;
        self.placement_crossings_milli.record(crossings_milli);
    }

    /// A placement was seen whose ranks that talk are `hops_milli`
    /// thousandths of a switch hop apart, measured on the placement
    /// itself.
    pub fn placement_hops(&mut self, hops_milli: u64) {
        self.placement_hops_milli.record(hops_milli);
    }

    /// A job failed for `cause`.
    pub fn failure(&mut self, cause: &str) {
        *self.counters.failures.entry(cause.to_owned()).or_default() += 1;
    }

    /// `gpu_ms` GPU-milliseconds of progress were thrown away for
    /// `cause`.
    pub fn lost(&mut self, cause: &str, gpu_ms: u64) {
        if gpu_ms > 0 {
            *self.lost_gpu_ms.entry(cause.to_owned()).or_default() += gpu_ms;
        }
    }

    /// What the run came to, as of [`now`](Self::now): `jobs` is every
    /// job of the run, over or not, and `weights` the fair-share
    /// weight of every queue.
    #[must_use]
    pub fn summary(&self, jobs: &[JobUsage], weights: &BTreeMap<String, u32>) -> Summary {
        let mut accounting = JobAccounting::default();
        let mut by_queue: BTreeMap<&str, u64> = weights.keys().map(|queue| (&**queue, 0)).collect();
        let (mut replicas_ran, mut replicas_asked) = (0_u128, 0_u128);
        for job in jobs {
            accounting = accounting.plus(&job.accounting);
            *by_queue.entry(&job.queue).or_default() += job.accounting.allocated;
            if job.kind == WorkloadKind::Inference {
                // What it held less what it held and did not run on.
                let ran = job.accounting.allocated - job.accounting.overhead;
                replicas_ran += u128::from(ran);
                replicas_asked += u128::from(job.gpus) * u128::from(job.lifetime_ms);
            }
        }
        let queues: Vec<(u64, u32)> = by_queue
            .iter()
            .map(|(queue, used)| (*used, weights.get(*queue).copied().unwrap_or(0)))
            .collect();
        const MS_PER_MILLI_HOUR: u64 = 3_600;
        Summary {
            elapsed_ms: self.now,
            utilisation_bp: ratio_bp(
                u128::from(self.running_ms),
                u128::from(self.healthy_gpu_ms()),
                0,
            ),
            goodput_bp: ratio_bp(
                u128::from(accounting.useful),
                u128::from(accounting.allocated),
                0,
            ),
            wait_ms: self
                .wait_ms
                .iter()
                .map(|(class, histogram)| (class.clone(), Quantiles::of(histogram)))
                .collect(),
            completion_ms: Quantiles::of(&self.completion_ms),
            mean_slowdown_bp: self.slowdown_bp.mean().unwrap_or(0),
            mean_hops_milli: self.placement_hops_milli.mean().unwrap_or(0),
            lost_gpu_hours_milli: self
                .lost_gpu_ms
                .iter()
                .map(|(cause, gpu_ms)| (cause.clone(), gpu_ms / MS_PER_MILLI_HOUR))
                .collect(),
            fairness_bp: jain_fairness_bp(&queues),
            inference_availability_bp: ratio_bp(replicas_ran, replicas_asked, FULL_BP as u32),
            // Nobody still waits, as far as the metrics know: whoever
            // knows the workloads that do adds them.
            censored_wait_ms: self
                .wait_ms
                .iter()
                .map(|(class, histogram)| (class.clone(), Quantiles::of(histogram)))
                .collect(),
            accounting,
            conservation: self.conservation(),
            counters: self.counters.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_value_falls_in_a_bucket_that_holds_it_and_is_narrow() {
        // 256 exact, 23 octaves of 128, and 27 of the octave 30 days
        // is in.
        assert_eq!(BUCKETS, 256 + 23 * 128 + 27);
        let mut value = 0_u64;
        let mut last = 0;
        while value <= HISTOGRAM_MAX {
            let bucket = bucket_of(value);
            let (low, high) = bounds_of(bucket);
            assert!(low <= value && value <= high, "{value} in {low}..={high}");
            assert!(bucket >= last, "{value}");
            last = bucket;
            if value < EXACT_BELOW {
                assert_eq!((low, high), (value, value));
            } else {
                // Never wider than a 128th of what is in it.
                assert!((high - low + 1) * 128 <= low, "{low}..={high}");
            }
            // Every value up to 5 000, then in strides.
            value += if value < 5_000 { 1 } else { value / 97 };
        }
        // The buckets lie end to end.
        for bucket in 1..BUCKETS {
            assert_eq!(bounds_of(bucket).0, bounds_of(bucket - 1).1 + 1, "{bucket}");
        }
        assert_eq!(bounds_of(0), (0, 0));
        assert!(bounds_of(BUCKETS - 1).1 >= HISTOGRAM_MAX);
        // What is above the range is counted with its end.
        assert_eq!(bucket_of(u64::MAX), BUCKETS - 1);
    }

    #[test]
    fn an_empty_histogram_has_nothing_to_say() {
        let histogram = Histogram::new();
        assert!(histogram.is_empty());
        assert_eq!(
            (
                histogram.count(),
                histogram.sum(),
                histogram.min(),
                histogram.max()
            ),
            (0, 0, None, None)
        );
        assert_eq!((histogram.quantile(5_000), histogram.mean()), (None, None));
        assert_eq!(Quantiles::of(&histogram), Quantiles::default());
    }

    #[test]
    fn small_values_are_exact_and_the_ends_are_the_ends() {
        let mut histogram = Histogram::new();
        for value in [5, 1, 9, 9, 200, 3] {
            histogram.record(value);
        }
        assert_eq!(histogram.count(), 6);
        assert_eq!(histogram.sum(), 227);
        assert_eq!(histogram.mean(), Some(37));
        // Ranks 1 to 6 of 1, 3, 5, 9, 9, 200.
        assert_eq!(histogram.quantile(0), Some(1));
        assert_eq!(histogram.quantile(1_666), Some(1));
        assert_eq!(histogram.quantile(1_667), Some(3));
        assert_eq!(histogram.quantile(5_000), Some(5));
        assert_eq!(histogram.quantile(8_333), Some(9));
        assert_eq!(histogram.quantile(8_334), Some(200));
        assert_eq!(histogram.quantile(10_000), Some(200));
        assert_eq!(histogram.quantile(99_999), Some(200));
        // The largest sample bounds its bucket.
        let mut one = Histogram::new();
        one.record(1_000_001);
        assert_eq!(one.quantile(5_000), Some(1_000_001));
        one.record_n(u64::MAX, 2);
        assert_eq!(one.quantile(10_000), Some(u64::MAX));
        assert_eq!(one.count(), 3);
        one.record_n(7, 0);
        assert_eq!(one.count(), 3);
    }

    #[test]
    fn merged_histograms_are_the_histogram_of_all() {
        let (mut a, mut b, mut all) = (Histogram::new(), Histogram::new(), Histogram::new());
        for value in 0..5_000_u64 {
            let value = value * value % 1_000_003;
            if value % 3 == 0 {
                a.record(value);
            } else {
                b.record(value);
            }
            all.record(value);
        }
        a.merge(&b);
        assert_eq!(a, all);
        // Merging nothing changes nothing.
        a.merge(&Histogram::new());
        assert_eq!(a, all);
    }

    #[test]
    fn a_histogram_is_written_by_its_buckets_and_reads_back() {
        let mut histogram = Histogram::new();
        for value in [0, 1, 1, 300, 301, 86_400_000] {
            histogram.record(value);
        }
        let written = serde_json::to_string(&histogram).unwrap();
        assert_eq!(
            written,
            r#"{"count":6,"sum":86400603,"min":0,"max":86400000,"buckets":[[0,1],[1,2],[300,2],[85983232,1]]}"#
        );
        let read: Histogram = serde_json::from_str(&written).unwrap();
        assert_eq!(read, histogram);
        let empty: Histogram =
            serde_json::from_str(&serde_json::to_string(&Histogram::new()).unwrap()).unwrap();
        assert_eq!(empty, Histogram::new());
        // What does not add up is refused.
        for broken in [
            r#"{"count":2,"sum":2,"min":1,"max":1,"buckets":[[1,1]]}"#,
            r#"{"count":1,"sum":301,"min":301,"max":301,"buckets":[[301,1]]}"#,
        ] {
            assert!(
                serde_json::from_str::<Histogram>(broken).is_err(),
                "{broken}"
            );
        }
    }

    #[test]
    fn a_gpu_is_in_one_state_at_a_time() {
        let mut metrics = Metrics::new(3);
        let (a, b) = (GpuId::new(0), GpuId::new(1));
        metrics.set_hold(a, Hold::Starting, 100);
        metrics.set_hold(b, Hold::Starting, 100);
        metrics.set_hold(a, Hold::Running, 300);
        // Down while it is held: down is what it is.
        metrics.set_down(a, true, 1_000);
        metrics.set_hold(a, Hold::None, 1_200);
        metrics.set_down(a, false, 2_000);
        metrics.set_hold(b, Hold::Releasing, 2_500);
        metrics.set_hold(b, Hold::None, 2_600);
        // A GPU the cluster does not have is passed over.
        metrics.set_down(GpuId::new(99), true, 2_700);
        metrics.advance(3_000);
        metrics.advance(2_000);
        let conservation = metrics.conservation();
        assert!(conservation.holds(), "{conservation:?}");
        assert_eq!(conservation.allocated_ms, 900 + 2_500);
        assert_eq!(conservation.down_ms, 1_000);
        assert_eq!(conservation.free_ms, 9_000 - 900 - 2_500 - 1_000);
        assert_eq!(conservation.expected(), 9_000);
        assert_eq!(metrics.running_gpu_ms(), 700);
        assert_eq!(metrics.healthy_gpu_ms(), 8_000);
        assert_eq!(metrics.gpu(a), Some((Hold::None, false)));
        // Counted before the end, the books are right too.
        let mut early = Metrics::new(2);
        early.set_hold(a, Hold::Running, 10);
        early.advance(50);
        assert!(early.conservation().holds());
        assert_eq!(early.conservation().allocated_ms, 40);
    }

    #[test]
    fn a_book_that_is_wrong_does_not_hold() {
        let mut metrics = Metrics::new(2);
        metrics.set_hold(GpuId::new(0), Hold::Running, 10);
        metrics.advance(100);
        let right = metrics.conservation();
        assert!(right.holds());
        let short = Conservation {
            free_ms: right.free_ms - 1,
            ..right
        };
        assert!(!short.holds());
        assert!(!Conservation {
            gpus_off: 1,
            ..right
        }
        .holds());
        assert!(!Conservation {
            totals_agree: false,
            ..right
        }
        .holds());
        // A GPU's own time tampered with.
        metrics.clocks[1].free_ms += 5;
        let off = metrics.conservation();
        assert_eq!(
            (off.gpus_off, off.totals_agree, off.holds()),
            (1, false, false)
        );
    }

    #[test]
    fn a_sample_counts_what_is_held_and_what_is_healthy() {
        let mut metrics = Metrics::new(8);
        for gpu in 0..4 {
            metrics.set_hold(GpuId::new(gpu), Hold::Running, 0);
        }
        metrics.set_hold(GpuId::new(4), Hold::Starting, 0);
        metrics.set_hold(GpuId::new(5), Hold::Releasing, 0);
        metrics.set_down(GpuId::new(0), true, 0);
        metrics.set_down(GpuId::new(7), true, 0);
        let reading = ClusterReading {
            pending: BTreeMap::from([("normal".to_owned(), 3)]),
            fragmentation_bp: (1_250, 10_000),
            largest_gang: (0, 0),
        };
        metrics.sample(60_000, reading);
        let sample = &metrics.samples[0];
        assert_eq!(
            (
                sample.gpus_total,
                sample.gpus_healthy,
                sample.gpus_allocated,
                sample.gpus_running,
                sample.gpus_idle_allocated
            ),
            (8, 6, 6, 4, 1)
        );
        assert_eq!((sample.at_ms, sample.pending["normal"]), (60_000, 3));
        assert_eq!(
            (sample.fragmentation_bp_8, sample.fragmentation_bp_72),
            (1_250, 10_000)
        );
    }

    #[test]
    fn fairness_is_one_for_shares_in_proportion_and_one_nth_for_one_taker() {
        assert_eq!(jain_fairness_bp(&[]), 10_000);
        assert_eq!(jain_fairness_bp(&[(0, 1), (0, 5)]), 10_000);
        assert_eq!(jain_fairness_bp(&[(7, 1)]), 10_000);
        assert_eq!(jain_fairness_bp(&[(100, 1), (200, 2), (400, 4)]), 10_000);
        assert_eq!(jain_fairness_bp(&[(9, 3), (0, 3), (0, 3)]), 3_333);
        assert_eq!(jain_fairness_bp(&[(5, 1), (0, 1), (0, 1), (0, 1)]), 2_500);
        // Equal time on unequal weights is not fair: x = (1.5, 0.75).
        // (2.25)² / (2 × (2.25 + 0.5625)) = 0.9.
        assert_eq!(jain_fairness_bp(&[(100, 1), (100, 2)]), 9_000);
        // A queue of no weight does not count.
        assert_eq!(jain_fairness_bp(&[(100, 1), (100, 1), (999, 0)]), 10_000);
        // GPU time of a large cluster for a year, and weights as large
        // as they come: no overflow.
        let year = 20_480 * 365 * 86_400_000;
        assert_eq!(
            jain_fairness_bp(&[(year, u32::MAX), (year, u32::MAX)]),
            10_000
        );
        let skewed = jain_fairness_bp(&[(year, 1), (1, u32::MAX)]);
        assert!((4_999..=5_001).contains(&skewed), "{skewed}");
    }

    fn usage(queue: &str, kind: WorkloadKind, accounting: JobAccounting) -> JobUsage {
        JobUsage {
            queue: queue.to_owned(),
            kind,
            accounting,
            gpus: 4,
            lifetime_ms: 1_000,
        }
    }

    #[test]
    fn the_summary_is_worked_out_from_what_was_counted() {
        let mut metrics = Metrics::new(4);
        for gpu in 0..2 {
            metrics.set_hold(GpuId::new(gpu), Hold::Running, 0);
        }
        metrics.set_down(GpuId::new(3), true, 0);
        metrics.advance(1_000);
        for wait in [100, 200, 300, 400] {
            metrics.workload_started("normal", wait);
        }
        metrics.workload_started("high", 10);
        metrics.lost("gpu", 7_200_000);
        metrics.lost("gpu", 3_600);
        metrics.lost("node", 0);
        metrics.failure("gpu");
        metrics.placement(0);
        metrics.placement_hops(1_500);
        let done = JobAccounting {
            allocated: 2_000,
            useful: 1_500,
            lost: 100,
            overhead: 300,
            slowdown: 100,
        };
        let outcome = WorkloadOutcome {
            workload: WorkloadId::new("a").unwrap(),
            queue: "q1".into(),
            class: "normal".into(),
            kind: WorkloadKind::Training,
            gpus: 2,
            submitted_ms: 0,
            wait_ms: Some(100),
            finished_ms: 900,
            completion_ms: 900,
            completed: true,
            slowdown_bp: Some(12_000),
            speed_bp: 9_000,
            accounting: done,
        };
        metrics.workload_finished(outcome.clone());
        metrics.workload_finished(WorkloadOutcome {
            completed: false,
            slowdown_bp: None,
            ..outcome
        });
        let service = JobAccounting {
            allocated: 3_000,
            useful: 2_400,
            lost: 0,
            overhead: 600,
            slowdown: 0,
        };
        let jobs = [
            usage("q1", WorkloadKind::Training, done),
            usage("q2", WorkloadKind::Inference, service),
        ];
        let weights = BTreeMap::from([
            ("q1".to_owned(), 2),
            ("q2".to_owned(), 3),
            ("q3".to_owned(), 0),
        ]);
        let summary = metrics.summary(&jobs, &weights);
        assert_eq!(summary.elapsed_ms, 1_000);
        // Two of three healthy GPUs ran.
        assert_eq!(summary.utilisation_bp, 6_666);
        assert_eq!(summary.goodput_bp, 3_900 * 10_000 / 5_000);
        assert_eq!(
            summary.wait_ms["normal"],
            Quantiles {
                count: 4,
                p50: 200,
                p90: 400,
                p99: 400
            }
        );
        assert_eq!(summary.wait_ms["high"].p50, 10);
        assert_eq!(
            summary.completion_ms,
            Quantiles {
                count: 1,
                p50: 900,
                p90: 900,
                p99: 900
            }
        );
        assert_eq!(summary.mean_slowdown_bp, 12_000);
        assert_eq!(
            summary.lost_gpu_hours_milli,
            BTreeMap::from([("gpu".to_owned(), 2_001)])
        );
        // 2 000 and 3 000 GPU-ms on weights 2 and 3: in proportion.
        assert_eq!(summary.fairness_bp, 10_000);
        // The service ran 2 400 of the 4 × 1 000 it asked for.
        assert_eq!(summary.inference_availability_bp, 6_000);
        assert!(summary.accounting.is_conserved());
        assert!(summary.conservation.holds());
        assert_eq!(
            (summary.counters.completed, summary.counters.placements),
            (1, 1)
        );
        assert_eq!(metrics.outcomes.len(), 2);
        // With nothing counted, nothing divides by nothing.
        let empty = Metrics::new(0).summary(&[], &BTreeMap::new());
        assert_eq!(
            (
                empty.utilisation_bp,
                empty.goodput_bp,
                empty.fairness_bp,
                empty.inference_availability_bp
            ),
            (0, 0, 10_000, 10_000)
        );
        // And it is written and read back as it is.
        let written = serde_json::to_string(&summary).unwrap();
        assert_eq!(serde_json::from_str::<Summary>(&written).unwrap(), summary);
    }
}
