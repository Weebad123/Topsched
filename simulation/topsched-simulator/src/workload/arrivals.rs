//! When workloads arrive.
//!
//! | Item | What it is |
//! | --- | --- |
//! | [`ArrivalPattern`] | How arrivals are spaced: a Poisson process, one whose rate rises and falls over a period, bursts, a closed loop of users, or a fixed gap. |
//! | [`exp_gap`] | An exponentially distributed gap, drawn without floating point. |
//! | [`log2_q32`] | The fixed-point logarithm it is built on. |
//! | [`ArrivalTimes`] | When the arrivals of a pattern are, one at a time. |
//! | [`ArrivalGenerator`] | The arrivals of a run: those times, and a workload for each. |
//!
//! # No floating point
//!
//! A run must be the same on every machine, so nothing here is a
//! float. An exponential gap of mean `m` is `−m · ln U` for `U` uniform
//! in (0, 1]; the logarithm is [`log2_q32`], a base-2 logarithm in
//! Q32.32 fixed point read from a table of 256 steps with linear
//! interpolation, times ln 2 in Q32. The table is worked out when the
//! crate is compiled, by squaring in integers, and is held to `f64` by
//! a test.
//!
//! Between two table entries the interpolation is a chord under the
//! curve: the logarithm it gives is at most 2.9 × 10⁻⁶ below the true
//! one, in units of log2. On a gap of mean `m` that is less than
//! 2 × 10⁻⁶ · `m`: nothing beside the ±1 % a million gaps scatter by.
//!
//! # Streams
//!
//! A generator draws from two streams, both derived from the stream
//! `arrivals` of the scenario's seed: `gaps`, for when workloads
//! arrive, and `workloads`, for what they are. Changing the
//! distribution of the workloads leaves their arrival times as they
//! were, and the other way round.
//!
//! ```
//! use topsched_simulator::workload::arrivals::exp_gap;
//! use topsched_testkit::{Rng, Seed};
//!
//! let mut rng = Rng::new(Seed::new(7));
//! let total: u64 = (0..10_000).map(|_| exp_gap(&mut rng, 1_000)).sum();
//! // The mean of ten thousand gaps is within a few percent of 1 000.
//! assert!((9_500_000..10_500_000).contains(&total));
//! ```

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use topsched_core::model::ids::{Timestamp, WorkloadId};
use topsched_core::model::workload::Workload;
use topsched_testkit::gen::{generate, WorkloadCtx, WorkloadDist};
use topsched_testkit::{Rng, Seed};

use crate::{Result, SimError};

/// All of something, in basis points.
const FULL_BP: u64 = 10_000;

/// The steps of the rate table of a [diurnal](ArrivalPattern::Diurnal)
/// pattern, per period.
pub const DIURNAL_STEPS: usize = 24;

/// The label of the stream arrivals are drawn from.
pub const ARRIVALS_STREAM: &str = "arrivals";

/// The label, within [`ARRIVALS_STREAM`], of the stream of the gaps.
pub const GAPS_STREAM: &str = "gaps";

/// The label, within [`ARRIVALS_STREAM`], of the stream of the
/// workloads.
pub const WORKLOADS_STREAM: &str = "workloads";

// ---------------------------------------------------------------------
// The pattern
// ---------------------------------------------------------------------

/// How the arrivals of a run are spaced. Times are in milliseconds
/// from the start of the run.
///
/// The first four are *open-loop*: workloads arrive whatever becomes
/// of those before them. [`ClosedLoop`](Self::ClosedLoop) is not: a
/// user hands in the next workload only once the last one is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ArrivalPattern {
    /// A Poisson process: one at a time, the gaps between them
    /// exponentially distributed with mean `mean_gap_ms`.
    Poisson {
        /// The mean gap. Above zero.
        mean_gap_ms: u64,
    },
    /// A Poisson process whose rate rises and falls over a period, as
    /// the load of a day does.
    ///
    /// The rate follows a table of [`DIURNAL_STEPS`] steps per period,
    /// a cosine sampled every 15 degrees, straight lines between the
    /// samples. It is highest `phase_ms` into every period and lowest
    /// half a period later; the highest is `peak_to_trough_bp / 10 000`
    /// times the lowest; and over a whole period the mean gap is
    /// `mean_gap_ms`. The arrivals are made by thinning: candidates
    /// come at the highest rate, and each is kept with the chance its
    /// moment's rate is of the highest.
    Diurnal {
        /// The mean gap over a whole period. Above zero.
        mean_gap_ms: u64,
        /// The highest rate over the lowest, in basis points: 30 000
        /// for three to one. At least 10 000, which is a plain Poisson
        /// process.
        peak_to_trough_bp: u32,
        /// The period. Above zero.
        period_ms: u64,
        /// How far into a period the rate is highest.
        phase_ms: u64,
    },
    /// A Poisson process, and on top of it a burst every
    /// `burst_every_ms`, the first at `burst_every_ms`: `burst_size`
    /// workloads, each at a moment drawn evenly from the
    /// `burst_spread_ms` the burst lasts.
    Bursts {
        /// The mean gap of the process beneath the bursts; 0 for
        /// bursts and nothing else.
        base_mean_gap_ms: u64,
        /// The time from one burst's beginning to the next's. Above
        /// zero.
        burst_every_ms: u64,
        /// The workloads of a burst. Above zero.
        burst_size: u32,
        /// How long a burst lasts; 0 for all of it at one moment.
        burst_spread_ms: u64,
    },
    /// `users` users, each of whom hands in a workload, waits until it
    /// has finished or been refused, thinks for a time drawn evenly
    /// from `think_ms`, and hands in the next. Every user begins by
    /// thinking.
    ///
    /// The pattern needs to be told when a workload is over:
    /// [`ArrivalGenerator::on_done`].
    ClosedLoop {
        /// The users. Above zero.
        users: u32,
        /// The shortest and the longest time a user thinks.
        think_ms: (u64, u64),
    },
    /// One every `gap_ms`, the first at the start.
    Fixed {
        /// The gap. Above zero.
        gap_ms: u64,
    },
}

impl ArrivalPattern {
    /// The pattern at `load_bp` basis points of its rate: every gap
    /// is `gap × 10 000 / load_bp`, rounded down and at least a
    /// millisecond, so that at 20 000 workloads arrive twice as close
    /// together. The gaps of a run are drawn as they were and scaled,
    /// so the faster run has the same workloads in the same order,
    /// sooner.
    ///
    /// What is scaled is the mean gap of a Poisson and of a diurnal
    /// process, the base process's gap and the time between two bursts
    /// of a bursty one, the gap of a fixed one, and the time the users
    /// of a closed loop think. A diurnal period, a burst's size and
    /// its spread, and the number of users are as they were. A
    /// `load_bp` of 0 is taken as 1.
    #[must_use]
    pub fn scaled(self, load_bp: u32) -> Self {
        let scale = |gap: u64| -> u64 {
            if gap == 0 {
                return 0;
            }
            let scaled = u128::from(gap) * u128::from(FULL_BP) / u128::from(load_bp.max(1));
            u64::try_from(scaled).unwrap_or(u64::MAX).max(1)
        };
        match self {
            Self::Poisson { mean_gap_ms } => Self::Poisson {
                mean_gap_ms: scale(mean_gap_ms),
            },
            Self::Diurnal {
                mean_gap_ms,
                peak_to_trough_bp,
                period_ms,
                phase_ms,
            } => Self::Diurnal {
                mean_gap_ms: scale(mean_gap_ms),
                peak_to_trough_bp,
                period_ms,
                phase_ms,
            },
            Self::Bursts {
                base_mean_gap_ms,
                burst_every_ms,
                burst_size,
                burst_spread_ms,
            } => Self::Bursts {
                base_mean_gap_ms: scale(base_mean_gap_ms),
                burst_every_ms: scale(burst_every_ms),
                burst_size,
                burst_spread_ms,
            },
            Self::ClosedLoop { users, think_ms } => Self::ClosedLoop {
                users,
                think_ms: (scale(think_ms.0), scale(think_ms.1)),
            },
            Self::Fixed { gap_ms } => Self::Fixed {
                gap_ms: scale(gap_ms),
            },
        }
    }

    /// Whether the pattern needs to be told when workloads are over:
    /// whether it is a [`ClosedLoop`](Self::ClosedLoop).
    #[must_use]
    pub fn is_closed_loop(&self) -> bool {
        matches!(self, Self::ClosedLoop { .. })
    }

    /// What is wrong with the pattern: each a
    /// [`SimError::Scenario`] whose path is the field's, from the
    /// pattern on, such as `diurnal.peak_to_trough_bp`.
    #[must_use]
    pub fn problems(&self) -> Vec<SimError> {
        let mut found = Vec::new();
        let mut zero = |field: &str, value: u64| {
            if value == 0 {
                found.push(SimError::scenario(field, "must be above zero"));
            }
        };
        match *self {
            Self::Poisson { mean_gap_ms } => zero("poisson.mean_gap_ms", mean_gap_ms),
            Self::Diurnal {
                mean_gap_ms,
                peak_to_trough_bp,
                period_ms,
                ..
            } => {
                zero("diurnal.mean_gap_ms", mean_gap_ms);
                zero("diurnal.period_ms", period_ms);
                if u64::from(peak_to_trough_bp) < FULL_BP {
                    found.push(SimError::scenario(
                        "diurnal.peak_to_trough_bp",
                        format!(
                            "{peak_to_trough_bp} is below {FULL_BP} basis points: the peak is at \
                             least the trough"
                        ),
                    ));
                }
            }
            Self::Bursts {
                burst_every_ms,
                burst_size,
                ..
            } => {
                zero("bursts.burst_every_ms", burst_every_ms);
                zero("bursts.burst_size", u64::from(burst_size));
            }
            Self::ClosedLoop { users, think_ms } => {
                zero("closed_loop.users", u64::from(users));
                if think_ms.1 < think_ms.0 {
                    found.push(SimError::scenario(
                        "closed_loop.think_ms",
                        format!(
                            "ends at {} ms, before it starts at {} ms",
                            think_ms.1, think_ms.0
                        ),
                    ));
                }
            }
            Self::Fixed { gap_ms } => zero("fixed.gap_ms", gap_ms),
        }
        found
    }
}

// ---------------------------------------------------------------------
// The logarithm
// ---------------------------------------------------------------------

/// `log2(1 + i / 256)` in Q32, for `i` from 0 to 256: worked out by
/// squaring. Squaring a number doubles its logarithm, so the bits of
/// the logarithm of a number in [1, 2) come out one at a time: square
/// it, and if it reaches 2 the next bit is 1 and it is halved.
const fn log2_step(i: u64) -> u64 {
    if i >= 256 {
        return 1 << 32;
    }
    // The number, in Q62: 1 + i / 256.
    let mut x: u128 = ((256 + i) as u128) << 54;
    let two: u128 = 2 << 62;
    // 34 bits, of which two are for rounding.
    let mut bits: u64 = 0;
    let mut n = 0;
    while n < 34 {
        x = (x * x) >> 62;
        bits <<= 1;
        if x >= two {
            bits |= 1;
            x >>= 1;
        }
        n += 1;
    }
    (bits + 2) >> 2
}

/// The table [`log2_q32`] reads: entry `i` is `log2(1 + i / 256)` in
/// Q32, to the nearest. 256 steps, and the end of the last.
pub const LOG2_TABLE: [u64; 257] = {
    let mut table = [0; 257];
    let mut i = 0;
    while i <= 256 {
        table[i] = log2_step(i as u64);
        i += 1;
    }
    table
};

/// ln 2 in Q32, to the nearest: 0.693 147 180 56 × 2³².
pub const LN2_Q32: u64 = 0xB172_17F8;

/// The base-2 logarithm of the whole number `n`, in Q32 fixed point:
/// `log2_q32(8)` is `3 << 32`. The logarithm of 0 is given as 0.
///
/// The whole part is the place of the highest bit of `n`. The fraction
/// is read from [`LOG2_TABLE`] by the eight bits below that, and
/// interpolated in a straight line by the 32 bits below those. At the
/// table's entries it is the logarithm to the nearest Q32; between
/// them it is below it by at most 2.9 × 10⁻⁶.
///
/// A Q32.32 number `x` is the whole number `x` over 2³², so its
/// logarithm is `log2_q32(x)` less `32 << 32`.
#[must_use]
pub fn log2_q32(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let zeros = n.leading_zeros();
    let whole = u64::from(63 - zeros);
    // The mantissa, its highest bit at the top: 1.xxx in Q63.
    let mantissa = n << zeros;
    let index = ((mantissa >> 55) & 0xFF) as usize;
    let between = (mantissa >> 23) & 0xFFFF_FFFF;
    let (lo, hi) = (LOG2_TABLE[index], LOG2_TABLE[index + 1]);
    let fraction = lo + (((hi - lo) * between) >> 32);
    (whole << 32) + fraction
}

/// `−ln((u + 1) / 2⁶⁴)` in Q32: the negative natural logarithm of the
/// number in (0, 1] that the 64 random bits `u` stand for.
#[must_use]
pub fn neg_ln_q32(u: u64) -> u64 {
    let Some(n) = u.checked_add(1) else {
        // All of 2⁶⁴ over 2⁶⁴: the logarithm of one.
        return 0;
    };
    let neg_log2 = (64_u64 << 32) - log2_q32(n);
    ((u128::from(neg_log2) * u128::from(LN2_Q32) + (1 << 31)) >> 32) as u64
}

/// A gap drawn from the exponential distribution of mean `mean_ms`,
/// to the nearest millisecond: `−mean · ln U`, for `U` drawn evenly
/// from (0, 1]. One draw of `rng`.
///
/// The unit is the caller's: a mean in nanoseconds gives a gap in
/// nanoseconds. The longest gap there is is 44.4 times the mean. A
/// mean of a few units is rounded coarsely: gaps of mean 3 average
/// 2.99.
pub fn exp_gap(rng: &mut Rng, mean_ms: u64) -> u64 {
    let neg_ln = neg_ln_q32(rng.next_u64());
    let gap = (u128::from(mean_ms) * u128::from(neg_ln) + (1 << 31)) >> 32;
    u64::try_from(gap).unwrap_or(u64::MAX)
}

// ---------------------------------------------------------------------
// The diurnal rate
// ---------------------------------------------------------------------

/// The cosine of `k × 15°`, in millionths, for `k` from 0 to 23.
const COS_PPM: [i64; DIURNAL_STEPS] = [
    1_000_000, 965_926, 866_025, 707_107, 500_000, 258_819, 0, -258_819, -500_000, -707_107,
    -866_025, -965_926, -1_000_000, -965_926, -866_025, -707_107, -500_000, -258_819, 0, 258_819,
    500_000, 707_107, 866_025, 965_926,
];

const NS_PER_MS: u64 = 1_000_000;

/// The rate of a diurnal pattern over its period, as weights: the
/// rate at a moment is its weight's share of the highest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiurnalRate {
    /// The weight at the beginning of each step: the highest first.
    weights: [u64; DIURNAL_STEPS],
    period_ns: u128,
    phase_ns: u128,
    /// The mean gap of the candidates thinning starts from, in
    /// nanoseconds: that of the highest rate.
    candidate_gap_ns: u64,
}

impl DiurnalRate {
    /// The rate of [`ArrivalPattern::Diurnal`] with these fields. A
    /// ratio below one counts as one, and a period of nothing as one
    /// millisecond.
    #[must_use]
    pub fn new(mean_gap_ms: u64, peak_to_trough_bp: u32, period_ms: u64, phase_ms: u64) -> Self {
        let ratio = i64::from(peak_to_trough_bp).max(FULL_BP as i64);
        // weight = (ratio + 1) + (ratio − 1) · cos: from 2 · ratio at
        // the peak down to 2 at the trough, in units of 10 000 ppm.
        let weights = COS_PPM.map(|cos| {
            let weight = (ratio + FULL_BP as i64) * 1_000_000 + (ratio - FULL_BP as i64) * cos;
            weight as u64
        });
        // The mean weight is (ratio + 1), the highest 2 · ratio.
        let mean_ns = u128::from(mean_gap_ms) * u128::from(NS_PER_MS);
        let candidate = mean_ns * (ratio as u128 + u128::from(FULL_BP)) / (2 * ratio as u128);
        let period_ns = u128::from(period_ms.max(1)) * u128::from(NS_PER_MS);
        Self {
            weights,
            period_ns,
            phase_ns: (u128::from(phase_ms) * u128::from(NS_PER_MS)) % period_ns,
            candidate_gap_ns: u64::try_from(candidate).unwrap_or(u64::MAX).max(1),
        }
    }

    /// The highest weight: that of the peak.
    #[must_use]
    pub fn peak_weight(&self) -> u64 {
        self.weights[0]
    }

    /// The weight at `at_ns` nanoseconds into the run: between two
    /// steps, on the straight line from the one to the other.
    #[must_use]
    pub fn weight_at(&self, at_ns: u64) -> u64 {
        // How far into the period, counted from the peak.
        let into = (u128::from(at_ns) + self.period_ns - self.phase_ns) % self.period_ns;
        let scaled = into * DIURNAL_STEPS as u128;
        let step = (scaled / self.period_ns) as usize;
        let between = scaled % self.period_ns;
        let from = i128::from(self.weights[step]);
        let to = i128::from(self.weights[(step + 1) % DIURNAL_STEPS]);
        (from + (to - from) * between as i128 / self.period_ns as i128) as u64
    }
}

// ---------------------------------------------------------------------
// The generator
// ---------------------------------------------------------------------

/// Where a pattern stands.
#[derive(Clone, Debug)]
enum Cursor {
    Poisson {
        mean_gap_ms: u64,
        at: u64,
    },
    Diurnal {
        rate: DiurnalRate,
        at_ns: u64,
    },
    Bursts {
        base_mean_gap_ms: u64,
        /// The next arrival of the process beneath; `None` without one.
        base_next: Option<u64>,
        burst_every_ms: u64,
        burst_size: u32,
        burst_spread_ms: u64,
        /// The bursts drawn so far.
        bursts: u64,
        /// What is left of the burst last drawn, in order.
        pending: VecDeque<u64>,
    },
    ClosedLoop {
        think_ms: (u64, u64),
        /// The users who are thinking, by when they are done.
        thinking: BTreeSet<(u64, u32)>,
        /// The users who wait for a workload to be over.
        waiting: BTreeSet<u32>,
    },
    Fixed {
        gap_ms: u64,
        made: u64,
    },
}

/// When the arrivals of a pattern are, one at a time: the pattern and
/// the stream its gaps are drawn from, without the workloads.
#[derive(Clone, Debug)]
pub struct ArrivalTimes {
    pattern: ArrivalPattern,
    gaps: Rng,
    cursor: Cursor,
}

impl ArrivalTimes {
    /// The arrival times of `pattern`, drawn from `gaps`.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the pattern is [not
    /// one](ArrivalPattern::problems), with the field's path from the
    /// pattern on.
    pub fn new(pattern: ArrivalPattern, mut gaps: Rng) -> Result<Self> {
        if let Some(problem) = pattern.problems().into_iter().next() {
            return Err(problem);
        }
        let cursor = match pattern {
            ArrivalPattern::Poisson { mean_gap_ms } => Cursor::Poisson { mean_gap_ms, at: 0 },
            ArrivalPattern::Diurnal {
                mean_gap_ms,
                peak_to_trough_bp,
                period_ms,
                phase_ms,
            } => Cursor::Diurnal {
                rate: DiurnalRate::new(mean_gap_ms, peak_to_trough_bp, period_ms, phase_ms),
                at_ns: 0,
            },
            ArrivalPattern::Bursts {
                base_mean_gap_ms,
                burst_every_ms,
                burst_size,
                burst_spread_ms,
            } => Cursor::Bursts {
                base_mean_gap_ms,
                base_next: (base_mean_gap_ms > 0).then(|| exp_gap(&mut gaps, base_mean_gap_ms)),
                burst_every_ms,
                burst_size,
                burst_spread_ms,
                bursts: 0,
                pending: VecDeque::new(),
            },
            ArrivalPattern::ClosedLoop { users, think_ms } => Cursor::ClosedLoop {
                think_ms,
                thinking: (0..users)
                    .map(|user| (gaps.range_inclusive(think_ms.0, think_ms.1), user))
                    .collect(),
                waiting: BTreeSet::new(),
            },
            ArrivalPattern::Fixed { gap_ms } => Cursor::Fixed { gap_ms, made: 0 },
        };
        Ok(Self {
            pattern,
            gaps,
            cursor,
        })
    }

    /// The pattern.
    #[must_use]
    pub fn pattern(&self) -> &ArrivalPattern {
        &self.pattern
    }

    /// When the next arrival is, in milliseconds from the start of the
    /// run, and in a closed loop, whose it is. Times never go back.
    /// `None` when nothing more arrives by itself: in a closed loop,
    /// when every user waits for a workload to be over.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<(u64, Option<u32>)> {
        let gaps = &mut self.gaps;
        match &mut self.cursor {
            Cursor::Poisson { mean_gap_ms, at } => {
                *at = at.saturating_add(exp_gap(gaps, *mean_gap_ms));
                Some((*at, None))
            }
            Cursor::Diurnal { rate, at_ns } => loop {
                // Thinning: a candidate at the highest rate, kept with
                // the chance its moment's rate is of the highest.
                *at_ns = at_ns.saturating_add(exp_gap(gaps, rate.candidate_gap_ns));
                if *at_ns == u64::MAX {
                    break None;
                }
                if gaps.below(rate.peak_weight()) < rate.weight_at(*at_ns) {
                    break Some((*at_ns / NS_PER_MS, None));
                }
            },
            Cursor::Bursts {
                base_mean_gap_ms,
                base_next,
                burst_every_ms,
                burst_size,
                burst_spread_ms,
                bursts,
                pending,
            } => {
                if pending.is_empty() {
                    *bursts += 1;
                    let begins = bursts.saturating_mul(*burst_every_ms);
                    let mut moments: Vec<u64> = (0..*burst_size)
                        .map(|_| begins.saturating_add(gaps.range_inclusive(0, *burst_spread_ms)))
                        .collect();
                    moments.sort_unstable();
                    pending.extend(moments);
                }
                let burst = pending.front().copied().unwrap_or(u64::MAX);
                match *base_next {
                    Some(base) if base <= burst => {
                        *base_next = Some(base.saturating_add(exp_gap(gaps, *base_mean_gap_ms)));
                        Some((base, None))
                    }
                    _ => pending.pop_front().map(|at| (at, None)),
                }
            }
            Cursor::ClosedLoop {
                thinking, waiting, ..
            } => {
                let (at, user) = thinking.pop_first()?;
                waiting.insert(user);
                Some((at, Some(user)))
            }
            Cursor::Fixed { gap_ms, made } => {
                let at = made.saturating_mul(*gap_ms);
                *made += 1;
                Some((at, None))
            }
        }
    }

    /// Tells a closed loop that the workload `user` waited for is over
    /// at `now`: the user thinks, and hands in the next when done.
    /// Returns whether the user was waiting; `false` too for a pattern
    /// that is no closed loop.
    pub fn on_done(&mut self, user: u32, now: u64) -> bool {
        let Cursor::ClosedLoop {
            think_ms,
            thinking,
            waiting,
        } = &mut self.cursor
        else {
            return false;
        };
        if !waiting.remove(&user) {
            return false;
        }
        let thinks = self.gaps.range_inclusive(think_ms.0, think_ms.1);
        thinking.insert((now.saturating_add(thinks), user));
        true
    }
}

/// The arrivals of a run, one at a time: when each workload arrives,
/// and what it is. See the [module documentation](self).
///
/// The workloads are drawn from a [`WorkloadDist`] by the testkit's
/// [`generate`], for the tenancy and cluster of a [`WorkloadCtx`], and
/// each says it was submitted when it arrives.
#[derive(Clone, Debug)]
pub struct ArrivalGenerator {
    times: ArrivalTimes,
    dist: WorkloadDist,
    ctx: WorkloadCtx,
    origin: Timestamp,
    workloads: Rng,
    /// The users of a closed loop who wait, by their workload.
    users: BTreeMap<WorkloadId, u32>,
    /// How many more may arrive; `None` for any number.
    left: Option<u64>,
    made: u64,
    error: Option<SimError>,
}

impl ArrivalGenerator {
    /// The arrivals of `pattern`, with workloads drawn from `dist` for
    /// `ctx`, all following from `seed`: the scenario's seed, of which
    /// the stream [`ARRIVALS_STREAM`] is taken, and of that the
    /// streams [`GAPS_STREAM`] and [`WORKLOADS_STREAM`]. The run begins
    /// at `origin`: a workload that arrives `t` milliseconds in says
    /// it was submitted at `origin + t`.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the pattern is [not
    /// one](ArrivalPattern::problems), with the field's path from the
    /// pattern on; [`SimError::Testkit`] if `dist` cannot be drawn
    /// from for `ctx`: it names a queue or class the tenancy lacks.
    pub fn new(
        pattern: ArrivalPattern,
        dist: WorkloadDist,
        mut ctx: WorkloadCtx,
        seed: Seed,
        origin: Timestamp,
    ) -> Result<Self> {
        let stream = seed.derive(ARRIVALS_STREAM);
        let times = ArrivalTimes::new(pattern, Rng::new(stream.derive(GAPS_STREAM)))?;
        let mut workloads = Rng::new(stream.derive(WORKLOADS_STREAM));
        // Drawing none checks the distribution against the tenancy.
        generate(&dist, &mut ctx, &mut workloads, 0)?;
        Ok(Self {
            times,
            dist,
            ctx,
            origin,
            workloads,
            users: BTreeMap::new(),
            left: None,
            made: 0,
            error: None,
        })
    }

    /// The generator, giving at most `count` arrivals; any number with
    /// `None`.
    #[must_use]
    pub fn with_count(mut self, count: Option<u32>) -> Self {
        self.left = count.map(u64::from);
        self
    }

    /// The pattern.
    #[must_use]
    pub fn pattern(&self) -> &ArrivalPattern {
        self.times.pattern()
    }

    /// How many arrivals have been given.
    #[must_use]
    pub fn made(&self) -> u64 {
        self.made
    }

    /// Why [`next`](Self::next) stopped short, if a workload could not
    /// be drawn. Nothing arrives after that.
    #[must_use]
    pub fn error(&self) -> Option<&SimError> {
        self.error.as_ref()
    }

    /// The next arrival: when, in milliseconds from the start of the
    /// run, and the workload. `None` when no more arrive: the count is
    /// used up, or — in a closed loop — every user waits for a
    /// workload to be over, and [`on_done`](Self::on_done) is what
    /// brings the next.
    ///
    /// Arrivals come in the order of time. `now` is the time of the
    /// run: nothing arrives in the past, so an arrival the pattern has
    /// before `now` is given at `now`. The pattern itself is not moved
    /// by when it is asked.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self, now: u64) -> Option<(u64, Workload)> {
        if self.left == Some(0) || self.error.is_some() {
            return None;
        }
        let (at, user) = self.times.next()?;
        let at = at.max(now);
        self.ctx.at(Timestamp::from_millis(
            self.origin.as_millis().saturating_add(at),
        ));
        let workload = match generate(&self.dist, &mut self.ctx, &mut self.workloads, 1) {
            Ok(mut made) => made.pop()?,
            Err(error) => {
                self.error = Some(error.into());
                return None;
            }
        };
        if let Some(user) = user {
            self.users.insert(workload.id().clone(), user);
        }
        if let Some(left) = &mut self.left {
            *left -= 1;
        }
        self.made += 1;
        Some((at, workload))
    }

    /// The user who handed in `workload` and waits for it, in a closed
    /// loop.
    #[must_use]
    pub fn user_of(&self, workload: &WorkloadId) -> Option<u32> {
        self.users.get(workload).copied()
    }

    /// Tells a closed loop that the workload `user` waited for is
    /// over — finished, refused or withdrawn — at `now`: the user
    /// thinks, and hands in the next when done. Returns whether the
    /// user was waiting; `false` too for a pattern that is no closed
    /// loop, which needs no telling.
    pub fn on_done(&mut self, user: u32, now: u64) -> bool {
        self.users.retain(|_, waits| *waits != user);
        self.times.on_done(user, now)
    }

    /// [`on_done`](Self::on_done), by the workload that is over.
    pub fn on_workload_done(&mut self, workload: &WorkloadId, now: u64) -> bool {
        match self.user_of(workload) {
            Some(user) => self.on_done(user, now),
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_logarithm_of_a_power_of_two_is_its_exponent() {
        for exponent in 0..64 {
            assert_eq!(log2_q32(1 << exponent), exponent << 32, "2^{exponent}");
        }
        assert_eq!(log2_q32(0), 0);
        // Between two powers, between their exponents, and rising.
        let mut last = 0;
        for n in 1..5_000_u64 {
            let log = log2_q32(n);
            assert!(log >= last, "{n}");
            last = log;
        }
        assert_eq!(log2_q32(3) >> 32, 1);
        assert_eq!(log2_q32(u64::MAX) >> 32, 63);
    }

    #[test]
    fn the_table_begins_at_zero_ends_at_one_and_rises() {
        assert_eq!(LOG2_TABLE[0], 0);
        assert_eq!(LOG2_TABLE[256], 1 << 32);
        // log2(1.5), where the table's 128th entry is.
        assert_eq!(LOG2_TABLE[128], 2_512_394_810);
        assert!(LOG2_TABLE.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn the_negative_logarithm_of_one_is_nothing_and_of_a_half_is_ln_two() {
        assert_eq!(neg_ln_q32(u64::MAX), 0);
        // (2⁶³) / 2⁶⁴ is a half.
        assert_eq!(neg_ln_q32((1 << 63) - 1), LN2_Q32);
        // The smallest number there is: 64 · ln 2.
        assert_eq!(neg_ln_q32(0), 64 * LN2_Q32);
    }

    #[test]
    fn the_diurnal_weights_have_the_ratio_asked_for_and_the_mean_between() {
        for ratio_bp in [10_000_u32, 15_000, 30_000, 100_000] {
            let rate = DiurnalRate::new(1_000, ratio_bp, 86_400_000, 0);
            let (peak, trough) = (rate.weights[0], rate.weights[12]);
            assert_eq!(peak * 10_000, trough * u64::from(ratio_bp), "{ratio_bp}");
            assert_eq!(peak, *rate.weights.iter().max().unwrap());
            assert_eq!(trough, *rate.weights.iter().min().unwrap());
            // The cosines add up to nothing: the mean is half way.
            let mean = rate.weights.iter().sum::<u64>() / 24;
            assert_eq!(mean, (peak + trough) / 2);
            // Candidates come at the peak's rate: mean gap × mean / peak.
            let expected = 1_000 * NS_PER_MS as u128 * u128::from(mean) / u128::from(peak);
            assert_eq!(u128::from(rate.candidate_gap_ns), expected);
        }
    }

    #[test]
    fn the_diurnal_rate_is_a_line_between_its_steps_and_turns_with_the_phase() {
        let period_ms = 24_000;
        let rate = DiurnalRate::new(1_000, 30_000, period_ms, 0);
        let step_ns = period_ms * NS_PER_MS / 24;
        for step in 0..24_u64 {
            let (from, to) = (
                rate.weights[step as usize],
                rate.weights[(step as usize + 1) % 24],
            );
            assert_eq!(rate.weight_at(step * step_ns), from);
            let half = rate.weight_at(step * step_ns + step_ns / 2);
            assert_eq!(half, (from + to) / 2, "step {step}");
        }
        // A period on, the same.
        assert_eq!(rate.weight_at(5 * step_ns), rate.weight_at(29 * step_ns));
        // A phase of six steps puts the peak six steps in.
        let turned = DiurnalRate::new(1_000, 30_000, period_ms, 6_000);
        assert_eq!(turned.weight_at(6 * step_ns), rate.peak_weight());
        assert_eq!(turned.weight_at(18 * step_ns), rate.weights[12]);
        assert_eq!(turned.weight_at(0), rate.weights[18]);
    }

    #[test]
    fn every_pattern_names_what_is_wrong_with_it() {
        let path = |pattern: ArrivalPattern| -> Vec<String> {
            pattern
                .problems()
                .iter()
                .map(|problem| problem.path().unwrap().to_owned())
                .collect()
        };
        assert_eq!(
            path(ArrivalPattern::Poisson { mean_gap_ms: 0 }),
            ["poisson.mean_gap_ms"]
        );
        assert_eq!(path(ArrivalPattern::Fixed { gap_ms: 0 }), ["fixed.gap_ms"]);
        assert_eq!(
            path(ArrivalPattern::Diurnal {
                mean_gap_ms: 0,
                peak_to_trough_bp: 9_999,
                period_ms: 0,
                phase_ms: 0
            }),
            [
                "diurnal.mean_gap_ms",
                "diurnal.period_ms",
                "diurnal.peak_to_trough_bp"
            ]
        );
        assert_eq!(
            path(ArrivalPattern::Bursts {
                base_mean_gap_ms: 0,
                burst_every_ms: 0,
                burst_size: 0,
                burst_spread_ms: 0
            }),
            ["bursts.burst_every_ms", "bursts.burst_size"]
        );
        assert_eq!(
            path(ArrivalPattern::ClosedLoop {
                users: 0,
                think_ms: (5, 4)
            }),
            ["closed_loop.users", "closed_loop.think_ms"]
        );
        assert!(path(ArrivalPattern::Poisson { mean_gap_ms: 1 }).is_empty());
    }

    #[test]
    fn patterns_are_written_by_their_names() {
        let written = serde_json::to_string(&ArrivalPattern::ClosedLoop {
            users: 4,
            think_ms: (1_000, 5_000),
        })
        .unwrap();
        assert_eq!(
            written,
            r#"{"closed_loop":{"users":4,"think_ms":[1000,5000]}}"#
        );
        let read: ArrivalPattern = serde_json::from_str(r#"{"fixed":{"gap_ms":250}}"#).unwrap();
        assert_eq!(read, ArrivalPattern::Fixed { gap_ms: 250 });
        assert!(serde_json::from_str::<ArrivalPattern>(r#"{"fixed":{"every_ms":250}}"#).is_err());
    }
}
