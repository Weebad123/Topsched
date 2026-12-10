//! Tunable model parameters, and fitting them to measurements.
//!
//! Each [`Tier`] has a per-step latency `alpha_ns` and an efficiency: the
//! share of the path's bottleneck bandwidth a collective actually gets.
//! The defaults are nominal; calibrate before trusting absolute numbers.
//!
//! # Fitting
//!
//! [`fit`] takes measured collective times and, per tier, solves the
//! least-squares line `time = α + x·k`, where each sample is first divided
//! by its collective's [`RanksFactor`]:
//!
//! ```text
//! y = measured_ns / alpha_steps
//! x = bytes × bytes_num / (bytes_den × alpha_steps)
//! ```
//!
//! so that every collective reduces to "one latency plus `x` bytes". The
//! slope `k` (ns per byte) is converted to an efficiency against the
//! tier's nominal bandwidth `B`: `e = 8 × 10⁷ / (B × k)` basis points.
//! All arithmetic is integer, on `i128`; `y` is kept in thousandths of a
//! nanosecond so that sub-nanosecond latencies per step survive.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use topsched_model::shape::Collective;

use crate::collectives::{prefers_tree, ranks_factor, RanksFactor};
use crate::links::Tier;
use crate::PerfError;

/// Full efficiency, in basis points.
pub const FULL_EFFICIENCY_BP: u32 = 10_000;

/// The latency and efficiency of one tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierParams {
    /// Latency of one step of a collective, in nanoseconds. Must be > 0.
    pub alpha_ns: u64,
    /// Share of the bottleneck bandwidth achieved, in basis points.
    /// Between 1 and 10 000.
    pub efficiency_bp: u32,
}

/// The parameters of the performance model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerfParams {
    /// Per tier: latency and efficiency. Must hold every tier.
    pub tiers: BTreeMap<Tier, TierParams>,
    /// All-reduces of fewer bytes than this use the tree algorithm.
    pub tree_threshold_bytes: u64,
    /// Whether all-reduces spanning NVLink domains may use the
    /// hierarchical algorithm.
    pub hierarchical: bool,
}

impl Default for PerfParams {
    /// Nominal; calibrate before trusting.
    ///
    /// | Tier | `alpha_ns` | `efficiency_bp` |
    /// | --- | --- | --- |
    /// | Nvlink | 1 000 | 8 000 |
    /// | Leaf | 3 000 | 9 000 |
    /// | Spine | 5 000 | 9 000 |
    /// | Core | 7 000 | 8 500 |
    ///
    /// `tree_threshold_bytes` is 1 MiB and `hierarchical` is true.
    fn default() -> Self {
        let tier = |alpha_ns, efficiency_bp| TierParams {
            alpha_ns,
            efficiency_bp,
        };
        Self {
            tiers: BTreeMap::from([
                (Tier::Nvlink, tier(1_000, 8_000)),
                (Tier::Leaf, tier(3_000, 9_000)),
                (Tier::Spine, tier(5_000, 9_000)),
                (Tier::Core, tier(7_000, 8_500)),
            ]),
            tree_threshold_bytes: 1 << 20,
            hierarchical: true,
        }
    }
}

impl PerfParams {
    /// Checks that every tier is present, with `alpha_ns > 0` and
    /// `efficiency_bp` in `1..=10 000`.
    ///
    /// # Errors
    ///
    /// Returns [`PerfError::InvalidParams`] naming the first problem.
    pub fn validate(&self) -> Result<(), PerfError> {
        for tier in Tier::ALL {
            let Some(p) = self.tiers.get(&tier) else {
                return Err(PerfError::InvalidParams(format!(
                    "tier {tier:?} has no parameters"
                )));
            };
            if p.alpha_ns == 0 {
                return Err(PerfError::InvalidParams(format!(
                    "tier {tier:?}: alpha_ns must be greater than 0"
                )));
            }
            if !(1..=FULL_EFFICIENCY_BP).contains(&p.efficiency_bp) {
                return Err(PerfError::InvalidParams(format!(
                    "tier {tier:?}: efficiency_bp must be between 1 and {FULL_EFFICIENCY_BP}, got {}",
                    p.efficiency_bp
                )));
            }
        }
        Ok(())
    }

    /// The parameters of `tier`.
    ///
    /// # Panics
    ///
    /// Panics if `tier` is missing, which [`validate`](Self::validate)
    /// rules out.
    #[must_use]
    #[track_caller]
    pub fn tier(&self, tier: Tier) -> &TierParams {
        match self.tiers.get(&tier) {
            Some(p) => p,
            None => panic!("tier {tier:?} has no parameters; validate PerfParams first"),
        }
    }
}

/// One measured collective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    /// The tier the collective ran over.
    pub tier: Tier,
    /// The collective measured.
    pub collective: Collective,
    /// Ranks taking part. At least 2.
    pub ranks: u32,
    /// Bytes per rank.
    pub bytes: u64,
    /// Measured time, in nanoseconds.
    pub measured_ns: u64,
}

impl Sample {
    /// The factor this sample is normalised by. All-reduce samples are
    /// taken to have used the algorithm `threshold` picks for their size.
    fn factor(&self, threshold: u64) -> RanksFactor {
        ranks_factor(
            self.collective,
            self.ranks,
            prefers_tree(self.bytes, threshold),
        )
    }
}

/// Thousandths of a nanosecond per nanosecond.
const Y_SCALE: i128 = 1_000;

/// `a / b` rounded to nearest, ties up, for `b > 0`.
fn div_round(a: i128, b: i128) -> i128 {
    (a + b / 2).div_euclid(b)
}

/// Fits each tier's latency and efficiency to `samples`, starting from
/// `base`.
///
/// A tier is refitted when it has at least two samples whose normalised
/// sizes differ; other tiers keep their `base` values. Fitted values are
/// clamped to the valid ranges: `alpha_ns ≥ 1` and `efficiency_bp` in
/// `1..=10 000`. A slope of zero or less means "faster than the nominal
/// bandwidth" and gives full efficiency.
///
/// `nominal_bandwidth` holds each tier's typical per-GPU bandwidth, in
/// Mbps, which the efficiency is measured against.
///
/// # Errors
///
/// * [`PerfError::InvalidParams`] if `base` fails validation, a sample
///   has fewer than 2 ranks, or a tier being refitted has no nonzero
///   nominal bandwidth.
/// * [`PerfError::Overflow`] if the sums overflow `i128`.
pub fn fit(
    samples: &[Sample],
    base: &PerfParams,
    nominal_bandwidth: &BTreeMap<Tier, u64>,
) -> Result<PerfParams, PerfError> {
    base.validate()?;
    if let Some(bad) = samples.iter().find(|s| s.ranks < 2) {
        return Err(PerfError::InvalidParams(format!(
            "a calibration sample needs at least 2 ranks, got {}",
            bad.ranks
        )));
    }

    let mut out = base.clone();
    for tier in Tier::ALL {
        let points: Vec<(i128, i128)> = samples
            .iter()
            .filter(|s| s.tier == tier)
            .map(|s| normalise(s, base.tree_threshold_bytes))
            .collect();
        let distinct = points.iter().any(|p| p.0 != points[0].0);
        if points.len() < 2 || !distinct {
            continue;
        }
        let bandwidth = nominal_bandwidth
            .get(&tier)
            .copied()
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                PerfError::InvalidParams(format!(
                    "tier {tier:?} has samples but no nominal bandwidth"
                ))
            })?;
        let fitted = fit_line(&points, bandwidth)?;
        out.tiers.insert(tier, fitted);
    }
    Ok(out)
}

/// `(x, y)` for one sample: normalised bytes and thousandths of a ns.
fn normalise(sample: &Sample, threshold: u64) -> (i128, i128) {
    let f = sample.factor(threshold);
    let steps = i128::from(f.alpha_steps.max(1));
    let x_num = i128::from(sample.bytes) * i128::from(f.bytes_num);
    let x = div_round(x_num, i128::from(f.bytes_den) * steps);
    let y = div_round(i128::from(sample.measured_ns) * Y_SCALE, steps);
    (x, y)
}

/// Least squares on `points`, converted to tier parameters.
fn fit_line(points: &[(i128, i128)], bandwidth_mbps: u64) -> Result<TierParams, PerfError> {
    let overflow = || PerfError::Overflow("calibration least squares");
    let add = |a: i128, b: i128| a.checked_add(b).ok_or_else(overflow);
    let mul = |a: i128, b: i128| a.checked_mul(b).ok_or_else(overflow);

    let count = i128::try_from(points.len()).map_err(|_| overflow())?;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0, 0, 0, 0);
    for &(x, y) in points {
        sx = add(sx, x)?;
        sy = add(sy, y)?;
        sxx = add(sxx, mul(x, x)?)?;
        sxy = add(sxy, mul(x, y)?)?;
    }
    // slope = k_num / k_den, in thousandths of a ns per byte.
    let k_num = mul(count, sxy)? - mul(sx, sy)?;
    let k_den = mul(count, sxx)? - mul(sx, sx)?;
    debug_assert!(k_den > 0, "points have distinct x");

    // α = (Σy − slope·Σx) / count, back from thousandths.
    let alpha_milli = div_round(sy - div_round(mul(sx, k_num)?, k_den), count);
    let alpha_ns = div_round(alpha_milli, Y_SCALE).clamp(1, i128::from(u64::MAX));

    // k ns/byte = k_num / (1 000 k_den), and e = 8×10⁷ / (B k).
    let efficiency = if k_num <= 0 {
        i128::from(FULL_EFFICIENCY_BP)
    } else {
        let num = mul(mul(80_000_000, Y_SCALE)?, k_den)?;
        let den = mul(i128::from(bandwidth_mbps), k_num)?;
        div_round(num, den).clamp(1, i128::from(FULL_EFFICIENCY_BP))
    };

    Ok(TierParams {
        alpha_ns: alpha_ns as u64,
        efficiency_bp: efficiency as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        PerfParams::default().validate().unwrap();
    }

    #[test]
    fn div_round_rounds_to_nearest() {
        assert_eq!(div_round(7, 2), 4);
        assert_eq!(div_round(5, 3), 2);
        assert_eq!(div_round(4, 3), 1);
        assert_eq!(div_round(-7, 2), -3);
        assert_eq!(div_round(-8, 3), -3);
    }
}
