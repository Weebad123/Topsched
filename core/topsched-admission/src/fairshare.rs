//! How much a queue has had, against what it is entitled to.
//!
//! Fair sharing needs a memory: a queue that held half the cluster all
//! morning should stand behind one that held nothing, even when both hold
//! nothing now. [`UsageHistory`] is that memory, and [`standing_bp`]
//! turns it, together with what a queue holds now, into one number per
//! queue. The queue with the lowest standing is served first.
//!
//! # Decay
//!
//! A [`UsageHistory`] keeps, per queue and GPU model, the GPU time the
//! queue has used, in GPU-milliseconds, with older use counting for less:
//! use that lies one half-life back counts half. [`advance`] applies the
//! decay for the time that has passed; [`charge`] adds new use.
//!
//! Decay is computed in whole steps of 1/64 of a half-life. The factor
//! for `s` steps is `2^(−s/64)`: a shift for every 64 steps, and for the
//! rest a multiplication by an entry of a table of `2^(−i/64)` in Q32
//! fixed point. Time that does not fill a step is not lost: the
//! remainder is carried, exactly, and counts towards the next call. A
//! history advanced a millisecond at a time decays by the same steps as
//! one advanced once.
//!
//! A queue that holds `u` GPUs steadily and is charged for them as time
//! passes settles at `u × half_life / ln 2` GPU-milliseconds, about 1.44
//! half-lives' worth.
//!
//! # Standing
//!
//! ```text
//! current_share = max over models of in_use × 10 000 / capacity
//! history_share = max over models of decayed_gpu_ms × 10 000 / (capacity × half_life)
//! blended       = (current_share × current_weight + history_share × history_weight)
//!                 / (current_weight + history_weight)
//! standing      = blended × 1 000 / fair_share_weight
//! ```
//!
//! Every division rounds down. Taking the largest share over the models
//! is dominant-resource fairness: a queue is judged by the model it
//! leans on hardest. A model the cluster has no capacity of counts for
//! nothing.
//!
//! [`advance`]: UsageHistory::advance
//! [`charge`]: UsageHistory::charge

use std::collections::BTreeMap;

use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DurationMs, QueueId, Timestamp};

use crate::quota::QuotaLedger;
use crate::{AdmissionConfig, GpuDemand, FULL_SHARE_BP};

/// The steps of decay in one half-life.
pub const STEPS_PER_HALF_LIFE: u64 = 64;

/// What [`standing_bp`] multiplies the blended share by before dividing
/// by the queue's weight, so that weights up to 10 000 leave it some
/// precision.
pub const STANDING_SCALE: u64 = 1_000;

/// `2^(−i/64)` for `i` in `0..64`, in Q32 fixed point, rounded to
/// nearest.
const DECAY_Q32: [u64; STEPS_PER_HALF_LIFE as usize] = [
    0x1_0000_0000,
    0xfd3e_0c0d,
    0xfa83_b2db,
    0xf7d0_df73,
    0xf525_7d15,
    0xf281_773c,
    0xefe4_b99c,
    0xed4f_301f,
    0xeac0_c6e8,
    0xe839_6a50,
    0xe5b9_06e7,
    0xe33f_8973,
    0xe0cc_deec,
    0xde60_f482,
    0xdbfb_b798,
    0xd99d_15c2,
    0xd744_fccb,
    0xd4f3_5aac,
    0xd2a8_1d92,
    0xd063_33db,
    0xce24_8c15,
    0xcbec_14ff,
    0xc9b9_bd86,
    0xc78d_74c9,
    0xc567_2a11,
    0xc346_ccda,
    0xc12c_4cca,
    0xbf17_99b6,
    0xbd08_a39f,
    0xbaff_5ab2,
    0xb8fb_af47,
    0xb6fd_91e3,
    0xb504_f334,
    0xb311_c413,
    0xb123_f582,
    0xaf3b_78ad,
    0xad58_3eea,
    0xab7a_39b6,
    0xa9a1_5ab5,
    0xa7cd_93b5,
    0xa5fe_d6aa,
    0xa435_15ae,
    0xa270_4303,
    0xa0b0_5110,
    0x9ef5_3261,
    0x9d3e_d9a7,
    0x9b8d_39ba,
    0x99e0_4593,
    0x9837_f052,
    0x9694_2d37,
    0x94f4_efa9,
    0x935a_2b2f,
    0x91c3_d374,
    0x9031_dc43,
    0x8ea4_398b,
    0x8d1a_df5b,
    0x8b95_c1e4,
    0x8a14_d575,
    0x8898_0e81,
    0x871f_6197,
    0x85aa_c368,
    0x843a_28c4,
    0x82cd_8699,
    0x8164_d1f4,
];

/// `value × 2^(−steps/64)`, rounding down.
fn decay(value: u64, steps: u128) -> u64 {
    let halvings = steps / u128::from(STEPS_PER_HALF_LIFE);
    if halvings >= u128::from(u64::BITS) {
        return 0;
    }
    // Below 64, so both fit.
    let factor = DECAY_Q32[(steps % u128::from(STEPS_PER_HALF_LIFE)) as usize];
    let halved = value >> (halvings as u32);
    // The factor is at most 2^32, so the product is at most `halved`.
    ((u128::from(halved) * u128::from(factor)) >> 32) as u64
}

/// The GPU time each queue has used, with older use counting for less.
///
/// See the [module documentation](self#decay).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsageHistory {
    half_life: DurationMs,
    last_update: Timestamp,
    /// Time since the last step applied, in 64ths of a millisecond.
    /// Below the half-life in milliseconds: less than one step.
    carried: u64,
    usage: BTreeMap<QueueId, BTreeMap<GpuModel, u64>>,
}

impl UsageHistory {
    /// An empty history that starts at `now` and decays with the
    /// half-life of `config`.
    ///
    /// With a half-life of zero, which
    /// [`AdmissionConfig::validate`] refuses, nothing is remembered: any
    /// time passing clears the history.
    #[must_use]
    pub fn new(config: &AdmissionConfig, now: Timestamp) -> Self {
        Self {
            half_life: config.half_life,
            last_update: now,
            carried: 0,
            usage: BTreeMap::new(),
        }
    }

    /// The time it takes use to count half as much.
    #[must_use]
    pub fn half_life(&self) -> DurationMs {
        self.half_life
    }

    /// The latest time the history was advanced to: the time it was
    /// made, or the latest given to [`advance`](Self::advance).
    #[must_use]
    pub fn last_update(&self) -> Timestamp {
        self.last_update
    }

    /// Applies the decay for the time from
    /// [`last_update`](Self::last_update) to `now`, in whole steps of
    /// 1/64 of a half-life, carrying what does not fill a step. A `now`
    /// that is not later changes nothing.
    ///
    /// Advancing in many small calls or in one large one applies the
    /// same steps. The results differ only by the rounding down of each
    /// call that applies a step, less than one GPU-millisecond per entry.
    pub fn advance(&mut self, now: Timestamp) {
        let elapsed = now.saturating_sub(self.last_update).as_millis();
        if elapsed == 0 {
            return;
        }
        self.last_update = now;
        let half_life = u128::from(self.half_life.as_millis());
        if half_life == 0 {
            self.usage.clear();
            return;
        }
        // In 64ths of a millisecond, a step is `half_life` long.
        let waiting =
            u128::from(self.carried) + u128::from(elapsed) * u128::from(STEPS_PER_HALF_LIFE);
        let steps = waiting / half_life;
        // Below the half-life, which is a `u64`.
        self.carried = (waiting % half_life) as u64;
        if steps == 0 {
            return;
        }
        let mut spent = false;
        for used in self.usage.values_mut().flat_map(BTreeMap::values_mut) {
            *used = decay(*used, steps);
            spent |= *used == 0;
        }
        // Use that has decayed to nothing is forgotten.
        if spent {
            for models in self.usage.values_mut() {
                models.retain(|_, used| *used > 0);
            }
            self.usage.retain(|_, models| !models.is_empty());
        }
    }

    /// Adds `gpu_ms` GPU-milliseconds of `model` to the use of `queue`,
    /// stopping at `u64::MAX`. The use counts as of
    /// [`last_update`](Self::last_update): advance first.
    pub fn charge(&mut self, queue: &QueueId, model: &GpuModel, gpu_ms: u64) {
        if gpu_ms == 0 {
            return;
        }
        let models = match self.usage.get_mut(queue) {
            Some(models) => models,
            None => self.usage.entry(queue.clone()).or_default(),
        };
        match models.get_mut(model) {
            Some(used) => *used = used.saturating_add(gpu_ms),
            None => {
                models.insert(model.clone(), gpu_ms);
            }
        }
    }

    /// The decayed use of `model` by `queue`, in GPU-milliseconds.
    #[must_use]
    pub fn decayed(&self, queue: &QueueId, model: &GpuModel) -> u64 {
        self.usage
            .get(queue)
            .and_then(|models| models.get(model))
            .copied()
            .unwrap_or(0)
    }

    /// The decayed use of `queue`, model by model, in model order.
    /// Models it has no use of are left out.
    pub fn usage_of(&self, queue: &QueueId) -> impl Iterator<Item = (&GpuModel, u64)> + '_ {
        self.usage
            .get(queue)
            .into_iter()
            .flatten()
            .map(|(model, &used)| (model, used))
    }

    /// Forgets everything about `queue`.
    pub fn forget(&mut self, queue: &QueueId) {
        self.usage.remove(queue);
    }
}

fn saturate(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// The fair-share standing of `queue`: the share of the cluster it holds
/// and has held, against its `weight`. Lower is more deserving. See the
/// [module documentation](self#standing) for the formula.
///
/// * `capacity` is the GPUs of each model in the cluster.
/// * `weight` is the queue's
///   [`fair_share_weight`](topsched_model::tenancy::Queue::fair_share_weight);
///   zero counts as 1.
/// * The half-life and the two blend weights are `config`'s. If both
///   weights are zero the standing is zero.
///
/// A queue that is not known to the ledger or the history has used
/// nothing: its standing is zero. The result stops at `u64::MAX`.
#[must_use]
pub fn standing_bp(
    queue: &QueueId,
    history: &UsageHistory,
    ledger: &QuotaLedger,
    capacity: &GpuDemand,
    config: &AdmissionConfig,
    weight: u32,
) -> u64 {
    let full = u128::from(FULL_SHARE_BP);
    let of = |model: &GpuModel| {
        capacity
            .get(model)
            .map(|&gpus| u128::from(gpus))
            .filter(|&gpus| gpus > 0)
    };
    let current_share = ledger
        .usage_of(queue)
        .filter_map(|(model, in_use)| Some(u128::from(in_use) * full / of(model)?))
        .max()
        .unwrap_or(0);
    let half_life = u128::from(config.half_life.as_millis());
    let history_share = if half_life == 0 {
        0
    } else {
        history
            .usage_of(queue)
            .filter_map(|(model, used)| Some(u128::from(used) * full / (of(model)? * half_life)))
            .max()
            .unwrap_or(0)
    };
    let (now, past) = (
        u128::from(config.current_weight),
        u128::from(config.history_weight),
    );
    if now + past == 0 {
        return 0;
    }
    // Shares are below 2^78 and weights below 2^32: the sum fits.
    let blended = (current_share * now + history_share * past) / (now + past);
    saturate(blended.saturating_mul(u128::from(STANDING_SCALE)) / u128::from(weight.max(1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_two_to_the_minus_i_over_64() {
        for (i, &entry) in DECAY_Q32.iter().enumerate() {
            let exact = 2f64.powf(-(i as f64) / 64.0) * 4_294_967_296.0;
            assert_eq!(entry, exact.round() as u64, "entry {i}");
        }
        assert_eq!(DECAY_Q32[0], 1 << 32);
        // Entry 32 is 1/√2.
        assert_eq!(DECAY_Q32[32], 3_037_000_500);
        assert!(DECAY_Q32.windows(2).all(|pair| pair[0] > pair[1]));
        // One more step would be a half.
        assert!(DECAY_Q32[63] > 1 << 31);
    }

    #[test]
    fn decay_halves_every_64_steps() {
        assert_eq!(decay(1 << 40, 0), 1 << 40);
        assert_eq!(decay(1 << 40, 64), 1 << 39);
        assert_eq!(decay(1 << 40, 640), 1 << 30);
        assert_eq!(decay(u64::MAX, 63 * 64), 1);
        assert_eq!(decay(u64::MAX, 64 * 64), 0);
        assert_eq!(decay(u64::MAX, u128::MAX), 0);
        // 32 steps: 1/√2, rounding down.
        assert_eq!(decay(1_000_000_000, 32), 707_106_781);
        // 64 + 32 steps: half of that.
        assert_eq!(decay(1_000_000_000, 96), 353_553_390);
        assert_eq!(decay(0, 5), 0);
        assert_eq!(decay(1, 1), 0);
    }

    #[test]
    fn decay_is_monotone_in_steps_and_value() {
        let mut last = u64::MAX;
        for steps in 0..300u128 {
            let now = decay(123_456_789_012, steps);
            assert!(now <= last, "step {steps}");
            last = now;
            assert!(decay(1_000, steps) <= decay(1_001, steps));
        }
    }
}
