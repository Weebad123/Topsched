//! Admission for the topsched scheduler.
//!
//! Admission decides which waiting workloads may try placement in a
//! scheduling cycle, and in what order, within each queue's quota and its
//! fair share of the cluster. It knows nothing of topology: it counts
//! GPUs per model, and leaves finding them to the placer.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`queue`] | [`PriorityRegistry`], [`QueueRegistry`], [`PendingEntry`], [`RunningEntry`] and the [`QueueState`] that holds them. |
//! | [`quota`] | [`QuotaLedger`]: what each queue is guaranteed, may use at most, and uses. |
//! | [`cohort`] | [`CohortView`]: lending and borrowing between the queues of a cohort. |
//! | [`fairshare`] | [`UsageHistory`] and [`standing_bp`](fairshare::standing_bp): how much a queue has had, against its weight. |
//! | [`aging`] | [`effective_priority`](aging::effective_priority): priority that grows with waiting. |
//! | [`ordering`] | [`OrderingPolicy`] and [`OrderedQueues`]: the order of a cycle. |
//!
//! The modules [`admit`], [`reservation`], [`backfill`] and [`preemption`]
//! are not yet implemented.
//!
//! # A cycle
//!
//! ```text
//! QueueState ──┐
//! QuotaLedger ─┼─► OrderedQueues::build ─► next() ─► try placement ─► on_tried()
//! UsageHistory ┘                              ▲                          │
//!                                             └──────────────────────────┘
//! ```
//!
//! [`OrderedQueues`] hands out the pending entries one at a time, the
//! most deserving first. After each, the caller says whether it was
//! admitted; an admission is charged to the queue at once, so the queue's
//! next entry competes with what the queue now holds. The ordering also
//! says which admissions quota allows: within the queue's limit, covered
//! by its guarantee or by what its cohort can lend, and never by taking
//! what a lender is itself waiting to use. Nothing the
//! ordering does changes the [`QueueState`], the [`QuotaLedger`] or the
//! [`UsageHistory`] it was built from: the caller commits what it
//! decides.
//!
//! # Conventions
//!
//! * Shares are in basis points (10 000 = the whole cluster), time in
//!   milliseconds and usage in GPU-milliseconds.
//! * Arithmetic is integer only and deterministic: the same inputs give
//!   the same order on every run and every platform.
//! * Queries about a queue, cohort or model that is not known answer
//!   zero, `false` or nothing. Changes to one return an
//!   [`AdmissionError`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DurationMs, QueueId, WorkloadId};

pub mod queue;

pub mod quota;

pub mod cohort;

pub mod fairshare;

pub mod aging;

pub mod ordering;

/// The admission decision for one workload. Not yet implemented.
pub mod admit;

/// Reservations for workloads that would otherwise starve. Not yet
/// implemented.
pub mod reservation;

/// Backfilling reserved capacity. Not yet implemented.
pub mod backfill;

/// Choosing workloads to preempt. Not yet implemented.
pub mod preemption;

pub use topsched_model;

pub use crate::cohort::CohortView;
pub use crate::fairshare::UsageHistory;
pub use crate::ordering::{OrderedQueues, OrderingPolicy};
pub use crate::queue::{
    CheckState, Finished, PendingEntry, PriorityRegistry, QueueRegistry, QueueState, RunningEntry,
};
pub use crate::quota::QuotaLedger;

/// One hundred percent, in basis points.
pub const FULL_SHARE_BP: u64 = 10_000;

/// What can go wrong in admission.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum AdmissionError {
    /// A queue was named that is not registered.
    #[error("unknown queue {0}")]
    UnknownQueue(QueueId),

    /// A priority class was named that is not registered.
    #[error("unknown priority class {0}")]
    UnknownPriorityClass(String),

    /// A workload asked for a priority class its queue does not allow.
    #[error("queue {queue} does not allow priority class {class}")]
    ClassNotAllowed {
        /// The queue the workload was submitted to.
        queue: QueueId,
        /// The class it asked for.
        class: String,
    },

    /// A workload was submitted that is already pending or running.
    #[error("workload {0} is already pending or running")]
    DuplicateWorkload(WorkloadId),

    /// A workload was named that is not in the state the operation needs.
    #[error("unknown workload {0}")]
    UnknownWorkload(WorkloadId),

    /// A model value was invalid, or two values contradict each other.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// An intermediate value did not fit its integer type.
    #[error("arithmetic overflow while computing {0}")]
    Overflow(&'static str),
}

/// GPUs per model: a demand, a usage or a capacity.
///
/// The helpers in [`demand`] keep entries of zero out of the maps they
/// produce.
pub type GpuDemand = BTreeMap<GpuModel, u32>;

/// Arithmetic on [`GpuDemand`]s.
pub mod demand {
    use super::{AdmissionError, GpuDemand};

    /// The GPUs of every model together.
    #[must_use]
    pub fn total(demand: &GpuDemand) -> u64 {
        demand.values().map(|&gpus| u64::from(gpus)).sum()
    }

    /// Adds `other` to `into`, model by model. Amounts of zero add no
    /// entry.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::Overflow`] if a model's sum overflows
    /// `u32`. `into` is then left as it was.
    pub fn add(into: &mut GpuDemand, other: &GpuDemand) -> Result<(), AdmissionError> {
        let overflows = other.iter().any(|(model, &gpus)| {
            into.get(model)
                .is_some_and(|&have| have.checked_add(gpus).is_none())
        });
        if overflows {
            return Err(AdmissionError::Overflow("GPU demand"));
        }
        for (model, &gpus) in other {
            if gpus > 0 {
                *into.entry(model.clone()).or_insert(0) += gpus;
            }
        }
        Ok(())
    }

    /// `from` less `other`, model by model, or `None` if `other` asks for
    /// more of some model than `from` has. Models that come to zero have
    /// no entry in the result.
    #[must_use]
    pub fn checked_sub(from: &GpuDemand, other: &GpuDemand) -> Option<GpuDemand> {
        let short = other
            .iter()
            .any(|(model, &gpus)| from.get(model).copied().unwrap_or(0) < gpus);
        if short {
            return None;
        }
        Some(
            from.iter()
                .map(|(model, &have)| (model, have - other.get(model).copied().unwrap_or(0)))
                .filter(|&(_, left)| left > 0)
                .map(|(model, left)| (model.clone(), left))
                .collect(),
        )
    }
}

/// Settings of admission.
///
/// Deserialization fills in missing fields from [`Default`]. The fields
/// are public, so a value built or changed by hand should be checked with
/// [`validate`](Self::validate).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdmissionConfig {
    /// How long it takes past usage to count half as much in a queue's
    /// fair-share standing. Above zero. Default 24 hours.
    pub half_life: DurationMs,
    /// The weight of what a queue holds now in its standing. Default 1.
    pub current_weight: u32,
    /// The weight of what a queue used in the past in its standing.
    /// Default 1. The two weights may not both be zero.
    pub history_weight: u32,
    /// The time a workload waits for each point of priority it gains.
    /// Above zero. Default 6 hours.
    ///
    /// Priority is compared before fair share, so one point outranks any
    /// difference in standing: among workloads of one class that have
    /// waited a step or more, the one that has waited longest goes first
    /// whatever its queue has had. Keep the step longer than workloads
    /// normally wait, so that aging rescues the stragglers and leaves
    /// the rest to fair share. A step shorter than the usual wait turns
    /// the order within a class into first come, first served across
    /// queues, and weights stop counting.
    pub aging_step: DurationMs,
    /// The most priority a workload can gain by waiting. Zero switches
    /// aging off. Default 1 000.
    pub aging_cap: u32,
    /// How the entries of one queue are ordered among themselves.
    /// Default [`OrderingPolicy::Fifo`].
    pub default_policy: OrderingPolicy,
    /// Queues ordered otherwise than by `default_policy`. Empty by
    /// default.
    pub queue_policies: BTreeMap<QueueId, OrderingPolicy>,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            half_life: DurationMs::from_millis(24 * 60 * 60 * 1_000),
            current_weight: 1,
            history_weight: 1,
            aging_step: DurationMs::from_millis(6 * 60 * 60 * 1_000),
            aging_cap: 1_000,
            default_policy: OrderingPolicy::Fifo,
            queue_policies: BTreeMap::new(),
        }
    }
}

impl AdmissionConfig {
    /// Checks that `half_life` and `aging_step` are above zero and that
    /// `current_weight` and `history_weight` are not both zero.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::Model`] holding a
    /// [`ModelError::InvalidQuantity`] that names the first offending
    /// field.
    pub fn validate(&self) -> Result<(), AdmissionError> {
        let invalid = |field, reason| {
            Err(ModelError::InvalidQuantity {
                field,
                value: 0,
                reason,
            }
            .into())
        };
        if self.half_life == DurationMs::ZERO {
            return invalid("half_life", "must be above zero");
        }
        if self.current_weight == 0 && self.history_weight == 0 {
            return invalid(
                "current_weight",
                "current_weight and history_weight must not both be zero",
            );
        }
        if self.aging_step == DurationMs::ZERO {
            return invalid("aging_step", "must be above zero");
        }
        Ok(())
    }

    /// The ordering policy of `queue`: its entry in `queue_policies`, or
    /// `default_policy`.
    #[must_use]
    pub fn policy_for(&self, queue: &QueueId) -> OrderingPolicy {
        self.queue_policies
            .get(queue)
            .copied()
            .unwrap_or(self.default_policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(entries: &[(GpuModel, u32)]) -> GpuDemand {
        entries.iter().cloned().collect()
    }

    const H: GpuModel = GpuModel::H100Sxm;
    const B: GpuModel = GpuModel::B200;

    #[test]
    fn demand_totals_do_not_overflow() {
        assert_eq!(demand::total(&GpuDemand::new()), 0);
        assert_eq!(demand::total(&of(&[(H, 8), (B, 3)])), 11);
        assert_eq!(
            demand::total(&of(&[(H, u32::MAX), (B, u32::MAX)])),
            2 * u64::from(u32::MAX)
        );
    }

    #[test]
    fn demand_adds_per_model_and_keeps_zeros_out() {
        let mut d = of(&[(H, 8)]);
        demand::add(&mut d, &of(&[(H, 2), (B, 4), (GpuModel::B300, 0)])).unwrap();
        assert_eq!(d, of(&[(H, 10), (B, 4)]));
        // An overflow on any model changes nothing.
        let before = d.clone();
        let err = demand::add(&mut d, &of(&[(B, 1), (H, u32::MAX - 9)])).unwrap_err();
        assert_eq!(err, AdmissionError::Overflow("GPU demand"));
        assert_eq!(d, before);
        demand::add(&mut d, &of(&[(H, u32::MAX - 10)])).unwrap();
        assert_eq!(d[&H], u32::MAX);
    }

    #[test]
    fn demand_subtracts_or_says_it_cannot() {
        let d = of(&[(H, 10), (B, 4)]);
        assert_eq!(
            demand::checked_sub(&d, &of(&[(H, 3)])),
            Some(of(&[(H, 7), (B, 4)]))
        );
        // A model that comes to zero is dropped.
        assert_eq!(
            demand::checked_sub(&d, &of(&[(B, 4)])),
            Some(of(&[(H, 10)]))
        );
        assert_eq!(demand::checked_sub(&d, &d), Some(GpuDemand::new()));
        assert_eq!(demand::checked_sub(&d, &GpuDemand::new()), Some(d.clone()));
        assert_eq!(demand::checked_sub(&d, &of(&[(B, 5)])), None);
        assert_eq!(demand::checked_sub(&d, &of(&[(GpuModel::B300, 1)])), None);
        // Asking for none of a model that is not there is no shortfall.
        assert_eq!(
            demand::checked_sub(&d, &of(&[(GpuModel::B300, 0)])),
            Some(d.clone())
        );
    }

    #[test]
    fn config_defaults_validate() {
        let config = AdmissionConfig::default();
        assert_eq!(config.half_life.as_millis(), 86_400_000);
        assert_eq!((config.current_weight, config.history_weight), (1, 1));
        assert_eq!(config.aging_step.as_millis(), 21_600_000);
        assert_eq!(config.aging_cap, 1_000);
        assert_eq!(config.default_policy, OrderingPolicy::Fifo);
        assert_eq!(config.validate(), Ok(()));
    }

    #[test]
    fn config_validation_names_the_field() {
        let field = |config: AdmissionConfig| match config.validate() {
            Err(AdmissionError::Model(ModelError::InvalidQuantity { field, .. })) => field,
            other => panic!("expected an invalid quantity, got {other:?}"),
        };
        let base = AdmissionConfig::default;
        assert_eq!(
            field(AdmissionConfig {
                half_life: DurationMs::ZERO,
                ..base()
            }),
            "half_life"
        );
        assert_eq!(
            field(AdmissionConfig {
                aging_step: DurationMs::ZERO,
                ..base()
            }),
            "aging_step"
        );
        assert_eq!(
            field(AdmissionConfig {
                current_weight: 0,
                history_weight: 0,
                ..base()
            }),
            "current_weight"
        );
        // One weight of zero is a choice, not a mistake; so is no aging.
        let one_sided = AdmissionConfig {
            current_weight: 0,
            aging_cap: 0,
            ..base()
        };
        assert_eq!(one_sided.validate(), Ok(()));
    }

    #[test]
    fn config_round_trips_and_fills_defaults() {
        let queue: QueueId = "research".parse().unwrap();
        let config = AdmissionConfig {
            half_life: DurationMs::from_millis(3_600_000),
            history_weight: 3,
            queue_policies: [(queue.clone(), OrderingPolicy::LeastAttainedService)].into(),
            ..AdmissionConfig::default()
        };
        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains(r#""queue_policies":{"research":"least-attained-service"}"#));
        assert_eq!(
            serde_json::from_str::<AdmissionConfig>(&json).unwrap(),
            config
        );
        assert_eq!(
            serde_json::from_str::<AdmissionConfig>("{}").unwrap(),
            AdmissionConfig::default()
        );
        assert!(serde_json::from_str::<AdmissionConfig>(r#"{"halflife": 1}"#).is_err());
        assert_eq!(
            config.policy_for(&queue),
            OrderingPolicy::LeastAttainedService
        );
        assert_eq!(
            config.policy_for(&"other".parse().unwrap()),
            OrderingPolicy::Fifo
        );
    }

    #[test]
    fn errors_name_the_problem() {
        let queue: QueueId = "q".parse().unwrap();
        let workload: WorkloadId = "w".parse().unwrap();
        let cases = [
            (
                AdmissionError::UnknownQueue(queue.clone()),
                "unknown queue q",
            ),
            (
                AdmissionError::UnknownPriorityClass("gold".into()),
                "unknown priority class gold",
            ),
            (
                AdmissionError::ClassNotAllowed {
                    queue,
                    class: "gold".into(),
                },
                "queue q does not allow priority class gold",
            ),
            (
                AdmissionError::DuplicateWorkload(workload.clone()),
                "workload w is already pending or running",
            ),
            (
                AdmissionError::UnknownWorkload(workload),
                "unknown workload w",
            ),
            (
                AdmissionError::Overflow("quota in use"),
                "arithmetic overflow while computing quota in use",
            ),
        ];
        for (error, text) in cases {
            assert_eq!(error.to_string(), text);
        }
        let model = ModelError::Inconsistent { reason: "x".into() };
        assert_eq!(
            AdmissionError::from(model.clone()).to_string(),
            model.to_string()
        );
    }
}
