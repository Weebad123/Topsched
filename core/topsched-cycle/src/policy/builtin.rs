//! The hooks that come with the scheduler.

use topsched_admission::{PendingEntry, PreemptionPlan};
use topsched_model::constraints::PlacementBias;
use topsched_model::ids::Timestamp;
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::workload::{Workload, WorkloadKind};
use topsched_placement::Weights;

use super::traits::{AdmissionLimits, PreemptionGate, WeightsPolicy};

/// Weights by the kind of workload.
///
/// | Kind | Weights |
/// | --- | --- |
/// | Training, Batch | [`Weights::default`] |
/// | Inference | [`Weights::for_bias`] of [`PlacementBias::Spread`]: replicas apart, fragmentation at half weight |
/// | Interactive | the default with the Fragmentation weight doubled: a session comes and goes, and should not break up free capacity |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct KindWeights;

impl WeightsPolicy for KindWeights {
    fn name(&self) -> &'static str {
        "kind-weights"
    }

    fn weights(&self, workload: &Workload) -> Weights {
        match workload.kind() {
            WorkloadKind::Training | WorkloadKind::Batch => Weights::default(),
            WorkloadKind::Inference => Weights::for_bias(PlacementBias::Spread),
            WorkloadKind::Interactive => {
                let mut weights = Weights::default();
                weights.fragmentation = weights.fragmentation.saturating_mul(2);
                weights
            }
        }
    }
}

/// Lets every planned preemption go ahead.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AllowAllGate;

impl PreemptionGate for AllowAllGate {
    fn name(&self) -> &'static str {
        "allow-all"
    }

    fn allow(&self, _: &PendingEntry, _: &PreemptionPlan, _: Timestamp) -> Result<(), Reason> {
        Ok(())
    }
}

/// Refuses preemptions that would throw away too much work.
///
/// A plan whose victims together lose more than `max_lost_gpu_ms`
/// GPU-milliseconds of work is refused with
/// [`ReasonCode::PreemptionPending`]: the requester goes on waiting
/// until the victims have checkpointed or finished and a cheaper plan
/// turns up. A plan that loses exactly the limit is allowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MaxLostWorkGate {
    /// The most work a plan may lose, in GPU-milliseconds.
    pub max_lost_gpu_ms: u64,
}

impl PreemptionGate for MaxLostWorkGate {
    fn name(&self) -> &'static str {
        "max-lost-work"
    }

    fn params(&self) -> u64 {
        self.max_lost_gpu_ms
    }

    fn allow(
        &self,
        requester: &PendingEntry,
        plan: &PreemptionPlan,
        _: Timestamp,
    ) -> Result<(), Reason> {
        if plan.lost_gpu_ms <= self.max_lost_gpu_ms {
            return Ok(());
        }
        let mut reason = Reason::new(ReasonCode::PreemptionPending)
            .in_domain(plan.domain)
            .with_detail(format!(
                "preempting {} workload(s) for {} would lose {} GPU-ms of work; the limit is {}",
                plan.victims.len(),
                requester.workload,
                plan.lost_gpu_ms,
                self.max_lost_gpu_ms
            ));
        reason.level = Some(plan.level);
        Err(reason)
    }
}

/// The admissions [`FixedLimits`] allows by default.
pub const DEFAULT_MAX_ADMISSIONS: u32 = 256;

/// The same number of admissions in every cycle, however many
/// workloads wait. Default 256.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FixedLimits {
    /// The most workloads a cycle admits.
    pub max: u32,
}

impl Default for FixedLimits {
    fn default() -> Self {
        Self {
            max: DEFAULT_MAX_ADMISSIONS,
        }
    }
}

impl AdmissionLimits for FixedLimits {
    fn name(&self) -> &'static str {
        "fixed-limits"
    }

    fn params(&self) -> u64 {
        u64::from(self.max)
    }

    fn max_admissions(&self, _: usize) -> u32 {
        self.max
    }
}
