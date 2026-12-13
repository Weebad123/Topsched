//! The hooks of a policy.
//!
//! A hook is a small decision the cycle leaves to the policy: how a
//! workload's candidates are scored, whether a planned preemption may go
//! ahead, how many workloads one cycle admits. Each is a trait with one
//! method that decides and one that names the hook.
//!
//! # The rules for a hook
//!
//! * **Deterministic.** The same arguments always give the same answer:
//!   no clock, no random numbers, no state that changes between calls.
//!   The cycle's determinism rests on it.
//! * **Named.** [`name`](WeightsPolicy::name) goes into the policy's
//!   [fingerprint](crate::policy::PolicySet::fingerprint). Two hooks
//!   that can answer differently must not share a name, unless what
//!   tells them apart is in their [`params`](WeightsPolicy::params).
//! * **Parameters count.** A hook that is configured with a number, such
//!   as a limit, returns it from `params`, which goes into the
//!   fingerprint beside the name. A hook without settings leaves the
//!   default of zero.

use std::fmt;

use topsched_admission::{PendingEntry, PreemptionPlan};
use topsched_model::ids::Timestamp;
use topsched_model::reasons::Reason;
use topsched_model::workload::Workload;
use topsched_placement::Weights;

/// Chooses the weights a workload's candidate placements are scored
/// with.
pub trait WeightsPolicy: fmt::Debug + Send + Sync {
    /// The hook's name. See [the rules](self#the-rules-for-a-hook).
    fn name(&self) -> &'static str;

    /// The hook's settings, folded into one number; zero if it has
    /// none. See [the rules](self#the-rules-for-a-hook).
    fn params(&self) -> u64 {
        0
    }

    /// The weights for `workload`.
    fn weights(&self, workload: &Workload) -> Weights;
}

/// Decides whether a planned preemption may go ahead.
pub trait PreemptionGate: fmt::Debug + Send + Sync {
    /// The hook's name. See [the rules](self#the-rules-for-a-hook).
    fn name(&self) -> &'static str;

    /// The hook's settings, folded into one number; zero if it has
    /// none. See [the rules](self#the-rules-for-a-hook).
    fn params(&self) -> u64 {
        0
    }

    /// Whether `plan`, made for `requester`, may be carried out at
    /// `now`.
    ///
    /// # Errors
    ///
    /// The [`Reason`] the plan is refused for. It goes into the
    /// requester's reason trail.
    fn allow(
        &self,
        requester: &PendingEntry,
        plan: &PreemptionPlan,
        now: Timestamp,
    ) -> Result<(), Reason>;
}

/// Bounds the work of one cycle.
pub trait AdmissionLimits: fmt::Debug + Send + Sync {
    /// The hook's name. See [the rules](self#the-rules-for-a-hook).
    fn name(&self) -> &'static str;

    /// The hook's settings, folded into one number; zero if it has
    /// none. See [the rules](self#the-rules-for-a-hook).
    fn params(&self) -> u64 {
        0
    }

    /// The most workloads a cycle with `cycle_pending` workloads
    /// waiting may admit.
    fn max_admissions(&self, cycle_pending: usize) -> u32;
}
