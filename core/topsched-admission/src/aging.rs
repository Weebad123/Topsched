//! Priority that grows with waiting.
//!
//! A workload that waits gains one point of priority for every
//! [`aging_step`](AdmissionConfig::aging_step) it has been pending, so
//! that within a priority class the long-waiting are not passed over for
//! ever by queues with a better fair-share standing. The gain is bounded
//! twice:
//!
//! * by [`aging_cap`](AdmissionConfig::aging_cap);
//! * by the gap to the next higher class, less one: however long a
//!   workload waits, it stays below every workload of a higher class.
//!
//! ```text
//! effective = value + min(aging_cap, (now − pending_since) / aging_step, gap − 1)
//! gap       = next higher class value − value
//! ```
//!
//! A workload of the highest class has no gap to respect and is bounded
//! by the cap alone.
//!
//! # Aging and fair share
//!
//! The order of a cycle compares effective priority before fair-share
//! standing. Aging therefore overrides fair share, within a class, as
//! soon as it gives one workload a point more than another: see
//! [`aging_step`](AdmissionConfig::aging_step) for what that means for
//! choosing the step.

use topsched_model::ids::Timestamp;

use crate::queue::{PendingEntry, PriorityRegistry};
use crate::AdmissionConfig;

/// The priority `entry` competes with at `now`: its class value plus what
/// it has gained by waiting. See the [module documentation](self).
///
/// Waiting counts from the entry's `pending_since`; a `now` before that
/// gains nothing. An `aging_step` of zero, which
/// [`AdmissionConfig::validate`] refuses, gains nothing either.
#[must_use]
pub fn effective_priority(
    entry: &PendingEntry,
    registry: &PriorityRegistry,
    config: &AdmissionConfig,
    now: Timestamp,
) -> i64 {
    let value = i64::from(entry.class_value);
    let waited = now.saturating_sub(entry.pending_since).as_millis();
    let steps = match config.aging_step.as_millis() {
        0 => 0,
        step => waited / step,
    };
    // At most `u32::MAX`, so it fits an `i64` with room to spare.
    let mut gain = steps.min(u64::from(config.aging_cap)) as i64;
    if let Some(higher) = registry.next_higher_value(entry.class_value) {
        // `higher` is above `value`, so the gap is at least 1.
        gain = gain.min(i64::from(higher) - value - 1);
    }
    value + gain
}
