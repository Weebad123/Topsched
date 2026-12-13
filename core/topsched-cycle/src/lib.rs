//! The scheduling cycle of the topsched scheduler.
//!
//! A cycle is a pure function: it reads [`CycleInputs`], a snapshot of
//! the cluster with the queues, the signals that arrived and what the
//! last cycle carried over, and returns a [`CycleOutput`], the decisions
//! it made, each as a unit that commits whole or not at all. It writes
//! nothing itself and reads no clock and no random source of its own:
//! the time and the seed are inputs. The same inputs under the same
//! policy always give the same output.
//!
//! This crate holds that function, [`Scheduler::run`], and its
//! contracts: what goes in, what comes out, and the policy that shapes
//! the decisions in between.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`clock`] | [`Clock`]: where the driver of a cycle gets `now` from. |
//! | [`rng`] | [`DetRng`], [`SplitMix64`] and [`derive_seed`](rng::derive_seed): deterministic random numbers. |
//! | [`policy`] | [`PolicyConfig`], the hooks of a [`PolicySet`], its fingerprint and the [`PolicyRegistry`]. |
//! | [`inputs`] | [`Signal`], [`CarryState`] and [`CycleInputs`], with the check that they agree with each other. |
//! | [`decisions`] | [`QueueOp`], [`Notice`], [`CommitUnit`] and [`CycleOutput`]: what a cycle hands back, and how it is applied. |
//! | [`lifecycle`] | What each lifecycle signal does to an allocation and its workload, and the sweep for what no signal reported. |
//! | [`resize`] | Replacing a failed GPU and scaling the replicas of a running workload. |
//! | [`explain`] | [`DecisionRecord`]: why a decision came out as it did, and the [`ExplainIndex`] that answers for it later. |
//! | [`cycle`] | The [`Scheduler`] and the phases of a cycle. |
//!
//! # The contracts
//!
//! * **Determinism.** Everything a cycle depends on is in its inputs or
//!   in its policy, and a policy is identified by its
//!   [fingerprint](PolicySet::fingerprint): a number that changes when
//!   any setting changes and is the same on every run and every
//!   platform. An output records the fingerprint it was made under.
//! * **Consistent inputs.** [`CycleInputs::validate`] checks every rule
//!   that ties the parts of the inputs together, so that the cycle can
//!   rely on them.
//! * **Atomic decisions.** A [`CommitUnit`] changes the cluster and the
//!   queues together or not at all: [`CommitUnit::commit`] and
//!   [`apply_queue_ops`](decisions::apply_queue_ops) leave everything as
//!   it was when any part of the change is refused.
//!
//! # Errors
//!
//! [`CycleError`] is for inputs that are invalid. A workload that cannot
//! be placed, a signal about something unknown or a preemption that is
//! not allowed are not errors: they are decisions, warnings and reasons
//! in the output.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use thiserror::Error;
use topsched_admission::AdmissionError;
use topsched_index::{DeltaError, IndexError};
use topsched_model::error::ModelError;
use topsched_placement::PlacementError;

pub mod clock;

pub mod rng;

pub mod policy;

pub mod inputs;

pub mod decisions;

pub mod lifecycle;

pub mod resize;

pub mod explain;

pub mod cycle;

pub use topsched_admission;
pub use topsched_index;
pub use topsched_model;
pub use topsched_perfmodel;
pub use topsched_placement;
pub use topsched_topology;

pub use crate::clock::{Clock, FixedClock, ManualClock};
pub use crate::cycle::Scheduler;
pub use crate::decisions::{CommitUnit, CycleMetrics, CycleOutput, DecisionKind, Notice, QueueOp};
pub use crate::explain::{DecisionRecord, ExplainIndex};
pub use crate::inputs::{CarryState, CycleInputs, InFlightPreemption, Signal};
pub use crate::policy::{PolicyConfig, PolicyRegistry, PolicySet};
pub use crate::resize::ResizeScratch;
pub use crate::rng::{DetRng, SplitMix64};

/// The inputs of a cycle, or of one of its parts, are invalid.
///
/// See the [crate documentation](crate#errors).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CycleError {
    /// Parts of the inputs contradict each other, or an operation does
    /// not fit the state it is applied to; says what and why.
    #[error("inconsistent inputs: {0}")]
    InconsistentInputs(String),

    /// A policy was named that is not registered. Holds the policy
    /// written as `name@version`.
    #[error("unknown policy {0}")]
    UnknownPolicy(String),

    /// The cluster refused a change.
    #[error(transparent)]
    Delta(#[from] DeltaError),

    /// A model value was invalid.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// An intermediate value did not fit its integer type.
    #[error("arithmetic overflow while computing {0}")]
    Overflow(&'static str),
}

impl From<AdmissionError> for CycleError {
    /// Model errors and overflows keep their kind; everything else is
    /// an inconsistency, described by the error's own text.
    fn from(error: AdmissionError) -> Self {
        match error {
            AdmissionError::Model(model) => Self::Model(model),
            AdmissionError::Overflow(what) => Self::Overflow(what),
            other => Self::InconsistentInputs(other.to_string()),
        }
    }
}

impl From<PlacementError> for CycleError {
    fn from(error: PlacementError) -> Self {
        match error {
            PlacementError::Model(model) => Self::Model(model),
            PlacementError::Overflow(what) => Self::Overflow(what),
            other => Self::InconsistentInputs(other.to_string()),
        }
    }
}

impl From<IndexError> for CycleError {
    fn from(error: IndexError) -> Self {
        match error {
            IndexError::Model(model) => Self::Model(model),
            other => Self::Delta(other.into()),
        }
    }
}

/// The 64-bit FNV-1a hash, fed field by field.
///
/// Used wherever the crate needs a number that is the same on every run
/// and every platform. Integers are written fixed-width little-endian
/// and strings with their length first, so that a sequence of fields has
/// one encoding only.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fnv1a(u64);

impl Fnv1a {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub(crate) const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    pub(crate) fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    pub(crate) fn u8(&mut self, value: u8) {
        self.bytes(&[value]);
    }

    pub(crate) fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    /// A count of elements; `usize` is at most 64 bits on every
    /// supported target.
    pub(crate) fn len(&mut self, len: usize) {
        self.u64(len as u64);
    }

    pub(crate) fn str(&mut self, value: &str) {
        self.len(value.len());
        self.bytes(value.as_bytes());
    }

    pub(crate) const fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash(bytes: &[u8]) -> u64 {
        let mut hasher = Fnv1a::new();
        hasher.bytes(bytes);
        hasher.finish()
    }

    #[test]
    fn fnv1a_matches_the_published_test_vectors() {
        // From the FNV reference test suite.
        assert_eq!(hash(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(hash(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(hash(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn fields_are_written_fixed_width_and_length_prefixed() {
        let mut fields = Fnv1a::new();
        fields.u8(7);
        fields.bool(true);
        fields.u32(0x0403_0201);
        fields.u64(0x0807_0605_0403_0201);
        fields.str("ab");
        let mut flat = vec![7, 1, 1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8];
        flat.extend_from_slice(&2u64.to_le_bytes());
        flat.extend_from_slice(b"ab");
        assert_eq!(fields.finish(), hash(&flat));
        // The length keeps neighbouring strings apart.
        let pair = |a: &str, b: &str| {
            let mut hasher = Fnv1a::new();
            hasher.str(a);
            hasher.str(b);
            hasher.finish()
        };
        assert_ne!(pair("ab", "c"), pair("a", "bc"));
        assert_ne!(pair("", "abc"), pair("abc", ""));
    }

    #[test]
    fn errors_name_the_problem() {
        assert_eq!(
            CycleError::InconsistentInputs("w1 has no spec".into()).to_string(),
            "inconsistent inputs: w1 has no spec"
        );
        assert_eq!(
            CycleError::UnknownPolicy("default@7".into()).to_string(),
            "unknown policy default@7"
        );
        assert_eq!(
            CycleError::Overflow("revision").to_string(),
            "arithmetic overflow while computing revision"
        );
        let model = ModelError::Inconsistent { reason: "x".into() };
        assert_eq!(
            CycleError::from(model.clone()).to_string(),
            model.to_string()
        );
    }

    #[test]
    fn errors_of_the_layers_below_keep_their_kind() {
        let model = ModelError::Inconsistent { reason: "x".into() };
        assert_eq!(
            CycleError::from(AdmissionError::Model(model.clone())),
            CycleError::Model(model.clone())
        );
        assert_eq!(
            CycleError::from(AdmissionError::Overflow("quota in use")),
            CycleError::Overflow("quota in use")
        );
        let unknown = AdmissionError::UnknownWorkload("w".parse().unwrap());
        assert_eq!(
            CycleError::from(unknown),
            CycleError::InconsistentInputs("unknown workload w".into())
        );
        assert_eq!(
            CycleError::from(PlacementError::Model(model.clone())),
            CycleError::Model(model.clone())
        );
        assert_eq!(
            CycleError::from(PlacementError::UnknownRole("ps".into())),
            CycleError::InconsistentInputs(r#"unknown role "ps""#.into())
        );
        assert_eq!(
            CycleError::from(IndexError::Model(model.clone())),
            CycleError::Model(model)
        );
        let unknown = IndexError::UnknownComponent("gpu/7".into());
        assert_eq!(
            CycleError::from(unknown.clone()),
            CycleError::Delta(DeltaError::Index(unknown))
        );
    }
}
