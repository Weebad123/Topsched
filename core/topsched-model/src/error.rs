//! The error type shared by every model type.

use thiserror::Error;

/// Convenience alias for results whose error is a [`ModelError`].
pub type Result<T, E = ModelError> = core::result::Result<T, E>;

/// Everything that can be wrong with a model value or an operation on one.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ModelError {
    /// An identifier or name failed validation.
    #[error("invalid {kind} {value:?}: {reason}")]
    InvalidId {
        /// The type of identifier, for example `"WorkloadId"`.
        kind: &'static str,
        /// The rejected input, truncated if it was very long.
        value: String,
        /// Why the input was rejected.
        reason: &'static str,
    },

    /// A numeric field was outside its permitted range.
    #[error("invalid quantity for {field}: {value} ({reason})")]
    InvalidQuantity {
        /// The name of the offending field.
        field: &'static str,
        /// The rejected value.
        value: u64,
        /// Why the value was rejected.
        reason: &'static str,
    },

    /// A workload shape was malformed.
    #[error("invalid shape: {reason}")]
    InvalidShape {
        /// Why the shape was rejected.
        reason: String,
    },

    /// Two or more constraints cannot be satisfied together.
    #[error("conflicting constraints: {reason}")]
    ConstraintConflict {
        /// Which constraints conflict and how.
        reason: String,
    },

    /// A state machine was asked to make a move it does not allow.
    #[error("invalid transition from {from} to {to}")]
    InvalidTransition {
        /// The state the object was in.
        from: String,
        /// The state that was requested.
        to: String,
    },

    /// An entry that must be unique was supplied more than once.
    #[error("duplicate {kind}: {value}")]
    DuplicateEntry {
        /// The type of entry, for example `"GpuId"`.
        kind: &'static str,
        /// The value that appeared more than once.
        value: String,
    },

    /// Values that are individually valid contradict each other.
    #[error("inconsistent model: {reason}")]
    Inconsistent {
        /// What is inconsistent.
        reason: String,
    },
}

/// Longest rejected input, in characters, echoed back inside an error.
const MAX_ECHOED_CHARS: usize = 64;

impl ModelError {
    /// Builds an [`ModelError::InvalidId`], truncating `value` so that an
    /// oversized (possibly hostile) input is not copied into errors and logs.
    pub(crate) fn invalid_id(kind: &'static str, value: &str, reason: &'static str) -> Self {
        let value = match value.char_indices().nth(MAX_ECHOED_CHARS) {
            Some((end, _)) => format!("{}...", &value[..end]),
            None => value.to_owned(),
        };
        Self::InvalidId {
            kind,
            value,
            reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_name_the_problem() {
        let cases = [
            (
                ModelError::InvalidId {
                    kind: "WorkloadId",
                    value: "Bad".into(),
                    reason: "nope",
                },
                r#"invalid WorkloadId "Bad": nope"#,
            ),
            (
                ModelError::InvalidQuantity {
                    field: "memory_mib",
                    value: 0,
                    reason: "must be > 0",
                },
                "invalid quantity for memory_mib: 0 (must be > 0)",
            ),
            (
                ModelError::InvalidShape {
                    reason: "no ranks".into(),
                },
                "invalid shape: no ranks",
            ),
            (
                ModelError::ConstraintConflict {
                    reason: "a vs b".into(),
                },
                "conflicting constraints: a vs b",
            ),
            (
                ModelError::InvalidTransition {
                    from: "Pending".into(),
                    to: "Done".into(),
                },
                "invalid transition from Pending to Done",
            ),
            (
                ModelError::DuplicateEntry {
                    kind: "GpuId",
                    value: "7".into(),
                },
                "duplicate GpuId: 7",
            ),
            (
                ModelError::Inconsistent { reason: "x".into() },
                "inconsistent model: x",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
        }
    }

    #[test]
    fn is_a_std_error_and_thread_safe() {
        fn check<T: std::error::Error + Send + Sync + 'static>() {}
        check::<ModelError>();
    }

    #[test]
    fn echoed_value_is_truncated_at_the_limit() {
        let value_of = |input: &str| match ModelError::invalid_id("K", input, "r") {
            ModelError::InvalidId { value, .. } => value,
            other => panic!("unexpected {other:?}"),
        };
        let at_limit = "x".repeat(MAX_ECHOED_CHARS);
        assert_eq!(value_of(&at_limit), at_limit);
        assert_eq!(
            value_of(&"x".repeat(MAX_ECHOED_CHARS + 1)),
            format!("{at_limit}...")
        );
        // Truncation counts characters, so it never splits a multi-byte one.
        let wide = "é".repeat(MAX_ECHOED_CHARS + 5);
        assert_eq!(
            value_of(&wide),
            format!("{}...", "é".repeat(MAX_ECHOED_CHARS))
        );
    }
}
