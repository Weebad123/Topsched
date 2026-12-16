//! What can be wrong with a message on its way to the core types.
//!
//! Every [`ConvertError`] carries the dotted path of the field at fault,
//! such as `workload.role_sets[2].shape.tp`, so that a client is told
//! exactly what to fix. A conversion reports paths relative to the
//! message it converts; whoever calls it puts the field's own name in
//! front with [`ConvertError::at`], and so the full path is built as the
//! error travels up:
//!
//! ```
//! use topsched_proto::{ConvertError, ConvertResultExt};
//!
//! fn shape() -> Result<(), ConvertError> {
//!     Err(ConvertError::missing("tp"))
//! }
//! fn role_set() -> Result<(), ConvertError> {
//!     shape().at("shape")
//! }
//! fn workload() -> Result<(), ConvertError> {
//!     role_set().at_index("role_sets", 2)
//! }
//!
//! let error = workload().at("workload").unwrap_err();
//! assert_eq!(error.path(), "workload.role_sets[2].shape.tp");
//! assert_eq!(error.to_string(), "workload.role_sets[2].shape.tp: missing");
//! ```

use thiserror::Error;
use topsched_model::error::ModelError;

/// Why a message could not be converted to a core type. Every variant
/// carries `path`, the dotted path of the field at fault; empty means the
/// message as a whole.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ConvertError {
    /// A field that must be set is not.
    #[error("{}: missing", shown(path))]
    Missing {
        /// The field.
        path: String,
    },

    /// An enum field holds a number the schema does not define: the
    /// sender knows a newer schema, or sent garbage.
    #[error("{}: unknown enum value {value}", shown(path))]
    UnknownEnum {
        /// The field.
        path: String,
        /// The number it holds.
        value: i32,
    },

    /// An enum field is left at its `_UNSPECIFIED` value.
    #[error("{}: left unspecified", shown(path))]
    Unspecified {
        /// The field.
        path: String,
    },

    /// A field holds a value the core does not accept; says why.
    #[error("{}: {reason}", shown(path))]
    Invalid {
        /// The field.
        path: String,
        /// Why the value is refused.
        reason: String,
    },

    /// The entries of a repeated field are not in the order the schema
    /// asks for: a map's entries sorted by key.
    #[error("{}: not sorted by key", shown(path))]
    Unsorted {
        /// The entry that comes before the one ahead of it.
        path: String,
    },

    /// A key appears twice where keys are unique.
    #[error("{}: duplicate key {key:?}", shown(path))]
    Duplicate {
        /// The second entry with the key.
        path: String,
        /// The key.
        key: String,
    },

    /// A number is larger than the core accepts.
    #[error("{}: {value} is out of range; the most is {max}", shown(path))]
    OutOfRange {
        /// The field.
        path: String,
        /// The number given.
        value: u64,
        /// The largest number accepted.
        max: u64,
    },

    /// The core refused the value.
    #[error("{}: {source}", shown(path))]
    Model {
        /// The field.
        path: String,
        /// What the core said.
        #[source]
        source: ModelError,
    },
}

/// The path as an error message shows it: the message as a whole is
/// `<message>`.
fn shown(path: &str) -> &str {
    if path.is_empty() {
        "<message>"
    } else {
        path
    }
}

/// `prefix` and `path` joined: `prefix.path`, `prefix[3]` for a path that
/// starts with an index, `prefix` alone for an empty path.
fn joined(prefix: &str, path: &str) -> String {
    if prefix.is_empty() {
        path.to_owned()
    } else if path.is_empty() {
        prefix.to_owned()
    } else if path.starts_with('[') {
        format!("{prefix}{path}")
    } else {
        format!("{prefix}.{path}")
    }
}

impl ConvertError {
    /// A field that must be set is not.
    #[must_use]
    pub fn missing(path: impl Into<String>) -> Self {
        Self::Missing { path: path.into() }
    }

    /// A field holds a value the core does not accept.
    #[must_use]
    pub fn invalid(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::Invalid {
            path: path.into(),
            reason: reason.into(),
        }
    }

    /// The core refused the value of a field.
    #[must_use]
    pub fn model(path: impl Into<String>, source: ModelError) -> Self {
        Self::Model {
            path: path.into(),
            source,
        }
    }

    /// The dotted path of the field at fault; empty for the message as a
    /// whole.
    #[must_use]
    pub fn path(&self) -> &str {
        match self {
            Self::Missing { path }
            | Self::UnknownEnum { path, .. }
            | Self::Unspecified { path }
            | Self::Invalid { path, .. }
            | Self::Unsorted { path }
            | Self::Duplicate { path, .. }
            | Self::OutOfRange { path, .. }
            | Self::Model { path, .. } => path,
        }
    }

    fn path_mut(&mut self) -> &mut String {
        match self {
            Self::Missing { path }
            | Self::UnknownEnum { path, .. }
            | Self::Unspecified { path }
            | Self::Invalid { path, .. }
            | Self::Unsorted { path }
            | Self::Duplicate { path, .. }
            | Self::OutOfRange { path, .. }
            | Self::Model { path, .. } => path,
        }
    }

    /// The same error, one level up: `prefix` is put in front of the path.
    /// A path that starts with an index, `[2].tp`, is joined without a
    /// dot: `role_sets[2].tp`.
    #[must_use]
    pub fn at(mut self, prefix: &str) -> Self {
        let path = self.path_mut();
        *path = joined(prefix, path);
        self
    }

    /// The same error, one level up, in entry `index` of the repeated
    /// field `field`: `at_index("role_sets", 2)` makes `tp` into
    /// `role_sets[2].tp`.
    #[must_use]
    pub fn at_index(self, field: &str, index: usize) -> Self {
        self.at(&format!("{field}[{index}]"))
    }
}

/// [`ConvertError::at`] and [`ConvertError::at_index`] for a whole result,
/// so that `?` can follow.
pub trait ConvertResultExt<T> {
    /// The error, if there is one, one level up, under `prefix`.
    ///
    /// # Errors
    ///
    /// The error of `self`, with `prefix` put in front of its path.
    fn at(self, prefix: &str) -> ConvertResult<T>;

    /// The error, if there is one, one level up, in entry `index` of the
    /// repeated field `field`.
    ///
    /// # Errors
    ///
    /// The error of `self`, with `field[index]` put in front of its path.
    fn at_index(self, field: &str, index: usize) -> ConvertResult<T>;
}

impl<T> ConvertResultExt<T> for ConvertResult<T> {
    fn at(self, prefix: &str) -> ConvertResult<T> {
        self.map_err(|error| error.at(prefix))
    }

    fn at_index(self, field: &str, index: usize) -> ConvertResult<T> {
        self.map_err(|error| error.at_index(field, index))
    }
}

/// The result of a conversion.
pub type ConvertResult<T> = Result<T, ConvertError>;

#[cfg(test)]
mod tests {
    use super::*;

    fn every_variant(path: &str) -> Vec<ConvertError> {
        let path = path.to_owned();
        vec![
            ConvertError::Missing { path: path.clone() },
            ConvertError::UnknownEnum {
                path: path.clone(),
                value: 99,
            },
            ConvertError::Unspecified { path: path.clone() },
            ConvertError::Invalid {
                path: path.clone(),
                reason: "must be above zero".into(),
            },
            ConvertError::Unsorted { path: path.clone() },
            ConvertError::Duplicate {
                path: path.clone(),
                key: "team".into(),
            },
            ConvertError::OutOfRange {
                path: path.clone(),
                value: 5_000,
                max: 1_000,
            },
            ConvertError::Model {
                path,
                source: ModelError::InvalidQuantity {
                    field: "tp",
                    value: 0,
                    reason: "must be at least 1",
                },
            },
        ]
    }

    #[test]
    fn paths_are_joined_with_dots_and_indexes_without() {
        let cases = [
            ("workload", "", "workload"),
            ("workload", "name", "workload.name"),
            ("role_sets", "[2].shape.tp", "role_sets[2].shape.tp"),
            ("role_sets[2]", "shape.tp", "role_sets[2].shape.tp"),
            ("", "name", "name"),
            ("", "", ""),
        ];
        for (prefix, path, expected) in cases {
            for error in every_variant(path) {
                let moved = error.clone().at(prefix);
                assert_eq!(moved.path(), expected, "{error:?} at {prefix:?}");
                // Nothing but the path changes.
                let mut back = moved.clone();
                *back.path_mut() = path.to_owned();
                assert_eq!(back, error);
            }
        }
    }

    #[test]
    fn nested_conversions_build_the_full_path() {
        for error in every_variant("tp") {
            let full = error
                .at("shape")
                .at_index("role_sets", 2)
                .at("workload")
                .at("request");
            assert_eq!(full.path(), "request.workload.role_sets[2].shape.tp");
        }
        let missing: ConvertResult<()> = Err(ConvertError::missing(""));
        let error = missing.at_index("labels", 0).at("spec").unwrap_err();
        assert_eq!(error.path(), "spec.labels[0]");
        let fine: ConvertResult<u8> = Ok(7);
        assert_eq!(fine.at("anything"), Ok(7));
    }

    #[test]
    fn messages_name_the_field_and_say_what_is_wrong() {
        let texts: Vec<String> = every_variant("spec.tp")
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            texts,
            [
                "spec.tp: missing",
                "spec.tp: unknown enum value 99",
                "spec.tp: left unspecified",
                "spec.tp: must be above zero",
                "spec.tp: not sorted by key",
                "spec.tp: duplicate key \"team\"",
                "spec.tp: 5000 is out of range; the most is 1000",
                "spec.tp: invalid quantity for tp: 0 (must be at least 1)",
            ]
        );
        assert_eq!(ConvertError::missing("").to_string(), "<message>: missing");
    }

    #[test]
    fn the_core_error_is_the_source() {
        use std::error::Error as _;
        let error = every_variant("tp").pop().unwrap();
        let source = error.source().expect("a source");
        assert!(source.to_string().contains("must be at least 1"));
        assert!(ConvertError::missing("tp").source().is_none());
    }

    #[test]
    fn errors_are_send_sync_and_std_errors() {
        fn check<E: std::error::Error + Send + Sync + 'static>() {}
        check::<ConvertError>();
    }
}
