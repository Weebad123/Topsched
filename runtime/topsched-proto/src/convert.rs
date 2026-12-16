//! Conversions between the messages of `topsched.v1` and the core types.
//!
//! * Core to message never fails: `From<&Core> for Message`, and
//!   `From<CoreEnum> for MessageEnum`.
//! * Message to core checks everything the schema promises and the core
//!   relies on, and says which field broke it: `TryFrom<Message> for Core`,
//!   or a `…_from_proto` function for an enum, which travels as an `i32`.
//!   The paths of the errors are relative to the message converted.
//!
//! A message turned into a core value and back is the message it was, and
//! a core value turned into a message and back is the value it was: the
//! conversions lose nothing.
//!
//! # Maps
//!
//! The schema has no `map<>` fields: a map is a `repeated` field of
//! entries, sorted by key, each key once. [`ensure_sorted_unique`] is the
//! check, [`labels_from_proto`] and [`labels_to_proto`] the conversions of
//! the string maps the core uses.

use std::collections::BTreeMap;
use std::fmt;

use topsched_model::ids::DomainId;
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::topology::TopologyLevel;

use crate::error::{ConvertError, ConvertResult, ConvertResultExt};
use crate::v1;

/// The most items a page may hold.
pub const MAX_PAGE_SIZE: u32 = 1_000;

/// An enum field's value as a known, specified value of `E`.
fn known<E>(value: i32, unspecified: E) -> ConvertResult<E>
where
    E: TryFrom<i32> + PartialEq,
{
    let Ok(known) = E::try_from(value) else {
        return Err(ConvertError::UnknownEnum {
            path: String::new(),
            value,
        });
    };
    if known == unspecified {
        return Err(ConvertError::Unspecified {
            path: String::new(),
        });
    }
    Ok(known)
}

// ---------------------------------------------------------------------
// Reason codes and topology levels
// ---------------------------------------------------------------------

impl From<ReasonCode> for v1::ReasonCode {
    fn from(code: ReasonCode) -> Self {
        match code {
            ReasonCode::QuotaExceeded => Self::QuotaExceeded,
            ReasonCode::InsufficientCapacity => Self::InsufficientCapacity,
            ReasonCode::NoNvlinkDomainFits => Self::NoNvlinkDomainFits,
            ReasonCode::RailAlignmentImpossible => Self::RailAlignmentImpossible,
            ReasonCode::OversubscriptionLimit => Self::OversubscriptionLimit,
            ReasonCode::BandwidthExceeded => Self::BandwidthExceeded,
            ReasonCode::HealthExcluded => Self::HealthExcluded,
            ReasonCode::PlaneUnavailable => Self::PlaneUnavailable,
            ReasonCode::ConstraintUnsatisfiable => Self::ConstraintUnsatisfiable,
            ReasonCode::IsolationUnavailable => Self::IsolationUnavailable,
            ReasonCode::ReservationHeld => Self::ReservationHeld,
            ReasonCode::PreemptionPending => Self::PreemptionPending,
            ReasonCode::AwaitingCheckpoint => Self::AwaitingCheckpoint,
            ReasonCode::AdmissionCheckPending => Self::AdmissionCheckPending,
            ReasonCode::TimeBudgetExceeded => Self::TimeBudgetExceeded,
            // The core's enum is non-exhaustive. A code added to it is
            // added here in the same change: `tests/common_types.rs`
            // fails until it is, so no code ever travels as this.
            _ => Self::Unspecified,
        }
    }
}

/// The core's code for the value of a `ReasonCode` field.
///
/// # Errors
///
/// [`ConvertError::UnknownEnum`] for a number the schema does not define,
/// [`ConvertError::Unspecified`] for `REASON_CODE_UNSPECIFIED`. The path
/// is empty: the caller names the field.
pub fn reason_code_from_proto(value: i32) -> ConvertResult<ReasonCode> {
    Ok(match known(value, v1::ReasonCode::Unspecified)? {
        v1::ReasonCode::Unspecified => unreachable!("refused by `known`"),
        v1::ReasonCode::QuotaExceeded => ReasonCode::QuotaExceeded,
        v1::ReasonCode::InsufficientCapacity => ReasonCode::InsufficientCapacity,
        v1::ReasonCode::NoNvlinkDomainFits => ReasonCode::NoNvlinkDomainFits,
        v1::ReasonCode::RailAlignmentImpossible => ReasonCode::RailAlignmentImpossible,
        v1::ReasonCode::OversubscriptionLimit => ReasonCode::OversubscriptionLimit,
        v1::ReasonCode::BandwidthExceeded => ReasonCode::BandwidthExceeded,
        v1::ReasonCode::HealthExcluded => ReasonCode::HealthExcluded,
        v1::ReasonCode::PlaneUnavailable => ReasonCode::PlaneUnavailable,
        v1::ReasonCode::ConstraintUnsatisfiable => ReasonCode::ConstraintUnsatisfiable,
        v1::ReasonCode::IsolationUnavailable => ReasonCode::IsolationUnavailable,
        v1::ReasonCode::ReservationHeld => ReasonCode::ReservationHeld,
        v1::ReasonCode::PreemptionPending => ReasonCode::PreemptionPending,
        v1::ReasonCode::AwaitingCheckpoint => ReasonCode::AwaitingCheckpoint,
        v1::ReasonCode::AdmissionCheckPending => ReasonCode::AdmissionCheckPending,
        v1::ReasonCode::TimeBudgetExceeded => ReasonCode::TimeBudgetExceeded,
    })
}

impl From<TopologyLevel> for v1::TopologyLevel {
    fn from(level: TopologyLevel) -> Self {
        match level {
            TopologyLevel::Site => Self::Site,
            TopologyLevel::Plane => Self::Plane,
            TopologyLevel::SpineGroup => Self::SpineGroup,
            TopologyLevel::Leaf => Self::Leaf,
            TopologyLevel::NvlinkDomain => Self::NvlinkDomain,
            TopologyLevel::Node => Self::Node,
            TopologyLevel::PcieSwitch => Self::PcieSwitch,
            TopologyLevel::Gpu => Self::Gpu,
        }
    }
}

/// The core's level for the value of a `TopologyLevel` field.
///
/// # Errors
///
/// As [`reason_code_from_proto`].
pub fn topology_level_from_proto(value: i32) -> ConvertResult<TopologyLevel> {
    Ok(match known(value, v1::TopologyLevel::Unspecified)? {
        v1::TopologyLevel::Unspecified => unreachable!("refused by `known`"),
        v1::TopologyLevel::Site => TopologyLevel::Site,
        v1::TopologyLevel::Plane => TopologyLevel::Plane,
        v1::TopologyLevel::SpineGroup => TopologyLevel::SpineGroup,
        v1::TopologyLevel::Leaf => TopologyLevel::Leaf,
        v1::TopologyLevel::NvlinkDomain => TopologyLevel::NvlinkDomain,
        v1::TopologyLevel::Node => TopologyLevel::Node,
        v1::TopologyLevel::PcieSwitch => TopologyLevel::PcieSwitch,
        v1::TopologyLevel::Gpu => TopologyLevel::Gpu,
    })
}

// ---------------------------------------------------------------------
// Reasons
// ---------------------------------------------------------------------

impl From<&Reason> for v1::Reason {
    fn from(reason: &Reason) -> Self {
        Self {
            code: v1::ReasonCode::from(reason.code).into(),
            level: reason
                .level
                .map(|level| v1::TopologyLevel::from(level).into()),
            domain_id: reason.domain.map(DomainId::get),
            detail: reason.detail.clone(),
            count: reason.count,
        }
    }
}

impl TryFrom<v1::Reason> for Reason {
    type Error = ConvertError;

    /// # Errors
    ///
    /// For a code that is unknown or unspecified, or a level that is
    /// unknown or present and unspecified.
    fn try_from(reason: v1::Reason) -> ConvertResult<Self> {
        Ok(Self {
            code: reason_code_from_proto(reason.code).at("code")?,
            level: reason
                .level
                .map(topology_level_from_proto)
                .transpose()
                .at("level")?,
            domain: reason.domain_id.map(DomainId::new),
            detail: reason.detail,
            count: reason.count,
        })
    }
}

/// What makes two reasons the same entry of a trail, as text for an
/// error: the code, and the level and domain if there are any.
fn reason_key(reason: &Reason) -> String {
    let mut key = reason.code.as_str().to_owned();
    if let Some(level) = reason.level {
        key.push_str(&format!(" at {level:?}"));
    }
    if let Some(domain) = reason.domain {
        key.push_str(&format!(" in domain {domain}"));
    }
    key
}

impl From<&ReasonTrail> for v1::ReasonTrail {
    fn from(trail: &ReasonTrail) -> Self {
        Self {
            reasons: trail.reasons().iter().map(v1::Reason::from).collect(),
        }
    }
}

impl TryFrom<v1::ReasonTrail> for ReasonTrail {
    type Error = ConvertError;

    /// The order of the entries is kept: it is the order the obstacles
    /// were first met.
    ///
    /// # Errors
    ///
    /// For an entry that does not convert, at `reasons[i]`, and
    /// [`ConvertError::Duplicate`] for a second entry with the code, level
    /// and domain of an earlier one: a trail holds each once, and merging
    /// them here would change the counts the sender sent.
    fn try_from(trail: v1::ReasonTrail) -> ConvertResult<Self> {
        let mut reasons: Vec<Reason> = Vec::with_capacity(trail.reasons.len());
        for (index, reason) in trail.reasons.into_iter().enumerate() {
            let reason = Reason::try_from(reason).at_index("reasons", index)?;
            if reasons.iter().any(|earlier| earlier.same_key(&reason)) {
                return Err(ConvertError::Duplicate {
                    path: format!("reasons[{index}]"),
                    key: reason_key(&reason),
                });
            }
            reasons.push(reason);
        }
        // No two share a key, so pushing them merges nothing.
        Ok(Self::from(reasons))
    }
}

// ---------------------------------------------------------------------
// Maps as sorted entries
// ---------------------------------------------------------------------

/// Checks that `keys`, the keys of a repeated field's entries in the order
/// they came, are sorted and each appears once. Paths are `[i]`, the
/// offending entry: the caller names the field.
///
/// # Errors
///
/// [`ConvertError::Duplicate`] for a key equal to the one before it,
/// [`ConvertError::Unsorted`] for one that sorts before it.
pub fn ensure_sorted_unique<K>(keys: impl IntoIterator<Item = K>) -> ConvertResult<()>
where
    K: Ord + fmt::Display,
{
    let mut previous: Option<K> = None;
    for (index, key) in keys.into_iter().enumerate() {
        if let Some(previous) = &previous {
            match previous.cmp(&key) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => {
                    return Err(ConvertError::Duplicate {
                        path: format!("[{index}]"),
                        key: key.to_string(),
                    })
                }
                std::cmp::Ordering::Greater => {
                    return Err(ConvertError::Unsorted {
                        path: format!("[{index}]"),
                    })
                }
            }
        }
        previous = Some(key);
    }
    Ok(())
}

/// The labels of a core string map, sorted by key.
#[must_use]
pub fn labels_to_proto(labels: &BTreeMap<String, String>) -> Vec<v1::Label> {
    labels
        .iter()
        .map(|(key, value)| v1::Label {
            key: key.clone(),
            value: value.clone(),
        })
        .collect()
}

/// The core string map of `labels`.
///
/// # Errors
///
/// As [`ensure_sorted_unique`]: the labels must be sorted by key, each
/// key once. Paths are `[i]`.
pub fn labels_from_proto(labels: Vec<v1::Label>) -> ConvertResult<BTreeMap<String, String>> {
    ensure_sorted_unique(labels.iter().map(|label| label.key.as_str()))?;
    Ok(labels
        .into_iter()
        .map(|label| (label.key, label.value))
        .collect())
}

// ---------------------------------------------------------------------
// Paging and errors
// ---------------------------------------------------------------------

/// How many items the page `request` asks for: its size, or `default` for
/// a size of zero. `default` is brought within 1 to [`MAX_PAGE_SIZE`].
///
/// # Errors
///
/// [`ConvertError::OutOfRange`] at `page_size` for a size above
/// [`MAX_PAGE_SIZE`].
pub fn page_size(request: &v1::PageRequest, default: u32) -> ConvertResult<u32> {
    match request.page_size {
        0 => Ok(default.clamp(1, MAX_PAGE_SIZE)),
        size if size <= MAX_PAGE_SIZE => Ok(size),
        size => Err(ConvertError::OutOfRange {
            path: "page_size".to_owned(),
            value: u64::from(size),
            max: u64::from(MAX_PAGE_SIZE),
        }),
    }
}

/// The gRPC status code an error of `code` travels with.
///
/// A server that does not lead answers `UNAVAILABLE`, which clients retry;
/// a concurrent change answers `ABORTED`, as gRPC asks for conflicts that
/// a retry at a higher level resolves.
#[must_use]
pub fn grpc_code(code: v1::ErrorCode) -> tonic::Code {
    match code {
        v1::ErrorCode::Unspecified => tonic::Code::Unknown,
        v1::ErrorCode::InvalidArgument => tonic::Code::InvalidArgument,
        v1::ErrorCode::NotFound => tonic::Code::NotFound,
        v1::ErrorCode::AlreadyExists => tonic::Code::AlreadyExists,
        v1::ErrorCode::FailedPrecondition => tonic::Code::FailedPrecondition,
        v1::ErrorCode::NotLeader => tonic::Code::Unavailable,
        v1::ErrorCode::Conflict => tonic::Code::Aborted,
        v1::ErrorCode::ResourceExhausted => tonic::Code::ResourceExhausted,
        v1::ErrorCode::Internal => tonic::Code::Internal,
    }
}

impl From<&ConvertError> for v1::ErrorDetail {
    /// An invalid argument, at the error's path, with its message.
    fn from(error: &ConvertError) -> Self {
        Self {
            code: v1::ErrorCode::InvalidArgument.into(),
            field_path: error.path().to_owned(),
            message: error.to_string(),
            reasons: Vec::new(),
        }
    }
}
