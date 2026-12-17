//! `common.proto`: reasons and their trails, topology levels, labels,
//! paging and the detail of an error.
//!
//! # Maps
//!
//! The schema has no `map<>` fields: a map is a `repeated` field of
//! entries, sorted by key, each key once. [`labels_from_proto`] and
//! [`labels_to_proto`] are the conversions of the string maps the core
//! uses; `Vec` and `BTreeMap` are both the standard library's, so they
//! are functions and not `From` and `TryFrom`.

use std::collections::BTreeMap;

use prost::Message;
use topsched_model::ids::DomainId;
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::topology::TopologyLevel;

use super::{core_enum, list, opt_core_enum, sorted_unique, unit_enum};
use crate::error::{ConvertError, ConvertResult};
use crate::v1;

/// The most items a page may hold.
pub const MAX_PAGE_SIZE: u32 = 1_000;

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

impl From<&ReasonCode> for v1::ReasonCode {
    fn from(code: &ReasonCode) -> Self {
        Self::from(*code)
    }
}

impl TryFrom<v1::ReasonCode> for ReasonCode {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Unspecified`], with an empty path, for
    /// `REASON_CODE_UNSPECIFIED`.
    fn try_from(code: v1::ReasonCode) -> ConvertResult<Self> {
        Ok(match code {
            v1::ReasonCode::Unspecified => {
                return Err(ConvertError::Unspecified {
                    path: String::new(),
                })
            }
            v1::ReasonCode::QuotaExceeded => Self::QuotaExceeded,
            v1::ReasonCode::InsufficientCapacity => Self::InsufficientCapacity,
            v1::ReasonCode::NoNvlinkDomainFits => Self::NoNvlinkDomainFits,
            v1::ReasonCode::RailAlignmentImpossible => Self::RailAlignmentImpossible,
            v1::ReasonCode::OversubscriptionLimit => Self::OversubscriptionLimit,
            v1::ReasonCode::BandwidthExceeded => Self::BandwidthExceeded,
            v1::ReasonCode::HealthExcluded => Self::HealthExcluded,
            v1::ReasonCode::PlaneUnavailable => Self::PlaneUnavailable,
            v1::ReasonCode::ConstraintUnsatisfiable => Self::ConstraintUnsatisfiable,
            v1::ReasonCode::IsolationUnavailable => Self::IsolationUnavailable,
            v1::ReasonCode::ReservationHeld => Self::ReservationHeld,
            v1::ReasonCode::PreemptionPending => Self::PreemptionPending,
            v1::ReasonCode::AwaitingCheckpoint => Self::AwaitingCheckpoint,
            v1::ReasonCode::AdmissionCheckPending => Self::AdmissionCheckPending,
            v1::ReasonCode::TimeBudgetExceeded => Self::TimeBudgetExceeded,
        })
    }
}

unit_enum!(TopologyLevel {
    Site => Site,
    Plane => Plane,
    SpineGroup => SpineGroup,
    Leaf => Leaf,
    NvlinkDomain => NvlinkDomain,
    Node => Node,
    PcieSwitch => PcieSwitch,
    Gpu => Gpu,
});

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
    /// For a code that is unknown or unspecified, at `code`, or a level
    /// that is unknown or present and unspecified, at `level`.
    fn try_from(reason: v1::Reason) -> ConvertResult<Self> {
        Ok(Self {
            code: core_enum::<v1::ReasonCode, _>(reason.code, "code")?,
            level: opt_core_enum::<v1::TopologyLevel, _>(reason.level, "level")?,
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
        let reasons = list(trail.reasons, "reasons", Reason::try_from)?;
        for (index, reason) in reasons.iter().enumerate() {
            if reasons[..index]
                .iter()
                .any(|earlier| earlier.same_key(reason))
            {
                return Err(ConvertError::Duplicate {
                    path: format!("reasons[{index}]"),
                    key: reason_key(reason),
                });
            }
        }
        // No two share a key, so pushing them merges nothing.
        Ok(Self::from(reasons))
    }
}

// ---------------------------------------------------------------------
// Maps as sorted entries
// ---------------------------------------------------------------------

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

/// The core string map of `labels`, the entries of the field `path`.
///
/// # Errors
///
/// As [`sorted_unique`]: the labels must be sorted by key, each key once.
/// The offending entry is `path[i]`.
pub fn labels_from_proto(
    labels: Vec<v1::Label>,
    path: &str,
) -> ConvertResult<BTreeMap<String, String>> {
    sorted_unique(&labels, |label| label.key.as_str(), path)?;
    Ok(labels
        .into_iter()
        .map(|label| (label.key, label.value))
        .collect())
}

// ---------------------------------------------------------------------
// Paging
// ---------------------------------------------------------------------

/// How many items the page `request` asks for: its size, or `default` for
/// a size of zero. `default` is brought within 1 to [`MAX_PAGE_SIZE`].
///
/// The token is the server's own to check: only the server that made it
/// knows what it holds.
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

// ---------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------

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

/// The detail of an error of `code` about the field `field_path` of the
/// request, or about the request as a whole for an empty path, with no
/// reasons.
#[must_use]
pub fn error_detail(
    code: v1::ErrorCode,
    field_path: impl Into<String>,
    message: impl Into<String>,
) -> v1::ErrorDetail {
    v1::ErrorDetail {
        code: code.into(),
        field_path: field_path.into(),
        message: message.into(),
        reasons: Vec::new(),
    }
}

impl From<&ConvertError> for v1::ErrorDetail {
    /// An invalid argument, at the error's path, with its message.
    fn from(error: &ConvertError) -> Self {
        error_detail(
            v1::ErrorCode::InvalidArgument,
            error.path(),
            error.to_string(),
        )
    }
}

/// The status a failed call answers with: the gRPC code of the detail's
/// own code, its message, and the detail itself, encoded, in the
/// status's details. A code the schema does not define travels as
/// `UNKNOWN`.
#[must_use]
pub fn status_from_detail(detail: &v1::ErrorDetail) -> tonic::Status {
    let code = v1::ErrorCode::try_from(detail.code).unwrap_or(v1::ErrorCode::Unspecified);
    tonic::Status::with_details(
        grpc_code(code),
        detail.message.clone(),
        detail.encode_to_vec().into(),
    )
}

/// The detail a failed call's status carries, if it carries one: `None`
/// for a status with no details, which is one that did not come from
/// this API's own code, or with details that are not an `ErrorDetail`.
#[must_use]
pub fn detail_from_status(status: &tonic::Status) -> Option<v1::ErrorDetail> {
    if status.details().is_empty() {
        return None;
    }
    v1::ErrorDetail::decode(status.details()).ok()
}

impl From<&ConvertError> for tonic::Status {
    /// `INVALID_ARGUMENT`, with the error's [`v1::ErrorDetail`].
    fn from(error: &ConvertError) -> Self {
        status_from_detail(&v1::ErrorDetail::from(error))
    }
}

impl From<ConvertError> for tonic::Status {
    /// As for `&ConvertError`: lets a handler end a conversion with `?`.
    fn from(error: ConvertError) -> Self {
        Self::from(&error)
    }
}
