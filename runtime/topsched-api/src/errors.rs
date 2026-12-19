//! The one error of the API, and its two faces.
//!
//! Every method of the service layer returns [`ApiError`]. The gRPC
//! transport turns it into a `tonic::Status` with
//! [`ApiError::to_status`]; the REST transport into an HTTP response,
//! by `IntoResponse` or [`ApiError::to_response`]:
//!
//! | Variant | gRPC code | `ErrorCode` | HTTP | JSON `code` |
//! | --- | --- | --- | --- | --- |
//! | `InvalidArgument` | `INVALID_ARGUMENT` | `INVALID_ARGUMENT` | 400 | `INVALID_ARGUMENT` |
//! | `NotFound` | `NOT_FOUND` | `NOT_FOUND` | 404 | `NOT_FOUND` |
//! | `AlreadyExists` | `ALREADY_EXISTS` | `ALREADY_EXISTS` | 409 | `ALREADY_EXISTS` |
//! | `FailedPrecondition` | `FAILED_PRECONDITION` | `FAILED_PRECONDITION` | 412 | `FAILED_PRECONDITION` |
//! | `NotLeader` | `UNAVAILABLE` | `NOT_LEADER` | 503 | `NOT_LEADER` |
//! | `Conflict` | `ABORTED` | `CONFLICT` | 409 | `CONFLICT` |
//! | `Unauthenticated` | `UNAUTHENTICATED` | unspecified | 401 | `UNAUTHENTICATED` |
//! | `PermissionDenied` | `PERMISSION_DENIED` | unspecified | 403 | `PERMISSION_DENIED` |
//! | `ResourceExhausted` | `RESOURCE_EXHAUSTED` | `RESOURCE_EXHAUSTED` | 429 | `RESOURCE_EXHAUSTED` |
//! | `Unavailable` | `UNAVAILABLE` | unspecified | 503 | `UNAVAILABLE` |
//! | `Internal` | `INTERNAL` | `INTERNAL` | 500 | `INTERNAL` |
//!
//! The schema's `ErrorCode` has no value for the three kinds the gRPC
//! code already says everything about; their detail leaves it
//! unspecified.
//!
//! # What a client is told
//!
//! What the client did wrong, in full: the field, the reason. What the
//! server did wrong, nothing: an [`ApiError::Internal`] is the fixed
//! text `internal error` and the ID of the request, and the error
//! behind it goes to the log under that ID.

use axum::response::{IntoResponse, Response};
use axum::Json;
use http::header::{HeaderValue, WWW_AUTHENTICATE};
use http::StatusCode;
use serde::Serialize;
use thiserror::Error;

use topsched_engine::topsched_store::StoreError;
use topsched_engine::EngineError;
use topsched_model::error::ModelError;
use topsched_model::reasons::Reason;
use topsched_proto::prost::Message as _;
use topsched_proto::tonic::{Code, Status};
use topsched_proto::{v1, ConvertError};

use crate::auth::Role;

/// The text of every internal error, before the request ID.
pub const INTERNAL_MESSAGE: &str = "internal error";

/// The response header that carries the ID of the request.
pub const REQUEST_ID_HEADER: &str = "x-request-id";

/// Why the API refused a request or could not answer it. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ApiError {
    /// A field of the request is invalid.
    #[error("{}", with_path(path, message))]
    InvalidArgument {
        /// The dotted path of the field; empty if no one field is at
        /// fault.
        path: String,
        /// What is wrong with it.
        message: String,
    },

    /// What the request names does not exist.
    #[error("{kind} {id} not found")]
    NotFound {
        /// The kind of thing, such as `workload`.
        kind: &'static str,
        /// Its ID.
        id: String,
    },

    /// What the request would create exists already.
    #[error("{kind} {id} already exists")]
    AlreadyExists {
        /// The kind of thing, such as `workload`.
        kind: &'static str,
        /// Its ID.
        id: String,
    },

    /// The request is valid, and the system is not in a state to carry
    /// it out.
    #[error("{message}")]
    FailedPrecondition {
        /// What stands in the way.
        message: String,
        /// The obstacles scheduling met, if it met any.
        reasons: Vec<Reason>,
    },

    /// This server does not lead; the request belongs to the leader.
    #[error("not the leader")]
    NotLeader,

    /// A concurrent change got there first; read again and retry.
    #[error("{message}")]
    Conflict {
        /// What changed.
        message: String,
    },

    /// The request carries no token, or one nobody knows.
    #[error("authentication required")]
    Unauthenticated,

    /// The caller is known and may not do this.
    #[error("permission denied: requires the {required} role and access to the tenant concerned")]
    PermissionDenied {
        /// The role the operation needs.
        required: Role,
    },

    /// A limit was reached: a quota, a rate or a size.
    #[error("{message}")]
    ResourceExhausted {
        /// Which limit.
        message: String,
    },

    /// The server cannot answer now; try again.
    #[error("{message}")]
    Unavailable {
        /// Why.
        message: String,
    },

    /// The server failed. The cause is in the log, under the request
    /// ID.
    #[error("{INTERNAL_MESSAGE} (request ID {request_id})")]
    Internal {
        /// The ID of the request that failed.
        request_id: String,
    },
}

fn with_path(path: &str, message: &str) -> String {
    if path.is_empty() {
        message.to_owned()
    } else {
        format!("{path}: {message}")
    }
}

/// The JSON body of an error response.
#[derive(Debug, Serialize)]
struct ErrorBody<'a> {
    code: &'static str,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    field_path: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasons: Option<&'a [Reason]>,
    request_id: &'a str,
}

impl ApiError {
    // -----------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------

    /// A field of the request is invalid.
    #[must_use]
    pub fn invalid_argument(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidArgument {
            path: path.into(),
            message: message.into(),
        }
    }

    /// There is no `kind` called `id`.
    #[must_use]
    pub fn not_found(kind: &'static str, id: impl ToString) -> Self {
        Self::NotFound {
            kind,
            id: id.to_string(),
        }
    }

    /// There is a `kind` called `id` already.
    #[must_use]
    pub fn already_exists(kind: &'static str, id: impl ToString) -> Self {
        Self::AlreadyExists {
            kind,
            id: id.to_string(),
        }
    }

    /// The system is not in a state to carry the request out.
    #[must_use]
    pub fn failed_precondition(message: impl Into<String>) -> Self {
        Self::FailedPrecondition {
            message: message.into(),
            reasons: Vec::new(),
        }
    }

    /// A concurrent change got there first.
    #[must_use]
    pub fn conflict(message: impl Into<String>) -> Self {
        Self::Conflict {
            message: message.into(),
        }
    }

    /// A limit was reached.
    #[must_use]
    pub fn resource_exhausted(message: impl Into<String>) -> Self {
        Self::ResourceExhausted {
            message: message.into(),
        }
    }

    /// The server cannot answer now.
    #[must_use]
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::Unavailable {
            message: message.into(),
        }
    }

    /// The server failed, for a reason the client is not told:
    /// `source` is logged with `request_id`, and the error carries the
    /// ID alone.
    #[must_use]
    pub fn internal(source: &dyn std::fmt::Display, request_id: &str) -> Self {
        tracing::error!(request_id, error = %source, "internal error");
        Self::Internal {
            request_id: request_id.to_owned(),
        }
    }

    /// A message that could not be converted to a core type: the field
    /// at fault and what is wrong with it.
    #[must_use]
    pub fn from_convert(error: ConvertError, request_id: &str) -> Self {
        let message = match &error {
            ConvertError::Missing { .. } => "missing".to_owned(),
            ConvertError::UnknownEnum { value, .. } => format!("unknown enum value {value}"),
            ConvertError::Unspecified { .. } => "left unspecified".to_owned(),
            ConvertError::Invalid { reason, .. } => reason.clone(),
            ConvertError::Unsorted { .. } => "not sorted by key".to_owned(),
            ConvertError::Duplicate { key, .. } => format!("duplicate key {key:?}"),
            ConvertError::OutOfRange { value, max, .. } => {
                format!("{value} is out of range; the most is {max}")
            }
            ConvertError::Model { source, .. } => source.to_string(),
            // A kind of conversion error this crate was not built to
            // know.
            _ => return Self::internal(&error, request_id),
        };
        Self::InvalidArgument {
            path: error.path().to_owned(),
            message,
        }
    }

    /// A value the core refused. A move a state machine does not allow
    /// is a failed precondition; everything else is an invalid
    /// argument, at the field the core names if it names one.
    #[must_use]
    pub fn from_model(error: ModelError, request_id: &str) -> Self {
        match &error {
            ModelError::InvalidQuantity { field, .. } => {
                Self::invalid_argument(*field, error.to_string())
            }
            ModelError::InvalidId { .. }
            | ModelError::InvalidShape { .. }
            | ModelError::ConstraintConflict { .. }
            | ModelError::DuplicateEntry { .. }
            | ModelError::Inconsistent { .. } => Self::invalid_argument("", error.to_string()),
            ModelError::InvalidTransition { .. } => Self::failed_precondition(error.to_string()),
            _ => Self::internal(&error, request_id),
        }
    }

    /// An error of the store.
    ///
    /// | `StoreError` | `ApiError` |
    /// | --- | --- |
    /// | `KeyInvalid`, `InvalidArgument` | `InvalidArgument` |
    /// | `ValueTooLarge`, `TxnTooLarge`, `RequestTooLarge` | `ResourceExhausted` |
    /// | `Compacted`, `FutureRevision` | `FailedPrecondition` |
    /// | `WatchClosed` | `Unavailable` |
    /// | anything else | `Internal` |
    #[must_use]
    pub fn from_store(error: StoreError, request_id: &str) -> Self {
        match &error {
            StoreError::KeyInvalid(_) | StoreError::InvalidArgument(_) => {
                Self::invalid_argument("", error.to_string())
            }
            StoreError::ValueTooLarge { .. }
            | StoreError::TxnTooLarge { .. }
            | StoreError::RequestTooLarge { .. } => Self::resource_exhausted(error.to_string()),
            StoreError::Compacted { .. } | StoreError::FutureRevision { .. } => {
                Self::failed_precondition(error.to_string())
            }
            StoreError::WatchClosed => Self::unavailable(error.to_string()),
            // The backend, the codec, a lease of the API's own: the
            // server's doing.
            _ => Self::internal(&error, request_id),
        }
    }

    /// An error of the engine.
    ///
    /// | `EngineError` | `ApiError` |
    /// | --- | --- |
    /// | `Store` | as [`from_store`](Self::from_store) |
    /// | `NotLeader`, `Fenced` | `NotLeader` |
    /// | `Shutdown`, `Mirror` | `Unavailable` |
    /// | `Refused`, `Bootstrap` | `FailedPrecondition` |
    /// | anything else | `Internal` |
    #[must_use]
    pub fn from_engine(error: EngineError, request_id: &str) -> Self {
        match error {
            EngineError::Store(store) => Self::from_store(store, request_id),
            EngineError::NotLeader | EngineError::Fenced { .. } => Self::NotLeader,
            EngineError::Shutdown => Self::unavailable(error.to_string()),
            EngineError::Mirror(_) => {
                // How the mirror broke is the server's business.
                tracing::warn!(request_id, %error, "the engine's mirror is not available");
                Self::unavailable("the scheduler's state is being reloaded")
            }
            EngineError::Refused(why) | EngineError::Bootstrap(why) => {
                Self::failed_precondition(why)
            }
            other => Self::internal(&other, request_id),
        }
    }

    // -----------------------------------------------------------------
    // What a client sees
    // -----------------------------------------------------------------

    /// What went wrong, for people, without the field's path.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::InvalidArgument { message, .. } => message.clone(),
            other => other.to_string(),
        }
    }

    /// The dotted path of the offending field, if one field is at
    /// fault.
    #[must_use]
    pub fn field_path(&self) -> Option<&str> {
        match self {
            Self::InvalidArgument { path, .. } if !path.is_empty() => Some(path),
            _ => None,
        }
    }

    /// The obstacles behind the error, if scheduling met any.
    #[must_use]
    pub fn reasons(&self) -> &[Reason] {
        match self {
            Self::FailedPrecondition { reasons, .. } => reasons,
            _ => &[],
        }
    }

    /// The ID of the request, if the error carries it.
    #[must_use]
    pub fn request_id(&self) -> Option<&str> {
        match self {
            Self::Internal { request_id } => Some(request_id),
            _ => None,
        }
    }

    /// The gRPC status code.
    #[must_use]
    pub fn grpc_code(&self) -> Code {
        match self {
            Self::InvalidArgument { .. } => Code::InvalidArgument,
            Self::NotFound { .. } => Code::NotFound,
            Self::AlreadyExists { .. } => Code::AlreadyExists,
            Self::FailedPrecondition { .. } => Code::FailedPrecondition,
            Self::NotLeader => Code::Unavailable,
            Self::Conflict { .. } => Code::Aborted,
            Self::Unauthenticated => Code::Unauthenticated,
            Self::PermissionDenied { .. } => Code::PermissionDenied,
            Self::ResourceExhausted { .. } => Code::ResourceExhausted,
            Self::Unavailable { .. } => Code::Unavailable,
            Self::Internal { .. } => Code::Internal,
        }
    }

    /// The schema's kind of the error, beside the gRPC code.
    #[must_use]
    pub fn error_code(&self) -> v1::ErrorCode {
        match self {
            Self::InvalidArgument { .. } => v1::ErrorCode::InvalidArgument,
            Self::NotFound { .. } => v1::ErrorCode::NotFound,
            Self::AlreadyExists { .. } => v1::ErrorCode::AlreadyExists,
            Self::FailedPrecondition { .. } => v1::ErrorCode::FailedPrecondition,
            Self::NotLeader => v1::ErrorCode::NotLeader,
            Self::Conflict { .. } => v1::ErrorCode::Conflict,
            Self::ResourceExhausted { .. } => v1::ErrorCode::ResourceExhausted,
            Self::Internal { .. } => v1::ErrorCode::Internal,
            // The gRPC code says all there is to say.
            Self::Unauthenticated | Self::PermissionDenied { .. } | Self::Unavailable { .. } => {
                v1::ErrorCode::Unspecified
            }
        }
    }

    /// The HTTP status.
    #[must_use]
    pub fn http_status(&self) -> StatusCode {
        match self {
            Self::InvalidArgument { .. } => StatusCode::BAD_REQUEST,
            Self::NotFound { .. } => StatusCode::NOT_FOUND,
            Self::AlreadyExists { .. } => StatusCode::CONFLICT,
            Self::FailedPrecondition { .. } => StatusCode::PRECONDITION_FAILED,
            Self::NotLeader => StatusCode::SERVICE_UNAVAILABLE,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::Unauthenticated => StatusCode::UNAUTHORIZED,
            Self::PermissionDenied { .. } => StatusCode::FORBIDDEN,
            Self::ResourceExhausted { .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::Unavailable { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::Internal { .. } => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// The `code` of the JSON body.
    #[must_use]
    pub fn code_name(&self) -> &'static str {
        match self {
            Self::InvalidArgument { .. } => "INVALID_ARGUMENT",
            Self::NotFound { .. } => "NOT_FOUND",
            Self::AlreadyExists { .. } => "ALREADY_EXISTS",
            Self::FailedPrecondition { .. } => "FAILED_PRECONDITION",
            Self::NotLeader => "NOT_LEADER",
            Self::Conflict { .. } => "CONFLICT",
            Self::Unauthenticated => "UNAUTHENTICATED",
            Self::PermissionDenied { .. } => "PERMISSION_DENIED",
            Self::ResourceExhausted { .. } => "RESOURCE_EXHAUSTED",
            Self::Unavailable { .. } => "UNAVAILABLE",
            Self::Internal { .. } => "INTERNAL",
        }
    }

    /// The `ErrorDetail` a gRPC status carries in its details.
    #[must_use]
    pub fn to_detail(&self) -> v1::ErrorDetail {
        v1::ErrorDetail {
            code: self.error_code() as i32,
            field_path: self.field_path().unwrap_or_default().to_owned(),
            message: self.message(),
            reasons: self.reasons().iter().map(v1::Reason::from).collect(),
        }
    }

    /// The error as a gRPC status: the code of the
    /// [module's table](self), the error's text as the message and an
    /// encoded `ErrorDetail` as the details.
    #[must_use]
    pub fn to_status(&self) -> Status {
        Status::with_details(
            self.grpc_code(),
            self.to_string(),
            self.to_detail().encode_to_vec().into(),
        )
    }

    /// The error as an HTTP response: the status of the
    /// [module's table](self) and the JSON body
    /// `{ "code", "message", "field_path"?, "reasons"?, "request_id" }`.
    ///
    /// `request_id` is the ID of the request being answered; an
    /// [`Internal`](Self::Internal) error answers with its own. The ID
    /// is also sent in the `x-request-id` header, and a 401 names the
    /// scheme it expects in `WWW-Authenticate`.
    #[must_use]
    pub fn to_response(&self, request_id: &str) -> Response {
        let request_id = self.request_id().unwrap_or(request_id);
        let reasons = self.reasons();
        let body = ErrorBody {
            code: self.code_name(),
            message: self.message(),
            field_path: self.field_path(),
            reasons: (!reasons.is_empty()).then_some(reasons),
            request_id,
        };
        let mut response = (self.http_status(), Json(body)).into_response();
        if let Ok(value) = HeaderValue::from_str(request_id) {
            if !request_id.is_empty() {
                response.headers_mut().insert(REQUEST_ID_HEADER, value);
            }
        }
        if matches!(self, Self::Unauthenticated) {
            response
                .headers_mut()
                .insert(WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        }
        response
    }
}

impl From<ApiError> for Status {
    fn from(error: ApiError) -> Self {
        error.to_status()
    }
}

/// The error as an HTTP response, for a handler that has no request ID
/// at hand: `request_id` is the error's own if it is
/// [`Internal`](ApiError::Internal), and empty otherwise. A handler
/// that knows the ID answers with [`ApiError::to_response`].
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        self.to_response("")
    }
}
