//! What a call of the client can fail with.
//!
//! [`ClientError::from_status`] turns the status of a failed gRPC call
//! back into the error the server had: the reverse of the table by
//! which `topsched-api` turns its errors into statuses.
//!
//! | gRPC code | `ErrorDetail` | `ClientError` |
//! | --- | --- | --- |
//! | `INVALID_ARGUMENT` | any | [`InvalidArgument`](ClientError::InvalidArgument) |
//! | `NOT_FOUND` | any | [`NotFound`](ClientError::NotFound) |
//! | `ALREADY_EXISTS` | any | [`AlreadyExists`](ClientError::AlreadyExists) |
//! | `FAILED_PRECONDITION` | any | [`FailedPrecondition`](ClientError::FailedPrecondition) |
//! | `ABORTED` | any | [`Conflict`](ClientError::Conflict) |
//! | `UNAUTHENTICATED` | any | [`Unauthenticated`](ClientError::Unauthenticated) |
//! | `PERMISSION_DENIED` | any | [`PermissionDenied`](ClientError::PermissionDenied) |
//! | `RESOURCE_EXHAUSTED` | any | [`TooSlow`](ClientError::TooSlow) |
//! | `UNAVAILABLE` | `NOT_LEADER` | [`NotLeader`](ClientError::NotLeader) |
//! | `UNAVAILABLE` | anything else | [`Unavailable`](ClientError::Unavailable) |
//! | `INTERNAL` | present | [`Internal`](ClientError::Internal) |
//! | `INTERNAL` | none | [`Transport`](ClientError::Transport) |
//! | `CANCELLED`, `DEADLINE_EXCEEDED` | none | [`Unavailable`](ClientError::Unavailable) |
//! | `OUT_OF_RANGE` | none | [`InvalidArgument`](ClientError::InvalidArgument) |
//! | `UNIMPLEMENTED` | none | [`FailedPrecondition`](ClientError::FailedPrecondition) |
//! | anything else | none | [`Transport`](ClientError::Transport) |
//!
//! The server puts an `ErrorDetail` into every status of its own. A
//! status without one was made on the way: by the connection, by a
//! proxy, by the gRPC library. That is how an `INTERNAL` of the server,
//! which is its bug and not worth asking again, is told from an
//! `INTERNAL` of a stream that was reset, which is.
//!
//! # What is worth asking again
//!
//! [`ClientError::is_transient`] says which errors may go away by
//! themselves: the server was unavailable or busy, did not lead, or
//! could not be reached. Whether asking again is also *safe* is for
//! the [retry](super::retry) rules to say.

use thiserror::Error;

use tonic::{Code, Status};
use topsched_api::errors::REQUEST_ID_HEADER;
use topsched_engine::topsched_core::model::reasons::Reason;
use topsched_proto::convert::detail_from_status;
use topsched_proto::{v1, ConvertError, ConvertResultExt};

/// Why a call of the client failed. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ClientError {
    /// A field of the request, or a setting of the client, is invalid.
    #[error("{}", with_path(path, message))]
    InvalidArgument {
        /// The dotted path of the field; empty if no one field is at
        /// fault.
        path: String,
        /// What is wrong with it.
        message: String,
    },

    /// What the request names does not exist.
    #[error("{} not found", named(kind, id))]
    NotFound {
        /// The kind of thing, such as `workload`.
        kind: String,
        /// Its ID.
        id: String,
    },

    /// What the request would create exists already.
    #[error("{} already exists", named(kind, id))]
    AlreadyExists {
        /// The kind of thing, such as `workload`.
        kind: String,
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

    /// A concurrent change got there first; read again and retry.
    #[error("conflict: {0}")]
    Conflict(String),

    /// The client has no token, or one the server does not know.
    #[error("authentication required")]
    Unauthenticated,

    /// The server knows the client, and it may not do this.
    #[error("permission denied")]
    PermissionDenied,

    /// The server cannot answer now.
    #[error("unavailable: {0}")]
    Unavailable(String),

    /// The server does not lead; the request belongs to the leader.
    #[error("the server is not the leader")]
    NotLeader,

    /// The server refused for lack of room: a stream fell too far
    /// behind and was ended, or the server was at a limit.
    #[error("{}", too_slow(*resume_from))]
    TooSlow {
        /// For a stream: the cycle to subscribe again from so as to
        /// miss nothing, if one is known.
        resume_from: Option<u64>,
    },

    /// The server could not be reached, or the connection broke.
    #[error("transport: {0}")]
    Transport(String),

    /// The server answered what the client cannot read.
    #[error("the server's answer could not be read: {0}")]
    Decode(#[from] ConvertError),

    /// The server failed. Its log has the cause, under the request ID.
    #[error("{}", internal(request_id.as_deref()))]
    Internal {
        /// The ID of the request that failed, if the server said.
        request_id: Option<String>,
    },
}

fn with_path(path: &str, message: &str) -> String {
    if path.is_empty() {
        message.to_owned()
    } else {
        format!("{path}: {message}")
    }
}

fn named(kind: &str, id: &str) -> String {
    if kind.is_empty() {
        id.to_owned()
    } else {
        format!("{kind} {id}")
    }
}

fn too_slow(resume_from: Option<u64>) -> String {
    match resume_from {
        Some(cycle) => format!("too slow: the server ended the stream; resume from cycle {cycle}"),
        None => "too slow: the server is at a limit, or ended a stream that fell behind".to_owned(),
    }
}

fn internal(request_id: Option<&str>) -> String {
    match request_id {
        Some(id) => format!("the server failed (request ID {id})"),
        None => "the server failed".to_owned(),
    }
}

/// The kind and the ID in a message of the form `{kind} {id} {suffix}`,
/// as the server writes what is not found and what exists already. A
/// message of another form is the ID, of no kind.
fn kind_and_id(message: &str, suffix: &str) -> (String, String) {
    let subject = message.strip_suffix(suffix).unwrap_or(message).trim_end();
    match subject.rsplit_once(' ') {
        Some((kind, id)) => (kind.to_owned(), id.to_owned()),
        None => (String::new(), subject.to_owned()),
    }
}

/// The request ID in the message of an internal error, which is the
/// fixed text `internal error (request ID {id})`.
fn request_id_in(message: &str) -> Option<String> {
    let (_, rest) = message.split_once("(request ID ")?;
    let (id, _) = rest.split_once(')')?;
    Some(id.to_owned()).filter(|id| !id.is_empty())
}

impl ClientError {
    /// The error a failed call's `status` stands for. See the
    /// [module documentation](self) for the table.
    #[must_use]
    pub fn from_status(status: Status) -> Self {
        let detail = detail_from_status(&status);
        let request_id = status
            .metadata()
            .get(REQUEST_ID_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let from_server = detail.is_some();
        let (message, path, reasons, not_leader) = match detail {
            Some(detail) => {
                let not_leader = detail.code() == v1::ErrorCode::NotLeader;
                (
                    detail.message,
                    detail.field_path,
                    detail.reasons,
                    not_leader,
                )
            }
            None => (
                status.message().to_owned(),
                String::new(),
                Vec::new(),
                false,
            ),
        };
        match status.code() {
            Code::InvalidArgument | Code::OutOfRange => Self::InvalidArgument { path, message },
            Code::NotFound => {
                let (kind, id) = kind_and_id(&message, " not found");
                Self::NotFound { kind, id }
            }
            Code::AlreadyExists => {
                let (kind, id) = kind_and_id(&message, " already exists");
                Self::AlreadyExists { kind, id }
            }
            Code::FailedPrecondition | Code::Unimplemented => {
                let reasons: Result<Vec<Reason>, ConvertError> = reasons
                    .into_iter()
                    .enumerate()
                    .map(|(index, reason)| Reason::try_from(reason).at_index("reasons", index))
                    .collect();
                match reasons {
                    Ok(reasons) => Self::FailedPrecondition { message, reasons },
                    Err(error) => Self::Decode(error),
                }
            }
            Code::Aborted => Self::Conflict(message),
            Code::Unauthenticated => Self::Unauthenticated,
            Code::PermissionDenied => Self::PermissionDenied,
            Code::ResourceExhausted => Self::TooSlow { resume_from: None },
            Code::Unavailable if not_leader => Self::NotLeader,
            Code::Unavailable | Code::Cancelled | Code::DeadlineExceeded => {
                Self::Unavailable(message)
            }
            Code::Internal if from_server => Self::Internal {
                // In the status's metadata, as the server's handlers
                // send it, or else in its message.
                request_id: request_id.or_else(|| request_id_in(&message)),
            },
            other => Self::Transport(format!("{other:?}: {message}")),
        }
    }

    /// Whether the error may go away by itself, so that the same
    /// request, sent again, may be answered: the server was
    /// unavailable, busy or not the leader, or could not be reached.
    #[must_use]
    pub fn is_transient(&self) -> bool {
        matches!(
            self,
            Self::Unavailable(_) | Self::NotLeader | Self::TooSlow { .. } | Self::Transport(_)
        )
    }
}

impl From<Status> for ClientError {
    fn from(status: Status) -> Self {
        Self::from_status(status)
    }
}

#[cfg(test)]
mod tests {
    use topsched_api::{ApiError, Role};
    use topsched_engine::topsched_core::model::reasons::ReasonCode;

    use super::*;

    const RID: &str = "node-0-41";

    fn reasons() -> Vec<Reason> {
        vec![
            Reason::new(ReasonCode::QuotaExceeded),
            Reason::new(ReasonCode::InsufficientCapacity).with_detail("3 of 8 free"),
        ]
    }

    /// Every error of the API, and what the client makes of its status.
    fn table() -> Vec<(ApiError, ClientError)> {
        vec![
            (
                ApiError::invalid_argument("workload.role_sets[2].shape.tp", "must be above zero"),
                ClientError::InvalidArgument {
                    path: "workload.role_sets[2].shape.tp".into(),
                    message: "must be above zero".into(),
                },
            ),
            (
                ApiError::invalid_argument("", "bad"),
                ClientError::InvalidArgument {
                    path: String::new(),
                    message: "bad".into(),
                },
            ),
            (
                ApiError::not_found("workload", "train-1"),
                ClientError::NotFound {
                    kind: "workload".into(),
                    id: "train-1".into(),
                },
            ),
            (
                ApiError::not_found("decision about workload", "w1"),
                ClientError::NotFound {
                    kind: "decision about workload".into(),
                    id: "w1".into(),
                },
            ),
            (
                ApiError::already_exists("workload", "train-1"),
                ClientError::AlreadyExists {
                    kind: "workload".into(),
                    id: "train-1".into(),
                },
            ),
            (
                ApiError::FailedPrecondition {
                    message: "the workload cannot be placed".into(),
                    reasons: reasons(),
                },
                ClientError::FailedPrecondition {
                    message: "the workload cannot be placed".into(),
                    reasons: reasons(),
                },
            ),
            (
                ApiError::failed_precondition("no"),
                ClientError::FailedPrecondition {
                    message: "no".into(),
                    reasons: Vec::new(),
                },
            ),
            (ApiError::NotLeader, ClientError::NotLeader),
            (
                ApiError::conflict("the policy changed since revision 12"),
                ClientError::Conflict("the policy changed since revision 12".into()),
            ),
            (ApiError::Unauthenticated, ClientError::Unauthenticated),
            (
                ApiError::PermissionDenied {
                    required: Role::Admin,
                },
                ClientError::PermissionDenied,
            ),
            (
                ApiError::resource_exhausted("too many requests"),
                ClientError::TooSlow { resume_from: None },
            ),
            (
                ApiError::unavailable("the engine is shutting down"),
                ClientError::Unavailable("the engine is shutting down".into()),
            ),
            (
                ApiError::Internal {
                    request_id: RID.into(),
                },
                ClientError::Internal {
                    request_id: Some(RID.into()),
                },
            ),
        ]
    }

    #[test]
    fn every_error_of_the_api_comes_back_as_itself() {
        let table = table();
        for (server, client) in &table {
            assert_eq!(
                &ClientError::from_status(server.to_status()),
                client,
                "{server:?}"
            );
            // By `From`, and through the wire, the same.
            let wire = server.to_status().into_http::<()>();
            let received = Status::from_header_map(wire.headers()).expect("a status");
            assert_eq!(&ClientError::from(received), client, "{server:?}");
        }
        // Every variant the API has is in the table: eleven of them.
        let mut variants: Vec<&str> = table.iter().map(|(server, _)| server.code_name()).collect();
        variants.sort_unstable();
        variants.dedup();
        assert_eq!(variants.len(), 11);
    }

    #[test]
    fn an_internal_error_carries_the_request_id_the_server_sent() {
        // The ID in the metadata is the request's own; the one in the
        // message that of the request that failed. The first wins.
        let mut status = ApiError::Internal {
            request_id: "node-0-7".into(),
        }
        .to_status();
        status
            .metadata_mut()
            .insert(REQUEST_ID_HEADER, RID.parse().unwrap());
        let error = ClientError::from_status(status);
        assert_eq!(
            error,
            ClientError::Internal {
                request_id: Some(RID.into())
            }
        );
        assert_eq!(
            error.to_string(),
            "the server failed (request ID node-0-41)"
        );
        assert!(!error.is_transient());
    }

    #[test]
    fn a_status_the_server_did_not_make_is_read_by_its_code() {
        let cases = [
            // A stream that was reset, a connection that broke: not the
            // server's bug.
            (
                Status::internal("h2 protocol error: stream reset"),
                ClientError::Transport("Internal: h2 protocol error: stream reset".into()),
                true,
            ),
            (
                Status::unknown("transport error"),
                ClientError::Transport("Unknown: transport error".into()),
                true,
            ),
            (
                Status::unavailable("tcp connect error"),
                ClientError::Unavailable("tcp connect error".into()),
                true,
            ),
            (
                Status::cancelled("Timeout expired"),
                ClientError::Unavailable("Timeout expired".into()),
                true,
            ),
            (
                Status::deadline_exceeded("late"),
                ClientError::Unavailable("late".into()),
                true,
            ),
            (
                Status::resource_exhausted("slow down"),
                ClientError::TooSlow { resume_from: None },
                true,
            ),
            (
                Status::data_loss("gone"),
                ClientError::Transport("DataLoss: gone".into()),
                true,
            ),
            // What asking again does not mend.
            (
                Status::out_of_range("message too large"),
                ClientError::InvalidArgument {
                    path: String::new(),
                    message: "message too large".into(),
                },
                false,
            ),
            (
                Status::unimplemented("no such method"),
                ClientError::FailedPrecondition {
                    message: "no such method".into(),
                    reasons: Vec::new(),
                },
                false,
            ),
            (
                Status::not_found("something else entirely"),
                ClientError::NotFound {
                    kind: "something else".into(),
                    id: "entirely".into(),
                },
                false,
            ),
            (
                Status::already_exists("it"),
                ClientError::AlreadyExists {
                    kind: String::new(),
                    id: "it".into(),
                },
                false,
            ),
            (
                Status::unauthenticated("who"),
                ClientError::Unauthenticated,
                false,
            ),
            (
                Status::permission_denied("no"),
                ClientError::PermissionDenied,
                false,
            ),
            (
                Status::aborted("again"),
                ClientError::Conflict("again".into()),
                false,
            ),
        ];
        for (status, expected, transient) in cases {
            let shown = format!("{status:?}");
            let error = ClientError::from_status(status);
            assert_eq!(error, expected, "{shown}");
            assert_eq!(error.is_transient(), transient, "{shown}");
        }
    }

    #[test]
    fn only_what_may_pass_is_transient() {
        for (server, client) in table() {
            let transient = matches!(
                server,
                ApiError::NotLeader
                    | ApiError::ResourceExhausted { .. }
                    | ApiError::Unavailable { .. }
            );
            assert_eq!(client.is_transient(), transient, "{client:?}");
        }
        assert!(!ClientError::Decode(ConvertError::missing("view")).is_transient());
    }

    #[test]
    fn reasons_that_do_not_convert_are_a_decode_error() {
        let mut detail = ApiError::failed_precondition("no").to_detail();
        detail.reasons.push(v1::Reason::default());
        let status = topsched_proto::convert::status_from_detail(&detail);
        let error = ClientError::from_status(status);
        assert!(
            matches!(&error, ClientError::Decode(inner) if inner.path() == "reasons[0].code"),
            "{error:?}"
        );
    }

    #[test]
    fn errors_say_what_went_wrong() {
        let cases = [
            (
                ClientError::InvalidArgument {
                    path: "a.b".into(),
                    message: "bad".into(),
                },
                "a.b: bad",
            ),
            (
                ClientError::NotFound {
                    kind: "workload".into(),
                    id: "w1".into(),
                },
                "workload w1 not found",
            ),
            (
                ClientError::AlreadyExists {
                    kind: String::new(),
                    id: "w1".into(),
                },
                "w1 already exists",
            ),
            (ClientError::Conflict("changed".into()), "conflict: changed"),
            (ClientError::Unauthenticated, "authentication required"),
            (ClientError::NotLeader, "the server is not the leader"),
            (
                ClientError::TooSlow {
                    resume_from: Some(7),
                },
                "too slow: the server ended the stream; resume from cycle 7",
            ),
            (
                ClientError::Internal { request_id: None },
                "the server failed",
            ),
        ];
        for (error, text) in cases {
            assert_eq!(error.to_string(), text);
        }
        fn check<E: std::error::Error + Send + Sync + 'static>() {}
        check::<ClientError>();
    }
}
