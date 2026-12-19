//! The one error of the API: that each variant becomes exactly the
//! gRPC status and the HTTP response the contract says, that the
//! errors of the other crates become the right variant, and that an
//! internal error tells the client nothing and the log everything.

mod common;

use axum::response::IntoResponse;
use http::StatusCode;
use http_body_util::BodyExt;
use serde_json::{json, Value};

use common::logged;
use topsched_api::errors::{INTERNAL_MESSAGE, REQUEST_ID_HEADER};
use topsched_api::topsched_engine::topsched_core::cycle::CycleError;
use topsched_api::topsched_engine::topsched_store::{LeaseId, Revision, StoreError};
use topsched_api::topsched_engine::EngineError;
use topsched_api::topsched_model::error::ModelError;
use topsched_api::topsched_model::ids::DomainId;
use topsched_api::topsched_model::reasons::{Reason, ReasonCode};
use topsched_api::topsched_model::topology::TopologyLevel;
use topsched_api::topsched_proto::prost::Message;
use topsched_api::topsched_proto::tonic::{Code, Status};
use topsched_api::topsched_proto::{v1, ConvertError};
use topsched_api::{ApiError, Role};

const RID: &str = "node-0-41";

fn reasons() -> Vec<Reason> {
    vec![
        Reason::new(ReasonCode::QuotaExceeded),
        Reason {
            code: ReasonCode::InsufficientCapacity,
            level: Some(TopologyLevel::Node),
            domain: Some(DomainId::new(7)),
            detail: "3 of 8 free".into(),
            count: 4,
        },
    ]
}

/// One row of the contract: a variant, and everything it must become.
struct Row {
    error: ApiError,
    grpc: Code,
    detail_code: v1::ErrorCode,
    http: u16,
    name: &'static str,
    /// The text of the gRPC status.
    text: &'static str,
    /// The `message` of the detail and of the JSON body.
    message: &'static str,
    field_path: Option<&'static str>,
}

/// The contract, in the order it is written down: the gRPC codes
/// INVALID_ARGUMENT, NOT_FOUND, ALREADY_EXISTS, FAILED_PRECONDITION,
/// UNAVAILABLE, ABORTED, UNAUTHENTICATED, PERMISSION_DENIED,
/// RESOURCE_EXHAUSTED, UNAVAILABLE, INTERNAL, and the HTTP statuses
/// 400, 404, 409, 412, 503, 409, 401, 403, 429, 503, 500.
fn contract() -> Vec<Row> {
    use v1::ErrorCode as E;
    vec![
        Row {
            error: ApiError::InvalidArgument {
                path: "workload.role_sets[2].shape.tp".into(),
                message: "must be above zero".into(),
            },
            grpc: Code::InvalidArgument,
            detail_code: E::InvalidArgument,
            http: 400,
            name: "INVALID_ARGUMENT",
            text: "workload.role_sets[2].shape.tp: must be above zero",
            message: "must be above zero",
            field_path: Some("workload.role_sets[2].shape.tp"),
        },
        Row {
            error: ApiError::NotFound {
                kind: "workload",
                id: "train-1".into(),
            },
            grpc: Code::NotFound,
            detail_code: E::NotFound,
            http: 404,
            name: "NOT_FOUND",
            text: "workload train-1 not found",
            message: "workload train-1 not found",
            field_path: None,
        },
        Row {
            error: ApiError::AlreadyExists {
                kind: "workload",
                id: "train-1".into(),
            },
            grpc: Code::AlreadyExists,
            detail_code: E::AlreadyExists,
            http: 409,
            name: "ALREADY_EXISTS",
            text: "workload train-1 already exists",
            message: "workload train-1 already exists",
            field_path: None,
        },
        Row {
            error: ApiError::FailedPrecondition {
                message: "the workload cannot be placed".into(),
                reasons: reasons(),
            },
            grpc: Code::FailedPrecondition,
            detail_code: E::FailedPrecondition,
            http: 412,
            name: "FAILED_PRECONDITION",
            text: "the workload cannot be placed",
            message: "the workload cannot be placed",
            field_path: None,
        },
        Row {
            error: ApiError::NotLeader,
            grpc: Code::Unavailable,
            detail_code: E::NotLeader,
            http: 503,
            name: "NOT_LEADER",
            text: "not the leader",
            message: "not the leader",
            field_path: None,
        },
        Row {
            error: ApiError::Conflict {
                message: "the policy changed since revision 12".into(),
            },
            grpc: Code::Aborted,
            detail_code: E::Conflict,
            http: 409,
            name: "CONFLICT",
            text: "the policy changed since revision 12",
            message: "the policy changed since revision 12",
            field_path: None,
        },
        Row {
            error: ApiError::Unauthenticated,
            grpc: Code::Unauthenticated,
            detail_code: E::Unspecified,
            http: 401,
            name: "UNAUTHENTICATED",
            text: "authentication required",
            message: "authentication required",
            field_path: None,
        },
        Row {
            error: ApiError::PermissionDenied {
                required: Role::Admin,
            },
            grpc: Code::PermissionDenied,
            detail_code: E::Unspecified,
            http: 403,
            name: "PERMISSION_DENIED",
            text: "permission denied: requires the admin role and access to the tenant concerned",
            message:
                "permission denied: requires the admin role and access to the tenant concerned",
            field_path: None,
        },
        Row {
            error: ApiError::ResourceExhausted {
                message: "too many requests".into(),
            },
            grpc: Code::ResourceExhausted,
            detail_code: E::ResourceExhausted,
            http: 429,
            name: "RESOURCE_EXHAUSTED",
            text: "too many requests",
            message: "too many requests",
            field_path: None,
        },
        Row {
            error: ApiError::Unavailable {
                message: "the engine is shutting down".into(),
            },
            grpc: Code::Unavailable,
            detail_code: E::Unspecified,
            http: 503,
            name: "UNAVAILABLE",
            text: "the engine is shutting down",
            message: "the engine is shutting down",
            field_path: None,
        },
        Row {
            error: ApiError::Internal {
                request_id: "node-0-7".into(),
            },
            grpc: Code::Internal,
            detail_code: E::Internal,
            http: 500,
            name: "INTERNAL",
            text: "internal error (request ID node-0-7)",
            message: "internal error (request ID node-0-7)",
            field_path: None,
        },
    ]
}

fn detail_of(status: &Status) -> v1::ErrorDetail {
    v1::ErrorDetail::decode(status.details()).expect("the details are an ErrorDetail")
}

async fn json_of(response: axum::response::Response) -> (StatusCode, http::HeaderMap, Value) {
    let (parts, body) = response.into_parts();
    let bytes = body.collect().await.unwrap().to_bytes();
    let value = serde_json::from_slice(&bytes).expect("the body is JSON");
    (parts.status, parts.headers, value)
}

// ---------------------------------------------------------------------
// The contract
// ---------------------------------------------------------------------

#[test]
fn the_contract_lists_every_variant_in_its_order() {
    let rows = contract();
    let grpc: Vec<Code> = rows.iter().map(|row| row.grpc).collect();
    assert_eq!(
        grpc,
        [
            Code::InvalidArgument,
            Code::NotFound,
            Code::AlreadyExists,
            Code::FailedPrecondition,
            Code::Unavailable,
            Code::Aborted,
            Code::Unauthenticated,
            Code::PermissionDenied,
            Code::ResourceExhausted,
            Code::Unavailable,
            Code::Internal,
        ]
    );
    let http: Vec<u16> = rows.iter().map(|row| row.http).collect();
    assert_eq!(
        http,
        [400, 404, 409, 412, 503, 409, 401, 403, 429, 503, 500]
    );
    // No two rows are of one variant: eleven variants, eleven names.
    let mut names: Vec<&str> = rows.iter().map(|row| row.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 11);
}

#[test]
fn every_variant_becomes_its_grpc_status() {
    for row in contract() {
        let status = row.error.to_status();
        assert_eq!(status.code(), row.grpc, "{:?}", row.error);
        assert_eq!(row.error.grpc_code(), row.grpc);
        assert_eq!(status.message(), row.text, "{:?}", row.error);
        assert_eq!(row.error.to_string(), row.text);

        // The details are one encoded ErrorDetail, and say the same.
        let detail = detail_of(&status);
        assert_eq!(detail.code, row.detail_code as i32, "{:?}", row.error);
        assert_eq!(detail.code(), row.detail_code);
        assert_eq!(row.error.error_code(), row.detail_code);
        assert_eq!(detail.message, row.message, "{:?}", row.error);
        assert_eq!(detail.field_path, row.field_path.unwrap_or(""));
        assert_eq!(detail, row.error.to_detail());

        // By value too.
        let converted: Status = row.error.clone().into();
        assert_eq!(converted.code(), row.grpc);
        assert_eq!(converted.details(), status.details());
    }
}

#[test]
fn the_reasons_of_a_failed_precondition_travel_in_the_detail() {
    for row in contract() {
        let detail = detail_of(&row.error.to_status());
        if matches!(row.error, ApiError::FailedPrecondition { .. }) {
            let expected: Vec<v1::Reason> = reasons().iter().map(v1::Reason::from).collect();
            assert_eq!(detail.reasons, expected);
            assert_eq!(detail.reasons.len(), 2);
            assert_eq!(detail.reasons[0].code(), v1::ReasonCode::QuotaExceeded);
            assert_eq!(detail.reasons[1].domain_id, Some(7));
            assert_eq!(detail.reasons[1].count, 4);
            assert_eq!(detail.reasons[1].detail, "3 of 8 free");
            // And back to the core's own type, unchanged.
            let back: Vec<Reason> = detail
                .reasons
                .into_iter()
                .map(|reason| Reason::try_from(reason).unwrap())
                .collect();
            assert_eq!(back, reasons());
        } else {
            assert!(detail.reasons.is_empty(), "{:?}", row.error);
        }
    }
}

#[test]
fn a_status_survives_the_wire() {
    for row in contract() {
        // As tonic sends it: in the headers of an HTTP response.
        let response = row.error.to_status().into_http::<()>();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()["grpc-status"],
            (row.grpc as i32).to_string().as_str()
        );
        let received = Status::from_header_map(response.headers()).expect("a status");
        assert_eq!(received.code(), row.grpc, "{:?}", row.error);
        assert_eq!(received.message(), row.text);
        assert_eq!(detail_of(&received), row.error.to_detail());
    }
}

#[tokio::test]
async fn every_variant_becomes_its_http_response() {
    for row in contract() {
        assert_eq!(row.error.http_status().as_u16(), row.http);
        assert_eq!(row.error.code_name(), row.name);
        let (status, headers, body) = json_of(row.error.to_response(RID)).await;
        assert_eq!(status.as_u16(), row.http, "{:?}", row.error);
        assert_eq!(headers["content-type"], "application/json");

        let object = body.as_object().expect("an object");
        assert_eq!(object["code"], row.name, "{:?}", row.error);
        assert_eq!(object["message"], row.message, "{:?}", row.error);
        match row.field_path {
            Some(path) => assert_eq!(object["field_path"], path),
            None => assert!(!object.contains_key("field_path"), "{body}"),
        }
        let has_reasons = matches!(row.error, ApiError::FailedPrecondition { .. });
        assert_eq!(object.contains_key("reasons"), has_reasons, "{body}");

        // The request's ID, in the body and in a header; an internal
        // error's own wins.
        let id = row.error.request_id().unwrap_or(RID);
        assert_eq!(object["request_id"], id);
        assert_eq!(headers[REQUEST_ID_HEADER], id);

        // Nothing else.
        let allowed = ["code", "message", "field_path", "reasons", "request_id"];
        for key in object.keys() {
            assert!(
                allowed.contains(&key.as_str()),
                "unexpected {key} in {body}"
            );
        }

        // Only a 401 asks for credentials.
        assert_eq!(headers.contains_key("www-authenticate"), row.http == 401);
    }
}

#[tokio::test]
async fn the_json_bodies_are_exactly_these() {
    let invalid = ApiError::invalid_argument("spec.tp", "must be above zero");
    let (_, _, body) = json_of(invalid.to_response(RID)).await;
    assert_eq!(
        body,
        json!({
            "code": "INVALID_ARGUMENT",
            "message": "must be above zero",
            "field_path": "spec.tp",
            "request_id": RID,
        })
    );

    let blocked = ApiError::FailedPrecondition {
        message: "the workload cannot be placed".into(),
        reasons: reasons(),
    };
    let (_, _, body) = json_of(blocked.to_response(RID)).await;
    assert_eq!(
        body,
        json!({
            "code": "FAILED_PRECONDITION",
            "message": "the workload cannot be placed",
            "reasons": serde_json::to_value(reasons()).unwrap(),
            "request_id": RID,
        })
    );
    assert_eq!(body["reasons"].as_array().unwrap().len(), 2);

    // No reasons, no key; no path, no key.
    let (_, _, body) = json_of(ApiError::failed_precondition("no").to_response(RID)).await;
    assert_eq!(
        body,
        json!({ "code": "FAILED_PRECONDITION", "message": "no", "request_id": RID })
    );
    let (_, _, body) = json_of(ApiError::invalid_argument("", "bad").to_response(RID)).await;
    assert_eq!(
        body,
        json!({ "code": "INVALID_ARGUMENT", "message": "bad", "request_id": RID })
    );

    let (status, headers, body) = json_of(ApiError::Unauthenticated.to_response(RID)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(headers["www-authenticate"], "Bearer");
    assert_eq!(
        body,
        json!({
            "code": "UNAUTHENTICATED",
            "message": "authentication required",
            "request_id": RID,
        })
    );
}

#[tokio::test]
async fn into_response_is_the_same_without_a_request_id() {
    for row in contract() {
        let (status, headers, body) = json_of(row.error.clone().into_response()).await;
        assert_eq!(status.as_u16(), row.http);
        assert_eq!(body["code"], row.name);
        assert_eq!(body["message"], row.message);
        match row.error.request_id() {
            Some(id) => {
                assert_eq!(body["request_id"], id);
                assert_eq!(headers[REQUEST_ID_HEADER], id);
            }
            None => {
                assert_eq!(body["request_id"], "");
                assert!(!headers.contains_key(REQUEST_ID_HEADER));
            }
        }
    }
}

#[test]
fn permission_denied_names_the_role_it_needs() {
    for role in Role::ALL {
        let error = ApiError::PermissionDenied { required: role };
        let text = format!(
            "permission denied: requires the {role} role and access to the tenant concerned"
        );
        assert_eq!(error.to_string(), text);
        assert_eq!(error.to_status().message(), text);
        assert_eq!(error.to_status().code(), Code::PermissionDenied);
        assert_eq!(error.http_status(), StatusCode::FORBIDDEN);
    }
}

// ---------------------------------------------------------------------
// Internal errors
// ---------------------------------------------------------------------

const SECRET: &str = "disk /var/lib/topsched/state.redb: checksum mismatch at page 9";

#[tokio::test]
async fn an_internal_error_is_the_fixed_text_and_the_request_id() {
    let (error, _) = logged(|| ApiError::internal(&SECRET, RID));
    assert_eq!(
        error,
        ApiError::Internal {
            request_id: RID.into()
        }
    );
    let text = format!("{INTERNAL_MESSAGE} (request ID {RID})");
    assert_eq!(text, "internal error (request ID node-0-41)");
    assert_eq!(error.to_string(), text);
    assert_eq!(error.message(), text);

    let status = error.to_status();
    assert_eq!(status.code(), Code::Internal);
    assert_eq!(status.message(), text);
    assert_eq!(detail_of(&status).message, text);

    // Whatever request the response is for, the error's own ID wins.
    let (code, headers, body) = json_of(error.to_response("node-0-99")).await;
    assert_eq!(code, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        body,
        json!({ "code": "INTERNAL", "message": text, "request_id": RID })
    );
    assert_eq!(headers[REQUEST_ID_HEADER], RID);
}

#[tokio::test]
async fn what_failed_inside_reaches_the_log_and_never_the_client() {
    type Make = Box<dyn Fn() -> ApiError>;
    let sources: Vec<(&str, Make)> = vec![
        (SECRET, Box::new(|| ApiError::internal(&SECRET, RID))),
        (
            SECRET,
            Box::new(|| ApiError::from_store(StoreError::Backend(SECRET.into()), RID)),
        ),
        (
            SECRET,
            Box::new(|| ApiError::from_store(StoreError::Codec(SECRET.into()), RID)),
        ),
        (
            SECRET,
            Box::new(|| {
                ApiError::from_engine(EngineError::Store(StoreError::Backend(SECRET.into())), RID)
            }),
        ),
        (
            SECRET,
            Box::new(|| ApiError::from_engine(EngineError::Config(SECRET.into()), RID)),
        ),
        (
            SECRET,
            Box::new(|| ApiError::from_engine(EngineError::Telemetry(SECRET.into()), RID)),
        ),
        (
            SECRET,
            Box::new(|| {
                ApiError::from_engine(
                    EngineError::Cycle(CycleError::InconsistentInputs(SECRET.into())),
                    RID,
                )
            }),
        ),
    ];
    for (secret, make) in sources {
        let (error, log) = logged(make);
        assert_eq!(
            error,
            ApiError::Internal {
                request_id: RID.into()
            }
        );

        // The log: one error, with the source and the request ID.
        let lines = log.lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("ERROR"), "{}", lines[0]);
        assert!(lines[0].contains(secret), "{}", lines[0]);
        assert!(lines[0].contains(RID), "{}", lines[0]);

        // The client: the fixed text, on both transports.
        let status = error.to_status();
        let detail = detail_of(&status);
        let (_, headers, body) = json_of(error.to_response(RID)).await;
        let sent = format!(
            "{} {:?} {detail:?} {body} {headers:?}",
            status.message(),
            status.details()
        );
        for word in ["disk", "redb", "checksum", "page 9", "/var/lib"] {
            assert!(!sent.contains(word), "{word} leaked: {sent}");
        }
        assert_eq!(status.message(), "internal error (request ID node-0-41)");
        assert_eq!(body["message"], "internal error (request ID node-0-41)");
    }
}

#[test]
fn errors_a_client_caused_are_not_logged_as_the_servers() {
    let ((), log) = logged(|| {
        let _ = ApiError::from_convert(ConvertError::missing("tp"), RID);
        let _ = ApiError::from_store(StoreError::WatchClosed, RID);
        let _ = ApiError::from_engine(EngineError::NotLeader, RID);
        let _ = ApiError::from_engine(EngineError::Refused("no".into()), RID);
        let _ = ApiError::from_model(
            ModelError::InvalidShape {
                reason: "no ranks".into(),
            },
            RID,
        );
    });
    assert!(!log.text().contains("ERROR"), "{}", log.text());
}

// ---------------------------------------------------------------------
// From the errors of the other crates
// ---------------------------------------------------------------------

#[test]
fn a_conversion_error_is_an_invalid_argument_at_its_field() {
    let path = "workload.role_sets[2].shape.tp";
    let model = ModelError::InvalidQuantity {
        field: "tp",
        value: 0,
        reason: "must be at least 1",
    };
    let cases: Vec<(ConvertError, &str)> = vec![
        (ConvertError::missing(path), "missing"),
        (
            ConvertError::UnknownEnum {
                path: path.into(),
                value: 99,
            },
            "unknown enum value 99",
        ),
        (
            ConvertError::Unspecified { path: path.into() },
            "left unspecified",
        ),
        (
            ConvertError::invalid(path, "must be above zero"),
            "must be above zero",
        ),
        (
            ConvertError::Unsorted { path: path.into() },
            "not sorted by key",
        ),
        (
            ConvertError::Duplicate {
                path: path.into(),
                key: "team".into(),
            },
            "duplicate key \"team\"",
        ),
        (
            ConvertError::OutOfRange {
                path: path.into(),
                value: 5_000,
                max: 1_000,
            },
            "5000 is out of range; the most is 1000",
        ),
        (
            ConvertError::model(path, model),
            "invalid quantity for tp: 0 (must be at least 1)",
        ),
    ];
    for (source, message) in cases {
        let shown = source.to_string();
        let error = ApiError::from_convert(source, RID);
        assert_eq!(
            error,
            ApiError::InvalidArgument {
                path: path.into(),
                message: message.into(),
            }
        );
        // Path and message together say what the conversion said.
        assert_eq!(error.to_string(), shown);
        assert_eq!(error.field_path(), Some(path));
        let status = error.to_status();
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(detail_of(&status).field_path, path);
        assert_eq!(error.http_status(), StatusCode::BAD_REQUEST);
    }

    // The message as a whole: no path.
    let whole = ApiError::from_convert(ConvertError::missing(""), RID);
    assert_eq!(whole, ApiError::invalid_argument("", "missing"));
    assert_eq!(whole.field_path(), None);
    assert_eq!(whole.to_string(), "missing");
    assert_eq!(detail_of(&whole.to_status()).field_path, "");
}

#[test]
fn a_model_error_is_an_invalid_argument_or_a_failed_precondition() {
    let invalid: Vec<(ModelError, &str)> = vec![
        (
            ModelError::InvalidId {
                kind: "WorkloadId",
                value: "Bad".into(),
                reason: "nope",
            },
            "",
        ),
        (
            ModelError::InvalidQuantity {
                field: "memory_mib",
                value: 0,
                reason: "must be > 0",
            },
            "memory_mib",
        ),
        (
            ModelError::InvalidShape {
                reason: "no ranks".into(),
            },
            "",
        ),
        (
            ModelError::ConstraintConflict {
                reason: "a vs b".into(),
            },
            "",
        ),
        (
            ModelError::DuplicateEntry {
                kind: "GpuId",
                value: "7".into(),
            },
            "",
        ),
        (ModelError::Inconsistent { reason: "x".into() }, ""),
    ];
    for (source, path) in invalid {
        let text = source.to_string();
        let error = ApiError::from_model(source, RID);
        assert_eq!(error, ApiError::invalid_argument(path, text));
        assert_eq!(error.grpc_code(), Code::InvalidArgument);
        assert_eq!(error.http_status(), StatusCode::BAD_REQUEST);
    }

    let moved = ApiError::from_model(
        ModelError::InvalidTransition {
            from: "Pending".into(),
            to: "Done".into(),
        },
        RID,
    );
    assert_eq!(
        moved,
        ApiError::failed_precondition("invalid transition from Pending to Done")
    );
    assert_eq!(moved.grpc_code(), Code::FailedPrecondition);
    assert_eq!(moved.http_status(), StatusCode::PRECONDITION_FAILED);
}

/// Every store error, the gRPC code and the HTTP status it ends as.
fn store_cases() -> Vec<(StoreError, Code, u16)> {
    vec![
        (
            StoreError::KeyInvalid("empty".into()),
            Code::InvalidArgument,
            400,
        ),
        (
            StoreError::InvalidArgument("x".into()),
            Code::InvalidArgument,
            400,
        ),
        (
            StoreError::ValueTooLarge { size: 9, max: 8 },
            Code::ResourceExhausted,
            429,
        ),
        (
            StoreError::TxnTooLarge { ops: 3, max: 2 },
            Code::ResourceExhausted,
            429,
        ),
        (
            StoreError::RequestTooLarge { size: 5, max: 4 },
            Code::ResourceExhausted,
            429,
        ),
        (
            StoreError::Compacted {
                requested: Revision::new(3),
                compacted: Revision::new(5),
            },
            Code::FailedPrecondition,
            412,
        ),
        (
            StoreError::FutureRevision {
                requested: Revision::new(9),
                current: Revision::new(5),
            },
            Code::FailedPrecondition,
            412,
        ),
        (StoreError::WatchClosed, Code::Unavailable, 503),
        (
            StoreError::LeaseNotFound(LeaseId::new(7)),
            Code::Internal,
            500,
        ),
        (StoreError::Codec("bad".into()), Code::Internal, 500),
        (StoreError::Backend("disk".into()), Code::Internal, 500),
    ]
}

#[test]
fn every_store_error_has_its_place() {
    for (source, code, http) in store_cases() {
        let text = source.to_string();
        let (error, _) = logged(|| ApiError::from_store(source.clone(), RID));
        assert_eq!(error.grpc_code(), code, "{source:?}");
        assert_eq!(error.to_status().code(), code, "{source:?}");
        assert_eq!(error.http_status().as_u16(), http, "{source:?}");
        if code == Code::Internal {
            assert_eq!(error.request_id(), Some(RID));
            assert!(!error.to_string().contains(&text));
        } else {
            // What the client did, the client is told.
            assert_eq!(error.message(), text, "{source:?}");
        }
    }
}

#[test]
fn every_engine_error_has_its_place() {
    // A store error inside an engine error is the store error.
    for (source, code, http) in store_cases() {
        let (error, _) = logged(|| ApiError::from_engine(EngineError::Store(source.clone()), RID));
        let (direct, _) = logged(|| ApiError::from_store(source.clone(), RID));
        assert_eq!(error, direct);
        assert_eq!(error.grpc_code(), code);
        assert_eq!(error.http_status().as_u16(), http);
    }

    assert_eq!(
        ApiError::from_engine(EngineError::NotLeader, RID),
        ApiError::NotLeader
    );
    // Deposed mid-commit: to the client, the same thing.
    assert_eq!(
        ApiError::from_engine(EngineError::Fenced { expected_epoch: 7 }, RID),
        ApiError::NotLeader
    );
    let status = ApiError::NotLeader.to_status();
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(detail_of(&status).code(), v1::ErrorCode::NotLeader);

    assert_eq!(
        ApiError::from_engine(EngineError::Shutdown, RID),
        ApiError::unavailable("the engine is shutting down")
    );
    assert_eq!(
        ApiError::from_engine(
            EngineError::Refused("workload w1 already exists".into()),
            RID
        ),
        ApiError::failed_precondition("workload w1 already exists")
    );
    assert_eq!(
        ApiError::from_engine(EngineError::Bootstrap("no tenants".into()), RID),
        ApiError::failed_precondition("no tenants")
    );

    // A broken mirror is the server's to mend: unavailable, the
    // account of it in the log alone.
    let (error, log) =
        logged(|| ApiError::from_engine(EngineError::Mirror("revision 12 compacted".into()), RID));
    assert_eq!(
        error,
        ApiError::unavailable("the scheduler's state is being reloaded")
    );
    assert!(log.text().contains("revision 12 compacted"));
    assert!(log.text().contains(RID));
    assert!(!error.to_status().message().contains("compacted"));

    for source in [
        EngineError::Config("node_id: empty".into()),
        EngineError::Telemetry("already set".into()),
        EngineError::Cycle(CycleError::UnknownPolicy("fast@2".into())),
    ] {
        let (error, log) = logged(|| ApiError::from_engine(source.clone(), RID));
        assert_eq!(
            error,
            ApiError::Internal {
                request_id: RID.into()
            },
            "{source:?}"
        );
        assert!(log.text().contains(&source.to_string()), "{}", log.text());
    }
}

#[test]
fn the_parts_of_an_error_are_where_they_belong() {
    let invalid = ApiError::invalid_argument("a.b", "bad");
    assert_eq!(invalid.field_path(), Some("a.b"));
    assert_eq!(invalid.message(), "bad");
    assert!(invalid.reasons().is_empty());
    assert_eq!(invalid.request_id(), None);

    assert_eq!(
        ApiError::not_found("queue", "training"),
        ApiError::NotFound {
            kind: "queue",
            id: "training".into()
        }
    );
    assert_eq!(
        ApiError::already_exists("queue", "training").to_string(),
        "queue training already exists"
    );
    assert_eq!(
        ApiError::conflict("changed"),
        ApiError::Conflict {
            message: "changed".into()
        }
    );
    assert_eq!(
        ApiError::resource_exhausted("full").http_status(),
        StatusCode::TOO_MANY_REQUESTS
    );

    fn check<E: std::error::Error + Send + Sync + 'static>() {}
    check::<ApiError>();
}
