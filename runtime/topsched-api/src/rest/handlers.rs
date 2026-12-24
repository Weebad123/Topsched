//! The handlers of the REST API.
//!
//! Every handler does the same four things, and nothing else:
//!
//! 1. it **begins the call**: the caller is the
//!    [`Principal`] the [`AuthLayer`](crate::AuthLayer) left in the
//!    request, and a caller whose role is below the one the operation
//!    needs is answered 403 before the request is looked at;
//! 2. it **parses** the path, the query and the body into core types;
//! 3. it **calls the service layer**, on a blocking thread;
//! 4. it **writes** what came back as JSON: a core type as its own
//!    `serde` writes it, or one of the small response structs here.
//!
//! # Request bodies
//!
//! A body is JSON of a core type, as the core's own `serde` reads it,
//! with two rules on top:
//!
//! * **An unknown field is refused**, not ignored: a misspelt field
//!   must not silently leave a default in force.
//! * **Whatever is wrong is named.** The answer is 400 with the
//!   `field_path` of the field at fault, such as
//!   `role_sets[2].shape.tp`; empty for the document as a whole.
//!
//! A workload that is submitted or previewed need not say when it was
//! submitted: the server's clock does, as on the gRPC side.
//!
//! # Streams
//!
//! The two streams are Server-Sent Events.
//!
//! | | Notices | Decisions |
//! | --- | --- | --- |
//! | `event:` | `notice` | `decision` |
//! | `id:` | the notice's ID, `cycle.seq.index` | the decision's cycle |
//! | `data:` | `{ cycle, seq, index, notice }` | the decision |
//!
//! * **Resume.** A client that reconnects sends the last `id:` it saw
//!   as `Last-Event-ID`, as browsers do by themselves. Notices go on
//!   exactly after that one. Decisions go on from that cycle: those of
//!   it the client has seen come again, since several share the ID.
//!   The header wins over `from_cycle`.
//! * **Keep-alive.** A comment line every 15 seconds keeps idle
//!   connections open.
//! * **The end.** A stream the server ends, because the client fell
//!   too far behind, events were lost or the server shuts down, ends
//!   with one last event, `event: error`, whose data is
//!   `{ code, message, resume_cycle, request_id }`, and then closes.
//!   Subscribing again with `from_cycle = resume_cycle` misses nothing.

use std::convert::Infallible;
use std::fmt;
use std::str::FromStr;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{Path, Request, State};
use axum::middleware::Next;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Json, RequestPartsExt};
use futures_util::StreamExt;
use http::header::{HeaderName, HeaderValue, CONTENT_TYPE};
use http::request::Parts;
use http::StatusCode;
use serde::de::value::StrDeserializer;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{Instrument, Span};

use topsched_engine::topsched_core::cycle::Signal;
use topsched_engine::topsched_core::prelude::{DecisionRecord, Notice};
use topsched_engine::topsched_core::topology::TopologySpec;
use topsched_engine::NoticeId;
use topsched_model::allocation::{Allocation, AllocationState};
use topsched_model::error::ModelError;
use topsched_model::health::HealthRecord;
use topsched_model::ids::{DomainId, QueueId, Revision, TenantId, WorkloadId};
use topsched_model::reservation::{Reservation, ReservationState};
use topsched_model::topology::{Domain, TopologyLevel};
use topsched_model::workload::Workload;

use super::Rest;
use crate::auth::{Operation, Principal};
use crate::convert::{ClusterStatus, TopologySummary, WorkloadPhase, WorkloadView};
use crate::errors::{ApiError, REQUEST_ID_HEADER};
use crate::pagination::PageRequest;
use crate::service::{
    AllocationFilters, BootstrapRequest, Caller, Fault, ReservationFilters, WorkloadFilters,
};
use crate::state::RequestId;
use crate::streams::{self, Event, EventStream, NoticeItem};

/// How often an idle stream is sent a comment, to keep it open.
pub const KEEP_ALIVE: Duration = Duration::from_secs(15);

/// The content type of the metrics: the Prometheus text format.
pub const METRICS_CONTENT_TYPE: &str = "text/plain; version=0.0.4";

/// The header a reconnecting stream names the last event it saw in.
pub const LAST_EVENT_ID: &str = "last-event-id";

// ---------------------------------------------------------------------
// The request's ID and span
// ---------------------------------------------------------------------

/// The outermost layer of the REST API: names the request, handles it
/// in a span, and sends the name back.
///
/// The request's ID is its `x-request-id` header, if the server accepts
/// it, and one of the server's own otherwise. The span is `http`, with
/// the method, the path, the request ID and, once the handler knows
/// them, the operation and the caller's subject.
pub async fn trace(State(api): State<Rest>, mut request: Request, next: Next) -> Response {
    let request_id = request
        .headers()
        .get(REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(RequestId::from_client)
        .unwrap_or_else(|| api.state.next_request_id());
    request.extensions_mut().insert(request_id.clone());
    let span = tracing::info_span!(
        "http",
        method = %request.method(),
        path = request.uri().path(),
        request_id = %request_id,
        operation = tracing::field::Empty,
        subject = tracing::field::Empty,
    );
    let started = Instant::now();
    let mut response = next.run(request).instrument(span.clone()).await;

    if response.status() == StatusCode::METHOD_NOT_ALLOWED {
        // The router's own answer, which has no body: given the body
        // every error has, with its `Allow` header kept.
        let allow = response.headers().get(http::header::ALLOW).cloned();
        response = (
            StatusCode::METHOD_NOT_ALLOWED,
            Json(Plain {
                code: "METHOD_NOT_ALLOWED",
                message: "the path does not take this method",
                request_id: request_id.as_str(),
            }),
        )
            .into_response();
        if let Some(allow) = allow {
            response.headers_mut().insert(http::header::ALLOW, allow);
        }
    }
    if let Ok(value) = HeaderValue::from_str(request_id.as_str()) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    span.in_scope(|| {
        tracing::debug!(
            status = response.status().as_u16(),
            elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            "answered"
        );
    });
    response
}

/// The body of an answer that is not an [`ApiError`].
#[derive(Serialize)]
struct Plain<'a> {
    code: &'static str,
    message: &'static str,
    request_id: &'a str,
}

// ---------------------------------------------------------------------
// One call
// ---------------------------------------------------------------------

/// Why a handler answers with an error.
pub(crate) enum Refused {
    /// The error, as [`ApiError::to_response`] writes it.
    Error(ApiError),
    /// The body is above the limit: 413.
    BodyTooLarge {
        /// The limit, in bytes.
        limit: usize,
    },
}

impl From<ApiError> for Refused {
    fn from(error: ApiError) -> Self {
        Self::Error(error)
    }
}

/// One call of an operation: who makes it, and the span it runs in.
pub(crate) struct Call {
    pub(crate) caller: Caller,
    span: Span,
}

/// What a call was sent: the head of the request and its body.
pub(crate) struct Input {
    parts: Parts,
    /// Behind a lock only so that the input can be shared between
    /// threads, which a body by itself cannot: it is taken once.
    body: Mutex<Option<Body>>,
    limit: usize,
}

impl Call {
    /// The call `request` makes of `operation`, and what it was sent.
    ///
    /// # Errors
    ///
    /// The answer to send instead: 401 if the request carries no
    /// principal, 403 if the principal's role is below the one the
    /// operation needs.
    pub(crate) fn begin(
        api: &Rest,
        request: Request,
        operation: Operation,
    ) -> Result<(Self, Input), Response> {
        let (parts, body) = request.into_parts();
        let request_id = parts
            .extensions
            .get::<RequestId>()
            .cloned()
            .unwrap_or_else(|| api.state.next_request_id());
        let span = Span::current();
        span.record("operation", tracing::field::debug(operation));
        let Some(principal) = parts.extensions.get::<Principal>().cloned() else {
            tracing::debug!("a call without a principal");
            return Err(ApiError::Unauthenticated.to_response(request_id.as_str()));
        };
        span.record("subject", principal.subject.as_str());
        let call = Self {
            caller: Caller::new(principal, request_id),
            span,
        };
        // Before anything of the request is looked at: who may not make
        // the call at all is not told what is wrong with it. The
        // service layer asks again, with the tenant concerned.
        if let Err(error) = call.caller.authorize_role(operation) {
            return Err(call.fail(&Refused::Error(error)));
        }
        let input = Input {
            parts,
            body: Mutex::new(Some(body)),
            limit: api.state.config.limits.max_request_bytes,
        };
        Ok((call, input))
    }

    fn rid(&self) -> &str {
        self.caller.rid()
    }

    /// The answer to a call that is refused, logged in its span.
    fn fail(&self, refused: &Refused) -> Response {
        let _in = self.span.enter();
        match refused {
            // Logged where it was made, with its cause.
            Refused::Error(ApiError::Internal { .. }) => {}
            Refused::Error(error) => {
                tracing::info!(code = error.code_name(), "refused: {error}");
            }
            Refused::BodyTooLarge { limit } => {
                tracing::info!(limit, "refused: the request body is too large");
            }
        }
        match refused {
            Refused::Error(error) => error.to_response(self.rid()),
            Refused::BodyTooLarge { limit } => {
                let error = ApiError::resource_exhausted(format!(
                    "the request body is larger than the {limit} bytes the server accepts"
                ));
                let mut response = error.to_response(self.rid());
                *response.status_mut() = StatusCode::PAYLOAD_TOO_LARGE;
                response
            }
        }
    }

    /// The answer of the call: what the handler made, or the answer to
    /// what it refused.
    pub(crate) fn finish(&self, result: Result<Response, Refused>) -> Response {
        result.unwrap_or_else(|refused| self.fail(&refused))
    }

    /// Calls the service layer on a blocking thread, in the call's
    /// span.
    async fn run<T, F>(&self, work: F) -> Result<T, ApiError>
    where
        T: Send + 'static,
        F: FnOnce(&Caller) -> Result<T, ApiError> + Send + 'static,
    {
        let (caller, span) = (self.caller.clone(), self.span.clone());
        tokio::task::spawn_blocking(move || {
            let _in = span.enter();
            work(&caller)
        })
        .await
        .unwrap_or_else(|error| Err(ApiError::internal(&error, self.rid())))
    }
}

/// `value` as a JSON answer with `status`.
fn json<T: Serialize>(status: StatusCode, value: &T) -> Response {
    (status, Json(value)).into_response()
}

// ---------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------

impl Input {
    /// The ID the path names: its `{id}` parameter, or its last
    /// segment where the route has none.
    async fn path_id(&mut self) -> String {
        match self.parts.extract::<Path<String>>().await {
            Ok(Path(id)) => id,
            Err(_) => self
                .parts
                .uri
                .path()
                .rsplit('/')
                .next()
                .unwrap_or_default()
                .to_owned(),
        }
    }

    /// The name ID the path names, reported at `path` if it is none.
    async fn name_id<T: FromStr<Err = ModelError>>(&mut self, path: &str) -> Result<T, ApiError> {
        let text = self.path_id().await;
        text.parse()
            .map_err(|error: ModelError| ApiError::invalid_argument(path, error.to_string()))
    }

    /// The parameters of the query.
    fn query(&self) -> Params {
        Params::parse(self.parts.uri.query())
    }

    /// The last event a reconnecting stream says it saw, if it says.
    fn last_event_id(&self) -> Result<Option<&str>, ApiError> {
        match self.parts.headers.get(LAST_EVENT_ID) {
            None => Ok(None),
            Some(value) => value
                .to_str()
                .map(|text| Some(text.trim()).filter(|text| !text.is_empty()))
                .map_err(|_| ApiError::invalid_argument("Last-Event-ID", "is not text")),
        }
    }

    /// The body, whole, if it is within the limit.
    async fn bytes(&mut self) -> Result<Bytes, Refused> {
        let limit = self.limit;
        let declared = self
            .parts
            .headers
            .get(http::header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|text| text.parse::<u64>().ok());
        if declared.is_some_and(|length| length > limit as u64) {
            return Err(Refused::BodyTooLarge { limit });
        }
        let taken = self
            .body
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let Some(body) = taken else {
            return Ok(Bytes::new());
        };
        let mut stream = body.into_data_stream();
        let mut whole = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| {
                ApiError::invalid_argument(
                    "",
                    format!("the request body could not be read: {error}"),
                )
            })?;
            if whole.len() + chunk.len() > limit {
                return Err(Refused::BodyTooLarge { limit });
            }
            whole.extend_from_slice(&chunk);
        }
        Ok(whole.into())
    }

    /// The body as JSON.
    async fn value(&mut self) -> Result<Value, Refused> {
        let bytes = self.bytes().await?;
        if bytes.iter().all(u8::is_ascii_whitespace) {
            return Err(ApiError::invalid_argument(
                "",
                "the request has no body; a JSON document is expected",
            )
            .into());
        }
        serde_json::from_slice(&bytes)
            .map_err(|error| ApiError::invalid_argument("", format!("not JSON: {error}")).into())
    }

    /// The body as a `T`. See the
    /// [module documentation](self#request-bodies).
    async fn json<T: DeserializeOwned>(&mut self) -> Result<T, Refused> {
        Ok(from_value(self.value().await?)?)
    }
}

/// `key` under the path `parent`.
fn joined(parent: String, key: &str) -> String {
    if parent.is_empty() {
        key.to_owned()
    } else {
        format!("{parent}.{key}")
    }
}

/// The one field of `node`, if it is an object of exactly one: how the
/// variant of an enum is written, `{ "variant": { ... } }`.
fn only_field(node: Option<&Value>) -> Option<(&String, &Value)> {
    match node {
        Some(Value::Object(fields)) if fields.len() == 1 => fields.iter().next(),
        _ => None,
    }
}

/// The path of a field `serde` did not know, as error bodies write
/// paths, and the part of `document` it leads to.
///
/// `serde` does not say which variant of an enum a field was found
/// in; the document does, and the path is read against it so that the
/// variant's name is in it: `withdraw.x`, not `x`.
fn ignored_path<'v>(
    path: &serde_ignored::Path<'_>,
    document: &'v Value,
) -> (String, Option<&'v Value>) {
    use serde_ignored::Path as P;
    match path {
        P::Root => (String::new(), Some(document)),
        P::Seq { parent, index } => {
            let (parent, node) = ignored_path(parent, document);
            (
                format!("{parent}[{index}]"),
                node.and_then(|node| node.get(index)),
            )
        }
        P::Map { parent, key } => {
            let (parent, node) = ignored_path(parent, document);
            match (node.and_then(|node| node.get(key)), only_field(node)) {
                (Some(found), _) => (joined(parent, key), Some(found)),
                // Not here, but in the one variant that is.
                (None, Some((variant, inner))) if inner.get(key).is_some() => {
                    (joined(joined(parent, variant), key), inner.get(key))
                }
                (None, _) => (joined(parent, key), None),
            }
        }
        P::NewtypeVariant { parent } => {
            let (parent, node) = ignored_path(parent, document);
            match only_field(node) {
                Some((variant, inner)) => (joined(parent, variant), Some(inner)),
                None => (parent, node),
            }
        }
        P::Some { parent } | P::NewtypeStruct { parent } => ignored_path(parent, document),
    }
}

/// `value` as a `T`: as the type's own `serde` reads it, with unknown
/// fields refused and whatever is wrong reported at its field.
///
/// The path is as exact as `serde` allows. Inside a type whose kind is
/// one of its own fields, such as a fault or a topology spec, `serde`
/// reads the document twice and loses its place: the path then stops
/// at that type, and the message names the field.
///
/// # Errors
///
/// [`ApiError::InvalidArgument`] at the path of the field at fault.
pub fn from_value<T: DeserializeOwned>(value: Value) -> Result<T, ApiError> {
    let mut unknown: Option<String> = None;
    let mut track = serde_path_to_error::Track::new();
    let tracked = serde_path_to_error::Deserializer::new(&value, &mut track);
    let read: Result<T, serde_json::Error> = serde_ignored::deserialize(tracked, |path| {
        // The first is the one reported.
        unknown.get_or_insert_with(|| ignored_path(&path, &value).0);
    });
    match read {
        Err(error) => {
            let path = track.path().to_string();
            let path = if path == "." { String::new() } else { path };
            Err(ApiError::invalid_argument(path, error.to_string()))
        }
        Ok(_) if unknown.is_some() => Err(ApiError::invalid_argument(
            unknown.unwrap_or_default(),
            "unknown field",
        )),
        Ok(read) => Ok(read),
    }
}

/// `text` as a `T` whose `serde` reads it from a string: an enum that
/// carries nothing, by its name.
fn named<T: DeserializeOwned>(text: &str, path: &str) -> Result<T, ApiError> {
    T::deserialize(StrDeserializer::<serde::de::value::Error>::new(text))
        .map_err(|error| ApiError::invalid_argument(path, error.to_string()))
}

/// The parameters of a query. Each is taken out by the handler that
/// knows it; [`finish`](Self::finish) refuses what is left.
pub(crate) struct Params {
    pairs: Vec<(String, String)>,
}

impl Params {
    fn parse(query: Option<&str>) -> Self {
        Self {
            pairs: form_urlencoded::parse(query.unwrap_or_default().as_bytes())
                .into_owned()
                .collect(),
        }
    }

    /// Every value of `name` that is not empty, in order; a value with
    /// commas is several.
    fn list(&mut self, name: &str) -> Vec<String> {
        let mut values = Vec::new();
        self.pairs.retain(|(key, value)| {
            if key != name {
                return true;
            }
            values.extend(
                value
                    .split(',')
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .map(str::to_owned),
            );
            false
        });
        values
    }

    /// The one value of `name`, if it is given and not empty.
    fn one(&mut self, name: &str) -> Result<Option<String>, ApiError> {
        let mut values = Vec::new();
        self.pairs.retain(|(key, value)| {
            if key != name {
                return true;
            }
            if !value.is_empty() {
                values.push(value.clone());
            }
            false
        });
        if values.len() > 1 {
            return Err(ApiError::invalid_argument(name, "given more than once"));
        }
        Ok(values.pop())
    }

    /// The value of `name` as a `T`.
    fn parsed<T: FromStr>(&mut self, name: &str) -> Result<Option<T>, ApiError>
    where
        T::Err: fmt::Display,
    {
        self.one(name)?
            .map(|text| {
                text.parse()
                    .map_err(|error: T::Err| ApiError::invalid_argument(name, error.to_string()))
            })
            .transpose()
    }

    /// The values of `name` as the `T`s of those names, each once.
    fn named_list<T: DeserializeOwned + PartialEq>(
        &mut self,
        name: &str,
    ) -> Result<Vec<T>, ApiError> {
        let mut values = Vec::new();
        for text in self.list(name) {
            let value: T = named(&text, name)?;
            if values.contains(&value) {
                return Err(ApiError::invalid_argument(
                    name,
                    format!("{text} is given more than once"),
                ));
            }
            values.push(value);
        }
        Ok(values)
    }

    /// Which page the query asks for.
    fn page(&mut self) -> Result<PageRequest, ApiError> {
        Ok(PageRequest {
            page_size: self.parsed::<u32>("page_size")?.unwrap_or(0),
            token: self.one("page_token")?,
        })
    }

    /// Refuses a parameter no handler took.
    fn finish(self) -> Result<(), ApiError> {
        match self.pairs.into_iter().next() {
            Some((name, _)) => Err(ApiError::invalid_argument(name, "unknown query parameter")),
            None => Ok(()),
        }
    }
}

// ---------------------------------------------------------------------
// The answers
// ---------------------------------------------------------------------

/// The answer to a submission.
#[derive(Serialize)]
struct Submitted {
    workload_id: WorkloadId,
    revision: Revision,
}

/// The answer to a write that says only where the store then stood.
#[derive(Serialize)]
struct Written {
    revision: Revision,
}

/// The answer to a request that was taken and has nothing to say.
#[derive(Serialize)]
struct Accepted {}

/// One page of workloads.
#[derive(Serialize)]
struct WorkloadList {
    workloads: Vec<WorkloadView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_page_token: Option<String>,
}

/// One page of domains, and the topology at a glance.
#[derive(Serialize)]
struct TopologyPage {
    summary: TopologySummary,
    domains: Vec<Domain>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_page_token: Option<String>,
}

/// The topology's spec, as stored.
#[derive(Serialize)]
struct StoredTopology {
    spec: TopologySpec,
}

/// One page of allocations.
#[derive(Serialize)]
struct AllocationList {
    allocations: Vec<Allocation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_page_token: Option<String>,
}

/// One page of reservations.
#[derive(Serialize)]
struct ReservationList {
    reservations: Vec<Reservation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_page_token: Option<String>,
}

/// The answer to a bootstrap.
#[derive(Serialize)]
struct Bootstrapped {
    revision: Revision,
    changed: bool,
}

/// The answer to a fault.
#[derive(Serialize)]
struct Injected {
    applied: Vec<HealthRecord>,
    revision: Revision,
}

/// The answer to a request for a cycle.
#[derive(Serialize)]
struct Triggered {
    accepted: bool,
}

/// The body of a resize.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Resize {
    replicas: u32,
}

/// The body of a policy to write.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyWrite {
    name: String,
    version: u32,
    #[serde(default)]
    policy_toml: String,
    #[serde(default)]
    expected_revision: Option<Revision>,
}

/// A probe's answer.
#[derive(Serialize)]
struct Probe {
    status: &'static str,
}

/// Declares a handler: begins the call of `$op`, runs the body, which
/// may use `?` on an [`ApiError`], and finishes the call with what it
/// made.
macro_rules! handler {
    ($(#[$doc:meta])* $name:ident, $op:expr, |$api:ident, $call:ident, $input:ident| $body:block) => {
        $(#[$doc])*
        pub async fn $name(State($api): State<Rest>, request: Request) -> Response {
            #[allow(unused_mut)]
            let ($call, mut $input) = match Call::begin(&$api, request, $op) {
                Ok(begun) => begun,
                Err(refused) => return refused,
            };
            let result: Result<Response, Refused> = async { $body }.await;
            $call.finish(result)
        }
    };
}

// ---------------------------------------------------------------------
// The scheduler
// ---------------------------------------------------------------------

/// The workload a body holds, taken in as of now: the server's clock
/// says when it was submitted, whatever the body says or leaves out.
async fn workload_of(api: &Rest, input: &mut Input) -> Result<Workload, Refused> {
    let mut value = input.value().await?;
    if let Value::Object(fields) = &mut value {
        let now = serde_json::to_value(api.state.now()).unwrap_or(Value::Null);
        fields.insert("submitted_at".to_owned(), now);
    }
    Ok(from_value(value)?)
}

handler!(
    /// `POST /v1/workloads`
    submit_workload,
    Operation::SubmitWorkload,
    |api, call, input| {
        let workload = workload_of(&api, &mut input).await?;
        let service = api.services.workloads.clone();
        let (workload_id, revision) = call
            .run(move |caller| service.submit(caller, workload))
            .await?;
        Ok(json(
            StatusCode::CREATED,
            &Submitted {
                workload_id,
                revision,
            },
        ))
    }
);

handler!(
    /// `GET /v1/workloads`
    list_workloads,
    Operation::ListWorkloads,
    |api, call, input| {
        let mut query = input.query();
        let filters = WorkloadFilters {
            queue: query.parsed::<QueueId>("queue")?,
            tenant: query.parsed::<TenantId>("tenant")?,
            phases: query
                .named_list::<WorkloadPhase>("phase")?
                .into_iter()
                .collect(),
        };
        let page = query.page()?;
        query.finish()?;
        let service = api.services.workloads.clone();
        let list = call
            .run(move |caller| {
                let page = service.list(caller, &filters, &page)?;
                Ok(WorkloadList {
                    workloads: page
                        .items
                        .iter()
                        .map(|(record, revision)| service.view_of(record, *revision))
                        .collect(),
                    next_page_token: page.next_token,
                })
            })
            .await?;
        Ok(json(StatusCode::OK, &list))
    }
);

handler!(
    /// `GET /v1/workloads/{id}`
    get_workload,
    Operation::GetWorkload,
    |api, call, input| {
        let id: WorkloadId = input.name_id("workload_id").await?;
        input.query().finish()?;
        let service = api.services.workloads.clone();
        let view = call
            .run(move |caller| {
                let (record, revision) = service.get(caller, &id)?;
                Ok(service.view_of(&record, revision))
            })
            .await?;
        Ok(json(StatusCode::OK, &view))
    }
);

handler!(
    /// `DELETE /v1/workloads/{id}`
    withdraw_workload,
    Operation::WithdrawWorkload,
    |api, call, input| {
        let id: WorkloadId = input.name_id("workload_id").await?;
        input.query().finish()?;
        let service = api.services.workloads.clone();
        call.run(move |caller| service.withdraw(caller, &id))
            .await?;
        Ok(json(StatusCode::ACCEPTED, &Accepted {}))
    }
);

handler!(
    /// `POST /v1/workloads/{id}/resize`
    resize_workload,
    Operation::ResizeWorkload,
    |api, call, input| {
        let id: WorkloadId = input.name_id("workload_id").await?;
        let Resize { replicas } = input.json().await?;
        let service = api.services.workloads.clone();
        let revision = call
            .run(move |caller| service.resize(caller, &id, replicas))
            .await?;
        Ok(json(StatusCode::ACCEPTED, &Written { revision }))
    }
);

handler!(
    /// `POST /v1/workloads/preview`
    preview_placement,
    Operation::PreviewPlacement,
    |api, call, input| {
        let workload = workload_of(&api, &mut input).await?;
        // The preview takes itself to a blocking thread.
        let preview = api
            .services
            .workloads
            .preview(&call.caller, workload)
            .instrument(call.span.clone())
            .await?;
        Ok(json(StatusCode::OK, &preview))
    }
);

handler!(
    /// `GET /v1/workloads/{id}/explain`
    explain,
    Operation::Explain,
    |api, call, input| {
        let id: WorkloadId = input.name_id("workload_id").await?;
        input.query().finish()?;
        let service = api.services.workloads.clone();
        let decision = call
            .run(move |caller| {
                service
                    .explain(caller, &id)?
                    .ok_or_else(|| ApiError::not_found("decision about workload", &id))
            })
            .await?;
        Ok(json(StatusCode::OK, &decision))
    }
);

handler!(
    /// `GET /v1/queues/{id}/status`
    queue_status,
    Operation::GetQueueStatus,
    |api, call, input| {
        let id: QueueId = input.name_id("queue_id").await?;
        input.query().finish()?;
        let service = api.services.cluster.clone();
        let status = call
            .run(move |caller| service.queue_status(caller, &id))
            .await?;
        Ok(json(StatusCode::OK, &status))
    }
);

handler!(
    /// `GET /v1/cluster/status`
    cluster_status,
    Operation::GetClusterStatus,
    |api, call, input| {
        input.query().finish()?;
        let service = api.services.cluster.clone();
        let status = call
            .run(move |caller| {
                let (status, summary, free) = service.cluster_status(caller)?;
                Ok(ClusterStatus::of(&status, summary, free))
            })
            .await?;
        Ok(json(StatusCode::OK, &status))
    }
);

// ---------------------------------------------------------------------
// The streams
// ---------------------------------------------------------------------

/// The data of the last event of a stream the server ended.
#[derive(Serialize)]
struct StreamEnd<'a> {
    code: &'static str,
    message: String,
    resume_cycle: u64,
    request_id: &'a str,
}

/// A notice as the data of an event.
#[derive(Serialize)]
struct NoticeData<'a> {
    cycle: u64,
    seq: u32,
    index: u32,
    notice: &'a Notice,
}

fn event_of<T: Serialize>(id: String, name: &'static str, data: &T) -> SseEvent {
    let event = SseEvent::default().id(id).event(name);
    match serde_json::to_string(data) {
        Ok(data) => event.data(data),
        Err(error) => {
            tracing::error!(%error, "an event could not be written as JSON");
            event.data("null")
        }
    }
}

fn notice_event(event: &Event<NoticeItem>) -> SseEvent {
    let (id, notice) = &event.item;
    event_of(
        id.to_string(),
        "notice",
        &NoticeData {
            cycle: id.cycle,
            seq: id.seq,
            index: id.index,
            notice,
        },
    )
}

fn decision_event(event: &Event<DecisionRecord>) -> SseEvent {
    event_of(event.item.cycle.to_string(), "decision", &event.item)
}

/// `stream` as Server-Sent Events: each event as `encode` writes it, a
/// comment every [`KEEP_ALIVE`], and one last `error` event if the
/// server ends the stream.
fn sse<T, F>(call: &Call, stream: EventStream<T>, encode: F) -> Response
where
    T: Send + Sync + 'static,
    F: Fn(&Event<T>) -> SseEvent + Send + 'static,
{
    let context = (call.span.clone(), call.caller.request_id.clone());
    let events =
        futures_util::stream::unfold(Some((stream, encode, context)), |state| async move {
            let (mut stream, encode, context) = state?;
            match stream.next().await? {
                Ok(event) => Some((
                    Ok::<_, Infallible>(encode(&event)),
                    Some((stream, encode, context)),
                )),
                Err(error) => {
                    let (span, request_id) = &context;
                    let resume_cycle = stream.resume_cycle();
                    span.in_scope(|| {
                        tracing::info!(
                            code = error.code_name(),
                            resume_cycle,
                            "the stream was ended: {error}"
                        );
                    });
                    let end = StreamEnd {
                        code: error.code_name(),
                        message: error.message(),
                        resume_cycle,
                        request_id: request_id.as_str(),
                    };
                    let last = match serde_json::to_string(&end) {
                        Ok(data) => SseEvent::default().event("error").data(data),
                        Err(_) => SseEvent::default().event("error").data("{}"),
                    };
                    // And then the end.
                    Some((Ok(last), None))
                }
            }
        });
    let mut response = Sse::new(events)
        .keep_alive(KeepAlive::new().interval(KEEP_ALIVE).text("keep-alive"))
        .into_response();
    // Proxies that buffer a response would hold the events back.
    response.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    response
}

/// The notice ID a `Last-Event-ID` header holds: `cycle.seq.index`.
fn notice_id(text: &str) -> Result<NoticeId, ApiError> {
    let bad = || {
        ApiError::invalid_argument(
            "Last-Event-ID",
            "not the ID of a notice: `cycle.seq.index`, three numbers",
        )
    };
    let mut parts = text.split('.');
    let (Some(cycle), Some(seq), Some(index), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(bad());
    };
    Ok(NoticeId {
        cycle: cycle.parse().map_err(|_| bad())?,
        seq: seq.parse().map_err(|_| bad())?,
        index: index.parse().map_err(|_| bad())?,
    })
}

handler!(
    /// `GET /v1/notices/stream`
    watch_notices,
    Operation::WatchNotices,
    |api, call, input| {
        let mut query = input.query();
        let from_cycle = query.parsed::<u64>("from_cycle")?;
        query.finish()?;
        let last = input.last_event_id()?.map(notice_id).transpose()?;
        // A client that reconnects goes on after the last it saw.
        let from_cycle = last.map_or(from_cycle, |id| Some(id.cycle));
        let stream = streams::watch_notices(&api.state, &call.caller, from_cycle)?;
        let stream = match last {
            Some(last) => stream.only(move |(id, _)| *id > last),
            None => stream,
        };
        Ok(sse(&call, stream, notice_event))
    }
);

handler!(
    /// `GET /v1/decisions/stream`
    watch_decisions,
    Operation::WatchDecisions,
    |api, call, input| {
        let mut query = input.query();
        let workload = query.parsed::<WorkloadId>("workload")?;
        let from_cycle = query.parsed::<u64>("from_cycle")?;
        query.finish()?;
        let last = input
            .last_event_id()?
            .map(|text| {
                text.parse::<u64>().map_err(|_| {
                    ApiError::invalid_argument(
                        "Last-Event-ID",
                        "not the ID of a decision: the number of its cycle",
                    )
                })
            })
            .transpose()?;
        let stream =
            streams::watch_decisions(&api.state, &call.caller, workload, last.or(from_cycle))?;
        Ok(sse(&call, stream, decision_event))
    }
);

// ---------------------------------------------------------------------
// The administrator
// ---------------------------------------------------------------------

handler!(
    /// `POST /v1/admin/bootstrap`
    bootstrap,
    Operation::Bootstrap,
    |api, call, input| {
        let request: BootstrapRequest = input.json().await?;
        let service = api.services.admin.clone();
        let (revision, changed) = call
            .run(move |caller| service.bootstrap(caller, request))
            .await?;
        Ok(json(StatusCode::OK, &Bootstrapped { revision, changed }))
    }
);

handler!(
    /// `GET /v1/admin/topology`
    topology,
    Operation::GetTopology,
    |api, call, input| {
        let mut query = input.query();
        let level = query
            .one("level")?
            .map(|text| named::<TopologyLevel>(&text, "level"))
            .transpose()?;
        let page = query.page()?;
        query.finish()?;
        let service = api.services.cluster.clone();
        let (summary, page) = call
            .run(move |caller| service.topology(caller, level, &page))
            .await?;
        Ok(json(
            StatusCode::OK,
            &TopologyPage {
                summary,
                domains: page.items,
                next_page_token: page.next_token,
            },
        ))
    }
);

handler!(
    /// `GET /v1/admin/topology/spec`
    topology_spec,
    Operation::GetTopologySpec,
    |api, call, input| {
        input.query().finish()?;
        let service = api.services.cluster.clone();
        let spec = call
            .run(move |caller| service.topology_spec(caller))
            .await?;
        Ok(json(StatusCode::OK, &StoredTopology { spec }))
    }
);

handler!(
    /// `GET /v1/admin/domains/{id}`
    domain,
    Operation::GetDomain,
    |api, call, input| {
        let text = input.path_id().await;
        let id = text
            .parse::<u32>()
            .map(DomainId::new)
            .map_err(|error| ApiError::invalid_argument("domain_id", error.to_string()))?;
        input.query().finish()?;
        let service = api.services.cluster.clone();
        let detail = call.run(move |caller| service.domain(caller, id)).await?;
        Ok(json(StatusCode::OK, &detail))
    }
);

handler!(
    /// `GET /v1/admin/allocations`
    allocations,
    Operation::ListAllocations,
    |api, call, input| {
        let mut query = input.query();
        let filters = AllocationFilters {
            states: query.named_list::<AllocationState>("state")?,
            workload: query.parsed::<WorkloadId>("workload")?,
        };
        let page = query.page()?;
        query.finish()?;
        let service = api.services.cluster.clone();
        let page = call
            .run(move |caller| service.allocations(caller, &filters, &page))
            .await?;
        Ok(json(
            StatusCode::OK,
            &AllocationList {
                allocations: page.items,
                next_page_token: page.next_token,
            },
        ))
    }
);

handler!(
    /// `GET /v1/admin/reservations`
    reservations,
    Operation::ListReservations,
    |api, call, input| {
        let mut query = input.query();
        let filters = ReservationFilters {
            states: query.named_list::<ReservationState>("state")?,
            workload: query.parsed::<WorkloadId>("workload")?,
        };
        let page = query.page()?;
        query.finish()?;
        let service = api.services.cluster.clone();
        let page = call
            .run(move |caller| service.reservations(caller, &filters, &page))
            .await?;
        Ok(json(
            StatusCode::OK,
            &ReservationList {
                reservations: page.items,
                next_page_token: page.next_token,
            },
        ))
    }
);

handler!(
    /// `POST /v1/admin/signals`
    push_signal,
    Operation::PushSignal,
    |api, call, input| {
        let signal: Signal = input.json().await?;
        let service = api.services.admin.clone();
        call.run(move |caller| service.push_signal(caller, signal))
            .await?;
        Ok(json(StatusCode::ACCEPTED, &Accepted {}))
    }
);

handler!(
    /// `PUT /v1/admin/health`
    set_health,
    Operation::SetHealth,
    |api, call, input| {
        let record: HealthRecord = input.json().await?;
        let service = api.services.admin.clone();
        let revision = call
            .run(move |caller| service.set_health(caller, record))
            .await?;
        Ok(json(StatusCode::OK, &Written { revision }))
    }
);

handler!(
    /// `POST /v1/admin/faults`
    inject_fault,
    Operation::InjectFault,
    |api, call, input| {
        let fault: Fault = input.json().await?;
        let service = api.services.admin.clone();
        let (applied, revision) = call
            .run(move |caller| service.inject_fault(caller, fault))
            .await?;
        Ok(json(StatusCode::OK, &Injected { applied, revision }))
    }
);

handler!(
    /// `POST /v1/admin/cycles`
    trigger_cycle,
    Operation::TriggerCycle,
    |api, call, input| {
        input.query().finish()?;
        let service = api.services.admin.clone();
        let accepted = call
            .run(move |caller| service.trigger_cycle(caller))
            .await?;
        Ok(json(StatusCode::ACCEPTED, &Triggered { accepted }))
    }
);

handler!(
    /// `GET /v1/admin/policy`
    get_policy,
    Operation::GetPolicy,
    |api, call, input| {
        input.query().finish()?;
        let service = api.services.admin.clone();
        let policy = call.run(move |caller| service.get_policy(caller)).await?;
        Ok(json(StatusCode::OK, &policy))
    }
);

handler!(
    /// `PUT /v1/admin/policy`
    set_policy,
    Operation::SetPolicy,
    |api, call, input| {
        let write: PolicyWrite = input.json().await?;
        let service = api.services.admin.clone();
        let revision = call
            .run(move |caller| {
                service.set_policy(
                    caller,
                    &write.name,
                    write.version,
                    &write.policy_toml,
                    write.expected_revision,
                )
            })
            .await?;
        Ok(json(StatusCode::OK, &Written { revision }))
    }
);

// ---------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------

handler!(
    /// `GET {metrics_path}`: the engine's metrics, as Prometheus reads
    /// them.
    metrics,
    Operation::Metrics,
    |api, call, input| {
        input.query().finish()?;
        let service = api.services.admin.clone();
        let text = call.run(move |caller| service.scrape(caller)).await?;
        Ok((
            [(CONTENT_TYPE, HeaderValue::from_static(METRICS_CONTENT_TYPE))],
            text,
        )
            .into_response())
    }
);

/// `GET /healthz`: the process answers.
pub async fn healthz() -> Response {
    json(StatusCode::OK, &Probe { status: "ok" })
}

/// `GET /readyz`: 200 while the server takes requests, and 503 once it
/// drains or its engine stops.
pub async fn readyz(State(api): State<Rest>, request: Request) -> Response {
    let state = &api.state;
    if state.lifecycle.is_draining() || state.engine.stopping().is_triggered() {
        let request_id = request
            .extensions()
            .get::<RequestId>()
            .map_or("", RequestId::as_str);
        return ApiError::unavailable("the server is shutting down").to_response(request_id);
    }
    json(StatusCode::OK, &Probe { status: "ready" })
}

/// Any path that is no route: 404.
pub async fn no_such_route(request: Request) -> Response {
    let request_id = request
        .extensions()
        .get::<RequestId>()
        .map_or("", RequestId::as_str);
    ApiError::not_found("route", request.uri().path()).to_response(request_id)
}
