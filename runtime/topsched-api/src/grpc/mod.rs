//! The gRPC transport: the two services of `topsched.v1`, the health
//! service and reflection, behind authentication and the request
//! limits.
//!
//! [`router`] puts them together:
//!
//! | Service | What it is |
//! | --- | --- |
//! | `topsched.v1.SchedulerService` | [`SchedulerApi`] |
//! | `topsched.v1.AdminService` | [`AdminApi`] |
//! | `grpc.health.v1.Health` | Both services, and the server as a whole, `SERVING` until the engine starts to stop, and `NOT_SERVING` from then. |
//! | `grpc.reflection.v1.ServerReflection`, and `v1alpha` | The schema of all of the above, if `reflection` is on. |
//!
//! # What every request passes
//!
//! 1. **[`AuthLayer`](crate::AuthLayer).** A request without a valid
//!    token is answered `UNAUTHENTICATED`; the health service alone
//!    answers without one. Reflection needs a token, of any role.
//! 2. **The limits.** More than `limits.max_concurrent_requests` at
//!    once, and the request is answered `RESOURCE_EXHAUSTED` instead of
//!    waiting. One that has no answer after `limits.request_timeout_ms`
//!    is answered `UNAVAILABLE`; what it asked for may or may not have
//!    been done. Both count a request until its response begins, so a
//!    stream is neither timed out nor counted once it is open.
//! 3. **The handler**, which reads the caller, converts the request,
//!    calls the service layer and converts what it returns. A message
//!    above `limits.max_request_bytes` is refused by the codec.
//!
//! # What every handler does
//!
//! * The caller is the [`Principal`] the layer left in the request's
//!   extensions; without one the answer is `UNAUTHENTICATED`. A caller
//!   whose role is below the one the RPC needs is answered
//!   `PERMISSION_DENIED` before the request is looked at.
//! * The request becomes core types by `topsched-proto`'s conversions;
//!   what does not convert is `INVALID_ARGUMENT` at the field's path.
//! * The service layer answers synchronously and may read the store, so
//!   it is called on a blocking thread.
//! * Every error is an [`ApiError`], sent as
//!   [`ApiError::to_status`] makes it.
//! * The call runs in a `tracing` span named `rpc`, with the service,
//!   the RPC, the caller's subject and the request ID, which is also
//!   sent back as `x-request-id`.

use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Body;
use futures_util::FutureExt;
use http::{Request, Response};
use tokio::sync::Semaphore;
use tonic::metadata::MetadataValue;
use tonic::service::Routes;
use tonic::Status;
use tonic_health::ServingStatus;
use tower_layer::Layer;
use tower_service::Service;
use tracing::Span;

use topsched_model::error::ModelError;
use topsched_proto::v1::admin_service_server::AdminServiceServer;
use topsched_proto::v1::scheduler_service_server::SchedulerServiceServer;
use topsched_proto::{v1, ConvertError, ConvertResult, FILE_DESCRIPTOR_SET};

use crate::auth::{Operation, Principal, Transport};
use crate::errors::{ApiError, REQUEST_ID_HEADER};
use crate::pagination::{Page, PageRequest, PAGE_SIZE_PATH, TOKEN_PATH};
use crate::service::Caller;
use crate::state::{ApiState, RequestId};

pub mod admin;
pub mod explain;
pub mod scheduler;

pub use self::admin::AdminApi;
pub use self::scheduler::SchedulerApi;

/// The full names of the two services, as the health service knows
/// them.
pub const SERVICES: [&str; 2] = ["topsched.v1.SchedulerService", "topsched.v1.AdminService"];

/// The paths of the health service: answered without a token.
const HEALTH_PATHS: [&str; 2] = [
    "/grpc.health.v1.Health/Check",
    "/grpc.health.v1.Health/Watch",
];

// ---------------------------------------------------------------------
// The router
// ---------------------------------------------------------------------

/// The gRPC services of the API over `state`, ready to be served. See
/// the [module documentation](self).
///
/// Spawns the task that turns the health service to `NOT_SERVING` when
/// the engine starts to stop.
///
/// # Panics
///
/// Outside a tokio runtime.
#[must_use]
pub fn router(state: ApiState) -> Routes {
    let limits = state.config.limits;
    let scheduler = SchedulerServiceServer::new(SchedulerApi::new(state.clone()))
        .max_decoding_message_size(limits.max_request_bytes);
    let admin = AdminServiceServer::new(AdminApi::new(state.clone()))
        .max_decoding_message_size(limits.max_request_bytes);

    // Health. The engine a handle is of has loaded its mirror: the
    // services serve from the start.
    let (reporter, health) = tonic_health::server::health_reporter();
    let names: Vec<&'static str> = std::iter::once("").chain(SERVICES).collect();
    let serving = {
        let (reporter, names) = (reporter.clone(), names.clone());
        async move {
            for name in names {
                reporter
                    .set_service_status(name, ServingStatus::Serving)
                    .await;
            }
        }
    };
    // Nobody else holds the reporter yet, so this does not wait.
    let mut serving = Box::pin(serving);
    if serving.as_mut().now_or_never().is_none() {
        tokio::spawn(serving);
    }
    let stopping = state.engine.stopping();
    tokio::spawn(async move {
        stopping.wait().await;
        for name in names {
            reporter
                .set_service_status(name, ServingStatus::NotServing)
                .await;
        }
    });

    let mut routes = Routes::new(scheduler)
        .add_service(admin)
        .add_service(health);
    if state.config.reflection {
        let builder = || {
            tonic_reflection::server::Builder::configure()
                .register_encoded_file_descriptor_set(FILE_DESCRIPTOR_SET)
                .register_encoded_file_descriptor_set(tonic_health::pb::FILE_DESCRIPTOR_SET)
        };
        match (builder().build_v1(), builder().build_v1alpha()) {
            (Ok(v1), Ok(v1alpha)) => routes = routes.add_service(v1).add_service(v1alpha),
            (Err(error), _) | (_, Err(error)) => {
                tracing::error!(%error, "the schema cannot be served for reflection; it is off");
            }
        }
    }

    let mut auth = state.auth_layer(Transport::Grpc);
    for path in HEALTH_PATHS {
        auth = auth.allow_anonymous(path);
    }
    let limit = LimitLayer::new(
        limits.max_concurrent_requests,
        Duration::from_millis(limits.request_timeout_ms),
    );
    // The layer added last is the one a request meets first.
    Routes::from(routes.into_axum_router().layer(limit).layer(auth)).prepare()
}

// ---------------------------------------------------------------------
// The limits
// ---------------------------------------------------------------------

/// Holds the requests of a transport to a number at once and to a time
/// each. See the [module documentation](self#what-every-request-passes).
#[derive(Clone, Debug)]
pub struct LimitLayer {
    permits: Arc<Semaphore>,
    max: usize,
    timeout: Duration,
}

impl LimitLayer {
    /// A layer that lets `max_concurrent` requests in at once and gives
    /// each `timeout` to begin its response.
    #[must_use]
    pub fn new(max_concurrent: usize, timeout: Duration) -> Self {
        let max = max_concurrent.clamp(1, Semaphore::MAX_PERMITS);
        Self {
            permits: Arc::new(Semaphore::new(max)),
            max,
            timeout,
        }
    }
}

impl<S> Layer<S> for LimitLayer {
    type Service = LimitService<S>;

    fn layer(&self, inner: S) -> LimitService<S> {
        LimitService {
            inner,
            layer: self.clone(),
        }
    }
}

/// A service behind a [`LimitLayer`].
#[derive(Clone, Debug)]
pub struct LimitService<S> {
    inner: S,
    layer: LimitLayer,
}

/// `error` as the response of a gRPC call that never reached its
/// handler.
fn refusal(error: &ApiError, request_id: Option<&RequestId>) -> Response<Body> {
    let mut response = error.to_status().into_http::<Body>();
    if let Some(value) = request_id.and_then(|id| http::HeaderValue::from_str(id.as_str()).ok()) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    response
}

impl<S> Service<Request<Body>> for LimitService<S>
where
    S: Service<Request<Body>, Response = Response<Body>, Error = Infallible> + Clone,
    S::Future: Send + 'static,
{
    type Response = Response<Body>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Response<Body>, Infallible>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request<Body>) -> Self::Future {
        let request_id = request.extensions().get::<RequestId>().cloned();
        let Ok(permit) = Arc::clone(&self.layer.permits).try_acquire_owned() else {
            let error = ApiError::resource_exhausted(format!(
                "the server is at its limit of {} concurrent requests; retry",
                self.layer.max
            ));
            tracing::warn!(path = request.uri().path(), "{error}");
            return Box::pin(std::future::ready(Ok(refusal(&error, request_id.as_ref()))));
        };
        // The clone that was polled ready is the one to call.
        let clone = self.inner.clone();
        let mut inner = std::mem::replace(&mut self.inner, clone);
        let timeout = self.layer.timeout;
        let path = request.uri().path().to_owned();
        let response = inner.call(request);
        Box::pin(async move {
            let _permit = permit;
            match tokio::time::timeout(timeout, response).await {
                Ok(response) => response,
                Err(_) => {
                    let error = ApiError::unavailable(format!(
                        "the request was not answered within {} ms; it may or may not have \
                         been carried out",
                        timeout.as_millis()
                    ));
                    tracing::warn!(path, "{error}");
                    Ok(refusal(&error, request_id.as_ref()))
                }
            }
        })
    }
}

// ---------------------------------------------------------------------
// What the handlers share
// ---------------------------------------------------------------------

/// One call of an RPC: who makes it, and the span it runs in.
pub(crate) struct Call {
    pub(crate) caller: Caller,
    pub(crate) span: Span,
}

impl Call {
    /// The call `request` makes of `operation`: the caller the
    /// [`AuthLayer`](crate::AuthLayer) found, and a span for it.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` if the request carries no principal, and
    /// `PERMISSION_DENIED` if the principal's role is below the one the
    /// operation needs.
    pub(crate) fn begin<T>(
        state: &ApiState,
        request: &tonic::Request<T>,
        operation: Operation,
    ) -> Result<Self, Status> {
        let request_id = request
            .extensions()
            .get::<RequestId>()
            .cloned()
            .unwrap_or_else(|| state.next_request_id());
        let (service, rpc) = operation.rpc().unwrap_or(("", "unknown"));
        let Some(principal) = request.extensions().get::<Principal>().cloned() else {
            tracing::debug!(rpc, %request_id, "a call without a principal");
            return Err(with_request_id(
                ApiError::Unauthenticated.to_status(),
                request_id.as_str(),
            ));
        };
        let span = tracing::info_span!(
            "rpc",
            service,
            rpc,
            subject = %principal.subject,
            request_id = %request_id,
        );
        let call = Self {
            caller: Caller::new(principal, request_id),
            span,
        };
        // Before anything of the request is looked at: who may not
        // make the call at all is not told what is wrong with it. The
        // service layer asks again, with the tenant concerned.
        call.check(call.caller.authorize_role(operation))?;
        Ok(call)
    }

    pub(crate) fn rid(&self) -> &str {
        self.caller.rid()
    }

    /// `error` as the status the call ends with, logged in its span.
    pub(crate) fn fail(&self, error: &ApiError) -> Status {
        let _in = self.span.enter();
        match error {
            // Logged where it was made, with its cause.
            ApiError::Internal { .. } => {}
            other => tracing::info!(code = other.code_name(), "refused: {other}"),
        }
        with_request_id(error.to_status(), self.rid())
    }

    /// What a conversion of the request gave, or the status of what it
    /// refused.
    pub(crate) fn convert<T>(&self, converted: ConvertResult<T>) -> Result<T, Status> {
        converted.map_err(|error| self.fail(&ApiError::from_convert(error, self.rid())))
    }

    /// What the service layer gave, or the status of its error.
    pub(crate) fn check<T>(&self, result: Result<T, ApiError>) -> Result<T, Status> {
        result.map_err(|error| self.fail(&error))
    }

    /// Calls the service layer on a blocking thread, in the call's
    /// span.
    pub(crate) async fn run<T, F>(&self, work: F) -> Result<T, Status>
    where
        T: Send + 'static,
        F: FnOnce(&Caller) -> Result<T, ApiError> + Send + 'static,
    {
        let (caller, span) = (self.caller.clone(), self.span.clone());
        let result = tokio::task::spawn_blocking(move || {
            let _in = span.enter();
            work(&caller)
        })
        .await
        .unwrap_or_else(|error| Err(ApiError::internal(&error, self.rid())));
        self.check(result)
    }

    /// What turns the error a stream of the call ends with into its
    /// status, logged in the call's span.
    pub(crate) fn stream_end(&self) -> impl Fn(&ApiError) -> Status + Send + Sync + 'static {
        let (span, request_id) = (self.span.clone(), self.caller.request_id.clone());
        move |error| {
            let _in = span.enter();
            tracing::info!(code = error.code_name(), "the stream was ended: {error}");
            with_request_id(error.to_status(), request_id.as_str())
        }
    }

    /// `message` as the response of the call.
    pub(crate) fn respond<T>(&self, message: T) -> tonic::Response<T> {
        {
            let _in = self.span.enter();
            tracing::debug!("answered");
        }
        let mut response = tonic::Response::new(message);
        if let Ok(value) = MetadataValue::try_from(self.rid()) {
            response.metadata_mut().insert(REQUEST_ID_HEADER, value);
        }
        response
    }
}

fn with_request_id(mut status: Status, request_id: &str) -> Status {
    if let Ok(value) = MetadataValue::try_from(request_id) {
        status.metadata_mut().insert(REQUEST_ID_HEADER, value);
    }
    status
}

/// The name ID a string field holds.
pub(crate) fn name_id<T: FromStr<Err = ModelError>>(value: &str, path: &str) -> ConvertResult<T> {
    value
        .parse()
        .map_err(|error| ConvertError::model(path, error))
}

/// The name ID an optional string field holds, if it is set.
pub(crate) fn opt_name_id<T: FromStr<Err = ModelError>>(
    value: Option<&str>,
    path: &str,
) -> ConvertResult<Option<T>> {
    value.map(|value| name_id(value, path)).transpose()
}

/// Which page a request asks for; the first, of the default size, if it
/// says nothing.
pub(crate) fn page_request(page: Option<v1::PageRequest>) -> PageRequest {
    let page = page.unwrap_or_default();
    PageRequest {
        page_size: page.page_size,
        token: Some(page.page_token).filter(|token| !token.is_empty()),
    }
}

/// An error of a listing, with the fields of the page named as the
/// request has them: under `page`.
pub(crate) fn under_page(error: ApiError) -> ApiError {
    match error {
        ApiError::InvalidArgument { path, message }
            if path == PAGE_SIZE_PATH || path == TOKEN_PATH =>
        {
            ApiError::InvalidArgument {
                path: format!("page.{path}"),
                message,
            }
        }
        other => other,
    }
}

/// Where a page stands, as the response says it.
pub(crate) fn page_info<T>(page: &Page<T>) -> v1::PageInfo {
    v1::PageInfo {
        next_page_token: page.next_token.clone().unwrap_or_default(),
        total: None,
    }
}
