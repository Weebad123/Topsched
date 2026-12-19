//! The REST transport: the same service layer as gRPC, as JSON over
//! HTTP, with Server-Sent Events for the two streams.
//!
//! * [`routes`] is the route table: which path and method is which
//!   handler.
//! * [`handlers`] are the handlers. Each only parses its request,
//!   reads the caller the [`AuthLayer`](crate::AuthLayer) found, calls
//!   the service layer and writes what it returns as JSON.
//! * [`router`] puts the routes behind the layers every request passes.
//!
//! # What every request passes
//!
//! 1. **The request's ID and its span.** A request is named by its
//!    `x-request-id` header, if it has one the server accepts
//!    ([`RequestId::from_client`](crate::RequestId::from_client)), and
//!    by the server otherwise. The ID is in the `http` span the request
//!    is handled in, in every error body, and in the `x-request-id`
//!    header of every response, whatever answered it.
//! 2. **[`AuthLayer`](crate::AuthLayer).** A request without a valid
//!    token is answered 401. `/healthz` and `/readyz` alone answer
//!    without one; the metrics need a token, of any role.
//! 3. **The limits**, which the two probes do not pass.
//!    * More than `limits.max_concurrent_requests` at once, over both
//!      transports together, and the request is answered 429 instead
//!      of waiting.
//!    * A request with no answer after `limits.request_timeout_ms` is
//!      answered 503; what it asked for may or may not have been done.
//!      The two streams have no time limit.
//!    * A body above `limits.max_request_bytes` is answered 413, with
//!      the error body of `RESOURCE_EXHAUSTED`.
//!
//!    A request counts until its response begins, so an open stream
//!    takes no place.
//! 4. **The handler.**
//!
//! # Errors
//!
//! Every error is an [`ApiError`](crate::ApiError) as
//! [`to_response`](crate::ApiError::to_response) writes it:
//! `{ "code", "message", "field_path"?, "reasons"?, "request_id" }`.
//! Two answers have no `ApiError` to be: a body that is too large is
//! 413 with the code `RESOURCE_EXHAUSTED`, since asking again would not
//! help as a 429 suggests; and a method a path does not take is 405,
//! with an `Allow` header and the code `METHOD_NOT_ALLOWED`.

use axum::Router;

use crate::auth::Transport;
use crate::grpc::LimitLayer;
use crate::service::Services;
use crate::state::ApiState;

pub mod handlers;
pub mod routes;

/// The path of the liveness probe.
pub const HEALTHZ: &str = "/healthz";

/// The path of the readiness probe.
pub const READYZ: &str = "/readyz";

/// What every handler holds: the state and the services over it.
#[derive(Clone, Debug)]
pub struct Rest {
    pub(crate) state: ApiState,
    pub(crate) services: Services,
}

impl Rest {
    /// The handlers' state over `state`.
    #[must_use]
    pub fn new(state: ApiState) -> Self {
        Self {
            services: Services::new(state.clone()),
            state,
        }
    }
}

/// The REST API over `state`, ready to be served. See the
/// [module documentation](self).
pub fn router(state: ApiState) -> Router {
    let limit = LimitLayer::of(&state).transport(Transport::Rest);
    let auth = state
        .auth_layer(Transport::Rest)
        .allow_anonymous(HEALTHZ)
        .allow_anonymous(READYZ);
    let api = Rest::new(state);

    Router::new()
        .merge(routes::unary(&api.state.config.metrics_path).layer(limit.clone()))
        .merge(routes::streams().layer(limit.without_timeout()))
        .merge(routes::probes())
        .fallback(handlers::no_such_route)
        // The layer added last is the one a request meets first.
        .layer(auth)
        .layer(axum::middleware::from_fn_with_state(
            api.clone(),
            handlers::trace,
        ))
        .with_state(api)
}
