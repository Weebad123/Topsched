//! Who is calling, and what they may do.
//!
//! * **Authentication.** An [`Authenticator`] turns the
//!   `Authorization` header of a request into a [`Principal`]. The
//!   [`AuthLayer`] does so for every request of a transport, before
//!   any handler runs, and puts the principal into the request's
//!   extensions.
//! * **Authorization.** A handler names the [`Operation`] it serves and
//!   the tenant it acts for, and [`authorize`] says whether the
//!   principal may:
//!
//! | Operation | Needs |
//! | --- | --- |
//! | Every RPC of the `AdminService` | [`Role::Admin`] |
//! | `SubmitWorkload`, `WithdrawWorkload`, `ResizeWorkload` | [`Role::User`], and the workload's tenant among the principal's, if the principal is held to a list |
//! | Every other RPC of the `SchedulerService` | [`Role::Viewer`] |
//! | [`Operation::Metrics`] | [`Role::Viewer`] |
//! | [`Operation::Health`] | Nothing |
//!
//! Tokens are never stored or configured, only their SHA-256. A token
//! presented is hashed and the hash compared with every configured
//! one, each in constant time and none skipped, so that how long the
//! answer takes says nothing about which hash, if any, came close.

use std::collections::BTreeSet;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::{Arc, Once};
use std::task::{Context, Poll};

use axum::body::{Body, Bytes, HttpBody};
use axum::BoxError;
use http::header::{HeaderValue, AUTHORIZATION};
use http::{Request, Response};
use pin_project_lite::pin_project;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::{Choice, ConstantTimeEq};
use tower_layer::Layer;
use tower_service::Service;

use topsched_model::ids::TenantId;

use crate::config::AuthMode;
use crate::errors::{ApiError, REQUEST_ID_HEADER};
use crate::state::{RequestId, RequestIds};

// ---------------------------------------------------------------------
// Roles and principals
// ---------------------------------------------------------------------

/// What a caller may do. Each role may do what the one before it may:
/// `Viewer < User < Admin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Reads.
    Viewer,
    /// Reads, and submits, withdraws and resizes workloads.
    User,
    /// Everything.
    Admin,
}

impl Role {
    /// Every role, least first.
    pub const ALL: [Self; 3] = [Self::Viewer, Self::User, Self::Admin];

    /// The role's name, as configuration spells it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Viewer => "viewer",
            Self::User => "user",
            Self::Admin => "admin",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Role {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|role| role.as_str() == text)
            .ok_or_else(|| format!("unknown role {text:?}: viewer, user or admin"))
    }
}

/// An authenticated caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Principal {
    /// Who it is, for logs.
    pub subject: String,
    /// What it may do.
    pub role: Role,
    /// The tenants it may write for; `None` means all of them.
    pub tenants: Option<BTreeSet<TenantId>>,
}

impl Principal {
    /// The subject of the principal every caller is when
    /// authentication is off.
    pub const ANONYMOUS: &'static str = "anonymous";

    /// The principal every caller is when authentication is off: an
    /// administrator of every tenant.
    #[must_use]
    pub fn anonymous_admin() -> Self {
        Self {
            subject: Self::ANONYMOUS.to_owned(),
            role: Role::Admin,
            tenants: None,
        }
    }

    /// Whether the principal may write for `tenant`.
    #[must_use]
    pub fn may_act_for(&self, tenant: &TenantId) -> bool {
        self.tenants
            .as_ref()
            .is_none_or(|allowed| allowed.contains(tenant))
    }
}

// ---------------------------------------------------------------------
// Authentication
// ---------------------------------------------------------------------

type Hash = [u8; 32];

fn sha256(bytes: &[u8]) -> Hash {
    Sha256::digest(bytes).into()
}

/// The 32 bytes `hex` spells, if it is 64 lower-case hexadecimal
/// characters.
fn decode_hash(hex: &str) -> Option<Hash> {
    let hex = hex.as_bytes();
    if hex.len() != 64 {
        return None;
    }
    let nibble = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    };
    let mut hash = [0_u8; 32];
    for (index, out) in hash.iter_mut().enumerate() {
        *out = (nibble(hex[2 * index])? << 4) | nibble(hex[2 * index + 1])?;
    }
    Some(hash)
}

/// The token of an `Authorization: Bearer <token>` header. The scheme
/// is matched in any case, as HTTP has it.
fn bearer_token(header: &str) -> Option<&str> {
    // Spaces around the header and after the scheme are HTTP's to
    // allow; any other white space or control character is not part
    // of a token, and is not trimmed away to make one.
    let (scheme, rest) = header.trim_matches(' ').split_once(' ')?;
    let token = rest.trim_start_matches(' ');
    let clean = !token.is_empty() && token.chars().all(|c| c.is_ascii_graphic());
    (scheme.eq_ignore_ascii_case("bearer") && clean).then_some(token)
}

enum Mode {
    /// Authentication is off: every caller is this principal.
    Anonymous(Principal),
    /// The hash of each token, and who presents it.
    Tokens(Vec<(Hash, Principal)>),
}

/// Turns the `Authorization` header of a request into a [`Principal`].
/// Clones share one set of tokens.
#[derive(Clone)]
pub struct Authenticator {
    mode: Arc<Mode>,
}

impl fmt::Debug for Authenticator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Neither hashes nor subjects.
        match &*self.mode {
            Mode::Anonymous(_) => f.write_str("Authenticator(none)"),
            Mode::Tokens(tokens) => write!(f, "Authenticator({} tokens)", tokens.len()),
        }
    }
}

/// So that the warning of [`AuthMode::None`] is logged once a process.
static OPEN_WARNING: Once = Once::new();

impl Authenticator {
    /// The authenticator `mode` asks for.
    ///
    /// With [`AuthMode::None`] every caller is an anonymous
    /// administrator, and a warning says so, once a process.
    ///
    /// A token whose hash is not 64 lower-case hexadecimal characters
    /// is left out, with an error in the log: nobody can present it.
    /// [`ApiConfig::validate`](crate::ApiConfig::validate) refuses
    /// such a configuration before it gets here.
    #[must_use]
    pub fn from_config(mode: &AuthMode) -> Self {
        let mode = match mode {
            AuthMode::None => {
                OPEN_WARNING.call_once(|| {
                    tracing::warn!(
                        "authentication is off (auth.mode = \"none\"): every caller is an \
                         anonymous administrator; do not serve this beyond a trusted host"
                    );
                });
                Mode::Anonymous(Principal::anonymous_admin())
            }
            AuthMode::StaticTokens { tokens } => Mode::Tokens(
                tokens
                    .iter()
                    .enumerate()
                    .filter_map(|(index, entry)| {
                        let Some(hash) = decode_hash(&entry.sha256_hex) else {
                            tracing::error!(
                                index,
                                subject = %entry.subject,
                                "auth.tokens: a hash is not 64 lower-case hexadecimal \
                                 characters; the token is left out"
                            );
                            return None;
                        };
                        let principal = Principal {
                            subject: entry.subject.clone(),
                            role: entry.role,
                            // An empty list holds the token to nothing.
                            tenants: (!entry.tenants.is_empty())
                                .then(|| entry.tenants.iter().cloned().collect()),
                        };
                        Some((hash, principal))
                    })
                    .collect(),
            ),
        };
        Self {
            mode: Arc::new(mode),
        }
    }

    /// Whether authentication is off.
    #[must_use]
    pub fn is_open(&self) -> bool {
        matches!(&*self.mode, Mode::Anonymous(_))
    }

    /// Who presents `header`, the value of a request's `Authorization`
    /// header: `Bearer <token>`.
    ///
    /// # Errors
    ///
    /// [`ApiError::Unauthenticated`] if there is no header, it is not
    /// a bearer token, or nobody configured the token. The three are
    /// not told apart.
    pub fn authenticate(&self, header: Option<&str>) -> Result<Principal, ApiError> {
        let tokens = match &*self.mode {
            Mode::Anonymous(principal) => return Ok(principal.clone()),
            Mode::Tokens(tokens) => tokens,
        };
        let token = header
            .and_then(bearer_token)
            .ok_or(ApiError::Unauthenticated)?;
        let presented = sha256(token.as_bytes());
        // Every hash is compared, in constant time, whether or not
        // one has matched already.
        let mut found = Choice::from(0);
        let mut who = None;
        for (hash, principal) in tokens {
            let same = hash.ct_eq(&presented);
            if bool::from(same) {
                who = Some(principal);
            }
            found |= same;
        }
        match who {
            Some(principal) if bool::from(found) => Ok(principal.clone()),
            _ => Err(ApiError::Unauthenticated),
        }
    }
}

// ---------------------------------------------------------------------
// Authorization
// ---------------------------------------------------------------------

/// What a request asks for: one per RPC of the two services, and the
/// two endpoints only HTTP has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Operation {
    /// `SchedulerService.SubmitWorkload`.
    SubmitWorkload,
    /// `SchedulerService.WithdrawWorkload`.
    WithdrawWorkload,
    /// `SchedulerService.GetWorkload`.
    GetWorkload,
    /// `SchedulerService.ListWorkloads`.
    ListWorkloads,
    /// `SchedulerService.ResizeWorkload`.
    ResizeWorkload,
    /// `SchedulerService.PreviewPlacement`.
    PreviewPlacement,
    /// `SchedulerService.Explain`.
    Explain,
    /// `SchedulerService.GetQueueStatus`.
    GetQueueStatus,
    /// `SchedulerService.GetClusterStatus`.
    GetClusterStatus,
    /// `SchedulerService.WatchNotices`.
    WatchNotices,
    /// `SchedulerService.WatchDecisions`.
    WatchDecisions,
    /// `AdminService.Bootstrap`.
    Bootstrap,
    /// `AdminService.GetTopology`.
    GetTopology,
    /// `AdminService.GetTopologySpec`.
    GetTopologySpec,
    /// `AdminService.GetDomain`.
    GetDomain,
    /// `AdminService.ListAllocations`.
    ListAllocations,
    /// `AdminService.ListReservations`.
    ListReservations,
    /// `AdminService.PushSignal`.
    PushSignal,
    /// `AdminService.SetHealth`.
    SetHealth,
    /// `AdminService.InjectFault`.
    InjectFault,
    /// `AdminService.TriggerCycle`.
    TriggerCycle,
    /// `AdminService.GetPolicy`.
    GetPolicy,
    /// `AdminService.SetPolicy`.
    SetPolicy,
    /// `AdminService.GetMetrics`.
    GetMetrics,
    /// The Prometheus metrics, over HTTP.
    Metrics,
    /// The health check, over HTTP.
    Health,
}

/// The name of the scheduler's service.
pub const SCHEDULER_SERVICE: &str = "SchedulerService";

/// The name of the administrator's service.
pub const ADMIN_SERVICE: &str = "AdminService";

impl Operation {
    /// Every operation.
    pub const ALL: [Self; 26] = [
        Self::SubmitWorkload,
        Self::WithdrawWorkload,
        Self::GetWorkload,
        Self::ListWorkloads,
        Self::ResizeWorkload,
        Self::PreviewPlacement,
        Self::Explain,
        Self::GetQueueStatus,
        Self::GetClusterStatus,
        Self::WatchNotices,
        Self::WatchDecisions,
        Self::Bootstrap,
        Self::GetTopology,
        Self::GetTopologySpec,
        Self::GetDomain,
        Self::ListAllocations,
        Self::ListReservations,
        Self::PushSignal,
        Self::SetHealth,
        Self::InjectFault,
        Self::TriggerCycle,
        Self::GetPolicy,
        Self::SetPolicy,
        Self::GetMetrics,
        Self::Metrics,
        Self::Health,
    ];

    /// The service and the RPC the operation is, as the schema names
    /// them; `None` for the two endpoints only HTTP has.
    #[must_use]
    pub const fn rpc(self) -> Option<(&'static str, &'static str)> {
        let rpc = match self {
            Self::SubmitWorkload => (SCHEDULER_SERVICE, "SubmitWorkload"),
            Self::WithdrawWorkload => (SCHEDULER_SERVICE, "WithdrawWorkload"),
            Self::GetWorkload => (SCHEDULER_SERVICE, "GetWorkload"),
            Self::ListWorkloads => (SCHEDULER_SERVICE, "ListWorkloads"),
            Self::ResizeWorkload => (SCHEDULER_SERVICE, "ResizeWorkload"),
            Self::PreviewPlacement => (SCHEDULER_SERVICE, "PreviewPlacement"),
            Self::Explain => (SCHEDULER_SERVICE, "Explain"),
            Self::GetQueueStatus => (SCHEDULER_SERVICE, "GetQueueStatus"),
            Self::GetClusterStatus => (SCHEDULER_SERVICE, "GetClusterStatus"),
            Self::WatchNotices => (SCHEDULER_SERVICE, "WatchNotices"),
            Self::WatchDecisions => (SCHEDULER_SERVICE, "WatchDecisions"),
            Self::Bootstrap => (ADMIN_SERVICE, "Bootstrap"),
            Self::GetTopology => (ADMIN_SERVICE, "GetTopology"),
            Self::GetTopologySpec => (ADMIN_SERVICE, "GetTopologySpec"),
            Self::GetDomain => (ADMIN_SERVICE, "GetDomain"),
            Self::ListAllocations => (ADMIN_SERVICE, "ListAllocations"),
            Self::ListReservations => (ADMIN_SERVICE, "ListReservations"),
            Self::PushSignal => (ADMIN_SERVICE, "PushSignal"),
            Self::SetHealth => (ADMIN_SERVICE, "SetHealth"),
            Self::InjectFault => (ADMIN_SERVICE, "InjectFault"),
            Self::TriggerCycle => (ADMIN_SERVICE, "TriggerCycle"),
            Self::GetPolicy => (ADMIN_SERVICE, "GetPolicy"),
            Self::SetPolicy => (ADMIN_SERVICE, "SetPolicy"),
            Self::GetMetrics => (ADMIN_SERVICE, "GetMetrics"),
            Self::Metrics | Self::Health => return None,
        };
        Some(rpc)
    }

    /// Whether the operation is an RPC of the `AdminService`.
    #[must_use]
    pub fn is_admin(self) -> bool {
        matches!(self.rpc(), Some((ADMIN_SERVICE, _)))
    }

    /// Whether the operation writes for one tenant, which a principal
    /// held to a list of tenants must then have on its list.
    #[must_use]
    pub const fn is_tenant_scoped(self) -> bool {
        matches!(
            self,
            Self::SubmitWorkload | Self::WithdrawWorkload | Self::ResizeWorkload
        )
    }

    /// The least role that may ask for the operation; `None` if it
    /// needs none.
    #[must_use]
    pub fn required_role(self) -> Option<Role> {
        match self {
            Self::Health => None,
            Self::Metrics => Some(Role::Viewer),
            op if op.is_admin() => Some(Role::Admin),
            op if op.is_tenant_scoped() => Some(Role::User),
            _ => Some(Role::Viewer),
        }
    }
}

/// Whether `principal` may ask for `operation`, on behalf of `tenant`
/// if the operation writes for one. See the
/// [module documentation](self) for the rules.
///
/// A principal held to a list of tenants that asks for a write without
/// saying for whom is refused: what cannot be checked is not allowed.
///
/// # Errors
///
/// [`ApiError::PermissionDenied`], naming the role the operation
/// needs.
pub fn authorize(
    principal: &Principal,
    operation: Operation,
    tenant: Option<&TenantId>,
) -> Result<(), ApiError> {
    let Some(required) = operation.required_role() else {
        return Ok(());
    };
    let denied = Err(ApiError::PermissionDenied { required });
    if principal.role < required {
        return denied;
    }
    if operation.is_tenant_scoped() && principal.tenants.is_some() {
        match tenant {
            Some(tenant) if principal.may_act_for(tenant) => {}
            _ => return denied,
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// The layer
// ---------------------------------------------------------------------

/// Which transport a layer answers for: how it says no.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Transport {
    /// gRPC: a response with `grpc-status: 16` and an `ErrorDetail`.
    Grpc,
    /// REST: HTTP 401 with the JSON body of an error.
    Rest,
}

/// Authenticates every request of a transport.
///
/// A request that authenticates goes on with its [`Principal`] in its
/// extensions. One that does not is answered at once with the
/// transport's form of [`ApiError::Unauthenticated`], and the service
/// inside never sees it. Either way the request is given a
/// [`RequestId`], in its extensions and, where the layer answers
/// itself, in the `x-request-id` header: the one a layer further out
/// gave it, else the one its own `x-request-id` header names
/// ([`RequestId::from_client`]), else one of the server's.
///
/// The layer only establishes who calls. What they may do is for each
/// handler to ask of [`authorize`].
///
/// Paths named with [`allow_anonymous`](Self::allow_anonymous) are let
/// through without a token, and then without a principal: for
/// endpoints that need none, such as a health check.
#[derive(Clone, Debug)]
pub struct AuthLayer {
    authenticator: Authenticator,
    request_ids: RequestIds,
    transport: Transport,
    open_paths: Arc<BTreeSet<String>>,
}

impl AuthLayer {
    /// A layer that authenticates with `authenticator` and answers in
    /// the manner of `transport`.
    #[must_use]
    pub fn new(
        authenticator: Authenticator,
        request_ids: RequestIds,
        transport: Transport,
    ) -> Self {
        Self {
            authenticator,
            request_ids,
            transport,
            open_paths: Arc::default(),
        }
    }

    /// The same layer, letting requests for exactly `path` through
    /// even without a token. A request for it that does authenticate
    /// carries its principal as any other.
    #[must_use]
    pub fn allow_anonymous(mut self, path: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.open_paths).insert(path.into());
        self
    }

    /// The response to a request that did not authenticate.
    fn reject(&self, request_id: &RequestId) -> Response<Body> {
        let error = ApiError::Unauthenticated;
        match self.transport {
            Transport::Rest => error.to_response(request_id.as_str()),
            Transport::Grpc => {
                let mut response = error.to_status().into_http::<Body>();
                if let Ok(value) = HeaderValue::from_str(request_id.as_str()) {
                    response.headers_mut().insert(REQUEST_ID_HEADER, value);
                }
                response
            }
        }
    }
}

impl<S> Layer<S> for AuthLayer {
    type Service = AuthService<S>;

    fn layer(&self, inner: S) -> AuthService<S> {
        AuthService {
            inner,
            layer: self.clone(),
        }
    }
}

/// A service behind an [`AuthLayer`].
#[derive(Clone, Debug)]
pub struct AuthService<S> {
    inner: S,
    layer: AuthLayer,
}

/// The one `Authorization` header of `request`, as text. Two headers
/// are none: which of them counts is not for the server to guess.
fn authorization<B>(request: &Request<B>) -> Option<&str> {
    let mut values = request.headers().get_all(AUTHORIZATION).iter();
    let first = values.next()?;
    if values.next().is_some() {
        return None;
    }
    first.to_str().ok()
}

impl<S, ReqBody, ResBody> Service<Request<ReqBody>> for AuthService<S>
where
    S: Service<Request<ReqBody>, Response = Response<ResBody>>,
    ResBody: HttpBody<Data = Bytes> + Send + 'static,
    ResBody::Error: Into<BoxError>,
{
    type Response = Response<Body>;
    type Error = S::Error;
    type Future = AuthFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), S::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: Request<ReqBody>) -> Self::Future {
        let layer = &self.layer;
        let request_id = match request.extensions().get::<RequestId>() {
            Some(id) => id.clone(),
            None => {
                // The name the client gave it, if it is one the server
                // accepts; one of the server's own otherwise.
                let id = request
                    .headers()
                    .get(REQUEST_ID_HEADER)
                    .and_then(|value| value.to_str().ok())
                    .and_then(RequestId::from_client)
                    .unwrap_or_else(|| layer.request_ids.next());
                request.extensions_mut().insert(id.clone());
                id
            }
        };
        // Nothing a client sends can stand in for a principal.
        request.extensions_mut().remove::<Principal>();
        match layer.authenticator.authenticate(authorization(&request)) {
            Ok(principal) => {
                request.extensions_mut().insert(principal);
            }
            Err(_) if layer.open_paths.contains(request.uri().path()) => {}
            Err(_) => {
                tracing::debug!(%request_id, path = request.uri().path(), "unauthenticated");
                return AuthFuture::Rejected {
                    response: Some(layer.reject(&request_id)),
                };
            }
        }
        AuthFuture::Inner {
            future: self.inner.call(request),
        }
    }
}

pin_project! {
    /// The answer of an [`AuthService`]: the inner service's, or the
    /// layer's own refusal.
    #[project = AuthFutureProj]
    #[allow(missing_debug_implementations)]
    pub enum AuthFuture<F> {
        /// The request went on.
        Inner {
            #[pin]
            future: F,
        },
        /// The request was refused.
        Rejected {
            response: Option<Response<Body>>,
        },
    }
}

impl<F, ResBody, E> Future for AuthFuture<F>
where
    F: Future<Output = Result<Response<ResBody>, E>>,
    ResBody: HttpBody<Data = Bytes> + Send + 'static,
    ResBody::Error: Into<BoxError>,
{
    type Output = Result<Response<Body>, E>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.project() {
            AuthFutureProj::Inner { future } => future
                .poll(cx)
                .map(|result| result.map(|response| response.map(Body::new))),
            AuthFutureProj::Rejected { response } => {
                Poll::Ready(Ok(response.take().expect("polled after completion")))
            }
        }
    }
}
