//! A typed client of the runtime's gRPC API.
//!
//! [`RuntimeClient`] has one method for every RPC of the scheduler's
//! and the administrator's service. Each takes and returns the core's
//! own types: the conversion to and from the wire format, the bearer
//! token, the time limit and the retries are the client's business.
//!
//! ```no_run
//! use topsched_runtime::client::{ClientConfig, RuntimeClient};
//! use topsched_runtime::prelude::*;
//!
//! # async fn example(workload: Workload) -> Result<(), ClientError> {
//! let mut config = ClientConfig::new("http://127.0.0.1:50051");
//! config.token = Some("my-token".into());
//! let client = RuntimeClient::connect(config).await?;
//!
//! let (id, _revision) = client.submit(workload).await?;
//! let view = client
//!     .wait_for_phase(&id, WorkloadPhase::Running, std::time::Duration::from_secs(60))
//!     .await?;
//! println!("{id} runs on {:?}", view.status.allocation);
//!
//! let mut notices = client.notices(None).await?;
//! while let Some(item) = notices.next().await {
//!     match item? {
//!         NoticeItem::Notice(id, notice) => println!("{id}: {notice:?}"),
//!         NoticeItem::Gap { from, to } => println!("missed cycles {from}..{to}"),
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`error`] | [`ClientError`], and how a gRPC status becomes one. |
//! | [`retry`] | [`RetryPolicy`], [`Idempotency`] and [`retry`](retry::retry): which calls are made again, and when. |
//! | [`paging`] | [`Pages`]: a list, read page by page. |
//! | [`streams`] | [`NoticeSubscription`] and [`DecisionSubscription`]: streams that resume. |
//!
//! # What the client does for every call
//!
//! * **Time limit.** A call that is not answered within
//!   `request_timeout_ms` fails with
//!   [`Unavailable`](ClientError::Unavailable). It may or may not have
//!   been carried out. A stream has the limit for its opening only.
//! * **Retries.** A call that fails with a
//!   [transient](ClientError::is_transient) error is made again, with
//!   backoff, if making it twice is [safe](Idempotency). See
//!   [`retry`].
//! * **Errors.** Every failure is a [`ClientError`].
//!
//! # Submitting is safe to retry
//!
//! A submission is the one write a client most wants retried and can
//! least afford duplicated. Sent twice, the second is refused: the
//! workload exists. But by whom? [`RuntimeClient::submit`] settles it:
//!
//! 1. It works out the workload's
//!    [`spec_hash`](topsched_engine::topsched_core::prelude::Workload::spec_hash)
//!    before it sends anything.
//! 2. After a transient error it sends the submission again.
//! 3. If an attempt *after the first* is told the workload exists
//!    already, an earlier attempt may have got through with its answer
//!    lost. The client reads the workload. If it is live and asks for
//!    exactly what was submitted, by its hash, the submission is made,
//!    and `submit` returns it. If not, somebody else's workload has the
//!    ID, and `submit` fails with
//!    [`AlreadyExists`](ClientError::AlreadyExists).
//!
//! A first attempt that is told the workload exists fails at once:
//! nothing of this call can have made it. So a submission is never
//! made twice, a retry never turns somebody else's different workload
//! into a success, and the caller never gets `AlreadyExists` for a
//! workload this very call put there.
//!
//! One thing the client cannot tell apart: a live workload of the same
//! ID *and the same spec* that was there before the call, when the
//! first attempt failed on the way. It counts as the submission, which
//! is what the caller asked for: that workload, waiting or running.
//!
//! [`RuntimeClient::withdraw`] has the same trouble the other way
//! round, and the same answer: a retry that is told the workload has
//! already ended looks, and takes a workload that has ended for the
//! withdrawal it asked for.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tonic::metadata::{Ascii, MetadataValue};
use tonic::service::interceptor::InterceptedService;
use tonic::service::Interceptor;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Endpoint, Identity};
use tonic::{Request, Status};

use topsched_api::convert::{ClusterStatus, WorkloadPhase, WorkloadView};
use topsched_api::service::{
    AllocationFilters, BootstrapRequest, DomainDetail, QueueStatus, ReservationFilters,
    WorkloadFilters,
};
use topsched_api::Operation;
use topsched_engine::topsched_core::model::allocation::Allocation;
use topsched_engine::topsched_core::model::health::HealthRecord;
use topsched_engine::topsched_core::model::reservation::Reservation;
use topsched_engine::topsched_core::model::topology::{Domain, TopologyLevel};
use topsched_engine::topsched_core::prelude::{
    DecisionRecord, DomainId, Notice, QueueId, Revision, Signal, Workload, WorkloadId,
};
use topsched_engine::topsched_core::topology::TopologySpec;
use topsched_engine::NoticeId;
use topsched_proto::convert::req;
use topsched_proto::v1;
use topsched_proto::v1::admin_service_client::AdminServiceClient;
use topsched_proto::v1::scheduler_service_client::SchedulerServiceClient;
use topsched_proto::{ConvertError, ConvertResultExt};

pub mod error;
pub mod paging;
pub mod retry;
pub mod streams;

pub use self::error::ClientError;
pub use self::paging::{Page, PageQuery, Pages};
pub use self::retry::{Idempotency, Retrier, RetryPolicy};
pub use self::streams::{
    DecisionFilter, DecisionItem, DecisionSubscription, NoticeItem, NoticeSubscription, Source,
    Subscription, SubscriptionStats,
};

/// What a preview of a placement says.
pub use topsched_api::service::PreviewResult as Preview;

/// How long the client waits before it looks a second time at how a
/// workload ended.
const SECOND_LOOK: Duration = Duration::from_millis(100);

/// The largest message the client reads: lists come in pages of up to
/// a thousand items.
const MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

// ---------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------

/// The certificates of a client that connects over TLS.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientTls {
    /// The file of the authority the server's certificate must be
    /// signed by, in PEM.
    pub ca_path: String,
    /// The file of the client's own certificate chain, in PEM, if the
    /// server asks clients for one. With `key_path`, or not at all.
    #[serde(default)]
    pub cert_path: Option<String>,
    /// The file of the client's private key, in PEM.
    #[serde(default)]
    pub key_path: Option<String>,
}

fn default_connect_timeout_ms() -> u64 {
    5_000
}

fn default_request_timeout_ms() -> u64 {
    30_000
}

/// A seed no other client is likely to have: from the clock, the
/// process and a count of the seeds given out.
fn fresh_seed() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static GIVEN: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos() as u64);
    nanos
        ^ u64::from(std::process::id()).rotate_left(32)
        ^ GIVEN.fetch_add(1, Ordering::Relaxed).rotate_left(48)
}

/// The settings of a client.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientConfig {
    /// Where the server's gRPC API listens: `http://host:port`, or
    /// `https://host:port` with `tls`.
    pub endpoint: String,
    /// The bearer token the client presents; none presents none.
    #[serde(default)]
    pub token: Option<String>,
    /// The client's certificates; none connects in the clear.
    #[serde(default)]
    pub tls: Option<ClientTls>,
    /// How long connecting may take, in milliseconds. Default 5 000.
    #[serde(default = "default_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
    /// How long a call may take, in milliseconds; for a stream, how
    /// long its opening may. Default 30 000.
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
    /// When a failed call is made again.
    #[serde(default)]
    pub retry: RetryPolicy,
    /// The seed of the randomness the waits between attempts are drawn
    /// from. Two clients with one seed wait alike; left out, a client
    /// gets one of its own.
    #[serde(default = "fresh_seed")]
    pub seed: u64,
}

impl fmt::Debug for ClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientConfig")
            .field("endpoint", &self.endpoint)
            // Never the token itself.
            .field("token", &self.token.as_ref().map(|_| "…"))
            .field("tls", &self.tls)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .field("request_timeout_ms", &self.request_timeout_ms)
            .field("retry", &self.retry)
            .field("seed", &self.seed)
            .finish()
    }
}

fn invalid(path: &str, message: impl fmt::Display) -> ClientError {
    ClientError::InvalidArgument {
        path: path.to_owned(),
        message: message.to_string(),
    }
}

/// An error and what caused it, in one line.
fn chain(error: &(dyn std::error::Error + 'static)) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !text.contains(&cause_text) {
            text.push_str(": ");
            text.push_str(&cause_text);
        }
        source = cause.source();
    }
    text
}

impl ClientConfig {
    /// The settings of a client of the server at `endpoint`, with no
    /// token, no TLS, the default time limits and retries, and a seed
    /// of its own.
    #[must_use]
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            token: None,
            tls: None,
            connect_timeout_ms: default_connect_timeout_ms(),
            request_timeout_ms: default_request_timeout_ms(),
            retry: RetryPolicy::default(),
            seed: fresh_seed(),
        }
    }

    /// Checks the settings: the endpoint is a URI with the scheme its
    /// `tls` setting goes with, the time limits are above zero, the
    /// token can travel in a header, and a client certificate has its
    /// key.
    ///
    /// # Errors
    ///
    /// [`ClientError::InvalidArgument`] naming the setting.
    pub fn validate(&self) -> Result<(), ClientError> {
        let uri: http_uri::Uri = self
            .endpoint
            .parse()
            .map_err(|error| invalid("endpoint", format_args!("not a URI: {error}")))?;
        match (uri.scheme_str(), &self.tls) {
            (Some("http"), None) | (Some("https"), Some(_)) => {}
            (Some("http"), Some(_)) => {
                return Err(invalid(
                    "endpoint",
                    "is `http://`, and `tls` is set: a connection in the clear would not use \
                     it; use `https://`",
                ))
            }
            (Some("https"), None) => {
                return Err(invalid(
                    "tls",
                    "the endpoint is `https://`: say which authority signs the server's \
                     certificate",
                ))
            }
            _ => {
                return Err(invalid(
                    "endpoint",
                    "must begin with `http://` or `https://`",
                ))
            }
        }
        if uri.host().is_none() {
            return Err(invalid("endpoint", "names no host"));
        }
        for (path, value) in [
            ("connect_timeout_ms", self.connect_timeout_ms),
            ("request_timeout_ms", self.request_timeout_ms),
        ] {
            if value == 0 {
                return Err(invalid(path, "must be above zero"));
            }
        }
        if let Some(token) = &self.token {
            bearer(token)?;
        }
        if let Some(tls) = &self.tls {
            if tls.ca_path.trim().is_empty() {
                return Err(invalid("tls.ca_path", "must not be empty"));
            }
            match (&tls.cert_path, &tls.key_path) {
                (Some(_), Some(_)) | (None, None) => {}
                (Some(_), None) => {
                    return Err(invalid(
                        "tls.key_path",
                        "a client certificate needs its key",
                    ))
                }
                (None, Some(_)) => {
                    return Err(invalid("tls.cert_path", "a key needs its certificate"))
                }
            }
        }
        Ok(())
    }
}

/// The `http` crate's URI, by the name tonic re-exports it under.
mod http_uri {
    pub(super) use tonic::transport::Uri;
}

/// The value of the `authorization` header for `token`.
fn bearer(token: &str) -> Result<MetadataValue<Ascii>, ClientError> {
    if token.is_empty() || !token.chars().all(|c| c.is_ascii_graphic()) {
        // Never the token itself.
        return Err(invalid(
            "token",
            "must be one or more visible ASCII characters, without spaces",
        ));
    }
    let mut value: MetadataValue<Ascii> = format!("Bearer {token}")
        .parse()
        .map_err(|_| invalid("token", "cannot travel in a header"))?;
    value.set_sensitive(true);
    Ok(value)
}

/// Puts the client's token on every request.
#[derive(Clone)]
pub struct Bearer(Option<MetadataValue<Ascii>>);

impl fmt::Debug for Bearer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0.is_some() {
            "Bearer(…)"
        } else {
            "Bearer(none)"
        })
    }
}

impl Interceptor for Bearer {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        if let Some(token) = &self.0 {
            request
                .metadata_mut()
                .insert("authorization", token.clone());
        }
        Ok(request)
    }
}

// ---------------------------------------------------------------------
// The client
// ---------------------------------------------------------------------

type Transport = InterceptedService<Channel, Bearer>;

struct Inner {
    scheduler: SchedulerServiceClient<Transport>,
    admin: AdminServiceClient<Transport>,
    retrier: Retrier,
    request_timeout: Duration,
    endpoint: String,
}

/// A policy as the server holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Its name.
    pub name: String,
    /// Its version.
    pub version: u32,
    /// Its settings, as TOML.
    pub toml: String,
    /// The fingerprint every decision made under it records.
    pub fingerprint: u64,
}

/// A client of the runtime's gRPC API. See the
/// [module documentation](self). Clones are the same client: one
/// connection, one source of jitter.
#[derive(Clone)]
pub struct RuntimeClient {
    inner: Arc<Inner>,
}

impl fmt::Debug for RuntimeClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuntimeClient")
            .field("endpoint", &self.inner.endpoint)
            .field("retry", self.inner.retrier.policy())
            .field("request_timeout", &self.inner.request_timeout)
            .finish_non_exhaustive()
    }
}

/// One attempt of a call: its answer if it comes in time.
async fn attempt<T>(
    limit: Duration,
    call: impl std::future::Future<Output = Result<tonic::Response<T>, Status>>,
) -> Result<T, ClientError> {
    match tokio::time::timeout(limit, call).await {
        Ok(Ok(response)) => Ok(response.into_inner()),
        Ok(Err(status)) => Err(ClientError::from_status(status)),
        Err(_) => Err(ClientError::Unavailable(format!(
            "no answer within {} ms; the request may or may not have been carried out",
            limit.as_millis()
        ))),
    }
}

/// Makes the call `$method` of the service `$service` with `$request`,
/// again as the rules for `$operation` allow, and gives its answer.
macro_rules! call {
    ($client:expr, $operation:expr, $service:ident . $method:ident ( $request:expr )) => {{
        let inner = &$client.inner;
        let request = $request;
        inner
            .retrier
            .retry(Idempotency::of($operation), |_| {
                let mut service = inner.$service.clone();
                let request = request.clone();
                async move { attempt(inner.request_timeout, service.$method(request)).await }
            })
            .await
    }};
}

fn decode<T, M>(message: M) -> Result<T, ClientError>
where
    T: TryFrom<M, Error = ConvertError>,
{
    T::try_from(message).map_err(ClientError::Decode)
}

fn decode_all<T, M>(messages: Vec<M>, path: &str) -> Result<Vec<T>, ClientError>
where
    T: TryFrom<M, Error = ConvertError>,
{
    messages
        .into_iter()
        .enumerate()
        .map(|(index, message)| T::try_from(message).at_index(path, index))
        .collect::<Result<Vec<T>, ConvertError>>()
        .map_err(ClientError::Decode)
}

fn page_request(query: PageQuery) -> Option<v1::PageRequest> {
    Some(v1::PageRequest {
        page_size: query.page_size,
        page_token: query.token.unwrap_or_default(),
    })
}

fn page_of<T>(items: Vec<T>, info: Option<v1::PageInfo>) -> Page<T> {
    let revision = info
        .as_ref()
        .and_then(|info| info.revision)
        .map(Revision::new);
    Page {
        items,
        next_token: info
            .map(|info| info.next_page_token)
            .filter(|token| !token.is_empty()),
        revision,
    }
}

impl RuntimeClient {
    /// Connects to the server `config` names.
    ///
    /// # Errors
    ///
    /// * [`ClientError::InvalidArgument`] if a setting is invalid, or a
    ///   certificate file cannot be read.
    /// * [`ClientError::Transport`] if the server cannot be reached
    ///   within `connect_timeout_ms`.
    pub async fn connect(config: ClientConfig) -> Result<Self, ClientError> {
        config.validate()?;
        let mut endpoint = Endpoint::from_shared(config.endpoint.clone())
            .map_err(|error| invalid("endpoint", chain(&error)))?
            .connect_timeout(Duration::from_millis(config.connect_timeout_ms))
            .tcp_nodelay(true)
            // A connection that has died without saying so is found
            // out, so that a stream on it ends and is opened again.
            .http2_keep_alive_interval(Duration::from_secs(20))
            .keep_alive_timeout(Duration::from_secs(10))
            .keep_alive_while_idle(true);
        if let Some(tls) = &config.tls {
            let read = |path: &str, setting: &str| {
                std::fs::read(path)
                    .map_err(|error| invalid(setting, format_args!("{path}: {error}")))
            };
            let mut settings = ClientTlsConfig::new()
                .ca_certificate(Certificate::from_pem(read(&tls.ca_path, "tls.ca_path")?));
            if let (Some(cert), Some(key)) = (&tls.cert_path, &tls.key_path) {
                settings = settings.identity(Identity::from_pem(
                    read(cert, "tls.cert_path")?,
                    read(key, "tls.key_path")?,
                ));
            }
            endpoint = endpoint
                .tls_config(settings)
                .map_err(|error| invalid("tls", chain(&error)))?;
        }
        let channel = endpoint.connect().await.map_err(|error| {
            ClientError::Transport(format!(
                "could not connect to {}: {}",
                config.endpoint,
                chain(&error)
            ))
        })?;
        Self::with_channel(channel, &config)
    }

    /// A client that calls over `channel`, with the token, the time
    /// limit and the retries of `config`. Its endpoint and TLS settings
    /// are the channel's own business.
    ///
    /// # Errors
    ///
    /// [`ClientError::InvalidArgument`] if the token cannot travel in
    /// a header, or the time limit is zero.
    pub fn with_channel(channel: Channel, config: &ClientConfig) -> Result<Self, ClientError> {
        if config.request_timeout_ms == 0 {
            return Err(invalid("request_timeout_ms", "must be above zero"));
        }
        let bearer = Bearer(config.token.as_deref().map(bearer).transpose()?);
        let scheduler = SchedulerServiceClient::with_interceptor(channel.clone(), bearer.clone())
            .max_decoding_message_size(MAX_MESSAGE_BYTES);
        let admin = AdminServiceClient::with_interceptor(channel, bearer)
            .max_decoding_message_size(MAX_MESSAGE_BYTES);
        Ok(Self {
            inner: Arc::new(Inner {
                scheduler,
                admin,
                retrier: Retrier::new(config.retry, config.seed),
                request_timeout: Duration::from_millis(config.request_timeout_ms),
                endpoint: config.endpoint.clone(),
            }),
        })
    }

    /// The endpoint the client was made for: the server's URI, as the
    /// client's settings had it.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.inner.endpoint
    }

    /// The policy the client retries by, and the randomness of its
    /// waits.
    #[must_use]
    pub fn retrier(&self) -> &Retrier {
        &self.inner.retrier
    }

    // -----------------------------------------------------------------
    // The scheduler
    // -----------------------------------------------------------------

    /// Hands in `workload`. Returns its ID and the store revision it
    /// was written at. The server's clock says when it was submitted,
    /// whatever the workload says.
    ///
    /// Safe to retry, and retried: see the
    /// [module documentation](self#submitting-is-safe-to-retry). If an
    /// earlier attempt of this call turns out to have been the one that
    /// got through, the revision returned is the one the workload's
    /// record stands at when it is read, which is that of the
    /// submission or a later one.
    ///
    /// # Errors
    ///
    /// * [`ClientError::AlreadyExists`] if a workload of that ID is
    ///   there that this call did not submit.
    /// * [`ClientError::FailedPrecondition`] if the cluster's queues
    ///   refuse it.
    /// * [`ClientError::InvalidArgument`],
    ///   [`ClientError::PermissionDenied`].
    /// * A transient error if every attempt met one: the workload may
    ///   or may not have been submitted.
    pub async fn submit(&self, workload: Workload) -> Result<(WorkloadId, Revision), ClientError> {
        let inner = &self.inner;
        let hash = workload.spec_hash();
        let id = workload.id().clone();
        let request = v1::SubmitWorkloadRequest {
            workload: Some(v1::Workload::from(&workload)),
        };
        let attempts = inner.retrier.policy().attempts();
        let mut number = 1;
        loop {
            let mut service = inner.scheduler.clone();
            let sent = attempt(
                inner.request_timeout,
                service.submit_workload(request.clone()),
            );
            match sent.await {
                Ok(answer) => {
                    let id = answer
                        .workload_id
                        .parse()
                        .map_err(|error| ConvertError::model("workload_id", error))?;
                    return Ok((id, Revision::new(answer.revision)));
                }
                Err(error) if error.is_transient() && number < attempts => {
                    inner.retrier.wait(number).await;
                    number += 1;
                }
                // An earlier attempt may have been the one that got
                // through, with its answer lost.
                Err(ClientError::AlreadyExists { kind, id: taken }) if number > 1 => {
                    let exists = ClientError::AlreadyExists { kind, id: taken };
                    return match self.workload(&id).await {
                        Ok(found)
                            if !found.status.phase.has_ended()
                                && found.spec.spec_hash() == hash =>
                        {
                            Ok((id, found.revision))
                        }
                        // Another workload has the ID, or this one is
                        // over: not what this call set out to submit.
                        Ok(_) | Err(ClientError::NotFound { .. }) => Err(exists),
                        Err(error) => Err(error),
                    };
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Asks for workload `id` to be withdrawn, by the scheduler's next
    /// cycle.
    ///
    /// Safe to retry, and retried. If an attempt after the first is
    /// told the workload has already ended, an earlier attempt may have
    /// been the one that withdrew it: the client looks, and a workload
    /// that has ended is what was asked for. It does not ask how it
    /// ended: for a moment after a withdrawal the server cannot say.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`]; [`ClientError::FailedPrecondition`]
    /// if it had already ended; [`ClientError::PermissionDenied`].
    pub async fn withdraw(&self, id: &WorkloadId) -> Result<(), ClientError> {
        let inner = &self.inner;
        let request = v1::WithdrawWorkloadRequest {
            workload_id: id.to_string(),
        };
        let attempts = inner.retrier.policy().attempts();
        let mut number = 1;
        loop {
            let mut service = inner.scheduler.clone();
            let sent = attempt(
                inner.request_timeout,
                service.withdraw_workload(request.clone()),
            );
            match sent.await {
                Ok(_) => return Ok(()),
                Err(error) if error.is_transient() && number < attempts => {
                    inner.retrier.wait(number).await;
                    number += 1;
                }
                // An earlier attempt may have been the one that got
                // through, and the scheduler has carried it out since.
                Err(ClientError::FailedPrecondition { message, reasons }) if number > 1 => {
                    let refused = ClientError::FailedPrecondition { message, reasons };
                    return match self.workload(id).await {
                        Ok(found) if found.status.phase.has_ended() => Ok(()),
                        Ok(_) | Err(ClientError::NotFound { .. }) => Err(refused),
                        Err(error) => Err(error),
                    };
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Workload `id`, and where it stands.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`].
    pub async fn workload(&self, id: &WorkloadId) -> Result<WorkloadView, ClientError> {
        let request = v1::GetWorkloadRequest {
            workload_id: id.to_string(),
        };
        let answer = call!(
            self,
            Operation::GetWorkload,
            scheduler.get_workload(request)
        )?;
        decode(req(answer.view, "view")?)
    }

    /// The workloads `filter` selects, in ID order, page by page.
    #[must_use]
    pub fn workloads(&self, filter: WorkloadFilters) -> Pages<WorkloadView> {
        let client = self.clone();
        Pages::new(move |query| {
            let (client, filter) = (client.clone(), filter.clone());
            Box::pin(async move {
                let request = v1::ListWorkloadsRequest {
                    page: page_request(query),
                    queue_id: filter.queue.as_ref().map(ToString::to_string),
                    tenant_id: filter.tenant.as_ref().map(ToString::to_string),
                    phases: filter
                        .phases
                        .iter()
                        .map(|&phase| v1::WorkloadPhase::from(phase).into())
                        .collect(),
                };
                let answer = call!(
                    client,
                    Operation::ListWorkloads,
                    scheduler.list_workloads(request)
                )?;
                Ok(page_of(
                    decode_all(answer.workloads, "workloads")?,
                    answer.page,
                ))
            })
        })
    }

    /// Asks for the running inference workload `id` to be scaled to
    /// `replicas`, by the scheduler's next cycle. Returns the revision
    /// of the record the request was accepted against.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`]; [`ClientError::FailedPrecondition`]
    /// if it is not a running inference workload;
    /// [`ClientError::InvalidArgument`] at `replicas` outside its
    /// bounds; [`ClientError::PermissionDenied`].
    pub async fn resize(&self, id: &WorkloadId, replicas: u32) -> Result<Revision, ClientError> {
        let request = v1::ResizeWorkloadRequest {
            workload_id: id.to_string(),
            replicas,
        };
        let answer = call!(
            self,
            Operation::ResizeWorkload,
            scheduler.resize_workload(request)
        )?;
        Ok(Revision::new(answer.revision))
    }

    /// What the scheduler's next cycle would do with `workload` if it
    /// were the only one waiting. Nothing is written.
    ///
    /// # Errors
    ///
    /// [`ClientError::InvalidArgument`] if it cannot be placed as
    /// specified.
    pub async fn preview(&self, workload: Workload) -> Result<Preview, ClientError> {
        let request = v1::PreviewPlacementRequest {
            workload: Some(v1::Workload::from(&workload)),
        };
        let answer = call!(
            self,
            Operation::PreviewPlacement,
            scheduler.preview_placement(request)
        )?;
        decode(answer)
    }

    /// The latest committed decision about workload `id`; `None` if
    /// the scheduler has made none since it started.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`] if there is no such workload.
    pub async fn explain(&self, id: &WorkloadId) -> Result<Option<DecisionRecord>, ClientError> {
        let request = v1::ExplainRequest {
            workload_id: id.to_string(),
        };
        let answer = call!(self, Operation::Explain, scheduler.explain(request))?;
        answer
            .latest
            .map(DecisionRecord::try_from)
            .transpose()
            .at("latest")
            .map_err(ClientError::Decode)
    }

    /// Queue `id` at a glance: what waits, what runs, what it holds.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`].
    pub async fn queue_status(&self, id: &QueueId) -> Result<QueueStatus, ClientError> {
        let request = v1::GetQueueStatusRequest {
            queue_id: id.to_string(),
        };
        let answer = call!(
            self,
            Operation::GetQueueStatus,
            scheduler.get_queue_status(request)
        )?;
        decode(answer)
    }

    /// The scheduler and its cluster at a glance, as the server sees
    /// them.
    ///
    /// # Errors
    ///
    /// Only what any call may fail with.
    pub async fn cluster_status(&self) -> Result<ClusterStatus, ClientError> {
        let request = v1::GetClusterStatusRequest {};
        let answer = call!(
            self,
            Operation::GetClusterStatus,
            scheduler.get_cluster_status(request)
        )?;
        decode(answer)
    }

    /// One stream of notices from cycle `from_cycle` on, opened once.
    pub(crate) async fn open_notices(
        &self,
        from_cycle: Option<u64>,
    ) -> Result<streams::EventStream<(NoticeId, Notice)>, ClientError> {
        let mut service = self.inner.scheduler.clone();
        let request = v1::WatchNoticesRequest { from_cycle };
        let stream = attempt(self.inner.request_timeout, service.watch_notices(request)).await?;
        Ok(Box::pin(stream.map(|message| {
            let event = req(message.map_err(ClientError::from_status)?.event, "event")?;
            let (cycle, seq, index, notice) =
                <(u64, u32, u32, Notice)>::try_from(event).at("event")?;
            Ok((NoticeId { cycle, seq, index }, notice))
        })))
    }

    /// One stream of decisions from cycle `from_cycle` on, opened once.
    pub(crate) async fn open_decisions(
        &self,
        workload: Option<WorkloadId>,
        from_cycle: Option<u64>,
    ) -> Result<streams::EventStream<DecisionRecord>, ClientError> {
        let mut service = self.inner.scheduler.clone();
        let request = v1::WatchDecisionsRequest {
            workload_id: workload.as_ref().map(ToString::to_string),
            from_cycle,
        };
        let stream = attempt(self.inner.request_timeout, service.watch_decisions(request)).await?;
        Ok(Box::pin(stream.map(|message| {
            let record = req(message.map_err(ClientError::from_status)?.record, "record")?;
            Ok(DecisionRecord::try_from(record).at("record")?)
        })))
    }

    /// The notices of committed decisions: those of cycle `from_cycle`
    /// and later that the server still holds, and then those it sends;
    /// with `None`, those it sends from now. The stream is open when
    /// this returns, and is opened again whenever it ends: see
    /// [`streams`].
    ///
    /// # Errors
    ///
    /// The error the stream could not be opened with, after as many
    /// attempts as the retry policy allows.
    pub async fn notices(
        &self,
        from_cycle: Option<u64>,
    ) -> Result<NoticeSubscription, ClientError> {
        let source = streams::NoticeSource {
            client: self.clone(),
            cursor: streams::NoticeCursor::default(),
        };
        Subscription::start(source, self.inner.retrier.clone(), from_cycle).await
    }

    /// The decisions `filter` selects, as they commit. The stream is
    /// open when this returns, and is opened again whenever it ends:
    /// see [`streams`].
    ///
    /// # Errors
    ///
    /// As [`notices`](Self::notices).
    pub async fn decisions(
        &self,
        filter: DecisionFilter,
    ) -> Result<DecisionSubscription, ClientError> {
        let source = streams::DecisionSource {
            client: self.clone(),
            workload: filter.workload,
            cursor: streams::DecisionCursor::default(),
        };
        Subscription::start(source, self.inner.retrier.clone(), filter.from_cycle).await
    }

    /// Waits until workload `id` is in `phase`, asking every so often,
    /// and returns it as it then is.
    ///
    /// A workload that has ended otherwise will never be in `phase`,
    /// and is not waited for. The client looks twice before it says
    /// so: how a workload ended is something the server learns a
    /// moment after that it did, and until then it may name the wrong
    /// ending.
    ///
    /// # Errors
    ///
    /// * [`ClientError::FailedPrecondition`] if the workload has ended
    ///   in another phase, which it will not leave; with the reason it
    ///   was rejected for, if it was.
    /// * [`ClientError::Unavailable`] if it is not in `phase` after
    ///   `timeout`.
    /// * As [`workload`](Self::workload).
    pub async fn wait_for_phase(
        &self,
        id: &WorkloadId,
        phase: WorkloadPhase,
        timeout: Duration,
    ) -> Result<WorkloadView, ClientError> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut pause = Duration::from_millis(20);
        let mut ended_otherwise = false;
        loop {
            let view = self.workload(id).await?;
            let now = view.status.phase;
            if now == phase {
                return Ok(view);
            }
            if now.has_ended() && !ended_otherwise {
                // Looked at again before it is believed.
                ended_otherwise = true;
                tokio::time::sleep(SECOND_LOOK).await;
                continue;
            }
            if now.has_ended() {
                return Err(ClientError::FailedPrecondition {
                    message: format!("workload {id} is {now}, and will not be {phase}"),
                    reasons: view.status.rejected_reason.into_iter().collect(),
                });
            }
            let left = deadline.saturating_duration_since(tokio::time::Instant::now());
            if left.is_zero() {
                return Err(ClientError::Unavailable(format!(
                    "workload {id} was not {phase} within {} ms; it is {now}",
                    timeout.as_millis()
                )));
            }
            tokio::time::sleep(pause.min(left)).await;
            pause = (pause * 2).min(Duration::from_millis(500));
        }
    }

    // -----------------------------------------------------------------
    // The administrator
    // -----------------------------------------------------------------

    /// Writes what a cluster needs before a scheduler can run on it;
    /// every key only if it is missing. Returns the store's revision
    /// after it and whether anything was written.
    ///
    /// # Errors
    ///
    /// [`ClientError::InvalidArgument`] at the part that is wrong;
    /// [`ClientError::FailedPrecondition`] if the store holds another
    /// cluster or policy.
    pub async fn bootstrap(
        &self,
        cluster: &BootstrapRequest,
    ) -> Result<(Revision, bool), ClientError> {
        let request = v1::BootstrapRequest {
            topology: Some(v1::TopologySpec::from(&cluster.topology)),
            tenants: cluster.tenants.iter().map(v1::Tenant::from).collect(),
            projects: cluster.projects.iter().map(v1::Project::from).collect(),
            queues: cluster.queues.iter().map(v1::Queue::from).collect(),
            classes: cluster
                .classes
                .iter()
                .map(v1::PriorityClass::from)
                .collect(),
            policy_toml: cluster.policy_toml.clone(),
        };
        let answer = call!(self, Operation::Bootstrap, admin.bootstrap(request))?;
        Ok((Revision::new(answer.revision), answer.changed))
    }

    /// The domains of the topology, of `level` or of every level, by
    /// ID, page by page.
    #[must_use]
    pub fn topology(&self, level: Option<TopologyLevel>) -> Pages<Domain> {
        let client = self.clone();
        Pages::new(move |query| {
            let client = client.clone();
            Box::pin(async move {
                let request = v1::GetTopologyRequest {
                    level: level.map(|level| v1::TopologyLevel::from(level).into()),
                    page: page_request(query),
                };
                let answer = call!(client, Operation::GetTopology, admin.get_topology(request))?;
                Ok(page_of(decode_all(answer.domains, "domains")?, answer.page))
            })
        })
    }

    /// The spec the server's topology was bootstrapped from, as it is
    /// stored. Building it —
    /// [`from_spec`](topsched_engine::topsched_core::topology::loader::from_spec)
    /// — gives the topology the server schedules, with every node,
    /// GPU, NIC, switch and link under the ID the server knows it by:
    /// what a client needs to make sense of the GPUs and NICs an
    /// allocation names, and what the listing of
    /// [domains](Self::topology) does not have.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`] if the server's store holds no
    /// topology; [`ClientError::Decode`] if the spec cannot be read.
    pub async fn topology_spec(&self) -> Result<TopologySpec, ClientError> {
        let request = v1::GetTopologySpecRequest {};
        let answer = call!(
            self,
            Operation::GetTopologySpec,
            admin.get_topology_spec(request)
        )?;
        let spec = req(answer.spec, "spec").map_err(ClientError::Decode)?;
        TopologySpec::try_from(spec)
            .at("spec")
            .map_err(ClientError::Decode)
    }

    /// Domain `id`: what is under it, what leaves it, what is free.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`].
    pub async fn domain(&self, id: DomainId) -> Result<DomainDetail, ClientError> {
        let request = v1::GetDomainRequest {
            domain_id: id.get(),
        };
        let answer = call!(self, Operation::GetDomain, admin.get_domain(request))?;
        decode(answer)
    }

    /// The allocations `filter` selects, in ID order, page by page.
    #[must_use]
    pub fn allocations(&self, filter: AllocationFilters) -> Pages<Allocation> {
        let client = self.clone();
        Pages::new(move |query| {
            let (client, filter) = (client.clone(), filter.clone());
            Box::pin(async move {
                let request = v1::ListAllocationsRequest {
                    page: page_request(query),
                    states: filter
                        .states
                        .iter()
                        .map(|&state| v1::AllocationState::from(state).into())
                        .collect(),
                    workload_id: filter.workload.as_ref().map(ToString::to_string),
                };
                let answer = call!(
                    client,
                    Operation::ListAllocations,
                    admin.list_allocations(request)
                )?;
                Ok(page_of(
                    decode_all(answer.allocations, "allocations")?,
                    answer.page,
                ))
            })
        })
    }

    /// Every reservation, in ID order, page by page.
    #[must_use]
    pub fn reservations(&self) -> Pages<Reservation> {
        self.reservations_where(ReservationFilters::default())
    }

    /// The reservations `filter` selects, in ID order, page by page.
    #[must_use]
    pub fn reservations_where(&self, filter: ReservationFilters) -> Pages<Reservation> {
        let client = self.clone();
        Pages::new(move |query| {
            let (client, filter) = (client.clone(), filter.clone());
            Box::pin(async move {
                let request = v1::ListReservationsRequest {
                    page: page_request(query),
                    states: filter
                        .states
                        .iter()
                        .map(|&state| v1::ReservationState::from(state).into())
                        .collect(),
                    workload_id: filter.workload.as_ref().map(ToString::to_string),
                };
                let answer = call!(
                    client,
                    Operation::ListReservations,
                    admin.list_reservations(request)
                )?;
                Ok(page_of(
                    decode_all(answer.reservations, "reservations")?,
                    answer.page,
                ))
            })
        })
    }

    /// Pushes `signal` into the scheduler's inbox, for its next cycle.
    ///
    /// # Errors
    ///
    /// [`ClientError::Unavailable`] if the inbox is full, after as
    /// many attempts as the retry policy allows.
    pub async fn push_signal(&self, signal: &Signal) -> Result<(), ClientError> {
        let request = v1::PushSignalRequest {
            signal: Some(v1::Signal::from(signal)),
        };
        call!(self, Operation::PushSignal, admin.push_signal(request))?;
        Ok(())
    }

    /// Writes `record` as the health of its component. Returns the
    /// revision of the write.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`] if the topology has no such
    /// component; [`ClientError::Conflict`] if somebody else wrote its
    /// health at the same moment.
    pub async fn set_health(&self, record: &HealthRecord) -> Result<Revision, ClientError> {
        let request = v1::SetHealthRequest {
            record: Some(v1::HealthRecord::from(record)),
        };
        let answer = call!(self, Operation::SetHealth, admin.set_health(request))?;
        Ok(Revision::new(answer.revision))
    }

    /// Injects `fault`. Returns the health records it wrote and the
    /// revision of the write.
    ///
    /// # Errors
    ///
    /// [`ClientError::InvalidArgument`] at the part of the fault that
    /// is wrong; [`ClientError::NotFound`] if the topology has no such
    /// component.
    pub async fn inject_fault(
        &self,
        fault: v1::FaultSpec,
    ) -> Result<(Vec<HealthRecord>, Revision), ClientError> {
        let request = v1::InjectFaultRequest { fault: Some(fault) };
        let answer = call!(self, Operation::InjectFault, admin.inject_fault(request))?;
        Ok((
            decode_all(answer.applied, "applied")?,
            Revision::new(answer.revision),
        ))
    }

    /// Asks for a cycle as soon as the scheduler's minimum gap allows.
    /// Returns whether it was asked for.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotLeader`] if the server does not lead, after
    /// as many attempts as the retry policy allows.
    pub async fn trigger_cycle(&self) -> Result<bool, ClientError> {
        let request = v1::TriggerCycleRequest {};
        let answer = call!(self, Operation::TriggerCycle, admin.trigger_cycle(request))?;
        Ok(answer.accepted)
    }

    /// The policy the scheduler runs under.
    ///
    /// # Errors
    ///
    /// [`ClientError::NotFound`] if the store holds no such policy.
    pub async fn policy(&self) -> Result<Policy, ClientError> {
        let request = v1::GetPolicyRequest {};
        let answer = call!(self, Operation::GetPolicy, admin.get_policy(request))?;
        Ok(Policy {
            name: answer.name,
            version: answer.version,
            toml: answer.policy_toml,
            fingerprint: answer.fingerprint,
        })
    }

    /// Writes policy `name` at `version` from `toml`: with
    /// `expected_revision`, only over the policy written at that
    /// revision; without, only if there is none yet. Returns the
    /// revision of the write.
    ///
    /// A compare-and-swap, and so **not retried**: after a transient
    /// error the policy may or may not have been written. Read it, and
    /// decide.
    ///
    /// # Errors
    ///
    /// [`ClientError::Conflict`] if the policy is not as expected;
    /// [`ClientError::InvalidArgument`] at `name` or `policy_toml`.
    pub async fn set_policy(
        &self,
        name: &str,
        version: u32,
        toml: &str,
        expected_revision: Option<Revision>,
    ) -> Result<Revision, ClientError> {
        let request = v1::SetPolicyRequest {
            name: name.to_owned(),
            version,
            policy_toml: toml.to_owned(),
            expected_revision: expected_revision.map(Revision::get),
        };
        let answer = call!(self, Operation::SetPolicy, admin.set_policy(request))?;
        Ok(Revision::new(answer.revision))
    }

    /// The scheduler's metrics, in the Prometheus text format.
    ///
    /// # Errors
    ///
    /// Only what any call may fail with.
    pub async fn metrics(&self) -> Result<String, ClientError> {
        let request = v1::GetMetricsRequest {};
        let answer = call!(self, Operation::GetMetrics, admin.get_metrics(request))?;
        Ok(answer.prometheus_text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_documented_ones() {
        let config = ClientConfig::new("http://127.0.0.1:50051");
        assert_eq!(config.endpoint, "http://127.0.0.1:50051");
        assert_eq!((config.token.clone(), config.tls.clone()), (None, None));
        assert_eq!(
            (config.connect_timeout_ms, config.request_timeout_ms),
            (5_000, 30_000)
        );
        assert_eq!(config.retry, RetryPolicy::default());
        config.validate().unwrap();
        // Every client gets a seed of its own.
        let seeds: std::collections::BTreeSet<u64> = (0..100)
            .map(|_| ClientConfig::new("http://h:1").seed)
            .collect();
        assert_eq!(seeds.len(), 100);
    }

    #[test]
    fn settings_are_read_from_a_file_with_defaults_and_no_unknown_fields() {
        let config: ClientConfig = serde_json::from_str(r#"{ "endpoint": "http://h:1" }"#).unwrap();
        assert_eq!(config.request_timeout_ms, 30_000);
        assert_eq!(config.retry, RetryPolicy::default());
        let full: ClientConfig = serde_json::from_str(
            r#"{
                "endpoint": "https://h:1", "token": "t", "seed": 7,
                "tls": { "ca_path": "ca.pem" },
                "connect_timeout_ms": 1, "request_timeout_ms": 2,
                "retry": { "max_attempts": 2, "jitter": false }
            }"#,
        )
        .unwrap();
        assert_eq!(full.seed, 7);
        assert_eq!(full.retry.max_attempts, 2);
        assert_eq!(full.retry.base_delay_ms, 50);
        assert_eq!(full.tls.as_ref().unwrap().cert_path, None);
        full.validate().unwrap();
        let back: ClientConfig =
            serde_json::from_str(&serde_json::to_string(&full).unwrap()).unwrap();
        assert_eq!(back, full);
        for bad in [
            r#"{}"#,
            r#"{ "endpoint": "http://h:1", "tokens": [] }"#,
            r#"{ "endpoint": "http://h:1", "retry": { "attempts": 2 } }"#,
            r#"{ "endpoint": "https://h:1", "tls": { "ca_path": "c", "ca": "x" } }"#,
        ] {
            assert!(serde_json::from_str::<ClientConfig>(bad).is_err(), "{bad}");
        }
    }

    fn refused(config: &ClientConfig) -> String {
        match config.validate() {
            Err(ClientError::InvalidArgument { path, .. }) => path,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn settings_that_cannot_work_are_refused_and_named() {
        let good = ClientConfig::new("http://127.0.0.1:50051");
        let tls = ClientTls {
            ca_path: "ca.pem".into(),
            cert_path: None,
            key_path: None,
        };
        let with = |change: &dyn Fn(&mut ClientConfig)| {
            let mut config = good.clone();
            change(&mut config);
            refused(&config)
        };
        for endpoint in ["", "127.0.0.1:50051", "ftp://h:1", "http://", "not a uri"] {
            assert_eq!(
                with(&|c| c.endpoint = endpoint.into()),
                "endpoint",
                "{endpoint:?}"
            );
        }
        // TLS and the scheme go together.
        assert_eq!(with(&|c| c.endpoint = "https://h:1".into()), "tls");
        assert_eq!(with(&|c| c.tls = Some(tls.clone())), "endpoint");
        assert_eq!(with(&|c| c.connect_timeout_ms = 0), "connect_timeout_ms");
        assert_eq!(with(&|c| c.request_timeout_ms = 0), "request_timeout_ms");
        for token in ["", "two words", "new\nline", "tab\t", "ünï"] {
            assert_eq!(
                with(&|c| c.token = Some(token.into())),
                "token",
                "{token:?}"
            );
        }
        let secure = |change: &dyn Fn(&mut ClientTls)| {
            let mut tls = tls.clone();
            change(&mut tls);
            let mut config = good.clone();
            config.endpoint = "https://h:1".into();
            config.tls = Some(tls);
            config.validate().map_err(|error| match error {
                ClientError::InvalidArgument { path, .. } => path,
                other => panic!("{other:?}"),
            })
        };
        assert_eq!(secure(&|_| {}), Ok(()));
        assert_eq!(
            secure(&|t| t.ca_path = " ".into()),
            Err("tls.ca_path".into())
        );
        assert_eq!(
            secure(&|t| t.cert_path = Some("c".into())),
            Err("tls.key_path".into())
        );
        assert_eq!(
            secure(&|t| t.key_path = Some("k".into())),
            Err("tls.cert_path".into())
        );
        assert_eq!(
            secure(&|t| {
                t.cert_path = Some("c".into());
                t.key_path = Some("k".into());
            }),
            Ok(())
        );
    }

    #[test]
    fn the_token_is_never_shown() {
        let mut config = ClientConfig::new("http://h:1");
        config.token = Some("s3cret-token".into());
        let shown = format!("{config:?}");
        assert!(!shown.contains("s3cret"), "{shown}");
        assert!(shown.contains("endpoint"));
        let bearer = Bearer(Some(bearer("s3cret-token").unwrap()));
        assert_eq!(format!("{bearer:?}"), "Bearer(…)");
        // Nor in the error about a token that is none.
        config.token = Some("s3cret token".into());
        let error = config.validate().unwrap_err().to_string();
        assert!(!error.contains("s3cret"), "{error}");
    }

    #[tokio::test]
    async fn a_server_that_is_not_there_is_a_transport_error() {
        let mut config = ClientConfig::new("http://127.0.0.1:1");
        config.connect_timeout_ms = 500;
        let error = RuntimeClient::connect(config).await.unwrap_err();
        assert!(
            matches!(&error, ClientError::Transport(text) if text.contains("127.0.0.1:1")),
            "{error:?}"
        );
        assert!(error.is_transient());
        // And settings that cannot work are refused before anything is
        // tried.
        let error = RuntimeClient::connect(ClientConfig::new("nonsense"))
            .await
            .unwrap_err();
        assert!(matches!(error, ClientError::InvalidArgument { .. }));
        let mut config = ClientConfig::new("https://127.0.0.1:1");
        config.tls = Some(ClientTls {
            ca_path: "/no/such/ca.pem".into(),
            cert_path: None,
            key_path: None,
        });
        let error = RuntimeClient::connect(config).await.unwrap_err();
        assert!(
            matches!(&error, ClientError::InvalidArgument { path, message }
                if path == "tls.ca_path" && message.contains("/no/such/ca.pem")),
            "{error:?}"
        );
    }
}
