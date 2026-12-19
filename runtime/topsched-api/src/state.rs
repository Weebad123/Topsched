//! What every handler holds.
//!
//! An [`ApiState`] is the engine's handle, the store, the settings and
//! the authenticator, behind pointers: cloning one is a handful of
//! reference counts, so every request may have its own.

use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{Notify, Semaphore};

use topsched_engine::topsched_store::{AnyCodec, KvStore, TypedStore};
use topsched_engine::{EngineHandle, MirrorView, Shutdown};
use topsched_model::ids::Timestamp;

use crate::auth::{AuthLayer, Authenticator, Transport};
use crate::config::{ApiConfig, ConfigError};
use crate::streams::{DecisionFeed, FeedOptions, NoticeFeed, StoreTenants};

/// The ID of one request: `{node_id}-{counter}`. It names the request
/// in the log and in the error a client is sent.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(String);

impl RequestId {
    /// The longest ID a client may give a request, in characters.
    pub const MAX_CLIENT_LEN: usize = 128;

    /// The ID a client gave its request, in an `x-request-id` header:
    /// 1 to [`MAX_CLIENT_LEN`](Self::MAX_CLIENT_LEN) characters of
    /// `A`-`Z`, `a`-`z`, `0`-`9`, `-`, `_`, `.` and `:`. Anything else
    /// is `None`, and the server names the request itself: what a
    /// client sends ends up in the log, and must not be able to forge a
    /// line of it.
    #[must_use]
    pub fn from_client(text: &str) -> Option<Self> {
        let fits = !text.is_empty()
            && text.len() <= Self::MAX_CLIENT_LEN
            && text.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':')
            });
        fits.then(|| Self(text.to_owned()))
    }

    /// The ID as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Makes request IDs: the node's ID and a counter that only goes up,
/// from 1. Nothing random: two runs of one node hand out the same IDs
/// in the same order. Clones count together.
#[derive(Clone, Debug)]
pub struct RequestIds {
    node_id: Arc<str>,
    counter: Arc<AtomicU64>,
}

impl RequestIds {
    /// A generator for the node called `node_id`.
    #[must_use]
    pub fn new(node_id: &str) -> Self {
        Self {
            node_id: node_id.into(),
            counter: Arc::default(),
        }
    }

    /// The next ID. No two calls, on any clone, return the same.
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn next(&self) -> RequestId {
        let count = self.counter.fetch_add(1, Ordering::Relaxed) + 1;
        RequestId(format!("{}-{count}", self.node_id))
    }
}

/// Counts the requests that have been let in and not yet answered:
/// what a server waits for before it ends. Clones count together.
#[derive(Clone, Debug, Default)]
pub struct InFlight {
    shared: Arc<InFlightShared>,
}

#[derive(Debug, Default)]
struct InFlightShared {
    count: AtomicUsize,
    idle: Notify,
}

/// One request in flight, until dropped.
#[derive(Debug)]
pub struct InFlightGuard {
    shared: Arc<InFlightShared>,
}

impl InFlight {
    /// Counts one request in, until the guard is dropped.
    #[must_use]
    pub fn enter(&self) -> InFlightGuard {
        self.shared.count.fetch_add(1, Ordering::SeqCst);
        InFlightGuard {
            shared: Arc::clone(&self.shared),
        }
    }

    /// How many requests are in flight.
    #[must_use]
    pub fn count(&self) -> usize {
        self.shared.count.load(Ordering::SeqCst)
    }

    /// Waits until no request is in flight; returns at once if none is.
    pub async fn idle(&self) {
        loop {
            // Asked for before the look, so that a request ending
            // between the look and the wait is not missed.
            let notified = self.shared.idle.notified();
            if self.count() == 0 {
                return;
            }
            notified.await;
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.shared.count.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.shared.idle.notify_waiters();
        }
    }
}

/// Where a server is in its life, as both transports see it. Clones
/// are the same lifecycle.
///
/// A server that stops goes through it in order: it
/// [drains](Self::drain), which makes it say it is not ready; it waits
/// for the requests [in flight](Self::in_flight), and
/// [cuts](Self::cut_requests) those that take too long; and it
/// [ends its streams](Self::end_streams).
#[derive(Clone, Debug, Default)]
pub struct Lifecycle {
    draining: Shutdown,
    cut: Shutdown,
    streams: Shutdown,
    in_flight: InFlight,
}

impl Lifecycle {
    /// Says the server is on its way out: readiness answers 503 and
    /// the gRPC health service `NOT_SERVING` from now on. Requests are
    /// still answered. There is no way back.
    pub fn drain(&self) {
        self.draining.trigger();
    }

    /// Whether [`drain`](Self::drain) was called.
    #[must_use]
    pub fn is_draining(&self) -> bool {
        self.draining.is_triggered()
    }

    /// Waits until [`drain`](Self::drain) is called.
    pub async fn draining(&self) {
        self.draining.wait().await;
    }

    /// Answers every request in flight, and every one that still comes,
    /// that the server is unavailable, instead of what it asked for:
    /// for the requests a server that stops has waited for long
    /// enough. What such a request asked for may or may not have been
    /// done.
    pub fn cut_requests(&self) {
        self.cut.trigger();
    }

    /// The signal [`cut_requests`](Self::cut_requests) triggers: what a
    /// request in flight watches.
    #[must_use]
    pub fn requests_cut(&self) -> Shutdown {
        self.cut.clone()
    }

    /// Ends every open stream, each with an error that says the server
    /// is shutting down, and every stream opened from now on at once.
    pub fn end_streams(&self) {
        self.streams.trigger();
    }

    /// The signal [`end_streams`](Self::end_streams) triggers: what a
    /// stream watches.
    #[must_use]
    pub fn streams_ended(&self) -> Shutdown {
        self.streams.clone()
    }

    /// The requests let in and not yet answered, on both transports.
    #[must_use]
    pub fn in_flight(&self) -> &InFlight {
        &self.in_flight
    }
}

/// The store, typed, as the API reads and writes it.
pub type ApiTypedStore = TypedStore<Arc<dyn KvStore>, AnyCodec>;

/// What every handler holds. Cheap to clone; clones share everything.
#[derive(Clone)]
pub struct ApiState {
    /// The running engine: submissions, signals, status, notices.
    pub engine: EngineHandle,
    /// The store, for the writes that go to it directly.
    pub store: Arc<dyn KvStore>,
    /// The same store, typed.
    pub typed: ApiTypedStore,
    /// The settings.
    pub config: Arc<ApiConfig>,
    /// Who is calling.
    pub authenticator: Authenticator,
    /// Where request IDs come from.
    pub request_ids: RequestIds,
    /// The engine's notices, buffered for replay: what streams of
    /// notices read.
    pub notices: NoticeFeed,
    /// The engine's decisions, likewise.
    pub decisions: DecisionFeed,
    /// Where the server is in its life: serving, draining, ending its
    /// streams.
    pub lifecycle: Lifecycle,
    /// The places requests take while they are answered:
    /// `limits.max_concurrent_requests` of them, for both transports
    /// together.
    pub permits: Arc<Semaphore>,
}

impl fmt::Debug for ApiState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiState")
            .field("engine", &self.engine)
            .field("authenticator", &self.authenticator)
            .field("request_ids", &self.request_ids)
            .finish_non_exhaustive()
    }
}

impl ApiState {
    /// The state of an API in front of `engine`, which runs on
    /// `store`, under `config`.
    ///
    /// Starts the two threads that feed the streams of notices and of
    /// decisions. Each feed keeps the last `limits.stream_buffer`
    /// events for replay, and lets a stream fall as many behind. The
    /// call waits for a step of the engine that is under way, so that
    /// the feeds begin between two cycles.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if `config` breaks a rule of
    /// [`ApiConfig::validate`], or a feed's thread cannot be started.
    pub fn new(
        engine: EngineHandle,
        store: Arc<dyn KvStore>,
        config: ApiConfig,
    ) -> Result<Self, ConfigError> {
        config.validate()?;
        let events = engine.subscribe_events();
        let options = FeedOptions {
            replay: config.limits.stream_buffer,
            stream_buffer: config.limits.stream_buffer,
            from_cycle: events.from_cycle,
        };
        let tenants = StoreTenants::new(Arc::clone(&store));
        let unfed = |error: std::io::Error| {
            ConfigError(format!(
                "the feeder of the API's streams could not be started: {error}"
            ))
        };
        Ok(Self {
            notices: NoticeFeed::notices(events.notices, tenants.clone(), options)
                .map_err(unfed)?,
            decisions: DecisionFeed::decisions(events.decisions, tenants, options)
                .map_err(unfed)?,
            engine,
            typed: TypedStore::new(Arc::clone(&store), AnyCodec::default()),
            store,
            authenticator: Authenticator::from_config(&config.auth),
            request_ids: RequestIds::new(&config.engine.node_id),
            permits: Arc::new(Semaphore::new(
                config
                    .limits
                    .max_concurrent_requests
                    .min(Semaphore::MAX_PERMITS),
            )),
            config: Arc::new(config),
            lifecycle: Lifecycle::default(),
        })
    }

    /// The cluster as the engine last saw it:
    /// [`EngineHandle::mirror_view`].
    #[must_use]
    pub fn view(&self) -> Arc<MirrorView> {
        self.engine.mirror_view()
    }

    /// The time, on the engine's clock.
    #[must_use]
    pub fn now(&self) -> Timestamp {
        self.engine.now()
    }

    /// The ID of the next request.
    #[must_use]
    pub fn next_request_id(&self) -> RequestId {
        self.request_ids.next()
    }

    /// The layer that authenticates the requests of `transport` with
    /// this state's tokens and request IDs.
    #[must_use]
    pub fn auth_layer(&self, transport: Transport) -> AuthLayer {
        AuthLayer::new(
            self.authenticator.clone(),
            self.request_ids.clone(),
            transport,
        )
    }
}
