//! The server: an engine, and the API in front of it on two sockets.
//!
//! [`ApiServer::start`] puts everything together, in this order:
//!
//! 1. the configuration is checked;
//! 2. the store it names is opened, with the engine's
//!    [`open_store`];
//! 3. the engine is started on it, which loads its mirror of the store:
//!    an engine that has started has its mirror, so there is nothing
//!    further to wait for;
//! 4. the gRPC and the HTTP listener are bound;
//! 5. [`grpc::router`] is served on the one and
//!    [`rest::router`] on the other.
//!
//! The [`ApiServerHandle`] it returns says where the server listens,
//! which a configuration with port 0 leaves to the system, and stops
//! it.
//!
//! # The store must be bootstrapped
//!
//! An engine does not start on a store nobody has bootstrapped, so
//! neither does a server: [`ApiServer::start`] then fails with what the
//! engine said. A persistent store is bootstrapped once, before the
//! first start. A store in memory is empty whenever it is opened, so a
//! server on one is started with [`ApiServer::start_on`], on a store
//! the caller has opened and bootstrapped.
//!
//! # Stopping
//!
//! [`ApiServerHandle::shutdown`] stops the server in five steps:
//!
//! 1. **It says it is going.** `/readyz` answers 503 and the gRPC
//!    health service `NOT_SERVING`. Requests are still answered.
//! 2. **It stops accepting connections**, and tells the ones it has to
//!    finish what they are doing.
//! 3. **It lets requests in flight finish**: until none is left, or
//!    for the engine's `shutdown_grace` at most. A request that has no
//!    answer by then is answered that the server is unavailable: 503,
//!    or `UNAVAILABLE`.
//! 4. **It ends its streams**: a gRPC stream with `UNAVAILABLE`, a
//!    stream of Server-Sent Events with a last `error` event. Both say
//!    where to resume. The connections then close; a server whose
//!    connections have not, shortly after, is cut off.
//! 5. **It shuts the engine down**, which gives up the lead, within a
//!    `shutdown_grace` of its own.
//!
//! # TLS
//!
//! This server does not serve TLS. A configuration that asks for it is
//! refused, rather than served in the clear.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::serve::ListenerExt;
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tonic::transport::server::TcpIncoming;

use topsched_engine::topsched_core::prelude::Notice;
use topsched_engine::topsched_store::KvStore;
use topsched_engine::{
    init_tracing, install_signal_handlers, open_store, Engine, EngineError, NoticeId, NoticeSink,
    SharedClock, Shutdown, ShutdownReport, SystemClock,
};

use crate::config::{ApiConfig, ConfigError};
use crate::state::ApiState;
use crate::{grpc, rest};

/// The least time open streams are given to be sent their last event,
/// if the requests in flight used up the grace period.
const STREAM_CLOSE: Duration = Duration::from_millis(250);

/// Why a server did not start, or stopped.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ServerError {
    /// The configuration cannot be used.
    #[error(transparent)]
    Config(#[from] ConfigError),

    /// The engine could not be started: its store could not be opened,
    /// or is not bootstrapped.
    #[error("the engine could not be started: {0}")]
    Engine(#[from] EngineError),

    /// A listener could not be bound.
    #[error("{what} could not listen on {addr}: {source}")]
    Bind {
        /// Which listener: `gRPC` or `HTTP`.
        what: &'static str,
        /// The address asked for.
        addr: SocketAddr,
        /// What the system said.
        #[source]
        source: std::io::Error,
    },

    /// The call was made outside a tokio runtime.
    #[error("a server is started inside a tokio runtime")]
    NoRuntime,

    /// One of the two servers failed while it served; says which and
    /// how.
    #[error("{0}")]
    Serve(String),
}

/// The result of starting or running a server.
pub type Result<T> = core::result::Result<T, ServerError>;

/// The API feeds its streams from the engine's broadcast, and needs no
/// sink of its own.
struct NoSink;

impl NoticeSink for NoSink {
    fn send(&self, _id: NoticeId, _notice: &Notice) {}
}

/// Starts servers. See the [module documentation](self).
#[derive(Clone, Copy, Debug)]
pub struct ApiServer;

/// What became of a server that failed while it served.
#[derive(Debug, Default)]
struct Failure {
    failed: Shutdown,
    why: Mutex<Option<String>>,
}

impl Failure {
    fn set(&self, why: String) {
        tracing::error!("{why}");
        self.why
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert(why);
        self.failed.trigger();
    }

    fn get(&self) -> Option<String> {
        self.why
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ApiServer {
    /// Starts a server as `config` says, on the store it names. See the
    /// [module documentation](self).
    ///
    /// Must be called inside a tokio runtime, on which the engine and
    /// both servers then run.
    ///
    /// # Errors
    ///
    /// * [`ServerError::Config`] if the configuration breaks a rule of
    ///   [`ApiConfig::validate`], or asks for TLS.
    /// * [`ServerError::Engine`] if the store cannot be opened or is
    ///   not bootstrapped.
    /// * [`ServerError::Bind`] if an address cannot be listened on.
    /// * [`ServerError::NoRuntime`] outside a tokio runtime.
    pub fn start(config: ApiConfig) -> Result<ApiServerHandle> {
        Self::check(&config)?;
        let store = open_store(&config.engine)?;
        Self::start_on(config, store)
    }

    /// As [`start`](Self::start), on a `store` that is open already:
    /// for a store in memory, which is bootstrapped by whoever made it.
    /// `config.engine.store` is not looked at.
    ///
    /// # Errors
    ///
    /// As [`start`](Self::start).
    pub fn start_on(config: ApiConfig, store: Arc<dyn KvStore>) -> Result<ApiServerHandle> {
        Self::start_with(config, store, SystemClock::shared())
    }

    /// As [`start_on`](Self::start_on), with the engine on `clock`
    /// instead of the wall clock: for a runtime embedded in a test,
    /// whose time moves when the test says. With a clock that is not
    /// the wall clock, wake the engine after moving it:
    /// [`EngineHandle::wake`](topsched_engine::EngineHandle::wake).
    ///
    /// # Errors
    ///
    /// As [`start`](Self::start).
    pub fn start_with(
        config: ApiConfig,
        store: Arc<dyn KvStore>,
        clock: SharedClock,
    ) -> Result<ApiServerHandle> {
        Self::check(&config)?;
        let grpc_addr = config.grpc_socket_addr()?;
        let http_addr = config.http_socket_addr()?;

        // The engine: started, it has loaded its mirror.
        let engine = Engine::start(
            config.engine.clone(),
            Arc::clone(&store),
            clock,
            Arc::new(NoSink),
        )?;
        let node = config.engine.node_id.clone();
        let state = ApiState::new(engine, store, config)?;
        tracing::info!(
            node,
            mirror_revision = state.view().revision().get(),
            "the engine has loaded its mirror"
        );

        // The listeners. An engine nobody holds a handle to stops, so
        // a failure from here on leaves nothing running.
        let grpc_listener = bind("gRPC", grpc_addr)?;
        let http_listener = bind("HTTP", http_addr)?;
        let local = |what, listener: &TcpListener, addr| {
            listener
                .local_addr()
                .map_err(|source| ServerError::Bind { what, addr, source })
        };
        let grpc_addr = local("gRPC", &grpc_listener, grpc_addr)?;
        let http_addr = local("HTTP", &http_listener, http_addr)?;

        let accepting = Shutdown::new();
        let failure = Arc::new(Failure::default());
        let ended = |what: &'static str, accepting: Shutdown, failure: Arc<Failure>| {
            move |served: core::result::Result<(), String>| match served {
                Err(error) => failure.set(format!("the {what} server failed: {error}")),
                Ok(()) if !accepting.is_triggered() => {
                    failure.set(format!("the {what} server ended by itself"));
                }
                Ok(()) => {}
            }
        };

        let grpc_routes = grpc::router(state.clone());
        let grpc_task = {
            let (stop, ended) = (
                accepting.clone(),
                ended("gRPC", accepting.clone(), failure.clone()),
            );
            tokio::spawn(async move {
                let incoming = TcpIncoming::from(grpc_listener).with_nodelay(Some(true));
                let served = tonic::transport::Server::builder()
                    .add_routes(grpc_routes)
                    .serve_with_incoming_shutdown(incoming, async move { stop.wait().await })
                    .await;
                ended(served.map_err(|error| error.to_string()));
            })
        };
        let http_router = rest::router(state.clone());
        let http_task = {
            let (stop, ended) = (
                accepting.clone(),
                ended("HTTP", accepting.clone(), failure.clone()),
            );
            tokio::spawn(async move {
                let listener = http_listener.tap_io(|stream| {
                    let _ = stream.set_nodelay(true);
                });
                let served = axum::serve(listener, http_router)
                    .with_graceful_shutdown(async move { stop.wait().await })
                    .await;
                ended(served.map_err(|error| error.to_string()));
            })
        };
        tracing::info!(node, grpc = %grpc_addr, http = %http_addr, "serving");

        Ok(ApiServerHandle {
            inner: Arc::new(Inner {
                state,
                grpc_addr,
                http_addr,
                accepting,
                tasks: Mutex::new(vec![("gRPC", grpc_task), ("HTTP", http_task)]),
                failure,
                report: tokio::sync::Mutex::new(None),
            }),
        })
    }

    fn check(config: &ApiConfig) -> Result<()> {
        config.validate()?;
        if config.tls.is_some() {
            return Err(ConfigError(
                "tls: this server does not serve TLS; remove the section and terminate TLS in \
                 front of the server"
                    .into(),
            )
            .into());
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return Err(ServerError::NoRuntime);
        }
        Ok(())
    }
}

/// A listener on `addr`, for the runtime the call is made in.
fn bind(what: &'static str, addr: SocketAddr) -> Result<TcpListener> {
    let bound = || {
        let listener = std::net::TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        TcpListener::from_std(listener)
    };
    bound().map_err(|source| ServerError::Bind { what, addr, source })
}

/// What stopping a server came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerShutdownReport {
    /// How many requests were in flight when the server began to stop.
    pub in_flight: usize,
    /// Whether all of them were answered within the grace period. If
    /// not, those left were answered that the server is unavailable.
    pub drained: bool,
    /// The servers whose connections had still not closed after that,
    /// and were cut off: `gRPC`, `HTTP`. Empty if all closed.
    pub cut: Vec<&'static str>,
    /// What stopping the engine came to.
    pub engine: ShutdownReport,
    /// How long it all took.
    pub took: Duration,
}

impl ServerShutdownReport {
    /// Whether everything ended by itself: every request answered,
    /// every connection closed, every task of the engine joined.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.drained && self.cut.is_empty() && self.engine.is_clean()
    }
}

struct Inner {
    state: ApiState,
    grpc_addr: SocketAddr,
    http_addr: SocketAddr,
    /// Triggered to make both servers stop accepting.
    accepting: Shutdown,
    tasks: Mutex<Vec<(&'static str, JoinHandle<()>)>>,
    failure: Arc<Failure>,
    /// What the shutdown came to, once it has been run.
    report: tokio::sync::Mutex<Option<ServerShutdownReport>>,
}

impl Drop for Inner {
    /// A server nobody holds a handle to stops, at once and without
    /// ceremony: its tasks are cut, and with them go the last handles
    /// of its engine.
    fn drop(&mut self) {
        self.state.lifecycle.drain();
        self.accepting.trigger();
        self.state.lifecycle.end_streams();
        for (_, task) in self
            .tasks
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
        {
            task.abort();
        }
    }
}

/// A running server. Clones are handles to the same server, which
/// stops when [`shutdown`](Self::shutdown) is called and, without
/// ceremony, when the last handle is dropped.
#[derive(Clone)]
pub struct ApiServerHandle {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for ApiServerHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiServerHandle")
            .field("grpc", &self.inner.grpc_addr)
            .field("http", &self.inner.http_addr)
            .finish_non_exhaustive()
    }
}

impl ApiServerHandle {
    /// The address the gRPC server listens on.
    #[must_use]
    pub fn local_grpc_addr(&self) -> SocketAddr {
        self.inner.grpc_addr
    }

    /// The address the HTTP server listens on.
    #[must_use]
    pub fn local_http_addr(&self) -> SocketAddr {
        self.inner.http_addr
    }

    /// What the server's handlers hold: the engine, the store, the
    /// settings.
    #[must_use]
    pub fn state(&self) -> &ApiState {
        &self.inner.state
    }

    /// The first step of [`shutdown`](Self::shutdown) alone: the server
    /// says it is going, and goes on serving. For taking it out of a
    /// load balancer ahead of stopping it.
    pub fn drain(&self) {
        self.inner.state.lifecycle.drain();
    }

    /// Waits until one of the two servers fails while it serves; never
    /// returns if neither does.
    pub async fn failed(&self) {
        self.inner.failure.failed.wait().await;
    }

    /// Which server failed and how, if one did.
    #[must_use]
    pub fn failure(&self) -> Option<String> {
        self.inner.failure.get()
    }

    /// Stops the server the way a crash would, as far as one process
    /// can do that to itself: both servers and the engine are aborted
    /// where they stand, as [`EngineHandle::abort`] does it. Nothing is
    /// drained and nothing handed over: requests in flight get no
    /// answer, streams break off, and the engine keeps its lease until
    /// it runs out.
    ///
    /// Connections that were open are closed by tasks of their own,
    /// shortly after the call returns. For tests of what follows a
    /// crash.
    ///
    /// [`EngineHandle::abort`]: topsched_engine::EngineHandle::abort
    pub async fn abort(&self) {
        let inner = &self.inner;
        let tasks: Vec<_> = inner
            .tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
            .collect();
        for (_, task) in &tasks {
            task.abort();
        }
        inner.state.engine.abort().await;
        // What the connections still serve ends with them.
        inner.state.lifecycle.drain();
        inner.accepting.trigger();
        inner.state.lifecycle.cut_requests();
        inner.state.lifecycle.end_streams();
        for (_, task) in tasks {
            let _ = task.await;
        }
    }

    /// Stops the server, in the five steps of the
    /// [module documentation](self#stopping), and says what it came to.
    /// Calling it again, or from another handle meanwhile, waits for
    /// the same shutdown and returns the same report.
    pub async fn shutdown(&self) -> ServerShutdownReport {
        let inner = &self.inner;
        let mut done = inner.report.lock().await;
        if let Some(report) = &*done {
            return report.clone();
        }
        let started = Instant::now();
        let lifecycle = &inner.state.lifecycle;
        let grace = Duration::from_millis(inner.state.config.engine.shutdown_grace.as_millis());
        let deadline = tokio::time::Instant::now() + grace;

        // 1. It says it is going. The health service is told by a task
        //    of its own: let it run.
        lifecycle.drain();
        tokio::task::yield_now().await;

        // 2. No more connections.
        inner.accepting.trigger();

        // 3. The requests in flight.
        let in_flight = lifecycle.in_flight().count();
        let drained = tokio::time::timeout_at(deadline, lifecycle.in_flight().idle())
            .await
            .is_ok();
        if !drained {
            tracing::warn!(
                left = lifecycle.in_flight().count(),
                "requests were still in flight when the grace period ended; they are answered \
                 that the server is unavailable"
            );
            lifecycle.cut_requests();
        }

        // 4. The streams, and with them the connections.
        lifecycle.end_streams();
        let closing = deadline.max(tokio::time::Instant::now() + STREAM_CLOSE.min(grace));
        let tasks: Vec<_> = inner
            .tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
            .collect();
        let mut cut = Vec::new();
        for (what, mut task) in tasks {
            if tokio::time::timeout_at(closing, &mut task).await.is_err() {
                task.abort();
                let _ = task.await;
                cut.push(what);
            }
        }
        if !cut.is_empty() {
            tracing::warn!(
                ?cut,
                "connections were still open when the grace period ended"
            );
        }

        // 5. The engine.
        let engine = inner.state.engine.shutdown().await;

        let report = ServerShutdownReport {
            in_flight,
            drained,
            cut,
            engine,
            took: started.elapsed(),
        };
        tracing::info!(clean = report.is_clean(), took = ?report.took, "the server has stopped");
        *done = Some(report.clone());
        report
    }
}

/// Runs a server until the process is asked to end: reads the
/// configuration at `config_path`, with the overrides of the
/// environment; sets up logging; starts the server; and on SIGTERM or
/// SIGINT shuts it down.
///
/// # Errors
///
/// As [`ApiConfig::load`] and [`ApiServer::start`];
/// [`ServerError::Engine`] if logging or the signal handlers cannot be
/// set up; and [`ServerError::Serve`] if one of the two servers failed
/// while it served, after the rest has been shut down.
pub async fn run(config_path: impl AsRef<Path>) -> Result<()> {
    let config = ApiConfig::load(config_path)?;
    let _telemetry = init_tracing(&config.engine.telemetry)?;
    // Before the server: a signal that comes while it starts is not
    // lost, and stops it as soon as it has.
    let stop = Shutdown::new();
    let signals = install_signal_handlers(stop.clone())?;
    let served = serve_until(config, stop).await;
    signals.abort();
    served
}

/// Starts a server as `config` says and serves until `stop` is
/// triggered, then shuts it down: [`run`], without the file, the
/// logging and the signals.
///
/// # Errors
///
/// As [`ApiServer::start`], and [`ServerError::Serve`] if one of the
/// two servers failed while it served.
pub async fn serve_until(config: ApiConfig, stop: Shutdown) -> Result<()> {
    let server = ApiServer::start(config)?;
    tokio::select! {
        () = stop.wait() => tracing::info!("asked to stop"),
        () = server.failed() => {}
    }
    server.shutdown().await;
    match server.failure() {
        Some(why) => Err(ServerError::Serve(why)),
        None => Ok(()),
    }
}
