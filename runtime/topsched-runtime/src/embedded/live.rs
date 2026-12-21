//! [`LiveRuntime`]: the runtime layer for real, inside one process.
//!
//! An [`ApiServer`] with its engine, listening on loopback sockets, on
//! a store in memory or in a redb file; bootstrapped, if a
//! [`BootstrapBundle`] is given; and with an [`AutoAgent`] driven
//! beside it, if a behaviour is given, so that what the scheduler
//! places also starts, runs and ends. Everything a client can do to a
//! deployed scheduler it can do to this one, over the same
//! connections.
//!
//! ```no_run
//! use topsched_runtime::embedded::{AgentBehaviour, LiveConfig, LiveRuntime};
//! use topsched_runtime::testing::{BootstrapBundle, ClusterPreset};
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let runtime = LiveRuntime::start(LiveConfig {
//!     bundle: Some(BootstrapBundle::standard(ClusterPreset::HgxSu)),
//!     agent: Some(AgentBehaviour::default()),
//!     ..LiveConfig::default()
//! })
//! .await?;
//! let client = runtime.client().await?;
//! assert_eq!(client.cluster_status().await?.topology.gpu_count, 256);
//! runtime.shutdown().await;
//! # Ok(())
//! # }
//! ```
//!
//! # Starting
//!
//! [`LiveRuntime::start`] opens the store, bootstraps it with the
//! bundle, starts the server with
//! [`ApiServer::start_with`] on the store and the chosen clock, and
//! starts the agent. It returns once the servers listen and the
//! engine leads, so that the first call a test makes is answered and
//! the first workload it hands in is decided on.
//!
//! The store is bootstrapped *before* the server starts: an engine
//! does not start on a store without a cluster. A bootstrap writes
//! nothing that is there already, so a runtime started again on a redb
//! file that holds a cluster finds it as it was left.
//!
//! # The agent
//!
//! The agent is driven by a task that ticks it every few
//! milliseconds: it is shown the allocations in the leading engine's
//! [mirror view](topsched_engine::EngineHandle::mirror_view) and the
//! notices the engines sent, and its signals go to the leader. A
//! [pair](LiveRuntime::start_pair) has one agent between its two
//! servers, as two schedulers have one cluster: it goes on when one
//! of them goes.
//!
//! A signal that was in the inbox of an engine that is
//! [killed](LiveRuntime::kill) is lost with it. The agent does not
//! send it again; the scheduler's own lifecycle timeouts, in the
//! policy, roll such an allocation back.
//!
//! # Time
//!
//! With [`LiveClock::System`] the engine runs on the wall clock. With
//! [`LiveClock::Manual`] its time stands still until
//! [`LiveRuntime::advance`] moves it: leases run out, cycles come due
//! and the agent's delays pass only then. The servers themselves, and
//! their timeouts, are always in real time.

use std::collections::VecDeque;
use std::fmt;
use std::net::SocketAddr;
#[cfg(feature = "redb")]
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::sync::broadcast::{self, error::TryRecvError};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use topsched_api::{
    ApiConfig, ApiServer, ApiServerHandle, AuthMode, Role, ServerShutdownReport, TokenEntry,
};
use topsched_engine::engine::ENGINE_STORE_LIMITS;
use topsched_engine::topsched_core::prelude::{
    Clock, DurationMs, ManualClock, Notice, Revision, Signal, Timestamp,
};
use topsched_engine::{EngineError, EngineHandle, NoticeId, SharedClock, SystemClock};
use topsched_store::{KvStore, MemoryStore};

use super::agent::{AgentBehaviour, AgentEvent, AgentStats, AutoAgent};
use super::stepped::SteppedRuntime;
use super::Result;
use crate::testing::BootstrapBundle;

/// The address a server is given unless its configuration names one:
/// loopback, and a port the system chooses.
const LOOPBACK: &str = "127.0.0.1:0";

/// How often the agent is ticked, in real time.
const AGENT_TICK: Duration = Duration::from_millis(5);

/// How long [`LiveRuntime::start`] waits for an engine to lead.
const READY_WAIT: Duration = Duration::from_secs(5);

/// How long [`LiveRuntime::kill`] waits for what the server left
/// behind to let go of the store.
const RELEASE_WAIT: Duration = Duration::from_secs(5);

/// Where a [`LiveRuntime`] keeps the cluster state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LiveStore {
    /// In memory: gone with the runtime. The default.
    #[default]
    Memory,
    /// In a redb database file, which is created if it is not there
    /// and outlives the runtime.
    #[cfg(feature = "redb")]
    Redb {
        /// The database file.
        path: PathBuf,
    },
}

/// The clock a [`LiveRuntime`]'s engine runs on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LiveClock {
    /// The wall clock. The default.
    #[default]
    System,
    /// A clock that shows [`SteppedRuntime::START`] and moves only
    /// when [`LiveRuntime::advance`] moves it.
    Manual,
}

/// The settings of a [`LiveRuntime`].
#[derive(Clone, Debug, Default)]
pub struct LiveConfig {
    /// The API server's and its engine's settings.
    ///
    /// An address that is left at [`ApiConfig`]'s default is replaced
    /// by `127.0.0.1:0`: loopback, on a port the system chooses.
    /// `api.engine.store` is not looked at; [`store`](Self::store)
    /// says where the state is kept.
    pub api: ApiConfig,
    /// Where the cluster state is kept.
    pub store: LiveStore,
    /// The cluster to bootstrap the store with before the server
    /// starts. Without one the store must hold a cluster already.
    pub bundle: Option<BootstrapBundle>,
    /// How the agent behaves; without it there is no agent, and
    /// whoever drives the runtime sends the signals.
    pub agent: Option<AgentBehaviour>,
    /// The clock the engine runs on.
    pub clock: LiveClock,
    /// A bearer token for the runtime's own
    /// [`client`](LiveRuntime::client). If one is given the server
    /// asks for tokens, and takes this one as an administrator's
    /// beside whatever tokens `api.auth` lists. Without one the client
    /// presents nothing, which is enough when `api.auth` is
    /// [`AuthMode::None`].
    pub admin_token: Option<String>,
}

/// One server of a runtime or a pair, as the agent's driver knows it.
struct Member {
    node: String,
    engine: EngineHandle,
    notices: broadcast::Receiver<(NoticeId, Notice)>,
}

/// What the servers of a runtime or a pair share: the clock, and the
/// agent with its driver.
struct Group {
    clock: SharedClock,
    manual: Option<Arc<ManualClock>>,
    members: Mutex<Vec<Member>>,
    /// Wakes the agent's driver ahead of its next tick.
    wake: Notify,
    agent: Mutex<Option<JoinHandle<()>>>,
    stats: Mutex<AgentStats>,
}

impl Group {
    fn members(&self) -> std::sync::MutexGuard<'_, Vec<Member>> {
        self.members.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes `node` out of the group. The agent stops with the last.
    fn leave(&self, node: &str) {
        let mut members = self.members();
        members.retain(|member| member.node != node);
        if members.is_empty() {
            let task = self
                .agent
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(task) = task {
                task.abort();
            }
        }
    }

    /// One tick of the agent: what the engines show it in, its signals
    /// out to the leader.
    fn tick(&self, agent: &mut AutoAgent, state: &mut DriverState) {
        let now = self.clock.now();
        let mut events = Vec::new();
        let leader = {
            let mut members = self.members();
            let leader = members
                .iter()
                .find(|member| member.engine.status().leader)
                .map(|member| member.engine.clone());
            // The cluster as the leader has it; as anybody has it, if
            // nobody leads.
            let shows = leader
                .clone()
                .or_else(|| members.first().map(|member| member.engine.clone()));
            if let Some(engine) = shows {
                let view = engine.mirror_view();
                if state.revision != Some(view.revision()) {
                    state.revision = Some(view.revision());
                    events = agent.observe(&view);
                }
            }
            for member in members.iter_mut() {
                loop {
                    match member.notices.try_recv() {
                        Ok((_, notice)) => events.push(AgentEvent::Notice(notice)),
                        // What it missed, it sees in the states.
                        Err(TryRecvError::Lagged(_)) => {}
                        Err(TryRecvError::Empty | TryRecvError::Closed) => break,
                    }
                }
            }
            leader
        };
        state.backlog.extend(agent.tick(now, &events));
        if let Some(leader) = leader {
            while let Some(signal) = state.backlog.pop_front() {
                // No room, or it is stopping: the signal waits.
                if let Err(dropped) = leader.push_signal(signal) {
                    state.backlog.push_front(dropped.0);
                    break;
                }
            }
        }
        *self.stats.lock().unwrap_or_else(PoisonError::into_inner) = agent.stats().clone();
    }
}

/// What the agent's driver keeps between ticks.
#[derive(Default)]
struct DriverState {
    /// The revision of the view the agent was last shown.
    revision: Option<Revision>,
    /// Signals no leader has taken yet, oldest first.
    backlog: VecDeque<Signal>,
}

async fn drive(group: Arc<Group>, mut agent: AutoAgent) {
    let mut state = DriverState::default();
    loop {
        tokio::select! {
            () = group.wake.notified() => {}
            () = tokio::time::sleep(AGENT_TICK) => {}
        }
        group.tick(&mut agent, &mut state);
    }
}

/// A running runtime: an API server and its engine on a store, with
/// an agent beside it. See the [module documentation](self).
///
/// It stops when [`shutdown`](Self::shutdown) or [`kill`](Self::kill)
/// is called and, without ceremony, when it is dropped.
pub struct LiveRuntime {
    node: String,
    server: ApiServerHandle,
    store: Arc<dyn KvStore>,
    group: Arc<Group>,
    /// What the runtime's own client presents.
    #[cfg_attr(not(feature = "client"), allow(dead_code))]
    admin_token: Option<String>,
}

impl fmt::Debug for LiveRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveRuntime")
            .field("node", &self.node)
            .field("grpc", &self.grpc_addr())
            .field("http", &self.http_addr())
            .finish_non_exhaustive()
    }
}

impl Drop for LiveRuntime {
    fn drop(&mut self) {
        self.group.leave(&self.node);
    }
}

/// The SHA-256 of `token`, as a token entry spells it.
fn sha256_hex(token: &str) -> String {
    Sha256::digest(token.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The server's settings as a runtime uses them: loopback addresses
/// unless others are set, and the administrator's token among the
/// tokens.
fn prepared(mut api: ApiConfig, admin_token: Option<&str>) -> ApiConfig {
    let unset = ApiConfig::default();
    if api.grpc_addr == unset.grpc_addr {
        api.grpc_addr = LOOPBACK.to_owned();
    }
    if api.http_addr == unset.http_addr {
        api.http_addr = LOOPBACK.to_owned();
    }
    if let Some(token) = admin_token {
        let entry = TokenEntry {
            sha256_hex: sha256_hex(token),
            subject: "embedded-admin".to_owned(),
            role: Role::Admin,
            tenants: Vec::new(),
        };
        let mut tokens = match api.auth {
            AuthMode::None => Vec::new(),
            AuthMode::StaticTokens { tokens } => tokens,
        };
        match tokens
            .iter_mut()
            .find(|known| known.sha256_hex == entry.sha256_hex)
        {
            Some(known) => *known = entry,
            None => tokens.push(entry),
        }
        api.auth = AuthMode::StaticTokens { tokens };
    }
    api
}

/// `addr` with its port left to the system: for the second server of
/// a pair, which cannot listen where the first does.
fn any_port(addr: &str) -> String {
    match addr.parse::<SocketAddr>() {
        Ok(mut addr) => {
            addr.set_port(0);
            addr.to_string()
        }
        Err(_) => addr.to_owned(),
    }
}

fn open(store: &LiveStore) -> Result<Arc<dyn KvStore>> {
    match store {
        LiveStore::Memory => Ok(Arc::new(
            MemoryStore::new(ENGINE_STORE_LIMITS).map_err(EngineError::from)?,
        )),
        #[cfg(feature = "redb")]
        LiveStore::Redb { path } => {
            let Some(path) = path.to_str() else {
                return Err(super::EmbeddedError::Config(format!(
                    "store: the path {} is not UTF-8",
                    path.display()
                )));
            };
            let config = topsched_engine::EngineConfig {
                store: topsched_engine::config::StoreBackend::Redb {
                    path: path.to_owned(),
                    checkpoint_every: topsched_engine::config::DEFAULT_CHECKPOINT_EVERY,
                },
                ..topsched_engine::EngineConfig::default()
            };
            Ok(topsched_engine::open_store(&config)?)
        }
    }
}

impl LiveRuntime {
    /// Starts a runtime as `config` says, and returns once it is
    /// ready: the servers listen and the engine leads. See the
    /// [module documentation](self#starting).
    ///
    /// An engine that does not come to lead within five seconds is
    /// not waited for longer, and the runtime is returned as it is: on
    /// a store whose lease a [killed](Self::kill) engine still holds,
    /// or with a manual clock on which the lease never runs out,
    /// nobody leads until time has moved on. [`leads`](Self::leads)
    /// tells.
    ///
    /// Must be called inside a tokio runtime.
    ///
    /// # Errors
    ///
    /// * [`EmbeddedError::Engine`](super::EmbeddedError::Engine) if the store cannot be opened or
    ///   bootstrapped, or holds no cluster and no bundle is given.
    /// * [`EmbeddedError::Server`](super::EmbeddedError::Server) as [`ApiServer::start_with`]: the
    ///   settings are invalid, or an address cannot be listened on.
    pub async fn start(config: LiveConfig) -> Result<Self> {
        let (group, store) = Self::prepare(&config)?;
        let api = prepared(config.api, config.admin_token.as_deref());
        let runtime = Self::start_node(api, store, group, config.admin_token)?;
        runtime.start_agent(config.agent);
        runtime.ready().await;
        Ok(runtime)
    }

    /// Starts two servers on one store, as two schedulers of one
    /// cluster: for tests of what happens when the one that leads
    /// goes. Their node IDs are `api.engine.node_id` with `-a` and
    /// `-b` after it; each has its own engine and its own sockets, the
    /// second on ports the system chooses; they share the store, the
    /// clock and the agent.
    ///
    /// Returns once both listen and one of them leads, as
    /// [`start`](Self::start) does. Which one leads is not said:
    /// [`leads`](Self::leads) tells.
    ///
    /// # Errors
    ///
    /// As [`start`](Self::start).
    pub async fn start_pair(config: LiveConfig) -> Result<(Self, Self)> {
        let (group, store) = Self::prepare(&config)?;
        let api = prepared(config.api, config.admin_token.as_deref());
        let node = api.engine.node_id.clone();

        let mut first = api.clone();
        first.engine.node_id = format!("{node}-a");
        let mut second = api;
        second.engine.node_id = format!("{node}-b");
        second.grpc_addr = any_port(&second.grpc_addr);
        second.http_addr = any_port(&second.http_addr);

        let token = config.admin_token;
        let first = Self::start_node(first, store.clone(), group.clone(), token.clone())?;
        let second = Self::start_node(second, store, group, token)?;
        first.start_agent(config.agent);
        first.ready().await;
        Ok((first, second))
    }

    /// The store, opened and bootstrapped, and the group its servers
    /// will be in.
    fn prepare(config: &LiveConfig) -> Result<(Arc<Group>, Arc<dyn KvStore>)> {
        let store = open(&config.store)?;
        if let Some(bundle) = &config.bundle {
            bundle.apply(&*store)?;
        }
        let (clock, manual) = match config.clock {
            LiveClock::System => (SystemClock::shared(), None),
            LiveClock::Manual => {
                let manual = Arc::new(ManualClock::new(SteppedRuntime::START));
                (manual.clone() as SharedClock, Some(manual))
            }
        };
        let group = Arc::new(Group {
            clock,
            manual,
            members: Mutex::new(Vec::new()),
            wake: Notify::new(),
            agent: Mutex::new(None),
            stats: Mutex::new(AgentStats::default()),
        });
        Ok((group, store))
    }

    fn start_node(
        api: ApiConfig,
        store: Arc<dyn KvStore>,
        group: Arc<Group>,
        admin_token: Option<String>,
    ) -> Result<Self> {
        let node = api.engine.node_id.clone();
        let server = ApiServer::start_with(api, store.clone(), group.clock.clone())?;
        let engine = server.state().engine.clone();
        group.members().push(Member {
            node: node.clone(),
            notices: engine.subscribe_notices(),
            engine,
        });
        Ok(Self {
            node,
            server,
            store,
            group,
            admin_token,
        })
    }

    /// Starts the agent's driver, if there is to be an agent.
    fn start_agent(&self, behaviour: Option<AgentBehaviour>) {
        if let Some(behaviour) = behaviour {
            let task = tokio::spawn(drive(self.group.clone(), AutoAgent::new(behaviour)));
            *self
                .group
                .agent
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(task);
        }
    }

    /// Waits until an engine of the group leads, for [`READY_WAIT`]
    /// at most.
    async fn ready(&self) {
        let deadline = tokio::time::Instant::now() + READY_WAIT;
        while tokio::time::Instant::now() < deadline {
            let led = self
                .group
                .members()
                .iter()
                .any(|member| member.engine.status().leader);
            if led {
                return;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }

    // -- Looking at it -------------------------------------------------

    /// The node ID of the runtime's engine.
    #[must_use]
    pub fn node_id(&self) -> &str {
        &self.node
    }

    /// The address the gRPC server listens on.
    #[must_use]
    pub fn grpc_addr(&self) -> SocketAddr {
        self.server.local_grpc_addr()
    }

    /// The address the HTTP server listens on.
    #[must_use]
    pub fn http_addr(&self) -> SocketAddr {
        self.server.local_http_addr()
    }

    /// The store. Whoever holds a clone of it keeps it open: let go of
    /// it before a redb file is opened again.
    #[must_use]
    pub fn store(&self) -> Arc<dyn KvStore> {
        self.store.clone()
    }

    /// The API server, for what the runtime has no method for.
    #[must_use]
    pub fn server(&self) -> &ApiServerHandle {
        &self.server
    }

    /// The engine.
    #[must_use]
    pub fn engine(&self) -> &EngineHandle {
        &self.server.state().engine
    }

    /// Whether this runtime's engine leads, as of its last step.
    #[must_use]
    pub fn leads(&self) -> bool {
        self.engine().status().leader
    }

    /// The time on the clock the engine runs on.
    #[must_use]
    pub fn now(&self) -> Timestamp {
        self.group.clock.now()
    }

    /// Moves a [manual](LiveClock::Manual) clock on by `ms`
    /// milliseconds, and wakes the engines and the agent to see what
    /// is due now. Returns the time the clock shows then; `None`, and
    /// nothing happens, if the runtime is on the wall clock.
    pub fn advance(&self, ms: u64) -> Option<Timestamp> {
        let manual = self.group.manual.as_ref()?;
        let now = manual.advance(DurationMs::from_millis(ms));
        for member in self.group.members().iter() {
            member.engine.wake();
        }
        self.group.wake.notify_one();
        Some(now)
    }

    /// What the agent has sent so far; nothing, without an agent.
    #[must_use]
    pub fn agent_stats(&self) -> AgentStats {
        self.group
            .stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// A client of the runtime's gRPC server, as an administrator: it
    /// presents [`LiveConfig::admin_token`], if one was given.
    ///
    /// # Errors
    ///
    /// [`EmbeddedError::Client`](super::EmbeddedError::Client) if the client cannot connect.
    #[cfg(feature = "client")]
    pub async fn client(&self) -> Result<crate::client::RuntimeClient> {
        let mut config = crate::client::ClientConfig::new(format!("http://{}", self.grpc_addr()));
        config.token.clone_from(&self.admin_token);
        Ok(crate::client::RuntimeClient::connect(config).await?)
    }

    // -- Stopping it ---------------------------------------------------

    /// Stops the runtime in order, as [`ApiServerHandle::shutdown`]
    /// does: requests in flight are answered, streams are ended, and
    /// the engine gives up the leadership, so that the other of a pair
    /// leads at once. Says what it came to.
    pub async fn shutdown(self) -> ServerShutdownReport {
        let server = self.server.clone();
        drop(self);
        server.shutdown().await
    }

    /// Stops the runtime the way a crash would: its tasks are aborted
    /// where they stand, as [`ApiServerHandle::abort`] does it.
    /// Nothing is drained, no client is told, and **the engine keeps
    /// its lease**: on the store it leaves, nobody leads until the
    /// lease has run out.
    ///
    /// The store is left as the last committed transaction left it.
    /// The call returns once the runtime has let go of it, so that a
    /// redb file can be opened again at once; clones handed out by
    /// [`store`](Self::store) are the caller's to let go of.
    pub async fn kill(self) {
        let server = self.server.clone();
        let store = self.store.clone();
        let alone = self.group.members().len() <= 1;
        drop(self);

        server.abort().await;
        // The connections that were open are closed by tasks of their
        // own, which hold the server's state until they are done.
        let state = Arc::downgrade(&server.state().config);
        drop(server);
        let deadline = tokio::time::Instant::now() + RELEASE_WAIT;
        let held = || state.strong_count() > 0 || (alone && Arc::strong_count(&store) > 1);
        while held() && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
}
