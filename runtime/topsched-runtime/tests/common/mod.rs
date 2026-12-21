//! Fixtures shared by the client's tests: a cluster to bootstrap,
//! servers to call, a layer that injects faults and a proxy that cuts
//! connections.

#![allow(dead_code, unused_imports)]

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::sync::{broadcast, oneshot};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::service::Routes;

use topsched_runtime::api::grpc;
use topsched_runtime::api::service::BootstrapRequest;
use topsched_runtime::api::streams::{
    DecisionFeed, FeedOptions, NoticeFeed, NoticeItem as FedNotice, StoreTenants,
};
use topsched_runtime::api::Limits;
use topsched_runtime::client::{ClientConfig, RetryPolicy, RuntimeClient};
use topsched_runtime::core::model::constraints::{
    Constraints, GpuSelector, Preferences, SparePolicy,
};
use topsched_runtime::core::model::gpu::GpuModel;
use topsched_runtime::core::model::tenancy::Project;
use topsched_runtime::core::model::workload::{LifecyclePolicy, WorkloadKind};
use topsched_runtime::core::topology::generators::{GeneratorSpec, HgxSuperpodParams};
use topsched_runtime::core::topology::TopologySpec;
use topsched_runtime::prelude::*;

pub mod chaos;
pub mod invariants;
pub mod proxy;

pub use chaos::{Chaos, Fault, Plan};
pub use invariants::{assert_invariants, expect_invariants, Stored};
pub use proxy::Proxy;

pub const H100: GpuModel = GpuModel::H100Sxm;

pub const VIEWER_TOKEN: &str = "viewer-token-7f3a";
pub const USER_TOKEN: &str = "user-token-91bc";
pub const ADMIN_TOKEN: &str = "admin-token-c2e8";

// ---------------------------------------------------------------------
// A cluster
// ---------------------------------------------------------------------

pub fn tenant_id(name: &str) -> TenantId {
    name.parse().unwrap()
}

pub fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

/// Queue `id` of tenant `acme`, project `research`: guaranteed 16
/// H100s, allowed 32.
pub fn queue(id: &str) -> Queue {
    let of = |gpus: u32| BTreeMap::from([(H100, gpus)]);
    Queue::new(
        id.parse().unwrap(),
        tenant_id("acme"),
        "research".parse().unwrap(),
        1,
        Quota::new(of(16), of(32)).unwrap(),
        ["low", "normal", "high"]
            .map(|name| name.parse().unwrap())
            .to_vec(),
        Some("pool".to_owned()),
    )
    .unwrap()
}

/// The cluster of the tests: two scalable units of two HGX nodes, 32
/// H100s; the tenant `acme`; the queues `a` and `b`; three classes.
pub fn cluster() -> BootstrapRequest {
    let class = |name: &str, value, preemptible: bool| PriorityClass {
        name: name.parse().unwrap(),
        value,
        preemptible,
        can_preempt: !preemptible,
    };
    BootstrapRequest {
        topology: TopologySpec::Generated {
            generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
                num_sus: 2,
                nodes_per_su: 2,
                ..HgxSuperpodParams::default()
            }),
        },
        tenants: vec![Tenant {
            id: tenant_id("acme"),
            display_name: "ACME".into(),
        }],
        projects: vec![Project {
            id: "research".parse().unwrap(),
            tenant: tenant_id("acme"),
        }],
        queues: vec![queue("a"), queue("b")],
        classes: vec![
            class("low", 100, true),
            class("normal", 200, true),
            class("high", 1_000, false),
        ],
        policy_toml: String::new(),
    }
}

/// A store in memory, bootstrapped with [`cluster`].
pub fn bootstrapped() -> Arc<MemoryStore> {
    let cluster = cluster();
    let store = Arc::new(MemoryStore::default());
    bootstrap(
        &*store,
        &cluster.topology,
        &cluster.tenants,
        &cluster.queues,
        &cluster.classes,
        &PolicyConfig::default(),
    )
    .unwrap();
    store
}

fn workload(
    id: &str,
    kind: WorkloadKind,
    class: &str,
    role: RoleSet,
    lifecycle: LifecyclePolicy,
) -> Workload {
    Workload::new(
        wid(id),
        tenant_id("acme"),
        "research".parse().unwrap(),
        "a".parse().unwrap(),
        class.parse().unwrap(),
        kind,
        vec![role],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        lifecycle,
        Timestamp::from_millis(1),
    )
    .unwrap()
}

/// A batch workload of `gpus` H100s in queue `a`.
pub fn job(id: &str, gpus: u32) -> Workload {
    workload(
        id,
        WorkloadKind::Batch,
        "normal",
        RoleSet::new("worker", gpus, 1, None, None).unwrap(),
        LifecyclePolicy::default(),
    )
}

/// An inference workload of `replicas` replicas of `gpus` H100s each,
/// scalable from `min` to `max` replicas.
pub fn inference(id: &str, replicas: u32, gpus: u32, min: u32, max: u32) -> Workload {
    workload(
        id,
        WorkloadKind::Inference,
        "high",
        RoleSet::new("server", replicas, gpus, None, None).unwrap(),
        LifecyclePolicy::new(
            false,
            DurationMs::from_millis(60_000),
            Some(min),
            Some(max),
            None,
        )
        .unwrap(),
    )
}

/// A training gang of `replicas` workers of `gpus` H100s each.
pub fn training(id: &str, replicas: u32, gpus: u32) -> Workload {
    workload(
        id,
        WorkloadKind::Training,
        "normal",
        RoleSet::new("worker", replicas, gpus, None, None).unwrap(),
        LifecyclePolicy::default(),
    )
}

pub async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting until {what}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

// ---------------------------------------------------------------------
// Servers
// ---------------------------------------------------------------------

fn sha256_hex(token: &str) -> String {
    Sha256::digest(token.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// A viewer, a user and an administrator, of every tenant.
pub fn tokens() -> AuthMode {
    let entry = |token: &str, subject: &str, role| TokenEntry {
        sha256_hex: sha256_hex(token),
        subject: subject.to_owned(),
        role,
        tenants: Vec::new(),
    };
    AuthMode::StaticTokens {
        tokens: vec![
            entry(VIEWER_TOKEN, "vera", Role::Viewer),
            entry(USER_TOKEN, "uma", Role::User),
            entry(ADMIN_TOKEN, "ada", Role::Admin),
        ],
    }
}

/// The settings of a server for tests: ports of the system's choosing
/// and an engine with short timings on the wall clock.
pub fn quick(node: &str, auth: AuthMode) -> ApiConfig {
    let ms = DurationMs::from_millis;
    let mut config = ApiConfig {
        grpc_addr: "127.0.0.1:0".into(),
        http_addr: "127.0.0.1:0".into(),
        auth,
        ..ApiConfig::default()
    };
    config.engine.node_id = node.to_owned();
    config.engine.cycle.interval = ms(100);
    config.engine.cycle.min_gap = ms(5);
    config.engine.leader.ttl = ms(2_000);
    config.engine.leader.keepalive_every = ms(500);
    config.engine.leader.reaper_every = ms(200);
    config.engine.shutdown_grace = ms(10_000);
    config
}

/// A retry policy for tests: as many attempts as the default, and
/// waits of a few milliseconds.
pub fn brisk() -> RetryPolicy {
    RetryPolicy {
        max_attempts: 5,
        base_delay_ms: 1,
        max_delay_ms: 8,
        jitter: true,
    }
}

/// The settings of a client of the server at `addr`.
pub fn client_config(addr: SocketAddr, token: Option<&str>) -> ClientConfig {
    let mut config = ClientConfig::new(format!("http://{addr}"));
    config.token = token.map(str::to_owned);
    config.retry = brisk();
    config.seed = 1;
    config
}

/// A client of the server at `addr`.
pub async fn client(addr: SocketAddr, token: Option<&str>) -> RuntimeClient {
    RuntimeClient::connect(client_config(addr, token))
        .await
        .expect("a connection")
}

/// A whole server, as `ApiServer` starts it, on a bootstrapped store
/// in memory, with the tokens of [`tokens`].
pub struct Cluster {
    pub server: ApiServerHandle,
    pub store: Arc<MemoryStore>,
}

impl Cluster {
    /// A server called `node`, which leads.
    pub async fn leading(node: &str) -> Self {
        let cluster = Self::start_on(node, bootstrapped());
        let engine = cluster.server.state().engine.clone();
        until("the server's engine leads", || engine.status().leader).await;
        cluster
    }

    /// A server called `node` on `store`.
    pub fn start_on(node: &str, store: Arc<MemoryStore>) -> Self {
        let server = ApiServer::start_on(quick(node, tokens()), store.clone()).unwrap();
        Self { server, store }
    }

    pub fn addr(&self) -> SocketAddr {
        self.server.local_grpc_addr()
    }

    pub async fn client(&self, token: Option<&str>) -> RuntimeClient {
        client(self.addr(), token).await
    }

    pub fn state(&self) -> &ApiState {
        self.server.state()
    }

    /// Waits until workload `id` holds an allocation.
    pub async fn placed(&self, id: &str) {
        let (state, id) = (self.state().clone(), wid(id));
        until(&format!("{id} is placed"), || {
            state
                .view()
                .snapshot
                .allocations()
                .values()
                .any(|allocation| allocation.workload() == &id)
        })
        .await;
    }
}

/// The gRPC API behind a [`Chaos`] layer, on a socket of its own, with
/// everybody an anonymous administrator.
pub struct Chaotic {
    pub addr: SocketAddr,
    pub state: ApiState,
    pub store: Arc<MemoryStore>,
    pub chaos: Chaos,
    stop: Option<oneshot::Sender<()>>,
}

impl Chaotic {
    /// The API over an engine called `node`, with `limits`.
    pub async fn start(node: &str, limits: Limits) -> Self {
        let store = bootstrapped();
        let mut config = quick(node, AuthMode::None);
        config.limits = limits;
        let engine = Engine::start(
            config.engine.clone(),
            store.clone(),
            SystemClock::shared(),
            Arc::new(CollectingSink::new()),
        )
        .unwrap();
        let state = ApiState::new(engine, store.clone(), config).unwrap();
        Self::serve(state, store).await
    }

    /// As [`start`](Self::start), with feeds the test sends into in
    /// the place of the engine's: each keeps `replay` events and lets
    /// a stream fall `buffer` behind.
    pub async fn fed_by_hand(
        node: &str,
        replay: usize,
        buffer: usize,
    ) -> (
        Self,
        broadcast::Sender<DecisionRecord>,
        broadcast::Sender<FedNotice>,
    ) {
        let store = bootstrapped();
        let config = quick(node, AuthMode::None);
        let engine = Engine::start(
            config.engine.clone(),
            store.clone(),
            SystemClock::shared(),
            Arc::new(CollectingSink::new()),
        )
        .unwrap();
        let mut state = ApiState::new(engine, store.clone(), config).unwrap();
        let options = FeedOptions {
            replay,
            stream_buffer: buffer,
            from_cycle: 0,
        };
        let tenants = StoreTenants::new(store.clone() as Arc<dyn KvStore>);
        let (decisions, decisions_rx) = broadcast::channel(1 << 17);
        let (notices, notices_rx) = broadcast::channel(1 << 17);
        state.decisions = DecisionFeed::decisions(decisions_rx, tenants.clone(), options).unwrap();
        state.notices = NoticeFeed::notices(notices_rx, tenants, options).unwrap();
        (Self::serve(state, store).await, decisions, notices)
    }

    async fn serve(state: ApiState, store: Arc<MemoryStore>) -> Self {
        let chaos = Chaos::new();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel::<()>();
        // The faults are injected in front of everything: they are the
        // network's, not the server's.
        let routes = Routes::from(
            grpc::router(state.clone())
                .into_axum_router()
                .layer(chaos.layer()),
        );
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_routes(routes)
                .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                    let _ = stopped.await;
                })
                .await
                .unwrap();
        });
        Self {
            addr,
            state,
            store,
            chaos,
            stop: Some(stop),
        }
    }

    /// A client of the server, with `policy` and jitter from `seed`.
    pub async fn client(&self, policy: RetryPolicy, seed: u64) -> RuntimeClient {
        let mut config = client_config(self.addr, None);
        config.retry = policy;
        config.seed = seed;
        RuntimeClient::connect(config).await.expect("a connection")
    }
}

impl Drop for Chaotic {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }
}

// ---------------------------------------------------------------------
// Events to feed by hand
// ---------------------------------------------------------------------

/// How many notices the fixtures put into a cycle.
pub const NOTICES_PER_CYCLE: u64 = 8;

/// Notice `n`: two a unit, four units a cycle.
pub fn notice(n: u64) -> FedNotice {
    (
        NoticeId {
            cycle: n / NOTICES_PER_CYCLE,
            seq: (n % NOTICES_PER_CYCLE) as u32 / 2,
            index: (n % 2) as u32,
        },
        Notice::Warning {
            code: "test".into(),
            detail: format!("notice {n}"),
        },
    )
}

/// How many decisions the fixtures put into a cycle.
pub const DECISIONS_PER_CYCLE: u64 = 3;

/// Decision `n`: three a cycle, each told from the others by its note.
pub fn decision(n: u64) -> DecisionRecord {
    DecisionRecord {
        cycle: n / DECISIONS_PER_CYCLE,
        revision: Revision::new(n),
        policy_fingerprint: 7,
        workload: None,
        kind: DecisionKind::LifecycleAdvanced,
        admission: None,
        scope: None,
        score: None,
        top_reasons: Vec::new(),
        notes: vec![format!("decision {n}")],
    }
}

/// The number of a decision made by [`decision`].
pub fn decision_number(record: &DecisionRecord) -> u64 {
    record.notes[0]
        .strip_prefix("decision ")
        .and_then(|n| n.parse().ok())
        .expect("a decision of the fixtures")
}

/// The number of a notice made by [`notice`].
pub fn notice_number(id: NoticeId) -> u64 {
    id.cycle * NOTICES_PER_CYCLE + u64::from(id.seq) * 2 + u64::from(id.index)
}

// ---------------------------------------------------------------------
// Live runtimes on a manual clock
// ---------------------------------------------------------------------

/// Moves the manual clock the `runtimes` share on by `ms`, and waits
/// until their engines have each taken a step since and have gone
/// quiet: until what became due at the new time has been done.
///
/// An engine whose writes are held takes no step, and is not waited
/// for.
#[cfg(feature = "embedded")]
pub async fn tick(runtimes: &[&topsched_runtime::embedded::LiveRuntime], ms: u64) {
    let steps = |runtimes: &[&topsched_runtime::embedded::LiveRuntime]| -> Vec<u64> {
        runtimes
            .iter()
            .map(|runtime| runtime.engine().steps())
            .collect()
    };
    let before = steps(runtimes);
    runtimes[0]
        .advance(ms)
        .expect("the runtimes are on a manual clock");
    // Each engine was woken: a step each.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let now = steps(runtimes);
        let stepped = runtimes
            .iter()
            .zip(before.iter().zip(&now))
            .all(|(runtime, (before, now))| now > before || runtime.writes_paused());
        if stepped || tokio::time::Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(Duration::from_micros(200)).await;
    }
    // And then quiet: the agent's signals of this moment are in, and
    // the steps they caused are done. (The signals themselves may
    // wait in the inbox for the next cycle, which is not due before
    // the clock has moved again.)
    let mut last = steps(runtimes);
    let mut quiet = 0;
    let deadline = tokio::time::Instant::now() + Duration::from_millis(250);
    while quiet < 2 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(1)).await;
        let now = steps(runtimes);
        if now == last {
            quiet += 1;
        } else {
            quiet = 0;
        }
        last = now;
    }
}
