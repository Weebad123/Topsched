//! Fixtures shared by the API's tests: tokens and their hashes, a
//! bootstrapped store with an engine running on it, and a log to read
//! back.

#![allow(dead_code)]

pub mod grpc;
pub mod rest;
pub mod server;

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use topsched_api::config::{ApiConfig, AuthMode, TokenEntry};
use topsched_api::topsched_engine::topsched_core::model::constraints::{
    Constraints, GpuSelector, Preferences, SparePolicy,
};
use topsched_api::topsched_engine::topsched_core::model::gpu::GpuModel;
use topsched_api::topsched_engine::topsched_core::model::workload::{
    LifecyclePolicy, WorkloadKind,
};
use topsched_api::topsched_engine::topsched_core::prelude::*;
use topsched_api::topsched_engine::topsched_core::topology::generators::{
    GeneratorSpec, HgxSuperpodParams,
};
use topsched_api::topsched_engine::topsched_core::topology::TopologySpec;
use topsched_api::topsched_engine::topsched_store::{KvStore, MemoryStore};
use topsched_api::topsched_engine::{
    bootstrap, CollectingSink, Engine, EngineConfig, EngineHandle, ManualClock, SharedClock,
};
use topsched_api::Role;

pub const H100: GpuModel = GpuModel::H100Sxm;

/// The time the tests' engines start at.
pub const NOW: u64 = 36_000_000;

// ---------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------

/// The SHA-256 of `token`, in lower-case hexadecimal.
pub fn sha256_hex(token: &str) -> String {
    Sha256::digest(token.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn tenant_id(name: &str) -> TenantId {
    name.parse().unwrap()
}

/// The entry of `token`, for `subject` with `role`, held to `tenants`.
pub fn entry(token: &str, subject: &str, role: Role, tenants: &[&str]) -> TokenEntry {
    TokenEntry {
        sha256_hex: sha256_hex(token),
        subject: subject.to_owned(),
        role,
        tenants: tenants.iter().map(|name| tenant_id(name)).collect(),
    }
}

pub const VIEWER_TOKEN: &str = "viewer-token-7f3a";
pub const USER_TOKEN: &str = "user-token-91bc";
pub const ACME_USER_TOKEN: &str = "acme-user-token-55d0";
pub const ADMIN_TOKEN: &str = "admin-token-c2e8";

/// A viewer, a user of every tenant, a user of `acme` alone and an
/// administrator.
pub fn tokens() -> AuthMode {
    AuthMode::StaticTokens {
        tokens: vec![
            entry(VIEWER_TOKEN, "vera", Role::Viewer, &[]),
            entry(USER_TOKEN, "uma", Role::User, &[]),
            entry(ACME_USER_TOKEN, "ula", Role::User, &["acme"]),
            entry(ADMIN_TOKEN, "ada", Role::Admin, &[]),
        ],
    }
}

pub fn bearer(token: &str) -> String {
    format!("Bearer {token}")
}

// ---------------------------------------------------------------------
// An engine to stand in front of
// ---------------------------------------------------------------------

/// Queue `id` of tenant `acme`, project `research`: guaranteed 16
/// H100s, allowed 32, classes `low`, `normal` and `high`.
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

/// Queues `a` and `b`.
pub fn queues() -> Vec<Queue> {
    vec![queue("a"), queue("b")]
}

/// `low` (100), `normal` (200) and `high` (1 000, not preemptible).
pub fn classes() -> Vec<PriorityClass> {
    let class = |name: &str, value, preemptible: bool| PriorityClass {
        name: name.parse().unwrap(),
        value,
        preemptible,
        can_preempt: !preemptible,
    };
    vec![
        class("low", 100, true),
        class("normal", 200, true),
        class("high", 1_000, false),
    ]
}

pub fn tenants() -> Vec<Tenant> {
    vec![Tenant {
        id: tenant_id("acme"),
        display_name: "ACME".into(),
    }]
}

/// Two scalable units of two HGX nodes: 32 H100s.
pub fn topology_spec() -> TopologySpec {
    TopologySpec::Generated {
        generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
            num_sus: 2,
            nodes_per_su: 2,
            ..HgxSuperpodParams::default()
        }),
    }
}

/// A store bootstrapped with a cluster of 32 H100s, the tenant `acme`
/// and the queues `a` and `b`.
pub fn bootstrapped() -> Arc<MemoryStore> {
    let store = Arc::new(MemoryStore::default());
    bootstrap(
        &*store,
        &topology_spec(),
        &tenants(),
        &queues(),
        &classes(),
        &PolicyConfig::default(),
    )
    .unwrap();
    store
}

/// A batch workload of `gpus` H100s in queue `a` of tenant `acme`.
pub fn job(id: &str, gpus: u32) -> Workload {
    Workload::new(
        id.parse().unwrap(),
        tenant_id("acme"),
        "research".parse().unwrap(),
        "a".parse().unwrap(),
        "normal".parse().unwrap(),
        WorkloadKind::Batch,
        vec![RoleSet::new("worker", gpus, 1, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        Timestamp::from_millis(NOW),
    )
    .unwrap()
}

/// An engine called `node`, running on a bootstrapped store by a clock
/// the test holds.
pub fn engine(node: &str) -> (EngineHandle, Arc<MemoryStore>, Arc<ManualClock>) {
    let store = bootstrapped();
    let clock = Arc::new(ManualClock::new(Timestamp::from_millis(NOW)));
    let handle = Engine::start(
        engine_config(node),
        store.clone(),
        clock.clone() as SharedClock,
        Arc::new(CollectingSink::new()),
    )
    .unwrap();
    (handle, store, clock)
}

pub fn engine_config(node: &str) -> EngineConfig {
    EngineConfig {
        node_id: node.to_owned(),
        ..EngineConfig::default()
    }
}

/// The API's settings for the engine called `node`, with `auth`.
pub fn api_config(node: &str, auth: AuthMode) -> ApiConfig {
    ApiConfig {
        auth,
        engine: engine_config(node),
        ..ApiConfig::default()
    }
}

pub async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(20);
    while !done() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting until {what}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

// ---------------------------------------------------------------------
// The log
// ---------------------------------------------------------------------

/// Everything logged while a closure ran, as text.
#[derive(Clone, Default)]
pub struct Log(Arc<Mutex<Vec<u8>>>);

impl Log {
    pub fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }

    pub fn lines(&self) -> Vec<String> {
        self.text().lines().map(str::to_owned).collect()
    }
}

impl io::Write for Log {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A subscriber of its own for this thread, until the guard is dropped,
/// and what it logs at any level: for what is logged across awaits, on
/// a runtime of one thread.
pub fn logging() -> (tracing::subscriber::DefaultGuard, Log) {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .without_time()
        .with_writer(move || writer.clone())
        .finish();
    (tracing::subscriber::set_default(subscriber), log)
}

/// Runs `body` with a subscriber of its own on this thread, and
/// returns what it logged at any level.
pub fn logged<T>(body: impl FnOnce() -> T) -> (T, Log) {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .without_time()
        .with_writer(move || writer.clone())
        .finish();
    let value = tracing::subscriber::with_default(subscriber, body);
    (value, log)
}

// ---------------------------------------------------------------------
// Callers and services
// ---------------------------------------------------------------------

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use topsched_api::service::{Caller, Services};
use topsched_api::{ApiState, Principal, RequestIds};

static CALLS: AtomicU64 = AtomicU64::new(0);

/// A caller with `role`, held to `tenants` if given.
pub fn caller(role: Role, tenants: Option<&[&str]>) -> Caller {
    let _ = CALLS.fetch_add(1, AtomicOrdering::Relaxed);
    Caller::new(
        Principal {
            subject: format!("{role}-caller"),
            role,
            tenants: tenants.map(|names| names.iter().map(|name| tenant_id(name)).collect()),
        },
        RequestIds::new("test").next(),
    )
}

pub fn admin() -> Caller {
    caller(Role::Admin, None)
}

pub fn user() -> Caller {
    caller(Role::User, None)
}

pub fn viewer() -> Caller {
    caller(Role::Viewer, None)
}

/// An engine on a bootstrapped store, the API's state over it and its
/// services.
pub struct Harness {
    pub handle: EngineHandle,
    pub store: Arc<MemoryStore>,
    pub clock: Arc<ManualClock>,
    pub state: ApiState,
    pub services: Services,
}

impl Harness {
    pub fn start(node: &str) -> Self {
        Self::start_with(api_config(node, tokens()))
    }

    /// As [`start`](Self::start), with the API's settings given: the
    /// engine is the one `config.engine` names.
    pub fn start_with(config: ApiConfig) -> Self {
        let (handle, store, clock) = engine(&config.engine.node_id);
        let state = ApiState::new(handle.clone(), store.clone(), config).unwrap();
        Self {
            services: Services::new(state.clone()),
            handle,
            store,
            clock,
            state,
        }
    }

    /// Moves the engine's clock on and wakes it, step after step, until
    /// `done`.
    pub async fn drive_until(&self, what: &str, mut done: impl FnMut() -> bool) {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
        while !done() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting until {what}"
            );
            self.clock.advance(DurationMs::from_millis(200));
            self.handle.wake();
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    /// Waits, moving the clock, until this engine leads.
    pub async fn lead(&self) {
        let handle = self.handle.clone();
        self.drive_until("the engine leads", || handle.status().leader)
            .await;
    }

    /// Waits until the engine's view is at the store's revision.
    pub async fn settle(&self) {
        let (handle, store) = (self.handle.clone(), self.store.clone());
        until("the view catches up with the store", || {
            handle.mirror_view().revision() >= store.current_revision()
        })
        .await;
    }

    pub async fn stop(self) {
        self.handle.shutdown().await;
    }
}

/// An inference workload of `replicas` replicas of `gpus` H100s each,
/// in queue `a`, scalable from `min` to `max` replicas.
pub fn inference(id: &str, replicas: u32, gpus: u32, min: u32, max: u32) -> Workload {
    Workload::new(
        id.parse().unwrap(),
        tenant_id("acme"),
        "research".parse().unwrap(),
        "a".parse().unwrap(),
        "high".parse().unwrap(),
        WorkloadKind::Inference,
        vec![RoleSet::new("server", replicas, gpus, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::new(
            false,
            DurationMs::from_millis(60_000),
            Some(min),
            Some(max),
            None,
        )
        .unwrap(),
        Timestamp::from_millis(NOW),
    )
    .unwrap()
}

/// A training gang of `replicas` workers of `gpus` H100s each, in
/// queue `a`.
pub fn training(id: &str, replicas: u32, gpus: u32) -> Workload {
    Workload::new(
        id.parse().unwrap(),
        tenant_id("acme"),
        "research".parse().unwrap(),
        "a".parse().unwrap(),
        "normal".parse().unwrap(),
        WorkloadKind::Training,
        vec![RoleSet::new("worker", replicas, gpus, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        Timestamp::from_millis(NOW),
    )
    .unwrap()
}

// ---------------------------------------------------------------------
// Feeds the tests send into
// ---------------------------------------------------------------------

use tokio::sync::broadcast;
use topsched_api::streams::{DecisionFeed, FeedOptions, NoticeFeed, NoticeItem, StoreTenants};
use topsched_api::topsched_engine::NoticeId;

/// The state of `h`, with feeds the test sends into in the place of the
/// engine's: each keeps `replay` events and lets a stream fall `buffer`
/// behind.
pub fn fed_by_hand(
    h: &Harness,
    replay: usize,
    buffer: usize,
) -> (
    ApiState,
    broadcast::Sender<DecisionRecord>,
    broadcast::Sender<NoticeItem>,
) {
    let options = FeedOptions {
        replay,
        stream_buffer: buffer,
        from_cycle: 0,
    };
    let tenants = StoreTenants::new(h.store.clone() as Arc<dyn KvStore>);
    let (decisions, decisions_rx) = broadcast::channel(1 << 17);
    let (notices, notices_rx) = broadcast::channel(1 << 17);
    let mut state = h.state.clone();
    state.decisions = DecisionFeed::decisions(decisions_rx, tenants.clone(), options).unwrap();
    state.notices = NoticeFeed::notices(notices_rx, tenants, options).unwrap();
    (state, decisions, notices)
}

/// Decision `n`: of cycle `n`, about no workload.
pub fn decision(n: u64) -> DecisionRecord {
    decision_about(n, None)
}

/// A decision of cycle `cycle` about `workload`.
pub fn decision_about(cycle: u64, workload: Option<&str>) -> DecisionRecord {
    DecisionRecord {
        cycle,
        revision: Revision::new(cycle),
        policy_fingerprint: 7,
        workload: workload.map(|name| name.parse().unwrap()),
        kind: topsched_api::topsched_engine::topsched_core::cycle::decisions::DecisionKind::LifecycleAdvanced,
        admission: None,
        scope: None,
        score: None,
        top_reasons: Vec::new(),
        notes: vec![format!("decision of cycle {cycle}")],
    }
}

/// Notice `n`: two a unit, four units a cycle.
pub fn notice(n: u64) -> NoticeItem {
    (
        NoticeId {
            cycle: n / 8,
            seq: (n % 8) as u32 / 2,
            index: (n % 2) as u32,
        },
        Notice::Warning {
            code: "test".into(),
            detail: format!("notice {n}"),
        },
    )
}
