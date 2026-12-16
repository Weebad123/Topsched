//! The engine's edge: signals in, notices out, and the writes that are
//! not a cycle's.
//!
//! * A [`SignalInbox`] collects [`Signal`]s, what happened outside the
//!   scheduler, until the next cycle takes them.
//! * A [`NoticeSink`] is told every [`Notice`] of a committed unit:
//!   what the world outside is asked to do. [`BroadcastSink`] hands
//!   them to subscribers, [`CollectingSink`] keeps them for a test.
//! * [`submit_workload`] and [`withdraw_workload`] are how a workload
//!   comes and goes.
//! * [`bootstrap`] writes what a store must hold before an engine can
//!   start on it.
//!
//! # Signals live in memory
//!
//! For now a signal exists only in the inbox of the engine it was
//! pushed to. It is not written to the store. A signal pushed to an
//! engine that is not the leader waits there until that engine leads;
//! one in the inbox of an engine that stops is lost. Whoever sends
//! signals sends them to the leader, and sends again what a restart may
//! have lost: a cycle takes a signal about something that has already
//! happened as late or repeated, and says so in a warning.
//!
//! Within one engine nothing is lost by a cycle that fails or commits
//! only in part: the engine puts the signals of such a cycle back.
//!
//! # Notices are sent at least once
//!
//! A notice is sent after the unit it belongs to has committed, and
//! carries a [`NoticeId`] that is the same every time that notice of
//! that unit of that cycle is sent. A receiver that keeps the IDs it
//! has acted on can ignore repeats. Notices, too, are not stored: one
//! that no subscriber was there to hear is gone.

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, Notify};

use topsched_core::model::gpu::GpuModel;
use topsched_core::prelude::{
    CarryState, Notice, PendingEntry, PolicyConfig, PriorityClass, PriorityRegistry, Queue,
    QueueRegistry, Revision, Signal, Tenant, Timestamp, Topology, Workload, WorkloadId,
};
use topsched_core::topology::TopologySpec;
use topsched_store::codec::{AnyCodec, Codec, JsonCodec, SCHEMA_V1};
use topsched_store::keys::{Key, KeyKind};
use topsched_store::txn::{Compare, Op, TxnRequest};
use topsched_store::KvStore;

use crate::snapshot_feed::{Mirror, UsageRecord, WorkloadRecord, WorkloadStatus, USAGE_KEY};
use crate::telemetry::EngineMetrics;
use crate::{EngineError, Result};

/// The name of the one topology key [`bootstrap`] writes.
pub const TOPOLOGY_NAME: &str = "cluster";

// ---------------------------------------------------------------------
// Signals
// ---------------------------------------------------------------------

/// A signal the inbox had no room for, or was closed to: handed back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dropped(pub Signal);

impl fmt::Display for Dropped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the {} signal was dropped", self.0.kind())
    }
}

impl std::error::Error for Dropped {}

/// What a signal sorts by: the place of its kind in the order a cycle
/// applies signals in, then what it is about. The same order as the
/// cycle's own.
fn signal_key(signal: &Signal) -> (u8, String, String) {
    match signal {
        Signal::AdmissionCheck {
            workload,
            check,
            state,
        } => (0, workload.to_string(), format!("{check}\u{0}{state:?}")),
        Signal::FabricReady { allocation } => (1, allocation.to_string(), String::new()),
        Signal::FabricFailed { allocation, detail } => (2, allocation.to_string(), detail.clone()),
        Signal::Bound { allocation } => (3, allocation.to_string(), String::new()),
        Signal::BindFailed { allocation, detail } => (4, allocation.to_string(), detail.clone()),
        Signal::Started { allocation } => (5, allocation.to_string(), String::new()),
        Signal::CheckpointAck { workload } => (6, workload.to_string(), String::new()),
        Signal::SpareSwap {
            allocation,
            failed_gpu,
        } => (
            7,
            allocation.to_string(),
            format!("{:010}", failed_gpu.get()),
        ),
        Signal::ScaleReplicas { workload, replicas } => {
            (8, workload.to_string(), format!("{replicas:010}"))
        }
        Signal::JobFinished { workload } => (9, workload.to_string(), String::new()),
        Signal::ReleaseConfirmed { allocation } => (10, allocation.to_string(), String::new()),
        Signal::Withdraw { workload } => (11, workload.to_string(), String::new()),
        // A kind this engine does not know yet: after the others, in
        // the order of its debug text.
        other => (u8::MAX, other.kind().to_owned(), format!("{other:?}")),
    }
}

#[derive(Debug)]
struct InboxInner {
    capacity: usize,
    queue: Mutex<VecDeque<Signal>>,
    closed: AtomicBool,
    arrived: Notify,
    metrics: Option<EngineMetrics>,
}

/// A bounded queue of [`Signal`]s waiting for the next cycle. See the
/// [module documentation](self#signals-live-in-memory).
///
/// Clones are the same inbox: whoever holds one may push.
#[derive(Clone, Debug)]
pub struct SignalInbox {
    inner: Arc<InboxInner>,
}

impl SignalInbox {
    /// An inbox with room for `capacity` signals, which counts what it
    /// takes and what it drops in `metrics`. A capacity of zero drops
    /// everything.
    #[must_use]
    pub fn new(capacity: usize, metrics: EngineMetrics) -> Self {
        Self::build(capacity, Some(metrics))
    }

    /// An inbox that counts nothing.
    #[must_use]
    pub fn uncounted(capacity: usize) -> Self {
        Self::build(capacity, None)
    }

    fn build(capacity: usize, metrics: Option<EngineMetrics>) -> Self {
        Self {
            inner: Arc::new(InboxInner {
                capacity,
                queue: Mutex::new(VecDeque::new()),
                closed: AtomicBool::new(false),
                arrived: Notify::new(),
                metrics,
            }),
        }
    }

    fn queue(&self) -> std::sync::MutexGuard<'_, VecDeque<Signal>> {
        self.inner
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds a signal.
    ///
    /// # Errors
    ///
    /// [`Dropped`], holding the signal, if the inbox is full or closed.
    /// The drop is counted in `topsched_signals_dropped_total`; a
    /// signal taken, in `topsched_signals_received_total`.
    pub fn push(&self, signal: Signal) -> core::result::Result<(), Dropped> {
        let taken = if self.is_closed() {
            Err(signal)
        } else {
            let mut queue = self.queue();
            if queue.len() < self.inner.capacity {
                queue.push_back(signal);
                Ok(())
            } else {
                Err(signal)
            }
        };
        match taken {
            Ok(()) => {
                if let Some(metrics) = &self.inner.metrics {
                    metrics.signal_received();
                }
                self.inner.arrived.notify_one();
                Ok(())
            }
            Err(signal) => {
                if let Some(metrics) = &self.inner.metrics {
                    metrics.signal_dropped();
                }
                Err(Dropped(signal))
            }
        }
    }

    /// Takes every signal out: in the order a cycle applies them, by
    /// kind and then by what they are about, each once however often
    /// it was pushed.
    #[must_use]
    pub fn drain(&self) -> Vec<Signal> {
        let taken: Vec<Signal> = self.queue().drain(..).collect();
        let mut keyed: Vec<((u8, String, String), Signal)> = taken
            .into_iter()
            .map(|signal| (signal_key(&signal), signal))
            .collect();
        // Stable: signals that sort alike keep the order they came in.
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        keyed.dedup_by(|later, earlier| later.1 == earlier.1);
        keyed.into_iter().map(|(_, signal)| signal).collect()
    }

    /// Puts back signals a cycle took and did not see through: ahead of
    /// what has arrived since, and whatever the capacity. Nothing is
    /// counted: they were counted when they came.
    pub fn put_back(&self, signals: Vec<Signal>) {
        if signals.is_empty() {
            return;
        }
        let mut queue = self.queue();
        for signal in signals.into_iter().rev() {
            queue.push_front(signal);
        }
        drop(queue);
        self.inner.arrived.notify_one();
    }

    /// How many signals wait, repeats included.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queue().len()
    }

    /// Whether no signal waits.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The most signals the inbox holds.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity
    }

    /// Closes the inbox: every later [`push`](Self::push) is dropped.
    /// What is in it stays until drained.
    pub fn close(&self) {
        self.inner.closed.store(true, Ordering::SeqCst);
        self.inner.arrived.notify_one();
    }

    /// Whether the inbox is closed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::SeqCst)
    }

    /// Waits until a signal has been pushed or put back since the last
    /// call returned, or the inbox was closed. One waiter at a time is
    /// woken.
    pub async fn arrived(&self) {
        self.inner.arrived.notified().await;
    }
}

// ---------------------------------------------------------------------
// Notices
// ---------------------------------------------------------------------

/// Which notice a notice is: the same every time it is sent, so that a
/// receiver can ignore repeats.
///
/// IDs order as the notices were decided: by cycle, by unit within the
/// cycle, by place within the unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NoticeId {
    /// The number of the cycle that decided the unit.
    pub cycle: u64,
    /// The unit's number within its cycle.
    pub seq: u32,
    /// The notice's place among the notices of its unit, from zero.
    pub index: u32,
}

impl fmt::Display for NoticeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.cycle, self.seq, self.index)
    }
}

/// Where the notices of committed units go.
///
/// `send` is called from the engine's cycle, in the order of the IDs,
/// and must not block: a sink that has to wait hands the notice on and
/// returns.
pub trait NoticeSink: Send + Sync {
    /// Takes one notice.
    fn send(&self, id: NoticeId, notice: &Notice);
}

impl<S: NoticeSink + ?Sized> NoticeSink for Arc<S> {
    fn send(&self, id: NoticeId, notice: &Notice) {
        (**self).send(id, notice);
    }
}

/// A sink that hands every notice to whoever has subscribed: the API's
/// streams, the simulator.
///
/// It is a broadcast channel. A subscriber sees the notices sent after
/// it subscribed. One that falls more than the capacity behind is told
/// how many it missed (`RecvError::Lagged`) and goes on from the oldest
/// still there. With no subscriber a notice is dropped.
#[derive(Debug)]
pub struct BroadcastSink {
    sender: Mutex<Option<broadcast::Sender<(NoticeId, Notice)>>>,
    capacity: usize,
}

impl BroadcastSink {
    /// A sink whose subscribers may each fall `capacity` notices
    /// behind; the engine passes its `channels.notices_capacity`. A
    /// capacity of zero counts as one.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        let (sender, _) = broadcast::channel(capacity);
        Self {
            sender: Mutex::new(Some(sender)),
            capacity,
        }
    }

    fn sender(&self) -> std::sync::MutexGuard<'_, Option<broadcast::Sender<(NoticeId, Notice)>>> {
        self.sender.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A receiver of every notice sent from now on. On a closed sink it
    /// is closed from the start.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<(NoticeId, Notice)> {
        match &*self.sender() {
            Some(sender) => sender.subscribe(),
            None => broadcast::channel(1).1,
        }
    }

    /// How many subscribers there are.
    #[must_use]
    pub fn subscribers(&self) -> usize {
        self.sender()
            .as_ref()
            .map_or(0, broadcast::Sender::receiver_count)
    }

    /// How far a subscriber may fall behind.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Closes the sink: later notices are dropped, and every
    /// subscriber is told the stream has ended once it has read what
    /// was sent before.
    pub fn close(&self) {
        self.sender().take();
    }
}

impl NoticeSink for BroadcastSink {
    fn send(&self, id: NoticeId, notice: &Notice) {
        if let Some(sender) = &*self.sender() {
            // An error only says nobody is subscribed.
            let _ = sender.send((id, notice.clone()));
        }
    }
}

/// A sink that keeps every notice, for tests.
#[derive(Debug, Default)]
pub struct CollectingSink {
    notices: Mutex<Vec<(NoticeId, Notice)>>,
}

impl CollectingSink {
    /// A sink that has collected nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(NoticeId, Notice)>> {
        self.notices.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Every notice sent so far, in the order sent.
    #[must_use]
    pub fn notices(&self) -> Vec<(NoticeId, Notice)> {
        self.lock().clone()
    }

    /// Every notice sent so far, taken out of the sink.
    #[must_use]
    pub fn take(&self) -> Vec<(NoticeId, Notice)> {
        std::mem::take(&mut *self.lock())
    }

    /// How many notices the sink holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether the sink holds no notice.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl NoticeSink for CollectingSink {
    fn send(&self, id: NoticeId, notice: &Notice) {
        self.lock().push((id, notice.clone()));
    }
}

/// A sink that hands every notice to each of several sinks, in order.
#[derive(Default)]
pub struct FanoutSink {
    sinks: Vec<Arc<dyn NoticeSink>>,
}

impl fmt::Debug for FanoutSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FanoutSink")
            .field("sinks", &self.sinks.len())
            .finish()
    }
}

impl FanoutSink {
    /// A sink that hands on to `sinks`.
    #[must_use]
    pub fn new(sinks: Vec<Arc<dyn NoticeSink>>) -> Self {
        Self { sinks }
    }
}

impl NoticeSink for FanoutSink {
    fn send(&self, id: NoticeId, notice: &Notice) {
        for sink in &self.sinks {
            sink.send(id, notice);
        }
    }
}

// ---------------------------------------------------------------------
// Workloads in and out
// ---------------------------------------------------------------------

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    Ok(JsonCodec.encode(value, SCHEMA_V1)?)
}

/// The GPU models `topology` has.
#[must_use]
pub fn cluster_models(topology: &Topology) -> BTreeSet<GpuModel> {
    topology
        .gpus()
        .map(|gpu| gpu.spec.model().clone())
        .collect()
}

/// Hands in a workload: checks it against the registries of `mirror`
/// and writes its record, waiting in its queue, if the store holds no
/// workload of that ID.
///
/// The checks are those of [`PendingEntry::from_workload`]: the queue
/// exists and is the tenant's and the project's, the priority class
/// exists and the queue allows it. The entry waits since `now` or
/// since the workload says it was submitted, whichever is later: aging
/// counts from when the scheduler got the workload, not from a time
/// its sender chose.
///
/// Any engine may take a submission, leader or not: the write is
/// guarded by the key being missing, not by the leadership. Returns
/// the revision of the write.
///
/// # Errors
///
/// * [`EngineError::Refused`] if a check fails, or a workload of that
///   ID is already stored, in whatever state. Nothing is written.
/// * [`EngineError::Store`] if the store fails.
pub fn submit_workload<S: KvStore + ?Sized>(
    store: &S,
    mirror: &Mirror,
    workload: Workload,
    now: Timestamp,
) -> Result<Revision> {
    submit_with(
        store,
        &mirror.priorities,
        &mirror.queue_registry,
        &cluster_models(&mirror.topology),
        workload,
        now,
    )
}

/// [`submit_workload`] against registries held apart from a mirror.
///
/// # Errors
///
/// As [`submit_workload`].
pub fn submit_with<S: KvStore + ?Sized>(
    store: &S,
    priorities: &PriorityRegistry,
    queues: &QueueRegistry,
    models: &BTreeSet<GpuModel>,
    workload: Workload,
    now: Timestamp,
) -> Result<Revision> {
    let mut entry = PendingEntry::from_workload(&workload, priorities, queues, models)
        .map_err(|error| EngineError::Refused(format!("workload {}: {error}", workload.id())))?;
    entry.pending_since = entry.pending_since.max(now);
    let id = workload.id().clone();
    let key = Key::workload(&id).to_bytes();
    let record = WorkloadRecord {
        spec: workload,
        status: WorkloadStatus::Pending(entry),
    };
    let written = store.txn(
        TxnRequest::when([Compare::missing(key.clone())]).then([Op::put(key, encode(&record)?)]),
    )?;
    if written.succeeded {
        Ok(written.revision)
    } else {
        Err(EngineError::Refused(format!(
            "workload {id} already exists"
        )))
    }
}

/// Asks for a workload to be withdrawn: checks that the store holds it
/// and that it has not ended, and pushes a [`Signal::Withdraw`] into
/// `inbox` for the next cycle.
///
/// The cycle decides: it withdraws a workload that waits, and answers
/// with a warning for one that runs, which ends by finishing.
///
/// # Errors
///
/// * [`EngineError::Refused`] if there is no such workload, it has
///   ended, or the inbox has no room.
/// * [`EngineError::Store`] if the store fails.
pub fn withdraw_workload<S: KvStore + ?Sized>(
    store: &S,
    inbox: &SignalInbox,
    id: &WorkloadId,
) -> Result<()> {
    let Some(kv) = store.get(&Key::workload(id).to_bytes(), None)? else {
        return Err(EngineError::Refused(format!("there is no workload {id}")));
    };
    let record: WorkloadRecord = AnyCodec::default().decode_as(&kv.value, SCHEMA_V1)?;
    if !record.is_live() {
        return Err(EngineError::Refused(format!(
            "workload {id} has already ended"
        )));
    }
    inbox
        .push(Signal::Withdraw {
            workload: id.clone(),
        })
        .map_err(|dropped| EngineError::Refused(format!("{dropped}: the inbox is full or closed")))
}

// ---------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------

/// What a [`bootstrap`] found and did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootstrapReport {
    /// The keys it wrote, in the order written.
    pub written: Vec<String>,
    /// The keys that were there already and were left as they were.
    pub kept: Vec<String>,
    /// Of the kept keys, the registry keys whose stored value is not
    /// the one given. They are left alone: what a running cluster holds
    /// is not overwritten by a bootstrap.
    pub differing: Vec<String>,
}

impl BootstrapReport {
    /// Whether nothing was written: the store held everything already.
    #[must_use]
    pub fn was_bootstrapped(&self) -> bool {
        self.written.is_empty()
    }
}

/// Writes `value` under `key` if the key is missing. Says whether it
/// wrote; if not, whether what is stored is `value`.
fn put_if_missing<S, T>(store: &S, key: &Key, value: &T) -> Result<(bool, bool)>
where
    S: KvStore + ?Sized,
    T: Serialize + serde::de::DeserializeOwned + PartialEq,
{
    let bytes = key.to_bytes();
    let made = store.txn(
        TxnRequest::when([Compare::missing(bytes.clone())])
            .then([Op::put(bytes.clone(), encode(value)?)])
            .otherwise([Op::get(bytes)]),
    )?;
    if made.succeeded {
        return Ok((true, true));
    }
    let same = match made.results.first() {
        Some(topsched_store::txn::OpResult::Get(Some(kv))) => AnyCodec::default()
            .decode_as::<T>(&kv.value, SCHEMA_V1)
            .is_ok_and(|stored| stored == *value),
        _ => false,
    };
    Ok((false, same))
}

/// Writes what a store must hold before an engine can start on it: the
/// priority classes, the tenants, the queues, the policy, an empty
/// carried state, an empty usage history and, last, the topology.
///
/// Everything is checked before anything is written: the classes,
/// tenants and queues make registries that agree with each other, the
/// policy is valid and the topology can be built.
///
/// Every key is written only if it is missing, so the call is
/// **idempotent**: a second call with the same arguments writes
/// nothing and moves the store's revision nowhere, and one that was
/// interrupted is finished by calling again. An engine that looks at a
/// store half bootstrapped finds no topology, which is written last,
/// and does not start.
///
/// Keys that are there already are never overwritten. For a registry
/// key whose stored value differs, that is all: the report names it.
/// For the topology and the policy it is an error, since an engine
/// started on the store would run on another cluster or by other rules
/// than the caller asked for.
///
/// # Errors
///
/// * [`EngineError::Bootstrap`] if the arguments do not pass the
///   checks, the store holds a different topology, a second topology,
///   or a different policy of the same name and version.
/// * [`EngineError::Store`] if the store fails.
pub fn bootstrap<S: KvStore + ?Sized>(
    store: &S,
    topology: &TopologySpec,
    tenants: &[Tenant],
    queues: &[Queue],
    classes: &[PriorityClass],
    policy: &PolicyConfig,
) -> Result<BootstrapReport> {
    let refuse = |what: &dyn fmt::Display| EngineError::Bootstrap(what.to_string());

    // Check everything first.
    let priorities = PriorityRegistry::new(classes.to_vec()).map_err(|e| refuse(&e))?;
    let registry = QueueRegistry::new(queues.to_vec(), tenants.to_vec()).map_err(|e| refuse(&e))?;
    registry
        .check_classes(&priorities)
        .map_err(|e| refuse(&e))?;
    policy
        .validate()
        .map_err(|error| refuse(&format_args!("policy {}: {error}", policy.label())))?;
    let policy_key = Key::policy(&policy.name, policy.version)
        .map_err(|error| refuse(&format_args!("policy {}: {error}", policy.label())))?;
    topsched_core::topology::loader::from_spec(topology)
        .map_err(|error| refuse(&format_args!("the topology: {error}")))?;
    let topology_key = Key::topology(TOPOLOGY_NAME)?;

    // Another topology under another name would leave the store with
    // two, which no engine starts on.
    let stored = store.range(
        &topsched_store::keys::prefix(KeyKind::Topology),
        None,
        None,
        2,
    )?;
    if let Some(other) = stored
        .kvs
        .iter()
        .find(|kv| kv.key != topology_key.to_bytes())
    {
        return Err(refuse(&format_args!(
            "the store already holds a topology under {}",
            String::from_utf8_lossy(&other.key)
        )));
    }

    let mut report = BootstrapReport::default();
    let mut note = |key: &Key, (wrote, same): (bool, bool), registry_key: bool| {
        if wrote {
            report.written.push(key.to_string());
        } else {
            report.kept.push(key.to_string());
            if !same && registry_key {
                report.differing.push(key.to_string());
            }
        }
        same
    };

    for class in classes {
        let key = Key::priority_class(&class.name);
        note(&key, put_if_missing(store, &key, class)?, true);
    }
    for tenant in tenants {
        let key = Key::tenant(&tenant.id);
        note(&key, put_if_missing(store, &key, tenant)?, true);
    }
    for queue in queues {
        let key = Key::queue(queue.id());
        note(&key, put_if_missing(store, &key, queue)?, true);
    }

    if !note(
        &policy_key,
        put_if_missing(store, &policy_key, policy)?,
        false,
    ) {
        return Err(refuse(&format_args!(
            "the store holds a different policy {}; a changed policy gets a new version",
            policy.label()
        )));
    }
    let carry_key = Key::carry();
    note(
        &carry_key,
        put_if_missing(store, &carry_key, &CarryState::default())?,
        false,
    );
    let usage_key = Key::meta(USAGE_KEY)?;
    note(
        &usage_key,
        put_if_missing(store, &usage_key, &UsageRecord::default())?,
        false,
    );
    // Last: with it, the store is one an engine starts on.
    if !note(
        &topology_key,
        put_if_missing(store, &topology_key, topology)?,
        false,
    ) {
        return Err(refuse(&"the store holds a different topology"));
    }
    if !report.differing.is_empty() {
        tracing::warn!(
            keys = ?report.differing,
            "bootstrap left registry keys that differ from what was given"
        );
    }
    Ok(report)
}
