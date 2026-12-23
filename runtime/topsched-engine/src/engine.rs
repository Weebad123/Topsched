//! The engine: everything else of this crate, put together and run.
//!
//! * [`EngineCore`] is the engine as a state machine. It is synchronous
//!   and reads no clock: [`EngineCore::step`] takes `now`, does what is
//!   due at that time and returns. A simulator drives it with its own
//!   time; so do the tests.
//! * [`Engine::start`] runs a core for real: on a tokio runtime,
//!   against a clock, woken by the store's watch, by signals and by
//!   its own timers. The [`EngineHandle`] it returns is how the rest
//!   of the process talks to it.
//! * [`open_store`] opens the store an [`EngineConfig`] names.
//!
//! # One step
//!
//! 1. **Mirror.** Everything the watch has delivered is applied to the
//!    mirror, and the elector is shown what happened to the leader key.
//! 2. **Reap.** Every `leader.reaper_every`, leases that have run out
//!    are ended: the store reads no clock, so every engine tells it
//!    the time.
//! 3. **Lead.** A follower tries to take the leader key when it knows
//!    of no leader, and every `leader.keepalive_every` in any case; a
//!    leader renews its lease every `leader.keepalive_every`.
//! 4. **Cycle.** If this engine leads, its lease has not run out and
//!    the [`TriggerPolicy`] says a cycle is due: a cycle number is
//!    reserved if this engine has none, the signals are taken
//!    out of the inbox, the scheduler runs on the mirror's inputs, the
//!    output is committed by [`commit_cycle`], the notices of the units
//!    that committed are sent, and the decisions are kept for
//!    [`EngineCore::explain`].
//!
//! # A cycle with nothing to do
//!
//! A cycle that starts for no reason but the timer finds, most of the
//! time on a quiet cluster, nothing to decide: it writes its number and
//! nothing else. [`EngineCore::has_time_dependent_work`] says whether
//! such a cycle could decide anything at all, and
//! [`EngineCore::step_lazily`] is a step that passes the cycle over if
//! not: everything else of the step is done, and the timer and the
//! minimum gap count on as if the cycle had run, so that every later
//! cycle starts when it would have. It is for whoever steps an engine
//! through a long time in which little happens — a simulator — and
//! [`EngineCore::step`] never does it.
//!
//! # What keeps it safe
//!
//! * **Only the leader commits**, and the store checks it: every
//!   transaction of a cycle carries the fence. An engine that was
//!   deposed and has not noticed is refused, and steps down.
//! * **Nothing is decided on stale state unnoticed.** Every unit
//!   compares what it builds on; a unit that lost to another write is
//!   a conflict, and the cycle is run again on what is now true.
//! * **A cycle that did not commit whole loses nothing.** Its signals
//!   go back into the inbox; its carried state is cut to what did
//!   commit.
//! * **A new leader starts from everything the old one did.** No
//!   cycle of a term runs before the mirror has reached the revision at
//!   which the term began.
//! * **An engine that stops can be replaced at any point.** Every unit
//!   is one transaction, so the store never holds half of one; the
//!   carried state a stopped engine left behind is pruned before it is
//!   used.
//! * **No notice ID is given twice.** A cycle's number is in the store,
//!   written under this engine's fence, before the cycle runs: by the
//!   cycle before it or, at the start of a term and after a cycle whose
//!   carried state was not written, by [`reserve_cycle`]. An engine cut
//!   short at any point leaves its number behind as used.
//! * **Claims and allocations are kept in step.** When this engine
//!   starts to lead, after a conflict, after the mirror was loaded
//!   again and before every cycle that runs on the timer, GPU claims
//!   that disagree with the allocations are put right by
//!   [`repair_claims`].
//!
//! [`NoticeId`]: crate::lifecycle_driver::NoticeId

use std::collections::BTreeSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use tokio::sync::{broadcast, Notify};

use topsched_core::cycle::rng::derive_seed;
use topsched_core::cycle::{ExplainIndex, PolicySet};
use topsched_core::model::gpu::GpuModel;
use topsched_core::prelude::{
    AllocationState, DecisionRecord, DurationMs, Epoch, Notice, PolicyRegistry, PriorityRegistry, QueueRegistry,
    Revision, Scheduler, Signal, Timestamp, Topology, Workload, WorkloadId,
};
use topsched_store::keys::ROOT;
use topsched_store::{KvStore, MemoryStore, StoreLimits};

use crate::clock::SharedClock;
use crate::commit::{commit_cycle, prune_carry, repair_claims, reserve_cycle, CommitReport};
use crate::config::{EngineConfig, StoreBackend};
use crate::leader::{reap, Elector, LeaderState};
use crate::lifecycle_driver::{
    cluster_models, submit_with, withdraw_workload, BroadcastSink, Dropped, FanoutSink, NoticeId,
    NoticeSink, SignalInbox,
};
use crate::shutdown::{Shutdown, ShutdownPlan, ShutdownReport};
use crate::snapshot_feed::{Mirror, MirrorChange, MirrorFeed};
use crate::telemetry::EngineMetrics;
use crate::triggers::{TriggerPolicy, TriggerReason};
use crate::{EngineError, Result};

/// The phase under which the time of a cycle's scheduling is observed
/// in `topsched_cycle_duration_ms`.
pub const PHASE_SCHEDULE: &str = "schedule";

/// The phase under which the time of a cycle's commit is observed.
pub const PHASE_COMMIT: &str = "commit";

/// What one [`EngineCore::step`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepReport {
    /// Whether a cycle ran.
    pub ran_cycle: bool,
    /// Why it ran, if it did.
    pub reason: Option<TriggerReason>,
    /// How many of its units committed.
    pub units_committed: usize,
    /// The first unit that did not commit because the store was not as
    /// the unit needs it, and what was in the way.
    pub conflict: Option<(u32, String)>,
    /// Whether this engine leads, with a lease that has not run out,
    /// as the step ends.
    pub leader: bool,
    /// The revision the mirror is at as the step ends.
    pub mirror_revision: Revision,
    /// What was off and did not stop the step: the warnings the cycle
    /// raised, carried state that was pruned, claims that were
    /// repaired, a fence that failed.
    pub warnings: Vec<String>,
}

/// The last cycle an engine ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CycleSummary {
    /// The cycle's number.
    pub number: u64,
    /// The time it ran at.
    pub at: Timestamp,
    /// Why it ran.
    pub reason: TriggerReason,
    /// How many units it decided on.
    pub units: usize,
    /// How many of them committed.
    pub units_committed: usize,
    /// Whether a unit lost to another write.
    pub conflict: bool,
    /// How long it took, scheduling and commit together, in
    /// milliseconds of wall time.
    pub duration_ms: u64,
    /// How long the scheduler took to decide, in microseconds of wall
    /// time.
    pub schedule_us: u64,
    /// How long the commit took, notices included, in microseconds of
    /// wall time.
    pub commit_us: u64,
}

/// An engine at a glance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineStatus {
    /// Whether this engine believes it leads.
    pub leader: bool,
    /// The epoch of its term, if it leads.
    pub epoch: Option<u64>,
    /// The revision its mirror is at.
    pub mirror_revision: Revision,
    /// The last cycle it ran, if it has run one.
    pub last_cycle: Option<CycleSummary>,
    /// Workloads waiting, those not yet taken into a queue included.
    pub pending: usize,
    /// Workloads running.
    pub running: usize,
    /// GPUs nobody holds and that can be placed on, of every model.
    pub free_gpus: u32,
}

/// The registries a submission is checked against, apart from the
/// mirror they were read from.
#[derive(Clone, Debug)]
pub struct AdmissionView {
    /// The priority classes.
    pub priorities: PriorityRegistry,
    /// The queues and their tenants.
    pub queues: QueueRegistry,
    /// The GPU models the cluster has.
    pub models: BTreeSet<GpuModel>,
}

impl AdmissionView {
    /// The registries of `mirror`.
    #[must_use]
    pub fn of(mirror: &Mirror) -> Self {
        Self {
            priorities: mirror.priorities.clone(),
            queues: mirror.queue_registry.clone(),
            models: cluster_models(&mirror.topology),
        }
    }
}

/// Hands every decision that committed to whoever has subscribed: the
/// API's streams.
///
/// It is a broadcast channel, as the notices'
/// [`BroadcastSink`] is. A subscriber sees the decisions sent after it
/// subscribed, in the order they committed. One that falls more than
/// the capacity behind is told how many it missed
/// (`RecvError::Lagged`) and goes on from the oldest still there. With
/// no subscriber a decision is dropped.
#[derive(Debug)]
pub struct DecisionBroadcast {
    sender: Mutex<Option<broadcast::Sender<DecisionRecord>>>,
}

impl DecisionBroadcast {
    /// A broadcast whose subscribers may each fall `capacity`
    /// decisions behind. A capacity of zero counts as one.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let (sender, _) = broadcast::channel(capacity.max(1));
        Self {
            sender: Mutex::new(Some(sender)),
        }
    }

    fn sender(&self) -> std::sync::MutexGuard<'_, Option<broadcast::Sender<DecisionRecord>>> {
        self.sender.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A receiver of every decision sent from now on. On a closed
    /// broadcast it is closed from the start.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<DecisionRecord> {
        match &*self.sender() {
            Some(sender) => sender.subscribe(),
            None => broadcast::channel(1).1,
        }
    }

    /// Sends `records`, in order.
    pub fn send(&self, records: &[DecisionRecord]) {
        if let Some(sender) = &*self.sender() {
            for record in records {
                // An error only says nobody is subscribed.
                let _ = sender.send(record.clone());
            }
        }
    }

    /// Closes the broadcast: later decisions are dropped, and every
    /// subscriber is told the stream has ended once it has read what
    /// was sent before.
    pub fn close(&self) {
        self.sender().take();
    }
}

/// What [`EngineHandle::subscribe_events`] returns.
#[derive(Debug)]
pub struct EngineEvents {
    /// Every notice sent from now on.
    pub notices: broadcast::Receiver<(NoticeId, Notice)>,
    /// Every decision that commits from now on.
    pub decisions: broadcast::Receiver<DecisionRecord>,
    /// The first cycle the receivers see whole: no notice or decision
    /// of this cycle or a later one was sent before they subscribed.
    pub from_cycle: u64,
}

/// The engine's mirror as it stood after a step: a copy nobody writes
/// to, for whoever answers questions about the cluster. It reads as the
/// [`Mirror`] it holds.
///
/// A view never changes. The engine makes a new one after every step
/// that moved its mirror; [`EngineHandle::mirror_view`] hands out the
/// latest.
#[derive(Clone, Debug)]
pub struct MirrorView {
    mirror: Mirror,
}

impl MirrorView {
    /// A view of `mirror` as it is now.
    #[must_use]
    pub fn of(mirror: &Mirror) -> Self {
        Self {
            mirror: mirror.clone(),
        }
    }

    /// The mirror as it stood.
    #[must_use]
    pub fn mirror(&self) -> &Mirror {
        &self.mirror
    }

    /// The store revision the view is at.
    #[must_use]
    pub fn revision(&self) -> Revision {
        self.mirror.revision
    }
}

impl std::ops::Deref for MirrorView {
    type Target = Mirror;

    fn deref(&self) -> &Mirror {
        &self.mirror
    }
}

/// Whether something done `every` so often, and last at `last`, is due
/// at `now`. Due at once if never done, and if the clock was set back
/// to before the last time.
fn due(last: Option<Timestamp>, every: DurationMs, now: Timestamp) -> bool {
    match last {
        None => true,
        Some(last) => now < last || now.saturating_sub(last) >= every,
    }
}

fn after(last: Option<Timestamp>, every: DurationMs, now: Timestamp) -> Timestamp {
    match last {
        None => now,
        Some(last) if now < last => now,
        Some(last) => last
            .checked_add(every)
            .unwrap_or(Timestamp::from_millis(u64::MAX)),
    }
}

fn same_shape(a: &Topology, b: &Topology) -> bool {
    a.gpu_count() == b.gpu_count()
        && a.node_count() == b.node_count()
        && a.domain_count() == b.domain_count()
        && a.nic_count() == b.nic_count()
        && a.switch_count() == b.switch_count()
        && a.link_count() == b.link_count()
}

/// The engine as a state machine. See the [module documentation](self).
pub struct EngineCore {
    config: EngineConfig,
    store: Arc<dyn KvStore>,
    feed: MirrorFeed,
    elector: Elector,
    triggers: TriggerPolicy,
    scheduler: Scheduler,
    sink: Arc<dyn NoticeSink>,
    inbox: SignalInbox,
    metrics: EngineMetrics,
    explain: Arc<RwLock<ExplainIndex>>,
    /// Where the decisions that commit are sent.
    decisions: Arc<DecisionBroadcast>,
    last_reap: Option<Timestamp>,
    last_keepalive: Option<Timestamp>,
    last_attempt: Option<Timestamp>,
    /// The cycle counter this engine itself last wrote to the store,
    /// in this term: the number its next cycle may take. `None` if the
    /// stored counter is not known to be unused, and a number has to
    /// be reserved first.
    reserved: Option<u64>,
    /// The revision of this engine's last commit: no cycle runs on a
    /// mirror that has not reached it.
    awaited: Revision,
    /// The claims are to be held against the allocations before the
    /// next cycle.
    check_claims: bool,
    last_cycle: Option<CycleSummary>,
    last_commit: Option<CommitReport>,
    /// The GPU models the cluster has: what the free GPUs are counted
    /// over, at every step.
    models: BTreeSet<GpuModel>,
    /// How many cycles [`step_lazily`](Self::step_lazily) passed over.
    passed_over: u64,
}

impl fmt::Debug for EngineCore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineCore")
            .field("node_id", &self.config.node_id)
            .field("leader", self.elector.state())
            .field("mirror_revision", &self.feed.mirror().revision)
            .field("last_cycle", &self.last_cycle)
            .finish_non_exhaustive()
    }
}

impl EngineCore {
    /// An engine on `store` that decides with `scheduler` and hands its
    /// notices to `sink`. It loads its mirror and starts to watch; it
    /// leads nothing and has run nothing until it is stepped.
    ///
    /// The scheduler must be one for the cluster the store describes.
    ///
    /// # Errors
    ///
    /// * [`EngineError::Config`] if `config` is invalid.
    /// * As [`Mirror::load`], if the store cannot be mirrored: it has
    ///   not been [bootstrapped](crate::lifecycle_driver::bootstrap),
    ///   or holds what contradicts itself.
    /// * [`EngineError::Bootstrap`] if the scheduler is for a cluster
    ///   of another shape than the stored one.
    pub fn new(
        config: EngineConfig,
        store: Arc<dyn KvStore>,
        scheduler: Scheduler,
        sink: Arc<dyn NoticeSink>,
    ) -> Result<Self> {
        config.validate()?;
        let feed = MirrorFeed::start(store.clone(), config.policy.clone())?;
        Self::assemble(config, store, feed, scheduler, sink)
    }

    /// [`new`](Self::new), with a scheduler made for the stored
    /// topology that decides by the stored policy, with the built-in
    /// weights, preemption gate and limits.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), and [`EngineError::Cycle`] if the
    /// scheduler cannot be made.
    pub fn open(
        config: EngineConfig,
        store: Arc<dyn KvStore>,
        sink: Arc<dyn NoticeSink>,
    ) -> Result<Self> {
        config.validate()?;
        let feed = MirrorFeed::start(store.clone(), config.policy.clone())?;
        let mirror = feed.mirror();
        let policies = PolicyRegistry::new(PolicySet::builtin(mirror.policy.clone()))?;
        let scheduler = Scheduler::new(mirror.topology.clone(), policies, None)?;
        Self::assemble(config, store, feed, scheduler, sink)
    }

    fn assemble(
        config: EngineConfig,
        store: Arc<dyn KvStore>,
        feed: MirrorFeed,
        scheduler: Scheduler,
        sink: Arc<dyn NoticeSink>,
    ) -> Result<Self> {
        if !same_shape(scheduler.topology(), &feed.mirror().topology) {
            return Err(EngineError::Bootstrap(
                "the scheduler is for another topology than the store holds".into(),
            ));
        }
        let metrics = EngineMetrics::new();
        let decision_capacity = config.channels.notices_capacity;
        let core = Self {
            elector: Elector::new(store.clone(), config.node_id.clone(), config.leader.clone())?,
            triggers: TriggerPolicy::new(&config.cycle),
            inbox: SignalInbox::new(config.channels.signals_capacity, metrics.clone()),
            awaited: feed.mirror().revision,
            models: cluster_models(&feed.mirror().topology),
            config,
            store,
            feed,
            scheduler,
            sink,
            metrics,
            explain: Arc::new(RwLock::new(ExplainIndex::new())),
            decisions: Arc::new(DecisionBroadcast::new(decision_capacity)),
            last_reap: None,
            last_keepalive: None,
            last_attempt: None,
            reserved: None,
            check_claims: true,
            last_cycle: None,
            last_commit: None,
            passed_over: 0,
        };
        core.set_gauges(false);
        Ok(core)
    }

    /// The inbox signals are pushed into. Clones of it are the same
    /// inbox.
    #[must_use]
    pub fn inbox(&self) -> &SignalInbox {
        &self.inbox
    }

    /// The engine's metrics. Clones share their values.
    #[must_use]
    pub fn metrics(&self) -> &EngineMetrics {
        &self.metrics
    }

    /// The latest decision about `workload` that committed, with what
    /// stood in its way.
    #[must_use]
    pub fn explain(&self, workload: &WorkloadId) -> Option<DecisionRecord> {
        self.explain
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .why(workload)
            .cloned()
    }

    /// The index [`explain`](Self::explain) reads, to be shared with
    /// whoever answers without the core.
    #[must_use]
    pub fn explain_index(&self) -> Arc<RwLock<ExplainIndex>> {
        Arc::clone(&self.explain)
    }

    /// Where the decisions that commit are sent, as they commit: every
    /// record [`explain`](Self::explain) is told of, in order. It holds
    /// as many as `channels.notices_capacity` for a slow subscriber.
    #[must_use]
    pub fn decision_broadcast(&self) -> Arc<DecisionBroadcast> {
        Arc::clone(&self.decisions)
    }

    /// The mirror, as current as the last step made it.
    #[must_use]
    pub fn mirror(&self) -> &Mirror {
        self.feed.mirror()
    }

    /// How often the mirror was loaded again since the engine started.
    #[must_use]
    pub fn mirror_reloads(&self) -> u64 {
        self.feed.reloads()
    }

    /// What the engine's elector believes.
    #[must_use]
    pub fn leader_state(&self) -> &LeaderState {
        self.elector.state()
    }

    /// The engine's settings.
    #[must_use]
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// The store the engine runs on.
    #[must_use]
    pub fn store(&self) -> &Arc<dyn KvStore> {
        &self.store
    }

    /// What became of the last cycle's output, in full.
    #[must_use]
    pub fn last_commit(&self) -> Option<&CommitReport> {
        self.last_commit.as_ref()
    }

    /// The engine at a glance.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let mirror = self.feed.mirror();
        let waiting = mirror
            .records
            .values()
            .filter(|(record, _)| record.status.is_waiting())
            .count();
        EngineStatus {
            leader: self.elector.state().is_leader(),
            epoch: self.elector.epoch(),
            mirror_revision: mirror.revision,
            last_cycle: self.last_cycle.clone(),
            pending: waiting,
            running: mirror.queues.running().len(),
            free_gpus: self.free_gpus(),
        }
    }

    fn free_gpus(&self) -> u32 {
        let mirror = self.feed.mirror();
        let root = mirror.topology.root();
        self.models
            .iter()
            .map(|model| mirror.snapshot.free(root, model))
            .sum()
    }

    fn set_gauges(&self, leads: bool) {
        let mirror = self.feed.mirror();
        self.metrics.set_leader(
            leads,
            self.elector.epoch().unwrap_or(self.elector.highest_epoch()),
        );
        self.metrics.set_mirror(mirror.revision.get(), 0);
        self.metrics
            .set_pending_workloads(mirror.queues.pending().len() as u64);
        self.metrics
            .set_running_workloads(mirror.queues.running().len() as u64);
        self.metrics.set_free_gpus(u64::from(self.free_gpus()));
    }

    /// Asks for a cycle as soon as the minimum gap allows, whatever
    /// else is or is not waiting.
    pub fn request_cycle(&mut self, now: Timestamp) {
        self.triggers.on_manual(now);
    }

    /// Gives up the leadership, if this engine has it, so that another
    /// can take it at once. The engine takes it again at a later step
    /// if nobody else has.
    ///
    /// # Errors
    ///
    /// [`EngineError::Store`] if the store fails. The engine is a
    /// follower all the same.
    pub fn step_down(&mut self) -> Result<()> {
        let stepped = self.elector.step_down();
        self.set_gauges(false);
        stepped
    }

    /// The earliest time at or after `now` at which a step has
    /// something to do, if nothing else happens until then: a lease to
    /// reap or renew, a leadership to try for, a cycle to run.
    #[must_use]
    pub fn next_wakeup(&self, now: Timestamp) -> Timestamp {
        let leader = &self.config.leader;
        let mut wake = after(self.last_reap, leader.reaper_every, now);
        if self.elector.state().is_leader() {
            wake = wake.min(after(self.last_keepalive, leader.keepalive_every, now));
            let cycle = if self.inbox.is_empty() {
                self.triggers.next_wakeup(now)
            } else {
                // A signal the triggers have not been told of yet.
                let mut told = self.triggers.clone();
                told.on_signal(now);
                told.next_wakeup(now)
            };
            wake = wake.min(cycle);
        } else if self.elector.last_seen().is_none() {
            wake = now;
        } else {
            wake = wake.min(after(self.last_attempt, leader.keepalive_every, now));
        }
        wake.max(now)
    }

    /// Whether a cycle that ran at `now` for no reason but the timer —
    /// nothing in the store has changed since the last one, and no
    /// signal waits — could decide anything. It could if any of this
    /// holds in the engine's mirror:
    ///
    /// * **A workload waits.** It is tried again in every cycle and the
    ///   attempt is counted, which is what decides when a reservation
    ///   or a preemption is planned for it; and by waiting it gains on
    ///   the others, at the thresholds of the policy's aging.
    /// * **There is a reservation.** It expires when its time is up,
    ///   is consumed or cancelled with its owner, and is removed once
    ///   it has ended.
    /// * **A preemption is in flight**: it is carried out at its
    ///   deadline.
    /// * **A deadline has come**: of an allocation that waits for its
    ///   fabric, its binding or its release, or of a workload the
    ///   scheduler means to stop.
    /// * **An allocation is to be carried or dropped**: one that waits
    ///   for a signal and has no deadline yet, one that has ended and
    ///   is not counted as ended yet, or one that ended longer ago
    ///   than the policy's `retain_terminal_for`.
    ///
    /// If none holds, the cycle would write its own number and nothing
    /// else, at `now` and at any later time until something changes or
    /// the earliest of those deadlines comes.
    #[must_use]
    pub fn has_time_dependent_work(&self, now: Timestamp) -> bool {
        let mirror = self.feed.mirror();
        let carry = &mirror.carry;
        // A cycle never runs before usage was last counted.
        let now = now.max(mirror.history.last_update());
        if !mirror.queues.pending().is_empty()
            || !mirror.snapshot.reservations().is_empty()
            || !carry.preemptions_in_flight.is_empty()
        {
            return true;
        }
        if carry.stop_deadlines.values().any(|at| *at <= now)
            || carry
                .deadlines
                .values()
                .any(|(_, deadline)| *deadline <= now)
        {
            return true;
        }
        let retain = mirror.policy.retain_terminal_for;
        if carry
            .terminal_since
            .values()
            .any(|since| now.saturating_sub(*since) > retain)
        {
            return true;
        }
        mirror
            .snapshot
            .allocations()
            .iter()
            .any(|(id, allocation)| match allocation.state() {
                AllocationState::Committed
                | AllocationState::FabricReady
                | AllocationState::Releasing => !carry.deadlines.contains_key(id),
                AllocationState::Released | AllocationState::RolledBack => {
                    !carry.terminal_since.contains_key(id)
                }
                AllocationState::Bound | AllocationState::Running => false,
            })
    }

    /// How many cycles [`step_lazily`](Self::step_lazily) has passed
    /// over since the engine started.
    #[must_use]
    pub fn cycles_passed_over(&self) -> u64 {
        self.passed_over
    }

    /// Takes in what the watch has delivered.
    fn poll(&mut self, now: Timestamp, warnings: &mut Vec<String>) -> Result<MirrorChange> {
        let elector = &mut self.elector;
        let change = self.feed.poll_with(|response| {
            for event in &response.events {
                elector.observe(event);
            }
        })?;
        if change.reloaded {
            self.check_claims = true;
            let mirror = self.feed.mirror();
            self.models = cluster_models(&mirror.topology);
            if !same_shape(self.scheduler.topology(), &mirror.topology) {
                return Err(EngineError::Mirror(
                    "the stored topology changed its shape; the engine must be started again"
                        .into(),
                ));
            }
            if self.scheduler.policies().active().config() != &mirror.policy {
                *self.scheduler.policies_mut() =
                    PolicyRegistry::new(PolicySet::builtin(mirror.policy.clone()))?;
                warnings.push(format!(
                    "the stored policy {} changed; the scheduler now decides by it",
                    mirror.policy.label()
                ));
            }
        }
        self.triggers.on_change(&change, now);
        Ok(change)
    }

    /// Does what is due at `now`: see
    /// [the module documentation](self#one-step).
    ///
    /// # Errors
    ///
    /// * [`EngineError::Store`] if the store fails.
    /// * [`EngineError::Mirror`] or [`EngineError::Bootstrap`] if the
    ///   mirror had to be loaded again and could not be.
    /// * [`EngineError::Cycle`] if the scheduler refused its inputs.
    ///   The signals it was given are back in the inbox.
    ///
    /// A step that failed has done part of what was due; the next one
    /// does the rest. That another engine leads, or that a unit lost to
    /// another write, is no error: the report says so.
    pub fn step(&mut self, now: Timestamp) -> Result<StepReport> {
        self.step_with(now, false)
    }

    /// As [`step`](Self::step), but a cycle with nothing to do is
    /// passed over: one that would start for no reason but the timer,
    /// while the claims need no check and there is
    /// [no time-dependent work](Self::has_time_dependent_work).
    ///
    /// Such a cycle would decide nothing and write only its own number.
    /// Passed over, it is counted as started and finished at `now` all
    /// the same: the minimum gap and the interval run from `now`, so
    /// every later cycle starts when it would have started after it.
    /// What differs is what the cycle alone would have left behind: the
    /// cycle counter is not advanced, so later cycles have lower
    /// numbers, and with them their allocations' IDs, the seeds of
    /// their tie-breaks and the store's revisions. Whoever needs those
    /// as [`step`](Self::step) leaves them does not step lazily; with
    /// [`tie_shuffle`](topsched_core::cycle::PolicyConfig::tie_shuffle)
    /// the order of waiting workloads follows from the seed, and the
    /// cycles decide differently.
    ///
    /// The report of a step that passed its cycle over says that no
    /// cycle ran; [`cycles_passed_over`](Self::cycles_passed_over)
    /// counts them.
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step).
    pub fn step_lazily(&mut self, now: Timestamp) -> Result<StepReport> {
        self.step_with(now, true)
    }

    fn step_with(&mut self, now: Timestamp, lazily: bool) -> Result<StepReport> {
        let mut warnings = Vec::new();

        // 1. The mirror.
        self.poll(now, &mut warnings)?;
        if !self.inbox.is_empty() {
            self.triggers.on_signal(now);
        }

        // 2. Leases that have run out.
        if due(self.last_reap, self.config.leader.reaper_every, now) {
            self.last_reap = Some(now);
            if !reap(&*self.store, now)?.is_empty() {
                // One of them may have been the leader's: see it now.
                self.poll(now, &mut warnings)?;
            }
        }

        // 3. The leadership.
        let every = self.config.leader.keepalive_every;
        if self.elector.state().is_leader() {
            if due(self.last_keepalive, every, now) || !self.elector.is_leader_at(now) {
                self.last_keepalive = Some(now);
                self.elector.keepalive(now)?;
            }
        } else if self.elector.last_seen().is_none() || due(self.last_attempt, every, now) {
            self.last_attempt = Some(now);
            if let Some(epoch) = self.elector.try_acquire(now)?.epoch() {
                self.last_keepalive = Some(now);
                self.reserved = None;
                self.check_claims = true;
                // The epoch is the revision at which the key was taken:
                // whatever the leader before committed is older. The
                // first cycle of the term is decided on a mirror that
                // has all of it.
                self.awaited = self.awaited.max(Revision::new(epoch));
                self.poll(now, &mut warnings)?;
            }
        }

        // 4. The cycle.
        let mut report = StepReport {
            ran_cycle: false,
            reason: None,
            units_committed: 0,
            conflict: None,
            leader: false,
            mirror_revision: self.feed.mirror().revision,
            warnings,
        };
        let mut failed = None;
        if self.elector.is_leader_at(now) {
            if self.feed.mirror().revision < self.awaited {
                report.warnings.push(format!(
                    "the mirror is at revision {} and this engine has committed up to {}; \
                     no cycle until it has caught up",
                    self.feed.mirror().revision.get(),
                    self.awaited.get()
                ));
            } else if let Some(reason) = self.triggers.should_run(now) {
                if lazily
                    && reason == TriggerReason::Timer
                    && !self.check_claims
                    && !self.has_time_dependent_work(now)
                {
                    // Nothing to decide: the cycle is over as it starts.
                    self.triggers.on_cycle_finished(now, false);
                    self.passed_over = self.passed_over.saturating_add(1);
                    report.leader = true;
                    self.set_gauges(true);
                    return Ok(report);
                }
                // The claims are held against the allocations when
                // this engine starts to lead, after a conflict, after
                // the mirror was loaded again, and whenever a cycle
                // runs on the timer: when there is time for it.
                let checked = if self.check_claims || reason == TriggerReason::Timer {
                    self.put_claims_right(now, &mut report.warnings)
                } else {
                    Ok(())
                };
                let ready = checked.and_then(|()| self.take_number(now, &mut report.warnings));
                failed = match ready {
                    Ok(true) => self.run_cycle(now, reason, &mut report).err(),
                    // Fenced on the way: no cycle after all.
                    Ok(false) => {
                        self.triggers.on_cycle_finished(now, false);
                        None
                    }
                    Err(error) => {
                        self.triggers.on_cycle_finished(now, false);
                        Some(error)
                    }
                };
            }
        }
        report.leader = self.elector.is_leader_at(now);
        report.mirror_revision = self.feed.mirror().revision;
        self.set_gauges(report.leader);
        match failed {
            Some(error) => Err(error),
            None => Ok(report),
        }
    }

    /// Holds the claims against the allocations and repairs what
    /// disagrees.
    fn put_claims_right(&mut self, now: Timestamp, warnings: &mut Vec<String>) -> Result<()> {
        self.check_claims = false;
        if self.feed.mirror().claim_mismatches().is_empty() {
            return Ok(());
        }
        let repair = match repair_claims(&*self.store, self.feed.mirror(), &mut self.elector) {
            Ok(repair) => repair,
            Err(EngineError::Fenced { expected_epoch }) => {
                warnings.push(EngineError::Fenced { expected_epoch }.to_string());
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        warnings.push(format!(
            "GPU claims disagreed with the allocations: {} removed, {} added, {} replaced, \
             {} left",
            repair.removed,
            repair.added,
            repair.replaced,
            repair.skipped.len()
        ));
        warnings.extend(repair.skipped.iter().cloned());
        if repair.repaired() > 0 {
            // The mirror learns of the repair as of everything.
            self.poll(now, warnings)?;
        }
        if !repair.skipped.is_empty() {
            self.check_claims = true;
        }
        Ok(())
    }

    /// Sees to it that the stored cycle counter is a number no cycle
    /// has had: this engine's own to use. `Ok(false)` if the engine
    /// turned out not to lead.
    fn take_number(&mut self, now: Timestamp, warnings: &mut Vec<String>) -> Result<bool> {
        if !self.elector.is_leader_at(now) {
            return Ok(false);
        }
        if self.reserved == Some(self.feed.mirror().carry.cycle_counter) {
            return Ok(true);
        }
        let (number, revision, pruned) =
            match reserve_cycle(&*self.store, self.feed.mirror(), &mut self.elector) {
                Ok(reserved) => reserved,
                Err(error @ (EngineError::Fenced { .. } | EngineError::NotLeader)) => {
                    warnings.push(error.to_string());
                    return Ok(false);
                }
                Err(error) => return Err(error),
            };
        if pruned > 0 {
            warnings.push(format!(
                "{pruned} entries of the carried state were about things the cluster no longer \
                 has, and were dropped"
            ));
        }
        self.reserved = Some(number);
        self.awaited = self.awaited.max(revision);
        // The mirror learns of the number as of everything.
        self.poll(now, warnings)?;
        Ok(self.feed.mirror().carry.cycle_counter == number && self.elector.is_leader_at(now))
    }

    fn run_cycle(
        &mut self,
        now: Timestamp,
        reason: TriggerReason,
        report: &mut StepReport,
    ) -> Result<()> {
        let started = Instant::now();
        let mirror = self.feed.mirror();
        let Some(epoch) = self.elector.epoch() else {
            return Err(EngineError::NotLeader);
        };
        let signals = self.inbox.drain();

        // Time does not run backwards for a cycle, whatever the clock
        // of the engine that led before said.
        let cycle_now = now.max(mirror.history.last_update());
        if cycle_now != now {
            report.warnings.push(format!(
                "the clock says {} and usage was last counted at {}; the cycle runs at the later",
                now.as_millis(),
                cycle_now.as_millis()
            ));
        }
        // The number `take_number` saw to: the stored counter, which
        // no other cycle has had.
        let number = mirror.carry.cycle_counter;
        let seed = derive_seed(epoch, &format!("cycle-{number}"));
        let mut inputs = mirror.cycle_inputs(signals.clone(), cycle_now, Epoch::new(epoch), seed);
        let pruned = prune_carry(&mut inputs.carry, &inputs.snapshot, &inputs.queues);
        if pruned > 0 {
            report.warnings.push(format!(
                "{pruned} entries of the carried state were about things the cluster no longer \
                 has, and were dropped"
            ));
        }

        let output = match self.scheduler.run(inputs) {
            Ok(output) => output,
            Err(error) => {
                self.inbox.put_back(signals);
                self.triggers.on_cycle_finished(now, false);
                return Err(error.into());
            }
        };
        let scheduled = started.elapsed();

        let commit = commit_cycle(
            &*self.store,
            mirror,
            &mut self.elector,
            &output,
            &self.metrics,
        );
        let committed = commit.committed.len();
        for (id, notice) in &commit.notices {
            self.sink.send(*id, notice);
            if let Notice::Warning { code, detail } = notice {
                report.warnings.push(format!("{code}: {detail}"));
            }
        }
        self.metrics.notices_sent(commit.notices.len() as u64);
        let decided = &output.records[..committed.min(output.records.len())];
        self.explain
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .ingest(decided);
        self.decisions.send(decided);

        let complete = commit.is_complete(output.units.len());
        if !complete && !signals.is_empty() {
            // Some of them were for units that did not commit. A cycle
            // takes one it has seen before as a repeat.
            self.inbox.put_back(signals);
            self.triggers.on_signal(now);
        }
        // The counter the cycle wrote is the next cycle's number. If
        // it was not written, the next cycle takes a new one.
        self.reserved = commit.carry_committed.then_some(output.carry.cycle_counter);
        self.awaited = self.awaited.max(commit.last_revision);
        if commit.conflict.is_some() {
            self.triggers.on_conflict(now);
            self.check_claims = true;
        }
        self.triggers.on_cycle_finished(now, committed > 0);

        let took = started.elapsed();
        let millis = |duration: Duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
        let micros = |duration: Duration| u64::try_from(duration.as_micros()).unwrap_or(u64::MAX);
        self.metrics.record_cycle(&output.metrics, millis(took));
        self.metrics
            .observe_phase(PHASE_SCHEDULE, millis(scheduled));
        self.metrics
            .observe_phase(PHASE_COMMIT, millis(took.saturating_sub(scheduled)));

        report.ran_cycle = true;
        report.reason = Some(reason);
        report.units_committed = committed;
        report.conflict.clone_from(&commit.conflict);
        self.last_cycle = Some(CycleSummary {
            number,
            at: cycle_now,
            reason,
            units: output.units.len(),
            units_committed: committed,
            conflict: commit.conflict.is_some(),
            duration_ms: millis(took),
            schedule_us: micros(scheduled),
            commit_us: micros(took.saturating_sub(scheduled)),
        });
        let failure = commit.failure.clone();
        self.last_commit = Some(commit);
        match failure {
            None => Ok(()),
            // Another engine leads: what a step is there to find out.
            Some(error @ EngineError::Fenced { .. }) => {
                report.warnings.push(error.to_string());
                Ok(())
            }
            Some(error) => Err(error),
        }
    }
}

/// The sizes a store opened by [`open_store`] accepts.
///
/// A unit of a cycle is one transaction, and placing a gang costs two
/// operations per GPU: with the store's own default of 10 000
/// operations a transaction, no gang of 5 000 GPUs or more could ever
/// be committed. These limits take a gang of over 500 000 GPUs, and
/// transactions of up to a gibibyte, in one.
pub const ENGINE_STORE_LIMITS: StoreLimits = StoreLimits {
    max_key_bytes: 1_024,
    max_value_bytes: 16 * 1_048_576,
    max_txn_ops: 1_048_576,
    max_txn_bytes: 1_073_741_824,
    max_range_limit: 10_000,
};

/// Opens the store `config` names: a [`MemoryStore`], or the redb
/// database at the configured path, which is created if it is not
/// there. Either accepts what [`ENGINE_STORE_LIMITS`] allow.
///
/// # Errors
///
/// * [`EngineError::Config`] if `config` is invalid, or names the redb
///   backend in a build without the `redb` feature.
/// * [`EngineError::Store`] if the database cannot be opened.
pub fn open_store(config: &EngineConfig) -> Result<Arc<dyn KvStore>> {
    config.validate()?;
    match &config.store {
        StoreBackend::Memory => Ok(Arc::new(MemoryStore::new(ENGINE_STORE_LIMITS)?)),
        #[cfg(feature = "redb")]
        StoreBackend::Redb {
            path,
            checkpoint_every,
        } => {
            let settings = topsched_store::RedbConfig {
                checkpoint_every: *checkpoint_every,
                ..topsched_store::RedbConfig::default()
            };
            let store = topsched_store::RedbStore::open(path, ENGINE_STORE_LIMITS, settings)?;
            Ok(Arc::new(store))
        }
        #[cfg(not(feature = "redb"))]
        StoreBackend::Redb { .. } => Err(EngineError::Config(
            "store.backend: redb needs a build with the `redb` feature".into(),
        )),
    }
}

// ---------------------------------------------------------------------
// The running engine
// ---------------------------------------------------------------------

/// The longest the engine's loop sleeps after a step that failed,
/// before it tries again.
const MAX_BACKOFF: Duration = Duration::from_secs(1);

/// The shortest the loop sleeps between two steps.
const MIN_PAUSE: Duration = Duration::from_millis(1);

struct Shared {
    core: Mutex<EngineCore>,
    store: Arc<dyn KvStore>,
    clock: SharedClock,
    config: EngineConfig,
    inbox: SignalInbox,
    metrics: EngineMetrics,
    explain: Arc<RwLock<ExplainIndex>>,
    notices: Arc<BroadcastSink>,
    decisions: Arc<DecisionBroadcast>,
    /// Something happened that a step should look at.
    wake: Notify,
    /// A cycle was asked for.
    manual: AtomicBool,
    /// How many steps have ended, failed ones included.
    steps: AtomicU64,
    /// The engine takes no more work.
    stopping: AtomicBool,
    status: RwLock<EngineStatus>,
    admission: RwLock<Arc<AdmissionView>>,
    /// The mirror as of the last step that moved it.
    view: RwLock<Arc<MirrorView>>,
}

impl Shared {
    fn core(&self) -> std::sync::MutexGuard<'_, EngineCore> {
        self.core.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// One step of the core, and what the handle shows of it after.
    fn step(&self) -> Result<StepReport> {
        let mut core = self.core();
        let now = self.clock.now();
        if self.manual.swap(false, Ordering::SeqCst) {
            core.request_cycle(now);
        }
        let reloads = core.mirror_reloads();
        let revision = core.mirror().revision;
        let stepped = core.step(now);
        *self.status.write().unwrap_or_else(PoisonError::into_inner) = core.status();
        // Copied only when the mirror moved: a step that found nothing
        // new leaves the view it has.
        if core.mirror().revision != revision || core.mirror_reloads() != reloads {
            *self.view.write().unwrap_or_else(PoisonError::into_inner) =
                Arc::new(MirrorView::of(core.mirror()));
        }
        if core.mirror_reloads() != reloads {
            *self
                .admission
                .write()
                .unwrap_or_else(PoisonError::into_inner) =
                Arc::new(AdmissionView::of(core.mirror()));
        }
        self.steps.fetch_add(1, Ordering::SeqCst);
        stepped
    }
}

/// Triggers every stage when the last handle is dropped, so that an
/// engine nobody can reach any more stops.
struct StopOnDrop(ShutdownPlan);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        let names: Vec<String> = self.0.stage_names().map(str::to_owned).collect();
        for name in names {
            if let Some(stage) = self.0.stage(&name) {
                stage.trigger();
            }
        }
    }
}

/// The running engine, as the rest of the process sees it. Clones are
/// handles to the same engine.
///
/// The engine stops when [`shutdown`](Self::shutdown) is called, and
/// also, without waiting for anything, when the last handle is
/// dropped.
#[derive(Clone)]
pub struct EngineHandle {
    shared: Arc<Shared>,
    plan: ShutdownPlan,
    _stop: Arc<StopOnDrop>,
}

impl fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineHandle")
            .field("node_id", &self.shared.config.node_id)
            .field("status", &self.status())
            .finish_non_exhaustive()
    }
}

/// Starts engines. See [`Engine::start`].
#[derive(Clone, Copy, Debug)]
pub struct Engine;

impl Engine {
    /// Starts an engine on `store`: loads its mirror, and spawns its
    /// tasks on the tokio runtime the call is made in.
    ///
    /// * The **main loop** sleeps until the core's
    ///   [`next_wakeup`](EngineCore::next_wakeup), or until a signal
    ///   arrives, the store changes or a cycle is asked for, and then
    ///   runs one [`step`](EngineCore::step) at `clock.now()`, on a
    ///   thread where it may block.
    /// * The **watch task** watches the store and wakes the loop when
    ///   anything under `/v1/` changes.
    ///
    /// Notices go to `sink` and to whoever
    /// [subscribes](EngineHandle::subscribe_notices).
    ///
    /// The sleeps are in the runtime's time and their lengths in the
    /// clock's. With a clock that is not the wall clock, wake the loop
    /// after moving it: [`EngineHandle::wake`].
    ///
    /// # Errors
    ///
    /// As [`EngineCore::open`], and [`EngineError::Bootstrap`] if the
    /// call is made outside a tokio runtime.
    pub fn start(
        config: EngineConfig,
        store: Arc<dyn KvStore>,
        clock: SharedClock,
        sink: Arc<dyn NoticeSink>,
    ) -> Result<EngineHandle> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|error| {
            EngineError::Bootstrap(format!("the engine needs a tokio runtime: {error}"))
        })?;
        let notices = Arc::new(BroadcastSink::new(config.channels.notices_capacity));
        let fanout: Arc<dyn NoticeSink> = Arc::new(FanoutSink::new(vec![
            notices.clone() as Arc<dyn NoticeSink>,
            sink,
        ]));
        let core = EngineCore::open(config.clone(), store.clone(), fanout)?;
        let shared = Arc::new(Shared {
            inbox: core.inbox().clone(),
            metrics: core.metrics().clone(),
            explain: core.explain_index(),
            decisions: core.decision_broadcast(),
            status: RwLock::new(core.status()),
            admission: RwLock::new(Arc::new(AdmissionView::of(core.mirror()))),
            view: RwLock::new(Arc::new(MirrorView::of(core.mirror()))),
            core: Mutex::new(core),
            store,
            clock,
            config,
            notices,
            wake: Notify::new(),
            manual: AtomicBool::new(false),
            steps: AtomicU64::new(0),
            stopping: AtomicBool::new(false),
        });

        let plan = ShutdownPlan::engine();
        let stage = |name: &str| -> Shutdown {
            // The engine's plan has every stage the engine names.
            plan.stage(name).cloned().unwrap_or_default()
        };

        // triggers: no more work is taken.
        let (stop, on) = (stage("triggers"), shared.clone());
        stage("triggers").register(
            "intake",
            runtime.spawn(async move {
                stop.wait().await;
                on.stopping.store(true, Ordering::SeqCst);
                on.inbox.close();
            }),
        );
        // cycle: the loop; a step under way is finished.
        stage("cycle").register(
            "loop",
            runtime.spawn(main_loop(shared.clone(), stage("cycle"))),
        );
        // notices: subscribers are told the stream has ended.
        let (stop, on) = (stage("notices"), shared.clone());
        stage("notices").register(
            "broadcast",
            runtime.spawn(async move {
                stop.wait().await;
                on.notices.close();
                on.decisions.close();
            }),
        );
        // leader: the lease is given up, so that another engine can
        // lead at once.
        let (stop, on) = (stage("leader"), shared.clone());
        stage("leader").register(
            "lease",
            runtime.spawn(async move {
                stop.wait().await;
                let stepped = tokio::task::spawn_blocking(move || on.core().step_down()).await;
                if let Ok(Err(error)) = stepped {
                    tracing::warn!(%error, "giving up the leadership");
                }
            }),
        );
        // mirror: the watch.
        stage("mirror").register(
            "watch",
            runtime.spawn(watch_loop(shared.clone(), stage("mirror"))),
        );

        Ok(EngineHandle {
            shared,
            _stop: Arc::new(StopOnDrop(plan.clone())),
            plan,
        })
    }
}

async fn main_loop(shared: Arc<Shared>, stop: Shutdown) {
    let mut failures: u32 = 0;
    loop {
        let pause = if failures > 0 {
            (Duration::from_millis(50) * failures).min(MAX_BACKOFF)
        } else {
            let now = shared.clock.now();
            let wake = shared.core().next_wakeup(now);
            Duration::from_millis(wake.saturating_sub(now).as_millis()).max(MIN_PAUSE)
        };
        tokio::select! {
            biased;
            () = stop.wait() => return,
            () = shared.wake.notified() => {}
            () = shared.inbox.arrived() => {}
            () = tokio::time::sleep(pause) => {}
        }
        if stop.is_triggered() {
            return;
        }
        let on = shared.clone();
        match tokio::task::spawn_blocking(move || on.step()).await {
            Ok(Ok(report)) => {
                failures = 0;
                for warning in &report.warnings {
                    tracing::warn!(node = %shared.config.node_id, "{warning}");
                }
                if let Some((seq, why)) = &report.conflict {
                    tracing::info!(node = %shared.config.node_id, unit = seq, "conflict: {why}");
                }
            }
            Ok(Err(error)) => {
                failures = failures.saturating_add(1);
                tracing::error!(node = %shared.config.node_id, %error, "a step failed");
            }
            Err(error) => {
                failures = failures.saturating_add(1);
                tracing::error!(node = %shared.config.node_id, %error, "a step panicked");
            }
        }
    }
}

async fn watch_loop(shared: Arc<Shared>, stop: Shutdown) {
    loop {
        let revision = shared.store.current_revision();
        let from = revision.checked_next().unwrap_or(revision);
        let mut stream = match shared.store.watch(ROOT.as_bytes(), from) {
            Ok(stream) => stream,
            Err(error) => {
                tracing::warn!(%error, "the engine's watch could not be opened");
                tokio::select! {
                    () = stop.wait() => return,
                    () = tokio::time::sleep(Duration::from_millis(100)) => continue,
                }
            }
        };
        loop {
            tokio::select! {
                () = stop.wait() => return,
                item = stream.next() => match item {
                    Some(Ok(_)) => shared.wake.notify_one(),
                    // Let go by the store: what it missed, the core's
                    // own watch brings. Watch again from now.
                    Some(Err(_)) => {
                        shared.wake.notify_one();
                        break;
                    }
                    // The store is gone.
                    None => return,
                },
            }
        }
    }
}

impl EngineHandle {
    fn accepting(&self) -> Result<()> {
        if self.shared.stopping.load(Ordering::SeqCst) {
            Err(EngineError::Shutdown)
        } else {
            Ok(())
        }
    }

    /// Hands in a workload: see
    /// [`submit_workload`](crate::lifecycle_driver::submit_workload).
    /// Any engine takes submissions, leader or not.
    ///
    /// # Errors
    ///
    /// [`EngineError::Refused`] if the workload does not fit the
    /// cluster's queues or one of its ID is already stored,
    /// [`EngineError::Shutdown`] if the engine is stopping, and
    /// [`EngineError::Store`] if the store fails.
    pub fn submit_workload(&self, workload: Workload) -> Result<Revision> {
        self.accepting()?;
        let view = Arc::clone(
            &self
                .shared
                .admission
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        );
        submit_with(
            &*self.shared.store,
            &view.priorities,
            &view.queues,
            &view.models,
            workload,
            self.shared.clock.now(),
        )
    }

    /// Asks for a workload to be withdrawn: see
    /// [`withdraw_workload`].
    ///
    /// # Errors
    ///
    /// As that function, and [`EngineError::Shutdown`] if the engine is
    /// stopping.
    pub fn withdraw_workload(&self, id: &WorkloadId) -> Result<()> {
        self.accepting()?;
        withdraw_workload(&*self.shared.store, &self.shared.inbox, id)
    }

    /// Pushes a signal into the engine's inbox, for its next cycle.
    ///
    /// # Errors
    ///
    /// [`Dropped`], holding the signal, if the inbox is full or the
    /// engine is stopping.
    pub fn push_signal(&self, signal: Signal) -> core::result::Result<(), Dropped> {
        self.shared.inbox.push(signal)
    }

    /// Asks for a cycle as soon as the minimum gap allows. Nothing
    /// happens if the engine does not lead, or is stopping.
    pub fn trigger_now(&self) {
        if self.accepting().is_ok() {
            self.shared.manual.store(true, Ordering::SeqCst);
            self.shared.wake.notify_one();
        }
    }

    /// Wakes the engine's loop for a step now, without asking for a
    /// cycle: after the clock it runs on was moved.
    pub fn wake(&self) {
        self.shared.wake.notify_one();
    }

    /// A receiver of every notice the engine sends from now on.
    #[must_use]
    pub fn subscribe_notices(&self) -> broadcast::Receiver<(NoticeId, Notice)> {
        self.shared.notices.subscribe()
    }

    /// A receiver of every decision that commits from now on, in the
    /// order they commit: what [`explain`](Self::explain) is told of.
    #[must_use]
    pub fn subscribe_decisions(&self) -> broadcast::Receiver<DecisionRecord> {
        self.shared.decisions.subscribe()
    }

    /// Receivers of every notice and every decision from now on, taken
    /// between two steps, with the number of the first cycle they see
    /// whole.
    ///
    /// Subscribing by [`subscribe_notices`](Self::subscribe_notices)
    /// may happen while a cycle is sending, and so see part of it. This
    /// waits for a step under way to end: it may block for as long as a
    /// step takes.
    #[must_use]
    pub fn subscribe_events(&self) -> EngineEvents {
        let core = self.shared.core();
        let counter = core.mirror().carry.cycle_counter;
        EngineEvents {
            notices: self.shared.notices.subscribe(),
            decisions: self.shared.decisions.subscribe(),
            // The stored counter is the next cycle's number only if
            // this engine wrote it and has not used it. Otherwise a
            // cycle may have had it already, here or on another
            // engine, and the next takes a later one.
            from_cycle: if core.reserved == Some(counter) {
                counter
            } else {
                counter.saturating_add(1)
            },
        }
    }

    /// A signal that is triggered when the engine starts to stop: by
    /// [`shutdown`](Self::shutdown), or because its last handle was
    /// dropped. Holding it does not keep the engine running.
    #[must_use]
    pub fn stopping(&self) -> Shutdown {
        self.plan
            .stage("triggers")
            .map(Shutdown::child)
            .unwrap_or_default()
    }

    /// The engine at a glance, as of its last step.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        self.shared
            .status
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The latest decision about `workload` that committed.
    #[must_use]
    pub fn explain(&self, workload: &WorkloadId) -> Option<DecisionRecord> {
        self.shared
            .explain
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .why(workload)
            .cloned()
    }

    /// The engine's mirror as of the last step that moved it: what
    /// the engine knows of the cluster, to be read and never written.
    /// It trails the store by at most a step.
    #[must_use]
    pub fn mirror_view(&self) -> Arc<MirrorView> {
        Arc::clone(
            &self
                .shared
                .view
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    /// How many steps the engine has taken, failed ones included.
    /// What the handle shows is as of the last of them: a caller that
    /// [wakes](Self::wake) the engine and waits for the count to go up
    /// has seen a whole step since.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.shared.steps.load(Ordering::SeqCst)
    }

    /// The time on the clock the engine runs on.
    #[must_use]
    pub fn now(&self) -> Timestamp {
        self.shared.clock.now()
    }

    /// The engine's metrics in the Prometheus text format.
    #[must_use]
    pub fn metrics_text(&self) -> String {
        self.shared.metrics.encode_text()
    }

    /// The engine's inbox.
    #[must_use]
    pub fn inbox(&self) -> &SignalInbox {
        &self.shared.inbox
    }

    /// Stops the engine, one stage after the other, each waited for:
    ///
    /// 1. **triggers**: no more submissions, signals or requests for a
    ///    cycle are taken;
    /// 2. **cycle**: the loop ends; a step under way is finished
    ///    first;
    /// 3. **notices**: subscribers are told the stream has ended;
    /// 4. **leader**: the leadership is given up, so that another
    ///    engine can lead at once;
    /// 5. **mirror**: the watch ends.
    ///
    /// All of it has the engine's `shutdown_grace`; a task that has not
    /// ended by then is aborted and named in the report. Calling it
    /// again finds nothing left to stop.
    pub async fn shutdown(&self) -> ShutdownReport {
        self.plan.run(self.shared.config.shutdown_grace).await
    }

    /// Stops the engine the way a crash would, as far as one process
    /// can do that to itself: its tasks are aborted where they stand.
    /// Nothing is handed over: **the leadership is not given up**, so
    /// another engine leads only once the lease has run out, and the
    /// store is left as the last commit left it.
    ///
    /// A step under way cannot be cut and is waited for; no step
    /// starts after the call returns. Subscribers are told their
    /// streams have ended, and the handles take no more work. For
    /// tests of what follows a crash.
    pub async fn abort(&self) {
        self.shared.stopping.store(true, Ordering::SeqCst);
        self.plan.abort().await;
        self.shared.inbox.close();
        self.shared.notices.close();
        self.shared.decisions.close();
        // The step the loop had started, if any, runs on a thread of
        // its own: it has the core until it is done.
        let shared = self.shared.clone();
        let _ = tokio::task::spawn_blocking(move || drop(shared.core())).await;
    }
}
