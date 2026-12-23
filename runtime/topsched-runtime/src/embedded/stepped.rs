//! [`SteppedRuntime`]: the runtime layer as a deterministic machine,
//! stepped by hand.
//!
//! A store in memory, an [`EngineCore`] on it, a clock that moves only
//! when it is told to and, if wanted, an [`AutoAgent`] in the place of
//! the world outside. No thread, no socket, no wall clock and no
//! source of randomness that is not seeded: two runtimes made the same
//! way and driven the same way do the same things in the same order,
//! and their [`EventLog`]s are the same byte for byte.
//!
//! # One step
//!
//! [`SteppedRuntime::step`] does, at the time on the clock and in this
//! order:
//!
//! 1. **The agent ticks.** It is shown what the engine's mirror has
//!    of the allocations and the notices of the step before, and the
//!    signals it answers with go into the engine's inbox.
//! 2. **The engine steps**: [`EngineCore::step`].
//! 3. **What the step did is taken down.** The units that committed
//!    and the decisions they carry go to the event log, and the new
//!    notices to the log and to the agent, for its next tick.
//!
//! The clock does not move in a step: [`advance`](SteppedRuntime::advance)
//! moves it, and [`run_until`](SteppedRuntime::run_until) and
//! [`run_for`](SteppedRuntime::run_for) step and advance in turns.
//!
//! # What the views show
//!
//! [`workload`](SteppedRuntime::workload),
//! [`allocations`](SteppedRuntime::allocations) and
//! [`mirror_view`](SteppedRuntime::mirror_view) read the engine's
//! mirror, which is the store as of the start of the last step: what a
//! step commits, the next step's mirror has. A workload handed in is
//! in the store at once and in the views after one step.
//!
//! ```
//! use topsched_runtime::embedded::{AgentBehaviour, SteppedRuntime};
//! use topsched_runtime::prelude::*;
//! use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
//! let mut runtime = SteppedRuntime::new(
//!     bundle.clone(),
//!     EngineConfig::default(),
//!     Some(AgentBehaviour::instant()),
//! )?;
//!
//! // A gang of 16 GPUs that runs for five seconds.
//! let mut factory = WorkloadFactory::new(&bundle, 1);
//! let gang = factory.training(16, 8, 1, Some(DurationMs::from_millis(5_000)))?;
//! let id = gang.id().clone();
//! runtime.submit(gang)?;
//!
//! // Placed, started by the agent, run and finished: a step a second.
//! let ended = runtime.run_until(
//!     |runtime| {
//!         runtime
//!             .workload(&id)
//!             .is_some_and(|record| !record.is_live())
//!     },
//!     60,
//!     1_000,
//! )?;
//! assert!(ended.is_some());
//! assert_eq!(runtime.live_allocations().count(), 0);
//! assert!(runtime.check().is_empty());
//! assert!(runtime.log().to_json_lines().lines().count() > 5);
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::{self, error::TryRecvError};

use topsched_engine::engine::ENGINE_STORE_LIMITS;
use topsched_engine::lifecycle_driver::cluster_models;
use topsched_engine::topsched_core::admission::{PendingEntry, RunningEntry};
use topsched_engine::topsched_core::prelude::{
    Allocation, AllocationId, AllocationState, Clock, ComponentRef, DecisionKind, DecisionRecord,
    DurationMs, HealthRecord, ManualClock, Notice, Revision, Signal, Timestamp, Topology, Workload,
    WorkloadId,
};
use topsched_engine::{
    submit_workload, withdraw_workload, CollectingSink, EngineConfig, EngineCore, EngineError,
    Mirror, MirrorView, NoticeId, StepReport, WorkloadRecord, WorkloadStatus,
};
use topsched_store::{
    Codec, Compare, JsonCodec, Key, KvStore, MemoryStore, Op, TxnRequest, SCHEMA_V1,
};

use super::agent::{AgentBehaviour, AgentEvent, AutoAgent};
use super::Result;
use crate::testing::BootstrapBundle;

// ---------------------------------------------------------------------
// The event log
// ---------------------------------------------------------------------

/// Who sent a signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Sender {
    /// Whoever drives the runtime:
    /// [`push_signal`](SteppedRuntime::push_signal) or
    /// [`withdraw`](SteppedRuntime::withdraw).
    Caller,
    /// The runtime's [`AutoAgent`].
    Agent,
}

/// Something that happened in a [`SteppedRuntime`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Event {
    /// A workload was handed in.
    Submission {
        /// The workload.
        workload: WorkloadId,
        /// The hash of what it asks for.
        spec_hash: u64,
        /// How many GPUs it asks for.
        gpus: u32,
        /// The revision the store took it at.
        revision: Revision,
    },
    /// A signal went into the engine's inbox.
    Signal {
        /// Who sent it.
        from: Sender,
        /// The signal.
        signal: Signal,
    },
    /// A unit of a cycle committed.
    Unit {
        /// The cycle.
        cycle: u64,
        /// The unit's number within the cycle.
        seq: u32,
        /// The revision of its transaction.
        revision: Revision,
    },
    /// The engine sent a notice.
    Notice {
        /// The notice's ID.
        id: NoticeId,
        /// The notice.
        notice: Notice,
    },
    /// A decision committed.
    Decision(DecisionRecord),
    /// Decisions that committed and were not taken down: a cycle
    /// decided more than the engine's `channels.notices_capacity`
    /// holds at once.
    Lost {
        /// How many.
        decisions: u64,
    },
    /// Something whoever drives the runtime wanted taken down: what
    /// happened outside the scheduler, such as a job that failed, with
    /// a short, stable name for the kind of thing and what it was.
    Note {
        /// The kind of thing.
        code: String,
        /// What happened.
        detail: String,
    },
}

impl Event {
    /// The event's name as serialized, for example `submission`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Submission { .. } => "submission",
            Self::Signal { .. } => "signal",
            Self::Unit { .. } => "unit",
            Self::Notice { .. } => "notice",
            Self::Decision(_) => "decision",
            Self::Lost { .. } => "lost",
            Self::Note { .. } => "note",
        }
    }
}

/// An [`Event`], and when it happened.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    /// The number of the step it happened in, counted from one. What
    /// happens between two steps has the number of the step before:
    /// zero, before the first.
    pub step: u64,
    /// The time on the runtime's clock.
    pub at: Timestamp,
    /// What happened.
    pub event: Event,
}

/// Everything that happened in a [`SteppedRuntime`], in the order it
/// happened: every submission, every signal, every unit that
/// committed, every notice and every decision.
///
/// The log is what two runs are compared by.
/// [`to_json_lines`](Self::to_json_lines) writes it as one JSON object
/// a line, with nothing in it that differs between two runs that did
/// the same: no wall-clock time, no address, no order left to chance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EventLog {
    entries: Vec<Entry>,
}

impl EventLog {
    /// An empty log.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes down `event`, which happened in or after `step` at `at`.
    pub fn record(&mut self, step: u64, at: Timestamp, event: Event) {
        self.entries.push(Entry { step, at, event });
    }

    /// The entries, in order.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Adds the entries of `other` after those there are, in their
    /// order: for a log that is taken from a runtime bit by bit.
    pub fn append(&mut self, mut other: Self) {
        self.entries.append(&mut other.entries);
    }

    /// The notes, in the order they were taken down: each with its
    /// time, its code and its detail.
    pub fn notes(&self) -> impl Iterator<Item = (Timestamp, &str, &str)> + '_ {
        self.entries.iter().filter_map(|entry| match &entry.event {
            Event::Note { code, detail } => Some((entry.at, code.as_str(), detail.as_str())),
            _ => None,
        })
    }

    /// How many entries there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing has happened.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many entries there are of each kind of event, by
    /// [`Event::kind`].
    #[must_use]
    pub fn counts(&self) -> BTreeMap<&'static str, u64> {
        let mut counts = BTreeMap::new();
        for entry in &self.entries {
            *counts.entry(entry.event.kind()).or_default() += 1;
        }
        counts
    }

    /// The decisions, in the order they committed.
    pub fn decisions(&self) -> impl Iterator<Item = &DecisionRecord> + '_ {
        self.entries.iter().filter_map(|entry| match &entry.event {
            Event::Decision(record) => Some(record),
            _ => None,
        })
    }

    /// The signals, with who sent each, in the order they were sent.
    pub fn signals(&self) -> impl Iterator<Item = (Sender, &Signal)> + '_ {
        self.entries.iter().filter_map(|entry| match &entry.event {
            Event::Signal { from, signal } => Some((*from, signal)),
            _ => None,
        })
    }

    /// The notices, in the order they were sent.
    pub fn notices(&self) -> impl Iterator<Item = (NoticeId, &Notice)> + '_ {
        self.entries.iter().filter_map(|entry| match &entry.event {
            Event::Notice { id, notice } => Some((*id, notice)),
            _ => None,
        })
    }

    /// Writes the log as JSON lines: one entry a line, each ended by a
    /// line feed.
    ///
    /// # Errors
    ///
    /// Whatever `out` fails with.
    pub fn write_json_lines(&self, mut out: impl io::Write) -> io::Result<()> {
        for entry in &self.entries {
            serde_json::to_writer(&mut out, entry)?;
            out.write_all(b"\n")?;
        }
        Ok(())
    }

    /// The log as JSON lines. See
    /// [`write_json_lines`](Self::write_json_lines).
    #[must_use]
    pub fn to_json_lines(&self) -> String {
        let mut bytes = Vec::new();
        self.write_json_lines(&mut bytes)
            .expect("a vector takes what is written to it");
        String::from_utf8(bytes).expect("JSON is UTF-8")
    }

    /// Reads a log back from its JSON lines. Empty lines are passed
    /// over.
    ///
    /// # Errors
    ///
    /// The line that is not an entry, by its number from one, and why.
    pub fn from_json_lines(text: &str) -> core::result::Result<Self, String> {
        let mut entries = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let entry = serde_json::from_str(line)
                .map_err(|error| format!("line {}: {error}", index + 1))?;
            entries.push(entry);
        }
        Ok(Self { entries })
    }
}

// ---------------------------------------------------------------------
// The runtime
// ---------------------------------------------------------------------

/// What a [`SteppedRuntime::run_for`] came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunSummary {
    /// The steps taken.
    pub steps: u64,
    /// Of them, those that ran a cycle.
    pub cycles: u64,
    /// The units that committed.
    pub units_committed: u64,
    /// The cycles that lost a unit to another write.
    pub conflicts: u64,
}

/// Store, engine, clock and agent in one value, stepped by hand. See
/// the [module documentation](self).
pub struct SteppedRuntime {
    store: Arc<MemoryStore>,
    engine: EngineCore,
    /// Shared: whoever made the runtime with
    /// [`with_clock`](SteppedRuntime::with_clock) may move it too.
    clock: Arc<ManualClock>,
    sink: Arc<CollectingSink>,
    agent: Option<AutoAgent>,
    log: EventLog,
    decisions: broadcast::Receiver<DecisionRecord>,
    /// The notices of the last step, for the agent's next tick.
    unseen: Vec<Notice>,
    /// Signals of the agent the inbox had no room for, oldest first.
    backlog: VecDeque<Signal>,
    /// The cycle whose units are in the log: its number and its time.
    logged: Option<(u64, Timestamp)>,
    steps: u64,
}

/// A record as the engine stores it.
fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    Ok(JsonCodec
        .encode(value, SCHEMA_V1)
        .map_err(EngineError::from)?)
}

/// Whether `component` is part of `topology`.
fn has_component(topology: &Topology, component: ComponentRef) -> bool {
    match component {
        ComponentRef::Gpu(id) => topology.gpu(id).is_some(),
        ComponentRef::Nic(id) => topology.nic(id).is_some(),
        ComponentRef::Node(id) => topology.node(id).is_some(),
        ComponentRef::Link(id) => topology.link(id).is_some(),
        ComponentRef::Switch(id) => topology.switch(id).is_some(),
        ComponentRef::Domain(id) => topology.domain(id).is_some(),
        ComponentRef::Plane(id) => {
            topology.nics().any(|nic| nic.plane() == id)
                || topology.switches().any(|switch| switch.plane == Some(id))
        }
    }
}

impl fmt::Debug for SteppedRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SteppedRuntime")
            .field("now", &self.clock.now())
            .field("steps", &self.steps)
            .field("events", &self.log.len())
            .field("engine", &self.engine)
            .finish_non_exhaustive()
    }
}

impl SteppedRuntime {
    /// The time on the clock of a new runtime: 1 000 seconds after the
    /// epoch, so that nothing is ever at time zero.
    pub const START: Timestamp = Timestamp::from_millis(1_000_000);

    /// A runtime on a new store in memory, bootstrapped with `bundle`,
    /// with an engine set up as `config` says and, if `agent` is
    /// given, an [`AutoAgent`] that behaves so.
    ///
    /// The engine leads nothing and has decided nothing until the
    /// first step. `config.store` is not looked at.
    ///
    /// # Errors
    ///
    /// [`EmbeddedError::Engine`](super::EmbeddedError::Engine), as
    /// [`bootstrap`](topsched_engine::bootstrap) and
    /// [`EngineCore::open`].
    pub fn new(
        bundle: BootstrapBundle,
        config: EngineConfig,
        agent: Option<AgentBehaviour>,
    ) -> Result<Self> {
        Self::with_clock(
            bundle,
            config,
            agent,
            Arc::new(ManualClock::new(Self::START)),
        )
    }

    /// [`new`](Self::new), on `clock` instead of a clock of its own:
    /// for a caller that keeps time itself, such as a simulator that
    /// moves the clock from event to event. The runtime reads the
    /// clock, and moves it when [`advance`](Self::advance) is called;
    /// the caller may move it too. Nothing stops it from being set
    /// back; a caller that keeps time should not.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn with_clock(
        bundle: BootstrapBundle,
        config: EngineConfig,
        agent: Option<AgentBehaviour>,
        clock: Arc<ManualClock>,
    ) -> Result<Self> {
        let store = Arc::new(MemoryStore::new(ENGINE_STORE_LIMITS).map_err(EngineError::from)?);
        bundle.apply(&*store)?;
        let sink = Arc::new(CollectingSink::new());
        let engine = EngineCore::open(config, store.clone() as Arc<dyn KvStore>, sink.clone())?;
        let decisions = engine.decision_broadcast().subscribe();
        Ok(Self {
            store,
            engine,
            clock,
            sink,
            agent: agent.map(AutoAgent::new),
            log: EventLog::new(),
            decisions,
            unseen: Vec::new(),
            backlog: VecDeque::new(),
            logged: None,
            steps: 0,
        })
    }

    // -- Driving it ----------------------------------------------------

    /// Hands in a workload, as
    /// [`submit_workload`] does, at
    /// the time on the clock. Returns the revision the store took it
    /// at. The next step's cycle sees it.
    ///
    /// # Errors
    ///
    /// [`EngineError::Refused`] if the workload does not fit the
    /// cluster's queues or one of its ID is already there.
    pub fn submit(&mut self, workload: Workload) -> Result<Revision> {
        let now = self.clock.now();
        let (id, spec_hash, gpus) = (
            workload.id().clone(),
            workload.spec_hash(),
            workload.total_gpus(),
        );
        let revision = submit_workload(&*self.store, self.engine.mirror(), workload, now)?;
        let event = Event::Submission {
            workload: id,
            spec_hash,
            gpus,
            revision,
        };
        self.log.record(self.steps, now, event);
        Ok(revision)
    }

    /// Asks for a workload to be withdrawn, as
    /// [`withdraw_workload`] does:
    /// a [`Signal::Withdraw`] for the next cycle.
    ///
    /// # Errors
    ///
    /// [`EngineError::Refused`] if there is no such workload or it has
    /// ended.
    pub fn withdraw(&mut self, workload: &WorkloadId) -> Result<()> {
        withdraw_workload(&*self.store, self.engine.inbox(), workload)?;
        let signal = Signal::Withdraw {
            workload: workload.clone(),
        };
        self.took(Sender::Caller, signal);
        Ok(())
    }

    /// Puts a signal into the engine's inbox, for the next cycle.
    ///
    /// # Errors
    ///
    /// [`EngineError::Refused`] if the inbox is full.
    pub fn push_signal(&mut self, signal: Signal) -> Result<()> {
        self.engine
            .inbox()
            .push(signal.clone())
            .map_err(|dropped| EngineError::Refused(format!("{dropped}: the inbox is full")))?;
        self.took(Sender::Caller, signal);
        Ok(())
    }

    /// Writes the health of a component, as the API's `set_health`
    /// does: the record replaces whatever the store has of the
    /// component. The engine learns of it at its next step.
    ///
    /// # Errors
    ///
    /// [`EngineError::Refused`] if the cluster has no such component.
    pub fn set_health(&mut self, record: &HealthRecord) -> Result<Revision> {
        let component = record.component();
        if !has_component(&self.engine.mirror().topology, component) {
            return Err(EngineError::Refused(format!(
                "the cluster has no component {component:?}"
            ))
            .into());
        }
        let key = Key::health(&component).to_bytes();
        let value = encode(record)?;
        let written = self
            .store
            .txn(TxnRequest::when([]).then([Op::put(key, value)]))
            .map_err(EngineError::from)?;
        Ok(written.revision)
    }

    /// Puts a workload into the store as one that runs on
    /// `allocation`, as if a cycle had placed it and it had started at
    /// the time on the clock: for a cluster that is not empty when a
    /// run begins. The engine learns of it at its next step.
    ///
    /// The workload is charged to its queue as borrowing nothing: the
    /// caller sees to it that the queue's guarantee has the room.
    ///
    /// # Errors
    ///
    /// [`EngineError::Refused`] if the workload does not fit the
    /// cluster's queues, the allocation is not a Running allocation of
    /// the workload on GPUs of one model of the cluster, a workload of
    /// that ID is already stored, or one of the GPUs is claimed.
    /// Nothing is written then.
    pub fn preload_running(
        &mut self,
        workload: Workload,
        allocation: &Allocation,
    ) -> Result<Revision> {
        let now = self.clock.now();
        let mirror = self.engine.mirror();
        let id = workload.id().clone();
        let refused = |why: String| EngineError::Refused(format!("workload {id}: {why}"));
        if allocation.workload() != &id || allocation.state() != AllocationState::Running {
            return Err(refused(format!(
                "allocation {} is a {} allocation of workload {}",
                allocation.id(),
                allocation.state(),
                allocation.workload()
            ))
            .into());
        }
        let gpus = allocation.gpus();
        let mut models = gpus.iter().map(|gpu| {
            mirror
                .topology
                .gpu(*gpu)
                .map(|found| found.spec.model().clone())
        });
        let model = match models.next().flatten() {
            Some(model) if models.all(|other| other.as_ref() == Some(&model)) => model,
            _ => {
                return Err(refused(format!(
                    "allocation {} is not on GPUs of one model of the cluster",
                    allocation.id()
                ))
                .into())
            }
        };
        let mut started = PendingEntry::from_workload(
            &workload,
            &mirror.priorities,
            &mirror.queue_registry,
            &cluster_models(&mirror.topology),
        )
        .map_err(|error| refused(error.to_string()))?;
        started.pending_since = started.pending_since.max(now);
        let held = u32::try_from(gpus.len()).unwrap_or(u32::MAX);
        let running = RunningEntry::starting(
            &started,
            allocation.id().clone(),
            model,
            held,
            0,
            workload.lifecycle().checkpoint_grace(),
            now,
        );
        let record = WorkloadRecord {
            spec: workload,
            status: WorkloadStatus::Running { started, running },
        };
        let workload_key = Key::workload(&id).to_bytes();
        let allocation_key = Key::allocation(allocation.id()).to_bytes();
        let mut compares = vec![
            Compare::missing(workload_key.clone()),
            Compare::missing(allocation_key.clone()),
        ];
        let mut ops = vec![
            Op::put(allocation_key, encode(allocation)?),
            Op::put(workload_key, encode(&record)?),
        ];
        for gpu in gpus {
            let claim = Key::gpu_claim(gpu).to_bytes();
            compares.push(Compare::missing(claim.clone()));
            ops.push(Op::put(claim, encode(allocation.id())?));
        }
        let written = self
            .store
            .txn(TxnRequest::when(compares).then(ops))
            .map_err(EngineError::from)?;
        if !written.succeeded {
            return Err(refused(
                "it is stored already, or a GPU of its allocation is claimed".into(),
            )
            .into());
        }
        let event = Event::Submission {
            workload: id,
            spec_hash: record.spec.spec_hash(),
            gpus: record.spec.total_gpus(),
            revision: written.revision,
        };
        self.log.record(self.steps, now, event);
        Ok(written.revision)
    }

    /// Starts the engine again, as after a crash: the engine is
    /// dropped as it stands and another is opened on the store, with
    /// the same settings and under the same name.
    ///
    /// What the old engine held in memory is gone with it: the signals
    /// in its inbox that no cycle had taken, and what it knew of its
    /// own lease. The lease itself is still in the store, so the new
    /// engine does not lead until the old lease has run out, as a
    /// standby that takes over would not; everything a cycle carries
    /// from one run to the next is in the store and is taken up. The
    /// log, the clock and the store stay as they are, and an
    /// [`AutoAgent`] begins again from what the store shows.
    ///
    /// # Errors
    ///
    /// As [`EngineCore::open`]. The old engine stays if a new one
    /// cannot be opened.
    pub fn restart_engine(&mut self) -> Result<()> {
        let config = self.engine.config().clone();
        let engine = EngineCore::open(
            config,
            self.store.clone() as Arc<dyn KvStore>,
            self.sink.clone(),
        )?;
        self.decisions = engine.decision_broadcast().subscribe();
        self.engine = engine;
        self.logged = None;
        if let Some(agent) = &mut self.agent {
            agent.resync();
        }
        Ok(())
    }

    /// The notices of the steps since they were last taken, oldest
    /// first: for a caller that stands in for the world outside the
    /// scheduler itself, where the runtime has no agent to show them
    /// to. With an agent, the agent has taken them.
    pub fn take_notices(&mut self) -> Vec<Notice> {
        std::mem::take(&mut self.unseen)
    }

    /// Takes down a signal the inbox took.
    fn took(&mut self, from: Sender, signal: Signal) {
        let event = Event::Signal { from, signal };
        self.log.record(self.steps, self.clock.now(), event);
    }

    /// Moves the clock on by `ms` milliseconds, and returns the time
    /// it shows then. Nothing else happens until the next step.
    pub fn advance(&mut self, ms: u64) -> Timestamp {
        self.clock.advance(DurationMs::from_millis(ms))
    }

    /// One step, at the time on the clock: the agent ticks, the engine
    /// steps, and what came of it is taken down. See the
    /// [module documentation](self#one-step).
    ///
    /// # Errors
    ///
    /// As [`EngineCore::step`]. The step is counted, and what it did
    /// before it failed is in the log.
    pub fn step(&mut self) -> Result<StepReport> {
        self.step_with(false)
    }

    /// As [`step`](Self::step), with the engine stepped
    /// [lazily](EngineCore::step_lazily): a cycle that would start on
    /// the timer alone and has nothing to decide is passed over. For a
    /// caller that steps through a long, quiet time and has asked the
    /// engine that nothing is due:
    /// [`has_time_dependent_work`](EngineCore::has_time_dependent_work).
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step).
    pub fn step_lazily(&mut self) -> Result<StepReport> {
        self.step_with(true)
    }

    /// The earliest time, at or after the time on the clock, at which
    /// a step has something to do if nothing else happens until then:
    /// [`EngineCore::next_wakeup`], as of now.
    #[must_use]
    pub fn next_wakeup(&self) -> Timestamp {
        self.engine.next_wakeup(self.clock.now())
    }

    fn step_with(&mut self, lazily: bool) -> Result<StepReport> {
        self.steps += 1;
        let now = self.clock.now();

        // 1. The agent, and its signals into the inbox.
        if let Some(agent) = &mut self.agent {
            let mut events = agent.observe(self.engine.mirror());
            events.extend(self.unseen.drain(..).map(AgentEvent::Notice));
            self.backlog.extend(agent.tick(now, &events));
        }
        while let Some(signal) = self.backlog.pop_front() {
            match self.engine.inbox().push(signal.clone()) {
                Ok(()) => self.took(Sender::Agent, signal),
                // No room: it waits its turn, ahead of the rest.
                Err(dropped) => {
                    self.backlog.push_front(dropped.0);
                    break;
                }
            }
        }

        // 2. The engine.
        let stepped = if lazily {
            self.engine.step_lazily(now)
        } else {
            self.engine.step(now)
        };

        // 3. What it did.
        self.take_down_units(now);
        loop {
            match self.decisions.try_recv() {
                Ok(record) => self.log.record(self.steps, now, Event::Decision(record)),
                Err(TryRecvError::Lagged(decisions)) => {
                    self.log.record(self.steps, now, Event::Lost { decisions });
                }
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            }
        }
        for (id, notice) in self.sink.take() {
            let event = Event::Notice {
                id,
                notice: notice.clone(),
            };
            self.log.record(self.steps, now, event);
            self.unseen.push(notice);
        }
        Ok(stepped?)
    }

    /// The units of the engine's last cycle, into the log, unless they
    /// are there: a step that ran no cycle leaves the cycle of an
    /// earlier step.
    fn take_down_units(&mut self, now: Timestamp) {
        let Some(cycle) = self.engine.status().last_cycle else {
            return;
        };
        let ran = (cycle.number, cycle.at);
        if self.logged == Some(ran) {
            return;
        }
        self.logged = Some(ran);
        let committed = self
            .engine
            .last_commit()
            .map(|commit| commit.committed.clone())
            .unwrap_or_default();
        for (seq, revision) in committed {
            let event = Event::Unit {
                cycle: cycle.number,
                seq,
                revision,
            };
            self.log.record(self.steps, now, event);
        }
    }

    /// Steps, and moves the clock on by `step_ms` after each step,
    /// until `predicate` holds or `max_steps` steps are taken.
    ///
    /// The predicate is asked before every step and once after the
    /// last. Returns after how many steps it held: zero if it held
    /// from the start, and `None` if it never did.
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step); the run ends there.
    pub fn run_until(
        &mut self,
        mut predicate: impl FnMut(&Self) -> bool,
        max_steps: u64,
        step_ms: u64,
    ) -> Result<Option<u64>> {
        for taken in 0..max_steps {
            if predicate(self) {
                return Ok(Some(taken));
            }
            self.step()?;
            self.advance(step_ms);
        }
        Ok(predicate(self).then_some(max_steps))
    }

    /// Steps every `step_ms` milliseconds until `duration_ms` have
    /// gone by on the clock: a step, then the clock moves, and so on.
    /// A `step_ms` of zero counts as one.
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step); the run ends there.
    pub fn run_for(&mut self, duration_ms: u64, step_ms: u64) -> Result<RunSummary> {
        let step_ms = step_ms.max(1);
        let mut summary = RunSummary::default();
        let mut left = duration_ms;
        while left > 0 {
            let report = self.step()?;
            summary.steps += 1;
            summary.cycles += u64::from(report.ran_cycle);
            summary.units_committed += report.units_committed as u64;
            summary.conflicts += u64::from(report.conflict.is_some());
            let by = step_ms.min(left);
            self.advance(by);
            left -= by;
        }
        Ok(summary)
    }

    // -- Looking at it -------------------------------------------------

    /// The time on the clock.
    #[must_use]
    pub fn now(&self) -> Timestamp {
        self.clock.now()
    }

    /// The clock the runtime reads: its own, or the one it was made
    /// with by [`with_clock`](Self::with_clock).
    #[must_use]
    pub fn clock(&self) -> &Arc<ManualClock> {
        &self.clock
    }

    /// How many steps have been taken.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// A workload, as the engine's mirror has it: its spec and where
    /// it stands. `None` if there is none of that ID, or it was handed
    /// in since the last step.
    #[must_use]
    pub fn workload(&self, id: &WorkloadId) -> Option<&WorkloadRecord> {
        self.engine
            .mirror()
            .records
            .get(id)
            .map(|(record, _)| record)
    }

    /// The allocations, as the engine's mirror has them: those that
    /// hold GPUs, and those that are over and kept for the record
    /// until the engine prunes them.
    #[must_use]
    pub fn allocations(&self) -> &BTreeMap<AllocationId, Allocation> {
        self.engine.mirror().snapshot.allocations()
    }

    /// The allocations that hold GPUs: every one that is neither
    /// released nor rolled back, in the order of their IDs.
    pub fn live_allocations(&self) -> impl Iterator<Item = &Allocation> + '_ {
        self.allocations()
            .values()
            .filter(|allocation| !allocation.state().is_terminal())
    }

    /// The allocation `workload` holds, if it holds one.
    #[must_use]
    pub fn allocation_of(&self, workload: &WorkloadId) -> Option<&Allocation> {
        self.live_allocations()
            .find(|allocation| allocation.workload() == workload)
    }

    /// The last decision about `workload`, if a cycle has decided on
    /// it.
    #[must_use]
    pub fn explain(&self, workload: &WorkloadId) -> Option<DecisionRecord> {
        self.engine.explain(workload)
    }

    /// Whether the last decision about `workload` is of `kind`.
    #[must_use]
    pub fn decided(&self, workload: &WorkloadId, kind: DecisionKind) -> bool {
        self.explain(workload)
            .is_some_and(|record| record.kind == kind)
    }

    /// The engine's mirror as it stands: a copy, as an API server
    /// would hand out.
    #[must_use]
    pub fn mirror_view(&self) -> MirrorView {
        MirrorView::of(self.engine.mirror())
    }

    /// Checks the runtime against itself, and returns what is wrong;
    /// nothing, as it should be.
    ///
    /// * The engine's mirror agrees with itself, as [`Mirror::check`]
    ///   verifies: its indexes are what a rebuild gives, its counts
    ///   what a recount gives, and every GPU that holds hardware is
    ///   claimed by its allocation.
    /// * The store agrees with the mirror: a mirror loaded afresh from
    ///   the store, if the store has not moved since the engine's last
    ///   step, is the engine's.
    ///
    /// This recounts everything, in time proportional to the cluster.
    #[must_use]
    pub fn check(&self) -> Vec<String> {
        let mirror = self.engine.mirror();
        let mut found = mirror.check();
        found.extend(
            mirror
                .claim_mismatches()
                .iter()
                .map(|mismatch| format!("claims: {mismatch}")),
        );
        if self.store.current_revision() == mirror.revision {
            match Mirror::load(&*self.store, &self.engine.config().policy) {
                Ok(fresh) => found.extend(
                    mirror
                        .differences(&fresh)
                        .into_iter()
                        .map(|part| format!("the mirror differs from the store in: {part}")),
                ),
                Err(error) => found.push(format!("the store cannot be mirrored: {error}")),
            }
        }
        found
    }

    /// Everything that has happened, in order.
    #[must_use]
    pub fn log(&self) -> &EventLog {
        &self.log
    }

    /// Takes the log so far out of the runtime, which goes on with an
    /// empty one: for a run too long to keep all of in memory, whose
    /// log is written out, or looked at and let go, in parts.
    pub fn take_log(&mut self) -> EventLog {
        std::mem::take(&mut self.log)
    }

    /// The store.
    #[must_use]
    pub fn store(&self) -> &Arc<MemoryStore> {
        &self.store
    }

    /// The engine. What it is asked through this is not in the log.
    #[must_use]
    pub fn engine(&self) -> &EngineCore {
        &self.engine
    }

    /// The engine, to do to it what the runtime has no method for:
    /// ask for a cycle, give up the leadership.
    pub fn engine_mut(&mut self) -> &mut EngineCore {
        &mut self.engine
    }

    /// The agent, if the runtime has one.
    #[must_use]
    pub fn agent(&self) -> Option<&AutoAgent> {
        self.agent.as_ref()
    }
}
