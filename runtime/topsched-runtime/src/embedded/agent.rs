//! [`AutoAgent`]: a stand-in for the world outside the scheduler.
//!
//! A real cluster has fabric controllers that program partitions, and
//! node agents that bind processes to GPUs, start them, checkpoint
//! them and tear them down. The scheduler asks them with notices and
//! hears from them in signals. An embedded runtime has neither, so a
//! workload placed in it would wait for ever for a fabric nobody
//! programs. The agent plays both parts.
//!
//! # What it reacts to
//!
//! The agent sees what a controller outside the scheduler could see,
//! and nothing else: the allocations as the store has them, through
//! an engine's [`Mirror`], and the notices the engine sends. It never
//! looks inside an engine.
//!
//! | It sees | It sends | After |
//! | --- | --- | --- |
//! | An allocation that is Committed | [`Signal::FabricReady`], or [`Signal::FabricFailed`] with a chance of `fabric_failure_bp` | `fabric_delay_ms` |
//! | An allocation that is FabricReady | [`Signal::Bound`] | `bind_delay_ms` |
//! | An allocation that is Bound | [`Signal::Started`] | `start_delay_ms` |
//! | An allocation that is Running, of a workload with an expected runtime | [`Signal::JobFinished`] | that runtime |
//! | [`Notice::ReleaseRequested`], or an allocation that is Releasing | [`Signal::ReleaseConfirmed`], once | `release_delay_ms` |
//! | [`Notice::CheckpointRequested`] or [`Notice::PreemptRequested`] | [`Signal::CheckpointAck`] | `checkpoint_ack_delay_ms` |
//!
//! Each step of an allocation's life is answered when the agent *sees*
//! the allocation in that state, not when it sent the signal before:
//! the agent believes the store, not itself. An allocation that moves
//! on, or goes, before a signal for it is due takes the signal with
//! it: a job that is preempted does not finish.
//!
//! A workload's runtime counts from when the agent sees it run. One
//! that is preempted and placed again runs its whole runtime again.
//!
//! # Step-driven and pure
//!
//! [`AutoAgent::tick`] is the whole agent. It is given the time and
//! what happened, and returns the signals that are due. It reads no
//! clock, starts no task and touches no store; its randomness is a
//! [`SplitMix64`] seeded from [`AgentBehaviour::seed`]. Two agents of
//! one behaviour that are shown the same events at the same times send
//! the same signals in the same order.
//!
//! The order is that of the pending timers, which are kept in a
//! `BTreeMap` keyed by due time, then allocation, then kind of signal.
//!
//! ```
//! use topsched_runtime::embedded::agent::{AgentBehaviour, AgentEvent, AutoAgent, DelayRange};
//! use topsched_runtime::prelude::*;
//!
//! let mut agent = AutoAgent::new(AgentBehaviour {
//!     fabric_delay_ms: DelayRange::fixed(100),
//!     fabric_failure_bp: 0,
//!     ..AgentBehaviour::default()
//! });
//! let allocation: AllocationId = "train-1".parse().unwrap();
//! let seen = AgentEvent::Allocation {
//!     id: allocation.clone(),
//!     workload: "train".parse().unwrap(),
//!     state: AllocationState::Committed,
//!     runtime: None,
//! };
//! // Nothing is due yet; a tenth of a second later the fabric is.
//! assert!(agent.tick(Timestamp::from_millis(1_000), &[seen]).is_empty());
//! assert_eq!(
//!     agent.tick(Timestamp::from_millis(1_100), &[]),
//!     [Signal::FabricReady { allocation }]
//! );
//! ```

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use topsched_engine::topsched_core::cycle::rng::{DetRng, SplitMix64};
use topsched_engine::topsched_core::prelude::{
    AllocationId, AllocationState, DurationMs, Notice, Signal, Timestamp, WorkloadId,
};
use topsched_engine::Mirror;

/// One in this many is a basis point's whole.
const BASIS_POINTS: u64 = 10_000;

/// How long something takes: at least `min` and at most `max`
/// milliseconds, every length as likely as the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DelayRange {
    /// The shortest, in milliseconds.
    pub min: u64,
    /// The longest, in milliseconds. One that is less than `min`
    /// counts as `min`.
    pub max: u64,
}

impl DelayRange {
    /// No time at all.
    pub const ZERO: Self = Self::fixed(0);

    /// From `min` to `max` milliseconds.
    #[must_use]
    pub const fn new(min: u64, max: u64) -> Self {
        Self { min, max }
    }

    /// Always `ms` milliseconds.
    #[must_use]
    pub const fn fixed(ms: u64) -> Self {
        Self { min: ms, max: ms }
    }

    /// A length from the range. A range of one length draws nothing
    /// from `rng`.
    fn sample(self, rng: &mut SplitMix64) -> DurationMs {
        let span = self.max.saturating_sub(self.min);
        let more = match span.checked_add(1) {
            _ if span == 0 => 0,
            Some(lengths) => rng.below(lengths),
            // The whole range of a u64.
            None => rng.next_u64(),
        };
        DurationMs::from_millis(self.min + more)
    }
}

/// How an [`AutoAgent`] behaves: how long each thing takes, how often
/// the fabric fails, and the seed of its randomness.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgentBehaviour {
    /// How long the fabric of an allocation takes to program. Default
    /// 100 to 500 ms.
    pub fabric_delay_ms: DelayRange,
    /// How long binding the processes takes after that. Default 50 to
    /// 200 ms.
    pub bind_delay_ms: DelayRange,
    /// How long the workload takes to start after that. Default 100
    /// to 1 000 ms.
    pub start_delay_ms: DelayRange,
    /// How often programming the fabric fails, in basis points.
    /// Default 200, that is 2 %. More than 10 000 is always.
    pub fabric_failure_bp: u32,
    /// Whether a workload finishes once it has run for its expected
    /// runtime. Workloads that expect none run until something else
    /// ends them. Default true.
    pub runtime_from_workload: bool,
    /// How long a workload takes to acknowledge a checkpoint. Default
    /// 100 to 1 000 ms.
    pub checkpoint_ack_delay_ms: DelayRange,
    /// How long tearing an allocation down takes. Default 50 to
    /// 300 ms.
    pub release_delay_ms: DelayRange,
    /// The seed of the agent's randomness. Default 0.
    pub seed: u64,
}

impl Default for AgentBehaviour {
    fn default() -> Self {
        Self {
            fabric_delay_ms: DelayRange::new(100, 500),
            bind_delay_ms: DelayRange::new(50, 200),
            start_delay_ms: DelayRange::new(100, 1_000),
            fabric_failure_bp: 200,
            runtime_from_workload: true,
            checkpoint_ack_delay_ms: DelayRange::new(100, 1_000),
            release_delay_ms: DelayRange::new(50, 300),
            seed: 0,
        }
    }
}

impl AgentBehaviour {
    /// An agent that answers at once and never fails: every delay
    /// zero, no fabric failures.
    #[must_use]
    pub fn instant() -> Self {
        Self {
            fabric_delay_ms: DelayRange::ZERO,
            bind_delay_ms: DelayRange::ZERO,
            start_delay_ms: DelayRange::ZERO,
            fabric_failure_bp: 0,
            runtime_from_workload: true,
            checkpoint_ack_delay_ms: DelayRange::ZERO,
            release_delay_ms: DelayRange::ZERO,
            seed: 0,
        }
    }

    /// The same behaviour with another seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// The kinds of signal an agent sends, in the order two signals for
/// one allocation that are due at the same time are sent in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SignalKind {
    /// [`Signal::FabricReady`].
    FabricReady,
    /// [`Signal::FabricFailed`].
    FabricFailed,
    /// [`Signal::Bound`].
    Bound,
    /// [`Signal::Started`].
    Started,
    /// [`Signal::JobFinished`].
    JobFinished,
    /// [`Signal::CheckpointAck`].
    CheckpointAck,
    /// [`Signal::ReleaseConfirmed`].
    ReleaseConfirmed,
}

impl SignalKind {
    /// Every kind, in order.
    pub const ALL: [Self; 7] = [
        Self::FabricReady,
        Self::FabricFailed,
        Self::Bound,
        Self::Started,
        Self::JobFinished,
        Self::CheckpointAck,
        Self::ReleaseConfirmed,
    ];

    /// The kinds that answer a state of an allocation, and are void
    /// once the allocation has left it.
    const OF_A_STATE: [Self; 5] = [
        Self::FabricReady,
        Self::FabricFailed,
        Self::Bound,
        Self::Started,
        Self::JobFinished,
    ];
}

/// Something an [`AutoAgent`] is shown.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentEvent {
    /// An allocation, as the store has it. Showing the agent an
    /// allocation it has seen in that state already changes nothing.
    Allocation {
        /// The allocation.
        id: AllocationId,
        /// The workload it is for.
        workload: WorkloadId,
        /// The state it is in.
        state: AllocationState,
        /// How long its workload expects to run, if it says.
        runtime: Option<DurationMs>,
    },
    /// An allocation the store no longer has.
    Gone(AllocationId),
    /// A notice the engine sent.
    Notice(Notice),
}

/// How many signals an agent has sent, and what it holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentStats {
    /// The signals sent, by kind.
    pub sent: BTreeMap<SignalKind, u64>,
    /// The signals that were pending and became void: their
    /// allocation moved on or went.
    pub cancelled: u64,
    /// The checkpoint requests for workloads the agent knew no
    /// allocation of, and has kept for when it sees one.
    pub unplaced: u64,
    /// How often the agent began again from what the store shows: see
    /// [`AutoAgent::resync`].
    pub resyncs: u64,
}

impl AgentStats {
    /// How many signals were sent, of every kind.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.sent.values().sum()
    }

    /// How many signals of `kind` were sent.
    #[must_use]
    pub fn of(&self, kind: SignalKind) -> u64 {
        self.sent.get(&kind).copied().unwrap_or(0)
    }
}

/// An allocation the agent has seen.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Seen {
    workload: WorkloadId,
    state: AllocationState,
}

/// The stand-in for fabric controllers and node agents. See the
/// [module documentation](self).
#[derive(Clone, Debug)]
pub struct AutoAgent {
    behaviour: AgentBehaviour,
    rng: SplitMix64,
    /// The allocations seen, and the state each was last seen in.
    seen: BTreeMap<AllocationId, Seen>,
    /// The signals to send, by when they are due.
    timers: BTreeMap<(Timestamp, AllocationId, SignalKind), Signal>,
    /// When each pending signal is due: the timers, by what they are
    /// for.
    due: BTreeMap<(AllocationId, SignalKind), Timestamp>,
    /// The allocations whose teardown the agent has confirmed, until
    /// the store has let go of them: none is confirmed twice.
    confirmed: BTreeSet<AllocationId>,
    /// Workloads asked to checkpoint that the agent has seen no
    /// allocation of yet.
    unplaced: BTreeSet<WorkloadId>,
    stats: AgentStats,
}

impl AutoAgent {
    /// An agent that behaves as `behaviour` says and has seen nothing.
    #[must_use]
    pub fn new(behaviour: AgentBehaviour) -> Self {
        Self {
            rng: SplitMix64::for_stream(behaviour.seed, "auto-agent"),
            behaviour,
            seen: BTreeMap::new(),
            timers: BTreeMap::new(),
            due: BTreeMap::new(),
            confirmed: BTreeSet::new(),
            unplaced: BTreeSet::new(),
            stats: AgentStats::default(),
        }
    }

    /// How the agent behaves.
    #[must_use]
    pub fn behaviour(&self) -> &AgentBehaviour {
        &self.behaviour
    }

    /// What the agent has sent so far.
    #[must_use]
    pub fn stats(&self) -> &AgentStats {
        &self.stats
    }

    /// How many signals are waiting to become due.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.timers.len()
    }

    /// When the next signal is due, if one is pending.
    #[must_use]
    pub fn next_due(&self) -> Option<Timestamp> {
        self.timers.keys().next().map(|key| key.0)
    }

    /// How many allocations the agent keeps track of: those the
    /// store has, whatever state they are in.
    #[must_use]
    pub fn tracked(&self) -> usize {
        self.seen.len()
    }

    /// Forgets what the agent has seen and what it was about to send,
    /// so that the next [`observe`](Self::observe) shows it every
    /// allocation afresh and it answers each as it finds it.
    ///
    /// For when the scheduler its signals went to is gone and another
    /// has taken over: a signal the old one had taken in and not acted
    /// on is lost with it, and the agent, which believes the store and
    /// not itself, sends what the store's state still calls for. A
    /// workload that runs is timed again from now.
    pub fn resync(&mut self) {
        self.stats.cancelled += self.timers.len() as u64;
        self.seen.clear();
        self.timers.clear();
        self.due.clear();
        self.confirmed.clear();
        self.unplaced.clear();
        self.stats.resyncs += 1;
    }

    /// What `mirror` has to show the agent: the allocations that are
    /// new to it or have changed their state, in the order of their
    /// IDs, and then those it knew that are gone.
    ///
    /// The mirror is an engine's copy of the store, or a
    /// [`MirrorView`](topsched_engine::MirrorView) of one. Nothing of
    /// the agent changes; the events are for [`tick`](Self::tick).
    #[must_use]
    pub fn observe(&self, mirror: &Mirror) -> Vec<AgentEvent> {
        let allocations = mirror.snapshot.allocations();
        let mut events = Vec::new();
        for (id, allocation) in allocations.iter() {
            let state = allocation.state();
            if self.seen.get(id).is_some_and(|seen| seen.state == state) {
                continue;
            }
            let workload = allocation.workload().clone();
            let runtime = mirror
                .workloads
                .get(&workload)
                .and_then(|spec| spec.lifecycle().expected_runtime());
            events.push(AgentEvent::Allocation {
                id: id.clone(),
                workload,
                state,
                runtime,
            });
        }
        // Those it knows by their state, and those it only ever heard
        // of in a notice.
        let known: BTreeSet<&AllocationId> = self.seen.keys().chain(&self.confirmed).collect();
        events.extend(
            known
                .into_iter()
                .filter(|id| !allocations.contains_key(*id))
                .map(|id| AgentEvent::Gone(id.clone())),
        );
        events
    }

    /// One step of the agent: takes in `events`, in order, as of
    /// `now`, and returns the signals that are due at `now`, in the
    /// order of their due times, then allocations, then kinds.
    ///
    /// A delay of zero makes a signal due in the tick that saw its
    /// cause. Time that runs backwards sends nothing early and loses
    /// nothing: a signal is sent at the first tick at or after its due
    /// time.
    pub fn tick(&mut self, now: Timestamp, events: &[AgentEvent]) -> Vec<Signal> {
        for event in events {
            match event {
                AgentEvent::Allocation {
                    id,
                    workload,
                    state,
                    runtime,
                } => self.on_allocation(now, id, workload, *state, *runtime),
                AgentEvent::Gone(id) => self.forget(id),
                AgentEvent::Notice(notice) => self.on_notice(now, notice),
            }
        }

        let mut signals = Vec::new();
        while let Some(entry) = self.timers.first_entry() {
            if entry.key().0 > now {
                break;
            }
            let ((_, allocation, kind), signal) = entry.remove_entry();
            signals.push(signal);
            if kind == SignalKind::ReleaseConfirmed {
                self.confirmed.insert(allocation.clone());
            }
            self.due.remove(&(allocation, kind));
            *self.stats.sent.entry(kind).or_default() += 1;
        }
        signals
    }

    fn on_allocation(
        &mut self,
        now: Timestamp,
        id: &AllocationId,
        workload: &WorkloadId,
        state: AllocationState,
        runtime: Option<DurationMs>,
    ) {
        let before = self.seen.insert(
            id.clone(),
            Seen {
                workload: workload.clone(),
                state,
            },
        );
        if before.is_some_and(|seen| seen.state == state) {
            return;
        }
        // What answered the state it was in is void.
        for kind in SignalKind::OF_A_STATE {
            self.cancel(id, kind);
        }
        let behaviour = self.behaviour.clone();
        match state {
            AllocationState::Committed => {
                let fails = behaviour.fabric_failure_bp > 0
                    && self.rng.below(BASIS_POINTS) < u64::from(behaviour.fabric_failure_bp);
                let after = behaviour.fabric_delay_ms.sample(&mut self.rng);
                if fails {
                    let signal = Signal::FabricFailed {
                        allocation: id.clone(),
                        detail: "the agent's fabric failed, as it is set to now and then".into(),
                    };
                    self.schedule(now, after, id, SignalKind::FabricFailed, signal);
                } else {
                    let signal = Signal::FabricReady {
                        allocation: id.clone(),
                    };
                    self.schedule(now, after, id, SignalKind::FabricReady, signal);
                }
            }
            AllocationState::FabricReady => {
                let after = behaviour.bind_delay_ms.sample(&mut self.rng);
                let signal = Signal::Bound {
                    allocation: id.clone(),
                };
                self.schedule(now, after, id, SignalKind::Bound, signal);
            }
            AllocationState::Bound => {
                let after = behaviour.start_delay_ms.sample(&mut self.rng);
                let signal = Signal::Started {
                    allocation: id.clone(),
                };
                self.schedule(now, after, id, SignalKind::Started, signal);
            }
            AllocationState::Running => {
                if let (true, Some(runtime)) = (behaviour.runtime_from_workload, runtime) {
                    let signal = Signal::JobFinished {
                        workload: workload.clone(),
                    };
                    self.schedule(now, runtime, id, SignalKind::JobFinished, signal);
                }
            }
            // Asked for with a notice as a rule; an agent that missed
            // the notice sees the state.
            AllocationState::Releasing => self.release(now, id),
            // Over. The store keeps such an allocation for the record
            // for a while, and so does the agent: it is forgotten
            // when it is gone.
            AllocationState::Released | AllocationState::RolledBack => {
                for kind in SignalKind::ALL {
                    self.cancel(id, kind);
                }
                return;
            }
        }
        // A checkpoint that was asked for before the agent had seen
        // what the workload runs on.
        if self.unplaced.remove(workload) {
            self.acknowledge(now, id, workload);
        }
    }

    fn on_notice(&mut self, now: Timestamp, notice: &Notice) {
        match notice {
            Notice::ReleaseRequested { allocation } => self.release(now, allocation),
            Notice::CheckpointRequested { workload, .. } => {
                let on = self
                    .seen
                    .iter()
                    .find(|(_, seen)| &seen.workload == workload)
                    .map(|(id, _)| id.clone());
                match on {
                    Some(allocation) => self.acknowledge(now, &allocation, workload),
                    None => {
                        if self.unplaced.insert(workload.clone()) {
                            self.stats.unplaced += 1;
                        }
                    }
                }
            }
            Notice::PreemptRequested {
                victim, allocation, ..
            } => self.acknowledge(now, allocation, victim),
            Notice::RebindRequired { .. }
            | Notice::ReservationCreated(_)
            | Notice::Warning { .. } => {}
        }
    }

    /// The teardown of `allocation`, once however often it is asked
    /// for.
    fn release(&mut self, now: Timestamp, allocation: &AllocationId) {
        if self.pending_for(allocation, SignalKind::ReleaseConfirmed)
            || self.confirmed.contains(allocation)
        {
            return;
        }
        let after = self.behaviour.release_delay_ms.sample(&mut self.rng);
        let signal = Signal::ReleaseConfirmed {
            allocation: allocation.clone(),
        };
        self.schedule(now, after, allocation, SignalKind::ReleaseConfirmed, signal);
    }

    /// The acknowledgement of a checkpoint by `workload`, which runs
    /// on `allocation`: once however often it is asked for.
    fn acknowledge(&mut self, now: Timestamp, allocation: &AllocationId, workload: &WorkloadId) {
        if self.pending_for(allocation, SignalKind::CheckpointAck) {
            return;
        }
        let after = self.behaviour.checkpoint_ack_delay_ms.sample(&mut self.rng);
        let signal = Signal::CheckpointAck {
            workload: workload.clone(),
        };
        self.schedule(now, after, allocation, SignalKind::CheckpointAck, signal);
    }

    fn schedule(
        &mut self,
        now: Timestamp,
        after: DurationMs,
        allocation: &AllocationId,
        kind: SignalKind,
        signal: Signal,
    ) {
        self.cancel(allocation, kind);
        let due = now
            .checked_add(after)
            .unwrap_or(Timestamp::from_millis(u64::MAX));
        self.timers.insert((due, allocation.clone(), kind), signal);
        self.due.insert((allocation.clone(), kind), due);
    }

    /// Whether a signal of `kind` for `allocation` is waiting to
    /// become due.
    fn pending_for(&self, allocation: &AllocationId, kind: SignalKind) -> bool {
        self.due.contains_key(&(allocation.clone(), kind))
    }

    fn cancel(&mut self, allocation: &AllocationId, kind: SignalKind) {
        if let Some((key, due)) = self.due.remove_entry(&(allocation.clone(), kind)) {
            self.timers.remove(&(due, key.0, kind));
            self.stats.cancelled += 1;
        }
    }

    /// Lets go of an allocation that is no more, and of every signal
    /// for it.
    fn forget(&mut self, allocation: &AllocationId) {
        self.seen.remove(allocation);
        self.confirmed.remove(allocation);
        for kind in SignalKind::ALL {
            self.cancel(allocation, kind);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_engine::topsched_core::prelude::{Reason, ReasonCode};

    fn at(ms: u64) -> Timestamp {
        Timestamp::from_millis(ms)
    }

    /// Allocation `n`, named so that names order as numbers do.
    fn aid(n: u64) -> AllocationId {
        format!("a-{n:06}").parse().unwrap()
    }

    fn wid(n: u64) -> WorkloadId {
        format!("w-{n}").parse().unwrap()
    }

    fn seen(n: u64, state: AllocationState, runtime: Option<u64>) -> AgentEvent {
        AgentEvent::Allocation {
            id: aid(n),
            workload: wid(n),
            state,
            runtime: runtime.map(DurationMs::from_millis),
        }
    }

    /// Fixed delays, each its own, and no failures.
    fn fixed() -> AgentBehaviour {
        AgentBehaviour {
            fabric_delay_ms: DelayRange::fixed(100),
            bind_delay_ms: DelayRange::fixed(20),
            start_delay_ms: DelayRange::fixed(30),
            fabric_failure_bp: 0,
            runtime_from_workload: true,
            checkpoint_ack_delay_ms: DelayRange::fixed(40),
            release_delay_ms: DelayRange::fixed(50),
            seed: 1,
        }
    }

    #[test]
    fn the_defaults_are_the_documented_ones() {
        let behaviour = AgentBehaviour::default();
        assert_eq!(behaviour.fabric_failure_bp, 200);
        assert!(behaviour.runtime_from_workload);
        assert_eq!(behaviour.seed, 0);
        assert_eq!(behaviour.fabric_delay_ms, DelayRange::new(100, 500));
        // It reads from a file and writes back the same.
        let text = serde_json::to_string(&behaviour).unwrap();
        assert_eq!(
            serde_json::from_str::<AgentBehaviour>(&text).unwrap(),
            behaviour
        );
        let partial: AgentBehaviour =
            serde_json::from_str(r#"{"fabric_failure_bp": 0, "seed": 9}"#).unwrap();
        assert_eq!((partial.fabric_failure_bp, partial.seed), (0, 9));
        assert!(serde_json::from_str::<AgentBehaviour>(r#"{"speed": 1}"#).is_err());
    }

    #[test]
    fn an_allocation_is_walked_through_its_life_one_state_at_a_time() {
        let mut agent = AutoAgent::new(fixed());
        let a = || aid(1);
        use AllocationState::{Bound, Committed, FabricReady, Running};

        assert!(agent
            .tick(at(0), &[seen(1, Committed, Some(500))])
            .is_empty());
        assert!(agent.tick(at(99), &[]).is_empty());
        assert_eq!(
            agent.tick(at(100), &[]),
            [Signal::FabricReady { allocation: a() }]
        );
        // Nothing more until the store shows the next state.
        assert!(agent.tick(at(10_000), &[]).is_empty());
        assert_eq!(agent.pending(), 0);

        assert!(agent
            .tick(at(10_000), &[seen(1, FabricReady, Some(500))])
            .is_empty());
        assert_eq!(agent.next_due(), Some(at(10_020)));
        assert_eq!(
            agent.tick(at(10_020), &[]),
            [Signal::Bound { allocation: a() }]
        );

        assert!(agent
            .tick(at(10_020), &[seen(1, Bound, Some(500))])
            .is_empty());
        assert_eq!(
            agent.tick(at(10_050), &[]),
            [Signal::Started { allocation: a() }]
        );

        assert!(agent
            .tick(at(10_050), &[seen(1, Running, Some(500))])
            .is_empty());
        assert!(agent.tick(at(10_549), &[]).is_empty());
        assert_eq!(
            agent.tick(at(10_550), &[]),
            [Signal::JobFinished { workload: wid(1) }]
        );
        assert_eq!(agent.stats().total(), 4);
        assert_eq!(agent.stats().cancelled, 0);
    }

    #[test]
    fn an_allocation_seen_again_in_the_same_state_changes_nothing() {
        let mut agent = AutoAgent::new(AgentBehaviour::default().with_seed(4));
        let event = seen(1, AllocationState::Committed, None);
        agent.tick(at(0), std::slice::from_ref(&event));
        let before = (agent.next_due(), agent.pending(), agent.rng.clone());
        for ms in 1..50 {
            agent.tick(at(ms), std::slice::from_ref(&event));
        }
        assert_eq!(
            (agent.next_due(), agent.pending(), agent.rng.clone()),
            before
        );
    }

    #[test]
    fn a_release_is_confirmed_once_whether_asked_by_notice_by_state_or_both() {
        let notice = AgentEvent::Notice(Notice::ReleaseRequested { allocation: aid(1) });
        let state = seen(1, AllocationState::Releasing, None);
        let confirmed = [Signal::ReleaseConfirmed { allocation: aid(1) }];
        for events in [
            vec![notice.clone()],
            vec![state.clone()],
            vec![notice.clone(), state.clone()],
            vec![state.clone(), notice.clone(), notice.clone()],
        ] {
            let mut agent = AutoAgent::new(fixed());
            agent.tick(at(0), &[seen(1, AllocationState::Running, None)]);
            assert!(agent.tick(at(10), &events).is_empty());
            assert_eq!(agent.pending(), 1, "{events:?}");
            assert_eq!(agent.tick(at(60), &[]), confirmed, "{events:?}");
            // Asked again after it was confirmed: not confirmed again.
            assert!(agent.tick(at(1_000), &events).is_empty());
            assert!(agent.tick(at(9_000), &[]).is_empty(), "{events:?}");
            // Until the store has let go of it.
            agent.tick(at(9_000), &[AgentEvent::Gone(aid(1))]);
            assert_eq!(agent.tracked(), 0);
        }
    }

    #[test]
    fn a_checkpoint_is_acknowledged_once_for_either_notice() {
        let reason = Reason::new(ReasonCode::PreemptionPending);
        let checkpoint = AgentEvent::Notice(Notice::CheckpointRequested {
            workload: wid(1),
            deadline: at(5_000),
            reason,
        });
        let preempt = AgentEvent::Notice(Notice::PreemptRequested {
            victim: wid(1),
            allocation: aid(1),
            requester: wid(2),
            deadline: at(5_000),
        });
        let ack = [Signal::CheckpointAck { workload: wid(1) }];
        for events in [
            vec![checkpoint.clone()],
            vec![preempt.clone()],
            vec![checkpoint.clone(), preempt.clone()],
        ] {
            let mut agent = AutoAgent::new(fixed());
            agent.tick(at(0), &[seen(1, AllocationState::Running, Some(100_000))]);
            assert!(agent.tick(at(10), &events).is_empty());
            assert_eq!(agent.tick(at(50), &[]), ack, "{events:?}");
            assert!(agent.tick(at(60), &[]).is_empty());
        }

        // Asked before the agent has seen the allocation: answered
        // when it does.
        let mut agent = AutoAgent::new(fixed());
        assert!(agent.tick(at(0), &[checkpoint]).is_empty());
        assert_eq!((agent.pending(), agent.stats().unplaced), (0, 1));
        agent.tick(at(100), &[seen(1, AllocationState::Running, None)]);
        assert_eq!(agent.tick(at(140), &[]), ack);
    }

    #[test]
    fn a_signal_for_an_allocation_that_moved_on_or_went_is_not_sent() {
        // Preempted while it runs: it does not finish.
        let mut agent = AutoAgent::new(fixed());
        agent.tick(at(0), &[seen(1, AllocationState::Running, Some(1_000))]);
        assert_eq!(agent.pending(), 1);
        agent.tick(at(500), &[seen(1, AllocationState::Releasing, Some(1_000))]);
        assert_eq!(
            agent.tick(at(5_000), &[]),
            [Signal::ReleaseConfirmed { allocation: aid(1) }]
        );
        assert_eq!(agent.stats().cancelled, 1);

        // Gone before its fabric was ready, in each of the three ways.
        // One that is over is kept track of until the store lets go
        // of it, and shown again changes nothing.
        for (last, tracked) in [
            (AgentEvent::Gone(aid(1)), 0),
            (seen(1, AllocationState::RolledBack, None), 1),
            (seen(1, AllocationState::Released, None), 1),
        ] {
            let mut agent = AutoAgent::new(fixed());
            agent.tick(at(0), &[seen(1, AllocationState::Committed, None)]);
            assert!(agent.tick(at(50), std::slice::from_ref(&last)).is_empty());
            assert!(agent.tick(at(5_000), &[last]).is_empty());
            assert_eq!((agent.pending(), agent.tracked()), (0, tracked));
            agent.tick(at(6_000), &[AgentEvent::Gone(aid(1))]);
            assert_eq!(agent.tracked(), 0);
        }
    }

    #[test]
    fn signals_due_together_are_sent_by_due_time_then_allocation_then_kind() {
        let mut agent = AutoAgent::new(fixed());
        // Shown in the reverse of the order they are to come out in.
        let events: Vec<AgentEvent> = (1..=5)
            .rev()
            .map(|n| seen(n, AllocationState::Committed, None))
            .collect();
        agent.tick(at(0), &events);
        // Two of them a little later, and so due later.
        agent.tick(
            at(10),
            &[
                seen(9, AllocationState::Committed, None),
                seen(8, AllocationState::Bound, None),
            ],
        );
        // A release and an acknowledgement for one allocation, due at
        // the same time as each other.
        let mut behaviour = fixed();
        behaviour.checkpoint_ack_delay_ms = DelayRange::fixed(50);
        let mut both = AutoAgent::new(behaviour);
        both.tick(at(0), &[seen(3, AllocationState::Running, None)]);
        both.tick(
            at(0),
            &[
                AgentEvent::Notice(Notice::ReleaseRequested { allocation: aid(3) }),
                AgentEvent::Notice(Notice::PreemptRequested {
                    victim: wid(3),
                    allocation: aid(3),
                    requester: wid(4),
                    deadline: at(9),
                }),
            ],
        );
        assert_eq!(
            both.tick(at(50), &[]),
            [
                Signal::CheckpointAck { workload: wid(3) },
                Signal::ReleaseConfirmed { allocation: aid(3) },
            ]
        );

        let sent = agent.tick(at(1_000), &[]);
        let ready = |n| Signal::FabricReady { allocation: aid(n) };
        assert_eq!(
            sent,
            [
                // Due at 40: the start of 8.
                Signal::Started { allocation: aid(8) },
                // Due at 100, by allocation.
                ready(1),
                ready(2),
                ready(3),
                ready(4),
                ready(5),
                // Due at 110.
                ready(9),
            ]
        );
    }

    #[test]
    fn the_fabric_fails_as_often_as_it_is_set_to() {
        let count = |bp: u32, seed: u64| -> u64 {
            let mut agent = AutoAgent::new(AgentBehaviour {
                fabric_failure_bp: bp,
                seed,
                ..AgentBehaviour::default()
            });
            let events: Vec<AgentEvent> = (0..20_000)
                .map(|n| seen(n, AllocationState::Committed, None))
                .collect();
            agent.tick(at(0), &events);
            let sent = agent.tick(at(10_000), &[]);
            assert_eq!(sent.len(), 20_000);
            let failed = sent
                .iter()
                .filter(|signal| matches!(signal, Signal::FabricFailed { .. }))
                .count() as u64;
            assert_eq!(failed, agent.stats().of(SignalKind::FabricFailed));
            assert_eq!(
                sent.len() as u64 - failed,
                agent.stats().of(SignalKind::FabricReady)
            );
            failed
        };
        assert_eq!(count(0, 1), 0);
        assert_eq!(count(10_000, 1), 20_000);
        assert_eq!(count(60_000, 1), 20_000);
        // 2 % of 20 000 is 400; three standard deviations are 60.
        for seed in 0..4 {
            let failed = count(200, seed);
            assert!((330..=470).contains(&failed), "seed {seed}: {failed}");
        }
    }

    #[test]
    fn delays_are_within_their_ranges_and_use_all_of_them() {
        let mut agent = AutoAgent::new(AgentBehaviour {
            fabric_delay_ms: DelayRange::new(100, 104),
            fabric_failure_bp: 0,
            ..AgentBehaviour::default()
        });
        let events: Vec<AgentEvent> = (0..2_000)
            .map(|n| seen(n, AllocationState::Committed, None))
            .collect();
        agent.tick(at(1_000), &events);
        let mut by_delay = BTreeMap::new();
        for (due, _, _) in agent.timers.keys() {
            *by_delay.entry(due.as_millis() - 1_000).or_insert(0_u32) += 1;
        }
        assert_eq!(
            by_delay.keys().copied().collect::<Vec<_>>(),
            [100, 101, 102, 103, 104]
        );
        assert!(by_delay.values().all(|count| *count > 300), "{by_delay:?}");

        // A range the wrong way round is its lower end; the widest
        // there is does not overflow.
        let mut rng = SplitMix64::new(1);
        assert_eq!(
            DelayRange::new(7, 3).sample(&mut rng),
            DurationMs::from_millis(7)
        );
        let _ = DelayRange::new(0, u64::MAX).sample(&mut rng);
        let mut late = AutoAgent::new(AgentBehaviour {
            fabric_delay_ms: DelayRange::fixed(u64::MAX),
            fabric_failure_bp: 0,
            ..AgentBehaviour::default()
        });
        late.tick(at(5), &[seen(1, AllocationState::Committed, None)]);
        assert_eq!(late.next_due(), Some(at(u64::MAX)));
    }

    #[test]
    fn after_a_resync_the_agent_answers_what_the_store_shows_again() {
        let mut agent = AutoAgent::new(fixed());
        // A fabric it has reported ready, a start it is about to
        // report, a release it has confirmed.
        agent.tick(at(0), &[seen(1, AllocationState::Committed, None)]);
        assert_eq!(agent.tick(at(100), &[]).len(), 1);
        agent.tick(at(100), &[seen(2, AllocationState::Bound, None)]);
        agent.tick(at(100), &[seen(3, AllocationState::Releasing, None)]);
        assert_eq!(agent.tick(at(150), &[]).len(), 2);
        agent.tick(at(150), &[seen(4, AllocationState::FabricReady, None)]);
        assert_eq!(agent.pending(), 1);

        // Whoever took those signals is gone. Shown the same states
        // again, it answers each again.
        agent.resync();
        assert_eq!((agent.pending(), agent.tracked()), (0, 0));
        assert_eq!(agent.stats().resyncs, 1);
        let again = [
            seen(1, AllocationState::Committed, None),
            seen(2, AllocationState::Bound, None),
            seen(3, AllocationState::Releasing, None),
            seen(4, AllocationState::FabricReady, None),
        ];
        assert!(agent.tick(at(200), &again).is_empty());
        let sent = agent.tick(at(1_000), &[]);
        assert_eq!(
            sent,
            [
                Signal::Bound { allocation: aid(4) },
                Signal::Started { allocation: aid(2) },
                Signal::ReleaseConfirmed { allocation: aid(3) },
                Signal::FabricReady { allocation: aid(1) },
            ]
        );
    }

    #[test]
    fn a_workload_without_a_runtime_or_an_agent_told_not_to_never_finishes_by_itself() {
        let mut agent = AutoAgent::new(fixed());
        agent.tick(at(0), &[seen(1, AllocationState::Running, None)]);
        assert_eq!(agent.pending(), 0);
        let mut agent = AutoAgent::new(AgentBehaviour {
            runtime_from_workload: false,
            ..fixed()
        });
        agent.tick(at(0), &[seen(1, AllocationState::Running, Some(10))]);
        assert_eq!(agent.pending(), 0);
    }

    #[test]
    fn the_same_seed_and_events_give_the_same_signals_and_another_seed_others() {
        // A long random history of allocations and notices.
        let history = |seed: u64| -> Vec<(u64, Vec<AgentEvent>)> {
            let mut rng = SplitMix64::for_stream(seed, "history");
            let states = AllocationState::ALL;
            let mut now = 0;
            (0..3_000)
                .map(|_| {
                    now += rng.below(40);
                    let events = (0..rng.below(4))
                        .map(|_| {
                            let n = rng.below(60);
                            match rng.below(10) {
                                0 => AgentEvent::Gone(aid(n)),
                                1 => AgentEvent::Notice(Notice::ReleaseRequested {
                                    allocation: aid(n),
                                }),
                                2 => AgentEvent::Notice(Notice::CheckpointRequested {
                                    workload: wid(n),
                                    deadline: at(now + 1_000),
                                    reason: Reason::new(ReasonCode::PreemptionPending),
                                }),
                                _ => seen(
                                    n,
                                    states[rng.below(states.len() as u64) as usize],
                                    (rng.below(2) == 0).then(|| rng.below(3_000)),
                                ),
                            }
                        })
                        .collect();
                    (now, events)
                })
                .collect()
        };
        let run =
            |seed: u64, history: &[(u64, Vec<AgentEvent>)]| -> (Vec<(u64, Signal)>, AgentStats) {
                let mut agent = AutoAgent::new(AgentBehaviour::default().with_seed(seed));
                let mut sent = Vec::new();
                for (now, events) in history {
                    for signal in agent.tick(at(*now), events) {
                        sent.push((*now, signal));
                    }
                }
                (sent, agent.stats().clone())
            };
        let events = history(5);
        let (first, first_stats) = run(77, &events);
        let (second, second_stats) = run(77, &events);
        assert!(first.len() > 500, "{}", first.len());
        assert_eq!(first, second);
        assert_eq!(first_stats, second_stats);
        assert_eq!(
            serde_json::to_vec(&first).unwrap(),
            serde_json::to_vec(&second).unwrap()
        );
        let (other, _) = run(78, &events);
        assert_ne!(first, other);
        assert_eq!(first_stats.total(), first.len() as u64);
    }
}
