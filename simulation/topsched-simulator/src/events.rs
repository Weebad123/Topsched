//! What happens in a simulation, when, and in which order.
//!
//! | Item | What it is |
//! | --- | --- |
//! | [`SimEvent`] | Something that happens at a moment of a run: a workload arrives, a job ends, a fault strikes. |
//! | [`EventClass`] | The order of events of one moment. |
//! | [`EventQueue`] | The events to come, in order; one can be called off. |
//! | [`VirtualClock`] | The time of the run, shared with the scheduler, moving only forward. |
//!
//! # Time
//!
//! The time of a run is a count of milliseconds since it began: an
//! event *at* 5 000 happens five seconds in. The [`VirtualClock`] turns
//! it into the [`Timestamp`] the scheduler sees, its origin plus the
//! count.
//!
//! # Order
//!
//! Events are taken in the order of their time, then of their
//! [class](EventClass), then of when they were scheduled. Of two
//! events at one moment, a fault goes before a job's end, so a job
//! whose GPU fails in the millisecond it would have finished is
//! counted as failed; and of two events of one class at one moment,
//! the first scheduled goes first. Nothing is left to chance: the same
//! events scheduled in the same order come out in the same order.
//!
//! # Generations
//!
//! The events about a job — [`JobEnd`](SimEvent::JobEnd) and
//! [`Checkpoint`](SimEvent::Checkpoint) — and the
//! [signals](SimEvent::AgentSignal) the agents send about it carry the
//! job's *generation*: a count the world raises each time the job
//! starts again. When a job is stopped and started again, the events
//! of its last start are not looked for in the queue and called off;
//! they stay, and when their time comes the world sees a generation
//! older than the job's and passes them over. A restart costs nothing,
//! however far ahead the stale events lie.
//!
//! ```
//! use topsched_simulator::events::{EventQueue, SimEvent};
//!
//! let mut queue = EventQueue::new();
//! queue.schedule(1_000, SimEvent::Sample).unwrap();
//! queue.schedule(1_000, SimEvent::Fault { index: 0 }).unwrap();
//! let wake = queue.schedule(500, SimEvent::EngineWake).unwrap();
//! queue.cancel(wake);
//! // The fault goes first: same time, earlier class.
//! assert_eq!(queue.pop_due(1_000), Some((1_000, SimEvent::Fault { index: 0 })));
//! assert_eq!(queue.pop_due(1_000), Some((1_000, SimEvent::Sample)));
//! assert_eq!(queue.pop_due(1_000), None);
//! // Nothing may be scheduled before the last event taken.
//! assert!(queue.schedule(999, SimEvent::End).is_err());
//! ```

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use topsched_core::cycle::{Clock, ManualClock, Signal};
use topsched_core::model::ids::{LinkId, Timestamp, WorkloadId};
use topsched_runtime::embedded::SteppedRuntime;

use crate::SimError;

// ---------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------

/// The order of events that happen at one moment, first to last.
///
/// Faults go first, so that what a fault breaks is broken before
/// anything else of the moment is looked at: a job ending as its GPU
/// fails has failed. Repairs come next, then what jobs do, then what
/// the agents say, then what arrives; the engine wakes once all of the
/// moment's news is in, the metrics are sampled once the engine has
/// acted on it, and the end comes last of all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventClass {
    /// Hardware breaks, or a link flaps.
    Fault,
    /// Hardware comes back.
    Repair,
    /// A job finishes its work.
    JobEnd,
    /// A job writes a checkpoint.
    Checkpoint,
    /// A node agent reports to the scheduler.
    AgentSignal,
    /// A workload is handed in.
    Arrival,
    /// The scheduler runs a cycle.
    EngineWake,
    /// The metrics are sampled.
    Sample,
    /// The run ends.
    End,
}

impl EventClass {
    /// Every class, first to last.
    pub const ALL: [Self; 9] = [
        Self::Fault,
        Self::Repair,
        Self::JobEnd,
        Self::Checkpoint,
        Self::AgentSignal,
        Self::Arrival,
        Self::EngineWake,
        Self::Sample,
        Self::End,
    ];
}

/// Something that happens at a moment of a run.
///
/// An event names what it is about by an index into the scenario's
/// lists — the workloads that arrive, the events of the fault plan —
/// or by the ID of what it is about. Those about a job carry its
/// generation: see the [module documentation](self#generations).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimEvent {
    /// Workload `index` of the scenario's arrivals is handed in.
    Arrival {
        /// The workload, by its place among the arrivals.
        index: u32,
    },
    /// A job finishes the work of its `generation`.
    JobEnd {
        /// The job's workload.
        workload: WorkloadId,
        /// The generation the job was in when the end was scheduled.
        generation: u32,
    },
    /// A job writes a checkpoint in its `generation`.
    Checkpoint {
        /// The job's workload.
        workload: WorkloadId,
        /// The generation the job was in when the checkpoint was
        /// scheduled.
        generation: u32,
    },
    /// A node agent reports `signal` to the scheduler, about a job in
    /// its `generation`.
    AgentSignal {
        /// What the agent says.
        signal: Signal,
        /// The generation of the job it is about, when it was sent.
        generation: u32,
    },
    /// Event `index` of the fault plan strikes.
    Fault {
        /// The event, by its place in the plan.
        index: u32,
    },
    /// The repair of event `index` of the fault plan is done.
    Repair {
        /// The event, by its place in the plan.
        index: u32,
    },
    /// A flapping link changes state, down if it was up and up if it
    /// was down; `remaining` more changes are to come. A flap is part
    /// of its fault, and goes with the faults of its moment.
    FlapToggle {
        /// The link.
        link: LinkId,
        /// How many changes follow this one.
        remaining: u32,
    },
    /// The scheduler is woken to run a cycle.
    EngineWake,
    /// The metrics are sampled.
    Sample,
    /// The run ends.
    End,
}

impl SimEvent {
    /// The class the event goes with among the events of its moment.
    #[must_use]
    pub fn class(&self) -> EventClass {
        match self {
            Self::Fault { .. } | Self::FlapToggle { .. } => EventClass::Fault,
            Self::Repair { .. } => EventClass::Repair,
            Self::JobEnd { .. } => EventClass::JobEnd,
            Self::Checkpoint { .. } => EventClass::Checkpoint,
            Self::AgentSignal { .. } => EventClass::AgentSignal,
            Self::Arrival { .. } => EventClass::Arrival,
            Self::EngineWake => EventClass::EngineWake,
            Self::Sample => EventClass::Sample,
            Self::End => EventClass::End,
        }
    }

    /// The generation the event is of, if it is about a job.
    #[must_use]
    pub fn generation(&self) -> Option<u32> {
        match self {
            Self::JobEnd { generation, .. }
            | Self::Checkpoint { generation, .. }
            | Self::AgentSignal { generation, .. } => Some(*generation),
            _ => None,
        }
    }

    /// Whether the event is about a job that has started again since
    /// it was scheduled: it is of an older generation than `current`,
    /// the job's. The world passes such an event over. An event that is
    /// about no job is never stale.
    #[must_use]
    pub fn is_stale(&self, current: u32) -> bool {
        self.generation()
            .is_some_and(|generation| generation < current)
    }
}

// ---------------------------------------------------------------------
// Time errors
// ---------------------------------------------------------------------

/// Time was asked to go back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Error)]
#[non_exhaustive]
pub enum TimeError {
    /// An event was to be scheduled before the event last taken.
    #[error("an event at {at} ms would be in the past: the queue is at {now} ms")]
    Past {
        /// When the event was to happen.
        at: u64,
        /// The time of the event last taken.
        now: u64,
    },
    /// The clock was to be set back.
    #[error("the clock cannot go back from {now} ms to {to} ms")]
    Backwards {
        /// Where it was to go.
        to: u64,
        /// Where it is.
        now: u64,
    },
}

impl From<TimeError> for SimError {
    /// A [`SimError::Runtime`]: time going back is a fault of the run.
    fn from(error: TimeError) -> Self {
        Self::Runtime(error.to_string())
    }
}

// ---------------------------------------------------------------------
// The queue
// ---------------------------------------------------------------------

/// An event's place in a queue: what [`EventQueue::schedule`] returns,
/// and what [`EventQueue::cancel`] takes. The IDs of one queue count up
/// from zero in the order the events were scheduled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EventId(pub u64);

impl fmt::Display for EventId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "event/{}", self.0)
    }
}

/// The key an event is ordered by: its time, its class, and the order
/// it was scheduled in.
type Key = (u64, EventClass, u64);

/// The events to come, in the order they are to be taken: by time,
/// then by [class](EventClass), then by the order they were scheduled
/// in. See the [module documentation](self).
///
/// A queue keeps the time of the event last taken from it, and refuses
/// an event before that: what is done cannot be undone. An event can
/// be called off with [`cancel`](Self::cancel); it stays in the heap
/// until it comes to the top, and is thrown away then.
///
/// The heap holds the keys alone, `Reverse((time, class, order))`, so
/// that what it moves about is small; the events wait in a map by ID,
/// which is also what says whether an event is still to come.
#[derive(Debug, Default)]
pub struct EventQueue {
    heap: BinaryHeap<Reverse<Key>>,
    /// The events to come, by ID: scheduled, and neither taken nor
    /// called off. Never iterated, so its order counts for nothing.
    pending: HashMap<EventId, SimEvent>,
    /// Events called off whose keys are still in the heap.
    cancelled: BTreeSet<EventId>,
    next: u64,
    now: u64,
}

impl EventQueue {
    /// An empty queue, at time 0.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Schedules `event` at `at`, and returns its ID. An event at the
    /// time of the event last taken is not in the past: it is taken
    /// after the others of that moment that were scheduled before it
    /// and are of its class or an earlier one.
    ///
    /// # Errors
    ///
    /// [`TimeError::Past`] if `at` is before the time of the event last
    /// taken. Nothing is scheduled then, and no ID is used up.
    pub fn schedule(&mut self, at: u64, event: SimEvent) -> Result<EventId, TimeError> {
        if at < self.now {
            return Err(TimeError::Past { at, now: self.now });
        }
        let id = EventId(self.next);
        self.next += 1;
        self.heap.push(Reverse((at, event.class(), id.0)));
        self.pending.insert(id, event);
        Ok(id)
    }

    /// Calls off the event `id`, and says whether it did: `false` if
    /// the event was taken already, called off already, or never
    /// scheduled. The event is thrown away when it comes to the top.
    pub fn cancel(&mut self, id: EventId) -> bool {
        if self.pending.remove(&id).is_some() {
            self.cancelled.insert(id);
            true
        } else {
            false
        }
    }

    /// Throws away the keys at the top whose events were called off.
    fn purge(&mut self) {
        while let Some(Reverse((_, _, seq))) = self.heap.peek() {
            if !self.cancelled.remove(&EventId(*seq)) {
                return;
            }
            self.heap.pop();
        }
    }

    /// Takes the next event, if it is due by `now`: at `now` or
    /// before. Returns its time and the event, and moves the queue's
    /// time to the event's.
    pub fn pop_due(&mut self, now: u64) -> Option<(u64, SimEvent)> {
        self.purge();
        if self.heap.peek().is_none_or(|Reverse((at, _, _))| *at > now) {
            return None;
        }
        let Reverse((at, _, seq)) = self.heap.pop()?;
        let event = self.pending.remove(&EventId(seq))?;
        self.now = at;
        Some((at, event))
    }

    /// The time of the next event, if there is one.
    pub fn peek_time(&mut self) -> Option<u64> {
        self.purge();
        self.heap.peek().map(|Reverse((at, _, _))| *at)
    }

    /// How many events are to come: scheduled, and neither taken nor
    /// called off.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// Whether no event is to come.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// The time of the event last taken: nothing may be scheduled
    /// before it. 0 until an event is taken.
    #[must_use]
    pub fn now(&self) -> u64 {
        self.now
    }

    /// How many events have been scheduled: the ID the next one gets.
    #[must_use]
    pub fn scheduled(&self) -> u64 {
        self.next
    }
}

// ---------------------------------------------------------------------
// The clock
// ---------------------------------------------------------------------

/// The time of a run: a core [`ManualClock`] shared with the
/// scheduler, which moves only forward.
///
/// The time of the run, in the milliseconds the [`EventQueue`] counts,
/// is the clock's time less its *origin*: the [`Timestamp`] the run
/// began at. The scheduler is given the clock itself,
/// [`shared`](Self::shared), and reads it; a
/// [`SteppedRuntime`] made with it moves it too when asked to
/// [`advance`](SteppedRuntime::advance), and the virtual clock sees
/// that, for there is one clock.
///
/// ```
/// use topsched_simulator::events::VirtualClock;
/// use topsched_simulator::topsched_core::model::ids::Timestamp;
///
/// let clock = VirtualClock::new(Timestamp::from_millis(1_000_000));
/// clock.advance_to(2_500).unwrap();
/// assert_eq!(clock.now(), Timestamp::from_millis(1_002_500));
/// assert_eq!(clock.elapsed_ms(), 2_500);
/// assert!(clock.advance_to(2_000).is_err());
/// ```
#[derive(Clone)]
pub struct VirtualClock {
    clock: Arc<ManualClock>,
    origin: Timestamp,
}

impl fmt::Debug for VirtualClock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VirtualClock")
            .field("origin", &self.origin)
            .field("elapsed_ms", &self.elapsed_ms())
            .finish()
    }
}

impl Default for VirtualClock {
    /// A clock whose run begins at [`SteppedRuntime::START`], the time
    /// a stepped runtime's own clock begins at.
    fn default() -> Self {
        Self::new(SteppedRuntime::START)
    }
}

impl VirtualClock {
    /// A new clock, at the beginning of a run that begins at `origin`.
    #[must_use]
    pub fn new(origin: Timestamp) -> Self {
        Self {
            clock: Arc::new(ManualClock::new(origin)),
            origin,
        }
    }

    /// The virtual clock of `clock`, such as the one a
    /// [`SteppedRuntime`] has: its run begins at the time `clock` says
    /// now.
    #[must_use]
    pub fn attach(clock: Arc<ManualClock>) -> Self {
        let origin = clock.now();
        Self { clock, origin }
    }

    /// The clock the scheduler reads: what
    /// [`SteppedRuntime::with_clock`] takes.
    #[must_use]
    pub fn shared(&self) -> Arc<ManualClock> {
        self.clock.clone()
    }

    /// When the run began.
    #[must_use]
    pub fn origin(&self) -> Timestamp {
        self.origin
    }

    /// The time on the clock.
    #[must_use]
    pub fn now(&self) -> Timestamp {
        self.clock.now()
    }

    /// The time of the run: milliseconds since it began.
    #[must_use]
    pub fn elapsed_ms(&self) -> u64 {
        self.clock
            .now()
            .as_millis()
            .saturating_sub(self.origin.as_millis())
    }

    /// The [`Timestamp`] of the moment `at` milliseconds into the run.
    #[must_use]
    pub fn at(&self, at: u64) -> Timestamp {
        Timestamp::from_millis(self.origin.as_millis().saturating_add(at))
    }

    /// Moves the clock to the moment `at` milliseconds into the run,
    /// and returns the time it then says. Moving it to where it is
    /// does nothing.
    ///
    /// # Errors
    ///
    /// [`TimeError::Backwards`] if `at` is before where the clock is:
    /// by the run's own count, or because the clock was moved past it
    /// by whoever else holds it. The clock stays where it is.
    pub fn advance_to(&self, at: u64) -> Result<Timestamp, TimeError> {
        let now = self.elapsed_ms();
        if at < now {
            return Err(TimeError::Backwards { to: at, now });
        }
        let to = self.at(at);
        self.clock.set(to);
        Ok(to)
    }
}

impl Clock for VirtualClock {
    fn now(&self) -> Timestamp {
        self.clock.now()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_core::model::ids::{AllocationId, DurationMs};

    fn workload(name: &str) -> WorkloadId {
        WorkloadId::new(name).unwrap()
    }

    /// One event of every class, in the order of the classes.
    fn one_of_each() -> Vec<SimEvent> {
        vec![
            SimEvent::Fault { index: 0 },
            SimEvent::Repair { index: 0 },
            SimEvent::JobEnd {
                workload: workload("a"),
                generation: 0,
            },
            SimEvent::Checkpoint {
                workload: workload("a"),
                generation: 0,
            },
            SimEvent::AgentSignal {
                signal: Signal::Bound {
                    allocation: AllocationId::new("a-c1").unwrap(),
                },
                generation: 0,
            },
            SimEvent::Arrival { index: 0 },
            SimEvent::EngineWake,
            SimEvent::Sample,
            SimEvent::End,
        ]
    }

    #[test]
    fn the_classes_are_in_the_order_given_and_every_event_has_one() {
        let classes: Vec<EventClass> = one_of_each().iter().map(SimEvent::class).collect();
        assert_eq!(classes, EventClass::ALL);
        let mut sorted = EventClass::ALL;
        sorted.sort();
        assert_eq!(sorted, EventClass::ALL);
        let flap = SimEvent::FlapToggle {
            link: LinkId::new(3),
            remaining: 2,
        };
        assert_eq!(flap.class(), EventClass::Fault);
    }

    #[test]
    fn events_of_one_moment_come_out_by_class_whatever_order_they_went_in() {
        let mut queue = EventQueue::new();
        for event in one_of_each().into_iter().rev() {
            queue.schedule(7, event).unwrap();
        }
        let taken: Vec<SimEvent> = std::iter::from_fn(|| queue.pop_due(7))
            .map(|(_, event)| event)
            .collect();
        assert_eq!(taken, one_of_each());
    }

    #[test]
    fn a_job_ending_as_its_gpu_fails_comes_after_the_fault() {
        let mut queue = EventQueue::new();
        let end = SimEvent::JobEnd {
            workload: workload("train"),
            generation: 1,
        };
        queue.schedule(60_000, end.clone()).unwrap();
        queue
            .schedule(60_000, SimEvent::Fault { index: 4 })
            .unwrap();
        assert_eq!(
            queue.pop_due(60_000),
            Some((60_000, SimEvent::Fault { index: 4 }))
        );
        assert_eq!(queue.pop_due(60_000), Some((60_000, end)));
    }

    #[test]
    fn events_of_one_class_and_moment_keep_the_order_they_were_scheduled_in() {
        let mut queue = EventQueue::new();
        for index in [5, 1, 9, 3] {
            queue.schedule(10, SimEvent::Arrival { index }).unwrap();
        }
        let order: Vec<u32> = std::iter::from_fn(|| queue.pop_due(10))
            .map(|(_, event)| match event {
                SimEvent::Arrival { index } => index,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(order, [5, 1, 9, 3]);
    }

    #[test]
    fn cancelled_events_are_skipped_and_cancelling_twice_or_late_does_nothing() {
        let mut queue = EventQueue::new();
        let a = queue.schedule(1, SimEvent::Sample).unwrap();
        let b = queue.schedule(2, SimEvent::Sample).unwrap();
        let c = queue.schedule(3, SimEvent::End).unwrap();
        assert_eq!((a, b, c), (EventId(0), EventId(1), EventId(2)));
        assert_eq!(queue.len(), 3);
        assert!(queue.cancel(a));
        assert!(!queue.cancel(a), "called off already");
        assert!(!queue.cancel(EventId(99)), "never scheduled");
        assert_eq!(queue.len(), 2);
        assert_eq!(queue.peek_time(), Some(2));
        assert_eq!(queue.pop_due(10), Some((2, SimEvent::Sample)));
        assert!(!queue.cancel(b), "taken already");
        assert!(queue.cancel(c));
        assert_eq!(
            (queue.len(), queue.peek_time(), queue.pop_due(u64::MAX)),
            (0, None, None)
        );
        assert!(queue.is_empty());
        // Everything called off has been thrown away.
        assert!(queue.heap.is_empty() && queue.cancelled.is_empty());
    }

    #[test]
    fn only_what_is_due_is_taken_and_the_past_is_refused() {
        let mut queue = EventQueue::new();
        queue.schedule(100, SimEvent::EngineWake).unwrap();
        assert_eq!(queue.pop_due(99), None);
        assert_eq!(queue.now(), 0);
        assert_eq!(queue.pop_due(500), Some((100, SimEvent::EngineWake)));
        // The queue is at the event's time, not at what was asked.
        assert_eq!(queue.now(), 100);
        assert_eq!(
            queue.schedule(99, SimEvent::Sample),
            Err(TimeError::Past { at: 99, now: 100 })
        );
        // A refused event uses up no ID; one at the same moment is fine.
        assert_eq!(queue.schedule(100, SimEvent::Sample), Ok(EventId(1)));
        assert_eq!(queue.scheduled(), 2);
        let error: SimError = TimeError::Past { at: 99, now: 100 }.into();
        assert!(matches!(error, SimError::Runtime(text) if text.contains("99 ms")));
    }

    #[test]
    fn a_stale_event_is_one_of_an_older_generation() {
        let end = SimEvent::JobEnd {
            workload: workload("train"),
            generation: 2,
        };
        assert!(!end.is_stale(2));
        assert!(end.is_stale(3));
        assert!(!end.is_stale(1));
        assert_eq!(end.generation(), Some(2));
        assert!(!SimEvent::Arrival { index: 0 }.is_stale(u32::MAX));
        assert_eq!(SimEvent::Sample.generation(), None);
    }

    #[test]
    fn events_are_written_by_their_names() {
        let written = serde_json::to_string(&SimEvent::FlapToggle {
            link: LinkId::new(7),
            remaining: 3,
        })
        .unwrap();
        assert_eq!(written, r#"{"flap_toggle":{"link":7,"remaining":3}}"#);
        assert_eq!(serde_json::to_string(&SimEvent::End).unwrap(), r#""end""#);
        for event in one_of_each() {
            let read: SimEvent =
                serde_json::from_str(&serde_json::to_string(&event).unwrap()).unwrap();
            assert_eq!(read, event);
        }
    }

    #[test]
    fn the_clock_moves_forward_only_and_is_shared() {
        let clock = VirtualClock::default();
        assert_eq!(clock.origin(), SteppedRuntime::START);
        assert_eq!(clock.elapsed_ms(), 0);
        assert_eq!(clock.advance_to(0), Ok(SteppedRuntime::START));
        clock.advance_to(1_000).unwrap();
        assert_eq!(
            clock.advance_to(999),
            Err(TimeError::Backwards {
                to: 999,
                now: 1_000
            })
        );
        assert_eq!(clock.elapsed_ms(), 1_000);

        // Whoever holds the shared clock moves the same clock.
        let shared = clock.shared();
        shared.advance(DurationMs::from_millis(500));
        assert_eq!(clock.elapsed_ms(), 1_500);
        assert!(clock.advance_to(1_200).is_err());
        assert_eq!(Clock::now(&clock), shared.now());

        // A clock attached to a runtime's begins where that one is.
        let attached = VirtualClock::attach(shared.clone());
        assert_eq!(attached.origin(), clock.now());
        assert_eq!(attached.elapsed_ms(), 0);
        attached.advance_to(10).unwrap();
        assert_eq!(clock.elapsed_ms(), 1_510);
        assert_eq!(
            clock.at(5),
            Timestamp::from_millis(SteppedRuntime::START.as_millis() + 5)
        );
    }
}
