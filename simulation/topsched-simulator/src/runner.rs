//! The runner: a scenario, run from its start to its end.
//!
//! A [`Runner`] builds the [`World`] of a [`Scenario`] and runs it:
//!
//! ```no_run
//! use topsched_simulator::runner::Runner;
//! use topsched_simulator::scenario::Scenario;
//!
//! let scenario = Scenario::load("scenarios/nvl72-mixed.yaml")?;
//! let result = Runner::new(scenario)?.run()?;
//! assert!(result.violations.is_empty());
//! println!("utilisation {} bp", result.summary.utilisation_bp);
//! # Ok::<(), topsched_simulator::SimError>(())
//! ```
//!
//! # The loop
//!
//! Until the run stops:
//!
//! 1. **The next time** is that of the earliest event in the world's
//!    queue. The engine's own next wake-up — what
//!    [`next_wakeup`](topsched_runtime::embedded::SteppedRuntime::next_wakeup)
//!    says after every step — is in the queue as an `EngineWake`, so
//!    the earliest event is the earlier of the two; nothing is
//!    scheduled after the horizon of a run that stops there.
//! 2. **The clock** moves to that time.
//! 3. **Every event of that time** is carried out, in the order of
//!    their [classes](crate::events::EventClass): faults and repairs go
//!    to the [injector](crate::faults::injector), arrivals are handed
//!    in through the runtime, job events go to the [job
//!    model](crate::workload::jobs), agent signals to the
//!    [agents](crate::agents). A signal for the scheduler goes into the
//!    runtime's inbox.
//! 4. **The engine is stepped** when its wake-up is due, and a signal
//!    or a submission makes it due at once: its `EngineWake` comes
//!    after the arrivals and signals of the millisecond.
//! 5. **The world reacts** to what the step committed: it holds every
//!    allocation against what it last saw — which have come to run,
//!    were rolled back, were released — and takes the step's notices.
//! 6. **Invariants** are checked when their turn has come: the
//!    testkit's state set every
//!    [`state_every_events`](crate::scenario::InvariantConfig::state_every_events)
//!    events and its store set every
//!    [`store_every_events`](crate::scenario::InvariantConfig::store_every_events).
//!    With [`fail_fast`](crate::scenario::InvariantConfig::fail_fast)
//!    the run stops at the first violation.
//! 7. **The run stops** at its `End`, after
//!    [`max_events`](crate::scenario::StopConfig::max_events), or, with
//!    [`when_all_done`](crate::scenario::StopConfig::when_all_done),
//!    once no workload is still to come and none waits or runs:
//!    [`StopReason`].
//!
//! At the end the liveness invariants are held against the event log,
//! the metrics are summed up, and the [`SimResult`] is made.
//!
//! # A piece at a time
//!
//! [`Runner::run`] does not return until the run is over. Whoever has
//! something to do while it runs — draw the cluster, wait for a key —
//! runs it a piece at a time instead:
//!
//! | | |
//! | --- | --- |
//! | [`Runner::advance`] | Carries out the next event. |
//! | [`Runner::step_until`] | Runs on until a [`StepLimit`] is reached — a time, a number of events, a number of the engine's wake-ups, or the first of several — and returns a [`RunStatus`]. |
//! | [`Runner::next_event_ms`] | When the next event is. |
//! | [`Runner::world`] | The world as it is in between. |
//! | [`Runner::finish`] | Ends the run where it is and makes its result. |
//!
//! The pieces add up to the same run: `tests/runner.rs` holds a run
//! cut up at random against one that was not.
//!
//! # Cycles that are passed over
//!
//! The engine runs a cycle at least every
//! [`cycle_interval_ms`](crate::scenario::EngineSim::cycle_interval_ms).
//! Over a long run on a cluster where little happens, most of those
//! cycles start because the interval has passed and for no other
//! reason, find nothing to decide, and write their own number. The
//! runner does not run them. When the engine wakes and nothing has
//! happened since its last step — no signal waits and the store is as
//! the engine last saw it — the world asks the engine whether a cycle
//! on the timer could decide anything
//! ([`has_time_dependent_work`](topsched_runtime::engine::EngineCore::has_time_dependent_work)):
//! it could if a workload waits, which is tried again and gains
//! priority with time; if there is a reservation, which expires; if a
//! preemption is in flight; or if a deadline of the lifecycle has
//! come. If it could not, the engine is stepped
//! [lazily](topsched_runtime::engine::EngineCore::step_lazily): it
//! keeps its lease and its timer runs on, and the cycle is passed
//! over.
//!
//! The run comes to the same either way: every cycle that does run
//! starts at the same time and decides on the same cluster, so the
//! same workloads are placed on the same GPUs at the same times, and
//! the summary, the samples and the outcome of every workload are
//! those of a run that steps at every interval. `tests/runner.rs`
//! holds the two against each other. What differs is what counts
//! cycles: their numbers, which the IDs of allocations end in, the
//! revisions of the store, and how many steps and cycles the run
//! took. A policy with `tie_shuffle` draws the order of equal
//! workloads from the number of the cycle, so under such a policy
//! nothing is passed over. [`Runner::step_every_interval`] turns the
//! passing over off.
//!
//! # What is and is not deterministic
//!
//! Everything in a [`SimResult`] but its [`PerfStats`] follows from the
//! scenario alone: two runs of one scenario give the same summary,
//! samples, violations, event log and checkpoints, byte for byte.
//! [`PerfStats`] is wall-clock time and differs from run to run; it is
//! kept apart, and nothing compares it.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use topsched_core::cycle::{DecisionRecord, PolicySet};
use topsched_runtime::embedded::{Event, EventLog};
use topsched_runtime::engine::StepReport;
use topsched_runtime::store::KvStore;
use topsched_testkit::gen::FaultEvent;
use topsched_testkit::invariants::liveness::{
    EventualAdmission, NoStuckLifecycle, PreemptionsComplete, ReservationsHonoured,
};
use topsched_testkit::invariants::{
    At, InvariantSet, StateSubject, StoreSubject, TraceSubject, Violation,
};
use topsched_testkit::Seed;

use crate::events::SimEvent;
use crate::metrics::{Histogram, Sample, Summary, WorkloadOutcome};
use crate::replay::{digest, Checkpoint, DEFAULT_CHECKPOINT_EVERY};
use crate::scenario::{FaultSource, Scenario};
use crate::world::World;
use crate::{Result, SimError};

/// Someone who watches a run. Every method does nothing unless it is
/// written; a watcher writes those it wants.
///
/// The methods are called in the order things happen: for each event
/// [`on_event`](Self::on_event), then the engine's steps the event led
/// to, the decisions those committed, a sample if the event took one,
/// and the violations found after it. A watcher sees the run and
/// cannot change it.
///
/// A watcher is [`Send`], so that a [`Runner`] with its watchers can be
/// handed to another thread: what a watcher shares with whoever reads
/// it is behind an `Arc` and a lock, not an `Rc`.
pub trait Observer: Send {
    /// An event was carried out at `time_ms`.
    fn on_event(&mut self, time_ms: u64, event: &SimEvent) {
        let _ = (time_ms, event);
    }

    /// The engine was stepped at `time_ms`.
    fn on_step(&mut self, time_ms: u64, report: &StepReport) {
        let _ = (time_ms, report);
    }

    /// A decision of the scheduler committed.
    fn on_decision(&mut self, record: &DecisionRecord) {
        let _ = record;
    }

    /// A sample of the cluster was taken at `time_ms`.
    fn on_sample(&mut self, time_ms: u64, sample: &Sample) {
        let _ = (time_ms, sample);
    }

    /// An invariant was found broken.
    fn on_violation(&mut self, violation: &Violation) {
        let _ = violation;
    }
}

/// Why a run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Its end came: the horizon.
    Horizon,
    /// Nothing was left to happen.
    Exhausted,
    /// It had carried out as many events as it may.
    MaxEvents,
    /// Every workload had arrived and was over.
    AllDone,
    /// An invariant was broken, and the run stops at the first.
    Violation,
    /// Whoever ran it stopped it.
    Interrupted,
}

impl StopReason {
    /// The reason in a few words.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Horizon => "the horizon",
            Self::Exhausted => "nothing left to happen",
            Self::MaxEvents => "the most events a run may have",
            Self::AllDone => "every workload over",
            Self::Violation => "an invariant broken",
            Self::Interrupted => "stopped by its caller",
        }
    }
}

/// How long a run took, by the clock on the wall. It differs from run
/// to run and machine to machine, and nothing that is compared between
/// runs looks at it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerfStats {
    /// How long building the world took, in milliseconds.
    pub build_ms: u64,
    /// How long the run took from its first event to its last, in
    /// milliseconds.
    pub wall_ms: u64,
    /// Events carried out per second of that.
    pub events_per_sec: u64,
    /// The median time of one wake-up of the engine — its steps and
    /// the world's reaction to them — in microseconds.
    pub step_p50_us: u64,
    /// The 99th percentile of the same.
    pub step_p99_us: u64,
}

/// What a run came to.
///
/// Everything but [`perf`](Self::perf) follows from the scenario and
/// is the same in every run of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimResult {
    /// The [fingerprint](Scenario::fingerprint) of the scenario.
    pub scenario_fingerprint: u64,
    /// The seed everything random followed from.
    pub seed: Seed,
    /// The fingerprint of the policy the scheduler ran.
    pub policy_fingerprint: u64,
    /// The metrics, summed up.
    pub summary: Summary,
    /// The samples of the cluster, in time.
    pub series: Vec<Sample>,
    /// What the invariants found, in the order they found it: each
    /// thing once, where it was first seen.
    pub violations: Vec<Violation>,
    /// How many events were carried out.
    pub event_count: u64,
    /// How often the engine was stepped.
    pub steps: u64,
    /// How many cycles were [passed over](self#cycles-that-are-passed-over).
    pub cycles_passed_over: u64,
    /// When the run stopped, in milliseconds from its start.
    pub end_ms: u64,
    /// Why it stopped.
    pub stop: StopReason,
    /// What became of every workload that was over by then, in the
    /// order they were.
    pub outcomes: Vec<WorkloadOutcome>,
    /// Everything that happened: the scheduler's log and the world's
    /// notes.
    pub event_log: EventLog,
    /// How many events lie between two checkpoints; 0 if the run kept
    /// none.
    pub checkpoint_every: u64,
    /// The checkpoints a [replay](crate::replay) is held against.
    pub checkpoints: Vec<Checkpoint>,
    /// How long it took. Not deterministic.
    pub perf: PerfStats,
}

impl SimResult {
    /// The result, if no invariant was broken.
    ///
    /// # Errors
    ///
    /// [`SimError::InvariantViolated`], with every violation, if one
    /// was.
    pub fn into_result(self) -> Result<Self> {
        if self.violations.is_empty() {
            Ok(self)
        } else {
            Err(SimError::InvariantViolated(self.violations))
        }
    }
}

/// How far [`Runner::step_until`] may go: until the first of its
/// limits is reached. One without limits runs to where the run stops.
///
/// ```
/// use topsched_simulator::runner::StepLimit;
///
/// // Everything up to and at one minute, and no more than 500 events.
/// let limit = StepLimit::time(60_000).and_events(500);
/// assert_eq!((limit.time_ms, limit.events, limit.wakes), (Some(60_000), Some(500), None));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StepLimit {
    /// Carry out the events at or before this time, in milliseconds
    /// from the start, and none after it.
    pub time_ms: Option<u64>,
    /// Carry out at most this many events.
    pub events: Option<u64>,
    /// Stop once the engine has been woken this many times: each
    /// `EngineWake` is the scheduler's turn, a cycle or one
    /// [passed over](self#cycles-that-are-passed-over).
    pub wakes: Option<u64>,
}

impl StepLimit {
    /// No limit: as far as the run goes.
    pub const NONE: Self = Self {
        time_ms: None,
        events: None,
        wakes: None,
    };

    /// Every event at or before `time_ms`.
    #[must_use]
    pub const fn time(time_ms: u64) -> Self {
        Self {
            time_ms: Some(time_ms),
            ..Self::NONE
        }
    }

    /// The next `events` events.
    #[must_use]
    pub const fn events(events: u64) -> Self {
        Self {
            events: Some(events),
            ..Self::NONE
        }
    }

    /// As far as the engine's next `wakes` wake-ups, the last of them
    /// included.
    #[must_use]
    pub const fn wakes(wakes: u64) -> Self {
        Self {
            wakes: Some(wakes),
            ..Self::NONE
        }
    }

    /// The limit, and no more than `events` events either.
    #[must_use]
    pub const fn and_events(mut self, events: u64) -> Self {
        self.events = Some(events);
        self
    }
}

/// Which limit ended a [`Runner::step_until`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reached {
    /// Every event at or before the time is carried out: the next is
    /// later.
    Time,
    /// As many events as were allowed are carried out.
    Events,
    /// The engine was woken as often as was allowed.
    Wakes,
    /// The run has stopped, and will go no further.
    Stopped(StopReason),
}

/// Where a run stands after a [`Runner::step_until`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RunStatus {
    /// Why the call returned.
    pub reached: Reached,
    /// How many events the call carried out.
    pub events: u64,
    /// How often it woke the engine.
    pub wakes: u64,
    /// The time of the run: that of the last event carried out, in
    /// milliseconds from the start.
    pub time_ms: u64,
    /// The time of the next event, if the run has not stopped and
    /// there is one.
    pub next_ms: Option<u64>,
}

impl RunStatus {
    /// Why the run has stopped, if it has.
    #[must_use]
    pub const fn stopped(&self) -> Option<StopReason> {
        match self.reached {
            Reached::Stopped(reason) => Some(reason),
            _ => None,
        }
    }
}

/// What tells one violation from another: the same thing found again
/// at a later check is the same violation.
type ViolationKey = (&'static str, Vec<String>, String);

/// Runs a scenario. See the [module documentation](self).
pub struct Runner {
    world: World,
    scenario_fingerprint: u64,
    policy_fingerprint: u64,
    observers: Vec<Box<dyn Observer>>,
    checkpoint_every: u64,
    /// Faults that are in no plan, by the number of events after which
    /// each is carried out.
    injections: BTreeMap<u64, Vec<FaultEvent>>,
    events: u64,
    violations: Vec<Violation>,
    known: BTreeSet<ViolationKey>,
    /// How many entries of the log the observers have been shown.
    shown: usize,
    /// How many samples they have been shown.
    sampled: usize,
    /// How many entries of the log are in a checkpoint.
    digested: usize,
    checkpoints: Vec<Checkpoint>,
    step_us: Histogram,
    build_ms: u64,
    started: Option<Instant>,
    stop: Option<StopReason>,
}

impl std::fmt::Debug for Runner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runner")
            .field("world", &self.world)
            .field("events", &self.events)
            .field("observers", &self.observers.len())
            .field("violations", &self.violations.len())
            .field("checkpoints", &self.checkpoints.len())
            .field("stop", &self.stop)
            .finish_non_exhaustive()
    }
}

/// Does `work` for every one of `items`, on `threads` threads — 0 is
/// taken as 1, and no more are started than there are items — and
/// returns what each came to, in the order of the items.
///
/// The items are handed out in their order, one at a time, to
/// whichever thread is free; `work` is given each with its place.
/// Which thread does which is left to chance, and what is returned is
/// not: if `work` gives the same for the same item whenever it is
/// asked, as a [`Runner`] does for a scenario, the result is the same
/// on any number of threads. It is what a
/// [`Comparison`](crate::compare::Comparison) runs its runs with.
///
/// ```
/// use topsched_simulator::runner::in_order;
///
/// let squares = in_order(&[1_u64, 2, 3, 4, 5], 3, |place, n| (place, n * n));
/// assert_eq!(squares, [(0, 1), (1, 4), (2, 9), (3, 16), (4, 25)]);
/// ```
///
/// # Panics
///
/// If `work` panics, when the threads are joined.
pub fn in_order<T, R>(items: &[T], threads: usize, work: impl Fn(usize, &T) -> R + Sync) -> Vec<R>
where
    T: Sync,
    R: Send,
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};

    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, R)>> = Mutex::new(Vec::with_capacity(items.len()));
    let threads = threads.clamp(1, items.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let take = || {
                    let place = next.fetch_add(1, Ordering::Relaxed);
                    items.get(place).map(|item| (place, item))
                };
                while let Some((place, item)) = take() {
                    let came_to = work(place, item);
                    done.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push((place, came_to));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap_or_else(PoisonError::into_inner);
    done.sort_unstable_by_key(|(place, _)| *place);
    done.into_iter().map(|(_, came_to)| came_to).collect()
}

fn millis(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

impl Runner {
    /// A runner of `scenario`, with its world built and nothing run.
    ///
    /// # Errors
    ///
    /// As [`World::build`].
    pub fn new(scenario: Scenario) -> Result<Self> {
        let begun = Instant::now();
        let scenario_fingerprint = scenario.fingerprint();
        let mut world = World::build(scenario)?;
        world.set_lazy(true);
        let policy_fingerprint = PolicySet::builtin(world.policy().clone()).fingerprint();
        Ok(Self {
            world,
            scenario_fingerprint,
            policy_fingerprint,
            observers: Vec::new(),
            checkpoint_every: DEFAULT_CHECKPOINT_EVERY,
            injections: BTreeMap::new(),
            events: 0,
            violations: Vec::new(),
            known: BTreeSet::new(),
            shown: 0,
            sampled: 0,
            digested: 0,
            checkpoints: Vec::new(),
            step_us: Histogram::new(),
            build_ms: millis(begun),
            started: None,
            stop: None,
        })
    }

    /// The runner, watched by `observer` too. Observers are told in
    /// the order they were added.
    #[must_use]
    pub fn observer(mut self, observer: Box<dyn Observer>) -> Self {
        self.observers.push(observer);
        self.world.keep_step_reports(true);
        self
    }

    /// The runner, with a checkpoint for replays every `events`
    /// events instead of every [`DEFAULT_CHECKPOINT_EVERY`], or with
    /// none at all if `events` is 0: a run that will not be replayed
    /// is spared the digests of its log, and no
    /// [replay file](crate::replay::ReplayFile) can be made of it.
    #[must_use]
    pub fn checkpoint_every(mut self, events: u64) -> Self {
        self.checkpoint_every = events;
        self
    }

    /// The runner, with the engine stepped at every interval whether
    /// or not there is anything for a cycle to decide: nothing is
    /// [passed over](self#cycles-that-are-passed-over).
    #[must_use]
    pub fn step_every_interval(mut self) -> Self {
        self.world.set_lazy(false);
        self
    }

    /// The runner, with a fault that is in no plan: `fault` is carried
    /// out once `after_events` events have been, at the time of the
    /// last of them, and taken down in the event log as a note
    /// `injected`. For trying what a failure at a moment of one's
    /// choosing does.
    ///
    /// A run with such a fault is not the run its scenario describes,
    /// and a [replay](crate::replay::Replayer) of the scenario parts
    /// from it there.
    #[must_use]
    pub fn inject(mut self, after_events: u64, fault: FaultEvent) -> Self {
        self.injections.entry(after_events).or_default().push(fault);
        self
    }

    /// The world, as far as it has run.
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    /// The world, given up by the runner: for looking into a run that
    /// was stopped where something went wrong.
    #[must_use]
    pub fn into_world(self) -> World {
        self.world
    }

    /// How many events have been carried out.
    #[must_use]
    pub fn events(&self) -> u64 {
        self.events
    }

    /// Why the run has stopped, if it has.
    #[must_use]
    pub fn stopped(&self) -> Option<StopReason> {
        self.stop
    }

    /// The violations found so far.
    #[must_use]
    pub fn violations(&self) -> &[Violation] {
        &self.violations
    }

    /// The checkpoints taken so far.
    #[must_use]
    pub fn checkpoints(&self) -> &[Checkpoint] {
        &self.checkpoints
    }

    /// Takes what the scheduler has logged into the world's log, and
    /// returns how long the log then is: so that what an event wrote
    /// can be told from what the next one writes.
    pub(crate) fn sync_log(&mut self) -> usize {
        self.world.absorb_log();
        self.world.event_log.len()
    }

    /// Carries out the next event and everything that goes with it:
    /// the observers are told, a checkpoint is taken and the
    /// invariants are checked if their turn has come, and the run is
    /// stopped if it is to stop. Returns the event with its time;
    /// `None` once the run has stopped.
    ///
    /// # Errors
    ///
    /// As [`World::step`]. The run cannot go on then.
    pub fn advance(&mut self) -> Result<Option<(u64, SimEvent)>> {
        if self.stop.is_some() {
            return Ok(None);
        }
        self.started.get_or_insert_with(Instant::now);
        if let Some(faults) = self.injections.remove(&self.events) {
            for fault in faults {
                self.world.inject(&fault)?;
            }
        }
        let begun = Instant::now();
        let Some((at, event)) = self.world.step()? else {
            self.stop = Some(StopReason::Exhausted);
            return Ok(None);
        };
        self.events += 1;
        if matches!(event, SimEvent::EngineWake) {
            let took = u64::try_from(begun.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.step_us.record(took);
        }
        self.tell(at, &event);
        if self.checkpoint_every > 0 && self.events.is_multiple_of(self.checkpoint_every) {
            self.checkpoint(at);
        }
        self.check(at);

        let stop = &self.world.scenario.stop;
        let fail_fast = self.world.scenario.invariants.fail_fast;
        let reason = if self.world.is_over() {
            Some(StopReason::Horizon)
        } else if fail_fast && !self.violations.is_empty() {
            Some(StopReason::Violation)
        } else if self.events >= stop.max_events {
            Some(StopReason::MaxEvents)
        } else if stop.when_all_done && self.world.all_done() {
            Some(StopReason::AllDone)
        } else {
            None
        };
        if let Some(reason) = reason {
            self.world.end()?;
            self.stop = Some(reason);
        }
        Ok(Some((at, event)))
    }

    /// The time of the next event, in milliseconds from the start:
    /// `None` if the run has stopped or nothing is left to happen.
    pub fn next_event_ms(&mut self) -> Option<u64> {
        if self.stop.is_some() {
            return None;
        }
        self.world.queue.peek_time()
    }

    /// Runs on until the first of `limit`'s limits is reached, or the
    /// run stops, and says where the run then stands: the run a piece
    /// at a time, for a caller that has something else to do in
    /// between — a user interface that draws the cluster as it goes.
    ///
    /// The pieces add up to [`run`](Self::run): however a run is cut
    /// up, the same events are carried out in the same order, and the
    /// run comes to the same. With a time, the events *at* that time
    /// are carried out too, so that the world is as it is once that
    /// moment has passed; the clock is left at the last event, and is
    /// not moved on to the time. A limit that is already reached
    /// carries out nothing.
    ///
    /// ```no_run
    /// use topsched_simulator::runner::{Reached, Runner, StepLimit};
    /// use topsched_simulator::scenario::Scenario;
    ///
    /// let scenario = Scenario::load("scenarios/nvl72-mixed.yaml")?;
    /// let mut runner = Runner::new(scenario)?;
    /// let mut second = 0;
    /// loop {
    ///     // A virtual second at a time, 1 000 events at most.
    ///     second += 1;
    ///     let status = runner.step_until(StepLimit::time(second * 1_000).and_events(1_000))?;
    ///     println!("{} ms: {} allocations", status.time_ms, runner.world().allocations().count());
    ///     if let Reached::Stopped(why) = status.reached {
    ///         println!("stopped: {}", why.as_str());
    ///         break;
    ///     }
    /// }
    /// let result = runner.finish()?;
    /// # Ok::<(), topsched_simulator::SimError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`advance`](Self::advance).
    pub fn step_until(&mut self, limit: StepLimit) -> Result<RunStatus> {
        let (mut events, mut wakes) = (0_u64, 0_u64);
        let reached = loop {
            if let Some(reason) = self.stop {
                break Reached::Stopped(reason);
            }
            if limit.events.is_some_and(|most| events >= most) {
                break Reached::Events;
            }
            if limit.wakes.is_some_and(|most| wakes >= most) {
                break Reached::Wakes;
            }
            if let (Some(until), Some(next)) = (limit.time_ms, self.world.queue.peek_time()) {
                if next > until {
                    break Reached::Time;
                }
            }
            // If nothing was left to happen the run has stopped, and
            // the next turn says so.
            if let Some((_, event)) = self.advance()? {
                events += 1;
                wakes += u64::from(matches!(event, SimEvent::EngineWake));
            }
        };
        Ok(RunStatus {
            reached,
            events,
            wakes,
            time_ms: self.world.now_ms(),
            next_ms: self.next_event_ms(),
        })
    }

    /// Tells the observers of an event and of what it led to.
    fn tell(&mut self, at: u64, event: &SimEvent) {
        if self.observers.is_empty() {
            return;
        }
        for observer in &mut self.observers {
            observer.on_event(at, event);
        }
        for report in self.world.take_step_reports() {
            for observer in &mut self.observers {
                observer.on_step(at, &report);
            }
        }
        let entries = self.world.event_log.entries();
        for entry in &entries[self.shown.min(entries.len())..] {
            if let Event::Decision(record) = &entry.event {
                for observer in &mut self.observers {
                    observer.on_decision(record);
                }
            }
        }
        self.shown = entries.len();
        let samples = &self.world.metrics.samples;
        for sample in &samples[self.sampled.min(samples.len())..] {
            for observer in &mut self.observers {
                observer.on_sample(sample.at_ms, sample);
            }
        }
        self.sampled = samples.len();
    }

    /// Takes a checkpoint: the digest of what the log has gained since
    /// the last.
    fn checkpoint(&mut self, at: u64) {
        self.world.absorb_log();
        let entries = self.world.event_log.entries();
        self.checkpoints.push(Checkpoint {
            event_index: self.events,
            time_ms: at,
            digest: digest(&entries[self.digested..]),
        });
        self.digested = entries.len();
    }

    /// Takes in what a set of invariants found: each thing once.
    fn found(&mut self, violations: Vec<Violation>) {
        self.world.metrics.counters.invariant_checks += 1;
        for violation in violations {
            let key = (
                violation.invariant,
                violation.entities.clone(),
                violation.message.clone(),
            );
            if self.known.insert(key) {
                for observer in &mut self.observers {
                    observer.on_violation(&violation);
                }
                self.violations.push(violation);
            }
        }
    }

    /// Checks the invariants whose turn has come.
    fn check(&mut self, at: u64) {
        let config = self.world.scenario.invariants;
        let due = |every: u64| every > 0 && self.events.is_multiple_of(every);
        let (state, store) = (
            due(config.state_every_events),
            due(config.store_every_events),
        );
        if !state && !store {
            return;
        }
        let when = At {
            step: self.events,
            time_ms: at,
            revision: Some(self.world.runtime.store().current_revision()),
        };
        if state {
            let found = InvariantSet::<StateSubject<'_>>::standard()
                .check_at(&self.world.state_subject(), when);
            self.found(found);
        }
        if store {
            let found = InvariantSet::<StoreSubject<'_>>::standard()
                .check_at(&self.world.store_subject(), when);
            self.found(found);
        }
    }

    /// Holds the event log against the liveness invariants: that no
    /// lifecycle is stuck, that reservations are honoured and that
    /// preemptions complete, each with the slack a run with this
    /// scenario's cycle interval, lease and agent delays needs; and,
    /// for a scenario without faults and without background jobs, that
    /// no workload waits for capacity the log shows free — with either,
    /// the log does not say which GPUs there are to be had.
    fn check_liveness(&mut self) {
        let scenario = &self.world.scenario;
        let interval = scenario.engine.cycle_interval_ms;
        let lease = self.world.runtime.engine().config().leader.ttl.as_millis();
        let delayed = self
            .world
            .plan()
            .iter()
            .filter_map(|(_, event)| match event {
                FaultEvent::AgentDelay { extra_ms, .. } => Some(*extra_ms),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        // An engine that crashed leaves everything where it is until
        // its lease has run out.
        let slack = lease.saturating_add(60_000).saturating_add(delayed);
        let mut set = InvariantSet::<TraceSubject<'_>>::new()
            .add(NoStuckLifecycle {
                cycle_interval_ms: interval,
                agent_slack_ms: slack,
                start_timeout_ms: None,
            })
            .add(ReservationsHonoured {
                cycle_interval_ms: interval,
                slack_ms: slack,
            })
            .add(PreemptionsComplete {
                cycle_interval_ms: interval,
                slack_ms: slack,
            });
        let undisturbed = matches!(scenario.faults, FaultSource::None)
            && scenario.background.is_none()
            && self.injections.is_empty();
        if undisturbed {
            set = set.add(EventualAdmission {
                capacity: Some(self.world.topology().gpu_count() as u64),
                ..EventualAdmission::default()
            });
        }
        let found = set.check(&self.world.trace_subject());
        drop(set);
        self.found(found);
    }

    /// Ends the run where it is — as stopped by its caller, if it had
    /// not stopped by itself — and makes its result: the liveness
    /// invariants are held against the event log, if the scenario asks
    /// for that, the last checkpoint is taken and the metrics are
    /// summed up.
    ///
    /// # Errors
    ///
    /// As [`World::end`].
    pub fn finish(mut self) -> Result<SimResult> {
        let stop = match self.stop {
            Some(stop) => stop,
            None => {
                self.world.end()?;
                StopReason::Interrupted
            }
        };
        self.world.absorb_log();
        let end_ms = self.world.now_ms();
        if self.world.scenario.invariants.liveness_at_end {
            self.check_liveness();
        }
        // What the log has gained since the last checkpoint.
        let taken = self.checkpoints.last().map(|last| last.event_index);
        let behind = taken != Some(self.events) || self.digested < self.world.event_log.len();
        if self.checkpoint_every > 0 && behind {
            self.checkpoint(end_ms);
        }
        let summary = self.world.summary();
        let wall_ms = self.started.map_or(0, millis);
        let quantile = |bp| self.step_us.quantile(bp).unwrap_or(0);
        let perf = PerfStats {
            build_ms: self.build_ms,
            wall_ms,
            events_per_sec: self.events.saturating_mul(1_000) / wall_ms.max(1),
            step_p50_us: quantile(5_000),
            step_p99_us: quantile(9_900),
        };
        let world = self.world;
        Ok(SimResult {
            scenario_fingerprint: self.scenario_fingerprint,
            seed: world.scenario.seed,
            policy_fingerprint: self.policy_fingerprint,
            summary,
            series: world.metrics.samples,
            violations: self.violations,
            event_count: self.events,
            steps: world.counters.engine_steps,
            cycles_passed_over: world.counters.cycles_passed_over,
            end_ms,
            stop,
            outcomes: world.metrics.outcomes,
            event_log: world.event_log,
            checkpoint_every: self.checkpoint_every,
            checkpoints: self.checkpoints,
            perf,
        })
    }

    /// Runs the scenario to where it stops, and returns what it came
    /// to. See the [module documentation](self#the-loop).
    ///
    /// A violation of an invariant is no error: it is in the result's
    /// [`violations`](SimResult::violations), and
    /// [`SimResult::into_result`] makes an error of it.
    ///
    /// # Errors
    ///
    /// As [`advance`](Self::advance) and [`finish`](Self::finish).
    pub fn run(mut self) -> Result<SimResult> {
        while self.advance()?.is_some() {}
        self.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stop_reason_says_what_it_is_and_is_written_in_snake_case() {
        for (reason, json) in [
            (StopReason::Horizon, "\"horizon\""),
            (StopReason::Exhausted, "\"exhausted\""),
            (StopReason::MaxEvents, "\"max_events\""),
            (StopReason::AllDone, "\"all_done\""),
            (StopReason::Violation, "\"violation\""),
            (StopReason::Interrupted, "\"interrupted\""),
        ] {
            assert_eq!(serde_json::to_string(&reason).unwrap(), json);
            assert_eq!(serde_json::from_str::<StopReason>(json).unwrap(), reason);
            assert!(!reason.as_str().is_empty());
        }
    }
}
