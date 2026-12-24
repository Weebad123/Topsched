//! Where frames come from.
//!
//! A [`FrameSource`] hands out [`FrameInput`]s, one moment of a
//! cluster after another, to whoever draws them. There are three:
//!
//! | Source | The cluster is | Its clock | Controls |
//! | --- | --- | --- | --- |
//! | [`SimFeed`] | simulated, as the feed is polled | virtual | pause, step, speed, stop |
//! | [`ReplayFeed`] | a recorded simulation, run again | virtual | pause, step, speed, seek, stop |
//! | [`LiveFeed`] | a topsched server | the wall's | stop |
//!
//! A source also says what [mode](SourceMode) it is, whose
//! [clock](ClockKind) its times are on, and — if it has the controls
//! — its speed and whether it is paused: what an interface puts in
//! its status bar.
//!
//! Whoever draws owns the loop. It calls [`poll`](FrameSource::poll)
//! as often as it draws, and a poll never takes long: it does at most
//! what its [`PollBudget`] allows and returns — with a new input, or
//! saying that nothing has changed, or that the source has ended. A
//! key pressed while a simulation runs is answered at the next poll.
//!
//! ```no_run
//! use topsched_viz::model::{
//!     Frame, FrameSource, History, JobSlots, Layout, PollBudget, SimFeed, SourceUpdate,
//! };
//! use topsched_viz::topsched_simulator::scenario::Scenario;
//!
//! let scenario = Scenario::load("scenarios/nvl72-mixed.yaml")?;
//! let mut source: Box<dyn FrameSource> = Box::new(SimFeed::new(scenario)?);
//! let layout = Layout::new(source.topology());
//! let (mut slots, mut history) = (JobSlots::new(), History::default());
//! loop {
//!     match source.poll(PollBudget::default()) {
//!         SourceUpdate::NewInput(input) => {
//!             history.push(Frame::build(&layout, &input, &mut slots));
//!             // ... draw `history.latest()` ...
//!         }
//!         SourceUpdate::NoChange => { /* ... wait for a key, or a moment ... */ }
//!         SourceUpdate::Ended(why) => break println!("ended: {why:?}"),
//!     }
//! }
//! # Ok::<(), topsched_viz::VizError>(())
//! ```
//!
//! # The simulation
//!
//! A [`SimFeed`] wraps a simulator
//! [`Runner`] and runs it a piece at a time, on the thread that polls
//! it. The time of the simulation is cut into frames,
//! [`frame_every_ms`](SimFeed::frame_every_ms) apart — a virtual
//! second, unless told otherwise. A poll runs events until the next
//! frame's time is reached, and then hands out the cluster as it is
//! at that time; or until its budget is spent, and then goes on from
//! there at the next poll.
//!
//! How fast the frames come is the [`Speed`]: so many virtual
//! milliseconds for a second on the wall, or as fast as it is polled.
//! At a speed, a poll before the next frame is due does nothing; one
//! that comes late skips to the latest frame that is due, so that the
//! simulation keeps the speed whatever the rate of the polls.
//!
//! What a frame is made of is what the scheduler had before it at its
//! last step: the engine's mirror of the store — the snapshot with
//! its allocations, reservations and health, the queues — at the
//! mirror's revision. The feed [watches](Observer) the run for the
//! rest: the decision to show for every workload, the events for the
//! log, and the latest sample for the summary. The decision shown is
//! the latest about the workload, but for one that only moved its
//! allocation on in its lifecycle: a workload that runs keeps the
//! decision that placed it, with its scope and its score. [`SimFeed::input_of`]
//! makes an input of a world and what was watched; a runner stopped
//! at a time by hand gives, through it, the input the feed gives at
//! that time, which is what `tests/sim_feed.rs` holds the feed to.
//!
//! A simulation runs forward only: a
//! [world](topsched_simulator::world::World) cannot be copied, nor
//! put back. To look at an earlier moment of a simulation, keep its
//! frames in a [`History`](super::history::History).
//!
//! # The replay
//!
//! A [`ReplayFeed`] runs the scenario of a
//! [`ReplayFile`] again, with a
//! [`SimFeed`]: a simulation is the same run every time, so the
//! frames are those of the recorded run. As it goes it holds the run
//! against the recording's checkpoints, and ends with what differs if
//! something does.
//!
//! A replay can be [sought](ControlCmd::Seek). Forward, it runs on to
//! the time. **Backward, it starts again from time 0** and runs
//! forward to the time: the simulator cannot snapshot and restore a
//! world, so there is no keyframe of its state to start from. Going
//! back therefore costs as much as the run did up to that time —
//! seeking to the last minute of an hour's replay runs the hour. The
//! seek is done by the polls, each within its budget, so the
//! interface answers while it runs. To go back and forth cheaply over
//! what has been shown, use a [`History`](super::history::History),
//! and seek the replay only to where it has not been.
//!
//! # The live server
//!
//! A [`LiveFeed`] follows a server through a
//! [`RuntimeClient`], on a thread of its own with a tokio runtime of
//! its own, and hands its inputs to the polling thread through a
//! channel.
//!
//! * **At the start** it asks for the spec the server's topology was
//!   bootstrapped from (`GetTopologySpec`) and builds the topology of
//!   it: every node, GPU and NIC under the ID the server knows it by.
//! * **Then** it follows the notices and the decisions as the server
//!   sends them, for the event log and the latest decision about
//!   every workload; and every
//!   [`refresh_ms`](LiveFeedConfig::refresh_ms) it reads the
//!   allocations, the reservations, the workloads that wait or run
//!   and the status of their queues afresh, page by page.
//! * **A refresh is of one revision.** The server reads a listing at
//!   one revision of its store, however many pages it takes, and says
//!   which. The input's revision is the one its allocations were
//!   listed at: exactly what `ListAllocations` returns at that
//!   revision. If the store moved between the allocations and the
//!   other lists, all are read again, up to three times, so that the
//!   reservations and the waiting workloads are of that moment too
//!   whenever the server stands still long enough.
//!
//! It has no controls but stop: a server's time is not the feed's to
//! pause. Its [`status`](FrameSource::status) says when it is
//! *lagging* — a refresh took longer than `refresh_ms` — and when a
//! subscription reported a [`Gap`]: events were missed, and the event
//! log has a hole there, though the cells do not, since they are read
//! afresh.
//!
//! ## Health is unknown
//!
//! The API has no listing of health records, so a live input's
//! [`health`](FrameInput::health) is `None`: no cell is shown down or
//! to be avoided, the frame says that
//! [health is not known](super::frame::Frame::health_known), and the
//! legend should say "unknown" where it would say "down".
//!
//! **Follow-up:** a `ListHealth` RPC on the `AdminService` — the
//! health records, paged, as `ListAllocations` pages the allocations
//! — would remove this limit: the feed would read it with every
//! refresh and fill `health` in.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use topsched_core::admission::fairshare::standing_bp;
use topsched_core::admission::GpuDemand;
use topsched_core::cycle::{DecisionKind, DecisionRecord, Notice};
use topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_core::model::health::Placeability;
use topsched_core::model::ids::{GpuId, QueueId, Revision, WorkloadId};
use topsched_core::model::reasons::ReasonCode;
use topsched_core::topology::loader::from_spec;
use topsched_core::topology::Topology;
use topsched_runtime::api::convert::WorkloadPhase;
use topsched_runtime::api::service::{AllocationFilters, WorkloadFilters};
use topsched_runtime::client::{
    ClientConfig, ClientError, DecisionFilter, DecisionItem, NoticeItem, RuntimeClient,
};
use topsched_runtime::engine::WorkloadStatus;
use topsched_simulator::events::SimEvent;
use topsched_simulator::metrics::Sample;
use topsched_simulator::replay::{Checkpoint, ReplayFile};
use topsched_simulator::runner::{Observer, Reached, Runner, SimResult, StepLimit, StopReason};
use topsched_simulator::scenario::Scenario;
use topsched_simulator::topsched_testkit::gen::FaultEvent;
use topsched_simulator::topsched_testkit::invariants::Violation;
use topsched_simulator::world::World;

use super::frame::{
    EventKind, EventRow, FrameInput, PendingRow, QueueRow, SummaryRow, MAX_RECENT_EVENTS,
};
use crate::{Result, VizError};

// ---------------------------------------------------------------------
// The source
// ---------------------------------------------------------------------

/// How much one [`poll`](FrameSource::poll) may do, so that whoever
/// polls is back in time to draw and to take a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PollBudget {
    /// The most events: of a simulation, the events a poll may carry
    /// out; of a live server, the inputs a poll may take from the
    /// channel. A poll never does more.
    pub max_events: u64,
    /// The longest a poll should take. It is looked at between
    /// batches of events, so a poll may run over by a batch.
    pub max_wall: Option<Duration>,
}

impl PollBudget {
    /// At most `max_events` events, however long they take.
    #[must_use]
    pub const fn events(max_events: u64) -> Self {
        Self {
            max_events,
            max_wall: None,
        }
    }

    /// The budget, and about `max_wall` at the longest.
    #[must_use]
    pub const fn within(mut self, max_wall: Duration) -> Self {
        self.max_wall = Some(max_wall);
        self
    }
}

impl Default for PollBudget {
    /// 2 000 events and about 10 ms: a poll that fits in a frame of
    /// an interface drawn sixty times a second.
    fn default() -> Self {
        Self::events(2_000).within(Duration::from_millis(10))
    }
}

/// What a [`poll`](FrameSource::poll) came to.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum SourceUpdate {
    /// The cluster at a new moment.
    NewInput(FrameInput),
    /// Nothing new yet: what was shown still holds.
    NoChange,
    /// The source has ended, and every later poll says so again:
    /// with `None` because it came to its end or was stopped, with a
    /// message because something went wrong.
    Ended(Option<String>),
}

impl SourceUpdate {
    /// The new input, if that is what the poll came to.
    #[must_use]
    pub fn into_input(self) -> Option<FrameInput> {
        match self {
            Self::NewInput(input) => Some(input),
            Self::NoChange | Self::Ended(_) => None,
        }
    }
}

/// Which controls a source has: what an interface offers keys for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourceControls {
    /// [`ControlCmd::Pause`] and [`ControlCmd::Resume`].
    pub pause: bool,
    /// [`ControlCmd::Step`].
    pub step: bool,
    /// [`ControlCmd::SetSpeed`].
    pub speed: bool,
    /// [`ControlCmd::Seek`].
    pub seek: bool,
    /// [`ControlCmd::Stop`].
    pub stop: bool,
}

/// How fast a simulation's time passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Speed {
    /// So many virtual milliseconds for a second on the wall: 1 000 is
    /// the simulation's own time, 60 000 a minute a second.
    PerSecond(u64),
    /// As fast as possible: a frame for every poll that reaches one.
    Max,
}

/// How far a [`ControlCmd::Step`] goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepKind {
    /// The next event of the simulation.
    Event,
    /// As far as the engine's next wake-up, and through it: the
    /// scheduler's next turn — a cycle, or one it passes over because
    /// there is nothing to decide.
    Cycle,
}

/// What a source can be told. Which of them a source takes, its
/// [`controls`](FrameSource::controls) say.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlCmd {
    /// Stand still: polls hand out nothing new until
    /// [`Resume`](Self::Resume), but for what a
    /// [`Step`](Self::Step) or a [`Seek`](Self::Seek) leads to.
    Pause,
    /// Go on.
    Resume,
    /// Stand still, after one more step. The next poll hands out the
    /// cluster as it is then, at the time the step came to.
    Step(StepKind),
    /// Pass time at this speed from now on.
    SetSpeed(Speed),
    /// Go to this time, in milliseconds on the source's clock. The
    /// polls that follow hand out nothing until it is reached, and
    /// then the cluster as it is at that time.
    Seek(u64),
    /// End now. Polls say [`SourceUpdate::Ended`] from then on.
    Stop,
}

/// A stream of events the server reported a hole in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GapStream {
    /// The notices.
    Notices,
    /// The decisions.
    Decisions,
}

/// Events a live source missed: those of the cycles `from..to` of one
/// stream that it had not been sent, which the server no longer
/// holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Gap {
    /// The stream.
    pub stream: GapStream,
    /// The cycle the stream would have gone on from.
    pub from: u64,
    /// The cycle it went on from: whole, as is every one after.
    pub to: u64,
}

/// How a source is doing, beside what it hands out: what an interface
/// shows as flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourceStatus {
    /// The source cannot keep up: a live feed's refresh took longer
    /// than the time between two refreshes.
    pub lagging: bool,
    /// How many gaps its streams have reported.
    pub gaps: u64,
    /// The latest of them.
    pub last_gap: Option<Gap>,
}

/// Whose clock a source's times are on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClockKind {
    /// Milliseconds from the start of a simulated run.
    #[default]
    Virtual,
    /// Milliseconds since 1970, by a clock on a wall.
    Wall,
}

/// What kind of source a [`FrameSource`] is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceMode {
    /// A simulation as it runs.
    Simulation,
    /// A recorded simulation, run again.
    Replay,
    /// A live server.
    Live,
    /// Something else that hands out frames.
    #[default]
    Other,
}

impl SourceMode {
    /// The mode in a word, as in "not available in live mode".
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simulation => "simulation",
            Self::Replay => "replay",
            Self::Live => "live",
            Self::Other => "this",
        }
    }

    /// Whose clock the mode's times are on: a wall's for a live
    /// server, the run's own otherwise.
    #[must_use]
    pub const fn clock(self) -> ClockKind {
        match self {
            Self::Live => ClockKind::Wall,
            Self::Simulation | Self::Replay | Self::Other => ClockKind::Virtual,
        }
    }
}

/// Something that hands out the cluster, a moment at a time. See the
/// [module documentation](self).
pub trait FrameSource: Send {
    /// Does at most what `budget` allows, and says what it came to:
    /// the cluster at a new moment, nothing new, or the end.
    fn poll(&mut self, budget: PollBudget) -> SourceUpdate;

    /// Which controls the source has.
    fn controls(&self) -> SourceControls;

    /// Tells the source `cmd`.
    ///
    /// # Errors
    ///
    /// The source's own kind of [`VizError`] if it does not have the
    /// control — its [`controls`](Self::controls) say which it has —
    /// or cannot do as it is told.
    fn control(&mut self, cmd: ControlCmd) -> Result<()>;

    /// The cluster the source is of: the same for as long as the
    /// source lives.
    fn topology(&self) -> Arc<Topology>;

    /// The source in a line, for a title: what it is, of what, and
    /// where it stands.
    fn describe(&self) -> String;

    /// How the source is doing. A source with nothing to flag says
    /// so, which is what this does unless it is written.
    fn status(&self) -> SourceStatus {
        SourceStatus::default()
    }

    /// What kind of source this is: what an interface calls it, and
    /// whose clock its times are on. [`SourceMode::Other`] unless it
    /// is written.
    fn mode(&self) -> SourceMode {
        SourceMode::Other
    }

    /// The speed time passes at, for a source that has the control;
    /// `None` for one whose time is not its own.
    fn current_speed(&self) -> Option<Speed> {
        None
    }

    /// Whether the source stands still because it was told to.
    fn is_paused(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------
// Watching a simulation
// ---------------------------------------------------------------------

/// What a [`SimCollector`] has seen.
#[derive(Debug, Default)]
struct Collected {
    /// The time of the event being carried out.
    now_ms: u64,
    /// The latest decision about every workload.
    decisions: BTreeMap<WorkloadId, DecisionRecord>,
    /// The same, as it was last handed out; `None` once it has
    /// changed since.
    shared: Option<Arc<BTreeMap<WorkloadId, DecisionRecord>>>,
    /// The latest events, oldest first.
    recent: VecDeque<EventRow>,
    /// The latest sample of the cluster.
    sample: Option<Sample>,
    events: u64,
}

impl Collected {
    fn row(&mut self, kind: EventKind, workload: Option<WorkloadId>, text: String) {
        if self.recent.len() >= MAX_RECENT_EVENTS {
            self.recent.pop_front();
        }
        self.recent.push_back(EventRow {
            time_ms: self.now_ms,
            kind,
            workload,
            text,
        });
    }
}

/// The feed's [`Observer`] of a simulation: it collects the decision
/// to show for every workload — the latest, or the one that placed
/// it, see [the module documentation](self#the-simulation) — the
/// events for the log and the latest sample, for
/// [`SimFeed::input_of`] to make inputs with.
///
/// A collector is a handle: its clones are one collector. A
/// [`SimFeed`] has its own; one is made by hand to watch a
/// [`Runner`] that is stepped by hand.
#[derive(Clone, Debug, Default)]
pub struct SimCollector(Arc<Mutex<Collected>>);

impl SimCollector {
    /// A collector that has seen nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn with<T>(&self, work: impl FnOnce(&mut Collected) -> T) -> T {
        work(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// How many events of the simulation it has seen.
    #[must_use]
    pub fn events_seen(&self) -> u64 {
        self.with(|seen| seen.events)
    }

    /// The latest events it has seen, oldest first: at most
    /// [`MAX_RECENT_EVENTS`].
    #[must_use]
    pub fn recent(&self) -> Vec<EventRow> {
        self.with(|seen| seen.recent.iter().cloned().collect())
    }

    /// The latest decision about each of the workloads `live` says
    /// are still on the cluster; those about the others are
    /// forgotten.
    fn decisions(
        &self,
        live: impl Fn(&WorkloadId) -> bool,
    ) -> Arc<BTreeMap<WorkloadId, DecisionRecord>> {
        self.with(|seen| {
            let before = seen.decisions.len();
            seen.decisions.retain(|workload, _| live(workload));
            if seen.decisions.len() != before {
                seen.shared = None;
            }
            let decisions = &seen.decisions;
            seen.shared
                .get_or_insert_with(|| Arc::new(decisions.clone()))
                .clone()
        })
    }
}

/// Takes `record` as the decision to show for its workload, if it
/// is about one and is to be shown. Says whether it was taken.
///
/// The decision shown for a workload is the latest about it — but
/// for one that only moved its allocation on: a `lifecycle-advanced`
/// or a `spare-swapped` says nothing of where the workload was placed
/// or why, and does not take the place of a decision that does. So a
/// workload that runs keeps the decision that placed it, with its
/// scope and its score, for as long as it stays where it is.
fn take_decision(
    decisions: &mut BTreeMap<WorkloadId, DecisionRecord>,
    record: &DecisionRecord,
) -> bool {
    let Some(workload) = &record.workload else {
        return false;
    };
    let says_where = |record: &DecisionRecord| record.scope.is_some() || record.score.is_some();
    let moves_on = matches!(
        record.kind,
        DecisionKind::LifecycleAdvanced | DecisionKind::SpareSwapped
    );
    if moves_on && !says_where(record) && decisions.get(workload).is_some_and(says_where) {
        return false;
    }
    decisions.insert(workload.clone(), record.clone());
    true
}

/// A decision in a line.
fn decision_text(record: &DecisionRecord) -> String {
    let mut text = format!("{} (cycle {})", record.kind, record.cycle);
    if let Some(reason) = record.top_reasons.first() {
        text.push_str(&format!(": {}", reason.code));
    }
    text
}

/// The kind of a notice's line: a warning's own, so that it stands
/// out, and a notice's otherwise.
fn notice_kind(notice: &Notice) -> EventKind {
    match notice {
        Notice::Warning { .. } => EventKind::Warning,
        _ => EventKind::Notice,
    }
}

/// A notice in a line, and the workload it is about if it names one.
fn notice_row(notice: &Notice) -> (Option<WorkloadId>, String) {
    match notice {
        Notice::CheckpointRequested {
            workload, reason, ..
        } => (
            Some(workload.clone()),
            format!("checkpoint requested: {}", reason.code),
        ),
        Notice::PreemptRequested {
            victim, requester, ..
        } => (
            Some(victim.clone()),
            format!("preemption requested for {requester}"),
        ),
        Notice::ReleaseRequested { allocation } => {
            (None, format!("release requested of {allocation}"))
        }
        Notice::RebindRequired {
            allocation,
            added,
            removed,
        } => (
            None,
            format!(
                "rebind required of {allocation}: {} GPUs added, {} removed",
                added.len(),
                removed.len()
            ),
        ),
        Notice::ReservationCreated(reservation) => {
            (None, format!("reservation {reservation} created"))
        }
        Notice::Warning { code, detail } => (None, format!("warning {code}: {detail}")),
    }
}

impl Observer for SimCollector {
    fn on_event(&mut self, time_ms: u64, event: &SimEvent) {
        self.with(|seen| {
            seen.now_ms = time_ms;
            seen.events += 1;
            let (kind, workload, text) = match event {
                SimEvent::Arrival { index } => (
                    EventKind::Submission,
                    None,
                    format!("arrival {index} is handed in"),
                ),
                SimEvent::JobEnd { workload, .. } => (
                    EventKind::Signal,
                    Some(workload.clone()),
                    "the job finishes its work".to_owned(),
                ),
                SimEvent::Checkpoint { workload, .. } => (
                    EventKind::Signal,
                    Some(workload.clone()),
                    "the job writes a checkpoint".to_owned(),
                ),
                SimEvent::AgentSignal { signal, .. } => (
                    EventKind::Signal,
                    None,
                    format!("an agent reports {}", signal.kind()),
                ),
                SimEvent::Fault { index } => (
                    EventKind::Fault,
                    None,
                    format!("fault {index} of the plan strikes"),
                ),
                SimEvent::Repair { index } => (
                    EventKind::Fault,
                    None,
                    format!("fault {index} of the plan is repaired"),
                ),
                SimEvent::FlapToggle { link, remaining } => (
                    EventKind::Fault,
                    None,
                    format!("link {link} flaps, {remaining} more to come"),
                ),
                SimEvent::End => (EventKind::Note, None, "the run ends".to_owned()),
                // The engine's wake-ups and the samples come at every
                // interval and would drown the rest.
                SimEvent::EngineWake | SimEvent::Sample => return,
            };
            seen.row(kind, workload, text);
        });
    }

    fn on_decision(&mut self, record: &DecisionRecord) {
        self.with(|seen| {
            seen.row(
                EventKind::Decision,
                record.workload.clone(),
                decision_text(record),
            );
            if take_decision(&mut seen.decisions, record) {
                seen.shared = None;
            }
        });
    }

    fn on_sample(&mut self, _time_ms: u64, sample: &Sample) {
        self.with(|seen| seen.sample = Some(sample.clone()));
    }

    fn on_violation(&mut self, violation: &Violation) {
        self.with(|seen| {
            seen.row(
                EventKind::Violation,
                None,
                format!("invariant broken: {violation}"),
            );
        });
    }
}

/// How many GPUs of an allocation in `state` run a rank, and how many
/// are held on the way there.
fn held_gpus<'a>(allocations: impl Iterator<Item = &'a Allocation>) -> (u32, u32) {
    let (mut running, mut committing) = (0_u32, 0_u32);
    for allocation in allocations {
        let ranks = u32::try_from(allocation.ranks().len()).unwrap_or(u32::MAX);
        match allocation.state() {
            AllocationState::Running => running = running.saturating_add(ranks),
            AllocationState::Committed | AllocationState::FabricReady | AllocationState::Bound => {
                committing = committing.saturating_add(ranks);
            }
            AllocationState::Releasing
            | AllocationState::Released
            | AllocationState::RolledBack => {}
        }
    }
    (running, committing)
}

// ---------------------------------------------------------------------
// The simulation
// ---------------------------------------------------------------------

/// How many events are carried out between two looks at the clock on
/// the wall. Few, so that a poll with a budget of time gives way soon
/// however slow the simulation is: at least one batch is run, and a
/// poll may run over its time by one.
const BATCH: u64 = 16;

/// What running a simulation on came to.
enum Ran {
    /// Every event at or before the time is carried out.
    Reached,
    /// The budget was spent first.
    Budget,
    /// The run stopped: the cluster as it was left, if it could still
    /// be read.
    Stopped(Option<FrameInput>),
}

/// A simulation, watched as it runs. See
/// [the module documentation](self#the-simulation).
pub struct SimFeed {
    /// The run; `None` once it has stopped and its result is made.
    runner: Option<Runner>,
    collector: SimCollector,
    topology: Arc<Topology>,
    name: String,
    horizon_ms: u64,
    frame_every_ms: u64,
    speed: Speed,
    paused: bool,
    /// The time of the feed: that of the last frame it handed out, or
    /// where a step or a seek has taken it since.
    time_ms: u64,
    /// Virtual time earned on the wall and not yet spent, in
    /// microseconds.
    credit_us: u128,
    wall: Box<dyn FnMut() -> Duration + Send>,
    last_wall: Option<Duration>,
    /// A frame that is made and not yet handed out: what a step led
    /// to.
    pending: Option<FrameInput>,
    /// Why the feed has ended, once it has.
    ended: Option<Option<String>>,
    result: Option<SimResult>,
    /// How many events the poll at hand has carried out.
    last_poll_events: u64,
}

impl fmt::Debug for SimFeed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SimFeed")
            .field("name", &self.name)
            .field("time_ms", &self.time_ms)
            .field("frame_every_ms", &self.frame_every_ms)
            .field("speed", &self.speed)
            .field("paused", &self.paused)
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

fn sim_error(error: impl fmt::Display) -> VizError {
    VizError::Sim(error.to_string())
}

/// Why a run that stopped for `reason` ended, as a source says it:
/// `None` if it came to its end.
fn end_of(reason: StopReason, violations: &[Violation]) -> Option<String> {
    match reason {
        StopReason::Horizon | StopReason::Exhausted | StopReason::AllDone => None,
        StopReason::Interrupted => None,
        StopReason::MaxEvents => Some(format!("the run stopped at {}", reason.as_str())),
        StopReason::Violation => Some(violations.first().map_or_else(
            || "the run stopped at an invariant broken".to_owned(),
            |violation| format!("the run stopped at an invariant broken: {violation}"),
        )),
    }
}

impl SimFeed {
    /// A feed of a run of `scenario`, from its start: a frame for
    /// every virtual second, as fast as it is polled, not paused.
    ///
    /// # Errors
    ///
    /// [`VizError::Sim`] if the scenario's world cannot be built.
    pub fn new(scenario: Scenario) -> Result<Self> {
        Ok(Self::from_runner(Runner::new(scenario).map_err(sim_error)?))
    }

    /// A feed of `runner`'s run, from where the runner is. The feed
    /// watches the run from here on: of a runner that has run
    /// already, it has not seen the decisions and events so far.
    #[must_use]
    pub fn from_runner(runner: Runner) -> Self {
        let collector = SimCollector::new();
        let runner = runner.observer(Box::new(collector.clone()));
        let world = runner.world();
        let started = Instant::now();
        Self {
            topology: world.topology().clone(),
            name: world.scenario.name.clone(),
            horizon_ms: world.scenario.horizon_ms,
            time_ms: world.now_ms(),
            runner: Some(runner),
            collector,
            frame_every_ms: 1_000,
            speed: Speed::Max,
            paused: false,
            credit_us: 0,
            wall: Box::new(move || started.elapsed()),
            last_wall: None,
            pending: None,
            ended: None,
            result: None,
            last_poll_events: 0,
        }
    }

    /// The feed, with a frame every `ms` virtual milliseconds. Zero
    /// is taken as one.
    #[must_use]
    pub fn frame_every_ms(mut self, ms: u64) -> Self {
        self.frame_every_ms = ms.max(1);
        self
    }

    /// The feed, with time passing at `speed`.
    #[must_use]
    pub fn speed(mut self, speed: Speed) -> Self {
        self.speed = speed;
        self
    }

    /// The feed, paused from the start or not.
    #[must_use]
    pub fn paused(mut self, paused: bool) -> Self {
        self.paused = paused;
        self
    }

    /// The feed, with `clock` for its clock on the wall: the time
    /// since some moment, which never goes back. For tests of the
    /// speed, which move it by hand; a feed has the real one unless
    /// it is given another.
    #[must_use]
    pub fn wall_clock(mut self, clock: impl FnMut() -> Duration + Send + 'static) -> Self {
        self.wall = Box::new(clock);
        self.last_wall = None;
        self
    }

    /// What the feed has watched of the run.
    #[must_use]
    pub fn collector(&self) -> &SimCollector {
        &self.collector
    }

    /// The time of the feed, in virtual milliseconds from the start
    /// of the run: that of the last frame it handed out, or where a
    /// step or a seek has taken it since.
    #[must_use]
    pub fn time_ms(&self) -> u64 {
        self.time_ms
    }

    /// Whether the feed stands still.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// The speed time passes at.
    #[must_use]
    pub fn current_speed(&self) -> Speed {
        self.speed
    }

    /// How many events of the simulation have been carried out.
    #[must_use]
    pub fn events(&self) -> u64 {
        match (&self.runner, &self.result) {
            (Some(runner), _) => runner.events(),
            (None, Some(result)) => result.event_count,
            (None, None) => 0,
        }
    }

    /// How many events the last poll carried out: never more than its
    /// budget allowed.
    #[must_use]
    pub fn last_poll_events(&self) -> u64 {
        self.last_poll_events
    }

    /// The run, while it has not stopped.
    #[must_use]
    pub fn runner(&self) -> Option<&Runner> {
        self.runner.as_ref()
    }

    /// What the run came to, once it has stopped.
    #[must_use]
    pub fn result(&self) -> Option<&SimResult> {
        self.result.as_ref()
    }

    /// The feed, given up for what its run came to; `None` if the run
    /// has not stopped. [`ControlCmd::Stop`] stops it.
    #[must_use]
    pub fn into_result(self) -> Option<SimResult> {
        self.result
    }

    /// The checkpoints the run has taken so far.
    #[must_use]
    pub fn checkpoints(&self) -> &[Checkpoint] {
        match (&self.runner, &self.result) {
            (Some(runner), _) => runner.checkpoints(),
            (None, Some(result)) => &result.checkpoints,
            (None, None) => &[],
        }
    }

    /// The cluster of `world` as it is at `time_ms`, in virtual
    /// milliseconds from the start of the run, with what `collector`
    /// has watched of the run: the input a feed hands out.
    ///
    /// The allocations, the reservations, the health and the queues
    /// are those of the engine's mirror, as of the engine's last
    /// step, and the input's revision is the mirror's. The workloads
    /// that wait are listed longest first. The summary's
    /// fragmentation is that of the run's latest sample, for groups
    /// of eight; `None` until a sample is taken.
    #[must_use]
    pub fn input_of(world: &World, collector: &SimCollector, time_ms: u64) -> FrameInput {
        let mirror = world.runtime.engine().mirror();
        let snapshot = &mirror.snapshot;
        let topology = world.topology();
        let mut input = FrameInput::new(topology.clone());
        input.time_ms = time_ms;
        input.revision = mirror.revision;
        input.allocations = snapshot.allocations().clone();
        input.reservations = snapshot.reservations().clone();
        input.health = Some(
            snapshot
                .health()
                .records()
                .map(|record| (record.component(), record.clone()))
                .collect(),
        );
        input.decisions = collector.decisions(|workload| {
            mirror
                .records
                .get(workload)
                .is_some_and(|(record, _)| record.is_live())
        });

        // Who waits, longest first.
        let now = world.clock.origin().as_millis().saturating_add(time_ms);
        let mut waiting: Vec<(u64, PendingRow)> = mirror
            .records
            .iter()
            .filter(|(_, (record, _))| record.status.is_waiting())
            .map(|(id, (record, _))| {
                let spec = &record.spec;
                let since = spec.submitted_at().as_millis();
                let row = PendingRow {
                    workload: id.clone(),
                    queue: spec.queue().clone(),
                    class: spec.priority_class().clone(),
                    gpus: spec.total_gpus(),
                    waited_ms: now.saturating_sub(since),
                    top_reason: input
                        .decisions
                        .get(id)
                        .and_then(|record| record.top_reasons.first())
                        .map(|reason| reason.code),
                };
                (since, row)
            })
            .collect();
        waiting.sort_by(|a, b| (a.0, &a.1.workload).cmp(&(b.0, &b.1.workload)));
        input.pending = waiting.into_iter().map(|(_, row)| row).collect();

        // The queues, as the API's queue status counts them.
        let mut capacity = GpuDemand::new();
        for gpu in topology.gpus() {
            *capacity.entry(gpu.spec.model().clone()).or_insert(0) += 1;
        }
        let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        input.queues = mirror
            .queue_registry
            .queues()
            .iter()
            .map(|queue| {
                let id = queue.id();
                let submitted = mirror
                    .records
                    .values()
                    .filter(|(record, _)| {
                        matches!(record.status, WorkloadStatus::Submitted)
                            && record.spec.queue() == id
                    })
                    .count();
                let running = mirror
                    .queues
                    .running()
                    .values()
                    .filter(|entry| &entry.queue == id)
                    .count();
                let standing = standing_bp(
                    id,
                    &mirror.history,
                    &mirror.quota,
                    &capacity,
                    &mirror.policy.admission,
                    queue.fair_share_weight(),
                );
                QueueRow {
                    queue: id.clone(),
                    pending: count(mirror.queues.pending_count(id) + submitted),
                    running: count(running),
                    standing_bp: u32::try_from(standing).unwrap_or(u32::MAX),
                }
            })
            .collect();

        let (recent, fragmentation) = collector.with(|seen| {
            (
                seen.recent.iter().cloned().collect(),
                seen.sample.as_ref().map(|sample| sample.fragmentation_bp_8),
            )
        });
        input.recent = recent;
        let (running, committing) = held_gpus(input.allocations.values());
        let down = (0..topology.gpu_count())
            .filter(|index| {
                snapshot.gpu_health(GpuId::new(*index as u32)).0 == Placeability::Excluded
            })
            .count();
        input.summary = SummaryRow {
            gpus_total: count(topology.gpu_count()),
            gpus_running: running,
            gpus_committing: committing,
            gpus_down: count(down),
            pending: count(input.pending.len()),
            fragmentation_bp: fragmentation,
        };
        input
    }

    /// The cluster as it is now, as of `time_ms`; `None` once the run
    /// has stopped and its world is gone.
    fn input_at(&self, time_ms: u64) -> Option<FrameInput> {
        let runner = self.runner.as_ref()?;
        Some(Self::input_of(runner.world(), &self.collector, time_ms))
    }

    /// The run has stopped: the cluster as it was left is read, the
    /// result is made, and the feed has ended.
    fn stopped(&mut self, why: Option<String>) -> Option<FrameInput> {
        let runner = self.runner.take()?;
        let at = runner.world().now_ms().max(self.time_ms);
        let last = Self::input_of(runner.world(), &self.collector, at);
        self.time_ms = at;
        match runner.finish() {
            Ok(result) => {
                let end = end_of(result.stop, &result.violations);
                self.ended = Some(why.or(end));
                self.result = Some(result);
            }
            Err(error) => self.ended = Some(Some(error.to_string())),
        }
        Some(last)
    }

    /// Runs on until every event at or before `target` is carried
    /// out, the budget is spent or the run stops. Carries out at most
    /// `budget.max_events` events, and adds them to the count of the
    /// poll.
    fn run(&mut self, target: u64, budget: PollBudget) -> Ran {
        let begun = Instant::now();
        loop {
            let Some(runner) = self.runner.as_mut() else {
                return Ran::Stopped(None);
            };
            let left = budget.max_events.saturating_sub(self.last_poll_events);
            let late = budget
                .max_wall
                .is_some_and(|longest| begun.elapsed() >= longest);
            // The first batch is run however late it is: a poll gets
            // somewhere.
            if left == 0 || (late && self.last_poll_events > 0) {
                return Ran::Budget;
            }
            let limit = StepLimit::time(target).and_events(left.min(BATCH));
            match runner.step_until(limit) {
                Ok(status) => {
                    self.last_poll_events += status.events;
                    match status.reached {
                        Reached::Time => return Ran::Reached,
                        Reached::Stopped(_) => return Ran::Stopped(self.stopped(None)),
                        Reached::Events | Reached::Wakes => {}
                    }
                }
                Err(error) => {
                    self.runner = None;
                    self.ended = Some(Some(error.to_string()));
                    return Ran::Stopped(None);
                }
            }
        }
    }

    /// Runs the simulation on to `time_ms` — every event at or before
    /// it — within `budget`, whether the feed is paused or not, and
    /// whatever its speed: what a seek forward does.
    ///
    /// [`SourceUpdate::NewInput`], with the cluster as it is at
    /// `time_ms`, once the time is reached; with the cluster as the
    /// run left it, if the run stopped before. [`SourceUpdate::NoChange`]
    /// if the budget was spent first: call again.
    /// [`SourceUpdate::Ended`] if the feed had ended. A time the run
    /// is already past is reached at once, and the input is of where
    /// the run is.
    pub fn run_to(&mut self, time_ms: u64, budget: PollBudget) -> SourceUpdate {
        self.last_poll_events = 0;
        if let Some(end) = &self.ended {
            return SourceUpdate::Ended(end.clone());
        }
        match self.run(time_ms, budget) {
            Ran::Reached => {
                let world_ms = self.runner.as_ref().map_or(0, |r| r.world().now_ms());
                self.time_ms = time_ms.max(world_ms);
                self.credit_us = 0;
                self.pending = None;
                match self.input_at(self.time_ms) {
                    Some(input) => SourceUpdate::NewInput(input),
                    None => SourceUpdate::NoChange,
                }
            }
            Ran::Budget => SourceUpdate::NoChange,
            Ran::Stopped(Some(last)) => SourceUpdate::NewInput(last),
            Ran::Stopped(None) => SourceUpdate::Ended(self.ended.clone().flatten()),
        }
    }

    /// The time on the wall since the last poll, and takes this one
    /// as the last.
    fn tick(&mut self) -> Duration {
        let now = (self.wall)();
        let since = self
            .last_wall
            .map_or(Duration::ZERO, |last| now.saturating_sub(last));
        self.last_wall = Some(now);
        since
    }
}

impl FrameSource for SimFeed {
    fn poll(&mut self, budget: PollBudget) -> SourceUpdate {
        self.last_poll_events = 0;
        let since = self.tick();
        // What a step led to goes out first, whatever else is so.
        if let Some(input) = self.pending.take() {
            return SourceUpdate::NewInput(input);
        }
        if let Some(end) = &self.ended {
            return SourceUpdate::Ended(end.clone());
        }
        if self.paused {
            return SourceUpdate::NoChange;
        }

        // The frame to run to: the next, or at a speed the latest
        // that is due.
        let every = self.frame_every_ms;
        let next = (self.time_ms / every + 1).saturating_mul(every);
        let target = match self.speed {
            Speed::Max => next,
            Speed::PerSecond(rate) => {
                // Time on the wall earns virtual time; no more is
                // kept than a second's worth, or a frame's, so that a
                // feed that was not polled for a while does not race.
                let earned = since.as_micros().saturating_mul(u128::from(rate)) / 1_000;
                let most = u128::from(rate.max(every)).saturating_mul(1_000);
                self.credit_us = self.credit_us.saturating_add(earned).min(most);
                let allowed = self
                    .time_ms
                    .saturating_add(u64::try_from(self.credit_us / 1_000).unwrap_or(u64::MAX));
                let due = allowed / every * every;
                if due < next {
                    return SourceUpdate::NoChange;
                }
                due
            }
        };
        match self.run(target, budget) {
            Ran::Reached => {
                let spent = u128::from(target - self.time_ms).saturating_mul(1_000);
                self.credit_us = self.credit_us.saturating_sub(spent);
                self.time_ms = target;
                match self.input_at(target) {
                    Some(input) => SourceUpdate::NewInput(input),
                    None => SourceUpdate::NoChange,
                }
            }
            Ran::Budget => SourceUpdate::NoChange,
            Ran::Stopped(Some(last)) => SourceUpdate::NewInput(last),
            Ran::Stopped(None) => SourceUpdate::Ended(self.ended.clone().flatten()),
        }
    }

    fn controls(&self) -> SourceControls {
        SourceControls {
            pause: true,
            step: true,
            speed: true,
            seek: false,
            stop: true,
        }
    }

    fn control(&mut self, cmd: ControlCmd) -> Result<()> {
        match cmd {
            ControlCmd::Pause => self.paused = true,
            ControlCmd::Resume => {
                self.paused = false;
                // Time that passed on the wall while it stood still
                // is not made up for.
                self.credit_us = 0;
                self.last_wall = None;
            }
            ControlCmd::SetSpeed(speed) => {
                self.speed = speed;
                self.credit_us = 0;
            }
            ControlCmd::Step(kind) => {
                self.paused = true;
                let Some(runner) = self.runner.as_mut() else {
                    return Err(VizError::Sim("the run has ended".to_owned()));
                };
                let limit = match kind {
                    StepKind::Event => StepLimit::events(1),
                    StepKind::Cycle => StepLimit::wakes(1),
                };
                let status = runner.step_until(limit).map_err(sim_error)?;
                self.pending = if status.stopped().is_some() {
                    self.stopped(None)
                } else {
                    self.time_ms = self.time_ms.max(status.time_ms);
                    self.input_at(self.time_ms)
                };
            }
            ControlCmd::Seek(_) => {
                return Err(VizError::Sim(
                    "a simulation runs forward only; to go back, keep its frames in a History"
                        .to_owned(),
                ));
            }
            ControlCmd::Stop => {
                if self.runner.is_some() {
                    // What it was stopped at is not shown again.
                    let _ = self.stopped(None);
                }
                self.pending = None;
                self.ended.get_or_insert(None);
            }
        }
        Ok(())
    }

    fn topology(&self) -> Arc<Topology> {
        self.topology.clone()
    }

    fn mode(&self) -> SourceMode {
        SourceMode::Simulation
    }

    fn current_speed(&self) -> Option<Speed> {
        Some(self.speed)
    }

    fn is_paused(&self) -> bool {
        self.paused
    }

    fn describe(&self) -> String {
        let speed = match self.speed {
            Speed::Max => "as fast as possible".to_owned(),
            Speed::PerSecond(rate) => format!("{rate} ms a second"),
        };
        let state = match (&self.ended, self.paused) {
            (Some(_), _) => "ended",
            (None, true) => "paused",
            (None, false) => "running",
        };
        format!(
            "simulation {}: {} of {} ms, {state}, {speed}",
            self.name, self.time_ms, self.horizon_ms
        )
    }
}

// ---------------------------------------------------------------------
// The replay
// ---------------------------------------------------------------------

/// A recorded simulation, run again. See
/// [the module documentation](self#the-replay).
#[derive(Debug)]
pub struct ReplayFeed {
    file: ReplayFile,
    /// Faults of its own, by the number of events after which each is
    /// carried out.
    injections: Vec<(u64, FaultEvent)>,
    feed: SimFeed,
    topology: Arc<Topology>,
    /// How many of the run's checkpoints agree with the recording's.
    verified: usize,
    /// The time a seek is on its way to.
    seeking: Option<u64>,
    /// Why the replay has ended, once it has.
    ended: Option<Option<String>>,
    restarts: u64,
}

impl ReplayFeed {
    /// A replay of the run `file` records, from its start: a frame
    /// for every virtual second, as fast as it is polled.
    ///
    /// # Errors
    ///
    /// [`VizError::Sim`] if the file does not
    /// [validate](ReplayFile::validate), or its scenario's world
    /// cannot be built.
    pub fn new(file: ReplayFile) -> Result<Self> {
        file.validate().map_err(sim_error)?;
        let feed = Self::start(&file, &[])?;
        Ok(Self {
            topology: feed.topology(),
            file,
            injections: Vec::new(),
            feed,
            verified: 0,
            seeking: None,
            ended: None,
            restarts: 0,
        })
    }

    /// A feed of the file's scenario from time 0, taking checkpoints
    /// as often as the recording did.
    fn start(file: &ReplayFile, injections: &[(u64, FaultEvent)]) -> Result<SimFeed> {
        let mut runner = Runner::new(file.scenario.clone())
            .map_err(sim_error)?
            .checkpoint_every(file.checkpoint_every);
        for (after, fault) in injections {
            runner = runner.inject(*after, fault.clone());
        }
        Ok(SimFeed::from_runner(runner))
    }

    /// The replay, with a fault of its own: `fault` is carried out
    /// once `after_events` events have been, as
    /// [`Runner::inject`] does. The replay then parts from the
    /// recording there, and ends saying so at the next checkpoint:
    /// for seeing that it does. To be called before the first poll.
    ///
    /// # Errors
    ///
    /// [`VizError::Sim`] if the scenario's world cannot be built
    /// again.
    pub fn inject(mut self, after_events: u64, fault: FaultEvent) -> Result<Self> {
        self.injections.push((after_events, fault));
        self.restart()?;
        self.restarts = 0;
        Ok(self)
    }

    /// The replay, with a frame every `ms` virtual milliseconds.
    #[must_use]
    pub fn frame_every_ms(mut self, ms: u64) -> Self {
        self.feed = self.feed.frame_every_ms(ms);
        self
    }

    /// The replay, with time passing at `speed`.
    #[must_use]
    pub fn speed(mut self, speed: Speed) -> Self {
        self.feed = self.feed.speed(speed);
        self
    }

    /// The replay, paused from the start or not.
    #[must_use]
    pub fn paused(mut self, paused: bool) -> Self {
        self.feed = self.feed.paused(paused);
        self
    }

    /// The recording.
    #[must_use]
    pub fn file(&self) -> &ReplayFile {
        &self.file
    }

    /// The time of the replay, in virtual milliseconds from the start
    /// of the run.
    #[must_use]
    pub fn time_ms(&self) -> u64 {
        self.feed.time_ms()
    }

    /// How many of the recording's checkpoints the replay has come
    /// to and agreed with, since it last started from time 0.
    #[must_use]
    pub fn checkpoints_verified(&self) -> usize {
        self.verified
    }

    /// How often the replay has started again from time 0 to go
    /// back: each time, it ran again everything up to the time
    /// sought.
    #[must_use]
    pub fn restarts(&self) -> u64 {
        self.restarts
    }

    /// How many events of the simulation the last poll carried out.
    #[must_use]
    pub fn last_poll_events(&self) -> u64 {
        self.feed.last_poll_events()
    }

    /// Starts the run again from time 0, as it is set: its frames,
    /// its speed, paused or not.
    fn restart(&mut self) -> Result<()> {
        let feed = Self::start(&self.file, &self.injections)?
            .frame_every_ms(self.feed.frame_every_ms)
            .speed(self.feed.speed)
            .paused(self.feed.paused);
        self.feed = feed;
        self.verified = 0;
        self.restarts += 1;
        Ok(())
    }

    /// Holds the checkpoints the run has taken since the last look
    /// against the recording's, and says what differs if something
    /// does.
    fn verify(&mut self) -> Option<String> {
        let taken = self.feed.checkpoints();
        while let Some(got) = taken.get(self.verified) {
            match self.file.checkpoints.get(self.verified) {
                Some(want) if want == got => self.verified += 1,
                Some(want) => {
                    return Some(format!(
                        "the replay parts from the recording at checkpoint {}: after {} events \
                         at {} ms the log's digest is {:016x}, and the recording has {:016x} \
                         after {} events at {} ms",
                        self.verified,
                        got.event_index,
                        got.time_ms,
                        got.digest,
                        want.digest,
                        want.event_index,
                        want.time_ms,
                    ))
                }
                None => {
                    return Some(format!(
                        "the replay parts from the recording: the recording ends after {} \
                         events, and the replay goes on to event {} at {} ms",
                        self.file.event_count, got.event_index, got.time_ms
                    ))
                }
            }
        }
        // At its end, it has come as far as the recording.
        let result = self.feed.result()?;
        if let Some(missed) = self.file.checkpoints.get(self.verified) {
            return Some(format!(
                "the replay parts from the recording: it stopped after {} events at {} ms, and \
                 the recording goes on to event {} at {} ms",
                result.event_count, result.end_ms, missed.event_index, missed.time_ms
            ));
        }
        None
    }

    /// What `update` of the feed underneath is, once the run is held
    /// against the recording: the same, or the end if the two part.
    fn checked(&mut self, mut update: SourceUpdate) -> SourceUpdate {
        if let Some(parted) = self.verify() {
            self.ended = Some(Some(parted.clone()));
            return SourceUpdate::Ended(Some(parted));
        }
        match &mut update {
            // One cluster for as long as the replay lives, however
            // often it started again.
            SourceUpdate::NewInput(input) => input.topology = self.topology.clone(),
            SourceUpdate::Ended(end) => self.ended = Some(end.clone()),
            SourceUpdate::NoChange => {}
        }
        update
    }
}

impl FrameSource for ReplayFeed {
    fn poll(&mut self, budget: PollBudget) -> SourceUpdate {
        if let Some(end) = &self.ended {
            return SourceUpdate::Ended(end.clone());
        }
        let Some(target) = self.seeking else {
            let update = self.feed.poll(budget);
            return self.checked(update);
        };
        let update = self.feed.run_to(target, budget);
        if !matches!(update, SourceUpdate::NoChange) {
            self.seeking = None;
        }
        self.checked(update)
    }

    fn controls(&self) -> SourceControls {
        SourceControls {
            pause: true,
            step: true,
            speed: true,
            seek: true,
            stop: true,
        }
    }

    fn control(&mut self, cmd: ControlCmd) -> Result<()> {
        match cmd {
            ControlCmd::Seek(time_ms) => {
                if self.ended.as_ref().is_some_and(Option::is_some) {
                    return Err(VizError::Sim(
                        "the replay has parted from its recording".to_owned(),
                    ));
                }
                // Behind where the run is — or the run is over, and
                // its world gone — it starts again from time 0.
                let world_ms = self.feed.runner().map(|runner| runner.world().now_ms());
                if world_ms.is_none_or(|now| time_ms < now) {
                    self.restart()?;
                }
                self.ended = None;
                self.seeking = Some(time_ms);
                Ok(())
            }
            ControlCmd::Stop => {
                self.seeking = None;
                self.ended.get_or_insert(None);
                self.feed.control(ControlCmd::Stop)
            }
            ControlCmd::Step(_) => {
                self.seeking = None;
                self.feed.control(cmd)
            }
            ControlCmd::Pause | ControlCmd::Resume | ControlCmd::SetSpeed(_) => {
                self.feed.control(cmd)
            }
        }
    }

    fn topology(&self) -> Arc<Topology> {
        self.topology.clone()
    }

    fn mode(&self) -> SourceMode {
        SourceMode::Replay
    }

    fn current_speed(&self) -> Option<Speed> {
        Some(self.feed.speed)
    }

    fn is_paused(&self) -> bool {
        self.feed.paused
    }

    fn describe(&self) -> String {
        let seeking = self
            .seeking
            .map_or_else(String::new, |to| format!(", seeking {to} ms"));
        format!(
            "replay of {}: {} of {} checkpoints agree{seeking}",
            self.feed.describe(),
            self.verified,
            self.file.checkpoints.len(),
        )
    }
}

// ---------------------------------------------------------------------
// The live server
// ---------------------------------------------------------------------

/// The settings of a [`LiveFeed`].
#[derive(Clone, Debug)]
pub struct LiveFeedConfig {
    /// The server, and how to reach it. The feed reads what only an
    /// administrator may, so the token must be one's.
    pub client: ClientConfig,
    /// How often the allocations, the reservations, the workloads and
    /// the queues are read afresh, in milliseconds.
    pub refresh_ms: u64,
    /// How many items a page of a listing asks for; zero for the
    /// server's default.
    pub page_size: u32,
    /// How long [`LiveFeed::start`] waits for the server's topology.
    pub connect_timeout: Duration,
    /// After how many refreshes in a row that failed the feed ends.
    pub max_failures: u32,
}

impl LiveFeedConfig {
    /// The settings for the server `client` reaches: a refresh every
    /// second, pages of 500, ten seconds to connect, and the end
    /// after three refreshes in a row that failed.
    #[must_use]
    pub fn new(client: ClientConfig) -> Self {
        Self {
            client,
            refresh_ms: 1_000,
            page_size: 500,
            connect_timeout: Duration::from_secs(10),
            max_failures: 3,
        }
    }
}

/// What the feed's thread hands to whoever polls.
enum LiveMessage {
    /// The cluster at a new moment, and how the feed is doing.
    Input(Box<FrameInput>, SourceStatus),
    /// The feed has ended.
    Ended(Option<String>),
}

/// How many inputs may wait in the channel for a poll. One that finds
/// it full is not sent: the next refresh is of a later moment.
const CHANNEL: usize = 8;

/// How often what the streams brought is handed on between two
/// refreshes.
const FLUSH: Duration = Duration::from_millis(100);

/// A topsched server, followed. See
/// [the module documentation](self#the-live-server).
pub struct LiveFeed {
    topology: Arc<Topology>,
    endpoint: String,
    /// `None` once the feed is dropped: the thread's sends then fail,
    /// and it stops.
    inputs: Option<Receiver<LiveMessage>>,
    stop: tokio::sync::watch::Sender<bool>,
    thread: Option<JoinHandle<()>>,
    status: SourceStatus,
    revision: u64,
    ended: Option<Option<String>>,
}

impl fmt::Debug for LiveFeed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveFeed")
            .field("endpoint", &self.endpoint)
            .field("status", &self.status)
            .field("revision", &self.revision)
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

fn client_error(error: impl fmt::Display) -> VizError {
    VizError::Client(error.to_string())
}

/// The time on this machine's clock, in milliseconds since 1970.
fn wall_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
        })
}

/// What the feed's thread knows of the server.
struct LiveWorker {
    client: RuntimeClient,
    config: LiveFeedConfig,
    topology: Arc<Topology>,
    /// The latest decision about every workload that waits or holds
    /// GPUs.
    decisions: BTreeMap<WorkloadId, DecisionRecord>,
    shared: Option<Arc<BTreeMap<WorkloadId, DecisionRecord>>>,
    recent: VecDeque<EventRow>,
    status: SourceStatus,
    /// The input of the last refresh.
    last: Option<FrameInput>,
    /// Whether the streams have brought something since an input was
    /// handed on.
    dirty: bool,
    failures: u32,
}

/// What a refresh read.
struct Refreshed {
    input: FrameInput,
    /// The workloads that wait or hold GPUs.
    live: BTreeSet<WorkloadId>,
}

impl LiveWorker {
    fn row(&mut self, kind: EventKind, workload: Option<WorkloadId>, text: String) {
        if self.recent.len() >= MAX_RECENT_EVENTS {
            self.recent.pop_front();
        }
        self.recent.push_back(EventRow {
            time_ms: wall_ms(),
            kind,
            workload,
            text,
        });
        self.dirty = true;
    }

    fn gap(&mut self, stream: GapStream, from: u64, to: u64) {
        self.status.gaps += 1;
        self.status.last_gap = Some(Gap { stream, from, to });
        let name = match stream {
            GapStream::Notices => "notices",
            GapStream::Decisions => "decisions",
        };
        self.row(
            EventKind::Warning,
            None,
            format!("gap: the {name} of cycles {from} to {to} were missed"),
        );
    }

    fn notice(&mut self, item: NoticeItem) {
        match item {
            NoticeItem::Notice(_, notice) => {
                let (workload, text) = notice_row(&notice);
                self.row(notice_kind(&notice), workload, text);
            }
            NoticeItem::Gap { from, to } => self.gap(GapStream::Notices, from, to),
        }
    }

    fn decision(&mut self, item: DecisionItem) {
        match item {
            DecisionItem::Decision(record) => {
                self.row(
                    EventKind::Decision,
                    record.workload.clone(),
                    decision_text(&record),
                );
                if take_decision(&mut self.decisions, &record) {
                    self.shared = None;
                }
            }
            DecisionItem::Gap { from, to } => self.gap(GapStream::Decisions, from, to),
        }
    }

    /// Every item of `pages`, and the store revision the server read
    /// the listing at.
    async fn listed<T>(
        mut pages: topsched_runtime::client::Pages<T>,
    ) -> core::result::Result<(Vec<T>, Option<Revision>), ClientError> {
        let mut items = Vec::new();
        while let Some(page) = pages.next_page().await? {
            items.extend(page);
        }
        Ok((items, pages.revision()))
    }

    /// Reads the cluster afresh: of one revision, if the server
    /// stands still long enough.
    async fn read(&self) -> core::result::Result<Refreshed, ClientError> {
        let page = self.config.page_size;
        let mut tries = 0;
        loop {
            tries += 1;
            let (allocations, revision) = Self::listed(
                self.client
                    .allocations(AllocationFilters::default())
                    .page_size(page),
            )
            .await?;
            let (reservations, reserved_at) =
                Self::listed(self.client.reservations().page_size(page)).await?;
            let filter = WorkloadFilters {
                phases: [WorkloadPhase::Pending, WorkloadPhase::Running].into(),
                ..WorkloadFilters::default()
            };
            let (workloads, waiting_at) =
                Self::listed(self.client.workloads(filter).page_size(page)).await?;
            // The three lists are of one moment if the store did not
            // move between the first and the last of them; if it
            // did, they are read again, and after three times taken
            // as they are, at the revision of the allocations.
            let moved = reserved_at != revision || waiting_at != revision;
            if moved && tries < 3 {
                continue;
            }
            let queues: BTreeSet<QueueId> = workloads
                .iter()
                .map(|view| view.spec.queue().clone())
                .collect();
            let mut queue_rows = Vec::with_capacity(queues.len());
            for queue in queues {
                match self.client.queue_status(&queue).await {
                    Ok(status) => queue_rows.push(QueueRow {
                        queue,
                        pending: status.pending,
                        running: status.running,
                        standing_bp: u32::try_from(status.standing_bp).unwrap_or(u32::MAX),
                    }),
                    // A queue that went between two calls.
                    Err(ClientError::NotFound { .. }) => {}
                    Err(error) => return Err(error),
                }
            }
            let after = self.client.cluster_status().await?;

            // The server's time, as far as it says it: when it last
            // ran a cycle.
            let now = wall_ms();
            let server_now = after.last_cycle_at.map_or(now, |at| at.as_millis());
            let mut live: BTreeSet<WorkloadId> = allocations
                .iter()
                .filter(|allocation| !allocation.state().is_terminal())
                .map(|allocation| allocation.workload().clone())
                .collect();
            let mut waiting: Vec<(u64, PendingRow)> = Vec::new();
            for view in &workloads {
                live.insert(view.spec.id().clone());
                if view.status.phase != WorkloadPhase::Pending {
                    continue;
                }
                let since = view
                    .status
                    .pending_since
                    .unwrap_or(view.spec.submitted_at())
                    .as_millis();
                let top_reason: Option<ReasonCode> = view
                    .status
                    .last_reasons
                    .reasons()
                    .first()
                    .map(|reason| reason.code);
                waiting.push((
                    since,
                    PendingRow {
                        workload: view.spec.id().clone(),
                        queue: view.spec.queue().clone(),
                        class: view.spec.priority_class().clone(),
                        gpus: view.spec.total_gpus(),
                        waited_ms: server_now.saturating_sub(since),
                        top_reason,
                    },
                ));
            }
            waiting.sort_by(|a, b| (a.0, &a.1.workload).cmp(&(b.0, &b.1.workload)));

            let mut input = FrameInput::new(self.topology.clone());
            input.time_ms = now;
            // The revision the allocations were read at; of a server
            // that does not say, the one its mirror is at.
            input.revision = revision.unwrap_or(after.mirror_revision);
            let (running, committing) = held_gpus(allocations.iter());
            input.allocations = Arc::new(
                allocations
                    .into_iter()
                    .map(|allocation| (allocation.id().clone(), allocation))
                    .collect(),
            );
            input.reservations = Arc::new(
                reservations
                    .into_iter()
                    .map(|reservation| (reservation.id().clone(), reservation))
                    .collect(),
            );
            // The API lists no health records: see the module
            // documentation.
            input.health = None;
            input.pending = waiting.into_iter().map(|(_, row)| row).collect();
            input.queues = queue_rows;
            input.summary = SummaryRow {
                gpus_total: after.topology.gpu_count,
                gpus_running: running,
                gpus_committing: committing,
                gpus_down: 0,
                pending: after.pending,
                fragmentation_bp: None,
            };
            return Ok(Refreshed { input, live });
        }
    }

    /// The input of the last refresh, with the events and the
    /// decisions as they are now.
    fn current(&mut self) -> Option<FrameInput> {
        let mut input = self.last.clone()?;
        input.recent = self.recent.iter().cloned().collect();
        let decisions = &self.decisions;
        input.decisions = self
            .shared
            .get_or_insert_with(|| Arc::new(decisions.clone()))
            .clone();
        Some(input)
    }

    /// Hands the current input to whoever polls, if there is room for
    /// it. `false` if nobody polls any more.
    fn hand_on(&mut self, out: &SyncSender<LiveMessage>) -> bool {
        let Some(input) = self.current() else {
            return true;
        };
        match out.try_send(LiveMessage::Input(Box::new(input), self.status)) {
            Ok(()) => {
                self.dirty = false;
                true
            }
            // Nobody has polled for a while: a later input is of a
            // later moment.
            Err(TrySendError::Full(_)) => true,
            Err(TrySendError::Disconnected(_)) => false,
        }
    }

    /// A refresh: reads the cluster, and takes what it read as the
    /// latest. An error is counted, and returned once there have been
    /// too many in a row.
    async fn refresh(&mut self) -> core::result::Result<(), String> {
        let begun = Instant::now();
        let read = self.read().await;
        self.status.lagging = begun.elapsed() > Duration::from_millis(self.config.refresh_ms);
        match read {
            Ok(refreshed) => {
                self.failures = 0;
                let before = self.decisions.len();
                self.decisions
                    .retain(|workload, _| refreshed.live.contains(workload));
                if self.decisions.len() != before {
                    self.shared = None;
                }
                self.last = Some(refreshed.input);
                self.dirty = true;
                Ok(())
            }
            Err(error) => {
                self.failures += 1;
                self.row(
                    EventKind::Warning,
                    None,
                    format!("a refresh failed: {error}"),
                );
                if self.failures >= self.config.max_failures.max(1) {
                    return Err(format!(
                        "the server does not answer: {} refreshes in a row failed, the last \
                         with: {error}",
                        self.failures
                    ));
                }
                Ok(())
            }
        }
    }
}

/// What a stream brought.
enum Wire {
    Notice(NoticeItem),
    Decision(DecisionItem),
    /// The stream has ended for good, with the error it ended with.
    Closed(&'static str, Option<String>),
}

/// The feed's thread: connects, reads the topology, and then follows
/// the server until it is told to stop, nobody polls any more, or the
/// server is gone.
async fn follow(
    config: LiveFeedConfig,
    connected: Option<RuntimeClient>,
    started: SyncSender<core::result::Result<Arc<Topology>, String>>,
    out: SyncSender<LiveMessage>,
    mut stop: tokio::sync::watch::Receiver<bool>,
) {
    let setup = async {
        let client = match connected {
            Some(client) => client,
            None => RuntimeClient::connect(config.client.clone())
                .await
                .map_err(|error| format!("connecting: {error}"))?,
        };
        let spec = client
            .topology_spec()
            .await
            .map_err(|error| format!("reading the topology: {error}"))?;
        let topology =
            from_spec(&spec).map_err(|error| format!("building the topology: {error}"))?;
        // The streams are opened before the first refresh, so that
        // nothing between the two is missed.
        let notices = client
            .notices(None)
            .await
            .map_err(|error| format!("following the notices: {error}"))?;
        let decisions = client
            .decisions(DecisionFilter::default())
            .await
            .map_err(|error| format!("following the decisions: {error}"))?;
        Ok::<_, String>((client, Arc::new(topology), notices, decisions))
    };
    let (client, topology, mut notices, mut decisions) = tokio::select! {
        biased;
        _ = stop.changed() => return,
        made = setup => match made {
            Ok(made) => made,
            Err(error) => {
                let _ = started.send(Err(error));
                return;
            }
        },
    };
    if started.send(Ok(topology.clone())).is_err() {
        return;
    }

    // Each stream on a task of its own, so that none is dropped
    // half-way through opening itself again.
    let (wire, mut wired) = tokio::sync::mpsc::channel::<Wire>(1_024);
    let to = wire.clone();
    tokio::spawn(async move {
        loop {
            let item = match notices.next().await {
                Some(Ok(item)) => Wire::Notice(item),
                Some(Err(error)) => Wire::Closed("notices", Some(error.to_string())),
                None => Wire::Closed("notices", None),
            };
            let closed = matches!(item, Wire::Closed(..));
            if to.send(item).await.is_err() || closed {
                break;
            }
        }
    });
    tokio::spawn(async move {
        loop {
            let item = match decisions.next().await {
                Some(Ok(item)) => Wire::Decision(item),
                Some(Err(error)) => Wire::Closed("decisions", Some(error.to_string())),
                None => Wire::Closed("decisions", None),
            };
            let closed = matches!(item, Wire::Closed(..));
            if wire.send(item).await.is_err() || closed {
                break;
            }
        }
    });

    let mut worker = LiveWorker {
        client,
        topology,
        decisions: BTreeMap::new(),
        shared: None,
        recent: VecDeque::new(),
        status: SourceStatus::default(),
        last: None,
        dirty: false,
        failures: 0,
        config,
    };
    let every = Duration::from_millis(worker.config.refresh_ms.max(1));
    let mut refresh = tokio::time::interval(every);
    refresh.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut flush = tokio::time::interval(FLUSH.min(every));
    flush.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let ended = loop {
        tokio::select! {
            biased;
            _ = stop.changed() => break None,
            brought = wired.recv() => match brought {
                Some(Wire::Notice(item)) => {
                    let gap = matches!(item, NoticeItem::Gap { .. });
                    worker.notice(item);
                    if gap {
                        refresh.reset_immediately();
                    }
                }
                Some(Wire::Decision(item)) => {
                    let gap = matches!(item, DecisionItem::Gap { .. });
                    worker.decision(item);
                    if gap {
                        refresh.reset_immediately();
                    }
                }
                Some(Wire::Closed(stream, error)) => break Some(Some(match error {
                    Some(error) => format!("the stream of {stream} ended: {error}"),
                    None => format!("the stream of {stream} ended"),
                })),
                None => break Some(Some("the streams ended".to_owned())),
            },
            _ = refresh.tick() => {
                let refreshed = tokio::select! {
                    biased;
                    _ = stop.changed() => break None,
                    refreshed = worker.refresh() => refreshed,
                };
                if let Err(gone) = refreshed {
                    break Some(Some(gone));
                }
                if !worker.hand_on(&out) {
                    return;
                }
            }
            _ = flush.tick(), if worker.dirty => {
                if !worker.hand_on(&out) {
                    return;
                }
            }
        }
    };
    // The end is waited for: whoever polls is to hear of it. If
    // nobody does any more, the send fails and that is all.
    let _ = out.send(LiveMessage::Ended(ended.flatten()));
}

impl LiveFeed {
    /// Starts following the server `config` reaches: connects, reads
    /// the topology, and returns once it has it, with the feed's
    /// thread running.
    ///
    /// # Errors
    ///
    /// [`VizError::Client`] if the server cannot be reached, its
    /// topology cannot be read or built — the token must be an
    /// administrator's — or the streams cannot be opened, within
    /// [`connect_timeout`](LiveFeedConfig::connect_timeout).
    /// [`VizError::Io`] if the thread or its runtime cannot be
    /// started.
    pub fn start(config: LiveFeedConfig) -> Result<Self> {
        Self::spawn(config, None)
    }

    /// Starts following the server `client` is connected to, as
    /// [`start`](Self::start) does for one it connects to itself. Of
    /// `config`, the client's settings are not looked at but for the
    /// endpoint, which is what the feed calls the server.
    ///
    /// The feed uses the client from its own thread. The runtime the
    /// client was connected on must go on running for as long as the
    /// feed lives: a client's connection is driven by a task of that
    /// runtime. A caller on a multi-threaded runtime need do nothing;
    /// one that blocks a single-threaded runtime's only thread on the
    /// feed starves the connection.
    ///
    /// # Errors
    ///
    /// As [`start`](Self::start), but for connecting.
    pub fn with_client(client: RuntimeClient, mut config: LiveFeedConfig) -> Result<Self> {
        config.client.endpoint = client.endpoint().to_owned();
        Self::spawn(config, Some(client))
    }

    fn spawn(config: LiveFeedConfig, connected: Option<RuntimeClient>) -> Result<Self> {
        let endpoint = config.client.endpoint.clone();
        let timeout = config.connect_timeout;
        let (started, starting) = std::sync::mpsc::sync_channel(1);
        let (out, inputs) = std::sync::mpsc::sync_channel(CHANNEL);
        let (stop, stopping) = tokio::sync::watch::channel(false);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let thread = std::thread::Builder::new()
            .name("topsched-viz-live".to_owned())
            .spawn(move || runtime.block_on(follow(config, connected, started, out, stopping)))?;
        let failed = match starting.recv_timeout(timeout) {
            Ok(Ok(topology)) => {
                return Ok(Self {
                    topology,
                    endpoint,
                    inputs: Some(inputs),
                    stop,
                    thread: Some(thread),
                    status: SourceStatus::default(),
                    revision: 0,
                    ended: None,
                })
            }
            Ok(Err(error)) => client_error(error),
            Err(RecvTimeoutError::Timeout) => client_error(format!(
                "the server's topology was not read within {} ms",
                timeout.as_millis()
            )),
            Err(RecvTimeoutError::Disconnected) => {
                client_error("the feed's thread stopped before it started")
            }
        };
        // The thread is told to stop, and is gone before this returns.
        let _ = stop.send(true);
        drop(inputs);
        let _ = thread.join();
        Err(failed)
    }

    /// The revision of the latest input a poll handed out: the one
    /// the server's store was at when the input's allocations were
    /// listed.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }
}

impl Drop for LiveFeed {
    fn drop(&mut self) {
        let _ = self.stop.send(true);
        // With the receiver gone, a send the thread waits in fails.
        self.inputs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl FrameSource for LiveFeed {
    /// The latest input the feed's thread has handed over, of at most
    /// `budget.max_events` that wait: a poll that comes seldom skips
    /// to the present.
    fn poll(&mut self, budget: PollBudget) -> SourceUpdate {
        if let Some(end) = &self.ended {
            return SourceUpdate::Ended(end.clone());
        }
        let Some(inputs) = &self.inputs else {
            return SourceUpdate::Ended(None);
        };
        let mut latest = None;
        for _ in 0..budget.max_events.max(1) {
            match inputs.try_recv() {
                Ok(LiveMessage::Input(input, status)) => {
                    self.status = status;
                    latest = Some(*input);
                }
                Ok(LiveMessage::Ended(why)) => {
                    self.ended = Some(why);
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.ended = Some(Some("the feed's thread stopped".to_owned()));
                    break;
                }
            }
        }
        match (latest, &self.ended) {
            // What came before the end is shown first.
            (Some(input), _) => {
                self.revision = input.revision.get();
                SourceUpdate::NewInput(input)
            }
            (None, Some(end)) => SourceUpdate::Ended(end.clone()),
            (None, None) => SourceUpdate::NoChange,
        }
    }

    fn controls(&self) -> SourceControls {
        SourceControls {
            stop: true,
            ..SourceControls::default()
        }
    }

    fn control(&mut self, cmd: ControlCmd) -> Result<()> {
        match cmd {
            ControlCmd::Stop => {
                let _ = self.stop.send(true);
                self.ended.get_or_insert(None);
                Ok(())
            }
            other => Err(VizError::Client(format!(
                "a live server cannot be told to {other:?}: its time is its own"
            ))),
        }
    }

    fn topology(&self) -> Arc<Topology> {
        self.topology.clone()
    }

    fn mode(&self) -> SourceMode {
        SourceMode::Live
    }

    fn describe(&self) -> String {
        let mut text = format!("live {} at revision {}", self.endpoint, self.revision);
        if self.status.lagging {
            text.push_str(", lagging");
        }
        if let Some(gap) = self.status.last_gap {
            text.push_str(&format!(", gap in cycles {} to {}", gap.from, gap.to));
        }
        if self.ended.is_some() {
            text.push_str(", ended");
        }
        text
    }

    fn status(&self) -> SourceStatus {
        self.status
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_can_be_sent_to_another_thread() {
        fn sent<T: Send>() {}
        sent::<SimFeed>();
        sent::<ReplayFeed>();
        sent::<LiveFeed>();
        sent::<Box<dyn FrameSource>>();
    }

    #[test]
    fn a_budget_is_events_and_perhaps_a_time() {
        let budget = PollBudget::default();
        assert_eq!(
            (budget.max_events, budget.max_wall),
            (2_000, Some(Duration::from_millis(10)))
        );
        assert_eq!(PollBudget::events(7).max_wall, None);
        let within = PollBudget::events(7).within(Duration::from_millis(3));
        assert_eq!(
            (within.max_events, within.max_wall),
            (7, Some(Duration::from_millis(3)))
        );
    }

    #[test]
    fn a_run_that_came_to_its_end_ended_without_a_message() {
        for reason in [
            StopReason::Horizon,
            StopReason::Exhausted,
            StopReason::AllDone,
            StopReason::Interrupted,
        ] {
            assert_eq!(end_of(reason, &[]), None);
        }
        assert!(end_of(StopReason::MaxEvents, &[])
            .unwrap()
            .contains("most events"));
        assert!(end_of(StopReason::Violation, &[])
            .unwrap()
            .contains("invariant"));
    }
}
