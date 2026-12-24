//! What the tests of the terminal UI share: clusters with something
//! on them, the same every time, and screens as text.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;

use topsched_runtime::testing::ClusterPreset;
use topsched_testkit::gen::{allocation_of, health_noise, occupancy, OccupancyPattern};
use topsched_testkit::{Rng, Seed};
use topsched_viz::model::{
    EventKind, EventRow, Frame, FrameInput, JobSlots, Layout, PendingRow, QueueRow, ReasonCode,
    SourceControls, SourceMode, Speed, WorkloadId,
};
use topsched_viz::topsched_core::cycle::{DecisionKind, DecisionRecord};
use topsched_viz::topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_viz::topsched_core::model::ids::{
    AllocationId, Attempt, Epoch, GpuId, ReservationId, Revision, Timestamp,
};
use topsched_viz::topsched_core::model::reasons::Reason;
use topsched_viz::topsched_core::model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_viz::topsched_core::model::topology::TopologyLevel;
use topsched_viz::topsched_core::placement::{ScoreBreakdown, ScoreTerm};
use topsched_viz::topsched_core::topology::loader::from_spec;
use topsched_viz::topsched_core::topology::Topology;
use topsched_viz::tui::{draw, AppState, SourceInfo, Theme, ThemeMode};

/// The cluster of a preset.
pub fn preset(cluster: ClusterPreset) -> Arc<Topology> {
    Arc::new(from_spec(&cluster.topology_spec()).expect("a preset is legal"))
}

fn workload(name: &str) -> WorkloadId {
    name.parse().expect("a legal ID")
}

fn event(time_ms: u64, kind: EventKind, about: Option<&str>, text: &str) -> EventRow {
    EventRow {
        time_ms,
        kind,
        workload: about.map(workload),
        text: text.to_owned(),
    }
}

/// `topology` at twelve minutes past the start of a run, about
/// `occupancy_bp` of it held: jobs running, on their way and leaving,
/// one with a spare; hardware out of service; a reservation; twelve
/// workloads that wait, for every reason there is; three queues; and
/// a log of everything that can be in one. The same for the same
/// seed.
pub fn scene(topology: &Arc<Topology>, seed: u64, occupancy_bp: u32) -> FrameInput {
    let mut rng = Rng::new(Seed(seed));
    let now = Timestamp::from_millis(1_725_000);
    let jobs = occupancy(
        topology,
        &mut rng,
        occupancy_bp,
        OccupancyPattern::Clustered,
        now,
    )
    .expect("a share of the cluster");
    let mut allocations: BTreeMap<AllocationId, Allocation> = BTreeMap::new();
    for (place, job) in jobs.iter().enumerate() {
        let had = &job.allocation;
        let state = match place % 7 {
            3 => AllocationState::Bound,
            5 => AllocationState::Releasing,
            6 => AllocationState::Committed,
            _ => AllocationState::Running,
        };
        let mut gpus = had.rank_gpus();
        // The second job keeps its last GPU as a spare.
        let spares = if place == 1 && gpus.len() > 2 {
            gpus.split_off(gpus.len() - 1)
        } else {
            Vec::new()
        };
        let ranked = allocation_of(
            topology,
            had.id().clone(),
            had.workload().clone(),
            &gpus,
            state,
        )
        .expect("the job's own GPUs");
        let allocation = Allocation::new(
            had.id().clone(),
            had.workload().clone(),
            Attempt::new(0),
            Epoch::new(1),
            ranked.ranks().to_vec(),
            ranked.partitions().to_vec(),
            None,
            Vec::new(),
            spares,
            state,
        )
        .expect("an allocation");
        allocations.insert(had.id().clone(), allocation);
    }

    let mut input = FrameInput::new(topology.clone());
    input.time_ms = 725_000;
    input.revision = Revision::new(412);
    let health = health_noise(topology, &mut rng, 300, 200).expect("shares of the cluster");
    input.health = Some(
        health
            .into_iter()
            .map(|record| (record.component(), record))
            .collect(),
    );

    // The waiting: twelve, of every size and for every reason.
    let queues = ["research-batch", "research-prod", "platform"];
    let classes = ["low", "normal", "high"];
    input.pending = (0..12_usize)
        .map(|n| PendingRow {
            workload: workload(&format!("wait-{n:02}")),
            queue: queues[n % 3].parse().expect("a legal ID"),
            class: classes[n % 3].parse().expect("a legal name"),
            gpus: [8, 72, 1, 144, 16, 4, 32, 2, 64, 8, 128, 16][n],
            waited_ms: [
                3_725_000, 45_000, 912_000, 60_000, 7_000, 186_000, 2_000, 600_000, 30_000, 1_000,
                86_400_000, 250_000,
            ][n],
            top_reason: (n != 9).then_some(ReasonCode::ALL[n % ReasonCode::ALL.len()]),
        })
        .collect();
    input.queues = queues
        .iter()
        .enumerate()
        .map(|(n, queue)| QueueRow {
            queue: queue.parse().expect("a legal ID"),
            pending: 4,
            running: (allocations.len() / 3) as u32,
            standing_bp: [7_250, 12_875, 0][n],
        })
        .collect();

    // What the scheduler said: why the first of the waiting wait, and
    // how it scored the first job's placement.
    let first_job = allocations.values().next().map(|a| a.workload().clone());
    let mut decisions = BTreeMap::new();
    for n in 0..4_usize {
        let code = ReasonCode::ALL[n % ReasonCode::ALL.len()];
        let reasons = vec![
            Reason::new(code)
                .at_level(TopologyLevel::NvlinkDomain)
                .with_count(3 + n as u32)
                .with_detail("largest free group is 4"),
            Reason::new(ReasonCode::ReservationHeld),
        ];
        let id = workload(&format!("wait-{n:02}"));
        decisions.insert(
            id.clone(),
            DecisionRecord {
                cycle: 70 + n as u64,
                revision: Revision::new(400),
                policy_fingerprint: 0xfeed,
                workload: Some(id),
                kind: DecisionKind::Pending,
                admission: None,
                scope: None,
                score: None,
                top_reasons: reasons,
                notes: Vec::new(),
            },
        );
    }
    if let Some(job) = &first_job {
        let mut score = ScoreBreakdown::new();
        score.terms.insert(ScoreTerm::ALL[0], 700);
        score.terms.insert(ScoreTerm::ALL[1], 34);
        score.total = 734;
        decisions.insert(
            job.clone(),
            DecisionRecord {
                cycle: 12,
                revision: Revision::new(40),
                policy_fingerprint: 0xfeed,
                workload: Some(job.clone()),
                kind: DecisionKind::Placed,
                admission: None,
                scope: Some(topology.domains_at(TopologyLevel::NvlinkDomain)[0]),
                score: Some(score),
                top_reasons: Vec::new(),
                notes: Vec::new(),
            },
        );
    }
    input.decisions = Arc::new(decisions);

    // A reservation for the workload that has waited longest, on the
    // last NVLink domain.
    let last = *topology
        .domains_at(TopologyLevel::NvlinkDomain)
        .last()
        .expect("an NVLink domain");
    let reservation_id: ReservationId = "res-wait-10".parse().expect("a legal ID");
    let reservation = Reservation::new(
        reservation_id.clone(),
        workload("wait-10"),
        vec![DomainClaim::new(last, 2).expect("a claim")],
        Timestamp::from_millis(1_000),
        Timestamp::from_millis(60_000),
        Timestamp::from_millis(120_000),
        ReservationState::Active,
    )
    .expect("a reservation");
    input.reservations = Arc::new([(reservation_id, reservation)].into());

    // The log: forty lines, of every kind.
    let job = first_job.as_ref().map(WorkloadId::as_str);
    let lines: [(EventKind, Option<&str>, &str); 10] = [
        (EventKind::Submission, None, "arrival 17 is handed in"),
        (
            EventKind::Decision,
            Some("wait-00"),
            "pending (cycle 70): QUOTA_EXCEEDED",
        ),
        (EventKind::Decision, job, "placed (cycle 12)"),
        (EventKind::Notice, None, "release requested of alloc-0003"),
        (EventKind::Signal, job, "the job writes a checkpoint"),
        (EventKind::Fault, None, "fault 3 of the plan strikes"),
        (
            EventKind::Warning,
            None,
            "warning slow-cycle: the cycle took 1 400 ms",
        ),
        (EventKind::Note, None, "a sample is taken"),
        (
            EventKind::Violation,
            None,
            "invariant broken: [safety] gpu_held_twice: gpu 12",
        ),
        (EventKind::Fault, None, "fault 3 of the plan is repaired"),
    ];
    input.recent = (0..40_u64)
        .map(|n| {
            let (kind, about, text) = lines[(n as usize * 7) % lines.len()];
            event(n * 18_125, kind, about, text)
        })
        .collect();

    let held = |states: &[AllocationState]| {
        allocations
            .values()
            .filter(|allocation| states.contains(&allocation.state()))
            .map(|allocation| allocation.ranks().len() as u32)
            .sum::<u32>()
    };
    input.summary.gpus_running = held(&[AllocationState::Running]);
    input.summary.gpus_committing = held(&[AllocationState::Bound, AllocationState::Committed]);
    input.summary.gpus_down = (topology.gpu_count() / 50) as u32;
    input.summary.pending = 12;
    input.summary.fragmentation_bp = Some(1_250);
    input.allocations = Arc::new(allocations);
    input
}

/// The first GPU of `input`'s `nth` allocation, in the order of their
/// IDs.
pub fn gpu_of(input: &FrameInput, nth: usize) -> GpuId {
    input
        .allocations
        .values()
        .nth(nth)
        .expect("an allocation")
        .ranks()[0]
        .gpu
}

/// The workload of `input`'s `nth` allocation.
pub fn job_of(input: &FrameInput, nth: usize) -> WorkloadId {
    input
        .allocations
        .values()
        .nth(nth)
        .expect("an allocation")
        .workload()
        .clone()
}

/// Which kind of source a test's application is on.
#[derive(Clone, Copy)]
pub enum SourceInfoOf {
    Simulation,
    Large,
    Live,
}

/// What an application knows of a simulation it watches.
pub fn simulation() -> SourceInfo {
    simulation_of("nvl72-mixed")
}

/// What an application knows of a simulation of the scenario `name`.
pub fn simulation_of(name: &str) -> SourceInfo {
    SourceInfo {
        description: format!("simulation {name}"),
        mode: SourceMode::Simulation,
        controls: SourceControls {
            pause: true,
            step: true,
            speed: true,
            seek: false,
            stop: true,
        },
        speed: Some(Speed::PerSecond(60_000)),
        ..SourceInfo::default()
    }
}

/// What an application knows of a live server it follows.
pub fn live() -> SourceInfo {
    SourceInfo {
        description: "live http://10.0.0.7:50051 at revision 412".to_owned(),
        mode: SourceMode::Live,
        controls: SourceControls {
            stop: true,
            ..SourceControls::default()
        },
        ..SourceInfo::default()
    }
}

/// The state an application starts in, watching a simulation, in the
/// theme `mode`.
pub fn state(mode: ThemeMode) -> AppState {
    let mut state = AppState::new(Theme::new(mode), topsched_viz::model::Zoom::Cluster);
    state.source = simulation();
    state
}

/// A cluster, laid out, and a frame of it.
pub struct Scene {
    pub topology: Arc<Topology>,
    pub layout: Layout,
    pub input: FrameInput,
    pub frame: Frame,
}

impl Scene {
    pub fn of(topology: Arc<Topology>, seed: u64, occupancy_bp: u32) -> Self {
        let input = scene(&topology, seed, occupancy_bp);
        Self::with(topology, input)
    }

    pub fn with(topology: Arc<Topology>, input: FrameInput) -> Self {
        let layout = Layout::new(topology.clone());
        let frame = Frame::build(&layout, &input, &mut JobSlots::new());
        Self {
            topology,
            layout,
            input,
            frame,
        }
    }

    /// The screen of `state`, `width` by `height`.
    pub fn draw(&self, state: &mut AppState, width: u16, height: u16) -> Buffer {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        draw(area, &mut buffer, state, &self.layout, &self.frame);
        buffer
    }
}

/// A screen as text: a line for every row, without the blanks at its
/// end.
pub fn text(buffer: &Buffer) -> String {
    let area = buffer.area;
    let mut out = String::new();
    for y in area.y..area.bottom() {
        let mut line = String::new();
        for x in area.x..area.right() {
            line.push_str(buffer[(x, y)].symbol());
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

// ---------------------------------------------------------------------
// A source that hands out what it is given
// ---------------------------------------------------------------------

use std::collections::VecDeque;
use std::sync::Mutex;

use topsched_viz::model::{ControlCmd, FrameSource, PollBudget, SourceUpdate};
use topsched_viz::{Result, VizError};

/// A source of the inputs it was given, one a poll, that takes the
/// controls `info` says it has and writes down what it is told.
pub struct Scripted {
    pub topology: Arc<Topology>,
    pub inputs: VecDeque<FrameInput>,
    pub info: SourceInfo,
    pub told: Arc<Mutex<Vec<ControlCmd>>>,
}

impl Scripted {
    pub fn new(topology: Arc<Topology>, inputs: Vec<FrameInput>, info: SourceInfo) -> Self {
        Self {
            topology,
            inputs: inputs.into(),
            info,
            told: Arc::default(),
        }
    }
}

impl FrameSource for Scripted {
    fn poll(&mut self, _budget: PollBudget) -> SourceUpdate {
        if self.info.paused {
            return SourceUpdate::NoChange;
        }
        match self.inputs.pop_front() {
            Some(input) => SourceUpdate::NewInput(input),
            None => SourceUpdate::NoChange,
        }
    }

    fn controls(&self) -> SourceControls {
        self.info.controls
    }

    fn control(&mut self, cmd: ControlCmd) -> Result<()> {
        let has = match cmd {
            ControlCmd::Pause | ControlCmd::Resume => self.info.controls.pause,
            ControlCmd::Step(_) => self.info.controls.step,
            ControlCmd::SetSpeed(_) => self.info.controls.speed,
            ControlCmd::Seek(_) => self.info.controls.seek,
            ControlCmd::Stop => self.info.controls.stop,
        };
        if !has {
            return Err(VizError::Client(format!(
                "this source cannot be told to {cmd:?}"
            )));
        }
        match cmd {
            ControlCmd::Pause => self.info.paused = true,
            ControlCmd::Resume => self.info.paused = false,
            ControlCmd::SetSpeed(speed) => self.info.speed = Some(speed),
            _ => {}
        }
        self.told.lock().unwrap().push(cmd);
        Ok(())
    }

    fn topology(&self) -> Arc<Topology> {
        self.topology.clone()
    }

    fn describe(&self) -> String {
        self.info.description.clone()
    }

    fn mode(&self) -> SourceMode {
        self.info.mode
    }

    fn current_speed(&self) -> Option<Speed> {
        self.info.speed
    }

    fn is_paused(&self) -> bool {
        self.info.paused
    }
}
