//! How a job progresses once it is placed.
//!
//! | Item | What it is |
//! | --- | --- |
//! | [`JobModelConfig`] | What starting, checkpointing and restoring cost, and how much of a step is communication. |
//! | [`speed_bp`] | How fast a job runs on its placement, relative to the best placement there is. |
//! | [`SpeedModel`] | Where the two estimates [`speed_bp`] compares come from: the placement's own, and that of a compact reference placement, cached. |
//! | [`JobState`] | One job: its phase, its progress, and its [accounting](JobAccounting). |
//! | [`Step`] | What a transition comes to: the next state, the events to schedule, and what to tell the scheduler. |
//!
//! # Progress
//!
//! A job has `target_ms` of work to do: the runtime it expects, which
//! is how long it takes on an ideal placement. Its progress is counted
//! in those *ideal-speed milliseconds*. On a placement of speed `s`
//! basis points, `d` milliseconds of running are `d · s / 10 000` of
//! progress.
//!
//! Progress is never ticked. A state says up to when it is accounted
//! for; [`JobState::advance`] brings it up to a later time in one
//! step, and every transition advances first. The parts of a
//! millisecond of progress that a speed below 10 000 leaves over are
//! carried, in basis points, to the next advance, so that a job's
//! progress after any number of advances is what one advance over the
//! whole time would give.
//!
//! # Phases
//!
//! ```text
//!            on_started                  (startup_ms)
//!  Waiting ─────────────► Starting ──────────────────► Running ◄─────────────┐
//!                            ▲            on_checkpoint │   ▲ (checkpoint_   │
//!                            │                          ▼   │   cost_ms)     │
//!                 on_started │                      Checkpointing            │
//!                            │                                               │
//!   on_released              │       on_failure              on_rebound      │ (restore_
//!  ────────────────────► Paused      ───────────► Failed ─────────────► Restoring  cost_ms)
//!                            ▲                                  ▲
//!                            └── on_checkpoint_requested ───────┘ on_rebound
//!
//!  Running ── on_end ──► Done
//! ```
//!
//! The timed phases — Starting, Checkpointing, Restoring — end by
//! themselves: no event marks their end, [`advance`](JobState::advance)
//! sees that their time is up. A job that starts again with a
//! checkpoint to resume from restores it after starting up.
//!
//! # Events and generations
//!
//! A transition returns the [`SimEvent`]s to schedule, each with the
//! job's generation. The end of a job is scheduled when it begins to
//! run, with the time of the periodic checkpoints that lie before it
//! counted in, so a periodic checkpoint moves nothing that is
//! scheduled. Whatever else changes the course of a job — a failure,
//! a checkpoint the scheduler asks for, a release, a resize — raises
//! the generation, and the events of the old one are stale: the world
//! passes them over.
//!
//! # Accounting
//!
//! Every GPU-millisecond a job holds, from its start to its release,
//! is counted once in [`JobAccounting::allocated`] and once in one of
//! four others, so that at every moment, in integers and exactly:
//!
//! ```text
//! allocated = useful + lost + overhead + slowdown
//! ```
//!
//! ```
//! use topsched_simulator::events::SimEvent;
//! use topsched_simulator::topsched_core::model::ids::AllocationId;
//! use topsched_simulator::topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory};
//! use topsched_simulator::topsched_core::model::ids::DurationMs;
//! use topsched_simulator::workload::jobs::{Held, JobModelConfig, JobPhase, JobState};
//!
//! let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
//! let hour = DurationMs::from_millis(3_600_000);
//! let gang = WorkloadFactory::new(&bundle, 1).training(8, 8, 1, Some(hour)).unwrap();
//! let job = JobState::new(&gang, &JobModelConfig::default());
//!
//! // Placed at 5 s, on eight GPUs, at 80 % of the ideal speed.
//! let held = Held { allocation: AllocationId::new("gang-c1").unwrap(), gpus: 8 };
//! let started = job.on_started(5_000, &held, 8_000).unwrap();
//! // An hour of work at 80 % is 75 minutes; one checkpoint of a minute
//! // lies before the end, half an hour of work in, and startup takes
//! // 30 s.
//! let end = started.schedule.iter().find(|(_, event)| matches!(event, SimEvent::JobEnd { .. }));
//! assert_eq!(end.unwrap().0, 5_000 + 30_000 + 4_500_000 + 60_000);
//!
//! let mut job = started.state;
//! job.advance(1_000_000).unwrap();
//! assert_eq!(job.phase(), JobPhase::Running);
//! assert!(job.accounting().is_conserved());
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use topsched_core::cycle::{PolicyConfig, Signal};
use topsched_core::index::ClusterSnapshot;
use topsched_core::model::allocation::Allocation;
use topsched_core::model::constraints::{Constraints, GpuSelector, Preferences};
use topsched_core::model::gpu::GpuSlice;
use topsched_core::model::ids::{AllocationId, GpuId, Revision, WorkloadId};
use topsched_core::model::shape::{CommProfile, ParallelismShape};
use topsched_core::model::workload::{Workload, WorkloadKind};
use topsched_core::perfmodel::estimate::Estimator;
use topsched_core::perfmodel::{PerfContext, PerfError, PerfParams, StepEstimate};
use topsched_core::placement::candidate::RankSlot;
use topsched_core::placement::scoring::terms;
use topsched_core::placement::{
    plan_workload, GangRequest, PlacementOutcome, PlacementRequest, Placer, Weights, WorkloadPlan,
};
use topsched_core::topology::Topology;

use crate::events::SimEvent;
use crate::{Result, SimError};

/// All of something, in basis points; and the speed of a job on an
/// ideal placement.
pub const FULL_SPEED_BP: u32 = 10_000;

/// The target of a job that runs until something else ends it.
pub const UNBOUNDED: u64 = u64::MAX;

// ---------------------------------------------------------------------
// The configuration
// ---------------------------------------------------------------------

/// How long an inference service runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceRuntime {
    /// For the runtime it expects, as a training job does; until the
    /// horizon if it expects none.
    #[default]
    Expected,
    /// Until the horizon, whatever it expects.
    Unbounded,
}

/// How jobs behave once they run. A field left out of what is read is
/// its default; a field that is not one is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JobModelConfig {
    /// The share of a step's time a job spends communicating on an
    /// ideal placement, in basis points; the rest is computing, which
    /// no placement slows. At most 10 000. Default 3 000.
    pub comm_share_bp: u32,
    /// The progress between two checkpoints of a training job, in
    /// ideal-speed milliseconds; 0 for no checkpoints but those the
    /// scheduler asks for. Default 1 800 000: half an hour of work.
    pub checkpoint_every_ms: u64,
    /// How long writing a checkpoint takes. Default 60 000.
    pub checkpoint_cost_ms: u64,
    /// How long restoring from a checkpoint takes. Default 120 000.
    pub restore_cost_ms: u64,
    /// How long a job takes to start once it is placed. Default
    /// 30 000.
    pub startup_ms: u64,
    /// How long an inference service runs. Default
    /// [`InferenceRuntime::Expected`].
    pub inference_runtime: InferenceRuntime,
}

impl Default for JobModelConfig {
    fn default() -> Self {
        Self {
            comm_share_bp: 3_000,
            checkpoint_every_ms: 1_800_000,
            checkpoint_cost_ms: 60_000,
            restore_cost_ms: 120_000,
            startup_ms: 30_000,
            inference_runtime: InferenceRuntime::Expected,
        }
    }
}

impl JobModelConfig {
    /// What is wrong with the configuration: each a
    /// [`SimError::Scenario`] whose path is the field's name.
    #[must_use]
    pub fn problems(&self) -> Vec<SimError> {
        let mut found = Vec::new();
        if self.comm_share_bp > FULL_SPEED_BP {
            found.push(SimError::scenario(
                "comm_share_bp",
                format!(
                    "{} is more than {FULL_SPEED_BP} basis points",
                    self.comm_share_bp
                ),
            ));
        }
        found
    }
}

// ---------------------------------------------------------------------
// Speed
// ---------------------------------------------------------------------

/// The speed of a job whose communication takes `actual_ns` a step
/// where the best placement's takes `ideal_ns`.
fn speed_of_totals(actual_ns: u64, ideal_ns: u64, comm_share_bp: u32) -> u32 {
    if ideal_ns == 0 {
        // Nothing is communicated: no placement is slower than another.
        return FULL_SPEED_BP;
    }
    let full = u128::from(FULL_SPEED_BP);
    let share = u128::from(comm_share_bp.min(FULL_SPEED_BP));
    let (actual, ideal) = (u128::from(actual_ns), u128::from(ideal_ns));
    let denominator = (full - share) * ideal + share * actual;
    if denominator == 0 {
        return FULL_SPEED_BP;
    }
    let speed = full * full * ideal / denominator;
    speed.clamp(1, full) as u32
}

/// How fast a job runs on its placement, in basis points of its speed
/// on the ideal one.
///
/// A share `c` of a step on the ideal placement is communication, and
/// the rest computing. On the actual placement the communication
/// takes `actual.total_ns / ideal.total_ns` times as long and the
/// computing the same, so a step takes `(1 − c) + c · actual / ideal`
/// times as long, and the speed is the inverse:
///
/// ```text
/// speed_bp = 10 000² / (10 000 − c + c × actual / ideal)
///          = 10 000² × ideal / ((10 000 − c) × ideal + c × actual)
/// ```
///
/// in integers, rounded down, and at most 10 000: a placement better
/// than the reference is no faster than ideal. A job that communicates
/// nothing — an ideal estimate of zero — runs at 10 000 wherever it is.
/// The speed is never below 1: a job crawls, it does not stand still.
///
/// ```
/// use topsched_simulator::topsched_core::perfmodel::StepEstimate;
/// use topsched_simulator::workload::jobs::speed_bp;
///
/// let step = |total_ns| StepEstimate {
///     per_dim: Default::default(),
///     total_ns,
///     oversubscribed_groups: Vec::new(),
/// };
/// // Communication twice as slow, 30 % of the ideal step: 1 / 1.3.
/// assert_eq!(speed_bp(&step(2_000), &step(1_000), 3_000), 7_692);
/// assert_eq!(speed_bp(&step(1_000), &step(1_000), 3_000), 10_000);
/// assert_eq!(speed_bp(&step(5_000), &step(0), 3_000), 10_000);
/// ```
#[must_use]
pub fn speed_bp(actual: &StepEstimate, ideal: &StepEstimate, comm_share_bp: u32) -> u32 {
    speed_of_totals(actual.total_ns, ideal.total_ns, comm_share_bp)
}

/// What an ideal estimate is cached by: the shape, the traffic, and
/// the GPUs asked for — a model, or whatever else the selector says.
type IdealKey = (ParallelismShape, CommProfile, GpuSelector);

/// Estimates the communication of placements on one cluster, and of
/// the best placement each could have had.
///
/// The *ideal* estimate of a shape, its traffic and its GPU model is
/// that of a reference placement: the placement the scheduler's own
/// placer, with the default policy, gives a gang of that shape on an
/// empty copy of the cluster, which is as compact as the cluster
/// allows. It is worked out once and kept.
pub struct SpeedModel {
    perf: PerfContext,
    empty: ClusterSnapshot,
    placer: Placer,
    ideal: HashMap<IdealKey, Option<StepEstimate>>,
    /// How many ideal estimates were asked for, and how many of those
    /// were worked out.
    asked: u64,
    worked_out: u64,
}

impl std::fmt::Debug for SpeedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeedModel")
            .field("gpus", &self.perf.gpu_count())
            .field("cached", &self.ideal.len())
            .field("asked", &self.asked)
            .field("worked_out", &self.worked_out)
            .finish_non_exhaustive()
    }
}

fn perf_error(error: &PerfError) -> SimError {
    SimError::Runtime(format!("the performance model: {error}"))
}

impl SpeedModel {
    /// The model of `topology`, with the performance model's default
    /// parameters.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the cluster cannot be modelled.
    pub fn new(topology: Arc<Topology>) -> Result<Self> {
        let policy = PolicyConfig::default();
        let perf = PerfContext::from_arc(topology.clone(), PerfParams::default())
            .map_err(|error| perf_error(&error))?;
        let empty = ClusterSnapshot::empty(
            topology.clone(),
            Arc::new(policy.index.clone()),
            Revision::new(1),
        )
        .map_err(|error| SimError::Runtime(format!("an empty copy of the cluster: {error}")))?;
        let placer = Placer::new(
            topology,
            policy.placement,
            Weights::default(),
            policy.budget,
            Some(perf.clone()),
        )
        .map_err(|error| SimError::Runtime(format!("the reference placer: {error}")))?;
        Ok(Self {
            perf,
            empty,
            placer,
            ideal: HashMap::new(),
            asked: 0,
            worked_out: 0,
        })
    }

    /// How many ideal estimates were asked for, and how many of those
    /// had to be worked out: the rest came from the cache.
    #[must_use]
    pub fn cache_stats(&self) -> (u64, u64) {
        (self.asked, self.worked_out)
    }

    /// The estimate of `shape` with traffic `comm` placed on `ranks`,
    /// rank by rank. Ranks that must talk and cannot reach each other
    /// give an estimate of all the time there is.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if `ranks` is not a placement of the
    /// shape on the cluster.
    pub fn actual(
        &self,
        shape: &ParallelismShape,
        comm: &CommProfile,
        ranks: &[GpuId],
    ) -> Result<StepEstimate> {
        match Estimator::new(&self.perf).estimate(shape, comm, ranks) {
            Ok(estimate) => Ok(estimate),
            Err(PerfError::Unreachable { .. }) => Ok(StepEstimate {
                per_dim: Default::default(),
                total_ns: u64::MAX,
                oversubscribed_groups: Vec::new(),
            }),
            Err(error) => Err(perf_error(&error)),
        }
    }

    /// The ideal estimate of `shape` with traffic `comm` on GPUs that
    /// `gpu` accepts: that of the compact reference placement. `None`
    /// if the empty cluster has no room for the shape; there is then
    /// nothing to compare with.
    pub fn ideal(
        &mut self,
        shape: &ParallelismShape,
        comm: &CommProfile,
        gpu: &GpuSelector,
    ) -> Option<StepEstimate> {
        self.asked += 1;
        let key = (*shape, comm.clone(), gpu.clone());
        if let Some(known) = self.ideal.get(&key) {
            return known.clone();
        }
        self.worked_out += 1;
        let estimate = self.reference(shape, comm, gpu);
        self.ideal.insert(key, estimate.clone());
        estimate
    }

    /// Places the reference gang on the empty cluster and estimates it.
    fn reference(
        &mut self,
        shape: &ParallelismShape,
        comm: &CommProfile,
        gpu: &GpuSelector,
    ) -> Option<StepEstimate> {
        let workload = WorkloadId::new("reference").ok()?;
        let request = PlacementRequest {
            workload: workload.clone(),
            kind: WorkloadKind::Training,
            role: "reference".to_owned(),
            gpu: gpu.clone(),
            slice: GpuSlice::Whole,
            total_gpus: shape.world_size(),
            shape: *shape,
            comm: comm.clone(),
            constraints: Constraints::for_gpu(gpu.clone()),
            preferences: Preferences::default(),
            spares: 0,
            rank_offset: 0,
        };
        let gang = GangRequest::new(workload, vec![request]).ok()?;
        let PlacementOutcome::Placed(placement) = self.placer.place_gang(&self.empty, &gang) else {
            return None;
        };
        let mut slots = placement.candidates.first()?.ranks().to_vec();
        slots.sort_by_key(|slot| slot.rank);
        let ranks: Vec<GpuId> = slots.iter().map(|slot| slot.gpu).collect();
        self.actual(shape, comm, &ranks).ok()
    }

    /// The communication time of a step of `workload` on `allocation`,
    /// and that of its ideal placement, in nanoseconds: each the sum
    /// over the workload's role sets, or over the replicas of an
    /// inference service. A role set with no room on the empty cluster
    /// counts as ideally placed.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the allocation is not one of the
    /// workload: a role set's ranks are not its shape's.
    pub fn totals(&mut self, workload: &Workload, allocation: &Allocation) -> Result<(u64, u64)> {
        let plan = plan_workload(workload)
            .map_err(|error| SimError::Runtime(format!("workload {}: {error}", workload.id())))?;
        let ranks_of = |role: &str| -> Vec<GpuId> {
            allocation
                .ranks()
                .iter()
                .filter(|rank| rank.role == role)
                .map(|rank| rank.gpu)
                .collect()
        };
        let (mut actual_ns, mut ideal_ns) = (0_u64, 0_u64);
        let mut add =
            |model: &mut Self, request: &PlacementRequest, ranks: &[GpuId]| -> Result<()> {
                let actual = model.actual(&request.shape, &request.comm, ranks)?;
                let ideal = model
                    .ideal(&request.shape, &request.comm, &request.gpu)
                    .map_or(actual.total_ns, |ideal| ideal.total_ns);
                actual_ns = actual_ns.saturating_add(actual.total_ns);
                ideal_ns = ideal_ns.saturating_add(ideal);
                Ok(())
            };
        match &plan {
            WorkloadPlan::Gang(gang) => {
                for request in gang.requests() {
                    add(self, request, &ranks_of(&request.role))?;
                }
            }
            WorkloadPlan::Replicas { request, .. } => {
                // As many replicas as the allocation has: a service may
                // have been resized.
                let ranks = ranks_of(&request.role);
                for replica in ranks.chunks(request.total_gpus.max(1) as usize) {
                    add(self, request, replica)?;
                }
            }
        }
        Ok((actual_ns, ideal_ns))
    }

    /// How far apart the ranks of `workload` that talk to each other
    /// are on `allocation`, in thousandths of a switch hop: the
    /// placer's [hops term](terms::hops) of each role set's ranks —
    /// the mean number of switches between neighbouring ranks of each
    /// dimension that carries traffic, weighted by the dimension's
    /// share of the bytes — and the mean of those over the role sets,
    /// or the replicas of an inference service, weighted by their
    /// GPUs. It is measured on the allocation, whatever weights the
    /// placement was scored with.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the workload cannot be planned.
    pub fn hops_milli(&self, workload: &Workload, allocation: &Allocation) -> Result<u64> {
        let plan = plan_workload(workload)
            .map_err(|error| SimError::Runtime(format!("workload {}: {error}", workload.id())))?;
        let slots_of = |role: &str| -> Vec<RankSlot> {
            (0u32..)
                .zip(allocation.ranks().iter().filter(|rank| rank.role == role))
                .map(|(rank, assigned)| RankSlot {
                    rank,
                    role: assigned.role.clone(),
                    gpu: assigned.gpu,
                    nic: assigned.nic,
                })
                .collect()
        };
        let (mut weighted, mut gpus) = (0_u128, 0_u128);
        let mut add = |request: &PlacementRequest, slots: &[RankSlot]| {
            let hops = terms::hops(&self.perf, &request.shape, &request.comm, slots);
            weighted += u128::from(hops) * slots.len() as u128;
            gpus += slots.len() as u128;
        };
        match &plan {
            WorkloadPlan::Gang(gang) => {
                for request in gang.requests() {
                    add(request, &slots_of(&request.role));
                }
            }
            WorkloadPlan::Replicas { request, .. } => {
                let slots = slots_of(&request.role);
                for replica in slots.chunks(request.total_gpus.max(1) as usize) {
                    // Each replica's ranks are counted from 0.
                    let replica: Vec<RankSlot> = (0u32..)
                        .zip(replica)
                        .map(|(rank, slot)| RankSlot {
                            rank,
                            ..slot.clone()
                        })
                        .collect();
                    add(request, &replica);
                }
            }
        }
        Ok(weighted
            .checked_div(gpus)
            .map_or(0, |mean| u64::try_from(mean).unwrap_or(u64::MAX)))
    }

    /// The speed of `workload` on `allocation`: [`speed_bp`] of its
    /// [totals](Self::totals).
    ///
    /// # Errors
    ///
    /// As [`totals`](Self::totals).
    pub fn speed(
        &mut self,
        workload: &Workload,
        allocation: &Allocation,
        comm_share_bp: u32,
    ) -> Result<u32> {
        let (actual_ns, ideal_ns) = self.totals(workload, allocation)?;
        Ok(speed_of_totals(actual_ns, ideal_ns, comm_share_bp))
    }
}

// ---------------------------------------------------------------------
// The state of a job
// ---------------------------------------------------------------------

/// Where a job stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobPhase {
    /// Handed in, and not placed yet.
    Waiting,
    /// Placed, and starting up.
    Starting,
    /// Doing its work.
    Running,
    /// Writing a checkpoint; no work is done meanwhile.
    Checkpointing,
    /// Reading a checkpoint back.
    Restoring,
    /// Stopped by the scheduler: on its allocation until that is
    /// released, and then waiting to be placed again.
    Paused,
    /// Its work is done.
    Done,
    /// Its hardware failed; it waits to be bound to other hardware.
    Failed,
}

/// What a job did with the GPUs it held, in GPU-milliseconds: a
/// millisecond on eight GPUs is eight.
///
/// `allocated = useful + lost + overhead + slowdown`, exactly, at
/// every moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobAccounting {
    /// Held: from the job's start on an allocation until the
    /// allocation's release.
    pub allocated: u64,
    /// Progress that is kept: the job's progress, on its GPUs.
    pub useful: u64,
    /// Progress thrown away: what was done since the last checkpoint
    /// when a failure or a release took it.
    pub lost: u64,
    /// Held without working: starting up, writing and reading
    /// checkpoints, and waiting — for a rebind after a failure, for a
    /// release after the scheduler stopped the job or the job ended.
    pub overhead: u64,
    /// Lost to a speed below 10 000: the part of the running time that
    /// a slower placement turned into no progress.
    pub slowdown: u64,
}

impl JobAccounting {
    /// Whether what was held is what was done with it: the
    /// conservation rule.
    #[must_use]
    pub fn is_conserved(&self) -> bool {
        u128::from(self.allocated)
            == u128::from(self.useful)
                + u128::from(self.lost)
                + u128::from(self.overhead)
                + u128::from(self.slowdown)
    }

    /// The sum of this and `other`, field by field: the accounting of
    /// two jobs together.
    #[must_use]
    pub fn plus(&self, other: &Self) -> Self {
        Self {
            allocated: self.allocated + other.allocated,
            useful: self.useful + other.useful,
            lost: self.lost + other.lost,
            overhead: self.overhead + other.overhead,
            slowdown: self.slowdown + other.slowdown,
        }
    }
}

/// What a job is started on: the allocation, and how many GPUs it
/// holds, spares counted.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Held {
    /// The allocation.
    pub allocation: AllocationId,
    /// The GPUs it holds.
    pub gpus: u32,
}

impl Held {
    /// What `allocation` holds.
    #[must_use]
    pub fn of(allocation: &Allocation) -> Self {
        Self {
            allocation: allocation.id().clone(),
            gpus: u32::try_from(allocation.gpus().len()).unwrap_or(u32::MAX),
        }
    }
}

/// A job's work is done.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobFinished {
    /// The job's workload.
    pub workload: WorkloadId,
    /// The allocation it ran on.
    pub allocation: AllocationId,
    /// When it finished, in milliseconds from the start of the run.
    pub at_ms: u64,
}

/// What a transition asks the runner to tell the scheduler.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobEffect {
    /// A GPU of the job failed: ask for a hot spare to take over.
    SpareSwap {
        /// The job's allocation.
        allocation: AllocationId,
        /// The GPU that failed.
        failed_gpu: GpuId,
    },
    /// The job's work is done.
    Finished(JobFinished),
}

impl JobEffect {
    /// The signal that tells the scheduler.
    #[must_use]
    pub fn signal(&self) -> Signal {
        match self {
            Self::SpareSwap {
                allocation,
                failed_gpu,
            } => Signal::SpareSwap {
                allocation: allocation.clone(),
                failed_gpu: *failed_gpu,
            },
            Self::Finished(finished) => Signal::JobFinished {
                workload: finished.workload.clone(),
            },
        }
    }
}

/// What a transition comes to.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The job after the transition.
    pub state: JobState,
    /// The events to schedule, each with its time in milliseconds
    /// from the start of the run, and of the job's generation.
    pub schedule: Vec<(u64, SimEvent)>,
    /// What to tell the scheduler now.
    pub effect: Option<JobEffect>,
}

/// What follows a timed phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum After {
    Run,
    Restore,
    Pause,
}

/// One job: where it stands, how far it has come, and what it did
/// with the GPUs it held. See the [module documentation](self).
///
/// A state is changed by [`advance`](Self::advance), which brings it
/// up to a later time, and by the transitions, which leave it as it is
/// and return the next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobState {
    workload: WorkloadId,
    phase: JobPhase,
    allocation: Option<AllocationId>,
    generation: u32,
    speed_bp: u32,
    progress_ms: u64,
    last_checkpoint_ms: u64,
    target_ms: u64,
    accounting: JobAccounting,
    config: JobModelConfig,
    /// Whether the job has nothing to checkpoint: an inference
    /// service, whose every millisecond served is kept.
    stateless: bool,
    /// The GPUs held; none without an allocation.
    gpus: u64,
    /// Up to when the state is accounted for.
    since: u64,
    /// When the timed phase the job is in ends.
    busy_until: u64,
    after: After,
    /// Progress below a millisecond, in basis points of one.
    carry_bp: u32,
    /// The useful GPU-milliseconds since the last checkpoint: what a
    /// failure would turn into lost ones. Kept by itself, and not
    /// worked out from the progress, because the GPUs held may change
    /// between a checkpoint and a failure.
    unsaved: u64,
}

/// `numerator / denominator`, rounded up.
fn ceil_div(numerator: u128, denominator: u128) -> u64 {
    u64::try_from(numerator.div_ceil(denominator.max(1))).unwrap_or(u64::MAX)
}

fn refused(what: impl std::fmt::Display) -> SimError {
    SimError::Runtime(what.to_string())
}

impl JobState {
    /// The job of `workload`, waiting. Its target is the runtime the
    /// workload expects; a workload that expects none, and an
    /// inference service where the configuration says
    /// [`InferenceRuntime::Unbounded`], runs until something else ends
    /// it.
    #[must_use]
    pub fn new(workload: &Workload, config: &JobModelConfig) -> Self {
        let stateless = workload.kind() == WorkloadKind::Inference;
        let expected = workload.lifecycle().expected_runtime();
        let target_ms = match expected {
            Some(runtime)
                if !(stateless && config.inference_runtime == InferenceRuntime::Unbounded) =>
            {
                runtime.as_millis()
            }
            _ => UNBOUNDED,
        };
        Self {
            workload: workload.id().clone(),
            phase: JobPhase::Waiting,
            allocation: None,
            generation: 0,
            speed_bp: FULL_SPEED_BP,
            progress_ms: 0,
            last_checkpoint_ms: 0,
            target_ms,
            accounting: JobAccounting::default(),
            config: *config,
            stateless,
            gpus: 0,
            since: 0,
            busy_until: 0,
            after: After::Run,
            carry_bp: 0,
            unsaved: 0,
        }
    }

    // -- Looking at it -------------------------------------------------

    /// The job's workload.
    #[must_use]
    pub fn workload(&self) -> &WorkloadId {
        &self.workload
    }

    /// Where the job stands, as of the time it is accounted up to.
    #[must_use]
    pub fn phase(&self) -> JobPhase {
        self.phase
    }

    /// The allocation the job is on, if it is on one.
    #[must_use]
    pub fn allocation(&self) -> Option<&AllocationId> {
        self.allocation.as_ref()
    }

    /// The job's generation: raised whenever its course changes, so
    /// that the events of its course before are stale.
    #[must_use]
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Whether an event of `generation` is still about the job as it
    /// is.
    #[must_use]
    pub fn is_current(&self, generation: u32) -> bool {
        generation == self.generation
    }

    /// The job's speed on its placement, in basis points of ideal.
    #[must_use]
    pub fn speed_bp(&self) -> u32 {
        self.speed_bp
    }

    /// The useful work done, in ideal-speed milliseconds.
    #[must_use]
    pub fn progress_ms(&self) -> u64 {
        self.progress_ms
    }

    /// The progress at the last checkpoint: what a failure leaves.
    #[must_use]
    pub fn last_checkpoint_ms(&self) -> u64 {
        self.last_checkpoint_ms
    }

    /// The work the job has to do, in ideal-speed milliseconds;
    /// [`UNBOUNDED`] for a job that runs until something else ends it.
    #[must_use]
    pub fn target_ms(&self) -> u64 {
        self.target_ms
    }

    /// What the job did with the GPUs it held.
    #[must_use]
    pub fn accounting(&self) -> &JobAccounting {
        &self.accounting
    }

    /// The GPUs the job holds; none without an allocation.
    #[must_use]
    pub fn gpus(&self) -> u32 {
        self.gpus as u32
    }

    /// Up to when the state is accounted for, in milliseconds from the
    /// start of the run.
    #[must_use]
    pub fn accounted_to(&self) -> u64 {
        self.since
    }

    /// Whether the job has nothing to checkpoint: it is an inference
    /// service.
    #[must_use]
    pub fn is_stateless(&self) -> bool {
        self.stateless
    }

    /// Whether the job writes checkpoints as it goes.
    fn checkpoints(&self) -> bool {
        !self.stateless && self.config.checkpoint_every_ms > 0
    }

    // -- Time ----------------------------------------------------------

    /// Counts `ms` held without working.
    fn idle(&mut self, ms: u64) {
        self.accounting.allocated += self.gpus * ms;
        self.accounting.overhead += self.gpus * ms;
    }

    /// Brings the state up to `now`: counts the time since it was last
    /// accounted for, and lets the timed phases that have run out end.
    /// A state that is advanced in many steps and one that is advanced
    /// in one are the same.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if `now` is before the time the state is
    /// accounted up to. The state is left as it is.
    pub fn advance(&mut self, now: u64) -> Result<()> {
        if now < self.since {
            return Err(refused(format_args!(
                "job {}: time cannot go back from {} ms to {now} ms",
                self.workload, self.since
            )));
        }
        loop {
            if self.allocation.is_none() {
                self.since = now;
                return Ok(());
            }
            match self.phase {
                JobPhase::Starting | JobPhase::Checkpointing | JobPhase::Restoring => {
                    let end = now.min(self.busy_until);
                    self.idle(end - self.since);
                    self.since = end;
                    if now < self.busy_until {
                        return Ok(());
                    }
                    // The phase is over.
                    if self.phase == JobPhase::Checkpointing {
                        self.last_checkpoint_ms = self.progress_ms;
                        self.unsaved = 0;
                    }
                    match self.after {
                        After::Run => self.phase = JobPhase::Running,
                        After::Pause => self.phase = JobPhase::Paused,
                        After::Restore => {
                            self.phase = JobPhase::Restoring;
                            self.busy_until =
                                self.busy_until.saturating_add(self.config.restore_cost_ms);
                            self.after = After::Run;
                        }
                    }
                }
                JobPhase::Running => {
                    let elapsed = now - self.since;
                    let units =
                        u128::from(self.carry_bp) + u128::from(elapsed) * u128::from(self.speed_bp);
                    let full = u128::from(FULL_SPEED_BP);
                    let left = self.target_ms - self.progress_ms;
                    let gain = match u64::try_from(units / full) {
                        Ok(gain) if gain <= left => {
                            self.carry_bp = (units % full) as u32;
                            gain
                        }
                        // The work is done: what is over is not progress.
                        _ => {
                            self.carry_bp = 0;
                            left
                        }
                    };
                    self.progress_ms += gain;
                    self.accounting.allocated += self.gpus * elapsed;
                    self.accounting.useful += self.gpus * gain;
                    self.accounting.slowdown += self.gpus * (elapsed - gain);
                    if self.stateless {
                        // Nothing a failure could take.
                        self.last_checkpoint_ms = self.progress_ms;
                    } else {
                        self.unsaved += self.gpus * gain;
                    }
                    self.since = now;
                    return Ok(());
                }
                JobPhase::Waiting | JobPhase::Paused | JobPhase::Done | JobPhase::Failed => {
                    self.idle(now - self.since);
                    self.since = now;
                    return Ok(());
                }
            }
        }
    }

    /// The state brought up to `now`, for a transition to change.
    fn at(&self, now: u64) -> Result<Self> {
        let mut next = self.clone();
        next.advance(now)?;
        Ok(next)
    }

    /// Throws away what was done since the last checkpoint.
    fn roll_back(&mut self) {
        self.accounting.useful -= self.unsaved;
        self.accounting.lost += self.unsaved;
        self.unsaved = 0;
        self.progress_ms = self.last_checkpoint_ms;
        self.carry_bp = 0;
    }

    /// The events of a job that begins to run at `from`, with the
    /// progress, the carry and the speed it has: its end, and its next
    /// checkpoint.
    ///
    /// The running time to a given progress is one division, rounded
    /// up; the end comes that much after `from`, and later by the cost
    /// of every checkpoint before it.
    fn run_events(&self, from: u64) -> Vec<(u64, SimEvent)> {
        let mut events = Vec::new();
        let full = u128::from(FULL_SPEED_BP);
        let speed = u128::from(self.speed_bp);
        let carry = u128::from(self.carry_bp);
        // The running time until the progress is `to`.
        let run_to = |to: u64| -> u64 {
            match to.checked_sub(self.progress_ms) {
                None | Some(0) => 0,
                Some(work) => ceil_div(u128::from(work) * full - carry, speed),
            }
        };
        let every = self.config.checkpoint_every_ms;
        let next_checkpoint = self.last_checkpoint_ms.saturating_add(every);
        if self.target_ms != UNBOUNDED {
            // The checkpoints before the end: at every `every` of
            // progress from the last one, short of the target.
            let checkpoints = if self.checkpoints() && self.target_ms > self.last_checkpoint_ms {
                (self.target_ms - self.last_checkpoint_ms - 1) / every
            } else {
                0
            };
            let end = from
                .saturating_add(run_to(self.target_ms))
                .saturating_add(checkpoints.saturating_mul(self.config.checkpoint_cost_ms));
            events.push((
                end,
                SimEvent::JobEnd {
                    workload: self.workload.clone(),
                    generation: self.generation,
                },
            ));
        }
        if self.checkpoints() && next_checkpoint < self.target_ms {
            events.push((
                from.saturating_add(run_to(next_checkpoint)),
                SimEvent::Checkpoint {
                    workload: self.workload.clone(),
                    generation: self.generation,
                },
            ));
        }
        events
    }

    fn step(self, schedule: Vec<(u64, SimEvent)>, effect: Option<JobEffect>) -> Step {
        Step {
            state: self,
            schedule,
            effect,
        }
    }

    fn not_now(&self, what: &str) -> SimError {
        refused(format_args!(
            "job {}: {what} while it is {:?}{}",
            self.workload,
            self.phase,
            if self.allocation.is_some() {
                ""
            } else {
                ", on no allocation"
            }
        ))
    }

    // -- Transitions ---------------------------------------------------

    /// The job is placed on `held` at `now`, where it will run at
    /// `speed_bp`: it starts up for `startup_ms`, restores its
    /// checkpoint for `restore_cost_ms` if it has one, and runs.
    /// Schedules its end and its next checkpoint.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] unless the job waits on no allocation —
    /// it is Waiting, or Paused and released — and `now` is not before
    /// the time it is accounted up to.
    pub fn on_started(&self, now: u64, held: &Held, speed_bp: u32) -> Result<Step> {
        let mut next = self.at(now)?;
        if next.allocation.is_some() || !matches!(next.phase, JobPhase::Waiting | JobPhase::Paused)
        {
            return Err(self.not_now("it cannot be started"));
        }
        next.allocation = Some(held.allocation.clone());
        next.gpus = u64::from(held.gpus);
        next.speed_bp = speed_bp.clamp(1, FULL_SPEED_BP);
        next.phase = JobPhase::Starting;
        next.busy_until = now.saturating_add(next.config.startup_ms);
        let restores = !next.stateless && next.last_checkpoint_ms > 0;
        next.after = if restores { After::Restore } else { After::Run };
        let runs_from = if restores {
            next.busy_until.saturating_add(next.config.restore_cost_ms)
        } else {
            next.busy_until
        };
        let schedule = next.run_events(runs_from);
        Ok(next.step(schedule, None))
    }

    /// The job's checkpoint is due at `now`: it stops working for
    /// `checkpoint_cost_ms` and writes one. When that is done the
    /// progress it had is what a failure leaves. Schedules the next
    /// checkpoint; the end was scheduled with this one counted in.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] unless the job is Running, writes
    /// checkpoints, and has come `checkpoint_every_ms` since the last.
    pub fn on_checkpoint(&self, now: u64) -> Result<Step> {
        let mut next = self.at(now)?;
        if next.phase != JobPhase::Running || !next.checkpoints() {
            return Err(self.not_now("no checkpoint is due"));
        }
        let every = next.config.checkpoint_every_ms;
        if next.progress_ms - next.last_checkpoint_ms < every {
            return Err(refused(format_args!(
                "job {}: a checkpoint is due at {} ms of progress, and it is at {} ms",
                next.workload,
                next.last_checkpoint_ms.saturating_add(every),
                next.progress_ms
            )));
        }
        next.phase = JobPhase::Checkpointing;
        next.busy_until = now.saturating_add(next.config.checkpoint_cost_ms);
        next.after = After::Run;
        // The next one, counted from the progress this one keeps.
        let mut schedule = Vec::new();
        let due = next.progress_ms.saturating_add(every);
        if due < next.target_ms {
            let work = u128::from(every) * u128::from(FULL_SPEED_BP) - u128::from(next.carry_bp);
            let at = next
                .busy_until
                .saturating_add(ceil_div(work, u128::from(next.speed_bp)));
            schedule.push((
                at,
                SimEvent::Checkpoint {
                    workload: next.workload.clone(),
                    generation: next.generation,
                },
            ));
        }
        Ok(next.step(schedule, None))
    }

    /// The GPU `failed_gpu` of the job fails at `now`: what was done
    /// since the last checkpoint is lost, a checkpoint that was being
    /// written with it, and the job waits to be bound to other
    /// hardware. The generation is raised. Returns the request for a
    /// spare, for the runner to send.
    ///
    /// A job whose work is done loses nothing: the state comes back as
    /// it is, with nothing to send.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the job is on no allocation.
    pub fn on_failure(&self, now: u64, failed_gpu: GpuId) -> Result<Step> {
        let mut next = self.at(now)?;
        let Some(allocation) = next.allocation.clone() else {
            return Err(self.not_now("nothing of it can fail"));
        };
        if next.phase == JobPhase::Done {
            return Ok(next.step(Vec::new(), None));
        }
        next.roll_back();
        next.generation += 1;
        next.phase = JobPhase::Failed;
        let effect = JobEffect::SpareSwap {
            allocation,
            failed_gpu,
        };
        Ok(next.step(Vec::new(), Some(effect)))
    }

    /// The job is bound again at `now`, on the allocation it has, where
    /// it will run at `new_speed_bp`: it restores for `restore_cost_ms`
    /// and runs. Schedules its end and its next checkpoint under the
    /// generation the job is in.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] unless the job is Failed or Paused, on an
    /// allocation.
    pub fn on_rebound(&self, now: u64, new_speed_bp: u32) -> Result<Step> {
        let mut next = self.at(now)?;
        if next.allocation.is_none() || !matches!(next.phase, JobPhase::Failed | JobPhase::Paused) {
            return Err(self.not_now("it cannot be bound again"));
        }
        next.speed_bp = new_speed_bp.clamp(1, FULL_SPEED_BP);
        next.phase = JobPhase::Restoring;
        next.busy_until = now.saturating_add(next.config.restore_cost_ms);
        next.after = After::Run;
        let schedule = next.run_events(next.busy_until);
        Ok(next.step(schedule, None))
    }

    /// The scheduler asks the job at `now` to checkpoint, as it does
    /// before it preempts: the job writes one now, which costs
    /// `checkpoint_cost_ms` and loses nothing, and is then Paused. The
    /// generation is raised. Schedules the acknowledgement — a
    /// [`Signal::CheckpointAck`] — for when the checkpoint is written.
    ///
    /// A job with nothing new to keep — one that is not running, or an
    /// inference service — is Paused and acknowledges at once; one
    /// that is writing a checkpoint finishes that one.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the job is on no allocation, or its
    /// work is done.
    pub fn on_checkpoint_requested(&self, now: u64) -> Result<Step> {
        let mut next = self.at(now)?;
        if next.allocation.is_none() || next.phase == JobPhase::Done {
            return Err(self.not_now("it has nothing to checkpoint"));
        }
        next.generation += 1;
        let unsaved = next.progress_ms > next.last_checkpoint_ms;
        let acknowledged = match next.phase {
            JobPhase::Running if unsaved => {
                next.phase = JobPhase::Checkpointing;
                next.busy_until = now.saturating_add(next.config.checkpoint_cost_ms);
                next.after = After::Pause;
                next.busy_until
            }
            JobPhase::Checkpointing => {
                next.after = After::Pause;
                next.busy_until
            }
            _ => {
                next.phase = JobPhase::Paused;
                now
            }
        };
        let ack = SimEvent::AgentSignal {
            signal: Signal::CheckpointAck {
                workload: next.workload.clone(),
            },
            generation: next.generation,
        };
        Ok(next.step(vec![(acknowledged, ack)], None))
    }

    /// The job's allocation is released at `now`: it holds nothing
    /// from now on. A job whose work is not done is Paused, waiting to
    /// be placed again; what it did since its last checkpoint is lost,
    /// which is nothing if the scheduler had it checkpoint first. The
    /// generation is raised.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the job is on no allocation.
    pub fn on_released(&self, now: u64) -> Result<Step> {
        let mut next = self.at(now)?;
        if next.allocation.is_none() {
            return Err(self.not_now("it has nothing to release"));
        }
        if next.phase != JobPhase::Done {
            next.roll_back();
            next.phase = JobPhase::Paused;
        }
        next.allocation = None;
        next.gpus = 0;
        next.generation += 1;
        Ok(next.step(Vec::new(), None))
    }

    /// The allocation the job was placed on is rolled back at `now`,
    /// before the job started on it: the job waits as it waited —
    /// Waiting, or Paused with the progress it has if it ran before —
    /// and nothing is lost, for nothing was done. The generation is
    /// raised, so that whatever was under way for the allocation is
    /// stale.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the job is on an allocation: one that
    /// has started is released, not rolled back.
    pub fn on_rolled_back(&self, now: u64) -> Result<Step> {
        let mut next = self.at(now)?;
        if next.allocation.is_some() {
            return Err(self.not_now("it cannot be rolled back"));
        }
        next.generation += 1;
        Ok(next.step(Vec::new(), None))
    }

    /// The job's allocation holds `gpus` GPUs from `now` on, on which
    /// it runs at `speed_bp`: a service was resized, or a spare was
    /// given up. The generation is raised, and a job that is running
    /// or on its way to has its events scheduled anew.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the job is on no allocation.
    pub fn on_resized(&self, now: u64, gpus: u32, speed_bp: u32) -> Result<Step> {
        let mut next = self.at(now)?;
        if next.allocation.is_none() {
            return Err(self.not_now("it has nothing to resize"));
        }
        next.gpus = u64::from(gpus);
        next.speed_bp = speed_bp.clamp(1, FULL_SPEED_BP);
        next.generation += 1;
        let runs_from = match (next.phase, next.after) {
            (JobPhase::Running, _) => Some(now),
            (JobPhase::Starting, After::Restore) => {
                Some(next.busy_until.saturating_add(next.config.restore_cost_ms))
            }
            (JobPhase::Starting | JobPhase::Restoring | JobPhase::Checkpointing, After::Run) => {
                Some(next.busy_until)
            }
            _ => None,
        };
        let schedule = match runs_from {
            // A checkpoint being written will have kept the progress.
            Some(from) if next.phase == JobPhase::Checkpointing => {
                let mut after = next.clone();
                after.last_checkpoint_ms = after.progress_ms;
                after.run_events(from)
            }
            Some(from) => next.run_events(from),
            None => Vec::new(),
        };
        Ok(next.step(schedule, None))
    }

    /// The job's end is due at `now`: its work is done. Returns
    /// [`JobFinished`], for the runner to tell the scheduler. The job
    /// holds its allocation until that is released.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] unless the job is Running and has done
    /// all its work: an end that comes early is an event of a course
    /// the job is no longer on, which the world should have passed
    /// over by its generation.
    pub fn on_end(&self, now: u64) -> Result<Step> {
        let mut next = self.at(now)?;
        let Some(allocation) = next.allocation.clone() else {
            return Err(self.not_now("it cannot end"));
        };
        if next.phase != JobPhase::Running {
            return Err(self.not_now("it cannot end"));
        }
        if next.progress_ms < next.target_ms {
            return Err(refused(format_args!(
                "job {}: its end came at {now} ms with {} of {} ms of work done",
                next.workload, next.progress_ms, next.target_ms
            )));
        }
        next.phase = JobPhase::Done;
        next.last_checkpoint_ms = next.progress_ms;
        next.unsaved = 0;
        let finished = JobFinished {
            workload: next.workload.clone(),
            allocation,
            at_ms: now,
        };
        Ok(next.step(Vec::new(), Some(JobEffect::Finished(finished))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_core::model::ids::DurationMs;
    use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory};

    fn factory() -> WorkloadFactory {
        WorkloadFactory::new(&BootstrapBundle::standard(ClusterPreset::HgxSu), 1)
    }

    fn training(runtime_ms: u64) -> Workload {
        factory()
            .training(8, 8, 1, Some(DurationMs::from_millis(runtime_ms)))
            .unwrap()
    }

    fn held(gpus: u32) -> Held {
        Held {
            allocation: AllocationId::new("job-c1").unwrap(),
            gpus,
        }
    }

    fn config() -> JobModelConfig {
        JobModelConfig {
            comm_share_bp: 3_000,
            checkpoint_every_ms: 1_000,
            checkpoint_cost_ms: 100,
            restore_cost_ms: 200,
            startup_ms: 50,
            inference_runtime: InferenceRuntime::Expected,
        }
    }

    fn time_of(step: &Step, end: bool) -> Option<u64> {
        step.schedule
            .iter()
            .find(|(_, event)| match event {
                SimEvent::JobEnd { .. } => end,
                SimEvent::Checkpoint { .. } => !end,
                _ => false,
            })
            .map(|(at, _)| *at)
    }

    #[test]
    fn the_speed_is_the_inverse_of_the_longer_step() {
        // No slower: full speed. Twice the communication at a 30 %
        // share: 1 / 1.3.
        assert_eq!(speed_of_totals(1_000, 1_000, 3_000), 10_000);
        assert_eq!(speed_of_totals(2_000, 1_000, 3_000), 7_692);
        // All communication: the inverse of the ratio.
        assert_eq!(speed_of_totals(4_000, 1_000, 10_000), 2_500);
        // No communication share, or none at all: full speed.
        assert_eq!(speed_of_totals(9_000, 1_000, 0), 10_000);
        assert_eq!(speed_of_totals(9_000, 0, 3_000), 10_000);
        // Better than the reference is still full speed.
        assert_eq!(speed_of_totals(500, 1_000, 3_000), 10_000);
        assert_eq!(speed_of_totals(0, 1_000, 10_000), 10_000);
        // Unreachable: it crawls.
        assert_eq!(speed_of_totals(u64::MAX, 1_000, 3_000), 1);
        // A share above all counts as all.
        assert_eq!(speed_of_totals(4_000, 1_000, 99_999), 2_500);
        // It falls as the placement gets worse.
        let mut last = 10_000;
        for actual in (1_000..50_000).step_by(700) {
            let speed = speed_of_totals(actual, 1_000, 3_000);
            assert!(speed <= last, "{actual}");
            last = speed;
        }
    }

    #[test]
    fn a_job_starts_runs_checkpoints_and_ends_when_it_was_told_it_would() {
        let job = JobState::new(&training(2_500), &config());
        assert_eq!((job.phase(), job.target_ms()), (JobPhase::Waiting, 2_500));
        let started = job.on_started(1_000, &held(8), 10_000).unwrap();
        // Starts for 50, runs 2 500 with two checkpoints of 100.
        assert_eq!(time_of(&started, true), Some(1_000 + 50 + 2_500 + 200));
        assert_eq!(time_of(&started, false), Some(1_000 + 50 + 1_000));
        let mut job = started.state;
        assert_eq!(job.phase(), JobPhase::Starting);
        job.advance(1_050).unwrap();
        assert_eq!(job.phase(), JobPhase::Running);

        let first = job.on_checkpoint(2_050).unwrap();
        assert_eq!(first.state.phase(), JobPhase::Checkpointing);
        // Kept when it is written, not before.
        assert_eq!(first.state.last_checkpoint_ms(), 0);
        assert_eq!(time_of(&first, false), Some(2_150 + 1_000));
        assert_eq!(time_of(&first, true), None);
        let second = first.state.on_checkpoint(3_150).unwrap();
        assert_eq!(second.state.last_checkpoint_ms(), 1_000);
        // No third: the work ends 500 on.
        assert!(second.schedule.is_empty());
        let ended = second.state.on_end(3_750).unwrap();
        assert_eq!(ended.state.phase(), JobPhase::Done);
        assert!(matches!(
            &ended.effect,
            Some(JobEffect::Finished(finished)) if finished.at_ms == 3_750
        ));
        let released = ended.state.on_released(3_800).unwrap().state;
        let accounting = released.accounting();
        assert_eq!(accounting.allocated, 8 * 2_800);
        assert_eq!(accounting.useful, 8 * 2_500);
        assert_eq!(accounting.overhead, 8 * (50 + 100 + 100 + 50));
        assert_eq!((accounting.lost, accounting.slowdown), (0, 0));
        assert!(accounting.is_conserved());
        assert_eq!(released.phase(), JobPhase::Done);
    }

    #[test]
    fn a_slower_placement_ends_later_and_the_difference_is_slowdown() {
        let job = JobState::new(&training(900), &config());
        let started = job.on_started(0, &held(4), 7_500).unwrap();
        // 900 of work at 75 % is 1 200 of running.
        assert_eq!(time_of(&started, true), Some(50 + 1_200));
        let ended = started.state.on_end(1_250).unwrap().state;
        let accounting = ended.accounting();
        assert_eq!(accounting.useful, 4 * 900);
        assert_eq!(accounting.slowdown, 4 * 300);
        assert_eq!(accounting.overhead, 4 * 50);
        assert!(accounting.is_conserved());
        // An end that comes early is refused.
        assert!(started.state.on_end(1_249).is_err());
    }

    #[test]
    fn many_small_advances_are_one_large_one() {
        let job = JobState::new(&training(1_000_000), &JobModelConfig::default());
        let started = job.on_started(0, &held(3), 3_333).unwrap().state;
        let mut stepped = started.clone();
        for now in (0..=500_000).step_by(7) {
            stepped.advance(now).unwrap();
        }
        stepped.advance(500_000).unwrap();
        let mut once = started;
        once.advance(500_000).unwrap();
        assert_eq!(stepped, once);
        assert!(once.accounting().is_conserved());
        assert!(once.advance(499_999).is_err());
    }

    #[test]
    fn a_failure_loses_what_was_not_checkpointed_and_a_rebind_restores() {
        let job = JobState::new(&training(5_000), &config());
        let mut job = job.on_started(0, &held(2), 10_000).unwrap().state;
        job = job.on_checkpoint(1_050).unwrap().state;
        // Fails 400 after the checkpoint was written.
        let failed = job.on_failure(1_550, GpuId::new(7)).unwrap();
        assert_eq!(failed.state.phase(), JobPhase::Failed);
        assert_eq!(failed.state.progress_ms(), 1_000);
        assert_eq!(failed.state.generation(), 1);
        assert_eq!(failed.state.accounting().lost, 2 * 400);
        assert!(matches!(
            failed.effect.as_ref().map(JobEffect::signal),
            Some(Signal::SpareSwap { failed_gpu, .. }) if failed_gpu == GpuId::new(7)
        ));
        // Bound again 300 later, slower.
        let rebound = failed.state.on_rebound(1_850, 5_000).unwrap();
        assert_eq!(rebound.state.phase(), JobPhase::Restoring);
        // Restores for 200, then 4 000 of work at half speed, and three
        // checkpoints on the way.
        assert_eq!(time_of(&rebound, true), Some(1_850 + 200 + 8_000 + 300));
        assert_eq!(time_of(&rebound, false), Some(1_850 + 200 + 2_000));
        assert!(rebound
            .schedule
            .iter()
            .all(|(_, event)| event.generation() == Some(1)));
        let mut job = rebound.state;
        job.advance(2_050).unwrap();
        assert_eq!(job.phase(), JobPhase::Running);
        // Waiting for the rebind and restoring are overhead.
        assert_eq!(job.accounting().overhead, 2 * (50 + 100 + 300 + 200));
        assert!(job.accounting().is_conserved());
    }

    #[test]
    fn a_failure_while_a_checkpoint_is_written_loses_that_checkpoint_too() {
        let job = JobState::new(&training(5_000), &config());
        let job = job.on_started(0, &held(1), 10_000).unwrap().state;
        let job = job.on_checkpoint(1_050).unwrap().state;
        let failed = job.on_failure(1_100, GpuId::new(0)).unwrap().state;
        assert_eq!((failed.progress_ms(), failed.last_checkpoint_ms()), (0, 0));
        assert_eq!(failed.accounting().lost, 1_000);
        assert!(failed.accounting().is_conserved());
    }

    #[test]
    fn a_requested_checkpoint_loses_nothing_and_a_release_pauses() {
        let job = JobState::new(&training(5_000), &config());
        let job = job.on_started(0, &held(2), 10_000).unwrap().state;
        let asked = job.on_checkpoint_requested(650).unwrap();
        assert_eq!(asked.state.phase(), JobPhase::Checkpointing);
        assert_eq!(asked.state.generation(), 1);
        // The acknowledgement comes when the checkpoint is written.
        assert!(matches!(
            &asked.schedule[..],
            [(
                750,
                SimEvent::AgentSignal {
                    signal: Signal::CheckpointAck { .. },
                    generation: 1
                }
            )]
        ));
        let released = asked.state.on_released(900).unwrap().state;
        assert_eq!(released.phase(), JobPhase::Paused);
        assert_eq!(
            (released.progress_ms(), released.last_checkpoint_ms()),
            (600, 600)
        );
        assert_eq!(released.accounting().lost, 0);
        assert_eq!(released.accounting().overhead, 2 * (50 + 100 + 150));
        assert_eq!(released.generation(), 2);
        // Placed again: starts, restores, and has 4 400 left.
        let again = released.on_started(2_000, &held(2), 10_000).unwrap();
        assert_eq!(time_of(&again, true), Some(2_000 + 50 + 200 + 4_400 + 400));
        let mut job = again.state;
        job.advance(2_100).unwrap();
        assert_eq!(job.phase(), JobPhase::Restoring);
        job.advance(2_250).unwrap();
        assert_eq!(job.phase(), JobPhase::Running);
        // Nothing was counted while it held nothing.
        assert_eq!(job.accounting().allocated, 2 * (900 + 250));
        assert!(job.accounting().is_conserved());

        // Released without a checkpoint: what was not kept is lost.
        let job = JobState::new(&training(5_000), &config());
        let job = job.on_started(0, &held(2), 10_000).unwrap().state;
        let released = job.on_released(650).unwrap().state;
        assert_eq!(released.accounting().lost, 2 * 600);
        assert_eq!(released.progress_ms(), 0);
    }

    #[test]
    fn what_a_failure_loses_is_counted_on_the_gpus_it_was_done_on() {
        let job = JobState::new(&training(5_000), &config());
        let job = job.on_started(0, &held(4), 10_000).unwrap().state;
        // 300 of work on four GPUs, then a spare is given up, then 200
        // more on three, and a failure.
        let resized = job.on_resized(350, 3, 10_000).unwrap().state;
        let failed = resized.on_failure(550, GpuId::new(2)).unwrap().state;
        assert_eq!(failed.progress_ms(), 0);
        assert_eq!(failed.accounting().lost, 4 * 300 + 3 * 200);
        assert_eq!(failed.accounting().useful, 0);
        assert_eq!(failed.accounting().allocated, 4 * 350 + 3 * 200);
        assert!(failed.accounting().is_conserved());
    }

    #[test]
    fn a_service_keeps_every_millisecond_and_runs_as_long_as_it_is_told() {
        let service = factory().inference(2, 4).unwrap();
        let job = JobState::new(&service, &config());
        assert!(job.is_stateless());
        assert_eq!(job.target_ms(), UNBOUNDED);
        let started = job.on_started(0, &held(8), 10_000).unwrap();
        // Nothing to end it, and no checkpoints.
        assert!(started.schedule.is_empty());
        let failed = started
            .state
            .on_failure(10_050, GpuId::new(1))
            .unwrap()
            .state;
        assert_eq!(failed.progress_ms(), 10_000);
        assert_eq!(failed.accounting().lost, 0);
        // Asked to checkpoint, it has nothing to write.
        let rebound = failed.on_rebound(10_050, 10_000).unwrap().state;
        let asked = rebound.on_checkpoint_requested(20_000).unwrap();
        assert_eq!(asked.state.phase(), JobPhase::Paused);
        assert_eq!(asked.schedule[0].0, 20_000);
        // Resized to twelve GPUs: counted from then on.
        let resumed = asked.state.on_rebound(20_000, 10_000).unwrap().state;
        let resized = resumed.on_resized(30_000, 12, 9_000).unwrap().state;
        assert_eq!(resized.generation(), 3);
        let mut job = resized;
        job.advance(31_000).unwrap();
        assert_eq!(job.accounting().allocated, 8 * 30_000 + 12 * 1_000);
        assert!(job.accounting().is_conserved());
    }

    #[test]
    fn a_rollback_before_the_start_loses_nothing_and_makes_what_was_under_way_stale() {
        let waiting = JobState::new(&training(5_000), &config());
        let rolled = waiting.on_rolled_back(700).unwrap();
        assert_eq!(rolled.state.phase(), JobPhase::Waiting);
        assert_eq!(rolled.state.generation(), 1);
        assert_eq!(*rolled.state.accounting(), JobAccounting::default());
        assert!(rolled.schedule.is_empty() && rolled.effect.is_none());
        // One that ran before keeps what it has.
        let job = waiting.on_started(0, &held(2), 10_000).unwrap().state;
        let asked = job.on_checkpoint_requested(650).unwrap().state;
        let released = asked.on_released(900).unwrap().state;
        let rolled = released.on_rolled_back(2_000).unwrap().state;
        assert_eq!(
            (rolled.phase(), rolled.progress_ms()),
            (JobPhase::Paused, 600)
        );
        assert_eq!(rolled.generation(), released.generation() + 1);
        assert_eq!(rolled.accounting(), released.accounting());
        // One that has started is not rolled back.
        assert!(job.on_rolled_back(100).is_err());
    }

    #[test]
    fn transitions_that_cannot_be_are_refused_and_change_nothing() {
        let waiting = JobState::new(&training(5_000), &config());
        assert!(waiting.on_checkpoint(10).is_err());
        assert!(waiting.on_failure(10, GpuId::new(0)).is_err());
        assert!(waiting.on_rebound(10, 10_000).is_err());
        assert!(waiting.on_checkpoint_requested(10).is_err());
        assert!(waiting.on_released(10).is_err());
        assert!(waiting.on_resized(10, 4, 10_000).is_err());
        assert!(waiting.on_end(10).is_err());
        assert_eq!(waiting, JobState::new(&training(5_000), &config()));
        let running = waiting.on_started(0, &held(1), 10_000).unwrap().state;
        assert!(running.on_started(10, &held(1), 10_000).is_err());
        assert!(running.on_rebound(100, 10_000).is_err());
        // A checkpoint that is not due.
        assert!(running.on_checkpoint(500).is_err());
        // A job that is done has nothing to lose.
        let done = JobState::new(&training(100), &config())
            .on_started(0, &held(1), 10_000)
            .unwrap()
            .state
            .on_end(150)
            .unwrap()
            .state;
        let untouched = done.on_failure(160, GpuId::new(0)).unwrap();
        assert_eq!(untouched.state.phase(), JobPhase::Done);
        assert_eq!((untouched.effect, untouched.state.generation()), (None, 0));
        assert!(done.on_checkpoint_requested(160).is_err());
    }

    #[test]
    fn the_configuration_has_the_documented_defaults_and_reads_them() {
        let config: JobModelConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(config, JobModelConfig::default());
        assert_eq!(
            (
                config.comm_share_bp,
                config.checkpoint_every_ms,
                config.checkpoint_cost_ms,
                config.restore_cost_ms,
                config.startup_ms,
                config.inference_runtime
            ),
            (
                3_000,
                1_800_000,
                60_000,
                120_000,
                30_000,
                InferenceRuntime::Expected
            )
        );
        let read: JobModelConfig =
            serde_json::from_str(r#"{"inference_runtime":"unbounded","startup_ms":5}"#).unwrap();
        assert_eq!(
            (read.inference_runtime, read.startup_ms),
            (InferenceRuntime::Unbounded, 5)
        );
        assert!(serde_json::from_str::<JobModelConfig>(r#"{"startup":5}"#).is_err());
        let over = JobModelConfig {
            comm_share_bp: 10_001,
            ..config
        };
        assert_eq!(over.problems()[0].path(), Some("comm_share_bp"));
        assert!(config.problems().is_empty());
    }
}
