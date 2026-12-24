//! The world of a simulation: everything a run holds, and what it
//! does when something happens.
//!
//! A [`World`] is built from a [`Scenario`] and holds the real
//! scheduler — a [`SteppedRuntime`] with no agent of its own — on a
//! [`VirtualClock`], and around it everything that is simulated: the
//! [`EventQueue`], the [jobs](JobState), the [agents](SimAgents), the
//! [faults](ActiveFaults) and the [metrics](Metrics).
//!
//! # One event
//!
//! [`World::step`] takes the next event from the queue, moves the
//! clock to its time and carries it out:
//!
//! | Event | What the world does |
//! | --- | --- |
//! | `Arrival` | Hands the workload in to the scheduler, makes its job, and schedules the next arrival. |
//! | `JobEnd`, `Checkpoint` | Lets the job model take the step, if the event is of the job's generation, and sends `JobFinished` when a job is done. |
//! | `AgentSignal` | Sends the signal to the scheduler, if its allocation has not moved on; a rebind that is done lets its job go on. |
//! | `Fault`, `Repair`, `FlapToggle` | The [injector]. |
//! | `EngineWake` | Steps the engine, and reacts to what it decided: see below. |
//! | `Sample` | Takes a sample of the cluster for the metrics. |
//! | `End` | Brings every job and every count up to the end. |
//!
//! # The engine
//!
//! The engine is stepped when it is woken, and it is woken as a real
//! one is: when the store changes — a workload handed in, a health
//! record — when a signal arrives, and when its own timers are due:
//! the cycle interval, the lease. A step sees the store as of its
//! start, so after a step that committed something the engine is
//! stepped again in the same millisecond, as the watch on the store
//! would wake a real one: that step runs no cycle and takes the
//! engine's own commit in.
//!
//! Then the world *observes*. It takes the decisions and the notices
//! of the step, and holds every allocation the engine's mirror shows
//! against what it last saw of it:
//!
//! | The world sees | It does |
//! | --- | --- |
//! | An allocation that is Committed, FabricReady, Bound or Releasing | Shows it to the agents, who schedule the next signal. |
//! | An allocation that is Running for the first time | [`on_allocation_running`](World::on_allocation_running): works out the job's speed on its ranks and starts the job. |
//! | An allocation that runs and holds other GPUs than before | Counts the job on the GPUs it holds now. |
//! | An allocation that is Released | Ends the job's hold on it; a workload that is over is finished, one that was stopped waits again. |
//! | An allocation that is RolledBack | [`on_allocation_rolled_back`](World::on_allocation_rolled_back). |
//! | A notice | [`on_notice`](World::on_notice). |
//!
//! # Failed hardware
//!
//! A job whose hardware fails is failed at that moment, and the
//! scheduler is told with a `SpareSwap` that names the first GPU that
//! failed. The scheduler swaps one GPU for every `SpareSwap`, so when
//! it has answered — the allocation is to be bound afresh — the world
//! looks again, and if a GPU of the allocation is still down it asks
//! again. A job never goes on while a GPU or NIC of its allocation is
//! down: it is rebound when all are up, or the scheduler stops it and
//! places it afresh.
//!
//! Signals wait in the engine's memory until a cycle takes them. The
//! world keeps those no cycle has taken yet and, when the engine
//! crashes, hands them in again to the engine that follows: an agent
//! whose scheduler does not answer tries again.
//!
//! # Streams
//!
//! Everything random follows from the scenario's seed, each kind of
//! thing on a stream of its own: `background`, `arrivals`, `agents`,
//! `faults` and `trace`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use topsched_core::cycle::{DecisionKind, DecisionRecord, Notice, PolicyConfig, Signal};
use topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_core::model::constraints::{Constraints, GpuSelector, Preferences, SparePolicy};
use topsched_core::model::gpu::GpuModel;
use topsched_core::model::ids::{AllocationId, DurationMs, GpuId, Revision, Timestamp, WorkloadId};
use topsched_core::model::shape::ParallelismShape;
use topsched_core::model::tenancy::{PriorityClass, Project, Queue, Tenant};
use topsched_core::model::topology::TopologyLevel;
use topsched_core::model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_core::placement::ScoreTerm;
use topsched_core::topology::loader::from_spec;
use topsched_core::topology::{Topology, TopologySpec};
use topsched_runtime::embedded::{EmbeddedError, Event, EventLog, SteppedRuntime};
use topsched_runtime::engine::config::{CycleTiming, LeaderConfig, PolicyRef};
use topsched_runtime::engine::{EngineConfig, EngineError, StepReport};
use topsched_runtime::store::KvStore;
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset};
use topsched_testkit::gen::{
    comm_profile_for, fragmentation_trap, generate_plan, largest_nvlink_domain, main_model,
    occupancy, quota_storm, starvation_trap, FaultEvent, FaultModel, FaultPlan, GenConfig,
    LogUniform, WorkloadCtx,
};
use topsched_testkit::invariants::{StateSubject, StoreSubject, TraceSubject};
use topsched_testkit::strategies::TenancyCtx;
use topsched_testkit::Rng;

use crate::agents::{Delivery, SimAgents};
use crate::events::{EventId, EventQueue, SimEvent, VirtualClock};
use crate::faults::{injector, ActiveFaults};
use crate::metrics::{
    ClusterReading, Hold, JobUsage, Metrics, Quantiles, Summary, WorkloadOutcome,
};
use crate::scenario::{
    read_document, AdversarialSet, ClusterSource, EngineSim, FaultSource, PolicySource, Scenario,
    TenancySource, TimedWorkload, WorkloadSource,
};
use crate::workload::arrivals::ArrivalGenerator;
use crate::workload::jobs::{
    Held, JobEffect, JobPhase, JobState, SpeedModel, Step, FULL_SPEED_BP, UNBOUNDED,
};
use crate::workload::traces::{import_file, ImportOptions};
use crate::{Result, SimError};

/// How often the engine is stepped at one moment, at the most, for
/// its mirror to catch up with the store.
const MAX_SYNC_STEPS: usize = 4;

/// How long a background job has to checkpoint when it is told to
/// stop.
const BACKGROUND_GRACE: DurationMs = DurationMs::from_millis(60_000);

fn runtime_error(error: impl std::fmt::Display) -> SimError {
    SimError::Runtime(error.to_string())
}

// ---------------------------------------------------------------------
// What the world keeps
// ---------------------------------------------------------------------

/// The streams of randomness the world itself draws from. The agents
/// and the arrivals hold their own.
#[derive(Clone, Debug)]
pub struct Rngs {
    /// The background jobs: where they lie, and how long they run.
    pub background: Rng,
    /// The faults: the plan drawn from a model, and what an event
    /// leaves open when it is carried out.
    pub faults: Rng,
    /// What the records of a trace leave open.
    pub trace: Rng,
}

/// What the world counts for itself, beside the [`Metrics`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldCounters {
    /// Events carried out.
    pub events: u64,
    /// Job events passed over: of a generation their job has left.
    pub stale_job_events: u64,
    /// Signals handed to the scheduler.
    pub signals_sent: u64,
    /// Signals handed in again after the engine crashed.
    pub signals_redelivered: u64,
    /// Times the engine was stepped.
    pub engine_steps: u64,
    /// Cycles the engine passed over: due on the timer alone, with
    /// nothing to decide. See [`World::set_lazy`].
    pub cycles_passed_over: u64,
    /// Times the engine was started again.
    pub engine_restarts: u64,
    /// Background jobs put on the cluster before the run.
    pub background_jobs: u64,
    /// Background jobs left out: no queue's guarantee had room.
    pub background_left_out: u64,
    /// Notes taken down in the event log.
    pub notes: u64,
}

/// A job that failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobFailure {
    /// When, in milliseconds from the start.
    pub at_ms: u64,
    /// The job's workload.
    pub workload: WorkloadId,
    /// The allocation it ran on.
    pub allocation: AllocationId,
    /// The GPU the scheduler was told of.
    pub gpu: GpuId,
    /// What failed: `gpu`, `node`, `link` and so on.
    pub cause: String,
}

/// What the world knows of a workload beside its job.
#[derive(Clone, Debug)]
pub(crate) struct JobMeta {
    spec: Workload,
    submitted_ms: u64,
    first_running_ms: Option<u64>,
    finished_ms: Option<u64>,
    background: bool,
}

/// An allocation as the world last saw it.
#[derive(Clone, Debug)]
pub(crate) struct Seen {
    pub(crate) allocation: Allocation,
    revision: Option<Revision>,
    /// The GPUs it holds, ranks and spares; none once it has ended.
    gpus: Vec<GpuId>,
}

/// Where arrivals come from.
#[derive(Debug)]
enum Arrivals {
    Generated(Box<ArrivalGenerator>),
    Listed(VecDeque<TimedWorkload>),
}

/// Everything a simulation holds. See the [module documentation](self).
pub struct World {
    /// The scenario, validated.
    pub scenario: Scenario,
    /// The scheduler: store and engine, with no agent of its own.
    pub runtime: SteppedRuntime,
    /// The time of the run, which the scheduler shares.
    pub clock: VirtualClock,
    /// The events to come.
    pub queue: EventQueue,
    /// Every job of the run, over or not, by its workload.
    pub jobs: BTreeMap<WorkloadId, JobState>,
    /// The performance model of the cluster, with the ideal estimate
    /// of every shape it has been asked for.
    pub perf: SpeedModel,
    /// The faults that are active, counted per component.
    pub faults: ActiveFaults,
    /// The fabric controller and the node agents.
    pub agents: SimAgents,
    /// What the run is measured by.
    pub metrics: Metrics,
    /// The world's own streams of randomness.
    pub rngs: Rngs,
    /// What happened, in order: the scheduler's own log — submissions,
    /// signals, units, decisions, notices — and the world's notes.
    pub event_log: EventLog,
    /// What the world counts for itself.
    pub counters: WorldCounters,

    topology: Arc<Topology>,
    policy: PolicyConfig,
    model: GpuModel,
    queues: Vec<Queue>,
    pub(crate) plan: Vec<(u64, FaultEvent)>,
    pub(crate) repair_after_ms: LogUniform,
    arrivals: Arrivals,
    /// Workloads on their way: scheduled to arrive, by index.
    incoming: BTreeMap<u32, Workload>,
    next_arrival: u32,
    meta: BTreeMap<WorkloadId, JobMeta>,
    pub(crate) seen: BTreeMap<AllocationId, Seen>,
    /// Since when each allocation has had hardware down under it.
    failing_since: BTreeMap<AllocationId, u64>,
    /// The links that flap, each with how long it stays down, and up.
    pub(crate) flaps: BTreeMap<topsched_core::model::ids::LinkId, u64>,
    failures: Vec<JobFailure>,
    /// The engine's next wake-up: the event, and its time.
    wake: Option<(EventId, u64)>,
    /// Signals the engine's inbox had no room for.
    unsent: VecDeque<Signal>,
    /// Signals the inbox took that no cycle has taken yet.
    in_flight: Vec<Signal>,
    /// Workloads that may be over: looked at when the engine's view is
    /// fresh.
    maybe_over: BTreeSet<WorkloadId>,
    over: bool,
    /// Whether the engine passes over cycles with nothing to decide.
    lazy: bool,
    /// The reports of the engine's steps, kept for whoever watches.
    reports: Option<Vec<StepReport>>,
}

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World")
            .field("scenario", &self.scenario.name)
            .field("now_ms", &self.now_ms())
            .field("events", &self.counters.events)
            .field("jobs", &self.jobs.len())
            .field("pending_events", &self.queue.len())
            .field("over", &self.over)
            .finish_non_exhaustive()
    }
}

/// The settings of the engine a scenario asks for. The lease follows
/// the cycle interval, so that the engine has no reason to wake
/// between two cycles: it is renewed and reaped every interval, and
/// lasts four of them, ten seconds at the least.
fn engine_config(sim: &EngineSim, policy: &PolicyConfig) -> EngineConfig {
    let interval = sim.cycle_interval_ms.max(1);
    let ttl = interval.saturating_mul(4).max(10_000);
    EngineConfig {
        cycle: CycleTiming {
            interval: DurationMs::from_millis(interval),
            min_gap: DurationMs::from_millis(sim.min_gap_ms.clamp(1, interval)),
            ..CycleTiming::default()
        },
        leader: LeaderConfig {
            ttl: DurationMs::from_millis(ttl),
            keepalive_every: DurationMs::from_millis(interval.min(ttl / 2 - 1)),
            reaper_every: DurationMs::from_millis(interval),
        },
        policy: PolicyRef {
            name: policy.name.clone(),
            version: policy.version,
        },
        ..EngineConfig::default()
    }
}

/// The tenancy of a scenario on its cluster.
struct Tenancy {
    tenants: Vec<Tenant>,
    projects: Vec<Project>,
    queues: Vec<Queue>,
    classes: Vec<PriorityClass>,
}

/// The cluster of a scenario, who uses it and by which policy.
struct Site {
    spec: TopologySpec,
    topology: Arc<Topology>,
    model: GpuModel,
    gpus: u32,
    tenancy: Tenancy,
    policy: PolicyConfig,
}

impl Site {
    fn of(scenario: &Scenario) -> Result<Self> {
        let spec = match &scenario.cluster {
            ClusterSource::Preset(preset) => preset.topology_spec(),
            ClusterSource::Generator(generator) => TopologySpec::Generated {
                generator: generator.clone(),
            },
            ClusterSource::File(path) => read_document(&scenario.resolve_path(path))
                .map_err(|why| SimError::scenario("cluster.file", why))?,
            ClusterSource::Inline(spec) => spec.clone(),
        };
        let topology = Arc::new(
            from_spec(&spec).map_err(|error| SimError::scenario("cluster", error.to_string()))?,
        );
        let model = main_model(&topology)
            .ok_or_else(|| SimError::scenario("cluster", "the cluster has no GPU"))?;
        let gpus = u32::try_from(topology.gpu_count()).unwrap_or(u32::MAX);
        let tenancy = match &scenario.tenancy {
            TenancySource::Preset(preset) => Tenancy {
                tenants: preset.tenants(),
                projects: preset.projects(),
                queues: preset.queues(&model, gpus),
                classes: preset.classes(),
            },
            TenancySource::Explicit {
                tenants,
                projects,
                queues,
                classes,
            } => Tenancy {
                tenants: tenants.clone(),
                projects: projects.clone(),
                queues: queues.clone(),
                classes: classes.clone(),
            },
        };
        Ok(Self {
            spec,
            topology,
            model,
            gpus,
            tenancy,
            policy: scenario.policy()?,
        })
    }
}

/// The workloads of the trace `scenario` names, each with its time of
/// arrival.
fn imported(
    scenario: &Scenario,
    topology: &Arc<Topology>,
    tenancy: &Tenancy,
    model: &GpuModel,
    gpus: u32,
    origin: topsched_core::model::ids::Timestamp,
    rng: &mut Rng,
) -> Result<Vec<TimedWorkload>> {
    let WorkloadSource::Trace {
        path,
        format,
        time_scale_bp,
        limit,
    } = &scenario.workloads
    else {
        return Ok(Vec::new());
    };
    let domain = largest_nvlink_domain(topology);
    let tenancy_ctx = TenancyCtx::new(
        tenancy.tenants.clone(),
        tenancy.queues.clone(),
        tenancy.classes.clone(),
        BTreeSet::from([model.clone()]),
        gpus,
        domain,
    )?;
    let options = ImportOptions {
        time_scale_bp: *time_scale_bp,
        limit: *limit,
        origin,
    };
    let imported = import_file(
        scenario.resolve_path(path),
        format,
        &options,
        &tenancy_ctx,
        domain,
        rng,
    )?;
    Ok(imported.workloads)
}

/// The fault plan in the file at `path`, in the order of time.
fn plan_in(scenario: &Scenario, path: &std::path::Path) -> Result<FaultPlan> {
    let mut plan: FaultPlan = read_document(&scenario.resolve_path(path))
        .map_err(|why| SimError::scenario("faults.plan", why))?;
    plan.sort();
    Ok(plan)
}

/// `scenario` with nothing left to look up: see
/// [`Scenario::resolved`].
pub(crate) fn resolve(scenario: &Scenario) -> Result<Scenario> {
    scenario.validate()?;
    let site = Site::of(scenario)?;
    let mut resolved = scenario.clone();
    if matches!(scenario.cluster, ClusterSource::File(_)) {
        resolved.cluster = ClusterSource::Inline(site.spec.clone());
    }
    resolved.policy = PolicySource::Inline(Box::new(site.policy.clone()));
    resolved.policy_overrides = None;
    if matches!(scenario.workloads, WorkloadSource::Trace { .. }) {
        let origin = VirtualClock::default().origin();
        let mut rng = GenConfig::new(scenario.seed).rng("trace");
        let listed = imported(
            scenario,
            &site.topology,
            &site.tenancy,
            &site.model,
            site.gpus,
            origin,
            &mut rng,
        )?;
        // As a run takes them: in the order of the trace, none before
        // the one ahead of it, and none after the horizon.
        let mut latest = 0;
        let mut explicit = Vec::with_capacity(listed.len());
        for mut timed in listed {
            latest = timed.at_ms.max(latest);
            if scenario.stop.at_horizon && latest > scenario.horizon_ms {
                break;
            }
            timed.at_ms = latest;
            explicit.push(timed);
        }
        resolved.workloads = WorkloadSource::Explicit(explicit);
    }
    if let FaultSource::Plan(path) = &scenario.faults {
        resolved.faults = FaultSource::Inline(plan_in(scenario, path)?);
    }
    resolved.detach();
    resolved.validate()?;
    Ok(resolved)
}

/// Where the workloads of `scenario` come from: its generator, or
/// the list its trace, its explicit workloads or its adversarial set
/// come to, in the order of time.
#[allow(clippy::too_many_arguments)]
fn arrivals_of(
    scenario: &Scenario,
    gen: &GenConfig,
    topology: &Arc<Topology>,
    tenancy: &Tenancy,
    model: &GpuModel,
    gpus: u32,
    origin: Timestamp,
    trace: &mut Rng,
) -> Result<Arrivals> {
    let ctx = || -> Result<WorkloadCtx> {
        Ok(WorkloadCtx::from_parts(
            gen,
            topology,
            tenancy.tenants.clone(),
            tenancy.queues.clone(),
            tenancy.classes.clone(),
        )?)
    };
    Ok(match &scenario.workloads {
        WorkloadSource::Synthetic {
            dist,
            arrivals,
            count,
        } => {
            let generator =
                ArrivalGenerator::new(*arrivals, dist.clone(), ctx()?, scenario.seed, origin)
                    .map_err(|error| error.at("workloads.synthetic"))?;
            Arrivals::Generated(Box::new(generator.with_count(*count)))
        }
        WorkloadSource::Trace { .. } => Arrivals::Listed(
            imported(scenario, topology, tenancy, model, gpus, origin, trace)?.into(),
        ),
        WorkloadSource::Explicit(listed) => {
            let mut listed = listed.clone();
            listed.sort_by_key(|timed| timed.at_ms);
            Arrivals::Listed(listed.into())
        }
        WorkloadSource::Adversarial { set, at_ms } => {
            let mut ctx = ctx()?;
            let begins = Timestamp::from_millis(origin.as_millis().saturating_add(*at_ms));
            ctx.at(begins);
            let made = match set {
                AdversarialSet::FragmentationTrap => fragmentation_trap(&mut ctx, topology)?,
                AdversarialSet::StarvationTrap { small } => {
                    starvation_trap(&mut ctx, topology, *small)?
                }
                AdversarialSet::QuotaStorm => quota_storm(&mut ctx)?,
            };
            // Each arrives when it says it was handed in. The gang
            // of a fragmentation trap, the last of its set, comes
            // once the small jobs have had two cycles to be placed
            // in: the trap is to fragment first and ask then.
            let last = made.len().saturating_sub(1);
            let trap = matches!(set, AdversarialSet::FragmentationTrap);
            let mut listed: Vec<TimedWorkload> = made
                .into_iter()
                .enumerate()
                .map(|(index, workload)| {
                    let said = workload.submitted_at().as_millis();
                    let mut at_ms = said.saturating_sub(origin.as_millis());
                    if trap && index == last {
                        at_ms += 2 * scenario.engine.cycle_interval_ms;
                    }
                    TimedWorkload { at_ms, workload }
                })
                .collect();
            listed.sort_by_key(|timed| timed.at_ms);
            Arrivals::Listed(listed.into())
        }
    })
}

/// What the workloads of a scenario ask for, worked out before
/// anything runs: see [`offered_load`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct OfferedLoad {
    /// The workloads that arrive by the horizon.
    pub arrivals: u64,
    /// The GPU time they ask for within the horizon, in
    /// GPU-milliseconds: for each, its GPUs for as long as it expects
    /// to run, or until the horizon if that comes first.
    pub requested_gpu_ms: u64,
    /// The GPUs of the cluster, all of them healthy as the run begins.
    pub gpus: u32,
    /// The horizon.
    pub horizon_ms: u64,
}

impl OfferedLoad {
    /// The offered load in basis points: the GPU time asked for over
    /// the GPU time there is, the cluster's healthy GPUs for the whole
    /// horizon. Above 10 000 where more is asked for than there is.
    #[must_use]
    pub fn offered_bp(&self) -> u32 {
        let there_is = u128::from(self.gpus) * u128::from(self.horizon_ms);
        if there_is == 0 {
            return 0;
        }
        let bp = u128::from(self.requested_gpu_ms) * 10_000 / there_is;
        u32::try_from(bp).unwrap_or(u32::MAX)
    }
}

/// The load `scenario` offers its cluster, from the sequence of its
/// arrivals as a run of it generates them — the same workloads at the
/// same times — without running anything.
///
/// Each workload that arrives by the horizon asks for its GPUs from
/// its arrival for as long as its job would run at ideal speed, as the
/// scenario's job model has it, or until the horizon. Waiting,
/// start-up, checkpoints and restarts are not in it: it is what is
/// asked for, not what is used. Background jobs are not arrivals and
/// are not counted. Of a closed loop only the first workload of every
/// user is known before the run; the rest arrive as the others end.
///
/// # Errors
///
/// As [`World::build`], for what of the scenario it reads: the
/// cluster, the tenancy, the policy and the workloads.
pub fn offered_load(scenario: &Scenario) -> Result<OfferedLoad> {
    scenario.validate()?;
    let site = Site::of(scenario)?;
    let gen = GenConfig::new(scenario.seed);
    let origin = VirtualClock::default().origin();
    let mut arrivals = arrivals_of(
        scenario,
        &gen,
        &site.topology,
        &site.tenancy,
        &site.model,
        site.gpus,
        origin,
        &mut gen.rng("trace"),
    )?;
    let horizon = scenario.horizon_ms;
    let mut offered = OfferedLoad {
        arrivals: 0,
        requested_gpu_ms: 0,
        gpus: site.gpus,
        horizon_ms: horizon,
    };
    let mut now = 0;
    loop {
        let next = match &mut arrivals {
            Arrivals::Generated(generator) => {
                let next = generator.next(now);
                if let Some(error) = generator.error() {
                    return Err(error.clone());
                }
                next
            }
            Arrivals::Listed(listed) => listed
                .pop_front()
                .map(|timed| (timed.at_ms.max(now), timed.workload)),
        };
        let Some((at, workload)) = next else {
            break;
        };
        if at > horizon {
            break;
        }
        now = at;
        let runs = JobState::new(&workload, &scenario.jobs)
            .target_ms()
            .min(horizon - at);
        offered.arrivals += 1;
        offered.requested_gpu_ms = offered
            .requested_gpu_ms
            .saturating_add(u64::from(workload.total_gpus()).saturating_mul(runs));
    }
    Ok(offered)
}

impl World {
    // -- Building ------------------------------------------------------

    /// The world of `scenario`, at the start of its run: the cluster
    /// bootstrapped, the background jobs on it, and the first events
    /// scheduled — the first arrival, every fault, the first sample,
    /// the engine's first wake-up, and the end.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the scenario does not
    /// [validate](Scenario::validate), or names a cluster, a trace or
    /// a fault plan that cannot be read; [`SimError::Runtime`] if the
    /// scheduler cannot be started on it; [`SimError::Testkit`] if a
    /// generator refuses what the scenario asks of it.
    pub fn build(scenario: Scenario) -> Result<Self> {
        scenario.validate()?;
        let seed = scenario.seed;
        let gen = GenConfig::new(seed);
        let Site {
            spec,
            topology,
            model,
            gpus,
            tenancy,
            policy,
        } = Site::of(&scenario)?;

        // The scheduler, on the world's clock.
        let clock = VirtualClock::default();
        let bundle = BootstrapBundle {
            // Not looked at: the topology is the specification.
            cluster: match &scenario.cluster {
                ClusterSource::Preset(preset) => *preset,
                _ => ClusterPreset::Tiny,
            },
            topology: spec,
            tenants: tenancy.tenants.clone(),
            projects: tenancy.projects.clone(),
            queues: tenancy.queues.clone(),
            classes: tenancy.classes.clone(),
            policy: policy.clone(),
        };
        let runtime = SteppedRuntime::with_clock(
            bundle,
            engine_config(&scenario.engine, &policy),
            None,
            clock.shared(),
        )
        .map_err(runtime_error)?;

        // Where the workloads come from.
        let mut rngs = Rngs {
            background: gen.rng("background"),
            faults: gen.faults_rng(),
            trace: gen.rng("trace"),
        };
        let origin = clock.origin();
        let arrivals = arrivals_of(
            &scenario,
            &gen,
            &topology,
            &tenancy,
            &model,
            gpus,
            origin,
            &mut rngs.trace,
        )?;

        // The faults.
        let (plan, repair_after_ms) = match &scenario.faults {
            FaultSource::None => (FaultPlan::default(), FaultModel::default().repair_after_ms),
            FaultSource::Model(model) => (
                generate_plan(model, &topology, scenario.horizon_ms, &mut rngs.faults),
                model.repair_after_ms,
            ),
            FaultSource::Plan(path) => (
                plan_in(&scenario, path)?,
                FaultModel::default().repair_after_ms,
            ),
            FaultSource::Inline(plan) => {
                let mut plan = plan.clone();
                plan.sort();
                (plan, FaultModel::default().repair_after_ms)
            }
        };

        let agents = SimAgents::new(scenario.agents.clone(), gen.rng("agents"));
        let mut world = Self {
            perf: SpeedModel::new(topology.clone())?,
            faults: ActiveFaults::new(topology.clone()),
            metrics: Metrics::new(topology.gpu_count()),
            agents,
            runtime,
            clock,
            queue: EventQueue::new(),
            jobs: BTreeMap::new(),
            rngs,
            event_log: EventLog::new(),
            counters: WorldCounters::default(),
            topology,
            policy,
            model,
            queues: tenancy.queues,
            plan: plan.events,
            repair_after_ms,
            arrivals,
            incoming: BTreeMap::new(),
            next_arrival: 0,
            meta: BTreeMap::new(),
            seen: BTreeMap::new(),
            failing_since: BTreeMap::new(),
            flaps: BTreeMap::new(),
            failures: Vec::new(),
            wake: None,
            unsent: VecDeque::new(),
            in_flight: Vec::new(),
            maybe_over: BTreeSet::new(),
            over: false,
            lazy: false,
            reports: None,
            scenario,
        };
        world.preload_background()?;

        // The first events.
        for index in 0..world.plan.len() {
            let (at, event) = &world.plan[index];
            let index = u32::try_from(index).map_err(|_| runtime_error("too many faults"))?;
            let event = match event {
                FaultEvent::Repair { .. } => SimEvent::Repair { index },
                _ => SimEvent::Fault { index },
            };
            world.schedule(*at, event)?;
        }
        world.schedule_next_arrival(0)?;
        world.schedule(0, SimEvent::Sample)?;
        if world.scenario.stop.at_horizon {
            let horizon = world.scenario.horizon_ms;
            world.queue.schedule(horizon, SimEvent::End)?;
        }
        world.request_wake(0)?;
        Ok(world)
    }

    /// Puts the background jobs of the scenario on the cluster: each a
    /// workload that already runs, on the allocation the testkit's
    /// generator laid out, in the first queue whose guarantee has room
    /// for it. A job no queue has room for is left out, so that the
    /// run begins in a state the scheduler could have made itself.
    fn preload_background(&mut self) -> Result<()> {
        let Some(background) = self.scenario.background else {
            return Ok(());
        };
        let jobs = occupancy(
            &self.topology,
            &mut self.rngs.background,
            background.target_bp,
            background.pattern,
            self.clock.now(),
        )?;
        let mut used: Vec<u32> = vec![0; self.queues.len()];
        for job in jobs {
            let runtime_ms = background.runtime.sample(&mut self.rngs.background).max(1);
            let allocation = &job.allocation;
            let held = allocation.gpus();
            let size = u32::try_from(held.len()).unwrap_or(u32::MAX);
            let Some(model) = held
                .first()
                .and_then(|gpu| self.topology.gpu(*gpu))
                .map(|gpu| gpu.spec.model().clone())
            else {
                continue;
            };
            let room = self.queues.iter().zip(&used).position(|(queue, used)| {
                queue.quota().guaranteed_for(&model).saturating_sub(*used) >= size
            });
            let Some(place) = room else {
                self.counters.background_left_out += 1;
                continue;
            };
            let queue = &self.queues[place];
            let class = match "normal".parse() {
                Ok(normal) if queue.allows(&normal) => normal,
                _ => match queue.allowed_priority_classes().first() {
                    Some(class) => class.clone(),
                    None => continue,
                },
            };
            // Workers of one tensor group each, as the generator laid
            // them out.
            let group = if job.group > 0 && size.is_multiple_of(job.group) {
                job.group
            } else {
                1
            };
            let shape = ParallelismShape::new(group, 1, size / group, 1, 1)
                .map_err(|error| runtime_error(format_args!("a background job: {error}")))?;
            let made =
                (|| -> core::result::Result<Workload, topsched_core::model::error::ModelError> {
                    let workers = RoleSet::new(
                        "worker",
                        size / group,
                        group,
                        Some(shape),
                        Some(comm_profile_for(&shape)),
                    )?;
                    let lifecycle = LifecyclePolicy::new(
                        true,
                        BACKGROUND_GRACE,
                        None,
                        None,
                        Some(DurationMs::from_millis(runtime_ms)),
                    )?;
                    Workload::new(
                        allocation.workload().clone(),
                        queue.tenant().clone(),
                        queue.project().clone(),
                        queue.id().clone(),
                        class,
                        WorkloadKind::Training,
                        vec![workers],
                        Constraints::for_gpu(GpuSelector::Model(model)),
                        Preferences::default(),
                        SparePolicy::NONE,
                        lifecycle,
                        self.clock.now(),
                    )
                })();
            let workload =
                made.map_err(|error| runtime_error(format_args!("a background job: {error}")))?;
            self.runtime
                .preload_running(workload.clone(), allocation)
                .map_err(runtime_error)?;
            used[place] += size;
            self.counters.background_jobs += 1;
            self.jobs.insert(
                workload.id().clone(),
                JobState::new(&workload, &self.scenario.jobs),
            );
            self.meta.insert(
                workload.id().clone(),
                JobMeta {
                    spec: workload,
                    submitted_ms: 0,
                    first_running_ms: None,
                    finished_ms: None,
                    background: true,
                },
            );
        }
        Ok(())
    }

    // -- Looking at it -------------------------------------------------

    /// Whether the engine passes over the cycles that have nothing to
    /// decide, and from now on does or does not.
    ///
    /// On a quiet cluster most cycles start because the interval has
    /// passed, find nothing waiting and nothing due, and write their
    /// own number. With `lazy` set, when the engine wakes and nothing
    /// has happened since its last step — no signal waits, the store
    /// is as the engine last saw it — the world asks the engine whether
    /// a cycle on the timer could decide anything
    /// ([`has_time_dependent_work`](topsched_runtime::engine::EngineCore::has_time_dependent_work):
    /// a workload that waits, a reservation, a deadline that has come),
    /// and if not, steps it
    /// [lazily](topsched_runtime::engine::EngineCore::step_lazily): the
    /// lease is kept and the timer runs on, and the cycle is not run.
    ///
    /// Every cycle that does run starts when it would have and decides
    /// on the same cluster, so the run comes to the same: the same
    /// workloads on the same GPUs at the same times, the same metrics.
    /// What differs is what follows from how many cycles there were:
    /// the numbers of the cycles, which the IDs of allocations end in,
    /// the revisions of the store, and the counts of steps and cycles.
    /// A policy with `tie_shuffle` draws the order of equal workloads
    /// from the cycle's number; under such a policy nothing is passed
    /// over, whatever is set here.
    ///
    /// Not set in a world as it is built. A
    /// [`Runner`](crate::runner::Runner) sets it.
    pub fn set_lazy(&mut self, lazy: bool) {
        self.lazy = lazy && !self.policy.tie_shuffle;
    }

    /// Whether the engine passes over cycles with nothing to decide.
    #[must_use]
    pub fn is_lazy(&self) -> bool {
        self.lazy
    }

    /// Keeps the reports of the engine's steps from now on, or no
    /// longer: see [`take_step_reports`](Self::take_step_reports).
    pub fn keep_step_reports(&mut self, keep: bool) {
        self.reports = keep.then(Vec::new);
    }

    /// The reports of the engine's steps since they were last taken,
    /// if they are [kept](Self::keep_step_reports).
    pub fn take_step_reports(&mut self) -> Vec<StepReport> {
        self.reports
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Whether every workload has arrived and is over: none is still
    /// to come, and none waits or runs.
    #[must_use]
    pub fn all_done(&self) -> bool {
        self.incoming.is_empty() && self.meta.values().all(|meta| meta.finished_ms.is_some())
    }

    /// Ends the run now, before its end has come: every job and every
    /// count is brought up to the time on the clock, and nothing more
    /// happens.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if a job cannot be brought up to now.
    pub fn end(&mut self) -> Result<()> {
        if self.over {
            return Ok(());
        }
        self.finish()
    }

    /// Carries out a fault that is in no plan, now: for trying what a
    /// failure at a moment of one's choosing does. It is taken down in
    /// the event log, as a note `injected`.
    ///
    /// # Errors
    ///
    /// As the [injector](injector::inject).
    pub fn inject(&mut self, event: &FaultEvent) -> Result<()> {
        self.note("injected", format!("{event:?}"));
        injector::inject(self, event)
    }

    /// The time of the run, in milliseconds from its start.
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        self.clock.elapsed_ms()
    }

    /// Whether the run is over: its end has come, or nothing is left
    /// to happen.
    #[must_use]
    pub fn is_over(&self) -> bool {
        self.over
    }

    /// The cluster.
    #[must_use]
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topology
    }

    /// The policy the scheduler runs.
    #[must_use]
    pub fn policy(&self) -> &PolicyConfig {
        &self.policy
    }

    /// The fault events of the run, each with its time: the plan, and
    /// the repairs the injector has added to it.
    #[must_use]
    pub fn plan(&self) -> &[(u64, FaultEvent)] {
        &self.plan
    }

    /// The jobs that failed, in the order they did.
    #[must_use]
    pub fn failures(&self) -> &[JobFailure] {
        &self.failures
    }

    /// The allocations that have not ended, as the world last saw
    /// them, in the order of their IDs.
    pub fn allocations(&self) -> impl Iterator<Item = &Allocation> + '_ {
        self.seen
            .values()
            .map(|seen| &seen.allocation)
            .filter(|allocation| !allocation.state().is_terminal())
    }

    /// The Running allocations with a GPU or the NIC of a rank down,
    /// each with its workload, the first GPU that is down, and since
    /// when the allocation has had failed hardware under it.
    #[must_use]
    pub fn on_failed_hardware(&self) -> Vec<(AllocationId, WorkloadId, GpuId, u64)> {
        self.allocations()
            .filter(|allocation| allocation.state() == AllocationState::Running)
            .filter_map(|allocation| {
                let (gpu, _) = self.faults.failed_gpu(allocation)?;
                let since = self
                    .failing_since
                    .get(allocation.id())
                    .copied()
                    .unwrap_or(self.now_ms());
                Some((
                    allocation.id().clone(),
                    allocation.workload().clone(),
                    gpu,
                    since,
                ))
            })
            .collect()
    }

    /// The state the engine holds, for the testkit's state invariants:
    /// the engine's mirror, as of its last step.
    #[must_use]
    pub fn state_subject(&self) -> StateSubject<'_> {
        StateSubject::of_mirror(self.runtime.engine().mirror())
    }

    /// The store, for the testkit's store invariants: as it is now.
    #[must_use]
    pub fn store_subject(&self) -> StoreSubject<'_> {
        StoreSubject::new(&**self.runtime.store())
    }

    /// The event log, for the testkit's liveness invariants.
    #[must_use]
    pub fn trace_subject(&self) -> TraceSubject<'_> {
        TraceSubject::new(&self.event_log, &self.policy)
    }

    /// What the run has come to so far: see [`Summary`].
    #[must_use]
    pub fn summary(&self) -> Summary {
        let now = self.now_ms();
        let usage: Vec<JobUsage> = self
            .jobs
            .iter()
            .filter_map(|(id, job)| {
                let meta = self.meta.get(id)?;
                let mut job = job.clone();
                job.advance(now).ok()?;
                Some(JobUsage {
                    queue: meta.spec.queue().to_string(),
                    kind: meta.spec.kind(),
                    accounting: *job.accounting(),
                    gpus: meta.spec.total_gpus(),
                    lifetime_ms: meta
                        .finished_ms
                        .unwrap_or(now)
                        .saturating_sub(meta.submitted_ms),
                })
            })
            .collect();
        let weights = self
            .queues
            .iter()
            .map(|queue| (queue.id().to_string(), queue.fair_share_weight()))
            .collect();
        let mut metrics = self.metrics.clone();
        metrics.advance(now);
        let mut summary = metrics.summary(&usage, &weights);
        // The waits, with the workloads that have not started yet
        // counted as having waited until now.
        let mut waits = metrics.wait_ms;
        for meta in self.meta.values() {
            let waits_still =
                !meta.background && meta.first_running_ms.is_none() && meta.finished_ms.is_none();
            if waits_still {
                waits
                    .entry(meta.spec.priority_class().to_string())
                    .or_default()
                    .record(now.saturating_sub(meta.submitted_ms));
            }
        }
        summary.censored_wait_ms = waits
            .iter()
            .map(|(class, histogram)| (class.clone(), Quantiles::of(histogram)))
            .collect();
        summary
    }

    // -- Scheduling ----------------------------------------------------

    /// Schedules `event` at `at`, or now if that is past. An event
    /// after the end of the run is not scheduled: it would not happen.
    pub(crate) fn schedule(&mut self, at: u64, event: SimEvent) -> Result<()> {
        if self.scenario.stop.at_horizon && at > self.scenario.horizon_ms {
            return Ok(());
        }
        self.queue.schedule(at.max(self.queue.now()), event)?;
        Ok(())
    }

    fn schedule_all(&mut self, events: Vec<(u64, SimEvent)>) -> Result<()> {
        for (at, event) in events {
            self.schedule(at, event)?;
        }
        Ok(())
    }

    /// Sees to it that the engine wakes at `at`, or before.
    pub(crate) fn request_wake(&mut self, at: u64) -> Result<()> {
        let at = at.max(self.queue.now());
        if let Some((id, pending)) = self.wake {
            if pending <= at {
                return Ok(());
            }
            self.queue.cancel(id);
        }
        if self.scenario.stop.at_horizon && at > self.scenario.horizon_ms {
            self.wake = None;
            return Ok(());
        }
        let id = self.queue.schedule(at, SimEvent::EngineWake)?;
        self.wake = Some((id, at));
        Ok(())
    }

    /// Takes the next arrival from its source and schedules it.
    fn schedule_next_arrival(&mut self, now: u64) -> Result<()> {
        let next = match &mut self.arrivals {
            Arrivals::Generated(generator) => {
                let next = generator.next(now);
                if let Some(error) = generator.error() {
                    return Err(error.clone());
                }
                next
            }
            Arrivals::Listed(listed) => listed
                .pop_front()
                .map(|timed| (timed.at_ms.max(now), timed.workload)),
        };
        let Some((at, workload)) = next else {
            return Ok(());
        };
        if self.scenario.stop.at_horizon && at > self.scenario.horizon_ms {
            return Ok(());
        }
        let index = self.next_arrival;
        self.next_arrival += 1;
        self.incoming.insert(index, workload);
        self.schedule(at, SimEvent::Arrival { index })
    }

    // -- The log -------------------------------------------------------

    /// Takes what the scheduler has logged into the world's log, and
    /// counts its decisions.
    pub(crate) fn absorb_log(&mut self) {
        let log = self.runtime.take_log();
        for entry in log.entries() {
            if let Event::Decision(record) = &entry.event {
                self.on_decision(record);
            }
        }
        self.event_log.append(log);
    }

    /// Takes a note down in the event log, as of now.
    pub(crate) fn note(&mut self, code: &str, detail: String) {
        self.absorb_log();
        self.counters.notes += 1;
        let event = Event::Note {
            code: code.to_owned(),
            detail,
        };
        self.event_log
            .record(self.runtime.steps(), self.clock.now(), event);
    }

    /// A warning of the simulator's own.
    pub(crate) fn warn(&mut self, detail: String) {
        self.metrics.counters.warnings += 1;
        self.note("warning", detail);
    }

    // -- Signals -------------------------------------------------------

    /// Hands `signal` to the scheduler, and wakes it.
    pub(crate) fn send(&mut self, signal: Signal) -> Result<()> {
        self.unsent.push_back(signal);
        self.flush_signals();
        // The world's log has it as soon as the scheduler's has.
        self.absorb_log();
        self.request_wake(self.now_ms())
    }

    /// Puts the signals that wait into the engine's inbox, as far as
    /// it has room.
    fn flush_signals(&mut self) {
        while let Some(signal) = self.unsent.pop_front() {
            if self.runtime.push_signal(signal.clone()).is_ok() {
                self.counters.signals_sent += 1;
                self.in_flight.push(signal);
            } else {
                // No room: it waits its turn, ahead of the rest.
                self.unsent.push_front(signal);
                break;
            }
        }
    }

    /// Starts the engine again, as after a crash, and hands in again
    /// the signals the engine that crashed had taken and not acted
    /// on.
    pub(crate) fn restart_engine(&mut self) -> Result<()> {
        self.absorb_log();
        self.runtime.restart_engine().map_err(runtime_error)?;
        self.counters.engine_restarts += 1;
        self.counters.signals_redelivered += self.in_flight.len() as u64;
        for signal in self.in_flight.drain(..).rev() {
            self.unsent.push_front(signal);
        }
        self.flush_signals();
        if let Some((id, _)) = self.wake.take() {
            self.queue.cancel(id);
        }
        self.request_wake(self.now_ms())
    }

    // -- One event -----------------------------------------------------

    /// Takes the next event, moves the clock to its time and carries
    /// it out. Returns the event with its time; `None` once the run
    /// is over.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the scheduler fails, or the job model
    /// is asked for a step that cannot be. The run cannot go on then.
    pub fn step(&mut self) -> Result<Option<(u64, SimEvent)>> {
        if self.over {
            return Ok(None);
        }
        let next = match self.queue.peek_time() {
            Some(at) => self.queue.pop_due(at),
            None => None,
        };
        let Some((at, event)) = next else {
            self.finish()?;
            return Ok(None);
        };
        self.clock.advance_to(at)?;
        self.counters.events += 1;
        match &event {
            SimEvent::Arrival { index } => self.on_arrival(at, *index)?,
            SimEvent::JobEnd {
                workload,
                generation,
            } => self.on_job_end(at, workload, *generation)?,
            SimEvent::Checkpoint {
                workload,
                generation,
            } => self.on_checkpoint_due(at, workload, *generation)?,
            SimEvent::AgentSignal { signal, generation } => {
                self.on_agent_signal(at, signal, *generation)?;
            }
            SimEvent::Fault { index } => injector::fault(self, at, *index)?,
            SimEvent::Repair { index } => injector::repair(self, at, *index)?,
            SimEvent::FlapToggle { link, remaining } => {
                injector::flap_toggle(self, at, *link, *remaining)?;
            }
            SimEvent::EngineWake => self.on_engine_wake(at)?,
            SimEvent::Sample => self.on_sample(at)?,
            SimEvent::End => self.finish()?,
        }
        Ok(Some((at, event)))
    }

    /// Carries out every event before `at_ms`, and then moves the
    /// clock to `at_ms`: the world as it is at that moment, before
    /// anything of that moment has happened. Returns the events that
    /// were carried out. For doing something to the world at a time
    /// of one's choosing, such as injecting a fault.
    ///
    /// A time that is past, or after the end of the run, moves
    /// nothing.
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step).
    pub fn run_until(&mut self, at_ms: u64) -> Result<Vec<(u64, SimEvent)>> {
        let mut events = Vec::new();
        while !self.over && self.queue.peek_time().is_some_and(|next| next < at_ms) {
            events.extend(self.step()?);
        }
        if !self.over && at_ms > self.now_ms() {
            self.clock.advance_to(at_ms)?;
        }
        Ok(events)
    }

    /// Runs until the run is over, and returns how many events were
    /// carried out. A plain loop over [`step`](Self::step): what a
    /// runner adds — invariants as it goes, conditions to stop on, a
    /// report — it adds around its own.
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step).
    pub fn run_to_end(&mut self) -> Result<u64> {
        let before = self.counters.events;
        while self.step()?.is_some() {}
        Ok(self.counters.events - before)
    }

    /// The end of the run: every job and every count is brought up to
    /// now.
    fn finish(&mut self) -> Result<()> {
        let now = self.now_ms();
        self.absorb_log();
        for job in self.jobs.values_mut() {
            job.advance(now)?;
        }
        self.metrics.advance(now);
        self.over = true;
        Ok(())
    }

    fn on_arrival(&mut self, now: u64, index: u32) -> Result<()> {
        let Some(workload) = self.incoming.remove(&index) else {
            return Ok(());
        };
        self.schedule_next_arrival(now)?;
        let id = workload.id().clone();
        self.metrics.counters.submitted += 1;
        match self.runtime.submit(workload.clone()) {
            Ok(_) => {
                self.jobs
                    .insert(id.clone(), JobState::new(&workload, &self.scenario.jobs));
                self.meta.insert(
                    id,
                    JobMeta {
                        spec: workload,
                        submitted_ms: now,
                        first_running_ms: None,
                        finished_ms: None,
                        background: false,
                    },
                );
                self.absorb_log();
                self.request_wake(now)
            }
            Err(EmbeddedError::Engine(EngineError::Refused(why))) => {
                self.metrics.counters.rejected += 1;
                self.note("submission_refused", why);
                self.arrival_over(now, &id)
            }
            Err(other) => Err(runtime_error(other)),
        }
    }

    /// Tells a closed loop that `workload` is over, and schedules what
    /// its user hands in next.
    fn arrival_over(&mut self, now: u64, workload: &WorkloadId) -> Result<()> {
        let resumed = match &mut self.arrivals {
            Arrivals::Generated(generator) => generator.on_workload_done(workload, now),
            Arrivals::Listed(_) => false,
        };
        if resumed {
            self.schedule_next_arrival(now)?;
        }
        Ok(())
    }

    /// The job of `workload`, if `generation` is the one it is in.
    fn current_job(&mut self, workload: &WorkloadId, generation: u32) -> Option<&JobState> {
        match self.jobs.get(workload) {
            Some(job) if job.is_current(generation) => Some(job),
            _ => {
                self.counters.stale_job_events += 1;
                None
            }
        }
    }

    /// Takes a step of a job: its new state, the events it schedules,
    /// and what it has to tell the scheduler.
    fn apply(&mut self, workload: &WorkloadId, step: Step) -> Result<()> {
        self.jobs.insert(workload.clone(), step.state);
        self.schedule_all(step.schedule)?;
        match step.effect {
            Some(effect @ JobEffect::SpareSwap { .. }) => self.send(effect.signal()),
            Some(JobEffect::Finished(finished)) => {
                // An allocation that is on its way out already is not
                // told that its job is done.
                let runs = self
                    .seen
                    .get(&finished.allocation)
                    .is_some_and(|seen| seen.allocation.state() == AllocationState::Running);
                if runs {
                    self.send(Signal::JobFinished {
                        workload: finished.workload,
                    })
                } else {
                    Ok(())
                }
            }
            None => Ok(()),
        }
    }

    fn on_job_end(&mut self, now: u64, workload: &WorkloadId, generation: u32) -> Result<()> {
        let Some(job) = self.current_job(workload, generation) else {
            return Ok(());
        };
        let step = job.on_end(now)?;
        self.apply(workload, step)
    }

    fn on_checkpoint_due(
        &mut self,
        now: u64,
        workload: &WorkloadId,
        generation: u32,
    ) -> Result<()> {
        let Some(job) = self.current_job(workload, generation) else {
            return Ok(());
        };
        let step = job.on_checkpoint(now)?;
        self.apply(workload, step)
    }

    fn on_agent_signal(&mut self, now: u64, signal: &Signal, generation: u32) -> Result<()> {
        // The acknowledgement of a checkpoint is its job's.
        if let Signal::CheckpointAck { workload } = signal {
            if self.current_job(workload, generation).is_none() {
                return Ok(());
            }
            if let Some(job) = self.jobs.get_mut(workload) {
                job.advance(now)?;
            }
            return self.send(signal.clone());
        }
        match self.agents.deliver(signal, generation) {
            Delivery::Stale => Ok(()),
            Delivery::Send => self.send(signal.clone()),
            Delivery::Rebound => match signal.allocation() {
                Some(allocation) => self.on_rebound(now, &allocation.clone()),
                None => Ok(()),
            },
        }
    }

    fn on_sample(&mut self, now: u64) -> Result<()> {
        let mirror = self.runtime.engine().mirror();
        let mut pending: BTreeMap<String, u32> = BTreeMap::new();
        for entry in mirror.queues.pending().values() {
            *pending.entry(entry.class.to_string()).or_default() += 1;
        }
        let snapshot = &mirror.snapshot;
        let site = TopologyLevel::Site;
        let reading = ClusterReading {
            pending,
            fragmentation_bp: (
                snapshot.fragmentation_bp(site, &self.model, 8),
                snapshot.fragmentation_bp(site, &self.model, 72),
            ),
            largest_gang: (
                snapshot.largest_placeable_gang(site, &self.model, 8).1,
                snapshot.largest_placeable_gang(site, &self.model, 72).1,
            ),
        };
        self.metrics.sample(now, reading);
        let every = self.scenario.metrics.sample_every_ms.max(1);
        self.schedule(now.saturating_add(every), SimEvent::Sample)
    }

    // -- The engine ----------------------------------------------------

    fn on_engine_wake(&mut self, now: u64) -> Result<()> {
        self.wake = None;
        for round in 0..MAX_SYNC_STEPS {
            self.flush_signals();
            let report = if round == 0 && self.nothing_happened() {
                let before = self.runtime.engine().cycles_passed_over();
                let report = self.runtime.step_lazily().map_err(runtime_error)?;
                self.counters.cycles_passed_over +=
                    self.runtime.engine().cycles_passed_over() - before;
                report
            } else {
                self.runtime.step().map_err(runtime_error)?
            };
            self.counters.engine_steps += 1;
            if let Some(reports) = &mut self.reports {
                reports.push(report.clone());
            }
            if report.ran_cycle {
                self.metrics.counters.cycles += 1;
                if self.runtime.engine().inbox().is_empty() {
                    self.in_flight.clear();
                }
            }
            // What the step committed, the next step's view has.
            let view = self.runtime.engine().mirror().revision;
            if self.runtime.store().current_revision() <= view {
                break;
            }
        }
        self.observe(now)?;
        let next = self.runtime.engine().next_wakeup(self.clock.now());
        let at = next
            .as_millis()
            .saturating_sub(self.clock.origin().as_millis());
        // Never in the millisecond that was just dealt with.
        self.request_wake(at.max(now + 1))
    }

    /// Whether the engine may be stepped lazily: the world is
    /// [lazy](Self::set_lazy), nothing has happened since the engine's
    /// last step, and the engine says a cycle on the timer could
    /// decide nothing.
    fn nothing_happened(&self) -> bool {
        if !self.lazy || !self.unsent.is_empty() {
            return false;
        }
        let engine = self.runtime.engine();
        engine.inbox().is_empty()
            && self.runtime.store().current_revision() <= engine.mirror().revision
            && !engine.has_time_dependent_work(self.clock.now())
    }

    /// Reacts to what the engine's view shows since the world last
    /// looked.
    fn observe(&mut self, now: u64) -> Result<()> {
        self.absorb_log();

        // The allocations that are new or have changed, and those
        // that are gone.
        let (changed, gone) = {
            let mirror = self.runtime.engine().mirror();
            let changed: Vec<(Allocation, Option<Revision>)> = mirror
                .snapshot
                .allocations()
                .iter()
                .filter_map(|(id, allocation)| {
                    let revision = mirror.allocation_revs.get(id).copied();
                    let known = self.seen.get(id);
                    let same = known.is_some_and(|seen| match revision {
                        Some(_) => seen.revision == revision,
                        None => &seen.allocation == allocation,
                    });
                    (!same).then(|| (allocation.clone(), revision))
                })
                .collect();
            let gone: Vec<AllocationId> = self
                .seen
                .keys()
                .filter(|id| mirror.snapshot.allocation(id).is_none())
                .cloned()
                .collect();
            (changed, gone)
        };
        // What is given up first, then what is taken: a cycle that
        // releases a GPU may give it to another allocation at once,
        // and the one must not undo the other.
        for (allocation, _) in &changed {
            let Some(seen) = self.seen.get(allocation.id()) else {
                continue;
            };
            let kept = if allocation.state().is_terminal() {
                Vec::new()
            } else {
                allocation.gpus()
            };
            for gpu in &seen.gpus {
                if !kept.contains(gpu) {
                    self.metrics.set_hold(*gpu, Hold::None, now);
                }
            }
        }
        for id in &gone {
            if let Some(seen) = self.seen.get(id) {
                for gpu in &seen.gpus {
                    self.metrics.set_hold(*gpu, Hold::None, now);
                }
            }
        }
        for (allocation, revision) in changed {
            self.on_allocation(now, allocation, revision)?;
        }
        for id in gone {
            if let Some(seen) = self.seen.remove(&id) {
                // One that had not ended, and is gone all the same.
                if !seen.allocation.state().is_terminal() {
                    self.on_allocation_released(now, &seen.allocation)?;
                }
            }
            self.agents.on_gone(&id);
        }

        for notice in self.runtime.take_notices() {
            self.on_notice(&notice)?;
        }

        self.refresh_failing();

        // Workloads that may be over, now that the view is fresh.
        for workload in std::mem::take(&mut self.maybe_over) {
            let live = self
                .runtime
                .workload(&workload)
                .is_some_and(|record| record.is_live());
            let holds = self
                .jobs
                .get(&workload)
                .is_some_and(|job| job.allocation().is_some());
            if !live && !holds {
                self.finish_workload(now, &workload)?;
            }
        }
        Ok(())
    }

    /// Counts a decision of the scheduler.
    fn on_decision(&mut self, record: &DecisionRecord) {
        let counters = &mut self.metrics.counters;
        match record.kind {
            DecisionKind::Placed | DecisionKind::Backfilled => {
                if record.kind == DecisionKind::Backfilled {
                    counters.backfills += 1;
                }
                let crossings = record
                    .score
                    .as_ref()
                    .map_or(0, |score| score.get(ScoreTerm::OversubCrossings));
                self.metrics.placement(crossings);
            }
            DecisionKind::RolledBack => counters.rollbacks += 1,
            DecisionKind::PreemptionPlanned => counters.preemptions_planned += 1,
            DecisionKind::PreemptionExecuted => counters.preemptions_executed += 1,
            DecisionKind::Reserved => counters.reservations += 1,
            DecisionKind::SpareSwapped => counters.spare_swaps += 1,
            DecisionKind::Resized => counters.resizes += 1,
            DecisionKind::Rejected | DecisionKind::Withdrawn => {
                if let Some(workload) = &record.workload {
                    self.maybe_over.insert(workload.clone());
                }
            }
            DecisionKind::Pending | DecisionKind::Released | DecisionKind::LifecycleAdvanced => {}
        }
    }

    /// The world sees `allocation` new, or changed.
    fn on_allocation(
        &mut self,
        now: u64,
        allocation: Allocation,
        revision: Option<Revision>,
    ) -> Result<()> {
        let id = allocation.id().clone();
        let state = allocation.state();
        let before = self.seen.get(&id);
        let was = before.map(|seen| seen.allocation.state());
        let old_gpus = before.map(|seen| seen.gpus.clone()).unwrap_or_default();
        let gpus = if state.is_terminal() {
            Vec::new()
        } else {
            allocation.gpus()
        };

        // The GPUs it holds, for the metrics.
        let hold = match state {
            AllocationState::Committed | AllocationState::FabricReady | AllocationState::Bound => {
                Hold::Starting
            }
            AllocationState::Running => Hold::Running,
            AllocationState::Releasing => Hold::Releasing,
            AllocationState::Released | AllocationState::RolledBack => Hold::None,
        };
        // What it gave up was counted before, for all that changed.
        for gpu in &gpus {
            self.metrics.set_hold(*gpu, hold, now);
        }

        // A placement the scheduler made, seen for the first time: how
        // far apart its ranks are, measured on the placement itself.
        if before.is_none() {
            if let Some(meta) = self.meta.get(allocation.workload()) {
                if !meta.background {
                    if let Ok(hops) = self.perf.hops_milli(&meta.spec, &allocation) {
                        self.metrics.placement_hops(hops);
                    }
                }
            }
        }

        // The agents.
        let signals = self.agents.on_allocation(now, &allocation, &self.faults);
        self.schedule_all(signals)?;

        self.seen.insert(
            id.clone(),
            Seen {
                allocation: allocation.clone(),
                revision,
                gpus: gpus.clone(),
            },
        );

        // The job.
        match state {
            AllocationState::Running if was != Some(AllocationState::Running) => {
                self.on_allocation_running(&id)?;
            }
            AllocationState::Running if old_gpus != gpus => {
                self.on_allocation_resized(now, &allocation)?;
            }
            AllocationState::Released if was != Some(AllocationState::Released) => {
                self.on_allocation_released(now, &allocation)?;
            }
            AllocationState::RolledBack if was != Some(AllocationState::RolledBack) => {
                self.on_allocation_rolled_back(&id)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// The speed of `workload` on `allocation`; ideal, with a warning,
    /// if the performance model cannot say.
    fn speed_of(&mut self, workload: &WorkloadId, allocation: &Allocation) -> u32 {
        let Some(meta) = self.meta.get(workload) else {
            return FULL_SPEED_BP;
        };
        let share = self.scenario.jobs.comm_share_bp;
        match self.perf.speed(&meta.spec, allocation, share) {
            Ok(speed) => speed,
            Err(error) => {
                self.warn(format!(
                    "the speed of workload {workload} on allocation {}: {error}",
                    allocation.id()
                ));
                FULL_SPEED_BP
            }
        }
    }

    /// The allocation `id` runs: its job starts. The job's speed is
    /// worked out from the allocation's ranks — the performance
    /// model's estimate of them against the cached estimate of the
    /// ideal placement of the same shape — and the job model takes it
    /// from there: it starts up, restores its checkpoint if it has
    /// one, and runs.
    ///
    /// A job that starts on hardware that is down fails at once.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the world has not seen the allocation,
    /// or its job cannot be started: it is on another allocation.
    pub fn on_allocation_running(&mut self, id: &AllocationId) -> Result<()> {
        let now = self.now_ms();
        let Some(seen) = self.seen.get(id) else {
            return Err(runtime_error(format_args!(
                "allocation {id} runs, and the world has not seen it"
            )));
        };
        let allocation = seen.allocation.clone();
        let workload = allocation.workload().clone();
        let Some(job) = self.jobs.get(&workload) else {
            // Not a workload of the run's: nothing to simulate.
            return Ok(());
        };
        let job = job.clone();
        let speed = self.speed_of(&workload, &allocation);
        let step = job.on_started(now, &Held::of(&allocation), speed)?;
        self.apply(&workload, step)?;
        if let Some(meta) = self.meta.get_mut(&workload) {
            if meta.first_running_ms.is_none() {
                meta.first_running_ms = Some(now);
                if !meta.background {
                    let class = meta.spec.priority_class().to_string();
                    let waited = now.saturating_sub(meta.submitted_ms);
                    self.metrics.workload_started(&class, waited);
                }
            }
        }
        self.check_hardware(now, &allocation)
    }

    /// Forgets since when an allocation has had hardware down under
    /// it, for every allocation that has none down any more: it was
    /// swapped away, repaired, or the allocation has ended.
    pub(crate) fn refresh_failing(&mut self) {
        let (seen, faults) = (&self.seen, &self.faults);
        self.failing_since.retain(|id, _| {
            seen.get(id).is_some_and(|seen| {
                !seen.allocation.state().is_terminal()
                    && faults.failed_gpu(&seen.allocation).is_some()
            })
        });
    }

    /// Looks at the hardware of `allocation`, which runs: if a rank of
    /// it is on hardware that is down, its job fails; if only a spare
    /// is down, the scheduler is told to give the spare up.
    fn check_hardware(&mut self, now: u64, allocation: &Allocation) -> Result<()> {
        match self.faults.failed_gpu(allocation) {
            Some((gpu, "spare")) => self.spare_failed(now, allocation, gpu),
            Some((gpu, cause)) => self.fail_job(now, allocation, gpu, cause),
            None => Ok(()),
        }
    }

    /// A hot spare of `allocation` is down. Nothing ran on it, so
    /// nothing fails: the scheduler is told, and gives it up.
    pub(crate) fn spare_failed(
        &mut self,
        now: u64,
        allocation: &Allocation,
        gpu: GpuId,
    ) -> Result<()> {
        self.failing_since
            .entry(allocation.id().clone())
            .or_insert(now);
        self.send(injector::spare_swap(allocation, gpu))
    }

    /// An allocation that runs holds other GPUs than before: a GPU was
    /// swapped, a spare given up, a service resized. Its job is
    /// counted on the GPUs it holds now, at the speed its ranks give
    /// it.
    fn on_allocation_resized(&mut self, now: u64, allocation: &Allocation) -> Result<()> {
        let workload = allocation.workload().clone();
        let Some(job) = self.jobs.get(&workload) else {
            return Ok(());
        };
        if job.allocation() != Some(allocation.id()) {
            return Ok(());
        }
        let job = job.clone();
        let speed = self.speed_of(&workload, allocation);
        let step = job.on_resized(now, Held::of(allocation).gpus, speed)?;
        self.apply(&workload, step)
    }

    /// The allocation `id` was rolled back before its workload ran on
    /// it: the job waits as it waited — nothing is lost, for it never
    /// ran here — in a new generation, and the agents forget the
    /// allocation, so that whatever was under way for it is stale.
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the job model refuses the step.
    pub fn on_allocation_rolled_back(&mut self, id: &AllocationId) -> Result<()> {
        let now = self.now_ms();
        self.agents.on_gone(id);
        let Some(workload) = self
            .seen
            .get(id)
            .map(|seen| seen.allocation.workload().clone())
        else {
            return Ok(());
        };
        let Some(job) = self.jobs.get(&workload) else {
            return Ok(());
        };
        // A job that did start on it — it ran, and the scheduler has
        // rolled the allocation back all the same — is released.
        let step = if job.allocation() == Some(id) {
            job.on_released(now)?
        } else if job.allocation().is_none() {
            job.on_rolled_back(now)?
        } else {
            return Ok(());
        };
        self.apply(&workload, step)?;
        self.maybe_over.insert(workload);
        Ok(())
    }

    /// An allocation is released: its job holds it no longer. What the
    /// job did since its last checkpoint is lost, which is nothing if
    /// it was asked to checkpoint and did.
    fn on_allocation_released(&mut self, now: u64, allocation: &Allocation) -> Result<()> {
        self.agents.on_gone(allocation.id());
        let workload = allocation.workload().clone();
        if let Some(job) = self.jobs.get(&workload) {
            if job.allocation() == Some(allocation.id()) {
                let lost_before = job.accounting().lost;
                let step = job.on_released(now)?;
                let lost = step.state.accounting().lost - lost_before;
                self.metrics.lost("stopped", lost);
                self.apply(&workload, step)?;
            }
        }
        self.maybe_over.insert(workload);
        Ok(())
    }

    /// A workload is over: finished, withdrawn or refused.
    fn finish_workload(&mut self, now: u64, workload: &WorkloadId) -> Result<()> {
        let (Some(meta), Some(job)) = (self.meta.get_mut(workload), self.jobs.get(workload)) else {
            return Ok(());
        };
        if meta.finished_ms.is_some() {
            return Ok(());
        }
        meta.finished_ms = Some(now);
        let completed = job.phase() == JobPhase::Done;
        let completion_ms = now.saturating_sub(meta.submitted_ms);
        let target = job.target_ms();
        let outcome = WorkloadOutcome {
            workload: workload.clone(),
            queue: meta.spec.queue().to_string(),
            class: meta.spec.priority_class().to_string(),
            kind: meta.spec.kind(),
            gpus: meta.spec.total_gpus(),
            submitted_ms: meta.submitted_ms,
            wait_ms: (!meta.background)
                .then(|| meta.first_running_ms.map(|ran| ran - meta.submitted_ms))
                .flatten(),
            finished_ms: now,
            completion_ms,
            completed,
            slowdown_bp: (completed && target != UNBOUNDED && target > 0).then(|| {
                u64::try_from(u128::from(completion_ms) * 10_000 / u128::from(target))
                    .unwrap_or(u64::MAX)
            }),
            speed_bp: job.speed_bp(),
            accounting: *job.accounting(),
        };
        self.metrics.workload_finished(outcome);
        self.arrival_over(now, workload)
    }

    // -- Notices -------------------------------------------------------

    /// The scheduler asks something of the world outside it:
    ///
    /// | Notice | What is done |
    /// | --- | --- |
    /// | `CheckpointRequested`, `PreemptRequested` | The job is asked to checkpoint, and the acknowledgement is scheduled for when it has. A job with nothing to checkpoint — it has not started, or is done — acknowledges at once. |
    /// | `ReleaseRequested` | The agents confirm the release after their delay. |
    /// | `RebindRequired` | For a job that failed: if hardware of the allocation is still down, the scheduler is asked again; else the agents bind afresh, and the job goes on when they have. An allocation that has not started is bound as it would have been, and one whose job runs — a service that was resized — needs nothing. |
    /// | Anything else | Counted, if it is a warning. |
    ///
    /// # Errors
    ///
    /// [`SimError::Runtime`] if the scheduler takes no more signals,
    /// or time goes back.
    pub fn on_notice(&mut self, notice: &Notice) -> Result<()> {
        let now = self.now_ms();
        match notice {
            Notice::CheckpointRequested { workload, .. } => self.checkpoint(now, workload),
            Notice::PreemptRequested { victim, .. } => self.checkpoint(now, victim),
            Notice::ReleaseRequested { allocation } => {
                let signals = self.agents.on_release_requested(now, allocation);
                self.schedule_all(signals)
            }
            Notice::RebindRequired { allocation, .. } => self.rebind(now, allocation),
            Notice::Warning { .. } => {
                self.metrics.counters.warnings += 1;
                Ok(())
            }
            Notice::ReservationCreated(_) => Ok(()),
        }
    }

    /// Asks the job of `workload` to checkpoint, and schedules its
    /// acknowledgement.
    fn checkpoint(&mut self, now: u64, workload: &WorkloadId) -> Result<()> {
        let Some(job) = self.jobs.get(workload) else {
            return Ok(());
        };
        match job.on_checkpoint_requested(now) {
            Ok(mut step) => {
                // The agents relay it: late, if they are delayed.
                let extra = self.agents.extra_delay(now);
                for (at, _) in &mut step.schedule {
                    *at = at.saturating_add(extra);
                }
                self.apply(workload, step)
            }
            // Nothing to checkpoint.
            Err(_) => self.send(Signal::CheckpointAck {
                workload: workload.clone(),
            }),
        }
    }

    /// The allocation `id` is to be bound afresh.
    fn rebind(&mut self, now: u64, id: &AllocationId) -> Result<()> {
        let Some(seen) = self.seen.get(id) else {
            return Ok(());
        };
        let allocation = seen.allocation.clone();
        if allocation.state() != AllocationState::Running {
            return Ok(());
        }
        let failed = self
            .jobs
            .get(allocation.workload())
            .is_some_and(|job| job.phase() == JobPhase::Failed && job.allocation() == Some(id));
        if !failed {
            return Ok(());
        }
        match self.faults.failed_gpu(&allocation) {
            // A spare that is down keeps no job from going on.
            Some((gpu, "spare")) => self.send(injector::spare_swap(&allocation, gpu))?,
            // Still on hardware that is down: one GPU is swapped for
            // every request.
            Some((gpu, _)) => {
                self.agents.cancel_rebind(id);
                return self.send(injector::spare_swap(&allocation, gpu));
            }
            None => {
                self.failing_since.remove(id);
            }
        }
        let signals = self.agents.on_rebind_required(now, id);
        self.schedule_all(signals)
    }

    /// The agents have bound `id` afresh: its job goes on, at the
    /// speed of the ranks it has now — unless hardware of it has gone
    /// down meanwhile, and the scheduler is asked again.
    fn on_rebound(&mut self, now: u64, id: &AllocationId) -> Result<()> {
        let Some(seen) = self.seen.get(id) else {
            return Ok(());
        };
        let allocation = seen.allocation.clone();
        let workload = allocation.workload().clone();
        let Some(job) = self.jobs.get(&workload) else {
            return Ok(());
        };
        if job.phase() != JobPhase::Failed || job.allocation() != Some(id) {
            return Ok(());
        }
        let job = job.clone();
        match self.faults.failed_gpu(&allocation) {
            Some((gpu, "spare")) => self.send(injector::spare_swap(&allocation, gpu))?,
            Some((gpu, _)) => return self.send(injector::spare_swap(&allocation, gpu)),
            None => {
                self.failing_since.remove(id);
            }
        }
        let speed = self.speed_of(&workload, &allocation);
        let step = job.on_rebound(now, speed)?;
        self.apply(&workload, step)
    }

    // -- Failures ------------------------------------------------------

    /// Hardware of `allocation`, which runs, is down: its job fails,
    /// and the scheduler is told with a `SpareSwap` that names `gpu`.
    /// A job that has failed already, and waits for the scheduler's
    /// answer, is left to that; one whose work is done has nothing to
    /// lose.
    pub(crate) fn fail_job(
        &mut self,
        now: u64,
        allocation: &Allocation,
        gpu: GpuId,
        cause: &str,
    ) -> Result<()> {
        let id = allocation.id();
        let workload = allocation.workload().clone();
        let Some(job) = self.jobs.get(&workload) else {
            return Ok(());
        };
        if job.allocation() != Some(id) {
            return Ok(());
        }
        self.failing_since.entry(id.clone()).or_insert(now);
        let Some(job) = self.jobs.get(&workload) else {
            return Ok(());
        };
        if matches!(job.phase(), JobPhase::Failed | JobPhase::Done) {
            return Ok(());
        }
        let lost_before = job.accounting().lost;
        let step = job.on_failure(now, gpu)?;
        let lost = step.state.accounting().lost - lost_before;
        self.metrics.lost(cause, lost);
        self.metrics.failure(cause);
        self.failures.push(JobFailure {
            at_ms: now,
            workload: workload.clone(),
            allocation: id.clone(),
            gpu,
            cause: cause.to_owned(),
        });
        self.note(
            "job_failed",
            format!(
                "workload {workload} on allocation {id}: {cause} failed under it, at GPU {gpu}"
            ),
        );
        self.apply(&workload, step)
    }
}
