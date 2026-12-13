//! The cycle itself.
//!
//! [`Scheduler::run`] takes [`CycleInputs`] and returns a
//! [`CycleOutput`]. It changes nothing outside itself: the output's
//! units are for the caller to commit, in order.
//!
//! # The phases
//!
//! A cycle works on copies: a working snapshot, working queues, ledger
//! and history, and the carried state. Every unit it decides is applied
//! to those at once, so each decision is made against the cluster as it
//! will be when the units before it have committed.
//!
//! 1. **Inputs.** The inputs are [validated](CycleInputs::validate) and
//!    must be for the scheduler's topology. Specs that are neither
//!    pending nor running are new submissions and are taken into their
//!    queues: the `Submit` operation goes at the head of the first unit
//!    about the workload. A spec that cannot be submitted is Rejected.
//! 2. **Signals**, in [canonical order](self#determinism): lifecycle
//!    signals by [`lifecycle`], `SpareSwap` and
//!    `ScaleReplicas` by [`resize`], and an
//!    `AdmissionCheck` becomes a `SetCheck` operation.
//! 3. **Sweep**: [`lifecycle::sweep`].
//! 4. **Preemptions in flight.** A preemption whose victims have all
//!    acknowledged, or whose deadline has come, is carried out: victims
//!    that still run are moved to Releasing, with a `ReleaseRequested`
//!    notice, and go back to waiting when the release is done. The
//!    entry is dropped; the requester's reservation keeps the room.
//!    Scheduled stops ([`CarryState::stop_deadlines`]) that are due are
//!    carried out the same way.
//! 5. **Reservations.** An Active reservation whose owner now runs is
//!    Consumed; one whose owner is gone is Cancelled; one whose time is
//!    up is Expired. Reservations that had ended before the cycle are
//!    removed.
//! 6. **Inference first**, if the policy says so: the waiting Inference
//!    workloads go through admission and placement before the others.
//! 7. **Admission and placement** of the rest: see
//!    [below](self#admission-and-placement).
//! 8. **Records.** Every unit has a [`DecisionRecord`], the carried
//!    cycle counter goes up by one, and the metrics are filled in.
//!
//! # Admission and placement
//!
//! The waiting workloads are put in order ([`OrderedQueues`]) and
//! decided by [`admit_cycle`], up to the policy's
//! [`max_admissions`](crate::policy::AdmissionLimits::max_admissions).
//! Then, in that order:
//!
//! * **Admitted.** The workload is placed: a gang by the [`Placer`],
//!   with the weights of the policy's
//!   [`WeightsPolicy`](crate::policy::WeightsPolicy), an Inference
//!   workload replica by replica by the [`ReplicaPlacer`], all replicas
//!   or none. If it does not fit and
//!   [`backfill_enabled`](crate::PolicyConfig::backfill_enabled) is
//!   set, it is tried again on the capacity the
//!   [`BackfillAdvisor`] lets it borrow from reservations.
//!   * *Placed*: a Committed allocation is added, the workload's own
//!     reservation is Consumed, the workload starts and its queue is
//!     charged for the GPUs the allocation holds, model by model. The
//!     unit is `Placed`, or `Backfilled` if it took reserved capacity;
//!     a backfilled workload is stopped when the capacity is due back.
//!   * *Not placed, for want of capacity*: if
//!     [`reservations_enabled`](crate::PolicyConfig::reservations_enabled)
//!     is set and the workload asks for at least
//!     [`reservation_min_gpus`](crate::PolicyConfig::reservation_min_gpus),
//!     the [`ReservationPlanner`] plans a reservation (`Reserved`).
//!     Otherwise, or if nothing can be reserved, and if
//!     [`preemption_enabled`](crate::PolicyConfig::preemption_enabled)
//!     is set, the [`PreemptionPlanner`] plans a preemption; if the
//!     policy's gate allows it, the victims are told to checkpoint and
//!     stop, the plan is carried in
//!     [`CarryState::preemptions_in_flight`], and the room is reserved
//!     for the requester (`PreemptionPlanned`). Whatever comes of it,
//!     the attempt is recorded with its reasons.
//! * **Blocked on capacity.** As a workload that was not placed for
//!   want of capacity.
//! * **Blocked otherwise, or Rejected.** The attempt is recorded with
//!   the reason: `Pending` or `Rejected`.
//!
//! A placement is committed only if the queue may hold the GPUs it
//! actually got, by [`CohortView::can_borrow`] on the working ledger;
//! otherwise the workload stays Pending with `QUOTA_EXCEEDED`.
//!
//! # Determinism
//!
//! The output depends on the inputs and the active policy and nothing
//! else. Signals are handled in a canonical order whatever order they
//! arrived in: by kind (`admission-check`, `fabric-ready`,
//! `fabric-failed`, `bound`, `bind-failed`, `started`,
//! `checkpoint-ack`, `spare-swap`, `scale-replicas`, `job-finished`,
//! `release-confirmed`, `withdraw`), then by what they are about, and a
//! signal given twice counts once. With
//! [`tie_shuffle`](crate::PolicyConfig::tie_shuffle), workloads that
//! are equal in everything the ordering looks at go in an order drawn
//! from the cycle's seed, with a [`SplitMix64`] on the stream
//! `tie-shuffle`, instead of by ID.
//!
//! # How often plans are made
//!
//! Planning a reservation or a preemption means looking at everything
//! that runs, and a cluster that is full has many workloads to plan
//! for. Placement is tried for every admitted workload in every cycle;
//! plans are made more sparingly:
//!
//! * a workload whose reservation is not yet due waits for it: the
//!   reservation stands and nothing is planned;
//! * a workload without one is planned for at its first
//!   [`PLAN_EAGER_ATTEMPTS`] attempts and at every
//!   [`PLAN_RETRY_EVERY`]th attempt after that ([`planning_due`]),
//!   each workload in its own turn, so that the plans of workloads
//!   that arrived together are spread over the cycles. The record of
//!   an attempt at which nothing was planned says so.
//!
//! # The work budget
//!
//! Every phase counts its work in [`CycleMetrics`]: a placement by the
//! expansions its search spent, a plan by the workloads that run and
//! the nodes of the cluster. Once the count reaches the policy's
//! [`max_cycle_work_units`](crate::PolicyConfig::max_cycle_work_units),
//! no more placements or plans are tried: the admitted workloads that
//! are left stay Pending with `TIME_BUDGET_EXCEEDED`, and workloads
//! that wait for capacity wait without a plan.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;

use topsched_admission::admit::admit_cycle;
use topsched_admission::{
    AdmissionDecision, BackfillAdvisor, BackfillGrant, BlockKind, CheckState, CohortView,
    GpuDemand, OrderedQueues, PendingEntry, PreemptionOutcome, PreemptionPlanner, PriorityRegistry,
    QueueRegistry, QueueState, QuotaLedger, ReservationAction, ReservationPlanner, RunningEntry,
    UsageHistory,
};
use topsched_index::{ClusterSnapshot, Delta};
use topsched_model::allocation::{
    Allocation, AllocationState, BandwidthReservation, PartitionClaim, RankAssignment,
};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, Epoch, LinkId, ReservationId, Revision, Timestamp, WorkloadId,
    MAX_NAME_LEN,
};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_model::workload::{Workload, WorkloadKind};
use topsched_perfmodel::PerfContext;
use topsched_placement::{
    plan_workload, Candidate, PlacementOutcome, Placer, ReplicaPlacer, ScoreBreakdown, Weights,
    WorkloadPlan,
};
use topsched_topology::Topology;

use crate::decisions::{
    apply_queue_ops, CommitUnit, CycleMetrics, CycleOutput, DecisionKind, Notice, QueueOp,
};
use crate::explain::{top_reasons, DecisionRecord, Draft};
use crate::inputs::{CarryState, CycleInputs, InFlightPreemption, Signal};
use crate::lifecycle::{self, gpus_by_model, Handled};
use crate::policy::{PolicyRegistry, PolicySet};
use crate::resize::{self, ResizeScratch};
use crate::rng::{DetRng, SplitMix64};
use crate::{CycleError, Fnv1a};

/// The code of the warning for a preemption that was called off: its
/// requester no longer waits.
pub const WARN_PREEMPTION_CALLED_OFF: &str = "preemption-called-off";

/// The label of the random stream that orders equal workloads.
pub const TIE_SHUFFLE_STREAM: &str = "tie-shuffle";

/// The attempts of a workload at which a reservation or a preemption
/// is planned for it without waiting: see [`planning_due`].
pub const PLAN_EAGER_ATTEMPTS: u32 = 4;

/// After its first [`PLAN_EAGER_ATTEMPTS`] attempts, a workload is
/// planned for at one attempt in this many.
pub const PLAN_RETRY_EVERY: u32 = 8;

/// The work units one plan is charged per running workload.
const PLAN_COST_PER_RUNNING: u64 = 24;
/// The work units one plan is charged per node of the cluster.
const PLAN_COST_PER_NODE: u64 = 4;

const PHASE_INPUTS: &str = "inputs";
const PHASE_SIGNALS: &str = "signals";
const PHASE_SWEEP: &str = "sweep";
const PHASE_PREEMPTIONS: &str = "preemptions";
const PHASE_RESERVATIONS: &str = "reservations";
const PHASE_ADMISSION: &str = "admission";
const PHASE_PLACEMENT: &str = "placement";
const PHASE_PLANNING: &str = "planning";

/// Runs scheduling cycles on one topology.
///
/// A scheduler owns the policies and the placers, which keep their
/// buffers from cycle to cycle. It keeps nothing else: everything a
/// cycle decides on comes in with its [`CycleInputs`], so the same
/// inputs give the same output on any scheduler with the same active
/// policy. See the [module documentation](self).
#[derive(Debug)]
pub struct Scheduler {
    topology: Arc<Topology>,
    policies: PolicyRegistry,
    perf: Option<PerfContext>,
    placer: Placer,
    replica_placer: ReplicaPlacer,
    resize: ResizeScratch,
    /// The fingerprint of the policy the placers were built for.
    built_for: u64,
    /// The GPUs of each model in the topology.
    capacity: GpuDemand,
    /// The models the topology has.
    models: BTreeSet<GpuModel>,
}

fn placers(
    topology: &Arc<Topology>,
    policy: &PolicySet,
    perf: &Option<PerfContext>,
) -> Result<(Placer, ReplicaPlacer), CycleError> {
    let config = policy.config();
    let placer = Placer::new(
        Arc::clone(topology),
        config.placement,
        Weights::default(),
        config.budget,
        perf.clone(),
    )?;
    let replica_placer = ReplicaPlacer::new(
        Arc::clone(topology),
        config.placement,
        Weights::default(),
        config.budget,
        perf.clone(),
    )?;
    Ok((placer, replica_placer))
}

/// Whether `a` and `b` describe the same cluster, as far as a look at
/// their sizes can tell.
fn same_topology(a: &Arc<Topology>, b: &Arc<Topology>) -> bool {
    Arc::ptr_eq(a, b)
        || (a.gpu_count() == b.gpu_count()
            && a.node_count() == b.node_count()
            && a.domain_count() == b.domain_count()
            && a.nic_count() == b.nic_count()
            && a.switch_count() == b.switch_count()
            && a.link_count() == b.link_count())
}

impl Scheduler {
    /// A scheduler for `topology` that decides by the active policy of
    /// `policies`.
    ///
    /// `perf` is the performance model the placers score with, if there
    /// is one: see [`Placer::new`].
    ///
    /// # Errors
    ///
    /// Returns [`CycleError::InconsistentInputs`] if the active
    /// policy's placement settings are invalid or `perf` describes
    /// another topology.
    pub fn new(
        topology: Arc<Topology>,
        policies: PolicyRegistry,
        perf: Option<PerfContext>,
    ) -> Result<Self, CycleError> {
        let (placer, replica_placer) = placers(&topology, policies.active(), &perf)?;
        let capacity = gpus_by_model_of(&topology);
        Ok(Self {
            resize: ResizeScratch::new(&topology),
            built_for: policies.active().fingerprint(),
            models: capacity.keys().cloned().collect(),
            capacity,
            topology,
            policies,
            perf,
            placer,
            replica_placer,
        })
    }

    /// The topology the scheduler places on.
    #[must_use]
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topology
    }

    /// The policies. The active one decides the next cycle.
    #[must_use]
    pub fn policies(&self) -> &PolicyRegistry {
        &self.policies
    }

    /// The policies, to register and activate others. A change takes
    /// effect with the next cycle.
    pub fn policies_mut(&mut self) -> &mut PolicyRegistry {
        &mut self.policies
    }

    /// Runs one cycle. See the [module documentation](self).
    ///
    /// The inputs are taken by value: the queues, the ledger and the
    /// history become the cycle's working copies.
    ///
    /// # Errors
    ///
    /// * [`CycleError::InconsistentInputs`] if the inputs fail
    ///   [`CycleInputs::validate`], if their snapshot is of another
    ///   topology than the scheduler's, or if the active policy's
    ///   placement settings are invalid.
    /// * [`CycleError::Overflow`] if the snapshot's revision or the
    ///   cycle counter cannot go further.
    /// * Any other [`CycleError`] means the cycle contradicted itself:
    ///   a change it decided on was refused by its own working state.
    ///   No output is returned and nothing is to be committed.
    pub fn run(&mut self, inputs: CycleInputs) -> Result<CycleOutput, CycleError> {
        if !same_topology(inputs.snapshot.topology(), &self.topology) {
            return Err(CycleError::InconsistentInputs(
                "the snapshot is of another topology than the scheduler's".to_owned(),
            ));
        }
        inputs.validate()?;
        let fingerprint = self.policies.active().fingerprint();
        if fingerprint != self.built_for {
            let (placer, replica_placer) =
                placers(&self.topology, self.policies.active(), &self.perf)?;
            self.placer = placer;
            self.replica_placer = replica_placer;
            self.built_for = fingerprint;
        }

        let CycleInputs {
            snapshot,
            workloads,
            queues,
            quota,
            history,
            priorities,
            queue_registry,
            signals,
            carry,
            now,
            epoch,
            seed,
        } = inputs;
        let mut run = Run {
            policy: self.policies.active(),
            placer: &mut self.placer,
            replica_placer: &mut self.replica_placer,
            resize: &self.resize,
            capacity: &self.capacity,
            models: &self.models,
            revision: snapshot.revision(),
            working: snapshot,
            workloads,
            queues,
            quota,
            history,
            priorities,
            registry: queue_registry,
            cycle: carry.cycle_counter,
            carry,
            now,
            epoch,
            seed,
            fingerprint,
            units: Vec::new(),
            records: Vec::new(),
            metrics: CycleMetrics::default(),
            submits: BTreeMap::new(),
            reservation_cache: None,
        };

        run.intake()?;
        run.signals(signals)?;
        run.sweep()?;
        run.preemptions()?;
        run.reservations()?;
        run.mark_stopping();
        run.admissions()?;
        run.leftover_submissions()?;

        let mut carry = run.carry;
        carry.cycle_counter = carry
            .cycle_counter
            .checked_add(1)
            .ok_or(CycleError::Overflow("cycle counter"))?;
        let output = CycleOutput {
            revision_base: run.revision,
            units: run.units,
            records: run.records,
            carry,
            metrics: run.metrics,
            policy_fingerprint: fingerprint,
        };
        output.validate()?;
        Ok(output)
    }
}

fn gpus_by_model_of(topology: &Topology) -> GpuDemand {
    let mut capacity = GpuDemand::new();
    for gpu in topology.gpus() {
        *capacity.entry(gpu.spec.model().clone()).or_insert(0) += 1;
    }
    capacity
}

/// What a signal sorts by: its kind's place in the canonical order,
/// then everything it says.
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
    }
}

/// Whether a reservation or a preemption is planned for `workload`
/// when it has been tried `attempts` times before: at its first
/// [`PLAN_EAGER_ATTEMPTS`] attempts, and at every
/// [`PLAN_RETRY_EVERY`]th after.
///
/// Which attempts those later ones are differs from workload to
/// workload, by a hash of the ID, so that workloads that arrived
/// together are not all planned for in the same cycle. It is the same
/// on every run.
#[must_use]
pub fn planning_due(workload: &WorkloadId, attempts: u32) -> bool {
    if attempts < PLAN_EAGER_ATTEMPTS {
        return true;
    }
    let mut hasher = Fnv1a::new();
    hasher.bytes(workload.as_str().as_bytes());
    // Below PLAN_RETRY_EVERY, so it fits.
    let turn = (hasher.finish() % u64::from(PLAN_RETRY_EVERY)) as u32;
    attempts % PLAN_RETRY_EVERY == turn
}

/// Whether `code` says there was no room, as opposed to no way.
fn is_capacity_reason(code: ReasonCode) -> bool {
    matches!(
        code,
        ReasonCode::InsufficientCapacity
            | ReasonCode::NoNvlinkDomainFits
            | ReasonCode::ReservationHeld
            | ReasonCode::IsolationUnavailable
    )
}

/// The GPUs of `spec` that must share an NVLink domain.
fn group_size(spec: &Workload) -> u32 {
    match plan_workload(spec) {
        Ok(WorkloadPlan::Gang(gang)) => gang
            .requests()
            .iter()
            .map(|request| request.shape.nvlink_group_size())
            .max()
            .unwrap_or(1),
        Ok(WorkloadPlan::Replicas { request, .. }) => request.shape.nvlink_group_size(),
        Err(_) => 1,
    }
    .max(1)
}

/// An ID built from `name` and `tail`, with the name cut short if the
/// ID would be too long.
fn fitted(name: &str, tail: &str) -> String {
    // Names are ASCII, so bytes are characters.
    let room = MAX_NAME_LEN.saturating_sub(tail.len());
    format!("{}{tail}", &name[..name.len().min(room)])
}

/// A placement that was found, and what its record says about it.
struct Found {
    allocation: Allocation,
    scope: Option<DomainId>,
    score: ScoreBreakdown,
}

/// What trying to place a workload came to.
enum Tried {
    Placed(Box<Found>),
    Pending(ReasonTrail),
    /// The workload can never be placed as it is specified.
    Invalid(Reason),
}

/// Which of the waiting workloads a pass is for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    All,
    Inference,
    Rest,
}

/// One cycle under way.
struct Run<'a> {
    policy: &'a PolicySet,
    placer: &'a mut Placer,
    replica_placer: &'a mut ReplicaPlacer,
    resize: &'a ResizeScratch,
    capacity: &'a GpuDemand,
    models: &'a BTreeSet<GpuModel>,

    working: ClusterSnapshot,
    workloads: BTreeMap<WorkloadId, Workload>,
    queues: QueueState,
    quota: QuotaLedger,
    history: UsageHistory,
    priorities: PriorityRegistry,
    registry: QueueRegistry,
    carry: CarryState,
    now: Timestamp,
    epoch: Epoch,
    seed: u64,

    /// The cycle's number.
    cycle: u64,
    /// The revision of the snapshot the cycle read.
    revision: Revision,
    fingerprint: u64,

    units: Vec<CommitUnit>,
    records: Vec<DecisionRecord>,
    metrics: CycleMetrics,
    /// New submissions whose `Submit` is not in a unit yet.
    submits: BTreeMap<WorkloadId, PendingEntry>,
    /// The reservations of the working snapshot at a revision.
    reservation_cache: Option<(Revision, Rc<Vec<Reservation>>)>,
}

impl Run<'_> {
    fn over_budget(&self) -> bool {
        self.metrics.work_units >= self.policy.config().max_cycle_work_units
    }

    /// The work of one reservation or preemption plan: the planners
    /// look at every workload that runs and every node of the cluster.
    fn plan_cost(&self) -> u64 {
        let running = self.queues.running().len() as u64;
        let nodes = self.working.topology().node_count() as u64;
        running
            .saturating_mul(PLAN_COST_PER_RUNNING)
            .saturating_add(nodes.saturating_mul(PLAN_COST_PER_NODE))
            .max(1)
    }

    /// Takes a unit that was decided, and already applied to the
    /// working snapshot: applies its queue operations, numbers it and
    /// writes its record.
    fn file(&mut self, mut draft: Draft) -> Result<(), CycleError> {
        apply_queue_ops(
            &mut self.queues,
            &mut self.quota,
            &mut self.history,
            &draft.unit.queue_ops,
            self.now,
        )?;
        // The first unit about a new submission submits it. The working
        // queues have it already.
        if !self.submits.is_empty() {
            let mut about: Vec<WorkloadId> = draft.unit.workload.iter().cloned().collect();
            about.extend(
                draft
                    .unit
                    .queue_ops
                    .iter()
                    .filter_map(QueueOp::workload)
                    .cloned(),
            );
            let mut first: Vec<QueueOp> = Vec::new();
            for id in about {
                if let Some(entry) = self.submits.remove(&id) {
                    first.push(QueueOp::Submit(entry));
                }
            }
            if !first.is_empty() {
                first.append(&mut draft.unit.queue_ops);
                draft.unit.queue_ops = first;
            }
        }

        let Draft {
            mut unit,
            admission,
            scope,
            score,
            mut trail,
            notes,
        } = draft;
        unit.seq = u32::try_from(self.units.len()).map_err(|_| CycleError::Overflow("units"))?;
        if DecisionRecord::needs_reason(unit.kind) && trail.is_empty() {
            trail.push(
                Reason::new(ReasonCode::ConstraintUnsatisfiable)
                    .with_detail("no reason was recorded"),
            );
        }

        let metrics = &mut self.metrics;
        let count = |counter: &mut u64| *counter = counter.saturating_add(1);
        match unit.kind {
            DecisionKind::Placed => count(&mut metrics.placed),
            DecisionKind::Backfilled => {
                count(&mut metrics.placed);
                count(&mut metrics.backfills);
            }
            DecisionKind::Pending => count(&mut metrics.pending),
            DecisionKind::Rejected => count(&mut metrics.rejected),
            DecisionKind::Reserved => {
                count(&mut metrics.pending);
                count(&mut metrics.reservations);
            }
            DecisionKind::PreemptionPlanned => {
                count(&mut metrics.pending);
                count(&mut metrics.preemptions_planned);
            }
            DecisionKind::PreemptionExecuted => count(&mut metrics.preemptions_executed),
            DecisionKind::RolledBack => count(&mut metrics.rollbacks),
            DecisionKind::Released => count(&mut metrics.releases),
            DecisionKind::Resized | DecisionKind::SpareSwapped => count(&mut metrics.resizes),
            DecisionKind::Withdrawn | DecisionKind::LifecycleAdvanced => {}
        }
        for notice in &unit.notices {
            if matches!(notice, Notice::Warning { .. }) {
                count(&mut metrics.warnings);
            }
        }

        self.records.push(DecisionRecord {
            cycle: self.cycle,
            revision: self.revision,
            policy_fingerprint: self.fingerprint,
            workload: unit.workload.clone(),
            kind: unit.kind,
            admission,
            scope,
            score,
            top_reasons: top_reasons(&trail),
            notes,
        });
        self.units.push(unit);
        Ok(())
    }

    // ---- 1. Inputs ----------------------------------------------------

    /// Takes new submissions into the working queues.
    fn intake(&mut self) -> Result<(), CycleError> {
        let mut refused = Vec::new();
        for (id, spec) in &self.workloads {
            if self.queues.pending().contains_key(id) || self.queues.running().contains_key(id) {
                continue;
            }
            self.metrics.charge(PHASE_INPUTS, 1);
            let entry =
                PendingEntry::from_workload(spec, &self.priorities, &self.registry, self.models);
            match entry {
                Ok(entry) => {
                    self.queues.submit(entry.clone())?;
                    self.submits.insert(id.clone(), entry);
                }
                Err(error) => refused.push((id.clone(), error.to_string())),
            }
        }
        for (id, detail) in refused {
            let reason = Reason::new(ReasonCode::ConstraintUnsatisfiable)
                .with_detail(format!("workload {id} cannot be submitted: {detail}"));
            let mut draft = Draft::new(DecisionKind::Rejected, Some(id)).reason(reason);
            draft.admission = Some("not submitted".to_owned());
            self.file(draft)?;
        }
        Ok(())
    }

    /// New submissions no unit was about: they wait, and say so.
    fn leftover_submissions(&mut self) -> Result<(), CycleError> {
        let left: Vec<WorkloadId> = self.submits.keys().cloned().collect();
        for id in left {
            let reason = Reason::new(ReasonCode::TimeBudgetExceeded).with_detail(format!(
                "workload {id} was submitted and its turn did not come in this cycle"
            ));
            let mut draft = Draft::new(DecisionKind::Pending, Some(id)).reason(reason);
            draft.admission = Some("submitted".to_owned());
            self.file(draft)?;
        }
        Ok(())
    }

    // ---- 2. Signals ---------------------------------------------------

    fn signals(&mut self, mut signals: Vec<Signal>) -> Result<(), CycleError> {
        signals.sort_by_cached_key(signal_key);
        signals.dedup();
        for signal in &signals {
            self.metrics.charge(PHASE_SIGNALS, 1);
            let applied = match signal {
                Signal::AdmissionCheck {
                    workload,
                    check,
                    state,
                } => self.admission_check(signal, workload, check, *state)?,
                Signal::SpareSwap {
                    allocation,
                    failed_gpu,
                } => {
                    let owner = self
                        .working
                        .allocation(allocation)
                        .map(|found| found.workload().clone());
                    let spec = owner.as_ref().and_then(|id| self.workloads.get(id));
                    let draft = match spec {
                        Some(spec) => resize::spare_swap_draft(
                            &mut self.working,
                            self.resize,
                            &mut self.carry,
                            &self.queues,
                            allocation,
                            *failed_gpu,
                            spec,
                            self.now,
                            self.policy,
                        ),
                        None => lifecycle::warning(
                            lifecycle::WARN_UNKNOWN_ALLOCATION,
                            owner,
                            format!(
                                "{}: allocation {allocation} is not in the snapshot, or its \
                                 workload has no spec",
                                signal.kind()
                            ),
                        ),
                    };
                    let applied = !draft.unit.deltas.is_empty();
                    self.file(draft)?;
                    applied
                }
                Signal::ScaleReplicas { workload, replicas } => {
                    let draft = match self.workloads.get(workload) {
                        Some(spec) => resize::scale_replicas_draft(
                            &mut self.working,
                            self.replica_placer,
                            &self.queues,
                            &self.quota,
                            &self.registry,
                            spec,
                            *replicas,
                            self.policy,
                        ),
                        None => lifecycle::warning(
                            lifecycle::WARN_UNKNOWN_WORKLOAD,
                            Some(workload.clone()),
                            format!(
                                "{}: workload {workload} neither waits nor runs",
                                signal.kind()
                            ),
                        ),
                    };
                    let applied = !draft.unit.deltas.is_empty();
                    self.file(draft)?;
                    applied
                }
                _ => {
                    let handled = lifecycle::handle_signal(
                        &mut self.working,
                        &mut self.carry,
                        &self.queues,
                        signal,
                        self.now,
                        self.policy,
                    );
                    match handled {
                        Handled::Unit(draft) => {
                            self.file(draft)?;
                            true
                        }
                        Handled::Warning(draft) => {
                            self.file(draft)?;
                            false
                        }
                        Handled::Absorbed => true,
                        Handled::Nothing | Handled::NotMine => false,
                    }
                }
            };
            if applied {
                self.metrics.signals_applied = self.metrics.signals_applied.saturating_add(1);
            }
        }
        Ok(())
    }

    /// An external admission check answered.
    fn admission_check(
        &mut self,
        signal: &Signal,
        workload: &WorkloadId,
        check: &str,
        state: CheckState,
    ) -> Result<bool, CycleError> {
        let Some(entry) = self.queues.pending().get(workload) else {
            self.file(lifecycle::warning(
                lifecycle::WARN_UNKNOWN_WORKLOAD,
                Some(workload.clone()),
                format!("{}: workload {workload} does not wait", signal.kind()),
            ))?;
            return Ok(false);
        };
        let open: Vec<&str> = entry
            .admission_checks
            .iter()
            .filter(|(name, &answer)| name.as_str() != check && answer != CheckState::Ready)
            .map(|(name, _)| name.as_str())
            .collect();
        let pending =
            |detail: String| Reason::new(ReasonCode::AdmissionCheckPending).with_detail(detail);
        let mut draft = match state {
            CheckState::Rejected => Draft::new(DecisionKind::Rejected, Some(workload.clone()))
                .reason(pending(format!(
                    "admission check {check} refused workload {workload}"
                ))),
            CheckState::Pending => Draft::new(DecisionKind::Pending, Some(workload.clone()))
                .reason(pending(format!(
                    "workload {workload} waits for admission check {check}"
                ))),
            CheckState::Ready if !open.is_empty() => {
                Draft::new(DecisionKind::Pending, Some(workload.clone())).reason(pending(format!(
                    "admission check {check} passed; workload {workload} still waits for {}",
                    open.join(", ")
                )))
            }
            CheckState::Ready => {
                Draft::new(DecisionKind::LifecycleAdvanced, Some(workload.clone())).note(format!(
                    "admission check {check} passed; workload {workload} has passed them all"
                ))
            }
        };
        draft.unit.queue_ops.push(QueueOp::SetCheck {
            workload: workload.clone(),
            check: check.to_owned(),
            state,
        });
        self.file(draft)?;
        Ok(true)
    }

    // ---- 3. Sweep -----------------------------------------------------

    fn sweep(&mut self) -> Result<(), CycleError> {
        let drafts = lifecycle::sweep_drafts(
            &mut self.working,
            &mut self.carry,
            &self.queues,
            self.now,
            self.policy,
        );
        self.metrics
            .charge(PHASE_SWEEP, 1 + self.carry.deadlines.len() as u64);
        for draft in drafts {
            self.file(draft)?;
        }
        Ok(())
    }

    // ---- 4. Preemptions in flight ------------------------------------

    fn preemptions(&mut self) -> Result<(), CycleError> {
        let requesters: Vec<WorkloadId> =
            self.carry.preemptions_in_flight.keys().cloned().collect();
        for requester in requesters {
            self.metrics.charge(PHASE_PREEMPTIONS, 1);
            let waits = self.queues.pending().contains_key(&requester);
            let due = self.carry.preemptions_in_flight[&requester].all_acked()
                || self.carry.preemptions_in_flight[&requester].deadline <= self.now;
            if waits && !due {
                continue;
            }
            let Some(preemption) = self.carry.preemptions_in_flight.remove(&requester) else {
                continue;
            };
            if !waits {
                // Nobody to make room for.
                let detail = format!(
                    "the preemption for workload {requester} was called off: it no longer waits"
                );
                let mut draft =
                    Draft::new(DecisionKind::LifecycleAdvanced, Some(requester.clone()))
                        .note(detail.clone());
                draft.unit.notices.push(Notice::Warning {
                    code: WARN_PREEMPTION_CALLED_OFF.to_owned(),
                    detail,
                });
                self.file(draft)?;
                continue;
            }
            let mut draft = Draft::new(DecisionKind::PreemptionExecuted, Some(requester.clone()));
            draft.scope = Some(preemption.plan.domain);
            let reason = Reason::new(ReasonCode::PreemptionPending)
                .with_detail(format!("preempted for workload {requester}"));
            let mut stopped = 0u32;
            for victim in &preemption.plan.victims {
                let runs_there = self
                    .queues
                    .running()
                    .get(&victim.workload)
                    .is_some_and(|run| run.allocation == victim.allocation);
                if !runs_there {
                    continue;
                }
                if lifecycle::stop_running(
                    &mut self.working,
                    &mut self.carry,
                    &self.queues,
                    &victim.workload,
                    &reason,
                    self.now,
                    self.policy,
                    &mut draft,
                ) {
                    stopped += 1;
                }
            }
            let draft = draft.note(format!(
                "{stopped} of {} victim(s) were stopped for workload {requester}; the others \
                 had gone already",
                preemption.plan.victims.len()
            ));
            self.file(draft)?;
        }

        // Scheduled stops that are due.
        let due: Vec<WorkloadId> = self
            .carry
            .stop_deadlines
            .iter()
            .filter(|(_, &at)| at <= self.now)
            .map(|(id, _)| id.clone())
            .collect();
        for id in due {
            self.metrics.charge(PHASE_PREEMPTIONS, 1);
            let reason = Reason::new(ReasonCode::ReservationHeld).with_detail(format!(
                "workload {id} was stopped: its time on its GPUs was up"
            ));
            let mut draft = Draft::new(DecisionKind::LifecycleAdvanced, Some(id.clone()));
            let stopped = lifecycle::stop_running(
                &mut self.working,
                &mut self.carry,
                &self.queues,
                &id,
                &reason,
                self.now,
                self.policy,
                &mut draft,
            );
            self.carry.stop_deadlines.remove(&id);
            if stopped {
                let draft = draft.reason(reason).note(format!(
                    "workload {id} was stopped at its deadline and will wait again"
                ));
                self.file(draft)?;
            }
        }
        Ok(())
    }

    // ---- 5. Reservations ---------------------------------------------

    fn reservations(&mut self) -> Result<(), CycleError> {
        let held = Arc::clone(self.working.reservations());
        let mut ended = Vec::new();
        for (id, reservation) in held.iter() {
            self.metrics.charge(PHASE_RESERVATIONS, 1);
            if reservation.state() != ReservationState::Active {
                ended.push(Delta::RemoveReservation(id.clone()));
                continue;
            }
            let owner = reservation.workload();
            let (state, note) = if self.queues.running().contains_key(owner) {
                (
                    ReservationState::Consumed,
                    format!("reservation {id} is consumed: workload {owner} runs"),
                )
            } else if !self.queues.pending().contains_key(owner) {
                (
                    ReservationState::Cancelled,
                    format!("reservation {id} is cancelled: workload {owner} is gone"),
                )
            } else if reservation.expires_at() <= self.now {
                (
                    ReservationState::Expired,
                    format!("reservation {id} of workload {owner} has expired"),
                )
            } else {
                continue;
            };
            let mut draft =
                Draft::new(DecisionKind::LifecycleAdvanced, Some(owner.clone())).note(note);
            draft.unit.deltas = lifecycle::apply_deltas(
                &mut self.working,
                vec![Delta::SetReservationState {
                    id: id.clone(),
                    state,
                }],
            )?;
            self.file(draft)?;
        }
        if !ended.is_empty() {
            let count = ended.len();
            let mut draft = Draft::new(DecisionKind::LifecycleAdvanced, None).note(format!(
                "{count} reservation(s) that had ended were removed"
            ));
            draft.unit.deltas = lifecycle::apply_deltas(&mut self.working, ended)?;
            self.file(draft)?;
        }
        Ok(())
    }

    /// Marks, in the working queues, the running workloads that are on
    /// their way out: victims of a preemption in flight, workloads asked
    /// to stop, and those whose allocation is being released. The
    /// planners count their GPUs as good as free.
    fn mark_stopping(&mut self) {
        let mut stopping: BTreeSet<WorkloadId> = self.carry.requeue_on_release.clone();
        for preemption in self.carry.preemptions_in_flight.values() {
            stopping.extend(
                preemption
                    .plan
                    .victims
                    .iter()
                    .map(|victim| victim.workload.clone()),
            );
        }
        for (id, run) in self.queues.running() {
            let releasing = self
                .working
                .allocation(&run.allocation)
                .is_some_and(|found| found.state() == AllocationState::Releasing);
            if releasing {
                stopping.insert(id.clone());
            }
        }
        for id in stopping {
            // Not running: nothing to mark.
            let _ = self.queues.set_preemption_pending(&id, true);
        }
    }

    // ---- 6 and 7. Admission and placement ----------------------------

    fn admissions(&mut self) -> Result<(), CycleError> {
        let waiting = self.queues.pending().len();
        if waiting == 0 {
            return Ok(());
        }
        let mut left = self.policy.limits().max_admissions(waiting);
        let ranks = self.tie_ranks();
        if self.policy.config().inference_first {
            self.admission_pass(Pass::Inference, &ranks, &mut left)?;
            self.admission_pass(Pass::Rest, &ranks, &mut left)?;
        } else {
            self.admission_pass(Pass::All, &ranks, &mut left)?;
        }
        Ok(())
    }

    /// The rank that decides between workloads the ordering holds
    /// equal: a place in a shuffle of the waiting workloads drawn from
    /// the cycle's seed, or nothing, which leaves it to the IDs.
    fn tie_ranks(&self) -> BTreeMap<WorkloadId, u64> {
        if !self.policy.config().tie_shuffle {
            return BTreeMap::new();
        }
        let mut ids: Vec<&WorkloadId> = self.queues.pending().keys().collect();
        SplitMix64::for_stream(self.seed, TIE_SHUFFLE_STREAM).shuffle(&mut ids);
        (0u64..)
            .zip(ids)
            .map(|(rank, id)| (id.clone(), rank))
            .collect()
    }

    fn is_inference(&self, id: &WorkloadId) -> bool {
        self.workloads
            .get(id)
            .is_some_and(|spec| spec.kind() == WorkloadKind::Inference)
    }

    fn admission_pass(
        &mut self,
        pass: Pass,
        ranks: &BTreeMap<WorkloadId, u64>,
        left: &mut u32,
    ) -> Result<(), CycleError> {
        if *left == 0 {
            return Ok(());
        }
        let decisions = {
            // A pass over some of the workloads orders a copy of just
            // those.
            let subset = match pass {
                Pass::All => None,
                Pass::Inference | Pass::Rest => {
                    let mut subset = QueueState::new();
                    for (id, entry) in self.queues.pending() {
                        if self.is_inference(id) == (pass == Pass::Inference) {
                            subset.submit(entry.clone())?;
                        }
                    }
                    Some(subset)
                }
            };
            let state = subset.as_ref().unwrap_or(&self.queues);
            if state.pending().is_empty() {
                return Ok(());
            }
            let mut ordered = OrderedQueues::build_ranked(
                state,
                &self.priorities,
                &self.registry,
                &self.quota,
                &self.history,
                self.capacity,
                &self.policy.config().admission,
                self.now,
                &|id| ranks.get(id).copied().unwrap_or(0),
            )?;
            admit_cycle(&mut ordered, &self.registry, &self.working, self.now, *left)
        };
        self.metrics.charge(PHASE_ADMISSION, decisions.len() as u64);
        for (id, decision) in decisions {
            if decision.is_admit() {
                *left = left.saturating_sub(1);
            }
            let Some(entry) = self.queues.pending().get(&id).cloned() else {
                continue;
            };
            // The spec is taken out while the workload is decided, so
            // that it can be read while everything else changes.
            let Some(spec) = self.workloads.remove(&id) else {
                continue;
            };
            let decided = self.decide(&entry, &spec, decision);
            self.workloads.insert(id, spec);
            decided?;
        }
        Ok(())
    }

    /// A unit that leaves `entry` waiting, or refuses it, with the
    /// attempt recorded.
    fn not_placed(
        &mut self,
        kind: DecisionKind,
        entry: &PendingEntry,
        trail: ReasonTrail,
        admission: String,
    ) -> Result<(), CycleError> {
        let mut draft = Draft::new(kind, Some(entry.workload.clone()));
        draft.admission = Some(admission);
        draft.unit.queue_ops.push(QueueOp::RecordAttempt {
            workload: entry.workload.clone(),
            trail: trail.clone(),
            at: self.now,
        });
        draft.trail = trail;
        self.file(draft)
    }

    fn decide(
        &mut self,
        entry: &PendingEntry,
        spec: &Workload,
        decision: AdmissionDecision,
    ) -> Result<(), CycleError> {
        let model = decision.preferred_model().cloned();
        match decision {
            AdmissionDecision::Rejected(reason) => self.not_placed(
                DecisionKind::Rejected,
                entry,
                ReasonTrail::from(vec![reason]),
                "rejected".to_owned(),
            ),
            AdmissionDecision::Blocked { kind, reason } => {
                let trail = ReasonTrail::from(vec![reason]);
                match kind {
                    BlockKind::Capacity => {
                        self.wait_or_backfill(entry, spec, None, trail, "blocked on capacity")
                    }
                    BlockKind::Quota => self.not_placed(
                        DecisionKind::Pending,
                        entry,
                        trail,
                        "blocked on quota".to_owned(),
                    ),
                    BlockKind::Check => self.not_placed(
                        DecisionKind::Pending,
                        entry,
                        trail,
                        "blocked on an admission check".to_owned(),
                    ),
                }
            }
            AdmissionDecision::Admit { borrowed, .. } => {
                self.metrics.admitted = self.metrics.admitted.saturating_add(1);
                let admission = match &model {
                    Some(model) => match borrowed.get(model) {
                        Some(beyond) => format!("admitted on {model}, borrowing {beyond}"),
                        None => format!("admitted on {model}"),
                    },
                    None => "admitted".to_owned(),
                };
                if self.over_budget() {
                    let reason = Reason::new(ReasonCode::TimeBudgetExceeded).with_detail(
                        "the cycle's work budget was spent before the workload's turn came",
                    );
                    return self.not_placed(
                        DecisionKind::Pending,
                        entry,
                        ReasonTrail::from(vec![reason]),
                        admission,
                    );
                }
                let existing = self.reservation_list();
                let yielding = ReservationPlanner::yielding(&entry.workload, &existing, self.now);
                match self.try_place(entry, spec, &yielding)? {
                    Tried::Placed(found) => self.commit(entry, spec, *found, None, admission),
                    Tried::Pending(trail) => {
                        self.wait_or_backfill(entry, spec, model, trail, &admission)
                    }
                    Tried::Invalid(reason) => self.not_placed(
                        DecisionKind::Rejected,
                        entry,
                        ReasonTrail::from(vec![reason]),
                        admission,
                    ),
                }
            }
        }
    }

    /// The reservations of the working snapshot, as the planners take
    /// them. Listed once for as long as the snapshot does not change.
    fn reservation_list(&mut self) -> Rc<Vec<Reservation>> {
        let revision = self.working.revision();
        match &self.reservation_cache {
            Some((listed_at, list)) if *listed_at == revision => Rc::clone(list),
            _ => {
                let list: Rc<Vec<Reservation>> =
                    Rc::new(self.working.reservations().values().cloned().collect());
                self.reservation_cache = Some((revision, Rc::clone(&list)));
                list
            }
        }
    }

    /// An allocation ID nobody has: `<workload>-c<cycle>`, with a
    /// number after it if it is taken.
    fn allocation_id(&self, workload: &WorkloadId) -> Result<AllocationId, CycleError> {
        for attempt in 0u32..1024 {
            let tail = match attempt {
                0 => format!("-c{}", self.cycle),
                n => format!("-c{}-{n}", self.cycle),
            };
            let id = AllocationId::new(fitted(workload.as_str(), &tail))?;
            if self.working.allocation(&id).is_none() {
                return Ok(id);
            }
        }
        Err(CycleError::Overflow("allocation IDs"))
    }

    /// Tries to place `spec` on the working snapshot, disregarding the
    /// reservations in `ignored`.
    fn try_place(
        &mut self,
        entry: &PendingEntry,
        spec: &Workload,
        ignored: &[ReservationId],
    ) -> Result<Tried, CycleError> {
        let plan = match plan_workload(spec) {
            Ok(plan) => plan,
            Err(error) => {
                return Ok(Tried::Invalid(
                    Reason::new(ReasonCode::ConstraintUnsatisfiable).with_detail(format!(
                        "workload {} cannot be placed as specified: {error}",
                        entry.workload
                    )),
                ))
            }
        };
        let weights = self.policy.weights().weights(spec);
        let topology = Arc::clone(self.working.topology());
        let attempt = Attempt::new(entry.attempts);
        match plan {
            WorkloadPlan::Gang(gang) => {
                self.placer.set_weights(weights);
                self.placer.set_ignored_reservations(ignored);
                let outcome = self.placer.place_gang(&self.working, &gang);
                self.placer.set_ignored_reservations(&[]);
                self.metrics
                    .charge(PHASE_PLACEMENT, self.placer.expansions().max(1));
                match outcome {
                    PlacementOutcome::Pending(trail) => Ok(Tried::Pending(trail)),
                    PlacementOutcome::Placed(placement) => {
                        let (scope, score) = summary(&topology, &placement.candidates);
                        let id = self.allocation_id(&entry.workload)?;
                        let allocation = placement.into_allocation(id, attempt, self.epoch)?;
                        Ok(Tried::Placed(Box::new(Found {
                            allocation,
                            scope,
                            score,
                        })))
                    }
                }
            }
            WorkloadPlan::Replicas { request, count, .. } => {
                self.replica_placer.set_weights(weights);
                self.replica_placer.set_ignored_reservations(ignored);
                let outcomes =
                    self.replica_placer
                        .place_replicas(&self.working, &request, count, &[]);
                self.replica_placer.set_ignored_reservations(&[]);
                self.metrics
                    .charge(PHASE_PLACEMENT, u64::from(count).max(1));
                // Every replica or none.
                let mut candidates = Vec::new();
                for outcome in outcomes {
                    match outcome {
                        PlacementOutcome::Placed(placement) => {
                            candidates.extend(placement.candidates);
                        }
                        PlacementOutcome::Pending(trail) => return Ok(Tried::Pending(trail)),
                    }
                }
                if candidates.is_empty() {
                    return Ok(Tried::Pending(ReasonTrail::from(vec![Reason::new(
                        ReasonCode::InsufficientCapacity,
                    )])));
                }
                let (scope, score) = summary(&topology, &candidates);
                let id = self.allocation_id(&entry.workload)?;
                let allocation = replicas_allocation(
                    id,
                    entry.workload.clone(),
                    attempt,
                    self.epoch,
                    candidates,
                )?;
                Ok(Tried::Placed(Box::new(Found {
                    allocation,
                    scope,
                    score,
                })))
            }
        }
    }

    /// Commits a placement: the unit that starts the workload on it.
    /// A placement the queue's quota does not cover is not committed.
    fn commit(
        &mut self,
        entry: &PendingEntry,
        spec: &Workload,
        found: Found,
        grant: Option<BackfillGrant>,
        admission: String,
    ) -> Result<(), CycleError> {
        let Found {
            allocation,
            scope,
            score,
        } = found;
        let id = entry.workload.clone();
        let held = gpus_by_model(&self.working, allocation.gpus());

        // The queue may hold what the placement actually took.
        let mut borrowed = 0u32;
        {
            let cohorts = CohortView::new(&self.registry, &self.quota);
            for (model, &gpus) in &held {
                if !cohorts.can_borrow(&entry.queue, model, gpus) {
                    let reason = Reason::new(ReasonCode::QuotaExceeded).with_detail(format!(
                        "queue {} may not hold {gpus} more {model} GPU(s) for workload {id}",
                        entry.queue
                    ));
                    return self.not_placed(
                        DecisionKind::Pending,
                        entry,
                        ReasonTrail::from(vec![reason]),
                        admission,
                    );
                }
                let covered = self.quota.guaranteed_headroom(&entry.queue, model);
                borrowed = borrowed.saturating_add(gpus.saturating_sub(covered));
            }
        }
        let total: u32 = held.values().copied().fold(0, u32::saturating_add);
        let Some(model) = held
            .iter()
            .max_by_key(|(model, &gpus)| (gpus, std::cmp::Reverse(*model)))
            .map(|(model, _)| model.clone())
        else {
            return Err(CycleError::InconsistentInputs(format!(
                "the placement of workload {id} holds no GPU of the topology"
            )));
        };

        let backfilled = grant.is_some();
        let kind = if backfilled {
            DecisionKind::Backfilled
        } else {
            DecisionKind::Placed
        };
        let mut draft = Draft::new(kind, Some(id.clone()));
        draft.admission = Some(admission);
        draft.scope = scope;
        draft.score = Some(score);

        let allocation_id = allocation.id().clone();
        let mut deltas = vec![Delta::AddAllocation(allocation)];
        for reservation in self.working.reservations().values() {
            if reservation.state() == ReservationState::Active && reservation.workload() == &id {
                deltas.push(Delta::SetReservationState {
                    id: reservation.id().clone(),
                    state: ReservationState::Consumed,
                });
            }
        }
        draft.unit.deltas = lifecycle::apply_deltas(&mut self.working, deltas)?;

        let running = RunningEntry::starting(
            entry,
            allocation_id.clone(),
            model,
            total,
            borrowed,
            spec.lifecycle().checkpoint_grace(),
            self.now,
        );
        draft.unit.queue_ops.push(QueueOp::Start {
            workload: id.clone(),
            running,
        });
        for (model, gpus) in held {
            draft.unit.queue_ops.push(QueueOp::ChargeQuota {
                queue: entry.queue.clone(),
                model,
                gpus,
            });
        }
        lifecycle::on_commit(&mut self.carry, &allocation_id, self.now, self.policy);

        if let Some(grant) = grant {
            let lent: Vec<String> = grant
                .ignore_reservations
                .iter()
                .map(ToString::to_string)
                .collect();
            draft.notes.push(format!(
                "placed on capacity reserved by {}",
                lent.join(", ")
            ));
            if let Some(by) = grant.must_finish_by {
                self.carry.stop_deadlines.insert(id.clone(), by);
                draft.notes.push(format!(
                    "it is stopped at {} ms if it still runs: the capacity is due back then",
                    by.as_millis()
                ));
            }
        }
        if self.carry.preemptions_in_flight.remove(&id).is_some() {
            draft
                .notes
                .push("the preemption in flight for it is no longer needed".to_owned());
        }
        self.file(draft)
    }

    /// A workload that found no room: placed on capacity reserved for
    /// others if it may be, and otherwise left to wait with whatever
    /// can be done to get it room.
    fn wait_or_backfill(
        &mut self,
        entry: &PendingEntry,
        spec: &Workload,
        model: Option<GpuModel>,
        trail: ReasonTrail,
        admission: &str,
    ) -> Result<(), CycleError> {
        if self.policy.config().backfill_enabled && !self.over_budget() {
            let existing = self.reservation_list();
            let grant = BackfillAdvisor::grant(entry, &existing, &self.working, self.now);
            if !grant.is_empty() {
                let mut ignored = grant.ignore_reservations.clone();
                ignored.extend(ReservationPlanner::yielding(
                    &entry.workload,
                    &existing,
                    self.now,
                ));
                ignored.sort_unstable();
                ignored.dedup();
                if let Tried::Placed(found) = self.try_place(entry, spec, &ignored)? {
                    return self.commit(entry, spec, *found, Some(grant), admission.to_owned());
                }
            }
        }
        self.make_room(entry, spec, model, trail, admission.to_owned())
    }

    /// Leaves `entry` waiting, with a reservation or a preemption
    /// planned for it if it waits for capacity and the policy allows.
    fn make_room(
        &mut self,
        entry: &PendingEntry,
        spec: &Workload,
        model: Option<GpuModel>,
        trail: ReasonTrail,
        admission: String,
    ) -> Result<(), CycleError> {
        let config = self.policy.config();
        let id = entry.workload.clone();
        let mut draft = Draft::new(DecisionKind::Pending, Some(id.clone()));
        draft.admission = Some(admission);
        draft.trail = trail;

        let for_capacity = draft
            .trail
            .reasons()
            .iter()
            .any(|reason| is_capacity_reason(reason.code));
        // Without a model from admission: the one the cluster has most of.
        let model = model.or_else(|| {
            entry
                .demand_models
                .iter()
                .max_by_key(|model| {
                    (
                        self.capacity.get(*model).copied().unwrap_or(0),
                        std::cmp::Reverse(*model),
                    )
                })
                .cloned()
        });
        let in_flight = self.carry.preemptions_in_flight.contains_key(&id);
        if in_flight {
            draft.trail.push(
                Reason::new(ReasonCode::PreemptionPending)
                    .with_detail(format!("room is being made for workload {id}")),
            );
        }
        // A reservation whose time has not come stands as it is: there
        // is nothing to plan until it is due.
        let waiting_for = self
            .working
            .reservations()
            .values()
            .find(|held| {
                held.state() == ReservationState::Active
                    && held.workload() == &id
                    && held.expected_start() > self.now
            })
            .map(|held| held.id().clone());
        if let (true, false, Some(kept)) = (for_capacity, in_flight, &waiting_for) {
            draft.notes.push(format!("reservation {kept} stands"));
            draft.trail.push(
                Reason::new(ReasonCode::ReservationHeld).with_detail(format!(
                    "workload {id} waits for the capacity of its reservation {kept}"
                )),
            );
        }
        // A workload nothing could be planned for is not planned for
        // again in every cycle.
        let due = planning_due(&id, entry.attempts);
        if for_capacity && !in_flight && waiting_for.is_none() && !due {
            draft.notes.push(format!(
                "nothing was planned at attempt {}: plans are made at the first \
                 {PLAN_EAGER_ATTEMPTS} attempts and at every {PLAN_RETRY_EVERY}th after",
                entry.attempts
            ));
        }

        if let (true, false, None, true, false, Some(model)) = (
            for_capacity,
            in_flight,
            &waiting_for,
            due,
            self.over_budget(),
            model,
        ) {
            let group = group_size(spec);
            let mut settled = false;

            if config.reservations_enabled && entry.gpus >= config.reservation_min_gpus {
                self.metrics.charge(PHASE_PLANNING, self.plan_cost());
                let existing = self.reservation_list();
                let action = ReservationPlanner::plan(
                    entry,
                    &model,
                    group,
                    &self.working,
                    &self.queues,
                    &existing,
                    &config.admission,
                    self.now,
                );
                match action {
                    ReservationAction::Create(new) => {
                        self.reserve(&mut draft, None, new)?;
                        settled = true;
                    }
                    ReservationAction::Replace { old, new } => {
                        self.reserve(&mut draft, Some(old), new)?;
                        settled = true;
                    }
                    ReservationAction::Keep(kept) => {
                        draft.notes.push(format!("reservation {kept} stands"));
                        draft
                            .trail
                            .push(
                                Reason::new(ReasonCode::ReservationHeld).with_detail(format!(
                                "workload {id} waits for the capacity of its reservation {kept}"
                            )),
                            );
                        settled = true;
                    }
                    ReservationAction::None(reason) => draft.trail.push(reason),
                }
            }

            if !settled && config.preemption_enabled {
                self.plan_preemption(&mut draft, entry, &model, group)?;
            }
        }

        draft.unit.queue_ops.push(QueueOp::RecordAttempt {
            workload: id,
            trail: draft.trail.clone(),
            at: self.now,
        });
        self.file(draft)
    }

    /// Puts the reservation `new` into `draft`, in the place of `old`
    /// if there is one.
    fn reserve(
        &mut self,
        draft: &mut Draft,
        old: Option<ReservationId>,
        new: Reservation,
    ) -> Result<(), CycleError> {
        let mut deltas = Vec::new();
        if let Some(old) = old {
            let expired = self
                .working
                .reservation(&old)
                .is_some_and(|held| held.expires_at() <= self.now);
            let state = if expired {
                ReservationState::Expired
            } else {
                ReservationState::Cancelled
            };
            draft
                .notes
                .push(format!("reservation {old} no longer fits and is {state:?}"));
            deltas.push(Delta::SetReservationState { id: old, state });
        }
        let id = new.id().clone();
        draft.scope = new.claims().first().map(DomainClaim::domain);
        draft.notes.push(format!(
            "reservation {id} holds {} GPU(s), expected to start at {} ms",
            new.total_gpus(),
            new.expected_start().as_millis()
        ));
        draft.trail.push(
            Reason::new(ReasonCode::ReservationHeld).with_detail(format!(
                "workload {} waits for the capacity of its reservation {id}",
                new.workload()
            )),
        );
        deltas.push(Delta::AddReservation(new));
        let applied = lifecycle::apply_deltas(&mut self.working, deltas)?;
        draft.unit.deltas.extend(applied);
        draft.unit.notices.push(Notice::ReservationCreated(id));
        draft.unit.kind = DecisionKind::Reserved;
        Ok(())
    }

    /// Plans a preemption for `entry` and, if the policy's gate lets
    /// it through, orders it in `draft`.
    fn plan_preemption(
        &mut self,
        draft: &mut Draft,
        entry: &PendingEntry,
        model: &GpuModel,
        group: u32,
    ) -> Result<(), CycleError> {
        let config = self.policy.config();
        let id = entry.workload.clone();
        // What the planner would find out at length.
        let may_preempt = self
            .priorities
            .get(&entry.class)
            .is_some_and(|class| class.can_preempt);
        let may_reclaim = self.quota.guaranteed_headroom(&entry.queue, model) >= entry.gpus;
        if !may_preempt && !may_reclaim {
            return Ok(());
        }
        self.metrics.charge(PHASE_PLANNING, self.plan_cost());
        let outcome = PreemptionPlanner::plan(
            entry,
            model,
            group,
            &self.working,
            &self.queues,
            &self.quota,
            &CohortView::new(&self.registry, &self.quota),
            &self.priorities,
            &config.admission,
            self.now,
        );
        let plan = match outcome {
            PreemptionOutcome::NotPossible(reason) => {
                draft.trail.push(reason);
                return Ok(());
            }
            PreemptionOutcome::Plan(plan) if plan.is_noop() => {
                draft
                    .notes
                    .push("stopping other workloads would not make more room".to_owned());
                return Ok(());
            }
            PreemptionOutcome::Plan(plan) => plan,
        };
        if let Err(reason) = self.policy.gate().allow(entry, &plan, self.now) {
            draft.trail.push(reason);
            return Ok(());
        }

        let deadline = plan.ready_by.max(self.now);
        let reason = Reason::new(ReasonCode::PreemptionPending)
            .in_domain(plan.domain)
            .with_detail(format!("preempted for workload {id}"));
        for victim in &plan.victims {
            draft.unit.notices.push(Notice::PreemptRequested {
                victim: victim.workload.clone(),
                allocation: victim.allocation.clone(),
                requester: id.clone(),
                deadline,
            });
            draft.unit.notices.push(Notice::CheckpointRequested {
                workload: victim.workload.clone(),
                deadline,
                reason: reason.clone(),
            });
            // Not running any more: nothing to mark.
            let _ = self.queues.set_preemption_pending(&victim.workload, true);
        }

        // The room is the requester's from now on.
        let owns = self
            .working
            .reservations()
            .values()
            .any(|held| held.state() == ReservationState::Active && held.workload() == &id);
        if !owns {
            let existing = self.reservation_list();
            let expires = deadline
                .checked_add(config.admission.reservation_slip_tolerance)
                .filter(|&expires| expires > deadline)
                .or_else(|| deadline.checked_add(topsched_model::ids::DurationMs::from_millis(1)));
            let reservation = expires.and_then(|expires| {
                Reservation::new(
                    topsched_admission::reservation::fresh_id(entry, &existing, self.now),
                    id.clone(),
                    vec![DomainClaim::new(plan.domain, entry.gpus).ok()?],
                    self.now,
                    deadline,
                    expires,
                    ReservationState::Active,
                )
                .ok()
            });
            if let Some(reservation) = reservation {
                let reserved = reservation.id().clone();
                let applied = lifecycle::apply_deltas(
                    &mut self.working,
                    vec![Delta::AddReservation(reservation)],
                )?;
                draft.unit.deltas.extend(applied);
                draft
                    .unit
                    .notices
                    .push(Notice::ReservationCreated(reserved));
            }
        }

        draft.scope = Some(plan.domain);
        draft.notes.push(format!(
            "{} workload(s) are stopped by {} ms to make room for workload {id}",
            plan.victims.len(),
            deadline.as_millis()
        ));
        draft.trail.push(
            Reason::new(ReasonCode::PreemptionPending)
                .in_domain(plan.domain)
                .with_detail(format!("room is being made for workload {id}")),
        );
        draft.unit.kind = DecisionKind::PreemptionPlanned;
        self.carry.preemptions_in_flight.insert(
            id,
            InFlightPreemption {
                plan,
                requester: entry.clone(),
                deadline,
                acked: BTreeSet::new(),
            },
        );
        Ok(())
    }
}

/// What a record says of a placement: the narrowest domain that holds
/// every candidate, and the candidates' scores added up.
fn summary(topology: &Topology, candidates: &[Candidate]) -> (Option<DomainId>, ScoreBreakdown) {
    let scope = candidates
        .iter()
        .map(Candidate::scope)
        .reduce(|a, b| topology.lca(a, b));
    let mut score = ScoreBreakdown::new();
    for candidate in candidates {
        for (&term, &value) in &candidate.score().terms {
            let total = score.terms.entry(term).or_insert(0);
            *total = total.saturating_add(value);
        }
        score.total = score.total.saturating_add(candidate.score().total);
    }
    (scope, score)
}

/// The Committed allocation of an Inference workload whose replicas
/// were placed as `candidates`, one each, in replica order: the ranks
/// run on from replica to replica, partitions in one NVLink domain
/// become one, and bandwidth on one link is added up.
fn replicas_allocation(
    id: AllocationId,
    workload: WorkloadId,
    attempt: Attempt,
    epoch: Epoch,
    candidates: Vec<Candidate>,
) -> Result<Allocation, CycleError> {
    let mut ranks = Vec::new();
    let mut partitions: BTreeMap<DomainId, Vec<_>> = BTreeMap::new();
    let mut bandwidth: BTreeMap<LinkId, u64> = BTreeMap::new();
    let mut spares = Vec::new();
    for candidate in candidates {
        let mut slots = candidate.ranks().to_vec();
        slots.sort_by_key(|slot| slot.rank);
        for slot in slots {
            let rank = u32::try_from(ranks.len()).map_err(|_| CycleError::Overflow("ranks"))?;
            ranks.push(RankAssignment {
                rank,
                role: slot.role,
                gpu: slot.gpu,
                nic: slot.nic,
            });
        }
        for claim in candidate.partitions() {
            partitions
                .entry(claim.nvlink_domain())
                .or_default()
                .extend_from_slice(claim.gpus());
        }
        for reserved in candidate.bandwidth() {
            let total = bandwidth.entry(reserved.link()).or_insert(0);
            *total = total
                .checked_add(reserved.mbps())
                .ok_or(CycleError::Overflow("bandwidth on a link"))?;
        }
        spares.extend_from_slice(candidate.spares());
    }
    let partitions = partitions
        .into_iter()
        .map(|(domain, gpus)| PartitionClaim::new(domain, gpus))
        .collect::<Result<Vec<_>, _>>()?;
    let bandwidth = bandwidth
        .into_iter()
        .map(|(link, mbps)| BandwidthReservation::new(link, mbps))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Allocation::new(
        id,
        workload,
        attempt,
        epoch,
        ranks,
        partitions,
        None,
        bandwidth,
        spares,
        AllocationState::Committed,
    )?)
}
