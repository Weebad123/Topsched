//! What a cycle reads.
//!
//! [`CycleInputs`] is everything a cycle may depend on:
//!
//! * the cluster as it is: a [`ClusterSnapshot`];
//! * the workloads: their specs, and the [`QueueState`], [`QuotaLedger`]
//!   and [`UsageHistory`] that say who waits, who runs and who has had
//!   what;
//! * the rules they are judged by: the [`PriorityRegistry`] and the
//!   [`QueueRegistry`];
//! * what happened since the last cycle: the [`Signal`]s;
//! * what the last cycle left unfinished: the [`CarryState`];
//! * the time, the scheduler's epoch and the seed for random choices.
//!
//! A spec in `workloads` that is neither pending nor running is a new
//! submission: the cycle takes it into its queue.
//!
//! # Consistency
//!
//! The parts come from different places and must agree with each other.
//! [`CycleInputs::validate`] checks every rule of [`InputRule`]; a cycle
//! is only run on inputs that pass. Signals are not checked: a signal
//! about something the inputs do not know is late or repeated, which is
//! normal, and the cycle answers it with a warning.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use topsched_admission::{
    CheckState, PendingEntry, PreemptionPlan, PriorityRegistry, QueueRegistry, QueueState,
    QuotaLedger, UsageHistory,
};
use topsched_index::ClusterSnapshot;
use topsched_model::allocation::AllocationState;
use topsched_model::ids::{AllocationId, Epoch, GpuId, QueueId, Timestamp, WorkloadId};
use topsched_model::workload::Workload;

use crate::CycleError;

/// Something that happened outside the scheduler since the last cycle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum Signal {
    /// The fabric of a Committed allocation is programmed.
    FabricReady {
        /// The allocation.
        allocation: AllocationId,
    },
    /// The fabric of an allocation could not be programmed.
    FabricFailed {
        /// The allocation.
        allocation: AllocationId,
        /// What went wrong, for the workload's reason trail.
        detail: String,
    },
    /// The processes of an allocation are bound to their GPUs.
    Bound {
        /// The allocation.
        allocation: AllocationId,
    },
    /// The processes of an allocation could not be bound.
    BindFailed {
        /// The allocation.
        allocation: AllocationId,
        /// What went wrong, for the workload's reason trail.
        detail: String,
    },
    /// The workload of an allocation is running.
    Started {
        /// The allocation.
        allocation: AllocationId,
    },
    /// A workload ran to its end.
    JobFinished {
        /// The workload.
        workload: WorkloadId,
    },
    /// The resources of a Releasing allocation are torn down.
    ReleaseConfirmed {
        /// The allocation.
        allocation: AllocationId,
    },
    /// A workload that was asked to checkpoint has done so.
    CheckpointAck {
        /// The workload.
        workload: WorkloadId,
    },
    /// A workload was withdrawn by its owner.
    Withdraw {
        /// The workload.
        workload: WorkloadId,
    },
    /// An external admission check of a workload answered.
    AdmissionCheck {
        /// The workload.
        workload: WorkloadId,
        /// The check's name.
        check: String,
        /// Its answer.
        state: CheckState,
    },
    /// A GPU of an allocation failed and a hot spare should take over.
    SpareSwap {
        /// The allocation.
        allocation: AllocationId,
        /// The GPU that failed.
        failed_gpu: GpuId,
    },
    /// A running workload should run with another number of replicas.
    ScaleReplicas {
        /// The workload.
        workload: WorkloadId,
        /// The replicas it should have.
        replicas: u32,
    },
}

impl Signal {
    /// The signal's name as serialized, for example `fabric-ready`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::FabricReady { .. } => "fabric-ready",
            Self::FabricFailed { .. } => "fabric-failed",
            Self::Bound { .. } => "bound",
            Self::BindFailed { .. } => "bind-failed",
            Self::Started { .. } => "started",
            Self::JobFinished { .. } => "job-finished",
            Self::ReleaseConfirmed { .. } => "release-confirmed",
            Self::CheckpointAck { .. } => "checkpoint-ack",
            Self::Withdraw { .. } => "withdraw",
            Self::AdmissionCheck { .. } => "admission-check",
            Self::SpareSwap { .. } => "spare-swap",
            Self::ScaleReplicas { .. } => "scale-replicas",
        }
    }

    /// The allocation the signal is about, if it is about one.
    #[must_use]
    pub fn allocation(&self) -> Option<&AllocationId> {
        match self {
            Self::FabricReady { allocation }
            | Self::FabricFailed { allocation, .. }
            | Self::Bound { allocation }
            | Self::BindFailed { allocation, .. }
            | Self::Started { allocation }
            | Self::ReleaseConfirmed { allocation }
            | Self::SpareSwap { allocation, .. } => Some(allocation),
            Self::JobFinished { .. }
            | Self::CheckpointAck { .. }
            | Self::Withdraw { .. }
            | Self::AdmissionCheck { .. }
            | Self::ScaleReplicas { .. } => None,
        }
    }

    /// The workload the signal is about, if it names one. A signal
    /// about an allocation names no workload.
    #[must_use]
    pub fn workload(&self) -> Option<&WorkloadId> {
        match self {
            Self::JobFinished { workload }
            | Self::CheckpointAck { workload }
            | Self::Withdraw { workload }
            | Self::AdmissionCheck { workload, .. }
            | Self::ScaleReplicas { workload, .. } => Some(workload),
            Self::FabricReady { .. }
            | Self::FabricFailed { .. }
            | Self::Bound { .. }
            | Self::BindFailed { .. }
            | Self::Started { .. }
            | Self::ReleaseConfirmed { .. }
            | Self::SpareSwap { .. } => None,
        }
    }
}

/// A preemption that has been ordered and is not yet done: its victims
/// have been told to stop and have until a deadline to checkpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InFlightPreemption {
    /// The plan being carried out.
    pub plan: PreemptionPlan,
    /// The workload the room is made for, as it waited when the plan
    /// was made.
    pub requester: PendingEntry,
    /// When the victims that have not acknowledged are stopped anyway.
    pub deadline: Timestamp,
    /// The victims that have acknowledged their checkpoint.
    pub acked: BTreeSet<WorkloadId>,
}

impl InFlightPreemption {
    /// Whether every victim of the plan has acknowledged.
    #[must_use]
    pub fn all_acked(&self) -> bool {
        self.plan
            .victims
            .iter()
            .all(|victim| self.acked.contains(&victim.workload))
    }
}

/// What one cycle leaves for the next: the things that take longer than
/// a cycle.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CarryState {
    /// Per allocation that waits for a signal: the state it waits in
    /// and the time by which it must have left it.
    pub deadlines: BTreeMap<AllocationId, (AllocationState, Timestamp)>,
    /// The preemptions being carried out, by the workload each makes
    /// room for.
    pub preemptions_in_flight: BTreeMap<WorkloadId, InFlightPreemption>,
    /// Per allocation that has ended and is still in the snapshot:
    /// since when.
    pub terminal_since: BTreeMap<AllocationId, Timestamp>,
    /// Running workloads the scheduler will stop, and when, if they
    /// have not ended by themselves: workloads on capacity that is
    /// reserved for another from then on, and workloads that were asked
    /// to checkpoint so that they can be placed afresh.
    #[serde(default)]
    pub stop_deadlines: BTreeMap<WorkloadId, Timestamp>,
    /// Running workloads that go back to waiting, instead of being
    /// finished, when their allocation is released: those the scheduler
    /// asked to stop.
    #[serde(default)]
    pub requeue_on_release: BTreeSet<WorkloadId>,
    /// How many cycles have run.
    pub cycle_counter: u64,
}

/// One of the rules that tie the parts of [`CycleInputs`] together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InputRule {
    /// Every pending and every running workload has a spec in
    /// `workloads`.
    WorkloadHasSpec,
    /// Every spec is stored under its own workload ID.
    SpecUnderOwnId,
    /// The spec of a pending or running workload names the queue the
    /// workload is in.
    SpecNamesQueue,
    /// The queue of every pending and every running workload is in the
    /// queue registry.
    QueueRegistered,
    /// Every registered queue is in the quota ledger.
    LedgerHasQueue,
    /// Every priority class a queue allows is in the priority registry.
    ClassRegistered,
    /// The allocation of every running workload is in the snapshot.
    RunningHasAllocation,
    /// The allocation of a running workload is that workload's.
    AllocationOfWorkload,
    /// The allocation of a running workload has not ended: it is
    /// neither Released nor RolledBack.
    AllocationLive,
    /// Every allocation that holds hardware and is not being released
    /// belongs to a workload that is running: no hardware is held for
    /// a workload the queues do not know to run.
    HeldByRunning,
    /// Every carried deadline is for an allocation in the snapshot that
    /// has not ended.
    DeadlineForLive,
    /// Every carried `terminal_since` entry is for an allocation in the
    /// snapshot that has ended.
    TerminalHasEnded,
    /// Every preemption in flight is filed under its requester, its
    /// requester is pending or running, and only its victims have
    /// acknowledged.
    PreemptionConsistent,
    /// `now` is not before the time the usage history was last
    /// advanced to: time does not run backwards between cycles.
    TimeMovesOn,
}

impl InputRule {
    /// Every rule, in the order they are checked.
    pub const ALL: [Self; 14] = [
        Self::WorkloadHasSpec,
        Self::SpecUnderOwnId,
        Self::SpecNamesQueue,
        Self::QueueRegistered,
        Self::LedgerHasQueue,
        Self::ClassRegistered,
        Self::RunningHasAllocation,
        Self::AllocationOfWorkload,
        Self::AllocationLive,
        Self::HeldByRunning,
        Self::DeadlineForLive,
        Self::TerminalHasEnded,
        Self::PreemptionConsistent,
        Self::TimeMovesOn,
    ];

    /// The rule's name as serialized, for example `workload-has-spec`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WorkloadHasSpec => "workload-has-spec",
            Self::SpecUnderOwnId => "spec-under-own-id",
            Self::SpecNamesQueue => "spec-names-queue",
            Self::QueueRegistered => "queue-registered",
            Self::LedgerHasQueue => "ledger-has-queue",
            Self::ClassRegistered => "class-registered",
            Self::RunningHasAllocation => "running-has-allocation",
            Self::AllocationOfWorkload => "allocation-of-workload",
            Self::AllocationLive => "allocation-live",
            Self::HeldByRunning => "held-by-running",
            Self::DeadlineForLive => "deadline-for-live",
            Self::TerminalHasEnded => "terminal-has-ended",
            Self::PreemptionConsistent => "preemption-consistent",
            Self::TimeMovesOn => "time-moves-on",
        }
    }
}

impl fmt::Display for InputRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One place where [`CycleInputs`] break an [`InputRule`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inconsistency {
    /// The rule broken.
    pub rule: InputRule,
    /// What breaks it, naming the workload, queue or allocation.
    pub detail: String,
}

impl fmt::Display for Inconsistency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.rule, self.detail)
    }
}

/// Everything a cycle may depend on. See the
/// [module documentation](self).
#[derive(Clone, Debug)]
pub struct CycleInputs {
    /// The cluster: topology, health, allocations and reservations.
    pub snapshot: ClusterSnapshot,
    /// The spec of every workload the scheduler looks after, by ID.
    pub workloads: BTreeMap<WorkloadId, Workload>,
    /// Who waits and who runs.
    pub queues: QueueState,
    /// What each queue is guaranteed, may use and uses.
    pub quota: QuotaLedger,
    /// What each queue has used.
    pub history: UsageHistory,
    /// The priority classes.
    pub priorities: PriorityRegistry,
    /// The queues and their tenants.
    pub queue_registry: QueueRegistry,
    /// What happened since the last cycle, in the order it arrived.
    pub signals: Vec<Signal>,
    /// What the last cycle left unfinished.
    pub carry: CarryState,
    /// The time of the cycle.
    pub now: Timestamp,
    /// The scheduler's epoch.
    pub epoch: Epoch,
    /// The seed of the cycle's random choices.
    pub seed: u64,
}

impl CycleInputs {
    /// Checks that the parts of the inputs agree with each other: every
    /// rule of [`InputRule`].
    ///
    /// Takes time proportional to the workloads, queues and allocations
    /// there are. It looks things up; it does not recount the snapshot's
    /// indexes, which [`ClusterSnapshot::check`] does.
    ///
    /// # Errors
    ///
    /// Returns [`CycleError::InconsistentInputs`] with the first
    /// [`Inconsistency`] of [`inconsistencies`](Self::inconsistencies).
    pub fn validate(&self) -> Result<(), CycleError> {
        let mut first = None;
        self.check(&mut |found| {
            first.get_or_insert(found);
            // One is enough.
            false
        });
        match first {
            Some(found) => Err(CycleError::InconsistentInputs(found.to_string())),
            None => Ok(()),
        }
    }

    /// Every place where the inputs break a rule: by rule, in the order
    /// of [`InputRule::ALL`], and within a rule by ID. Empty for
    /// consistent inputs.
    #[must_use]
    pub fn inconsistencies(&self) -> Vec<Inconsistency> {
        let mut all = Vec::new();
        self.check(&mut |found| {
            all.push(found);
            true
        });
        all
    }

    /// Reports every inconsistency to `report`, rule by rule, until it
    /// answers that it has seen enough.
    fn check(&self, report: &mut dyn FnMut(Inconsistency) -> bool) {
        for rule in InputRule::ALL {
            let mut go_on = true;
            self.check_rule(rule, &mut |detail| {
                go_on = go_on && report(Inconsistency { rule, detail });
                go_on
            });
            if !go_on {
                return;
            }
        }
    }

    /// The queue of every pending and every running workload, in ID
    /// order within each.
    fn entries(&self) -> impl Iterator<Item = (&WorkloadId, &QueueId)> + '_ {
        let pending = self.queues.pending().iter().map(|(id, e)| (id, &e.queue));
        let running = self.queues.running().iter().map(|(id, e)| (id, &e.queue));
        pending.chain(running)
    }

    /// Reports what breaks `rule` to `found`, until it answers false.
    fn check_rule(&self, rule: InputRule, found: &mut dyn FnMut(String) -> bool) {
        let allocations = self.snapshot.allocations();
        // Reports one finding; gives up on the rule when told to stop.
        macro_rules! report {
            ($($detail:tt)*) => {
                if !found(format!($($detail)*)) {
                    return;
                }
            };
        }
        match rule {
            InputRule::WorkloadHasSpec => {
                for (id, _) in self.entries() {
                    if !self.workloads.contains_key(id) {
                        report!("workload {id} has no spec");
                    }
                }
            }
            InputRule::SpecUnderOwnId => {
                for (id, spec) in &self.workloads {
                    if spec.id() != id {
                        report!("the spec of workload {} is stored under {id}", spec.id());
                    }
                }
            }
            InputRule::SpecNamesQueue => {
                for (id, queue) in self.entries() {
                    let Some(spec) = self.workloads.get(id) else {
                        continue;
                    };
                    if spec.queue() != queue {
                        report!(
                            "workload {id} is in queue {queue} and its spec names queue {}",
                            spec.queue()
                        );
                    }
                }
            }
            InputRule::QueueRegistered => {
                for (id, queue) in self.entries() {
                    if self.queue_registry.get(queue).is_none() {
                        report!("workload {id} is in queue {queue}, which is not registered");
                    }
                }
            }
            InputRule::LedgerHasQueue => {
                for queue in self.queue_registry.queues() {
                    if !self.quota.has_queue(queue.id()) {
                        report!("queue {} is not in the quota ledger", queue.id());
                    }
                }
            }
            InputRule::ClassRegistered => {
                for queue in self.queue_registry.queues() {
                    for class in queue.allowed_priority_classes() {
                        if self.priorities.get(class).is_none() {
                            report!(
                                "queue {} allows priority class {class}, which is not registered",
                                queue.id()
                            );
                        }
                    }
                }
            }
            InputRule::RunningHasAllocation => {
                for (id, running) in self.queues.running() {
                    if !allocations.contains_key(&running.allocation) {
                        report!(
                            "workload {id} runs on allocation {}, which is not in the snapshot",
                            running.allocation
                        );
                    }
                }
            }
            InputRule::AllocationOfWorkload => {
                for (id, running) in self.queues.running() {
                    let Some(allocation) = allocations.get(&running.allocation) else {
                        continue;
                    };
                    if allocation.workload() != id {
                        report!(
                            "workload {id} runs on allocation {}, which belongs to workload {}",
                            running.allocation,
                            allocation.workload()
                        );
                    }
                }
            }
            InputRule::AllocationLive => {
                for (id, running) in self.queues.running() {
                    let Some(allocation) = allocations.get(&running.allocation) else {
                        continue;
                    };
                    if allocation.state().is_terminal() {
                        report!(
                            "workload {id} runs on allocation {}, which is {}",
                            running.allocation,
                            allocation.state()
                        );
                    }
                }
            }
            InputRule::HeldByRunning => {
                for (id, allocation) in allocations.iter() {
                    let state = allocation.state();
                    let holds = !state.is_terminal() && state != AllocationState::Releasing;
                    if holds && !self.queues.running().contains_key(allocation.workload()) {
                        report!(
                            "allocation {id} is {state} for workload {}, which is not running",
                            allocation.workload()
                        );
                    }
                }
            }
            InputRule::DeadlineForLive => {
                for (id, (state, _)) in &self.carry.deadlines {
                    match allocations.get(id) {
                        None => {
                            report!(
                                "a deadline is carried for allocation {id}, which is not in the \
                                 snapshot"
                            );
                        }
                        Some(allocation) if allocation.state().is_terminal() => {
                            report!(
                                "a deadline in state {state} is carried for allocation {id}, \
                                 which is {}",
                                allocation.state()
                            );
                        }
                        Some(_) => {}
                    }
                }
            }
            InputRule::TerminalHasEnded => {
                for id in self.carry.terminal_since.keys() {
                    match allocations.get(id) {
                        None => {
                            report!(
                                "allocation {id} is carried as ended and is not in the snapshot"
                            );
                        }
                        Some(allocation) if !allocation.state().is_terminal() => {
                            report!(
                                "allocation {id} is carried as ended and is {}",
                                allocation.state()
                            );
                        }
                        Some(_) => {}
                    }
                }
            }
            InputRule::PreemptionConsistent => {
                for (id, preemption) in &self.carry.preemptions_in_flight {
                    let requester = &preemption.requester.workload;
                    if requester != id {
                        report!("the preemption for workload {requester} is filed under {id}");
                    }
                    let known = self.queues.pending().contains_key(requester)
                        || self.queues.running().contains_key(requester);
                    if !known {
                        report!(
                            "a preemption is in flight for workload {requester}, which is \
                             neither pending nor running"
                        );
                    }
                    for acked in &preemption.acked {
                        let victim = preemption
                            .plan
                            .victims
                            .iter()
                            .any(|victim| &victim.workload == acked);
                        if !victim {
                            report!(
                                "workload {acked} acknowledged the preemption for {requester} \
                                 and is not one of its victims"
                            );
                        }
                    }
                }
            }
            InputRule::TimeMovesOn => {
                let last = self.history.last_update();
                if self.now < last {
                    report!(
                        "now ({}) is before the usage history's last update ({})",
                        self.now.as_millis(),
                        last.as_millis()
                    );
                }
            }
        }
    }
}
