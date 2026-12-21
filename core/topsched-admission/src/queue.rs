//! Queues and the workloads in them.
//!
//! * [`PriorityRegistry`] and [`QueueRegistry`] hold what an operator
//!   configures: the priority classes, the queues and the tenants that
//!   own them. They check the rules that span those objects, which the
//!   model leaves to this layer.
//! * [`PendingEntry`] and [`RunningEntry`] are what admission remembers
//!   of a workload: enough to order it, charge it and, later, choose it
//!   for preemption, and no more.
//! * [`QueueState`] holds the entries and moves them between waiting and
//!   running.
//!
//! # The life of a workload
//!
//! ```text
//!            submit                  start                 finish
//! Workload ─────────► pending ───────────────► running ───────────► gone
//!                        │  ▲                     │
//!               withdraw │  └─────────────────────┘
//!                        ▼          requeue
//!                      gone
//! ```
//!
//! While a workload runs, the state keeps its pending entry aside, so
//! that a workload that is requeued, because it was preempted or its
//! hardware failed, comes back as it was: with its place in the queue,
//! its attempts, and the GPU time it has had so far added on.
//!
//! # What is checked at submission
//!
//! [`PendingEntry::from_workload`] refuses a workload
//!
//! * whose queue is not registered;
//! * whose tenant or project is not the queue's;
//! * whose priority class is not registered, or not allowed in its queue.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use topsched_model::constraints::GpuSelector;
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{
    AllocationId, DurationMs, PriorityClassName, QueueId, TenantId, Timestamp, WorkloadId,
};
use topsched_model::reasons::ReasonTrail;
use topsched_model::tenancy::{PriorityClass, Queue, Tenant};
use topsched_model::workload::Workload;

use crate::AdmissionError;

fn duplicate(kind: &'static str, value: impl ToString) -> AdmissionError {
    ModelError::DuplicateEntry {
        kind,
        value: value.to_string(),
    }
    .into()
}

fn inconsistent(reason: String) -> AdmissionError {
    ModelError::Inconsistent { reason }.into()
}

/// The priority classes of the cluster.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PriorityRegistry {
    classes: BTreeMap<PriorityClassName, PriorityClass>,
    /// The values of the classes: sorted, each once.
    values: Vec<i32>,
}

impl PriorityRegistry {
    /// Creates a registry. Two classes may share a value, but not a name.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::Model`] holding a
    /// [`ModelError::DuplicateEntry`] if two classes share a name.
    pub fn new(classes: Vec<PriorityClass>) -> Result<Self, AdmissionError> {
        let mut by_name = BTreeMap::new();
        for class in classes {
            if by_name.contains_key(&class.name) {
                return Err(duplicate("PriorityClassName", &class.name));
            }
            by_name.insert(class.name.clone(), class);
        }
        let mut values: Vec<i32> = by_name.values().map(|class| class.value).collect();
        values.sort_unstable();
        values.dedup();
        Ok(Self {
            classes: by_name,
            values,
        })
    }

    /// The class called `name`, if there is one.
    #[must_use]
    pub fn get(&self, name: &PriorityClassName) -> Option<&PriorityClass> {
        self.classes.get(name)
    }

    /// The class called `name`.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownPriorityClass`] if there is none.
    pub fn class(&self, name: &PriorityClassName) -> Result<&PriorityClass, AdmissionError> {
        self.get(name)
            .ok_or_else(|| AdmissionError::UnknownPriorityClass(name.to_string()))
    }

    /// Every class, sorted by name.
    pub fn classes(&self) -> impl ExactSizeIterator<Item = &PriorityClass> + '_ {
        self.classes.values()
    }

    /// The number of classes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.classes.len()
    }

    /// Whether there are no classes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// The lowest value of any class that is above `value`, or `None` if
    /// no class is higher. `value` need not be the value of a class.
    #[must_use]
    pub fn next_higher_value(&self, value: i32) -> Option<i32> {
        let above = self.values.partition_point(|&known| known <= value);
        self.values.get(above).copied()
    }
}

/// The queues of the cluster and the tenants that own them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueueRegistry {
    /// Sorted by ID.
    queues: Vec<Queue>,
    tenants: BTreeMap<TenantId, Tenant>,
    /// Per cohort: its member queues, sorted.
    cohorts: BTreeMap<String, Vec<QueueId>>,
}

impl QueueRegistry {
    /// Creates a registry.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::Model`] holding
    ///
    /// * a [`ModelError::DuplicateEntry`] if two queues or two tenants
    ///   share an ID;
    /// * a [`ModelError::Inconsistent`] if a queue belongs to a tenant
    ///   that is not among `tenants`.
    pub fn new(mut queues: Vec<Queue>, tenants: Vec<Tenant>) -> Result<Self, AdmissionError> {
        let mut by_id = BTreeMap::new();
        for tenant in tenants {
            if by_id.contains_key(&tenant.id) {
                return Err(duplicate("TenantId", &tenant.id));
            }
            by_id.insert(tenant.id.clone(), tenant);
        }
        queues.sort_by(|a, b| a.id().cmp(b.id()));
        if let Some(pair) = queues.windows(2).find(|pair| pair[0].id() == pair[1].id()) {
            return Err(duplicate("QueueId", pair[0].id()));
        }
        let mut cohorts: BTreeMap<String, Vec<QueueId>> = BTreeMap::new();
        for queue in &queues {
            if !by_id.contains_key(queue.tenant()) {
                return Err(inconsistent(format!(
                    "queue {} belongs to tenant {}, which is not registered",
                    queue.id(),
                    queue.tenant()
                )));
            }
            if let Some(cohort) = queue.cohort() {
                // Queues are visited in ID order, so members end up sorted.
                cohorts
                    .entry(cohort.to_owned())
                    .or_default()
                    .push(queue.id().clone());
            }
        }
        Ok(Self {
            queues,
            tenants: by_id,
            cohorts,
        })
    }

    /// Checks that every priority class a queue allows is registered.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownPriorityClass`] naming the first
    /// class that is not, queues being checked in ID order.
    pub fn check_classes(&self, priorities: &PriorityRegistry) -> Result<(), AdmissionError> {
        for queue in &self.queues {
            for class in queue.allowed_priority_classes() {
                priorities.class(class)?;
            }
        }
        Ok(())
    }

    /// The position of `queue` among the queues in ID order.
    #[must_use]
    pub fn index_of(&self, queue: &QueueId) -> Option<usize> {
        self.queues
            .binary_search_by(|known| known.id().cmp(queue))
            .ok()
    }

    /// The queue called `queue`, if there is one.
    #[must_use]
    pub fn get(&self, queue: &QueueId) -> Option<&Queue> {
        self.index_of(queue).map(|index| &self.queues[index])
    }

    /// The queue called `queue`.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownQueue`] if there is none.
    pub fn queue(&self, queue: &QueueId) -> Result<&Queue, AdmissionError> {
        self.get(queue)
            .ok_or_else(|| AdmissionError::UnknownQueue(queue.clone()))
    }

    /// Every queue, sorted by ID.
    #[must_use]
    pub fn queues(&self) -> &[Queue] {
        &self.queues
    }

    /// The number of queues.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queues.len()
    }

    /// Whether there are no queues.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queues.is_empty()
    }

    /// The tenant called `tenant`, if there is one.
    #[must_use]
    pub fn tenant(&self, tenant: &TenantId) -> Option<&Tenant> {
        self.tenants.get(tenant)
    }

    /// Every tenant, sorted by ID.
    pub fn tenants(&self) -> impl ExactSizeIterator<Item = &Tenant> + '_ {
        self.tenants.values()
    }

    /// The cohort `queue` is in, if it is registered and in one.
    #[must_use]
    pub fn cohort_of(&self, queue: &QueueId) -> Option<&str> {
        self.get(queue).and_then(Queue::cohort)
    }

    /// The queues of `cohort`, sorted. Empty if there is no such cohort.
    #[must_use]
    pub fn cohort_members(&self, cohort: &str) -> &[QueueId] {
        self.cohorts.get(cohort).map_or(&[], Vec::as_slice)
    }

    /// Every cohort that has a member, sorted by name.
    pub fn cohorts(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.cohorts.keys().map(String::as_str)
    }
}

/// Where an external admission check of a workload stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CheckState {
    /// The check has not answered yet.
    #[default]
    Pending,
    /// The check passed.
    Ready,
    /// The check refused the workload.
    Rejected,
}

/// A workload waiting to be placed.
///
/// A plain record: the fields are public. Entries made by
/// [`PendingEntry::from_workload`] are consistent with the registries
/// they were made against.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingEntry {
    /// The workload.
    pub workload: WorkloadId,
    /// The queue it waits in.
    pub queue: QueueId,
    /// The tenant that submitted it.
    pub tenant: TenantId,
    /// The name of its priority class.
    pub class: PriorityClassName,
    /// The value of its priority class when it was submitted.
    pub class_value: i32,
    /// Whether it may be preempted once it runs: its class says so and
    /// its own lifecycle policy agrees.
    pub preemptible: bool,
    /// The GPU models of the cluster it can run on. It is placed on one
    /// of them.
    pub demand_models: BTreeSet<GpuModel>,
    /// The GPUs it needs, hot spares included.
    pub gpus: u32,
    /// How long it expects to run, if it knows.
    pub expected_runtime: Option<DurationMs>,
    /// When it was submitted. Never changes.
    pub submitted_at: Timestamp,
    /// Since when it has been waiting: when it was submitted, or last
    /// requeued. Aging counts from here.
    pub pending_since: Timestamp,
    /// How many times placement was tried for it.
    pub attempts: u32,
    /// The GPU time it has had in earlier runs, in GPU-milliseconds.
    pub attained_gpu_ms: u64,
    /// Why the last attempt did not place it. Empty before the first.
    pub last_reasons: ReasonTrail,
    /// When placement was last tried for it.
    pub last_attempt_at: Option<Timestamp>,
    /// The external checks it must pass before it may try placement, by
    /// name.
    pub admission_checks: BTreeMap<String, CheckState>,
}

impl PendingEntry {
    /// The entry for a newly submitted `workload`.
    ///
    /// * `demand_models` is what the workload's GPU selector means on a
    ///   cluster with the models `cluster_models`: the model it names, or
    ///   those of the set it names, that the cluster has. A selector by
    ///   memory cannot be resolved from model names; such a workload may
    ///   run on any model as far as admission can tell, and the placer
    ///   sorts out which. The set is empty if the cluster has none of the
    ///   models asked for: the entry then waits, as nothing can admit it.
    /// * `gpus` is the GPUs of every role set together plus the hot
    ///   spares its spare policy asks for.
    /// * It has no admission checks, no attempts and no GPU time, and has
    ///   been pending since it was submitted.
    ///
    /// # Errors
    ///
    /// * [`AdmissionError::UnknownQueue`] if the workload's queue is not
    ///   registered.
    /// * [`AdmissionError::Model`] holding a [`ModelError::Inconsistent`]
    ///   if the workload's tenant or project is not the queue's.
    /// * [`AdmissionError::UnknownPriorityClass`] if its priority class is
    ///   not registered.
    /// * [`AdmissionError::ClassNotAllowed`] if its queue does not allow
    ///   the class.
    /// * [`AdmissionError::Overflow`] if its GPUs and spares together
    ///   overflow `u32`.
    pub fn from_workload(
        workload: &Workload,
        priorities: &PriorityRegistry,
        queues: &QueueRegistry,
        cluster_models: &BTreeSet<GpuModel>,
    ) -> Result<Self, AdmissionError> {
        let queue = queues.queue(workload.queue())?;
        if workload.tenant() != queue.tenant() {
            return Err(inconsistent(format!(
                "workload {} of tenant {} was submitted to queue {} of tenant {}",
                workload.id(),
                workload.tenant(),
                queue.id(),
                queue.tenant()
            )));
        }
        if workload.project() != queue.project() {
            return Err(inconsistent(format!(
                "workload {} of project {} was submitted to queue {} of project {}",
                workload.id(),
                workload.project(),
                queue.id(),
                queue.project()
            )));
        }
        let class = priorities.class(workload.priority_class())?;
        if !queue.allows(&class.name) {
            return Err(AdmissionError::ClassNotAllowed {
                queue: queue.id().clone(),
                class: class.name.to_string(),
            });
        }

        let demand_models = match workload.constraints().gpu() {
            GpuSelector::Model(model) => cluster_models.get(model).cloned().into_iter().collect(),
            GpuSelector::AnyOf(models) => models.intersection(cluster_models).cloned().collect(),
            GpuSelector::MinMemory { .. } => cluster_models.clone(),
        };
        let ranks = workload.total_gpus();
        let gpus = ranks
            .checked_add(workload.spares().spares_for(ranks))
            .ok_or(AdmissionError::Overflow("GPUs and spares"))?;

        Ok(Self {
            workload: workload.id().clone(),
            queue: queue.id().clone(),
            tenant: workload.tenant().clone(),
            class: class.name.clone(),
            class_value: class.value,
            preemptible: class.preemptible && workload.lifecycle().preemptible(),
            demand_models,
            gpus,
            expected_runtime: workload.lifecycle().expected_runtime(),
            submitted_at: workload.submitted_at(),
            pending_since: workload.submitted_at(),
            attempts: 0,
            attained_gpu_ms: 0,
            last_reasons: ReasonTrail::new(),
            last_attempt_at: None,
            admission_checks: BTreeMap::new(),
        })
    }

    /// Whether every admission check has passed. True if there are none.
    #[must_use]
    pub fn checks_ready(&self) -> bool {
        self.admission_checks
            .values()
            .all(|&state| state == CheckState::Ready)
    }
}

/// A workload that holds GPUs.
///
/// A plain record: the fields are public.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunningEntry {
    /// The workload.
    pub workload: WorkloadId,
    /// The allocation it runs on.
    pub allocation: AllocationId,
    /// The queue it is charged to.
    pub queue: QueueId,
    /// The value of its priority class.
    pub class_value: i32,
    /// Whether a workload of higher priority may preempt it.
    pub preemptible: bool,
    /// Whether a queue that lent it capacity may take that back.
    pub can_be_reclaimed_from: bool,
    /// The GPU model it runs on.
    pub model: GpuModel,
    /// The GPUs it holds, hot spares included.
    pub gpus: u32,
    /// How many of those are beyond its queue's guarantee: borrowed from
    /// the queue's cohort.
    pub borrowed: u32,
    /// When it started.
    pub started_at: Timestamp,
    /// When it is expected to end, if it said how long it runs.
    pub expected_end: Option<Timestamp>,
    /// When it last checkpointed, if it has.
    pub last_checkpoint_at: Option<Timestamp>,
    /// How long it gets to checkpoint before it is stopped.
    pub checkpoint_grace: DurationMs,
    /// Whether it has been told to stop and has not gone yet.
    pub preemption_pending: bool,
}

impl RunningEntry {
    /// The entry for `pending` starting at `now` on `gpus` GPUs of
    /// `model`, of which `borrowed` are beyond its queue's guarantee.
    ///
    /// The entry may have its capacity reclaimed exactly if it borrowed
    /// any. It is expected to end when its expected runtime is up, if it
    /// gave one. It has not checkpointed and is not being preempted.
    #[must_use]
    pub fn starting(
        pending: &PendingEntry,
        allocation: AllocationId,
        model: GpuModel,
        gpus: u32,
        borrowed: u32,
        checkpoint_grace: DurationMs,
        now: Timestamp,
    ) -> Self {
        Self {
            workload: pending.workload.clone(),
            allocation,
            queue: pending.queue.clone(),
            class_value: pending.class_value,
            preemptible: pending.preemptible,
            can_be_reclaimed_from: borrowed > 0,
            model,
            gpus,
            borrowed,
            started_at: now,
            expected_end: pending
                .expected_runtime
                .and_then(|runtime| now.checked_add(runtime)),
            last_checkpoint_at: None,
            checkpoint_grace,
            preemption_pending: false,
        }
    }

    /// The GPU time of this run up to `now`, in GPU-milliseconds:
    /// `gpus × (now − started_at)`, stopping at `u64::MAX`. Zero if `now`
    /// is before the start.
    #[must_use]
    pub fn gpu_ms(&self, now: Timestamp) -> u64 {
        now.saturating_sub(self.started_at)
            .as_millis()
            .saturating_mul(u64::from(self.gpus))
    }
}

/// A workload that has finished, as [`QueueState::finish`] returns it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finished {
    /// Its last run.
    pub entry: RunningEntry,
    /// The GPU time of all its runs together, in GPU-milliseconds.
    pub attained_gpu_ms: u64,
}

/// Everything a [`QueueState`] holds about one workload, as
/// [`QueueState::save`] took it: enough to put the workload back exactly
/// as it was with [`QueueState::restore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedWorkload {
    pending: Option<PendingEntry>,
    running: Option<RunningEntry>,
    started: Option<PendingEntry>,
}

/// The workloads admission knows: those waiting and those running.
///
/// See the [module documentation](self#the-life-of-a-workload). A
/// workload is in at most one of the two maps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueueState {
    pending: BTreeMap<WorkloadId, PendingEntry>,
    running: BTreeMap<WorkloadId, RunningEntry>,
    /// Per queue with pending workloads: their IDs.
    by_queue: BTreeMap<QueueId, BTreeSet<WorkloadId>>,
    /// The pending entry of every running workload, as it was when the
    /// workload started.
    started: BTreeMap<WorkloadId, PendingEntry>,
}

impl QueueState {
    /// A state with no workloads.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The waiting workloads, by ID.
    #[must_use]
    pub fn pending(&self) -> &BTreeMap<WorkloadId, PendingEntry> {
        &self.pending
    }

    /// The running workloads, by ID.
    #[must_use]
    pub fn running(&self) -> &BTreeMap<WorkloadId, RunningEntry> {
        &self.running
    }

    /// The IDs of the workloads waiting in `queue`, sorted.
    pub fn pending_in(&self, queue: &QueueId) -> impl Iterator<Item = &WorkloadId> + '_ {
        self.by_queue.get(queue).into_iter().flatten()
    }

    /// How many workloads wait in `queue`.
    #[must_use]
    pub fn pending_count(&self, queue: &QueueId) -> usize {
        self.by_queue.get(queue).map_or(0, BTreeSet::len)
    }

    /// The queues with waiting workloads, sorted, each with the IDs of
    /// those workloads, sorted.
    pub fn queues_with_pending(
        &self,
    ) -> impl Iterator<Item = (&QueueId, &BTreeSet<WorkloadId>)> + '_ {
        self.by_queue.iter()
    }

    fn index(&mut self, entry: &PendingEntry) {
        // The queue's ID is copied only for its first entry.
        match self.by_queue.get_mut(&entry.queue) {
            Some(ids) => {
                ids.insert(entry.workload.clone());
            }
            None => {
                self.by_queue.insert(
                    entry.queue.clone(),
                    BTreeSet::from([entry.workload.clone()]),
                );
            }
        }
    }

    fn unindex(&mut self, entry: &PendingEntry) {
        if let Some(ids) = self.by_queue.get_mut(&entry.queue) {
            ids.remove(&entry.workload);
            if ids.is_empty() {
                self.by_queue.remove(&entry.queue);
            }
        }
    }

    fn pending_mut(&mut self, id: &WorkloadId) -> Result<&mut PendingEntry, AdmissionError> {
        self.pending
            .get_mut(id)
            .ok_or_else(|| AdmissionError::UnknownWorkload(id.clone()))
    }

    fn running_mut(&mut self, id: &WorkloadId) -> Result<&mut RunningEntry, AdmissionError> {
        self.running
            .get_mut(id)
            .ok_or_else(|| AdmissionError::UnknownWorkload(id.clone()))
    }

    /// Everything the state holds about workload `id`, to be put back
    /// later with [`restore`](Self::restore). For a workload the state
    /// does not know, that is nothing: restoring it removes the workload.
    ///
    /// Saving the workloads an operation touches and restoring them if
    /// it fails undoes the operation without copying the whole state.
    #[must_use]
    pub fn save(&self, id: &WorkloadId) -> SavedWorkload {
        SavedWorkload {
            pending: self.pending.get(id).cloned(),
            running: self.running.get(id).cloned(),
            started: self.started.get(id).cloned(),
        }
    }

    /// Puts workload `id` back as it was when `saved` was taken with
    /// [`save`](Self::save) for the same ID: waiting, running or
    /// unknown, with every field as it was. Other workloads are not
    /// touched.
    pub fn restore(&mut self, id: &WorkloadId, saved: SavedWorkload) {
        if let Some(current) = self.pending.remove(id) {
            self.unindex(&current);
        }
        self.running.remove(id);
        self.started.remove(id);
        if let Some(pending) = saved.pending {
            self.index(&pending);
            self.pending.insert(id.clone(), pending);
        }
        if let Some(running) = saved.running {
            self.running.insert(id.clone(), running);
        }
        if let Some(started) = saved.started {
            self.started.insert(id.clone(), started);
        }
    }

    /// Adds a waiting workload.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::DuplicateWorkload`] if the workload is
    /// already pending or running.
    pub fn submit(&mut self, entry: PendingEntry) -> Result<(), AdmissionError> {
        if self.pending.contains_key(&entry.workload) || self.running.contains_key(&entry.workload)
        {
            return Err(AdmissionError::DuplicateWorkload(entry.workload));
        }
        self.index(&entry);
        self.pending.insert(entry.workload.clone(), entry);
        Ok(())
    }

    /// Removes a waiting workload and returns its entry.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownWorkload`] if the workload is not
    /// pending. A running workload is not withdrawn; it is
    /// [finished](Self::finish).
    pub fn withdraw(&mut self, id: &WorkloadId) -> Result<PendingEntry, AdmissionError> {
        let entry = self
            .pending
            .remove(id)
            .ok_or_else(|| AdmissionError::UnknownWorkload(id.clone()))?;
        self.unindex(&entry);
        Ok(entry)
    }

    /// Records that placement was tried for a waiting workload at `now`
    /// and did not place it, for the reasons in `reasons`.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownWorkload`] if the workload is not
    /// pending.
    pub fn record_attempt(
        &mut self,
        id: &WorkloadId,
        reasons: ReasonTrail,
        now: Timestamp,
    ) -> Result<(), AdmissionError> {
        let entry = self.pending_mut(id)?;
        entry.attempts = entry.attempts.saturating_add(1);
        entry.last_reasons = reasons;
        entry.last_attempt_at = Some(now);
        Ok(())
    }

    /// Sets the state of the admission check `check` of a waiting
    /// workload, adding the check if the workload did not have it.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownWorkload`] if the workload is not
    /// pending.
    pub fn set_check(
        &mut self,
        id: &WorkloadId,
        check: impl Into<String>,
        state: CheckState,
    ) -> Result<(), AdmissionError> {
        self.pending_mut(id)?
            .admission_checks
            .insert(check.into(), state);
        Ok(())
    }

    /// Moves a waiting workload to running, as `entry` describes it.
    ///
    /// # Errors
    ///
    /// * [`AdmissionError::UnknownWorkload`] if the workload is not
    ///   pending.
    /// * [`AdmissionError::Model`] holding a [`ModelError::Inconsistent`]
    ///   if `entry` is for another workload or another queue, or says it
    ///   borrowed more GPUs than it holds.
    ///
    /// Nothing changes on an error.
    pub fn start(&mut self, id: &WorkloadId, entry: RunningEntry) -> Result<(), AdmissionError> {
        let Some(pending) = self.pending.get(id) else {
            return Err(AdmissionError::UnknownWorkload(id.clone()));
        };
        if entry.workload != *id {
            return Err(inconsistent(format!(
                "the running entry of workload {} was given for workload {id}",
                entry.workload
            )));
        }
        if entry.queue != pending.queue {
            return Err(inconsistent(format!(
                "workload {id} waits in queue {} and was started in queue {}",
                pending.queue, entry.queue
            )));
        }
        if entry.borrowed > entry.gpus {
            return Err(inconsistent(format!(
                "workload {id} borrowed {} GPUs and holds {}",
                entry.borrowed, entry.gpus
            )));
        }
        if let Some(pending) = self.pending.remove(id) {
            self.unindex(&pending);
            self.started.insert(id.clone(), pending);
        }
        self.running.insert(id.clone(), entry);
        Ok(())
    }

    /// Removes a running workload that ended at `now`.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownWorkload`] if the workload is not
    /// running.
    pub fn finish(&mut self, id: &WorkloadId, now: Timestamp) -> Result<Finished, AdmissionError> {
        let entry = self
            .running
            .remove(id)
            .ok_or_else(|| AdmissionError::UnknownWorkload(id.clone()))?;
        let earlier = self
            .started
            .remove(id)
            .map_or(0, |pending| pending.attained_gpu_ms);
        Ok(Finished {
            attained_gpu_ms: earlier.saturating_add(entry.gpu_ms(now)),
            entry,
        })
    }

    /// Moves a running workload back to waiting at `now`, because it was
    /// preempted or lost its hardware, and returns the run that ended.
    ///
    /// The workload comes back with the entry it had when it started,
    /// changed in three ways: the GPU time of the run is added to
    /// `attained_gpu_ms`; it has been pending since `now`, so aging
    /// starts afresh; and the reasons of its last failed attempt, which
    /// no longer explain anything, are gone. It keeps its submission
    /// time, and so its place under FIFO.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownWorkload`] if the workload is not
    /// running.
    pub fn requeue(
        &mut self,
        id: &WorkloadId,
        now: Timestamp,
    ) -> Result<RunningEntry, AdmissionError> {
        let run = self
            .running
            .remove(id)
            .ok_or_else(|| AdmissionError::UnknownWorkload(id.clone()))?;
        // `start` keeps an entry aside for every workload it starts.
        if let Some(mut pending) = self.started.remove(id) {
            pending.attained_gpu_ms = pending.attained_gpu_ms.saturating_add(run.gpu_ms(now));
            pending.pending_since = now;
            pending.last_reasons = ReasonTrail::new();
            pending.last_attempt_at = None;
            self.index(&pending);
            self.pending.insert(id.clone(), pending);
        }
        Ok(run)
    }

    /// Records that a running workload checkpointed at `at`.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownWorkload`] if the workload is not
    /// running.
    pub fn record_checkpoint(
        &mut self,
        id: &WorkloadId,
        at: Timestamp,
    ) -> Result<(), AdmissionError> {
        self.running_mut(id)?.last_checkpoint_at = Some(at);
        Ok(())
    }

    /// Sets how many GPUs a running workload holds, hot spares
    /// included: it was resized, or gave up a GPU that failed. What it
    /// borrowed is at most what it holds.
    ///
    /// The queue's quota is not touched: whoever changes what a
    /// workload holds charges or releases the difference.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownWorkload`] if the workload is not
    /// running.
    pub fn set_held(&mut self, id: &WorkloadId, gpus: u32) -> Result<(), AdmissionError> {
        let entry = self.running_mut(id)?;
        entry.gpus = gpus;
        entry.borrowed = entry.borrowed.min(gpus);
        Ok(())
    }

    /// Sets whether a running workload has been told to stop.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownWorkload`] if the workload is not
    /// running.
    pub fn set_preemption_pending(
        &mut self,
        id: &WorkloadId,
        pending: bool,
    ) -> Result<(), AdmissionError> {
        self.running_mut(id)?.preemption_pending = pending;
        Ok(())
    }
}
