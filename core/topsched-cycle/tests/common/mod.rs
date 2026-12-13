//! Fixtures shared by the integration tests: a small cluster with
//! workloads waiting and running on it, taken apart so that a test can
//! change one part and put it together again.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use topsched_admission::preemption::{PreemptionCause, Victim};
use topsched_admission::{
    AdmissionConfig, PendingEntry, PreemptionPlan, PriorityRegistry, QueueRegistry, QueueState,
    QuotaLedger, RunningEntry, UsageHistory,
};
use topsched_cycle::decisions::{CycleOutput, DecisionKind, QueueOp};
use topsched_cycle::inputs::{CarryState, CycleInputs, InFlightPreemption, Signal};
use topsched_cycle::Scheduler;
use topsched_index::{ClusterSnapshot, IndexConfig};
use topsched_model::allocation::{Allocation, AllocationState, RankAssignment};
use topsched_model::constraints::{Constraints, GpuSelector, Preferences, SparePolicy};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{
    AllocationId, Attempt, DurationMs, Epoch, GpuId, QueueId, Revision, Timestamp, WorkloadId,
};
use topsched_model::reservation::Reservation;
use topsched_model::tenancy::{PriorityClass, Queue, Quota, Tenant};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};
use topsched_topology::Topology;

pub const H100: GpuModel = GpuModel::H100Sxm;
pub const MINUTE: u64 = 60_000;
pub const HOUR: u64 = 60 * MINUTE;
/// The time of the cycle in [`Parts::base`].
pub const NOW: u64 = 10 * HOUR;

pub fn at(ms: u64) -> Timestamp {
    Timestamp::from_millis(ms)
}

pub fn ms(ms: u64) -> DurationMs {
    DurationMs::from_millis(ms)
}

pub fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

pub fn qid(name: &str) -> QueueId {
    name.parse().unwrap()
}

pub fn aid(name: &str) -> AllocationId {
    name.parse().unwrap()
}

/// The ID of the allocation [`allocation`] makes for `workload`.
pub fn alloc_id(workload: &str) -> AllocationId {
    aid(&format!("alloc-{workload}"))
}

pub fn class(name: &str, value: i32, preemptible: bool) -> PriorityClass {
    PriorityClass {
        name: name.parse().unwrap(),
        value,
        preemptible,
        can_preempt: !preemptible,
    }
}

/// `low` (100), `normal` (200) and `high` (1 000).
pub fn classes() -> Vec<PriorityClass> {
    vec![
        class("low", 100, true),
        class("normal", 200, true),
        class("high", 1_000, false),
    ]
}

/// A queue of tenant `acme`, project `research`, guaranteed `guaranteed`
/// H100s and allowed `limit`, that allows all three classes.
pub fn queue(id: &str, guaranteed: u32, limit: u32) -> Queue {
    let of = |gpus: u32| BTreeMap::from([(H100, gpus)]);
    Queue::new(
        qid(id),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        1,
        Quota::new(of(guaranteed), of(limit)).unwrap(),
        ["low", "normal", "high"]
            .map(|name| name.parse().unwrap())
            .to_vec(),
        None,
    )
    .unwrap()
}

pub fn registry(queues: Vec<Queue>) -> QueueRegistry {
    let tenant = Tenant {
        id: "acme".parse().unwrap(),
        display_name: "ACME".into(),
    };
    QueueRegistry::new(queues, vec![tenant]).unwrap()
}

/// The spec of workload `id`: `gpus` single-GPU replicas of H100 in
/// `queue`, of tenant `acme` and project `research`.
pub fn spec(id: &str, queue: &str, class: &str, kind: WorkloadKind, gpus: u32) -> Workload {
    Workload::new(
        wid(id),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        qid(queue),
        class.parse().unwrap(),
        kind,
        vec![RoleSet::new("worker", gpus, 1, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::new(true, ms(0), None, None, None).unwrap(),
        at(0),
    )
    .unwrap()
}

/// The pending entry of `spec` under the classes and queues given.
pub fn entry_of(spec: &Workload, classes: &[PriorityClass], queues: &[Queue]) -> PendingEntry {
    PendingEntry::from_workload(
        spec,
        &PriorityRegistry::new(classes.to_vec()).unwrap(),
        &registry(queues.to_vec()),
        &BTreeSet::from([H100]),
    )
    .unwrap()
}

/// An allocation `alloc-<workload>` of `workload` on `gpus`, in `state`.
pub fn allocation(workload: &str, gpus: &[u32], state: AllocationState) -> Allocation {
    let ranks = (0u32..)
        .zip(gpus)
        .map(|(rank, &gpu)| RankAssignment {
            rank,
            role: "worker".into(),
            gpu: GpuId::new(gpu),
            nic: None,
        })
        .collect();
    Allocation::new(
        alloc_id(workload),
        wid(workload),
        Attempt::ZERO,
        Epoch::ZERO,
        ranks,
        Vec::new(),
        None,
        Vec::new(),
        Vec::new(),
        state,
    )
    .unwrap()
}

/// An HGX pod of `sus` units of `nodes_per_su` nodes of 8 H100s.
pub fn hgx(sus: u32, nodes_per_su: u32) -> Arc<Topology> {
    let params = HgxSuperpodParams {
        num_sus: sus,
        nodes_per_su,
        ..HgxSuperpodParams::default()
    };
    Arc::new(hgx_superpod::generate(&params).unwrap())
}

/// The inputs of a cycle, taken apart.
#[derive(Clone)]
pub struct Parts {
    pub topology: Arc<Topology>,
    pub allocations: Vec<Allocation>,
    pub reservations: Vec<Reservation>,
    pub specs: BTreeMap<WorkloadId, Workload>,
    /// The workloads that wait.
    pub pending: Vec<PendingEntry>,
    /// The workloads that run: the entry each waited with and the entry
    /// it runs with.
    pub running: Vec<(PendingEntry, RunningEntry)>,
    /// The queues in the queue registry.
    pub queues: Vec<Queue>,
    /// The queues in the quota ledger.
    pub ledger_queues: Vec<Queue>,
    pub classes: Vec<PriorityClass>,
    pub signals: Vec<Signal>,
    pub carry: CarryState,
    pub now: u64,
    /// The time the usage history was last advanced to.
    pub history_at: u64,
}

impl Parts {
    /// A cluster with nothing on it: 32 H100s, queues `a` and `b`, each
    /// guaranteed 16 GPUs and allowed 32.
    pub fn empty() -> Self {
        let queues = vec![queue("a", 16, 32), queue("b", 16, 32)];
        Self {
            topology: hgx(2, 2),
            allocations: Vec::new(),
            reservations: Vec::new(),
            specs: BTreeMap::new(),
            pending: Vec::new(),
            running: Vec::new(),
            ledger_queues: queues.clone(),
            queues,
            classes: classes(),
            signals: Vec::new(),
            carry: CarryState::default(),
            now: NOW,
            history_at: NOW - MINUTE,
        }
    }

    /// Adds the spec of a workload and returns its pending entry.
    pub fn add_spec(&mut self, id: &str, queue: &str, class: &str, gpus: u32) -> PendingEntry {
        let spec = spec(id, queue, class, WorkloadKind::Batch, gpus);
        let entry = entry_of(&spec, &self.classes, &self.queues);
        self.specs.insert(wid(id), spec);
        entry
    }

    /// Adds a workload that waits.
    pub fn wait(&mut self, id: &str, queue: &str, class: &str, gpus: u32) {
        let entry = self.add_spec(id, queue, class, gpus);
        self.pending.push(entry);
    }

    /// Adds a workload that runs on `gpus`, with its allocation in
    /// `state`.
    pub fn run(
        &mut self,
        id: &str,
        queue: &str,
        class: &str,
        gpus: &[u32],
        state: AllocationState,
    ) {
        let entry = self.add_spec(id, queue, class, gpus.len() as u32);
        let running = RunningEntry::starting(
            &entry,
            alloc_id(id),
            H100,
            entry.gpus,
            0,
            ms(5 * MINUTE),
            at(self.now - HOUR),
        );
        self.allocations.push(allocation(id, gpus, state));
        self.running.push((entry, running));
    }

    /// A cluster in the middle of things, consistent in every respect:
    ///
    /// * four workloads run, their allocations Committed, FabricReady,
    ///   Bound and Running, and two more that are being preempted;
    /// * three wait, one of them the requester of that preemption;
    /// * one spec is a new submission, neither waiting nor running;
    /// * one allocation is being released and one has ended;
    /// * deadlines, the preemption and the ended allocation are
    ///   carried, and signals have arrived, some about things nobody
    ///   knows.
    pub fn base() -> Self {
        use AllocationState::{Bound, Committed, FabricReady, Released, Releasing, Running};
        let mut parts = Self::empty();
        parts.run("r-committed", "a", "normal", &[0, 1, 2, 3], Committed);
        parts.run("r-fabric", "a", "normal", &[4, 5, 6, 7], FabricReady);
        parts.run("r-bound", "b", "normal", &[8, 9, 10, 11], Bound);
        parts.run("r-running", "b", "high", &[12, 13, 14, 15], Running);
        parts.run("victim-1", "b", "low", &[16, 17], Running);
        parts.run("victim-2", "b", "low", &[18, 19], Running);
        parts.wait("p-1", "a", "normal", 2);
        parts.wait("p-2", "b", "low", 8);
        parts.wait("requester", "a", "high", 4);
        parts.add_spec("fresh", "a", "normal", 1);
        // A workload that finished and one that ended long ago: gone
        // from the queues, their allocations still in the snapshot.
        parts
            .allocations
            .push(allocation("gone", &[20, 21], Releasing));
        parts
            .allocations
            .push(allocation("old", &[22, 23], Released));

        let now = parts.now;
        let deadline = |state, after| (state, at(now + after));
        parts.carry = CarryState {
            deadlines: BTreeMap::from([
                (alloc_id("r-committed"), deadline(Committed, 2 * MINUTE)),
                (alloc_id("r-fabric"), deadline(FabricReady, 5 * MINUTE)),
                (alloc_id("gone"), deadline(Releasing, 5 * MINUTE)),
            ]),
            preemptions_in_flight: BTreeMap::from([(
                wid("requester"),
                parts.preemption("requester", &["victim-1", "victim-2"], &["victim-1"]),
            )]),
            terminal_since: BTreeMap::from([(alloc_id("old"), at(now - 3 * MINUTE))]),
            cycle_counter: 7,
            ..CarryState::default()
        };
        parts.signals = vec![
            Signal::FabricReady {
                allocation: alloc_id("r-committed"),
            },
            Signal::CheckpointAck {
                workload: wid("victim-2"),
            },
            Signal::ReleaseConfirmed {
                allocation: alloc_id("gone"),
            },
            // Late and repeated signals are normal.
            Signal::Started {
                allocation: aid("alloc-nobody"),
            },
            Signal::Withdraw {
                workload: wid("nobody"),
            },
        ];
        parts
    }

    /// A preemption in flight for the waiting workload `requester`,
    /// with the running workloads `victims`, of which `acked` have
    /// acknowledged.
    pub fn preemption(
        &self,
        requester: &str,
        victims: &[&str],
        acked: &[&str],
    ) -> InFlightPreemption {
        let entry = |id: &str| {
            let all = self
                .pending
                .iter()
                .chain(self.running.iter().map(|(p, _)| p));
            all.clone()
                .find(|entry| entry.workload == wid(id))
                .unwrap_or_else(|| panic!("{id} is not in the parts"))
                .clone()
        };
        let victims: Vec<Victim> = victims
            .iter()
            .map(|id| {
                let victim = entry(id);
                Victim {
                    workload: victim.workload.clone(),
                    allocation: alloc_id(id),
                    queue: victim.queue.clone(),
                    class_value: victim.class_value,
                    gpus: victim.gpus,
                    lost_gpu_ms: u64::from(victim.gpus) * HOUR,
                    checkpoint_grace: ms(5 * MINUTE),
                    cause: PreemptionCause::Priority,
                }
            })
            .collect();
        InFlightPreemption {
            plan: PreemptionPlan {
                domain: self.topology.root(),
                level: TopologyLevel::Site,
                lost_gpu_ms: victims.iter().map(|victim| victim.lost_gpu_ms).sum(),
                ready_by: at(self.now + 5 * MINUTE),
                victims,
            },
            requester: entry(requester),
            deadline: at(self.now + 5 * MINUTE),
            acked: acked.iter().map(|id| wid(id)).collect(),
        }
    }

    pub fn snapshot(&self) -> ClusterSnapshot {
        ClusterSnapshot::from_parts(
            Arc::clone(&self.topology),
            Arc::new(IndexConfig::default()),
            Revision::new(41),
            Vec::new(),
            self.allocations.clone(),
            self.reservations.clone(),
        )
        .unwrap()
    }

    /// The queues with every waiting and running workload in them.
    pub fn queue_state(&self) -> QueueState {
        let mut state = QueueState::new();
        for entry in &self.pending {
            state.submit(entry.clone()).unwrap();
        }
        for (entry, running) in &self.running {
            state.submit(entry.clone()).unwrap();
            state.start(&entry.workload, running.clone()).unwrap();
        }
        state
    }

    /// The ledger of `ledger_queues`, charged with what runs in them.
    pub fn ledger(&self) -> QuotaLedger {
        let mut ledger = QuotaLedger::new(&registry(self.ledger_queues.clone()));
        for (_, running) in &self.running {
            if ledger.has_queue(&running.queue) {
                ledger
                    .charge(&running.queue, &running.model, running.gpus)
                    .unwrap();
            }
        }
        ledger
    }

    pub fn history(&self) -> UsageHistory {
        UsageHistory::new(&AdmissionConfig::default(), at(self.history_at))
    }

    /// The inputs these parts make.
    pub fn build(&self) -> CycleInputs {
        CycleInputs {
            snapshot: self.snapshot(),
            workloads: self.specs.clone(),
            queues: self.queue_state(),
            quota: self.ledger(),
            history: self.history(),
            priorities: PriorityRegistry::new(self.classes.clone()).unwrap(),
            queue_registry: registry(self.queues.clone()),
            signals: self.signals.clone(),
            carry: self.carry.clone(),
            now: at(self.now),
            epoch: Epoch::new(3),
            seed: 42,
        }
    }
}

/// A small deterministic generator (xorshift64*) for the tests' own
/// random choices, apart from the crate's.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 33) as u32 % n
    }

    pub fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }

    pub fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u32) as usize].clone()
    }
}

// ---------------------------------------------------------------------
// A world that cycles run on
// ---------------------------------------------------------------------

/// A queue of tenant `acme`, project `research`, in `cohort`.
pub fn cohort_queue(id: &str, guaranteed: u32, limit: u32, cohort: &str) -> Queue {
    let of = |gpus: u32| BTreeMap::from([(H100, gpus)]);
    Queue::new(
        qid(id),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        1,
        Quota::new(of(guaranteed), of(limit)).unwrap(),
        ["low", "normal", "high"]
            .map(|name| name.parse().unwrap())
            .to_vec(),
        Some(cohort.to_owned()),
    )
    .unwrap()
}

/// A spec like [`spec`], with everything a test may want to vary.
#[allow(clippy::too_many_arguments)]
pub fn spec_with(
    id: &str,
    queue: &str,
    class: &str,
    kind: WorkloadKind,
    replicas: u32,
    gpus_per_replica: u32,
    spares: SparePolicy,
    lifecycle: LifecyclePolicy,
    submitted: u64,
) -> Workload {
    Workload::new(
        wid(id),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        qid(queue),
        class.parse().unwrap(),
        kind,
        vec![RoleSet::new("worker", replicas, gpus_per_replica, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        spares,
        lifecycle,
        at(submitted),
    )
    .unwrap()
}

/// The cluster, the queues and everything else a cycle reads, kept
/// from cycle to cycle the way a driver keeps them: every unit of an
/// output is committed, in order, and the carried state is taken over.
#[derive(Clone)]
pub struct World {
    pub snapshot: ClusterSnapshot,
    pub specs: BTreeMap<WorkloadId, Workload>,
    pub queues: QueueState,
    pub quota: QuotaLedger,
    pub history: UsageHistory,
    pub priorities: PriorityRegistry,
    pub registry: QueueRegistry,
    pub carry: CarryState,
    pub now: u64,
    pub epoch: Epoch,
    pub seed: u64,
}

impl World {
    /// An empty cluster on `topology` with the queues given, at [`NOW`].
    pub fn new(topology: Arc<Topology>, queues: Vec<Queue>) -> Self {
        let registry = registry(queues);
        Self {
            snapshot: ClusterSnapshot::empty(
                topology,
                Arc::new(IndexConfig::default()),
                Revision::new(1),
            )
            .unwrap(),
            specs: BTreeMap::new(),
            queues: QueueState::new(),
            quota: QuotaLedger::new(&registry),
            history: UsageHistory::new(&AdmissionConfig::default(), at(NOW)),
            priorities: PriorityRegistry::new(classes()).unwrap(),
            registry,
            carry: CarryState::default(),
            now: NOW,
            epoch: Epoch::new(1),
            seed: 42,
        }
    }

    /// The world the inputs describe.
    pub fn of(inputs: CycleInputs) -> Self {
        Self {
            snapshot: inputs.snapshot,
            specs: inputs.workloads,
            queues: inputs.queues,
            quota: inputs.quota,
            history: inputs.history,
            priorities: inputs.priorities,
            registry: inputs.queue_registry,
            carry: inputs.carry,
            now: inputs.now.as_millis(),
            epoch: inputs.epoch,
            seed: inputs.seed,
        }
    }

    /// Hands in a new workload: its spec, for the next cycle to take in.
    pub fn submit(&mut self, spec: Workload) {
        self.specs.insert(spec.id().clone(), spec);
    }

    pub fn inputs(&self, signals: Vec<Signal>) -> CycleInputs {
        CycleInputs {
            snapshot: self.snapshot.clone(),
            workloads: self.specs.clone(),
            queues: self.queues.clone(),
            quota: self.quota.clone(),
            history: self.history.clone(),
            priorities: self.priorities.clone(),
            queue_registry: self.registry.clone(),
            signals,
            carry: self.carry.clone(),
            now: at(self.now),
            epoch: self.epoch,
            seed: self.seed,
        }
    }

    /// Commits every unit of `output`, in order, and takes over its
    /// carried state. Specs of workloads that finished, were withdrawn
    /// or could not be submitted are dropped.
    ///
    /// Panics if a unit does not commit.
    pub fn commit(&mut self, output: &CycleOutput) {
        assert_eq!(
            output.revision_base,
            self.snapshot.revision(),
            "the output is for another revision"
        );
        for unit in &output.units {
            let revision = self.snapshot.revision().checked_next().unwrap();
            self.snapshot = unit
                .commit(
                    &self.snapshot,
                    &mut self.queues,
                    &mut self.quota,
                    &mut self.history,
                    revision,
                    at(self.now),
                )
                .unwrap_or_else(|error| panic!("unit {} did not commit: {error}", unit.seq));
            for op in &unit.queue_ops {
                if let QueueOp::Finish { workload, .. } | QueueOp::Withdraw { workload } = op {
                    self.specs.remove(workload);
                }
            }
            if let (DecisionKind::Rejected, Some(workload)) = (unit.kind, &unit.workload) {
                let known = self.queues.pending().contains_key(workload)
                    || self.queues.running().contains_key(workload);
                if !known {
                    self.specs.remove(workload);
                }
            }
        }
        self.carry = output.carry.clone();
    }

    /// Runs one cycle on the world with `signals` and commits it.
    pub fn step(&mut self, scheduler: &mut Scheduler, signals: Vec<Signal>) -> CycleOutput {
        let output = scheduler
            .run(self.inputs(signals))
            .unwrap_or_else(|error| panic!("the cycle failed: {error}"));
        output.validate().unwrap();
        self.commit(&output);
        output
    }

    /// The allocation `workload` runs on.
    pub fn allocation_of(&self, workload: &str) -> Option<&Allocation> {
        let run = self.queues.running().get(&wid(workload))?;
        self.snapshot.allocation(&run.allocation)
    }

    /// The state of the allocation `workload` runs on.
    pub fn state_of(&self, workload: &str) -> Option<AllocationState> {
        self.allocation_of(workload).map(Allocation::state)
    }

    /// The signals that move every allocation one step on: fabric
    /// ready, bound, started, and released for those being released.
    pub fn progress(&self) -> Vec<Signal> {
        let mut signals = Vec::new();
        for (id, allocation) in self.snapshot.allocations().iter() {
            let allocation_id = id.clone();
            signals.push(match allocation.state() {
                AllocationState::Committed => Signal::FabricReady {
                    allocation: allocation_id,
                },
                AllocationState::FabricReady => Signal::Bound {
                    allocation: allocation_id,
                },
                AllocationState::Bound => Signal::Started {
                    allocation: allocation_id,
                },
                AllocationState::Releasing => Signal::ReleaseConfirmed {
                    allocation: allocation_id,
                },
                _ => continue,
            });
        }
        signals
    }

    /// Runs cycles with [`progress`](Self::progress) signals until
    /// `workload` is Running; panics if it is not after ten.
    pub fn run_until_running(&mut self, scheduler: &mut Scheduler, workload: &str) {
        for _ in 0..10 {
            if self.state_of(workload) == Some(AllocationState::Running) {
                return;
            }
            let signals = self.progress();
            self.step(scheduler, signals);
            self.now += 1_000;
        }
        assert_eq!(self.state_of(workload), Some(AllocationState::Running));
    }

    /// The GPUs of each model the allocations of the workloads running
    /// in `queue` hold.
    pub fn held_by(&self, queue: &QueueId) -> BTreeMap<GpuModel, u32> {
        let topology = self.snapshot.topology();
        let mut held = BTreeMap::new();
        for run in self.queues.running().values() {
            if &run.queue != queue {
                continue;
            }
            let allocation = self
                .snapshot
                .allocation(&run.allocation)
                .unwrap_or_else(|| panic!("allocation {} is missing", run.allocation));
            for gpu in allocation.gpus() {
                let model = topology.gpu(gpu).unwrap().spec.model().clone();
                *held.entry(model).or_insert(0) += 1;
            }
        }
        held
    }

    /// Checks everything that must hold between cycles, whatever
    /// happened in them. Panics with what does not.
    pub fn check_invariants(&self) {
        // The snapshot's indexes agree with a recount from scratch.
        let mismatches = self.snapshot.check();
        assert!(mismatches.is_empty(), "snapshot mismatches: {mismatches:?}");
        // The parts agree with each other: the next cycle can run.
        let found = self.inputs(Vec::new()).inconsistencies();
        assert!(found.is_empty(), "inconsistent: {found:?}");

        // Quota: the ledger says what the allocations hold, no queue is
        // over its limit, and a queue that cannot borrow is within its
        // guarantee.
        let mut total = 0u32;
        for queue in self.registry.queues() {
            let id = queue.id();
            let held = self.held_by(id);
            let in_use: BTreeMap<GpuModel, u32> = self
                .quota
                .usage_of(id)
                .filter(|&(_, gpus)| gpus > 0)
                .map(|(model, gpus)| (model.clone(), gpus))
                .collect();
            assert_eq!(in_use, held, "queue {id}: ledger against allocations");
            for (model, &gpus) in &held {
                assert!(
                    gpus <= self.quota.limit(id, model),
                    "queue {id} holds {gpus} {model}, over its limit"
                );
                if self.registry.cohort_of(id).is_none() {
                    assert!(
                        gpus <= self.quota.guaranteed(id, model),
                        "queue {id} holds {gpus} {model}, over its guarantee, with no cohort"
                    );
                }
                total += gpus;
            }
        }
        assert!(total as usize <= self.snapshot.topology().gpu_count());

        // Gangs: a workload has all its GPUs or none; no GPU twice.
        let mut seen = BTreeSet::new();
        for (id, allocation) in self.snapshot.allocations().iter() {
            if allocation.state().is_terminal() {
                continue;
            }
            for gpu in allocation.gpus() {
                assert!(seen.insert(gpu), "GPU {gpu} is held twice ({id})");
            }
        }
        for (id, run) in self.queues.running() {
            let spec = &self.specs[id];
            let allocation = self.snapshot.allocation(&run.allocation).unwrap();
            if spec.kind() != WorkloadKind::Inference {
                assert_eq!(
                    allocation.ranks().len() as u32,
                    spec.total_gpus(),
                    "workload {id} runs on part of its gang"
                );
            }
        }

        // Carried state: every allocation that waits for a signal has a
        // deadline once a cycle has seen it.
        for id in self.carry.deadlines.keys() {
            assert!(self.snapshot.allocation(id).is_some());
        }
    }
}
