//! Fixtures shared by the mirror's tests: a store seeded with a
//! cluster, and a driver that runs real cycles on a mirror and writes
//! what they decide to the store.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::Serialize;

use topsched_engine::config::PolicyRef;
use topsched_engine::snapshot_feed::{
    Mirror, MirrorChange, MirrorFeed, UsageRecord, WorkloadRecord, WorkloadStatus, USAGE_KEY,
};
use topsched_engine::topsched_core::cycle::decisions::{CycleOutput, DecisionKind, QueueOp};
use topsched_engine::topsched_core::cycle::{CycleInputs, PolicySet, Scheduler};
use topsched_engine::topsched_core::index::occupies;
use topsched_engine::topsched_core::model::allocation::RankAssignment;
use topsched_engine::topsched_core::model::gpu::GpuModel;
use topsched_engine::topsched_core::model::health::RiskScore;
use topsched_engine::topsched_core::model::ids::{Attempt, QueueId};
use topsched_engine::topsched_core::prelude::*;
use topsched_engine::topsched_core::topology::generators::GeneratorSpec;
use topsched_engine::topsched_core::topology::TopologySpec;
use topsched_engine::topsched_store::codec::{Codec, JsonCodec, PostcardCodec, SCHEMA_V1};
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::topsched_store::txn::{Op, TxnRequest};
use topsched_engine::topsched_store::{KvStore, MemoryStore};

pub const H100: GpuModel = GpuModel::H100Sxm;
pub const MINUTE: u64 = 60_000;
pub const HOUR: u64 = 60 * MINUTE;
/// The time the tests' clusters start at.
pub const NOW: u64 = 10 * HOUR;

pub fn at(millis: u64) -> Timestamp {
    Timestamp::from_millis(millis)
}

pub fn ms(millis: u64) -> DurationMs {
    DurationMs::from_millis(millis)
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

pub fn policy_ref() -> PolicyRef {
    PolicyRef::default()
}

// ---------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------

/// `low` (100), `normal` (200) and `high` (1 000).
pub fn classes() -> Vec<PriorityClass> {
    let class = |name: &str, value, preemptible: bool| PriorityClass {
        name: name.parse().unwrap(),
        value,
        preemptible,
        can_preempt: !preemptible,
    };
    vec![
        class("low", 100, true),
        class("normal", 200, true),
        class("high", 1_000, false),
    ]
}

pub fn tenant() -> Tenant {
    Tenant {
        id: "acme".parse().unwrap(),
        display_name: "ACME".into(),
    }
}

/// A queue of tenant `acme`, project `research`, guaranteed
/// `guaranteed` H100s and allowed `limit`, in the cohort `pool`.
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
        Some("pool".to_owned()),
    )
    .unwrap()
}

/// The spec of an HGX pod of `sus` units of `nodes_per_su` nodes of 8
/// H100s.
pub fn hgx_spec(sus: u32, nodes_per_su: u32) -> TopologySpec {
    TopologySpec::Generated {
        generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
            num_sus: sus,
            nodes_per_su,
            ..HgxSuperpodParams::default()
        }),
    }
}

/// The spec of workload `id`: `replicas` replicas of `gpus_per_replica`
/// H100s in `queue`.
#[allow(clippy::too_many_arguments)]
pub fn spec(
    id: &str,
    queue: &str,
    class: &str,
    kind: WorkloadKind,
    replicas: u32,
    gpus_per_replica: u32,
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
        SparePolicy::NONE,
        LifecyclePolicy::new(true, ms(MINUTE), Some(1), Some(64), Some(ms(4 * HOUR))).unwrap(),
        at(submitted),
    )
    .unwrap()
}

/// The pending entry of `spec` under the tests' classes and `queues`.
pub fn entry_of(spec: &Workload, queues: &[Queue]) -> PendingEntry {
    PendingEntry::from_workload(
        spec,
        &PriorityRegistry::new(classes()).unwrap(),
        &QueueRegistry::new(queues.to_vec(), vec![tenant()]).unwrap(),
        &BTreeSet::from([H100]),
    )
    .unwrap()
}

/// An allocation `alloc-<workload>` of `workload` on `gpus`, in
/// `state`.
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
        aid(&format!("alloc-{workload}")),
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

pub fn health(component: ComponentRef, state: HealthState, since: u64) -> HealthRecord {
    HealthRecord::new(
        component,
        state,
        RiskScore::new(if state == HealthState::Healthy {
            0
        } else {
            500
        })
        .unwrap(),
        vec!["test".to_owned()],
        at(since),
    )
}

/// The record of a workload that runs on its allocation since `since`.
pub fn running_record(spec: &Workload, queues: &[Queue], since: u64) -> WorkloadRecord {
    let started = entry_of(spec, queues);
    let running = RunningEntry::starting(
        &started,
        aid(&format!("alloc-{}", spec.id())),
        H100,
        started.gpus,
        0,
        ms(MINUTE),
        at(since),
    );
    WorkloadRecord {
        spec: spec.clone(),
        status: WorkloadStatus::Running { started, running },
    }
}

pub fn pending_record(spec: &Workload, queues: &[Queue]) -> WorkloadRecord {
    WorkloadRecord {
        spec: spec.clone(),
        status: WorkloadStatus::Pending(entry_of(spec, queues)),
    }
}

// ---------------------------------------------------------------------
// Writing to the store
// ---------------------------------------------------------------------

pub fn json<T: Serialize>(value: &T) -> Vec<u8> {
    JsonCodec.encode(value, SCHEMA_V1).unwrap()
}

pub fn postcard<T: Serialize>(value: &T) -> Vec<u8> {
    PostcardCodec.encode(value, SCHEMA_V1).unwrap()
}

/// One transaction of `ops`, which must go through. Returns its
/// revision.
pub fn write<S: KvStore + ?Sized>(store: &S, ops: Vec<Op>) -> Revision {
    let response = store.txn(TxnRequest::when([]).then(ops)).unwrap();
    assert!(response.succeeded);
    response.revision
}

pub fn put<T: Serialize>(key: &Key, value: &T) -> Op {
    Op::put(key.to_bytes(), json(value))
}

pub fn delete(key: &Key) -> Op {
    Op::delete(key.to_bytes())
}

/// The puts that store `allocation` and claim its GPUs, if it holds
/// any.
pub fn put_allocation(allocation: &Allocation) -> Vec<Op> {
    let mut ops = vec![put(&Key::allocation(allocation.id()), allocation)];
    if occupies(allocation.state()) {
        for gpu in allocation.gpus() {
            ops.push(put(&Key::gpu_claim(gpu), allocation.id()));
        }
    }
    ops
}

pub fn put_record(record: &WorkloadRecord) -> Op {
    put(&Key::workload(record.spec.id()), record)
}

/// Seeds `store` with what an engine needs before its first cycle: the
/// topology, the default policy, the tenant, the classes and `queues`.
pub fn seed<S: KvStore + ?Sized>(store: &S, topology: &TopologySpec, queues: &[Queue]) -> Revision {
    let policy = PolicyConfig::default();
    let mut ops = vec![
        // A topology spec is tagged by a field, which only JSON reads.
        put(&Key::topology("cluster").unwrap(), topology),
        // Postcard here and there: the mirror reads either format.
        Op::put(
            Key::policy(&policy.name, policy.version)
                .unwrap()
                .to_bytes(),
            json(&policy),
        ),
        Op::put(Key::tenant(&tenant().id).to_bytes(), postcard(&tenant())),
    ];
    for class in classes() {
        ops.push(Op::put(
            Key::priority_class(&class.name).to_bytes(),
            postcard(&class),
        ));
    }
    for queue in queues {
        ops.push(put(&Key::queue(queue.id()), queue));
    }
    write(store, ops)
}

/// A store seeded with an HGX pod and the queues `a` and `b`, each
/// guaranteed half of it and allowed all of it.
pub fn seeded(sus: u32, nodes_per_su: u32) -> (Arc<MemoryStore>, Vec<Queue>) {
    let gpus = sus * nodes_per_su * 8;
    let queues = vec![queue("a", gpus / 2, gpus), queue("b", gpus / 2, gpus)];
    let store = Arc::new(MemoryStore::default());
    seed(&*store, &hgx_spec(sus, nodes_per_su), &queues);
    (store, queues)
}

pub fn load(store: &MemoryStore) -> Mirror {
    Mirror::load(store, &policy_ref()).unwrap()
}

/// Asserts that a mirror kept current by its watch is the mirror a
/// fresh load gives, and that both are sound.
pub fn assert_same_as_fresh_load(mirror: &Mirror, store: &MemoryStore) {
    let fresh = load(store);
    assert_eq!(mirror.differences(&fresh), Vec::<String>::new());
    assert_eq!(mirror.check(), Vec::<String>::new(), "the watched mirror");
    assert_eq!(fresh.check(), Vec::<String>::new(), "the loaded mirror");
}

// ---------------------------------------------------------------------
// A driver: real cycles, committed to the store
// ---------------------------------------------------------------------

/// A small deterministic generator (xorshift64*).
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

/// What a cycle's inputs become once its output is committed in
/// memory, by [`CommitUnit::commit`]: what the mirror must show once it
/// has watched the same output being committed to the store.
pub struct Reference {
    pub snapshot: ClusterSnapshot,
    pub specs: BTreeMap<WorkloadId, Workload>,
    pub queues: QueueState,
    pub quota: QuotaLedger,
    pub history: UsageHistory,
    pub carry: CarryState,
    /// The entry each running workload started from.
    pub started: BTreeMap<WorkloadId, PendingEntry>,
}

/// What one committed cycle did to the store.
#[derive(Default, Debug)]
pub struct Committed {
    pub units: usize,
    pub transactions: usize,
    pub ops: usize,
    pub by_kind: BTreeMap<DecisionKind, usize>,
}

/// Runs cycles on a watched mirror and commits each unit of their
/// output to the store as one transaction.
pub struct Driver {
    pub store: Arc<MemoryStore>,
    pub feed: MirrorFeed,
    pub scheduler: Scheduler,
    pub now: u64,
    pub rng: Rng,
    next_id: u32,
    /// The entry each running workload started from. The mirror's
    /// records hold it too; this is the driver's own account.
    started: BTreeMap<WorkloadId, PendingEntry>,
    pub totals: Committed,
    pub events: usize,
    pub changes: Vec<MirrorChange>,
}

impl Driver {
    pub fn new(store: Arc<MemoryStore>) -> Self {
        let feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
        let mirror = feed.mirror();
        let scheduler = Scheduler::new(
            mirror.topology.clone(),
            PolicyRegistry::new(PolicySet::builtin(mirror.policy.clone())).unwrap(),
            None,
        )
        .unwrap();
        Self {
            store,
            feed,
            scheduler,
            now: NOW,
            rng: Rng(0x2048_0BE4C4),
            next_id: 0,
            started: BTreeMap::new(),
            totals: Committed::default(),
            events: 0,
            changes: Vec::new(),
        }
    }

    pub fn mirror(&self) -> &Mirror {
        self.feed.mirror()
    }

    /// Takes in what the watch delivered and records what changed.
    pub fn catch_up(&mut self) -> MirrorChange {
        let change = self.feed.poll().unwrap();
        self.events += change.events;
        self.changes.push(change.clone());
        change
    }

    /// Hands in a workload of the benchmark mix: training gangs of 8
    /// to `max_gang` GPUs, batch jobs of one to eight, inference
    /// services of two to sixteen replicas of two GPUs.
    pub fn submit_some(&mut self, count: usize, class: &str, max_gang: u32) -> Vec<WorkloadId> {
        let gangs: Vec<u32> = [8, 8, 16, 16, 32, 64, 128, 256]
            .into_iter()
            .filter(|&gang| gang <= max_gang)
            .collect();
        let mut ops = Vec::new();
        let mut ids = Vec::new();
        for _ in 0..count {
            let id = format!("w{}", self.next_id);
            self.next_id += 1;
            let queue = self.rng.pick(&["a", "b"]);
            let (kind, replicas, per_replica) = match self.rng.below(10) {
                0..=4 => (WorkloadKind::Training, self.rng.pick(&gangs), 1),
                5..=7 => (WorkloadKind::Batch, 1 + self.rng.below(8), 1),
                _ => (WorkloadKind::Inference, 2 + self.rng.below(15), 2),
            };
            let spec = spec(&id, queue, class, kind, replicas, per_replica, self.now);
            ids.push(spec.id().clone());
            ops.push(put_record(&WorkloadRecord::submitted(spec)));
        }
        write(&*self.store, ops);
        ids
    }

    /// The signals that move every allocation one step on.
    pub fn progress(&self) -> Vec<Signal> {
        let mut signals = Vec::new();
        for (id, allocation) in self.mirror().snapshot.allocations().iter() {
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

    /// The inputs of the next cycle, read from the mirror.
    pub fn inputs(&self, signals: Vec<Signal>) -> CycleInputs {
        self.mirror()
            .cycle_inputs(signals, at(self.now), Epoch::new(1), 42)
    }

    /// Runs one cycle on the mirror's inputs and commits its output to
    /// the store, one transaction per unit and one for the carried
    /// state. Returns the output and what the same commit gives in
    /// memory; the mirror has not been caught up yet.
    pub fn cycle(&mut self, signals: Vec<Signal>) -> (CycleOutput, Reference) {
        let inputs = self.inputs(signals);
        inputs
            .validate()
            .expect("the mirror's inputs are consistent");
        let output = self.scheduler.run(inputs.clone()).expect("the cycle runs");
        output.validate().unwrap();
        let reference = self.commit(inputs, &output);
        self.now += 1_000;
        (output, reference)
    }

    fn commit(&mut self, inputs: CycleInputs, output: &CycleOutput) -> Reference {
        let mut reference = Reference {
            snapshot: inputs.snapshot,
            specs: inputs.workloads,
            queues: inputs.queues,
            quota: inputs.quota,
            history: inputs.history,
            carry: inputs.carry,
            started: self.started.clone(),
        };
        let queue_ids: Vec<QueueId> = inputs
            .queue_registry
            .queues()
            .iter()
            .map(|queue| queue.id().clone())
            .collect();
        let now = at(self.now);
        let mut committed = Committed::default();

        for unit in &output.units {
            let before = reference.snapshot.clone();
            // The entries workloads wait with now, for those that start.
            let waiting: BTreeMap<WorkloadId, PendingEntry> = unit
                .queue_ops
                .iter()
                .filter_map(|op| op.workload())
                .filter_map(|id| Some((id.clone(), reference.queues.pending().get(id)?.clone())))
                .collect();

            // In memory.
            let revision = reference.snapshot.revision().checked_next().unwrap();
            reference.snapshot = unit
                .commit(
                    &reference.snapshot,
                    &mut reference.queues,
                    &mut reference.quota,
                    &mut reference.history,
                    revision,
                    now,
                )
                .unwrap_or_else(|error| panic!("unit {} did not commit: {error}", unit.seq));

            // To the store: what the unit touched, as it now is.
            let mut ops = Vec::new();
            let mut allocations = BTreeSet::new();
            let mut reservations = BTreeSet::new();
            for delta in &unit.deltas {
                match delta {
                    Delta::AddAllocation(allocation) => {
                        allocations.insert(allocation.id().clone());
                    }
                    Delta::RemoveAllocation(id) | Delta::SetAllocationState { id, .. } => {
                        allocations.insert(id.clone());
                    }
                    Delta::AddReservation(reservation) => {
                        reservations.insert(reservation.id().clone());
                    }
                    Delta::RemoveReservation(id) | Delta::SetReservationState { id, .. } => {
                        reservations.insert(id.clone());
                    }
                    Delta::Health(record) => {
                        ops.push(put(&Key::health(&record.component()), record));
                    }
                    other => panic!("a delta the driver does not know: {other:?}"),
                }
            }
            let held = |snapshot: &ClusterSnapshot, id: &AllocationId| -> BTreeSet<GpuId> {
                snapshot
                    .allocation(id)
                    .filter(|allocation| occupies(allocation.state()))
                    .map(|allocation| allocation.gpus().into_iter().collect())
                    .unwrap_or_default()
            };
            let mut freed = BTreeSet::new();
            let mut claimed = BTreeMap::new();
            for id in &allocations {
                match reference.snapshot.allocation(id) {
                    Some(allocation) => ops.push(put(&Key::allocation(id), allocation)),
                    None => ops.push(delete(&Key::allocation(id))),
                }
                let was = held(&before, id);
                let is = held(&reference.snapshot, id);
                freed.extend(was.difference(&is).copied());
                for gpu in is.difference(&was) {
                    claimed.insert(*gpu, id.clone());
                }
            }
            // A GPU one allocation gave up and another took in the
            // same unit is written once.
            for gpu in freed {
                if !claimed.contains_key(&gpu) {
                    ops.push(delete(&Key::gpu_claim(gpu)));
                }
            }
            for (gpu, id) in &claimed {
                ops.push(put(&Key::gpu_claim(*gpu), id));
            }
            for id in &reservations {
                match reference.snapshot.reservation(id) {
                    Some(reservation) => ops.push(put(&Key::reservation(id), reservation)),
                    None => ops.push(delete(&Key::reservation(id))),
                }
            }

            let mut touched: BTreeSet<WorkloadId> = unit
                .queue_ops
                .iter()
                .filter_map(|op| op.workload().cloned())
                .collect();
            let mut usage_charged = false;
            for op in &unit.queue_ops {
                match op {
                    QueueOp::Start { workload, .. } => {
                        let entry = waiting
                            .get(workload)
                            .cloned()
                            // Submitted and started in one unit.
                            .or_else(|| {
                                unit.queue_ops.iter().find_map(|op| match op {
                                    QueueOp::Submit(entry) if &entry.workload == workload => {
                                        Some(entry.clone())
                                    }
                                    _ => None,
                                })
                            })
                            .expect("a workload that starts was waiting");
                        reference.started.insert(workload.clone(), entry);
                    }
                    QueueOp::Finish { workload, .. } | QueueOp::Requeue { workload, .. } => {
                        reference.started.remove(workload);
                    }
                    QueueOp::ChargeUsage { .. } => usage_charged = true,
                    _ => {}
                }
            }
            // A workload the cycle refused before it ever waited.
            if let (DecisionKind::Rejected, Some(workload)) = (unit.kind, &unit.workload) {
                touched.insert(workload.clone());
            }
            for id in touched {
                let Some(spec) = reference.specs.get(&id).cloned() else {
                    continue;
                };
                let status = if let Some(entry) = reference.queues.pending().get(&id) {
                    WorkloadStatus::Pending(entry.clone())
                } else if let Some(running) = reference.queues.running().get(&id) {
                    WorkloadStatus::Running {
                        started: reference.started[&id].clone(),
                        running: running.clone(),
                    }
                } else {
                    reference.specs.remove(&id);
                    // Both ways of ending are used: the record is
                    // kept, marked, or deleted.
                    if self.rng.chance(50) {
                        ops.push(delete(&Key::workload(&id)));
                        continue;
                    }
                    WorkloadStatus::Ended
                };
                ops.push(put_record(&WorkloadRecord { spec, status }));
            }
            if usage_charged {
                ops.push(put(
                    &Key::meta(USAGE_KEY).unwrap(),
                    &UsageRecord::capture(&reference.history, &queue_ids),
                ));
            }

            *committed.by_kind.entry(unit.kind).or_default() += 1;
            committed.units += 1;
            if !ops.is_empty() {
                committed.ops += ops.len();
                committed.transactions += 1;
                write(&*self.store, ops);
            }
        }
        reference.carry = output.carry.clone();
        write(&*self.store, vec![put(&Key::carry(), &output.carry)]);
        committed.transactions += 1;
        committed.ops += 1;

        self.started = reference.started.clone();
        self.totals.units += committed.units;
        self.totals.transactions += committed.transactions;
        self.totals.ops += committed.ops;
        for (kind, count) in committed.by_kind {
            *self.totals.by_kind.entry(kind).or_default() += count;
        }
        reference
    }

    /// Asserts that the mirror, caught up, shows what the in-memory
    /// commit of the same output gives.
    pub fn assert_matches(&self, reference: &Reference) {
        let mirror = self.mirror();
        assert_eq!(
            mirror.snapshot.allocations(),
            reference.snapshot.allocations(),
            "allocations"
        );
        assert_eq!(
            mirror.snapshot.reservations(),
            reference.snapshot.reservations(),
            "reservations"
        );
        assert!(
            mirror
                .snapshot
                .health()
                .records()
                .eq(reference.snapshot.health().records()),
            "health"
        );
        assert_eq!(mirror.workloads, reference.specs, "specs");
        assert_eq!(mirror.queues, reference.queues, "queues");
        assert_eq!(mirror.quota, reference.quota, "quota");
        assert_eq!(mirror.carry, reference.carry, "carry");
        // The stored history leaves out the fraction of a decay step
        // the history in memory carries: the use is what is compared.
        assert_eq!(
            mirror.history.last_update(),
            reference.history.last_update(),
            "history"
        );
        for queue in mirror.queue_registry.queues() {
            let used = |history: &UsageHistory| -> Vec<(GpuModel, u64)> {
                history
                    .usage_of(queue.id())
                    .map(|(model, used)| (model.clone(), used))
                    .collect()
            };
            assert_eq!(used(&mirror.history), used(&reference.history), "history");
        }
        // The indexes follow from the parts: free GPUs agree.
        let root = mirror.topology.root();
        assert_eq!(
            mirror.snapshot.free(root, &H100),
            reference.snapshot.free(root, &H100)
        );
    }

    /// Runs a cycle, catches the mirror up and holds it against the
    /// in-memory commit.
    pub fn step(&mut self, signals: Vec<Signal>) -> CycleOutput {
        let (output, reference) = self.cycle(signals);
        self.catch_up();
        self.assert_matches(&reference);
        output
    }

    /// Fills the cluster until `target` GPUs are held, and runs
    /// everything up to Running. Whatever does not fit is withdrawn.
    pub fn fill(&mut self, target: u32, max_gang: u32) {
        let root = self.mirror().topology.root();
        let total = self.mirror().topology.gpu_count() as u32;
        loop {
            let held = total - self.mirror().snapshot.free(root, &H100);
            if held >= target {
                break;
            }
            self.submit_some(64, "normal", max_gang);
            self.catch_up();
            let signals = self.progress();
            self.step(signals);
            let waiting: Vec<WorkloadId> = self.mirror().queues.pending().keys().cloned().collect();
            if !waiting.is_empty() {
                let withdraw = waiting
                    .into_iter()
                    .map(|workload| Signal::Withdraw { workload })
                    .collect();
                self.step(withdraw);
            }
        }
        for _ in 0..4 {
            let signals = self.progress();
            self.step(signals);
        }
        assert!(self.mirror().queues.pending().is_empty());
    }

    /// Some of the workloads whose allocation is Running, at random.
    pub fn some_running(&mut self, count: usize) -> Vec<WorkloadId> {
        let mirror = self.feed.mirror();
        let mut running: Vec<WorkloadId> = mirror
            .queues
            .running()
            .iter()
            .filter(|(_, run)| {
                mirror
                    .snapshot
                    .allocation(&run.allocation)
                    .is_some_and(|found| found.state() == AllocationState::Running)
            })
            .map(|(id, _)| id.clone())
            .collect();
        for index in (1..running.len()).rev() {
            running.swap(index, self.rng.below(index as u32 + 1) as usize);
        }
        running.truncate(count);
        running
    }
}
