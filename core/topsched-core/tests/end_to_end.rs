//! End to end through the facade: a cluster, a queue and workloads go in
//! by the names of `topsched_core::prelude` and the paths of
//! `topsched_core`, and placed, committed workloads come out.
//!
//! Nothing here names a member crate directly. If these tests compile
//! and pass, a caller that depends on `topsched-core` alone can set up
//! and run a cycle.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use topsched_core::prelude::*;
use topsched_core::topology::generators;

const H100: GpuModel = GpuModel::H100Sxm;
const NOW: u64 = 60_000;

fn at(ms: u64) -> Timestamp {
    Timestamp::from_millis(ms)
}

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

fn qid(name: &str) -> QueueId {
    name.parse().unwrap()
}

/// An HGX SuperPOD of one scalable unit: 32 nodes of 8 H100s.
fn superpod() -> Arc<Topology> {
    let params = HgxSuperpodParams {
        num_sus: 1,
        ..HgxSuperpodParams::default()
    };
    Arc::new(generators::hgx_superpod::generate(&params).unwrap())
}

fn class() -> PriorityClass {
    PriorityClass {
        name: "normal".parse().unwrap(),
        value: 100,
        preemptible: true,
        can_preempt: false,
    }
}

fn tenant() -> Tenant {
    Tenant {
        id: "acme".parse().unwrap(),
        display_name: "ACME".into(),
    }
}

/// Queue `training` of tenant `acme`, guaranteed and allowed `gpus` H100s.
fn queue(gpus: u32) -> Queue {
    let quota = BTreeMap::from([(H100, gpus)]);
    Queue::new(
        qid("training"),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        1,
        Quota::new(quota.clone(), quota).unwrap(),
        vec!["normal".parse().unwrap()],
        None,
    )
    .unwrap()
}

/// A training workload of `dp` data-parallel replicas of `tp`
/// tensor-parallel GPUs each, in queue `queue`.
fn training_in(id: &str, queue: &str, tp: u32, dp: u32) -> Workload {
    let shape = ParallelismShape::new(tp, 1, dp, 1, 1).unwrap();
    Workload::new(
        wid(id),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        qid(queue),
        "normal".parse().unwrap(),
        WorkloadKind::Training,
        vec![RoleSet::new("worker", dp, tp, Some(shape), None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        at(0),
    )
    .unwrap()
}

fn training(id: &str, tp: u32, dp: u32) -> Workload {
    training_in(id, "training", tp, dp)
}

fn scheduler(topology: &Arc<Topology>) -> Scheduler {
    let policies = PolicyRegistry::new(PolicySet::builtin(PolicyConfig::default())).unwrap();
    Scheduler::new(Arc::clone(topology), policies, None).unwrap()
}

/// Everything a driver of the scheduler keeps between cycles.
struct World {
    topology: Arc<Topology>,
    snapshot: ClusterSnapshot,
    specs: BTreeMap<WorkloadId, Workload>,
    queues: QueueState,
    quota: QuotaLedger,
    history: UsageHistory,
    priorities: PriorityRegistry,
    registry: QueueRegistry,
    carry: CarryState,
    clock: ManualClock,
}

impl World {
    /// The superpod with nothing on it and a queue allowed `quota` GPUs.
    fn new(quota: u32) -> Self {
        let topology = superpod();
        let registry = QueueRegistry::new(vec![queue(quota)], vec![tenant()]).unwrap();
        let clock = ManualClock::new(at(NOW));
        Self {
            snapshot: ClusterSnapshot::empty(
                Arc::clone(&topology),
                Arc::new(IndexConfig::default()),
                Revision::new(1),
            )
            .unwrap(),
            specs: BTreeMap::new(),
            queues: QueueState::new(),
            quota: QuotaLedger::new(&registry),
            history: UsageHistory::new(&AdmissionConfig::default(), clock.now()),
            priorities: PriorityRegistry::new(vec![class()]).unwrap(),
            registry,
            carry: CarryState::default(),
            clock,
            topology,
        }
    }

    fn submit(&mut self, spec: Workload) {
        self.specs.insert(spec.id().clone(), spec);
    }

    fn inputs(&self) -> CycleInputs {
        CycleInputs {
            snapshot: self.snapshot.clone(),
            workloads: self.specs.clone(),
            queues: self.queues.clone(),
            quota: self.quota.clone(),
            history: self.history.clone(),
            priorities: self.priorities.clone(),
            queue_registry: self.registry.clone(),
            signals: Vec::new(),
            carry: self.carry.clone(),
            now: self.clock.now(),
            epoch: Epoch::new(1),
            seed: 42,
        }
    }

    /// Commits every unit of `output`, in order.
    fn commit(&mut self, output: &CycleOutput) {
        assert_eq!(output.revision_base, self.snapshot.revision());
        for unit in &output.units {
            let revision = self.snapshot.revision().checked_next().unwrap();
            self.snapshot = unit
                .commit(
                    &self.snapshot,
                    &mut self.queues,
                    &mut self.quota,
                    &mut self.history,
                    revision,
                    self.clock.now(),
                )
                .unwrap_or_else(|error| panic!("unit {} did not commit: {error}", unit.seq));
        }
        self.carry = output.carry.clone();
    }

    fn free(&self) -> u32 {
        self.snapshot.free(self.topology.root(), &H100)
    }
}

fn placed(output: &CycleOutput) -> Vec<&CommitUnit> {
    output
        .units
        .iter()
        .filter(|unit| unit.kind == DecisionKind::Placed)
        .collect()
}

/// The allocations the unit adds to the cluster.
fn allocations(unit: &CommitUnit) -> Vec<&Allocation> {
    unit.deltas
        .iter()
        .filter_map(|delta| match delta {
            Delta::AddAllocation(allocation) => Some(allocation),
            _ => None,
        })
        .collect()
}

// ---------------------------------------------------------------------
// The scenario of the crate documentation
// ---------------------------------------------------------------------

#[test]
fn the_generated_superpod_is_one_scalable_unit_of_256_h100s() {
    let topology = superpod();
    assert_eq!(topology.gpu_count(), 256);
    assert_eq!(topology.node_count(), 32);
    assert!(topology.gpus().all(|gpu| *gpu.spec.model() == H100));
    assert_eq!(topology.domains_at(TopologyLevel::Site).len(), 1);

    // The generator is reachable by spec as well as by its own module.
    let by_spec =
        generators::generate(&GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default())).unwrap();
    assert_eq!(by_spec.gpu_count(), topology.gpu_count());
    assert_eq!(by_spec.link_count(), topology.link_count());
}

#[test]
fn an_empty_snapshot_has_every_gpu_free() {
    let world = World::new(256);
    assert_eq!(world.snapshot.revision(), Revision::new(1));
    assert!(world.snapshot.allocations().is_empty());
    assert!(world.snapshot.reservations().is_empty());
    assert_eq!(world.free(), 256);
    assert!(world.snapshot.check().is_empty());
}

#[test]
fn one_cycle_places_the_64_gpu_training_workload() {
    let mut world = World::new(256);
    let workload = training("train-llm", 8, 8);
    assert_eq!(workload.total_gpus(), 64);
    assert_eq!(workload.kind(), WorkloadKind::Training);
    world.submit(workload);

    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    output.validate().unwrap();

    let placed = placed(&output);
    assert_eq!(placed.len(), 1, "units: {:?}", kinds(&output));
    let unit = placed[0];
    assert_eq!(unit.workload, Some(wid("train-llm")));

    // The unit carries one allocation of 64 distinct H100s, one per rank.
    let allocations = allocations(unit);
    assert_eq!(allocations.len(), 1);
    let allocation = allocations[0];
    assert_eq!(allocation.workload(), &wid("train-llm"));
    assert_eq!(allocation.ranks().len(), 64);
    let gpus: BTreeSet<GpuId> = allocation.rank_gpus().into_iter().collect();
    assert_eq!(gpus.len(), 64);
    for gpu in &gpus {
        let gpu = world.topology.gpu(*gpu).expect("a GPU of the topology");
        assert_eq!(*gpu.spec.model(), H100);
    }
    assert!(!allocation.state().is_terminal());

    // It also takes the workload from waiting to running.
    assert!(unit
        .queue_ops
        .iter()
        .any(|op| matches!(op, QueueOp::Start { workload, .. } if *workload == wid("train-llm"))));
}

fn kinds(output: &CycleOutput) -> Vec<DecisionKind> {
    output.units.iter().map(|unit| unit.kind).collect()
}

#[test]
fn each_tensor_parallel_group_shares_one_node() {
    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    let placed = placed(&output);
    let allocation = allocations(placed[0])[0];
    let gpus: BTreeSet<GpuId> = allocation.rank_gpus().into_iter().collect();

    // tp=8 on nodes of 8 GPUs joined by NVLink: the 64 GPUs are eight
    // whole nodes.
    let mut whole_nodes = 0;
    for node in world.topology.nodes() {
        let used = node.gpus().iter().filter(|gpu| gpus.contains(gpu)).count();
        assert!(
            used == 0 || used == node.gpus().len(),
            "node {:?} is used in part: {used} GPUs",
            node.id()
        );
        whole_nodes += usize::from(used > 0);
    }
    assert_eq!(whole_nodes, 8);
}

#[test]
fn the_decision_is_explained_by_a_record() {
    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();

    assert_eq!(output.records.len(), output.units.len());
    assert_eq!(output.revision_base, Revision::new(1));
    for (unit, record) in output.units.iter().zip(&output.records) {
        let record: &DecisionRecord = record;
        assert_eq!(record.kind, unit.kind);
        assert_eq!(record.workload, unit.workload);
        assert_eq!(record.policy_fingerprint, output.policy_fingerprint);
        record.validate().unwrap();
    }
    for (seq, unit) in (0u32..).zip(&output.units) {
        assert_eq!(unit.seq, seq);
    }
}

// ---------------------------------------------------------------------
// Committing
// ---------------------------------------------------------------------

#[test]
fn committing_the_cycle_moves_the_cluster_and_the_queues_together() {
    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    world.commit(&output);

    // The cluster.
    assert_eq!(world.free(), 256 - 64);
    assert_eq!(world.snapshot.allocations().len(), 1);
    let allocation = world.snapshot.allocations().values().next().unwrap();
    assert_eq!(allocation.workload(), &wid("train-llm"));
    assert!(world.snapshot.revision() > Revision::new(1));
    assert!(world.snapshot.check().is_empty(), "the indexes disagree");

    // The queues and the ledger.
    assert!(world.queues.pending().is_empty());
    let running: &RunningEntry = &world.queues.running()[&wid("train-llm")];
    assert_eq!(running.gpus, 64);
    assert_eq!(running.queue, qid("training"));
    assert_eq!(world.quota.in_use(&qid("training"), &H100), 64);
}

#[test]
fn a_committed_workload_is_not_placed_again() {
    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let mut scheduler = scheduler(&world.topology);
    let first = scheduler.run(world.inputs()).unwrap();
    world.commit(&first);

    world.clock.advance(DurationMs::from_millis(1_000));
    let second = scheduler.run(world.inputs()).unwrap();
    second.validate().unwrap();
    assert!(placed(&second).is_empty(), "units: {:?}", kinds(&second));
    world.commit(&second);
    assert_eq!(world.free(), 192);
    assert_eq!(world.quota.in_use(&qid("training"), &H100), 64);
    assert!(second.carry.cycle_counter > first.carry.cycle_counter);
}

#[test]
fn a_unit_commits_whole_or_not_at_all() {
    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    let unit = placed(&output)[0];

    // A revision that is not above the snapshot's is refused, and
    // nothing has changed.
    let queues_before = world.queues.clone();
    let quota_before = world.quota.clone();
    let stale = world.snapshot.revision();
    let refused = unit.commit(
        &world.snapshot,
        &mut world.queues,
        &mut world.quota,
        &mut world.history,
        stale,
        at(NOW),
    );
    assert!(matches!(refused, Err(CycleError::Delta(_))), "{refused:?}");
    assert_eq!(world.queues, queues_before);
    assert_eq!(world.quota, quota_before);
    assert_eq!(world.free(), 256);
}

#[test]
fn queue_ops_apply_through_the_prelude_function() {
    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();

    // Nothing to do is done.
    apply_queue_ops(
        &mut world.queues,
        &mut world.quota,
        &mut world.history,
        &[],
        at(NOW),
    )
    .unwrap();
    assert!(world.queues.pending().is_empty());

    // The queue operations of the whole cycle, without its deltas.
    let ops: Vec<QueueOp> = output
        .units
        .iter()
        .flat_map(|unit| unit.queue_ops.iter().cloned())
        .collect();
    apply_queue_ops(
        &mut world.queues,
        &mut world.quota,
        &mut world.history,
        &ops,
        at(NOW),
    )
    .unwrap();
    assert!(world.queues.running().contains_key(&wid("train-llm")));

    // Applying them a second time is refused and undone.
    let before = world.queues.clone();
    let again = apply_queue_ops(
        &mut world.queues,
        &mut world.quota,
        &mut world.history,
        &ops,
        at(NOW),
    );
    assert!(
        matches!(again, Err(CycleError::InconsistentInputs(_))),
        "{again:?}"
    );
    assert_eq!(world.queues, before);
}

#[test]
fn the_deltas_of_a_unit_apply_as_one_batch() {
    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    let unit = placed(&output)[0];

    let batch = DeltaBatch {
        revision: Revision::new(2),
        deltas: unit.deltas.clone(),
    };
    let next = world.snapshot.apply(&batch).unwrap();
    assert_eq!(next.revision(), Revision::new(2));
    assert_eq!(next.free(world.topology.root(), &H100), 192);
    // The snapshot it came from is untouched.
    assert_eq!(world.free(), 256);

    // The same GPUs cannot be taken twice.
    let twice: Result<ClusterSnapshot, DeltaError> = next.apply(&DeltaBatch {
        revision: Revision::new(3),
        deltas: unit.deltas.clone(),
    });
    assert!(twice.is_err());
}

// ---------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------

#[test]
fn the_same_inputs_give_the_same_output() {
    let mut world = World::new(256);
    for id in ["a", "b", "c"] {
        world.submit(training(id, 8, 4));
    }
    let first = scheduler(&world.topology).run(world.inputs()).unwrap();
    let second = scheduler(&world.topology).run(world.inputs()).unwrap();
    // The metrics count work, not time, so the whole output is equal.
    assert_eq!(first, second);

    // A scheduler that has run before gives the same answer too.
    let mut used = scheduler(&world.topology);
    let _ = used.run(world.inputs()).unwrap();
    assert_eq!(used.run(world.inputs()).unwrap(), first);
}

#[test]
fn the_output_names_the_policy_it_ran_under() {
    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let scheduler = &mut scheduler(&world.topology);
    let fingerprint = scheduler.policies().active().fingerprint();
    let output = scheduler.run(world.inputs()).unwrap();
    assert_eq!(output.policy_fingerprint, fingerprint);

    // Another policy has another fingerprint; the same one, the same.
    let same = PolicySet::builtin(PolicyConfig::default());
    assert_eq!(same.fingerprint(), fingerprint);
    let other = PolicySet::builtin(PolicyConfig {
        version: 2,
        preemption_enabled: false,
        ..PolicyConfig::default()
    });
    assert_ne!(other.fingerprint(), fingerprint);
}

// ---------------------------------------------------------------------
// More than one workload, and workloads that do not fit
// ---------------------------------------------------------------------

#[test]
fn four_workloads_fill_the_cluster_without_sharing_a_gpu() {
    let mut world = World::new(256);
    for id in ["a", "b", "c", "d"] {
        world.submit(training(id, 8, 8));
    }
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    output.validate().unwrap();

    let placed = placed(&output);
    let who: BTreeSet<WorkloadId> = placed
        .iter()
        .map(|unit| unit.workload.clone().unwrap())
        .collect();
    assert_eq!(who, ["a", "b", "c", "d"].map(wid).into_iter().collect());

    let mut taken = BTreeSet::new();
    for unit in &placed {
        for allocation in allocations(unit) {
            for gpu in allocation.gpus() {
                assert!(taken.insert(gpu), "{gpu:?} was given out twice");
            }
        }
    }
    assert_eq!(taken.len(), 256);

    world.commit(&output);
    assert_eq!(world.free(), 0);
    assert_eq!(world.queues.running().len(), 4);
    assert_eq!(world.quota.in_use(&qid("training"), &H100), 256);
    assert!(world.snapshot.check().is_empty());
}

#[test]
fn a_workload_that_finds_the_cluster_full_waits_with_a_reason() {
    let mut world = World::new(256);
    for id in ["a", "b", "c", "d"] {
        world.submit(training(id, 8, 8));
    }
    let mut scheduler = scheduler(&world.topology);
    let output = scheduler.run(world.inputs()).unwrap();
    world.commit(&output);

    world.submit(training("late", 8, 8));
    world.clock.advance(DurationMs::from_millis(1_000));
    let output = scheduler.run(world.inputs()).unwrap();
    output.validate().unwrap();
    assert!(placed(&output).is_empty(), "units: {:?}", kinds(&output));

    let about_late: Vec<&DecisionRecord> = output
        .records
        .iter()
        .filter(|record| record.workload == Some(wid("late")))
        .collect();
    assert!(
        !about_late.is_empty(),
        "nothing was decided about the workload"
    );
    assert!(
        about_late
            .iter()
            .any(|record| record.primary_reason().is_some()),
        "no decision about the waiting workload carries a reason"
    );

    world.commit(&output);
    assert_eq!(world.free(), 0);
    assert!(!world.queues.running().contains_key(&wid("late")));
}

#[test]
fn quota_holds_a_queue_to_its_limit() {
    // 256 GPUs are free, but the queue may hold 64.
    let mut world = World::new(64);
    world.submit(training("first", 8, 8));
    world.submit(training("second", 8, 8));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    output.validate().unwrap();
    assert_eq!(placed(&output).len(), 1, "units: {:?}", kinds(&output));

    world.commit(&output);
    assert_eq!(world.free(), 192);
    assert_eq!(world.queues.running().len(), 1);
    assert_eq!(world.quota.in_use(&qid("training"), &H100), 64);
    assert!(world.quota.within_limit(&qid("training"), &H100, 0));
    assert!(!world.quota.within_limit(&qid("training"), &H100, 1));
}

#[test]
fn a_workload_larger_than_the_cluster_is_never_placed() {
    let mut world = World::new(1_024);
    world.submit(training("huge", 8, 64));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    output.validate().unwrap();
    assert!(placed(&output).is_empty(), "units: {:?}", kinds(&output));
    world.commit(&output);
    assert_eq!(world.free(), 256);
    assert!(world.snapshot.allocations().is_empty());
}

#[test]
fn a_workload_for_an_unknown_queue_is_a_decision_not_an_error() {
    let mut world = World::new(256);
    world.submit(training_in("stray", "nowhere", 8, 1));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    output.validate().unwrap();
    assert!(placed(&output).is_empty(), "units: {:?}", kinds(&output));
    assert!(output
        .units
        .iter()
        .any(|unit| unit.workload == Some(wid("stray")) && unit.kind == DecisionKind::Rejected));
    world.commit(&output);
    assert_eq!(world.free(), 256);
}

#[test]
fn a_cycle_with_nothing_to_do_decides_nothing() {
    let world = World::new(256);
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    output.validate().unwrap();
    assert!(output.units.is_empty(), "units: {:?}", kinds(&output));
    assert!(output.records.is_empty());
}

// ---------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------

#[test]
fn a_snapshot_of_another_topology_is_refused() {
    let world = World::new(256);
    let smaller = Arc::new(
        generators::hgx_superpod::generate(&HgxSuperpodParams {
            nodes_per_su: 4,
            ..HgxSuperpodParams::default()
        })
        .unwrap(),
    );
    let refused = scheduler(&smaller).run(world.inputs());
    assert!(
        matches!(refused, Err(CycleError::InconsistentInputs(_))),
        "{refused:?}"
    );
}

#[test]
fn each_layer_reports_through_its_own_error_type() {
    let shape: Result<ParallelismShape, ModelError> = ParallelismShape::new(0, 1, 1, 1, 1);
    assert!(shape.is_err());

    let topology: Result<Topology, TopologyError> =
        generators::hgx_superpod::generate(&HgxSuperpodParams {
            num_sus: 0,
            ..HgxSuperpodParams::default()
        });
    assert!(matches!(topology, Err(TopologyError::InvalidParams { .. })));
    assert!(matches!(
        TopologyBuilder::new().build(),
        Err(TopologyError::Invalid(_))
    ));

    let index: Result<(), IndexError> = IndexConfig {
        admissible_share_bp: 10_001,
        ..IndexConfig::default()
    }
    .validate();
    assert!(matches!(index, Err(IndexError::Model(_))));

    let perf: Result<PerfContext, PerfError> = PerfContext::new(&superpod(), PerfParams::default());
    assert!(perf.is_ok());

    let placement: Result<(), PlacementError> = PlacementConfig {
        cross_domain_share_bp: 10_001,
        ..PlacementConfig::default()
    }
    .validate();
    assert!(matches!(placement, Err(PlacementError::InvalidRequest(_))));

    let admission: Result<(), AdmissionError> = AdmissionConfig {
        half_life: DurationMs::ZERO,
        ..AdmissionConfig::default()
    }
    .validate();
    assert!(matches!(admission, Err(AdmissionError::Model(_))));

    let cycle: Result<(), CycleError> = PolicyConfig {
        name: String::new(),
        ..PolicyConfig::default()
    }
    .validate();
    assert!(cycle.is_err());
}

// ---------------------------------------------------------------------
// The paths of the facade
// ---------------------------------------------------------------------

#[test]
fn the_prelude_and_the_module_paths_name_the_same_types() {
    // Each line compiles only if both sides are one type.
    let _: topsched_core::model::ids::WorkloadId = wid("w");
    let _: topsched_core::model::workload::Workload = training("w", 8, 1);
    let _: Arc<topsched_core::topology::Topology> = superpod();
    let _: topsched_core::topology::generators::HgxSuperpodParams = HgxSuperpodParams::default();
    let _: topsched_core::index::IndexConfig = IndexConfig::default();
    let _: topsched_core::perfmodel::PerfParams = PerfParams::default();
    let _: topsched_core::placement::PlacementConfig = PlacementConfig::default();
    let _: topsched_core::placement::Weights = Weights::default();
    let _: topsched_core::placement::search::budget::Budget = Budget::default();
    let _: topsched_core::admission::AdmissionConfig = AdmissionConfig::default();
    let _: topsched_core::admission::queue::QueueState = QueueState::new();
    let _: topsched_core::cycle::PolicyConfig = PolicyConfig::default();
    let _: topsched_core::cycle::inputs::CarryState = CarryState::default();
    let _: topsched_core::cycle::decisions::DecisionKind = DecisionKind::Placed;
    let _: topsched_core::cycle::clock::FixedClock = FixedClock(at(1));

    // The members re-export the layers below them; through the facade
    // those are the same crates, not copies.
    let _: topsched_core::cycle::topsched_model::ids::WorkloadId = wid("w");
    let _: topsched_core::placement::topsched_index::IndexConfig = IndexConfig::default();
}

#[test]
fn what_the_prelude_leaves_out_is_reachable_by_path() {
    use topsched_core::admission::OrderingPolicy;
    use topsched_core::cycle::ExplainIndex;
    use topsched_core::model::health::Placeability;
    use topsched_core::placement::plan_workload;

    assert_eq!(
        AdmissionConfig::default().default_policy,
        OrderingPolicy::Fifo
    );
    assert_eq!(HealthState::ALL.len(), 6);
    let _ = Placeability::Avoid;
    let _ = plan_workload;

    let mut world = World::new(256);
    world.submit(training("train-llm", 8, 8));
    let output = scheduler(&world.topology).run(world.inputs()).unwrap();
    let mut explain = ExplainIndex::new();
    explain.ingest(&output.records);
    let why = explain
        .why(&wid("train-llm"))
        .expect("a record of the placement");
    assert_eq!(why.kind, DecisionKind::Placed);
}

#[test]
fn the_clocks_only_hand_back_what_they_were_given() {
    fn read(clock: &dyn Clock) -> Timestamp {
        clock.now()
    }
    let fixed = FixedClock(at(5));
    assert_eq!(read(&fixed), at(5));
    assert_eq!(read(&fixed), at(5));

    let manual = ManualClock::new(at(5));
    assert_eq!(read(&manual), at(5));
    assert_eq!(manual.advance(DurationMs::from_millis(10)), at(15));
    assert_eq!(read(&manual), at(15));
    manual.set(at(100));
    assert_eq!(read(&manual), at(100));
}

#[test]
fn the_model_vocabulary_is_usable_from_the_prelude() {
    assert_eq!(TopologyLevel::ALL.len(), 8);
    assert_eq!(ReasonCode::ALL.len(), 15);
    assert_eq!(AllocationState::ALL.len(), 7);
    assert_eq!(ReservationState::ALL.len(), 4);
    assert_eq!(ParallelDim::ALL.len(), 5);
    assert_eq!(Attempt::ZERO.checked_next(), Some(Attempt::new(1)));

    let mut trail = ReasonTrail::new();
    trail.push(Reason::new(ReasonCode::ALL[0]).with_detail("why"));
    assert_eq!(trail.len(), 1);

    let shape = ParallelismShape::new(8, 1, 8, 1, 1).unwrap();
    assert_eq!(shape.world_size(), 64);
    assert_eq!(shape.degree(ParallelDim::Data), 8);
    let comm = CommProfile::default_for(&shape);
    assert!(comm.get(ParallelDim::Data).is_some());

    let topology = superpod();
    let spec: &GpuSpec = &topology.gpus().next().unwrap().spec;
    assert!(GpuSelector::Model(H100).matches(spec));
    assert!(GpuSlice::Whole.is_whole());
}

#[test]
fn version_and_members_are_what_a_caller_reports() {
    assert_eq!(topsched_core::VERSION, env!("CARGO_PKG_VERSION"));
    assert_eq!(topsched_core::MEMBER_CRATES.len(), 7);
    assert_eq!(topsched_core::MEMBER_CRATES[0], "topsched-model");
    assert_eq!(topsched_core::MEMBER_CRATES[6], "topsched-cycle");
}
