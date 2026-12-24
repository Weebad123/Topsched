//! Changing the GPUs of a live allocation: a failed GPU replaced, and
//! the replicas of an inference workload scaled.

mod common;

use std::sync::Arc;

use common::{
    alloc_id, at, hgx, ms, qid, queue, spec_with, wid, Parts, World, H100, HOUR, MINUTE, NOW,
};
use topsched_admission::{QueueState, QuotaLedger, RunningEntry, UsageHistory};
use topsched_cycle::decisions::{CommitUnit, DecisionKind, Notice, QueueOp};
use topsched_cycle::inputs::{CarryState, Signal};
use topsched_cycle::lifecycle::apply_signal;
use topsched_cycle::resize::{scale_replicas, spare_swap, ResizeScratch, WARN_RESIZE_REFUSED};
use topsched_cycle::{PolicyRegistry, PolicySet, Scheduler};
use topsched_index::{ClusterSnapshot, Delta, DeltaBatch};
use topsched_model::allocation::{Allocation, AllocationState, PartitionClaim, RankAssignment};
use topsched_model::constraints::SparePolicy;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_model::ids::{Attempt, Epoch, GpuId};
use topsched_model::reasons::ReasonCode;
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::{LifecyclePolicy, Workload, WorkloadKind};
use topsched_placement::{Budget, PlacementConfig, ReplicaPlacer, Weights};

fn gpu(id: u32) -> GpuId {
    GpuId::new(id)
}

fn gpus(ids: &[u32]) -> Vec<GpuId> {
    ids.iter().copied().map(GpuId::new).collect()
}

/// Adds a workload of queue `a` that runs on `ranks`, with `spares`,
/// to `parts`. With `partitioned`, its rank GPUs are claimed as NVLink
/// partitions.
fn holding(
    parts: &mut Parts,
    id: &str,
    ranks: &[u32],
    spares: &[u32],
    state: AllocationState,
    partitioned: bool,
) {
    let entry = parts.add_spec(id, "a", "normal", ranks.len() as u32);
    let running = RunningEntry::starting(
        &entry,
        alloc_id(id),
        H100,
        (ranks.len() + spares.len()) as u32,
        0,
        ms(5 * MINUTE),
        at(parts.now - HOUR),
    );
    let assignments = (0u32..)
        .zip(ranks)
        .map(|(rank, &on)| RankAssignment {
            rank,
            role: "worker".into(),
            gpu: gpu(on),
            nic: None,
        })
        .collect();
    let mut partitions = Vec::new();
    if partitioned {
        let mut by_domain = std::collections::BTreeMap::<_, Vec<GpuId>>::new();
        for &on in ranks {
            let domain = parts
                .topology
                .gpu_ancestor(gpu(on), TopologyLevel::NvlinkDomain)
                .unwrap();
            by_domain.entry(domain).or_default().push(gpu(on));
        }
        for (domain, held) in by_domain {
            partitions.push(PartitionClaim::new(domain, held).unwrap());
        }
    }
    parts.allocations.push(
        Allocation::new(
            alloc_id(id),
            wid(id),
            Attempt::ZERO,
            Epoch::ZERO,
            assignments,
            partitions,
            None,
            Vec::new(),
            gpus(spares),
            state,
        )
        .unwrap(),
    );
    parts.running.push((entry, running));
}

/// A working copy and a driver's copy of one cluster, as in the
/// lifecycle tests: units change the first when they are made and the
/// second when they are committed, and the two must agree.
struct Bed {
    working: ClusterSnapshot,
    carry: CarryState,
    queues: QueueState,
    quota: QuotaLedger,
    history: UsageHistory,
    specs: std::collections::BTreeMap<topsched_model::ids::WorkloadId, Workload>,
    scratch: ResizeScratch,
    policy: PolicySet,
    now: u64,
    committed: ClusterSnapshot,
}

impl Bed {
    fn of(parts: &Parts) -> Self {
        let inputs = parts.build();
        inputs.validate().unwrap();
        Self {
            scratch: ResizeScratch::new(&parts.topology),
            working: inputs.snapshot.clone(),
            carry: inputs.carry,
            queues: inputs.queues,
            quota: inputs.quota,
            history: inputs.history,
            specs: inputs.workloads,
            policy: PolicySet::default(),
            now: parts.now,
            committed: inputs.snapshot,
        }
    }

    fn take(&mut self, unit: &CommitUnit) {
        // Commit on the driver's side: cluster and queues together.
        let revision = self.committed.revision().checked_next().unwrap();
        self.committed = unit
            .commit(
                &self.committed,
                &mut self.queues,
                &mut self.quota,
                &mut self.history,
                revision,
                at(self.now),
            )
            .unwrap_or_else(|error| panic!("{:?} did not commit: {error}", unit.kind));
        assert!(self.committed.allocations() == self.working.allocations());
        assert!(self.working.check().is_empty());
        assert!(self.committed.check().is_empty());
    }

    fn swap(&mut self, workload: &str, failed: u32) -> CommitUnit {
        let unit = spare_swap(
            &mut self.working,
            &self.scratch,
            &mut self.carry,
            &self.queues,
            &alloc_id(workload),
            gpu(failed),
            &self.specs[&wid(workload)],
            at(self.now),
            &self.policy,
        );
        assert_eq!(unit.seq, 0);
        self.take(&unit);
        unit
    }

    fn lifecycle(&mut self, signal: Signal) -> CommitUnit {
        let unit = apply_signal(
            &mut self.working,
            &mut self.carry,
            &self.queues,
            &signal,
            at(self.now),
            &self.policy,
        )
        .expect("a unit");
        self.take(&unit);
        unit
    }

    fn allocation(&self, workload: &str) -> &Allocation {
        self.working.allocation(&alloc_id(workload)).unwrap()
    }
}

/// The unit replaced the allocation: out with the old, in with the new,
/// under the same ID.
fn assert_replaced(unit: &CommitUnit, workload: &str) -> Allocation {
    assert_eq!(unit.deltas.len(), 2, "{:?}", unit.deltas);
    assert_eq!(unit.deltas[0], Delta::RemoveAllocation(alloc_id(workload)));
    let Delta::AddAllocation(new) = &unit.deltas[1] else {
        panic!("{:?}", unit.deltas[1]);
    };
    assert_eq!(new.id(), &alloc_id(workload));
    new.clone()
}

fn rebind(unit: &CommitUnit) -> (Vec<GpuId>, Vec<GpuId>) {
    unit.notices
        .iter()
        .find_map(|notice| match notice {
            Notice::RebindRequired { added, removed, .. } => Some((added.clone(), removed.clone())),
            _ => None,
        })
        .expect("a rebind notice")
}

fn assert_refused(unit: &CommitUnit, needle: &str) {
    assert_eq!(unit.kind, DecisionKind::Rejected);
    assert!(unit.deltas.is_empty() && unit.queue_ops.is_empty());
    let [Notice::Warning { code, detail }] = unit.notices.as_slice() else {
        panic!("{:?}", unit.notices);
    };
    assert_eq!(code, WARN_RESIZE_REFUSED);
    assert!(detail.contains(needle), "{detail}");
}

// ---------------------------------------------------------------------
// spare_swap
// ---------------------------------------------------------------------

#[test]
fn the_layout_the_tests_rely_on() {
    // Eight GPUs to a node, a node to an NVLink domain, IDs in order.
    let topology = hgx(2, 2);
    let domain = |id: u32| topology.gpu_ancestor(gpu(id), TopologyLevel::NvlinkDomain);
    assert_eq!(topology.gpu_count(), 32);
    assert_eq!(domain(0), domain(7));
    assert_ne!(domain(7), domain(8));
    assert_eq!(domain(8), domain(15));
}

#[test]
fn a_spare_is_chosen_by_position_then_by_nvlink_domain_then_by_id() {
    let mut parts = Parts::empty();
    // Ranks on node 0; spares at position 4 of node 1, position 5 of
    // node 0 and position 2 of node 1.
    holding(
        &mut parts,
        "w",
        &[0, 1, 2, 3],
        &[12, 5, 10],
        AllocationState::Running,
        false,
    );
    let mut bed = Bed::of(&parts);
    assert_eq!(bed.quota.in_use(&qid("a"), &H100), 7);

    // GPU 2 fails: the spare at position 2 takes over, though it is on
    // another node and a spare on the same node is there.
    let unit = bed.swap("w", 2);
    assert_eq!(unit.kind, DecisionKind::SpareSwapped);
    assert_eq!(unit.workload, Some(wid("w")));
    let new = assert_replaced(&unit, "w");
    assert_eq!(new.rank_gpus(), gpus(&[0, 1, 10, 3]));
    assert_eq!(new.spares(), gpus(&[5, 12]));
    assert_eq!(new.state(), AllocationState::Running);
    assert_eq!(rebind(&unit), (gpus(&[10]), gpus(&[2])));
    // The failed GPU is given up, and the queue holds one fewer.
    assert_eq!(
        unit.queue_ops,
        vec![
            QueueOp::ReleaseQuota {
                queue: qid("a"),
                model: H100,
                gpus: 1
            },
            // The workload's entry says what it holds now.
            QueueOp::Resize {
                workload: wid("w"),
                gpus: 6
            }
        ]
    );
    assert!(bed.working.occupancy(gpu(2)).is_free());
    assert_eq!(bed.quota.in_use(&qid("a"), &H100), 6);

    // GPU 1 fails: no spare at position 1, so the one in the same
    // NVLink domain, though the other has... a higher ID anyway.
    let unit = bed.swap("w", 1);
    assert_eq!(
        assert_replaced(&unit, "w").rank_gpus(),
        gpus(&[0, 5, 10, 3])
    );
    assert_eq!(bed.allocation("w").spares(), gpus(&[12]));

    // GPU 0 fails: the last spare, wherever it is.
    let unit = bed.swap("w", 0);
    assert_eq!(
        assert_replaced(&unit, "w").rank_gpus(),
        gpus(&[12, 5, 10, 3])
    );
    assert!(bed.allocation("w").spares().is_empty());
    assert_eq!(bed.quota.in_use(&qid("a"), &H100), 4);
    // Every rank kept its number and its role.
    for (index, rank) in bed.allocation("w").ranks().iter().enumerate() {
        assert_eq!(rank.rank as usize, index);
        assert_eq!(rank.role, "worker");
    }
}

#[test]
fn a_rank_of_a_tensor_group_is_not_given_a_spare_in_another_nvlink_domain() {
    use topsched_model::constraints::{Constraints, GpuSelector, Preferences};
    use topsched_model::shape::ParallelismShape;
    use topsched_model::workload::RoleSet;

    let mut parts = Parts::empty();
    // Four ranks on node 0, with a spare at position 2 of node 1 and a
    // spare at position 5 of node 0 — as in the test above, where the
    // one on node 1 is taken first.
    holding(
        &mut parts,
        "w",
        &[0, 1, 2, 3],
        &[10, 5],
        AllocationState::Running,
        false,
    );
    // But here the four are one tensor-parallel group.
    let shape = ParallelismShape::new(4, 1, 1, 1, 1).unwrap();
    let grouped = Workload::new(
        wid("w"),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        qid("a"),
        "normal".parse().unwrap(),
        WorkloadKind::Batch,
        vec![RoleSet::new("worker", 1, 4, Some(shape), None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::new(true, ms(0), None, None, None).unwrap(),
        at(0),
    )
    .unwrap();
    parts.specs.insert(wid("w"), grouped);
    let mut bed = Bed::of(&parts);

    // GPU 2 fails: the spare at its position is in another NVLink
    // domain and is passed over; the one on its own node takes over.
    let unit = bed.swap("w", 2);
    assert_eq!(unit.kind, DecisionKind::SpareSwapped);
    assert_eq!(assert_replaced(&unit, "w").rank_gpus(), gpus(&[0, 1, 5, 3]));
    assert_eq!(bed.allocation("w").spares(), gpus(&[10]));

    // GPU 1 fails: the only spare left is in the other domain. It is
    // kept, and a free GPU of the group's own domain takes over: the
    // lowest, which is GPU 2 — given up above, and never marked as
    // out of service here.
    let unit = bed.swap("w", 1);
    assert_eq!(unit.kind, DecisionKind::SpareSwapped);
    assert_eq!(assert_replaced(&unit, "w").rank_gpus(), gpus(&[0, 2, 5, 3]));
    assert_eq!(bed.allocation("w").spares(), gpus(&[10]));
    // The group is in one domain still.
    let topology = bed.working.topology().clone();
    let domains: std::collections::BTreeSet<_> = bed
        .allocation("w")
        .rank_gpus()
        .into_iter()
        .map(|gpu| topology.gpu_ancestor(gpu, TopologyLevel::NvlinkDomain))
        .collect();
    assert_eq!(domains.len(), 1);
}

#[test]
fn the_nvlink_domain_decides_between_spares_at_other_positions() {
    let mut parts = Parts::empty();
    // Neither spare is at position 1; GPU 9 has the lower ID and GPU 14
    // is... both on node 1. One on node 0 beats them.
    holding(
        &mut parts,
        "w",
        &[0, 1],
        &[9, 14, 6],
        AllocationState::Bound,
        false,
    );
    let mut bed = Bed::of(&parts);
    let unit = bed.swap("w", 0);
    // No spare at position 0: GPU 6 shares the failed GPU's domain.
    assert_eq!(assert_replaced(&unit, "w").rank_gpus(), gpus(&[6, 1]));
    assert_eq!(bed.allocation("w").state(), AllocationState::Bound);
    // GPU 1 fails: GPU 9 is at position 1.
    let unit = bed.swap("w", 1);
    assert_eq!(assert_replaced(&unit, "w").rank_gpus(), gpus(&[6, 9]));
}

#[test]
fn a_spare_that_is_itself_out_of_service_is_passed_over() {
    let mut parts = Parts::empty();
    holding(
        &mut parts,
        "w",
        &[0, 1],
        &[8, 16],
        AllocationState::Running,
        false,
    );
    let mut bed = Bed::of(&parts);
    // GPU 8 would be first by position; it is quarantined.
    let sick = HealthRecord::new(
        ComponentRef::Gpu(gpu(8)),
        HealthState::Quarantined,
        RiskScore::new(0).unwrap(),
        vec!["xid 79".into()],
        at(NOW),
    );
    let batch = DeltaBatch {
        revision: bed.working.revision().checked_next().unwrap(),
        deltas: vec![Delta::Health(sick)],
    };
    bed.working = bed.working.apply(&batch).unwrap();
    bed.committed = bed.working.clone();
    let unit = bed.swap("w", 0);
    assert_eq!(assert_replaced(&unit, "w").rank_gpus(), gpus(&[16, 1]));
    assert_eq!(bed.allocation("w").spares(), gpus(&[8]));
}

#[test]
fn without_a_spare_a_free_gpu_of_the_same_nvlink_domain_takes_over() {
    let mut parts = Parts::empty();
    holding(
        &mut parts,
        "w",
        &[0, 1, 2, 3],
        &[],
        AllocationState::Running,
        true,
    );
    holding(
        &mut parts,
        "other",
        &[4, 5],
        &[],
        AllocationState::Running,
        false,
    );
    let mut bed = Bed::of(&parts);
    let before = bed.quota.in_use(&qid("a"), &H100);

    let unit = bed.swap("w", 2);
    assert_eq!(unit.kind, DecisionKind::SpareSwapped);
    let new = assert_replaced(&unit, "w");
    // GPUs 4 and 5 are taken; 6 is the first that is free.
    assert_eq!(new.rank_gpus(), gpus(&[0, 1, 6, 3]));
    assert_eq!(rebind(&unit), (gpus(&[6]), gpus(&[2])));
    // One GPU for another of the same model: the queue holds as many.
    assert!(unit.queue_ops.is_empty());
    assert_eq!(bed.quota.in_use(&qid("a"), &H100), before);
    // The partition follows the rank.
    assert_eq!(new.partitions().len(), 1);
    assert_eq!(new.partitions()[0].gpus(), gpus(&[0, 1, 3, 6]));
    assert!(bed.working.occupancy(gpu(2)).is_free());
    assert!(!bed.working.occupancy(gpu(6)).is_free());
}

#[test]
fn without_any_replacement_a_running_workload_checkpoints_and_is_requeued() {
    let mut parts = Parts::empty();
    holding(
        &mut parts,
        "w",
        &[0, 1, 2, 3],
        &[],
        AllocationState::Running,
        false,
    );
    holding(
        &mut parts,
        "other",
        &[4, 5, 6, 7],
        &[],
        AllocationState::Running,
        false,
    );
    let mut bed = Bed::of(&parts);
    let before = bed.working.allocations().clone();

    let unit = bed.swap("w", 2);
    assert_eq!(unit.kind, DecisionKind::SpareSwapped);
    assert!(unit.deltas.is_empty() && unit.queue_ops.is_empty());
    // The grace is the workload's own: none, in these specs.
    let [Notice::CheckpointRequested {
        workload,
        deadline,
        reason,
    }] = unit.notices.as_slice()
    else {
        panic!("{:?}", unit.notices);
    };
    assert_eq!(workload, &wid("w"));
    assert_eq!(*deadline, at(NOW));
    assert_eq!(reason.code, ReasonCode::HealthExcluded);
    assert_eq!(bed.working.allocations(), &before);
    assert!(bed.carry.requeue_on_release.contains(&wid("w")));
    assert_eq!(bed.carry.stop_deadlines[&wid("w")], at(NOW));

    // Its next JobFinished ends in a requeue, not a finish.
    bed.lifecycle(Signal::JobFinished { workload: wid("w") });
    let unit = bed.lifecycle(Signal::ReleaseConfirmed {
        allocation: alloc_id("w"),
    });
    assert!(
        matches!(unit.queue_ops[0], QueueOp::Requeue { .. }),
        "{:?}",
        unit.queue_ops
    );
    assert!(bed.queues.pending().contains_key(&wid("w")));
    assert!(bed.carry.requeue_on_release.is_empty());
    assert!(bed.carry.stop_deadlines.is_empty());
}

#[test]
fn so_does_its_checkpoint_acknowledgement() {
    let mut parts = Parts::empty();
    holding(
        &mut parts,
        "w",
        &[0, 1, 2, 3],
        &[],
        AllocationState::Running,
        false,
    );
    holding(
        &mut parts,
        "other",
        &[4, 5, 6, 7],
        &[],
        AllocationState::Running,
        false,
    );
    let mut bed = Bed::of(&parts);
    bed.swap("w", 0);
    let unit = bed.lifecycle(Signal::CheckpointAck { workload: wid("w") });
    assert_eq!(bed.allocation("w").state(), AllocationState::Releasing);
    assert!(matches!(unit.notices[0], Notice::ReleaseRequested { .. }));
    let unit = bed.lifecycle(Signal::ReleaseConfirmed {
        allocation: alloc_id("w"),
    });
    assert!(matches!(unit.queue_ops[0], QueueOp::Requeue { .. }));
    assert!(bed.queues.pending().contains_key(&wid("w")));
}

#[test]
fn without_any_replacement_a_workload_that_has_not_started_is_rolled_back() {
    for state in [
        AllocationState::Committed,
        AllocationState::FabricReady,
        AllocationState::Bound,
    ] {
        let mut parts = Parts::empty();
        holding(&mut parts, "w", &[0, 1, 2, 3], &[], state, false);
        holding(
            &mut parts,
            "other",
            &[4, 5, 6, 7],
            &[],
            AllocationState::Running,
            false,
        );
        let mut bed = Bed::of(&parts);
        let unit = bed.swap("w", 3);
        assert_eq!(unit.kind, DecisionKind::RolledBack);
        assert_eq!(
            unit.deltas,
            vec![Delta::SetAllocationState {
                id: alloc_id("w"),
                state: AllocationState::RolledBack
            }]
        );
        assert!(matches!(
            unit.queue_ops[0],
            QueueOp::ReleaseQuota { gpus: 4, .. }
        ));
        assert!(matches!(unit.queue_ops[1], QueueOp::Requeue { .. }));
        assert!(matches!(unit.queue_ops[2], QueueOp::RecordAttempt { .. }));
        assert!(bed.queues.pending().contains_key(&wid("w")));
        assert!(bed.carry.requeue_on_release.is_empty());
    }
}

#[test]
fn a_failed_spare_is_dropped() {
    let mut parts = Parts::empty();
    holding(
        &mut parts,
        "w",
        &[0, 1],
        &[2, 3],
        AllocationState::Running,
        false,
    );
    let mut bed = Bed::of(&parts);
    let unit = bed.swap("w", 3);
    assert_eq!(unit.kind, DecisionKind::SpareSwapped);
    let new = assert_replaced(&unit, "w");
    assert_eq!(new.rank_gpus(), gpus(&[0, 1]));
    assert_eq!(new.spares(), gpus(&[2]));
    // No rank moved: nothing to rebind.
    assert!(unit.notices.is_empty());
    assert_eq!(
        unit.queue_ops,
        vec![
            QueueOp::ReleaseQuota {
                queue: qid("a"),
                model: H100,
                gpus: 1
            },
            // The workload's entry says what it holds now.
            QueueOp::Resize {
                workload: wid("w"),
                gpus: 3
            }
        ]
    );
}

#[test]
fn a_swap_that_does_not_fit_is_refused_and_changes_nothing() {
    let mut parts = Parts::empty();
    holding(
        &mut parts,
        "w",
        &[0, 1],
        &[2],
        AllocationState::Running,
        false,
    );
    holding(
        &mut parts,
        "other",
        &[8, 9],
        &[],
        AllocationState::Running,
        false,
    );
    parts.allocations.push(common::allocation(
        "ended",
        &[20, 21],
        AllocationState::Released,
    ));
    parts.add_spec("ended", "a", "normal", 2);
    let mut bed = Bed::of(&parts);
    let before = bed.working.allocations().clone();
    let carry = bed.carry.clone();

    // A GPU the allocation does not hold.
    assert_refused(&bed.swap("w", 8), "is not part of allocation");
    // An allocation of another workload.
    let unit = spare_swap(
        &mut bed.working,
        &bed.scratch,
        &mut bed.carry,
        &bed.queues,
        &alloc_id("other"),
        gpu(8),
        &bed.specs[&wid("w")],
        at(NOW),
        &bed.policy,
    );
    assert_refused(&unit, "belongs to workload other");
    // An allocation nobody has.
    let unit = spare_swap(
        &mut bed.working,
        &bed.scratch,
        &mut bed.carry,
        &bed.queues,
        &alloc_id("nobody"),
        gpu(0),
        &bed.specs[&wid("w")],
        at(NOW),
        &bed.policy,
    );
    assert_refused(&unit, "is not in the snapshot");
    // An allocation that has ended.
    assert_refused(&bed.swap("ended", 20), "is released");

    assert_eq!(bed.working.allocations(), &before);
    assert_eq!(bed.carry, carry);
}

// ---------------------------------------------------------------------
// scale_replicas
// ---------------------------------------------------------------------

fn inference(id: &str, queue: &str, replicas: u32, min: Option<u32>, max: Option<u32>) -> Workload {
    spec_with(
        id,
        queue,
        "normal",
        WorkloadKind::Inference,
        replicas,
        2,
        SparePolicy::NONE,
        LifecyclePolicy::new(true, ms(0), min, max, None).unwrap(),
        0,
    )
}

/// A world with an inference workload `serve` of two replicas of two
/// GPUs running in queue `a`, which may hold `limit` GPUs.
fn serving(limit: u32, min: Option<u32>, max: Option<u32>) -> (World, Scheduler, ReplicaPlacer) {
    let topology = hgx(2, 2);
    let mut world = World::new(
        Arc::clone(&topology),
        vec![queue("a", limit, limit), queue("b", 32, 32)],
    );
    let mut scheduler =
        Scheduler::new(Arc::clone(&topology), PolicyRegistry::default(), None).unwrap();
    world.submit(inference("serve", "a", 2, min, max));
    world.step(&mut scheduler, Vec::new());
    world.run_until_running(&mut scheduler, "serve");
    world.check_invariants();
    let placer = ReplicaPlacer::new(
        topology,
        PlacementConfig::default(),
        Weights::default(),
        Budget::default(),
        None,
    )
    .unwrap();
    (world, scheduler, placer)
}

/// Scales `workload` in `world` to `target` and commits the unit.
fn scale(world: &mut World, placer: &mut ReplicaPlacer, workload: &str, target: u32) -> CommitUnit {
    let mut working = world.snapshot.clone();
    let unit = scale_replicas(
        &mut working,
        placer,
        &world.queues,
        &world.quota,
        &world.registry,
        &world.specs[&wid(workload)],
        target,
        &PolicySet::default(),
    );
    assert_eq!(unit.seq, 0);
    let revision = world.snapshot.revision().checked_next().unwrap();
    world.snapshot = unit
        .commit(
            &world.snapshot,
            &mut world.queues,
            &mut world.quota,
            &mut world.history,
            revision,
            at(world.now),
        )
        .unwrap();
    assert!(world.snapshot.allocations() == working.allocations());
    world.check_invariants();
    unit
}

#[test]
fn growing_places_the_extra_replicas_and_appends_their_ranks() {
    let (mut world, _, mut placer) = serving(16, Some(1), Some(4));
    let before = world.allocation_of("serve").unwrap().clone();
    assert_eq!(before.ranks().len(), 4);
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 4);

    let unit = scale(&mut world, &mut placer, "serve", 4);
    assert_eq!(unit.kind, DecisionKind::Resized);
    assert_eq!(unit.workload, Some(wid("serve")));
    assert_eq!(unit.deltas.len(), 2);
    assert_eq!(unit.deltas[0], Delta::RemoveAllocation(before.id().clone()));
    let Delta::AddAllocation(new) = &unit.deltas[1] else {
        panic!("{:?}", unit.deltas);
    };
    assert_eq!(new.id(), before.id());
    assert_eq!(new.state(), AllocationState::Running);
    assert_eq!(new.ranks().len(), 8);
    // The replicas there were keep their ranks and their GPUs.
    assert_eq!(&new.ranks()[..4], before.ranks());
    // The new ranks follow in order, on GPUs nobody had.
    let added: Vec<GpuId> = new.ranks()[4..].iter().map(|rank| rank.gpu).collect();
    for (index, rank) in new.ranks().iter().enumerate() {
        assert_eq!(rank.rank as usize, index);
    }
    assert!(added.iter().all(|on| !before.gpus().contains(on)));
    // Each new replica sits in one NVLink domain.
    let topology = world.snapshot.topology().clone();
    for replica in added.chunks(2) {
        assert!(topology.same_nvlink_domain(replica[0], replica[1]));
    }
    let (rebound, dropped) = rebind(&unit);
    let mut sorted = added.clone();
    sorted.sort();
    assert_eq!(rebound, sorted);
    assert!(dropped.is_empty());
    assert_eq!(
        unit.queue_ops,
        vec![
            QueueOp::ChargeQuota {
                queue: qid("a"),
                model: H100,
                gpus: 4
            },
            // The workload's entry says what it holds now.
            QueueOp::Resize {
                workload: wid("serve"),
                gpus: 8
            }
        ]
    );
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 8);
}

#[test]
fn shrinking_drops_the_replicas_with_the_highest_numbers() {
    let (mut world, _, mut placer) = serving(16, Some(1), Some(4));
    scale(&mut world, &mut placer, "serve", 4);
    let before = world.allocation_of("serve").unwrap().clone();

    let unit = scale(&mut world, &mut placer, "serve", 1);
    assert_eq!(unit.kind, DecisionKind::Resized);
    let Delta::AddAllocation(new) = &unit.deltas[1] else {
        panic!("{:?}", unit.deltas);
    };
    assert_eq!(new.ranks(), &before.ranks()[..2]);
    let (rebound, dropped) = rebind(&unit);
    assert!(rebound.is_empty());
    let mut expected: Vec<GpuId> = before.ranks()[2..].iter().map(|rank| rank.gpu).collect();
    expected.sort();
    assert_eq!(dropped, expected);
    assert_eq!(
        unit.queue_ops,
        vec![
            QueueOp::ReleaseQuota {
                queue: qid("a"),
                model: H100,
                gpus: 6
            },
            QueueOp::Resize {
                workload: wid("serve"),
                gpus: 2
            }
        ]
    );
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 2);
    for on in dropped {
        assert!(world.snapshot.occupancy(on).is_free());
    }
    // Partitions hold what is left and nothing else.
    for claim in new.partitions() {
        assert!(claim.gpus().iter().all(|on| new.rank_gpus().contains(on)));
    }
}

#[test]
fn the_target_stays_within_the_workloads_bounds() {
    let (mut world, _, mut placer) = serving(16, Some(2), Some(3));
    let before = world.snapshot.allocations().clone();
    assert_refused(
        &scale(&mut world, &mut placer, "serve", 1),
        "2 to 3 replicas, not 1",
    );
    assert_refused(
        &scale(&mut world, &mut placer, "serve", 4),
        "2 to 3 replicas, not 4",
    );
    assert_refused(&scale(&mut world, &mut placer, "serve", 0), "not 0");
    assert_eq!(world.snapshot.allocations(), &before);
    // The bounds themselves are fine.
    assert_eq!(
        scale(&mut world, &mut placer, "serve", 3).kind,
        DecisionKind::Resized
    );
    assert_eq!(
        scale(&mut world, &mut placer, "serve", 2).kind,
        DecisionKind::Resized
    );
    // The target it already has changes nothing.
    let unit = scale(&mut world, &mut placer, "serve", 2);
    assert_eq!(unit.kind, DecisionKind::Resized);
    assert!(unit.deltas.is_empty() && unit.queue_ops.is_empty() && unit.notices.is_empty());

    // Without bounds: from one replica to as many as it was submitted
    // with.
    let (mut world, _, mut placer) = serving(16, None, None);
    assert_eq!(
        scale(&mut world, &mut placer, "serve", 1).kind,
        DecisionKind::Resized
    );
    assert_refused(
        &scale(&mut world, &mut placer, "serve", 3),
        "1 to 2 replicas, not 3",
    );
}

#[test]
fn only_inference_workloads_are_scaled() {
    let (mut world, mut scheduler, mut placer) = serving(16, Some(1), Some(4));
    for (id, kind) in [
        ("train", WorkloadKind::Training),
        ("batch", WorkloadKind::Batch),
    ] {
        world.submit(common::spec(id, "b", "normal", kind, 4));
        world.step(&mut scheduler, Vec::new());
        world.run_until_running(&mut scheduler, id);
        let before = world.snapshot.allocations().clone();
        let unit = scale(&mut world, &mut placer, id, 2);
        assert_refused(&unit, &format!("workload {id} is a {kind:?} workload"));
        assert_eq!(world.snapshot.allocations(), &before);
    }
}

#[test]
fn growth_needs_room_for_every_extra_replica() {
    let (mut world, mut scheduler, mut placer) = serving(32, Some(1), Some(16));
    // Fill the cluster but for one replica's worth.
    world.submit(common::spec(
        "filler",
        "b",
        "normal",
        WorkloadKind::Batch,
        26,
    ));
    world.step(&mut scheduler, Vec::new());
    assert!(world.queues.running().contains_key(&wid("filler")));
    let before = world.snapshot.allocations().clone();
    // Two more replicas do not fit; none is placed.
    let unit = scale(&mut world, &mut placer, "serve", 4);
    assert_refused(&unit, "no room for 2 more replica(s)");
    assert_eq!(world.snapshot.allocations(), &before);
    // One does.
    let unit = scale(&mut world, &mut placer, "serve", 3);
    assert_eq!(unit.kind, DecisionKind::Resized);
    assert_eq!(world.allocation_of("serve").unwrap().ranks().len(), 6);
}

#[test]
fn growth_stays_within_the_queues_quota() {
    // Queue a may hold six GPUs: three replicas, not four.
    let (mut world, _, mut placer) = serving(6, Some(1), Some(8));
    let before = world.snapshot.allocations().clone();
    let unit = scale(&mut world, &mut placer, "serve", 4);
    assert_refused(&unit, "queue a has no quota for 4 more");
    assert_eq!(world.snapshot.allocations(), &before);
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 4);
    let unit = scale(&mut world, &mut placer, "serve", 3);
    assert_eq!(unit.kind, DecisionKind::Resized);
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 6);
    assert_refused(
        &scale(&mut world, &mut placer, "serve", 4),
        "no quota for 2 more",
    );
}

#[test]
fn a_workload_that_does_not_run_is_not_scaled() {
    let (mut world, mut scheduler, mut placer) = serving(16, Some(1), Some(4));
    world.submit(inference("waiting", "a", 8, Some(1), Some(16)));
    // Sixteen GPUs more than queue a may hold: it waits.
    world.step(&mut scheduler, Vec::new());
    assert!(world.queues.pending().contains_key(&wid("waiting")));
    assert_refused(
        &scale(&mut world, &mut placer, "waiting", 2),
        "does not run",
    );
    // One that is on its way out is not scaled either.
    world.step(
        &mut scheduler,
        vec![Signal::JobFinished {
            workload: wid("serve"),
        }],
    );
    assert_eq!(world.state_of("serve"), Some(AllocationState::Releasing));
    assert_refused(&scale(&mut world, &mut placer, "serve", 3), "does not run");
}

#[test]
fn the_cycle_scales_and_swaps_on_signals_and_records_why_not() {
    let (mut world, mut scheduler, _) = serving(6, Some(1), Some(8));
    // Grow by one: it fits the quota.
    let output = world.step(
        &mut scheduler,
        vec![Signal::ScaleReplicas {
            workload: wid("serve"),
            replicas: 3,
        }],
    );
    world.check_invariants();
    assert_eq!(output.units[0].kind, DecisionKind::Resized);
    assert_eq!(output.metrics.resizes, 1);
    assert_eq!(output.metrics.signals_applied, 1);
    assert_eq!(world.allocation_of("serve").unwrap().ranks().len(), 6);

    // Grow beyond the quota: refused, with the reason on record.
    let output = world.step(
        &mut scheduler,
        vec![Signal::ScaleReplicas {
            workload: wid("serve"),
            replicas: 5,
        }],
    );
    world.check_invariants();
    assert_eq!(output.units[0].kind, DecisionKind::Rejected);
    assert_eq!(
        output.records[0].top_reasons[0].code,
        ReasonCode::QuotaExceeded
    );
    assert_eq!(output.metrics.signals_applied, 0);
    assert_eq!(output.metrics.warnings, 1);
    assert_eq!(world.allocation_of("serve").unwrap().ranks().len(), 6);

    // A GPU fails: a free one of its NVLink domain takes over.
    let allocation = world.allocation_of("serve").unwrap().clone();
    let failed = allocation.ranks()[0].gpu;
    let output = world.step(
        &mut scheduler,
        vec![Signal::SpareSwap {
            allocation: allocation.id().clone(),
            failed_gpu: failed,
        }],
    );
    world.check_invariants();
    assert_eq!(output.units[0].kind, DecisionKind::SpareSwapped);
    let now = world.allocation_of("serve").unwrap();
    assert_ne!(now.ranks()[0].gpu, failed);
    assert!(world
        .snapshot
        .topology()
        .same_nvlink_domain(now.ranks()[0].gpu, failed));
    assert_eq!(world.quota.in_use(&qid("a"), &H100), 6);

    // Signals about nothing are answered with a warning.
    let output = world.step(
        &mut scheduler,
        vec![
            Signal::SpareSwap {
                allocation: alloc_id("nobody"),
                failed_gpu: gpu(0),
            },
            Signal::ScaleReplicas {
                workload: wid("nobody"),
                replicas: 2,
            },
        ],
    );
    assert_eq!(output.metrics.warnings, 2);
    assert!(output.units.iter().all(|unit| unit.deltas.is_empty()));
}
