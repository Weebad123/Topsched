//! Changing the GPUs of an allocation while its workload runs.
//!
//! Two things change them: a GPU fails and another takes its place
//! ([`spare_swap`]), and an inference workload is given more or fewer
//! replicas ([`scale_replicas`]).
//!
//! # How an allocation is changed
//!
//! An allocation is not edited: the changed allocation takes the place
//! of the old one, under the same ID and in the same state. A unit that
//! resizes carries
//!
//! * the deltas `RemoveAllocation` and `AddAllocation`, in that order;
//! * the queue operations that bring the queue's quota in line with
//!   the GPUs the allocation holds now: `ChargeQuota` for each model it
//!   holds more of, `ReleaseQuota` for each it holds fewer of; and,
//!   if the number it holds of its model changed, a `Resize` that
//!   brings the workload's own entry in line too;
//! * a [`Notice::RebindRequired`] that lists the GPUs ranks were moved
//!   onto and the GPUs ranks were taken off, each in ID order, if any
//!   rank moved.
//!
//! The change is applied to the working snapshot whole or not at all.
//! A request that cannot be carried out changes nothing and comes back
//! as a [`Rejected`](DecisionKind::Rejected) unit; why is in the unit's
//! warning, and in its record when a cycle made it.
//!
//! # A failed GPU
//!
//! [`spare_swap`] looks for a replacement in three places, in order:
//!
//! 1. the allocation's own hot spares: one with the failed GPU's
//!    position on its node first, then one in the failed GPU's NVLink
//!    domain, then the lowest ID. A spare whose own health excludes it
//!    is passed over; and so is one in another NVLink domain than the
//!    failed GPU's, if the rank is one of a tensor-parallel group of
//!    several: the group talks over NVLink, and a rank elsewhere
//!    could not;
//! 2. the free GPUs of the failed GPU's NVLink domain that the
//!    workload's constraints accept, the lowest ID first;
//! 3. nowhere: the workload has to be placed afresh. A running workload
//!    is asked to checkpoint, and from then on its next `JobFinished`
//!    or `CheckpointAck`, or the checkpoint deadline, puts it back in
//!    its queue instead of finishing it. A workload that has not
//!    started yet is rolled back at once.
//!
//! The rank that ran on the failed GPU runs on the replacement; the
//! failed GPU is given up. A failed GPU that was itself a hot spare is
//! dropped. Bandwidth reservations are kept as they are: a replacement
//! in the same NVLink domain sends over the same links, and one from
//! elsewhere — for a rank that is in no tensor-parallel group — is a
//! stopgap that the next placement of the workload puts right.
//!
//! # Replicas
//!
//! [`scale_replicas`] is for Inference workloads, whose replicas are
//! independent. Growing places the extra replicas with the
//! [`ReplicaPlacer`], spread away from those there are, and appends
//! their ranks; all of them or none. Shrinking drops the replicas with
//! the highest numbers. The target must lie within the workload's
//! [`min_replicas`](topsched_model::workload::LifecyclePolicy::min_replicas)
//! and
//! [`max_replicas`](topsched_model::workload::LifecyclePolicy::max_replicas),
//! and growth within its queue's quota.

use std::collections::BTreeMap;

use topsched_admission::{CohortView, GpuDemand, QueueRegistry, QueueState, QuotaLedger};
use topsched_index::{ClusterSnapshot, Delta, DeltaBatch};
use topsched_model::allocation::{Allocation, AllocationState, PartitionClaim, RankAssignment};
use topsched_model::health::Placeability;
use topsched_model::ids::{AllocationId, DomainId, GpuId, QueueId, Timestamp};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::{Workload, WorkloadKind};
use topsched_placement::rank_map::affinity::{choose_nic, local_index};
use topsched_placement::{
    plan_workload, FilterSet, Overlay, PlacementOutcome, PlacementRequest, ReplicaPlacer,
    WorkloadPlan,
};
use topsched_topology::Topology;

use crate::decisions::{CommitUnit, DecisionKind, Notice, QueueOp};
use crate::explain::Draft;
use crate::inputs::CarryState;
use crate::lifecycle::{self, gpus_by_model};
use crate::policy::PolicySet;

/// The code of the warning in a unit that refuses a resize.
pub const WARN_RESIZE_REFUSED: &str = "resize-refused";

/// What [`spare_swap`] needs of the placer, kept between calls.
#[derive(Clone, Debug)]
pub struct ResizeScratch {
    /// Always empty: the swap looks at the cluster as it is.
    overlay: Overlay,
}

impl ResizeScratch {
    /// Scratch for allocations on `topology`.
    #[must_use]
    pub fn new(topology: &Topology) -> Self {
        Self {
            overlay: Overlay::new(topology),
        }
    }
}

/// A unit that refuses a resize, saying why.
fn refused(workload: &Workload, reason: Reason) -> Draft {
    let detail = reason.detail.clone();
    let mut draft = Draft::new(DecisionKind::Rejected, Some(workload.id().clone()))
        .reason(reason)
        .note(detail.clone());
    draft.unit.notices.push(Notice::Warning {
        code: WARN_RESIZE_REFUSED.to_owned(),
        detail,
    });
    draft
}

fn unsatisfiable(detail: String) -> Reason {
    Reason::new(ReasonCode::ConstraintUnsatisfiable).with_detail(detail)
}

/// The request the ranks of `role` were placed for.
fn request_for(workload: &Workload, role: &str) -> Result<PlacementRequest, String> {
    match plan_workload(workload).map_err(|error| error.to_string())? {
        WorkloadPlan::Gang(gang) => gang
            .request(role)
            .cloned()
            .map_err(|error| error.to_string()),
        WorkloadPlan::Replicas { request, .. } => Ok(request),
    }
}

/// The queue operations that take a queue from holding `before` to
/// holding `after`.
fn quota_ops(queue: &QueueId, before: &GpuDemand, after: &GpuDemand) -> Vec<QueueOp> {
    let mut ops = Vec::new();
    for (model, &now) in after {
        let was = before.get(model).copied().unwrap_or(0);
        if now > was {
            ops.push(QueueOp::ChargeQuota {
                queue: queue.clone(),
                model: model.clone(),
                gpus: now - was,
            });
        }
    }
    for (model, &was) in before {
        let now = after.get(model).copied().unwrap_or(0);
        if was > now {
            ops.push(QueueOp::ReleaseQuota {
                queue: queue.clone(),
                model: model.clone(),
                gpus: was - now,
            });
        }
    }
    ops
}

/// The partition claims of `old` with the GPUs of `removed` taken out
/// and those of `added` put in, each in its NVLink domain.
fn repartition(
    topology: &Topology,
    old: &[PartitionClaim],
    removed: &[GpuId],
    added: &[GpuId],
) -> Result<Vec<PartitionClaim>, String> {
    let mut by_domain: BTreeMap<DomainId, Vec<GpuId>> = BTreeMap::new();
    for claim in old {
        by_domain
            .entry(claim.nvlink_domain())
            .or_default()
            .extend(claim.gpus().iter().filter(|gpu| !removed.contains(gpu)));
    }
    for &gpu in added {
        if let Some(domain) = topology.gpu_ancestor(gpu, TopologyLevel::NvlinkDomain) {
            by_domain.entry(domain).or_default().push(gpu);
        }
    }
    by_domain
        .into_iter()
        .filter(|(_, gpus)| !gpus.is_empty())
        .map(|(domain, gpus)| PartitionClaim::new(domain, gpus).map_err(|error| error.to_string()))
        .collect()
}

/// Puts an allocation with the given ranks, partitions and spares in
/// the place of `old` in `working`, and fills `draft` with the deltas,
/// the quota operations and the notice.
fn replace(
    working: &mut ClusterSnapshot,
    queues: &QueueState,
    old: &Allocation,
    ranks: Vec<RankAssignment>,
    partitions: Vec<PartitionClaim>,
    spares: Vec<GpuId>,
    draft: &mut Draft,
) -> Result<(), String> {
    let new = Allocation::new(
        old.id().clone(),
        old.workload().clone(),
        old.attempt(),
        old.epoch(),
        ranks,
        partitions,
        old.isolation(),
        old.bandwidth().to_vec(),
        spares,
        old.state(),
    )
    .map_err(|error| error.to_string())?;

    // The processes are bound to the rank GPUs; quota is for all GPUs
    // held, spares included.
    let (ranks_before, ranks_after) = (old.rank_gpus(), new.rank_gpus());
    let added: Vec<GpuId> = ranks_after
        .iter()
        .filter(|gpu| !ranks_before.contains(gpu))
        .copied()
        .collect();
    let removed: Vec<GpuId> = ranks_before
        .iter()
        .filter(|gpu| !ranks_after.contains(gpu))
        .copied()
        .collect();
    let (mut added, mut removed) = (added, removed);
    added.sort_unstable();
    removed.sort_unstable();
    let before = old.gpus();
    let after = new.gpus();
    let ops = if lifecycle::runs_on(queues, old) {
        let run = &queues.running()[old.workload()];
        let held = gpus_by_model(working, after.iter().copied());
        let mut ops = quota_ops(
            &run.queue,
            &gpus_by_model(working, before.iter().copied()),
            &held,
        );
        // The workload's entry says what it holds, as the quota does:
        // a ledger recounted from the entries comes to the same.
        let gpus = held.get(&run.model).copied().unwrap_or(0);
        if gpus != run.gpus {
            ops.push(QueueOp::Resize {
                workload: old.workload().clone(),
                gpus,
            });
        }
        ops
    } else {
        Vec::new()
    };

    let revision = working
        .revision()
        .checked_next()
        .ok_or_else(|| "the snapshot's revision cannot go further".to_owned())?;
    let batch = DeltaBatch {
        revision,
        deltas: vec![
            Delta::RemoveAllocation(old.id().clone()),
            Delta::AddAllocation(new),
        ],
    };
    // Whole or not at all: the working snapshot is replaced only by one
    // that took both deltas.
    *working = working.apply(&batch).map_err(|error| error.to_string())?;
    draft.unit.deltas.extend(batch.deltas);
    draft.unit.queue_ops.extend(ops);
    if !added.is_empty() || !removed.is_empty() {
        draft.unit.notices.push(Notice::RebindRequired {
            allocation: old.id().clone(),
            added,
            removed,
        });
    }
    Ok(())
}

/// [`spare_swap`], with the material for the unit's record.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spare_swap_draft(
    working: &mut ClusterSnapshot,
    scratch: &ResizeScratch,
    carry: &mut CarryState,
    queues: &QueueState,
    allocation: &AllocationId,
    failed_gpu: GpuId,
    workload: &Workload,
    now: Timestamp,
    policy: &PolicySet,
) -> Draft {
    let id = workload.id();
    let Some(old) = working.allocation(allocation).cloned() else {
        return refused(
            workload,
            unsatisfiable(format!("allocation {allocation} is not in the snapshot")),
        );
    };
    if old.workload() != id {
        return refused(
            workload,
            unsatisfiable(format!(
                "allocation {allocation} belongs to workload {}, not {id}",
                old.workload()
            )),
        );
    }
    if !matches!(
        old.state(),
        AllocationState::Committed
            | AllocationState::FabricReady
            | AllocationState::Bound
            | AllocationState::Running
    ) {
        return refused(
            workload,
            unsatisfiable(format!(
                "allocation {allocation} is {}: its GPUs are not replaced",
                old.state()
            )),
        );
    }
    let topology = working.topology().clone();
    let mut draft = Draft::new(DecisionKind::SpareSwapped, Some(id.clone()));

    // A failed spare is simply given up.
    if old.spares().contains(&failed_gpu) {
        let spares = old
            .spares()
            .iter()
            .copied()
            .filter(|&gpu| gpu != failed_gpu)
            .collect();
        let done = replace(
            working,
            queues,
            &old,
            old.ranks().to_vec(),
            old.partitions().to_vec(),
            spares,
            &mut draft,
        );
        return match done {
            Ok(()) => draft.note(format!(
                "hot spare {failed_gpu} of allocation {allocation} failed and was dropped"
            )),
            Err(detail) => refused(workload, unsatisfiable(detail)),
        };
    }
    let Some(position) = old.ranks().iter().position(|rank| rank.gpu == failed_gpu) else {
        return refused(
            workload,
            unsatisfiable(format!(
                "GPU {failed_gpu} is not part of allocation {allocation}"
            )),
        );
    };
    let request = request_for(workload, &old.ranks()[position].role);
    // A rank of a tensor-parallel group of several stays in the
    // group's NVLink domain.
    let grouped = request
        .as_ref()
        .is_ok_and(|request| request.shape.nvlink_group_size() > 1);
    let filters = request.and_then(|request| {
        FilterSet::compile(&topology, &request, &policy.config().placement)
            .map_err(|error| error.to_string())
    });
    let filters = match filters {
        Ok(filters) => filters,
        Err(detail) => return refused(workload, unsatisfiable(detail)),
    };
    let home = topology.gpu_ancestor(failed_gpu, TopologyLevel::NvlinkDomain);
    let slot = local_index(&topology, failed_gpu);

    // 1. A spare of its own.
    let spare = old
        .spares()
        .iter()
        .copied()
        .filter(|&gpu| working.gpu_health(gpu).0 != Placeability::Excluded)
        .filter(|&gpu| !grouped || topology.gpu_ancestor(gpu, TopologyLevel::NvlinkDomain) == home)
        .min_by_key(|&gpu| {
            (
                local_index(&topology, gpu) != slot,
                topology.gpu_ancestor(gpu, TopologyLevel::NvlinkDomain) != home,
                gpu,
            )
        });
    // 2. A free GPU next to the failed one.
    let (replacement, source) = match spare {
        Some(gpu) => (Some(gpu), "hot spare"),
        None => (
            home.and_then(|domain| {
                topology
                    .gpus_in(domain)
                    .iter()
                    .copied()
                    .find(|&gpu| filters.gpu_ok(working, &scratch.overlay, gpu).is_ok())
            }),
            "free GPU",
        ),
    };

    if let Some(gpu) = replacement {
        let mut ranks = old.ranks().to_vec();
        ranks[position].gpu = gpu;
        ranks[position].nic = ranks[position]
            .nic
            .and_then(|_| choose_nic(working, &filters, gpu));
        let spares = old
            .spares()
            .iter()
            .copied()
            .filter(|&kept| kept != gpu)
            .collect();
        let claimed = old
            .partitions()
            .iter()
            .any(|claim| claim.gpus().contains(&failed_gpu));
        let added = if claimed { vec![gpu] } else { Vec::new() };
        let done = repartition(&topology, old.partitions(), &[failed_gpu], &added).and_then(
            |partitions| replace(working, queues, &old, ranks, partitions, spares, &mut draft),
        );
        return match done {
            Ok(()) => draft.note(format!(
                "{source} {gpu} took over rank {} of allocation {allocation} from failed GPU \
                 {failed_gpu}",
                old.ranks()[position].rank
            )),
            Err(detail) => refused(workload, unsatisfiable(detail)),
        };
    }

    // 3. Nothing to swap in: the workload is placed afresh.
    let reason = Reason::new(ReasonCode::HealthExcluded).with_detail(format!(
        "GPU {failed_gpu} of allocation {allocation} failed and there is no replacement for it"
    ));
    if old.state() == AllocationState::Running {
        let deadline = now
            .checked_add(workload.lifecycle().checkpoint_grace())
            .unwrap_or(Timestamp::from_millis(u64::MAX));
        carry.requeue_on_release.insert(id.clone());
        let stop = carry.stop_deadlines.entry(id.clone()).or_insert(deadline);
        *stop = (*stop).min(deadline);
        draft.unit.notices.push(Notice::CheckpointRequested {
            workload: id.clone(),
            deadline: *stop,
            reason: reason.clone(),
        });
        draft.reason(reason).note(format!(
            "no replacement: workload {id} checkpoints and is placed afresh"
        ))
    } else {
        let mut draft = Draft::new(DecisionKind::RolledBack, Some(id.clone()));
        lifecycle::stop_running(working, carry, queues, id, &reason, now, policy, &mut draft);
        draft.reason(reason).note(format!(
            "no replacement: workload {id} had not started and is placed afresh"
        ))
    }
}

/// Replaces the failed GPU `failed_gpu` of `allocation`, which belongs
/// to `workload`. See [the module documentation](self#a-failed-gpu).
///
/// * A replacement found gives a
///   [`SpareSwapped`](DecisionKind::SpareSwapped) unit that
///   [replaces the allocation](self#how-an-allocation-is-changed);
///   `working` is changed to match.
/// * No replacement gives a `SpareSwapped` unit that only holds a
///   [`Notice::CheckpointRequested`], and `carry` is told to requeue
///   the workload when it stops: by its own `JobFinished`, by its
///   `CheckpointAck`, or at the deadline in
///   [`CarryState::stop_deadlines`]. For a workload that has not
///   started the unit is a [`RolledBack`](DecisionKind::RolledBack)
///   one instead.
/// * A request that does not fit, for an allocation that is unknown,
///   not the workload's or on its way out, or a GPU that is not part of
///   it, gives a [`Rejected`](DecisionKind::Rejected) unit.
///
/// `queues` is the queues with every earlier unit of the cycle applied;
/// the unit's queue operations are not applied to it. The unit's `seq`
/// is zero.
#[allow(clippy::too_many_arguments)]
pub fn spare_swap(
    working: &mut ClusterSnapshot,
    scratch: &ResizeScratch,
    carry: &mut CarryState,
    queues: &QueueState,
    allocation: &AllocationId,
    failed_gpu: GpuId,
    workload: &Workload,
    now: Timestamp,
    policy: &PolicySet,
) -> CommitUnit {
    spare_swap_draft(
        working, scratch, carry, queues, allocation, failed_gpu, workload, now, policy,
    )
    .unit
}

/// [`scale_replicas`], with the material for the unit's record.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scale_replicas_draft(
    working: &mut ClusterSnapshot,
    replica_placer: &mut ReplicaPlacer,
    queues: &QueueState,
    quota: &QuotaLedger,
    registry: &QueueRegistry,
    workload: &Workload,
    target: u32,
    policy: &PolicySet,
) -> Draft {
    let id = workload.id();
    if workload.kind() != WorkloadKind::Inference {
        return refused(
            workload,
            unsatisfiable(format!(
                "workload {id} is a {:?} workload: only the replicas of an Inference workload are \
                 independent and can be added or dropped while it runs",
                workload.kind()
            )),
        );
    }
    let (request, planned) = match plan_workload(workload) {
        Ok(WorkloadPlan::Replicas { request, count, .. }) => (request, count),
        Ok(WorkloadPlan::Gang(_)) => {
            return refused(
                workload,
                unsatisfiable(format!("workload {id} is not placed replica by replica")),
            )
        }
        Err(error) => return refused(workload, unsatisfiable(error.to_string())),
    };
    let lowest = workload.lifecycle().min_replicas().unwrap_or(1).max(1);
    let highest = workload.lifecycle().max_replicas().unwrap_or(planned);
    if target < lowest || target > highest {
        return refused(
            workload,
            unsatisfiable(format!(
                "workload {id} may run {lowest} to {highest} replicas, not {target}"
            )),
        );
    }
    let old = queues
        .running()
        .get(id)
        .and_then(|run| working.allocation(&run.allocation))
        .filter(|found| {
            matches!(
                found.state(),
                AllocationState::Committed
                    | AllocationState::FabricReady
                    | AllocationState::Bound
                    | AllocationState::Running
            )
        })
        .cloned();
    let Some(old) = old else {
        return refused(
            workload,
            unsatisfiable(format!("workload {id} does not run")),
        );
    };
    let per_replica = request.total_gpus.max(1) as usize;
    let current = u32::try_from(old.ranks().len() / per_replica).unwrap_or(u32::MAX);
    let mut draft = Draft::new(DecisionKind::Resized, Some(id.clone()));
    if target == current {
        return draft.note(format!("workload {id} already runs {current} replicas"));
    }
    let topology = working.topology().clone();

    let done = if target > current {
        let existing: Vec<Vec<GpuId>> = old
            .ranks()
            .chunks(per_replica)
            .map(|replica| replica.iter().map(|rank| rank.gpu).collect())
            .collect();
        replica_placer.set_weights(policy.weights_for(workload));
        replica_placer.set_ignored_reservations(&[]);
        let outcomes =
            replica_placer.place_replicas(working, &request, target - current, &existing);
        let mut ranks = old.ranks().to_vec();
        let mut added = Vec::new();
        for outcome in outcomes {
            let candidates = match outcome {
                PlacementOutcome::Placed(placement) => placement.candidates,
                PlacementOutcome::Pending(trail) => {
                    // All of the extra replicas or none.
                    let reason = trail.top(1).first().map_or_else(
                        || Reason::new(ReasonCode::InsufficientCapacity),
                        |&reason| reason.clone(),
                    );
                    let mut draft = refused(
                        workload,
                        reason.clone().with_detail(format!(
                            "no room for {} more replica(s) of workload {id}{}",
                            target - current,
                            if reason.detail.is_empty() {
                                String::new()
                            } else {
                                format!(": {}", reason.detail)
                            }
                        )),
                    );
                    draft.trail = trail;
                    return draft;
                }
            };
            for candidate in candidates {
                let base = u32::try_from(ranks.len()).unwrap_or(u32::MAX);
                let mut slots = candidate.ranks().to_vec();
                slots.sort_by_key(|slot| slot.rank);
                for (offset, slot) in (0u32..).zip(slots) {
                    added.push(slot.gpu);
                    ranks.push(RankAssignment {
                        rank: base.saturating_add(offset),
                        role: slot.role,
                        gpu: slot.gpu,
                        nic: slot.nic,
                    });
                }
            }
        }
        // Growth stays within the queue's quota.
        if let Some(run) = queues.running().get(id) {
            let cohorts = CohortView::new(registry, quota);
            for (model, gpus) in gpus_by_model(working, added.iter().copied()) {
                if !cohorts.can_borrow(&run.queue, &model, gpus) {
                    return refused(
                        workload,
                        Reason::new(ReasonCode::QuotaExceeded).with_detail(format!(
                            "queue {} has no quota for {gpus} more {model} GPU(s) for workload \
                             {id}",
                            run.queue
                        )),
                    );
                }
            }
        }
        // Replicas that are partitioned are all partitioned.
        let claimed = if old.partitions().is_empty() {
            Vec::new()
        } else {
            added.clone()
        };
        repartition(&topology, old.partitions(), &[], &claimed).and_then(|partitions| {
            replace(
                working,
                queues,
                &old,
                ranks,
                partitions,
                old.spares().to_vec(),
                &mut draft,
            )
        })
    } else {
        let keep = target as usize * per_replica;
        let ranks = old.ranks()[..keep].to_vec();
        let dropped: Vec<GpuId> = old.ranks()[keep..].iter().map(|rank| rank.gpu).collect();
        repartition(&topology, old.partitions(), &dropped, &[]).and_then(|partitions| {
            replace(
                working,
                queues,
                &old,
                ranks,
                partitions,
                old.spares().to_vec(),
                &mut draft,
            )
        })
    };
    match done {
        Ok(()) => draft.note(format!(
            "workload {id} went from {current} to {target} replicas"
        )),
        Err(detail) => refused(workload, unsatisfiable(detail)),
    }
}

/// Gives the running Inference workload `workload` `target` replicas.
/// See [the module documentation](self#replicas).
///
/// * A change gives a [`Resized`](DecisionKind::Resized) unit that
///   [replaces the allocation](self#how-an-allocation-is-changed);
///   `working` is changed to match. A target the workload already runs
///   gives a `Resized` unit that changes nothing.
/// * A [`Rejected`](DecisionKind::Rejected) unit, and nothing changed,
///   is for a workload that is not an Inference workload (a Training
///   gang's ranks depend on each other, and its size is fixed when it
///   is placed), one that does not run, a target outside the workload's
///   `min_replicas` and `max_replicas` (without a minimum, one;
///   without a maximum, the replicas it was submitted with), growth
///   that finds no room for every extra replica, and growth beyond what
///   the queue may hold or borrow according to `quota` and `registry`.
///
/// `queues` and `quota` are as they are with every earlier unit of the
/// cycle applied; the unit's queue operations are not applied to them.
/// The unit's `seq` is zero.
#[allow(clippy::too_many_arguments)]
pub fn scale_replicas(
    working: &mut ClusterSnapshot,
    replica_placer: &mut ReplicaPlacer,
    queues: &QueueState,
    quota: &QuotaLedger,
    registry: &QueueRegistry,
    workload: &Workload,
    target: u32,
    policy: &PolicySet,
) -> CommitUnit {
    scale_replicas_draft(
        working,
        replica_placer,
        queues,
        quota,
        registry,
        workload,
        target,
        policy,
    )
    .unit
}
