//! Turning workloads into placement requests.

mod common;

use common::{any_h100, profile, role, shape, workload, workload_id, MIB};
use topsched_model::constraints::{GpuSelector, SparePolicy};
use topsched_model::gpu::{GpuModel, GpuSlice};
use topsched_model::shape::{Collective, CommProfile, ParallelDim};
use topsched_model::workload::WorkloadKind;
use topsched_placement::{plan_workload, GangRequest, PlacementError, WorkloadPlan};

fn gang(plan: WorkloadPlan) -> GangRequest {
    match plan {
        WorkloadPlan::Gang(gang) => gang,
        other => panic!("expected a gang, got {other:?}"),
    }
}

fn one_per_eight() -> SparePolicy {
    SparePolicy::new(Some((1, 8))).unwrap()
}

#[test]
fn training_takes_its_total_from_the_shape() {
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, 64 * MIB)]);
    let job = workload(
        "train",
        WorkloadKind::Training,
        vec![role(
            "worker",
            4,
            8,
            Some(shape(8, 1, 4, 1, 1)),
            Some(comm.clone()),
        )],
        any_h100(),
        SparePolicy::NONE,
    );
    let plan = plan_workload(&job).unwrap();
    assert_eq!(plan.workload(), &workload_id("train"));
    assert_eq!(plan.total_gpus(), 32);

    let gang = gang(plan);
    assert_eq!(gang.workload(), &workload_id("train"));
    let [request] = gang.requests() else {
        panic!("expected one request");
    };
    assert_eq!(request.workload, workload_id("train"));
    assert_eq!(request.kind, WorkloadKind::Training);
    assert_eq!(request.role, "worker");
    assert_eq!(request.gpu, GpuSelector::Model(GpuModel::H100Sxm));
    assert_eq!(request.slice, GpuSlice::Whole);
    assert_eq!(request.total_gpus, 32);
    assert_eq!(request.total_gpus, request.shape.world_size());
    assert_eq!(request.shape, shape(8, 1, 4, 1, 1));
    assert_eq!(request.comm, comm);
    assert_eq!(&request.constraints, job.constraints());
    assert_eq!(&request.preferences, job.preferences());
    assert_eq!(request.spares, 0);
    assert_eq!(request.rank_offset, 0);
    assert_eq!(request.ranks(), 0..32);
    assert_eq!(request.validate(), Ok(()));
}

#[test]
fn a_missing_comm_profile_is_filled_from_the_shape() {
    let s = shape(2, 2, 4, 1, 1);
    let job = workload(
        "train",
        WorkloadKind::Training,
        vec![role("worker", 16, 1, Some(s), None)],
        any_h100(),
        SparePolicy::NONE,
    );
    let request = gang(plan_workload(&job).unwrap()).requests()[0].clone();
    assert_eq!(request.comm, CommProfile::default_for(&s));
    // Tensor, pipeline and data have degree above 1; nothing else does.
    assert_eq!(request.comm.entries().len(), 3);
    assert_eq!(
        request.comm.get(ParallelDim::Pipeline).unwrap().collective,
        Collective::PointToPoint
    );
}

#[test]
fn a_missing_shape_keeps_each_replica_in_one_nvlink_group() {
    let job = workload(
        "batch",
        WorkloadKind::Batch,
        vec![role("task", 3, 4, None, None)],
        any_h100(),
        SparePolicy::NONE,
    );
    let request = gang(plan_workload(&job).unwrap()).requests()[0].clone();
    // tp = gpus_per_replica, dp = replicas.
    assert_eq!(request.shape, shape(4, 1, 3, 1, 1));
    assert_eq!(request.total_gpus, 12);
    assert_eq!(request.comm, CommProfile::default_for(&request.shape));
}

#[test]
fn gang_requests_are_sorted_by_role_with_running_rank_offsets() {
    let job = workload(
        "train",
        WorkloadKind::Training,
        vec![
            role("worker", 8, 1, Some(shape(1, 1, 8, 1, 1)), None),
            role("evaluator", 2, 1, None, None),
            role("ps", 1, 4, None, None),
        ],
        any_h100(),
        SparePolicy::NONE,
    );
    let gang = gang(plan_workload(&job).unwrap());
    let summary: Vec<(&str, u32, u32)> = gang
        .requests()
        .iter()
        .map(|r| (r.role.as_str(), r.total_gpus, r.rank_offset))
        .collect();
    assert_eq!(
        summary,
        [("evaluator", 2, 0), ("ps", 4, 2), ("worker", 8, 6)]
    );
    assert_eq!(gang.total_gpus(), 14);
    // Ranks tile 0..14 with no gap and no overlap.
    let ranks: Vec<u32> = gang.requests().iter().flat_map(|r| r.ranks()).collect();
    assert_eq!(ranks, (0..14).collect::<Vec<_>>());

    assert_eq!(gang.request("ps").unwrap().total_gpus, 4);
    assert_eq!(
        gang.request("chief").unwrap_err(),
        PlacementError::UnknownRole("chief".into())
    );
}

#[test]
fn spares_follow_the_policy_per_role_set() {
    let job = workload(
        "train",
        WorkloadKind::Training,
        vec![
            role("big", 20, 1, None, None),
            role("small", 3, 1, None, None),
        ],
        any_h100(),
        one_per_eight(),
    );
    let gang = gang(plan_workload(&job).unwrap());
    // ⌈20 / 8⌉ = 3 and ⌈3 / 8⌉ = 1.
    assert_eq!(gang.request("big").unwrap().spares, 3);
    assert_eq!(gang.request("small").unwrap().spares, 1);
    assert_eq!(gang.total_spares(), 4);
    // Spares are not ranks.
    assert_eq!(gang.total_gpus(), 23);
    assert_eq!(gang.request("small").unwrap().rank_offset, 20);
}

#[test]
fn batch_and_interactive_are_gangs_too() {
    for kind in [WorkloadKind::Batch, WorkloadKind::Interactive] {
        let job = workload(
            "job",
            kind,
            vec![role("main", 2, 2, None, None)],
            any_h100(),
            SparePolicy::NONE,
        );
        let gang = gang(plan_workload(&job).unwrap());
        assert_eq!(gang.requests()[0].kind, kind);
        assert_eq!(gang.total_gpus(), 4);
    }
}

#[test]
fn a_batch_shape_must_cover_the_whole_role_set() {
    // The model lets a Batch role set carry any shape; the placer needs
    // one rank per GPU.
    let covers = workload(
        "batch",
        WorkloadKind::Batch,
        vec![role("task", 2, 4, Some(shape(4, 1, 2, 1, 1)), None)],
        any_h100(),
        SparePolicy::NONE,
    );
    assert_eq!(plan_workload(&covers).unwrap().total_gpus(), 8);

    let per_replica = workload(
        "batch",
        WorkloadKind::Batch,
        vec![role("task", 2, 4, Some(shape(4, 1, 1, 1, 1)), None)],
        any_h100(),
        SparePolicy::NONE,
    );
    assert!(matches!(
        plan_workload(&per_replica),
        Err(PlacementError::InvalidRequest(m)) if m.contains("task") && m.contains("world size 4")
    ));
}

#[test]
fn inference_is_one_request_per_replica_without_spares() {
    let comm = profile(&[(ParallelDim::Tensor, Collective::AllReduce, MIB)]);
    let job = workload(
        "serve",
        WorkloadKind::Inference,
        vec![role(
            "replica",
            5,
            2,
            Some(shape(2, 1, 1, 1, 1)),
            Some(comm.clone()),
        )],
        any_h100(),
        // The policy would give spares; inference gets none in this version.
        one_per_eight(),
    );
    let plan = plan_workload(&job).unwrap();
    assert_eq!(plan.workload(), &workload_id("serve"));
    assert_eq!(plan.total_gpus(), 10);
    let WorkloadPlan::Replicas {
        workload,
        request,
        count,
    } = plan
    else {
        panic!("expected replicas");
    };
    assert_eq!(workload, workload_id("serve"));
    assert_eq!(count, 5);
    assert_eq!(request.kind, WorkloadKind::Inference);
    assert_eq!(request.role, "replica");
    assert_eq!(request.total_gpus, 2);
    assert_eq!(request.shape, shape(2, 1, 1, 1, 1));
    assert_eq!(request.comm, comm);
    assert_eq!(request.spares, 0);
    assert_eq!(request.rank_offset, 0);
    assert_eq!(request.validate(), Ok(()));
}

#[test]
fn inference_without_a_shape_gets_a_one_replica_shape() {
    let job = workload(
        "serve",
        WorkloadKind::Inference,
        vec![role("replica", 3, 4, None, None)],
        any_h100(),
        SparePolicy::NONE,
    );
    let WorkloadPlan::Replicas { request, count, .. } = plan_workload(&job).unwrap() else {
        panic!("expected replicas");
    };
    assert_eq!(count, 3);
    assert_eq!(request.shape, shape(4, 1, 1, 1, 1));
    assert_eq!(request.total_gpus, 4);
}

#[test]
fn inference_with_several_role_sets_is_refused() {
    let job = workload(
        "serve",
        WorkloadKind::Inference,
        vec![role("a", 1, 1, None, None), role("b", 1, 1, None, None)],
        any_h100(),
        SparePolicy::NONE,
    );
    assert!(matches!(
        plan_workload(&job),
        Err(PlacementError::InvalidRequest(m)) if m.contains("2 role sets")
    ));
}

#[test]
fn planning_is_deterministic_whatever_the_role_order() {
    let roles = |reversed: bool| {
        let mut roles = vec![
            role("a", 1, 2, None, None),
            role("b", 2, 2, None, None),
            role("c", 3, 2, None, None),
        ];
        if reversed {
            roles.reverse();
        }
        roles
    };
    let plan = |reversed| {
        let job = workload(
            "job",
            WorkloadKind::Training,
            roles(reversed),
            any_h100(),
            SparePolicy::NONE,
        );
        plan_workload(&job).unwrap()
    };
    assert_eq!(plan(false), plan(true));
}

#[test]
fn gang_new_normalises_and_checks_its_requests() {
    let job = workload(
        "train",
        WorkloadKind::Training,
        vec![role("a", 2, 1, None, None), role("b", 3, 1, None, None)],
        any_h100(),
        SparePolicy::NONE,
    );
    let planned = gang(plan_workload(&job).unwrap());
    let [a, b] = planned.requests() else {
        panic!("expected two requests");
    };

    // Any order and any offsets in: sorted and renumbered out.
    let mut shuffled = vec![b.clone(), a.clone()];
    shuffled[0].rank_offset = 77;
    let rebuilt = GangRequest::new(workload_id("train"), shuffled).unwrap();
    assert_eq!(rebuilt, planned);

    assert!(matches!(
        GangRequest::new(workload_id("train"), vec![]),
        Err(PlacementError::InvalidRequest(m)) if m.contains("no role sets")
    ));
    assert!(matches!(
        GangRequest::new(workload_id("train"), vec![a.clone(), a.clone()]),
        Err(PlacementError::InvalidRequest(m)) if m.contains("two requests for role a")
    ));
    assert!(matches!(
        GangRequest::new(workload_id("other"), vec![a.clone()]),
        Err(PlacementError::InvalidRequest(m)) if m.contains("belongs to workload train")
    ));
}

#[test]
fn request_validation_catches_each_problem() {
    let job = workload(
        "train",
        WorkloadKind::Training,
        vec![role("a", 4, 1, None, None)],
        any_h100(),
        SparePolicy::NONE,
    );
    let good = gang(plan_workload(&job).unwrap()).requests()[0].clone();
    assert_eq!(good.validate(), Ok(()));

    let mut wrong_total = good.clone();
    wrong_total.total_gpus = 5;
    assert!(matches!(
        wrong_total.validate(),
        Err(PlacementError::InvalidRequest(m)) if m.contains("world size 4")
    ));

    let mut unnamed = good.clone();
    unnamed.role.clear();
    assert!(matches!(
        unnamed.validate(),
        Err(PlacementError::InvalidRequest(_))
    ));

    let mut other_gpu = good.clone();
    other_gpu.gpu = GpuSelector::Model(GpuModel::B200);
    assert!(matches!(
        other_gpu.validate(),
        Err(PlacementError::InvalidRequest(m)) if m.contains("selector")
    ));

    let mut far = good.clone();
    far.rank_offset = u32::MAX - 3;
    assert_eq!(
        far.validate(),
        Err(PlacementError::Overflow("rank offsets"))
    );
    far.rank_offset = u32::MAX - 4;
    assert_eq!(far.validate(), Ok(()));

    let mut many_spares = good.clone();
    many_spares.spares = u32::MAX - 3;
    assert_eq!(
        many_spares.validate(),
        Err(PlacementError::Overflow("GPUs and spares"))
    );
}

#[test]
fn plans_serialize() {
    let job = workload(
        "train",
        WorkloadKind::Training,
        vec![role("a", 2, 1, None, None)],
        any_h100(),
        SparePolicy::NONE,
    );
    let plan = plan_workload(&job).unwrap();
    let json = serde_json::to_value(&plan).unwrap();
    assert_eq!(json["gang"]["workload"], "train");
    assert_eq!(json["gang"]["requests"][0]["role"], "a");
    assert_eq!(json["gang"]["requests"][0]["total_gpus"], 2);

    // A request round-trips on its own.
    let request = gang(plan).requests()[0].clone();
    let text = serde_json::to_string(&request).unwrap();
    assert_eq!(
        serde_json::from_str::<topsched_placement::PlacementRequest>(&text).unwrap(),
        request
    );
}
