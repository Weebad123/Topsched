//! The workload service, in front of a running engine: submissions,
//! withdrawals, reads, listings, resizes and explanations, who may ask
//! for each, and that a preview is exactly what the next cycle places,
//! on GPUs nobody else holds.

mod common;

use std::collections::BTreeSet;

use common::{admin, caller, inference, job, training, user, viewer, Harness, NOW};
use topsched_api::convert::WorkloadPhase;
use topsched_api::pagination::PageRequest;
use topsched_api::service::{Fault, PreviewResult, WorkloadFilters};
use topsched_api::topsched_engine::topsched_core::cycle::decisions::DecisionKind;
use topsched_api::topsched_engine::topsched_store::KvStore;
use topsched_api::topsched_engine::{MirrorView, WorkloadStatus};
use topsched_api::topsched_model::allocation::Allocation;
use topsched_api::topsched_model::constraints::{
    Constraints, GpuSelector, Preferences, SparePolicy,
};
use topsched_api::topsched_model::gpu::GpuModel;
use topsched_api::topsched_model::health::{HealthState, Placeability};
use topsched_api::topsched_model::ids::{GpuId, NodeId, Timestamp, WorkloadId};
use topsched_api::topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_api::{ApiError, Role};

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

/// The allocation workload `id` holds in the engine's view.
fn allocation_of(view: &MirrorView, id: &WorkloadId) -> Option<Allocation> {
    view.snapshot
        .allocations()
        .values()
        .find(|allocation| allocation.workload() == id)
        .cloned()
}

/// What a preview may take: GPUs nobody holds, that may be placed on,
/// of the model asked for, each once, ranks numbered from zero.
fn assert_safe(view: &MirrorView, preview: &PreviewResult, workload: &Workload) {
    assert!(preview.placeable, "{preview:?}");
    assert!(preview.reasons.is_empty());
    let ranks: Vec<u32> = preview.ranks.iter().map(|rank| rank.rank).collect();
    assert_eq!(ranks, (0..ranks.len() as u32).collect::<Vec<_>>());
    assert_eq!(preview.ranks.len() as u32, workload.total_gpus());
    let rank_gpus: BTreeSet<GpuId> = preview.ranks.iter().map(|rank| rank.gpu).collect();
    assert_eq!(rank_gpus.len(), preview.ranks.len(), "a GPU runs two ranks");
    for spare in &preview.spares {
        assert!(!rank_gpus.contains(spare), "spare {spare} also runs a rank");
    }
    for gpu in preview.gpus() {
        assert!(
            view.snapshot.occupancy(gpu).is_free(),
            "GPU {gpu} is taken: {:?}",
            view.snapshot.occupancy(gpu)
        );
        let (placeable, _) = view.snapshot.gpu_health(gpu);
        assert_ne!(placeable, Placeability::Excluded, "GPU {gpu} is excluded");
        let found = view.topology.gpu(gpu).expect("a GPU of the topology");
        assert_eq!(found.spec.model(), &GpuModel::H100Sxm);
    }
    let scope = preview.scope.expect("a scope");
    let inside: BTreeSet<GpuId> = view.topology.gpus_in(scope).iter().copied().collect();
    assert!(rank_gpus.is_subset(&inside), "ranks outside the scope");
    let score = preview.score.as_ref().expect("a score");
    assert_eq!(
        score.total,
        score.terms.values().copied().sum::<u64>().max(score.total)
    );
}

/// No GPU is held by two allocations, and the claims agree.
fn assert_disjoint(view: &MirrorView) {
    let mut seen = BTreeSet::new();
    for allocation in view.snapshot.allocations().values() {
        for gpu in allocation.gpus() {
            assert!(seen.insert(gpu), "GPU {gpu} is held twice");
        }
    }
    assert!(
        view.claim_mismatches().is_empty(),
        "{:?}",
        view.claim_mismatches()
    );
}

/// Previews `workload`, checks the preview is safe, submits it, lets
/// the engine place it and checks it was placed exactly as previewed.
async fn preview_then_place(h: &Harness, workload: Workload) -> Allocation {
    h.settle().await;
    let view = h.state.view();
    let preview = h
        .services
        .workloads
        .preview(&viewer(), workload.clone())
        .await
        .unwrap();
    assert_safe(&view, &preview, &workload);
    let id = workload.id().clone();
    h.services.workloads.submit(&user(), workload).unwrap();
    let handle = h.handle.clone();
    h.drive_until(&format!("{id} is placed"), || {
        allocation_of(&handle.mirror_view(), &id).is_some()
    })
    .await;
    let placed = allocation_of(&h.handle.mirror_view(), &id).unwrap();
    assert_eq!(
        placed.ranks(),
        preview.ranks.as_slice(),
        "{id}: ranks differ from the preview"
    );
    assert_eq!(
        placed.spares(),
        preview.spares.as_slice(),
        "{id}: spares differ"
    );
    // The decision records the scope and score the preview showed.
    let decision = h.handle.explain(&id).expect("a decision");
    assert_eq!(decision.kind, DecisionKind::Placed);
    assert_eq!(decision.scope, preview.scope, "{id}: scope differs");
    assert_eq!(
        decision.score.as_ref(),
        preview.score.as_ref(),
        "{id}: score differs"
    );
    assert_disjoint(&h.handle.mirror_view());
    placed
}

// ---------------------------------------------------------------------
// Preview fidelity and safety
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_preview_is_what_the_next_cycle_places_gangs_and_replicas() {
    let h = Harness::start("node-a");
    h.lead().await;
    let mut held = BTreeSet::new();
    // One after another, each on what the ones before left free.
    // The whole-node gang first: once smaller workloads have spread
    // over the nodes, no NVLink domain is left whole for it, and the
    // preview rightly says so.
    let workloads = [
        training("train-b", 1, 8),
        training("train-a", 2, 4),
        inference("serve-a", 3, 2, 1, 6),
        job("batch-a", 5),
        inference("serve-b", 2, 1, 1, 4),
    ];
    for workload in workloads {
        let placed = preview_then_place(&h, workload).await;
        for gpu in placed.gpus() {
            assert!(held.insert(gpu), "GPU {gpu} was given twice");
        }
    }
    assert_eq!(held.len(), 8 + 6 + 5 + 8 + 2);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_preview_avoids_gpus_that_are_down_and_so_does_the_cycle() {
    let h = Harness::start("node-a");
    h.lead().await;
    // A node down and two GPUs of another quarantined.
    let (node, node0): (NodeId, Vec<GpuId>) = {
        let view = h.state.view();
        let node = view.topology.nodes().next().unwrap();
        (node.id(), node.gpus().to_vec())
    };
    h.services
        .admin
        .inject_fault(&admin(), Fault::NodeDown { node })
        .unwrap();
    let mut down: BTreeSet<GpuId> = node0.iter().copied().collect();
    for gpu in [GpuId::new(9), GpuId::new(10)] {
        h.services
            .admin
            .inject_fault(
                &admin(),
                Fault::GpuFault {
                    gpu,
                    state: HealthState::Quarantined,
                    reason: "xid 79".into(),
                },
            )
            .unwrap();
        down.insert(gpu);
    }
    h.settle().await;
    let view = h.state.view();
    for &gpu in &[GpuId::new(9), GpuId::new(10)] {
        assert_eq!(view.snapshot.gpu_health(gpu).0, Placeability::Excluded);
    }
    for workload in [training("t1", 2, 8), job("j1", 6)] {
        let placed = preview_then_place(&h, workload).await;
        let taken: BTreeSet<GpuId> = placed.gpus().into_iter().collect();
        assert!(
            taken.is_disjoint(&down),
            "placed on a GPU that is down: {taken:?}"
        );
    }
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_preview_changes_nothing_and_answers_the_same_every_time() {
    let h = Harness::start("node-a");
    h.lead().await;
    preview_then_place(&h, training("first", 1, 8)).await;
    h.settle().await;
    let revision = h.store.current_revision();
    let view = h.state.view();

    let workload = training("probe", 2, 4);
    let mut previews = Vec::new();
    let mut tasks = Vec::new();
    for _ in 0..16 {
        let service = h.services.workloads.clone();
        let workload = workload.clone();
        tasks.push(tokio::spawn(async move {
            service.preview(&viewer(), workload).await.unwrap()
        }));
    }
    for task in tasks {
        previews.push(task.await.unwrap());
    }
    assert!(previews.windows(2).all(|pair| pair[0] == pair[1]));
    assert_safe(&view, &previews[0], &workload);
    // Nothing was written or taken.
    assert_eq!(h.store.current_revision(), revision);
    let after = h.state.view();
    assert_eq!(after.revision(), view.revision());
    for gpu in previews[0].gpus() {
        assert!(after.snapshot.occupancy(gpu).is_free());
    }
    assert!(h.services.workloads.get(&viewer(), &wid("probe")).is_err());
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_cannot_fit_previews_unplaceable_and_waits() {
    let h = Harness::start("node-a");
    h.lead().await;
    // More than the cluster has.
    let huge = training("huge", 5, 8);
    let preview = h.services.workloads.preview(&viewer(), huge).await.unwrap();
    assert!(!preview.placeable);
    assert!(preview.ranks.is_empty() && preview.spares.is_empty());
    assert!(preview.score.is_none() && preview.scope.is_none());
    assert!(!preview.reasons.is_empty());

    // The cluster full: nothing more fits, and nothing is placed.
    preview_then_place(&h, training("fill-a", 2, 8)).await;
    preview_then_place(&h, training("fill-b", 2, 8)).await;
    h.settle().await;
    let one = job("one-more", 1);
    let preview = h
        .services
        .workloads
        .preview(&viewer(), one.clone())
        .await
        .unwrap();
    assert!(!preview.placeable, "{preview:?}");
    assert!(!preview.reasons.is_empty());
    h.services.workloads.submit(&user(), one).unwrap();
    let (state, id) = (h.state.clone(), wid("one-more"));
    h.drive_until("one-more was tried", || {
        matches!(
            state.view().records.get(&id),
            Some((record, _)) if matches!(&record.status, WorkloadStatus::Pending(entry) if entry.attempts > 0)
        )
    })
    .await;
    assert!(allocation_of(&h.state.view(), &id).is_none());
    let (record, revision) = h.services.workloads.get(&viewer(), &id).unwrap();
    let view = h.services.workloads.view_of(&record, revision);
    assert_eq!(view.status.phase, WorkloadPhase::Pending);
    assert!(view.status.attempts > 0);
    assert!(!view.status.last_reasons.is_empty());
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_workload_that_cannot_be_planned_is_an_invalid_argument() {
    let h = Harness::start("node-a");
    // Inference is placed replica by replica, from one role set only.
    let two_sets = Workload::new(
        wid("split"),
        common::tenant_id("acme"),
        "research".parse().unwrap(),
        "a".parse().unwrap(),
        "normal".parse().unwrap(),
        WorkloadKind::Inference,
        vec![
            RoleSet::new("prefill", 1, 1, None, None).unwrap(),
            RoleSet::new("decode", 1, 1, None, None).unwrap(),
        ],
        Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        Timestamp::from_millis(NOW),
    )
    .unwrap();
    let result = h.services.workloads.preview(&viewer(), two_sets).await;
    assert!(
        matches!(&result, Err(ApiError::InvalidArgument { path, .. }) if path == "workload"),
        "{result:?}"
    );
    h.stop().await;
}

// ---------------------------------------------------------------------
// Submit, get, list
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_submission_is_stamped_with_the_engines_clock() {
    let h = Harness::start("node-a");
    h.clock
        .advance(topsched_api::topsched_model::ids::DurationMs::from_millis(
            4_321,
        ));
    let now = h.state.now();
    let mut workload = job("w1", 2);
    // Whatever the client says, the server's clock decides.
    workload = Workload::new(
        workload.id().clone(),
        workload.tenant().clone(),
        workload.project().clone(),
        workload.queue().clone(),
        workload.priority_class().clone(),
        workload.kind(),
        workload.role_sets().to_vec(),
        workload.constraints().clone(),
        workload.preferences().clone(),
        workload.spares(),
        *workload.lifecycle(),
        Timestamp::from_millis(1),
    )
    .unwrap();
    let (id, revision) = h.services.workloads.submit(&user(), workload).unwrap();
    assert_eq!(id, wid("w1"));
    let (record, stored) = h.services.workloads.get(&viewer(), &id).unwrap();
    assert_eq!(stored, revision);
    assert_eq!(record.spec.submitted_at(), now);
    let view = h.services.workloads.view_of(&record, stored);
    assert_eq!(view.status.phase, WorkloadPhase::Pending);
    assert_eq!(view.status.pending_since, Some(now));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn submissions_the_cluster_refuses_say_why() {
    let h = Harness::start("node-a");
    let service = &h.services.workloads;
    service.submit(&user(), job("w1", 1)).unwrap();
    assert_eq!(
        service.submit(&user(), job("w1", 2)),
        Err(ApiError::already_exists("workload", "w1"))
    );
    // A queue the cluster does not have.
    let nowhere = Workload::new(
        wid("lost"),
        common::tenant_id("acme"),
        "research".parse().unwrap(),
        "nowhere".parse().unwrap(),
        "normal".parse().unwrap(),
        WorkloadKind::Batch,
        vec![RoleSet::new("worker", 1, 1, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        Timestamp::from_millis(NOW),
    )
    .unwrap();
    let result = service.submit(&user(), nowhere);
    assert!(
        matches!(&result, Err(ApiError::FailedPrecondition { message, .. }) if message.contains("nowhere")),
        "{result:?}"
    );
    assert_eq!(
        service.get(&viewer(), &wid("lost")),
        Err(ApiError::not_found("workload", "lost"))
    );
    // A stopping engine takes nothing.
    h.handle.shutdown().await;
    let result = service.submit(&user(), job("late", 1));
    assert!(
        matches!(result, Err(ApiError::Unavailable { .. })),
        "{result:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_users_of_the_workloads_tenant_may_submit() {
    let h = Harness::start("node-a");
    let service = &h.services.workloads;
    let denied = Err(ApiError::PermissionDenied {
        required: Role::User,
    });
    assert_eq!(service.submit(&viewer(), job("v", 1)).map(|_| ()), denied);
    assert_eq!(
        service
            .submit(&caller(Role::User, Some(&["globex"])), job("g", 1))
            .map(|_| ()),
        denied
    );
    assert_eq!(
        service
            .submit(&caller(Role::Admin, Some(&["globex"])), job("g", 1))
            .map(|_| ()),
        denied
    );
    // Nothing was written by the refusals.
    for id in ["v", "g"] {
        assert!(service.get(&viewer(), &wid(id)).is_err());
    }
    service
        .submit(&caller(Role::User, Some(&["acme"])), job("a", 1))
        .unwrap();
    service.submit(&admin(), job("b", 1)).unwrap();
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn listings_filter_by_queue_tenant_and_phase_and_page_consistently() {
    let h = Harness::start("node-a");
    h.lead().await;
    let service = &h.services.workloads;
    for n in 0..12 {
        service
            .submit(&user(), job(&format!("w{n:02}"), 1))
            .unwrap();
    }
    // Two of them placed and running, the rest waiting.
    let state = h.state.clone();
    h.drive_until("all twelve are placed", || {
        state.view().snapshot.allocations().len() == 12
    })
    .await;
    service.submit(&user(), job("late", 64)).unwrap();
    h.settle().await;

    let all = |filters: &WorkloadFilters, size: u32| {
        let mut token: Option<String> = None;
        let mut ids = Vec::new();
        loop {
            let page = service
                .list(
                    &viewer(),
                    filters,
                    &PageRequest {
                        page_size: size,
                        token: token.clone(),
                    },
                )
                .unwrap();
            ids.extend(
                page.items
                    .iter()
                    .map(|(record, _)| record.spec.id().to_string()),
            );
            token = page.next_token;
            if token.is_none() {
                return ids;
            }
        }
    };
    let everything: Vec<String> = (0..12)
        .map(|n| format!("w{n:02}"))
        .chain(["late".to_owned()])
        .collect();
    let mut sorted = everything.clone();
    sorted.sort();
    for size in [1, 5, 13, 100] {
        assert_eq!(all(&WorkloadFilters::default(), size), sorted, "{size}");
    }
    let running = WorkloadFilters {
        phases: BTreeSet::from([WorkloadPhase::Running]),
        ..WorkloadFilters::default()
    };
    let pending = WorkloadFilters {
        phases: BTreeSet::from([WorkloadPhase::Pending]),
        ..WorkloadFilters::default()
    };
    assert_eq!(all(&running, 4).len(), 12);
    assert_eq!(all(&pending, 4), vec!["late".to_owned()]);
    let both = WorkloadFilters {
        phases: BTreeSet::from([WorkloadPhase::Running, WorkloadPhase::Pending]),
        ..WorkloadFilters::default()
    };
    assert_eq!(all(&both, 3), sorted);
    let queue_b = WorkloadFilters {
        queue: Some("b".parse().unwrap()),
        ..WorkloadFilters::default()
    };
    assert!(all(&queue_b, 10).is_empty());
    let acme = WorkloadFilters {
        tenant: Some(common::tenant_id("acme")),
        ..WorkloadFilters::default()
    };
    assert_eq!(all(&acme, 7), sorted);

    // A token of one filter is refused with another.
    let first = service
        .list(&viewer(), &running, &PageRequest::of(2))
        .unwrap();
    let result = service.list(
        &viewer(),
        &pending,
        &PageRequest::after(2, first.next_token.clone().unwrap()),
    );
    assert!(matches!(&result, Err(ApiError::InvalidArgument { path, .. }) if path == "page_token"));
    // Phases in any order are the same filters.
    service
        .list(
            &viewer(),
            &running,
            &PageRequest::after(2, first.next_token.unwrap()),
        )
        .unwrap();
    h.stop().await;
}

// ---------------------------------------------------------------------
// Withdraw, resize, explain
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_withdrawal_is_a_signal_and_the_workload_ends_withdrawn() {
    let h = Harness::start("node-a");
    h.lead().await;
    let service = &h.services.workloads;
    service.submit(&user(), job("big", 64)).unwrap();
    h.settle().await;

    // Who may not withdraw learns nothing, not even whether it exists.
    let viewer_denied = Err(ApiError::PermissionDenied {
        required: Role::User,
    });
    assert_eq!(service.withdraw(&viewer(), &wid("big")), viewer_denied);
    assert_eq!(service.withdraw(&viewer(), &wid("ghost")), viewer_denied);
    assert_eq!(
        service.withdraw(&user(), &wid("ghost")),
        Err(ApiError::not_found("workload", "ghost"))
    );
    assert_eq!(
        service.withdraw(&caller(Role::User, Some(&["globex"])), &wid("big")),
        viewer_denied
    );

    service.withdraw(&user(), &wid("big")).unwrap();
    let state = h.state.clone();
    h.drive_until(
        "big has ended",
        || matches!(state.view().records.get(&wid("big")), Some((record, _)) if !record.is_live()),
    )
    .await;
    let (record, revision) = service.get(&viewer(), &wid("big")).unwrap();
    assert_eq!(
        service.view_of(&record, revision).status.phase,
        WorkloadPhase::Withdrawn
    );
    assert!(matches!(
        service.withdraw(&user(), &wid("big")),
        Err(ApiError::FailedPrecondition { .. })
    ));
    let filters = WorkloadFilters {
        phases: BTreeSet::from([WorkloadPhase::Withdrawn]),
        ..WorkloadFilters::default()
    };
    let page = service
        .list(&viewer(), &filters, &PageRequest::first())
        .unwrap();
    assert_eq!(page.items.len(), 1);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_running_inference_is_resized_and_within_its_bounds() {
    let h = Harness::start("node-a");
    h.lead().await;
    let service = &h.services.workloads;
    let placed = preview_then_place(&h, inference("serve", 2, 2, 1, 4)).await;
    assert_eq!(placed.ranks().len(), 4);
    preview_then_place(&h, training("train", 1, 4)).await;
    service
        .submit(&user(), inference("waiting", 64, 1, 1, 64))
        .unwrap();
    h.settle().await;

    assert!(matches!(
        service.resize(&user(), &wid("train"), 2),
        Err(ApiError::FailedPrecondition { message, .. }) if message.contains("inference")
    ));
    assert!(matches!(
        service.resize(&user(), &wid("waiting"), 2),
        Err(ApiError::FailedPrecondition { message, .. }) if message.contains("does not run")
    ));
    assert_eq!(
        service.resize(&user(), &wid("ghost"), 2),
        Err(ApiError::not_found("workload", "ghost"))
    );
    for bad in [0, 5, 100] {
        assert!(
            matches!(
                service.resize(&user(), &wid("serve"), bad),
                Err(ApiError::InvalidArgument { path, .. }) if path == "replicas"
            ),
            "{bad}"
        );
    }
    assert_eq!(
        service.resize(&viewer(), &wid("serve"), 3),
        Err(ApiError::PermissionDenied {
            required: Role::User
        })
    );
    assert_eq!(
        service.resize(&caller(Role::User, Some(&["globex"])), &wid("serve"), 3),
        Err(ApiError::PermissionDenied {
            required: Role::User
        })
    );

    let (_, record_revision) = service.get(&viewer(), &wid("serve")).unwrap();
    let accepted = service.resize(&user(), &wid("serve"), 3).unwrap();
    assert_eq!(accepted, record_revision);
    let state = h.state.clone();
    h.drive_until("serve runs three replicas", || {
        allocation_of(&state.view(), &wid("serve")).is_some_and(|a| a.ranks().len() == 6)
    })
    .await;
    assert_disjoint(&h.state.view());
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explain_gives_the_latest_decision_or_none() {
    let h = Harness::start("node-a");
    h.lead().await;
    let service = &h.services.workloads;
    assert_eq!(
        service.explain(&viewer(), &wid("ghost")),
        Err(ApiError::not_found("workload", "ghost"))
    );
    service.submit(&user(), job("w1", 2)).unwrap();
    h.settle().await;
    // Known, and nothing decided yet.
    if h.handle.explain(&wid("w1")).is_none() {
        assert_eq!(service.explain(&viewer(), &wid("w1")), Ok(None));
    }
    let handle = h.handle.clone();
    h.drive_until("w1 is decided", || handle.explain(&wid("w1")).is_some())
        .await;
    let decision = service.explain(&viewer(), &wid("w1")).unwrap().unwrap();
    assert_eq!(decision.workload, Some(wid("w1")));
    assert_eq!(decision.kind, DecisionKind::Placed);
    h.stop().await;
}
