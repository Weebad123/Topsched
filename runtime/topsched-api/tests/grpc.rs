//! The gRPC transport, served on a loopback socket and called with the
//! generated clients: that every RPC answers as the schema says, and
//! refuses what it should with the status and the `ErrorDetail` it
//! should; who may call what; the health service and reflection; and
//! the request limits.

mod common;

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use tokio::sync::Notify;
use tonic::transport::Channel;
use tonic::{Code, Request, Response, Status};
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::health_client::HealthClient;
use tonic_health::pb::HealthCheckRequest;
use tower::{service_fn, Layer, ServiceExt};

use common::grpc::{config, leading, Admin, Bearer, Scheduler, Served, GLOBEX_USER_TOKEN};
use common::{
    inference, job, training, Harness, ACME_USER_TOKEN, ADMIN_TOKEN, USER_TOKEN, VIEWER_TOKEN,
};
use topsched_api::config::ApiConfig;
use topsched_api::grpc::{LimitLayer, SERVICES};
use topsched_api::topsched_engine::topsched_core::cycle::Signal;
use topsched_api::topsched_engine::topsched_store::KvStore;
use topsched_api::topsched_engine::{CollectingSink, Engine, SharedClock};
use topsched_api::topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_api::topsched_model::ids::{GpuId, Timestamp, WorkloadId};
use topsched_api::topsched_model::tenancy::Project;
use topsched_api::topsched_model::topology::TopologyLevel;
use topsched_api::topsched_proto::prost::Message;
use topsched_api::topsched_proto::v1;
use topsched_api::ApiState;

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

fn message(workload: &topsched_api::topsched_model::workload::Workload) -> v1::Workload {
    v1::Workload::from(workload)
}

fn submit(
    workload: &topsched_api::topsched_model::workload::Workload,
) -> v1::SubmitWorkloadRequest {
    v1::SubmitWorkloadRequest {
        workload: Some(message(workload)),
    }
}

fn page(size: u32, token: &str) -> Option<v1::PageRequest> {
    Some(v1::PageRequest {
        page_size: size,
        page_token: token.to_owned(),
    })
}

/// What a refusal must be: its gRPC code, the kind in its
/// `ErrorDetail`, and the field at fault.
#[track_caller]
fn refused<T: std::fmt::Debug>(
    result: Result<Response<T>, Status>,
    code: Code,
    kind: v1::ErrorCode,
    field_path: &str,
) -> Status {
    let status = result.expect_err("should be refused");
    assert_eq!(status.code(), code, "{status:?}");
    let detail = v1::ErrorDetail::decode(status.details()).expect("an ErrorDetail in the details");
    assert_eq!(detail.code(), kind, "{detail:?}");
    assert_eq!(detail.field_path, field_path, "{detail:?}");
    assert!(!detail.message.is_empty());
    // Every refusal of a handler names its request.
    assert!(
        status.metadata().get("x-request-id").is_some(),
        "{status:?}"
    );
    status
}

#[track_caller]
fn invalid<T: std::fmt::Debug>(result: Result<Response<T>, Status>, field_path: &str) -> Status {
    refused(
        result,
        Code::InvalidArgument,
        v1::ErrorCode::InvalidArgument,
        field_path,
    )
}

#[track_caller]
fn not_found<T: std::fmt::Debug>(result: Result<Response<T>, Status>) -> Status {
    refused(result, Code::NotFound, v1::ErrorCode::NotFound, "")
}

#[track_caller]
fn denied<T: std::fmt::Debug>(result: Result<Response<T>, Status>) -> Status {
    refused(
        result,
        Code::PermissionDenied,
        v1::ErrorCode::Unspecified,
        "",
    )
}

#[track_caller]
fn unauthenticated<T: std::fmt::Debug>(result: Result<Response<T>, Status>) {
    let status = result.expect_err("should be refused");
    assert_eq!(status.code(), Code::Unauthenticated, "{status:?}");
    assert_eq!(status.message(), "authentication required");
    let detail = v1::ErrorDetail::decode(status.details()).unwrap();
    assert_eq!(detail.message, "authentication required");
}

/// Waits, driving the engine, until workload `id` holds an allocation.
async fn placed(h: &Harness, id: &str) {
    let (state, id) = (h.state.clone(), wid(id));
    h.drive_until(&format!("{id} is placed"), || {
        state
            .view()
            .snapshot
            .allocations()
            .values()
            .any(|allocation| allocation.workload() == &id)
    })
    .await;
}

// ---------------------------------------------------------------------
// SchedulerService: every RPC, as it should answer and as it should
// refuse
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn submit_and_get_workload() {
    let (h, served) = leading("node-a").await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;
    let mut viewer = served.scheduler(Some(VIEWER_TOKEN)).await;

    // Whatever the client says of when it was submitted, the server's
    // clock decides.
    let mut request = submit(&job("w1", 2));
    request.workload.as_mut().unwrap().submitted_at_ms = 1;
    let response = user.submit_workload(request).await.unwrap();
    assert!(response.metadata().get("x-request-id").is_some());
    let submitted = response.into_inner();
    assert_eq!(submitted.workload_id, "w1");
    assert!(submitted.revision > 0);

    let got = viewer
        .get_workload(v1::GetWorkloadRequest {
            workload_id: "w1".into(),
        })
        .await
        .unwrap()
        .into_inner()
        .view
        .expect("a view");
    let spec = got.spec.as_ref().expect("a spec");
    assert_eq!(spec.id, "w1");
    assert_eq!(spec.submitted_at_ms, h.state.now().as_millis());
    assert!(got.revision >= submitted.revision);
    let status = got.status.expect("a status");
    assert!(
        [v1::WorkloadPhase::Pending, v1::WorkloadPhase::Running].contains(&status.phase()),
        "{status:?}"
    );

    // Refusals.
    invalid(
        user.submit_workload(v1::SubmitWorkloadRequest { workload: None })
            .await,
        "workload",
    );
    let mut bad = submit(&job("w2", 2));
    bad.workload.as_mut().unwrap().id = "Not An Id".into();
    invalid(user.submit_workload(bad).await, "workload.id");
    let mut no_roles = submit(&job("w2", 2));
    no_roles.workload.as_mut().unwrap().role_sets.clear();
    let status = user.submit_workload(no_roles).await.unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        v1::ErrorDetail::decode(status.details())
            .unwrap()
            .field_path
            .starts_with("workload.role_sets"),
        "{status:?}"
    );
    refused(
        user.submit_workload(submit(&job("w1", 4))).await,
        Code::AlreadyExists,
        v1::ErrorCode::AlreadyExists,
        "",
    );
    let mut nowhere = submit(&job("w3", 1));
    nowhere.workload.as_mut().unwrap().queue_id = "nowhere".into();
    refused(
        user.submit_workload(nowhere).await,
        Code::FailedPrecondition,
        v1::ErrorCode::FailedPrecondition,
        "",
    );
    // A viewer may not submit, and is not told what is wrong with what
    // it sent; a user of another tenant may not submit for this one.
    denied(viewer.submit_workload(submit(&job("w4", 1))).await);
    denied(
        viewer
            .submit_workload(v1::SubmitWorkloadRequest { workload: None })
            .await,
    );
    let mut globex = served.scheduler(Some(GLOBEX_USER_TOKEN)).await;
    denied(globex.submit_workload(submit(&job("w4", 1))).await);
    let mut acme = served.scheduler(Some(ACME_USER_TOKEN)).await;
    acme.submit_workload(submit(&job("w4", 1))).await.unwrap();

    not_found(
        viewer
            .get_workload(v1::GetWorkloadRequest {
                workload_id: "ghost".into(),
            })
            .await,
    );
    invalid(
        viewer
            .get_workload(v1::GetWorkloadRequest {
                workload_id: "Not An Id".into(),
            })
            .await,
        "workload_id",
    );
    invalid(
        viewer
            .get_workload(v1::GetWorkloadRequest {
                workload_id: String::new(),
            })
            .await,
        "workload_id",
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_workloads() {
    let (h, served) = leading("node-a").await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;
    let mut viewer = served.scheduler(Some(VIEWER_TOKEN)).await;
    for n in 0..7 {
        user.submit_workload(submit(&job(&format!("w{n}"), 1)))
            .await
            .unwrap();
    }
    placed(&h, "w6").await;
    user.submit_workload(submit(&job("waiting", 64)))
        .await
        .unwrap();
    h.settle().await;

    // Page by page, to the end: every workload once, in ID order.
    let mut ids = Vec::new();
    let mut token = String::new();
    let mut pages = 0;
    loop {
        let response = viewer
            .list_workloads(v1::ListWorkloadsRequest {
                page: page(3, &token),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        assert!(response.workloads.len() <= 3);
        ids.extend(
            response
                .workloads
                .iter()
                .map(|view| view.spec.as_ref().unwrap().id.clone()),
        );
        pages += 1;
        token = response.page.expect("page info").next_page_token;
        if token.is_empty() {
            break;
        }
    }
    let mut expected: Vec<String> = (0..7).map(|n| format!("w{n}")).collect();
    expected.push("waiting".into());
    assert_eq!(ids, expected);
    assert!(pages >= 3);

    // Filters.
    let list = |request: v1::ListWorkloadsRequest| {
        let mut viewer = viewer.clone();
        async move { viewer.list_workloads(request).await }
    };
    let running = list(v1::ListWorkloadsRequest {
        phases: vec![v1::WorkloadPhase::Running as i32],
        ..Default::default()
    })
    .await
    .unwrap()
    .into_inner();
    assert_eq!(running.workloads.len(), 7);
    for view in &running.workloads {
        let status = view.status.as_ref().unwrap();
        assert_eq!(status.phase(), v1::WorkloadPhase::Running);
        assert!(status.allocation_id.is_some() && status.started_at_ms.is_some());
    }
    let pending = list(v1::ListWorkloadsRequest {
        phases: vec![v1::WorkloadPhase::Pending as i32],
        queue_id: Some("a".into()),
        tenant_id: Some("acme".into()),
        ..Default::default()
    })
    .await
    .unwrap()
    .into_inner();
    assert_eq!(pending.workloads.len(), 1);
    assert_eq!(pending.workloads[0].spec.as_ref().unwrap().id, "waiting");
    let none = list(v1::ListWorkloadsRequest {
        queue_id: Some("b".into()),
        ..Default::default()
    })
    .await
    .unwrap()
    .into_inner();
    assert!(none.workloads.is_empty());
    assert_eq!(none.page.unwrap().next_page_token, "");

    // Refusals, each at the field of the request.
    invalid(
        list(v1::ListWorkloadsRequest {
            page: page(3, "not-a-token"),
            ..Default::default()
        })
        .await,
        "page.page_token",
    );
    invalid(
        list(v1::ListWorkloadsRequest {
            page: page(1_000_000, ""),
            ..Default::default()
        })
        .await,
        "page.page_size",
    );
    invalid(
        list(v1::ListWorkloadsRequest {
            phases: vec![v1::WorkloadPhase::Running as i32, 0],
            ..Default::default()
        })
        .await,
        "phases[1]",
    );
    invalid(
        list(v1::ListWorkloadsRequest {
            phases: vec![77],
            ..Default::default()
        })
        .await,
        "phases[0]",
    );
    invalid(
        list(v1::ListWorkloadsRequest {
            phases: vec![v1::WorkloadPhase::Running as i32; 2],
            ..Default::default()
        })
        .await,
        "phases[1]",
    );
    invalid(
        list(v1::ListWorkloadsRequest {
            queue_id: Some("Not A Queue".into()),
            ..Default::default()
        })
        .await,
        "queue_id",
    );
    // A token of one listing is refused in another.
    let first = list(v1::ListWorkloadsRequest {
        page: page(2, ""),
        ..Default::default()
    })
    .await
    .unwrap()
    .into_inner();
    invalid(
        list(v1::ListWorkloadsRequest {
            page: page(2, &first.page.unwrap().next_page_token),
            queue_id: Some("a".into()),
            ..Default::default()
        })
        .await,
        "page.page_token",
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn withdraw_resize_and_explain() {
    let (h, served) = leading("node-a").await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;
    let mut viewer = served.scheduler(Some(VIEWER_TOKEN)).await;
    user.submit_workload(submit(&inference("serve", 2, 2, 1, 4)))
        .await
        .unwrap();
    placed(&h, "serve").await;
    user.submit_workload(submit(&training("train", 1, 4)))
        .await
        .unwrap();
    placed(&h, "train").await;
    user.submit_workload(submit(&job("big", 64))).await.unwrap();
    h.settle().await;

    // Explain: the latest decision, or that there is no such workload.
    let explained = viewer
        .explain(v1::ExplainRequest {
            workload_id: "train".into(),
        })
        .await
        .unwrap()
        .into_inner()
        .latest
        .expect("a decision");
    assert_eq!(explained.kind(), v1::DecisionKind::Placed);
    assert_eq!(explained.workload_id.as_deref(), Some("train"));
    assert!(explained.score.is_some());
    not_found(
        viewer
            .explain(v1::ExplainRequest {
                workload_id: "ghost".into(),
            })
            .await,
    );
    invalid(
        viewer
            .explain(v1::ExplainRequest {
                workload_id: "?".into(),
            })
            .await,
        "workload_id",
    );

    // Resize: running inference alone, within its bounds.
    let resize = |id: &str, replicas: u32| v1::ResizeWorkloadRequest {
        workload_id: id.to_owned(),
        replicas,
    };
    let accepted = user
        .resize_workload(resize("serve", 3))
        .await
        .unwrap()
        .into_inner();
    assert!(accepted.revision > 0);
    let state = h.state.clone();
    h.drive_until("serve runs three replicas", || {
        state
            .view()
            .snapshot
            .allocations()
            .values()
            .any(|a| a.workload() == &wid("serve") && a.ranks().len() == 6)
    })
    .await;
    invalid(user.resize_workload(resize("serve", 9)).await, "replicas");
    invalid(user.resize_workload(resize("serve", 0)).await, "replicas");
    refused(
        user.resize_workload(resize("train", 2)).await,
        Code::FailedPrecondition,
        v1::ErrorCode::FailedPrecondition,
        "",
    );
    not_found(user.resize_workload(resize("ghost", 2)).await);
    denied(viewer.resize_workload(resize("serve", 2)).await);
    // Not even whether it exists.
    denied(viewer.resize_workload(resize("ghost", 2)).await);
    let mut globex = served.scheduler(Some(GLOBEX_USER_TOKEN)).await;
    denied(globex.resize_workload(resize("serve", 2)).await);

    // Withdraw: a signal; the workload ends withdrawn.
    let withdraw = |id: &str| v1::WithdrawWorkloadRequest {
        workload_id: id.to_owned(),
    };
    denied(viewer.withdraw_workload(withdraw("big")).await);
    denied(globex.withdraw_workload(withdraw("big")).await);
    not_found(user.withdraw_workload(withdraw("ghost")).await);
    invalid(user.withdraw_workload(withdraw("")).await, "workload_id");
    user.withdraw_workload(withdraw("big")).await.unwrap();
    let state = h.state.clone();
    h.drive_until(
        "big has ended",
        || matches!(state.view().records.get(&wid("big")), Some((record, _)) if !record.is_live()),
    )
    .await;
    let view = viewer
        .get_workload(v1::GetWorkloadRequest {
            workload_id: "big".into(),
        })
        .await
        .unwrap()
        .into_inner()
        .view
        .unwrap();
    assert_eq!(view.status.unwrap().phase(), v1::WorkloadPhase::Withdrawn);
    refused(
        user.withdraw_workload(withdraw("big")).await,
        Code::FailedPrecondition,
        v1::ErrorCode::FailedPrecondition,
        "",
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preview_placement() {
    let (h, served) = leading("node-a").await;
    let mut viewer = served.scheduler(Some(VIEWER_TOKEN)).await;
    let preview =
        |workload: &topsched_api::topsched_model::workload::Workload| v1::PreviewPlacementRequest {
            workload: Some(message(workload)),
        };
    let fits = viewer
        .preview_placement(preview(&training("probe", 2, 4)))
        .await
        .unwrap()
        .into_inner();
    assert!(fits.placeable);
    assert_eq!(fits.ranks.len(), 8);
    assert_eq!(
        fits.ranks.iter().map(|rank| rank.rank).collect::<Vec<_>>(),
        (0..8).collect::<Vec<_>>()
    );
    assert!(fits.score.is_some() && fits.scope_domain_id.is_some());
    assert!(fits.reasons.unwrap().reasons.is_empty());
    // The same as the service says, for the same view of the cluster.
    let direct = h
        .services
        .workloads
        .preview(&common::viewer(), training("probe", 2, 4))
        .await
        .unwrap();
    assert_eq!(
        fits.ranks,
        v1::PreviewPlacementResponse::from(&direct).ranks
    );

    let too_big = viewer
        .preview_placement(preview(&training("huge", 5, 8)))
        .await
        .unwrap()
        .into_inner();
    assert!(!too_big.placeable);
    assert!(too_big.ranks.is_empty() && too_big.score.is_none());
    assert!(!too_big.reasons.unwrap().reasons.is_empty());

    invalid(
        viewer
            .preview_placement(v1::PreviewPlacementRequest { workload: None })
            .await,
        "workload",
    );
    let mut bad = preview(&job("x", 1));
    bad.workload.as_mut().unwrap().kind = 0;
    invalid(viewer.preview_placement(bad).await, "workload.kind");
    // Nothing was written by any of it.
    not_found(
        viewer
            .get_workload(v1::GetWorkloadRequest {
                workload_id: "probe".into(),
            })
            .await,
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_and_cluster_status() {
    let (h, served) = leading("node-a").await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;
    let mut viewer = served.scheduler(Some(VIEWER_TOKEN)).await;
    user.submit_workload(submit(&training("fill", 2, 8)))
        .await
        .unwrap();
    placed(&h, "fill").await;
    for id in ["q1", "q2"] {
        user.submit_workload(submit(&job(id, 20))).await.unwrap();
    }
    let state = h.state.clone();
    h.drive_until("two wait in queue a", || {
        state.view().queues.pending_count(&"a".parse().unwrap()) == 2
    })
    .await;

    let queue = viewer
        .get_queue_status(v1::GetQueueStatusRequest {
            queue_id: "a".into(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!((queue.pending, queue.running), (2, 1));
    assert_eq!(queue.usage.len(), 1);
    assert_eq!(
        (
            queue.usage[0].guaranteed,
            queue.usage[0].limit,
            queue.usage[0].in_use
        ),
        (16, 32, 16)
    );
    assert!(queue.usage[0].model.is_some());
    assert_eq!(
        queue
            .order
            .iter()
            .map(|q| (q.workload_id.as_str(), q.position))
            .collect::<Vec<_>>(),
        vec![("q1", 0), ("q2", 1)]
    );
    // The same as the service says.
    let direct = h
        .services
        .cluster
        .queue_status(&common::viewer(), &"a".parse().unwrap())
        .unwrap();
    assert_eq!(queue.standing_bp, direct.standing_bp);
    assert_eq!(queue.reservations.len(), direct.reservations.len());
    not_found(
        viewer
            .get_queue_status(v1::GetQueueStatusRequest {
                queue_id: "nowhere".into(),
            })
            .await,
    );
    invalid(
        viewer
            .get_queue_status(v1::GetQueueStatusRequest {
                queue_id: "No Queue".into(),
            })
            .await,
        "queue_id",
    );

    let handle = h.handle.clone();
    common::until("the status counts the run", || handle.status().running == 1).await;
    let cluster = viewer
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(cluster.leader);
    assert!(cluster.epoch > 0);
    assert!(cluster.mirror_revision > 0);
    assert!(cluster.last_cycle_ms.is_some());
    assert_eq!(cluster.running, 1);
    assert_eq!(cluster.pending, 2);
    assert_eq!(cluster.free_gpus.len(), 1);
    assert_eq!(cluster.free_gpus[0].count, 16);
    let topology = cluster.topology.expect("a summary");
    assert_eq!((topology.gpu_count, topology.node_count), (32, 4));
    h.stop().await;
}

// ---------------------------------------------------------------------
// AdminService: every RPC, as it should answer and as it should refuse
// ---------------------------------------------------------------------

fn bootstrap_request() -> v1::BootstrapRequest {
    v1::BootstrapRequest {
        topology: Some(v1::TopologySpec::from(&common::topology_spec())),
        tenants: common::tenants().iter().map(v1::Tenant::from).collect(),
        projects: vec![v1::Project::from(&Project {
            id: "research".parse().unwrap(),
            tenant: common::tenant_id("acme"),
        })],
        queues: common::queues().iter().map(v1::Queue::from).collect(),
        classes: common::classes()
            .iter()
            .map(v1::PriorityClass::from)
            .collect(),
        policy_toml: String::new(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrap_and_policy() {
    let (h, served) = leading("node-a").await;
    let mut admin = served.admin(Some(ADMIN_TOKEN)).await;

    // The store is bootstrapped already: nothing to write.
    let again = admin
        .bootstrap(bootstrap_request())
        .await
        .unwrap()
        .into_inner();
    assert!(!again.changed);
    assert_eq!(again.revision, h.store.current_revision().get());
    let mut no_topology = bootstrap_request();
    no_topology.topology = None;
    invalid(admin.bootstrap(no_topology).await, "topology");
    let mut bad_policy = bootstrap_request();
    bad_policy.policy_toml = "no_such_setting = 1".into();
    invalid(admin.bootstrap(bad_policy).await, "policy_toml");
    let mut bad_queue = bootstrap_request();
    bad_queue.queues[1].fair_share_weight = 0;
    let status = admin.bootstrap(bad_queue).await.unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        v1::ErrorDetail::decode(status.details())
            .unwrap()
            .field_path
            .starts_with("queues[1]"),
        "{status:?}"
    );
    let mut no_projects = bootstrap_request();
    no_projects.projects.clear();
    invalid(admin.bootstrap(no_projects).await, "queues[0].project_id");
    let mut other_cluster = bootstrap_request();
    other_cluster.topology = Some(v1::TopologySpec::from(
        &topsched_api::topsched_engine::topsched_core::topology::TopologySpec::Generated {
            generator:
                topsched_api::topsched_engine::topsched_core::topology::generators::GeneratorSpec::HgxSuperpod(
                    topsched_api::topsched_engine::topsched_core::topology::generators::HgxSuperpodParams {
                        num_sus: 3,
                        nodes_per_su: 2,
                        ..Default::default()
                    },
                ),
        },
    ));
    refused(
        admin.bootstrap(other_cluster).await,
        Code::FailedPrecondition,
        v1::ErrorCode::FailedPrecondition,
        "",
    );

    // The policy: read, and written by compare-and-swap.
    let policy = admin
        .get_policy(v1::GetPolicyRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!((policy.name.as_str(), policy.version), ("default", 1));
    assert!(policy.policy_toml.contains("tie_shuffle"));
    assert_ne!(policy.fingerprint, 0);
    let set = |version: u32, toml: &str, expected: Option<u64>| v1::SetPolicyRequest {
        name: "default".into(),
        version,
        policy_toml: toml.to_owned(),
        expected_revision: expected,
    };
    let written = admin
        .set_policy(set(2, "", None))
        .await
        .unwrap()
        .into_inner();
    assert!(written.revision > 0);
    refused(
        admin.set_policy(set(2, "", None)).await,
        Code::Aborted,
        v1::ErrorCode::Conflict,
        "",
    );
    refused(
        admin
            .set_policy(set(2, "", Some(written.revision - 1)))
            .await,
        Code::Aborted,
        v1::ErrorCode::Conflict,
        "",
    );
    let rewritten = admin
        .set_policy(set(2, "tie_shuffle = true", Some(written.revision)))
        .await
        .unwrap()
        .into_inner();
    assert!(rewritten.revision > written.revision);
    invalid(
        admin.set_policy(set(3, "not = [toml", None)).await,
        "policy_toml",
    );
    invalid(
        admin.set_policy(set(3, "version = 4", None)).await,
        "policy_toml",
    );
    let mut bad_name = set(3, "", None);
    bad_name.name = "Bad Name!".into();
    invalid(admin.set_policy(bad_name).await, "name");

    // The metrics are the engine's.
    let metrics = admin
        .get_metrics(v1::GetMetricsRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(
        metrics.prometheus_text.contains("topsched_"),
        "{}",
        metrics.prometheus_text
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn topology_domains_allocations_and_reservations() {
    let (h, served) = leading("node-a").await;
    let mut admin = served.admin(Some(ADMIN_TOKEN)).await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;
    for n in 0..4 {
        user.submit_workload(submit(&job(&format!("w{n}"), 2)))
            .await
            .unwrap();
    }
    placed(&h, "w3").await;
    h.settle().await;

    // The topology, page by page.
    let mut domains = Vec::new();
    let mut token = String::new();
    loop {
        let response = admin
            .get_topology(v1::GetTopologyRequest {
                level: None,
                page: page(4, &token),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(response.summary.as_ref().unwrap().gpu_count, 32);
        assert!(response.domains.len() <= 4);
        domains.extend(response.domains.iter().map(|domain| domain.id));
        token = response.page.unwrap().next_page_token;
        if token.is_empty() {
            break;
        }
    }
    let view = h.state.view();
    let mut expected: Vec<u32> = view.topology.domains().map(|d| d.id().get()).collect();
    expected.sort_unstable();
    assert_eq!(domains, expected);
    let nodes = admin
        .get_topology(v1::GetTopologyRequest {
            level: Some(v1::TopologyLevel::Node as i32),
            page: None,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(nodes.domains.len(), 4);
    assert!(nodes
        .domains
        .iter()
        .all(|d| d.level() == v1::TopologyLevel::Node));
    for (level, path) in [(0, "level"), (99, "level")] {
        invalid(
            admin
                .get_topology(v1::GetTopologyRequest {
                    level: Some(level),
                    page: None,
                })
                .await,
            path,
        );
    }
    invalid(
        admin
            .get_topology(v1::GetTopologyRequest {
                level: None,
                page: page(0, "zz"),
            })
            .await,
        "page.page_token",
    );

    // One domain.
    let node = view.topology.domains_at(TopologyLevel::Node)[0];
    let detail = admin
        .get_domain(v1::GetDomainRequest {
            domain_id: node.get(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(detail.domain.as_ref().unwrap().id, node.get());
    assert_eq!(detail.gpus.len(), 8);
    assert!(!detail.uplinks.is_empty());
    assert_eq!(detail.free.len(), 1);
    not_found(
        admin
            .get_domain(v1::GetDomainRequest { domain_id: 9_999 })
            .await,
    );

    // Allocations.
    let list = |request: v1::ListAllocationsRequest| {
        let mut admin = admin.clone();
        async move { admin.list_allocations(request).await }
    };
    let all = list(v1::ListAllocationsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(all.allocations.len(), 4);
    assert_eq!(all.page.unwrap().next_page_token, "");
    let first = list(v1::ListAllocationsRequest {
        page: page(3, ""),
        ..Default::default()
    })
    .await
    .unwrap()
    .into_inner();
    assert_eq!(first.allocations.len(), 3);
    // A listing says the revision of the store it is read at: the
    // store's own when its first page is read.
    let read_at = first.page.as_ref().unwrap().revision;
    assert_eq!(read_at, Some(h.store.current_revision().get()));
    // The store moves on; the pages that follow are still read at
    // the revision of the first, and say so.
    user.submit_workload(submit(&job("later", 2))).await.unwrap();
    assert!(h.store.current_revision().get() > read_at.unwrap());
    let rest = list(v1::ListAllocationsRequest {
        page: page(3, &first.page.unwrap().next_page_token),
        ..Default::default()
    })
    .await
    .unwrap()
    .into_inner();
    assert_eq!(rest.allocations.len(), 1);
    assert_eq!(rest.page.as_ref().unwrap().revision, read_at);
    // A listing begun now is of now.
    let fresh = list(v1::ListAllocationsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(fresh.page.unwrap().revision > read_at);
    let of_w2 = list(v1::ListAllocationsRequest {
        workload_id: Some("w2".into()),
        states: vec![v1::AllocationState::Committed as i32],
        ..Default::default()
    })
    .await
    .unwrap()
    .into_inner();
    assert_eq!(of_w2.allocations.len(), 1);
    assert_eq!(of_w2.allocations[0].workload_id, "w2");
    assert_eq!(of_w2.allocations[0].ranks.len(), 2);
    invalid(
        list(v1::ListAllocationsRequest {
            states: vec![v1::AllocationState::Running as i32, 0],
            ..Default::default()
        })
        .await,
        "states[1]",
    );
    invalid(
        list(v1::ListAllocationsRequest {
            states: vec![v1::AllocationState::Running as i32; 2],
            ..Default::default()
        })
        .await,
        "states[1]",
    );
    invalid(
        list(v1::ListAllocationsRequest {
            workload_id: Some("Bad Id".into()),
            ..Default::default()
        })
        .await,
        "workload_id",
    );

    // Reservations.
    let reservations = admin
        .list_reservations(v1::ListReservationsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        reservations.reservations.len(),
        view.snapshot.reservations().len()
    );
    invalid(
        admin
            .list_reservations(v1::ListReservationsRequest {
                states: vec![42],
                ..Default::default()
            })
            .await,
        "states[0]",
    );
    invalid(
        admin
            .list_reservations(v1::ListReservationsRequest {
                page: page(0, "nonsense"),
                ..Default::default()
            })
            .await,
        "page.page_token",
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn signals_health_and_faults() {
    let (h, served) = leading("node-a").await;
    let mut admin = served.admin(Some(ADMIN_TOKEN)).await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;

    // A signal reaches the next cycle.
    user.submit_workload(submit(&job("big", 64))).await.unwrap();
    h.settle().await;
    let signal = Signal::Withdraw {
        workload: wid("big"),
    };
    admin
        .push_signal(v1::PushSignalRequest {
            signal: Some(v1::Signal::from(&signal)),
        })
        .await
        .unwrap();
    let state = h.state.clone();
    h.drive_until(
        "big has ended",
        || matches!(state.view().records.get(&wid("big")), Some((record, _)) if !record.is_live()),
    )
    .await;
    invalid(
        admin
            .push_signal(v1::PushSignalRequest { signal: None })
            .await,
        "signal",
    );
    invalid(
        admin
            .push_signal(v1::PushSignalRequest {
                signal: Some(v1::Signal { kind: None }),
            })
            .await,
        "signal.kind",
    );

    // Health records.
    let record = |gpu: u32| {
        v1::HealthRecord::from(&HealthRecord::new(
            ComponentRef::Gpu(GpuId::new(gpu)),
            HealthState::Degraded,
            RiskScore::new(300).unwrap(),
            vec!["ecc errors".into()],
            Timestamp::from_millis(5),
        ))
    };
    let first = admin
        .set_health(v1::SetHealthRequest {
            record: Some(record(3)),
        })
        .await
        .unwrap()
        .into_inner();
    let second = admin
        .set_health(v1::SetHealthRequest {
            record: Some(record(3)),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(second.revision > first.revision);
    not_found(
        admin
            .set_health(v1::SetHealthRequest {
                record: Some(record(999)),
            })
            .await,
    );
    invalid(
        admin
            .set_health(v1::SetHealthRequest { record: None })
            .await,
        "record",
    );
    let mut stateless = record(3);
    stateless.state = 0;
    invalid(
        admin
            .set_health(v1::SetHealthRequest {
                record: Some(stateless),
            })
            .await,
        "record.state",
    );

    // Faults: one record each.
    use v1::fault_spec::{GpuFault, Kind, LinkDown, NodeDown, PlaneDown, RepairComponent};
    let inject = |kind: Option<Kind>| v1::InjectFaultRequest {
        fault: Some(v1::FaultSpec { kind }),
    };
    let faults = [
        (
            Kind::GpuFault(GpuFault {
                gpu_id: 5,
                state: v1::HealthState::Quarantined as i32,
                reason: "xid 79".into(),
            }),
            v1::HealthState::Quarantined,
        ),
        (
            Kind::LinkDown(LinkDown { link_id: 0 }),
            v1::HealthState::Quarantined,
        ),
        (
            Kind::NodeDown(NodeDown { node_id: 1 }),
            v1::HealthState::Quarantined,
        ),
        (
            Kind::PlaneDown(PlaneDown { plane_id: 2 }),
            v1::HealthState::Quarantined,
        ),
        (
            Kind::RepairComponent(RepairComponent {
                component: Some(v1::ComponentRef::from(ComponentRef::Gpu(GpuId::new(5)))),
            }),
            v1::HealthState::Healthy,
        ),
    ];
    let mut last = second.revision;
    for (kind, state) in faults {
        let response = admin
            .inject_fault(inject(Some(kind.clone())))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(response.applied.len(), 1, "{kind:?}");
        assert_eq!(response.applied[0].state(), state, "{kind:?}");
        assert!(response.revision > last);
        last = response.revision;
    }
    invalid(
        admin
            .inject_fault(v1::InjectFaultRequest { fault: None })
            .await,
        "fault",
    );
    invalid(admin.inject_fault(inject(None)).await, "fault.kind");
    invalid(
        admin
            .inject_fault(inject(Some(Kind::GpuFault(GpuFault {
                gpu_id: 5,
                state: 0,
                reason: String::new(),
            }))))
            .await,
        "fault.gpu_fault.state",
    );
    invalid(
        admin
            .inject_fault(inject(Some(Kind::RepairComponent(RepairComponent {
                component: None,
            }))))
            .await,
        "fault.repair_component.component",
    );
    not_found(
        admin
            .inject_fault(inject(Some(Kind::PlaneDown(PlaneDown { plane_id: 99 }))))
            .await,
    );
    not_found(
        admin
            .inject_fault(inject(Some(Kind::NodeDown(NodeDown { node_id: 400 }))))
            .await,
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn trigger_cycle_on_the_leader_and_on_a_follower() {
    let (h, served) = leading("node-a").await;
    let mut admin = served.admin(Some(ADMIN_TOKEN)).await;
    let before = h.handle.status().last_cycle.map_or(0, |cycle| cycle.number);
    let response = admin
        .trigger_cycle(v1::TriggerCycleRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(response.accepted);
    let handle = h.handle.clone();
    h.drive_until("a cycle ran", || {
        handle
            .status()
            .last_cycle
            .is_some_and(|cycle| cycle.number > before)
    })
    .await;

    // A second engine on the same store follows, and says so.
    let follower = Engine::start(
        common::engine_config("node-b"),
        h.store.clone(),
        h.clock.clone() as SharedClock,
        Arc::new(CollectingSink::new()),
    )
    .unwrap();
    let state = ApiState::new(follower.clone(), h.store.clone(), config("node-b")).unwrap();
    let following = Served::start(state).await;
    let mut admin_b = following.admin(Some(ADMIN_TOKEN)).await;
    let status = refused(
        admin_b.trigger_cycle(v1::TriggerCycleRequest {}).await,
        Code::Unavailable,
        v1::ErrorCode::NotLeader,
        "",
    );
    assert_eq!(status.message(), "not the leader");
    // What does not need the lead is answered by a follower too.
    let mut viewer_b = following.scheduler(Some(VIEWER_TOKEN)).await;
    let cluster = viewer_b
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(!cluster.leader);
    follower.shutdown().await;
    h.stop().await;
}

// ---------------------------------------------------------------------
// Who may call what
// ---------------------------------------------------------------------

/// Calls every RPC of the scheduler's service that is not a stream,
/// with requests that would be answered, and returns what each said.
async fn every_scheduler_rpc(client: &mut Scheduler) -> Vec<(&'static str, Result<(), Status>)> {
    let id = || "w1".to_owned();
    vec![
        (
            "SubmitWorkload",
            client
                .submit_workload(submit(&job("fresh", 1)))
                .await
                .map(|_| ()),
        ),
        (
            "WithdrawWorkload",
            client
                .withdraw_workload(v1::WithdrawWorkloadRequest { workload_id: id() })
                .await
                .map(|_| ()),
        ),
        (
            "GetWorkload",
            client
                .get_workload(v1::GetWorkloadRequest { workload_id: id() })
                .await
                .map(|_| ()),
        ),
        (
            "ListWorkloads",
            client
                .list_workloads(v1::ListWorkloadsRequest::default())
                .await
                .map(|_| ()),
        ),
        (
            "ResizeWorkload",
            client
                .resize_workload(v1::ResizeWorkloadRequest {
                    workload_id: id(),
                    replicas: 1,
                })
                .await
                .map(|_| ()),
        ),
        (
            "PreviewPlacement",
            client
                .preview_placement(v1::PreviewPlacementRequest {
                    workload: Some(message(&job("probe", 1))),
                })
                .await
                .map(|_| ()),
        ),
        (
            "Explain",
            client
                .explain(v1::ExplainRequest { workload_id: id() })
                .await
                .map(|_| ()),
        ),
        (
            "GetQueueStatus",
            client
                .get_queue_status(v1::GetQueueStatusRequest {
                    queue_id: "a".into(),
                })
                .await
                .map(|_| ()),
        ),
        (
            "GetClusterStatus",
            client
                .get_cluster_status(v1::GetClusterStatusRequest {})
                .await
                .map(|_| ()),
        ),
        (
            "WatchNotices",
            client
                .watch_notices(v1::WatchNoticesRequest { from_cycle: None })
                .await
                .map(|_| ()),
        ),
        (
            "WatchDecisions",
            client
                .watch_decisions(v1::WatchDecisionsRequest {
                    workload_id: None,
                    from_cycle: None,
                })
                .await
                .map(|_| ()),
        ),
    ]
}

/// Calls every RPC of the administrator's service.
async fn every_admin_rpc(client: &mut Admin) -> Vec<(&'static str, Result<(), Status>)> {
    let health = v1::HealthRecord::from(&HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(0)),
        HealthState::Suspect,
        RiskScore::MIN,
        Vec::new(),
        Timestamp::from_millis(1),
    ));
    vec![
        (
            "Bootstrap",
            client.bootstrap(bootstrap_request()).await.map(|_| ()),
        ),
        (
            "GetTopology",
            client
                .get_topology(v1::GetTopologyRequest::default())
                .await
                .map(|_| ()),
        ),
        (
            "GetTopologySpec",
            client
                .get_topology_spec(v1::GetTopologySpecRequest {})
                .await
                .map(|_| ()),
        ),
        (
            "GetDomain",
            client
                .get_domain(v1::GetDomainRequest { domain_id: 0 })
                .await
                .map(|_| ()),
        ),
        (
            "ListAllocations",
            client
                .list_allocations(v1::ListAllocationsRequest::default())
                .await
                .map(|_| ()),
        ),
        (
            "ListReservations",
            client
                .list_reservations(v1::ListReservationsRequest::default())
                .await
                .map(|_| ()),
        ),
        (
            "PushSignal",
            client
                .push_signal(v1::PushSignalRequest {
                    signal: Some(v1::Signal::from(&Signal::JobFinished {
                        workload: wid("ghost"),
                    })),
                })
                .await
                .map(|_| ()),
        ),
        (
            "SetHealth",
            client
                .set_health(v1::SetHealthRequest {
                    record: Some(health),
                })
                .await
                .map(|_| ()),
        ),
        (
            "InjectFault",
            client
                .inject_fault(v1::InjectFaultRequest {
                    fault: Some(v1::FaultSpec {
                        kind: Some(v1::fault_spec::Kind::LinkDown(v1::fault_spec::LinkDown {
                            link_id: 0,
                        })),
                    }),
                })
                .await
                .map(|_| ()),
        ),
        (
            "TriggerCycle",
            client
                .trigger_cycle(v1::TriggerCycleRequest {})
                .await
                .map(|_| ()),
        ),
        (
            "GetPolicy",
            client.get_policy(v1::GetPolicyRequest {}).await.map(|_| ()),
        ),
        (
            "SetPolicy",
            client
                .set_policy(v1::SetPolicyRequest {
                    name: "spare".into(),
                    version: 1,
                    policy_toml: String::new(),
                    expected_revision: None,
                })
                .await
                .map(|_| ()),
        ),
        (
            "GetMetrics",
            client
                .get_metrics(v1::GetMetricsRequest {})
                .await
                .map(|_| ()),
        ),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_rpc_needs_a_token_and_the_role_its_operation_asks_for() {
    let (h, served) = leading("node-a").await;
    // Something for the calls to be about.
    let mut user = served.scheduler(Some(USER_TOKEN)).await;
    user.submit_workload(submit(&inference("w1", 1, 1, 1, 2)))
        .await
        .unwrap();
    placed(&h, "w1").await;
    h.settle().await;
    let revision = h.store.current_revision();

    // No token, a token nobody knows, and the hash of a real one: not
    // one RPC of the 23 answers.
    let hash = common::sha256_hex(ADMIN_TOKEN);
    for token in [None, Some("no-such-token"), Some(hash.as_str())] {
        let results = every_scheduler_rpc(&mut served.scheduler(token).await).await;
        assert_eq!(results.len(), 11);
        for (rpc, result) in results {
            let status = result.expect_err(rpc);
            assert_eq!(status.code(), Code::Unauthenticated, "{rpc}: {status:?}");
        }
        let results = every_admin_rpc(&mut served.admin(token).await).await;
        assert_eq!(results.len(), 13);
        for (rpc, result) in results {
            let status = result.expect_err(rpc);
            assert_eq!(status.code(), Code::Unauthenticated, "{rpc}: {status:?}");
        }
    }
    unauthenticated(
        served
            .scheduler(None)
            .await
            .get_cluster_status(v1::GetClusterStatusRequest {})
            .await,
    );

    // A viewer: the scheduler's reads, and nothing else.
    let writes = ["SubmitWorkload", "WithdrawWorkload", "ResizeWorkload"];
    for (rpc, result) in every_scheduler_rpc(&mut served.scheduler(Some(VIEWER_TOKEN)).await).await
    {
        if writes.contains(&rpc) {
            let status = result.expect_err(rpc);
            assert_eq!(status.code(), Code::PermissionDenied, "{rpc}: {status:?}");
            assert!(status.message().contains("user role"), "{rpc}: {status:?}");
        } else {
            result.unwrap_or_else(|status| panic!("{rpc}: {status:?}"));
        }
    }
    // Neither a viewer nor a user, of every tenant or of one, calls a
    // single RPC of the administrator's.
    for token in [VIEWER_TOKEN, USER_TOKEN, ACME_USER_TOKEN, GLOBEX_USER_TOKEN] {
        for (rpc, result) in every_admin_rpc(&mut served.admin(Some(token)).await).await {
            let status = result.expect_err(rpc);
            assert_eq!(
                status.code(),
                Code::PermissionDenied,
                "{token} {rpc}: {status:?}"
            );
            assert!(status.message().contains("admin role"), "{rpc}: {status:?}");
        }
    }
    // A user of another tenant: reads, and no write for this one.
    for (rpc, result) in
        every_scheduler_rpc(&mut served.scheduler(Some(GLOBEX_USER_TOKEN)).await).await
    {
        if writes.contains(&rpc) {
            let status = result.expect_err(rpc);
            assert_eq!(status.code(), Code::PermissionDenied, "{rpc}: {status:?}");
        } else {
            result.unwrap_or_else(|status| panic!("{rpc}: {status:?}"));
        }
    }
    // None of the refusals wrote anything.
    assert_eq!(h.store.current_revision(), revision);

    // The administrator: all 23.
    for (rpc, result) in every_admin_rpc(&mut served.admin(Some(ADMIN_TOKEN)).await).await {
        result.unwrap_or_else(|status| panic!("{rpc}: {status:?}"));
    }
    for (rpc, result) in every_scheduler_rpc(&mut served.scheduler(Some(ADMIN_TOKEN)).await).await {
        result.unwrap_or_else(|status| panic!("{rpc}: {status:?}"));
    }
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_handler_without_a_principal_is_unauthenticated() {
    // The services alone, with no layer in front: nothing put a
    // principal into the request.
    use topsched_api::grpc::{AdminApi, SchedulerApi};
    use topsched_api::topsched_proto::v1::admin_service_server::AdminService;
    use topsched_api::topsched_proto::v1::scheduler_service_server::SchedulerService;

    let h = Harness::start_with(config("node-a"));
    let scheduler = SchedulerApi::new(h.state.clone());
    let status = scheduler
        .get_cluster_status(Request::new(v1::GetClusterStatusRequest {}))
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::Unauthenticated);
    assert!(status.metadata().get("x-request-id").is_some());
    let status = scheduler
        .watch_notices(Request::new(v1::WatchNoticesRequest { from_cycle: None }))
        .await
        .err()
        .expect("refused");
    assert_eq!(status.code(), Code::Unauthenticated);
    let admin = AdminApi::new(h.state.clone());
    let status = admin
        .get_metrics(Request::new(v1::GetMetricsRequest {}))
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::Unauthenticated);

    // With one, as the layer leaves it, it answers.
    let mut request = Request::new(v1::GetClusterStatusRequest {});
    request.extensions_mut().insert(common::viewer().principal);
    let response = scheduler.get_cluster_status(request).await.unwrap();
    assert_eq!(response.get_ref().topology.as_ref().unwrap().gpu_count, 32);
    h.stop().await;
}

// ---------------------------------------------------------------------
// Health and reflection
// ---------------------------------------------------------------------

async fn health_of(
    client: &mut HealthClient<Channel>,
    service: &str,
) -> Result<ServingStatus, Code> {
    client
        .check(HealthCheckRequest {
            service: service.to_owned(),
        })
        .await
        .map(|response| response.into_inner().status())
        .map_err(|status| status.code())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_serves_until_the_engine_starts_to_stop() {
    let h = Harness::start_with(config("node-a"));
    let served = Served::start(h.state.clone()).await;
    // No token: a health check needs none.
    let mut health = HealthClient::new(served.channel().await);
    assert_eq!(
        SERVICES,
        ["topsched.v1.SchedulerService", "topsched.v1.AdminService"]
    );
    for service in ["", SERVICES[0], SERVICES[1]] {
        assert_eq!(
            health_of(&mut health, service).await,
            Ok(ServingStatus::Serving),
            "{service}"
        );
    }
    assert_eq!(
        health_of(&mut health, "topsched.v1.NoSuchService").await,
        Err(Code::NotFound)
    );

    // A watch says so as it happens.
    let mut watch = health
        .watch(HealthCheckRequest {
            service: SERVICES[0].to_owned(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        watch.message().await.unwrap().unwrap().status(),
        ServingStatus::Serving
    );

    h.handle.shutdown().await;
    let changed = tokio::time::timeout(Duration::from_secs(10), watch.message())
        .await
        .expect("told in time")
        .unwrap()
        .unwrap();
    assert_eq!(changed.status(), ServingStatus::NotServing);
    for service in ["", SERVICES[0], SERVICES[1]] {
        let mut status = health_of(&mut health, service).await;
        for _ in 0..200 {
            if status == Ok(ServingStatus::NotServing) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
            status = health_of(&mut health, service).await;
        }
        assert_eq!(status, Ok(ServingStatus::NotServing), "{service}");
    }
}

async fn reflected_services(served: &Served, token: Option<&str>) -> Result<Vec<String>, Status> {
    use tonic_reflection::pb::v1::server_reflection_client::ServerReflectionClient;
    use tonic_reflection::pb::v1::server_reflection_request::MessageRequest;
    use tonic_reflection::pb::v1::server_reflection_response::MessageResponse;
    use tonic_reflection::pb::v1::ServerReflectionRequest;

    let mut client =
        ServerReflectionClient::with_interceptor(served.channel().await, Bearer::new(token));
    let request = ServerReflectionRequest {
        host: String::new(),
        message_request: Some(MessageRequest::ListServices(String::new())),
    };
    let mut responses = client
        .server_reflection_info(tokio_stream::once(request))
        .await?
        .into_inner();
    let response = responses.message().await?.expect("an answer");
    match response.message_response {
        Some(MessageResponse::ListServicesResponse(list)) => Ok(list
            .service
            .into_iter()
            .map(|service| service.name)
            .collect()),
        other => panic!("{other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reflection_serves_the_schema_when_it_is_on_and_only_then() {
    let h = Harness::start_with(config("node-a"));
    let served = Served::start(h.state.clone()).await;
    let services = reflected_services(&served, Some(VIEWER_TOKEN))
        .await
        .unwrap();
    for service in [SERVICES[0], SERVICES[1], "grpc.health.v1.Health"] {
        assert!(
            services.iter().any(|name| name == service),
            "{service} not in {services:?}"
        );
    }
    // The schema is not for those without a token.
    let status = reflected_services(&served, None).await.unwrap_err();
    assert_eq!(status.code(), Code::Unauthenticated);

    // Off: there is no such service.
    let off = Harness::start_with(ApiConfig {
        reflection: false,
        ..config("node-b")
    });
    let served_off = Served::start(off.state.clone()).await;
    let status = reflected_services(&served_off, Some(ADMIN_TOKEN))
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::Unimplemented);
    // The rest is as ever.
    served_off
        .scheduler(Some(VIEWER_TOKEN))
        .await
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap();
    off.stop().await;
    h.stop().await;
}

// ---------------------------------------------------------------------
// The limits
// ---------------------------------------------------------------------

fn grpc_status(response: &http::Response<Body>) -> Option<&str> {
    response
        .headers()
        .get("grpc-status")
        .and_then(|value| value.to_str().ok())
}

#[tokio::test]
async fn no_more_requests_at_once_than_the_limit_and_none_wait() {
    let release = Arc::new(Notify::new());
    let gate = release.clone();
    let inner = service_fn(move |_: http::Request<Body>| {
        let gate = gate.clone();
        async move {
            gate.notified().await;
            Ok::<_, Infallible>(http::Response::new(Body::empty()))
        }
    });
    let service = LimitLayer::new(2, Duration::from_secs(30)).layer(inner);
    let call = || {
        let service = service.clone();
        tokio::spawn(async move {
            service
                .oneshot(http::Request::new(Body::empty()))
                .await
                .unwrap()
        })
    };
    // Two are in, and held.
    let (first, second) = (call(), call());
    tokio::time::sleep(Duration::from_millis(20)).await;
    // The third is refused at once: it does not queue.
    let third = tokio::time::timeout(Duration::from_secs(5), call())
        .await
        .expect("refused without waiting")
        .unwrap();
    assert_eq!(third.status(), http::StatusCode::OK);
    assert_eq!(grpc_status(&third), Some("8"), "RESOURCE_EXHAUSTED");
    let status = Status::from_header_map(third.headers()).unwrap();
    assert!(
        status.message().contains("2 concurrent requests"),
        "{status:?}"
    );
    assert_eq!(
        v1::ErrorDetail::decode(status.details()).unwrap().code(),
        v1::ErrorCode::ResourceExhausted
    );
    // The two that were in are answered, and their places are free
    // again.
    release.notify_waiters();
    for held in [first, second] {
        assert_eq!(grpc_status(&held.await.unwrap()), None);
    }
    let fourth = call();
    tokio::time::sleep(Duration::from_millis(20)).await;
    release.notify_waiters();
    assert_eq!(grpc_status(&fourth.await.unwrap()), None);
}

#[tokio::test]
async fn a_request_that_is_not_answered_in_time_is_unavailable() {
    let inner = service_fn(|request: http::Request<Body>| async move {
        if request.uri().path() == "/slow" {
            tokio::time::sleep(Duration::from_secs(600)).await;
        }
        Ok::<_, Infallible>(http::Response::new(Body::empty()))
    });
    let service = LimitLayer::new(1, Duration::from_millis(50)).layer(inner);
    let call = |path: &'static str| {
        let service = service.clone();
        async move {
            service
                .oneshot(
                    http::Request::builder()
                        .uri(path)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
        }
    };
    let started = std::time::Instant::now();
    let slow = call("/slow").await;
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(grpc_status(&slow), Some("14"), "UNAVAILABLE");
    let status = Status::from_header_map(slow.headers()).unwrap();
    assert!(status.message().contains("50 ms"), "{status:?}");
    // Its place was given back: the next is let in, and answered.
    assert_eq!(grpc_status(&call("/fast").await), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_message_above_the_limit_is_refused() {
    let mut config = config("node-a");
    config.limits.max_request_bytes = 2_048;
    let h = Harness::start_with(config);
    let served = Served::start(h.state.clone()).await;
    let mut admin = served.admin(Some(ADMIN_TOKEN)).await;
    let set = |toml: String| v1::SetPolicyRequest {
        name: "big".into(),
        version: 1,
        policy_toml: toml,
        expected_revision: None,
    };
    let status = admin
        .set_policy(set(format!("# {}\n", "x".repeat(8_000))))
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::OutOfRange, "{status:?}");
    // Nothing of it was written, and one within the limit is.
    admin.set_policy(set("# small\n".into())).await.unwrap();
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unary_calls_are_answered_fast() {
    let (h, served) = leading("node-a").await;
    let mut viewer = served.scheduler(Some(VIEWER_TOKEN)).await;
    const CALLS: u32 = 500;
    let started = std::time::Instant::now();
    for _ in 0..CALLS {
        viewer
            .get_cluster_status(v1::GetClusterStatusRequest {})
            .await
            .unwrap();
    }
    let mean = started.elapsed() / CALLS;
    println!("grpc: GetClusterStatus answered in {mean:?} on average");
    assert!(mean < Duration::from_millis(100), "{mean:?} a call");
    h.stop().await;
}
