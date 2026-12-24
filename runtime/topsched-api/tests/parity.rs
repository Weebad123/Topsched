//! Transport parity: one server, called over gRPC and over REST, must
//! say the same thing either way.
//!
//! Every comparison is of core values: what gRPC answers is converted
//! to the core type with `topsched-proto`'s own conversions and written
//! as JSON with the core's own `serde`, and that is held against the
//! JSON the REST API sent. Each test counts what it compared and says
//! so.

mod common;

use std::collections::BTreeSet;
use std::fmt::Debug;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use tonic::{Code, Response, Status};

use common::grpc::{Admin, Scheduler, GLOBEX_USER_TOKEN};
use common::rest::{delete, get, post, put, Reply, Req};
use common::server::{quick, Cluster};
use common::{
    inference, job, training, until, ACME_USER_TOKEN, ADMIN_TOKEN, USER_TOKEN, VIEWER_TOKEN,
};
use topsched_api::convert::{ClusterStatus, TopologySummary, WorkloadView};
use topsched_api::streams::NOT_BUFFERED;
use topsched_api::topsched_engine::topsched_core::cycle::Signal;
use topsched_api::topsched_engine::topsched_core::placement::ScoreBreakdown;
use topsched_api::topsched_engine::topsched_core::prelude::{DecisionRecord, Notice};
use topsched_api::topsched_model::allocation::{Allocation, RankAssignment};
use topsched_api::topsched_model::gpu::GpuModel;
use topsched_api::topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_api::topsched_model::ids::{GpuId, Timestamp, WorkloadId};
use topsched_api::topsched_model::reasons::ReasonTrail;
use topsched_api::topsched_model::reservation::Reservation;
use topsched_api::topsched_model::topology::{Domain, Gpu, Link, TopologyLevel};
use topsched_api::topsched_model::workload::Workload;
use topsched_api::topsched_proto::prost::Message;
use topsched_api::topsched_proto::v1;

// ---------------------------------------------------------------------
// Comparing
// ---------------------------------------------------------------------

/// How many things a test held against each other.
#[derive(Default)]
struct Tally {
    compared: usize,
}

impl Tally {
    /// Holds what REST said against what gRPC said.
    #[track_caller]
    fn same(&mut self, what: &str, rest: &Value, grpc: &Value) {
        assert_eq!(rest, grpc, "{what}: REST (left) and gRPC (right) differ");
        self.compared += 1;
    }

    fn report(&self, what: &str) {
        println!(
            "parity: {what}: {} comparisons, no difference",
            self.compared
        );
        assert!(self.compared > 0);
    }
}

fn core<T: Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap()
}

/// A workload as a REST client writes it.
fn body_of(workload: &Workload) -> Value {
    let mut value = core(workload);
    value.as_object_mut().unwrap().remove("submitted_at");
    value
}

fn submit_grpc(workload: &Workload) -> v1::SubmitWorkloadRequest {
    v1::SubmitWorkloadRequest {
        workload: Some(v1::Workload::from(workload)),
    }
}

fn view_json(view: v1::WorkloadView) -> Value {
    core(&WorkloadView::try_from(view).expect("a view that converts"))
}

fn models_json(counts: Vec<v1::GpuModelCount>) -> Value {
    Value::Array(
        counts
            .into_iter()
            .map(|entry| {
                let model = GpuModel::try_from(entry.model.unwrap()).unwrap();
                json!({ "model": model, "count": entry.count })
            })
            .collect(),
    )
}

fn list_json<P, C>(items: Vec<P>) -> Value
where
    C: TryFrom<P> + Serialize,
    C::Error: Debug,
{
    Value::Array(
        items
            .into_iter()
            .map(|item| core(&C::try_from(item).expect("an item that converts")))
            .collect(),
    )
}

/// A page of a listing as REST writes it: the items under `name`, and
/// the next token if there is one.
fn page_json(name: &str, items: Value, page: Option<v1::PageInfo>) -> Value {
    let mut body = json!({ name: items });
    let token = page.unwrap_or_default().next_page_token;
    if !token.is_empty() {
        body["next_page_token"] = json!(token);
    }
    body
}

fn queue_json(status: v1::GetQueueStatusResponse) -> Value {
    json!({
        "pending": status.pending,
        "running": status.running,
        "standing_bp": status.standing_bp,
        "usage": status.usage.into_iter().map(|usage| json!({
            "model": GpuModel::try_from(usage.model.unwrap()).unwrap(),
            "guaranteed": usage.guaranteed,
            "limit": usage.limit,
            "in_use": usage.in_use,
        })).collect::<Vec<_>>(),
        "reservations": list_json::<_, Reservation>(status.reservations),
        "order": status.order.into_iter().map(|queued| json!({
            "workload": queued.workload_id,
            "position": queued.position,
            "effective_priority": queued.effective_priority,
        })).collect::<Vec<_>>(),
    })
}

fn preview_json(preview: v1::PreviewPlacementResponse) -> Value {
    json!({
        "placeable": preview.placeable,
        "ranks": list_json::<_, RankAssignment>(preview.ranks),
        "spares": preview.spares,
        "score": preview.score.map(|score| core(&ScoreBreakdown::try_from(score).unwrap())),
        "scope": preview.scope_domain_id,
        "reasons": core(&ReasonTrail::try_from(preview.reasons.unwrap()).unwrap()),
    })
}

fn domain_json(detail: v1::GetDomainResponse) -> Value {
    json!({
        "domain": core(&Domain::try_from(detail.domain.unwrap()).unwrap()),
        "children": list_json::<_, Domain>(detail.children),
        "gpus": list_json::<_, Gpu>(detail.gpus),
        "uplinks": list_json::<_, Link>(detail.uplinks),
        "free": models_json(detail.free),
    })
}

fn topology_json(page: v1::GetTopologyResponse) -> Value {
    let mut body = page_json("domains", list_json::<_, Domain>(page.domains), page.page);
    body["summary"] = core(&TopologySummary::try_from(page.summary.unwrap()).unwrap());
    body
}

/// Holds a REST read against a gRPC read of the same thing. What is
/// read may change between the two: the REST read is taken before and
/// after, and the three compared once it has stood still.
macro_rules! same_read {
    ($tally:expr, $what:expr, $rest:expr, $grpc:expr) => {{
        let mut attempts = 0;
        loop {
            let before: Value = $rest;
            let between: Value = $grpc;
            let after: Value = $rest;
            if before == after {
                $tally.same($what, &before, &between);
                break;
            }
            attempts += 1;
            assert!(attempts < 100, "{}: the answer never stood still", $what);
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }};
}

// ---------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------

/// The one table: what each kind of error is on each transport.
const ERRORS: [(&str, Code, u16); 11] = [
    ("INVALID_ARGUMENT", Code::InvalidArgument, 400),
    ("NOT_FOUND", Code::NotFound, 404),
    ("ALREADY_EXISTS", Code::AlreadyExists, 409),
    ("FAILED_PRECONDITION", Code::FailedPrecondition, 412),
    ("NOT_LEADER", Code::Unavailable, 503),
    ("CONFLICT", Code::Aborted, 409),
    ("UNAUTHENTICATED", Code::Unauthenticated, 401),
    ("PERMISSION_DENIED", Code::PermissionDenied, 403),
    ("RESOURCE_EXHAUSTED", Code::ResourceExhausted, 429),
    ("UNAVAILABLE", Code::Unavailable, 503),
    ("INTERNAL", Code::Internal, 500),
];

/// The kind of error a gRPC status is, by the names REST uses.
fn kind_of(status: &Status) -> &'static str {
    let detail = v1::ErrorDetail::decode(status.details()).expect("an ErrorDetail");
    match detail.code() {
        v1::ErrorCode::InvalidArgument => "INVALID_ARGUMENT",
        v1::ErrorCode::NotFound => "NOT_FOUND",
        v1::ErrorCode::AlreadyExists => "ALREADY_EXISTS",
        v1::ErrorCode::FailedPrecondition => "FAILED_PRECONDITION",
        v1::ErrorCode::NotLeader => "NOT_LEADER",
        v1::ErrorCode::Conflict => "CONFLICT",
        v1::ErrorCode::ResourceExhausted => "RESOURCE_EXHAUSTED",
        v1::ErrorCode::Internal => "INTERNAL",
        // The three the schema leaves to the gRPC code.
        v1::ErrorCode::Unspecified => match status.code() {
            Code::Unauthenticated => "UNAUTHENTICATED",
            Code::PermissionDenied => "PERMISSION_DENIED",
            Code::Unavailable => "UNAVAILABLE",
            other => panic!("an error of no kind, with code {other:?}"),
        },
    }
}

/// How the path of a field compares across the transports.
#[derive(Clone, Copy)]
enum Paths {
    /// The same on both.
    Same,
    /// gRPC names the page's fields under `page`; REST, whose page is
    /// in the query, does not.
    UnderPage,
    /// Each names the field as its own request has it.
    Own,
}

impl Tally {
    /// Holds a refusal over REST against the same refusal over gRPC:
    /// the same kind, each with the status the table gives it, the same
    /// message, and the field at fault.
    #[track_caller]
    fn same_error<T: Debug>(
        &mut self,
        what: &str,
        rest: &Reply,
        grpc: Result<Response<T>, Status>,
        paths: Paths,
    ) -> &'static str {
        let status = grpc.expect_err(what);
        let body = rest.json();
        let kind = kind_of(&status);
        assert_eq!(body["code"], kind, "{what}: {body} against {status:?}");
        let &(_, code, http) = ERRORS.iter().find(|(name, ..)| *name == kind).unwrap();
        assert_eq!(status.code(), code, "{what}");
        assert_eq!(rest.status.as_u16(), http, "{what}");

        let detail = v1::ErrorDetail::decode(status.details()).unwrap();
        let rest_path = body.get("field_path").and_then(Value::as_str).unwrap_or("");
        match paths {
            Paths::Same => {
                assert_eq!(body["message"], detail.message, "{what}");
                assert_eq!(rest_path, detail.field_path, "{what}");
            }
            Paths::UnderPage => {
                assert_eq!(body["message"], detail.message, "{what}");
                assert_eq!(format!("page.{rest_path}"), detail.field_path, "{what}");
            }
            Paths::Own => {
                assert!(
                    !detail.message.is_empty() && !body["message"].as_str().unwrap().is_empty()
                );
            }
        }
        // Both name the request.
        assert!(status.metadata().get("x-request-id").is_some(), "{what}");
        assert_eq!(body["request_id"], rest.request_id(), "{what}");
        self.compared += 1;
        kind
    }
}

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

// ---------------------------------------------------------------------
// Reads
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reads_agree() {
    let cluster = Cluster::leading("node-a").await;
    let http = &cluster.http;
    let mut user = cluster.scheduler(Some(USER_TOKEN)).await;
    let mut viewer = cluster.scheduler(Some(VIEWER_TOKEN)).await;
    let mut admin = cluster.admin(Some(ADMIN_TOKEN)).await;
    let mut tally = Tally::default();

    // Workloads handed in over both transports.
    for n in 0..4 {
        http.call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&job(&format!("r{n}"), 2))),
        )
        .await
        .expect(201);
        user.submit_workload(submit_grpc(&job(&format!("g{n}"), 2)))
            .await
            .unwrap();
    }
    http.call(
        post("/v1/workloads")
            .token(USER_TOKEN)
            .json(&body_of(&inference("serve", 2, 2, 1, 4))),
    )
    .await
    .expect(201);
    for id in ["r3", "g3", "serve"] {
        cluster.placed(id).await;
    }
    user.submit_workload(submit_grpc(&job("waiting", 64)))
        .await
        .unwrap();
    let state = cluster.server.state().clone();
    until("waiting waits in its queue", || {
        state.view().queues.pending_count(&"a".parse().unwrap()) == 1
    })
    .await;
    let ids: Vec<String> = [
        "g0", "g1", "g2", "g3", "r0", "r1", "r2", "r3", "serve", "waiting",
    ]
    .map(str::to_owned)
    .to_vec();

    // One workload, whichever transport it came in by.
    for id in &ids {
        same_read!(
            tally,
            &format!("workload {id}"),
            http.call(get(&format!("/v1/workloads/{id}")).token(VIEWER_TOKEN))
                .await
                .expect(200),
            view_json(
                viewer
                    .get_workload(v1::GetWorkloadRequest {
                        workload_id: id.clone()
                    })
                    .await
                    .unwrap()
                    .into_inner()
                    .view
                    .unwrap()
            )
        );
        same_read!(
            tally,
            &format!("the decision about {id}"),
            http.call(get(&format!("/v1/workloads/{id}/explain")).token(VIEWER_TOKEN))
                .await
                .expect(200),
            core(
                &DecisionRecord::try_from(
                    viewer
                        .explain(v1::ExplainRequest {
                            workload_id: id.clone()
                        })
                        .await
                        .unwrap()
                        .into_inner()
                        .latest
                        .unwrap()
                )
                .unwrap()
            )
        );
    }

    // The listing, page by page; the token of either transport's page
    // is the other's next.
    let mut token = String::new();
    let mut listed = Vec::new();
    for page in 0.. {
        let rest = http
            .call(get(&format!("/v1/workloads?page_size=3&page_token={token}")).token(VIEWER_TOKEN))
            .await
            .expect(200);
        let grpc = viewer
            .list_workloads(v1::ListWorkloadsRequest {
                page: Some(v1::PageRequest {
                    page_size: 3,
                    page_token: token.clone(),
                }),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let next = grpc.page.clone().unwrap_or_default().next_page_token;
        let grpc = page_json(
            "workloads",
            Value::Array(grpc.workloads.into_iter().map(view_json).collect()),
            grpc.page,
        );
        // The views may move between the two reads; the IDs and the
        // token may not.
        let ids_of = |body: &Value| -> Vec<String> {
            body["workloads"]
                .as_array()
                .unwrap()
                .iter()
                .map(|view| view["spec"]["id"].as_str().unwrap().to_owned())
                .collect()
        };
        tally.same(
            &format!("the IDs of page {page}"),
            &json!(ids_of(&rest)),
            &json!(ids_of(&grpc)),
        );
        // The first page is read at the store's revision of the
        // moment, which its token carries, and the engine writes
        // between the two reads: but for that, and from the second page
        // on altogether, the tokens are the same.
        let token_of = |body: &Value| {
            body.get("next_page_token").map(|token| {
                let mut token = topsched_api::PageToken::decode(token.as_str().unwrap()).unwrap();
                if page == 0 {
                    token.revision = topsched_api::topsched_model::ids::Revision::ZERO;
                }
                format!("{token:?}")
            })
        };
        tally.same(
            &format!("the token of page {page}"),
            &json!(token_of(&rest)),
            &json!(token_of(&grpc)),
        );
        listed.extend(ids_of(&rest));
        if next.is_empty() {
            break;
        }
        // Odd pages go on from REST's token, even ones from gRPC's:
        // they are the same token.
        token = if page % 2 == 0 {
            rest["next_page_token"].as_str().unwrap().to_owned()
        } else {
            next
        };
    }
    assert_eq!(listed, ids);

    // Filters.
    let filters: [(&str, v1::ListWorkloadsRequest); 5] = [
        (
            "?phase=running",
            v1::ListWorkloadsRequest {
                phases: vec![v1::WorkloadPhase::Running as i32],
                ..Default::default()
            },
        ),
        (
            "?phase=pending&queue=a",
            v1::ListWorkloadsRequest {
                phases: vec![v1::WorkloadPhase::Pending as i32],
                queue_id: Some("a".into()),
                ..Default::default()
            },
        ),
        (
            "?phase=pending,running&tenant=acme",
            v1::ListWorkloadsRequest {
                phases: vec![
                    v1::WorkloadPhase::Pending as i32,
                    v1::WorkloadPhase::Running as i32,
                ],
                tenant_id: Some("acme".into()),
                ..Default::default()
            },
        ),
        (
            "?queue=b",
            v1::ListWorkloadsRequest {
                queue_id: Some("b".into()),
                ..Default::default()
            },
        ),
        (
            "?tenant=globex&phase=finished",
            v1::ListWorkloadsRequest {
                tenant_id: Some("globex".into()),
                phases: vec![v1::WorkloadPhase::Finished as i32],
                ..Default::default()
            },
        ),
    ];
    for (query, request) in filters {
        same_read!(
            tally,
            &format!("the listing {query}"),
            http.call(get(&format!("/v1/workloads{query}")).token(VIEWER_TOKEN))
                .await
                .expect(200),
            {
                let grpc = viewer
                    .list_workloads(request.clone())
                    .await
                    .unwrap()
                    .into_inner();
                page_json(
                    "workloads",
                    Value::Array(grpc.workloads.into_iter().map(view_json).collect()),
                    grpc.page,
                )
            }
        );
    }

    // Queues and the cluster.
    for queue in ["a", "b"] {
        same_read!(
            tally,
            &format!("queue {queue}"),
            http.call(get(&format!("/v1/queues/{queue}/status")).token(VIEWER_TOKEN))
                .await
                .expect(200),
            queue_json(
                viewer
                    .get_queue_status(v1::GetQueueStatusRequest {
                        queue_id: queue.into()
                    })
                    .await
                    .unwrap()
                    .into_inner()
            )
        );
    }
    same_read!(
        tally,
        "the cluster's status",
        http.call(get("/v1/cluster/status").token(VIEWER_TOKEN))
            .await
            .expect(200),
        core(
            &ClusterStatus::try_from(
                viewer
                    .get_cluster_status(v1::GetClusterStatusRequest {})
                    .await
                    .unwrap()
                    .into_inner()
            )
            .unwrap()
        )
    );

    // Previews: one that fits and one that does not.
    for workload in [
        training("probe", 1, 4),
        job("small", 3),
        training("huge", 5, 8),
    ] {
        same_read!(
            tally,
            &format!("the preview of {}", workload.id()),
            http.call(
                post("/v1/workloads/preview")
                    .token(VIEWER_TOKEN)
                    .json(&body_of(&workload))
            )
            .await
            .expect(200),
            preview_json(
                viewer
                    .preview_placement(v1::PreviewPlacementRequest {
                        workload: Some(v1::Workload::from(&workload)),
                    })
                    .await
                    .unwrap()
                    .into_inner()
            )
        );
    }

    // The administrator's reads. A page's token says at which revision
    // of the engine's view it was made, which moves: each page is read
    // until it has stood still.
    let mut token = String::new();
    loop {
        let rest;
        let mut attempts = 0;
        loop {
            let before = http
                .call(
                    get(&format!(
                        "/v1/admin/topology?page_size=5&page_token={token}"
                    ))
                    .token(ADMIN_TOKEN),
                )
                .await
                .expect(200);
            let grpc = topology_json(
                admin
                    .get_topology(v1::GetTopologyRequest {
                        level: None,
                        page: Some(v1::PageRequest {
                            page_size: 5,
                            page_token: token.clone(),
                        }),
                    })
                    .await
                    .unwrap()
                    .into_inner(),
            );
            let after = http
                .call(
                    get(&format!(
                        "/v1/admin/topology?page_size=5&page_token={token}"
                    ))
                    .token(ADMIN_TOKEN),
                )
                .await
                .expect(200);
            if before == after {
                tally.same("a page of the topology", &before, &grpc);
                rest = before;
                break;
            }
            attempts += 1;
            assert!(attempts < 100, "the topology's page never stood still");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        match rest.get("next_page_token") {
            Some(next) => token = next.as_str().unwrap().to_owned(),
            None => break,
        }
    }
    same_read!(
        tally,
        "the nodes of the topology",
        http.call(get("/v1/admin/topology?level=node").token(ADMIN_TOKEN))
            .await
            .expect(200),
        topology_json(
            admin
                .get_topology(v1::GetTopologyRequest {
                    level: Some(v1::TopologyLevel::Node as i32),
                    page: None,
                })
                .await
                .unwrap()
                .into_inner()
        )
    );
    let topology = state.view().topology.clone();
    let mut domains = vec![topology.root()];
    domains.extend(topology.domains_at(TopologyLevel::Node));
    domains.extend(topology.domains_at(TopologyLevel::Leaf));
    for id in domains {
        same_read!(
            tally,
            &format!("domain {id}"),
            http.call(get(&format!("/v1/admin/domains/{}", id.get())).token(ADMIN_TOKEN))
                .await
                .expect(200),
            domain_json(
                admin
                    .get_domain(v1::GetDomainRequest {
                        domain_id: id.get()
                    })
                    .await
                    .unwrap()
                    .into_inner()
            )
        );
    }
    let listings: [(&str, v1::ListAllocationsRequest); 4] = [
        ("", v1::ListAllocationsRequest::default()),
        (
            "?page_size=4",
            v1::ListAllocationsRequest {
                page: Some(v1::PageRequest {
                    page_size: 4,
                    page_token: String::new(),
                }),
                ..Default::default()
            },
        ),
        (
            "?workload=serve&state=committed",
            v1::ListAllocationsRequest {
                workload_id: Some("serve".into()),
                states: vec![v1::AllocationState::Committed as i32],
                ..Default::default()
            },
        ),
        (
            "?state=released,rolled-back",
            v1::ListAllocationsRequest {
                states: vec![
                    v1::AllocationState::Released as i32,
                    v1::AllocationState::RolledBack as i32,
                ],
                ..Default::default()
            },
        ),
    ];
    for (query, request) in listings {
        same_read!(
            tally,
            &format!("the allocations {query}"),
            http.call(get(&format!("/v1/admin/allocations{query}")).token(ADMIN_TOKEN))
                .await
                .expect(200),
            {
                let grpc = admin
                    .list_allocations(request.clone())
                    .await
                    .unwrap()
                    .into_inner();
                page_json(
                    "allocations",
                    list_json::<_, Allocation>(grpc.allocations),
                    grpc.page,
                )
            }
        );
    }
    same_read!(
        tally,
        "the reservations",
        http.call(get("/v1/admin/reservations").token(ADMIN_TOKEN))
            .await
            .expect(200),
        {
            let grpc = admin
                .list_reservations(v1::ListReservationsRequest::default())
                .await
                .unwrap()
                .into_inner();
            page_json(
                "reservations",
                list_json::<_, Reservation>(grpc.reservations),
                grpc.page,
            )
        }
    );
    same_read!(
        tally,
        "the policy",
        {
            let mut policy = http
                .call(get("/v1/admin/policy").token(ADMIN_TOKEN))
                .await
                .expect(200);
            // REST also says at which revision, so that it can be
            // written back; the schema has no field for it.
            assert!(policy.as_object_mut().unwrap().remove("revision").is_some());
            policy
        },
        {
            let policy = admin
                .get_policy(v1::GetPolicyRequest {})
                .await
                .unwrap()
                .into_inner();
            json!({
                "name": policy.name, "version": policy.version,
                "toml": policy.policy_toml, "fingerprint": policy.fingerprint,
            })
        }
    );
    // The metrics: the same families, whatever their values by then.
    let families = |text: &str| -> BTreeSet<String> {
        text.lines()
            .filter_map(|line| line.strip_prefix("# TYPE "))
            .map(|rest| rest.split(' ').next().unwrap().to_owned())
            .collect()
    };
    let rest = families(&http.call(get("/metrics").token(VIEWER_TOKEN)).await.text());
    let grpc = families(
        &admin
            .get_metrics(v1::GetMetricsRequest {})
            .await
            .unwrap()
            .into_inner()
            .prometheus_text,
    );
    assert!(!rest.is_empty());
    tally.same("the metric families", &json!(rest), &json!(grpc));

    // How long an answer takes: neither transport is the slow one.
    const CALLS: u32 = 200;
    let started = Instant::now();
    for _ in 0..CALLS {
        http.call(get("/v1/cluster/status").token(VIEWER_TOKEN))
            .await
            .expect(200);
    }
    let rest = started.elapsed() / CALLS;
    let started = Instant::now();
    for _ in 0..CALLS {
        viewer
            .get_cluster_status(v1::GetClusterStatusRequest {})
            .await
            .unwrap();
    }
    let grpc = started.elapsed() / CALLS;
    println!("parity: the cluster's status takes {rest:?} over REST and {grpc:?} over gRPC");
    let ratio = rest.as_secs_f64() / grpc.as_secs_f64();
    assert!((0.1..10.0).contains(&ratio), "REST {rest:?}, gRPC {grpc:?}");

    tally.report("reads");
    cluster.server.shutdown().await;
}

// ---------------------------------------------------------------------
// Writes
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_agree() {
    let cluster = Cluster::leading("node-a").await;
    let http = &cluster.http;
    let state = cluster.server.state().clone();
    let mut user = cluster.scheduler(Some(USER_TOKEN)).await;
    let viewer = cluster.scheduler(Some(VIEWER_TOKEN)).await;
    let mut admin = cluster.admin(Some(ADMIN_TOKEN)).await;
    let mut tally = Tally::default();
    let view_over_grpc = |id: &str| {
        let mut viewer = viewer.clone();
        let id = id.to_owned();
        async move {
            view_json(
                viewer
                    .get_workload(v1::GetWorkloadRequest { workload_id: id })
                    .await
                    .unwrap()
                    .into_inner()
                    .view
                    .unwrap(),
            )
        }
    };
    let view_over_rest = |id: &str| {
        let path = format!("/v1/workloads/{id}");
        async move { http.call(get(&path).token(VIEWER_TOKEN)).await.expect(200) }
    };

    // Submissions: the same workload by either door is the same record,
    // but for its name and when the server took it in.
    let rest = http
        .call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&inference("sr", 2, 2, 1, 4))),
        )
        .await
        .expect(201);
    let grpc = user
        .submit_workload(submit_grpc(&inference("sg", 2, 2, 1, 4)))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(rest["workload_id"], "sr");
    assert_eq!(grpc.workload_id, "sg");
    assert!(
        rest["revision"].as_u64().unwrap() > 0
            && grpc.revision > rest["revision"].as_u64().unwrap()
    );
    cluster.placed("sr").await;
    cluster.placed("sg").await;
    let anonymous = |mut view: Value| {
        view["spec"]["id"] = json!("x");
        view["spec"]["submitted_at"] = json!(0);
        view["revision"] = json!(0);
        for field in ["allocation", "started_at"] {
            assert!(!view["status"][field].is_null(), "{view}");
            view["status"][field] = json!("x");
        }
        view
    };
    tally.same(
        "a workload submitted over REST and one over gRPC",
        &anonymous(view_over_grpc("sr").await),
        &anonymous(view_over_rest("sg").await),
    );
    // Each is there for the other transport, and taken for it too.
    let again = http
        .call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&inference("sg", 1, 1, 1, 2))),
        )
        .await;
    tally.same_error(
        "a second submission of the same ID",
        &again,
        user.submit_workload(submit_grpc(&inference("sr", 1, 1, 1, 2)))
            .await,
        Paths::Own,
    );

    // Resizes: each accepted against the record the other transport
    // shows, and each carried out.
    let before = view_over_grpc("sr").await["revision"].clone();
    let rest = http
        .call(
            post("/v1/workloads/sr/resize")
                .token(USER_TOKEN)
                .json(&json!({ "replicas": 3 })),
        )
        .await
        .expect(202);
    tally.same(
        "the revision a resize over REST is accepted at",
        &rest["revision"],
        &before,
    );
    let before = view_over_rest("sg").await["revision"].clone();
    let grpc = user
        .resize_workload(v1::ResizeWorkloadRequest {
            workload_id: "sg".into(),
            replicas: 3,
        })
        .await
        .unwrap()
        .into_inner();
    tally.same(
        "the revision a resize over gRPC is accepted at",
        &before,
        &json!(grpc.revision),
    );
    until("both run three replicas", || {
        let view = state.view();
        ["sr", "sg"].iter().all(|id| {
            view.snapshot
                .allocations()
                .values()
                .any(|a| a.workload() == &wid(id) && a.ranks().len() == 6)
        })
    })
    .await;

    // Withdrawals.
    for id in ["xr", "xg"] {
        user.submit_workload(submit_grpc(&job(id, 64)))
            .await
            .unwrap();
    }
    cluster.settled().await;
    assert_eq!(
        http.call(delete("/v1/workloads/xr").token(USER_TOKEN))
            .await
            .expect(202),
        json!({})
    );
    user.withdraw_workload(v1::WithdrawWorkloadRequest {
        workload_id: "xg".into(),
    })
    .await
    .unwrap();
    until("both have ended", || {
        let view = state.view();
        ["xr", "xg"]
            .iter()
            .all(|id| matches!(view.records.get(&wid(id)), Some((record, _)) if !record.is_live()))
    })
    .await;
    for id in ["xr", "xg"] {
        same_read!(
            tally,
            &format!("{id}, withdrawn"),
            view_over_rest(id).await,
            view_over_grpc(id).await
        );
        assert_eq!(view_over_rest(id).await["status"]["phase"], "withdrawn");
    }
    let again = http
        .call(delete("/v1/workloads/xg").token(USER_TOKEN))
        .await;
    tally.same_error(
        "withdrawing what has ended",
        &again,
        user.withdraw_workload(v1::WithdrawWorkloadRequest {
            workload_id: "xr".into(),
        })
        .await,
        Paths::Own,
    );

    // Signals: pushed over either, they reach the same inbox.
    for id in ["yr", "yg"] {
        user.submit_workload(submit_grpc(&job(id, 64)))
            .await
            .unwrap();
    }
    cluster.settled().await;
    http.call(
        post("/v1/admin/signals")
            .token(ADMIN_TOKEN)
            .json(&Signal::Withdraw {
                workload: wid("yr"),
            }),
    )
    .await
    .expect(202);
    admin
        .push_signal(v1::PushSignalRequest {
            signal: Some(v1::Signal::from(&Signal::Withdraw {
                workload: wid("yg"),
            })),
        })
        .await
        .unwrap();
    until("both signals were carried out", || {
        let view = state.view();
        ["yr", "yg"]
            .iter()
            .all(|id| matches!(view.records.get(&wid(id)), Some((record, _)) if !record.is_live()))
    })
    .await;
    tally.compared += 1;

    // Faults: the same fault makes the same record.
    use v1::fault_spec::{GpuFault, Kind, LinkDown, NodeDown, PlaneDown, RepairComponent};
    let faults: [(Value, Kind); 5] = [
        (
            json!({ "kind": "gpu-fault", "gpu": 30, "state": "quarantined", "reason": "xid 79" }),
            Kind::GpuFault(GpuFault {
                gpu_id: 30,
                state: v1::HealthState::Quarantined as i32,
                reason: "xid 79".into(),
            }),
        ),
        (
            json!({ "kind": "link-down", "link": 3 }),
            Kind::LinkDown(LinkDown { link_id: 3 }),
        ),
        (
            json!({ "kind": "node-down", "node": 3 }),
            Kind::NodeDown(NodeDown { node_id: 3 }),
        ),
        (
            json!({ "kind": "plane-down", "plane": 1 }),
            Kind::PlaneDown(PlaneDown { plane_id: 1 }),
        ),
        (
            json!({ "kind": "repair-component", "component": { "node": 3 } }),
            Kind::RepairComponent(RepairComponent {
                component: Some(v1::ComponentRef::from(ComponentRef::Node(
                    topsched_api::topsched_model::ids::NodeId::new(3),
                ))),
            }),
        ),
    ];
    for (body, kind) in faults {
        let rest = http
            .call(post("/v1/admin/faults").token(ADMIN_TOKEN).json(&body))
            .await
            .expect(200);
        let grpc = admin
            .inject_fault(v1::InjectFaultRequest {
                fault: Some(v1::FaultSpec { kind: Some(kind) }),
            })
            .await
            .unwrap()
            .into_inner();
        // But for the moment each was applied at.
        let timeless = |mut records: Value| {
            for record in records.as_array_mut().unwrap() {
                assert!(record["since"].as_u64().unwrap() > 0);
                record["since"] = json!(0);
            }
            records
        };
        tally.same(
            &format!("the fault {body}"),
            &timeless(rest["applied"].clone()),
            &timeless(list_json::<_, HealthRecord>(grpc.applied)),
        );
        assert!(grpc.revision > rest["revision"].as_u64().unwrap());
    }

    // Health records: written by either, the later over the earlier.
    let record = HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(29)),
        HealthState::Degraded,
        RiskScore::new(300).unwrap(),
        vec!["ecc errors".into()],
        Timestamp::from_millis(5),
    );
    let rest = http
        .call(put("/v1/admin/health").token(ADMIN_TOKEN).json(&record))
        .await
        .expect(200);
    let grpc = admin
        .set_health(v1::SetHealthRequest {
            record: Some(v1::HealthRecord::from(&record)),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(grpc.revision > rest["revision"].as_u64().unwrap());
    tally.compared += 1;

    // Cycles.
    let rest = http
        .call(post("/v1/admin/cycles").token(ADMIN_TOKEN))
        .await
        .expect(202);
    let grpc = admin
        .trigger_cycle(v1::TriggerCycleRequest {})
        .await
        .unwrap()
        .into_inner();
    tally.same(
        "a cycle asked for",
        &rest,
        &json!({ "accepted": grpc.accepted }),
    );

    // The policy: one compare-and-swap, whoever writes.
    let set = |name: &str, version: u32, expected: Option<u64>| v1::SetPolicyRequest {
        name: name.into(),
        version,
        policy_toml: String::new(),
        expected_revision: expected,
    };
    let by_rest = http
        .call(
            put("/v1/admin/policy")
                .token(ADMIN_TOKEN)
                .json(&json!({ "name": "default", "version": 2 })),
        )
        .await
        .expect(200);
    let by_grpc = admin
        .set_policy(set("default", 3, None))
        .await
        .unwrap()
        .into_inner();
    // What REST wrote, gRPC finds written, and the other way round.
    let taken = http
        .call(
            put("/v1/admin/policy")
                .token(ADMIN_TOKEN)
                .json(&json!({ "name": "default", "version": 3 })),
        )
        .await;
    tally.same_error(
        "a policy that is there already",
        &taken,
        admin.set_policy(set("default", 2, None)).await,
        Paths::Own,
    );
    // And each replaces the other's, at the revision the other was told.
    let over_grpc = http
        .call(put("/v1/admin/policy").token(ADMIN_TOKEN).json(&json!({
            "name": "default", "version": 3, "expected_revision": by_grpc.revision,
        })))
        .await
        .expect(200);
    let over_rest = admin
        .set_policy(set("default", 2, by_rest["revision"].as_u64()))
        .await
        .unwrap()
        .into_inner();
    assert!(over_rest.revision > over_grpc["revision"].as_u64().unwrap());
    tally.compared += 2;

    tally.report("writes");
    cluster.server.shutdown().await;
}

// ---------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn errors_agree() {
    let cluster = Cluster::leading("node-a").await;
    let http = &cluster.http;
    let mut user = cluster.scheduler(Some(USER_TOKEN)).await;
    let mut viewer = cluster.scheduler(Some(VIEWER_TOKEN)).await;
    let mut admin = cluster.admin(Some(ADMIN_TOKEN)).await;
    let mut tally = Tally::default();
    let mut kinds = BTreeSet::new();

    user.submit_workload(submit_grpc(&inference("serve", 1, 1, 1, 2)))
        .await
        .unwrap();
    user.submit_workload(submit_grpc(&training("train", 1, 4)))
        .await
        .unwrap();
    cluster.placed("serve").await;
    cluster.placed("train").await;
    user.submit_workload(submit_grpc(&job("gone", 64)))
        .await
        .unwrap();
    cluster.settled().await;
    user.withdraw_workload(v1::WithdrawWorkloadRequest {
        workload_id: "gone".into(),
    })
    .await
    .unwrap();
    let state = cluster.server.state().clone();
    until(
        "gone has ended",
        || matches!(state.view().records.get(&wid("gone")), Some((record, _)) if !record.is_live()),
    )
    .await;
    let id = |name: &str| name.to_owned();

    // What is not there.
    kinds.insert(
        tally.same_error(
            "a workload that is not there",
            &http
                .call(get("/v1/workloads/ghost").token(VIEWER_TOKEN))
                .await,
            viewer
                .get_workload(v1::GetWorkloadRequest {
                    workload_id: id("ghost"),
                })
                .await,
            Paths::Same,
        ),
    );
    tally.same_error(
        "withdrawing a workload that is not there",
        &http
            .call(delete("/v1/workloads/ghost").token(USER_TOKEN))
            .await,
        user.withdraw_workload(v1::WithdrawWorkloadRequest {
            workload_id: id("ghost"),
        })
        .await,
        Paths::Same,
    );
    tally.same_error(
        "resizing a workload that is not there",
        &http
            .call(
                post("/v1/workloads/ghost/resize")
                    .token(USER_TOKEN)
                    .json(&json!({ "replicas": 2 })),
            )
            .await,
        user.resize_workload(v1::ResizeWorkloadRequest {
            workload_id: id("ghost"),
            replicas: 2,
        })
        .await,
        Paths::Same,
    );
    tally.same_error(
        "explaining a workload that is not there",
        &http
            .call(get("/v1/workloads/ghost/explain").token(VIEWER_TOKEN))
            .await,
        viewer
            .explain(v1::ExplainRequest {
                workload_id: id("ghost"),
            })
            .await,
        Paths::Same,
    );
    tally.same_error(
        "a queue that is not there",
        &http
            .call(get("/v1/queues/nowhere/status").token(VIEWER_TOKEN))
            .await,
        viewer
            .get_queue_status(v1::GetQueueStatusRequest {
                queue_id: id("nowhere"),
            })
            .await,
        Paths::Same,
    );
    tally.same_error(
        "a domain that is not there",
        &http
            .call(get("/v1/admin/domains/9999").token(ADMIN_TOKEN))
            .await,
        admin
            .get_domain(v1::GetDomainRequest { domain_id: 9_999 })
            .await,
        Paths::Same,
    );
    let record = HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(999)),
        HealthState::Suspect,
        RiskScore::MIN,
        Vec::new(),
        Timestamp::from_millis(1),
    );
    tally.same_error(
        "the health of a component that is not there",
        &http
            .call(put("/v1/admin/health").token(ADMIN_TOKEN).json(&record))
            .await,
        admin
            .set_health(v1::SetHealthRequest {
                record: Some(v1::HealthRecord::from(&record)),
            })
            .await,
        Paths::Same,
    );
    tally.same_error(
        "a fault of a plane that is not there",
        &http
            .call(
                post("/v1/admin/faults")
                    .token(ADMIN_TOKEN)
                    .json(&json!({ "kind": "plane-down", "plane": 99 })),
            )
            .await,
        admin
            .inject_fault(v1::InjectFaultRequest {
                fault: Some(v1::FaultSpec {
                    kind: Some(v1::fault_spec::Kind::PlaneDown(v1::fault_spec::PlaneDown {
                        plane_id: 99,
                    })),
                }),
            })
            .await,
        Paths::Same,
    );

    // What is there already, and what cannot be done as things stand.
    kinds.insert(
        tally.same_error(
            "a workload that is there already",
            &http
                .call(
                    post("/v1/workloads")
                        .token(USER_TOKEN)
                        .json(&body_of(&job("serve", 1))),
                )
                .await,
            user.submit_workload(submit_grpc(&job("serve", 1))).await,
            Paths::Same,
        ),
    );
    let mut nowhere = body_of(&job("lost", 1));
    nowhere["queue"] = json!("nowhere");
    let mut nowhere_grpc = submit_grpc(&job("lost", 1));
    nowhere_grpc.workload.as_mut().unwrap().queue_id = "nowhere".into();
    kinds.insert(
        tally.same_error(
            "a workload for a queue that is not there",
            &http
                .call(post("/v1/workloads").token(USER_TOKEN).json(&nowhere))
                .await,
            user.submit_workload(nowhere_grpc).await,
            Paths::Same,
        ),
    );
    tally.same_error(
        "withdrawing a workload that has ended",
        &http
            .call(delete("/v1/workloads/gone").token(USER_TOKEN))
            .await,
        user.withdraw_workload(v1::WithdrawWorkloadRequest {
            workload_id: id("gone"),
        })
        .await,
        Paths::Same,
    );
    tally.same_error(
        "resizing a training workload",
        &http
            .call(
                post("/v1/workloads/train/resize")
                    .token(USER_TOKEN)
                    .json(&json!({ "replicas": 2 })),
            )
            .await,
        user.resize_workload(v1::ResizeWorkloadRequest {
            workload_id: id("train"),
            replicas: 2,
        })
        .await,
        Paths::Same,
    );
    tally.same_error(
        "a stream from a cycle that is no longer buffered",
        &http
            .call(get("/v1/notices/stream?from_cycle=0").token(VIEWER_TOKEN))
            .await,
        viewer
            .watch_notices(v1::WatchNoticesRequest {
                from_cycle: Some(0),
            })
            .await,
        Paths::Same,
    );
    let refused = http
        .call(get("/v1/notices/stream?from_cycle=0").token(VIEWER_TOKEN))
        .await;
    assert_eq!(refused.json()["message"], NOT_BUFFERED);

    // What is wrong with the request, at the field the service names.
    kinds.insert(
        tally.same_error(
            "a resize outside the bounds",
            &http
                .call(
                    post("/v1/workloads/serve/resize")
                        .token(USER_TOKEN)
                        .json(&json!({ "replicas": 9 })),
                )
                .await,
            user.resize_workload(v1::ResizeWorkloadRequest {
                workload_id: id("serve"),
                replicas: 9,
            })
            .await,
            Paths::Same,
        ),
    );
    tally.same_error(
        "a workload ID that is none",
        &http
            .call(get("/v1/workloads/Not%20An%20Id").token(VIEWER_TOKEN))
            .await,
        viewer
            .get_workload(v1::GetWorkloadRequest {
                workload_id: id("Not An Id"),
            })
            .await,
        Paths::Same,
    );
    tally.same_error(
        "a queue ID that is none",
        &http
            .call(get("/v1/queues/No%20Queue/status").token(VIEWER_TOKEN))
            .await,
        viewer
            .get_queue_status(v1::GetQueueStatusRequest {
                queue_id: id("No Queue"),
            })
            .await,
        Paths::Same,
    );
    tally.same_error(
        "a page token that is none",
        &http
            .call(get("/v1/workloads?page_token=nonsense").token(VIEWER_TOKEN))
            .await,
        viewer
            .list_workloads(v1::ListWorkloadsRequest {
                page: Some(v1::PageRequest {
                    page_size: 0,
                    page_token: id("nonsense"),
                }),
                ..Default::default()
            })
            .await,
        Paths::UnderPage,
    );
    tally.same_error(
        "a page that is too large",
        &http
            .call(get("/v1/admin/allocations?page_size=1000000").token(ADMIN_TOKEN))
            .await,
        admin
            .list_allocations(v1::ListAllocationsRequest {
                page: Some(v1::PageRequest {
                    page_size: 1_000_000,
                    page_token: String::new(),
                }),
                ..Default::default()
            })
            .await,
        Paths::UnderPage,
    );
    // A token of one transport's listing, with other filters on the
    // other.
    let first = http
        .call(get("/v1/workloads?page_size=1").token(VIEWER_TOKEN))
        .await
        .expect(200);
    let token = first["next_page_token"].as_str().unwrap().to_owned();
    tally.same_error(
        "a page token with other filters",
        &http
            .call(
                get(&format!(
                    "/v1/workloads?page_size=1&queue=a&page_token={token}"
                ))
                .token(VIEWER_TOKEN),
            )
            .await,
        viewer
            .list_workloads(v1::ListWorkloadsRequest {
                page: Some(v1::PageRequest {
                    page_size: 1,
                    page_token: token,
                }),
                queue_id: Some(id("a")),
                ..Default::default()
            })
            .await,
        Paths::UnderPage,
    );
    let policy = |name: &str, toml: &str| v1::SetPolicyRequest {
        name: name.into(),
        version: 7,
        policy_toml: toml.into(),
        expected_revision: None,
    };
    tally.same_error(
        "a policy that is not TOML",
        &http
            .call(put("/v1/admin/policy").token(ADMIN_TOKEN).json(&json!({
                "name": "default", "version": 7, "policy_toml": "not = [toml",
            })))
            .await,
        admin.set_policy(policy("default", "not = [toml")).await,
        Paths::Same,
    );
    tally.same_error(
        "a policy name that is none",
        &http
            .call(
                put("/v1/admin/policy")
                    .token(ADMIN_TOKEN)
                    .json(&json!({ "name": "Bad Name!", "version": 7 })),
            )
            .await,
        admin.set_policy(policy("Bad Name!", "")).await,
        Paths::Same,
    );
    // What is wrong with the request itself: each names the field as
    // its own request has it.
    let mut bad = body_of(&job("bad", 1));
    bad["role_sets"][0]["replicas"] = json!(0);
    let mut bad_grpc = submit_grpc(&job("bad", 1));
    bad_grpc.workload.as_mut().unwrap().role_sets[0].replicas = 0;
    tally.same_error(
        "a workload the core refuses",
        &http
            .call(post("/v1/workloads").token(USER_TOKEN).json(&bad))
            .await,
        user.submit_workload(bad_grpc).await,
        Paths::Own,
    );

    // What changed meanwhile.
    http.call(
        put("/v1/admin/policy")
            .token(ADMIN_TOKEN)
            .json(&json!({ "name": "default", "version": 5 })),
    )
    .await
    .expect(200);
    kinds.insert(
        tally.same_error(
            "a policy written since it was read",
            &http
                .call(put("/v1/admin/policy").token(ADMIN_TOKEN).json(&json!({
                    "name": "default", "version": 5, "expected_revision": 1,
                })))
                .await,
            admin
                .set_policy(v1::SetPolicyRequest {
                    name: "default".into(),
                    version: 5,
                    policy_toml: String::new(),
                    expected_revision: Some(1),
                })
                .await,
            Paths::Same,
        ),
    );

    // A request the client names keeps its name on both transports, in
    // an answer and in a refusal; one it names badly is named by the
    // server, on both.
    for (given, kept) in [("trace-42:a_b.c", true), ("not a name", false)] {
        let rest_ok = http
            .call(
                get("/v1/cluster/status")
                    .token(VIEWER_TOKEN)
                    .header("x-request-id", given),
            )
            .await;
        let rest_refused = http
            .call(
                get("/v1/workloads/ghost")
                    .token(VIEWER_TOKEN)
                    .header("x-request-id", given),
            )
            .await;
        let mut status_request = tonic::Request::new(v1::GetClusterStatusRequest {});
        status_request
            .metadata_mut()
            .insert("x-request-id", given.parse().unwrap());
        let grpc_ok = viewer.get_cluster_status(status_request).await.unwrap();
        let grpc_ok = grpc_ok
            .metadata()
            .get("x-request-id")
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let mut ghost_request = tonic::Request::new(v1::GetWorkloadRequest {
            workload_id: id("ghost"),
        });
        ghost_request
            .metadata_mut()
            .insert("x-request-id", given.parse().unwrap());
        let grpc_refused = viewer.get_workload(ghost_request).await.unwrap_err();
        let grpc_refused = grpc_refused
            .metadata()
            .get("x-request-id")
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        for (rest, grpc) in [
            (rest_ok.request_id(), &grpc_ok),
            (rest_refused.request_id(), &grpc_refused),
        ] {
            if kept {
                tally.same("a request ID the client gave", &json!(rest), &json!(grpc));
                assert_eq!(rest, given);
            } else {
                assert!(
                    rest.starts_with("node-a-") && grpc.starts_with("node-a-"),
                    "{rest} {grpc}"
                );
                tally.compared += 1;
            }
        }
    }

    // Who is asking, and what they may do.
    kinds.insert(
        tally.same_error(
            "no token",
            &http.call(get("/v1/cluster/status")).await,
            cluster
                .scheduler(None)
                .await
                .get_cluster_status(v1::GetClusterStatusRequest {})
                .await,
            Paths::Same,
        ),
    );
    tally.same_error(
        "a token nobody knows",
        &http
            .call(get("/v1/cluster/status").token("no-such-token"))
            .await,
        cluster
            .scheduler(Some("no-such-token"))
            .await
            .get_cluster_status(v1::GetClusterStatusRequest {})
            .await,
        Paths::Same,
    );
    kinds.insert(
        tally.same_error(
            "a viewer who submits",
            &http
                .call(
                    post("/v1/workloads")
                        .token(VIEWER_TOKEN)
                        .json(&body_of(&job("v", 1))),
                )
                .await,
            viewer.submit_workload(submit_grpc(&job("v", 1))).await,
            Paths::Same,
        ),
    );
    tally.same_error(
        "a user who administers",
        &http.call(get("/v1/admin/policy").token(USER_TOKEN)).await,
        cluster
            .admin(Some(USER_TOKEN))
            .await
            .get_policy(v1::GetPolicyRequest {})
            .await,
        Paths::Same,
    );
    tally.same_error(
        "a user of another tenant who withdraws",
        &http
            .call(delete("/v1/workloads/serve").token(GLOBEX_USER_TOKEN))
            .await,
        cluster
            .scheduler(Some(GLOBEX_USER_TOKEN))
            .await
            .withdraw_workload(v1::WithdrawWorkloadRequest {
                workload_id: id("serve"),
            })
            .await,
        Paths::Same,
    );

    // A server that does not lead: a second one on the same store.
    let follower = Cluster::start_on(quick("node-b"), cluster.store.clone());
    let engine = follower.server.state().engine.clone();
    until("the second server has looked", || {
        engine.status().mirror_revision.get() > 0
    })
    .await;
    kinds.insert(
        tally.same_error(
            "a cycle asked of a follower",
            &follower
                .http
                .call(post("/v1/admin/cycles").token(ADMIN_TOKEN))
                .await,
            follower
                .admin(Some(ADMIN_TOKEN))
                .await
                .trigger_cycle(v1::TriggerCycleRequest {})
                .await,
            Paths::Same,
        ),
    );
    follower.server.shutdown().await;

    // Every kind the service layer can answer with was held up to both
    // transports.
    assert_eq!(
        kinds,
        BTreeSet::from([
            "ALREADY_EXISTS",
            "CONFLICT",
            "FAILED_PRECONDITION",
            "INVALID_ARGUMENT",
            "NOT_FOUND",
            "NOT_LEADER",
            "PERMISSION_DENIED",
            "UNAUTHENTICATED",
        ])
    );
    tally.report("errors");
    cluster.server.shutdown().await;
}

// ---------------------------------------------------------------------
// Who may do what
// ---------------------------------------------------------------------

/// Every operation both transports have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Submit,
    Withdraw,
    Get,
    List,
    Resize,
    Preview,
    Explain,
    QueueStatus,
    ClusterStatus,
    WatchNotices,
    WatchDecisions,
    Bootstrap,
    Topology,
    TopologySpec,
    Domain,
    Allocations,
    Reservations,
    PushSignal,
    SetHealth,
    InjectFault,
    TriggerCycle,
    GetPolicy,
    SetPolicy,
}

const OPS: [Op; 23] = [
    Op::Submit,
    Op::Withdraw,
    Op::Get,
    Op::List,
    Op::Resize,
    Op::Preview,
    Op::Explain,
    Op::QueueStatus,
    Op::ClusterStatus,
    Op::WatchNotices,
    Op::WatchDecisions,
    Op::Bootstrap,
    Op::Topology,
    Op::TopologySpec,
    Op::Domain,
    Op::Allocations,
    Op::Reservations,
    Op::PushSignal,
    Op::SetHealth,
    Op::InjectFault,
    Op::TriggerCycle,
    Op::GetPolicy,
    Op::SetPolicy,
];

fn health_record() -> HealthRecord {
    HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(31)),
        HealthState::Suspect,
        RiskScore::MIN,
        Vec::new(),
        Timestamp::from_millis(1),
    )
}

fn bootstrap_parts() -> (Value, v1::BootstrapRequest) {
    let project = topsched_api::topsched_model::tenancy::Project {
        id: "research".parse().unwrap(),
        tenant: common::tenant_id("acme"),
    };
    (
        json!({
            "topology": common::topology_spec(),
            "tenants": common::tenants(),
            "projects": [project],
            "queues": common::queues(),
            "classes": common::classes(),
        }),
        v1::BootstrapRequest {
            topology: Some(v1::TopologySpec::from(&common::topology_spec())),
            tenants: common::tenants().iter().map(v1::Tenant::from).collect(),
            projects: vec![v1::Project::from(&project)],
            queues: common::queues().iter().map(v1::Queue::from).collect(),
            classes: common::classes()
                .iter()
                .map(v1::PriorityClass::from)
                .collect(),
            policy_toml: String::new(),
        },
    )
}

/// The request `op` is over REST. `tag` names what the request writes,
/// so that no two requests of a test write the same thing.
fn rest_request(op: Op, tag: &str) -> Req {
    match op {
        Op::Submit => post("/v1/workloads").json(&body_of(&job(&format!("new-{tag}"), 1))),
        Op::Withdraw => delete(&format!("/v1/workloads/x-{tag}")),
        Op::Get => get("/v1/workloads/seen"),
        Op::List => get("/v1/workloads"),
        Op::Resize => {
            post(&format!("/v1/workloads/r-{tag}/resize")).json(&json!({ "replicas": 1 }))
        }
        Op::Preview => post("/v1/workloads/preview").json(&body_of(&job("probe", 1))),
        Op::Explain => get("/v1/workloads/seen/explain"),
        Op::QueueStatus => get("/v1/queues/a/status"),
        Op::ClusterStatus => get("/v1/cluster/status"),
        Op::WatchNotices => get("/v1/notices/stream"),
        Op::WatchDecisions => get("/v1/decisions/stream"),
        Op::Bootstrap => post("/v1/admin/bootstrap").json(&bootstrap_parts().0),
        Op::Topology => get("/v1/admin/topology"),
        Op::TopologySpec => get("/v1/admin/topology/spec"),
        Op::Domain => get("/v1/admin/domains/0"),
        Op::Allocations => get("/v1/admin/allocations"),
        Op::Reservations => get("/v1/admin/reservations"),
        Op::PushSignal => post("/v1/admin/signals").json(&Signal::JobFinished {
            workload: wid("ghost"),
        }),
        Op::SetHealth => put("/v1/admin/health").json(&health_record()),
        Op::InjectFault => {
            post("/v1/admin/faults").json(&json!({ "kind": "link-down", "link": 0 }))
        }
        Op::TriggerCycle => post("/v1/admin/cycles"),
        Op::GetPolicy => get("/v1/admin/policy"),
        Op::SetPolicy => {
            put("/v1/admin/policy").json(&json!({ "name": format!("spare-{tag}"), "version": 1 }))
        }
    }
}

/// Calls `op` over gRPC.
async fn grpc_call(op: Op, tag: &str, s: &mut Scheduler, a: &mut Admin) -> Result<(), Status> {
    let seen = || "seen".to_owned();
    match op {
        Op::Submit => s
            .submit_workload(submit_grpc(&job(&format!("new-{tag}"), 1)))
            .await
            .map(drop),
        Op::Withdraw => s
            .withdraw_workload(v1::WithdrawWorkloadRequest {
                workload_id: format!("x-{tag}"),
            })
            .await
            .map(drop),
        Op::Get => s
            .get_workload(v1::GetWorkloadRequest {
                workload_id: seen(),
            })
            .await
            .map(drop),
        Op::List => s
            .list_workloads(v1::ListWorkloadsRequest::default())
            .await
            .map(drop),
        Op::Resize => s
            .resize_workload(v1::ResizeWorkloadRequest {
                workload_id: format!("r-{tag}"),
                replicas: 1,
            })
            .await
            .map(drop),
        Op::Preview => s
            .preview_placement(v1::PreviewPlacementRequest {
                workload: Some(v1::Workload::from(&job("probe", 1))),
            })
            .await
            .map(drop),
        Op::Explain => s
            .explain(v1::ExplainRequest {
                workload_id: seen(),
            })
            .await
            .map(drop),
        Op::QueueStatus => s
            .get_queue_status(v1::GetQueueStatusRequest {
                queue_id: "a".into(),
            })
            .await
            .map(drop),
        Op::ClusterStatus => s
            .get_cluster_status(v1::GetClusterStatusRequest {})
            .await
            .map(drop),
        Op::WatchNotices => s
            .watch_notices(v1::WatchNoticesRequest { from_cycle: None })
            .await
            .map(drop),
        Op::WatchDecisions => s
            .watch_decisions(v1::WatchDecisionsRequest {
                workload_id: None,
                from_cycle: None,
            })
            .await
            .map(drop),
        Op::Bootstrap => a.bootstrap(bootstrap_parts().1).await.map(drop),
        Op::Topology => a
            .get_topology(v1::GetTopologyRequest::default())
            .await
            .map(drop),
        Op::TopologySpec => a
            .get_topology_spec(v1::GetTopologySpecRequest {})
            .await
            .map(drop),
        Op::Domain => a
            .get_domain(v1::GetDomainRequest { domain_id: 0 })
            .await
            .map(drop),
        Op::Allocations => a
            .list_allocations(v1::ListAllocationsRequest::default())
            .await
            .map(drop),
        Op::Reservations => a
            .list_reservations(v1::ListReservationsRequest::default())
            .await
            .map(drop),
        Op::PushSignal => a
            .push_signal(v1::PushSignalRequest {
                signal: Some(v1::Signal::from(&Signal::JobFinished {
                    workload: wid("ghost"),
                })),
            })
            .await
            .map(drop),
        Op::SetHealth => a
            .set_health(v1::SetHealthRequest {
                record: Some(v1::HealthRecord::from(&health_record())),
            })
            .await
            .map(drop),
        Op::InjectFault => a
            .inject_fault(v1::InjectFaultRequest {
                fault: Some(v1::FaultSpec {
                    kind: Some(v1::fault_spec::Kind::LinkDown(v1::fault_spec::LinkDown {
                        link_id: 0,
                    })),
                }),
            })
            .await
            .map(drop),
        Op::TriggerCycle => a.trigger_cycle(v1::TriggerCycleRequest {}).await.map(drop),
        Op::GetPolicy => a.get_policy(v1::GetPolicyRequest {}).await.map(drop),
        Op::SetPolicy => a
            .set_policy(v1::SetPolicyRequest {
                name: format!("spare-{tag}"),
                version: 1,
                policy_toml: String::new(),
                expected_revision: None,
            })
            .await
            .map(drop),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn authorization_agrees() {
    let cluster = Cluster::leading("node-a").await;
    let http = &cluster.http;
    let mut tally = Tally::default();
    let tokens: [(&str, Option<&str>); 7] = [
        ("none", None),
        ("unknown", Some("no-such-token")),
        ("viewer", Some(VIEWER_TOKEN)),
        ("user", Some(USER_TOKEN)),
        ("acme", Some(ACME_USER_TOKEN)),
        ("globex", Some(GLOBEX_USER_TOKEN)),
        ("admin", Some(ADMIN_TOKEN)),
    ];

    // Something to read, and for each caller that may write, on each
    // transport, a workload of its own to resize and one to withdraw.
    let mut setup = cluster.scheduler(Some(ADMIN_TOKEN)).await;
    setup
        .submit_workload(submit_grpc(&job("seen", 1)))
        .await
        .unwrap();
    cluster.placed("seen").await;
    for (who, _) in &tokens[3..] {
        for transport in ["rest", "grpc"] {
            for prefix in ["r", "x"] {
                let name = format!("{prefix}-{who}-{transport}");
                setup
                    .submit_workload(submit_grpc(&inference(&name, 1, 1, 1, 2)))
                    .await
                    .unwrap();
                cluster.placed(&name).await;
            }
        }
    }
    cluster.settled().await;

    let mut allowed = 0;
    let mut refused = BTreeSet::new();
    for (who, token) in tokens {
        let mut scheduler = cluster.scheduler(token).await;
        let mut admin = cluster.admin(token).await;
        for op in OPS {
            // Over REST: answered, or refused as a kind of error. A
            // stream that opens is not read to its end.
            let request = rest_request(op, &format!("{who}-rest")).maybe_token(token);
            let is_stream = matches!(op, Op::WatchNotices | Op::WatchDecisions);
            let opened = is_stream && http.open(request.clone()).await.0.is_success();
            let rest = if opened {
                "OK".to_owned()
            } else {
                let reply = http.call(request).await;
                if reply.status.is_success() {
                    "OK".to_owned()
                } else {
                    reply.json()["code"].as_str().unwrap().to_owned()
                }
            };
            // Over gRPC.
            let grpc = match grpc_call(op, &format!("{who}-grpc"), &mut scheduler, &mut admin).await
            {
                Ok(()) => "OK".to_owned(),
                Err(status) => kind_of(&status).to_owned(),
            };
            tally.same(&format!("{who} {op:?}"), &json!(rest), &json!(grpc));
            if rest == "OK" {
                allowed += 1;
            } else {
                refused.insert(rest);
            }
        }
    }
    // The same on both, and what the rules say: an administrator may do
    // all 23; a user of this tenant all but the 12 of the administrator;
    // a viewer and a user of another tenant only the 8 reads.
    assert_eq!(allowed, 23 + 11 + 11 + 8 + 8);
    assert_eq!(
        refused,
        BTreeSet::from(["PERMISSION_DENIED".to_owned(), "UNAUTHENTICATED".to_owned()])
    );
    tally.report("who may do what");
    cluster.server.shutdown().await;
}

// ---------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------

fn notice_json(event: v1::NoticeEvent) -> Value {
    let (cycle, seq, index, notice) = <(u64, u32, u32, Notice)>::try_from(event).unwrap();
    json!({ "cycle": cycle, "seq": seq, "index": index, "notice": notice })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streams_agree() {
    let cluster = Cluster::leading("node-a").await;
    let http = &cluster.http;
    let state = cluster.server.state().clone();
    let mut tally = Tally::default();
    let callers = [
        ("viewer", VIEWER_TOKEN),
        ("acme", ACME_USER_TOKEN),
        ("globex", GLOBEX_USER_TOKEN),
    ];

    // Both streams, over both transports, for three callers.
    let mut sse_decisions = Vec::new();
    let mut sse_notices = Vec::new();
    let mut grpc_decisions = Vec::new();
    let mut grpc_notices = Vec::new();
    for (_, token) in callers {
        sse_decisions.push(http.open(get("/v1/decisions/stream").token(token)).await.2);
        sse_notices.push(http.open(get("/v1/notices/stream").token(token)).await.2);
        let mut client = cluster.scheduler(Some(token)).await;
        grpc_decisions.push(
            client
                .watch_decisions(v1::WatchDecisionsRequest {
                    workload_id: None,
                    from_cycle: None,
                })
                .await
                .unwrap()
                .into_inner(),
        );
        grpc_notices.push(
            client
                .watch_notices(v1::WatchNoticesRequest { from_cycle: None })
                .await
                .unwrap()
                .into_inner(),
        );
    }
    let (decisions_before, notices_before) = (
        state.decisions.stats().received,
        state.notices.stats().received,
    );

    // Things happen: placements, resizes that tell runtimes to rebind,
    // a withdrawal.
    let mut user = cluster.scheduler(Some(USER_TOKEN)).await;
    for n in 0..3 {
        let name = format!("serve-{n}");
        user.submit_workload(submit_grpc(&inference(&name, 1, 2, 1, 3)))
            .await
            .unwrap();
        cluster.placed(&name).await;
        http.call(
            post(&format!("/v1/workloads/{name}/resize"))
                .token(USER_TOKEN)
                .json(&json!({ "replicas": 2 })),
        )
        .await
        .expect(202);
    }
    user.submit_workload(submit_grpc(&job("big", 64)))
        .await
        .unwrap();
    until("the resizes were carried out", || {
        let view = state.view();
        (0..3).all(|n| {
            view.snapshot
                .allocations()
                .values()
                .any(|a| a.workload() == &wid(&format!("serve-{n}")) && a.ranks().len() == 4)
        })
    })
    .await;
    http.call(delete("/v1/workloads/big").token(USER_TOKEN))
        .await
        .expect(202);
    until(
        "big has ended",
        || matches!(state.view().records.get(&wid("big")), Some((record, _)) if !record.is_live()),
    )
    .await;
    // What was sent, and that it has all been sent.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let decisions = (state.decisions.stats().received - decisions_before) as usize;
    let notices = (state.notices.stats().received - notices_before) as usize;
    assert!(
        decisions >= 7 && notices >= 3,
        "{decisions} decisions, {notices} notices"
    );

    // The viewer is sent all of it, over either transport: the same
    // events, in the same order, with the same IDs.
    let mut seen_decisions = Vec::new();
    for n in 0..decisions {
        let event = sse_decisions[0].expect().await;
        let record = tokio::time::timeout(Duration::from_secs(20), grpc_decisions[0].message())
            .await
            .expect("a decision in time")
            .unwrap()
            .unwrap()
            .record
            .unwrap();
        assert_eq!(event.event.as_deref(), Some("decision"));
        assert_eq!(event.id, Some(record.cycle.to_string()));
        let record = core(&DecisionRecord::try_from(record).unwrap());
        tally.same(&format!("decision {n}"), &event.json(), &record);
        seen_decisions.push(record);
    }
    let mut seen_notices = Vec::new();
    for n in 0..notices {
        let event = sse_notices[0].expect().await;
        let sent = tokio::time::timeout(Duration::from_secs(20), grpc_notices[0].message())
            .await
            .expect("a notice in time")
            .unwrap()
            .unwrap()
            .event
            .unwrap();
        assert_eq!(event.event.as_deref(), Some("notice"));
        assert_eq!(
            event.id,
            Some(format!("{}.{}.{}", sent.cycle, sent.seq, sent.index))
        );
        let sent = notice_json(sent);
        tally.same(&format!("notice {n}"), &event.json(), &sent);
        seen_notices.push(sent);
    }

    // The tenant's own caller is sent what concerns the tenant, the
    // same over both; another tenant's nothing, over both.
    let of_acme: Vec<&Value> = seen_decisions
        .iter()
        .filter(|d| !d["workload"].is_null())
        .collect();
    assert!(!of_acme.is_empty() && of_acme.len() < seen_decisions.len() + 1);
    for expected in &of_acme {
        let event = sse_decisions[1].expect().await;
        let record = grpc_decisions[1]
            .message()
            .await
            .unwrap()
            .unwrap()
            .record
            .unwrap();
        tally.same(
            "a decision for the tenant's caller",
            &event.json(),
            &core(&DecisionRecord::try_from(record).unwrap()),
        );
        assert_eq!(&&event.json(), expected);
    }
    for expected in seen_notices
        .iter()
        .filter(|n| n["notice"].get("warning").is_none())
    {
        let event = sse_notices[1].expect().await;
        let sent = grpc_notices[1]
            .message()
            .await
            .unwrap()
            .unwrap()
            .event
            .unwrap();
        tally.same(
            "a notice for the tenant's caller",
            &event.json(),
            &notice_json(sent),
        );
        assert_eq!(&event.json(), expected);
    }
    for stream in sse_decisions.iter_mut().chain(sse_notices.iter_mut()) {
        stream.quiet().await;
    }
    for stream in &mut grpc_decisions {
        assert!(
            tokio::time::timeout(Duration::from_millis(200), stream.message())
                .await
                .is_err()
        );
    }
    for stream in &mut grpc_notices {
        assert!(
            tokio::time::timeout(Duration::from_millis(200), stream.message())
                .await
                .is_err()
        );
    }
    tally.compared += 2;

    // Replayed from a cycle: the same events again, over both.
    let from = seen_notices[0]["cycle"].as_u64().unwrap();
    let mut replayed_sse = http
        .open(get(&format!("/v1/notices/stream?from_cycle={from}")).token(VIEWER_TOKEN))
        .await
        .2;
    let mut replayed_grpc = cluster
        .scheduler(Some(VIEWER_TOKEN))
        .await
        .watch_notices(v1::WatchNoticesRequest {
            from_cycle: Some(from),
        })
        .await
        .unwrap()
        .into_inner();
    for expected in &seen_notices {
        let event = replayed_sse.expect().await;
        let sent = replayed_grpc
            .message()
            .await
            .unwrap()
            .unwrap()
            .event
            .unwrap();
        tally.same("a notice replayed", &event.json(), &notice_json(sent));
        assert_eq!(&event.json(), expected);
    }

    // And when the server stops, both are told so, in the same words.
    let stopping = cluster.server.clone();
    let stopped = tokio::spawn(async move { stopping.shutdown().await });
    let last = sse_notices[0].expect().await;
    assert_eq!(last.event.as_deref(), Some("error"));
    let status = loop {
        match grpc_notices[0].message().await {
            Ok(Some(_)) => {}
            Ok(None) => panic!("the stream ended without saying why"),
            Err(status) => break status,
        }
    };
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(kind_of(&status), last.json()["code"]);
    tally.same(
        "the last word of a stream",
        &last.json()["message"],
        &json!(status.message()),
    );
    assert!(stopped.await.unwrap().is_clean());
    tally.report("streams");
}
