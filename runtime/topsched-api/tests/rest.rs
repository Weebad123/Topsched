//! The REST API, called in process through its router: that every route
//! answers as the route table says and refuses what it should, with the
//! status, the code and the field path it should; the request IDs; the
//! probes and the metrics; and the limits.

mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::Router;
use http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use common::grpc::{config, GLOBEX_USER_TOKEN};
use common::rest::{call, delete, get, is_json, open, post, put, Req};
use common::{
    inference, job, training, Harness, ACME_USER_TOKEN, ADMIN_TOKEN, USER_TOKEN, VIEWER_TOKEN,
};
use topsched_api::config::ApiConfig;
use topsched_api::rest::handlers::METRICS_CONTENT_TYPE;
use topsched_api::rest::router;
use topsched_api::topsched_engine::topsched_core::cycle::Signal;
use topsched_api::topsched_engine::topsched_store::KvStore;
use topsched_api::topsched_engine::{CollectingSink, Engine, SharedClock};
use topsched_api::topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_api::topsched_model::ids::{GpuId, Timestamp, WorkloadId};
use topsched_api::topsched_model::topology::TopologyLevel;
use topsched_api::topsched_model::workload::Workload;
use topsched_api::ApiState;

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

/// A workload as a client writes it: the core's JSON, without the time
/// of submission, which is the server's to say.
fn body_of(workload: &Workload) -> Value {
    let mut value = serde_json::to_value(workload).unwrap();
    value.as_object_mut().unwrap().remove("submitted_at");
    value
}

fn submit(workload: &Workload) -> Req {
    post("/v1/workloads")
        .token(USER_TOKEN)
        .json(&body_of(workload))
}

/// A leading engine and the REST API in front of it.
async fn leading(node: &str) -> (Harness, Router) {
    let h = Harness::start_with(config(node));
    h.lead().await;
    let api = router(h.state.clone());
    (h, api)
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
// The scheduler
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn submit_and_get_a_workload() {
    let (h, api) = leading("node-a").await;
    let reply = call(&api, submit(&job("w1", 2))).await;
    let created = reply.expect(201);
    assert!(is_json(&reply));
    assert_eq!(created["workload_id"], "w1");
    assert!(created["revision"].as_u64().unwrap() > 0);
    assert_eq!(created.as_object().unwrap().len(), 2);

    // The view is the service's own, as the core's serde writes it.
    let got = call(&api, get("/v1/workloads/w1").token(VIEWER_TOKEN))
        .await
        .expect(200);
    let (record, revision) = h
        .services
        .workloads
        .get(&common::viewer(), &wid("w1"))
        .unwrap();
    let view = h.services.workloads.view_of(&record, revision);
    if got["revision"] == json!(revision) {
        assert_eq!(got, serde_json::to_value(&view).unwrap());
    }
    assert_eq!(got["spec"]["id"], "w1");
    assert_eq!(got["spec"]["kind"], "batch");
    // The server's clock says when it was submitted.
    assert_eq!(got["spec"]["submitted_at"], json!(h.state.now()));
    assert!(["pending", "running"].contains(&got["status"]["phase"].as_str().unwrap()));

    // A time the client sends is replaced, not believed.
    let mut dated = body_of(&job("w2", 1));
    dated["submitted_at"] = json!(1);
    call(&api, post("/v1/workloads").token(USER_TOKEN).json(&dated))
        .await
        .expect(201);
    let got = call(&api, get("/v1/workloads/w2").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(got["spec"]["submitted_at"], json!(h.state.now()));

    call(&api, get("/v1/workloads/ghost").token(VIEWER_TOKEN))
        .await
        .expect_error(404, "NOT_FOUND", None);
    call(&api, get("/v1/workloads/Not%20An%20Id").token(VIEWER_TOKEN))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("workload_id"));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_body_that_is_wrong_is_refused_at_its_field() {
    let (h, api) = leading("node-a").await;
    let send = |body: Value| {
        let api = api.clone();
        async move { call(&api, post("/v1/workloads").token(USER_TOKEN).json(&body)).await }
    };
    let good = body_of(&job("w1", 2));
    let with = |change: fn(&mut Value)| {
        let mut body = good.clone();
        change(&mut body);
        body
    };

    // No body, and a body that is not JSON: the document as a whole.
    let reply = call(&api, post("/v1/workloads").token(USER_TOKEN)).await;
    let body = reply.expect_error(400, "INVALID_ARGUMENT", None);
    assert!(
        body["message"].as_str().unwrap().contains("no body"),
        "{body}"
    );
    let reply = call(
        &api,
        post("/v1/workloads").token(USER_TOKEN).raw("{\"id\": "),
    )
    .await;
    let body = reply.expect_error(400, "INVALID_ARGUMENT", None);
    assert!(
        body["message"].as_str().unwrap().starts_with("not JSON"),
        "{body}"
    );
    assert_eq!(
        send(json!([1, 2])).await.expect(400)["code"],
        "INVALID_ARGUMENT"
    );
    send(json!("a workload"))
        .await
        .expect_error(400, "INVALID_ARGUMENT", None);

    // Unknown fields, at any depth, are refused and named.
    send(with(|b| b["bogus"] = json!(1))).await.expect_error(
        400,
        "INVALID_ARGUMENT",
        Some("bogus"),
    );
    let body = send(with(|b| b["role_sets"][0]["replica"] = json!(3)))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("role_sets[0].replica"));
    assert_eq!(body["message"], "unknown field");
    send(with(|b| b["lifecycle"] = json!({ "preemptable": true })))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("lifecycle.preemptable"));

    // A value of the wrong type, a value the core refuses, a field left
    // out: each at its path.
    send(with(|b| b["role_sets"][0]["replicas"] = json!("two")))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("role_sets[0].replicas"));
    send(with(|b| b["id"] = json!("Not An Id")))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("id"));
    send(with(|b| b["kind"] = json!("gaming")))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("kind"));
    send(with(|b| b["role_sets"][0]["gpus_per_replica"] = json!(0)))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("role_sets[0]"));
    let body = send(with(|b| {
        b.as_object_mut().unwrap().remove("queue");
    }))
    .await
    .expect_error(400, "INVALID_ARGUMENT", None);
    assert!(
        body["message"].as_str().unwrap().contains("queue"),
        "{body}"
    );
    // What the workload as a whole breaks is the document's.
    let body = send(with(|b| b["role_sets"] = json!([])))
        .await
        .expect_error(400, "INVALID_ARGUMENT", None);
    assert!(body["message"].as_str().unwrap().contains("role"), "{body}");

    // Nothing of it was written.
    let list = call(&api, get("/v1/workloads").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(list["workloads"], json!([]));

    // What the cluster refuses.
    send(good.clone()).await.expect(201);
    send(good.clone())
        .await
        .expect_error(409, "ALREADY_EXISTS", None);
    send(with(|b| {
        b["id"] = json!("w2");
        b["queue"] = json!("nowhere");
    }))
    .await
    .expect_error(412, "FAILED_PRECONDITION", None);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn who_may_submit() {
    let (h, api) = leading("node-a").await;
    let body = body_of(&job("w1", 1));
    let as_token = |token: Option<&'static str>, body: Value| {
        let api = api.clone();
        async move { call(&api, post("/v1/workloads").maybe_token(token).json(&body)).await }
    };
    let reply = as_token(None, body.clone()).await;
    reply.expect_error(401, "UNAUTHENTICATED", None);
    assert_eq!(reply.header("www-authenticate"), Some("Bearer"));
    as_token(Some("no-such-token"), body.clone())
        .await
        .expect_error(401, "UNAUTHENTICATED", None);
    as_token(Some(VIEWER_TOKEN), body.clone())
        .await
        .expect_error(403, "PERMISSION_DENIED", None);
    // A viewer is not told what is wrong with what it sent.
    as_token(Some(VIEWER_TOKEN), json!({ "nonsense": true }))
        .await
        .expect_error(403, "PERMISSION_DENIED", None);
    as_token(Some(GLOBEX_USER_TOKEN), body.clone())
        .await
        .expect_error(403, "PERMISSION_DENIED", None);
    assert_eq!(
        call(&api, get("/v1/workloads").token(VIEWER_TOKEN))
            .await
            .expect(200)["workloads"],
        json!([])
    );
    as_token(Some(ACME_USER_TOKEN), body).await.expect(201);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_workloads_with_filters_and_pages() {
    let (h, api) = leading("node-a").await;
    for n in 0..7 {
        call(&api, submit(&job(&format!("w{n}"), 1)))
            .await
            .expect(201);
    }
    placed(&h, "w6").await;
    call(&api, submit(&job("waiting", 64))).await.expect(201);
    h.settle().await;
    let list = |query: &str| {
        let api = api.clone();
        let path = format!("/v1/workloads{query}");
        async move { call(&api, get(&path).token(VIEWER_TOKEN)).await }
    };
    let ids = |body: &Value| -> Vec<String> {
        body["workloads"]
            .as_array()
            .unwrap()
            .iter()
            .map(|view| view["spec"]["id"].as_str().unwrap().to_owned())
            .collect()
    };

    // Page by page to the end: every workload once, in ID order.
    let mut all = Vec::new();
    let mut token = String::new();
    let mut pages = 0;
    loop {
        let body = list(&format!("?page_size=3&page_token={token}"))
            .await
            .expect(200);
        assert!(body["workloads"].as_array().unwrap().len() <= 3);
        all.extend(ids(&body));
        pages += 1;
        match body.get("next_page_token") {
            Some(next) => token = next.as_str().unwrap().to_owned(),
            // The last page says nothing of a next one.
            None => break,
        }
    }
    let mut expected: Vec<String> = (0..7).map(|n| format!("w{n}")).collect();
    expected.push("waiting".into());
    assert_eq!(all, expected);
    assert!(pages >= 3);

    // Filters; a parameter left empty is a parameter left out.
    assert_eq!(
        ids(&list("?queue=&tenant=&phase=&page_size=&page_token=")
            .await
            .expect(200)),
        expected
    );
    assert_eq!(ids(&list("?phase=running").await.expect(200)).len(), 7);
    assert_eq!(
        ids(&list("?phase=pending&queue=a&tenant=acme").await.expect(200)),
        ["waiting"]
    );
    assert_eq!(
        ids(&list("?phase=pending,running").await.expect(200)),
        expected
    );
    assert_eq!(
        ids(&list("?phase=pending&phase=running").await.expect(200)),
        expected
    );
    assert_eq!(
        ids(&list("?phase=withdrawn").await.expect(200)),
        Vec::<String>::new()
    );
    assert_eq!(
        ids(&list("?queue=b").await.expect(200)),
        Vec::<String>::new()
    );
    assert_eq!(
        ids(&list("?tenant=globex").await.expect(200)),
        Vec::<String>::new()
    );

    // Refusals, each at its parameter.
    for (query, path) in [
        ("?phase=sleeping", "phase"),
        ("?phase=running,running", "phase"),
        ("?queue=Not%20A%20Queue", "queue"),
        ("?tenant=a&tenant=b", "tenant"),
        ("?page_size=many", "page_size"),
        ("?page_size=1000000", "page_size"),
        ("?page_token=nonsense", "page_token"),
        ("?phases=running", "phases"),
        ("?limit=3", "limit"),
    ] {
        list(query)
            .await
            .expect_error(400, "INVALID_ARGUMENT", Some(path));
    }
    // A token of one listing is refused in another.
    let first = list("?page_size=2").await.expect(200);
    let token = first["next_page_token"].as_str().unwrap();
    list(&format!("?page_size=2&queue=a&page_token={token}"))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("page_token"));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn withdraw_resize_and_explain() {
    let h = Harness::start_with(config("node-a"));
    let api = router(h.state.clone());
    // Before the engine leads, a workload has no decision yet.
    call(&api, submit(&job("early", 1))).await.expect(201);
    let reply = call(&api, get("/v1/workloads/early/explain").token(VIEWER_TOKEN)).await;
    let body = reply.expect_error(404, "NOT_FOUND", None);
    assert_eq!(body["message"], "decision about workload early not found");
    call(&api, get("/v1/workloads/ghost/explain").token(VIEWER_TOKEN))
        .await
        .expect_error(404, "NOT_FOUND", None);

    h.lead().await;
    call(&api, submit(&inference("serve", 2, 2, 1, 4)))
        .await
        .expect(201);
    placed(&h, "serve").await;
    call(&api, submit(&training("train", 1, 4)))
        .await
        .expect(201);
    placed(&h, "train").await;
    call(&api, submit(&job("big", 64))).await.expect(201);
    h.settle().await;

    // Explain: the decision, as the core writes it.
    let decision = call(&api, get("/v1/workloads/train/explain").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(
        decision,
        serde_json::to_value(h.handle.explain(&wid("train")).unwrap()).unwrap()
    );
    assert_eq!(decision["kind"], "placed");
    assert_eq!(decision["workload"], "train");

    // Resize.
    let resize = |id: &str, body: Value, token: &'static str| {
        let api = api.clone();
        let path = format!("/v1/workloads/{id}/resize");
        async move { call(&api, post(&path).token(token).json(&body)).await }
    };
    let accepted = resize("serve", json!({ "replicas": 3 }), USER_TOKEN)
        .await
        .expect(202);
    assert!(accepted["revision"].as_u64().unwrap() > 0);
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
    resize("serve", json!({ "replicas": 9 }), USER_TOKEN)
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("replicas"));
    resize("serve", json!({ "replicas": "three" }), USER_TOKEN)
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("replicas"));
    resize("serve", json!({ "replicas": 3, "now": true }), USER_TOKEN)
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("now"));
    resize("serve", json!({}), USER_TOKEN)
        .await
        .expect_error(400, "INVALID_ARGUMENT", None);
    resize("train", json!({ "replicas": 2 }), USER_TOKEN)
        .await
        .expect_error(412, "FAILED_PRECONDITION", None);
    resize("ghost", json!({ "replicas": 2 }), USER_TOKEN)
        .await
        .expect_error(404, "NOT_FOUND", None);
    resize("serve", json!({ "replicas": 2 }), VIEWER_TOKEN)
        .await
        .expect_error(403, "PERMISSION_DENIED", None);
    resize("ghost", json!({ "replicas": 2 }), VIEWER_TOKEN)
        .await
        .expect_error(403, "PERMISSION_DENIED", None);
    resize("serve", json!({ "replicas": 2 }), GLOBEX_USER_TOKEN)
        .await
        .expect_error(403, "PERMISSION_DENIED", None);

    // Withdraw.
    let withdraw = |id: &str, token: &'static str| {
        let api = api.clone();
        let path = format!("/v1/workloads/{id}");
        async move { call(&api, delete(&path).token(token)).await }
    };
    withdraw("big", VIEWER_TOKEN)
        .await
        .expect_error(403, "PERMISSION_DENIED", None);
    withdraw("big", GLOBEX_USER_TOKEN)
        .await
        .expect_error(403, "PERMISSION_DENIED", None);
    withdraw("ghost", USER_TOKEN)
        .await
        .expect_error(404, "NOT_FOUND", None);
    assert_eq!(withdraw("big", USER_TOKEN).await.expect(202), json!({}));
    let state = h.state.clone();
    h.drive_until(
        "big has ended",
        || matches!(state.view().records.get(&wid("big")), Some((record, _)) if !record.is_live()),
    )
    .await;
    let view = call(&api, get("/v1/workloads/big").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(view["status"]["phase"], "withdrawn");
    withdraw("big", USER_TOKEN)
        .await
        .expect_error(412, "FAILED_PRECONDITION", None);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_workload_called_preview_is_a_workload() {
    let (h, api) = leading("node-a").await;
    call(&api, submit(&job("preview", 64))).await.expect(201);
    let view = call(&api, get("/v1/workloads/preview").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(view["spec"]["id"], "preview");
    // Under its own name, too: the routes with an ID after them.
    let reply = call(
        &api,
        get("/v1/workloads/preview/explain").token(VIEWER_TOKEN),
    )
    .await;
    if reply.status != StatusCode::OK {
        let body = reply.expect_error(404, "NOT_FOUND", None);
        assert_eq!(body["message"], "decision about workload preview not found");
    }
    call(
        &api,
        post("/v1/workloads/preview/resize")
            .token(USER_TOKEN)
            .json(&json!({ "replicas": 1 })),
    )
    .await
    .expect_error(412, "FAILED_PRECONDITION", None);
    call(&api, delete("/v1/workloads/preview").token(USER_TOKEN))
        .await
        .expect(202);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preview_queue_and_cluster_status() {
    let (h, api) = leading("node-a").await;
    let preview = |workload: &Workload| {
        let api = api.clone();
        let body = body_of(workload);
        async move {
            call(
                &api,
                post("/v1/workloads/preview")
                    .token(VIEWER_TOKEN)
                    .json(&body),
            )
            .await
        }
    };
    let fits = preview(&training("probe", 2, 4)).await.expect(200);
    let direct = h
        .services
        .workloads
        .preview(&common::viewer(), training("probe", 2, 4))
        .await
        .unwrap();
    assert_eq!(fits, serde_json::to_value(&direct).unwrap());
    assert_eq!(fits["placeable"], true);
    assert_eq!(fits["ranks"].as_array().unwrap().len(), 8);
    assert!(fits["score"].is_object() && fits["scope"].is_u64());
    let too_big = preview(&training("huge", 5, 8)).await.expect(200);
    assert_eq!(too_big["placeable"], false);
    assert_eq!(too_big["ranks"], json!([]));
    assert!(!too_big["reasons"].as_array().unwrap().is_empty());
    call(
        &api,
        post("/v1/workloads/preview")
            .token(VIEWER_TOKEN)
            .json(&json!({ "id": "x" })),
    )
    .await
    .expect_error(400, "INVALID_ARGUMENT", None);
    // A preview writes nothing.
    call(&api, get("/v1/workloads/probe").token(VIEWER_TOKEN))
        .await
        .expect_error(404, "NOT_FOUND", None);

    // A queue.
    call(&api, submit(&training("fill", 2, 8)))
        .await
        .expect(201);
    placed(&h, "fill").await;
    for id in ["q1", "q2"] {
        call(&api, submit(&job(id, 20))).await.expect(201);
    }
    let state = h.state.clone();
    h.drive_until("two wait in queue a", || {
        state.view().queues.pending_count(&"a".parse().unwrap()) == 2
    })
    .await;
    let queue = call(&api, get("/v1/queues/a/status").token(VIEWER_TOKEN))
        .await
        .expect(200);
    let direct = h
        .services
        .cluster
        .queue_status(&common::viewer(), &"a".parse().unwrap())
        .unwrap();
    assert_eq!(queue, serde_json::to_value(&direct).unwrap());
    assert_eq!(
        (queue["pending"].as_u64(), queue["running"].as_u64()),
        (Some(2), Some(1))
    );
    assert_eq!(
        queue["usage"],
        json!([{ "model": "h100-sxm", "guaranteed": 16, "limit": 32, "in_use": 16 }])
    );
    assert_eq!(queue["order"][0]["workload"], "q1");
    assert_eq!(queue["order"][1]["position"], 1);
    call(&api, get("/v1/queues/nowhere/status").token(VIEWER_TOKEN))
        .await
        .expect_error(404, "NOT_FOUND", None);
    call(
        &api,
        get("/v1/queues/No%20Queue/status").token(VIEWER_TOKEN),
    )
    .await
    .expect_error(400, "INVALID_ARGUMENT", Some("queue_id"));

    // The cluster.
    let handle = h.handle.clone();
    common::until("the status counts the run", || handle.status().running == 1).await;
    let cluster = call(&api, get("/v1/cluster/status").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(cluster["leader"], true);
    assert!(cluster["epoch"].as_u64().unwrap() > 0);
    assert_eq!(
        (cluster["running"].as_u64(), cluster["pending"].as_u64()),
        (Some(1), Some(2))
    );
    assert_eq!(
        cluster["free_gpus"],
        json!([{ "model": "h100-sxm", "count": 16 }])
    );
    assert_eq!(cluster["topology"]["gpu_count"], 32);
    assert_eq!(
        cluster["topology"]["gpu_models"],
        json!([{ "model": "h100-sxm", "count": 32 }])
    );
    assert!(cluster["topology"]["levels"]
        .as_array()
        .unwrap()
        .contains(&json!({ "level": "node", "count": 4 })));
    call(
        &api,
        get("/v1/cluster/status?verbose=1").token(VIEWER_TOKEN),
    )
    .await
    .expect_error(400, "INVALID_ARGUMENT", Some("verbose"));
    h.stop().await;
}

// ---------------------------------------------------------------------
// The administrator
// ---------------------------------------------------------------------

fn bootstrap_body() -> Value {
    json!({
        "topology": common::topology_spec(),
        "tenants": common::tenants(),
        "projects": [{ "id": "research", "tenant": "acme" }],
        "queues": common::queues(),
        "classes": common::classes(),
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrap_and_policy() {
    let (h, api) = leading("node-a").await;
    let admin = |request: Req| {
        let api = api.clone();
        async move { call(&api, request.token(ADMIN_TOKEN)).await }
    };
    // Bootstrapped already: nothing to write.
    let again = admin(post("/v1/admin/bootstrap").json(&bootstrap_body()))
        .await
        .expect(200);
    assert_eq!(
        again,
        json!({ "revision": h.store.current_revision(), "changed": false })
    );
    let with = |change: fn(&mut Value)| {
        let mut body = bootstrap_body();
        change(&mut body);
        body
    };
    admin(post("/v1/admin/bootstrap").json(&with(|b| b["policy_toml"] = json!("no_such = 1"))))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("policy_toml"));
    admin(post("/v1/admin/bootstrap").json(&with(|b| b["projects"] = json!([]))))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("queues[0].project_id"));
    admin(post("/v1/admin/bootstrap").json(&with(|b| b["extra"] = json!(1))))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("extra"));
    admin(
        post("/v1/admin/bootstrap").json(&with(|b| b["queues"][1]["fair_share_weight"] = json!(0))),
    )
    .await
    .expect_error(400, "INVALID_ARGUMENT", Some("queues[1]"));
    admin(post("/v1/admin/bootstrap").json(&with(|b| {
        b["topology"]["generator"]["num_sus"] = json!(3);
    })))
    .await
    .expect_error(412, "FAILED_PRECONDITION", None);

    // The topology's spec, as it was bootstrapped.
    let stored = admin(get("/v1/admin/topology/spec")).await.expect(200);
    assert_eq!(
        stored,
        json!({ "spec": serde_json::to_value(common::topology_spec()).unwrap() })
    );
    admin(get("/v1/admin/topology/spec?level=leaf"))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("level"));

    // The policy, read and written by compare-and-swap.
    let policy = admin(get("/v1/admin/policy")).await.expect(200);
    let direct = h.services.admin.get_policy(&common::admin()).unwrap();
    assert_eq!(policy, serde_json::to_value(&direct).unwrap());
    assert_eq!(
        (policy["name"].as_str(), policy["version"].as_u64()),
        (Some("default"), Some(1))
    );
    assert!(policy["toml"].as_str().unwrap().contains("tie_shuffle"));
    let set = |body: Value| {
        let api = api.clone();
        async move { call(&api, put("/v1/admin/policy").token(ADMIN_TOKEN).json(&body)).await }
    };
    let written = set(json!({ "name": "default", "version": 2 }))
        .await
        .expect(200);
    let revision = written["revision"].as_u64().unwrap();
    set(json!({ "name": "default", "version": 2 }))
        .await
        .expect_error(409, "CONFLICT", None);
    set(json!({ "name": "default", "version": 2, "expected_revision": revision - 1 }))
        .await
        .expect_error(409, "CONFLICT", None);
    let rewritten = set(json!({
        "name": "default", "version": 2, "policy_toml": "tie_shuffle = true",
        "expected_revision": revision,
    }))
    .await
    .expect(200);
    assert!(rewritten["revision"].as_u64().unwrap() > revision);
    set(json!({ "name": "default", "version": 3, "policy_toml": "not = [toml" }))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("policy_toml"));
    set(json!({ "name": "Bad Name!", "version": 3 }))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("name"));
    set(json!({ "name": "default", "version": "three" }))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("version"));
    set(json!({ "name": "default", "version": 3, "toml": "" }))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("toml"));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn topology_domains_allocations_and_reservations() {
    let (h, api) = leading("node-a").await;
    for n in 0..4 {
        call(&api, submit(&job(&format!("w{n}"), 2)))
            .await
            .expect(201);
    }
    placed(&h, "w3").await;
    h.settle().await;
    let admin = |path: String| {
        let api = api.clone();
        async move { call(&api, get(&path).token(ADMIN_TOKEN)).await }
    };
    let view = h.state.view();

    // The topology, page by page.
    let mut domains = Vec::new();
    let mut token = String::new();
    loop {
        let body = admin(format!("/v1/admin/topology?page_size=4&page_token={token}"))
            .await
            .expect(200);
        assert_eq!(body["summary"]["gpu_count"], 32);
        domains.extend(body["domains"].as_array().unwrap().iter().cloned());
        match body.get("next_page_token") {
            Some(next) => token = next.as_str().unwrap().to_owned(),
            None => break,
        }
    }
    let mut expected: Vec<_> = view.topology.domains().cloned().collect();
    expected.sort_by_key(|domain| domain.id());
    assert_eq!(
        Value::Array(domains),
        serde_json::to_value(&expected).unwrap()
    );
    let nodes = admin("/v1/admin/topology?level=node".into())
        .await
        .expect(200);
    assert_eq!(nodes["domains"].as_array().unwrap().len(), 4);
    admin("/v1/admin/topology?level=rack".into())
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("level"));
    admin("/v1/admin/topology?page_token=zz".into())
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("page_token"));

    // One domain.
    let node = view.topology.domains_at(TopologyLevel::Node)[0];
    let detail = admin(format!("/v1/admin/domains/{}", node.get()))
        .await
        .expect(200);
    let direct = h.services.cluster.domain(&common::admin(), node).unwrap();
    assert_eq!(detail, serde_json::to_value(&direct).unwrap());
    assert_eq!(detail["gpus"].as_array().unwrap().len(), 8);
    assert_eq!(detail["free"].as_array().unwrap().len(), 1);
    admin("/v1/admin/domains/9999".into())
        .await
        .expect_error(404, "NOT_FOUND", None);
    admin("/v1/admin/domains/first".into()).await.expect_error(
        400,
        "INVALID_ARGUMENT",
        Some("domain_id"),
    );

    // Allocations.
    let all = admin("/v1/admin/allocations".into()).await.expect(200);
    let stored: Vec<_> = view.snapshot.allocations().values().cloned().collect();
    assert_eq!(all["allocations"], serde_json::to_value(&stored).unwrap());
    assert!(all.get("next_page_token").is_none());
    let first = admin("/v1/admin/allocations?page_size=3".into())
        .await
        .expect(200);
    assert_eq!(first["allocations"].as_array().unwrap().len(), 3);
    let rest = admin(format!(
        "/v1/admin/allocations?page_size=3&page_token={}",
        first["next_page_token"].as_str().unwrap()
    ))
    .await
    .expect(200);
    assert_eq!(rest["allocations"].as_array().unwrap().len(), 1);
    let of_w2 = admin("/v1/admin/allocations?workload=w2&state=committed".into())
        .await
        .expect(200);
    assert_eq!(of_w2["allocations"].as_array().unwrap().len(), 1);
    assert_eq!(of_w2["allocations"][0]["workload"], "w2");
    let none = admin("/v1/admin/allocations?state=released,rolled-back".into())
        .await
        .expect(200);
    assert_eq!(none["allocations"], json!([]));
    admin("/v1/admin/allocations?state=flying".into())
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("state"));
    admin("/v1/admin/allocations?workload=Bad%20Id".into())
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("workload"));

    // Reservations.
    let reservations = admin("/v1/admin/reservations?state=active".into())
        .await
        .expect(200);
    assert!(reservations["reservations"].is_array());
    admin("/v1/admin/reservations?state=42".into())
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("state"));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn signals_health_faults_and_cycles() {
    let (h, api) = leading("node-a").await;
    let admin = |request: Req| {
        let api = api.clone();
        async move { call(&api, request.token(ADMIN_TOKEN)).await }
    };

    // A signal reaches the next cycle.
    call(&api, submit(&job("big", 64))).await.expect(201);
    h.settle().await;
    let signal = Signal::Withdraw {
        workload: wid("big"),
    };
    assert_eq!(
        admin(post("/v1/admin/signals").json(&signal))
            .await
            .expect(202),
        json!({})
    );
    let state = h.state.clone();
    h.drive_until(
        "big has ended",
        || matches!(state.view().records.get(&wid("big")), Some((record, _)) if !record.is_live()),
    )
    .await;
    admin(post("/v1/admin/signals").json(&json!({ "explode": {} })))
        .await
        .expect_error(400, "INVALID_ARGUMENT", None);
    admin(post("/v1/admin/signals").json(&json!({ "withdraw": { "workload": "Bad Id" } })))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("withdraw.workload"));
    // An unknown field inside a variant is named with the variant.
    admin(post("/v1/admin/signals").json(&json!({ "withdraw": { "workload": "big", "now": 1 } })))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("withdraw.now"));

    // Health records.
    let record = |gpu: u32| {
        HealthRecord::new(
            ComponentRef::Gpu(GpuId::new(gpu)),
            HealthState::Degraded,
            RiskScore::new(300).unwrap(),
            vec!["ecc errors".into()],
            Timestamp::from_millis(5),
        )
    };
    let first = admin(put("/v1/admin/health").json(&record(3)))
        .await
        .expect(200);
    let second = admin(put("/v1/admin/health").json(&record(3)))
        .await
        .expect(200);
    assert!(second["revision"].as_u64() > first["revision"].as_u64());
    admin(put("/v1/admin/health").json(&record(999)))
        .await
        .expect_error(404, "NOT_FOUND", None);
    let mut bad = serde_json::to_value(record(3)).unwrap();
    bad["state"] = json!("melting");
    admin(put("/v1/admin/health").json(&bad))
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some("state"));
    // POST is not how health is written.
    let reply = admin(post("/v1/admin/health").json(&record(3))).await;
    assert_eq!(reply.status, StatusCode::METHOD_NOT_ALLOWED);

    // Faults: one record each.
    let faults = [
        (
            json!({ "kind": "gpu-fault", "gpu": 5, "state": "quarantined", "reason": "xid 79" }),
            "quarantined",
        ),
        (
            json!({ "kind": "gpu-fault", "gpu": 6, "state": "suspect" }),
            "suspect",
        ),
        (json!({ "kind": "link-down", "link": 0 }), "quarantined"),
        (json!({ "kind": "node-down", "node": 1 }), "quarantined"),
        (json!({ "kind": "plane-down", "plane": 2 }), "quarantined"),
        (
            json!({ "kind": "repair-component", "component": { "gpu": 5 } }),
            "healthy",
        ),
    ];
    let mut last = second["revision"].as_u64().unwrap();
    for (fault, state) in faults {
        let body = admin(post("/v1/admin/faults").json(&fault))
            .await
            .expect(200);
        assert_eq!(body["applied"].as_array().unwrap().len(), 1, "{fault}");
        assert_eq!(body["applied"][0]["state"], state, "{fault}");
        assert!(body["revision"].as_u64().unwrap() > last);
        last = body["revision"].as_u64().unwrap();
    }
    for (fault, path) in [
        (json!({ "kind": "meteor" }), Some("kind")),
        (json!({ "gpu": 5 }), None),
        (
            json!({ "kind": "link-down", "link": 0, "for": "ever" }),
            None,
        ),
        (
            json!({ "kind": "gpu-fault", "gpu": 5, "state": "broken" }),
            None,
        ),
    ] {
        admin(post("/v1/admin/faults").json(&fault))
            .await
            .expect_error(400, "INVALID_ARGUMENT", path);
    }
    admin(post("/v1/admin/faults").json(&json!({ "kind": "plane-down", "plane": 99 })))
        .await
        .expect_error(404, "NOT_FOUND", None);

    // A cycle, on the leader.
    let before = h.handle.status().last_cycle.map_or(0, |cycle| cycle.number);
    assert_eq!(
        admin(post("/v1/admin/cycles")).await.expect(202),
        json!({ "accepted": true })
    );
    let handle = h.handle.clone();
    h.drive_until("a cycle ran", || {
        handle
            .status()
            .last_cycle
            .is_some_and(|cycle| cycle.number > before)
    })
    .await;

    // And on a follower: 503, and the code says why.
    let follower = Engine::start(
        common::engine_config("node-b"),
        h.store.clone(),
        h.clock.clone() as SharedClock,
        Arc::new(CollectingSink::new()),
    )
    .unwrap();
    let following =
        router(ApiState::new(follower.clone(), h.store.clone(), config("node-b")).unwrap());
    let reply = call(&following, post("/v1/admin/cycles").token(ADMIN_TOKEN)).await;
    let body = reply.expect_error(503, "NOT_LEADER", None);
    assert_eq!(body["message"], "not the leader");
    // What does not need the lead is answered by a follower too.
    let cluster = call(&following, get("/v1/cluster/status").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(cluster["leader"], false);
    follower.shutdown().await;
    h.stop().await;
}

/// Every route that is not a stream or a probe, with a request that
/// would be answered.
fn every_route() -> Vec<(&'static str, Req)> {
    let record = HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(0)),
        HealthState::Suspect,
        RiskScore::MIN,
        Vec::new(),
        Timestamp::from_millis(1),
    );
    vec![
        (
            "SubmitWorkload",
            post("/v1/workloads").json(&body_of(&job("fresh", 1))),
        ),
        ("ListWorkloads", get("/v1/workloads")),
        ("GetWorkload", get("/v1/workloads/w1")),
        ("WithdrawWorkload", delete("/v1/workloads/w1")),
        (
            "ResizeWorkload",
            post("/v1/workloads/w1/resize").json(&json!({ "replicas": 1 })),
        ),
        (
            "PreviewPlacement",
            post("/v1/workloads/preview").json(&body_of(&job("probe", 1))),
        ),
        ("Explain", get("/v1/workloads/w1/explain")),
        ("GetQueueStatus", get("/v1/queues/a/status")),
        ("GetClusterStatus", get("/v1/cluster/status")),
        ("WatchNotices", get("/v1/notices/stream")),
        ("WatchDecisions", get("/v1/decisions/stream")),
        (
            "Bootstrap",
            post("/v1/admin/bootstrap").json(&bootstrap_body()),
        ),
        ("GetTopology", get("/v1/admin/topology")),
        ("GetTopologySpec", get("/v1/admin/topology/spec")),
        ("GetDomain", get("/v1/admin/domains/0")),
        ("ListAllocations", get("/v1/admin/allocations")),
        ("ListReservations", get("/v1/admin/reservations")),
        (
            "PushSignal",
            post("/v1/admin/signals").json(&Signal::JobFinished {
                workload: wid("ghost"),
            }),
        ),
        ("SetHealth", put("/v1/admin/health").json(&record)),
        (
            "InjectFault",
            post("/v1/admin/faults").json(&json!({ "kind": "link-down", "link": 0 })),
        ),
        ("TriggerCycle", post("/v1/admin/cycles")),
        ("GetPolicy", get("/v1/admin/policy")),
        (
            "SetPolicy",
            put("/v1/admin/policy").json(&json!({ "name": "spare", "version": 1 })),
        ),
        ("Metrics", get("/metrics")),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_route_needs_a_token_and_the_role_its_operation_asks_for() {
    let (h, api) = leading("node-a").await;
    call(&api, submit(&inference("w1", 1, 1, 1, 2)))
        .await
        .expect(201);
    placed(&h, "w1").await;
    h.settle().await;
    let revision = h.store.current_revision();
    // The status of a route's answer, without reading a stream to its
    // end.
    let status = |request: Req| {
        let api = api.clone();
        async move { open(&api, request).await.0.as_u16() }
    };

    for token in [None, Some("no-such-token")] {
        for (name, request) in every_route() {
            assert_eq!(status(request.maybe_token(token)).await, 401, "{name}");
        }
    }
    let writes = ["SubmitWorkload", "WithdrawWorkload", "ResizeWorkload"];
    let admin_only = |name: &str| {
        !writes.contains(&name)
            && every_route()
                .iter()
                .position(|(route, _)| *route == name)
                .unwrap()
                >= 11
            && name != "Metrics"
    };
    for (name, request) in every_route() {
        let expected = if writes.contains(&name) || admin_only(name) {
            403
        } else {
            200
        };
        assert_eq!(
            status(request.token(VIEWER_TOKEN)).await,
            expected,
            "viewer {name}"
        );
    }
    for token in [USER_TOKEN, ACME_USER_TOKEN, GLOBEX_USER_TOKEN] {
        for (name, request) in every_route()
            .into_iter()
            .filter(|(name, _)| admin_only(name))
        {
            assert_eq!(status(request.token(token)).await, 403, "{token} {name}");
        }
    }
    for (name, request) in every_route()
        .into_iter()
        .filter(|(name, _)| writes.contains(name))
    {
        assert_eq!(
            status(request.token(GLOBEX_USER_TOKEN)).await,
            403,
            "globex {name}"
        );
    }
    // None of the refusals wrote anything.
    assert_eq!(h.store.current_revision(), revision);
    // The administrator: all of them.
    for (name, request) in every_route() {
        let code = status(request.token(ADMIN_TOKEN)).await;
        assert!((200..300).contains(&code), "admin {name}: {code}");
    }
    h.stop().await;
}

// ---------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_probes_need_no_token_and_readiness_follows_the_lifecycle() {
    let (h, api) = leading("node-a").await;
    for path in ["/healthz", "/readyz"] {
        for token in [None, Some("garbage"), Some(VIEWER_TOKEN)] {
            let reply = call(&api, get(path).maybe_token(token)).await;
            reply.expect(200);
            assert!(reply.header("x-request-id").is_some());
        }
    }
    assert_eq!(
        call(&api, get("/healthz")).await.json(),
        json!({ "status": "ok" })
    );
    assert_eq!(
        call(&api, get("/readyz")).await.json(),
        json!({ "status": "ready" })
    );

    // Draining: not ready, still alive, still serving.
    h.state.lifecycle.drain();
    let reply = call(&api, get("/readyz")).await;
    let body = reply.expect_error(503, "UNAVAILABLE", None);
    assert_eq!(body["message"], "the server is shutting down");
    call(&api, get("/healthz")).await.expect(200);
    call(&api, get("/v1/cluster/status").token(VIEWER_TOKEN))
        .await
        .expect(200);
    h.stop().await;

    // An engine that stops is not ready either.
    let other = Harness::start_with(config("node-b"));
    let api = router(other.state.clone());
    call(&api, get("/readyz")).await.expect(200);
    other.handle.shutdown().await;
    call(&api, get("/readyz")).await.expect(503);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_metrics_are_prometheus_text_at_the_configured_path() {
    let (h, api) = leading("node-a").await;
    let reply = call(&api, get("/metrics").token(VIEWER_TOKEN)).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(
        reply.header("content-type"),
        Some("text/plain; version=0.0.4")
    );
    assert_eq!(METRICS_CONTENT_TYPE, "text/plain; version=0.0.4");
    assert!(reply.text().contains("topsched_"), "{}", reply.text());
    assert_eq!(
        reply.text(),
        h.services.admin.scrape(&common::viewer()).unwrap()
    );
    call(&api, get("/metrics"))
        .await
        .expect_error(401, "UNAUTHENTICATED", None);
    h.stop().await;

    // Somewhere else, if the settings say so.
    let moved = Harness::start_with(ApiConfig {
        metrics_path: "/internal/metrics".into(),
        ..config("node-b")
    });
    let api = router(moved.state.clone());
    let reply = call(&api, get("/internal/metrics").token(ADMIN_TOKEN)).await;
    assert_eq!(reply.header("content-type"), Some(METRICS_CONTENT_TYPE));
    call(&api, get("/metrics").token(ADMIN_TOKEN))
        .await
        .expect_error(404, "NOT_FOUND", None);
    moved.stop().await;
}

#[test]
fn a_metrics_path_that_is_a_route_of_the_api_is_refused() {
    for path in [
        "/healthz",
        "/readyz",
        "/v1",
        "/v1/workloads",
        "/",
        "/{id}",
        "/a b",
        "/*rest",
    ] {
        let config = ApiConfig {
            metrics_path: path.into(),
            ..config("node-a")
        };
        let error = config.validate().expect_err(path);
        assert!(
            error.to_string().contains("metrics_path"),
            "{path}: {error}"
        );
    }
    for path in [
        "/metrics",
        "/internal/metrics",
        "/m",
        "/v1metrics",
        "/ops/prom.txt",
    ] {
        ApiConfig {
            metrics_path: path.into(),
            ..config("node-a")
        }
        .validate()
        .unwrap_or_else(|error| panic!("{path}: {error}"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_response_names_its_request() {
    let (h, api) = leading("node-a").await;
    // The server's own names: the node and a counter.
    let first = call(&api, get("/v1/cluster/status").token(VIEWER_TOKEN)).await;
    let second = call(&api, get("/v1/cluster/status").token(VIEWER_TOKEN)).await;
    assert!(first.request_id().starts_with("node-a-"));
    assert_ne!(first.request_id(), second.request_id());

    // A name the client gives is kept: in the header and in an error.
    let reply = call(
        &api,
        get("/v1/workloads/ghost")
            .token(VIEWER_TOKEN)
            .header("x-request-id", "trace-42:a_b.c"),
    )
    .await;
    assert_eq!(reply.request_id(), "trace-42:a_b.c");
    assert_eq!(reply.expect(404)["request_id"], "trace-42:a_b.c");
    let reply = call(&api, get("/healthz").header("x-request-id", "probe-7")).await;
    assert_eq!(reply.request_id(), "probe-7");

    // One the server does not accept is replaced.
    let long = "x".repeat(129);
    for bad in [
        "",
        "has space",
        "ta\tb",
        "semi;colon",
        "quo\"te",
        "sl/ash",
        long.as_str(),
    ] {
        let reply = call(
            &api,
            get("/v1/cluster/status")
                .token(VIEWER_TOKEN)
                .header("x-request-id", bad),
        )
        .await;
        assert!(
            reply.request_id().starts_with("node-a-"),
            "{bad:?}: {}",
            reply.request_id()
        );
    }
    let longest = "y".repeat(128);
    let reply = call(&api, get("/healthz").header("x-request-id", &longest)).await;
    assert_eq!(reply.request_id(), longest);

    // Whatever answers: the layer, the router, a handler.
    let named = |request: Req| request.header("x-request-id", "mine");
    for (request, status) in [
        (named(get("/v1/cluster/status")), 401),
        (named(get("/v1/no/such/route").token(VIEWER_TOKEN)), 404),
        (named(delete("/v1/cluster/status").token(VIEWER_TOKEN)), 405),
        (named(get("/v1/admin/policy").token(VIEWER_TOKEN)), 403),
        (named(post("/v1/workloads").token(USER_TOKEN).raw("{")), 400),
        (named(get("/v1/notices/stream").token(VIEWER_TOKEN)), 200),
    ] {
        let (code, headers, _) = open(&api, request).await;
        assert_eq!(code.as_u16(), status);
        assert_eq!(headers["x-request-id"], "mine", "{status}");
    }
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_is_no_route_and_what_is_no_method() {
    let (h, api) = leading("node-a").await;
    let reply = call(&api, get("/v1/nothing/here").token(VIEWER_TOKEN)).await;
    let body = reply.expect_error(404, "NOT_FOUND", None);
    assert_eq!(body["message"], "route /v1/nothing/here not found");
    // Without a token, nothing is said of what exists.
    call(&api, get("/v1/nothing/here"))
        .await
        .expect_error(401, "UNAUTHENTICATED", None);

    let reply = call(&api, put("/v1/cluster/status").token(VIEWER_TOKEN)).await;
    assert_eq!(reply.status, StatusCode::METHOD_NOT_ALLOWED);
    assert!(
        reply.header("allow").unwrap().contains("GET"),
        "{:?}",
        reply.headers
    );
    let body = reply.json();
    assert_eq!(body["code"], "METHOD_NOT_ALLOWED");
    assert_eq!(body["request_id"], reply.request_id());
    h.stop().await;
}

// ---------------------------------------------------------------------
// The limits
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_body_above_the_limit_is_a_413() {
    let mut small = config("node-a");
    small.limits.max_request_bytes = 2_048;
    let h = Harness::start_with(small);
    let api = router(h.state.clone());
    let big =
        json!({ "name": "big", "version": 1, "policy_toml": format!("# {}\n", "x".repeat(8_000)) });
    let bytes = serde_json::to_vec(&big).unwrap();
    // Told by its length, and found out as it is read.
    for request in [
        put("/v1/admin/policy").token(ADMIN_TOKEN).json(&big),
        put("/v1/admin/policy")
            .token(ADMIN_TOKEN)
            .json(&big)
            .header("content-length", &bytes.len().to_string()),
    ] {
        let reply = call(&api, request).await;
        let body = reply.expect_error(413, "RESOURCE_EXHAUSTED", None);
        assert!(
            body["message"].as_str().unwrap().contains("2048 bytes"),
            "{body}"
        );
    }
    // Nothing of it was written, and one within the limit is.
    call(
        &api,
        put("/v1/admin/policy")
            .token(ADMIN_TOKEN)
            .json(&json!({ "name": "big", "version": 1, "policy_toml": "# small\n" })),
    )
    .await
    .expect(200);
    h.stop().await;
}

/// A request whose body never comes.
fn stalled(path: &str, token: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header("authorization", format!("Bearer {token}"))
        .body(Body::from_stream(futures_util::stream::pending::<
            Result<Vec<u8>, std::io::Error>,
        >()))
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_more_requests_at_once_than_the_limit_and_none_wait() {
    let mut tight = config("node-a");
    tight.limits.max_concurrent_requests = 2;
    let h = Harness::start_with(tight);
    let api = router(h.state.clone());
    // Two are in, and held.
    let held: Vec<_> = (0..2)
        .map(|_| tokio::spawn(api.clone().oneshot(stalled("/v1/workloads", USER_TOKEN))))
        .collect();
    let in_flight = h.state.lifecycle.in_flight().clone();
    common::until("both are in flight", || in_flight.count() == 2).await;

    // The third is refused at once: it does not queue.
    let reply = tokio::time::timeout(
        Duration::from_secs(5),
        call(&api, get("/v1/cluster/status").token(VIEWER_TOKEN)),
    )
    .await
    .expect("refused without waiting");
    let body = reply.expect_error(429, "RESOURCE_EXHAUSTED", None);
    assert!(
        body["message"]
            .as_str()
            .unwrap()
            .contains("2 concurrent requests"),
        "{body}"
    );
    // The probes pass no limit.
    call(&api, get("/healthz")).await.expect(200);
    call(&api, get("/readyz")).await.expect(200);

    // The places come back when the two are gone.
    for request in held {
        request.abort();
    }
    common::until("none is in flight", || in_flight.count() == 0).await;
    call(&api, get("/v1/cluster/status").token(VIEWER_TOKEN))
        .await
        .expect(200);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_that_takes_too_long_is_a_503_and_a_stream_is_not_timed() {
    let mut quick = config("node-a");
    quick.limits.request_timeout_ms = 100;
    quick.limits.max_concurrent_requests = 1;
    let h = Harness::start_with(quick);
    let api = router(h.state.clone());

    let started = std::time::Instant::now();
    let response = api
        .clone()
        .oneshot(stalled("/v1/workloads", USER_TOKEN))
        .await
        .unwrap();
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(response.headers().contains_key("x-request-id"));
    let bytes = http_body_util::BodyExt::collect(response.into_body())
        .await
        .unwrap()
        .to_bytes();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["code"], "UNAVAILABLE");
    assert!(
        body["message"].as_str().unwrap().contains("100 ms"),
        "{body}"
    );

    // A stream outlives the time limit, and once open takes no place.
    let (status, headers, mut stream) =
        open(&api, get("/v1/notices/stream").token(VIEWER_TOKEN)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "text/event-stream");
    tokio::time::sleep(Duration::from_millis(400)).await;
    stream.quiet().await;
    assert_eq!(h.state.lifecycle.in_flight().count(), 0);
    call(&api, get("/v1/cluster/status").token(VIEWER_TOKEN))
        .await
        .expect(200);
    h.stop().await;
}
