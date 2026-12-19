//! The server: starting it, where it listens, and above all how it
//! stops, in the order it promises.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;
use tonic::Code;
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::health_client::HealthClient;
use tonic_health::pb::HealthCheckRequest;

use common::rest::{get, post, Http};
use common::server::{channel, quick, refuses, Cluster, RawRequest};
use common::{bootstrapped, inference, job, until, USER_TOKEN, VIEWER_TOKEN};
use topsched_api::config::{ApiConfig, TlsConfig};
use topsched_api::server::serve_until;
use topsched_api::streams::SHUTTING_DOWN;
use topsched_api::topsched_engine::config::StoreBackend;
use topsched_api::topsched_engine::leader::leader_key;
use topsched_api::topsched_engine::topsched_core::prelude::PolicyConfig;
use topsched_api::topsched_engine::topsched_store::{KvStore, MemoryStore};
use topsched_api::topsched_engine::{bootstrap, open_store, EngineError, Shutdown};
use topsched_api::topsched_model::ids::DurationMs;
use topsched_api::topsched_model::workload::Workload;
use topsched_api::topsched_proto::v1;
use topsched_api::{ApiServer, ServerError};

fn body_of(workload: &Workload) -> Value {
    let mut value = serde_json::to_value(workload).unwrap();
    value.as_object_mut().unwrap().remove("submitted_at");
    value
}

async fn health_of(cluster: &Cluster, service: &str) -> ServingStatus {
    HealthClient::new(cluster.channel().await)
        .check(HealthCheckRequest {
            service: service.to_owned(),
        })
        .await
        .unwrap()
        .into_inner()
        .status()
}

// ---------------------------------------------------------------------
// Starting
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_listens_where_the_system_puts_it_and_serves_both_transports() {
    let cluster = Cluster::leading("node-a").await;
    let (grpc, http) = (cluster.grpc_addr(), cluster.http_addr());
    assert!(grpc.ip().is_loopback() && http.ip().is_loopback());
    assert!(grpc.port() != 0 && http.port() != 0 && grpc.port() != http.port());
    assert!(format!("{:?}", cluster.server).contains(&http.port().to_string()));

    // Both transports, on one engine.
    cluster.http.call(get("/healthz")).await.expect(200);
    cluster.http.call(get("/readyz")).await.expect(200);
    for service in [
        "",
        "topsched.v1.SchedulerService",
        "topsched.v1.AdminService",
    ] {
        assert_eq!(health_of(&cluster, service).await, ServingStatus::Serving);
    }
    cluster
        .http
        .call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&job("w1", 2))),
        )
        .await
        .expect(201);
    let view = cluster
        .scheduler(Some(VIEWER_TOKEN))
        .await
        .get_workload(v1::GetWorkloadRequest {
            workload_id: "w1".into(),
        })
        .await
        .unwrap()
        .into_inner()
        .view
        .unwrap();
    assert_eq!(view.spec.unwrap().id, "w1");
    assert_eq!(cluster.server.state().config.engine.node_id, "node-a");
    assert_eq!(cluster.server.failure(), None);

    let report = cluster.server.shutdown().await;
    assert!(report.is_clean(), "{report:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_keeps_a_server_from_starting() {
    // Settings that break a rule.
    let mut bad = quick("node-a");
    bad.limits.max_page_size = 0;
    let error = ApiServer::start_on(bad, bootstrapped()).unwrap_err();
    assert!(matches!(&error, ServerError::Config(_)), "{error:?}");
    assert!(
        error.to_string().contains("limits.max_page_size"),
        "{error}"
    );

    // TLS, which is refused rather than served in the clear.
    let tls = ApiConfig {
        tls: Some(TlsConfig {
            cert_path: "tls.crt".into(),
            key_path: "tls.key".into(),
            client_ca_path: None,
        }),
        ..quick("node-a")
    };
    let error = ApiServer::start_on(tls, bootstrapped()).unwrap_err();
    assert!(matches!(&error, ServerError::Config(_)), "{error:?}");
    assert!(error.to_string().contains("tls"), "{error}");

    // A store nobody bootstrapped: a store in memory, opened as the
    // settings say, always is one.
    let error = ApiServer::start(quick("node-a")).unwrap_err();
    assert!(
        matches!(&error, ServerError::Engine(EngineError::Bootstrap(_))),
        "{error:?}"
    );
    let empty: Arc<MemoryStore> = Arc::new(MemoryStore::default());
    assert!(matches!(
        ApiServer::start_on(quick("node-a"), empty),
        Err(ServerError::Engine(_))
    ));

    // An address that is taken.
    let first = Cluster::leading("node-a").await;
    for taken in [first.http_addr(), first.grpc_addr()] {
        let mut second = quick("node-b");
        second.http_addr = taken.to_string();
        let error = ApiServer::start_on(second, first.store.clone()).unwrap_err();
        assert!(
            matches!(&error, ServerError::Bind { what: "HTTP", addr, .. } if *addr == taken),
            "{error:?}"
        );
    }
    let mut second = quick("node-b");
    second.grpc_addr = first.http_addr().to_string();
    assert!(matches!(
        ApiServer::start_on(second, first.store.clone()),
        Err(ServerError::Bind { what: "gRPC", .. })
    ));
    // A start that failed left nothing behind: the first server leads
    // as before, and a second one starts beside it and follows.
    first.http.call(get("/readyz")).await.expect(200);
    let second = Cluster::start_on(quick("node-b"), first.store.clone());
    let status = second
        .http
        .call(get("/v1/cluster/status").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(status["leader"], false);
    second.server.shutdown().await;
    assert_eq!(
        first
            .http
            .call(get("/v1/cluster/status").token(VIEWER_TOKEN))
            .await
            .expect(200)["leader"],
        true
    );
    first.server.shutdown().await;
}

#[test]
fn a_server_is_started_inside_a_runtime() {
    let error = ApiServer::start_on(quick("node-a"), bootstrapped()).unwrap_err();
    assert!(matches!(error, ServerError::NoRuntime), "{error:?}");
}

/// The settings of a server on a redb file in `dir`, which is
/// bootstrapped.
fn on_disk(node: &str, dir: &std::path::Path) -> ApiConfig {
    let mut config = quick(node);
    config.engine.store = StoreBackend::Redb {
        path: dir.join("state.redb").to_string_lossy().into_owned(),
        checkpoint_every: 64,
    };
    let store = open_store(&config.engine).unwrap();
    bootstrap(
        &*store,
        &common::topology_spec(),
        &common::tenants(),
        &common::queues(),
        &common::classes(),
        &PolicyConfig::default(),
    )
    .unwrap();
    config
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_starts_on_the_store_its_settings_name_and_finds_it_again() {
    let dir = tempfile::tempdir().unwrap();
    let config = on_disk("node-a", dir.path());

    let server = ApiServer::start(config.clone()).unwrap();
    let http = Http::new(server.local_http_addr());
    let engine = server.state().engine.clone();
    until("it leads", || engine.status().leader).await;
    http.call(
        post("/v1/workloads")
            .token(USER_TOKEN)
            .json(&body_of(&job("kept", 2))),
    )
    .await
    .expect(201);
    let report = server.shutdown().await;
    assert!(report.is_clean(), "{report:?}");
    drop(server);
    drop(engine);

    // Started again, it has what it was told.
    let mut again = None;
    for _ in 0..200 {
        match ApiServer::start(config.clone()) {
            Ok(server) => {
                again = Some(server);
                break;
            }
            // The file is the first server's until its last task has
            // let go of it.
            Err(ServerError::Engine(EngineError::Store(_))) => {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            Err(other) => panic!("{other:?}"),
        }
    }
    let server = again.expect("the store is free again");
    let http = Http::new(server.local_http_addr());
    let view = http
        .call(get("/v1/workloads/kept").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(view["spec"]["id"], "kept");
    assert!(server.shutdown().await.is_clean());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn serve_until_serves_until_it_is_told_to_stop() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = on_disk("node-a", dir.path());
    // Addresses the test knows: free a moment ago.
    let free = || {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap()
    };
    let (grpc, http) = (free(), free());
    config.grpc_addr = grpc.to_string();
    config.http_addr = http.to_string();

    let stop = Shutdown::new();
    let served = tokio::spawn(serve_until(config, stop.clone()));
    let client = Http::new(http);
    let mut up = false;
    for _ in 0..400 {
        if client
            .send(get("/readyz"))
            .await
            .is_ok_and(|reply| reply.status == 200)
        {
            up = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(up, "the server never came up");
    assert!(channel(grpc).await.is_ok());
    assert!(!served.is_finished());

    stop.trigger();
    let result = tokio::time::timeout(Duration::from_secs(30), served)
        .await
        .expect("it stops in time")
        .unwrap();
    assert!(result.is_ok(), "{result:?}");
    assert!(refuses(http).await && refuses(grpc).await);

    // What cannot start says why.
    let unbootstrapped = serve_until(quick("node-b"), Shutdown::new()).await;
    assert!(
        matches!(unbootstrapped, Err(ServerError::Engine(_))),
        "{unbootstrapped:?}"
    );
}

// ---------------------------------------------------------------------
// Stopping
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_that_drains_says_so_and_goes_on_serving() {
    let cluster = Cluster::leading("node-a").await;
    cluster.http.call(get("/readyz")).await.expect(200);

    cluster.server.drain();
    // Step one alone: not ready, on both transports.
    let reply = cluster.http.call(get("/readyz")).await;
    reply.expect_error(503, "UNAVAILABLE", None);
    for service in [
        "",
        "topsched.v1.SchedulerService",
        "topsched.v1.AdminService",
    ] {
        let mut status = health_of(&cluster, service).await;
        for _ in 0..200 {
            if status == ServingStatus::NotServing {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
            status = health_of(&cluster, service).await;
        }
        assert_eq!(status, ServingStatus::NotServing, "{service}");
    }
    // Alive, and still answering: new connections, both transports,
    // reads and writes.
    cluster.http.call(get("/healthz")).await.expect(200);
    Http::new(cluster.http_addr())
        .call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&job("late", 1))),
        )
        .await
        .expect(201);
    cluster
        .scheduler(Some(VIEWER_TOKEN))
        .await
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap();
    // Draining twice is draining once.
    cluster.server.drain();
    assert!(cluster.server.shutdown().await.is_clean());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_closes_the_doors_stops_the_engine_and_is_done_once() {
    let cluster = Cluster::leading("node-a").await;
    let (grpc, http) = (cluster.grpc_addr(), cluster.http_addr());
    assert!(cluster.store.get(&leader_key(), None).unwrap().is_some());
    let stopping = cluster.server.state().engine.stopping();

    // Asked three times, twice at once: one shutdown, one report.
    let other = cluster.server.clone();
    let (a, b) = tokio::join!(cluster.server.shutdown(), other.shutdown());
    let c = cluster.server.shutdown().await;
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert!(a.is_clean(), "{a:?}");
    assert_eq!((a.in_flight, a.drained, a.cut.len()), (0, true, 0));
    assert!(a.engine.is_clean());
    // Nothing held it up: far inside the grace period of ten seconds.
    assert!(a.took < Duration::from_secs(5), "{:?}", a.took);

    // Nobody listens, the engine has stopped and given up the lead.
    assert!(refuses(http).await && refuses(grpc).await);
    assert!(stopping.is_triggered());
    assert!(cluster.store.get(&leader_key(), None).unwrap().is_none());
    assert!(cluster.server.state().lifecycle.is_draining());
    // The store moves no more.
    let revision = cluster.store.current_revision();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(cluster.store.current_revision(), revision);
    assert_eq!(cluster.server.failure(), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_in_flight_is_answered_before_the_server_stops() {
    let cluster = Cluster::leading("node-a").await;
    let state = cluster.server.state().clone();
    let http = cluster.http_addr();
    let body = serde_json::to_vec(&body_of(&job("straddler", 2))).unwrap();

    // A submission whose body is half sent when the shutdown begins.
    let request = RawRequest::begin(http, "POST", "/v1/workloads", USER_TOKEN, &body).await;
    let in_flight = state.lifecycle.in_flight().clone();
    until("the request is in flight", || in_flight.count() == 1).await;
    let server = cluster.server.clone();
    let started = Instant::now();
    let stopping = tokio::spawn(async move { server.shutdown().await });

    // The server says it is going and closes its doors...
    until("the server drains", || state.lifecycle.is_draining()).await;
    until("the doors are closed", || {
        std::net::TcpStream::connect(http).is_err()
    })
    .await;
    // ...and waits: for the request, and with the engine still up.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!stopping.is_finished(), "the server did not wait");
    assert!(
        !state.engine.stopping().is_triggered(),
        "the engine was stopped first"
    );
    assert!(state.engine.status().leader);

    // The rest of the body comes, and the request is answered in full.
    let (status, answer) = request.finish().await;
    assert_eq!(status, 201, "{answer}");
    let answer: Value = serde_json::from_str(&answer).unwrap();
    assert_eq!(answer["workload_id"], "straddler");

    let report = stopping.await.unwrap();
    assert!(report.is_clean(), "{report:?}");
    assert_eq!((report.in_flight, report.drained), (1, true));
    // It took as long as the request did, not the grace period.
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    // What it was told before it stopped, it kept.
    let stored = cluster
        .store
        .get(
            &topsched_api::topsched_engine::topsched_store::keys::Key::workload(
                &"straddler".parse().unwrap(),
            )
            .to_bytes(),
            None,
        )
        .unwrap();
    assert!(stored.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_that_never_ends_is_cut_when_the_grace_period_does() {
    let mut config = quick("node-a");
    config.engine.shutdown_grace = DurationMs::from_millis(400);
    let cluster = Cluster::leading_with(config).await;
    let state = cluster.server.state().clone();
    let body = serde_json::to_vec(&body_of(&job("never", 2))).unwrap();
    // Half a body, and then nothing, ever.
    let stuck = RawRequest::begin(
        cluster.http_addr(),
        "POST",
        "/v1/workloads",
        USER_TOKEN,
        &body,
    )
    .await;
    let in_flight = state.lifecycle.in_flight().clone();
    until("the request is in flight", || in_flight.count() == 1).await;

    let started = Instant::now();
    let report = cluster.server.shutdown().await;
    let took = started.elapsed();
    // It waited the grace period out, and no longer than it must.
    assert!(took >= Duration::from_millis(400), "{took:?}");
    assert!(took < Duration::from_secs(4), "{took:?}");
    assert_eq!((report.in_flight, report.drained), (1, false));
    assert!(!report.is_clean());
    // The request was not left hanging: it was answered that the
    // server is unavailable, and its connection closed.
    assert_eq!(report.cut, Vec::<&str>::new());
    assert_eq!(state.lifecycle.in_flight().count(), 0);
    let (status, answer) = stuck.answer().await;
    assert_eq!(status, 503, "{answer}");
    let answer: Value = serde_json::from_str(&answer).unwrap();
    assert_eq!(answer["code"], "UNAVAILABLE");
    assert!(
        answer["message"].as_str().unwrap().contains("shut down"),
        "{answer}"
    );
    // The half that came was not acted on.
    let key = topsched_api::topsched_engine::topsched_store::keys::Key::workload(
        &"never".parse().unwrap(),
    );
    assert!(cluster.store.get(&key.to_bytes(), None).unwrap().is_none());
    // The engine was stopped in order all the same.
    assert!(report.engine.is_clean(), "{:?}", report.engine);
    assert!(cluster.store.get(&leader_key(), None).unwrap().is_none());
    assert!(refuses(cluster.http_addr()).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streams_are_told_the_server_is_going_and_where_to_resume() {
    let cluster = Cluster::leading("node-a").await;
    let state = cluster.server.state().clone();
    // Streams of both kinds over both transports, some of them idle.
    let mut sse = Vec::new();
    let mut grpc_notices = Vec::new();
    let mut grpc_decisions = Vec::new();
    for _ in 0..3 {
        sse.push(
            cluster
                .http
                .open(get("/v1/notices/stream").token(VIEWER_TOKEN))
                .await
                .2,
        );
        sse.push(
            cluster
                .http
                .open(get("/v1/decisions/stream").token(VIEWER_TOKEN))
                .await
                .2,
        );
        let mut client = cluster.scheduler(Some(VIEWER_TOKEN)).await;
        grpc_notices.push(
            client
                .watch_notices(v1::WatchNoticesRequest { from_cycle: None })
                .await
                .unwrap()
                .into_inner(),
        );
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
    }
    // Something for them to have seen.
    cluster
        .http
        .call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&inference("serve", 1, 2, 1, 3))),
        )
        .await
        .expect(201);
    cluster.placed("serve").await;
    let last_cycle = state
        .engine
        .explain(&"serve".parse().unwrap())
        .unwrap()
        .cycle;

    let started = Instant::now();
    let report = cluster.server.shutdown().await;
    // Open streams do not hold a server up: they are ended.
    assert!(report.is_clean(), "{report:?}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );

    // Server-Sent Events: whatever was still to come, then one last
    // error event that says where to resume, then the end.
    for stream in &mut sse {
        let last = loop {
            let event = stream.expect().await;
            if event.event.as_deref() == Some("error") {
                break event;
            }
        };
        let end = last.json();
        assert_eq!(end["code"], "UNAVAILABLE");
        assert_eq!(end["message"], SHUTTING_DOWN);
        assert!(
            end["resume_cycle"].as_u64().unwrap() <= last_cycle + 50,
            "{end}"
        );
        assert!(end["request_id"].as_str().unwrap().starts_with("node-a-"));
        stream.closed().await;
    }
    // gRPC: UNAVAILABLE, in the same words.
    for stream in &mut grpc_notices {
        let status = loop {
            match stream.message().await {
                Ok(Some(_)) => {}
                Ok(None) => panic!("the stream ended without saying why"),
                Err(status) => break status,
            }
        };
        assert_eq!(status.code(), Code::Unavailable, "{status:?}");
        assert_eq!(status.message(), SHUTTING_DOWN);
    }
    for stream in &mut grpc_decisions {
        let status = loop {
            match stream.message().await {
                Ok(Some(_)) => {}
                Ok(None) => panic!("the stream ended without saying why"),
                Err(status) => break status,
            }
        };
        assert_eq!(status.code(), Code::Unavailable, "{status:?}");
        assert_eq!(status.message(), SHUTTING_DOWN);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_nobody_holds_a_handle_to_stops() {
    let Cluster {
        server,
        store,
        http,
    } = Cluster::leading("node-a").await;
    let addr = server.local_http_addr();
    let grpc = server.local_grpc_addr();
    let engine_stopping = server.state().engine.stopping();
    let clone = server.clone();
    drop(server);
    // A clone is a handle.
    http.call(get("/readyz")).await.expect(200);
    drop(clone);
    drop(http);
    until("nobody listens", || {
        std::net::TcpStream::connect(addr).is_err() && std::net::TcpStream::connect(grpc).is_err()
    })
    .await;
    // And with the server went its engine, and the lead.
    tokio::time::timeout(Duration::from_secs(20), engine_stopping.wait())
        .await
        .expect("the engine stops");
    until("the lead is given up", || {
        store.get(&leader_key(), None).unwrap().is_none()
    })
    .await;
}
