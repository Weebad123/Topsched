//! Resilience: that the server keeps its throughput on both transports
//! at once, under overload and under abuse; that its streams stay whole
//! meanwhile; and that it shuts down in order with all of that going
//! on. Every test measures what it asserts, and says what it measured.
//!
//! The tests run one at a time: each measures a rate, and would
//! measure the others' load otherwise.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tonic::Code;

use common::grpc::Scheduler;
use common::rest::{delete, get, post, put, Http, Req};
use common::server::{quick, refuses, Cluster, RawRequest};
use common::{inference, job, until, ADMIN_TOKEN, USER_TOKEN, VIEWER_TOKEN};
use topsched_api::streams::SHUTTING_DOWN;
use topsched_api::topsched_engine::leader::leader_key;
use topsched_api::topsched_engine::topsched_core::prelude::DecisionRecord;
use topsched_api::topsched_engine::topsched_store::KvStore;
use topsched_api::topsched_model::workload::Workload;
use topsched_api::topsched_proto::v1;

/// One test at a time.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Requests a second, at the least, that either transport answers with
/// several clients at once. Well below what was measured where this
/// was written, a debug build on four busy cores: 60 to 160 a second.
/// Most of a request's time there is not the server's: the service
/// call behind a read takes a third of a millisecond, and a probe that
/// calls nothing takes fourteen over a loopback socket.
const MIN_RATE: f64 = 15.0;

fn body_of(workload: &Workload) -> Value {
    let mut value = serde_json::to_value(workload).unwrap();
    value.as_object_mut().unwrap().remove("submitted_at");
    value
}

/// What a burst of requests came to.
#[derive(Debug)]
struct Load {
    ok: usize,
    failures: Vec<String>,
    took: Duration,
}

impl Load {
    fn rate(&self) -> f64 {
        self.ok as f64 / self.took.as_secs_f64()
    }

    #[track_caller]
    fn all_ok(&self, what: &str) -> &Self {
        assert!(
            self.failures.is_empty(),
            "{what}: {} of {} failed, first: {}",
            self.failures.len(),
            self.ok + self.failures.len(),
            self.failures[0]
        );
        self
    }
}

/// The reads a client of the REST API makes, in turn.
fn rest_read(n: usize) -> Req {
    match n % 4 {
        0 => get("/v1/cluster/status"),
        1 => get("/v1/workloads?page_size=5"),
        2 => get("/v1/workloads/w0"),
        _ => get("/v1/queues/a/status"),
    }
    .token(VIEWER_TOKEN)
}

/// `workers` clients, each making `each` reads over REST.
async fn rest_load(http: &Http, workers: usize, each: usize) -> Load {
    let started = Instant::now();
    let tasks: Vec<_> = (0..workers)
        .map(|worker| {
            let http = http.clone();
            tokio::spawn(async move {
                let mut failures = Vec::new();
                for n in 0..each {
                    match http.send(rest_read(worker + n)).await {
                        Ok(reply) if reply.status == 200 => {}
                        Ok(reply) => failures.push(format!("{}: {}", reply.status, reply.text())),
                        Err(error) => failures.push(error),
                    }
                }
                failures
            })
        })
        .collect();
    let mut failures = Vec::new();
    for task in tasks {
        failures.extend(task.await.unwrap());
    }
    Load {
        ok: workers * each - failures.len(),
        failures,
        took: started.elapsed(),
    }
}

/// One read over gRPC, in turn.
async fn grpc_read(client: &mut Scheduler, n: usize) -> Result<(), tonic::Status> {
    match n % 4 {
        0 => client
            .get_cluster_status(v1::GetClusterStatusRequest {})
            .await
            .map(drop),
        1 => client
            .list_workloads(v1::ListWorkloadsRequest {
                page: Some(v1::PageRequest {
                    page_size: 5,
                    page_token: String::new(),
                }),
                ..Default::default()
            })
            .await
            .map(drop),
        2 => client
            .get_workload(v1::GetWorkloadRequest {
                workload_id: "w0".into(),
            })
            .await
            .map(drop),
        _ => client
            .get_queue_status(v1::GetQueueStatusRequest {
                queue_id: "a".into(),
            })
            .await
            .map(drop),
    }
}

/// `workers` clients, each making `each` reads over gRPC.
async fn grpc_load(client: &Scheduler, workers: usize, each: usize) -> Load {
    let started = Instant::now();
    let tasks: Vec<_> = (0..workers)
        .map(|worker| {
            let mut client = client.clone();
            tokio::spawn(async move {
                let mut failures = Vec::new();
                for n in 0..each {
                    if let Err(status) = grpc_read(&mut client, worker + n).await {
                        failures.push(format!("{:?}: {}", status.code(), status.message()));
                    }
                }
                failures
            })
        })
        .collect();
    let mut failures = Vec::new();
    for task in tasks {
        failures.extend(task.await.unwrap());
    }
    Load {
        ok: workers * each - failures.len(),
        failures,
        took: started.elapsed(),
    }
}

/// A leading server with a few workloads to read.
async fn seeded(config: topsched_api::ApiConfig) -> Cluster {
    let cluster = Cluster::leading_with(config).await;
    for n in 0..6 {
        cluster
            .http
            .call(
                post("/v1/workloads")
                    .token(USER_TOKEN)
                    .json(&body_of(&job(&format!("w{n}"), 1))),
            )
            .await
            .expect(201);
    }
    cluster.placed("w5").await;
    cluster
}

// ---------------------------------------------------------------------
// Throughput
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn both_transports_keep_their_throughput_side_by_side() {
    let _serial = SERIAL.lock().await;
    let cluster = seeded(quick("node-a")).await;
    let grpc = cluster.scheduler(Some(VIEWER_TOKEN)).await;
    const WORKERS: usize = 8;
    const EACH: usize = 60;

    // Each alone.
    let rest_alone = rest_load(&cluster.http, WORKERS, EACH).await;
    let grpc_alone = grpc_load(&grpc, WORKERS, EACH).await;
    // And both at once.
    let (rest_both, grpc_both) = tokio::join!(
        rest_load(&cluster.http, WORKERS, EACH),
        grpc_load(&grpc, WORKERS, EACH)
    );
    println!(
        "throughput: alone, REST {:.0} and gRPC {:.0} requests/s; side by side, REST {:.0} and \
         gRPC {:.0}",
        rest_alone.rate(),
        grpc_alone.rate(),
        rest_both.rate(),
        grpc_both.rate()
    );
    for (what, load) in [
        ("REST alone", &rest_alone),
        ("gRPC alone", &grpc_alone),
        ("REST beside gRPC", &rest_both),
        ("gRPC beside REST", &grpc_both),
    ] {
        load.all_ok(what);
        assert_eq!(load.ok, WORKERS * EACH);
        assert!(
            load.rate() >= MIN_RATE,
            "{what}: {:.0} requests/s",
            load.rate()
        );
    }
    // Neither starves the other: together they answer at least half of
    // what the slower of them answers alone.
    let together = rest_both.rate() + grpc_both.rate();
    let slower = rest_alone.rate().min(grpc_alone.rate());
    assert!(
        together >= slower * 0.5,
        "{together:.0} together, {slower:.0} alone"
    );
    // Nothing is left in flight, and no place is lost.
    assert_eq!(cluster.server.state().lifecycle.in_flight().count(), 0);
    assert_eq!(
        cluster.server.state().permits.available_permits(),
        cluster.server.state().config.limits.max_concurrent_requests
    );
    assert!(cluster.server.shutdown().await.is_clean());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn overload_is_refused_at_once_on_both_transports_and_passes() {
    let _serial = SERIAL.lock().await;
    let mut config = quick("node-a");
    config.limits.max_concurrent_requests = 4;
    let cluster = seeded(config).await;
    let state = cluster.server.state().clone();
    let grpc = cluster.scheduler(Some(VIEWER_TOKEN)).await;
    let before = rest_load(&cluster.http, 2, 40).await;
    before.all_ok("before the overload");

    // Every place is taken, by requests that do not finish.
    let body = serde_json::to_vec(&body_of(&job("held", 1))).unwrap();
    let mut held = Vec::new();
    for _ in 0..4 {
        held.push(
            RawRequest::begin(
                cluster.http_addr(),
                "POST",
                "/v1/workloads",
                USER_TOKEN,
                &body,
            )
            .await,
        );
    }
    let in_flight = state.lifecycle.in_flight().clone();
    until("every place is taken", || in_flight.count() == 4).await;

    // A hundred more on each transport: each refused, none waiting.
    let started = Instant::now();
    let (rest, grpc_refused) = tokio::join!(
        async {
            let mut refused = 0;
            for n in 0..100 {
                let reply = cluster.http.call(rest_read(n)).await;
                let body = reply.expect_error(429, "RESOURCE_EXHAUSTED", None);
                assert!(body["message"]
                    .as_str()
                    .unwrap()
                    .contains("4 concurrent requests"));
                refused += 1;
            }
            refused
        },
        async {
            let mut client = grpc.clone();
            let mut refused = 0;
            for n in 0..100 {
                let status = grpc_read(&mut client, n).await.expect_err("refused");
                assert_eq!(status.code(), Code::ResourceExhausted, "{status:?}");
                refused += 1;
            }
            refused
        }
    );
    let took = started.elapsed();
    let each = took / 200;
    println!("overload: 200 requests refused in {took:?}, {each:?} each");
    assert_eq!((rest, grpc_refused), (100, 100));
    assert!(each < Duration::from_millis(100), "{each:?} a refusal");
    // The probes pass no limit: the server can still be asked how it
    // is.
    cluster.http.call(get("/healthz")).await.expect(200);
    cluster.http.call(get("/readyz")).await.expect(200);
    // The requests that held the places were not disturbed by any of
    // it: one of them, finished now, is answered.
    let (status, answer) = held.pop().unwrap().finish().await;
    assert_eq!(status, 201, "{answer}");

    // The rest go away, and the server is as it was.
    drop(held);
    until("the places are free again", || in_flight.count() == 0).await;
    assert_eq!(state.permits.available_permits(), 4);
    let (rest_after, grpc_after) =
        tokio::join!(rest_load(&cluster.http, 2, 40), grpc_load(&grpc, 2, 40));
    rest_after.all_ok("REST after the overload");
    grpc_after.all_ok("gRPC after the overload");
    println!(
        "overload: REST {:.0} requests/s before, {:.0} after",
        before.rate(),
        rest_after.rate()
    );
    assert!(
        rest_after.rate() >= before.rate() * 0.2,
        "{:.0} after",
        rest_after.rate()
    );
    assert!(cluster.server.shutdown().await.is_clean());
}

/// What a badly behaved client does, over and over, until told to
/// stop. Returns how many things it did.
///
/// It has connections of its own, as another client would: a server
/// that refuses a body it has not read closes the connection it came
/// on, and what the abuser sends next on it is the abuser's loss.
async fn abuse(cluster: Arc<Cluster>, stop: Arc<AtomicBool>) -> usize {
    let http = Http::new(cluster.http_addr());
    let big = json!({ "name": "big", "version": 1, "policy_toml": "x".repeat(5_000_000) });
    let mut done = 0;
    while !stop.load(Ordering::Relaxed) {
        // What is no request at all.
        for bytes in [
            &b"\x00\x01\x02 not http\r\n\r\n"[..],
            b"GET /v1/workloads HTTP/1.1\r\nHost",
            b"",
        ] {
            for addr in [cluster.http_addr(), cluster.grpc_addr()] {
                if let Ok(mut stream) = tokio::net::TcpStream::connect(addr).await {
                    let _ = stream.write_all(bytes).await;
                }
            }
            done += 2;
        }
        // Requests that are refused, each for its own reason.
        let refused = [
            (
                post("/v1/workloads").token(USER_TOKEN).raw("{ not json"),
                400,
            ),
            (
                post("/v1/workloads")
                    .token(USER_TOKEN)
                    .json(&json!({ "id": 7, "x": [] })),
                400,
            ),
            (put("/v1/admin/policy").token(ADMIN_TOKEN).json(&big), 413),
            (get("/v1/no/such/route").token(VIEWER_TOKEN), 404),
            (delete("/v1/cluster/status").token(VIEWER_TOKEN), 405),
            (get("/v1/cluster/status").token("stolen-token"), 401),
            (get("/v1/admin/policy").token(VIEWER_TOKEN), 403),
            (
                get("/v1/workloads?page_token=forged").token(VIEWER_TOKEN),
                400,
            ),
        ];
        for (request, status) in refused {
            // Answered as it should be, if it is answered at all.
            if let Ok(reply) = http.send(request).await {
                assert_eq!(reply.status.as_u16(), status, "{}", reply.text());
            }
            done += 1;
        }
        // Requests that are abandoned half way.
        let body = serde_json::to_vec(&body_of(&job("abandoned", 1))).unwrap();
        drop(
            RawRequest::begin(
                cluster.http_addr(),
                "POST",
                "/v1/workloads",
                USER_TOKEN,
                &body,
            )
            .await,
        );
        // Streams that are opened and dropped.
        drop(
            http.try_open(get("/v1/notices/stream").token(VIEWER_TOKEN))
                .await,
        );
        drop(
            http.try_open(get("/v1/decisions/stream").token(VIEWER_TOKEN))
                .await,
        );
        let mut client = cluster.scheduler(Some(VIEWER_TOKEN)).await;
        drop(
            client
                .watch_decisions(v1::WatchDecisionsRequest {
                    workload_id: None,
                    from_cycle: None,
                })
                .await,
        );
        // And gRPC calls that are refused.
        let status = client
            .get_workload(v1::GetWorkloadRequest {
                workload_id: "Not An Id".into(),
            })
            .await
            .unwrap_err();
        assert_eq!(status.code(), Code::InvalidArgument);
        let status = cluster
            .scheduler(None)
            .await
            .get_cluster_status(v1::GetClusterStatusRequest {})
            .await
            .unwrap_err();
        assert_eq!(status.code(), Code::Unauthenticated);
        done += 6;
    }
    done
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn abuse_does_not_take_the_throughput_away() {
    let _serial = SERIAL.lock().await;
    let cluster = Arc::new(seeded(quick("node-a")).await);
    let state = cluster.server.state().clone();
    let grpc = cluster.scheduler(Some(VIEWER_TOKEN)).await;
    const WORKERS: usize = 4;
    const EACH: usize = 60;

    let (rest_before, grpc_before) = tokio::join!(
        rest_load(&cluster.http, WORKERS, EACH),
        grpc_load(&grpc, WORKERS, EACH)
    );
    rest_before.all_ok("REST before");
    grpc_before.all_ok("gRPC before");

    // Three clients behave as badly as they can, while the well
    // behaved ones go on.
    let stop = Arc::new(AtomicBool::new(false));
    let abusers: Vec<_> = (0..3)
        .map(|_| tokio::spawn(abuse(cluster.clone(), stop.clone())))
        .collect();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (rest_during, grpc_during) = tokio::join!(
        rest_load(&cluster.http, WORKERS, EACH),
        grpc_load(&grpc, WORKERS, EACH)
    );
    stop.store(true, Ordering::Relaxed);
    let mut abuses = 0;
    for abuser in abusers {
        abuses += abuser.await.expect("an abuser's own assertions hold");
    }
    // Not one well behaved request failed.
    rest_during.all_ok("REST during the abuse");
    grpc_during.all_ok("gRPC during the abuse");

    let (rest_after, grpc_after) = tokio::join!(
        rest_load(&cluster.http, WORKERS, EACH),
        grpc_load(&grpc, WORKERS, EACH)
    );
    rest_after.all_ok("REST after");
    grpc_after.all_ok("gRPC after");
    println!(
        "abuse: {abuses} abuses; REST {:.0} requests/s before, {:.0} during, {:.0} after; gRPC \
         {:.0} before, {:.0} during, {:.0} after",
        rest_before.rate(),
        rest_during.rate(),
        rest_after.rate(),
        grpc_before.rate(),
        grpc_during.rate(),
        grpc_after.rate()
    );
    assert!(abuses > 50, "{abuses} abuses");
    for (what, before, during, after) in [
        ("REST", &rest_before, &rest_during, &rest_after),
        ("gRPC", &grpc_before, &grpc_during, &grpc_after),
    ] {
        // Slower while it is shared with the abusers, and still there.
        assert!(
            during.rate() >= before.rate() * 0.1 && during.rate() >= MIN_RATE * 0.5,
            "{what}: {:.0} requests/s during the abuse, {:.0} before",
            during.rate(),
            before.rate()
        );
        // And back once they are gone.
        assert!(
            after.rate() >= before.rate() * 0.4,
            "{what}: {:.0} requests/s after the abuse, {:.0} before",
            after.rate(),
            before.rate()
        );
    }

    // Nothing the abusers did is left behind.
    until("nothing is in flight", || {
        state.lifecycle.in_flight().count() == 0
    })
    .await;
    assert_eq!(
        state.permits.available_permits(),
        state.config.limits.max_concurrent_requests
    );
    assert!(state.engine.status().leader);
    for id in ["abandoned", "big"] {
        cluster
            .http
            .call(get(&format!("/v1/workloads/{id}")).token(VIEWER_TOKEN))
            .await
            .expect_error(404, "NOT_FOUND", None);
    }
    // And the server still does its work.
    cluster
        .http
        .call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&job("after", 2))),
        )
        .await
        .expect(201);
    cluster.placed("after").await;
    assert!(cluster.server.shutdown().await.is_clean());
}

// ---------------------------------------------------------------------
// Streams under load
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streams_stay_whole_while_the_server_is_busy() {
    let _serial = SERIAL.lock().await;
    let cluster = seeded(quick("node-a")).await;
    let state = cluster.server.state().clone();
    let grpc = cluster.scheduler(Some(VIEWER_TOKEN)).await;
    const STREAMS: usize = 4;

    let mut sse = Vec::new();
    let mut grpc_streams = Vec::new();
    for _ in 0..STREAMS {
        sse.push(
            cluster
                .http
                .open(get("/v1/decisions/stream").token(VIEWER_TOKEN))
                .await
                .2,
        );
        grpc_streams.push(
            cluster
                .scheduler(Some(VIEWER_TOKEN))
                .await
                .watch_decisions(v1::WatchDecisionsRequest {
                    workload_id: None,
                    from_cycle: None,
                })
                .await
                .unwrap()
                .into_inner(),
        );
    }
    let before = state.decisions.stats().received;

    // Readers hammer both transports while decisions are made: twenty
    // placements, and five workloads that wait and are tried again
    // every cycle.
    let busy = Arc::new(AtomicBool::new(true));
    let hammer = {
        let (http, grpc, busy) = (cluster.http.clone(), grpc.clone(), busy.clone());
        tokio::spawn(async move {
            let mut answered = 0;
            while busy.load(Ordering::Relaxed) {
                let (rest, grpc) = tokio::join!(rest_load(&http, 4, 10), grpc_load(&grpc, 4, 10));
                rest.all_ok("REST beside the streams");
                grpc.all_ok("gRPC beside the streams");
                answered += rest.ok + grpc.ok;
            }
            answered
        })
    };
    let mut user = cluster.scheduler(Some(USER_TOKEN)).await;
    for n in 0..20 {
        let workload = job(&format!("s{n}"), 1);
        user.submit_workload(v1::SubmitWorkloadRequest {
            workload: Some(v1::Workload::from(&workload)),
        })
        .await
        .unwrap();
    }
    for n in 0..5 {
        cluster
            .http
            .call(
                post("/v1/workloads")
                    .token(USER_TOKEN)
                    .json(&body_of(&job(&format!("p{n}"), 40))),
            )
            .await
            .expect(201);
    }
    cluster.placed("s19").await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    for n in 0..5 {
        cluster
            .http
            .call(delete(&format!("/v1/workloads/p{n}")).token(USER_TOKEN))
            .await
            .expect(202);
    }
    until("the waiting ones have ended", || {
        let view = state.view();
        (0..5).all(|n| {
            matches!(
                view.records.get(&format!("p{n}").parse().unwrap()),
                Some((record, _)) if !record.is_live()
            )
        })
    })
    .await;
    busy.store(false, Ordering::Relaxed);
    let answered = hammer.await.unwrap();
    // Everything decided has been sent when the feed stands still.
    let mut sent = state.decisions.stats().received;
    loop {
        tokio::time::sleep(Duration::from_millis(400)).await;
        let now = state.decisions.stats().received;
        if now == sent {
            break;
        }
        sent = now;
    }
    let decisions = (sent - before) as usize;
    assert!(decisions >= 25, "{decisions} decisions");
    assert_eq!(state.decisions.stats().gaps, 0);

    // Every stream, over either transport, was sent every one of them,
    // once, in the same order.
    let mut first: Option<Vec<Value>> = None;
    for stream in &mut sse {
        let mut seen = Vec::with_capacity(decisions);
        for _ in 0..decisions {
            let event = stream.expect().await;
            assert_eq!(event.event.as_deref(), Some("decision"));
            seen.push(event.json());
        }
        stream.quiet().await;
        match &first {
            Some(first) => assert_eq!(&seen, first),
            None => first = Some(seen),
        }
    }
    let first = first.unwrap();
    for stream in &mut grpc_streams {
        for expected in &first {
            let record = tokio::time::timeout(Duration::from_secs(20), stream.message())
                .await
                .expect("a decision in time")
                .unwrap()
                .unwrap()
                .record
                .unwrap();
            let record = serde_json::to_value(DecisionRecord::try_from(record).unwrap()).unwrap();
            assert_eq!(&record, expected);
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(200), stream.message())
                .await
                .is_err()
        );
    }
    // In order: no decision of an earlier cycle after one of a later.
    let cycles: Vec<u64> = first.iter().map(|d| d["cycle"].as_u64().unwrap()).collect();
    assert!(cycles.windows(2).all(|pair| pair[0] <= pair[1]));
    println!(
        "streams: {decisions} decisions to each of {} streams, whole and in order, beside \
         {answered} requests answered",
        2 * STREAMS
    );
    assert!(cluster.server.shutdown().await.is_clean());
}

// ---------------------------------------------------------------------
// Shutdown under load
// ---------------------------------------------------------------------

/// What one request of a client that never stops came to.
enum Outcome {
    /// Answered, with this HTTP status or gRPC code.
    Answered(String),
    /// Not answered: no connection, or one that broke.
    Dropped,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_busy_server_shuts_down_in_order() {
    let _serial = SERIAL.lock().await;
    let cluster = seeded(quick("node-a")).await;
    let state = cluster.server.state().clone();
    const CLIENTS: usize = 6;

    // Streams of both kinds, over both transports.
    let mut sse = Vec::new();
    let mut grpc_streams = Vec::new();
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
        grpc_streams.push(
            cluster
                .scheduler(Some(VIEWER_TOKEN))
                .await
                .watch_decisions(v1::WatchDecisionsRequest {
                    workload_id: None,
                    from_cycle: None,
                })
                .await
                .unwrap()
                .into_inner(),
        );
    }
    // Something that goes on being decided.
    cluster
        .http
        .call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&inference("serve", 1, 2, 1, 3))),
        )
        .await
        .expect(201);
    cluster
        .http
        .call(
            post("/v1/workloads")
                .token(USER_TOKEN)
                .json(&body_of(&job("waits", 40))),
        )
        .await
        .expect(201);

    // Clients of both transports that ask and ask, until nobody
    // answers.
    let done = Arc::new(AtomicBool::new(false));
    let mut rest_clients = Vec::new();
    let mut grpc_clients = Vec::new();
    for worker in 0..CLIENTS {
        let (http, done_flag) = (cluster.http.clone(), done.clone());
        rest_clients.push(tokio::spawn(async move {
            let mut outcomes = Vec::new();
            let mut n = worker;
            while !done_flag.load(Ordering::Relaxed) {
                let sent = Instant::now();
                match http.send(rest_read(n)).await {
                    Ok(reply) => {
                        outcomes.push((sent, Outcome::Answered(reply.status.as_u16().to_string())))
                    }
                    Err(_) => {
                        outcomes.push((sent, Outcome::Dropped));
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }
                n += 1;
            }
            outcomes
        }));
        let (mut client, done_flag) = (cluster.scheduler(Some(VIEWER_TOKEN)).await, done.clone());
        grpc_clients.push(tokio::spawn(async move {
            let mut outcomes = Vec::new();
            let mut n = worker;
            while !done_flag.load(Ordering::Relaxed) {
                let sent = Instant::now();
                match grpc_read(&mut client, n).await {
                    Ok(()) => outcomes.push((sent, Outcome::Answered("OK".into()))),
                    Err(status) => {
                        // What a connection that is gone looks like.
                        let dropped = matches!(
                            status.code(),
                            Code::Unavailable | Code::Unknown | Code::Cancelled | Code::Internal
                        );
                        outcomes.push((
                            sent,
                            if dropped {
                                Outcome::Dropped
                            } else {
                                Outcome::Answered(format!("{:?}", status.code()))
                            },
                        ));
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }
                n += 1;
            }
            outcomes
        }));
    }
    let load_started = Instant::now();
    tokio::time::sleep(Duration::from_millis(1_500)).await;

    // In the middle of it all, the server is told to stop.
    let shutdown_started = Instant::now();
    let report = cluster.server.shutdown().await;
    let took = shutdown_started.elapsed();
    tokio::time::sleep(Duration::from_millis(100)).await;
    done.store(true, Ordering::Relaxed);

    // It stopped cleanly, and promptly: nothing had to be waited out.
    assert!(report.is_clean(), "{report:?}");
    assert!(took < Duration::from_secs(5), "{took:?}");

    // No client hangs, and no request was answered wrongly: every one
    // sent before the shutdown was answered in full, and every one
    // after it was either answered in full or not at all.
    let mut answered_before = 0;
    let mut answered_after = 0;
    let mut dropped_after = 0;
    for (what, ok, clients) in [("REST", "200", rest_clients), ("gRPC", "OK", grpc_clients)] {
        for client in clients {
            let outcomes = tokio::time::timeout(Duration::from_secs(30), client)
                .await
                .unwrap_or_else(|_| panic!("a {what} client hangs"))
                .unwrap();
            for (sent, outcome) in outcomes {
                match outcome {
                    Outcome::Answered(status) => {
                        assert_eq!(status, ok, "{what}: a request was answered {status}");
                        if sent < shutdown_started {
                            answered_before += 1;
                        } else {
                            answered_after += 1;
                        }
                    }
                    Outcome::Dropped => {
                        // A request sent a moment before the doors
                        // closed may find them closed.
                        assert!(
                            sent + Duration::from_millis(250) >= shutdown_started,
                            "{what}: a request sent {:?} before the shutdown was not answered",
                            shutdown_started - sent
                        );
                        dropped_after += 1;
                    }
                }
            }
        }
    }
    let rate = answered_before as f64 / (shutdown_started - load_started).as_secs_f64();
    println!(
        "shutdown: {answered_before} requests answered before it ({rate:.0}/s), {answered_after} \
         during, {dropped_after} turned away after; {} in flight when it began; it took {took:?}",
        report.in_flight
    );
    assert!(rate >= MIN_RATE, "{rate:.0} requests/s before the shutdown");
    assert!(dropped_after > 0, "the clients went on asking");

    // Every stream was told, and closed.
    for stream in &mut sse {
        let last = loop {
            let event = stream.expect().await;
            if event.event.as_deref() == Some("error") {
                break event.json();
            }
        };
        assert_eq!(last["code"], "UNAVAILABLE");
        assert_eq!(last["message"], SHUTTING_DOWN);
        assert!(last["resume_cycle"].is_u64());
        stream.closed().await;
    }
    for stream in &mut grpc_streams {
        let status = loop {
            match stream.message().await {
                Ok(Some(_)) => {}
                Ok(None) => panic!("a stream ended without saying why"),
                Err(status) => break status,
            }
        };
        assert_eq!(status.code(), Code::Unavailable);
        assert_eq!(status.message(), SHUTTING_DOWN);
    }

    // The doors are closed, the engine has stopped and let go of the
    // lead, and the store is as the last commit left it.
    assert!(refuses(cluster.http_addr()).await && refuses(cluster.grpc_addr()).await);
    assert!(cluster.store.get(&leader_key(), None).unwrap().is_none());
    assert_eq!(state.lifecycle.in_flight().count(), 0);
    let revision = cluster.store.current_revision();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(cluster.store.current_revision(), revision);
}
