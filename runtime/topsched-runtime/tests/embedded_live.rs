//! The live runtime: real servers on loopback sockets, a client of
//! its own, an agent beside it, a clock that can be moved by hand, a
//! pair for failover, and a store on disk that outlives a kill.

use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use topsched_runtime::client::{ClientConfig, ClientError, RuntimeClient};
use topsched_runtime::embedded::{
    AgentBehaviour, EmbeddedError, LiveClock, LiveConfig, LiveRuntime, LiveStore, SteppedRuntime,
};
use topsched_runtime::prelude::*;
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory};

const LONG: Duration = Duration::from_secs(60);

fn bundle() -> BootstrapBundle {
    BootstrapBundle::standard(ClusterPreset::HgxSu)
}

/// A runtime's settings: the standard cluster, an agent that answers
/// at once, and cycles that do not wait long for each other.
fn config() -> LiveConfig {
    let mut config = LiveConfig {
        bundle: Some(bundle()),
        agent: Some(AgentBehaviour::instant()),
        ..LiveConfig::default()
    };
    config.api.engine.cycle.interval = DurationMs::from_millis(200);
    config
}

/// A lease that runs out two seconds after its holder has gone.
fn short_lease(config: &mut LiveConfig) {
    let leader = &mut config.api.engine.leader;
    leader.ttl = DurationMs::from_millis(2_000);
    leader.keepalive_every = DurationMs::from_millis(500);
    leader.reaper_every = DurationMs::from_millis(200);
}

fn ms(ms: u64) -> DurationMs {
    DurationMs::from_millis(ms)
}

/// Waits until `held` holds; says whether it did within `limit`.
async fn until(limit: Duration, mut held: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if held() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    held()
}

/// The status line of `GET path` on the HTTP server at `addr`.
async fn http_status(addr: std::net::SocketAddr, path: &str) -> String {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    answer.lines().next().unwrap_or_default().to_owned()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn it_starts_ready_on_loopback_and_runs_what_is_handed_in() {
    let runtime = LiveRuntime::start(config()).await.unwrap();
    // Loopback, on ports the system chose; and ready: it leads.
    for addr in [runtime.grpc_addr(), runtime.http_addr()] {
        assert!(addr.ip().is_loopback() && addr.port() != 0, "{addr}");
    }
    assert_ne!(runtime.grpc_addr(), runtime.http_addr());
    assert!(runtime.leads());
    assert_eq!(runtime.node_id(), "node-0");
    assert_eq!(runtime.advance(1_000), None, "the wall clock is not moved");
    assert_eq!(
        http_status(runtime.http_addr(), "/healthz").await,
        "HTTP/1.1 200 OK"
    );
    assert_eq!(
        http_status(runtime.http_addr(), "/readyz").await,
        "HTTP/1.1 200 OK"
    );

    // The first call is answered, with the cluster of the bundle.
    let client = runtime.client().await.unwrap();
    let status = client.cluster_status().await.unwrap();
    assert!(status.leader);
    assert_eq!(status.topology.gpu_count, 256);
    // The spec it was bootstrapped from comes back as it is stored.
    assert_eq!(client.topology_spec().await.unwrap(), bundle().topology);
    // The store is the one the server is on.
    assert!(runtime.store().current_revision() >= status.mirror_revision);

    // A gang that runs for half a second is placed, started by the
    // agent, run and finished.
    let mut factory = WorkloadFactory::new(&bundle(), 1);
    let gang = factory
        .at(runtime.now())
        .training(16, 8, 1, Some(ms(500)))
        .unwrap();
    let (id, _) = client.submit(gang).await.unwrap();
    let view = client
        .wait_for_phase(&id, WorkloadPhase::Finished, LONG)
        .await
        .unwrap();
    assert_eq!(view.spec.id(), &id);
    let sent = runtime.agent_stats();
    assert!(sent.total() >= 5, "{sent:?}");

    let report = runtime.shutdown().await;
    assert!(report.is_clean(), "{report:?}");
    // It is gone: nothing answers.
    assert!(client.cluster_status().await.is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn its_client_is_an_administrator_and_nobody_else_gets_in() {
    let runtime = LiveRuntime::start(LiveConfig {
        admin_token: Some("embedded-s3cret".into()),
        ..config()
    })
    .await
    .unwrap();
    // The runtime's client may do what only an administrator may.
    let client = runtime.client().await.unwrap();
    client.trigger_cycle().await.unwrap();
    assert!(client.cluster_status().await.is_ok());

    // One without the token, and one with another, may not.
    let endpoint = format!("http://{}", runtime.grpc_addr());
    let anonymous = RuntimeClient::connect(ClientConfig::new(endpoint.clone()))
        .await
        .unwrap();
    let refused = anonymous.cluster_status().await.unwrap_err();
    assert!(
        matches!(refused, ClientError::Unauthenticated),
        "{refused:?}"
    );
    let mut wrong = ClientConfig::new(endpoint);
    wrong.token = Some("another".into());
    let wrong = RuntimeClient::connect(wrong).await.unwrap();
    let refused = wrong.cluster_status().await.unwrap_err();
    assert!(
        matches!(refused, ClientError::Unauthenticated),
        "{refused:?}"
    );
    runtime.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_store_without_a_cluster_and_no_bundle_is_an_error() {
    let started = LiveRuntime::start(LiveConfig {
        bundle: None,
        ..config()
    })
    .await;
    let error = started.expect_err("no cluster to run");
    assert!(
        matches!(error, EmbeddedError::Server(ServerError::Engine(_))),
        "{error}"
    );
    // And an address nobody can listen on.
    let mut unusable = config();
    unusable.api.grpc_addr = "not-an-address".into();
    let error = LiveRuntime::start(unusable).await.expect_err("no address");
    assert!(matches!(error, EmbeddedError::Server(_)), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn on_a_manual_clock_time_passes_only_when_it_is_moved() {
    let runtime = LiveRuntime::start(LiveConfig {
        clock: LiveClock::Manual,
        ..config()
    })
    .await
    .unwrap();
    assert!(runtime.leads(), "it takes the lead without time passing");
    assert_eq!(runtime.now(), SteppedRuntime::START);
    let client = runtime.client().await.unwrap();

    // A gang that expects to run for an hour.
    let mut factory = WorkloadFactory::new(&bundle(), 2);
    let gang = factory
        .at(runtime.now())
        .training(8, 8, 1, Some(ms(3_600_000)))
        .unwrap();
    let (id, _) = client.submit(gang).await.unwrap();

    // With the clock standing still nothing comes of it: no cycle
    // is due.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(runtime.agent_stats().total(), 0);

    // Moved on a second at a time, it is placed and started; not an
    // hour has gone by, so it has not finished.
    let started = |runtime: &LiveRuntime| {
        runtime
            .engine()
            .mirror_view()
            .snapshot
            .allocations()
            .values()
            .any(|allocation| allocation.state() == AllocationState::Running)
    };
    let mut running = false;
    for _ in 0..200 {
        runtime.advance(1_000);
        tokio::time::sleep(Duration::from_millis(25)).await;
        if started(&runtime) {
            running = true;
            break;
        }
    }
    assert!(running, "running within 200 seconds of the clock");
    // Real time alone finishes nothing.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(started(&runtime));
    assert_eq!(
        client.workload(&id).await.unwrap().status.phase,
        WorkloadPhase::Running
    );
    let before = runtime.now();
    // An hour later it has.
    assert_eq!(
        runtime.advance(3_600_000),
        Some(Timestamp::from_millis(before.as_millis() + 3_600_000))
    );
    let mut finished = false;
    for _ in 0..200 {
        runtime.advance(1_000);
        tokio::time::sleep(Duration::from_millis(25)).await;
        if client.workload(&id).await.unwrap().status.phase == WorkloadPhase::Finished {
            finished = true;
            break;
        }
    }
    assert!(
        finished,
        "finished once its hour was over: {:?}; agent {:?}; leads {}; {:?}",
        client.workload(&id).await.map(|view| view.status),
        runtime.agent_stats(),
        runtime.leads(),
        client.explain(&id).await,
    );
    runtime.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn of_a_pair_one_leads_and_the_other_takes_over_when_it_is_shut_down() {
    let (first, second) = LiveRuntime::start_pair(config()).await.unwrap();
    assert_eq!(
        (first.node_id(), second.node_id()),
        ("node-0-a", "node-0-b")
    );
    assert_ne!(first.grpc_addr(), second.grpc_addr());
    assert_ne!(first.http_addr(), second.http_addr());
    // One store between them.
    assert_eq!(
        first.store().current_revision(),
        second.store().current_revision()
    );
    // One of them leads, and only one.
    assert!(until(LONG, || first.leads() != second.leads()).await);
    let (leader, follower) = if first.leads() {
        (first, second)
    } else {
        (second, first)
    };

    // A service handed to the leader runs.
    let mut factory = WorkloadFactory::new(&bundle(), 3);
    let client = leader.client().await.unwrap();
    let service = factory.at(leader.now()).inference(2, 8).unwrap();
    let (before, _) = client.submit(service).await.unwrap();
    client
        .wait_for_phase(&before, WorkloadPhase::Running, LONG)
        .await
        .unwrap();
    // The follower knows of it too: it mirrors the same store.
    let other = follower.client().await.unwrap();
    assert!(other.workload(&before).await.is_ok());

    // The leader goes, in order: the other leads at once.
    let gone = Instant::now();
    assert!(leader.shutdown().await.is_clean());
    assert!(until(LONG, || follower.leads()).await);
    let took = gone.elapsed();
    assert!(
        took < Duration::from_secs(8),
        "handed over, not waited out: {took:?}"
    );

    // What ran runs on, and what is handed in now is run: the agent
    // is still there.
    let service = factory.at(follower.now()).inference(1, 8).unwrap();
    let (after, _) = other.submit(service).await.unwrap();
    other
        .wait_for_phase(&after, WorkloadPhase::Running, LONG)
        .await
        .unwrap();
    assert_eq!(
        other.workload(&before).await.unwrap().status.phase,
        WorkloadPhase::Running
    );
    println!("live: the follower led {took:?} after the leader was shut down");
    follower.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn after_a_kill_the_other_leads_once_the_lease_has_run_out() {
    let mut config = config();
    short_lease(&mut config);
    let (first, second) = LiveRuntime::start_pair(config).await.unwrap();
    assert!(until(LONG, || first.leads() != second.leads()).await);
    let (leader, follower) = if first.leads() {
        (first, second)
    } else {
        (second, first)
    };
    let client = follower.client().await.unwrap();
    let mut factory = WorkloadFactory::new(&bundle(), 4);
    let service = factory.at(follower.now()).inference(1, 8).unwrap();
    let (before, _) = client.submit(service).await.unwrap();
    client
        .wait_for_phase(&before, WorkloadPhase::Running, LONG)
        .await
        .unwrap();

    // Killed: nothing is handed over, so the other does not lead yet.
    let killed = Instant::now();
    let endpoint = leader.grpc_addr();
    leader.kill().await;
    assert!(!follower.leads(), "the lease is still the dead leader's");
    assert!(tokio::net::TcpStream::connect(endpoint).await.is_err());
    // It does once the lease has run out.
    assert!(until(LONG, || follower.leads()).await);
    let took = killed.elapsed();
    assert!(took >= Duration::from_millis(1_000), "{took:?}");

    let service = factory.at(follower.now()).inference(1, 8).unwrap();
    let (after, _) = client.submit(service).await.unwrap();
    client
        .wait_for_phase(&after, WorkloadPhase::Running, LONG)
        .await
        .unwrap();
    assert_eq!(
        client.workload(&before).await.unwrap().status.phase,
        WorkloadPhase::Running
    );
    println!("live: the follower led {took:?} after the leader was killed");
    follower.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_killed_runtime_on_redb_is_opened_again_with_what_it_had() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cluster.redb");
    let on_disk = || {
        let mut config = LiveConfig {
            store: LiveStore::Redb { path: path.clone() },
            ..config()
        };
        short_lease(&mut config);
        config
    };

    let runtime = LiveRuntime::start(on_disk()).await.unwrap();
    let client = runtime.client().await.unwrap();
    let mut factory = WorkloadFactory::new(&bundle(), 5);
    let service = factory.at(runtime.now()).inference(2, 8).unwrap();
    let (id, _) = client.submit(service).await.unwrap();
    client
        .wait_for_phase(&id, WorkloadPhase::Running, LONG)
        .await
        .unwrap();
    let revision = runtime.store().current_revision();
    drop(client);
    runtime.kill().await;

    // Opened again at once: the kill let go of the file. The bundle
    // is given again and writes nothing.
    let again = LiveRuntime::start(on_disk()).await.unwrap();
    assert!(again.store().current_revision() >= revision);
    let client = again.client().await.unwrap();
    assert_eq!(
        client.cluster_status().await.unwrap().topology.gpu_count,
        256
    );
    // The workload is there, and holds what it held.
    let view = client.workload(&id).await.unwrap();
    assert_eq!(view.status.phase, WorkloadPhase::Running);
    // And the new runtime comes to lead, once the dead one's lease
    // has run out, and runs what is handed in.
    assert!(until(LONG, || again.leads()).await);
    let service = factory.at(again.now()).inference(1, 8).unwrap();
    let (next, _) = client.submit(service).await.unwrap();
    client
        .wait_for_phase(&next, WorkloadPhase::Running, LONG)
        .await
        .unwrap();
    assert!(again.shutdown().await.is_clean());

    // Shut down in order, it is opened a third time as well.
    let third = LiveRuntime::start(on_disk()).await.unwrap();
    let client = third.client().await.unwrap();
    for id in [&id, &next] {
        assert_eq!(
            client.workload(id).await.unwrap().status.phase,
            WorkloadPhase::Running
        );
    }
    third.shutdown().await;
}
