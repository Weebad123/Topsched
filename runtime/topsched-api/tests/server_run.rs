//! `run`: a server from a configuration file, until the process is
//! told to end.
//!
//! Alone in its file: it sets up the process's logging and catches the
//! process's signals, and sends itself one.

mod common;

use std::time::Duration;

use common::rest::{get, Http};
use common::server::{channel, quick, refuses};
use common::VIEWER_TOKEN;
use topsched_api::server::run;
use topsched_api::topsched_engine::config::StoreBackend;
use topsched_api::topsched_engine::topsched_core::prelude::PolicyConfig;
use topsched_api::topsched_engine::{bootstrap, open_store};
use topsched_api::ServerError;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn run_serves_from_a_file_until_sigterm() {
    let dir = tempfile::tempdir().unwrap();
    // A file that cannot be read, and one that says nonsense.
    let missing = run(dir.path().join("no-such.toml")).await;
    assert!(
        matches!(missing, Err(ServerError::Config(_))),
        "{missing:?}"
    );
    let nonsense = dir.path().join("nonsense.toml");
    std::fs::write(&nonsense, "grpc_adr = 7\n").unwrap();
    assert!(matches!(run(&nonsense).await, Err(ServerError::Config(_))));

    // The settings: a store on disk, bootstrapped, and two addresses
    // that were free a moment ago.
    let free = || {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap()
    };
    let (grpc, http) = (free(), free());
    let mut config = quick("node-run");
    config.grpc_addr = grpc.to_string();
    config.http_addr = http.to_string();
    config.engine.telemetry.level = "error".into();
    config.engine.store = StoreBackend::Redb {
        path: dir.path().join("state.redb").to_string_lossy().into_owned(),
        checkpoint_every: 64,
    };
    {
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
    }
    let path = dir.path().join("topsched.toml");
    std::fs::write(&path, config.to_toml_string().unwrap()).unwrap();

    let running = tokio::spawn(run(path));
    let client = Http::new(http);
    let mut up = false;
    for _ in 0..600 {
        if client
            .send(get("/readyz"))
            .await
            .is_ok_and(|reply| reply.status == 200)
        {
            up = true;
            break;
        }
        assert!(!running.is_finished(), "run ended by itself");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(up, "the server never came up");
    // It serves both transports, as the file says.
    let status = client
        .call(get("/v1/cluster/status").token(VIEWER_TOKEN))
        .await
        .expect(200);
    assert_eq!(status["topology"]["gpu_count"], 32);
    assert!(channel(grpc).await.is_ok());

    // The process is told to end.
    let killed = std::process::Command::new("kill")
        .args(["-TERM", &std::process::id().to_string()])
        .status()
        .expect("kill runs");
    assert!(killed.success());
    let result = tokio::time::timeout(Duration::from_secs(30), running)
        .await
        .expect("run returns once the process is told to end")
        .unwrap();
    assert!(result.is_ok(), "{result:?}");
    assert!(refuses(http).await && refuses(grpc).await);
}
