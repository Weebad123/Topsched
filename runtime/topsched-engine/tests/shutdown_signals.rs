//! The signal handlers. In a binary of its own: the test sends real
//! signals to its own process, and a signal reaches every `Shutdown`
//! that has handlers installed.

use std::time::Duration;

use topsched_engine::shutdown::{install_signal_handlers, Shutdown};
use topsched_engine::EngineError;

#[test]
fn installing_outside_a_runtime_is_an_error_not_a_panic() {
    match install_signal_handlers(Shutdown::new()) {
        Err(EngineError::Bootstrap(why)) => assert!(why.contains("signal handlers"), "{why}"),
        other => panic!("expected a Bootstrap error, got {other:?}"),
    }
}

#[cfg(unix)]
fn send(signal: &str) {
    let status = std::process::Command::new("kill")
        .args([&format!("-{signal}"), &std::process::id().to_string()])
        .status()
        .expect("kill runs");
    assert!(status.success());
}

/// One test for every step that sends a signal, so that no other test
/// of this binary has handlers installed when one arrives.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sigterm_and_sigint_trigger_the_shutdown() {
    const LONG: Duration = Duration::from_secs(20);

    for signal in ["TERM", "INT"] {
        let shutdown = Shutdown::new();
        let handler = install_signal_handlers(shutdown.clone()).unwrap();
        assert!(!shutdown.is_triggered());

        // The handlers are in place when the call returns: the signal
        // triggers the shutdown and does not kill the process.
        send(signal);
        tokio::time::timeout(LONG, shutdown.wait())
            .await
            .unwrap_or_else(|_| panic!("SIG{signal} did not trigger the shutdown"));
        assert!(shutdown.is_triggered());
        tokio::time::timeout(LONG, handler)
            .await
            .expect("the handler task ends once triggered")
            .unwrap();
    }

    // A shutdown triggered by other means lets go of its handler task,
    // and a later signal still does not kill the process.
    let shutdown = Shutdown::new();
    let handler = install_signal_handlers(shutdown.clone()).unwrap();
    shutdown.trigger();
    tokio::time::timeout(LONG, handler).await.unwrap().unwrap();
    send("TERM");
    send("INT");
    tokio::time::sleep(Duration::from_millis(50)).await;

    // Handlers installed for two shutdowns: one signal reaches both,
    // and a child of a triggered shutdown is triggered with it.
    let first = Shutdown::new();
    let second = Shutdown::new();
    let child = first.child();
    let handlers = [
        install_signal_handlers(first.clone()).unwrap(),
        install_signal_handlers(second.clone()).unwrap(),
    ];
    send("TERM");
    for shutdown in [&first, &second, &child] {
        tokio::time::timeout(LONG, shutdown.wait()).await.unwrap();
    }
    for handler in handlers {
        tokio::time::timeout(LONG, handler).await.unwrap().unwrap();
    }
}
