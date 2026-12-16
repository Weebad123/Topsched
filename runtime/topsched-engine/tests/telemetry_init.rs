//! Installing the process-wide subscriber. One test, in a binary of
//! its own: a process has one subscriber, and the steps below must
//! happen in order.

use topsched_engine::config::{LogFormat, TelemetryConfig};
use topsched_engine::telemetry::init_tracing;
use topsched_engine::EngineError;

fn telemetry_error<T: std::fmt::Debug>(result: Result<T, EngineError>) -> String {
    match result {
        Err(EngineError::Telemetry(why)) => why,
        other => panic!("expected a Telemetry error, got {other:?}"),
    }
}

#[test]
fn tracing_is_installed_once_and_never_panics() {
    // Asked whether anything is installed yet: nothing is.
    assert!(!tracing::dispatcher::has_been_set());

    // A failed call installs nothing, and may be followed by another.
    let bad_level = TelemetryConfig {
        level: "loud".into(),
        ..TelemetryConfig::default()
    };
    if std::env::var_os("RUST_LOG").is_none() {
        let why = telemetry_error(init_tracing(&bad_level));
        assert!(why.contains("loud"), "{why}");
        assert!(!tracing::dispatcher::has_been_set());
    }

    let with_endpoint = TelemetryConfig {
        otel_endpoint: Some("http://127.0.0.1:4317".into()),
        ..TelemetryConfig::default()
    };
    // Without the feature, spans that were asked for are not dropped
    // in silence; with it, the exporter needs a runtime, and says so
    // rather than panic.
    let why = telemetry_error(init_tracing(&with_endpoint));
    #[cfg(not(feature = "otel"))]
    assert!(why.contains("otel"), "{why}");
    #[cfg(feature = "otel")]
    assert!(why.contains("tokio"), "{why}");
    assert!(!tracing::dispatcher::has_been_set());

    // The first good call installs the subscriber.
    #[cfg(not(feature = "otel"))]
    let guard = {
        let config = TelemetryConfig {
            format: LogFormat::Json,
            level: "debug".into(),
            otel_endpoint: None,
        };
        let guard = init_tracing(&config).unwrap();
        assert!(!guard.exports_spans());
        guard
    };
    #[cfg(feature = "otel")]
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    #[cfg(feature = "otel")]
    let guard = {
        let config = TelemetryConfig {
            format: LogFormat::Json,
            level: "debug".into(),
            ..with_endpoint.clone()
        };
        let _inside = runtime.enter();
        let guard = init_tracing(&config).unwrap();
        assert!(guard.exports_spans());
        guard
    };
    assert!(tracing::dispatcher::has_been_set());

    // It is live, and filters at the level asked for (unless RUST_LOG
    // says otherwise).
    if std::env::var_os("RUST_LOG").is_none() {
        assert!(tracing::enabled!(tracing::Level::DEBUG));
        assert!(!tracing::enabled!(tracing::Level::TRACE));
    }
    let span = tracing::info_span!("cycle", revision = 7);
    span.in_scope(|| tracing::info!(units = 3, "telemetry test event"));

    // Every later call is an error, whatever it asks for, not a panic.
    for config in [
        TelemetryConfig::default(),
        TelemetryConfig {
            format: LogFormat::Json,
            ..TelemetryConfig::default()
        },
        bad_level,
        with_endpoint,
    ] {
        let why = telemetry_error(init_tracing(&config));
        assert!(why.contains("already installed"), "{why}");
    }
    // Nor does the guard's end make room for another.
    drop(guard);
    let why = telemetry_error(init_tracing(&TelemetryConfig::default()));
    assert!(why.contains("already installed"), "{why}");
}
