//! Logs, traces and metrics.
//!
//! * [`init_tracing`] installs the process-wide `tracing` subscriber:
//!   a level filter, pretty or JSON log lines and, with the `otel`
//!   feature and an endpoint, an OTLP exporter of spans.
//! * [`EngineMetrics`] holds the engine's Prometheus metrics, all named
//!   `topsched_…`, and writes them in the text format a scrape expects.
//!
//! # Metrics
//!
//! | Name | Type | Meaning |
//! | --- | --- | --- |
//! | `topsched_cycles_total` | counter | Cycles run. |
//! | `topsched_cycle_duration_ms` | histogram, by `phase` | How long a cycle took, whole and by phase. |
//! | `topsched_units_committed_total` | counter | Commit units committed. |
//! | `topsched_unit_conflicts_total` | counter | Commits of a unit that lost to a concurrent write. |
//! | `topsched_notices_sent_total` | counter | Notices sent. |
//! | `topsched_signals_received_total` | counter | Signals taken in. |
//! | `topsched_signals_dropped_total` | counter | Signals dropped because the channel was full. |
//! | `topsched_mirror_revision` | gauge | The store revision the mirror has reached. |
//! | `topsched_mirror_lag_ms` | gauge | How far the mirror is behind the store. |
//! | `topsched_leader` | gauge | 1 if this engine leads, 0 if not. |
//! | `topsched_leader_epoch` | gauge | The leader epoch this engine last saw. |
//! | `topsched_pending_workloads` | gauge | Workloads waiting. |
//! | `topsched_running_workloads` | gauge | Workloads running. |
//! | `topsched_free_gpus` | gauge | GPUs free. |
//! | `topsched_admitted_total` | counter | Workloads admitted to try placement. |
//! | `topsched_placed_total` | counter | Workloads placed. |
//! | `topsched_preemptions_total` | counter | Preemptions carried out. |
//! | `topsched_reservations_total` | counter | Reservations made or replaced. |
//!
//! The names are part of the engine's interface: dashboards and alerts
//! are written against them, and a test pins them.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use prometheus_client::encoding::text::encode;
use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::Histogram;
use prometheus_client::registry::Registry;
use tracing_subscriber::layer::{Layer, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

use topsched_core::cycle::CycleMetrics;

use crate::config::{LogFormat, TelemetryConfig, LOG_LEVELS};
use crate::{EngineError, Result};

/// The upper bounds of the buckets of `topsched_cycle_duration_ms`, in
/// milliseconds. Above the last is the `+Inf` bucket.
pub const DURATION_BUCKETS_MS: [f64; 11] = [
    1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1_000.0, 2_500.0, 5_000.0,
];

/// The `phase` under which [`EngineMetrics::record_cycle`] records the
/// duration of a whole cycle.
pub const PHASE_TOTAL: &str = "total";

/// The name of the environment variable that overrides
/// [`TelemetryConfig::level`].
pub const RUST_LOG: &str = "RUST_LOG";

static TRACING_INSTALLED: AtomicBool = AtomicBool::new(false);

/// Keeps telemetry running. Hold it until the process ends: dropping
/// it sends the spans still waiting to the OTLP collector, if there is
/// one, and stops the exporter. Log lines do not depend on it.
#[must_use = "dropping the guard stops the export of spans"]
#[derive(Debug)]
pub struct TelemetryGuard {
    #[cfg(feature = "otel")]
    provider: Option<opentelemetry_sdk::trace::SdkTracerProvider>,
    #[cfg(not(feature = "otel"))]
    _private: (),
}

impl TelemetryGuard {
    /// Whether spans are being exported to an OTLP collector.
    #[must_use]
    pub fn exports_spans(&self) -> bool {
        #[cfg(feature = "otel")]
        {
            self.provider.is_some()
        }
        #[cfg(not(feature = "otel"))]
        {
            false
        }
    }
}

#[cfg(feature = "otel")]
impl Drop for TelemetryGuard {
    fn drop(&mut self) {
        if let Some(provider) = self.provider.take() {
            // Nothing can be done about a failed last export, and the
            // subscriber that would log it may already be gone.
            let _ = provider.shutdown();
        }
    }
}

/// The filter of log lines and spans: `rust_log` if there is one, else
/// everything at `level` and above.
fn build_filter(level: &str, rust_log: Option<&str>) -> Result<EnvFilter> {
    if let Some(directives) = rust_log.filter(|directives| !directives.trim().is_empty()) {
        return EnvFilter::builder().parse(directives).map_err(|error| {
            EngineError::Telemetry(format!(
                "{RUST_LOG}={directives:?} is not a filter: {error}"
            ))
        });
    }
    // `EnvFilter` would read an unknown word as the name of a target
    // and log everything of it, so the level is checked here.
    if !LOG_LEVELS
        .iter()
        .any(|known| known.eq_ignore_ascii_case(level))
    {
        return Err(EngineError::Telemetry(format!(
            "level {level:?} is not one of trace, debug, info, warn, error and off"
        )));
    }
    EnvFilter::builder()
        .parse(level)
        .map_err(|error| EngineError::Telemetry(format!("level {level:?}: {error}")))
}

type BoxedLayer = Box<dyn Layer<tracing_subscriber::Registry> + Send + Sync>;

#[cfg(feature = "otel")]
fn otel_layer(endpoint: &str) -> Result<(BoxedLayer, opentelemetry_sdk::trace::SdkTracerProvider)> {
    use opentelemetry::trace::TracerProvider as _;
    use opentelemetry_otlp::WithExportConfig as _;

    // The gRPC exporter makes its connection on the tokio runtime it
    // is built in, and panics without one.
    if tokio::runtime::Handle::try_current().is_err() {
        return Err(EngineError::Telemetry(
            "the OTLP exporter must be set up inside a tokio runtime".into(),
        ));
    }
    let exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_tonic()
        .with_endpoint(endpoint)
        .build()
        .map_err(|error| {
            EngineError::Telemetry(format!("OTLP exporter for {endpoint}: {error}"))
        })?;
    let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
        .with_batch_exporter(exporter)
        .with_resource(
            opentelemetry_sdk::Resource::builder()
                .with_service_name("topsched-engine")
                .build(),
        )
        .build();
    let layer = tracing_opentelemetry::layer()
        .with_tracer(provider.tracer("topsched-engine"))
        .boxed();
    Ok((layer, provider))
}

/// Installs the process-wide `tracing` subscriber.
///
/// * **Filter.** Events and spans at [`TelemetryConfig::level`] and
///   above pass. If the environment variable `RUST_LOG` is set and not
///   empty, its directives (such as `warn,topsched_engine=debug`) are
///   used instead.
/// * **Output.** Log lines go to standard output, in the
///   [`LogFormat`] asked for.
/// * **Spans.** With the `otel` feature and
///   [`TelemetryConfig::otel_endpoint`] set, spans are also exported
///   to that OTLP collector over gRPC. The call must then be made
///   inside a tokio runtime.
///
/// A process has one subscriber, so this works once.
///
/// # Errors
///
/// [`EngineError::Telemetry`] if
///
/// * a subscriber is already installed, by an earlier call or by
///   someone else;
/// * the level or `RUST_LOG` does not parse;
/// * an endpoint is set but the crate was built without the `otel`
///   feature: spans that were asked for must not be dropped in silence;
/// * the exporter cannot be built.
///
/// After an error nothing is installed, and the call may be made
/// again.
pub fn init_tracing(config: &TelemetryConfig) -> Result<TelemetryGuard> {
    let already = || EngineError::Telemetry("a tracing subscriber is already installed".into());
    if TRACING_INSTALLED.load(Ordering::SeqCst) {
        return Err(already());
    }
    let rust_log = std::env::var(RUST_LOG).ok();
    let filter = build_filter(&config.level, rust_log.as_deref())?;

    let mut layers: Vec<BoxedLayer> = Vec::with_capacity(2);
    layers.push(match config.format {
        LogFormat::Pretty => tracing_subscriber::fmt::layer().pretty().boxed(),
        LogFormat::Json => tracing_subscriber::fmt::layer().json().boxed(),
    });

    #[cfg(feature = "otel")]
    let provider = match &config.otel_endpoint {
        Some(endpoint) => {
            let (layer, provider) = otel_layer(endpoint)?;
            layers.push(layer);
            Some(provider)
        }
        None => None,
    };
    #[cfg(not(feature = "otel"))]
    if let Some(endpoint) = &config.otel_endpoint {
        return Err(EngineError::Telemetry(format!(
            "otel_endpoint is set to {endpoint}, but this build lacks the `otel` feature"
        )));
    }

    let installed = tracing_subscriber::registry()
        .with(layers)
        .with(filter)
        .try_init();
    if let Err(error) = installed {
        #[cfg(feature = "otel")]
        if let Some(provider) = provider {
            let _ = provider.shutdown();
        }
        return Err(EngineError::Telemetry(format!(
            "a tracing subscriber is already installed: {error}"
        )));
    }
    TRACING_INSTALLED.store(true, Ordering::SeqCst);
    Ok(TelemetryGuard {
        #[cfg(feature = "otel")]
        provider,
        #[cfg(not(feature = "otel"))]
        _private: (),
    })
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct PhaseLabel {
    phase: String,
}

fn duration_histogram() -> Histogram {
    Histogram::new(DURATION_BUCKETS_MS)
}

type UintGauge = Gauge<u64, AtomicU64>;

/// The Prometheus metrics of an engine. See the
/// [module documentation](self#metrics) for their names.
///
/// Clones share their values: every task of the engine holds one, and
/// whoever serves `/metrics` calls [`encode_text`](Self::encode_text).
/// Counters wrap round at `u64::MAX`.
#[derive(Clone, Debug)]
pub struct EngineMetrics {
    registry: Arc<Registry>,
    cycles: Counter,
    cycle_duration_ms: Family<PhaseLabel, Histogram, fn() -> Histogram>,
    units_committed: Counter,
    unit_conflicts: Counter,
    notices_sent: Counter,
    signals_received: Counter,
    signals_dropped: Counter,
    mirror_revision: UintGauge,
    mirror_lag_ms: UintGauge,
    leader: UintGauge,
    leader_epoch: UintGauge,
    pending_workloads: UintGauge,
    running_workloads: UintGauge,
    free_gpus: UintGauge,
    admitted: Counter,
    placed: Counter,
    preemptions: Counter,
    reservations: Counter,
}

impl Default for EngineMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineMetrics {
    /// The metrics of one engine, all at zero.
    #[must_use]
    pub fn new() -> Self {
        let mut registry = Registry::with_prefix("topsched");
        // The text format adds `_total` to the name of a counter.
        let mut counter = |name: &str, help: &str| {
            let counter = Counter::default();
            registry.register(name, help, counter.clone());
            counter
        };
        let cycles = counter("cycles", "Cycles run");
        let units_committed = counter("units_committed", "Commit units committed");
        let unit_conflicts = counter(
            "unit_conflicts",
            "Commits of a unit that lost to a concurrent write",
        );
        let notices_sent = counter("notices_sent", "Notices sent");
        let signals_received = counter("signals_received", "Signals taken in");
        let signals_dropped = counter(
            "signals_dropped",
            "Signals dropped because the channel was full",
        );
        let admitted = counter("admitted", "Workloads admitted to try placement");
        let placed = counter("placed", "Workloads placed");
        let preemptions = counter("preemptions", "Preemptions carried out");
        let reservations = counter("reservations", "Reservations made or replaced");

        let mut gauge = |name: &str, help: &str| {
            let gauge = UintGauge::default();
            registry.register(name, help, gauge.clone());
            gauge
        };
        let mirror_revision = gauge(
            "mirror_revision",
            "The store revision the mirror has reached",
        );
        let mirror_lag_ms = gauge(
            "mirror_lag_ms",
            "How far the mirror is behind the store, in milliseconds",
        );
        let leader = gauge("leader", "1 if this engine leads, 0 if not");
        let leader_epoch = gauge("leader_epoch", "The leader epoch this engine last saw");
        let pending_workloads = gauge("pending_workloads", "Workloads waiting");
        let running_workloads = gauge("running_workloads", "Workloads running");
        let free_gpus = gauge("free_gpus", "GPUs free");

        let cycle_duration_ms =
            Family::<PhaseLabel, Histogram, fn() -> Histogram>::new_with_constructor(
                duration_histogram,
            );
        // A family is only written once it has a series: have the one
        // every cycle observes there from the start, so that the metric
        // is in the first scrape too.
        let _ = cycle_duration_ms.get_or_create(&PhaseLabel {
            phase: PHASE_TOTAL.to_owned(),
        });
        registry.register(
            "cycle_duration_ms",
            "How long a cycle took, whole and by phase, in milliseconds",
            cycle_duration_ms.clone(),
        );

        Self {
            registry: Arc::new(registry),
            cycles,
            cycle_duration_ms,
            units_committed,
            unit_conflicts,
            notices_sent,
            signals_received,
            signals_dropped,
            mirror_revision,
            mirror_lag_ms,
            leader,
            leader_epoch,
            pending_workloads,
            running_workloads,
            free_gpus,
            admitted,
            placed,
            preemptions,
            reservations,
        }
    }

    /// The metrics in the text format a Prometheus scrape expects
    /// (OpenMetrics text, which ends in `# EOF`).
    #[must_use]
    pub fn encode_text(&self) -> String {
        let mut text = String::new();
        // Writing to a `String` cannot fail.
        let _ = encode(&mut text, &self.registry);
        text
    }

    /// Records one finished cycle that took `duration_ms` from start
    /// to end:
    ///
    /// * `topsched_cycles_total` goes up by one;
    /// * `duration_ms` is observed in `topsched_cycle_duration_ms`
    ///   under the phase [`PHASE_TOTAL`];
    /// * `topsched_admitted_total`, `topsched_placed_total` and
    ///   `topsched_reservations_total` go up by the cycle's `admitted`,
    ///   `placed` and `reservations`, and `topsched_preemptions_total`
    ///   by its `preemptions_executed`;
    /// * `topsched_pending_workloads` becomes the cycle's `pending`.
    ///
    /// A cycle counts the work of its phases, not their time, so the
    /// durations of single phases come from whoever times them, through
    /// [`observe_phase`](Self::observe_phase).
    pub fn record_cycle(&self, metrics: &CycleMetrics, duration_ms: u64) {
        self.cycles.inc();
        self.observe_phase(PHASE_TOTAL, duration_ms);
        self.admitted.inc_by(metrics.admitted);
        self.placed.inc_by(metrics.placed);
        self.preemptions.inc_by(metrics.preemptions_executed);
        self.reservations.inc_by(metrics.reservations);
        self.pending_workloads.set(metrics.pending);
    }

    /// Observes `duration_ms` in `topsched_cycle_duration_ms` under
    /// `phase`.
    pub fn observe_phase(&self, phase: &str, duration_ms: u64) {
        // Exact up to 2^53 ms, which is far longer than any cycle.
        #[allow(clippy::cast_precision_loss)]
        let value = duration_ms as f64;
        self.cycle_duration_ms
            .get_or_create(&PhaseLabel {
                phase: phase.to_owned(),
            })
            .observe(value);
    }

    /// Counts `units` commit units as committed.
    pub fn units_committed(&self, units: u64) {
        self.units_committed.inc_by(units);
    }

    /// Counts one commit of a unit that lost to a concurrent write.
    pub fn unit_conflict(&self) {
        self.unit_conflicts.inc();
    }

    /// Counts `notices` notices as sent.
    pub fn notices_sent(&self, notices: u64) {
        self.notices_sent.inc_by(notices);
    }

    /// Counts one signal as taken in.
    pub fn signal_received(&self) {
        self.signals_received.inc();
    }

    /// Counts one signal as dropped.
    pub fn signal_dropped(&self) {
        self.signals_dropped.inc();
    }

    /// Sets the revision the mirror has reached and how far it is
    /// behind the store.
    pub fn set_mirror(&self, revision: u64, lag_ms: u64) {
        self.mirror_revision.set(revision);
        self.mirror_lag_ms.set(lag_ms);
    }

    /// Sets whether this engine leads, and the leader epoch it last
    /// saw.
    pub fn set_leader(&self, leads: bool, epoch: u64) {
        self.leader.set(u64::from(leads));
        self.leader_epoch.set(epoch);
    }

    /// Sets the number of workloads waiting.
    pub fn set_pending_workloads(&self, workloads: u64) {
        self.pending_workloads.set(workloads);
    }

    /// Sets the number of workloads running.
    pub fn set_running_workloads(&self, workloads: u64) {
        self.running_workloads.set(workloads);
    }

    /// Sets the number of GPUs free.
    pub fn set_free_gpus(&self, gpus: u64) {
        self.free_gpus.set(gpus);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_configured_level_is_the_filter() {
        for level in [
            "trace", "debug", "info", "warn", "error", "off", "INFO", "Warn",
        ] {
            let filter = build_filter(level, None).unwrap();
            assert_eq!(
                filter.to_string().to_ascii_lowercase(),
                level.to_ascii_lowercase()
            );
        }
        // Empty or blank counts as not set.
        assert_eq!(build_filter("warn", Some("")).unwrap().to_string(), "warn");
        assert_eq!(
            build_filter("warn", Some("  ")).unwrap().to_string(),
            "warn"
        );
    }

    #[test]
    fn rust_log_overrides_the_configured_level() {
        let filter = build_filter("info", Some("warn,topsched_engine=debug")).unwrap();
        let text = filter.to_string();
        assert!(text.contains("warn"), "{text}");
        assert!(text.contains("topsched_engine=debug"), "{text}");
        assert!(!text.contains("info"), "{text}");
        // Even a level the configuration itself would refuse.
        assert!(build_filter("nonsense", Some("error")).is_ok());
    }

    #[test]
    fn a_bad_level_or_rust_log_is_an_error_not_a_panic() {
        for level in [
            "",
            "nonsense",
            "info,debug",
            "topsched_engine=debug",
            "inf o",
        ] {
            let error = build_filter(level, None).unwrap_err();
            assert!(
                matches!(error, EngineError::Telemetry(_)),
                "{level:?}: {error}"
            );
        }
        let error = build_filter("info", Some("topsched=loud")).unwrap_err();
        assert!(
            matches!(&error, EngineError::Telemetry(why) if why.contains("RUST_LOG")),
            "{error}"
        );
    }
}
