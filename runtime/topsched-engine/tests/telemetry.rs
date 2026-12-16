//! The engine's Prometheus metrics: their names, which are part of the
//! engine's interface, and what moves them.

use std::collections::BTreeMap;

use topsched_engine::telemetry::{EngineMetrics, DURATION_BUCKETS_MS, PHASE_TOTAL};
use topsched_engine::topsched_core::cycle::CycleMetrics;

/// Every metric and its type, exactly. Dashboards and alerts are
/// written against these names: changing one is a breaking change.
const PINNED: [(&str, &str); 18] = [
    ("topsched_cycles_total", "counter"),
    ("topsched_cycle_duration_ms", "histogram"),
    ("topsched_units_committed_total", "counter"),
    ("topsched_unit_conflicts_total", "counter"),
    ("topsched_notices_sent_total", "counter"),
    ("topsched_signals_received_total", "counter"),
    ("topsched_signals_dropped_total", "counter"),
    ("topsched_mirror_revision", "gauge"),
    ("topsched_mirror_lag_ms", "gauge"),
    ("topsched_leader", "gauge"),
    ("topsched_leader_epoch", "gauge"),
    ("topsched_pending_workloads", "gauge"),
    ("topsched_running_workloads", "gauge"),
    ("topsched_free_gpus", "gauge"),
    ("topsched_admitted_total", "counter"),
    ("topsched_placed_total", "counter"),
    ("topsched_preemptions_total", "counter"),
    ("topsched_reservations_total", "counter"),
];

/// The samples of the text format: `name{labels}` to value.
fn samples(text: &str) -> BTreeMap<String, f64> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let (series, value) = line.rsplit_once(' ').expect("a sample has a value");
            (series.to_string(), value.parse().expect("a number"))
        })
        .collect()
}

fn sample(text: &str, series: &str) -> f64 {
    *samples(text)
        .get(series)
        .unwrap_or_else(|| panic!("no series {series} in\n{text}"))
}

#[test]
fn the_metric_names_are_pinned() {
    let text = EngineMetrics::new().encode_text();
    // The name a scrape sees: a counter's family is declared without
    // `_total`, and its sample carries it.
    let mut declared = BTreeMap::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (family, kind) = rest.split_once(' ').unwrap();
            let name = if kind == "counter" {
                format!("{family}_total")
            } else {
                family.to_string()
            };
            assert!(
                declared.insert(name.clone(), kind.to_string()).is_none(),
                "{name} declared twice"
            );
        }
    }
    let pinned: BTreeMap<String, String> = PINNED
        .iter()
        .map(|(name, kind)| ((*name).to_string(), (*kind).to_string()))
        .collect();
    assert_eq!(declared, pinned);
    assert_eq!(pinned.len(), 18);

    // Counters and gauges have a sample from the start, at zero, under
    // exactly the pinned name.
    let samples = samples(&text);
    for (name, kind) in PINNED {
        assert!(name.starts_with("topsched_"));
        if kind != "histogram" {
            assert_eq!(samples.get(name), Some(&0.0), "{name} in\n{text}");
        }
    }
    // The histogram is there from the start too, with no observations.
    assert_eq!(
        samples.get("topsched_cycle_duration_ms_count{phase=\"total\"}"),
        Some(&0.0),
        "{text}"
    );
    // Nothing else is exported.
    let others = samples
        .keys()
        .filter(|series| !series.starts_with("topsched_cycle_duration_ms_"))
        .count();
    assert_eq!(others, 17, "{text}");
}

#[test]
fn every_metric_has_help_and_the_text_is_well_formed() {
    let text = EngineMetrics::new().encode_text();
    let helps = text.lines().filter(|l| l.starts_with("# HELP ")).count();
    let types = text.lines().filter(|l| l.starts_with("# TYPE ")).count();
    assert_eq!((helps, types), (18, 18));
    for line in text.lines().filter(|l| l.starts_with("# HELP ")) {
        let help = line.splitn(4, ' ').nth(3).unwrap_or("");
        assert!(help.len() > 5, "{line}");
    }
    assert!(text.ends_with("# EOF\n"), "{text}");
}

#[test]
fn the_duration_histogram_has_the_pinned_buckets_and_a_phase_label() {
    assert_eq!(
        DURATION_BUCKETS_MS,
        [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1_000.0, 2_500.0, 5_000.0]
    );
    let metrics = EngineMetrics::new();
    metrics.observe_phase("commit", 7);
    let text = metrics.encode_text();
    let bounds: Vec<&str> = text
        .lines()
        .filter(|line| {
            line.starts_with("topsched_cycle_duration_ms_bucket{")
                && line.contains("phase=\"commit\"")
        })
        .map(|line| {
            let from = line.find("le=\"").unwrap() + 4;
            &line[from..from + line[from..].find('"').unwrap()]
        })
        .collect();
    assert_eq!(
        bounds,
        [
            "1.0", "5.0", "10.0", "25.0", "50.0", "100.0", "250.0", "500.0", "1000.0", "2500.0",
            "5000.0", "+Inf"
        ]
    );
}

#[test]
fn observations_land_in_the_right_buckets() {
    let metrics = EngineMetrics::new();
    // On a bound counts as within it.
    for duration in [0, 1, 2, 5, 100, 101, 5_000, 5_001, 1_000_000] {
        metrics.observe_phase("place", duration);
    }
    let text = metrics.encode_text();
    let bucket = |le: &str| {
        sample(
            &text,
            &format!("topsched_cycle_duration_ms_bucket{{le=\"{le}\",phase=\"place\"}}"),
        )
    };
    assert_eq!(bucket("1.0"), 2.0);
    assert_eq!(bucket("5.0"), 4.0);
    assert_eq!(bucket("50.0"), 4.0);
    assert_eq!(bucket("100.0"), 5.0);
    assert_eq!(bucket("250.0"), 6.0);
    assert_eq!(bucket("5000.0"), 7.0);
    assert_eq!(bucket("+Inf"), 9.0);
    assert_eq!(
        sample(&text, "topsched_cycle_duration_ms_count{phase=\"place\"}"),
        9.0
    );
    assert_eq!(
        sample(&text, "topsched_cycle_duration_ms_sum{phase=\"place\"}"),
        1_010_210.0
    );
}

#[test]
fn record_cycle_maps_the_cycle_metrics() {
    let metrics = EngineMetrics::new();
    let mut cycle = CycleMetrics {
        admitted: 5,
        placed: 3,
        pending: 11,
        rejected: 100,
        reservations: 2,
        backfills: 200,
        preemptions_planned: 300,
        preemptions_executed: 4,
        rollbacks: 400,
        releases: 500,
        resizes: 600,
        warnings: 700,
        signals_applied: 800,
        ..CycleMetrics::default()
    };
    cycle.charge("admission", 40);
    cycle.charge("placement", 60);
    metrics.record_cycle(&cycle, 42);

    let text = metrics.encode_text();
    assert_eq!(sample(&text, "topsched_cycles_total"), 1.0);
    assert_eq!(sample(&text, "topsched_admitted_total"), 5.0);
    assert_eq!(sample(&text, "topsched_placed_total"), 3.0);
    assert_eq!(sample(&text, "topsched_preemptions_total"), 4.0);
    assert_eq!(sample(&text, "topsched_reservations_total"), 2.0);
    assert_eq!(sample(&text, "topsched_pending_workloads"), 11.0);
    let total = format!("phase=\"{PHASE_TOTAL}\"");
    assert_eq!(
        sample(
            &text,
            &format!("topsched_cycle_duration_ms_count{{{total}}}")
        ),
        1.0
    );
    assert_eq!(
        sample(&text, &format!("topsched_cycle_duration_ms_sum{{{total}}}")),
        42.0
    );
    assert_eq!(
        sample(
            &text,
            &format!("topsched_cycle_duration_ms_bucket{{le=\"50.0\",{total}}}")
        ),
        1.0
    );
    assert_eq!(
        sample(
            &text,
            &format!("topsched_cycle_duration_ms_bucket{{le=\"25.0\",{total}}}")
        ),
        0.0
    );
    // Work units are not time: no phase but the total was observed.
    assert!(!text.contains("phase=\"admission\""), "{text}");
    // What record_cycle does not own stays put.
    for untouched in [
        "topsched_units_committed_total",
        "topsched_unit_conflicts_total",
        "topsched_notices_sent_total",
        "topsched_signals_received_total",
        "topsched_signals_dropped_total",
        "topsched_mirror_revision",
        "topsched_mirror_lag_ms",
        "topsched_leader",
        "topsched_leader_epoch",
        "topsched_running_workloads",
        "topsched_free_gpus",
    ] {
        assert_eq!(sample(&text, untouched), 0.0, "{untouched}");
    }

    // Counters add up over cycles; the gauge follows the last one.
    cycle.pending = 1;
    metrics.record_cycle(&cycle, 3_000);
    metrics.record_cycle(&CycleMetrics::default(), 0);
    let text = metrics.encode_text();
    assert_eq!(sample(&text, "topsched_cycles_total"), 3.0);
    assert_eq!(sample(&text, "topsched_admitted_total"), 10.0);
    assert_eq!(sample(&text, "topsched_placed_total"), 6.0);
    assert_eq!(sample(&text, "topsched_preemptions_total"), 8.0);
    assert_eq!(sample(&text, "topsched_reservations_total"), 4.0);
    assert_eq!(sample(&text, "topsched_pending_workloads"), 0.0);
    assert_eq!(
        sample(&text, &format!("topsched_cycle_duration_ms_sum{{{total}}}")),
        3_042.0
    );
}

#[test]
fn the_other_metrics_move_as_told() {
    let metrics = EngineMetrics::new();
    metrics.units_committed(4);
    metrics.units_committed(0);
    metrics.unit_conflict();
    metrics.unit_conflict();
    metrics.notices_sent(9);
    for _ in 0..3 {
        metrics.signal_received();
    }
    metrics.signal_dropped();
    metrics.set_mirror(1_234, 56);
    metrics.set_leader(true, 7);
    metrics.set_pending_workloads(21);
    metrics.set_running_workloads(22);
    metrics.set_free_gpus(23);

    let text = metrics.encode_text();
    for (series, value) in [
        ("topsched_units_committed_total", 4.0),
        ("topsched_unit_conflicts_total", 2.0),
        ("topsched_notices_sent_total", 9.0),
        ("topsched_signals_received_total", 3.0),
        ("topsched_signals_dropped_total", 1.0),
        ("topsched_mirror_revision", 1_234.0),
        ("topsched_mirror_lag_ms", 56.0),
        ("topsched_leader", 1.0),
        ("topsched_leader_epoch", 7.0),
        ("topsched_pending_workloads", 21.0),
        ("topsched_running_workloads", 22.0),
        ("topsched_free_gpus", 23.0),
    ] {
        assert_eq!(sample(&text, series), value, "{series}");
    }

    // Gauges go down as well as up; the leader gauge is 0 or 1 and
    // the epoch outlives the lease.
    metrics.set_leader(false, 7);
    metrics.set_free_gpus(0);
    let text = metrics.encode_text();
    assert_eq!(sample(&text, "topsched_leader"), 0.0);
    assert_eq!(sample(&text, "topsched_leader_epoch"), 7.0);
    assert_eq!(sample(&text, "topsched_free_gpus"), 0.0);
}

#[test]
fn large_gauges_are_written_whole() {
    let metrics = EngineMetrics::new();
    metrics.set_mirror(u64::MAX, u64::MAX - 1);
    let text = metrics.encode_text();
    assert!(
        text.contains("topsched_mirror_revision 18446744073709551615\n"),
        "{text}"
    );
    assert!(
        text.contains("topsched_mirror_lag_ms 18446744073709551614\n"),
        "{text}"
    );
}

#[test]
fn clones_share_their_values_and_separate_metrics_do_not() {
    let metrics = EngineMetrics::new();
    let clone = metrics.clone();
    let other = EngineMetrics::default();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let metrics = metrics.clone();
            scope.spawn(move || {
                for _ in 0..1_000 {
                    metrics.signal_received();
                    metrics.observe_phase("mirror", 1);
                }
            });
        }
    });
    let text = clone.encode_text();
    assert_eq!(sample(&text, "topsched_signals_received_total"), 8_000.0);
    assert_eq!(
        sample(&text, "topsched_cycle_duration_ms_count{phase=\"mirror\"}"),
        8_000.0
    );
    assert_eq!(
        sample(&other.encode_text(), "topsched_signals_received_total"),
        0.0
    );
}
