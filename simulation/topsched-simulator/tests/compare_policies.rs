//! Policies compared: the variants meet the same days, the report is
//! the same on any number of threads, and its statistics are what the
//! runs say.

use std::collections::BTreeSet;

use serde_json::{json, Value};

use topsched_simulator::compare::{
    metrics_of, sign_test, Comparison, ComparisonReport, Variant, Verdict, SIGN_TEST_CRITICAL,
};
use topsched_simulator::runner::Runner;
use topsched_simulator::scenario::{PolicySource, Scenario};
use topsched_simulator::topsched_runtime::embedded::Event;
use topsched_simulator::{Seed, SimError};

/// Sixteen GPUs that are asked for more than they have for an hour: a
/// gang or a service every forty seconds, on background jobs, with
/// faults. What a policy does with a queue shows; and on a cluster so
/// small a place that is not there is soon not found.
fn base() -> Scenario {
    Scenario::from_yaml_str(
        r#"
name: contended
seed: 1
horizon_ms: 3600000
cluster: { preset: tiny }
background: { target_bp: 2500, pattern: uniform, runtime: { lo: 300000, hi: 1800000 } }
workloads:
  synthetic:
    dist:
      training_bp: 8500
      size: { pow2: { min_exp: 0, max_exp: 3, weights: [4, 3, 2, 1] } }
      runtime_ms: { lo: 120000, hi: 900000 }
      inference: { replicas: [1, 2], tp_choices: [1] }
      spares_bp: 0
    arrivals: { poisson: { mean_gap_ms: 40000 } }
faults:
  model: { rate_per_million_gpu_hours: 60000, repair_after_ms: { lo: 300000, hi: 1200000 } }
jobs: { checkpoint_every_ms: 300000, checkpoint_cost_ms: 10000, restore_cost_ms: 15000, startup_ms: 5000 }
engine: { cycle_interval_ms: 15000, min_gap_ms: 3000 }
metrics: { sample_every_ms: 300000 }
invariants: { state_every_events: 500, store_every_events: 5000 }
"#,
    )
    .unwrap()
}

fn variants() -> Vec<(String, Variant)> {
    vec![
        ("default".into(), Variant::Policy(PolicySource::Default)),
        (
            "no-backfill".into(),
            Variant::overrides(json!({ "backfill_enabled": false })).unwrap(),
        ),
        (
            "no-plans".into(),
            Variant::Policy(PolicySource::Toml(
                "reservations_enabled = false\npreemption_enabled = false\n".into(),
            )),
        ),
    ]
}

fn seeds(count: u64) -> Vec<Seed> {
    (0..count).map(|n| Seed::new(900 + n)).collect()
}

/// Every number in `value`.
fn numbers(value: &Value, out: &mut Vec<serde_json::Number>) {
    match value {
        Value::Number(number) => out.push(number.clone()),
        Value::Array(items) => items.iter().for_each(|item| numbers(item, out)),
        Value::Object(fields) => fields.values().for_each(|item| numbers(item, out)),
        _ => {}
    }
}

/// Holds every statistic of `report` against the runs it was made of.
fn check_statistics(report: &ComparisonReport) {
    assert!(report.metrics.len() >= 10, "{}", report.metrics.len());
    for metric in &report.metrics {
        assert_eq!(metric.values.len(), report.variants.len());
        assert_eq!(metric.against_baseline.len(), report.variants.len() - 1);
        // The values are the runs'.
        for (variant, values) in metric.values.iter().enumerate() {
            for (seed, value) in values.iter().enumerate() {
                assert_eq!(
                    *value,
                    report.runs[&(variant, seed)]
                        .metrics
                        .get(&metric.metric)
                        .copied()
                );
            }
        }
        for (index, delta) in metric.against_baseline.iter().enumerate() {
            let variant = index + 1;
            assert_eq!(delta.variant, report.variants[variant]);
            // Paired, seed by seed.
            let differences: Vec<Option<i64>> = (0..report.seeds.len())
                .map(|seed| Some(metric.values[variant][seed]? - metric.values[0][seed]?))
                .collect();
            assert_eq!(delta.differences, differences, "{}", metric.metric);
            let mut present: Vec<i64> = differences.iter().flatten().copied().collect();
            present.sort_unstable();
            assert_eq!(delta.pairs as usize, present.len());
            // Wins by the direction of the metric.
            let better = |d: i64| {
                if metric.higher_is_better {
                    d > 0
                } else {
                    d < 0
                }
            };
            let wins = present.iter().filter(|d| better(**d)).count() as u32;
            let ties = present.iter().filter(|d| **d == 0).count() as u32;
            let losses = present.len() as u32 - wins - ties;
            assert_eq!(
                (delta.wins, delta.losses, delta.ties),
                (wins, losses, ties),
                "{} of {}",
                metric.metric,
                delta.variant
            );
            // Mean and median, in thousandths.
            if present.is_empty() {
                assert_eq!((delta.mean_milli, delta.median_milli), (None, None));
            } else {
                let n = present.len();
                let sum: i128 = present.iter().map(|d| i128::from(*d)).sum();
                assert_eq!(delta.mean_milli, Some((sum * 1_000 / n as i128) as i64));
                let median = (i128::from(present[(n - 1) / 2]) + i128::from(present[n / 2])) * 500;
                assert_eq!(delta.median_milli, Some(median as i64));
            }
            // The sign test, on what is not a tie.
            assert_eq!(delta.verdict, sign_test(wins, losses));
            let critical = SIGN_TEST_CRITICAL[(wins + losses) as usize];
            assert_eq!(delta.critical, u32::try_from(critical).ok());
            match delta.verdict {
                Verdict::Better => {
                    assert!(wins > losses && i64::from(losses) <= i64::from(critical))
                }
                Verdict::Worse => assert!(losses >= wins && i64::from(wins) <= i64::from(critical)),
                Verdict::Undecided => assert!(i64::from(wins.min(losses)) > i64::from(critical)),
                Verdict::Untested => panic!("fewer than 200 seeds are tested"),
            }
        }
    }
}

#[test]
fn every_variant_meets_the_same_days_and_the_report_is_what_the_runs_say() {
    let comparison = Comparison::new(base(), variants(), seeds(6)).unwrap();
    assert_eq!(comparison.jobs().len(), 18);
    assert_eq!(
        comparison.jobs()[..7],
        [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 0)]
    );
    let report = comparison.clone().threads(4).run().unwrap();
    assert_eq!(report.scenario, "contended");
    assert_eq!(report.variants, ["default", "no-backfill", "no-plans"]);
    assert_eq!(report.seeds, seeds(6));
    assert_eq!(report.runs.len(), 18);

    // -- Common random numbers ---------------------------------------
    // With one seed every variant was given the same: the same faults,
    // the same background jobs, the same workloads at the same times.
    assert_eq!(report.common_inputs(), [true; 6]);
    let inputs: BTreeSet<u64> = report.runs.values().map(|run| run.inputs).collect();
    assert_eq!(
        inputs.len(),
        6,
        "one day a seed, and no two seeds the same day"
    );
    // The policies are what differs: one fingerprint a variant.
    for variant in 0..3 {
        let policies: BTreeSet<u64> = (0..6)
            .map(|seed| report.runs[&(variant, seed)].policy_fingerprint)
            .collect();
        assert_eq!(policies.len(), 1);
    }
    let policies: BTreeSet<u64> = (0..3)
        .map(|variant| report.runs[&(variant, 0)].policy_fingerprint)
        .collect();
    assert_eq!(policies.len(), 3);
    // Seen directly: two variants with one seed, run by hand. The
    // fault plans are the same, and so is every workload handed in —
    // which, with how long each runs, is what its specification says —
    // at the same time.
    let handed_in = |variant: usize| {
        let scenario = comparison.scenario_of(variant, 2).unwrap();
        assert_eq!(scenario.seed, Seed::new(902));
        let runner = Runner::new(scenario).unwrap();
        let plan = runner.world().plan().to_vec();
        let background = runner.world().counters.background_jobs;
        let result = runner.run().unwrap();
        let submissions: Vec<(u64, String, u64, u32)> = result
            .event_log
            .entries()
            .iter()
            .filter_map(|entry| match &entry.event {
                Event::Submission {
                    workload,
                    spec_hash,
                    gpus,
                    ..
                } => Some((
                    entry.at.as_millis(),
                    workload.to_string(),
                    *spec_hash,
                    *gpus,
                )),
                _ => None,
            })
            .collect();
        assert_eq!(report.runs[&(variant, 2)].metrics, metrics_of(&result));
        (plan, background, submissions, result.event_log)
    };
    let (default, no_plans) = (handed_in(0), handed_in(2));
    assert_eq!(default.0, no_plans.0);
    assert!(!default.0.is_empty());
    assert_eq!(default.1, no_plans.1);
    assert!(default.1 > 0);
    assert_eq!(default.2, no_plans.2);
    assert!(default.2.len() > 60, "{}", default.2.len());
    // And what they did with the same day is not the same.
    assert_ne!(default.3, no_plans.3);

    // -- The statistics ----------------------------------------------
    check_statistics(&report);
    // Each of the metrics the documentation names, with its direction.
    for (name, higher) in [
        ("utilisation_bp", true),
        ("goodput_bp", true),
        ("jct_p50_ms", false),
        ("jct_p99_ms", false),
        ("mean_slowdown_bp", false),
        ("fragmentation_bp_8", false),
        ("fragmentation_bp_72", false),
        ("lost_gpu_hours_milli", false),
        ("fairness_bp", true),
        ("inference_availability_bp", true),
        ("completed", true),
        ("wait_p50_ms.normal", false),
        ("wait_p99_ms.normal", false),
    ] {
        let metric = report.metric(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(metric.higher_is_better, higher, "{name}");
    }
    assert!(report.metric("no_such_metric").is_none());
    // The variants differ from the baseline somewhere.
    let differs = |variant: usize| {
        report.metrics.iter().any(|metric| {
            metric.against_baseline[variant - 1]
                .differences
                .iter()
                .any(|d| d.is_some_and(|d| d != 0))
        })
    };
    assert!(differs(2), "a scheduler that plans nothing does otherwise");

    // -- Threads ------------------------------------------------------
    // The same report on one thread, on four, and on as many as there
    // are.
    let on_one = comparison.clone().threads(1).run().unwrap();
    let on_all = comparison.clone().run().unwrap();
    assert_eq!(on_one.deterministic_json(), report.deterministic_json());
    assert_eq!(on_all.deterministic_json(), report.deterministic_json());
    assert_eq!((on_one.threads, report.threads), (1, 4));
    assert_eq!(on_one.runs, report.runs);
    assert_eq!(on_one.metrics, report.metrics);

    // -- Written ------------------------------------------------------
    let json = report.to_json();
    let value: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        value.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["deterministic", "perf"]
    );
    assert_eq!(
        topsched_testkit::invariants::canonical_json(&value),
        json.trim_end()
    );
    let mut found = Vec::new();
    numbers(&value, &mut found);
    assert!(found.len() > 300);
    assert!(found.iter().all(|n| n.is_i64() || n.is_u64()));
    let deterministic = &value["deterministic"];
    assert_eq!(deterministic["baseline"], "default");
    assert_eq!(deterministic["runs"].as_array().unwrap().len(), 18);
    assert_eq!(deterministic["common_inputs"], json!(vec![true; 6]));
    assert_eq!(value["perf"]["threads"], 4);
    let utilisation = deterministic["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metric| metric["metric"] == "utilisation_bp")
        .unwrap();
    assert_eq!(utilisation["higher_is_better"], true);
    assert_eq!(utilisation["unit"], "basis_points");
    let delta = &utilisation["against_baseline"][1];
    assert_eq!(delta["variant"], "no-plans");
    assert_eq!(delta["differences"].as_array().unwrap().len(), 6);
    for field in [
        "mean_milli",
        "median_milli",
        "wins",
        "losses",
        "ties",
        "verdict",
        "critical",
        "pairs",
    ] {
        assert!(delta.get(field).is_some(), "no {field}");
    }

    let markdown = report.to_markdown();
    assert!(markdown.starts_with("# Policy comparison: contended\n"));
    assert!(markdown.contains("3 variants, 6 seeds, 18 runs. The baseline is `default`"));
    assert!(markdown.contains("every variant was given the same workloads"));
    for metric in &report.metrics {
        let heading = format!(
            "## `{}` ({} is better)",
            metric.metric,
            if metric.higher_is_better {
                "higher"
            } else {
                "lower"
            }
        );
        assert!(markdown.contains(&heading), "no {heading:?}");
    }
    assert!(markdown.contains("| `default` | "));
    assert!(markdown.contains(" | baseline | | | | | |"));
    assert!(markdown.contains("Differences of `no-backfill` by seed: "));
    assert!(markdown.contains("Differences of `no-plans` by seed: "));
    assert!(markdown.contains("(n = "));
    // The utilisation of the baseline, as a percentage with two
    // decimals: the mean of its six runs.
    let values: Vec<i64> = report.metric("utilisation_bp").unwrap().values[0]
        .iter()
        .flatten()
        .copied()
        .collect();
    let mean = values.iter().sum::<i64>() / values.len() as i64;
    assert!(markdown.contains(&format!(
        "| `default` | {}.{:02} % | baseline |",
        mean / 100,
        mean % 100
    )));
    // On one thread the Markdown is the same but for its last line.
    let body = |text: &str| text.rsplit_once("Took ").unwrap().0.to_owned();
    assert_eq!(body(&on_one.to_markdown()), body(&markdown));
}

#[test]
fn a_variant_that_is_the_baseline_ties_on_every_seed() {
    let report = Comparison::new(
        base(),
        vec![
            ("one".into(), Variant::Policy(PolicySource::Default)),
            ("other".into(), Variant::overrides(json!({})).unwrap()),
        ],
        seeds(7),
    )
    .unwrap()
    .run()
    .unwrap();
    check_statistics(&report);
    for metric in &report.metrics {
        let delta = &metric.against_baseline[0];
        assert!(delta.differences.iter().all(|d| d.is_none_or(|d| d == 0)));
        assert_eq!((delta.wins, delta.losses), (0, 0), "{}", metric.metric);
        assert_eq!(delta.ties, delta.pairs);
        if delta.pairs > 0 {
            assert_eq!((delta.mean_milli, delta.median_milli), (Some(0), Some(0)));
        }
        // Nothing is significant where nothing differs.
        assert_eq!(delta.verdict, Verdict::Undecided);
        assert_eq!(delta.critical, None);
    }
    // The same policy, so the same runs: but each its own.
    for seed in 0..7 {
        assert_eq!(report.runs[&(0, seed)], report.runs[&(1, seed)]);
    }
    assert_eq!(report.common_inputs(), [true; 7]);
    // Seven seeds would be enough to say so if they all fell one way.
    assert_eq!(sign_test(7, 0), Verdict::Better);
}

#[test]
fn a_comparison_that_cannot_be_run_says_what_is_wrong_with_it() {
    let path = |result: Result<Comparison, SimError>| {
        let error = result.unwrap_err();
        (error.path().map(str::to_owned), error.to_string())
    };
    let (at, text) = path(Comparison::new(base(), Vec::new(), seeds(2)));
    assert_eq!(at.as_deref(), Some("variants"), "{text}");
    let (at, _) = path(Comparison::new(base(), variants(), Vec::new()));
    assert_eq!(at.as_deref(), Some("seeds"));
    let (at, text) = path(Comparison::new(
        base(),
        vec![
            ("a".into(), Variant::Policy(PolicySource::Default)),
            ("a".into(), Variant::Policy(PolicySource::Default)),
        ],
        seeds(2),
    ));
    assert_eq!(at.as_deref(), Some("variants[1].name"), "{text}");
    let (at, _) = path(Comparison::new(
        base(),
        vec![(" ".into(), Variant::Policy(PolicySource::Default))],
        seeds(2),
    ));
    assert_eq!(at.as_deref(), Some("variants[0].name"));
    // An override that is no field of a policy, by its path.
    let (at, text) = path(Comparison::new(
        base(),
        vec![
            ("a".into(), Variant::Policy(PolicySource::Default)),
            (
                "b".into(),
                Variant::overrides(json!({ "admission": { "no_such_knob": 1 } })).unwrap(),
            ),
        ],
        seeds(2),
    ));
    assert_eq!(
        at.as_deref(),
        Some("variants[1].policy_overrides.admission.no_such_knob"),
        "{text}"
    );
    let (at, _) = path(Comparison::new(
        base(),
        vec![(
            "a".into(),
            Variant::Policy(PolicySource::Toml("not a policy".into())),
        )],
        seeds(2),
    ));
    assert_eq!(at.as_deref(), Some("variants[0].policy.toml"));
    let (at, text) = path(Comparison::new(
        base(),
        variants(),
        vec![Seed::new(1), Seed::new(2), Seed::new(1)],
    ));
    assert_eq!(at.as_deref(), Some("seeds[2]"), "{text}");

    // Overrides go over the base scenario's own, field by field, and a
    // policy in their place.
    let mut with_overrides = base();
    with_overrides.policy_overrides = serde_json::from_value(json!({
        "backfill_enabled": false,
        "admission": { "aging_cap": 0 },
    }))
    .unwrap();
    let comparison = Comparison::new(
        with_overrides,
        vec![
            (
                "over".into(),
                Variant::overrides(json!({ "tie_shuffle": true, "admission": { "aging_cap": 7 } }))
                    .unwrap(),
            ),
            ("instead".into(), Variant::Policy(PolicySource::Default)),
        ],
        seeds(1),
    )
    .unwrap();
    let over = comparison.scenario_of(0, 0).unwrap().policy().unwrap();
    assert!(over.tie_shuffle && !over.backfill_enabled);
    assert_eq!(over.admission.aging_cap, 7);
    let instead = comparison.scenario_of(1, 0).unwrap().policy().unwrap();
    assert!(instead.backfill_enabled && !instead.tie_shuffle);
    assert!(comparison.scenario_of(2, 0).is_none() && comparison.scenario_of(0, 1).is_none());
}
