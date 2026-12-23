//! The regression gate, measured.
//!
//! * **Boundaries.** For every default spec, and for a relative
//!   tolerance whose allowance is whole and one whose is not, a metric
//!   exactly at its tolerance passes, one unit past it fails, an
//!   improvement at its tolerance is unchanged and one unit past it is
//!   an improvement: every case, in both directions.
//! * **The rules.** A violation fails whatever the metrics say; a
//!   stale run fails unless that is allowed; a metric one has and the
//!   other has not is listed and not failed on.
//! * **An unchanged build.** The regression suite, run twice, gives no
//!   regression and nothing stale; and a run now passes the committed
//!   baseline, `baselines/regression.json`.
//!
//! To write the committed baseline again, after a change that is meant
//! to move the metrics:
//!
//! ```text
//! UPDATE_BASELINE=1 cargo test -p topsched-sim --test gate -- --nocapture
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use topsched_sim::baseline::{
    update_if_requested, Direction, MetricChange, MetricSpec, Verdict, UPDATE_VAR,
};
use topsched_sim::catalog::Overrides;
use topsched_sim::prelude::*;
use topsched_sim::suites::{EntryResult, Fingerprint, RunRecord, Spread, SuitePerf};
use topsched_testkit::invariants::canonical_json;

/// The committed baseline of the regression suite.
fn committed() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../baselines/regression.json")
}

/// A result of suite `suite` with one run per entry: each entry its
/// scenario, its fingerprint, its policy and its metrics.
/// An entry of [`result`]: its scenario, its fingerprint, its policy
/// and its metrics.
type Made<'a> = (&'a str, u64, u64, &'a [(&'a str, i64)]);

fn result(suite: &str, entries: &[Made<'_>]) -> SuiteResult {
    SuiteResult {
        suite: suite.to_owned(),
        entries: entries
            .iter()
            .map(|(scenario, fingerprint, policy, metrics)| {
                let metrics: BTreeMap<String, i64> = metrics
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), *value))
                    .collect();
                EntryResult {
                    scenario: (*scenario).to_owned(),
                    overrides: Overrides::default(),
                    runs: vec![RunRecord {
                        seed: Seed::new(1),
                        scenario_fingerprint: Fingerprint(*fingerprint),
                        policy_fingerprint: Fingerprint(*policy),
                        event_count: 1,
                        end_ms: 1,
                        log_digest: Fingerprint(0),
                        metrics: metrics.clone(),
                        violations: Vec::new(),
                    }],
                    metrics: metrics
                        .iter()
                        .map(|(name, value)| (name.clone(), Spread::of(&[*value]).unwrap()))
                        .collect(),
                    violations: 0,
                }
            })
            .collect(),
        results: BTreeMap::new(),
        perf: SuitePerf::default(),
    }
}

/// The verdict of the one metric `metric` of one entry, `current`
/// against `baseline`, under `gate`, with whether the gate passed.
fn judged(gate: &Gate, metric: &str, baseline: i64, current: i64) -> (Verdict, bool) {
    let kept = Baseline::from_result(&result("s", &[("e", 7, 9, &[(metric, baseline)])]));
    let report = gate.check(&result("s", &[("e", 7, 9, &[(metric, current)])]), &kept);
    assert!(
        report.stale.is_empty() && report.missing.is_empty(),
        "{report:?}"
    );
    let changes: Vec<&MetricChange> = report.changes();
    assert_eq!(changes.len(), 1, "{metric}: {report:?}");
    let change = changes[0];
    assert_eq!((change.baseline, change.current), (baseline, current));
    assert_eq!(change.change, current - baseline);
    (change.verdict, report.passed)
}

// ---------------------------------------------------------------------
// Boundaries
// ---------------------------------------------------------------------

#[test]
fn every_tolerance_holds_exactly_at_its_boundary() {
    let gate = Gate::default();
    // A metric of each default spec, with a baseline whose allowance
    // is worked out here by hand.
    let cases: [(&str, i64, i64); 10] = [
        // (metric, baseline, allowance)
        ("utilisation_bp", 6_000, 100),
        ("goodput_bp", 8_500, 100),
        // 10 % of 123 457 ms: 12 345.7, of which 12 345 is allowed.
        ("wait_p99_ms.high", 123_457, 12_345),
        // 5 % of 120 000 ms, a whole number.
        ("jct_p50_ms", 120_000, 6_000),
        // 5 % of 13 333 bp: 666.65.
        ("mean_slowdown_bp", 13_333, 666),
        ("fragmentation_bp_8", 2_500, 200),
        // 3 % of 1 570 thousandths of a hop: 47.1.
        ("mean_hops_milli", 1_570, 47),
        ("fairness_bp", 9_000, 200),
        ("inference_availability_bp", 9_900, 50),
        // 10 % of 4 321 thousandths of a GPU-hour: 432.1.
        ("lost_gpu_hours_milli", 4_321, 432),
    ];
    let mut checked = 0;
    let mut matched = 0;
    for (metric, baseline, allowance) in cases {
        let spec = gate
            .spec_of(metric)
            .unwrap_or_else(|| panic!("no spec of {metric}"));
        assert_eq!(spec.tolerance.allowance(baseline), allowance, "{metric}");
        // Worse is down for a metric better higher, up for one better
        // lower.
        let worse = match spec.direction {
            Direction::HigherIsBetter => -1,
            Direction::LowerIsBetter => 1,
        };
        for (by, verdict) in [
            (0, Verdict::Unchanged),
            (allowance, Verdict::Unchanged),
            (allowance + 1, Verdict::Regression),
            (-allowance, Verdict::Unchanged),
            (-(allowance + 1), Verdict::Improvement),
            (1, Verdict::Unchanged),
            (-1, Verdict::Unchanged),
        ] {
            let current = baseline + worse * by;
            let (got, passed) = judged(&gate, metric, baseline, current);
            checked += 1;
            if got == verdict && passed == (verdict != Verdict::Regression) {
                matched += 1;
            } else {
                println!(
                    "{metric}: {baseline} -> {current}: {got:?}, passed {passed}; want {verdict:?}"
                );
            }
        }
    }

    // A relative tolerance of a baseline of nothing allows nothing.
    for (current, verdict) in [(0, Verdict::Unchanged), (1, Verdict::Regression)] {
        let (got, passed) = judged(&gate, "lost_gpu_hours_milli", 0, current);
        checked += 1;
        matched += usize::from(got == verdict && passed == (verdict == Verdict::Unchanged));
    }
    // An absolute tolerance in milliseconds, as a spec of one's own.
    let minute = Gate::new(vec![MetricSpec::new(
        "jct_p50_ms",
        Direction::LowerIsBetter,
        Tolerance::AbsoluteMs(60_000),
    )]);
    for (current, verdict) in [
        (160_000, Verdict::Unchanged),
        (160_001, Verdict::Regression),
        (40_000, Verdict::Unchanged),
        (39_999, Verdict::Improvement),
    ] {
        let (got, passed) = judged(&minute, "jct_p50_ms", 100_000, current);
        checked += 1;
        matched += usize::from(got == verdict && passed == (verdict != Verdict::Regression));
    }
    println!("gate boundaries: {matched} of {checked} cases as specified");
    assert_eq!(matched, checked);
    assert_eq!(checked, 10 * 7 + 2 + 4);
}

#[test]
fn the_default_specs_are_the_documented_ones() {
    use topsched_sim::baseline::Direction::{HigherIsBetter as Higher, LowerIsBetter as Lower};
    use Tolerance::{AbsoluteBp, RelativeBp};
    let expected = [
        ("utilisation_bp", Higher, AbsoluteBp(100)),
        ("goodput_bp", Higher, AbsoluteBp(100)),
        ("wait_p99_ms", Lower, RelativeBp(1_000)),
        ("jct_p50_ms", Lower, RelativeBp(500)),
        ("mean_slowdown_bp", Lower, RelativeBp(500)),
        ("fragmentation_bp_8", Lower, AbsoluteBp(200)),
        ("mean_hops_milli", Lower, RelativeBp(300)),
        ("fairness_bp", Higher, AbsoluteBp(200)),
        ("inference_availability_bp", Higher, AbsoluteBp(50)),
        ("lost_gpu_hours_milli", Lower, RelativeBp(1_000)),
    ];
    let specs = MetricSpec::defaults();
    assert_eq!(specs.len(), expected.len());
    let source =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/baseline.rs"))
            .unwrap();
    for (spec, (name, direction, tolerance)) in specs.iter().zip(expected) {
        assert_eq!(
            (spec.name.as_str(), spec.direction, spec.tolerance),
            (name, direction, tolerance)
        );
        // In the documented table, which way it is better.
        let better = match direction {
            Higher => "higher",
            Lower => "lower",
        };
        assert!(
            source
                .lines()
                .any(|line| line.starts_with(&format!("//! | `{name}"))
                    && line.contains(&format!("| {better} |"))),
            "{name} is not in the documented table"
        );
        // Each is a metric the simulator has, of the unit its
        // tolerance is for.
        let (higher, unit) = topsched_sim::simulator::compare::metric_kind(name);
        assert_eq!(higher, direction == Higher, "{name}");
        if let AbsoluteBp(_) = tolerance {
            assert_eq!(
                unit,
                topsched_sim::simulator::compare::Unit::BasisPoints,
                "{name}"
            );
        }
    }
    // Every class's waiting time, and only that.
    let gate = Gate::default();
    assert!(gate.spec_of("wait_p99_ms.low").is_some());
    assert!(gate.spec_of("wait_p50_ms.low").is_none());
    assert!(gate.spec_of("jct_p99_ms").is_none());
    assert!(gate.spec_of("completed").is_none());
}

// ---------------------------------------------------------------------
// The rules
// ---------------------------------------------------------------------

#[test]
fn violations_and_stale_baselines_fail_and_missing_metrics_do_not() {
    let gate = Gate::default();
    let metrics: &[(&str, i64)] = &[("utilisation_bp", 5_000), ("wait_p99_ms.high", 60_000)];
    let run = result("regression", &[("a", 1, 9, metrics), ("b", 2, 9, metrics)]);
    let baseline = Baseline::from_result(&run);
    assert_eq!(baseline.suite, "regression");
    assert_eq!(baseline.crate_version, topsched_sim::VERSION);
    assert_eq!(baseline.policy_fingerprint, Fingerprint(9));
    assert_eq!(baseline.entries["a"]["utilisation_bp"], 5_000);
    let clean = gate.check(&run, &baseline);
    assert!(clean.passed, "{clean:?}");
    assert_eq!((clean.regressions.len(), clean.improvements.len()), (0, 0));
    assert_eq!(clean.unchanged.len(), 4);
    assert!(clean.stale.is_empty() && clean.missing.is_empty());

    // A violation fails, with every metric as it was.
    let mut violated = run.clone();
    violated.entries[1].violations = 1;
    let report = gate.check(&violated, &baseline);
    assert!(!report.passed);
    assert_eq!((report.violations, report.regressions.len()), (1, 0));
    assert!(report.to_markdown().contains("**1 invariant violations**"));

    // Stale: another scenario fingerprint, another policy, another
    // suite, an entry more or less. Fails, unless allowed.
    let stale_cases: [(SuiteResult, &str); 5] = [
        (
            result("regression", &[("a", 1, 9, metrics), ("b", 3, 9, metrics)]),
            "another scenario, other seeds or other overrides",
        ),
        (
            result("regression", &[("a", 1, 8, metrics), ("b", 2, 8, metrics)]),
            "the policy is 0x0000000000000008",
        ),
        (
            result("nightly", &[("a", 1, 9, metrics), ("b", 2, 9, metrics)]),
            "suite \"nightly\"",
        ),
        (
            result("regression", &[("a", 1, 9, metrics)]),
            "entry b is in the baseline and was not run",
        ),
        (
            result(
                "regression",
                &[
                    ("a", 1, 9, metrics),
                    ("b", 2, 9, metrics),
                    ("c", 4, 9, metrics),
                ],
            ),
            "entry c was run and is not in the baseline",
        ),
    ];
    for (stale, why) in &stale_cases {
        let report = gate.check(stale, &baseline);
        assert!(!report.passed, "{why}");
        assert!(report.regressions.is_empty());
        assert!(
            report.stale.iter().any(|said| said.contains(why)),
            "{why}: {:?}",
            report.stale
        );
        let allowed = gate.clone().allow_stale(true).check(stale, &baseline);
        assert!(allowed.passed, "{why}");
        assert_eq!(allowed.stale, report.stale);
        // Compared all the same.
        assert!(!allowed.unchanged.is_empty());
        let markdown = report.to_markdown();
        assert!(
            markdown.contains("**Stale baseline** (this fails"),
            "{markdown}"
        );
        assert!(allowed
            .to_markdown()
            .contains("(allowed, and compared all the same)"));
    }
    // Stale and a regression: both said, and it fails either way.
    let worse = result(
        "regression",
        &[
            (
                "a",
                1,
                9,
                &[("utilisation_bp", 4_000), ("wait_p99_ms.high", 60_000)],
            ),
            ("b", 3, 9, metrics),
        ],
    );
    let report = gate.clone().allow_stale(true).check(&worse, &baseline);
    assert!(!report.passed);
    assert_eq!(report.regressions.len(), 1);
    assert_eq!(report.stale.len(), 1);

    // A metric in one and not the other: listed, and no failure. A
    // metric no spec names is not judged.
    let fewer = result(
        "regression",
        &[
            (
                "a",
                1,
                9,
                &[("utilisation_bp", 5_000), ("wait_p99_ms.low", 1)],
            ),
            (
                "b",
                2,
                9,
                &[
                    ("utilisation_bp", 5_000),
                    ("wait_p99_ms.high", 60_000),
                    ("completed", 3),
                ],
            ),
        ],
    );
    let report = gate.check(&fewer, &baseline);
    assert!(report.passed, "{report:?}");
    assert_eq!(
        report.missing,
        [
            "a: wait_p99_ms.high (in the baseline, not in this run)",
            "a: wait_p99_ms.low (in this run, not in the baseline)",
        ]
    );
    assert!(report
        .changes()
        .iter()
        .all(|change| change.metric != "completed"));
    assert!(report
        .to_markdown()
        .contains("Not compared, being in one and not the other"));
}

#[test]
fn a_report_reads_as_a_pull_request_comment() {
    let gate = Gate::default();
    let before = result(
        "regression",
        &[(
            "quota-storm",
            1,
            9,
            &[
                ("utilisation_bp", 6_000),
                ("jct_p50_ms", 120_000),
                ("fairness_bp", 9_000),
            ],
        )],
    );
    let after = result(
        "regression",
        &[(
            "quota-storm",
            1,
            9,
            &[
                ("utilisation_bp", 5_850),
                ("jct_p50_ms", 100_000),
                ("fairness_bp", 9_000),
            ],
        )],
    );
    let report = gate.check(&after, &Baseline::from_result(&before));
    assert!(!report.passed);
    let markdown = report.to_markdown();
    assert!(
        markdown.starts_with("## Regression gate: regression — ❌ failed\n"),
        "{markdown}"
    );
    assert!(
        markdown.contains("1 regressions, 1 improvements, 1 unchanged; 0 invariant violations.")
    );
    assert!(
        markdown.contains("| Entry | Metric | Baseline | Current | Change | Tolerance | Verdict |")
    );
    for row in [
        "| quota-storm | `fairness_bp` | 90.00 % | 90.00 % | 0.00 pp (0.00 %) | 200 bp absolute | unchanged |",
        "| quota-storm | `jct_p50_ms` | 120.000 s | 100.000 s | -20.000 s (-16.66 %) | 500 bp relative | ✅ improvement |",
        "| quota-storm | `utilisation_bp` | 60.00 % | 58.50 % | -1.50 pp (-2.50 %) | 100 bp absolute | ❌ regression |",
    ] {
        assert!(markdown.contains(row), "no row {row:?} in\n{markdown}");
    }
    // In the order of entries and metrics.
    let rows: Vec<&str> = markdown
        .lines()
        .filter(|line| line.starts_with("| quota-storm"))
        .collect();
    assert_eq!(rows.len(), 3);
    assert!(rows[0].contains("fairness") && rows[2].contains("utilisation"));
    let passing = gate.check(&before, &Baseline::from_result(&before));
    assert!(passing
        .to_markdown()
        .starts_with("## Regression gate: regression — ✅ passed\n"));
}

#[test]
fn a_baseline_is_canonical_json_and_is_written_only_when_asked() {
    let run = result(
        "regression",
        &[
            ("b", 2, 9, &[("utilisation_bp", 5_000)]),
            ("a", u64::MAX, 9, &[("goodput_bp", -3)]),
        ],
    );
    let baseline = Baseline::from_result(&run);
    let json = baseline.to_json();
    assert!(json.ends_with('\n') && json.trim_end().lines().count() == 1);
    let value: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(canonical_json(&value), json.trim_end());
    // An entry's fingerprint is that of its runs', in hex.
    assert_eq!(
        value["fingerprints"]["a"],
        run.entries[1].fingerprint().to_string()
    );
    assert_ne!(run.entries[1].fingerprint(), Fingerprint(u64::MAX));
    assert_eq!(value["policy_fingerprint"], "0x0000000000000009");
    assert_eq!(Baseline::from_json(&json).unwrap(), baseline);
    let error = Baseline::from_json(&json.replace("\"suite\"", "\"suit\"")).unwrap_err();
    assert!(error.to_string().contains("not a baseline"), "{error}");

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gate-update");
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("deeper/regression.json");
    for vars in [
        vec![],
        vec![(UPDATE_VAR, "0")],
        vec![(UPDATE_VAR, "yes")],
        vec![(UPDATE_VAR, " 1")],
        vec![("UPDATE_BASELINES", "1")],
    ] {
        assert!(
            !update_if_requested(&path, &run, vars.clone()).unwrap(),
            "{vars:?}"
        );
        assert!(!path.exists(), "{vars:?}");
    }
    let vars = vec![
        ("HOME".to_owned(), "/".to_owned()),
        (UPDATE_VAR.to_owned(), "1".to_owned()),
    ];
    assert!(update_if_requested(&path, &run, vars).unwrap());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), json);
    assert_eq!(Baseline::load(&path).unwrap(), baseline);
    assert!(matches!(
        Baseline::load(dir.join("none.json")).unwrap_err(),
        SimError::Io(_)
    ));
}

// ---------------------------------------------------------------------
// An unchanged build
// ---------------------------------------------------------------------

#[test]
fn the_regression_suite_run_twice_has_no_regression_and_nothing_stale() {
    let catalog = Catalog::builtin();
    let suite = Suite::regression(&catalog);
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);

    let first = run_suite(&suite, &catalog, threads, None).unwrap();
    // `UPDATE_BASELINE=1` writes the committed baseline from this run.
    if update_if_requested(committed(), &first, std::env::vars()).unwrap() {
        println!("wrote {}", committed().display());
    }
    let second = run_suite(&suite, &catalog, threads, None).unwrap();
    println!(
        "regression: {} entries, {} runs, twice, in {:.1} s and {:.1} s on {threads} threads; \
         {} and {} violations",
        second.entries.len(),
        second.results.len(),
        first.perf.wall_ms as f64 / 1_000.0,
        second.perf.wall_ms as f64 / 1_000.0,
        first.violations(),
        second.violations(),
    );
    assert_eq!(first.deterministic_json(), second.deterministic_json());
    assert_eq!(second.violations(), 0);

    // The second against the first: nothing moved.
    let gate = Gate::default();
    let report = gate.check(&second, &Baseline::from_result(&first));
    println!(
        "regression against itself: {} regressions, {} improvements, {} unchanged, {} stale, \
         {} missing",
        report.regressions.len(),
        report.improvements.len(),
        report.unchanged.len(),
        report.stale.len(),
        report.missing.len(),
    );
    assert!(report.passed, "{}", report.to_markdown());
    assert_eq!(report.regressions, Vec::<MetricChange>::new());
    assert_eq!(report.stale, Vec::<String>::new());
    assert_eq!(report.improvements, Vec::<MetricChange>::new());
    assert!(report.missing.is_empty());
    assert!(report.unchanged.iter().all(|change| change.change == 0));
    // Every entry, and on every entry the metrics of the default specs
    // that it has.
    assert_eq!(report.unchanged.len(), {
        second
            .entries
            .iter()
            .map(|entry| {
                entry
                    .metrics
                    .keys()
                    .filter(|m| gate.spec_of(m).is_some())
                    .count()
            })
            .sum::<usize>()
    });
    assert!(
        report.unchanged.len() >= 3 * 8,
        "{}",
        report.unchanged.len()
    );

    // And against the committed baseline: the build is the one it was
    // recorded with, or one that changes nothing the gate holds.
    let path = committed();
    assert!(
        path.is_file(),
        "{} is missing: write it with UPDATE_BASELINE=1 cargo test -p topsched-sim --test gate",
        path.display()
    );
    let kept = Baseline::load(&path).unwrap();
    let report = gate.check(&second, &kept);
    println!(
        "regression against {}:\n{}",
        path.display(),
        report.to_markdown()
    );
    assert_eq!(
        report.stale,
        Vec::<String>::new(),
        "the committed baseline is stale"
    );
    assert_eq!(report.regressions, Vec::<MetricChange>::new());
    assert!(report.passed);
    // Written as it would be now: byte for byte, when nothing moved.
    if report.improvements.is_empty() && kept.crate_version == topsched_sim::VERSION {
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            Baseline::from_result(&second).to_json()
        );
    }
}
