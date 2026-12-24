//! The regression gate, end to end: the regression suite run and held
//! against the committed baseline, and regressions planted to see that
//! the gate catches them.
//!
//! * **The gate passes** on the code as it is: the regression suite
//!   against `baselines/regression.json`, with the default specs. Its
//!   report is printed.
//! * **Planted regressions are caught.** Each is turned on by a field
//!   of the scenarios' policy, set through the suite's overrides, and
//!   never by a change of code; for each the gate fails and lists the
//!   metric it was planted to move:
//!
//!   | Planted | Moves | On |
//!   | --- | --- | --- |
//!   | the weight of hops at nothing | `mean_hops_milli` | `nvl72-steady` |
//!   | the weight of fragmentation at nothing | `fragmentation_bp_8` | `hgx-busy` |
//!   | reservations off | `wait_p99_ms` of a class | `hgx-busy` |
//!
//! * **A stale run fails.** A run of scenarios whose fingerprints are
//!   not the baseline's is not the experiment the baseline recorded:
//!   it fails, unless the gate is told to allow it.
//!
//! Everything here is written against `topsched_sim` alone.
//!
//! The suite is fifty runs of six hours, and it is run five times
//! here: in an optimised build that takes a few minutes,
//!
//! ```text
//! cargo test --release -p topsched-sim --test regression_gate -- --nocapture
//! ```
//!
//! and in an unoptimised one about half an hour. The baseline is
//! written again, from the code as it is, by the test of `tests/gate.rs`
//! with `UPDATE_BASELINE=1`.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use serde_json::{json, Value};

use topsched_sim::catalog::BUNDLED;
use topsched_sim::prelude::*;

/// Held by a test while it runs a suite.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8)
}

fn committed() -> Baseline {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../baselines/regression.json");
    Baseline::load(&path).unwrap_or_else(|error| {
        panic!(
            "{error}\nwrite it with: UPDATE_BASELINE=1 cargo test --release -p topsched-sim \
             --test gate"
        )
    })
}

/// The regression suite, with `policy` set over the policy of every
/// scenario of it.
fn regression(catalog: &Catalog, policy: Option<&Value>) -> Suite {
    let mut suite = Suite::regression(catalog);
    if let Some(fields) = policy {
        for entry in &mut suite.entries {
            entry.overrides.policy_overrides = fields.as_object().cloned();
        }
    }
    suite
}

/// The regression suite on the code as it is, run once for all the
/// tests here.
fn clean() -> &'static SuiteResult {
    static CLEAN: OnceLock<SuiteResult> = OnceLock::new();
    CLEAN.get_or_init(|| {
        let catalog = Catalog::builtin();
        run_suite(&regression(&catalog, None), &catalog, threads(), None).unwrap()
    })
}

#[test]
fn the_regression_suite_passes_the_gate_against_the_committed_baseline() {
    let _alone = alone();
    let result = clean();
    let baseline = committed();
    let report = Gate::default().check(result, &baseline);
    println!("{}", report.to_markdown());
    println!(
        "regression: {} entries, {} runs in {:.1} s; {} regressions, {} improvements, {} \
         unchanged, {} stale, {} missing, {} violations",
        result.entries.len(),
        result.results.len(),
        result.perf.wall_ms as f64 / 1_000.0,
        report.regressions.len(),
        report.improvements.len(),
        report.unchanged.len(),
        report.stale.len(),
        report.missing.len(),
        report.violations,
    );
    assert_eq!(report.violations, 0);
    assert_eq!(
        report.stale,
        Vec::<String>::new(),
        "the committed baseline is stale"
    );
    assert!(report.regressions.is_empty(), "{}", report.to_markdown());
    assert!(report.passed);
    // Every scenario tagged for regression is in it, ten seeds each,
    // and held to the default specs.
    let catalog = Catalog::builtin();
    let tagged: Vec<&str> = catalog
        .list(Some(Tag::Regression))
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    let ran: Vec<&str> = result.entries.iter().map(|e| e.scenario.as_str()).collect();
    assert_eq!(ran, tagged);
    assert!(result.entries.iter().all(|entry| entry.runs.len() == 10));
    assert_eq!(
        baseline
            .entries
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        tagged
    );
    assert!(report.unchanged.len() + report.improvements.len() >= 5 * 8);
    // The Markdown is what a pull request would be shown.
    let markdown = report.to_markdown();
    assert!(markdown.starts_with("## Regression gate: regression — ✅ passed"));
    assert!(
        markdown.contains("| Entry | Metric | Baseline | Current | Change | Tolerance | Verdict |")
    );
}

#[test]
fn every_planted_regression_is_caught_with_the_metric_it_moves() {
    let _alone = alone();
    let catalog = Catalog::builtin();
    let baseline = committed();
    // The gate passes without them: what follows is the plants' doing.
    assert!(Gate::default().check(clean(), &baseline).passed);

    // What is planted, by which field of the policy, and the metric it
    // is expected to move on which scenario.
    let plants: [(&str, Value, &str, &str); 3] = [
        (
            "the weight of hops at nothing",
            json!({ "weight_scale_bp": { "hops": 0 } }),
            "nvl72-steady",
            "mean_hops_milli",
        ),
        (
            "the weight of fragmentation at nothing",
            json!({ "weight_scale_bp": { "fragmentation": 0 } }),
            "hgx-busy",
            "fragmentation_bp_8",
        ),
        (
            "reservations off",
            json!({ "reservations_enabled": false }),
            "hgx-busy",
            "wait_p99_ms",
        ),
    ];
    let mut caught = 0;
    for (what, policy, scenario, metric) in &plants {
        let suite = regression(&catalog, Some(policy));
        // Nothing but the policy differs: the same scenarios, the same
        // seeds, the same horizon.
        for (planted, plain) in suite
            .entries
            .iter()
            .zip(&regression(&catalog, None).entries)
        {
            assert_eq!(
                (&planted.scenario, &planted.seeds),
                (&plain.scenario, &plain.seeds)
            );
            assert_eq!(planted.overrides.horizon_ms, plain.overrides.horizon_ms);
        }
        let result = run_suite(&suite, &catalog, threads(), None).unwrap();
        assert_eq!(result.violations(), 0, "{what}");

        // Another policy is another experiment: the gate says so, and
        // fails for that alone.
        let strict = Gate::default().check(&result, &baseline);
        assert!(!strict.passed, "{what}");
        assert!(
            strict.stale.iter().any(|why| why.contains("the policy is")),
            "{what}: {:?}",
            strict.stale
        );
        // Told to compare all the same, it fails for what the plant
        // did: the metric is among the regressions.
        let report = Gate::default().allow_stale(true).check(&result, &baseline);
        let moved: Vec<String> = report
            .regressions
            .iter()
            .map(|change| {
                format!(
                    "{} {} {} -> {}",
                    change.entry, change.metric, change.baseline, change.current
                )
            })
            .collect();
        println!(
            "planted: {what}: gate {}; regressions: {moved:?}",
            if report.passed { "passed" } else { "failed" }
        );
        assert!(
            !report.passed,
            "{what}: the gate passed\n{}",
            report.to_markdown()
        );
        let expected = report.regressions.iter().find(|change| {
            change.entry == *scenario
                && (change.metric == *metric || change.metric.starts_with(&format!("{metric}.")))
        });
        let Some(change) = expected else {
            panic!(
                "{what}: {metric} of {scenario} is not among the regressions\n{}",
                report.to_markdown()
            );
        };
        // Worse than the baseline by more than its tolerance, in the
        // direction that is worse: all of these are better lower.
        assert!(
            change.current - change.baseline > change.allowance,
            "{change:?}"
        );
        assert!(report.to_markdown().contains("❌ regression"));
        caught += 1;
    }
    println!(
        "planted regressions caught, each with the metric it moves: {caught} of {}",
        plants.len()
    );
    assert_eq!(caught, plants.len());
}

/// A directory with the regression suite's scenarios, each as it is
/// bundled but for a word more in its description.
fn edited_scenarios(names: &[&str]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("regression-gate-edited");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for bundled in &BUNDLED {
        let name = bundled.file.trim_end_matches(".yaml");
        if !names.contains(&name) {
            continue;
        }
        assert!(bundled.text.contains("description: >-\n"), "{name}");
        let edited = bundled
            .text
            .replacen("description: >-\n", "description: >-\n  Edited.\n", 1);
        std::fs::write(dir.join(bundled.file), edited).unwrap();
    }
    dir
}

#[test]
fn a_run_of_changed_scenarios_is_stale_and_fails_unless_that_is_allowed() {
    let _alone = alone();
    let builtin = Catalog::builtin();
    let baseline = committed();
    let suite = regression(&builtin, None);
    let names: Vec<&str> = suite.entries.iter().map(|e| e.scenario.as_str()).collect();
    // The same scenarios, with a word more in their descriptions:
    // nothing that happens in a run changes, and every fingerprint
    // does.
    let edited = Catalog::from_dir(edited_scenarios(&names)).unwrap();
    assert_eq!(edited.len(), names.len());
    for name in &names {
        let (was, is) = (
            builtin.load(name, &Overrides::default()).unwrap(),
            edited.load(name, &Overrides::default()).unwrap(),
        );
        assert_ne!(is.fingerprint(), was.fingerprint(), "{name}");
        assert_eq!(
            is.description,
            format!("Edited. {}", was.description),
            "{name}"
        );
        assert_eq!(is.workloads, was.workloads, "{name}");
    }
    let result = run_suite(&suite, &edited, threads(), None).unwrap();

    // Stale, entry by entry, and for that the gate fails — though no
    // metric moved.
    let report = Gate::default().check(&result, &baseline);
    println!("{}", report.to_markdown());
    assert!(!report.passed);
    assert_eq!(report.stale.len(), names.len(), "{:?}", report.stale);
    for name in &names {
        assert!(
            report
                .stale
                .iter()
                .any(|why| why.starts_with(&format!("entry {name} has fingerprint"))),
            "{name}: {:?}",
            report.stale
        );
    }
    assert!(report.regressions.is_empty() && report.improvements.is_empty());
    assert_eq!(report.violations, 0);
    assert!(report
        .to_markdown()
        .contains("**Stale baseline** (this fails"));
    // The runs are those of the scenarios as they are bundled: the
    // same metrics, to the last digit.
    for (edited, plain) in result.entries.iter().zip(&clean().entries) {
        assert_eq!(edited.metrics, plain.metrics, "{}", edited.scenario);
        assert_ne!(edited.fingerprint(), plain.fingerprint());
    }

    // Allowed, it passes, and still says that it is stale.
    let allowed = Gate::default().allow_stale(true).check(&result, &baseline);
    assert!(allowed.passed);
    assert_eq!(allowed.stale, report.stale);
    assert!(allowed
        .to_markdown()
        .contains("(allowed, and compared all the same)"));
    println!(
        "a run of {} edited scenarios: stale in {} entries; the gate fails, and passes when \
         told to allow it",
        names.len(),
        report.stale.len()
    );
}
