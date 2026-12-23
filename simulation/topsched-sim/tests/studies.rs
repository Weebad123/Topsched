//! The studies, measured.
//!
//! * **The search is right.** With a made-up evaluator in place of the
//!   simulations — a threshold drawn at random, and loads pass up to
//!   it — `max_load` brackets the threshold within the resolution in
//!   every one of a thousand cases, never evaluates more points than
//!   its bound, and never makes a threshold up where an end of the
//!   range decides.
//! * **A real study holds.** On the bundled `nvl72-mixed` scenario the
//!   highest passing and the lowest failing load, run again, pass and
//!   fail as the study says.
//! * **The same on any number of threads.** A sweep's and a capacity
//!   study's reports are byte for byte the same on one thread, on four
//!   and on eight.
//! * **Cost.** The reference grid — four loads by four policies, five
//!   seeds, six hours of `nvl72-mixed` a run — is swept in under
//!   twenty minutes on eight threads, in an optimised build:
//!
//! ```text
//! cargo test --release -p topsched-sim --test studies -- --nocapture
//! ```
//!
//! An unoptimised build sweeps the same grid with one seed for half an
//! hour a run, and holds it to no time.
//!
//! The tests that run simulations take turns, so that the one that is
//! timed has the machine to itself.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde_json::Value;

use topsched_sim::capacity::{
    evaluate, failure_headroom, max_load, max_load_with, min_cluster, non_monotone_pairs, Outcome,
    Search, SloVerdict, StudyKind, DEFAULT_MAX_ITERS, DEFAULT_PROBES, DEFAULT_RESOLUTION_BP,
};
use topsched_sim::prelude::*;
use topsched_sim::simulator::compare::study_metrics_of;
use topsched_sim::simulator::world::offered_load;
use topsched_sim::sweep::{AxisKind, DEFAULT_MAX_CELLS};
use topsched_testkit::invariants::canonical_json;

#[path = "../benches/support/reference_grid.rs"]
mod reference_grid;

const MINUTE_MS: u64 = 60 * 1_000;
const HOUR_MS: u64 = 60 * MINUTE_MS;

/// Held by a test while it runs simulations.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `nvl72-mixed`, for an hour.
fn nvl72(horizon_ms: u64) -> Scenario {
    let overrides = Overrides {
        horizon_ms: Some(horizon_ms),
        ..Overrides::default()
    };
    Catalog::builtin().load("nvl72-mixed", &overrides).unwrap()
}

fn seeds(count: u64) -> Vec<Seed> {
    (1..=count).map(Seed::new).collect()
}

// ---------------------------------------------------------------------
// The search, with a made-up evaluator
// ---------------------------------------------------------------------

fn verdict(passed: bool) -> SloVerdict {
    SloVerdict {
        passed,
        ..SloVerdict::default()
    }
}

/// ⌈log₂ n⌉, 0 for 1 and below.
fn log2_ceil(n: u64) -> u32 {
    n.max(1).next_power_of_two().trailing_zeros()
}

#[test]
fn max_load_brackets_a_random_threshold_within_the_resolution_and_the_bound() {
    let mut rng = Rng::new(Seed::new(0x5eed_ca9a));
    let (mut bracketed, mut exact, mut infeasible, mut satisfied) = (0, 0, 0, 0);
    let mut most_evaluations = 0;
    const CASES: u32 = 1_000;
    for case in 0..CASES {
        let lo = rng.range_inclusive_u32(1, 50_000);
        let range = rng.range_inclusive_u32(1, 2_000_000);
        let hi = lo + range;
        // A resolution the default twelve midpoints can reach: the
        // range halves twelve times.
        let least = u64::from(range).div_ceil(1 << DEFAULT_MAX_ITERS) as u32;
        let resolution = rng.range_inclusive_u32(least.max(1), least.max(1) + 5_000);
        let search = Search {
            resolution_bp: resolution,
            ..Search::new(lo, hi)
        };
        assert_eq!(
            (search.max_iters, search.probes),
            (DEFAULT_MAX_ITERS, DEFAULT_PROBES)
        );
        // The threshold: the highest load that passes. One case in ten
        // it is below the range, one in ten at or above its end.
        let threshold = match case % 10 {
            0 => rng.range_inclusive_u32(0, lo - 1),
            1 => rng.range_inclusive_u32(hi, hi + 1_000),
            _ => rng.range_inclusive_u32(lo, hi - 1),
        };
        let mut asked: Vec<u32> = Vec::new();
        let found = max_load_with(&search, |load| {
            asked.push(load);
            Ok(verdict(load <= threshold))
        })
        .unwrap();

        // Never more points than the bound, and none twice.
        let evaluations = asked.len() as u32;
        most_evaluations = most_evaluations.max(evaluations);
        assert!(
            evaluations <= search.max_evaluations(),
            "case {case}: {evaluations} evaluations"
        );
        let distinct: BTreeSet<u32> = asked.iter().copied().collect();
        assert_eq!(distinct.len(), asked.len(), "case {case}: {asked:?}");
        assert!(asked.iter().all(|load| (lo..=hi).contains(load)));
        // Every evaluation is recorded, in order, with its verdict.
        assert_eq!(found.evaluations.len(), asked.len());
        for (evaluation, load) in found.evaluations.iter().zip(&asked) {
            assert_eq!(evaluation.value, u64::from(*load));
            assert_eq!(evaluation.verdict.passed, *load <= threshold);
        }
        // A threshold is monotone: nothing says otherwise.
        assert!(non_monotone_pairs(&found.evaluations).is_empty());

        match found.outcome {
            Outcome::Bracketed {
                highest_passing,
                lowest_failing,
                resolved,
            } => {
                bracketed += 1;
                let (passing, failing) = (highest_passing as u32, lowest_failing as u32);
                // The threshold is between the two, which are within
                // the resolution of each other, and both were run.
                let within = failing - passing <= resolution;
                let around = passing <= threshold && threshold < failing;
                assert!(around, "case {case}: {passing} <= {threshold} < {failing}");
                assert!(
                    within && resolved,
                    "case {case}: {passing}..{failing} > {resolution}"
                );
                assert!(asked.contains(&passing) && asked.contains(&failing));
                exact += u32::from(within && around);
                // No more midpoints than halving the range takes.
                let halvings = log2_ceil(u64::from(range).div_ceil(u64::from(resolution)));
                assert!(
                    evaluations <= 2 + halvings + search.probes,
                    "case {case}: {evaluations} evaluations for {halvings} halvings"
                );
            }
            // The lowest point fails: that is said, after one run.
            Outcome::InfeasibleAtLow { lo: at } => {
                infeasible += 1;
                assert!(threshold < lo, "case {case}");
                assert_eq!((at, asked.as_slice()), (u64::from(lo), &[lo][..]));
            }
            // The highest passes: that is said, after two.
            Outcome::SatisfiedAtHigh { hi: at } => {
                satisfied += 1;
                assert!(threshold >= hi, "case {case}");
                assert_eq!((at, asked.as_slice()), (u64::from(hi), &[lo, hi][..]));
            }
            other => panic!("case {case}: {other:?}"),
        }
    }
    println!(
        "max_load with a made-up evaluator: {CASES} cases; {bracketed} bracketed, {exact} of \
         them around the threshold and within the resolution; {infeasible} infeasible at the \
         low end and {satisfied} satisfied at the high end, none with a threshold made up; at \
         most {most_evaluations} evaluations, the bound being {}",
        2 + DEFAULT_MAX_ITERS + DEFAULT_PROBES
    );
    assert_eq!(bracketed + infeasible + satisfied, CASES);
    assert_eq!(exact, bracketed);
    assert_eq!((infeasible, satisfied), (CASES / 10, CASES / 10));

    // With too few midpoints for the resolution the bracket still
    // holds, and the outcome says that it is wider than asked.
    let mut unresolved = 0;
    for _ in 0..300 {
        let lo = rng.range_inclusive_u32(1, 10_000);
        let hi = lo + rng.range_inclusive_u32(2, 1_000_000);
        let search = Search {
            resolution_bp: rng.range_inclusive_u32(1, 50),
            max_iters: rng.range_inclusive_u32(0, 6),
            probes: rng.range_inclusive_u32(0, 5),
            ..Search::new(lo, hi)
        };
        let threshold = rng.range_inclusive_u32(lo, hi - 1);
        let mut asked = 0;
        let found = max_load_with(&search, |load| {
            asked += 1;
            Ok(verdict(load <= threshold))
        })
        .unwrap();
        assert!(asked <= search.max_evaluations());
        let Outcome::Bracketed {
            highest_passing,
            lowest_failing,
            resolved,
        } = found.outcome
        else {
            panic!("{:?}", found.outcome);
        };
        assert!(highest_passing <= u64::from(threshold) && u64::from(threshold) < lowest_failing);
        assert_eq!(
            resolved,
            lowest_failing - highest_passing <= u64::from(search.resolution_bp)
        );
        unresolved += u32::from(!resolved);
        assert!(non_monotone_pairs(&found.evaluations).is_empty());
    }
    assert!(unresolved > 100, "{unresolved}");
}

#[test]
fn a_search_that_meets_a_load_that_helps_says_the_threshold_is_uncertain() {
    // Loads pass up to 6 000 — but for an island that fails around
    // 3 500, and one that passes around 7 750.
    let search = Search {
        resolution_bp: 500,
        ..Search::new(1_000, 9_000)
    };
    let passes = |load: u32| match load {
        3_000..=4_000 => false,
        7_700..=7_800 => true,
        load => load <= 6_000,
    };
    let found = max_load_with(&search, |load| Ok(verdict(passes(load)))).unwrap();
    // The bisection never looks there, and brackets as if all were
    // well.
    assert_eq!(
        found.outcome,
        Outcome::Bracketed {
            highest_passing: 6_000,
            lowest_failing: 6_500,
            resolved: true
        }
    );
    // The probes do: 3 500 fails below loads that pass, and 7 750
    // passes above loads that fail.
    let pairs: Vec<(u64, u64)> = non_monotone_pairs(&found.evaluations)
        .iter()
        .map(|pair| (pair.fails_at, pair.passes_at))
        .collect();
    assert_eq!(
        pairs,
        [
            (3_500, 5_000),
            (3_500, 6_000),
            (3_500, 7_750),
            (6_500, 7_750),
            (7_000, 7_750)
        ]
    );
    // Without probes nothing is seen: bisection alone cannot see it.
    let blind = Search {
        probes: 0,
        ..search
    };
    let found = max_load_with(&blind, |load| Ok(verdict(passes(load)))).unwrap();
    assert!(non_monotone_pairs(&found.evaluations).is_empty());
    assert_eq!(found.evaluations.len(), 6);
    // An evaluator that fails is an error, and the search ends there.
    let mut asked = 0;
    let error = max_load_with(&search, |load| {
        asked += 1;
        if load == 5_000 {
            Err(SimError::Runtime("no such load".into()))
        } else {
            Ok(verdict(passes(load)))
        }
    })
    .unwrap_err();
    assert_eq!(
        (error, asked),
        (SimError::Runtime("no such load".into()), 3)
    );
}

// ---------------------------------------------------------------------
// A real study
// ---------------------------------------------------------------------

#[test]
fn the_ends_of_a_real_bracket_pass_and_fail_when_they_are_run_again() {
    let _alone = alone();
    // An hour of nvl72-mixed, from a quarter of its load to one and a
    // half times it: workloads of the normal class are to wait ten
    // minutes at the most, those still waiting at the end counted.
    let slo = Slo::default().wait_p99_ms("normal", 10 * MINUTE_MS);
    let study = CapacityStudy::new(nvl72(HOUR_MS), slo.clone(), seeds(3))
        .unwrap()
        .threads(4)
        .resolution_bp(1_250)
        .max_iters(4);
    let begun = Instant::now();
    let report = study.max_load(2_500, 15_000).unwrap();
    println!(
        "nvl72-mixed, max_load: {} evaluations of 3 seeds in {:.1} s: {}",
        report.evaluations.len(),
        begun.elapsed().as_secs_f64(),
        report.answer()
    );
    for evaluation in &report.evaluations {
        println!(
            "  load {}: {} (wait p99 of normal, with those still waiting: {:?} ms; utilisation \
             {:?} bp; {} violations)",
            evaluation.label,
            if evaluation.verdict.passed {
                "passes"
            } else {
                "fails"
            },
            evaluation
                .verdict
                .medians
                .get("wait_censored_p99_ms.normal"),
            evaluation.verdict.medians.get("utilisation_bp"),
            evaluation.verdict.measured.violations,
        );
    }
    assert_eq!(report.study, StudyKind::MaxLoad);
    assert_eq!(
        (report.scenario.as_str(), &report.seeds),
        ("nvl72-mixed", &seeds(3))
    );
    let search = report.search.unwrap();
    assert_eq!(
        (
            search.lo_bp,
            search.hi_bp,
            search.resolution_bp,
            search.max_iters,
            search.probes
        ),
        (2_500, 15_000, 1_250, 4, DEFAULT_PROBES)
    );
    assert!(report.evaluations.len() as u32 <= search.max_evaluations());

    let Outcome::Bracketed {
        highest_passing,
        lowest_failing,
        resolved,
    } = report.outcome
    else {
        panic!("no bracket: {:?}", report.outcome);
    };
    assert!(resolved && lowest_failing - highest_passing <= 1_250);
    assert!(2_500 <= highest_passing && lowest_failing <= 15_000);
    // Both ends were run, and came out as the bracket says.
    let passing = report.evaluation(highest_passing).unwrap();
    let failing = report.evaluation(lowest_failing).unwrap();
    assert!(passing.verdict.passed && passing.verdict.failing.is_empty());
    assert!(!failing.verdict.passed);
    assert_eq!(failing.verdict.failing.len(), 1);
    let failure = &failing.verdict.failing[0];
    assert_eq!(failure.metric, "wait_censored_p99_ms.normal");
    assert_eq!((failure.bound, failure.at_most), (600_000, true));
    assert!(failure.median.unwrap() > 600_000);
    assert!(passing.verdict.medians["wait_censored_p99_ms.normal"] <= 600_000);

    // Run again, each comes to the same: the same verdict, the same
    // medians, the same runs.
    for (load, evaluation) in [(highest_passing, passing), (lowest_failing, failing)] {
        let scenario = study.at_load(load as u32).unwrap();
        let again = study.evaluate(&scenario).unwrap();
        assert_eq!(again.passed, evaluation.verdict.passed, "load {load}");
        assert_eq!(again, evaluation.verdict, "load {load}");
        // And by the free function, on however many threads there are.
        let freely = evaluate(&scenario, &seeds(3), &slo).unwrap();
        assert_eq!(freely, evaluation.verdict, "load {load}");
    }
    println!(
        "nvl72-mixed: load {highest_passing} passes and load {lowest_failing} fails, and both \
         do so again when they are run again"
    );

    // Every point keeps everything that was measured at it: each
    // seed's run with its metrics, and every metric's spread.
    for evaluation in &report.evaluations {
        let measured = &evaluation.verdict.measured;
        assert_eq!(measured.runs.len(), 3);
        let ran: Vec<Seed> = measured.runs.iter().map(|run| run.seed).collect();
        assert_eq!(ran, seeds(3));
        assert!(measured.metrics.len() >= 12, "{}", measured.metrics.len());
        for (name, spread) in &measured.metrics {
            assert_eq!(evaluation.verdict.medians[name], spread.median);
            // The median of three is the one in the middle.
            let mut values: Vec<i64> = measured
                .runs
                .iter()
                .filter_map(|run| run.metrics.get(name).copied())
                .collect();
            values.sort_unstable();
            assert_eq!(spread.median, values[(values.len() - 1) / 2], "{name}");
        }
        // The metrics are those of a plain run of the point.
        let mut scenario = study.at_load(evaluation.value as u32).unwrap();
        scenario.seed = Seed::new(2);
        if evaluation.value == highest_passing {
            let result = Runner::new(scenario).unwrap().run().unwrap();
            assert_eq!(measured.runs[1].metrics, study_metrics_of(&result));
            assert_eq!(measured.runs[1].event_count, result.event_count);
        }
    }
    // Whether more load ever helped is said, and is what the points
    // say.
    let pairs = non_monotone_pairs(&report.evaluations);
    assert_eq!(report.non_monotone, !pairs.is_empty());
    assert_eq!(report.non_monotone_points, pairs);

    // The report, written.
    let markdown = report.to_markdown();
    assert!(markdown.starts_with("# Capacity study: the highest load of nvl72-mixed\n"));
    assert!(markdown.contains(
        "Seeds: 0x0000000000000001, 0x0000000000000002, 0x0000000000000003. Every point was \
         run with each of these 3 seeds, and passes if the medians across the seeds"
    ));
    assert!(markdown.contains("- `wait_censored_p99_ms.normal` at most 600.000 s"));
    assert!(markdown.contains("- violations of invariants: 0 (fixed)"));
    assert!(markdown.contains(&format!(
        "The service level is met at {highest_passing} and not at {lowest_failing}"
    )));
    assert!(markdown.contains("| # | load scale (bp) | Verdict |"));
    assert_eq!(
        markdown.matches("✅ passes").count() + markdown.matches("❌ fails").count(),
        report.evaluations.len()
    );
    assert_eq!(markdown.contains("**Not monotone"), report.non_monotone);
    let json = report.to_json();
    let value: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(canonical_json(&value), json.trim_end());
    assert_eq!(
        value.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["deterministic", "perf"]
    );
    let deterministic = &value["deterministic"];
    assert_eq!(deterministic["study"], "max_load");
    assert_eq!(deterministic["max_violations"], 0);
    assert_eq!(
        deterministic["outcome"]["bracketed"]["highest_passing"],
        highest_passing
    );
    assert_eq!(
        deterministic["evaluations"].as_array().unwrap().len(),
        report.evaluations.len()
    );
    assert!(
        deterministic["evaluations"][0]["verdict"]["measured"]["runs"][0]["metrics"]
            .as_object()
            .is_some_and(|metrics| metrics.len() >= 12)
    );
}

#[test]
fn the_ends_of_a_range_are_reported_and_no_threshold_is_made_up() {
    let _alone = alone();
    let base = nvl72(HOUR_MS);
    // A level nothing meets: infeasible at the low end, after one
    // point.
    let never = Slo::default().min_goodput_bp(10_001);
    let report = max_load(&base, &never, &seeds(2), 2_500, 5_000, None, None).unwrap();
    assert_eq!(report.outcome, Outcome::InfeasibleAtLow { lo: 2_500 });
    assert_eq!(report.evaluations.len(), 1);
    assert_eq!(
        report.evaluations[0].verdict.failing[0].metric,
        "goodput_bp"
    );
    let search = report.search.unwrap();
    assert_eq!(
        (search.resolution_bp, search.max_iters),
        (DEFAULT_RESOLUTION_BP, DEFAULT_MAX_ITERS)
    );
    assert!(report
        .to_markdown()
        .contains("**Infeasible: the service level is not met even at the lowest point, 2500"));
    assert!(!report.non_monotone);
    // A level everything meets: satisfied at the high end, after two.
    let always = Slo::default();
    let report = max_load(&base, &always, &seeds(2), 2_500, 5_000, Some(100), Some(3)).unwrap();
    assert_eq!(report.outcome, Outcome::SatisfiedAtHigh { hi: 5_000 });
    assert_eq!(report.evaluations.len(), 2);
    assert!(report
        .to_markdown()
        .contains("the threshold, if there is one, is above the range. None is given."));
    assert_eq!(report.to_json().matches("\"bracketed\"").count(), 0);

    // What cannot be studied says why.
    let error = CapacityStudy::new(base.clone(), always.clone(), Vec::new()).unwrap_err();
    assert_eq!(error.path(), Some("seeds"));
    let error = CapacityStudy::new(
        base.clone(),
        always.clone(),
        vec![Seed::new(1), Seed::new(1)],
    )
    .unwrap_err();
    assert_eq!(error.path(), Some("seeds"));
    let study = CapacityStudy::new(base.clone(), always.clone(), seeds(1)).unwrap();
    assert_eq!(
        study.max_load(5_000, 5_000).unwrap_err().path(),
        Some("hi_bp")
    );
    assert_eq!(study.max_load(0, 5_000).unwrap_err().path(), Some("lo_bp"));
    assert_eq!(
        study
            .clone()
            .resolution_bp(0)
            .max_load(1, 2)
            .unwrap_err()
            .path(),
        Some("resolution_bp")
    );
    assert_eq!(
        study.min_cluster(Vec::new()).unwrap_err().path(),
        Some("presets")
    );
    let error = study
        .min_cluster(vec![ClusterPreset::Nvl72Su, ClusterPreset::HgxSu])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("not in the order of their sizes"),
        "{error}"
    );
    assert_eq!(
        study.failure_headroom(Vec::new()).unwrap_err().path(),
        Some("multipliers")
    );
    assert_eq!(
        evaluate(&base, &[], &always).unwrap_err().path(),
        Some("seeds")
    );
}

// ---------------------------------------------------------------------
// The other studies, and the same on any number of threads
// ---------------------------------------------------------------------

#[test]
fn capacity_reports_are_the_same_on_one_four_and_eight_threads() {
    let _alone = alone();
    let base = {
        let mut base = nvl72(HOUR_MS);
        base.scale_load(5_000).unwrap();
        base
    };
    let slo = Slo::default()
        .wait_p99_ms("normal", 10 * MINUTE_MS)
        .wait_p99_ms("high", 10 * MINUTE_MS);
    let study = |threads: usize| {
        CapacityStudy::new(base.clone(), slo.clone(), seeds(3))
            .unwrap()
            .threads(threads)
            .resolution_bp(2_500)
            .max_iters(2)
            .probes(1)
    };
    let clusters = vec![
        ClusterPreset::HgxSu,
        ClusterPreset::Nvl72Su,
        ClusterPreset::Nvl72Two,
    ];
    let multipliers = vec![5_000_000, 10_000, 0, 500_000];
    let run = |threads: usize| {
        let study = study(threads);
        [
            study.max_load(5_000, 30_000).unwrap(),
            study.min_cluster(clusters.clone()).unwrap(),
            study.failure_headroom(multipliers.clone()).unwrap(),
        ]
    };
    let one = run(1);
    let four = run(4);
    let eight = run(8);
    for (index, report) in one.iter().enumerate() {
        let reference = report.deterministic_json();
        assert_eq!(
            four[index].deterministic_json(),
            reference,
            "{:?}",
            report.study
        );
        assert_eq!(
            eight[index].deterministic_json(),
            reference,
            "{:?}",
            report.study
        );
        assert_eq!(four[index].evaluations, report.evaluations);
        // The Markdown differs in nothing but its last line, the time.
        let body = |report: &CapacityReport| {
            report
                .to_markdown()
                .rsplit_once("\nTook ")
                .unwrap()
                .0
                .to_owned()
        };
        assert_eq!(body(&eight[index]), body(report));
        assert_eq!(
            (report.threads, four[index].threads, eight[index].threads),
            (1, 3, 3)
        );
        println!(
            "{:?}: {} evaluations, {} bytes, the same on 1, 4 and 8 threads: {}",
            report.study,
            report.evaluations.len(),
            reference.len(),
            report.answer()
        );
    }

    // The smallest cluster: the list is walked up to the first that
    // passes, and every one tried is in the report.
    let [_, smallest, headroom] = &one;
    assert_eq!(smallest.study, StudyKind::MinCluster);
    let tried: Vec<&str> = smallest
        .evaluations
        .iter()
        .map(|e| e.label.as_str())
        .collect();
    assert_eq!(tried, ["hgx-su", "nvl72-su", "nvl72-two"][..tried.len()]);
    let sizes: Vec<u64> = smallest.evaluations.iter().map(|e| e.value).collect();
    assert_eq!(sizes, [256, 576, 1_152][..sizes.len()]);
    let (last, before) = smallest.evaluations.split_last().unwrap();
    assert!(before.iter().all(|evaluation| !evaluation.verdict.passed));
    match &smallest.outcome {
        Outcome::FirstPassing { value, label } => {
            assert!(last.verdict.passed);
            assert_eq!((*value, label), (last.value, &last.label));
        }
        Outcome::NonePasses => {
            assert!(!last.verdict.passed);
            assert_eq!(smallest.evaluations.len(), 3);
        }
        other => panic!("{other:?}"),
    }
    assert!(!smallest.non_monotone && smallest.search.is_none());
    assert!(smallest.to_markdown().contains("| # | cluster | Verdict |"));
    // The same by the free function.
    let freely = min_cluster(&base, &slo, &seeds(3), clusters).unwrap();
    assert_eq!(freely.deterministic_json(), smallest.deterministic_json());

    // The headroom for faults: every multiplier is run, lowest first,
    // and the largest that passes is the answer.
    assert_eq!(headroom.study, StudyKind::FailureHeadroom);
    let ran: Vec<u64> = headroom.evaluations.iter().map(|e| e.value).collect();
    assert_eq!(ran, [0, 10_000, 500_000, 5_000_000]);
    let largest = headroom
        .evaluations
        .iter()
        .filter(|evaluation| evaluation.verdict.passed)
        .map(|evaluation| evaluation.value)
        .max();
    assert_eq!(
        headroom.outcome,
        largest.map_or(Outcome::NonePasses, |value| Outcome::LargestPassing {
            value
        })
    );
    let pairs = non_monotone_pairs(&headroom.evaluations);
    assert_eq!(headroom.non_monotone, !pairs.is_empty());
    assert_eq!(headroom.non_monotone_points, pairs);
    // Without faults there are none; at five hundred times the rate
    // there are.
    let faults = |evaluation: &topsched_sim::capacity::Evaluation| {
        let mut scenario = base.clone();
        Overrides {
            fault_multiplier_bp: Some(evaluation.value as u32),
            ..Overrides::default()
        }
        .apply(&mut scenario)
        .unwrap();
        scenario.seed = Seed::new(1);
        Runner::new(scenario).unwrap().world().plan().len()
    };
    assert_eq!(faults(&headroom.evaluations[0]), 0);
    assert!(faults(&headroom.evaluations[3]) > 10);
    let freely = failure_headroom(&base, &slo, &seeds(3), multipliers).unwrap();
    assert_eq!(freely.deterministic_json(), headroom.deterministic_json());
}

#[test]
fn a_sweep_is_the_same_on_one_four_and_eight_threads_and_is_what_its_runs_say() {
    let _alone = alone();
    let grid = Grid::new(
        nvl72(HOUR_MS),
        vec![
            Axis::LoadScaleBp(vec![2_500, 10_000, 20_000]),
            Axis::Policy(vec![
                ("default".into(), PolicySource::Default),
                (
                    "no-backfill".into(),
                    PolicySource::Toml("backfill_enabled = false".into()),
                ),
            ]),
        ],
        seeds(3),
    );
    let one = Sweep::run(&grid, 1).unwrap();
    let four = Sweep::run(&grid, 4).unwrap();
    let eight = Sweep::run(&grid, 8).unwrap();
    let reference = one.deterministic_json();
    assert_eq!(four.deterministic_json(), reference);
    assert_eq!(eight.deterministic_json(), reference);
    assert_eq!(four.to_csv(), one.to_csv());
    assert_eq!(eight.to_csv(), one.to_csv());
    let body = |report: &SweepReport| {
        report
            .to_markdown()
            .rsplit_once("\nTook ")
            .unwrap()
            .0
            .to_owned()
    };
    assert_eq!(body(&four), body(&one));
    assert_eq!(body(&eight), body(&one));
    assert_eq!((one.threads, four.threads, eight.threads), (1, 4, 8));
    assert_eq!(four.cells, one.cells);
    println!(
        "sweep: {} cells x {} seeds, {} bytes of JSON and {} of CSV, the same on 1, 4 and 8 \
         threads; {} violations",
        one.cells.len(),
        one.seeds.len(),
        reference.len(),
        one.to_csv().len(),
        one.violations()
    );
    let report = one;

    // -- The cells, in their nested order -----------------------------
    assert_eq!(report.scenario, "nvl72-mixed");
    assert_eq!(
        report.axes,
        [
            (
                AxisKind::LoadScaleBp,
                vec!["2500".to_owned(), "10000".to_owned(), "20000".to_owned()]
            ),
            (
                AxisKind::Policy,
                vec!["default".to_owned(), "no-backfill".to_owned()]
            ),
        ]
    );
    let labels: Vec<String> = report.cells.iter().map(|cell| cell.label()).collect();
    assert_eq!(
        labels,
        [
            "load_scale_bp=2500, policy=default",
            "load_scale_bp=2500, policy=no-backfill",
            "load_scale_bp=10000, policy=default",
            "load_scale_bp=10000, policy=no-backfill",
            "load_scale_bp=20000, policy=default",
            "load_scale_bp=20000, policy=no-backfill",
        ]
    );
    assert_eq!(report.violations(), 0);

    // -- Common random numbers ----------------------------------------
    // Every cell ran with the same seeds; with one seed, the cells of
    // one load were offered the same whatever their policy, and more
    // load is more offered.
    let cells = grid.cells().unwrap();
    for (cell, made) in report.cells.iter().zip(&cells) {
        assert_eq!(cell.index, made.index);
        assert_eq!(cell.coordinates, made.coordinates);
        let ran: Vec<Seed> = cell.measured.runs.iter().map(|run| run.seed).collect();
        assert_eq!(ran, seeds(3));
        // The offered load is that of each run's own arrivals, worked
        // out from the scenario alone.
        for (seed, offered) in seeds(3).into_iter().zip(&cell.offered) {
            let mut scenario = made.scenario.clone();
            scenario.seed = seed;
            assert_eq!(*offered, offered_load(&scenario).unwrap());
            assert_eq!(offered.gpus, 1_152);
        }
        let mut each: Vec<u32> = cell.offered.iter().map(|o| o.offered_bp()).collect();
        each.sort_unstable();
        assert_eq!(cell.offered_bp, each[1], "the median of three");
    }
    for load in 0..3 {
        let (default, no_backfill) = (&report.cells[2 * load], &report.cells[2 * load + 1]);
        assert_eq!(default.offered, no_backfill.offered);
        // The policies are what differs.
        assert_ne!(
            default.measured.runs[0].policy_fingerprint,
            no_backfill.measured.runs[0].policy_fingerprint
        );
        assert_ne!(
            default.measured.runs[0].scenario_fingerprint,
            no_backfill.measured.runs[0].scenario_fingerprint
        );
    }
    assert!(report.cells[0].offered_bp < report.cells[2].offered_bp);
    assert!(report.cells[2].offered_bp < report.cells[4].offered_bp);
    // At four times the rate about four times as many arrive.
    let arrivals = |cell: usize| report.cells[cell].offered[0].arrivals;
    assert!(arrivals(2) > 3 * arrivals(0) && arrivals(2) < 5 * arrivals(0));

    // -- What a cell says is what its runs say ------------------------
    let cell = &report.cells[3];
    let mut scenario = cells[3].scenario.clone();
    scenario.seed = Seed::new(3);
    let result = Runner::new(scenario).unwrap().run().unwrap();
    assert_eq!(cell.measured.runs[2].metrics, study_metrics_of(&result));
    assert_eq!(
        cell.measured.runs[2].violations,
        result.violations.len() as u64
    );
    for (name, spread) in &cell.measured.metrics {
        let mut values: Vec<i64> = cell
            .measured
            .runs
            .iter()
            .filter_map(|run| run.metrics.get(name).copied())
            .collect();
        values.sort_unstable();
        let n = values.len();
        assert_eq!(spread.count as usize, n);
        assert_eq!(
            (spread.p10, spread.median, spread.p90),
            (values[0], values[(n - 1) / 2], values[n - 1]),
            "{name}"
        );
    }
    // Utilisation never exceeds what there is; offered load may.
    for cell in &report.cells {
        assert!(cell.measured.median("utilisation_bp").unwrap() <= 10_000);
    }
    assert!(
        report.cells[4].offered_bp
            > report.cells[4].measured.median("utilisation_bp").unwrap() as u32
    );

    // -- CSV -----------------------------------------------------------
    let csv = report.to_csv();
    let (runs, medians) = csv.split_once("\n\n").unwrap();
    assert_eq!(report.runs_csv().trim_end(), runs);
    assert_eq!(report.medians_csv(), medians);
    let rows: Vec<Vec<&str>> = runs.lines().map(|line| line.split(',').collect()).collect();
    assert_eq!(rows.len(), 1 + 6 * 3);
    let metrics = report.metric_names();
    assert_eq!(
        rows[0][..6],
        [
            "cell",
            "load_scale_bp",
            "policy",
            "seed",
            "offered_bp",
            "violations"
        ]
    );
    assert_eq!(rows[0][6..], metrics[..]);
    assert!(rows.iter().all(|row| row.len() == 6 + metrics.len()));
    // The row of cell 3 and seed 3.
    let row = &rows[1 + 3 * 3 + 2];
    assert_eq!(
        row[..6],
        [
            "3",
            "10000",
            "no-backfill",
            "0x0000000000000003",
            &report.cells[3].offered[2].offered_bp().to_string(),
            "0"
        ]
    );
    for (name, field) in metrics.iter().zip(&row[6..]) {
        let value = report.cells[3].measured.runs[2].metrics.get(*name);
        assert_eq!(
            *field,
            value.map_or(String::new(), ToString::to_string),
            "{name}"
        );
    }
    let rows: Vec<Vec<&str>> = medians
        .lines()
        .map(|line| line.split(',').collect())
        .collect();
    assert_eq!(rows.len(), 1 + 6);
    assert_eq!(
        rows[0][..6],
        [
            "cell",
            "load_scale_bp",
            "policy",
            "offered_bp",
            "violations",
            "runs"
        ]
    );
    assert_eq!(rows[0].len(), 6 + 3 * metrics.len());
    let at = rows[0]
        .iter()
        .position(|name| *name == "utilisation_bp_median")
        .unwrap();
    assert_eq!(
        rows[0][at + 1..at + 3],
        ["utilisation_bp_p10", "utilisation_bp_p90"]
    );
    for (row, cell) in rows[1..].iter().zip(&report.cells) {
        let spread = cell.measured.metrics["utilisation_bp"];
        assert_eq!(row[3], cell.offered_bp.to_string());
        assert_eq!(row[5], "3");
        assert_eq!(
            row[at..at + 3],
            [
                spread.median.to_string(),
                spread.p10.to_string(),
                spread.p90.to_string()
            ]
        );
    }

    // -- Curves --------------------------------------------------------
    // Against offered load: one line a policy, three points each, by
    // x.
    let curves = report.curves(XAxis::OfferedBp, "utilisation_bp").unwrap();
    let lines: Vec<&str> = curves.iter().map(|curve| curve.label.as_str()).collect();
    assert_eq!(lines, ["policy=default", "policy=no-backfill"]);
    for (line, curve) in curves.iter().enumerate() {
        assert_eq!(curve.points.len(), 3);
        assert!(curve.points.windows(2).all(|pair| pair[0].x < pair[1].x));
        for (place, point) in curve.points.iter().enumerate() {
            let cell = &report.cells[2 * place + line];
            assert_eq!(point.cell, cell.index);
            assert_eq!(point.x, u64::from(cell.offered_bp));
            let spread = cell.measured.metrics["utilisation_bp"];
            assert_eq!(
                (point.median, point.p10, point.p90),
                (spread.median, spread.p10, spread.p90)
            );
        }
        // More is used where more is offered.
        assert!(curve.points[0].median < curve.points[2].median);
    }
    // Against the load scale itself.
    let by_scale = report
        .curves(
            XAxis::Axis(AxisKind::LoadScaleBp),
            "wait_censored_p99_ms.normal",
        )
        .unwrap();
    assert_eq!(by_scale.len(), 2);
    let xs: Vec<u64> = by_scale[0].points.iter().map(|point| point.x).collect();
    assert_eq!(xs, [2_500, 10_000, 20_000]);
    // What cannot be drawn says why.
    for (x, metric, path) in [
        (XAxis::Axis(AxisKind::Policy), "utilisation_bp", "x_axis"),
        (XAxis::Axis(AxisKind::Cluster), "utilisation_bp", "x_axis"),
        (XAxis::OfferedBp, "no_such_metric", "metric"),
    ] {
        assert_eq!(report.curves(x, metric).unwrap_err().path(), Some(path));
    }
    assert!(report
        .cell(&["10000", "no-backfill"])
        .is_some_and(|cell| cell.index == 3));
    assert!(report.cell(&["10000"]).is_none());

    // -- Markdown and JSON ---------------------------------------------
    let markdown = report.to_markdown();
    assert!(markdown.starts_with(
        "# Sweep: nvl72-mixed\n\n6 cells, 3 seeds, 18 runs, 0 invariant violations.\n"
    ));
    assert!(markdown
        .contains("- `load_scale_bp`: 2500, 10000, 20000\n- `policy`: default, no-backfill\n"));
    assert!(markdown.contains("## Offered load and utilisation"));
    assert!(markdown.contains("| Cell | `load_scale_bp` | `policy` | Offered load | Utilisation | p10 – p90 | Violations |"));
    for name in &metrics {
        if *name != "utilisation_bp" {
            assert!(markdown.contains(&format!("## `{name}`")), "{name}");
        }
    }
    let json = report.to_json();
    let value: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(canonical_json(&value), json.trim_end());
    assert_eq!(canonical_json(&value["deterministic"]), reference);
    assert_eq!(value["deterministic"]["cells"].as_array().unwrap().len(), 6);
    assert_eq!(value["perf"]["threads"], 1);
}

#[test]
fn a_grid_is_the_product_of_its_axes_and_says_what_is_wrong_with_it() {
    let base = nvl72(HOUR_MS);
    // Every axis, each setting what it says.
    let grid = Grid::new(
        base.clone(),
        vec![
            Axis::Cluster(vec![ClusterPreset::HgxSu, ClusterPreset::Nvl72Two]),
            Axis::BackgroundBp(vec![0, 4_000]),
            Axis::FaultMultiplierBp(vec![10_000, 30_000]),
            Axis::CycleIntervalMs(vec![500, 30_000]),
            Axis::LoadScaleBp(vec![5_000, 20_000]),
            Axis::Policy(vec![
                ("a".into(), PolicySource::Default),
                ("b".into(), PolicySource::Toml("tie_shuffle = true".into())),
            ]),
        ],
        seeds(1),
    );
    assert_eq!(grid.max_cells, DEFAULT_MAX_CELLS);
    assert_eq!(grid.cell_count(), 64);
    let cells = grid.cells().unwrap();
    assert_eq!(cells.len(), 64);
    // The first axis is the outermost, the last the innermost.
    let values = |cell: usize| -> Vec<&str> {
        cells[cell]
            .coordinates
            .iter()
            .map(|c| c.value.as_str())
            .collect()
    };
    assert_eq!(values(0), ["hgx-su", "0", "10000", "500", "5000", "a"]);
    assert_eq!(values(1), ["hgx-su", "0", "10000", "500", "5000", "b"]);
    assert_eq!(values(2), ["hgx-su", "0", "10000", "500", "20000", "a"]);
    assert_eq!(values(32), ["nvl72-two", "0", "10000", "500", "5000", "a"]);
    assert_eq!(
        values(63),
        ["nvl72-two", "4000", "30000", "30000", "20000", "b"]
    );
    let distinct: BTreeSet<Vec<&str>> = (0..64).map(values).collect();
    assert_eq!(distinct.len(), 64);
    // A cluster is its GPUs; a policy is no number.
    assert_eq!(cells[0].coordinates[0].number, Some(256));
    assert_eq!(cells[0].coordinates[5].number, None);

    let last = &cells[63].scenario;
    assert_eq!(last.cluster, ClusterSource::Preset(ClusterPreset::Nvl72Two));
    assert_eq!(last.background.unwrap().target_bp, 4_000);
    assert_eq!(
        last.background.unwrap().pattern,
        base.background.unwrap().pattern
    );
    assert_eq!(
        (last.engine.cycle_interval_ms, last.engine.min_gap_ms),
        (30_000, 1_000)
    );
    assert!(last.policy().unwrap().tie_shuffle);
    let FaultSource::Model(model) = &last.faults else {
        panic!("a model");
    };
    assert_eq!(model.rate_per_million_gpu_hours, 60);
    assert_eq!(last.workloads, {
        let mut scaled = base.clone();
        scaled.scale_load(20_000).unwrap();
        scaled.workloads
    });
    let first = &cells[0].scenario;
    assert_eq!(first.background, None);
    assert_eq!(
        (first.engine.cycle_interval_ms, first.engine.min_gap_ms),
        (500, 500)
    );
    assert!(!first.policy().unwrap().tie_shuffle);
    // The seed is not a cell's: every cell is run with every seed.
    assert!(cells.iter().all(|cell| cell.scenario.seed == base.seed));
    // Background jobs for a base that has none: as a file's defaults.
    let mut bare = base.clone();
    bare.background = None;
    let with = Grid::new(bare, vec![Axis::BackgroundBp(vec![1_500])], seeds(1));
    let background = with.cells().unwrap()[0].scenario.background.unwrap();
    assert_eq!(background.target_bp, 1_500);

    // Too many cells: an error that says how many.
    let small = grid.clone().max_cells(63);
    let error = small.cells().unwrap_err();
    assert_eq!(error.path(), Some("axes"));
    assert!(
        error
            .to_string()
            .contains("the grid has 64 cells, and at most 63 are allowed"),
        "{error}"
    );
    assert!(Sweep::run(&small, 4).is_err());
    assert_eq!(grid.clone().max_cells(64).cells().unwrap().len(), 64);
    let huge = Grid::new(
        base.clone(),
        vec![
            Axis::LoadScaleBp((1..=100).collect()),
            Axis::CycleIntervalMs((1..=100).collect()),
        ],
        seeds(2),
    );
    let error = huge.cells().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("the grid has 10000 cells, and at most 256 are allowed: 20000 runs"),
        "{error}"
    );

    // What else is wrong with a grid.
    let wrong = |axes: Vec<Axis>, seeds: Vec<Seed>| {
        let error = Grid::new(base.clone(), axes, seeds).cells().unwrap_err();
        (error.path().map(str::to_owned), error.to_string())
    };
    assert_eq!(wrong(vec![], vec![]).0.as_deref(), Some("seeds"));
    assert_eq!(
        wrong(vec![], vec![Seed::new(4), Seed::new(4)]).0.as_deref(),
        Some("seeds")
    );
    let (path, text) = wrong(
        vec![Axis::LoadScaleBp(vec![1]), Axis::Cluster(vec![])],
        seeds(1),
    );
    assert_eq!(path.as_deref(), Some("axes[1]"), "{text}");
    let (path, text) = wrong(
        vec![Axis::LoadScaleBp(vec![1]), Axis::LoadScaleBp(vec![2])],
        seeds(1),
    );
    assert_eq!(path.as_deref(), Some("axes[1]"), "{text}");
    assert!(text.contains("two axes of load_scale_bp"), "{text}");
    let (path, _) = wrong(vec![Axis::BackgroundBp(vec![100, 100])], seeds(1));
    assert_eq!(path.as_deref(), Some("axes[0]"));
    let (path, _) = wrong(
        vec![Axis::Policy(vec![
            ("p".into(), PolicySource::Default),
            ("p".into(), PolicySource::Toml(String::new())),
        ])],
        seeds(1),
    );
    assert_eq!(path.as_deref(), Some("axes[0]"));
    // A value that makes no scenario: by the cell, and its field.
    let (path, text) = wrong(vec![Axis::LoadScaleBp(vec![10_000, 0])], seeds(1));
    assert_eq!(path.as_deref(), Some("cells[1].load_bp"), "{text}");
    let (path, text) = wrong(vec![Axis::BackgroundBp(vec![9_500])], seeds(1));
    assert_eq!(
        path.as_deref(),
        Some("cells[0].background.target_bp"),
        "{text}"
    );
    let (path, text) = wrong(
        vec![Axis::Policy(vec![(
            "broken".into(),
            PolicySource::Toml("no_such_field = 1".into()),
        )])],
        seeds(1),
    );
    assert_eq!(path.as_deref(), Some("cells[0].policy.toml"), "{text}");
    // No axis at all: the base alone, as one cell.
    let alone = Grid::new(base.clone(), Vec::new(), seeds(1));
    assert_eq!(alone.cells().unwrap().len(), 1);
    assert_eq!(alone.cells().unwrap()[0].scenario, base);
    let _: BTreeMap<u8, u8> = BTreeMap::new();
}

// ---------------------------------------------------------------------
// Cost
// ---------------------------------------------------------------------

#[test]
fn the_reference_grid_is_swept_in_under_twenty_minutes() {
    let _alone = alone();
    let optimised = !cfg!(debug_assertions);
    let limit = Duration::from_secs(20 * 60);
    let (horizon, seeds) = if optimised {
        (6 * HOUR_MS, 5)
    } else {
        (HOUR_MS / 2, 1)
    };
    let grid = reference_grid::reference_grid(horizon, seeds);
    assert_eq!(grid.cell_count(), 16);
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let begun = Instant::now();
    let report = Sweep::run(&grid, 8).unwrap();
    let took = begun.elapsed();
    let runs = report.cells.len() * report.seeds.len();
    println!(
        "reference grid: 4 loads x 4 policies x {seeds} seeds = {runs} runs of {} h of \
         nvl72-mixed in {:.1} s of wall time on 8 threads ({cores} cores, {} build); {} \
         violations",
        horizon as f64 / HOUR_MS as f64,
        took.as_secs_f64(),
        if optimised {
            "an optimised"
        } else {
            "an unoptimised"
        },
        report.violations(),
    );
    for curve in report.curves(XAxis::OfferedBp, "utilisation_bp").unwrap() {
        let points: Vec<String> = curve
            .points
            .iter()
            .map(|point| format!("{} bp offered -> {} bp used", point.x, point.median))
            .collect();
        println!("  {}: {}", curve.label, points.join("; "));
    }
    assert_eq!(runs, 16 * seeds as usize);
    assert_eq!(report.threads, 8);
    assert_eq!(report.violations(), 0);
    // Four lines, one a policy, each of four loads; and the policies
    // of one load were offered the same.
    let curves = report
        .curves(XAxis::OfferedBp, "wait_censored_p99_ms.normal")
        .unwrap();
    assert_eq!(curves.len(), 4);
    assert!(curves.iter().all(|curve| curve.points.len() == 4));
    for load in 0..4 {
        let offered: BTreeSet<u32> = (0..4)
            .map(|policy| report.cells[4 * load + policy].offered_bp)
            .collect();
        assert_eq!(offered.len(), 1, "load {load}");
    }
    if optimised {
        // Six hours of it offer from half the cluster's worth to
        // twice it.
        assert!(
            report.cells[0].offered_bp < 7_000,
            "{}",
            report.cells[0].offered_bp
        );
        assert!(
            report.cells[15].offered_bp > 15_000,
            "{}",
            report.cells[15].offered_bp
        );
        assert!(
            took < limit,
            "the sweep took {took:?}; the limit is {limit:?}"
        );
    } else {
        println!("an unoptimised build: one seed and half an hour a run, held to no time");
    }
}
