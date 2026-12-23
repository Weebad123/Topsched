//! Speed at scale, measured.
//!
//! * **A day on 20 480 GPUs.** The bundled `large-20k` scenario — ten
//!   thousand workloads in a day, with faults — runs in under ten
//!   minutes, breaks no invariant, and accounts for every GPU's time.
//! * **Eighty runs.** Four policies by twenty seeds on the bundled
//!   `nvl72-mixed` scenario, six hours each, compared in under fifteen
//!   minutes, on eight threads or as many as the machine has.
//!
//! The limits are for an optimised build:
//!
//! ```text
//! cargo test --release -p topsched-simulator --test scale -- --nocapture
//! ```
//!
//! An unoptimised build runs a little of each — the first twenty
//! minutes of the day, and eight runs of half an hour — to show that
//! they still work, and holds them to no time.
//!
//! The two tests take turns: each is timed, and neither should be
//! timed while the other has the machine.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde_json::json;

use topsched_simulator::compare::{Comparison, Variant};
use topsched_simulator::runner::{Runner, StopReason};
use topsched_simulator::scenario::{PolicySource, Scenario};
use topsched_simulator::Seed;

const MINUTE_MS: u64 = 60 * 1_000;
const HOUR_MS: u64 = 60 * MINUTE_MS;
const DAY_MS: u64 = 24 * HOUR_MS;

/// Held by the test that is being timed.
static ALONE: Mutex<()> = Mutex::new(());

/// Whether this is an optimised build, which the limits are for.
const OPTIMISED: bool = !cfg!(debug_assertions);

fn bundled(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scenarios")
        .join(format!("{name}.yaml"))
}

#[test]
fn large_20k_runs_its_day_in_under_ten_minutes_and_breaks_no_invariant() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let limit = Duration::from_secs(10 * 60);
    let mut scenario = Scenario::load(bundled("large-20k")).unwrap();
    assert_eq!(scenario.horizon_ms, DAY_MS);
    if !OPTIMISED {
        scenario.horizon_ms = 20 * MINUTE_MS;
    }
    let horizon = scenario.horizon_ms;

    let begun = Instant::now();
    let runner = Runner::new(scenario).unwrap();
    let gpus = runner.world().topology().gpu_count();
    assert_eq!(gpus, 20_480);
    let background = runner.world().counters.background_jobs;
    let result = runner.run().unwrap();
    let took = begun.elapsed();

    let summary = &result.summary;
    let counters = &summary.counters;
    let faults: u64 = counters.faults.values().sum();
    let failures: u64 = counters.failures.values().sum();
    println!(
        "large-20k: {gpus} GPUs, {} h of virtual time in {:.1} s of wall time ({} build): \
         {} events, {} engine steps, {} cycles; {} workloads handed in on {background} \
         background jobs, {} completed; {faults} faults, {failures} job failures; \
         utilisation {} bp; {} invariant checks, {} violations; {} log entries, \
         {} checkpoints; engine wake-up p50 {} us, p99 {} us",
        horizon / HOUR_MS,
        took.as_secs_f64(),
        if OPTIMISED {
            "an optimised"
        } else {
            "an unoptimised"
        },
        result.event_count,
        result.steps,
        counters.cycles,
        counters.submitted,
        counters.completed,
        summary.utilisation_bp,
        counters.invariant_checks,
        result.violations.len(),
        result.event_log.len(),
        result.checkpoints.len(),
        result.perf.step_p50_us,
        result.perf.step_p99_us,
    );

    // No invariant was broken: of the state, of the store, or of
    // liveness over the whole log.
    assert_eq!(result.violations, Vec::new());
    // The log is checked at the end; the state and the store as often
    // as the scenario says, which the short run of an unoptimised
    // build does not reach.
    let least = if OPTIMISED { 10 } else { 1 };
    assert!(
        counters.invariant_checks >= least,
        "{}",
        counters.invariant_checks
    );
    // It ran to its horizon, and every GPU's time is accounted for.
    assert_eq!((result.stop, result.end_ms), (StopReason::Horizon, horizon));
    assert!(summary.conservation.holds(), "{:?}", summary.conservation);
    assert_eq!(
        summary.conservation.accounted(),
        gpus as u128 * u128::from(horizon)
    );
    assert!(background > 0);
    if OPTIMISED {
        // The whole day: all ten thousand workloads, and its faults.
        assert_eq!(counters.submitted, 10_000);
        assert_eq!(counters.rejected, 0);
        assert!(counters.completed > 8_000, "{}", counters.completed);
        assert!(faults >= 20, "{faults} faults");
        assert!(failures >= 1, "{failures} job failures");
        assert!(summary.utilisation_bp > 5_000, "{}", summary.utilisation_bp);
        assert!(
            took < limit,
            "the day took {took:?}, and the limit is {limit:?}"
        );
    } else {
        assert!(counters.submitted > 100, "{}", counters.submitted);
        println!("an unoptimised build: twenty minutes of the day, held to no time");
    }
}

#[test]
fn four_policies_by_twenty_seeds_are_compared_in_under_fifteen_minutes() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let limit = Duration::from_secs(15 * 60);
    let mut base = Scenario::load(bundled("nvl72-mixed")).unwrap();
    let (horizon, seeds) = if OPTIMISED {
        (6 * HOUR_MS, 20)
    } else {
        (30 * MINUTE_MS, 2)
    };
    base.horizon_ms = horizon;
    let variants = vec![
        ("default".to_owned(), Variant::Policy(PolicySource::Default)),
        (
            "no-backfill".to_owned(),
            Variant::overrides(json!({ "backfill_enabled": false })).unwrap(),
        ),
        (
            "no-preemption".to_owned(),
            Variant::overrides(json!({ "preemption_enabled": false })).unwrap(),
        ),
        (
            "training-with-inference".to_owned(),
            Variant::overrides(json!({ "inference_first": false })).unwrap(),
        ),
    ];
    let seeds: Vec<Seed> = (1..=seeds).map(Seed::new).collect();
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let threads = cores.min(8);

    let begun = Instant::now();
    let report = Comparison::new(base, variants, seeds.clone())
        .unwrap()
        .threads(threads)
        .run()
        .unwrap();
    let took = begun.elapsed();

    let events: u64 = report.runs.values().map(|run| run.event_count).sum();
    println!(
        "nvl72-mixed: {} variants x {} seeds = {} runs of {} h in {:.1} s of wall time on \
         {threads} threads ({cores} cores, {} build): {events} events; invariant violations \
         by variant {:?}",
        report.variants.len(),
        report.seeds.len(),
        report.runs.len(),
        horizon / HOUR_MS,
        took.as_secs_f64(),
        if OPTIMISED {
            "an optimised"
        } else {
            "an unoptimised"
        },
        report.violations(),
    );
    for name in ["utilisation_bp", "jct_p50_ms", "wait_p99_ms.normal"] {
        if let Some(metric) = report.metric(name) {
            for delta in &metric.against_baseline {
                println!(
                    "  {name}: {} against default: {} wins, {} losses, {} ties, mean {:?} \
                     thousandths, {}",
                    delta.variant,
                    delta.wins,
                    delta.losses,
                    delta.ties,
                    delta.mean_milli,
                    delta.verdict.as_str(),
                );
            }
        }
    }

    assert_eq!(report.runs.len(), 4 * seeds.len());
    assert_eq!(report.threads, threads.min(report.runs.len()));
    // Every variant met the same days.
    assert!(report.common_inputs().iter().all(|same| *same));
    // And every metric is there for every run that has it.
    assert!(report.metrics.len() >= 12, "{}", report.metrics.len());
    let utilisation = report.metric("utilisation_bp").unwrap();
    assert!(utilisation
        .values
        .iter()
        .all(|values| values.iter().all(Option::is_some)));
    for delta in &utilisation.against_baseline {
        assert_eq!(delta.pairs as usize, seeds.len());
        assert_eq!(
            (delta.wins + delta.losses + delta.ties) as usize,
            seeds.len()
        );
    }
    assert!(report.to_markdown().contains("## `utilisation_bp`"));
    if OPTIMISED {
        assert!(
            took < limit,
            "the comparison took {took:?}, and the limit is {limit:?}"
        );
    } else {
        println!("an unoptimised build: eight runs of half an hour, held to no time");
    }
}
