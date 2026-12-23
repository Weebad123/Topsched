//! Scaling the load of a scenario, the load it offers worked out
//! before it runs, and the executor that runs many in order.

use std::path::Path;

use topsched_simulator::runner::{in_order, Runner};
use topsched_simulator::scenario::{ArrivalPattern, Scenario, WorkloadSource};
use topsched_simulator::topsched_runtime::embedded::Event;
use topsched_simulator::workload::jobs::JobState;
use topsched_simulator::world::offered_load;
use topsched_simulator::SimError;

const HOUR_MS: u64 = 60 * 60 * 1_000;

fn synthetic(seed: u64, extra: &str) -> Scenario {
    let text = format!(
        r#"
name: load
seed: {seed}
horizon_ms: {HOUR_MS}
cluster: {{ preset: hgx-su }}
workloads:
  synthetic:
    dist:
      training_bp: 10000
      size: {{ pow2: {{ min_exp: 0, max_exp: 3, weights: [1, 1, 1, 1] }} }}
      runtime_ms: {{ lo: 60000, hi: 600000 }}
      spares_bp: 0
    arrivals: {{ poisson: {{ mean_gap_ms: 60000 }} }}
{extra}
"#
    );
    Scenario::from_yaml_str(&text).unwrap()
}

/// The workloads a run handed in: when, and how many GPUs each asks
/// for.
fn submissions(scenario: &Scenario) -> Vec<(u64, u32)> {
    let result = Runner::new(scenario.clone()).unwrap().run().unwrap();
    result
        .event_log
        .entries()
        .iter()
        .filter_map(|entry| match &entry.event {
            Event::Submission { gpus, .. } => Some((entry.at.as_millis(), *gpus)),
            _ => None,
        })
        .collect()
}

#[test]
fn every_pattern_is_scaled_by_its_gaps() {
    use ArrivalPattern::{Bursts, ClosedLoop, Diurnal, Fixed, Poisson};
    let cases = [
        (
            Poisson {
                mean_gap_ms: 60_000,
            },
            20_000,
            Poisson {
                mean_gap_ms: 30_000,
            },
        ),
        (
            Poisson {
                mean_gap_ms: 60_000,
            },
            5_000,
            Poisson {
                mean_gap_ms: 120_000,
            },
        ),
        (
            Poisson {
                mean_gap_ms: 60_000,
            },
            10_000,
            Poisson {
                mean_gap_ms: 60_000,
            },
        ),
        // Rounded down, and never to nothing.
        (
            Poisson { mean_gap_ms: 10 },
            30_000,
            Poisson { mean_gap_ms: 3 },
        ),
        (
            Poisson { mean_gap_ms: 1 },
            40_000,
            Poisson { mean_gap_ms: 1 },
        ),
        (Fixed { gap_ms: 1_000 }, 25_000, Fixed { gap_ms: 400 }),
        (
            Diurnal {
                mean_gap_ms: 9_000,
                peak_to_trough_bp: 30_000,
                period_ms: 86_400_000,
                phase_ms: 7,
            },
            30_000,
            Diurnal {
                mean_gap_ms: 3_000,
                peak_to_trough_bp: 30_000,
                period_ms: 86_400_000,
                phase_ms: 7,
            },
        ),
        // Bursts and nothing beneath them stay so; they come sooner.
        (
            Bursts {
                base_mean_gap_ms: 0,
                burst_every_ms: 600_000,
                burst_size: 8,
                burst_spread_ms: 5_000,
            },
            20_000,
            Bursts {
                base_mean_gap_ms: 0,
                burst_every_ms: 300_000,
                burst_size: 8,
                burst_spread_ms: 5_000,
            },
        ),
        (
            ClosedLoop {
                users: 4,
                think_ms: (10_000, 60_000),
            },
            20_000,
            ClosedLoop {
                users: 4,
                think_ms: (5_000, 30_000),
            },
        ),
    ];
    for (pattern, load_bp, expected) in cases {
        assert_eq!(
            pattern.scaled(load_bp),
            expected,
            "{pattern:?} at {load_bp}"
        );
        assert!(pattern.scaled(load_bp).problems().is_empty());
    }
}

#[test]
fn a_scenario_at_twice_the_rate_has_the_same_workloads_sooner_and_more_after() {
    let base = synthetic(11, "");
    let mut twice = base.clone();
    twice.scale_load(20_000).unwrap();
    let WorkloadSource::Synthetic {
        arrivals, count, ..
    } = &twice.workloads
    else {
        panic!("still synthetic");
    };
    assert_eq!(
        *arrivals,
        ArrivalPattern::Poisson {
            mean_gap_ms: 30_000
        }
    );
    assert_eq!(*count, None);
    twice.validate().unwrap();
    assert_ne!(twice.fingerprint(), base.fingerprint());

    let (slow, fast) = (submissions(&base), submissions(&twice));
    assert!(slow.len() > 30, "{}", slow.len());
    // About twice as many by the horizon.
    assert!(
        fast.len() * 10 > slow.len() * 17 && fast.len() * 10 < slow.len() * 23,
        "{} and {}",
        slow.len(),
        fast.len()
    );
    // The same workloads in the same order: each asks for what its
    // counterpart asks for, and arrives in half the time, to the
    // millisecond a gap is rounded by.
    // (The clock of a run starts at an origin of its own: times are
    // taken from there.)
    let origin = topsched_simulator::events::VirtualClock::default()
        .origin()
        .as_millis();
    for (index, ((at, gpus), (sooner, same))) in slow.iter().zip(&fast).enumerate() {
        assert_eq!(gpus, same, "workload {index}");
        let (full, half) = (at - origin, sooner - origin);
        let off = (full / 2).abs_diff(half);
        assert!(
            off <= index as u64 + 1,
            "workload {index}: {full} ms and {half} ms"
        );
    }

    // A count is scaled with the rate; 10 000 leaves all as it is.
    let mut counted = synthetic(11, "");
    let WorkloadSource::Synthetic { count, .. } = &mut counted.workloads else {
        panic!("still synthetic");
    };
    *count = Some(25);
    let mut more = counted.clone();
    more.scale_load(30_000).unwrap();
    assert!(matches!(
        more.workloads,
        WorkloadSource::Synthetic {
            count: Some(75),
            ..
        }
    ));
    let mut same = counted.clone();
    same.scale_load(10_000).unwrap();
    assert_eq!(same, counted);

    // No rate at all, and a set that has none to scale.
    assert_eq!(counted.scale_load(0).unwrap_err().path(), Some("load_bp"));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios");
    let mut trap = Scenario::load(dir.join("quota-storm.yaml")).unwrap();
    trap.scale_load(10_000).unwrap();
    let error = trap.scale_load(20_000).unwrap_err();
    assert_eq!(error.path(), Some("workloads.adversarial"), "{error}");
}

#[test]
fn a_trace_and_explicit_workloads_are_scaled_in_time() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/traces/native.jsonl");
    let text = format!(
        "name: trace\nseed: 3\nhorizon_ms: 600000\ncluster: {{ preset: hgx-su }}\n\
         workloads:\n  trace: {{ path: {}, format: native_jsonl }}\n",
        fixture.display()
    );
    let mut traced = Scenario::from_yaml_str(&text).unwrap();
    let explicit = traced.resolved().unwrap();
    traced.scale_load(20_000).unwrap();
    assert!(matches!(
        traced.workloads,
        WorkloadSource::Trace {
            time_scale_bp: 20_000,
            ..
        }
    ));
    let mut faster = explicit.clone();
    faster.scale_load(20_000).unwrap();
    let (WorkloadSource::Explicit(was), WorkloadSource::Explicit(is)) =
        (&explicit.workloads, &faster.workloads)
    else {
        panic!("explicit");
    };
    assert!(!was.is_empty());
    for (before, after) in was.iter().zip(is) {
        assert_eq!(after.at_ms, before.at_ms / 2);
        assert_eq!(after.workload, before.workload);
    }
    // Either way the same arrive at the same times.
    assert_eq!(submissions(&traced), submissions(&faster));
}

#[test]
fn the_offered_load_is_that_of_the_arrivals_the_run_generates() {
    for seed in [1, 2, 3] {
        let scenario = synthetic(seed, "");
        let offered = offered_load(&scenario).unwrap();
        let ran = submissions(&scenario);
        // The same workloads as the run hands in.
        assert_eq!(offered.arrivals, ran.len() as u64, "seed {seed}");
        assert_eq!((offered.gpus, offered.horizon_ms), (256, HOUR_MS));
        // Each for at least a minute and at most ten, of at most
        // eight GPUs, but for what the horizon cuts off.
        let gpus: u64 = ran.iter().map(|(_, gpus)| u64::from(*gpus)).sum();
        assert!(offered.requested_gpu_ms <= gpus * 600_000);
        // (At the least a minute each, but for the few that arrive in
        // the last minute.)
        let least = (gpus * 60_000).saturating_sub(8 * 60_000 * 5);
        assert!(least > 0 && offered.requested_gpu_ms >= least);
        let expected = offered.requested_gpu_ms as u128 * 10_000 / (256 * HOUR_MS as u128);
        assert_eq!(u128::from(offered.offered_bp()), expected);
        // The same whenever it is asked, and with the load.
        assert_eq!(offered_load(&scenario).unwrap(), offered);
        let mut twice = scenario.clone();
        twice.scale_load(20_000).unwrap();
        let more = offered_load(&twice).unwrap();
        assert!(more.arrivals > offered.arrivals * 3 / 2);
        assert!(more.requested_gpu_ms > offered.requested_gpu_ms * 3 / 2);
    }

    // Worked out by hand, of workloads written out: each its GPUs for
    // as long as it runs, or until the horizon.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/traces/native.jsonl");
    let text = format!(
        "name: trace\nseed: 3\nhorizon_ms: 600000\ncluster: {{ preset: hgx-su }}\n\
         workloads:\n  trace: {{ path: {}, format: native_jsonl }}\n",
        fixture.display()
    );
    let scenario = Scenario::from_yaml_str(&text).unwrap().resolved().unwrap();
    let WorkloadSource::Explicit(listed) = &scenario.workloads else {
        panic!("explicit");
    };
    let mut by_hand = 0;
    let mut cut_off = 0;
    for timed in listed {
        let runs = JobState::new(&timed.workload, &scenario.jobs).target_ms();
        let within = runs.min(600_000 - timed.at_ms);
        cut_off += u64::from(within < runs);
        by_hand += u64::from(timed.workload.total_gpus()) * within;
    }
    assert!(
        cut_off >= 1 && (cut_off as usize) < listed.len(),
        "{cut_off}"
    );
    let offered = offered_load(&scenario).unwrap();
    assert_eq!(offered.arrivals, listed.len() as u64);
    assert_eq!(offered.requested_gpu_ms, by_hand);
    // More may be asked for than there is.
    let mut small = scenario.clone();
    small.horizon_ms = 20_000;
    small.metrics.sample_every_ms = 10_000;
    assert!(offered_load(&small).unwrap().arrivals <= offered.arrivals);
    // What does not validate is not worked out.
    small.horizon_ms = 0;
    assert!(matches!(
        offered_load(&small),
        Err(SimError::Scenario { .. })
    ));
}

#[test]
fn the_executor_keeps_the_order_on_any_number_of_threads() {
    let items: Vec<u64> = (0..200).collect();
    let work = |place: usize, item: &u64| {
        // The later items are the quicker ones.
        std::thread::sleep(std::time::Duration::from_micros(200 - *item));
        (place, item * item)
    };
    let expected: Vec<(usize, u64)> = items.iter().map(|n| (*n as usize, n * n)).collect();
    for threads in [0, 1, 3, 8, 500] {
        assert_eq!(
            in_order(&items, threads, work),
            expected,
            "{threads} threads"
        );
    }
    assert_eq!(in_order(&[] as &[u64], 4, work), Vec::new());
    // Every item is done once, and no more threads work than asked.
    let busy = std::sync::atomic::AtomicUsize::new(0);
    let most = std::sync::atomic::AtomicUsize::new(0);
    let done = in_order(&items, 3, |_, item| {
        use std::sync::atomic::Ordering::SeqCst;
        let now = busy.fetch_add(1, SeqCst) + 1;
        most.fetch_max(now, SeqCst);
        std::thread::sleep(std::time::Duration::from_micros(50));
        busy.fetch_sub(1, SeqCst);
        *item
    });
    assert_eq!(done, items);
    assert!(most.into_inner() <= 3);
}
