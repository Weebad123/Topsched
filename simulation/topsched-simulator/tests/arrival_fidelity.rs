//! Statistical fidelity: the arrivals are what their patterns say, and
//! the same on every run.
//!
//! * **The logarithm.** The table of the fixed-point logarithm is held
//!   to `f64`: every entry within 10⁻⁶ of the true value, relative.
//!   Between the entries the straight line is held to its bound, and
//!   the mean of `−ln U` over all of (0, 1] — which is what the mean
//!   of an exponential gap rests on — to 10⁻⁶ of 1.
//! * **Poisson.** The mean of 1 000 000 gaps is within ±1 % of the
//!   mean asked for, for means from a quarter of a second to a minute;
//!   and so are the share of gaps above the mean and the variance,
//!   which a wrong distribution of the right mean would miss.
//! * **Diurnal.** The rate at the peak over the rate at the trough is
//!   within ±5 % of the ratio asked for, the whole profile of 24 steps
//!   within ±3 % of the table's, and the mean gap within ±1 %.
//! * **The same again.** Every measurement is taken twice with one
//!   seed and is the same to the last arrival, and another seed gives
//!   others.
//!
//! Floating point is used here, to judge; nothing that is judged uses
//! any.

use std::collections::BTreeSet;
use std::sync::Arc;

use topsched_simulator::topsched_core::model::ids::Timestamp;
use topsched_simulator::topsched_core::topology::loader::from_spec;
use topsched_simulator::topsched_core::topology::Topology;
use topsched_simulator::topsched_runtime::testing::{ClusterPreset, TenancyPreset};
use topsched_simulator::workload::arrivals::{
    exp_gap, log2_q32, neg_ln_q32, ArrivalGenerator, ArrivalPattern, ArrivalTimes, DiurnalRate,
    ARRIVALS_STREAM, DIURNAL_STEPS, GAPS_STREAM, LN2_Q32, LOG2_TABLE, WORKLOADS_STREAM,
};
use topsched_simulator::SimError;
use topsched_testkit::gen::{generate, GenConfig, WorkloadCtx, WorkloadDist};
use topsched_testkit::{Rng, Seed};

const Q32: f64 = 4_294_967_296.0;

/// The gaps of a Poisson measurement.
const GAPS: u64 = 1_000_000;

fn relative(measured: f64, expected: f64) -> f64 {
    (measured - expected).abs() / expected.abs()
}

// ---------------------------------------------------------------------
// The logarithm
// ---------------------------------------------------------------------

#[test]
fn the_log_table_matches_f64_within_a_millionth() {
    let mut worst = 0.0_f64;
    for (i, entry) in LOG2_TABLE.iter().enumerate().skip(1) {
        let exact = (1.0 + i as f64 / 256.0).log2();
        let error = relative(*entry as f64 / Q32, exact);
        assert!(
            error < 1e-6,
            "entry {i}: {entry} against {exact}, off by {error:e}"
        );
        worst = worst.max(error);
    }
    assert_eq!(LOG2_TABLE[0], 0);
    // ln 2, the constant the logarithm is turned natural by.
    let ln2 = relative(LN2_Q32 as f64 / Q32, std::f64::consts::LN_2);
    assert!(ln2 < 1e-9, "{ln2:e}");
    // And the natural logarithm at the table's entries, as the gaps
    // use it: −ln((256 + i) / 512) for i from 0 to 255.
    let mut worst_ln = 0.0_f64;
    for i in 0..256_u64 {
        let u = ((256 + i) << 55) - 1;
        let exact = -((256 + i) as f64 / 512.0).ln();
        let error = relative(neg_ln_q32(u) as f64 / Q32, exact);
        assert!(error < 1e-6, "−ln({} / 512): off by {error:e}", 256 + i);
        worst_ln = worst_ln.max(error);
    }
    println!(
        "fidelity: log table: 256 entries against f64, worst relative error {worst:.2e} \
         (limit 1e-6); ln 2 off by {ln2:.1e}; −ln at the entries, worst {worst_ln:.2e}"
    );
}

#[test]
fn between_the_entries_the_logarithm_is_within_its_bound() {
    // The chord lies under the curve by at most h² / (8 ln 2) at a
    // mantissa of 1, with h = 1 / 256: 2.75 × 10⁻⁶.
    const BOUND: f64 = 2.9e-6;
    let mut rng = Rng::new(Seed::new(0x10c));
    let (mut worst, mut worst_relative, mut above) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut check = |n: u64| {
        let measured = log2_q32(n) as f64 / Q32;
        let exact = (n as f64).log2();
        let error = measured - exact;
        assert!(
            error.abs() <= BOUND,
            "log2({n}): {measured} against {exact}"
        );
        worst = worst.max(error.abs());
        above = above.max(error);
        // From 8 on the logarithm is 3 or more, and the bound a
        // millionth of it.
        if n >= 8 {
            let relative = error.abs() / exact;
            assert!(relative < 1e-6, "log2({n}): off by {relative:e}");
            worst_relative = worst_relative.max(relative);
        }
    };
    // Every mantissa of 20 bits, at an exponent where f64 is exact.
    for mantissa in 0..(1_u64 << 20) {
        check((1 << 20) + mantissa);
    }
    // Numbers of every size.
    for _ in 0..1_000_000 {
        let bits = 1 + rng.below(52);
        check((1 << bits) + rng.below(1 << bits));
    }
    for n in 1..100_000 {
        check(n);
    }
    // Never above the curve by more than the rounding of the table.
    assert!(above < 1e-9, "{above:e}");
    println!(
        "fidelity: log2 between the entries: worst absolute error {worst:.3e} (bound 2.9e-6), \
         worst relative error from 8 on {worst_relative:.2e} (limit 1e-6), never above by more \
         than {above:.1e}"
    );
}

#[test]
fn the_mean_of_the_negative_logarithm_is_one_within_a_millionth() {
    // The mean of −ln U over (0, 1] is 1: what makes the mean of a gap
    // the mean asked for. Taken at 2²⁴ points evenly over the range.
    const POINTS: u64 = 1 << 24;
    let step = 1_u64 << 40;
    let mut sum = 0_u128;
    for k in 0..POINTS {
        sum += u128::from(neg_ln_q32(k * step + step / 2));
    }
    let mean = sum as f64 / POINTS as f64 / Q32;
    let error = relative(mean, 1.0);
    println!(
        "fidelity: the mean of −ln U over {POINTS} points is {mean:.9}: off by {error:.2e} \
         (limit 1e-6)"
    );
    assert!(error < 1e-6, "{mean}");
    // The chord is under the curve, so the gaps are a trifle long.
    assert!(mean > 1.0);
}

// ---------------------------------------------------------------------
// Poisson
// ---------------------------------------------------------------------

/// What a million gaps of one mean came to.
#[derive(Debug, PartialEq, Eq)]
struct Gaps {
    sum: u128,
    sum_of_squares: u128,
    above_mean: u64,
    longest: u64,
}

fn measure_gaps(seed: Seed, mean_ms: u64) -> Gaps {
    let mut rng = Rng::new(seed);
    let mut gaps = Gaps {
        sum: 0,
        sum_of_squares: 0,
        above_mean: 0,
        longest: 0,
    };
    for _ in 0..GAPS {
        let gap = exp_gap(&mut rng, mean_ms);
        gaps.sum += u128::from(gap);
        gaps.sum_of_squares += u128::from(gap) * u128::from(gap);
        gaps.above_mean += u64::from(gap > mean_ms);
        gaps.longest = gaps.longest.max(gap);
    }
    gaps
}

#[test]
fn the_mean_of_a_million_poisson_gaps_is_within_one_percent() {
    for (index, mean_ms) in [250_u64, 1_000, 8_640, 60_000].into_iter().enumerate() {
        let seed = Seed::new(0x9015 + index as u64);
        let gaps = measure_gaps(seed, mean_ms);
        let mean = gaps.sum as f64 / GAPS as f64;
        let variance = gaps.sum_of_squares as f64 / GAPS as f64 - mean * mean;
        let above = gaps.above_mean as f64 / GAPS as f64;
        let m = mean_ms as f64;
        println!(
            "fidelity: Poisson, mean {mean_ms} ms: {GAPS} gaps average {mean:.3} ms ({:+.3} %), \
             deviation {:.1} ms ({:+.3} %), {:.4} above the mean (e⁻¹ = {:.4}), longest {} ms",
            (mean / m - 1.0) * 100.0,
            variance.sqrt(),
            (variance.sqrt() / m - 1.0) * 100.0,
            above,
            (-1.0_f64).exp(),
            gaps.longest
        );
        assert!(relative(mean, m) < 0.01, "mean {mean} of {mean_ms}");
        // An exponential distribution: its deviation is its mean, and
        // 1 / e of it lies above the mean.
        assert!(
            relative(variance.sqrt(), m) < 0.01,
            "deviation {}",
            variance.sqrt()
        );
        assert!(
            relative(above, (-1.0_f64).exp()) < 0.01,
            "{above} above the mean"
        );
        assert!(gaps.longest > 8 * mean_ms && gaps.longest < 45 * mean_ms);

        // The same seed, the same gaps; another, others.
        assert_eq!(measure_gaps(seed, mean_ms), gaps, "mean {mean_ms}");
        assert_ne!(measure_gaps(Seed::new(seed.get() + 100), mean_ms), gaps);
    }
}

#[test]
fn a_poisson_pattern_is_its_gaps_added_up() {
    let seed = Seed::new(77);
    let pattern = ArrivalPattern::Poisson { mean_gap_ms: 5_000 };
    let stream = || Rng::new(seed.derive(ARRIVALS_STREAM).derive(GAPS_STREAM));
    let mut times = ArrivalTimes::new(pattern, stream()).unwrap();
    let mut rng = stream();
    let mut at = 0;
    for _ in 0..100_000 {
        at += exp_gap(&mut rng, 5_000);
        assert_eq!(times.next(), Some((at, None)));
    }
    // A hundred thousand arrivals at one every five seconds.
    assert!(relative(at as f64, 5.0e8) < 0.01, "{at}");
}

// ---------------------------------------------------------------------
// Diurnal
// ---------------------------------------------------------------------

/// What the arrivals of a diurnal pattern came to: how many fell in
/// each step of the period, counted from the peak, each step centred
/// on its table entry; how many within an eighth of a step of the
/// peak and of the trough; and when the last came.
#[derive(Debug, PartialEq, Eq)]
struct Profile {
    steps: [u64; DIURNAL_STEPS],
    at_peak: u64,
    at_trough: u64,
    arrivals: u64,
    last_ms: u64,
}

fn measure_diurnal(seed: Seed, pattern: ArrivalPattern, periods: u64) -> Profile {
    let ArrivalPattern::Diurnal {
        period_ms,
        phase_ms,
        ..
    } = pattern
    else {
        panic!("a diurnal pattern");
    };
    let mut times = ArrivalTimes::new(pattern, Rng::new(seed)).unwrap();
    let mut profile = Profile {
        steps: [0; DIURNAL_STEPS],
        at_peak: 0,
        at_trough: 0,
        arrivals: 0,
        last_ms: 0,
    };
    let step_ms = period_ms / DIURNAL_STEPS as u64;
    let window = step_ms / 8;
    loop {
        let (at, _) = times.next().unwrap();
        if at >= periods * period_ms {
            return profile;
        }
        // Counted from the peak, half a step back, so that step k is
        // centred on entry k of the table.
        let from_peak = (at + period_ms - phase_ms % period_ms) % period_ms;
        let step = ((from_peak + step_ms / 2) % period_ms) / step_ms;
        profile.steps[step as usize] += 1;
        let near = |centre: u64| from_peak.abs_diff(centre) <= window;
        profile.at_peak += u64::from(near(0) || near(period_ms));
        profile.at_trough += u64::from(near(period_ms / 2));
        profile.arrivals += 1;
        profile.last_ms = at;
    }
}

#[test]
fn the_diurnal_peak_to_trough_ratio_is_within_five_percent() {
    let day = 86_400_000;
    for (index, (ratio_bp, mean_gap_ms, periods, phase_ms)) in [
        (30_000_u32, 1_000_u64, 60_u64, 0_u64),
        (100_000, 500, 60, 6 * 3_600_000),
        (15_000, 2_000, 120, 13 * 3_600_000 + 1_234),
    ]
    .into_iter()
    .enumerate()
    {
        let pattern = ArrivalPattern::Diurnal {
            mean_gap_ms,
            peak_to_trough_bp: ratio_bp,
            period_ms: day,
            phase_ms,
        };
        let seed = Seed::new(0xd1a + index as u64);
        let profile = measure_diurnal(seed, pattern, periods);
        let asked = f64::from(ratio_bp) / 10_000.0;

        // The peak over the trough: the rate in a narrow window at
        // each.
        let measured = profile.at_peak as f64 / profile.at_trough as f64;
        // The mean gap, over whole periods.
        let mean = (periods * day) as f64 / profile.arrivals as f64;
        // The whole profile against the table: a step centred on an
        // entry holds three quarters of it and an eighth of each
        // neighbour.
        let rate = DiurnalRate::new(mean_gap_ms, ratio_bp, day, 0);
        let weight =
            |step: usize| rate.weight_at((step as u64 % 24) * (day / 24) * 1_000_000) as f64;
        let expected: Vec<f64> = (0..24)
            .map(|step| 0.75 * weight(step) + 0.125 * (weight(step + 23) + weight(step + 1)))
            .collect();
        let total: f64 = expected.iter().sum();
        let mut worst_step = 0.0_f64;
        for (step, count) in profile.steps.iter().enumerate() {
            let share = *count as f64 / profile.arrivals as f64;
            worst_step = worst_step.max(relative(share, expected[step] / total));
        }
        println!(
            "fidelity: diurnal {asked}:1, mean gap {mean_gap_ms} ms, {periods} periods: \
             {} arrivals, mean gap {mean:.2} ms ({:+.3} %); peak over trough {measured:.3} \
             ({:+.2} %; {} and {} arrivals in the windows); profile within {:.2} % of the table",
            profile.arrivals,
            (mean / mean_gap_ms as f64 - 1.0) * 100.0,
            (measured / asked - 1.0) * 100.0,
            profile.at_peak,
            profile.at_trough,
            worst_step * 100.0,
        );
        assert!(
            relative(measured, asked) < 0.05,
            "ratio {measured} of {asked}"
        );
        assert!(relative(mean, mean_gap_ms as f64) < 0.01, "mean gap {mean}");
        assert!(worst_step < 0.03, "a step is {worst_step} off the table");
        // More at the peak's step than a quarter of a period on, and
        // more there than at the trough's.
        assert!(profile.steps[0] > profile.steps[6] && profile.steps[6] > profile.steps[12]);

        // The same seed, the same arrivals; another, others.
        assert_eq!(measure_diurnal(seed, pattern, periods), profile);
        assert_ne!(
            measure_diurnal(Seed::new(seed.get() + 100), pattern, periods),
            profile
        );
    }
}

#[test]
fn a_diurnal_pattern_of_ratio_one_is_a_poisson_process() {
    let pattern = ArrivalPattern::Diurnal {
        mean_gap_ms: 1_000,
        peak_to_trough_bp: 10_000,
        period_ms: 3_600_000,
        phase_ms: 0,
    };
    let profile = measure_diurnal(Seed::new(5), pattern, 600);
    let mean = profile.arrivals as f64 / 24.0;
    for count in profile.steps {
        assert!(relative(count as f64, mean) < 0.02, "{count} of {mean}");
    }
    assert!(relative(profile.arrivals as f64, 2_160_000.0) < 0.01);
}

// ---------------------------------------------------------------------
// The other patterns
// ---------------------------------------------------------------------

#[test]
fn bursts_come_on_time_on_top_of_what_is_beneath() {
    let pattern = ArrivalPattern::Bursts {
        base_mean_gap_ms: 2_000,
        burst_every_ms: 600_000,
        burst_size: 50,
        burst_spread_ms: 10_000,
    };
    let run = |seed: u64| -> Vec<u64> {
        let mut times = ArrivalTimes::new(pattern, Rng::new(Seed::new(seed))).unwrap();
        std::iter::from_fn(|| times.next().map(|(at, _)| at))
            .take_while(|at| *at < 100 * 600_000)
            .collect()
    };
    let arrivals = run(3);
    assert!(
        arrivals.windows(2).all(|pair| pair[0] <= pair[1]),
        "in the order of time"
    );
    // 99 bursts begin before the end; the last may run past it.
    let in_bursts: usize = (1..100_u64)
        .map(|burst| {
            let begins = burst * 600_000;
            arrivals
                .iter()
                .filter(|at| (begins..=begins + 10_000).contains(at))
                .count()
        })
        .sum();
    // Every window holds its 50, and about five of the process beneath.
    let beneath = arrivals.len() - 99 * 50;
    assert!(
        relative(beneath as f64, 30_000.0) < 0.03,
        "{beneath} beneath"
    );
    assert!(
        (99 * 50..99 * 60).contains(&in_bursts),
        "{in_bursts} in the windows"
    );
    assert_eq!(run(3), arrivals);
    assert_ne!(run(4), arrivals);

    // Bursts alone, all at one moment.
    let alone = ArrivalPattern::Bursts {
        base_mean_gap_ms: 0,
        burst_every_ms: 1_000,
        burst_size: 3,
        burst_spread_ms: 0,
    };
    let mut times = ArrivalTimes::new(alone, Rng::new(Seed::new(1))).unwrap();
    let first: Vec<u64> = (0..7).map(|_| times.next().unwrap().0).collect();
    assert_eq!(first, [1_000, 1_000, 1_000, 2_000, 2_000, 2_000, 3_000]);
}

#[test]
fn a_fixed_gap_is_fixed() {
    let mut times = ArrivalTimes::new(
        ArrivalPattern::Fixed { gap_ms: 250 },
        Rng::new(Seed::new(1)),
    )
    .unwrap();
    let first: Vec<u64> = (0..5).map(|_| times.next().unwrap().0).collect();
    assert_eq!(first, [0, 250, 500, 750, 1_000]);
    assert!(!times.on_done(0, 10));
}

#[test]
fn a_closed_loop_waits_for_its_users() {
    let pattern = ArrivalPattern::ClosedLoop {
        users: 4,
        think_ms: (1_000, 5_000),
    };
    let mut times = ArrivalTimes::new(pattern, Rng::new(Seed::new(9))).unwrap();
    // Every user thinks, then hands in: four arrivals, in time order.
    let first: Vec<(u64, u32)> = std::iter::from_fn(|| times.next())
        .map(|(at, user)| (at, user.unwrap()))
        .collect();
    assert_eq!(first.len(), 4);
    assert!(first.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    assert!(first.iter().all(|(at, _)| (1_000..=5_000).contains(at)));
    let users: BTreeSet<u32> = first.iter().map(|(_, user)| *user).collect();
    assert_eq!(users, BTreeSet::from([0, 1, 2, 3]));
    // All wait: nothing more arrives by itself.
    assert_eq!(times.next(), None);

    // User 2's workload is over at 60 s: after thinking, the next.
    assert!(times.on_done(2, 60_000));
    assert!(!times.on_done(2, 60_000), "told twice");
    assert!(!times.on_done(7, 60_000), "no such user");
    let (at, user) = times.next().unwrap();
    assert_eq!(user, Some(2));
    assert!((61_000..=65_000).contains(&at), "{at}");
    assert_eq!(times.next(), None);

    // Never more outstanding than there are users, whatever the order
    // workloads end in.
    let mut rng = Rng::new(Seed::new(10));
    let mut outstanding: Vec<u32> = vec![0, 1, 3, 2];
    let mut now = 60_000;
    for _ in 0..10_000 {
        now += rng.below(10_000);
        let done = outstanding.swap_remove(rng.below(outstanding.len() as u64) as usize);
        assert!(times.on_done(done, now));
        let (at, user) = times.next().unwrap();
        assert_eq!(user, Some(done));
        assert!((now + 1_000..=now + 5_000).contains(&at));
        outstanding.push(done);
        assert_eq!(times.next(), None);
    }
}

#[test]
fn a_pattern_that_is_none_is_refused() {
    let refused = ArrivalTimes::new(
        ArrivalPattern::Poisson { mean_gap_ms: 0 },
        Rng::new(Seed::new(1)),
    );
    assert!(matches!(
        refused,
        Err(SimError::Scenario { path, .. }) if path == "poisson.mean_gap_ms"
    ));
}

// ---------------------------------------------------------------------
// The generator
// ---------------------------------------------------------------------

fn cluster() -> Arc<Topology> {
    Arc::new(from_spec(&ClusterPreset::HgxSu.topology_spec()).unwrap())
}

fn ctx(seed: Seed, topology: &Topology) -> WorkloadCtx {
    WorkloadCtx::new(&GenConfig::new(seed), topology, TenancyPreset::Standard).unwrap()
}

const ORIGIN: Timestamp = Timestamp::from_millis(1_000_000);

fn generator(seed: Seed, pattern: ArrivalPattern, dist: &WorkloadDist) -> ArrivalGenerator {
    let topology = cluster();
    ArrivalGenerator::new(pattern, dist.clone(), ctx(seed, &topology), seed, ORIGIN).unwrap()
}

#[test]
fn the_generator_draws_times_and_workloads_from_streams_of_their_own() {
    let seed = Seed::new(0xa441);
    let topology = cluster();
    let poisson = ArrivalPattern::Poisson {
        mean_gap_ms: 30_000,
    };
    let dist = WorkloadDist::default();
    let mut arrivals = generator(seed, poisson, &dist);
    let drawn: Vec<_> = std::iter::from_fn(|| arrivals.next(0)).take(500).collect();

    // The times are the pattern's, from the stream of the gaps.
    let stream = seed.derive(ARRIVALS_STREAM);
    let mut times = ArrivalTimes::new(poisson, Rng::new(stream.derive(GAPS_STREAM))).unwrap();
    // The workloads are the testkit's, from the stream of the
    // workloads, each handed in when it arrives.
    let mut reference = ctx(seed, &topology);
    let mut rng = Rng::new(stream.derive(WORKLOADS_STREAM));
    for (at, workload) in &drawn {
        assert_eq!(times.next(), Some((*at, None)));
        reference.at(Timestamp::from_millis(ORIGIN.as_millis() + at));
        let expected = generate(&dist, &mut reference, &mut rng, 1)
            .unwrap()
            .remove(0);
        assert_eq!(workload, &expected);
        assert_eq!(workload.submitted_at().as_millis(), ORIGIN.as_millis() + at);
    }
    assert_eq!(arrivals.made(), 500);
    assert!(arrivals.error().is_none());

    // The same seed, the same arrivals.
    let mut again = generator(seed, poisson, &dist);
    let repeated: Vec<_> = std::iter::from_fn(|| again.next(0)).take(500).collect();
    assert_eq!(repeated, drawn);

    // Another distribution: other workloads at the same times.
    let training_only = WorkloadDist {
        training_bp: 10_000,
        ..WorkloadDist::default()
    };
    let mut other = generator(seed, poisson, &training_only);
    let others: Vec<_> = std::iter::from_fn(|| other.next(0)).take(500).collect();
    assert!(others.iter().zip(&drawn).all(|(a, b)| a.0 == b.0));
    assert!(others.iter().zip(&drawn).any(|(a, b)| a.1 != b.1));

    // Another pattern: the same workloads at other times. What a
    // workload says of when it was submitted goes with the time.
    let mut fixed = generator(seed, ArrivalPattern::Fixed { gap_ms: 1_000 }, &dist);
    let spaced: Vec<_> = std::iter::from_fn(|| fixed.next(0)).take(500).collect();
    for (index, ((at, workload), (_, drawn))) in spaced.iter().zip(&drawn).enumerate() {
        assert_eq!(*at, index as u64 * 1_000);
        assert_eq!(workload.id(), drawn.id());
        assert_eq!(workload.role_sets(), drawn.role_sets());
        assert_eq!(workload.queue(), drawn.queue());
    }
}

#[test]
fn the_generator_stops_at_its_count_and_gives_nothing_in_the_past() {
    let seed = Seed::new(12);
    let dist = WorkloadDist::default();
    let mut counted =
        generator(seed, ArrivalPattern::Fixed { gap_ms: 100 }, &dist).with_count(Some(3));
    let times: Vec<u64> = std::iter::from_fn(|| counted.next(0))
        .map(|(at, _)| at)
        .collect();
    assert_eq!(times, [0, 100, 200]);
    assert_eq!((counted.made(), counted.next(0)), (3, None));

    // Asked late, an arrival is given now; the pattern is not moved.
    let mut late = generator(seed, ArrivalPattern::Fixed { gap_ms: 100 }, &dist);
    assert_eq!(late.next(0).unwrap().0, 0);
    let (at, workload) = late.next(450).unwrap();
    assert_eq!(at, 450);
    assert_eq!(
        workload.submitted_at().as_millis(),
        ORIGIN.as_millis() + 450
    );
    assert_eq!(late.next(450).unwrap().0, 450);
    assert_eq!(late.next(450).unwrap().0, 450);
    assert_eq!(late.next(450).unwrap().0, 450);
    assert_eq!(late.next(450).unwrap().0, 500);

    // A distribution the tenancy cannot take is refused at the start.
    let topology = cluster();
    let nowhere = WorkloadDist {
        queue_mix: vec![("nowhere".into(), 1)],
        ..WorkloadDist::default()
    };
    let refused = ArrivalGenerator::new(
        ArrivalPattern::Fixed { gap_ms: 100 },
        nowhere,
        ctx(seed, &topology),
        seed,
        ORIGIN,
    );
    assert!(matches!(refused, Err(SimError::Testkit(_))));
}

#[test]
fn a_closed_loop_generator_knows_whose_workload_is_whose() {
    let seed = Seed::new(21);
    let pattern = ArrivalPattern::ClosedLoop {
        users: 3,
        think_ms: (500, 500),
    };
    let mut arrivals = generator(seed, pattern, &WorkloadDist::default());
    assert!(arrivals.pattern().is_closed_loop());
    let first: Vec<_> = std::iter::from_fn(|| arrivals.next(0)).collect();
    assert_eq!(first.len(), 3);
    assert!(first.iter().all(|(at, _)| *at == 500));
    let users: BTreeSet<u32> = first
        .iter()
        .map(|(_, workload)| arrivals.user_of(workload.id()).unwrap())
        .collect();
    assert_eq!(users.len(), 3);

    // One is over at 9 s: its user hands in the next at 9.5 s.
    let (_, over) = &first[1];
    let user = arrivals.user_of(over.id()).unwrap();
    assert!(arrivals.on_workload_done(over.id(), 9_000));
    assert!(!arrivals.on_workload_done(over.id(), 9_000));
    assert_eq!(arrivals.user_of(over.id()), None);
    let (at, next) = arrivals.next(9_000).unwrap();
    assert_eq!(at, 9_500);
    assert_eq!(arrivals.user_of(next.id()), Some(user));
    assert_eq!(arrivals.next(9_500), None);
}
