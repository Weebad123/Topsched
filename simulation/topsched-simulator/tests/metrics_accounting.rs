//! Exact accounting in the metrics: the histogram's quantiles stay
//! within the bucket error it documents, over 100 000 samples of
//! every kind of distribution, and the time of every GPU adds up
//! whatever happens to it.

use topsched_simulator::metrics::{Histogram, Hold, Metrics, HISTOGRAM_MAX};
use topsched_simulator::topsched_core::model::ids::GpuId;
use topsched_simulator::workload::arrivals::exp_gap;
use topsched_testkit::{Rng, Seed};

/// The samples of a distribution.
const SAMPLES: usize = 100_000;

/// The quantiles that are looked at, in basis points.
const QUANTILES: [u32; 17] = [
    0, 1, 10, 100, 500, 1_000, 2_500, 5_000, 7_500, 9_000, 9_500, 9_900, 9_990, 9_999, 10_000,
    3_333, 6_667,
];

/// The sample of rank `⌈n × bp / 10 000⌉`, the first at the least, of
/// `sorted`: the quantile, exactly.
fn exact(sorted: &[u64], bp: u32) -> u64 {
    let rank = (sorted.len() as u64 * u64::from(bp))
        .div_ceil(10_000)
        .max(1);
    sorted[rank as usize - 1]
}

/// Holds a histogram of `samples` to the samples themselves, and
/// returns the largest relative error of a quantile.
fn check(name: &str, samples: &[u64]) -> f64 {
    let mut histogram = Histogram::new();
    for sample in samples {
        histogram.record(*sample);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();

    // What is exact.
    assert_eq!(histogram.count(), samples.len() as u64, "{name}");
    assert_eq!(
        histogram.sum(),
        samples.iter().map(|s| u128::from(*s)).sum::<u128>(),
        "{name}"
    );
    assert_eq!(histogram.min(), sorted.first().copied(), "{name}");
    assert_eq!(histogram.max(), sorted.last().copied(), "{name}");
    assert_eq!(
        histogram.buckets().map(|(_, _, count)| count).sum::<u64>(),
        histogram.count()
    );

    // What is within its bucket.
    let mut worst = 0.0_f64;
    for bp in QUANTILES {
        let truth = exact(&sorted, bp);
        let said = histogram.quantile(bp).unwrap();
        // Values above the range are counted with its end.
        let truth_in_range = truth.min(HISTOGRAM_MAX);
        assert!(
            said >= truth_in_range,
            "{name}: the quantile at {bp} bp is {truth}, and the histogram says {said}"
        );
        if truth < 256 {
            assert_eq!(said, truth, "{name}: exact below 256, at {bp} bp");
        } else if truth <= HISTOGRAM_MAX {
            // The documented error: less than a 128th of the truth.
            assert!(
                (said - truth) * 128 < truth,
                "{name}: the quantile at {bp} bp is {truth}, and the histogram says {said}"
            );
            worst = worst.max((said - truth) as f64 / truth as f64);
        }
        assert!(
            said <= *sorted.last().unwrap(),
            "{name}: never above the largest sample"
        );
    }
    // The quantiles are in order.
    let mut in_order = QUANTILES;
    in_order.sort_unstable();
    let said: Vec<u64> = in_order
        .iter()
        .map(|bp| histogram.quantile(*bp).unwrap())
        .collect();
    assert!(
        said.windows(2).all(|pair| pair[0] <= pair[1]),
        "{name}: {said:?}"
    );

    // Two halves merged are the whole; written and read back, the same.
    let (mut a, mut b) = (Histogram::new(), Histogram::new());
    for (index, sample) in samples.iter().enumerate() {
        if index % 2 == 0 {
            a.record(*sample);
        } else {
            b.record(*sample);
        }
    }
    a.merge(&b);
    assert_eq!(a, histogram, "{name}: merged");
    let written = serde_json::to_string(&histogram).unwrap();
    assert_eq!(
        serde_json::from_str::<Histogram>(&written).unwrap(),
        histogram,
        "{name}"
    );
    worst
}

#[test]
fn quantiles_stay_within_the_bucket_error_over_a_hundred_thousand_samples() {
    let mut rng = Rng::new(Seed::new(0x4157));
    let mut draw = |f: &mut dyn FnMut(&mut Rng) -> u64| -> Vec<u64> {
        (0..SAMPLES).map(|_| f(&mut rng)).collect()
    };
    let distributions: Vec<(&str, Vec<u64>)> = vec![
        // Waits of milliseconds to days, every scale as likely.
        (
            "log-uniform, 1 ms to 30 days",
            draw(&mut |rng| rng.log_uniform(1, HISTOGRAM_MAX)),
        ),
        // Queue waits: exponential, mean ten minutes.
        (
            "exponential, mean 10 min",
            draw(&mut |rng| exp_gap(rng, 600_000)),
        ),
        // Evenly over a range whose buckets are wide.
        ("uniform, 0 to 1 h", draw(&mut |rng| rng.below(3_600_001))),
        // All below 256: every bucket holds one value.
        ("uniform, 0 to 255", draw(&mut |rng| rng.below(256))),
        // Two humps far apart, as a preempted class has.
        (
            "bimodal, seconds and hours",
            draw(&mut |rng| {
                if rng.bernoulli_bp(7_000) {
                    1_000 + rng.below(4_000)
                } else {
                    3_600_000 + rng.below(36_000_000)
                }
            }),
        ),
        // One value, over and over; and one that is not a bucket's
        // first.
        ("constant", draw(&mut |_| 1_234_567)),
        // A heavy tail: most small, a few enormous.
        (
            "heavy tail",
            draw(&mut |rng| {
                let scale = 1 << rng.below(31);
                rng.below(scale) + 1
            }),
        ),
        // At the edges of the buckets: powers of two, and one less.
        (
            "bucket edges",
            draw(&mut |rng| {
                let power = 1_u64 << (8 + rng.below(23));
                power - rng.below(2)
            }),
        ),
        // Past the end of the range.
        (
            "up to 60 days",
            draw(&mut |rng| rng.below(2 * HISTOGRAM_MAX)),
        ),
    ];
    for (name, samples) in &distributions {
        assert_eq!(samples.len(), SAMPLES);
        let worst = check(name, samples);
        println!(
            "histogram: {name}: {SAMPLES} samples, {} quantiles, worst relative error {:.5} \
             (bound 1/128 = {:.5})",
            QUANTILES.len(),
            worst,
            1.0 / 128.0
        );
        assert!(worst < 1.0 / 128.0);
    }
    // All of them together, in one histogram.
    let all: Vec<u64> = distributions
        .iter()
        .flat_map(|(_, samples)| samples.iter().copied())
        .collect();
    check("all together", &all);
}

/// One GPU, the plain way: what it is in every millisecond.
#[derive(Clone, Copy, Default)]
struct Ticked {
    down: bool,
    held: bool,
    running: bool,
    free_ms: u64,
    allocated_ms: u64,
    down_ms: u64,
    running_ms: u64,
}

impl Ticked {
    fn tick(&mut self, ms: u64) {
        for _ in 0..ms {
            if self.down {
                self.down_ms += 1;
            } else if self.held {
                self.allocated_ms += 1;
                self.running_ms += u64::from(self.running);
            } else {
                self.free_ms += 1;
            }
        }
    }
}

#[test]
fn the_time_of_every_gpu_adds_up_whatever_happens_to_it() {
    const GPUS: usize = 12;
    let holds = [Hold::None, Hold::Starting, Hold::Running, Hold::Releasing];
    let mut total_transitions = 0;
    for seed in 0..500 {
        let mut rng = Rng::new(Seed::new(seed));
        let mut metrics = Metrics::new(GPUS);
        let mut reference = [Ticked::default(); GPUS];
        let mut now = 0_u64;
        let transitions = 20 + rng.below(200);
        for _ in 0..transitions {
            // Often nothing passes between two changes.
            let step = if rng.bernoulli_bp(3_000) {
                0
            } else {
                rng.below(50)
            };
            for gpu in &mut reference {
                gpu.tick(step);
            }
            now += step;
            let gpu = rng.below(GPUS as u64) as usize;
            if rng.bernoulli_bp(6_000) {
                let hold = *rng.pick(&holds).unwrap();
                metrics.set_hold(GpuId::new(gpu as u32), hold, now);
                reference[gpu].held = hold != Hold::None;
                reference[gpu].running = hold == Hold::Running;
            } else {
                let down = rng.bernoulli_bp(5_000);
                metrics.set_down(GpuId::new(gpu as u32), down, now);
                reference[gpu].down = down;
            }
            total_transitions += 1;
            // The books are right at every moment, not only at the end.
            if rng.bernoulli_bp(1_000) {
                let mut early = metrics.clone();
                early.advance(now);
                assert!(early.conservation().holds(), "seed {seed} at {now}");
            }
        }
        let tail = rng.below(100);
        for gpu in &mut reference {
            gpu.tick(tail);
        }
        now += tail;
        metrics.advance(now);

        let conservation = metrics.conservation();
        assert!(conservation.holds(), "seed {seed}: {conservation:?}");
        assert_eq!(
            conservation.expected(),
            GPUS as u128 * u128::from(now),
            "seed {seed}"
        );
        let sum = |part: fn(&Ticked) -> u64| reference.iter().map(part).sum::<u64>();
        assert_eq!(
            (
                conservation.free_ms,
                conservation.allocated_ms,
                conservation.down_ms
            ),
            (
                sum(|gpu| gpu.free_ms),
                sum(|gpu| gpu.allocated_ms),
                sum(|gpu| gpu.down_ms)
            ),
            "seed {seed}"
        );
        assert_eq!(
            metrics.running_gpu_ms(),
            sum(|gpu| gpu.running_ms),
            "seed {seed}"
        );
        assert_eq!(
            metrics.healthy_gpu_ms(),
            sum(|gpu| gpu.free_ms) + sum(|gpu| gpu.allocated_ms),
            "seed {seed}"
        );
        // And every GPU is where the reference has it.
        for (gpu, ticked) in reference.iter().enumerate() {
            let (hold, down) = metrics.gpu(GpuId::new(gpu as u32)).unwrap();
            assert_eq!((hold != Hold::None, down), (ticked.held, ticked.down));
        }
    }
    println!(
        "conservation: 500 histories of {GPUS} GPUs, {total_transitions} transitions, held \
         against a reference that ticks every millisecond: free + allocated + down = GPUs x \
         time in every one"
    );
}
