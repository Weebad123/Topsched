//! How long the model takes on a large cluster.
//!
//! `cargo bench -p topsched-viz` measures, on an HGX SuperPOD of 80
//! scalable units — 20 480 GPUs — at 70 % occupancy with 2 000
//! allocations:
//!
//! * `model/layout_new`: [`Layout::new`], once per topology;
//! * `model/frame_build`: [`Frame::build`], once per moment shown.
//!
//! Run any other way (`cargo test --benches`), it goes through the
//! same code once on a small cluster and measures nothing.

#![allow(missing_docs)]

#[path = "support/cluster.rs"]
mod cluster;

use std::hint::black_box;
use std::time::{Duration, Instant};

use topsched_viz::model::{Frame, JobSlots, Layout};

/// Runs `routine` `runs` times and prints the fastest, the median and
/// the slowest.
fn measure<T>(name: &str, runs: usize, mut routine: impl FnMut() -> T) {
    let mut times: Vec<Duration> = (0..runs)
        .map(|_| {
            let start = Instant::now();
            black_box(routine());
            start.elapsed()
        })
        .collect();
    times.sort_unstable();
    println!(
        "{name:<24} min {:>10.3?}  median {:>10.3?}  max {:>10.3?}  ({runs} runs)",
        times[0],
        times[runs / 2],
        times[runs - 1],
    );
}

fn main() {
    let measured = std::env::args().any(|argument| argument == "--bench");
    let (sus, allocations, runs) = if measured {
        (cluster::BENCH_SUS, cluster::BENCH_ALLOCATIONS, 50)
    } else {
        (2, 60, 1)
    };
    let topology = cluster::hgx(sus);
    let input = cluster::occupied(&topology, allocations);
    println!(
        "hgx_superpod num_sus={sus}: {} GPUs, {} allocations",
        topology.gpu_count(),
        input.allocations.len(),
    );

    // Group 1: the model.
    measure("model/layout_new", runs.min(10), || {
        Layout::new(topology.clone())
    });
    let layout = Layout::new(topology.clone());
    let mut slots = JobSlots::new();
    measure("model/frame_build", runs, || {
        Frame::build(&layout, &input, &mut slots)
    });
    let frame = Frame::build(&layout, &input, &mut slots);
    let counts = frame.counts();
    assert_eq!(
        counts.occupied() as usize,
        topology.gpu_count() * 7 / 10 / 4 * 4,
        "70 % of the GPUs are held"
    );
}
