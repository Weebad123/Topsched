//! How long the model takes on a large cluster, and what a day of it
//! weighs.
//!
//! `cargo bench -p topsched-viz` measures, on an HGX SuperPOD of 80
//! scalable units — 20 480 GPUs — at 70 % occupancy with 2 000
//! allocations:
//!
//! * `model/layout_new`: [`Layout::new`], once per topology;
//! * `model/frame_build`: [`Frame::build`], once per moment shown;
//! * `history/push`: [`History::push`], for every frame of a virtual
//!   day at a frame a virtual second — 86 400 frames, a job ending
//!   and another starting in its place every four seconds on average;
//! * `history/memory`: what the history of that day weighs by its own
//!   count, and how much of the day it kept under its cap;
//! * `history/get`: [`History::get`], at 500 moments of the day.
//!
//! * `export/dot_domains`: the cluster as Graphviz DOT at the Domains
//!   level, with one job picked out, and its size;
//! * `export/occupancy_text`: the occupancy of every NVLink domain as
//!   a text heatmap;
//! * `export/placement_svg`: one job on its block as SVG, and its
//!   size;
//! * `export/frame_json`: the Cluster zoom of the frame as canonical
//!   JSON.
//!
//! The second group builds every frame of the day, which takes a few
//! minutes. Run any other way (`cargo test --benches`), the benchmark
//! goes through the same code on a small cluster for two virtual
//! minutes and measures nothing.

#![allow(missing_docs)]

#[path = "support/cluster.rs"]
mod cluster;

use std::hint::black_box;
use std::time::{Duration, Instant};

use topsched_testkit::{Rng, Seed};
use topsched_viz::export::dot::{topology_dot, DotLevel, DotOpts};
use topsched_viz::export::heatmap::occupancy_grid;
use topsched_viz::export::json::{canonical, frame_json};
use topsched_viz::export::svg::placement_svg;
use topsched_viz::model::{Frame, History, JobSlots, Layout, Zoom};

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

    // Group 3: the exports, of the state the first group built. (Run
    // before the day of the second group, which takes minutes.)
    let job = input
        .allocations
        .values()
        .next()
        .expect("the cluster has allocations");
    let opts = DotOpts::at(DotLevel::Domains).highlighting(job);
    let exports = runs.min(20);
    measure("export/dot_domains", exports, || {
        topology_dot(&topology, &opts).expect("the Domains level has no limit")
    });
    measure("export/occupancy_text", exports, || {
        occupancy_grid(&layout, &frame).to_text()
    });
    measure("export/placement_svg", exports, || {
        placement_svg(&layout, &frame, job)
    });
    measure("export/frame_json", exports, || {
        canonical(&frame_json(&layout, &frame, Zoom::Cluster))
    });
    println!(
        "{:<24} Domains-level DOT {} bytes; placement SVG {} bytes",
        "export/size",
        topology_dot(&topology, &opts).map_or(0, |dot| dot.len()),
        placement_svg(&layout, &frame, job).len(),
    );

    // Group 2: the history of a day.
    let seconds = if measured { cluster::DAY_SECONDS } else { 120 };
    let mut day = cluster::Day::new(&topology, allocations);
    let mut slots = JobSlots::new();
    let mut history = History::default();
    let (mut building, mut pushing, mut slowest) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    for _ in 0..seconds {
        let start = Instant::now();
        let frame = Frame::build(&layout, day.next(), &mut slots);
        building += start.elapsed();
        let start = Instant::now();
        black_box(history.push(frame));
        let took = start.elapsed();
        pushing += took;
        slowest = slowest.max(took);
    }
    let frames = seconds as u32;
    println!(
        "{:<24} mean {:>10.3?}  max {:>10.3?}  ({seconds} frames, a virtual second apart; \
         building them took {:.3?} each)",
        "history/push",
        pushing / frames,
        slowest,
        building / frames,
    );
    println!(
        "{:<24} {:.1} MiB of a cap of {:.0} MiB: {} of {seconds} frames kept in {} keyframes, \
         {} dropped",
        "history/memory",
        history.size_estimate() as f64 / 1_048_576.0,
        history.cap_bytes as f64 / 1_048_576.0,
        history.len(),
        history.keyframes(),
        history.frames_dropped(),
    );
    assert!(history.size_estimate() <= history.cap_bytes || history.keyframes() == 1);
    let mut rng = Rng::new(Seed(1));
    let (first, kept) = (history.first_index() as u64, history.len() as u64);
    measure("history/get", 500, || {
        history.get((first + rng.below(kept)) as usize)
    });
}
