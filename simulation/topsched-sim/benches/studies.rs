//! The studies' benchmark: how long a sweep takes at the size it is
//! used at.
//!
//! ```text
//! cargo bench -p topsched-sim --bench studies
//! ```
//!
//! Run by `cargo bench`, it sweeps the reference grid — four loads by
//! four policies on `nvl72-mixed`, five seeds each, six hours a run:
//! eighty runs — on eight threads, and prints how long that took and
//! what came of it. Run any other way — `cargo test --all-targets`
//! runs it without `--bench` — it sweeps the same grid with one seed
//! for half an hour a run, to show that it still works.
//!
//! There is no harness: what is measured is one wall time, and a
//! timer measures it.

use std::time::Instant;

use topsched_sim::prelude::*;

#[path = "support/reference_grid.rs"]
mod reference_grid;

use reference_grid::reference_grid;

const HOUR_MS: u64 = 60 * 60 * 1_000;
const THREADS: usize = 8;

fn main() {
    let full = std::env::args().any(|arg| arg == "--bench");
    let grid = if full {
        reference_grid(6 * HOUR_MS, 5)
    } else {
        reference_grid(HOUR_MS / 2, 1)
    };
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let begun = Instant::now();
    let report = Sweep::run(&grid, THREADS).expect("the reference grid runs");
    let took = begun.elapsed();
    let runs = report.cells.len() * report.seeds.len();
    println!(
        "studies: {} cells x {} seeds = {runs} runs of {} h of nvl72-mixed in {:.1} s on \
         {THREADS} threads ({cores} cores): {:.1} s a run; {} violations",
        report.cells.len(),
        report.seeds.len(),
        grid.base.horizon_ms as f64 / HOUR_MS as f64,
        took.as_secs_f64(),
        took.as_secs_f64() / runs as f64,
        report.violations(),
    );
    println!("cell, offered load, utilisation (median), wait p99 of the normal class with those still waiting (median)");
    for cell in &report.cells {
        let median = |metric: &str| {
            cell.measured
                .median(metric)
                .map_or_else(|| "-".to_owned(), |value| value.to_string())
        };
        println!(
            "  {}: offered {} bp, utilisation {} bp, wait {} ms",
            cell.label(),
            cell.offered_bp,
            median("utilisation_bp"),
            median("wait_censored_p99_ms.normal"),
        );
    }
    let curves = report
        .curves(XAxis::OfferedBp, "utilisation_bp")
        .expect("the grid has a load axis");
    assert_eq!(curves.len(), 4, "one line a policy");
    assert_eq!(runs, if full { 80 } else { 16 });
}
