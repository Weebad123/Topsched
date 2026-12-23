//! The grid the studies' benchmark and its timed test run: four loads
//! by four policies on the bundled `nvl72-mixed` scenario.

use topsched_sim::prelude::*;

/// The loads: a quarter of what `nvl72-mixed` says to all of it. As
/// written the scenario offers its cluster about twice what it has in
/// six hours, so these run from half the cluster's worth to twice it.
pub const LOADS_BP: [u32; 4] = [2_500, 5_000, 7_500, 10_000];

/// The policies, each by its name.
pub fn policies() -> Vec<(String, PolicySource)> {
    [
        ("default", ""),
        ("no-backfill", "backfill_enabled = false"),
        ("no-preemption", "preemption_enabled = false"),
        ("no-reservations", "reservations_enabled = false"),
    ]
    .into_iter()
    .map(|(name, toml)| {
        let source = if toml.is_empty() {
            PolicySource::Default
        } else {
            PolicySource::Toml(toml.to_owned())
        };
        (name.to_owned(), source)
    })
    .collect()
}

/// The 4 × 4 grid of loads and policies on `nvl72-mixed`, for
/// `horizon_ms`, with `seeds` seeds counted from 1.
pub fn reference_grid(horizon_ms: u64, seeds: u64) -> Grid {
    let mut base = Catalog::builtin()
        .load("nvl72-mixed", &Overrides::default())
        .expect("nvl72-mixed is bundled");
    base.horizon_ms = horizon_ms;
    Grid::new(
        base,
        vec![
            Axis::LoadScaleBp(LOADS_BP.to_vec()),
            Axis::Policy(policies()),
        ],
        (1..=seeds).map(Seed::new).collect(),
    )
}
