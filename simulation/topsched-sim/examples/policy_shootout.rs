//! Three policies on the same days: which is better, and is it more
//! than chance?
//!
//! ```text
//! cargo run --release --example policy_shootout -p topsched-sim
//! ```
//!
//! It compares three variants of the policy —
//!
//! * `default`: the scheduler's own;
//! * `topology-blind`: the weights of hops, of crossings of
//!   oversubscribed links and of rail misalignment at nothing;
//! * `pack-heavy`: the weight of fragmentation doubled —
//!
//! on two bundled scenarios, `fragmentation-trap` and `nvl72-mixed`,
//! with ten seeds each for six simulated hours. Every variant meets
//! the same days: with one seed, the same workloads at the same times
//! and the same faults. It prints each comparison as Markdown, and
//! under it one line a metric and variant: what the sign test says of
//! the variant against the default, at the 5 % level.
//!
//! `nvl72-mixed` asks for about twice what its cluster has, and its
//! thirty runs take a few minutes.

use serde_json::json;

use topsched_sim::prelude::*;

const HOUR_MS: u64 = 60 * 60 * 1_000;

fn variants() -> Result<Vec<(String, Variant)>, SimError> {
    Ok(vec![
        ("default".to_owned(), Variant::overrides(json!({}))?),
        (
            "topology-blind".to_owned(),
            Variant::overrides(json!({
                "weight_scale_bp": { "hops": 0, "oversub-crossings": 0, "rail-misalignment": 0 }
            }))?,
        ),
        (
            "pack-heavy".to_owned(),
            Variant::overrides(json!({ "weight_scale_bp": { "fragmentation": 20_000 } }))?,
        ),
    ])
}

fn main() -> Result<(), SimError> {
    let catalog = Catalog::builtin();
    let overrides = Overrides {
        horizon_ms: Some(6 * HOUR_MS),
        ..Overrides::default()
    };
    let seeds: Vec<Seed> = (1..=10).map(Seed::new).collect();
    for scenario in ["fragmentation-trap", "nvl72-mixed"] {
        let base = catalog.load(scenario, &overrides)?;
        let report = Comparison::new(base, variants()?, seeds.clone())?.run()?;
        println!("{}", report.to_markdown());

        println!("## Verdicts on {scenario}\n");
        for metric in &report.metrics {
            for delta in &metric.against_baseline {
                println!(
                    "{}: {} is {} against default ({} wins, {} losses, {} ties over {} seeds)",
                    metric.metric,
                    delta.variant,
                    delta.verdict.as_str(),
                    delta.wins,
                    delta.losses,
                    delta.ties,
                    delta.pairs,
                );
            }
        }
        println!();
    }
    Ok(())
}
