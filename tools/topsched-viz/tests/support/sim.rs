//! What the tests of the feeds share: a small scenario, and the
//! fingerprint two inputs of one moment are compared by.

#![allow(dead_code)]

use serde_json::json;

use topsched_testkit::invariants::canonical_json;
use topsched_viz::model::{Frame, FrameInput, JobSlots, Layout};
use topsched_viz::topsched_simulator::scenario::Scenario;

/// A scalable unit of 256 GPUs for `minutes` minutes: gangs and
/// services about every twenty seconds on top of background jobs,
/// with faults and repairs, a cycle every ten seconds and a sample
/// every minute.
pub fn scenario(seed: u64, minutes: u64) -> Scenario {
    let text = format!(
        r#"
name: feed
description: "A scalable unit, watched."
seed: {seed}
horizon_ms: {horizon}
cluster: {{ preset: hgx-su }}
background: {{ target_bp: 3000, pattern: uniform, runtime: {{ lo: 120000, hi: 900000 }} }}
workloads:
  synthetic:
    dist:
      training_bp: 8000
      size: {{ pow2: {{ min_exp: 0, max_exp: 5, weights: [4, 4, 4, 3, 2, 1] }} }}
      runtime_ms: {{ lo: 60000, hi: 600000 }}
      inference: {{ replicas: [1, 3], tp_choices: [1, 2, 4] }}
      spares_bp: 0
    arrivals: {{ poisson: {{ mean_gap_ms: 20000 }} }}
faults:
  model:
    rate_per_million_gpu_hours: 200000
    correlated_bp: 1000
    repair_after_ms: {{ lo: 60000, hi: 300000 }}
jobs: {{ checkpoint_every_ms: 120000, checkpoint_cost_ms: 5000, restore_cost_ms: 10000, startup_ms: 5000 }}
engine: {{ cycle_interval_ms: 10000, min_gap_ms: 2000 }}
metrics: {{ sample_every_ms: 60000 }}
"#,
        horizon = minutes * 60_000,
    );
    Scenario::from_yaml_str(&text).unwrap()
}

/// Everything of `input` that a frame is made of, written out the
/// same way every time: the frame it builds — with slots given out
/// afresh, so that they do not depend on what was built before — and
/// the scheduler's records behind it.
pub fn fingerprint(layout: &Layout, input: &FrameInput) -> String {
    let frame = Frame::build(layout, input, &mut JobSlots::new());
    let health = input
        .health
        .as_ref()
        .map(|records| records.values().collect::<Vec<_>>());
    canonical_json(&json!({
        "frame": frame,
        "allocations": &*input.allocations,
        "reservations": &*input.reservations,
        "decisions": &*input.decisions,
        "health": health,
    }))
}
