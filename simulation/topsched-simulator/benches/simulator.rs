//! The simulator's benchmarks: how fast the event queue is, and how
//! long a scenario takes to read, check and fingerprint.
//!
//! ```text
//! cargo bench -p topsched-simulator --bench simulator
//! ```
//!
//! Run by `cargo bench`, each measure runs at full size and prints its
//! rate. Run any other way — `cargo test --all-targets` runs it without
//! `--bench` — it runs a little of each, to show it still works.
//!
//! There is no harness: what the simulator needs measured is a few
//! throughputs, and a timer and a loop measure them without bringing
//! in a framework.

use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use topsched_simulator::events::{EventQueue, SimEvent};
use topsched_simulator::scenario::Scenario;
use topsched_testkit::{Rng, Seed};

/// Runs `f` `rounds` times and returns the fastest round: a round can
/// only be slowed by what else the machine is doing.
fn fastest(rounds: u32, mut f: impl FnMut()) -> Duration {
    (0..rounds)
        .map(|_| {
            let begun = Instant::now();
            f();
            begun.elapsed()
        })
        .min()
        .unwrap_or_default()
}

/// A queue kept at about `pending` events: each step schedules one a
/// little ahead, often at the moment of the last taken, calls off one
/// in eight, and takes the next.
fn queue_churn(pending: u64, steps: u64) -> u64 {
    let mut rng = Rng::new(Seed::new(1));
    let mut queue = EventQueue::new();
    let mut ids = Vec::with_capacity(pending as usize);
    for n in 0..pending {
        ids.push(
            queue
                .schedule(rng.below(10_000), SimEvent::Arrival { index: n as u32 })
                .unwrap(),
        );
    }
    let mut taken = 0;
    for step in 0..steps {
        let now = queue.now();
        let at = if rng.bernoulli_bp(3_000) {
            now
        } else {
            now + rng.below(10_000)
        };
        let event = match step % 4 {
            0 => SimEvent::Fault { index: step as u32 },
            1 => SimEvent::Arrival { index: step as u32 },
            2 => SimEvent::Sample,
            _ => SimEvent::EngineWake,
        };
        let id = queue.schedule(at, event).unwrap();
        if step % 8 == 0 {
            let victim = ids[rng.below(ids.len() as u64) as usize];
            queue.cancel(victim);
        }
        let slot = rng.below(ids.len() as u64) as usize;
        ids[slot] = id;
        if let Some(next) = queue.peek_time() {
            if queue.pop_due(next).is_some() {
                taken += 1;
            }
        }
    }
    taken
}

fn main() {
    let full = std::env::args().any(|arg| arg == "--bench");
    let (steps, rounds) = if full { (2_000_000, 5) } else { (20_000, 1) };

    for pending in [1_000, 100_000] {
        let took = fastest(rounds, || {
            black_box(queue_churn(pending, steps));
        });
        let per_step = took.as_nanos() as f64 / steps as f64;
        println!(
            "event queue, {pending} pending: {steps} steps (schedule, take, a cancel in eight) \
             in {took:?}: {per_step:.0} ns a step, {:.2} M steps/s",
            1e3 / per_step
        );
    }

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("the bundled scenarios")
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "yaml"))
        .collect();
    paths.sort();
    let loads = if full { 200 } else { 2 };
    for path in paths {
        let took = fastest(rounds, || {
            for _ in 0..loads {
                let scenario = Scenario::load(&path).expect("a bundled scenario loads");
                black_box(scenario.fingerprint());
            }
        });
        println!(
            "scenario {}: load, validate and fingerprint in {:?}",
            path.file_stem().unwrap_or_default().to_string_lossy(),
            took / loads
        );
    }
}
