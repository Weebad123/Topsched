//! A first run: one bundled scenario, watched as it goes, and its
//! report.
//!
//! ```text
//! cargo run --release --example quickstart -p topsched-sim
//! ```
//!
//! It loads `nvl72-mixed` from the catalogue — two scalable units of
//! NVL72 racks under a mixed load of training gangs and inference
//! services — with its horizon set to two hours, runs it with an
//! observer that prints a line every ten simulated minutes, prints
//! the summary as Markdown, and writes the full report — JSON,
//! Markdown, the samples as CSV, the event log and the replay file —
//! to a temporary directory whose path it prints.

use topsched_sim::prelude::*;

const MINUTE_MS: u64 = 60 * 1_000;

/// Prints a line every ten simulated minutes: the cluster as the last
/// sample had it, and what the scheduler has decided so far.
#[derive(Default)]
struct Progress {
    /// The next time a line is due.
    next_ms: u64,
    /// The last sample of the cluster.
    last: Option<Sample>,
    placed: u64,
    events: u64,
}

impl Observer for Progress {
    fn on_event(&mut self, time_ms: u64, _event: &SimEvent) {
        self.events += 1;
        if time_ms < self.next_ms {
            return;
        }
        self.next_ms = (time_ms / (10 * MINUTE_MS) + 1) * 10 * MINUTE_MS;
        let (running, total, waiting) = self.last.as_ref().map_or((0, 0, 0), |sample| {
            (
                sample.gpus_running,
                sample.gpus_total,
                sample.pending.values().sum::<u32>(),
            )
        });
        println!(
            "[{:02}:{:02}] {running} of {total} GPUs running, {waiting} workloads waiting, {} \
             placed so far, {} events",
            time_ms / (60 * MINUTE_MS),
            time_ms / MINUTE_MS % 60,
            self.placed,
            self.events,
        );
    }

    fn on_decision(&mut self, record: &DecisionRecord) {
        if matches!(record.kind, DecisionKind::Placed | DecisionKind::Backfilled) {
            self.placed += 1;
        }
    }

    fn on_sample(&mut self, _time_ms: u64, sample: &Sample) {
        self.last = Some(sample.clone());
    }
}

fn main() -> Result<(), SimError> {
    // 1. The scenario, from the catalogue, for two hours.
    let catalog = Catalog::builtin();
    let overrides = Overrides {
        horizon_ms: Some(2 * 60 * MINUTE_MS),
        ..Overrides::default()
    };
    let scenario = catalog.load("nvl72-mixed", &overrides)?;
    println!(
        "Running {} with seed {} for two simulated hours.\n",
        scenario.name, scenario.seed
    );

    // 2. Run it, watched.
    let result = Runner::new(scenario.clone())?
        .observer(Box::new(Progress::default()))
        .run()?;

    // 3. The summary.
    let report = SimReport::from(&result, &scenario);
    println!("\n{}", report.to_markdown());

    // 4. Everything, in a directory of its own.
    let dir = std::env::temp_dir().join(format!("topsched-quickstart-{}", std::process::id()));
    let written = report.write_all(&dir)?;
    println!("The full report is in {}:", dir.display());
    for path in written {
        println!("  {}", path.display());
    }
    Ok(())
}
