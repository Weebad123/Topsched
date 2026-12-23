//! Runs a scenario file and reports what came of it.
//!
//! ```text
//! cargo run --release -p topsched-simulator --example simulate -- <scenario.yaml> [--out <dir>] [--every-interval]
//! ```
//!
//! The scenario runs with the seed in its file, or with the one
//! `TOPSCHED_SEED` names if that is set: the command a report prints
//! to run a scenario again sets it. The report is printed as Markdown;
//! with `--out` it is also written to that directory, with the samples,
//! the event log and the replay file beside it. `--every-interval`
//! steps the engine at every cycle interval whether or not a cycle has
//! anything to decide.
//!
//! The process ends with 0 if no invariant was broken, with 1 if one
//! was, and with 2 if the scenario could not be run.

use std::process::ExitCode;

use topsched_simulator::prelude::*;
use topsched_simulator::topsched_testkit::seed::SEED_ENV;

fn run(args: &[String]) -> SimResultOf<bool> {
    let mut file = None;
    let mut out = None;
    let mut every_interval = false;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--out" => out = rest.next().cloned(),
            "--every-interval" => every_interval = true,
            other => file = Some(other.to_owned()),
        }
    }
    let Some(file) = file else {
        return Err(SimError::Io(
            "usage: simulate <scenario.yaml> [--out <dir>] [--every-interval]".into(),
        ));
    };
    let mut scenario = Scenario::load(&file)?;
    scenario.seed = Seed::from_env_or(&[SEED_ENV], scenario.seed);
    let mut runner = Runner::new(scenario.clone())?;
    if every_interval {
        runner = runner.step_every_interval();
    }
    let result = runner.run()?;
    let report = SimReport::from(&result, &scenario);
    println!("{}", report.to_markdown());
    if let Some(dir) = out {
        for path in report.write_all(&dir)? {
            eprintln!("wrote {}", path.display());
        }
    }
    Ok(result.violations.is_empty())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(2)
        }
    }
}
