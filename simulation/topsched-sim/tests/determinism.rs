//! Determinism across the ways of running the same thing.
//!
//! * **One suite, three ways**: the smoke suite on one thread, on
//!   eight, and in another process — this test binary, run again as a
//!   child that prints the suite's canonical JSON. The three are the
//!   same, byte for byte.
//! * **Replay**: twenty seeds of `nvl72-mixed`, each run, written down
//!   as a replay file, read back and replayed: no divergence.
//! * **The testkit's reproduction**: a property run over fifty seeds
//!   of `starvation-trap` that holds each run to the standard sets of
//!   invariants passes; and the command it would print for a seed
//!   that failed runs that seed again, and no other, to the same
//!   event log.
//!
//! Everything here is written against `topsched_sim` alone.
//!
//! ```text
//! cargo test --release -p topsched-sim --test determinism -- --nocapture
//! ```
//!
//! The replays are of six hours each in an optimised build, and of one
//! hour in an unoptimised one.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::{Mutex, MutexGuard, PoisonError};

use topsched_sim::prelude::*;
use topsched_sim::simulator::replay::digest;

const HOUR_MS: u64 = 60 * 60 * 1_000;

/// Set, to a number of threads, in the child process: the test of the
/// suite then runs the suite on so many threads and prints its
/// canonical JSON between the two marks.
const CHILD_ENV: &str = "TOPSCHED_SIM_PRINT_SUITE_JSON";
const BEGIN: &str = "<<<suite-json";
const END: &str = "suite-json>>>";

/// The name of the test of the suite, which the child is told to run.
const SUITE_TEST: &str = "a_suite_is_the_same_on_one_thread_on_eight_and_in_another_process";

/// The name of the test of the property run, which its repro line
/// names.
const PROPERTY_TEST: &str =
    "fifty_seeds_of_the_starvation_trap_hold_and_a_repro_line_reruns_its_seed";

/// Held by a test while it runs simulations.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The smoke suite's deterministic section, run on `threads` threads.
fn suite_json(threads: usize) -> String {
    let catalog = Catalog::builtin();
    let suite = Suite::smoke(&catalog).unwrap();
    run_suite(&suite, &catalog, threads, None)
        .unwrap()
        .deterministic_json()
}

#[test]
fn a_suite_is_the_same_on_one_thread_on_eight_and_in_another_process() {
    // The child: run, print, and no more.
    if let Ok(threads) = std::env::var(CHILD_ENV) {
        let threads: usize = threads.parse().expect("a number of threads");
        println!("{BEGIN}{}{END}", suite_json(threads));
        return;
    }
    let _alone = alone();
    let one = suite_json(1);
    let eight = suite_json(8);

    // This binary again, in a process of its own, with nothing shared
    // but the code: this test alone, told to print.
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", SUITE_TEST, "--nocapture", "--test-threads", "1"])
        .env(CHILD_ENV, "3")
        .output()
        .expect("the test binary runs again");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "the child failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let child = stdout
        .split_once(BEGIN)
        .and_then(|(_, rest)| rest.split_once(END))
        .map(|(json, _)| json)
        .unwrap_or_else(|| panic!("the child printed no suite:\n{stdout}"));

    assert_eq!(eight, one, "eight threads and one");
    assert_eq!(child, one, "another process and this one");
    // It is a suite's worth: every smoke scenario, with its runs.
    let read: serde_json::Value = serde_json::from_str(&one).unwrap();
    assert_eq!(read["suite"], "smoke");
    let entries = read["entries"].as_array().unwrap();
    assert_eq!(
        entries.len(),
        Catalog::builtin().list(Some(Tag::Smoke)).len()
    );
    assert_eq!(read["violations"], 0);
    println!(
        "smoke suite: {} entries, {} bytes of canonical JSON, the same on 1 thread, on 8 and \
         in a child process on 3",
        entries.len(),
        one.len()
    );
}

#[test]
fn twenty_replay_files_of_nvl72_mixed_replay_without_a_divergence() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    let _alone = alone();
    let horizon = if cfg!(debug_assertions) {
        HOUR_MS
    } else {
        6 * HOUR_MS
    };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("determinism-replays");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let catalog = Catalog::builtin();
    let seeds: Vec<Seed> = (1..=20).map(Seed::new).collect();

    // Seed by seed, a few at a time: run, write the file, read it,
    // replay.
    let next = std::sync::atomic::AtomicUsize::new(0);
    // Per seed: its events, its checkpoints, and what the replay said.
    type Replayed = (Seed, u64, usize, Result<(), SimError>);
    let done: Mutex<Vec<Replayed>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(seed) =
                    seeds.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    let overrides = Overrides {
                        seed: Some(*seed),
                        horizon_ms: Some(horizon),
                        ..Overrides::default()
                    };
                    let scenario = catalog.load("nvl72-mixed", &overrides).unwrap();
                    let result = Runner::new(scenario.clone()).unwrap().run().unwrap();
                    let path = dir.join(format!("nvl72-mixed-{seed}.replay.json"));
                    ReplayFile::new(&scenario, &result)
                        .unwrap()
                        .save(&path)
                        .unwrap();
                    drop(result);
                    // From the file alone.
                    let file = ReplayFile::load(&path).unwrap();
                    assert_eq!(file.seed, *seed);
                    let checkpoints = file.checkpoints.len();
                    let verified = Replayer::verify(&file);
                    done.lock()
                        .unwrap()
                        .push((*seed, file.event_count, checkpoints, verified));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(seed, ..)| seed.get());
    let divergences: Vec<String> = done
        .iter()
        .filter_map(|(seed, _, _, verified)| {
            verified
                .as_ref()
                .err()
                .map(|error| format!("seed {seed}: {error}"))
        })
        .collect();
    let events: u64 = done.iter().map(|(_, events, ..)| events).sum();
    let checkpoints: usize = done.iter().map(|(_, _, checkpoints, _)| checkpoints).sum();
    println!(
        "replay: {} replay files of nvl72-mixed at {} h, {events} events and {checkpoints} \
         checkpoints replayed: {} divergences",
        done.len(),
        horizon / HOUR_MS,
        divergences.len()
    );
    assert_eq!(done.len(), 20);
    assert_eq!(divergences, Vec::<String>::new());
    assert!(checkpoints >= 20 && events > 20 * 500);
}

/// One case of the property: `starvation-trap` with `seed` for two
/// hours, every event of it, held to the standard sets of invariants
/// — as it goes, by the runner, and at its end, here. Returns the
/// digest of its event log.
fn starvation_trap(seed: Seed) -> Result<u64, Failure> {
    let overrides = Overrides {
        seed: Some(seed),
        horizon_ms: Some(2 * HOUR_MS),
        ..Overrides::default()
    };
    let scenario = Catalog::builtin()
        .load("starvation-trap", &overrides)
        .map_err(|error| Failure::because(error.to_string()))?;
    let mut runner = Runner::new(scenario).map_err(|error| Failure::because(error.to_string()))?;
    while runner
        .advance()
        .map_err(|error| Failure::because(error.to_string()))?
        .is_some()
    {}
    // The state and the store as the run leaves them.
    let world = runner.world();
    let mut found = InvariantSet::<StateSubject<'_>>::standard().check(&world.state_subject());
    found.extend(InvariantSet::<StoreSubject<'_>>::standard().check(&world.store_subject()));
    // What the runner found on the way, and in the log at the end.
    let result = runner
        .finish()
        .map_err(|error| Failure::because(error.to_string()))?;
    found.extend(result.violations.iter().cloned());
    Failure::check(found)?;
    Ok(digest(result.event_log.entries()))
}

#[test]
fn fifty_seeds_of_the_starvation_trap_hold_and_a_repro_line_reruns_its_seed() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    let _alone = alone();
    // The digest of every seed's log, as the property runs.
    let digests: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
    let property = |seed: Seed, _: &mut Rng| {
        let digest = starvation_trap(seed)?;
        digests.lock().unwrap().insert(seed.get(), digest);
        Ok(())
    };
    // Fifty seeds, whatever the environment says.
    let report = PropertyRun::new("topsched-sim", PROPERTY_TEST)
        .seeds(50)
        .env(|_| None)
        .try_run(property);
    println!("{}", report.summary());
    assert!(report.passed(), "{}", report.summary());
    assert_eq!(report.seeds.len(), 50);
    let first = digests.lock().unwrap().clone();
    assert_eq!(first.len(), 50);
    // Fifty seeds, fifty runs of their own.
    let distinct: std::collections::BTreeSet<u64> = first.values().copied().collect();
    assert_eq!(distinct.len(), 50);

    // The line the harness prints for a seed that fails: what it would
    // have one run, for seed 37.
    let forced = Seed::new(37);
    let line = ReproLine::new(forced, PROPERTY_TEST, "topsched-sim").to_string();
    assert_eq!(
        line,
        format!(
            "TOPSCHED_SEED=0x0000000000000025 cargo test -p topsched-sim {PROPERTY_TEST} -- \
             --nocapture"
        )
    );
    // Its command names this package and this test, which is here.
    let this_file =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/determinism.rs"))
            .unwrap();
    assert!(this_file.contains(&format!("fn {PROPERTY_TEST}()")));
    // And its environment, given to the same property run, makes it
    // that seed alone: the identical case, to the same log.
    let (variable, value) = line
        .split(' ')
        .next()
        .and_then(|assignment| assignment.split_once('='))
        .map(|(variable, value)| (variable.to_owned(), value.to_owned()))
        .unwrap();
    assert_eq!(variable, "TOPSCHED_SEED");
    digests.lock().unwrap().clear();
    let again = PropertyRun::new("topsched-sim", PROPERTY_TEST)
        .seeds(50)
        .env(move |name| (name == variable).then(|| value.clone()))
        .try_run(property);
    assert!(again.passed());
    assert_eq!(again.seeds, [forced]);
    let rerun = digests.lock().unwrap().clone();
    assert_eq!(rerun.len(), 1);
    assert_eq!(rerun[&37], first[&37], "the forced seed's log");
    println!(
        "property run: 50 seeds of starvation-trap hold the standard invariants; the repro \
         line of seed {forced} reruns that seed alone, to the same event log (digest {:#018x})",
        rerun[&37]
    );
}
