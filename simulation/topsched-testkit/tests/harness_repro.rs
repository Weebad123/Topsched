//! The harness: which seeds it runs, what it leaves when a property
//! fails, and that every failure it reports comes back when its
//! [`ReproLine`] is run.
//!
//! The property the failures come from has a bug planted in it that
//! shows for a few seeds of every hundred. `planted_overlap_property`
//! is that property as a test of its own: it fails by design, so it is
//! ignored, and it is what the repro lines name. The test of the repro
//! lines runs each line as the command it is — `cargo test` and all —
//! with `--ignored` added because the test it names is.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use topsched_testkit::harness::{
    default_failure_dir, Failure, PropertyRun, RunReport, FAILURE_DIR, PANICKED, SEEDS_ENV,
};
use topsched_testkit::invariants::{Severity, Violation};
use topsched_testkit::seed::SEED_ENV;
use topsched_testkit::{ReproLine, Rng, Seed};

const PACKAGE: &str = "topsched-testkit";
const PLANTED: &str = "planted_overlap_property";

/// The seeds the planted property is run for.
const SEEDS: u64 = 16;

/// A property with a bug planted: it draws eight GPUs of 64 for each
/// of two jobs and "finds" a violation when the two draws have two or
/// more GPUs in common. What it reports is made of what it drew,
/// so a reproduction that drew anything else would say something else.
fn planted(seed: Seed, rng: &mut Rng) -> Result<(), Failure> {
    let a: BTreeSet<u64> = rng.sample_distinct(64, 8).into_iter().collect();
    let b: BTreeSet<u64> = rng.sample_distinct(64, 8).into_iter().collect();
    let both: Vec<u64> = a.intersection(&b).copied().collect();
    if both.len() < 2 {
        return Ok(());
    }
    let mut violation = Violation::new(
        "planted_no_overlap",
        Severity::Safety,
        format!("seed {seed}: jobs a and b both hold GPUs {both:?}"),
    );
    for gpu in &both {
        violation = violation.about(format!("gpu/{gpu}"));
    }
    Err(Failure::new(vec![violation])
        .with_artefact(&serde_json::json!({ "a": a, "b": b, "both": both })))
}

/// The planted property, as the test a [`ReproLine`] names. It fails
/// for the seeds the bug shows for.
#[test]
#[ignore = "fails by design: it is what the repro lines of the harness tests run"]
fn planted_overlap_property() {
    PropertyRun::new(PACKAGE, PLANTED).seeds(SEEDS).run(planted);
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("harness-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// The seed a repro line sets, read from its text.
fn seed_of(line: &str) -> String {
    let rest = line
        .strip_prefix(&format!("{SEED_ENV}="))
        .unwrap_or_else(|| panic!("{line} sets {SEED_ENV}"));
    rest.split(' ').next().unwrap().to_owned()
}

/// Runs `line` as the shell command it is, with ` --ignored` added,
/// and returns whether it succeeded and what it printed.
#[cfg(unix)]
fn run_line(line: &str) -> (bool, String) {
    let mut command = std::process::Command::new("sh");
    command.arg("-c").arg(format!("{line} --ignored"));
    // What was set for this run must not reach the one that is
    // started: its seeds are the line's.
    command.env_remove(SEEDS_ENV).env_remove("UPDATE_GOLDEN");
    // `cargo` is found where the cargo that runs this test is.
    if let Some(cargo) = std::env::var_os("CARGO") {
        if let Some(bin) = Path::new(&cargo).parent() {
            let mut path = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
                .collect::<Vec<_>>();
            path.insert(0, bin.to_owned());
            command.env("PATH", std::env::join_paths(path).unwrap());
        }
    }
    let output = command.output().expect("the shell runs");
    let printed = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output.status.success(), printed)
}

#[test]
fn every_reported_failure_is_reproduced_by_its_repro_line() {
    let dir = scratch("repro");
    let run = || {
        PropertyRun::new(PACKAGE, PLANTED)
            .seeds(SEEDS)
            .failure_dir(&dir)
    };
    // The first run: whatever is set outside, these are its seeds.
    let report = run().env(|_| None).try_run(planted);
    assert_eq!(report.seeds.len() as u64, SEEDS);
    assert!(
        report.failures.len() >= 3,
        "the planted bug shows for at least three seeds: {}",
        report.summary()
    );
    let failing: BTreeSet<Seed> = report.failures.iter().map(|failed| failed.seed).collect();

    for failed in &report.failures {
        let line = failed.repro.to_string();
        assert_eq!(failed.repro, ReproLine::new(failed.seed, PLANTED, PACKAGE));
        let written = std::fs::read(failed.file.as_ref().unwrap()).unwrap();

        // 1. In this process: the run again, with the environment the
        //    line sets — and a count of seeds beside it, which a forced
        //    seed overrides.
        let set = seed_of(&line);
        let again = run()
            .env(move |var| match var {
                SEED_ENV => Some(set.clone()),
                SEEDS_ENV => Some("1000".to_owned()),
                _ => None,
            })
            .try_run(planted);
        assert_eq!(again.seeds, [failed.seed], "{line}");
        assert_eq!(again.failures.len(), 1, "{line}");
        let reproduced = &again.failures[0];
        assert_eq!(reproduced.failure, failed.failure, "{line}");
        assert_eq!(reproduced.repro, failed.repro);
        // The failure file is the same, byte for byte.
        assert_eq!(
            std::fs::read(reproduced.file.as_ref().unwrap()).unwrap(),
            written,
            "{line}"
        );
    }
    // And a seed that passed passes again.
    let passing = report
        .seeds
        .iter()
        .find(|seed| !failing.contains(seed))
        .unwrap();
    let set = passing.to_string();
    let again = run()
        .env(move |var| (var == SEED_ENV).then(|| set.clone()))
        .try_run(planted);
    assert_eq!(
        (again.seeds.as_slice(), again.passed()),
        (&[*passing][..], true)
    );

    // 2. As the command the line is. `cargo test` builds the profile
    //    the line names, the unoptimised one: under `--release` the
    //    lines are not run, so as not to build the crate a second
    //    time.
    #[cfg(unix)]
    if cfg!(debug_assertions) {
        let default_dir = default_failure_dir();
        for failed in &report.failures {
            let line = failed.repro.to_string();
            let (succeeded, printed) = run_line(&line);
            assert!(
                !succeeded,
                "{line} reproduces the failure, and so fails:\n{printed}"
            );
            // The same seed alone, the same violation, the same line.
            assert!(
                printed.contains(&format!("{PLANTED}: 1 of 1 seed(s) failed")),
                "{line}:\n{printed}"
            );
            for violation in &failed.failure.violations {
                assert!(printed.contains(&violation.message), "{line}:\n{printed}");
            }
            assert!(printed.contains(&line), "{line}:\n{printed}");
            // It left the same failure file, where failure files go.
            let left = default_dir.join(failed.file.as_ref().unwrap().file_name().unwrap());
            assert_eq!(
                std::fs::read(&left).unwrap(),
                std::fs::read(failed.file.as_ref().unwrap()).unwrap(),
                "{}",
                left.display()
            );
            // Planted failures are not left for someone to find.
            std::fs::remove_file(&left).unwrap();
        }
        println!(
            "repro: {} failing seeds of {SEEDS} ({failing:?}), each reproduced in process and by \
             running its ReproLine",
            report.failures.len()
        );
    } else {
        println!(
            "repro: {} failing seeds of {SEEDS}, each reproduced in process; the lines are run \
             as commands in an unoptimised build only",
            report.failures.len()
        );
    }
}

/// A report without what differs by design between two runs.
fn essence(report: &RunReport) -> (Vec<Seed>, Vec<(Seed, Failure, ReproLine)>) {
    (
        report.seeds.clone(),
        report
            .failures
            .iter()
            .map(|failed| (failed.seed, failed.failure.clone(), failed.repro.clone()))
            .collect(),
    )
}

#[test]
fn the_seeds_run_do_not_depend_on_the_threads() {
    let dir = scratch("threads");
    let mut reports = Vec::new();
    for threads in [1, 2, 3, 8, 64] {
        let seen = Mutex::new(Vec::new());
        let report = PropertyRun::new(PACKAGE, "threads")
            .seeds(100..160)
            .threads(threads)
            .failure_dir(&dir)
            .env(|_| None)
            .try_run(|seed, rng| {
                // The generator is the seed's own, whatever thread
                // this is.
                assert_eq!(rng.seed(), seed);
                seen.lock().unwrap().push(seed.get());
                planted(seed, rng)
            });
        let mut seen = seen.into_inner().unwrap();
        seen.sort_unstable();
        assert_eq!(seen, (100..160).collect::<Vec<u64>>(), "{threads} threads");
        assert_eq!(report.threads, threads.min(60));
        // Failures come in the order of the seeds.
        assert!(report
            .failures
            .windows(2)
            .all(|pair| pair[0].seed < pair[1].seed));
        reports.push(essence(&report));
    }
    assert!(!reports[0].1.is_empty(), "some seed of sixty fails");
    for report in &reports[1..] {
        assert_eq!(report, &reports[0]);
    }
    // Left to itself a run takes as many threads as the machine has,
    // eight at most.
    let report = PropertyRun::new(PACKAGE, "threads")
        .seeds(64)
        .failure_dir(&dir)
        .env(|_| None)
        .try_run(|_, _| Ok(()));
    assert!((1..=8).contains(&report.threads), "{}", report.threads);
    assert!(report.passed());
}

#[test]
fn the_environment_says_how_many_seeds_and_which() {
    let seeds = |given: PropertyRun, vars: &'static [(&'static str, &'static str)]| -> Vec<u64> {
        given
            .env(|var| {
                vars.iter()
                    .find(|(name, _)| *name == var)
                    .map(|(_, value)| (*value).to_owned())
            })
            .planned_seeds()
            .into_iter()
            .map(Seed::get)
            .collect()
    };
    let run = || PropertyRun::new(PACKAGE, "env");
    // As given.
    assert_eq!(seeds(run(), &[]), [0]);
    assert_eq!(seeds(run().seeds(4), &[]), [0, 1, 2, 3]);
    assert_eq!(seeds(run().seeds(10..13), &[]), [10, 11, 12]);
    assert_eq!(seeds(run().seeds(Seed::new(5)..=Seed::new(6)), &[]), [5, 6]);
    // TOPSCHED_SEEDS is how many, from where the run starts.
    assert_eq!(seeds(run().seeds(4), &[(SEEDS_ENV, "2")]), [0, 1]);
    assert_eq!(
        seeds(run().seeds(4), &[(SEEDS_ENV, "6")]),
        [0, 1, 2, 3, 4, 5]
    );
    assert_eq!(
        seeds(run().seeds(10..13), &[(SEEDS_ENV, "5")]),
        [10, 11, 12, 13, 14]
    );
    assert_eq!(seeds(run().seeds(4), &[(SEEDS_ENV, "1_0")]).len(), 10);
    assert_eq!(seeds(run().seeds(4), &[(SEEDS_ENV, "  ")]), [0, 1, 2, 3]);
    // TOPSCHED_SEED is one seed, whatever else is said.
    assert_eq!(seeds(run().seeds(4), &[(SEED_ENV, "0x2a")]), [42]);
    assert_eq!(
        seeds(run().seeds(4), &[(SEED_ENV, "77"), (SEEDS_ENV, "9")]),
        [77]
    );
    // What is set and cannot be read is not passed over.
    for vars in [&[(SEEDS_ENV, "many")][..], &[(SEED_ENV, "not a seed")][..]] {
        let vars: &'static [(&str, &str)] = Vec::leak(vars.to_vec());
        let refused = std::panic::catch_unwind(|| seeds(run().seeds(4), vars));
        assert!(refused.is_err(), "{vars:?}");
    }
}

#[test]
fn a_failed_run_panics_once_with_every_failing_seed() {
    let dir = scratch("summary");
    let run = PropertyRun::new(PACKAGE, "odd::seeds fail")
        .seeds(6)
        .threads(2)
        .failure_dir(&dir)
        .env(|_| None);
    let calls = Mutex::new(0_u32);
    let property = |seed: Seed, _: &mut Rng| {
        *calls.lock().unwrap() += 1;
        match seed.get() {
            // An odd seed fails, and seed 5 by panicking.
            5 => panic!("seed five gives up"),
            n if n % 2 == 1 => Err(Failure::because(format!("{n} is odd"))),
            _ => Ok(()),
        }
    };
    let panic =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run.run(property))).unwrap_err();
    let summary = panic.downcast_ref::<String>().unwrap();
    // Every seed was run, the failing ones too: one panic, at the end.
    assert_eq!(*calls.lock().unwrap(), 6);
    assert!(
        summary.starts_with("odd::seeds fail: 3 of 6 seed(s) failed"),
        "{summary}"
    );
    for seed in [1, 3, 5] {
        let seed = Seed::new(seed);
        assert!(
            summary.contains(&format!("seed {seed}: 1 violation(s)")),
            "{summary}"
        );
        assert!(
            summary.contains(&ReproLine::new(seed, "odd::seeds fail", PACKAGE).to_string()),
            "{summary}"
        );
        // The failure file: named after the test and the seed, with
        // the seed, the line, the violations and the artefact.
        let file = dir.join(format!("odd__seeds_fail-{seed}.json"));
        assert_eq!(run.failure_file(seed), file);
        assert!(summary.contains(&file.display().to_string()), "{summary}");
        let content: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(content["seed"], seed.to_string());
        assert_eq!(content["test"], "odd::seeds fail");
        assert_eq!(content["package"], PACKAGE);
        assert_eq!(
            content["repro"],
            format!("TOPSCHED_SEED={seed} cargo test -p {PACKAGE} odd::seeds fail -- --nocapture")
        );
        assert_eq!(content["violations"].as_array().unwrap().len(), 1);
        assert!(content["artefact"].is_null());
    }
    assert!(summary.contains("[property_failed]") && summary.contains(&format!("[{PANICKED}]")));
    // A property that panicked is a failure of its seed, with what
    // the panic said.
    let content: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(run.failure_file(Seed::new(5))).unwrap())
            .unwrap();
    assert_eq!(content["violations"][0]["invariant"], PANICKED);
    assert_eq!(
        content["violations"][0]["message"],
        "the property panicked: seed five gives up"
    );
    // No file for a seed that passed.
    assert!(!run.failure_file(Seed::new(2)).exists());

    // A run that passes says nothing and leaves nothing.
    let quiet = scratch("quiet");
    PropertyRun::new(PACKAGE, "quiet")
        .seeds(16)
        .failure_dir(&quiet)
        .env(|_| None)
        .run(|_, rng| {
            let _ = rng.next_u64();
            Failure::check(Vec::new())
        });
    assert!(!quiet.exists());
}

#[test]
fn failure_files_go_under_target() {
    let run = PropertyRun::new(PACKAGE, "somewhere");
    let dir = run.failure_dir_path();
    assert_eq!(dir, default_failure_dir());
    assert!(
        dir.ends_with(Path::new("target").join(FAILURE_DIR)),
        "{}",
        dir.display()
    );
    // The target directory of this build: the one the test's scratch
    // directory is in.
    assert!(Path::new(env!("CARGO_TARGET_TMPDIR")).starts_with(dir.parent().unwrap()));
}
