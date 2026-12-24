//! The README says what is so: every `cargo` command in it names a
//! package, an example, a test or a benchmark that is there, and its
//! table of scenarios is the catalogue's.
//!
//! The commands are read, never run.

use std::path::{Path, PathBuf};

use topsched_sim::prelude::*;

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn readme() -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md")).unwrap()
}

/// A `cargo` command of the README, taken apart.
#[derive(Debug, Default, PartialEq, Eq)]
struct Command {
    line: String,
    /// `run`, `test` or `bench`.
    verb: String,
    package: Option<String>,
    example: Option<String>,
    test: Option<String>,
    bench: Option<String>,
    /// What is left before `--`: the filter of a `cargo test`.
    filter: Option<String>,
    /// What follows `--`.
    arguments: Vec<String>,
}

/// The `cargo run`, `cargo test` and `cargo bench` commands of `text`:
/// every line that has one, whatever is set before it.
fn commands(text: &str) -> Vec<Command> {
    let mut found = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(at) = words.iter().position(|word| *word == "cargo") else {
            continue;
        };
        let Some(verb) = words.get(at + 1).copied() else {
            continue;
        };
        if !["run", "test", "bench"].contains(&verb) {
            continue;
        }
        // Only what is set before it may come before it: `NAME=value`.
        if !words[..at].iter().all(|word| word.contains('=')) {
            continue;
        }
        let mut command = Command {
            line: line.trim().to_owned(),
            verb: verb.to_owned(),
            ..Command::default()
        };
        let mut rest = words[at + 2..].iter().copied();
        while let Some(word) = rest.next() {
            match word {
                "--" => {
                    command.arguments = rest.by_ref().map(str::to_owned).collect();
                }
                "-p" | "--package" => command.package = rest.next().map(str::to_owned),
                "--example" => command.example = rest.next().map(str::to_owned),
                "--test" => command.test = rest.next().map(str::to_owned),
                "--bench" => command.bench = rest.next().map(str::to_owned),
                "--features" => {
                    rest.next();
                }
                flag if flag.starts_with('-') => {}
                filter => command.filter = Some(filter.to_owned()),
            }
        }
        found.push(command);
    }
    found
}

/// The directory of the workspace's package `name`, if it has one.
fn package_dir(name: &str) -> Option<PathBuf> {
    let root = workspace();
    for layer in std::fs::read_dir(&root).ok()?.flatten() {
        let Ok(members) = std::fs::read_dir(layer.path()) else {
            continue;
        };
        for member in members.flatten() {
            let manifest = member.path().join("Cargo.toml");
            let Ok(text) = std::fs::read_to_string(&manifest) else {
                continue;
            };
            let named = text
                .lines()
                .any(|line| line.trim() == format!("name = \"{name}\""));
            if named {
                return Some(member.path());
            }
        }
    }
    None
}

/// Whether a Rust file under `dir` declares a function `name`.
fn has_function(dir: &Path, name: &str) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        if path.is_dir() {
            has_function(&path, name)
        } else {
            path.extension().is_some_and(|ext| ext == "rs")
                && std::fs::read_to_string(&path)
                    .is_ok_and(|text| text.contains(&format!("fn {name}(")))
        }
    })
}

#[test]
fn the_command_reader_reads_every_form() {
    let text = "
Run `cargo test` often.
   cargo run --release --example quickstart -p topsched-sim
A=1 B=2 cargo test -p some-pkg --test gate a_filter -- --nocapture --exact
cargo bench --package p --bench b --features x
cargo build -p not-one-of-them
see cargo run for more
";
    let found = commands(text);
    assert_eq!(found.len(), 3, "{found:#?}");
    assert_eq!(found[0].verb, "run");
    assert_eq!(found[0].example.as_deref(), Some("quickstart"));
    assert_eq!(found[0].package.as_deref(), Some("topsched-sim"));
    assert_eq!(found[0].filter, None);
    assert_eq!(found[1].verb, "test");
    assert_eq!(found[1].test.as_deref(), Some("gate"));
    assert_eq!(found[1].filter.as_deref(), Some("a_filter"));
    assert_eq!(found[1].arguments, ["--nocapture", "--exact"]);
    assert_eq!(found[2].bench.as_deref(), Some("b"));
    assert_eq!(found[2].package.as_deref(), Some("p"));
    assert_eq!(found[2].filter, None);
    assert!(package_dir("topsched-sim").is_some());
    assert!(package_dir("topsched-no-such").is_none());
}

#[test]
fn every_cargo_command_of_the_readme_names_what_is_there() {
    let found = commands(&readme());
    let (mut runs, mut tests, mut benches) = (0, 0, 0);
    for command in &found {
        let line = &command.line;
        let package = command
            .package
            .as_deref()
            .unwrap_or_else(|| panic!("no package in: {line}"));
        let dir = package_dir(package)
            .unwrap_or_else(|| panic!("the workspace has no package {package}: {line}"));
        let there = |folder: &str, name: &str| {
            let file = dir.join(folder).join(format!("{name}.rs"));
            assert!(file.is_file(), "{} is not there: {line}", file.display());
        };
        if let Some(example) = &command.example {
            there("examples", example);
        }
        if let Some(test) = &command.test {
            there("tests", test);
        }
        if let Some(bench) = &command.bench {
            there("benches", bench);
        }
        match command.verb.as_str() {
            "run" => {
                runs += 1;
                assert!(command.example.is_some(), "what does it run? {line}");
                // A file it is given is there.
                for argument in &command.arguments {
                    if argument.ends_with(".yaml") {
                        let file = workspace().join(argument);
                        assert!(file.is_file(), "{} is not there: {line}", file.display());
                    }
                }
            }
            "test" => {
                tests += 1;
                // A test it names is one of the package's.
                if let Some(filter) = &command.filter {
                    assert!(
                        has_function(&dir.join("tests"), filter)
                            || has_function(&dir.join("src"), filter),
                        "package {package} has no test {filter}: {line}"
                    );
                }
            }
            _ => {
                benches += 1;
                assert!(command.bench.is_some(), "which benchmark? {line}");
            }
        }
    }
    println!(
        "README: {} cargo commands read and none run: {runs} runs, {tests} tests, {benches} \
         benchmarks; every package, example, test and benchmark they name is there",
        found.len()
    );
    // The ones it must have: both examples, the three integration
    // tests, the baseline's update and a seed's reproduction.
    let has = |part: &str| found.iter().any(|command| command.line.contains(part));
    for part in [
        "cargo run --release --example quickstart -p topsched-sim",
        "cargo run --release --example policy_shootout -p topsched-sim",
        "--test simulation_e2e",
        "--test regression_gate",
        "--test determinism",
        "UPDATE_BASELINE=1 cargo test",
        "TOPSCHED_SEED=",
    ] {
        assert!(has(part), "the README has no command with {part:?}");
    }
    assert!(runs >= 3 && tests >= 6 && benches >= 1, "{found:#?}");
}

#[test]
fn the_readmes_scenarios_and_features_are_the_crates() {
    let readme = readme();
    // Every scenario of the catalogue, with its tags and its cost, and
    // no row for one that is not there.
    let catalog = Catalog::builtin();
    for entry in catalog.list(None) {
        let tags: Vec<&str> = entry.tags.iter().map(|tag| tag.as_str()).collect();
        let row = format!(
            "| `{}` | {} | {} |",
            entry.name,
            tags.join(", "),
            entry.estimated_cost
        );
        assert!(readme.contains(&row), "the README has no row {row:?}");
    }
    let rows = readme
        .lines()
        .skip_while(|line| !line.starts_with("| Scenario | Tags | Cost |"))
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .count();
    assert_eq!(rows, catalog.len());
    // The suites, the feature, the modules and the limitations.
    for suite in Suite::BUILTIN {
        assert!(readme.contains(&format!("| `{suite}` |")), "{suite}");
    }
    for said in [
        "| `studies` | on |",
        "testkit → simulator",
        "topsched-sim = { path = ",
        "## Reproducing a failing run",
        "## Reading the gate's report",
        "## Limitations",
        "**Job speed is relative.**",
        "**The simulator is a perfect failure detector.**",
        "**One engine.**",
        "**Capacity studies assume more load never helps.**",
    ] {
        assert!(readme.contains(said), "the README does not say {said:?}");
    }
    for module in [
        "catalog", "suites", "baseline", "sweep", "capacity", "prelude",
    ] {
        assert!(readme.contains(&format!("| `{module}` |")), "{module}");
        assert!(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("src/{module}.rs"))
                .is_file(),
            "{module}"
        );
    }
    // The default tolerances it gives are the gate's.
    let gate = Gate::default();
    for (metric, said) in [
        ("utilisation_bp", "utilisation and goodput 100 bp"),
        ("fragmentation_bp_8", "fragmentation\n200 bp"),
        ("mean_hops_milli", "mean hops per placement 3 %"),
    ] {
        assert!(gate.spec_of(metric).is_some(), "{metric}");
        assert!(readme.contains(said), "the README does not say {said:?}");
    }
}
