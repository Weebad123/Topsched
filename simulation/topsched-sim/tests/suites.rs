//! Suites, measured.
//!
//! * **Speed.** The smoke suite runs in under two minutes of wall time
//!   on eight threads, with no violation of an invariant.
//! * **Determinism.** Its result's deterministic section is the same,
//!   byte for byte, on one thread, on four and on eight.
//! * **What a result says** is what its runs say: every spread is the
//!   nearest-rank spread of the runs' own metrics, every run is kept,
//!   and every run was watched by an observer of its own.
//!
//! The tests that run suites take turns, so that the one that is timed
//! has the machine to itself.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde_json::Value;

use topsched_sim::catalog::Overrides;
use topsched_sim::prelude::*;
use topsched_sim::simulator::compare::metrics_of;
use topsched_sim::simulator::events::SimEvent;
use topsched_sim::suites::{derived_seeds, Spread, REGRESSION_ROOT};

const HOUR_MS: u64 = 60 * 60 * 1_000;

/// Held by a test while it runs suites.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn the_smoke_suite_runs_in_under_two_minutes_and_the_same_on_any_number_of_threads() {
    let _alone = alone();
    let catalog = Catalog::builtin();
    let suite = Suite::smoke(&catalog).unwrap();
    // Every smoke scenario, its own seed, an hour.
    let names: Vec<&str> = suite.entries.iter().map(|e| e.scenario.as_str()).collect();
    let tagged: Vec<&str> = catalog
        .list(Some(Tag::Smoke))
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    assert_eq!(names, tagged);
    for entry in &suite.entries {
        let own = catalog
            .load(&entry.scenario, &Overrides::default())
            .unwrap()
            .seed;
        assert_eq!(entry.seeds, [own]);
        assert_eq!(entry.overrides.horizon_ms, Some(HOUR_MS));
    }

    // Eight threads, timed.
    let limit = Duration::from_secs(120);
    let begun = Instant::now();
    let eight = run_suite(&suite, &catalog, 8, None).unwrap();
    let took = begun.elapsed();
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    println!(
        "smoke: {} entries, {} runs in {:.1} s of wall time on 8 threads ({cores} cores, {} \
         build); {} violations",
        eight.entries.len(),
        eight.results.len(),
        took.as_secs_f64(),
        if cfg!(debug_assertions) {
            "an unoptimised"
        } else {
            "an optimised"
        },
        eight.violations(),
    );
    assert!(
        took < limit,
        "the smoke suite took {took:?}; the limit is {limit:?}"
    );
    assert_eq!(eight.violations(), 0);
    assert!(eight
        .results
        .values()
        .all(|result| result.violations.is_empty()));
    // As many threads as there are runs, up to the eight asked for.
    assert_eq!(eight.perf.threads, 8.min(suite.runs()));
    // Every run, to its hour or to its end.
    assert_eq!(eight.results.len(), suite.runs());
    for result in eight.results.values() {
        assert!(result.end_ms <= HOUR_MS, "{}", result.end_ms);
        assert!(result.summary.conservation.holds());
    }

    // Four threads and one: the same, byte for byte.
    let four = run_suite(&suite, &catalog, 4, None).unwrap();
    let one = run_suite(&suite, &catalog, 1, None).unwrap();
    let reference = eight.deterministic_json();
    assert_eq!(four.deterministic_json(), reference);
    assert_eq!(one.deterministic_json(), reference);
    assert_eq!((one.perf.threads, four.perf.threads), (1, 4));
    // And the whole JSON differs in nothing but its perf section.
    let deterministic = |result: &SuiteResult| -> Value {
        let value: Value = serde_json::from_str(&result.to_json()).unwrap();
        assert_eq!(
            value.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["deterministic", "perf"]
        );
        value["deterministic"].clone()
    };
    assert_eq!(deterministic(&one), deterministic(&eight));
    assert_eq!(
        topsched_testkit::invariants::canonical_json(&deterministic(&one)),
        reference
    );
    // The runs themselves, too.
    for (place, result) in &one.results {
        assert_eq!(
            result.event_log, eight.results[place].event_log,
            "{place:?}"
        );
    }
    println!(
        "smoke: the deterministic section, {} bytes, is the same on 1, 4 and 8 threads",
        reference.len()
    );
}

#[test]
fn a_result_is_what_its_runs_say_and_every_run_is_watched() {
    let _alone = alone();
    let catalog = Catalog::builtin();
    let suite = Suite::from_toml_str(
        r#"
name = "two-of-each"

[[entries]]
scenario = "quota-storm"
seeds = [1, 2, 3, 4, 5]
overrides = { horizon_ms = 3600000 }

[[entries]]
scenario = "fragmentation-trap"
seeds = ["0x0000000000000007", 8]
overrides = { horizon_ms = 1800000, cycle_interval_ms = 5000 }
"#,
    )
    .unwrap();
    assert_eq!(suite.runs(), 7);
    assert_eq!(
        suite.jobs()[..6],
        [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0)]
    );

    // An observer for every run, made on the run's thread, counting the
    // run's events.
    let counted: Arc<Mutex<BTreeMap<(String, u64), u64>>> = Arc::default();
    struct Counter {
        key: (String, u64),
        events: u64,
        into: Arc<Mutex<BTreeMap<(String, u64), u64>>>,
    }
    impl Observer for Counter {
        fn on_event(&mut self, _time_ms: u64, event: &SimEvent) {
            self.events += 1;
            if matches!(event, SimEvent::End) {
                self.into
                    .lock()
                    .unwrap()
                    .insert(self.key.clone(), self.events);
            }
        }
    }
    let into = counted.clone();
    let factory = move |scenario: &str, seed: Seed| -> Box<dyn Observer> {
        Box::new(Counter {
            key: (scenario.to_owned(), seed.get()),
            events: 0,
            into: into.clone(),
        })
    };
    let result = run_suite(&suite, &catalog, 3, Some(&factory)).unwrap();
    assert_eq!(result.suite, "two-of-each");
    assert_eq!(result.results.len(), 7);
    assert_eq!(result.violations(), 0);

    let counted = counted.lock().unwrap();
    for (&(entry, seed), run) in &result.results {
        let suite_entry = &suite.entries[entry];
        assert_eq!(run.seed, suite_entry.seeds[seed]);
        // The overrides, and the seed set over them.
        let expected = catalog
            .load(
                &suite_entry.scenario,
                &suite_entry.overrides.with_seed(run.seed),
            )
            .unwrap();
        assert_eq!(run.scenario_fingerprint, expected.fingerprint());
        // Watched: every event, of a run that came to its end.
        if run.end_ms == expected.horizon_ms {
            let key = (suite_entry.scenario.clone(), run.seed.get());
            assert_eq!(counted.get(&key), Some(&run.event_count), "{key:?}");
        }
    }
    assert!(!counted.is_empty());

    // Every spread, from the runs' own metrics by nearest rank.
    for (index, entry) in result.entries.iter().enumerate() {
        assert_eq!(entry.scenario, suite.entries[index].scenario);
        assert_eq!(entry.runs.len(), suite.entries[index].seeds.len());
        let mut values: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        for seed in 0..entry.runs.len() {
            let run = &result.results[&(index, seed)];
            let metrics = metrics_of(run);
            assert_eq!(entry.runs[seed].metrics, metrics);
            assert_eq!(entry.runs[seed].event_count, run.event_count);
            for (name, value) in metrics {
                values.entry(name).or_default().push(value);
            }
        }
        assert_eq!(
            entry.metrics.keys().collect::<Vec<_>>(),
            values.keys().collect::<Vec<_>>()
        );
        for (name, values) in &values {
            let mut sorted = values.clone();
            sorted.sort_unstable();
            let rank = |p: usize| sorted[((p * sorted.len()).div_ceil(100)).max(1) - 1];
            let spread = entry.metrics[name];
            assert_eq!(
                spread,
                Spread {
                    count: sorted.len() as u32,
                    median: rank(50),
                    min: sorted[0],
                    max: *sorted.last().unwrap(),
                    p10: rank(10),
                    p90: rank(90),
                },
                "{} {name}",
                entry.scenario
            );
            assert!(spread.min <= spread.p10 && spread.p10 <= spread.median);
            assert!(spread.median <= spread.p90 && spread.p90 <= spread.max);
        }
        // The entry's fingerprint follows its runs'.
        assert_ne!(entry.fingerprint().0, 0);
        assert!(entry.policy_fingerprint().is_some());
    }

    // Markdown: a table per entry, every metric a row.
    let markdown = result.to_markdown();
    assert!(markdown.starts_with("# Suite: two-of-each\n"));
    assert!(markdown.contains("2 entries, 7 runs, 0 invariant violations."));
    for entry in &result.entries {
        assert!(markdown.contains(&format!("## {}\n", entry.scenario)));
        for name in entry.metrics.keys() {
            assert!(markdown.contains(&format!("| `{name}` | ")), "{name}");
        }
    }
    assert_eq!(
        markdown
            .matches("| Metric | Median | Min | p10 | p90 | Max | Runs |")
            .count(),
        2
    );
    assert!(markdown.contains("Seeds: 0x0000000000000007, 0x0000000000000008."));
    assert!(markdown.contains("Overrides: `"));
}

#[test]
fn the_built_in_suites_are_what_their_documentation_says() {
    let catalog = Catalog::builtin();
    let regression = Suite::regression(&catalog);
    assert_eq!(regression.name, "regression");
    for entry in &regression.entries {
        assert_eq!(
            entry.seeds,
            derived_seeds(REGRESSION_ROOT, &entry.scenario, 10)
        );
        assert_eq!(entry.overrides.horizon_ms, Some(6 * HOUR_MS));
        assert!(catalog.get(&entry.scenario).unwrap().has(Tag::Regression));
    }
    assert_eq!(regression.runs(), 30);
    let adversarial = Suite::adversarial(&catalog);
    assert_eq!(adversarial.entries.len(), 3);
    assert!(adversarial
        .entries
        .iter()
        .all(|entry| entry.seeds.len() == 5));
    // Their seeds are their own.
    assert_ne!(
        adversarial.entries[0].seeds[0],
        regression.entries[0].seeds[0]
    );
    let scale = Suite::scale(&catalog).unwrap();
    assert_eq!(scale.entries.len(), 1);
    assert_eq!(scale.entries[0].scenario, "large-20k");
    assert_eq!(scale.entries[0].seeds, [Seed::new(0x20480)]);
    assert!(scale.entries[0].overrides.is_empty());
    for name in Suite::BUILTIN {
        let suite = Suite::builtin(name, &catalog).unwrap().unwrap();
        assert_eq!(suite.name, name);
        suite.check().unwrap();
        // Written as TOML and read back, the same suite.
        let toml = suite.to_toml().unwrap();
        assert_eq!(Suite::from_toml_str(&toml).unwrap(), suite, "{toml}");
    }
    assert!(Suite::builtin("nightly", &catalog).unwrap().is_none());
    // A catalog without `large-20k` has no scale suite.
    assert!(Suite::scale(&Catalog::new()).is_err());
}

#[test]
fn a_suite_that_cannot_be_run_says_why() {
    let catalog = Catalog::builtin();
    let refused = |text: &str| Suite::from_toml_str(text).unwrap_err();
    for (text, path) in [
        ("name = \"\"\nentries = []\n", "name"),
        ("name = \"x\"\nentries = []\n", "entries"),
        (
            "name = \"x\"\n[[entries]]\nscenario = \"quota-storm\"\nseeds = []\n",
            "entries[0].seeds",
        ),
        (
            "name = \"x\"\n[[entries]]\nscenario = \"quota-storm\"\nseeds = [1, 1]\n",
            "entries[0].seeds",
        ),
        (
            "name = \"x\"\n[[entries]]\nscenario = \"quota-storm\"\nseeds = [1]\n\
             [[entries]]\nscenario = \"quota-storm\"\nseeds = [2]\n",
            "entries[1].scenario",
        ),
    ] {
        let error = refused(text);
        assert_eq!(error.path(), Some(path), "{text}: {error}");
    }
    // What is not a suite: by the line.
    let error = refused("name = \"x\"\n[[entries]]\nscenario = \"quota-storm\"\nsedes = [1]\n");
    assert!(error.to_string().contains("not a suite (line"), "{error}");
    // A scenario the catalog has not, or overrides it does not take:
    // refused before anything runs, by the entry.
    let suite = Suite::from_toml_str(
        "name = \"x\"\n[[entries]]\nscenario = \"quota-storm\"\nseeds = [1]\n\
         [[entries]]\nscenario = \"no-such\"\nseeds = [1]\n",
    )
    .unwrap();
    let begun = Instant::now();
    let error = run_suite(&suite, &catalog, 2, None).unwrap_err();
    assert_eq!(error.path(), Some("entries[1].scenario"), "{error}");
    assert!(begun.elapsed() < Duration::from_secs(5));
    let suite = Suite::from_toml_str(
        "name = \"x\"\n[[entries]]\nscenario = \"quota-storm\"\nseeds = [1]\n\
         overrides = { fault_multiplier_bp = 30000 }\n",
    )
    .unwrap();
    let error = run_suite(&suite, &catalog, 2, None).unwrap_err();
    assert_eq!(
        error.path(),
        Some("entries[0].overrides.fault_multiplier_bp"),
        "{error}"
    );
}
