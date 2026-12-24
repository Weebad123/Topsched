//! The catalog: every bundled scenario is in it with its tags, a
//! directory of one's own is read with the tags its files say, two
//! catalogs merge unless they share a name, and a scenario is loaded
//! with overrides that are checked again.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use topsched_sim::catalog::{Bundled, Catalog, Cost, EntrySource, Overrides, Tag, BUNDLED};
use topsched_sim::prelude::*;
use topsched_sim::simulator::scenario::FaultSource;

fn scenarios_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios")
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn every_bundled_scenario_is_in_the_table_and_the_catalog() {
    // The directory, read now.
    let mut files: Vec<String> = std::fs::read_dir(scenarios_dir())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".yaml") || name.ends_with(".yml"))
        .collect();
    files.sort();
    let table: Vec<String> = BUNDLED.iter().map(|b| b.file.to_owned()).collect();
    let missing: Vec<&String> = files.iter().filter(|f| !table.contains(f)).collect();
    assert!(
        missing.is_empty(),
        "bundled and not in the table: {missing:?}"
    );
    let gone: Vec<&String> = table.iter().filter(|f| !files.contains(f)).collect();
    assert!(gone.is_empty(), "in the table and not bundled: {gone:?}");
    assert_eq!(table, files, "the table is in the order of the files");

    // Embedded as they are on disk.
    for bundled in &BUNDLED {
        let on_disk = std::fs::read_to_string(scenarios_dir().join(bundled.file)).unwrap();
        assert_eq!(bundled.text, on_disk, "{}", bundled.file);
        assert!(!bundled.tags.is_empty(), "{} has no tag", bundled.file);
    }

    let catalog = Catalog::builtin();
    assert_eq!(catalog.len(), files.len());
    for Bundled {
        file,
        text,
        tags,
        cost,
    } in BUNDLED
    {
        // A scenario is named after its file.
        let name = file.trim_end_matches(".yaml");
        let entry = catalog.get(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(entry.name, name);
        assert_eq!(entry.tags, tags.iter().copied().collect::<BTreeSet<_>>());
        assert_eq!(entry.estimated_cost, cost);
        assert_eq!(entry.source, EntrySource::Builtin(text));
        assert!(!entry.description.is_empty(), "{name}");
        // And loads as its file does.
        let loaded = catalog.load(name, &Overrides::default()).unwrap();
        let read = Scenario::load(scenarios_dir().join(file)).unwrap();
        assert_eq!(
            serde_json::to_string(&loaded).unwrap(),
            serde_json::to_string(&read).unwrap()
        );
    }

    // The tags the suites are made of.
    let names = |tag: Tag| -> Vec<String> {
        catalog
            .list(Some(tag))
            .iter()
            .map(|e| e.name.clone())
            .collect()
    };
    assert_eq!(
        names(Tag::Smoke),
        [
            "fragmentation-trap",
            "hgx-training-only",
            "nvl72-mixed",
            "quota-storm"
        ]
    );
    assert_eq!(
        names(Tag::Regression),
        [
            "fragmentation-trap",
            "hgx-busy",
            "nvl72-steady",
            "quota-storm",
            "starvation-trap"
        ]
    );
    assert_eq!(names(Tag::Scale), ["large-20k"]);
    assert_eq!(
        names(Tag::Adversarial),
        ["fragmentation-trap", "quota-storm", "starvation-trap"]
    );
    assert_eq!(
        names(Tag::Inference),
        ["failure-heavy", "nvl72-mixed", "nvl72-steady"]
    );
    // Every scenario whose faults are drawn from a model is tagged so.
    for entry in catalog.list(None) {
        let scenario = catalog.load(&entry.name, &Overrides::default()).unwrap();
        let faulty = matches!(scenario.faults, FaultSource::Model(_));
        assert_eq!(entry.has(Tag::Faults), faulty, "{}", entry.name);
    }
    // In the order of names, all of them with no tag asked.
    let all: Vec<&str> = catalog.list(None).iter().map(|e| e.name.as_str()).collect();
    let mut sorted = all.clone();
    sorted.sort_unstable();
    assert_eq!(all, sorted);
    assert_eq!(all.len(), 9);
    assert!(catalog.get("no-such").is_none());
}

#[test]
fn a_directory_of_ones_own_is_read_with_the_tags_its_files_say() {
    let dir = scratch("catalog-dir");
    std::fs::create_dir_all(dir.join("plans")).unwrap();
    std::fs::write(
        dir.join("plans/crash.yaml"),
        "arrivals: []\nevents:\n  - [600000, { kind: engine-crash }]\n",
    )
    .unwrap();
    let body = |name: &str, extra: &str| {
        format!(
            "name: {name}\ndescription: Mine.\nseed: 3\nhorizon_ms: 3600000\n\
             cluster: {{ preset: tiny }}\nworkloads:\n  synthetic:\n    dist: {{ training_bp: 10000, spares_bp: 0 }}\n\
             \x20   arrivals: {{ poisson: {{ mean_gap_ms: 60000 }} }}\n{extra}"
        )
    };
    std::fs::write(
        dir.join("crashing.yaml"),
        format!(
            "# An engine that crashes once.\n#\n# tags: smoke, Faults\n# cost: small\n{}",
            body("crashing", "faults: { plan: plans/crash.yaml }\n")
        ),
    )
    .unwrap();
    std::fs::write(dir.join("plain.yml"), body("plain", "")).unwrap();
    std::fs::write(dir.join("notes.txt"), "not a scenario").unwrap();

    let mine = Catalog::from_dir(&dir).unwrap();
    assert_eq!(mine.len(), 2);
    let crashing = mine.get("crashing").unwrap();
    assert_eq!(crashing.tags, BTreeSet::from([Tag::Smoke, Tag::Faults]));
    assert_eq!(crashing.estimated_cost, Cost::Small);
    assert_eq!(crashing.description, "Mine.");
    assert_eq!(
        crashing.source,
        EntrySource::File(dir.join("crashing.yaml"))
    );
    let plain = mine.get("plain").unwrap();
    assert!(plain.tags.is_empty());
    // No cost written: by its size, sixteen GPUs for an hour.
    assert_eq!(plain.estimated_cost, Cost::Small);

    // Its own files are read relative to it: the plan is there.
    let loaded = mine.load("crashing", &Overrides::default()).unwrap();
    let runner = Runner::new(loaded).unwrap();
    assert_eq!(runner.world().plan().len(), 1);

    // With the bundled ones: all of them, the tags of both.
    let both = Catalog::builtin().merge(mine.clone()).unwrap();
    assert_eq!(both.len(), 11);
    let smoke: Vec<&str> = both
        .list(Some(Tag::Smoke))
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    assert!(smoke.contains(&"crashing") && smoke.contains(&"quota-storm"));
    // A name both have is refused, all of them named.
    let error = both.clone().merge(mine).unwrap_err();
    assert_eq!(error.path(), Some("name"));
    assert!(error.to_string().contains("crashing, plain"), "{error}");

    // Two files of one name, a tag that is none, a file that is no
    // scenario: refused, saying which file.
    let twice = scratch("catalog-twice");
    std::fs::write(twice.join("a.yaml"), body("same", "")).unwrap();
    std::fs::write(twice.join("b.yaml"), body("same", "")).unwrap();
    let error = Catalog::from_dir(&twice).unwrap_err();
    assert!(
        error.to_string().contains("both name a scenario \"same\""),
        "{error}"
    );
    let tagged = scratch("catalog-tag");
    std::fs::write(
        tagged.join("a.yaml"),
        format!("# tags: nightly\n{}", body("a", "")),
    )
    .unwrap();
    let error = Catalog::from_dir(&tagged).unwrap_err();
    assert!(
        error.to_string().contains("\"nightly\" is no tag"),
        "{error}"
    );
    assert!(error.to_string().contains("a.yaml"), "{error}");
    let broken = scratch("catalog-broken");
    std::fs::write(broken.join("a.yaml"), "name: a\nseed: 1\n").unwrap();
    let error = Catalog::from_dir(&broken).unwrap_err();
    assert!(error.to_string().contains("a.yaml"), "{error}");
    assert!(matches!(
        Catalog::from_dir(dir.join("none")).unwrap_err(),
        SimError::Io(_)
    ));
}

#[test]
fn a_scenario_is_loaded_with_its_overrides_and_checked_again() {
    let catalog = Catalog::builtin();
    let plain = catalog
        .load("hgx-training-only", &Overrides::default())
        .unwrap();
    let FaultSource::Model(model) = &plain.faults else {
        panic!("hgx-training-only draws its faults from a model");
    };
    assert_eq!(model.rate_per_million_gpu_hours, 20);

    let overrides = Overrides {
        seed: Some(Seed::new(99)),
        horizon_ms: Some(7_200_000),
        cluster: Some(ClusterSource::Preset(ClusterPreset::Nvl72Su)),
        cycle_interval_ms: Some(500),
        fault_multiplier_bp: Some(25_000),
        policy_overrides: None,
    };
    let loaded = catalog.load("hgx-training-only", &overrides).unwrap();
    assert_eq!(loaded.seed, Seed::new(99));
    assert_eq!(loaded.horizon_ms, 7_200_000);
    assert_eq!(
        loaded.cluster,
        ClusterSource::Preset(ClusterPreset::Nvl72Su)
    );
    // A minimum gap above the interval is lowered to it.
    assert_eq!(plain.engine.min_gap_ms, 1_000);
    assert_eq!(
        (loaded.engine.cycle_interval_ms, loaded.engine.min_gap_ms),
        (500, 500)
    );
    let FaultSource::Model(scaled) = &loaded.faults else {
        panic!("still a model");
    };
    assert_eq!(scaled.rate_per_million_gpu_hours, 50);
    // Everything else is as the file says.
    assert_eq!(loaded.workloads, plain.workloads);
    assert_eq!(loaded.name, plain.name);
    assert_ne!(loaded.fingerprint(), plain.fingerprint());

    // The multiplier, rounded down; none at all; and what it does.
    let with = |bp: u32| {
        let scenario = catalog
            .load(
                "failure-heavy",
                &Overrides {
                    fault_multiplier_bp: Some(bp),
                    ..Overrides::default()
                },
            )
            .unwrap();
        match scenario.faults {
            FaultSource::Model(model) => model.rate_per_million_gpu_hours,
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(
        (with(10_000), with(5_000), with(3_333), with(0)),
        (200, 100, 66, 0)
    );
    let unfaulted = catalog
        .load(
            "failure-heavy",
            &Overrides {
                fault_multiplier_bp: Some(0),
                ..Overrides::default()
            },
        )
        .unwrap();
    assert!(Runner::new(unfaulted).unwrap().world().plan().is_empty());
    let faulted = catalog
        .load("failure-heavy", &Overrides::default())
        .unwrap();
    assert!(!Runner::new(faulted).unwrap().world().plan().is_empty());

    // A scenario without a fault model has no rate to scale: refused,
    // unless the multiplier leaves it as it is.
    let refused = catalog
        .load(
            "fragmentation-trap",
            &Overrides {
                fault_multiplier_bp: Some(20_000),
                ..Overrides::default()
            },
        )
        .unwrap_err();
    assert_eq!(
        refused.path(),
        Some("overrides.fault_multiplier_bp"),
        "{refused}"
    );
    catalog
        .load(
            "fragmentation-trap",
            &Overrides {
                fault_multiplier_bp: Some(10_000),
                ..Overrides::default()
            },
        )
        .unwrap();

    // What no longer validates is refused, by the scenario's field.
    for (overrides, path) in [
        (
            Overrides {
                horizon_ms: Some(0),
                ..Overrides::default()
            },
            "horizon_ms",
        ),
        (
            Overrides {
                cycle_interval_ms: Some(0),
                ..Overrides::default()
            },
            "engine.cycle_interval_ms",
        ),
        (
            // A sample every minute, and a horizon of half of one.
            Overrides {
                horizon_ms: Some(30_000),
                ..Overrides::default()
            },
            "metrics.sample_every_ms",
        ),
    ] {
        let error = catalog.load("nvl72-mixed", &overrides).unwrap_err();
        assert_eq!(error.path(), Some(path), "{error}");
    }
    let error = catalog.load("no-such", &Overrides::default()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("there is no scenario \"no-such\""),
        "{error}"
    );
    assert!(error.to_string().contains("quota-storm"), "{error}");
}
