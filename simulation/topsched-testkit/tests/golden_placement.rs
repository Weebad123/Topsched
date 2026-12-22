//! Golden files: the placement catalogue holds, what it produces is
//! the same bytes on every run, and the comparison itself does what it
//! says.
//!
//! The golden files are in `tests/golden/placement`. To write them
//! anew after a change that is meant:
//!
//! ```text
//! UPDATE_GOLDEN=1 cargo test -p topsched-testkit --test golden_placement
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use topsched_testkit::golden::{
    golden_scenarios, placement_outputs, run_placement_goldens, Golden, GoldenOutcome,
    GOLDEN_EXTENSION,
};
use topsched_testkit::invariants::determinism::{check_deterministic, check_thread_independent};
use topsched_testkit::invariants::{canonical_json, report, InvariantSet, StateSubject};
use topsched_testkit::topsched_core::model::constraints::IsolationLevel;
use topsched_testkit::topsched_core::model::workload::WorkloadKind;
use topsched_testkit::TestkitError;

/// How often the catalogue is run to see that it says the same.
const RUNS: u32 = 100;

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/placement")
}

/// An empty directory of the test's own.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("golden-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn every_placement_golden_passes() {
    let scenarios = golden_scenarios();
    assert!(scenarios.len() >= 12, "{} scenarios", scenarios.len());
    run_placement_goldens(&golden_dir());

    // Every scenario has its file and every file its scenario: a
    // scenario that is dropped must not leave a file that says nothing.
    let mut files: Vec<String> = std::fs::read_dir(golden_dir())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == GOLDEN_EXTENSION))
        .map(|path| path.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    files.sort();
    let mut names: Vec<String> = scenarios.iter().map(|s| s.name.to_owned()).collect();
    names.sort();
    assert_eq!(files, names);
    println!("golden: {} placement goldens pass", scenarios.len());
}

/// The catalogue covers what it is there to cover: the scenarios are
/// what their names say, by what was asked and what came of it.
#[test]
fn the_catalogue_covers_what_it_says() {
    let outcomes: BTreeMap<&str, _> = golden_scenarios()
        .iter()
        .map(|scenario| (scenario.name, scenario.run().unwrap()))
        .collect();
    let placed = |name: &str| {
        outcomes[name]
            .allocation
            .clone()
            .unwrap_or_else(|| panic!("{name} is placed:\n{}", outcomes[name].text))
    };
    let summary = |name: &str| outcomes[name].text.lines().last().unwrap().to_owned();
    let domain_of = |name: &str, gpu| {
        let topology = &outcomes[name].topology;
        topology
            .domain(topology.gpu(gpu).unwrap().nvlink_domain)
            .unwrap()
            .name()
            .to_owned()
    };

    // Compact training on an empty cluster: one NVLink domain, no hops.
    assert!(summary("compact-training-empty").contains("hops max 0, 0 pair(s) not joined"));
    // A split across the oversubscribed boundary.
    assert!(summary("split-across-oversubscribed").contains("oversubscribed crossings 2"));
    assert_eq!(placed("split-across-oversubscribed").bandwidth().len(), 4);
    // Rail alignment: every rank on the rail of its peer.
    assert!(summary("rail-aligned-pairs").contains("rails aligned 4/4"));
    // Spares.
    assert_eq!(placed("spares-beside-ranks").spares().len(), 2);
    // A forbidden domain: nothing in zone 0, whose hosts are nvl0 and
    // nvl1.
    for gpu in placed("forbidden-domain").gpus() {
        let domain = domain_of("forbidden-domain", gpu);
        assert!(domain == "nvl2" || domain == "nvl3", "{domain}");
    }
    // Plane pinning.
    assert!(
        summary("plane-pinned").ends_with("planes 1"),
        "{}",
        summary("plane-pinned")
    );
    // A degraded link to avoid: nothing is reserved on it, and no rank
    // is across it from another.
    let beside = placed("degraded-link-avoided");
    assert!(beside.bandwidth().is_empty());
    assert!(summary("degraded-link-avoided").contains("leaf domains 1,"));
    // Inference spread: three replicas, no two in one NVLink domain.
    let service = &outcomes["inference-spread"];
    assert_eq!(service.workload.kind(), WorkloadKind::Inference);
    let homes: Vec<String> = placed("inference-spread")
        .ranks()
        .chunks(2)
        .map(|replica| domain_of("inference-spread", replica[0].gpu))
        .collect();
    let distinct: std::collections::BTreeSet<&String> = homes.iter().collect();
    assert_eq!((homes.len(), distinct.len()), (3, 3), "{homes:?}");
    // An adversarial fragmentation state: placed in the pieces, under
    // one leaf, and the one host that is whole is left whole.
    assert_eq!(placed("fragmented-cluster").ranks().len(), 6);
    assert!(summary("fragmented-cluster").contains("leaf domains 1,"));
    for gpu in placed("fragmented-cluster").gpus() {
        assert_ne!(domain_of("fragmented-cluster", gpu), "nvl3");
    }
    // Exclusive-node isolation: on the host nobody is on.
    assert_eq!(
        outcomes["exclusive-node"]
            .workload
            .constraints()
            .isolation(),
        IsolationLevel::ExclusiveNode
    );
    for gpu in placed("exclusive-node").gpus() {
        assert_eq!(domain_of("exclusive-node", gpu), "nvl1");
    }
    // Multi-role gangs.
    assert!(outcomes["multi-role-gang"]
        .text
        .contains("roles: coordinator 0-1, worker 2-9"));
    // Pending with reasons.
    for name in [
        "pending-no-nvlink-domain",
        "pending-reservation-held",
        "split-refused-over-bandwidth",
        "degraded-link-refused",
    ] {
        let outcome = &outcomes[name];
        assert!(outcome.allocation.is_none(), "{name}");
        assert!(!outcome.pending.as_ref().unwrap().is_empty(), "{name}");
        assert!(outcome.text.contains("pending:\n"), "{name}");
    }
    // The unhealthy GPUs are passed over.
    assert!(!outcomes["unhealthy-gpus-passed-over"].text.contains("n0["));

    // And whatever was placed is a placement the invariants pass: the
    // state with the allocation on it violates nothing.
    for (name, outcome) in &outcomes {
        let committed = outcome.committed().unwrap();
        let workloads = BTreeMap::from([(outcome.workload.id().clone(), outcome.workload.clone())]);
        let found = InvariantSet::<StateSubject<'_>>::standard().check(&StateSubject::new(
            &outcome.topology,
            &committed,
            &workloads,
        ));
        assert!(
            found.is_empty(),
            "{name}: {}\n{}",
            report(&found),
            outcome.text
        );
    }
}

#[test]
fn the_catalogue_says_the_same_bytes_in_a_hundred_runs() {
    // What every scenario produces, and its canonical JSON, a hundred
    // times over: compared byte for byte with the first.
    check_deterministic(RUNS, || placement_outputs().unwrap()).unwrap_or_else(
        |(run, difference)| panic!("run {run} of the catalogue differs from run 0 {difference}"),
    );
    // And with what the golden files hold, each of the hundred times.
    let held: Vec<(String, String)> = golden_scenarios()
        .iter()
        .map(|scenario| {
            let path = golden_dir().join(format!("{}.{GOLDEN_EXTENSION}", scenario.name));
            (
                scenario.name.to_owned(),
                std::fs::read_to_string(path).unwrap(),
            )
        })
        .collect();
    let first = canonical_json(&placement_outputs().unwrap());
    for run in 0..RUNS {
        let outputs = placement_outputs().unwrap();
        assert_eq!(canonical_json(&outputs), first, "run {run}");
        for ((name, text), (held_name, held_text)) in outputs.iter().zip(&held) {
            assert_eq!(name, held_name);
            assert_eq!(text.as_bytes(), held_text.as_bytes(), "run {run}: {name}");
        }
    }
    // On one thread, on two and on eight at once.
    check_thread_independent(|| placement_outputs().unwrap()).unwrap_or_else(
        |(threads, difference)| panic!("with {threads} threads the catalogue differs {difference}"),
    );
    println!(
        "golden: {} scenarios, {} bytes of output, identical in {RUNS} runs and on 1, 2 and 8 \
         threads",
        held.len(),
        held.iter().map(|(_, text)| text.len()).sum::<usize>()
    );
}

#[test]
fn a_golden_file_is_compared_written_and_missed() {
    let dir = scratch("mechanics");
    let golden = Golden::new(&dir, "plan").updating(false);
    assert_eq!(golden.path(), dir.join("plan.golden"));

    // Missing: it says how to write it, and writes nothing.
    let TestkitError::Golden(missing) = golden.check_text("a\nb\n").unwrap_err() else {
        panic!("a golden error");
    };
    assert!(missing.contains("does not exist"), "{missing}");
    assert!(missing.contains("UPDATE_GOLDEN=1"), "{missing}");
    assert!(!golden.path().exists());

    // Updating writes it, and passes.
    let updating = golden.clone().updating(true);
    assert_eq!(
        updating.check_text("a\nb\nc").unwrap(),
        GoldenOutcome::Written
    );
    assert_eq!(std::fs::read_to_string(golden.path()).unwrap(), "a\nb\nc\n");

    // Now it is compared: the same text passes, however its lines end.
    assert_eq!(
        golden.check_text("a\nb\nc\n").unwrap(),
        GoldenOutcome::Matched
    );
    assert_eq!(
        golden.check_text("a\r\nb\r\nc").unwrap(),
        GoldenOutcome::Matched
    );
    golden.assert_eq_text("a\nb\nc\n");

    // Another text fails with the diff, and the file stays as it was.
    let TestkitError::Golden(differs) = golden.check_text("a\nB\nc\nd\n").unwrap_err() else {
        panic!("a golden error");
    };
    assert!(differs.contains("- b\n+ B\n  c\n+ d\n"), "{differs}");
    assert!(differs.contains("plan.golden"), "{differs}");
    assert!(differs.contains("UPDATE_GOLDEN=1"), "{differs}");
    assert_eq!(std::fs::read_to_string(golden.path()).unwrap(), "a\nb\nc\n");

    // The assertion panics with the same.
    let panic = std::panic::catch_unwind(|| golden.assert_eq_text("a\nB\nc\n")).unwrap_err();
    let message = panic.downcast_ref::<String>().unwrap();
    assert!(message.contains("- b\n+ B\n"), "{message}");

    // Updating over a file that differs writes it anew.
    assert_eq!(
        updating.check_text("a\nB\nc\n").unwrap(),
        GoldenOutcome::Written
    );
    golden.assert_eq_text("a\nB\nc\n");
}

#[test]
fn json_is_compared_in_its_canonical_form() {
    #[derive(serde::Serialize)]
    struct Plan {
        workload: &'static str,
        gpus: Vec<u32>,
        score: BTreeMap<&'static str, u64>,
    }
    let plan = |gpus: Vec<u32>| Plan {
        workload: "train",
        gpus,
        score: BTreeMap::from([("hops", 2), ("fragmentation", 1_000)]),
    };
    let dir = scratch("json");
    let golden = Golden::new(&dir, "plan").updating(true);
    golden.assert_eq_json(&plan(vec![0, 1, 2, 3]));
    let golden = golden.updating(false);
    assert_eq!(
        std::fs::read_to_string(golden.path()).unwrap(),
        "{\n  \"gpus\": [\n    0,\n    1,\n    2,\n    3\n  ],\n  \"score\": {\n    \
         \"fragmentation\": 1000,\n    \"hops\": 2\n  },\n  \"workload\": \"train\"\n}\n"
    );
    golden.assert_eq_json(&plan(vec![0, 1, 2, 3]));
    // The same value written with its keys in another order is the
    // same file.
    let reordered = serde_json::json!({
        "workload": "train",
        "score": {"hops": 2, "fragmentation": 1000},
        "gpus": [0, 1, 2, 3],
    });
    golden.assert_eq_json(&reordered);
    // One GPU moved: one line of the diff each way.
    let TestkitError::Golden(differs) = golden.check_json(&plan(vec![0, 1, 2, 7])).unwrap_err()
    else {
        panic!("a golden error");
    };
    assert!(differs.contains("-     3\n+     7\n"), "{differs}");
}
