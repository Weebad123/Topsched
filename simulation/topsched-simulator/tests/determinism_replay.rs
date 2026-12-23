//! Determinism and replay, measured.
//!
//! * **One scenario is one run.** A hundred seeds, each run three
//!   times: the deterministic part of the report and the event log are
//!   the same, byte for byte, in all three runs of every seed.
//! * **A replay finds where two runs part.** A fault is planted in a
//!   replay after a chosen number of events, and the replayer names
//!   that event, from the replay file alone; planted in the recording
//!   instead, it names the first event that wrote what the recording
//!   does not have. A replay of a recording that was not tampered with
//!   finds nothing.
//!
//! ```text
//! cargo test -p topsched-simulator --test determinism_replay -- --nocapture
//! ```

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use topsched_simulator::replay::{digest, Checkpoint, ReplayFile, Replayer};
use topsched_simulator::report::SimReport;
use topsched_simulator::runner::{Runner, SimResult};
use topsched_simulator::scenario::{
    ClusterSource, FaultSource, PolicySource, Scenario, WorkloadSource,
};
use topsched_simulator::topsched_core::model::health::ComponentRef;
use topsched_simulator::topsched_core::model::health::HealthState;
use topsched_simulator::topsched_core::model::ids::{GpuId, NodeId};
use topsched_simulator::topsched_runtime::testing::{ClusterPreset, TenancyPreset};
use topsched_simulator::{Seed, SimError};
use topsched_testkit::gen::{FaultEvent, FaultPlan};

const HOUR_MS: u64 = 60 * 60 * 1_000;

/// How many seeds are run three times each.
const SEEDS: u64 = 100;

/// A scalable unit of 256 GPUs for `hours` hours: gangs and services
/// every two minutes or so, background jobs, and faults — GPUs, hosts,
/// links, and by the plan the seed draws a crash of the engine.
fn scenario(seed: u64, hours: u64) -> Scenario {
    let text = format!(
        r#"
name: determinism
seed: {seed}
horizon_ms: {horizon}
cluster: {{ preset: hgx-su }}
background: {{ target_bp: 2000, pattern: uniform, runtime: {{ lo: 600000, hi: 5400000 }} }}
workloads:
  synthetic:
    dist:
      training_bp: 8000
      size: {{ pow2: {{ min_exp: 0, max_exp: 5, weights: [4, 4, 4, 3, 2, 1] }} }}
      runtime_ms: {{ lo: 300000, hi: 2700000 }}
      inference: {{ replicas: [1, 3], tp_choices: [1, 2, 4] }}
      spares_bp: 0
    arrivals: {{ poisson: {{ mean_gap_ms: 120000 }} }}
faults:
  model:
    rate_per_million_gpu_hours: 12000
    correlated_bp: 1500
    repair_after_ms: {{ lo: 300000, hi: 3600000 }}
jobs: {{ checkpoint_every_ms: 600000, checkpoint_cost_ms: 20000, restore_cost_ms: 30000, startup_ms: 10000 }}
engine: {{ cycle_interval_ms: 15000, min_gap_ms: 2000 }}
metrics: {{ sample_every_ms: 300000 }}
"#,
        horizon = hours * HOUR_MS,
    );
    Scenario::from_yaml_str(&text).unwrap()
}

fn run(scenario: &Scenario) -> SimResult {
    Runner::new(scenario.clone()).unwrap().run().unwrap()
}

// ---------------------------------------------------------------------
// One scenario is one run
// ---------------------------------------------------------------------

#[test]
fn three_runs_of_each_of_a_hundred_seeds_are_the_same_byte_for_byte() {
    let next = AtomicU64::new(0);
    // Per seed: whether its three runs were the same, the digest of its
    // log, and how much was compared.
    type OfASeed = (u64, bool, u64, u64, usize, usize);
    let done: Mutex<Vec<OfASeed>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism()
        .map_or(2, usize::from)
        .min(8);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed >= SEEDS {
                    break;
                }
                let scenario = scenario(seed, 1);
                let first = run(&scenario);
                let report = SimReport::from(&first, &scenario).deterministic_json();
                let log = first.event_log.to_json_lines();
                let mut same = true;
                for _ in 0..2 {
                    let again = run(&scenario);
                    same &= SimReport::from(&again, &scenario).deterministic_json() == report;
                    same &= again.event_log.to_json_lines() == log;
                    same &= again.checkpoints == first.checkpoints;
                    // The whole report differs in nothing but its
                    // wall-clock part.
                    let whole: serde_json::Value =
                        serde_json::from_str(&SimReport::from(&again, &scenario).to_json())
                            .unwrap();
                    same &= topsched_testkit::invariants::canonical_json(&whole["deterministic"])
                        == report;
                }
                done.lock().unwrap().push((
                    seed,
                    same,
                    digest(first.event_log.entries()),
                    first.event_count,
                    report.len(),
                    log.len(),
                ));
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_unstable();
    assert_eq!(done.len() as u64, SEEDS);
    let differing: Vec<u64> = done.iter().filter(|run| !run.1).map(|run| run.0).collect();
    let events: u64 = done.iter().map(|run| run.3).sum();
    let report_bytes: usize = done.iter().map(|run| run.4).sum();
    let log_bytes: usize = done.iter().map(|run| run.5).sum();
    println!(
        "{SEEDS} seeds, three runs each: {} seeds the same in all three, byte for byte; \
         {events} events a run-set, {report_bytes} bytes of reports and {log_bytes} bytes of \
         event logs compared twice over",
        SEEDS as usize - differing.len(),
    );
    assert_eq!(differing, Vec::<u64>::new(), "seeds whose runs differ");
    // And the runs are not all one run: every seed has its own log.
    let logs: BTreeSet<u64> = done.iter().map(|run| run.2).collect();
    assert_eq!(logs.len() as u64, SEEDS);
    assert!(events > 100 * 400, "{events}");
}

// ---------------------------------------------------------------------
// Replay
// ---------------------------------------------------------------------

/// A fault that changes what the scheduler does: a host goes down.
fn host_down() -> FaultEvent {
    FaultEvent::NodeDown {
        node: NodeId::new(3),
    }
}

fn divergence(result: Result<(), SimError>) -> (u64, String) {
    match result {
        Err(SimError::Divergence {
            event_index,
            detail,
        }) => (event_index, detail),
        other => panic!("no divergence: {other:?}"),
    }
}

#[test]
fn a_recording_replays_and_its_file_is_written_and_read() {
    for (seed, every) in [(1, 1_000), (2, 64), (3, 1), (4, 100_000)] {
        let scenario = scenario(seed, 1);
        let result = Runner::new(scenario.clone())
            .unwrap()
            .checkpoint_every(every)
            .run()
            .unwrap();
        // A checkpoint every so many events, and one at the end.
        let events = result.event_count;
        assert_eq!(result.checkpoint_every, every);
        assert_eq!(
            result.checkpoints.len() as u64,
            events.div_ceil(every),
            "seed {seed}"
        );
        for (index, checkpoint) in result.checkpoints.iter().enumerate() {
            let expected = ((index as u64 + 1) * every).min(events);
            assert_eq!(checkpoint.event_index, expected);
        }
        assert!(result
            .checkpoints
            .windows(2)
            .all(|pair| pair[0].time_ms <= pair[1].time_ms));
        assert_eq!(result.checkpoints.last().unwrap().time_ms, HOUR_MS);
        if every > events {
            // One window: its digest is the digest of the whole log.
            assert_eq!(
                result.checkpoints[0].digest,
                digest(result.event_log.entries())
            );
        }

        let file = ReplayFile::new(&scenario, &result).unwrap();
        assert_eq!(file.seed, Seed::new(seed));
        assert_eq!(file.event_count, events);
        assert_eq!(file.checkpoints, result.checkpoints);
        assert_eq!(file.policy_fingerprint, result.policy_fingerprint);
        assert_eq!(file.scenario_fingerprint, file.scenario.fingerprint());
        assert_eq!(
            file.versions["topsched-simulator"],
            env!("CARGO_PKG_VERSION")
        );
        file.validate().unwrap();
        // The scenario is written out in it: nothing of it is a file.
        assert!(file.scenario.files().is_empty());
        assert!(matches!(file.scenario.policy, PolicySource::Inline(_)));
        assert_eq!(file.scenario.policy().unwrap(), scenario.policy().unwrap());

        // Written and read, it is the same file, and replays.
        let json = file.to_json();
        let read = ReplayFile::from_json(&json).unwrap();
        assert_eq!(read, file);
        assert_eq!(read.to_json(), json);
        Replayer::verify(&read).unwrap();
    }

    // To a file and back.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("replay-file");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scenario = scenario(5, 1);
    let result = run(&scenario);
    let file = ReplayFile::new(&scenario, &result).unwrap();
    file.save(dir.join("run.replay.json")).unwrap();
    let read = ReplayFile::load(dir.join("run.replay.json")).unwrap();
    assert_eq!(read, file);
    assert_eq!(read.log(), None);
    Replayer::verify(&read).unwrap();
    // What is no replay file says where it is not.
    let error =
        ReplayFile::from_json(&file.to_json().replace("\"time_ms\"", "\"when\"")).unwrap_err();
    assert!(
        error
            .path()
            .is_some_and(|path| path.starts_with("checkpoints[0]")),
        "{error}"
    );
    assert!(matches!(
        ReplayFile::load(dir.join("none.json")).unwrap_err(),
        SimError::Io(_)
    ));
    // A run that kept no checkpoints has nothing to be held against.
    let bare = Runner::new(scenario.clone())
        .unwrap()
        .checkpoint_every(0)
        .run()
        .unwrap();
    assert_eq!((bare.checkpoint_every, bare.checkpoints.len()), (0, 0));
    assert_eq!(bare.event_log, result.event_log);
    let error = ReplayFile::new(&scenario, &bare).unwrap_err();
    assert_eq!(error.path(), Some("checkpoint_every"), "{error}");
    // A result is of its own scenario and no other.
    let error = ReplayFile::new(&self::scenario(6, 1), &result).unwrap_err();
    assert!(error.to_string().contains("fingerprint"), "{error}");
}

#[test]
fn a_fault_planted_in_a_replay_is_found_at_the_event_it_was_planted_at() {
    let scenario = scenario(40, 2);
    let result = Runner::new(scenario.clone())
        .unwrap()
        .checkpoint_every(64)
        .run()
        .unwrap();
    let events = result.event_count;
    assert!(events > 700, "{events}");
    // The file alone: no log is kept with it.
    let file = ReplayFile::new(&scenario, &result).unwrap();
    assert_eq!(file.log(), None);
    Replayer::verify(&file).unwrap();

    // At the very start, either side of a checkpoint, in the middle of
    // a window, in the last window, and before the last event of all.
    let places = [
        0,
        1,
        63,
        64,
        65,
        200,
        511,
        512,
        events / 2,
        events - 40,
        events - 1,
    ];
    for planted in places {
        let found = Replayer::new().inject(planted, host_down()).check(&file);
        let (event_index, detail) = divergence(found);
        assert_eq!(
            event_index, planted,
            "planted after {planted} events: {detail}"
        );
        // Both entries are there: what the replay wrote, the note of
        // the fault, and what the recording has in its place.
        assert!(detail.contains("replayed {"), "{detail}");
        assert!(detail.contains(r#""code":"injected""#), "{detail}");
        assert!(detail.contains("NodeDown"), "{detail}");
        assert!(detail.contains("recorded "), "{detail}");
        assert!(detail.contains(" of the event log"), "{detail}");
        let recorded = detail
            .split_once("recorded ")
            .and_then(|(_, rest)| rest.split_once(", replayed "))
            .map(|(recorded, _)| recorded.to_owned())
            .unwrap();
        // The recorded entry is the one the log of the recording has
        // at that place, which the file does not hold: the replayer
        // has run the window again to have it.
        let entry: usize = detail
            .split_once("entry ")
            .and_then(|(_, rest)| rest.split_once(' '))
            .map(|(number, _)| number.parse().unwrap())
            .unwrap();
        let expected = result.event_log.entries().get(entry).map_or_else(
            || "nothing".to_owned(),
            topsched_testkit::invariants::canonical_json,
        );
        assert_eq!(recorded, expected, "planted after {planted} events");
    }
    println!(
        "{} faults planted in replays of a run of {events} events, each found at its event",
        places.len()
    );

    // A fault planted after the run is over is no fault of the run.
    Replayer::new()
        .inject(events, host_down())
        .check(&file)
        .unwrap();
    // Two: the first is where they part.
    let found = Replayer::new()
        .inject(300, host_down())
        .inject(90, FaultEvent::EngineCrash)
        .check(&file);
    assert_eq!(divergence(found).0, 90);
}

/// For each event of a plain run of `scenario`, how long the log was
/// once it was carried out.
fn log_lengths(scenario: &Scenario) -> Vec<usize> {
    let mut runner = Runner::new(scenario.clone()).unwrap();
    let mut lengths = Vec::new();
    while runner.advance().unwrap().is_some() {
        let world = runner.world();
        lengths.push(world.event_log.len() + world.runtime.log().len());
    }
    lengths
}

#[test]
fn a_fault_planted_in_a_recording_is_found_where_the_replay_first_writes_otherwise() {
    let scenario = scenario(41, 2);
    let lengths = log_lengths(&scenario);
    let events = lengths.len() as u64;
    // Whether event `index` of a plain run writes into the log.
    let writes = |index: usize| lengths[index] > if index == 0 { 0 } else { lengths[index - 1] };
    // The first event at or after `index` that does.
    let next_writer = |index: usize| (index..lengths.len()).find(|at| writes(*at)).unwrap();

    let mut exact = 0;
    let mut later = 0;
    for planted in [70_usize, 130, 257, 400, 640, 641, 642, 643, 644, 645] {
        // The recording has the fault; the replay, which runs the
        // scenario as it is written, has not.
        let recording = Runner::new(scenario.clone())
            .unwrap()
            .checkpoint_every(64)
            .inject(planted as u64, host_down())
            .run()
            .unwrap();
        assert_ne!(recording.event_count, 0);
        let bare = ReplayFile::new(&scenario, &recording).unwrap();
        let file = bare.clone().with_log(recording.event_log.clone());

        // With the recording's log: the entry, and the event of the
        // replay that wrote something else in its place.
        let (event_index, detail) = divergence(Replayer::verify(&file));
        // The first event of the replay, from the one the fault was
        // planted before, that writes into the log — or the last of
        // the window, if none in it does.
        let expected = next_writer(planted).min(planted / 64 * 64 + 63);
        assert_eq!(
            event_index, expected as u64,
            "planted after {planted} events: {detail}"
        );
        assert!(detail.contains(r#"recorded {"#), "{detail}");
        assert!(
            detail
                .split_once("replayed")
                .is_some_and(|(recorded, _)| recorded.contains(r#""code":"injected""#)),
            "{detail}"
        );
        if expected == planted {
            exact += 1;
        } else {
            later += 1;
        }
        // The same from a replayer that is handed the log.
        let handed = Replayer::new()
            .recorded_log(recording.event_log.clone())
            .check(&bare);
        assert_eq!(divergence(handed).0, expected as u64);

        // Without it, a plain run does not come to the recording
        // either, and the window is all that can be named.
        let (event_index, detail) = divergence(Replayer::verify(&bare));
        assert_eq!(event_index, (planted as u64 / 64) * 64, "{detail}");
        assert!(detail.contains("cannot be said"), "{detail}");
        assert!(detail.contains("digest"), "{detail}");
    }
    println!(
        "10 faults planted in recordings of {events} events: {exact} found at the event they \
         were planted before, {later} at the next event that writes"
    );
    assert!(exact >= 3 && later >= 1, "{exact} exact, {later} later");
}

#[test]
fn a_recording_that_was_changed_is_refused_or_found_out() {
    let scenario = scenario(42, 1);
    let result = Runner::new(scenario.clone())
        .unwrap()
        .checkpoint_every(100)
        .run()
        .unwrap();
    let file = ReplayFile::new(&scenario, &result).unwrap();
    Replayer::verify(&file).unwrap();
    let windows = file.checkpoints.len();
    assert!(windows > 4);

    // The scenario, the seed, the versions, the policy: refused before
    // anything runs, by the field.
    let refused = |change: &dyn Fn(&mut ReplayFile)| {
        let mut changed = file.clone();
        change(&mut changed);
        let error = Replayer::verify(&changed).unwrap_err();
        (error.path().map(str::to_owned), error.to_string())
    };
    let (path, text) = refused(&|file| file.scenario.horizon_ms += 1);
    assert_eq!(path.as_deref(), Some("scenario"), "{text}");
    assert!(text.contains("has been changed"), "{text}");
    let (path, _) = refused(&|file| file.scenario.name.clear());
    assert_eq!(path.as_deref(), Some("scenario.name"));
    let (path, _) = refused(&|file| file.seed = Seed::new(43));
    assert_eq!(path.as_deref(), Some("seed"));
    let (path, text) = refused(&|file| {
        file.versions.insert("topsched-core".into(), "0.0.9".into());
    });
    assert_eq!(path.as_deref(), Some("versions.topsched-core"), "{text}");
    assert!(text.contains("0.0.9"), "{text}");
    let (path, _) = refused(&|file| {
        file.versions.insert("topsched-other".into(), "1".into());
    });
    assert_eq!(path.as_deref(), Some("versions.topsched-other"));
    let (path, _) = refused(&|file| file.policy_fingerprint ^= 1);
    assert_eq!(path.as_deref(), Some("policy_fingerprint"));
    let (path, _) = refused(&|file| file.checkpoint_every = 0);
    assert_eq!(path.as_deref(), Some("checkpoint_every"));

    // A digest that is not the run's: the window is named.
    for index in [0, 2, windows - 1] {
        let mut changed = file.clone();
        changed.checkpoints[index].digest ^= 0x10;
        let (event_index, detail) = divergence(Replayer::verify(&changed));
        assert_eq!(event_index, index as u64 * 100, "{detail}");
        assert!(detail.contains("cannot be said"), "{detail}");
    }
    // A checkpoint at another event, or another time.
    let mut changed = file.clone();
    changed.checkpoints[1].time_ms += 1;
    assert_eq!(divergence(Replayer::verify(&changed)).0, 100);
    // A recording that ends before the run does, and one that goes on
    // after it.
    let mut short = file.clone();
    short.checkpoints.truncate(windows - 2);
    let (event_index, detail) = divergence(Replayer::verify(&short));
    assert_eq!(event_index, (windows as u64 - 2) * 100, "{detail}");
    assert!(detail.contains("the replay goes on"), "{detail}");
    let mut long = file.clone();
    long.checkpoints.push(Checkpoint {
        event_index: result.event_count + 100,
        time_ms: HOUR_MS,
        digest: 7,
    });
    let (event_index, detail) = divergence(Replayer::verify(&long));
    assert_eq!(event_index, result.event_count, "{detail}");
    assert!(detail.contains("the replay stopped"), "{detail}");

    // A replay can be stopped anywhere, for the world as it was then.
    let world = Replayer::run_to(&file, 321).unwrap();
    assert_eq!(world.counters.events, 321);
    assert!(!world.is_over());
    let world = Replayer::run_to(&file, u64::MAX).unwrap();
    assert!(world.is_over());
    assert_eq!(world.counters.events, result.event_count);
}

// ---------------------------------------------------------------------
// A scenario with nothing left to look up
// ---------------------------------------------------------------------

#[test]
fn a_resolved_scenario_names_no_file_and_runs_as_the_one_it_came_from() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("replay-resolved");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("parts")).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/traces");
    std::fs::copy(fixtures.join("native.jsonl"), dir.join("parts/trace.jsonl")).unwrap();
    // A cluster, a policy and a fault plan in files of their own.
    let spec = ClusterPreset::HgxSu.topology_spec();
    std::fs::write(
        dir.join("parts/cluster.json"),
        serde_json::to_string(&spec).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("parts/policy.toml"), "backfill_enabled = false\n").unwrap();
    let mut plan = FaultPlan {
        events: vec![
            (
                400_000,
                FaultEvent::Repair {
                    component: ComponentRef::Gpu(GpuId::new(9)),
                },
            ),
            (
                20_000,
                FaultEvent::GpuHealth {
                    gpu: GpuId::new(9),
                    state: HealthState::Quarantined,
                },
            ),
            (90_000, FaultEvent::EngineCrash),
        ],
        arrivals: Vec::new(),
    };
    plan.sort();
    std::fs::write(
        dir.join("parts/plan.json"),
        serde_json::to_string(&plan).unwrap(),
    )
    .unwrap();
    let preset = TenancyPreset::Standard;
    let tenancy = serde_json::json!({ "explicit": {
        "tenants": preset.tenants(),
        "projects": preset.projects(),
        "queues": preset.queues(&ClusterPreset::HgxSu.gpu_model(), 256),
        "classes": preset.classes(),
    }});
    let text = format!(
        r#"
name: files
seed: 9
horizon_ms: 1200000
cluster: {{ file: parts/cluster.json }}
tenancy: {tenancy}
policy: {{ file: parts/policy.toml }}
policy_overrides: {{ reservation_min_gpus: 4 }}
workloads:
  trace: {{ path: parts/trace.jsonl, format: native_jsonl, time_scale_bp: 20000 }}
faults: {{ plan: parts/plan.json }}
engine: {{ cycle_interval_ms: 10000, min_gap_ms: 1000 }}
"#
    );
    std::fs::write(dir.join("files.yaml"), text).unwrap();
    let scenario = Scenario::load(dir.join("files.yaml")).unwrap();
    assert_eq!(scenario.files().len(), 4);

    let resolved = scenario.resolved().unwrap();
    // Nothing of it is a file, and it knows none.
    assert!(resolved.files().is_empty());
    assert!(resolved.base_dir().is_none() && resolved.source().is_none());
    assert_eq!(resolved.cluster, ClusterSource::Inline(spec));
    let PolicySource::Inline(policy) = &resolved.policy else {
        panic!("the policy is not written out: {:?}", resolved.policy);
    };
    assert!(!policy.backfill_enabled);
    assert_eq!(policy.reservation_min_gpus, 4);
    assert_eq!(resolved.policy_overrides, None);
    assert_eq!(**policy, scenario.policy().unwrap());
    assert_eq!(resolved.faults, FaultSource::Inline(plan));
    let WorkloadSource::Explicit(listed) = &resolved.workloads else {
        panic!("the trace is not written out: {:?}", resolved.workloads);
    };
    // The trace's workloads that arrive by the horizon, twice as fast.
    // (Eight of the trace's ten records are workloads this cluster
    // can hold.)
    assert_eq!(listed.len(), 8);
    assert_eq!(listed[0].at_ms, 0);
    assert_eq!(listed[7].at_ms, 8_500);
    assert!(listed.windows(2).all(|pair| pair[0].at_ms <= pair[1].at_ms));
    assert!(listed.iter().all(|timed| timed.at_ms <= 1_200_000));
    resolved.validate().unwrap();
    // Its fingerprint is its own, and resolving it again changes
    // nothing.
    assert_ne!(resolved.fingerprint(), scenario.fingerprint());
    let twice = resolved.resolved().unwrap();
    assert_eq!(twice, resolved);
    assert_eq!(twice.fingerprint(), resolved.fingerprint());
    // Written and read, as JSON and as YAML, it is the same scenario.
    let json = serde_json::to_string(&resolved).unwrap();
    assert_eq!(Scenario::from_json_str(&json).unwrap(), resolved);
    assert_eq!(Scenario::from_yaml_str(&json).unwrap(), resolved);

    // It runs as the one it came from: the same events, the same
    // checkpoints, the same summary.
    let from_files = run(&scenario);
    let inline = run(&resolved);
    assert_eq!(inline.event_log, from_files.event_log);
    assert_eq!(inline.checkpoints, from_files.checkpoints);
    assert_eq!(inline.summary, from_files.summary);
    assert_eq!(inline.series, from_files.series);
    assert_eq!(from_files.summary.counters.submitted, 8);
    assert_eq!(from_files.summary.counters.faults["engine_crash"], 1);
    assert_ne!(inline.scenario_fingerprint, from_files.scenario_fingerprint);

    // And the replay file of the run needs none of the files.
    let file = ReplayFile::new(&scenario, &from_files).unwrap();
    assert_eq!(file.scenario, resolved);
    let text = file.to_json();
    std::fs::remove_dir_all(dir.join("parts")).unwrap();
    assert!(Scenario::load(dir.join("files.yaml")).is_err());
    Replayer::verify(&ReplayFile::from_json(&text).unwrap()).unwrap();

    // A trace whose workloads arrive after the horizon: those are not
    // in it.
    std::fs::create_dir_all(dir.join("parts")).unwrap();
    std::fs::copy(fixtures.join("native.jsonl"), dir.join("parts/trace.jsonl")).unwrap();
    let early = format!(
        r#"
name: early
seed: 9
horizon_ms: 8000
cluster: {{ preset: hgx-su }}
workloads:
  trace: {{ path: {}, format: native_jsonl }}
metrics: {{ sample_every_ms: 1000 }}
"#,
        dir.join("parts/trace.jsonl").display()
    );
    let early = Scenario::from_yaml_str(&early).unwrap();
    let written_out = early.resolved().unwrap();
    let WorkloadSource::Explicit(listed) = &written_out.workloads else {
        panic!("the trace is not written out");
    };
    assert!(listed.len() < 8, "{}", listed.len());
    assert!(listed.iter().all(|timed| timed.at_ms <= 8_000));
    let (from_trace, inline) = (run(&early), run(&written_out));
    assert_eq!(from_trace.summary.counters.submitted, listed.len() as u64);
    assert_eq!(inline.event_log, from_trace.event_log);

    // A plan that is written out is held to the order of time, as one
    // in a file is.
    let mut unsorted = resolved.clone();
    let FaultSource::Inline(plan) = &mut unsorted.faults else {
        panic!("the plan is not written out");
    };
    plan.events.reverse();
    assert_eq!(
        unsorted.validate().unwrap_err().path(),
        Some("faults.inline")
    );
}
