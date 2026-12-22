//! Determinism of the stepped runtime, measured and asserted: runs
//! made the same way write event logs that are the same byte for
//! byte, and what the logs say is what happened.

use std::collections::{BTreeMap, BTreeSet};

use topsched_runtime::core::cycle::rng::{DetRng, SplitMix64};
use topsched_runtime::embedded::{AgentBehaviour, Event, EventLog, Sender, SteppedRuntime};
use topsched_runtime::prelude::*;
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory, WorkloadMix};

/// What one run is made of.
#[derive(Clone, Copy, Debug)]
struct Scenario {
    cluster: ClusterPreset,
    seed: u64,
    workloads: u64,
    steps: u64,
}

/// What a run came to.
struct Run {
    log: EventLog,
    bytes: Vec<u8>,
    /// The workloads and where each stands, as stored at the end.
    records: String,
    findings: Vec<String>,
}

/// Runs `scenario`: workloads handed in at random steps, steps of
/// random lengths, a withdrawal now and then, all drawn from the
/// scenario's seed. With `looking`, the views and the checks are read
/// between the steps, as a test that watches would.
fn run(scenario: Scenario, looking: bool) -> Run {
    let bundle = BootstrapBundle::standard(scenario.cluster);
    let mut factory = WorkloadFactory::new(&bundle, scenario.seed);
    let mut runtime = SteppedRuntime::new(
        bundle,
        EngineConfig::default(),
        Some(AgentBehaviour::default().with_seed(scenario.seed)),
    )
    .unwrap();
    let mut rng = SplitMix64::for_stream(scenario.seed, "scenario");
    let mix = WorkloadMix {
        runtime_ms: (1_000, 20_000),
        ..WorkloadMix::default()
    };
    let mut handed_in: Vec<WorkloadId> = Vec::new();
    let mut left = scenario.workloads;
    for step in 0..scenario.steps {
        // The workloads in the first half of the run, a few a step,
        // and whatever is left at the end of it.
        let arriving = match step {
            _ if step < scenario.steps / 2 => rng
                .below(1 + 4 * scenario.workloads / scenario.steps)
                .min(left),
            _ => left,
        };
        for _ in 0..arriving {
            let workload = factory.at(runtime.now()).random(mix.clone());
            handed_in.push(workload.id().clone());
            runtime.submit(workload).unwrap();
        }
        left -= arriving;
        if !handed_in.is_empty() && rng.below(25) == 0 {
            let id = &handed_in[rng.below(handed_in.len() as u64) as usize];
            // Refused if it has ended: that is part of the run too.
            let _ = runtime.withdraw(id);
        }
        runtime.step().unwrap();
        if looking {
            let _ = runtime.mirror_view();
            let _ = runtime.allocations().len();
            let _ = runtime.log().to_json_lines();
            if step % 16 == 0 {
                assert_eq!(runtime.check(), Vec::<String>::new());
            }
        }
        runtime.advance(100 + rng.below(900));
    }
    let records = runtime
        .engine()
        .mirror()
        .records
        .iter()
        .map(|(id, (record, _))| format!("{id}={}", record.status.kind()))
        .collect::<Vec<_>>()
        .join(",");
    Run {
        bytes: runtime.log().to_json_lines().into_bytes(),
        records,
        findings: runtime.check(),
        log: runtime.log().clone(),
    }
}

const SCENARIOS: [Scenario; 4] = [
    Scenario {
        cluster: ClusterPreset::Tiny,
        seed: 1,
        workloads: 40,
        steps: 160,
    },
    Scenario {
        cluster: ClusterPreset::HgxSu,
        seed: 2,
        workloads: 120,
        steps: 160,
    },
    Scenario {
        cluster: ClusterPreset::Nvl72Su,
        seed: 3,
        workloads: 120,
        steps: 120,
    },
    Scenario {
        cluster: ClusterPreset::Nvl72Two,
        seed: 4,
        workloads: 120,
        steps: 100,
    },
];

/// FNV-1a, to name a log by in the output.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[test]
fn the_same_run_writes_the_same_log_byte_for_byte() {
    let mut total = 0;
    for scenario in SCENARIOS {
        let first = run(scenario, false);
        // Three more times; one of them watched between the steps.
        for again in 0..3 {
            let other = run(scenario, again == 1);
            assert_eq!(first.bytes.len(), other.bytes.len(), "{scenario:?}");
            if first.bytes != other.bytes {
                let at = first
                    .bytes
                    .iter()
                    .zip(&other.bytes)
                    .position(|(a, b)| a != b)
                    .unwrap();
                let line = first.bytes[..at].iter().filter(|b| **b == b'\n').count();
                panic!(
                    "{scenario:?}: run {again} differs from the first at byte {at}, line {}:\n{}\n{}",
                    line + 1,
                    String::from_utf8_lossy(&first.bytes).lines().nth(line).unwrap(),
                    String::from_utf8_lossy(&other.bytes).lines().nth(line).unwrap(),
                );
            }
            assert_eq!(first.records, other.records, "{scenario:?}");
            assert_eq!(first.log, other.log);
        }
        assert_eq!(first.findings, Vec::<String>::new(), "{scenario:?}");
        // A log worth comparing: every kind of event, and many.
        let counts = first.log.counts();
        for (kind, least) in [
            ("submission", 10),
            ("signal", 50),
            ("unit", 100),
            ("notice", 5),
            ("decision", 100),
        ] {
            assert!(
                counts.get(kind).copied().unwrap_or(0) >= least,
                "{scenario:?}: {counts:?}"
            );
        }
        assert_eq!(counts["submission"], scenario.workloads, "{scenario:?}");
        assert!(!counts.contains_key("lost"), "{scenario:?}");
        total += first.bytes.len();
        println!(
            "determinism: {:?} seed {}: 4 runs of {} steps wrote the same {} events, {} bytes, \
             digest {:016x}; {counts:?}",
            scenario.cluster,
            scenario.seed,
            scenario.steps,
            first.log.len(),
            first.bytes.len(),
            digest(&first.bytes),
        );
    }
    println!("determinism: {total} bytes of log compared byte for byte, four runs each");
}

#[test]
fn another_seed_is_another_run() {
    let base = SCENARIOS[1];
    let first = run(base, false);
    let mut digests = BTreeSet::from([digest(&first.bytes)]);
    for seed in 10..14 {
        let other = run(Scenario { seed, ..base }, false);
        assert_ne!(first.bytes, other.bytes, "seed {seed}");
        assert_eq!(other.findings, Vec::<String>::new(), "seed {seed}");
        assert!(digests.insert(digest(&other.bytes)), "seed {seed}");
    }
    // The agent's seed alone is enough to make another run.
    let with_agent = |seed: u64| {
        let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
        let mut factory = WorkloadFactory::new(&bundle, 1);
        let mut runtime = SteppedRuntime::new(
            bundle,
            EngineConfig::default(),
            Some(AgentBehaviour::default().with_seed(seed)),
        )
        .unwrap();
        for _ in 0..40 {
            runtime
                .submit(factory.random(WorkloadMix::default()))
                .unwrap();
        }
        runtime.run_for(40_000, 250).unwrap();
        runtime.log().to_json_lines()
    };
    assert_eq!(with_agent(1), with_agent(1));
    assert_ne!(with_agent(1), with_agent(2));
}

#[test]
fn the_log_says_what_happened() {
    for scenario in SCENARIOS {
        let run = run(scenario, false);
        let log = &run.log;
        let context = format!("{scenario:?}");

        let mut submitted: BTreeMap<WorkloadId, u64> = BTreeMap::new();
        let mut last_revision = Revision::ZERO;
        let mut last_unit: Option<(u64, u32)> = None;
        let mut units: BTreeSet<(u64, u32)> = BTreeSet::new();
        let mut last_notice: Option<NoticeId> = None;
        let mut decided: BTreeMap<u64, u64> = BTreeMap::new();
        let mut committed: BTreeMap<u64, u64> = BTreeMap::new();
        // The allocations the scheduler asked to be released, and
        // those the agent has started.
        let mut started: BTreeSet<AllocationId> = BTreeSet::new();
        let mut placed: BTreeSet<WorkloadId> = BTreeSet::new();
        let mut finished: BTreeSet<WorkloadId> = BTreeSet::new();
        let mut last = (0, Timestamp::UNIX_EPOCH);

        for entry in log.entries() {
            // In order of step and of time.
            assert!((entry.step, entry.at) >= last, "{context}: {entry:?}");
            last = (entry.step, entry.at);
            match &entry.event {
                Event::Submission {
                    workload,
                    revision,
                    gpus,
                    ..
                } => {
                    assert!(submitted.insert(workload.clone(), entry.step).is_none());
                    // The store's revisions never go back, across
                    // submissions and units alike.
                    assert!(*revision > last_revision, "{context}: {entry:?}");
                    last_revision = *revision;
                    assert!(*gpus >= 1);
                }
                Event::Unit {
                    cycle,
                    seq,
                    revision,
                } => {
                    // A unit that writes nothing, such as one that
                    // says a workload still waits, leaves the
                    // revision where it was.
                    assert!(*revision >= last_revision, "{context}: {entry:?}");
                    last_revision = *revision;
                    // Units in the order of their cycles, and within a
                    // cycle of their numbers; none twice.
                    assert!(Some((*cycle, *seq)) > last_unit, "{context}: {entry:?}");
                    last_unit = Some((*cycle, *seq));
                    units.insert((*cycle, *seq));
                    *committed.entry(*cycle).or_default() += 1;
                }
                Event::Decision(record) => {
                    // A decision is of a cycle whose units committed
                    // in this step.
                    assert!(
                        committed.contains_key(&record.cycle),
                        "{context}: {entry:?}"
                    );
                    *decided.entry(record.cycle).or_default() += 1;
                    if let Some(workload) = &record.workload {
                        // Nothing is decided about a workload before
                        // it was handed in.
                        let since = submitted.get(workload).expect("a submitted workload");
                        assert!(*since < entry.step, "{context}: {entry:?}");
                        if matches!(record.kind, DecisionKind::Placed | DecisionKind::Backfilled) {
                            placed.insert(workload.clone());
                        }
                    }
                }
                Event::Notice { id, .. } => {
                    // Notices in the order of their IDs, each of a
                    // unit that committed.
                    assert!(Some(*id) > last_notice, "{context}: {entry:?}");
                    last_notice = Some(*id);
                    assert!(units.contains(&(id.cycle, id.seq)), "{context}: {entry:?}");
                }
                Event::Signal { from, signal } => match signal {
                    Signal::Started { allocation } => {
                        assert_eq!(*from, Sender::Agent);
                        assert!(
                            started.insert(allocation.clone()),
                            "started once: {entry:?}"
                        );
                    }
                    Signal::JobFinished { workload } => {
                        // Only what was placed runs, and only what
                        // runs finishes; once.
                        assert!(placed.contains(workload), "{context}: {entry:?}");
                        assert!(finished.insert(workload.clone()), "{context}: {entry:?}");
                    }
                    Signal::Withdraw { workload } => {
                        assert_eq!(*from, Sender::Caller);
                        assert!(submitted.contains_key(workload));
                    }
                    _ => {}
                },
                Event::Lost { .. } => panic!("{context}: decisions were lost"),
                // Nobody takes notes in these runs.
                Event::Note { .. } => panic!("{context}: a note nobody took: {entry:?}"),
            }
        }
        // Every unit carries one decision.
        assert_eq!(decided, committed, "{context}");
        // The log and the store agree on who is there: every workload
        // handed in is stored, and nothing else.
        let stored: BTreeSet<&str> = run
            .records
            .split(',')
            .map(|record| record.split('=').next().unwrap())
            .collect();
        let logged: BTreeSet<&str> = submitted.keys().map(WorkloadId::as_str).collect();
        assert_eq!(stored, logged, "{context}");
        // And on who has ended: what finished is ended in the store.
        for workload in &finished {
            assert!(
                run.records.contains(&format!("{workload}=ended")),
                "{context}: {workload} finished and is not ended"
            );
        }
        println!(
            "correctness: {:?}: {} events in order; {} units, each with its decision; {} placed, \
             {} started, {} finished",
            scenario.cluster,
            log.len(),
            units.len(),
            placed.len(),
            started.len(),
            finished.len()
        );
        assert!(
            !placed.is_empty() && !started.is_empty() && !finished.is_empty(),
            "{context}"
        );
    }
}

#[test]
fn a_log_read_back_and_written_again_is_the_same_bytes() {
    let run = run(SCENARIOS[0], false);
    let text = String::from_utf8(run.bytes.clone()).unwrap();
    let back = EventLog::from_json_lines(&text).unwrap();
    assert_eq!(back, run.log);
    assert_eq!(back.to_json_lines().into_bytes(), run.bytes);
}
