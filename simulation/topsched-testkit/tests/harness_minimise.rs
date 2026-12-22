//! Minimisation: planted bugs are reduced to exactly what causes them.
//!
//! * **Fault plans.** Fifty seeded fault plans, each with a bug planted
//!   that shows only when two events of the plan are both there, and
//!   again with three: delta debugging must hand back those events and
//!   no other, within 2 000 runs.
//! * **A scheduler.** A stepped runtime with a bug planted that one
//!   workload of a generated scenario sets off: the scenario — some
//!   twenty workloads and a fault plan — must come down to that one
//!   workload and no fault at all, through the harness, which writes
//!   the minimised case next to the failure file.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use topsched_testkit::gen::{expand, generate_plan, FaultEvent, FaultModel, FaultPlan};
use topsched_testkit::harness::{
    minimise, minimise_scenario, Failure, MinimiseStatus, PropertyRun,
};
use topsched_testkit::invariants::{Invariant, InvariantSet, Severity, StateSubject, Violation};
use topsched_testkit::topsched_core::model::ids::WorkloadId;
use topsched_testkit::topsched_core::model::workload::Workload;
use topsched_testkit::topsched_core::topology::loader::from_spec;
use topsched_testkit::topsched_core::topology::Topology;
use topsched_testkit::topsched_runtime::embedded::{AgentBehaviour, SteppedRuntime};
use topsched_testkit::topsched_runtime::engine::EngineConfig;
use topsched_testkit::topsched_runtime::store::{AnyCodec, Key, TypedStore};
use topsched_testkit::topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, WorkloadFactory,
};
use topsched_testkit::{Rng, Seed};

/// The runs a minimisation may take.
const MAX_RUNS: u32 = 2_000;

/// The plans a planted bug is looked for in.
const PLANS: u64 = 50;

/// A model that makes a fault every few minutes on a small cluster.
fn busy() -> FaultModel {
    FaultModel {
        rate_per_million_gpu_hours: 400_000,
        ..FaultModel::default()
    }
}

/// The cluster the plans are drawn on: 256 GPUs.
fn cluster() -> Topology {
    from_spec(&ClusterPreset::HgxSu.topology_spec()).unwrap()
}

/// Plants a bug in each of fifty plans that needs `culprits` of the
/// plan's events to show, and has it minimised.
fn planted_in_plans(culprits: u64) -> (u32, u64, usize, usize) {
    let topology = cluster();
    let (mut most_runs, mut all_runs) = (0, 0_u64);
    let (mut smallest, mut largest) = (usize::MAX, 0);
    for seed in 0..PLANS {
        let seed = Seed::new(seed);
        let plan = generate_plan(
            &busy(),
            &topology,
            6 * 60 * 60 * 1_000,
            &mut Rng::new(seed.derive("plan")),
        );
        assert!(
            plan.events.len() >= 40,
            "seed {seed}: {} events",
            plan.events.len()
        );
        smallest = smallest.min(plan.events.len());
        largest = largest.max(plan.events.len());

        // The culprits: events of the plan, each unlike every other
        // event of it, so that "it is there" is plain.
        let mut rng = Rng::new(seed.derive("culprits"));
        let mut planted: Vec<(u64, FaultEvent)> = Vec::new();
        while (planted.len() as u64) < culprits {
            let event = rng.pick(&plan.events).unwrap().clone();
            let alone = plan.events.iter().filter(|other| **other == event).count() == 1;
            if alone && !planted.contains(&event) {
                planted.push(event);
            }
        }
        // In the plan's order: what is handed back keeps the order.
        planted.sort_by_key(|event| plan.events.iter().position(|other| other == event));
        let fails =
            |events: &[(u64, FaultEvent)]| planted.iter().all(|culprit| events.contains(culprit));

        let found = minimise(plan.events.clone(), fails, MAX_RUNS);
        assert_eq!(found.status, MinimiseStatus::Minimal, "seed {seed}");
        assert_eq!(
            found.items,
            planted,
            "seed {seed}: a plan of {} events was not reduced to its {culprits} culprits",
            plan.events.len()
        );
        assert!(found.runs <= MAX_RUNS, "seed {seed}: {} runs", found.runs);
        most_runs = most_runs.max(found.runs);
        all_runs += u64::from(found.runs);
    }
    (most_runs, all_runs / PLANS, smallest, largest)
}

#[test]
fn a_two_event_bug_is_reduced_to_its_two_events_in_fifty_plans() {
    let (most, mean, smallest, largest) = planted_in_plans(2);
    println!(
        "minimise: 2 culprits in {PLANS} plans of {smallest} to {largest} events: exactly the \
         culprits every time, in {most} runs at most, {mean} on average (limit {MAX_RUNS})"
    );
}

#[test]
fn a_three_event_bug_is_reduced_to_its_three_events_in_fifty_plans() {
    let (most, mean, smallest, largest) = planted_in_plans(3);
    println!(
        "minimise: 3 culprits in {PLANS} plans of {smallest} to {largest} events: exactly the \
         culprits every time, in {most} runs at most, {mean} on average (limit {MAX_RUNS})"
    );
}

// ---------------------------------------------------------------------
// A scheduler with a bug planted
// ---------------------------------------------------------------------

/// The size of the gang that sets the planted bug off. No other
/// workload of a scenario has it.
const CULPRIT_GPUS: usize = 12;

/// The steps a scenario is run for, half a second apart.
const STEPS: u64 = 10;

/// The planted bug, as an invariant: "no allocation has twelve
/// ranks". The scheduler breaks it whenever it places a gang of
/// twelve.
struct NoGangOfTwelve;

impl Invariant<StateSubject<'_>> for NoGangOfTwelve {
    fn name(&self) -> &'static str {
        "planted_no_gang_of_twelve"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        for allocation in subject.occupying() {
            if allocation.ranks().len() == CULPRIT_GPUS {
                out.push(
                    Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "allocation {} of workload {} has {CULPRIT_GPUS} ranks",
                            allocation.id(),
                            allocation.workload()
                        ),
                    )
                    .about(format!("workload/{}", allocation.workload())),
                );
            }
        }
    }
}

/// A generated scenario: workloads, of which one is the culprit, and
/// faults.
struct Scenario {
    bundle: BootstrapBundle,
    topology: Arc<Topology>,
    workloads: Vec<Workload>,
    faults: FaultPlan,
    culprit: WorkloadId,
}

fn scenario(seed: Seed, rng: &mut Rng) -> Scenario {
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
    let topology = Arc::new(from_spec(&bundle.topology).unwrap());
    let mut factory = WorkloadFactory::new(&bundle, seed.get());
    let mut workloads = Vec::new();
    for _ in 0..rng.range_inclusive(16, 24) {
        let workload = if rng.bernoulli_bp(2_500) {
            factory.inference(rng.range_inclusive_u32(1, 2), 2).unwrap()
        } else {
            let gpus = *rng.pick(&[1, 2, 4, 8]).unwrap();
            factory.training(gpus, gpus.min(4), 1, None).unwrap()
        };
        workloads.push(workload);
    }
    let culprit = factory.training(CULPRIT_GPUS as u32, 4, 1, None).unwrap();
    let id = culprit.id().clone();
    let at = rng.below(workloads.len() as u64 + 1) as usize;
    workloads.insert(at, culprit);
    // A fault every few seconds of the run, on average.
    let model = FaultModel {
        rate_per_million_gpu_hours: 40_000_000,
        ..FaultModel::default()
    };
    let faults = generate_plan(
        &model,
        &topology,
        STEPS * 60_000,
        &mut Rng::new(seed.derive("faults")),
    );
    Scenario {
        bundle,
        topology,
        workloads,
        faults,
        culprit: id,
    }
}

impl Scenario {
    /// Runs `workloads` under `faults` on a new scheduler and returns
    /// what the invariants — the standard set and the planted one —
    /// find, at the first step they find anything. A minute of the
    /// plan is a step of the run; the faults begin after the second
    /// step.
    fn run(&self, workloads: &[Workload], faults: &FaultPlan) -> Vec<Violation> {
        let mut runtime = SteppedRuntime::new(
            self.bundle.clone(),
            EngineConfig::default(),
            Some(AgentBehaviour::instant()),
        )
        .unwrap();
        for workload in workloads {
            runtime.submit(workload.clone()).unwrap();
        }
        let typed = TypedStore::new(runtime.store().clone(), AnyCodec::default());
        let mut due = faults.events.iter().peekable();
        for step in 0..STEPS {
            while let Some((_, event)) = due.next_if(|(time, _)| time / 60_000 + 2 <= step) {
                for record in expand(event, &self.topology, runtime.now()) {
                    typed
                        .put_typed(&Key::health(&record.component()), &record, None)
                        .unwrap();
                }
            }
            runtime.step().unwrap();
            runtime.advance(500);
            let mirror = runtime.engine().mirror();
            let found = InvariantSet::<StateSubject<'_>>::standard()
                .add(NoGangOfTwelve)
                .check(&StateSubject::of_mirror(mirror));
            if !found.is_empty() {
                return found;
            }
        }
        Vec::new()
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("harness-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn a_planted_runtime_bug_is_reduced_to_the_one_culprit_workload() {
    const SEEDS: u64 = 4;
    let dir = scratch("planted-runtime");
    let run = PropertyRun::new("topsched-testkit", "a_planted_runtime_bug")
        .seeds(SEEDS)
        .failure_dir(&dir)
        // The seeds of this test are its own, whatever is set outside.
        .env(|_| None);
    let report = run.try_run(|seed, rng| {
        let scenario = scenario(seed, rng);
        let violations = scenario.run(&scenario.workloads, &scenario.faults);
        if violations.is_empty() {
            return Ok(());
        }
        let small = minimise_scenario(
            &scenario.workloads,
            &scenario.faults,
            |workloads, faults| !scenario.run(workloads, faults).is_empty(),
        );
        Err(Failure::new(violations).with_artefact(&small.to_json()))
    });

    // The bug is planted in every scenario, and found in every one.
    assert_eq!(report.failures.len() as u64, SEEDS, "{}", report.summary());
    let mut runs = Vec::new();
    for failed in &report.failures {
        let seed = failed.seed;
        let scenario = scenario(seed, &mut Rng::new(seed));
        assert!(scenario.workloads.len() >= 17 && !scenario.faults.events.is_empty());
        // What was violated is the planted invariant, and nothing of
        // the standard set.
        let names: BTreeSet<&str> = failed
            .failure
            .violations
            .iter()
            .map(|found| found.invariant)
            .collect();
        assert_eq!(
            names,
            BTreeSet::from(["planted_no_gang_of_twelve"]),
            "seed {seed}"
        );

        // The artefact: one workload, the culprit; no fault; minimal.
        let artefact = failed.failure.artefact.as_ref().unwrap();
        let left: Vec<&str> = artefact["workloads"]
            .as_array()
            .unwrap()
            .iter()
            .map(|workload| workload["id"].as_str().unwrap())
            .collect();
        assert_eq!(left, [scenario.culprit.as_str()], "seed {seed}");
        assert_eq!(
            artefact["faults"].as_array().unwrap().len(),
            0,
            "seed {seed}"
        );
        assert_eq!(artefact["minimal"], true, "seed {seed}");
        assert_eq!(artefact["original"]["workloads"], scenario.workloads.len());
        assert_eq!(
            artefact["original"]["fault_events"],
            scenario.faults.events.len()
        );
        let spent = artefact["runs"].as_u64().unwrap();
        assert!(
            spent <= 2 * u64::from(MAX_RUNS),
            "seed {seed}: {spent} runs"
        );
        runs.push((
            scenario.workloads.len(),
            scenario.faults.events.len(),
            spent,
        ));

        // The minimised case is beside the failure file, and holds the
        // same.
        let file = failed.file.as_ref().unwrap();
        assert_eq!(file, &run.failure_file(seed));
        let beside = file.with_extension("min.json");
        assert!(beside.is_file(), "{}", beside.display());
        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&beside).unwrap()).unwrap();
        assert_eq!(&written, artefact, "seed {seed}");
        let whole: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        assert_eq!(&whole["artefact"], artefact);
        assert_eq!(whole["seed"], seed.to_string());

        // And it is the culprit indeed: alone it fails, and the
        // scenario without it does not.
        let alone: Vec<Workload> = scenario
            .workloads
            .iter()
            .filter(|workload| workload.id() == &scenario.culprit)
            .cloned()
            .collect();
        assert!(!scenario.run(&alone, &FaultPlan::default()).is_empty());
        let without: Vec<Workload> = scenario
            .workloads
            .iter()
            .filter(|workload| workload.id() != &scenario.culprit)
            .cloned()
            .collect();
        assert!(
            scenario.run(&without, &scenario.faults).is_empty(),
            "seed {seed}"
        );
    }
    println!(
        "minimise: a planted runtime bug in {SEEDS} scenarios (workloads, fault events, runs to \
         minimise): {runs:?}; each reduced to its one culprit workload and no fault"
    );
}

#[test]
fn a_scenario_that_does_not_fail_is_left_as_it_is() {
    let seed = Seed::new(3);
    let scenario = scenario(seed, &mut Rng::new(seed));
    let found = minimise_scenario(&scenario.workloads, &scenario.faults, |_, _| false);
    assert!(!found.failed() && !found.is_minimal());
    assert_eq!(found.workloads, scenario.workloads);
    assert_eq!(found.faults, scenario.faults);
    assert_eq!((found.runs, found.written.clone()), (1, None));

    // Outside a run nothing is written, until it is asked for.
    let two = minimise_scenario(
        &scenario.workloads,
        &scenario.faults,
        |workloads, faults| {
            workloads
                .iter()
                .any(|workload| workload.id() == &scenario.culprit)
                && faults.events.contains(&scenario.faults.events[0])
        },
    );
    assert!(two.is_minimal() && two.written.is_none());
    assert_eq!(two.workloads.len(), 1);
    assert_eq!(two.faults.events, [scenario.faults.events[0].clone()]);
    let dir = scratch("beside");
    let written = two
        .write_beside(&dir.join("some_test-0x0000000000000003.json"))
        .unwrap();
    assert_eq!(written, dir.join("some_test-0x0000000000000003.min.json"));
    let read: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(written).unwrap()).unwrap();
    assert_eq!(read, two.to_json());
}
