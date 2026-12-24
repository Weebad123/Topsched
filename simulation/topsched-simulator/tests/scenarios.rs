//! Scenario safety: the bundled scenarios load and hold together, every
//! rule refuses what breaks it at the exact field path, and the
//! fingerprint tells apart scenarios that differ in any field while
//! keeping one for scenarios that say the same.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use topsched_simulator::scenario::{
    AdversarialSet, ArrivalPattern, ClusterSource, FaultSource, PolicySource, Scenario,
    TenancySource, WorkloadSource,
};
use topsched_simulator::topsched_core::model::tenancy::Queue;
use topsched_simulator::topsched_core::topology::loader::from_spec;
use topsched_simulator::topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, TenancyPreset, WorkloadFactory,
};
use topsched_simulator::SimError;
use topsched_testkit::gen::{
    fragmentation_trap, generate, generate_plan, quota_storm, starvation_trap, FaultEvent,
    FaultModel, GenConfig, WorkloadCtx,
};

/// Every field written out, most at their defaults.
const FULL: &str = r#"
name: full
description: every field of a scenario written out
seed: 0x2a
horizon_ms: 7200000
cluster: { preset: hgx-su }
tenancy: { preset: standard }
policy: default
policy_overrides:
  backfill_enabled: true
  reservation_min_gpus: 8
background:
  target_bp: 1000
  pattern: uniform
  runtime: { lo: 3600000, hi: 7200000 }
workloads:
  synthetic:
    dist:
      training_bp: 7000
      size: { pow2: { min_exp: 0, max_exp: 3, weights: [4, 3, 2, 1] } }
      runtime_ms: { lo: 60000, hi: 3600000 }
      priority_mix: [[low, 2], [normal, 6], [high, 2]]
      queue_mix: [[research-batch, 1], [research-prod, 1], [platform, 1]]
      inference: { replicas: [1, 4], tp_choices: [1, 2, 4] }
      spares_bp: 1000
    arrivals: { poisson: { mean_gap_ms: 30000 } }
    count: 100
jobs:
  comm_share_bp: 3000
  checkpoint_every_ms: 1800000
  checkpoint_cost_ms: 60000
  restore_cost_ms: 120000
  startup_ms: 30000
  inference_runtime: expected
faults:
  model:
    rate_per_million_gpu_hours: 20
    correlated_bp: 200
    repair_after_ms: { lo: 600000, hi: 259200000 }
    mass_events_per_billion_gpu_hours: 50
agents:
  behaviour:
    fabric_delay_ms: { min: 100, max: 500 }
    bind_delay_ms: { min: 50, max: 200 }
    start_delay_ms: { min: 100, max: 1000 }
    fabric_failure_bp: 200
    runtime_from_workload: true
    checkpoint_ack_delay_ms: { min: 100, max: 1000 }
    release_delay_ms: { min: 50, max: 300 }
    seed: 0
  bind_fails_on_down_hardware: true
engine: { cycle_interval_ms: 10000, min_gap_ms: 1000 }
metrics: { sample_every_ms: 60000 }
invariants: { state_every_events: 1000, store_every_events: 10000, liveness_at_end: true, fail_fast: false }
stop: { at_horizon: true, when_all_done: false, max_events: 100000000 }
"#;

/// The bundled scenarios, by name.
const BUNDLED: [&str; 9] = [
    "failure-heavy",
    "fragmentation-trap",
    "hgx-busy",
    "hgx-training-only",
    "large-20k",
    "nvl72-mixed",
    "nvl72-steady",
    "quota-storm",
    "starvation-trap",
];

fn scenarios_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios")
}

fn full() -> Scenario {
    Scenario::from_yaml_str(FULL).unwrap()
}

/// The JSON a scenario amounts to.
fn json_of(scenario: &Scenario) -> Value {
    serde_json::to_value(scenario).unwrap()
}

/// `value` with what is at `pointer` set to `to`: objects on the way
/// that are missing are made.
fn set(value: &mut Value, pointer: &str, to: Value) {
    let mut at = value;
    let parts: Vec<&str> = pointer.trim_start_matches('/').split('/').collect();
    for (index, part) in parts.iter().enumerate() {
        let last = index + 1 == parts.len();
        at = match at {
            Value::Array(items) => {
                let slot: usize = part.parse().unwrap();
                if last {
                    items[slot] = to;
                    return;
                }
                &mut items[slot]
            }
            Value::Object(fields) => {
                if last {
                    fields.insert((*part).to_owned(), to);
                    return;
                }
                fields.entry(*part).or_insert_with(|| json!({}))
            }
            other => panic!("{pointer}: {other} has no {part}"),
        };
    }
}

/// `value` without what is at `pointer`.
fn remove(value: &mut Value, pointer: &str) {
    let (parent, key) = pointer.rsplit_once('/').unwrap();
    value
        .pointer_mut(parent)
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove(key);
}

/// What reading `value` back is refused with.
fn refusal(value: &Value) -> SimError {
    match Scenario::from_json_str(&value.to_string()) {
        Ok(_) => panic!("accepted: {value}"),
        Err(error) => error,
    }
}

// ---------------------------------------------------------------------
// The bundled scenarios
// ---------------------------------------------------------------------

#[test]
fn every_bundled_scenario_loads_and_validates() {
    let mut files: Vec<String> = std::fs::read_dir(scenarios_dir())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "yaml"))
        .map(|path| path.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    files.sort();
    let mut expected: Vec<String> = BUNDLED.iter().map(|name| (*name).to_owned()).collect();
    expected.sort();
    assert_eq!(
        files, expected,
        "the bundled scenarios are the seven asked for"
    );

    let mut loaded = 0;
    let mut fingerprints = BTreeMap::new();
    for name in &files {
        let path = scenarios_dir().join(format!("{name}.yaml"));
        let scenario = Scenario::load(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(&scenario.name, name, "a scenario is named after its file");
        assert!(
            scenario.problems().is_empty(),
            "{name}: {:?}",
            scenario.problems()
        );
        assert!(
            !scenario.description.is_empty(),
            "{name} says what it is for"
        );
        scenario
            .policy()
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        // Loaded or read from text: the same scenario, the same print.
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            Scenario::from_yaml_str(&text).unwrap().fingerprint(),
            scenario.fingerprint()
        );
        assert_eq!(scenario.fingerprint(), scenario.fingerprint());
        if let Some(other) = fingerprints.insert(scenario.fingerprint(), name.clone()) {
            panic!("{name} and {other} have one fingerprint");
        }
        loaded += 1;
        println!(
            "scenario: {name} loads and validates, fingerprint {:016x}",
            scenario.fingerprint()
        );
    }
    println!(
        "scenarios: {loaded} of {} bundled scenarios load and validate (100%)",
        files.len()
    );
    assert_eq!(loaded, BUNDLED.len());
}

fn bundled(name: &str) -> Scenario {
    Scenario::load(scenarios_dir().join(format!("{name}.yaml"))).unwrap()
}

const DAY_MS: u64 = 24 * 60 * 60 * 1_000;

#[test]
fn the_bundled_scenarios_are_what_their_names_say() {
    // nvl72-mixed: two NVL72 units, training and inference, Poisson
    // arrivals, a fault model, a day.
    let mixed = bundled("nvl72-mixed");
    assert_eq!(
        mixed.cluster,
        ClusterSource::Preset(ClusterPreset::Nvl72Two)
    );
    assert_eq!(mixed.horizon_ms, DAY_MS);
    let WorkloadSource::Synthetic { dist, arrivals, .. } = &mixed.workloads else {
        panic!("synthetic");
    };
    assert!(dist.training_bp > 0 && dist.training_bp < 10_000, "mixed");
    assert!(matches!(arrivals, ArrivalPattern::Poisson { .. }));
    assert!(matches!(mixed.faults, FaultSource::Model(_)));

    // hgx-training-only: training and nothing else.
    let training = bundled("hgx-training-only");
    let WorkloadSource::Synthetic { dist, .. } = &training.workloads else {
        panic!("synthetic");
    };
    assert_eq!(dist.training_bp, 10_000);

    // The three traps are the testkit's sets.
    let set = |name: &str| match bundled(name).workloads {
        WorkloadSource::Adversarial { set, .. } => set,
        other => panic!("{name}: {other:?}"),
    };
    assert_eq!(set("fragmentation-trap"), AdversarialSet::FragmentationTrap);
    assert!(
        matches!(set("starvation-trap"), AdversarialSet::StarvationTrap { small } if small > 0)
    );
    assert_eq!(set("quota-storm"), AdversarialSet::QuotaStorm);

    // failure-heavy: ten times the default rate, and racks lose power.
    let heavy = bundled("failure-heavy");
    let FaultSource::Model(model) = &heavy.faults else {
        panic!("a fault model");
    };
    assert_eq!(
        model.rate_per_million_gpu_hours,
        10 * FaultModel::default().rate_per_million_gpu_hours
    );
    let ClusterSource::Preset(preset) = heavy.cluster else {
        panic!("a preset");
    };
    let topology = from_spec(&preset.topology_spec()).unwrap();
    let plan = generate_plan(
        model,
        &topology,
        heavy.horizon_ms,
        &mut GenConfig::new(heavy.seed).faults_rng(),
    );
    let racks = plan
        .events
        .iter()
        .filter(|(_, event)| matches!(event, FaultEvent::RackPower { .. }))
        .count();
    println!(
        "scenario: failure-heavy draws {} fault events, {racks} rack power losses",
        plan.events.len()
    );
    assert!(
        racks >= 1,
        "failure-heavy's plan has rack power events: {:?}",
        plan.events
    );

    // large-20k: eighty HGX units, a day, ten thousand jobs.
    let large = bundled("large-20k");
    assert_eq!(
        large.cluster,
        ClusterSource::Preset(ClusterPreset::HgxLarge)
    );
    assert_eq!(ClusterPreset::HgxLarge.gpu_count(), 20_480);
    assert_eq!(large.horizon_ms, DAY_MS);
    assert!(matches!(
        large.workloads,
        WorkloadSource::Synthetic {
            count: Some(10_000),
            ..
        }
    ));
}

/// A scenario that validates makes what it describes: its synthetic
/// workloads generate and its adversarial set is made, on its own
/// cluster and tenancy.
#[test]
fn what_the_bundled_scenarios_describe_can_be_made() {
    for name in BUNDLED {
        let scenario = bundled(name);
        let ClusterSource::Preset(preset) = scenario.cluster else {
            panic!("{name}: a preset");
        };
        let topology = from_spec(&preset.topology_spec()).unwrap();
        let config = GenConfig::new(scenario.seed);
        let mut ctx = WorkloadCtx::new(&config, &topology, TenancyPreset::Standard).unwrap();
        let made = match &scenario.workloads {
            WorkloadSource::Synthetic { dist, .. } => {
                generate(dist, &mut ctx, &mut config.workloads_rng(), 200).unwrap()
            }
            WorkloadSource::Adversarial { set, .. } => match set {
                AdversarialSet::FragmentationTrap => {
                    fragmentation_trap(&mut ctx, &topology).unwrap()
                }
                AdversarialSet::StarvationTrap { small } => {
                    starvation_trap(&mut ctx, &topology, *small).unwrap()
                }
                AdversarialSet::QuotaStorm => quota_storm(&mut ctx).unwrap(),
            },
            other => panic!("{name}: {other:?}"),
        };
        assert!(!made.is_empty(), "{name}");
        println!(
            "scenario: {name} makes its workloads ({} drawn)",
            made.len()
        );
    }
}

// ---------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------

/// A queue of the standard tenancy, allowing only `classes`.
fn narrow(queue: &Queue, classes: &[&str]) -> Queue {
    Queue::new(
        queue.id().clone(),
        queue.tenant().clone(),
        queue.project().clone(),
        queue.fair_share_weight(),
        queue.quota().clone(),
        classes.iter().map(|class| class.parse().unwrap()).collect(),
        queue.cohort().map(str::to_owned),
    )
    .unwrap()
}

/// The standard tenancy written out, its queues changed by `change`.
fn explicit_tenancy(change: impl FnOnce(&mut Vec<Queue>, &mut Vec<Value>)) -> Value {
    let preset = TenancyPreset::Standard;
    let mut queues = preset.queues(&ClusterPreset::HgxSu.gpu_model(), 256);
    let mut classes: Vec<Value> = preset
        .classes()
        .iter()
        .map(|class| serde_json::to_value(class).unwrap())
        .collect();
    change(&mut queues, &mut classes);
    json!({ "explicit": {
        "tenants": preset.tenants(),
        "projects": preset.projects(),
        "queues": queues,
        "classes": classes,
    }})
}

/// Two workloads of the standard tenancy, each with its time.
fn explicit_workloads() -> Value {
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
    let mut factory = WorkloadFactory::new(&bundle, 5);
    let a = factory.training(8, 8, 1, None).unwrap();
    let b = factory.inference(2, 4).unwrap();
    json!({ "explicit": [
        { "at_ms": 0, "workload": a },
        { "at_ms": 60000, "workload": b },
    ]})
}

/// What a rule refuses: an edit of the full scenario, and the path the
/// refusal must name.
struct Case {
    rule: &'static str,
    edit: Box<dyn Fn(&mut Value)>,
    path: &'static str,
}

fn case(rule: &'static str, path: &'static str, edit: impl Fn(&mut Value) + 'static) -> Case {
    Case {
        rule,
        edit: Box::new(edit),
        path,
    }
}

fn to(pointer: &'static str, value: Value) -> impl Fn(&mut Value) {
    move |scenario: &mut Value| set(scenario, pointer, value.clone())
}

fn cases() -> Vec<Case> {
    vec![
        // The scenario as a whole.
        case("the name is not empty", "name", to("/name", json!(""))),
        case(
            "the horizon is above zero",
            "horizon_ms",
            to("/horizon_ms", json!(0)),
        ),
        case(
            "the horizon is a number",
            "horizon_ms",
            to("/horizon_ms", json!("a day")),
        ),
        case("a field must be there", "seed", |scenario| {
            remove(scenario, "/seed")
        }),
        case(
            "the seed is a seed",
            "seed",
            to("/seed", json!("not a seed")),
        ),
        case("no field is unknown", "horizon", to("/horizon", json!(5))),
        // The cluster and the tenancy.
        case(
            "the preset is one",
            "cluster.preset",
            to("/cluster", json!({"preset": "hgx-xl"})),
        ),
        case(
            "the cluster is a source",
            "cluster",
            to("/cluster", json!({"rack": 1})),
        ),
        case(
            "an explicit tenancy's queues are admitted",
            "tenancy.explicit.queues",
            to(
                "/tenancy",
                explicit_tenancy(|queues, _| {
                    let first = queues[0].clone();
                    queues.push(first);
                }),
            ),
        ),
        case(
            "an explicit tenancy's classes are admitted",
            "tenancy.explicit.classes",
            to(
                "/tenancy",
                explicit_tenancy(|_, classes| {
                    let first = classes[0].clone();
                    classes.push(first);
                }),
            ),
        ),
        // The policy.
        case(
            "the policy's TOML reads",
            "policy.toml",
            to("/policy", json!({"toml": "preemption_enabled = maybe"})),
        ),
        case(
            "the policy's TOML has its fields only",
            "policy.toml",
            to("/policy", json!({"toml": "preemption = true"})),
        ),
        case(
            "the policy is valid",
            "policy",
            to("/policy", json!({"toml": "name = \"\""})),
        ),
        case(
            "an override is a field of a policy",
            "policy_overrides.preemption_enabledd",
            to("/policy_overrides", json!({"preemption_enabledd": true})),
        ),
        case(
            "an override has the field's type",
            "policy_overrides.reservation_min_gpus",
            to(
                "/policy_overrides",
                json!({"reservation_min_gpus": "eight"}),
            ),
        ),
        case(
            "a nested override has the field's type",
            "policy_overrides.admission.reservation_slip_tolerance",
            to(
                "/policy_overrides",
                json!({"admission": {"reservation_slip_tolerance": "soon"}}),
            ),
        ),
        // The background.
        case(
            "the background holds at most 9 000 bp",
            "background.target_bp",
            to("/background/target_bp", json!(9_001)),
        ),
        case(
            "the background runs for a span",
            "background.runtime",
            to("/background/runtime/lo", json!(0)),
        ),
        case(
            "the pattern is one",
            "background.pattern",
            to("/background/pattern", json!("scattered")),
        ),
        // A synthetic source.
        case(
            "no field of a distribution is unknown",
            "workloads.synthetic.dist.trainin_bp",
            to("/workloads/synthetic/dist/trainin_bp", json!(1)),
        ),
        case(
            "the training share is at most 10 000 bp",
            "workloads.synthetic.dist.training_bp",
            to("/workloads/synthetic/dist/training_bp", json!(10_001)),
        ),
        case(
            "the spares share is at most 10 000 bp",
            "workloads.synthetic.dist.spares_bp",
            to("/workloads/synthetic/dist/spares_bp", json!(10_001)),
        ),
        case(
            "sizes can be drawn",
            "workloads.synthetic.dist.size",
            to("/workloads/synthetic/dist/size/pow2/weights", json!([1, 2])),
        ),
        case(
            "runtimes are a span",
            "workloads.synthetic.dist.runtime_ms",
            to("/workloads/synthetic/dist/runtime_ms/hi", json!(1)),
        ),
        case(
            "a service has replicas",
            "workloads.synthetic.dist.inference.replicas",
            to(
                "/workloads/synthetic/dist/inference/replicas",
                json!([0, 4]),
            ),
        ),
        case(
            "a replica has GPUs",
            "workloads.synthetic.dist.inference.tp_choices",
            to("/workloads/synthetic/dist/inference/tp_choices", json!([0])),
        ),
        case(
            "every queue of the mix is in the tenancy",
            "workloads.synthetic.dist.queue_mix[1]",
            to(
                "/workloads/synthetic/dist/queue_mix/1/0",
                json!("reserch-prod"),
            ),
        ),
        case(
            "every class of the mix is in the tenancy",
            "workloads.synthetic.dist.priority_mix[2]",
            to(
                "/workloads/synthetic/dist/priority_mix/2/0",
                json!("urgent"),
            ),
        ),
        case(
            "some queue has a weight",
            "workloads.synthetic.dist.queue_mix",
            to(
                "/workloads/synthetic/dist/queue_mix",
                json!([["platform", 0]]),
            ),
        ),
        case(
            "some class has a weight",
            "workloads.synthetic.dist.priority_mix",
            to(
                "/workloads/synthetic/dist/priority_mix",
                json!([["low", 0]]),
            ),
        ),
        case(
            "every queue of the mix allows every class of it",
            "workloads.synthetic.dist.priority_mix[2]",
            to(
                "/tenancy",
                explicit_tenancy(|queues, _| {
                    let platform = queues
                        .iter_mut()
                        .find(|queue| queue.id().as_str() == "platform")
                        .unwrap();
                    *platform = narrow(platform, &["low", "normal"]);
                }),
            ),
        ),
        case(
            "the Poisson gap is above zero",
            "workloads.synthetic.arrivals.poisson.mean_gap_ms",
            to(
                "/workloads/synthetic/arrivals",
                json!({"poisson": {"mean_gap_ms": 0}}),
            ),
        ),
        case(
            "the fixed gap is above zero",
            "workloads.synthetic.arrivals.fixed.gap_ms",
            to(
                "/workloads/synthetic/arrivals",
                json!({"fixed": {"gap_ms": 0}}),
            ),
        ),
        case(
            "no field of a pattern is unknown",
            "workloads.synthetic.arrivals.fixed.every_ms",
            to(
                "/workloads/synthetic/arrivals",
                json!({"fixed": {"every_ms": 5}}),
            ),
        ),
        case(
            "the diurnal gap is above zero",
            "workloads.synthetic.arrivals.diurnal.mean_gap_ms",
            to(
                "/workloads/synthetic/arrivals",
                json!({"diurnal": {"mean_gap_ms": 0, "peak_to_trough_bp": 30000, "period_ms": 86400000, "phase_ms": 0}}),
            ),
        ),
        case(
            "the diurnal period is above zero",
            "workloads.synthetic.arrivals.diurnal.period_ms",
            to(
                "/workloads/synthetic/arrivals",
                json!({"diurnal": {"mean_gap_ms": 1000, "peak_to_trough_bp": 30000, "period_ms": 0, "phase_ms": 0}}),
            ),
        ),
        case(
            "the peak is at least the trough",
            "workloads.synthetic.arrivals.diurnal.peak_to_trough_bp",
            to(
                "/workloads/synthetic/arrivals",
                json!({"diurnal": {"mean_gap_ms": 1000, "peak_to_trough_bp": 9999, "period_ms": 86400000, "phase_ms": 0}}),
            ),
        ),
        case(
            "a burst has workloads",
            "workloads.synthetic.arrivals.bursts.burst_size",
            to(
                "/workloads/synthetic/arrivals",
                json!({"bursts": {"base_mean_gap_ms": 0, "burst_every_ms": 1000, "burst_size": 0, "burst_spread_ms": 0}}),
            ),
        ),
        case(
            "the time between bursts is above zero",
            "workloads.synthetic.arrivals.bursts.burst_every_ms",
            to(
                "/workloads/synthetic/arrivals",
                json!({"bursts": {"base_mean_gap_ms": 500, "burst_every_ms": 0, "burst_size": 4, "burst_spread_ms": 100}}),
            ),
        ),
        case(
            "a closed loop has users",
            "workloads.synthetic.arrivals.closed_loop.users",
            to(
                "/workloads/synthetic/arrivals",
                json!({"closed_loop": {"users": 0, "think_ms": [1000, 2000]}}),
            ),
        ),
        case(
            "users think for a span",
            "workloads.synthetic.arrivals.closed_loop.think_ms",
            to(
                "/workloads/synthetic/arrivals",
                json!({"closed_loop": {"users": 4, "think_ms": [2000, 1000]}}),
            ),
        ),
        case(
            "a count is above zero",
            "workloads.synthetic.count",
            to("/workloads/synthetic/count", json!(0)),
        ),
        // A trace.
        case(
            "the trace's speed is above zero",
            "workloads.trace.time_scale_bp",
            to(
                "/workloads",
                json!({"trace": {"path": "t.jsonl", "format": "native_jsonl", "time_scale_bp": 0}}),
            ),
        ),
        case(
            "a CSV mapping says how long jobs run",
            "workloads.trace.format.csv.runtime_col",
            to(
                "/workloads",
                json!({"trace": {"path": "t.csv", "format": {"csv": {"submit_col": 0, "gpus_col": 1}}}}),
            ),
        ),
        case(
            "a CSV mapping gives the runtime one way",
            "workloads.trace.format.csv.end_col",
            to(
                "/workloads",
                json!({"trace": {"path": "t.csv", "format": {"csv": {"submit_col": 0, "gpus_col": 1, "start_col": 2}}}}),
            ),
        ),
        case(
            "a named column needs a header",
            "workloads.trace.format.csv.gpus_col",
            to(
                "/workloads",
                json!({"trace": {"path": "t.csv", "format": {"csv": {"has_header": false, "submit_col": 0, "gpus_col": "gpus", "runtime_col": 2}}}}),
            ),
        ),
        case(
            "no field of a mapping is unknown",
            "workloads.trace.format.csv.submit_column",
            to(
                "/workloads",
                json!({"trace": {"path": "t.csv", "format": {"csv": {"submit_column": 0, "submit_col": 0, "gpus_col": 1, "runtime_col": 2}}}}),
            ),
        ),
        case(
            "the trace's format is one",
            "workloads.trace.format",
            to(
                "/workloads",
                json!({"trace": {"path": "t.jsonl", "format": "parquet"}}),
            ),
        ),
        // Explicit workloads.
        case(
            "a workload arrives by the horizon",
            "workloads.explicit[1].at_ms",
            |scenario| {
                set(scenario, "/workloads", explicit_workloads());
                set(scenario, "/workloads/explicit/1/at_ms", json!(7_200_001));
            },
        ),
        case(
            "a workload comes once",
            "workloads.explicit[1].workload.id",
            |scenario| {
                set(scenario, "/workloads", explicit_workloads());
                let first = scenario
                    .pointer("/workloads/explicit/0/workload/id")
                    .unwrap()
                    .clone();
                set(scenario, "/workloads/explicit/1/workload/id", first);
            },
        ),
        case(
            "a workload's queue is in the tenancy",
            "workloads.explicit[0].workload.queue",
            |scenario| {
                set(scenario, "/workloads", explicit_workloads());
                set(
                    scenario,
                    "/workloads/explicit/0/workload/queue",
                    json!("elsewhere"),
                );
            },
        ),
        case(
            "a workload's class is in the tenancy",
            "workloads.explicit[0].workload.priority_class",
            |scenario| {
                set(scenario, "/workloads", explicit_workloads());
                set(
                    scenario,
                    "/workloads/explicit/0/workload/priority_class",
                    json!("urgent"),
                );
            },
        ),
        // An adversarial set.
        case(
            "a starvation trap has small jobs",
            "workloads.adversarial.set.starvation_trap.small",
            to(
                "/workloads",
                json!({"adversarial": {"set": {"starvation_trap": {"small": 0}}}}),
            ),
        ),
        case(
            "an adversarial set arrives by the horizon",
            "workloads.adversarial.at_ms",
            to(
                "/workloads",
                json!({"adversarial": {"set": "quota_storm", "at_ms": 7_200_001}}),
            ),
        ),
        // Jobs, faults and agents.
        case(
            "the communication share is at most 10 000 bp",
            "jobs.comm_share_bp",
            to("/jobs/comm_share_bp", json!(10_001)),
        ),
        case(
            "no field of the job model is unknown",
            "jobs.runtime_jitter_bp",
            to("/jobs/runtime_jitter_bp", json!(0)),
        ),
        case(
            "an inference runtime is one",
            "jobs.inference_runtime",
            to("/jobs/inference_runtime", json!("forever")),
        ),
        case(
            "the correlated share is at most 10 000 bp",
            "faults.model.correlated_bp",
            to("/faults/model/correlated_bp", json!(10_001)),
        ),
        case(
            "repairs take a span",
            "faults.model.repair_after_ms",
            to("/faults/model/repair_after_ms/lo", json!(0)),
        ),
        case(
            "no field of a fault model is unknown",
            "faults.model.rate",
            to("/faults/model/rate", json!(1)),
        ),
        case(
            "an agent's delays are ranges",
            "agents.behaviour.bind_delay_ms",
            to(
                "/agents/behaviour/bind_delay_ms",
                json!({"min": 300, "max": 200}),
            ),
        ),
        // The engine, the metrics and the stop.
        case(
            "the cycle interval is above zero",
            "engine.cycle_interval_ms",
            to("/engine/cycle_interval_ms", json!(0)),
        ),
        case(
            "the shortest gap is at most the interval",
            "engine.min_gap_ms",
            to("/engine/min_gap_ms", json!(10_001)),
        ),
        case(
            "no field of the engine is unknown",
            "engine.cycle_interval",
            to("/engine/cycle_interval", json!(5)),
        ),
        case(
            "the sample interval is above zero",
            "metrics.sample_every_ms",
            to("/metrics/sample_every_ms", json!(0)),
        ),
        case(
            "the sample interval is at most the horizon",
            "metrics.sample_every_ms",
            to("/metrics/sample_every_ms", json!(7_200_001)),
        ),
        case(
            "the run stops after some events",
            "stop.max_events",
            to("/stop/max_events", json!(0)),
        ),
    ]
}

#[test]
fn every_rule_refuses_what_breaks_it_at_the_exact_field_path() {
    // The full scenario holds, read either way.
    let base = json_of(&full());
    assert!(full().problems().is_empty());
    Scenario::from_json_str(&base.to_string()).unwrap();

    let cases = cases();
    let mut wrong = Vec::new();
    for case in &cases {
        let mut edited = base.clone();
        (case.edit)(&mut edited);
        let error = refusal(&edited);
        let path = error.path().map(str::to_owned);
        println!("validation: {:<52} -> {}", case.rule, error);
        if path.as_deref() != Some(case.path) {
            wrong.push(format!(
                "{}: expected {}, got {error}",
                case.rule, case.path
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    println!(
        "validation: {} rules, each refused at its exact field path",
        cases.len()
    );
}

#[test]
fn a_refused_scenario_names_one_problem_and_the_rules_are_independent() {
    // Each edit of one field is refused for that field alone, but for
    // the two that change the horizon the sampling depends on.
    for case in cases() {
        let mut edited = json_of(&full());
        (case.edit)(&mut edited);
        let Ok(scenario) = Scenario::parse_json(&edited.to_string()) else {
            continue; // refused while reading: one error by nature
        };
        let paths: Vec<String> = scenario
            .problems()
            .iter()
            .filter_map(|problem| problem.path().map(str::to_owned))
            .collect();
        let horizon = case.path == "horizon_ms";
        assert!(
            paths == [case.path] || (horizon && paths == ["horizon_ms", "metrics.sample_every_ms"]),
            "{}: {paths:?}",
            case.rule
        );
    }
    // And a scenario broken in two places names both, in field order.
    let mut twice = json_of(&full());
    set(&mut twice, "/horizon_ms", json!(0));
    set(&mut twice, "/stop/max_events", json!(0));
    let scenario = Scenario::parse_json(&twice.to_string()).unwrap();
    let paths: Vec<String> = scenario
        .problems()
        .iter()
        .map(|problem| problem.path().unwrap().to_owned())
        .collect();
    assert_eq!(
        paths,
        ["horizon_ms", "metrics.sample_every_ms", "stop.max_events"]
    );
}

#[test]
fn text_that_is_not_yaml_is_refused_with_where() {
    let error = Scenario::from_yaml_str("name: [unclosed\nseed: 1\n").unwrap_err();
    assert_eq!(error.path(), Some(""));
    assert!(error.to_string().contains("not YAML"), "{error}");
    assert!(error.to_string().contains("line"), "{error}");
    let error = Scenario::from_json_str("{\"name\": ").unwrap_err();
    assert!(error.to_string().contains("not JSON"), "{error}");
    // A YAML error in a nested field names it.
    let error = Scenario::from_yaml_str(&FULL.replace("count: 100", "count: many")).unwrap_err();
    assert_eq!(error.path(), Some("workloads.synthetic.count"));
}

/// The files a scenario names are looked for, and read, when it is
/// loaded from disk.
#[test]
fn a_loaded_scenario_names_files_that_are_there() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("scenario-files");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    let topology = ClusterPreset::Tiny.topology_spec();
    std::fs::write(
        dir.join("inputs/cluster.json"),
        serde_json::to_string(&topology).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("inputs/policy.toml"),
        "preemption_enabled = false\n",
    )
    .unwrap();
    std::fs::write(dir.join("inputs/trace.jsonl"), "").unwrap();
    std::fs::write(
        dir.join("inputs/plan.json"),
        r#"{"events": [], "arrivals": []}"#,
    )
    .unwrap();
    let text = r#"
name: with-files
seed: 1
horizon_ms: 3600000
cluster: { file: inputs/cluster.json }
policy: { file: inputs/policy.toml }
workloads:
  trace: { path: inputs/trace.jsonl, format: native_jsonl }
faults: { plan: inputs/plan.json }
"#;
    std::fs::write(dir.join("with-files.yaml"), text).unwrap();
    let scenario = Scenario::load(dir.join("with-files.yaml")).unwrap();
    assert_eq!(scenario.base_dir(), Some(dir.as_path()));
    assert_eq!(
        scenario.resolve_path(Path::new("inputs/trace.jsonl")),
        dir.join("inputs/trace.jsonl")
    );
    assert!(!scenario.policy().unwrap().preemption_enabled);
    assert_eq!(scenario.files().len(), 4);
    // Read from text, the files are not looked for: they are relative
    // to a directory that is not known.
    Scenario::from_yaml_str(text).unwrap();

    // Each file gone, or not what it should be, is named by its field.
    let cases: [(&str, &str, Option<&str>); 7] = [
        ("cluster.file", "inputs/cluster.json", None),
        (
            "cluster.file",
            "inputs/cluster.json",
            Some("{\"kind\": \"nothing\"}"),
        ),
        ("policy.file", "inputs/policy.toml", None),
        (
            "policy.file",
            "inputs/policy.toml",
            Some("preemption_enabled = maybe"),
        ),
        ("workloads.trace.path", "inputs/trace.jsonl", None),
        ("faults.plan", "inputs/plan.json", None),
        (
            "faults.plan",
            "inputs/plan.json",
            Some(
                r#"{"events": [[5, {"kind": "engine-crash"}], [1, {"kind": "store-compact"}]], "arrivals": []}"#,
            ),
        ),
    ];
    for (field, file, broken) in cases {
        let path = dir.join(file);
        let kept = std::fs::read(&path).unwrap();
        match broken {
            None => std::fs::remove_file(&path).unwrap(),
            Some(text) => std::fs::write(&path, text).unwrap(),
        }
        let error = Scenario::load(dir.join("with-files.yaml")).unwrap_err();
        println!(
            "validation: {field} {} -> {error}",
            if broken.is_some() {
                "broken"
            } else {
                "missing"
            }
        );
        assert_eq!(error.path(), Some(field), "{error}");
        std::fs::write(&path, kept).unwrap();
    }
    Scenario::load(dir.join("with-files.yaml")).unwrap();
    // A scenario file that is not there is an I/O error.
    assert!(matches!(
        Scenario::load(dir.join("nowhere.yaml")),
        Err(SimError::Io(_))
    ));
}

// ---------------------------------------------------------------------
// The fingerprint
// ---------------------------------------------------------------------

/// Edits of one field of the full scenario, each written as the line it
/// changes: the line as it is, and as it becomes.
const EDITS: [(&str, &str, &str); 35] = [
    ("name", "name: full", "name: fuller"),
    (
        "description",
        "description: every field of a scenario written out",
        "description: almost every field",
    ),
    ("seed", "seed: 0x2a", "seed: 0x2b"),
    ("horizon_ms", "horizon_ms: 7200000", "horizon_ms: 7200001"),
    (
        "cluster",
        "cluster: { preset: hgx-su }",
        "cluster: { preset: nvl72-su }",
    ),
    (
        "policy",
        "policy: default",
        "policy: { toml: \"tie_shuffle = true\" }",
    ),
    (
        "policy_overrides.backfill_enabled",
        "  backfill_enabled: true",
        "  backfill_enabled: false",
    ),
    (
        "policy_overrides.reservation_min_gpus",
        "  reservation_min_gpus: 8",
        "  reservation_min_gpus: 16",
    ),
    (
        "background.target_bp",
        "  target_bp: 1000",
        "  target_bp: 1500",
    ),
    (
        "background.pattern",
        "  pattern: uniform",
        "  pattern: fragmented",
    ),
    (
        "background.runtime",
        "  runtime: { lo: 3600000, hi: 7200000 }",
        "  runtime: { lo: 3600000, hi: 7200001 }",
    ),
    (
        "dist.training_bp",
        "      training_bp: 7000",
        "      training_bp: 6999",
    ),
    (
        "dist.size",
        "weights: [4, 3, 2, 1]",
        "weights: [4, 3, 2, 2]",
    ),
    (
        "dist.priority_mix",
        "[[low, 2], [normal, 6], [high, 2]]",
        "[[low, 2], [normal, 7], [high, 2]]",
    ),
    (
        "dist.queue_mix",
        "[[research-batch, 1], [research-prod, 1], [platform, 1]]",
        "[[research-batch, 1], [research-prod, 1], [platform, 2]]",
    ),
    ("dist.inference", "replicas: [1, 4]", "replicas: [1, 5]"),
    (
        "dist.spares_bp",
        "      spares_bp: 1000",
        "      spares_bp: 1001",
    ),
    (
        "arrivals",
        "poisson: { mean_gap_ms: 30000 }",
        "poisson: { mean_gap_ms: 30001 }",
    ),
    ("count", "    count: 100", "    count: 101"),
    (
        "jobs.comm_share_bp",
        "  comm_share_bp: 3000",
        "  comm_share_bp: 3001",
    ),
    (
        "jobs.checkpoint_every_ms",
        "checkpoint_every_ms: 1800000",
        "checkpoint_every_ms: 900000",
    ),
    (
        "jobs.checkpoint_cost_ms",
        "checkpoint_cost_ms: 60000",
        "checkpoint_cost_ms: 60001",
    ),
    (
        "jobs.restore_cost_ms",
        "restore_cost_ms: 120000",
        "restore_cost_ms: 0",
    ),
    ("jobs.startup_ms", "startup_ms: 30000", "startup_ms: 31000"),
    (
        "jobs.inference_runtime",
        "inference_runtime: expected",
        "inference_runtime: unbounded",
    ),
    (
        "arrivals.pattern",
        "arrivals: { poisson: { mean_gap_ms: 30000 } }",
        "arrivals: { diurnal: { mean_gap_ms: 30000, peak_to_trough_bp: 30000, period_ms: 86400000, phase_ms: 0 } }",
    ),
    (
        "faults.model.rate",
        "rate_per_million_gpu_hours: 20",
        "rate_per_million_gpu_hours: 200",
    ),
    (
        "faults.model.correlated_bp",
        "    correlated_bp: 200",
        "    correlated_bp: 300",
    ),
    (
        "agents.behaviour.fabric_failure_bp",
        "    fabric_failure_bp: 200",
        "    fabric_failure_bp: 201",
    ),
    (
        "agents.bind_fails_on_down_hardware",
        "bind_fails_on_down_hardware: true",
        "bind_fails_on_down_hardware: false",
    ),
    (
        "engine.cycle_interval_ms",
        "cycle_interval_ms: 10000",
        "cycle_interval_ms: 20000",
    ),
    (
        "metrics.sample_every_ms",
        "sample_every_ms: 60000",
        "sample_every_ms: 30000",
    ),
    (
        "invariants.fail_fast",
        "fail_fast: false",
        "fail_fast: true",
    ),
    (
        "stop.when_all_done",
        "when_all_done: false",
        "when_all_done: true",
    ),
    (
        "stop.max_events",
        "max_events: 100000000",
        "max_events: 99999999",
    ),
];

#[test]
fn the_fingerprint_changes_with_every_single_field_edit() {
    let base = full().fingerprint();
    let mut seen: BTreeMap<u64, &str> = BTreeMap::from([(base, "the full scenario")]);
    for (field, from, into) in EDITS {
        assert_eq!(
            FULL.matches(from).count(),
            1,
            "{field}: {from:?} is one line of the scenario"
        );
        let edited = Scenario::from_yaml_str(&FULL.replace(from, into))
            .unwrap_or_else(|error| panic!("{field}: {error}"));
        let print = edited.fingerprint();
        assert_ne!(print, base, "{field}: the fingerprint did not change");
        if let Some(other) = seen.insert(print, field) {
            panic!("{field} and {other} give one fingerprint");
        }
        println!("fingerprint: {field:<40} {base:016x} -> {print:016x}");
    }
    println!(
        "fingerprint: {} single-field edits, {} fingerprints, every one different",
        EDITS.len(),
        seen.len() - 1
    );
    assert!(EDITS.len() >= 15);
}

#[test]
fn scenarios_that_say_the_same_have_one_fingerprint() {
    let base = full();
    let print = base.fingerprint();

    // Comments, blank lines, the order of the keys and the style of the
    // YAML do not count.
    let commented = FULL
        .replace(
            "horizon_ms: 7200000",
            "# two hours\nhorizon_ms: 7200000   # ms\n",
        )
        .replace(
            "engine: { cycle_interval_ms: 10000, min_gap_ms: 1000 }",
            "engine:\n  min_gap_ms: 1000\n  cycle_interval_ms: 10000",
        );
    assert_eq!(
        Scenario::from_yaml_str(&commented).unwrap().fingerprint(),
        print
    );
    let reordered = format!(
        "{}\n{}",
        FULL.lines()
            .filter(|line| line.starts_with("stop:"))
            .collect::<String>(),
        FULL.lines()
            .filter(|line| !line.starts_with("stop:"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(
        Scenario::from_yaml_str(&reordered).unwrap().fingerprint(),
        print
    );

    // The seed, written in decimal.
    assert_eq!(
        Scenario::from_yaml_str(&FULL.replace("seed: 0x2a", "seed: 42"))
            .unwrap()
            .fingerprint(),
        print
    );

    // The same scenario in JSON.
    let json = serde_json::to_string_pretty(&json_of(&base)).unwrap();
    assert_eq!(Scenario::from_json_str(&json).unwrap().fingerprint(), print);

    // Defaults written out or left out: the sections whose every field
    // is at its default, the fault model's fields, and overrides that
    // set fields to what they are.
    let mut without_defaults = Vec::new();
    let mut in_agents = false;
    for line in FULL.lines() {
        if line.starts_with("agents:") || line.starts_with("jobs:") {
            in_agents = true;
        } else if !line.starts_with(' ') {
            in_agents = false;
        }
        let default_line = [
            "tenancy:",
            "jobs:",
            "engine:",
            "metrics:",
            "invariants:",
            "stop:",
        ]
        .iter()
        .any(|key| line.starts_with(key));
        if !in_agents && !default_line {
            without_defaults.push(line);
        }
    }
    let without_defaults = without_defaults
        .join("\n")
        .replace(
            "faults:\n  model:\n    rate_per_million_gpu_hours: 20\n    correlated_bp: 200\n    \
             repair_after_ms: { lo: 600000, hi: 259200000 }\n    mass_events_per_billion_gpu_hours: 50",
            "faults: { model: {} }",
        )
        .replace("policy_overrides:\n  backfill_enabled: true\n  reservation_min_gpus: 8\n", "");
    assert!(
        without_defaults.contains("faults: { model: {} }"),
        "{without_defaults}"
    );
    assert!(
        !without_defaults.contains("policy_overrides"),
        "{without_defaults}"
    );
    let trimmed = Scenario::from_yaml_str(&without_defaults).unwrap();
    assert_eq!(trimmed.tenancy, base.tenancy);
    assert_eq!(trimmed.fingerprint(), print, "{without_defaults}");

    // One policy, written three ways: the default with overrides, the
    // same in TOML, and TOML with an override of a field to what it is.
    let overrides = Scenario::from_yaml_str(
        &FULL.replace("  backfill_enabled: true", "  backfill_enabled: false"),
    )
    .unwrap();
    let toml = Scenario::from_yaml_str(
        &FULL
            .replace(
                "policy: default",
                "policy: { toml: \"backfill_enabled = false\" }",
            )
            .replace("  backfill_enabled: true\n", ""),
    )
    .unwrap();
    assert_eq!(overrides.policy().unwrap(), toml.policy().unwrap());
    assert_eq!(overrides.fingerprint(), toml.fingerprint());
    assert_ne!(overrides.fingerprint(), print);

    // And the print is that of the canonical JSON.
    assert_eq!(
        print,
        topsched_simulator::scenario::fnv1a(base.canonical().as_bytes())
    );
}

#[test]
fn the_fingerprint_of_a_loaded_scenario_follows_its_files_not_where_they_are() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("scenario-prints");
    let _ = std::fs::remove_dir_all(&root);
    let write = |dir: &Path, policy: &str| {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("policy.toml"), policy).unwrap();
        std::fs::write(
            dir.join("scenario.yaml"),
            FULL.replace("policy: default", "policy: { file: policy.toml }"),
        )
        .unwrap();
        Scenario::load(dir.join("scenario.yaml"))
            .unwrap()
            .fingerprint()
    };
    let here = write(&root.join("here"), "tie_shuffle = true\n");
    let there = write(&root.join("elsewhere/deeper"), "tie_shuffle = true\n");
    assert_eq!(here, there, "the same files in another place");
    let changed = write(&root.join("changed"), "tie_shuffle = true\n# a note\n");
    assert_ne!(here, changed, "the file's contents count, comments too");
    let policy = write(&root.join("policy"), "tie_shuffle = false\n");
    assert_ne!(here, policy);
}

/// The variants the tests above lean on are the ones meant.
#[test]
fn sources_are_read_by_their_names() {
    let scenario = full();
    assert!(matches!(
        scenario.tenancy,
        TenancySource::Preset(TenancyPreset::Standard)
    ));
    assert_eq!(scenario.policy, PolicySource::Default);
    let names: BTreeSet<String> = [
        r#"{"preset":"hgx-su"}"#,
        r#"{"generator":{"kind":"fat_tree","k":4}}"#,
        r#"{"file":"lab.yaml"}"#,
    ]
    .iter()
    .map(|text| {
        let source: ClusterSource = serde_json::from_str(text).unwrap();
        serde_json::to_string(&source).unwrap()
    })
    .collect();
    assert_eq!(names.len(), 3);
}
