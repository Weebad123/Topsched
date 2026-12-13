//! Policies: the fingerprint contract, the built-in hooks and the
//! registry.
//!
//! # The fingerprint contract
//!
//! A cycle is replayable only if the policy it ran under can be told
//! apart from every other. The fingerprint has to
//!
//! * **change with every setting**: editing any single field of a
//!   [`PolicyConfig`], or any hook, gives another fingerprint;
//! * **stay the same otherwise**: the same policy has the same
//!   fingerprint however it was built, in every thread, in every
//!   process, on every run.
//!
//! The tests below measure both. Every field of the configuration is
//! found by walking its serialized form, so a field added later is
//! tested without anyone remembering to; the fingerprint of the default
//! policy is pinned to a value worked out by hand from the documented
//! encoding; and it is read back from separate processes.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

use common::{at, ms, qid, spec, wid, Parts, HOUR, MINUTE};
use serde_json::{json, Value};
use topsched_admission::{OrderingPolicy, PendingEntry, PreemptionPlan};
use topsched_cycle::policy::builtin::DEFAULT_MAX_ADMISSIONS;
use topsched_cycle::policy::{
    AdmissionLimits, AllowAllGate, FixedLimits, KindWeights, MaxLostWorkGate, PolicyConfig,
    PolicyRegistry, PolicySet, PreemptionGate, WeightsPolicy, FINGERPRINT_ENCODING_VERSION,
};
use topsched_cycle::CycleError;
use topsched_model::error::ModelError;
use topsched_model::ids::Timestamp;
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::topology::{LinkKind, TopologyLevel};
use topsched_model::workload::{Workload, WorkloadKind};
use topsched_placement::Weights;

/// The fingerprint of the default policy: FNV-1a over the 261 bytes of
/// its encoding, worked out outside this crate from the rules in the
/// documentation of `topsched_cycle::policy`.
const DEFAULT_FINGERPRINT: u64 = 0x614C_9A47_ADC3_DBD6;

fn fingerprint(config: &PolicyConfig) -> u64 {
    PolicySet::builtin(config.clone()).fingerprint()
}

fn base() -> u64 {
    fingerprint(&PolicyConfig::default())
}

// ---------------------------------------------------------------------
// The fingerprint changes with every single-field edit
// ---------------------------------------------------------------------

/// One edit to one field of a configuration.
type Edit = (&'static str, fn(&mut PolicyConfig));

/// An edit for every field there is, nested ones included, each to a
/// value that is valid and not the default.
const EDITS: [Edit; 34] = [
    ("name", |c| c.name = "other".into()),
    ("version", |c| c.version = 2),
    ("admission.half_life", |c| c.admission.half_life = ms(HOUR)),
    ("admission.current_weight", |c| {
        c.admission.current_weight = 2
    }),
    ("admission.history_weight", |c| {
        c.admission.history_weight = 2
    }),
    ("admission.aging_step", |c| {
        c.admission.aging_step = ms(HOUR)
    }),
    ("admission.aging_cap", |c| c.admission.aging_cap = 999),
    ("admission.default_policy", |c| {
        c.admission.default_policy = OrderingPolicy::LeastAttainedService;
    }),
    ("admission.queue_policies", |c| {
        c.admission
            .queue_policies
            .insert(qid("q"), OrderingPolicy::Fifo);
    }),
    ("admission.reservation_slip_tolerance", |c| {
        c.admission.reservation_slip_tolerance = ms(MINUTE);
    }),
    ("admission.default_runtime_estimate", |c| {
        c.admission.default_runtime_estimate = ms(HOUR);
    }),
    ("admission.max_preemption_victims", |c| {
        c.admission.max_preemption_victims = 31;
    }),
    ("admission.min_runtime_before_preemption", |c| {
        c.admission.min_runtime_before_preemption = ms(1);
    }),
    ("placement.cross_domain_share_bp", |c| {
        c.placement.cross_domain_share_bp = 4_999;
    }),
    ("placement.allow_avoid_gpus", |c| {
        c.placement.allow_avoid_gpus = false
    }),
    ("placement.max_scope_level", |c| {
        c.placement.max_scope_level = TopologyLevel::Leaf;
    }),
    ("budget.beam_width", |c| c.budget.beam_width = 9),
    ("budget.max_expansions", |c| {
        c.budget.max_expansions = 200_001
    }),
    ("budget.max_candidates", |c| c.budget.max_candidates = 17),
    ("budget.fast_path_max_expansions", |c| {
        c.budget.fast_path_max_expansions = 2_001;
    }),
    ("index.admissible_share_bp", |c| {
        c.index.admissible_share_bp = 8_999
    }),
    ("index.per_kind_share_bp", |c| {
        c.index.per_kind_share_bp.insert(LinkKind::Ethernet, 5_000);
    }),
    ("index.degraded_share_bp", |c| {
        c.index.degraded_share_bp = 4_999
    }),
    ("preemption_enabled", |c| c.preemption_enabled = false),
    ("reservations_enabled", |c| c.reservations_enabled = false),
    ("reservation_min_gpus", |c| c.reservation_min_gpus = 9),
    ("backfill_enabled", |c| c.backfill_enabled = false),
    ("inference_first", |c| c.inference_first = false),
    ("tie_shuffle", |c| c.tie_shuffle = true),
    ("fabric_ready_timeout", |c| {
        c.fabric_ready_timeout = ms(120_001)
    }),
    ("bind_timeout", |c| c.bind_timeout = ms(300_001)),
    ("release_timeout", |c| c.release_timeout = ms(300_001)),
    ("retain_terminal_for", |c| {
        c.retain_terminal_for = ms(600_001)
    }),
    ("max_cycle_work_units", |c| {
        c.max_cycle_work_units = 2_000_001
    }),
];

/// The paths of the leaves of a serialized configuration: every field
/// that holds a value, and every map, which holds entries.
fn leaves(value: &Value, path: &str, maps: &[&str], out: &mut Vec<String>) {
    match value {
        Value::Object(fields) if !maps.contains(&path) => {
            for (name, inner) in fields {
                let path = match path {
                    "" => name.clone(),
                    outer => format!("{outer}.{name}"),
                };
                leaves(inner, &path, maps, out);
            }
        }
        _ => out.push(path.to_owned()),
    }
}

/// The two fields of a configuration that are maps.
const MAPS: [&str; 2] = ["admission.queue_policies", "index.per_kind_share_bp"];

fn leaf_paths(config: &PolicyConfig) -> Vec<String> {
    let mut paths = Vec::new();
    leaves(
        &serde_json::to_value(config).unwrap(),
        "",
        &MAPS,
        &mut paths,
    );
    paths.sort();
    paths
}

#[test]
fn there_is_an_edit_for_every_field_of_the_configuration() {
    // The serialized form names every field. If a field is added and
    // this table is not, the two lists differ and the test fails.
    let mut edited: Vec<String> = EDITS.iter().map(|(path, _)| (*path).to_owned()).collect();
    edited.sort();
    assert_eq!(edited, leaf_paths(&PolicyConfig::default()));
    assert_eq!(edited.len(), 34);
}

#[test]
fn every_single_field_edit_changes_the_fingerprint() {
    let base = base();
    let mut seen = BTreeMap::from([(base, "the default")]);
    for (path, edit) in EDITS {
        let mut config = PolicyConfig::default();
        edit(&mut config);
        assert_ne!(
            config,
            PolicyConfig::default(),
            "{path}: the edit changed nothing"
        );
        assert_eq!(
            config.validate(),
            Ok(()),
            "{path}: the edit is not a valid policy"
        );
        // Exactly one field differs.
        let (before, after) = (
            serde_json::to_value(PolicyConfig::default()).unwrap(),
            serde_json::to_value(&config).unwrap(),
        );
        assert_eq!(differing(&before, &after, ""), [path], "{path}");

        let edited = fingerprint(&config);
        assert_ne!(edited, base, "{path}: the fingerprint did not change");
        // And no two edits agree with each other either.
        if let Some(other) = seen.insert(edited, path) {
            panic!("{path} and {other} give the same fingerprint {edited:#018x}");
        }
    }
    println!(
        "{} single-field edits, {} distinct fingerprints (with the default)",
        EDITS.len(),
        seen.len()
    );
    assert_eq!(seen.len(), EDITS.len() + 1);
}

/// The paths at which two serialized configurations differ.
fn differing(a: &Value, b: &Value, path: &str) -> Vec<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) if !MAPS.contains(&path) => x
            .iter()
            .flat_map(|(name, inner)| {
                let path = match path {
                    "" => name.clone(),
                    outer => format!("{outer}.{name}"),
                };
                differing(inner, &y[name], &path)
            })
            .collect(),
        _ if a == b => Vec::new(),
        _ => vec![path.to_owned()],
    }
}

/// Changes the leaf at `path` of a serialized configuration to another
/// valid value, knowing nothing of the field but its type.
fn edit_leaf(root: &mut Value, path: &str) {
    let mut leaf = &mut *root;
    for name in path.split('.') {
        leaf = &mut leaf[name];
    }
    *leaf = match &*leaf {
        Value::Bool(flag) => json!(!flag),
        // One less keeps shares within their 10 000; none is zero.
        Value::Number(number) => json!(number.as_u64().unwrap() - 1),
        Value::String(text) => match text.as_str() {
            "fifo" => json!("least-attained-service"),
            "site" => json!("leaf"),
            other => json!(format!("{other}-2")),
        },
        Value::Object(_) if path == "admission.queue_policies" => json!({"some-queue": "fifo"}),
        Value::Object(_) => json!({"infiniband": 7_000}),
        other => panic!("{path}: a leaf of an unexpected type: {other}"),
    };
}

#[test]
fn every_serialized_field_reaches_the_fingerprint() {
    // The same property, without the table: walk the serialized form
    // of the default configuration, change each leaf in turn by a rule
    // that depends on its type alone, read the configuration back and
    // fingerprint it. A field that the encoding left out would be
    // caught here even if someone forgot it in the table as well.
    let default = serde_json::to_value(PolicyConfig::default()).unwrap();
    let paths = leaf_paths(&PolicyConfig::default());
    let base = base();
    let mut fingerprints = BTreeSet::from([base]);
    for path in &paths {
        // `min_runtime_before_preemption` is zero and cannot go lower.
        let mut edited = default.clone();
        if path == "admission.min_runtime_before_preemption" {
            edited["admission"]["min_runtime_before_preemption"] = json!(1);
        } else {
            edit_leaf(&mut edited, path);
        }
        let config: PolicyConfig = serde_json::from_value(edited).unwrap_or_else(|error| {
            panic!("{path}: the edited policy does not read back: {error}")
        });
        assert_eq!(config.validate(), Ok(()), "{path}");
        let edited = fingerprint(&config);
        assert_ne!(edited, base, "{path} does not reach the fingerprint");
        assert!(
            fingerprints.insert(edited),
            "{path} collides with another edit"
        );
    }
    println!(
        "{} serialized fields edited, {} of them changed the fingerprint",
        paths.len(),
        fingerprints.len() - 1
    );
    assert_eq!(fingerprints.len(), paths.len() + 1);
}

#[test]
fn the_fingerprint_tells_values_apart_not_just_changes() {
    // 2 000 values of one field: 2 000 fingerprints.
    let mut seen = BTreeSet::new();
    for value in 1..=2_000u64 {
        let config = PolicyConfig {
            max_cycle_work_units: value,
            ..PolicyConfig::default()
        };
        assert!(seen.insert(fingerprint(&config)), "{value} collides");
    }
    // The same two values in two neighbouring fields of one type, one
    // way round and the other.
    let timeouts = |bind: u64, release: u64| {
        fingerprint(&PolicyConfig {
            bind_timeout: ms(bind),
            release_timeout: ms(release),
            ..PolicyConfig::default()
        })
    };
    assert_ne!(timeouts(1, 2), timeouts(2, 1));
    let weights = |current: u32, history: u32| {
        let mut config = PolicyConfig::default();
        config.admission.current_weight = current;
        config.admission.history_weight = history;
        fingerprint(&config)
    };
    assert_ne!(weights(3, 5), weights(5, 3));
    // Two switches flipped are not one flipped twice.
    let switches = |preemption: bool, reservations: bool| {
        fingerprint(&PolicyConfig {
            preemption_enabled: preemption,
            reservations_enabled: reservations,
            ..PolicyConfig::default()
        })
    };
    let all: BTreeSet<u64> = [(true, true), (true, false), (false, true), (false, false)]
        .into_iter()
        .map(|(p, r)| switches(p, r))
        .collect();
    assert_eq!(all.len(), 4);
    // A name that ends where the next field begins: the length prefix
    // keeps `ab` at version 1 from `a` with something after it.
    let named = |name: &str, version: u32| {
        fingerprint(&PolicyConfig {
            name: name.into(),
            version,
            ..PolicyConfig::default()
        })
    };
    assert_ne!(named("ab", 1), named("a", 1));
    assert_ne!(named("a", 0x62), named("ab", 0));
}

#[test]
fn map_entries_count_by_key_and_value_and_not_by_order() {
    use OrderingPolicy::{Fifo, LeastAttainedService as Las};
    let with = |entries: &[(&str, OrderingPolicy)]| {
        let mut config = PolicyConfig::default();
        for &(queue, policy) in entries {
            config.admission.queue_policies.insert(qid(queue), policy);
        }
        fingerprint(&config)
    };
    // Each of these is a different policy.
    let different = [
        with(&[]),
        with(&[("q1", Fifo)]),
        with(&[("q1", Las)]),
        with(&[("q2", Fifo)]),
        with(&[("q1", Fifo), ("q2", Las)]),
        with(&[("q1", Las), ("q2", Fifo)]),
        with(&[("q1", Fifo), ("q2", Fifo)]),
    ];
    assert_eq!(BTreeSet::from(different).len(), 7);
    // The order the entries went in is not part of the policy.
    assert_eq!(
        with(&[("q1", Fifo), ("q2", Las), ("q3", Fifo)]),
        with(&[("q3", Fifo), ("q2", Las), ("q1", Fifo)])
    );
    // An override equal to the default is still an entry: the
    // configurations differ, and so do the fingerprints.
    assert_ne!(with(&[("q1", Fifo)]), with(&[]));

    let shares = |entries: &[(LinkKind, u32)]| {
        let mut config = PolicyConfig::default();
        config.index.per_kind_share_bp = entries.iter().copied().collect();
        fingerprint(&config)
    };
    let kinds = [
        LinkKind::Nvlink,
        LinkKind::Infiniband,
        LinkKind::Ethernet,
        LinkKind::Pcie,
    ];
    let one_each: BTreeSet<u64> = kinds.iter().map(|&kind| shares(&[(kind, 100)])).collect();
    assert_eq!(one_each.len(), 4);
    assert_ne!(
        shares(&[(LinkKind::Nvlink, 1), (LinkKind::Pcie, 2)]),
        shares(&[(LinkKind::Nvlink, 2), (LinkKind::Pcie, 1)])
    );
    // Every scope level has a tag of its own.
    let levels: BTreeSet<u64> = TopologyLevel::ALL
        .into_iter()
        .map(|level| {
            let mut config = PolicyConfig::default();
            config.placement.max_scope_level = level;
            fingerprint(&config)
        })
        .collect();
    assert_eq!(levels.len(), 8);
}

// ---------------------------------------------------------------------
// The hooks are part of the fingerprint
// ---------------------------------------------------------------------

/// A set with the default configuration and the gate and limits given.
fn hooked(gate: impl PreemptionGate + 'static, limits: impl AdmissionLimits + 'static) -> u64 {
    PolicySet::new(
        PolicyConfig::default(),
        Box::new(KindWeights),
        Box::new(gate),
        Box::new(limits),
    )
    .fingerprint()
}

/// A weights hook of the test's own, named as it likes.
#[derive(Debug)]
struct Flat(&'static str, u64);

impl WeightsPolicy for Flat {
    fn name(&self) -> &'static str {
        self.0
    }

    fn params(&self) -> u64 {
        self.1
    }

    fn weights(&self, _: &Workload) -> Weights {
        Weights::default()
    }
}

#[test]
fn every_hook_and_every_hook_parameter_changes_the_fingerprint() {
    let default = FixedLimits::default();
    assert_eq!(hooked(AllowAllGate, default), base());
    let lost = |max_lost_gpu_ms| MaxLostWorkGate { max_lost_gpu_ms };
    let different = [
        base(),
        // Another gate.
        hooked(lost(0), default),
        // The same gate with other limits.
        hooked(lost(1), default),
        hooked(lost(u64::MAX), default),
        // Other admission limits.
        hooked(AllowAllGate, FixedLimits { max: 255 }),
        hooked(AllowAllGate, FixedLimits { max: 0 }),
        hooked(lost(255), FixedLimits { max: 255 }),
    ];
    assert_eq!(BTreeSet::from(different).len(), different.len());

    // Another weights hook, and the same one with another parameter.
    let weighted = |hook: Flat| {
        PolicySet::new(
            PolicyConfig::default(),
            Box::new(hook),
            Box::new(AllowAllGate),
            Box::new(default),
        )
        .fingerprint()
    };
    let flat = weighted(Flat("flat", 0));
    assert_ne!(flat, base());
    assert_ne!(flat, weighted(Flat("flat", 1)));
    assert_ne!(flat, weighted(Flat("flat-2", 0)));
    // Hooks are told apart by name and parameters, and by nothing
    // else: that is the rule a hook has to keep.
    assert_eq!(weighted(Flat("kind-weights", 0)), base());
    // A name cannot pass for a neighbouring hook's: the hooks are
    // encoded in a fixed order, each with its length.
    assert_ne!(
        weighted(Flat("allow-all", 0)),
        weighted(Flat("kind-weights", 0))
    );
}

// ---------------------------------------------------------------------
// The fingerprint stays identical across runs
// ---------------------------------------------------------------------

#[test]
fn the_default_fingerprint_is_the_documented_encoding() {
    // Pinned: this number may only change together with the encoding
    // version. It was computed outside the crate, byte by byte, from
    // the encoding the module documents, so it also checks the
    // documentation against the code.
    assert_eq!(FINGERPRINT_ENCODING_VERSION, 2);
    assert_eq!(
        base(),
        DEFAULT_FINGERPRINT,
        "the fingerprint of the default policy changed: {:#018x}",
        base()
    );
    assert_eq!(PolicySet::default().fingerprint(), DEFAULT_FINGERPRINT);
    assert_eq!(
        PolicyRegistry::default().active().fingerprint(),
        DEFAULT_FINGERPRINT
    );
}

/// A policy with every field away from its default, built in the
/// order given.
fn busy_policy(reverse: bool) -> PolicyConfig {
    let mut config = PolicyConfig::default();
    let mut edits: Vec<Edit> = EDITS.to_vec();
    if reverse {
        edits.reverse();
    }
    for (_, edit) in edits {
        edit(&mut config);
    }
    for queue in if reverse {
        ["z", "m", "a"]
    } else {
        ["a", "m", "z"]
    } {
        config
            .admission
            .queue_policies
            .insert(qid(queue), OrderingPolicy::LeastAttainedService);
    }
    config
}

/// The fingerprint of [`busy_policy`], worked out outside the crate
/// like the default's: every field, every map and every tag takes part.
const BUSY_FINGERPRINT: u64 = 0xBF60_9702_3122_AA7B;

#[test]
fn the_fingerprint_is_the_same_however_often_and_wherever_it_is_computed() {
    let config = busy_policy(false);
    let expected = fingerprint(&config);
    assert_eq!(expected, BUSY_FINGERPRINT, "{expected:#018x}");
    // Again and again.
    for _ in 0..1_000 {
        assert_eq!(fingerprint(&config), expected);
    }
    // From a copy, from a set built in the other order, and from a
    // configuration that went through its serialized form.
    assert_eq!(fingerprint(&config.clone()), expected);
    assert_eq!(busy_policy(true), config);
    assert_eq!(fingerprint(&busy_policy(true)), expected);
    let json = serde_json::to_string(&config).unwrap();
    let read_back: PolicyConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(fingerprint(&read_back), expected);
    // In other threads.
    let from_threads: Vec<u64> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| fingerprint(&busy_policy(false))))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(from_threads, [expected; 8]);
    // Computing it changes nothing about the set.
    let set = PolicySet::builtin(config.clone());
    assert_eq!((set.fingerprint(), set.fingerprint()), (expected, expected));
    assert_eq!(set.config(), &config);
}

/// What [`the_fingerprint_is_the_same_in_other_processes`] runs in a
/// process of its own: prints the two fingerprints.
#[test]
fn print_fingerprints() {
    println!(
        "FINGERPRINTS={:016x},{:016x}",
        base(),
        fingerprint(&busy_policy(false))
    );
}

#[test]
fn the_fingerprint_is_the_same_in_other_processes() {
    // Run this test binary again, three times, each a process of its
    // own with its own memory layout and its own hasher seeds, and
    // read the fingerprints it prints.
    let expected = format!(
        "FINGERPRINTS={:016x},{:016x}",
        DEFAULT_FINGERPRINT, BUSY_FINGERPRINT
    );
    let binary = std::env::current_exe().unwrap();
    for run in 0..3 {
        let output = Command::new(&binary)
            .args([
                "print_fingerprints",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .output()
            .expect("the test binary runs");
        assert!(output.status.success(), "run {run} failed");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let printed: Vec<&str> = stdout
            .lines()
            .filter_map(|line| line.find("FINGERPRINTS=").map(|start| &line[start..]))
            .collect();
        assert_eq!(printed, [expected.as_str()], "run {run}: {stdout}");
    }
}

// ---------------------------------------------------------------------
// The configuration
// ---------------------------------------------------------------------

#[test]
fn defaults() {
    let config = PolicyConfig::default();
    assert_eq!((config.name.as_str(), config.version), ("default", 1));
    assert_eq!(config.label(), "default@1");
    assert!(config.preemption_enabled && config.reservations_enabled);
    assert!(config.backfill_enabled && config.inference_first);
    assert!(!config.tie_shuffle);
    assert_eq!(config.fabric_ready_timeout, ms(120_000));
    assert_eq!(config.bind_timeout, ms(300_000));
    assert_eq!(config.release_timeout, ms(300_000));
    assert_eq!(config.retain_terminal_for, ms(600_000));
    assert_eq!(config.max_cycle_work_units, 2_000_000);
    assert_eq!(config.validate(), Ok(()));
}

#[test]
fn a_configuration_round_trips_and_fills_in_defaults() {
    let config = busy_policy(false);
    let json = serde_json::to_string(&config).unwrap();
    assert_eq!(serde_json::from_str::<PolicyConfig>(&json).unwrap(), config);
    assert_eq!(
        serde_json::from_str::<PolicyConfig>("{}").unwrap(),
        PolicyConfig::default()
    );
    let partial: PolicyConfig = serde_json::from_str(
        r#"{"name": "night", "tie_shuffle": true, "budget": {"beam_width": 2},
            "admission": {"aging_cap": 5}}"#,
    )
    .unwrap();
    assert_eq!(partial.name, "night");
    assert!(partial.tie_shuffle);
    assert_eq!(
        (partial.budget.beam_width, partial.budget.max_candidates),
        (2, 16)
    );
    assert_eq!(partial.admission.aging_cap, 5);
    assert_eq!(partial.version, 1);
    // Fields nobody knows are refused, at every depth.
    for bad in [
        r#"{"tie_shufle": true}"#,
        r#"{"budget": {"beam": 2}}"#,
        r#"{"admission": {"halflife": 1}}"#,
        r#"{"index": {"admissible_share_bp": 10001}}"#,
    ] {
        assert!(serde_json::from_str::<PolicyConfig>(bad).is_err(), "{bad}");
    }
}

#[test]
fn validation_names_the_field() {
    let field = |edit: fn(&mut PolicyConfig)| {
        let mut config = PolicyConfig::default();
        edit(&mut config);
        match config.validate() {
            Err(CycleError::Model(ModelError::InvalidQuantity { field, .. })) => field,
            other => panic!("expected an invalid quantity, got {other:?}"),
        }
    };
    assert_eq!(field(|c| c.name.clear()), "name");
    assert_eq!(
        field(|c| c.fabric_ready_timeout = ms(0)),
        "fabric_ready_timeout"
    );
    assert_eq!(field(|c| c.bind_timeout = ms(0)), "bind_timeout");
    assert_eq!(field(|c| c.release_timeout = ms(0)), "release_timeout");
    assert_eq!(
        field(|c| c.max_cycle_work_units = 0),
        "max_cycle_work_units"
    );
    // The nested configurations are checked by their own rules.
    assert_eq!(field(|c| c.admission.half_life = ms(0)), "half_life");
    assert_eq!(
        field(|c| c.index.degraded_share_bp = 10_001),
        "degraded_share_bp"
    );
    let mut config = PolicyConfig::default();
    config.placement.cross_domain_share_bp = 10_001;
    assert!(matches!(
        config.validate(),
        Err(CycleError::InconsistentInputs(text)) if text.contains("cross_domain_share_bp")
    ));
    // Keeping ended allocations for no time at all is a choice.
    let config = PolicyConfig {
        retain_terminal_for: ms(0),
        ..PolicyConfig::default()
    };
    assert_eq!(config.validate(), Ok(()));
}

// ---------------------------------------------------------------------
// The built-in hooks
// ---------------------------------------------------------------------

#[test]
fn weights_follow_the_kind_of_workload() {
    let of = |kind| KindWeights.weights(&spec("w", "a", "normal", kind, 2));
    let default = Weights::default();
    assert_eq!(of(WorkloadKind::Training), default);
    assert_eq!(of(WorkloadKind::Batch), default);
    // Inference: replicas apart, fragmentation at half weight.
    let inference = of(WorkloadKind::Inference);
    assert_eq!((inference.spread, inference.fragmentation), (300, 100));
    assert_eq!(
        Weights {
            spread: 0,
            fragmentation: 200,
            ..inference
        },
        default
    );
    // Interactive: fragmentation doubled and nothing else.
    let interactive = of(WorkloadKind::Interactive);
    assert_eq!(interactive.fragmentation, 400);
    assert_eq!(
        Weights {
            fragmentation: 200,
            ..interactive
        },
        default
    );
    assert_eq!(
        (KindWeights.name(), KindWeights.params()),
        ("kind-weights", 0)
    );
    // The same workload, the same weights.
    assert_eq!(of(WorkloadKind::Inference), of(WorkloadKind::Inference));
}

/// The requester and the plan of the preemption in the base fixture,
/// with the plan's lost work set to `lost_gpu_ms`.
fn planned(lost_gpu_ms: u64) -> (PendingEntry, PreemptionPlan) {
    let parts = Parts::base();
    let preemption = parts.preemption("requester", &["victim-1", "victim-2"], &[]);
    let mut plan = preemption.plan;
    plan.lost_gpu_ms = lost_gpu_ms;
    (preemption.requester, plan)
}

#[test]
fn the_lost_work_gate_refuses_plans_above_its_limit() {
    let gate = MaxLostWorkGate {
        max_lost_gpu_ms: 1_000,
    };
    assert_eq!((gate.name(), gate.params()), ("max-lost-work", 1_000));
    let allow = |lost: u64| {
        let (requester, plan) = planned(lost);
        gate.allow(&requester, &plan, at(0))
    };
    assert_eq!(allow(0), Ok(()));
    assert_eq!(allow(999), Ok(()));
    // At the limit is within it.
    assert_eq!(allow(1_000), Ok(()));
    let refused: Reason = allow(1_001).unwrap_err();
    assert_eq!(refused.code, ReasonCode::PreemptionPending);
    assert_eq!(refused.level, Some(TopologyLevel::Site));
    assert!(refused.domain.is_some());
    assert_eq!(
        refused.detail,
        "preempting 2 workload(s) for requester would lose 1001 GPU-ms of work; the limit is 1000"
    );
    assert!(allow(u64::MAX).is_err());
    // The limits at the ends of the range.
    let never = MaxLostWorkGate { max_lost_gpu_ms: 0 };
    let (requester, plan) = planned(1);
    assert!(never.allow(&requester, &plan, at(0)).is_err());
    let (requester, plan) = planned(0);
    assert_eq!(never.allow(&requester, &plan, at(0)), Ok(()));
    let always = MaxLostWorkGate {
        max_lost_gpu_ms: u64::MAX,
    };
    let (requester, plan) = planned(u64::MAX);
    assert_eq!(always.allow(&requester, &plan, at(0)), Ok(()));
    // The time does not matter to it.
    assert_eq!(
        gate.allow(&requester, &plan, at(0)),
        gate.allow(&requester, &plan, Timestamp::from_millis(u64::MAX))
    );
}

#[test]
fn the_allow_all_gate_and_the_fixed_limits() {
    let (requester, plan) = planned(u64::MAX);
    assert_eq!(AllowAllGate.allow(&requester, &plan, at(0)), Ok(()));
    assert_eq!(
        (AllowAllGate.name(), AllowAllGate.params()),
        ("allow-all", 0)
    );

    let limits = FixedLimits::default();
    assert_eq!(limits.max, 256);
    assert_eq!(DEFAULT_MAX_ADMISSIONS, 256);
    assert_eq!((limits.name(), limits.params()), ("fixed-limits", 256));
    for pending in [0, 1, 255, 256, 257, usize::MAX] {
        assert_eq!(limits.max_admissions(pending), 256);
    }
    assert_eq!(FixedLimits { max: 0 }.max_admissions(10), 0);
    assert_eq!(FixedLimits { max: u32::MAX }.max_admissions(0), u32::MAX);
}

#[test]
fn a_set_hands_out_its_configuration_and_hooks() {
    let config = PolicyConfig {
        name: "night".into(),
        version: 3,
        ..PolicyConfig::default()
    };
    let set = PolicySet::new(
        config.clone(),
        Box::new(KindWeights),
        Box::new(MaxLostWorkGate { max_lost_gpu_ms: 5 }),
        Box::new(FixedLimits { max: 9 }),
    );
    assert_eq!((set.name(), set.version()), ("night", 3));
    assert_eq!(set.config(), &config);
    assert_eq!(set.weights().name(), "kind-weights");
    assert_eq!(
        (set.gate().name(), set.gate().params()),
        ("max-lost-work", 5)
    );
    assert_eq!(set.limits().max_admissions(100), 9);
    // The built-in set: the three hooks that come with the scheduler.
    let builtin = PolicySet::builtin(config);
    let names = (
        builtin.weights().name(),
        builtin.gate().name(),
        builtin.limits().name(),
    );
    assert_eq!(names, ("kind-weights", "allow-all", "fixed-limits"));
    assert_eq!(builtin.limits().max_admissions(0), 256);
    // A set can be printed, hooks and all.
    assert!(format!("{set:?}").contains("MaxLostWorkGate"));
    let _ = wid("unused");
}

// ---------------------------------------------------------------------
// The registry
// ---------------------------------------------------------------------

fn named(name: &str, version: u32) -> PolicySet {
    let mut config = PolicyConfig {
        name: name.into(),
        version,
        ..PolicyConfig::default()
    };
    // Something that differs between versions.
    config.admission.aging_cap = version;
    PolicySet::builtin(config)
}

#[test]
fn a_registry_holds_versions_and_one_is_active() {
    let mut registry = PolicyRegistry::new(named("day", 1)).unwrap();
    assert_eq!((registry.len(), registry.is_empty()), (1, false));
    assert_eq!(registry.active().config().label(), "day@1");
    registry.register(named("day", 2)).unwrap();
    registry.register(named("night", 1)).unwrap();
    registry.register(named("day", 10)).unwrap();
    // Registering activates nothing.
    assert_eq!(registry.active().version(), 1);
    let labels: Vec<String> = registry.sets().map(|set| set.config().label()).collect();
    // By name, then by version as a number.
    assert_eq!(labels, ["day@1", "day@2", "day@10", "night@1"]);
    assert_eq!(
        registry.get("day", 2).unwrap().config().admission.aging_cap,
        2
    );
    assert!(registry.get("day", 3).is_none());
    assert!(registry.get("dusk", 1).is_none());
    assert_eq!(registry.latest("day").unwrap().version(), 10);
    assert_eq!(registry.latest("night").unwrap().version(), 1);
    assert!(registry.latest("dusk").is_none());
    // A name that another name starts with is another name.
    assert!(registry.latest("da").is_none());

    registry.activate("night", 1).unwrap();
    assert_eq!(registry.active().name(), "night");
    registry.activate("day", 10).unwrap();
    assert_eq!(registry.active().config().label(), "day@10");
    // Each version has a fingerprint of its own.
    let fingerprints: BTreeSet<u64> = registry.sets().map(PolicySet::fingerprint).collect();
    assert_eq!(fingerprints.len(), 4);
    assert_eq!(
        registry.active().fingerprint(),
        named("day", 10).fingerprint()
    );
}

#[test]
fn a_registry_refuses_duplicates_unknown_policies_and_invalid_ones() {
    let mut registry = PolicyRegistry::new(named("day", 1)).unwrap();
    registry.register(named("day", 2)).unwrap();
    registry.activate("day", 2).unwrap();

    // The same name and version again, even with other settings.
    let mut changed = named("day", 1);
    assert_ne!(changed.fingerprint(), 0);
    changed = PolicySet::new(
        changed.config().clone(),
        Box::new(KindWeights),
        Box::new(MaxLostWorkGate { max_lost_gpu_ms: 1 }),
        Box::new(FixedLimits::default()),
    );
    assert_eq!(
        registry.register(changed).unwrap_err(),
        CycleError::Model(ModelError::DuplicateEntry {
            kind: "policy",
            value: "day@1".into()
        })
    );
    // What was registered first is what is there.
    assert_eq!(registry.get("day", 1).unwrap().gate().name(), "allow-all");
    assert_eq!(registry.len(), 2);

    for (name, version) in [("day", 3), ("night", 1), ("", 0)] {
        assert_eq!(
            registry.activate(name, version),
            Err(CycleError::UnknownPolicy(format!("{name}@{version}")))
        );
    }
    // A failed activation leaves the active policy alone.
    assert_eq!(registry.active().config().label(), "day@2");

    // A set whose configuration does not validate is not taken.
    let invalid = PolicyConfig {
        name: "broken".into(),
        max_cycle_work_units: 0,
        ..PolicyConfig::default()
    };
    assert!(registry
        .register(PolicySet::builtin(invalid.clone()))
        .is_err());
    assert!(registry.get("broken", 1).is_none());
    assert!(PolicyRegistry::new(PolicySet::builtin(invalid)).is_err());
    // The default registry holds the default policy.
    let default = PolicyRegistry::default();
    assert_eq!(default.active().config(), &PolicyConfig::default());
    assert_eq!(default.len(), 1);
}
