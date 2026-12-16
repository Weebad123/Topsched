//! The engine configuration: defaults, the TOML file, environment
//! overrides and, most of all, validation.
//!
//! The validation tests are built around [`RULES`], one entry per rule
//! of the module documentation. Each rule is broken alone in an
//! otherwise valid configuration and must be refused under its field's
//! name; each is also held at the edge of what it allows and must
//! pass. A property test then holds `validate` against an oracle
//! written independently of it, over configurations broken in several
//! places at once, and the tests count what they covered.

// Tests change one field of a configuration at a time.
#![allow(clippy::field_reassign_with_default)]

use std::collections::BTreeSet;

use proptest::prelude::*;
use proptest::strategy::ValueTree;

use topsched_engine::config::{
    Channels, CycleTiming, EngineConfig, LeaderConfig, LogFormat, PolicyRef, StoreBackend,
    TelemetryConfig, ENV_PREFIX, MAX_CHANNEL_CAPACITY, MAX_NODE_ID_LEN,
};
use topsched_engine::topsched_core::prelude::DurationMs;
use topsched_engine::EngineError;

fn ms(millis: u64) -> DurationMs {
    DurationMs::from_millis(millis)
}

fn redb(path: &str, checkpoint_every: u64) -> StoreBackend {
    StoreBackend::Redb {
        path: path.into(),
        checkpoint_every,
    }
}

fn config_error<T: std::fmt::Debug>(result: Result<T, EngineError>) -> String {
    match result {
        Err(EngineError::Config(why)) => why,
        other => panic!("expected a Config error, got {other:?}"),
    }
}

fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(name, value)| (format!("{ENV_PREFIX}{name}"), (*value).to_string()))
        .collect()
}

// ---------------------------------------------------------------------
// Defaults and the file
// ---------------------------------------------------------------------

#[test]
fn the_defaults_are_the_documented_ones_and_valid() {
    let config = EngineConfig::default();
    assert_eq!(config.node_id, "node-0");
    assert_eq!(config.store, StoreBackend::Memory);
    assert_eq!(
        config.cycle,
        CycleTiming {
            interval: ms(1_000),
            min_gap: ms(50),
            max_conflict_retries: 3
        }
    );
    assert_eq!(
        config.leader,
        LeaderConfig {
            ttl: ms(10_000),
            keepalive_every: ms(3_000),
            reaper_every: ms(1_000)
        }
    );
    assert_eq!(
        config.policy,
        PolicyRef {
            name: "default".into(),
            version: 1
        }
    );
    assert_eq!(
        config.channels,
        Channels {
            signals_capacity: 4_096,
            notices_capacity: 4_096
        }
    );
    assert_eq!(
        config.telemetry,
        TelemetryConfig {
            format: LogFormat::Pretty,
            level: "info".into(),
            otel_endpoint: None
        }
    );
    assert_eq!(config.shutdown_grace, ms(10_000));
    config.validate().unwrap();
}

#[test]
fn an_empty_file_is_the_defaults() {
    assert_eq!(
        EngineConfig::from_toml_str("").unwrap(),
        EngineConfig::default()
    );
}

#[test]
fn a_file_sets_what_it_names_and_leaves_the_rest() {
    let config = EngineConfig::from_toml_str(
        r#"
        node_id = "scheduler-a"
        shutdown_grace = 2500

        [store]
        backend = "redb"
        path = "/var/lib/topsched/state.redb"

        [cycle]
        interval = 500

        [leader]
        ttl = 20000
        keepalive_every = 9999

        [policy]
        name = "fast"
        version = 4

        [channels]
        notices_capacity = 8

        [telemetry]
        format = "json"
        level = "debug"
        otel_endpoint = "http://collector:4317"
        "#,
    )
    .unwrap();
    assert_eq!(config.node_id, "scheduler-a");
    assert_eq!(config.shutdown_grace, ms(2_500));
    // `checkpoint_every` was left out: its default.
    assert_eq!(config.store, redb("/var/lib/topsched/state.redb", 10_000));
    assert_eq!(config.cycle.interval, ms(500));
    assert_eq!(config.cycle.min_gap, ms(50));
    assert_eq!(config.leader.ttl, ms(20_000));
    assert_eq!(config.leader.keepalive_every, ms(9_999));
    assert_eq!(config.leader.reaper_every, ms(1_000));
    assert_eq!(config.policy.name, "fast");
    assert_eq!(config.policy.version, 4);
    assert_eq!(config.channels.signals_capacity, 4_096);
    assert_eq!(config.channels.notices_capacity, 8);
    assert_eq!(config.telemetry.format, LogFormat::Json);
    assert_eq!(config.telemetry.level, "debug");
    assert_eq!(
        config.telemetry.otel_endpoint.as_deref(),
        Some("http://collector:4317")
    );
}

#[test]
fn unknown_fields_are_refused_everywhere() {
    for (text, field) in [
        ("nodeid = 'a'", "nodeid"),
        ("[store]\nbackend = 'memory'\nfoo = 1", "foo"),
        ("[store]\nbackend = 'redb'\npath = 'x'\nfoo = 1", "foo"),
        ("[cycle]\nintervl = 5", "intervl"),
        ("[leader]\nttl_ms = 5", "ttl_ms"),
        ("[policy]\nver = 2", "ver"),
        ("[channels]\nsignals = 2", "signals"),
        ("[telemetry]\nendpoint = 'http://x'", "endpoint"),
        ("[engine]\nnode_id = 'a'", "engine"),
    ] {
        let why = config_error(EngineConfig::from_toml_str(text));
        assert!(why.contains(field), "{text:?}: {why}");
    }
}

#[test]
fn the_store_table_is_held_to_its_backend() {
    // A redb field beside the memory backend would be silently unused.
    let why = config_error(EngineConfig::from_toml_str(
        "[store]\nbackend = 'memory'\npath = '/data/state.redb'",
    ));
    assert!(why.contains("path") && why.contains("memory"), "{why}");
    let why = config_error(EngineConfig::from_toml_str(
        "[store]\nbackend = 'memory'\ncheckpoint_every = 5",
    ));
    assert!(why.contains("checkpoint_every"), "{why}");

    for (text, needle) in [
        ("[store]\nbackend = 'redb'", "path"),
        ("[store]\npath = 'x'", "backend"),
        ("[store]", "backend"),
        ("[store]\nbackend = 'etcd'", "etcd"),
        ("[store]\nbackend = 'Redb'\npath = 'x'", "Redb"),
    ] {
        let why = config_error(EngineConfig::from_toml_str(text));
        assert!(why.contains(needle), "{text:?}: {why}");
    }
    assert_eq!(
        EngineConfig::from_toml_str("[store]\nbackend = 'memory'")
            .unwrap()
            .store,
        StoreBackend::Memory
    );
}

#[test]
fn values_of_the_wrong_type_are_refused() {
    for text in [
        "node_id = 5",
        "shutdown_grace = '10s'",
        "shutdown_grace = -1",
        "shutdown_grace = 1.5",
        "[cycle]\nmax_conflict_retries = 4294967296",
        "[cycle]\ninterval = true",
        "[telemetry]\nformat = 'xml'",
        "[telemetry]\nformat = 'JSON'",
        "[telemetry]\nlevel = 3",
        "[channels]\nsignals_capacity = -4",
        "[policy]\nversion = 'one'",
        "cycle = 5",
        "this is not toml",
    ] {
        config_error(EngineConfig::from_toml_str(text));
    }
}

#[test]
fn from_toml_str_validates() {
    let why = config_error(EngineConfig::from_toml_str("node_id = 'Node_0'"));
    assert!(why.starts_with("node_id: "), "{why}");
    let why = config_error(EngineConfig::from_toml_str(
        "[leader]\nkeepalive_every = 5000",
    ));
    assert!(why.starts_with("leader.keepalive_every: "), "{why}");
}

#[test]
fn to_toml_string_round_trips() {
    let mut config = EngineConfig::default();
    assert_eq!(
        EngineConfig::from_toml_str(&config.to_toml_string().unwrap()).unwrap(),
        config
    );

    config.node_id = "b-2".into();
    config.store = redb("/data/with \"quotes\" and \\ slashes.redb", 7);
    config.cycle.max_conflict_retries = 0;
    config.telemetry.format = LogFormat::Json;
    config.telemetry.level = "WARN".into();
    config.telemetry.otel_endpoint = Some("https://collector.example:4317/v1".into());
    config.shutdown_grace = ms(0);
    let text = config.to_toml_string().unwrap();
    assert_eq!(EngineConfig::from_toml_str(&text).unwrap(), config);
    // Every field is written, so the output documents the settings.
    for field in [
        "node_id",
        "backend",
        "path",
        "checkpoint_every",
        "interval",
        "min_gap",
        "max_conflict_retries",
        "ttl",
        "keepalive_every",
        "reaper_every",
        "name",
        "version",
        "signals_capacity",
        "notices_capacity",
        "format",
        "level",
        "otel_endpoint",
        "shutdown_grace",
    ] {
        assert!(text.contains(&format!("{field} = ")), "{field} in\n{text}");
    }
}

#[test]
fn the_largest_numbers_round_trip() {
    let mut config = EngineConfig::default();
    config.shutdown_grace = ms(u64::MAX);
    config.leader.ttl = ms(u64::MAX);
    config.cycle.max_conflict_retries = u32::MAX;
    config.policy.version = u32::MAX;
    config.validate().unwrap();
    let text = config.to_toml_string().unwrap();
    assert_eq!(EngineConfig::from_toml_str(&text).unwrap(), config);
}

// ---------------------------------------------------------------------
// Environment overrides
// ---------------------------------------------------------------------

#[test]
fn every_field_has_an_override() {
    let mut config = EngineConfig::default();
    config
        .apply_env(env(&[
            ("NODE_ID", "node-9"),
            ("STORE__BACKEND", "redb"),
            ("STORE__PATH", "/data/s.redb"),
            ("STORE__CHECKPOINT_EVERY", "77"),
            ("CYCLE__INTERVAL", "2000"),
            ("CYCLE__MIN_GAP", "20"),
            ("CYCLE__MAX_CONFLICT_RETRIES", "9"),
            ("LEADER__TTL", "30000"),
            ("LEADER__KEEPALIVE_EVERY", "7000"),
            ("LEADER__REAPER_EVERY", "500"),
            ("POLICY__NAME", "fast"),
            ("POLICY__VERSION", "3"),
            ("CHANNELS__SIGNALS_CAPACITY", "16"),
            ("CHANNELS__NOTICES_CAPACITY", "32"),
            ("TELEMETRY__FORMAT", "json"),
            ("TELEMETRY__LEVEL", "debug"),
            ("TELEMETRY__OTEL_ENDPOINT", "http://c:4317"),
            ("SHUTDOWN_GRACE", "1234"),
        ]))
        .unwrap();
    let expected = EngineConfig {
        node_id: "node-9".into(),
        store: redb("/data/s.redb", 77),
        cycle: CycleTiming {
            interval: ms(2_000),
            min_gap: ms(20),
            max_conflict_retries: 9,
        },
        leader: LeaderConfig {
            ttl: ms(30_000),
            keepalive_every: ms(7_000),
            reaper_every: ms(500),
        },
        policy: PolicyRef {
            name: "fast".into(),
            version: 3,
        },
        channels: Channels {
            signals_capacity: 16,
            notices_capacity: 32,
        },
        telemetry: TelemetryConfig {
            format: LogFormat::Json,
            level: "debug".into(),
            otel_endpoint: Some("http://c:4317".into()),
        },
        shutdown_grace: ms(1_234),
    };
    assert_eq!(config, expected);
    config.validate().unwrap();
    // Nothing is left at its default: the test would notice a field
    // that gained no override.
    let defaults = EngineConfig::default();
    assert_ne!(config.node_id, defaults.node_id);
    assert_ne!(config.store, defaults.store);
    assert_ne!(config.cycle.interval, defaults.cycle.interval);
    assert_ne!(config.cycle.min_gap, defaults.cycle.min_gap);
    assert_ne!(
        config.cycle.max_conflict_retries,
        defaults.cycle.max_conflict_retries
    );
    assert_ne!(config.leader.ttl, defaults.leader.ttl);
    assert_ne!(
        config.leader.keepalive_every,
        defaults.leader.keepalive_every
    );
    assert_ne!(config.leader.reaper_every, defaults.leader.reaper_every);
    assert_ne!(config.policy.name, defaults.policy.name);
    assert_ne!(config.policy.version, defaults.policy.version);
    assert_ne!(
        config.channels.signals_capacity,
        defaults.channels.signals_capacity
    );
    assert_ne!(
        config.channels.notices_capacity,
        defaults.channels.notices_capacity
    );
    assert_ne!(config.telemetry, defaults.telemetry);
    assert_ne!(config.shutdown_grace, defaults.shutdown_grace);
}

#[test]
fn variables_without_the_prefix_are_not_looked_at() {
    let mut config = EngineConfig::default();
    config
        .apply_env([
            ("PATH".to_string(), "/usr/bin".to_string()),
            ("NODE_ID".to_string(), "other".to_string()),
            (
                "TOPSCHED_CONFIG".to_string(),
                "/etc/topsched.toml".to_string(),
            ),
            ("TOPSCHED_API_LISTEN".to_string(), "0.0.0.0:1".to_string()),
            ("topsched_engine_node_id".to_string(), "lower".to_string()),
            ("RUST_LOG".to_string(), "debug".to_string()),
        ])
        .unwrap();
    assert_eq!(config, EngineConfig::default());
    config.apply_env(Vec::new()).unwrap();
    assert_eq!(config, EngineConfig::default());
}

#[test]
fn an_override_that_names_no_field_or_does_not_parse_is_refused() {
    for (name, value) in [
        ("NODEID", "a"),
        ("NODE__ID", "a"),
        ("CYCLE_INTERVAL", "5"),
        ("CYCLE__INTERVAL_MS", "5"),
        ("", "x"),
        ("STORE", "redb"),
        ("CYCLE__INTERVAL", "1s"),
        ("CYCLE__INTERVAL", ""),
        ("CYCLE__INTERVAL", "-5"),
        ("CYCLE__INTERVAL", " 5"),
        ("CYCLE__MIN_GAP", "1.5"),
        ("CYCLE__MAX_CONFLICT_RETRIES", "4294967296"),
        ("LEADER__TTL", "ten"),
        ("LEADER__KEEPALIVE_EVERY", "18446744073709551616"),
        ("LEADER__REAPER_EVERY", "0x10"),
        ("POLICY__VERSION", "v1"),
        ("CHANNELS__SIGNALS_CAPACITY", "many"),
        ("CHANNELS__NOTICES_CAPACITY", "-1"),
        ("TELEMETRY__FORMAT", "JSON"),
        ("TELEMETRY__FORMAT", "xml"),
        ("STORE__BACKEND", "etcd"),
        ("STORE__BACKEND", ""),
        ("SHUTDOWN_GRACE", "soon"),
    ] {
        let mut config = EngineConfig::default();
        let why = config_error(config.apply_env(env(&[(name, value)])));
        assert!(
            why.starts_with(&format!("{ENV_PREFIX}{name}: ")),
            "{name}={value}: {why}"
        );
        assert_eq!(config, EngineConfig::default(), "{name}={value}");
    }
}

#[test]
fn overrides_apply_all_or_not_at_all() {
    let mut config = EngineConfig::default();
    // Whatever order they come in, and wherever the bad one sorts.
    for bad in [("ZZZ", "1"), ("AAA", "1"), ("LEADER__TTL", "x")] {
        let vars = env(&[("NODE_ID", "node-7"), bad, ("SHUTDOWN_GRACE", "5")]);
        config_error(config.apply_env(vars.clone()));
        assert_eq!(config, EngineConfig::default());
        config_error(config.apply_env(vars.into_iter().rev()));
        assert_eq!(config, EngineConfig::default());
    }
}

#[test]
fn store_overrides_do_not_depend_on_their_order() {
    let vars = env(&[
        ("STORE__PATH", "/data/s.redb"),
        ("STORE__CHECKPOINT_EVERY", "5"),
        ("STORE__BACKEND", "redb"),
    ]);
    let mut forwards = EngineConfig::default();
    forwards.apply_env(vars.clone()).unwrap();
    let mut backwards = EngineConfig::default();
    backwards.apply_env(vars.into_iter().rev()).unwrap();
    assert_eq!(forwards.store, redb("/data/s.redb", 5));
    assert_eq!(forwards, backwards);
}

#[test]
fn store_overrides_are_held_to_the_backend() {
    // A path for the memory backend would be silently unused.
    for vars in [
        env(&[("STORE__PATH", "/data/s.redb")]),
        env(&[("STORE__CHECKPOINT_EVERY", "5")]),
    ] {
        let mut config = EngineConfig::default();
        let why = config_error(config.apply_env(vars));
        assert!(why.contains("redb"), "{why}");
        assert_eq!(config.store, StoreBackend::Memory);
    }
    let mut config = EngineConfig::default();
    config.store = redb("/data/s.redb", 9);
    let why = config_error(config.apply_env(env(&[
        ("STORE__BACKEND", "memory"),
        ("STORE__PATH", "/other"),
    ])));
    assert!(why.contains("STORE__PATH"), "{why}");
    assert_eq!(config.store, redb("/data/s.redb", 9));

    // Fields of a redb backend change one at a time.
    config
        .apply_env(env(&[("STORE__CHECKPOINT_EVERY", "3")]))
        .unwrap();
    assert_eq!(config.store, redb("/data/s.redb", 3));
    config
        .apply_env(env(&[("STORE__BACKEND", "redb")]))
        .unwrap();
    assert_eq!(config.store, redb("/data/s.redb", 3));
    config
        .apply_env(env(&[("STORE__BACKEND", "memory")]))
        .unwrap();
    assert_eq!(config.store, StoreBackend::Memory);

    // Switching to redb without a path parses, and then fails the check.
    config
        .apply_env(env(&[("STORE__BACKEND", "redb")]))
        .unwrap();
    let why = config_error(config.validate());
    assert!(why.starts_with("store.path: "), "{why}");
}

#[test]
fn an_empty_endpoint_override_clears_the_endpoint() {
    let mut config = EngineConfig::default();
    config.telemetry.otel_endpoint = Some("http://c:4317".into());
    config
        .apply_env(env(&[("TELEMETRY__OTEL_ENDPOINT", "")]))
        .unwrap();
    assert_eq!(config.telemetry.otel_endpoint, None);
}

#[test]
fn of_two_variables_with_one_name_the_later_wins() {
    let mut config = EngineConfig::default();
    config
        .apply_env(env(&[("NODE_ID", "first"), ("NODE_ID", "second")]))
        .unwrap();
    assert_eq!(config.node_id, "second");
}

#[test]
fn apply_env_does_not_validate_but_load_does() {
    let mut config = EngineConfig::default();
    config.apply_env(env(&[("NODE_ID", "NOT VALID")])).unwrap();
    assert_eq!(config.node_id, "NOT VALID");
    config_error(config.validate());
}

#[test]
fn load_reads_the_file_applies_overrides_and_validates() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("engine.toml");
    std::fs::write(&path, "node_id = 'from-file'\n[cycle]\ninterval = 700\n").unwrap();

    let config = EngineConfig::load_with_env(&path, Vec::new()).unwrap();
    assert_eq!(config.node_id, "from-file");
    assert_eq!(config.cycle.interval, ms(700));

    // The environment wins over the file; the file over the defaults.
    let config = EngineConfig::load_with_env(&path, env(&[("NODE_ID", "from-env")])).unwrap();
    assert_eq!(config.node_id, "from-env");
    assert_eq!(config.cycle.interval, ms(700));
    assert_eq!(config.leader, LeaderConfig::default());

    // An override may break a rule…
    let why = config_error(EngineConfig::load_with_env(
        &path,
        env(&[("CYCLE__MIN_GAP", "701")]),
    ));
    assert!(why.starts_with("cycle.min_gap: "), "{why}");
    // …or mend a file that breaks one.
    std::fs::write(&path, "[leader]\nttl = 1000\n").unwrap();
    let why = config_error(EngineConfig::load_with_env(&path, Vec::new()));
    assert!(why.starts_with("leader.keepalive_every: "), "{why}");
    let config =
        EngineConfig::load_with_env(&path, env(&[("LEADER__KEEPALIVE_EVERY", "300")])).unwrap();
    assert_eq!(config.leader.keepalive_every, ms(300));

    // The real environment: no test of this process sets an override.
    std::fs::write(&path, "node_id = 'real-env'\n").unwrap();
    assert_eq!(EngineConfig::load(&path).unwrap().node_id, "real-env");
}

#[test]
fn load_names_the_file_it_could_not_use() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.toml");
    let why = config_error(EngineConfig::load(&missing));
    assert!(why.contains("missing.toml"), "{why}");

    let broken = dir.path().join("broken.toml");
    std::fs::write(&broken, "node_id = \n").unwrap();
    let why = config_error(EngineConfig::load(&broken));
    assert!(why.contains("broken.toml"), "{why}");

    let why = config_error(EngineConfig::load(dir.path()));
    assert!(why.contains(&dir.path().display().to_string()), "{why}");
}

// ---------------------------------------------------------------------
// Validation, rule by rule
// ---------------------------------------------------------------------

type Mutation = (&'static str, fn(&mut EngineConfig));

/// One rule of validation: the field it is reported under, ways to
/// break it and nothing else, and values at the edge of what it allows.
struct Rule {
    id: &'static str,
    field: &'static str,
    broken: &'static [Mutation],
    allowed: &'static [Mutation],
}

/// A valid configuration with every optional part present, so that
/// every rule has something to break.
fn base() -> EngineConfig {
    let mut config = EngineConfig::default();
    config.store = redb("/var/lib/topsched/state.redb", 10_000);
    config.telemetry.otel_endpoint = Some("http://collector:4317".into());
    config
}

const RULES: &[Rule] = &[
    Rule {
        id: "node_id is not empty",
        field: "node_id",
        broken: &[("empty", |c| c.node_id = String::new())],
        allowed: &[("one character", |c| c.node_id = "a".into())],
    },
    Rule {
        id: "node_id is at most 63 characters",
        field: "node_id",
        broken: &[
            ("64 characters", |c| c.node_id = "a".repeat(64)),
            ("1000 characters", |c| c.node_id = "a".repeat(1_000)),
        ],
        allowed: &[("63 characters", |c| c.node_id = "a".repeat(63))],
    },
    Rule {
        id: "node_id is of [a-z0-9-]",
        field: "node_id",
        broken: &[
            ("upper case", |c| c.node_id = "Node-0".into()),
            ("underscore", |c| c.node_id = "node_0".into()),
            ("dot", |c| c.node_id = "node.0".into()),
            ("space", |c| c.node_id = "node 0".into()),
            ("leading space", |c| c.node_id = " node-0".into()),
            ("trailing newline", |c| c.node_id = "node-0\n".into()),
            ("slash", |c| c.node_id = "a/b".into()),
            ("nul", |c| c.node_id = "a\0b".into()),
            ("non-ascii letter", |c| c.node_id = "nodé".into()),
            ("non-ascii digit", |c| c.node_id = "node-٣".into()),
        ],
        allowed: &[
            ("digits only", |c| c.node_id = "0123456789".into()),
            ("hyphens only", |c| c.node_id = "---".into()),
            ("whole alphabet", |c| {
                c.node_id = "abcdefghijklmnopqrstuvwxyz-0123456789".into();
            }),
        ],
    },
    Rule {
        id: "store.path is not empty",
        field: "store.path",
        broken: &[("empty", |c| c.store = redb("", 10_000))],
        allowed: &[("one character", |c| c.store = redb("s", 10_000))],
    },
    Rule {
        id: "store.checkpoint_every is at least 1",
        field: "store.checkpoint_every",
        broken: &[("zero", |c| c.store = redb("s", 0))],
        allowed: &[
            ("one", |c| c.store = redb("s", 1)),
            ("max", |c| c.store = redb("s", u64::MAX)),
        ],
    },
    Rule {
        id: "cycle.interval is above zero",
        field: "cycle.interval",
        broken: &[("zero", |c| c.cycle.interval = ms(0))],
        allowed: &[
            ("one, with the gap", |c| {
                c.cycle.interval = ms(1);
                c.cycle.min_gap = ms(1);
            }),
            ("max", |c| c.cycle.interval = ms(u64::MAX)),
        ],
    },
    Rule {
        id: "cycle.min_gap is above zero",
        field: "cycle.min_gap",
        broken: &[("zero", |c| c.cycle.min_gap = ms(0))],
        allowed: &[("one", |c| c.cycle.min_gap = ms(1))],
    },
    Rule {
        id: "cycle.min_gap is at most cycle.interval",
        field: "cycle.min_gap",
        broken: &[
            ("one more", |c| c.cycle.min_gap = ms(1_001)),
            ("max", |c| c.cycle.min_gap = ms(u64::MAX)),
        ],
        allowed: &[
            ("equal", |c| c.cycle.min_gap = ms(1_000)),
            ("both max", |c| {
                c.cycle.interval = ms(u64::MAX);
                c.cycle.min_gap = ms(u64::MAX);
            }),
        ],
    },
    Rule {
        id: "leader.ttl is above zero",
        field: "leader.ttl",
        broken: &[("zero", |c| c.leader.ttl = ms(0))],
        allowed: &[("max", |c| c.leader.ttl = ms(u64::MAX))],
    },
    Rule {
        id: "leader.keepalive_every is above zero",
        field: "leader.keepalive_every",
        broken: &[("zero", |c| c.leader.keepalive_every = ms(0))],
        allowed: &[("one", |c| c.leader.keepalive_every = ms(1))],
    },
    Rule {
        id: "leader.keepalive_every is less than leader.ttl / 2",
        field: "leader.keepalive_every",
        broken: &[
            ("exactly half", |c| c.leader.keepalive_every = ms(5_000)),
            ("above half", |c| c.leader.keepalive_every = ms(5_001)),
            ("the ttl", |c| c.leader.keepalive_every = ms(10_000)),
            ("max", |c| c.leader.keepalive_every = ms(u64::MAX)),
            ("half of an odd ttl, rounded down", |c| {
                c.leader.ttl = ms(10_001);
                c.leader.keepalive_every = ms(5_000);
            }),
            ("ttl too short for any keepalive: 1", |c| {
                c.leader.ttl = ms(1);
                c.leader.keepalive_every = ms(1);
            }),
            ("ttl too short for any keepalive: 2", |c| {
                c.leader.ttl = ms(2);
                c.leader.keepalive_every = ms(1);
            }),
            ("ttl too short for any keepalive: 3", |c| {
                c.leader.ttl = ms(3);
                c.leader.keepalive_every = ms(1);
            }),
            ("half of the longest ttl", |c| {
                c.leader.ttl = ms(u64::MAX);
                c.leader.keepalive_every = ms(u64::MAX / 2);
            }),
        ],
        allowed: &[
            ("one below half", |c| c.leader.keepalive_every = ms(4_999)),
            ("the shortest ttl there is", |c| {
                c.leader.ttl = ms(4);
                c.leader.keepalive_every = ms(1);
            }),
            ("one below half of the longest ttl", |c| {
                c.leader.ttl = ms(u64::MAX);
                c.leader.keepalive_every = ms(u64::MAX / 2 - 1);
            }),
        ],
    },
    Rule {
        id: "leader.reaper_every is above zero",
        field: "leader.reaper_every",
        broken: &[("zero", |c| c.leader.reaper_every = ms(0))],
        allowed: &[
            ("one", |c| c.leader.reaper_every = ms(1)),
            ("max", |c| c.leader.reaper_every = ms(u64::MAX)),
        ],
    },
    Rule {
        id: "policy.name is not empty",
        field: "policy.name",
        broken: &[("empty", |c| c.policy.name = String::new())],
        allowed: &[
            ("one character", |c| c.policy.name = "p".into()),
            ("version zero", |c| c.policy.version = 0),
            ("version max", |c| c.policy.version = u32::MAX),
        ],
    },
    Rule {
        id: "channels.signals_capacity is from 1 to the maximum",
        field: "channels.signals_capacity",
        broken: &[
            ("zero", |c| c.channels.signals_capacity = 0),
            ("one too many", |c| {
                c.channels.signals_capacity = MAX_CHANNEL_CAPACITY + 1;
            }),
            ("max", |c| c.channels.signals_capacity = usize::MAX),
        ],
        allowed: &[
            ("one", |c| c.channels.signals_capacity = 1),
            ("the maximum", |c| {
                c.channels.signals_capacity = MAX_CHANNEL_CAPACITY;
            }),
        ],
    },
    Rule {
        id: "channels.notices_capacity is from 1 to the maximum",
        field: "channels.notices_capacity",
        broken: &[
            ("zero", |c| c.channels.notices_capacity = 0),
            ("one too many", |c| {
                c.channels.notices_capacity = MAX_CHANNEL_CAPACITY + 1;
            }),
            ("max", |c| c.channels.notices_capacity = usize::MAX),
        ],
        allowed: &[
            ("one", |c| c.channels.notices_capacity = 1),
            ("the maximum", |c| {
                c.channels.notices_capacity = MAX_CHANNEL_CAPACITY;
            }),
        ],
    },
    Rule {
        id: "telemetry.level is a level",
        field: "telemetry.level",
        broken: &[
            ("empty", |c| c.telemetry.level = String::new()),
            ("unknown", |c| c.telemetry.level = "verbose".into()),
            ("a number", |c| c.telemetry.level = "3".into()),
            ("padded", |c| c.telemetry.level = " info".into()),
            ("a directive", |c| {
                c.telemetry.level = "topsched_engine=debug".into();
            }),
            ("two levels", |c| c.telemetry.level = "info,debug".into()),
            ("warning", |c| c.telemetry.level = "warning".into()),
        ],
        allowed: &[
            ("trace", |c| c.telemetry.level = "trace".into()),
            ("debug", |c| c.telemetry.level = "debug".into()),
            ("info", |c| c.telemetry.level = "info".into()),
            ("warn", |c| c.telemetry.level = "warn".into()),
            ("error", |c| c.telemetry.level = "error".into()),
            ("off", |c| c.telemetry.level = "off".into()),
            ("upper case", |c| c.telemetry.level = "DEBUG".into()),
            ("mixed case", |c| c.telemetry.level = "Warn".into()),
        ],
    },
    Rule {
        id: "telemetry.otel_endpoint is an http(s) URL",
        field: "telemetry.otel_endpoint",
        broken: &[
            ("empty", |c| c.telemetry.otel_endpoint = Some(String::new())),
            ("no scheme", |c| {
                c.telemetry.otel_endpoint = Some("collector:4317".into());
            }),
            ("another scheme", |c| {
                c.telemetry.otel_endpoint = Some("grpc://collector:4317".into());
            }),
            ("upper-case scheme", |c| {
                c.telemetry.otel_endpoint = Some("HTTP://collector:4317".into());
            }),
            ("scheme only", |c| {
                c.telemetry.otel_endpoint = Some("http://".into());
            }),
            ("no host", |c| {
                c.telemetry.otel_endpoint = Some("https:///v1/traces".into());
            }),
            ("a space", |c| {
                c.telemetry.otel_endpoint = Some("http://collector :4317".into());
            }),
            ("padded", |c| {
                c.telemetry.otel_endpoint = Some(" http://collector:4317".into());
            }),
            ("a newline", |c| {
                c.telemetry.otel_endpoint = Some("http://collector:4317\n".into());
            }),
        ],
        allowed: &[
            ("none", |c| c.telemetry.otel_endpoint = None),
            ("http", |c| {
                c.telemetry.otel_endpoint = Some("http://c".into());
            }),
            ("https with a path", |c| {
                c.telemetry.otel_endpoint = Some("https://otel.example:4317/v1/traces".into());
            }),
            ("an address", |c| {
                c.telemetry.otel_endpoint = Some("http://[::1]:4317".into());
            }),
        ],
    },
];

/// The fields validation may name: every field with a rule.
const VALIDATED_FIELDS: [&str; 13] = [
    "node_id",
    "store.path",
    "store.checkpoint_every",
    "cycle.interval",
    "cycle.min_gap",
    "leader.ttl",
    "leader.keepalive_every",
    "leader.reaper_every",
    "policy.name",
    "channels.signals_capacity",
    "channels.notices_capacity",
    "telemetry.level",
    "telemetry.otel_endpoint",
];

fn field_of(why: &str) -> &str {
    why.split_once(": ").map_or(why, |(field, _)| field)
}

#[test]
fn every_rule_refuses_what_breaks_it_and_names_its_field() {
    base().validate().unwrap();
    let mut refused = 0;
    for rule in RULES {
        assert!(!rule.broken.is_empty(), "{}: no breaking case", rule.id);
        for (case, mutate) in rule.broken {
            let mut config = base();
            mutate(&mut config);
            let why = config_error(config.validate());
            assert_eq!(
                field_of(&why),
                rule.field,
                "rule {:?}, case {case:?}: {why}",
                rule.id
            );
            // The message says something beyond the field's name.
            assert!(why.len() > rule.field.len() + 2, "{why}");
            // The same configuration cannot get in through a file.
            if let Ok(text) = config.to_toml_string() {
                let through_file = config_error(EngineConfig::from_toml_str(&text));
                assert_eq!(through_file, why, "rule {:?}, case {case:?}", rule.id);
            }
            refused += 1;
        }
    }
    println!(
        "validation: {} rules over {} fields, {refused} breaking cases refused",
        RULES.len(),
        VALIDATED_FIELDS.len()
    );
    assert!(refused >= 50, "only {refused} breaking cases");
}

#[test]
fn every_rule_allows_the_edge_of_what_it_allows() {
    let mut allowed = 0;
    for rule in RULES {
        assert!(!rule.allowed.is_empty(), "{}: no allowed case", rule.id);
        for (case, mutate) in rule.allowed {
            let mut config = base();
            mutate(&mut config);
            if let Err(error) = config.validate() {
                panic!("rule {:?}, case {case:?}: {error}", rule.id);
            }
            allowed += 1;
        }
    }
    println!("validation: {allowed} edge cases allowed");
    assert!(allowed >= 35, "only {allowed} edge cases");
}

#[test]
fn the_rules_cover_every_validated_field_and_no_other() {
    let covered: BTreeSet<&str> = RULES.iter().map(|rule| rule.field).collect();
    let expected: BTreeSet<&str> = VALIDATED_FIELDS.into_iter().collect();
    assert_eq!(covered, expected);
    let ids: BTreeSet<&str> = RULES.iter().map(|rule| rule.id).collect();
    assert_eq!(ids.len(), RULES.len(), "two rules share an id");
    assert_eq!(RULES.len(), 17);
}

#[test]
fn rules_of_the_redb_backend_do_not_apply_to_memory() {
    let mut config = EngineConfig::default();
    config.store = StoreBackend::Memory;
    config.validate().unwrap();
}

#[test]
fn fields_without_a_rule_take_any_value() {
    for retries in [0, 1, u32::MAX] {
        let mut config = base();
        config.cycle.max_conflict_retries = retries;
        config.validate().unwrap();
    }
    for grace in [0, 1, u64::MAX] {
        let mut config = base();
        config.shutdown_grace = ms(grace);
        config.validate().unwrap();
    }
    for format in [LogFormat::Pretty, LogFormat::Json] {
        let mut config = base();
        config.telemetry.format = format;
        config.validate().unwrap();
    }
}

#[test]
fn of_several_broken_rules_the_first_field_is_named() {
    // Break every rule at once, then mend them front to back: the
    // error must walk through the fields in their documented order.
    let mut config = base();
    for rule in RULES {
        (rule.broken[0].1)(&mut config);
    }
    // The last breaking case of the checkpoint rule mended the path.
    config.store = redb("", 0);
    let mut seen = Vec::new();
    for field in VALIDATED_FIELDS {
        let why = config_error(config.validate());
        seen.push(field_of(&why).to_string());
        assert_eq!(field_of(&why), field, "{why}");
        // Mend this field, leaving the later ones broken.
        let healthy = base();
        match field {
            "node_id" => config.node_id = healthy.node_id,
            "store.path" => {
                config.store = redb("/s", 0);
            }
            "store.checkpoint_every" => config.store = healthy.store,
            "cycle.interval" => config.cycle.interval = healthy.cycle.interval,
            "cycle.min_gap" => config.cycle.min_gap = healthy.cycle.min_gap,
            "leader.ttl" => config.leader.ttl = healthy.leader.ttl,
            "leader.keepalive_every" => {
                config.leader.keepalive_every = healthy.leader.keepalive_every;
            }
            "leader.reaper_every" => config.leader.reaper_every = healthy.leader.reaper_every,
            "policy.name" => config.policy.name = healthy.policy.name,
            "channels.signals_capacity" => {
                config.channels.signals_capacity = healthy.channels.signals_capacity;
            }
            "channels.notices_capacity" => {
                config.channels.notices_capacity = healthy.channels.notices_capacity;
            }
            "telemetry.level" => config.telemetry.level = healthy.telemetry.level,
            "telemetry.otel_endpoint" => {
                config.telemetry.otel_endpoint = healthy.telemetry.otel_endpoint;
            }
            other => panic!("no mending for {other}"),
        }
    }
    config.validate().unwrap();
    assert_eq!(seen, VALIDATED_FIELDS);
}

// ---------------------------------------------------------------------
// Validation, against an oracle
// ---------------------------------------------------------------------

/// What `validate` should say of `config`: the first field that breaks
/// a rule. Written from the rules, not from the code, and with other
/// arithmetic where there is any.
fn oracle(config: &EngineConfig) -> Option<&'static str> {
    let id = &config.node_id;
    let id_chars = id.chars().count();
    if !(1..=MAX_NODE_ID_LEN).contains(&id_chars)
        || id
            .chars()
            .any(|c| !matches!(c, 'a'..='z' | '0'..='9' | '-'))
    {
        return Some("node_id");
    }
    match &config.store {
        StoreBackend::Memory => {}
        StoreBackend::Redb { path, .. } if path.is_empty() => return Some("store.path"),
        StoreBackend::Redb {
            checkpoint_every, ..
        } if *checkpoint_every < 1 => return Some("store.checkpoint_every"),
        StoreBackend::Redb { .. } => {}
    }
    let interval = u128::from(config.cycle.interval.as_millis());
    let gap = u128::from(config.cycle.min_gap.as_millis());
    if interval < 1 {
        return Some("cycle.interval");
    }
    if gap < 1 || gap > interval {
        return Some("cycle.min_gap");
    }
    let ttl = u128::from(config.leader.ttl.as_millis());
    let keepalive = u128::from(config.leader.keepalive_every.as_millis());
    if ttl < 1 {
        return Some("leader.ttl");
    }
    // k < floor(ttl / 2), without dividing: 2 (k + 1) <= ttl.
    if keepalive < 1 || 2 * (keepalive + 1) > ttl {
        return Some("leader.keepalive_every");
    }
    if config.leader.reaper_every.as_millis() < 1 {
        return Some("leader.reaper_every");
    }
    if config.policy.name.is_empty() {
        return Some("policy.name");
    }
    if !(1..=MAX_CHANNEL_CAPACITY).contains(&config.channels.signals_capacity) {
        return Some("channels.signals_capacity");
    }
    if !(1..=MAX_CHANNEL_CAPACITY).contains(&config.channels.notices_capacity) {
        return Some("channels.notices_capacity");
    }
    if !matches!(
        config.telemetry.level.to_ascii_lowercase().as_str(),
        "trace" | "debug" | "info" | "warn" | "error" | "off"
    ) {
        return Some("telemetry.level");
    }
    if let Some(endpoint) = &config.telemetry.otel_endpoint {
        let rest = ["http://", "https://"]
            .iter()
            .find_map(|scheme| endpoint.strip_prefix(scheme));
        match rest {
            Some(rest)
                if !rest.is_empty()
                    && !rest.starts_with('/')
                    && !rest.chars().any(|c| c.is_whitespace() || c.is_control()) => {}
            _ => return Some("telemetry.otel_endpoint"),
        }
    }
    None
}

/// Mostly small numbers and edges, where the rules are.
fn millis() -> impl Strategy<Value = u64> {
    prop_oneof![
        3 => 0u64..12,
        3 => 1u64..20_000,
        1 => Just(u64::MAX),
        1 => Just(u64::MAX / 2),
        1 => any::<u64>(),
    ]
}

fn capacity() -> impl Strategy<Value = usize> {
    prop_oneof![
        1 => Just(0usize),
        20 => 1usize..10_000,
        1 => Just(MAX_CHANNEL_CAPACITY),
        1 => Just(MAX_CHANNEL_CAPACITY + 1),
        1 => any::<usize>(),
    ]
}

fn node_id() -> impl Strategy<Value = String> {
    prop_oneof![
        20 => "[a-z0-9-]{1,63}",
        1 => "[a-z0-9-]{64,70}",
        1 => Just(String::new()),
        1 => "[a-zA-Z0-9_. -]{1,20}",
        1 => any::<String>(),
    ]
}

fn store() -> impl Strategy<Value = StoreBackend> {
    prop_oneof![
        2 => Just(StoreBackend::Memory),
        5 => (prop_oneof![9 => "[a-z/.]{1,12}", 1 => Just(String::new())], prop_oneof![9 => 1u64..50_000, 1 => Just(0u64)]).prop_map(
            |(path, checkpoint_every)| StoreBackend::Redb {
                path,
                checkpoint_every
            }
        ),
    ]
}

fn level() -> impl Strategy<Value = String> {
    prop_oneof![
        20 => prop::sample::select(vec![
            "trace", "debug", "info", "warn", "error", "off", "INFO", "Debug"
        ])
        .prop_map(str::to_string),
        1 => "[a-z]{0,8}",
        1 => any::<String>(),
    ]
}

fn endpoint() -> impl Strategy<Value = Option<String>> {
    prop_oneof![
        3 => Just(None),
        12 => "https?://[a-z0-9.-]{1,20}(:[0-9]{1,5})?(/[a-z0-9/]{0,10})?".prop_map(Some),
        1 => "[a-z]{0,6}(://)?[a-z /]{0,10}".prop_map(Some),
        1 => any::<String>().prop_map(Some),
    ]
}

/// Timings that mostly hold together, so that whole configurations
/// are valid often enough to test the accepting side too.
fn timings() -> impl Strategy<Value = (CycleTiming, LeaderConfig)> {
    let coherent = (
        1u64..5_000,
        1u64..5_000,
        any::<u32>(),
        1u64..5_000,
        1u64..10,
        1u64..5_000,
    )
        .prop_map(|(gap, extra, retries, keepalive, slack, reaper)| {
            (
                CycleTiming {
                    interval: ms(gap + extra - 1),
                    min_gap: ms(gap),
                    max_conflict_retries: retries,
                },
                LeaderConfig {
                    // From one below the least valid TTL upwards.
                    ttl: ms(2 * keepalive + slack),
                    keepalive_every: ms(keepalive),
                    reaper_every: ms(reaper),
                },
            )
        });
    let wild = (
        millis(),
        millis(),
        any::<u32>(),
        millis(),
        millis(),
        millis(),
    )
        .prop_map(|(interval, gap, retries, ttl, keepalive, reaper)| {
            (
                CycleTiming {
                    interval: ms(interval),
                    min_gap: ms(gap),
                    max_conflict_retries: retries,
                },
                LeaderConfig {
                    ttl: ms(ttl),
                    keepalive_every: ms(keepalive),
                    reaper_every: ms(reaper),
                },
            )
        });
    prop_oneof![4 => coherent, 1 => wild]
}

fn any_config() -> impl Strategy<Value = EngineConfig> {
    (
        node_id(),
        store(),
        timings(),
        (
            prop_oneof![9 => "[a-z]{1,8}", 1 => Just(String::new())],
            any::<u32>(),
        ),
        (capacity(), capacity()),
        (
            prop_oneof![Just(LogFormat::Pretty), Just(LogFormat::Json)],
            level(),
            endpoint(),
        ),
        millis(),
    )
        .prop_map(
            |(node_id, store, (cycle, leader), policy, channels, telemetry, grace)| EngineConfig {
                node_id,
                store,
                cycle,
                leader,
                policy: PolicyRef {
                    name: policy.0,
                    version: policy.1,
                },
                channels: Channels {
                    signals_capacity: channels.0,
                    notices_capacity: channels.1,
                },
                telemetry: TelemetryConfig {
                    format: telemetry.0,
                    level: telemetry.1,
                    otel_endpoint: telemetry.2,
                },
                shutdown_grace: ms(grace),
            },
        )
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 4_000,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// `validate` accepts exactly what the rules allow, and names the
    /// first field that breaks one.
    #[test]
    fn validate_agrees_with_the_rules(config in any_config()) {
        let said = config.validate();
        match oracle(&config) {
            None => {
                prop_assert!(said.is_ok(), "refused a valid configuration: {:?}", said);
            }
            Some(field) => {
                let why = match said {
                    Err(EngineError::Config(why)) => why,
                    other => {
                        return Err(TestCaseError::fail(format!(
                            "{field} is invalid, but validate said {other:?}"
                        )))
                    }
                };
                prop_assert_eq!(field_of(&why), field, "{}", why);
            }
        }
    }

    /// What `validate` accepts is safe to run: the guarantees the rest
    /// of the engine leans on hold.
    #[test]
    fn an_accepted_configuration_is_safe(config in any_config()) {
        // About a third of the generated configurations are valid;
        // the others have nothing to show here.
        if config.validate().is_err() {
            return Ok(());
        }
        // Two keepalives fit in a TTL with time to spare, so one lost
        // keepalive does not cost the lease.
        let ttl = u128::from(config.leader.ttl.as_millis());
        let keepalive = u128::from(config.leader.keepalive_every.as_millis());
        prop_assert!(keepalive > 0 && 2 * keepalive < ttl);
        // No timer of period zero, which would spin or panic.
        prop_assert!(config.cycle.interval.as_millis() > 0);
        prop_assert!(config.cycle.min_gap.as_millis() > 0);
        prop_assert!(config.leader.reaper_every.as_millis() > 0);
        // The gap between cycles never starves the interval.
        prop_assert!(config.cycle.min_gap <= config.cycle.interval);
        // Channels can be built: tokio refuses a capacity of zero.
        for capacity in [config.channels.signals_capacity, config.channels.notices_capacity] {
            let (_tx, _rx) = tokio::sync::mpsc::channel::<()>(capacity);
        }
        // The node ID is a legal last segment of a store key.
        prop_assert!(config.node_id.is_ascii() && !config.node_id.contains('/'));
        // The store can be opened as configured.
        if let StoreBackend::Redb { path, checkpoint_every } = &config.store {
            prop_assert!(!path.is_empty() && *checkpoint_every >= 1);
        }
    }

    /// A valid configuration survives the trip through a file, and the
    /// file cannot smuggle in an invalid one.
    #[test]
    fn the_file_keeps_what_validate_decided(config in any_config()) {
        let text = config.to_toml_string().unwrap();
        match (config.validate(), EngineConfig::from_toml_str(&text)) {
            (Ok(()), Ok(read)) => prop_assert_eq!(read, config),
            (Err(why), Err(through_file)) => prop_assert_eq!(why, through_file),
            (said, read) => {
                return Err(TestCaseError::fail(format!(
                    "validate said {said:?}, the file gave {read:?}\n{text}"
                )))
            }
        }
    }

    /// Overrides are held to the same rules as the file.
    #[test]
    fn overrides_cannot_get_past_validation(
        config in any_config(),
        keepalive in millis(),
        ttl in millis(),
    ) {
        let mut overridden = config.clone();
        overridden
            .apply_env(env(&[
                ("LEADER__KEEPALIVE_EVERY", &keepalive.to_string()),
                ("LEADER__TTL", &ttl.to_string()),
            ]))
            .unwrap();
        prop_assert_eq!(overridden.leader.keepalive_every, ms(keepalive));
        prop_assert_eq!(overridden.leader.ttl, ms(ttl));
        let said = overridden.validate();
        prop_assert_eq!(said.is_ok(), oracle(&overridden).is_none(), "{:?}", said);
    }
}

/// The oracle test must have seen both sides often enough to mean
/// something. Runs it again rather than depend on the order of tests.
#[test]
fn the_property_test_sees_both_valid_and_invalid_configurations() {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let (mut accepted, mut refused) = (0, 0);
    let mut fields = BTreeSet::new();
    for _ in 0..4_000 {
        let config = any_config().new_tree(&mut runner).unwrap().current();
        match oracle(&config) {
            None => accepted += 1,
            Some(field) => {
                refused += 1;
                fields.insert(field);
            }
        }
    }
    println!(
        "validation oracle: {accepted} valid and {refused} invalid of 4000 generated, \
         first-broken field seen for {} of {} fields",
        fields.len(),
        VALIDATED_FIELDS.len()
    );
    assert!(accepted >= 400, "only {accepted} valid configurations");
    assert!(refused >= 400, "only {refused} invalid configurations");
    assert_eq!(
        fields,
        VALIDATED_FIELDS.into_iter().collect::<BTreeSet<_>>()
    );
}
