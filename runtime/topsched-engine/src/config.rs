//! The settings of an engine.
//!
//! An [`EngineConfig`] is read from a TOML file, changed by environment
//! variables and then checked:
//!
//! ```
//! use topsched_engine::config::{EngineConfig, StoreBackend};
//!
//! let mut config = EngineConfig::from_toml_str(
//!     r#"
//!     node_id = "scheduler-a"
//!
//!     [store]
//!     backend = "redb"
//!     path = "/var/lib/topsched/state.redb"
//!
//!     [leader]
//!     ttl = 15000
//!     "#,
//! )
//! .unwrap();
//! assert_eq!(config.cycle.interval.as_millis(), 1_000); // a default
//!
//! config
//!     .apply_env([("TOPSCHED_ENGINE_LEADER__KEEPALIVE_EVERY".to_string(), "5000".to_string())])
//!     .unwrap();
//! config.validate().unwrap();
//! assert!(matches!(config.store, StoreBackend::Redb { .. }));
//! ```
//!
//! # File
//!
//! Every field has a default, so an empty file is a valid configuration.
//! A field the engine does not know is an error, not a field ignored:
//! a misspelt setting must not silently leave the default in force.
//! Durations are whole milliseconds.
//!
//! # Environment overrides
//!
//! A variable named [`ENV_PREFIX`] followed by the path of a field, in
//! upper case, with `__` between a section and its field, replaces that
//! field:
//!
//! | Variable | Field |
//! | --- | --- |
//! | `TOPSCHED_ENGINE_NODE_ID` | `node_id` |
//! | `TOPSCHED_ENGINE_STORE__BACKEND` | `store.backend`: `memory` or `redb` |
//! | `TOPSCHED_ENGINE_STORE__PATH` | `store.path` |
//! | `TOPSCHED_ENGINE_STORE__CHECKPOINT_EVERY` | `store.checkpoint_every` |
//! | `TOPSCHED_ENGINE_CYCLE__INTERVAL` | `cycle.interval` |
//! | `TOPSCHED_ENGINE_CYCLE__MIN_GAP` | `cycle.min_gap` |
//! | `TOPSCHED_ENGINE_CYCLE__MAX_CONFLICT_RETRIES` | `cycle.max_conflict_retries` |
//! | `TOPSCHED_ENGINE_LEADER__TTL` | `leader.ttl` |
//! | `TOPSCHED_ENGINE_LEADER__KEEPALIVE_EVERY` | `leader.keepalive_every` |
//! | `TOPSCHED_ENGINE_LEADER__REAPER_EVERY` | `leader.reaper_every` |
//! | `TOPSCHED_ENGINE_POLICY__NAME` | `policy.name` |
//! | `TOPSCHED_ENGINE_POLICY__VERSION` | `policy.version` |
//! | `TOPSCHED_ENGINE_CHANNELS__SIGNALS_CAPACITY` | `channels.signals_capacity` |
//! | `TOPSCHED_ENGINE_CHANNELS__NOTICES_CAPACITY` | `channels.notices_capacity` |
//! | `TOPSCHED_ENGINE_TELEMETRY__FORMAT` | `telemetry.format`: `pretty` or `json` |
//! | `TOPSCHED_ENGINE_TELEMETRY__LEVEL` | `telemetry.level` |
//! | `TOPSCHED_ENGINE_TELEMETRY__OTEL_ENDPOINT` | `telemetry.otel_endpoint`; empty for none |
//! | `TOPSCHED_ENGINE_SHUTDOWN_GRACE` | `shutdown_grace` |
//!
//! Variables without the prefix are not looked at. A variable with the
//! prefix that names no field, or whose value does not parse, is an
//! error, for the same reason an unknown field of the file is. Either
//! all overrides apply or none does.
//!
//! # Validation
//!
//! [`EngineConfig::validate`] holds a configuration to these rules, and
//! names the field that breaks one:
//!
//! | Field | Rule |
//! | --- | --- |
//! | `node_id` | 1 to 63 characters of `a`-`z`, `0`-`9` and `-`. |
//! | `store.path` | Not empty. |
//! | `store.checkpoint_every` | At least 1. |
//! | `cycle.interval` | Above zero. |
//! | `cycle.min_gap` | Above zero and at most `cycle.interval`. |
//! | `leader.ttl` | Above zero. |
//! | `leader.keepalive_every` | Above zero and less than `leader.ttl / 2`, in whole milliseconds. |
//! | `leader.reaper_every` | Above zero. |
//! | `policy.name` | Not empty. |
//! | `channels.signals_capacity`, `channels.notices_capacity` | 1 to [`MAX_CHANNEL_CAPACITY`]. |
//! | `telemetry.level` | `trace`, `debug`, `info`, `warn`, `error` or `off`, in any case. |
//! | `telemetry.otel_endpoint` | If set, starts with `http://` or `https://` and names a host. |
//!
//! The fields are public. [`EngineConfig::from_toml_str`] and
//! [`EngineConfig::load`] only return checked configurations; one built
//! or changed by hand should be checked with `validate` before use.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use topsched_core::prelude::DurationMs;

use crate::{EngineError, Result};

/// What the name of every environment override starts with.
pub const ENV_PREFIX: &str = "TOPSCHED_ENGINE_";

/// The longest a node ID may be, in characters.
pub const MAX_NODE_ID_LEN: usize = 63;

/// The most messages a channel of the engine may be set to hold.
pub const MAX_CHANNEL_CAPACITY: usize = 1 << 20;

/// The levels `telemetry.level` may name.
pub const LOG_LEVELS: [&str; 6] = ["trace", "debug", "info", "warn", "error", "off"];

/// The settings of an engine. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// The name of this engine among those competing to lead. Default
    /// `node-0`.
    pub node_id: String,
    /// Where the cluster state is kept.
    pub store: StoreBackend,
    /// When cycles run.
    pub cycle: CycleTiming,
    /// The timing of the leader lease.
    pub leader: LeaderConfig,
    /// The policy cycles run under.
    pub policy: PolicyRef,
    /// The sizes of the engine's channels.
    pub channels: Channels,
    /// Logs and traces.
    pub telemetry: TelemetryConfig,
    /// How long the engine's tasks get to stop before they are
    /// aborted. Zero aborts them at once. Default 10 s.
    pub shutdown_grace: DurationMs,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            node_id: "node-0".into(),
            store: StoreBackend::default(),
            cycle: CycleTiming::default(),
            leader: LeaderConfig::default(),
            policy: PolicyRef::default(),
            channels: Channels::default(),
            telemetry: TelemetryConfig::default(),
            shutdown_grace: DurationMs::from_millis(10_000),
        }
    }
}

/// Where the cluster state is kept. In a file, the `backend` field says
/// which.
///
/// A field of the redb backend beside `backend = "memory"` is an error:
/// a path that is given and not used would leave whoever wrote it
/// believing the state is kept.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case", try_from = "RawStore")]
pub enum StoreBackend {
    /// In memory: lost when the process ends. The default.
    #[default]
    Memory,
    /// In a redb database file.
    Redb {
        /// The database file.
        path: String,
        /// How many log records the store keeps before it writes a
        /// snapshot. Default 10 000.
        checkpoint_every: u64,
    },
}

/// The `[store]` table as written, before the fields are held against
/// the backend. Serde's own tagged enums ignore what a unit variant
/// does not use.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStore {
    backend: RawBackend,
    path: Option<String>,
    checkpoint_every: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawBackend {
    Memory,
    Redb,
}

impl TryFrom<RawStore> for StoreBackend {
    type Error = String;

    fn try_from(raw: RawStore) -> core::result::Result<Self, String> {
        match raw.backend {
            RawBackend::Memory => {
                let unused = if raw.path.is_some() {
                    "path"
                } else if raw.checkpoint_every.is_some() {
                    "checkpoint_every"
                } else {
                    return Ok(Self::Memory);
                };
                Err(format!(
                    "`{unused}` only applies to the redb backend, and `backend` is `memory`"
                ))
            }
            RawBackend::Redb => Ok(Self::Redb {
                path: raw.path.ok_or("missing field `path`")?,
                checkpoint_every: raw.checkpoint_every.unwrap_or(DEFAULT_CHECKPOINT_EVERY),
            }),
        }
    }
}

/// The default of `store.checkpoint_every`.
pub const DEFAULT_CHECKPOINT_EVERY: u64 = 10_000;

/// When cycles run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CycleTiming {
    /// The longest the engine goes without a cycle. Default 1 s.
    pub interval: DurationMs,
    /// The shortest time between the starts of two cycles, however many
    /// triggers arrive. Default 50 ms.
    pub min_gap: DurationMs,
    /// How often the commit of a unit is tried again after it lost to a
    /// concurrent write. Default 3.
    pub max_conflict_retries: u32,
}

impl Default for CycleTiming {
    fn default() -> Self {
        Self {
            interval: DurationMs::from_millis(1_000),
            min_gap: DurationMs::from_millis(50),
            max_conflict_retries: 3,
        }
    }
}

/// The timing of the leader lease.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LeaderConfig {
    /// How long the lease lasts without a keepalive. Default 10 s.
    pub ttl: DurationMs,
    /// How often the leader renews its lease. Less than half the TTL,
    /// so that one lost keepalive does not cost the lease. Default 3 s.
    pub keepalive_every: DurationMs,
    /// How often expired leases are looked for. Default 1 s.
    pub reaper_every: DurationMs,
}

impl Default for LeaderConfig {
    fn default() -> Self {
        Self {
            ttl: DurationMs::from_millis(10_000),
            keepalive_every: DurationMs::from_millis(3_000),
            reaper_every: DurationMs::from_millis(1_000),
        }
    }
}

/// The policy cycles run under, by name and version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PolicyRef {
    /// The policy's name. Default `default`.
    pub name: String,
    /// The policy's version. Default 1.
    pub version: u32,
}

impl Default for PolicyRef {
    fn default() -> Self {
        Self {
            name: "default".into(),
            version: 1,
        }
    }
}

/// The sizes of the engine's channels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Channels {
    /// How many signals may wait for the next cycle. Default 4 096.
    pub signals_capacity: usize,
    /// How many notices may wait to be sent. Default 4 096.
    pub notices_capacity: usize,
}

impl Default for Channels {
    fn default() -> Self {
        Self {
            signals_capacity: 4_096,
            notices_capacity: 4_096,
        }
    }
}

/// Logs and traces.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TelemetryConfig {
    /// How log lines are written. Default pretty.
    pub format: LogFormat,
    /// The least severe level that is logged. Default `info`.
    pub level: String,
    /// The OTLP collector spans are sent to; none by default.
    pub otel_endpoint: Option<String>,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            format: LogFormat::default(),
            level: "info".into(),
            otel_endpoint: None,
        }
    }
}

/// How log lines are written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogFormat {
    /// For people: several lines per event, in colour on a terminal.
    #[default]
    Pretty,
    /// For machines: one JSON object per line.
    Json,
}

fn invalid(field: &str, reason: impl core::fmt::Display) -> EngineError {
    EngineError::Config(format!("{field}: {reason}"))
}

impl EngineConfig {
    /// Reads a configuration from TOML and checks it.
    ///
    /// # Errors
    ///
    /// [`EngineError::Config`] if the text is not TOML, has a field the
    /// engine does not know or a value of the wrong type, or breaks a
    /// rule of [`validate`](Self::validate).
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let config = Self::parse(text)?;
        config.validate()?;
        Ok(config)
    }

    /// Reads the configuration file at `path`, applies the overrides in
    /// the environment of the process and checks the result.
    ///
    /// The file alone need not be valid: the check comes after the
    /// overrides. Variables whose name or value is not Unicode are not
    /// looked at.
    ///
    /// # Errors
    ///
    /// [`EngineError::Config`] if the file cannot be read, and as
    /// [`from_toml_str`](Self::from_toml_str) and
    /// [`apply_env`](Self::apply_env) do.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let vars = std::env::vars_os().filter_map(|(name, value)| {
            Some((name.into_string().ok()?, value.into_string().ok()?))
        });
        Self::load_with_env(path, vars)
    }

    /// [`load`](Self::load), with `vars` in the place of the
    /// environment of the process.
    ///
    /// # Errors
    ///
    /// As [`load`](Self::load).
    pub fn load_with_env(
        path: impl AsRef<Path>,
        vars: impl IntoIterator<Item = (String, String)>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|error| EngineError::Config(format!("{}: {error}", path.display())))?;
        let mut config = Self::parse(&text).map_err(|error| match error {
            EngineError::Config(why) => EngineError::Config(format!("{}: {why}", path.display())),
            other => other,
        })?;
        config.apply_env(vars)?;
        config.validate()?;
        Ok(config)
    }

    fn parse(text: &str) -> Result<Self> {
        toml::from_str(text).map_err(|error| EngineError::Config(error.to_string()))
    }

    /// Applies the environment overrides among `vars`, which are pairs
    /// of a variable's name and its value. See the
    /// [module documentation](self#environment-overrides) for the names.
    ///
    /// Of two variables with one name the later wins. The result is not
    /// checked: call [`validate`](Self::validate) afterwards.
    ///
    /// # Errors
    ///
    /// [`EngineError::Config`] naming the variable, if one with the
    /// prefix names no field, its value does not parse, or it sets a
    /// field of the redb backend while the backend is not redb. The
    /// configuration is then unchanged.
    pub fn apply_env(&mut self, vars: impl IntoIterator<Item = (String, String)>) -> Result<()> {
        // Sorted, so that the outcome does not depend on the order the
        // environment happens to list its variables in.
        let overrides: BTreeMap<String, String> = vars
            .into_iter()
            .filter(|(name, _)| name.starts_with(ENV_PREFIX))
            .collect();
        if overrides.is_empty() {
            return Ok(());
        }
        let mut next = self.clone();

        // The backend first: the other store fields depend on it.
        let backend_var = format!("{ENV_PREFIX}STORE__BACKEND");
        if let Some(value) = overrides.get(&backend_var) {
            match (value.as_str(), &next.store) {
                ("memory", _) => next.store = StoreBackend::Memory,
                ("redb", StoreBackend::Redb { .. }) => {}
                ("redb", StoreBackend::Memory) => {
                    next.store = StoreBackend::Redb {
                        path: String::new(),
                        checkpoint_every: DEFAULT_CHECKPOINT_EVERY,
                    };
                }
                _ => {
                    return Err(invalid(
                        &backend_var,
                        format_args!("expected `memory` or `redb`, got {value:?}"),
                    ))
                }
            }
        }

        for (name, value) in &overrides {
            let bad =
                |expected: &str| invalid(name, format_args!("expected {expected}, got {value:?}"));
            let millis = || {
                value
                    .parse::<u64>()
                    .map(DurationMs::from_millis)
                    .map_err(|_| bad("a whole number of milliseconds"))
            };
            let not_redb = || {
                invalid(
                    name,
                    "only applies to the redb backend, and store.backend is memory",
                )
            };
            match &name[ENV_PREFIX.len()..] {
                "NODE_ID" => next.node_id = value.clone(),
                "STORE__BACKEND" => {}
                "STORE__PATH" => match &mut next.store {
                    StoreBackend::Redb { path, .. } => *path = value.clone(),
                    StoreBackend::Memory => return Err(not_redb()),
                },
                "STORE__CHECKPOINT_EVERY" => match &mut next.store {
                    StoreBackend::Redb {
                        checkpoint_every, ..
                    } => {
                        *checkpoint_every = value.parse().map_err(|_| bad("a whole number"))?;
                    }
                    StoreBackend::Memory => return Err(not_redb()),
                },
                "CYCLE__INTERVAL" => next.cycle.interval = millis()?,
                "CYCLE__MIN_GAP" => next.cycle.min_gap = millis()?,
                "CYCLE__MAX_CONFLICT_RETRIES" => {
                    next.cycle.max_conflict_retries =
                        value.parse().map_err(|_| bad("a whole number"))?;
                }
                "LEADER__TTL" => next.leader.ttl = millis()?,
                "LEADER__KEEPALIVE_EVERY" => next.leader.keepalive_every = millis()?,
                "LEADER__REAPER_EVERY" => next.leader.reaper_every = millis()?,
                "POLICY__NAME" => next.policy.name = value.clone(),
                "POLICY__VERSION" => {
                    next.policy.version = value.parse().map_err(|_| bad("a whole number"))?;
                }
                "CHANNELS__SIGNALS_CAPACITY" => {
                    next.channels.signals_capacity =
                        value.parse().map_err(|_| bad("a whole number"))?;
                }
                "CHANNELS__NOTICES_CAPACITY" => {
                    next.channels.notices_capacity =
                        value.parse().map_err(|_| bad("a whole number"))?;
                }
                "TELEMETRY__FORMAT" => {
                    next.telemetry.format = match value.as_str() {
                        "pretty" => LogFormat::Pretty,
                        "json" => LogFormat::Json,
                        _ => return Err(bad("`pretty` or `json`")),
                    };
                }
                "TELEMETRY__LEVEL" => next.telemetry.level = value.clone(),
                "TELEMETRY__OTEL_ENDPOINT" => {
                    next.telemetry.otel_endpoint = (!value.is_empty()).then(|| value.clone());
                }
                "SHUTDOWN_GRACE" => next.shutdown_grace = millis()?,
                _ => return Err(invalid(name, "names no field of the engine configuration")),
            }
        }
        *self = next;
        Ok(())
    }

    /// Checks every rule of the
    /// [module documentation](self#validation).
    ///
    /// # Errors
    ///
    /// [`EngineError::Config`] that starts with the path of the first
    /// field that breaks a rule, such as `leader.keepalive_every`.
    pub fn validate(&self) -> Result<()> {
        let above_zero = |field: &str, value: DurationMs| {
            if value == DurationMs::ZERO {
                Err(invalid(field, "must be above zero"))
            } else {
                Ok(())
            }
        };

        if self.node_id.is_empty() {
            return Err(invalid("node_id", "must not be empty"));
        }
        // Every allowed character is one byte, so bytes count
        // characters whenever the next check passes; counting
        // characters keeps the message true when it would not.
        let node_id_len = self.node_id.chars().count();
        if node_id_len > MAX_NODE_ID_LEN {
            return Err(invalid(
                "node_id",
                format_args!("must be at most {MAX_NODE_ID_LEN} characters long, is {node_id_len}"),
            ));
        }
        if !self
            .node_id
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(invalid(
                "node_id",
                "must contain only lowercase letters, digits and '-'",
            ));
        }

        if let StoreBackend::Redb {
            path,
            checkpoint_every,
        } = &self.store
        {
            if path.is_empty() {
                return Err(invalid("store.path", "must not be empty"));
            }
            if *checkpoint_every == 0 {
                return Err(invalid("store.checkpoint_every", "must be at least 1"));
            }
        }

        above_zero("cycle.interval", self.cycle.interval)?;
        above_zero("cycle.min_gap", self.cycle.min_gap)?;
        if self.cycle.min_gap > self.cycle.interval {
            return Err(invalid(
                "cycle.min_gap",
                format_args!(
                    "must be at most cycle.interval ({} ms), is {} ms",
                    self.cycle.interval.as_millis(),
                    self.cycle.min_gap.as_millis()
                ),
            ));
        }

        above_zero("leader.ttl", self.leader.ttl)?;
        above_zero("leader.keepalive_every", self.leader.keepalive_every)?;
        let half_ttl = self.leader.ttl.as_millis() / 2;
        if self.leader.keepalive_every.as_millis() >= half_ttl {
            return Err(invalid(
                "leader.keepalive_every",
                format_args!(
                    "must be less than leader.ttl / 2 ({half_ttl} ms), is {} ms",
                    self.leader.keepalive_every.as_millis()
                ),
            ));
        }
        above_zero("leader.reaper_every", self.leader.reaper_every)?;

        if self.policy.name.is_empty() {
            return Err(invalid("policy.name", "must not be empty"));
        }

        for (field, capacity) in [
            ("channels.signals_capacity", self.channels.signals_capacity),
            ("channels.notices_capacity", self.channels.notices_capacity),
        ] {
            if capacity == 0 || capacity > MAX_CHANNEL_CAPACITY {
                return Err(invalid(
                    field,
                    format_args!("must be from 1 to {MAX_CHANNEL_CAPACITY}, is {capacity}"),
                ));
            }
        }

        if !LOG_LEVELS
            .iter()
            .any(|level| level.eq_ignore_ascii_case(&self.telemetry.level))
        {
            return Err(invalid(
                "telemetry.level",
                format_args!(
                    "must be one of trace, debug, info, warn, error and off, is {:?}",
                    self.telemetry.level
                ),
            ));
        }
        if let Some(endpoint) = &self.telemetry.otel_endpoint {
            let host = endpoint
                .strip_prefix("http://")
                .or_else(|| endpoint.strip_prefix("https://"));
            let names_host = host.is_some_and(|rest| {
                !rest.is_empty()
                    && !rest.starts_with('/')
                    && !rest.contains(|c: char| c.is_whitespace() || c.is_control())
            });
            if !names_host {
                return Err(invalid(
                    "telemetry.otel_endpoint",
                    format_args!("must be an http:// or https:// URL, is {endpoint:?}"),
                ));
            }
        }
        Ok(())
    }

    /// Writes the configuration as TOML that
    /// [`from_toml_str`](Self::from_toml_str) reads back to the same
    /// value. Every field is written, defaults too, except an absent
    /// `telemetry.otel_endpoint`.
    ///
    /// # Errors
    ///
    /// [`EngineError::Config`] if the configuration cannot be written as
    /// TOML. No value of the fields as they are now is known to cause
    /// that.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string(self).map_err(|error| EngineError::Config(error.to_string()))
    }
}
