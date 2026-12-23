//! What a run is: the scenario file.
//!
//! A [`Scenario`] says everything a run follows from: the cluster, who
//! uses it, the policy, the work already on it, the workloads that
//! arrive, how jobs and node agents behave, the faults, how often the
//! engine wakes and the metrics are sampled, what is checked and when
//! the run stops. It is written in YAML, or in JSON, which is read the
//! same way:
//!
//! ```yaml
//! name: hgx-small
//! seed: 42
//! horizon_ms: 3600000
//! cluster: { preset: hgx-su }
//! workloads:
//!   synthetic:
//!     dist: { training_bp: 10000 }
//!     arrivals: { poisson: { mean_gap_ms: 30000 } }
//! faults:
//!   model: { rate_per_million_gpu_hours: 200 }
//! ```
//!
//! Every field but `name`, `seed`, `horizon_ms`, `cluster` and
//! `workloads` has a default, written beside it below; a field that is
//! not one of the scenario's is refused, at every level, so that a
//! misspelt knob is an error and not a default in disguise.
//!
//! # Reading and checking
//!
//! [`Scenario::from_yaml_str`] and [`Scenario::from_json_str`] read a
//! scenario from text; [`Scenario::load`] from a file, whose directory
//! the scenario's own file paths — a topology, a policy, a trace, a
//! fault plan — are taken relative to. All three
//! [validate](Scenario::validate) what they read, and every error names
//! the field at fault by its dotted path, as `topsched-proto`'s
//! conversion errors do:
//!
//! ```text
//! scenario workloads.synthetic.dist.queue_mix[2]: there is no queue "reserch-batch" in the tenancy
//! ```
//!
//! # The fingerprint
//!
//! [`Scenario::fingerprint`] is the FNV-1a hash of the canonical JSON
//! of the scenario as it is resolved: every default filled in, the
//! policy read and its overrides applied, and for a scenario loaded
//! from a file, the contents of the files it names. Two scenarios that
//! say the same — however their files are laid out, commented or
//! ordered — have one fingerprint; a change to any field changes it.
//! Reports and replays carry it, and a replay refuses a scenario whose
//! fingerprint is not the one it was recorded with.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use topsched_core::cycle::PolicyConfig;
use topsched_core::model::gpu::GpuModel;
use topsched_core::model::tenancy::{PriorityClass, Project, Queue, Tenant};
use topsched_core::model::workload::Workload;
use topsched_core::topology::generators::GeneratorSpec;
use topsched_core::topology::TopologySpec;
use topsched_runtime::testing::{AgentBehaviour, ClusterPreset, DelayRange, TenancyPreset};
use topsched_testkit::gen::{FaultModel, FaultPlan, LogUniform, OccupancyPattern, WorkloadDist};
use topsched_testkit::invariants::canonical_json;
use topsched_testkit::Seed;

pub use crate::workload::arrivals::ArrivalPattern;
pub use crate::workload::jobs::JobModelConfig;
pub use crate::workload::traces::TraceFormat;
use crate::{Result, SimError};

/// The most of the cluster background jobs may hold, in basis points.
pub const MAX_BACKGROUND_BP: u32 = 9_000;

/// All of something, in basis points.
pub const FULL_BP: u32 = 10_000;

// ---------------------------------------------------------------------
// The scenario
// ---------------------------------------------------------------------

/// A run, as a scenario file describes it. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    /// What the scenario is called: in reports, and in the names of
    /// the files a run leaves.
    pub name: String,
    /// What it is for. Default empty.
    #[serde(default)]
    pub description: String,
    /// What everything random in the run follows from.
    pub seed: Seed,
    /// How long the run lasts, in milliseconds of virtual time. Above
    /// zero.
    pub horizon_ms: u64,
    /// The cluster.
    pub cluster: ClusterSource,
    /// Who uses it. Default the standard preset.
    #[serde(default)]
    pub tenancy: TenancySource,
    /// The policy the scheduler runs. Default the core's default.
    #[serde(default)]
    pub policy: PolicySource,
    /// Fields of the policy set over what [`policy`](Self::policy)
    /// says: a mapping of the policy's own fields, nested as it nests
    /// them, such as `{ preemption_enabled: false, admission: {
    /// reservation_slip_tolerance: 60000 } }`. Default none.
    #[serde(default)]
    pub policy_overrides: Option<serde_json::Map<String, Value>>,
    /// Work that is on the cluster when the run begins. Default none.
    #[serde(default)]
    pub background: Option<Background>,
    /// The workloads that arrive.
    pub workloads: WorkloadSource,
    /// How jobs behave once they run.
    #[serde(default)]
    pub jobs: JobModelConfig,
    /// The faults. Default none.
    #[serde(default)]
    pub faults: FaultSource,
    /// How the node agents behave.
    #[serde(default)]
    pub agents: AgentModel,
    /// How often the scheduler runs a cycle.
    #[serde(default)]
    pub engine: EngineSim,
    /// How often the metrics are sampled.
    #[serde(default)]
    pub metrics: MetricsConfig,
    /// What is checked, and when.
    #[serde(default)]
    pub invariants: InvariantConfig,
    /// When the run stops.
    #[serde(default)]
    pub stop: StopConfig,
    /// The directory of the file the scenario was loaded from.
    #[serde(skip)]
    base_dir: Option<PathBuf>,
    /// The file the scenario was loaded from, as it was named.
    #[serde(skip)]
    source: Option<PathBuf>,
    /// The FNV-1a hashes of the files the scenario names, by the path
    /// of the field that names them: read when it was loaded.
    #[serde(skip)]
    digests: BTreeMap<String, u64>,
}

/// Where the cluster comes from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ClusterSource {
    /// One of the runtime's presets, by name: `{ preset: nvl72-two }`.
    Preset(ClusterPreset),
    /// A cluster the core's generators make: `{ generator: { kind:
    /// hgx_superpod, num_sus: 4 } }`.
    Generator(GeneratorSpec),
    /// A topology specification in a YAML or JSON file, relative to
    /// the scenario's file: `{ file: clusters/lab.yaml }`.
    File(PathBuf),
    /// A topology specification written out in the scenario itself:
    /// `{ inline: { kind: generated, generator: { ... } } }`. What a
    /// file becomes when a scenario is [resolved](Scenario::resolved).
    Inline(TopologySpec),
}

/// Who uses the cluster.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TenancySource {
    /// One of the runtime's presets, by name: `{ preset: standard }`.
    /// Its queues' quotas are worked out for the cluster's GPUs.
    Preset(TenancyPreset),
    /// Tenants, projects, queues and priority classes written out.
    Explicit {
        /// The tenants.
        tenants: Vec<Tenant>,
        /// Their projects.
        projects: Vec<Project>,
        /// The queues, with their quotas.
        queues: Vec<Queue>,
        /// The priority classes.
        classes: Vec<PriorityClass>,
    },
}

impl Default for TenancySource {
    fn default() -> Self {
        Self::Preset(TenancyPreset::Standard)
    }
}

/// Where the policy comes from.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PolicySource {
    /// The core's default policy: `default`.
    #[default]
    Default,
    /// A policy written in TOML, in the scenario: `{ toml: "..." }`.
    Toml(String),
    /// A policy in a TOML file, relative to the scenario's file:
    /// `{ file: policies/strict.toml }`.
    File(PathBuf),
    /// A policy written out in the scenario itself, every field of it:
    /// `{ inline: { ... } }`. What a policy becomes when a scenario is
    /// [resolved](Scenario::resolved).
    Inline(Box<PolicyConfig>),
}

/// Work on the cluster when the run begins: background jobs that hold
/// GPUs and run for a while, laid out by the testkit's
/// [`occupancy`](topsched_testkit::gen::occupancy) generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Background {
    /// The share of the cluster held, in basis points: at most
    /// [`MAX_BACKGROUND_BP`].
    pub target_bp: u32,
    /// How the jobs lie on the cluster. Default `uniform`.
    #[serde(default = "uniform")]
    pub pattern: OccupancyPattern,
    /// How long each runs from the start. Default an hour to a day.
    #[serde(default = "background_runtime")]
    pub runtime: LogUniform,
}

fn uniform() -> OccupancyPattern {
    OccupancyPattern::Uniform
}

fn background_runtime() -> LogUniform {
    LogUniform::new(60 * 60 * 1_000, 24 * 60 * 60 * 1_000)
}

/// The workloads that arrive in a run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkloadSource {
    /// Workloads drawn from a distribution, arriving as a pattern says.
    Synthetic {
        /// What is drawn. Default the testkit's default mix.
        #[serde(default)]
        dist: WorkloadDist,
        /// When they arrive: drawn from the scenario's seed, in its
        /// `arrivals` stream.
        arrivals: ArrivalPattern,
        /// How many, at most. Default as many as arrive before the
        /// horizon.
        #[serde(default)]
        count: Option<u32>,
    },
    /// Workloads read from a trace file, relative to the scenario's
    /// file.
    Trace {
        /// The file.
        path: PathBuf,
        /// How it is written: `native_jsonl`, or `{ csv: { ... } }`
        /// with a mapping of the file's columns.
        format: TraceFormat,
        /// How fast the trace's clock runs, in basis points of the
        /// speed it was recorded at: at 20 000 the workloads arrive
        /// twice as close together. Default 10 000; above zero.
        #[serde(default = "real_speed")]
        time_scale_bp: u32,
        /// How many workloads of it to take, at most. Default all.
        #[serde(default)]
        limit: Option<u32>,
    },
    /// Workloads written out, each with its time of arrival.
    Explicit(Vec<TimedWorkload>),
    /// One of the testkit's adversarial sets, made for the cluster and
    /// the tenancy: see [`AdversarialSet`].
    Adversarial {
        /// Which.
        set: AdversarialSet,
        /// When its first workload arrives, in milliseconds. Default 0.
        #[serde(default)]
        at_ms: u64,
    },
}

fn real_speed() -> u32 {
    FULL_BP
}

/// A workload, and when it arrives.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimedWorkload {
    /// When, in milliseconds from the start. At most the horizon, if
    /// the run stops there.
    pub at_ms: u64,
    /// The workload.
    pub workload: Workload,
}

/// The testkit's sets made to trip a scheduler up, each made for the
/// cluster and the tenancy of the scenario.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum AdversarialSet {
    /// A single-GPU job in every NVLink domain, then a gang that needs
    /// half of them whole: [`fragmentation_trap`](topsched_testkit::gen::fragmentation_trap).
    FragmentationTrap,
    /// A gang of half the cluster, and a stream of small jobs of a
    /// higher class: [`starvation_trap`](topsched_testkit::gen::starvation_trap).
    StarvationTrap {
        /// How many small jobs, one every 30 seconds. Above zero.
        small: u32,
    },
    /// Every queue asks for its whole limit at once:
    /// [`quota_storm`](topsched_testkit::gen::quota_storm).
    QuotaStorm,
}

/// The faults of a run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum FaultSource {
    /// None: `none`.
    #[default]
    None,
    /// Drawn from a model over the horizon, from the scenario's seed
    /// in its `faults` stream: `{ model: { ... } }`.
    Model(FaultModel),
    /// A fault plan in a YAML or JSON file, relative to the scenario's
    /// file: `{ plan: faults/rack-loss.yaml }`.
    Plan(PathBuf),
    /// A fault plan written out in the scenario itself: `{ inline: {
    /// events: [...] } }`, in the order of time. What a plan in a file
    /// becomes when a scenario is [resolved](Scenario::resolved).
    Inline(FaultPlan),
}

/// How the node agents behave.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgentModel {
    /// How long each step takes them and how often the fabric fails.
    /// Default the runtime's default. Its seed is replaced by one
    /// drawn from the scenario's.
    pub behaviour: AgentBehaviour,
    /// Whether binding a job fails on hardware that is down. Default
    /// true.
    pub bind_fails_on_down_hardware: bool,
}

impl Default for AgentModel {
    fn default() -> Self {
        Self {
            behaviour: AgentBehaviour::default(),
            bind_fails_on_down_hardware: true,
        }
    }
}

/// How often the scheduler runs a cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineSim {
    /// The longest time between two cycles, in milliseconds. Default
    /// 10 000; above zero.
    pub cycle_interval_ms: u64,
    /// The shortest time between two cycles, however much happens, in
    /// milliseconds. Default 1 000; at most the interval.
    pub min_gap_ms: u64,
}

impl Default for EngineSim {
    fn default() -> Self {
        Self {
            cycle_interval_ms: 10_000,
            min_gap_ms: 1_000,
        }
    }
}

/// How often the metrics are sampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MetricsConfig {
    /// The time between two samples, in milliseconds. Default 60 000;
    /// above zero and at most the horizon.
    pub sample_every_ms: u64,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            sample_every_ms: 60_000,
        }
    }
}

/// What is checked during a run, and when. The testkit's standard
/// sets of invariants are what is checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InvariantConfig {
    /// The state is checked every so many events; 0 for never.
    /// Default 1 000.
    pub state_every_events: u64,
    /// The store is checked every so many events; 0 for never.
    /// Default 10 000.
    pub store_every_events: u64,
    /// Whether the event log is checked for liveness when the run
    /// ends. Default true.
    pub liveness_at_end: bool,
    /// Whether the run stops at the first violation. Default false:
    /// it goes on, and reports them all.
    pub fail_fast: bool,
}

impl Default for InvariantConfig {
    fn default() -> Self {
        Self {
            state_every_events: 1_000,
            store_every_events: 10_000,
            liveness_at_end: true,
            fail_fast: false,
        }
    }
}

/// When a run stops: at the first of the conditions that holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StopConfig {
    /// At the horizon. Default true.
    pub at_horizon: bool,
    /// When every workload has arrived and ended. Default false.
    pub when_all_done: bool,
    /// After so many events, whatever else holds. Default 100 000 000;
    /// above zero.
    pub max_events: u64,
}

impl Default for StopConfig {
    fn default() -> Self {
        Self {
            at_horizon: true,
            when_all_done: false,
            max_events: 100_000_000,
        }
    }
}

// ---------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------

/// The path of a deserialisation error, as a scenario error has it:
/// empty for the document as a whole.
fn error_path(path: &serde_path_to_error::Path) -> String {
    let text = path.to_string();
    if text == "." {
        String::new()
    } else {
        text
    }
}

/// The path of the field a deserialisation error is about: where it
/// was met, and for a field that is missing, that field, which serde
/// reports at the mapping it is missing from.
fn exact_path(path: &serde_path_to_error::Path, message: &str) -> String {
    let at = error_path(path);
    match message
        .strip_prefix("missing field `")
        .and_then(|rest| rest.split('`').next())
    {
        Some(field) => crate::joined(&at, field),
        None => at,
    }
}

/// The FNV-1a hash of `bytes`, 64 bits.
///
/// ```
/// use topsched_simulator::scenario::fnv1a;
///
/// assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
/// assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
/// ```
#[must_use]
pub fn fnv1a(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    bytes.iter().fold(OFFSET, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(PRIME)
    })
}

/// `base` and the fields of `overrides` over it, objects merged field
/// by field and everything else replaced.
fn merge(base: &mut Value, overrides: &serde_json::Map<String, Value>) {
    let Value::Object(fields) = base else {
        *base = Value::Object(overrides.clone());
        return;
    };
    for (key, value) in overrides {
        match (fields.get_mut(key), value) {
            (Some(existing @ Value::Object(_)), Value::Object(nested)) => merge(existing, nested),
            _ => {
                fields.insert(key.clone(), value.clone());
            }
        }
    }
}

impl Scenario {
    /// A scenario written in code: what a scenario file must say, and
    /// for everything else the default the file's fields have. The
    /// fields are public, and are set afterwards where a default will
    /// not do. Nothing is checked here: [`validate`](Self::validate)
    /// does that, and whatever runs the scenario calls it.
    ///
    /// ```
    /// use topsched_simulator::scenario::{ArrivalPattern, ClusterSource, Scenario, WorkloadSource};
    /// use topsched_simulator::topsched_runtime::testing::ClusterPreset;
    /// use topsched_simulator::Seed;
    ///
    /// let scenario = Scenario::new(
    ///     "small",
    ///     Seed::new(7),
    ///     3_600_000,
    ///     ClusterSource::Preset(ClusterPreset::Tiny),
    ///     WorkloadSource::Synthetic {
    ///         dist: Default::default(),
    ///         arrivals: ArrivalPattern::Poisson { mean_gap_ms: 60_000 },
    ///         count: None,
    ///     },
    /// );
    /// scenario.validate()?;
    /// // As the same scenario read from a file would be.
    /// let read = Scenario::from_json_str(&serde_json::to_string(&scenario).unwrap())?;
    /// assert_eq!(read, scenario);
    /// assert_eq!(read.fingerprint(), scenario.fingerprint());
    /// # Ok::<(), topsched_simulator::SimError>(())
    /// ```
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        seed: Seed,
        horizon_ms: u64,
        cluster: ClusterSource,
        workloads: WorkloadSource,
    ) -> Self {
        Self {
            name: name.into(),
            description: String::new(),
            seed,
            horizon_ms,
            cluster,
            tenancy: TenancySource::default(),
            policy: PolicySource::default(),
            policy_overrides: None,
            background: None,
            workloads,
            jobs: JobModelConfig::default(),
            faults: FaultSource::default(),
            agents: AgentModel::default(),
            engine: EngineSim::default(),
            metrics: MetricsConfig::default(),
            invariants: InvariantConfig::default(),
            stop: StopConfig::default(),
            base_dir: None,
            source: None,
            digests: BTreeMap::new(),
        }
    }

    /// Reads a scenario from YAML and [validates](Self::validate) it.
    /// The files it names are taken relative to the working directory,
    /// and are not looked for.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the text is not YAML — with the line
    /// and column — or not a scenario — with the path of the field at
    /// fault — or does not validate.
    pub fn from_yaml_str(text: &str) -> Result<Self> {
        let scenario = Self::parse_yaml(text)?;
        scenario.validate()?;
        Ok(scenario)
    }

    /// Reads a scenario from JSON and [validates](Self::validate) it,
    /// as [`from_yaml_str`](Self::from_yaml_str) does.
    ///
    /// # Errors
    ///
    /// As [`from_yaml_str`](Self::from_yaml_str).
    pub fn from_json_str(text: &str) -> Result<Self> {
        let scenario = Self::parse_json(text)?;
        scenario.validate()?;
        Ok(scenario)
    }

    /// Reads a scenario from YAML without validating it.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the text is not a scenario.
    pub fn parse_yaml(text: &str) -> Result<Self> {
        // YAML is read as the JSON it amounts to, and the scenario from
        // that: a variant is then written as JSON writes it, a mapping
        // of one key, `{ preset: hgx-su }`, and YAML and JSON are read
        // the one way, with the one set of field paths.
        let value: Value = serde_norway::from_str(text)
            .map_err(|error| SimError::scenario("", format!("not YAML: {error}")))?;
        Self::from_value(value)
    }

    /// Reads a scenario from the JSON value it amounts to.
    fn from_value(value: Value) -> Result<Self> {
        serde_path_to_error::deserialize(value).map_err(|error| {
            let message = error.inner().to_string();
            SimError::scenario(exact_path(error.path(), &message), message)
        })
    }

    /// Reads a scenario from JSON without validating it.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the text is not a scenario.
    pub fn parse_json(text: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(text)
            .map_err(|error| SimError::scenario("", format!("not JSON: {error}")))?;
        Self::from_value(value)
    }

    /// Reads the scenario in the file at `path` — JSON if its name ends
    /// in `.json`, YAML otherwise — and validates it, the files it
    /// names taken relative to the file's directory, and looked for.
    ///
    /// # Errors
    ///
    /// [`SimError::Io`] if the file cannot be read;
    /// [`SimError::Scenario`] as [`from_yaml_str`](Self::from_yaml_str),
    /// and if a file it names cannot be read.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|error| SimError::Io(format!("{}: {error}", path.display())))?;
        let json = path.extension().is_some_and(|ext| ext == "json");
        let mut scenario = if json {
            Self::parse_json(&text)?
        } else {
            Self::parse_yaml(&text)?
        };
        scenario.source = Some(path.to_path_buf());
        let dir = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
        scenario.base_dir = Some(if dir.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            dir
        });
        scenario.digests = scenario
            .files()
            .into_iter()
            .filter_map(|(field, file)| {
                let bytes = std::fs::read(scenario.resolve_path(&file)).ok()?;
                Some((field.to_owned(), fnv1a(&bytes)))
            })
            .collect();
        scenario.validate()?;
        Ok(scenario)
    }

    /// The directory of the file the scenario was loaded from; `None`
    /// for one read from text.
    #[must_use]
    pub fn base_dir(&self) -> Option<&Path> {
        self.base_dir.as_deref()
    }

    /// The file the scenario was loaded from, as it was named; `None`
    /// for one read from text.
    #[must_use]
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// The scenario without the file it came from: its own file paths
    /// are then taken relative to the working directory, and it has
    /// the fingerprint of the same scenario read from text.
    pub(crate) fn detach(&mut self) {
        self.base_dir = None;
        self.source = None;
        self.digests.clear();
    }

    /// `path`, as the scenario means it: relative to the directory of
    /// its file, if it was loaded from one and `path` is relative.
    #[must_use]
    pub fn resolve_path(&self, path: &Path) -> PathBuf {
        match &self.base_dir {
            Some(dir) if path.is_relative() => dir.join(path),
            _ => path.to_path_buf(),
        }
    }

    /// The files the scenario names, each with the path of the field
    /// that names it, as written.
    #[must_use]
    pub fn files(&self) -> Vec<(&'static str, PathBuf)> {
        let mut files = Vec::new();
        if let ClusterSource::File(path) = &self.cluster {
            files.push(("cluster.file", path.clone()));
        }
        if let PolicySource::File(path) = &self.policy {
            files.push(("policy.file", path.clone()));
        }
        if let WorkloadSource::Trace { path, .. } = &self.workloads {
            files.push(("workloads.trace.path", path.clone()));
        }
        if let FaultSource::Plan(path) = &self.faults {
            files.push(("faults.plan", path.clone()));
        }
        files
    }

    /// The policy the run's scheduler runs: its source read, the
    /// overrides set over it, and the whole checked as the API checks
    /// a policy.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at `policy.toml` or `policy.file` if the
    /// policy cannot be read, at `policy_overrides.…` naming the
    /// override that is no field of a policy or has the wrong type,
    /// and at `policy` if the result is not a valid policy.
    pub fn policy(&self) -> Result<PolicyConfig> {
        let base = match &self.policy {
            PolicySource::Default => PolicyConfig::default(),
            PolicySource::Inline(policy) => (**policy).clone(),
            PolicySource::Toml(text) => toml::from_str(text).map_err(|error| {
                SimError::scenario("policy.toml", format!("not a policy: {error}"))
            })?,
            PolicySource::File(path) => {
                let resolved = self.resolve_path(path);
                let text = std::fs::read_to_string(&resolved).map_err(|error| {
                    SimError::scenario("policy.file", format!("{}: {error}", resolved.display()))
                })?;
                toml::from_str(&text).map_err(|error| {
                    SimError::scenario(
                        "policy.file",
                        format!("{}: not a policy: {error}", resolved.display()),
                    )
                })?
            }
        };
        let policy = match &self.policy_overrides {
            None => base,
            Some(overrides) => {
                let mut value = serde_json::to_value(&base)
                    .map_err(|error| SimError::scenario("policy", error.to_string()))?;
                merge(&mut value, overrides);
                serde_path_to_error::deserialize::<_, PolicyConfig>(value).map_err(|error| {
                    let message = error.inner().to_string();
                    SimError::scenario(exact_path(error.path(), &message), message)
                        .at("policy_overrides")
                })?
            }
        };
        policy
            .validate()
            .map_err(|error| SimError::scenario("policy", error.to_string()))?;
        Ok(policy)
    }

    /// The names of the queues and of the priority classes of the
    /// tenancy, and for each queue the classes it allows.
    fn tenancy_names(&self) -> (BTreeMap<String, BTreeSet<String>>, BTreeSet<String>) {
        let (queues, classes) = match &self.tenancy {
            // The names do not depend on the cluster: any model and
            // size will do.
            TenancySource::Preset(preset) => {
                (preset.queues(&GpuModel::H100Sxm, 7), preset.classes())
            }
            TenancySource::Explicit {
                queues, classes, ..
            } => (queues.clone(), classes.clone()),
        };
        let queues = queues
            .iter()
            .map(|queue| {
                let allowed = queue
                    .allowed_priority_classes()
                    .iter()
                    .map(|class| class.as_str().to_owned())
                    .collect();
                (queue.id().as_str().to_owned(), allowed)
            })
            .collect();
        let classes = classes
            .iter()
            .map(|class| class.name.as_str().to_owned())
            .collect();
        (queues, classes)
    }

    /// Checks that the scenario holds together, and returns the first
    /// thing that does not: see [`problems`](Self::problems).
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`], with the path of the field at fault.
    pub fn validate(&self) -> Result<()> {
        match self.problems().into_iter().next() {
            Some(problem) => Err(problem),
            None => Ok(()),
        }
    }

    /// Everything that does not hold together, in the order of the
    /// scenario's fields, each a [`SimError::Scenario`] with the path
    /// of the field at fault:
    ///
    /// * the name is not empty, and the horizon is above zero;
    /// * a scenario loaded from a file names files that are there;
    /// * an explicit tenancy is one admission accepts;
    /// * the policy reads, its overrides are fields of a policy, and
    ///   the whole is valid;
    /// * the background holds at most [`MAX_BACKGROUND_BP`] of the
    ///   cluster, for a span of time that is one;
    /// * every queue and class the workloads name is in the tenancy,
    ///   and every queue they may be handed to allows every class they
    ///   may have; shares are at most 10 000 basis points; sizes,
    ///   replicas and runtimes can be drawn; the arrival pattern is
    ///   [one](ArrivalPattern::problems); a trace's speed is above
    ///   zero and its CSV mapping is
    ///   [one](crate::workload::traces::CsvMapping::problems); explicit
    ///   workloads arrive by the horizon, once each;
    /// * the communication share of the job model is at most 10 000
    ///   basis points, a fault model's shares are too and its repairs
    ///   take a span of time that is one, and every delay of the
    ///   agents is one;
    /// * the cycle interval is above zero and at least the shortest
    ///   gap, the sample interval is above zero and at most the
    ///   horizon, and the run stops after some events.
    #[must_use]
    pub fn problems(&self) -> Vec<SimError> {
        let mut found = Vec::new();
        let mut wrong = |path: &str, message: String| found.push(SimError::scenario(path, message));

        if self.name.trim().is_empty() {
            wrong("name", "a scenario needs a name".into());
        }
        if self.horizon_ms == 0 {
            wrong("horizon_ms", "must be above zero".into());
        }

        // Files are there, when there is a directory to look in; a
        // topology and a fault plan are read, and a plan must be in
        // the order of time. A policy is read below, and a trace when
        // the run reads it.
        if self.base_dir.is_some() {
            for (field, file) in self.files() {
                let resolved = self.resolve_path(&file);
                if !resolved.is_file() {
                    wrong(field, format!("{} is not there", resolved.display()));
                    continue;
                }
                let shown = resolved.display();
                match field {
                    "cluster.file" => {
                        if let Err(why) = read_document::<TopologySpec>(&resolved) {
                            wrong(
                                field,
                                format!("{shown}: not a topology specification: {why}"),
                            );
                        }
                    }
                    "faults.plan" => match read_document::<FaultPlan>(&resolved) {
                        Err(why) => wrong(field, format!("{shown}: not a fault plan: {why}")),
                        Ok(plan) if !plan.is_sorted() => wrong(
                            field,
                            format!("{shown}: the events are not in the order of time"),
                        ),
                        Ok(_) => {}
                    },
                    _ => {}
                }
            }
        }

        if let TenancySource::Explicit {
            tenants,
            queues,
            classes,
            ..
        } = &self.tenancy
        {
            if let Err(error) =
                topsched_core::admission::QueueRegistry::new(queues.clone(), tenants.clone())
            {
                wrong("tenancy.explicit.queues", error.to_string());
            }
            if let Err(error) = topsched_core::admission::PriorityRegistry::new(classes.clone()) {
                wrong("tenancy.explicit.classes", error.to_string());
            }
        }

        // The policy. A file is read only when there is a directory to
        // read it from, and a missing one is said once, above.
        let unreadable = matches!(&self.policy, PolicySource::File(path)
            if self.base_dir.is_none() || !self.resolve_path(path).is_file());
        if !unreadable {
            if let Err(error) = self.policy() {
                found.push(error);
            }
        }

        let mut wrong = |path: &str, message: String| found.push(SimError::scenario(path, message));
        if let Some(background) = &self.background {
            if background.target_bp > MAX_BACKGROUND_BP {
                wrong(
                    "background.target_bp",
                    format!(
                        "{} basis points is more than the most background may hold, {MAX_BACKGROUND_BP}",
                        background.target_bp
                    ),
                );
            }
            if let Some(why) = span_problem(&background.runtime) {
                wrong("background.runtime", why);
            }
        }

        let (queues, classes) = self.tenancy_names();
        match &self.workloads {
            WorkloadSource::Synthetic {
                dist,
                arrivals,
                count,
            } => {
                for problem in dist_problems(dist, &queues, &classes) {
                    found.push(problem.at("dist").at("synthetic").at("workloads"));
                }
                for problem in arrivals.problems() {
                    found.push(problem.at("arrivals").at("synthetic").at("workloads"));
                }
                if *count == Some(0) {
                    found.push(SimError::scenario(
                        "workloads.synthetic.count",
                        "must be above zero: leave it out for as many as arrive",
                    ));
                }
            }
            WorkloadSource::Trace {
                format,
                time_scale_bp,
                ..
            } => {
                if let TraceFormat::Csv(mapping) = format {
                    for problem in mapping.problems() {
                        found.push(problem.at("csv").at("format").at("trace").at("workloads"));
                    }
                }
                if *time_scale_bp == 0 {
                    found.push(SimError::scenario(
                        "workloads.trace.time_scale_bp",
                        "must be above zero",
                    ));
                }
            }
            WorkloadSource::Explicit(timed) => {
                let mut seen = BTreeSet::new();
                for (index, item) in timed.iter().enumerate() {
                    let at = |field: &str, message: String| {
                        SimError::scenario(field, message).at_index("workloads.explicit", index)
                    };
                    let workload = &item.workload;
                    if self.stop.at_horizon && item.at_ms > self.horizon_ms {
                        found.push(at(
                            "at_ms",
                            format!(
                                "{} ms is after the horizon, {} ms",
                                item.at_ms, self.horizon_ms
                            ),
                        ));
                    }
                    if !seen.insert(workload.id().clone()) {
                        found.push(at(
                            "workload.id",
                            format!("workload {} comes twice", workload.id()),
                        ));
                    }
                    let queue = workload.queue().as_str();
                    let class = workload.priority_class().as_str();
                    match queues.get(queue) {
                        None => found.push(at(
                            "workload.queue",
                            format!("there is no queue {queue:?} in the tenancy"),
                        )),
                        Some(allowed) if !allowed.contains(class) && classes.contains(class) => {
                            found.push(at(
                                "workload.priority_class",
                                format!("queue {queue:?} does not allow class {class:?}"),
                            ));
                        }
                        Some(_) => {}
                    }
                    if !classes.contains(class) {
                        found.push(at(
                            "workload.priority_class",
                            format!("there is no class {class:?} in the tenancy"),
                        ));
                    }
                }
            }
            WorkloadSource::Adversarial { set, at_ms } => {
                if let AdversarialSet::StarvationTrap { small: 0 } = set {
                    found.push(SimError::scenario(
                        "workloads.adversarial.set.starvation_trap.small",
                        "must be above zero",
                    ));
                }
                if *at_ms > self.horizon_ms {
                    found.push(SimError::scenario(
                        "workloads.adversarial.at_ms",
                        format!("{at_ms} ms is after the horizon, {} ms", self.horizon_ms),
                    ));
                }
                if queues.is_empty() {
                    found.push(SimError::scenario(
                        "workloads.adversarial.set",
                        "the tenancy has no queue to hand the set to",
                    ));
                }
            }
        }

        for problem in self.jobs.problems() {
            found.push(problem.at("jobs"));
        }
        let mut wrong = |path: &str, message: String| found.push(SimError::scenario(path, message));
        if let FaultSource::Inline(plan) = &self.faults {
            if !plan.is_sorted() {
                wrong(
                    "faults.inline",
                    "the events are not in the order of time".into(),
                );
            }
        }
        if let FaultSource::Model(model) = &self.faults {
            if model.correlated_bp > FULL_BP {
                wrong(
                    "faults.model.correlated_bp",
                    format!(
                        "{} is more than {FULL_BP} basis points",
                        model.correlated_bp
                    ),
                );
            }
            if let Some(why) = span_problem(&model.repair_after_ms) {
                wrong("faults.model.repair_after_ms", why);
            }
        }
        let behaviour = &self.agents.behaviour;
        for (field, delay) in [
            ("fabric_delay_ms", behaviour.fabric_delay_ms),
            ("bind_delay_ms", behaviour.bind_delay_ms),
            ("start_delay_ms", behaviour.start_delay_ms),
            ("checkpoint_ack_delay_ms", behaviour.checkpoint_ack_delay_ms),
            ("release_delay_ms", behaviour.release_delay_ms),
        ] {
            if let Some(why) = delay_problem(delay) {
                wrong(&format!("agents.behaviour.{field}"), why);
            }
        }
        if self.engine.cycle_interval_ms == 0 {
            wrong("engine.cycle_interval_ms", "must be above zero".into());
        }
        if self.engine.cycle_interval_ms > 0
            && self.engine.min_gap_ms > self.engine.cycle_interval_ms
        {
            wrong(
                "engine.min_gap_ms",
                format!(
                    "{} ms is more than the cycle interval, {} ms",
                    self.engine.min_gap_ms, self.engine.cycle_interval_ms
                ),
            );
        }
        if self.metrics.sample_every_ms == 0 {
            wrong("metrics.sample_every_ms", "must be above zero".into());
        } else if self.metrics.sample_every_ms > self.horizon_ms {
            wrong(
                "metrics.sample_every_ms",
                format!(
                    "{} ms is more than the horizon, {} ms: nothing would be sampled",
                    self.metrics.sample_every_ms, self.horizon_ms
                ),
            );
        }
        if self.stop.max_events == 0 {
            wrong("stop.max_events", "must be above zero".into());
        }
        found
    }

    /// Scales the rate at which the scenario's workloads arrive to
    /// `load_bp` basis points of what it is: 10 000 leaves it, 20 000
    /// has them arrive twice as fast.
    ///
    /// * Synthetic workloads: the gaps of the arrival pattern are
    ///   [scaled](ArrivalPattern::scaled), and so is the most that may
    ///   arrive, `count`, if there is one — twice the rate is twice
    ///   as many by the horizon, not the same number sooner.
    /// * A trace: its clock runs that much faster, `time_scale_bp`.
    /// * Explicit workloads: each arrives at `at_ms × 10 000 /
    ///   load_bp`.
    ///
    /// Everything is drawn as it was: at a higher rate the same
    /// workloads arrive in the same order, sooner, and more after
    /// them. The scenario is not validated again: whatever runs it
    /// does that.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at `load_bp` if it is 0, and at
    /// `workloads.adversarial` for an adversarial set at any rate but
    /// 10 000: a set made to arrive as it does has no rate to scale.
    pub fn scale_load(&mut self, load_bp: u32) -> Result<()> {
        if load_bp == 0 {
            return Err(SimError::scenario("load_bp", "must be above zero"));
        }
        let full = u64::from(FULL_BP);
        let scale = u64::from(load_bp);
        match &mut self.workloads {
            WorkloadSource::Synthetic {
                arrivals, count, ..
            } => {
                *arrivals = arrivals.scaled(load_bp);
                if let Some(count) = count {
                    let scaled = u64::from(*count) * scale / full;
                    *count = u32::try_from(scaled).unwrap_or(u32::MAX);
                }
            }
            WorkloadSource::Trace { time_scale_bp, .. } => {
                let scaled = (u64::from(*time_scale_bp) * scale / full).max(1);
                *time_scale_bp = u32::try_from(scaled).unwrap_or(u32::MAX);
            }
            WorkloadSource::Explicit(listed) => {
                for timed in listed {
                    let at = u128::from(timed.at_ms) * u128::from(full) / u128::from(scale);
                    timed.at_ms = u64::try_from(at).unwrap_or(u64::MAX);
                }
            }
            WorkloadSource::Adversarial { .. } if load_bp == FULL_BP => {}
            WorkloadSource::Adversarial { .. } => {
                return Err(SimError::scenario(
                    "workloads.adversarial",
                    format!(
                        "{load_bp} basis points of a rate, and an adversarial set has no rate \
                         to scale"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The scenario with nothing left to look up: a cluster, a policy,
    /// a trace and a fault plan that were in files are written out in
    /// it — `inline`, and the trace as `explicit` workloads, those that
    /// arrive by the horizon — the policy's overrides are applied, and
    /// it no longer knows the file it came from. It runs as this one
    /// runs, event for event, wherever it is taken; it is what a
    /// [replay file](crate::replay::ReplayFile) carries.
    ///
    /// Its fingerprint is its own: that of a scenario which names no
    /// file.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if the scenario does not
    /// [validate](Self::validate) or a file it names cannot be read;
    /// [`SimError::Trace`] if its trace cannot.
    pub fn resolved(&self) -> Result<Self> {
        crate::world::resolve(self)
    }

    /// The fingerprint of the scenario: the FNV-1a hash of the
    /// canonical JSON of the scenario as resolved. See the
    /// [module documentation](self#the-fingerprint).
    ///
    /// In the JSON the policy is the one [`policy`](Self::policy)
    /// resolves — or, if it does not resolve, the source and overrides
    /// as written — and the files the scenario names are there by the
    /// paths written and, for a scenario loaded from a file, by the
    /// hashes of their contents.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        fnv1a(self.canonical().as_bytes())
    }

    /// The canonical JSON the [fingerprint](Self::fingerprint) is the
    /// hash of.
    #[must_use]
    pub fn canonical(&self) -> String {
        let mut scenario = serde_json::to_value(self).unwrap_or(Value::Null);
        if let (Ok(policy), Value::Object(fields)) = (self.policy(), &mut scenario) {
            fields.insert("policy".into(), serde_json::json!({ "resolved": policy }));
            fields.insert("policy_overrides".into(), Value::Null);
        }
        canonical_json(&serde_json::json!({
            "scenario": scenario,
            "files": self.digests,
        }))
    }
}

/// The document in the YAML or JSON file at `path`, or why it is not
/// one: with the path of the field at fault in it.
pub(crate) fn read_document<T: serde::de::DeserializeOwned>(
    path: &Path,
) -> core::result::Result<T, String> {
    let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    let value: Value = serde_norway::from_str(&text).map_err(|error| error.to_string())?;
    serde_path_to_error::deserialize(value).map_err(|error| {
        let message = error.inner().to_string();
        match exact_path(error.path(), &message) {
            at if at.is_empty() => message,
            at => format!("{at}: {message}"),
        }
    })
}

/// Why `span` is no span of time: one that starts at zero or ends
/// before it starts.
fn span_problem(span: &LogUniform) -> Option<String> {
    if span.lo == 0 {
        Some("a span must start above zero milliseconds".into())
    } else if span.hi < span.lo {
        Some(format!(
            "ends at {} ms, before it starts at {} ms",
            span.hi, span.lo
        ))
    } else {
        None
    }
}

/// Why `delay` is no range of delays: one that ends before it starts.
fn delay_problem(delay: DelayRange) -> Option<String> {
    (delay.max < delay.min).then(|| {
        format!(
            "ends at {} ms, before it starts at {} ms",
            delay.max, delay.min
        )
    })
}

/// What is wrong with `dist`, the tenancy having `queues` — each with
/// the classes it allows — and `classes`. The paths are relative to
/// the distribution. What is checked is what the testkit's
/// [`generate`](topsched_testkit::gen::generate) refuses, so that a
/// distribution that validates generates.
fn dist_problems(
    dist: &WorkloadDist,
    queues: &BTreeMap<String, BTreeSet<String>>,
    classes: &BTreeSet<String>,
) -> Vec<SimError> {
    let mut found = Vec::new();
    let mut wrong = |path: &str, message: String| found.push(SimError::scenario(path, message));
    for (field, share) in [
        ("training_bp", dist.training_bp),
        ("spares_bp", dist.spares_bp),
    ] {
        if share > FULL_BP {
            wrong(
                field,
                format!("{share} is more than {FULL_BP} basis points"),
            );
        }
    }
    if let Err(error) = dist.size.check() {
        wrong("size", error.to_string());
    }
    if let Some(why) = span_problem(&dist.runtime_ms) {
        wrong("runtime_ms", why);
    }
    let (lo, hi) = dist.inference.replicas;
    if dist.training_bp < FULL_BP && (lo == 0 || lo > hi) {
        wrong(
            "inference.replicas",
            format!(
                "from {lo} to {hi} replicas: the fewest must be above zero and at most the most"
            ),
        );
    }
    if dist.inference.tp_choices.contains(&0) {
        wrong("inference.tp_choices", "a replica of no GPUs".into());
    } else if dist.training_bp < FULL_BP && dist.inference.tp_choices.is_empty() {
        wrong(
            "inference.tp_choices",
            "services are drawn, and no size of replica is given".into(),
        );
    }

    let chosen = |mix: &[(String, u32)]| -> Vec<(usize, String)> {
        mix.iter()
            .enumerate()
            .filter(|(_, (_, weight))| *weight > 0)
            .map(|(index, (name, _))| (index, name.clone()))
            .collect()
    };
    let chosen_queues = chosen(&dist.queue_mix);
    let chosen_classes = chosen(&dist.priority_mix);
    if chosen_queues.is_empty() {
        wrong("queue_mix", "no queue has a weight above zero".into());
    }
    if chosen_classes.is_empty() {
        wrong("priority_mix", "no class has a weight above zero".into());
    }
    for (index, name) in &chosen_queues {
        if !queues.contains_key(name) {
            found.push(
                SimError::scenario("", format!("there is no queue {name:?} in the tenancy"))
                    .at_index("queue_mix", *index),
            );
        }
    }
    for (index, class) in &chosen_classes {
        if !classes.contains(class) {
            found.push(
                SimError::scenario("", format!("there is no class {class:?} in the tenancy"))
                    .at_index("priority_mix", *index),
            );
            continue;
        }
        let refusing: Vec<&str> = chosen_queues
            .iter()
            .filter_map(|(_, queue)| {
                let allowed = queues.get(queue)?;
                (!allowed.contains(class)).then_some(queue.as_str())
            })
            .collect();
        if !refusing.is_empty() {
            found.push(
                SimError::scenario(
                    "",
                    format!("class {class:?} is not allowed by queue(s) {refusing:?} of the mix"),
                )
                .at_index("priority_mix", *index),
            );
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = "
name: minimal
seed: 7
horizon_ms: 3600000
cluster: { preset: tiny }
workloads:
  synthetic:
    arrivals: { fixed: { gap_ms: 60000 } }
";

    #[test]
    fn a_minimal_scenario_takes_every_default() {
        let scenario = Scenario::from_yaml_str(MINIMAL).unwrap();
        assert_eq!(scenario.seed, Seed::new(7));
        assert_eq!(
            scenario.tenancy,
            TenancySource::Preset(TenancyPreset::Standard)
        );
        assert_eq!(scenario.policy, PolicySource::Default);
        assert_eq!(scenario.faults, FaultSource::None);
        assert_eq!(scenario.engine, EngineSim::default());
        assert_eq!(scenario.metrics.sample_every_ms, 60_000);
        assert_eq!(scenario.invariants, InvariantConfig::default());
        assert_eq!(scenario.stop, StopConfig::default());
        assert!(scenario.agents.bind_fails_on_down_hardware);
        assert_eq!(scenario.policy().unwrap(), PolicyConfig::default());
        let WorkloadSource::Synthetic { dist, count, .. } = &scenario.workloads else {
            panic!("synthetic");
        };
        assert_eq!((dist, count), (&WorkloadDist::default(), &None));
        assert!(scenario.base_dir().is_none() && scenario.files().is_empty());
    }

    #[test]
    fn the_merge_sets_fields_over_and_keeps_the_rest() {
        let mut base = serde_json::json!({"a": 1, "b": {"c": 2, "d": 3}});
        let overrides = serde_json::json!({"b": {"c": 20}, "e": 5});
        merge(&mut base, overrides.as_object().unwrap());
        assert_eq!(
            base,
            serde_json::json!({"a": 1, "b": {"c": 20, "d": 3}, "e": 5})
        );
    }

    #[test]
    fn fnv1a_matches_published_test_vectors() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
    }
}
