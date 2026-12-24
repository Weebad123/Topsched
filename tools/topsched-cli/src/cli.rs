//! The command line: every command, every option, and how their values
//! are read.
//!
//! [`Cli`] is the whole command line as clap derives it; [`command`]
//! is its [`clap::Command`] with the root help grouped under headings,
//! and [`parse`] reads a command line with it. Nothing here does
//! anything: a parsed [`Cli`] is plain data, which the commands act
//! on.
//!
//! # Values
//!
//! | Value | Accepted | Read as |
//! | --- | --- | --- |
//! | A duration | `500ms`, `30s`, `10m`, `6h`, `2d`: a whole number and one unit | [`Millis`] — [`parse_duration`] |
//! | A component | `gpu:12`, `nic:3`, `node:3`, `link:4`, `switch:2`, `plane:1`, `domain:7`, or with `/` for `:` as the scheduler writes them | [`ComponentRef`] — [`parse_component`] |
//! | A file | a path, or `-` for standard input | [`Input`] |
//! | A seed | a number, decimal or `0x` hexadecimal | `u64` — [`parse_seed`] |
//! | A scenario or a suite | a name of the catalogue, or a path: one with a `/` or ending in `.yaml` or `.yml` | [`Target`] |
//! | An ID | as the scheduler takes it: 1 to 63 lower-case letters, digits and `-`, a letter or digit at each end | [`WorkloadId`], [`QueueId`], … |
//!
//! A value that does not read is a usage error, with what was wrong
//! with it: the command line is checked before anything is done.
//!
//! # Commands of the terminal UI
//!
//! `sim run --viz` and `replay view` draw in the terminal, and need the
//! feature `tui`. A build without it still knows them — they are
//! hidden from its help — and refuses them with a usage error that
//! says which feature is missing, rather than one that says the
//! command does not exist.

use std::ffi::OsString;
use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;

use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};

use topsched_runtime::core::model::health::ComponentRef;
use topsched_runtime::core::model::ids::{
    AllocationId, DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, PriorityClassName, ProjectId,
    QueueId, SwitchId, TenantId, WorkloadId,
};

// ---------------------------------------------------------------------
// The root
// ---------------------------------------------------------------------

/// Run the topsched GPU scheduler, and look at what it does.
///
/// Start a server; hand in, inspect, explain and withdraw workloads;
/// look at the cluster, its queues and its topology; administer it;
/// run simulations, suites, the regression gate, comparisons, sweeps
/// and capacity studies; verify and view replays — and watch any of it
/// live in the terminal.
#[derive(Clone, Debug, PartialEq, Eq, Parser)]
#[command(name = "topsched", version, propagate_version = true)]
pub struct Cli {
    /// The options every command takes.
    #[command(flatten)]
    pub global: GlobalOpts,

    /// The command.
    #[command(subcommand)]
    pub command: Command,
}

/// How output is written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ValueEnum)]
pub enum Output {
    // The formats are said in the option's help, in one line, so that
    // the help of every command does not list them again.
    #[allow(missing_docs)]
    #[default]
    Table,
    #[allow(missing_docs)]
    Wide,
    #[allow(missing_docs)]
    Json,
    #[allow(missing_docs)]
    Yaml,
}

/// The options every command takes, before or after its name.
#[derive(Clone, Debug, Default, PartialEq, Eq, Args)]
#[command(next_help_heading = "Global options")]
pub struct GlobalOpts {
    /// The server to talk to: its gRPC endpoint, such as
    /// http://127.0.0.1:50051 [env: TOPSCHED_ENDPOINT]
    #[arg(long, global = true, value_name = "URL", value_parser = parse_endpoint)]
    pub endpoint: Option<String>,

    /// A file whose first line is the bearer token to present
    /// [env: TOPSCHED_TOKEN_FILE]
    #[arg(long, global = true, value_name = "PATH")]
    pub token_file: Option<PathBuf>,

    /// The profile of the profiles file to take the endpoint and the
    /// token from [env: TOPSCHED_PROFILE]
    #[arg(long, global = true, value_name = "NAME")]
    pub profile: Option<String>,

    /// How results are written: a table for people (table), one with
    /// every column (wide), or a document for programs (json, yaml)
    #[arg(
        long,
        global = true,
        value_enum,
        value_name = "FORMAT",
        default_value_t
    )]
    pub output: Output,

    /// Write no colour, even to a terminal (so does NO_COLOR)
    #[arg(long, global = true)]
    pub no_color: bool,

    /// Write nothing but results and errors
    #[arg(short, long, global = true, conflicts_with = "verbose")]
    pub quiet: bool,

    /// Say more of what is done; again for more still
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    pub verbose: u8,
}

/// The commands, grouped as the help groups them.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum Command {
    // -- Server --------------------------------------------------------
    /// Run a topsched server: the API, the engine and the store
    Serve(ServeArgs),

    // -- Workloads -----------------------------------------------------
    /// Hand a workload in, from a file or from options
    Submit(Box<SubmitArgs>),
    /// Withdraw a workload: it stops waiting, or stops running
    Withdraw(WithdrawArgs),
    /// Change how many replicas a workload runs
    Resize(ResizeArgs),
    /// Show one thing in full
    #[command(subcommand)]
    Get(GetCommand),
    /// List things
    #[command(subcommand)]
    List(ListCommand),
    /// Follow the scheduler's notices and decisions as they happen
    Watch(WatchArgs),
    /// Say why a workload is where it is, or why it waits
    Explain(ExplainArgs),
    /// Say where a workload would be placed now, without handing it in
    Preview(PreviewArgs),

    // -- Cluster -------------------------------------------------------
    /// The cluster at a glance
    #[command(subcommand)]
    Cluster(ClusterCommand),
    /// A queue at a glance
    #[command(subcommand)]
    Queue(QueueCommand),
    /// Look at, export, generate and check topologies
    #[command(subcommand)]
    Topo(TopoCommand),

    // -- Admin ---------------------------------------------------------
    /// Administer a cluster: bootstrap, health, faults, cycles, policy
    #[command(subcommand)]
    Admin(AdminCommand),

    // -- Simulation ----------------------------------------------------
    /// Run simulations, suites, the regression gate and studies
    #[command(subcommand)]
    Sim(SimCommand),
    /// Verify and view recorded simulations
    #[command(subcommand)]
    Replay(ReplayCommand),

    // -- Other ---------------------------------------------------------
    /// Show and change the profiles of the profiles file
    #[command(subcommand)]
    Config(ConfigCommand),
    /// Write a completion script for a shell
    Completions(CompletionsArgs),
    /// Write the manual pages of every command into a directory
    Man(ManArgs),
    /// Show the version of topsched and of its parts
    Version,
}

/// The headings of the root help, each with its commands in order.
pub const GROUPS: [(&str, &[&str]); 6] = [
    ("Server", &["serve"]),
    (
        "Workloads",
        &[
            "submit", "withdraw", "resize", "get", "list", "watch", "explain", "preview",
        ],
    ),
    ("Cluster", &["cluster", "queue", "topo"]),
    ("Admin", &["admin"]),
    ("Simulation", &["sim", "replay"]),
    ("Other", &["config", "completions", "man", "version"]),
];

impl Command {
    /// The command's name, its subcommand's after it: `sim run`,
    /// `admin fault inject gpu`. What
    /// [`NotImplemented`](crate::exit::CliError::NotImplemented)
    /// names.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Serve(_) => "serve",
            Self::Submit(_) => "submit",
            Self::Withdraw(_) => "withdraw",
            Self::Resize(_) => "resize",
            Self::Get(GetCommand::Workload(_)) => "get workload",
            Self::List(ListCommand::Workloads(_)) => "list workloads",
            Self::Watch(_) => "watch",
            Self::Explain(_) => "explain",
            Self::Preview(_) => "preview",
            Self::Cluster(ClusterCommand::Status) => "cluster status",
            Self::Queue(QueueCommand::Status(_)) => "queue status",
            Self::Topo(topo) => match topo {
                TopoCommand::Inspect(_) => "topo inspect",
                TopoCommand::Export(_) => "topo export",
                TopoCommand::Generate(_) => "topo generate",
                TopoCommand::Validate(_) => "topo validate",
            },
            Self::Admin(admin) => match admin {
                AdminCommand::Bootstrap(_) => "admin bootstrap",
                AdminCommand::Health(HealthCommand::Set(_)) => "admin health set",
                AdminCommand::Fault(FaultCommand::Inject(inject)) => match inject {
                    InjectCommand::Gpu(_) => "admin fault inject gpu",
                    InjectCommand::Link(_) => "admin fault inject link",
                    InjectCommand::Node(_) => "admin fault inject node",
                    InjectCommand::Plane(_) => "admin fault inject plane",
                    InjectCommand::Repair(_) => "admin fault inject repair",
                },
                AdminCommand::Cycle(CycleCommand::Trigger) => "admin cycle trigger",
                AdminCommand::Policy(PolicyCommand::Get) => "admin policy get",
                AdminCommand::Policy(PolicyCommand::Set(_)) => "admin policy set",
                AdminCommand::Allocations(_) => "admin allocations",
                AdminCommand::Reservations => "admin reservations",
                AdminCommand::Metrics => "admin metrics",
            },
            Self::Sim(sim) => match sim {
                SimCommand::List(_) => "sim list",
                SimCommand::Run(_) => "sim run",
                SimCommand::Suite(_) => "sim suite",
                SimCommand::Gate(_) => "sim gate",
                SimCommand::Compare(_) => "sim compare",
                SimCommand::Sweep(_) => "sim sweep",
                SimCommand::Capacity(_) => "sim capacity",
            },
            Self::Replay(ReplayCommand::Verify(_)) => "replay verify",
            Self::Replay(ReplayCommand::View(_)) => "replay view",
            Self::Config(config) => match config {
                ConfigCommand::Show => "config show",
                ConfigCommand::Use(_) => "config use",
                ConfigCommand::Set(_) => "config set",
                ConfigCommand::Path => "config path",
            },
            Self::Completions(_) => "completions",
            Self::Man(_) => "man",
            Self::Version => "version",
        }
    }
}

// ---------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------

/// A span of time, in milliseconds: what a duration argument is read
/// as. See [`parse_duration`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Millis(pub u64);

impl fmt::Display for Millis {
    /// The span in the largest unit it is a whole number of: `6h`,
    /// `90s`, `1500ms`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = self.0;
        for (unit, size) in [
            ("d", 86_400_000),
            ("h", 3_600_000),
            ("m", 60_000),
            ("s", 1_000),
        ] {
            if ms != 0 && ms.is_multiple_of(size) {
                return write!(f, "{}{unit}", ms / size);
            }
        }
        write!(f, "{ms}ms")
    }
}

/// The units of a duration, longest name first so that `ms` is not
/// read as `m`, each with its milliseconds.
const UNITS: [(&str, u64); 5] = [
    ("ms", 1),
    ("s", 1_000),
    ("m", 60_000),
    ("h", 3_600_000),
    ("d", 86_400_000),
];

/// Reads a duration: a whole number followed by one unit — `ms`, `s`,
/// `m`, `h` or `d` — such as `500ms`, `30s`, `10m`, `6h` or `2d`, into
/// milliseconds.
///
/// ```
/// use topsched_cli::cli::{parse_duration, Millis};
///
/// assert_eq!(parse_duration("500ms"), Ok(Millis(500)));
/// assert_eq!(parse_duration("2d"), Ok(Millis(172_800_000)));
/// assert!(parse_duration("1.5h").is_err());
/// ```
///
/// # Errors
///
/// What is wrong, in a sentence: a number without a unit, a unit the
/// parser does not know, a fraction, a sign, a space, or a span that
/// does not fit in 64 bits of milliseconds.
pub fn parse_duration(text: &str) -> Result<Millis, String> {
    let hint = "write a whole number and a unit: 500ms, 30s, 10m, 6h or 2d";
    if text.is_empty() {
        return Err(format!("an empty duration; {hint}"));
    }
    let digits = text.chars().take_while(char::is_ascii_digit).count();
    let (number, unit) = text.split_at(digits);
    if number.is_empty() {
        return Err(format!("'{text}' does not begin with a number; {hint}"));
    }
    if unit.is_empty() {
        return Err(format!("'{text}' has no unit; {hint}"));
    }
    let Some((_, size)) = UNITS.iter().find(|(name, _)| *name == unit) else {
        return Err(format!("'{unit}' is not a unit of time; {hint}"));
    };
    let count: u64 = number
        .parse()
        .map_err(|_| format!("'{text}' is too long a duration"))?;
    count
        .checked_mul(*size)
        .map(Millis)
        .ok_or_else(|| format!("'{text}' is too long a duration"))
}

/// Reads a component of the cluster: its kind and its number, as in
/// `gpu:12`, `link:4`, `node:3`, `plane:1` or `domain:7`; a NIC
/// (`nic:5`) and a switch (`switch:2`) too. A `/` may stand for the
/// `:`, as the scheduler writes components: `gpu/12`.
///
/// ```
/// use topsched_cli::cli::parse_component;
/// use topsched_runtime::core::model::health::ComponentRef;
/// use topsched_runtime::core::model::ids::GpuId;
///
/// assert_eq!(parse_component("gpu:12"), Ok(ComponentRef::Gpu(GpuId::new(12))));
/// assert!(parse_component("gpu").is_err());
/// ```
///
/// # Errors
///
/// What is wrong, in a sentence: no `:`, a kind the scheduler does
/// not have, or a number that is not one or does not fit in 32 bits.
pub fn parse_component(text: &str) -> Result<ComponentRef, String> {
    let kinds = "gpu, nic, node, link, switch, plane or domain";
    let Some((kind, number)) = text.split_once([':', '/']) else {
        return Err(format!(
            "'{text}' is not a component; write its kind and its number, as gpu:12 ({kinds})"
        ));
    };
    let id: u32 = match number.parse() {
        Ok(id) if number.bytes().all(|b| b.is_ascii_digit()) => id,
        _ if !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()) => {
            return Err(format!("'{number}' is too large a number for a component"));
        }
        _ => return Err(format!("'{number}' is not the number of a component")),
    };
    Ok(match kind {
        "gpu" => ComponentRef::Gpu(GpuId::new(id)),
        "nic" => ComponentRef::Nic(NicId::new(id)),
        "node" => ComponentRef::Node(NodeId::new(id)),
        "link" => ComponentRef::Link(LinkId::new(id)),
        "switch" => ComponentRef::Switch(SwitchId::new(id)),
        "plane" => ComponentRef::Plane(PlaneId::new(id)),
        "domain" => ComponentRef::Domain(DomainId::new(id)),
        other => {
            return Err(format!(
                "'{other}' is not a kind of component; it is one of {kinds}"
            ))
        }
    })
}

/// Reads a seed: a number, decimal or `0x` hexadecimal, as scenario
/// files write them.
///
/// # Errors
///
/// If it is neither, or does not fit in 64 bits.
pub fn parse_seed(text: &str) -> Result<u64, String> {
    let parsed = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => text.parse(),
    };
    parsed.map_err(|_| format!("'{text}' is not a seed: write a number, such as 42 or 0x2a"))
}

/// Reads the endpoint of a server: a URI that begins with `http://`
/// or `https://` and names a host.
///
/// # Errors
///
/// If it does not.
pub fn parse_endpoint(text: &str) -> Result<String, String> {
    let rest = text
        .strip_prefix("http://")
        .or_else(|| text.strip_prefix("https://"))
        .ok_or_else(|| {
            format!("'{text}' is not an endpoint: write it with its scheme, as http://{text}")
        })?;
    let host = rest.split(['/', '?']).next().unwrap_or_default();
    if host.is_empty() || host.starts_with(':') {
        return Err(format!("'{text}' names no host"));
    }
    Ok(text.to_owned())
}

/// A file to read, or standard input: `-`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    /// Standard input.
    Stdin,
    /// A file.
    File(PathBuf),
}

impl From<&str> for Input {
    fn from(text: &str) -> Self {
        if text == "-" {
            Self::Stdin
        } else {
            Self::File(PathBuf::from(text))
        }
    }
}

impl fmt::Display for Input {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stdin => f.write_str("-"),
            Self::File(path) => write!(f, "{}", path.display()),
        }
    }
}

fn parse_input(text: &str) -> Result<Input, String> {
    if text.is_empty() {
        return Err("an empty path; write a file, or - for standard input".to_owned());
    }
    Ok(Input::from(text))
}

/// A scenario or a suite: by its name in the catalogue, or by the path
/// of its file.
///
/// A value with a `/` in it, or that ends in `.yaml` or `.yml`, is a
/// path; anything else is a name. `./mine` is a path, `mine` a name.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// A name of the catalogue.
    Name(String),
    /// A file.
    File(PathBuf),
}

fn parse_target(text: &str) -> Result<Target, String> {
    if text.is_empty() {
        return Err("an empty name; write a name of the catalogue, or a path".to_owned());
    }
    let path_like = text.contains(['/', '\\'])
        || [".yaml", ".yml"]
            .iter()
            .any(|ending| text.to_ascii_lowercase().ends_with(ending));
    Ok(if path_like {
        Target::File(PathBuf::from(text))
    } else {
        Target::Name(text.to_owned())
    })
}

/// Whether `text` is a name as the command line takes names: of a
/// variant, of a key; lower-case letters, digits, `-` and `_`, a
/// letter first.
fn is_name(text: &str) -> bool {
    text.chars().next().is_some_and(|c| c.is_ascii_lowercase())
        && text
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

/// A variant of a comparison: a name for it, and the policy it runs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Variant {
    /// What the variant is called in the report.
    pub name: String,
    /// The file of its policy.
    pub policy: PathBuf,
}

fn parse_variant(text: &str) -> Result<Variant, String> {
    let shape = "write NAME=POLICY_FILE, as blind=policies/blind.toml";
    let Some((name, policy)) = text.split_once('=') else {
        return Err(format!("'{text}' is not a variant; {shape}"));
    };
    if !is_name(name) {
        return Err(format!(
            "'{name}' is not a name for a variant: lower-case letters, digits, - and _; {shape}"
        ));
    }
    if policy.is_empty() {
        return Err(format!("the variant '{name}' has no policy file; {shape}"));
    }
    Ok(Variant {
        name: name.to_owned(),
        policy: PathBuf::from(policy),
    })
}

/// A parameter of a generator: `key=value`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Param {
    /// The parameter, as the generator's spec names it: `num_sus`.
    pub key: String,
    /// Its value, as written.
    pub value: String,
}

fn parse_param(text: &str) -> Result<Param, String> {
    let Some((key, value)) = text.split_once('=') else {
        return Err(format!(
            "'{text}' is not a parameter; write key=value, as num_sus=4"
        ));
    };
    if !is_name(key) {
        return Err(format!("'{key}' is not the name of a parameter"));
    }
    if value.is_empty() {
        return Err(format!("the parameter '{key}' has no value"));
    }
    Ok(Param {
        key: key.to_owned(),
        value: value.to_owned(),
    })
}

/// Where a server keeps its state, in development.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Store {
    /// In memory: gone when the server stops.
    #[default]
    Memory,
    /// In a redb database file.
    Redb(PathBuf),
}

fn parse_store(text: &str) -> Result<Store, String> {
    match text {
        "memory" => Ok(Store::Memory),
        _ => match text.strip_prefix("redb:") {
            Some(path) if !path.is_empty() => Ok(Store::Redb(PathBuf::from(path))),
            Some(_) => Err("redb: needs the path of the file, as redb:state.redb".to_owned()),
            None => Err(format!(
                "'{text}' is not a store: write memory, or redb:PATH"
            )),
        },
    }
}

// ---------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------

/// A cluster a development server can be bootstrapped with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ValueEnum)]
pub enum Preset {
    /// A few nodes: for trying things out
    Tiny,
    /// One scalable unit of an HGX SuperPOD: 256 GPUs
    #[default]
    HgxSu,
    /// One scalable unit of NVL72 racks: 576 GPUs
    Nvl72Su,
    /// Two scalable units of NVL72 racks: 1 152 GPUs
    Nvl72Two,
    /// A large HGX SuperPOD
    HgxLarge,
}

/// The options of `serve`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Args)]
pub struct ServeArgs {
    /// The server's configuration file (TOML)
    #[arg(long, value_name = "PATH", conflicts_with = "dev")]
    pub config: Option<PathBuf>,

    /// The address the gRPC API listens on
    #[arg(long, value_name = "ADDR")]
    pub grpc_addr: Option<SocketAddr>,

    /// The address the REST API and the metrics listen on
    #[arg(long, value_name = "ADDR")]
    pub http_addr: Option<SocketAddr>,

    /// Run a development server: a cluster of a preset, bootstrapped
    /// on start, with no authentication
    #[arg(long)]
    pub dev: bool,

    /// The cluster the development server is bootstrapped with
    #[arg(long, value_enum, value_name = "NAME", requires = "dev")]
    pub preset: Option<Preset>,

    /// Run an agent beside the development server that answers for the
    /// hardware: workloads start, run and finish
    #[arg(long, requires = "dev")]
    pub agent: bool,

    /// Where the development server keeps its state: memory, or
    /// redb:PATH
    #[arg(long, value_name = "STORE", value_parser = parse_store, requires = "dev")]
    pub store: Option<Store>,

    /// The seed of the development server's agent
    #[arg(long, value_name = "N", value_parser = parse_seed, requires = "dev")]
    pub seed: Option<u64>,
}

// ---------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------

/// What a workload does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum Kind {
    /// A training job: a gang of ranks that start together
    Training,
    /// An inference service: replicas that run until withdrawn
    Inference,
}

/// What `submit --wait` waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum WaitFor {
    /// Until the workload runs
    Running,
    /// Until it has finished, been withdrawn or been rejected
    Finished,
}

/// The options of `submit`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Args)]
#[command(group = clap::ArgGroup::new("shape").multiple(true).conflicts_with("file"))]
pub struct SubmitArgs {
    /// The workload's file (YAML or JSON), or - for standard input
    #[arg(value_name = "FILE", value_parser = parse_input, required_unless_present = "name")]
    pub file: Option<Input>,

    /// The workload's ID
    #[arg(
        long,
        value_name = "ID",
        conflicts_with = "file",
        required_unless_present = "file"
    )]
    pub name: Option<WorkloadId>,

    /// The tenant it belongs to
    #[arg(
        long,
        value_name = "ID",
        conflicts_with = "file",
        required_unless_present = "file"
    )]
    pub tenant: Option<TenantId>,

    /// The project it belongs to
    #[arg(
        long,
        value_name = "ID",
        conflicts_with = "file",
        required_unless_present = "file"
    )]
    pub project: Option<ProjectId>,

    /// The queue it waits in
    #[arg(
        long,
        value_name = "ID",
        conflicts_with = "file",
        required_unless_present = "file"
    )]
    pub queue: Option<QueueId>,

    /// Its priority class
    #[arg(
        long,
        value_name = "NAME",
        conflicts_with = "file",
        required_unless_present = "file"
    )]
    pub class: Option<PriorityClassName>,

    /// The GPUs of a replica
    #[arg(
        long,
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..),
        conflicts_with = "file",
        required_unless_present = "file"
    )]
    pub gpus: Option<u32>,

    /// Tensor parallelism: the GPUs a rank's tensors are split over
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..), group = "shape")]
    pub tp: Option<u32>,

    /// Pipeline parallelism: the stages of a replica
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..), group = "shape")]
    pub pp: Option<u32>,

    /// What the workload does [default: training]
    #[arg(long, value_enum, value_name = "KIND", group = "shape")]
    pub kind: Option<Kind>,

    /// How many replicas
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..), group = "shape")]
    pub replicas: Option<u32>,

    /// How long it expects to run, such as 6h
    #[arg(long, value_name = "DUR", value_parser = parse_duration, group = "shape")]
    pub runtime: Option<Millis>,

    /// Hot spares to hold for every replica
    #[arg(long, value_name = "N", group = "shape")]
    pub spares_per: Option<u32>,

    /// Check the workload, and say where it would go, without handing
    /// it in
    #[arg(long, conflicts_with = "wait")]
    pub dry_run: bool,

    /// Wait until the workload is running, or has finished
    #[arg(long, value_enum, value_name = "STATE")]
    pub wait: Option<WaitFor>,

    /// How long to wait at the most, such as 10m [default: no limit]
    #[arg(long, value_name = "DUR", value_parser = parse_duration, requires = "wait")]
    pub timeout: Option<Millis>,
}

/// The arguments of `withdraw`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct WithdrawArgs {
    /// The workload
    #[arg(value_name = "ID")]
    pub id: WorkloadId,
}

/// The arguments of `resize`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct ResizeArgs {
    /// The workload
    #[arg(value_name = "ID")]
    pub id: WorkloadId,

    /// How many replicas it is to run
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub replicas: u32,
}

/// The subcommands of `get`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum GetCommand {
    /// A workload: its spec, where it stands and what it holds
    Workload(GetWorkloadArgs),
}

/// The arguments of `get workload`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct GetWorkloadArgs {
    /// The workload
    #[arg(value_name = "ID")]
    pub id: WorkloadId,
}

/// The subcommands of `list`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum ListCommand {
    /// Workloads, by ID
    Workloads(ListWorkloadsArgs),
}

/// Where a workload stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum Phase {
    /// It waits to be placed
    Pending,
    /// It holds GPUs
    Running,
    /// It has run to its end
    Finished,
    /// It was withdrawn
    Withdrawn,
    /// It was refused for good
    Rejected,
}

/// The options of `list workloads`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Args)]
pub struct ListWorkloadsArgs {
    /// Only those of this queue
    #[arg(long, value_name = "ID")]
    pub queue: Option<QueueId>,

    /// Only those of this tenant
    #[arg(long, value_name = "ID")]
    pub tenant: Option<TenantId>,

    /// Only those in these phases; again, or comma-separated, for more
    #[arg(long, value_enum, value_name = "PHASE", value_delimiter = ',')]
    pub phase: Vec<Phase>,

    /// At most this many [default: 100]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..), conflicts_with = "all")]
    pub limit: Option<u32>,

    /// All of them, however many
    #[arg(long)]
    pub all: bool,
}

/// What `watch` follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum Stream {
    /// What the scheduler tells the world: checkpoints, preemptions,
    /// releases
    Notices,
    /// What the scheduler decides: placements, reservations, rejections
    Decisions,
}

/// The arguments of `watch`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Args)]
pub struct WatchArgs {
    /// What to follow [default: both]
    #[arg(value_enum, value_name = "STREAM")]
    pub stream: Option<Stream>,

    /// Only what is about this workload
    #[arg(long, value_name = "ID")]
    pub workload: Option<WorkloadId>,

    /// Begin at this cycle, with what the server still holds of it
    /// [default: from now]
    #[arg(long, value_name = "N")]
    pub from_cycle: Option<u64>,
}

/// The arguments of `explain`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct ExplainArgs {
    /// The workload
    #[arg(value_name = "ID")]
    pub id: WorkloadId,
}

/// The arguments of `preview`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct PreviewArgs {
    /// The workload's file (YAML or JSON), or - for standard input
    #[arg(value_name = "FILE", value_parser = parse_input)]
    pub file: Input,
}

// ---------------------------------------------------------------------
// Cluster
// ---------------------------------------------------------------------

/// The subcommands of `cluster`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum ClusterCommand {
    /// The scheduler and its cluster: who leads, what waits, what is
    /// free
    Status,
}

/// The subcommands of `queue`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum QueueCommand {
    /// A queue: what waits, what runs, what it holds of its quota
    Status(QueueStatusArgs),
}

/// The arguments of `queue status`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct QueueStatusArgs {
    /// The queue
    #[arg(value_name = "QUEUE")]
    pub queue: QueueId,
}

/// A level of a topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum Level {
    /// The whole site
    Site,
    /// A fabric plane
    Plane,
    /// A group of spine switches
    SpineGroup,
    /// A leaf switch's domain: a scalable unit, a rail group
    Leaf,
    /// An NVLink domain: a node, or a rack
    NvlinkDomain,
    /// A node
    Node,
    /// A PCIe switch
    PcieSwitch,
    /// A GPU
    Gpu,
}

/// The subcommands of `topo`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum TopoCommand {
    /// Look at the server's topology: its domains, or one in full
    Inspect(InspectArgs),
    /// Export the server's topology as Graphviz, SVG or JSON
    Export(ExportArgs),
    /// Write the spec of a generated topology
    Generate(GenerateArgs),
    /// Check a topology spec, and say what it holds
    Validate(ValidateArgs),
}

/// The options of `topo inspect`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Args)]
pub struct InspectArgs {
    /// Only the domains of this level
    #[arg(long, value_enum, value_name = "LEVEL", conflicts_with = "domain")]
    pub level: Option<Level>,

    /// One domain in full: what is under it, its uplinks, what is free
    #[arg(long, value_name = "ID")]
    pub domain: Option<u32>,
}

/// What `topo export` writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum ExportFormat {
    /// Graphviz DOT
    Dot,
    /// SVG, drawn by Graphviz
    Svg,
    /// JSON
    Json,
}

/// How much of a topology a drawing shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum DrawLevel {
    /// The switches and the links between them
    Switches,
    /// The switches, and the NVLink domains in their blocks
    Domains,
    /// Every node and every NIC
    Full,
}

/// The options of `topo export`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct ExportArgs {
    /// What to write
    #[arg(long, value_enum, value_name = "FORMAT")]
    pub format: ExportFormat,

    /// How much of the topology to draw [default: domains]
    #[arg(long, value_enum, value_name = "LEVEL")]
    pub level: Option<DrawLevel>,

    /// Pick out an allocation: its NVLink domains filled, the links it
    /// crosses bold
    #[arg(long, value_name = "ALLOC")]
    pub highlight: Option<AllocationId>,

    /// The file to write [default: standard output]
    #[arg(short = 'o', long = "out", value_name = "FILE")]
    pub out: Option<PathBuf>,
}

/// A family of generated topologies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum Family {
    /// A k-ary fat tree of single-node NVLink domains
    FatTree,
    /// Scalable units of 8-GPU HGX nodes on a rail-optimised fabric
    HgxSuperpod,
    /// Scalable units of NVL72 racks, a rack to an NVLink domain
    Nvl72Su,
    /// Segments of nodes on two independent fabric planes
    DualPlane,
}

/// The arguments of `topo generate`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct GenerateArgs {
    /// The family
    #[arg(value_enum, value_name = "FAMILY")]
    pub family: Family,

    /// Parameters of the family, as key=value: num_sus=4
    #[arg(value_name = "PARAM", value_parser = parse_param)]
    pub params: Vec<Param>,

    /// The file to write [default: standard output]
    #[arg(short = 'o', long = "out", value_name = "FILE")]
    pub out: Option<PathBuf>,
}

/// The arguments of `topo validate`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct ValidateArgs {
    /// The spec (YAML or JSON), or - for standard input
    #[arg(value_name = "SPEC", value_parser = parse_input)]
    pub spec: Input,
}

// ---------------------------------------------------------------------
// Admin
// ---------------------------------------------------------------------

/// The subcommands of `admin`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum AdminCommand {
    /// Write a cluster into an empty store: its topology, tenancy and
    /// policy
    Bootstrap(BootstrapArgs),
    /// Set the health of components
    #[command(subcommand)]
    Health(HealthCommand),
    /// Inject faults
    #[command(subcommand)]
    Fault(FaultCommand),
    /// The scheduler's cycles
    #[command(subcommand)]
    Cycle(CycleCommand),
    /// Read and write the policy cycles run under
    #[command(subcommand)]
    Policy(PolicyCommand),
    /// List the allocations
    Allocations(AllocationsArgs),
    /// List the reservations
    Reservations,
    /// Write the scheduler's metrics, in the Prometheus text format
    Metrics,
}

/// The options of `admin bootstrap`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct BootstrapArgs {
    /// The topology spec (YAML or JSON)
    #[arg(long, value_name = "SPEC")]
    pub topology: PathBuf,

    /// The tenants, projects, queues and priority classes (YAML)
    #[arg(long, value_name = "FILE")]
    pub tenancy: PathBuf,

    /// The policy (TOML)
    #[arg(long, value_name = "FILE")]
    pub policy: PathBuf,
}

/// The health of a component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum Health {
    /// Fine
    Healthy,
    /// Possibly failing: avoided where possible
    Suspect,
    /// Working worse than it should: avoided where possible
    Degraded,
    /// Taken out of service
    Quarantined,
    /// Being repaired
    InRepair,
    /// Being tested after a repair
    BurnIn,
}

/// The subcommands of `admin health`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum HealthCommand {
    /// Set the health of a component
    Set(HealthSetArgs),
}

/// The options of `admin health set`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct HealthSetArgs {
    /// The component: gpu:12, nic:5, node:3, link:4, switch:2, plane:1,
    /// domain:7
    #[arg(long, value_name = "COMPONENT", value_parser = parse_component)]
    pub component: ComponentRef,

    /// Its health
    #[arg(long, value_enum, value_name = "STATE")]
    pub state: Health,

    /// Why, for people; again for more reasons
    #[arg(long, value_name = "TEXT")]
    pub reason: Vec<String>,
}

/// The subcommands of `admin fault`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum FaultCommand {
    /// Inject a fault: hardware fails, or is repaired
    #[command(subcommand)]
    Inject(InjectCommand),
}

/// The faults `admin fault inject` injects.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum InjectCommand {
    /// A GPU fails
    Gpu(InjectGpuArgs),
    /// A link goes down
    Link(InjectLinkArgs),
    /// A node goes down
    Node(InjectNodeArgs),
    /// A fabric plane goes down
    Plane(InjectPlaneArgs),
    /// A component is repaired
    Repair(InjectRepairArgs),
}

/// The arguments of `admin fault inject gpu`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct InjectGpuArgs {
    /// The GPU
    #[arg(value_name = "ID")]
    pub gpu: u32,

    /// The state it goes to [default: quarantined]
    #[arg(long, value_enum, value_name = "STATE")]
    pub state: Option<Health>,

    /// Why, for people
    #[arg(long, value_name = "TEXT")]
    pub reason: Option<String>,
}

/// The arguments of `admin fault inject link`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct InjectLinkArgs {
    /// The link
    #[arg(value_name = "ID")]
    pub link: u32,
}

/// The arguments of `admin fault inject node`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct InjectNodeArgs {
    /// The node
    #[arg(value_name = "ID")]
    pub node: u32,
}

/// The arguments of `admin fault inject plane`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct InjectPlaneArgs {
    /// The plane
    #[arg(value_name = "ID")]
    pub plane: u32,
}

/// The arguments of `admin fault inject repair`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct InjectRepairArgs {
    /// The component: gpu:12, nic:5, node:3, link:4, switch:2, plane:1,
    /// domain:7
    #[arg(value_name = "COMPONENT", value_parser = parse_component)]
    pub component: ComponentRef,
}

/// The subcommands of `admin cycle`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum CycleCommand {
    /// Ask for a cycle as soon as the minimum gap allows
    Trigger,
}

/// The subcommands of `admin policy`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum PolicyCommand {
    /// Write the policy cycles run under, as TOML
    Get,
    /// Store a new version of the policy
    Set(PolicySetArgs),
}

/// The arguments of `admin policy set`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct PolicySetArgs {
    /// The policy (TOML), or - for standard input
    #[arg(value_name = "FILE", value_parser = parse_input)]
    pub file: Input,

    /// Write it only if the store is still at this revision
    #[arg(long, value_name = "REV")]
    pub if_match: Option<u64>,
}

/// Where an allocation stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum AllocationStateArg {
    /// Committed: its GPUs are held
    Committed,
    /// Its fabric is programmed
    FabricReady,
    /// Its processes are bound
    Bound,
    /// It runs
    Running,
    /// It is being released
    Releasing,
    /// It has been released
    Released,
    /// It was rolled back before it ran
    RolledBack,
}

/// The options of `admin allocations`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Args)]
pub struct AllocationsArgs {
    /// Only those in these states; again, or comma-separated, for more
    #[arg(long, value_enum, value_name = "STATE", value_delimiter = ',')]
    pub state: Vec<AllocationStateArg>,
}

// ---------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------

/// A tag of the catalogue's scenarios.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum TagArg {
    /// Quick: for every change
    Smoke,
    /// Held to the regression baseline
    Regression,
    /// Large clusters
    Scale,
    /// Built to trap a scheduler
    Adversarial,
    /// Hardware fails
    Faults,
    /// Inference services
    Inference,
    /// Training jobs
    Training,
}

/// The subcommands of `sim`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum SimCommand {
    /// List the scenarios of the catalogue
    List(SimListArgs),
    /// Run a scenario, and report what it came to
    Run(SimRunArgs),
    /// Run a suite of scenarios
    Suite(SimSuiteArgs),
    /// Hold a suite to its regression baseline
    Gate(SimGateArgs),
    /// Run a scenario under policies side by side
    Compare(SimCompareArgs),
    /// Run a grid of scenarios, and their curves
    Sweep(SimSweepArgs),
    /// Find the most a cluster takes, the least it needs, or the faults
    /// it bears
    Capacity(SimCapacityArgs),
}

/// The options of `sim list`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Args)]
pub struct SimListArgs {
    /// Only those with this tag
    #[arg(long, value_enum, value_name = "TAG")]
    pub tag: Option<TagArg>,
}

/// The options of `sim run`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct SimRunArgs {
    /// The scenario: a name of the catalogue, or a file
    #[arg(value_name = "SCENARIO|NAME", value_parser = parse_target)]
    pub scenario: Target,

    /// The seed, in the place of the scenario's
    #[arg(long, value_name = "N", value_parser = parse_seed)]
    pub seed: Option<u64>,

    /// How long to run, in the place of the scenario's horizon, such as
    /// 6h
    #[arg(long, value_name = "DUR", value_parser = parse_duration)]
    pub horizon: Option<Millis>,

    /// Write the report, the samples and the event log into this
    /// directory
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,

    /// Stop at the first broken invariant
    #[arg(long)]
    pub fail_fast: bool,

    /// Watch the run in the terminal as it goes
    #[arg(long, hide = !cfg!(feature = "tui"))]
    pub viz: bool,

    /// Write a replay file of the run
    #[arg(long, value_name = "PATH")]
    pub replay_file: Option<PathBuf>,
}

/// The options of `sim suite`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct SimSuiteArgs {
    /// The suite: a name of the catalogue, or a file
    #[arg(value_name = "NAME|FILE", value_parser = parse_target)]
    pub suite: Target,

    /// How many runs at once [default: the machine's cores]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: Option<u32>,

    /// Write the suite's report into this directory
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
}

/// The options of `sim gate`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct SimGateArgs {
    /// The suite: a name of the catalogue, or a file
    #[arg(value_name = "SUITE", value_parser = parse_target)]
    pub suite: Target,

    /// The baseline to hold it to [default: the repository's]
    #[arg(long, value_name = "PATH")]
    pub baseline: Option<PathBuf>,

    /// Write what the suite came to as the new baseline
    #[arg(long, conflicts_with = "allow_stale")]
    pub update: bool,

    /// Hold the suite to a baseline of an older version all the same
    #[arg(long)]
    pub allow_stale: bool,
}

/// The options of `sim compare`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct SimCompareArgs {
    /// The scenario: a name of the catalogue, or a file
    #[arg(value_name = "SCENARIO", value_parser = parse_target)]
    pub scenario: Target,

    /// A variant: a name and the policy it runs, NAME=POLICY_FILE;
    /// again for more
    #[arg(long, value_name = "NAME=POLICY_FILE", value_parser = parse_variant, required = true)]
    pub variant: Vec<Variant>,

    /// How many seeds each variant is run with [default: 10]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub seeds: Option<u32>,
}

/// The arguments of `sim sweep`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct SimSweepArgs {
    /// The grid (YAML): a base scenario, its axes and its seeds
    #[arg(value_name = "GRID_FILE")]
    pub grid: PathBuf,
}

/// The arguments of `sim capacity`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct SimCapacityArgs {
    /// The study (YAML): a base scenario, a service level and what to
    /// search
    #[arg(value_name = "STUDY_FILE")]
    pub study: PathBuf,
}

/// The subcommands of `replay`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum ReplayCommand {
    /// Run a recorded simulation again, and check it does what it did
    Verify(ReplayFileArgs),
    /// Watch a recorded simulation in the terminal, and go back and
    /// forth in it
    #[command(hide = !cfg!(feature = "tui"))]
    View(ReplayFileArgs),
}

/// The argument of `replay verify` and `replay view`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct ReplayFileArgs {
    /// The replay file
    #[arg(value_name = "FILE")]
    pub file: PathBuf,
}

// ---------------------------------------------------------------------
// Other
// ---------------------------------------------------------------------

/// The subcommands of `config`.
#[derive(Clone, Debug, PartialEq, Eq, Subcommand)]
pub enum ConfigCommand {
    /// Show the profiles, and which is in use
    Show,
    /// Use a profile from now on
    Use(ConfigUseArgs),
    /// Set a setting of the profile in use
    Set(ConfigSetArgs),
    /// Write the path of the profiles file
    Path,
}

/// The argument of `config use`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct ConfigUseArgs {
    /// The profile
    // Its own ID: the global `--profile` has the field's name.
    #[arg(id = "profile_name", value_name = "PROFILE")]
    pub profile: String,
}

/// A setting of a profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum ConfigKey {
    /// The server's gRPC endpoint
    Endpoint,
    /// The file of the bearer token
    TokenFile,
    /// How output is written
    Output,
}

/// The arguments of `config set`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct ConfigSetArgs {
    /// The setting
    #[arg(value_enum, value_name = "KEY")]
    pub key: ConfigKey,

    /// Its value
    #[arg(value_name = "VALUE")]
    pub value: String,
}

/// A shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum)]
pub enum Shell {
    /// Bash
    Bash,
    /// Zsh
    Zsh,
    /// Fish
    Fish,
    /// PowerShell
    Powershell,
    /// Elvish
    Elvish,
}

/// The argument of `completions`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct CompletionsArgs {
    /// The shell to write the script for
    #[arg(value_enum, value_name = "SHELL")]
    pub shell: Shell,
}

/// The argument of `man`.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct ManArgs {
    /// The directory to write the pages into
    #[arg(value_name = "DIR")]
    pub dir: PathBuf,
}

// ---------------------------------------------------------------------
// The command, with its help
// ---------------------------------------------------------------------

/// The template of the root help: the commands are written by
/// [`command`] under their headings, in the place of clap's one list.
const ROOT_TEMPLATE: &str = "\
{about-with-newline}
{usage-heading} {usage}{after-help}
Options:
{options}";

/// The commands under their headings, as the root help lists them:
/// each heading, and under it each command with the first line of
/// its help.
fn grouped(cmd: &clap::Command) -> String {
    let width = GROUPS
        .iter()
        .flat_map(|(_, names)| names.iter())
        .map(|name| name.len())
        .max()
        .unwrap_or(0);
    let mut out = String::new();
    for (heading, names) in GROUPS {
        out.push_str(heading);
        out.push_str(":\n");
        for name in names {
            let about = cmd
                .find_subcommand(name)
                .and_then(clap::Command::get_about)
                .map(ToString::to_string)
                .unwrap_or_default();
            out.push_str(&format!("  {name:<width$}  {about}\n"));
        }
        out.push('\n');
    }
    out.push_str("Run 'topsched <COMMAND> --help' for the options of a command.\n");
    out
}

/// The command line as clap knows it: [`Cli`]'s, with the root help's
/// commands under their headings. What [`parse`] and the help use.
#[must_use]
pub fn command() -> clap::Command {
    let cmd = Cli::command();
    let groups = grouped(&cmd);
    cmd.help_template(ROOT_TEMPLATE).after_help(groups)
}

/// Reads `args` — the program's name first — as a command line.
///
/// # Errors
///
/// clap's error: a wrong command line, or `--help` or `--version`,
/// whose text is the error's.
pub fn parse<I, T>(args: I) -> Result<Cli, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let words: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let mut cmd = command();
    let matches = cmd.try_get_matches_from_mut(words.iter().cloned())?;
    let mut cli = Cli::from_arg_matches(&matches).map_err(|error| error.format(&mut cmd))?;
    cli.global.verbose = cli.global.verbose.max(verbosity(&words));
    Ok(cli)
}

/// How often `-v` is given, wherever it is: clap counts a global flag
/// at the level it is given last, so that `-v sim -v run` would count
/// one. Read from the words of a command line clap has taken, where
/// every `-v…` is the flag: none of the options takes a value that
/// begins with `-`.
fn verbosity(words: &[OsString]) -> u8 {
    let mut count: u32 = 0;
    for word in words.iter().skip(1) {
        let Some(word) = word.to_str() else {
            continue;
        };
        if word == "--" {
            break;
        }
        if word == "--verbose" {
            count += 1;
        } else if let Some(flags) = word.strip_prefix('-') {
            if !flags.is_empty() && !flags.starts_with('-') && flags.bytes().all(|b| b == b'v') {
                count += flags.len() as u32;
            }
        }
    }
    u8::try_from(count).unwrap_or(u8::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_groups_list_every_command_once() {
        let cmd = Cli::command();
        let listed: Vec<&str> = GROUPS
            .iter()
            .flat_map(|(_, names)| names.iter().copied())
            .collect();
        let mut sorted = listed.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), listed.len(), "a command twice");
        let commands: Vec<&str> = cmd.get_subcommands().map(clap::Command::get_name).collect();
        assert_eq!(
            listed, commands,
            "the groups are in the order of the commands"
        );
    }

    #[test]
    fn the_presets_are_the_runtimes() {
        use topsched_runtime::testing::ClusterPreset;
        let ours: Vec<String> = Preset::value_variants()
            .iter()
            .filter_map(|preset| preset.to_possible_value())
            .map(|value| value.get_name().to_owned())
            .collect();
        let theirs: Vec<String> = ClusterPreset::ALL
            .iter()
            .map(|preset| {
                serde_json::to_value(preset)
                    .ok()
                    .and_then(|value| value.as_str().map(str::to_owned))
                    .unwrap_or_default()
            })
            .collect();
        assert_eq!(ours, theirs);
    }

    #[test]
    fn a_duration_is_shown_in_its_largest_whole_unit() {
        let shown = [0, 1, 999, 1_000, 90_000, 3_600_000, 5_400_000, 172_800_000]
            .map(|ms| Millis(ms).to_string());
        assert_eq!(
            shown,
            ["0ms", "1ms", "999ms", "1s", "90s", "1h", "90m", "2d"]
        );
        for ms in [
            1,
            500,
            30_000,
            600_000,
            21_600_000,
            172_800_000,
            123_456_789,
        ] {
            assert_eq!(parse_duration(&Millis(ms).to_string()), Ok(Millis(ms)));
        }
    }
}
