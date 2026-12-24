//! The parse table: command lines, and what each is to be read as —
//! the exact command, or a usage error.
//!
//! The table is shared: `tests/interface.rs` holds the parser to it,
//! and `tests/exit_codes.rs` runs the binary on every line that is to
//! be refused.

#![allow(dead_code)]

use std::path::PathBuf;

use topsched_cli::cli::*;
use topsched_runtime::core::model::health::ComponentRef;
use topsched_runtime::core::model::ids::{DomainId, GpuId, NodeId};

/// What a command line is to be read as.
pub enum Expected {
    /// This command, with these global options.
    Parsed(Box<Cli>),
    /// A usage error, whose message has this in it.
    Refused(&'static str),
}

fn id<T: std::str::FromStr>(text: &str) -> T
where
    T::Err: std::fmt::Debug,
{
    text.parse().expect("an ID of the table")
}

fn file(path: &str) -> Input {
    Input::File(PathBuf::from(path))
}

fn ok(command: Command) -> Expected {
    Expected::Parsed(Box::new(Cli {
        global: GlobalOpts::default(),
        command,
    }))
}

fn with(global: GlobalOpts, command: Command) -> Expected {
    Expected::Parsed(Box::new(Cli { global, command }))
}

fn sim_run(scenario: Target) -> SimRunArgs {
    SimRunArgs {
        scenario,
        seed: None,
        horizon: None,
        out: None,
        fail_fast: false,
        viz: false,
        replay_file: None,
    }
}

fn inline_submit() -> SubmitArgs {
    SubmitArgs {
        name: Some(id("train-1")),
        tenant: Some(id("acme")),
        project: Some(id("research")),
        queue: Some(id("training")),
        class: Some(id("normal")),
        gpus: Some(8),
        ..SubmitArgs::default()
    }
}

const INLINE: &str =
    "--name train-1 --tenant acme --project research --queue training --class normal";

/// Every line of the table, as it is typed after `topsched`, with
/// what it is to be read as.
pub fn table() -> Vec<(String, Expected)> {
    use Expected::Refused;
    let rows: Vec<(String, Expected)> = vec![
        // -- serve ------------------------------------------------------
        ("serve".into(), ok(Command::Serve(ServeArgs::default()))),
        (
            "serve --config topsched.toml --grpc-addr 0.0.0.0:50051 --http-addr 127.0.0.1:8080".into(),
            ok(Command::Serve(ServeArgs {
                config: Some(PathBuf::from("topsched.toml")),
                grpc_addr: Some("0.0.0.0:50051".parse().unwrap()),
                http_addr: Some("127.0.0.1:8080".parse().unwrap()),
                ..ServeArgs::default()
            })),
        ),
        (
            "serve --dev --preset nvl72-two --agent --store redb:state.redb --seed 0x2a".into(),
            ok(Command::Serve(ServeArgs {
                dev: true,
                preset: Some(Preset::Nvl72Two),
                agent: true,
                store: Some(Store::Redb(PathBuf::from("state.redb"))),
                seed: Some(42),
                ..ServeArgs::default()
            })),
        ),
        (
            "serve --dev --store memory --seed 7".into(),
            ok(Command::Serve(ServeArgs {
                dev: true,
                store: Some(Store::Memory),
                seed: Some(7),
                ..ServeArgs::default()
            })),
        ),
        ("serve --preset hgx-su".into(), Refused("--dev")),
        ("serve --dev --config topsched.toml".into(), Refused("cannot be used with")),
        ("serve --dev --store redb:".into(), Refused("needs the path")),
        ("serve --dev --store disk".into(), Refused("not a store")),
        ("serve --grpc-addr localhost".into(), Refused("invalid socket address")),
        ("serve --dev --seed forty-two".into(), Refused("not a seed")),
        ("serve --dev --preset huge".into(), Refused("invalid value 'huge'")),
        // -- submit -----------------------------------------------------
        (
            "submit job.yaml".into(),
            ok(Command::Submit(Box::new(SubmitArgs {
                file: Some(file("job.yaml")),
                ..SubmitArgs::default()
            }))),
        ),
        (
            "submit - --dry-run".into(),
            ok(Command::Submit(Box::new(SubmitArgs {
                file: Some(Input::Stdin),
                dry_run: true,
                ..SubmitArgs::default()
            }))),
        ),
        (format!("submit {INLINE} --gpus 8"), ok(Command::Submit(Box::new(inline_submit())))),
        (
            format!(
                "submit {INLINE} --gpus 8 --tp 4 --pp 2 --kind inference --replicas 3 --runtime 6h \
                 --spares-per 1 --wait running --timeout 10m"
            ),
            ok(Command::Submit(Box::new(SubmitArgs {
                tp: Some(4),
                pp: Some(2),
                kind: Some(Kind::Inference),
                replicas: Some(3),
                runtime: Some(Millis(21_600_000)),
                spares_per: Some(1),
                wait: Some(WaitFor::Running),
                timeout: Some(Millis(600_000)),
                ..inline_submit()
            }))),
        ),
        (
            "submit job.yaml --wait finished".into(),
            ok(Command::Submit(Box::new(SubmitArgs {
                file: Some(file("job.yaml")),
                wait: Some(WaitFor::Finished),
                ..SubmitArgs::default()
            }))),
        ),
        ("submit".into(), Refused("required arguments were not provided")),
        ("submit job.yaml --name train-1".into(), Refused("cannot be used with")),
        (format!("submit {INLINE}"), Refused("--gpus <N>")),
        (format!("submit {INLINE} --gpus 0"), Refused("0 is not in 1..")),
        ("submit job.yaml --tp 2".into(), Refused("cannot be used with")),
        ("submit job.yaml --dry-run --wait running".into(), Refused("cannot be used with")),
        ("submit job.yaml --timeout 10m".into(), Refused("--wait <STATE>")),
        ("submit job.yaml --wait done".into(), Refused("invalid value 'done'")),
        ("submit job.yaml --wait running --timeout 10".into(), Refused("has no unit")),
        (
            "submit --tenant acme --project research --queue training --class normal --gpus 8".into(),
            Refused("--name <ID>"),
        ),
        (format!("submit {INLINE} --gpus 8 --kind serving"), Refused("invalid value 'serving'")),
        ("submit --name 'bad id' --tenant acme --project research --queue training --class normal --gpus 8".into(), Refused("invalid value 'bad id'")),
        // -- workloads --------------------------------------------------
        ("withdraw train-1".into(), ok(Command::Withdraw(WithdrawArgs { id: id("train-1") }))),
        (
            "resize svc-1 --replicas 4".into(),
            ok(Command::Resize(ResizeArgs {
                id: id("svc-1"),
                replicas: 4,
            })),
        ),
        ("withdraw".into(), Refused("<ID>")),
        ("resize svc-1".into(), Refused("--replicas <N>")),
        ("resize svc-1 --replicas 0".into(), Refused("0 is not in 1..")),
        (
            "get workload train-1".into(),
            ok(Command::Get(GetCommand::Workload(GetWorkloadArgs { id: id("train-1") }))),
        ),
        ("get workload".into(), Refused("<ID>")),
        ("get pod train-1".into(), Refused("unrecognized subcommand 'pod'")),
        (
            "list workloads".into(),
            ok(Command::List(ListCommand::Workloads(ListWorkloadsArgs::default()))),
        ),
        (
            "list workloads --queue training --tenant acme --phase pending,running --phase finished --limit 50"
                .into(),
            ok(Command::List(ListCommand::Workloads(ListWorkloadsArgs {
                queue: Some(id("training")),
                tenant: Some(id("acme")),
                phase: vec![Phase::Pending, Phase::Running, Phase::Finished],
                limit: Some(50),
                all: false,
            }))),
        ),
        (
            "list workloads --all".into(),
            ok(Command::List(ListCommand::Workloads(ListWorkloadsArgs {
                all: true,
                ..ListWorkloadsArgs::default()
            }))),
        ),
        ("list workloads --limit 5 --all".into(), Refused("cannot be used with")),
        ("list workloads --phase sleeping".into(), Refused("invalid value 'sleeping'")),
        ("list workloads --queue 'bad queue'".into(), Refused("invalid value")),
        ("watch".into(), ok(Command::Watch(WatchArgs::default()))),
        (
            "watch decisions --workload train-1 --from-cycle 120".into(),
            ok(Command::Watch(WatchArgs {
                stream: Some(Stream::Decisions),
                workload: Some(id("train-1")),
                from_cycle: Some(120),
            })),
        ),
        ("watch everything".into(), Refused("invalid value 'everything'")),
        ("watch --from-cycle -1".into(), Refused("unexpected argument '-1'")),
        ("explain train-1".into(), ok(Command::Explain(ExplainArgs { id: id("train-1") }))),
        ("preview -".into(), ok(Command::Preview(PreviewArgs { file: Input::Stdin }))),
        // -- cluster ----------------------------------------------------
        ("cluster status".into(), ok(Command::Cluster(ClusterCommand::Status))),
        (
            "queue status training".into(),
            ok(Command::Queue(QueueCommand::Status(QueueStatusArgs { queue: id("training") }))),
        ),
        (
            "topo inspect --level nvlink-domain".into(),
            ok(Command::Topo(TopoCommand::Inspect(InspectArgs {
                level: Some(Level::NvlinkDomain),
                domain: None,
            }))),
        ),
        (
            "topo inspect --domain 7".into(),
            ok(Command::Topo(TopoCommand::Inspect(InspectArgs {
                level: None,
                domain: Some(7),
            }))),
        ),
        ("topo inspect --level rack".into(), Refused("invalid value 'rack'")),
        ("topo inspect --level leaf --domain 3".into(), Refused("cannot be used with")),
        (
            "topo export --format dot --level switches --highlight alloc-1 -o cluster.dot".into(),
            ok(Command::Topo(TopoCommand::Export(ExportArgs {
                format: ExportFormat::Dot,
                level: Some(DrawLevel::Switches),
                highlight: Some(id("alloc-1")),
                out: Some(PathBuf::from("cluster.dot")),
            }))),
        ),
        (
            "topo export --format json --out t.json".into(),
            ok(Command::Topo(TopoCommand::Export(ExportArgs {
                format: ExportFormat::Json,
                level: None,
                highlight: None,
                out: Some(PathBuf::from("t.json")),
            }))),
        ),
        ("topo export --level full".into(), Refused("--format <FORMAT>")),
        ("topo export --format png".into(), Refused("invalid value 'png'")),
        (
            "topo generate hgx-superpod num_sus=4 nodes_per_su=16 -o hgx.yaml".into(),
            ok(Command::Topo(TopoCommand::Generate(GenerateArgs {
                family: Family::HgxSuperpod,
                params: vec![
                    Param {
                        key: "num_sus".into(),
                        value: "4".into(),
                    },
                    Param {
                        key: "nodes_per_su".into(),
                        value: "16".into(),
                    },
                ],
                out: Some(PathBuf::from("hgx.yaml")),
            }))),
        ),
        ("topo generate torus".into(), Refused("invalid value 'torus'")),
        ("topo generate fat-tree k".into(), Refused("not a parameter")),
        ("topo generate fat-tree k=".into(), Refused("has no value")),
        (
            "topo validate spec.yaml".into(),
            ok(Command::Topo(TopoCommand::Validate(ValidateArgs { spec: file("spec.yaml") }))),
        ),
        // -- admin ------------------------------------------------------
        (
            "admin bootstrap --topology t.yaml --tenancy tenancy.yaml --policy p.toml".into(),
            ok(Command::Admin(AdminCommand::Bootstrap(BootstrapArgs {
                topology: PathBuf::from("t.yaml"),
                tenancy: PathBuf::from("tenancy.yaml"),
                policy: PathBuf::from("p.toml"),
            }))),
        ),
        ("admin bootstrap --topology t.yaml --policy p.toml".into(), Refused("--tenancy <FILE>")),
        (
            "admin health set --component gpu:12 --state quarantined --reason ecc --reason xid-79"
                .into(),
            ok(Command::Admin(AdminCommand::Health(HealthCommand::Set(HealthSetArgs {
                component: ComponentRef::Gpu(GpuId::new(12)),
                state: Health::Quarantined,
                reason: vec!["ecc".into(), "xid-79".into()],
            })))),
        ),
        (
            "admin health set --component domain/7 --state in-repair".into(),
            ok(Command::Admin(AdminCommand::Health(HealthCommand::Set(HealthSetArgs {
                component: ComponentRef::Domain(DomainId::new(7)),
                state: Health::InRepair,
                reason: Vec::new(),
            })))),
        ),
        ("admin health set --component gpu12 --state healthy".into(), Refused("not a component")),
        ("admin health set --component disk:1 --state healthy".into(), Refused("not a kind of component")),
        ("admin health set --component gpu:12 --state sick".into(), Refused("invalid value 'sick'")),
        (
            "admin fault inject gpu 3 --state degraded --reason slow".into(),
            ok(Command::Admin(AdminCommand::Fault(FaultCommand::Inject(InjectCommand::Gpu(
                InjectGpuArgs {
                    gpu: 3,
                    state: Some(Health::Degraded),
                    reason: Some("slow".into()),
                },
            ))))),
        ),
        (
            "admin fault inject link 4".into(),
            ok(Command::Admin(AdminCommand::Fault(FaultCommand::Inject(InjectCommand::Link(
                InjectLinkArgs { link: 4 },
            ))))),
        ),
        (
            "admin fault inject node 2".into(),
            ok(Command::Admin(AdminCommand::Fault(FaultCommand::Inject(InjectCommand::Node(
                InjectNodeArgs { node: 2 },
            ))))),
        ),
        (
            "admin fault inject plane 1".into(),
            ok(Command::Admin(AdminCommand::Fault(FaultCommand::Inject(InjectCommand::Plane(
                InjectPlaneArgs { plane: 1 },
            ))))),
        ),
        (
            "admin fault inject repair node:3".into(),
            ok(Command::Admin(AdminCommand::Fault(FaultCommand::Inject(InjectCommand::Repair(
                InjectRepairArgs {
                    component: ComponentRef::Node(NodeId::new(3)),
                },
            ))))),
        ),
        ("admin fault inject gpu x".into(), Refused("invalid value 'x'")),
        ("admin fault inject repair gpu".into(), Refused("not a component")),
        ("admin fault inject switch 2".into(), Refused("unrecognized subcommand 'switch'")),
        ("admin cycle trigger".into(), ok(Command::Admin(AdminCommand::Cycle(CycleCommand::Trigger)))),
        ("admin policy get".into(), ok(Command::Admin(AdminCommand::Policy(PolicyCommand::Get)))),
        (
            "admin policy set policy.toml --if-match 17".into(),
            ok(Command::Admin(AdminCommand::Policy(PolicyCommand::Set(PolicySetArgs {
                file: file("policy.toml"),
                if_match: Some(17),
            })))),
        ),
        ("admin policy set".into(), Refused("<FILE>")),
        (
            "admin allocations --state running,bound".into(),
            ok(Command::Admin(AdminCommand::Allocations(AllocationsArgs {
                state: vec![AllocationStateArg::Running, AllocationStateArg::Bound],
            }))),
        ),
        ("admin allocations --state lost".into(), Refused("invalid value 'lost'")),
        ("admin reservations".into(), ok(Command::Admin(AdminCommand::Reservations))),
        ("admin metrics".into(), ok(Command::Admin(AdminCommand::Metrics))),
        // -- sim --------------------------------------------------------
        (
            "sim list --tag smoke".into(),
            ok(Command::Sim(SimCommand::List(SimListArgs { tag: Some(TagArg::Smoke) }))),
        ),
        (
            "sim run nvl72-mixed --seed 42 --horizon 6h --out runs/a --fail-fast --viz --replay-file a.replay.json"
                .into(),
            ok(Command::Sim(SimCommand::Run(SimRunArgs {
                seed: Some(42),
                horizon: Some(Millis(21_600_000)),
                out: Some(PathBuf::from("runs/a")),
                fail_fast: true,
                viz: true,
                replay_file: Some(PathBuf::from("a.replay.json")),
                ..sim_run(Target::Name("nvl72-mixed".into()))
            }))),
        ),
        (
            "sim run scenarios/hgx-busy.yaml".into(),
            ok(Command::Sim(SimCommand::Run(sim_run(Target::File(PathBuf::from(
                "scenarios/hgx-busy.yaml",
            )))))),
        ),
        (
            "sim run mine.yml".into(),
            ok(Command::Sim(SimCommand::Run(sim_run(Target::File(PathBuf::from("mine.yml")))))),
        ),
        ("sim run".into(), Refused("<SCENARIO|NAME>")),
        ("sim run x --horizon 1.5h".into(), Refused("is not a unit of time")),
        ("sim run x --horizon 5w".into(), Refused("'w' is not a unit of time")),
        (
            "sim suite smoke --threads 4 --out reports".into(),
            ok(Command::Sim(SimCommand::Suite(SimSuiteArgs {
                suite: Target::Name("smoke".into()),
                threads: Some(4),
                out: Some(PathBuf::from("reports")),
            }))),
        ),
        ("sim suite smoke --threads 0".into(), Refused("0 is not in 1..")),
        (
            "sim gate regression --baseline b.json --update".into(),
            ok(Command::Sim(SimCommand::Gate(SimGateArgs {
                suite: Target::Name("regression".into()),
                baseline: Some(PathBuf::from("b.json")),
                update: true,
                allow_stale: false,
            }))),
        ),
        ("sim gate regression --update --allow-stale".into(), Refused("cannot be used with")),
        (
            "sim compare nvl72-mixed --variant blind=policies/blind.toml --variant packed=p.toml --seeds 5"
                .into(),
            ok(Command::Sim(SimCommand::Compare(SimCompareArgs {
                scenario: Target::Name("nvl72-mixed".into()),
                variant: vec![
                    Variant {
                        name: "blind".into(),
                        policy: PathBuf::from("policies/blind.toml"),
                    },
                    Variant {
                        name: "packed".into(),
                        policy: PathBuf::from("p.toml"),
                    },
                ],
                seeds: Some(5),
            }))),
        ),
        ("sim compare nvl72-mixed".into(), Refused("--variant <NAME=POLICY_FILE>")),
        ("sim compare nvl72-mixed --variant blind".into(), Refused("not a variant")),
        ("sim compare nvl72-mixed --variant Blind=p.toml".into(), Refused("not a name for a variant")),
        (
            "sim sweep grid.yaml".into(),
            ok(Command::Sim(SimCommand::Sweep(SimSweepArgs { grid: PathBuf::from("grid.yaml") }))),
        ),
        (
            "sim capacity study.yaml".into(),
            ok(Command::Sim(SimCommand::Capacity(SimCapacityArgs {
                study: PathBuf::from("study.yaml"),
            }))),
        ),
        ("sim bench".into(), Refused("unrecognized subcommand 'bench'")),
        // -- replay -----------------------------------------------------
        (
            "replay verify run.replay.json".into(),
            ok(Command::Replay(ReplayCommand::Verify(ReplayFileArgs {
                file: PathBuf::from("run.replay.json"),
            }))),
        ),
        (
            "replay view run.replay.json".into(),
            ok(Command::Replay(ReplayCommand::View(ReplayFileArgs {
                file: PathBuf::from("run.replay.json"),
            }))),
        ),
        ("replay verify".into(), Refused("<FILE>")),
        // -- other ------------------------------------------------------
        ("config show".into(), ok(Command::Config(ConfigCommand::Show))),
        (
            "config use staging".into(),
            ok(Command::Config(ConfigCommand::Use(ConfigUseArgs { profile: "staging".into() }))),
        ),
        (
            "config set endpoint http://10.0.0.7:50051".into(),
            ok(Command::Config(ConfigCommand::Set(ConfigSetArgs {
                key: ConfigKey::Endpoint,
                value: "http://10.0.0.7:50051".into(),
            }))),
        ),
        ("config set colour red".into(), Refused("invalid value 'colour'")),
        ("config path".into(), ok(Command::Config(ConfigCommand::Path))),
        (
            "completions zsh".into(),
            ok(Command::Completions(CompletionsArgs { shell: Shell::Zsh })),
        ),
        ("completions tcsh".into(), Refused("invalid value 'tcsh'")),
        ("man ./man".into(), ok(Command::Man(ManArgs { dir: PathBuf::from("./man") }))),
        ("version".into(), ok(Command::Version)),
        ("version extra".into(), Refused("unexpected argument 'extra'")),
        // -- the global options -----------------------------------------
        (
            "--endpoint https://sched.example:443 --token-file tok --profile prod --output json --no-color -vv cluster status"
                .into(),
            with(
                GlobalOpts {
                    endpoint: Some("https://sched.example:443".into()),
                    token_file: Some(PathBuf::from("tok")),
                    profile: Some("prod".into()),
                    output: Output::Json,
                    no_color: true,
                    quiet: false,
                    verbose: 2,
                },
                Command::Cluster(ClusterCommand::Status),
            ),
        ),
        (
            "cluster status --output yaml -q".into(),
            with(
                GlobalOpts {
                    output: Output::Yaml,
                    quiet: true,
                    ..GlobalOpts::default()
                },
                Command::Cluster(ClusterCommand::Status),
            ),
        ),
        ("--output xml cluster status".into(), Refused("invalid value 'xml'")),
        ("-q -v cluster status".into(), Refused("cannot be used with")),
        ("--endpoint localhost:50051 cluster status".into(), Refused("write it with its scheme")),
        ("--endpoint http:// cluster status".into(), Refused("names no host")),
        ("".into(), Refused("Usage: topsched")),
        ("frobnicate".into(), Refused("unrecognized subcommand 'frobnicate'")),
    ];
    rows
}

/// A line of the table, as the words a shell would hand over: split
/// at spaces, with what is between single quotes kept as one word.
pub fn words(line: &str) -> Vec<String> {
    let mut words = vec!["topsched".to_owned()];
    let mut word = String::new();
    let mut quoted = false;
    let mut any = false;
    for c in line.chars() {
        match c {
            '\'' => {
                quoted = !quoted;
                any = true;
            }
            ' ' if !quoted => {
                if any || !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
                any = false;
            }
            c => {
                word.push(c);
                any = true;
            }
        }
    }
    if any || !word.is_empty() {
        words.push(word);
    }
    words
}
