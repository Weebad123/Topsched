//! The schema mirrors the core: every field of every core type the API
//! carries, every variant of every core enum, by name, number, type,
//! label and presence.
//!
//! The core values below are built with every field set: every `Option`
//! is `Some` and every list holds an element, since a `None` cannot show
//! what it would hold. One value is built for every variant of every
//! enum; for an enum that is not `#[non_exhaustive]`, a `match` in
//! `variants!` stops this file from compiling the day the core gains a
//! variant the list does not have.
//!
//! The checker itself is tested last, on copies of the schema broken one
//! way at a time: each must be reported, exactly.

mod mirror;
mod schema;

use std::collections::{BTreeMap, BTreeSet};

use prost_types::FileDescriptorSet;
use topsched_cycle::topsched_admission::queue::CheckState;
use topsched_cycle::topsched_placement::{ScoreBreakdown, ScoreTerm};
use topsched_cycle::{DecisionKind, DecisionRecord, Notice, Signal};
use topsched_model::allocation::{
    Allocation, AllocationState, BandwidthReservation, IsolationClaim, PartitionClaim,
    RankAssignment,
};
use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, PlacementBias, Preferences,
    SparePolicy,
};
use topsched_model::gpu::{GpuModel, GpuSlice, GpuSpec, MigProfile};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability, RiskScore};
use topsched_model::ids::{
    Attempt, DomainId, DurationMs, Epoch, GpuId, LinkId, NicId, NodeId, PlaneId, RailId, Revision,
    SwitchId, Timestamp,
};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::reservation::{BackfillWindow, DomainClaim, Reservation, ReservationState};
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::tenancy::{PriorityClass, Project, Queue, Quota, Tenant};
use topsched_model::topology::{
    Domain, Endpoint, Gpu, Link, LinkKind, Nic, Node, Switch, SwitchRole, TopologyLevel,
};
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_topology::generators::{
    DualPlaneParams, FabricParams, FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};
use topsched_topology::spec::{
    DomainSpec, GpuSpecEntry, LinkSpec, NicSpec, NodeSpec, SwitchSpec, TopologySpec,
};

use mirror::{record, Checker, Shape, NOT_MIRRORS};

/// The files that mirror the core. The two of services hold requests and
/// responses, which mirror nothing.
const FILES: [&str; 3] = [
    "topsched/v1/state.proto",
    "topsched/v1/topology.proto",
    "topsched/v1/workload.proto",
];

// ---------------------------------------------------------------------
// Every variant of every enum
// ---------------------------------------------------------------------

/// The listed variants of an enum, after a `match` that lists them again
/// with no wildcard: a variant the core gains and the list lacks is a
/// compile error here.
macro_rules! variants {
    ($ty:ident: $($variant:ident),+ $(,)?) => {{
        let all = vec![$($ty::$variant),+];
        for value in &all {
            match value {
                $($ty::$variant)|+ => {}
            }
        }
        all
    }};
}

fn records<T: serde::Serialize>(values: &[T]) -> Vec<Shape> {
    values.iter().map(record).collect()
}

fn unit_enums() -> Vec<(&'static str, Vec<Shape>)> {
    vec![
        (
            "SwitchRole",
            records(&variants!(SwitchRole: Leaf, Spine, Core, NvSwitch)),
        ),
        (
            "LinkKind",
            records(&variants!(LinkKind: Nvlink, Infiniband, Ethernet, Pcie)),
        ),
        (
            "HealthState",
            records(
                &variants!(HealthState: Healthy, Suspect, Degraded, Quarantined, InRepair, BurnIn),
            ),
        ),
        (
            "Placeability",
            records(&variants!(Placeability: Placeable, Avoid, Excluded)),
        ),
        (
            "ParallelDim",
            records(&variants!(ParallelDim: Tensor, Pipeline, Data, Expert, Context)),
        ),
        (
            "Collective",
            records(
                &variants!(Collective: AllReduce, AllGather, ReduceScatter, AllToAll, PointToPoint),
            ),
        ),
        (
            "IsolationLevel",
            records(&variants!(IsolationLevel: Shared, ExclusiveNode, ExclusiveNvlinkDomain)),
        ),
        (
            "PlacementBias",
            records(&variants!(PlacementBias: Pack, Spread)),
        ),
        (
            "WorkloadKind",
            records(&variants!(WorkloadKind: Training, Inference, Batch, Interactive)),
        ),
        (
            "TopologyLevel",
            records(&variants!(
                TopologyLevel: Site, Plane, SpineGroup, Leaf, NvlinkDomain, Node, PcieSwitch, Gpu
            )),
        ),
        // `#[non_exhaustive]`: the core's own list stands in for a match.
        ("ReasonCode", records(&ReasonCode::ALL)),
        (
            "AllocationState",
            records(&variants!(
                AllocationState: Committed, FabricReady, Bound, Running, Releasing, Released,
                RolledBack
            )),
        ),
        (
            "ReservationState",
            records(&variants!(ReservationState: Active, Consumed, Expired, Cancelled)),
        ),
        (
            "ScoreTerm",
            records(&variants!(
                ScoreTerm: Hops, OversubCrossings, Fragmentation, HealthRisk, RailMisalignment,
                Spread, Perf
            )),
        ),
        (
            "DecisionKind",
            records(&variants!(
                DecisionKind: Placed, Pending, Rejected, Reserved, Backfilled, PreemptionPlanned,
                PreemptionExecuted, RolledBack, Released, Resized, SpareSwapped, Withdrawn,
                LifecycleAdvanced
            )),
        ),
    ]
}

fn at(millis: u64) -> Timestamp {
    Timestamp::from_millis(millis)
}

fn h100() -> GpuSpec {
    GpuSpec::new(GpuModel::H100Sxm, 81_920, 7_200_000, true).unwrap()
}

fn mig() -> MigProfile {
    MigProfile::new("1g.10gb", 1, 10_240).unwrap()
}

fn label_selector() -> DomainSelector {
    DomainSelector::ByLabel {
        level: TopologyLevel::Leaf,
        key: "rack".into(),
        value: "r12".into(),
    }
}

fn labels() -> BTreeMap<String, String> {
    BTreeMap::from([("rack".to_owned(), "r12".to_owned())])
}

/// `GpuModel` is `#[non_exhaustive]`, so no match can prove this list
/// whole; `KnownGpuModel` is checked against it value by value instead.
fn gpu_models() -> Vec<GpuModel> {
    vec![
        GpuModel::H100Sxm,
        GpuModel::H200Sxm,
        GpuModel::B200,
        GpuModel::Gb200,
        GpuModel::B300,
        GpuModel::other("mi300x").unwrap(),
    ]
}

fn data_enums() -> Vec<(&'static str, Vec<Shape>)> {
    let endpoints = vec![
        Endpoint::Gpu(GpuId::new(1)),
        Endpoint::Nic(NicId::new(2)),
        Endpoint::Switch(SwitchId::new(3)),
    ];
    for endpoint in &endpoints {
        match endpoint {
            Endpoint::Gpu(_) | Endpoint::Nic(_) | Endpoint::Switch(_) => {}
        }
    }
    let components = vec![
        ComponentRef::Gpu(GpuId::new(1)),
        ComponentRef::Nic(NicId::new(2)),
        ComponentRef::Node(NodeId::new(3)),
        ComponentRef::Link(LinkId::new(4)),
        ComponentRef::Switch(SwitchId::new(5)),
        ComponentRef::Plane(PlaneId::new(6)),
        ComponentRef::Domain(DomainId::new(7)),
    ];
    for component in &components {
        match component {
            ComponentRef::Gpu(_)
            | ComponentRef::Nic(_)
            | ComponentRef::Node(_)
            | ComponentRef::Link(_)
            | ComponentRef::Switch(_)
            | ComponentRef::Plane(_)
            | ComponentRef::Domain(_) => {}
        }
    }
    let selectors = vec![
        GpuSelector::Model(GpuModel::B200),
        GpuSelector::AnyOf(BTreeSet::from([GpuModel::H100Sxm, GpuModel::H200Sxm])),
        GpuSelector::MinMemory { mib: 81_920 },
    ];
    for selector in &selectors {
        match selector {
            GpuSelector::Model(_) | GpuSelector::AnyOf(_) | GpuSelector::MinMemory { .. } => {}
        }
    }
    let slices = vec![GpuSlice::Whole, GpuSlice::Mig(mig())];
    for slice in &slices {
        match slice {
            GpuSlice::Whole | GpuSlice::Mig(_) => {}
        }
    }
    let domains = vec![DomainSelector::ById(DomainId::new(9)), label_selector()];
    for domain in &domains {
        match domain {
            DomainSelector::ById(_) | DomainSelector::ByLabel { .. } => {}
        }
    }
    let generators = vec![
        GeneratorSpec::FatTree(FatTreeParams::default()),
        GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
        GeneratorSpec::Nvl72Su(Nvl72SuParams::default()),
        GeneratorSpec::DualPlane(DualPlaneParams::default()),
    ];
    for generator in &generators {
        match generator {
            GeneratorSpec::FatTree(_)
            | GeneratorSpec::HgxSuperpod(_)
            | GeneratorSpec::Nvl72Su(_)
            | GeneratorSpec::DualPlane(_) => {}
        }
    }
    let specs = vec![
        TopologySpec::Generated {
            generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
        },
        explicit_topology(),
    ];
    for spec in &specs {
        match spec {
            TopologySpec::Generated { .. } | TopologySpec::Explicit { .. } => {}
        }
    }
    let isolations = vec![
        IsolationClaim::IbPartition { pkey: 0x8001 },
        IsolationClaim::TenantNetwork { vni: 5_001 },
    ];
    for isolation in &isolations {
        match isolation {
            IsolationClaim::IbPartition { .. } | IsolationClaim::TenantNetwork { .. } => {}
        }
    }
    // A unit enum in the core; a oneof of empty messages on the wire.
    let checks = variants!(CheckState: Pending, Ready, Rejected);
    let notices = notices();
    for notice in &notices {
        match notice {
            Notice::CheckpointRequested { .. }
            | Notice::PreemptRequested { .. }
            | Notice::ReleaseRequested { .. }
            | Notice::RebindRequired { .. }
            | Notice::ReservationCreated(_)
            | Notice::Warning { .. } => {}
        }
    }
    vec![
        ("IsolationClaim", records(&isolations)),
        ("CheckState", records(&checks)),
        ("Signal", records(&signals())),
        ("Notice", records(&notices)),
        ("GpuModel", records(&gpu_models())),
        ("Endpoint", records(&endpoints)),
        ("ComponentRef", records(&components)),
        ("GpuSelector", records(&selectors)),
        ("GpuSlice", records(&slices)),
        ("DomainSelector", records(&domains)),
        ("GeneratorSpec", records(&generators)),
        ("TopologySpec", records(&specs)),
    ]
}

/// `Signal` is `#[non_exhaustive]`, so no match can prove this list whole;
/// `the_list_of_signals_is_the_cores` reads the core's source instead.
fn signals() -> Vec<Signal> {
    let allocation = || "alloc-7".parse().unwrap();
    let workload = || "train-llm".parse().unwrap();
    vec![
        Signal::FabricReady {
            allocation: allocation(),
        },
        Signal::FabricFailed {
            allocation: allocation(),
            detail: "pkey table full".into(),
        },
        Signal::Bound {
            allocation: allocation(),
        },
        Signal::BindFailed {
            allocation: allocation(),
            detail: "node gone".into(),
        },
        Signal::Started {
            allocation: allocation(),
        },
        Signal::JobFinished {
            workload: workload(),
        },
        Signal::ReleaseConfirmed {
            allocation: allocation(),
        },
        Signal::CheckpointAck {
            workload: workload(),
        },
        Signal::Withdraw {
            workload: workload(),
        },
        Signal::AdmissionCheck {
            workload: workload(),
            check: "budget".into(),
            state: CheckState::Ready,
        },
        Signal::SpareSwap {
            allocation: allocation(),
            failed_gpu: GpuId::new(7),
        },
        Signal::ScaleReplicas {
            workload: workload(),
            replicas: 4,
        },
    ]
}

fn reason() -> Reason {
    Reason::new(ReasonCode::NoNvlinkDomainFits)
        .at_level(TopologyLevel::NvlinkDomain)
        .in_domain(DomainId::new(4))
        .with_detail("72 asked, 64 free")
}

fn notices() -> Vec<Notice> {
    vec![
        Notice::CheckpointRequested {
            workload: "train-llm".parse().unwrap(),
            deadline: at(1_765_152_060_000),
            reason: reason(),
        },
        Notice::PreemptRequested {
            victim: "batch-9".parse().unwrap(),
            allocation: "alloc-7".parse().unwrap(),
            requester: "train-llm".parse().unwrap(),
            deadline: at(1_765_152_060_000),
        },
        Notice::ReleaseRequested {
            allocation: "alloc-7".parse().unwrap(),
        },
        Notice::RebindRequired {
            allocation: "alloc-7".parse().unwrap(),
            added: vec![GpuId::new(9)],
            removed: vec![GpuId::new(7)],
        },
        Notice::ReservationCreated("resv-3".parse().unwrap()),
        Notice::Warning {
            code: "unknown-allocation".into(),
            detail: "a signal named alloc-0, which is not there".into(),
        },
    ]
}

fn score() -> ScoreBreakdown {
    let mut score = ScoreBreakdown::new();
    score.add(ScoreTerm::Hops, 4, 10);
    score.add(ScoreTerm::Fragmentation, 2, 5);
    score
}

fn allocation() -> Allocation {
    Allocation::new(
        "alloc-7".parse().unwrap(),
        "train-llm".parse().unwrap(),
        Attempt::new(2),
        Epoch::new(5),
        vec![
            RankAssignment {
                rank: 0,
                role: "worker".into(),
                gpu: GpuId::new(7),
                nic: Some(NicId::new(2)),
            },
            RankAssignment {
                rank: 1,
                role: "worker".into(),
                gpu: GpuId::new(8),
                nic: Some(NicId::new(3)),
            },
        ],
        vec![PartitionClaim::new(DomainId::new(4), vec![GpuId::new(7), GpuId::new(8)]).unwrap()],
        Some(IsolationClaim::IbPartition { pkey: 0x8001 }),
        vec![BandwidthReservation::new(LinkId::new(4), 100_000).unwrap()],
        vec![GpuId::new(9)],
        AllocationState::Running,
    )
    .unwrap()
}

// ---------------------------------------------------------------------
// Every struct, with every field set
// ---------------------------------------------------------------------

fn explicit_topology() -> TopologySpec {
    TopologySpec::Explicit {
        domains: vec![DomainSpec {
            name: "leaf0".into(),
            level: TopologyLevel::Leaf,
            parent: Some("site".into()),
            labels: labels(),
        }],
        nodes: vec![NodeSpec {
            name: "node0".into(),
            domain: "node0".into(),
        }],
        gpus: vec![GpuSpecEntry {
            name: Some("gpu0".into()),
            node: "node0".into(),
            spec: h100(),
            nvlink_domain: "nvl0".into(),
            pcie_switch: "node0/pcie0".into(),
            numa_node: 1,
        }],
        nics: vec![NicSpec {
            name: "nic0".into(),
            node: "node0".into(),
            rail: 3,
            plane: 1,
            pcie_switch: "node0/pcie0".into(),
            numa_node: 1,
            bandwidth_mbps: 400_000,
        }],
        switches: vec![SwitchSpec {
            name: "leaf0-sw".into(),
            role: SwitchRole::Leaf,
            plane: Some(1),
            domain: "leaf0".into(),
        }],
        links: vec![LinkSpec {
            a: "nic:nic0".into(),
            b: "switch:leaf0-sw".into(),
            kind: LinkKind::Infiniband,
            bandwidth_mbps: 400_000,
            oversubscription_bp: 20_000,
        }],
    }
}

fn workload() -> Workload {
    let shape = ParallelismShape::new(2, 1, 2, 1, 1).unwrap();
    let comm = CommProfile::new(BTreeMap::from([(
        ParallelDim::Tensor,
        CommEntry {
            collective: Collective::AllReduce,
            bytes_per_step: 1 << 20,
        },
    )]));
    Workload::new(
        "train-llm".parse().unwrap(),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        "training".parse().unwrap(),
        "normal".parse().unwrap(),
        WorkloadKind::Training,
        vec![RoleSet::new("worker", 2, 2, Some(shape), Some(comm)).unwrap()],
        Constraints::new(
            GpuSelector::Model(GpuModel::H100Sxm),
            GpuSlice::Mig(mig()),
            vec![DomainSelector::ById(DomainId::new(4))],
            vec![label_selector()],
            Some(PlaneId::new(1)),
            IsolationLevel::Shared,
            Some(TopologyLevel::Node),
            Some("535.104".into()),
        ),
        Preferences {
            bias: PlacementBias::Spread,
            preferred_domains: vec![DomainSelector::ById(DomainId::new(5))],
            max_oversubscribed_crossings: Some(2),
        },
        SparePolicy::new(Some((1, 64))).unwrap(),
        LifecyclePolicy::new(
            true,
            DurationMs::from_millis(60_000),
            Some(1),
            Some(4),
            Some(DurationMs::from_millis(3_600_000)),
        )
        .unwrap(),
        at(1_765_152_000_000),
    )
    .unwrap()
}

fn queue() -> Queue {
    let of = |gpus| BTreeMap::from([(GpuModel::H100Sxm, gpus)]);
    Queue::new(
        "training".parse().unwrap(),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        10,
        Quota::new(of(64), of(128)).unwrap(),
        vec!["normal".parse().unwrap(), "high".parse().unwrap()],
        Some("pool".into()),
    )
    .unwrap()
}

/// `(proto message, core value)`: every core struct the API carries,
/// whether on its own or inside another.
fn structs() -> Vec<(&'static str, Shape)> {
    vec![
        ("GpuSpec", record(&h100())),
        ("MigProfile", record(&mig())),
        (
            "Domain",
            record(
                &Domain::new(
                    DomainId::new(3),
                    TopologyLevel::Leaf,
                    Some(DomainId::new(1)),
                    "leaf0",
                    labels(),
                )
                .unwrap(),
            ),
        ),
        (
            "Gpu",
            record(&Gpu {
                id: GpuId::new(7),
                node: NodeId::new(1),
                spec: h100(),
                nvlink_domain: DomainId::new(4),
                pcie_switch: DomainId::new(6),
                numa_node: 1,
            }),
        ),
        (
            "Nic",
            record(
                &Nic::new(
                    NicId::new(2),
                    NodeId::new(1),
                    RailId::new(3),
                    PlaneId::new(1),
                    DomainId::new(6),
                    1,
                    400_000,
                )
                .unwrap(),
            ),
        ),
        (
            "Node",
            record(
                &Node::new(
                    NodeId::new(1),
                    DomainId::new(5),
                    vec![GpuId::new(7), GpuId::new(8)],
                    vec![NicId::new(2)],
                )
                .unwrap(),
            ),
        ),
        (
            "Switch",
            record(&Switch {
                id: SwitchId::new(3),
                role: SwitchRole::Spine,
                plane: Some(PlaneId::new(1)),
                domain: DomainId::new(2),
            }),
        ),
        (
            "Link",
            record(
                &Link::new(
                    LinkId::new(4),
                    Endpoint::Nic(NicId::new(2)),
                    Endpoint::Switch(SwitchId::new(3)),
                    LinkKind::Infiniband,
                    400_000,
                    20_000,
                )
                .unwrap(),
            ),
        ),
        (
            "HealthRecord",
            record(&HealthRecord::new(
                ComponentRef::Gpu(GpuId::new(7)),
                HealthState::Suspect,
                RiskScore::new(250).unwrap(),
                vec!["xid 79".into()],
                at(1_765_152_000_000),
            )),
        ),
        ("FabricParams", record(&FabricParams::default())),
        ("TopologySpec", record(&explicit_topology())),
        ("Workload", record(&workload())),
        (
            "Tenant",
            record(&Tenant {
                id: "acme".parse().unwrap(),
                display_name: "ACME".into(),
            }),
        ),
        (
            "Project",
            record(&Project {
                id: "research".parse().unwrap(),
                tenant: "acme".parse().unwrap(),
            }),
        ),
        ("Queue", record(&queue())),
        (
            "PriorityClass",
            record(&PriorityClass {
                name: "high".parse().unwrap(),
                value: 1_000,
                preemptible: false,
                can_preempt: true,
            }),
        ),
        ("Reason", record(&reason())),
        ("Allocation", record(&allocation())),
        (
            "Reservation",
            record(
                &Reservation::new(
                    "resv-3".parse().unwrap(),
                    "train-llm".parse().unwrap(),
                    vec![DomainClaim::new(DomainId::new(4), 8).unwrap()],
                    at(1_765_152_000_000),
                    at(1_765_152_600_000),
                    at(1_765_153_200_000),
                    ReservationState::Active,
                )
                .unwrap(),
            ),
        ),
        (
            "BackfillWindow",
            record(&BackfillWindow {
                domain: DomainId::new(4),
                free_until: at(1_765_152_600_000),
                gpus: 8,
            }),
        ),
        ("ScoreBreakdown", record(&score())),
        (
            "DecisionRecord",
            record(&DecisionRecord {
                cycle: 41,
                revision: Revision::new(1_207),
                policy_fingerprint: 0x5eed,
                workload: Some("train-llm".parse().unwrap()),
                kind: DecisionKind::Placed,
                admission: Some("admitted: within quota".into()),
                scope: Some(DomainId::new(4)),
                score: Some(score()),
                top_reasons: vec![reason()],
                notes: vec!["placed on the fast path".into()],
            }),
        ),
        (
            "ReasonTrail",
            record(&ReasonTrail::from(vec![Reason::new(
                ReasonCode::QuotaExceeded,
            )
            .at_level(TopologyLevel::Site)
            .in_domain(DomainId::new(0))])),
        ),
    ]
}

// ---------------------------------------------------------------------
// The mirror
// ---------------------------------------------------------------------

/// Runs the whole mirror against `fds`.
fn run(fds: &FileDescriptorSet) -> Checker<'_> {
    let mut checker = Checker::new(fds);
    for (enumeration, variants) in unit_enums() {
        checker.check_enum(&variants, enumeration);
    }
    let known: Vec<Shape> = records(&gpu_models()[..5]);
    checker.check_enum(&known, "KnownGpuModel");
    for (message, variants) in data_enums() {
        for variant in &variants {
            checker.check(variant, message);
        }
    }
    for (message, shape) in structs() {
        checker.check(&shape, message);
    }
    checker
}

#[test]
fn the_schema_mirrors_the_core_field_by_field_and_variant_by_variant() {
    let fds = schema::api();
    let checker = run(&fds);
    let findings: Vec<&String> = checker.findings.iter().collect();
    assert!(
        findings.is_empty(),
        "the schema parts from the core:\n{findings:#?}"
    );
    assert_eq!(
        checker.unused_rules(),
        Vec::<String>::new(),
        "rules nothing needs"
    );
}

#[test]
fn every_field_and_value_of_the_mirrored_files_mirrors_the_core_or_is_declared_not_to() {
    let fds = schema::api();
    let checker = run(&fds);
    let unaccounted = checker.unaccounted(&FILES);
    assert!(unaccounted.is_empty(), "{unaccounted:#?}");

    // Measured: what the mirror covered, and that it is all of it.
    let (fields, values) = checker.element_counts(&FILES);
    let not_mirrored: usize = NOT_MIRRORS
        .iter()
        .map(|(name, _)| {
            let qualified = format!(".topsched.v1.{name}");
            fds.file
                .iter()
                .flat_map(|file| file.message_type.iter())
                .find(|message| format!(".topsched.v1.{}", message.name()) == qualified)
                .map_or_else(
                    || {
                        fds.file
                            .iter()
                            .flat_map(|file| file.enum_type.iter())
                            .find(|e| e.name() == *name)
                            .map_or(0, |e| e.value.len() - 1)
                    },
                    |message| message.field.len(),
                )
        })
        .sum();
    let in_files = |(message, _): &&(String, String)| {
        fds.file
            .iter()
            .filter(|file| FILES.contains(&file.name()))
            .any(|file| {
                let mut names = Vec::new();
                fn walk(
                    scope: &str,
                    messages: &[prost_types::DescriptorProto],
                    into: &mut Vec<String>,
                ) {
                    for m in messages {
                        let name = if scope.is_empty() {
                            m.name().to_owned()
                        } else {
                            format!("{scope}.{}", m.name())
                        };
                        walk(&name, &m.nested_type, into);
                        into.push(name);
                    }
                }
                walk("", &file.message_type, &mut names);
                names.extend(file.enum_type.iter().map(|e| e.name().to_owned()));
                names.contains(message)
            })
    };
    let claimed = checker.claimed_fields.iter().filter(in_files).count()
        + checker.claimed_values.iter().filter(in_files).count();
    let total = fields + values;
    println!(
        "mirror: {} core types, {} core fields and {} core variants checked; of the {total} \
         fields and enum values of {}, {claimed} mirror the core, {not_mirrored} belong to the \
         {} types declared not to, and none is unaccounted for",
        checker.core_types.len(),
        checker.core_fields.len(),
        checker.core_variants.len(),
        FILES.join(", "),
        NOT_MIRRORS.len(),
    );
    assert_eq!(
        claimed + not_mirrored,
        total,
        "every element is accounted for, once"
    );

    // Every variant listed above was checked: none slipped past the
    // checker unseen. `KnownGpuModel` checks the named `GpuModel`s again.
    let listed: usize = unit_enums().iter().map(|(_, v)| v.len()).sum::<usize>()
        + data_enums().iter().map(|(_, v)| v.len()).sum::<usize>();
    assert_eq!(checker.core_variants.len(), listed);
    // Every core struct the API carries was checked, nested ones included.
    let expected_types: BTreeSet<&str> = [
        "GpuSpec",
        "MigProfile",
        "Domain",
        "Gpu",
        "Nic",
        "Node",
        "Switch",
        "Link",
        "HealthRecord",
        "FabricParams",
        "FatTreeParams",
        "HgxSuperpodParams",
        "Nvl72SuParams",
        "DualPlaneParams",
        "TopologySpec::Explicit",
        "DomainSpec",
        "NodeSpec",
        "GpuSpecEntry",
        "NicSpec",
        "SwitchSpec",
        "LinkSpec",
        "Workload",
        "RoleSet",
        "ParallelismShape",
        "CommEntry",
        "Constraints",
        "DomainSelector::by-label",
        "Preferences",
        "SparePolicy",
        "LifecyclePolicy",
        "Tenant",
        "Project",
        "Queue",
        "PriorityClass",
        "Reason",
        "RankAssignment",
        "PartitionClaim",
        "BandwidthReservation",
        "Allocation",
        "DomainClaim",
        "Reservation",
        "BackfillWindow",
        "ScoreBreakdown",
        "DecisionRecord",
        "Signal::fabric-ready",
        "Signal::fabric-failed",
        "Signal::bound",
        "Signal::bind-failed",
        "Signal::started",
        "Signal::job-finished",
        "Signal::release-confirmed",
        "Signal::checkpoint-ack",
        "Signal::withdraw",
        "Signal::admission-check",
        "Signal::spare-swap",
        "Signal::scale-replicas",
        "Notice::checkpoint-requested",
        "Notice::preempt-requested",
        "Notice::release-requested",
        "Notice::rebind-required",
        "Notice::warning",
    ]
    .into_iter()
    .collect();
    let checked: BTreeSet<&str> = checker.core_types.iter().map(String::as_str).collect();
    assert_eq!(checked, expected_types);
    // And every field of each: the core has 247 in these types, 73 of
    // them in the types state.proto mirrors.
    assert_eq!(checker.core_fields.len(), 247, "{:#?}", checker.core_fields);
}

#[test]
fn the_list_of_signals_is_the_cores() {
    // `Signal` is `#[non_exhaustive]`: nothing here can match on it
    // without a wildcard. The core's source says what its variants are.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../core/topsched-cycle/src/inputs.rs");
    let text = std::fs::read_to_string(&path).unwrap();
    let body = text
        .split_once("pub enum Signal {\n")
        .expect("the core declares Signal in inputs.rs")
        .1
        .split_once("\n}\n")
        .unwrap()
        .0;
    // A variant is declared at the enum's own indentation.
    let declared: Vec<String> = body
        .lines()
        .filter(|line| line.starts_with("    ") && !line.starts_with("     "))
        .map(str::trim)
        .filter(|line| line.starts_with(|c: char| c.is_ascii_uppercase()))
        .map(|line| {
            let name: String = line
                .chars()
                .take_while(char::is_ascii_alphanumeric)
                .collect();
            // `FabricReady` as serde names it: `fabric-ready`.
            let mut kebab = String::new();
            for c in name.chars() {
                if c.is_ascii_uppercase() && !kebab.is_empty() {
                    kebab.push('-');
                }
                kebab.push(c.to_ascii_lowercase());
            }
            kebab
        })
        .collect();
    let listed: Vec<String> = signals().iter().map(|s| s.kind().to_owned()).collect();
    assert_eq!(listed, declared);
    assert_eq!(listed.len(), 12);
    // And the schema's oneof has a member for each, in that order.
    let fds = schema::api();
    let signal = fds
        .file
        .iter()
        .flat_map(|file| file.message_type.iter())
        .find(|message| message.name() == "Signal")
        .unwrap();
    let members: Vec<(String, i32)> = signal
        .field
        .iter()
        .map(|field| (field.name().replace('_', "-"), field.number()))
        .collect();
    let expected: Vec<(String, i32)> = declared.into_iter().zip(1..).collect();
    assert_eq!(members, expected);
}

#[test]
fn every_message_of_the_mirrored_files_numbers_its_fields_from_one_without_gaps() {
    // The mirror checks each field's number against the core's order; this
    // holds the messages that mirror nothing to the same discipline, and
    // keeps every field of these files in the one-byte tags 1 to 15.
    let fds = schema::api();
    for file in fds.file.iter().filter(|file| FILES.contains(&file.name())) {
        fn walk(scope: &str, messages: &[prost_types::DescriptorProto]) {
            for message in messages {
                let name = format!("{scope}{}", message.name());
                let mut numbers: Vec<i32> = message.field.iter().map(|f| f.number()).collect();
                numbers.sort_unstable();
                let expected: Vec<i32> = (1..=numbers.len() as i32).collect();
                assert_eq!(numbers, expected, "{name}");
                assert!(
                    numbers.iter().all(|n| *n <= 15),
                    "{name} leaves the one-byte tags"
                );
                walk(&format!("{name}."), &message.nested_type);
            }
        }
        walk("", &file.message_type);
        for enumeration in &file.enum_type {
            let numbers: Vec<i32> = enumeration.value.iter().map(|v| v.number()).collect();
            let expected: Vec<i32> = (0..numbers.len() as i32).collect();
            assert_eq!(numbers, expected, "{}", enumeration.name());
        }
    }
}

#[test]
fn the_generator_defaults_in_the_comments_are_the_cores() {
    // Each params message documents its defaults; they must be the core's.
    let fds = schema::api();
    let topology = fds
        .file
        .iter()
        .find(|file| file.name() == "topsched/v1/topology.proto")
        .unwrap();
    let comments: BTreeMap<Vec<i32>, String> = topology
        .source_code_info
        .iter()
        .flat_map(|info| info.location.iter())
        .filter_map(|l| l.leading_comments.clone().map(|c| (l.path.clone(), c)))
        .collect();
    let comment = |message: &str, field: &str| -> String {
        let (index, descriptor) = topology
            .message_type
            .iter()
            .enumerate()
            .find(|(_, m)| m.name() == message)
            .unwrap();
        let field_index = descriptor
            .field
            .iter()
            .position(|f| f.name() == field)
            .unwrap();
        comments[&vec![4, index as i32, 2, field_index as i32]].replace('\n', " ")
    };
    let default_of = |message: &str, field: &str| -> String {
        let text = comment(message, field);
        let after = text
            .split("Default ")
            .nth(1)
            .unwrap_or_else(|| panic!("{message}.{field}: {text}"));
        after
            .trim_start()
            .split('.')
            .next()
            .unwrap_or("")
            .trim()
            .to_owned()
    };
    let fat = FatTreeParams::default();
    let hgx = HgxSuperpodParams::default();
    let nvl = Nvl72SuParams::default();
    let dual = DualPlaneParams::default();
    let fabric = FabricParams::default();
    let numbers = [
        ("FatTreeParams", "k", u64::from(fat.k)),
        (
            "FatTreeParams",
            "gpus_per_node",
            u64::from(fat.gpus_per_node),
        ),
        ("HgxSuperpodParams", "num_sus", u64::from(hgx.num_sus)),
        (
            "HgxSuperpodParams",
            "nodes_per_su",
            u64::from(hgx.nodes_per_su),
        ),
        (
            "HgxSuperpodParams",
            "gpus_per_node",
            u64::from(hgx.gpus_per_node),
        ),
        (
            "HgxSuperpodParams",
            "pcie_switches_per_node",
            u64::from(hgx.pcie_switches_per_node),
        ),
        (
            "HgxSuperpodParams",
            "spines_per_rail",
            u64::from(hgx.spines_per_rail),
        ),
        ("Nvl72SuParams", "num_sus", u64::from(nvl.num_sus)),
        ("Nvl72SuParams", "racks_per_su", u64::from(nvl.racks_per_su)),
        (
            "Nvl72SuParams",
            "trays_per_rack",
            u64::from(nvl.trays_per_rack),
        ),
        (
            "Nvl72SuParams",
            "gpus_per_tray",
            u64::from(nvl.gpus_per_tray),
        ),
        (
            "Nvl72SuParams",
            "leaves_per_rail",
            u64::from(nvl.leaves_per_rail),
        ),
        (
            "Nvl72SuParams",
            "spines_per_rail",
            u64::from(nvl.spines_per_rail),
        ),
        (
            "Nvl72SuParams",
            "cores_per_rail",
            u64::from(nvl.cores_per_rail),
        ),
        ("DualPlaneParams", "segments", u64::from(dual.segments)),
        (
            "DualPlaneParams",
            "nodes_per_segment",
            u64::from(dual.nodes_per_segment),
        ),
        (
            "DualPlaneParams",
            "gpus_per_node",
            u64::from(dual.gpus_per_node),
        ),
        (
            "DualPlaneParams",
            "aggs_per_plane",
            u64::from(dual.aggs_per_plane),
        ),
        (
            "FabricParams",
            "nic_bandwidth_mbps",
            fabric.nic_bandwidth_mbps,
        ),
        (
            "FabricParams",
            "link_bandwidth_mbps",
            fabric.link_bandwidth_mbps,
        ),
        (
            "FabricParams",
            "oversubscription_bp",
            u64::from(fabric.oversubscription_bp),
        ),
    ];
    for (message, field, value) in numbers {
        assert_eq!(
            default_of(message, field),
            value.to_string(),
            "{message}.{field}"
        );
    }
    assert_eq!(
        default_of("FabricParams", "link_kind"),
        "LINK_KIND_INFINIBAND"
    );
    assert_eq!(fabric.link_kind, LinkKind::Infiniband);
    // The GPUs, by what the comment says of them.
    let gpu_says = |message: &str, spec: &GpuSpec, model: &str| {
        let text = comment(message, "gpu");
        for part in [
            model.to_owned(),
            format!("{} MiB", spec.memory_mib()),
            format!("{} Mbps", spec.nvlink_bandwidth_mbps()),
        ] {
            assert!(
                text.contains(&part),
                "{message}.gpu: {text:?} lacks {part:?}"
            );
        }
        assert_eq!(
            text.contains("MIG capable"),
            spec.mig_capable(),
            "{message}.gpu"
        );
    };
    gpu_says("FatTreeParams", &fat.gpu, "H100 SXM");
    gpu_says("HgxSuperpodParams", &hgx.gpu, "H100 SXM");
    gpu_says("Nvl72SuParams", &nvl.gpu, "GB200");
    gpu_says("DualPlaneParams", &dual.gpu, "H100 SXM");
    // The explicit form's own defaults.
    assert_eq!(
        default_of("LinkSpec", "oversubscription_bp"),
        topsched_model::topology::NO_OVERSUBSCRIPTION_BP.to_string()
    );
    assert_eq!(default_of("GpuSpecEntry", "numa_node"), "0");
    assert_eq!(default_of("NicSpec", "numa_node"), "0");
}

// ---------------------------------------------------------------------
// The checker catches what it is there to catch, exactly
// ---------------------------------------------------------------------

/// Every file of the API, in the order the build compiles them.
const API_FILES: [&str; 6] = [
    "topsched/v1/admin.proto",
    "topsched/v1/common.proto",
    "topsched/v1/scheduler.proto",
    "topsched/v1/state.proto",
    "topsched/v1/topology.proto",
    "topsched/v1/workload.proto",
];

fn source(file: &str) -> String {
    std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("proto")
            .join(file),
    )
    .unwrap()
}

/// The API with `from` replaced by `to` in `file`. `from` must be there,
/// once.
fn broken(file: &str, from: &str, to: &str) -> FileDescriptorSet {
    let texts: Vec<(String, String)> = API_FILES
        .iter()
        .map(|name| {
            let mut text = source(name);
            if *name == file {
                assert_eq!(
                    text.matches(from).count(),
                    1,
                    "{from:?} is not in {file} once"
                );
                text = text.replacen(from, to, 1);
            }
            ((*name).to_owned(), text)
        })
        .collect();
    let borrowed: Vec<(&str, &str)> = texts
        .iter()
        .map(|(name, text)| (name.as_str(), text.as_str()))
        .collect();
    schema::compile(&borrowed)
}

/// What the mirror says of the API broken so: its findings, and what it
/// leaves unaccounted for.
fn report(file: &str, from: &str, to: &str) -> (Vec<String>, Vec<String>) {
    let fds = broken(file, from, to);
    let checker = run(&fds);
    assert_eq!(checker.unused_rules(), Vec::<String>::new());
    (
        checker.findings.iter().cloned().collect(),
        checker.unaccounted(&FILES),
    )
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

const STATE: &str = "topsched/v1/state.proto";
const TOPOLOGY: &str = "topsched/v1/topology.proto";
const WORKLOAD: &str = "topsched/v1/workload.proto";

#[test]
fn the_unbroken_api_is_reported_clean_by_the_same_harness() {
    let fds = broken(TOPOLOGY, "message GpuSpec {", "message GpuSpec {");
    let checker = run(&fds);
    assert!(checker.findings.is_empty(), "{:?}", checker.findings);
    assert!(checker.unaccounted(&FILES).is_empty());
}

#[test]
fn a_missing_field_is_reported() {
    let (findings, unaccounted) = report(
        TOPOLOGY,
        "  // Whether the GPU can be partitioned with MIG.\n  bool mig_capable = 4;\n",
        "",
    );
    assert_eq!(
        findings,
        strings(&["GpuSpec: no field mirrors GpuSpec.mig_capable"])
    );
    assert!(unaccounted.is_empty());
}

#[test]
fn an_extra_field_is_reported_twice_over() {
    let (findings, unaccounted) = report(
        WORKLOAD,
        "  // A name for people.\n  string display_name = 2;\n}",
        "  // A name for people.\n  string display_name = 2;\n  // Extra.\n  uint32 extra = 3;\n}",
    );
    assert_eq!(
        findings,
        strings(&["Tenant.extra: no field of Tenant mirrors it"])
    );
    assert_eq!(unaccounted, strings(&["Tenant.extra mirrors nothing"]));
}

#[test]
fn a_renamed_field_is_a_missing_one_and_an_extra_one() {
    let (findings, unaccounted) =
        report(WORKLOAD, "string queue_id = 4;", "string queue_name = 4;");
    assert_eq!(
        findings,
        strings(&[
            "Workload.queue_name: no field of Workload mirrors it",
            "Workload: no field mirrors Workload.queue",
        ])
    );
    assert_eq!(
        unaccounted,
        strings(&["Workload.queue_name mirrors nothing"])
    );
}

#[test]
fn a_field_out_of_the_cores_order_is_reported() {
    let (findings, _) = report(
        TOPOLOGY,
        "  uint64 memory_mib = 3;\n}",
        "  uint64 memory_mib = 7;\n}",
    );
    assert_eq!(
        findings,
        strings(&[
            "MigProfile.memory_mib is number 7; MigProfile.memory_mib is the core's field 3, so it \
             is number 3",
        ])
    );
}

#[test]
fn a_type_narrower_or_other_than_the_cores_is_reported() {
    let (findings, _) = report(
        TOPOLOGY,
        "  // Line rate, in megabits a second. Never zero.\n  uint64 bandwidth_mbps = 7;\n}\n\n// One compute node",
        "  // Line rate, in megabits a second. Never zero.\n  uint32 bandwidth_mbps = 7;\n}\n\n// One compute node",
    );
    assert_eq!(
        findings,
        strings(&["Nic.bandwidth_mbps is uint32; the core's value is u64"])
    );
}

#[test]
fn a_list_that_is_not_repeated_is_reported() {
    let (findings, _) = report(
        TOPOLOGY,
        "repeated uint32 gpu_ids = 3;",
        "uint32 gpu_ids = 3;",
    );
    assert_eq!(
        findings,
        strings(&["Node.gpu_ids is uint32; the core's value is a list"])
    );
}

#[test]
fn presence_must_match_the_cores() {
    // An Option without `optional`.
    let (findings, _) = report(
        WORKLOAD,
        "optional uint32 plane_id = 5;",
        "uint32 plane_id = 5;",
    );
    assert_eq!(
        findings,
        strings(&["Constraints.plane_id: Constraints.plane is an Option, so it needs `optional`"])
    );
    // `optional` without an Option.
    let (findings, _) = report(
        WORKLOAD,
        "uint64 checkpoint_grace_ms = 2;",
        "optional uint64 checkpoint_grace_ms = 2;",
    );
    assert_eq!(
        findings,
        strings(&[
            "LifecyclePolicy.checkpoint_grace_ms is `optional`; LifecyclePolicy.checkpoint_grace \
             is neither an Option nor defaulted",
        ])
    );
    // A field that takes a default, without `optional`.
    let (findings, _) = report(TOPOLOGY, "optional uint32 k = 1;", "uint32 k = 1;");
    assert_eq!(
        findings,
        strings(&["FatTreeParams.k: FatTreeParams.k takes a default when left out, so it needs `optional`"])
    );
}

#[test]
fn oneof_members_and_enum_values_keep_the_cores_order() {
    let (findings, _) = report(
        TOPOLOGY,
        "    uint32 nic_id = 2;\n    // A switch.\n    uint32 switch_id = 3;",
        "    uint32 nic_id = 3;\n    // A switch.\n    uint32 switch_id = 2;",
    );
    assert_eq!(
        findings,
        strings(&[
            "Endpoint.nic_id is number 3; Endpoint::nic is the core's variant 2",
            "Endpoint.switch_id is number 2; Endpoint::switch is the core's variant 3",
        ])
    );
    let (findings, _) = report(
        TOPOLOGY,
        "KNOWN_GPU_MODEL_B200 = 3;\n  // NVIDIA GB200.\n  KNOWN_GPU_MODEL_GB200 = 4;",
        "KNOWN_GPU_MODEL_B200 = 4;\n  // NVIDIA GB200.\n  KNOWN_GPU_MODEL_GB200 = 3;",
    );
    assert_eq!(
        findings,
        strings(&[
            "KnownGpuModel.KNOWN_GPU_MODEL_B200 is number 4; GpuModel::b200 is the core's variant 3",
            "KnownGpuModel.KNOWN_GPU_MODEL_GB200 is number 3; GpuModel::gb200 is the core's variant 4",
        ])
    );
}

#[test]
fn a_missing_enum_value_or_oneof_member_is_reported() {
    let (findings, _) = report(
        TOPOLOGY,
        "  // A switch inside an NVLink fabric.\n  SWITCH_ROLE_NVSWITCH = 4;\n",
        "",
    );
    assert_eq!(
        findings,
        strings(&["SwitchRole has no value SWITCH_ROLE_NVSWITCH for SwitchRole::nv-switch"])
    );
    let (findings, unaccounted) = report(
        WORKLOAD,
        "uint64 min_memory_mib = 3;",
        "uint64 min_mib = 3;",
    );
    assert_eq!(
        findings,
        strings(&["GpuSelector: no member of the oneof mirrors GpuSelector::min-memory"])
    );
    assert_eq!(
        unaccounted,
        strings(&["GpuSelector.min_mib mirrors nothing"])
    );
}

#[test]
fn the_quota_entry_keeps_model_then_guaranteed_then_limit() {
    let (findings, _) = report(
        WORKLOAD,
        "  uint32 guaranteed = 2;\n  // The most GPUs usable.\n  uint32 limit = 3;",
        "  uint32 guaranteed = 3;\n  // The most GPUs usable.\n  uint32 limit = 2;",
    );
    assert_eq!(
        findings,
        strings(&[
            "QuotaEntry.guaranteed is number 3, not 2",
            "QuotaEntry.limit is number 2, not 3"
        ])
    );
}

// ---------------------------------------------------------------------
// ... in state.proto too
// ---------------------------------------------------------------------

#[test]
fn a_renamed_member_must_be_the_one_the_rule_names() {
    // `ib_pkey` is not what the naming rule gives `ib-partition`; a rule
    // names it, and holds the schema to it.
    let (findings, unaccounted) = report(STATE, "uint32 ib_pkey = 1;", "uint32 ib_partition = 1;");
    assert_eq!(
        findings,
        strings(&["IsolationClaim: no member of the oneof mirrors IsolationClaim::ib-partition"])
    );
    assert_eq!(
        unaccounted,
        strings(&["IsolationClaim.ib_partition mirrors nothing"])
    );
    // The same for a field.
    let (findings, unaccounted) = report(
        STATE,
        "optional uint32 scope_domain_id = 7;",
        "optional uint32 scope_id = 7;",
    );
    assert_eq!(
        findings,
        strings(&[
            "DecisionRecord.scope_id: no field of DecisionRecord mirrors it",
            "DecisionRecord: no field mirrors DecisionRecord.scope",
        ])
    );
    assert_eq!(
        unaccounted,
        strings(&["DecisionRecord.scope_id mirrors nothing"])
    );
}

#[test]
fn a_member_of_the_wrong_width_or_presence_is_reported() {
    let (findings, _) = report(STATE, "uint32 tenant_vni = 2;", "uint64 tenant_vni = 2;");
    assert_eq!(
        findings,
        strings(&["IsolationClaim.tenant_vni is uint64; the core's value is u32"])
    );
    // An `Option` in the core needs `optional` on the wire, in state.proto
    // as anywhere.
    let (findings, _) = report(
        STATE,
        "optional string admission = 6;",
        "string admission = 6;",
    );
    assert_eq!(
        findings,
        strings(&[
            "DecisionRecord.admission: DecisionRecord.admission is an Option, so it needs \
             `optional`",
        ])
    );
    let (findings, _) = report(STATE, "optional uint32 nic_id = 4;", "uint32 nic_id = 4;");
    assert_eq!(
        findings,
        strings(&[
            "RankAssignment.nic_id: RankAssignment.nic is an Option, so it needs `optional`"
        ])
    );
}

#[test]
fn a_variant_message_is_held_to_its_variants_fields() {
    // A field of a signal out of the core's order.
    let (findings, _) = report(
        STATE,
        "    // The GPU that failed.\n    uint32 failed_gpu_id = 2;",
        "    // The GPU that failed.\n    uint32 failed_gpu_id = 3;",
    );
    assert_eq!(
        findings,
        strings(&[
            "Signal.SpareSwap.failed_gpu_id is number 3; Signal::spare-swap.failed_gpu is the \
             core's field 2, so it is number 2",
        ])
    );
    // A time of a notice that lost its width.
    let (findings, _) = report(
        STATE,
        "    // When the victim is stopped.\n    uint64 deadline_ms = 4;",
        "    // When the victim is stopped.\n    uint32 deadline_ms = 4;",
    );
    assert_eq!(
        findings,
        strings(&["Notice.PreemptRequested.deadline_ms is uint32; the core's value is u64"])
    );
    // Members of the two oneofs that changed places.
    let (findings, _) = report(
        STATE,
        "    Warning warning = 6;",
        "    Warning warning = 7;",
    );
    assert_eq!(
        findings,
        strings(&["Notice.warning is number 7; Notice::warning is the core's variant 6"])
    );
}

#[test]
fn the_wrapped_variant_has_its_one_field_and_no_other() {
    let (findings, unaccounted) = report(
        STATE,
        "    // The reservation.\n    string reservation_id = 1;\n",
        "    // The reservation.\n    string reservation_id = 1;\n    // More.\n    uint32 gpus = 2;\n",
    );
    assert_eq!(
        findings,
        strings(&[
            "Notice.ReservationCreated mirrors Notice::reservation-created: it has the one field \
             reservation_id",
        ])
    );
    assert_eq!(
        unaccounted,
        strings(&[
            "Notice.ReservationCreated.reservation_id mirrors nothing",
            "Notice.ReservationCreated.gpus mirrors nothing",
        ])
    );
}

#[test]
fn a_check_state_that_carried_data_would_be_reported() {
    // The core's check state is a unit enum: each member of the oneof is
    // an empty message.
    let (findings, unaccounted) = report(
        STATE,
        "  message Rejected {}",
        "  message Rejected {\n    // Why.\n    string detail = 1;\n  }",
    );
    assert_eq!(
        findings,
        strings(&[
            "CheckState.rejected: CheckState::rejected carries nothing, so it is an empty message",
        ])
    );
    assert_eq!(
        unaccounted,
        strings(&["CheckState.Rejected.detail mirrors nothing"])
    );
}

#[test]
fn a_score_entry_keeps_its_term_then_its_value() {
    let (findings, _) = report(
        STATE,
        "  // The term's own value, before weighting.\n  uint64 value = 2;",
        "  // The term's own value, before weighting.\n  uint32 value = 2;",
    );
    assert_eq!(
        findings,
        strings(&["ScoreTermValue.value is uint32; the core's value is u64"])
    );
    let (findings, unaccounted) = report(
        STATE,
        "  SCORE_TERM_PERF = 7;",
        "  SCORE_TERM_PERFORMANCE = 7;",
    );
    assert_eq!(
        findings,
        strings(&["ScoreTerm has no value SCORE_TERM_PERF for ScoreTerm::perf"])
    );
    assert_eq!(
        unaccounted,
        strings(&["ScoreTerm.SCORE_TERM_PERFORMANCE mirrors nothing"])
    );
}
