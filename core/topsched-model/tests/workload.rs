//! Integration and property tests for `workload`.

use std::collections::BTreeSet;

use proptest::prelude::*;
use serde_json::json;

use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, PlacementBias, Preferences,
    SparePolicy,
};
use topsched_model::error::{ModelError, Result};
use topsched_model::gpu::{GpuModel, GpuSlice, MigProfile};
use topsched_model::ids::{DomainId, DurationMs, PlaneId, Timestamp};
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};

/// Every input of a workload, flattened so tests can change one at a time.
#[derive(Clone, Debug)]
struct Parts {
    id: String,
    tenant: String,
    project: String,
    queue: String,
    priority_class: String,
    kind: WorkloadKind,
    role_sets: Vec<RoleSet>,
    gpu: GpuSelector,
    slice: GpuSlice,
    require: Vec<DomainSelector>,
    forbid: Vec<DomainSelector>,
    plane: Option<PlaneId>,
    isolation: IsolationLevel,
    spread_across: Option<TopologyLevel>,
    min_firmware: Option<String>,
    preferences: Preferences,
    spares: Option<(u32, u32)>,
    preemptible: bool,
    checkpoint_grace: u64,
    min_replicas: Option<u32>,
    max_replicas: Option<u32>,
    expected_runtime: Option<u64>,
    submitted_at: u64,
}

impl Parts {
    fn build(self) -> Result<Workload> {
        Workload::new(
            self.id.parse()?,
            self.tenant.parse()?,
            self.project.parse()?,
            self.queue.parse()?,
            self.priority_class.parse()?,
            self.kind,
            self.role_sets,
            Constraints::new(
                self.gpu,
                self.slice,
                self.require,
                self.forbid,
                self.plane,
                self.isolation,
                self.spread_across,
                self.min_firmware,
            ),
            self.preferences,
            SparePolicy::new(self.spares)?,
            LifecyclePolicy::new(
                self.preemptible,
                DurationMs::from_millis(self.checkpoint_grace),
                self.min_replicas,
                self.max_replicas,
                self.expected_runtime.map(DurationMs::from_millis),
            )?,
            Timestamp::from_millis(self.submitted_at),
        )
    }

    fn with(mut self, change: impl FnOnce(&mut Self)) -> Self {
        change(&mut self);
        self
    }
}

fn by_id(id: u32) -> DomainSelector {
    DomainSelector::ById(DomainId::new(id))
}

fn rack(value: &str) -> DomainSelector {
    DomainSelector::ByLabel {
        level: TopologyLevel::Leaf,
        key: "rack".into(),
        value: value.into(),
    }
}

fn shape(tp: u32, dp: u32, ep: u32) -> ParallelismShape {
    ParallelismShape::new(tp, 1, dp, ep, 1).unwrap()
}

fn workers(replicas: u32, gpus: u32, shape: Option<ParallelismShape>) -> RoleSet {
    let comm = shape.as_ref().map(CommProfile::default_for);
    RoleSet::new("worker", replicas, gpus, shape, comm).unwrap()
}

fn mig() -> GpuSlice {
    GpuSlice::Mig(MigProfile::new("1g.10gb", 1, 9_728).unwrap())
}

/// A training workload that uses every field.
fn reference() -> Parts {
    Parts {
        id: "train-llm".into(),
        tenant: "acme".into(),
        project: "research".into(),
        queue: "gpu-queue".into(),
        priority_class: "high".into(),
        kind: WorkloadKind::Training,
        role_sets: vec![workers(2, 4, Some(shape(4, 2, 1)))],
        gpu: GpuSelector::AnyOf([GpuModel::H100Sxm, GpuModel::other("l40s").unwrap()].into()),
        slice: GpuSlice::Whole,
        require: vec![rack("r12"), by_id(7)],
        forbid: vec![by_id(3)],
        plane: Some(PlaneId::new(1)),
        isolation: IsolationLevel::ExclusiveNode,
        spread_across: Some(TopologyLevel::Node),
        min_firmware: Some("24.04".into()),
        preferences: Preferences {
            bias: PlacementBias::Spread,
            preferred_domains: vec![by_id(9)],
            max_oversubscribed_crossings: Some(2),
        },
        spares: Some((1, 64)),
        preemptible: true,
        checkpoint_grace: 30_000,
        min_replicas: Some(1),
        max_replicas: Some(2),
        expected_runtime: Some(3_600_000),
        submitted_at: 1_765_152_000_000,
    }
}

fn reference_wire() -> serde_json::Value {
    json!({
        "id": "train-llm",
        "tenant": "acme",
        "project": "research",
        "queue": "gpu-queue",
        "priority_class": "high",
        "kind": "training",
        "role_sets": [{
            "name": "worker",
            "replicas": 2,
            "gpus_per_replica": 4,
            "shape": {"tp": 4, "pp": 1, "dp": 2, "ep": 1, "cp": 1},
            "comm": {
                "tensor": {"collective": "all-reduce", "bytes_per_step": 0},
                "data": {"collective": "all-reduce", "bytes_per_step": 0},
            },
        }],
        "constraints": {
            "gpu": {"any-of": ["h100-sxm", {"other": "l40s"}]},
            "slice": "whole",
            "require_domains": [
                {"by-id": 7},
                {"by-label": {"level": "leaf", "key": "rack", "value": "r12"}},
            ],
            "forbid_domains": [{"by-id": 3}],
            "plane": 1,
            "isolation": "exclusive-node",
            "spread_across": "node",
            "min_firmware": "24.04",
        },
        "preferences": {
            "bias": "spread",
            "preferred_domains": [{"by-id": 9}],
            "max_oversubscribed_crossings": 2,
        },
        "spares": {"spares_per_gpus": [1, 64]},
        "lifecycle": {
            "preemptible": true,
            "checkpoint_grace": 30_000,
            "min_replicas": 1,
            "max_replicas": 2,
            "expected_runtime": 3_600_000,
        },
        "submitted_at": 1_765_152_000_000_u64,
    })
}

// ---------------------------------------------------------------------------
// Construction and wire format
// ---------------------------------------------------------------------------

#[test]
fn reference_workload_reads_back_what_was_put_in() {
    let w = reference().build().unwrap();
    assert_eq!(w.id().as_str(), "train-llm");
    assert_eq!(w.tenant().as_str(), "acme");
    assert_eq!(w.project().as_str(), "research");
    assert_eq!(w.queue().as_str(), "gpu-queue");
    assert_eq!(w.priority_class().as_str(), "high");
    assert_eq!(w.kind(), WorkloadKind::Training);
    assert_eq!(w.total_gpus(), 8);
    assert_eq!(w.spares().spares_for(w.total_gpus()), 1);
    assert_eq!(w.submitted_at(), Timestamp::from_millis(1_765_152_000_000));

    let role = &w.role_sets()[0];
    assert_eq!(
        (role.name(), role.replicas(), role.gpus_per_replica()),
        ("worker", 2, 4)
    );
    assert_eq!(role.shape().unwrap().nvlink_group_size(), 4);
    assert_eq!(role.comm().unwrap().entries().len(), 2);

    assert_eq!(w.constraints().require_domains(), [by_id(7), rack("r12")]);
    assert_eq!(w.constraints().isolation(), IsolationLevel::ExclusiveNode);
    assert_eq!(w.preferences().bias, PlacementBias::Spread);
    assert!(w.lifecycle().preemptible());
    assert_eq!(
        w.lifecycle().checkpoint_grace(),
        DurationMs::from_millis(30_000)
    );
    assert_eq!(
        (w.lifecycle().min_replicas(), w.lifecycle().max_replicas()),
        (Some(1), Some(2))
    );
    assert_eq!(
        w.lifecycle().expected_runtime(),
        Some(DurationMs::from_millis(3_600_000))
    );
}

#[test]
fn round_trip() {
    let w = reference().build().unwrap();
    assert_eq!(serde_json::to_value(&w).unwrap(), reference_wire());
    assert_eq!(
        serde_json::from_value::<Workload>(reference_wire()).unwrap(),
        w
    );
}

#[test]
fn optional_sections_default_on_the_wire() {
    let wire = json!({
        "id": "w", "tenant": "t", "project": "p", "queue": "q", "priority_class": "low",
        "kind": "batch",
        "role_sets": [{"name": "job", "replicas": 1, "gpus_per_replica": 1}],
        "constraints": {"gpu": {"model": "b200"}},
        "submitted_at": 0,
    });
    let w: Workload = serde_json::from_value(wire).unwrap();
    assert_eq!(w.preferences(), &Preferences::default());
    assert_eq!(w.spares(), SparePolicy::NONE);
    assert_eq!(w.lifecycle(), &LifecyclePolicy::default());
    assert!(w.role_sets()[0].shape().is_none() && w.role_sets()[0].comm().is_none());
    assert_eq!(w.total_gpus(), 1);
}

#[test]
fn kind_wire_names() {
    let names = ["training", "inference", "batch", "interactive"];
    for (kind, name) in WorkloadKind::ALL.into_iter().zip(names) {
        assert_eq!(serde_json::to_value(kind).unwrap(), json!(name));
        assert_eq!(
            serde_json::from_value::<WorkloadKind>(json!(name)).unwrap(),
            kind
        );
    }
}

#[test]
fn deserialization_runs_every_check() {
    let role = |name: &str, replicas: u32, gpus: u32| json!({"name": name, "replicas": replicas, "gpus_per_replica": gpus});
    let cases: Vec<(&str, &str, serde_json::Value)> = vec![
        ("bad workload id", "/id", json!("Train LLM")),
        ("bad tenant", "/tenant", json!("")),
        ("bad priority class", "/priority_class", json!("-high")),
        ("unknown kind", "/kind", json!("streaming")),
        ("no role sets", "/role_sets", json!([])),
        (
            "duplicate role names",
            "/role_sets",
            json!([role("a", 1, 1), role("a", 1, 1)]),
        ),
        ("bad role name", "/role_sets/0/name", json!("Worker")),
        ("zero replicas", "/role_sets/0/replicas", json!(0)),
        (
            "zero gpus per replica",
            "/role_sets/0/gpus_per_replica",
            json!(0),
        ),
        (
            "shape does not match replicas",
            "/role_sets/0/replicas",
            json!(3),
        ),
        ("invalid shape", "/role_sets/0/shape/ep", json!(3)),
        (
            "role overflow",
            "/role_sets",
            json!([role("a", 65_536, 65_536)]),
        ),
        (
            "total overflow",
            "/role_sets",
            json!([role("a", 4_294_967_295_u32, 1), role("b", 1, 1)]),
        ),
        (
            "required and forbidden",
            "/constraints/forbid_domains",
            json!([{"by-id": 7}]),
        ),
        (
            "mig with exclusive isolation",
            "/constraints/slice",
            json!({"mig": {"name": "1g.10gb", "compute_slices": 1, "memory_mib": 9_728}}),
        ),
        (
            "zero spare ratio",
            "/spares/spares_per_gpus",
            json!([0, 64]),
        ),
        ("min above max", "/lifecycle/min_replicas", json!(3)),
        ("negative timestamp", "/submitted_at", json!(-1)),
    ];
    for (what, pointer, value) in cases {
        let mut doc = reference_wire();
        *doc.pointer_mut(pointer)
            .unwrap_or_else(|| panic!("no {pointer}")) = value;
        assert!(
            serde_json::from_value::<Workload>(doc).is_err(),
            "accepted: {what}"
        );
    }
    // The untouched document is fine, so each failure above is the edit's.
    assert!(serde_json::from_value::<Workload>(reference_wire()).is_ok());
}

#[test]
fn new_reports_the_right_error_for_each_check() {
    let err = |change: fn(&mut Parts)| reference().with(change).build().unwrap_err();

    assert!(matches!(
        err(|p| p.role_sets.clear()),
        ModelError::InvalidQuantity {
            field: "role_sets",
            ..
        }
    ));
    assert_eq!(
        err(|p| p.role_sets.push(workers(1, 1, None))),
        ModelError::DuplicateEntry {
            kind: "role set",
            value: "worker".into()
        }
    );
    assert!(matches!(
        err(|p| p.role_sets = vec![workers(2, 4, Some(shape(4, 4, 1)))]),
        ModelError::InvalidShape { .. }
    ));
    assert!(matches!(
        err(|p| p.forbid.push(by_id(7))),
        ModelError::ConstraintConflict { .. }
    ));
    assert!(matches!(
        err(|p| p.slice = mig()),
        ModelError::ConstraintConflict { .. }
    ));
    assert!(matches!(
        err(|p| p.min_replicas = Some(3)),
        ModelError::InvalidQuantity {
            field: "min_replicas",
            value: 3,
            ..
        }
    ));
    assert!(matches!(
        err(|p| p.id = "Bad".into()),
        ModelError::InvalidId {
            kind: "WorkloadId",
            ..
        }
    ));
}

#[test]
fn shape_is_read_per_kind() {
    // 2 replicas of 4 GPUs.
    let build = |kind, shape: Option<ParallelismShape>| {
        reference()
            .with(|p| {
                p.kind = kind;
                p.role_sets = vec![workers(2, 4, shape)];
            })
            .build()
    };
    use WorkloadKind::*;
    let gang = Some(shape(4, 2, 1)); // world size 8 = 2 x 4
    let replica = Some(shape(4, 1, 1)); // world size 4 = one replica
    let neither = Some(shape(3, 1, 1));

    assert!(build(Training, gang).is_ok());
    assert!(build(Training, replica).is_err());
    assert!(build(Inference, replica).is_ok());
    assert!(build(Inference, gang).is_err());
    for kind in WorkloadKind::ALL {
        assert!(build(kind, None).is_ok(), "{kind:?} with no shape");
        let reads_shape = matches!(kind, Training | Inference);
        assert_eq!(build(kind, neither).is_err(), reads_shape, "{kind:?}");
    }
}

// ---------------------------------------------------------------------------
// Spec hash
// ---------------------------------------------------------------------------

#[test]
fn spec_hash_of_the_reference_workload_is_pinned() {
    // Computed independently of this crate, from the encoding documented on
    // `Workload::spec_hash`. If this fails, the encoding changed: bump the
    // encoding version and update the value deliberately.
    assert_eq!(
        reference().build().unwrap().spec_hash(),
        0x7263_532a_50c8_8918
    );
}

#[test]
fn spec_hash_ignores_identity_and_submission_time() {
    let base = reference().build().unwrap().spec_hash();
    let other_id = reference()
        .with(|p| p.id = "another-name".into())
        .build()
        .unwrap();
    let later = reference()
        .with(|p| p.submitted_at += 86_400_000)
        .build()
        .unwrap();
    assert_eq!(other_id.spec_hash(), base);
    assert_eq!(later.spec_hash(), base);
    assert_ne!(other_id, later, "the workloads themselves still differ");
}

#[test]
fn spec_hash_ignores_how_sets_were_written_down() {
    let base = reference().build().unwrap();
    let rewritten = reference()
        .with(|p| {
            p.require = vec![by_id(7), rack("r12"), by_id(7)];
            p.gpu =
                GpuSelector::AnyOf([GpuModel::other("l40s").unwrap(), GpuModel::H100Sxm].into());
        })
        .build()
        .unwrap();
    assert_eq!(rewritten, base);
    assert_eq!(rewritten.spec_hash(), base.spec_hash());
}

#[test]
fn spec_hash_survives_a_json_round_trip() {
    let w = reference().build().unwrap();
    let back: Workload = serde_json::from_str(&serde_json::to_string(&w).unwrap()).unwrap();
    assert_eq!(back.spec_hash(), w.spec_hash());
}

#[test]
fn spec_hash_changes_with_every_part_of_the_spec() {
    let comm = |collective, bytes| {
        let entry = CommEntry {
            collective,
            bytes_per_step: bytes,
        };
        CommProfile::new([(ParallelDim::Tensor, entry)].into())
    };
    let role_with_comm = |comm: Option<CommProfile>| {
        vec![RoleSet::new("worker", 2, 4, Some(shape(4, 2, 1)), comm).unwrap()]
    };

    type Change = Box<dyn Fn(&mut Parts)>;
    let changes: Vec<(&str, Change)> = vec![
        ("tenant", Box::new(|p| p.tenant = "acme2".into())),
        ("project", Box::new(|p| p.project = "prod".into())),
        ("queue", Box::new(|p| p.queue = "cpu-queue".into())),
        (
            "priority class",
            Box::new(|p| p.priority_class = "low".into()),
        ),
        ("kind", Box::new(|p| p.kind = WorkloadKind::Batch)),
        (
            "role name",
            Box::new(|p| {
                p.role_sets =
                    vec![RoleSet::new("trainer", 2, 4, Some(shape(4, 2, 1)), None).unwrap()]
            }),
        ),
        (
            "replica split",
            Box::new(|p| p.role_sets = vec![workers(4, 2, Some(shape(4, 2, 1)))]),
        ),
        (
            "shape tp/dp",
            Box::new(|p| p.role_sets = vec![workers(2, 4, Some(shape(2, 4, 1)))]),
        ),
        (
            "shape ep",
            Box::new(|p| p.role_sets = vec![workers(2, 4, Some(shape(4, 2, 2)))]),
        ),
        (
            "no shape",
            Box::new(|p| p.role_sets = vec![workers(2, 4, None)]),
        ),
        (
            "no comm",
            Box::new(move |p| p.role_sets = role_with_comm(None)),
        ),
        (
            "comm one entry",
            Box::new(move |p| p.role_sets = role_with_comm(Some(comm(Collective::AllReduce, 0)))),
        ),
        (
            "comm bytes",
            Box::new(move |p| p.role_sets = role_with_comm(Some(comm(Collective::AllReduce, 1)))),
        ),
        (
            "comm collective",
            Box::new(move |p| p.role_sets = role_with_comm(Some(comm(Collective::AllGather, 0)))),
        ),
        (
            "second role set",
            Box::new(|p| {
                p.role_sets
                    .push(RoleSet::new("eval", 1, 1, None, None).unwrap())
            }),
        ),
        (
            "gpu by model",
            Box::new(|p| p.gpu = GpuSelector::Model(GpuModel::H100Sxm)),
        ),
        (
            "gpu by memory",
            Box::new(|p| p.gpu = GpuSelector::MinMemory { mib: 80_000 }),
        ),
        (
            "gpu any-of smaller",
            Box::new(|p| p.gpu = GpuSelector::AnyOf([GpuModel::H100Sxm].into())),
        ),
        (
            "gpu any-of builtin vs other",
            Box::new(|p| p.gpu = GpuSelector::AnyOf([GpuModel::H100Sxm, GpuModel::B200].into())),
        ),
        (
            "mig slice",
            Box::new(|p| {
                p.slice = mig();
                p.isolation = IsolationLevel::Shared;
            }),
        ),
        (
            "required domain",
            Box::new(|p| p.require = vec![rack("r12"), by_id(8)]),
        ),
        (
            "required label",
            Box::new(|p| p.require = vec![rack("r13"), by_id(7)]),
        ),
        ("forbidden domain", Box::new(|p| p.forbid = vec![by_id(4)])),
        (
            "required moved to forbidden",
            Box::new(|p| {
                p.require = vec![rack("r12")];
                p.forbid = vec![by_id(3), by_id(7)];
            }),
        ),
        ("no plane", Box::new(|p| p.plane = None)),
        ("plane 0", Box::new(|p| p.plane = Some(PlaneId::new(0)))),
        (
            "shared isolation",
            Box::new(|p| p.isolation = IsolationLevel::Shared),
        ),
        (
            "nvlink isolation",
            Box::new(|p| p.isolation = IsolationLevel::ExclusiveNvlinkDomain),
        ),
        ("no spread", Box::new(|p| p.spread_across = None)),
        (
            "spread across leaf",
            Box::new(|p| p.spread_across = Some(TopologyLevel::Leaf)),
        ),
        ("no firmware", Box::new(|p| p.min_firmware = None)),
        (
            "empty firmware",
            Box::new(|p| p.min_firmware = Some(String::new())),
        ),
        (
            "firmware",
            Box::new(|p| p.min_firmware = Some("24.05".into())),
        ),
        (
            "bias",
            Box::new(|p| p.preferences.bias = PlacementBias::Pack),
        ),
        (
            "no preferred domains",
            Box::new(|p| p.preferences.preferred_domains.clear()),
        ),
        (
            "preferred 9 then 8",
            Box::new(|p| p.preferences.preferred_domains = vec![by_id(9), by_id(8)]),
        ),
        (
            "preferred 8 then 9",
            Box::new(|p| p.preferences.preferred_domains = vec![by_id(8), by_id(9)]),
        ),
        (
            "no crossing limit",
            Box::new(|p| p.preferences.max_oversubscribed_crossings = None),
        ),
        (
            "crossing limit 0",
            Box::new(|p| p.preferences.max_oversubscribed_crossings = Some(0)),
        ),
        ("no spares", Box::new(|p| p.spares = None)),
        ("spares 2 per 64", Box::new(|p| p.spares = Some((2, 64)))),
        ("spares 1 per 32", Box::new(|p| p.spares = Some((1, 32)))),
        ("spares 64 per 1", Box::new(|p| p.spares = Some((64, 1)))),
        ("not preemptible", Box::new(|p| p.preemptible = false)),
        (
            "checkpoint grace",
            Box::new(|p| p.checkpoint_grace = 30_001),
        ),
        ("no min replicas", Box::new(|p| p.min_replicas = None)),
        ("min replicas 0", Box::new(|p| p.min_replicas = Some(0))),
        ("no max replicas", Box::new(|p| p.max_replicas = None)),
        ("max replicas 3", Box::new(|p| p.max_replicas = Some(3))),
        (
            "min and max swapped in meaning",
            Box::new(|p| {
                p.min_replicas = Some(2);
                p.max_replicas = None;
            }),
        ),
        (
            "no expected runtime",
            Box::new(|p| p.expected_runtime = None),
        ),
        (
            "expected runtime 0",
            Box::new(|p| p.expected_runtime = Some(0)),
        ),
    ];

    let mut seen = vec![("the reference", reference().build().unwrap().spec_hash())];
    for (what, change) in &changes {
        let changed = reference().with(|p| change(p)).build();
        let workload = changed.unwrap_or_else(|e| panic!("{what} should stay valid: {e}"));
        let hash = workload.spec_hash();
        if let Some((other, _)) = seen.iter().find(|(_, h)| *h == hash) {
            panic!("changing {what} gives the same hash as {other}");
        }
        seen.push((what, hash));
    }
    assert_eq!(seen.len(), changes.len() + 1);
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

fn any_kind() -> impl Strategy<Value = WorkloadKind> {
    prop::sample::select(WorkloadKind::ALL.to_vec())
}

/// Parts that always build into a valid workload.
fn valid_parts() -> impl Strategy<Value = Parts> {
    let roles = prop::collection::vec((1u32..5, 1u32..5, any::<bool>()), 1..4);
    let selectors = (
        prop::collection::vec(0u32..5, 0..4),
        prop::collection::vec(5u32..10, 0..4),
        prop::collection::vec(0u32..10, 0..3),
    );
    let lifecycle = (
        any::<bool>(),
        0u64..100_000,
        prop::option::of((0u32..4, 0u32..4)),
        prop::option::of(0u64..1_000_000),
    );
    let misc = (
        prop::option::of((1u32..4, 1u32..100)),
        prop::option::of(0u32..3),
        prop::option::of(prop::sample::select(TopologyLevel::ALL.to_vec())),
        prop::option::of(0u32..3),
        any::<bool>(),
        0u32..3,
    );
    (
        any_kind(),
        roles,
        selectors,
        lifecycle,
        misc,
        "[a-c]{1,3}",
        any::<u64>(),
    )
        .prop_map(
            |(kind, roles, (require, forbid, preferred), lifecycle, misc, name, submitted_at)| {
                let (preemptible, checkpoint_grace, bounds, expected_runtime) = lifecycle;
                let (spares, plane, spread_across, crossings, spread_bias, isolation) = misc;
                let role_sets = roles
                    .into_iter()
                    .enumerate()
                    .map(|(i, (replicas, gpus, shaped))| {
                        let shape = match kind {
                            _ if !shaped => None,
                            WorkloadKind::Training => Some(shape(gpus, replicas, 1)),
                            WorkloadKind::Inference => Some(shape(gpus, 1, 1)),
                            _ => Some(shape(replicas, gpus, 1)),
                        };
                        let comm = shape.as_ref().map(CommProfile::default_for);
                        RoleSet::new(format!("role-{i}"), replicas, gpus, shape, comm).unwrap()
                    })
                    .collect();
                Parts {
                    id: format!("w-{name}"),
                    tenant: format!("t-{name}"),
                    project: "p".into(),
                    queue: "q".into(),
                    priority_class: "normal".into(),
                    kind,
                    role_sets,
                    gpu: GpuSelector::MinMemory {
                        mib: u64::from(isolation),
                    },
                    slice: GpuSlice::Whole,
                    require: require.into_iter().map(by_id).collect(),
                    forbid: forbid.into_iter().map(by_id).collect(),
                    plane: plane.map(PlaneId::new),
                    isolation: [
                        IsolationLevel::Shared,
                        IsolationLevel::ExclusiveNode,
                        IsolationLevel::ExclusiveNvlinkDomain,
                    ][isolation as usize],
                    spread_across,
                    min_firmware: None,
                    preferences: Preferences {
                        bias: if spread_bias {
                            PlacementBias::Spread
                        } else {
                            PlacementBias::Pack
                        },
                        preferred_domains: preferred.into_iter().map(by_id).collect(),
                        max_oversubscribed_crossings: crossings,
                    },
                    spares,
                    preemptible,
                    checkpoint_grace,
                    min_replicas: bounds.map(|(a, b)| a.min(b)),
                    max_replicas: bounds.map(|(a, b)| a.max(b)),
                    expected_runtime,
                    submitted_at,
                }
            },
        )
}

proptest! {
    #[test]
    fn valid_workloads_round_trip_and_keep_their_hash(parts in valid_parts()) {
        let w = parts.clone().build().unwrap();

        let total: u64 = parts
            .role_sets
            .iter()
            .map(|r| u64::from(r.replicas()) * u64::from(r.gpus_per_replica()))
            .sum();
        prop_assert_eq!(u64::from(w.total_gpus()), total);

        let text = serde_json::to_string(&w).unwrap();
        let back: Workload = serde_json::from_str(&text).unwrap();
        prop_assert_eq!(&back, &w);
        prop_assert_eq!(back.spec_hash(), w.spec_hash());
        prop_assert_eq!(w.clone().spec_hash(), w.spec_hash());
        // Built a second time from the same inputs, it is the same again.
        prop_assert_eq!(parts.build().unwrap().spec_hash(), w.spec_hash());
    }

    #[test]
    fn equal_specs_hash_equal_whatever_the_id_and_time(
        parts in valid_parts(), id in "[a-z]{1,8}", submitted_at in any::<u64>(),
    ) {
        let original = parts.clone().build().unwrap();
        let resubmitted = parts
            .with(|p| {
                p.id = id;
                p.submitted_at = submitted_at;
                p.require.reverse();
                p.forbid.reverse();
            })
            .build()
            .unwrap();
        prop_assert_eq!(resubmitted.spec_hash(), original.spec_hash());
    }

    #[test]
    fn different_specs_hash_differently(a in valid_parts(), b in valid_parts()) {
        let (wa, wb) = (a.build().unwrap(), b.build().unwrap());
        // Compare the specs through their JSON, minus the two ignored fields.
        let spec = |w: &Workload| {
            let mut doc = serde_json::to_value(w).unwrap();
            let fields = doc.as_object_mut().unwrap();
            fields.remove("id");
            fields.remove("submitted_at");
            doc
        };
        prop_assert_eq!(wa.spec_hash() == wb.spec_hash(), spec(&wa) == spec(&wb));
    }

    #[test]
    fn role_set_shape_check_agrees_with_a_reference(
        kind in any_kind(), replicas in 1u32..6, gpus in 1u32..6, tp in 1u32..6, dp in 1u32..6,
    ) {
        let world = tp * dp;
        let role = RoleSet::new("r", replicas, gpus, Some(shape(tp, dp, 1)), None).unwrap();
        let expected_ok = match kind {
            WorkloadKind::Training => world == replicas * gpus,
            WorkloadKind::Inference => world == gpus,
            WorkloadKind::Batch | WorkloadKind::Interactive => true,
        };
        prop_assert_eq!(role.validate_for(kind).is_ok(), expected_ok);
        prop_assert_eq!(role.total_gpus(), replicas * gpus);
    }

    #[test]
    fn role_set_counts_are_valid_iff_positive_and_fit(
        replicas in prop_oneof![0u32..4, Just(65_536u32), Just(u32::MAX)],
        gpus in prop_oneof![0u32..4, Just(65_536u32), Just(u32::MAX)],
    ) {
        let product = u64::from(replicas) * u64::from(gpus);
        let expected_ok = replicas > 0 && gpus > 0 && product <= u64::from(u32::MAX);
        let result = RoleSet::new("r", replicas, gpus, None, None);
        prop_assert_eq!(result.is_ok(), expected_ok);
        if let Ok(role) = result {
            prop_assert_eq!(u64::from(role.total_gpus()), product);
        }
    }

    #[test]
    fn workload_rejects_exactly_duplicate_role_names(
        names in prop::collection::vec("[ab]", 1..5),
    ) {
        let unique = names.iter().collect::<BTreeSet<_>>().len() == names.len();
        let result = reference()
            .with(|p| {
                p.kind = WorkloadKind::Batch;
                p.role_sets =
                    names.iter().map(|n| RoleSet::new(n.as_str(), 1, 1, None, None).unwrap()).collect();
            })
            .build();
        prop_assert_eq!(result.is_ok(), unique);
        if let Ok(w) = result {
            // Role sets keep the order submitted.
            let stored: Vec<&str> = w.role_sets().iter().map(RoleSet::name).collect();
            prop_assert_eq!(stored, names.iter().map(String::as_str).collect::<Vec<_>>());
        }
    }

    #[test]
    fn lifecycle_is_valid_iff_min_does_not_exceed_max(
        min in prop::option::of(0u32..4), max in prop::option::of(0u32..4),
    ) {
        let result = LifecyclePolicy::new(false, DurationMs::ZERO, min, max, None);
        let expected_ok = !matches!((min, max), (Some(a), Some(b)) if a > b);
        prop_assert_eq!(result.is_ok(), expected_ok);
        let wire = json!({"min_replicas": min, "max_replicas": max});
        prop_assert_eq!(serde_json::from_value::<LifecyclePolicy>(wire).is_ok(), expected_ok);
    }
}
