//! Fixtures shared by the integration tests.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use topsched_index::{ClusterSnapshot, IndexConfig};
use topsched_model::allocation::{Allocation, AllocationState, RankAssignment};
use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, Preferences, SparePolicy,
};
use topsched_model::gpu::{GpuModel, GpuSlice, GpuSpec};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_model::ids::{
    Attempt, DomainId, Epoch, GpuId, LinkId, PlaneId, RailId, Revision, Timestamp, WorkloadId,
};
use topsched_model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::topology::{Endpoint, LinkKind, SwitchRole, TopologyLevel};
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_placement::{plan_workload, PlacementRequest, WorkloadPlan};
use topsched_topology::{Topology, TopologyBuilder};

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// GPUs per node of [`Mini`].
pub const NODE_GPUS: u32 = 4;

/// A small three-tier cluster with two GPU models, labels and an odd
/// node, built by hand so every filter has something to bite on.
///
/// ```text
/// site ──────────────────────── core switch
/// ├── pod0 ──────────────────── spine S0
/// │   ├── rg0  zone=a ───────── leaf L0
/// │   │   ├── node 0   H100   firmware 1.2.0    GPUs  0– 3
/// │   │   └── node 1   H100   firmware 1.10.0   GPUs  4– 7
/// │   └── rg1  zone=b ───────── leaf L1
/// │       └── node 2   H100   firmware 2.0      GPUs  8–11
/// └── pod1 ──────────────────── spine S1
///     └── rg2  zone=a ───────── leaf L2 (plane 0), leaf L3 (plane 1)
///         ├── node 3   B200   firmware 1.9      GPUs 12–15
///         └── node 4   H100   no firmware label GPUs 16–19, plane 1 only
/// ```
///
/// Every node is its own NVLink domain and has two PCIe switches, each
/// with two GPUs and one NIC: GPUs `4n` and `4n + 1` share NIC `2n`, GPUs
/// `4n + 2` and `4n + 3` share NIC `2n + 1`. NICs are on plane 0, except
/// node 4's, which are on plane 1. An H100 has 81 920 MiB; a B200 has
/// 196 608 MiB.
///
/// Acceptable-GPU counts of the largest domain per level:
///
/// | Level | H100 | B200 | any |
/// | --- | --- | --- | --- |
/// | PcieSwitch | 2 | 2 | 2 |
/// | Node, NvlinkDomain | 4 | 4 | 4 |
/// | Leaf | 8 (rg0) | 4 | 8 |
/// | SpineGroup | 12 (pod0) | 4 | 12 |
/// | Site | 16 | 4 | 20 |
pub struct Mini {
    pub topology: Arc<Topology>,
    pub site: DomainId,
    pub pods: [DomainId; 2],
    pub leaves: [DomainId; 3],
    /// Per node: its NVLink domain.
    pub nvl: [DomainId; 5],
    /// Per node: its Node-level domain.
    pub node: [DomainId; 5],
    /// Per node: its two PCIe switch domains.
    pub pcie: [[DomainId; 2]; 5],
    /// The leaf-to-spine and spine-to-core links, in the order L0–S0,
    /// L1–S0, L2–S1, S0–C0, S1–C0.
    pub fabric: [LinkId; 5],
}

pub fn h100() -> GpuSpec {
    GpuSpec::new(GpuModel::H100Sxm, 81_920, 7_200_000, true).unwrap()
}

pub fn b200() -> GpuSpec {
    GpuSpec::new(GpuModel::B200, 196_608, 14_400_000, false).unwrap()
}

pub fn mini() -> Mini {
    let mut b = TopologyBuilder::new();
    let labelled = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    };
    let site = b.add_domain(TopologyLevel::Site, None, "site", BTreeMap::new());
    let pod = |b: &mut TopologyBuilder, name: &str| {
        b.add_domain(TopologyLevel::SpineGroup, Some(site), name, BTreeMap::new())
    };
    let pods = [pod(&mut b, "pod0"), pod(&mut b, "pod1")];
    let mut leaf = |name: &str, parent: DomainId, zone: &str| {
        b.add_domain(
            TopologyLevel::Leaf,
            Some(parent),
            name,
            labelled(&[("zone", zone)]),
        )
    };
    let leaves = [
        leaf("rg0", pods[0], "a"),
        leaf("rg1", pods[0], "b"),
        leaf("rg2", pods[1], "a"),
    ];

    let plane = |p: u32| Some(PlaneId::new(p));
    let l0 = b.add_switch(SwitchRole::Leaf, plane(0), leaves[0]);
    let l1 = b.add_switch(SwitchRole::Leaf, plane(0), leaves[1]);
    let l2 = b.add_switch(SwitchRole::Leaf, plane(0), leaves[2]);
    let l3 = b.add_switch(SwitchRole::Leaf, plane(1), leaves[2]);
    let s0 = b.add_switch(SwitchRole::Spine, plane(0), pods[0]);
    let s1 = b.add_switch(SwitchRole::Spine, plane(0), pods[1]);
    let c0 = b.add_switch(SwitchRole::Core, plane(0), site);

    // (leaf domain, leaf switch, plane, GPU, firmware label)
    let nodes = [
        (leaves[0], l0, 0, h100(), Some("1.2.0")),
        (leaves[0], l0, 0, h100(), Some("1.10.0")),
        (leaves[1], l1, 0, h100(), Some("2.0")),
        (leaves[2], l2, 0, b200(), Some("1.9")),
        (leaves[2], l3, 1, h100(), None),
    ];
    let mut nvl = Vec::new();
    let mut node_domains = Vec::new();
    let mut pcie = Vec::new();
    for (n, (rg, leaf_switch, nic_plane, spec, firmware)) in nodes.into_iter().enumerate() {
        let nvlink = b.add_domain(
            TopologyLevel::NvlinkDomain,
            Some(rg),
            format!("nvl{n}"),
            BTreeMap::new(),
        );
        let labels = firmware.map_or_else(BTreeMap::new, |v| labelled(&[("firmware", v)]));
        let domain = b.add_domain(
            TopologyLevel::Node,
            Some(nvlink),
            format!("node{n}"),
            labels,
        );
        let node = b.add_node(domain);
        let mut switches = Vec::new();
        for p in 0..2u16 {
            let switch = b.add_domain(
                TopologyLevel::PcieSwitch,
                Some(domain),
                format!("node{n}/pcie{p}"),
                BTreeMap::new(),
            );
            switches.push(switch);
            for _ in 0..2 {
                b.add_gpu(node, spec.clone(), nvlink, switch, 0);
            }
            let nic = b.add_nic(
                node,
                RailId::new(p),
                PlaneId::new(nic_plane),
                switch,
                0,
                400_000,
            );
            b.add_link(
                Endpoint::Nic(nic),
                Endpoint::Switch(leaf_switch),
                LinkKind::Infiniband,
                400_000,
                10_000,
            );
        }
        nvl.push(nvlink);
        node_domains.push(domain);
        pcie.push([switches[0], switches[1]]);
    }

    let mut fabric = |x, y| {
        b.add_link(
            Endpoint::Switch(x),
            Endpoint::Switch(y),
            LinkKind::Infiniband,
            400_000,
            10_000,
        )
    };
    let fabric = [
        fabric(l0, s0),
        fabric(l1, s0),
        fabric(l2, s1),
        fabric(s0, c0),
        fabric(s1, c0),
    ];
    Mini {
        topology: Arc::new(b.build().expect("the mini topology is valid")),
        site,
        pods,
        leaves,
        nvl: nvl.try_into().unwrap(),
        node: node_domains.try_into().unwrap(),
        pcie: pcie.try_into().unwrap(),
        fabric,
    }
}

pub fn gpu(id: u32) -> GpuId {
    GpuId::new(id)
}

pub fn gpus(ids: impl IntoIterator<Item = u32>) -> Vec<GpuId> {
    ids.into_iter().map(GpuId::new).collect()
}

pub fn workload_id(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

pub fn shape(tp: u32, pp: u32, dp: u32, ep: u32, cp: u32) -> ParallelismShape {
    ParallelismShape::new(tp, pp, dp, ep, cp).unwrap()
}

pub fn profile(entries: &[(ParallelDim, Collective, u64)]) -> CommProfile {
    CommProfile::new(
        entries
            .iter()
            .map(|&(dim, collective, bytes_per_step)| {
                (
                    dim,
                    CommEntry {
                        collective,
                        bytes_per_step,
                    },
                )
            })
            .collect(),
    )
}

pub fn role(
    name: &str,
    replicas: u32,
    gpus_per_replica: u32,
    shape: Option<ParallelismShape>,
    comm: Option<CommProfile>,
) -> RoleSet {
    RoleSet::new(name, replicas, gpus_per_replica, shape, comm).unwrap()
}

/// Whole H100s, anywhere.
pub fn any_h100() -> Constraints {
    Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm))
}

/// Whole GPUs chosen by `selector`, with the other constraints as given.
#[derive(Clone, Default)]
pub struct Rules {
    pub require: Vec<DomainSelector>,
    pub forbid: Vec<DomainSelector>,
    pub plane: Option<PlaneId>,
    pub isolation: IsolationLevel,
    pub min_firmware: Option<String>,
}

impl Rules {
    pub fn on(self, selector: GpuSelector) -> Constraints {
        Constraints::new(
            selector,
            GpuSlice::Whole,
            self.require,
            self.forbid,
            self.plane,
            self.isolation,
            None,
            self.min_firmware,
        )
    }

    pub fn h100(self) -> Constraints {
        self.on(GpuSelector::Model(GpuModel::H100Sxm))
    }
}

pub fn by_id(domain: DomainId) -> DomainSelector {
    DomainSelector::ById(domain)
}

pub fn by_label(level: TopologyLevel, key: &str, value: &str) -> DomainSelector {
    DomainSelector::ByLabel {
        level,
        key: key.into(),
        value: value.into(),
    }
}

pub fn workload(
    name: &str,
    kind: WorkloadKind,
    role_sets: Vec<RoleSet>,
    constraints: Constraints,
    spares: SparePolicy,
) -> Workload {
    Workload::new(
        workload_id(name),
        "tenant".parse().unwrap(),
        "project".parse().unwrap(),
        "queue".parse().unwrap(),
        "normal".parse().unwrap(),
        kind,
        role_sets,
        constraints,
        Preferences::default(),
        spares,
        LifecyclePolicy::default(),
        Timestamp::from_millis(0),
    )
    .unwrap()
}

/// The request of a training workload `job` with the single role
/// `worker`, shaped as given.
pub fn training_request(
    shape: ParallelismShape,
    comm: Option<CommProfile>,
    constraints: Constraints,
) -> PlacementRequest {
    let roles = vec![role("worker", shape.world_size(), 1, Some(shape), comm)];
    let job = workload(
        "job",
        WorkloadKind::Training,
        roles,
        constraints,
        SparePolicy::NONE,
    );
    match plan_workload(&job).unwrap() {
        WorkloadPlan::Gang(gang) => gang.requests()[0].clone(),
        other => panic!("expected a gang, got {other:?}"),
    }
}

pub fn empty_snapshot(topology: &Arc<Topology>) -> ClusterSnapshot {
    ClusterSnapshot::empty(
        Arc::clone(topology),
        Arc::new(IndexConfig::default()),
        Revision::ZERO,
    )
    .unwrap()
}

pub fn snapshot_with(
    topology: &Arc<Topology>,
    records: Vec<HealthRecord>,
    allocations: Vec<Allocation>,
    reservations: Vec<Reservation>,
) -> ClusterSnapshot {
    ClusterSnapshot::from_parts(
        Arc::clone(topology),
        Arc::new(IndexConfig::default()),
        Revision::ZERO,
        records,
        allocations,
        reservations,
    )
    .unwrap()
}

pub fn record(component: ComponentRef, state: HealthState) -> HealthRecord {
    HealthRecord::new(
        component,
        state,
        RiskScore::MIN,
        Vec::new(),
        Timestamp::from_millis(0),
    )
}

/// A running allocation of workload `w-<id>` with rank `i` on `ranks[i]`.
pub fn running(id: &str, ranks: &[GpuId], spares: &[GpuId]) -> Allocation {
    let ranks = (0u32..)
        .zip(ranks)
        .map(|(rank, &gpu)| RankAssignment {
            rank,
            role: "worker".into(),
            gpu,
            nic: None,
        })
        .collect();
    Allocation::new(
        id.parse().unwrap(),
        workload_id(&format!("w-{id}")),
        Attempt::ZERO,
        Epoch::ZERO,
        ranks,
        Vec::new(),
        None,
        Vec::new(),
        spares.to_vec(),
        AllocationState::Running,
    )
    .unwrap()
}

/// An active reservation for workload `for_workload`.
pub fn reservation(id: &str, for_workload: &str, claims: &[(DomainId, u32)]) -> Reservation {
    Reservation::new(
        id.parse().unwrap(),
        workload_id(for_workload),
        claims
            .iter()
            .map(|&(domain, gpus)| DomainClaim::new(domain, gpus).unwrap())
            .collect(),
        Timestamp::from_millis(10),
        Timestamp::from_millis(20),
        Timestamp::from_millis(30),
        ReservationState::Active,
    )
    .unwrap()
}

// ---------------------------------------------------------------------
// Mapping, bandwidth, spares and scoring fixtures
// ---------------------------------------------------------------------

use topsched_model::ids::NicId;
use topsched_model::reasons::ReasonCode;
use topsched_placement::rank_map::min_cut;
use topsched_placement::shape_planner;
use topsched_placement::{
    FilterSet, PlacementConfig, PlacementPlan, RankSlot, Selection, SelectionPart,
};
use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};

/// An HGX SuperPOD of `sus` scalable units of `nodes_per_su` nodes.
///
/// A node has 8 H100s on 4 PCIe switches. GPU `g` is GPU `g % 8` of node
/// `g / 8`, and node `n` is in unit `n / nodes_per_su`. NIC `g` is on rail
/// and plane `g % 8`, on the PCIe switch of GPU `g`; that switch's two
/// GPUs, `2i` and `2i + 1` of the node, both have its two NICs, and
/// `choose_nic` gives both the one on the lower plane: NIC `2i`.
pub fn hgx(sus: u32, nodes_per_su: u32) -> Arc<Topology> {
    let params = HgxSuperpodParams {
        num_sus: sus,
        nodes_per_su,
        ..HgxSuperpodParams::default()
    };
    Arc::new(hgx_superpod::generate(&params).unwrap())
}

/// The NVLink domains inside `domain`, in ID order.
pub fn nvlink_domains_in(topology: &Topology, domain: DomainId) -> Vec<DomainId> {
    let level = topology.domain(domain).unwrap().level();
    topology
        .domains_at(TopologyLevel::NvlinkDomain)
        .iter()
        .copied()
        .filter(|&nvlink| topology.ancestor(nvlink, level) == Some(domain))
        .collect()
}

/// A health record with a risk score.
pub fn record_risk(component: ComponentRef, state: HealthState, risk: u16) -> HealthRecord {
    HealthRecord::new(
        component,
        state,
        RiskScore::new(risk).unwrap(),
        Vec::new(),
        Timestamp::from_millis(0),
    )
}

pub fn slot(rank: u32, gpu_id: u32, nic: Option<u32>) -> RankSlot {
    RankSlot {
        rank,
        role: "worker".into(),
        gpu: GpuId::new(gpu_id),
        nic: nic.map(NicId::new),
    }
}

/// A training request with everything compiled for it.
pub struct Job {
    pub request: PlacementRequest,
    pub plan: PlacementPlan,
    pub filters: FilterSet,
}

/// The training job `job`, role `worker`, planned and compiled against
/// `topology` with the default configuration.
pub fn job(
    topology: &Topology,
    shape: ParallelismShape,
    comm: Option<CommProfile>,
    constraints: Constraints,
) -> Job {
    try_job(topology, shape, comm, constraints).unwrap()
}

pub fn try_job(
    topology: &Topology,
    shape: ParallelismShape,
    comm: Option<CommProfile>,
    constraints: Constraints,
) -> Result<Job, ReasonCode> {
    let config = PlacementConfig::default();
    let request = training_request(shape, comm, constraints);
    let plan = shape_planner::plan(topology, &request, &config)?;
    let filters = FilterSet::compile(topology, &request, &config).unwrap();
    Ok(Job {
        request,
        plan,
        filters,
    })
}

/// A selection that puts every rank in `child`, filling its NVLink
/// domains in ID order.
pub fn whole(topology: &Topology, scope: DomainId, child: DomainId, total: u32) -> Selection {
    selection_of(topology, scope, vec![(child, (0..total).collect())])
}

/// A selection from an assignment of ranks to children, as
/// `min_cut::split` returns it, each child filling its NVLink domains in
/// ID order.
pub fn selection_of(
    topology: &Topology,
    scope: DomainId,
    assignment: Vec<(DomainId, Vec<u32>)>,
) -> Selection {
    Selection {
        scope,
        parts: assignment
            .into_iter()
            .map(|(child, ranks)| SelectionPart {
                child,
                nvlink_domains: nvlink_domains_in(topology, child),
                ranks,
            })
            .collect(),
    }
}

/// Splits `job` across `children` by their capacities and turns the
/// result into a selection under `scope`.
pub fn split_selection(
    topology: &Topology,
    job: &Job,
    scope: DomainId,
    children: &[(DomainId, u32)],
) -> Result<Selection, ReasonCode> {
    let assignment = min_cut::split(&job.plan, &job.request.shape, children)?;
    Ok(selection_of(topology, scope, assignment))
}

/// A data-parallel profile that moves `bytes` in the Data dimension and
/// as much again in the Tensor dimension.
pub fn data_comm(bytes: u64) -> CommProfile {
    profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, bytes),
        (ParallelDim::Data, Collective::AllReduce, bytes),
    ])
}
