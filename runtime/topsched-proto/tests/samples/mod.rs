//! Core values for the conversion tests: a seeded generator of valid
//! values of every core type the API carries, and a few written out by
//! hand with every field set, for the tests that break one field at a
//! time and say exactly what must come back.
//!
//! [`corpus`] hands every generated value to a [`Visit`], with the
//! message type that mirrors it: the round-trip test and the rejection
//! test walk the same values.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use topsched_admission::queue::CheckState;
use topsched_cycle::rng::{DetRng, SplitMix64};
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
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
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
use topsched_placement::{ScoreBreakdown, ScoreTerm};
use topsched_proto::{v1, ConvertError};
use topsched_topology::generators::{
    DualPlaneParams, FabricParams, FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};
use topsched_topology::spec::{
    DomainSpec, GpuSpecEntry, LinkSpec, NicSpec, NodeSpec, SwitchSpec, TopologySpec,
};

// ---------------------------------------------------------------------
// Every variant of every enum that carries nothing, in the core's order
// ---------------------------------------------------------------------

pub const SWITCH_ROLES: [SwitchRole; 4] = [
    SwitchRole::Leaf,
    SwitchRole::Spine,
    SwitchRole::Core,
    SwitchRole::NvSwitch,
];
pub const LINK_KINDS: [LinkKind; 4] = [
    LinkKind::Nvlink,
    LinkKind::Infiniband,
    LinkKind::Ethernet,
    LinkKind::Pcie,
];
pub const COLLECTIVES: [Collective; 5] = [
    Collective::AllReduce,
    Collective::AllGather,
    Collective::ReduceScatter,
    Collective::AllToAll,
    Collective::PointToPoint,
];
pub const ISOLATION_LEVELS: [IsolationLevel; 3] = [
    IsolationLevel::Shared,
    IsolationLevel::ExclusiveNode,
    IsolationLevel::ExclusiveNvlinkDomain,
];
pub const PLACEMENT_BIASES: [PlacementBias; 2] = [PlacementBias::Pack, PlacementBias::Spread];
pub const CHECK_STATES: [CheckState; 3] =
    [CheckState::Pending, CheckState::Ready, CheckState::Rejected];
pub const KNOWN_MODELS: [GpuModel; 5] = [
    GpuModel::H100Sxm,
    GpuModel::H200Sxm,
    GpuModel::B200,
    GpuModel::Gb200,
    GpuModel::B300,
];

// ---------------------------------------------------------------------
// The generator
// ---------------------------------------------------------------------

/// A seeded source of valid core values. The numbers it makes lean on
/// the edges: zero, one and the largest a type holds come up often.
pub struct Rng(SplitMix64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(SplitMix64::new(seed))
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.0.below(n)
    }

    pub fn flip(&mut self) -> bool {
        self.below(2) == 1
    }

    pub fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize].clone()
    }

    pub fn opt<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> Option<T> {
        self.flip().then(|| f(self))
    }

    /// Up to `max` items.
    pub fn vec<T>(&mut self, max: u64, mut f: impl FnMut(&mut Self) -> T) -> Vec<T> {
        (0..self.below(max + 1)).map(|_| f(self)).collect()
    }

    pub fn u32(&mut self) -> u32 {
        match self.below(8) {
            0 => 0,
            1 => 1,
            2 => u32::MAX,
            3 => self.0.next_u64() as u32,
            _ => self.below(1_000) as u32,
        }
    }

    pub fn u64(&mut self) -> u64 {
        match self.below(8) {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            3 => self.0.next_u64(),
            // Past 32 bits, and a time of day.
            4 => 5_000_000_000 + self.below(1_000),
            _ => 1_765_152_000_000 + self.below(86_400_000),
        }
    }

    /// Never zero.
    pub fn positive(&mut self) -> u64 {
        self.u64().max(1)
    }

    pub fn u8(&mut self) -> u8 {
        match self.below(4) {
            0 => 0,
            1 => u8::MAX,
            _ => self.below(256) as u8,
        }
    }

    pub fn u16(&mut self) -> u16 {
        match self.below(4) {
            0 => 0,
            1 => u16::MAX,
            _ => self.below(65_536) as u16,
        }
    }

    /// A name of `[a-z0-9-]` that starts and ends with a letter or a
    /// digit, of 1 to `max` characters; the shortest and the longest
    /// come up often.
    pub fn name(&mut self, max: usize) -> String {
        const ALNUM: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
        let len = match self.below(6) {
            0 => 1,
            1 => max,
            _ => 1 + self.below(max.min(12) as u64) as usize,
        };
        (0..len)
            .map(|at| {
                let inside = at > 0 && at + 1 < len;
                if inside && self.below(6) == 0 {
                    '-'
                } else {
                    self.pick(ALNUM) as char
                }
            })
            .collect()
    }

    /// A name ID of any kind.
    pub fn id<T: TryFrom<String>>(&mut self) -> T
    where
        T::Error: fmt::Debug,
    {
        T::try_from(self.name(63)).expect("a valid name")
    }

    /// Free text: anything goes, the empty string and what is not ASCII
    /// included.
    pub fn text(&mut self) -> String {
        self.pick(&[
            "",
            "xid 79",
            "72 asked, 64 free",
            "pkey table full",
            "Zürich — rack 12",
            "排队中",
            "a\nb\tc \"quoted\"",
            "535.104.05",
        ])
        .to_owned()
    }

    pub fn timestamp(&mut self) -> Timestamp {
        Timestamp::from_millis(self.u64())
    }
}

// ---------------------------------------------------------------------
// Generated values: the topology
// ---------------------------------------------------------------------

pub fn gpu_model(r: &mut Rng) -> GpuModel {
    if r.below(3) == 0 {
        GpuModel::other(r.name(32)).unwrap()
    } else {
        r.pick(&KNOWN_MODELS)
    }
}

pub fn gpu_spec(r: &mut Rng) -> GpuSpec {
    GpuSpec::new(gpu_model(r), r.positive(), r.u64(), r.flip()).unwrap()
}

pub fn mig_profile(r: &mut Rng) -> MigProfile {
    let name = r.pick(&["1g.10gb", "3g.40gb", "7g.80gb", "1g.10gb+me", "a"]);
    MigProfile::new(name, 1 + r.below(7) as u8, r.positive()).unwrap()
}

pub fn endpoint(r: &mut Rng) -> Endpoint {
    match r.below(3) {
        0 => Endpoint::Gpu(GpuId::new(r.u32())),
        1 => Endpoint::Nic(NicId::new(r.u32())),
        _ => Endpoint::Switch(SwitchId::new(r.u32())),
    }
}

pub fn level(r: &mut Rng) -> TopologyLevel {
    r.pick(&TopologyLevel::ALL)
}

pub fn labels(r: &mut Rng) -> BTreeMap<String, String> {
    r.vec(3, |r| {
        (
            r.pick(&["rack", "zone", "team", "Cost-Center", ""])
                .to_owned(),
            r.text(),
        )
    })
    .into_iter()
    .collect()
}

pub fn domain(r: &mut Rng) -> Domain {
    let id = r.u32();
    let level = level(r);
    let parent = (level != TopologyLevel::Site).then(|| {
        let parent = r.u32();
        // A domain is not its own parent.
        DomainId::new(if parent == id { id ^ 1 } else { parent })
    });
    Domain::new(DomainId::new(id), level, parent, r.text(), labels(r)).unwrap()
}

pub fn gpu(r: &mut Rng) -> Gpu {
    Gpu {
        id: GpuId::new(r.u32()),
        node: NodeId::new(r.u32()),
        spec: gpu_spec(r),
        nvlink_domain: DomainId::new(r.u32()),
        pcie_switch: DomainId::new(r.u32()),
        numa_node: r.u8(),
    }
}

pub fn nic(r: &mut Rng) -> Nic {
    Nic::new(
        NicId::new(r.u32()),
        NodeId::new(r.u32()),
        RailId::new(r.u16()),
        PlaneId::new(r.u32()),
        DomainId::new(r.u32()),
        r.u8(),
        r.positive(),
    )
    .unwrap()
}

/// Up to `max` different numbers, in no particular order.
pub fn distinct(r: &mut Rng, max: u64) -> Vec<u32> {
    let set: BTreeSet<u32> = r.vec(max, Rng::u32).into_iter().collect();
    let mut items: Vec<u32> = set.into_iter().collect();
    r.0.shuffle(&mut items);
    items
}

pub fn node(r: &mut Rng) -> Node {
    Node::new(
        NodeId::new(r.u32()),
        DomainId::new(r.u32()),
        distinct(r, 8).into_iter().map(GpuId::new).collect(),
        distinct(r, 4).into_iter().map(NicId::new).collect(),
    )
    .unwrap()
}

pub fn switch(r: &mut Rng) -> Switch {
    Switch {
        id: SwitchId::new(r.u32()),
        role: r.pick(&SWITCH_ROLES),
        plane: r.opt(|r| PlaneId::new(r.u32())),
        domain: DomainId::new(r.u32()),
    }
}

pub fn link(r: &mut Rng) -> Link {
    let a = endpoint(r);
    let b = loop {
        let b = endpoint(r);
        if b != a {
            break b;
        }
    };
    let oversubscription = r.pick(&[10_000, 10_001, 20_000, 40_000, u32::MAX]);
    Link::new(
        LinkId::new(r.u32()),
        a,
        b,
        r.pick(&LINK_KINDS),
        r.positive(),
        oversubscription,
    )
    .unwrap()
}

pub fn component(r: &mut Rng) -> ComponentRef {
    let id = r.u32();
    match r.below(7) {
        0 => ComponentRef::Gpu(GpuId::new(id)),
        1 => ComponentRef::Nic(NicId::new(id)),
        2 => ComponentRef::Node(NodeId::new(id)),
        3 => ComponentRef::Link(LinkId::new(id)),
        4 => ComponentRef::Switch(SwitchId::new(id)),
        5 => ComponentRef::Plane(PlaneId::new(id)),
        _ => ComponentRef::Domain(DomainId::new(id)),
    }
}

pub fn health_record(r: &mut Rng) -> HealthRecord {
    let risk = r.pick(&[0, 1, 250, 999, 1_000]);
    HealthRecord::new(
        component(r),
        r.pick(&HealthState::ALL),
        RiskScore::new(risk).unwrap(),
        r.vec(3, Rng::text),
        r.timestamp(),
    )
}

pub fn fabric(r: &mut Rng) -> FabricParams {
    FabricParams {
        nic_bandwidth_mbps: r.u64(),
        link_bandwidth_mbps: r.u64(),
        oversubscription_bp: r.u32(),
        link_kind: r.pick(&LINK_KINDS),
    }
}

pub fn fat_tree(r: &mut Rng) -> FatTreeParams {
    FatTreeParams {
        k: r.u32(),
        gpus_per_node: r.u32(),
        gpu: gpu_spec(r),
        fabric: fabric(r),
    }
}

pub fn hgx_superpod(r: &mut Rng) -> HgxSuperpodParams {
    HgxSuperpodParams {
        num_sus: r.u32(),
        nodes_per_su: r.u32(),
        gpus_per_node: r.u32(),
        pcie_switches_per_node: r.u32(),
        spines_per_rail: r.u32(),
        gpu: gpu_spec(r),
        fabric: fabric(r),
    }
}

pub fn nvl72_su(r: &mut Rng) -> Nvl72SuParams {
    Nvl72SuParams {
        num_sus: r.u32(),
        racks_per_su: r.u32(),
        trays_per_rack: r.u32(),
        gpus_per_tray: r.u32(),
        leaves_per_rail: r.u32(),
        spines_per_rail: r.u32(),
        cores_per_rail: r.u32(),
        gpu: gpu_spec(r),
        fabric: fabric(r),
    }
}

pub fn dual_plane(r: &mut Rng) -> DualPlaneParams {
    DualPlaneParams {
        segments: r.u32(),
        nodes_per_segment: r.u32(),
        gpus_per_node: r.u32(),
        aggs_per_plane: r.u32(),
        gpu: gpu_spec(r),
        fabric: fabric(r),
    }
}

pub fn generator(r: &mut Rng) -> GeneratorSpec {
    match r.below(4) {
        0 => GeneratorSpec::FatTree(fat_tree(r)),
        1 => GeneratorSpec::HgxSuperpod(hgx_superpod(r)),
        2 => GeneratorSpec::Nvl72Su(nvl72_su(r)),
        _ => GeneratorSpec::DualPlane(dual_plane(r)),
    }
}

pub fn domain_spec(r: &mut Rng) -> DomainSpec {
    DomainSpec {
        name: r.text(),
        level: level(r),
        parent: r.opt(Rng::text),
        labels: labels(r),
    }
}

pub fn node_spec(r: &mut Rng) -> NodeSpec {
    NodeSpec {
        name: r.text(),
        domain: r.text(),
    }
}

pub fn gpu_spec_entry(r: &mut Rng) -> GpuSpecEntry {
    GpuSpecEntry {
        name: r.opt(Rng::text),
        node: r.text(),
        spec: gpu_spec(r),
        nvlink_domain: r.text(),
        pcie_switch: r.text(),
        numa_node: r.u8(),
    }
}

pub fn nic_spec(r: &mut Rng) -> NicSpec {
    NicSpec {
        name: r.text(),
        node: r.text(),
        rail: r.u16(),
        plane: r.u32(),
        pcie_switch: r.text(),
        numa_node: r.u8(),
        bandwidth_mbps: r.u64(),
    }
}

pub fn switch_spec(r: &mut Rng) -> SwitchSpec {
    SwitchSpec {
        name: r.text(),
        role: r.pick(&SWITCH_ROLES),
        plane: r.opt(Rng::u32),
        domain: r.text(),
    }
}

pub fn link_spec(r: &mut Rng) -> LinkSpec {
    LinkSpec {
        a: r.text(),
        b: r.text(),
        kind: r.pick(&LINK_KINDS),
        bandwidth_mbps: r.u64(),
        oversubscription_bp: r.u32(),
    }
}

pub fn topology_spec(r: &mut Rng) -> TopologySpec {
    if r.flip() {
        TopologySpec::Generated {
            generator: generator(r),
        }
    } else {
        TopologySpec::Explicit {
            domains: r.vec(3, domain_spec),
            nodes: r.vec(2, node_spec),
            gpus: r.vec(3, gpu_spec_entry),
            nics: r.vec(2, nic_spec),
            switches: r.vec(2, switch_spec),
            links: r.vec(2, link_spec),
        }
    }
}

// ---------------------------------------------------------------------
// Generated values: workloads
// ---------------------------------------------------------------------

pub fn shape(r: &mut Rng) -> ParallelismShape {
    let ep = 1 + r.below(3) as u32;
    let dp = ep * (1 + r.below(3) as u32);
    ParallelismShape::new(
        1 + r.below(4) as u32,
        1 + r.below(3) as u32,
        dp,
        ep,
        1 + r.below(2) as u32,
    )
    .unwrap()
}

pub fn comm(r: &mut Rng) -> CommProfile {
    CommProfile::new(
        r.vec(5, |r| {
            (
                r.pick(&ParallelDim::ALL),
                CommEntry {
                    collective: r.pick(&COLLECTIVES),
                    bytes_per_step: r.u64(),
                },
            )
        })
        .into_iter()
        .collect(),
    )
}

pub fn gpu_selector(r: &mut Rng) -> GpuSelector {
    match r.below(3) {
        0 => GpuSelector::Model(gpu_model(r)),
        1 => GpuSelector::AnyOf(r.vec(4, gpu_model).into_iter().collect()),
        _ => GpuSelector::MinMemory { mib: r.u64() },
    }
}

pub fn gpu_slice(r: &mut Rng) -> GpuSlice {
    if r.flip() {
        GpuSlice::Whole
    } else {
        GpuSlice::Mig(mig_profile(r))
    }
}

pub fn domain_selector(r: &mut Rng) -> DomainSelector {
    if r.flip() {
        DomainSelector::ById(DomainId::new(r.u32()))
    } else {
        DomainSelector::ByLabel {
            level: level(r),
            key: r.pick(&["rack", "zone", ""]).to_owned(),
            value: r.text(),
        }
    }
}

pub fn constraints(r: &mut Rng) -> Constraints {
    let slice = gpu_slice(r);
    // A MIG slice shares its GPU.
    let isolation = if slice.is_whole() {
        r.pick(&ISOLATION_LEVELS)
    } else {
        IsolationLevel::Shared
    };
    let require = r.vec(3, domain_selector);
    // Nothing is both required and forbidden.
    let forbid: Vec<DomainSelector> = r
        .vec(3, domain_selector)
        .into_iter()
        .filter(|selector| !require.contains(selector))
        .collect();
    let constraints = Constraints::new(
        gpu_selector(r),
        slice,
        require,
        forbid,
        r.opt(|r| PlaneId::new(r.u32())),
        isolation,
        r.opt(level),
        r.opt(Rng::text),
    );
    constraints.validate().unwrap();
    constraints
}

pub fn preferences(r: &mut Rng) -> Preferences {
    Preferences {
        bias: r.pick(&PLACEMENT_BIASES),
        preferred_domains: r.vec(3, domain_selector),
        max_oversubscribed_crossings: r.opt(Rng::u32),
    }
}

pub fn spare_policy(r: &mut Rng) -> SparePolicy {
    let ratio = r.opt(|r| (r.u32().max(1), r.u32().max(1)));
    SparePolicy::new(ratio).unwrap()
}

pub fn lifecycle(r: &mut Rng) -> LifecyclePolicy {
    let (a, b) = (r.u32(), r.u32());
    LifecyclePolicy::new(
        r.flip(),
        DurationMs::from_millis(r.u64()),
        r.opt(|_| a.min(b)),
        r.opt(|_| a.max(b)),
        r.opt(|r| DurationMs::from_millis(r.u64())),
    )
    .unwrap()
}

/// A role set that fits a workload of `kind`: under training a shape's
/// world is every GPU of the role, under inference those of one replica.
pub fn role_set_for(r: &mut Rng, kind: WorkloadKind, name: String) -> RoleSet {
    let shape = r.opt(shape);
    let (replicas, gpus) = match (kind, &shape) {
        (WorkloadKind::Training, Some(shape)) if r.flip() => (1, shape.world_size()),
        (WorkloadKind::Training, Some(shape)) => (shape.world_size(), 1),
        (WorkloadKind::Inference, Some(shape)) => (1 + r.below(8) as u32, shape.world_size()),
        _ => (1 + r.below(8) as u32, 1 + r.below(8) as u32),
    };
    RoleSet::new(name, replicas, gpus, shape, r.opt(comm)).unwrap()
}

pub fn role_set(r: &mut Rng) -> RoleSet {
    let name = r.name(63);
    role_set_for(r, WorkloadKind::Batch, name)
}

pub fn workload(r: &mut Rng) -> Workload {
    let kind = r.pick(&WorkloadKind::ALL);
    let role_sets = (0..1 + r.below(3))
        .map(|index| role_set_for(r, kind, format!("role-{index}")))
        .collect();
    Workload::new(
        r.id(),
        r.id(),
        r.id(),
        r.id(),
        r.id(),
        kind,
        role_sets,
        constraints(r),
        preferences(r),
        spare_policy(r),
        lifecycle(r),
        r.timestamp(),
    )
    .unwrap()
}

pub fn tenant(r: &mut Rng) -> Tenant {
    Tenant {
        id: r.id(),
        display_name: r.text(),
    }
}

pub fn project(r: &mut Rng) -> Project {
    Project {
        id: r.id(),
        tenant: r.id(),
    }
}

pub fn priority_class(r: &mut Rng) -> PriorityClass {
    PriorityClass {
        name: r.id(),
        value: r.pick(&[i32::MIN, -1, 0, 1, 1_000, i32::MAX]),
        preemptible: r.flip(),
        can_preempt: r.flip(),
    }
}

/// A quota as the conversions write it back: a model with a guarantee
/// has one above zero.
pub fn quota(r: &mut Rng) -> Quota {
    let mut guaranteed = BTreeMap::new();
    let mut limit = BTreeMap::new();
    for model in r.vec(4, gpu_model) {
        let most = r.u32();
        if most > 0 && r.flip() {
            guaranteed.insert(model.clone(), 1 + r.below(u64::from(most)) as u32);
        }
        limit.insert(model, most);
    }
    // A model generated twice keeps its last limit: drop a guarantee
    // above it.
    guaranteed.retain(|model, gpus| *gpus <= limit[model]);
    Quota::new(guaranteed, limit).unwrap()
}

pub fn queue(r: &mut Rng) -> Queue {
    let classes: BTreeSet<String> = (0..1 + r.below(3)).map(|_| r.name(63)).collect();
    let weight = r.pick(&[1, 2, 10, 9_999, 10_000]);
    Queue::new(
        r.id(),
        r.id(),
        r.id(),
        weight,
        quota(r),
        classes
            .into_iter()
            .map(|class| class.try_into().unwrap())
            .collect(),
        r.opt(|r| r.name(63)),
    )
    .unwrap()
}

// ---------------------------------------------------------------------
// Generated values: state
// ---------------------------------------------------------------------

pub fn rank_assignment(r: &mut Rng) -> RankAssignment {
    RankAssignment {
        rank: r.u32(),
        role: r.text(),
        gpu: GpuId::new(r.u32()),
        nic: r.opt(|r| NicId::new(r.u32())),
    }
}

pub fn partition_claim(r: &mut Rng) -> PartitionClaim {
    let mut gpus = distinct(r, 6);
    if gpus.is_empty() {
        gpus.push(r.u32());
    }
    PartitionClaim::new(
        DomainId::new(r.u32()),
        gpus.into_iter().map(GpuId::new).collect(),
    )
    .unwrap()
}

pub fn isolation_claim(r: &mut Rng) -> IsolationClaim {
    if r.flip() {
        IsolationClaim::IbPartition { pkey: r.u16() }
    } else {
        IsolationClaim::TenantNetwork { vni: r.u32() }
    }
}

pub fn bandwidth_reservation(r: &mut Rng) -> BandwidthReservation {
    BandwidthReservation::new(LinkId::new(r.u32()), r.positive()).unwrap()
}

pub fn allocation(r: &mut Rng) -> Allocation {
    // Different GPUs for the ranks and the spares.
    let mut pool = distinct(r, 12);
    if pool.is_empty() {
        pool.push(r.u32());
    }
    let ranks = 1 + r.below(pool.len() as u64) as usize;
    let spares: Vec<GpuId> = pool.split_off(ranks).into_iter().map(GpuId::new).collect();
    let assignments: Vec<RankAssignment> = pool
        .iter()
        .enumerate()
        .map(|(rank, gpu)| RankAssignment {
            rank: rank as u32,
            role: r.pick(&["worker", "ps", ""]).to_owned(),
            gpu: GpuId::new(*gpu),
            nic: r.opt(|r| NicId::new(r.u32())),
        })
        .collect();
    // Partitions of the ranks' GPUs, each GPU in one at most.
    let mut partitions = Vec::new();
    let mut rest = pool.as_slice();
    while !rest.is_empty() && r.flip() {
        let (taken, left) = rest.split_at(1 + r.below(rest.len() as u64) as usize);
        partitions.push(
            PartitionClaim::new(
                DomainId::new(r.u32()),
                taken.iter().copied().map(GpuId::new).collect(),
            )
            .unwrap(),
        );
        rest = left;
    }
    let bandwidth = distinct(r, 3)
        .into_iter()
        .map(|link| BandwidthReservation::new(LinkId::new(link), r.positive()).unwrap())
        .collect();
    Allocation::new(
        r.id(),
        r.id(),
        Attempt::new(r.u32()),
        Epoch::new(r.u64()),
        assignments,
        partitions,
        r.opt(isolation_claim),
        bandwidth,
        spares,
        r.pick(&AllocationState::ALL),
    )
    .unwrap()
}

pub fn domain_claim(r: &mut Rng) -> DomainClaim {
    DomainClaim::new(DomainId::new(r.u32()), r.u32().max(1)).unwrap()
}

pub fn reservation(r: &mut Rng) -> Reservation {
    let mut domains = distinct(r, 4);
    if domains.is_empty() {
        domains.push(r.u32());
    }
    let claims = domains
        .into_iter()
        .map(|domain| DomainClaim::new(DomainId::new(domain), 1 + r.below(512) as u32).unwrap())
        .collect();
    // created ≤ expected start < expires.
    let mut times = [r.u64(), r.u64(), r.u64()];
    times.sort_unstable();
    if times[1] == times[2] {
        if times[2] == u64::MAX {
            times[1] -= 1;
            times[0] = times[0].min(times[1]);
        } else {
            times[2] += 1;
        }
    }
    Reservation::new(
        r.id(),
        r.id(),
        claims,
        Timestamp::from_millis(times[0]),
        Timestamp::from_millis(times[1]),
        Timestamp::from_millis(times[2]),
        r.pick(&ReservationState::ALL),
    )
    .unwrap()
}

pub fn backfill_window(r: &mut Rng) -> BackfillWindow {
    BackfillWindow {
        domain: DomainId::new(r.u32()),
        free_until: r.timestamp(),
        gpus: r.u32(),
    }
}

pub fn score(r: &mut Rng) -> ScoreBreakdown {
    ScoreBreakdown {
        terms: r
            .vec(7, |r| (r.pick(&ScoreTerm::ALL), r.u64()))
            .into_iter()
            .collect(),
        total: r.u64(),
    }
}

pub fn reason(r: &mut Rng) -> Reason {
    Reason {
        code: r.pick(&ReasonCode::ALL),
        level: r.opt(level),
        domain: r.opt(|r| DomainId::new(r.u32())),
        detail: r.text(),
        count: r.u32(),
    }
}

pub fn reason_trail(r: &mut Rng) -> ReasonTrail {
    ReasonTrail::from(r.vec(5, reason))
}

pub fn decision_record(r: &mut Rng) -> DecisionRecord {
    let kind = r.pick(&DecisionKind::ALL);
    let mut top_reasons = r.vec(5, reason);
    if DecisionRecord::needs_reason(kind) && top_reasons.is_empty() {
        top_reasons.push(reason(r));
    }
    let record = DecisionRecord {
        cycle: r.u64(),
        revision: Revision::new(r.u64()),
        policy_fingerprint: r.u64(),
        workload: r.opt(Rng::id),
        kind,
        admission: r.opt(Rng::text),
        scope: r.opt(|r| DomainId::new(r.u32())),
        score: r.opt(score),
        top_reasons,
        notes: r.vec(3, Rng::text),
    };
    record.validate().unwrap();
    record
}

/// How many kinds of signal the core has.
pub const SIGNAL_KINDS: u64 = 12;

/// The signal of the `kind`-th kind, in the core's order.
pub fn signal_of(r: &mut Rng, kind: u64) -> Signal {
    match kind {
        0 => Signal::FabricReady { allocation: r.id() },
        1 => Signal::FabricFailed {
            allocation: r.id(),
            detail: r.text(),
        },
        2 => Signal::Bound { allocation: r.id() },
        3 => Signal::BindFailed {
            allocation: r.id(),
            detail: r.text(),
        },
        4 => Signal::Started { allocation: r.id() },
        5 => Signal::JobFinished { workload: r.id() },
        6 => Signal::ReleaseConfirmed { allocation: r.id() },
        7 => Signal::CheckpointAck { workload: r.id() },
        8 => Signal::Withdraw { workload: r.id() },
        9 => Signal::AdmissionCheck {
            workload: r.id(),
            check: r.text(),
            state: r.pick(&CHECK_STATES),
        },
        10 => Signal::SpareSwap {
            allocation: r.id(),
            failed_gpu: GpuId::new(r.u32()),
        },
        _ => Signal::ScaleReplicas {
            workload: r.id(),
            replicas: r.u32(),
        },
    }
}

pub fn signal(r: &mut Rng) -> Signal {
    let kind = r.below(SIGNAL_KINDS);
    signal_of(r, kind)
}

pub fn gpus(r: &mut Rng) -> Vec<GpuId> {
    r.vec(4, |r| GpuId::new(r.u32()))
}

pub fn notice(r: &mut Rng) -> Notice {
    match r.below(6) {
        0 => Notice::CheckpointRequested {
            workload: r.id(),
            deadline: r.timestamp(),
            reason: reason(r),
        },
        1 => Notice::PreemptRequested {
            victim: r.id(),
            allocation: r.id(),
            requester: r.id(),
            deadline: r.timestamp(),
        },
        2 => Notice::ReleaseRequested { allocation: r.id() },
        3 => Notice::RebindRequired {
            allocation: r.id(),
            added: gpus(r),
            removed: gpus(r),
        },
        4 => Notice::ReservationCreated(r.id()),
        _ => Notice::Warning {
            code: r.text(),
            detail: r.text(),
        },
    }
}

// ---------------------------------------------------------------------
// The corpus
// ---------------------------------------------------------------------

/// What is done with every value of the corpus: `C` is the core type,
/// `P` the message that mirrors it, `ty` the message's name in the
/// schema.
pub trait Visit {
    fn visit<C, P>(&mut self, ty: &'static str, value: C)
    where
        C: TryFrom<P, Error = ConvertError> + PartialEq + fmt::Debug + Clone + 'static,
        P: for<'a> From<&'a C>
            + prost::Message
            + Default
            + PartialEq
            + fmt::Debug
            + Clone
            + 'static;
}

/// How many core types the corpus has values of.
pub const CORPUS_TYPES: usize = 55;

/// `rounds` values of every core type the API carries, to `visit`.
pub fn corpus(r: &mut Rng, rounds: usize, v: &mut impl Visit) {
    for _ in 0..rounds {
        // common.proto
        v.visit::<_, v1::Reason>("Reason", reason(r));
        v.visit::<_, v1::ReasonTrail>("ReasonTrail", reason_trail(r));
        // topology.proto
        v.visit::<_, v1::GpuModel>("GpuModel", gpu_model(r));
        v.visit::<_, v1::GpuSpec>("GpuSpec", gpu_spec(r));
        v.visit::<_, v1::MigProfile>("MigProfile", mig_profile(r));
        v.visit::<_, v1::Endpoint>("Endpoint", endpoint(r));
        v.visit::<_, v1::Domain>("Domain", domain(r));
        v.visit::<_, v1::Gpu>("Gpu", gpu(r));
        v.visit::<_, v1::Nic>("Nic", nic(r));
        v.visit::<_, v1::Node>("Node", node(r));
        v.visit::<_, v1::Switch>("Switch", switch(r));
        v.visit::<_, v1::Link>("Link", link(r));
        v.visit::<_, v1::ComponentRef>("ComponentRef", component(r));
        v.visit::<_, v1::HealthRecord>("HealthRecord", health_record(r));
        v.visit::<_, v1::FabricParams>("FabricParams", fabric(r));
        v.visit::<_, v1::FatTreeParams>("FatTreeParams", fat_tree(r));
        v.visit::<_, v1::HgxSuperpodParams>("HgxSuperpodParams", hgx_superpod(r));
        v.visit::<_, v1::Nvl72SuParams>("Nvl72SuParams", nvl72_su(r));
        v.visit::<_, v1::DualPlaneParams>("DualPlaneParams", dual_plane(r));
        v.visit::<_, v1::GeneratorSpec>("GeneratorSpec", generator(r));
        v.visit::<_, v1::DomainSpec>("DomainSpec", domain_spec(r));
        v.visit::<_, v1::NodeSpec>("NodeSpec", node_spec(r));
        v.visit::<_, v1::GpuSpecEntry>("GpuSpecEntry", gpu_spec_entry(r));
        v.visit::<_, v1::NicSpec>("NicSpec", nic_spec(r));
        v.visit::<_, v1::SwitchSpec>("SwitchSpec", switch_spec(r));
        v.visit::<_, v1::LinkSpec>("LinkSpec", link_spec(r));
        v.visit::<_, v1::TopologySpec>("TopologySpec", topology_spec(r));
        // workload.proto
        v.visit::<_, v1::ParallelismShape>("ParallelismShape", shape(r));
        v.visit::<_, v1::CommProfile>("CommProfile", comm(r));
        v.visit::<_, v1::GpuSelector>("GpuSelector", gpu_selector(r));
        v.visit::<_, v1::GpuSlice>("GpuSlice", gpu_slice(r));
        v.visit::<_, v1::DomainSelector>("DomainSelector", domain_selector(r));
        v.visit::<_, v1::Constraints>("Constraints", constraints(r));
        v.visit::<_, v1::Preferences>("Preferences", preferences(r));
        v.visit::<_, v1::SparePolicy>("SparePolicy", spare_policy(r));
        v.visit::<_, v1::LifecyclePolicy>("LifecyclePolicy", lifecycle(r));
        v.visit::<_, v1::RoleSet>("RoleSet", role_set(r));
        v.visit::<_, v1::Workload>("Workload", workload(r));
        v.visit::<_, v1::Tenant>("Tenant", tenant(r));
        v.visit::<_, v1::Project>("Project", project(r));
        v.visit::<_, v1::Queue>("Queue", queue(r));
        v.visit::<_, v1::PriorityClass>("PriorityClass", priority_class(r));
        // state.proto
        v.visit::<_, v1::RankAssignment>("RankAssignment", rank_assignment(r));
        v.visit::<_, v1::PartitionClaim>("PartitionClaim", partition_claim(r));
        v.visit::<_, v1::IsolationClaim>("IsolationClaim", isolation_claim(r));
        v.visit::<_, v1::BandwidthReservation>("BandwidthReservation", bandwidth_reservation(r));
        v.visit::<_, v1::Allocation>("Allocation", allocation(r));
        v.visit::<_, v1::DomainClaim>("DomainClaim", domain_claim(r));
        v.visit::<_, v1::Reservation>("Reservation", reservation(r));
        v.visit::<_, v1::BackfillWindow>("BackfillWindow", backfill_window(r));
        v.visit::<_, v1::ScoreBreakdown>("ScoreBreakdown", score(r));
        v.visit::<_, v1::DecisionRecord>("DecisionRecord", decision_record(r));
        v.visit::<_, v1::CheckState>("CheckState", r.pick(&CHECK_STATES));
        v.visit::<_, v1::Signal>("Signal", signal(r));
        v.visit::<_, v1::Notice>("Notice", notice(r));
    }
}

// ---------------------------------------------------------------------
// Written out by hand: every field set, every list with two entries
// ---------------------------------------------------------------------

pub fn at(millis: u64) -> Timestamp {
    Timestamp::from_millis(millis)
}

pub const NOW: u64 = 1_765_152_000_000;

pub fn h100() -> GpuSpec {
    GpuSpec::new(GpuModel::H100Sxm, 81_920, 7_200_000, true).unwrap()
}

pub fn full_reason() -> Reason {
    Reason::new(ReasonCode::NoNvlinkDomainFits)
        .at_level(TopologyLevel::NvlinkDomain)
        .in_domain(DomainId::new(4))
        .with_detail("72 asked, 64 free")
        .with_count(3)
}

pub fn full_domain() -> Domain {
    Domain::new(
        DomainId::new(3),
        TopologyLevel::Leaf,
        Some(DomainId::new(1)),
        "leaf0",
        BTreeMap::from([
            ("rack".to_owned(), "r12".to_owned()),
            ("zone".to_owned(), "a".to_owned()),
        ]),
    )
    .unwrap()
}

pub fn full_gpu() -> Gpu {
    Gpu {
        id: GpuId::new(7),
        node: NodeId::new(1),
        spec: h100(),
        nvlink_domain: DomainId::new(4),
        pcie_switch: DomainId::new(6),
        numa_node: 1,
    }
}

pub fn full_nic() -> Nic {
    Nic::new(
        NicId::new(2),
        NodeId::new(1),
        RailId::new(3),
        PlaneId::new(1),
        DomainId::new(6),
        1,
        400_000,
    )
    .unwrap()
}

pub fn full_node() -> Node {
    Node::new(
        NodeId::new(1),
        DomainId::new(5),
        vec![GpuId::new(7), GpuId::new(8)],
        vec![NicId::new(2), NicId::new(3)],
    )
    .unwrap()
}

pub fn full_link() -> Link {
    Link::new(
        LinkId::new(4),
        Endpoint::Nic(NicId::new(2)),
        Endpoint::Switch(SwitchId::new(3)),
        LinkKind::Infiniband,
        400_000,
        20_000,
    )
    .unwrap()
}

pub fn full_health_record() -> HealthRecord {
    HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(7)),
        HealthState::Suspect,
        RiskScore::new(250).unwrap(),
        vec!["ecc errors".into(), "xid 79".into()],
        at(NOW),
    )
}

pub fn full_explicit_topology() -> TopologySpec {
    TopologySpec::Explicit {
        domains: vec![
            DomainSpec {
                name: "site".into(),
                level: TopologyLevel::Site,
                parent: None,
                labels: BTreeMap::new(),
            },
            DomainSpec {
                name: "leaf0".into(),
                level: TopologyLevel::Leaf,
                parent: Some("site".into()),
                labels: BTreeMap::from([
                    ("rack".to_owned(), "r12".to_owned()),
                    ("zone".to_owned(), "a".to_owned()),
                ]),
            },
        ],
        nodes: vec![NodeSpec {
            name: "node0".into(),
            domain: "node0".into(),
        }],
        gpus: vec![
            GpuSpecEntry {
                name: Some("gpu0".into()),
                node: "node0".into(),
                spec: h100(),
                nvlink_domain: "nvl0".into(),
                pcie_switch: "node0/pcie0".into(),
                numa_node: 0,
            },
            GpuSpecEntry {
                name: Some("gpu1".into()),
                node: "node0".into(),
                spec: h100(),
                nvlink_domain: "nvl0".into(),
                pcie_switch: "node0/pcie0".into(),
                numa_node: 1,
            },
        ],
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

pub fn full_generated_topology() -> TopologySpec {
    TopologySpec::Generated {
        generator: GeneratorSpec::Nvl72Su(Nvl72SuParams::default()),
    }
}

pub fn label_selector() -> DomainSelector {
    DomainSelector::ByLabel {
        level: TopologyLevel::Leaf,
        key: "rack".into(),
        value: "r12".into(),
    }
}

pub fn full_comm() -> CommProfile {
    CommProfile::new(BTreeMap::from([
        (
            ParallelDim::Tensor,
            CommEntry {
                collective: Collective::AllReduce,
                bytes_per_step: 1 << 20,
            },
        ),
        (
            ParallelDim::Data,
            CommEntry {
                collective: Collective::AllReduce,
                bytes_per_step: 1 << 30,
            },
        ),
    ]))
}

pub fn full_constraints() -> Constraints {
    Constraints::new(
        GpuSelector::AnyOf(BTreeSet::from([GpuModel::H100Sxm, GpuModel::H200Sxm])),
        GpuSlice::Mig(MigProfile::new("1g.10gb", 1, 10_240).unwrap()),
        vec![DomainSelector::ById(DomainId::new(4)), label_selector()],
        vec![
            DomainSelector::ById(DomainId::new(8)),
            DomainSelector::ById(DomainId::new(9)),
        ],
        Some(PlaneId::new(1)),
        IsolationLevel::Shared,
        Some(TopologyLevel::Node),
        Some("535.104".into()),
    )
}

/// A training workload of two role sets, with everything said.
pub fn full_workload() -> Workload {
    let shape = ParallelismShape::new(2, 1, 2, 1, 1).unwrap();
    Workload::new(
        "train-llm".parse().unwrap(),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        "training".parse().unwrap(),
        "normal".parse().unwrap(),
        WorkloadKind::Training,
        vec![
            RoleSet::new("worker", 2, 2, Some(shape), Some(full_comm())).unwrap(),
            RoleSet::new("ps", 1, 4, Some(shape), Some(full_comm())).unwrap(),
        ],
        full_constraints(),
        Preferences {
            bias: PlacementBias::Spread,
            preferred_domains: vec![DomainSelector::ById(DomainId::new(5)), label_selector()],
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
        at(NOW),
    )
    .unwrap()
}

pub fn full_queue() -> Queue {
    Queue::new(
        "training".parse().unwrap(),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        10,
        Quota::new(
            BTreeMap::from([(GpuModel::H100Sxm, 64), (GpuModel::B200, 8)]),
            BTreeMap::from([(GpuModel::H100Sxm, 128), (GpuModel::B200, 16)]),
        )
        .unwrap(),
        vec!["high".parse().unwrap(), "normal".parse().unwrap()],
        Some("pool".into()),
    )
    .unwrap()
}

pub fn full_allocation() -> Allocation {
    let rank = |rank: u32, gpu: u32, nic: u32| RankAssignment {
        rank,
        role: "worker".into(),
        gpu: GpuId::new(gpu),
        nic: Some(NicId::new(nic)),
    };
    Allocation::new(
        "alloc-7".parse().unwrap(),
        "train-llm".parse().unwrap(),
        Attempt::new(2),
        Epoch::new(5),
        vec![rank(0, 7, 2), rank(1, 8, 3), rank(2, 16, 4), rank(3, 17, 5)],
        vec![
            PartitionClaim::new(DomainId::new(4), vec![GpuId::new(7), GpuId::new(8)]).unwrap(),
            PartitionClaim::new(DomainId::new(5), vec![GpuId::new(16), GpuId::new(17)]).unwrap(),
        ],
        Some(IsolationClaim::IbPartition { pkey: 0x8001 }),
        vec![
            BandwidthReservation::new(LinkId::new(4), 100_000).unwrap(),
            BandwidthReservation::new(LinkId::new(9), 50_000).unwrap(),
        ],
        vec![GpuId::new(20), GpuId::new(21)],
        AllocationState::Running,
    )
    .unwrap()
}

pub fn full_reservation() -> Reservation {
    Reservation::new(
        "resv-3".parse().unwrap(),
        "train-llm".parse().unwrap(),
        vec![
            DomainClaim::new(DomainId::new(4), 8).unwrap(),
            DomainClaim::new(DomainId::new(5), 16).unwrap(),
        ],
        at(NOW),
        at(NOW + 600_000),
        at(NOW + 1_200_000),
        ReservationState::Active,
    )
    .unwrap()
}

pub fn full_score() -> ScoreBreakdown {
    let mut score = ScoreBreakdown::new();
    score.add(ScoreTerm::Hops, 4, 10);
    score.add(ScoreTerm::Fragmentation, 2, 5);
    score
}

pub fn full_decision_record() -> DecisionRecord {
    DecisionRecord {
        cycle: 41,
        revision: Revision::new(1_207),
        policy_fingerprint: 0x5eed,
        workload: Some("train-llm".parse().unwrap()),
        kind: DecisionKind::Pending,
        admission: Some("admitted: within quota".into()),
        scope: Some(DomainId::new(4)),
        score: Some(full_score()),
        top_reasons: vec![full_reason(), Reason::new(ReasonCode::QuotaExceeded)],
        notes: vec!["tried the fast path".into()],
    }
}
