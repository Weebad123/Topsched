//! Random gangs and random replicas, checked by an independent validator.
//!
//! `Placer::place_gang` and `ReplicaPlacer::place_replicas` are run on
//! hundreds of random jobs over random cluster states: held GPUs, sick
//! GPUs and NICs, reservations, isolation, plane pins, required and
//! forbidden domains. Every outcome is handed to a validator that is
//! written against the documented contract of an outcome and shares
//! nothing with the search but the filters and the stages the search is
//! documented to call.
//!
//! The validator asks two questions.
//!
//! * **Correctness.** Is everything a `Placed` outcome claims true? Every
//!   rank on a usable GPU, tensor groups inside one NVLink domain,
//!   isolation and reservations honoured, the bandwidth, spares and score
//!   the ones the stages give, and the whole thing an allocation the
//!   indexes accept.
//! * **Completeness.** Was a `Pending` outcome right to give up? For the
//!   jobs where an oracle can tell without searching, a `Pending` outcome
//!   is a violation: a one-role job that fits under one leaf switch must
//!   be placed; one that fits the cluster in whole tensor groups must be
//!   placed unless its bandwidth cannot be reserved; a replica must be
//!   placed while some NVLink domain has room. For replicas the oracle
//!   also says which NVLink domain each one must get.
//!
//! The number of violations must be zero, and the tests assert that
//! enough outcomes of each kind were seen for that to mean something. A
//! second pair of tests breaks good outcomes in every way the validator
//! knows and checks that it notices.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use common::{
    b200, by_id, empty_snapshot, gpu, hgx, mini, profile, record_risk, reservation, role, running,
    shape, snapshot_with, workload, workload_id, GIB, MIB,
};
use topsched_index::{ClusterSnapshot, IndexConfig};
use topsched_model::allocation::{Allocation, BandwidthReservation};
use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, PlacementBias, SparePolicy,
};
use topsched_model::gpu::{GpuModel, GpuSlice};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability};
use topsched_model::ids::{Attempt, DomainId, Epoch, GpuId, LinkId, NicId, PlaneId, Revision};
use topsched_model::reasons::{ReasonCode, ReasonTrail};
use topsched_model::reservation::{Reservation, ReservationState};
use topsched_model::shape::{Collective, ParallelDim};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::WorkloadKind;
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_placement::bandwidth::reservations;
use topsched_placement::rank_map::affinity::{choose_nic, gpus_per_node};
use topsched_placement::scoring::weights::SPREAD_BIAS_WEIGHT;
use topsched_placement::scoring::{score, CandidateParts};
use topsched_placement::search::budget::Budget;
use topsched_placement::search::Placer;
use topsched_placement::shape_planner;
use topsched_placement::{
    plan_workload, Candidate, FilterSet, GangPlacement, GangRequest, Overlay, PlacementConfig,
    PlacementOutcome, PlacementPlan, PlacementRequest, RankSlot, ReplicaPlacer, ScoreBreakdown,
    ScoreTerm, Weights, WorkloadPlan,
};
use topsched_topology::generators::{fat_tree, nvl72_su, FatTreeParams, Nvl72SuParams};
use topsched_topology::Topology;

// ---------------------------------------------------------------------
// Random worlds
// ---------------------------------------------------------------------

/// A small deterministic generator (xorshift64*), so that a failure can
/// be reproduced from its seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 33) as u32 % n
    }

    fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u32) as usize]
    }
}

/// A cluster the random jobs run on, the GPUs they ask for and the
/// tensor degrees worth trying on it.
struct Arena {
    name: &'static str,
    topology: Arc<Topology>,
    selector: GpuSelector,
    tensor_degrees: &'static [u32],
    ctx: PerfContext,
}

fn arena(
    name: &'static str,
    topology: Arc<Topology>,
    selector: GpuSelector,
    tensor_degrees: &'static [u32],
) -> Arena {
    let ctx = PerfContext::from_arc(Arc::clone(&topology), PerfParams::default()).unwrap();
    Arena {
        name,
        topology,
        selector,
        tensor_degrees,
        ctx,
    }
}

fn arenas() -> Vec<Arena> {
    let racks = Nvl72SuParams {
        num_sus: 2,
        racks_per_su: 2,
        trays_per_rack: 3,
        leaves_per_rail: 2,
        spines_per_rail: 2,
        ..Nvl72SuParams::default()
    };
    let tree = FatTreeParams {
        gpus_per_node: 4,
        ..FatTreeParams::default()
    };
    vec![
        arena(
            "hgx: 3 units of 4 nodes of 8",
            hgx(3, 4),
            GpuSelector::Model(GpuModel::H100Sxm),
            &[1, 2, 4, 8],
        ),
        // A rack is one NVLink domain of 3 trays of 4: tp 8 and 12 span
        // trays.
        arena(
            "racks: 2 units of 2 racks of 12",
            Arc::new(nvl72_su::generate(&racks).unwrap()),
            GpuSelector::Model(GpuModel::Gb200),
            &[1, 2, 3, 4, 8, 12],
        ),
        arena(
            "fat tree: 8 edges of 2 nodes of 4",
            Arc::new(fat_tree::generate(&tree).unwrap()),
            GpuSelector::Model(GpuModel::H100Sxm),
            &[1, 2, 4],
        ),
        // Two models, two planes and an unlabelled node.
        arena(
            "mini",
            mini().topology,
            GpuSelector::MinMemory { mib: 1 },
            &[1, 2, 4],
        ),
    ]
}

/// A random cluster state.
struct World {
    snapshot: ClusterSnapshot,
    records: Vec<HealthRecord>,
    others: Vec<Allocation>,
    held: Vec<Reservation>,
}

impl World {
    fn topology(&self) -> &Topology {
        self.snapshot.topology()
    }

    /// Whether any Active reservation belongs to a workload other than
    /// `workload`.
    fn reserved_against(&self, workload: &str) -> bool {
        let workload = workload_id(workload);
        self.held
            .iter()
            .any(|r| r.state() == ReservationState::Active && *r.workload() != workload)
    }
}

/// A world with random held and sick hardware. `also_held` is held too:
/// the replicas an inference workload already has. `own` is the workload
/// the jobs will be placed for, which may get a reservation of its own.
fn world(rng: &mut Rng, topology: &Arc<Topology>, also_held: &[GpuId], own: &str) -> World {
    let held_percent = rng.pick(&[0, 0, 10, 30, 60]);
    let sick_percent = rng.pick(&[0, 0, 5, 15]);
    let mut held = Vec::new();
    let mut records = Vec::new();
    for device in topology.gpus() {
        if also_held.contains(&device.id) {
            continue;
        }
        if rng.chance(held_percent) {
            held.push(device.id);
        }
        if rng.chance(sick_percent) {
            let state = rng.pick(&[
                HealthState::Quarantined,
                HealthState::Degraded,
                HealthState::Suspect,
            ]);
            let risk = rng.below(1_001) as u16;
            records.push(record_risk(ComponentRef::Gpu(device.id), state, risk));
        } else if rng.chance(10) {
            let risk = rng.below(200) as u16;
            records.push(record_risk(
                ComponentRef::Gpu(device.id),
                HealthState::Healthy,
                risk,
            ));
        }
    }
    for nic in topology.nics() {
        if rng.chance(sick_percent) {
            let state = rng.pick(&[HealthState::Quarantined, HealthState::Degraded]);
            records.push(record_risk(
                ComponentRef::Nic(nic.id()),
                state,
                rng.below(500) as u16,
            ));
        }
    }
    let mut others = Vec::new();
    if !held.is_empty() {
        others.push(running("other", &held, &[]));
    }
    if !also_held.is_empty() {
        others.push(running("siblings", also_held, &[]));
    }

    // Now and then, capacity held for other workloads, at any level from
    // the site down to an NVLink domain, and some held for the job itself.
    let mut reserved = Vec::new();
    if rng.chance(30) {
        let levels = [
            TopologyLevel::Site,
            TopologyLevel::Leaf,
            TopologyLevel::Leaf,
            TopologyLevel::NvlinkDomain,
        ];
        for index in 0..rng.below(3) + 1 {
            let domains = topology.domains_at(rng.pick(&levels));
            let domain = domains[rng.below(domains.len() as u32) as usize];
            let size = topology.gpus_in(domain).len() as u32;
            let gpus = rng.below(size) + 1;
            let owner = if rng.chance(20) { own } else { "someone-else" };
            reserved.push(reservation(
                &format!("hold-{index}"),
                owner,
                &[(domain, gpus)],
            ));
        }
    }
    let snapshot = snapshot_with(topology, records.clone(), others.clone(), reserved.clone());
    World {
        snapshot,
        records,
        others,
        held: reserved,
    }
}

// ---------------------------------------------------------------------
// The validator
// ---------------------------------------------------------------------

/// What the placers were configured with: the validator needs it to say
/// what a correct outcome is.
struct Setup<'a> {
    ctx: &'a PerfContext,
    config: PlacementConfig,
    weights: Weights,
}

/// The whole tensor groups of `tp` that `domain` has room for, counted
/// the slow, obvious way: usable GPUs per node, in whole groups; or, for
/// a group larger than a node, usable GPUs of the domain. The second
/// number is the usable GPUs of the best node.
fn room(
    world: &World,
    filters: &FilterSet,
    overlay: &Overlay,
    domain: DomainId,
    tp: u32,
) -> (u32, u32, u32) {
    let topology = world.topology();
    let isolated = |d| filters.isolation_ok(&world.snapshot, overlay, d);
    if filters.isolation() == IsolationLevel::ExclusiveNvlinkDomain && !isolated(domain) {
        return (0, 0, 0);
    }
    let per_node: Vec<u32> = topology
        .nodes_in(domain)
        .iter()
        .map(|&id| topology.node(id).unwrap())
        .map(|node| {
            if filters.isolation() == IsolationLevel::ExclusiveNode && !isolated(node.domain()) {
                return 0;
            }
            node.gpus()
                .iter()
                .filter(|&&g| filters.gpu_ok(&world.snapshot, overlay, g).is_ok())
                .count() as u32
        })
        .collect();
    let usable: u32 = per_node.iter().sum();
    let best = per_node.iter().copied().max().unwrap_or(0);
    let groups = if tp as usize <= gpus_per_node(topology, domain) {
        per_node.iter().map(|on_node| on_node / tp).sum()
    } else {
        usable / tp
    };
    (groups, usable, best)
}

/// The NVLink domains inside `domain`.
fn nvlink_domains_in(topology: &Topology, domain: DomainId) -> Vec<DomainId> {
    common::nvlink_domains_in(topology, domain)
}

/// Whether some single Leaf-level domain can hold the whole of `request`
/// in whole tensor groups: a placement that needs no search to find.
fn fits_under_one_leaf(
    world: &World,
    filters: &FilterSet,
    overlay: &Overlay,
    request: &PlacementRequest,
) -> bool {
    let topology = world.topology();
    let tp = request.shape.tp();
    topology
        .domains_at(TopologyLevel::Leaf)
        .iter()
        .any(|&leaf| {
            let groups: u32 = nvlink_domains_in(topology, leaf)
                .iter()
                .map(|&d| room(world, filters, overlay, d, tp).0)
                .sum();
            groups * tp >= request.total_gpus
        })
}

/// Whether the cluster as a whole can hold `request` in whole tensor
/// groups: then a mapping exists, whatever else stands in the way.
fn fits_the_cluster(
    world: &World,
    filters: &FilterSet,
    overlay: &Overlay,
    request: &PlacementRequest,
) -> bool {
    let tp = request.shape.tp();
    let groups: u32 = world
        .topology()
        .domains_at(TopologyLevel::NvlinkDomain)
        .iter()
        .map(|&d| room(world, filters, overlay, d, tp).0)
        .sum();
    groups * tp >= request.total_gpus
}

/// Everything wrong with one candidate of one role set, in words. Empty
/// for a correct one. `overlay` holds what the earlier role sets of the
/// gang, or the earlier replicas, took.
fn check_candidate(
    world: &World,
    setup: &Setup<'_>,
    request: &PlacementRequest,
    candidate: &Candidate,
    overlay: &Overlay,
    expect_spares: u32,
) -> Vec<String> {
    let topology = world.topology();
    let snapshot = &world.snapshot;
    let role = &request.role;
    let mut wrong = Vec::new();
    let mut fail = |what: String| wrong.push(format!("role {role}: {what}"));
    let filters = FilterSet::compile(topology, request, &setup.config).unwrap();
    let (total, tp) = (request.total_gpus, request.shape.tp());
    let slots = candidate.ranks();

    // 1. One slot per rank, in order, with the offset and the role.
    if candidate.role() != role {
        fail(format!("the candidate is for role {}", candidate.role()));
    }
    if slots.len() != total as usize {
        fail(format!("{} slots for {total} ranks", slots.len()));
        return wrong;
    }
    for (local, slot) in (0u32..).zip(slots) {
        if slot.rank != request.rank_offset + local {
            fail(format!("slot {local} has rank {}", slot.rank));
        }
        if slot.role != *role {
            fail(format!("rank {local} has role {}", slot.role));
        }
    }

    // 2. No GPU twice among the ranks and the spares.
    let mut seen: Vec<GpuId> = slots
        .iter()
        .map(|s| s.gpu)
        .chain(candidate.spares().iter().copied())
        .collect();
    seen.sort_unstable();
    if seen.windows(2).any(|w| w[0] == w[1]) {
        fail("a GPU is used twice".into());
    }

    for (local, slot) in (0u32..).zip(slots) {
        let device = topology.gpu(slot.gpu).unwrap();
        let node = topology.node(device.node).unwrap();
        // 3. Every GPU passes the filters and the isolation.
        if let Err(code) = filters.gpu_ok(snapshot, overlay, slot.gpu) {
            fail(format!(
                "rank {local}: GPU {} fails gpu_ok with {code}",
                slot.gpu
            ));
        }
        if !filters.isolation_ok(snapshot, overlay, node.domain()) {
            fail(format!("rank {local}: GPU {} breaks isolation", slot.gpu));
        }
        // 4. The NIC is the one choose_nic gives, and a usable NIC of the
        //    GPU.
        if slot.nic != choose_nic(snapshot, &filters, slot.gpu) {
            fail(format!(
                "rank {local}: NIC {:?} is not the chosen one",
                slot.nic
            ));
        }
        if let Some(nic) = slot.nic {
            let own = topology.nics_of(slot.gpu).contains(&nic);
            let alive = snapshot.health().nic(nic).0 != Placeability::Excluded;
            let plane_ok = filters
                .plane()
                .is_none_or(|plane| topology.nic(nic).unwrap().plane() == plane);
            if !(own && alive && plane_ok) {
                fail(format!(
                    "rank {local}: NIC {nic} is not usable by GPU {}",
                    slot.gpu
                ));
            }
        }
        // 5. Every GPU is inside the scope.
        let scope_level = topology.domain(candidate.scope()).unwrap().level();
        if topology.gpu_ancestor(slot.gpu, scope_level) != Some(candidate.scope()) {
            fail(format!(
                "rank {local}: GPU {} is outside the scope",
                slot.gpu
            ));
        }
    }
    // The scope is no wider than the configuration allows.
    let scope_level = topology.domain(candidate.scope()).unwrap().level();
    if scope_level < setup.config.max_scope_level {
        fail(format!(
            "the scope is at {scope_level:?}, wider than allowed"
        ));
    }

    // 6. A tensor group shares an NVLink domain, and a node when it fits
    //    one.
    for (index, group) in slots.chunks(tp as usize).enumerate() {
        let first = topology.gpu(group[0].gpu).unwrap();
        let fits_node = tp as usize <= gpus_per_node(topology, first.nvlink_domain);
        for slot in group {
            let device = topology.gpu(slot.gpu).unwrap();
            if device.nvlink_domain != first.nvlink_domain {
                fail(format!("tensor group {index} spans NVLink domains"));
            }
            if fits_node && device.node != first.node {
                fail(format!(
                    "tensor group {index} spans nodes though it fits one"
                ));
            }
        }
    }

    // 7. One partition per NVLink domain touched, holding the rank GPUs
    //    there.
    let mut by_domain: BTreeMap<DomainId, Vec<GpuId>> = BTreeMap::new();
    for slot in slots {
        let domain = topology.gpu(slot.gpu).unwrap().nvlink_domain;
        by_domain.entry(domain).or_default().push(slot.gpu);
    }
    let claimed: BTreeMap<DomainId, Vec<GpuId>> = candidate
        .partitions()
        .iter()
        .map(|p| (p.nvlink_domain(), p.gpus().to_vec()))
        .collect();
    for gpus in by_domain.values_mut() {
        gpus.sort_unstable();
    }
    if claimed != by_domain || claimed.len() != candidate.partitions().len() {
        fail("the partitions are not the rank GPUs by NVLink domain".into());
    }

    // 8. The spares: as many as asked for, dependable, usable, isolated.
    if candidate.spares().len() != expect_spares as usize {
        fail(format!(
            "{} spares for {expect_spares} asked",
            candidate.spares().len()
        ));
    }
    for &spare in candidate.spares() {
        let node = topology.node(topology.gpu(spare).unwrap().node).unwrap();
        let bad = snapshot.gpu_health(spare).0 != Placeability::Placeable
            || filters.gpu_ok(snapshot, overlay, spare).is_err()
            || !filters.isolation_ok(snapshot, overlay, node.domain());
        if bad {
            fail(format!("spare {spare} is not a dependable free GPU"));
        }
    }

    // 9. The bandwidth: what the documented rule gives for these ranks,
    //    and nothing when no rank leaves its leaf domain.
    let plan = plan_for(topology, request, &setup.config, slots);
    let expected = reservations(
        snapshot,
        overlay,
        &plan,
        &request.shape,
        request,
        slots,
        &setup.config,
    );
    match expected {
        Ok(expected) if expected == candidate.bandwidth() => {}
        Ok(expected) => fail(format!(
            "bandwidth on {} links where the rule gives {}",
            candidate.bandwidth().len(),
            expected.len()
        )),
        Err(reason) => fail(format!("the ranks cannot reserve bandwidth: {reason:?}")),
    }
    let leaves: BTreeSet<Option<DomainId>> = slots
        .iter()
        .map(|s| topology.gpu_ancestor(s.gpu, TopologyLevel::Leaf))
        .collect();
    if leaves.len() == 1 && !candidate.bandwidth().is_empty() {
        fail("bandwidth is held though no rank leaves its leaf domain".into());
    }
    for held in candidate.bandwidth() {
        let free = snapshot
            .headroom(held.link())
            .saturating_sub(overlay.extra_mbps(held.link()));
        if held.mbps() > free {
            fail(format!("link {} is overbooked", held.link()));
        }
    }
    wrong
}

/// The plan of `request`, as the placer that made `slots` had it: the
/// shape planner's for a gang, and the fast path's own for a replica.
fn plan_for(
    topology: &Topology,
    request: &PlacementRequest,
    config: &PlacementConfig,
    slots: &[RankSlot],
) -> PlacementPlan {
    let _ = slots;
    shape_planner::plan(topology, request, config).unwrap_or_else(|_| PlacementPlan {
        total_gpus: request.total_gpus,
        required_group: request.shape.tp(),
        preferred_group: request.shape.tp() * request.shape.cp(),
        group_count: request.total_gpus / request.shape.tp(),
        rail_aligned: false,
        cut_order: Vec::new(),
        scope_levels: vec![TopologyLevel::NvlinkDomain],
    })
}

/// The reservations of other workloads that the GPUs in `used` break:
/// every domain where they take capacity and what is left free no longer
/// covers the claims at that domain and below it.
fn broken_reservations(world: &World, workload: &str, used: &[GpuId]) -> Vec<String> {
    let topology = world.topology();
    let workload = workload_id(workload);
    let mut wrong = Vec::new();
    // Every domain that is claimed or contains a claimed domain.
    let mut domains: BTreeSet<DomainId> = BTreeSet::new();
    let claims: Vec<(DomainId, u32)> = world
        .held
        .iter()
        .filter(|r| r.state() == ReservationState::Active && *r.workload() != workload)
        .flat_map(|r| r.claims())
        .map(|c| (c.domain(), c.gpus()))
        .collect();
    for &(domain, _) in &claims {
        for level in TopologyLevel::ALL {
            domains.extend(topology.ancestor(domain, level));
        }
    }
    for domain in domains {
        let level = topology.domain(domain).unwrap().level();
        let inside = |gpu: GpuId| topology.gpu_ancestor(gpu, level) == Some(domain);
        let taken = used.iter().filter(|&&g| inside(g)).count() as u32;
        if taken == 0 {
            continue;
        }
        let claimed: u32 = claims
            .iter()
            .filter(|&&(held, _)| topology.ancestor(held, level) == Some(domain))
            .map(|&(_, gpus)| gpus)
            .sum();
        let free = world.snapshot.capacity().free_all_models(domain);
        if free.saturating_sub(taken) < claimed {
            wrong.push(format!(
                "domain {domain}: {taken} GPUs taken of {free} free, with {claimed} reserved for others"
            ));
        }
    }
    wrong
}

/// Whether the trail says the search ran out of budget.
fn out_of_budget(trail: &ReasonTrail) -> bool {
    trail
        .reasons()
        .iter()
        .any(|r| r.code == ReasonCode::TimeBudgetExceeded)
}

/// What the validator learned about one gang outcome besides its
/// violations.
#[derive(Debug, Default)]
struct GangFacts {
    placed: bool,
    /// The oracle could tell that the job fits under one leaf.
    oracle_applied: bool,
    /// The oracle could tell that the job fits the cluster.
    fits_cluster: bool,
    spans_leaves: bool,
    spares: usize,
    committed: bool,
}

/// Everything wrong with the outcome of placing `gang`, in words.
fn check_gang(
    world: &World,
    setup: &Setup<'_>,
    gang: &GangRequest,
    outcome: &PlacementOutcome,
) -> (Vec<String>, GangFacts) {
    let topology = world.topology();
    let mut wrong = Vec::new();
    let mut facts = GangFacts::default();
    let name = gang.workload().to_string();

    // Completeness: a one-role job without spares or rail needs that fits
    // under one leaf switch, on a cluster nobody has reserved, must be
    // placed.
    let single = match gang.requests() {
        [only] => Some(only),
        _ => None,
    };
    let oracle = single.filter(|request| {
        let plan = shape_planner::plan(topology, request, &setup.config);
        request.spares == 0
            && !world.reserved_against(&name)
            && setup.config.max_scope_level == TopologyLevel::Site
            && plan.is_ok_and(|plan| !plan.rail_aligned)
    });
    let fits = |test: &dyn Fn(&World, &FilterSet, &Overlay, &PlacementRequest) -> bool| {
        oracle.is_some_and(|request| {
            let filters = FilterSet::compile(topology, request, &setup.config).unwrap();
            test(world, &filters, &Overlay::new(topology), request)
        })
    };
    let must_place = fits(&fits_under_one_leaf);
    // Spread over the cluster, the job may need bandwidth that is not
    // there; with no share of the traffic to reserve for, it cannot.
    let fits_cluster = fits(&fits_the_cluster);
    facts.oracle_applied = must_place;
    facts.fits_cluster = fits_cluster;

    let placement = match outcome {
        PlacementOutcome::Pending(trail) => {
            if trail.is_empty() {
                wrong.push("a pending outcome with an empty trail".into());
            }
            if trail.reasons().iter().any(|r| r.count == 0) {
                wrong.push("a reason that was met zero times".into());
            }
            if must_place && !out_of_budget(trail) {
                wrong.push(format!(
                    "pending though the job fits under one leaf: {:?}",
                    trail.top(3)
                ));
            }
            let no_bandwidth = trail
                .reasons()
                .iter()
                .any(|r| r.code == ReasonCode::BandwidthExceeded)
                && setup.config.cross_domain_share_bp > 0;
            if fits_cluster && !out_of_budget(trail) && !no_bandwidth {
                wrong.push(format!(
                    "pending though the job fits the cluster: {:?}",
                    trail.top(3)
                ));
            }
            return (wrong, facts);
        }
        PlacementOutcome::Placed(placement) => placement,
    };
    facts.placed = true;

    if placement.workload != *gang.workload() {
        wrong.push(format!("placed for workload {}", placement.workload));
    }
    if placement.candidates.len() != gang.requests().len() {
        wrong.push(format!(
            "{} candidates for {} role sets",
            placement.candidates.len(),
            gang.requests().len()
        ));
    }

    // Role by role, in role order, each on top of the ones before it.
    let mut overlay = Overlay::new(topology);
    let mut used: Vec<GpuId> = Vec::new();
    for request in gang.requests() {
        let Some(candidate) = placement
            .candidates
            .iter()
            .find(|c| c.role() == request.role)
        else {
            wrong.push(format!("no candidate for role {}", request.role));
            continue;
        };
        wrong.extend(check_candidate(
            world,
            setup,
            request,
            candidate,
            &overlay,
            request.spares,
        ));

        // The score is the stages' score for these ranks, with the
        // weights the role's bias gives.
        if let Ok(plan) = shape_planner::plan(topology, request, &setup.config) {
            let expected = score(
                setup.ctx,
                &world.snapshot,
                &overlay,
                &plan,
                &request.shape,
                request,
                &CandidateParts {
                    ranks: candidate.ranks(),
                    // The stage is handed the spares best first; the
                    // terms that read them do not depend on their order.
                    spares: candidate.spares(),
                },
                &setup.weights.with_bias(request.preferences.bias),
                &[],
                None,
            );
            if expected != *candidate.score() {
                wrong.push(format!(
                    "role {}: score {} where the stages give {}",
                    request.role,
                    candidate.score().total,
                    expected.total
                ));
            }
        }

        let leaves: BTreeSet<Option<DomainId>> = candidate
            .ranks()
            .iter()
            .map(|s| topology.gpu_ancestor(s.gpu, TopologyLevel::Leaf))
            .collect();
        facts.spans_leaves |= leaves.len() > 1;
        facts.spares += candidate.spares().len();

        let gpus = candidate
            .ranks()
            .iter()
            .map(|s| s.gpu)
            .chain(candidate.spares().iter().copied());
        for gpu in gpus {
            let model = overlay
                .model_index(topology.gpu(gpu).unwrap().spec.model())
                .unwrap();
            if !overlay.take(topology, gpu, model) {
                wrong.push(format!("GPU {gpu} is used by two role sets"));
            }
            used.push(gpu);
        }
        overlay.add_bandwidth(candidate.bandwidth());
    }

    wrong.extend(broken_reservations(world, &name, &used));

    // The whole placement is an allocation the indexes accept.
    let allocation =
        placement
            .clone()
            .into_allocation("placed-1".parse().unwrap(), Attempt::ZERO, Epoch::ZERO);
    match allocation {
        Err(error) => wrong.push(format!("the allocation was refused: {error}")),
        Ok(allocation) => {
            if world
                .snapshot
                .bandwidth()
                .can_reserve(allocation.bandwidth())
                .is_err()
            {
                wrong.push("the bandwidth exceeds the ledger".into());
            }
            let mut allocations = world.others.clone();
            allocations.push(allocation);
            let committed = ClusterSnapshot::from_parts(
                Arc::clone(world.snapshot.topology()),
                Arc::new(IndexConfig::default()),
                Revision::ZERO,
                world.records.clone(),
                allocations,
                world.held.clone(),
            );
            match committed {
                Ok(committed) if committed.check().is_empty() => facts.committed = true,
                Ok(_) => wrong.push("the committed snapshot is inconsistent".into()),
                Err(error) => wrong.push(format!("the indexes refused the allocation: {error}")),
            }
        }
    }
    (wrong, facts)
}

/// What the validator learned about the outcomes of one call for
/// replicas.
#[derive(Debug, Default)]
struct ReplicaFacts {
    placed: u32,
    pending: u32,
    /// Replicas whose slot the oracle could name.
    slots_checked: u32,
    /// Replicas placed in a preferred domain.
    preferred: u32,
    /// Replicas placed beside a sibling: under a leaf that had one.
    crowded: u32,
}

/// Everything wrong with the outcomes of placing `count` replicas of
/// `request` beside the `existing` ones, in words.
fn check_replicas(
    world: &World,
    setup: &Setup<'_>,
    request: &PlacementRequest,
    count: u32,
    existing: &[Vec<GpuId>],
    outcomes: &[PlacementOutcome],
) -> (Vec<String>, ReplicaFacts) {
    let topology = world.topology();
    let snapshot = &world.snapshot;
    let mut wrong = Vec::new();
    let mut facts = ReplicaFacts::default();
    if outcomes.len() != count as usize {
        wrong.push(format!("{} outcomes for {count} replicas", outcomes.len()));
        return (wrong, facts);
    }
    let name = request.workload.to_string();
    let filters = FilterSet::compile(topology, request, &setup.config).unwrap();
    let group = request.total_gpus;
    let reserved = world.reserved_against(&name);

    // The preferred domains, resolved by hand.
    let preferred: Vec<DomainId> = request
        .preferences
        .preferred_domains
        .iter()
        .filter_map(|selector| match selector {
            DomainSelector::ById(id) => Some(*id),
            DomainSelector::ByLabel { .. } => None,
        })
        .collect();
    let is_preferred = |nvlink: DomainId| {
        preferred.iter().any(|&wanted| {
            let level = topology.domain(wanted).unwrap().level();
            topology.ancestor(nvlink, level) == Some(wanted)
                || topology.ancestor(wanted, TopologyLevel::NvlinkDomain) == Some(nvlink)
        })
    };

    // The replicas so far, and what they took.
    let mut replicas: Vec<Vec<GpuId>> = existing.to_vec();
    let mut overlay = Overlay::new(topology);
    let mut used: Vec<GpuId> = Vec::new();
    // Replicas with a GPU in `domain`.
    let sharing = |replicas: &[Vec<GpuId>], domain: DomainId| {
        let level = topology.domain(domain).unwrap().level();
        replicas
            .iter()
            .filter(|gpus| {
                gpus.iter()
                    .any(|&g| topology.gpu_ancestor(g, level) == Some(domain))
            })
            .count() as u32
    };

    let mut spread_weights = setup.weights;
    if spread_weights.spread == 0 {
        spread_weights.spread = SPREAD_BIAS_WEIGHT;
    }

    for (index, outcome) in outcomes.iter().enumerate() {
        let mut fail = |what: String| wrong.push(format!("replica {index}: {what}"));

        // The oracle: every NVLink domain with room for the replica, by
        // the documented order of preference.
        let mut slots: Vec<(bool, u32, u32, u32, DomainId)> = topology
            .domains_at(TopologyLevel::NvlinkDomain)
            .iter()
            .filter_map(|&domain| {
                let (groups, usable, _) = room(world, &filters, &overlay, domain, group);
                (groups > 0).then(|| {
                    let leaf = topology.ancestor(domain, TopologyLevel::Leaf);
                    (
                        !is_preferred(domain),
                        leaf.map_or(0, |leaf| sharing(&replicas, leaf)),
                        sharing(&replicas, domain),
                        usable,
                        domain,
                    )
                })
            })
            .collect();
        slots.sort_unstable();
        let best = slots.first().copied();

        let candidate = match outcome {
            PlacementOutcome::Pending(trail) => {
                facts.pending += 1;
                if trail.is_empty() {
                    fail("a pending outcome with an empty trail".into());
                }
                // Completeness: with nothing reserved, a replica is only
                // pending when no NVLink domain has room for it.
                if !reserved && !out_of_budget(trail) {
                    if let Some(slot) = best {
                        fail(format!(
                            "pending though NVLink domain {} has room: {:?}",
                            slot.4,
                            trail.top(3)
                        ));
                    }
                }
                continue;
            }
            PlacementOutcome::Placed(placement) => {
                if placement.workload != request.workload {
                    fail(format!("placed for workload {}", placement.workload));
                }
                match placement.candidates.as_slice() {
                    [only] => only,
                    other => {
                        fail(format!("{} candidates for one replica", other.len()));
                        continue;
                    }
                }
            }
        };
        facts.placed += 1;

        for what in check_candidate(world, setup, request, candidate, &overlay, 0) {
            fail(what);
        }
        if !candidate.bandwidth().is_empty() {
            fail("a replica holds bandwidth".into());
        }

        // The whole replica is one group: one NVLink domain, and one
        // node when it fits one.
        let gpus: Vec<GpuId> = candidate.ranks().iter().map(|s| s.gpu).collect();
        let first = topology.gpu(gpus[0]).unwrap();
        let domain = first.nvlink_domain;
        let fits_node = group as usize <= gpus_per_node(topology, domain);
        for &g in &gpus {
            let device = topology.gpu(g).unwrap();
            if device.nvlink_domain != domain {
                fail("the replica spans NVLink domains".into());
            }
            if fits_node && device.node != first.node {
                fail("the replica spans nodes though it fits one".into());
            }
        }

        // The slot is the oracle's, where the oracle can tell: a
        // reservation may rule out a slot for reasons that depend on
        // which GPUs the pick would take.
        if !reserved {
            facts.slots_checked += 1;
            match best {
                Some(slot) if slot.4 == domain => {}
                Some(slot) => fail(format!(
                    "placed in NVLink domain {domain}; the best slot is {} with key {slot:?}",
                    slot.4
                )),
                None => fail("placed though no NVLink domain has room".into()),
            }
        }
        let leaf = topology.ancestor(domain, TopologyLevel::Leaf);
        let same_leaf = leaf.map_or(0, |leaf| sharing(&replicas, leaf));
        let same_nvlink = sharing(&replicas, domain);
        facts.preferred += u32::from(is_preferred(domain));
        facts.crowded += u32::from(same_leaf > 0);

        // The score: the stages' own, with the Spread term on and the
        // replicas so far as the siblings.
        let crowding = u64::from(same_leaf) * 1_000 + u64::from(same_nvlink) * 100;
        let spread = candidate.score().terms.get(&ScoreTerm::Spread).copied();
        if spread != Some(crowding) {
            fail(format!(
                "Spread term {spread:?}; siblings make it {crowding}"
            ));
        }
        let plan = PlacementPlan {
            total_gpus: group,
            required_group: request.shape.tp(),
            preferred_group: request.shape.tp() * request.shape.cp(),
            group_count: group / request.shape.tp(),
            rail_aligned: false,
            cut_order: Vec::new(),
            scope_levels: vec![TopologyLevel::NvlinkDomain],
        };
        let expected: ScoreBreakdown = score(
            setup.ctx,
            snapshot,
            &overlay,
            &plan,
            &request.shape,
            request,
            &CandidateParts {
                ranks: candidate.ranks(),
                spares: &[],
            },
            &spread_weights,
            &replicas,
            None,
        );
        if expected != *candidate.score() {
            fail(format!(
                "score {:?} where the stages give {:?}",
                candidate.score(),
                expected
            ));
        }

        // It is an allocation of its own.
        let allocation = GangPlacement {
            workload: request.workload.clone(),
            candidates: vec![candidate.clone()],
        }
        .into_allocation(
            format!("replica-{index}").parse().unwrap(),
            Attempt::ZERO,
            Epoch::ZERO,
        );
        if let Err(error) = allocation {
            fail(format!("the allocation was refused: {error}"));
        }

        for &g in &gpus {
            let model = overlay
                .model_index(topology.gpu(g).unwrap().spec.model())
                .unwrap();
            if !overlay.take(topology, g, model) {
                fail(format!("GPU {g} is used by two replicas"));
            }
            used.push(g);
        }
        replicas.push(gpus);
    }
    wrong.extend(broken_reservations(world, &name, &used));
    (wrong, facts)
}

// ---------------------------------------------------------------------
// Random gangs
// ---------------------------------------------------------------------

/// Random hard constraints for jobs on `arena`.
fn constraints(rng: &mut Rng, arena: &Arena) -> Constraints {
    let topology = &arena.topology;
    let isolation = rng.pick(&[
        IsolationLevel::Shared,
        IsolationLevel::Shared,
        IsolationLevel::Shared,
        IsolationLevel::ExclusiveNode,
        IsolationLevel::ExclusiveNvlinkDomain,
    ]);
    let leaves = topology.domains_at(TopologyLevel::Leaf);
    let nvlinks = topology.domains_at(TopologyLevel::NvlinkDomain);
    let mut require = Vec::new();
    let mut forbid = Vec::new();
    if rng.chance(15) {
        // All the leaves but one, so that there is still room.
        let skip = rng.below(leaves.len() as u32) as usize;
        require = leaves
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != skip || leaves.len() == 1)
            .map(|(_, &leaf)| by_id(leaf))
            .collect();
    }
    if rng.chance(15) {
        forbid.push(by_id(nvlinks[rng.below(nvlinks.len() as u32) as usize]));
    }
    // The mini cluster has NICs on two planes.
    let plane = (arena.name == "mini" && rng.chance(20)).then(|| PlaneId::new(rng.below(2)));
    Constraints::new(
        arena.selector.clone(),
        GpuSlice::Whole,
        require,
        forbid,
        plane,
        isolation,
        None,
        None,
    )
}

/// What became of the random gangs on one arena.
#[derive(Debug, Default)]
struct GangTally {
    tried: u32,
    placed: u32,
    pending: u32,
    committed: u32,
    multi_role: u32,
    spanning: u32,
    with_spares: u32,
    oracle: u32,
    fits_cluster: u32,
    reserved: u32,
    violations: Vec<String>,
}

fn run_gangs(arena: &Arena, seed: u64, rounds: u32) -> GangTally {
    let topology = &arena.topology;
    let mut rng = Rng(seed);
    let mut tally = GangTally::default();

    for round in 0..rounds {
        tally.tried += 1;
        let world = world(&mut rng, topology, &[], "gang");

        // One to three role sets, each with a shape of its own.
        let roles = rng.pick(&[1, 1, 1, 2, 3]);
        let role_sets = ["a", "b", "c"][..roles]
            .iter()
            .map(|name| {
                let s = shape(
                    rng.pick(arena.tensor_degrees),
                    rng.pick(&[1, 1, 1, 2]),
                    rng.below(4) + 1,
                    1,
                    rng.pick(&[1, 1, 1, 2]),
                );
                let comm = profile(&[
                    (ParallelDim::Tensor, Collective::AllReduce, GIB),
                    (ParallelDim::Context, Collective::AllGather, MIB),
                    (
                        ParallelDim::Data,
                        Collective::AllReduce,
                        rng.pick(&[0, 0, GIB]),
                    ),
                    (
                        ParallelDim::Pipeline,
                        Collective::PointToPoint,
                        rng.pick(&[0, MIB, 4 * GIB]),
                    ),
                ]);
                role(name, s.world_size(), 1, Some(s), Some(comm))
            })
            .collect();
        let spares = if rng.chance(25) {
            SparePolicy::new(Some((1, 8))).unwrap()
        } else {
            SparePolicy::NONE
        };
        let job = workload(
            "gang",
            WorkloadKind::Training,
            role_sets,
            constraints(&mut rng, arena),
            spares,
        );
        let WorkloadPlan::Gang(gang) = plan_workload(&job).unwrap() else {
            panic!("a training workload is a gang");
        };
        // Now and then, a job that would rather spread.
        let bias = rng.pick(&[
            PlacementBias::Pack,
            PlacementBias::Pack,
            PlacementBias::Spread,
        ]);
        let mut requests = gang.requests().to_vec();
        for request in &mut requests {
            request.preferences.bias = bias;
        }
        let gang = GangRequest::new(gang.workload().clone(), requests).unwrap();

        let config = PlacementConfig {
            cross_domain_share_bp: rng.pick(&[0, 100, 1_000, 5_000]),
            allow_avoid_gpus: !rng.chance(25),
            max_scope_level: rng.pick(&[
                TopologyLevel::Site,
                TopologyLevel::Site,
                TopologyLevel::Site,
                TopologyLevel::Leaf,
            ]),
        };
        let weights = Weights::default();
        let mut placer = Placer::new(
            Arc::clone(topology),
            config,
            weights,
            Budget::default(),
            Some(arena.ctx.clone()),
        )
        .unwrap();
        let outcome = placer.place_gang(&world.snapshot, &gang);

        let setup = Setup {
            ctx: &arena.ctx,
            config,
            weights,
        };
        let (wrong, facts) = check_gang(&world, &setup, &gang, &outcome);
        for what in wrong {
            tally
                .violations
                .push(format!("{} seed {seed} round {round}: {what}", arena.name));
        }
        // Placing is repeatable and leaves nothing behind.
        if placer.preview(&world.snapshot, &gang) != outcome {
            tally.violations.push(format!(
                "{} seed {seed} round {round}: placing twice gave two outcomes",
                arena.name
            ));
        }
        if !world.snapshot.check().is_empty() {
            tally.violations.push(format!(
                "{} seed {seed} round {round}: the snapshot changed",
                arena.name
            ));
        }

        tally.placed += u32::from(facts.placed);
        tally.pending += u32::from(!facts.placed);
        tally.committed += u32::from(facts.committed);
        tally.multi_role += u32::from(facts.placed && roles > 1);
        tally.spanning += u32::from(facts.spans_leaves);
        tally.with_spares += u32::from(facts.spares > 0);
        tally.oracle += u32::from(facts.oracle_applied);
        tally.fits_cluster += u32::from(facts.fits_cluster);
        tally.reserved += u32::from(facts.placed && world.reserved_against("gang"));
    }
    tally
}

#[test]
fn random_gangs_place_with_zero_validator_violations() {
    const ROUNDS: u32 = 400;
    let mut violations = Vec::new();
    let mut total = GangTally::default();
    for (index, arena) in arenas().iter().enumerate() {
        let tally = run_gangs(arena, 0xD1B5_4A32_D192_ED03 ^ (index as u64 + 1), ROUNDS);
        println!(
            "{}: {} gangs, {} placed ({} committed, {} of several roles, {} across leaves, \
             {} with spares, {} beside reservations), {} pending; the oracle says {} fit under \
             one leaf and {} fit the cluster; {} violations",
            arena.name,
            tally.tried,
            tally.placed,
            tally.committed,
            tally.multi_role,
            tally.spanning,
            tally.with_spares,
            tally.reserved,
            tally.pending,
            tally.oracle,
            tally.fits_cluster,
            tally.violations.len()
        );
        assert_eq!(tally.tried, ROUNDS);
        assert_eq!(tally.placed + tally.pending, ROUNDS);
        // Each arena must really have been exercised, both ways.
        assert!(
            tally.placed >= ROUNDS / 4,
            "{}: only {} placed",
            arena.name,
            tally.placed
        );
        assert!(
            tally.pending >= ROUNDS / 20,
            "{}: only {} pending",
            arena.name,
            tally.pending
        );
        total.placed += tally.placed;
        total.pending += tally.pending;
        total.committed += tally.committed;
        total.multi_role += tally.multi_role;
        total.spanning += tally.spanning;
        total.with_spares += tally.with_spares;
        total.oracle += tally.oracle;
        total.fits_cluster += tally.fits_cluster;
        total.reserved += tally.reserved;
        violations.extend(tally.violations);
    }
    // Every placed gang was committed to the indexes.
    assert_eq!(total.committed, total.placed);
    assert!(total.placed >= 600, "only {} placed", total.placed);
    assert!(
        total.multi_role >= 100,
        "only {} gangs of several roles",
        total.multi_role
    );
    assert!(
        total.spanning >= 80,
        "only {} placements across leaves",
        total.spanning
    );
    assert!(
        total.with_spares >= 100,
        "only {} with spares",
        total.with_spares
    );
    assert!(
        total.reserved >= 100,
        "only {} beside reservations",
        total.reserved
    );
    // The completeness oracle must have had its say often enough.
    assert!(
        total.oracle >= 120,
        "only {} gangs that fit under one leaf",
        total.oracle
    );
    assert!(
        total.fits_cluster >= 150,
        "only {} gangs that fit the cluster",
        total.fits_cluster
    );
    println!(
        "{} gangs placed and {} pending; {} validator violations",
        total.placed,
        total.pending,
        violations.len()
    );
    assert_eq!(
        violations.len(),
        0,
        "validator violations:\n{}",
        violations.join("\n")
    );
}

// ---------------------------------------------------------------------
// Random replicas
// ---------------------------------------------------------------------

/// What became of the random replicas on one arena.
#[derive(Debug, Default)]
struct ReplicaTally {
    calls: u32,
    placed: u32,
    pending: u32,
    slots_checked: u32,
    preferred: u32,
    crowded: u32,
    with_existing: u32,
    violations: Vec<String>,
}

fn run_replicas(arena: &Arena, seed: u64, rounds: u32) -> ReplicaTally {
    let topology = &arena.topology;
    let mut rng = Rng(seed);
    let mut tally = ReplicaTally::default();
    let nvlinks = topology.domains_at(TopologyLevel::NvlinkDomain);
    let leaves = topology.domains_at(TopologyLevel::Leaf);

    for round in 0..rounds {
        tally.calls += 1;
        let group = rng.pick(arena.tensor_degrees);

        // Replicas the workload already has: the first GPUs of a few
        // NVLink domains, held in the snapshot like any others.
        let mut existing: Vec<Vec<GpuId>> = Vec::new();
        if rng.chance(50) {
            for _ in 0..rng.below(4) + 1 {
                let domain = nvlinks[rng.below(nvlinks.len() as u32) as usize];
                let gpus: Vec<GpuId> = topology
                    .gpus_in(domain)
                    .iter()
                    .copied()
                    .filter(|g| !existing.iter().flatten().any(|taken| taken == g))
                    .take(group as usize)
                    .collect();
                if gpus.len() == group as usize {
                    existing.push(gpus);
                }
            }
        }
        let also_held: Vec<GpuId> = existing.iter().flatten().copied().collect();
        let world = world(&mut rng, topology, &also_held, "service");

        let count = rng.below(12) + 1;
        let job = workload(
            "service",
            WorkloadKind::Inference,
            vec![role("server", count, group, None, None)],
            constraints(&mut rng, arena),
            SparePolicy::NONE,
        );
        let WorkloadPlan::Replicas {
            mut request, count, ..
        } = plan_workload(&job).unwrap()
        else {
            panic!("an inference workload is replicas");
        };
        if rng.chance(40) {
            let wanted = if rng.chance(50) {
                leaves[rng.below(leaves.len() as u32) as usize]
            } else {
                nvlinks[rng.below(nvlinks.len() as u32) as usize]
            };
            request.preferences.preferred_domains = vec![by_id(wanted)];
        }

        let config = PlacementConfig {
            allow_avoid_gpus: !rng.chance(25),
            ..PlacementConfig::default()
        };
        let weights = Weights::default();
        let mut placer = ReplicaPlacer::new(
            Arc::clone(topology),
            config,
            weights,
            Budget::default(),
            Some(arena.ctx.clone()),
        )
        .unwrap();
        let outcomes = placer.place_replicas(&world.snapshot, &request, count, &existing);

        let setup = Setup {
            ctx: &arena.ctx,
            config,
            weights,
        };
        let (wrong, facts) = check_replicas(&world, &setup, &request, count, &existing, &outcomes);
        for what in wrong {
            tally
                .violations
                .push(format!("{} seed {seed} round {round}: {what}", arena.name));
        }
        // Placing is repeatable and leaves nothing behind.
        if placer.place_replicas(&world.snapshot, &request, count, &existing) != outcomes {
            tally.violations.push(format!(
                "{} seed {seed} round {round}: placing twice gave two answers",
                arena.name
            ));
        }
        tally.placed += facts.placed;
        tally.pending += facts.pending;
        tally.slots_checked += facts.slots_checked;
        tally.preferred += facts.preferred;
        tally.crowded += facts.crowded;
        tally.with_existing += u32::from(!existing.is_empty() && facts.placed > 0);
    }
    tally
}

#[test]
fn random_replicas_place_with_zero_validator_violations() {
    const ROUNDS: u32 = 300;
    let mut violations = Vec::new();
    let mut total = ReplicaTally::default();
    for (index, arena) in arenas().iter().enumerate() {
        let tally = run_replicas(arena, 0xA076_1D64_78BD_642F ^ (index as u64 + 1), ROUNDS);
        println!(
            "{}: {} calls, {} replicas placed ({} slots checked against the oracle, {} in a \
             preferred domain, {} beside a sibling), {} pending, {} violations",
            arena.name,
            tally.calls,
            tally.placed,
            tally.slots_checked,
            tally.preferred,
            tally.crowded,
            tally.pending,
            tally.violations.len()
        );
        assert_eq!(tally.calls, ROUNDS);
        // Each arena must really have been exercised, both ways.
        assert!(
            tally.placed >= ROUNDS,
            "{}: only {} placed",
            arena.name,
            tally.placed
        );
        assert!(
            tally.pending >= ROUNDS / 10,
            "{}: only {} pending",
            arena.name,
            tally.pending
        );
        total.calls += tally.calls;
        total.placed += tally.placed;
        total.pending += tally.pending;
        total.slots_checked += tally.slots_checked;
        total.preferred += tally.preferred;
        total.crowded += tally.crowded;
        total.with_existing += tally.with_existing;
        violations.extend(tally.violations);
    }
    assert!(total.placed >= 3_000, "only {} placed", total.placed);
    assert!(
        total.slots_checked >= 2_000,
        "only {} slots checked",
        total.slots_checked
    );
    assert!(
        total.preferred >= 100,
        "only {} in a preferred domain",
        total.preferred
    );
    assert!(
        total.crowded >= 500,
        "only {} beside a sibling",
        total.crowded
    );
    assert!(
        total.with_existing >= 200,
        "only {} calls with existing replicas",
        total.with_existing
    );
    println!(
        "{} replicas placed and {} pending over {} calls; {} validator violations",
        total.placed,
        total.pending,
        total.calls,
        violations.len()
    );
    assert_eq!(
        violations.len(),
        0,
        "validator violations:\n{}",
        violations.join("\n")
    );
}

// ---------------------------------------------------------------------
// The validator itself
// ---------------------------------------------------------------------

/// An HGX pod of 2 units of 2 nodes with GPU 31 held, and nothing else
/// wrong with it.
fn plain_world() -> (Arc<Topology>, World) {
    let topology = hgx(2, 2);
    let others = vec![running("other", &common::gpus([31]), &[])];
    let world = World {
        snapshot: snapshot_with(&topology, vec![], others.clone(), vec![]),
        records: vec![],
        others,
        held: vec![],
    };
    (topology, world)
}

fn h100s() -> Constraints {
    Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm))
}

/// A change to the ranks, the bandwidth and the spares of a candidate.
type Change<'a> = &'a dyn Fn(&mut Vec<RankSlot>, &mut Vec<BandwidthReservation>, &mut Vec<GpuId>);

/// A candidate rebuilt from another with something changed.
fn rebuilt(topology: &Topology, good: &Candidate, change: Change<'_>) -> Candidate {
    let mut slots = good.ranks().to_vec();
    let mut held = good.bandwidth().to_vec();
    let mut spares = good.spares().to_vec();
    change(&mut slots, &mut held, &mut spares);
    Candidate::new(
        topology,
        good.role(),
        topology.root(),
        slots,
        held,
        spares,
        good.score().clone(),
    )
    .unwrap()
}

#[test]
fn the_validator_catches_broken_gang_placements() {
    // A validator that never fails proves nothing: break a good outcome
    // in each way and see that it notices.
    let (topology, world) = plain_world();
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let setup = Setup {
        ctx: &ctx,
        config: PlacementConfig::default(),
        weights: Weights::default(),
    };
    // tp 4 × dp 6 = 24 GPUs with three spares: more than one unit holds.
    let s = shape(4, 1, 6, 1, 1);
    let job = workload(
        "gang",
        WorkloadKind::Training,
        vec![role("worker", 24, 1, Some(s), Some(common::data_comm(GIB)))],
        h100s(),
        SparePolicy::new(Some((1, 8))).unwrap(),
    );
    let WorkloadPlan::Gang(gang) = plan_workload(&job).unwrap() else {
        panic!("a training workload is a gang");
    };
    let mut placer = Placer::new(
        Arc::clone(&topology),
        setup.config,
        setup.weights,
        Budget::default(),
        Some(ctx.clone()),
    )
    .unwrap();
    let outcome = placer.place_gang(&world.snapshot, &gang);
    let (wrong, facts) = check_gang(&world, &setup, &gang, &outcome);
    assert_eq!(wrong, Vec::<String>::new());
    assert!(facts.placed && facts.committed && facts.spans_leaves);
    assert_eq!(facts.spares, 3);
    let PlacementOutcome::Placed(good) = outcome else {
        panic!("the gang is placed");
    };
    let good = &good.candidates[0];
    let free: Vec<GpuId> = (0..32)
        .map(gpu)
        .filter(|g| {
            *g != gpu(31) && !good.ranks().iter().any(|s| s.gpu == *g) && !good.spares().contains(g)
        })
        .collect();
    assert_eq!(free.len(), 32 - 1 - 24 - 3);

    let broken = |candidates: Vec<Candidate>, needle: &str| {
        let outcome = PlacementOutcome::Placed(GangPlacement {
            workload: workload_id("gang"),
            candidates,
        });
        let (wrong, _) = check_gang(&world, &setup, &gang, &outcome);
        assert!(
            wrong.iter().any(|w| w.contains(needle)),
            "expected {needle:?} among {wrong:?}"
        );
    };
    let with = |change: Change<'_>, needle: &str| {
        broken(vec![rebuilt(&topology, good, change)], needle);
    };

    broken(vec![], "0 candidates for 1 role sets");
    broken(vec![], "no candidate for role worker");
    with(
        &|s, _, _| {
            s.pop();
        },
        "23 slots for 24 ranks",
    );
    with(&|s, _, _| s[3].rank = 99, "has rank 99");
    // GPU 31 is held by another job.
    with(&|s, _, _| s[23].gpu = gpu(31), "fails gpu_ok");
    with(&|s, _, _| s[0].nic = None, "not the chosen one");
    with(
        &|s, _, _| s[0].nic = Some(NicId::new(31)),
        "not usable by GPU",
    );
    // One GPU of a tensor group on a node of the other unit.
    let stray = free[0];
    with(&move |s, _, _| s[0].gpu = stray, "spans");
    with(
        &|_, _, spares| {
            spares.pop();
        },
        "2 spares for 3 asked",
    );
    with(
        &|_, _, spares| spares[0] = gpu(31),
        "not a dependable free GPU",
    );
    with(
        &|_, held, _| {
            held.pop();
        },
        "where the rule gives",
    );
    with(
        &|_, held, _| {
            let link = held[0].link();
            held[0] = BandwidthReservation::new(link, u64::MAX / 2).unwrap();
        },
        "is overbooked",
    );
    // A score that is not the stages'.
    let mut rescored = good.clone();
    rescored.set_score(ScoreBreakdown::new());
    broken(vec![rescored], "where the stages give");
    // A placement for another workload.
    let (wrong, _) = check_gang(
        &world,
        &setup,
        &gang,
        &PlacementOutcome::Placed(GangPlacement {
            workload: workload_id("someone"),
            candidates: vec![good.clone()],
        }),
    );
    assert!(wrong.iter().any(|w| w.contains("placed for workload")));

    // Pending outcomes: an empty trail, and giving up on a job that fits
    // under one leaf.
    let (wrong, _) = check_gang(
        &world,
        &setup,
        &gang,
        &PlacementOutcome::Pending(ReasonTrail::new()),
    );
    assert!(wrong.iter().any(|w| w.contains("empty trail")));
    let small = workload(
        "gang",
        WorkloadKind::Training,
        vec![role("worker", 8, 1, Some(shape(4, 2, 1, 1, 1)), None)],
        h100s(),
        SparePolicy::NONE,
    );
    let WorkloadPlan::Gang(small) = plan_workload(&small).unwrap() else {
        panic!("a training workload is a gang");
    };
    let gave_up = PlacementOutcome::Pending(ReasonTrail::from(vec![
        topsched_model::reasons::Reason::new(ReasonCode::InsufficientCapacity),
    ]));
    let (wrong, facts) = check_gang(&world, &setup, &small, &gave_up);
    assert!(facts.oracle_applied);
    assert!(wrong.iter().any(|w| w.contains("fits under one leaf")));
    // Running out of budget is an honest reason to give up.
    let timed_out = PlacementOutcome::Pending(ReasonTrail::from(vec![
        topsched_model::reasons::Reason::new(ReasonCode::TimeBudgetExceeded),
    ]));
    assert!(check_gang(&world, &setup, &small, &timed_out).0.is_empty());

    // A reservation for someone else that the placement eats into.
    let held = vec![reservation(
        "hold",
        "someone-else",
        &[(topology.root(), 20)],
    )];
    let reserved = World {
        snapshot: snapshot_with(&topology, vec![], world.others.clone(), held.clone()),
        records: vec![],
        others: world.others.clone(),
        held,
    };
    let outcome = PlacementOutcome::Placed(GangPlacement {
        workload: workload_id("gang"),
        candidates: vec![good.clone()],
    });
    let (wrong, _) = check_gang(&reserved, &setup, &gang, &outcome);
    assert!(
        wrong.iter().any(|w| w.contains("reserved for others")),
        "{wrong:?}"
    );
    // The placer itself leaves the reservation alone: 31 free, 20 held,
    // and the gang wants 27.
    let outcome = placer.place_gang(&reserved.snapshot, &gang);
    assert!(!outcome.is_placed());
    assert!(check_gang(&reserved, &setup, &gang, &outcome).0.is_empty());

    // Two role sets on the same GPUs.
    let twin = |name: &str| role(name, 8, 1, Some(shape(8, 1, 1, 1, 1)), None);
    let pair = workload(
        "gang",
        WorkloadKind::Training,
        vec![twin("a"), twin("b")],
        h100s(),
        SparePolicy::NONE,
    );
    let WorkloadPlan::Gang(pair) = plan_workload(&pair).unwrap() else {
        panic!("a training workload is a gang");
    };
    let outcome = placer.place_gang(&world.snapshot, &pair);
    assert_eq!(
        check_gang(&world, &setup, &pair, &outcome).0,
        Vec::<String>::new()
    );
    let PlacementOutcome::Placed(placed) = outcome else {
        panic!("the pair is placed");
    };
    let a = placed.candidates.iter().find(|c| c.role() == "a").unwrap();
    let b = placed.candidates.iter().find(|c| c.role() == "b").unwrap();
    // Role b moved onto role a's GPUs.
    let stolen: Vec<RankSlot> = a
        .ranks()
        .iter()
        .zip(b.ranks())
        .map(|(from, slot)| RankSlot {
            gpu: from.gpu,
            nic: from.nic,
            ..slot.clone()
        })
        .collect();
    let clash = Candidate::new(
        &topology,
        "b",
        topology.root(),
        stolen,
        vec![],
        vec![],
        b.score().clone(),
    )
    .unwrap();
    let outcome = PlacementOutcome::Placed(GangPlacement {
        workload: workload_id("gang"),
        candidates: vec![a.clone(), clash],
    });
    let (wrong, _) = check_gang(&world, &setup, &pair, &outcome);
    assert!(
        wrong.iter().any(|w| w.contains("fails gpu_ok")),
        "{wrong:?}"
    );
    assert!(
        wrong.iter().any(|w| w.contains("used by two role sets")),
        "{wrong:?}"
    );
}

#[test]
fn the_validator_catches_broken_replica_placements() {
    let (topology, world) = plain_world();
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let setup = Setup {
        ctx: &ctx,
        config: PlacementConfig::default(),
        weights: Weights::default(),
    };
    let job = workload(
        "service",
        WorkloadKind::Inference,
        vec![role("server", 3, 4, None, None)],
        h100s(),
        SparePolicy::NONE,
    );
    let WorkloadPlan::Replicas { request, count, .. } = plan_workload(&job).unwrap() else {
        panic!("an inference workload is replicas");
    };
    let mut placer = ReplicaPlacer::new(
        Arc::clone(&topology),
        setup.config,
        setup.weights,
        Budget::default(),
        Some(ctx.clone()),
    )
    .unwrap();
    let good = placer.place_replicas(&world.snapshot, &request, count, &[]);
    let (wrong, facts) = check_replicas(&world, &setup, &request, count, &[], &good);
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!((facts.placed, facts.slots_checked), (3, 3));
    // Three replicas over two units: the third sits beside a sibling.
    assert_eq!(facts.crowded, 1);

    let candidate_of = |outcome: &PlacementOutcome| match outcome {
        PlacementOutcome::Placed(placement) => placement.candidates[0].clone(),
        PlacementOutcome::Pending(trail) => panic!("pending: {trail:?}"),
    };
    let placed = |candidate: Candidate| {
        PlacementOutcome::Placed(GangPlacement {
            workload: workload_id("service"),
            candidates: vec![candidate],
        })
    };
    let broken = |outcomes: Vec<PlacementOutcome>, needle: &str| {
        let (wrong, _) = check_replicas(&world, &setup, &request, count, &[], &outcomes);
        assert!(
            wrong.iter().any(|w| w.contains(needle)),
            "expected {needle:?} among {wrong:?}"
        );
    };
    // The outcomes with replica `index` replaced.
    let swapped = |index: usize, outcome: PlacementOutcome| {
        let mut outcomes = good.clone();
        outcomes[index] = outcome;
        outcomes
    };
    let first = candidate_of(&good[0]);
    let second = candidate_of(&good[1]);
    let third = candidate_of(&good[2]);

    broken(good[..2].to_vec(), "2 outcomes for 3 replicas");
    // The second replica where the first already is.
    broken(swapped(1, placed(first.clone())), "fails gpu_ok");
    // The first replica in the slot the second should get: not the best.
    broken(swapped(0, placed(second.clone())), "the best slot is");
    // A replica given up on while there is room.
    let gave_up = PlacementOutcome::Pending(ReasonTrail::from(vec![
        topsched_model::reasons::Reason::new(ReasonCode::NoNvlinkDomainFits),
    ]));
    broken(swapped(2, gave_up), "has room");
    broken(
        swapped(2, PlacementOutcome::Pending(ReasonTrail::new())),
        "empty trail",
    );
    // A replica across two nodes.
    let split = rebuilt(&topology, &third, &|s, _, _| {
        let elsewhere = (0..32)
            .map(gpu)
            .find(|g| {
                topology.gpu(*g).unwrap().node != topology.gpu(s[0].gpu).unwrap().node
                    && *g != gpu(31)
                    && topology.gpu(*g).unwrap().nvlink_domain
                        != topology.gpu(first.ranks()[0].gpu).unwrap().nvlink_domain
                    && topology.gpu(*g).unwrap().nvlink_domain
                        != topology.gpu(second.ranks()[0].gpu).unwrap().nvlink_domain
            })
            .unwrap();
        s[3].gpu = elsewhere;
        s[3].nic = Some(NicId::new(elsewhere.get() - elsewhere.get() % 2));
    });
    broken(swapped(2, placed(split)), "spans NVLink domains");
    // A replica with a spare, with bandwidth, with the wrong Spread term.
    let spare = rebuilt(&topology, &third, &|_, _, spares| spares.push(gpu(30)));
    broken(swapped(2, placed(spare)), "1 spares for 0 asked");
    let uplink: LinkId = topology.uplinks(topology.domains_at(TopologyLevel::Leaf)[0])[0];
    let wired = rebuilt(&topology, &third, &|_, held, _| {
        held.push(BandwidthReservation::new(uplink, 10).unwrap());
    });
    broken(swapped(2, placed(wired)), "a replica holds bandwidth");
    let mut calm = third.clone();
    let mut score = calm.score().clone();
    score.terms.insert(ScoreTerm::Spread, 0);
    calm.set_score(score);
    broken(swapped(2, placed(calm)), "siblings make it 1000");
    let mut unscored = third.clone();
    unscored.set_score(ScoreBreakdown::new());
    broken(swapped(2, placed(unscored)), "where the stages give");

    // The B200 fixture is unused on this cluster; a selector for it
    // makes every replica pending, which is right and not a violation.
    let _ = (b200(), empty_snapshot(&topology));
    let nothing = workload(
        "service",
        WorkloadKind::Inference,
        vec![role("server", 2, 4, None, None)],
        Constraints::for_gpu(GpuSelector::Model(GpuModel::B200)),
        SparePolicy::NONE,
    );
    let WorkloadPlan::Replicas { request, count, .. } = plan_workload(&nothing).unwrap() else {
        panic!("an inference workload is replicas");
    };
    let outcomes = placer.place_replicas(&world.snapshot, &request, count, &[]);
    let (wrong, facts) = check_replicas(&world, &setup, &request, count, &[], &outcomes);
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!((facts.placed, facts.pending), (0, 2));
}
