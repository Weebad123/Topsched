//! The descent and the gang placer on clusters small enough to work out
//! by hand.
//!
//! Most tests run on an HGX pod of 2 units × 4 nodes × 8 H100s: GPU `g`
//! is GPU `g % 8` of node `g / 8`, and nodes 0–3 are unit 0. Every node
//! is its own NVLink domain, with four PCIe switches of two GPUs.

mod common;

use std::sync::Arc;

use common::{
    any_h100, by_id, data_comm, empty_snapshot, gpus, hgx, job, mini, record_risk, reservation,
    role, running, shape, snapshot_with, workload, workload_id, Rules, GIB,
};
use topsched_index::ClusterSnapshot;
use topsched_model::constraints::{
    Constraints, GpuSelector, IsolationLevel, PlacementBias, SparePolicy,
};
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::shape::{CommProfile, ParallelismShape};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::WorkloadKind;
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_placement::search::budget::{Budget, Meter};
use topsched_placement::search::descent::{
    search_role, DescentScratch, MAX_NAMED_DOMAINS, UNNAMED_DETAIL,
};
use topsched_placement::search::Placer;
use topsched_placement::{
    plan_workload, Candidate, GangRequest, Overlay, PlacementConfig, PlacementError,
    PlacementOutcome, ScoreTerm, Weights, WorkloadPlan, MALFORMED_INPUT,
};
use topsched_topology::Topology;

/// A training gang `job` with one role set per `(name, shape)`.
fn gang_of(
    roles: &[(&str, ParallelismShape)],
    comm: Option<CommProfile>,
    constraints: Constraints,
    spares: SparePolicy,
) -> GangRequest {
    let role_sets = roles
        .iter()
        .map(|&(name, s)| role(name, s.world_size(), 1, Some(s), comm.clone()))
        .collect();
    let job = workload(
        "job",
        WorkloadKind::Training,
        role_sets,
        constraints,
        spares,
    );
    match plan_workload(&job).unwrap() {
        WorkloadPlan::Gang(gang) => gang,
        other => panic!("expected a gang, got {other:?}"),
    }
}

/// The gang `job` with the single role `worker`.
fn single(s: ParallelismShape, comm: Option<CommProfile>, constraints: Constraints) -> GangRequest {
    gang_of(&[("worker", s)], comm, constraints, SparePolicy::NONE)
}

fn placer(topology: &Arc<Topology>) -> Placer {
    placer_with(topology, PlacementConfig::default(), Budget::default())
}

fn placer_with(topology: &Arc<Topology>, config: PlacementConfig, budget: Budget) -> Placer {
    Placer::new(
        Arc::clone(topology),
        config,
        Weights::default(),
        budget,
        None,
    )
    .unwrap()
}

/// The candidates of a placed outcome, in role order.
#[track_caller]
fn placed(outcome: &PlacementOutcome) -> Vec<&Candidate> {
    match outcome {
        PlacementOutcome::Placed(placement) => {
            let mut candidates: Vec<&Candidate> = placement.candidates.iter().collect();
            candidates.sort_by_key(|c| c.role().to_owned());
            candidates
        }
        PlacementOutcome::Pending(trail) => panic!("pending: {trail:?}"),
    }
}

#[track_caller]
fn pending(outcome: &PlacementOutcome) -> &ReasonTrail {
    match outcome {
        PlacementOutcome::Pending(trail) => trail,
        PlacementOutcome::Placed(placement) => panic!("placed: {placement:?}"),
    }
}

fn rank_gpus(candidate: &Candidate) -> Vec<u32> {
    candidate.ranks().iter().map(|s| s.gpu.get()).collect()
}

fn level_of(topology: &Topology, domain: DomainId) -> TopologyLevel {
    topology.domain(domain).unwrap().level()
}

/// The Node-level domain of node `n`.
fn node_domain(topology: &Topology, n: u32) -> DomainId {
    topology
        .gpu_ancestor(GpuId::new(n * 8), TopologyLevel::Node)
        .unwrap()
}

fn units(topology: &Topology) -> Vec<DomainId> {
    topology.domains_at(TopologyLevel::Leaf).to_vec()
}

fn held(topology: &Arc<Topology>, ids: impl IntoIterator<Item = u32>) -> ClusterSnapshot {
    snapshot_with(
        topology,
        vec![],
        vec![running("other", &gpus(ids), &[])],
        vec![],
    )
}

// ---------------------------------------------------------------------
// Where a job goes
// ---------------------------------------------------------------------

#[test]
fn a_small_job_finishes_off_a_node_that_is_already_broken() {
    // Node 5 has four GPUs in use. A job of one tensor group of four fits
    // every node; the node that is already broken fits it exactly, and
    // taking it breaks no free NVLink domain.
    let topology = hgx(2, 4);
    let snapshot = held(&topology, 40..44);
    let gang = single(shape(4, 1, 1, 1, 1), None, any_h100());
    let mut placer = placer(&topology);
    let outcome = placer.place_gang(&snapshot, &gang);
    let [candidate] = placed(&outcome)[..] else {
        panic!("one role set");
    };
    assert_eq!(rank_gpus(candidate), [44, 45, 46, 47]);
    assert_eq!(candidate.role(), "worker");
    // The narrowest domain that holds GPUs 44–47 is node 5.
    assert_eq!(candidate.scope(), node_domain(&topology, 5));
    assert!(candidate.bandwidth().is_empty() && candidate.spares().is_empty());
    assert_eq!(candidate.partitions().len(), 1);
    // Nothing free is broken or stranded.
    assert_eq!(candidate.score().get(ScoreTerm::Fragmentation), 0);
    // Each rank sends through the lower NIC of its PCIe switch.
    let nics: Vec<u32> = candidate
        .ranks()
        .iter()
        .map(|s| s.nic.unwrap().get())
        .collect();
    assert_eq!(nics, [44, 44, 46, 46]);
}

#[test]
fn a_job_that_fits_one_unit_stays_in_it() {
    // tp 8 × dp 3 = 24 GPUs; unit 0 has three nodes free and unit 1 four.
    // Unit 0 fits it exactly, so nothing crosses a leaf switch.
    let topology = hgx(2, 4);
    let snapshot = held(&topology, 0..8);
    let gang = single(shape(8, 1, 3, 1, 1), Some(data_comm(GIB)), any_h100());
    let outcome = placer(&topology).place_gang(&snapshot, &gang);
    let [candidate] = placed(&outcome)[..] else {
        panic!("one role set");
    };
    assert_eq!(rank_gpus(candidate), (8..32).collect::<Vec<_>>());
    assert_eq!(candidate.scope(), units(&topology)[0]);
    assert!(candidate.bandwidth().is_empty());
    assert_eq!(candidate.score().get(ScoreTerm::OversubCrossings), 0);
}

#[test]
fn a_job_too_big_for_a_unit_is_cut_along_its_data_dimension() {
    // tp 8 × dp 6 = 48 GPUs on two units of 32. No unit holds it; Data is
    // the only dimension to cut, in blocks of one node. Unit 0 takes data
    // ranks 0–3 and unit 1 data ranks 4–5.
    let topology = hgx(2, 4);
    let snapshot = empty_snapshot(&topology);
    let gang = single(shape(8, 1, 6, 1, 1), Some(data_comm(GIB)), any_h100());
    let mut placer = placer(&topology);
    let outcome = placer.place_gang(&snapshot, &gang);
    let [candidate] = placed(&outcome)[..] else {
        panic!("one role set");
    };
    assert_eq!(rank_gpus(candidate), (0..48).collect::<Vec<_>>());
    assert_eq!(candidate.scope(), topology.root());
    assert_eq!(candidate.partitions().len(), 6);
    // Every rank has a data peer in the other unit, so both units'
    // uplinks carry a share: 8 rails × 4 spines each.
    assert_eq!(candidate.bandwidth().len(), 64);
    for unit in units(&topology) {
        for link in topology.uplinks(unit) {
            assert!(candidate.bandwidth().iter().any(|held| held.link() == link));
        }
    }
    // All 8 data rings leave their unit; Data carries half the bytes.
    assert_eq!(candidate.score().get(ScoreTerm::OversubCrossings), 4_000);
}

#[test]
fn two_gpus_report_their_pcie_switch_as_the_scope() {
    // A scope narrower than an NVLink domain is searched as the NVLink
    // domain around it; the candidate still reports the narrowest domain
    // that holds its ranks.
    let topology = hgx(1, 2);
    // Node 0 keeps only GPUs 6 and 7 free.
    let snapshot = held(&topology, 0..6);
    let gang = single(shape(2, 1, 1, 1, 1), None, any_h100());
    let outcome = placer(&topology).place_gang(&snapshot, &gang);
    let [candidate] = placed(&outcome)[..] else {
        panic!("one role set");
    };
    assert_eq!(rank_gpus(candidate), [6, 7]);
    assert_eq!(
        level_of(&topology, candidate.scope()),
        TopologyLevel::PcieSwitch
    );
}

#[test]
fn risky_hardware_is_avoided_when_there_is_a_choice() {
    // Nodes 0 and 1 are both free; every GPU of node 0 carries risk. The
    // first-fit ordering proposes node 0 and the lowest-risk ordering
    // node 1; the score decides for node 1.
    let topology = hgx(1, 2);
    let records = (0..8)
        .map(|g| record_risk(ComponentRef::Gpu(GpuId::new(g)), HealthState::Healthy, 300))
        .collect();
    let snapshot = snapshot_with(&topology, records, vec![], vec![]);
    let gang = single(shape(8, 1, 1, 1, 1), None, any_h100());
    let outcome = placer(&topology).place_gang(&snapshot, &gang);
    let [candidate] = placed(&outcome)[..] else {
        panic!("one role set");
    };
    assert_eq!(rank_gpus(candidate), (8..16).collect::<Vec<_>>());
    assert_eq!(candidate.score().get(ScoreTerm::HealthRisk), 0);

    // With the risk on node 1 instead, node 0 it is.
    let records = (8..16)
        .map(|g| record_risk(ComponentRef::Gpu(GpuId::new(g)), HealthState::Healthy, 300))
        .collect();
    let snapshot = snapshot_with(&topology, records, vec![], vec![]);
    let outcome = placer(&topology).place_gang(&snapshot, &gang);
    assert_eq!(rank_gpus(placed(&outcome)[0]), (0..8).collect::<Vec<_>>());
}

#[test]
fn the_bias_decides_which_scopes_the_beam_keeps() {
    // Node 5 has four GPUs free; every other node all eight. With a beam
    // one wide, packing keeps the tightest domain of each level and
    // spreading the loosest, so the two see different nodes.
    let topology = hgx(2, 4);
    let snapshot = held(&topology, 40..44);
    let narrow = Budget {
        beam_width: 1,
        ..Budget::default()
    };
    let mut gang = single(shape(4, 1, 1, 1, 1), None, any_h100());
    let mut placer = placer_with(&topology, PlacementConfig::default(), narrow);
    let packed = placer.place_gang(&snapshot, &gang);
    assert_eq!(rank_gpus(placed(&packed)[0]), [44, 45, 46, 47]);

    let mut requests = gang.requests().to_vec();
    requests[0].preferences.bias = PlacementBias::Spread;
    gang = GangRequest::new(gang.workload().clone(), requests).unwrap();
    let spread = placer.place_gang(&snapshot, &gang);
    // The loosest node is the lowest-numbered whole one, node 0, and the
    // loosest unit is unit 0, whose first node that is again. Node 5 is
    // in no scope kept, and no descent reaches it.
    assert_eq!(rank_gpus(placed(&spread)[0]), [0, 1, 2, 3]);
    // A spread job is scored with the Spread weights: Fragmentation at
    // half weight. Node 0 was whole: 1 000 for breaking it, 4 stranded.
    let score = placed(&spread)[0].score();
    assert_eq!(score.get(ScoreTerm::Fragmentation), 1_004);
    assert_eq!(score.total, 100 * 1_004);
}

#[test]
fn hard_constraints_are_honoured() {
    let m = mini();
    let topology = &m.topology;
    // Required: the leaf of nodes 0 and 1. Forbidden: node 0's NVLink
    // domain. Firmware 1.9 or newer rules nothing else out. What is left
    // is node 1, GPUs 4–7.
    let constraints = Rules {
        require: vec![by_id(m.leaves[0])],
        forbid: vec![by_id(m.nvl[0])],
        min_firmware: Some("1.9".into()),
        ..Rules::default()
    }
    .h100();
    let gang = single(shape(4, 1, 1, 1, 1), None, constraints.clone());
    let snapshot = empty_snapshot(topology);
    let outcome = placer(topology).place_gang(&snapshot, &gang);
    assert_eq!(rank_gpus(placed(&outcome)[0]), [4, 5, 6, 7]);

    // Two such groups do not fit: the planner sees eight acceptable GPUs
    // under one leaf, the search finds four it may use.
    let gang = single(shape(4, 1, 2, 1, 1), None, constraints);
    let outcome = placer(topology).place_gang(&snapshot, &gang);
    let trail = pending(&outcome);
    assert!(trail
        .reasons()
        .iter()
        .any(|r| r.code == ReasonCode::InsufficientCapacity && r.domain == Some(m.leaves[0])));

    // Exclusive nodes: with one GPU of node 0 in use, an exclusive job
    // cannot take the rest of it.
    let exclusive = Rules {
        isolation: IsolationLevel::ExclusiveNode,
        ..Rules::default()
    }
    .h100();
    let snapshot = snapshot_with(
        topology,
        vec![],
        vec![running("other", &gpus([0]), &[])],
        vec![],
    );
    let gang = single(shape(2, 1, 1, 1, 1), None, exclusive);
    let outcome = placer(topology).place_gang(&snapshot, &gang);
    let chosen = rank_gpus(placed(&outcome)[0]);
    assert!(chosen.iter().all(|&g| g >= 4), "{chosen:?}");
}

// ---------------------------------------------------------------------
// Gangs
// ---------------------------------------------------------------------

#[test]
fn role_sets_are_placed_around_each_other() {
    // Two role sets of three nodes each on a pod of 2 units of 4 nodes.
    // Role `a` is placed first and takes nodes 0–2; role `b` cannot have
    // them and goes to unit 1.
    let topology = hgx(2, 4);
    let snapshot = empty_snapshot(&topology);
    let s = shape(8, 1, 3, 1, 1);
    let gang = gang_of(
        &[("b", s), ("a", s)],
        Some(data_comm(GIB)),
        any_h100(),
        SparePolicy::NONE,
    );
    let mut placer = placer(&topology);
    let outcome = placer.place_gang(&snapshot, &gang);
    let [a, b] = placed(&outcome)[..] else {
        panic!("two role sets");
    };
    assert_eq!((a.role(), b.role()), ("a", "b"));
    assert_eq!(rank_gpus(a), (0..24).collect::<Vec<_>>());
    assert_eq!(rank_gpus(b), (32..56).collect::<Vec<_>>());
    // The ranks run on from role to role.
    assert_eq!(a.ranks()[0].rank, 0);
    assert_eq!(b.ranks()[0].rank, 24);
    assert_eq!(b.ranks()[23].rank, 47);
    // Together they are one allocation.
    let PlacementOutcome::Placed(placement) = outcome else {
        panic!("placed");
    };
    let allocation = placement
        .into_allocation(
            "job-1".parse().unwrap(),
            topsched_model::ids::Attempt::ZERO,
            topsched_model::ids::Epoch::ZERO,
        )
        .unwrap();
    assert_eq!(allocation.ranks().len(), 48);
}

#[test]
fn spares_are_held_beside_the_ranks_and_out_of_the_next_role() {
    // One spare per 8 GPUs. Role `a` (16 GPUs, 2 spares) takes nodes 0
    // and 1 and two GPUs of node 2 as spares; role `b` (8 GPUs, 1 spare)
    // must leave all of those alone.
    let topology = hgx(1, 4);
    let snapshot = empty_snapshot(&topology);
    let gang = gang_of(
        &[("a", shape(8, 1, 2, 1, 1)), ("b", shape(8, 1, 1, 1, 1))],
        None,
        any_h100(),
        SparePolicy::new(Some((1, 8))).unwrap(),
    );
    let outcome = placer(&topology).place_gang(&snapshot, &gang);
    let [a, b] = placed(&outcome)[..] else {
        panic!("two role sets");
    };
    assert_eq!(rank_gpus(a), (0..16).collect::<Vec<_>>());
    assert_eq!(a.spares(), gpus([16, 17]));
    // Node 2 is broken by the spares, so `b` takes the whole node 3, and
    // its spare comes from node 2.
    assert_eq!(rank_gpus(b), (24..32).collect::<Vec<_>>());
    assert_eq!(b.spares(), gpus([18]));
}

#[test]
fn a_gang_is_placed_whole_or_not_at_all() {
    // Role `a` fits; role `b`, of five nodes, does not fit what `a`
    // leaves. The gang is pending with `b`'s trail, and nothing of `a` is
    // kept: the next gang sees the whole cluster.
    let topology = hgx(2, 4);
    let snapshot = empty_snapshot(&topology);
    let gang = gang_of(
        &[("a", shape(8, 1, 4, 1, 1)), ("b", shape(8, 1, 5, 1, 1))],
        None,
        any_h100(),
        SparePolicy::NONE,
    );
    let mut placer = placer(&topology);
    let outcome = placer.place_gang(&snapshot, &gang);
    let trail = pending(&outcome);
    // The cluster as a whole is short: 32 GPUs free for 40.
    assert!(trail.reasons().iter().any(|r| {
        r.code == ReasonCode::InsufficientCapacity
            && r.level == Some(TopologyLevel::Site)
            && r.domain == Some(topology.root())
    }));

    let whole = single(shape(8, 1, 8, 1, 1), None, any_h100());
    let outcome = placer.place_gang(&snapshot, &whole);
    assert_eq!(rank_gpus(placed(&outcome)[0]), (0..64).collect::<Vec<_>>());
}

#[test]
fn placing_changes_nothing_and_preview_is_the_same() {
    let topology = hgx(2, 4);
    let snapshot = held(&topology, 0..4);
    let gang = gang_of(
        &[("a", shape(4, 1, 3, 1, 1)), ("b", shape(8, 1, 2, 1, 1))],
        Some(data_comm(GIB)),
        any_h100(),
        SparePolicy::new(Some((1, 8))).unwrap(),
    );
    let mut placer = placer(&topology);
    let first = placer.place_gang(&snapshot, &gang);
    assert!(first.is_placed());
    let spent = placer.expansions();
    assert!(spent > 0 && spent < Budget::default().max_expansions);
    // Again, a preview, and a placer that has never placed anything.
    assert_eq!(placer.place_gang(&snapshot, &gang), first);
    assert_eq!(placer.preview(&snapshot, &gang), first);
    assert_eq!(placer.expansions(), spent);
    assert_eq!(self::placer(&topology).preview(&snapshot, &gang), first);
    // Another gang in between does not disturb it either.
    let other = single(shape(8, 1, 6, 1, 1), None, any_h100());
    assert!(placer.place_gang(&snapshot, &other).is_placed());
    assert_eq!(placer.place_gang(&snapshot, &gang), first);
    assert!(snapshot.check().is_empty());
    assert_eq!(snapshot.free(topology.root(), &GpuModel::H100Sxm), 60);
}

// ---------------------------------------------------------------------
// Reasons
// ---------------------------------------------------------------------

#[test]
fn every_scope_that_fails_is_in_the_trail() {
    // One GPU of every node is in use, and the job needs a whole node.
    // No Node or NVLink domain has eight free GPUs; the units and the
    // site have plenty, but no whole group.
    let topology = hgx(2, 2);
    let snapshot = held(&topology, [0, 8, 16, 24]);
    let gang = single(shape(8, 1, 1, 1, 1), None, any_h100());
    let outcome = placer(&topology).place_gang(&snapshot, &gang);
    let trail = pending(&outcome);

    let mut expected = Vec::new();
    for level in [TopologyLevel::Node, TopologyLevel::NvlinkDomain] {
        for &domain in topology.domains_at(level) {
            expected.push((ReasonCode::InsufficientCapacity, level, domain));
        }
    }
    for &unit in topology.domains_at(TopologyLevel::Leaf) {
        expected.push((ReasonCode::NoNvlinkDomainFits, TopologyLevel::Leaf, unit));
    }
    expected.push((
        ReasonCode::NoNvlinkDomainFits,
        TopologyLevel::Site,
        topology.root(),
    ));
    let got: Vec<(ReasonCode, TopologyLevel, DomainId)> = trail
        .reasons()
        .iter()
        .map(|r| (r.code, r.level.unwrap(), r.domain.unwrap()))
        .collect();
    // Narrowest level first, in ID order within a level.
    assert_eq!(got, expected);
    assert_eq!(got.len(), 4 + 4 + 2 + 1);
    assert!(trail.reasons().iter().all(|r| r.count == 1));
}

#[test]
fn a_level_where_very_many_domains_fail_is_tallied() {
    // 96 nodes, each with one GPU in use, and a job that needs a whole
    // one. At Node level and at NVLink level 96 domains fail: the first
    // 64 are named and the other 32 counted in one reason. The three
    // units and the site fail by name.
    let topology = hgx(3, 32);
    let snapshot = held(&topology, (0..96).map(|n| n * 8));
    let gang = single(shape(8, 1, 1, 1, 1), None, any_h100());
    let outcome = placer(&topology).place_gang(&snapshot, &gang);
    let trail = pending(&outcome);
    assert_eq!(MAX_NAMED_DOMAINS, 64);
    assert_eq!(trail.len(), (64 + 1) + (64 + 1) + 3 + 1);

    for level in [TopologyLevel::Node, TopologyLevel::NvlinkDomain] {
        let at_level: Vec<&Reason> = trail
            .reasons()
            .iter()
            .filter(|r| r.level == Some(level))
            .collect();
        let (named, counted) = at_level.split_at(64);
        // The named ones are the first 64 domains of the level, in order.
        let domains: Vec<DomainId> = named.iter().map(|r| r.domain.unwrap()).collect();
        assert_eq!(domains, topology.domains_at(level)[..64]);
        assert!(named.iter().all(|r| r.count == 1));
        let [rest] = counted else {
            panic!("one reason for the rest, got {counted:?}");
        };
        assert_eq!(rest.code, ReasonCode::InsufficientCapacity);
        assert_eq!((rest.domain, rest.count), (None, 32));
        assert_eq!(rest.detail, UNNAMED_DETAIL);
    }
    // Every domain that failed is in the trail, one way or the other.
    let counted: u32 = trail.reasons().iter().map(|r| r.count).sum();
    assert_eq!(counted, 96 + 96 + 3 + 1);
    // The tally is the most frequent reason, so it leads the summary.
    assert_eq!(trail.top(1)[0].count, 32);
}

#[test]
fn a_reservation_for_someone_else_is_left_alone() {
    let topology = hgx(2, 4);
    let unit = units(&topology);
    // 30 of unit 0's 32 GPUs are promised to another workload.
    let held_for = |who: &str| {
        snapshot_with(
            &topology,
            vec![],
            vec![],
            vec![reservation("hold", who, &[(unit[0], 30)])],
        )
    };
    let gang = single(shape(8, 1, 1, 1, 1), None, any_h100());
    let mut placer = placer(&topology);

    // Unit 0 has room for 2 of the job's 8 GPUs: the job goes to unit 1,
    // though unit 0's nodes have the lower IDs.
    let outcome = placer.place_gang(&held_for("someone-else"), &gang);
    assert_eq!(rank_gpus(placed(&outcome)[0]), (32..40).collect::<Vec<_>>());

    // The job's own reservation does not stand in its way.
    let outcome = placer.place_gang(&held_for("job"), &gang);
    assert_eq!(rank_gpus(placed(&outcome)[0]), (0..8).collect::<Vec<_>>());

    // Five nodes fit the cluster but not beside the reservation: of the
    // site's 64 GPUs, 34 are not spoken for. Only the site is large
    // enough to be a scope, and it is the one reason.
    let big = single(shape(8, 1, 5, 1, 1), None, any_h100());
    let outcome = placer.place_gang(&held_for("someone-else"), &big);
    let trail = pending(&outcome);
    assert_eq!(trail.len(), 1);
    let reason = &trail.reasons()[0];
    assert_eq!(reason.code, ReasonCode::ReservationHeld);
    assert_eq!(reason.level, Some(TopologyLevel::Site));
    assert_eq!(reason.domain, Some(topology.root()));

    // Four nodes are within what is not spoken for, and unit 1 has them.
    let four_nodes = single(shape(8, 1, 4, 1, 1), None, any_h100());
    let outcome = placer.place_gang(&held_for("someone-else"), &four_nodes);
    assert_eq!(rank_gpus(placed(&outcome)[0]), (32..64).collect::<Vec<_>>());
    assert!(placer.place_gang(&held_for("job"), &big).is_placed());

    // A reservation on the site counts against every scope inside it.
    let site = snapshot_with(
        &topology,
        vec![],
        vec![],
        vec![reservation(
            "hold",
            "someone-else",
            &[(topology.root(), 60)],
        )],
    );
    let outcome = placer.place_gang(&site, &gang);
    let trail = pending(&outcome);
    assert!(trail
        .reasons()
        .iter()
        .all(|r| r.code == ReasonCode::ReservationHeld));
    let four = single(shape(4, 1, 1, 1, 1), None, any_h100());
    assert!(placer.place_gang(&site, &four).is_placed());
}

#[test]
fn a_reservation_the_placer_is_told_to_disregard_holds_nothing() {
    let topology = hgx(2, 4);
    let unit = units(&topology);
    // 30 of unit 0's GPUs are promised to one workload and all of unit
    // 1's to another.
    let snapshot = snapshot_with(
        &topology,
        vec![],
        vec![],
        vec![
            reservation("hold-0", "someone", &[(unit[0], 30)]),
            reservation("hold-1", "someone-else", &[(unit[1], 32)]),
        ],
    );
    let gang = single(shape(8, 1, 1, 1, 1), None, any_h100());
    let mut placer = placer(&topology);
    assert!(!placer.place_gang(&snapshot, &gang).is_placed());

    // Disregarding the first, unit 0 is open; the second still holds.
    placer.set_ignored_reservations(&["hold-0".parse().unwrap()]);
    let outcome = placer.place_gang(&snapshot, &gang);
    assert_eq!(rank_gpus(placed(&outcome)[0]), (0..8).collect::<Vec<_>>());
    let five_nodes = single(shape(8, 1, 5, 1, 1), None, any_h100());
    assert!(!placer.place_gang(&snapshot, &five_nodes).is_placed());
    // Disregarding both, the cluster is.
    placer.set_ignored_reservations(&["hold-0".parse().unwrap(), "hold-1".parse().unwrap()]);
    assert!(placer.place_gang(&snapshot, &five_nodes).is_placed());
    // A reservation nobody has is nothing to disregard.
    placer.set_ignored_reservations(&["nobody".parse().unwrap()]);
    assert!(!placer.place_gang(&snapshot, &gang).is_placed());
    // And an empty list disregards none again.
    placer.set_ignored_reservations(&["hold-0".parse().unwrap()]);
    placer.set_ignored_reservations(&[]);
    assert!(!placer.place_gang(&snapshot, &gang).is_placed());
    // Nothing of it is in the snapshot: the reservations are as they were.
    assert_eq!(snapshot.reservations().len(), 2);
}

#[test]
fn the_weights_of_a_placer_can_be_changed_between_placements() {
    let topology = hgx(2, 4);
    let snapshot = empty_snapshot(&topology);
    let gang = single(shape(8, 1, 2, 1, 1), None, any_h100());
    let mut placer = placer(&topology);
    let before = placer.place_gang(&snapshot, &gang);
    let mut weights = Weights::default();
    weights.hops = weights.hops.saturating_add(5);
    placer.set_weights(weights);
    assert_eq!(placer.weights(), &weights);
    // The same placement, scored with the new weights.
    let after = placer.place_gang(&snapshot, &gang);
    assert_eq!(rank_gpus(placed(&after)[0]), rank_gpus(placed(&before)[0]));
    // Set back, the score is what it was.
    placer.set_weights(Weights::default());
    assert_eq!(placer.place_gang(&snapshot, &gang), before);
}

#[test]
fn a_rail_aligned_job_needs_room_on_every_rail() {
    // tp 4 × dp 4 with data traffic is rail aligned. On each node GPUs 6
    // and 7 are in use: the two GPUs with a NIC on rail 6 or rail 7. So
    // those rails have no free GPU anywhere, and no scope wider than an
    // NVLink domain passes the rail test.
    let topology = hgx(1, 4);
    let snapshot = held(&topology, [6, 7, 14, 15, 22, 23, 30, 31]);
    let aligned = single(shape(4, 1, 4, 1, 1), Some(data_comm(GIB)), any_h100());
    let outcome = placer(&topology).place_gang(&snapshot, &aligned);
    let trail = pending(&outcome);
    assert!(trail.reasons().iter().any(|r| {
        r.code == ReasonCode::RailAlignmentImpossible && r.level == Some(TopologyLevel::Site)
    }));

    // The same job without data traffic has no use for rails and fits:
    // one group on each node.
    let plain = single(shape(4, 1, 4, 1, 1), None, any_h100());
    let outcome = placer(&topology).place_gang(&snapshot, &plain);
    assert_eq!(
        rank_gpus(placed(&outcome)[0]),
        [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
    );

    // On an empty pod the aligned job uses every rail of two nodes, and
    // every data-parallel pair is on matching rails.
    let outcome = placer(&topology).place_gang(&empty_snapshot(&topology), &aligned);
    let candidate = placed(&outcome)[0];
    assert_eq!(candidate.score().get(ScoreTerm::RailMisalignment), 0);
}

#[test]
fn a_job_the_topology_can_never_hold_says_so() {
    let topology = hgx(2, 4);
    let snapshot = empty_snapshot(&topology);
    // 48 GPUs with placements capped at one unit of 32.
    let capped = PlacementConfig {
        max_scope_level: TopologyLevel::Leaf,
        ..PlacementConfig::default()
    };
    let gang = single(shape(8, 1, 6, 1, 1), None, any_h100());
    let outcome = placer_with(&topology, capped, Budget::default()).place_gang(&snapshot, &gang);
    let trail = pending(&outcome);
    assert_eq!(trail.len(), 1);
    assert_eq!(trail.reasons()[0].code, ReasonCode::InsufficientCapacity);
    assert_eq!(trail.reasons()[0].detail, "role worker");

    // A GPU model the cluster does not have.
    let other = single(
        shape(1, 1, 1, 1, 1),
        None,
        Constraints::for_gpu(GpuSelector::Model(GpuModel::B200)),
    );
    let outcome = placer(&topology).place_gang(&snapshot, &other);
    assert_eq!(
        pending(&outcome).reasons()[0].code,
        ReasonCode::InsufficientCapacity
    );
}

#[test]
fn bad_input_is_reported_not_panicked_on() {
    let topology = hgx(2, 4);
    let gang = single(shape(8, 1, 1, 1, 1), None, any_h100());
    // A snapshot of another cluster.
    let elsewhere = empty_snapshot(&hgx(1, 2));
    let outcome = placer(&topology).place_gang(&elsewhere, &gang);
    let trail = pending(&outcome);
    assert!(trail.reasons()[0].detail.starts_with(MALFORMED_INPUT));

    // A required domain the topology does not have.
    let constraints = Rules {
        require: vec![by_id(DomainId::new(1_000_000))],
        ..Rules::default()
    }
    .h100();
    let lost = single(shape(8, 1, 1, 1, 1), None, constraints);
    let outcome = placer(&topology).place_gang(&empty_snapshot(&topology), &lost);
    let reason = &pending(&outcome).reasons()[0];
    assert_eq!(reason.code, ReasonCode::ConstraintUnsatisfiable);
    assert!(reason.detail.contains(MALFORMED_INPUT), "{}", reason.detail);

    // A configuration that does not validate, and a context of another
    // cluster.
    let bad = PlacementConfig {
        cross_domain_share_bp: 10_001,
        ..PlacementConfig::default()
    };
    let refused = Placer::new(
        Arc::clone(&topology),
        bad,
        Weights::default(),
        Budget::default(),
        None,
    );
    assert!(matches!(refused, Err(PlacementError::InvalidRequest(_))));
    let foreign = PerfContext::new(&hgx(1, 2), PerfParams::default()).unwrap();
    let refused = Placer::new(
        Arc::clone(&topology),
        PlacementConfig::default(),
        Weights::default(),
        Budget::default(),
        Some(foreign),
    );
    assert!(matches!(refused, Err(PlacementError::InvalidRequest(_))));
}

// ---------------------------------------------------------------------
// The budget
// ---------------------------------------------------------------------

#[test]
fn a_search_that_runs_out_returns_the_best_so_far_or_says_so() {
    // Node 0 has four GPUs free: the best home for a group of four, and
    // the first scope searched.
    let topology = hgx(2, 4);
    let snapshot = held(&topology, 0..4);
    let gang = single(shape(4, 1, 1, 1, 1), None, any_h100());
    let run = |max_expansions: u64| {
        let budget = Budget {
            max_expansions,
            ..Budget::default()
        };
        let mut placer = placer_with(&topology, PlacementConfig::default(), budget);
        let outcome = placer.place_gang(&snapshot, &gang);
        (outcome, placer.expansions())
    };

    let (unbounded, full) = run(Budget::default().max_expansions);
    assert_eq!(rank_gpus(placed(&unbounded)[0]), [4, 5, 6, 7]);

    // The scope test alone looks at every domain of four levels: 32 PCIe
    // switches hold two GPUs and are not a scope level; 8 nodes, 8 NVLink
    // domains, 2 units and the site are.
    let scope_tests = 8 + 8 + 2 + 1;
    let mut first_placed = None;
    for limit in 0..=full + 1 {
        let (outcome, spent) = run(limit);
        assert!(spent <= limit);
        match &outcome {
            PlacementOutcome::Pending(trail) => {
                // Out of budget before the first candidate: the trail
                // says so, last, after the reasons met on the way.
                assert!(first_placed.is_none(), "limit {limit} lost a candidate");
                let last = trail.reasons().last().unwrap();
                assert_eq!(last.code, ReasonCode::TimeBudgetExceeded, "limit {limit}");
                assert!(limit < full);
            }
            PlacementOutcome::Placed(_) => {
                first_placed.get_or_insert(limit);
                // Whatever is returned is a complete candidate.
                assert_eq!(placed(&outcome)[0].ranks().len(), 4);
            }
        }
        if limit >= full {
            assert_eq!(outcome, unbounded);
            assert_eq!(spent, full);
        }
    }
    // A candidate needs the scope tests, a look at the first scope's
    // GPUs and the mapping; it does not need the whole search.
    let first = first_placed.unwrap();
    assert!(first > scope_tests && first < full, "{first} of {full}");
    // The first scope searched is the tightest, so even the earliest
    // answer is the best one here.
    assert_eq!(run(first).0, unbounded);
}

#[test]
fn the_meter_counts_domains_and_gpus() {
    // A cluster of one node, with one group of eight to place. A PCIe
    // switch holds two GPUs, so the scope levels are Node, NVLink domain,
    // Leaf and Site, one domain each: 4 scope tests.
    let topology = hgx(1, 1);
    let snapshot = empty_snapshot(&topology);
    let gang = single(shape(8, 1, 1, 1, 1), None, any_h100());
    let mut placer = placer(&topology);
    assert!(placer.place_gang(&snapshot, &gang).is_placed());
    // The node is searched as its NVLink domain, which is then not
    // searched again: 1 for the domain and 8 for its GPUs, once, and 8 to
    // map the 8 ranks, once, since every later selection is the same.
    let nvlink_scope = (1 + 8) + 8;
    // From the unit, each of the three orderings looks at the unit's one
    // child. From the site, each looks at the site's child and that
    // child's child, and the first also at the unit's own capacity.
    let unit_scope = 3;
    let site_scope = 3 * 2 + 1;
    assert_eq!(
        placer.expansions(),
        4 + nvlink_scope + unit_scope + site_scope
    );
}

// ---------------------------------------------------------------------
// search_role itself
// ---------------------------------------------------------------------

#[test]
fn search_role_reads_the_overlay_and_leaves_it_alone() {
    let topology = hgx(2, 4);
    let snapshot = empty_snapshot(&topology);
    let j = job(&topology, shape(8, 1, 2, 1, 1), None, any_h100());
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let budget = Budget::default();
    let mut scratch = DescentScratch::new();
    let mut overlay = Overlay::new(&topology);
    let mut search = |overlay: &Overlay, meter: &mut Meter| {
        search_role(
            &snapshot,
            overlay,
            &j.filters,
            &j.plan,
            &j.request,
            &PlacementConfig::default(),
            &Weights::default(),
            &budget,
            meter,
            &ctx,
            None,
            &mut scratch,
        )
    };

    let mut meter = Meter::for_search(&budget);
    let first = search(&overlay, &mut meter).unwrap();
    assert_eq!(rank_gpus(&first), (0..16).collect::<Vec<_>>());
    assert!(overlay.taken().is_empty());
    let spent = meter.spent();
    assert!(spent > 0);

    // With nodes 0 and 1 taken earlier in the cycle, the job goes on to
    // nodes 2 and 3. The meter keeps counting.
    let model = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    for g in 0..16 {
        overlay.take(&topology, GpuId::new(g), model);
    }
    let second = search(&overlay, &mut meter).unwrap();
    assert_eq!(rank_gpus(&second), (16..32).collect::<Vec<_>>());
    assert_eq!(overlay.taken().len(), 16);
    assert!(meter.spent() > spent);

    // A meter with nothing left finds nothing.
    let mut empty = Meter::new(0);
    let trail = search(&overlay, &mut empty).unwrap_err();
    assert_eq!(trail.len(), 1);
    assert_eq!(trail.reasons()[0].code, ReasonCode::TimeBudgetExceeded);
}

#[test]
fn a_plan_for_another_request_is_malformed_input() {
    let topology = hgx(2, 4);
    let snapshot = empty_snapshot(&topology);
    let j = job(&topology, shape(8, 1, 2, 1, 1), None, any_h100());
    let other = job(&topology, shape(4, 1, 2, 1, 1), None, any_h100());
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let budget = Budget::default();
    let trail = search_role(
        &snapshot,
        &Overlay::new(&topology),
        &j.filters,
        &other.plan,
        &j.request,
        &PlacementConfig::default(),
        &Weights::default(),
        &budget,
        &mut Meter::for_search(&budget),
        &ctx,
        None,
        &mut DescentScratch::new(),
    )
    .unwrap_err();
    let expected: &[Reason] = trail.reasons();
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].code, ReasonCode::ConstraintUnsatisfiable);
    assert!(expected[0].detail.starts_with(MALFORMED_INPUT));
}

#[test]
fn the_perf_term_needs_a_context_and_a_weight() {
    let topology = hgx(2, 4);
    let snapshot = empty_snapshot(&topology);
    let gang = single(shape(8, 1, 2, 1, 1), Some(data_comm(GIB)), any_h100());
    let weights = Weights {
        perf: 1,
        ..Weights::default()
    };
    let place = |weights: Weights, perf: Option<PerfContext>| {
        let mut placer = Placer::new(
            Arc::clone(&topology),
            PlacementConfig::default(),
            weights,
            Budget::default(),
            perf,
        )
        .unwrap();
        let outcome = placer.place_gang(&snapshot, &gang);
        placed(&outcome)[0].score().clone()
    };
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let has_perf =
        |score: &topsched_placement::ScoreBreakdown| score.terms.contains_key(&ScoreTerm::Perf);
    // A weight and a context: estimated. A weight alone, or a context
    // alone: not.
    let estimated = place(weights, Some(ctx.clone()));
    assert!(has_perf(&estimated));
    assert!(estimated.get(ScoreTerm::Perf) > 0);
    assert!(!has_perf(&place(weights, None)));
    assert!(!has_perf(&place(Weights::default(), Some(ctx))));
    // The workload ID is the placement's.
    let mut placer = placer(&topology);
    let PlacementOutcome::Placed(placement) = placer.place_gang(&snapshot, &gang) else {
        panic!("placed");
    };
    assert_eq!(placement.workload, workload_id("job"));
}
