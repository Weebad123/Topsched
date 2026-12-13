//! The fast path on clusters small enough to work out by hand.
//!
//! Most tests run on an HGX pod of 3 units × 2 nodes × 8 H100s: GPU `g`
//! is GPU `g % 8` of node `g / 8`, and nodes `2u` and `2u + 1` are unit
//! `u`. Every node is its own NVLink domain.

mod common;

use std::sync::Arc;

use common::{
    any_h100, by_id, empty_snapshot, gpus, hgx, reservation, role, running, snapshot_with,
    workload, workload_id, Rules,
};
use topsched_index::ClusterSnapshot;
use topsched_model::constraints::{Constraints, GpuSelector, IsolationLevel, SparePolicy};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::reasons::{ReasonCode, ReasonTrail};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::WorkloadKind;
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_placement::scoring::weights::SPREAD_BIAS_WEIGHT;
use topsched_placement::search::budget::Budget;
use topsched_placement::{
    plan_workload, Candidate, FilterSet, Overlay, PlacementConfig, PlacementError,
    PlacementOutcome, PlacementRequest, ReplicaPlacer, ScoreTerm, Slot, SlotTable, Weights,
    WorkloadPlan, MALFORMED_INPUT,
};
use topsched_topology::generators::{nvl72_su, Nvl72SuParams};
use topsched_topology::Topology;

/// The request for one replica of `group` GPUs of the inference
/// workload `service`, role `server`.
fn replica(group: u32, constraints: Constraints) -> PlacementRequest {
    let job = workload(
        "service",
        WorkloadKind::Inference,
        vec![role("server", 1, group, None, None)],
        constraints,
        SparePolicy::NONE,
    );
    match plan_workload(&job).unwrap() {
        WorkloadPlan::Replicas { request, .. } => request,
        other => panic!("expected replicas, got {other:?}"),
    }
}

fn placer(topology: &Arc<Topology>) -> ReplicaPlacer {
    placer_with(topology, Weights::default(), Budget::default())
}

fn placer_with(topology: &Arc<Topology>, weights: Weights, budget: Budget) -> ReplicaPlacer {
    ReplicaPlacer::new(
        Arc::clone(topology),
        PlacementConfig::default(),
        weights,
        budget,
        None,
    )
    .unwrap()
}

#[track_caller]
fn placed(outcome: &PlacementOutcome) -> &Candidate {
    match outcome {
        PlacementOutcome::Placed(placement) => {
            assert_eq!(placement.workload, workload_id("service"));
            assert_eq!(placement.candidates.len(), 1);
            &placement.candidates[0]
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

/// The first GPU of every replica placed, and `None` for the pending.
fn firsts(outcomes: &[PlacementOutcome]) -> Vec<Option<u32>> {
    outcomes
        .iter()
        .map(|outcome| match outcome {
            PlacementOutcome::Placed(placement) => {
                Some(placement.candidates[0].ranks()[0].gpu.get())
            }
            PlacementOutcome::Pending(_) => None,
        })
        .collect()
}

fn held(topology: &Arc<Topology>, ids: impl IntoIterator<Item = u32>) -> ClusterSnapshot {
    snapshot_with(
        topology,
        vec![],
        vec![running("other", &gpus(ids), &[])],
        vec![],
    )
}

fn nvlink_of(topology: &Topology, node: u32) -> DomainId {
    topology
        .gpu_ancestor(GpuId::new(node * 8), TopologyLevel::NvlinkDomain)
        .unwrap()
}

fn node_domain(topology: &Topology, node: u32) -> DomainId {
    topology
        .gpu_ancestor(GpuId::new(node * 8), TopologyLevel::Node)
        .unwrap()
}

fn units(topology: &Topology) -> Vec<DomainId> {
    topology.domains_at(TopologyLevel::Leaf).to_vec()
}

// ---------------------------------------------------------------------
// The slot table
// ---------------------------------------------------------------------

#[test]
fn the_table_lists_the_nvlink_domains_with_room() {
    // Node 0 has three GPUs free, node 1 four, the others all eight.
    let topology = hgx(3, 2);
    let snapshot = held(&topology, (0..5).chain(8..12));
    let request = replica(4, any_h100());
    let filters = FilterSet::compile(&topology, &request, &PlacementConfig::default()).unwrap();
    let unit = units(&topology);

    let table = SlotTable::build(&snapshot, &filters, &GpuModel::H100Sxm, 4);
    assert_eq!(table.group_size(), 4);
    let slot = |node: u32, usable: u32| Slot {
        nvlink_domain: nvlink_of(&topology, node),
        usable,
        leaf: Some(unit[node as usize / 2]),
        best_node_usable: usable,
        node_gpus: 8,
    };
    // Node 0 is three short of a group and has no slot. In ID order.
    assert_eq!(
        table.slots(),
        [slot(1, 4), slot(2, 8), slot(3, 8), slot(4, 8), slot(5, 8)]
    );
    assert_eq!((table.len(), table.is_empty()), (5, false));
    assert!(table.slots().iter().all(|slot| slot.holds(4)));
    assert_eq!(table.slot(nvlink_of(&topology, 1)), Some(&slot(1, 4)));
    assert_eq!(table.slot(nvlink_of(&topology, 0)), None);

    // A group of eight leaves only the whole nodes.
    let whole = SlotTable::build(&snapshot, &filters, &GpuModel::H100Sxm, 8);
    assert_eq!(
        whole.slots(),
        [slot(2, 8), slot(3, 8), slot(4, 8), slot(5, 8)]
    );
    // A group of nothing, a group no node holds, a model nobody has.
    assert!(SlotTable::build(&snapshot, &filters, &GpuModel::H100Sxm, 0).is_empty());
    assert!(SlotTable::build(&snapshot, &filters, &GpuModel::H100Sxm, 9).is_empty());
    assert!(SlotTable::build(&snapshot, &filters, &GpuModel::B200, 4).is_empty());

    // What an overlay has taken is gone: node 2 without its GPUs 16–20.
    let mut overlay = Overlay::new(&topology);
    let model = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    for g in 16..21 {
        overlay.take(&topology, GpuId::new(g), model);
    }
    let over = SlotTable::build_over(&snapshot, &overlay, &filters, &[GpuModel::H100Sxm], 4);
    assert_eq!(
        over.slots(),
        [slot(1, 4), slot(3, 8), slot(4, 8), slot(5, 8)]
    );
}

#[test]
fn the_table_honours_filters_and_isolation() {
    let topology = hgx(3, 2);
    let snapshot = held(&topology, (0..5).chain(8..12));
    let unit = units(&topology);
    let table = |constraints: Constraints| {
        let request = replica(4, constraints);
        let filters = FilterSet::compile(&topology, &request, &PlacementConfig::default()).unwrap();
        let table = SlotTable::build(&snapshot, &filters, &GpuModel::H100Sxm, 4);
        table
            .slots()
            .iter()
            .map(|slot| (slot.nvlink_domain, slot.usable))
            .collect::<Vec<_>>()
    };
    let nvl = |node: u32| nvlink_of(&topology, node);

    // A node that is in use at all cannot be had exclusively.
    let exclusive = Rules {
        isolation: IsolationLevel::ExclusiveNode,
        ..Rules::default()
    };
    assert_eq!(
        table(exclusive.h100()),
        [(nvl(2), 8), (nvl(3), 8), (nvl(4), 8), (nvl(5), 8)]
    );
    // Required and forbidden domains prune whole NVLink domains.
    let fenced = Rules {
        require: vec![by_id(unit[0]), by_id(unit[1])],
        forbid: vec![by_id(nvl(2))],
        ..Rules::default()
    };
    assert_eq!(table(fenced.h100()), [(nvl(1), 4), (nvl(3), 8)]);
}

#[test]
fn a_slot_knows_its_best_node() {
    // Racks of three trays of four GPUs: a rack is one NVLink domain, a
    // tray one node.
    let params = Nvl72SuParams {
        num_sus: 1,
        racks_per_su: 2,
        trays_per_rack: 3,
        leaves_per_rail: 2,
        spines_per_rail: 2,
        ..Nvl72SuParams::default()
    };
    let topology = Arc::new(nvl72_su::generate(&params).unwrap());
    let racks = topology.domains_at(TopologyLevel::NvlinkDomain).to_vec();
    assert_eq!(racks.len(), 2);
    let rack_gpus = topology.gpus_in(racks[0]).to_vec();
    assert_eq!(rack_gpus.len(), 12);
    // Hold two GPUs of the first tray and one of the second.
    let first_tray = topology
        .node(topology.gpu(rack_gpus[0]).unwrap().node)
        .unwrap()
        .gpus()
        .to_vec();
    let other = rack_gpus
        .iter()
        .copied()
        .find(|g| !first_tray.contains(g))
        .unwrap();
    let in_use = [first_tray[0], first_tray[1], other];
    let snapshot = snapshot_with(
        &topology,
        vec![],
        vec![running("other", &in_use, &[])],
        vec![],
    );
    let request = replica(8, Constraints::for_gpu(GpuSelector::Model(GpuModel::Gb200)));
    let filters = FilterSet::compile(&topology, &request, &PlacementConfig::default()).unwrap();
    let table = SlotTable::build(&snapshot, &filters, &GpuModel::Gb200, 8);
    let slot = table.slot(racks[0]).unwrap();
    // 9 GPUs free; the third tray is whole.
    assert_eq!(
        (slot.usable, slot.best_node_usable, slot.node_gpus),
        (9, 4, 4)
    );
    // Eight GPUs are more than a tray: the rack as a whole holds them.
    assert!(slot.holds(8) && slot.holds(9) && !slot.holds(10));
    // A group that fits a tray needs a tray with that many free.
    assert!(slot.holds(4) && slot.holds(1) && !slot.holds(0));
    let tight = Slot {
        best_node_usable: 3,
        ..*slot
    };
    assert!(tight.holds(3) && !tight.holds(4) && tight.holds(5));

    // A replica of eight is placed across trays of one rack.
    let outcomes = ReplicaPlacer::new(
        Arc::clone(&topology),
        PlacementConfig::default(),
        Weights::default(),
        Budget::default(),
        None,
    )
    .unwrap()
    .place_replicas(&snapshot, &request, 3, &[]);
    // The first rack fits the first replica best, 9 usable against 12;
    // the second replica goes to the second rack. That leaves one GPU in
    // the first rack and four in the second: too few for a third.
    let nvlink = |outcome: &PlacementOutcome| {
        let candidate = placed(outcome);
        let domains: Vec<DomainId> = candidate
            .partitions()
            .iter()
            .map(|p| p.nvlink_domain())
            .collect();
        assert_eq!(domains.len(), 1);
        assert_eq!(candidate.ranks().len(), 8);
        domains[0]
    };
    assert_eq!(nvlink(&outcomes[0]), racks[0]);
    assert_eq!(nvlink(&outcomes[1]), racks[1]);
    assert_eq!(
        pending(&outcomes[2]).reasons()[0].code,
        ReasonCode::InsufficientCapacity
    );
}

// ---------------------------------------------------------------------
// Which slot a replica gets
// ---------------------------------------------------------------------

#[test]
fn replicas_spread_over_leaves_then_over_nvlink_domains() {
    let topology = hgx(3, 2);
    let snapshot = empty_snapshot(&topology);
    let request = replica(4, any_h100());
    let mut placer = placer(&topology);
    let outcomes = placer.place_replicas(&snapshot, &request, 7, &[]);
    assert_eq!(outcomes.len(), 7);
    // One per unit, on the unit's first node; then one per unit on its
    // second node; then, with every unit and every node holding its
    // share, the lowest ID again.
    assert_eq!(
        firsts(&outcomes),
        [0, 16, 32, 8, 24, 40, 4].map(Some).to_vec()
    );

    let first = placed(&outcomes[0]);
    assert_eq!(rank_gpus(first), [0, 1, 2, 3]);
    assert_eq!(first.role(), "server");
    assert_eq!(
        first.ranks().iter().map(|s| s.rank).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    // GPUs 0–3 are two PCIe switches of node 0.
    assert_eq!(first.scope(), node_domain(&topology, 0));
    assert!(first.spares().is_empty() && first.bandwidth().is_empty());
    assert_eq!(first.partitions().len(), 1);
    assert_eq!(first.partitions()[0].gpus(), gpus(0..4));
    let nics: Vec<u32> = first.ranks().iter().map(|s| s.nic.unwrap().get()).collect();
    assert_eq!(nics, [0, 0, 2, 2]);

    // The Spread term: 1 000 per sibling under the same leaf and 100
    // more per sibling in the same NVLink domain, at weight 300.
    let spread: Vec<u64> = outcomes
        .iter()
        .map(|outcome| placed(outcome).score().terms[&ScoreTerm::Spread])
        .collect();
    assert_eq!(spread, [0, 0, 0, 1_000, 1_000, 1_000, 2_100]);
    // The first replica breaks a whole node and strands four GPUs; the
    // last finishes a node off.
    assert_eq!(first.score().get(ScoreTerm::Fragmentation), 1_004);
    assert_eq!(first.score().total, 200 * 1_004);
    let last = placed(&outcomes[6]).score();
    assert_eq!(last.get(ScoreTerm::Fragmentation), 0);
    assert_eq!(last.total, SPREAD_BIAS_WEIGHT * 2_100);

    // The same call gives the same answer, and so does a new placer.
    assert_eq!(placer.place_replicas(&snapshot, &request, 7, &[]), outcomes);
    assert_eq!(
        self::placer(&topology).place_replicas(&snapshot, &request, 7, &[]),
        outcomes
    );
    assert!(snapshot.check().is_empty());
}

#[test]
fn among_equals_the_tightest_slot_wins() {
    // Node 3 has four GPUs free and node 5 six; the rest are whole. No
    // replica is placed yet, so the counts are all zero and the fit
    // decides: node 3, then node 5.
    let topology = hgx(3, 2);
    let snapshot = held(&topology, (24..28).chain(40..42));
    let request = replica(4, any_h100());
    let outcomes = placer(&topology).place_replicas(&snapshot, &request, 1, &[]);
    assert_eq!(rank_gpus(placed(&outcomes[0])), [28, 29, 30, 31]);

    // Spreading comes before fitting: the second replica leaves unit 1,
    // and of the units without a replica it is unit 2 that has the
    // tighter node; the third goes to unit 0.
    let outcomes = placer(&topology).place_replicas(&snapshot, &request, 3, &[]);
    assert_eq!(firsts(&outcomes), [Some(28), Some(42), Some(0)]);
}

#[test]
fn preferred_domains_come_first() {
    let topology = hgx(3, 2);
    let snapshot = empty_snapshot(&topology);
    let unit = units(&topology);
    let mut request = replica(4, any_h100());
    request.preferences.preferred_domains = vec![by_id(unit[2])];
    let mut placer = placer(&topology);
    // Unit 2 holds four replicas of four. They all go there, spread over
    // its two nodes, before any other unit is touched.
    let outcomes = placer.place_replicas(&snapshot, &request, 6, &[]);
    assert_eq!(
        firsts(&outcomes),
        [32, 40, 36, 44, 0, 16].map(Some).to_vec()
    );

    // A preferred node prefers the NVLink domain around it; any of
    // several preferred domains will do.
    request.preferences.preferred_domains = vec![
        by_id(node_domain(&topology, 3)),
        by_id(nvlink_of(&topology, 1)),
    ];
    let outcomes = placer.place_replicas(&snapshot, &request, 5, &[]);
    // Nodes 1 and 3 are in different units: one each, then again, and
    // then the rest of the cluster, the unit without a replica first.
    assert_eq!(firsts(&outcomes), [8, 24, 12, 28, 32].map(Some).to_vec());

    // A preferred domain the topology does not have prefers nothing.
    request.preferences.preferred_domains = vec![by_id(DomainId::new(1_000_000))];
    let outcomes = placer.place_replicas(&snapshot, &request, 2, &[]);
    assert_eq!(firsts(&outcomes), [Some(0), Some(16)]);
}

#[test]
fn existing_replicas_are_spread_away_from() {
    let topology = hgx(3, 2);
    // Two replicas already run: on node 0 and on node 2.
    let existing = vec![gpus(0..4), gpus(16..20)];
    let snapshot = held(&topology, (0..4).chain(16..20));
    let request = replica(4, any_h100());
    let mut placer = placer(&topology);
    let outcomes = placer.place_replicas(&snapshot, &request, 3, &existing);
    // Unit 2 has none; then units 0 and 1 have one each, and their
    // second nodes none.
    assert_eq!(firsts(&outcomes), [Some(32), Some(8), Some(24)]);
    let spread: Vec<u64> = outcomes
        .iter()
        .map(|outcome| placed(outcome).score().terms[&ScoreTerm::Spread])
        .collect();
    assert_eq!(spread, [0, 1_000, 1_000]);

    // Without them the same snapshot looks different to the placer.
    let outcomes = placer.place_replicas(&snapshot, &request, 1, &[]);
    assert_eq!(firsts(&outcomes), [Some(4)]);

    // A replica counts once per domain however many GPUs it has there,
    // and GPUs the topology does not have are ignored.
    let odd = vec![
        vec![GpuId::new(0), GpuId::new(1), GpuId::new(900_000)],
        vec![GpuId::new(900_001)],
    ];
    let outcomes = placer.place_replicas(&snapshot, &request, 2, &odd);
    assert_eq!(firsts(&outcomes), [Some(20), Some(32)]);
    assert_eq!(placed(&outcomes[0]).score().terms[&ScoreTerm::Spread], 0);
}

#[test]
fn only_inference_is_charged_for_crowding() {
    // A batch request through the fast path is spread the same way, but
    // the Spread term, which is about inference replicas, stays zero.
    let topology = hgx(1, 1);
    let snapshot = empty_snapshot(&topology);
    let mut request = replica(4, any_h100());
    request.kind = WorkloadKind::Batch;
    let outcomes = placer(&topology).place_replicas(&snapshot, &request, 2, &[]);
    assert_eq!(firsts(&outcomes), [Some(0), Some(4)]);
    assert_eq!(placed(&outcomes[1]).score().terms[&ScoreTerm::Spread], 0);

    request.kind = WorkloadKind::Inference;
    let outcomes = placer(&topology).place_replicas(&snapshot, &request, 2, &[]);
    assert_eq!(
        placed(&outcomes[1]).score().terms[&ScoreTerm::Spread],
        1_100
    );

    // A Spread weight of the placer's own is used as it is.
    let weights = Weights {
        spread: 7,
        fragmentation: 0,
        ..Weights::default()
    };
    let outcomes = placer_with(&topology, weights, Budget::default()).place_replicas(
        &snapshot,
        &request,
        2,
        &[],
    );
    assert_eq!(placed(&outcomes[1]).score().total, 7 * 1_100);
}

// ---------------------------------------------------------------------
// When a replica is not placed
// ---------------------------------------------------------------------

#[test]
fn every_replica_gets_an_outcome() {
    // One node: room for two replicas of four. The third and fourth are
    // pending, each with its own outcome.
    let topology = hgx(1, 1);
    let snapshot = empty_snapshot(&topology);
    let request = replica(4, any_h100());
    let mut placer = placer(&topology);
    let outcomes = placer.place_replicas(&snapshot, &request, 4, &[]);
    assert_eq!(firsts(&outcomes), [Some(0), Some(4), None, None]);
    for outcome in &outcomes[2..] {
        let trail = pending(outcome);
        assert_eq!(trail.len(), 1);
        let reason = &trail.reasons()[0];
        // Nothing is free at all.
        assert_eq!(reason.code, ReasonCode::InsufficientCapacity);
        assert_eq!(reason.level, Some(TopologyLevel::NvlinkDomain));
    }
    assert!(placer
        .place_replicas(&snapshot, &request, 0, &[])
        .is_empty());

    // Free GPUs, but no NVLink domain with a group of them.
    let pod = hgx(1, 2);
    let scattered = held(&pod, [0, 8]);
    let whole = replica(8, any_h100());
    let outcomes = self::placer(&pod).place_replicas(&scattered, &whole, 1, &[]);
    assert_eq!(
        pending(&outcomes[0]).reasons()[0].code,
        ReasonCode::NoNvlinkDomainFits
    );
}

#[test]
fn the_fast_path_stops_at_its_budget() {
    // Trying a slot costs one expansion and one for each of the eight
    // GPUs of its node.
    let topology = hgx(3, 2);
    let snapshot = empty_snapshot(&topology);
    let request = replica(4, any_h100());
    let with = |fast_path_max_expansions: u64| Budget {
        fast_path_max_expansions,
        ..Budget::default()
    };
    let outcomes = placer_with(&topology, Weights::default(), with(8)).place_replicas(
        &snapshot,
        &request,
        2,
        &[],
    );
    for outcome in &outcomes {
        let trail = pending(outcome);
        assert_eq!(trail.len(), 1);
        assert_eq!(trail.reasons()[0].code, ReasonCode::TimeBudgetExceeded);
    }
    // Each replica has the whole budget to itself.
    let outcomes = placer_with(&topology, Weights::default(), with(9)).place_replicas(
        &snapshot,
        &request,
        12,
        &[],
    );
    assert!(outcomes.iter().all(PlacementOutcome::is_placed));
}

#[test]
fn capacity_reserved_for_others_is_left_alone() {
    let topology = hgx(3, 2);
    let unit = units(&topology);
    // All of unit 0 is promised to another workload.
    let held_for = |who: &str| {
        snapshot_with(
            &topology,
            vec![],
            vec![],
            vec![reservation("hold", who, &[(unit[0], 16)])],
        )
    };
    let request = replica(4, any_h100());
    let mut placer = placer(&topology);
    let outcomes = placer.place_replicas(&held_for("someone-else"), &request, 9, &[]);
    // Units 1 and 2 hold eight replicas between them. Unit 0 has no
    // replica and is tried first, each time, and passed over.
    assert_eq!(
        firsts(&outcomes),
        [16, 32, 24, 40, 20, 36, 28, 44]
            .map(Some)
            .into_iter()
            .chain([None])
            .collect::<Vec<_>>()
    );
    let trail = pending(&outcomes[8]);
    assert_eq!(
        trail.reasons().last().unwrap().code,
        ReasonCode::NoNvlinkDomainFits
    );
    // The first replica found both of unit 0's nodes reserved.
    let PlacementOutcome::Placed(_) = &outcomes[0] else {
        panic!("placed");
    };

    // The workload's own reservation is no obstacle.
    let outcomes = placer.place_replicas(&held_for("service"), &request, 2, &[]);
    assert_eq!(firsts(&outcomes), [Some(0), Some(16)]);

    // A reservation that leaves room leaves exactly that much: 12 of
    // unit 0's 16 GPUs held, one replica of four fits there.
    let partly = snapshot_with(
        &topology,
        vec![],
        vec![],
        vec![reservation("hold", "someone-else", &[(unit[0], 12)])],
    );
    let outcomes = placer.place_replicas(&partly, &request, 9, &[]);
    let in_unit_0 = firsts(&outcomes)
        .iter()
        .filter(|first| first.is_some_and(|g| g < 16))
        .count();
    assert_eq!(in_unit_0, 1);
    assert!(outcomes.iter().all(PlacementOutcome::is_placed));
}

#[test]
fn reserved_capacity_the_placer_is_told_to_disregard_is_open() {
    let topology = hgx(3, 2);
    let unit = units(&topology);
    let snapshot = snapshot_with(
        &topology,
        vec![],
        vec![],
        vec![
            reservation("hold-0", "someone", &[(unit[0], 16)]),
            reservation("hold-1", "someone-else", &[(unit[1], 16)]),
        ],
    );
    let request = replica(4, any_h100());
    let mut placer = placer(&topology);
    // Only unit 2 is open: four replicas.
    let outcomes = placer.place_replicas(&snapshot, &request, 12, &[]);
    assert_eq!(outcomes.iter().filter(|o| o.is_placed()).count(), 4);
    // Disregarding one reservation opens its unit.
    placer.set_ignored_reservations(&["hold-1".parse().unwrap()]);
    let outcomes = placer.place_replicas(&snapshot, &request, 12, &[]);
    assert_eq!(outcomes.iter().filter(|o| o.is_placed()).count(), 8);
    assert!(firsts(&outcomes).iter().flatten().all(|&first| first >= 16));
    // Disregarding both opens the cluster.
    placer.set_ignored_reservations(&["hold-0".parse().unwrap(), "hold-1".parse().unwrap()]);
    let outcomes = placer.place_replicas(&snapshot, &request, 12, &[]);
    assert!(outcomes.iter().all(PlacementOutcome::is_placed));
    // An empty list disregards none again.
    placer.set_ignored_reservations(&[]);
    let outcomes = placer.place_replicas(&snapshot, &request, 12, &[]);
    assert_eq!(outcomes.iter().filter(|o| o.is_placed()).count(), 4);
    // The weights can be changed between calls as well.
    let mut weights = Weights::default();
    weights.spread = weights.spread.saturating_add(3);
    placer.set_weights(weights);
    assert_eq!(placer.weights(), &weights);
}

#[test]
fn an_exclusive_replica_has_its_nvlink_domain_to_itself() {
    let topology = hgx(3, 2);
    let snapshot = empty_snapshot(&topology);
    let exclusive = Rules {
        isolation: IsolationLevel::ExclusiveNvlinkDomain,
        ..Rules::default()
    };
    let request = replica(4, exclusive.h100());
    let outcomes = placer(&topology).place_replicas(&snapshot, &request, 7, &[]);
    // Six nodes, six replicas: a node with a replica is no longer free.
    assert_eq!(
        firsts(&outcomes),
        [0, 16, 32, 8, 24, 40]
            .map(Some)
            .into_iter()
            .chain([None])
            .collect::<Vec<_>>()
    );
}

#[test]
fn bad_input_makes_every_replica_pending() {
    let topology = hgx(3, 2);
    let snapshot = empty_snapshot(&topology);
    let mut placer = placer(&topology);
    let malformed = |outcomes: &[PlacementOutcome], count: usize| {
        assert_eq!(outcomes.len(), count);
        for outcome in outcomes {
            let trail = pending(outcome);
            assert_eq!(trail.len(), 1);
            assert_eq!(trail.reasons()[0].code, ReasonCode::ConstraintUnsatisfiable);
            assert!(trail.reasons()[0].detail.starts_with(MALFORMED_INPUT));
        }
    };
    // A request whose GPUs do not match its shape.
    let mut wrong = replica(4, any_h100());
    wrong.total_gpus = 5;
    malformed(&placer.place_replicas(&snapshot, &wrong, 3, &[]), 3);
    // A required domain the topology does not have.
    let lost = Rules {
        require: vec![by_id(DomainId::new(1_000_000))],
        ..Rules::default()
    };
    let request = replica(4, lost.h100());
    malformed(&placer.place_replicas(&snapshot, &request, 2, &[]), 2);
    // A snapshot of another cluster.
    let elsewhere = empty_snapshot(&hgx(1, 1));
    let request = replica(4, any_h100());
    malformed(&placer.place_replicas(&elsewhere, &request, 1, &[]), 1);
    // The placer is none the worse for it.
    let outcomes = placer.place_replicas(&snapshot, &request, 1, &[]);
    assert_eq!(firsts(&outcomes), [Some(0)]);

    // A configuration that does not validate, and a context of another
    // cluster, are refused when the placer is made.
    let bad = PlacementConfig {
        max_scope_level: TopologyLevel::Gpu,
        ..PlacementConfig::default()
    };
    let refused = ReplicaPlacer::new(
        Arc::clone(&topology),
        bad,
        Weights::default(),
        Budget::default(),
        None,
    );
    assert!(matches!(refused, Err(PlacementError::InvalidRequest(_))));
    let foreign = PerfContext::new(&hgx(1, 1), PerfParams::default()).unwrap();
    let refused = ReplicaPlacer::new(
        Arc::clone(&topology),
        PlacementConfig::default(),
        Weights::default(),
        Budget::default(),
        Some(foreign),
    );
    assert!(matches!(refused, Err(PlacementError::InvalidRequest(_))));
}
