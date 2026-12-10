//! Candidates, gang placements and the overlay.

mod common;

use common::{
    empty_snapshot, gpu, gpus, mini, reservation, running, snapshot_with, workload_id, Mini,
};
use topsched_index::CapacityIndex;
use topsched_index::HealthView;
use topsched_model::allocation::{AllocationState, BandwidthReservation, PartitionClaim};
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{AllocationId, Attempt, DomainId, Epoch, GpuId, LinkId, NicId};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_placement::scoring::weights::ScoreTerm;
use topsched_placement::{
    Candidate, GangPlacement, Overlay, PlacementError, PlacementOutcome, RankSlot, ScoreBreakdown,
};

const H100: GpuModel = GpuModel::H100Sxm;
const B200: GpuModel = GpuModel::B200;

fn slot(rank: u32, role: &str, gpu_id: u32) -> RankSlot {
    RankSlot {
        rank,
        role: role.into(),
        gpu: gpu(gpu_id),
        // Each PCIe switch has one NIC: GPUs 2k and 2k + 1 share NIC k.
        nic: Some(NicId::new(gpu_id / 2)),
    }
}

fn slots(role: &str, first_rank: u32, gpu_ids: &[u32]) -> Vec<RankSlot> {
    (first_rank..)
        .zip(gpu_ids)
        .map(|(rank, &id)| slot(rank, role, id))
        .collect()
}

fn hold(link: LinkId, mbps: u64) -> BandwidthReservation {
    BandwidthReservation::new(link, mbps).unwrap()
}

fn claim(domain: DomainId, gpu_ids: &[u32]) -> PartitionClaim {
    PartitionClaim::new(domain, gpus(gpu_ids.iter().copied())).unwrap()
}

fn candidate(m: &Mini, role: &str, scope: DomainId, ranks: Vec<RankSlot>) -> Candidate {
    Candidate::new(
        &m.topology,
        role,
        scope,
        ranks,
        Vec::new(),
        Vec::new(),
        ScoreBreakdown::new(),
    )
    .unwrap()
}

fn alloc_id(name: &str) -> AllocationId {
    name.parse().unwrap()
}

// ---------------------------------------------------------------------
// Candidate
// ---------------------------------------------------------------------

#[test]
fn candidate_sorts_ranks_and_derives_partitions() {
    let m = mini();
    // Ranks out of order, over nodes 1 and 0 (GPUs 4–7 and 0–3).
    let mut ranks = slots("worker", 0, &[5, 4, 1, 0, 7, 2]);
    ranks.reverse();
    let mut score = ScoreBreakdown::new();
    score.add(ScoreTerm::Hops, 7, 100);
    let c = Candidate::new(
        &m.topology,
        "worker",
        m.leaves[0],
        ranks,
        vec![
            hold(m.fabric[0], 100),
            hold(m.fabric[3], 50),
            hold(m.fabric[0], 25),
        ],
        gpus([6, 3]),
        score.clone(),
    )
    .unwrap();

    assert_eq!(c.role(), "worker");
    assert_eq!(c.scope(), m.leaves[0]);
    assert_eq!(c.ranks(), slots("worker", 0, &[5, 4, 1, 0, 7, 2]));
    // One partition per NVLink domain touched, GPUs sorted, by domain.
    assert_eq!(
        c.partitions(),
        [claim(m.nvl[0], &[0, 1, 2]), claim(m.nvl[1], &[4, 5, 7])]
    );
    // Bandwidth summed per link and sorted by link.
    assert_eq!(
        c.bandwidth(),
        [hold(m.fabric[0], 125), hold(m.fabric[3], 50)]
    );
    assert_eq!(c.spares(), gpus([3, 6]));
    assert_eq!(c.score(), &score);
}

#[test]
fn a_single_gpu_still_gets_a_partition() {
    let m = mini();
    let c = candidate(&m, "worker", m.pcie[2][1], slots("worker", 0, &[10]));
    assert_eq!(c.partitions(), [claim(m.nvl[2], &[10])]);
    assert!(c.bandwidth().is_empty() && c.spares().is_empty());
}

#[test]
fn candidate_score_can_be_replaced() {
    let m = mini();
    let mut c = candidate(&m, "worker", m.site, slots("worker", 0, &[0]));
    assert_eq!(c.score().total, 0);
    let mut score = ScoreBreakdown::new();
    score.add(ScoreTerm::HealthRisk, 3, 50);
    c.set_score(score.clone());
    assert_eq!(c.score(), &score);
}

#[test]
fn candidate_refuses_malformed_input() {
    let m = mini();
    let new = |scope, ranks: Vec<RankSlot>, spares: Vec<GpuId>| {
        Candidate::new(
            &m.topology,
            "worker",
            scope,
            ranks,
            Vec::new(),
            spares,
            ScoreBreakdown::new(),
        )
    };
    let invalid = |result: Result<Candidate, PlacementError>, needle: &str| match result {
        Err(PlacementError::InvalidRequest(m)) => assert!(m.contains(needle), "{m}"),
        other => panic!("expected InvalidRequest({needle}), got {other:?}"),
    };
    let duplicate = |result: Result<Candidate, PlacementError>, kind: &str, value: &str| {
        assert_eq!(
            result.unwrap_err(),
            PlacementError::Model(ModelError::DuplicateEntry {
                kind: if kind == "rank" { "rank" } else { "GpuId" },
                value: value.into()
            })
        );
    };

    invalid(new(m.site, vec![], vec![]), "no ranks");
    invalid(
        new(DomainId::new(999), slots("worker", 0, &[0]), vec![]),
        "scope",
    );
    invalid(
        new(m.site, slots("ps", 0, &[0]), vec![]),
        "belongs to role ps",
    );
    invalid(new(m.site, slots("worker", 0, &[99]), vec![]), "GPU 99");
    // GPU 8 is on node 2, under rg1; the scope is rg0.
    invalid(
        new(m.leaves[0], slots("worker", 0, &[0, 8]), vec![]),
        "outside scope",
    );
    invalid(
        new(m.site, slots("worker", 0, &[0]), gpus([99])),
        "spare GPU 99",
    );

    duplicate(
        new(
            m.site,
            vec![slot(0, "worker", 0), slot(0, "worker", 1)],
            vec![],
        ),
        "rank",
        "0",
    );
    duplicate(
        new(m.site, slots("worker", 0, &[3, 3]), vec![]),
        "GpuId",
        "3",
    );
    duplicate(
        new(m.site, slots("worker", 0, &[0]), gpus([5, 5])),
        "GpuId",
        "5",
    );
    // A spare may not be a rank GPU.
    duplicate(
        new(m.site, slots("worker", 0, &[0, 1]), gpus([1])),
        "GpuId",
        "1",
    );

    // Spares may lie outside the scope.
    assert!(new(m.leaves[0], slots("worker", 0, &[0]), gpus([8])).is_ok());
}

#[test]
fn candidate_bandwidth_overflow_is_reported() {
    let m = mini();
    let result = Candidate::new(
        &m.topology,
        "worker",
        m.site,
        slots("worker", 0, &[0]),
        vec![hold(m.fabric[0], u64::MAX), hold(m.fabric[0], 1)],
        Vec::new(),
        ScoreBreakdown::new(),
    );
    assert_eq!(
        result.unwrap_err(),
        PlacementError::Overflow("bandwidth on one link")
    );
}

// ---------------------------------------------------------------------
// GangPlacement
// ---------------------------------------------------------------------

/// Two roles: `ps` (ranks 0–1) on node 0 and `worker` (ranks 2–7) on
/// nodes 0, 1 and 2, sharing node 0's NVLink domain and link L0–S0.
fn two_role_placement(m: &Mini) -> GangPlacement {
    let worker = Candidate::new(
        &m.topology,
        "worker",
        m.pods[0],
        slots("worker", 2, &[2, 3, 4, 5, 8, 9]),
        vec![hold(m.fabric[0], 300), hold(m.fabric[1], 200)],
        gpus([10]),
        ScoreBreakdown::new(),
    )
    .unwrap();
    let ps = Candidate::new(
        &m.topology,
        "ps",
        m.node[0],
        slots("ps", 0, &[1, 0]),
        vec![hold(m.fabric[0], 40)],
        gpus([6]),
        ScoreBreakdown::new(),
    )
    .unwrap();
    GangPlacement {
        workload: workload_id("train"),
        // Deliberately not in role order.
        candidates: vec![worker, ps],
    }
}

#[test]
fn gang_placement_merges_into_one_allocation() {
    let m = mini();
    let allocation = two_role_placement(&m)
        .into_allocation(alloc_id("train-1"), Attempt::new(3), Epoch::new(9))
        .unwrap();

    assert_eq!(allocation.id(), &alloc_id("train-1"));
    assert_eq!(allocation.workload(), &workload_id("train"));
    assert_eq!(allocation.attempt(), Attempt::new(3));
    assert_eq!(allocation.epoch(), Epoch::new(9));
    assert_eq!(allocation.state(), AllocationState::Committed);
    assert_eq!(allocation.isolation(), None);

    // Ranks 0..8 in order, each with its role, GPU and NIC.
    let ranks: Vec<(u32, &str, u32, Option<NicId>)> = allocation
        .ranks()
        .iter()
        .map(|r| (r.rank, r.role.as_str(), r.gpu.get(), r.nic))
        .collect();
    let nic = |n| Some(NicId::new(n));
    assert_eq!(
        ranks,
        [
            (0, "ps", 1, nic(0)),
            (1, "ps", 0, nic(0)),
            (2, "worker", 2, nic(1)),
            (3, "worker", 3, nic(1)),
            (4, "worker", 4, nic(2)),
            (5, "worker", 5, nic(2)),
            (6, "worker", 8, nic(4)),
            (7, "worker", 9, nic(4)),
        ]
    );
    // Node 0's NVLink domain is touched by both roles: one partition.
    assert_eq!(
        allocation.partitions(),
        [
            claim(m.nvl[0], &[0, 1, 2, 3]),
            claim(m.nvl[1], &[4, 5]),
            claim(m.nvl[2], &[8, 9]),
        ]
    );
    // L0–S0 is used by both roles: 300 + 40.
    assert_eq!(
        allocation.bandwidth(),
        [hold(m.fabric[0], 340), hold(m.fabric[1], 200)]
    );
    assert_eq!(allocation.spares(), gpus([6, 10]));
    assert_eq!(allocation.gpus(), gpus([0, 1, 2, 3, 4, 5, 6, 8, 9, 10]));
}

#[test]
fn the_allocation_can_be_committed_to_a_snapshot() {
    // The merged allocation is one the indexes accept.
    let m = mini();
    let allocation = two_role_placement(&m)
        .into_allocation(alloc_id("train-1"), Attempt::ZERO, Epoch::ZERO)
        .unwrap();
    let snapshot = snapshot_with(&m.topology, vec![], vec![allocation], vec![]);
    assert!(snapshot.check().is_empty());
    assert_eq!(snapshot.free(m.site, &H100), 16 - 10);
    assert_eq!(snapshot.headroom(m.fabric[0]), 400_000 * 9 / 10 - 340);
}

#[test]
fn gang_placement_refuses_inconsistent_candidates() {
    let m = mini();
    let place = |candidates| GangPlacement {
        workload: workload_id("train"),
        candidates,
    };
    let go = |p: GangPlacement| p.into_allocation(alloc_id("a"), Attempt::ZERO, Epoch::ZERO);

    assert!(matches!(
        go(place(vec![])),
        Err(PlacementError::InvalidRequest(m)) if m.contains("no candidates")
    ));

    let ps = || candidate(&m, "ps", m.site, slots("ps", 0, &[0, 1]));
    assert!(matches!(
        go(place(vec![ps(), ps()])),
        Err(PlacementError::InvalidRequest(m)) if m.contains("two candidates for role ps")
    ));

    // The worker's ranks should start at 2: a gap at rank 2.
    let late = candidate(&m, "worker", m.site, slots("worker", 3, &[4, 5]));
    assert!(matches!(
        go(place(vec![ps(), late])),
        Err(PlacementError::Model(ModelError::Inconsistent { reason })) if reason.contains("rank 2")
    ));

    // Both roles on GPU 1.
    let clash = candidate(&m, "worker", m.site, slots("worker", 2, &[1, 2]));
    assert_eq!(
        go(place(vec![ps(), clash])).unwrap_err(),
        PlacementError::Model(ModelError::DuplicateEntry {
            kind: "GpuId",
            value: "1".into()
        })
    );

    // One role's spare is another role's rank GPU.
    let spare_clash = Candidate::new(
        &m.topology,
        "worker",
        m.site,
        slots("worker", 2, &[4]),
        vec![],
        gpus([0]),
        ScoreBreakdown::new(),
    )
    .unwrap();
    assert!(matches!(
        go(place(vec![ps(), spare_clash])),
        Err(PlacementError::Model(ModelError::DuplicateEntry {
            kind: "GpuId",
            ..
        }))
    ));

    // Bandwidth that only overflows once the roles are added up.
    let heavy = |role: &str, first, gpu_id| {
        Candidate::new(
            &m.topology,
            role,
            m.site,
            slots(role, first, &[gpu_id]),
            vec![hold(m.fabric[0], u64::MAX / 2 + 1)],
            vec![],
            ScoreBreakdown::new(),
        )
        .unwrap()
    };
    assert_eq!(
        go(place(vec![heavy("a", 0, 0), heavy("b", 1, 1)])).unwrap_err(),
        PlacementError::Overflow("bandwidth on one link")
    );
}

#[test]
fn outcomes_are_placed_or_pending() {
    let m = mini();
    let placed = PlacementOutcome::Placed(two_role_placement(&m));
    assert!(placed.is_placed());

    let mut trail = ReasonTrail::new();
    trail.push(Reason::new(ReasonCode::InsufficientCapacity));
    let pending = PlacementOutcome::Pending(trail);
    assert!(!pending.is_placed());

    let json = serde_json::to_value(&pending).unwrap();
    assert_eq!(json["pending"][0]["code"], "INSUFFICIENT_CAPACITY");
    let json = serde_json::to_value(&placed).unwrap();
    assert_eq!(json["placed"]["workload"], "train");
    assert_eq!(json["placed"]["candidates"][0]["role"], "worker");
}

// ---------------------------------------------------------------------
// Overlay
// ---------------------------------------------------------------------

#[test]
fn overlay_model_table_matches_the_capacity_index() {
    let m = mini();
    let overlay = Overlay::new(&m.topology);
    let capacity = CapacityIndex::new(&m.topology, &HealthView::new(&m.topology));
    assert_eq!(overlay.models(), capacity.models());
    for model in [H100, B200, GpuModel::Gb200] {
        assert_eq!(
            overlay.model_index(&model),
            capacity.model_index(&model),
            "{model}"
        );
    }
    assert_eq!(overlay.model_index(&GpuModel::Gb200), None);
}

#[test]
fn overlay_starts_empty() {
    let m = mini();
    let overlay = Overlay::new(&m.topology);
    assert!((0..20).all(|g| !overlay.is_taken(gpu(g))));
    assert!(overlay.taken().is_empty());
    for domain in m.topology.domains() {
        assert_eq!(overlay.taken_in(domain.id(), &H100), 0);
        assert_eq!(overlay.taken_in(domain.id(), &B200), 0);
    }
    assert!(m.fabric.iter().all(|&link| overlay.extra_mbps(link) == 0));
}

#[test]
fn taking_a_gpu_counts_it_at_every_level() {
    let m = mini();
    let mut overlay = Overlay::new(&m.topology);
    let h100 = overlay.model_index(&H100).unwrap();
    let b200 = overlay.model_index(&B200).unwrap();

    // GPU 6: node 1, second PCIe switch, under rg0 and pod0.
    assert!(overlay.take(&m.topology, gpu(6), h100));
    assert!(overlay.is_taken(gpu(6)));
    assert!(!overlay.is_taken(gpu(7)));
    for (domain, expected) in [
        (m.pcie[1][1], 1),
        (m.pcie[1][0], 0),
        (m.node[1], 1),
        (m.nvl[1], 1),
        (m.node[0], 0),
        (m.leaves[0], 1),
        (m.leaves[1], 0),
        (m.pods[0], 1),
        (m.pods[1], 0),
        (m.site, 1),
    ] {
        assert_eq!(overlay.taken_in(domain, &H100), expected, "{domain}");
        assert_eq!(overlay.taken_in_idx(domain, h100), expected, "{domain}");
        assert_eq!(overlay.taken_in(domain, &B200), 0, "{domain}");
    }

    // More H100s and a B200 (GPU 13, node 3).
    for g in [0, 1, 7, 8] {
        assert!(overlay.take(&m.topology, gpu(g), h100));
    }
    assert!(overlay.take(&m.topology, gpu(13), b200));
    assert_eq!(overlay.taken_in(m.node[0], &H100), 2);
    assert_eq!(overlay.taken_in(m.node[1], &H100), 2);
    assert_eq!(overlay.taken_in(m.pcie[1][1], &H100), 2);
    assert_eq!(overlay.taken_in(m.leaves[0], &H100), 4);
    assert_eq!(overlay.taken_in(m.pods[0], &H100), 5);
    assert_eq!(overlay.taken_in(m.site, &H100), 5);
    assert_eq!(overlay.taken_in(m.site, &B200), 1);
    assert_eq!(overlay.taken_in(m.node[3], &B200), 1);
    assert_eq!(overlay.taken_in(m.node[3], &H100), 0);
    assert_eq!(overlay.taken_in(m.pods[1], &B200), 1);
    // A model the cluster does not have.
    assert_eq!(overlay.taken_in(m.site, &GpuModel::Gb200), 0);
    assert_eq!(overlay.taken(), gpus([6, 0, 1, 7, 8, 13]));
}

#[test]
fn taking_a_taken_gpu_changes_nothing() {
    let m = mini();
    let mut overlay = Overlay::new(&m.topology);
    let h100 = overlay.model_index(&H100).unwrap();
    assert!(overlay.take(&m.topology, gpu(2), h100));
    assert!(!overlay.take(&m.topology, gpu(2), h100));
    assert_eq!(overlay.taken_in(m.site, &H100), 1);
    assert_eq!(overlay.taken(), gpus([2]));
}

#[test]
fn overlay_counts_match_a_recount_for_every_domain() {
    // Take a scattered set and compare every counter with a count made
    // the slow way, from the topology's own subtree lists.
    let m = mini();
    let mut overlay = Overlay::new(&m.topology);
    let taken: Vec<u32> = (0..20).filter(|g| g % 3 != 1).collect();
    for &g in &taken {
        let model = m.topology.gpu(gpu(g)).unwrap().spec.model().clone();
        let index = overlay.model_index(&model).unwrap();
        overlay.take(&m.topology, gpu(g), index);
    }
    for domain in m.topology.domains() {
        for model in [H100, B200] {
            let slow = m
                .topology
                .gpus_in(domain.id())
                .iter()
                .filter(|g| taken.contains(&g.get()))
                .filter(|&&g| m.topology.gpu(g).unwrap().spec.model() == &model)
                .count() as u32;
            assert_eq!(
                overlay.taken_in(domain.id(), &model),
                slow,
                "{} {model}",
                domain.name()
            );
        }
    }
}

#[test]
fn overlay_bandwidth_adds_up_per_link() {
    let m = mini();
    let mut overlay = Overlay::new(&m.topology);
    overlay.add_bandwidth(&[hold(m.fabric[0], 100), hold(m.fabric[2], 7)]);
    overlay.add_bandwidth(&[hold(m.fabric[0], 50)]);
    overlay.add_bandwidth(&[]);
    assert_eq!(overlay.extra_mbps(m.fabric[0]), 150);
    assert_eq!(overlay.extra_mbps(m.fabric[1]), 0);
    assert_eq!(overlay.extra_mbps(m.fabric[2]), 7);
    // Saturates rather than wrapping.
    overlay.add_bandwidth(&[hold(m.fabric[2], u64::MAX)]);
    assert_eq!(overlay.extra_mbps(m.fabric[2]), u64::MAX);
}

#[test]
fn reset_empties_the_overlay_for_reuse() {
    let m = mini();
    let mut overlay = Overlay::new(&m.topology);
    let h100 = overlay.model_index(&H100).unwrap();
    for round in 0..3 {
        for g in [0, 5, 9, 17] {
            assert!(overlay.take(&m.topology, gpu(g), h100), "round {round}");
        }
        overlay.add_bandwidth(&[hold(m.fabric[4], 10)]);
        assert_eq!(overlay.taken_in(m.site, &H100), 4);
        assert_eq!(overlay.extra_mbps(m.fabric[4]), 10);

        overlay.reset();
        assert!((0..20).all(|g| !overlay.is_taken(gpu(g))));
        assert!(overlay.taken().is_empty());
        for domain in m.topology.domains() {
            assert_eq!(overlay.taken_in(domain.id(), &H100), 0);
        }
        assert!(m.fabric.iter().all(|&link| overlay.extra_mbps(link) == 0));
    }
    // Resetting an empty overlay is fine.
    overlay.reset();
}

#[test]
fn effective_free_subtracts_reservations_and_the_overlay() {
    let m = mini();
    // GPUs 0 and 1 run someone else's job; GPU 4 is quarantined; another
    // workload reserves 3 GPUs in rg0 and we reserve 2 on node 2.
    let snapshot = snapshot_with(
        &m.topology,
        vec![common::record(
            ComponentRef::Gpu(gpu(4)),
            HealthState::Quarantined,
        )],
        vec![running("other", &gpus([0, 1]), &[])],
        vec![
            reservation("r-theirs", "theirs", &[(m.leaves[0], 3)]),
            reservation("r-mine", "mine", &[(m.node[2], 2)]),
        ],
    );
    let mine = workload_id("mine");
    let mut overlay = Overlay::new(&m.topology);
    let h100 = overlay.model_index(&H100).unwrap();

    // rg0: 8 H100s − 2 held − 1 excluded = 5 free, − 3 reserved by others.
    assert_eq!(snapshot.free(m.leaves[0], &H100), 5);
    assert_eq!(
        overlay.effective_free(&snapshot, m.leaves[0], &H100, &mine),
        2
    );
    // Node 2: our own reservation does not count against us.
    assert_eq!(
        overlay.effective_free(&snapshot, m.node[2], &H100, &mine),
        4
    );
    assert_eq!(
        overlay.effective_free(&snapshot, m.node[2], &H100, &workload_id("theirs")),
        2
    );
    // Site: 16 − 2 − 1 = 13 free, − 3 reserved by others.
    assert_eq!(overlay.effective_free(&snapshot, m.site, &H100, &mine), 10);

    // Take one GPU in rg0 and two on node 2.
    for g in [2, 8, 9] {
        overlay.take(&m.topology, gpu(g), h100);
    }
    assert_eq!(
        overlay.effective_free(&snapshot, m.leaves[0], &H100, &mine),
        1
    );
    assert_eq!(
        overlay.effective_free(&snapshot, m.node[2], &H100, &mine),
        2
    );
    assert_eq!(overlay.effective_free(&snapshot, m.site, &H100, &mine), 7);
    // Other models and untouched domains are unaffected by the overlay.
    // (A reservation claim names no model, so the index counts the other
    // workload's 3 GPUs against the B200s at the site too: 4 − 3.)
    assert_eq!(overlay.effective_free(&snapshot, m.site, &B200, &mine), 1);
    assert_eq!(
        overlay.effective_free(&snapshot, m.node[3], &B200, &mine),
        4
    );
    assert_eq!(
        overlay.effective_free(&snapshot, m.node[4], &H100, &mine),
        4
    );

    // Saturates at zero: take the rest of rg0's free GPUs and more.
    for g in [3, 5, 6, 7] {
        overlay.take(&m.topology, gpu(g), h100);
    }
    assert_eq!(
        overlay.effective_free(&snapshot, m.leaves[0], &H100, &mine),
        0
    );

    overlay.reset();
    assert_eq!(
        overlay.effective_free(&snapshot, m.leaves[0], &H100, &mine),
        2
    );
}

#[test]
fn effective_free_on_an_empty_cluster_is_everything() {
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    let job = workload_id("job");
    assert_eq!(overlay.effective_free(&snapshot, m.site, &H100, &job), 16);
    assert_eq!(overlay.effective_free(&snapshot, m.site, &B200, &job), 4);
    assert_eq!(
        overlay.effective_free(&snapshot, m.site, &GpuModel::Gb200, &job),
        0
    );
}

#[test]
#[should_panic(expected = "ID 20 does not belong to this topology")]
fn overlay_rejects_a_foreign_gpu() {
    let m = mini();
    let _ = Overlay::new(&m.topology).is_taken(gpu(20));
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn overlay_rejects_a_foreign_link() {
    let m = mini();
    Overlay::new(&m.topology).add_bandwidth(&[hold(LinkId::new(999), 1)]);
}

#[test]
#[should_panic(expected = "model index 2 is out of range")]
fn overlay_rejects_a_foreign_model_index() {
    let m = mini();
    Overlay::new(&m.topology).take(&m.topology, gpu(0), 2);
}

#[test]
#[should_panic(expected = "different topology")]
fn overlay_rejects_another_topology() {
    let m = mini();
    let other = topsched_topology::generators::hgx_superpod::generate(&Default::default()).unwrap();
    Overlay::new(&m.topology).take(&other, gpu(0), 0);
}
