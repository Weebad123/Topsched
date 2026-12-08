//! Integration and property tests for `allocation`.

use std::collections::BTreeSet;

use proptest::prelude::*;
use serde_json::json;

use topsched_model::allocation::{
    Allocation, AllocationState, BandwidthReservation, IsolationClaim, PartitionClaim,
    RankAssignment,
};
use topsched_model::error::{ModelError, Result};
use topsched_model::ids::{Attempt, DomainId, Epoch, GpuId, LinkId, NicId};

use AllocationState::*;

/// The legal moves, written out independently of the crate.
const LEGAL: [(AllocationState, AllocationState); 8] = [
    (Committed, FabricReady),
    (Committed, RolledBack),
    (FabricReady, Bound),
    (FabricReady, RolledBack),
    (Bound, Running),
    (Bound, RolledBack),
    (Running, Releasing),
    (Releasing, Released),
];

fn rank(rank: u32, gpu: u32) -> RankAssignment {
    RankAssignment {
        rank,
        role: "worker".into(),
        gpu: GpuId::new(gpu),
        nic: Some(NicId::new(gpu / 4)),
    }
}

fn gpus(ids: &[u32]) -> Vec<GpuId> {
    ids.iter().copied().map(GpuId::new).collect()
}

fn partition(domain: u32, ids: &[u32]) -> PartitionClaim {
    PartitionClaim::new(DomainId::new(domain), gpus(ids)).unwrap()
}

fn bandwidth(link: u32, mbps: u64) -> BandwidthReservation {
    BandwidthReservation::new(LinkId::new(link), mbps).unwrap()
}

fn build(
    ranks: Vec<RankAssignment>,
    partitions: Vec<PartitionClaim>,
    bandwidth: Vec<BandwidthReservation>,
    spares: &[u32],
) -> Result<Allocation> {
    Allocation::new(
        "alloc-1".parse().unwrap(),
        "train-llm".parse().unwrap(),
        Attempt::new(2),
        Epoch::new(7),
        ranks,
        partitions,
        Some(IsolationClaim::IbPartition { pkey: 0x8001 }),
        bandwidth,
        gpus(spares),
        Committed,
    )
}

fn reference() -> Allocation {
    build(
        vec![rank(0, 0), rank(1, 1), rank(2, 8), rank(3, 9)],
        vec![partition(4, &[0, 1]), partition(5, &[8, 9])],
        vec![bandwidth(0, 100_000), bandwidth(2, 100_000)],
        &[12],
    )
    .unwrap()
}

fn reference_wire() -> serde_json::Value {
    let r = |rank: u32, gpu: u32, nic: u32| json!({"rank": rank, "role": "worker", "gpu": gpu, "nic": nic});
    json!({
        "id": "alloc-1",
        "workload": "train-llm",
        "attempt": 2,
        "epoch": 7,
        "ranks": [r(0, 0, 0), r(1, 1, 0), r(2, 8, 2), r(3, 9, 2)],
        "partitions": [
            {"nvlink_domain": 4, "gpus": [0, 1]},
            {"nvlink_domain": 5, "gpus": [8, 9]},
        ],
        "isolation": {"ib-partition": {"pkey": 32_769}},
        "bandwidth": [{"link": 0, "mbps": 100_000}, {"link": 2, "mbps": 100_000}],
        "spares": [12],
        "state": "committed",
    })
}

// ---------------------------------------------------------------------------
// State machine
// ---------------------------------------------------------------------------

#[test]
fn every_pair_of_states_is_legal_or_not_as_specified() {
    let mut legal = 0;
    for from in AllocationState::ALL {
        for to in AllocationState::ALL {
            let expected = LEGAL.contains(&(from, to));
            legal += usize::from(expected);
            assert_eq!(from.can_transition_to(to), expected, "{from} -> {to}");
            assert_eq!(
                from.transition(to).ok(),
                expected.then_some(to),
                "{from} -> {to}"
            );
            if !expected {
                assert_eq!(
                    from.transition(to).unwrap_err(),
                    ModelError::InvalidTransition {
                        from: from.to_string(),
                        to: to.to_string()
                    }
                );
            }
        }
    }
    assert_eq!(legal, 8, "8 of the 49 pairs are legal");
}

#[test]
fn the_happy_path_runs_start_to_finish() {
    let mut a = reference();
    for next in [FabricReady, Bound, Running, Releasing, Released] {
        assert!(!a.state().is_terminal());
        a.transition_to(next).unwrap();
        assert_eq!(a.state(), next);
    }
    assert!(a.state().is_terminal());
    for next in AllocationState::ALL {
        assert!(a.transition_to(next).is_err(), "released -> {next}");
    }
}

#[test]
fn rollback_is_possible_only_before_running() {
    for (steps, can_roll_back) in [
        (&[][..], true),
        (&[FabricReady][..], true),
        (&[FabricReady, Bound][..], true),
        (&[FabricReady, Bound, Running][..], false),
        (&[FabricReady, Bound, Running, Releasing][..], false),
    ] {
        let mut a = reference();
        for &step in steps {
            a.transition_to(step).unwrap();
        }
        let before = a.state();
        assert_eq!(
            a.transition_to(RolledBack).is_ok(),
            can_roll_back,
            "from {before}"
        );
        assert_eq!(a.state(), if can_roll_back { RolledBack } else { before });
    }
}

#[test]
fn state_wire_names_match_display() {
    let names = [
        "committed",
        "fabric-ready",
        "bound",
        "running",
        "releasing",
        "released",
        "rolled-back",
    ];
    for (state, name) in AllocationState::ALL.into_iter().zip(names) {
        assert_eq!(serde_json::to_value(state).unwrap(), json!(name));
        assert_eq!(state.to_string(), name);
        assert_eq!(state.as_str(), name);
        assert_eq!(
            serde_json::from_value::<AllocationState>(json!(name)).unwrap(),
            state
        );
    }
}

// ---------------------------------------------------------------------------
// Construction and wire format
// ---------------------------------------------------------------------------

#[test]
fn reference_allocation_reads_back_what_was_put_in() {
    let a = reference();
    assert_eq!(a.id().as_str(), "alloc-1");
    assert_eq!(a.workload().as_str(), "train-llm");
    assert_eq!((a.attempt(), a.epoch()), (Attempt::new(2), Epoch::new(7)));
    assert_eq!(a.rank_gpus(), gpus(&[0, 1, 8, 9]));
    assert_eq!(a.gpus(), gpus(&[0, 1, 8, 9, 12]));
    assert_eq!(a.spares(), gpus(&[12]));
    assert_eq!(
        a.isolation(),
        Some(IsolationClaim::IbPartition { pkey: 0x8001 })
    );
    assert_eq!(a.partitions().len(), 2);
    assert_eq!(a.bandwidth()[1].link(), LinkId::new(2));
    assert_eq!(a.bandwidth()[1].mbps(), 100_000);
    assert_eq!(a.state(), Committed);
}

#[test]
fn round_trip() {
    assert_eq!(serde_json::to_value(reference()).unwrap(), reference_wire());
    assert_eq!(
        serde_json::from_value::<Allocation>(reference_wire()).unwrap(),
        reference()
    );
}

#[test]
fn a_stored_state_is_restored() {
    let mut doc = reference_wire();
    doc["state"] = json!("running");
    let mut a: Allocation = serde_json::from_value(doc).unwrap();
    assert_eq!(a.state(), Running);
    assert!(a.transition_to(RolledBack).is_err());
    a.transition_to(Releasing).unwrap();
}

#[test]
fn input_order_does_not_matter() {
    let shuffled = build(
        vec![rank(3, 9), rank(1, 1), rank(0, 0), rank(2, 8)],
        vec![partition(5, &[9, 8]), partition(4, &[1, 0])],
        vec![bandwidth(2, 100_000), bandwidth(0, 100_000)],
        &[12],
    )
    .unwrap();
    assert_eq!(shuffled, reference());
    assert_eq!(serde_json::to_value(&shuffled).unwrap(), reference_wire());
}

#[test]
fn optional_sections_default_on_the_wire() {
    let a: Allocation = serde_json::from_value(json!({
        "id": "a", "workload": "w", "attempt": 0, "epoch": 0,
        "ranks": [{"rank": 0, "role": "job", "gpu": 3}],
        "state": "committed",
    }))
    .unwrap();
    assert!(a.partitions().is_empty() && a.bandwidth().is_empty() && a.spares().is_empty());
    assert_eq!(a.isolation(), None);
    assert_eq!(a.ranks()[0].nic, None);
    assert_eq!(a.gpus(), gpus(&[3]));
}

#[test]
fn isolation_claim_wire_format() {
    let ib = IsolationClaim::IbPartition { pkey: u16::MAX };
    assert_eq!(
        serde_json::to_value(ib).unwrap(),
        json!({"ib-partition": {"pkey": 65_535}})
    );
    let net = IsolationClaim::TenantNetwork { vni: 5_001 };
    let wire = json!({"tenant-network": {"vni": 5_001}});
    assert_eq!(serde_json::to_value(net).unwrap(), wire);
    assert_eq!(serde_json::from_value::<IsolationClaim>(wire).unwrap(), net);
    assert!(
        serde_json::from_value::<IsolationClaim>(json!({"ib-partition": {"pkey": 65_536}}))
            .is_err()
    );
}

#[test]
fn deserialization_enforces_every_rule() {
    let cases: Vec<(&str, &str, serde_json::Value)> = vec![
        ("no ranks", "/ranks", json!([])),
        ("duplicate rank", "/ranks/1/rank", json!(0)),
        ("rank gap", "/ranks/3/rank", json!(4)),
        ("ranks not from zero", "/ranks/0/rank", json!(4)),
        ("gpu used by two ranks", "/ranks/1/gpu", json!(0)),
        ("spare listed twice", "/spares", json!([12, 12])),
        ("spare is a rank gpu", "/spares", json!([12, 9])),
        (
            "partition gpu without a rank",
            "/partitions/0/gpus",
            json!([0, 2]),
        ),
        (
            "partition claims a spare",
            "/partitions/0/gpus",
            json!([0, 12]),
        ),
        (
            "gpu in two partitions",
            "/partitions/1/gpus",
            json!([1, 8, 9]),
        ),
        ("empty partition", "/partitions/0/gpus", json!([])),
        (
            "partition repeats a gpu",
            "/partitions/0/gpus",
            json!([0, 0]),
        ),
        ("zero bandwidth", "/bandwidth/0/mbps", json!(0)),
        ("two reservations on a link", "/bandwidth/1/link", json!(0)),
        ("unknown state", "/state", json!("paused")),
        ("bad id", "/id", json!("Alloc_1")),
        ("negative attempt", "/attempt", json!(-1)),
    ];
    for (what, pointer, value) in cases {
        let mut doc = reference_wire();
        *doc.pointer_mut(pointer)
            .unwrap_or_else(|| panic!("no {pointer}")) = value;
        assert!(
            serde_json::from_value::<Allocation>(doc).is_err(),
            "accepted: {what}"
        );
    }
    assert!(serde_json::from_value::<Allocation>(reference_wire()).is_ok());
}

#[test]
fn new_reports_the_right_error_for_each_check() {
    let ranks = || vec![rank(0, 0), rank(1, 1)];
    let dup = |kind, value: &str| ModelError::DuplicateEntry {
        kind,
        value: value.into(),
    };

    assert_eq!(
        build(vec![rank(0, 0), rank(0, 1)], vec![], vec![], &[]).unwrap_err(),
        dup("rank", "0")
    );
    assert!(matches!(
        build(vec![rank(0, 0), rank(2, 1)], vec![], vec![], &[]).unwrap_err(),
        ModelError::Inconsistent { .. }
    ));
    assert_eq!(
        build(vec![rank(0, 5), rank(1, 5)], vec![], vec![], &[]).unwrap_err(),
        dup("GpuId", "5")
    );
    assert_eq!(
        build(ranks(), vec![], vec![], &[7, 7]).unwrap_err(),
        dup("GpuId", "7")
    );
    assert_eq!(
        build(ranks(), vec![], vec![], &[1]).unwrap_err(),
        dup("GpuId", "1")
    );
    assert!(matches!(
        build(ranks(), vec![partition(4, &[0, 3])], vec![], &[]).unwrap_err(),
        ModelError::Inconsistent { .. }
    ));
    assert_eq!(
        build(ranks(), vec![], vec![bandwidth(1, 1), bandwidth(1, 2)], &[]).unwrap_err(),
        dup("LinkId", "1")
    );
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

fn any_state() -> impl Strategy<Value = AllocationState> {
    prop::sample::select(AllocationState::ALL.to_vec())
}

proptest! {
    #[test]
    fn transition_agrees_with_the_table(from in any_state(), to in any_state()) {
        let legal = LEGAL.contains(&(from, to));
        prop_assert_eq!(from.can_transition_to(to), legal);
        prop_assert_eq!(from.transition(to).is_ok(), legal);
    }

    #[test]
    fn any_walk_stays_on_legal_edges_and_ends_within_five_moves(
        requests in prop::collection::vec(any_state(), 0..40),
    ) {
        let mut a = reference();
        let mut moves = 0;
        for next in requests {
            let before = a.state();
            match a.transition_to(next) {
                Ok(()) => {
                    prop_assert!(LEGAL.contains(&(before, next)));
                    prop_assert_eq!(a.state(), next);
                    moves += 1;
                }
                Err(err) => {
                    prop_assert!(!LEGAL.contains(&(before, next)));
                    prop_assert_eq!(a.state(), before);
                    let is_transition = matches!(err, ModelError::InvalidTransition { .. });
                    prop_assert!(is_transition);
                }
            }
            // Nothing ever moves out of a terminal state or back to Committed.
            prop_assert!(!before.is_terminal() || a.state() == before);
            prop_assert!(a.state() != Committed || moves == 0);
        }
        prop_assert!(moves <= 5, "the longest path has five moves, took {}", moves);
    }

    #[test]
    fn new_succeeds_iff_every_rule_holds(
        ranks in prop::collection::vec((0u32..6, 0u32..8), 0..6),
        spares in prop::collection::vec(0u32..10, 0..3),
        parts in prop::collection::vec(prop::collection::btree_set(0u32..10, 1..4), 0..3),
    ) {
        let rank_numbers: Vec<u32> = ranks.iter().map(|&(r, _)| r).collect();
        let rank_gpus: Vec<u32> = ranks.iter().map(|&(_, g)| g).collect();
        let part_gpus: Vec<u32> = parts.iter().flatten().copied().collect();
        let unique = |v: &[u32]| v.iter().collect::<BTreeSet<_>>().len() == v.len();

        let mut sorted = rank_numbers.clone();
        sorted.sort_unstable();
        let ranks_are_0_to_n =
            !sorted.is_empty() && sorted.iter().copied().eq(0..sorted.len() as u32);
        let all_gpus: Vec<u32> = rank_gpus.iter().chain(&spares).copied().collect();
        let expected_ok = ranks_are_0_to_n
            && unique(&all_gpus)
            && unique(&part_gpus)
            && part_gpus.iter().all(|g| rank_gpus.contains(g));

        let result = build(
            ranks.iter().map(|&(r, g)| rank(r, g)).collect(),
            parts
                .iter()
                .enumerate()
                .map(|(i, set)| partition(i as u32, &set.iter().copied().collect::<Vec<_>>()))
                .collect(),
            vec![],
            &spares,
        );
        prop_assert_eq!(result.is_ok(), expected_ok, "{:?}", result.as_ref().err());

        if let Ok(a) = result {
            // Rank i sits at index i.
            prop_assert!(a.ranks().iter().enumerate().all(|(i, r)| r.rank == i as u32));
            prop_assert_eq!(a.rank_gpus().len(), ranks.len());
            // gpus() is the sorted union of rank GPUs and spares.
            let mut union = all_gpus.clone();
            union.sort_unstable();
            prop_assert_eq!(a.gpus(), gpus(&union));
            prop_assert!(a.spares().iter().all(|s| !a.rank_gpus().contains(s)));

            let text = serde_json::to_string(&a).unwrap();
            prop_assert_eq!(serde_json::from_str::<Allocation>(&text).unwrap(), a);
        }
    }

    #[test]
    fn any_input_order_builds_the_same_allocation(seed in any::<u64>()) {
        // A cheap deterministic shuffle driven by the seed.
        fn shuffle<T>(items: &mut [T], mut seed: u64) {
            for i in (1..items.len()).rev() {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                items.swap(i, (seed >> 33) as usize % (i + 1));
            }
        }
        let mut ranks = vec![rank(0, 0), rank(1, 1), rank(2, 8), rank(3, 9)];
        let mut partitions = vec![partition(4, &[0, 1]), partition(5, &[8, 9])];
        let mut bw = vec![bandwidth(0, 100_000), bandwidth(2, 100_000)];
        shuffle(&mut ranks, seed);
        shuffle(&mut partitions, seed ^ 1);
        shuffle(&mut bw, seed ^ 2);
        prop_assert_eq!(build(ranks, partitions, bw, &[12]).unwrap(), reference());
    }

    #[test]
    fn partition_claim_is_valid_iff_non_empty_and_unique(
        ids in prop::collection::vec(0u32..6, 0..6),
    ) {
        let unique = ids.iter().collect::<BTreeSet<_>>().len() == ids.len();
        let result = PartitionClaim::new(DomainId::new(0), gpus(&ids));
        prop_assert_eq!(result.is_ok(), !ids.is_empty() && unique);
        if let Ok(claim) = result {
            prop_assert!(claim.gpus().windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn bandwidth_is_valid_iff_positive(mbps in prop_oneof![Just(0u64), any::<u64>()]) {
        let result = BandwidthReservation::new(LinkId::new(0), mbps);
        prop_assert_eq!(result.is_ok(), mbps > 0);
        let wire = json!({"link": 0, "mbps": mbps});
        prop_assert_eq!(serde_json::from_value::<BandwidthReservation>(wire).is_ok(), mbps > 0);
    }
}
