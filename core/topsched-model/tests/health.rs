//! Integration and property tests for `health`.

use proptest::prelude::*;
use serde_json::json;

use topsched_model::error::ModelError;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability, RiskScore};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, SwitchId, Timestamp};

#[test]
fn placeability_mapping_for_every_state() {
    let table = [
        (HealthState::Healthy, Placeability::Placeable),
        (HealthState::Suspect, Placeability::Avoid),
        (HealthState::Degraded, Placeability::Avoid),
        (HealthState::Quarantined, Placeability::Excluded),
        (HealthState::InRepair, Placeability::Excluded),
        (HealthState::BurnIn, Placeability::Excluded),
    ];
    assert_eq!(
        table.map(|(s, _)| s),
        HealthState::ALL,
        "table must list every state once"
    );
    for (state, expected) in table {
        assert_eq!(state.placeability(), expected, "{state:?}");
    }
    // Exactly one state is freely placeable.
    let placeable: Vec<_> = HealthState::ALL
        .into_iter()
        .filter(|s| s.placeability() == Placeability::Placeable)
        .collect();
    assert_eq!(placeable, [HealthState::Healthy]);
}

#[test]
fn placeability_of_a_group_is_its_worst_member() {
    let group = [
        HealthState::Healthy,
        HealthState::Degraded,
        HealthState::Healthy,
    ];
    assert_eq!(
        group.map(HealthState::placeability).into_iter().max(),
        Some(Placeability::Avoid)
    );
    let group = [HealthState::Suspect, HealthState::BurnIn];
    assert_eq!(
        group.map(HealthState::placeability).into_iter().max(),
        Some(Placeability::Excluded)
    );
}

#[test]
fn health_state_wire_names() {
    let names = [
        "healthy",
        "suspect",
        "degraded",
        "quarantined",
        "in-repair",
        "burn-in",
    ];
    for (state, name) in HealthState::ALL.into_iter().zip(names) {
        assert_eq!(serde_json::to_value(state).unwrap(), json!(name));
        assert_eq!(
            serde_json::from_value::<HealthState>(json!(name)).unwrap(),
            state
        );
    }
    assert!(serde_json::from_value::<HealthState>(json!("Healthy")).is_err());
    assert!(serde_json::from_value::<HealthState>(json!("in_repair")).is_err());
}

#[test]
fn component_refs_sort_by_kind_then_id() {
    let mut refs = vec![
        ComponentRef::Domain(DomainId::new(0)),
        ComponentRef::Gpu(GpuId::new(9)),
        ComponentRef::Nic(NicId::new(0)),
        ComponentRef::Gpu(GpuId::new(1)),
        ComponentRef::Plane(PlaneId::new(0)),
        ComponentRef::Switch(SwitchId::new(0)),
        ComponentRef::Link(LinkId::new(0)),
        ComponentRef::Node(NodeId::new(0)),
    ];
    refs.sort();
    assert_eq!(
        refs,
        [
            ComponentRef::Gpu(GpuId::new(1)),
            ComponentRef::Gpu(GpuId::new(9)),
            ComponentRef::Nic(NicId::new(0)),
            ComponentRef::Node(NodeId::new(0)),
            ComponentRef::Link(LinkId::new(0)),
            ComponentRef::Switch(SwitchId::new(0)),
            ComponentRef::Plane(PlaneId::new(0)),
            ComponentRef::Domain(DomainId::new(0)),
        ]
    );
}

#[test]
fn risk_score_deserialization_boundary() {
    assert_eq!(
        serde_json::from_value::<RiskScore>(json!(0)).unwrap(),
        RiskScore::MIN
    );
    assert_eq!(
        serde_json::from_value::<RiskScore>(json!(1000)).unwrap(),
        RiskScore::MAX
    );
    for bad in [
        json!(1001),
        json!(65535),
        json!(65536),
        json!(-1),
        json!(1.5),
        json!("5"),
    ] {
        assert!(
            serde_json::from_value::<RiskScore>(bad.clone()).is_err(),
            "accepted {bad}"
        );
    }
}

#[test]
fn record_round_trip_and_normalization_on_deserialize() {
    let wire = json!({
        "component": {"nic": 4},
        "state": "degraded",
        "risk": 650,
        "reasons": ["link-flap", "crc-errors", "link-flap"],
        "since": 1_765_152_000_000_u64,
    });
    let record: HealthRecord = serde_json::from_value(wire).unwrap();
    assert_eq!(record.component(), ComponentRef::Nic(NicId::new(4)));
    assert_eq!(record.reasons(), ["crc-errors", "link-flap"]);
    assert_eq!(record.since(), Timestamp::from_millis(1_765_152_000_000));

    let back = serde_json::to_value(&record).unwrap();
    assert_eq!(back["reasons"], json!(["crc-errors", "link-flap"]));
    assert_eq!(
        serde_json::from_value::<HealthRecord>(back).unwrap(),
        record
    );
}

#[test]
fn record_rejects_out_of_range_risk() {
    let wire = json!({
        "component": {"gpu": 0}, "state": "healthy", "risk": 1001, "reasons": [], "since": 0,
    });
    let err = serde_json::from_value::<HealthRecord>(wire).unwrap_err();
    assert!(err.to_string().contains("risk"), "{err}");
}

fn any_state() -> impl Strategy<Value = HealthState> {
    prop::sample::select(HealthState::ALL.to_vec())
}

fn any_component() -> impl Strategy<Value = ComponentRef> {
    prop_oneof![
        any::<u32>().prop_map(|n| ComponentRef::Gpu(GpuId::new(n))),
        any::<u32>().prop_map(|n| ComponentRef::Nic(NicId::new(n))),
        any::<u32>().prop_map(|n| ComponentRef::Node(NodeId::new(n))),
        any::<u32>().prop_map(|n| ComponentRef::Link(LinkId::new(n))),
        any::<u32>().prop_map(|n| ComponentRef::Switch(SwitchId::new(n))),
        any::<u32>().prop_map(|n| ComponentRef::Plane(PlaneId::new(n))),
        any::<u32>().prop_map(|n| ComponentRef::Domain(DomainId::new(n))),
    ]
}

proptest! {
    #[test]
    fn risk_score_accepts_exactly_0_to_1000(v in any::<u16>()) {
        match RiskScore::new(v) {
            Ok(score) => {
                prop_assert!(v <= 1000);
                prop_assert_eq!(score.get(), v);
                prop_assert_eq!(serde_json::from_value::<RiskScore>(json!(v)).unwrap(), score);
            }
            Err(err) => {
                prop_assert!(v > 1000);
                let is_risk_error = matches!(err, ModelError::InvalidQuantity { field: "risk", .. });
                prop_assert!(is_risk_error);
                prop_assert!(serde_json::from_value::<RiskScore>(json!(v)).is_err());
            }
        }
    }

    #[test]
    fn record_reasons_are_sorted_unique_and_lose_nothing(
        reasons in prop::collection::vec("[a-c]{0,3}", 0..12),
    ) {
        let record = HealthRecord::new(
            ComponentRef::Gpu(GpuId::new(0)),
            HealthState::Suspect,
            RiskScore::MIN,
            reasons.clone(),
            Timestamp::UNIX_EPOCH,
        );
        let out = record.reasons();
        prop_assert!(out.windows(2).all(|w| w[0] < w[1]), "not strictly sorted: {:?}", out);
        let expected: std::collections::BTreeSet<_> = reasons.iter().cloned().collect();
        prop_assert_eq!(out.to_vec(), expected.into_iter().collect::<Vec<_>>());
    }

    #[test]
    fn record_round_trips_through_json(
        component in any_component(),
        state in any_state(),
        risk in 0u16..=1000,
        reasons in prop::collection::vec("[a-z0-9-]{1,8}", 0..6),
        since in any::<u64>(),
    ) {
        let record = HealthRecord::new(
            component, state, RiskScore::new(risk).unwrap(), reasons, Timestamp::from_millis(since),
        );
        let text = serde_json::to_string(&record).unwrap();
        prop_assert_eq!(serde_json::from_str::<HealthRecord>(&text).unwrap(), record);
    }

    #[test]
    fn component_ref_round_trips_and_sorts_like_kind_then_id(
        a in any_component(), b in any_component(),
    ) {
        let back: ComponentRef = serde_json::from_value(serde_json::to_value(a).unwrap()).unwrap();
        prop_assert_eq!(back, a);
        // Display is "kind/id"; ordering must agree with (kind index, id).
        let key = |c: ComponentRef| {
            let s = c.to_string();
            let (kind, id) = s.split_once('/').unwrap();
            let rank = ["gpu", "nic", "node", "link", "switch", "plane", "domain"]
                .iter().position(|k| *k == kind).unwrap();
            (rank, id.parse::<u32>().unwrap())
        };
        prop_assert_eq!(a.cmp(&b), key(a).cmp(&key(b)));
    }
}
