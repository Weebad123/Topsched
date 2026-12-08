//! Integration and property tests for `constraints`.

use std::collections::BTreeSet;

use proptest::prelude::*;
use serde_json::json;

use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, PlacementBias, Preferences,
    SparePolicy,
};
use topsched_model::error::ModelError;
use topsched_model::gpu::{GpuModel, GpuSlice, GpuSpec, MigProfile};
use topsched_model::ids::{DomainId, PlaneId};
use topsched_model::topology::TopologyLevel;

fn by_id(id: u32) -> DomainSelector {
    DomainSelector::ById(DomainId::new(id))
}

fn mig() -> GpuSlice {
    GpuSlice::Mig(MigProfile::new("1g.10gb", 1, 9_728).unwrap())
}

#[test]
fn gpu_selector_wire_format() {
    let cases = [
        (
            GpuSelector::Model(GpuModel::H100Sxm),
            json!({"model": "h100-sxm"}),
        ),
        (
            GpuSelector::AnyOf([GpuModel::B200, GpuModel::other("l40s").unwrap()].into()),
            json!({"any-of": ["b200", {"other": "l40s"}]}),
        ),
        (
            GpuSelector::MinMemory { mib: 80_000 },
            json!({"min-memory": {"mib": 80_000}}),
        ),
    ];
    for (selector, wire) in cases {
        assert_eq!(serde_json::to_value(&selector).unwrap(), wire);
        assert_eq!(
            serde_json::from_value::<GpuSelector>(wire).unwrap(),
            selector
        );
    }
    for bad in [
        json!({"model": "a100"}),
        json!({"any-of": [{"other": "NOT VALID"}]}),
        json!({"min-memory": {"mib": -1}}),
        json!("model"),
    ] {
        assert!(
            serde_json::from_value::<GpuSelector>(bad.clone()).is_err(),
            "accepted {bad}"
        );
    }
}

#[test]
fn domain_selector_wire_format_and_order() {
    let label = DomainSelector::ByLabel {
        level: TopologyLevel::Leaf,
        key: "rack".into(),
        value: "r12".into(),
    };
    let wire = json!({"by-label": {"level": "leaf", "key": "rack", "value": "r12"}});
    assert_eq!(serde_json::to_value(&label).unwrap(), wire);
    assert_eq!(
        serde_json::from_value::<DomainSelector>(wire).unwrap(),
        label
    );
    assert_eq!(serde_json::to_value(by_id(7)).unwrap(), json!({"by-id": 7}));

    // IDs sort before labels; labels sort by level, widest first.
    let wider = DomainSelector::ByLabel {
        level: TopologyLevel::Site,
        key: "z".into(),
        value: "z".into(),
    };
    let mut selectors = vec![label.clone(), by_id(9), wider.clone(), by_id(1)];
    selectors.sort();
    assert_eq!(selectors, [by_id(1), by_id(9), wider, label]);
}

#[test]
fn constraints_round_trip() {
    let constraints = Constraints::new(
        GpuSelector::Model(GpuModel::Gb200),
        GpuSlice::Whole,
        vec![by_id(4), by_id(2)],
        vec![by_id(9)],
        Some(PlaneId::new(1)),
        IsolationLevel::ExclusiveNvlinkDomain,
        Some(TopologyLevel::Leaf),
        Some("24.04".into()),
    );
    let wire = json!({
        "gpu": {"model": "gb200"},
        "slice": "whole",
        "require_domains": [{"by-id": 2}, {"by-id": 4}],
        "forbid_domains": [{"by-id": 9}],
        "plane": 1,
        "isolation": "exclusive-nvlink-domain",
        "spread_across": "leaf",
        "min_firmware": "24.04",
    });
    assert_eq!(serde_json::to_value(&constraints).unwrap(), wire);
    assert_eq!(
        serde_json::from_value::<Constraints>(wire).unwrap(),
        constraints
    );
}

#[test]
fn constraints_need_only_a_gpu_selector_on_the_wire() {
    let parsed: Constraints =
        serde_json::from_value(json!({"gpu": {"min-memory": {"mib": 1}}})).unwrap();
    assert_eq!(
        parsed,
        Constraints::for_gpu(GpuSelector::MinMemory { mib: 1 })
    );
    assert!(serde_json::from_value::<Constraints>(json!({})).is_err());
}

#[test]
fn constraints_deserialization_sorts_and_validates() {
    let parsed: Constraints = serde_json::from_value(json!({
        "gpu": {"model": "b200"},
        "require_domains": [{"by-id": 5}, {"by-id": 1}, {"by-id": 5}],
    }))
    .unwrap();
    assert_eq!(parsed.require_domains(), [by_id(1), by_id(5)]);

    let both = json!({
        "gpu": {"model": "b200"},
        "require_domains": [{"by-id": 1}],
        "forbid_domains": [{"by-id": 1}],
    });
    let err = serde_json::from_value::<Constraints>(both).unwrap_err();
    assert!(
        err.to_string().contains("both required and forbidden"),
        "{err}"
    );

    for isolation in ["exclusive-node", "exclusive-nvlink-domain"] {
        let wire = json!({
            "gpu": {"model": "b200"},
            "slice": {"mig": {"name": "1g.10gb", "compute_slices": 1, "memory_mib": 9_728}},
            "isolation": isolation,
        });
        let err = serde_json::from_value::<Constraints>(wire).unwrap_err();
        assert!(err.to_string().contains("MIG slice"), "{isolation}: {err}");
    }
}

#[test]
fn isolation_and_bias_wire_names() {
    use IsolationLevel::*;
    for (level, name) in [
        (Shared, "shared"),
        (ExclusiveNode, "exclusive-node"),
        (ExclusiveNvlinkDomain, "exclusive-nvlink-domain"),
    ] {
        assert_eq!(serde_json::to_value(level).unwrap(), json!(name));
    }
    assert_eq!(
        serde_json::to_value(PlacementBias::Pack).unwrap(),
        json!("pack")
    );
    assert_eq!(
        serde_json::to_value(PlacementBias::Spread).unwrap(),
        json!("spread")
    );
    assert_eq!(IsolationLevel::default(), Shared);
    assert_eq!(PlacementBias::default(), PlacementBias::Pack);
}

#[test]
fn preferences_round_trip_and_defaults() {
    let prefs = Preferences {
        bias: PlacementBias::Spread,
        preferred_domains: vec![by_id(9), by_id(1)],
        max_oversubscribed_crossings: Some(0),
    };
    let wire = serde_json::to_value(&prefs).unwrap();
    // Preference order is meaningful, so it is kept as given.
    assert_eq!(
        wire["preferred_domains"],
        json!([{"by-id": 9}, {"by-id": 1}])
    );
    assert_eq!(serde_json::from_value::<Preferences>(wire).unwrap(), prefs);
    assert_eq!(
        serde_json::from_value::<Preferences>(json!({})).unwrap(),
        Preferences::default()
    );
}

#[test]
fn spare_policy_wire_format() {
    let policy = SparePolicy::new(Some((1, 64))).unwrap();
    let wire = json!({"spares_per_gpus": [1, 64]});
    assert_eq!(serde_json::to_value(policy).unwrap(), wire);
    assert_eq!(serde_json::from_value::<SparePolicy>(wire).unwrap(), policy);

    assert_eq!(
        serde_json::to_value(SparePolicy::NONE).unwrap(),
        json!({"spares_per_gpus": null})
    );
    for none in [json!({"spares_per_gpus": null}), json!({})] {
        assert_eq!(
            serde_json::from_value::<SparePolicy>(none).unwrap(),
            SparePolicy::NONE
        );
    }
    for bad in [
        json!({"spares_per_gpus": [0, 64]}),
        json!({"spares_per_gpus": [1, 0]}),
        json!({"spares_per_gpus": [1]}),
        json!({"spares_per_gpus": [1, 2, 3]}),
        json!({"spares_per_gpus": [-1, 64]}),
    ] {
        assert!(
            serde_json::from_value::<SparePolicy>(bad.clone()).is_err(),
            "accepted {bad}"
        );
    }
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

fn any_model() -> impl Strategy<Value = GpuModel> {
    prop_oneof![
        Just(GpuModel::H100Sxm),
        Just(GpuModel::H200Sxm),
        Just(GpuModel::B200),
        Just(GpuModel::Gb200),
        Just(GpuModel::B300),
        "[a-c]{1,2}".prop_map(|n| GpuModel::other(n).unwrap()),
    ]
}

fn any_gpu_selector() -> impl Strategy<Value = GpuSelector> {
    prop_oneof![
        any_model().prop_map(GpuSelector::Model),
        prop::collection::btree_set(any_model(), 0..4).prop_map(GpuSelector::AnyOf),
        (0u64..200).prop_map(|mib| GpuSelector::MinMemory { mib }),
    ]
}

fn any_domain_selector() -> impl Strategy<Value = DomainSelector> {
    prop_oneof![
        (0u32..5).prop_map(by_id),
        (
            prop::sample::select(TopologyLevel::ALL.to_vec()),
            "[ab]",
            "[ab]"
        )
            .prop_map(|(level, key, value)| DomainSelector::ByLabel { level, key, value }),
    ]
}

fn any_isolation() -> impl Strategy<Value = IsolationLevel> {
    prop::sample::select(vec![
        IsolationLevel::Shared,
        IsolationLevel::ExclusiveNode,
        IsolationLevel::ExclusiveNvlinkDomain,
    ])
}

proptest! {
    #[test]
    fn selector_matches_agrees_with_a_reference(
        selector in any_gpu_selector(), model in any_model(), memory in 1u64..200,
    ) {
        let spec = GpuSpec::new(model.clone(), memory, 0, false).unwrap();
        let expected = match &selector {
            GpuSelector::Model(m) => *m == model,
            GpuSelector::AnyOf(set) => set.iter().any(|m| *m == model),
            GpuSelector::MinMemory { mib } => memory >= *mib,
        };
        prop_assert_eq!(selector.matches(&spec), expected);
        let back: GpuSelector =
            serde_json::from_value(serde_json::to_value(&selector).unwrap()).unwrap();
        prop_assert_eq!(back, selector);
    }

    #[test]
    fn validate_fails_exactly_on_the_two_conflicts(
        require in prop::collection::vec(any_domain_selector(), 0..6),
        forbid in prop::collection::vec(any_domain_selector(), 0..6),
        use_mig in any::<bool>(),
        isolation in any_isolation(),
    ) {
        let slice = if use_mig { mig() } else { GpuSlice::Whole };
        let constraints = Constraints::new(
            GpuSelector::Model(GpuModel::B200), slice, require.clone(), forbid.clone(),
            None, isolation, None, None,
        );

        // Lists are stored as sorted sets.
        let as_set = |v: &[DomainSelector]| v.iter().cloned().collect::<BTreeSet<_>>();
        prop_assert_eq!(
            constraints.require_domains().to_vec(),
            as_set(&require).into_iter().collect::<Vec<_>>()
        );
        prop_assert_eq!(
            constraints.forbid_domains().to_vec(),
            as_set(&forbid).into_iter().collect::<Vec<_>>()
        );

        let shared_selector = as_set(&require).intersection(&as_set(&forbid)).next().is_some();
        let mig_exclusive = use_mig && isolation != IsolationLevel::Shared;
        let result = constraints.validate();
        prop_assert_eq!(result.is_ok(), !shared_selector && !mig_exclusive);
        if let Err(err) = &result {
            let is_conflict = matches!(err, ModelError::ConstraintConflict { .. });
            prop_assert!(is_conflict);
        }

        // Deserialization accepts exactly what validate accepts.
        let wire = serde_json::to_value(&constraints).unwrap();
        match serde_json::from_value::<Constraints>(wire) {
            Ok(back) => {
                prop_assert!(result.is_ok());
                prop_assert_eq!(back, constraints);
            }
            Err(_) => prop_assert!(result.is_err()),
        }
    }

    #[test]
    fn constraints_do_not_depend_on_input_order(
        mut require in prop::collection::vec(any_domain_selector(), 0..6),
    ) {
        let build = |require: Vec<DomainSelector>| Constraints::new(
            GpuSelector::Model(GpuModel::B200), GpuSlice::Whole, require, vec![],
            None, IsolationLevel::Shared, None, None,
        );
        let forward = build(require.clone());
        require.reverse();
        prop_assert_eq!(build(require), forward);
    }

    #[test]
    fn spares_for_is_the_rounded_up_ratio(
        spares in 1u32..=u32::MAX, gpus in 1u32..=u32::MAX, total in any::<u32>(),
    ) {
        let policy = SparePolicy::new(Some((spares, gpus))).unwrap();
        let exact = u128::from(total) * u128::from(spares);
        let rounded_up = exact / u128::from(gpus) + u128::from(exact % u128::from(gpus) != 0);
        let expected = u32::try_from(rounded_up).unwrap_or(u32::MAX);
        prop_assert_eq!(policy.spares_for(total), expected);
    }

    #[test]
    fn spares_for_small_ratios(
        spares in 1u32..8, gpus in 1u32..128, total in 0u32..1_000,
    ) {
        let policy = SparePolicy::new(Some((spares, gpus))).unwrap();
        let got = u64::from(policy.spares_for(total));
        let (total, spares, gpus) = (u64::from(total), u64::from(spares), u64::from(gpus));
        // Smallest count that keeps at least `spares` per `gpus`.
        prop_assert!(got * gpus >= total * spares, "too few spares");
        prop_assert!(got == 0 || (got - 1) * gpus < total * spares, "more than needed");
        // More GPUs never need fewer spares.
        prop_assert!(policy.spares_for(total as u32 + 1) >= got as u32);
    }

    #[test]
    fn spare_policy_is_valid_iff_both_numbers_are_positive(
        spares in 0u32..3, gpus in 0u32..3,
    ) {
        let result = SparePolicy::new(Some((spares, gpus)));
        prop_assert_eq!(result.is_ok(), spares > 0 && gpus > 0);
        let wire = json!({"spares_per_gpus": [spares, gpus]});
        prop_assert_eq!(serde_json::from_value::<SparePolicy>(wire).is_ok(), result.is_ok());
    }
}
