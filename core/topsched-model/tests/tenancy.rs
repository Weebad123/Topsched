//! Integration and property tests for `tenancy`.

use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;
use serde_json::json;

use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::PriorityClassName;
use topsched_model::tenancy::{
    PriorityClass, Project, Queue, Quota, Tenant, MAX_FAIR_SHARE_WEIGHT, MIN_FAIR_SHARE_WEIGHT,
};

fn class(name: &str) -> PriorityClassName {
    name.parse().unwrap()
}

fn queue_wire() -> serde_json::Value {
    json!({
        "id": "research-a",
        "tenant": "acme",
        "project": "llm",
        "fair_share_weight": 100,
        "quota": {
            "guaranteed": [{"model": "h100-sxm", "gpus": 64}],
            "limit": [{"model": "h100-sxm", "gpus": 128}, {"model": {"other": "l40s"}, "gpus": 8}],
        },
        "allowed_priority_classes": ["low", "high"],
        "cohort": "ml",
    })
}

#[test]
fn priority_class_name_uses_name_id_rules() {
    assert!("high-priority".parse::<PriorityClassName>().is_ok());
    assert!("a".repeat(63).parse::<PriorityClassName>().is_ok());
    for bad in [
        "",
        "High",
        "-high",
        "high-",
        "high_priority",
        &"a".repeat(64),
    ] {
        assert!(
            matches!(
                bad.parse::<PriorityClassName>(),
                Err(ModelError::InvalidId {
                    kind: "PriorityClassName",
                    ..
                })
            ),
            "{bad:?}"
        );
    }
    let wire = json!({"name": "High", "value": 1, "preemptible": false, "can_preempt": true});
    assert!(serde_json::from_value::<PriorityClass>(wire).is_err());
}

#[test]
fn priority_class_round_trip() {
    let pc = PriorityClass {
        name: class("batch"),
        value: i32::MIN,
        preemptible: true,
        can_preempt: false,
    };
    let wire = serde_json::to_value(&pc).unwrap();
    assert_eq!(wire["name"], json!("batch"));
    assert_eq!(serde_json::from_value::<PriorityClass>(wire).unwrap(), pc);
}

#[test]
fn tenant_and_project_validate_ids() {
    let t: Tenant =
        serde_json::from_value(json!({"id": "acme", "display_name": "Acme Corp."})).unwrap();
    assert_eq!(t.display_name, "Acme Corp.");
    assert!(serde_json::from_value::<Tenant>(json!({"id": "Acme", "display_name": "x"})).is_err());
    assert!(serde_json::from_value::<Project>(json!({"id": "p", "tenant": "t_1"})).is_err());
    assert!(serde_json::from_value::<Project>(json!({"id": "p", "tenant": "t-1"})).is_ok());
}

#[test]
fn queue_round_trip() {
    let queue: Queue = serde_json::from_value(queue_wire()).unwrap();
    assert_eq!(
        queue.allowed_priority_classes(),
        [class("high"), class("low")]
    );
    assert_eq!(queue.quota().guaranteed_for(&GpuModel::H100Sxm), 64);
    assert_eq!(
        queue.quota().limit_for(&GpuModel::other("l40s").unwrap()),
        8
    );
    assert_eq!(queue.cohort(), Some("ml"));

    let back = serde_json::to_value(&queue).unwrap();
    assert_eq!(back["allowed_priority_classes"], json!(["high", "low"]));
    assert_eq!(serde_json::from_value::<Queue>(back).unwrap(), queue);
}

#[test]
fn queue_optional_fields_default() {
    let mut wire = queue_wire();
    let obj = wire.as_object_mut().unwrap();
    obj.remove("quota");
    obj.remove("cohort");
    let queue: Queue = serde_json::from_value(wire).unwrap();
    assert_eq!(queue.quota(), &Quota::default());
    assert_eq!(queue.cohort(), None);
}

#[test]
fn queue_deserialization_enforces_every_rule() {
    let cases: [(&str, serde_json::Value); 9] = [
        ("fair_share_weight", json!(0)),
        ("fair_share_weight", json!(10_001)),
        ("fair_share_weight", json!(-1)),
        ("allowed_priority_classes", json!([])),
        ("allowed_priority_classes", json!(["low", "low"])),
        ("allowed_priority_classes", json!(["Low"])),
        ("cohort", json!("")),
        ("cohort", json!("ML")),
        (
            "quota",
            json!({"guaranteed": [{"model": "b200", "gpus": 1}], "limit": []}),
        ),
    ];
    for (field, value) in cases {
        let mut wire = queue_wire();
        wire[field] = value.clone();
        assert!(
            serde_json::from_value::<Queue>(wire).is_err(),
            "{field} = {value} was accepted"
        );
    }
}

#[test]
fn queue_weight_boundary_on_both_paths() {
    for (weight, ok) in [
        (0, false),
        (1, true),
        (2, true),
        (9_999, true),
        (10_000, true),
        (10_001, false),
        (u32::MAX, false),
    ] {
        let built = Queue::new(
            "q".parse().unwrap(),
            "t".parse().unwrap(),
            "p".parse().unwrap(),
            weight,
            Quota::default(),
            vec![class("a")],
            None,
        );
        assert_eq!(built.is_ok(), ok, "constructor, weight {weight}");
        let mut wire = queue_wire();
        wire["fair_share_weight"] = json!(weight);
        assert_eq!(
            serde_json::from_value::<Queue>(wire).is_ok(),
            ok,
            "serde, weight {weight}"
        );
    }
    assert_eq!((MIN_FAIR_SHARE_WEIGHT, MAX_FAIR_SHARE_WEIGHT), (1, 10_000));
}

#[test]
fn quota_wire_rejects_duplicate_models() {
    let wire = json!({"limit": [{"model": "b200", "gpus": 1}, {"model": "b200", "gpus": 2}]});
    let err = serde_json::from_value::<Quota>(wire).unwrap_err();
    assert!(
        err.to_string().contains("duplicate GpuModel: b200"),
        "{err}"
    );
    // Other("b200") is a different model from B200, so this is not a duplicate.
    let wire = json!({"limit": [{"model": "b200", "gpus": 1},
                                {"model": {"other": "b200"}, "gpus": 2}]});
    assert_eq!(
        serde_json::from_value::<Quota>(wire).unwrap().limit().len(),
        2
    );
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
        "[a-z0-9-]{1,32}".prop_map(|n| GpuModel::other(n).unwrap()),
    ]
}

fn small_map() -> impl Strategy<Value = BTreeMap<GpuModel, u32>> {
    prop::collection::btree_map(any_model(), 0u32..20, 0..5)
}

/// Reference implementation of the name-ID rule, written independently of
/// the crate's own validator.
fn is_valid_name(s: &str) -> bool {
    let ok_end = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
    (1..=63).contains(&s.chars().count())
        && s.chars().all(|c| ok_end(c) || c == '-')
        && s.starts_with(ok_end)
        && s.ends_with(ok_end)
}

proptest! {
    #[test]
    fn quota_is_valid_iff_every_guarantee_fits_its_limit(
        guaranteed in small_map(), limit in small_map(),
    ) {
        let expected_ok = guaranteed.iter().all(|(m, g)| limit.get(m).is_some_and(|l| g <= l));
        let result = Quota::new(guaranteed.clone(), limit.clone());
        prop_assert_eq!(result.is_ok(), expected_ok);
        match result {
            Ok(quota) => {
                prop_assert_eq!(quota.guaranteed(), &guaranteed);
                prop_assert_eq!(quota.limit(), &limit);
                let text = serde_json::to_string(&quota).unwrap();
                prop_assert_eq!(serde_json::from_str::<Quota>(&text).unwrap(), quota);
            }
            Err(err) => {
                let is_conflict = matches!(err, ModelError::ConstraintConflict { .. });
                prop_assert!(is_conflict);
            }
        }
    }

    #[test]
    fn quota_wire_form_is_validated_like_the_constructor(
        guaranteed in small_map(), limit in small_map(),
    ) {
        let entries = |m: &BTreeMap<GpuModel, u32>| -> Vec<serde_json::Value> {
            m.iter().map(|(model, gpus)| json!({"model": model, "gpus": gpus})).collect()
        };
        let wire = json!({"guaranteed": entries(&guaranteed), "limit": entries(&limit)});
        prop_assert_eq!(
            serde_json::from_value::<Quota>(wire).is_ok(),
            Quota::new(guaranteed, limit).is_ok()
        );
    }

    #[test]
    fn queue_classes_are_stored_sorted_and_unique(
        names in prop::collection::vec("[a-d]{1,2}", 0..8),
        weight in 0u32..=10_002,
    ) {
        let classes: Vec<PriorityClassName> = names.iter().map(|n| class(n)).collect();
        let unique: BTreeSet<_> = names.iter().cloned().collect();
        let result = Queue::new(
            "q".parse().unwrap(), "t".parse().unwrap(), "p".parse().unwrap(),
            weight, Quota::default(), classes, None,
        );
        let expected_ok =
            (1..=10_000).contains(&weight) && !names.is_empty() && unique.len() == names.len();
        prop_assert_eq!(result.is_ok(), expected_ok);
        if let Ok(queue) = result {
            let stored: Vec<&str> =
                queue.allowed_priority_classes().iter().map(AsRef::as_ref).collect();
            prop_assert_eq!(stored, unique.iter().map(String::as_str).collect::<Vec<_>>());
            for n in &names {
                prop_assert!(queue.allows(&class(n)));
            }
        }
    }

    #[test]
    fn priority_class_name_matches_reference_rule(s in "[a-z0-9_A-Z. -]{0,66}") {
        prop_assert_eq!(s.parse::<PriorityClassName>().is_ok(), is_valid_name(&s));
        prop_assert_eq!(
            serde_json::from_value::<PriorityClassName>(json!(s)).is_ok(),
            is_valid_name(&s)
        );
    }

    #[test]
    fn generated_valid_names_always_parse(s in "[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?") {
        let name: PriorityClassName = s.parse().unwrap();
        prop_assert_eq!(name.as_ref(), s.as_str());
    }

    #[test]
    fn arbitrary_unicode_never_panics_and_matches_reference(s in any::<String>()) {
        prop_assert_eq!(s.parse::<PriorityClassName>().is_ok(), is_valid_name(&s));
    }
}
