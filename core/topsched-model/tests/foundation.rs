//! Integration tests for the foundation types, using only the public API.
//!
//! The focus is on the edges: the first and last accepted value of every
//! range, the first rejected value on either side, and proof that
//! deserialization cannot be used to sneak past validation.

use std::collections::{BTreeSet, HashSet};
use std::fmt::{Debug, Display};
use std::str::FromStr;

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::json;

use topsched_model::error::{ModelError, Result};
use topsched_model::gpu::{GpuModel, GpuSlice, GpuSpec, MigProfile};
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, DurationMs, Epoch, GpuId, LinkId, NicId, NodeId, PlaneId,
    ProjectId, QueueId, RailId, ReservationId, Revision, SwitchId, TenantId, Timestamp, WorkloadId,
    MAX_NAME_LEN,
};

// ---------------------------------------------------------------------------
// Name IDs
// ---------------------------------------------------------------------------

/// Everything a name ID promises, so each check can run against all six.
trait NameId:
    FromStr<Err = ModelError>
    + TryFrom<String, Error = ModelError>
    + Display
    + Debug
    + AsRef<str>
    + Eq
    + Serialize
    + DeserializeOwned
{
}
impl<T> NameId for T where
    T: FromStr<Err = ModelError>
        + TryFrom<String, Error = ModelError>
        + Display
        + Debug
        + AsRef<str>
        + Eq
        + Serialize
        + DeserializeOwned
{
}

/// Runs a generic check against every name ID type.
macro_rules! for_each_name_id {
    ($check:ident) => {
        $check::<WorkloadId>("WorkloadId");
        $check::<AllocationId>("AllocationId");
        $check::<ReservationId>("ReservationId");
        $check::<TenantId>("TenantId");
        $check::<ProjectId>("ProjectId");
        $check::<QueueId>("QueueId");
    };
}

fn valid_names() -> Vec<String> {
    vec![
        "a".into(),
        "0".into(),
        "ab".into(),
        "a-b".into(),
        "a--b".into(),
        "train-1024".into(),
        "0-0".into(),
        "a".repeat(MAX_NAME_LEN - 1),
        "a".repeat(MAX_NAME_LEN),
        format!("a{}z", "-".repeat(MAX_NAME_LEN - 2)),
    ]
}

fn invalid_names() -> Vec<String> {
    vec![
        // Length.
        String::new(),
        "a".repeat(MAX_NAME_LEN + 1),
        "a".repeat(10_000),
        // First and last character.
        "-".into(),
        "-a".into(),
        "a-".into(),
        "-a-".into(),
        // Characters just outside [a-z0-9-] in ASCII order.
        "a`b".into(), // before 'a'
        "a{b".into(), // after 'z'
        "a/b".into(), // before '0'
        "a:b".into(), // after '9'
        "a,b".into(), // before '-'
        "a.b".into(), // after '-'
        // Other near misses.
        "A".into(),
        "aBc".into(),
        "a_b".into(),
        "a b".into(),
        " a".into(),
        "a ".into(),
        "a\n".into(),
        "a\0b".into(),
        "é".into(),
        "caf\u{e9}".into(),
        "a\u{2010}b".into(), // Unicode hyphen
        "\u{ff41}".into(),   // full-width 'a'
    ]
}

fn accepts_valid_names<T: NameId>(kind: &str) {
    for name in valid_names() {
        let parsed: T = name
            .parse()
            .unwrap_or_else(|e| panic!("{kind} rejected {name:?}: {e}"));
        let converted = T::try_from(name.clone()).unwrap();
        assert_eq!(parsed, converted);
        assert_eq!(parsed.as_ref(), name);
        assert_eq!(parsed.to_string(), name);
    }
}

fn rejects_invalid_names<T: NameId>(kind: &str) {
    for name in invalid_names() {
        for result in [name.parse::<T>(), T::try_from(name.clone())] {
            match result {
                Err(ModelError::InvalidId { kind: reported, .. }) => assert_eq!(reported, kind),
                other => panic!("{kind} should reject {name:?}, got {other:?}"),
            }
        }
    }
}

fn serializes_as_a_plain_string<T: NameId>(_kind: &str) {
    for name in valid_names() {
        let id: T = name.parse().unwrap();
        let value = serde_json::to_value(&id).unwrap();
        assert_eq!(value, json!(name));
        assert_eq!(serde_json::from_value::<T>(value).unwrap(), id);
    }
}

fn deserialization_applies_validation<T: NameId>(kind: &str) {
    for name in invalid_names() {
        let err = serde_json::from_value::<T>(json!(name))
            .expect_err(&format!("{kind} deserialized invalid {name:?}"));
        assert!(
            err.to_string().contains(kind),
            "error should name {kind}: {err}"
        );
    }
}

fn deserialization_rejects_non_strings<T: NameId>(kind: &str) {
    for value in [
        json!(null),
        json!(7),
        json!(true),
        json!(["a"]),
        json!({"id": "a"}),
    ] {
        assert!(
            serde_json::from_value::<T>(value.clone()).is_err(),
            "{kind} accepted {value}"
        );
    }
}

#[test]
fn name_ids_accept_valid_names() {
    for_each_name_id!(accepts_valid_names);
}

#[test]
fn name_ids_reject_invalid_names() {
    for_each_name_id!(rejects_invalid_names);
}

#[test]
fn name_ids_serialize_as_plain_strings() {
    for_each_name_id!(serializes_as_a_plain_string);
}

#[test]
fn name_ids_validate_on_deserialization() {
    for_each_name_id!(deserialization_applies_validation);
}

#[test]
fn name_ids_reject_non_string_json() {
    for_each_name_id!(deserialization_rejects_non_strings);
}

#[test]
fn name_id_length_boundary_is_exactly_63() {
    for len in 1..=MAX_NAME_LEN {
        assert!(
            "a".repeat(len).parse::<TenantId>().is_ok(),
            "length {len} should be valid"
        );
    }
    for len in [0, MAX_NAME_LEN + 1, MAX_NAME_LEN + 2, 2 * MAX_NAME_LEN] {
        assert!(
            "a".repeat(len).parse::<TenantId>().is_err(),
            "length {len} should be invalid"
        );
    }
}

#[test]
fn name_id_accepts_every_allowed_character_and_no_other_ascii() {
    for byte in 0u8..=127 {
        let c = char::from(byte);
        let allowed_anywhere = c.is_ascii_lowercase() || c.is_ascii_digit();
        assert_eq!(
            c.to_string().parse::<QueueId>().is_ok(),
            allowed_anywhere,
            "alone: {c:?}"
        );
        assert_eq!(
            format!("a{c}a").parse::<QueueId>().is_ok(),
            allowed_anywhere || c == '-',
            "in the middle: {c:?}"
        );
    }
}

#[test]
fn name_id_error_carries_the_input_and_truncates_huge_ones() {
    match "Not-Valid".parse::<ProjectId>().unwrap_err() {
        ModelError::InvalidId { kind, value, .. } => {
            assert_eq!(kind, "ProjectId");
            assert_eq!(value, "Not-Valid");
        }
        other => panic!("unexpected {other:?}"),
    }
    match "a".repeat(1_000_000).parse::<ProjectId>().unwrap_err() {
        ModelError::InvalidId { value, .. } => assert!(value.len() < 100, "{}", value.len()),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn name_ids_work_as_map_keys_and_sort_lexically() {
    let ids: Vec<WorkloadId> = ["b", "a", "a-1", "a"]
        .iter()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(ids.iter().collect::<HashSet<_>>().len(), 3);
    let sorted: Vec<&str> = ids
        .iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(AsRef::as_ref)
        .collect();
    assert_eq!(sorted, ["a", "a-1", "b"]);
}

#[test]
fn name_id_survives_a_round_trip_inside_a_larger_document() {
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Submission {
        workload: WorkloadId,
        tenant: TenantId,
        queue: Option<QueueId>,
    }

    let text = r#"{"workload":"train-1024","tenant":"acme","queue":null}"#;
    let parsed: Submission = serde_json::from_str(text).unwrap();
    assert_eq!(parsed.workload.as_ref(), "train-1024");
    assert_eq!(serde_json::to_string(&parsed).unwrap(), text);

    let bad = r#"{"workload":"train-1024","tenant":"Acme","queue":null}"#;
    let err = serde_json::from_str::<Submission>(bad).unwrap_err();
    assert!(err.to_string().contains("TenantId"), "{err}");
}

// ---------------------------------------------------------------------------
// Numeric IDs and counters
// ---------------------------------------------------------------------------

/// Checks the JSON form and the integer range of one numeric newtype.
macro_rules! check_numeric {
    ($ty:ident, $int:ty) => {{
        const _CONST_CONSTRUCTIBLE: $ty = $ty::new(1);

        for raw in [<$int>::MIN, 1, <$int>::MAX - 1, <$int>::MAX] {
            let id = $ty::new(raw);
            assert_eq!(id.get(), raw);
            assert_eq!(id.to_string(), raw.to_string());
            // Serialized as a bare number, with no wrapper.
            assert_eq!(serde_json::to_value(id).unwrap(), json!(raw));
            assert_eq!(serde_json::from_value::<$ty>(json!(raw)).unwrap(), id);
        }

        let too_big = u128::from(<$int>::MAX) + 1;
        for text in [
            too_big.to_string().as_str(),
            "-1",
            "1.5",
            "\"1\"",
            "null",
            "[1]",
        ] {
            assert!(
                serde_json::from_str::<$ty>(text).is_err(),
                "{} accepted {text}",
                stringify!($ty)
            );
        }

        assert!($ty::new(<$int>::MIN) < $ty::new(<$int>::MAX));
        let copy = $ty::new(5);
        let set: HashSet<$ty> = [copy, copy, $ty::new(6)].into_iter().collect();
        assert_eq!(set.len(), 2);
    }};
}

#[test]
fn numeric_ids_cover_their_full_range_and_nothing_more() {
    check_numeric!(GpuId, u32);
    check_numeric!(NicId, u32);
    check_numeric!(NodeId, u32);
    check_numeric!(DomainId, u32);
    check_numeric!(LinkId, u32);
    check_numeric!(SwitchId, u32);
    check_numeric!(PlaneId, u32);
    check_numeric!(RailId, u16);
}

#[test]
fn counters_cover_their_full_range_and_nothing_more() {
    check_numeric!(Revision, u64);
    check_numeric!(Epoch, u64);
    check_numeric!(Attempt, u32);
}

#[test]
fn counters_advance_until_exhausted() {
    assert_eq!(Revision::ZERO.checked_next(), Some(Revision::new(1)));
    assert_eq!(Revision::new(u64::MAX).checked_next(), None);
    assert_eq!(
        Epoch::new(u64::MAX - 1).checked_next(),
        Some(Epoch::new(u64::MAX))
    );
    assert_eq!(
        Attempt::new(u32::MAX - 1).checked_next(),
        Some(Attempt::new(u32::MAX))
    );
    assert_eq!(Attempt::new(u32::MAX).checked_next(), None);
    assert_eq!(Attempt::default(), Attempt::ZERO);
}

// ---------------------------------------------------------------------------
// Time
// ---------------------------------------------------------------------------

#[test]
fn timestamp_checked_add_boundary() {
    let ms = DurationMs::from_millis;
    let at = Timestamp::from_millis;

    assert_eq!(at(0).checked_add(ms(0)), Some(at(0)));
    assert_eq!(at(0).checked_add(ms(u64::MAX)), Some(at(u64::MAX)));
    assert_eq!(at(u64::MAX - 1).checked_add(ms(1)), Some(at(u64::MAX)));
    assert_eq!(at(u64::MAX - 1).checked_add(ms(2)), None);
    assert_eq!(at(u64::MAX).checked_add(ms(1)), None);
    assert_eq!(at(u64::MAX).checked_add(ms(u64::MAX)), None);
}

#[test]
fn timestamp_saturating_sub_boundary() {
    let at = Timestamp::from_millis;

    assert_eq!(at(10).saturating_sub(at(9)).as_millis(), 1);
    assert_eq!(at(10).saturating_sub(at(10)), DurationMs::ZERO);
    assert_eq!(at(10).saturating_sub(at(11)), DurationMs::ZERO);
    assert_eq!(at(0).saturating_sub(at(u64::MAX)), DurationMs::ZERO);
    assert_eq!(at(u64::MAX).saturating_sub(at(0)).as_millis(), u64::MAX);
}

#[test]
fn adding_then_subtracting_recovers_the_duration() {
    let start = Timestamp::from_millis(1_765_152_000_000);
    let span = DurationMs::from_millis(86_400_000);
    let end = start.checked_add(span).unwrap();
    assert!(start < end);
    assert_eq!(end.saturating_sub(start), span);
}

#[test]
fn time_serializes_as_bare_milliseconds() {
    let t = Timestamp::from_millis(u64::MAX);
    assert_eq!(serde_json::to_string(&t).unwrap(), "18446744073709551615");
    assert_eq!(
        serde_json::from_str::<Timestamp>("18446744073709551615").unwrap(),
        t
    );
    assert!(serde_json::from_str::<Timestamp>("18446744073709551616").is_err());
    assert!(serde_json::from_str::<Timestamp>("-1").is_err());

    let d = DurationMs::from_millis(250);
    assert_eq!(serde_json::to_string(&d).unwrap(), "250");
    assert_eq!(serde_json::from_str::<DurationMs>("250").unwrap(), d);
    assert!(serde_json::from_str::<DurationMs>("-1").is_err());
    assert!(serde_json::from_str::<DurationMs>("2.5").is_err());
}

// ---------------------------------------------------------------------------
// GPU
// ---------------------------------------------------------------------------

#[test]
fn gpu_model_wire_format() {
    let cases = [
        (GpuModel::H100Sxm, json!("h100-sxm")),
        (GpuModel::H200Sxm, json!("h200-sxm")),
        (GpuModel::B200, json!("b200")),
        (GpuModel::Gb200, json!("gb200")),
        (GpuModel::B300, json!("b300")),
        (GpuModel::other("l40s").unwrap(), json!({"other": "l40s"})),
    ];
    for (model, wire) in cases {
        assert_eq!(serde_json::to_value(&model).unwrap(), wire);
        assert_eq!(serde_json::from_value::<GpuModel>(wire).unwrap(), model);
    }
}

#[test]
fn gpu_model_other_never_shadows_a_built_in() {
    // A custom model that happens to share a built-in's name stays distinct.
    let custom = GpuModel::other("b200").unwrap();
    assert_ne!(custom, GpuModel::B200);
    let wire = serde_json::to_value(&custom).unwrap();
    assert_eq!(serde_json::from_value::<GpuModel>(wire).unwrap(), custom);
}

#[test]
fn gpu_model_deserialization_rejects_unknown_and_invalid() {
    for wire in [
        json!("a100"),
        json!("H100Sxm"),
        json!("other"),
        json!({"other": ""}),
        json!({"other": "L40S"}),
        json!({"other": "l40 s"}),
        json!({"other": "l40_s"}),
        json!({"other": "a".repeat(33)}),
        json!({"other": 7}),
        json!({"other": null}),
        json!({"b200": "x"}),
    ] {
        assert!(
            serde_json::from_value::<GpuModel>(wire.clone()).is_err(),
            "accepted {wire}"
        );
    }
}

#[test]
fn gpu_model_other_length_boundary_on_both_paths() {
    for (len, valid) in [
        (0, false),
        (1, true),
        (31, true),
        (32, true),
        (33, false),
        (64, false),
    ] {
        let name = "x".repeat(len);
        assert_eq!(
            GpuModel::other(name.clone()).is_ok(),
            valid,
            "constructor, length {len}"
        );
        assert_eq!(
            serde_json::from_value::<GpuModel>(json!({"other": name})).is_ok(),
            valid,
            "deserialization, length {len}"
        );
    }
}

#[test]
fn gpu_spec_round_trip() {
    let spec = GpuSpec::new(GpuModel::H100Sxm, 81_559, 900_000, true).unwrap();
    let wire = json!({
        "model": "h100-sxm",
        "memory_mib": 81_559,
        "nvlink_bandwidth_mbps": 900_000,
        "mig_capable": true,
    });
    assert_eq!(serde_json::to_value(&spec).unwrap(), wire);
    assert_eq!(serde_json::from_value::<GpuSpec>(wire).unwrap(), spec);
}

#[test]
fn gpu_spec_deserialization_enforces_the_constructor_rules() {
    let with = |model: serde_json::Value, memory: serde_json::Value| {
        serde_json::from_value::<GpuSpec>(json!({
            "model": model,
            "memory_mib": memory,
            "nvlink_bandwidth_mbps": 0,
            "mig_capable": false,
        }))
    };

    assert_eq!(with(json!("b200"), json!(1)).unwrap().memory_mib(), 1);
    assert_eq!(
        with(json!("b200"), json!(u64::MAX)).unwrap().memory_mib(),
        u64::MAX
    );

    let err = with(json!("b200"), json!(0)).unwrap_err();
    assert!(err.to_string().contains("memory_mib"), "{err}");
    assert!(with(json!("b200"), json!(-1)).is_err());
    assert!(with(json!("b200"), json!("81559")).is_err());
    assert!(with(json!({"other": "NOT VALID"}), json!(1)).is_err());

    // Missing fields are errors rather than silent defaults.
    assert!(serde_json::from_value::<GpuSpec>(json!({"model": "b200", "memory_mib": 1})).is_err());
}

#[test]
fn mig_profile_round_trip() {
    let profile = MigProfile::new("1g.10gb", 1, 9_728).unwrap();
    let wire = json!({"name": "1g.10gb", "compute_slices": 1, "memory_mib": 9_728});
    assert_eq!(serde_json::to_value(&profile).unwrap(), wire);
    assert_eq!(serde_json::from_value::<MigProfile>(wire).unwrap(), profile);
}

#[test]
fn mig_profile_compute_slice_boundary_on_both_paths() {
    for (slices, valid) in [
        (0u64, false),
        (1, true),
        (2, true),
        (6, true),
        (7, true),
        (8, false),
        (255, false),
    ] {
        let built: Result<MigProfile> = MigProfile::new("p", u8::try_from(slices).unwrap(), 1);
        assert_eq!(built.is_ok(), valid, "constructor, {slices} slices");

        let wire = json!({"name": "p", "compute_slices": slices, "memory_mib": 1});
        assert_eq!(
            serde_json::from_value::<MigProfile>(wire).is_ok(),
            valid,
            "deserialization, {slices} slices"
        );
    }
    // Beyond u8 entirely, and negative.
    for slices in [json!(256), json!(-1), json!(1.5)] {
        let wire = json!({"name": "p", "compute_slices": slices, "memory_mib": 1});
        assert!(serde_json::from_value::<MigProfile>(wire).is_err());
    }
}

#[test]
fn mig_profile_deserialization_rejects_zero_memory_and_bad_names() {
    for wire in [
        json!({"name": "p", "compute_slices": 1, "memory_mib": 0}),
        json!({"name": "", "compute_slices": 1, "memory_mib": 1}),
        json!({"name": "1G.10GB", "compute_slices": 1, "memory_mib": 1}),
        json!({"name": "a".repeat(33), "compute_slices": 1, "memory_mib": 1}),
        json!({"name": "p", "compute_slices": 1}),
    ] {
        assert!(
            serde_json::from_value::<MigProfile>(wire.clone()).is_err(),
            "accepted {wire}"
        );
    }
}

#[test]
fn mig_profile_fits_in_boundary() {
    let profile = MigProfile::new("3g.40gb", 3, 40_000).unwrap();
    let gpu = |memory, mig| GpuSpec::new(GpuModel::H100Sxm, memory, 900_000, mig).unwrap();

    assert!(!profile.fits_in(&gpu(39_999, true)));
    assert!(profile.fits_in(&gpu(40_000, true)));
    assert!(profile.fits_in(&gpu(40_001, true)));
    assert!(profile.fits_in(&gpu(u64::MAX, true)));
    assert!(!profile.fits_in(&gpu(40_000, false)));
    assert!(!profile.fits_in(&gpu(u64::MAX, false)));
}

#[test]
fn gpu_slice_wire_format() {
    assert!(GpuSlice::Whole.is_whole());
    assert_eq!(
        serde_json::to_value(GpuSlice::Whole).unwrap(),
        json!("whole")
    );
    assert_eq!(
        serde_json::from_value::<GpuSlice>(json!("whole")).unwrap(),
        GpuSlice::Whole
    );

    let mig = GpuSlice::Mig(MigProfile::new("1g.10gb", 1, 9_728).unwrap());
    assert!(!mig.is_whole());
    let wire = json!({"mig": {"name": "1g.10gb", "compute_slices": 1, "memory_mib": 9_728}});
    assert_eq!(serde_json::to_value(&mig).unwrap(), wire);
    assert_eq!(serde_json::from_value::<GpuSlice>(wire).unwrap(), mig);
}

#[test]
fn gpu_slice_deserialization_validates_the_nested_profile() {
    for wire in [
        json!({"mig": {"name": "1g.10gb", "compute_slices": 0, "memory_mib": 9_728}}),
        json!({"mig": {"name": "1g.10gb", "compute_slices": 8, "memory_mib": 9_728}}),
        json!({"mig": {"name": "1g.10gb", "compute_slices": 1, "memory_mib": 0}}),
        json!("mig"),
        json!("Whole"),
        json!({"whole": {}}),
    ] {
        assert!(
            serde_json::from_value::<GpuSlice>(wire.clone()).is_err(),
            "accepted {wire}"
        );
    }
}
