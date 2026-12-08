//! Integration and property tests for `shape`.

use proptest::prelude::*;
use serde_json::json;

use topsched_model::error::ModelError;
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};

#[test]
fn shape_round_trip() {
    let shape = ParallelismShape::new(8, 4, 32, 8, 2).unwrap();
    let wire = json!({"tp": 8, "pp": 4, "dp": 32, "ep": 8, "cp": 2});
    assert_eq!(serde_json::to_value(shape).unwrap(), wire);
    assert_eq!(
        serde_json::from_value::<ParallelismShape>(wire).unwrap(),
        shape
    );
}

#[test]
fn shape_deserialization_enforces_every_rule() {
    for bad in [
        json!({"tp": 0, "pp": 1, "dp": 1, "ep": 1, "cp": 1}),
        json!({"tp": 1, "pp": 1, "dp": 6, "ep": 4, "cp": 1}),
        json!({"tp": 65_536, "pp": 65_536, "dp": 1, "ep": 1, "cp": 1}),
        json!({"tp": 1, "pp": 1, "dp": 1, "ep": 1}),
        json!({"tp": -1, "pp": 1, "dp": 1, "ep": 1, "cp": 1}),
        json!({"tp": 4_294_967_296_u64, "pp": 1, "dp": 1, "ep": 1, "cp": 1}),
    ] {
        assert!(
            serde_json::from_value::<ParallelismShape>(bad.clone()).is_err(),
            "accepted {bad}"
        );
    }
}

#[test]
fn ep_does_not_count_towards_world_size() {
    let shape = ParallelismShape::new(2, 1, 8, 8, 1).unwrap();
    assert_eq!(shape.world_size(), 16);
    assert_eq!(shape.ep(), 8);
}

#[test]
fn comm_profile_wire_format() {
    let profile = CommProfile::default_for(&ParallelismShape::new(8, 2, 1, 1, 1).unwrap());
    assert_eq!(
        serde_json::to_value(&profile).unwrap(),
        json!({
            "tensor": {"collective": "all-reduce", "bytes_per_step": 0},
            "pipeline": {"collective": "point-to-point", "bytes_per_step": 0},
        })
    );
    let custom = json!({"expert": {"collective": "all-to-all", "bytes_per_step": 1_048_576}});
    let parsed: CommProfile = serde_json::from_value(custom).unwrap();
    assert_eq!(
        parsed.get(ParallelDim::Expert),
        Some(&CommEntry {
            collective: Collective::AllToAll,
            bytes_per_step: 1_048_576
        })
    );
    assert!(serde_json::from_value::<CommProfile>(json!({"sequence": {
        "collective": "all-gather", "bytes_per_step": 0}}))
    .is_err());
}

fn expected_collective(dim: ParallelDim) -> Collective {
    match dim {
        ParallelDim::Tensor => Collective::AllReduce,
        ParallelDim::Pipeline => Collective::PointToPoint,
        ParallelDim::Data => Collective::AllReduce,
        ParallelDim::Expert => Collective::AllToAll,
        ParallelDim::Context => Collective::AllGather,
    }
}

/// Degrees that are mostly small, with an occasional zero or huge value.
fn degree() -> impl Strategy<Value = u32> {
    prop_oneof![
        8 => 1u32..=16,
        1 => Just(0u32),
        1 => any::<u32>(),
    ]
}

/// Shapes that are always valid.
fn valid_shape() -> impl Strategy<Value = ParallelismShape> {
    (1u32..=16, 1u32..=16, 1u32..=16, 1u32..=16).prop_flat_map(|(tp, pp, cp, dp_over_ep)| {
        (1u32..=8)
            .prop_map(move |ep| ParallelismShape::new(tp, pp, ep * dp_over_ep, ep, cp).unwrap())
    })
}

proptest! {
    #[test]
    fn new_succeeds_iff_every_rule_holds(
        tp in degree(), pp in degree(), dp in degree(), ep in degree(), cp in degree(),
    ) {
        let world = u128::from(tp) * u128::from(pp) * u128::from(dp) * u128::from(cp);
        let no_zero = [tp, pp, dp, ep, cp].iter().all(|&d| d > 0);
        let expected_ok = no_zero && dp % ep == 0 && world <= u128::from(u32::MAX);

        let result = ParallelismShape::new(tp, pp, dp, ep, cp);
        prop_assert_eq!(result.is_ok(), expected_ok);
        match result {
            Ok(shape) => {
                prop_assert_eq!(u128::from(shape.world_size()), world);
                prop_assert_eq!(shape.nvlink_group_size(), tp);
                prop_assert_eq!(shape.is_single_gpu(), world == 1);
            }
            Err(ModelError::InvalidQuantity { .. }) => prop_assert!(!no_zero),
            Err(ModelError::InvalidShape { .. }) => prop_assert!(no_zero),
            Err(other) => prop_assert!(false, "unexpected error {:?}", other),
        }
    }

    #[test]
    fn deserialization_agrees_with_new(
        tp in degree(), pp in degree(), dp in degree(), ep in degree(), cp in degree(),
    ) {
        let wire = json!({"tp": tp, "pp": pp, "dp": dp, "ep": ep, "cp": cp});
        prop_assert_eq!(
            serde_json::from_value::<ParallelismShape>(wire).ok(),
            ParallelismShape::new(tp, pp, dp, ep, cp).ok()
        );
    }

    #[test]
    fn valid_shapes_round_trip(shape in valid_shape()) {
        let text = serde_json::to_string(&shape).unwrap();
        prop_assert_eq!(serde_json::from_str::<ParallelismShape>(&text).unwrap(), shape);
        prop_assert_eq!(shape.dp() % shape.ep(), 0);
        for dim in ParallelDim::ALL {
            prop_assert!(shape.degree(dim) >= 1);
        }
    }

    #[test]
    fn default_profile_covers_exactly_the_dims_above_one(shape in valid_shape()) {
        let profile = CommProfile::default_for(&shape);
        for dim in ParallelDim::ALL {
            match profile.get(dim) {
                Some(entry) => {
                    prop_assert!(shape.degree(dim) > 1, "{:?} has degree 1 but an entry", dim);
                    prop_assert_eq!(entry.collective, expected_collective(dim));
                    prop_assert_eq!(entry.bytes_per_step, 0);
                }
                None => prop_assert_eq!(shape.degree(dim), 1, "{:?} missing", dim),
            }
        }
        let text = serde_json::to_string(&profile).unwrap();
        prop_assert_eq!(serde_json::from_str::<CommProfile>(&text).unwrap(), profile);
    }

    #[test]
    fn single_gpu_shapes_have_empty_profiles(shape in valid_shape()) {
        prop_assert_eq!(
            shape.is_single_gpu(),
            CommProfile::default_for(&shape).entries().is_empty()
        );
    }
}
