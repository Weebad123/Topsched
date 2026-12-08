//! Integration and property tests for `reservation`.

use std::collections::BTreeSet;

use proptest::prelude::*;
use serde_json::json;

use topsched_model::error::ModelError;
use topsched_model::ids::{DomainId, DurationMs, Timestamp};
use topsched_model::reservation::{BackfillWindow, DomainClaim, Reservation, ReservationState};

fn at(ms: u64) -> Timestamp {
    Timestamp::from_millis(ms)
}

fn claims(entries: &[(u32, u32)]) -> Vec<DomainClaim> {
    entries
        .iter()
        .map(|&(d, g)| DomainClaim::new(DomainId::new(d), g).unwrap())
        .collect()
}

fn reservation(entries: &[(u32, u32)], times: (u64, u64, u64)) -> Reservation {
    Reservation::new(
        "hold-1".parse().unwrap(),
        "train-big".parse().unwrap(),
        claims(entries),
        at(times.0),
        at(times.1),
        at(times.2),
        ReservationState::Active,
    )
    .unwrap()
}

fn wire() -> serde_json::Value {
    json!({
        "id": "hold-1",
        "workload": "train-big",
        "claims": [{"domain": 4, "gpus": 8}, {"domain": 5, "gpus": 8}],
        "created_at": 100,
        "expected_start": 200,
        "expires_at": 300,
        "state": "active",
    })
}

#[test]
fn round_trip() {
    let r = reservation(&[(5, 8), (4, 8)], (100, 200, 300));
    assert_eq!(serde_json::to_value(&r).unwrap(), wire());
    assert_eq!(serde_json::from_value::<Reservation>(wire()).unwrap(), r);
    assert_eq!(r.total_gpus(), 16);
    assert_eq!(r.id().as_str(), "hold-1");
    assert_eq!(r.workload().as_str(), "train-big");
    assert_eq!(
        (r.created_at(), r.expected_start(), r.expires_at()),
        (at(100), at(200), at(300))
    );
}

#[test]
fn state_wire_names() {
    let names = ["active", "consumed", "expired", "cancelled"];
    for (state, name) in ReservationState::ALL.into_iter().zip(names) {
        assert_eq!(serde_json::to_value(state).unwrap(), json!(name));
        assert_eq!(state.to_string(), name);
        assert_eq!(
            serde_json::from_value::<ReservationState>(json!(name)).unwrap(),
            state
        );
    }
}

#[test]
fn a_stored_final_state_is_restored_and_stays_final() {
    let mut doc = wire();
    doc["state"] = json!("consumed");
    let mut r: Reservation = serde_json::from_value(doc).unwrap();
    assert_eq!(r.state(), ReservationState::Consumed);
    assert!(!r.is_active_at(at(150)));
    assert!(r.cancel().is_err());
    assert!(r.expire(at(1_000)).is_err());
    assert!(r.consume().is_err());
}

#[test]
fn deserialization_enforces_every_rule() {
    let cases: [(&str, serde_json::Value); 9] = [
        ("claims", json!([])),
        ("claims", json!([{"domain": 4, "gpus": 0}])),
        (
            "claims",
            json!([{"domain": 4, "gpus": 1}, {"domain": 4, "gpus": 2}]),
        ),
        (
            "claims",
            json!([{"domain": 4, "gpus": 4_294_967_295_u32}, {"domain": 5, "gpus": 1}]),
        ),
        ("created_at", json!(201)),
        ("expected_start", json!(300)),
        ("expires_at", json!(200)),
        ("state", json!("pending")),
        ("id", json!("Hold 1")),
    ];
    for (field, value) in cases {
        let mut doc = wire();
        doc[field] = value.clone();
        assert!(
            serde_json::from_value::<Reservation>(doc).is_err(),
            "{field} = {value} accepted"
        );
    }
}

#[test]
fn lifecycle_of_a_hold() {
    let mut r = reservation(&[(4, 8)], (100, 200, 300));
    assert!(r.is_active_at(at(100)) && r.is_active_at(at(299)));
    // Past its deadline it no longer holds capacity, even before anyone
    // has marked it expired.
    assert!(!r.is_active_at(at(300)));
    assert_eq!(r.state(), ReservationState::Active);

    assert!(matches!(
        r.expire(at(299)),
        Err(ModelError::InvalidTransition { .. })
    ));
    r.expire(at(300)).unwrap();
    assert_eq!(r.state(), ReservationState::Expired);
    assert!(matches!(
        r.consume(),
        Err(ModelError::InvalidTransition { .. })
    ));
}

#[test]
fn backfill_window_round_trip_and_use() {
    let window = BackfillWindow {
        domain: DomainId::new(5),
        free_until: at(200),
        gpus: 8,
    };
    let wire = json!({"domain": 5, "free_until": 200, "gpus": 8});
    assert_eq!(serde_json::to_value(window).unwrap(), wire);
    assert_eq!(
        serde_json::from_value::<BackfillWindow>(wire).unwrap(),
        window
    );

    let ms = DurationMs::from_millis;
    assert!(
        window.admits(ms(50), at(150), 8),
        "ends exactly at free_until"
    );
    assert!(
        !window.admits(ms(51), at(150), 8),
        "ends one millisecond late"
    );
    assert!(!window.admits(ms(50), at(150), 9), "needs one GPU too many");
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

fn claim_entries() -> impl Strategy<Value = Vec<(u32, u32)>> {
    prop::collection::vec((0u32..8, prop_oneof![0u32..4, Just(u32::MAX)]), 0..6)
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Consume,
    Expire(u64),
    Cancel,
}

fn any_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        Just(Op::Consume),
        (0u64..40).prop_map(Op::Expire),
        Just(Op::Cancel)
    ]
}

proptest! {
    #[test]
    fn new_succeeds_iff_every_rule_holds(
        entries in claim_entries(),
        created in 0u64..5, start in 0u64..5, expires in 0u64..5,
    ) {
        let built: Result<Vec<DomainClaim>, _> =
            entries.iter().map(|&(d, g)| DomainClaim::new(DomainId::new(d), g)).collect();
        let no_zero = entries.iter().all(|&(_, g)| g > 0);
        prop_assert_eq!(built.is_ok(), no_zero);
        let Ok(built) = built else { return Ok(()); };

        let domains: BTreeSet<u32> = entries.iter().map(|&(d, _)| d).collect();
        let total: u64 = entries.iter().map(|&(_, g)| u64::from(g)).sum();
        let expected_ok = !entries.is_empty()
            && domains.len() == entries.len()
            && total <= u64::from(u32::MAX)
            && created <= start
            && start < expires;

        let result = Reservation::new(
            "r".parse().unwrap(), "w".parse().unwrap(), built,
            at(created), at(start), at(expires), ReservationState::Active,
        );
        prop_assert_eq!(result.is_ok(), expected_ok);
        if let Ok(r) = result {
            prop_assert_eq!(u64::from(r.total_gpus()), total);
            let stored: Vec<u32> = r.claims().iter().map(|c| c.domain().get()).collect();
            prop_assert_eq!(stored, domains.into_iter().collect::<Vec<_>>());
            let text = serde_json::to_string(&r).unwrap();
            prop_assert_eq!(serde_json::from_str::<Reservation>(&text).unwrap(), r);
        }
    }

    #[test]
    fn overlaps_is_symmetric_set_intersection(
        a in prop::collection::btree_set(0u32..12, 1..6),
        b in prop::collection::btree_set(0u32..12, 1..6),
    ) {
        let build = |domains: &BTreeSet<u32>| {
            let entries: Vec<(u32, u32)> = domains.iter().rev().map(|&d| (d, 1)).collect();
            reservation(&entries, (0, 0, 1))
        };
        let (ra, rb) = (build(&a), build(&b));
        let expected = a.intersection(&b).next().is_some();
        prop_assert_eq!(ra.overlaps(&rb), expected);
        prop_assert_eq!(rb.overlaps(&ra), expected);
        prop_assert!(ra.overlaps(&ra));
    }

    #[test]
    fn is_active_at_is_active_and_before_expiry(
        expires in 1u64..50, now in 0u64..60, cancelled in any::<bool>(),
    ) {
        let mut r = reservation(&[(0, 1)], (0, 0, expires));
        if cancelled {
            r.cancel().unwrap();
        }
        prop_assert_eq!(r.is_active_at(at(now)), !cancelled && now < expires);
    }

    #[test]
    fn a_reservation_changes_state_at_most_once(ops in prop::collection::vec(any_op(), 0..8)) {
        let expires = 20;
        let mut r = reservation(&[(0, 1)], (0, 10, expires));
        let mut settled: Option<ReservationState> = None;

        for op in ops {
            let before = r.state();
            let (result, target) = match op {
                Op::Consume => (r.consume(), ReservationState::Consumed),
                Op::Expire(now) => (r.expire(at(now)), ReservationState::Expired),
                Op::Cancel => (r.cancel(), ReservationState::Cancelled),
            };
            let allowed = settled.is_none()
                && match op {
                    Op::Expire(now) => now >= expires,
                    _ => true,
                };
            prop_assert_eq!(result.is_ok(), allowed, "{:?} from {}", op, before);
            match result {
                Ok(()) => {
                    prop_assert_eq!(r.state(), target);
                    settled = Some(target);
                }
                Err(err) => {
                    let is_transition = matches!(err, ModelError::InvalidTransition { .. });
                    prop_assert!(is_transition);
                    prop_assert_eq!(r.state(), before, "a failed move must change nothing");
                }
            }
            prop_assert_eq!(r.state().is_final(), settled.is_some());
        }
    }

    #[test]
    fn admits_agrees_with_wide_arithmetic(
        free_until in prop_oneof![0u64..100, Just(u64::MAX)],
        now in prop_oneof![0u64..100, Just(u64::MAX - 1), Just(u64::MAX)],
        runtime in prop_oneof![0u64..100, Just(u64::MAX)],
        free in 0u32..6, wanted in 0u32..6,
    ) {
        let window = BackfillWindow { domain: DomainId::new(0), free_until: at(free_until), gpus: free };
        let finish = u128::from(now) + u128::from(runtime);
        let expected = wanted <= free && finish <= u128::from(free_until);
        prop_assert_eq!(window.admits(DurationMs::from_millis(runtime), at(now), wanted), expected);
    }
}
