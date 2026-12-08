//! Integration and property tests for `reasons`.

use std::collections::BTreeMap;
use std::str::FromStr;

use proptest::prelude::*;
use serde_json::json;

use topsched_model::error::ModelError;
use topsched_model::ids::DomainId;
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::topology::TopologyLevel;

/// The public contract: one line per code. Never edit an existing line.
const PINNED: [(ReasonCode, &str); 15] = [
    (ReasonCode::QuotaExceeded, "QUOTA_EXCEEDED"),
    (ReasonCode::InsufficientCapacity, "INSUFFICIENT_CAPACITY"),
    (ReasonCode::NoNvlinkDomainFits, "NO_NVLINK_DOMAIN_FITS"),
    (
        ReasonCode::RailAlignmentImpossible,
        "RAIL_ALIGNMENT_IMPOSSIBLE",
    ),
    (ReasonCode::OversubscriptionLimit, "OVERSUBSCRIPTION_LIMIT"),
    (ReasonCode::BandwidthExceeded, "BANDWIDTH_EXCEEDED"),
    (ReasonCode::HealthExcluded, "HEALTH_EXCLUDED"),
    (ReasonCode::PlaneUnavailable, "PLANE_UNAVAILABLE"),
    (
        ReasonCode::ConstraintUnsatisfiable,
        "CONSTRAINT_UNSATISFIABLE",
    ),
    (ReasonCode::IsolationUnavailable, "ISOLATION_UNAVAILABLE"),
    (ReasonCode::ReservationHeld, "RESERVATION_HELD"),
    (ReasonCode::PreemptionPending, "PREEMPTION_PENDING"),
    (ReasonCode::AwaitingCheckpoint, "AWAITING_CHECKPOINT"),
    (ReasonCode::AdmissionCheckPending, "ADMISSION_CHECK_PENDING"),
    (ReasonCode::TimeBudgetExceeded, "TIME_BUDGET_EXCEEDED"),
];

#[test]
fn every_reason_code_string_is_pinned() {
    assert_eq!(
        PINNED.map(|(code, _)| code),
        ReasonCode::ALL,
        "a code is missing from the table"
    );
    for (code, text) in PINNED {
        assert_eq!(code.as_str(), text);
        assert_eq!(code.to_string(), text);
        assert_eq!(ReasonCode::from_str(text).unwrap(), code);
        // The serialized form is the same string.
        assert_eq!(serde_json::to_value(code).unwrap(), json!(text));
        assert_eq!(
            serde_json::from_value::<ReasonCode>(json!(text)).unwrap(),
            code
        );
    }
}

#[test]
fn reason_code_strings_are_distinct_screaming_snake_case() {
    let mut seen = std::collections::BTreeSet::new();
    for code in ReasonCode::ALL {
        let text = code.as_str();
        assert!(seen.insert(text), "{text} is used twice");
        assert!(
            text.split('_')
                .all(|word| !word.is_empty() && word.chars().all(|c| c.is_ascii_uppercase())),
            "{text} is not SCREAMING_SNAKE_CASE"
        );
    }
}

#[test]
fn unknown_codes_are_rejected() {
    for bad in [
        "",
        "quota_exceeded",
        "QuotaExceeded",
        "QUOTA-EXCEEDED",
        "QUOTA_EXCEEDED ",
    ] {
        assert!(
            matches!(
                ReasonCode::from_str(bad),
                Err(ModelError::InvalidId {
                    kind: "ReasonCode",
                    ..
                })
            ),
            "{bad:?}"
        );
        assert!(
            serde_json::from_value::<ReasonCode>(json!(bad)).is_err(),
            "{bad:?}"
        );
    }
}

#[test]
fn reason_wire_format() {
    let reason = Reason::new(ReasonCode::NoNvlinkDomainFits)
        .at_level(TopologyLevel::NvlinkDomain)
        .in_domain(DomainId::new(4))
        .with_detail("needs 8, has 6")
        .with_count(3);
    let wire = json!({
        "code": "NO_NVLINK_DOMAIN_FITS",
        "level": "nvlink-domain",
        "domain": 4,
        "detail": "needs 8, has 6",
        "count": 3,
    });
    assert_eq!(serde_json::to_value(&reason).unwrap(), wire);
    assert_eq!(serde_json::from_value::<Reason>(wire).unwrap(), reason);

    let minimal: Reason =
        serde_json::from_value(json!({"code": "QUOTA_EXCEEDED", "count": 1})).unwrap();
    assert_eq!(minimal, Reason::new(ReasonCode::QuotaExceeded));
}

#[test]
fn trail_is_a_json_array_and_merges_when_read() {
    let mut trail = ReasonTrail::new();
    assert!(trail.is_empty());
    trail.push(Reason::new(ReasonCode::HealthExcluded).with_count(2));
    trail.push(Reason::new(ReasonCode::QuotaExceeded));
    trail.push(Reason::new(ReasonCode::HealthExcluded));
    assert_eq!(trail.len(), 2);

    let wire = serde_json::to_value(&trail).unwrap();
    assert_eq!(
        wire,
        json!([
            {"code": "HEALTH_EXCLUDED", "level": null, "domain": null, "detail": "", "count": 3},
            {"code": "QUOTA_EXCEEDED", "level": null, "domain": null, "detail": "", "count": 1},
        ])
    );
    assert_eq!(serde_json::from_value::<ReasonTrail>(wire).unwrap(), trail);

    // A document with repeated keys cannot produce a trail that breaks the
    // one-entry-per-key rule.
    let repeated = json!([
        {"code": "QUOTA_EXCEEDED", "count": 1},
        {"code": "QUOTA_EXCEEDED", "count": 4},
        {"code": "QUOTA_EXCEEDED", "domain": 1, "count": 1},
    ]);
    let merged: ReasonTrail = serde_json::from_value(repeated).unwrap();
    let counts: Vec<u32> = merged.reasons().iter().map(|r| r.count).collect();
    assert_eq!(counts, [5, 1]);
}

#[test]
fn top_of_a_scheduling_trail() {
    let mut trail = ReasonTrail::new();
    for domain in [4, 5, 4, 4] {
        trail.push(
            Reason::new(ReasonCode::NoNvlinkDomainFits)
                .at_level(TopologyLevel::NvlinkDomain)
                .in_domain(DomainId::new(domain)),
        );
    }
    trail.push(Reason::new(ReasonCode::HealthExcluded).with_count(2));
    trail.push(Reason::new(ReasonCode::InsufficientCapacity));

    let top: Vec<_> = trail
        .top(2)
        .into_iter()
        .map(|r| (r.code, r.domain.map(DomainId::get), r.count))
        .collect();
    assert_eq!(
        top,
        [
            (ReasonCode::NoNvlinkDomainFits, Some(4), 3),
            (ReasonCode::HealthExcluded, None, 2),
        ]
    );
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

type Key = (ReasonCode, Option<TopologyLevel>, Option<DomainId>);

fn key(reason: &Reason) -> Key {
    (reason.code, reason.level, reason.domain)
}

fn any_reason() -> impl Strategy<Value = Reason> {
    (
        prop::sample::select(ReasonCode::ALL[..4].to_vec()),
        prop::option::of(prop::sample::select(TopologyLevel::ALL[..2].to_vec())),
        prop::option::of((0u32..2).prop_map(DomainId::new)),
        "[a-c]{0,2}",
        prop_oneof![0u32..5, Just(u32::MAX)],
    )
        .prop_map(|(code, level, domain, detail, count)| Reason {
            code,
            level,
            domain,
            detail,
            count,
        })
}

proptest! {
    #[test]
    fn as_str_and_from_str_are_inverse(code in prop::sample::select(ReasonCode::ALL.to_vec())) {
        prop_assert_eq!(code.as_str().parse::<ReasonCode>().unwrap(), code);
    }

    #[test]
    fn from_str_accepts_exactly_the_pinned_strings(s in "[A-Z_]{0,24}|[a-zA-Z_ -]{0,24}") {
        let expected = PINNED.iter().find(|(_, text)| *text == s).map(|(code, _)| *code);
        prop_assert_eq!(s.parse::<ReasonCode>().ok(), expected);
    }

    #[test]
    fn push_keeps_one_entry_per_key_with_summed_counts(
        reasons in prop::collection::vec(any_reason(), 0..24),
    ) {
        let trail: ReasonTrail = reasons.iter().cloned().collect();

        // Reference: sum per key, first detail and first-seen order.
        let mut order: Vec<Key> = Vec::new();
        let mut sums: BTreeMap<Key, (u64, String)> = BTreeMap::new();
        for reason in &reasons {
            let k = key(reason);
            match sums.get_mut(&k) {
                Some((sum, _)) => *sum += u64::from(reason.count),
                None => {
                    order.push(k);
                    sums.insert(k, (u64::from(reason.count), reason.detail.clone()));
                }
            }
        }

        prop_assert_eq!(trail.len(), order.len());
        prop_assert_eq!(trail.is_empty(), reasons.is_empty());
        prop_assert_eq!(trail.reasons().iter().map(key).collect::<Vec<_>>(), order);
        for entry in trail.reasons() {
            let (sum, detail) = &sums[&key(entry)];
            prop_assert_eq!(u64::from(entry.count), (*sum).min(u64::from(u32::MAX)));
            prop_assert_eq!(&entry.detail, detail);
        }

        // Reading it back changes nothing.
        let text = serde_json::to_string(&trail).unwrap();
        prop_assert_eq!(serde_json::from_str::<ReasonTrail>(&text).unwrap(), trail);
    }

    #[test]
    fn top_returns_the_highest_counts_in_order(
        reasons in prop::collection::vec(any_reason(), 0..24), n in 0usize..10,
    ) {
        let trail: ReasonTrail = reasons.into_iter().collect();
        let top = trail.top(n);

        prop_assert_eq!(top.len(), n.min(trail.len()));
        prop_assert!(top.windows(2).all(|w| w[0].count >= w[1].count));

        // The counts returned are the n largest counts in the trail.
        let mut all: Vec<u32> = trail.reasons().iter().map(|r| r.count).collect();
        all.sort_unstable_by(|a, b| b.cmp(a));
        all.truncate(n);
        prop_assert_eq!(top.iter().map(|r| r.count).collect::<Vec<_>>(), all);

        // Ties keep push order.
        let position = |r: &Reason| trail.reasons().iter().position(|x| x == r).unwrap();
        prop_assert!(top
            .windows(2)
            .all(|w| w[0].count > w[1].count || position(w[0]) < position(w[1])));
    }
}
