//! Decision records and the index that answers "why?".

mod common;

use std::collections::BTreeMap;

use common::wid;
use topsched_cycle::decisions::DecisionKind;
use topsched_cycle::explain::{top_reasons, DecisionRecord, ExplainIndex, MAX_TOP_REASONS};
use topsched_cycle::CycleError;
use topsched_model::ids::{DomainId, Revision};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_placement::{ScoreBreakdown, ScoreTerm};

fn record(
    cycle: u64,
    workload: Option<&str>,
    kind: DecisionKind,
    codes: &[ReasonCode],
) -> DecisionRecord {
    DecisionRecord {
        cycle,
        revision: Revision::new(cycle * 10),
        policy_fingerprint: 0xABCD,
        workload: workload.map(wid),
        kind,
        admission: None,
        scope: None,
        score: None,
        top_reasons: codes.iter().map(|&code| Reason::new(code)).collect(),
        notes: Vec::new(),
    }
}

use DecisionKind::{Pending, Placed, PreemptionPlanned, Rejected, Released, Reserved};
use ReasonCode::{InsufficientCapacity, NoNvlinkDomainFits, QuotaExceeded, ReservationHeld};

#[test]
fn a_record_round_trips_with_everything_in_it() {
    let mut score = ScoreBreakdown::new();
    score.add(ScoreTerm::Hops, 3, 2);
    let full = DecisionRecord {
        cycle: 7,
        revision: Revision::new(41),
        policy_fingerprint: u64::MAX,
        workload: Some(wid("train-1")),
        kind: Placed,
        admission: Some("admitted on h100-sxm, borrowing 4".into()),
        scope: Some(DomainId::new(3)),
        score: Some(score),
        top_reasons: vec![Reason::new(InsufficientCapacity)
            .in_domain(DomainId::new(2))
            .with_detail("tried first")],
        notes: vec!["placed on the second try".into()],
    };
    let json = serde_json::to_string(&full).unwrap();
    let back: DecisionRecord = serde_json::from_str(&json).unwrap();
    assert_eq!(back, full);
    let value = serde_json::to_value(&full).unwrap();
    assert_eq!(value["cycle"], 7);
    assert_eq!(value["revision"], 41);
    assert_eq!(value["policy_fingerprint"], u64::MAX);
    assert_eq!(value["workload"], "train-1");
    assert_eq!(value["kind"], "placed");
    assert_eq!(value["score"]["total"], 6);

    let bare = record(0, None, DecisionKind::LifecycleAdvanced, &[]);
    let back: DecisionRecord =
        serde_json::from_str(&serde_json::to_string(&bare).unwrap()).unwrap();
    assert_eq!(back, bare);
}

#[test]
fn pending_rejected_and_reserved_records_must_carry_a_reason() {
    for kind in DecisionKind::ALL {
        let needs = matches!(kind, Pending | Rejected | Reserved);
        assert_eq!(DecisionRecord::needs_reason(kind), needs, "{kind}");
        let without = record(1, Some("w"), kind, &[]);
        let with = record(1, Some("w"), kind, &[QuotaExceeded]);
        assert_eq!(with.validate(), Ok(()));
        match without.validate() {
            Ok(()) => assert!(!needs, "{kind} passed without a reason"),
            Err(CycleError::InconsistentInputs(text)) => {
                assert!(needs, "{kind}: {text}");
                assert_eq!(
                    text,
                    format!("the {kind} record of workload w carries no reason")
                );
            }
            Err(other) => panic!("{other:?}"),
        }
    }
    // About no workload, the message still says which record.
    let nobody = record(1, None, Pending, &[]);
    assert_eq!(
        nobody.validate(),
        Err(CycleError::InconsistentInputs(
            "a pending record carries no reason".into()
        ))
    );
    // More reasons than a record holds.
    let crowded = record(1, Some("w"), Pending, &[QuotaExceeded; MAX_TOP_REASONS + 1]);
    assert!(
        matches!(crowded.validate(), Err(CycleError::InconsistentInputs(text))
        if text.contains("carries 6 reasons; the most is 5"))
    );
    assert_eq!(
        record(1, Some("w"), Pending, &[QuotaExceeded; MAX_TOP_REASONS]).validate(),
        Ok(())
    );
}

#[test]
fn a_record_is_filed_under_its_first_reason() {
    assert_eq!(record(1, Some("w"), Placed, &[]).primary_reason(), None);
    assert_eq!(
        record(1, Some("w"), Pending, &[NoNvlinkDomainFits, QuotaExceeded]).primary_reason(),
        Some(NoNvlinkDomainFits)
    );
}

#[test]
fn the_top_reasons_of_a_trail_are_its_most_frequent() {
    assert!(top_reasons(&ReasonTrail::new()).is_empty());
    let mut trail = ReasonTrail::new();
    for code in ReasonCode::ALL.into_iter().take(8) {
        trail.push(Reason::new(code));
    }
    // One obstacle met again and again leads.
    for _ in 0..3 {
        trail.push(Reason::new(NoNvlinkDomainFits));
    }
    let top = top_reasons(&trail);
    assert_eq!(top.len(), MAX_TOP_REASONS);
    assert_eq!(top[0].code, NoNvlinkDomainFits);
    assert_eq!(
        top,
        trail
            .top(MAX_TOP_REASONS)
            .into_iter()
            .cloned()
            .collect::<Vec<_>>()
    );
}

#[test]
fn an_empty_index_knows_nothing() {
    let index = ExplainIndex::new();
    assert!(index.is_empty());
    assert_eq!(index.len(), 0);
    assert_eq!(index.why(&wid("w")), None);
    assert_eq!(index.latest_cycle(), None);
    assert!(index.pending_summary().is_empty());
    assert_eq!(index.records().len(), 0);
    assert_eq!(index, ExplainIndex::default());
}

#[test]
fn the_index_keeps_the_latest_record_of_every_workload() {
    let mut index = ExplainIndex::new();
    index.ingest(&[
        record(1, Some("a"), Pending, &[QuotaExceeded]),
        record(1, Some("b"), Pending, &[InsufficientCapacity]),
        record(1, None, DecisionKind::LifecycleAdvanced, &[]),
    ]);
    assert_eq!(index.len(), 2);
    assert_eq!(index.why(&wid("a")).unwrap().kind, Pending);
    assert_eq!(index.latest_cycle(), Some(1));

    index.ingest(&[record(2, Some("a"), Placed, &[])]);
    let why = index.why(&wid("a")).unwrap();
    assert_eq!((why.cycle, why.kind), (2, Placed));
    // Nothing was said about b in cycle 2: its record stands.
    assert_eq!(index.why(&wid("b")).unwrap().cycle, 1);
    assert_eq!(index.why(&wid("c")), None);

    // Several records of one cycle: the last given.
    index.ingest(&[
        record(3, Some("b"), Pending, &[InsufficientCapacity]),
        record(3, Some("b"), Reserved, &[ReservationHeld]),
    ]);
    assert_eq!(index.why(&wid("b")).unwrap().kind, Reserved);
    // An older record never replaces a newer one.
    index.ingest(&[record(2, Some("b"), Rejected, &[QuotaExceeded])]);
    assert_eq!(index.why(&wid("b")).unwrap().kind, Reserved);
    assert_eq!(index.latest_cycle(), Some(3));

    let kept: Vec<&str> = index
        .records()
        .map(|record| record.workload.as_ref().unwrap().as_str())
        .collect();
    assert_eq!(kept, ["a", "b"]);
}

#[test]
fn the_summary_counts_the_waiting_workloads_of_the_most_recent_cycle() {
    let summary = |index: &ExplainIndex| -> Vec<(ReasonCode, u32)> {
        index.pending_summary().into_iter().collect()
    };
    let mut index = ExplainIndex::new();
    index.ingest(&[
        record(
            1,
            Some("a"),
            Pending,
            &[QuotaExceeded, InsufficientCapacity],
        ),
        record(1, Some("b"), Pending, &[QuotaExceeded]),
        record(1, Some("c"), Reserved, &[ReservationHeld]),
        record(1, Some("d"), PreemptionPlanned, &[InsufficientCapacity]),
        // Not waiting: placed, refused for good, released.
        record(1, Some("e"), Placed, &[]),
        record(1, Some("f"), Rejected, &[QuotaExceeded]),
        record(1, Some("g"), Released, &[]),
    ]);
    // Each workload once, under its first reason.
    assert_eq!(
        summary(&index),
        [
            (QuotaExceeded, 2),
            (InsufficientCapacity, 1),
            (ReservationHeld, 1)
        ]
    );

    // A second decision about a workload in the same cycle replaces
    // the first in the count.
    index.ingest(&[record(1, Some("a"), Pending, &[NoNvlinkDomainFits])]);
    assert_eq!(
        summary(&index),
        [
            (QuotaExceeded, 1),
            (InsufficientCapacity, 1),
            (NoNvlinkDomainFits, 1),
            (ReservationHeld, 1)
        ]
    );
    index.ingest(&[record(1, Some("b"), Placed, &[])]);
    assert_eq!(
        summary(&index),
        [
            (InsufficientCapacity, 1),
            (NoNvlinkDomainFits, 1),
            (ReservationHeld, 1)
        ]
    );

    // A newer cycle starts the count afresh; the records stay.
    index.ingest(&[record(2, Some("z"), Pending, &[QuotaExceeded])]);
    assert_eq!(summary(&index), [(QuotaExceeded, 1)]);
    assert_eq!(index.why(&wid("c")).unwrap().kind, Reserved);
    assert_eq!(index.len(), 8);
    // Records of an older cycle do not count, new workload or not.
    index.ingest(&[record(1, Some("late"), Pending, &[InsufficientCapacity])]);
    assert_eq!(summary(&index), [(QuotaExceeded, 1)]);
    assert_eq!(index.why(&wid("late")).unwrap().cycle, 1);
    // A cycle with nothing waiting has an empty summary.
    index.ingest(&[record(3, None, DecisionKind::LifecycleAdvanced, &[])]);
    assert!(index.pending_summary().is_empty());
    assert_eq!(index.latest_cycle(), Some(3));
}

#[test]
fn ingesting_twice_changes_nothing() {
    let records = [
        record(4, Some("a"), Pending, &[QuotaExceeded]),
        record(4, Some("b"), Reserved, &[ReservationHeld]),
        record(4, Some("a"), Pending, &[InsufficientCapacity]),
        record(4, Some("c"), Placed, &[]),
    ];
    let mut once = ExplainIndex::new();
    once.ingest(&records);
    let mut twice = once.clone();
    twice.ingest(&records);
    assert_eq!(twice, once);
    assert_eq!(
        once.pending_summary(),
        BTreeMap::from([(InsufficientCapacity, 1), (ReservationHeld, 1)])
    );
    // In pieces or whole: the same index.
    let mut pieces = ExplainIndex::new();
    for record in &records {
        pieces.ingest(std::slice::from_ref(record));
    }
    assert_eq!(pieces, once);
}

#[test]
fn a_forgotten_workload_is_gone_from_the_index_and_the_count() {
    let mut index = ExplainIndex::new();
    index.ingest(&[
        record(1, Some("old"), Pending, &[QuotaExceeded]),
        record(2, Some("a"), Pending, &[QuotaExceeded]),
        record(2, Some("b"), Pending, &[QuotaExceeded]),
    ]);
    assert_eq!(
        index.pending_summary(),
        BTreeMap::from([(QuotaExceeded, 2)])
    );
    let gone = index.forget(&wid("a")).unwrap();
    assert_eq!(gone.cycle, 2);
    assert_eq!(index.why(&wid("a")), None);
    assert_eq!(
        index.pending_summary(),
        BTreeMap::from([(QuotaExceeded, 1)])
    );
    // One of an older cycle was not counted to begin with.
    index.forget(&wid("old")).unwrap();
    assert_eq!(
        index.pending_summary(),
        BTreeMap::from([(QuotaExceeded, 1)])
    );
    index.forget(&wid("b")).unwrap();
    assert!(index.pending_summary().is_empty());
    assert!(index.is_empty());
    assert_eq!(index.forget(&wid("b")), None);
}

#[test]
fn the_summary_always_equals_a_recount() {
    // Against a model that recounts from the records kept.
    let kinds = [
        Pending,
        Reserved,
        PreemptionPlanned,
        Placed,
        Rejected,
        Released,
    ];
    let codes = [
        QuotaExceeded,
        InsufficientCapacity,
        NoNvlinkDomainFits,
        ReservationHeld,
    ];
    let names = ["a", "b", "c", "d", "e"];
    let mut rng = common::Rng(0x5EED);
    for _ in 0..200 {
        let mut index = ExplainIndex::new();
        let mut cycle = 1u64;
        for _ in 0..40 {
            if rng.chance(20) {
                cycle += 1;
            }
            if rng.chance(10) {
                index.forget(&wid(rng.pick(&names)));
            } else {
                let at = if rng.chance(10) {
                    cycle.saturating_sub(1).max(1)
                } else {
                    cycle
                };
                let kind = rng.pick(&kinds);
                let reasons: &[ReasonCode] =
                    if rng.chance(15) && !DecisionRecord::needs_reason(kind) {
                        &[]
                    } else {
                        &[rng.pick(&codes)]
                    };
                let workload = if rng.chance(10) {
                    None
                } else {
                    Some(rng.pick(&names))
                };
                index.ingest(&[record(at, workload, kind, reasons)]);
            }
            let mut recount: BTreeMap<ReasonCode, u32> = BTreeMap::new();
            for kept in index.records() {
                let waits = matches!(kept.kind, Pending | Reserved | PreemptionPlanned);
                if waits && Some(kept.cycle) == index.latest_cycle() {
                    if let Some(code) = kept.primary_reason() {
                        *recount.entry(code).or_insert(0) += 1;
                    }
                }
            }
            assert_eq!(index.pending_summary(), recount);
        }
    }
}
