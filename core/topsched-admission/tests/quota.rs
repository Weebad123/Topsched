//! The quota ledger and the cohort view over it.

mod common;

use common::{
    demand, h100_queue, pending, qid, queue, quota, registry, run, Rng, Spec, B200, H100,
};
use topsched_admission::{AdmissionError, CohortView, QueueRegistry, QueueState, QuotaLedger};
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;

/// Queue `a`: 8 H100 guaranteed of 16, and up to 4 B200. Queue `b`: up
/// to 8 H100, none guaranteed.
fn two_queues() -> QueueRegistry {
    registry(vec![
        queue("a", 1, quota(&[(H100, 8)], &[(H100, 16), (B200, 4)]), None),
        h100_queue("b", 1, 0, 8, None),
    ])
}

// ---------------------------------------------------------------------
// QuotaLedger
// ---------------------------------------------------------------------

#[test]
fn a_new_ledger_holds_the_quotas_and_nothing_in_use() {
    let ledger = QuotaLedger::new(&two_queues());
    let (a, b) = (qid("a"), qid("b"));
    assert!(ledger.has_queue(&a) && !ledger.has_queue(&qid("z")));
    assert_eq!(
        (ledger.guaranteed(&a, &H100), ledger.limit(&a, &H100)),
        (8, 16)
    );
    assert_eq!(
        (ledger.guaranteed(&a, &B200), ledger.limit(&a, &B200)),
        (0, 4)
    );
    assert_eq!(
        (ledger.guaranteed(&b, &H100), ledger.limit(&b, &H100)),
        (0, 8)
    );
    assert_eq!(ledger.in_use(&a, &H100), 0);
    assert_eq!(ledger.guaranteed_headroom(&a, &H100), 8);
    assert!(ledger.usage(&a).is_empty());
    // A model the queue has no limit for, and a queue nobody knows.
    assert_eq!(ledger.limit(&b, &B200), 0);
    assert_eq!(ledger.limit(&qid("z"), &H100), 0);
    assert_eq!(ledger.in_use(&qid("z"), &H100), 0);
    assert_eq!(ledger.guaranteed_headroom(&qid("z"), &H100), 0);
}

#[test]
fn charging_and_releasing_move_in_use() {
    let mut ledger = QuotaLedger::new(&two_queues());
    let a = qid("a");
    ledger.charge(&a, &H100, 6).unwrap();
    ledger.charge(&a, &B200, 2).unwrap();
    assert_eq!(ledger.in_use(&a, &H100), 6);
    assert_eq!(ledger.guaranteed_headroom(&a, &H100), 2);
    assert_eq!(ledger.usage(&a), demand(&[(H100, 6), (B200, 2)]));
    assert_eq!(
        ledger.usage_of(&a).collect::<Vec<_>>(),
        [(&H100, 6), (&B200, 2)]
    );
    // Above the guarantee the headroom is zero, not negative.
    ledger.charge(&a, &H100, 6).unwrap();
    assert_eq!(ledger.guaranteed_headroom(&a, &H100), 0);
    ledger.release(&a, &H100, 12).unwrap();
    ledger.release(&a, &B200, 2).unwrap();
    assert_eq!(ledger, QuotaLedger::new(&two_queues()));
    // The other queue was never touched.
    assert_eq!(ledger.in_use(&qid("b"), &H100), 0);
}

#[test]
fn the_limit_is_asked_about_not_enforced() {
    let mut ledger = QuotaLedger::new(&two_queues());
    let (a, b) = (qid("a"), qid("b"));
    assert!(ledger.within_limit(&a, &H100, 16));
    assert!(!ledger.within_limit(&a, &H100, 17));
    assert!(ledger.within_limit(&a, &H100, 0));
    ledger.charge(&a, &H100, 10).unwrap();
    assert!(ledger.within_limit(&a, &H100, 6));
    assert!(!ledger.within_limit(&a, &H100, 7));
    // No limit for the model: not even one GPU. Asking for none is fine.
    assert!(!ledger.within_limit(&b, &B200, 1));
    assert!(ledger.within_limit(&b, &B200, 0));
    // A queue nobody knows may use nothing.
    assert!(!ledger.within_limit(&qid("z"), &H100, 0));
    assert!(!ledger.within_limit(&a, &H100, u32::MAX));

    // The book records what is held even beyond the limit, and on a
    // model without one, so that it stays true.
    ledger.charge(&a, &H100, 20).unwrap();
    ledger.charge(&b, &B200, 3).unwrap();
    assert_eq!(
        (ledger.in_use(&a, &H100), ledger.in_use(&b, &B200)),
        (30, 3)
    );
    assert!(!ledger.within_limit(&a, &H100, 0));
    assert_eq!(ledger.limit(&b, &B200), 0);
}

#[test]
fn bad_charges_and_releases_change_nothing() {
    let mut ledger = QuotaLedger::new(&two_queues());
    let a = qid("a");
    ledger.charge(&a, &H100, 5).unwrap();
    let before = ledger.clone();

    let nobody = qid("z");
    let unknown = Err(AdmissionError::UnknownQueue(nobody.clone()));
    assert_eq!(ledger.charge(&nobody, &H100, 1), unknown);
    assert_eq!(ledger.release(&nobody, &H100, 1), unknown);
    assert_eq!(
        ledger.charge(&a, &H100, u32::MAX - 4),
        Err(AdmissionError::Overflow("quota in use"))
    );
    for (model, gpus) in [(H100, 6), (B200, 1), (GpuModel::B300, 1)] {
        let err = ledger.release(&a, &model, gpus).unwrap_err();
        assert!(
            matches!(
                err,
                AdmissionError::Model(ModelError::InvalidQuantity { field: "gpus", .. })
            ),
            "{err:?}"
        );
    }
    assert_eq!(ledger, before);
    // The largest charge that fits, and charges and releases of nothing.
    ledger.charge(&a, &H100, u32::MAX - 5).unwrap();
    assert_eq!(ledger.in_use(&a, &H100), u32::MAX);
    ledger.charge(&a, &GpuModel::B300, 0).unwrap();
    ledger.release(&a, &GpuModel::B300, 0).unwrap();
    assert_eq!(ledger.usage(&a), demand(&[(H100, u32::MAX)]));
}

#[test]
fn rebuilding_recounts_from_what_runs() {
    let queues = two_queues();
    let mut state = QueueState::new();
    let mut expected = QuotaLedger::new(&queues);
    for (id, queue, gpus) in [
        ("w1", "a", 4),
        ("w2", "a", 3),
        ("w3", "b", 5),
        ("w4", "b", 2),
    ] {
        let spec = Spec {
            queue,
            gpus,
            ..Spec::default()
        };
        let entry = pending(id, &spec, &queues);
        state.submit(entry.clone()).unwrap();
        // w4 stays pending and is charged nothing.
        if id != "w4" {
            state
                .start(&entry.workload.clone(), run(&entry, 0))
                .unwrap();
            expected.charge(&entry.queue, &H100, gpus).unwrap();
        }
    }
    // A ledger with stale numbers comes out right.
    let mut ledger = QuotaLedger::new(&queues);
    ledger.charge(&qid("a"), &B200, 3).unwrap();
    ledger.charge(&qid("b"), &H100, 1).unwrap();
    ledger.rebuild(&state).unwrap();
    assert_eq!(ledger, expected);
    assert_eq!(ledger.in_use(&qid("a"), &H100), 7);
    assert_eq!(ledger.in_use(&qid("b"), &H100), 5);
    assert_eq!(ledger.in_use(&qid("a"), &B200), 0);
    // Quotas are kept.
    assert_eq!(ledger.limit(&qid("a"), &H100), 16);
    // Rebuilding twice changes nothing more.
    ledger.rebuild(&state).unwrap();
    assert_eq!(ledger, expected);

    // A running workload of a queue the ledger does not have: refused,
    // and the ledger is as it was.
    let mut smaller = QuotaLedger::new(&registry(vec![h100_queue("a", 1, 8, 16, None)]));
    smaller.charge(&qid("a"), &H100, 1).unwrap();
    let before = smaller.clone();
    assert_eq!(
        smaller.rebuild(&state),
        Err(AdmissionError::UnknownQueue(qid("b")))
    );
    assert_eq!(smaller, before);
}

#[test]
fn incremental_charges_agree_with_a_rebuild() {
    let queues = registry(vec![
        h100_queue("a", 1, 8, 64, None),
        h100_queue("b", 1, 8, 64, None),
        h100_queue("c", 1, 8, 64, None),
    ]);
    let mut rng = Rng(0xC0FF_EE00);
    let mut state = QueueState::new();
    let mut ledger = QuotaLedger::new(&queues);
    for step in 0..2_000u32 {
        if rng.chance(55) {
            let spec = Spec {
                queue: rng.pick(&["a", "b", "c"]),
                gpus: 1 + rng.below(3),
                ..Spec::default()
            };
            let entry = pending(&format!("w{step}"), &spec, &queues);
            state.submit(entry.clone()).unwrap();
            state
                .start(&entry.workload.clone(), run(&entry, 0))
                .unwrap();
            ledger.charge(&entry.queue, &H100, entry.gpus).unwrap();
        } else if let Some(id) = state.running().keys().nth(rng.below(7) as usize).cloned() {
            let ended = if rng.chance(50) {
                state.finish(&id, common::at(1)).unwrap().entry
            } else {
                let ended = state.requeue(&id, common::at(1)).unwrap();
                state.withdraw(&id).unwrap();
                ended
            };
            ledger
                .release(&ended.queue, &ended.model, ended.gpus)
                .unwrap();
        }
        if step % 50 == 0 {
            let mut recounted = QuotaLedger::new(&queues);
            recounted.rebuild(&state).unwrap();
            assert_eq!(ledger, recounted, "step {step}");
        }
    }
    assert!(state.running().len() > 20);
}

// ---------------------------------------------------------------------
// CohortView
// ---------------------------------------------------------------------

/// A cohort `pool` of three queues guaranteed 8, 8 and 16 H100s, each
/// allowed up to 24; and a queue `solo` in no cohort.
fn pool() -> QueueRegistry {
    registry(vec![
        h100_queue("a", 1, 8, 24, Some("pool")),
        h100_queue("b", 1, 8, 24, Some("pool")),
        h100_queue("c", 1, 16, 24, Some("pool")),
        h100_queue("solo", 1, 8, 24, None),
    ])
}

fn charged(queues: &QueueRegistry, usage: &[(&str, u32)]) -> QuotaLedger {
    let mut ledger = QuotaLedger::new(queues);
    for &(queue, gpus) in usage {
        ledger.charge(&qid(queue), &H100, gpus).unwrap();
    }
    ledger
}

#[test]
fn lendable_is_the_unused_guarantees_and_borrowed_the_excess() {
    let queues = pool();
    // a uses 3 of its 8, b uses 12 (4 borrowed), c uses nothing.
    let ledger = charged(&queues, &[("a", 3), ("b", 12)]);
    let view = CohortView::new(&queues, &ledger);
    // 5 from a, none from b, 16 from c.
    assert_eq!(view.lendable("pool", &H100), 21);
    assert_eq!(view.borrowed(&qid("a"), &H100), 0);
    assert_eq!(view.borrowed(&qid("b"), &H100), 4);
    assert_eq!(view.borrowed(&qid("c"), &H100), 0);
    // 21 lendable, 4 of them lent out already: 32 guaranteed − 15 used.
    assert_eq!(view.available("pool", &H100), 17);
    assert_eq!(view.borrowers_of("pool", &H100), [qid("b")]);

    // Another model, a cohort nobody is in, a queue nobody knows.
    assert_eq!(view.lendable("pool", &B200), 0);
    assert_eq!(view.lendable("nowhere", &H100), 0);
    assert_eq!(view.available("nowhere", &H100), 0);
    assert!(view.borrowers_of("nowhere", &H100).is_empty());
    assert!(view.borrowers_of("pool", &B200).is_empty());
    assert_eq!(view.borrowed(&qid("z"), &H100), 0);
}

#[test]
fn borrowers_are_listed_sorted() {
    let queues = pool();
    let ledger = charged(&queues, &[("c", 17), ("a", 9), ("b", 8)]);
    let view = CohortView::new(&queues, &ledger);
    // b is exactly at its guarantee: not a borrower.
    assert_eq!(view.borrowers_of("pool", &H100), [qid("a"), qid("c")]);
    // Nothing is left to lend, and two GPUs more are held than are
    // guaranteed: available stops at zero.
    assert_eq!(view.lendable("pool", &H100), 0);
    assert_eq!(view.available("pool", &H100), 0);
}

#[test]
fn a_queue_may_take_what_its_guarantee_or_its_cohort_covers() {
    let queues = pool();
    let ledger = charged(&queues, &[("a", 3), ("b", 12)]);
    let view = CohortView::new(&queues, &ledger);
    let can = |queue: &str, n| view.can_borrow(&qid(queue), &H100, n);

    // a has 5 of its guarantee left and the cohort 17 to lend, 5 of
    // which are a's own: up to 17 in all.
    assert!(can("a", 5));
    assert!(can("a", 17));
    assert!(!can("a", 18));
    // b is past its guarantee: everything more is borrowed. 12 would fit
    // its limit of 24, and the cohort has 17: the limit decides.
    assert!(can("b", 12));
    assert!(!can("b", 13));
    // c could take all 17 by the cohort; so can it by its limit.
    assert!(can("c", 17));
    assert!(!can("c", 18));
    // Taking nothing is always possible within the limit.
    assert!(can("a", 0) && can("b", 0));

    // A queue in no cohort has its own guarantee and no more.
    assert!(can("solo", 8));
    assert!(!can("solo", 9));
    // No limit for the model, or no such queue.
    assert!(!view.can_borrow(&qid("a"), &B200, 1));
    assert!(!view.can_borrow(&qid("z"), &H100, 0));
}

#[test]
fn a_guarantee_can_be_used_though_the_cohort_is_overdrawn() {
    // The cohort holds 32 GPUs of 32 guaranteed: b has borrowed the 8
    // that a does not use and 8 of c's. Nothing can be borrowed, but
    // a's own guarantee is a's, and c's is c's.
    let queues = pool();
    let ledger = charged(&queues, &[("b", 24), ("c", 8)]);
    let view = CohortView::new(&queues, &ledger);
    assert_eq!(view.available("pool", &H100), 0);
    assert!(view.can_borrow(&qid("a"), &H100, 8));
    assert!(!view.can_borrow(&qid("a"), &H100, 9));
    assert!(view.can_borrow(&qid("c"), &H100, 8));
    assert!(!view.can_borrow(&qid("c"), &H100, 9));
    assert!(!view.can_borrow(&qid("b"), &H100, 1));
}

#[test]
fn a_lender_can_reclaim_what_others_borrowed_of_its_guarantee() {
    let queues = pool();
    // b borrowed 4 and c 2; a uses 3 of its 8.
    let ledger = charged(&queues, &[("a", 3), ("b", 12), ("c", 18)]);
    let view = CohortView::new(&queues, &ledger);
    // a has 5 unused and others hold 6 borrowed: 5.
    assert_eq!(view.reclaimable_for(&qid("a"), &H100), 5);
    // Borrowers have no unused guarantee to reclaim for.
    assert_eq!(view.reclaimable_for(&qid("b"), &H100), 0);
    assert_eq!(view.reclaimable_for(&qid("c"), &H100), 0);

    // With less borrowed than a has unused, the borrowing is the bound.
    let ledger = charged(&queues, &[("b", 10)]);
    let view = CohortView::new(&queues, &ledger);
    assert_eq!(view.reclaimable_for(&qid("a"), &H100), 2);
    assert_eq!(view.reclaimable_for(&qid("c"), &H100), 2);
    // Nobody borrowed: nothing to reclaim. No cohort: nothing either.
    let ledger = charged(&queues, &[("b", 8), ("solo", 2)]);
    let view = CohortView::new(&queues, &ledger);
    assert_eq!(view.reclaimable_for(&qid("a"), &H100), 0);
    assert_eq!(view.reclaimable_for(&qid("solo"), &H100), 0);
    assert_eq!(view.reclaimable_for(&qid("z"), &H100), 0);
}

#[test]
fn borrowing_by_the_rule_never_overdraws_a_cohort() {
    // Random takes and releases, each take allowed by `can_borrow`.
    // A take that borrows never leaves the cohort above the 32 GPUs it
    // is guaranteed; no queue goes over its limit; and when guaranteed
    // takes have put the cohort above 32, nothing more can be borrowed.
    let queues = pool();
    let members = ["a", "b", "c"];
    let guaranteed = |queue: &str| if queue == "c" { 16 } else { 8 };
    let mut ledger = QuotaLedger::new(&queues);
    let mut rng = Rng(0xB0_4407);
    let (mut borrowing, mut own, mut refused, mut overdrawn) = (0u32, 0u32, 0u32, 0u32);
    for _ in 0..5_000 {
        let name = rng.pick(&members);
        let queue = qid(name);
        let n = 1 + rng.below(6);
        if rng.chance(60) {
            let covered = n <= ledger.guaranteed_headroom(&queue, &H100);
            if CohortView::new(&queues, &ledger).can_borrow(&queue, &H100, n) {
                ledger.charge(&queue, &H100, n).unwrap();
                let used: u32 = members.iter().map(|q| ledger.in_use(&qid(q), &H100)).sum();
                if covered {
                    own += 1;
                    assert!(ledger.in_use(&queue, &H100) <= guaranteed(name));
                } else {
                    borrowing += 1;
                    assert!(used <= 32, "borrowing left the cohort at {used} of 32");
                }
            } else {
                // Its own guarantee is never refused.
                assert!(!covered, "{name} was refused {n} GPUs of its guarantee");
                refused += 1;
            }
        } else {
            let n = n.min(ledger.in_use(&queue, &H100));
            ledger.release(&queue, &H100, n).unwrap();
        }
        let view = CohortView::new(&queues, &ledger);
        let used: u32 = members.iter().map(|q| ledger.in_use(&qid(q), &H100)).sum();
        // available = guaranteed − used, stopping at zero.
        assert_eq!(view.available("pool", &H100), 32u32.saturating_sub(used));
        if used > 32 {
            overdrawn += 1;
            // Lenders took their guarantees back on paper: there is
            // something to reclaim, and nothing to borrow.
            assert!(members
                .iter()
                .any(|q| view.reclaimable_for(&qid(q), &H100) > 0
                    || view.borrowed(&qid(q), &H100) > 0));
            for q in members {
                let headroom = ledger.guaranteed_headroom(&qid(q), &H100);
                assert!(!view.can_borrow(&qid(q), &H100, headroom + 1));
            }
        }
        for q in members {
            assert!(ledger.in_use(&qid(q), &H100) <= 24);
        }
    }
    println!("{borrowing} borrowing takes, {own} within the guarantee, {refused} refused, {overdrawn} steps overdrawn");
    assert!(borrowing > 300 && own > 300 && refused > 300 && overdrawn > 50);
}
