//! The decisions of a cycle: queue operations, commit units and the
//! output they come in.
//!
//! # Atomicity
//!
//! A decision changes the cluster and the queues together, and a
//! decision that cannot be carried out must change neither. The tests
//! below measure that:
//!
//! * **Queue operations.** A list of operations that uses every kind is
//!   broken in every way an operation can be refused, at every position
//!   in the list: fifteen refusals at fourteen positions. Whatever was
//!   applied before the refusal has to be undone exactly: the queues,
//!   the ledger and the history must equal what they were, field for
//!   field. The same is done to hundreds of random lists.
//! * **Commit units.** A unit whose deltas the cluster refuses, or
//!   whose queue operations are refused after its deltas were accepted,
//!   leaves the cluster and the queues as they were.
//! * **And when nothing is refused**, the result is exactly what
//!   applying the operations one by one through the admission crate's
//!   own interface gives.

mod common;

use std::collections::BTreeSet;
use std::time::Instant;

use common::{alloc_id, allocation, at, ms, qid, wid, Parts, Rng, H100, HOUR, MINUTE, NOW};
use topsched_admission::{
    AdmissionError, CheckState, PendingEntry, QueueState, QuotaLedger, RunningEntry, UsageHistory,
};
use topsched_cycle::decisions::{
    apply_queue_ops, CommitUnit, CycleMetrics, CycleOutput, DecisionKind, Notice, QueueOp,
};
use topsched_cycle::explain::DecisionRecord;
use topsched_cycle::inputs::CarryState;
use topsched_cycle::CycleError;
use topsched_index::{ClusterSnapshot, Delta, DeltaError, IndexError};
use topsched_model::allocation::AllocationState;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{GpuId, Revision, Timestamp};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};

/// The queues, the ledger and the history: what queue operations
/// change.
#[derive(Clone, Debug, PartialEq)]
struct Books {
    queues: QueueState,
    quota: QuotaLedger,
    history: UsageHistory,
}

impl Books {
    fn of(parts: &Parts) -> Self {
        Self {
            queues: parts.queue_state(),
            quota: parts.ledger(),
            history: parts.history(),
        }
    }

    fn apply(&mut self, ops: &[QueueOp], now: Timestamp) -> Result<(), CycleError> {
        apply_queue_ops(
            &mut self.queues,
            &mut self.quota,
            &mut self.history,
            ops,
            now,
        )
    }

    /// Applies `ops` one by one through the admission crate's own
    /// interface, with no undoing: what a correct application is
    /// measured against.
    fn apply_directly(&mut self, ops: &[QueueOp], now: Timestamp) -> Result<(), AdmissionError> {
        let mut charged_usage = false;
        for op in ops {
            match op {
                QueueOp::Submit(entry) => self.queues.submit(entry.clone())?,
                QueueOp::RecordAttempt {
                    workload,
                    trail,
                    at,
                } => self.queues.record_attempt(workload, trail.clone(), *at)?,
                QueueOp::Start { workload, running } => {
                    self.queues.start(workload, running.clone())?;
                }
                QueueOp::Finish { workload, at } => drop(self.queues.finish(workload, *at)?),
                QueueOp::Requeue { workload, at } => drop(self.queues.requeue(workload, *at)?),
                QueueOp::Withdraw { workload } => drop(self.queues.withdraw(workload)?),
                QueueOp::Resize { workload, gpus } => self.queues.set_held(workload, *gpus)?,
                QueueOp::SetCheck {
                    workload,
                    check,
                    state,
                } => self.queues.set_check(workload, check.clone(), *state)?,
                QueueOp::ChargeUsage {
                    queue,
                    model,
                    gpu_ms,
                } => {
                    if !self.quota.has_queue(queue) {
                        return Err(AdmissionError::UnknownQueue(queue.clone()));
                    }
                    if !charged_usage {
                        self.history.advance(now);
                        charged_usage = true;
                    }
                    self.history.charge(queue, model, *gpu_ms);
                }
                QueueOp::ChargeQuota { queue, model, gpus } => {
                    self.quota.charge(queue, model, *gpus)?;
                }
                QueueOp::ReleaseQuota { queue, model, gpus } => {
                    self.quota.release(queue, model, *gpus)?;
                }
            }
        }
        Ok(())
    }
}

fn trail(code: ReasonCode) -> ReasonTrail {
    ReasonTrail::from(vec![Reason::new(code)])
}

/// The entry `id` waits with in `parts`.
fn waiting(parts: &Parts, id: &str) -> PendingEntry {
    let entry = parts.pending.iter().find(|entry| entry.workload == wid(id));
    entry
        .unwrap_or_else(|| panic!("{id} does not wait"))
        .clone()
}

/// How `entry` would run if it started now on GPUs of its own.
fn starting(entry: &PendingEntry) -> RunningEntry {
    RunningEntry::starting(
        entry,
        alloc_id(entry.workload.as_str()),
        H100,
        entry.gpus,
        0,
        ms(MINUTE),
        at(NOW),
    )
}

/// Thirteen operations on the base fixture that use every kind of
/// operation and all go through, in this order.
fn good_ops(parts: &mut Parts) -> Vec<QueueOp> {
    let fresh = parts.add_spec("fresh-2", "a", "normal", 3);
    let p1 = waiting(parts, "p-1");
    let usage = |queue: &str, gpu_ms| QueueOp::ChargeUsage {
        queue: qid(queue),
        model: H100,
        gpu_ms,
    };
    let release = |queue: &str, gpus| QueueOp::ReleaseQuota {
        queue: qid(queue),
        model: H100,
        gpus,
    };
    let check = |state| QueueOp::SetCheck {
        workload: wid("fresh-2"),
        check: "budget".into(),
        state,
    };
    vec![
        QueueOp::Submit(fresh),
        check(CheckState::Pending),
        QueueOp::RecordAttempt {
            workload: wid("p-1"),
            trail: trail(ReasonCode::InsufficientCapacity),
            at: at(NOW - 1),
        },
        QueueOp::Start {
            workload: wid("p-1"),
            running: starting(&p1),
        },
        QueueOp::ChargeQuota {
            queue: qid("a"),
            model: H100,
            gpus: 2,
        },
        QueueOp::Finish {
            workload: wid("r-running"),
            at: at(NOW),
        },
        release("b", 4),
        usage("b", 4 * HOUR),
        QueueOp::Requeue {
            workload: wid("victim-1"),
            at: at(NOW),
        },
        release("b", 2),
        QueueOp::Withdraw {
            workload: wid("p-2"),
        },
        check(CheckState::Ready),
        usage("a", 1_000),
    ]
}

/// Operations that are refused whenever they come in [`good_ops`],
/// before, between or after them: one for every way an operation can
/// be refused.
fn bad_ops(parts: &Parts) -> Vec<(&'static str, QueueOp)> {
    let requester = waiting(parts, "requester");
    let start = |running: RunningEntry| QueueOp::Start {
        workload: wid("requester"),
        running,
    };
    let mut elsewhere = starting(&requester);
    elsewhere.queue = qid("b");
    let mut greedy = starting(&requester);
    greedy.borrowed = greedy.gpus + 1;
    // `r-bound` runs and `requester` waits from the first operation to
    // the last; nobody is called `nobody`, no queue `nowhere`.
    let r_bound = parts
        .running
        .iter()
        .find(|(e, _)| e.workload == wid("r-bound"));
    let quota = |queue: &str, model: GpuModel, gpus, charge: bool| {
        let (queue, model) = (qid(queue), model);
        match charge {
            true => QueueOp::ChargeQuota { queue, model, gpus },
            false => QueueOp::ReleaseQuota { queue, model, gpus },
        }
    };
    vec![
        (
            "submit a workload that runs",
            QueueOp::Submit(r_bound.unwrap().0.clone()),
        ),
        (
            "submit a workload that waits",
            QueueOp::Submit(requester.clone()),
        ),
        (
            "record an attempt for nobody",
            QueueOp::RecordAttempt {
                workload: wid("nobody"),
                trail: ReasonTrail::new(),
                at: at(NOW),
            },
        ),
        (
            "set a check of a workload that runs",
            QueueOp::SetCheck {
                workload: wid("r-bound"),
                check: "budget".into(),
                state: CheckState::Ready,
            },
        ),
        (
            "withdraw a workload that runs",
            QueueOp::Withdraw {
                workload: wid("r-bound"),
            },
        ),
        (
            "start nobody",
            QueueOp::Start {
                workload: wid("nobody"),
                running: starting(&requester),
            },
        ),
        ("start a workload in another queue", start(elsewhere)),
        (
            "start a workload as another",
            start(starting(&waiting(parts, "p-1"))),
        ),
        (
            "start a workload that borrowed more than it holds",
            start(greedy),
        ),
        (
            "finish a workload that waits",
            QueueOp::Finish {
                workload: wid("requester"),
                at: at(NOW),
            },
        ),
        (
            "requeue nobody",
            QueueOp::Requeue {
                workload: wid("nobody"),
                at: at(NOW),
            },
        ),
        (
            "charge usage to a queue that is not there",
            QueueOp::ChargeUsage {
                queue: qid("nowhere"),
                model: H100,
                gpu_ms: 1,
            },
        ),
        (
            "charge quota of a queue that is not there",
            quota("nowhere", H100, 1, true),
        ),
        (
            "charge more quota than there are numbers",
            quota("a", H100, u32::MAX, true),
        ),
        (
            "release quota that is not held",
            quota("a", GpuModel::B200, 1, false),
        ),
    ]
}

// ---------------------------------------------------------------------
// When nothing is refused
// ---------------------------------------------------------------------

#[test]
fn operations_that_go_through_do_what_the_admission_crate_does() {
    let mut parts = Parts::base();
    let ops = good_ops(&mut parts);
    let kinds: BTreeSet<&str> = ops.iter().map(QueueOp::kind).collect();
    assert_eq!(kinds.len(), 10, "every kind of operation is used");

    let before = Books::of(&parts);
    let mut applied = before.clone();
    assert_eq!(applied.apply(&ops, at(NOW)), Ok(()));
    let mut expected = before.clone();
    expected.apply_directly(&ops, at(NOW)).unwrap();
    assert_eq!(applied, expected);
    assert_ne!(applied, before);

    // What that comes to, spelled out.
    let Books {
        queues,
        quota,
        history,
    } = &applied;
    // `fresh-2` waits, with its check passed.
    let fresh = &queues.pending()[&wid("fresh-2")];
    assert_eq!(fresh.admission_checks["budget"], CheckState::Ready);
    // `p-1` was tried once and then started.
    assert!(queues.running().contains_key(&wid("p-1")));
    // `r-running` is gone; `victim-1` waits again, with the hour it
    // ran on 2 GPUs to its name; `p-2` was withdrawn.
    assert!(!queues.running().contains_key(&wid("r-running")));
    let victim = &queues.pending()[&wid("victim-1")];
    assert_eq!(victim.attained_gpu_ms, 2 * HOUR);
    assert_eq!(victim.pending_since, at(NOW));
    assert!(!queues.pending().contains_key(&wid("p-2")));
    // Queue a: 8 running + 2 charged. Queue b: 12 − 4 − 2.
    assert_eq!(quota.in_use(&qid("a"), &H100), 10);
    assert_eq!(quota.in_use(&qid("b"), &H100), 6);
    // The history was advanced to the time given, then charged.
    assert_eq!(history.last_update(), at(NOW));
    assert_eq!(history.decayed(&qid("b"), &H100), 4 * HOUR);
    assert_eq!(history.decayed(&qid("a"), &H100), 1_000);

    // Applied in two halves at the same time, the result is the same:
    // the second half finds the history already advanced.
    let mut halves = before.clone();
    halves.apply(&ops[..6], at(NOW)).unwrap();
    halves.apply(&ops[6..], at(NOW)).unwrap();
    assert_eq!(halves, applied);
}

#[test]
fn the_history_is_advanced_only_for_usage() {
    let mut parts = Parts::base();
    let ops = good_ops(&mut parts);
    let before = Books::of(&parts);
    assert_eq!(before.history.last_update(), at(NOW - MINUTE));
    // Operations that charge no usage leave the history alone, time
    // and all.
    let no_usage: Vec<QueueOp> = ops
        .iter()
        .filter(|op| op.kind() != "charge-usage")
        .cloned()
        .collect();
    let mut applied = before.clone();
    applied.apply(&no_usage, at(NOW)).unwrap();
    assert_eq!(applied.history, before.history);
    // No operations change nothing at all.
    let mut untouched = before.clone();
    untouched.apply(&[], at(NOW + HOUR)).unwrap();
    assert_eq!(untouched, before);
    // One charge advances it, once.
    let mut charged = before.clone();
    charged
        .apply(&[ops[7].clone(), ops[12].clone()], at(NOW))
        .unwrap();
    assert_eq!(charged.history.last_update(), at(NOW));
    assert_eq!(charged.queues, before.queues);
    assert_eq!(charged.quota, before.quota);
}

// ---------------------------------------------------------------------
// When something is refused: all or nothing
// ---------------------------------------------------------------------

#[test]
fn a_refused_operation_undoes_everything_before_it() {
    let mut parts = Parts::base();
    let good = good_ops(&mut parts);
    let bad = bad_ops(&parts);
    let before = Books::of(&parts);
    let mut checked = 0;
    for (what, refused) in &bad {
        // Before the first, between any two, and after the last.
        for position in 0..=good.len() {
            let mut ops = good.clone();
            ops.insert(position, refused.clone());
            let mut books = before.clone();
            let error = books.apply(&ops, at(NOW)).unwrap_err();
            // Everything that went before has been undone, exactly.
            assert_eq!(
                books.queues, before.queues,
                "{what} at {position}: the queues"
            );
            assert_eq!(
                books.quota, before.quota,
                "{what} at {position}: the ledger"
            );
            assert_eq!(
                books.history, before.history,
                "{what} at {position}: the history"
            );
            // The error says which operation and why.
            match &error {
                CycleError::Overflow(of) => assert_eq!(
                    (*what, *of),
                    ("charge more quota than there are numbers", "quota in use")
                ),
                CycleError::InconsistentInputs(text) => {
                    let prefix = format!("queue op {position} ({refused}): ");
                    assert!(text.starts_with(&prefix), "{what} at {position}: {text}");
                }
                other => panic!("{what} at {position}: {other:?}"),
            }
            // And the books are fit for use: the good operations still
            // go through, to the same end as if nothing had happened.
            books.apply(&good, at(NOW)).unwrap();
            let mut expected = before.clone();
            expected.apply_directly(&good, at(NOW)).unwrap();
            assert_eq!(books, expected, "{what} at {position}: afterwards");
            checked += 1;
        }
    }
    println!(
        "{} refusals at {} positions: {checked} lists rolled back, each to exactly the state before",
        bad.len(),
        good.len() + 1
    );
    assert_eq!((bad.len(), good.len() + 1, checked), (15, 14, 210));
}

#[test]
fn every_refusal_says_why() {
    let parts = Parts::base();
    let before = Books::of(&parts);
    let expected = [
        "queue op 0 (submit r-bound): workload r-bound is already pending or running",
        "queue op 0 (submit requester): workload requester is already pending or running",
        "queue op 0 (record-attempt nobody): unknown workload nobody",
        "queue op 0 (set-check r-bound): unknown workload r-bound",
        "queue op 0 (withdraw r-bound): unknown workload r-bound",
        "queue op 0 (start nobody): unknown workload nobody",
        "queue op 0 (start requester): inconsistent model: workload requester waits in queue a \
         and was started in queue b",
        "queue op 0 (start requester): inconsistent model: the running entry of workload p-1 was \
         given for workload requester",
        "queue op 0 (start requester): inconsistent model: workload requester borrowed 5 GPUs \
         and holds 4",
        "queue op 0 (finish requester): unknown workload requester",
        "queue op 0 (requeue nobody): unknown workload nobody",
        "queue op 0 (charge-usage nowhere): unknown queue nowhere",
        "queue op 0 (charge-quota nowhere): unknown queue nowhere",
        "arithmetic overflow while computing quota in use",
        "queue op 0 (release-quota a): invalid quantity for gpus: 1 (releases more than the \
         queue has in use)",
    ];
    for ((what, refused), expected) in bad_ops(&parts).iter().zip(expected) {
        let mut books = before.clone();
        let error = books
            .apply(std::slice::from_ref(refused), at(NOW))
            .unwrap_err();
        let text = error.to_string();
        let text = text.strip_prefix("inconsistent inputs: ").unwrap_or(&text);
        assert_eq!(text, expected, "{what}");
        assert_eq!(books, before, "{what}");
    }
}

#[test]
fn operations_on_one_workload_are_undone_together() {
    // One workload goes through four states in one list, and then the
    // list fails: it must come back as it was at the start, not as it
    // was at any point in between.
    let parts = Parts::base();
    let before = Books::of(&parts);
    let p1 = waiting(&parts, "p-1");
    let id = wid("p-1");
    let ops = vec![
        QueueOp::RecordAttempt {
            workload: id.clone(),
            trail: trail(ReasonCode::QuotaExceeded),
            at: at(NOW),
        },
        QueueOp::Start {
            workload: id.clone(),
            running: starting(&p1),
        },
        QueueOp::Requeue {
            workload: id.clone(),
            at: at(NOW + HOUR),
        },
        QueueOp::Withdraw {
            workload: id.clone(),
        },
        // Gone now: withdrawing it again is refused.
        QueueOp::Withdraw {
            workload: id.clone(),
        },
    ];
    let mut books = before.clone();
    let error = books.apply(&ops, at(NOW)).unwrap_err();
    assert_eq!(
        error,
        CycleError::InconsistentInputs("queue op 4 (withdraw p-1): unknown workload p-1".into())
    );
    assert_eq!(books, before);
    assert_eq!(books.queues.pending()[&id], p1);
    // Without the last, the list goes through and the workload is gone.
    books.apply(&ops[..4], at(NOW)).unwrap();
    assert!(!books.queues.pending().contains_key(&id));
    // A workload that did not exist before a failed list does not
    // exist after it.
    let mut parts = Parts::base();
    let fresh = parts.add_spec("fresh-2", "a", "normal", 3);
    let before = Books::of(&parts);
    let mut books = before.clone();
    let ops = [
        QueueOp::Submit(fresh.clone()),
        QueueOp::Start {
            workload: fresh.workload.clone(),
            running: starting(&fresh),
        },
        QueueOp::Finish {
            workload: wid("nobody"),
            at: at(NOW),
        },
    ];
    assert!(books.apply(&ops, at(NOW)).is_err());
    assert_eq!(books, before);
    assert_eq!(books.queues.pending_count(&qid("a")), 2);
}

/// A random operation on `books`, which may or may not go through.
fn random_op(parts: &Parts, books: &Books, rng: &mut Rng, counter: &mut u32) -> QueueOp {
    let pending: Vec<&PendingEntry> = books.queues.pending().values().collect();
    let running: Vec<&RunningEntry> = books.queues.running().values().collect();
    let some_pending = |rng: &mut Rng| {
        pending[rng.below(pending.len().max(1) as u32) as usize % pending.len().max(1)]
    };
    let queue = qid(rng.pick(&["a", "b"]));
    let nobody = wid("nobody");
    match rng.below(10) {
        0 => {
            *counter += 1;
            let mut entry = waiting(parts, "p-1");
            entry.workload = wid(&format!("new-{counter}"));
            entry.queue = queue;
            QueueOp::Submit(entry)
        }
        1 if !pending.is_empty() => QueueOp::RecordAttempt {
            workload: some_pending(rng).workload.clone(),
            trail: trail(ReasonCode::InsufficientCapacity),
            at: at(NOW + u64::from(rng.below(100))),
        },
        2 if !pending.is_empty() => {
            let entry = some_pending(rng);
            QueueOp::Start {
                workload: entry.workload.clone(),
                running: starting(entry),
            }
        }
        3 if !running.is_empty() => QueueOp::Finish {
            workload: rng.pick(&running).workload.clone(),
            at: at(NOW + u64::from(rng.below(HOUR as u32))),
        },
        4 if !running.is_empty() => QueueOp::Requeue {
            workload: rng.pick(&running).workload.clone(),
            at: at(NOW + u64::from(rng.below(HOUR as u32))),
        },
        5 if !pending.is_empty() => QueueOp::Withdraw {
            workload: some_pending(rng).workload.clone(),
        },
        6 if !pending.is_empty() => QueueOp::SetCheck {
            workload: some_pending(rng).workload.clone(),
            check: rng.pick(&["budget", "licence"]).into(),
            state: rng.pick(&[CheckState::Pending, CheckState::Ready, CheckState::Rejected]),
        },
        7 => QueueOp::ChargeUsage {
            queue,
            model: H100,
            gpu_ms: u64::from(rng.below(1_000_000)),
        },
        8 => QueueOp::ChargeQuota {
            queue,
            model: H100,
            gpus: rng.below(8),
        },
        9 => QueueOp::ReleaseQuota {
            queue,
            model: H100,
            // Now and then more than is held.
            gpus: rng.below(6),
        },
        // Nothing to pick from: an operation on nobody.
        _ => QueueOp::Withdraw { workload: nobody },
    }
}

#[test]
fn random_lists_apply_whole_or_not_at_all() {
    const LISTS: u32 = 400;
    let parts = Parts::base();
    let bad = bad_ops(&parts);
    let start = Books::of(&parts);
    let (mut whole, mut rolled_back, mut ops_applied, mut ops_undone) = (0u32, 0u32, 0u32, 0u32);
    let mut counter = 0;
    for index in 0..LISTS {
        let mut rng = Rng(0x0A70_3A1C_0000_0001 + u64::from(index));
        // Build a list of operations that go through, by trying random
        // ones against the admission crate itself.
        let mut shadow = start.clone();
        let mut ops = Vec::new();
        for _ in 0..40 {
            let op = random_op(&parts, &shadow, &mut rng, &mut counter);
            let mut next = start.clone();
            let mut longer = ops.clone();
            longer.push(op);
            if next.apply_directly(&longer, at(NOW)).is_ok() {
                shadow = next;
                ops = longer;
            }
        }
        assert!(ops.len() >= 10, "list {index} has {} operations", ops.len());

        // Whole: the same as one by one.
        let mut books = start.clone();
        books.apply(&ops, at(NOW)).unwrap();
        assert_eq!(books, shadow, "list {index}");
        whole += 1;
        ops_applied += ops.len() as u32;

        // Not at all: with a refusal put in at a random place.
        let position = rng.below(ops.len() as u32 + 1) as usize;
        let (what, refused) = &bad[rng.below(bad.len() as u32) as usize];
        // The fixture's refusals hold as long as the workloads they
        // rest on are where they were; skip the few lists that moved
        // them.
        let mut probe = start.clone();
        probe.apply_directly(&ops[..position], at(NOW)).unwrap();
        if probe
            .apply_directly(std::slice::from_ref(refused), at(NOW))
            .is_ok()
        {
            continue;
        }
        let mut broken = ops.clone();
        broken.insert(position, refused.clone());
        let mut books = start.clone();
        assert!(
            books.apply(&broken, at(NOW)).is_err(),
            "list {index}: {what}"
        );
        assert_eq!(books, start, "list {index}: {what} at {position}");
        rolled_back += 1;
        ops_undone += position as u32;
    }
    println!(
        "{whole} random lists ({ops_applied} operations) applied as the admission crate applies \
         them; {rolled_back} lists with a refusal rolled back exactly, undoing {ops_undone} \
         operations"
    );
    assert_eq!(whole, LISTS);
    assert!(rolled_back >= LISTS * 3 / 4, "only {rolled_back} rollbacks");
    assert!(ops_undone >= 2_000, "only {ops_undone} operations undone");
}

#[test]
fn undoing_costs_what_was_touched_not_what_is_there() {
    // 20 000 workloads wait. A list that touches three of them and
    // then fails is undone by putting those three back: 2 000 such
    // lists must take no time to speak of. Copying the queues to undo
    // them would take a thousand times longer.
    let mut parts = Parts::base();
    for index in 0..20_000u32 {
        parts.wait(&format!("bulk-{index:05}"), "a", "low", 1);
    }
    let mut books = Books::of(&parts);
    let before = books.clone();
    let p1 = waiting(&parts, "p-1");
    let ops = [
        QueueOp::Withdraw {
            workload: wid("bulk-00000"),
        },
        QueueOp::Start {
            workload: wid("p-1"),
            running: starting(&p1),
        },
        QueueOp::ChargeQuota {
            queue: qid("a"),
            model: H100,
            gpus: 2,
        },
        QueueOp::Finish {
            workload: wid("r-bound"),
            at: at(NOW),
        },
        QueueOp::Requeue {
            workload: wid("nobody"),
            at: at(NOW),
        },
    ];
    const LISTS: u32 = 2_000;
    let start = Instant::now();
    for _ in 0..LISTS {
        assert!(books.apply(&ops, at(NOW)).is_err());
    }
    let took = start.elapsed();
    assert_eq!(books, before);
    println!(
        "{LISTS} failed lists undone among {} waiting workloads in {took:?}: {:?} each",
        before.queues.pending().len(),
        took / LISTS
    );
    // About 85 ms in a debug build on the development machine.
    assert!(took.as_millis() < 3_000, "undoing took {took:?}");
}

// ---------------------------------------------------------------------
// Commit units
// ---------------------------------------------------------------------

/// A cluster, its books and the revision it is at.
struct Cluster {
    snapshot: ClusterSnapshot,
    books: Books,
}

impl Cluster {
    fn base() -> (Parts, Self) {
        let parts = Parts::base();
        let cluster = Self {
            snapshot: parts.snapshot(),
            books: Books::of(&parts),
        };
        (parts, cluster)
    }

    /// Commits `unit` at the next revision. On success the cluster
    /// moves on; on failure it is as it was.
    fn commit(&mut self, unit: &CommitUnit) -> Result<(), CycleError> {
        let revision = self.snapshot.revision().checked_next().unwrap();
        self.commit_at(unit, revision)
    }

    fn commit_at(&mut self, unit: &CommitUnit, revision: Revision) -> Result<(), CycleError> {
        let Books {
            queues,
            quota,
            history,
        } = &mut self.books;
        let next = unit.commit(&self.snapshot, queues, quota, history, revision, at(NOW))?;
        self.snapshot = next;
        Ok(())
    }

    /// The GPUs held, by allocation, and the revision: enough to tell
    /// whether the cluster changed.
    fn held(&self) -> (Revision, Vec<(String, AllocationState)>) {
        let allocations = self.snapshot.allocations();
        (
            self.snapshot.revision(),
            allocations
                .values()
                .map(|a| (a.id().to_string(), a.state()))
                .collect(),
        )
    }
}

/// The unit that places `p-1` on `gpus`: a new allocation, the
/// workload started, its queue charged.
fn place_p1(parts: &Parts, gpus: &[u32]) -> CommitUnit {
    let p1 = waiting(parts, "p-1");
    CommitUnit {
        seq: 0,
        workload: Some(wid("p-1")),
        kind: DecisionKind::Placed,
        deltas: vec![Delta::AddAllocation(allocation(
            "p-1",
            gpus,
            AllocationState::Committed,
        ))],
        queue_ops: vec![
            QueueOp::Start {
                workload: wid("p-1"),
                running: starting(&p1),
            },
            QueueOp::ChargeQuota {
                queue: qid("a"),
                model: H100,
                gpus: 2,
            },
        ],
        notices: Vec::new(),
    }
}

#[test]
fn a_unit_commits_its_deltas_and_its_queue_operations_together() {
    let (parts, mut cluster) = Cluster::base();
    let before = cluster.snapshot.clone();
    let free = before.free(parts.topology.root(), &H100);
    cluster.commit(&place_p1(&parts, &[24, 25])).unwrap();
    // The cluster: one more allocation, two GPUs fewer, one revision
    // on.
    let after = &cluster.snapshot;
    assert_eq!(after.revision(), Revision::new(42));
    assert_eq!(
        after.allocation(&alloc_id("p-1")).unwrap().state(),
        AllocationState::Committed
    );
    assert_eq!(after.free(parts.topology.root(), &H100), free - 2);
    assert!(after.check().is_empty());
    // The queues: the workload runs and its queue is charged.
    assert!(cluster.books.queues.running().contains_key(&wid("p-1")));
    assert_eq!(cluster.books.quota.in_use(&qid("a"), &H100), 10);
    // The snapshot the unit was applied to is what it was: a snapshot
    // never changes.
    assert_eq!(before.revision(), Revision::new(41));
    assert!(before.allocation(&alloc_id("p-1")).is_none());
}

#[test]
fn a_unit_whose_deltas_are_refused_changes_nothing() {
    let (parts, mut cluster) = Cluster::base();
    let books = cluster.books.clone();
    let held = cluster.held();
    // GPU 0 is held by `r-committed`.
    let error = cluster.commit(&place_p1(&parts, &[0, 24])).unwrap_err();
    assert!(
        matches!(
            &error,
            CycleError::Delta(DeltaError::Index(IndexError::GpuOccupied { gpu, .. }))
                if *gpu == GpuId::new(0)
        ),
        "{error:?}"
    );
    assert_eq!(cluster.books, books);
    assert_eq!(cluster.held(), held);

    // Two deltas of which the second is refused: the first is not
    // kept either.
    let mut unit = place_p1(&parts, &[24, 25]);
    unit.deltas.push(Delta::AddAllocation(allocation(
        "p-1",
        &[26, 27],
        AllocationState::Committed,
    )));
    let error = cluster.commit(&unit).unwrap_err();
    assert_eq!(
        error,
        CycleError::Delta(DeltaError::DuplicateAllocation(alloc_id("p-1")))
    );
    assert_eq!(cluster.books, books);
    assert_eq!(cluster.held(), held);

    // A revision that is not ahead of the cluster's.
    let unit = place_p1(&parts, &[24, 25]);
    for stale in [0, 40, 41] {
        let error = cluster.commit_at(&unit, Revision::new(stale)).unwrap_err();
        assert_eq!(
            error,
            CycleError::Delta(DeltaError::StaleRevision {
                have: Revision::new(41),
                got: Revision::new(stale),
            })
        );
        assert_eq!(cluster.books, books);
        assert_eq!(cluster.held(), held);
    }
    // After all that, the unit as it should be goes through.
    cluster.commit(&unit).unwrap();
    assert_eq!(cluster.snapshot.revision(), Revision::new(42));
}

#[test]
fn a_unit_whose_queue_operations_are_refused_changes_nothing() {
    let (parts, mut cluster) = Cluster::base();
    let books = cluster.books.clone();
    let held = cluster.held();
    let good = place_p1(&parts, &[24, 25]);
    let mut checked = 0;
    for (what, refused) in bad_ops(&parts) {
        for position in 0..=good.queue_ops.len() {
            let mut unit = good.clone();
            unit.queue_ops.insert(position, refused.clone());
            // The cluster would take the deltas: it is the queue
            // operations that are refused, after them.
            let error = cluster.commit(&unit).unwrap_err();
            assert!(
                matches!(
                    error,
                    CycleError::InconsistentInputs(_) | CycleError::Overflow(_)
                ),
                "{what}: {error:?}"
            );
            // The allocation the deltas added is nowhere: the cluster
            // is the one from before, at the revision from before.
            assert_eq!(cluster.held(), held, "{what} at {position}: the cluster");
            assert!(cluster.snapshot.allocation(&alloc_id("p-1")).is_none());
            assert_eq!(cluster.books, books, "{what} at {position}: the queues");
            checked += 1;
        }
    }
    println!("{checked} units with a refused queue operation left cluster and queues as they were");
    assert_eq!(checked, 15 * 3);
    // Nothing was half-done: the good unit commits, at the revision
    // the failed ones did not use up.
    cluster.commit(&good).unwrap();
    assert_eq!(cluster.snapshot.revision(), Revision::new(42));
    assert!(cluster.snapshot.check().is_empty());
}

#[test]
fn units_commit_in_order_and_each_builds_on_the_last() {
    let (parts, mut cluster) = Cluster::base();
    let place = place_p1(&parts, &[24, 25]);
    // The next unit moves the new allocation on: it needs the first.
    let advance = CommitUnit {
        seq: 1,
        workload: Some(wid("p-1")),
        kind: DecisionKind::LifecycleAdvanced,
        deltas: vec![Delta::SetAllocationState {
            id: alloc_id("p-1"),
            state: AllocationState::FabricReady,
        }],
        queue_ops: Vec::new(),
        notices: Vec::new(),
    };
    // A unit for the queues alone: no deltas, and still a revision.
    let note = CommitUnit {
        seq: 2,
        workload: Some(wid("p-2")),
        kind: DecisionKind::Pending,
        deltas: Vec::new(),
        queue_ops: vec![QueueOp::RecordAttempt {
            workload: wid("p-2"),
            trail: trail(ReasonCode::InsufficientCapacity),
            at: at(NOW),
        }],
        notices: Vec::new(),
    };

    // Out of order, the second is refused and changes nothing.
    let books = cluster.books.clone();
    let held = cluster.held();
    let error = cluster.commit(&advance).unwrap_err();
    assert_eq!(
        error,
        CycleError::Delta(DeltaError::UnknownAllocation(alloc_id("p-1")))
    );
    assert_eq!((cluster.held(), &cluster.books), (held, &books));

    // In order, all three go through, a revision each.
    for unit in [&place, &advance, &note] {
        cluster.commit(unit).unwrap();
    }
    assert_eq!(cluster.snapshot.revision(), Revision::new(44));
    assert_eq!(
        cluster
            .snapshot
            .allocation(&alloc_id("p-1"))
            .unwrap()
            .state(),
        AllocationState::FabricReady
    );
    assert_eq!(cluster.books.queues.pending()[&wid("p-2")].attempts, 1);
    assert!(cluster.snapshot.check().is_empty());
    // A unit committed twice is refused the second time, and the
    // first time stands.
    let books = cluster.books.clone();
    assert!(cluster.commit(&place).is_err());
    assert_eq!(cluster.books, books);
    assert_eq!(cluster.snapshot.revision(), Revision::new(44));
}

// ---------------------------------------------------------------------
// The vocabulary
// ---------------------------------------------------------------------

#[test]
fn queue_operations_round_trip_and_describe_themselves() {
    let mut parts = Parts::base();
    let ops = good_ops(&mut parts);
    let described: Vec<String> = ops.iter().map(ToString::to_string).collect();
    assert_eq!(
        described,
        [
            "submit fresh-2",
            "set-check fresh-2",
            "record-attempt p-1",
            "start p-1",
            "charge-quota a",
            "finish r-running",
            "release-quota b",
            "charge-usage b",
            "requeue victim-1",
            "release-quota b",
            "withdraw p-2",
            "set-check fresh-2",
            "charge-usage a",
        ]
    );
    for op in &ops {
        let json = serde_json::to_value(op).unwrap();
        // Serialized as `{"<kind>": …}`.
        assert_eq!(
            json.as_object().unwrap().keys().collect::<Vec<_>>(),
            [op.kind()]
        );
        assert_eq!(&serde_json::from_value::<QueueOp>(json).unwrap(), op);
        // About a workload or about a queue, never both or neither.
        assert_ne!(op.workload().is_some(), op.queue().is_some());
    }
    assert_eq!(
        serde_json::to_string(&ops[4]).unwrap(),
        r#"{"charge-quota":{"queue":"a","model":"h100-sxm","gpus":2}}"#
    );
}

#[test]
fn notices_round_trip() {
    let notices = [
        Notice::CheckpointRequested {
            workload: wid("victim-1"),
            deadline: at(NOW + MINUTE),
            reason: Reason::new(ReasonCode::PreemptionPending).with_detail("for requester"),
        },
        Notice::PreemptRequested {
            victim: wid("victim-1"),
            allocation: alloc_id("victim-1"),
            requester: wid("requester"),
            deadline: at(NOW + MINUTE),
        },
        Notice::ReleaseRequested {
            allocation: alloc_id("gone"),
        },
        Notice::RebindRequired {
            allocation: alloc_id("r-running"),
            added: vec![GpuId::new(30)],
            removed: vec![GpuId::new(12)],
        },
        Notice::ReservationCreated("rsv-big-1".parse().unwrap()),
        Notice::Warning {
            code: "unknown-allocation".into(),
            detail: "started: alloc-nobody".into(),
        },
    ];
    let mut names = BTreeSet::new();
    for notice in &notices {
        let json = serde_json::to_value(notice).unwrap();
        names.extend(json.as_object().unwrap().keys().cloned());
        assert_eq!(&serde_json::from_value::<Notice>(json).unwrap(), notice);
    }
    assert_eq!(
        names.into_iter().collect::<Vec<_>>(),
        [
            "checkpoint-requested",
            "preempt-requested",
            "rebind-required",
            "release-requested",
            "reservation-created",
            "warning",
        ]
    );
    assert_eq!(
        serde_json::to_string(&notices[4]).unwrap(),
        r#"{"reservation-created":"rsv-big-1"}"#
    );
}

#[test]
fn decision_kinds_have_stable_names() {
    let names: Vec<&str> = DecisionKind::ALL.iter().map(|kind| kind.as_str()).collect();
    assert_eq!(
        names,
        [
            "placed",
            "pending",
            "rejected",
            "reserved",
            "backfilled",
            "preemption-planned",
            "preemption-executed",
            "rolled-back",
            "released",
            "resized",
            "spare-swapped",
            "withdrawn",
            "lifecycle-advanced",
        ]
    );
    for kind in DecisionKind::ALL {
        assert_eq!(serde_json::to_value(kind).unwrap(), kind.as_str());
        assert_eq!(kind.to_string(), kind.as_str());
        let read: DecisionKind = serde_json::from_value(kind.as_str().into()).unwrap();
        assert_eq!(read, kind);
    }
    assert!(DecisionKind::ALL.is_sorted());
}

#[test]
fn metrics_count_work_by_phase() {
    let mut metrics = CycleMetrics::default();
    assert_eq!(metrics, CycleMetrics::default());
    metrics.charge("signals", 5);
    metrics.charge("placement", 1_000);
    metrics.charge("signals", 2);
    metrics.charge("idle", 0);
    assert_eq!(metrics.work_units, 1_007);
    assert_eq!(metrics.phase_work_units["signals"], 7);
    assert_eq!(metrics.phase_work_units["placement"], 1_000);
    // The phases add up to the whole.
    assert_eq!(
        metrics.phase_work_units.values().sum::<u64>(),
        metrics.work_units
    );
    // Counters stop at the top.
    metrics.charge("placement", u64::MAX);
    assert_eq!(metrics.work_units, u64::MAX);
    assert_eq!(metrics.phase_work_units["placement"], u64::MAX);
    metrics.placed = 3;
    let json = serde_json::to_value(&metrics).unwrap();
    assert_eq!(json["placed"], 3);
    assert_eq!(json["phase_work_units"]["signals"], 7);
    // Every counter is there.
    let fields: Vec<&String> = json.as_object().unwrap().keys().collect();
    assert_eq!(
        fields,
        [
            "admitted",
            "backfills",
            "pending",
            "phase_work_units",
            "placed",
            "preemptions_executed",
            "preemptions_planned",
            "rejected",
            "releases",
            "reservations",
            "resizes",
            "rollbacks",
            "signals_applied",
            "warnings",
            "work_units",
        ]
    );
}

#[test]
fn an_output_holds_units_and_records_that_fit_together() {
    const FINGERPRINT: u64 = 0x614C_9A47_ADC3_DBD6;
    let (parts, _) = Cluster::base();
    let record = |workload: &str, kind, reasons: Vec<Reason>| DecisionRecord {
        cycle: 7,
        revision: Revision::new(41),
        policy_fingerprint: FINGERPRINT,
        workload: Some(wid(workload)),
        kind,
        admission: Some("admitted".into()),
        scope: None,
        score: None,
        top_reasons: reasons,
        notes: vec![format!("{workload}: {kind}")],
    };
    let pending = CommitUnit {
        seq: 1,
        workload: Some(wid("p-2")),
        kind: DecisionKind::Pending,
        deltas: Vec::new(),
        queue_ops: Vec::new(),
        notices: vec![Notice::Warning {
            code: "note".into(),
            detail: "nothing fits".into(),
        }],
    };
    let output = CycleOutput {
        revision_base: Revision::new(41),
        units: vec![place_p1(&parts, &[24, 25]), pending],
        records: vec![
            record("p-1", DecisionKind::Placed, Vec::new()),
            record(
                "p-2",
                DecisionKind::Pending,
                vec![Reason::new(ReasonCode::InsufficientCapacity)],
            ),
        ],
        carry: CarryState {
            cycle_counter: 8,
            ..parts.carry.clone()
        },
        metrics: CycleMetrics::default(),
        policy_fingerprint: FINGERPRINT,
    };
    assert_eq!(output.validate(), Ok(()));
    // It serializes, fingerprint and all, and its units and records
    // read back.
    let json = serde_json::to_value(&output).unwrap();
    assert_eq!(json["revision_base"], 41);
    assert_eq!(json["policy_fingerprint"], FINGERPRINT);
    assert_eq!(json["carry"]["cycle_counter"], 8);
    let units: Vec<CommitUnit> = serde_json::from_value(json["units"].clone()).unwrap();
    assert_eq!(units, output.units);
    let records: Vec<DecisionRecord> = serde_json::from_value(json["records"].clone()).unwrap();
    assert_eq!(records, output.records);

    let refused = |change: fn(&mut CycleOutput), needle: &str| {
        let mut broken = output.clone();
        change(&mut broken);
        match broken.validate() {
            Err(CycleError::InconsistentInputs(text)) => {
                assert!(text.contains(needle), "{text}");
            }
            other => panic!("expected an inconsistency, got {other:?}"),
        }
    };
    // Units numbered out of line.
    refused(|o| o.units[1].seq = 5, "position 1 has number 5");
    refused(|o| o.units.swap(0, 1), "position 0 has number 1");
    refused(|o| drop(o.units.remove(0)), "position 0 has number 1");
    // Not one record per unit.
    refused(|o| drop(o.records.pop()), "1 records for 2 units");
    refused(|o| o.records.clear(), "0 records for 2 units");
    // A record of another kind or workload than its unit.
    refused(
        |o| o.records[0].kind = DecisionKind::Rejected,
        "record of unit 0",
    );
    refused(|o| o.records[0].workload = None, "record of unit 0");
    // A record made under another policy, or for another revision.
    refused(
        |o| o.records[1].policy_fingerprint += 1,
        "record of unit 1 is of another policy or revision",
    );
    refused(
        |o| o.records[0].revision = Revision::new(40),
        "record of unit 0 is of another policy or revision",
    );
    // A workload left waiting without a reason.
    refused(
        |o| o.records[1].top_reasons.clear(),
        "the pending record of workload p-2 carries no reason",
    );
    // No units and no records is an output too.
    let mut quiet = output.clone();
    quiet.units.clear();
    quiet.records.clear();
    assert_eq!(quiet.validate(), Ok(()));
}
