//! When cycles run: each rule of the trigger policy by itself, and
//! then all of them at once over random histories.

use proptest::prelude::*;

use topsched_engine::config::CycleTiming;
use topsched_engine::snapshot_feed::MirrorChange;
use topsched_engine::topsched_core::prelude::{DurationMs, Revision, Timestamp};
use topsched_engine::triggers::{TriggerPolicy, TriggerReason};

const INTERVAL: u64 = 1_000;
const GAP: u64 = 50;
const RETRIES: u32 = 3;

fn at(millis: u64) -> Timestamp {
    Timestamp::from_millis(millis)
}

fn timing(interval: u64, min_gap: u64, max_conflict_retries: u32) -> CycleTiming {
    CycleTiming {
        interval: DurationMs::from_millis(interval),
        min_gap: DurationMs::from_millis(min_gap),
        max_conflict_retries,
    }
}

fn policy() -> TriggerPolicy {
    TriggerPolicy::new(&timing(INTERVAL, GAP, RETRIES))
}

/// A policy whose first cycle, the one that starts at once, has run at
/// time zero.
fn started() -> TriggerPolicy {
    let mut triggers = policy();
    assert_eq!(triggers.should_run(at(0)), Some(TriggerReason::Timer));
    triggers.on_cycle_finished(at(1), false);
    triggers
}

fn change(set: impl FnOnce(&mut MirrorChange)) -> MirrorChange {
    let mut change = MirrorChange::none(Revision::new(7));
    change.events = 1;
    set(&mut change);
    change
}

fn new_work() -> MirrorChange {
    change(|change| change.new_pending = 1)
}

// ---------------------------------------------------------------------
// The rules, one at a time
// ---------------------------------------------------------------------

#[test]
fn the_defaults_are_the_configured_timing() {
    let triggers = TriggerPolicy::new(&CycleTiming::default());
    assert_eq!(triggers.last_start(), None);
    assert!(!triggers.is_waiting());
    assert_eq!(triggers.waiting_since(), None);
    assert_eq!((triggers.cycles(), triggers.idle_cycles()), (0, 0));
    assert_eq!(triggers.conflict_streak(), 0);
}

#[test]
fn the_first_cycle_starts_at_once() {
    for now in [0, 1, 123_456, u64::MAX] {
        let mut triggers = policy();
        assert_eq!(triggers.next_wakeup(at(now)), at(now));
        assert_eq!(triggers.should_run(at(now)), Some(TriggerReason::Timer));
        assert_eq!(triggers.last_start(), Some(at(now)));
        assert_eq!(triggers.cycles(), 1);
    }
}

#[test]
fn with_nothing_waiting_a_cycle_starts_every_interval() {
    let mut triggers = started();
    for now in [1, GAP, GAP + 1, INTERVAL / 2, INTERVAL - 1] {
        assert_eq!(triggers.should_run(at(now)), None, "at {now}");
        assert_eq!(triggers.next_wakeup(at(now)), at(INTERVAL));
    }
    assert_eq!(
        triggers.should_run(at(INTERVAL)),
        Some(TriggerReason::Timer)
    );
    // Counted from when the cycle started, not from when it was due.
    let mut late = started();
    assert_eq!(
        late.should_run(at(INTERVAL + 300)),
        Some(TriggerReason::Timer)
    );
    assert_eq!(late.next_wakeup(at(INTERVAL + 301)), at(2 * INTERVAL + 300));
    // Nor from when it finished.
    late.on_cycle_finished(at(INTERVAL + 900), true);
    assert_eq!(late.next_wakeup(at(INTERVAL + 901)), at(2 * INTERVAL + 300));
}

#[test]
fn whatever_waits_starts_a_cycle_but_never_within_the_gap() {
    type Tell = fn(&mut TriggerPolicy, Timestamp);
    let cases: [(Tell, TriggerReason); 4] = [
        (|t, now| t.on_manual(now), TriggerReason::Manual),
        (|t, now| t.on_signal(now), TriggerReason::Signal),
        (
            |t, now| t.on_change(&new_work(), now),
            TriggerReason::Change,
        ),
        (|t, now| t.on_conflict(now), TriggerReason::ConflictRetry),
    ];
    for (tell, reason) in cases {
        // Told within the gap: held back to its end, to the
        // millisecond.
        let mut triggers = started();
        tell(&mut triggers, at(10));
        assert!(triggers.is_waiting());
        assert_eq!(triggers.waiting_since(), Some(at(10)));
        for now in [10, 11, GAP - 1] {
            assert_eq!(triggers.should_run(at(now)), None, "{reason} at {now}");
            assert_eq!(triggers.next_wakeup(at(now)), at(GAP));
        }
        assert_eq!(triggers.should_run(at(GAP)), Some(reason));
        assert!(!triggers.is_waiting());
        assert_eq!(triggers.waiting_since(), None);
        // Answered: nothing more until the interval.
        assert_eq!(triggers.should_run(at(2 * GAP)), None);
        assert_eq!(triggers.next_wakeup(at(2 * GAP)), at(GAP + INTERVAL));

        // Told after the gap: at once.
        let mut triggers = started();
        tell(&mut triggers, at(400));
        assert_eq!(triggers.next_wakeup(at(400)), at(400));
        assert_eq!(triggers.should_run(at(400)), Some(reason));
    }
}

#[test]
fn the_gap_holds_back_the_very_trigger_that_would_be_most_urgent() {
    // A storm of everything, every millisecond: cycles still start no
    // closer together than the gap.
    let mut triggers = policy();
    let mut starts = Vec::new();
    for now in 0..2_000 {
        triggers.on_manual(at(now));
        triggers.on_signal(at(now));
        triggers.on_change(&new_work(), at(now));
        if triggers.should_run(at(now)).is_some() {
            starts.push(now);
            triggers.on_cycle_finished(at(now), true);
        }
    }
    assert_eq!(starts.len(), 2_000 / GAP as usize);
    assert!(
        starts.windows(2).all(|pair| pair[1] - pair[0] == GAP),
        "{starts:?}"
    );
}

#[test]
fn only_a_change_that_wants_a_cycle_waits() {
    let wanted: [(&str, MirrorChange); 6] = [
        ("new work", change(|c| c.new_pending = 3)),
        ("room", change(|c| c.released_gpus = 8)),
        ("health", change(|c| c.health_changed = true)),
        ("lifecycle", change(|c| c.signals_relevant = true)),
        ("to be reloaded", change(|c| c.needs_reload = true)),
        ("reloaded", change(|c| c.reloaded = true)),
    ];
    for (what, change) in wanted {
        assert!(change.wants_cycle(), "{what}");
        let mut triggers = started();
        triggers.on_change(&change, at(100));
        assert_eq!(
            triggers.should_run(at(100)),
            Some(TriggerReason::Change),
            "{what}"
        );
    }

    // Records written again, the leader key renewed, a progress
    // notification: the mirror moved, and no cycle could decide
    // anything new.
    let unwanted = [
        MirrorChange::none(Revision::new(9)),
        change(|c| c.events = 250),
        change(|c| c.leader_changed = true),
    ];
    for change in unwanted {
        assert!(!change.wants_cycle(), "{change:?}");
        let mut triggers = started();
        triggers.on_change(&change, at(100));
        assert!(!triggers.is_waiting());
        assert_eq!(triggers.should_run(at(100)), None);
        assert_eq!(triggers.next_wakeup(at(100)), at(INTERVAL));
    }
}

#[test]
fn several_triggers_are_one_run_named_by_precedence() {
    type Tell = fn(&mut TriggerPolicy);
    let tells: [(TriggerReason, Tell); 4] = [
        (TriggerReason::Manual, |t| t.on_manual(at(100))),
        (TriggerReason::ConflictRetry, |t| t.on_conflict(at(100))),
        (TriggerReason::Signal, |t| t.on_signal(at(100))),
        (TriggerReason::Change, |t| t.on_change(&new_work(), at(100))),
    ];
    assert_eq!(
        TriggerReason::BY_PRECEDENCE,
        [
            TriggerReason::Manual,
            TriggerReason::ConflictRetry,
            TriggerReason::Signal,
            TriggerReason::Change,
            TriggerReason::Timer
        ]
    );
    // Every subset of the four, told in both orders, at a time when
    // the timer is due as well.
    for subset in 1u32..16 {
        for reversed in [false, true] {
            let mut triggers = started();
            let mut chosen: Vec<usize> = (0..4).filter(|bit| subset & (1 << bit) != 0).collect();
            let first = tells[chosen[0]].0;
            if reversed {
                chosen.reverse();
            }
            for &index in &chosen {
                (tells[index].1)(&mut triggers);
                // Told twice is told once.
                (tells[index].1)(&mut triggers);
            }
            let cycles = triggers.cycles();
            assert_eq!(
                triggers.should_run(at(INTERVAL)),
                Some(first),
                "{subset:04b}"
            );
            assert_eq!(triggers.cycles(), cycles + 1);
            // One run answered them all.
            assert!(!triggers.is_waiting());
            triggers.on_cycle_finished(at(INTERVAL + 1), true);
            assert_eq!(
                triggers.should_run(at(INTERVAL + GAP)),
                None,
                "{subset:04b}"
            );
            assert_eq!(
                triggers.next_wakeup(at(INTERVAL + GAP)),
                at(2 * INTERVAL),
                "{subset:04b}"
            );
        }
    }
}

#[test]
fn the_oldest_trigger_says_since_when_something_waits() {
    let mut triggers = started();
    triggers.on_signal(at(20));
    triggers.on_manual(at(30));
    triggers.on_change(&new_work(), at(25));
    assert_eq!(triggers.waiting_since(), Some(at(20)));
    // A change that wants nothing does not start the wait.
    let mut idle = started();
    idle.on_change(&MirrorChange::none(Revision::new(1)), at(5));
    assert_eq!(idle.waiting_since(), None);
}

// ---------------------------------------------------------------------
// Conflicts
// ---------------------------------------------------------------------

/// Runs the cycle that should start at `now`, in which a commit
/// conflicts, and returns why it started.
fn conflicting_cycle(triggers: &mut TriggerPolicy, now: u64) -> Option<TriggerReason> {
    let reason = triggers.should_run(at(now))?;
    triggers.on_conflict(at(now + 1));
    triggers.on_cycle_finished(at(now + 2), true);
    Some(reason)
}

#[test]
fn a_conflict_is_retried_at_the_gap_a_limited_number_of_times_in_a_row() {
    let mut triggers = started();
    triggers.on_conflict(at(10));
    let mut now = GAP;
    // Every retry conflicts again.
    for retry in 1..=RETRIES {
        assert_eq!(triggers.next_wakeup(at(now - 1)), at(now));
        assert_eq!(
            conflicting_cycle(&mut triggers, now),
            Some(TriggerReason::ConflictRetry),
            "retry {retry}"
        );
        assert_eq!(triggers.conflict_streak(), retry);
        now += GAP;
    }
    // The row is full: the conflict still waits, but for the interval.
    assert!(triggers.is_waiting());
    assert_eq!(triggers.should_run(at(now)), None);
    let last_start = now - GAP;
    assert_eq!(triggers.next_wakeup(at(now)), at(last_start + INTERVAL));
    assert_eq!(triggers.should_run(at(last_start + INTERVAL - 1)), None);
    // The cycle at the interval decides it again, as a timer cycle,
    // and if that conflicts too it is the interval once more.
    assert_eq!(
        conflicting_cycle(&mut triggers, last_start + INTERVAL),
        Some(TriggerReason::Timer)
    );
    assert_eq!(triggers.conflict_streak(), RETRIES);
    let start = last_start + INTERVAL;
    assert_eq!(triggers.should_run(at(start + GAP)), None);
    assert_eq!(triggers.next_wakeup(at(start + GAP)), at(start + INTERVAL));
}

#[test]
fn a_cycle_without_a_conflict_ends_the_row() {
    let mut triggers = started();
    triggers.on_conflict(at(10));
    let mut now = GAP;
    for _ in 0..RETRIES - 1 {
        conflicting_cycle(&mut triggers, now);
        now += GAP;
    }
    assert_eq!(triggers.conflict_streak(), RETRIES - 1);
    // The last retry allowed goes through.
    assert_eq!(
        triggers.should_run(at(now)),
        Some(TriggerReason::ConflictRetry)
    );
    assert_eq!(triggers.conflict_streak(), RETRIES);
    triggers.on_cycle_finished(at(now + 5), true);
    assert_eq!(triggers.conflict_streak(), 0);
    assert!(!triggers.is_waiting());

    // A new conflict has the whole row of retries again.
    triggers.on_conflict(at(now + 10));
    now += GAP;
    for retry in 1..=RETRIES {
        assert_eq!(
            conflicting_cycle(&mut triggers, now),
            Some(TriggerReason::ConflictRetry)
        );
        assert_eq!(triggers.conflict_streak(), retry);
        now += GAP;
    }
    assert_eq!(triggers.should_run(at(now)), None);
}

#[test]
fn a_cycle_started_by_something_else_while_a_conflict_waits_counts_as_its_retry() {
    let mut triggers = started();
    triggers.on_conflict(at(10));
    triggers.on_manual(at(11));
    // Named for the manual request; the conflict is decided again by
    // the same cycle, and that counts in the row.
    assert_eq!(triggers.should_run(at(GAP)), Some(TriggerReason::Manual));
    assert_eq!(triggers.conflict_streak(), 1);
    assert!(!triggers.is_waiting());
}

#[test]
fn an_exhausted_conflict_does_not_hold_back_other_triggers() {
    let mut triggers = started();
    triggers.on_conflict(at(10));
    let mut now = GAP;
    for _ in 0..RETRIES {
        conflicting_cycle(&mut triggers, now);
        now += GAP;
    }
    assert_eq!(triggers.should_run(at(now)), None);
    // A signal arrives: a cycle starts for it at once, and the waiting
    // conflict rides along without adding to the row.
    triggers.on_signal(at(now));
    assert_eq!(triggers.should_run(at(now)), Some(TriggerReason::Signal));
    assert_eq!(triggers.conflict_streak(), RETRIES);
    assert!(!triggers.is_waiting());
    triggers.on_cycle_finished(at(now + 1), true);
    assert_eq!(triggers.conflict_streak(), 0);
}

#[test]
fn with_no_retries_allowed_a_conflict_waits_for_the_interval() {
    let mut triggers = TriggerPolicy::new(&timing(INTERVAL, GAP, 0));
    assert_eq!(triggers.should_run(at(0)), Some(TriggerReason::Timer));
    triggers.on_conflict(at(5));
    triggers.on_cycle_finished(at(6), true);
    assert_eq!(triggers.should_run(at(GAP)), None);
    assert_eq!(triggers.next_wakeup(at(GAP)), at(INTERVAL));
    assert_eq!(
        triggers.should_run(at(INTERVAL)),
        Some(TriggerReason::Timer)
    );
    assert_eq!(triggers.conflict_streak(), 0);
}

#[test]
fn several_conflicts_in_one_cycle_are_one() {
    let mut triggers = started();
    assert_eq!(
        triggers.should_run(at(INTERVAL)),
        Some(TriggerReason::Timer)
    );
    for unit in 0..5 {
        triggers.on_conflict(at(INTERVAL + unit));
    }
    triggers.on_cycle_finished(at(INTERVAL + 10), true);
    assert_eq!(
        triggers.should_run(at(INTERVAL + GAP)),
        Some(TriggerReason::ConflictRetry)
    );
    assert_eq!(triggers.conflict_streak(), 1);
    triggers.on_cycle_finished(at(INTERVAL + GAP + 1), true);
    assert_eq!(triggers.should_run(at(INTERVAL + 2 * GAP)), None);
}

// ---------------------------------------------------------------------
// Finishing, and edges
// ---------------------------------------------------------------------

#[test]
fn a_cycle_that_had_work_starts_no_other_by_itself() {
    // A full cluster with workloads waiting decides something in every
    // cycle. That must not make the scheduler spin at the gap.
    let mut triggers = started();
    let mut starts = vec![0];
    for now in 1..=5 * INTERVAL {
        if triggers.should_run(at(now)).is_some() {
            starts.push(now);
            triggers.on_cycle_finished(at(now + 30), true);
        }
    }
    assert_eq!(starts, [0, 1_000, 2_000, 3_000, 4_000, 5_000]);
    assert_eq!(triggers.cycles(), 6);
    // The first, in `started`, was idle; the others had work.
    assert_eq!(triggers.idle_cycles(), 1);
}

#[test]
fn should_run_that_says_no_changes_nothing() {
    let mut triggers = started();
    triggers.on_signal(at(5));
    let before = triggers.clone();
    for now in [5, 6, GAP - 1] {
        assert_eq!(triggers.should_run(at(now)), None);
        assert_eq!(triggers, before);
    }
    // Nor does asking for the wakeup.
    let _ = triggers.next_wakeup(at(7));
    assert_eq!(triggers, before);
}

#[test]
fn a_clock_set_back_does_not_stall_the_scheduler() {
    let mut triggers = policy();
    assert_eq!(
        triggers.should_run(at(1_000_000)),
        Some(TriggerReason::Timer)
    );
    triggers.on_cycle_finished(at(1_000_010), false);
    // The clock is set back by a quarter of an hour. The gap and the
    // interval are counted from where it now is.
    let now = 100_000;
    assert_eq!(triggers.should_run(at(now)), None);
    assert_eq!(triggers.next_wakeup(at(now)), at(now + INTERVAL));
    triggers.on_signal(at(now));
    assert_eq!(triggers.next_wakeup(at(now)), at(now + GAP));
    assert_eq!(triggers.should_run(at(now + GAP - 1)), None);
    // The wait moves with a clock that is still behind, so the caller
    // sleeps the gap once, from its last look.
    assert_eq!(triggers.should_run(at(1_000_000)), None);
    assert_eq!(
        triggers.should_run(at(1_000_000 + GAP)),
        Some(TriggerReason::Signal)
    );
}

#[test]
fn times_at_the_end_of_time_do_not_overflow() {
    let mut triggers = policy();
    assert_eq!(
        triggers.should_run(at(u64::MAX - 10)),
        Some(TriggerReason::Timer)
    );
    assert_eq!(triggers.next_wakeup(at(u64::MAX - 5)), at(u64::MAX));
    triggers.on_manual(at(u64::MAX - 5));
    assert_eq!(triggers.next_wakeup(at(u64::MAX - 5)), at(u64::MAX));
    // The gap can never be over; nothing panics on the way.
    assert_eq!(triggers.should_run(at(u64::MAX - 1)), None);

    let mut huge = TriggerPolicy::new(&timing(u64::MAX, u64::MAX, u32::MAX));
    assert_eq!(huge.should_run(at(5)), Some(TriggerReason::Timer));
    huge.on_signal(at(6));
    assert_eq!(huge.should_run(at(u64::MAX - 1)), None);
    assert_eq!(huge.next_wakeup(at(6)), at(u64::MAX));
}

#[test]
fn timing_the_configuration_would_refuse_still_behaves() {
    // No gap: nothing is held back.
    let mut none = TriggerPolicy::new(&timing(INTERVAL, 0, RETRIES));
    assert_eq!(none.should_run(at(0)), Some(TriggerReason::Timer));
    none.on_signal(at(0));
    assert_eq!(none.should_run(at(0)), Some(TriggerReason::Signal));
    assert_eq!(none.should_run(at(0)), None);

    // A gap longer than the interval holds back the timer too.
    let mut wide = TriggerPolicy::new(&timing(100, 400, RETRIES));
    assert_eq!(wide.should_run(at(0)), Some(TriggerReason::Timer));
    assert_eq!(wide.should_run(at(100)), None);
    assert_eq!(wide.next_wakeup(at(100)), at(400));
    assert_eq!(wide.should_run(at(400)), Some(TriggerReason::Timer));

    // No interval: a cycle whenever the gap allows.
    let mut eager = TriggerPolicy::new(&timing(0, GAP, RETRIES));
    assert_eq!(eager.should_run(at(0)), Some(TriggerReason::Timer));
    assert_eq!(eager.should_run(at(GAP - 1)), None);
    assert_eq!(eager.should_run(at(GAP)), Some(TriggerReason::Timer));
}

#[test]
fn reasons_have_names() {
    let names: Vec<String> = TriggerReason::BY_PRECEDENCE
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        names,
        ["manual", "conflict-retry", "signal", "change", "timer"]
    );
}

// ---------------------------------------------------------------------
// All rules at once
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Input {
    Change(bool),
    Signal,
    Manual,
    /// A conflict, reported in the cycle that is running.
    Conflict,
    /// Time passes.
    Wait(u64),
    /// The loop sleeps until the wakeup the policy names.
    Sleep,
}

fn input() -> impl Strategy<Value = Input> {
    prop_oneof![
        2 => any::<bool>().prop_map(Input::Change),
        2 => Just(Input::Signal),
        1 => Just(Input::Manual),
        3 => Just(Input::Conflict),
        4 => prop_oneof![0u64..GAP, GAP..INTERVAL, INTERVAL..3 * INTERVAL].prop_map(Input::Wait),
        4 => Just(Input::Sleep),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 3_000,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// Over any history, driven the way the loop drives it:
    ///
    /// * two cycles never start closer together than the gap;
    /// * the reason given is the first by precedence of what waited;
    /// * the wakeup is exact: a cycle starts then, and would not have
    ///   a millisecond before;
    /// * with nothing waiting no two starts are further apart than the
    ///   interval, once the loop has slept to the wakeup;
    /// * conflict retries come at most `max_conflict_retries` in a row.
    #[test]
    fn the_rules_hold_together(
        inputs in prop::collection::vec(input(), 1..120),
        retries in 0u32..4,
    ) {
        let mut triggers = TriggerPolicy::new(&timing(INTERVAL, GAP, retries));
        let mut now = 0u64;
        let mut last_start: Option<u64> = None;
        // What waits, by the test's own account.
        let (mut manual, mut signal, mut change, mut conflict) = (false, false, false, false);
        let mut retry_row = 0u32;
        let mut conflict_in_cycle = false;

        for input in inputs {
            match input {
                Input::Change(wanted) => {
                    let told = if wanted { new_work() } else { MirrorChange::none(Revision::new(1)) };
                    triggers.on_change(&told, at(now));
                    change |= wanted;
                }
                Input::Signal => {
                    triggers.on_signal(at(now));
                    signal = true;
                }
                Input::Manual => {
                    triggers.on_manual(at(now));
                    manual = true;
                }
                Input::Conflict => {
                    triggers.on_conflict(at(now));
                    conflict = true;
                    conflict_in_cycle = true;
                }
                Input::Wait(by) => now += by,
                Input::Sleep => {
                    let wakeup = triggers.next_wakeup(at(now)).as_millis();
                    prop_assert!(wakeup >= now);
                    if wakeup > now {
                        // Not a millisecond before.
                        let mut early = triggers.clone();
                        prop_assert_eq!(early.should_run(at(wakeup - 1)), None);
                        prop_assert_eq!(triggers.should_run(at(now)), None);
                    }
                    now = wakeup;
                    // The wakeup is when a cycle starts.
                    let mut on_time = triggers.clone();
                    prop_assert!(on_time.should_run(at(now)).is_some(), "nothing at the wakeup");
                }
            }

            let before = triggers.clone();
            let retry_allowed = conflict && retry_row < retries;
            let expected = if last_start.is_some_and(|start| now < start + GAP) {
                None
            } else if manual {
                Some(TriggerReason::Manual)
            } else if retry_allowed {
                Some(TriggerReason::ConflictRetry)
            } else if signal {
                Some(TriggerReason::Signal)
            } else if change {
                Some(TriggerReason::Change)
            } else if last_start.is_none_or(|start| now >= start + INTERVAL) {
                Some(TriggerReason::Timer)
            } else {
                None
            };
            let said = triggers.should_run(at(now));
            prop_assert_eq!(said, expected, "at {}", now);

            match said {
                None => prop_assert_eq!(&triggers, &before, "a no changed the policy"),
                Some(reason) => {
                    if let Some(start) = last_start {
                        prop_assert!(now - start >= GAP, "{} after {}", now, start);
                    }
                    if retry_allowed {
                        retry_row += 1;
                    }
                    prop_assert!(retry_row <= retries);
                    if reason == TriggerReason::ConflictRetry {
                        prop_assert!(retries > 0);
                    }
                    prop_assert_eq!(triggers.conflict_streak(), retry_row);
                    last_start = Some(now);
                    (manual, signal, change, conflict) = (false, false, false, false);
                    conflict_in_cycle = false;
                    prop_assert!(!triggers.is_waiting());
                    // The cycle runs, and this history's next conflict,
                    // if it comes before the next start, is in it.
                }
            }
            // The cycle before the next start finishes somewhere in
            // between; when exactly does not matter to the rules.
            if said.is_none() && !conflict_in_cycle && last_start.is_some() {
                triggers.on_cycle_finished(at(now), true);
                retry_row = 0;
                prop_assert_eq!(triggers.conflict_streak(), 0);
            }
            prop_assert_eq!(triggers.last_start(), last_start.map(at));
        }
    }
}
