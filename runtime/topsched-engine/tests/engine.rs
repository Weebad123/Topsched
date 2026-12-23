//! The engine, stepped by hand and run for real.
//!
//! The first part drives an [`EngineCore`] with a time of the test's
//! own: what one step does, when a cycle runs, who leads. The second
//! starts an [`Engine`] on a runtime and talks to it through its
//! handle.

// Tests change one field of a configuration at a time.
#![allow(clippy::field_reassign_with_default)]

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use common::*;
use topsched_engine::clock::SystemClock;
use topsched_engine::config::EngineConfig;
use topsched_engine::engine::{open_store, Engine, EngineCore, EngineHandle};
use topsched_engine::leader::{leader_key, LeaderRecord};
use topsched_engine::lifecycle_driver::{CollectingSink, NoticeId};
use topsched_engine::snapshot_feed::{Mirror, WorkloadStatus};
use topsched_engine::topsched_core::cycle::{PolicySet, Scheduler};
use topsched_engine::topsched_core::prelude::*;
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::topsched_store::txn::Op;
use topsched_engine::topsched_store::{KvStore, MemoryStore};
use topsched_engine::triggers::TriggerReason;
use topsched_engine::EngineError;

const TTL: u64 = 10_000;

/// Steps `node` every 100 ms, `steps` times, with the signals that move
/// every allocation on.
fn run(world: &mut World, node: &mut Node, steps: usize) {
    for _ in 0..steps {
        for signal in progress_of(node.core.mirror()) {
            node.core.inbox().push(signal).unwrap();
        }
        world.now += 100;
        node.step(world.now);
        // Once more at the same time: no cycle, within the gap, but
        // the mirror takes in what the cycle just committed.
        assert!(!node.step(world.now).ran_cycle);
    }
}

fn status_of(mirror: &Mirror, name: &str) -> &'static str {
    mirror.records[&wid(name)].0.status.kind()
}

/// The state of the allocation workload `name` runs or last ran on.
fn state_of(mirror: &Mirror, name: &str) -> Option<AllocationState> {
    mirror
        .snapshot
        .allocations()
        .values()
        .filter(|allocation| allocation.workload() == &wid(name))
        .map(Allocation::state)
        .next_back()
}

fn batch(name: &str, gpus: u32) -> Workload {
    spec(name, "a", "normal", WorkloadKind::Batch, gpus, 1, NOW)
}

// ---------------------------------------------------------------------
// One engine, stepped
// ---------------------------------------------------------------------

#[test]
fn an_engine_takes_the_lead_and_runs_what_is_handed_in() {
    let mut world = World::new(2, 2);
    let mut node = world.node("node-a");
    // Started, it has done nothing: it leads nothing and has run
    // nothing.
    assert!(!node.leads());
    let status = node.core.status();
    assert_eq!(
        (status.leader, status.epoch, status.last_cycle.clone()),
        (false, None, None)
    );
    assert_eq!(
        (status.pending, status.running, status.free_gpus),
        (0, 0, 32)
    );

    // The first step: it takes the lead and runs the first cycle, on
    // the timer, at once.
    let report = node.step(world.now);
    assert!(report.leader && node.leads());
    assert!(report.ran_cycle);
    assert_eq!(report.reason, Some(TriggerReason::Timer));
    assert_eq!((report.units_committed, report.conflict.clone()), (0, None));
    assert_eq!(report.mirror_revision, node.core.mirror().revision);
    let epoch = node.core.status().epoch.unwrap();
    assert_eq!(
        LeaderRecord::decode(&world.store.get(&leader_key(), None).unwrap().unwrap().value)
            .unwrap(),
        LeaderRecord {
            node_id: "node-a".into(),
            epoch
        }
    );

    // Work arrives. The engine sees it in its mirror and runs a cycle
    // for it as soon as the gap allows: placed.
    world.submit_spec(batch("w1", 4));
    world.submit_spec(batch("w2", 8));
    world.now += 100;
    let report = node.step(world.now);
    assert!(report.ran_cycle);
    assert_eq!(report.reason, Some(TriggerReason::Change));
    assert_eq!(report.units_committed, 2);
    world.now += 10;
    node.step(world.now);
    let mirror = node.core.mirror();
    assert_eq!(status_of(mirror, "w1"), "running");
    assert_eq!(state_of(mirror, "w1"), Some(AllocationState::Committed));
    assert_eq!(mirror.claims.len(), 12);
    assert_eq!(node.core.status().free_gpus, 20);

    // The world answers, signal by signal, until both run.
    run(&mut world, &mut node, 6);
    let mirror = node.core.mirror();
    for name in ["w1", "w2"] {
        assert_eq!(
            state_of(mirror, name),
            Some(AllocationState::Running),
            "{name}"
        );
    }
    let status = node.core.status();
    assert_eq!(
        (status.pending, status.running, status.free_gpus),
        (0, 2, 20)
    );
    assert!(status.leader);
    assert_eq!(status.epoch, Some(epoch));
    let last = status.last_cycle.unwrap();
    assert!(last.at <= at(world.now) && last.at > at(NOW));
    assert!(!last.conflict);
    assert_same_as_fresh_load(mirror, &world.store);
    assert_store_sound(&world);

    // And explains itself.
    let why = node.core.explain(&wid("w1")).unwrap();
    assert_eq!(why.workload, Some(wid("w1")));
    assert!(node.core.explain(&wid("nobody")).is_none());
    let text = node.core.metrics().encode_text();
    assert!(text.contains("topsched_leader 1\n"), "{text}");
    assert!(
        text.contains(&format!("topsched_leader_epoch {epoch}\n")),
        "{text}"
    );
    assert!(text.contains("topsched_placed_total 2\n"), "{text}");
    assert!(text.contains("topsched_running_workloads 2\n"), "{text}");
    assert!(text.contains("topsched_free_gpus 20\n"), "{text}");
    assert!(text.contains("topsched_unit_conflicts_total 0\n"), "{text}");
    assert!(text.contains("phase=\"schedule\""), "{text}");
    assert!(text.contains("phase=\"commit\""), "{text}");
}

#[test]
fn a_workload_goes_through_its_whole_life_and_its_notices_are_sent_once_in_order() {
    let mut world = World::new(2, 2);
    let mut node = world.node("node-a");
    world.submit_spec(batch("w1", 4));
    run(&mut world, &mut node, 8);
    assert_eq!(
        state_of(node.core.mirror(), "w1"),
        Some(AllocationState::Running)
    );

    // It finishes; its allocation is released; its GPUs are free.
    node.core
        .inbox()
        .push(Signal::JobFinished {
            workload: wid("w1"),
        })
        .unwrap();
    run(&mut world, &mut node, 6);
    let mirror = node.core.mirror();
    assert_eq!(status_of(mirror, "w1"), "ended");
    assert_eq!(state_of(mirror, "w1"), Some(AllocationState::Released));
    assert!(mirror.claims.is_empty());
    assert_eq!(node.core.status().free_gpus, 32);
    assert!(
        mirror.history.decayed(&qid("a"), &H100) > 0,
        "its use is counted"
    );
    assert_store_sound(&world);

    // The world was asked to release it, once.
    let notices = node.sink.notices();
    let releases: Vec<&NoticeId> = notices
        .iter()
        .filter(|(_, notice)| matches!(notice, Notice::ReleaseRequested { .. }))
        .map(|(id, _)| id)
        .collect();
    assert_eq!(releases.len(), 1, "{notices:?}");
    let ids: Vec<NoticeId> = notices.iter().map(|(id, _)| *id).collect();
    assert!(ids.windows(2).all(|pair| pair[0] < pair[1]), "{ids:?}");
    let text = node.core.metrics().encode_text();
    assert!(
        text.contains(&format!("topsched_notices_sent_total {}\n", notices.len())),
        "{text}"
    );
}

#[test]
fn cycles_run_when_something_waits_and_at_the_interval_and_never_within_the_gap() {
    let world = World::new(2, 2);
    let mut node = world.node("node-a");
    let start = world.now;
    assert!(node.step(start).ran_cycle);

    // Nothing waits: no cycle until the interval is up, to the
    // millisecond, and the engine says when to wake it.
    for after in [1, 49, 50, 500, 999] {
        assert!(!node.step(start + after).ran_cycle, "after {after} ms");
    }
    assert!(node.core.next_wakeup(at(start + 999)) <= at(start + 1_000));
    let report = node.step(start + 1_000);
    assert_eq!(report.reason, Some(TriggerReason::Timer));

    // A signal: at once after the gap, not within it.
    let base = start + 1_000;
    node.core
        .inbox()
        .push(Signal::Withdraw {
            workload: wid("nobody"),
        })
        .unwrap();
    assert_eq!(node.core.next_wakeup(at(base + 10)), at(base + 50));
    assert!(!node.step(base + 10).ran_cycle);
    assert!(!node.step(base + 49).ran_cycle);
    let report = node.step(base + 50);
    assert_eq!(report.reason, Some(TriggerReason::Signal));
    // The cycle answered the signal about nobody with a warning, which
    // the step passes on.
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("nobody")),
        "{:?}",
        report.warnings
    );

    // A request: the same.
    let base = base + 50;
    node.core.request_cycle(at(base + 5));
    assert!(!node.step(base + 5).ran_cycle);
    assert_eq!(node.step(base + 50).reason, Some(TriggerReason::Manual));

    // A storm of everything, a step every millisecond for a second:
    // cycles stay the gap apart.
    let base = base + 50;
    let mut starts = Vec::new();
    for tick in 1..=1_000 {
        node.core.request_cycle(at(base + tick));
        if node.step(base + tick).ran_cycle {
            starts.push(tick);
        }
    }
    assert_eq!(starts.len(), 20, "{starts:?}");
    assert!(
        starts.windows(2).all(|pair| pair[1] - pair[0] == 50),
        "{starts:?}"
    );
}

#[test]
fn an_idle_engine_does_not_write_for_nothing_and_keeps_its_lease() {
    let mut world = World::new(2, 2);
    let mut node = world.node("node-a");
    node.step(world.now);
    let epoch = node.core.status().epoch;
    let revision = world.store.current_revision();
    // A minute of steps every 100 ms: one cycle a second, and its
    // carried state is all that is written.
    for _ in 0..600 {
        world.now += 100;
        node.step(world.now);
    }
    assert_eq!(world.store.current_revision().get(), revision.get() + 60);
    // Six lease lifetimes later it still leads, in the same term.
    assert!(node.leads());
    assert_eq!(node.core.status().epoch, epoch);
    // Sixty-one cycles, numbered from one: a term's first cycle skips
    // the number the term before may have used.
    assert_eq!(world.load().carry.cycle_counter, 62);
    assert_eq!(node.core.status().last_cycle.unwrap().number, 61);
    assert_eq!(node.core.mirror_reloads(), 0);
}

/// Steps `node` lazily at `now`.
fn lazily(node: &mut Node, now: u64) -> topsched_engine::engine::StepReport {
    node.core
        .step_lazily(at(now))
        .unwrap_or_else(|error| panic!("{}: the lazy step failed: {error}", node.name))
}

#[test]
fn a_lazy_step_passes_over_the_cycles_with_nothing_to_decide() {
    // Two stores that are given the same at the same times, each with
    // an engine: one stepped plainly, one lazily.
    let mut plain_world = World::new(2, 2);
    let mut lazy_world = World::new(2, 2);
    let mut plain = plain_world.node("node-a");
    let mut lazy = lazy_world.node("node-a");

    // The first step takes the lead, and its cycle is run either way:
    // it is the one that holds the claims against the allocations.
    let first = lazily(&mut lazy, lazy_world.now);
    assert!(first.leader && first.ran_cycle);
    assert_eq!(first.reason, Some(TriggerReason::Timer));
    assert_eq!(
        plain.step(plain_world.now).reason,
        Some(TriggerReason::Timer)
    );
    assert_eq!(lazy.core.cycles_passed_over(), 0);
    let epoch = lazy.core.status().epoch;

    // A minute in which nothing happens. Stepped plainly, the engine
    // runs a cycle a second and writes its number; stepped lazily, it
    // runs none and writes nothing. It keeps its lease all the same,
    // through six lifetimes of it, and its timer runs on.
    assert!(!lazy.core.has_time_dependent_work(at(lazy_world.now)));
    let revisions = (
        plain_world.store.current_revision().get(),
        lazy_world.store.current_revision().get(),
    );
    for _ in 0..600 {
        plain_world.now += 100;
        lazy_world.now += 100;
        let ran = plain.step(plain_world.now);
        let passed = lazily(&mut lazy, lazy_world.now);
        assert!(passed.leader && !passed.ran_cycle);
        assert_eq!(passed.reason, None);
        assert_eq!(passed.units_committed, 0);
        assert!(ran.leader);
        // Each wakes when the other does.
        assert_eq!(
            lazy.core.next_wakeup(at(lazy_world.now)),
            plain.core.next_wakeup(at(plain_world.now))
        );
    }
    assert_eq!(plain_world.store.current_revision().get(), revisions.0 + 60);
    assert_eq!(lazy_world.store.current_revision().get(), revisions.1);
    assert_eq!(lazy.core.cycles_passed_over(), 60);
    assert_eq!(plain.core.cycles_passed_over(), 0);
    assert!(lazy.leads());
    assert_eq!(lazy.core.status().epoch, epoch);
    // Sixty cycles the one ran and the other did not: their numbers
    // are that far apart.
    assert_eq!(plain.core.status().last_cycle.unwrap().number, 61);
    assert_eq!(lazy.core.status().last_cycle.unwrap().number, 1);

    // Work arrives. Both run a cycle for it in the same step, for the
    // same reason, and decide the same.
    plain_world.submit_spec(batch("w1", 4));
    lazy_world.submit_spec(batch("w1", 4));
    plain_world.now += 100;
    lazy_world.now += 100;
    let (ran, also) = (
        plain.step(plain_world.now),
        lazily(&mut lazy, lazy_world.now),
    );
    assert_eq!(
        (also.ran_cycle, also.reason, also.units_committed),
        (ran.ran_cycle, ran.reason, ran.units_committed)
    );
    assert_eq!(also.reason, Some(TriggerReason::Change));
    // The allocation is named after the cycle that placed it.
    plain.step(plain_world.now);
    lazily(&mut lazy, lazy_world.now);
    let ids = |node: &Node| -> Vec<String> {
        node.core
            .mirror()
            .snapshot
            .allocations()
            .keys()
            .map(ToString::to_string)
            .collect()
    };
    assert_eq!(ids(&plain), ["w1-c62"]);
    assert_eq!(ids(&lazy), ["w1-c2"]);
    let gpus = |node: &Node| -> Vec<Vec<GpuId>> {
        node.core
            .mirror()
            .snapshot
            .allocations()
            .values()
            .map(Allocation::gpus)
            .collect()
    };
    assert_eq!(gpus(&lazy), gpus(&plain));

    // The allocation waits for its fabric, which never comes. Until
    // its deadline, two minutes on, a cycle on the timer has nothing
    // to decide; when the deadline has come it has, and it is run:
    // both engines roll the allocation back in the same step.
    assert!(!lazy.core.has_time_dependent_work(at(lazy_world.now)));
    let committed_at = lazy_world.now;
    let mut rolled_back = None;
    for step in 0..1_300 {
        plain_world.now += 100;
        lazy_world.now += 100;
        let ran = plain.step(plain_world.now);
        let also = lazily(&mut lazy, lazy_world.now);
        if rolled_back.is_none() {
            assert_eq!(
                ran.units_committed, also.units_committed,
                "step {step}: {ran:?} and {also:?}"
            );
            if also.units_committed > 0 {
                assert!(also.ran_cycle);
                assert_eq!(also.reason, Some(TriggerReason::Timer));
                rolled_back = Some(lazy_world.now);
                break;
            }
            // A cycle that runs before then runs in both, for what
            // the commit before it changed: never for the timer.
            assert_eq!(also.ran_cycle, also.reason.is_some());
            if also.ran_cycle {
                assert_eq!(also.reason, ran.reason, "step {step}");
                assert_ne!(also.reason, Some(TriggerReason::Timer), "step {step}");
            }
        }
    }
    let rolled_back = rolled_back.expect("the deadline came");
    let waited = rolled_back - committed_at;
    assert!((120_000..=121_100).contains(&waited), "{waited}");
    plain.step(plain_world.now);
    lazily(&mut lazy, lazy_world.now);
    // The same cycle places it afresh, in both: on the same GPUs,
    // Committed once more, under the number of that cycle.
    for node in [&plain, &lazy] {
        assert_eq!(status_of(node.core.mirror(), "w1"), "running");
        // The one that was rolled back is kept for a while, beside
        // the new one.
        let allocations = node.core.mirror().snapshot.allocations();
        let count = |state: AllocationState| {
            allocations
                .values()
                .filter(|allocation| allocation.state() == state)
                .count()
        };
        assert_eq!(allocations.len(), 2);
        assert_eq!(count(AllocationState::Committed), 1);
        assert_eq!(count(AllocationState::RolledBack), 1);
    }
    let passed = lazy.core.cycles_passed_over();
    assert!(passed > 150, "{passed}");

    // It is placed again and answered this time, signal by signal,
    // until it runs. Then nothing waits and nothing is due.
    for _ in 0..12 {
        for (world, node) in [(&mut plain_world, &mut plain), (&mut lazy_world, &mut lazy)] {
            for signal in progress_of(node.core.mirror()) {
                node.core.inbox().push(signal).unwrap();
            }
            world.now += 100;
        }
        plain.step(plain_world.now);
        lazily(&mut lazy, lazy_world.now);
        plain.step(plain_world.now);
        lazily(&mut lazy, lazy_world.now);
    }
    // The allocation of `node` that has not ended: its state and GPUs.
    let live = |node: &Node| -> Vec<(AllocationState, Vec<GpuId>)> {
        node.core
            .mirror()
            .snapshot
            .allocations()
            .values()
            .filter(|allocation| !allocation.state().is_terminal())
            .map(|allocation| (allocation.state(), allocation.gpus()))
            .collect()
    };
    assert_eq!(live(&lazy).len(), 1);
    assert_eq!(live(&lazy)[0].0, AllocationState::Running);
    assert_eq!(live(&lazy), live(&plain));
    assert!(!lazy.core.has_time_dependent_work(at(lazy_world.now)));
    // No cycle with something to decide was passed over on the way.
    let before = lazy.core.cycles_passed_over();
    for _ in 0..50 {
        lazy_world.now += 100;
        assert!(!lazily(&mut lazy, lazy_world.now).ran_cycle);
    }
    assert_eq!(lazy.core.cycles_passed_over(), before + 5);
    // The plain step never passes one over.
    assert_eq!(plain.core.cycles_passed_over(), 0);

    // An allocation that has ended is dropped ten minutes after it
    // did: until then nothing is due, then something is. The one that
    // was rolled back is the first to go.
    let ended = *lazy
        .core
        .mirror()
        .carry
        .terminal_since
        .values()
        .min()
        .expect("the allocation that was rolled back is carried as ended");
    let kept_until = ended.checked_add(ms(600_000)).unwrap();
    assert!(!lazy.core.has_time_dependent_work(kept_until));
    assert!(lazy
        .core
        .has_time_dependent_work(kept_until.checked_add(ms(1)).unwrap()));
    lazy_world.now = kept_until.as_millis() + 1;
    let removed = lazily(&mut lazy, lazy_world.now);
    assert!(removed.ran_cycle);
    assert_eq!(removed.reason, Some(TriggerReason::Timer));
    assert_eq!(removed.units_committed, 1);
    lazily(&mut lazy, lazy_world.now);
    assert_eq!(lazy.core.mirror().snapshot.allocations().len(), 1);
    assert_eq!(live(&lazy)[0].0, AllocationState::Running);
    assert!(!lazy.core.has_time_dependent_work(at(lazy_world.now)));
    // What follows that commit may run a cycle for the change it
    // made; the timer alone runs none.
    for _ in 0..30 {
        lazy_world.now += 1_000;
        let report = lazily(&mut lazy, lazy_world.now);
        assert_ne!(report.reason, Some(TriggerReason::Timer));
        assert_eq!(report.units_committed, 0);
    }
}

#[test]
fn a_follower_mirrors_everything_and_commits_nothing() {
    let mut world = World::new(2, 2);
    let mut leader = world.node("node-a");
    let mut follower = world.node("node-b");
    leader.step(world.now);
    let report = follower.step(world.now);
    assert!(!report.leader && !report.ran_cycle);
    assert!(!follower.leads());

    world.submit(4, "normal", 8);
    for _ in 0..12 {
        for signal in progress_of(leader.core.mirror()) {
            // Signals reach both: only the leader's are used.
            leader.core.inbox().push(signal.clone()).unwrap();
            follower.core.inbox().push(signal).unwrap();
        }
        world.now += 100;
        leader.step(world.now);
        let before = world.store.current_revision();
        let report = follower.step(world.now);
        assert!(!report.ran_cycle && !report.leader);
        assert_eq!(report.units_committed, 0);
        // It wrote nothing, not even by trying for the lead.
        assert_eq!(world.store.current_revision(), before);
    }
    // It has followed every commit.
    assert_eq!(
        follower.core.mirror().differences(leader.core.mirror()),
        Vec::<String>::new()
    );
    assert_eq!(follower.core.status().running, 4);
    assert!(follower.sink.is_empty(), "a follower announces nothing");
    assert!(follower.core.explain(&wid("w0")).is_none());
    let text = follower.core.metrics().encode_text();
    assert!(text.contains("topsched_leader 0\n"), "{text}");
    assert!(text.contains("topsched_cycles_total 0\n"), "{text}");
    // Its signals wait for the day it leads.
    assert!(!follower.core.inbox().is_empty());
    // And it does not ask to be woken for cycles it may not run.
    let wake = follower.core.next_wakeup(at(world.now));
    assert!(wake > at(world.now), "a follower would spin");
}

#[test]
fn when_the_leader_stops_another_takes_over_and_carries_on() {
    let mut world = World::new(2, 2);
    let mut first = world.node("node-a");
    let mut second = world.node("node-b");
    first.step(world.now);
    second.step(world.now);
    world.submit(3, "normal", 8);
    run(&mut world, &mut first, 2);
    let first_epoch = first.core.status().epoch.unwrap();
    let placed = first.core.status().running;
    assert_eq!(placed, 3);
    let topsched_engine::leader::LeaderState::Leader { lease_expires, .. } =
        first.core.leader_state().clone()
    else {
        panic!("the first engine leads");
    };
    assert_eq!(lease_expires, at(NOW + TTL));
    drop(first);

    // The follower follows, and until the lease has run out it stays
    // one.
    while world.now + 100 < lease_expires.as_millis() {
        world.now += 100;
        assert!(!second.step(world.now).leader, "at {}", world.now - NOW);
    }
    // Then it reaps the lease, leads, and finishes what was begun.
    world.now = lease_expires.as_millis();
    let report = second.step(world.now);
    assert!(report.leader, "{report:?}");
    let second_epoch = second.core.status().epoch.unwrap();
    assert!(second_epoch > first_epoch);
    run(&mut world, &mut second, 8);
    let mirror = second.core.mirror();
    assert_eq!(running_of(mirror).len(), 3, "all three run");
    assert_store_sound(&world);
    // Its cycles are numbered after everything the first leader's
    // could have been.
    let ids: BTreeSet<u64> = second
        .sink
        .notices()
        .iter()
        .map(|(id, _)| id.cycle)
        .collect();
    let last_of_first = mirror.carry.cycle_counter;
    assert!(ids.iter().all(|cycle| *cycle < last_of_first));
}

#[test]
fn a_leader_that_steps_down_is_replaced_at_once() {
    let mut world = World::new(2, 2);
    let mut first = world.node("node-a");
    let mut second = world.node("node-b");
    first.step(world.now);
    second.step(world.now);
    let epoch = first.core.status().epoch.unwrap();

    first.core.step_down().unwrap();
    assert!(!first.leads());
    assert!(world.store.get(&leader_key(), None).unwrap().is_none());
    // No waiting for a lease to run out: the follower sees the key go.
    world.now += 1;
    let report = second.step(world.now);
    assert!(report.leader);
    assert!(second.core.status().epoch.unwrap() > epoch);
    // The one that stepped down follows now.
    world.now += 1;
    assert!(!first.step(world.now).leader);
    assert_eq!(first.core.status().epoch, None);
}

#[test]
fn a_workload_that_waits_can_be_withdrawn_and_one_that_cannot_run_says_why() {
    let mut world = World::new(2, 2);
    let mut node = world.node("node-a");
    // More than the cluster has.
    world.submit_spec(spec(
        "big",
        "a",
        "normal",
        WorkloadKind::Training,
        64,
        1,
        NOW,
    ));
    world.submit_spec(batch("w1", 4));
    run(&mut world, &mut node, 3);
    assert_eq!(status_of(node.core.mirror(), "big"), "pending");
    assert_eq!(status_of(node.core.mirror(), "w1"), "running");
    let why = node.core.explain(&wid("big")).unwrap();
    assert!(
        matches!(
            why.kind,
            DecisionKind::Pending | DecisionKind::Reserved | DecisionKind::Rejected
        ),
        "{why:?}"
    );
    assert!(
        !why.top_reasons.is_empty(),
        "a workload that waits is told why"
    );
    assert_eq!(node.core.status().pending, 1);

    topsched_engine::lifecycle_driver::withdraw_workload(
        &*world.store,
        node.core.inbox(),
        &wid("big"),
    )
    .unwrap();
    run(&mut world, &mut node, 2);
    assert_eq!(status_of(node.core.mirror(), "big"), "ended");
    assert_eq!(node.core.status().pending, 0);
    assert_store_sound(&world);
}

#[test]
fn a_unit_that_lost_to_another_write_is_decided_again_and_its_signals_are_kept() {
    let (store, _) = bootstrapped(2, 2);
    let faulty = FaultyStore::new(store.clone());
    let mut world = World::new(1, 1);
    world.store = store.clone();
    let mut node = Node::new(faulty.clone(), "node-a");
    node.step(world.now);
    world.submit_spec(batch("w1", 2));
    world.submit_spec(batch("w2", 2));
    world.now += 100;
    node.step(world.now);
    run(&mut world, &mut node, 4);
    assert_eq!(
        state_of(node.core.mirror(), "w1"),
        Some(AllocationState::Running)
    );

    // Both finish. After the first of the two units has committed,
    // somebody writes the allocation of the other workload again: the
    // unit that releases it builds on a key that has moved.
    for name in ["w1", "w2"] {
        node.core
            .inbox()
            .push(Signal::JobFinished {
                workload: wid(name),
            })
            .unwrap();
    }
    faulty.before_txn(2, |inner| {
        let untouched = load(inner)
            .snapshot
            .allocations()
            .values()
            .find(|allocation| allocation.state() == AllocationState::Running)
            .expect("one of the two has not been told to release yet")
            .id()
            .clone();
        let key = Key::allocation(&untouched).to_bytes();
        let kv = inner.get(&key, None).unwrap().unwrap();
        write(inner, vec![Op::put(key, kv.value)]);
    });
    world.now += 100;
    let report = node.step(world.now);
    assert!(report.ran_cycle);
    assert_eq!(report.units_committed, 1, "{report:?}");
    let (seq, why) = report.conflict.clone().expect("a conflict");
    assert_eq!(seq, 1);
    assert!(why.contains("/v1/allocation/"), "{why}");
    assert!(report.leader, "a conflict costs no leadership");
    let commit = node.core.last_commit().unwrap();
    assert!(commit.carry_committed && commit.failure.is_none());
    // The signals are back: one of them was not seen through.
    assert_eq!(node.core.inbox().len(), 2);
    assert_store_sound(&world);

    // The retry comes as soon as the gap allows, on a mirror that has
    // caught up, and goes through; the signal that was seen through
    // before is taken as a repeat.
    world.now += 50;
    let report = node.step(world.now);
    assert_eq!(report.reason, Some(TriggerReason::ConflictRetry));
    assert_eq!(report.conflict, None);
    assert!(report.units_committed >= 1);
    assert!(node.core.inbox().is_empty());
    run(&mut world, &mut node, 4);
    let mirror = node.core.mirror();
    for name in ["w1", "w2"] {
        assert_eq!(status_of(mirror, name), "ended", "{name}");
        assert_eq!(
            state_of(mirror, name),
            Some(AllocationState::Released),
            "{name}"
        );
    }
    assert_store_sound(&world);
    let text = node.core.metrics().encode_text();
    assert!(text.contains("topsched_unit_conflicts_total 1\n"), "{text}");
}

#[test]
fn a_clock_behind_the_stored_time_does_not_stop_the_cycles() {
    let mut world = World::new(2, 2);
    let mut node = world.node("node-a");
    world.submit_spec(batch("w1", 2));
    run(&mut world, &mut node, 8);
    node.core
        .inbox()
        .push(Signal::JobFinished {
            workload: wid("w1"),
        })
        .unwrap();
    run(&mut world, &mut node, 4);
    let counted = node.core.mirror().history.last_update();
    assert!(counted > Timestamp::UNIX_EPOCH);
    // It hands the lead over; with a lease left to run out, an engine
    // whose clock is behind would wait that much longer for it.
    node.core.step_down().unwrap();
    drop(node);

    // Another engine takes over whose clock is an hour behind: usage
    // was last counted in what is, to it, the future.
    world.submit_spec(batch("w2", 2));
    let mut behind = world.node("node-b");
    let its_time = counted.as_millis() - HOUR;
    let mut warned = false;
    let mut now = its_time;
    for _ in 0..20 {
        for signal in progress_of(behind.core.mirror()) {
            behind.core.inbox().push(signal).unwrap();
        }
        now += 100;
        let report = behind.step(now);
        warned |= report
            .warnings
            .iter()
            .any(|warning| warning.contains("the clock says"));
    }
    assert!(behind.leads());
    assert!(warned, "the engine says its clock is behind");
    assert_eq!(status_of(behind.core.mirror(), "w2"), "running");
    assert_store_sound(&world);
}

#[test]
fn an_engine_does_not_start_on_what_it_cannot_run() {
    let sink = || Arc::new(CollectingSink::new());
    // A store nobody bootstrapped.
    let empty: Arc<dyn KvStore> = Arc::new(MemoryStore::default());
    let result = EngineCore::open(engine_config("node-a"), empty, sink());
    assert!(
        matches!(result, Err(EngineError::Bootstrap(_))),
        "{result:?}"
    );

    // Settings that do not validate.
    let (store, _) = bootstrapped(2, 2);
    let mut bad = engine_config("node-a");
    bad.leader.keepalive_every = bad.leader.ttl;
    let result = EngineCore::open(bad, store.clone(), sink());
    assert!(
        matches!(&result, Err(EngineError::Config(why)) if why.starts_with("leader.keepalive_every")),
        "{result:?}"
    );

    // A policy the store does not hold.
    let mut other = engine_config("node-a");
    other.policy.version = 9;
    let result = EngineCore::open(other, store.clone(), sink());
    assert!(
        matches!(result, Err(EngineError::Bootstrap(_))),
        "{result:?}"
    );

    // A scheduler for another cluster than the stored one.
    let elsewhere = Arc::new(
        topsched_engine::topsched_core::topology::loader::from_spec(&hgx_spec(1, 1)).unwrap(),
    );
    let scheduler = Scheduler::new(
        elsewhere,
        PolicyRegistry::new(PolicySet::builtin(PolicyConfig::default())).unwrap(),
        None,
    )
    .unwrap();
    let result = EngineCore::new(engine_config("node-a"), store.clone(), scheduler, sink());
    assert!(
        matches!(&result, Err(EngineError::Bootstrap(why)) if why.contains("another topology")),
        "{result:?}"
    );

    // With the right one it starts.
    let mirror = load(&store);
    let scheduler = Scheduler::new(
        mirror.topology.clone(),
        PolicyRegistry::new(PolicySet::builtin(mirror.policy.clone())).unwrap(),
        None,
    )
    .unwrap();
    let mut core = EngineCore::new(engine_config("node-a"), store, scheduler, sink()).unwrap();
    assert!(core.step(at(NOW)).unwrap().leader);
    assert_eq!(core.config().node_id, "node-a");
}

#[test]
fn an_engine_follows_a_registry_that_changes_under_it() {
    let mut world = World::new(2, 2);
    let mut node = world.node("node-a");
    node.step(world.now);
    // An operator adds a queue; a workload is handed in for it.
    let new = queue("c", 4, 8);
    write(&*world.store, vec![put(&Key::queue(new.id()), &new)]);
    world.now += 100;
    node.step(world.now);
    assert_eq!(node.core.mirror_reloads(), 1);
    assert_eq!(node.core.mirror().queue_registry.len(), 3);
    let job = spec("w1", "c", "normal", WorkloadKind::Batch, 2, 1, world.now);
    topsched_engine::lifecycle_driver::submit_workload(
        &*world.store,
        node.core.mirror(),
        job,
        at(world.now),
    )
    .unwrap();
    run(&mut world, &mut node, 6);
    assert_eq!(
        state_of(node.core.mirror(), "w1"),
        Some(AllocationState::Running)
    );
    assert_eq!(node.core.mirror().quota.in_use(&qid("c"), &H100), 2);
    assert!(node.leads());
}

// ---------------------------------------------------------------------
// The store an engine is configured with
// ---------------------------------------------------------------------

#[test]
fn the_configured_store_is_opened() {
    let store = open_store(&EngineConfig::default()).unwrap();
    assert_eq!(store.current_revision(), Revision::ZERO);
    // It takes a transaction that places a gang the size of the whole
    // benchmark cluster: a claim compared and put for each GPU.
    let gang = 20_480;
    let claims = (0..gang).map(|gpu| Key::gpu_claim(GpuId::new(gpu)).to_bytes());
    let txn = topsched_engine::topsched_store::txn::TxnRequest::when(
        claims
            .clone()
            .map(topsched_engine::topsched_store::txn::Compare::missing),
    )
    .then(claims.map(|key| Op::put(key, b"alloc-x".to_vec())));
    assert!(store.txn(txn).unwrap().succeeded);
    // The store's own default would have refused it.
    assert!(topsched_engine::engine::ENGINE_STORE_LIMITS.max_txn_ops >= 2 * gang as usize + 16);
    assert!(
        topsched_engine::topsched_store::StoreLimits::default().max_txn_ops < 2 * gang as usize
    );

    let mut bad = EngineConfig::default();
    bad.node_id = String::new();
    assert!(matches!(open_store(&bad), Err(EngineError::Config(_))));
}

#[cfg(feature = "redb")]
#[test]
fn a_redb_store_keeps_what_an_engine_committed_across_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = engine_config("node-a");
    config.store = topsched_engine::config::StoreBackend::Redb {
        path: dir.path().join("state.redb").display().to_string(),
        checkpoint_every: 50,
    };
    let queues = vec![queue("a", 16, 32), queue("b", 16, 32)];
    let (before, revision) = {
        let store = open_store(&config).unwrap();
        topsched_engine::lifecycle_driver::bootstrap(
            &*store,
            &hgx_spec(2, 2),
            &[tenant()],
            &queues,
            &classes(),
            &PolicyConfig::default(),
        )
        .unwrap();
        let mut node = Node::with(store.clone(), config.clone());
        let mut now = NOW;
        node.step(now);
        for name in ["w1", "w2", "w3"] {
            topsched_engine::lifecycle_driver::submit_workload(
                &*store,
                node.core.mirror(),
                batch(name, 4),
                at(now),
            )
            .unwrap();
        }
        for _ in 0..8 {
            for signal in progress_of(node.core.mirror()) {
                node.core.inbox().push(signal).unwrap();
            }
            now += 100;
            node.step(now);
        }
        assert_eq!(running_of(node.core.mirror()).len(), 3);
        // The process ends without a word: no step down, nothing.
        (
            Mirror::load(&*store, &policy_ref()).unwrap(),
            store.current_revision(),
        )
    };

    // The file is opened again by a new process.
    let store = open_store(&config).unwrap();
    assert_eq!(store.current_revision(), revision);
    let mut node = Node::with(store.clone(), config.clone());
    let after = node.core.mirror();
    assert_eq!(after.differences(&before), Vec::<String>::new());
    assert_eq!(after.check(), Vec::<String>::new());
    // The dead engine's lease is still in the file: the new one waits
    // it out, then leads, in a later term, and carries on.
    let mut now = NOW + 1_000;
    assert!(!node.step(now).leader);
    now += TTL;
    assert!(node.step(now).leader);
    node.core
        .inbox()
        .push(Signal::JobFinished {
            workload: wid("w1"),
        })
        .unwrap();
    for _ in 0..6 {
        for signal in progress_of(node.core.mirror()) {
            node.core.inbox().push(signal).unwrap();
        }
        now += 100;
        node.step(now);
    }
    assert_eq!(status_of(node.core.mirror(), "w1"), "ended");
    assert_eq!(node.core.status().free_gpus, 32 - 8);
    assert_eq!(node.core.mirror().check(), Vec::<String>::new());
}

// ---------------------------------------------------------------------
// The engine, running
// ---------------------------------------------------------------------

/// Settings for an engine on the wall clock that a test does not want
/// to wait for.
fn quick(node: &str) -> EngineConfig {
    let mut config = engine_config(node);
    config.cycle.interval = ms(100);
    config.cycle.min_gap = ms(5);
    config.leader.ttl = ms(2_000);
    config.leader.keepalive_every = ms(500);
    config.leader.reaper_every = ms(200);
    config.shutdown_grace = ms(10_000);
    config
}

fn start(store: &Arc<MemoryStore>, node: &str) -> (EngineHandle, Arc<CollectingSink>) {
    let sink = Arc::new(CollectingSink::new());
    let handle = Engine::start(
        quick(node),
        store.clone(),
        SystemClock::shared(),
        sink.clone(),
    )
    .unwrap();
    (handle, sink)
}

/// Waits, up to twenty seconds, until `done` says yes.
async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting until {what}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The world outside a running engine: answers what the store shows
/// with the signals that move it on.
fn answer(store: &MemoryStore, handle: &EngineHandle) {
    for signal in progress_of(&load(store)) {
        let _ = handle.push_signal(signal);
    }
}

fn wall_job(name: &str, gpus: u32) -> Workload {
    let now = SystemClock::shared().now().as_millis();
    spec(name, "a", "normal", WorkloadKind::Batch, gpus, 1, now)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_running_engine_leads_places_explains_and_stops_in_order() {
    let (store, _) = bootstrapped(2, 2);
    let (handle, sink) = start(&store, "node-a");
    let mut notices = handle.subscribe_notices();
    until("it leads", || handle.status().leader).await;
    let epoch = handle.status().epoch.unwrap();

    // Handed in through the handle, placed, and run by the world.
    let revision = handle.submit_workload(wall_job("w1", 4)).unwrap();
    assert!(revision > Revision::ZERO);
    handle.submit_workload(wall_job("w2", 4)).unwrap();
    until("both run", || {
        answer(&store, &handle);
        handle.status().running == 2 && running_of(&load(&store)).len() == 2
    })
    .await;
    let status = handle.status();
    assert_eq!(
        (status.pending, status.free_gpus, status.epoch),
        (0, 24, Some(epoch))
    );
    assert!(status.last_cycle.is_some());
    assert!(handle.explain(&wid("w1")).is_some());
    assert!(handle.explain(&wid("nobody")).is_none());

    // What does not fit is refused, and says why.
    assert!(matches!(
        handle.submit_workload(wall_job("w1", 1)),
        Err(EngineError::Refused(why)) if why.contains("already exists")
    ));
    let nowhere = spec("w9", "nowhere", "normal", WorkloadKind::Batch, 1, 1, 0);
    assert!(matches!(
        handle.submit_workload(nowhere),
        Err(EngineError::Refused(_))
    ));
    assert!(matches!(
        handle.withdraw_workload(&wid("nobody")),
        Err(EngineError::Refused(_))
    ));

    // One finishes; the world is asked to release it, on the sink and
    // to the subscriber alike.
    handle
        .push_signal(Signal::JobFinished {
            workload: wid("w1"),
        })
        .unwrap();
    until("w1 has ended", || {
        answer(&store, &handle);
        handle.status().running == 1 && handle.status().free_gpus == 28
    })
    .await;
    let (id, notice) = tokio::time::timeout(Duration::from_secs(20), notices.recv())
        .await
        .expect("a notice is broadcast")
        .unwrap();
    assert_eq!(sink.notices()[0], (id, notice));

    // A cycle on request.
    let cycles = handle.status().last_cycle.unwrap().number;
    handle.trigger_now();
    until("the requested cycle ran", || {
        handle
            .status()
            .last_cycle
            .is_some_and(|last| last.number > cycles)
    })
    .await;

    let text = handle.metrics_text();
    assert!(text.contains("topsched_leader 1\n"), "{text}");
    assert!(text.contains("topsched_placed_total 2\n"), "{text}");
    assert!(text.ends_with("# EOF\n"));

    // Stopped: every stage's task ended by itself, in the plan's order.
    let report = handle.shutdown().await;
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(
        report.joined,
        [
            "triggers/intake",
            "cycle/loop",
            "notices/broadcast",
            "leader/lease",
            "mirror/watch"
        ]
    );
    // It gave up the lead rather than let its lease run out…
    assert!(store.get(&leader_key(), None).unwrap().is_none());
    // …takes no more work…
    assert_eq!(
        handle.submit_workload(wall_job("w3", 1)),
        Err(EngineError::Shutdown)
    );
    assert_eq!(
        handle.withdraw_workload(&wid("w2")),
        Err(EngineError::Shutdown)
    );
    assert!(handle
        .push_signal(Signal::JobFinished {
            workload: wid("w2")
        })
        .is_err());
    handle.trigger_now();
    // …and its subscribers are told the stream has ended, after what
    // was sent.
    loop {
        match notices.recv().await {
            Ok(_) => {}
            Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            Err(other) => panic!("{other:?}"),
        }
    }
    // What it committed is sound, and stays as it left it.
    let revision = store.current_revision();
    let mirror = load(&store);
    assert_eq!(mirror.check(), Vec::<String>::new());
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        store.current_revision(),
        revision,
        "a stopped engine writes nothing"
    );
    // Stopping again finds nothing left to stop.
    assert!(handle.shutdown().await.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn when_a_running_leader_is_shut_down_a_running_follower_leads_at_once() {
    let (store, _) = bootstrapped(2, 2);
    let (first, _) = start(&store, "node-a");
    until("the first leads", || first.status().leader).await;
    let (second, _) = start(&store, "node-b");
    first.submit_workload(wall_job("w1", 2)).unwrap();
    until("w1 is placed", || {
        answer(&store, &first);
        first.status().running == 1
    })
    .await;
    // The follower follows, and takes submissions too.
    until("the follower has it", || second.status().running == 1).await;
    assert!(!second.status().leader);
    second.submit_workload(wall_job("w2", 2)).unwrap();
    until("the leader placed it", || first.status().running == 2).await;

    let epoch = first.status().epoch.unwrap();
    let stopped = std::time::Instant::now();
    assert!(first.shutdown().await.is_clean());
    until("the second leads", || second.status().leader).await;
    // Well within the lease's two seconds: the lead was handed over,
    // not waited out.
    let took = stopped.elapsed();
    assert!(
        took < Duration::from_millis(1_500),
        "the handover took {took:?}"
    );
    assert!(second.status().epoch.unwrap() > epoch);

    second.submit_workload(wall_job("w3", 2)).unwrap();
    until("the new leader places", || {
        answer(&store, &second);
        second.status().running == 3
    })
    .await;
    assert!(second.shutdown().await.is_clean());
    assert_eq!(load(&store).check(), Vec::<String>::new());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_nobody_holds_a_handle_to_stops() {
    let (store, _) = bootstrapped(2, 2);
    let (handle, _) = start(&store, "node-a");
    let clone = handle.clone();
    until("it leads", || handle.status().leader).await;
    drop(handle);
    // A clone is a handle.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(clone.status().leader);
    assert!(store.get(&leader_key(), None).unwrap().is_some());
    drop(clone);
    until("it gave up the lead", || {
        store.get(&leader_key(), None).unwrap().is_none()
    })
    .await;
    let revision = store.current_revision();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(store.current_revision(), revision);
}

#[test]
fn an_engine_is_started_inside_a_runtime() {
    let (store, _) = bootstrapped(2, 2);
    let result = Engine::start(
        quick("node-a"),
        store,
        SystemClock::shared(),
        Arc::new(CollectingSink::new()),
    );
    assert!(
        matches!(&result, Err(EngineError::Bootstrap(why)) if why.contains("tokio runtime")),
        "{result:?}"
    );
}

#[tokio::test]
async fn a_running_engine_does_not_start_on_a_store_nobody_bootstrapped() {
    let empty: Arc<MemoryStore> = Arc::new(MemoryStore::default());
    let result = Engine::start(
        quick("node-a"),
        empty,
        SystemClock::shared(),
        Arc::new(CollectingSink::new()),
    );
    assert!(
        matches!(result, Err(EngineError::Bootstrap(_))),
        "{result:?}"
    );
}

#[test]
fn a_workload_record_of_every_status_is_counted_once_in_the_status() {
    let mut world = World::new(2, 2);
    let mut node = world.node("node-a");
    world.submit_spec(batch("runs", 2));
    run(&mut world, &mut node, 3);
    world.submit_spec(spec(
        "waits",
        "a",
        "normal",
        WorkloadKind::Training,
        64,
        1,
        NOW,
    ));
    // Handed in as a bare record, not yet taken into a queue.
    write(
        &*world.store,
        vec![put_record(
            &topsched_engine::snapshot_feed::WorkloadRecord::submitted(batch("fresh", 64)),
        )],
    );
    world.now += 1;
    node.step(world.now);
    let status = node.core.status();
    assert_eq!((status.pending, status.running), (2, 1));
    let kinds: BTreeSet<&str> = node
        .core
        .mirror()
        .records
        .values()
        .map(|(record, _)| record.status.kind())
        .collect();
    assert_eq!(kinds, BTreeSet::from(["pending", "running", "submitted"]));
    assert!(matches!(
        node.core.mirror().records[&wid("fresh")].0.status,
        WorkloadStatus::Submitted
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_handle_shows_the_mirror_as_of_the_last_step_and_the_engines_time() {
    let (store, _) = bootstrapped(2, 2);
    let (handle, _) = start(&store, "node-a");

    // From the start there is a view: the mirror as it was loaded.
    let first = handle.mirror_view();
    assert!(first.records.is_empty());
    assert_eq!(first.topology.gpu_count(), 32);
    assert_eq!(first.revision(), first.mirror().revision);

    // A view never changes; the handle gives a newer one once a step
    // has seen the store move.
    handle.submit_workload(wall_job("w1", 4)).unwrap();
    until("the view shows w1", || {
        handle.mirror_view().records.contains_key(&wid("w1"))
    })
    .await;
    assert!(first.records.is_empty());
    let later = handle.mirror_view();
    assert!(later.revision() > first.revision());
    assert!(later.revision() <= store.current_revision());
    until("the view is level with the status", || {
        handle.mirror_view().revision() == handle.status().mirror_revision
    })
    .await;

    // The time is the clock's the engine was started on.
    let before = SystemClock::shared().now();
    let now = handle.now();
    let after = SystemClock::shared().now();
    assert!(
        before <= now && now <= after,
        "{before:?} {now:?} {after:?}"
    );
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_handle_broadcasts_decisions_as_they_commit_and_says_when_it_stops() {
    let (store, _) = bootstrapped(2, 2);
    let (handle, _) = start(&store, "node-a");
    // Taken between two steps: with the first cycle seen whole.
    let mut events = handle.subscribe_events();
    let mut decisions = handle.subscribe_decisions();
    let stopping = handle.stopping();
    assert!(!stopping.is_triggered());

    until("it leads", || handle.status().leader).await;
    for name in ["w1", "w2", "w3"] {
        handle.submit_workload(wall_job(name, 2)).unwrap();
    }
    until("all three are placed", || handle.status().running == 3).await;

    // Every decision the engine explains was broadcast, in the order
    // the cycles committed, to both receivers alike.
    let mut placed = Vec::new();
    let mut last_cycle = 0;
    while placed.len() < 3 {
        let record = tokio::time::timeout(Duration::from_secs(20), decisions.recv())
            .await
            .expect("a decision in time")
            .unwrap();
        assert_eq!(events.decisions.recv().await.unwrap(), record);
        assert!(record.cycle >= last_cycle);
        // No cycle before the one the subscription said it sees whole.
        assert!(
            record.cycle >= events.from_cycle,
            "{} < {}",
            record.cycle,
            events.from_cycle
        );
        last_cycle = record.cycle;
        if let Some(workload) = &record.workload {
            if handle.explain(workload).as_ref() == Some(&record) {
                placed.push(workload.clone());
            }
        }
    }
    placed.sort();
    assert_eq!(placed, [wid("w1"), wid("w2"), wid("w3")]);
    assert!(events.from_cycle >= 1);
    // The first cycle that ran is the one it named, or a later one.
    let first = handle.status().last_cycle.unwrap().number;
    assert!(events.from_cycle <= first);

    // Stopping: the signal fires, and the broadcasts end.
    handle.shutdown().await;
    assert!(stopping.is_triggered());
    stopping.wait().await;
    loop {
        match decisions.recv().await {
            Ok(_) => {}
            Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            Err(other) => panic!("{other:?}"),
        }
    }
    assert!(matches!(
        handle.subscribe_decisions().recv().await,
        Err(tokio::sync::broadcast::error::RecvError::Closed)
    ));
    // Triggering the signal a caller holds does not stop an engine.
    let (other, _) = start(&store, "node-b");
    other.stopping().trigger();
    tokio::time::sleep(Duration::from_millis(50)).await;
    other.submit_workload(wall_job("w4", 1)).unwrap();
    // Dropping the last handle does, and the signal says so.
    let signal = other.stopping();
    drop(other);
    tokio::time::timeout(Duration::from_secs(20), signal.wait())
        .await
        .expect("the signal of an engine nobody holds");
}
