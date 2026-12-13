//! The backfill advisor.

mod common;

use common::cluster::Cluster;
use common::{at, entry, models, ms, wid, B200, HOUR, MINUTE};
use topsched_admission::backfill::{BackfillAdvisor, BackfillGrant};
use topsched_admission::PendingEntry;
use topsched_model::reservation::BackfillWindow;

/// A job of queue `a` that runs for `runtime_ms`, if it says.
fn job(id: &str, runtime_ms: Option<u64>, preemptible: bool) -> PendingEntry {
    let mut waiting = entry(id, "a", ("normal", 200), 4, 0);
    waiting.expected_runtime = runtime_ms.map(ms);
    waiting.preemptible = preemptible;
    waiting
}

fn ids(grant: &BackfillGrant) -> Vec<&str> {
    grant
        .ignore_reservations
        .iter()
        .map(|id| id.as_str())
        .collect()
}

#[test]
fn a_job_that_is_gone_in_time_may_use_reserved_capacity() {
    // A reservation for `big`, expected to start at 1 h.
    let mut cluster = Cluster::hgx(2, 2);
    cluster.reserve("r-big", "big", cluster.root(), 24, (0, HOUR, 2 * HOUR));
    let snapshot = cluster.snapshot();
    let grant = |waiting: &PendingEntry, now_ms: u64| {
        BackfillAdvisor::grant(waiting, &cluster.reservations, &snapshot, at(now_ms))
    };
    // 30 min from the start of the hour: gone at half past.
    let short = grant(&job("short", Some(30 * MINUTE), false), 0);
    assert_eq!(ids(&short), ["r-big"]);
    assert_eq!(short.must_finish_by, Some(at(HOUR)));
    assert!(!short.is_empty());
    // Finishing exactly at the expected start is in time; a
    // millisecond later is not.
    assert_eq!(ids(&grant(&job("exact", Some(HOUR), false), 0)), ["r-big"]);
    let late = grant(&job("late", Some(HOUR + 1), false), 0);
    assert_eq!(late, BackfillGrant::default());
    assert!(late.is_empty() && late.must_finish_by.is_none());
    // The same 30 minutes started at 31 past run over.
    assert!(grant(&job("short", Some(30 * MINUTE), false), 31 * MINUTE).is_empty());
    // Being preemptible does not help a job that says it needs longer.
    assert!(grant(&job("long", Some(2 * HOUR), true), 0).is_empty());
}

#[test]
fn a_job_that_does_not_say_how_long_it_runs_must_be_preemptible() {
    let mut cluster = Cluster::hgx(2, 2);
    cluster.reserve("r-big", "big", cluster.root(), 24, (0, HOUR, 2 * HOUR));
    let snapshot = cluster.snapshot();
    let grant = |waiting: &PendingEntry, now_ms: u64| {
        BackfillAdvisor::grant(waiting, &cluster.reservations, &snapshot, at(now_ms))
    };
    assert!(grant(&job("open", None, false), 0).is_empty());
    let open = grant(&job("open", None, true), 0);
    assert_eq!(ids(&open), ["r-big"]);
    // It is to be stopped when the capacity is needed.
    assert_eq!(open.must_finish_by, Some(at(HOUR)));
    // Once the reserved workload is due, there is nothing to borrow.
    assert_eq!(ids(&grant(&job("open", None, true), HOUR - 1)), ["r-big"]);
    assert!(grant(&job("open", None, true), HOUR).is_empty());
}

#[test]
fn only_reservations_that_are_in_the_way_and_still_hold_are_listed() {
    let mut cluster = Cluster::hgx_with_b200(2, 2);
    let leaves = cluster.leaves();
    // r-a: unit 0 from 2 h. r-b: the site from 1 h. r-own: the job's
    // own. r-lapsed: its time is up at 30 min. r-gone: cancelled.
    // r-b200: on the unit that holds B200s only.
    cluster.reserve("r-b", "big-b", cluster.root(), 8, (0, HOUR, 3 * HOUR));
    cluster.reserve("r-a", "big-a", leaves[0], 8, (0, 2 * HOUR, 3 * HOUR));
    cluster.reserve("r-own", "short", leaves[1], 4, (0, 5 * MINUTE, 3 * HOUR));
    cluster.reserve(
        "r-lapsed",
        "old",
        leaves[1],
        4,
        (0, 20 * MINUTE, 30 * MINUTE),
    );
    cluster.reserve("r-gone", "left", leaves[1], 4, (0, HOUR, 3 * HOUR));
    cluster.reserve("r-b200", "b-job", leaves[2], 2, (0, HOUR, 3 * HOUR));
    cluster.reservations[4].cancel().unwrap();
    let snapshot = cluster.snapshot();
    let grant = |waiting: &PendingEntry, now_ms: u64| {
        BackfillAdvisor::grant(waiting, &cluster.reservations, &snapshot, at(now_ms))
    };

    // 45 minutes fit before the two that start at 1 h and 2 h; the
    // deadline is the earlier start. Sorted by ID, whatever the order
    // they were given in. The job's own is not listed, nor the
    // cancelled one, nor the one that starts at 20 min.
    let short = grant(&job("short", Some(45 * MINUTE), false), 0);
    assert_eq!(ids(&short), ["r-a", "r-b"]);
    assert_eq!(short.must_finish_by, Some(at(HOUR)));
    // 15 minutes fit before that one too.
    let quick = grant(&job("quick", Some(15 * MINUTE), false), 0);
    assert_eq!(ids(&quick), ["r-a", "r-b", "r-lapsed"]);
    assert_eq!(quick.must_finish_by, Some(at(20 * MINUTE)));
    // At 30 min its time is up, and it is no longer anyone's concern.
    let later = grant(&job("quick", Some(15 * MINUTE), false), 30 * MINUTE);
    assert_eq!(ids(&later), ["r-a", "r-b"]);
    assert_eq!(later.must_finish_by, Some(at(HOUR)));
    // 90 minutes from 30 past: gone by 2 h, not by 1 h.
    let medium = grant(&job("medium", Some(90 * MINUTE), false), 30 * MINUTE);
    assert_eq!(ids(&medium), ["r-a"]);
    assert_eq!(medium.must_finish_by, Some(at(2 * HOUR)));

    // The B200 unit's reservation concerns only a job that can run on
    // B200s.
    let mut either = job("either", Some(MINUTE), false);
    either.demand_models = models(&[common::H100, B200]);
    assert_eq!(ids(&grant(&either, 30 * MINUTE)), ["r-a", "r-b", "r-b200"]);
    let mut b_only = job("b-only", Some(MINUTE), false);
    b_only.demand_models = models(&[B200]);
    // The site holds B200s too.
    assert_eq!(ids(&grant(&b_only, 30 * MINUTE)), ["r-b", "r-b200"]);
    // A job that can run on nothing is in nobody's way.
    let mut nothing = job("nothing", Some(MINUTE), false);
    nothing.demand_models = models(&[]);
    assert!(grant(&nothing, 0).is_empty());
    // No reservations, no grant.
    assert!(BackfillAdvisor::grant(&job("j", Some(1), true), &[], &snapshot, at(0)).is_empty());
    let _ = wid("unused");
}

#[test]
fn windows_say_how_much_is_free_and_until_when() {
    let mut cluster = Cluster::hgx(2, 2);
    let leaves = cluster.leaves();
    // 6 GPUs of unit 0 and 16 of unit 1 are in use.
    cluster.hold("other", &(0..6).chain(16..32).collect::<Vec<_>>());
    cluster.reserve("r-site", "big", cluster.root(), 24, (0, 3 * HOUR, 4 * HOUR));
    cluster.reserve("r-unit", "medium", leaves[0], 8, (0, 2 * HOUR, 3 * HOUR));
    cluster.reserve("r-unit-2", "small", leaves[0], 2, (0, HOUR, 3 * HOUR));
    cluster.reserve("r-lapsed", "old", leaves[1], 4, (0, 10, 20));
    let snapshot = cluster.snapshot();
    let windows = BackfillAdvisor::windows(&cluster.reservations, &snapshot, at(MINUTE));
    // One per reserved domain, sorted by domain: the site, then unit 0
    // with the earlier of its two starts. Unit 1's reservation is over.
    assert_eq!(
        windows,
        [
            BackfillWindow {
                domain: cluster.root(),
                free_until: at(3 * HOUR),
                gpus: 10,
            },
            BackfillWindow {
                domain: leaves[0],
                free_until: at(HOUR),
                gpus: 10,
            },
        ]
    );
    // A window admits what fits it in size and time.
    let unit = windows[1];
    assert!(unit.admits(ms(59 * MINUTE), at(MINUTE), 10));
    assert!(!unit.admits(ms(59 * MINUTE), at(MINUTE), 11));
    assert!(!unit.admits(ms(HOUR), at(MINUTE), 1));

    // A window whose time has come is listed, and admits nothing.
    let closed = BackfillAdvisor::windows(&cluster.reservations, &snapshot, at(2 * HOUR));
    assert_eq!(closed.len(), 2);
    assert_eq!(closed[1].free_until, at(HOUR));
    assert!(!closed[1].admits(ms(0), at(2 * HOUR), 0));
    // Once every reservation on a domain is over, so is its window.
    let late = BackfillAdvisor::windows(&cluster.reservations, &snapshot, at(3 * HOUR));
    assert_eq!(late.len(), 1);
    assert_eq!(late[0].domain, cluster.root());
    assert!(BackfillAdvisor::windows(&[], &snapshot, at(0)).is_empty());
    // A window with nothing free.
    let mut full = cluster.clone();
    full.hold("more", &(6..16).collect::<Vec<_>>());
    let windows = BackfillAdvisor::windows(&full.reservations, &full.snapshot(), at(0));
    assert!(windows.iter().all(|window| window.gpus == 0));
}
