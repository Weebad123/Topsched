//! Stream integrity, measured: a subscription must hand out every
//! event once and in order while its streams are cut at random, ended
//! by the server for being too slow, and dropped with their
//! connections; and where events are gone for good it must say
//! exactly which.
//!
//! The server is the real one, with feeds the tests send into, so that
//! what was sent is known to the last event.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::{
    brisk, decision, decision_number, notice, notice_number, Chaotic, Plan, Proxy,
    DECISIONS_PER_CYCLE, NOTICES_PER_CYCLE,
};
use topsched_runtime::client::{RetryPolicy, RuntimeClient, SubscriptionStats};
use topsched_runtime::core::cycle::rng::{DetRng, SplitMix64};
use topsched_runtime::prelude::*;

/// What a subscription handed out, by the numbers of the fixtures'
/// events: an event, or a gap between two cycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Got {
    Event(u64),
    Gap { from: u64, to: u64 },
}

/// Checks what a subscription handed out against the `sent` events
/// numbered from zero, `per_cycle` to a cycle: every event once and in
/// order, and after a gap exactly the events of the cycles it names
/// missing. Returns how many events are missing.
fn check(got: &[Got], sent: u64, per_cycle: u64) -> u64 {
    let mut next = 0_u64;
    let mut missing = 0;
    // The cycle the last gap ended at, until an event follows it.
    let mut resumed_at = None;
    for item in got {
        match *item {
            Got::Event(n) => {
                assert_eq!(n, next, "out of order, repeated or skipped");
                next += 1;
                resumed_at = None;
            }
            Got::Gap { from, to } => {
                // It begins in the cycle the stream had got to: that
                // of its last event, or the one a gap just before it
                // ended at. It ends at the start of a later cycle,
                // which is whole.
                let had_got_to = resumed_at.unwrap_or(next.saturating_sub(1) / per_cycle);
                assert_eq!(from, had_got_to, "{item:?} at event {next}");
                resumed_at = Some(to);
                assert!(to > from, "{item:?}");
                let resumed = to * per_cycle;
                assert!(resumed >= next, "{item:?} goes back");
                missing += resumed - next;
                next = resumed;
            }
        }
    }
    assert_eq!(next, sent, "the stream ended early");
    missing
}

/// A consumer of notices that reads until it has `last`.
async fn read_notices(client: &RuntimeClient, last: u64) -> (Vec<Got>, SubscriptionStats) {
    let mut subscription = client.notices(Some(0)).await.expect("a subscription");
    let mut got = Vec::new();
    loop {
        let item = tokio::time::timeout(Duration::from_secs(60), subscription.next())
            .await
            .expect("an item in time")
            .expect("the subscription goes on")
            .unwrap_or_else(|error| panic!("after {} items: {error:?}", got.len()));
        match item {
            NoticeItem::Notice(id, body) => {
                let n = notice_number(id);
                // The notice itself, not just its number.
                assert_eq!((id, body), notice(n));
                got.push(Got::Event(n));
                if n == last {
                    return (got, subscription.stats());
                }
            }
            NoticeItem::Gap { from, to } => got.push(Got::Gap { from, to }),
        }
    }
}

async fn read_decisions(client: &RuntimeClient, last: u64) -> (Vec<Got>, SubscriptionStats) {
    let filter = DecisionFilter {
        workload: None,
        from_cycle: Some(0),
    };
    let mut subscription = client.decisions(filter).await.expect("a subscription");
    let mut got = Vec::new();
    loop {
        let item = tokio::time::timeout(Duration::from_secs(60), subscription.next())
            .await
            .expect("an item in time")
            .expect("the subscription goes on")
            .unwrap_or_else(|error| panic!("after {} items: {error:?}", got.len()));
        match item {
            DecisionItem::Decision(record) => {
                let n = decision_number(&record);
                assert_eq!(record, decision(n));
                got.push(Got::Event(n));
                if n == last {
                    return (got, subscription.stats());
                }
            }
            DecisionItem::Gap { from, to } => got.push(Got::Gap { from, to }),
        }
    }
}

/// Sends events `0..count` in bursts of up to `most`, a moment apart.
/// One burst in sixteen is a flood of `flood` events instead, if that
/// is not zero: more at once than a stream may fall behind by.
async fn produce<T>(
    sender: tokio::sync::broadcast::Sender<T>,
    make: fn(u64) -> T,
    count: u64,
    most: u64,
    flood: u64,
    seed: u64,
) -> tokio::sync::broadcast::Sender<T> {
    let mut rng = SplitMix64::for_stream(seed, "producer");
    let mut n = 0;
    while n < count {
        let burst = if flood > 0 && rng.below(16) == 0 {
            flood
        } else {
            1 + rng.below(most)
        };
        for _ in 0..burst.min(count - n) {
            let _ = sender.send(make(n));
            n += 1;
        }
        tokio::time::sleep(Duration::from_micros(200 + rng.below(1_500))).await;
    }
    sender
}

/// Sends events `0..count` twenty at a time, slowly enough for many
/// cuts to fall into it.
async fn slowly<T>(
    sender: tokio::sync::broadcast::Sender<T>,
    make: fn(u64) -> T,
    count: u64,
) -> tokio::sync::broadcast::Sender<T> {
    for n in 0..count {
        let _ = sender.send(make(n));
        if n % 20 == 19 {
            tokio::time::sleep(Duration::from_millis(8)).await;
        }
    }
    sender
}

/// What the runs of a test came to, all together.
#[derive(Default)]
struct Tally {
    delivered: u64,
    reconnects: u64,
    repeats: u64,
    gaps: u64,
    missing: u64,
    cuts: u64,
}

impl Tally {
    fn add(&mut self, stats: SubscriptionStats, missing: u64) {
        self.delivered += stats.delivered;
        self.reconnects += stats.reconnects;
        self.repeats += stats.repeats;
        self.gaps += stats.gaps;
        self.missing += missing;
    }
}

// ---------------------------------------------------------------------
// Streams cut at random
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_notice_once_and_in_order_while_streams_are_cut_at_random() {
    const RUNS: u64 = 6;
    const NOTICES: u64 = 3_000;
    let mut tally = Tally::default();
    for run in 0..RUNS {
        // The server keeps everything: nothing is ever gone for good.
        let (server, _decisions, notices) = Chaotic::fed_by_hand("node-a", 1 << 16, 1 << 16).await;
        let mut rng = SplitMix64::for_stream(run, "run");
        server.chaos.begin(
            Plan {
                before: 100 + rng.below(200),
                after: 0,
                // At every frame of messages, one stream in twelve to
                // one in four is cut.
                cut: 80 + rng.below(170),
                max_streak: 3,
            },
            run,
        );
        let client = server.client(brisk(), run).await;
        // A few at a time: many frames, and many places to cut.
        let producer = tokio::spawn(produce(notices, notice, NOTICES, 6, 0, run));
        let (got, stats) = read_notices(&client, NOTICES - 1).await;
        let _notices = producer.await.unwrap();

        // Every one, once, in order; and nothing missing.
        assert_eq!(check(&got, NOTICES, NOTICES_PER_CYCLE), 0, "run {run}");
        assert_eq!(got.len() as u64, NOTICES, "run {run}");
        assert_eq!((stats.delivered, stats.gaps), (NOTICES, 0), "run {run}");
        let cuts = server.chaos.seen("WatchNotices").cuts;
        // A stream cut before its first event may cost the same
        // reconnect two tries, so there can be fewer than cuts.
        assert!(
            cuts > 5 && stats.reconnects > 5,
            "run {run}: {stats:?}, {cuts} cuts"
        );
        tally.add(stats, 0);
        tally.cuts += cuts;
    }
    println!(
        "stream integrity: {RUNS} runs of {NOTICES} notices: {} handed out once each across {} \
         cuts and {} reconnects; {} repeats dropped; none missing",
        tally.delivered, tally.cuts, tally.reconnects, tally.repeats
    );
    assert_eq!(tally.delivered, RUNS * NOTICES);
    assert!(tally.repeats > 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_decision_once_and_in_order_while_streams_are_cut_at_random() {
    const RUNS: u64 = 6;
    const DECISIONS: u64 = 2_400;
    let mut tally = Tally::default();
    for run in 0..RUNS {
        let (server, decisions, _notices) = Chaotic::fed_by_hand("node-a", 1 << 16, 1 << 16).await;
        let mut rng = SplitMix64::for_stream(run, "run");
        server.chaos.begin(
            Plan {
                before: 100 + rng.below(200),
                after: 0,
                cut: 80 + rng.below(170),
                max_streak: 3,
            },
            run,
        );
        let client = server.client(brisk(), run).await;
        let producer = tokio::spawn(produce(decisions, decision, DECISIONS, 6, 0, run));
        let (got, stats) = read_decisions(&client, DECISIONS - 1).await;
        let _decisions = producer.await.unwrap();

        // Decisions of one cycle have no IDs to tell them apart by,
        // and still: every one, once, in order.
        assert_eq!(check(&got, DECISIONS, DECISIONS_PER_CYCLE), 0, "run {run}");
        assert_eq!((stats.delivered, stats.gaps), (DECISIONS, 0), "run {run}");
        let cuts = server.chaos.seen("WatchDecisions").cuts;
        // A stream cut before its first event may cost the same
        // reconnect two tries, so there can be fewer than cuts.
        assert!(
            cuts > 5 && stats.reconnects > 5,
            "run {run}: {stats:?}, {cuts} cuts"
        );
        tally.add(stats, 0);
        tally.cuts += cuts;
    }
    println!(
        "stream integrity: {RUNS} runs of {DECISIONS} decisions: {} handed out once each across \
         {} cuts and {} reconnects; {} repeats dropped; none missing",
        tally.delivered, tally.cuts, tally.reconnects, tally.repeats
    );
    assert_eq!(tally.delivered, RUNS * DECISIONS);
    assert!(tally.repeats > 0);
}

// ---------------------------------------------------------------------
// The server cuts a client off
// ---------------------------------------------------------------------

// These two run on one thread, so that a flood is sent whole before a
// stream can read any of it: every flood leaves every stream further
// behind than the server allows.

#[tokio::test]
async fn a_client_the_server_cuts_off_for_being_slow_resumes_and_misses_nothing() {
    const RUNS: u64 = 4;
    const NOTICES: u64 = 9_000;
    let mut tally = Tally::default();
    for run in 0..RUNS {
        // A stream may fall 64 notices behind; the server keeps them
        // all, so a client that was cut off can have them again.
        let (server, _decisions, notices) = Chaotic::fed_by_hand("node-a", 1 << 16, 64).await;
        let client = server.client(brisk(), run).await;
        let producer = tokio::spawn(produce(notices, notice, NOTICES, 40, 300, run));
        let (got, stats) = read_notices(&client, NOTICES - 1).await;
        let _notices = producer.await.unwrap();

        assert_eq!(check(&got, NOTICES, NOTICES_PER_CYCLE), 0, "run {run}");
        assert_eq!((stats.delivered, stats.gaps), (NOTICES, 0), "run {run}");
        // It was cut off, and came back, more than once.
        assert!(stats.reconnects >= 2, "run {run}: {stats:?}");
        tally.add(stats, 0);
    }
    println!(
        "stream integrity: {RUNS} runs of {NOTICES} notices to a slow client: {} handed out once \
         each across {} cut-offs; {} repeats dropped; none missing",
        tally.delivered, tally.reconnects, tally.repeats
    );
    assert_eq!(tally.delivered, RUNS * NOTICES);
}

#[tokio::test]
async fn what_the_server_no_longer_holds_is_a_gap_that_says_exactly_what_is_missing() {
    const RUNS: u64 = 4;
    const NOTICES: u64 = 9_000;
    let mut tally = Tally::default();
    for run in 0..RUNS {
        // The server keeps 256 notices, and a stream may fall 64
        // behind: a flood of 600 cuts a client off and takes away
        // what it would have come back for.
        let (server, _decisions, notices) = Chaotic::fed_by_hand("node-a", 256, 64).await;
        let client = server.client(brisk(), run).await;
        let producer = tokio::spawn(produce(notices, notice, NOTICES, 40, 600, run));
        let (got, stats) = read_notices(&client, NOTICES - 1).await;
        let _notices = producer.await.unwrap();

        // Every notice was handed out once and in order, or lies in a
        // gap; after each gap the stream is whole from the cycle it
        // names; and the last notice is there.
        let missing = check(&got, NOTICES, NOTICES_PER_CYCLE);
        let gaps = got
            .iter()
            .filter(|item| matches!(item, Got::Gap { .. }))
            .count() as u64;
        assert_eq!(stats.gaps, gaps, "run {run}");
        assert_eq!(stats.delivered + missing, NOTICES, "run {run}");
        assert!(
            gaps >= 2 && missing > 0,
            "run {run}: {stats:?}, {missing} missing"
        );
        tally.add(stats, missing);
    }
    println!(
        "stream integrity: {RUNS} runs of {NOTICES} notices past what the server keeps: {} \
         handed out once each, {} gaps that account for the other {}; {} reconnects",
        tally.delivered, tally.gaps, tally.missing, tally.reconnects
    );
    assert_eq!(tally.delivered + tally.missing, RUNS * NOTICES);
}

// ---------------------------------------------------------------------
// Connections that are cut
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn both_streams_survive_connections_that_are_cut_at_random() {
    const NOTICES: u64 = 4_000;
    const DECISIONS: u64 = 3_000;
    let (server, decisions, notices) = Chaotic::fed_by_hand("node-a", 1 << 16, 1 << 16).await;
    let proxy = Arc::new(Proxy::start(server.addr).await);
    let mut config = common::client_config(proxy.addr, None);
    config.retry = RetryPolicy {
        max_attempts: 12,
        base_delay_ms: 5,
        max_delay_ms: 100,
        jitter: true,
    };
    config.seed = 3;
    let client = RuntimeClient::connect(config).await.unwrap();

    let done = Arc::new(AtomicBool::new(false));
    let cutter = {
        let (proxy, done) = (proxy.clone(), done.clone());
        tokio::spawn(async move {
            let mut rng = SplitMix64::for_stream(11, "cuts");
            while !done.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(60 + rng.below(140))).await;
                proxy.cut();
            }
        })
    };
    let notice_producer = tokio::spawn(slowly(notices, notice, NOTICES));
    let decision_producer = tokio::spawn(slowly(decisions, decision, DECISIONS));
    let ((got_notices, notice_stats), (got_decisions, decision_stats)) = tokio::join!(
        read_notices(&client, NOTICES - 1),
        read_decisions(&client, DECISIONS - 1)
    );
    done.store(true, Ordering::Relaxed);
    cutter.await.unwrap();
    let _keep = (
        notice_producer.await.unwrap(),
        decision_producer.await.unwrap(),
    );

    assert_eq!(check(&got_notices, NOTICES, NOTICES_PER_CYCLE), 0);
    assert_eq!(check(&got_decisions, DECISIONS, DECISIONS_PER_CYCLE), 0);
    assert_eq!((notice_stats.delivered, notice_stats.gaps), (NOTICES, 0));
    assert_eq!(
        (decision_stats.delivered, decision_stats.gaps),
        (DECISIONS, 0)
    );
    println!(
        "stream integrity: {} connections cut under two streams: {NOTICES} notices across {} \
         reconnects and {DECISIONS} decisions across {}, each handed out once; {} repeats dropped",
        proxy.cuts(),
        notice_stats.reconnects,
        decision_stats.reconnects,
        notice_stats.repeats + decision_stats.repeats
    );
    assert!(proxy.cuts() >= 5, "{} cuts", proxy.cuts());
    assert!(notice_stats.reconnects >= 3 && decision_stats.reconnects >= 3);
}
