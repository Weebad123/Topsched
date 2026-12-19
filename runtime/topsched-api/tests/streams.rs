//! The feeds behind the API's streams: that a stream is whole and in
//! order, that replay joins what is buffered to what is sent without a
//! gap or a repeat, what ends a stream, who sees what, and how fast it
//! all goes.

mod common;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::broadcast;

use common::{job, tenant_id};
use topsched_api::streams::{
    Event, EventStream, Feed, FeedOptions, NoticeFeed, NoticeStream, StoreTenants, Tag,
    NOT_BUFFERED,
};
use topsched_api::topsched_engine::topsched_core::cycle::decisions::DecisionKind;
use topsched_api::topsched_engine::topsched_core::prelude::{DecisionRecord, Notice};
use topsched_api::topsched_engine::topsched_store::codec::{AnyCodec, Codec, SCHEMA_V1};
use topsched_api::topsched_engine::topsched_store::keys::Key;
use topsched_api::topsched_engine::topsched_store::txn::{Op, TxnRequest};
use topsched_api::topsched_engine::topsched_store::{KvStore, MemoryStore};
use topsched_api::topsched_engine::{NoticeId, WorkloadRecord};
use topsched_api::topsched_model::allocation::{Allocation, AllocationState, RankAssignment};
use topsched_api::topsched_model::constraints::{
    Constraints, GpuSelector, Preferences, SparePolicy,
};
use topsched_api::topsched_model::ids::{
    AllocationId, Attempt, DomainId, Epoch, GpuId, ReservationId, Revision, Timestamp, WorkloadId,
};
use topsched_api::topsched_model::reasons::{Reason, ReasonCode};
use topsched_api::topsched_model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_api::topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_api::{ApiError, Principal, Role};

/// An event of the tests: its number, and what the feed is to make of
/// it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ev {
    n: u64,
    cycle: u64,
    tenant: Option<&'static str>,
}

fn ev(n: u64, cycle: u64) -> Ev {
    Ev {
        n,
        cycle,
        tenant: None,
    }
}

/// A feed over a broadcast of `source` slots that the test sends into.
fn feed(
    source: usize,
    replay: usize,
    stream_buffer: usize,
    from_cycle: u64,
) -> (broadcast::Sender<Ev>, Feed<Ev>) {
    let (sender, receiver) = broadcast::channel(source);
    let feed = Feed::spawn(
        receiver,
        Arc::new(|event: &Ev| Tag {
            cycle: event.cycle,
            tenant: event.tenant.map(tenant_id),
        }),
        FeedOptions {
            replay,
            stream_buffer,
            from_cycle,
        },
    )
    .unwrap();
    (sender, feed)
}

/// Waits until the feed has taken in `count` events.
async fn taken_in(feed: &Feed<Ev>, count: u64) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while feed.stats().received < count {
        assert!(
            Instant::now() < deadline,
            "the feed took in {:?}",
            feed.stats()
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting until {what}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// The next `count` events of `stream`, each within a few seconds.
async fn take(stream: &mut EventStream<Ev>, count: usize) -> Vec<Arc<Event<Ev>>> {
    let mut events = Vec::with_capacity(count);
    for _ in 0..count {
        let next = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("an event in time");
        events.push(next.expect("the stream goes on").expect("no error"));
    }
    events
}

fn numbers(events: &[Arc<Event<Ev>>]) -> Vec<u64> {
    events.iter().map(|event| event.item.n).collect()
}

/// That nothing more comes for a moment.
async fn quiet(stream: &mut EventStream<Ev>) {
    let next = tokio::time::timeout(Duration::from_millis(50), stream.next()).await;
    assert!(next.is_err(), "unexpected {next:?}");
}

fn principal(tenants: Option<&[&str]>) -> Principal {
    Principal {
        subject: "someone".into(),
        role: Role::Viewer,
        tenants: tenants.map(|names| names.iter().map(|name| tenant_id(name)).collect()),
    }
}

// ---------------------------------------------------------------------
// Integrity
// ---------------------------------------------------------------------

#[tokio::test]
async fn a_stream_is_everything_sent_after_it_subscribed_in_order() {
    let (sender, feed) = feed(1_024, 64, 64, 0);
    for n in 0..10 {
        sender.send(ev(n, n / 3)).unwrap();
    }
    taken_in(&feed, 10).await;
    // Subscribed now: what was sent before is not shown.
    let mut stream = feed.subscribe(None).unwrap();
    quiet(&mut stream).await;
    for n in 10..40 {
        sender.send(ev(n, n / 3)).unwrap();
    }
    let events = take(&mut stream, 30).await;
    assert_eq!(numbers(&events), (10..40).collect::<Vec<_>>());
    // Numbered by the feed, one after the other, with the cycle the
    // tagger gave.
    for (event, n) in events.iter().zip(10_u64..) {
        assert_eq!(event.seq, n);
        assert_eq!(event.cycle, n / 3);
        assert_eq!(event.tenant, None);
    }
    quiet(&mut stream).await;
    assert_eq!(feed.stats().received, 40);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn many_streams_each_get_every_event_once_and_in_order() {
    const EVENTS: u64 = 20_000;
    const STREAMS: usize = 16;
    let (sender, feed) = feed(1 << 15, 1 << 15, 1 << 15, 0);
    let mut readers = Vec::new();
    for _ in 0..STREAMS {
        let mut stream = feed.subscribe(None).unwrap();
        readers.push(tokio::spawn(async move {
            let mut next = 0;
            while let Some(event) = stream.next().await {
                let event = event.expect("no error");
                assert_eq!(event.item.n, next, "out of order, repeated or skipped");
                assert_eq!(event.seq, next);
                next += 1;
            }
            next
        }));
    }
    for n in 0..EVENTS {
        sender.send(ev(n, n / 7)).unwrap();
    }
    // The broadcast ends: every stream ends after the last event.
    drop(sender);
    for reader in readers {
        assert_eq!(reader.await.unwrap(), EVENTS);
    }
    assert!(feed.stats().closed);
    assert_eq!(feed.stats().gaps, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_small_buffer_is_enough_for_readers_that_keep_up() {
    const EVENTS: u64 = 50_000;
    const BUFFER: u64 = 256;
    let (sender, feed) = feed(1_024, BUFFER as usize, BUFFER as usize, 0);
    let progress: Vec<Arc<AtomicU64>> = (0..4).map(|_| Arc::new(AtomicU64::new(0))).collect();
    let mut readers = Vec::new();
    for read in &progress {
        let mut stream = feed.subscribe(None).unwrap();
        let read = Arc::clone(read);
        readers.push(tokio::spawn(async move {
            let mut next = 0;
            while let Some(event) = stream.next().await {
                assert_eq!(event.expect("never cut off").item.n, next);
                next += 1;
                read.store(next, Ordering::Release);
            }
            next
        }));
    }
    // Sent no faster than the slowest reader reads: never more than
    // half a buffer ahead of it.
    for n in 0..EVENTS {
        while progress
            .iter()
            .any(|read| n - read.load(Ordering::Acquire) >= BUFFER / 2)
        {
            tokio::task::yield_now().await;
        }
        sender.send(ev(n, n)).unwrap();
    }
    drop(sender);
    for reader in readers {
        assert_eq!(reader.await.unwrap(), EVENTS);
    }
    // The ring never held more than it was told to.
    assert_eq!(feed.stats().buffered, BUFFER as usize);
}

// ---------------------------------------------------------------------
// Replay
// ---------------------------------------------------------------------

#[tokio::test]
async fn replay_gives_the_buffered_events_from_a_cycle_and_then_what_follows() {
    let (sender, feed) = feed(1_024, 64, 64, 0);
    // Three events a cycle.
    for n in 0..30 {
        sender.send(ev(n, n / 3)).unwrap();
    }
    taken_in(&feed, 30).await;
    let mut from_4 = feed.subscribe(Some(4)).unwrap();
    let mut from_0 = feed.subscribe(Some(0)).unwrap();
    let mut live = feed.subscribe(None).unwrap();
    // A cycle that has not come yet: nothing to replay.
    let mut later = feed.subscribe(Some(11)).unwrap();
    for n in 30..36 {
        sender.send(ev(n, n / 3)).unwrap();
    }
    assert_eq!(
        numbers(&take(&mut from_4, 24).await),
        (12..36).collect::<Vec<_>>()
    );
    assert_eq!(
        numbers(&take(&mut from_0, 36).await),
        (0..36).collect::<Vec<_>>()
    );
    assert_eq!(
        numbers(&take(&mut live, 6).await),
        (30..36).collect::<Vec<_>>()
    );
    // Cycle 10 is before the one asked for, though it was sent later.
    assert_eq!(numbers(&take(&mut later, 3).await), vec![33, 34, 35]);
    for stream in [&mut from_4, &mut from_0, &mut live, &mut later] {
        quiet(stream).await;
    }
}

#[tokio::test]
async fn a_cycle_the_ring_has_dropped_part_of_is_no_longer_buffered() {
    let (sender, feed) = feed(1_024, 6, 6, 0);
    assert_eq!(feed.stats().floor, Some(0));
    // Two events a cycle: cycles 0 to 3, and the ring holds six.
    for n in 0..8 {
        sender.send(ev(n, n / 2)).unwrap();
    }
    taken_in(&feed, 8).await;
    let stats = feed.stats();
    assert_eq!((stats.buffered, stats.floor), (6, Some(1)));
    assert_eq!(
        feed.subscribe(Some(0)).map(|_| ()),
        Err(ApiError::failed_precondition(NOT_BUFFERED))
    );
    assert_eq!(NOT_BUFFERED, "requested cycle no longer buffered");
    let mut whole = feed.subscribe(Some(1)).unwrap();
    assert_eq!(
        numbers(&take(&mut whole, 6).await),
        (2..8).collect::<Vec<_>>()
    );

    // One more event drops the first of cycle 1: the rest of cycle 1 is
    // still in the ring, and is not replayed for it would be half of it.
    sender.send(ev(8, 4)).unwrap();
    taken_in(&feed, 9).await;
    assert_eq!(feed.stats().floor, Some(2));
    assert!(feed.subscribe(Some(1)).is_err());
    let mut from_2 = feed.subscribe(Some(2)).unwrap();
    assert_eq!(
        numbers(&take(&mut from_2, 5).await),
        (4..9).collect::<Vec<_>>()
    );
    // Without a cycle, a stream always opens.
    feed.subscribe(None).unwrap();
}

#[tokio::test]
async fn a_feed_does_not_replay_cycles_from_before_it_began() {
    // The feed began when the cluster was at cycle 40.
    let (sender, feed) = feed(1_024, 64, 64, 40);
    for cycle in [0, 1, 39] {
        assert_eq!(
            feed.subscribe(Some(cycle)).map(|_| ()),
            Err(ApiError::failed_precondition(NOT_BUFFERED)),
            "{cycle}"
        );
    }
    let mut stream = feed.subscribe(Some(40)).unwrap();
    sender.send(ev(0, 40)).unwrap();
    assert_eq!(numbers(&take(&mut stream, 1).await), vec![0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn replay_and_live_join_without_a_gap_or_a_repeat() {
    const EVENTS: u64 = 30_000;
    const PER_CYCLE: u64 = 10;
    const CHUNK: u64 = 100;
    const BUFFER: u64 = 2_048;
    let (sender, feed) = feed(1 << 16, BUFFER as usize, BUFFER as usize, 0);
    // Between one chunk of events and the next, a stream that begins at
    // whatever the feed's floor then is, while the feeder is still
    // taking the chunk in.
    let mut readers = Vec::new();
    let mut progress: Vec<Arc<AtomicU64>> = Vec::new();
    let mut refused = 0;
    for chunk in 0..EVENTS / CHUNK {
        let sent = chunk * CHUNK;
        // No faster than the slowest stream reads: none is ever cut off
        // for falling behind.
        while progress
            .iter()
            .any(|read| sent - read.load(Ordering::Acquire) > BUFFER / 4)
        {
            tokio::task::yield_now().await;
        }
        for n in sent..sent + CHUNK {
            sender.send(ev(n, n / PER_CYCLE)).unwrap();
        }
        let (floor, mut stream) = loop {
            let floor = feed.stats().floor.expect("no events were lost");
            // The floor may rise between the look and the call.
            match feed.subscribe(Some(floor)) {
                Ok(stream) => break (floor, stream),
                Err(_) => refused += 1,
            }
        };
        // What it replays it is not behind by.
        let read = Arc::new(AtomicU64::new(sent + CHUNK));
        progress.push(Arc::clone(&read));
        readers.push(tokio::spawn(async move {
            let mut expected = None;
            let mut count = 0_u64;
            while let Some(event) = stream.next().await {
                let event = event.expect("no error");
                // From the first event of the cycle asked for...
                let next = *expected.get_or_insert(floor * PER_CYCLE);
                // ...every one, once, through the join with what is
                // sent live, to the end.
                assert_eq!(event.item.n, next, "from cycle {floor}");
                expected = Some(next + 1);
                count += 1;
                read.fetch_max(next + 1, Ordering::AcqRel);
            }
            (floor, expected, count)
        }));
    }
    // The broadcast ends: so does every stream, after the last event.
    drop(sender);
    assert_eq!(readers.len() as u64, EVENTS / CHUNK);
    println!(
        "feed: {} streams joined replay to live; {refused} retried",
        readers.len()
    );
    let mut began_late = 0;
    for reader in readers {
        let (floor, expected, count) = reader.await.unwrap();
        // Every one read to the very end, from the first event of the
        // cycle it asked for.
        assert_eq!(expected, Some(EVENTS), "from cycle {floor}");
        assert_eq!(count, EVENTS - floor * PER_CYCLE);
        began_late += u64::from(floor > 0);
    }
    // The ring holds 2 048 of the 30 000: most began past the start.
    assert!(
        began_late > 200,
        "{began_late} streams began past the first cycle"
    );
}

// ---------------------------------------------------------------------
// What ends a stream
// ---------------------------------------------------------------------

#[tokio::test]
async fn a_stream_that_falls_too_far_behind_is_ended_and_no_other() {
    const BUFFER: u64 = 8;
    let (sender, feed) = feed(1_024, BUFFER as usize, BUFFER as usize, 0);
    let mut slow = feed.subscribe(None).unwrap();
    let mut keeps_up = feed.subscribe(None).unwrap();

    // As far behind as allowed: nothing is lost.
    for n in 0..BUFFER {
        sender.send(ev(n, n)).unwrap();
    }
    taken_in(&feed, BUFFER).await;
    assert_eq!(
        numbers(&take(&mut keeps_up, 8).await),
        (0..8).collect::<Vec<_>>()
    );
    assert_eq!(
        numbers(&take(&mut slow, 8).await),
        (0..8).collect::<Vec<_>>()
    );

    // One more than allowed.
    for n in BUFFER..2 * BUFFER + 1 {
        sender.send(ev(n, n)).unwrap();
        taken_in(&feed, n + 1).await;
        // The other reads along.
        assert_eq!(numbers(&take(&mut keeps_up, 1).await), vec![n]);
    }
    let ended = slow.next().await.expect("an error, not silence");
    assert!(
        matches!(&ended, Err(ApiError::ResourceExhausted { message }) if message.contains("8 events behind")),
        "{ended:?}"
    );
    // And that was its end: not even what it could still have read.
    assert!(slow.next().await.is_none());
    assert!(slow.next().await.is_none());

    // The feed and the other stream are as they were.
    sender.send(ev(99, 99)).unwrap();
    assert_eq!(numbers(&take(&mut keeps_up, 1).await), vec![99]);
    assert_eq!(feed.stats().gaps, 0);
    // The one that was ended subscribes again.
    let mut again = feed.subscribe(None).unwrap();
    sender.send(ev(100, 100)).unwrap();
    assert_eq!(numbers(&take(&mut again, 1).await), vec![100]);
}

#[tokio::test]
async fn a_stream_exactly_at_the_limit_is_not_ended() {
    let (sender, feed) = feed(1_024, 4, 4, 0);
    let mut stream = feed.subscribe(None).unwrap();
    for round in 0..50_u64 {
        for n in round * 4..round * 4 + 4 {
            sender.send(ev(n, n)).unwrap();
        }
        taken_in(&feed, round * 4 + 4).await;
        let events = take(&mut stream, 4).await;
        assert_eq!(
            numbers(&events),
            (round * 4..round * 4 + 4).collect::<Vec<_>>()
        );
    }
}

#[tokio::test]
async fn when_the_broadcast_ends_streams_end_after_everything_sent() {
    let (sender, feed) = feed(1_024, 64, 64, 0);
    let mut stream = feed.subscribe(None).unwrap();
    for n in 0..5 {
        sender.send(ev(n, n)).unwrap();
    }
    drop(sender);
    assert_eq!(numbers(&take(&mut stream, 5).await), vec![0, 1, 2, 3, 4]);
    assert!(stream.next().await.is_none());
    until("the feed is closed", || feed.stats().closed).await;
    // A stream opened on a feed that has ended is at its end: after the
    // replay, if it asked for one.
    assert!(feed.subscribe(None).unwrap().next().await.is_none());
    let mut replayed = feed.subscribe(Some(3)).unwrap();
    assert_eq!(numbers(&take(&mut replayed, 2).await), vec![3, 4]);
    assert!(replayed.next().await.is_none());
}

#[tokio::test]
async fn a_feed_that_lost_events_ends_its_streams_and_says_what_it_still_holds() {
    // The engine's broadcast holds four; the feeder is not let run
    // while twenty are sent.
    let (sender, feed) = feed(4, 64, 64, 0);
    let mut before = feed.subscribe(None).unwrap();
    for n in 0..20 {
        sender.send(ev(n, n)).unwrap();
    }
    until("the feed noticed", || feed.stats().gaps == 1).await;
    taken_in(&feed, 4).await;

    // A stream that was open has missed events it will never get: it is
    // told so, and ended.
    let ended = before.next().await.expect("an error, not silence");
    assert!(
        matches!(ended, Err(ApiError::Unavailable { .. })),
        "{ended:?}"
    );
    assert!(before.next().await.is_none());

    // What the feed holds is the last four; of the first of them,
    // cycle 16, others may be among the lost.
    let stats = feed.stats();
    assert_eq!(
        (stats.received, stats.buffered, stats.floor),
        (4, 4, Some(17))
    );
    for cycle in [0, 15, 16] {
        assert_eq!(
            feed.subscribe(Some(cycle)).map(|_| ()),
            Err(ApiError::failed_precondition(NOT_BUFFERED)),
            "{cycle}"
        );
    }
    let mut replayed = feed.subscribe(Some(17)).unwrap();
    assert_eq!(numbers(&take(&mut replayed, 3).await), vec![17, 18, 19]);
    // Streams opened since are whole again.
    let mut after = feed.subscribe(None).unwrap();
    sender.send(ev(20, 20)).unwrap();
    assert_eq!(numbers(&take(&mut after, 1).await), vec![20]);
    assert_eq!(numbers(&take(&mut replayed, 1).await), vec![20]);
}

// ---------------------------------------------------------------------
// Who sees what
// ---------------------------------------------------------------------

#[tokio::test]
async fn a_caller_held_to_tenants_sees_the_events_of_those_alone() {
    let (sender, feed) = feed(1_024, 64, 64, 0);
    let mut everything = feed.subscribe(None).unwrap().visible_to(&principal(None));
    let mut acme = feed
        .subscribe(None)
        .unwrap()
        .visible_to(&principal(Some(&["acme"])));
    let mut both = feed
        .subscribe(None)
        .unwrap()
        .visible_to(&principal(Some(&["acme", "globex"])));
    let mut initech = feed
        .subscribe(None)
        .unwrap()
        .visible_to(&principal(Some(&["initech"])));
    let mut nobody = feed
        .subscribe(None)
        .unwrap()
        .visible_to(&principal(Some(&[])));

    let tenants = [Some("acme"), Some("globex"), None];
    for n in 0..30_u64 {
        let tenant = tenants[n as usize % 3];
        sender
            .send(Ev {
                n,
                cycle: n,
                tenant,
            })
            .unwrap();
    }
    assert_eq!(
        numbers(&take(&mut everything, 30).await),
        (0..30).collect::<Vec<_>>()
    );
    let of_acme = take(&mut acme, 10).await;
    assert_eq!(numbers(&of_acme), (0..30).step_by(3).collect::<Vec<_>>());
    assert!(of_acme
        .iter()
        .all(|event| event.tenant == Some(tenant_id("acme"))));
    // Neither another tenant's nor those that concern no tenant.
    assert_eq!(
        numbers(&take(&mut both, 20).await),
        (0..30).filter(|n| n % 3 != 2).collect::<Vec<_>>()
    );
    for stream in [&mut acme, &mut both, &mut initech, &mut nobody] {
        quiet(stream).await;
    }
    // The same holds for what is replayed.
    let mut replayed = feed
        .subscribe(Some(0))
        .unwrap()
        .visible_to(&principal(Some(&["globex"])));
    assert_eq!(
        numbers(&take(&mut replayed, 10).await),
        (1..30).step_by(3).collect::<Vec<_>>()
    );
    quiet(&mut replayed).await;
}

#[tokio::test]
async fn a_stream_that_shows_little_is_not_cut_off_for_what_it_skips() {
    // Two events in a thousand are shown; the stream reads on through
    // the rest.
    let (sender, feed) = feed(1 << 14, 64, 64, 0);
    let mut stream = feed
        .subscribe(None)
        .unwrap()
        .only(|event| event.n % 500 == 0);
    let reader = tokio::spawn(async move {
        let mut seen = Vec::new();
        while let Some(event) = stream.next().await {
            seen.push(event.expect("not cut off").item.n);
        }
        seen
    });
    for n in 0..5_000 {
        sender.send(ev(n, n)).unwrap();
        if n % 32 == 0 {
            taken_in(&feed, n).await;
            tokio::task::yield_now().await;
        }
    }
    drop(sender);
    assert_eq!(
        reader.await.unwrap(),
        (0..5_000).step_by(500).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------
// The tenants, from the store
// ---------------------------------------------------------------------

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

fn workload_of(id: &str, tenant: &str) -> Workload {
    Workload::new(
        wid(id),
        tenant_id(tenant),
        "research".parse().unwrap(),
        "a".parse().unwrap(),
        "normal".parse().unwrap(),
        WorkloadKind::Batch,
        vec![RoleSet::new("worker", 1, 1, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(common::H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        Timestamp::from_millis(1),
    )
    .unwrap()
}

fn put<T: serde::Serialize>(store: &MemoryStore, key: &Key, value: &T) {
    let bytes = AnyCodec::default().encode(value, SCHEMA_V1).unwrap();
    store
        .txn(TxnRequest::when([]).then([Op::put(key.to_bytes(), bytes)]))
        .unwrap();
}

/// A store with a workload of `acme` and one of `globex`, each with an
/// allocation and a reservation.
fn store_of_two_tenants() -> Arc<MemoryStore> {
    let store = Arc::new(MemoryStore::default());
    for (id, tenant, gpu) in [("a-job", "acme", 0), ("g-job", "globex", 1)] {
        put(
            &store,
            &Key::workload(&wid(id)),
            &WorkloadRecord::submitted(workload_of(id, tenant)),
        );
        let allocation = Allocation::new(
            AllocationId::new(format!("{id}-c1")).unwrap(),
            wid(id),
            Attempt::new(0),
            Epoch::new(1),
            vec![RankAssignment {
                rank: 0,
                role: "worker".into(),
                gpu: GpuId::new(gpu),
                nic: None,
            }],
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            AllocationState::Running,
        )
        .unwrap();
        put(&store, &Key::allocation(allocation.id()), &allocation);
        let reservation = Reservation::new(
            ReservationId::new(format!("{id}-r1")).unwrap(),
            wid(id),
            vec![DomainClaim::new(DomainId::new(0), 1).unwrap()],
            Timestamp::from_millis(1),
            Timestamp::from_millis(2),
            Timestamp::from_millis(3),
            ReservationState::Active,
        )
        .unwrap();
        put(&store, &Key::reservation(reservation.id()), &reservation);
    }
    store
}

fn aid(name: &str) -> AllocationId {
    AllocationId::new(name).unwrap()
}

/// Every kind of notice, about `job`, whose allocation and reservation
/// are named after it.
fn notices_about(job: &str, other: &str) -> Vec<Notice> {
    vec![
        Notice::CheckpointRequested {
            workload: wid(job),
            deadline: Timestamp::from_millis(9),
            reason: Reason::new(ReasonCode::PreemptionPending),
        },
        Notice::PreemptRequested {
            victim: wid(job),
            allocation: aid(&format!("{job}-c1")),
            requester: wid(other),
            deadline: Timestamp::from_millis(9),
        },
        Notice::ReleaseRequested {
            allocation: aid(&format!("{job}-c1")),
        },
        Notice::RebindRequired {
            allocation: aid(&format!("{job}-c1")),
            added: vec![GpuId::new(4)],
            removed: Vec::new(),
        },
        Notice::ReservationCreated(ReservationId::new(format!("{job}-r1")).unwrap()),
    ]
}

#[test]
fn the_store_says_which_tenant_a_notice_or_a_decision_concerns() {
    let tenants = StoreTenants::new(store_of_two_tenants());
    assert_eq!(tenants.of_workload(&wid("a-job")), Some(tenant_id("acme")));
    assert_eq!(
        tenants.of_workload(&wid("g-job")),
        Some(tenant_id("globex"))
    );
    assert_eq!(
        tenants.of_allocation(&aid("g-job-c1")),
        Some(tenant_id("globex"))
    );
    for notice in notices_about("a-job", "g-job") {
        assert_eq!(
            tenants.of_notice(&notice),
            Some(tenant_id("acme")),
            "{notice:?}"
        );
    }
    // A preemption concerns the victim, who is asked to act, and not
    // the one it makes room for.
    for notice in notices_about("g-job", "a-job") {
        assert_eq!(
            tenants.of_notice(&notice),
            Some(tenant_id("globex")),
            "{notice:?}"
        );
    }
    // What concerns no tenant, and what cannot be found.
    let unknown = [
        Notice::Warning {
            code: "slow".into(),
            detail: "a cycle took long".into(),
        },
        Notice::ReleaseRequested {
            allocation: aid("gone-c9"),
        },
        Notice::ReservationCreated(ReservationId::new("gone-r9").unwrap()),
        Notice::CheckpointRequested {
            workload: wid("gone"),
            deadline: Timestamp::from_millis(9),
            reason: Reason::new(ReasonCode::PreemptionPending),
        },
    ];
    for notice in unknown {
        assert_eq!(tenants.of_notice(&notice), None, "{notice:?}");
    }

    let decision = |workload: Option<&str>| DecisionRecord {
        cycle: 3,
        revision: Revision::new(9),
        policy_fingerprint: 1,
        workload: workload.map(wid),
        kind: DecisionKind::Placed,
        admission: None,
        scope: None,
        score: None,
        top_reasons: Vec::new(),
        notes: Vec::new(),
    };
    assert_eq!(
        tenants.of_decision(&decision(Some("a-job"))),
        Some(tenant_id("acme"))
    );
    assert_eq!(tenants.of_decision(&decision(Some("gone"))), None);
    assert_eq!(tenants.of_decision(&decision(None)), None);
    // The fixtures' own job is another tenant's than globex.
    assert_eq!(job("x", 1).tenant(), &tenant_id("acme"));
}

#[tokio::test]
async fn the_notice_feed_tags_each_notice_from_the_store_and_filters_by_it() {
    let (sender, receiver) = broadcast::channel(1_024);
    let feed = NoticeFeed::notices(
        receiver,
        StoreTenants::new(store_of_two_tenants()),
        FeedOptions {
            replay: 64,
            stream_buffer: 64,
            from_cycle: 0,
        },
    )
    .unwrap();
    let mut acme = feed
        .subscribe(None)
        .unwrap()
        .visible_to(&principal(Some(&["acme"])));
    let mut globex = feed
        .subscribe(None)
        .unwrap()
        .visible_to(&principal(Some(&["globex"])));
    let mut all = feed.subscribe(None).unwrap();

    let mut sent = Vec::new();
    let both = notices_about("a-job", "g-job")
        .into_iter()
        .chain(notices_about("g-job", "a-job"))
        .chain([Notice::Warning {
            code: "slow".into(),
            detail: "x".into(),
        }]);
    for (index, notice) in both.enumerate() {
        let id = NoticeId {
            cycle: 7,
            seq: index as u32 / 2,
            index: index as u32 % 2,
        };
        sender.send((id, notice.clone())).unwrap();
        sent.push((id, notice));
    }
    let everything = take_notices(&mut all, 11).await;
    assert_eq!(everything, sent);
    assert_eq!(take_notices(&mut acme, 5).await, sent[..5]);
    assert_eq!(take_notices(&mut globex, 5).await, sent[5..10]);
    // Every one is of its cycle.
    let mut replayed = feed.subscribe(Some(7)).unwrap();
    for _ in 0..11 {
        assert_eq!(replayed.next().await.unwrap().unwrap().cycle, 7);
    }
    assert!(feed.subscribe(Some(8)).is_ok());
}

/// The next `count` notices of `stream`.
async fn take_notices(stream: &mut NoticeStream, count: usize) -> Vec<(NoticeId, Notice)> {
    let mut items = Vec::with_capacity(count);
    for _ in 0..count {
        let next = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("a notice in time");
        items.push(
            next.expect("the stream goes on")
                .expect("no error")
                .item
                .clone(),
        );
    }
    items
}

// ---------------------------------------------------------------------
// Speed
// ---------------------------------------------------------------------

/// Events a second, at the least, that a feed carries from the
/// engine's broadcast to each of its streams. Far below what it does:
/// about 190 000 in a debug build on four cores with nothing else
/// running, and 125 000 beside the other tests of this file.
const MIN_EVENTS_PER_SECOND: f64 = 25_000.0;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_feed_carries_events_fast_to_every_stream() {
    const EVENTS: u64 = 200_000;
    const STREAMS: usize = 4;
    let (sender, feed) = feed(1 << 18, 1 << 18, 1 << 18, 0);
    let mut readers = Vec::new();
    for _ in 0..STREAMS {
        let mut stream = feed.subscribe(None).unwrap();
        readers.push(tokio::spawn(async move {
            let mut next = 0;
            let mut tenants = BTreeSet::new();
            while next < EVENTS {
                let event = stream.next().await.expect("more").expect("no error");
                assert_eq!(event.item.n, next);
                tenants.extend(event.tenant.clone());
                next += 1;
            }
            (Instant::now(), tenants.len())
        }));
    }
    let started = Instant::now();
    let producer = tokio::task::spawn_blocking(move || {
        for n in 0..EVENTS {
            let tenant = if n % 2 == 0 { Some("acme") } else { None };
            sender
                .send(Ev {
                    n,
                    cycle: n >> 6,
                    tenant,
                })
                .unwrap();
        }
        sender
    });
    let mut slowest = started;
    for reader in readers {
        let (finished, tenants) = reader.await.unwrap();
        assert_eq!(tenants, 1);
        slowest = slowest.max(finished);
    }
    let _sender = producer.await.unwrap();
    let took = slowest - started;
    let rate = EVENTS as f64 / took.as_secs_f64();
    println!(
        "feed: {EVENTS} events to each of {STREAMS} streams in {took:?}: {rate:.0} events/s a \
         stream"
    );
    assert_eq!(feed.stats().gaps, 0);
    assert!(
        rate >= MIN_EVENTS_PER_SECOND,
        "{rate:.0} events/s is below {MIN_EVENTS_PER_SECOND}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_event_reaches_a_waiting_stream_at_once() {
    let (sender, feed) = feed(1_024, 64, 64, 0);
    let mut stream = feed.subscribe(None).unwrap();
    let mut worst = Duration::ZERO;
    let mut total = Duration::ZERO;
    const ROUNDS: u32 = 500;
    for n in 0..u64::from(ROUNDS) {
        // The stream is asleep on the feed when the event is sent.
        let waiting = tokio::spawn(async move {
            let event = stream.next().await.expect("more").expect("no error");
            (Instant::now(), event.item.n, stream)
        });
        tokio::time::sleep(Duration::from_micros(200)).await;
        let sent = Instant::now();
        sender.send(ev(n, n)).unwrap();
        let (arrived, got, back) = waiting.await.unwrap();
        assert_eq!(got, n);
        stream = back;
        let took = arrived.saturating_duration_since(sent);
        worst = worst.max(took);
        total += took;
    }
    let mean = total / ROUNDS;
    println!("feed: an event reaches a waiting stream in {mean:?} on average, {worst:?} at worst");
    // Waking a thread and then a task is all there is to it: a few
    // milliseconds where threads wake slowly, far less elsewhere.
    assert!(mean < Duration::from_millis(50), "{mean:?} on average");
}
