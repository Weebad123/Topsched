//! Speed of the store's state machine and its watch hub, in release
//! builds.
//!
//! These run with `cargo test --release`; a debug build skips them,
//! since its timings say nothing about the store.
//!
//! # What is asserted
//!
//! Each hot path is timed in batches short enough to usually run
//! undisturbed, and the bound is asserted on the median of the batch
//! averages, as in the core crates' performance tests: on a loaded
//! machine the mean over all calls measures the machine, and the median
//! ignores the batches the operating system interrupted. Slower code is
//! slower in every batch, so a real regression still fails. Each test
//! prints what it measured beside its bound.
//!
//! The bounds leave a wide margin over what a quiet machine measures,
//! so that they fail for a change in complexity, not for noise.

use std::hint::black_box;
use std::time::{Duration, Instant};

use topsched_model::ids::{DurationMs, Timestamp};
use topsched_store::txn::{Compare, Op, TxnRequest};
use topsched_store::watch::{WatchEvent, WatchHub};
use topsched_store::{MvccState, Revision};

/// The median of the per-call averages of batches of `per_batch` calls.
fn median_per_call(mut batches: Vec<Duration>, per_batch: usize) -> Duration {
    batches.sort_unstable();
    batches[batches.len() / 2] / u32::try_from(per_batch).unwrap()
}

/// Times `batches` batches of `per_batch` calls of `call`, which gets the
/// call's index.
fn measure(batches: usize, per_batch: usize, mut call: impl FnMut(usize)) -> Duration {
    let mut times = Vec::with_capacity(batches);
    for batch in 0..batches {
        let start = Instant::now();
        for i in 0..per_batch {
            call(batch * per_batch + i);
        }
        times.push(start.elapsed());
    }
    median_per_call(times, per_batch)
}

fn report(what: &str, typical: Duration, bound: Duration) {
    println!("{what:<48} {typical:>12.2?}   bound {bound:?}");
    assert!(
        typical <= bound,
        "{what}: {typical:?} per call, the bound is {bound:?}"
    );
}

fn key(i: usize) -> Vec<u8> {
    format!("/v1/workload/w-{i:07}").into_bytes()
}

/// A store of `keys` keys under `/v1/workload/`, each written
/// `versions` times, a revision per write, with values of 200 bytes.
fn filled(keys: usize, versions: usize) -> MvccState {
    let mut state = MvccState::default();
    let value = vec![7u8; 200];
    for _ in 0..versions {
        for chunk in (0..keys).collect::<Vec<_>>().chunks(1_000) {
            let ops = chunk.iter().map(|&i| Op::put(key(i), value.clone()));
            state.apply_txn(&TxnRequest::when([]).then(ops)).unwrap();
        }
    }
    state
}

/// A cheap, reproducible spread of indices.
fn spread(i: usize, n: usize) -> usize {
    (i.wrapping_mul(2_654_435_761)) % n
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn single_put_transactions() {
    let mut state = filled(50_000, 1);
    let value = vec![1u8; 200];
    let typical = measure(200, 1_000, |i| {
        let txn = TxnRequest::when([]).then([Op::put(key(spread(i, 50_000)), value.clone())]);
        black_box(state.apply_txn(&txn).unwrap());
    });
    report(
        "put of one key (50k keys)",
        typical,
        Duration::from_micros(20),
    );
}

/// What the engine does to commit an allocation: claim eight GPUs if all
/// are free and write the allocation with them, in one transaction.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn compare_and_swap_commits() {
    let mut state = filled(20_000, 1);
    let typical = measure(100, 200, |i| {
        let claims: Vec<Vec<u8>> = (0..8)
            .map(|g| format!("/v1/gpu_claim/{:010}", i * 8 + g).into_bytes())
            .collect();
        let txn = TxnRequest::when(claims.iter().map(|k| Compare::missing(k.clone())))
            .then(claims.iter().map(|k| Op::put(k.clone(), b"alloc".to_vec())))
            .then([Op::put(
                format!("/v1/allocation/a-{i}").into_bytes(),
                vec![3u8; 2_000],
            )])
            .otherwise(claims.iter().map(|k| Op::get(k.clone())));
        let (response, _) = state.apply_txn(&txn).unwrap();
        assert!(response.succeeded);
    });
    report(
        "commit of 8 GPU claims + allocation",
        typical,
        Duration::from_micros(150),
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn reads_now_and_in_the_past() {
    let state = filled(50_000, 8);
    let top = state.revision().get();
    let latest = measure(200, 2_000, |i| {
        black_box(state.get_at(&key(spread(i, 50_000)), None).unwrap());
    });
    report(
        "read of one key now (50k keys x 8 versions)",
        latest,
        Duration::from_micros(5),
    );
    let past = measure(200, 2_000, |i| {
        let at = Revision::new(1 + (spread(i, 7_919) as u64 % top));
        black_box(state.get_at(&key(spread(i, 50_000)), Some(at)).unwrap());
    });
    report(
        "read of one key at a past revision",
        past,
        Duration::from_micros(5),
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn range_pages() {
    let state = filled(50_000, 4);
    let at = Some(state.revision());
    let typical = measure(20, 5, |_| {
        let mut after: Option<Vec<u8>> = None;
        let mut total = 0;
        loop {
            let page = state
                .range_at(b"/v1/workload/", at, after.as_deref(), 1_000)
                .unwrap();
            total += page.kvs.len();
            after = page.kvs.last().map(|kv| kv.key.clone());
            if !page.more {
                break;
            }
        }
        assert_eq!(total, 50_000);
    });
    // Per key read, over a full scan in pages of 1 000.
    let per_key = typical / 50_000;
    report(
        "range read, per key (pages of 1 000)",
        per_key,
        Duration::from_micros(2),
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn history_replay_for_a_watch() {
    let mut state = filled(20_000, 2);
    // A thousand recent single-key revisions to replay.
    let from = state.revision().checked_next().unwrap();
    for i in 0..1_000 {
        state
            .apply_txn(&TxnRequest::when([]).then([Op::put(key(spread(i, 20_000)), b"x".to_vec())]))
            .unwrap();
    }
    let typical = measure(10, 5, |_| {
        let history = state.history_under(b"/v1/workload/", from).unwrap();
        assert_eq!(history.len(), 1_000);
    });
    report(
        "replay of 1 000 revisions over 20k keys",
        typical,
        Duration::from_millis(30),
    );
    let live_only = measure(50, 100, |_| {
        black_box(
            state
                .history_under(b"/v1/workload/", state.revision().checked_next().unwrap())
                .unwrap(),
        );
    });
    report(
        "replay for a watch from now",
        live_only,
        Duration::from_micros(5),
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn compaction_and_snapshots() {
    let mut times = Vec::new();
    for _ in 0..5 {
        let mut state = filled(50_000, 8);
        let revision = state.revision();
        let start = Instant::now();
        state.compact(revision).unwrap();
        times.push(start.elapsed());
        assert_eq!(state.version_count(), 50_000);
    }
    report(
        "compaction of 400k versions to 50k",
        median_per_call(times, 1),
        Duration::from_millis(400),
    );

    let state = filled(50_000, 2);
    let mut encode = Vec::new();
    let mut decode = Vec::new();
    let mut size = 0;
    for _ in 0..5 {
        let start = Instant::now();
        let bytes = state.snapshot_bytes().unwrap();
        encode.push(start.elapsed());
        let start = Instant::now();
        let back = MvccState::from_snapshot_bytes(&bytes).unwrap();
        decode.push(start.elapsed());
        size = bytes.len();
        assert_eq!(back.revision(), state.revision());
    }
    println!(
        "snapshot of 100k versions: {:.1} MiB",
        size as f64 / (1 << 20) as f64
    );
    // 100k values of 200 bytes: the snapshot is the values and little more.
    assert!(size < 100_000 * 260, "{size} bytes");
    report(
        "snapshot encode, 100k versions",
        median_per_call(encode, 1),
        Duration::from_millis(300),
    );
    report(
        "snapshot decode and check, 100k versions",
        median_per_call(decode, 1),
        Duration::from_millis(800),
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn lease_expiry_of_many_keys() {
    let mut times = Vec::new();
    for _ in 0..5 {
        let mut state = MvccState::default();
        for i in 0..10_000 {
            let lease = state
                .lease_grant(DurationMs::from_millis(10), Timestamp::from_millis(0))
                .unwrap();
            state
                .apply_txn(&TxnRequest::when([]).then([Op::put_leased(
                    key(i),
                    b"x".to_vec(),
                    lease,
                )]))
                .unwrap();
        }
        let start = Instant::now();
        let expiry = state.expire(Timestamp::from_millis(10)).unwrap();
        times.push(start.elapsed());
        assert_eq!(
            (expiry.expired.len(), expiry.events.len()),
            (10_000, 10_000)
        );
    }
    report(
        "expiry of 10k leases holding a key each",
        median_per_call(times, 1),
        Duration::from_millis(60),
    );
}

/// A thousand watchers, one per workload, and ten on the whole kind:
/// each revision reaches eleven of them.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn watch_dispatch_to_many_watchers() {
    let mut state = MvccState::default();
    let mut hub = WatchHub::new(1 << 16).unwrap();
    let mut streams: Vec<_> = (0..1_000)
        .map(|i| hub.register(key(i), Revision::new(1), Vec::new()))
        .collect();
    for _ in 0..10 {
        streams.push(hub.register(b"/v1/workload/".to_vec(), Revision::new(1), Vec::new()));
    }
    let mut produced: Vec<(Revision, Vec<WatchEvent>)> = Vec::new();
    for i in 0..20_000 {
        let (response, events) = state
            .apply_txn(&TxnRequest::when([]).then([Op::put(key(i % 1_000), b"x".to_vec())]))
            .unwrap();
        produced.push((response.revision, events));
    }
    let mut next = produced.iter();
    let typical = measure(20, 1_000, |_| {
        let (revision, events) = next.next().unwrap();
        hub.dispatch(*revision, events);
    });
    // Eleven sends of a cloned response: the cost is in the watchers
    // reached.
    report(
        "dispatch of one revision reaching 11 of 1 010",
        typical,
        Duration::from_micros(40),
    );
    // Everything arrived where it should.
    let received: usize = streams
        .iter_mut()
        .map(|s| std::iter::from_fn(|| s.try_next()).count())
        .sum();
    assert_eq!(received, 20_000 + 10 * 20_000);
}

/// Watchers a revision does not reach cost it nothing: ten thousand idle
/// ones must not slow a dispatch that reaches none of them.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn idle_watchers_cost_a_dispatch_nothing() {
    let mut state = MvccState::default();
    let mut hub = WatchHub::default();
    let mut streams: Vec<_> = (0..10_000)
        .map(|i| hub.register(key(i), Revision::new(1), Vec::new()))
        .collect();
    // Some streams are dropped: letting them go is part of the next
    // dispatch, and the rest still cost nothing.
    let kept = streams.split_off(100);
    drop(streams);
    assert_eq!(hub.len(), 10_000);
    let mut produced = Vec::new();
    for i in 0..20_000 {
        let (response, events) = state
            .apply_txn(&TxnRequest::when([]).then([Op::put(
                format!("/v1/queue/q-{i}").into_bytes(),
                b"x".to_vec(),
            )]))
            .unwrap();
        produced.push((response.revision, events));
    }
    let mut next = produced.iter();
    let typical = measure(20, 1_000, |_| {
        let (revision, events) = next.next().unwrap();
        hub.dispatch(*revision, events);
    });
    report(
        "dispatch reaching none of 10 000 watchers",
        typical,
        Duration::from_micros(2),
    );
    assert_eq!((kept.len(), hub.len()), (9_900, 9_900));
}
