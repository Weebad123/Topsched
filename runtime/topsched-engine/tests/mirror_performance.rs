//! How fast the mirror is on the 20,480-GPU benchmark cluster: 80
//! scalable units of 32 HGX nodes of eight H100s, filled by real
//! cycles whose decisions are committed to the store.
//!
//! Measured, and bounded:
//!
//! * **load**: building a mirror from the full store;
//! * **apply**: taking in one store transaction, over the
//!   transactions of a cluster in steady churn, where workloads
//!   finish, are released and are replaced;
//! * **apply under a cycle**: the same while a cycle holds the inputs
//!   it was handed, so that the mirror has to copy what it writes to;
//! * **replay**: catching up on all of those transactions at once;
//! * **cycle inputs**: handing a cycle what it reads;
//! * **check**: recounting everything.
//!
//! The bounds are for release builds, which is how the engine runs:
//! `cargo test --release -p topsched-engine --test mirror_performance`.
//! In a debug build the tests are ignored.
//!
//! # What is asserted
//!
//! Medians, as in the other benchmarks of the workspace: a wall-clock
//! measurement on a machine with other work is interrupted for whole
//! time slices, and the median ignores the samples that were. The
//! slowest sample is printed beside it.

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::*;
use topsched_engine::snapshot_feed::MirrorChange;
use topsched_engine::topsched_core::prelude::*;
use topsched_engine::topsched_store::keys::ROOT;
use topsched_engine::topsched_store::watch::WatchResponse;
use topsched_engine::topsched_store::KvStore;

const GPUS: u32 = 20_480;

/// Limits are about ten times the slowest median measured in a
/// release build on the development machine (4 cores), over several
/// runs, so that they hold on a loaded or slower one and still catch
/// a mirror that has become an order of magnitude slower:
///
/// | What | Measured |
/// | --- | --- |
/// | load, about 20,600 keys | 75-165 ms |
/// | apply, one transaction (median 1 event) | 20-35 µs |
/// | apply, the largest transactions (about 260 events) | 0.3-0.7 ms |
/// | apply under a cycle, first transaction | 0.14-0.22 ms |
/// | replay, per event | 4-11 µs |
/// | cycle inputs | 0.8-2.1 ms |
/// | check | 29-48 ms |
const LOAD_LIMIT: Duration = Duration::from_millis(1_500);
const APPLY_LIMIT: Duration = Duration::from_micros(350);
const APPLY_LARGEST_LIMIT: Duration = Duration::from_millis(7);
const APPLY_SHARED_LIMIT: Duration = Duration::from_millis(3);
const REPLAY_PER_EVENT_LIMIT: Duration = Duration::from_micros(110);
const INPUTS_LIMIT: Duration = Duration::from_millis(20);
const CHECK_LIMIT: Duration = Duration::from_millis(500);

fn median(samples: &[Duration]) -> Duration {
    let mut sorted = samples.to_vec();
    sorted.sort();
    sorted[sorted.len() / 2]
}

fn slowest(samples: &[Duration]) -> Duration {
    *samples.iter().max().unwrap()
}

fn timed<T>(run: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let value = run();
    (value, start.elapsed())
}

/// How many keys the store holds under `/v1/`.
fn key_count(store: &dyn KvStore) -> usize {
    let mut count = 0;
    let mut after: Option<Vec<u8>> = None;
    loop {
        let page = store
            .range(ROOT.as_bytes(), None, after.as_deref(), 1_000)
            .unwrap();
        count += page.kvs.len();
        after = page.kvs.last().map(|kv| kv.key.clone());
        if !page.more {
            return count;
        }
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn the_mirror_is_fast_on_the_20480_gpu_cluster() {
    // The benchmark cluster, filled to 95 % by real cycles.
    let (store, _) = seeded(80, 32);
    let mut driver = Driver::new(store.clone());
    assert_eq!(driver.mirror().topology.gpu_count(), GPUS as usize);
    let (_, filling) = timed(|| driver.fill(GPUS / 100 * 95, 256));
    let root = driver.mirror().topology.root();
    let held = GPUS - driver.mirror().snapshot.free(root, &H100);
    let running = driver.mirror().queues.running().len();
    let keys = key_count(&*store);
    assert!(held >= GPUS / 100 * 95, "{held} GPUs are held");
    assert!(running >= 300, "{running} workloads run");
    assert_same_as_fresh_load(driver.mirror(), &store);
    println!(
        "20,480-GPU cluster: {held} GPUs held by {running} workloads, {keys} keys, \
         store at revision {}; filled in {filling:?}",
        store.current_revision().get()
    );

    // Load.
    let loads: Vec<Duration> = (0..9)
        .map(|_| {
            let (mirror, took) = timed(|| load(&store));
            assert_eq!(mirror.revision, store.current_revision());
            black_box(mirror);
            took
        })
        .collect();

    // Apply, one transaction at a time, on a mirror of its own beside
    // the driver's, over a cluster in steady churn: every round 16
    // workloads finish, what finished the round before is released,
    // and 16 arrive and are placed.
    let mut mirror = load(&store);
    let mut watch = mirror.watch(&*store).unwrap();
    let start_of_churn = mirror.clone();
    let mut responses: Vec<WatchResponse> = Vec::new();
    let mut applies: Vec<(usize, Duration)> = Vec::new();
    let mut shared: Vec<Duration> = Vec::new();
    let mut total = MirrorChange::none(mirror.revision);
    for round in 0..24 {
        driver.submit_some(16, "normal", 64);
        driver.catch_up();
        let mut signals = driver.progress();
        for workload in driver.some_running(16) {
            signals.push(Signal::JobFinished { workload });
        }
        driver.step(signals);

        // Every other round a cycle holds the inputs it was handed
        // while the first of the transactions arrives.
        let held_by_a_cycle =
            (round % 2 == 1).then(|| mirror.cycle_inputs(Vec::new(), at(NOW), Epoch::new(1), 1));
        let mut first = true;
        while let Some(response) = watch.try_next() {
            let response = response.unwrap();
            let (change, took) = timed(|| mirror.apply(&response).unwrap());
            if first && held_by_a_cycle.is_some() {
                shared.push(took);
            } else {
                applies.push((response.events.len(), took));
            }
            first = false;
            total.merge(&change);
            responses.push(response);
        }
        drop(held_by_a_cycle);
    }
    assert_eq!(mirror.revision, store.current_revision());
    assert_eq!(mirror.differences(driver.mirror()), Vec::<String>::new());
    let events: usize = responses.iter().map(|response| response.events.len()).sum();
    assert!(responses.len() >= 1_000, "{} transactions", responses.len());
    assert!(
        total.released_gpus >= 1_000 && total.new_pending >= 300,
        "{total:?}"
    );

    let apply_times: Vec<Duration> = applies.iter().map(|(_, took)| *took).collect();
    let median_events = {
        let mut sizes: Vec<usize> = applies.iter().map(|(events, _)| *events).collect();
        sizes.sort_unstable();
        sizes[sizes.len() / 2]
    };
    let largest = applies.iter().map(|(events, _)| *events).max().unwrap();
    // The transactions within a tenth of the largest: placements of
    // the biggest gangs, with a claim for every GPU.
    let large: Vec<Duration> = applies
        .iter()
        .filter(|(events, _)| *events * 10 >= largest * 9)
        .map(|(_, took)| *took)
        .collect();

    // Replay: the whole churn again, on the mirror as it was before.
    let mut replayed = start_of_churn;
    let ((), replay) = timed(|| {
        for response in &responses {
            replayed.apply(response).unwrap();
        }
    });
    assert_eq!(replayed.differences(&mirror), Vec::<String>::new());
    let replay_per_event = replay / events as u32;

    // Cycle inputs.
    let inputs: Vec<Duration> = (0..200)
        .map(|_| {
            let (inputs, took) =
                timed(|| mirror.cycle_inputs(Vec::new(), at(NOW), Epoch::new(1), 1));
            black_box(inputs);
            took
        })
        .collect();

    // Check, and what it is for: the mirror that took in all of that
    // is sound, and is the mirror a fresh load gives.
    let checks: Vec<Duration> = (0..5)
        .map(|_| {
            let (found, took) = timed(|| mirror.check());
            assert_eq!(found, Vec::<String>::new());
            took
        })
        .collect();
    assert_same_as_fresh_load(&mirror, &store);
    assert_eq!(replayed.check(), Vec::<String>::new());

    println!(
        "mirror on the 20,480-GPU cluster, release build:\n  \
         load ({keys} keys):            median {:?}, slowest {:?}\n  \
         apply ({} transactions, median {median_events} events): median {:?}, slowest {:?}\n  \
         apply, largest ({} transactions of about {largest} events): median {:?}, slowest {:?}\n  \
         apply under a cycle ({} samples): median {:?}, slowest {:?}\n  \
         replay ({} transactions, {events} events): {replay:?}, {replay_per_event:?} per event\n  \
         cycle inputs:                  median {:?}, slowest {:?}\n  \
         check:                         median {:?}, slowest {:?}",
        median(&loads),
        slowest(&loads),
        applies.len(),
        median(&apply_times),
        slowest(&apply_times),
        large.len(),
        median(&large),
        slowest(&large),
        shared.len(),
        median(&shared),
        slowest(&shared),
        responses.len(),
        median(&inputs),
        slowest(&inputs),
        median(&checks),
        slowest(&checks),
    );

    assert!(
        median(&loads) < LOAD_LIMIT,
        "a load took {:?}",
        median(&loads)
    );
    assert!(
        median(&apply_times) < APPLY_LIMIT,
        "applying a transaction took {:?}",
        median(&apply_times)
    );
    assert!(
        median(&large) < APPLY_LARGEST_LIMIT,
        "applying a large transaction took {:?}",
        median(&large)
    );
    assert!(
        median(&shared) < APPLY_SHARED_LIMIT,
        "applying under a cycle took {:?}",
        median(&shared)
    );
    assert!(
        replay_per_event < REPLAY_PER_EVENT_LIMIT,
        "replaying took {replay_per_event:?} per event"
    );
    assert!(
        median(&inputs) < INPUTS_LIMIT,
        "cycle inputs took {:?}",
        median(&inputs)
    );
    assert!(
        median(&checks) < CHECK_LIMIT,
        "a check took {:?}",
        median(&checks)
    );
    // Following the store is far cheaper than reading it again: that
    // is what the watch is for.
    assert!(
        median(&apply_times) * 100 < median(&loads),
        "applying is not much cheaper than loading"
    );
}

/// A mirror that was away for the whole filling of the cluster and
/// could not follow, because the history is compacted, gets there by
/// loading, and to the same place.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "speed bounds are for release builds: cargo test --release"
)]
fn a_feed_left_behind_on_the_20480_gpu_cluster_catches_up_by_loading() {
    let (store, _) = seeded(80, 32);
    let mut behind =
        topsched_engine::snapshot_feed::MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    let mut driver = Driver::new(store.clone());
    driver.fill(GPUS / 2, 256);
    store.compact(store.current_revision()).unwrap();

    let (change, took) = timed(|| behind.poll().unwrap());
    assert!(change.reloaded);
    assert_eq!(behind.reloads(), 1);
    assert_eq!(
        behind.mirror().differences(driver.mirror()),
        Vec::<String>::new()
    );
    assert_eq!(behind.mirror().check(), Vec::<String>::new());
    println!(
        "a feed {} revisions behind caught up by loading in {took:?}",
        store.current_revision().get()
    );
    assert!(took < LOAD_LIMIT, "catching up took {took:?}");
}
