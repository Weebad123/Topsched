//! Throughput of the two backends, in release builds.
//!
//! ```sh
//! cargo test -p topsched-store --release --features redb --test throughput -- --nocapture
//! ```
//!
//! A debug build skips these: its timings say nothing about the store.
//!
//! # What is asserted
//!
//! The in-memory store is measured against fixed floors, set several
//! times below what a quiet machine reaches.
//!
//! The redb store commits every write to the disk before it answers,
//! so its throughput is the disk's, and a fixed floor would measure the
//! machine. What is asserted of it is *efficiency*: how a commit of the
//! store compares with the cheapest durable commit redb itself can make
//! on the same disk, measured turn and turn about so that both see the
//! same disk at the same moments. The store may not cost much more.
//! Around that sit a floor low enough for any solid-state disk, and the
//! two things a store that syncs every write must still do well:
//! answer reads while a commit is on its way to the disk, and open
//! quickly.
//!
//! The files are made under the build's own directory, on the disk the
//! workspace is on, which is expected to be a local SSD; set
//! `TOPSCHED_STORE_TEST_DIR` to measure another. Each test prints what
//! it measured beside its bound.

mod common;

use std::thread;
use std::time::{Duration, Instant};

use topsched_store::txn::{Compare, Op, TxnRequest};
use topsched_store::{KvStore, MemoryStore, Revision};

fn key(i: usize) -> Vec<u8> {
    format!("/v1/workload/w-{i:06}").into_bytes()
}

fn per_second(count: usize, elapsed: Duration) -> f64 {
    count as f64 / elapsed.as_secs_f64()
}

#[track_caller]
fn at_least(what: &str, measured: f64, floor: f64, unit: &str) {
    println!("{what:<52} {measured:>12.0} {unit}   floor {floor:.0}");
    assert!(
        measured >= floor,
        "{what}: {measured:.0} {unit}, the floor is {floor:.0}"
    );
}

/// Eight threads add one to a counter by compare-and-swap, `each` times
/// each. Returns how long it took.
fn contended_increments<S: KvStore>(store: &S, each: usize) -> Duration {
    const KEY: &[u8] = b"/counter";
    let started = Instant::now();
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                let mut won = 0;
                while won < each {
                    let (compare, next) = match store.get(KEY, None).unwrap() {
                        None => (Compare::missing(KEY), 1u64),
                        Some(kv) => (
                            Compare::unchanged_since(KEY, kv.mod_revision),
                            u64::from_be_bytes(kv.value.as_slice().try_into().unwrap()) + 1,
                        ),
                    };
                    let txn = TxnRequest::when([compare]).then([Op::put(KEY, next.to_be_bytes())]);
                    won += usize::from(store.txn(txn).unwrap().succeeded);
                }
            });
        }
    });
    let elapsed = started.elapsed();
    assert_eq!(store.current_revision(), Revision::new(8 * each as u64));
    elapsed
}

// ---------------------------------------------------------------------
// In memory
// ---------------------------------------------------------------------

/// How many of `per_batch` calls of `call` a second, by the median of
/// `batches` batches: a batch the operating system interrupted does
/// not count against the store.
fn rate(batches: usize, per_batch: usize, mut call: impl FnMut(usize)) -> f64 {
    let mut times: Vec<Duration> = (0..batches)
        .map(|batch| {
            let started = Instant::now();
            for i in 0..per_batch {
                call(batch * per_batch + i);
            }
            started.elapsed()
        })
        .collect();
    times.sort_unstable();
    per_second(per_batch, times[times.len() / 2])
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "throughput is for release builds: cargo test --release"
)]
fn memory_store_throughput() {
    const KEYS: usize = 20_000;
    let store = MemoryStore::default();
    let value = vec![7u8; 200];
    let put = |i: usize| TxnRequest::when([]).then([Op::put(key(i % KEYS), value.clone())]);

    // One writer, a transaction per key.
    let alone = rate(20, 10_000, |i| {
        store.txn(put(i)).unwrap();
    });
    at_least(
        "memory: single-put transactions, one thread",
        alone,
        40_000.0,
        "txn/s",
    );

    // The same with a watcher on everything, reading as it goes.
    let from = store.current_revision().checked_next().unwrap();
    let mut watch = store.watch(b"", from).unwrap();
    let mut seen = 0;
    let watched = rate(20, 10_000, |i| {
        store.txn(put(i)).unwrap();
        seen += usize::from(watch.try_next().is_some());
    });
    assert_eq!(seen, 200_000, "the watcher missed a transaction");
    at_least("memory: the same, watched", watched, 25_000.0, "txn/s");

    // A commit unit of the engine: eight GPUs claimed if all are free,
    // and the allocation written with them.
    let claims = rate(20, 2_000, |i| {
        let gpus: Vec<Vec<u8>> = (0..8)
            .map(|g| format!("/v1/gpu_claim/{:010}", i * 8 + g).into_bytes())
            .collect();
        let txn = TxnRequest::when(gpus.iter().map(|gpu| Compare::missing(gpu.clone())))
            .then(gpus.iter().map(|gpu| Op::put(gpu.clone(), "alloc")))
            .then([Op::put(format!("/v1/allocation/a-{i}"), vec![3u8; 2_000])]);
        assert!(store.txn(txn).unwrap().succeeded);
    });
    at_least(
        "memory: commits of 8 GPU claims and an allocation",
        claims,
        5_000.0,
        "txn/s",
    );

    // Reads from four threads at once.
    const READS: usize = 400_000;
    let started = Instant::now();
    thread::scope(|scope| {
        for t in 0..4 {
            let store = &store;
            scope.spawn(move || {
                for i in 0..READS / 4 {
                    let found = store.get(&key((i * 7 + t) % KEYS), None).unwrap();
                    assert!(found.is_some());
                }
            });
        }
    });
    at_least(
        "memory: reads, four threads",
        per_second(READS, started.elapsed()),
        100_000.0,
        "reads/s",
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "throughput is for release builds: cargo test --release"
)]
fn memory_store_contended_compare_and_swap() {
    const EACH: usize = 5_000;
    let store = MemoryStore::default();
    let elapsed = contended_increments(&store, EACH);
    at_least(
        "memory: increments by compare-and-swap, 8 threads",
        per_second(8 * EACH, elapsed),
        20_000.0,
        "incr/s",
    );
}

// ---------------------------------------------------------------------
// On disk
// ---------------------------------------------------------------------

#[cfg(feature = "redb")]
mod on_disk {
    use std::sync::atomic::{AtomicBool, Ordering};

    use redb::{Database, TableDefinition};
    use topsched_store::{RedbConfig, RedbStore, StoreLimits};

    use super::*;
    use crate::common::TempDir;

    fn median(mut times: Vec<Duration>) -> Duration {
        times.sort_unstable();
        times[times.len() / 2]
    }

    /// The `p`th percentile of `times`, which are sorted.
    fn percentile(times: &[Duration], p: f64) -> Duration {
        times[((times.len() - 1) as f64 * p) as usize]
    }

    #[track_caller]
    fn at_most(what: &str, measured: Duration, bound: Duration) {
        println!("{what:<52} {measured:>12.2?}   bound {bound:?}");
        assert!(
            measured <= bound,
            "{what}: {measured:?}, the bound is {bound:?}"
        );
    }

    /// A store that never checkpoints by itself, so that what is timed
    /// is commits.
    fn open(dir: &TempDir) -> RedbStore {
        let config = RedbConfig {
            checkpoint_every: u64::MAX,
            ..RedbConfig::default()
        };
        RedbStore::open(dir.file("store.redb"), StoreLimits::default(), config).unwrap()
    }

    fn put(i: usize) -> TxnRequest {
        TxnRequest::when([]).then([Op::put(key(i), vec![7u8; 200])])
    }

    /// The store's durable commit against redb's own.
    ///
    /// The yardstick is the least a durable write can be: one row into
    /// one redb table, committed. The store's commit carries the record
    /// of the transaction and two numbers about itself; it should cost
    /// the same sync and little else.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "throughput is for release builds: cargo test --release"
    )]
    fn a_commit_costs_what_the_disk_costs() {
        const ROUNDS: usize = 150;
        const RAW: TableDefinition<'static, u64, &'static [u8]> = TableDefinition::new("raw");

        let dir = TempDir::new("throughput-commit");
        println!("measuring on {}", dir.path().display());
        let store = open(&dir);
        let raw = Database::create(dir.file("raw.redb")).unwrap();
        // About what the store writes for the same transaction.
        let row = vec![7u8; 480];

        let (mut store_times, mut raw_times) = (Vec::new(), Vec::new());
        for i in 0..ROUNDS {
            let started = Instant::now();
            let txn = raw.begin_write().unwrap();
            {
                let mut table = txn.open_table(RAW).unwrap();
                table.insert(i as u64, row.as_slice()).unwrap();
            }
            txn.commit().unwrap();
            raw_times.push(started.elapsed());

            let started = Instant::now();
            store.txn(put(i)).unwrap();
            store_times.push(started.elapsed());
        }
        let total: Duration = store_times.iter().sum();
        let (store_commit, raw_commit) = (median(store_times), median(raw_times));
        let efficiency = raw_commit.as_secs_f64() / store_commit.as_secs_f64();
        println!(
            "a durable commit: store {store_commit:.2?}, redb alone {raw_commit:.2?}: efficiency \
             {:.0}%",
            efficiency * 100.0
        );

        // The store's commit takes at most half as long again as redb's
        // own, give or take a fifth of a millisecond for a disk so fast
        // that the store's own work shows.
        at_most(
            "redb: a commit of the store",
            store_commit,
            raw_commit * 3 / 2 + Duration::from_micros(200),
        );
        // Any solid-state disk syncs in well under 50 ms.
        at_least(
            "redb: durable transactions, one thread",
            per_second(ROUNDS, total),
            20.0,
            "txn/s",
        );

        // Transactions that change nothing do not go to the disk at all.
        const READS: usize = 20_000;
        let started = Instant::now();
        for i in 0..READS {
            let read = TxnRequest::when([Compare::missing(key(i % ROUNDS))])
                .then([Op::put(key(i % ROUNDS), "x")])
                .otherwise([Op::get(key(i % ROUNDS))]);
            assert!(!store.txn(read).unwrap().succeeded);
        }
        at_least(
            "redb: transactions that change nothing",
            per_second(READS, started.elapsed()),
            50_000.0,
            "txn/s",
        );
        assert_eq!(store.stats().unwrap().log_records, ROUNDS as u64);
    }

    /// Reads are answered from memory while a commit is on its way to
    /// the disk: they wait for neither the sync nor the writer.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "throughput is for release builds: cargo test --release"
    )]
    fn reads_do_not_wait_for_the_disk() {
        const COMMITS: usize = 100;
        let dir = TempDir::new("throughput-reads");
        let store = open(&dir);
        for i in 0..50 {
            store.txn(put(i)).unwrap();
        }

        let done = AtomicBool::new(false);
        let (commits, mut reads) = thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut times = Vec::with_capacity(4_000_000);
                let mut i = 0;
                while !done.load(Ordering::Relaxed) {
                    let started = Instant::now();
                    let found = store.get(&key(i % 50), None).unwrap();
                    times.push(started.elapsed());
                    assert!(found.is_some());
                    i += 1;
                }
                times
            });
            let started = Instant::now();
            for i in 0..COMMITS {
                store.txn(put(50 + i)).unwrap();
            }
            let commits = started.elapsed();
            done.store(true, Ordering::Relaxed);
            (commits, reader.join().unwrap())
        });
        reads.sort_unstable();
        let commit = commits / COMMITS as u32;
        println!(
            "{} reads during {COMMITS} commits of {commit:.2?} each: median {:?}, p99 {:?}, \
             p99.9 {:?}, longest {:?}",
            reads.len(),
            percentile(&reads, 0.5),
            percentile(&reads, 0.99),
            percentile(&reads, 0.999),
            reads[reads.len() - 1],
        );
        // Had reads waited for commits, there would be about one read
        // per commit, each as long as a commit.
        at_least(
            "redb: reads answered per commit in flight",
            reads.len() as f64 / COMMITS as f64,
            200.0,
            "reads",
        );
        at_most(
            "redb: a read during commits, p99",
            percentile(&reads, 0.99),
            Duration::from_micros(100),
        );
        at_least(
            "redb: reads during commits, one thread",
            per_second(reads.len(), commits),
            100_000.0,
            "reads/s",
        );
    }

    /// Opening replays the log faster than it was written, by far.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "throughput is for release builds: cargo test --release"
    )]
    fn opening_replays_the_log_quickly() {
        const RECORDS: usize = 1_500;
        let dir = TempDir::new("throughput-open");
        let store = open(&dir);
        let started = Instant::now();
        for i in 0..RECORDS {
            store.txn(put(i % 400)).unwrap();
        }
        let written = started.elapsed();
        let state = store.snapshot_bytes().unwrap();
        drop(store);

        let mut opens = Vec::new();
        for _ in 0..5 {
            let started = Instant::now();
            let store = open(&dir);
            opens.push(started.elapsed());
            assert_eq!(store.snapshot_bytes().unwrap(), state);
        }
        let opened = median(opens);
        println!(
            "{RECORDS} records: written in {written:.2?}, replayed in {opened:.2?}, {:.0} times \
             faster",
            written.as_secs_f64() / opened.as_secs_f64()
        );
        at_least(
            "redb: log records replayed on open",
            per_second(RECORDS, opened),
            20_000.0,
            "rec/s",
        );

        // With a checkpoint there is nothing to replay.
        let store = open(&dir);
        store.checkpoint().unwrap();
        drop(store);
        let started = Instant::now();
        let store = open(&dir);
        at_most(
            "redb: open from a snapshot alone",
            started.elapsed(),
            Duration::from_millis(50),
        );
        assert_eq!(store.snapshot_bytes().unwrap(), state);
    }

    /// Writers that contend for one key still each get the disk in
    /// turn: the store adds no waiting of its own to the syncs.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "throughput is for release builds: cargo test --release"
    )]
    fn contended_writers_are_bound_by_the_disk_alone() {
        const EACH: usize = 25;
        let dir = TempDir::new("throughput-contended");
        let store = open(&dir);
        // What one thread manages alone, for comparison.
        let started = Instant::now();
        for i in 0..100 {
            store.txn(put(i)).unwrap();
        }
        let alone = per_second(100, started.elapsed());
        drop(store);

        let dir = TempDir::new("throughput-contended-8");
        let store = open(&dir);
        let together = per_second(8 * EACH, contended_increments(&store, EACH));
        println!("one writer {alone:.0} commits/s; eight contending for one key {together:.0}/s");
        // Seven losers per round cost reads, not syncs.
        at_least(
            "redb: contended increments, against one writer",
            together / alone * 100.0,
            50.0,
            "%",
        );
    }
}
