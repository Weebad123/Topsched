//! Recovery of the redb backend: what a `RedbStore` holds after it is
//! closed, killed or refused a write, and what it does with a file
//! that is not what it left.
//!
//! The yardstick throughout is the state itself. A store's
//! `snapshot_bytes` are every key with its history and every lease, and
//! one state has one encoding; so "the same state" below means the same
//! bytes, and a `MemoryStore` driven through the same steps says what
//! those bytes must be.
//!
//! Needs the `redb` feature:
//!
//! ```sh
//! cargo test -p topsched-store --features redb --test redb_recovery
//! ```
//!
//! Every write here is synced to the disk, so the long tests take as
//! long as the disk takes: the checkpoint test makes 25 000 durable
//! commits.

mod common;

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use redb::{ReadableDatabase, ReadableTable, ReadableTableMetadata};
use topsched_model::ids::{DurationMs, Timestamp};
use topsched_store::codec::{Codec, PostcardCodec, SCHEMA_V1};
use topsched_store::redb as layout;
use topsched_store::txn::{Compare, Op, TxnRequest};
use topsched_store::{
    KvStore, LeaseId, MemoryStore, RedbConfig, RedbStats, RedbStore, Revision, StoreError,
    StoreLimits, TxnRecord,
};

use common::TempDir;

fn rev(n: u64) -> Revision {
    Revision::new(n)
}

fn ts(ms: u64) -> Timestamp {
    Timestamp::from_millis(ms)
}

fn ttl(ms: u64) -> DurationMs {
    DurationMs::from_millis(ms)
}

fn open_with(path: &Path, config: RedbConfig) -> RedbStore {
    RedbStore::open(path, StoreLimits::default(), config)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn open(path: &Path) -> RedbStore {
    open_with(path, RedbConfig::default())
}

fn try_open(path: &Path) -> Result<RedbStore, StoreError> {
    RedbStore::open(path, StoreLimits::default(), RedbConfig::default())
}

fn put<S: KvStore>(store: &S, key: &str, value: &str) -> Revision {
    store
        .txn(TxnRequest::when([]).then([Op::put(key, value)]))
        .unwrap()
        .revision
}

// ---------------------------------------------------------------------
// A workload any store can be driven through
// ---------------------------------------------------------------------

/// Drives a store through a fixed script of transactions, lease calls
/// and compactions. Step `i` is the same on every store, so two stores
/// driven through the same steps must answer alike and end alike.
#[derive(Default)]
struct Driver {
    /// The time the script has reached.
    now: u64,
    /// How many leases the script has been granted.
    granted: u64,
}

impl Driver {
    /// One of the leases granted so far, chosen by `i`; lease 1 if none
    /// has been, which the store does not hold.
    fn lease(&self, i: u64) -> LeaseId {
        LeaseId::new(1 + i % self.granted.max(1))
    }

    /// Does step `i` and returns what the store answered, as text.
    fn step<S: KvStore>(&mut self, store: &S, i: u64) -> String {
        let key = |n: u64| format!("/k/{:02}", n % 37);
        match i % 20 {
            3 => {
                let granted = store.lease_grant(ttl(40 + (i % 7) * 10), ts(self.now));
                self.granted += u64::from(granted.is_ok());
                format!("{granted:?}")
            }
            7 => format!(
                "{:?}",
                store.lease_keepalive(self.lease(i / 20), ts(self.now))
            ),
            11 => {
                self.now += 15;
                format!("{:?}", store.expire_leases(ts(self.now)))
            }
            13 if i % 60 == 13 => format!("{:?}", store.lease_revoke(self.lease(i / 60))),
            17 if i % 100 == 17 => {
                let target = store.current_revision().get().saturating_sub(5);
                format!("{:?}", store.compact(rev(target)))
            }
            _ => {
                let value = i.to_string();
                let txn = match i % 5 {
                    0 => TxnRequest::when([]).then([Op::put(key(i), value)]),
                    1 => TxnRequest::when([]).then([Op::put_leased(key(i), value, self.lease(i))]),
                    2 => TxnRequest::when([Compare::exists(key(i))])
                        .then([
                            Op::put(key(i), value.clone()).with_prev_kv(),
                            Op::delete(key(i + 1)),
                        ])
                        .otherwise([Op::put(key(i), value)]),
                    3 => TxnRequest::when([]).then([
                        Op::delete_prefix("/k/1").with_prev_kv(),
                        Op::put(format!("/j/{}", i % 5), value),
                        Op::range("/k/", 5),
                    ]),
                    _ => TxnRequest::when([]).then([
                        Op::put(key(i), value.clone()),
                        Op::put(key(i + 9), value),
                        Op::get(key(i)),
                    ]),
                };
                format!("{:?}", store.txn(txn))
            }
        }
    }
}

// ---------------------------------------------------------------------
// Closing and opening
// ---------------------------------------------------------------------

/// A store that is closed and opened again is the store it was: the
/// same state, byte for byte, as a store that was never closed.
#[test]
fn a_reopened_store_is_the_store_that_was_closed() {
    let dir = TempDir::new("reopen");
    let path = dir.file("store.redb");
    let config = RedbConfig {
        checkpoint_every: 64,
        ..RedbConfig::default()
    };
    let memory = MemoryStore::default();
    let (mut on_disk, mut in_memory) = (Driver::default(), Driver::default());

    let mut store = open_with(&path, config);
    let mut reopened = 0;
    for i in 1..=450 {
        let (a, b) = (on_disk.step(&store, i), in_memory.step(&memory, i));
        assert_eq!(a, b, "step {i} was answered differently");
        // Close at awkward moments: before and after checkpoints, and
        // right after a lease call, which is not in the log.
        if [1, 57, 63, 64, 65, 123, 199, 263, 311, 450].contains(&i) {
            let before = store.snapshot_bytes().unwrap();
            assert_eq!(before, memory.snapshot_bytes().unwrap(), "at step {i}");
            let revision = store.current_revision();
            drop(store);
            store = open_with(&path, config);
            assert_eq!(
                store.snapshot_bytes().unwrap(),
                before,
                "reopened at step {i}"
            );
            assert_eq!(store.current_revision(), revision);
            reopened += 1;
        }
    }
    assert_eq!(reopened, 10);
    // The script got somewhere: revisions, leases, compaction and
    // checkpoints all happened.
    assert!(store.current_revision() > rev(300));
    assert!(store.compacted_revision() > rev(100));
    assert!(on_disk.granted >= 20);
    let stats = store.stats().unwrap();
    assert!(stats.snapshot_revision.is_some());
    assert!(stats.log_records + stats.lease_records <= 64);
}

#[test]
fn a_new_file_is_an_empty_store_and_an_empty_store_reopens() {
    let dir = TempDir::new("empty");
    let path = dir.file("store.redb");
    let store = open(&path);
    assert_eq!(store.current_revision(), rev(0));
    assert_eq!(
        store.snapshot_bytes().unwrap(),
        MemoryStore::default().snapshot_bytes().unwrap()
    );
    assert_eq!(
        store.stats().unwrap(),
        RedbStats {
            log_records: 0,
            lease_records: 0,
            snapshot_revision: None,
            snapshot_bytes: 0,
            checkpoints: 0,
        }
    );
    drop(store);
    let store = open(&path);
    assert_eq!(store.current_revision(), rev(0));
    assert_eq!(put(&store, "k", "v"), rev(1));
}

#[test]
fn the_file_belongs_to_one_store_at_a_time() {
    let dir = TempDir::new("exclusive");
    let path = dir.file("store.redb");
    let store = open(&path);
    put(&store, "k", "v");
    // Open already: here, by a clone of the handle, or by anyone else.
    let clone = store.clone();
    assert!(matches!(try_open(&path), Err(StoreError::Backend(_))));
    drop(store);
    assert!(matches!(try_open(&path), Err(StoreError::Backend(_))));
    assert_eq!(clone.get(b"k", None).unwrap().unwrap().value, b"v");
    drop(clone);
    assert_eq!(open(&path).current_revision(), rev(1));

    // No directory, no store; and nothing is made up in its place.
    let missing = dir.path().join("no-such-directory").join("store.redb");
    assert!(matches!(try_open(&missing), Err(StoreError::Backend(_))));
    assert!(!missing.exists());
}

#[test]
fn settings_are_checked_and_limits_are_those_of_the_open() {
    let dir = TempDir::new("settings");
    let path = dir.file("store.redb");
    let none = RedbConfig {
        checkpoint_every: 0,
        ..RedbConfig::default()
    };
    assert!(matches!(
        RedbStore::open(&path, StoreLimits::default(), none),
        Err(StoreError::InvalidArgument(_))
    ));
    let no_room = RedbConfig {
        watch_capacity: 0,
        ..RedbConfig::default()
    };
    assert!(RedbStore::open(&path, StoreLimits::default(), no_room).is_err());
    let no_ops = StoreLimits {
        max_txn_ops: 0,
        ..StoreLimits::default()
    };
    assert!(RedbStore::open(&path, no_ops, RedbConfig::default()).is_err());

    let store = open(&path);
    put(&store, "k", &"x".repeat(1_000));
    drop(store);
    // Opened with tighter limits: they hold from now on, and what is
    // there stays readable.
    let tight = StoreLimits {
        max_value_bytes: 100,
        max_txn_bytes: 10_000,
        ..StoreLimits::default()
    };
    let store = RedbStore::open(&path, tight, RedbConfig::default()).unwrap();
    assert_eq!(store.get(b"k", None).unwrap().unwrap().value.len(), 1_000);
    assert_eq!(
        store
            .txn(TxnRequest::when([]).then([Op::put("k2", "x".repeat(101))]))
            .map(|_| ()),
        Err(StoreError::ValueTooLarge {
            size: 101,
            max: 100
        })
    );
    assert_eq!(put(&store, "k2", "small"), rev(2));
}

// ---------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------

#[test]
fn the_logs_are_replaced_by_a_snapshot_when_they_are_full() {
    let dir = TempDir::new("checkpoint-small");
    let path = dir.file("store.redb");
    let config = RedbConfig {
        checkpoint_every: 5,
        ..RedbConfig::default()
    };
    let store = open_with(&path, config);
    let counts = |store: &RedbStore| {
        let s = store.stats().unwrap();
        (
            s.log_records,
            s.lease_records,
            s.snapshot_revision.map(Revision::get),
            s.checkpoints,
        )
    };

    for i in 1..=5 {
        put(&store, &format!("k{i}"), "v");
    }
    assert_eq!(counts(&store), (5, 0, None, 0));
    // A transaction that changes nothing writes nothing.
    store
        .txn(TxnRequest::when([]).then([Op::get("k1"), Op::delete("none")]))
        .unwrap();
    assert_eq!(counts(&store), (5, 0, None, 0));
    // The sixth record finds the log full: the state before it becomes
    // the snapshot, and it is the log.
    put(&store, "k6", "v");
    assert_eq!(counts(&store), (1, 0, Some(5), 1));

    // Lease records count too, and are filed apart.
    let lease = store.lease_grant(ttl(100), ts(0)).unwrap();
    for now in 1..=3 {
        store.lease_keepalive(lease, ts(now)).unwrap();
    }
    assert_eq!(counts(&store), (1, 4, Some(5), 1));
    store.lease_keepalive(lease, ts(4)).unwrap();
    assert_eq!(counts(&store), (0, 1, Some(6), 2));
    let before = store.snapshot_bytes().unwrap();
    drop(store);
    let store = open_with(&path, config);
    assert_eq!(store.snapshot_bytes().unwrap(), before);
    assert_eq!(store.lease_keepalive(lease, ts(5)).unwrap(), ts(105));

    // Compacting writes the compacted state as the snapshot.
    put(&store, "k1", "w");
    put(&store, "k1", "x");
    store.compact(rev(7)).unwrap();
    let stats = store.stats().unwrap();
    assert_eq!((stats.log_records, stats.lease_records), (0, 0));
    assert_eq!(stats.snapshot_revision, Some(rev(8)));
    assert_eq!(
        stats.snapshot_bytes,
        store.snapshot_bytes().unwrap().len() as u64
    );
    // Compacting to where the store is compacted already writes nothing.
    store.compact(rev(7)).unwrap();
    assert_eq!(store.stats().unwrap().checkpoints, 1, "since this open");

    // On request.
    put(&store, "k2", "w");
    assert_eq!(store.stats().unwrap().log_records, 1);
    store.checkpoint().unwrap();
    let stats = store.stats().unwrap();
    assert_eq!(
        (stats.log_records, stats.snapshot_revision),
        (0, Some(rev(9)))
    );
    let before = store.snapshot_bytes().unwrap();
    drop(store);
    let store = open_with(&path, config);
    assert_eq!(store.snapshot_bytes().unwrap(), before);
    assert_eq!(store.compacted_revision(), rev(7));
    assert!(matches!(
        store.get(b"k1", Some(rev(6))),
        Err(StoreError::Compacted { .. })
    ));
}

/// 25 000 transactions with a checkpoint every 10 000 records: the log
/// never holds more than 10 000, and the store that is opened again is
/// the store that was closed.
#[test]
fn checkpoints_bound_the_log_over_25_000_transactions() {
    const TRANSACTIONS: u64 = 25_000;
    const CHECKPOINT_EVERY: u64 = 10_000;

    let dir = TempDir::new("checkpoint-25k");
    let path = dir.file("store.redb");
    let config = RedbConfig {
        checkpoint_every: CHECKPOINT_EVERY,
        ..RedbConfig::default()
    };
    let store = open_with(&path, config);
    let memory = MemoryStore::default();

    // Every transaction changes something, so each takes a revision
    // and makes a log record.
    let txn = |i: u64| {
        let key = format!("/v1/workload/w-{:04}", i % 3_000);
        let value = format!("spec {i}");
        match i % 10 {
            0 => TxnRequest::when([]).then([
                Op::put(key, value),
                Op::delete(format!("/v1/workload/w-{:04}", (i + 1) % 3_000)),
            ]),
            5 => TxnRequest::when([Compare::exists(key.clone())])
                .then([Op::put(key.clone(), value.clone())])
                .otherwise([Op::put(key, value)]),
            _ => TxnRequest::when([]).then([Op::put(key, value)]),
        }
    };

    let started = Instant::now();
    let mut longest_log = 0;
    for i in 1..=TRANSACTIONS {
        let response = store.txn(txn(i)).unwrap();
        assert_eq!(response.revision, rev(i));
        assert_eq!(memory.txn(txn(i)).unwrap(), response, "transaction {i}");
        // Around each checkpoint, and now and then.
        if i % CHECKPOINT_EVERY <= 2 || i % 500 == 0 {
            let stats = store.stats().unwrap();
            longest_log = longest_log.max(stats.log_records);
            assert!(
                stats.log_records <= CHECKPOINT_EVERY,
                "{} records in the log after transaction {i}",
                stats.log_records
            );
        }
    }
    let elapsed = started.elapsed();
    println!(
        "{TRANSACTIONS} durable transactions in {elapsed:.1?}: {:.0} per second",
        TRANSACTIONS as f64 / elapsed.as_secs_f64()
    );

    // Record 10 001 and record 20 001 each found the log full.
    let stats = store.stats().unwrap();
    assert_eq!(longest_log, CHECKPOINT_EVERY);
    assert_eq!(stats.checkpoints, 2);
    assert_eq!(stats.snapshot_revision, Some(rev(20_000)));
    assert_eq!(stats.log_records, 5_000);
    assert!(stats.log_records <= CHECKPOINT_EVERY);

    let before = store.snapshot_bytes().unwrap();
    assert_eq!(before, memory.snapshot_bytes().unwrap());
    drop(store);

    let started = Instant::now();
    let store = open_with(&path, config);
    println!(
        "reopened in {:.1?}: a snapshot of {:.1} MiB and {} log records",
        started.elapsed(),
        stats.snapshot_bytes as f64 / (1 << 20) as f64,
        stats.log_records
    );
    // Identical state: every key, every version of it, every revision.
    assert_eq!(store.current_revision(), rev(TRANSACTIONS));
    assert_eq!(store.snapshot_bytes().unwrap(), before);
    let reopened = store.stats().unwrap();
    assert!(reopened.log_records <= CHECKPOINT_EVERY);
    assert_eq!(
        (reopened.log_records, reopened.snapshot_revision),
        (5_000, Some(rev(20_000)))
    );
    // Reads of the past and the history for watches are there too.
    for at in [1, 9_999, 10_000, 10_001, 20_000, 24_999] {
        assert_eq!(
            store.range(b"", Some(rev(at)), None, 100).unwrap(),
            memory.range(b"", Some(rev(at)), None, 100).unwrap(),
            "at revision {at}"
        );
    }
    let mut watch = store.watch(b"/v1/workload/w-0007", rev(1)).unwrap();
    let mut expected = memory.watch(b"/v1/workload/w-0007", rev(1)).unwrap();
    let replay = |stream: &mut topsched_store::WatchStream| -> Vec<_> {
        std::iter::from_fn(|| stream.try_next()).collect()
    };
    let replayed = replay(&mut watch);
    assert_eq!(replayed, replay(&mut expected));
    assert!(replayed.len() >= 8);
    // And it goes on where it was.
    assert_eq!(
        store.txn(txn(TRANSACTIONS + 1)).unwrap().revision,
        rev(TRANSACTIONS + 1)
    );
}

// ---------------------------------------------------------------------
// A write that fails
// ---------------------------------------------------------------------

/// A commit that fails leaves the store as it was: in memory, on disk
/// and for its watchers.
#[test]
fn a_failed_commit_changes_nothing() {
    let dir = TempDir::new("failed-commit");
    let path = dir.file("store.redb");
    let store = open(&path);
    let lease = store.lease_grant(ttl(100), ts(0)).unwrap();
    put(&store, "a", "1");
    store
        .txn(TxnRequest::when([]).then([Op::put_leased("held", "1", lease)]))
        .unwrap();
    let mut watch = store.watch(b"", rev(3)).unwrap();

    let snapshot = store.snapshot_bytes().unwrap();
    let stats = store.stats().unwrap();
    let unchanged = |what: &str| {
        assert_eq!(
            store.snapshot_bytes().unwrap(),
            snapshot,
            "after a failed {what}"
        );
        assert_eq!(store.stats().unwrap(), stats, "after a failed {what}");
        assert_eq!(store.current_revision(), rev(2));
    };
    let refused = |result: Result<(), StoreError>, what: &str| match result {
        Err(StoreError::Backend(why)) => assert!(why.contains("injected"), "{what}: {why}"),
        other => panic!("{what}: {other:?}"),
    };

    store.fail_next_commits(1);
    refused(
        store
            .txn(TxnRequest::when([]).then([Op::put("a", "2"), Op::put("b", "2")]))
            .map(|_| ()),
        "transaction",
    );
    unchanged("transaction");
    assert_eq!(store.get(b"a", None).unwrap().unwrap().value, b"1");
    assert_eq!(store.get(b"b", None).unwrap(), None);
    assert!(
        watch.try_next().is_none(),
        "a watcher was told of a write that failed"
    );

    store.fail_next_commits(1);
    refused(store.lease_grant(ttl(10), ts(0)).map(|_| ()), "grant");
    unchanged("grant");

    store.fail_next_commits(1);
    refused(
        store.lease_keepalive(lease, ts(50)).map(|_| ()),
        "keepalive",
    );
    unchanged("keepalive");

    store.fail_next_commits(1);
    refused(store.lease_revoke(lease), "revoke");
    unchanged("revoke");
    assert!(store.get(b"held", None).unwrap().is_some());

    store.fail_next_commits(1);
    refused(store.expire_leases(ts(100)).map(|_| ()), "expiry");
    unchanged("expiry");

    store.fail_next_commits(1);
    refused(store.compact(rev(2)), "compaction");
    unchanged("compaction");
    assert_eq!(store.compacted_revision(), rev(0));
    assert!(store.get(b"a", Some(rev(1))).unwrap().is_some());

    store.fail_next_commits(1);
    refused(store.checkpoint(), "checkpoint");
    unchanged("checkpoint");
    assert!(watch.try_next().is_none());

    // Reads never needed the disk.
    store.fail_next_commits(3);
    assert_eq!(store.get(b"a", None).unwrap().unwrap().value, b"1");
    assert!(
        store
            .txn(TxnRequest::when([]).then([Op::get("a")]))
            .unwrap()
            .succeeded
    );
    store.fail_next_commits(0);

    // The store takes the next write as if nothing had happened: the
    // revision, and the lease ID, that the failed ones did not use.
    assert_eq!(put(&store, "a", "3"), rev(3));
    assert_eq!(watch.try_next().unwrap().unwrap().revision, rev(3));
    assert_eq!(
        store.lease_grant(ttl(1_000), ts(0)).unwrap(),
        LeaseId::new(lease.get() + 1)
    );
    assert_eq!(store.expire_leases(ts(100)).unwrap(), [lease]);
    assert_eq!(store.get(b"held", None).unwrap(), None);

    // What is on disk is what the store shows, failed writes and all.
    let before = store.snapshot_bytes().unwrap();
    drop(store);
    let store = open(&path);
    assert_eq!(store.snapshot_bytes().unwrap(), before);
    assert_eq!(store.get(b"a", None).unwrap().unwrap().value, b"3");
    assert_eq!(store.get(b"b", None).unwrap(), None);
}

/// The write that would checkpoint fails: neither its record nor the
/// snapshot is written, and the logs it would have emptied are whole.
#[test]
fn a_failed_checkpoint_keeps_the_logs() {
    let dir = TempDir::new("failed-checkpoint");
    let path = dir.file("store.redb");
    let config = RedbConfig {
        checkpoint_every: 4,
        ..RedbConfig::default()
    };
    let store = open_with(&path, config);
    for i in 1..=4 {
        put(&store, &format!("k{i}"), "v");
    }
    let stats = store.stats().unwrap();
    assert_eq!((stats.log_records, stats.snapshot_revision), (4, None));

    store.fail_next_commits(1);
    assert!(store
        .txn(TxnRequest::when([]).then([Op::put("k5", "v")]))
        .is_err());
    assert_eq!(store.stats().unwrap(), stats);
    let before = store.snapshot_bytes().unwrap();
    drop(store);
    let store = open_with(&path, config);
    assert_eq!(store.snapshot_bytes().unwrap(), before);
    assert_eq!(store.current_revision(), rev(4));
    // The next write makes the checkpoint that one did not.
    put(&store, "k5", "v");
    let stats = store.stats().unwrap();
    assert_eq!(
        (stats.log_records, stats.snapshot_revision),
        (1, Some(rev(4)))
    );
}

// ---------------------------------------------------------------------
// A file that is not what the store left
// ---------------------------------------------------------------------

/// A store with six revisions and two lease records, closed. With
/// `checkpointed`, the first four revisions and the first lease record
/// are in a snapshot.
///
/// | Revision | Change |
/// | --- | --- |
/// | 0 | lease 1 granted (lease record 0) |
/// | 1 | `a` = 1 |
/// | 2 | `b` = 2, under lease 1 |
/// | 3 | `c` = 3 |
/// | 4 | `a` = 4 |
/// | 4 | lease 1 kept alive (lease record 1, or 0 after a checkpoint) |
/// | 5 | `c` deleted |
/// | 6 | `d` = 6 |
fn seed(path: &Path, checkpointed: bool) -> Vec<u8> {
    let store = open(path);
    let lease = store.lease_grant(ttl(1_000), ts(0)).unwrap();
    put(&store, "a", "1");
    store
        .txn(TxnRequest::when([]).then([Op::put_leased("b", "2", lease)]))
        .unwrap();
    put(&store, "c", "3");
    put(&store, "a", "4");
    if checkpointed {
        store.checkpoint().unwrap();
    }
    store.lease_keepalive(lease, ts(10)).unwrap();
    store
        .txn(TxnRequest::when([]).then([Op::delete("c")]))
        .unwrap();
    put(&store, "d", "6");
    store.snapshot_bytes().unwrap()
}

/// Changes the file behind the store's back, in one redb transaction.
fn damage(path: &Path, change: impl FnOnce(&redb::WriteTransaction)) {
    let db = redb::Database::open(path).unwrap();
    let txn = db.begin_write().unwrap();
    change(&txn);
    txn.commit().unwrap();
}

fn log_bytes(path: &Path, revision: u64) -> Vec<u8> {
    let db = redb::Database::open(path).unwrap();
    let txn = db.begin_read().unwrap();
    let log = txn.open_table(layout::LOG_TABLE).unwrap();
    let bytes = log.get(revision).unwrap().unwrap().value().to_vec();
    bytes
}

fn set_log(txn: &redb::WriteTransaction, revision: u64, bytes: &[u8]) {
    let mut log = txn.open_table(layout::LOG_TABLE).unwrap();
    log.insert(revision, bytes).unwrap();
}

fn remove_log(txn: &redb::WriteTransaction, revision: u64) {
    let mut log = txn.open_table(layout::LOG_TABLE).unwrap();
    assert!(log.remove(revision).unwrap().is_some());
}

fn set_meta(txn: &redb::WriteTransaction, name: &str, value: u64) {
    let mut meta = txn.open_table(layout::META_TABLE).unwrap();
    meta.insert(name, value).unwrap();
}

/// Opens the damaged file and returns the error, which must say `why`.
#[track_caller]
fn refused(path: &Path, why: &str) -> StoreError {
    match try_open(path) {
        Ok(store) => panic!(
            "a damaged file was opened, at revision {}",
            store.current_revision()
        ),
        Err(error) => {
            assert!(
                error.to_string().contains(why),
                "expected `{why}` in: {error}"
            );
            error
        }
    }
}

#[test]
fn the_seed_is_laid_out_as_the_damage_tests_assume() {
    let dir = TempDir::new("seed");
    let path = dir.file("store.redb");
    let state = seed(&path, false);
    let store = open(&path);
    assert_eq!(store.snapshot_bytes().unwrap(), state);
    assert_eq!(store.current_revision(), rev(6));
    let stats = store.stats().unwrap();
    assert_eq!(
        (
            stats.log_records,
            stats.lease_records,
            stats.snapshot_revision
        ),
        (6, 2, None)
    );
    drop(store);

    let db = redb::Database::open(&path).unwrap();
    let txn = db.begin_read().unwrap();
    let meta = txn.open_table(layout::META_TABLE).unwrap();
    let number = |name: &str| meta.get(name).unwrap().unwrap().value();
    assert_eq!(number(layout::META_FORMAT_VERSION), layout::FORMAT_VERSION);
    assert_eq!(number(layout::META_CURRENT_REVISION), 6);
    assert_eq!(number(layout::META_COMPACTED_REVISION), 0);
    assert_eq!(number(layout::META_LEASE_RECORDS), 2);
    let leases = txn.open_table(layout::LEASE_TABLE).unwrap();
    let keys: Vec<(u64, u64)> = leases
        .iter()
        .unwrap()
        .map(|row| row.unwrap().0.value())
        .collect();
    assert_eq!(keys, [(0, 0), (4, 1)]);
    // Each log record is the record of its revision, postcard-encoded.
    let log = txn.open_table(layout::LOG_TABLE).unwrap();
    assert_eq!(log.len().unwrap(), 6);
    for row in log.iter().unwrap() {
        let (key, value) = row.unwrap();
        let record: TxnRecord = PostcardCodec.decode_as(value.value(), SCHEMA_V1).unwrap();
        assert_eq!(record.revision, rev(key.value()));
        assert_eq!(record.events.len(), 1);
        assert!(record.lease_changes.is_empty());
    }
    drop((log, leases, meta, txn, db));

    let dir = TempDir::new("seed-checkpointed");
    let path = dir.file("store.redb");
    seed(&path, true);
    let stats = open(&path).stats().unwrap();
    assert_eq!(
        (
            stats.log_records,
            stats.lease_records,
            stats.snapshot_revision
        ),
        (2, 1, Some(rev(4)))
    );
}

/// A revision missing from the log is an error, wherever it is missing
/// from; the store is not opened on what is left.
#[test]
fn a_gap_in_the_log_is_refused() {
    for (missing, why) in [
        (
            1,
            "the log holds revision 2 where revision 1 should follow revision 0",
        ),
        (
            3,
            "the log holds revision 4 where revision 3 should follow revision 2",
        ),
        (
            5,
            "the log holds revision 6 where revision 5 should follow revision 4",
        ),
        // The last one: nothing follows the gap to give it away, but
        // the store knows how far it had got.
        (
            6,
            "the log ends at revision 5 and the store had reached revision 6",
        ),
    ] {
        let dir = TempDir::new("gap");
        let path = dir.file("store.redb");
        let state = seed(&path, false);
        let saved = log_bytes(&path, missing);
        damage(&path, |txn| remove_log(txn, missing));
        let error = refused(&path, why);
        assert!(matches!(error, StoreError::Backend(_)), "{error:?}");
        // Refusing did not touch the file: with the record back, the
        // store opens, whole.
        refused(&path, why);
        damage(&path, |txn| set_log(txn, missing, &saved));
        assert_eq!(
            open(&path).snapshot_bytes().unwrap(),
            state,
            "revision {missing} restored"
        );
    }

    // A gap right after the snapshot, and a record from before it.
    let dir = TempDir::new("gap-after-snapshot");
    let path = dir.file("store.redb");
    seed(&path, true);
    let fifth = log_bytes(&path, 5);
    damage(&path, |txn| remove_log(txn, 5));
    refused(
        &path,
        "the log holds revision 6 where revision 5 should follow revision 4",
    );
    damage(&path, |txn| {
        set_log(txn, 5, &fifth);
        set_log(txn, 2, &fifth);
    });
    refused(
        &path,
        "the log holds revision 2 where revision 5 should follow revision 4",
    );
    // And one from after the end.
    damage(&path, |txn| {
        remove_log(txn, 2);
        set_log(txn, 9, &fifth);
    });
    refused(
        &path,
        "the log holds revision 9 where revision 7 should follow revision 6",
    );
}

#[test]
fn a_record_that_does_not_decode_is_refused() {
    let dir = TempDir::new("decode");
    let path = dir.file("store.redb");
    let state = seed(&path, false);
    let saved = log_bytes(&path, 4);

    let cases: [(&str, Vec<u8>); 5] = [
        ("garbage", vec![0xde, 0xad, 0xbe, 0xef, 0x00, 0x01]),
        ("empty", Vec::new()),
        ("cut short", saved[..saved.len() - 3].to_vec()),
        ("with bytes after it", [saved.as_slice(), &[0, 0]].concat()),
        ("of another schema version", {
            let mut bytes = saved.clone();
            bytes[2] = 2;
            bytes
        }),
    ];
    for (what, bytes) in cases {
        damage(&path, |txn| set_log(txn, 4, &bytes));
        let error = refused(&path, "log record of revision 4");
        assert!(matches!(error, StoreError::Codec(_)), "{what}: {error:?}");
    }
    // One flipped byte in the middle of a record either fails to decode
    // or decodes into a record that does not fit; it is never applied.
    for position in [3, saved.len() / 2, saved.len() - 1] {
        let mut bytes = saved.clone();
        bytes[position] ^= 0x55;
        damage(&path, |txn| set_log(txn, 4, &bytes));
        assert!(try_open(&path).is_err(), "byte {position} flipped");
    }
    damage(&path, |txn| set_log(txn, 4, &saved));
    assert_eq!(open(&path).snapshot_bytes().unwrap(), state);
}

/// Records that decode but are not the records of their place.
#[test]
fn a_record_out_of_place_is_refused() {
    let dir = TempDir::new("out-of-place");
    let path = dir.file("store.redb");
    let state = seed(&path, false);
    let (third, fourth) = (log_bytes(&path, 3), log_bytes(&path, 4));

    // Two records in each other's place.
    damage(&path, |txn| {
        set_log(txn, 3, &fourth);
        set_log(txn, 4, &third);
    });
    refused(
        &path,
        "log record of revision 3 holds a record of revision 4",
    );
    damage(&path, |txn| {
        set_log(txn, 3, &third);
        set_log(txn, 4, &fourth);
    });

    // A record of the right revision that does not follow from the
    // state before it: it says `a` held "9" where `a` held "1".
    let mut record: TxnRecord = PostcardCodec.decode_as(&fourth, SCHEMA_V1).unwrap();
    assert_eq!(record.events[0].prev.as_ref().unwrap().value, b"1");
    record.events[0].prev.as_mut().unwrap().value = b"9".to_vec();
    let forged = PostcardCodec.encode(&record, SCHEMA_V1).unwrap();
    damage(&path, |txn| set_log(txn, 4, &forged));
    refused(&path, "is not as the record found it");

    // One that claims a version the key is not at.
    let mut record: TxnRecord = PostcardCodec.decode_as(&fourth, SCHEMA_V1).unwrap();
    record.events[0].kv.version = 7;
    let forged = PostcardCodec.encode(&record, SCHEMA_V1).unwrap();
    damage(&path, |txn| set_log(txn, 4, &forged));
    refused(&path, "the change to \"a\" is malformed");

    // One that puts a key under a lease the store does not hold.
    let mut record: TxnRecord = PostcardCodec.decode_as(&fourth, SCHEMA_V1).unwrap();
    record.events[0].kv.lease = Some(LeaseId::new(77));
    let forged = PostcardCodec.encode(&record, SCHEMA_V1).unwrap();
    damage(&path, |txn| set_log(txn, 4, &forged));
    refused(&path, "the change to \"a\" is malformed");

    // A record with no events has no place in the log.
    let empty = PostcardCodec
        .encode(
            &TxnRecord {
                revision: rev(4),
                ..TxnRecord::default()
            },
            SCHEMA_V1,
        )
        .unwrap();
    damage(&path, |txn| set_log(txn, 4, &empty));
    refused(&path, "one that changes no key");

    damage(&path, |txn| set_log(txn, 4, &fourth));
    assert_eq!(open(&path).snapshot_bytes().unwrap(), state);
}

#[test]
fn damaged_lease_records_are_refused() {
    let dir = TempDir::new("lease-records");
    let path = dir.file("store.redb");
    let state = seed(&path, false);
    let take = |txn: &redb::WriteTransaction, key: (u64, u64)| -> Vec<u8> {
        let mut leases = txn.open_table(layout::LEASE_TABLE).unwrap();
        let bytes = leases.remove(key).unwrap().unwrap().value().to_vec();
        bytes
    };
    let give = |txn: &redb::WriteTransaction, key: (u64, u64), bytes: &[u8]| {
        let mut leases = txn.open_table(layout::LEASE_TABLE).unwrap();
        leases.insert(key, bytes).unwrap();
    };

    // The grant is gone: the first lease record there is number 1.
    let mut grant = Vec::new();
    damage(&path, |txn| grant = take(txn, (0, 0)));
    refused(&path, "lease record 0 is missing");
    damage(&path, |txn| give(txn, (0, 0), &grant));

    // The last one is gone: nothing follows it, but the count is short.
    let mut keepalive = Vec::new();
    damage(&path, |txn| keepalive = take(txn, (4, 1)));
    refused(&path, "1 lease record(s) are there and 2 were written");

    // Filed under a revision the log does not lead to, or under one
    // that is not the record's own.
    damage(&path, |txn| give(txn, (99, 1), &keepalive));
    refused(
        &path,
        "lease record 1 was made at revision 99, which the log does not lead to",
    );
    damage(&path, |txn| {
        take(txn, (99, 1));
        give(txn, (5, 1), &keepalive);
    });
    refused(
        &path,
        "lease record 1 at revision 5 holds a record of revision 4",
    );

    // Does not decode.
    damage(&path, |txn| {
        take(txn, (5, 1));
        give(txn, (4, 1), b"\x02\x00\x01\xff\xff\xff\xff");
    });
    let error = refused(&path, "lease record 1 at revision 4");
    assert!(matches!(error, StoreError::Codec(_)), "{error:?}");

    // The grant in the keepalive's place: lease 1 granted twice.
    damage(&path, |txn| give(txn, (4, 1), &grant));
    refused(
        &path,
        "lease record 1 at revision 4 holds a record of revision 0",
    );

    damage(&path, |txn| give(txn, (4, 1), &keepalive));
    assert_eq!(open(&path).snapshot_bytes().unwrap(), state);
}

#[test]
fn a_damaged_snapshot_or_meta_is_refused() {
    let dir = TempDir::new("snapshot");
    let path = dir.file("store.redb");
    let state = seed(&path, true);
    let row = || -> (u64, Vec<u8>) {
        let db = redb::Database::open(&path).unwrap();
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(layout::SNAPSHOT_TABLE).unwrap();
        let guard = table.get(layout::SNAPSHOT_KEY).unwrap().unwrap();
        let (revision, bytes) = guard.value();
        (revision, bytes.to_vec())
    };
    let set_row = |txn: &redb::WriteTransaction, revision: u64, bytes: &[u8]| {
        let mut table = txn.open_table(layout::SNAPSHOT_TABLE).unwrap();
        table
            .insert(layout::SNAPSHOT_KEY, (revision, bytes))
            .unwrap();
    };
    let (revision, bytes) = row();
    assert_eq!(revision, 4);

    // Does not decode.
    damage(&path, |txn| set_row(txn, 4, &bytes[..bytes.len() / 2]));
    let error = refused(&path, "snapshot: ");
    assert!(matches!(error, StoreError::Codec(_)), "{error:?}");
    damage(&path, |txn| set_row(txn, 4, b"not a snapshot"));
    assert!(matches!(refused(&path, "snapshot: "), StoreError::Codec(_)));
    // Decodes, and is not the snapshot of the revision the row names.
    damage(&path, |txn| set_row(txn, 3, &bytes));
    refused(
        &path,
        "the snapshot row says revision 3 and holds a state at revision 4",
    );
    // The snapshot is gone: the log then starts in the middle of nowhere.
    damage(&path, |txn| {
        let mut table = txn.open_table(layout::SNAPSHOT_TABLE).unwrap();
        table.remove(layout::SNAPSHOT_KEY).unwrap();
    });
    refused(
        &path,
        "the log holds revision 5 where revision 1 should follow revision 0",
    );
    damage(&path, |txn| set_row(txn, 4, &bytes));
    assert_eq!(open(&path).snapshot_bytes().unwrap(), state);

    // The numbers the store keeps about itself.
    damage(&path, |txn| set_meta(txn, layout::META_CURRENT_REVISION, 7));
    refused(
        &path,
        "the log ends at revision 6 and the store had reached revision 7",
    );
    damage(&path, |txn| set_meta(txn, layout::META_CURRENT_REVISION, 5));
    refused(
        &path,
        "the log ends at revision 6 and the store had reached revision 5",
    );
    damage(&path, |txn| {
        set_meta(txn, layout::META_CURRENT_REVISION, 6);
        set_meta(txn, layout::META_COMPACTED_REVISION, 2);
    });
    refused(
        &path,
        "the state is compacted to revision 0 and the store was compacted to revision 2",
    );
    damage(&path, |txn| {
        set_meta(txn, layout::META_COMPACTED_REVISION, 0);
        set_meta(txn, layout::META_LEASE_RECORDS, 3);
    });
    refused(&path, "1 lease record(s) are there and 3 were written");
    damage(&path, |txn| {
        let mut meta = txn.open_table(layout::META_TABLE).unwrap();
        meta.insert(layout::META_LEASE_RECORDS, 1).unwrap();
        meta.remove(layout::META_CURRENT_REVISION).unwrap();
    });
    refused(&path, "it does not record its current_revision");
    damage(&path, |txn| set_meta(txn, layout::META_CURRENT_REVISION, 6));
    assert_eq!(open(&path).snapshot_bytes().unwrap(), state);

    // A file of another format, and one that is no store of ours.
    damage(&path, |txn| set_meta(txn, layout::META_FORMAT_VERSION, 2));
    refused(&path, "format version 2; this build reads version 1");
    damage(&path, |txn| {
        let mut meta = txn.open_table(layout::META_TABLE).unwrap();
        meta.remove(layout::META_FORMAT_VERSION).unwrap();
    });
    refused(&path, "it holds data and no format version");
    damage(&path, |txn| set_meta(txn, layout::META_FORMAT_VERSION, 1));
    assert_eq!(open(&path).snapshot_bytes().unwrap(), state);

    let not_redb = dir.file("notes.txt");
    std::fs::write(&not_redb, "this is not a database").unwrap();
    assert!(matches!(try_open(&not_redb), Err(StoreError::Backend(_))));
    assert_eq!(std::fs::read(&not_redb).unwrap(), b"this is not a database");
}

// ---------------------------------------------------------------------
// A process that is killed
// ---------------------------------------------------------------------

/// Set for the child process: the file it is to write to.
const CHILD_DB: &str = "TOPSCHED_STORE_CRASH_CHILD_DB";

/// The settings both sides of the crash test open the store with.
/// Checkpoints are frequent, so that the kill can land in one.
const CRASH_CONFIG: RedbConfig = RedbConfig {
    checkpoint_every: 16,
    watch_capacity: 16,
};

/// Not a test of its own: the body of the process that
/// `a_killed_process_loses_nothing_it_acknowledged` starts and kills.
/// Drives the store through the script and reports each step once the
/// store has answered it.
#[test]
fn crash_child() {
    let Some(path) = std::env::var_os(CHILD_DB) else {
        return;
    };
    let store = open_with(Path::new(&path), CRASH_CONFIG);
    let mut driver = Driver::default();
    for i in 1..=1_000_000 {
        driver.step(&store, i);
        println!("ack {i}");
    }
}

/// A process is killed in the middle of writing. Whatever it was told
/// had been written is there when the file is opened again, nothing is
/// there that it did not write, and the store is whole: it holds the
/// state after some whole number of steps, at most one past the last
/// that was acknowledged.
///
/// The kill is of the process, not of the machine: it shows that no
/// write is ever half there and that nothing acknowledged is held back
/// in the process. That the device kept what it was told to sync is
/// the device's promise, which a test cannot check.
#[test]
fn a_killed_process_loses_nothing_it_acknowledged() {
    for kill_after in [30, 77, 140, 215] {
        let dir = TempDir::new("crash");
        let path = dir.file("store.redb");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["crash_child", "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD_DB, &path)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        // The last step the child reported, read from a line of its output.
        fn ack(acknowledged: &mut u64, line: &str) {
            // The first comes on the line the test harness starts.
            if let Some((_, step)) = line.rsplit_once("ack ") {
                let step: u64 = step.trim().parse().unwrap();
                assert_eq!(step, *acknowledged + 1, "steps are acknowledged in order");
                *acknowledged = step;
            }
        }
        let mut acknowledged = 0u64;
        // Let it get going, then kill it wherever it is.
        for line in lines.by_ref() {
            ack(&mut acknowledged, &line.unwrap());
            if acknowledged >= kill_after {
                break;
            }
        }
        child.kill().unwrap();
        child.wait().unwrap();
        // What it had already reported before it died counts too.
        for line in lines {
            ack(&mut acknowledged, &line.unwrap());
        }
        assert!(acknowledged >= kill_after);

        let recovered = open_with(&path, CRASH_CONFIG);
        let state = recovered.snapshot_bytes().unwrap();
        // The same steps on a store in memory: after which of them is
        // it in the recovered state?
        let memory = MemoryStore::default();
        let mut driver = Driver::default();
        for i in 1..=acknowledged {
            driver.step(&memory, i);
        }
        let mut steps = acknowledged;
        if memory.snapshot_bytes().unwrap() != state {
            // One more step may have been written and not yet reported.
            steps += 1;
            driver.step(&memory, steps);
        }
        assert_eq!(
            memory.snapshot_bytes().unwrap(),
            state,
            "killed after step {acknowledged}: the file holds neither the state after it nor \
             the state after the next"
        );
        assert_eq!(recovered.current_revision(), memory.current_revision());
        println!(
            "killed after {acknowledged} acknowledged steps: recovered {steps} steps, revision {}, {:?}",
            recovered.current_revision(),
            recovered.stats().unwrap()
        );

        // The recovered store carries on exactly as the other does.
        let mut on_disk = Driver {
            now: driver.now,
            granted: driver.granted,
        };
        for i in steps + 1..=steps + 60 {
            assert_eq!(
                on_disk.step(&recovered, i),
                driver.step(&memory, i),
                "step {i}"
            );
        }
        assert_eq!(
            recovered.snapshot_bytes().unwrap(),
            memory.snapshot_bytes().unwrap()
        );
    }
}
