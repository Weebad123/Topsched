//! What every backend must do, checked the same way on each.
//!
//! [`suite`] holds one generic function per behaviour,
//! `check_x<S: KvStore>(make: impl Fn() -> S)`, where `make` gives a
//! new, empty store. The `backends!` macro at the end turns each into a
//! test for [`MemoryStore`], and with the `redb` feature for
//! `RedbStore` on a temporary directory:
//!
//! ```sh
//! cargo test -p topsched-store --test conformance                  # memory
//! cargo test -p topsched-store --test conformance --features redb  # both
//! ```
//!
//! The functions use nothing but [`KvStore`] and what is built on it,
//! so a backend that passes them can stand in for any other.

mod common;

/// The responses that may wait for a watcher of the stores under test.
/// Small, so that falling behind is quick to bring about.
const WATCH_CAPACITY: usize = 8;

mod suite {
    use std::collections::BTreeSet;
    use std::sync::Barrier;
    use std::thread;
    use std::time::Duration;

    use topsched_core::prelude::{GpuId, PriorityClass, Tenant};
    use topsched_model::ids::{DurationMs, Timestamp};
    use topsched_store::codec::{Codec, JsonCodec, PostcardCodec};
    use topsched_store::keys::{Key, KeyKind};
    use topsched_store::traits::{CasOutcome, TypedStore};
    use topsched_store::txn::{CmpOp, Compare, CompareTarget, Op, OpResult, TxnRequest};
    use topsched_store::watch::{EventKind, WatchResponse, WatchStream};
    use topsched_store::{KeyValue, KvStore, LeaseId, Result, Revision, StoreError};

    fn rev(n: u64) -> Revision {
        Revision::new(n)
    }

    fn ts(ms: u64) -> Timestamp {
        Timestamp::from_millis(ms)
    }

    fn ttl(ms: u64) -> DurationMs {
        DurationMs::from_millis(ms)
    }

    /// Runs `ops` as one transaction with no conditions.
    fn run<S: KvStore>(store: &S, ops: impl IntoIterator<Item = Op>) -> Vec<OpResult> {
        store.txn(TxnRequest::when([]).then(ops)).unwrap().results
    }

    fn put<S: KvStore>(store: &S, key: &str, value: &str) -> Revision {
        store
            .txn(TxnRequest::when([]).then([Op::put(key, value)]))
            .unwrap()
            .revision
    }

    fn value<S: KvStore>(store: &S, key: &str, at: Option<u64>) -> Option<String> {
        store
            .get(key.as_bytes(), at.map(rev))
            .unwrap()
            .map(|kv| String::from_utf8(kv.value).unwrap())
    }

    fn keys(kvs: &[KeyValue]) -> Vec<String> {
        kvs.iter()
            .map(|kv| String::from_utf8(kv.key.clone()).unwrap())
            .collect()
    }

    /// Everything waiting in `stream`, without waiting for more.
    fn drain(stream: &mut WatchStream) -> Vec<Result<WatchResponse>> {
        std::iter::from_fn(|| stream.try_next()).collect()
    }

    /// The responses waiting in `stream`, none of which may be an error.
    fn responses(stream: &mut WatchStream) -> Vec<WatchResponse> {
        drain(stream).into_iter().map(Result::unwrap).collect()
    }

    /// The keys of a response's events, in order.
    fn event_keys(response: &WatchResponse) -> Vec<String> {
        response
            .events
            .iter()
            .map(|event| String::from_utf8(event.kv.key.clone()).unwrap())
            .collect()
    }

    // -----------------------------------------------------------------
    // Revisions
    // -----------------------------------------------------------------

    /// A store starts at revision zero; each transaction that changes
    /// something takes the next revision, whole; nothing else moves it.
    pub fn check_revisions<S: KvStore>(make: impl Fn() -> S) {
        let store = make();
        assert_eq!(store.current_revision(), rev(0));
        assert_eq!(store.compacted_revision(), rev(0));
        assert_eq!(store.get(b"a", None).unwrap(), None);
        assert_eq!(store.get(b"a", Some(rev(0))).unwrap(), None);
        assert_eq!(
            store.get(b"a", Some(rev(1))),
            Err(StoreError::FutureRevision {
                requested: rev(1),
                current: rev(0)
            })
        );

        assert_eq!(put(&store, "a", "1"), rev(1));

        // Many writes, one revision.
        let response = store
            .txn(TxnRequest::when([]).then([
                Op::put("b", "1"),
                Op::put("c", "1"),
                Op::put("d", "1"),
            ]))
            .unwrap();
        assert_eq!(response.revision, rev(2));
        assert_eq!(store.current_revision(), rev(2));
        for key in ["b", "c", "d"] {
            let kv = store.get(key.as_bytes(), None).unwrap().unwrap();
            assert_eq!(
                (kv.create_revision, kv.mod_revision, kv.version),
                (rev(2), rev(2), 1)
            );
        }

        // Reads, and deletes of what is not there, change nothing.
        let quiet = store
            .txn(TxnRequest::when([]).then([
                Op::get("a"),
                Op::range("", 10),
                Op::delete("nothing"),
                Op::delete_prefix("nothing/"),
            ]))
            .unwrap();
        assert_eq!(quiet.revision, rev(2));
        assert_eq!(store.current_revision(), rev(2));
        let empty = store.txn(TxnRequest::default()).unwrap();
        assert!(empty.succeeded && empty.results.is_empty());
        assert_eq!(empty.revision, rev(2));

        // A key counts its writes, and starts again after a delete.
        assert_eq!(put(&store, "a", "2"), rev(3));
        let kv = store.get(b"a", None).unwrap().unwrap();
        assert_eq!(
            (kv.create_revision, kv.mod_revision, kv.version),
            (rev(1), rev(3), 2)
        );
        run(&store, [Op::delete("a")]);
        assert_eq!(store.current_revision(), rev(4));
        assert_eq!(store.get(b"a", None).unwrap(), None);
        assert_eq!(put(&store, "a", "3"), rev(5));
        let kv = store.get(b"a", None).unwrap().unwrap();
        assert_eq!(
            (kv.create_revision, kv.mod_revision, kv.version),
            (rev(5), rev(5), 1)
        );

        // A refused transaction changes nothing, whatever it held.
        let refused = store.txn(TxnRequest::when([]).then([Op::put("e", "1"), Op::put("", "1")]));
        assert!(matches!(refused, Err(StoreError::KeyInvalid(_))));
        assert_eq!(store.current_revision(), rev(5));
        assert_eq!(store.get(b"e", None).unwrap(), None);
    }

    // -----------------------------------------------------------------
    // Compare-and-swap
    // -----------------------------------------------------------------

    /// The compares choose the branch; the branch is all that runs.
    pub fn check_compare_and_swap<S: KvStore>(make: impl Fn() -> S) {
        let store = make();

        // Success: the key is missing, and is put.
        let first = store
            .txn(TxnRequest::put_if_missing("/lock", "a").otherwise([Op::get("/lock")]))
            .unwrap();
        assert!(first.succeeded);
        assert_eq!(first.revision, rev(1));
        assert_eq!(first.results, [OpResult::Put { prev: None }]);

        // Failure: it is there now. The other branch runs, reads who
        // holds it, and the revision stays.
        let second = store
            .txn(TxnRequest::put_if_missing("/lock", "b").otherwise([Op::get("/lock")]))
            .unwrap();
        assert!(!second.succeeded);
        assert_eq!(second.revision, rev(1));
        let [OpResult::Get(Some(holder))] = second.results.as_slice() else {
            panic!("{:?}", second.results);
        };
        assert_eq!(holder.value, b"a");
        assert_eq!(value(&store, "/lock", None).as_deref(), Some("a"));

        // Swap only what was read: by the revision it was written at.
        let swap = |seen: Revision, new: &str| {
            store
                .txn(
                    TxnRequest::when([Compare::unchanged_since("/lock", seen)])
                        .then([Op::put("/lock", new).with_prev_kv()])
                        .otherwise([Op::put("/conflicts", new)]),
                )
                .unwrap()
        };
        let won = swap(rev(1), "c");
        assert!(won.succeeded);
        assert_eq!(won.revision, rev(2));
        let [OpResult::Put { prev: Some(prev) }] = won.results.as_slice() else {
            panic!("{:?}", won.results);
        };
        assert_eq!(prev.value, b"a");
        // The same swap again is too late. Its failure branch writes,
        // and that takes a revision like any write.
        let lost = swap(rev(1), "d");
        assert!(!lost.succeeded);
        assert_eq!(lost.revision, rev(3));
        assert_eq!(value(&store, "/lock", None).as_deref(), Some("c"));
        assert_eq!(value(&store, "/conflicts", None).as_deref(), Some("d"));

        // Every compare must hold.
        let holds =
            |compares: Vec<Compare>| store.txn(TxnRequest::when(compares)).unwrap().succeeded;
        assert!(holds(vec![
            Compare::exists("/lock"),
            Compare::value_is("/lock", "c"),
            Compare::new("/lock", CompareTarget::Version(CmpOp::Eq, 2)),
            Compare::new("/lock", CompareTarget::CreateRevision(CmpOp::Lt, rev(2))),
            Compare::new("/lock", CompareTarget::Lease(None)),
        ]));
        assert!(!holds(vec![
            Compare::exists("/lock"),
            Compare::value_is("/lock", "a"),
        ]));
        // A key that is not there has revision and version zero, and no
        // value to compare with.
        assert!(holds(vec![
            Compare::missing("/none"),
            Compare::new("/none", CompareTarget::ModRevision(CmpOp::Eq, rev(0))),
            Compare::new("/none", CompareTarget::Version(CmpOp::Eq, 0)),
        ]));
        assert!(!holds(vec![Compare::new(
            "/none",
            CompareTarget::Value(CmpOp::Ne, b"x".to_vec())
        )]));
        assert_eq!(store.current_revision(), rev(3));
    }

    // -----------------------------------------------------------------
    // Prefix deletes
    // -----------------------------------------------------------------

    /// A prefix delete takes every key under the prefix, and no other.
    pub fn check_prefix_deletes<S: KvStore>(make: impl Fn() -> S) {
        let store = make();
        run(
            &store,
            ["/a/1", "/a/2", "/a/3", "/a", "/ab", "/b/1"].map(|key| Op::put(key, key)),
        );

        let results = run(&store, [Op::delete_prefix("/a/").with_prev_kv()]);
        let [OpResult::Delete { deleted, prevs }] = results.as_slice() else {
            panic!("{results:?}");
        };
        assert_eq!(*deleted, 3);
        assert_eq!(keys(prevs), ["/a/1", "/a/2", "/a/3"], "in key order");
        assert!(prevs.iter().all(|kv| kv.mod_revision == rev(1)));
        assert_eq!(store.current_revision(), rev(2));

        // Its neighbours are still there.
        let left = store.range(b"", None, None, 100).unwrap();
        assert_eq!(keys(&left.kvs), ["/a", "/ab", "/b/1"]);
        // And the deleted are still read where they were.
        assert_eq!(
            store
                .range(b"/a/", Some(rev(1)), None, 100)
                .unwrap()
                .kvs
                .len(),
            3
        );

        // Nothing under it now: nothing deleted, no new revision.
        let results = run(&store, [Op::delete_prefix("/a/")]);
        assert_eq!(
            results,
            [OpResult::Delete {
                deleted: 0,
                prevs: Vec::new()
            }]
        );
        assert_eq!(store.current_revision(), rev(2));

        // Without `prev_kv` the count comes back alone.
        let results = run(&store, [Op::delete_prefix("/a")]);
        assert_eq!(
            results,
            [OpResult::Delete {
                deleted: 2,
                prevs: Vec::new()
            }]
        );
        assert_eq!(
            keys(&store.range(b"", None, None, 100).unwrap().kvs),
            ["/b/1"]
        );

        // Deleting everything is not a prefix delete, and a branch may
        // not also write under a prefix it deletes.
        assert!(matches!(
            store.txn(TxnRequest::when([]).then([Op::delete_prefix("")])),
            Err(StoreError::KeyInvalid(_))
        ));
        assert!(matches!(
            store.txn(TxnRequest::when([]).then([Op::delete_prefix("/b/"), Op::put("/b/2", "x")])),
            Err(StoreError::InvalidArgument(_))
        ));
        assert_eq!(store.current_revision(), rev(3));
    }

    // -----------------------------------------------------------------
    // Pagination
    // -----------------------------------------------------------------

    /// A range is read a page at a time, in key order, and a reader
    /// that keeps to one revision sees one state however long it takes.
    pub fn check_pagination<S: KvStore>(make: impl Fn() -> S) {
        let store = make();
        let names: Vec<String> = (0..25).map(|i| format!("/p/{i:02}")).collect();
        run(
            &store,
            names
                .iter()
                .map(|key| Op::put(key.as_str(), "old"))
                .chain([Op::put("/q/x", "other")]),
        );

        let first = store.range(b"/p/", None, None, 10).unwrap();
        assert_eq!(keys(&first.kvs), names[..10]);
        assert!(first.more);
        assert_eq!(first.revision, rev(1));

        // The store moves on between the pages.
        put(&store, "/p/05", "new");
        run(&store, [Op::delete("/p/15")]);
        put(&store, "/p/99", "new");

        let after = first.kvs.last().unwrap().key.clone();
        let second = store
            .range(b"/p/", Some(first.revision), Some(&after), 10)
            .unwrap();
        assert_eq!(keys(&second.kvs), names[10..20]);
        assert!(second.more);
        assert_eq!(second.revision, rev(1));
        let after = second.kvs.last().unwrap().key.clone();
        let third = store
            .range(b"/p/", Some(first.revision), Some(&after), 10)
            .unwrap();
        assert_eq!(keys(&third.kvs), names[20..]);
        assert!(!third.more);
        // The reader saw the state of revision 1, all of it, nothing new.
        let seen: Vec<&KeyValue> = first
            .kvs
            .iter()
            .chain(&second.kvs)
            .chain(&third.kvs)
            .collect();
        assert_eq!(seen.len(), 25);
        assert!(seen.iter().all(|kv| kv.value == b"old"));

        // Paging through the latest state, at every page size.
        let mut expected: Vec<String> = names.clone();
        expected.retain(|key| key != "/p/15");
        expected.push("/p/99".into());
        for limit in [1, 2, 7, 24, 25, 26, 100] {
            let mut read = Vec::new();
            let mut at = None;
            let mut after: Option<Vec<u8>> = None;
            loop {
                let page = store.range(b"/p/", at, after.as_deref(), limit).unwrap();
                assert!(page.kvs.len() <= limit as usize);
                at = Some(page.revision);
                after = page.kvs.last().map(|kv| kv.key.clone());
                read.extend(keys(&page.kvs));
                if !page.more {
                    break;
                }
            }
            assert_eq!(read, expected, "pages of {limit}");
        }
        // Exactly the rest is not "more".
        assert!(!store.range(b"/p/", None, None, 25).unwrap().more);
        assert!(store.range(b"/p/", None, None, 24).unwrap().more);
        let none = store.range(b"/p/", None, Some(b"/p/99"), 10).unwrap();
        assert!(none.kvs.is_empty() && !none.more);

        for limit in [0, 10_001] {
            assert!(matches!(
                store.range(b"/p/", None, None, limit),
                Err(StoreError::InvalidArgument(_))
            ));
        }
    }

    // -----------------------------------------------------------------
    // Historical reads
    // -----------------------------------------------------------------

    /// A read at a revision sees the store exactly as it was then.
    pub fn check_historical_reads<S: KvStore>(make: impl Fn() -> S) {
        let store = make();
        put(&store, "k", "v1"); // 1
        put(&store, "other", "x"); // 2
        put(&store, "k", "v3"); // 3
        run(&store, [Op::delete("k")]); // 4
        put(&store, "k", "v5"); // 5

        let expected = [None, Some("v1"), Some("v1"), Some("v3"), None, Some("v5")];
        for (at, want) in expected.iter().enumerate() {
            assert_eq!(
                value(&store, "k", Some(at as u64)).as_deref(),
                *want,
                "at revision {at}"
            );
        }
        assert_eq!(value(&store, "k", None).as_deref(), Some("v5"));

        // With the metadata it had then.
        let then = store.get(b"k", Some(rev(3))).unwrap().unwrap();
        assert_eq!(
            (then.create_revision, then.mod_revision, then.version),
            (rev(1), rev(3), 2)
        );
        let now = store.get(b"k", None).unwrap().unwrap();
        assert_eq!(
            (now.create_revision, now.mod_revision, now.version),
            (rev(5), rev(5), 1)
        );

        // Ranges too.
        let counts: Vec<usize> = (0..=5)
            .map(|at| store.range(b"", Some(rev(at)), None, 10).unwrap().kvs.len())
            .collect();
        assert_eq!(counts, [0, 1, 2, 2, 1, 2]);
        let page = store.range(b"", Some(rev(3)), None, 10).unwrap();
        assert_eq!(page.revision, rev(3));
        assert_eq!(keys(&page.kvs), ["k", "other"]);

        // The future cannot be read.
        assert_eq!(
            store.get(b"k", Some(rev(6))),
            Err(StoreError::FutureRevision {
                requested: rev(6),
                current: rev(5)
            })
        );
        assert!(matches!(
            store.range(b"", Some(rev(6)), None, 10),
            Err(StoreError::FutureRevision { .. })
        ));
    }

    // -----------------------------------------------------------------
    // Compaction
    // -----------------------------------------------------------------

    /// Compaction forgets what came before a revision, and nothing from
    /// it on.
    pub fn check_compaction<S: KvStore>(make: impl Fn() -> S) {
        let store = make();
        put(&store, "k", "v1"); // 1
        put(&store, "k", "v2"); // 2
        put(&store, "gone", "x"); // 3
        run(&store, [Op::delete("gone")]); // 4
        put(&store, "k", "v5"); // 5
        put(&store, "late", "y"); // 6

        let read_all = |store: &S| -> Vec<(Option<String>, Option<String>, usize)> {
            (4..=6)
                .map(|at| {
                    (
                        value(store, "k", Some(at)),
                        value(store, "gone", Some(at)),
                        store.range(b"", Some(rev(at)), None, 10).unwrap().kvs.len(),
                    )
                })
                .collect()
        };
        let before = read_all(&store);

        store.compact(rev(4)).unwrap();
        assert_eq!(store.compacted_revision(), rev(4));
        assert_eq!(
            store.current_revision(),
            rev(6),
            "compaction takes no revision"
        );
        assert_eq!(
            read_all(&store),
            before,
            "reads from the compacted revision on"
        );
        assert_eq!(value(&store, "k", None).as_deref(), Some("v5"));

        for at in 0..4 {
            let compacted = StoreError::Compacted {
                requested: rev(at),
                compacted: rev(4),
            };
            assert_eq!(store.get(b"k", Some(rev(at))), Err(compacted.clone()));
            assert_eq!(store.range(b"", Some(rev(at)), None, 10), Err(compacted));
        }

        // How the store came to revision 4 is gone, and so a watch
        // cannot start there. From the one after, it can.
        for from in [0, 1, 4] {
            assert_eq!(
                store.watch(b"", rev(from)).map(|_| ()),
                Err(StoreError::Compacted {
                    requested: rev(from),
                    compacted: rev(4)
                })
            );
        }
        let mut watch = store.watch(b"", rev(5)).unwrap();
        let revisions: Vec<u64> = responses(&mut watch)
            .iter()
            .map(|r| r.revision.get())
            .collect();
        assert_eq!(revisions, [5, 6]);

        // To the same revision again: nothing. Back: refused. Ahead of
        // the store: refused.
        store.compact(rev(4)).unwrap();
        assert_eq!(
            store.compact(rev(3)),
            Err(StoreError::Compacted {
                requested: rev(3),
                compacted: rev(4)
            })
        );
        assert_eq!(
            store.compact(rev(7)),
            Err(StoreError::FutureRevision {
                requested: rev(7),
                current: rev(6)
            })
        );
        assert_eq!(store.compacted_revision(), rev(4));

        // The store goes on as before, and can be compacted to now.
        assert_eq!(put(&store, "k", "v7"), rev(7));
        store.compact(rev(7)).unwrap();
        assert_eq!(value(&store, "k", Some(7)).as_deref(), Some("v7"));
        assert_eq!(value(&store, "late", None).as_deref(), Some("y"));
        assert!(matches!(
            store.get(b"k", Some(rev(6))),
            Err(StoreError::Compacted { .. })
        ));
        let kv = store.get(b"k", None).unwrap().unwrap();
        assert_eq!(
            (kv.create_revision, kv.version),
            (rev(1), 4),
            "the count goes on"
        );
    }

    // -----------------------------------------------------------------
    // Leases
    // -----------------------------------------------------------------

    /// Leases are granted, kept alive, revoked and expired, by the time
    /// the caller gives and no other.
    pub fn check_leases<S: KvStore>(make: impl Fn() -> S) {
        let store = make();
        let long = store.lease_grant(ttl(100), ts(0)).unwrap();
        let short = store.lease_grant(ttl(50), ts(0)).unwrap();
        assert!(short > long, "IDs go up");
        assert_eq!(
            store.current_revision(),
            rev(0),
            "a grant takes no revision"
        );
        assert!(matches!(
            store.lease_grant(ttl(0), ts(0)),
            Err(StoreError::InvalidArgument(_))
        ));

        run(
            &store,
            [
                Op::put_leased("/l/a", "1", long),
                Op::put_leased("/l/b", "1", long),
                Op::put_leased("/l/c", "1", short),
                Op::put("/l/d", "1"),
            ],
        );
        assert_eq!(store.get(b"/l/a", None).unwrap().unwrap().lease, Some(long));
        assert_eq!(store.get(b"/l/d", None).unwrap().unwrap().lease, None);

        // A put under a lease the store does not hold refuses the whole
        // transaction.
        let unknown = LeaseId::new(999);
        let refused = store.txn(
            TxnRequest::when([]).then([Op::put("/l/e", "1"), Op::put_leased("/l/f", "1", unknown)]),
        );
        assert_eq!(refused, Err(StoreError::LeaseNotFound(unknown)));
        assert_eq!(store.current_revision(), rev(1));
        assert_eq!(store.get(b"/l/e", None).unwrap(), None);

        // Nothing expires before its time, and nothing by itself.
        assert_eq!(store.expire_leases(ts(49)).unwrap(), []);
        assert_eq!(store.current_revision(), rev(1));

        // Kept alive, the short lease lasts its ttl from then.
        assert_eq!(store.lease_keepalive(short, ts(40)).unwrap(), ts(90));
        assert_eq!(store.expire_leases(ts(89)).unwrap(), []);
        assert_eq!(store.expire_leases(ts(90)).unwrap(), [short]);
        assert_eq!(store.current_revision(), rev(2));
        assert_eq!(store.get(b"/l/c", None).unwrap(), None);
        assert!(store.get(b"/l/c", Some(rev(1))).unwrap().is_some());
        assert_eq!(
            store.lease_keepalive(short, ts(91)),
            Err(StoreError::LeaseNotFound(short))
        );

        // A lease that has run out is not revived, even before anyone
        // has expired it; its keys stay until someone does.
        assert_eq!(
            store.lease_keepalive(long, ts(100)),
            Err(StoreError::LeaseNotFound(long))
        );
        assert!(store.get(b"/l/a", None).unwrap().is_some());

        // A key put again under no lease is no longer the lease's.
        run(&store, [Op::put("/l/b", "2")]);
        assert_eq!(store.expire_leases(ts(100)).unwrap(), [long]);
        assert_eq!(store.current_revision(), rev(4));
        assert_eq!(store.get(b"/l/a", None).unwrap(), None);
        let kept = store.get(b"/l/b", None).unwrap().unwrap();
        assert_eq!((kept.value.as_slice(), kept.lease), (&b"2"[..], None));
        assert!(store.get(b"/l/d", None).unwrap().is_some());

        // Revoking ends a lease now, and deletes its keys at one
        // revision.
        let lease = store.lease_grant(ttl(1_000), ts(100)).unwrap();
        run(
            &store,
            [
                Op::put_leased("/r/a", "1", lease),
                Op::put_leased("/r/b", "1", lease),
            ],
        );
        store.lease_revoke(lease).unwrap();
        assert_eq!(store.current_revision(), rev(6));
        assert!(store.range(b"/r/", None, None, 10).unwrap().kvs.is_empty());
        assert_eq!(
            store
                .range(b"/r/", Some(rev(5)), None, 10)
                .unwrap()
                .kvs
                .len(),
            2
        );
        assert_eq!(
            store.lease_revoke(lease),
            Err(StoreError::LeaseNotFound(lease))
        );
        assert_eq!(
            store
                .txn(TxnRequest::when([]).then([Op::put_leased("/r/c", "1", lease)]))
                .map(|_| ()),
            Err(StoreError::LeaseNotFound(lease))
        );

        // Ending leases that hold no keys takes no revision.
        let idle = store.lease_grant(ttl(10), ts(100)).unwrap();
        store.lease_revoke(idle).unwrap();
        let idle = store.lease_grant(ttl(10), ts(100)).unwrap();
        assert_eq!(store.expire_leases(ts(110)).unwrap(), [idle]);
        assert_eq!(store.current_revision(), rev(6));

        // Several leases due at once end in ID order, at one revision.
        let first = store.lease_grant(ttl(10), ts(200)).unwrap();
        let second = store.lease_grant(ttl(5), ts(200)).unwrap();
        let later = store.lease_grant(ttl(500), ts(200)).unwrap();
        run(
            &store,
            [
                Op::put_leased("/e/z", "1", first),
                Op::put_leased("/e/a", "1", second),
                Op::put_leased("/e/m", "1", later),
            ],
        );
        assert_eq!(store.expire_leases(ts(210)).unwrap(), [first, second]);
        assert_eq!(store.current_revision(), rev(8));
        assert_eq!(
            keys(&store.range(b"/e/", None, None, 10).unwrap().kvs),
            ["/e/m"]
        );
        assert_eq!(store.lease_keepalive(later, ts(210)).unwrap(), ts(710));
    }

    // -----------------------------------------------------------------
    // Watches
    // -----------------------------------------------------------------

    /// A watch is sent what happened from its revision on, then what
    /// happens: one response per transaction, with its events under the
    /// prefix, in order.
    pub fn check_watch_backlog_and_live<S: KvStore>(make: impl Fn() -> S) {
        let store = make();
        put(&store, "/w/a", "1"); // 1
        put(&store, "/x/a", "1"); // 2
        run(
            &store,
            [
                Op::put("/w/c", "3"),
                Op::put("/x/b", "3"),
                Op::put("/w/b", "3"),
            ],
        ); // 3

        // The backlog: revisions 1 and 3, without what is not under the
        // prefix, in the order the transaction wrote.
        let mut watch = store.watch(b"/w/", rev(1)).unwrap();
        let backlog = responses(&mut watch);
        assert_eq!(backlog.len(), 2);
        assert_eq!(
            (backlog[0].revision, event_keys(&backlog[0])),
            (rev(1), vec!["/w/a".to_owned()])
        );
        assert_eq!(backlog[1].revision, rev(3));
        assert_eq!(event_keys(&backlog[1]), ["/w/c", "/w/b"]);
        assert!(backlog.iter().all(|response| !response.progress));
        // Revision zero is the empty store: the same as from revision 1.
        let mut from_zero = store.watch(b"/w/", rev(0)).unwrap();
        assert_eq!(responses(&mut from_zero), backlog);

        // Live: one response for the transaction, there when it returns.
        run(&store, [Op::delete("/w/a"), Op::put("/w/d", "4")]); // 4
        let live = responses(&mut watch);
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].revision, rev(4));
        let [delete, created] = live[0].events.as_slice() else {
            panic!("{:?}", live[0].events);
        };
        assert_eq!(delete.kind, EventKind::Delete);
        assert_eq!(delete.kv.key, b"/w/a");
        assert!(delete.kv.value.is_empty());
        assert_eq!(delete.kv.mod_revision, rev(4));
        let prev = delete.prev.as_ref().unwrap();
        assert_eq!(
            (prev.value.as_slice(), prev.mod_revision),
            (&b"1"[..], rev(1))
        );
        assert_eq!(created.kind, EventKind::Put);
        assert_eq!(
            (created.kv.value.as_slice(), &created.prev),
            (&b"4"[..], &None)
        );

        // What is not under the prefix is not sent, nor is what changes
        // nothing.
        put(&store, "/x/c", "5"); // 5
        run(&store, [Op::delete("/w/none"), Op::get("/w/d")]);
        assert!(drain(&mut watch).is_empty());

        // A second watch starts in the middle; both then get the same.
        let mut second = store.watch(b"/w/", rev(4)).unwrap();
        assert_eq!(responses(&mut second), live);
        put(&store, "/w/d", "6"); // 6
        let (a, b) = (responses(&mut watch), responses(&mut second));
        assert_eq!(a, b);
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].events[0].prev.as_ref().unwrap().value, b"4");

        // A watch from the future gets nothing until the store is there.
        let mut future = store.watch(b"/w/", rev(8)).unwrap();
        put(&store, "/w/e", "7"); // 7
        assert!(drain(&mut future).is_empty());
        put(&store, "/w/e", "8"); // 8
        let got = responses(&mut future);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].revision, rev(8));

        // Keys deleted by a lease that ends come as one response too.
        let lease = store.lease_grant(ttl(10), ts(0)).unwrap();
        run(
            &store,
            [
                Op::put_leased("/w/l2", "9", lease),
                Op::put_leased("/w/l1", "9", lease),
            ],
        ); // 9
        drain(&mut watch);
        assert_eq!(store.expire_leases(ts(10)).unwrap(), [lease]); // 10
        let expired = responses(&mut watch);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].revision, rev(10));
        assert_eq!(event_keys(&expired[0]), ["/w/l1", "/w/l2"]);
        assert!(expired[0]
            .events
            .iter()
            .all(|e| e.kind == EventKind::Delete));

        // Progress: where the store is, and no events.
        drain(&mut second);
        store.request_progress();
        for stream in [&mut watch, &mut second] {
            let got = responses(stream);
            assert_eq!(got, [WatchResponse::progress(rev(10))]);
        }

        // A watch that is dropped is no trouble to the writers.
        drop(second);
        put(&store, "/w/f", "11");
        assert_eq!(responses(&mut watch).len(), 1);
    }

    /// A watcher that does not read is closed when its room runs out,
    /// told where to watch again from, and misses nothing if it does.
    pub fn check_slow_watcher<S: KvStore>(make: impl Fn() -> S, capacity: usize) {
        let store = make();
        put(&store, "/s/first", "0"); // 1
        let next = store.current_revision().checked_next().unwrap();
        let mut slow = store.watch(b"/s/", next).unwrap();
        let mut fast = store.watch(b"/s/", next).unwrap();

        // Three more than there is room for.
        let total = capacity + 3;
        let mut seen_by_fast = Vec::new();
        for i in 0..total {
            put(&store, &format!("/s/{i:03}"), "v");
            seen_by_fast.extend(responses(&mut fast));
        }
        assert_eq!(
            seen_by_fast.len(),
            total,
            "a watcher that reads gets everything"
        );

        // The slow one got what fitted, then the word to watch again.
        let got = drain(&mut slow);
        assert_eq!(got.len(), capacity + 1);
        let delivered: Vec<WatchResponse> =
            got[..capacity].iter().map(|r| r.clone().unwrap()).collect();
        assert_eq!(delivered, seen_by_fast[..capacity]);
        let Err(StoreError::Compacted { requested, .. }) = &got[capacity] else {
            panic!("{:?}", got[capacity]);
        };
        let first_missed = seen_by_fast[capacity].revision;
        assert_eq!(*requested, first_missed);
        // That was the end of it.
        assert!(slow.try_next().is_none());
        put(&store, "/s/after", "v");
        assert!(slow.try_next().is_none());

        // Watching again from there gets the rest, once.
        let mut resumed = store.watch(b"/s/", *requested).unwrap();
        let rest = responses(&mut resumed);
        seen_by_fast.extend(responses(&mut fast));
        assert_eq!(rest, seen_by_fast[capacity..]);
        let all: Vec<u64> = delivered
            .iter()
            .chain(&rest)
            .map(|response| response.revision.get())
            .collect();
        let expected: Vec<u64> = (next.get()..=store.current_revision().get()).collect();
        assert_eq!(all, expected, "nothing missed, nothing twice");

        // And the resumed watch goes on live.
        put(&store, "/s/live", "v");
        assert_eq!(responses(&mut resumed).len(), 1);
    }

    // -----------------------------------------------------------------
    // The typed layer
    // -----------------------------------------------------------------

    /// Typed values go in and come out unchanged, in both formats.
    pub fn check_typed_store<S: KvStore>(make: impl Fn() -> S) {
        fn round_trip<S: KvStore, C: Codec>(store: &S, codec: C) {
            let typed = TypedStore::new(store, codec).with_page_size(2);
            let tenants: Vec<Tenant> = ["acme", "globex", "initech", "umbrella", "wonka"]
                .iter()
                .map(|name| Tenant {
                    id: name.parse().unwrap(),
                    display_name: format!("{name} Ltd \"☃\""),
                })
                .collect();
            for tenant in &tenants {
                typed
                    .put_typed(&Key::tenant(&tenant.id), tenant, None)
                    .unwrap();
            }
            let class = PriorityClass {
                name: "high".parse().unwrap(),
                value: -7,
                preemptible: false,
                can_preempt: true,
            };
            let class_key = Key::priority_class(&class.name);
            let revision = typed.put_typed(&class_key, &class, None).unwrap();

            // One by one, with the store's metadata.
            let got = typed
                .get_typed::<PriorityClass>(&class_key)
                .unwrap()
                .unwrap();
            assert_eq!(got.value, class);
            assert_eq!(got.kv.key, class_key.to_bytes());
            assert_eq!(got.mod_revision(), revision);
            // All of a kind, over several pages, in key order.
            let all = typed.range_typed::<Tenant>(KeyKind::Tenant).unwrap();
            let read: Vec<&Tenant> = all.iter().map(|(_, versioned)| &versioned.value).collect();
            assert_eq!(read, tenants.iter().collect::<Vec<_>>());
            for ((key, versioned), tenant) in all.iter().zip(&tenants) {
                assert_eq!(key.tenant_id().unwrap(), tenant.id);
                assert_eq!(versioned.kv.version, 1);
            }
            // Not as another type.
            assert!(matches!(
                typed.get_typed::<Tenant>(&class_key),
                Err(StoreError::Codec(_))
            ));

            // Compare-and-swap on what was read.
            let changed = PriorityClass {
                value: 9,
                ..class.clone()
            };
            let outcome = typed
                .cas_put(&class_key, &changed, Some(got.mod_revision()))
                .unwrap();
            assert!(matches!(outcome, CasOutcome::Committed { .. }));
            let stale = typed
                .cas_put(&class_key, &class, Some(got.mod_revision()))
                .unwrap();
            let CasOutcome::Conflict {
                current: Some(current),
            } = stale
            else {
                panic!("{stale:?}");
            };
            assert_eq!(current.version, 2);
            assert_eq!(
                typed
                    .get_typed::<PriorityClass>(&class_key)
                    .unwrap()
                    .unwrap()
                    .value,
                changed
            );
            assert!(matches!(
                typed.cas_put(&class_key, &class, None).unwrap(),
                CasOutcome::Conflict { .. }
            ));

            // Under a lease, and gone with it.
            let lease = store.lease_grant(ttl(10), ts(0)).unwrap();
            let leader = Key::leader("scheduler").unwrap();
            typed
                .put_typed(&leader, &"node-a".to_owned(), Some(lease))
                .unwrap();
            assert_eq!(
                typed
                    .get_typed::<String>(&leader)
                    .unwrap()
                    .unwrap()
                    .kv
                    .lease,
                Some(lease)
            );
            store.lease_revoke(lease).unwrap();
            assert_eq!(typed.get_typed::<String>(&leader).unwrap(), None);

            // Deleting returns what was there, once.
            for tenant in &tenants {
                let key = Key::tenant(&tenant.id);
                assert!(typed.delete(&key).unwrap().is_some());
                assert_eq!(typed.delete(&key).unwrap(), None);
            }
            assert!(typed
                .range_typed::<Tenant>(KeyKind::Tenant)
                .unwrap()
                .is_empty());
            typed.delete(&class_key).unwrap();
        }

        let store = make();
        round_trip(&store, JsonCodec);
        round_trip(&store, PostcardCodec);
        // A value of one format is read by a store that writes the other.
        let json = TypedStore::new(&store, JsonCodec);
        let any = TypedStore::new(
            &store,
            topsched_store::AnyCodec::new(topsched_store::Format::Postcard),
        );
        json.put_typed(&Key::meta("mixed").unwrap(), &42u32, None)
            .unwrap();
        assert_eq!(
            any.get_typed::<u32>(&Key::meta("mixed").unwrap())
                .unwrap()
                .unwrap()
                .value,
            42
        );
    }

    // -----------------------------------------------------------------
    // GPU claims
    // -----------------------------------------------------------------

    /// The transaction that claims the GPUs of `allocation`: all of
    /// them if none is taken, and the allocation with them.
    fn claim(allocation: &str, gpus: &[u32]) -> TxnRequest {
        let claims: Vec<Vec<u8>> = gpus
            .iter()
            .map(|&gpu| Key::gpu_claim(GpuId::new(gpu)).to_bytes())
            .collect();
        TxnRequest::when(claims.iter().map(|key| Compare::missing(key.clone())))
            .then(claims.iter().map(|key| Op::put(key.clone(), allocation)))
            .then([Op::put(format!("/v1/allocation/{allocation}"), "ranks")])
            .otherwise(claims.iter().map(|key| Op::get(key.clone())))
    }

    /// Two allocations that both want GPU 7: one gets it, whole, and
    /// the other gets nothing.
    pub fn check_gpu_claim<S: KvStore>(make: impl Fn() -> S) {
        let store = make();
        let seven = Key::gpu_claim(GpuId::new(7)).to_bytes();

        let first = store.txn(claim("alloc-a", &[6, 7])).unwrap();
        let second = store.txn(claim("alloc-b", &[7, 8])).unwrap();
        assert!(first.succeeded);
        assert!(!second.succeeded, "GPU 7 was claimed twice");
        assert_eq!(second.revision, first.revision, "the loser changed nothing");
        // The loser is told who holds what it wanted.
        let [OpResult::Get(Some(holder)), OpResult::Get(None)] = second.results.as_slice() else {
            panic!("{:?}", second.results);
        };
        assert_eq!(holder.value, b"alloc-a");
        // All or nothing: GPU 8 is not held by the loser either, and it
        // has no allocation.
        assert_eq!(
            store
                .get(&Key::gpu_claim(GpuId::new(8)).to_bytes(), None)
                .unwrap(),
            None
        );
        assert_eq!(store.get(b"/v1/allocation/alloc-b", None).unwrap(), None);
        assert_eq!(store.get(&seven, None).unwrap().unwrap().value, b"alloc-a");
        let claims = store
            .range(
                &topsched_store::keys::prefix(KeyKind::GpuClaim),
                None,
                None,
                10,
            )
            .unwrap();
        assert_eq!(claims.kvs.len(), 2);

        // Released, it can be claimed again.
        run(
            &store,
            [6, 7].map(|gpu| Op::delete(Key::gpu_claim(GpuId::new(gpu)).to_bytes())),
        );
        assert!(store.txn(claim("alloc-b", &[7, 8])).unwrap().succeeded);
        assert_eq!(store.get(&seven, None).unwrap().unwrap().value, b"alloc-b");

        // The same from two threads at once, many times over: whoever
        // is first, exactly one wins each GPU.
        const ROUNDS: u32 = 40;
        for round in 0..ROUNDS {
            let gpu = 100 + round;
            let start = Barrier::new(2);
            let outcomes: Vec<bool> = thread::scope(|scope| {
                let contenders: Vec<_> = ["alloc-x", "alloc-y"]
                    .into_iter()
                    .map(|allocation| {
                        let (store, start) = (&store, &start);
                        scope.spawn(move || {
                            start.wait();
                            store
                                .txn(claim(&format!("{allocation}-{round}"), &[gpu]))
                                .unwrap()
                                .succeeded
                        })
                    })
                    .collect();
                contenders.into_iter().map(|c| c.join().unwrap()).collect()
            });
            assert_eq!(
                outcomes.iter().filter(|won| **won).count(),
                1,
                "GPU {gpu}: {outcomes:?}"
            );
            let holder = store
                .get(&Key::gpu_claim(GpuId::new(gpu)).to_bytes(), None)
                .unwrap()
                .unwrap();
            let winner = if outcomes[0] { "alloc-x" } else { "alloc-y" };
            assert_eq!(holder.value, format!("{winner}-{round}").into_bytes());
            assert_eq!(holder.version, 1);
        }
    }

    // -----------------------------------------------------------------
    // Concurrency
    // -----------------------------------------------------------------

    /// Eight threads each add one to a counter a thousand times, by
    /// compare-and-swap. No increment is lost, each has a revision of
    /// its own, and a watcher sees every one of them, in order, once.
    pub fn check_concurrent_counter<S: KvStore>(make: impl Fn() -> S) {
        const THREADS: usize = 8;
        const INCREMENTS: usize = 1_000;
        const TOTAL: u64 = (THREADS * INCREMENTS) as u64;
        const KEY: &[u8] = b"/counter";

        fn number(kv: &KeyValue) -> u64 {
            u64::from_be_bytes(kv.value.as_slice().try_into().unwrap())
        }

        let store = make();
        let (won, attempts, watched) = thread::scope(|scope| {
            // The watcher: every revision, in order, with the value the
            // counter had then. If it falls behind and is closed, it
            // watches again from where it was told.
            let watcher = {
                let store = &store;
                scope.spawn(move || {
                    let mut stream = store.watch(KEY, rev(1)).unwrap();
                    let (mut expected, mut resumes) = (1u64, 0u32);
                    while expected <= TOTAL {
                        match stream.try_next() {
                            Some(Ok(response)) => {
                                assert_eq!(response.revision, rev(expected), "out of order");
                                assert_eq!(response.events.len(), 1);
                                assert_eq!(number(&response.events[0].kv), expected);
                                expected += 1;
                            }
                            Some(Err(StoreError::Compacted { requested, .. })) => {
                                assert_eq!(requested, rev(expected), "resumed in the wrong place");
                                stream = store.watch(KEY, requested).unwrap();
                                resumes += 1;
                            }
                            Some(Err(other)) => panic!("{other}"),
                            None => thread::sleep(Duration::from_micros(50)),
                        }
                    }
                    resumes
                })
            };
            let writers: Vec<_> = (0..THREADS)
                .map(|_| {
                    let store = &store;
                    scope.spawn(move || {
                        let mut won = Vec::with_capacity(INCREMENTS);
                        let mut attempts = 0u64;
                        while won.len() < INCREMENTS {
                            attempts += 1;
                            let (compare, next) = match store.get(KEY, None).unwrap() {
                                None => (Compare::missing(KEY), 1),
                                Some(kv) => (
                                    Compare::unchanged_since(KEY, kv.mod_revision),
                                    number(&kv) + 1,
                                ),
                            };
                            let response = store
                                .txn(
                                    TxnRequest::when([compare])
                                        .then([Op::put(KEY, next.to_be_bytes())]),
                                )
                                .unwrap();
                            if response.succeeded {
                                won.push((response.revision, next));
                            }
                        }
                        (won, attempts)
                    })
                })
                .collect();
            let mut won = Vec::new();
            let mut attempts = 0;
            for writer in writers {
                let (revisions, tried) = writer.join().unwrap();
                // Each thread's own increments came in order.
                assert!(revisions.windows(2).all(|pair| pair[0].0 < pair[1].0));
                won.extend(revisions);
                attempts += tried;
            }
            (won, attempts, watcher.join().unwrap())
        });
        println!(
            "{TOTAL} increments in {attempts} attempts by {THREADS} threads; the watcher resumed \
             {watched} time(s)"
        );

        // No increment was lost.
        let last = store.get(KEY, None).unwrap().unwrap();
        assert_eq!(number(&last), TOTAL);
        assert_eq!((last.version, last.create_revision), (TOTAL, rev(1)));
        assert_eq!(store.current_revision(), rev(TOTAL));
        // Every increment got a revision of its own: together they are
        // exactly the revisions 1 to 8 000, and the increment that made
        // the counter `n` is the one at revision `n`.
        assert_eq!(won.len() as u64, TOTAL);
        let distinct: BTreeSet<Revision> = won.iter().map(|(revision, _)| *revision).collect();
        assert_eq!(
            distinct.len() as u64,
            TOTAL,
            "two increments share a revision"
        );
        assert_eq!(distinct.first(), Some(&rev(1)));
        assert_eq!(distinct.last(), Some(&rev(TOTAL)));
        assert!(won.iter().all(|(revision, value)| revision.get() == *value));
        // And the store remembers each of them.
        for at in (1..=TOTAL).step_by(97).chain([TOTAL]) {
            assert_eq!(number(&store.get(KEY, Some(rev(at))).unwrap().unwrap()), at);
        }
    }
}

/// Makes one test per behaviour for a backend. `$factory` is a function
/// that returns a maker of new, empty stores, and whatever must outlive
/// them.
macro_rules! backends {
    ($($(#[$attr:meta])* $backend:ident => $factory:path;)*) => {$(
        $(#[$attr])*
        mod $backend {
            use super::*;

            #[test]
            fn revisions() {
                let (make, _keep) = $factory();
                suite::check_revisions(make);
            }

            #[test]
            fn compare_and_swap() {
                let (make, _keep) = $factory();
                suite::check_compare_and_swap(make);
            }

            #[test]
            fn prefix_deletes() {
                let (make, _keep) = $factory();
                suite::check_prefix_deletes(make);
            }

            #[test]
            fn pagination() {
                let (make, _keep) = $factory();
                suite::check_pagination(make);
            }

            #[test]
            fn historical_reads() {
                let (make, _keep) = $factory();
                suite::check_historical_reads(make);
            }

            #[test]
            fn compaction() {
                let (make, _keep) = $factory();
                suite::check_compaction(make);
            }

            #[test]
            fn leases() {
                let (make, _keep) = $factory();
                suite::check_leases(make);
            }

            #[test]
            fn watch_backlog_and_live() {
                let (make, _keep) = $factory();
                suite::check_watch_backlog_and_live(make);
            }

            #[test]
            fn slow_watcher_is_closed_and_resumes() {
                let (make, _keep) = $factory();
                suite::check_slow_watcher(make, WATCH_CAPACITY);
            }

            #[test]
            fn typed_store_round_trips() {
                let (make, _keep) = $factory();
                suite::check_typed_store(make);
            }

            #[test]
            fn gpu_claim_compare_and_swap() {
                let (make, _keep) = $factory();
                suite::check_gpu_claim(make);
            }

            #[test]
            fn concurrent_counter() {
                let (make, _keep) = $factory();
                suite::check_concurrent_counter(make);
            }
        }
    )*};
}

fn memory_stores() -> (impl Fn() -> topsched_store::MemoryStore, ()) {
    let make = || {
        topsched_store::MemoryStore::from_state(
            topsched_store::MvccState::default(),
            WATCH_CAPACITY,
        )
        .unwrap()
    };
    (make, ())
}

/// Stores on files of their own in a directory that is removed when
/// the test is over.
#[cfg(feature = "redb")]
fn redb_stores() -> (impl Fn() -> topsched_store::RedbStore, common::TempDir) {
    use std::cell::Cell;

    use topsched_store::{RedbConfig, RedbStore, StoreLimits};

    let dir = common::TempDir::new("conformance");
    let root = dir.path().to_path_buf();
    let made = Cell::new(0u32);
    let make = move || {
        made.set(made.get() + 1);
        let config = RedbConfig {
            watch_capacity: WATCH_CAPACITY,
            ..RedbConfig::default()
        };
        RedbStore::open(
            root.join(format!("store-{}.redb", made.get())),
            StoreLimits::default(),
            config,
        )
        .unwrap()
    };
    (make, dir)
}

backends! {
    memory => memory_stores;
    #[cfg(feature = "redb")]
    redb => redb_stores;
}
