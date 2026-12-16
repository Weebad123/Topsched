//! Leader election: that at most one engine can commit, whatever the
//! others believe, and that an elector's belief is what an independent
//! model of the election says it should be.
//!
//! The first part pins single behaviours, the negative ones above all:
//! what happens when the lease ran out, the key was taken, deleted or
//! tampered with, or the store failed half-way. The second part runs
//! several electors through random histories and, after every step,
//! holds them against a model and against the store, and counts what
//! the histories covered.

// Tests change one field of a configuration at a time.
#![allow(clippy::field_reassign_with_default)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use proptest::prelude::*;

use topsched_engine::config::LeaderConfig;
use topsched_engine::leader::{leader_key, reap, Elector, LeaderRecord, LeaderState, ELECTION};
use topsched_engine::topsched_core::prelude::{DurationMs, Revision, Timestamp};
use topsched_engine::topsched_store::keys::{Key, ROOT};
use topsched_engine::topsched_store::traits::RangePage;
use topsched_engine::topsched_store::txn::{Compare, Op, TxnRequest, TxnResponse};
use topsched_engine::topsched_store::watch::{WatchEvent, WatchStream};
use topsched_engine::topsched_store::{
    KeyValue, KvStore, LeaseId, MemoryStore, Result as StoreResult, StoreError,
};
use topsched_engine::EngineError;

const TTL: u64 = 10_000;

fn at(millis: u64) -> Timestamp {
    Timestamp::from_millis(millis)
}

fn config() -> LeaderConfig {
    LeaderConfig {
        ttl: DurationMs::from_millis(TTL),
        keepalive_every: DurationMs::from_millis(3_000),
        reaper_every: DurationMs::from_millis(1_000),
    }
}

/// What a test may do to the store just before one of its transactions
/// runs: a write by somebody else, at the worst moment.
type Hook = Box<dyn FnMut(&MemoryStore) + Send>;

/// A store that counts leases and can be made to fail or to be
/// interrupted.
#[derive(Default)]
struct Tracked {
    inner: MemoryStore,
    granted: Mutex<BTreeSet<LeaseId>>,
    revoked: Mutex<BTreeSet<LeaseId>>,
    /// Hooks for the coming transactions, first to last; `None` lets
    /// one pass untouched.
    before_txn: Mutex<Vec<Option<Hook>>>,
    /// The coming transactions that fail, counted down.
    fail_txns: AtomicU64,
    fail_gets: AtomicU64,
    fail_keepalives: AtomicU64,
}

impl Tracked {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn store(self: &Arc<Self>) -> Arc<dyn KvStore> {
        self.clone()
    }

    /// A copy of the store, which a test is free to change to find
    /// something out: the store itself is not touched.
    fn copy(&self) -> MemoryStore {
        MemoryStore::from_snapshot(&self.inner.snapshot_bytes().unwrap()).unwrap()
    }

    /// The leases granted through this store that it still holds,
    /// run out or not.
    fn live_leases(&self) -> Vec<LeaseId> {
        let granted = self.granted.lock().unwrap().clone();
        let copy = self.copy();
        granted
            .into_iter()
            // Only a lease the store holds can be ended.
            .filter(|lease| copy.lease_revoke(*lease).is_ok())
            .collect()
    }

    /// Whether the store still holds `lease`.
    fn lease_exists(&self, lease: LeaseId) -> bool {
        self.copy().lease_revoke(lease).is_ok()
    }

    fn failing(counter: &AtomicU64) -> bool {
        counter
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                left.checked_sub(1)
            })
            .is_ok()
    }

    fn broken() -> StoreError {
        StoreError::Backend("injected failure".into())
    }
}

impl KvStore for Tracked {
    fn current_revision(&self) -> Revision {
        self.inner.current_revision()
    }
    fn compacted_revision(&self) -> Revision {
        self.inner.compacted_revision()
    }
    fn get(&self, key: &[u8], at: Option<Revision>) -> StoreResult<Option<KeyValue>> {
        if Self::failing(&self.fail_gets) {
            return Err(Self::broken());
        }
        self.inner.get(key, at)
    }
    fn range(
        &self,
        prefix: &[u8],
        at: Option<Revision>,
        after_key: Option<&[u8]>,
        limit: u32,
    ) -> StoreResult<RangePage> {
        self.inner.range(prefix, at, after_key, limit)
    }
    fn txn(&self, req: TxnRequest) -> StoreResult<TxnResponse> {
        let hook = {
            let mut hooks = self.before_txn.lock().unwrap();
            if hooks.is_empty() {
                None
            } else {
                hooks.remove(0)
            }
        };
        if let Some(mut hook) = hook {
            hook(&self.inner);
        }
        if Self::failing(&self.fail_txns) {
            return Err(Self::broken());
        }
        self.inner.txn(req)
    }
    fn watch(&self, prefix: &[u8], from_revision: Revision) -> StoreResult<WatchStream> {
        self.inner.watch(prefix, from_revision)
    }
    fn compact(&self, revision: Revision) -> StoreResult<()> {
        self.inner.compact(revision)
    }
    fn lease_grant(&self, ttl: DurationMs, now: Timestamp) -> StoreResult<LeaseId> {
        let lease = self.inner.lease_grant(ttl, now)?;
        self.granted.lock().unwrap().insert(lease);
        Ok(lease)
    }
    fn lease_keepalive(&self, id: LeaseId, now: Timestamp) -> StoreResult<Timestamp> {
        if Self::failing(&self.fail_keepalives) {
            return Err(Self::broken());
        }
        self.inner.lease_keepalive(id, now)
    }
    fn lease_revoke(&self, id: LeaseId) -> StoreResult<()> {
        self.inner.lease_revoke(id)?;
        self.revoked.lock().unwrap().insert(id);
        Ok(())
    }
    fn expire_leases(&self, now: Timestamp) -> StoreResult<Vec<LeaseId>> {
        self.inner.expire_leases(now)
    }
    fn request_progress(&self) {
        self.inner.request_progress();
    }
}

fn elector(store: &Arc<Tracked>, node: &str) -> Elector {
    Elector::new(store.store(), node, config()).unwrap()
}

fn held(store: &Tracked) -> Option<KeyValue> {
    store.inner.get(&leader_key(), None).unwrap()
}

fn held_record(store: &Tracked) -> Option<LeaderRecord> {
    held(store).map(|kv| LeaderRecord::decode(&kv.value).unwrap())
}

/// Whether the store lets a commit fenced by `elector` through. Reads
/// only, so that asking does not move the store's revision.
fn fence_holds(store: &Tracked, elector: &Elector) -> bool {
    let Some(fence) = elector.fence_compare() else {
        return false;
    };
    store
        .inner
        .txn(TxnRequest::when([fence]).then([Op::get(leader_key())]))
        .unwrap()
        .succeeded
}

/// A write by somebody else, which moves the store's revision.
fn foreign_write(store: &MemoryStore) {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let value = COUNTER.fetch_add(1, Ordering::SeqCst).to_string();
    store
        .txn(TxnRequest::when([]).then([Op::put(b"/v1/meta/elsewhere".to_vec(), value)]))
        .unwrap();
}

fn lease_of(state: &LeaderState) -> LeaseId {
    match state {
        LeaderState::Leader { lease, .. } => *lease,
        LeaderState::Follower => panic!("a follower has no lease"),
    }
}

fn expires_of(state: &LeaderState) -> Timestamp {
    match state {
        LeaderState::Leader { lease_expires, .. } => *lease_expires,
        LeaderState::Follower => panic!("a follower has no lease"),
    }
}

// ---------------------------------------------------------------------
// The record and the key
// ---------------------------------------------------------------------

#[test]
fn the_record_encodes_the_same_every_time_and_reads_back() {
    let record = LeaderRecord {
        node_id: "node-a".into(),
        epoch: 42,
    };
    let bytes = record.encode().unwrap();
    assert_eq!(bytes, record.clone().encode().unwrap());
    assert_eq!(LeaderRecord::decode(&bytes).unwrap(), record);
    // Another term, or another node, is other bytes: the fence tells
    // them apart.
    for other in [
        LeaderRecord {
            epoch: 43,
            ..record.clone()
        },
        LeaderRecord {
            node_id: "node-b".into(),
            ..record.clone()
        },
    ] {
        assert_ne!(other.encode().unwrap(), bytes);
    }
}

#[test]
fn what_is_not_a_record_is_refused() {
    for bytes in [
        &b""[..],
        b"node-a",
        b"\x00\x01\x00{}",
        b"\x00\x01\x00{\"node_id\":\"a\"}",
    ] {
        assert!(
            matches!(LeaderRecord::decode(bytes), Err(EngineError::Store(_))),
            "{bytes:?}"
        );
    }
    // A field the record does not have is not ignored.
    let mut bytes = LeaderRecord {
        node_id: "a".into(),
        epoch: 1,
    }
    .encode()
    .unwrap();
    bytes.pop();
    bytes.extend_from_slice(b",\"extra\":1}");
    assert!(LeaderRecord::decode(&bytes).is_err());
}

#[test]
fn the_leader_key_is_the_schemas() {
    assert_eq!(leader_key(), Key::leader(ELECTION).unwrap().to_bytes());
    assert_eq!(leader_key(), b"/v1/leader/scheduler");
    assert!(leader_key().starts_with(ROOT.as_bytes()));
}

#[test]
fn an_elector_needs_a_node_and_a_lease_with_time_to_live() {
    let store = Tracked::new();
    for (node, ttl, field) in [("", TTL, "node_id"), ("node-a", 0, "leader.ttl")] {
        let mut config = config();
        config.ttl = DurationMs::from_millis(ttl);
        match Elector::new(store.store(), node, config) {
            Err(EngineError::Config(why)) => assert!(why.starts_with(field), "{why}"),
            other => panic!("expected a Config error, got {other:?}"),
        }
    }
    let fresh = elector(&store, "node-a");
    assert_eq!(fresh.state(), &LeaderState::Follower);
    assert_eq!(fresh.node_id(), "node-a");
    assert_eq!(fresh.epoch(), None);
    assert!(fresh.fence_compare().is_none());
    assert!(!fresh.is_leader_at(at(0)));
    assert_eq!(fresh.last_seen(), None);
    assert_eq!(fresh.highest_epoch(), 0);
    // Making an elector touches nothing.
    assert_eq!(store.current_revision(), Revision::ZERO);
}

// ---------------------------------------------------------------------
// Acquiring
// ---------------------------------------------------------------------

#[test]
fn the_first_to_ask_leads_with_the_revision_as_its_epoch() {
    let store = Tracked::new();
    foreign_write(&store.inner);
    foreign_write(&store.inner);
    let mut a = elector(&store, "node-a");
    let state = a.try_acquire(at(1_000)).unwrap();

    let kv = held(&store).expect("the key is held");
    let record = LeaderRecord {
        node_id: "node-a".into(),
        epoch: 3,
    };
    assert_eq!(
        state,
        LeaderState::Leader {
            record: record.clone(),
            lease: kv.lease.expect("under a lease"),
            lease_expires: at(1_000 + TTL),
        }
    );
    // The epoch is the revision of the transaction that took the key.
    assert_eq!(store.current_revision(), Revision::new(3));
    assert_eq!(kv.create_revision, Revision::new(3));
    assert_eq!(kv.value, record.encode().unwrap());
    assert_eq!(a.epoch(), Some(3));
    assert_eq!(a.highest_epoch(), 3);
    assert_eq!(a.last_seen(), Some(&record));
    assert!(a.is_leader_at(at(1_000)));
    assert!(a.is_leader_at(at(1_000 + TTL - 1)));
    // At its expiry the lease is over.
    assert!(!a.is_leader_at(at(1_000 + TTL)));
    assert!(fence_holds(&store, &a));
    assert_eq!(store.live_leases().len(), 1);
}

#[test]
fn the_second_to_ask_follows_and_leaves_nothing_behind() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let mut b = elector(&store, "node-b");
    let leader = a.try_acquire(at(0)).unwrap();
    let before = store.current_revision();

    for now in [0, 1, TTL - 1] {
        assert_eq!(b.try_acquire(at(now)).unwrap(), LeaderState::Follower);
        assert_eq!(b.state(), &LeaderState::Follower);
        assert!(b.fence_compare().is_none());
        assert!(!fence_holds(&store, &b));
        assert!(!b.is_leader_at(at(now)));
    }
    // Losing wrote nothing and left no lease behind.
    assert_eq!(store.current_revision(), before);
    assert_eq!(store.live_leases(), [lease_of(&leader)]);
    assert_eq!(store.granted.lock().unwrap().len(), 4);
    assert_eq!(store.revoked.lock().unwrap().len(), 3);
    // The loser saw who won.
    assert_eq!(b.last_seen(), held_record(&store).as_ref());
    assert_eq!(b.highest_epoch(), a.epoch().unwrap());
    // And the winner is untouched.
    assert_eq!(a.state(), &leader);
    assert!(fence_holds(&store, &a));
}

#[test]
fn the_epoch_is_put_right_when_somebody_writes_in_between() {
    let store = Tracked::new();
    foreign_write(&store.inner);
    // Three writes land between the prediction of the epoch and the
    // transaction that takes the key.
    store
        .before_txn
        .lock()
        .unwrap()
        .push(Some(Box::new(|inner| {
            for _ in 0..3 {
                foreign_write(inner);
            }
        })));
    let mut a = elector(&store, "node-a");
    let state = a.try_acquire(at(0)).unwrap();

    // Predicted 2; the transaction made revision 5.
    let kv = held(&store).unwrap();
    assert_eq!(kv.create_revision, Revision::new(5));
    assert_eq!(state.epoch(), Some(5));
    assert_eq!(
        LeaderRecord::decode(&kv.value).unwrap(),
        LeaderRecord {
            node_id: "node-a".into(),
            epoch: 5
        }
    );
    assert_eq!(kv.lease, Some(lease_of(&state)));
    // Putting it right was one more write of the same key.
    assert_eq!(kv.mod_revision, Revision::new(6));
    assert_eq!(kv.version, 2);
    assert!(fence_holds(&store, &a));
    assert_eq!(store.live_leases().len(), 1);

    // A fence made from the record as first written would not hold.
    let first = LeaderRecord {
        node_id: "node-a".into(),
        epoch: 2,
    };
    let stale = Compare::value_is(leader_key(), first.encode().unwrap());
    let refused = store
        .inner
        .txn(TxnRequest::when([stale]).then([Op::get(leader_key())]))
        .unwrap();
    assert!(!refused.succeeded);
}

#[test]
fn a_key_lost_before_its_epoch_is_put_right_is_not_led_with() {
    let store = Tracked::new();
    {
        let mut hooks = store.before_txn.lock().unwrap();
        // Before the transaction that takes the key: a write, so that
        // the epoch has to be put right.
        hooks.push(Some(Box::new(foreign_write)));
        // Before the one that puts it right: the lease is ended, and
        // the key with it.
        hooks.push(Some(Box::new(|inner| {
            inner.expire_leases(at(u64::MAX)).unwrap();
        })));
    }
    let mut a = elector(&store, "node-a");
    assert_eq!(a.try_acquire(at(0)).unwrap(), LeaderState::Follower);
    assert!(a.fence_compare().is_none());
    assert_eq!(held(&store), None);
    assert!(store.live_leases().is_empty());
    assert_eq!(a.last_seen(), None);

    // Nothing stands in the way of trying again.
    let state = a.try_acquire(at(1)).unwrap();
    assert!(state.is_leader());
    assert_eq!(state.epoch(), Some(store.current_revision().get()));
}

#[test]
fn a_lease_ended_before_it_is_used_leaves_a_follower_and_is_no_error() {
    // Another engine, whose clock is further ahead than a lease is
    // long, reaps between this one's grant of a lease and its use of
    // it: to that engine the lease had run out before it began.
    let store = Tracked::new();
    store
        .before_txn
        .lock()
        .unwrap()
        .push(Some(Box::new(|inner| {
            assert_eq!(inner.expire_leases(at(TTL + 1)).unwrap().len(), 1);
        })));
    let mut a = elector(&store, "node-a");
    let revision = store.current_revision();
    assert_eq!(a.try_acquire(at(0)).unwrap(), LeaderState::Follower);
    assert_eq!(a.state(), &LeaderState::Follower);
    assert!(a.fence_compare().is_none());
    // Nothing was taken and nothing is left behind.
    assert_eq!(held(&store), None);
    assert_eq!(store.current_revision(), revision);
    assert!(store.live_leases().is_empty());
    // With clocks that agree, it leads.
    assert!(a.try_acquire(at(TTL + 2)).unwrap().is_leader());
}

#[test]
fn a_failing_store_leaves_a_follower_and_no_lease() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");

    // The transaction fails after the lease was granted.
    store.fail_txns.store(1, Ordering::SeqCst);
    match a.try_acquire(at(0)) {
        Err(EngineError::Store(StoreError::Backend(why))) => assert_eq!(why, "injected failure"),
        other => panic!("expected the store's error, got {other:?}"),
    }
    assert_eq!(a.state(), &LeaderState::Follower);
    assert!(a.fence_compare().is_none());
    assert_eq!(held(&store), None);
    assert!(store.live_leases().is_empty());

    // The transaction that puts the epoch right fails: the key was
    // taken, and is given up with the lease.
    {
        let fail_next = Arc::clone(&store);
        let mut hooks = store.before_txn.lock().unwrap();
        // Before the transaction that takes the key: a write, so that
        // the epoch has to be put right.
        hooks.push(Some(Box::new(foreign_write)));
        // Before the one that puts it right: the store breaks.
        hooks.push(Some(Box::new(move |_| {
            fail_next.fail_txns.store(1, Ordering::SeqCst);
        })));
    }
    assert!(matches!(
        a.try_acquire(at(1)),
        Err(EngineError::Store(StoreError::Backend(_)))
    ));
    assert_eq!(a.state(), &LeaderState::Follower);
    assert_eq!(held(&store), None, "the half-made term was given up");
    assert!(store.live_leases().is_empty());

    // The store works again, and so does the elector.
    assert!(a.try_acquire(at(2)).unwrap().is_leader());
}

#[test]
fn a_lease_past_the_end_of_time_is_refused() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let result = a.try_acquire(at(u64::MAX - 5));
    assert!(
        matches!(
            result,
            Err(EngineError::Store(StoreError::InvalidArgument(_)))
        ),
        "{result:?}"
    );
    assert_eq!(a.state(), &LeaderState::Follower);
    assert_eq!(held(&store), None);
    // The latest time a lease still fits.
    let state = a.try_acquire(at(u64::MAX - TTL)).unwrap();
    assert_eq!(expires_of(&state), at(u64::MAX));
}

#[test]
fn a_leader_that_asks_again_keeps_its_term() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let first = a.try_acquire(at(0)).unwrap();
    let revision = store.current_revision();
    let again = a.try_acquire(at(4_000)).unwrap();
    assert_eq!(again.epoch(), first.epoch());
    assert_eq!(lease_of(&again), lease_of(&first));
    // It was a keepalive.
    assert_eq!(expires_of(&again), at(4_000 + TTL));
    assert_eq!(store.current_revision(), revision);
    assert_eq!(store.granted.lock().unwrap().len(), 1);
}

// ---------------------------------------------------------------------
// Keeping the lease alive
// ---------------------------------------------------------------------

#[test]
fn a_keepalive_renews_the_lease_for_a_whole_ttl() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let mut b = elector(&store, "node-b");
    a.try_acquire(at(0)).unwrap();
    let mut now = 0;
    // Renewed just in time, again and again, the lease never ends.
    for _ in 0..20 {
        now += TTL - 1;
        let state = a.keepalive(at(now)).unwrap();
        assert_eq!(expires_of(&state), at(now + TTL));
        assert!(reap(&store.store(), at(now)).unwrap().is_empty());
        assert_eq!(b.try_acquire(at(now)).unwrap(), LeaderState::Follower);
    }
    assert_eq!(a.epoch(), Some(1));
    assert!(fence_holds(&store, &a));
    // A follower's keepalive is nothing.
    let revision = store.current_revision();
    assert_eq!(b.keepalive(at(now)).unwrap(), LeaderState::Follower);
    assert_eq!(store.current_revision(), revision);
}

#[test]
fn a_keepalive_too_late_loses_the_leadership_reaped_or_not() {
    for reaped in [false, true] {
        for late in [TTL, TTL + 1, 10 * TTL] {
            let store = Tracked::new();
            let mut a = elector(&store, "node-a");
            a.try_acquire(at(0)).unwrap();
            if reaped {
                assert_eq!(reap(&store.store(), at(late)).unwrap().len(), 1);
            }
            assert_eq!(a.keepalive(at(late)).unwrap(), LeaderState::Follower);
            assert_eq!(a.state(), &LeaderState::Follower);
            assert!(a.fence_compare().is_none());
            assert_eq!(a.epoch(), None);
            // The elector remembers the term it had.
            assert_eq!(a.highest_epoch(), 1);
        }
    }
    // One millisecond earlier it is still in time.
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    a.try_acquire(at(0)).unwrap();
    assert!(a.keepalive(at(TTL - 1)).unwrap().is_leader());
}

#[test]
fn an_expired_lease_blocks_the_key_until_it_is_reaped() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let mut b = elector(&store, "node-b");
    a.try_acquire(at(0)).unwrap();

    // The lease is over, and nobody has told the store the time.
    assert!(!a.is_leader_at(at(TTL)));
    assert_eq!(b.try_acquire(at(TTL + 5)).unwrap(), LeaderState::Follower);
    // The old leader's fence still holds: nobody else leads, and the
    // store is where that is decided.
    assert!(fence_holds(&store, &a));

    // Reaping before the expiry ends nothing.
    assert!(reap(&store.store(), at(TTL - 1)).unwrap().is_empty());
    let ended = reap(&store.store(), at(TTL)).unwrap();
    assert_eq!(ended.len(), 1);
    assert_eq!(held(&store), None);
    assert!(!fence_holds(&store, &a));
    // Reaping again finds nothing.
    assert!(reap(&store.store(), at(TTL)).unwrap().is_empty());

    let state = b.try_acquire(at(TTL + 5)).unwrap();
    assert!(state.is_leader());
    assert!(state.epoch().unwrap() > 1);
}

#[test]
fn a_leader_whose_key_was_deleted_or_overwritten_follows() {
    type Tamper = fn(&Tracked, &LeaderState);
    let cases: [(&str, Tamper); 4] = [
        ("deleted", |store, _| {
            store
                .inner
                .txn(TxnRequest::when([]).then([Op::delete(leader_key())]))
                .unwrap();
        }),
        ("another's record", |store, _| {
            let other = LeaderRecord {
                node_id: "node-z".into(),
                epoch: 99,
            };
            store
                .inner
                .txn(TxnRequest::when([]).then([Op::put(leader_key(), other.encode().unwrap())]))
                .unwrap();
        }),
        ("its own record, under no lease", |store, _| {
            let value = held(store).unwrap().value;
            store
                .inner
                .txn(TxnRequest::when([]).then([Op::put(leader_key(), value)]))
                .unwrap();
        }),
        ("its own record, under another lease", |store, _| {
            let value = held(store).unwrap().value;
            let other = store
                .inner
                .lease_grant(DurationMs::from_millis(TTL), at(0))
                .unwrap();
            store
                .inner
                .txn(TxnRequest::when([]).then([Op::put_leased(leader_key(), value, other)]))
                .unwrap();
        }),
    ];
    for (what, tamper) in cases {
        let store = Tracked::new();
        let mut a = elector(&store, "node-a");
        let state = a.try_acquire(at(0)).unwrap();
        tamper(&store, &state);

        assert_eq!(a.keepalive(at(1)).unwrap(), LeaderState::Follower, "{what}");
        assert!(a.fence_compare().is_none(), "{what}");
        // Its own lease, which held nothing any more, is ended.
        assert!(
            !store.lease_exists(lease_of(&state)),
            "{what}: the lease was left behind"
        );
        // What the key holds now was left alone.
        if what != "deleted" {
            assert!(held(&store).is_some(), "{what}");
        }
    }
}

#[test]
fn a_keepalive_that_cannot_reach_the_store_changes_no_belief() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let state = a.try_acquire(at(0)).unwrap();

    for counter in [&store.fail_keepalives, &store.fail_gets] {
        counter.store(1, Ordering::SeqCst);
        assert!(matches!(
            a.keepalive(at(100)),
            Err(EngineError::Store(StoreError::Backend(_)))
        ));
        // Still a leader by belief, with the expiry it knew…
        assert_eq!(a.state(), &state);
        assert!(a.fence_compare().is_some());
        // …and so no longer one once that has passed.
        assert!(a.is_leader_at(at(TTL - 1)));
        assert!(!a.is_leader_at(at(TTL)));
    }
    assert!(a.keepalive(at(200)).unwrap().is_leader());
}

// ---------------------------------------------------------------------
// Stepping down
// ---------------------------------------------------------------------

#[test]
fn stepping_down_frees_the_key_at_once() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let mut b = elector(&store, "node-b");
    let term = a.try_acquire(at(0)).unwrap();
    let fence = a.fence_compare().unwrap();

    a.step_down().unwrap();
    assert_eq!(a.state(), &LeaderState::Follower);
    assert!(a.fence_compare().is_none());
    assert_eq!(held(&store), None);
    assert!(store.live_leases().is_empty());
    assert_eq!(a.last_seen(), None);
    // The fence it had no longer holds.
    assert!(
        !store
            .inner
            .txn(TxnRequest::when([fence]).then([Op::get(leader_key())]))
            .unwrap()
            .succeeded
    );

    // No waiting for the lease to run out.
    let next = b.try_acquire(at(1)).unwrap();
    assert!(next.epoch().unwrap() > term.epoch().unwrap());

    // Stepping down again, or as a follower, does nothing.
    let revision = store.current_revision();
    a.step_down().unwrap();
    elector(&store, "node-c").step_down().unwrap();
    assert_eq!(store.current_revision(), revision);
    assert_eq!(held_record(&store).unwrap().node_id, "node-b");
}

#[test]
fn a_deposed_leader_that_steps_down_leaves_the_new_leader_alone() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let mut b = elector(&store, "node-b");
    a.try_acquire(at(0)).unwrap();
    reap(&store.store(), at(TTL)).unwrap();
    let term = b.try_acquire(at(TTL)).unwrap();
    // `a` has not noticed.
    assert!(a.state().is_leader());

    let revision = store.current_revision();
    a.step_down().unwrap();
    assert_eq!(a.state(), &LeaderState::Follower);
    assert_eq!(store.current_revision(), revision, "nothing was written");
    assert_eq!(held(&store).unwrap().lease, Some(lease_of(&term)));
    assert!(fence_holds(&store, &b));
    assert_eq!(b.keepalive(at(TTL + 1)).unwrap().epoch(), term.epoch());
}

#[test]
fn stepping_down_makes_a_follower_even_if_the_store_fails() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    a.try_acquire(at(0)).unwrap();
    store.fail_gets.store(1, Ordering::SeqCst);
    assert!(matches!(a.step_down(), Err(EngineError::Store(_))));
    assert_eq!(a.state(), &LeaderState::Follower);
    assert!(a.fence_compare().is_none());
    // The key is still there, under a lease nobody renews: it goes
    // when the lease is reaped.
    assert!(held(&store).is_some());
    reap(&store.store(), at(TTL)).unwrap();
    assert_eq!(held(&store), None);
}

// ---------------------------------------------------------------------
// The fence
// ---------------------------------------------------------------------

/// A commit as the leader makes it: the fence, and a write.
fn commit(store: &Tracked, elector: &Elector, value: &str) -> bool {
    let Some(fence) = elector.fence_compare() else {
        return false;
    };
    store
        .inner
        .txn(TxnRequest::when([fence]).then([Op::put(b"/v1/meta/committed".to_vec(), value)]))
        .unwrap()
        .succeeded
}

fn committed(store: &Tracked) -> Option<String> {
    store
        .inner
        .get(b"/v1/meta/committed", None)
        .unwrap()
        .map(|kv| String::from_utf8(kv.value).unwrap())
}

#[test]
fn only_the_leader_of_the_current_term_can_commit() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    let mut b = elector(&store, "node-b");

    assert!(!commit(&store, &a, "a before leading"));
    a.try_acquire(at(0)).unwrap();
    assert!(commit(&store, &a, "a-1"));
    assert!(!commit(&store, &b, "b as follower"));
    assert_eq!(committed(&store).as_deref(), Some("a-1"));

    // `a` stalls; `b` takes over. `a` still believes it leads.
    reap(&store.store(), at(TTL)).unwrap();
    b.try_acquire(at(TTL)).unwrap();
    assert!(a.state().is_leader() && a.fence_compare().is_some());
    assert!(!commit(&store, &a, "a, deposed and unaware"));
    assert!(commit(&store, &b, "b-1"));
    assert_eq!(committed(&store).as_deref(), Some("b-1"));

    // `b` steps down and `a` leads again: a new term, and the fence of
    // its first term stays shut.
    let first_term = a.fence_compare().unwrap();
    b.step_down().unwrap();
    assert!(!commit(&store, &b, "b after stepping down"));
    assert_eq!(a.keepalive(at(TTL + 1)).unwrap(), LeaderState::Follower);
    a.try_acquire(at(TTL + 1)).unwrap();
    let refused = store
        .inner
        .txn(TxnRequest::when([first_term]).then([Op::put(b"/v1/meta/committed".to_vec(), "old")]))
        .unwrap();
    assert!(!refused.succeeded);
    assert!(commit(&store, &a, "a-2"));
    assert_eq!(committed(&store).as_deref(), Some("a-2"));
}

#[test]
fn a_forged_record_does_not_open_the_fence() {
    let store = Tracked::new();
    let mut a = elector(&store, "node-a");
    a.try_acquire(at(0)).unwrap();
    // Somebody else writes a record in a's name, with another epoch.
    let forged = LeaderRecord {
        node_id: "node-a".into(),
        epoch: a.epoch().unwrap() + 1,
    };
    store
        .inner
        .txn(TxnRequest::when([]).then([Op::put(leader_key(), forged.encode().unwrap())]))
        .unwrap();
    assert!(!commit(&store, &a, "a"));
    assert_eq!(committed(&store), None);
    assert_eq!(a.keepalive(at(1)).unwrap(), LeaderState::Follower);
    assert_eq!(a.highest_epoch(), forged.epoch);
}

// ---------------------------------------------------------------------
// Observing
// ---------------------------------------------------------------------

fn drain(stream: &mut WatchStream) -> Vec<WatchEvent> {
    let mut events = Vec::new();
    while let Some(response) = stream.try_next() {
        events.extend(response.unwrap().events);
    }
    events
}

#[test]
fn a_deposed_leader_learns_it_from_the_watch() {
    let store = Tracked::new();
    let mut watch = store
        .inner
        .watch(ROOT.as_bytes(), Revision::new(1))
        .unwrap();
    let mut a = elector(&store, "node-a");
    let mut b = elector(&store, "node-b");

    a.try_acquire(at(0)).unwrap();
    foreign_write(&store.inner);
    // Its own acquisition, and writes elsewhere, change nothing.
    for event in drain(&mut watch) {
        a.observe(&event);
        b.observe(&event);
    }
    assert!(a.state().is_leader());
    assert_eq!(b.state(), &LeaderState::Follower);
    // Watching, the follower knows who leads.
    assert_eq!(b.last_seen(), held_record(&store).as_ref());

    // The lease is reaped: one delete event.
    reap(&store.store(), at(TTL)).unwrap();
    let events = drain(&mut watch);
    assert_eq!(events.len(), 1);
    a.observe(&events[0]);
    assert_eq!(a.state(), &LeaderState::Follower);
    assert!(a.fence_compare().is_none());
    assert_eq!(a.last_seen(), None);
    // No keepalive was needed to learn it.
    assert_eq!(a.keepalive(at(TTL)).unwrap(), LeaderState::Follower);
}

#[test]
fn seeing_the_key_change_hands_deposes_and_seeing_ones_own_record_does_not_crown() {
    let store = Tracked::new();
    let mut watch = store.inner.watch(&leader_key(), Revision::new(1)).unwrap();
    let mut a = elector(&store, "node-a");
    let mut b = elector(&store, "node-b");
    let mut c = elector(&store, "node-c");

    a.try_acquire(at(0)).unwrap();
    reap(&store.store(), at(TTL)).unwrap();
    b.try_acquire(at(TTL)).unwrap();
    let events = drain(&mut watch);
    // a's put, the delete, b's put.
    assert_eq!(events.len(), 3);

    // A watcher that missed the delete and only sees the new leader's
    // put is deposed all the same.
    let mut a_late = elector(&store, "node-a2");
    a_late.observe(&events[2]);
    assert_eq!(a_late.state(), &LeaderState::Follower);
    a.observe(&events[2]);
    assert_eq!(a.state(), &LeaderState::Follower);
    assert_eq!(a.last_seen().unwrap().node_id, "node-b");
    assert_eq!(a.highest_epoch(), b.epoch().unwrap());

    // The new leader is shown the whole history, late: the old
    // leader's put and the delete are from before its term.
    for event in &events {
        b.observe(event);
    }
    assert!(b.state().is_leader());
    assert!(fence_holds(&store, &b));

    // A follower is not made a leader by any of it.
    for event in &events {
        c.observe(event);
    }
    assert_eq!(c.state(), &LeaderState::Follower);
    assert!(c.fence_compare().is_none());
    // Not even by a record that names it.
    let mine = LeaderRecord {
        node_id: "node-c".into(),
        epoch: 1_000,
    };
    b.step_down().unwrap();
    store
        .inner
        .txn(TxnRequest::when([]).then([Op::put(leader_key(), mine.encode().unwrap())]))
        .unwrap();
    for event in drain(&mut watch) {
        c.observe(&event);
    }
    assert_eq!(c.state(), &LeaderState::Follower);
    assert_eq!(c.last_seen(), Some(&mine));
}

#[test]
fn events_of_the_making_of_a_term_do_not_depose_it() {
    // The epoch is put right in a second write: the watch then shows
    // the record as first written, which is not the term's.
    let store = Tracked::new();
    let mut watch = store.inner.watch(&leader_key(), Revision::new(1)).unwrap();
    store
        .before_txn
        .lock()
        .unwrap()
        .push(Some(Box::new(foreign_write)));
    let mut a = elector(&store, "node-a");
    a.try_acquire(at(0)).unwrap();
    let events = drain(&mut watch);
    assert_eq!(events.len(), 2);
    assert_ne!(events[0].kv.value, events[1].kv.value);
    for event in &events {
        a.observe(event);
    }
    assert!(a.state().is_leader());
    assert!(fence_holds(&store, &a));
}

#[test]
fn garbage_in_the_leader_key_deposes_and_is_not_a_record() {
    let store = Tracked::new();
    let mut watch = store.inner.watch(&leader_key(), Revision::new(2)).unwrap();
    let mut a = elector(&store, "node-a");
    a.try_acquire(at(0)).unwrap();
    store
        .inner
        .txn(TxnRequest::when([]).then([Op::put(leader_key(), b"not a record".to_vec())]))
        .unwrap();
    for event in drain(&mut watch) {
        a.observe(&event);
    }
    assert_eq!(a.state(), &LeaderState::Follower);
    assert_eq!(a.last_seen(), None);
    // Nor can anybody acquire over it: the key is there.
    let mut b = elector(&store, "node-b");
    assert_eq!(b.try_acquire(at(1)).unwrap(), LeaderState::Follower);
    assert_eq!(b.last_seen(), None);
}

// ---------------------------------------------------------------------
// Many at once
// ---------------------------------------------------------------------

#[test]
fn of_many_racing_for_the_key_exactly_one_gets_it() {
    const NODES: usize = 8;
    const ROUNDS: usize = 200;
    let store = Tracked::new();
    let mut electors: Vec<Elector> = (0..NODES)
        .map(|node| elector(&store, &format!("node-{node}")))
        .collect();
    let mut epochs = Vec::new();
    let mut wins = [0usize; NODES];

    for round in 0..ROUNDS {
        let now = at(round as u64);
        let start = std::sync::Barrier::new(NODES);
        let states: Vec<LeaderState> = std::thread::scope(|scope| {
            let handles: Vec<_> = electors
                .iter_mut()
                .map(|elector| {
                    let start = &start;
                    scope.spawn(move || {
                        start.wait();
                        elector.try_acquire(now).unwrap()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });

        let leaders: Vec<usize> = (0..NODES)
            .filter(|&node| states[node].is_leader())
            .collect();
        assert_eq!(leaders.len(), 1, "round {round}: {states:?}");
        let leader = leaders[0];
        wins[leader] += 1;
        // The store agrees, and only the winner's fence holds.
        let record = held_record(&store).unwrap();
        assert_eq!(record.node_id, format!("node-{leader}"));
        assert_eq!(Some(record.epoch), states[leader].epoch());
        assert_eq!(
            held(&store).unwrap().create_revision.get(),
            record.epoch,
            "round {round}: the epoch is the revision that took the key"
        );
        for (node, elector) in electors.iter().enumerate() {
            assert_eq!(fence_holds(&store, elector), node == leader);
        }
        assert_eq!(store.live_leases().len(), 1, "round {round}");
        epochs.push(record.epoch);
        electors[leader].step_down().unwrap();
    }

    assert!(
        epochs.windows(2).all(|pair| pair[0] < pair[1]),
        "{epochs:?}"
    );
    assert!(store.live_leases().is_empty());
    let winners = wins.iter().filter(|&&won| won > 0).count();
    println!(
        "leader race: {ROUNDS} rounds of {NODES} threads, one leader each; \
         {winners} different nodes won; epochs {} to {}",
        epochs[0],
        epochs[ROUNDS - 1]
    );
}

// ---------------------------------------------------------------------
// Random histories, against a model
// ---------------------------------------------------------------------

const NODES: usize = 3;

#[derive(Clone, Copy, Debug)]
enum Step {
    Acquire(usize),
    Keepalive(usize),
    Resign(usize),
    Reap,
    Advance(u64),
    /// A write elsewhere in the store.
    Foreign,
    /// Every elector is shown what the watch has delivered.
    Pump,
    /// An operator deletes the leader key by hand.
    DeleteKey,
}

fn step(tamper: bool) -> impl Strategy<Value = Step> {
    let node = 0..NODES;
    prop_oneof![
        6 => node.clone().prop_map(Step::Acquire),
        6 => node.clone().prop_map(Step::Keepalive),
        2 => node.prop_map(Step::Resign),
        4 => Just(Step::Reap),
        6 => prop::sample::select(vec![1, TTL / 3, TTL / 2, TTL - 1, TTL, 2 * TTL])
            .prop_map(Step::Advance),
        3 => Just(Step::Foreign),
        3 => Just(Step::Pump),
        // Weight zero is not allowed: without tampering this is a
        // second way to pump.
        1 => Just(if tamper { Step::DeleteKey } else { Step::Pump }),
    ]
}

/// The election as it should go, written without the elector: terms,
/// the leases they are held under, who holds the key and what each
/// node believes.
#[derive(Default)]
struct Model {
    now: u64,
    next_term: u32,
    /// The term whose record the key holds.
    key: Option<u32>,
    /// The leases the store holds, by term: when each runs out.
    leases: BTreeMap<u32, u64>,
    /// The term each node believes it leads.
    belief: [Option<u32>; NODES],
}

impl Model {
    fn keepalive(&mut self, node: usize) {
        let Some(term) = self.belief[node] else {
            return;
        };
        match self.leases.get(&term) {
            Some(&expires) if self.now < expires => {
                if self.key == Some(term) {
                    self.leases.insert(term, self.now + TTL);
                } else {
                    // Alive, and holding nothing: given up.
                    self.leases.remove(&term);
                    self.belief[node] = None;
                }
            }
            _ => self.belief[node] = None,
        }
    }

    /// Returns the new term if the node took the key.
    fn acquire(&mut self, node: usize) -> Option<u32> {
        if self.belief[node].is_some() {
            self.keepalive(node);
            if self.belief[node].is_some() {
                return None;
            }
        }
        if self.key.is_some() {
            return None;
        }
        let term = self.next_term;
        self.next_term += 1;
        self.key = Some(term);
        self.leases.insert(term, self.now + TTL);
        self.belief[node] = Some(term);
        Some(term)
    }

    fn step_down(&mut self, node: usize) {
        if let Some(term) = self.belief[node].take() {
            if self.key == Some(term) {
                self.key = None;
                self.leases.remove(&term);
            }
        }
    }

    fn reap(&mut self) {
        let now = self.now;
        let ended: Vec<u32> = self
            .leases
            .iter()
            .filter(|(_, &expires)| expires <= now)
            .map(|(&term, _)| term)
            .collect();
        for term in ended {
            self.leases.remove(&term);
            if self.key == Some(term) {
                self.key = None;
            }
        }
    }

    /// Shown the history of the key, a node knows whether its term is
    /// still the key's.
    fn pump(&mut self) {
        for belief in &mut self.belief {
            if belief.is_some() && *belief != self.key {
                *belief = None;
            }
        }
    }
}

/// What the histories of a property covered.
#[derive(Default)]
struct Covered {
    histories: usize,
    steps: usize,
    terms: usize,
    refused_acquires: usize,
    deposed_unaware: usize,
    fences_refused: usize,
    lost_by_keepalive: usize,
    lost_by_watch: usize,
}

static PLAIN: Mutex<Option<Covered>> = Mutex::new(None);
static TAMPERED: Mutex<Option<Covered>> = Mutex::new(None);

/// Runs one history and holds the electors against the model and the
/// store after every step.
fn run_history(
    steps: &[Step],
    tamper: bool,
    covered: &Mutex<Option<Covered>>,
) -> Result<(), TestCaseError> {
    let store = Tracked::new();
    let mut electors: Vec<Elector> = (0..NODES)
        .map(|node| elector(&store, &format!("node-{node}")))
        .collect();
    let mut watches: Vec<WatchStream> = (0..NODES)
        .map(|_| store.inner.watch(&leader_key(), Revision::new(1)).unwrap())
        .collect();
    let mut model = Model::default();
    // The epoch of every term, in the order the terms began.
    let mut epochs: Vec<u64> = Vec::new();
    let mut seen = Covered {
        histories: 1,
        steps: steps.len(),
        ..Covered::default()
    };

    for (index, &step) in steps.iter().enumerate() {
        let now = at(model.now);
        let believed: Vec<bool> = model.belief.iter().map(Option::is_some).collect();
        match step {
            Step::Acquire(node) => {
                let state = electors[node].try_acquire(now).unwrap();
                match model.acquire(node) {
                    Some(term) => {
                        prop_assert!(state.is_leader(), "step {index}: {step:?}");
                        prop_assert_eq!(term as usize, epochs.len());
                        epochs.push(state.epoch().unwrap());
                        seen.terms += 1;
                    }
                    None if model.belief[node].is_none() => seen.refused_acquires += 1,
                    None => {}
                }
            }
            Step::Keepalive(node) => {
                electors[node].keepalive(now).unwrap();
                model.keepalive(node);
                if believed[node] && model.belief[node].is_none() {
                    seen.lost_by_keepalive += 1;
                }
            }
            Step::Resign(node) => {
                electors[node].step_down().unwrap();
                model.step_down(node);
            }
            Step::Reap => {
                reap(&store.store(), now).unwrap();
                model.reap();
            }
            Step::Advance(by) => model.now += by,
            Step::Foreign => foreign_write(&store.inner),
            Step::Pump => {
                for (elector, watch) in electors.iter_mut().zip(&mut watches) {
                    for event in drain(watch) {
                        elector.observe(&event);
                    }
                }
                model.pump();
                seen.lost_by_watch += (0..NODES)
                    .filter(|&node| believed[node] && model.belief[node].is_none())
                    .count();
            }
            Step::DeleteKey => {
                store
                    .inner
                    .txn(TxnRequest::when([]).then([Op::delete(leader_key())]))
                    .unwrap();
                model.key = None;
            }
        }
        let now = at(model.now);

        // Equivalence: every elector believes what the model says.
        for node in 0..NODES {
            let state = electors[node].state();
            match model.belief[node] {
                None => {
                    prop_assert_eq!(state, &LeaderState::Follower, "step {}: {:?}", index, step)
                }
                Some(term) => {
                    prop_assert_eq!(
                        state.epoch(),
                        Some(epochs[term as usize]),
                        "step {}: {:?}",
                        index,
                        step
                    );
                }
            }
            prop_assert_eq!(electors[node].fence_compare().is_some(), state.is_leader());
            // Belief in a lease outlasts neither the model's lease nor
            // the store's.
            if let (Some(term), true) = (model.belief[node], electors[node].is_leader_at(now)) {
                prop_assert!(model
                    .leases
                    .get(&term)
                    .is_none_or(|&expires| model.now < expires));
            }
        }

        // The store holds what the model says it holds.
        match (model.key, held(&store)) {
            (None, None) => {}
            (Some(term), Some(kv)) => {
                let record = LeaderRecord::decode(&kv.value).unwrap();
                prop_assert_eq!(record.epoch, epochs[term as usize]);
                prop_assert_eq!(kv.create_revision.get(), record.epoch);
                let holder = model.belief.iter().position(|belief| *belief == Some(term));
                if let Some(holder) = holder {
                    prop_assert_eq!(record.node_id, format!("node-{holder}"));
                }
                prop_assert!(kv.lease.is_some(), "the key is under a lease");
            }
            (model, store) => {
                return Err(TestCaseError::fail(format!(
                    "step {index}: {step:?}: the model says {model:?}, the store holds {store:?}"
                )))
            }
        }

        // Safety: the store lets through exactly the term that holds
        // the key, whoever else believes it leads.
        let mut open = 0;
        for node in 0..NODES {
            let holds = fence_holds(&store, &electors[node]);
            let should = model.belief[node].is_some() && model.belief[node] == model.key;
            prop_assert_eq!(holds, should, "step {}: {:?}: node {}", index, step, node);
            open += usize::from(holds);
            if model.belief[node].is_some() && !should {
                seen.deposed_unaware += 1;
                seen.fences_refused += 1;
            }
        }
        prop_assert!(open <= 1);

        // Safety: without tampering, no two nodes hold a live lease
        // and believe they lead.
        if !tamper {
            let live = (0..NODES)
                .filter(|&node| electors[node].is_leader_at(now))
                .count();
            prop_assert!(
                live <= 1,
                "step {}: {:?}: {} live leaders",
                index,
                step,
                live
            );
        }

        // Epochs only ever grow.
        prop_assert!(
            epochs.windows(2).all(|pair| pair[0] < pair[1]),
            "{:?}",
            epochs
        );
    }

    // Nothing but the terms' own leases is ever left in the store.
    let live = store.live_leases();
    prop_assert!(
        live.len() <= model.leases.len(),
        "{live:?} against {:?}",
        model.leases
    );

    let mut guard = covered.lock().unwrap();
    let total = guard.get_or_insert_with(Covered::default);
    total.histories += seen.histories;
    total.steps += seen.steps;
    total.terms += seen.terms;
    total.refused_acquires += seen.refused_acquires;
    total.deposed_unaware += seen.deposed_unaware;
    total.fences_refused += seen.fences_refused;
    total.lost_by_keepalive += seen.lost_by_keepalive;
    total.lost_by_watch += seen.lost_by_watch;
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 1_500,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// Electors that acquire, renew, step down and are reaped in any
    /// order believe what the model says, never two at once with a
    /// live lease, and the store lets only the true leader commit.
    #[test]
    fn electors_follow_the_model_and_never_lead_together(
        steps in prop::collection::vec(step(false), 1..80),
    ) {
        run_history(&steps, false, &PLAIN)?;
    }

    /// The same with an operator deleting the leader key by hand, so
    /// that two nodes can believe they lead at once: the fence still
    /// lets only one of them commit.
    #[test]
    fn the_fence_holds_when_the_key_is_tampered_with(
        steps in prop::collection::vec(step(true), 1..80),
    ) {
        run_history(&steps, true, &TAMPERED)?;
    }
}

/// The properties above, run once more and measured: the histories
/// must have reached the cases the properties are about.
#[test]
fn the_random_histories_reach_the_dangerous_cases() {
    electors_follow_the_model_and_never_lead_together();
    the_fence_holds_when_the_key_is_tampered_with();
    for (what, covered) in [("plain", &PLAIN), ("tampered", &TAMPERED)] {
        let guard = covered.lock().unwrap();
        let covered = guard.as_ref().expect("the property ran");
        println!(
            "leader histories ({what}): {} histories, {} steps, {} terms begun, \
             {} acquisitions refused, {} leaderships lost by keepalive and {} by the watch; \
             {} times a deposed node still believed it led, and its fence was refused each time",
            covered.histories,
            covered.steps,
            covered.terms,
            covered.refused_acquires,
            covered.lost_by_keepalive,
            covered.lost_by_watch,
            covered.deposed_unaware,
        );
        assert!(covered.histories >= 1_500);
        assert!(covered.terms >= 3_000, "{}", covered.terms);
        assert!(covered.refused_acquires >= 1_000);
        assert!(covered.lost_by_keepalive >= 300);
        assert!(covered.lost_by_watch >= 100);
        assert!(covered.deposed_unaware >= 500);
        assert_eq!(covered.fences_refused, covered.deposed_unaware);
    }
}
