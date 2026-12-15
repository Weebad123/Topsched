//! The in-memory backend.
//!
//! [`MemoryStore`] is an [`MvccState`] behind a mutex and a
//! [`WatchHub`]: the whole store with nothing underneath it. It is what
//! tests and the simulator run on, and with
//! [`snapshot_bytes`](MemoryStore::snapshot_bytes) and
//! [`from_snapshot`](MemoryStore::from_snapshot) a run can be saved and
//! picked up again.
//!
//! # Locking
//!
//! Every call locks the state, does its work on it and unlocks. What a
//! write changed goes to the watchers only after the state is unlocked,
//! so a slow fan-out never holds up a read.
//!
//! Revisions must still reach the hub in the order they were made: a
//! watcher that had been sent revision 8 would take a late revision 7
//! for a repeat and drop it. A writer therefore *queues* its events
//! while it still holds the state's lock, which costs a push and puts
//! them in commit order, gives the lock up, and then delivers: under
//! the hub's lock, it sends whatever is queued, in order. Whichever
//! writer gets to the hub first sends for the others too, and none
//! returns before its own events have been sent. No writer waits for a
//! fan-out while it holds the state's lock.
//!
//! A new watch reads its backlog and registers with the hub under the
//! state's lock, and is registered for the revisions after the state's.
//! Events of earlier revisions that are still queued pass it by, since
//! its backlog has them; those of later ones are queued after it is
//! registered. No revision is missed and none comes twice.
//!
//! Where two locks are held at once it is the state's and then the
//! hub's, in that order; readers take the state's only.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use topsched_model::ids::{DurationMs, Timestamp};

use crate::mvcc::MvccState;
use crate::traits::{KvStore, RangePage};
use crate::txn::{TxnRequest, TxnResponse};
use crate::watch::{
    Outbox, WatchEvent, WatchHub, WatchResponse, WatchStream, DEFAULT_WATCH_CAPACITY,
};
use crate::{KeyValue, LeaseId, Result, Revision, StoreError, StoreLimits};

/// The error of a lock that a panicking thread left behind. What the
/// lock guards may be half changed, so it is not used again.
pub(crate) fn poisoned(what: &str) -> StoreError {
    StoreError::Backend(format!(
        "the {what} lock is poisoned: a thread panicked while holding it"
    ))
}

/// Opens a watch of `prefix` from `from_revision`: reads its backlog
/// from `state` and registers it with `hub`.
///
/// The caller holds the locks of both, so that no revision is made
/// between the reading and the registering; see the
/// [module documentation](self#locking).
pub(crate) fn open_watch(
    state: &MvccState,
    hub: &mut WatchHub,
    prefix: &[u8],
    from_revision: Revision,
) -> Result<WatchStream> {
    let backlog = state
        .history_under(prefix, from_revision)?
        .into_iter()
        .map(|(revision, events)| WatchResponse::events(revision, events))
        .collect();
    // The backlog covers everything up to the state's revision, whether
    // or not any of it was under the prefix: live delivery starts after,
    // and events of those revisions that are still queued are not for
    // this watcher.
    let live_from = state.revision().checked_next().unwrap_or(state.revision());
    Ok(hub.register(prefix.to_vec(), from_revision.max(live_from), backlog))
}

#[derive(Debug)]
struct Inner {
    state: Mutex<MvccState>,
    /// The hub, and what is on its way to it.
    outbox: Outbox,
}

/// The in-memory store. See the [module documentation](self).
///
/// Cloning gives another handle to the same store. Watches end, without
/// an error, when the last handle is dropped.
#[derive(Clone, Debug)]
pub struct MemoryStore {
    inner: Arc<Inner>,
}

impl Default for MemoryStore {
    /// An empty store with the default limits and watch capacity.
    fn default() -> Self {
        Self::build(MvccState::default(), WatchHub::default())
    }
}

impl MemoryStore {
    fn build(state: MvccState, hub: WatchHub) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(state),
                outbox: Outbox::new(hub),
            }),
        }
    }

    /// An empty store at revision zero that accepts what `limits`
    /// allow.
    ///
    /// # Errors
    ///
    /// Whatever [`StoreLimits::validate`] gives.
    pub fn new(limits: StoreLimits) -> Result<Self> {
        Self::from_state(MvccState::new(limits)?, DEFAULT_WATCH_CAPACITY)
    }

    /// A store that starts as `state`, whose watchers each have room
    /// for `watch_capacity` responses.
    ///
    /// # Errors
    ///
    /// [`StoreError::InvalidArgument`] for a capacity the
    /// [`WatchHub`] refuses.
    pub fn from_state(state: MvccState, watch_capacity: usize) -> Result<Self> {
        Ok(Self::build(state, WatchHub::new(watch_capacity)?))
    }

    /// A store that starts as the state in `bytes`, which
    /// [`snapshot_bytes`](Self::snapshot_bytes) made.
    ///
    /// # Errors
    ///
    /// [`StoreError::Codec`] if the bytes are not a snapshot, or
    /// describe a state that does not hold together.
    pub fn from_snapshot(bytes: &[u8]) -> Result<Self> {
        Self::from_state(
            MvccState::from_snapshot_bytes(bytes)?,
            DEFAULT_WATCH_CAPACITY,
        )
    }

    /// The whole state as bytes: every key with its history, and the
    /// leases. Two stores that went through the same steps give the
    /// same bytes.
    ///
    /// # Errors
    ///
    /// [`StoreError::Backend`] if the state's lock is poisoned.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>> {
        self.state()?.snapshot_bytes()
    }

    /// How many watches are open. One whose stream was dropped counts
    /// until the next change reaches the hub.
    #[must_use]
    pub fn watcher_count(&self) -> usize {
        self.inner.outbox.hub().len()
    }

    fn state(&self) -> Result<MutexGuard<'_, MvccState>> {
        self.inner.state.lock().map_err(|_| poisoned("state"))
    }

    /// Sends the events of `revision` to the watchers: queued under the
    /// state's lock, delivered after it is given up. See the
    /// [module documentation](self#locking).
    fn publish(
        &self,
        state: MutexGuard<'_, MvccState>,
        revision: Revision,
        events: Vec<WatchEvent>,
    ) {
        if events.is_empty() {
            return;
        }
        self.inner.outbox.queue_events(revision, events);
        drop(state);
        self.inner.outbox.deliver();
    }
}

impl KvStore for MemoryStore {
    fn current_revision(&self) -> Revision {
        // Reading a number is safe whatever a panic interrupted.
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .revision()
    }

    fn compacted_revision(&self) -> Revision {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .compacted()
    }

    fn get(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>> {
        self.state()?.get_at(key, at)
    }

    fn range(
        &self,
        prefix: &[u8],
        at: Option<Revision>,
        after_key: Option<&[u8]>,
        limit: u32,
    ) -> Result<RangePage> {
        self.state()?.range_at(prefix, at, after_key, limit)
    }

    fn txn(&self, req: TxnRequest) -> Result<TxnResponse> {
        let mut state = self.state()?;
        let (response, events) = state.apply_txn(&req)?;
        self.publish(state, response.revision, events);
        Ok(response)
    }

    fn watch(&self, prefix: &[u8], from_revision: Revision) -> Result<WatchStream> {
        let state = self.state()?;
        let mut hub = self.inner.outbox.hub();
        open_watch(&state, &mut hub, prefix, from_revision)
    }

    fn compact(&self, revision: Revision) -> Result<()> {
        self.state()?.compact(revision)
    }

    fn lease_grant(&self, ttl: DurationMs, now: Timestamp) -> Result<LeaseId> {
        self.state()?.lease_grant(ttl, now)
    }

    fn lease_keepalive(&self, id: LeaseId, now: Timestamp) -> Result<Timestamp> {
        self.state()?.lease_keepalive(id, now)
    }

    fn lease_revoke(&self, id: LeaseId) -> Result<()> {
        let mut state = self.state()?;
        let (revision, events) = state.lease_revoke(id)?;
        self.publish(state, revision, events);
        Ok(())
    }

    fn expire_leases(&self, now: Timestamp) -> Result<Vec<LeaseId>> {
        let mut state = self.state()?;
        let expiry = state.expire(now)?;
        self.publish(state, expiry.revision, expiry.events);
        Ok(expiry.expired)
    }

    fn request_progress(&self) {
        // In line behind every revision already made, as its events are.
        let state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.inner.outbox.queue_progress(state.revision());
        drop(state);
        self.inner.outbox.deliver();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::txn::Op;

    fn put(store: &MemoryStore, key: &[u8], value: &[u8]) -> Revision {
        store
            .txn(TxnRequest::when([]).then([Op::put(key, value)]))
            .unwrap()
            .revision
    }

    #[test]
    fn the_store_is_send_sync_and_shared_by_its_clones() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<MemoryStore>();

        let store = MemoryStore::default();
        let other = store.clone();
        put(&store, b"k", b"v");
        assert_eq!(other.current_revision(), Revision::new(1));
        assert_eq!(other.get(b"k", None).unwrap().unwrap().value, b"v");
        let on_a_thread = std::thread::spawn(move || put(&other, b"k", b"w"));
        assert_eq!(on_a_thread.join().unwrap(), Revision::new(2));
        assert_eq!(store.get(b"k", None).unwrap().unwrap().value, b"w");
    }

    #[test]
    fn limits_are_checked_and_kept() {
        let small = StoreLimits {
            max_key_bytes: 4,
            max_value_bytes: 4,
            max_txn_bytes: 64,
            ..StoreLimits::default()
        };
        let store = MemoryStore::new(small).unwrap();
        assert!(matches!(
            store.txn(TxnRequest::when([]).then([Op::put(b"12345", b"v")])),
            Err(StoreError::KeyInvalid(_))
        ));
        assert_eq!(store.current_revision(), Revision::ZERO);
        let none = StoreLimits {
            max_txn_ops: 0,
            ..StoreLimits::default()
        };
        assert!(MemoryStore::new(none).is_err());
        assert!(MemoryStore::from_state(MvccState::default(), 0).is_err());
    }

    #[test]
    fn a_snapshot_starts_a_store_where_the_other_was() {
        let store = MemoryStore::default();
        let lease = store
            .lease_grant(DurationMs::from_millis(50), Timestamp::from_millis(0))
            .unwrap();
        put(&store, b"a", b"1");
        store
            .txn(TxnRequest::when([]).then([Op::put_leased(b"b", b"2", lease)]))
            .unwrap();
        store.compact(Revision::new(1)).unwrap();
        let bytes = store.snapshot_bytes().unwrap();

        let again = MemoryStore::from_snapshot(&bytes).unwrap();
        assert_eq!(again.snapshot_bytes().unwrap(), bytes);
        assert_eq!(again.current_revision(), Revision::new(2));
        assert_eq!(again.compacted_revision(), Revision::new(1));
        // The two go on alike, and apart.
        assert_eq!(
            again.expire_leases(Timestamp::from_millis(50)).unwrap(),
            [lease]
        );
        assert_eq!(again.get(b"b", None).unwrap(), None);
        assert!(store.get(b"b", None).unwrap().is_some());

        assert!(matches!(
            MemoryStore::from_snapshot(&bytes[..bytes.len() - 1]),
            Err(StoreError::Codec(_))
        ));
    }

    #[test]
    fn a_watch_ends_quietly_when_the_store_is_dropped() {
        let store = MemoryStore::default();
        let mut watch = store.watch(b"", Revision::new(1)).unwrap();
        assert_eq!(store.watcher_count(), 1);
        put(&store, b"k", b"v");
        drop(store);
        assert_eq!(
            watch.try_next().unwrap().unwrap().revision,
            Revision::new(1)
        );
        assert!(watch.try_next().is_none());
    }

    #[test]
    fn a_dropped_watch_is_let_go_on_the_next_change() {
        let store = MemoryStore::default();
        let watch = store.watch(b"", Revision::new(1)).unwrap();
        let _kept = store.watch(b"", Revision::new(1)).unwrap();
        drop(watch);
        assert_eq!(store.watcher_count(), 2);
        put(&store, b"k", b"v");
        assert_eq!(store.watcher_count(), 1);
    }
}
