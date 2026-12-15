//! The interface every backend offers, and a typed layer over it.
//!
//! [`KvStore`] is the store as the runtime sees it: reads at a revision,
//! transactions, watches, compaction and leases. The in-memory and the
//! redb backend both implement it over the same
//! [`MvccState`](crate::mvcc::MvccState) and
//! [`WatchHub`](crate::watch::WatchHub), so they answer alike.
//!
//! [`TypedStore`] sits on top: it takes [`Key`]s and values of the
//! model's types, and encodes and decodes them with a [`Codec`].
//!
//! # The contract
//!
//! * **Revisions.** The store starts at revision zero. Every
//!   transaction that changes a key, every revoked lease that held
//!   keys and every call of [`expire_leases`](KvStore::expire_leases)
//!   that ends one moves it to the next revision, and everything that
//!   one step changed carries that revision. Nothing else moves it.
//! * **Reads at a revision.** A read without a revision reads the
//!   latest. One with a revision sees the store exactly as it was then,
//!   as long as that is not older than the compacted revision; older
//!   is [`StoreError::Compacted`], later than the store is
//!   [`StoreError::FutureRevision`].
//! * **Watches.** A watch from revision `r` is sent every change at
//!   `r` and after, in order, nothing twice. Starting at or below the
//!   compacted revision is [`StoreError::Compacted`], since what
//!   happened then is gone: compaction keeps the state at the
//!   compacted revision, not how it came about.
//! * **No clock.** Leases are granted and kept alive as of a `now` the
//!   caller gives, and end only when
//!   [`expire_leases`](KvStore::expire_leases) is called with a `now`
//!   at or past their expiry.

use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use topsched_model::ids::{DurationMs, Timestamp};

use crate::codec::{Codec, SCHEMA_V1};
use crate::keys::{prefix, Key, KeyKind};
use crate::txn::{CmpOp, Compare, CompareTarget, Op, OpResult, TxnRequest, TxnResponse};
use crate::watch::WatchStream;
use crate::{KeyValue, LeaseId, Result, Revision, StoreError};

/// One page of a range read.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangePage {
    /// The keys found, in key order.
    pub kvs: Vec<KeyValue>,
    /// Whether there are more keys under the prefix after the last of
    /// `kvs`. To read on, ask again from after that key, at `revision`.
    pub more: bool,
    /// The revision the page was read at.
    pub revision: Revision,
}

/// The store, as every backend offers it. See the
/// [module documentation](self) for the contract.
pub trait KvStore: Send + Sync {
    /// The store's revision: that of the last change.
    fn current_revision(&self) -> Revision;

    /// The revision the store has been compacted to; zero if never.
    /// Reads at this revision still work, and watches from the one after.
    fn compacted_revision(&self) -> Revision;

    /// The key as it was at `at`, or now if `at` is `None`.
    ///
    /// # Errors
    ///
    /// [`StoreError::KeyInvalid`] for an empty or too long key, and
    /// [`StoreError::Compacted`] or [`StoreError::FutureRevision`] for
    /// a revision the store cannot read at.
    fn get(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>>;

    /// Up to `limit` keys under `prefix`, in key order, as they were at
    /// `at`, or now. With `after_key`, only the keys after it: pass the
    /// last key of the previous page, and the page's revision as `at`,
    /// to read on.
    ///
    /// # Errors
    ///
    /// As [`get`](Self::get), and [`StoreError::InvalidArgument`] for a
    /// limit of zero or above the store's
    /// [`max_range_limit`](crate::StoreLimits::max_range_limit).
    fn range(
        &self,
        prefix: &[u8],
        at: Option<Revision>,
        after_key: Option<&[u8]>,
        limit: u32,
    ) -> Result<RangePage>;

    /// Runs a transaction. See [`txn`](crate::txn).
    ///
    /// # Errors
    ///
    /// Whatever [`TxnRequest::validate`] gives, and
    /// [`StoreError::LeaseNotFound`] for a put under a lease the store
    /// does not hold. A refused transaction changes nothing.
    fn txn(&self, req: TxnRequest) -> Result<TxnResponse>;

    /// Watches every key under `prefix`, from `from_revision` on. What
    /// happened from then up to now is sent first, then what happens.
    /// To be sent only what happens from now, watch from the revision
    /// after [`current_revision`](Self::current_revision).
    ///
    /// # Errors
    ///
    /// [`StoreError::Compacted`] if `from_revision` is at or below the
    /// compacted revision, and [`StoreError::KeyInvalid`] for a prefix
    /// that is too long.
    fn watch(&self, prefix: &[u8], from_revision: Revision) -> Result<WatchStream>;

    /// Forgets the history older than `revision`: after this, reads
    /// work at `revision` and later only, and watches from the revision
    /// after it on.
    ///
    /// # Errors
    ///
    /// [`StoreError::FutureRevision`] for a revision the store has not
    /// reached, and [`StoreError::Compacted`] for one below the
    /// revision it is already compacted to.
    fn compact(&self, revision: Revision) -> Result<()>;

    /// Grants a lease of `ttl`, as of `now`: it expires at `now + ttl`
    /// unless kept alive.
    ///
    /// # Errors
    ///
    /// [`StoreError::InvalidArgument`] for a `ttl` of zero, or one that
    /// takes the expiry past the end of time.
    fn lease_grant(&self, ttl: DurationMs, now: Timestamp) -> Result<LeaseId>;

    /// Keeps a lease alive: it now expires a whole `ttl` after `now`.
    /// Returns the new expiry.
    ///
    /// # Errors
    ///
    /// [`StoreError::LeaseNotFound`] if the store does not hold the
    /// lease, or holds it but its expiry is at or before `now`: a lease
    /// that has run out stays out, whether or not it has been expired
    /// yet.
    fn lease_keepalive(&self, id: LeaseId, now: Timestamp) -> Result<Timestamp>;

    /// Ends a lease now and deletes its keys, all at one revision.
    ///
    /// # Errors
    ///
    /// [`StoreError::LeaseNotFound`] if the store does not hold it.
    fn lease_revoke(&self, id: LeaseId) -> Result<()>;

    /// Ends every lease whose expiry is at or before `now`, deleting
    /// all their keys at one revision. Returns the leases ended, in ID
    /// order.
    ///
    /// # Errors
    ///
    /// Only if the backend fails.
    fn expire_leases(&self, now: Timestamp) -> Result<Vec<LeaseId>>;

    /// Sends every watcher a progress notification at the current
    /// revision.
    fn request_progress(&self);
}

/// Implements [`KvStore`] for a pointer to a store by passing every call
/// through.
macro_rules! forward_kv_store {
    ($($pointer:ty),*) => {$(
        impl<S: KvStore + ?Sized> KvStore for $pointer {
            fn current_revision(&self) -> Revision {
                (**self).current_revision()
            }
            fn compacted_revision(&self) -> Revision {
                (**self).compacted_revision()
            }
            fn get(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>> {
                (**self).get(key, at)
            }
            fn range(
                &self,
                prefix: &[u8],
                at: Option<Revision>,
                after_key: Option<&[u8]>,
                limit: u32,
            ) -> Result<RangePage> {
                (**self).range(prefix, at, after_key, limit)
            }
            fn txn(&self, req: TxnRequest) -> Result<TxnResponse> {
                (**self).txn(req)
            }
            fn watch(&self, prefix: &[u8], from_revision: Revision) -> Result<WatchStream> {
                (**self).watch(prefix, from_revision)
            }
            fn compact(&self, revision: Revision) -> Result<()> {
                (**self).compact(revision)
            }
            fn lease_grant(&self, ttl: DurationMs, now: Timestamp) -> Result<LeaseId> {
                (**self).lease_grant(ttl, now)
            }
            fn lease_keepalive(&self, id: LeaseId, now: Timestamp) -> Result<Timestamp> {
                (**self).lease_keepalive(id, now)
            }
            fn lease_revoke(&self, id: LeaseId) -> Result<()> {
                (**self).lease_revoke(id)
            }
            fn expire_leases(&self, now: Timestamp) -> Result<Vec<LeaseId>> {
                (**self).expire_leases(now)
            }
            fn request_progress(&self) {
                (**self).request_progress()
            }
        }
    )*};
}

forward_kv_store!(&S, Arc<S>, Box<S>);

/// A decoded value with what the store knows about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Versioned<T> {
    /// The value.
    pub value: T,
    /// The stored key and value with their revisions, version and
    /// lease.
    pub kv: KeyValue,
}

impl<T> Versioned<T> {
    /// The revision the value was written at. Pass it to
    /// [`TypedStore::cas_put`] to replace the value only if nobody has
    /// written it since.
    #[must_use]
    pub fn mod_revision(&self) -> Revision {
        self.kv.mod_revision
    }
}

/// What became of a [`TypedStore::cas_put`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CasOutcome {
    /// The value was written, at this revision.
    Committed {
        /// The revision of the write.
        revision: Revision,
    },
    /// The key was not as expected, and nothing was written.
    Conflict {
        /// The key as it is, if it exists.
        current: Option<KeyValue>,
    },
}

/// The page size of [`TypedStore::range_typed`] unless told otherwise.
pub const DEFAULT_PAGE_SIZE: u32 = 1_000;

/// Typed reads and writes over a [`KvStore`]: keys are [`Key`]s, values
/// are encoded with a [`Codec`] at one schema version.
///
/// A value stored at another schema version is refused on the way out
/// with [`StoreError::Codec`], so that a reader of one shape never
/// misreads another.
#[derive(Clone, Debug)]
pub struct TypedStore<S, C> {
    store: S,
    codec: C,
    schema: u16,
    page_size: u32,
}

/// The one result of a single-operation transaction, or an error saying
/// the store answered out of shape.
fn only_result(response: TxnResponse) -> Result<OpResult> {
    let count = response.results.len();
    let mut results = response.results.into_iter();
    match (results.next(), count) {
        (Some(result), 1) => Ok(result),
        _ => Err(StoreError::Backend(format!(
            "expected one result, the store returned {count}"
        ))),
    }
}

fn unexpected(result: &OpResult) -> StoreError {
    StoreError::Backend(format!("unexpected result {result:?}"))
}

impl<S: KvStore, C: Codec> TypedStore<S, C> {
    /// A typed store over `store` that encodes with `codec` at
    /// [`SCHEMA_V1`].
    pub fn new(store: S, codec: C) -> Self {
        Self {
            store,
            codec,
            schema: SCHEMA_V1,
            page_size: DEFAULT_PAGE_SIZE,
        }
    }

    /// The same store, encoding at schema version `schema` and refusing
    /// values at any other.
    #[must_use]
    pub fn with_schema(mut self, schema: u16) -> Self {
        self.schema = schema;
        self
    }

    /// The same store, reading ranges `page_size` keys at a time. It
    /// must be within the store's range limit.
    #[must_use]
    pub fn with_page_size(mut self, page_size: u32) -> Self {
        self.page_size = page_size;
        self
    }

    /// The store underneath.
    pub fn store(&self) -> &S {
        &self.store
    }

    /// The codec.
    pub fn codec(&self) -> &C {
        &self.codec
    }

    /// The schema version values are written and read at.
    pub fn schema(&self) -> u16 {
        self.schema
    }

    fn decode<T: DeserializeOwned>(&self, kv: KeyValue) -> Result<Versioned<T>> {
        let value = self.codec.decode_as(&kv.value, self.schema)?;
        Ok(Versioned { value, kv })
    }

    /// The value under `key`, if there is one.
    ///
    /// # Errors
    ///
    /// [`StoreError::Codec`] if the value is not a `T` at the store's
    /// schema version, and whatever [`KvStore::get`] gives.
    pub fn get_typed<T: DeserializeOwned>(&self, key: &Key) -> Result<Option<Versioned<T>>> {
        self.store
            .get(&key.to_bytes(), None)?
            .map(|kv| self.decode(kv))
            .transpose()
    }

    /// Writes `value` under `key`, held under `lease` if one is given.
    /// Returns the revision of the write.
    ///
    /// # Errors
    ///
    /// [`StoreError::Codec`] if the value cannot be encoded, and
    /// whatever [`KvStore::txn`] gives.
    pub fn put_typed<T: Serialize>(
        &self,
        key: &Key,
        value: &T,
        lease: Option<LeaseId>,
    ) -> Result<Revision> {
        let value = self.codec.encode(value, self.schema)?;
        let op = Op::Put {
            key: key.to_bytes(),
            value,
            lease,
            prev_kv: false,
        };
        let response = self.store.txn(TxnRequest::when([]).then([op]))?;
        Ok(response.revision)
    }

    /// Writes `value` under `key` only if nobody has written the key
    /// since `expected_mod_revision`: if the key's last write was at
    /// exactly that revision or, for `None`, if the key does not exist.
    ///
    /// The value is held under no lease. On a conflict the key is read
    /// in the same transaction, so what comes back is what was in the
    /// way.
    ///
    /// # Errors
    ///
    /// As [`put_typed`](Self::put_typed). A conflict is not an error.
    pub fn cas_put<T: Serialize>(
        &self,
        key: &Key,
        value: &T,
        expected_mod_revision: Option<Revision>,
    ) -> Result<CasOutcome> {
        let bytes = key.to_bytes();
        let target = match expected_mod_revision {
            None => CompareTarget::Missing,
            Some(revision) => CompareTarget::ModRevision(CmpOp::Eq, revision),
        };
        let value = self.codec.encode(value, self.schema)?;
        let txn = TxnRequest::when([Compare::new(bytes.clone(), target)])
            .then([Op::put(bytes.clone(), value)])
            .otherwise([Op::get(bytes)]);
        let response = self.store.txn(txn)?;
        let (succeeded, revision) = (response.succeeded, response.revision);
        match only_result(response)? {
            OpResult::Put { .. } if succeeded => Ok(CasOutcome::Committed { revision }),
            OpResult::Get(current) if !succeeded => Ok(CasOutcome::Conflict { current }),
            other => Err(unexpected(&other)),
        }
    }

    /// Deletes `key`. Returns what it held, if it existed.
    ///
    /// # Errors
    ///
    /// Whatever [`KvStore::txn`] gives.
    pub fn delete(&self, key: &Key) -> Result<Option<KeyValue>> {
        let txn = TxnRequest::when([]).then([Op::delete(key.to_bytes()).with_prev_kv()]);
        match only_result(self.store.txn(txn)?)? {
            OpResult::Delete { prevs, .. } => Ok(prevs.into_iter().next()),
            other => Err(unexpected(&other)),
        }
    }

    /// Every value of `kind`, in key order, all read at one revision,
    /// a page at a time.
    ///
    /// # Errors
    ///
    /// [`StoreError::KeyInvalid`] for a stored key that does not follow
    /// the schema, [`StoreError::Codec`] for a value that is not a `T`,
    /// [`StoreError::Compacted`] if the store is compacted past the
    /// revision of the first page before the last is read, and
    /// whatever [`KvStore::range`] gives.
    pub fn range_typed<T: DeserializeOwned>(
        &self,
        kind: KeyKind,
    ) -> Result<Vec<(Key, Versioned<T>)>> {
        let prefix = prefix(kind);
        let mut out = Vec::new();
        let mut at = None;
        let mut after: Option<Vec<u8>> = None;
        loop {
            let page = self
                .store
                .range(&prefix, at, after.as_deref(), self.page_size)?;
            at = Some(page.revision);
            after = page.kvs.last().map(|kv| kv.key.clone());
            for kv in page.kvs {
                let key = Key::parse(&kv.key)?;
                out.push((key, self.decode(kv)?));
            }
            if !page.more || after.is_none() {
                return Ok(out);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! A store made of the two shared parts, to try the contract and the
    //! typed layer against.

    use std::sync::Mutex;

    use topsched_model::ids::QueueId;

    use super::*;
    use crate::codec::{AnyCodec, Format, JsonCodec};
    use crate::mvcc::MvccState;
    use crate::watch::{EventKind, WatchHub, WatchResponse};
    use crate::StoreLimits;

    /// An [`MvccState`] and a [`WatchHub`] behind one lock: all a
    /// backend is, short of persistence.
    #[derive(Debug, Default)]
    pub(crate) struct TestStore {
        inner: Mutex<(MvccState, WatchHub)>,
    }

    impl TestStore {
        pub(crate) fn with_limits(limits: StoreLimits, capacity: usize) -> Self {
            Self {
                inner: Mutex::new((
                    MvccState::new(limits).unwrap(),
                    WatchHub::new(capacity).unwrap(),
                )),
            }
        }

        fn lock(&self) -> std::sync::MutexGuard<'_, (MvccState, WatchHub)> {
            self.inner.lock().unwrap()
        }
    }

    impl KvStore for TestStore {
        fn current_revision(&self) -> Revision {
            self.lock().0.revision()
        }
        fn compacted_revision(&self) -> Revision {
            self.lock().0.compacted()
        }
        fn get(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>> {
            self.lock().0.get_at(key, at)
        }
        fn range(
            &self,
            prefix: &[u8],
            at: Option<Revision>,
            after_key: Option<&[u8]>,
            limit: u32,
        ) -> Result<RangePage> {
            self.lock().0.range_at(prefix, at, after_key, limit)
        }
        fn txn(&self, req: TxnRequest) -> Result<TxnResponse> {
            let mut inner = self.lock();
            let (state, hub) = &mut *inner;
            let (response, events) = state.apply_txn(&req)?;
            hub.dispatch(response.revision, &events);
            Ok(response)
        }
        fn watch(&self, prefix: &[u8], from_revision: Revision) -> Result<WatchStream> {
            let mut inner = self.lock();
            let (state, hub) = &mut *inner;
            let backlog = state
                .history_under(prefix, from_revision)?
                .into_iter()
                .map(|(revision, events)| WatchResponse::events(revision, events))
                .collect();
            Ok(hub.register(prefix.to_vec(), from_revision, backlog))
        }
        fn compact(&self, revision: Revision) -> Result<()> {
            self.lock().0.compact(revision)
        }
        fn lease_grant(&self, ttl: DurationMs, now: Timestamp) -> Result<LeaseId> {
            self.lock().0.lease_grant(ttl, now)
        }
        fn lease_keepalive(&self, id: LeaseId, now: Timestamp) -> Result<Timestamp> {
            self.lock().0.lease_keepalive(id, now)
        }
        fn lease_revoke(&self, id: LeaseId) -> Result<()> {
            let mut inner = self.lock();
            let (state, hub) = &mut *inner;
            let (revision, events) = state.lease_revoke(id)?;
            hub.dispatch(revision, &events);
            Ok(())
        }
        fn expire_leases(&self, now: Timestamp) -> Result<Vec<LeaseId>> {
            let mut inner = self.lock();
            let (state, hub) = &mut *inner;
            let expiry = state.expire(now)?;
            hub.dispatch(expiry.revision, &expiry.events);
            Ok(expiry.expired)
        }
        fn request_progress(&self) {
            let mut inner = self.lock();
            let (state, hub) = &mut *inner;
            hub.progress(state.revision());
        }
    }

    fn queue(name: &str) -> Key {
        Key::queue(&name.parse::<QueueId>().unwrap())
    }

    fn typed() -> TypedStore<TestStore, AnyCodec> {
        TypedStore::new(TestStore::default(), AnyCodec::default())
    }

    fn ts(ms: u64) -> Timestamp {
        Timestamp::from_millis(ms)
    }

    #[test]
    fn typed_values_go_in_and_come_out_with_their_metadata() {
        let store = typed();
        let key = queue("a");
        assert_eq!(store.get_typed::<u32>(&key).unwrap(), None);
        let revision = store.put_typed(&key, &7u32, None).unwrap();
        assert_eq!(revision, Revision::new(1));
        let got = store.get_typed::<u32>(&key).unwrap().unwrap();
        assert_eq!(got.value, 7);
        assert_eq!(got.kv.key, key.to_bytes());
        assert_eq!(got.mod_revision(), revision);
        assert_eq!((got.kv.create_revision, got.kv.version), (revision, 1));
        assert_eq!(
            got.kv.value,
            AnyCodec::default().encode(&7u32, SCHEMA_V1).unwrap()
        );

        store.put_typed(&key, &8u32, None).unwrap();
        let got = store.get_typed::<u32>(&key).unwrap().unwrap();
        assert_eq!(
            (got.value, got.kv.version, got.kv.create_revision),
            (8, 2, revision)
        );
    }

    #[test]
    fn a_value_of_another_schema_or_type_is_refused() {
        let store = typed();
        let key = queue("a");
        store.put_typed(&key, &"text", None).unwrap();
        assert!(matches!(
            store.get_typed::<u32>(&key),
            Err(StoreError::Codec(_))
        ));
        let v2 = TypedStore::new(store.store(), AnyCodec::default()).with_schema(2);
        assert!(matches!(
            v2.get_typed::<String>(&key),
            Err(StoreError::Codec(text)) if text.starts_with("schema mismatch")
        ));
        assert_eq!(v2.schema(), 2);
    }

    #[test]
    fn cas_put_writes_only_over_what_was_expected() {
        let store = typed();
        let key = queue("a");
        // Create, expecting nothing there.
        let first = store.cas_put(&key, &1u32, None).unwrap();
        let CasOutcome::Committed { revision } = first else {
            panic!("{first:?}");
        };
        // Creating again conflicts, and says what is there.
        let CasOutcome::Conflict { current } = store.cas_put(&key, &2u32, None).unwrap() else {
            panic!("created twice");
        };
        assert_eq!(current.unwrap().mod_revision, revision);
        // Replace, expecting that write.
        let second = store.cas_put(&key, &3u32, Some(revision)).unwrap();
        assert!(matches!(second, CasOutcome::Committed { revision: r } if r == Revision::new(2)));
        // The old revision no longer matches.
        assert!(matches!(
            store.cas_put(&key, &4u32, Some(revision)).unwrap(),
            CasOutcome::Conflict { current: Some(kv) } if kv.mod_revision == Revision::new(2)
        ));
        // Expecting a revision of a key that does not exist conflicts.
        assert_eq!(
            store.cas_put(&queue("b"), &4u32, Some(revision)).unwrap(),
            CasOutcome::Conflict { current: None }
        );
        assert_eq!(store.get_typed::<u32>(&key).unwrap().unwrap().value, 3);
        assert_eq!(store.store().current_revision(), Revision::new(2));
    }

    #[test]
    fn delete_returns_what_was_there() {
        let store = typed();
        let key = queue("a");
        assert_eq!(store.delete(&key).unwrap(), None);
        store.put_typed(&key, &1u32, None).unwrap();
        let prev = store.delete(&key).unwrap().unwrap();
        assert_eq!(prev.mod_revision, Revision::new(1));
        assert_eq!(store.get_typed::<u32>(&key).unwrap(), None);
        assert_eq!(store.store().current_revision(), Revision::new(2));
    }

    #[test]
    fn range_typed_reads_every_page_at_one_revision() {
        let store = typed().with_page_size(3);
        for i in 0..10u32 {
            store
                .put_typed(&queue(&format!("q{i:02}")), &i, None)
                .unwrap();
        }
        // Other kinds are not included.
        store.put_typed(&Key::carry(), &99u32, None).unwrap();
        let all = store.range_typed::<u32>(KeyKind::Queue).unwrap();
        let values: Vec<u32> = all.iter().map(|(_, v)| v.value).collect();
        assert_eq!(values, (0..10).collect::<Vec<_>>());
        assert_eq!(all[4].0, queue("q04"));
        assert!(store
            .range_typed::<u32>(KeyKind::Tenant)
            .unwrap()
            .is_empty());

        // A page of exactly the remaining keys ends the read.
        let exact = typed().with_page_size(5);
        for i in 0..10u32 {
            exact.put_typed(&queue(&format!("q{i}")), &i, None).unwrap();
        }
        assert_eq!(exact.range_typed::<u32>(KeyKind::Queue).unwrap().len(), 10);
    }

    #[test]
    fn range_typed_refuses_keys_outside_the_schema_and_bad_values() {
        let store = typed();
        store
            .store()
            .txn(TxnRequest::when([]).then([Op::put(b"/v1/queue/Bad".to_vec(), b"x".to_vec())]))
            .unwrap();
        assert!(matches!(
            store.range_typed::<u32>(KeyKind::Queue),
            Err(StoreError::KeyInvalid(_))
        ));
        let store = typed();
        store
            .store()
            .txn(TxnRequest::when([]).then([Op::put(queue("a"), b"not an envelope".to_vec())]))
            .unwrap();
        assert!(matches!(
            store.range_typed::<u32>(KeyKind::Queue),
            Err(StoreError::Codec(_))
        ));
    }

    #[test]
    fn a_leased_value_goes_when_the_lease_expires() {
        let store = TypedStore::new(TestStore::default(), JsonCodec);
        let kv = store.store();
        let lease = kv
            .lease_grant(DurationMs::from_millis(1_000), ts(0))
            .unwrap();
        let key = Key::leader("scheduler").unwrap();
        store.put_typed(&key, &"node-a", Some(lease)).unwrap();
        let got = store.get_typed::<String>(&key).unwrap().unwrap();
        assert_eq!(got.kv.lease, Some(lease));
        assert_eq!(kv.expire_leases(ts(999)).unwrap(), []);
        assert_eq!(kv.lease_keepalive(lease, ts(500)).unwrap(), ts(1_500));
        assert_eq!(kv.expire_leases(ts(1_499)).unwrap(), []);
        assert_eq!(kv.expire_leases(ts(1_500)).unwrap(), [lease]);
        assert_eq!(store.get_typed::<String>(&key).unwrap(), None);
        assert!(matches!(
            store.put_typed(&key, &"node-b", Some(lease)),
            Err(StoreError::LeaseNotFound(id)) if id == lease
        ));
    }

    #[test]
    fn the_contract_holds_through_pointers() {
        let store = Arc::new(TestStore::default());
        let shared = TypedStore::new(Arc::clone(&store), AnyCodec::new(Format::Postcard));
        shared.put_typed(&queue("a"), &1u8, None).unwrap();
        let by_ref = TypedStore::new(&*store, AnyCodec::default());
        assert_eq!(
            by_ref.get_typed::<u8>(&queue("a")).unwrap().unwrap().value,
            1
        );
        let boxed: Box<dyn KvStore> = Box::new(TestStore::default());
        assert_eq!(boxed.current_revision(), Revision::ZERO);
        assert_eq!(store.compacted_revision(), Revision::ZERO);
    }

    #[tokio::test]
    async fn a_watch_replays_then_follows_and_resumes_after_falling_behind() {
        let store = TestStore::with_limits(StoreLimits::default(), 2);
        let put = |key: &str, value: &str| {
            store
                .txn(TxnRequest::when([]).then([Op::put(key.as_bytes(), value.as_bytes())]))
                .unwrap()
                .revision
        };
        put("/a/1", "x");
        put("/b/1", "x");
        put("/a/2", "x");

        // From revision 1: the two old changes under /a/, then live ones.
        let mut watch = store.watch(b"/a/", Revision::new(1)).unwrap();
        let first = watch.next().await.unwrap().unwrap();
        assert_eq!(
            (first.revision.get(), first.events[0].key()),
            (1, &b"/a/1"[..])
        );
        assert_eq!(watch.next().await.unwrap().unwrap().revision.get(), 3);
        let live = put("/a/3", "y");
        let response = watch.next().await.unwrap().unwrap();
        assert_eq!(response.revision, live);
        assert_eq!(response.events[0].kind, EventKind::Put);

        // A progress notification says how far the store has got.
        put("/b/2", "x");
        store.request_progress();
        let progress = watch.next().await.unwrap().unwrap();
        assert!(progress.progress);
        assert_eq!(progress.revision, store.current_revision());

        // Fall behind: a watch with no backlog has room for two, and
        // three come.
        let mut watch = store
            .watch(b"/a/", store.current_revision().checked_next().unwrap())
            .unwrap();
        let start = put("/a/4", "z");
        put("/a/5", "z");
        put("/a/6", "z");
        let mut seen = Vec::new();
        let resume = loop {
            match watch.next().await.unwrap() {
                Ok(response) => seen.push(response.revision),
                Err(StoreError::Compacted { requested, .. }) => break requested,
                Err(other) => panic!("{other}"),
            }
        };
        assert_eq!(seen, [start, Revision::new(start.get() + 1)]);
        assert!(watch.next().await.is_none());
        // Resuming from where it said misses nothing and repeats nothing.
        let mut again = store.watch(b"/a/", resume).unwrap();
        let next = again.next().await.unwrap().unwrap();
        assert_eq!(next.revision, resume);
        assert_eq!(next.events[0].key(), b"/a/6");
    }

    #[test]
    fn a_watch_cannot_start_where_history_is_gone() {
        let store = TestStore::default();
        for i in 0..5u8 {
            store
                .txn(TxnRequest::when([]).then([Op::put([b'k', i], [i])]))
                .unwrap();
        }
        store.compact(Revision::new(3)).unwrap();
        assert_eq!(store.compacted_revision(), Revision::new(3));
        for from in 0..=3 {
            assert_eq!(
                store.watch(b"", Revision::new(from)).map(|_| ()),
                Err(StoreError::Compacted {
                    requested: Revision::new(from),
                    compacted: Revision::new(3)
                })
            );
        }
        let mut watch = store.watch(b"", Revision::new(4)).unwrap();
        let revisions: Vec<u64> = std::iter::from_fn(|| watch.try_next())
            .map(|r| r.unwrap().revision.get())
            .collect();
        assert_eq!(revisions, [4, 5]);
        // Reading at the compacted revision still works.
        assert_eq!(
            store
                .get(&[b'k', 2], Some(Revision::new(3)))
                .unwrap()
                .unwrap()
                .value,
            [2]
        );
    }

    #[test]
    fn a_revoked_lease_reaches_watchers_as_one_response() {
        let store = TestStore::default();
        let lease = store
            .lease_grant(DurationMs::from_millis(10), ts(0))
            .unwrap();
        let mut watch = store.watch(b"/l/", Revision::new(1)).unwrap();
        store
            .txn(TxnRequest::when([]).then([
                Op::put_leased(b"/l/b", b"1", lease),
                Op::put_leased(b"/l/a", b"1", lease),
                Op::put(b"/l/c", b"1"),
            ]))
            .unwrap();
        store.lease_revoke(lease).unwrap();
        assert!(matches!(
            store.lease_revoke(lease),
            Err(StoreError::LeaseNotFound(_))
        ));
        let responses: Vec<WatchResponse> = std::iter::from_fn(|| watch.try_next())
            .map(Result::unwrap)
            .collect();
        assert_eq!(responses.len(), 2);
        let deletes: Vec<(&[u8], EventKind)> = responses[1]
            .events
            .iter()
            .map(|e| (e.key(), e.kind))
            .collect();
        assert_eq!(
            deletes,
            [
                (&b"/l/a"[..], EventKind::Delete),
                (&b"/l/b"[..], EventKind::Delete)
            ]
        );
        assert_eq!(responses[1].revision, Revision::new(2));
        assert!(store.get(b"/l/c", None).unwrap().is_some());
    }
}
