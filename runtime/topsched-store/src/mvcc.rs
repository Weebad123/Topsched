//! The versioned state behind every backend.
//!
//! [`MvccState`] is the whole store as a plain value: every key with
//! every version of it the store still remembers, and the leases. It
//! does no I/O, reads no clock and holds no lock; a backend wraps it in
//! one, persists what it changes and passes the events it returns to
//! its [`WatchHub`](crate::watch::WatchHub). The same calls in the same
//! order give the same state, the same answers and the same bytes.
//!
//! # Revisions and versions
//!
//! The store starts at revision zero, with nothing in it. A step that
//! changes something (a transaction that puts or deletes a key, a
//! revoked lease that held keys, an expiry that ends some) moves it to
//! the next revision, and every key it changes gets a [`Version`] at
//! that revision. A step that changes nothing, such as a transaction
//! that only reads or deletes keys that do not exist, leaves the
//! revision where it was.
//!
//! A key's versions form a chain in revision order. A delete adds a
//! *tombstone*, a version with no value. The key as it was at revision
//! `r` is the last version at or before `r`, unless that is a tombstone
//! or there is none.
//!
//! # Transactions
//!
//! [`apply_txn`](MvccState::apply_txn) judges the compares against the
//! store as it is, then runs the operations of the chosen branch in
//! order. A read in the branch sees the writes before it in the same
//! branch. Everything that could refuse the transaction (the
//! [limits](crate::StoreLimits), a put under a lease the store does not
//! hold) is checked before anything changes, so a refused transaction
//! changes nothing.
//!
//! Each change makes one [`WatchEvent`], in the order the operations
//! made them; a delete of a prefix makes one per key, in key order.
//! Each version remembers the position of its event, so that
//! [`history`](MvccState::history) gives back the very events, in the
//! very order, that the transaction returned.
//!
//! # Plans and records
//!
//! Every step that can change the store comes in two halves. A *plan*
//! ([`plan_txn`](MvccState::plan_txn), [`plan_expire`](MvccState::plan_expire)
//! and the like) reads the state and works out what the step would do,
//! as a [`TxnRecord`]: the events of the keys it changes and the
//! [`LeaseChange`]s it makes. It changes nothing.
//! [`apply_record`](MvccState::apply_record) then makes those changes.
//! The calls that do both at once, such as
//! [`apply_txn`](MvccState::apply_txn), are exactly a plan followed by
//! its application; there is one implementation of what a step means.
//!
//! A backend that must not show a change before it is durable plans,
//! writes the record down, and applies it only once that has succeeded.
//! After a restart it applies the records it wrote, in order, and
//! arrives at the same state, byte for byte. `apply_record` refuses a
//! record that does not follow from the state it is applied to, so a
//! record missing from the log, or one out of place, is found rather
//! than papered over.
//!
//! # Compaction
//!
//! [`compact(c)`](MvccState::compact) forgets how the store came to be
//! as it is at revision `c`, and keeps what it was. Afterwards, reads at
//! `c` and later give what they gave before; reads before `c` are
//! [`StoreError::Compacted`], and so is history from `c` or before,
//! since the events of revision `c` itself are gone.
//!
//! # Leases
//!
//! A lease has a time to live and an expiry. Granting one does not
//! change the revision; its IDs count up from 1 and are never reused.
//! A put under a lease attaches the key to it and detaches it from any
//! other; a put under no lease, or a delete, detaches it. Ending a
//! lease (by [`lease_revoke`](MvccState::lease_revoke), or by
//! [`expire`](MvccState::expire) once `now` reaches its expiry) deletes
//! every key attached to it, at one revision.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use topsched_model::ids::{DurationMs, Timestamp};

use crate::codec::{Codec, PostcardCodec, SCHEMA_V1};
use crate::keys::prefix_end;
use crate::traits::RangePage;
use crate::txn::{check_key, check_key_len, Op, OpResult, TxnRequest, TxnResponse};
use crate::watch::{EventKind, WatchEvent};
use crate::{show_key, KeyValue, LeaseId, Result, Revision, StoreError, StoreLimits};

/// One version of a key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Version {
    /// The revision that wrote it.
    pub revision: Revision,
    /// The value; `None` for a tombstone, which marks a delete.
    #[serde(with = "bytes::opt_arc")]
    pub value: Option<Arc<[u8]>>,
    /// The revision the key was created at. Zero for a tombstone.
    pub create_revision: Revision,
    /// How many times the key has been written since it was created,
    /// from 1. Zero for a tombstone.
    pub version: u64,
    /// The lease the key is held under. `None` for a tombstone.
    pub lease: Option<LeaseId>,
    /// The position of this version's event among all the events of its
    /// revision.
    pub seq: u64,
}

impl Version {
    /// Whether this version marks a delete.
    #[must_use]
    pub fn is_tombstone(&self) -> bool {
        self.value.is_none()
    }

    /// The version as a [`KeyValue`] of `key`. A tombstone gives the
    /// shape of a deleted key: an empty value, `mod_revision` the
    /// revision of the delete, and the rest zero.
    #[must_use]
    pub fn kv(&self, key: &[u8]) -> KeyValue {
        KeyValue {
            key: key.to_vec(),
            value: self
                .value
                .as_deref()
                .map(<[u8]>::to_vec)
                .unwrap_or_default(),
            create_revision: self.create_revision,
            mod_revision: self.revision,
            version: self.version,
            lease: self.lease,
        }
    }

    /// The event that wrote this version of `key`, over `prev`, the
    /// version before it.
    fn event(&self, key: &[u8], prev: Option<&Self>) -> WatchEvent {
        WatchEvent {
            kind: if self.is_tombstone() {
                EventKind::Delete
            } else {
                EventKind::Put
            },
            kv: self.kv(key),
            prev: prev.and_then(live).map(|prev| prev.kv(key)),
        }
    }
}

/// A lease and the keys attached to it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lease {
    /// How long the lease lasts after it is granted or kept alive.
    pub ttl: DurationMs,
    /// When it expires unless kept alive.
    pub expires_at: Timestamp,
    /// The keys deleted when it ends.
    #[serde(with = "bytes::set")]
    pub keys: BTreeSet<Vec<u8>>,
}

/// What [`MvccState::expire`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseExpiry {
    /// The leases that ended, in ID order.
    pub expired: Vec<LeaseId>,
    /// The store's revision afterwards: a new one if the leases held
    /// keys.
    pub revision: Revision,
    /// The deletes of their keys, lease by lease in ID order and each
    /// lease's keys in key order.
    pub events: Vec<WatchEvent>,
}

/// One change to a lease, as a step makes it and a backend logs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LeaseChange {
    /// A lease was granted.
    Granted {
        /// The lease. Always the next ID the store had to give.
        id: LeaseId,
        /// How long it lasts after it is granted or kept alive.
        ttl: DurationMs,
        /// When it expires unless kept alive.
        expires_at: Timestamp,
    },
    /// A lease was kept alive.
    KeptAlive {
        /// The lease.
        id: LeaseId,
        /// Its new expiry.
        expires_at: Timestamp,
    },
    /// A lease ended: it was revoked or it expired. The deletes of the
    /// keys it held are among the events of the same record.
    Ended {
        /// The lease.
        id: LeaseId,
    },
}

/// What one step does to the store: the outcome of a plan, the input of
/// [`MvccState::apply_record`], and what a persistent backend writes to
/// its log. See the [module documentation](self#plans-and-records).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TxnRecord {
    /// The store's revision once the record is applied: the next one if
    /// the record has events, the one it found if it has none.
    pub revision: Revision,
    /// The changes to keys, in the order the step made them. No key
    /// appears twice.
    pub events: Vec<WatchEvent>,
    /// The changes to leases, in the order the step made them.
    pub lease_changes: Vec<LeaseChange>,
}

impl TxnRecord {
    /// Whether the record changes nothing at all, so that there is
    /// nothing to write down or to apply.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty() && self.lease_changes.is_empty()
    }

    /// Whether applying the record moves the store to a new revision:
    /// whether it has events.
    #[must_use]
    pub fn advances(&self) -> bool {
        !self.events.is_empty()
    }

    /// The leases the record ends, in the order it ends them.
    pub fn ended(&self) -> impl Iterator<Item = LeaseId> + '_ {
        self.lease_changes.iter().filter_map(|change| match change {
            LeaseChange::Ended { id } => Some(*id),
            LeaseChange::Granted { .. } | LeaseChange::KeptAlive { .. } => None,
        })
    }
}

/// The versioned state of the store. See the
/// [module documentation](self).
///
/// Serializes with everything in it, and deserializes only into a state
/// that passes [`check`](Self::check).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Unchecked")]
pub struct MvccState {
    revision: Revision,
    compacted: Revision,
    #[serde(with = "bytes::chains")]
    keys: BTreeMap<Vec<u8>, Vec<Version>>,
    leases: BTreeMap<LeaseId, Lease>,
    next_lease: u64,
    limits: StoreLimits,
}

/// [`MvccState`] as read, before it is checked. The fields are those of
/// [`MvccState`], in the same order.
#[derive(Deserialize)]
struct Unchecked {
    revision: Revision,
    compacted: Revision,
    #[serde(with = "bytes::chains")]
    keys: BTreeMap<Vec<u8>, Vec<Version>>,
    leases: BTreeMap<LeaseId, Lease>,
    next_lease: u64,
    limits: StoreLimits,
}

impl TryFrom<Unchecked> for MvccState {
    type Error = StoreError;

    fn try_from(state: Unchecked) -> Result<Self> {
        let state = Self {
            revision: state.revision,
            compacted: state.compacted,
            keys: state.keys,
            leases: state.leases,
            next_lease: state.next_lease,
            limits: state.limits,
        };
        let problems = state.check();
        match problems.first() {
            None => Ok(state),
            Some(first) => Err(StoreError::Codec(format!(
                "inconsistent store state, {} problem(s), first: {first}",
                problems.len()
            ))),
        }
    }
}

impl Default for MvccState {
    fn default() -> Self {
        Self {
            revision: Revision::ZERO,
            compacted: Revision::ZERO,
            keys: BTreeMap::new(),
            leases: BTreeMap::new(),
            next_lease: 1,
            limits: StoreLimits::default(),
        }
    }
}

/// The version that is `chain`'s state at revision `at`.
fn version_at(chain: &[Version], at: Revision) -> Option<&Version> {
    let after = chain.partition_point(|version| version.revision <= at);
    after.checked_sub(1).map(|index| &chain[index])
}

/// `version`, unless it is a tombstone.
fn live(version: &Version) -> Option<&Version> {
    (!version.is_tombstone()).then_some(version)
}

/// The key's value now, if it exists.
fn latest_live(chain: &[Version]) -> Option<&Version> {
    chain.last().and_then(live)
}

/// The start and end of a range of keys.
type KeyBounds = (Bound<Vec<u8>>, Bound<Vec<u8>>);

/// Bounds of the keys under `prefix`, and after `after` if given; `None`
/// if there can be none.
fn key_bounds(prefix: &[u8], after: Option<&[u8]>) -> Option<KeyBounds> {
    let start = match after {
        Some(after) if after >= prefix => Bound::Excluded(after.to_vec()),
        _ => Bound::Included(prefix.to_vec()),
    };
    let end = prefix_end(prefix);
    let end = if end.is_empty() {
        Bound::Unbounded
    } else {
        Bound::Excluded(end)
    };
    // A map range from above its end, or from and to one excluded key,
    // panics. Neither has a key in it anyway.
    if let (Bound::Included(start) | Bound::Excluded(start), Bound::Excluded(end)) = (&start, &end)
    {
        if start >= end {
            return None;
        }
    }
    Some((start, end))
}

/// The bounds as a map range wants them.
fn as_range(bounds: &KeyBounds) -> (Bound<&[u8]>, Bound<&[u8]>) {
    (
        bounds.0.as_ref().map(Vec::as_slice),
        bounds.1.as_ref().map(Vec::as_slice),
    )
}

/// Whether `version`, a live version of some key, is that key as `kv`
/// describes it.
fn same(version: &Version, kv: &KeyValue) -> bool {
    version.value.as_deref() == Some(kv.value.as_slice())
        && version.create_revision == kv.create_revision
        && version.revision == kv.mod_revision
        && version.version == kv.version
        && version.lease == kv.lease
}

/// A transaction being planned: the state it reads, and what it has
/// decided to change so far.
struct Plan<'a> {
    state: &'a MvccState,
    /// The revision the changes will carry.
    next: Revision,
    events: Vec<WatchEvent>,
    /// The keys changed so far, with the position of the event that
    /// changed each. Kept only when a read follows a write, which is the
    /// one thing that needs it.
    written: BTreeMap<&'a [u8], usize>,
    track: bool,
}

impl<'a> Plan<'a> {
    fn record(&mut self, key: &'a [u8], event: WatchEvent) {
        if self.track {
            self.written.insert(key, self.events.len());
        }
        self.events.push(event);
    }

    /// The key as the transaction has left it so far.
    fn read(&self, key: &[u8]) -> Option<KeyValue> {
        match self.written.get(key) {
            Some(&index) => {
                let event = &self.events[index];
                (event.kind == EventKind::Put).then(|| event.kv.clone())
            }
            None => self.state.current(key),
        }
    }

    /// The first `limit` keys under `prefix`, as the transaction has
    /// left them so far.
    fn range(&self, prefix: &[u8], limit: u32) -> Vec<KeyValue> {
        if self.written.is_empty() {
            return self.state.scan(prefix, None, limit, |chain| chain.last()).0;
        }
        let Some(bounds) = key_bounds(prefix, None) else {
            return Vec::new();
        };
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        // The keys of the state and the keys the transaction changed,
        // both in key order, merged; a changed key hides the state's.
        let mut stored = self
            .state
            .keys
            .range::<[u8], _>(as_range(&bounds))
            .filter_map(|(key, chain)| latest_live(chain).map(|version| (key.as_slice(), version)))
            .peekable();
        let mut changed = self.written.range::<[u8], _>(as_range(&bounds)).peekable();
        let mut found = Vec::new();
        while found.len() < limit {
            let take_stored = match (stored.peek(), changed.peek()) {
                (None, None) => break,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (Some((stored_key, _)), Some((changed_key, _))) => {
                    match (*stored_key).cmp(**changed_key) {
                        core::cmp::Ordering::Less => true,
                        core::cmp::Ordering::Greater => false,
                        core::cmp::Ordering::Equal => {
                            stored.next();
                            false
                        }
                    }
                }
            };
            if take_stored {
                if let Some((key, version)) = stored.next() {
                    found.push(version.kv(key));
                }
            } else if let Some((_, &index)) = changed.next() {
                let event = &self.events[index];
                if event.kind == EventKind::Put {
                    found.push(event.kv.clone());
                }
            }
        }
        found
    }

    /// Plans one operation. A branch writes no key twice, which
    /// validation has seen to, so what a write replaces is what the
    /// state holds.
    fn op(&mut self, op: &'a Op) -> OpResult {
        let state = self.state;
        match op {
            Op::Put {
                key,
                value,
                lease,
                prev_kv,
            } => {
                let prev = state.current(key);
                let (create_revision, version) = match &prev {
                    Some(prev) => (prev.create_revision, prev.version.saturating_add(1)),
                    None => (self.next, 1),
                };
                let kv = KeyValue {
                    key: key.clone(),
                    value: value.clone(),
                    create_revision,
                    mod_revision: self.next,
                    version,
                    lease: *lease,
                };
                let returned = if *prev_kv { prev.clone() } else { None };
                self.record(
                    key,
                    WatchEvent {
                        kind: EventKind::Put,
                        kv,
                        prev,
                    },
                );
                OpResult::Put { prev: returned }
            }
            Op::Delete { key, prev_kv } => {
                let mut prevs = Vec::new();
                let mut deleted = 0;
                if let Some(prev) = state.current(key) {
                    deleted = 1;
                    if *prev_kv {
                        prevs.push(prev.clone());
                    }
                    self.record(key, WatchEvent::deleted(prev, self.next));
                }
                OpResult::Delete { deleted, prevs }
            }
            Op::DeletePrefix { prefix, prev_kv } => {
                let mut prevs = Vec::new();
                let mut deleted = 0;
                if let Some(bounds) = key_bounds(prefix, None) {
                    for (key, chain) in state.keys.range::<[u8], _>(as_range(&bounds)) {
                        let Some(version) = latest_live(chain) else {
                            continue;
                        };
                        let prev = version.kv(key);
                        deleted += 1;
                        if *prev_kv {
                            prevs.push(prev.clone());
                        }
                        self.record(key, WatchEvent::deleted(prev, self.next));
                    }
                }
                OpResult::Delete { deleted, prevs }
            }
            Op::Get { key } => OpResult::Get(self.read(key)),
            Op::Range { prefix, limit } => OpResult::Range(self.range(prefix, *limit)),
        }
    }
}

impl MvccState {
    /// An empty store at revision zero that accepts what `limits` allow.
    ///
    /// # Errors
    ///
    /// Whatever [`StoreLimits::validate`] gives.
    pub fn new(limits: StoreLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            limits,
            ..Self::default()
        })
    }

    /// The store's revision: that of the last change.
    #[must_use]
    pub fn revision(&self) -> Revision {
        self.revision
    }

    /// The revision the store is compacted to; zero if never.
    #[must_use]
    pub fn compacted(&self) -> Revision {
        self.compacted
    }

    /// The limits the store accepts.
    #[must_use]
    pub fn limits(&self) -> &StoreLimits {
        &self.limits
    }

    /// Changes the limits the store accepts from now on. What it
    /// already holds stays, whether or not the new limits would have
    /// let it in.
    ///
    /// # Errors
    ///
    /// Whatever [`StoreLimits::validate`] gives; the limits are then as
    /// they were.
    pub fn set_limits(&mut self, limits: StoreLimits) -> Result<()> {
        limits.validate()?;
        self.limits = limits;
        Ok(())
    }

    /// The versions of `key` the store remembers, oldest first.
    #[must_use]
    pub fn versions(&self, key: &[u8]) -> Option<&[Version]> {
        self.keys.get(key).map(Vec::as_slice)
    }

    /// How many keys have versions, deleted ones included until
    /// compaction drops them.
    #[must_use]
    pub fn key_count(&self) -> usize {
        self.keys.len()
    }

    /// How many versions the store remembers.
    #[must_use]
    pub fn version_count(&self) -> usize {
        self.keys.values().map(Vec::len).sum()
    }

    /// The lease `id`, if the store holds it.
    #[must_use]
    pub fn lease(&self, id: LeaseId) -> Option<&Lease> {
        self.leases.get(&id)
    }

    /// Every lease the store holds, by ID.
    #[must_use]
    pub fn leases(&self) -> &BTreeMap<LeaseId, Lease> {
        &self.leases
    }

    /// The ID the next lease will get.
    #[must_use]
    pub fn next_lease(&self) -> LeaseId {
        LeaseId::new(self.next_lease)
    }

    // -----------------------------------------------------------------
    // Reads
    // -----------------------------------------------------------------

    /// The revision a read at `at` reads at, if the store can read there.
    fn read_revision(&self, at: Option<Revision>) -> Result<Revision> {
        let at = at.unwrap_or(self.revision);
        if at > self.revision {
            return Err(StoreError::FutureRevision {
                requested: at,
                current: self.revision,
            });
        }
        if at < self.compacted {
            return Err(StoreError::Compacted {
                requested: at,
                compacted: self.compacted,
            });
        }
        Ok(at)
    }

    fn check_limit(&self, what: &str, limit: u32) -> Result<()> {
        if limit == 0 || limit > self.limits.max_range_limit {
            return Err(StoreError::InvalidArgument(format!(
                "{what}: the limit must be from 1 to {}, got {limit}",
                self.limits.max_range_limit
            )));
        }
        Ok(())
    }

    /// `key` as it was at `at`, or as it is if `at` is `None`.
    ///
    /// # Errors
    ///
    /// [`StoreError::KeyInvalid`] for an empty or too long key;
    /// [`StoreError::FutureRevision`] for a revision after the store's,
    /// and [`StoreError::Compacted`] for one before the compacted
    /// revision.
    pub fn get_at(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>> {
        check_key("get", key, &self.limits)?;
        let at = self.read_revision(at)?;
        Ok(self
            .keys
            .get(key)
            .and_then(|chain| version_at(chain, at))
            .and_then(live)
            .map(|version| version.kv(key)))
    }

    /// Up to `limit` keys under `prefix`, after `after_key` if given, in
    /// key order, as they were at `at`, or as they are.
    ///
    /// # Errors
    ///
    /// As [`get_at`](Self::get_at), with [`StoreError::KeyInvalid`] for
    /// a prefix or an `after_key` that is too long; and
    /// [`StoreError::InvalidArgument`] for a limit of zero or above
    /// [`StoreLimits::max_range_limit`].
    pub fn range_at(
        &self,
        prefix: &[u8],
        at: Option<Revision>,
        after_key: Option<&[u8]>,
        limit: u32,
    ) -> Result<RangePage> {
        check_key_len("range", "prefix", prefix, &self.limits)?;
        if let Some(after) = after_key {
            check_key_len("range", "key to read after", after, &self.limits)?;
        }
        self.check_limit("range", limit)?;
        let at = self.read_revision(at)?;
        let (kvs, more) = self.scan(prefix, after_key, limit, |chain| version_at(chain, at));
        Ok(RangePage {
            kvs,
            more,
            revision: at,
        })
    }

    /// The first `limit` keys under `prefix` and after `after` whose
    /// version `pick` chooses is not a tombstone, and whether there are
    /// more.
    fn scan<'a>(
        &'a self,
        prefix: &[u8],
        after: Option<&[u8]>,
        limit: u32,
        pick: impl Fn(&'a [Version]) -> Option<&'a Version>,
    ) -> (Vec<KeyValue>, bool) {
        let Some(bounds) = key_bounds(prefix, after) else {
            return (Vec::new(), false);
        };
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut found = self
            .keys
            .range::<[u8], _>(as_range(&bounds))
            .filter_map(|(key, chain)| pick(chain).and_then(live).map(|version| (key, version)));
        let kvs = found
            .by_ref()
            .take(limit)
            .map(|(key, version)| version.kv(key))
            .collect();
        (kvs, found.next().is_some())
    }

    /// The key as it is now, if it exists.
    fn current(&self, key: &[u8]) -> Option<KeyValue> {
        self.keys
            .get(key)
            .and_then(|chain| latest_live(chain))
            .map(|version| version.kv(key))
    }

    // -----------------------------------------------------------------
    // Transactions
    // -----------------------------------------------------------------

    /// The revision a step that changes something would take the store
    /// to.
    fn next_revision(&self) -> Result<Revision> {
        self.revision
            .checked_next()
            .ok_or_else(|| StoreError::Backend("the revision counter is exhausted".into()))
    }

    /// Works out what a transaction would do, without doing it. See the
    /// [module documentation](self#transactions).
    ///
    /// Returns the response the transaction gets and the record of its
    /// changes. If it changes anything, the record's events carry the
    /// response's revision, which is the one after the store's;
    /// otherwise the record is empty and the revision is the store's.
    ///
    /// # Errors
    ///
    /// Whatever [`TxnRequest::validate`] gives against the store's
    /// limits, and [`StoreError::LeaseNotFound`] for a put, in the
    /// branch taken, under a lease the store does not hold.
    pub fn plan_txn(&self, req: &TxnRequest) -> Result<(TxnResponse, TxnRecord)> {
        req.validate(&self.limits)?;
        let succeeded = req
            .compares
            .iter()
            .all(|compare| compare.holds(self.current(&compare.key).as_ref()));
        let ops = if succeeded {
            &req.success
        } else {
            &req.failure
        };
        for op in ops {
            if let Op::Put {
                lease: Some(id), ..
            } = op
            {
                if !self.leases.contains_key(id) {
                    return Err(StoreError::LeaseNotFound(*id));
                }
            }
        }
        let first_write = ops.iter().position(Op::is_write);
        let next = if first_write.is_some() {
            self.next_revision()?
        } else {
            self.revision
        };
        let mut plan = Plan {
            state: self,
            next,
            events: Vec::new(),
            written: BTreeMap::new(),
            track: first_write.is_some_and(|at| ops[at..].iter().any(|op| !op.is_write())),
        };
        let results = ops.iter().map(|op| plan.op(op)).collect();
        let events = plan.events;
        let revision = if events.is_empty() {
            self.revision
        } else {
            next
        };
        let response = TxnResponse {
            succeeded,
            revision,
            results,
        };
        let record = TxnRecord {
            revision,
            events,
            lease_changes: Vec::new(),
        };
        Ok((response, record))
    }

    /// Runs a transaction: [`plan_txn`](Self::plan_txn) and the
    /// application of its record.
    ///
    /// Returns the response and the events of what changed, in the
    /// order the operations changed it. If anything changed, it all
    /// carries the response's revision, which is the one after the
    /// store's; otherwise there are no events and the revision is the
    /// store's.
    ///
    /// # Errors
    ///
    /// As [`plan_txn`](Self::plan_txn). A refused transaction changes
    /// nothing.
    pub fn apply_txn(&mut self, req: &TxnRequest) -> Result<(TxnResponse, Vec<WatchEvent>)> {
        let (response, record) = self.plan_txn(req)?;
        self.apply(&record);
        Ok((response, record.events))
    }

    // -----------------------------------------------------------------
    // Records
    // -----------------------------------------------------------------

    /// Applies a record that is known to follow from this state: one a
    /// plan on this very state has just made, or one
    /// [`check_record`](Self::check_record) has passed.
    fn apply(&mut self, record: &TxnRecord) {
        for change in &record.lease_changes {
            match *change {
                LeaseChange::Granted {
                    id,
                    ttl,
                    expires_at,
                } => {
                    self.leases.insert(
                        id,
                        Lease {
                            ttl,
                            expires_at,
                            keys: BTreeSet::new(),
                        },
                    );
                    self.next_lease = self.next_lease.max(id.get().saturating_add(1));
                }
                LeaseChange::KeptAlive { id, expires_at } => {
                    if let Some(lease) = self.leases.get_mut(&id) {
                        lease.expires_at = expires_at;
                    }
                }
                // After the events, which take the lease's keys from it.
                LeaseChange::Ended { .. } => {}
            }
        }
        for (seq, event) in (0u64..).zip(&record.events) {
            let key = event.key();
            if !self.keys.contains_key(key) {
                self.keys.insert(key.to_vec(), Vec::new());
            }
            let Some(chain) = self.keys.get_mut(key) else {
                continue;
            };
            let (value, lease) = match event.kind {
                EventKind::Put => (Some(Arc::from(event.kv.value.as_slice())), event.kv.lease),
                EventKind::Delete => (None, None),
            };
            let old_lease = latest_live(chain).and_then(|version| version.lease);
            if old_lease != lease {
                if let Some(old) = old_lease.and_then(|id| self.leases.get_mut(&id)) {
                    old.keys.remove(key);
                }
                if let Some(new) = lease.and_then(|id| self.leases.get_mut(&id)) {
                    new.keys.insert(key.to_vec());
                }
            }
            chain.push(Version {
                revision: record.revision,
                value,
                create_revision: event.kv.create_revision,
                version: event.kv.version,
                lease,
                seq,
            });
        }
        if record.advances() {
            self.revision = record.revision;
        }
        for id in record.ended() {
            self.leases.remove(&id);
        }
    }

    /// Checks that `record` follows from this state: that it is what
    /// some step on exactly this state would have recorded, as far as a
    /// record can show.
    ///
    /// * Its revision is the next one if it has events, and the
    ///   store's if it has none.
    /// * No key has two events. Each event's `prev` is the key as the
    ///   store holds it; a put continues the key's version count or
    ///   starts it anew, at the record's revision and under a lease the
    ///   store holds; a delete is of a key that exists.
    /// * A granted lease has the next ID; a lease kept alive or ended
    ///   is held; a lease that ends holds no key the events leave
    ///   alone.
    ///
    /// # Errors
    ///
    /// [`StoreError::Backend`] saying what does not follow.
    pub fn check_record(&self, record: &TxnRecord) -> Result<()> {
        let refuse = |why: String| {
            Err(StoreError::Backend(format!(
                "a record of revision {} does not follow the state at revision {}: {why}",
                record.revision, self.revision
            )))
        };
        let expected = if record.advances() {
            self.revision.checked_next()
        } else {
            Some(self.revision)
        };
        if expected != Some(record.revision) {
            return refuse(match expected {
                Some(expected) => format!("its revision should be {expected}"),
                None => "the revision counter is exhausted".to_owned(),
            });
        }

        let mut granted = BTreeSet::new();
        let mut ended = BTreeSet::new();
        let mut next_lease = self.next_lease;
        for change in &record.lease_changes {
            match *change {
                LeaseChange::Granted { id, ttl, .. } => {
                    if id.get() != next_lease || ttl == DurationMs::ZERO {
                        return refuse(format!(
                            "it grants lease {id} where lease {next_lease} is next, or with no ttl"
                        ));
                    }
                    next_lease = match next_lease.checked_add(1) {
                        Some(next) => next,
                        None => return refuse("lease IDs are exhausted".to_owned()),
                    };
                    granted.insert(id);
                }
                LeaseChange::KeptAlive { id, .. } => {
                    let held = self.leases.contains_key(&id) || granted.contains(&id);
                    if !held || ended.contains(&id) {
                        return refuse(format!("it keeps alive lease {id}, which is not held"));
                    }
                }
                LeaseChange::Ended { id } => {
                    if !self.leases.contains_key(&id) || !ended.insert(id) {
                        return refuse(format!("it ends lease {id}, which is not held"));
                    }
                }
            }
        }

        let mut touched: BTreeSet<&[u8]> = BTreeSet::new();
        for event in &record.events {
            let key = event.key();
            let name = show_key(key);
            if key.is_empty() || !touched.insert(key) {
                return refuse(format!("the key {name} is empty or changed twice"));
            }
            let current = self.keys.get(key).and_then(|chain| latest_live(chain));
            let prev_matches = match (&event.prev, current) {
                (None, None) => true,
                (Some(prev), Some(version)) => prev.key == key && same(version, prev),
                _ => false,
            };
            if !prev_matches {
                return refuse(format!(
                    "{name} is not as the record found it: the record is out of place, or one                      before it is missing"
                ));
            }
            let kv = &event.kv;
            let well_formed = match event.kind {
                EventKind::Put => {
                    let (create_revision, version) = match current {
                        Some(version) => {
                            (version.create_revision, version.version.saturating_add(1))
                        }
                        None => (record.revision, 1),
                    };
                    let lease_held = kv.lease.is_none_or(|id| {
                        (self.leases.contains_key(&id) || granted.contains(&id))
                            && !ended.contains(&id)
                    });
                    kv.mod_revision == record.revision
                        && kv.create_revision == create_revision
                        && kv.version == version
                        && lease_held
                }
                EventKind::Delete => {
                    current.is_some()
                        && kv.value.is_empty()
                        && kv.mod_revision == record.revision
                        && kv.create_revision == Revision::ZERO
                        && kv.version == 0
                        && kv.lease.is_none()
                }
            };
            if !well_formed {
                return refuse(format!("the change to {name} is malformed"));
            }
        }
        for id in &ended {
            let left = self.leases.get(id).and_then(|lease| {
                lease
                    .keys
                    .iter()
                    .find(|key| !touched.contains(key.as_slice()))
            });
            if let Some(key) = left {
                return refuse(format!(
                    "it ends lease {id} and leaves its key {} alone",
                    show_key(key)
                ));
            }
        }
        Ok(())
    }

    /// Applies a record, having checked that it follows from this
    /// state. All of it or none.
    ///
    /// # Errors
    ///
    /// As [`check_record`](Self::check_record); the state is then as it
    /// was.
    pub fn apply_record(&mut self, record: &TxnRecord) -> Result<()> {
        self.check_record(record)?;
        self.apply(record);
        Ok(())
    }

    // -----------------------------------------------------------------
    // History and compaction
    // -----------------------------------------------------------------

    /// Every change from `from_revision` on, a revision at a time, in
    /// revision order; each revision's events in the order they were
    /// made. Exactly what the steps that made them returned.
    ///
    /// # Errors
    ///
    /// [`StoreError::Compacted`] if the store has been compacted and
    /// `from_revision` is at or below the compacted revision.
    pub fn history(&self, from_revision: Revision) -> Result<Vec<(Revision, Vec<WatchEvent>)>> {
        self.history_under(b"", from_revision)
    }

    /// As [`history`](Self::history), with only the events of keys under
    /// `prefix`. Revisions with none are left out.
    ///
    /// # Errors
    ///
    /// As [`history`](Self::history), and [`StoreError::KeyInvalid`]
    /// for a prefix that is too long.
    pub fn history_under(
        &self,
        prefix: &[u8],
        from_revision: Revision,
    ) -> Result<Vec<(Revision, Vec<WatchEvent>)>> {
        check_key_len("history", "prefix", prefix, &self.limits)?;
        if self.compacted > Revision::ZERO && from_revision <= self.compacted {
            return Err(StoreError::Compacted {
                requested: from_revision,
                compacted: self.compacted,
            });
        }
        if from_revision > self.revision {
            return Ok(Vec::new());
        }
        let mut by_revision: BTreeMap<Revision, Vec<(u64, WatchEvent)>> = BTreeMap::new();
        if let Some(bounds) = key_bounds(prefix, None) {
            for (key, chain) in self.keys.range::<[u8], _>(as_range(&bounds)) {
                let start = chain.partition_point(|version| version.revision < from_revision);
                for index in start..chain.len() {
                    let version = &chain[index];
                    let prev = index.checked_sub(1).map(|before| &chain[before]);
                    by_revision
                        .entry(version.revision)
                        .or_default()
                        .push((version.seq, version.event(key, prev)));
                }
            }
        }
        Ok(by_revision
            .into_iter()
            .map(|(revision, mut events)| {
                events.sort_unstable_by_key(|(seq, _)| *seq);
                (
                    revision,
                    events.into_iter().map(|(_, event)| event).collect(),
                )
            })
            .collect())
    }

    /// Forgets the history before `revision`, keeping the state at it.
    /// See the [module documentation](self#compaction).
    ///
    /// Of each key, the versions before its last at or before
    /// `revision` are dropped, and that one too if it is a tombstone; a
    /// key left with no version is dropped. Compacting to the revision
    /// the store is already compacted to does nothing.
    ///
    /// # Errors
    ///
    /// [`StoreError::FutureRevision`] for a revision after the store's,
    /// and [`StoreError::Compacted`] for one before the revision the
    /// store is compacted to.
    pub fn compact(&mut self, revision: Revision) -> Result<()> {
        if revision > self.revision {
            return Err(StoreError::FutureRevision {
                requested: revision,
                current: self.revision,
            });
        }
        if revision < self.compacted {
            return Err(StoreError::Compacted {
                requested: revision,
                compacted: self.compacted,
            });
        }
        self.keys.retain(|_, chain| {
            let kept = chain.partition_point(|version| version.revision <= revision);
            chain.drain(..kept.saturating_sub(1));
            if chain
                .first()
                .is_some_and(|first| first.is_tombstone() && first.revision <= revision)
            {
                chain.remove(0);
            }
            !chain.is_empty()
        });
        self.compacted = revision;
        Ok(())
    }

    // -----------------------------------------------------------------
    // Leases
    // -----------------------------------------------------------------

    /// Works out the grant of a lease of `ttl`, expiring at `now + ttl`:
    /// its ID and the record that grants it.
    ///
    /// # Errors
    ///
    /// [`StoreError::InvalidArgument`] for a `ttl` of zero or an expiry
    /// past the end of time; [`StoreError::Backend`] once lease IDs run
    /// out.
    pub fn plan_lease_grant(
        &self,
        ttl: DurationMs,
        now: Timestamp,
    ) -> Result<(LeaseId, TxnRecord)> {
        if ttl == DurationMs::ZERO {
            return Err(StoreError::InvalidArgument(
                "a lease's ttl must be above zero".into(),
            ));
        }
        let expires_at = now.checked_add(ttl).ok_or_else(|| {
            StoreError::InvalidArgument(format!(
                "a lease of {} ms granted at {} ms would expire past the end of time",
                ttl.as_millis(),
                now.as_millis()
            ))
        })?;
        if self.next_lease == u64::MAX {
            return Err(StoreError::Backend("lease IDs are exhausted".into()));
        }
        let id = LeaseId::new(self.next_lease);
        let change = LeaseChange::Granted {
            id,
            ttl,
            expires_at,
        };
        Ok((id, self.lease_record(vec![change])))
    }

    /// Grants a lease of `ttl`, expiring at `now + ttl`. Does not change
    /// the revision.
    ///
    /// # Errors
    ///
    /// As [`plan_lease_grant`](Self::plan_lease_grant).
    pub fn lease_grant(&mut self, ttl: DurationMs, now: Timestamp) -> Result<LeaseId> {
        let (id, record) = self.plan_lease_grant(ttl, now)?;
        self.apply(&record);
        Ok(id)
    }

    /// Works out keeping lease `id` alive as of `now`: its new expiry,
    /// `now + ttl`, and the record that sets it.
    ///
    /// # Errors
    ///
    /// [`StoreError::LeaseNotFound`] if the store does not hold the
    /// lease, or its expiry is at or before `now`: a lease that has run
    /// out is not revived, whether or not it has been expired yet.
    /// [`StoreError::InvalidArgument`] if the new expiry is past the end
    /// of time.
    pub fn plan_lease_keepalive(
        &self,
        id: LeaseId,
        now: Timestamp,
    ) -> Result<(Timestamp, TxnRecord)> {
        let lease = self
            .leases
            .get(&id)
            .filter(|lease| lease.expires_at > now)
            .ok_or(StoreError::LeaseNotFound(id))?;
        let expires_at = now.checked_add(lease.ttl).ok_or_else(|| {
            StoreError::InvalidArgument(format!("lease {id} would expire past the end of time"))
        })?;
        let change = LeaseChange::KeptAlive { id, expires_at };
        Ok((expires_at, self.lease_record(vec![change])))
    }

    /// Keeps lease `id` alive: it now expires at `now + ttl`. Returns the
    /// new expiry.
    ///
    /// # Errors
    ///
    /// As [`plan_lease_keepalive`](Self::plan_lease_keepalive).
    pub fn lease_keepalive(&mut self, id: LeaseId, now: Timestamp) -> Result<Timestamp> {
        let (expires_at, record) = self.plan_lease_keepalive(id, now)?;
        self.apply(&record);
        Ok(expires_at)
    }

    /// Works out the end of lease `id`: the record that deletes its
    /// keys, in key order, at one revision, and ends it.
    ///
    /// # Errors
    ///
    /// [`StoreError::LeaseNotFound`] if the store does not hold it.
    pub fn plan_lease_revoke(&self, id: LeaseId) -> Result<TxnRecord> {
        if !self.leases.contains_key(&id) {
            return Err(StoreError::LeaseNotFound(id));
        }
        self.plan_end(&[id])
    }

    /// Ends lease `id` and deletes its keys, at one revision. Returns the
    /// store's revision afterwards (a new one if the lease held keys)
    /// and the deletes, in key order.
    ///
    /// # Errors
    ///
    /// As [`plan_lease_revoke`](Self::plan_lease_revoke).
    pub fn lease_revoke(&mut self, id: LeaseId) -> Result<(Revision, Vec<WatchEvent>)> {
        let record = self.plan_lease_revoke(id)?;
        self.apply(&record);
        Ok((record.revision, record.events))
    }

    /// Works out the expiry of every lease whose expiry is at or before
    /// `now`: the record that ends them, in ID order, and deletes all
    /// their keys at one revision. Empty if no lease is due.
    ///
    /// # Errors
    ///
    /// [`StoreError::Backend`] if the revision counter is exhausted.
    pub fn plan_expire(&self, now: Timestamp) -> Result<TxnRecord> {
        let due: Vec<LeaseId> = self
            .leases
            .iter()
            .filter(|(_, lease)| lease.expires_at <= now)
            .map(|(id, _)| *id)
            .collect();
        self.plan_end(&due)
    }

    /// Ends every lease whose expiry is at or before `now`, in ID order,
    /// deleting all their keys at one revision.
    ///
    /// # Errors
    ///
    /// As [`plan_expire`](Self::plan_expire).
    pub fn expire(&mut self, now: Timestamp) -> Result<LeaseExpiry> {
        let record = self.plan_expire(now)?;
        self.apply(&record);
        Ok(LeaseExpiry {
            expired: record.ended().collect(),
            revision: record.revision,
            events: record.events,
        })
    }

    /// A record of lease changes alone, which leave the revision be.
    fn lease_record(&self, lease_changes: Vec<LeaseChange>) -> TxnRecord {
        TxnRecord {
            revision: self.revision,
            events: Vec::new(),
            lease_changes,
        }
    }

    /// The record that ends the leases `ids`, which the store holds, in
    /// that order.
    fn plan_end(&self, ids: &[LeaseId]) -> Result<TxnRecord> {
        let held: Vec<(&[u8], &Version)> = ids
            .iter()
            .filter_map(|id| self.leases.get(id))
            .flat_map(|lease| &lease.keys)
            .filter_map(|key| {
                let version = self.keys.get(key).and_then(|chain| latest_live(chain))?;
                Some((key.as_slice(), version))
            })
            .collect();
        let revision = if held.is_empty() {
            self.revision
        } else {
            self.next_revision()?
        };
        Ok(TxnRecord {
            revision,
            events: held
                .into_iter()
                .map(|(key, version)| WatchEvent::deleted(version.kv(key), revision))
                .collect(),
            lease_changes: ids.iter().map(|&id| LeaseChange::Ended { id }).collect(),
        })
    }

    // -----------------------------------------------------------------
    // Snapshots and checks
    // -----------------------------------------------------------------

    /// The whole state as bytes: a postcard [envelope](crate::codec) at
    /// [`SCHEMA_V1`]. The same state always gives the same bytes.
    ///
    /// # Errors
    ///
    /// [`StoreError::Codec`] if encoding fails, which it does not for a
    /// state this type made.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>> {
        PostcardCodec.encode(self, SCHEMA_V1)
    }

    /// Reads a state back from [`snapshot_bytes`](Self::snapshot_bytes).
    ///
    /// # Errors
    ///
    /// [`StoreError::Codec`] if the bytes are not a snapshot at
    /// [`SCHEMA_V1`], or describe a state that fails
    /// [`check`](Self::check).
    pub fn from_snapshot_bytes(bytes: &[u8]) -> Result<Self> {
        // Checked here rather than by the `try_from` of deserialization,
        // whose message postcard does not pass on.
        let unchecked: Unchecked = PostcardCodec.decode_as(bytes, SCHEMA_V1)?;
        Self::try_from(unchecked)
    }

    /// Every way the state breaks the rules it keeps, in words; empty for
    /// a sound state. Every state this type makes is sound, and a state
    /// read from bytes is refused unless it is.
    #[must_use]
    pub fn check(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let mut problem = |text: String| problems.push(text);
        if let Err(error) = self.limits.validate() {
            problem(format!("limits: {error}"));
        }
        if self.compacted > self.revision {
            problem(format!(
                "compacted to {} but at revision {}",
                self.compacted, self.revision
            ));
        }
        if self.next_lease == 0 {
            problem("the next lease ID is zero".into());
        }
        if let Some((last, _)) = self.leases.last_key_value() {
            if last.get() >= self.next_lease {
                problem(format!(
                    "lease {last} is not below the next lease ID {}",
                    self.next_lease
                ));
            }
        }

        let mut positions: BTreeSet<(Revision, u64)> = BTreeSet::new();
        let mut attached: BTreeMap<LeaseId, BTreeSet<&[u8]>> = BTreeMap::new();
        for (key, chain) in &self.keys {
            let name = show_key(key);
            if key.is_empty() {
                problem("a key is empty".into());
            }
            if chain.is_empty() {
                problem(format!("{name} has no versions"));
                continue;
            }
            for (index, version) in chain.iter().enumerate() {
                let at = format!("{name} at {}", version.revision);
                let prev = index.checked_sub(1).map(|before| &chain[before]);
                if version.revision == Revision::ZERO || version.revision > self.revision {
                    problem(format!("{at}: outside revisions 1 to {}", self.revision));
                }
                if prev.is_some_and(|prev| prev.revision >= version.revision) {
                    problem(format!("{at}: versions out of revision order"));
                }
                if index > 0 && version.revision <= self.compacted {
                    problem(format!(
                        "{at}: a version before the last at or below the compacted revision {}",
                        self.compacted
                    ));
                }
                if !positions.insert((version.revision, version.seq)) {
                    problem(format!("{at}: event position {} taken twice", version.seq));
                }
                let created = version.create_revision == version.revision && version.version == 1;
                if version.is_tombstone() {
                    if version.create_revision != Revision::ZERO
                        || version.version != 0
                        || version.lease.is_some()
                    {
                        problem(format!(
                            "{at}: a tombstone with a creation, version or lease"
                        ));
                    }
                    match prev {
                        None => problem(format!("{at}: the versions start with a tombstone")),
                        Some(prev) if prev.is_tombstone() => {
                            problem(format!("{at}: two tombstones in a row"));
                        }
                        Some(_) => {}
                    }
                } else {
                    let consistent = match prev {
                        Some(prev) if !prev.is_tombstone() => {
                            version.create_revision == prev.create_revision
                                && version.version == prev.version.saturating_add(1)
                        }
                        Some(_) => created,
                        // The first version may have lost its past to
                        // compaction only if it is at or below it.
                        None if version.revision <= self.compacted => {
                            version.version >= 1
                                && version.create_revision != Revision::ZERO
                                && version.create_revision <= version.revision
                        }
                        None => created,
                    };
                    if !consistent {
                        problem(format!(
                            "{at}: created at {} as version {}, which its past does not bear out",
                            version.create_revision, version.version
                        ));
                    }
                }
            }
            if let Some(id) = latest_live(chain).and_then(|version| version.lease) {
                attached.entry(id).or_default().insert(key.as_slice());
            }
        }

        for (id, lease) in &self.leases {
            if lease.ttl == DurationMs::ZERO {
                problem(format!("lease {id} has a ttl of zero"));
            }
            let listed: BTreeSet<&[u8]> = lease.keys.iter().map(Vec::as_slice).collect();
            let actual = attached.remove(id).unwrap_or_default();
            if let Some(key) = listed.symmetric_difference(&actual).next() {
                let how = if listed.contains(key) {
                    "lists a key not held under it"
                } else {
                    "misses a key held under it"
                };
                problem(format!("lease {id} {how}: {}", show_key(key)));
            }
        }
        for id in attached.keys() {
            problem(format!(
                "keys are held under lease {id}, which the store does not hold"
            ));
        }
        problems
    }
}

/// Byte strings written as bytes rather than as a sequence of numbers,
/// which postcard reads back many times faster.
mod bytes {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fmt;
    use std::sync::Arc;

    use serde::de::{self, Deserialize, Deserializer, SeqAccess, Visitor};
    use serde::ser::{Serialize, Serializer};

    /// Bytes to write.
    struct Ref<'a>(&'a [u8]);

    impl Serialize for Ref<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(self.0)
        }
    }

    /// Bytes read.
    struct Buf(Vec<u8>);

    impl<'de> Deserialize<'de> for Buf {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserializer.deserialize_byte_buf(BufVisitor)
        }
    }

    struct BufVisitor;

    impl<'de> Visitor<'de> for BufVisitor {
        type Value = Buf;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a byte string")
        }

        fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Buf, E> {
            Ok(Buf(bytes.to_vec()))
        }

        fn visit_byte_buf<E: de::Error>(self, bytes: Vec<u8>) -> Result<Buf, E> {
            Ok(Buf(bytes))
        }

        // Formats with no bytes of their own, such as JSON, write a
        // sequence.
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Buf, A::Error> {
            let mut bytes = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4_096));
            while let Some(byte) = seq.next_element()? {
                bytes.push(byte);
            }
            Ok(Buf(bytes))
        }
    }

    /// Reads byte strings that must come in strictly increasing order,
    /// as the keys of a map or a set are written.
    fn in_order<E: de::Error>(previous: Option<&Vec<u8>>, next: &[u8]) -> Result<(), E> {
        if previous.is_some_and(|previous| previous.as_slice() >= next) {
            return Err(E::custom("byte strings out of order or repeated"));
        }
        Ok(())
    }

    /// `Option<Arc<[u8]>>`.
    pub(crate) mod opt_arc {
        use super::*;

        pub(crate) fn serialize<S: Serializer>(
            value: &Option<Arc<[u8]>>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            value.as_deref().map(Ref).serialize(serializer)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<Arc<[u8]>>, D::Error> {
            Ok(Option::<Buf>::deserialize(deserializer)?.map(|buf| Arc::from(buf.0)))
        }
    }

    /// `BTreeSet<Vec<u8>>`, as a sequence in order.
    pub(crate) mod set {
        use super::*;

        pub(crate) fn serialize<S: Serializer>(
            set: &BTreeSet<Vec<u8>>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            serializer.collect_seq(set.iter().map(|bytes| Ref(bytes)))
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<BTreeSet<Vec<u8>>, D::Error> {
            let mut set = BTreeSet::new();
            for Buf(bytes) in Vec::<Buf>::deserialize(deserializer)? {
                in_order(set.last(), &bytes)?;
                set.insert(bytes);
            }
            Ok(set)
        }
    }

    /// `BTreeMap<Vec<u8>, V>`, as a sequence of pairs in key order. Not
    /// a map, which formats such as JSON could not write.
    pub(crate) mod chains {
        use super::*;

        pub(crate) fn serialize<S: Serializer, V: Serialize>(
            map: &BTreeMap<Vec<u8>, V>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            serializer.collect_seq(map.iter().map(|(key, value)| (Ref(key), value)))
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>, V: Deserialize<'de>>(
            deserializer: D,
        ) -> Result<BTreeMap<Vec<u8>, V>, D::Error> {
            let mut map = BTreeMap::new();
            for (Buf(key), value) in Vec::<(Buf, V)>::deserialize(deserializer)? {
                in_order(map.last_key_value().map(|(key, _)| key), &key)?;
                map.insert(key, value);
            }
            Ok(map)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::txn::{CmpOp, Compare, CompareTarget};

    fn rev(n: u64) -> Revision {
        Revision::new(n)
    }

    fn ts(ms: u64) -> Timestamp {
        Timestamp::from_millis(ms)
    }

    fn ms(ms: u64) -> DurationMs {
        DurationMs::from_millis(ms)
    }

    fn run(
        state: &mut MvccState,
        ops: impl IntoIterator<Item = Op>,
    ) -> (TxnResponse, Vec<WatchEvent>) {
        state.apply_txn(&TxnRequest::when([]).then(ops)).unwrap()
    }

    fn put(state: &mut MvccState, key: &[u8], value: &[u8]) -> Revision {
        run(state, [Op::put(key, value)]).0.revision
    }

    fn value(state: &MvccState, key: &[u8], at: Option<u64>) -> Option<Vec<u8>> {
        state.get_at(key, at.map(rev)).unwrap().map(|kv| kv.value)
    }

    fn keys_of(page: &RangePage) -> Vec<&[u8]> {
        page.kvs.iter().map(|kv| kv.key.as_slice()).collect()
    }

    fn sound(state: &MvccState) {
        let problems = state.check();
        assert!(problems.is_empty(), "{problems:#?}");
    }

    // -----------------------------------------------------------------
    // Revisions and versions
    // -----------------------------------------------------------------

    #[test]
    fn an_empty_store_is_at_revision_zero() {
        let state = MvccState::default();
        assert_eq!(
            (state.revision(), state.compacted()),
            (Revision::ZERO, Revision::ZERO)
        );
        assert_eq!(state.get_at(b"k", None).unwrap(), None);
        assert_eq!(state.get_at(b"k", Some(Revision::ZERO)).unwrap(), None);
        assert_eq!(state.next_lease(), LeaseId::new(1));
        assert!(state.history(Revision::ZERO).unwrap().is_empty());
        sound(&state);
        assert!(MvccState::new(StoreLimits {
            max_txn_ops: 0,
            ..StoreLimits::default()
        })
        .is_err());
    }

    #[test]
    fn each_changing_transaction_takes_the_next_revision() {
        let mut state = MvccState::default();
        assert_eq!(put(&mut state, b"a", b"1"), rev(1));
        assert_eq!(put(&mut state, b"b", b"1"), rev(2));
        // Reads, and deletes of what does not exist, change nothing.
        let (response, events) = run(
            &mut state,
            [Op::get(b"a"), Op::delete(b"zz"), Op::delete_prefix(b"q")],
        );
        assert_eq!(response.revision, rev(2));
        assert!(events.is_empty());
        assert_eq!(state.revision(), rev(2));
        // A transaction of many writes takes one revision.
        let (response, events) = run(
            &mut state,
            [Op::put(b"c", b"1"), Op::put(b"d", b"1"), Op::delete(b"a")],
        );
        assert_eq!(response.revision, rev(3));
        assert_eq!(events.len(), 3);
        assert!(events.iter().all(|event| event.kv.mod_revision == rev(3)));
        sound(&state);
    }

    #[test]
    fn versions_count_writes_since_creation() {
        let mut state = MvccState::default();
        put(&mut state, b"k", b"1");
        put(&mut state, b"other", b"x");
        put(&mut state, b"k", b"2");
        let kv = state.get_at(b"k", None).unwrap().unwrap();
        assert_eq!(
            (kv.create_revision, kv.mod_revision, kv.version),
            (rev(1), rev(3), 2)
        );
        run(&mut state, [Op::delete(b"k")]);
        assert_eq!(state.get_at(b"k", None).unwrap(), None);
        // Put again after a delete: created anew.
        put(&mut state, b"k", b"3");
        let kv = state.get_at(b"k", None).unwrap().unwrap();
        assert_eq!(
            (kv.create_revision, kv.mod_revision, kv.version),
            (rev(5), rev(5), 1)
        );
        let versions = state.versions(b"k").unwrap();
        assert_eq!(versions.len(), 4);
        assert!(versions[2].is_tombstone());
        sound(&state);
    }

    // -----------------------------------------------------------------
    // Transactions
    // -----------------------------------------------------------------

    #[test]
    fn compares_choose_the_branch() {
        let mut state = MvccState::default();
        let claim = TxnRequest::put_if_missing(b"claim", b"a1").otherwise([Op::get(b"claim")]);
        let (first, _) = state.apply_txn(&claim).unwrap();
        assert!(first.succeeded);
        assert_eq!(first.results, [OpResult::Put { prev: None }]);
        let (second, events) = state.apply_txn(&claim).unwrap();
        assert!(!second.succeeded);
        assert!(events.is_empty());
        let OpResult::Get(Some(held)) = &second.results[0] else {
            panic!("{second:?}");
        };
        assert_eq!(held.value, b"a1");
        assert_eq!(second.revision, rev(1));

        // Every compare must hold.
        let both = TxnRequest::when([
            Compare::exists(b"claim"),
            Compare::new(b"claim", CompareTarget::Version(CmpOp::Gt, 1)),
        ])
        .then([Op::put(b"x", b"1")]);
        assert!(!state.apply_txn(&both).unwrap().0.succeeded);
        // No compares: the success branch.
        assert!(state.apply_txn(&TxnRequest::default()).unwrap().0.succeeded);
    }

    #[test]
    fn reads_in_a_transaction_see_its_earlier_writes() {
        let mut state = MvccState::default();
        put(&mut state, b"p/a", b"old");
        put(&mut state, b"p/b", b"old");
        let (response, _) = run(
            &mut state,
            [
                Op::get(b"p/a"),
                Op::put(b"p/a", b"new"),
                Op::get(b"p/a"),
                Op::delete(b"p/b"),
                Op::put(b"p/c", b"new"),
                Op::range(b"p/", 10),
            ],
        );
        let OpResult::Get(Some(before)) = &response.results[0] else {
            panic!()
        };
        let OpResult::Get(Some(after)) = &response.results[2] else {
            panic!()
        };
        assert_eq!(
            (before.value.as_slice(), before.mod_revision),
            (&b"old"[..], rev(1))
        );
        assert_eq!(
            (after.value.as_slice(), after.mod_revision),
            (&b"new"[..], rev(3))
        );
        let OpResult::Range(range) = &response.results[5] else {
            panic!()
        };
        let keys: Vec<&[u8]> = range.iter().map(|kv| kv.key.as_slice()).collect();
        assert_eq!(keys, [&b"p/a"[..], b"p/c"]);
        assert_eq!(response.revision, rev(3));
    }

    #[test]
    fn writes_return_what_they_replaced_when_asked() {
        let mut state = MvccState::default();
        put(&mut state, b"a", b"1");
        put(&mut state, b"p/1", b"x");
        put(&mut state, b"p/2", b"y");
        let (response, _) = run(
            &mut state,
            [
                Op::put(b"a", b"2").with_prev_kv(),
                Op::put(b"b", b"2").with_prev_kv(),
                Op::delete_prefix(b"p/").with_prev_kv(),
            ],
        );
        let OpResult::Put { prev: Some(prev) } = &response.results[0] else {
            panic!()
        };
        assert_eq!(prev.value, b"1");
        assert_eq!(response.results[1], OpResult::Put { prev: None });
        let OpResult::Delete { deleted, prevs } = &response.results[2] else {
            panic!()
        };
        assert_eq!(*deleted, 2);
        assert_eq!(
            prevs
                .iter()
                .map(|kv| kv.value.as_slice())
                .collect::<Vec<_>>(),
            [&b"x"[..], b"y"]
        );

        // Without asking, only the count.
        put(&mut state, b"b", b"3");
        let (response, _) = run(&mut state, [Op::put(b"a", b"4"), Op::delete(b"b")]);
        assert_eq!(response.results[0], OpResult::Put { prev: None });
        assert_eq!(
            response.results[1],
            OpResult::Delete {
                deleted: 1,
                prevs: Vec::new()
            }
        );
    }

    #[test]
    fn events_come_in_op_order_and_carry_what_was_before() {
        let mut state = MvccState::default();
        put(&mut state, b"p/2", b"two");
        put(&mut state, b"p/1", b"one");
        put(&mut state, b"z", b"zed");
        let (_, events) = run(
            &mut state,
            [
                Op::put(b"z", b"zed2"),
                Op::delete_prefix(b"p/"),
                Op::put(b"a", b"new"),
            ],
        );
        type Summary<'a> = (EventKind, &'a [u8], Option<&'a [u8]>);
        let summary: Vec<Summary<'_>> = events
            .iter()
            .map(|event| {
                (
                    event.kind,
                    event.key(),
                    event.prev.as_ref().map(|kv| kv.value.as_slice()),
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                (EventKind::Put, &b"z"[..], Some(&b"zed"[..])),
                (EventKind::Delete, b"p/1", Some(b"one")),
                (EventKind::Delete, b"p/2", Some(b"two")),
                (EventKind::Put, b"a", None),
            ]
        );
        let delete = &events[1];
        assert_eq!(
            delete.kv,
            WatchEvent::deleted(delete.prev.clone().unwrap(), rev(4)).kv
        );
        let seqs: Vec<u64> = [&b"z"[..], b"p/1", b"p/2", b"a"]
            .iter()
            .map(|key| state.versions(key).unwrap().last().unwrap().seq)
            .collect();
        assert_eq!(seqs, [0, 1, 2, 3]);
    }

    #[test]
    fn a_refused_transaction_changes_nothing() {
        let mut state = MvccState::default();
        let lease = state.lease_grant(ms(100), ts(0)).unwrap();
        put(&mut state, b"a", b"1");
        let before = state.clone();

        // A put under an unknown lease, after writes that would succeed.
        let unknown = LeaseId::new(99);
        let txn = TxnRequest::when([]).then([
            Op::put(b"a", b"2"),
            Op::delete(b"a2"),
            Op::put_leased(b"b", b"1", lease),
            Op::put_leased(b"c", b"1", unknown),
        ]);
        assert_eq!(
            state.apply_txn(&txn),
            Err(StoreError::LeaseNotFound(unknown))
        );
        assert_eq!(state, before);

        // The unknown lease in the branch not taken does not matter.
        let txn = TxnRequest::when([Compare::exists(b"a")])
            .then([Op::put(b"b", b"1")])
            .otherwise([Op::put_leased(b"c", b"1", unknown)]);
        assert!(state.apply_txn(&txn).unwrap().0.succeeded);

        // A request the limits refuse.
        let before = state.clone();
        let txn = TxnRequest::when([]).then([Op::put(b"a", b"1"), Op::put(b"a", b"2")]);
        assert!(matches!(
            state.apply_txn(&txn),
            Err(StoreError::InvalidArgument(_))
        ));
        assert_eq!(state, before);
    }

    // -----------------------------------------------------------------
    // Reads at a revision
    // -----------------------------------------------------------------

    #[test]
    fn a_read_at_a_revision_sees_the_store_as_it_was() {
        let mut state = MvccState::default();
        put(&mut state, b"k", b"1"); // 1
        put(&mut state, b"x", b"1"); // 2
        put(&mut state, b"k", b"3"); // 3
        run(&mut state, [Op::delete(b"k")]); // 4
        put(&mut state, b"k", b"5"); // 5
        let expected = [None, Some("1"), Some("1"), Some("3"), None, Some("5")];
        for (at, want) in expected.iter().enumerate() {
            let got = value(&state, b"k", Some(at as u64));
            assert_eq!(got.as_deref(), want.map(str::as_bytes), "at {at}");
        }
        assert_eq!(value(&state, b"k", None).as_deref(), Some(&b"5"[..]));
        assert_eq!(
            state.get_at(b"k", Some(rev(6))),
            Err(StoreError::FutureRevision {
                requested: rev(6),
                current: rev(5)
            })
        );
        let kv = state.get_at(b"k", Some(rev(3))).unwrap().unwrap();
        assert_eq!(
            (kv.create_revision, kv.mod_revision, kv.version),
            (rev(1), rev(3), 2)
        );
    }

    #[test]
    fn keys_are_checked_on_reads() {
        let state = MvccState::new(StoreLimits {
            max_key_bytes: 4,
            ..StoreLimits::default()
        })
        .unwrap();
        assert!(matches!(
            state.get_at(b"", None),
            Err(StoreError::KeyInvalid(_))
        ));
        assert!(matches!(
            state.get_at(b"12345", None),
            Err(StoreError::KeyInvalid(_))
        ));
        assert!(matches!(
            state.range_at(b"12345", None, None, 1),
            Err(StoreError::KeyInvalid(_))
        ));
        assert!(matches!(
            state.range_at(b"", None, Some(b"12345"), 1),
            Err(StoreError::KeyInvalid(_))
        ));
        assert!(state.range_at(b"", None, None, 1).unwrap().kvs.is_empty());
        for limit in [0, 10_001] {
            assert_eq!(
                state.range_at(b"", None, None, limit),
                Err(StoreError::InvalidArgument(format!(
                    "range: the limit must be from 1 to 10000, got {limit}"
                )))
            );
        }
    }

    #[test]
    fn ranges_page_in_key_order_and_say_when_there_is_more() {
        let mut state = MvccState::default();
        for key in [&b"p/c"[..], b"p/a", b"p/e", b"p/b", b"p/d", b"q/a", b"p"] {
            put(&mut state, key, b"v");
        }
        run(&mut state, [Op::delete(b"p/c")]);

        let page = state.range_at(b"p/", None, None, 2).unwrap();
        assert_eq!(keys_of(&page), [&b"p/a"[..], b"p/b"]);
        assert!(page.more);
        assert_eq!(page.revision, state.revision());
        let page = state
            .range_at(b"p/", Some(page.revision), Some(b"p/b"), 2)
            .unwrap();
        // The deleted key is skipped, not counted.
        assert_eq!(keys_of(&page), [&b"p/d"[..], b"p/e"]);
        assert!(!page.more, "exactly the rest: nothing more");
        let page = state.range_at(b"p/", None, Some(b"p/e"), 2).unwrap();
        assert!(page.kvs.is_empty() && !page.more);

        // An after-key below the prefix starts at the prefix; one past
        // its end gives nothing.
        assert_eq!(
            state
                .range_at(b"p/", None, Some(b"a"), 9)
                .unwrap()
                .kvs
                .len(),
            4
        );
        assert!(state
            .range_at(b"p/", None, Some(b"p0"), 9)
            .unwrap()
            .kvs
            .is_empty());
        assert!(state
            .range_at(b"p/", None, Some(b"zzz"), 9)
            .unwrap()
            .kvs
            .is_empty());
        // The empty prefix is every key.
        assert_eq!(state.range_at(b"", None, None, 100).unwrap().kvs.len(), 6);
        // A prefix of 0xff bytes has no end.
        put(&mut state, b"\xff\xff", b"v");
        put(&mut state, b"\xff\xff\x00", b"v");
        let page = state.range_at(b"\xff", None, None, 10).unwrap();
        assert_eq!(keys_of(&page), [&b"\xff\xff"[..], b"\xff\xff\x00"]);
        assert!(state
            .range_at(b"\xff", None, Some(b"\xff\xff\x00"), 10)
            .unwrap()
            .kvs
            .is_empty());

        // At an older revision, the key deleted since is there.
        let page = state.range_at(b"p/", Some(rev(7)), None, 10).unwrap();
        assert_eq!(
            keys_of(&page),
            [&b"p/a"[..], b"p/b", b"p/c", b"p/d", b"p/e"]
        );
        assert_eq!(page.revision, rev(7));
    }

    // -----------------------------------------------------------------
    // Compaction
    // -----------------------------------------------------------------

    #[test]
    fn compaction_keeps_the_state_at_its_revision_and_forgets_before() {
        let mut state = MvccState::default();
        put(&mut state, b"k", b"1"); // 1
        put(&mut state, b"k", b"2"); // 2
        put(&mut state, b"gone", b"x"); // 3
        run(&mut state, [Op::delete(b"gone")]); // 4
        put(&mut state, b"k", b"5"); // 5
        put(&mut state, b"later", b"x"); // 6
        run(&mut state, [Op::delete(b"later")]); // 7

        let reads_from_4: Vec<Option<Vec<u8>>> =
            (4..=7).map(|at| value(&state, b"k", Some(at))).collect();
        state.compact(rev(4)).unwrap();
        sound(&state);
        assert_eq!(state.compacted(), rev(4));
        // Reads at and after the compacted revision are unchanged...
        assert_eq!(
            (4..=7)
                .map(|at| value(&state, b"k", Some(at)))
                .collect::<Vec<_>>(),
            reads_from_4
        );
        // ...and before it are refused.
        for at in 0..4 {
            assert_eq!(
                state.get_at(b"k", Some(rev(at))),
                Err(StoreError::Compacted {
                    requested: rev(at),
                    compacted: rev(4)
                })
            );
        }
        // `k` keeps its version at 2 (the state at 4) and the one after.
        let revisions: Vec<u64> = state
            .versions(b"k")
            .unwrap()
            .iter()
            .map(|v| v.revision.get())
            .collect();
        assert_eq!(revisions, [2, 5]);
        // A key deleted by the compacted revision is gone altogether; one
        // deleted after keeps its history.
        assert!(state.versions(b"gone").is_none());
        assert_eq!(state.versions(b"later").unwrap().len(), 2);

        // Again at the same revision: nothing to do. Before it: refused.
        let compacted = state.clone();
        state.compact(rev(4)).unwrap();
        assert_eq!(state, compacted);
        assert_eq!(
            state.compact(rev(3)),
            Err(StoreError::Compacted {
                requested: rev(3),
                compacted: rev(4)
            })
        );
        assert_eq!(
            state.compact(rev(8)),
            Err(StoreError::FutureRevision {
                requested: rev(8),
                current: rev(7)
            })
        );
        // Up to now: only what exists stays, one version each.
        state.compact(rev(7)).unwrap();
        sound(&state);
        assert_eq!(state.key_count(), 1);
        assert_eq!(state.version_count(), 1);
        assert_eq!(value(&state, b"k", Some(7)).as_deref(), Some(&b"5"[..]));
    }

    #[test]
    fn a_key_written_again_after_a_compacted_delete_starts_afresh() {
        let mut state = MvccState::default();
        put(&mut state, b"k", b"1"); // 1
        run(&mut state, [Op::delete(b"k")]); // 2
        put(&mut state, b"k", b"3"); // 3
        state.compact(rev(2)).unwrap();
        sound(&state);
        let versions = state.versions(b"k").unwrap();
        assert_eq!(versions.len(), 1);
        assert_eq!((versions[0].revision, versions[0].version), (rev(3), 1));
        let history = state.history(rev(3)).unwrap();
        assert_eq!(history[0].1[0].prev, None);
    }

    // -----------------------------------------------------------------
    // History
    // -----------------------------------------------------------------

    #[test]
    fn history_gives_back_exactly_the_events_that_were_returned() {
        let mut state = MvccState::default();
        let lease = state.lease_grant(ms(10), ts(0)).unwrap();
        let mut returned: Vec<(Revision, Vec<WatchEvent>)> = Vec::new();
        let mut record = |(response, events): (TxnResponse, Vec<WatchEvent>)| {
            if !events.is_empty() {
                returned.push((response.revision, events));
            }
        };
        record(run(&mut state, [Op::put(b"b", b"1"), Op::put(b"a", b"1")]));
        record(run(
            &mut state,
            [Op::put_leased(b"c", b"1", lease), Op::put(b"b", b"2")],
        ));
        record(run(&mut state, [Op::get(b"a")]));
        record(run(
            &mut state,
            [
                Op::delete_prefix(b"a"),
                Op::put(b"d", b"1"),
                Op::delete(b"b"),
            ],
        ));
        let expiry = state.expire(ts(10)).unwrap();
        returned.push((expiry.revision, expiry.events));

        assert_eq!(state.history(Revision::ZERO).unwrap(), returned);
        assert_eq!(state.history(rev(1)).unwrap(), returned);
        assert_eq!(state.history(rev(3)).unwrap(), returned[2..]);
        assert!(state.history(rev(5)).unwrap().is_empty());
        assert!(state.history(rev(50)).unwrap().is_empty());

        // Under a prefix: only its keys, and only revisions that have some.
        let history = state.history_under(b"b", Revision::ZERO).unwrap();
        let under_b: Vec<(u64, Vec<&[u8]>)> = history
            .iter()
            .map(|(r, events)| (r.get(), events.iter().map(WatchEvent::key).collect()))
            .collect();
        assert_eq!(
            under_b,
            [(1, vec![&b"b"[..]]), (2, vec![b"b"]), (3, vec![b"b"])]
        );

        state.compact(rev(2)).unwrap();
        assert_eq!(state.history(rev(3)).unwrap(), returned[2..]);
        for from in [0, 1, 2] {
            assert_eq!(
                state.history(rev(from)),
                Err(StoreError::Compacted {
                    requested: rev(from),
                    compacted: rev(2)
                })
            );
        }
    }

    // -----------------------------------------------------------------
    // Leases
    // -----------------------------------------------------------------

    #[test]
    fn leases_are_granted_with_ids_from_one_and_never_reused() {
        let mut state = MvccState::default();
        let a = state.lease_grant(ms(10), ts(100)).unwrap();
        let b = state.lease_grant(ms(20), ts(100)).unwrap();
        assert_eq!((a.get(), b.get()), (1, 2));
        assert_eq!(state.lease(a).unwrap().expires_at, ts(110));
        assert_eq!(
            state.revision(),
            Revision::ZERO,
            "granting does not change the revision"
        );
        state.lease_revoke(a).unwrap();
        assert_eq!(state.lease_grant(ms(10), ts(0)).unwrap().get(), 3);

        assert!(matches!(
            state.lease_grant(DurationMs::ZERO, ts(0)),
            Err(StoreError::InvalidArgument(_))
        ));
        assert!(matches!(
            state.lease_grant(ms(2), Timestamp::from_millis(u64::MAX - 1)),
            Err(StoreError::InvalidArgument(_))
        ));
        assert_eq!(
            state.next_lease(),
            LeaseId::new(4),
            "refused grants take no ID"
        );
    }

    #[test]
    fn keepalive_extends_a_live_lease_and_refuses_one_that_ran_out() {
        let mut state = MvccState::default();
        let id = state.lease_grant(ms(100), ts(0)).unwrap();
        assert_eq!(state.lease_keepalive(id, ts(50)).unwrap(), ts(150));
        assert_eq!(state.lease_keepalive(id, ts(149)).unwrap(), ts(249));
        // Run out but not yet expired: still not revived.
        assert_eq!(
            state.lease_keepalive(id, ts(249)),
            Err(StoreError::LeaseNotFound(id))
        );
        assert_eq!(state.lease(id).unwrap().expires_at, ts(249));
        assert_eq!(
            state.lease_keepalive(LeaseId::new(9), ts(0)),
            Err(StoreError::LeaseNotFound(LeaseId::new(9)))
        );
    }

    #[test]
    fn keys_follow_the_lease_of_their_last_put() {
        let mut state = MvccState::default();
        let a = state.lease_grant(ms(10), ts(0)).unwrap();
        let b = state.lease_grant(ms(10), ts(0)).unwrap();
        let keys = |state: &MvccState, id| {
            state
                .lease(id)
                .unwrap()
                .keys
                .iter()
                .cloned()
                .collect::<Vec<_>>()
        };
        run(
            &mut state,
            [
                Op::put_leased(b"k1", b"1", a),
                Op::put_leased(b"k2", b"1", a),
            ],
        );
        assert_eq!(keys(&state, a), [b"k1".to_vec(), b"k2".to_vec()]);
        run(&mut state, [Op::put_leased(b"k1", b"2", b)]);
        assert_eq!(keys(&state, a), [b"k2".to_vec()]);
        assert_eq!(keys(&state, b), [b"k1".to_vec()]);
        run(&mut state, [Op::put(b"k2", b"2")]);
        assert!(keys(&state, a).is_empty());
        run(&mut state, [Op::delete(b"k1")]);
        assert!(keys(&state, b).is_empty());
        sound(&state);
        // Nothing left under either lease: ending them changes nothing.
        let revision = state.revision();
        assert_eq!(state.lease_revoke(a).unwrap(), (revision, Vec::new()));
        let expiry = state.expire(ts(10)).unwrap();
        assert_eq!(
            (expiry.expired, expiry.revision, expiry.events.len()),
            (vec![b], revision, 0)
        );
        assert_eq!(value(&state, b"k2", None).as_deref(), Some(&b"2"[..]));
    }

    #[test]
    fn expiry_ends_due_leases_in_id_order_at_one_revision() {
        let mut state = MvccState::default();
        let early = state.lease_grant(ms(10), ts(0)).unwrap();
        let late = state.lease_grant(ms(100), ts(0)).unwrap();
        let also_early = state.lease_grant(ms(5), ts(5)).unwrap();
        run(
            &mut state,
            [
                Op::put_leased(b"z", b"1", early),
                Op::put_leased(b"a", b"1", also_early),
                Op::put_leased(b"m", b"1", late),
                Op::put_leased(b"b", b"1", early),
            ],
        );
        assert!(state.expire(ts(9)).unwrap().expired.is_empty());
        let expiry = state.expire(ts(10)).unwrap();
        assert_eq!(expiry.expired, [early, also_early]);
        assert_eq!(expiry.revision, rev(2));
        let order: Vec<&[u8]> = expiry.events.iter().map(WatchEvent::key).collect();
        assert_eq!(order, [&b"b"[..], b"z", b"a"], "by lease, then by key");
        assert!(expiry
            .events
            .iter()
            .all(|e| e.kind == EventKind::Delete && e.kv.mod_revision == rev(2)));
        assert_eq!(state.leases().keys().copied().collect::<Vec<_>>(), [late]);
        assert_eq!(value(&state, b"m", None).as_deref(), Some(&b"1"[..]));
        assert_eq!(state.history(rev(2)).unwrap(), [(rev(2), expiry.events)]);
        sound(&state);
    }

    // -----------------------------------------------------------------
    // Plans and records
    // -----------------------------------------------------------------

    /// Lease 1 granted; `a` = 1 at revision 1; `b` = 2 under lease 1 at
    /// revision 2.
    fn small_state() -> MvccState {
        let mut state = MvccState::default();
        let lease = state.lease_grant(ms(100), ts(0)).unwrap();
        put(&mut state, b"a", b"1");
        run(&mut state, [Op::put_leased(b"b", b"2", lease)]);
        state
    }

    #[test]
    fn a_plan_changes_nothing_and_its_record_does_what_the_call_does() {
        let mut state = busy_state();
        let before = state.clone();
        let txn = TxnRequest::when([Compare::exists(b"a")])
            .then([
                Op::put(b"a", b"x").with_prev_kv(),
                Op::delete(b"c"),
                Op::get(b"a"),
                Op::range(b"", 10),
            ])
            .otherwise([Op::put(b"never", b"x")]);
        let (response, record) = state.plan_txn(&txn).unwrap();
        assert_eq!(state, before, "a plan changed the state");
        assert!(record.advances() && !record.is_empty());
        assert_eq!(record.revision, response.revision);
        assert_eq!(record.revision, state.revision().checked_next().unwrap());
        assert!(record.lease_changes.is_empty());

        let mut by_record = state.clone();
        by_record.apply_record(&record).unwrap();
        let (direct, events) = state.apply_txn(&txn).unwrap();
        assert_eq!((direct, &events), (response, &record.events));
        assert_eq!(by_record, state);
        assert_eq!(
            by_record.snapshot_bytes().unwrap(),
            state.snapshot_bytes().unwrap()
        );

        // A transaction that changes nothing plans an empty record, at
        // the revision the store is at.
        let quiet = TxnRequest::when([]).then([Op::get(b"a"), Op::delete(b"zz")]);
        let (response, record) = state.plan_txn(&quiet).unwrap();
        assert!(record.is_empty() && !record.advances());
        assert_eq!(
            (response.revision, record.revision),
            (state.revision(), state.revision())
        );
        // A refused one plans nothing.
        let unknown = TxnRequest::when([]).then([Op::put_leased(b"k", b"v", LeaseId::new(99))]);
        assert_eq!(
            state.plan_txn(&unknown).map(|_| ()),
            Err(StoreError::LeaseNotFound(LeaseId::new(99)))
        );

        // Leases plan the same way.
        let before = state.clone();
        let (id, grant) = state.plan_lease_grant(ms(10), ts(5)).unwrap();
        let (expiry, keepalive) = state.plan_lease_keepalive(LeaseId::new(1), ts(5)).unwrap();
        let revoke = state.plan_lease_revoke(LeaseId::new(1)).unwrap();
        let expire = state.plan_expire(ts(1_000)).unwrap();
        assert_eq!(state, before);
        assert_eq!((id, expiry), (state.next_lease(), ts(105)));
        assert_eq!(
            grant.lease_changes,
            [LeaseChange::Granted {
                id,
                ttl: ms(10),
                expires_at: ts(15)
            }]
        );
        assert_eq!(
            keepalive.lease_changes,
            [LeaseChange::KeptAlive {
                id: LeaseId::new(1),
                expires_at: ts(105)
            }]
        );
        // Lease 1 holds `b`: ending it deletes `b`, at a new revision.
        for record in [&revoke, &expire] {
            assert_eq!(record.events.len(), 1);
            assert_eq!(record.events[0].key(), b"b");
            assert_eq!(record.revision, state.revision().checked_next().unwrap());
        }
        assert_eq!(revoke.ended().collect::<Vec<_>>(), [LeaseId::new(1)]);
        assert_eq!(
            expire.ended().collect::<Vec<_>>(),
            [LeaseId::new(1), LeaseId::new(2)]
        );
        assert!(!grant.advances() && !keepalive.advances());
        assert!(state.plan_expire(ts(0)).unwrap().is_empty());
        assert!(state.plan_lease_revoke(LeaseId::new(9)).is_err());
        assert!(state.plan_lease_keepalive(LeaseId::new(9), ts(0)).is_err());
        assert!(state.plan_lease_grant(DurationMs::ZERO, ts(0)).is_err());
    }

    #[test]
    fn the_records_of_a_run_rebuild_its_state_byte_for_byte() {
        let mut state = MvccState::default();
        let mut records: Vec<TxnRecord> = Vec::new();
        let mut log = |state: &mut MvccState, record: TxnRecord| {
            state.apply_record(&record).unwrap();
            records.push(record);
        };
        let txn = |state: &MvccState, ops: Vec<Op>| {
            state.plan_txn(&TxnRequest::when([]).then(ops)).unwrap().1
        };
        let record = state.plan_lease_grant(ms(50), ts(0)).unwrap().1;
        log(&mut state, record);
        let record = state.plan_lease_grant(ms(500), ts(0)).unwrap().1;
        log(&mut state, record);
        let (one, two) = (LeaseId::new(1), LeaseId::new(2));
        let record = txn(
            &state,
            vec![Op::put(b"a", b"1"), Op::put_leased(b"b", b"1", one)],
        );
        log(&mut state, record);
        let record = txn(
            &state,
            vec![Op::put_leased(b"c", b"1", two), Op::put(b"a", b"2")],
        );
        log(&mut state, record);
        let record = state.plan_lease_keepalive(two, ts(40)).unwrap().1;
        log(&mut state, record);
        let record = txn(
            &state,
            vec![Op::delete_prefix(b"a"), Op::put_leased(b"d", b"", one)],
        );
        log(&mut state, record);
        let record = state.plan_expire(ts(50)).unwrap();
        log(&mut state, record);
        let record = txn(
            &state,
            vec![Op::put(b"a", b"again"), Op::put(b"c", b"free")],
        );
        log(&mut state, record);
        let record = state.plan_lease_revoke(two).unwrap();
        log(&mut state, record);
        sound(&state);
        assert_eq!(state.revision(), rev(5));
        assert_eq!(records.len(), 9);

        let mut rebuilt = MvccState::default();
        for record in &records {
            rebuilt.apply_record(record).unwrap();
        }
        assert_eq!(rebuilt, state);
        assert_eq!(
            rebuilt.snapshot_bytes().unwrap(),
            state.snapshot_bytes().unwrap()
        );
        assert_eq!(
            rebuilt.history(rev(1)).unwrap(),
            state.history(rev(1)).unwrap()
        );

        // With a record left out, the rest do not all apply, if the
        // record changed a key or granted a lease: what follows builds
        // on it. A record that only moves a lease's expiry, or ends a
        // lease that holds nothing, leaves no trace in what follows;
        // a backend that logs such records must count them itself.
        let traceless = [4, 8];
        for skipped in 0..records.len() {
            let mut partial = MvccState::default();
            let refused = records
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != skipped)
                .any(|(_, record)| partial.apply_record(record).is_err());
            assert_eq!(
                refused,
                !traceless.contains(&skipped),
                "record {skipped} left out: {:?}",
                records[skipped]
            );
            assert_eq!(
                traceless.contains(&skipped),
                !records[skipped].advances()
                    && !matches!(
                        records[skipped].lease_changes[0],
                        LeaseChange::Granted { .. }
                    )
            );
        }
        // Nor does a record apply twice, unless doing so is harmless:
        // keeping a lease alive until the same time, again.
        let mut twice = MvccState::default();
        for record in &records {
            twice.apply_record(record).unwrap();
            let before = twice.clone();
            let harmless = matches!(
                record.lease_changes.as_slice(),
                [LeaseChange::KeptAlive { .. }]
            );
            assert_eq!(
                twice.apply_record(record).is_ok(),
                harmless,
                "{record:?} applied twice"
            );
            assert_eq!(twice, before);
        }
    }

    /// Every way a record can fail to follow from the state: each is
    /// refused, says why, and leaves the state as it was.
    #[test]
    fn a_record_that_does_not_follow_is_refused_whole() {
        let state = small_state();
        let valid = state
            .plan_txn(&TxnRequest::when([]).then([Op::put(b"a", b"3")]))
            .unwrap()
            .1;
        let ending = state.plan_lease_revoke(LeaseId::new(1)).unwrap();
        let put_c = WatchEvent {
            kind: EventKind::Put,
            kv: KeyValue {
                key: b"c".to_vec(),
                value: b"3".to_vec(),
                create_revision: rev(3),
                mod_revision: rev(3),
                version: 1,
                lease: None,
            },
            prev: None,
        };
        fn stray(key: &[u8]) -> KeyValue {
            KeyValue {
                key: key.to_vec(),
                value: b"x".to_vec(),
                create_revision: rev(1),
                mod_revision: rev(1),
                version: 1,
                lease: None,
            }
        }

        type Break = Box<dyn Fn(&mut TxnRecord)>;
        let cases: Vec<(&str, &TxnRecord, Break)> = vec![
            (
                "its revision should be 3",
                &valid,
                Box::new(|r| r.revision = rev(4)),
            ),
            (
                "its revision should be 3",
                &valid,
                Box::new(|r| r.revision = rev(2)),
            ),
            (
                "its revision should be 2",
                &valid,
                Box::new(|r| r.events.clear()),
            ),
            (
                "is not as the record found it",
                &valid,
                Box::new(|r| r.events[0].prev.as_mut().unwrap().value = b"9".to_vec()),
            ),
            (
                "is not as the record found it",
                &valid,
                Box::new(|r| r.events[0].prev.as_mut().unwrap().mod_revision = rev(2)),
            ),
            (
                "is not as the record found it",
                &valid,
                Box::new(|r| r.events[0].prev = None),
            ),
            (
                "is not as the record found it",
                &valid,
                Box::new(move |r| {
                    r.events[0] = WatchEvent {
                        prev: Some(stray(b"c")),
                        ..put_c.clone()
                    };
                }),
            ),
            (
                "is not as the record found it",
                &valid,
                // The `prev` of another key.
                Box::new(|r| r.events[0].prev.as_mut().unwrap().key = b"b".to_vec()),
            ),
            (
                "is empty or changed twice",
                &valid,
                Box::new(|r| r.events.push(r.events[0].clone())),
            ),
            (
                "is empty or changed twice",
                &valid,
                Box::new(|r| {
                    r.events[0].kv.key.clear();
                    r.events[0].prev = None;
                }),
            ),
            (
                "the change to \"a\" is malformed",
                &valid,
                Box::new(|r| r.events[0].kv.version = 7),
            ),
            (
                "the change to \"a\" is malformed",
                &valid,
                Box::new(|r| r.events[0].kv.create_revision = rev(3)),
            ),
            (
                "the change to \"a\" is malformed",
                &valid,
                Box::new(|r| r.events[0].kv.mod_revision = rev(2)),
            ),
            (
                "the change to \"a\" is malformed",
                &valid,
                Box::new(|r| r.events[0].kv.lease = Some(LeaseId::new(9))),
            ),
            (
                "the change to \"a\" is malformed",
                &valid,
                // A delete that still carries a value.
                Box::new(|r| r.events[0].kind = EventKind::Delete),
            ),
            (
                "the change to \"zz\" is malformed",
                &valid,
                // A delete of a key that is not there.
                Box::new(|r| {
                    r.events[0] = WatchEvent::deleted(stray(b"zz"), rev(3));
                    r.events[0].prev = None;
                }),
            ),
            (
                "it grants lease 5 where lease 2 is next",
                &valid,
                Box::new(|r| {
                    r.lease_changes.push(LeaseChange::Granted {
                        id: LeaseId::new(5),
                        ttl: ms(1),
                        expires_at: ts(1),
                    });
                }),
            ),
            (
                "or with no ttl",
                &valid,
                Box::new(|r| {
                    r.lease_changes.push(LeaseChange::Granted {
                        id: LeaseId::new(2),
                        ttl: DurationMs::ZERO,
                        expires_at: ts(1),
                    });
                }),
            ),
            (
                "it keeps alive lease 9, which is not held",
                &valid,
                Box::new(|r| {
                    r.lease_changes.push(LeaseChange::KeptAlive {
                        id: LeaseId::new(9),
                        expires_at: ts(1),
                    });
                }),
            ),
            (
                "it ends lease 9, which is not held",
                &valid,
                Box::new(|r| {
                    r.lease_changes.push(LeaseChange::Ended {
                        id: LeaseId::new(9),
                    })
                }),
            ),
            (
                "it ends lease 1 and leaves its key \"b\" alone",
                &valid,
                Box::new(|r| {
                    r.lease_changes.push(LeaseChange::Ended {
                        id: LeaseId::new(1),
                    })
                }),
            ),
            (
                "it ends lease 1, which is not held",
                &ending,
                Box::new(|r| {
                    r.lease_changes.push(LeaseChange::Ended {
                        id: LeaseId::new(1),
                    })
                }),
            ),
            (
                "it keeps alive lease 1, which is not held",
                &ending,
                Box::new(|r| {
                    r.lease_changes.push(LeaseChange::KeptAlive {
                        id: LeaseId::new(1),
                        expires_at: ts(1),
                    });
                }),
            ),
        ];
        let count = cases.len();
        for (why, base, break_it) in cases {
            let mut record = base.clone();
            break_it(&mut record);
            let mut target = state.clone();
            match target.apply_record(&record) {
                Err(StoreError::Backend(text)) => {
                    assert!(text.contains(why), "expected `{why}` in: {text}");
                    assert!(text.starts_with("a record of revision "), "{text}");
                }
                other => panic!("`{why}`: {other:?}"),
            }
            assert_eq!(target, state, "`{why}`: a refused record changed the state");
            assert!(state.check_record(&record).is_err());
        }
        assert_eq!(count, 23);

        // Unbroken, both apply; and a put may be under a lease the same
        // record grants.
        for record in [&valid, &ending] {
            let mut target = state.clone();
            target.apply_record(record).unwrap();
            sound(&target);
        }
        let mut record = valid.clone();
        record.lease_changes.push(LeaseChange::Granted {
            id: LeaseId::new(2),
            ttl: ms(10),
            expires_at: ts(10),
        });
        record.events[0].kv.lease = Some(LeaseId::new(2));
        let mut target = state.clone();
        target.apply_record(&record).unwrap();
        sound(&target);
        assert_eq!(target.lease(LeaseId::new(2)).unwrap().keys.len(), 1);
    }

    /// The bytes of a record, as a persistent backend writes them to
    /// its log. A change here is a change of the format on disk.
    #[test]
    fn the_encoding_of_a_record_is_pinned() {
        let record = TxnRecord {
            revision: rev(3),
            events: vec![
                WatchEvent {
                    kind: EventKind::Put,
                    kv: KeyValue {
                        key: b"k".to_vec(),
                        value: b"v".to_vec(),
                        create_revision: rev(3),
                        mod_revision: rev(3),
                        version: 1,
                        lease: Some(LeaseId::new(2)),
                    },
                    prev: None,
                },
                WatchEvent::deleted(
                    KeyValue {
                        key: b"d".to_vec(),
                        value: b"x".to_vec(),
                        create_revision: rev(1),
                        mod_revision: rev(2),
                        version: 2,
                        lease: None,
                    },
                    rev(3),
                ),
            ],
            lease_changes: vec![
                LeaseChange::Granted {
                    id: LeaseId::new(2),
                    ttl: ms(50),
                    expires_at: ts(60),
                },
                LeaseChange::KeptAlive {
                    id: LeaseId::new(2),
                    expires_at: ts(70),
                },
                LeaseChange::Ended {
                    id: LeaseId::new(1),
                },
            ],
        };
        #[rustfmt::skip]
        let expected: Vec<u8> = vec![
            2, 0, 1,                         // postcard, schema version 1
            3,                               // revision
            2,                               // two events
            0,                               //   put
            1, b'k', 1, b'v', 3, 3, 1, 1, 2, //     kv, under lease 2
            0,                               //     no prev
            1,                               //   delete
            1, b'd', 0, 0, 3, 0, 0,          //     kv of a deleted key
            1, 1, b'd', 1, b'x', 1, 2, 2, 0, //     prev
            3,                               // three lease changes
            0, 2, 50, 60,                    //   granted
            1, 2, 70,                        //   kept alive
            2, 1,                            //   ended
        ];
        assert_eq!(PostcardCodec.encode(&record, SCHEMA_V1).unwrap(), expected);
        assert_eq!(
            PostcardCodec
                .decode_as::<TxnRecord>(&expected, SCHEMA_V1)
                .unwrap(),
            record
        );
        assert_eq!(
            serde_json::to_string(&record.lease_changes).unwrap(),
            concat!(
                r#"[{"granted":{"id":2,"ttl":50,"expires_at":60}},"#,
                r#"{"kept-alive":{"id":2,"expires_at":70}},{"ended":{"id":1}}]"#
            )
        );
        assert_eq!(
            TxnRecord::default(),
            TxnRecord {
                revision: rev(0),
                events: vec![],
                lease_changes: vec![]
            }
        );
    }

    // -----------------------------------------------------------------
    // Snapshots
    // -----------------------------------------------------------------

    fn busy_state() -> MvccState {
        let mut state = MvccState::default();
        let lease = state.lease_grant(ms(100), ts(0)).unwrap();
        state.lease_grant(ms(7), ts(3)).unwrap();
        put(&mut state, b"a", b"1");
        run(
            &mut state,
            [Op::put_leased(b"b", b"\x00\xff", lease), Op::put(b"c", b"")],
        );
        run(&mut state, [Op::delete(b"a")]);
        put(&mut state, b"a", b"again");
        state.compact(rev(2)).unwrap();
        put(&mut state, b"c", b"3");
        state
    }

    #[test]
    fn a_snapshot_reads_back_as_the_same_state() {
        let state = busy_state();
        sound(&state);
        let bytes = state.snapshot_bytes().unwrap();
        assert_eq!(
            bytes[..3],
            [2, 0, 1],
            "a postcard envelope at schema version 1"
        );
        let back = MvccState::from_snapshot_bytes(&bytes).unwrap();
        assert_eq!(back, state);
        assert_eq!(
            back.snapshot_bytes().unwrap(),
            bytes,
            "one state, one encoding"
        );
        // And behaves the same from there.
        let (mut a, mut b) = (state, back);
        let txn = TxnRequest::when([]).then([Op::put(b"d", b"1"), Op::delete(b"c")]);
        assert_eq!(a.apply_txn(&txn).unwrap(), b.apply_txn(&txn).unwrap());
        assert_eq!(a.history(rev(3)).unwrap(), b.history(rev(3)).unwrap());
        // The empty store too.
        let empty = MvccState::default();
        assert_eq!(
            MvccState::from_snapshot_bytes(&empty.snapshot_bytes().unwrap()).unwrap(),
            empty
        );
    }

    #[test]
    fn a_damaged_snapshot_is_refused() {
        let bytes = busy_state().snapshot_bytes().unwrap();
        for len in 0..bytes.len() {
            assert!(
                matches!(
                    MvccState::from_snapshot_bytes(&bytes[..len]),
                    Err(StoreError::Codec(_))
                ),
                "a snapshot cut at {len} was read"
            );
        }
        let mut wrong_schema = bytes.clone();
        wrong_schema[2] = 2;
        assert!(matches!(
            MvccState::from_snapshot_bytes(&wrong_schema),
            Err(StoreError::Codec(text)) if text.starts_with("schema mismatch")
        ));
        let mut json = bytes;
        json[0] = 1;
        assert!(MvccState::from_snapshot_bytes(&json).is_err());
    }

    /// Each rule `check` keeps, broken once by hand: the snapshot of the
    /// broken state is refused, and the problem named.
    #[test]
    fn an_inconsistent_snapshot_is_refused() {
        type Break = fn(&mut MvccState);
        let cases: [(&str, Break); 12] = [
            ("compacted to", |s| s.compacted = rev(99)),
            ("next lease ID", |s| s.next_lease = 1),
            ("outside revisions", |s| s.revision = rev(1)),
            ("out of revision order", |s| {
                s.keys.get_mut(&b"c"[..]).unwrap().swap(0, 1)
            }),
            ("event position", |s| {
                s.keys.get_mut(&b"c"[..]).unwrap()[0].seq = 0
            }),
            ("start with a tombstone", |s| {
                let chain = s.keys.get_mut(&b"a"[..]).unwrap();
                chain.remove(1);
                chain.remove(0);
                chain.insert(
                    0,
                    Version {
                        revision: rev(3),
                        value: None,
                        create_revision: Revision::ZERO,
                        version: 0,
                        lease: None,
                        seq: 0,
                    },
                );
            }),
            ("which its past does not bear out", |s| {
                s.keys.get_mut(&b"c"[..]).unwrap()[1].version = 5
            }),
            ("lease 1 misses a key held under it: \"b\"", |s| {
                let lease = s.leases.get_mut(&LeaseId::new(1)).unwrap();
                lease.keys.insert(b"zz".to_vec());
                lease.keys.remove(&b"b"[..]);
            }),
            ("which the store does not hold", |s| {
                s.leases.remove(&LeaseId::new(1));
            }),
            ("ttl of zero", |s| {
                s.leases.get_mut(&LeaseId::new(2)).unwrap().ttl = DurationMs::ZERO
            }),
            ("has no versions", |s| {
                s.keys.insert(b"e".to_vec(), Vec::new());
            }),
            ("limits", |s| s.limits.max_txn_ops = 0),
        ];
        for (expected, break_it) in cases {
            let mut state = busy_state();
            break_it(&mut state);
            let problems = state.check();
            assert!(
                problems.iter().any(|problem| problem.contains(expected)),
                "{expected}: {problems:#?}"
            );
            let bytes = PostcardCodec.encode(&state, SCHEMA_V1).unwrap();
            match MvccState::from_snapshot_bytes(&bytes) {
                Err(StoreError::Codec(text)) => {
                    assert!(text.contains("inconsistent store state"), "{text}")
                }
                other => panic!("{expected}: accepted {other:?}"),
            }
        }
    }

    #[test]
    fn keys_out_of_order_in_a_snapshot_are_refused() {
        let state = busy_state();
        let mut value = serde_json::to_value(&state).unwrap();
        value["keys"].as_array_mut().unwrap().swap(0, 1);
        let err = serde_json::from_value::<MvccState>(value).unwrap_err();
        assert!(err.to_string().contains("out of order"), "{err}");
        // JSON carries a state too, byte strings as numbers.
        let json = serde_json::to_string(&state).unwrap();
        assert_eq!(serde_json::from_str::<MvccState>(&json).unwrap(), state);
    }
}
