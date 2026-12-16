//! Leader election: who may commit.
//!
//! Several engines may run against one store; only one of them, the
//! leader, commits what its cycles decide. An [`Elector`] is one
//! engine's part in that. It is synchronous and reads no clock: every
//! call that depends on time takes `now`.
//!
//! # How it works
//!
//! * The leader is whoever holds the key [`leader_key`], whose value is
//!   a [`LeaderRecord`]: the node and the **epoch** of its term.
//! * The key is put under a **lease**. A leader that stops renewing its
//!   lease loses the key when the lease is expired, by [`reap`], and
//!   another node can take it.
//! * [`Elector::try_acquire`] takes the key only if it is missing, in
//!   one transaction, so two nodes cannot both take it.
//! * The **epoch** of a term is the store revision of the transaction
//!   that took the key. Revisions only grow, so epochs do, and no two
//!   terms share one.
//! * Every commit of the leader carries [`Elector::fence_compare`]: it
//!   goes through only if the key still holds exactly this term's
//!   record. A leader that was deposed and has not noticed is refused
//!   by the store. That, and not anybody's clock, is what keeps two
//!   engines from both committing.
//!
//! ```
//! use std::sync::Arc;
//! use topsched_core::prelude::Timestamp;
//! use topsched_engine::config::LeaderConfig;
//! use topsched_engine::leader::{reap, Elector};
//! use topsched_store::{KvStore, MemoryStore};
//!
//! let store: Arc<dyn KvStore> = Arc::new(MemoryStore::default());
//! let config = LeaderConfig::default(); // a lease of 10 s
//! let mut a = Elector::new(store.clone(), "node-a", config.clone()).unwrap();
//! let mut b = Elector::new(store.clone(), "node-b", config).unwrap();
//!
//! let at = Timestamp::from_millis;
//! assert!(a.try_acquire(at(0)).unwrap().is_leader());
//! assert!(!b.try_acquire(at(1_000)).unwrap().is_leader());
//!
//! // `a` stops renewing. Once its lease is reaped, `b` gets in, at a
//! // later epoch, and `a`'s commits are refused.
//! reap(&store, at(10_000)).unwrap();
//! assert!(b.try_acquire(at(10_000)).unwrap().is_leader());
//! assert!(b.epoch().unwrap() > a.epoch().unwrap());
//! assert!(!a.keepalive(at(10_001)).unwrap().is_leader());
//! ```
//!
//! # What an elector believes and what is true
//!
//! [`Elector::state`] is what the elector last learned. It becomes a
//! follower when [`keepalive`](Elector::keepalive) finds the lease or
//! the key gone, when [`observe`](Elector::observe) is shown the key
//! changing hands, or when it steps down. Between those it may believe
//! it leads when it no longer does; [`Elector::is_leader_at`] also asks
//! whether the lease can still be alive, and the fence settles the rest.

use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use topsched_core::prelude::{Revision, Timestamp};
use topsched_store::codec::{Codec, JsonCodec, SCHEMA_V1};
use topsched_store::keys::{KeyKind, ROOT};
use topsched_store::txn::{Compare, Op, OpResult, TxnRequest};
use topsched_store::watch::{EventKind, WatchEvent};
use topsched_store::{KeyValue, KvStore, LeaseId, StoreError};

use crate::config::LeaderConfig;
use crate::{EngineError, Result};

/// The name of the election the engines of one store take part in: the
/// ID of the leader key.
pub const ELECTION: &str = "scheduler";

/// The key the leader holds: `/v1/leader/scheduler`.
#[must_use]
pub fn leader_key() -> Vec<u8> {
    format!("{ROOT}{}/{ELECTION}", KeyKind::Leader.segment()).into_bytes()
}

/// What the leader key holds: who leads, and in which term.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeaderRecord {
    /// The node that leads.
    pub node_id: String,
    /// The epoch of its term: the store revision of the transaction
    /// that took the key. Later terms have greater epochs.
    pub epoch: u64,
}

impl LeaderRecord {
    /// The record as the leader key holds it: JSON at
    /// [`SCHEMA_V1`]. The encoding is the same every time, which is
    /// what lets a commit be fenced by comparing the key's value.
    ///
    /// # Errors
    ///
    /// [`EngineError::Store`] if the record cannot be encoded.
    pub fn encode(&self) -> Result<Vec<u8>> {
        Ok(JsonCodec.encode(self, SCHEMA_V1)?)
    }

    /// Reads a record back from the value of the leader key.
    ///
    /// # Errors
    ///
    /// [`EngineError::Store`] if the bytes are not a record.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        Ok(JsonCodec.decode_as(bytes, SCHEMA_V1)?)
    }
}

/// What an [`Elector`] believes about itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeaderState {
    /// Another node leads, or nobody does.
    Follower,
    /// This node leads.
    Leader {
        /// The record it holds the leader key with.
        record: LeaderRecord,
        /// The lease the key is held under.
        lease: LeaseId,
        /// When the lease runs out unless it is renewed. At that time
        /// it is already over.
        lease_expires: Timestamp,
    },
}

impl LeaderState {
    /// Whether this is [`LeaderState::Leader`].
    #[must_use]
    pub fn is_leader(&self) -> bool {
        matches!(self, Self::Leader { .. })
    }

    /// The epoch of the term, when leading.
    #[must_use]
    pub fn epoch(&self) -> Option<u64> {
        match self {
            Self::Follower => None,
            Self::Leader { record, .. } => Some(record.epoch),
        }
    }
}

/// What a leader keeps beside its state.
#[derive(Clone, Debug)]
struct Term {
    /// The record as the key holds it.
    encoded: Vec<u8>,
    /// The revision of the write that put it there. Events at or
    /// before it are from before the term or the making of it.
    since: Revision,
}

/// One engine's part in the election. See the
/// [module documentation](self).
pub struct Elector {
    store: Arc<dyn KvStore>,
    node_id: String,
    config: LeaderConfig,
    key: Vec<u8>,
    state: LeaderState,
    term: Option<Term>,
    /// The leader record last seen in the key, ours or not.
    seen: Option<LeaderRecord>,
    /// The greatest epoch this elector has led with or seen.
    highest_epoch: u64,
}

impl fmt::Debug for Elector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Elector")
            .field("node_id", &self.node_id)
            .field("config", &self.config)
            .field("state", &self.state)
            .field("seen", &self.seen)
            .field("highest_epoch", &self.highest_epoch)
            .finish_non_exhaustive()
    }
}

fn is_lease_gone(error: &StoreError) -> bool {
    matches!(error, StoreError::LeaseNotFound(_))
}

impl Elector {
    /// An elector for node `node_id`, a follower to begin with.
    ///
    /// # Errors
    ///
    /// [`EngineError::Config`] if `node_id` is empty, or the lease
    /// would have no time to live.
    pub fn new(
        store: Arc<dyn KvStore>,
        node_id: impl Into<String>,
        config: LeaderConfig,
    ) -> Result<Self> {
        let node_id = node_id.into();
        if node_id.is_empty() {
            return Err(EngineError::Config("node_id: must not be empty".into()));
        }
        if config.ttl.as_millis() == 0 {
            return Err(EngineError::Config("leader.ttl: must be above zero".into()));
        }
        Ok(Self {
            store,
            node_id,
            config,
            key: leader_key(),
            state: LeaderState::Follower,
            term: None,
            seen: None,
            highest_epoch: 0,
        })
    }

    /// The node this elector stands for.
    #[must_use]
    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    /// What the elector believes: see the
    /// [module documentation](self#what-an-elector-believes-and-what-is-true).
    #[must_use]
    pub fn state(&self) -> &LeaderState {
        &self.state
    }

    /// The epoch of the term, when leading.
    #[must_use]
    pub fn epoch(&self) -> Option<u64> {
        self.state.epoch()
    }

    /// Whether the elector believes it leads and its lease has not run
    /// out by `now`. Past that time the lease may have been given up on
    /// by the store, and the node must not act as leader until a
    /// [`keepalive`](Self::keepalive) says otherwise.
    #[must_use]
    pub fn is_leader_at(&self, now: Timestamp) -> bool {
        match &self.state {
            LeaderState::Follower => false,
            LeaderState::Leader { lease_expires, .. } => now < *lease_expires,
        }
    }

    /// The leader record last seen in the key: this node's own, or
    /// another's that a failed [`try_acquire`](Self::try_acquire), a
    /// [`keepalive`](Self::keepalive) or an
    /// [`observe`](Self::observe)d event showed. `None` if the key was
    /// last seen missing, or never seen.
    #[must_use]
    pub fn last_seen(&self) -> Option<&LeaderRecord> {
        self.seen.as_ref()
    }

    /// The greatest epoch this elector has led with or seen.
    #[must_use]
    pub fn highest_epoch(&self) -> u64 {
        self.highest_epoch
    }

    fn see(&mut self, record: Option<LeaderRecord>) {
        if let Some(record) = &record {
            self.highest_epoch = self.highest_epoch.max(record.epoch);
        }
        self.seen = record;
    }

    fn follow(&mut self) {
        self.state = LeaderState::Follower;
        self.term = None;
    }

    /// Whether `kv` is the leader key as this term put it: our record,
    /// under our lease.
    fn holds_ours(&self, kv: Option<&KeyValue>) -> bool {
        match (&self.state, &self.term, kv) {
            (LeaderState::Leader { lease, .. }, Some(term), Some(kv)) => {
                kv.value == term.encoded && kv.lease == Some(*lease)
            }
            _ => false,
        }
    }

    /// Ends `lease`, which holds nothing of use. A lease the store no
    /// longer has is as good as ended.
    fn drop_lease(&self, lease: LeaseId) -> Result<()> {
        match self.store.lease_revoke(lease) {
            Ok(()) => Ok(()),
            Err(error) if is_lease_gone(&error) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    /// Tries to become the leader.
    ///
    /// Grants a lease of the configured TTL and, in one transaction,
    /// puts this node's [`LeaderRecord`] under it if the leader key is
    /// missing. The record's epoch is the store revision that
    /// transaction produces.
    ///
    /// If the key is held, or anything fails, the unused lease is
    /// revoked and the elector stays a follower. So it does if the
    /// lease is ended before it is used, which an engine with a clock
    /// far ahead of this one's can do.
    ///
    /// An elector that already leads does not take the key again: the
    /// call is then a [`keepalive`](Self::keepalive), and goes on to
    /// take the key only if that finds the leadership lost.
    ///
    /// # Errors
    ///
    /// [`EngineError::Store`] if the store fails. That another node
    /// leads is not an error: the state returned is
    /// [`LeaderState::Follower`].
    pub fn try_acquire(&mut self, now: Timestamp) -> Result<LeaderState> {
        if self.state.is_leader() {
            let state = self.keepalive(now)?;
            if state.is_leader() {
                return Ok(state);
            }
        }
        let lease = self.store.lease_grant(self.config.ttl, now)?;
        match self.acquire_under(lease, now) {
            Ok(true) => Ok(self.state.clone()),
            Ok(false) => {
                self.follow();
                self.drop_lease(lease)?;
                Ok(LeaderState::Follower)
            }
            // The lease was ended before it was used: by an engine
            // whose clock is so far ahead that the lease had, to it,
            // already run out. Nothing was taken, and nothing failed.
            Err(EngineError::Store(error)) if is_lease_gone(&error) => {
                self.follow();
                Ok(LeaderState::Follower)
            }
            Err(error) => {
                self.follow();
                // The first error is the one worth reporting.
                let _ = self.drop_lease(lease);
                Err(error)
            }
        }
    }

    /// Takes the key under `lease`. `Ok(false)` if it is held.
    fn acquire_under(&mut self, lease: LeaseId, now: Timestamp) -> Result<bool> {
        // The epoch is the revision the transaction will produce. That
        // is the one after the store's, unless somebody writes in
        // between; then the record is put right below.
        let predicted = self
            .store
            .current_revision()
            .checked_next()
            .ok_or_else(|| EngineError::Bootstrap("the store is at its last revision".into()))?;
        let mut record = LeaderRecord {
            node_id: self.node_id.clone(),
            epoch: predicted.get(),
        };
        let mut encoded = record.encode()?;
        let took = self.store.txn(
            TxnRequest::when([Compare::missing(self.key.clone())])
                .then([Op::put_leased(self.key.clone(), encoded.clone(), lease)])
                .otherwise([Op::get(self.key.clone())]),
        )?;
        if !took.succeeded {
            let holder = match took.results.first() {
                Some(OpResult::Get(Some(kv))) => LeaderRecord::decode(&kv.value).ok(),
                _ => None,
            };
            self.see(holder);
            return Ok(false);
        }
        let mut since = took.revision;
        if took.revision != predicted {
            // Somebody wrote between the prediction and the
            // transaction. The key is ours; say the right epoch in it,
            // unless it has been lost again already.
            record.epoch = took.revision.get();
            let right = record.encode()?;
            let fixed = self.store.txn(
                TxnRequest::when([Compare::value_is(self.key.clone(), encoded)])
                    .then([Op::put_leased(self.key.clone(), right.clone(), lease)]),
            )?;
            if !fixed.succeeded {
                self.see(None);
                return Ok(false);
            }
            encoded = right;
            since = fixed.revision;
        }
        let lease_expires = now.checked_add(self.config.ttl).ok_or_else(|| {
            EngineError::Config("leader.ttl: takes the lease past the end of time".into())
        })?;
        self.see(Some(record.clone()));
        self.term = Some(Term { encoded, since });
        self.state = LeaderState::Leader {
            record,
            lease,
            lease_expires,
        };
        Ok(true)
    }

    /// Renews the lease, as of `now`, and checks that the leader key
    /// still holds this term's record.
    ///
    /// The elector becomes a follower if the lease is gone, which
    /// includes a lease whose time ran out before `now` whether or not
    /// it has been reaped, or if the key is missing or holds anything
    /// else. A follower stays one.
    ///
    /// # Errors
    ///
    /// [`EngineError::Store`] if the store fails. The elector then
    /// still believes what it did, with the old expiry: a leader that
    /// cannot reach the store stops being one, by
    /// [`is_leader_at`](Self::is_leader_at), when its lease runs out.
    pub fn keepalive(&mut self, now: Timestamp) -> Result<LeaderState> {
        let LeaderState::Leader { lease, .. } = &self.state else {
            return Ok(LeaderState::Follower);
        };
        let lease = *lease;
        let expires = match self.store.lease_keepalive(lease, now) {
            Ok(expires) => expires,
            Err(error) if is_lease_gone(&error) => {
                self.follow();
                return Ok(LeaderState::Follower);
            }
            Err(error) => return Err(error.into()),
        };
        let kv = self.store.get(&self.key, None)?;
        if !self.holds_ours(kv.as_ref()) {
            // The lease lives and holds nothing of ours: the key was
            // deleted or overwritten. Nothing is left to lead with.
            self.see(kv.and_then(|kv| LeaderRecord::decode(&kv.value).ok()));
            self.follow();
            self.drop_lease(lease)?;
            return Ok(LeaderState::Follower);
        }
        if let LeaderState::Leader { lease_expires, .. } = &mut self.state {
            *lease_expires = expires;
        }
        Ok(self.state.clone())
    }

    /// Gives up the leadership: revokes the lease, which deletes the
    /// leader key, but only if the key still holds this term's record.
    /// The elector is a follower afterwards whatever the store says.
    ///
    /// A follower has nothing to give up. Neither has a leader that was
    /// deposed: its lease is gone or holds nothing, and the key, if
    /// there is one, is another's and is left alone.
    ///
    /// # Errors
    ///
    /// [`EngineError::Store`] if the store fails.
    pub fn step_down(&mut self) -> Result<()> {
        let LeaderState::Leader { lease, .. } = &self.state else {
            return Ok(());
        };
        let lease = *lease;
        let held = self.store.get(&self.key, None);
        let ours = matches!(&held, Ok(kv) if self.holds_ours(kv.as_ref()));
        self.follow();
        if ours {
            self.see(None);
            // If the lease ran out and was reaped just now, the key is
            // gone with it, which is what was wanted.
            self.drop_lease(lease)?;
        }
        held.map(|_| ()).map_err(EngineError::from)
    }

    /// When leading, the condition every commit of this term carries:
    /// the leader key's value is this term's record. `None` for a
    /// follower, who may not commit.
    ///
    /// A transaction with this compare is refused by the store once the
    /// key is gone or another's, whatever this elector believes.
    #[must_use]
    pub fn fence_compare(&self) -> Option<Compare> {
        self.term
            .as_ref()
            .filter(|_| self.state.is_leader())
            .map(|term| Compare::value_is(self.key.clone(), term.encoded.clone()))
    }

    /// Takes in a watch event. Events on other keys are ignored.
    ///
    /// A leader that is shown the leader key deleted, or put with
    /// anything but its own record under its own lease, has been
    /// deposed and becomes a follower. Events from before the term
    /// began, which a watch may still deliver after it has, change
    /// nothing. No event makes a follower a leader: only
    /// [`try_acquire`](Self::try_acquire) does.
    pub fn observe(&mut self, event: &WatchEvent) {
        if event.key() != self.key.as_slice() {
            return;
        }
        if let Some(term) = &self.term {
            if event.kv.mod_revision <= term.since {
                return;
            }
        }
        match event.kind {
            EventKind::Delete => {
                self.see(None);
                self.follow();
            }
            EventKind::Put => {
                let ours = self.holds_ours(Some(&event.kv));
                self.see(LeaderRecord::decode(&event.kv.value).ok());
                if !ours {
                    self.follow();
                }
            }
        }
    }
}

/// Ends every lease that has run out by `now`, deleting its keys: a
/// leader that stopped renewing loses the leader key here.
///
/// Every node runs this periodically, follower or leader: the store
/// reads no clock, so somebody has to tell it the time. Returns the
/// leases ended.
///
/// # Errors
///
/// [`EngineError::Store`] if the store fails.
pub fn reap<S: KvStore + ?Sized>(store: &S, now: Timestamp) -> Result<Vec<LeaseId>> {
    Ok(store.expire_leases(now)?)
}
