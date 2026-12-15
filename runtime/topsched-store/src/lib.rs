//! The cluster state store of the topsched scheduler.
//!
//! A small, versioned key-value store modelled on etcd. It holds what
//! the runtime must not lose: workloads, allocations, reservations,
//! health records, queues, policies and leader leases. The scheduling
//! core never sees it; the engine reads a snapshot out of it, runs a
//! cycle and writes the cycle's decisions back, one transaction per
//! commit unit.
//!
//! # What the store offers
//!
//! * **Multi-version concurrency control.** Every committed transaction
//!   that writes gets the next global [`Revision`]. A read may ask for a
//!   past revision until that revision is compacted.
//! * **Atomic compare-and-swap.** A [`TxnRequest`] checks its
//!   [`Compare`]s and applies one of two lists of [`Op`]s, all at one
//!   revision.
//! * **Prefix watches** that can resume from a revision. All writes of
//!   one transaction reach a watcher as one response.
//! * **Leases.** A key put under a [`LeaseId`] is deleted when the lease
//!   expires.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`keys`] | [`Key`] and [`KeyKind`]: the typed schema of the keys, and the bounds of a prefix scan. |
//! | [`codec`] | [`Envelope`], [`Codec`] and its implementations: how typed values become bytes and back. |
//! | [`txn`] | [`TxnRequest`], [`Compare`], [`Op`] and [`TxnResponse`]: what a transaction asks and answers. |
//! | [`watch`] | [`WatchEvent`], [`WatchResponse`], [`WatchStream`] and the [`WatchHub`] every backend sends through. |
//! | [`traits`] | [`KvStore`], the contract of every backend, and [`TypedStore`], typed reads and writes over it. |
//! | [`mvcc`] | [`MvccState`]: the versions, leases, history and snapshots behind every backend. |
//! | [`memory`] | [`MemoryStore`]: the in-memory backend, for tests and simulation. |
//! | `redb` | `RedbStore`: the persistent, single-node backend. Behind the `redb` feature. |
//!
//! # Backends
//!
//! Both backends are one [`MvccState`], which holds the store's whole
//! meaning, with a [`WatchHub`] beside it; they differ in what is under
//! it, and answer alike. `tests/conformance.rs` holds them to that, one
//! behaviour at a time.
//!
//! * [`MemoryStore`] has nothing under it. It is for tests and for the
//!   simulator, and can be saved to bytes and started from them.
//! * `RedbStore`, behind the `redb` feature, writes every change to a
//!   redb database file before it shows it to anyone, and recovers its
//!   state from that file when it is opened. It is for one node.
//!
//! ```
//! use topsched_store::txn::{Op, TxnRequest};
//! use topsched_store::{KvStore, MemoryStore, Revision};
//!
//! let store = MemoryStore::default();
//! let mut watch = store.watch(b"/v1/queue/", Revision::new(1)).unwrap();
//!
//! // Only if nobody has made the queue yet.
//! let made = store.txn(TxnRequest::put_if_missing("/v1/queue/training", "spec")).unwrap();
//! assert!(made.succeeded);
//! assert_eq!(made.revision, Revision::new(1));
//! let again = store.txn(TxnRequest::put_if_missing("/v1/queue/training", "other")).unwrap();
//! assert!(!again.succeeded);
//!
//! // The watcher was told of the one write, and reads see it.
//! let told = watch.try_next().unwrap().unwrap();
//! assert_eq!(told.events[0].kv.value, b"spec");
//! assert!(watch.try_next().is_none());
//! let read = store.txn(TxnRequest::when([]).then([Op::get("/v1/queue/training")])).unwrap();
//! assert_eq!(read.revision, Revision::new(1));
//! ```
//!
//! # Conventions
//!
//! * **No clock.** Nothing in this crate reads the time. Whatever depends
//!   on time takes `now` as a
//!   [`Timestamp`](topsched_model::ids::Timestamp), and a lease expires
//!   only when the store is told to expire leases as of a time.
//! * **Keys are byte strings** ordered lexicographically. The store does
//!   not require them to follow the schema of [`keys`]; the runtime's
//!   keys all do.
//! * **Values are opaque bytes.** The typed layer encodes and decodes
//!   them with a [`Codec`].
//! * **Revisions** are the model's [`Revision`]. Revision zero is the
//!   empty store before its first write.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use core::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use topsched_model;
pub use topsched_model::ids::Revision;

pub mod keys;

pub mod codec;

pub mod txn;

pub mod watch;

pub mod traits;

pub mod mvcc;

pub mod memory;

#[cfg(feature = "redb")]
pub mod redb;

pub use crate::codec::{AnyCodec, Codec, Envelope, Format, JsonCodec, PostcardCodec, SCHEMA_V1};
pub use crate::keys::{Key, KeyKind};
pub use crate::memory::MemoryStore;
pub use crate::mvcc::{Lease, LeaseChange, LeaseExpiry, MvccState, TxnRecord, Version};
#[cfg(feature = "redb")]
pub use crate::redb::{RedbConfig, RedbStats, RedbStore};
pub use crate::traits::{CasOutcome, KvStore, RangePage, TypedStore, Versioned};
pub use crate::txn::{CmpOp, Compare, CompareTarget, Op, OpResult, TxnRequest, TxnResponse};
pub use crate::watch::{EventKind, WatchEvent, WatchHub, WatchId, WatchResponse, WatchStream};

/// Why the store refused a request or could not answer it.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum StoreError {
    /// A key is empty, too long or does not follow the schema; says
    /// which and why.
    #[error("invalid key: {0}")]
    KeyInvalid(String),

    /// A value is larger than the store accepts.
    #[error("value of {size} bytes exceeds the limit of {max} bytes")]
    ValueTooLarge {
        /// The size of the value, in bytes.
        size: usize,
        /// [`StoreLimits::max_value_bytes`].
        max: usize,
    },

    /// A transaction has more compares and operations than the store
    /// accepts.
    #[error("transaction of {ops} operations exceeds the limit of {max}")]
    TxnTooLarge {
        /// The compares and the operations of both branches, together.
        ops: usize,
        /// [`StoreLimits::max_txn_ops`].
        max: usize,
    },

    /// A transaction carries more bytes of keys and values than the
    /// store accepts.
    #[error("request of {size} bytes exceeds the limit of {max} bytes")]
    RequestTooLarge {
        /// The bytes of every key, prefix and value of the request.
        size: usize,
        /// [`StoreLimits::max_txn_bytes`].
        max: usize,
    },

    /// A request, or the limits themselves, make no sense as given:
    /// a range without a limit or with one above the maximum, a key
    /// written twice by one transaction, a limit of zero. Says what.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// A read asked for a revision that has been compacted away.
    #[error("revision {requested} has been compacted; the store is compacted to {compacted}")]
    Compacted {
        /// The revision asked for.
        requested: Revision,
        /// The revision the store was compacted to.
        compacted: Revision,
    },

    /// A read asked for a revision the store has not reached.
    #[error("revision {requested} is in the future; the store is at {current}")]
    FutureRevision {
        /// The revision asked for.
        requested: Revision,
        /// The store's revision.
        current: Revision,
    },

    /// A lease was named that does not exist or has expired.
    #[error("lease {0} not found")]
    LeaseNotFound(LeaseId),

    /// A value could not be encoded or decoded; says why.
    #[error("codec: {0}")]
    Codec(String),

    /// The backend failed; holds its own account of it.
    #[error("backend: {0}")]
    Backend(String),

    /// The watch was closed: by the store, or because the watcher fell
    /// too far behind.
    #[error("watch closed")]
    WatchClosed,
}

/// The result of a store operation.
pub type Result<T> = core::result::Result<T, StoreError>;

/// The ID of a lease.
///
/// Keys put under a lease are deleted when it expires.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LeaseId(u64);

impl LeaseId {
    /// Wraps a raw value.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the raw value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for LeaseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// A key with its value and what the store knows about it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyValue {
    /// The key.
    pub key: Vec<u8>,
    /// The value, as it was put.
    pub value: Vec<u8>,
    /// The revision of the transaction that created the key. A key that
    /// is deleted and put again is created anew.
    pub create_revision: Revision,
    /// The revision of the transaction that last wrote the key.
    pub mod_revision: Revision,
    /// How many times the key has been written since it was created,
    /// from 1.
    pub version: u64,
    /// The lease the key is held under, if any.
    pub lease: Option<LeaseId>,
}

/// The sizes the store accepts.
///
/// Deserialization fills in missing fields from [`Default`]. The fields
/// are public, so a value built or changed by hand should be checked
/// with [`validate`](Self::validate).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StoreLimits {
    /// The longest key or prefix, in bytes. Default 1 024.
    pub max_key_bytes: usize,
    /// The largest value, in bytes. Default 1 048 576: one mebibyte.
    pub max_value_bytes: usize,
    /// The most compares and operations, of both branches together,
    /// in one transaction. Default 10 000.
    pub max_txn_ops: usize,
    /// The most bytes of keys, prefixes and values in one transaction.
    /// Default 16 777 216: sixteen mebibytes.
    pub max_txn_bytes: usize,
    /// The most keys one range read may ask for. Default 10 000.
    pub max_range_limit: u32,
}

impl Default for StoreLimits {
    fn default() -> Self {
        Self {
            max_key_bytes: 1_024,
            max_value_bytes: 1_048_576,
            max_txn_ops: 10_000,
            max_txn_bytes: 16_777_216,
            max_range_limit: 10_000,
        }
    }
}

impl StoreLimits {
    /// Checks that every limit is above zero and that one transaction
    /// has room for the largest key with the largest value.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::InvalidArgument`] naming the first
    /// offending field.
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("max_key_bytes", self.max_key_bytes),
            ("max_value_bytes", self.max_value_bytes),
            ("max_txn_ops", self.max_txn_ops),
            ("max_txn_bytes", self.max_txn_bytes),
            ("max_range_limit", self.max_range_limit as usize),
        ];
        for (field, value) in fields {
            if value == 0 {
                return Err(StoreError::InvalidArgument(format!(
                    "{field} must be above zero"
                )));
            }
        }
        let largest_put = self.max_key_bytes.saturating_add(self.max_value_bytes);
        if self.max_txn_bytes < largest_put {
            return Err(StoreError::InvalidArgument(format!(
                "max_txn_bytes must be at least max_key_bytes + max_value_bytes \
                 ({largest_put}), got {}",
                self.max_txn_bytes
            )));
        }
        Ok(())
    }
}

/// Renders a key for an error message: as text where it is text, with
/// other bytes escaped, and cut short if it is long.
pub(crate) fn show_key(key: &[u8]) -> String {
    const MAX_SHOWN: usize = 64;
    let shown = &key[..key.len().min(MAX_SHOWN)];
    let mut text = String::with_capacity(shown.len() + 2);
    text.push('"');
    for chunk in shown.utf8_chunks() {
        for ch in chunk.valid().chars() {
            text.extend(ch.escape_debug());
        }
        for byte in chunk.invalid() {
            text.push_str(&format!("\\x{byte:02x}"));
        }
    }
    text.push('"');
    if key.len() > MAX_SHOWN {
        text.push_str(&format!("… ({} bytes)", key.len()));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_limits_are_the_documented_ones_and_valid() {
        let limits = StoreLimits::default();
        assert_eq!(limits.max_key_bytes, 1_024);
        assert_eq!(limits.max_value_bytes, 1_048_576);
        assert_eq!(limits.max_txn_ops, 10_000);
        assert_eq!(limits.max_txn_bytes, 16_777_216);
        assert_eq!(limits.max_range_limit, 10_000);
        limits.validate().unwrap();
    }

    #[test]
    fn a_limit_of_zero_is_refused_and_named() {
        type Zero = fn(&mut StoreLimits);
        let cases: [(&str, Zero); 5] = [
            ("max_key_bytes", |l| l.max_key_bytes = 0),
            ("max_value_bytes", |l| l.max_value_bytes = 0),
            ("max_txn_ops", |l| l.max_txn_ops = 0),
            ("max_txn_bytes", |l| l.max_txn_bytes = 0),
            ("max_range_limit", |l| l.max_range_limit = 0),
        ];
        for (field, zero) in cases {
            let mut limits = StoreLimits::default();
            zero(&mut limits);
            match limits.validate() {
                Err(StoreError::InvalidArgument(text)) => {
                    assert_eq!(text, format!("{field} must be above zero"));
                }
                other => panic!("{field}: {other:?}"),
            }
        }
    }

    #[test]
    fn a_transaction_must_have_room_for_the_largest_put() {
        let exact = StoreLimits {
            max_key_bytes: 10,
            max_value_bytes: 90,
            max_txn_bytes: 100,
            ..StoreLimits::default()
        };
        exact.validate().unwrap();
        let short = StoreLimits {
            max_txn_bytes: 99,
            ..exact
        };
        assert!(matches!(
            short.validate(),
            Err(StoreError::InvalidArgument(text)) if text.contains("max_txn_bytes")
        ));
        // Limits that would overflow when added are still judged.
        let huge = StoreLimits {
            max_key_bytes: usize::MAX,
            max_value_bytes: usize::MAX,
            max_txn_bytes: usize::MAX,
            ..StoreLimits::default()
        };
        huge.validate().unwrap();
    }

    #[test]
    fn limits_deserialize_with_defaults_and_refuse_unknown_fields() {
        let limits: StoreLimits = serde_json::from_str(r#"{"max_txn_ops": 7}"#).unwrap();
        assert_eq!(
            limits,
            StoreLimits {
                max_txn_ops: 7,
                ..StoreLimits::default()
            }
        );
        assert!(serde_json::from_str::<StoreLimits>(r#"{"max_ops": 7}"#).is_err());
        let json = serde_json::to_string(&StoreLimits::default()).unwrap();
        assert_eq!(
            json,
            r#"{"max_key_bytes":1024,"max_value_bytes":1048576,"max_txn_ops":10000,"max_txn_bytes":16777216,"max_range_limit":10000}"#
        );
        assert_eq!(
            serde_json::from_str::<StoreLimits>(&json).unwrap(),
            limits_default()
        );
    }

    fn limits_default() -> StoreLimits {
        StoreLimits::default()
    }

    #[test]
    fn lease_ids_are_plain_numbers() {
        let lease = LeaseId::new(42);
        assert_eq!(lease.get(), 42);
        assert_eq!(lease.to_string(), "42");
        assert_eq!(serde_json::to_string(&lease).unwrap(), "42");
        assert_eq!(serde_json::from_str::<LeaseId>("42").unwrap(), lease);
        assert!(LeaseId::new(1) < LeaseId::new(2));
    }

    #[test]
    fn errors_say_what_went_wrong() {
        let cases = [
            (StoreError::KeyInvalid("empty".into()), "invalid key: empty"),
            (
                StoreError::ValueTooLarge { size: 9, max: 8 },
                "value of 9 bytes exceeds the limit of 8 bytes",
            ),
            (
                StoreError::TxnTooLarge { ops: 3, max: 2 },
                "transaction of 3 operations exceeds the limit of 2",
            ),
            (
                StoreError::RequestTooLarge { size: 5, max: 4 },
                "request of 5 bytes exceeds the limit of 4 bytes",
            ),
            (
                StoreError::InvalidArgument("x".into()),
                "invalid argument: x",
            ),
            (
                StoreError::Compacted {
                    requested: Revision::new(3),
                    compacted: Revision::new(5),
                },
                "revision 3 has been compacted; the store is compacted to 5",
            ),
            (
                StoreError::FutureRevision {
                    requested: Revision::new(9),
                    current: Revision::new(5),
                },
                "revision 9 is in the future; the store is at 5",
            ),
            (
                StoreError::LeaseNotFound(LeaseId::new(7)),
                "lease 7 not found",
            ),
            (StoreError::Codec("bad".into()), "codec: bad"),
            (StoreError::Backend("disk".into()), "backend: disk"),
            (StoreError::WatchClosed, "watch closed"),
        ];
        for (error, text) in cases {
            assert_eq!(error.to_string(), text);
        }
    }

    #[test]
    fn keys_are_shown_escaped_and_cut_short() {
        assert_eq!(show_key(b"/v1/queue/a"), r#""/v1/queue/a""#);
        assert_eq!(show_key(b"a\n\xff\"b"), r#""a\n\xff\"b""#);
        assert_eq!(show_key(b""), r#""""#);
        let long = vec![b'k'; 500];
        let shown = show_key(&long);
        assert!(shown.ends_with("… (500 bytes)"), "{shown}");
        assert!(shown.len() < 100);
    }
}
