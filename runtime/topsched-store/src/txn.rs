//! What a transaction asks and what it answers.
//!
//! A [`TxnRequest`] is the store's one way to write, and its way to
//! read several keys at one revision:
//!
//! ```text
//! if   every Compare holds
//! then apply the success operations
//! else apply the failure operations
//! ```
//!
//! The compares are judged and the chosen operations applied as one
//! step. Nothing another transaction does falls in between, and all the
//! writes become visible together, at one new revision, and reach
//! watchers as one response. A transaction that writes nothing leaves
//! the revision where it was.
//!
//! ```
//! use topsched_store::keys::Key;
//! use topsched_store::txn::{Compare, Op, TxnRequest};
//! use topsched_store::StoreLimits;
//!
//! // Take the leadership if nobody holds it; otherwise see who does.
//! let key = Key::leader("scheduler").unwrap();
//! let txn = TxnRequest::when([Compare::missing(&key)])
//!     .then([Op::put(&key, b"node-a".to_vec())])
//!     .otherwise([Op::get(&key)]);
//! txn.validate(&StoreLimits::default()).unwrap();
//! ```
//!
//! # What a request must keep to
//!
//! [`TxnRequest::validate`] checks a request against the
//! [`StoreLimits`] before the store looks at it:
//!
//! * every key is 1 to `max_key_bytes` long; a prefix may be empty,
//!   which means every key, except in a delete;
//! * every value, and every value compared against, is at most
//!   `max_value_bytes`;
//! * a range asks for 1 to `max_range_limit` keys;
//! * the compares and the operations of both branches are together at
//!   most `max_txn_ops`, and their keys, prefixes and values at most
//!   `max_txn_bytes`;
//! * a branch writes no key twice: no two of its puts and deletes name
//!   one key, and none of them falls under a prefix it deletes. A key
//!   has one value at a revision, so two writes of it in one
//!   transaction would have no meaning.

use serde::{Deserialize, Serialize};

use crate::{show_key, KeyValue, LeaseId, Result, Revision, StoreError, StoreLimits};

/// How two values are compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CmpOp {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Less than.
    Lt,
    /// Greater than.
    Gt,
}

impl CmpOp {
    /// Every operator, in declaration order.
    pub const ALL: [Self; 4] = [Self::Eq, Self::Ne, Self::Lt, Self::Gt];

    /// Whether `stored <op> given` holds.
    #[must_use]
    pub fn holds<T: Ord + ?Sized>(self, stored: &T, given: &T) -> bool {
        match self {
            Self::Eq => stored == given,
            Self::Ne => stored != given,
            Self::Lt => stored < given,
            Self::Gt => stored > given,
        }
    }
}

/// What about a key a [`Compare`] checks.
///
/// Each reads as `stored <op> given`: `ModRevision(CmpOp::Lt, r)` holds
/// if the key was last written before revision `r`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompareTarget {
    /// The key exists.
    Exists,
    /// The key does not exist.
    Missing,
    /// The revision the key was last written at. Zero for a key that
    /// does not exist.
    ModRevision(CmpOp, Revision),
    /// The revision the key was created at. Zero for a key that does
    /// not exist.
    CreateRevision(CmpOp, Revision),
    /// How many times the key has been written since it was created.
    /// Zero for a key that does not exist.
    Version(CmpOp, u64),
    /// The key's value, compared as bytes. Never holds for a key that
    /// does not exist, whatever the operator: there is no value to
    /// compare.
    Value(CmpOp, Vec<u8>),
    /// The lease the key is held under: this one, or none. A key that
    /// does not exist is held under none.
    Lease(Option<LeaseId>),
}

/// One condition of a transaction: a key and what must be true of it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Compare {
    /// The key the condition is about.
    pub key: Vec<u8>,
    /// What must be true of it.
    pub target: CompareTarget,
}

impl Compare {
    /// A condition on `key`.
    pub fn new(key: impl Into<Vec<u8>>, target: CompareTarget) -> Self {
        Self {
            key: key.into(),
            target,
        }
    }

    /// `key` exists.
    pub fn exists(key: impl Into<Vec<u8>>) -> Self {
        Self::new(key, CompareTarget::Exists)
    }

    /// `key` does not exist.
    pub fn missing(key: impl Into<Vec<u8>>) -> Self {
        Self::new(key, CompareTarget::Missing)
    }

    /// `key` was last written at exactly `revision`: nobody has written
    /// it since it was read there.
    pub fn unchanged_since(key: impl Into<Vec<u8>>, revision: Revision) -> Self {
        Self::new(key, CompareTarget::ModRevision(CmpOp::Eq, revision))
    }

    /// `key` holds exactly `value`.
    pub fn value_is(key: impl Into<Vec<u8>>, value: impl Into<Vec<u8>>) -> Self {
        Self::new(key, CompareTarget::Value(CmpOp::Eq, value.into()))
    }

    /// Whether the condition holds, given what the store has under
    /// [`key`](Self::key): `current`, or `None` if the key does not
    /// exist.
    ///
    /// This is the one definition of what a compare means; every
    /// backend judges by it.
    #[must_use]
    pub fn holds(&self, current: Option<&KeyValue>) -> bool {
        debug_assert!(
            current.is_none_or(|kv| kv.key == self.key),
            "judged against another key"
        );
        match &self.target {
            CompareTarget::Exists => current.is_some(),
            CompareTarget::Missing => current.is_none(),
            CompareTarget::ModRevision(op, given) => {
                let stored = current.map_or(Revision::ZERO, |kv| kv.mod_revision);
                op.holds(&stored, given)
            }
            CompareTarget::CreateRevision(op, given) => {
                let stored = current.map_or(Revision::ZERO, |kv| kv.create_revision);
                op.holds(&stored, given)
            }
            CompareTarget::Version(op, given) => {
                let stored = current.map_or(0, |kv| kv.version);
                op.holds(&stored, given)
            }
            CompareTarget::Value(op, given) => {
                current.is_some_and(|kv| op.holds(kv.value.as_slice(), given.as_slice()))
            }
            CompareTarget::Lease(given) => current.and_then(|kv| kv.lease) == *given,
        }
    }
}

/// One operation of a transaction.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Op {
    /// Writes `value` under `key`, creating the key or replacing its
    /// value.
    Put {
        /// The key to write.
        key: Vec<u8>,
        /// The value to write.
        value: Vec<u8>,
        /// The lease to hold the key under. The key is deleted when the
        /// lease expires. `None` holds it under no lease, also if it
        /// was under one before.
        lease: Option<LeaseId>,
        /// Whether to return what the key held before.
        prev_kv: bool,
    },
    /// Deletes `key`, if it exists.
    Delete {
        /// The key to delete.
        key: Vec<u8>,
        /// Whether to return what the key held.
        prev_kv: bool,
    },
    /// Deletes every key that starts with `prefix`.
    DeletePrefix {
        /// What the keys to delete start with. Not empty.
        prefix: Vec<u8>,
        /// Whether to return what the keys held.
        prev_kv: bool,
    },
    /// Reads `key`.
    Get {
        /// The key to read.
        key: Vec<u8>,
    },
    /// Reads the first `limit` keys that start with `prefix`, in key
    /// order.
    Range {
        /// What the keys to read start with. Empty for every key.
        prefix: Vec<u8>,
        /// The most keys to return: 1 to
        /// [`StoreLimits::max_range_limit`]. A result of exactly this
        /// many may have been cut short; read on from after its last
        /// key.
        limit: u32,
    },
}

impl Op {
    /// Puts `value` under `key`, under no lease.
    pub fn put(key: impl Into<Vec<u8>>, value: impl Into<Vec<u8>>) -> Self {
        Self::Put {
            key: key.into(),
            value: value.into(),
            lease: None,
            prev_kv: false,
        }
    }

    /// Puts `value` under `key`, held under `lease`.
    pub fn put_leased(key: impl Into<Vec<u8>>, value: impl Into<Vec<u8>>, lease: LeaseId) -> Self {
        Self::Put {
            key: key.into(),
            value: value.into(),
            lease: Some(lease),
            prev_kv: false,
        }
    }

    /// Deletes `key`.
    pub fn delete(key: impl Into<Vec<u8>>) -> Self {
        Self::Delete {
            key: key.into(),
            prev_kv: false,
        }
    }

    /// Deletes every key that starts with `prefix`.
    pub fn delete_prefix(prefix: impl Into<Vec<u8>>) -> Self {
        Self::DeletePrefix {
            prefix: prefix.into(),
            prev_kv: false,
        }
    }

    /// Reads `key`.
    pub fn get(key: impl Into<Vec<u8>>) -> Self {
        Self::Get { key: key.into() }
    }

    /// Reads the first `limit` keys that start with `prefix`.
    pub fn range(prefix: impl Into<Vec<u8>>, limit: u32) -> Self {
        Self::Range {
            prefix: prefix.into(),
            limit,
        }
    }

    /// The same operation, asking for what it replaces or deletes to be
    /// returned. Reads are left as they are.
    #[must_use]
    pub fn with_prev_kv(mut self) -> Self {
        match &mut self {
            Self::Put { prev_kv, .. }
            | Self::Delete { prev_kv, .. }
            | Self::DeletePrefix { prev_kv, .. } => *prev_kv = true,
            Self::Get { .. } | Self::Range { .. } => {}
        }
        self
    }

    /// Whether the operation changes the store.
    #[must_use]
    pub fn is_write(&self) -> bool {
        match self {
            Self::Put { .. } | Self::Delete { .. } | Self::DeletePrefix { .. } => true,
            Self::Get { .. } | Self::Range { .. } => false,
        }
    }

    /// The operation's name: `put`, `delete`, `delete-prefix`, `get` or
    /// `range`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Put { .. } => "put",
            Self::Delete { .. } => "delete",
            Self::DeletePrefix { .. } => "delete-prefix",
            Self::Get { .. } => "get",
            Self::Range { .. } => "range",
        }
    }

    /// The bytes of the operation's key or prefix and of its value.
    fn byte_size(&self) -> usize {
        match self {
            Self::Put { key, value, .. } => key.len().saturating_add(value.len()),
            Self::Delete { key, .. } | Self::Get { key } => key.len(),
            Self::DeletePrefix { prefix, .. } | Self::Range { prefix, .. } => prefix.len(),
        }
    }
}

/// A transaction. See the [module documentation](self).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TxnRequest {
    /// The conditions. With none, the success branch is taken.
    pub compares: Vec<Compare>,
    /// What to do if every condition holds.
    pub success: Vec<Op>,
    /// What to do if one does not.
    pub failure: Vec<Op>,
}

fn invalid_key(what: &str, why: impl core::fmt::Display) -> StoreError {
    StoreError::KeyInvalid(format!("{what}: {why}"))
}

/// Checks a key: 1 to `max_key_bytes` bytes.
pub(crate) fn check_key(what: &str, key: &[u8], limits: &StoreLimits) -> Result<()> {
    if key.is_empty() {
        return Err(invalid_key(what, "the key is empty"));
    }
    check_key_len(what, "key", key, limits)
}

pub(crate) fn check_key_len(
    what: &str,
    noun: &str,
    key: &[u8],
    limits: &StoreLimits,
) -> Result<()> {
    if key.len() > limits.max_key_bytes {
        return Err(invalid_key(
            what,
            format_args!(
                "the {noun} {} of {} bytes exceeds the limit of {} bytes",
                show_key(key),
                key.len(),
                limits.max_key_bytes
            ),
        ));
    }
    Ok(())
}

fn check_value(value: &[u8], limits: &StoreLimits) -> Result<()> {
    if value.len() > limits.max_value_bytes {
        return Err(StoreError::ValueTooLarge {
            size: value.len(),
            max: limits.max_value_bytes,
        });
    }
    Ok(())
}

/// Checks that the writes of one branch name no key twice.
fn check_writes(branch: &str, ops: &[Op]) -> Result<()> {
    let mut keys: Vec<&[u8]> = Vec::new();
    let mut prefixes: Vec<&[u8]> = Vec::new();
    for op in ops {
        match op {
            Op::Put { key, .. } | Op::Delete { key, .. } => keys.push(key),
            Op::DeletePrefix { prefix, .. } => prefixes.push(prefix),
            Op::Get { .. } | Op::Range { .. } => {}
        }
    }
    let twice = |what: core::fmt::Arguments<'_>| {
        Err(StoreError::InvalidArgument(format!(
            "the {branch} branch writes a key twice: {what}"
        )))
    };
    keys.sort_unstable();
    if let Some(pair) = keys.windows(2).find(|pair| pair[0] == pair[1]) {
        return twice(format_args!(
            "{} is put or deleted more than once",
            show_key(pair[0])
        ));
    }
    // If one prefix starts with another, so does the one sorted right
    // after that other: everything between the two does.
    prefixes.sort_unstable();
    if let Some(pair) = prefixes
        .windows(2)
        .find(|pair| pair[1].starts_with(pair[0]))
    {
        return twice(format_args!(
            "the deleted prefix {} covers the deleted prefix {}",
            show_key(pair[0]),
            show_key(pair[1])
        ));
    }
    // No prefix starts with another now, so the only one a key can fall
    // under is the greatest that is not above the key.
    for key in keys {
        let below = prefixes.partition_point(|prefix| *prefix <= key);
        if let Some(prefix) = below.checked_sub(1).map(|index| prefixes[index]) {
            if key.starts_with(prefix) {
                return twice(format_args!(
                    "{} is written and is under the deleted prefix {}",
                    show_key(key),
                    show_key(prefix)
                ));
            }
        }
    }
    Ok(())
}

impl TxnRequest {
    /// A transaction with these conditions and nothing to do yet.
    /// Follow with [`then`](Self::then) and
    /// [`otherwise`](Self::otherwise).
    pub fn when(compares: impl IntoIterator<Item = Compare>) -> Self {
        Self {
            compares: compares.into_iter().collect(),
            success: Vec::new(),
            failure: Vec::new(),
        }
    }

    /// Adds `ops` to what is done if every condition holds.
    #[must_use]
    pub fn then(mut self, ops: impl IntoIterator<Item = Op>) -> Self {
        self.success.extend(ops);
        self
    }

    /// Adds `ops` to what is done if a condition does not hold.
    #[must_use]
    pub fn otherwise(mut self, ops: impl IntoIterator<Item = Op>) -> Self {
        self.failure.extend(ops);
        self
    }

    /// Puts `value` under `key` if the key does not exist, and does
    /// nothing if it does. The response's `succeeded` says which.
    pub fn put_if_missing(key: impl Into<Vec<u8>>, value: impl Into<Vec<u8>>) -> Self {
        let key = key.into();
        Self::when([Compare::missing(key.clone())]).then([Op::put(key, value)])
    }

    /// How much there is to the transaction: its compares and the
    /// operations of both branches. What
    /// [`StoreLimits::max_txn_ops`] bounds.
    #[must_use]
    pub fn op_count(&self) -> usize {
        self.compares
            .len()
            .saturating_add(self.success.len())
            .saturating_add(self.failure.len())
    }

    /// The bytes of every key, prefix and value in the transaction,
    /// those compared against included. What
    /// [`StoreLimits::max_txn_bytes`] bounds.
    #[must_use]
    pub fn byte_size(&self) -> usize {
        let compares = self.compares.iter().map(|compare| {
            let value = match &compare.target {
                CompareTarget::Value(_, value) => value.len(),
                _ => 0,
            };
            compare.key.len().saturating_add(value)
        });
        let ops = self.success.iter().chain(&self.failure).map(Op::byte_size);
        compares
            .chain(ops)
            .fold(0usize, |total, size| total.saturating_add(size))
    }

    /// Whether neither branch changes the store.
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        !self.success.iter().chain(&self.failure).any(Op::is_write)
    }

    /// Checks the transaction against `limits`: see the
    /// [module documentation](self#what-a-request-must-keep-to).
    ///
    /// Both branches are checked, whichever would be taken.
    ///
    /// # Errors
    ///
    /// The first of these that applies, the compares being looked at
    /// before the success branch and that before the failure branch:
    ///
    /// * [`StoreError::TxnTooLarge`] if there are more compares and
    ///   operations than `max_txn_ops`;
    /// * [`StoreError::KeyInvalid`] for a key that is empty, a key or
    ///   prefix that is too long, and a delete of the empty prefix; the
    ///   text says where;
    /// * [`StoreError::ValueTooLarge`] for a value that is too large;
    /// * [`StoreError::InvalidArgument`] for a range whose limit is
    ///   zero or above `max_range_limit`;
    /// * [`StoreError::RequestTooLarge`] if the keys, prefixes and
    ///   values together exceed `max_txn_bytes`;
    /// * [`StoreError::InvalidArgument`] if a branch writes a key
    ///   twice.
    pub fn validate(&self, limits: &StoreLimits) -> Result<()> {
        let ops = self.op_count();
        if ops > limits.max_txn_ops {
            return Err(StoreError::TxnTooLarge {
                ops,
                max: limits.max_txn_ops,
            });
        }
        for (index, compare) in self.compares.iter().enumerate() {
            check_key(&format!("compare {index}"), &compare.key, limits)?;
            if let CompareTarget::Value(_, value) = &compare.target {
                check_value(value, limits)?;
            }
        }
        let branches = [("success", &self.success), ("failure", &self.failure)];
        for (branch, ops) in branches {
            for (index, op) in ops.iter().enumerate() {
                let what = format!("{branch} op {index} ({})", op.kind());
                match op {
                    Op::Put { key, value, .. } => {
                        check_key(&what, key, limits)?;
                        check_value(value, limits)?;
                    }
                    Op::Delete { key, .. } | Op::Get { key } => check_key(&what, key, limits)?,
                    Op::DeletePrefix { prefix, .. } => {
                        if prefix.is_empty() {
                            return Err(invalid_key(
                                &what,
                                "the prefix is empty, which would delete every key",
                            ));
                        }
                        check_key_len(&what, "prefix", prefix, limits)?;
                    }
                    Op::Range { prefix, limit } => {
                        check_key_len(&what, "prefix", prefix, limits)?;
                        if *limit == 0 || *limit > limits.max_range_limit {
                            return Err(StoreError::InvalidArgument(format!(
                                "{what}: the limit must be from 1 to {}, got {limit}",
                                limits.max_range_limit
                            )));
                        }
                    }
                }
            }
        }
        let size = self.byte_size();
        if size > limits.max_txn_bytes {
            return Err(StoreError::RequestTooLarge {
                size,
                max: limits.max_txn_bytes,
            });
        }
        for (branch, ops) in branches {
            check_writes(branch, ops)?;
        }
        Ok(())
    }
}

/// What one operation of a transaction did. A transaction's results are
/// in the order of the operations of the branch that was taken, one
/// each.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OpResult {
    /// Of [`Op::Put`].
    Put {
        /// What the key held before, if it existed and `prev_kv` asked
        /// for it.
        prev: Option<KeyValue>,
    },
    /// Of [`Op::Delete`] and [`Op::DeletePrefix`].
    Delete {
        /// How many keys were deleted.
        deleted: u64,
        /// What they held, in key order, if `prev_kv` asked for it;
        /// empty otherwise.
        prevs: Vec<KeyValue>,
    },
    /// Of [`Op::Get`]: the key, if it exists.
    Get(Option<KeyValue>),
    /// Of [`Op::Range`]: the keys found, in key order.
    Range(Vec<KeyValue>),
}

/// What a transaction did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TxnResponse {
    /// Whether every condition held, and so the success branch was
    /// taken.
    pub succeeded: bool,
    /// The store's revision after the transaction: a new one if the
    /// transaction wrote, the one it found if it did not.
    pub revision: Revision,
    /// What each operation of the branch taken did, in order.
    pub results: Vec<OpResult>,
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;
    use crate::codec::{Codec, JsonCodec, PostcardCodec, SCHEMA_V1};
    use crate::keys::Key;

    /// Limits small enough to reach by hand. They are valid ones.
    fn small() -> StoreLimits {
        let limits = StoreLimits {
            max_key_bytes: 8,
            max_value_bytes: 16,
            max_txn_ops: 6,
            max_txn_bytes: 64,
            max_range_limit: 4,
        };
        limits.validate().unwrap();
        limits
    }

    fn kv(key: &[u8], value: &[u8], create: u64, modified: u64, version: u64) -> KeyValue {
        KeyValue {
            key: key.to_vec(),
            value: value.to_vec(),
            create_revision: Revision::new(create),
            mod_revision: Revision::new(modified),
            version,
            lease: None,
        }
    }

    // -----------------------------------------------------------------
    // Building
    // -----------------------------------------------------------------

    #[test]
    fn the_builder_fills_the_three_parts() {
        let txn = TxnRequest::when([Compare::exists(b"a"), Compare::missing(b"b")])
            .then([Op::put(b"b", b"1")])
            .then([Op::delete(b"a")])
            .otherwise([Op::get(b"a")])
            .otherwise([Op::range(b"", 3)]);
        assert_eq!(
            txn,
            TxnRequest {
                compares: vec![
                    Compare {
                        key: b"a".to_vec(),
                        target: CompareTarget::Exists
                    },
                    Compare {
                        key: b"b".to_vec(),
                        target: CompareTarget::Missing
                    },
                ],
                success: vec![
                    Op::Put {
                        key: b"b".to_vec(),
                        value: b"1".to_vec(),
                        lease: None,
                        prev_kv: false
                    },
                    Op::Delete {
                        key: b"a".to_vec(),
                        prev_kv: false
                    },
                ],
                failure: vec![
                    Op::Get { key: b"a".to_vec() },
                    Op::Range {
                        prefix: Vec::new(),
                        limit: 3
                    },
                ],
            }
        );
        assert_eq!(txn.op_count(), 6);
        assert!(!txn.is_read_only());
        txn.validate(&small()).unwrap();

        let empty = TxnRequest::when([]);
        assert_eq!(empty, TxnRequest::default());
        assert_eq!((empty.op_count(), empty.byte_size()), (0, 0));
        assert!(empty.is_read_only());
        empty.validate(&small()).unwrap();
    }

    #[test]
    fn put_if_missing_is_a_compare_and_a_put() {
        let txn = TxnRequest::put_if_missing(b"k", b"v");
        assert_eq!(
            txn,
            TxnRequest {
                compares: vec![Compare::missing(b"k")],
                success: vec![Op::put(b"k", b"v")],
                failure: Vec::new(),
            }
        );
        txn.validate(&StoreLimits::default()).unwrap();
        assert_eq!(txn.byte_size(), 3);
    }

    #[test]
    fn typed_keys_go_straight_into_a_request() {
        let key = Key::gpu_claim(topsched_model::ids::GpuId::new(7));
        let txn = TxnRequest::put_if_missing(&key, b"alloc-1");
        assert_eq!(txn.compares[0].key, b"/v1/gpu_claim/0000000007");
        assert_eq!(txn.success, [Op::put(key, b"alloc-1")]);
    }

    #[test]
    fn op_helpers_build_what_they_say() {
        assert_eq!(
            Op::put_leased(b"k", b"v", LeaseId::new(9)),
            Op::Put {
                key: b"k".to_vec(),
                value: b"v".to_vec(),
                lease: Some(LeaseId::new(9)),
                prev_kv: false
            }
        );
        assert_eq!(
            Op::delete_prefix(b"p").with_prev_kv(),
            Op::DeletePrefix {
                prefix: b"p".to_vec(),
                prev_kv: true
            }
        );
        assert_eq!(
            Op::delete(b"k").with_prev_kv(),
            Op::Delete {
                key: b"k".to_vec(),
                prev_kv: true
            }
        );
        assert!(matches!(
            Op::put(b"k", b"v").with_prev_kv(),
            Op::Put { prev_kv: true, .. }
        ));
        assert_eq!(Op::get(b"k").with_prev_kv(), Op::get(b"k"));
        assert_eq!(Op::range(b"p", 2).with_prev_kv(), Op::range(b"p", 2));

        let ops = [
            (Op::put(b"k", b"v"), "put", true),
            (Op::delete(b"k"), "delete", true),
            (Op::delete_prefix(b"p"), "delete-prefix", true),
            (Op::get(b"k"), "get", false),
            (Op::range(b"p", 1), "range", false),
        ];
        for (op, kind, is_write) in ops {
            assert_eq!(op.kind(), kind);
            assert_eq!(op.is_write(), is_write);
        }
        assert!(TxnRequest::when([]).then([Op::get(b"k")]).is_read_only());
        assert!(!TxnRequest::when([])
            .otherwise([Op::delete(b"k")])
            .is_read_only());
        assert_eq!(
            Compare::unchanged_since(b"k", Revision::new(4)).target,
            CompareTarget::ModRevision(CmpOp::Eq, Revision::new(4))
        );
        assert_eq!(
            Compare::value_is(b"k", b"v").target,
            CompareTarget::Value(CmpOp::Eq, b"v".to_vec())
        );
    }

    // -----------------------------------------------------------------
    // What a compare means
    // -----------------------------------------------------------------

    #[test]
    fn operators_compare_stored_against_given() {
        // (stored, given) -> [eq, ne, lt, gt]
        let table = [
            ((1, 1), [true, false, false, false]),
            ((1, 2), [false, true, true, false]),
            ((2, 1), [false, true, false, true]),
        ];
        for ((stored, given), expected) in table {
            let got = CmpOp::ALL.map(|op| op.holds(&stored, &given));
            assert_eq!(got, expected, "{stored} against {given}");
        }
        // Exactly one of eq, lt and gt holds, and ne is not eq.
        for stored in 0..4 {
            for given in 0..4 {
                let [eq, ne, lt, gt] = CmpOp::ALL.map(|op| op.holds(&stored, &given));
                assert_eq!([eq, lt, gt].iter().filter(|&&holds| holds).count(), 1);
                assert_eq!(ne, !eq);
            }
        }
    }

    #[test]
    fn compares_on_an_existing_key() {
        let mut current = kv(b"k", b"m", 3, 7, 2);
        let holds = |target: CompareTarget, current: &KeyValue| {
            Compare::new(b"k", target).holds(Some(current))
        };
        let rev = Revision::new;
        assert!(holds(CompareTarget::Exists, &current));
        assert!(!holds(CompareTarget::Missing, &current));

        assert!(holds(
            CompareTarget::ModRevision(CmpOp::Eq, rev(7)),
            &current
        ));
        assert!(!holds(
            CompareTarget::ModRevision(CmpOp::Eq, rev(3)),
            &current
        ));
        assert!(holds(
            CompareTarget::ModRevision(CmpOp::Lt, rev(8)),
            &current
        ));
        assert!(!holds(
            CompareTarget::ModRevision(CmpOp::Lt, rev(7)),
            &current
        ));
        assert!(holds(
            CompareTarget::ModRevision(CmpOp::Gt, rev(6)),
            &current
        ));
        assert!(holds(
            CompareTarget::ModRevision(CmpOp::Ne, rev(6)),
            &current
        ));

        assert!(holds(
            CompareTarget::CreateRevision(CmpOp::Eq, rev(3)),
            &current
        ));
        assert!(!holds(
            CompareTarget::CreateRevision(CmpOp::Eq, rev(7)),
            &current
        ));
        assert!(holds(
            CompareTarget::CreateRevision(CmpOp::Gt, rev(2)),
            &current
        ));

        assert!(holds(CompareTarget::Version(CmpOp::Eq, 2), &current));
        assert!(holds(CompareTarget::Version(CmpOp::Gt, 1), &current));
        assert!(!holds(CompareTarget::Version(CmpOp::Lt, 2), &current));

        // Values compare as bytes, lexicographically.
        let value = |op, given: &[u8]| CompareTarget::Value(op, given.to_vec());
        assert!(holds(value(CmpOp::Eq, b"m"), &current));
        assert!(!holds(value(CmpOp::Eq, b"M"), &current));
        assert!(holds(value(CmpOp::Ne, b"n"), &current));
        assert!(holds(value(CmpOp::Lt, b"n"), &current));
        assert!(holds(value(CmpOp::Lt, b"ma"), &current));
        assert!(holds(value(CmpOp::Gt, b"l"), &current));
        assert!(holds(value(CmpOp::Gt, b""), &current));
        assert!(holds(value(CmpOp::Gt, b"lzzzz"), &current));
        assert!(!holds(value(CmpOp::Gt, b"\xff"), &current));

        assert!(holds(CompareTarget::Lease(None), &current));
        assert!(!holds(
            CompareTarget::Lease(Some(LeaseId::new(1))),
            &current
        ));
        current.lease = Some(LeaseId::new(1));
        assert!(holds(CompareTarget::Lease(Some(LeaseId::new(1))), &current));
        assert!(!holds(
            CompareTarget::Lease(Some(LeaseId::new(2))),
            &current
        ));
        assert!(!holds(CompareTarget::Lease(None), &current));
    }

    #[test]
    fn compares_on_a_missing_key() {
        let holds = |target: CompareTarget| Compare::new(b"k", target).holds(None);
        let rev = Revision::new;
        assert!(!holds(CompareTarget::Exists));
        assert!(holds(CompareTarget::Missing));
        // Revisions and the version read as zero.
        assert!(holds(CompareTarget::ModRevision(CmpOp::Eq, rev(0))));
        assert!(holds(CompareTarget::ModRevision(CmpOp::Lt, rev(1))));
        assert!(!holds(CompareTarget::ModRevision(CmpOp::Gt, rev(0))));
        assert!(holds(CompareTarget::CreateRevision(CmpOp::Eq, rev(0))));
        assert!(holds(CompareTarget::CreateRevision(CmpOp::Ne, rev(5))));
        assert!(holds(CompareTarget::Version(CmpOp::Eq, 0)));
        assert!(!holds(CompareTarget::Version(CmpOp::Gt, 0)));
        // There is no value: no comparison with one holds, not even "not equal".
        for op in CmpOp::ALL {
            assert!(!holds(CompareTarget::Value(op, b"x".to_vec())));
            assert!(!holds(CompareTarget::Value(op, Vec::new())));
        }
        assert!(holds(CompareTarget::Lease(None)));
        assert!(!holds(CompareTarget::Lease(Some(LeaseId::new(1)))));
    }

    // -----------------------------------------------------------------
    // Encoding stability
    // -----------------------------------------------------------------

    /// A request with every kind of compare and operation in it.
    fn full_request() -> TxnRequest {
        let rev = Revision::new;
        TxnRequest::when([
            Compare::new(b"a", CompareTarget::Exists),
            Compare::new(b"b", CompareTarget::Missing),
            Compare::new(b"c", CompareTarget::ModRevision(CmpOp::Eq, rev(7))),
            Compare::new(b"d", CompareTarget::CreateRevision(CmpOp::Ne, rev(300))),
            Compare::new(b"e", CompareTarget::Version(CmpOp::Lt, 2)),
            Compare::new(b"f", CompareTarget::Value(CmpOp::Gt, b"v".to_vec())),
            Compare::new(b"g", CompareTarget::Lease(Some(LeaseId::new(9)))),
            Compare::new(b"h", CompareTarget::Lease(None)),
        ])
        .then([
            Op::put_leased(b"k", b"val", LeaseId::new(9)).with_prev_kv(),
            Op::put(b"l", b""),
            Op::delete(b"m").with_prev_kv(),
            Op::delete_prefix(b"p/"),
        ])
        .otherwise([Op::get(b"k"), Op::range(b"q/", 100)])
    }

    fn full_response() -> TxnResponse {
        let mut leased = kv(b"k", b"old", 2, 5, 3);
        leased.lease = Some(LeaseId::new(9));
        TxnResponse {
            succeeded: true,
            revision: Revision::new(8),
            results: vec![
                OpResult::Put { prev: Some(leased) },
                OpResult::Put { prev: None },
                OpResult::Delete {
                    deleted: 1,
                    prevs: vec![kv(b"m", b"x", 1, 1, 1)],
                },
                OpResult::Delete {
                    deleted: 0,
                    prevs: Vec::new(),
                },
                OpResult::Get(None),
                OpResult::Range(vec![kv(b"q/1", b"", 4, 4, 1)]),
            ],
        }
    }

    /// The JSON of a request, as it is written. A change here is a
    /// change of the wire format.
    #[test]
    fn the_json_of_a_request_is_pinned() {
        let json = serde_json::to_string(&full_request()).unwrap();
        let expected = concat!(
            r#"{"compares":["#,
            r#"{"key":[97],"target":"exists"},"#,
            r#"{"key":[98],"target":"missing"},"#,
            r#"{"key":[99],"target":{"mod-revision":["eq",7]}},"#,
            r#"{"key":[100],"target":{"create-revision":["ne",300]}},"#,
            r#"{"key":[101],"target":{"version":["lt",2]}},"#,
            r#"{"key":[102],"target":{"value":["gt",[118]]}},"#,
            r#"{"key":[103],"target":{"lease":9}},"#,
            r#"{"key":[104],"target":{"lease":null}}],"#,
            r#""success":["#,
            r#"{"put":{"key":[107],"value":[118,97,108],"lease":9,"prev_kv":true}},"#,
            r#"{"put":{"key":[108],"value":[],"lease":null,"prev_kv":false}},"#,
            r#"{"delete":{"key":[109],"prev_kv":true}},"#,
            r#"{"delete-prefix":{"prefix":[112,47],"prev_kv":false}}],"#,
            r#""failure":["#,
            r#"{"get":{"key":[107]}},"#,
            r#"{"range":{"prefix":[113,47],"limit":100}}]}"#,
        );
        assert_eq!(json, expected);
        assert_eq!(
            serde_json::from_str::<TxnRequest>(expected).unwrap(),
            full_request()
        );
    }

    #[test]
    fn the_json_of_a_response_is_pinned() {
        let json = serde_json::to_string(&full_response()).unwrap();
        let expected = concat!(
            r#"{"succeeded":true,"revision":8,"results":["#,
            r#"{"put":{"prev":{"key":[107],"value":[111,108,100],"create_revision":2,"#,
            r#""mod_revision":5,"version":3,"lease":9}}},"#,
            r#"{"put":{"prev":null}},"#,
            r#"{"delete":{"deleted":1,"prevs":[{"key":[109],"value":[120],"#,
            r#""create_revision":1,"mod_revision":1,"version":1,"lease":null}]}},"#,
            r#"{"delete":{"deleted":0,"prevs":[]}},"#,
            r#"{"get":null},"#,
            r#"{"range":[{"key":[113,47,49],"value":[],"create_revision":4,"#,
            r#""mod_revision":4,"version":1,"lease":null}]}]}"#,
        );
        assert_eq!(json, expected);
        assert_eq!(
            serde_json::from_str::<TxnResponse>(expected).unwrap(),
            full_response()
        );
    }

    /// The postcard bytes of a request. Postcard writes fields and
    /// variants by position, so this pins their order.
    #[test]
    fn the_postcard_of_a_request_is_pinned() {
        let bytes = postcard::to_allocvec(&full_request()).unwrap();
        #[rustfmt::skip]
        let expected: Vec<u8> = vec![
            8,                               // eight compares
            1, b'a', 0,                      //   exists
            1, b'b', 1,                      //   missing
            1, b'c', 2, 0, 7,                //   mod-revision eq 7
            1, b'd', 3, 1, 0xac, 0x02,       //   create-revision ne 300
            1, b'e', 4, 2, 2,                //   version lt 2
            1, b'f', 5, 3, 1, b'v',          //   value gt "v"
            1, b'g', 6, 1, 9,                //   lease Some(9)
            1, b'h', 6, 0,                   //   lease None
            4,                               // four success ops
            0, 1, b'k', 3, b'v', b'a', b'l', 1, 9, 1,   // put, leased, prev_kv
            0, 1, b'l', 0, 0, 0,             //   put, empty value
            1, 1, b'm', 1,                   //   delete, prev_kv
            2, 2, b'p', b'/', 0,             //   delete-prefix
            2,                               // two failure ops
            3, 1, b'k',                      //   get
            4, 2, b'q', b'/', 100,           //   range, limit 100
        ];
        assert_eq!(bytes, expected);
        assert_eq!(
            postcard::from_bytes::<TxnRequest>(&expected).unwrap(),
            full_request()
        );
    }

    #[test]
    fn the_postcard_of_a_response_is_pinned() {
        let bytes = postcard::to_allocvec(&full_response()).unwrap();
        #[rustfmt::skip]
        let expected: Vec<u8> = vec![
            1, 8,                            // succeeded, revision 8
            6,                               // six results
            0, 1, 1, b'k', 3, b'o', b'l', b'd', 2, 5, 3, 1, 9,  // put, prev with lease 9
            0, 0,                            //   put, no prev
            1, 1, 1, 1, b'm', 1, b'x', 1, 1, 1, 0,              // delete 1, one prev
            1, 0, 0,                         //   delete 0, no prevs
            2, 0,                            //   get: nothing
            3, 1, 3, b'q', b'/', b'1', 0, 4, 4, 1, 0,           // range: one key
        ];
        assert_eq!(bytes, expected);
        assert_eq!(
            postcard::from_bytes::<TxnResponse>(&expected).unwrap(),
            full_response()
        );
    }

    /// The name and the position of every variant, one by one: the two
    /// things the two formats depend on.
    #[test]
    fn every_variant_keeps_its_name_and_its_position() {
        fn pin<T: Serialize>(value: &T, position: u8, name: &str) {
            let postcard = postcard::to_allocvec(value).unwrap();
            assert_eq!(postcard[0], position, "position of {name}");
            let json = serde_json::to_value(value).unwrap();
            let tag = match &json {
                serde_json::Value::String(tag) => tag.clone(),
                serde_json::Value::Object(map) => map.keys().next().unwrap().clone(),
                other => panic!("{other}"),
            };
            assert_eq!(tag, name);
        }
        let rev = Revision::ZERO;
        pin(&CmpOp::Eq, 0, "eq");
        pin(&CmpOp::Ne, 1, "ne");
        pin(&CmpOp::Lt, 2, "lt");
        pin(&CmpOp::Gt, 3, "gt");
        pin(&CompareTarget::Exists, 0, "exists");
        pin(&CompareTarget::Missing, 1, "missing");
        pin(
            &CompareTarget::ModRevision(CmpOp::Eq, rev),
            2,
            "mod-revision",
        );
        pin(
            &CompareTarget::CreateRevision(CmpOp::Eq, rev),
            3,
            "create-revision",
        );
        pin(&CompareTarget::Version(CmpOp::Eq, 0), 4, "version");
        pin(&CompareTarget::Value(CmpOp::Eq, Vec::new()), 5, "value");
        pin(&CompareTarget::Lease(None), 6, "lease");
        pin(&Op::put(b"k", b"v"), 0, "put");
        pin(&Op::delete(b"k"), 1, "delete");
        pin(&Op::delete_prefix(b"p"), 2, "delete-prefix");
        pin(&Op::get(b"k"), 3, "get");
        pin(&Op::range(b"p", 1), 4, "range");
        pin(&OpResult::Put { prev: None }, 0, "put");
        pin(
            &OpResult::Delete {
                deleted: 0,
                prevs: Vec::new(),
            },
            1,
            "delete",
        );
        pin(&OpResult::Get(None), 2, "get");
        pin(&OpResult::Range(Vec::new()), 3, "range");
        // An operation and its result share a name.
        for (op, result) in [
            (Op::put(b"k", b"v"), OpResult::Put { prev: None }),
            (Op::get(b"k"), OpResult::Get(None)),
            (Op::range(b"p", 1), OpResult::Range(Vec::new())),
        ] {
            let name = |json: serde_json::Value| json.as_object().unwrap().keys().next().cloned();
            assert_eq!(
                name(serde_json::to_value(&op).unwrap()).as_deref(),
                Some(op.kind())
            );
            assert_eq!(
                name(serde_json::to_value(&result).unwrap()).as_deref(),
                Some(op.kind())
            );
        }
    }

    #[test]
    fn a_key_value_is_pinned_in_both_formats() {
        let mut value = kv(b"/v1/queue/a", b"{}", 300, 301, 2);
        value.lease = Some(LeaseId::new(5));
        assert_eq!(
            serde_json::to_string(&value).unwrap(),
            concat!(
                r#"{"key":[47,118,49,47,113,117,101,117,101,47,97],"value":[123,125],"#,
                r#""create_revision":300,"mod_revision":301,"version":2,"lease":5}"#
            )
        );
        #[rustfmt::skip]
        let expected: Vec<u8> = vec![
            11, b'/', b'v', b'1', b'/', b'q', b'u', b'e', b'u', b'e', b'/', b'a',
            2, b'{', b'}',
            0xac, 0x02,                      // create_revision 300
            0xad, 0x02,                      // mod_revision 301
            2,                               // version
            1, 5,                            // lease Some(5)
        ];
        assert_eq!(postcard::to_allocvec(&value).unwrap(), expected);
        assert_eq!(postcard::from_bytes::<KeyValue>(&expected).unwrap(), value);
    }

    /// Measures the encodings: their sizes are pinned, each is the only
    /// encoding of its value, and both codecs give the value back.
    #[test]
    fn requests_and_responses_go_through_the_codecs_at_pinned_sizes() {
        let request = full_request();
        let response = full_response();

        let json = JsonCodec.encode(&request, SCHEMA_V1).unwrap();
        let postcard = PostcardCodec.encode(&request, SCHEMA_V1).unwrap();
        assert_eq!((json.len(), postcard.len()), (3 + 654, 3 + 73));
        assert_eq!(JsonCodec.decode::<TxnRequest>(&json).unwrap().0, request);
        assert_eq!(
            PostcardCodec.decode::<TxnRequest>(&postcard).unwrap().0,
            request
        );

        let json = JsonCodec.encode(&response, SCHEMA_V1).unwrap();
        let postcard = PostcardCodec.encode(&response, SCHEMA_V1).unwrap();
        assert_eq!((json.len(), postcard.len()), (3 + 456, 3 + 45));
        assert_eq!(JsonCodec.decode::<TxnResponse>(&json).unwrap().0, response);
        assert_eq!(
            PostcardCodec.decode::<TxnResponse>(&postcard).unwrap().0,
            response
        );

        let distinct: BTreeSet<Vec<u8>> = (0..100)
            .flat_map(|_| {
                [
                    JsonCodec.encode(&full_request(), SCHEMA_V1).unwrap(),
                    PostcardCodec.encode(&full_request(), SCHEMA_V1).unwrap(),
                ]
            })
            .collect();
        assert_eq!(distinct.len(), 2, "one encoding per format");
    }

    #[test]
    fn unknown_names_are_not_read_as_something_else() {
        assert!(serde_json::from_str::<CmpOp>(r#""ge""#).is_err());
        assert!(serde_json::from_str::<CmpOp>(r#""EQ""#).is_err());
        assert!(serde_json::from_str::<CompareTarget>(r#""absent""#).is_err());
        assert!(serde_json::from_str::<Op>(r#"{"patch":{"key":[1]}}"#).is_err());
        assert!(serde_json::from_str::<Op>(r#"{"get":{}}"#).is_err());
        assert!(postcard::from_bytes::<CmpOp>(&[4]).is_err());
        assert!(postcard::from_bytes::<CompareTarget>(&[7]).is_err());
        assert!(postcard::from_bytes::<Op>(&[5, 1, b'k']).is_err());
        assert!(postcard::from_bytes::<OpResult>(&[4]).is_err());
    }

    // -----------------------------------------------------------------
    // Validation
    // -----------------------------------------------------------------

    /// Where in a request something can be wrong.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Place {
        Success,
        Failure,
    }

    fn place(at: Place, op: Op) -> TxnRequest {
        match at {
            Place::Success => TxnRequest::when([]).then([op]),
            Place::Failure => TxnRequest::when([]).otherwise([op]),
        }
    }

    /// The five operations, each built on `key` (as its key or prefix)
    /// with `value` and `limit` where it has them.
    fn ops_on(key: &[u8], value: &[u8], limit: u32) -> [Op; 5] {
        [
            Op::put(key, value),
            Op::delete(key),
            Op::delete_prefix(key),
            Op::get(key),
            Op::range(key, limit),
        ]
    }

    /// The seven compare targets, each with `value` where it has one.
    fn targets_with(value: &[u8]) -> [CompareTarget; 7] {
        [
            CompareTarget::Exists,
            CompareTarget::Missing,
            CompareTarget::ModRevision(CmpOp::Eq, Revision::ZERO),
            CompareTarget::CreateRevision(CmpOp::Eq, Revision::ZERO),
            CompareTarget::Version(CmpOp::Eq, 0),
            CompareTarget::Value(CmpOp::Eq, value.to_vec()),
            CompareTarget::Lease(None),
        ]
    }

    #[test]
    fn keys_of_1_to_max_bytes_are_accepted_everywhere() {
        let limits = small();
        let mut checked = 0;
        for key in [&b"k"[..], b"12345678"] {
            for target in targets_with(b"v") {
                TxnRequest::when([Compare::new(key, target)])
                    .validate(&limits)
                    .unwrap();
                checked += 1;
            }
            for at in [Place::Success, Place::Failure] {
                for op in ops_on(key, b"v", 1) {
                    place(at, op).validate(&limits).unwrap();
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 2 * (7 + 2 * 5));
    }

    #[test]
    fn a_key_one_byte_too_long_is_refused_everywhere_and_the_place_is_named() {
        let limits = small();
        let long = b"123456789";
        let mut refused = BTreeSet::new();
        for (index, target) in targets_with(b"v").into_iter().enumerate() {
            let error = TxnRequest::when([Compare::new(long, target)])
                .validate(&limits)
                .unwrap_err();
            assert_eq!(
                error,
                StoreError::KeyInvalid(
                    "compare 0: the key \"123456789\" of 9 bytes exceeds the limit of 8 bytes"
                        .into()
                )
            );
            refused.insert(("compare", index));
        }
        for (branch, at) in [("success", Place::Success), ("failure", Place::Failure)] {
            for (index, op) in ops_on(long, b"v", 1).into_iter().enumerate() {
                let noun = if matches!(op, Op::DeletePrefix { .. } | Op::Range { .. }) {
                    "prefix"
                } else {
                    "key"
                };
                let expected = format!(
                    "{branch} op 0 ({}): the {noun} \"123456789\" of 9 bytes exceeds the limit \
                     of 8 bytes",
                    op.kind()
                );
                let error = place(at, op).validate(&limits).unwrap_err();
                assert_eq!(error, StoreError::KeyInvalid(expected));
                refused.insert((branch, index));
            }
        }
        // Seven targets and five operations in each of two branches.
        assert_eq!(refused.len(), 7 + 5 + 5);
    }

    #[test]
    fn an_empty_key_is_refused_but_an_empty_prefix_only_in_a_delete() {
        let limits = small();
        for target in targets_with(b"v") {
            assert_eq!(
                TxnRequest::when([Compare::new(b"", target)]).validate(&limits),
                Err(StoreError::KeyInvalid("compare 0: the key is empty".into()))
            );
        }
        for (branch, at) in [("success", Place::Success), ("failure", Place::Failure)] {
            let [put, delete, delete_prefix, get, range] = ops_on(b"", b"v", 1);
            for op in [put, delete, get] {
                let expected = format!("{branch} op 0 ({}): the key is empty", op.kind());
                assert_eq!(
                    place(at, op).validate(&limits),
                    Err(StoreError::KeyInvalid(expected))
                );
            }
            assert_eq!(
                place(at, delete_prefix).validate(&limits),
                Err(StoreError::KeyInvalid(format!(
                    "{branch} op 0 (delete-prefix): the prefix is empty, which would delete \
                     every key"
                )))
            );
            // Reading everything is allowed.
            place(at, range).validate(&limits).unwrap();
        }
    }

    #[test]
    fn the_index_of_the_offending_part_is_named() {
        let limits = small();
        let txn =
            TxnRequest::when([Compare::exists(b"a"), Compare::exists(b"")]).then([Op::get(b"a")]);
        assert_eq!(
            txn.validate(&limits),
            Err(StoreError::KeyInvalid("compare 1: the key is empty".into()))
        );
        let txn = TxnRequest::when([])
            .then([Op::get(b"a"), Op::get(b"b"), Op::delete(b"")])
            .otherwise([Op::get(b"")]);
        assert_eq!(
            txn.validate(&limits),
            Err(StoreError::KeyInvalid(
                "success op 2 (delete): the key is empty".into()
            ))
        );
        let txn = TxnRequest::when([])
            .then([Op::get(b"a")])
            .otherwise([Op::get(b"a"), Op::range(b"", 0)]);
        assert_eq!(
            txn.validate(&limits),
            Err(StoreError::InvalidArgument(
                "failure op 1 (range): the limit must be from 1 to 4, got 0".into()
            ))
        );
    }

    #[test]
    fn values_up_to_the_limit_are_accepted_and_one_byte_more_is_refused() {
        let limits = small();
        let (fits, over) = (vec![0u8; 16], vec![0u8; 17]);
        let too_large = Err(StoreError::ValueTooLarge { size: 17, max: 16 });
        for at in [Place::Success, Place::Failure] {
            place(at, Op::put(b"k", fits.clone()))
                .validate(&limits)
                .unwrap();
            place(at, Op::put(b"k", Vec::new()))
                .validate(&limits)
                .unwrap();
            assert_eq!(
                place(at, Op::put(b"k", over.clone())).validate(&limits),
                too_large
            );
        }
        // A value compared against is held to the same limit, whatever
        // the operator.
        for op in CmpOp::ALL {
            let compare = |value: &[u8]| {
                TxnRequest::when([Compare::new(b"k", CompareTarget::Value(op, value.to_vec()))])
            };
            compare(&fits).validate(&limits).unwrap();
            compare(b"").validate(&limits).unwrap();
            assert_eq!(compare(&over).validate(&limits), too_large);
        }
    }

    #[test]
    fn a_range_asks_for_1_to_max_keys() {
        let limits = small();
        for at in [Place::Success, Place::Failure] {
            for limit in 1..=4 {
                place(at, Op::range(b"p", limit)).validate(&limits).unwrap();
            }
            for limit in [0, 5, 6, u32::MAX] {
                let error = place(at, Op::range(b"p", limit))
                    .validate(&limits)
                    .unwrap_err();
                assert!(
                    matches!(&error, StoreError::InvalidArgument(text)
                        if text.ends_with(&format!("the limit must be from 1 to 4, got {limit}"))),
                    "{error}"
                );
            }
        }
        // The default: 10 000 keys and not one more.
        let defaults = StoreLimits::default();
        TxnRequest::when([])
            .then([Op::range(b"p", 10_000)])
            .validate(&defaults)
            .unwrap();
        assert!(TxnRequest::when([])
            .then([Op::range(b"p", 10_001)])
            .validate(&defaults)
            .is_err());
    }

    #[test]
    fn compares_and_both_branches_count_against_the_op_limit() {
        let limits = small();
        let gets = |from: u8, n: u8| (from..from + n).map(|i| Op::get([b'a' + i]));
        let compares = |n: u8| (0..n).map(|i| Compare::exists([b'a' + i]));
        // Every way of having six parts is accepted, and of having seven refused.
        let mut accepted = 0;
        let mut refused = 0;
        for c in 0..=7u8 {
            for s in 0..=7 - c {
                for f in 0..=7 - c - s {
                    let txn = TxnRequest::when(compares(c))
                        .then(gets(0, s))
                        .otherwise(gets(0, f));
                    let total = usize::from(c + s + f);
                    assert_eq!(txn.op_count(), total);
                    match txn.validate(&limits) {
                        Ok(()) => {
                            assert!(total <= 6);
                            accepted += 1;
                        }
                        Err(error) => {
                            assert_eq!(error, StoreError::TxnTooLarge { ops: 7, max: 6 });
                            assert_eq!(total, 7);
                            refused += 1;
                        }
                    }
                }
            }
        }
        // The ways of writing a total of at most six, and of exactly
        // seven, as three counts.
        assert_eq!((accepted, refused), (84, 36));
    }

    #[test]
    fn the_op_limit_is_judged_before_anything_else() {
        // Seven parts, each wrong in its own way: the count is reported.
        let txn = TxnRequest::when([Compare::exists(b"")]).then([
            Op::put(b"", vec![0; 99]),
            Op::range(b"", 0),
            Op::delete(b"k"),
            Op::delete(b"k"),
            Op::get(b"k"),
            Op::get(b"k"),
        ]);
        assert_eq!(
            txn.validate(&small()),
            Err(StoreError::TxnTooLarge { ops: 7, max: 6 })
        );
    }

    #[test]
    fn every_key_prefix_and_value_counts_against_the_byte_limit() {
        // 64 bytes exactly, with every kind of part contributing.
        let txn = TxnRequest::when([
            Compare::value_is(b"cmpkey01", vec![1; 16]), // 8 + 16
            Compare::exists(b"cmpkey02"),                //  8
        ])
        .then([
            Op::put(b"putkey01", vec![2; 8]), // 8 + 8
            Op::delete(b"del1"),              //  4
        ])
        .otherwise([
            Op::delete_prefix(b"pre1"), // 4
            Op::get(b"get1"),           // 4
            Op::range(b"rng1", 1),      // 4
        ]);
        assert_eq!(txn.byte_size(), 64);
        // Seven parts: lift the op limit, which is not what is measured.
        let limits = StoreLimits {
            max_txn_ops: 7,
            ..small()
        };
        txn.validate(&limits).unwrap();

        // One byte more, in each kind of part in turn, is one too many.
        let grow: [fn(&mut TxnRequest); 7] = [
            |t| t.compares[1].key = b"cmpkey0".to_vec(), // one less: the control
            |t| t.compares[1].key = b"cmp".to_vec(),
            |t| t.success[1] = Op::delete(b"del12"),
            |t| t.failure[0] = Op::delete_prefix(b"pre12"),
            |t| t.failure[1] = Op::get(b"get12"),
            |t| t.failure[2] = Op::range(b"rng12", 1),
            |t| t.success[0] = Op::put(b"putkey01", vec![2; 9]),
        ];
        let mut over = 0;
        for (index, change) in grow.into_iter().enumerate() {
            let mut changed = txn.clone();
            change(&mut changed);
            match changed.validate(&limits) {
                Ok(()) => assert!(index < 2, "change {index} was accepted"),
                Err(error) => {
                    assert_eq!(error, StoreError::RequestTooLarge { size: 65, max: 64 });
                    over += 1;
                }
            }
        }
        assert_eq!(over, 5);

        // The value compared against counts too.
        let mut changed = txn.clone();
        changed.compares[1] = Compare::value_is(b"cmpkey02", b"x");
        assert_eq!(
            changed.validate(&limits),
            Err(StoreError::RequestTooLarge { size: 65, max: 64 })
        );
    }

    #[test]
    fn a_branch_may_not_write_a_key_twice() {
        let limits = small();
        let twice = |ops: Vec<Op>| -> String {
            for at in ["success", "failure"] {
                let txn = if at == "success" {
                    TxnRequest::when([]).then(ops.clone())
                } else {
                    TxnRequest::when([]).otherwise(ops.clone())
                };
                match txn.validate(&limits) {
                    Err(StoreError::InvalidArgument(text)) => {
                        assert!(
                            text.starts_with(&format!("the {at} branch writes a key twice: ")),
                            "{text}"
                        );
                    }
                    other => panic!("{ops:?} in {at}: {other:?}"),
                }
            }
            match TxnRequest::when([]).then(ops).validate(&limits) {
                Err(StoreError::InvalidArgument(text)) => text,
                _ => unreachable!(),
            }
        };

        // Every pairing of put, delete and delete-prefix on one key.
        let more_than_once = "\"k\" is put or deleted more than once";
        assert!(twice(vec![Op::put(b"k", b"1"), Op::put(b"k", b"2")]).ends_with(more_than_once));
        assert!(twice(vec![Op::put(b"k", b"1"), Op::delete(b"k")]).ends_with(more_than_once));
        assert!(twice(vec![Op::delete(b"k"), Op::put(b"k", b"1")]).ends_with(more_than_once));
        assert!(twice(vec![Op::delete(b"k"), Op::delete(b"k")]).ends_with(more_than_once));
        assert!(twice(vec![Op::put(b"p/k", b"1"), Op::delete_prefix(b"p/")])
            .ends_with("\"p/k\" is written and is under the deleted prefix \"p/\""));
        assert!(twice(vec![Op::delete_prefix(b"p/"), Op::delete(b"p/k")])
            .ends_with("\"p/k\" is written and is under the deleted prefix \"p/\""));
        assert!(twice(vec![Op::delete_prefix(b"p"), Op::put(b"p", b"1")])
            .ends_with("\"p\" is written and is under the deleted prefix \"p\""));
        assert!(
            twice(vec![Op::delete_prefix(b"p/"), Op::delete_prefix(b"p/")])
                .ends_with("the deleted prefix \"p/\" covers the deleted prefix \"p/\"")
        );
        assert!(
            twice(vec![Op::delete_prefix(b"p/a/"), Op::delete_prefix(b"p/")])
                .ends_with("the deleted prefix \"p/\" covers the deleted prefix \"p/a/\"")
        );
        // Not next to each other, and with reads in between.
        assert!(twice(vec![
            Op::put(b"a", b"1"),
            Op::get(b"a"),
            Op::put(b"b", b"1"),
            Op::range(b"", 1),
            Op::delete(b"a"),
        ])
        .ends_with("\"a\" is put or deleted more than once"));
    }

    #[test]
    fn what_is_not_a_second_write_is_accepted() {
        let limits = small();
        // Distinct keys; a key beside a prefix; sibling prefixes.
        TxnRequest::when([])
            .then([
                Op::put(b"p", b"1"),
                Op::delete_prefix(b"p/"),
                Op::delete_prefix(b"q/"),
                Op::put(b"p0", b"1"),
                Op::delete(b"o"),
            ])
            .validate(&limits)
            .unwrap();
        // Reading a key any number of times, and reading what is written.
        TxnRequest::when([])
            .then([
                Op::put(b"k", b"1"),
                Op::get(b"k"),
                Op::get(b"k"),
                Op::range(b"k", 1),
                Op::range(b"k", 1),
            ])
            .validate(&limits)
            .unwrap();
        // The two branches are apart: only one of them runs.
        TxnRequest::when([Compare::missing(b"k")])
            .then([Op::put(b"k", b"1")])
            .otherwise([Op::put(b"k", b"2")])
            .validate(&limits)
            .unwrap();
        // Any number of compares on one key.
        TxnRequest::when([
            Compare::exists(b"k"),
            Compare::exists(b"k"),
            Compare::new(b"k", CompareTarget::Version(CmpOp::Gt, 1)),
        ])
        .then([Op::put(b"k", b"1")])
        .validate(&limits)
        .unwrap();
    }

    #[test]
    fn errors_come_in_the_documented_order() {
        let limits = small();
        // A bad key in a compare comes before a bad one in the success
        // branch, and that before the failure branch.
        let txn = TxnRequest::when([Compare::exists(b"")])
            .then([Op::get(b"")])
            .otherwise([Op::get(b"")]);
        assert!(matches!(txn.validate(&limits),
            Err(StoreError::KeyInvalid(text)) if text.starts_with("compare 0")));
        let txn = TxnRequest::when([Compare::exists(b"k")])
            .then([Op::get(b"")])
            .otherwise([Op::get(b"")]);
        assert!(matches!(txn.validate(&limits),
            Err(StoreError::KeyInvalid(text)) if text.starts_with("success op 0")));
        // Within a put, the key comes before the value.
        let txn = TxnRequest::when([]).then([Op::put(b"", vec![0; 17])]);
        assert!(matches!(
            txn.validate(&limits),
            Err(StoreError::KeyInvalid(_))
        ));
        // A part that is wrong by itself comes before the total size...
        let txn = TxnRequest::when([]).then([
            Op::put(b"key00001", vec![0; 16]),
            Op::put(b"key00002", vec![0; 16]),
            Op::put(b"key00003", vec![0; 16]),
            Op::range(b"", 0),
        ]);
        assert!(txn.byte_size() > 64);
        assert!(matches!(
            txn.validate(&limits),
            Err(StoreError::InvalidArgument(_))
        ));
        // ...and the total size before a key written twice.
        let txn = TxnRequest::when([]).then([
            Op::put(b"key00001", vec![0; 16]),
            Op::put(b"key00001", vec![0; 16]),
            Op::put(b"key00003", vec![0; 16]),
        ]);
        assert_eq!(
            txn.validate(&limits),
            Err(StoreError::RequestTooLarge { size: 72, max: 64 })
        );
    }

    /// Measures how much of the validation the cases above and this
    /// one reach. Each limit is driven one past its bound and must
    /// answer with its own error; lifting that one limit by that one
    /// must make the same request pass, so that no other rule is what
    /// refused it.
    #[test]
    fn every_limit_is_enforced_by_itself() {
        type Lift = fn(&mut StoreLimits);
        let cases: [(&str, TxnRequest, StoreError, Lift); 5] = [
            (
                "max_key_bytes",
                TxnRequest::when([]).then([Op::get(b"123456789")]),
                StoreError::KeyInvalid(
                    "success op 0 (get): the key \"123456789\" of 9 bytes exceeds the limit of \
                     8 bytes"
                        .into(),
                ),
                |l| l.max_key_bytes += 1,
            ),
            (
                "max_value_bytes",
                TxnRequest::when([]).then([Op::put(b"k", vec![0; 17])]),
                StoreError::ValueTooLarge { size: 17, max: 16 },
                |l| l.max_value_bytes += 1,
            ),
            (
                "max_txn_ops",
                TxnRequest::when([]).then((0..7u8).map(|i| Op::get([b'a' + i]))),
                StoreError::TxnTooLarge { ops: 7, max: 6 },
                |l| l.max_txn_ops += 1,
            ),
            (
                "max_txn_bytes",
                TxnRequest::when([]).then([
                    Op::put(b"key00001", vec![0; 16]),
                    Op::put(b"key00002", vec![0; 16]),
                    Op::put(b"key00003", vec![0; 9]),
                ]),
                StoreError::RequestTooLarge { size: 65, max: 64 },
                |l| l.max_txn_bytes += 1,
            ),
            (
                "max_range_limit",
                TxnRequest::when([]).then([Op::range(b"p", 5)]),
                StoreError::InvalidArgument(
                    "success op 0 (range): the limit must be from 1 to 4, got 5".into(),
                ),
                |l| l.max_range_limit += 1,
            ),
        ];

        let mut enforced = BTreeSet::new();
        let mut errors = BTreeSet::new();
        for (limit, txn, expected, lift) in cases {
            assert_eq!(txn.validate(&small()), Err(expected.clone()), "{limit}");
            let mut lifted = small();
            lift(&mut lifted);
            txn.validate(&lifted)
                .unwrap_or_else(|error| panic!("{limit} lifted, still refused: {error}"));
            // Lifting any other limit does not help.
            let others: [Lift; 5] = [
                |l| l.max_key_bytes += 1,
                |l| l.max_value_bytes += 1,
                |l| l.max_txn_ops += 1,
                |l| l.max_txn_bytes += 1,
                |l| l.max_range_limit += 1,
            ];
            let helped = others
                .into_iter()
                .filter(|other| {
                    let mut limits = small();
                    other(&mut limits);
                    txn.validate(&limits).is_ok()
                })
                .count();
            assert_eq!(helped, 1, "{limit}: exactly one limit is in the way");
            enforced.insert(limit);
            errors.insert(match expected {
                StoreError::KeyInvalid(_) => "key-invalid",
                StoreError::ValueTooLarge { .. } => "value-too-large",
                StoreError::TxnTooLarge { .. } => "txn-too-large",
                StoreError::RequestTooLarge { .. } => "request-too-large",
                StoreError::InvalidArgument(_) => "invalid-argument",
                other => panic!("validate does not give {other:?}"),
            });
        }

        // All five limits of `StoreLimits`: the destructuring fails to
        // compile when a limit is added without a case here.
        let StoreLimits {
            max_key_bytes: _,
            max_value_bytes: _,
            max_txn_ops: _,
            max_txn_bytes: _,
            max_range_limit: _,
        } = small();
        assert_eq!(enforced.len(), 5);
        // And each of the five kinds of error `validate` can give: four
        // here, with `InvalidArgument` standing for both of its uses.
        assert_eq!(errors.len(), 5);
        let twice = TxnRequest::when([]).then([Op::delete(b"k"), Op::delete(b"k")]);
        assert!(matches!(
            twice.validate(&small()),
            Err(StoreError::InvalidArgument(_))
        ));
    }

    #[test]
    fn requests_of_the_default_limits_at_their_bounds() {
        let limits = StoreLimits::default();
        // The largest single put there is.
        let key = vec![b'k'; 1_024];
        TxnRequest::when([])
            .then([Op::put(key.clone(), vec![0; 1_048_576])])
            .validate(&limits)
            .unwrap();
        assert_eq!(
            TxnRequest::when([])
                .then([Op::put(key, vec![0; 1_048_577])])
                .validate(&limits),
            Err(StoreError::ValueTooLarge {
                size: 1_048_577,
                max: 1_048_576
            })
        );
        // Ten thousand operations and not one more.
        let puts = |n: u32| (0..n).map(|i| Op::put(format!("k{i:05}"), b"v"));
        TxnRequest::when([])
            .then(puts(10_000))
            .validate(&limits)
            .unwrap();
        assert_eq!(
            TxnRequest::when([]).then(puts(10_001)).validate(&limits),
            Err(StoreError::TxnTooLarge {
                ops: 10_001,
                max: 10_000
            })
        );
        // Sixteen mebibytes and not one byte more.
        let fill = |last: usize| {
            let mut ops: Vec<Op> = (0..15u8)
                .map(|i| Op::put([b'a' + i], vec![0; 1_048_576 - 1]))
                .collect();
            ops.push(Op::put(b"z", vec![0; last]));
            TxnRequest::when([]).then(ops)
        };
        let exact = fill(1_048_576 - 1);
        assert_eq!(exact.byte_size(), 16_777_216);
        exact.validate(&limits).unwrap();
        assert_eq!(
            fill(1_048_576).validate(&limits),
            Err(StoreError::RequestTooLarge {
                size: 16_777_217,
                max: 16_777_216
            })
        );
    }

    // -----------------------------------------------------------------
    // Properties
    // -----------------------------------------------------------------

    fn any_key() -> impl Strategy<Value = Vec<u8>> {
        // A small alphabet, so that keys collide and nest.
        proptest::collection::vec(prop_oneof![Just(b'a'), Just(b'b'), Just(b'/')], 0..4)
    }

    fn any_op() -> impl Strategy<Value = Op> {
        prop_oneof![
            (any_key(), any_key(), any::<bool>()).prop_map(|(key, value, prev)| {
                let op = Op::put(key, value);
                if prev {
                    op.with_prev_kv()
                } else {
                    op
                }
            }),
            any_key().prop_map(Op::delete),
            any_key().prop_map(Op::delete_prefix),
            any_key().prop_map(Op::get),
            (any_key(), 0u32..6).prop_map(|(prefix, limit)| Op::range(prefix, limit)),
        ]
    }

    fn any_target() -> impl Strategy<Value = CompareTarget> {
        let op = || proptest::sample::select(CmpOp::ALL.to_vec());
        prop_oneof![
            Just(CompareTarget::Exists),
            Just(CompareTarget::Missing),
            (op(), 0u64..4).prop_map(|(op, r)| CompareTarget::ModRevision(op, Revision::new(r))),
            (op(), 0u64..4).prop_map(|(op, r)| CompareTarget::CreateRevision(op, Revision::new(r))),
            (op(), 0u64..4).prop_map(|(op, v)| CompareTarget::Version(op, v)),
            (op(), any_key()).prop_map(|(op, v)| CompareTarget::Value(op, v)),
            proptest::option::of(0u64..3).prop_map(|l| CompareTarget::Lease(l.map(LeaseId::new))),
        ]
    }

    fn any_request() -> impl Strategy<Value = TxnRequest> {
        (
            proptest::collection::vec((any_key(), any_target()), 0..3),
            proptest::collection::vec(any_op(), 0..5),
            proptest::collection::vec(any_op(), 0..5),
        )
            .prop_map(|(compares, success, failure)| TxnRequest {
                compares: compares
                    .into_iter()
                    .map(|(key, target)| Compare::new(key, target))
                    .collect(),
                success,
                failure,
            })
    }

    /// The rules of `validate`, written the slow and obvious way.
    fn obviously_valid(txn: &TxnRequest, limits: &StoreLimits) -> bool {
        let key_ok = |key: &[u8]| !key.is_empty() && key.len() <= limits.max_key_bytes;
        let compares_ok = txn.compares.iter().all(|compare| {
            key_ok(&compare.key)
                && match &compare.target {
                    CompareTarget::Value(_, value) => value.len() <= limits.max_value_bytes,
                    _ => true,
                }
        });
        let op_ok = |op: &Op| match op {
            Op::Put { key, value, .. } => key_ok(key) && value.len() <= limits.max_value_bytes,
            Op::Delete { key, .. } | Op::Get { key } => key_ok(key),
            Op::DeletePrefix { prefix, .. } => key_ok(prefix),
            Op::Range { prefix, limit } => {
                prefix.len() <= limits.max_key_bytes && (1..=limits.max_range_limit).contains(limit)
            }
        };
        // What a write touches: a key, or everything under a prefix.
        let touches = |op: &Op| match op {
            Op::Put { key, .. } | Op::Delete { key, .. } => Some((key.clone(), false)),
            Op::DeletePrefix { prefix, .. } => Some((prefix.clone(), true)),
            _ => None,
        };
        let branch_ok = |ops: &[Op]| {
            let writes: Vec<(Vec<u8>, bool)> = ops.iter().filter_map(touches).collect();
            (0..writes.len()).all(|i| {
                (0..i).all(|j| {
                    let ((a, a_prefix), (b, b_prefix)) = (&writes[i], &writes[j]);
                    let overlap = match (a_prefix, b_prefix) {
                        (false, false) => a == b,
                        (true, false) => b.starts_with(a),
                        (false, true) => a.starts_with(b),
                        (true, true) => a.starts_with(b) || b.starts_with(a),
                    };
                    !overlap
                })
            })
        };
        txn.op_count() <= limits.max_txn_ops
            && compares_ok
            && txn.success.iter().chain(&txn.failure).all(op_ok)
            && txn.byte_size() <= limits.max_txn_bytes
            && branch_ok(&txn.success)
            && branch_ok(&txn.failure)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2_000))]

        #[test]
        fn validate_accepts_exactly_what_the_rules_allow(
            txn in any_request(),
            max_key_bytes in 1usize..4,
            max_value_bytes in 1usize..4,
            max_txn_ops in 1usize..12,
            max_txn_bytes in 6usize..24,
            max_range_limit in 1u32..6,
        ) {
            let limits = StoreLimits {
                max_key_bytes,
                max_value_bytes,
                max_txn_ops,
                max_txn_bytes,
                max_range_limit,
            };
            prop_assert!(limits.validate().is_ok());
            let verdict = txn.validate(&limits);
            prop_assert_eq!(verdict.is_ok(), obviously_valid(&txn, &limits), "{:?}", verdict);
            // The same request, the same answer.
            prop_assert_eq!(txn.validate(&limits), verdict);
        }

        #[test]
        fn any_request_round_trips_in_both_formats(txn in any_request()) {
            let json = serde_json::to_vec(&txn).unwrap();
            prop_assert_eq!(&serde_json::from_slice::<TxnRequest>(&json).unwrap(), &txn);
            let postcard = postcard::to_allocvec(&txn).unwrap();
            prop_assert_eq!(&postcard::from_bytes::<TxnRequest>(&postcard).unwrap(), &txn);
            prop_assert!(postcard.len() <= json.len());
            // One value, one encoding.
            prop_assert_eq!(serde_json::to_vec(&txn.clone()).unwrap(), json);
            prop_assert_eq!(postcard::to_allocvec(&txn.clone()).unwrap(), postcard);
        }

        #[test]
        fn the_sizes_are_the_sums_of_the_parts(txn in any_request()) {
            prop_assert_eq!(
                txn.op_count(),
                txn.compares.len() + txn.success.len() + txn.failure.len()
            );
            let alone = |part: TxnRequest| part.byte_size();
            let parts = alone(TxnRequest { compares: txn.compares.clone(), ..TxnRequest::default() })
                + alone(TxnRequest { success: txn.success.clone(), ..TxnRequest::default() })
                + alone(TxnRequest { failure: txn.failure.clone(), ..TxnRequest::default() });
            prop_assert_eq!(txn.byte_size(), parts);
            prop_assert_eq!(
                txn.is_read_only(),
                txn.success.iter().chain(&txn.failure).all(|op| !op.is_write())
            );
        }
    }
}
