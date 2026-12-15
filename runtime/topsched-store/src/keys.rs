//! The schema of the keys.
//!
//! Every key the runtime writes has the form
//!
//! ```text
//! /v1/{segment}/{id}
//! ```
//!
//! where `segment` names a [`KeyKind`] and `id` says which object of
//! that kind. A [`Key`] is such a key, taken apart; [`Key::to_bytes`]
//! and [`Key::parse`] go between it and the bytes the store holds.
//!
//! # The rules
//!
//! * A segment is lowercase letters and `_`. It never changes: a kind's
//!   segment is part of the data on disk.
//! * An ID is 1 to 200 bytes of `[a-z0-9._:-]`. It holds no `/`, so a
//!   key has exactly three of them.
//! * **One object, one key.** The typed constructors write every ID in
//!   one way only, and the typed readers, such as [`Key::component`],
//!   accept that way only: `gpu:7` names a GPU, `gpu:07` names nothing.
//!   Two keys never stand for the same object, which is what lets a
//!   compare-and-swap on a key guard the object.
//! * **Byte order is `(segment, id)` order.** Keys sort by segment and
//!   then by ID, as bytes, and [`Key`]'s `Ord` agrees. All keys of a
//!   kind are therefore one contiguous range, from [`prefix`] to
//!   [`prefix_end`] of it.
//!
//! # IDs by kind
//!
//! | Kind | ID | Example |
//! | --- | --- | --- |
//! | Workload, Allocation, Reservation, Queue, Tenant, PriorityClass | The object's name. | `/v1/workload/train-llm` |
//! | Health | `{type}:{number}` of a [`ComponentRef`]. | `/v1/health/gpu:7` |
//! | GpuClaim | The GPU's number, ten digits. | `/v1/gpu_claim/0000000007` |
//! | Policy | `{name}:{version}`, the version ten digits. | `/v1/policy/default:0000000001` |
//! | Leader, Topology, Meta | A name the caller chooses. | `/v1/leader/scheduler` |
//! | Carry | Always `current`. | `/v1/carry/current` |
//!
//! Numbers that are padded to ten digits sort as numbers: a range scan
//! returns GPU claims in GPU order and the versions of a policy oldest
//! first.

use core::cmp::Ordering;
use core::fmt;
use core::str::FromStr;

use serde::{Deserialize, Serialize};
use topsched_model::error::ModelError;
use topsched_model::health::ComponentRef;
use topsched_model::ids::{
    AllocationId, DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, PriorityClassName, QueueId,
    ReservationId, SwitchId, TenantId, WorkloadId,
};

use crate::{show_key, Result, StoreError};

/// What every key starts with: the version of the schema.
pub const ROOT: &str = "/v1/";

/// The longest ID, in bytes.
pub const MAX_ID_LEN: usize = 200;

/// The longest key the schema can produce, in bytes: the root, the
/// longest segment, a `/` and the longest ID.
pub const MAX_KEY_LEN: usize = ROOT.len() + 14 + 1 + MAX_ID_LEN;

/// The ID of the one [`KeyKind::Carry`] key.
pub const CARRY_ID: &str = "current";

/// The digits a GPU number or a policy version is padded to: as many
/// as the largest `u32` has.
const PADDED_DIGITS: usize = 10;

/// The longest policy name, in bytes: what an ID has room for beside
/// the `:` and the version.
pub const MAX_POLICY_NAME_LEN: usize = MAX_ID_LEN - 1 - PADDED_DIGITS;

/// What kind of object a key names.
///
/// Kinds order by their [segment](Self::segment), as their keys do,
/// not by declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyKind {
    /// A workload's spec.
    Workload,
    /// An allocation.
    Allocation,
    /// A reservation of capacity.
    Reservation,
    /// The health record of a component.
    Health,
    /// A queue.
    Queue,
    /// A tenant.
    Tenant,
    /// A priority class.
    PriorityClass,
    /// A cluster topology.
    Topology,
    /// One version of a policy.
    Policy,
    /// A leader election: the key the leader holds under its lease.
    Leader,
    /// What one scheduling cycle leaves for the next.
    Carry,
    /// The store's and the runtime's own bookkeeping.
    Meta,
    /// The claim of an allocation on one GPU. There is one key per GPU,
    /// and it exists while the GPU is taken: an allocation is committed
    /// by a transaction that puts the claims of its GPUs if they are all
    /// missing, so two allocations cannot both get the same GPU.
    GpuClaim,
}

impl KeyKind {
    /// Every kind, in declaration order.
    pub const ALL: [Self; 13] = [
        Self::Workload,
        Self::Allocation,
        Self::Reservation,
        Self::Health,
        Self::Queue,
        Self::Tenant,
        Self::PriorityClass,
        Self::Topology,
        Self::Policy,
        Self::Leader,
        Self::Carry,
        Self::Meta,
        Self::GpuClaim,
    ];

    /// The kind's part of a key. Stable: it is in the stored data.
    #[must_use]
    pub const fn segment(self) -> &'static str {
        match self {
            Self::Workload => "workload",
            Self::Allocation => "allocation",
            Self::Reservation => "reservation",
            Self::Health => "health",
            Self::Queue => "queue",
            Self::Tenant => "tenant",
            Self::PriorityClass => "priority_class",
            Self::Topology => "topology",
            Self::Policy => "policy",
            Self::Leader => "leader",
            Self::Carry => "carry",
            Self::Meta => "meta",
            Self::GpuClaim => "gpu_claim",
        }
    }

    /// The kind with this segment, if there is one.
    #[must_use]
    pub fn from_segment(segment: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.segment() == segment)
    }
}

impl fmt::Display for KeyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.segment())
    }
}

impl Ord for KeyKind {
    fn cmp(&self, other: &Self) -> Ordering {
        self.segment().cmp(other.segment())
    }
}

impl PartialOrd for KeyKind {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A key of the schema: a kind and an ID. See the
/// [module documentation](self).
///
/// Keys order as their bytes do. As text, and in serialized form, a key
/// is its path, `/v1/{segment}/{id}`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Key {
    kind: KeyKind,
    id: String,
}

fn invalid(what: impl fmt::Display) -> StoreError {
    StoreError::KeyInvalid(what.to_string())
}

/// Checks the rule of IDs: 1 to 200 bytes of `[a-z0-9._:-]`.
fn check_id(id: &str) -> Result<()> {
    let allowed = |byte: &u8| {
        byte.is_ascii_lowercase()
            || byte.is_ascii_digit()
            || matches!(byte, b'.' | b'_' | b':' | b'-')
    };
    let reason = if id.is_empty() {
        "is empty"
    } else if id.len() > MAX_ID_LEN {
        "is longer than 200 bytes"
    } else if !id.bytes().all(|byte| allowed(&byte)) {
        "holds a byte outside [a-z0-9._:-]"
    } else {
        return Ok(());
    };
    Err(invalid(format_args!(
        "the id {} {reason}",
        show_key(id.as_bytes())
    )))
}

/// Reads a number written the one way it may be written: decimal, with
/// no sign and no leading zero.
fn canonical_number(text: &str) -> Option<u32> {
    let canonical = !text.is_empty()
        && text.bytes().all(|byte| byte.is_ascii_digit())
        && (text == "0" || !text.starts_with('0'));
    if canonical {
        text.parse().ok()
    } else {
        None
    }
}

/// Reads a number padded to ten digits.
fn padded_number(text: &str) -> Option<u32> {
    if text.len() == PADDED_DIGITS && text.bytes().all(|byte| byte.is_ascii_digit()) {
        text.parse().ok()
    } else {
        None
    }
}

impl Key {
    /// The key of the object `id` of `kind`.
    ///
    /// The typed constructors below are the usual way to make a key;
    /// this one is for callers that hold a kind and an ID apart.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::KeyInvalid`] unless `id` is 1 to 200 bytes
    /// of `[a-z0-9._:-]`.
    pub fn new(kind: KeyKind, id: impl Into<String>) -> Result<Self> {
        let id = id.into();
        check_id(&id)?;
        Ok(Self { kind, id })
    }

    /// A key whose ID is known to follow the rule.
    fn known(kind: KeyKind, id: String) -> Self {
        debug_assert!(check_id(&id).is_ok(), "{id:?} is not a valid id");
        Self { kind, id }
    }

    /// The key of a workload's spec.
    #[must_use]
    pub fn workload(id: &WorkloadId) -> Self {
        Self::known(KeyKind::Workload, id.as_str().to_owned())
    }

    /// The key of an allocation.
    #[must_use]
    pub fn allocation(id: &AllocationId) -> Self {
        Self::known(KeyKind::Allocation, id.as_str().to_owned())
    }

    /// The key of a reservation.
    #[must_use]
    pub fn reservation(id: &ReservationId) -> Self {
        Self::known(KeyKind::Reservation, id.as_str().to_owned())
    }

    /// The key of a queue.
    #[must_use]
    pub fn queue(id: &QueueId) -> Self {
        Self::known(KeyKind::Queue, id.as_str().to_owned())
    }

    /// The key of a tenant.
    #[must_use]
    pub fn tenant(id: &TenantId) -> Self {
        Self::known(KeyKind::Tenant, id.as_str().to_owned())
    }

    /// The key of a priority class.
    #[must_use]
    pub fn priority_class(name: &PriorityClassName) -> Self {
        Self::known(KeyKind::PriorityClass, name.as_str().to_owned())
    }

    /// The key of a component's health record. Its ID is the
    /// component's type and number, `gpu:7`.
    #[must_use]
    pub fn health(component: &ComponentRef) -> Self {
        let (kind, number) = match *component {
            ComponentRef::Gpu(id) => ("gpu", id.get()),
            ComponentRef::Nic(id) => ("nic", id.get()),
            ComponentRef::Node(id) => ("node", id.get()),
            ComponentRef::Link(id) => ("link", id.get()),
            ComponentRef::Switch(id) => ("switch", id.get()),
            ComponentRef::Plane(id) => ("plane", id.get()),
            ComponentRef::Domain(id) => ("domain", id.get()),
        };
        Self::known(KeyKind::Health, format!("{kind}:{number}"))
    }

    /// The key of the claim on a GPU. Its ID is the GPU's number padded
    /// to ten digits, so that claims sort in GPU order.
    #[must_use]
    pub fn gpu_claim(gpu: GpuId) -> Self {
        Self::known(KeyKind::GpuClaim, format!("{:010}", gpu.get()))
    }

    /// The key of the leader election called `name`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::KeyInvalid`] unless `name` is a valid ID.
    pub fn leader(name: &str) -> Result<Self> {
        Self::new(KeyKind::Leader, name)
    }

    /// The key of what a scheduling cycle leaves for the next.
    #[must_use]
    pub fn carry() -> Self {
        Self::known(KeyKind::Carry, CARRY_ID.to_owned())
    }

    /// The key of the topology called `name`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::KeyInvalid`] unless `name` is a valid ID.
    pub fn topology(name: &str) -> Result<Self> {
        Self::new(KeyKind::Topology, name)
    }

    /// The key of version `version` of the policy called `name`. Its ID
    /// is `{name}:{version}` with the version padded to ten digits, so
    /// that the versions of a policy sort oldest first.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::KeyInvalid`] unless `name` is 1 to 189
    /// bytes of `[a-z0-9._-]`. A name holds no `:`, which is what
    /// parts it from the version.
    pub fn policy(name: &str, version: u32) -> Result<Self> {
        check_policy_name(name)?;
        Ok(Self::known(
            KeyKind::Policy,
            format!("{name}:{version:010}"),
        ))
    }

    /// The prefix of every version of the policy called `name`, and of
    /// nothing else: `/v1/policy/{name}:`.
    ///
    /// # Errors
    ///
    /// As [`policy`](Self::policy).
    pub fn policy_versions(name: &str) -> Result<Vec<u8>> {
        check_policy_name(name)?;
        let mut bytes = prefix(KeyKind::Policy);
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(b':');
        Ok(bytes)
    }

    /// The key of the bookkeeping entry called `name`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::KeyInvalid`] unless `name` is a valid ID.
    pub fn meta(name: &str) -> Result<Self> {
        Self::new(KeyKind::Meta, name)
    }

    /// The key's kind.
    #[must_use]
    pub fn kind(&self) -> KeyKind {
        self.kind
    }

    /// The key's ID.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The key as the store holds it: `/v1/{segment}/{id}`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let segment = self.kind.segment();
        let mut bytes = Vec::with_capacity(ROOT.len() + segment.len() + 1 + self.id.len());
        bytes.extend_from_slice(ROOT.as_bytes());
        bytes.extend_from_slice(segment.as_bytes());
        bytes.push(b'/');
        bytes.extend_from_slice(self.id.as_bytes());
        bytes
    }

    /// Reads a key back from its bytes.
    ///
    /// Accepts exactly what [`to_bytes`](Self::to_bytes) can produce:
    /// `parse(key.to_bytes())` is `key`, and the bytes of a parsed key
    /// are the bytes it was parsed from.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::KeyInvalid`] if the bytes do not start with
    /// `/v1/`, name no kind, or carry an ID that breaks the rule.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let malformed = |why: &str| invalid(format_args!("{} {why}", show_key(bytes)));
        let rest = bytes
            .strip_prefix(ROOT.as_bytes())
            .ok_or_else(|| malformed("does not start with /v1/"))?;
        let slash = rest
            .iter()
            .position(|&byte| byte == b'/')
            .ok_or_else(|| malformed("has no id"))?;
        let (segment, id) = (&rest[..slash], &rest[slash + 1..]);
        let kind = core::str::from_utf8(segment)
            .ok()
            .and_then(KeyKind::from_segment)
            .ok_or_else(|| malformed("names no kind of key"))?;
        // Every allowed byte is ASCII, so a valid ID is valid UTF-8.
        let id = core::str::from_utf8(id).map_err(|_| malformed("has an id that is not text"))?;
        Self::new(kind, id)
    }

    fn expect(&self, kind: KeyKind) -> Result<()> {
        if self.kind == kind {
            Ok(())
        } else {
            Err(invalid(format_args!("{self} is not a {kind} key")))
        }
    }

    fn name<T: FromStr<Err = ModelError>>(&self, kind: KeyKind) -> Result<T> {
        self.expect(kind)?;
        self.id
            .parse()
            .map_err(|error| invalid(format_args!("{self}: {error}")))
    }

    /// The workload a [`KeyKind::Workload`] key names.
    ///
    /// # Errors
    ///
    /// This and the readers below return [`StoreError::KeyInvalid`] if
    /// the key is of another kind or its ID is not one the matching
    /// constructor writes.
    pub fn workload_id(&self) -> Result<WorkloadId> {
        self.name(KeyKind::Workload)
    }

    /// The allocation a [`KeyKind::Allocation`] key names.
    ///
    /// # Errors
    ///
    /// As [`workload_id`](Self::workload_id).
    pub fn allocation_id(&self) -> Result<AllocationId> {
        self.name(KeyKind::Allocation)
    }

    /// The reservation a [`KeyKind::Reservation`] key names.
    ///
    /// # Errors
    ///
    /// As [`workload_id`](Self::workload_id).
    pub fn reservation_id(&self) -> Result<ReservationId> {
        self.name(KeyKind::Reservation)
    }

    /// The queue a [`KeyKind::Queue`] key names.
    ///
    /// # Errors
    ///
    /// As [`workload_id`](Self::workload_id).
    pub fn queue_id(&self) -> Result<QueueId> {
        self.name(KeyKind::Queue)
    }

    /// The tenant a [`KeyKind::Tenant`] key names.
    ///
    /// # Errors
    ///
    /// As [`workload_id`](Self::workload_id).
    pub fn tenant_id(&self) -> Result<TenantId> {
        self.name(KeyKind::Tenant)
    }

    /// The priority class a [`KeyKind::PriorityClass`] key names.
    ///
    /// # Errors
    ///
    /// As [`workload_id`](Self::workload_id).
    pub fn priority_class_name(&self) -> Result<PriorityClassName> {
        self.name(KeyKind::PriorityClass)
    }

    /// The component a [`KeyKind::Health`] key names.
    ///
    /// # Errors
    ///
    /// As [`workload_id`](Self::workload_id). A number with a sign or a
    /// leading zero is refused: `gpu:07` is not the key of GPU 7.
    pub fn component(&self) -> Result<ComponentRef> {
        self.expect(KeyKind::Health)?;
        let malformed = || invalid(format_args!("{self} does not name a component"));
        let (kind, number) = self.id.split_once(':').ok_or_else(malformed)?;
        let number = canonical_number(number).ok_or_else(malformed)?;
        Ok(match kind {
            "gpu" => ComponentRef::Gpu(GpuId::new(number)),
            "nic" => ComponentRef::Nic(NicId::new(number)),
            "node" => ComponentRef::Node(NodeId::new(number)),
            "link" => ComponentRef::Link(LinkId::new(number)),
            "switch" => ComponentRef::Switch(SwitchId::new(number)),
            "plane" => ComponentRef::Plane(PlaneId::new(number)),
            "domain" => ComponentRef::Domain(DomainId::new(number)),
            _ => return Err(malformed()),
        })
    }

    /// The GPU a [`KeyKind::GpuClaim`] key names.
    ///
    /// # Errors
    ///
    /// As [`workload_id`](Self::workload_id). The number must be
    /// written with all ten digits.
    pub fn gpu(&self) -> Result<GpuId> {
        self.expect(KeyKind::GpuClaim)?;
        padded_number(&self.id)
            .map(GpuId::new)
            .ok_or_else(|| invalid(format_args!("{self} does not name a GPU")))
    }

    /// The name and version a [`KeyKind::Policy`] key names.
    ///
    /// # Errors
    ///
    /// As [`workload_id`](Self::workload_id).
    pub fn policy_version(&self) -> Result<(&str, u32)> {
        self.expect(KeyKind::Policy)?;
        self.id
            .split_once(':')
            .and_then(|(name, version)| {
                check_policy_name(name).ok()?;
                Some((name, padded_number(version)?))
            })
            .ok_or_else(|| invalid(format_args!("{self} does not name a policy version")))
    }
}

/// Checks the rule of policy names: 1 to 189 bytes of `[a-z0-9._-]`.
fn check_policy_name(name: &str) -> Result<()> {
    check_id(name)?;
    let reason = if name.contains(':') {
        "holds a ':'"
    } else if name.len() > MAX_POLICY_NAME_LEN {
        "is longer than 189 bytes"
    } else {
        return Ok(());
    };
    Err(invalid(format_args!(
        "the policy name {} {reason}",
        show_key(name.as_bytes())
    )))
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{ROOT}{}/{}", self.kind.segment(), self.id)
    }
}

impl FromStr for Key {
    type Err = StoreError;

    fn from_str(text: &str) -> Result<Self> {
        Self::parse(text.as_bytes())
    }
}

impl TryFrom<String> for Key {
    type Error = StoreError;

    fn try_from(text: String) -> Result<Self> {
        Self::parse(text.as_bytes())
    }
}

impl From<Key> for String {
    fn from(key: Key) -> Self {
        key.to_string()
    }
}

impl From<Key> for Vec<u8> {
    fn from(key: Key) -> Self {
        key.to_bytes()
    }
}

impl From<&Key> for Vec<u8> {
    fn from(key: &Key) -> Self {
        key.to_bytes()
    }
}

/// What every key of `kind` starts with, and no other key:
/// `/v1/{segment}/`.
#[must_use]
pub fn prefix(kind: KeyKind) -> Vec<u8> {
    format!("{ROOT}{}/", kind.segment()).into_bytes()
}

/// The end of the range of keys that start with `prefix`: the smallest
/// byte string greater than every one of them. The keys with the prefix
/// are exactly those `k` with `prefix <= k < prefix_end(prefix)`.
///
/// **An empty result means there is no end**: every byte string from
/// `prefix` on has the prefix. That is so for the empty prefix and for
/// one made of `0xff` bytes only. No key is empty, so the empty string
/// cannot be mistaken for a bound.
#[must_use]
pub fn prefix_end(prefix: &[u8]) -> Vec<u8> {
    // Drop the trailing 0xff bytes, which cannot be incremented, and
    // increment the byte before them.
    let mut end = prefix.to_vec();
    while let Some(last) = end.pop() {
        if last < u8::MAX {
            end.push(last + 1);
            break;
        }
    }
    end
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;

    fn key(kind: KeyKind, id: &str) -> Key {
        Key::new(kind, id).unwrap()
    }

    // -----------------------------------------------------------------
    // Segments
    // -----------------------------------------------------------------

    /// The segments, as they are in stored data. A change here is a
    /// change of the format on disk.
    #[test]
    fn every_segment_is_pinned() {
        let pinned = [
            (KeyKind::Workload, "workload"),
            (KeyKind::Allocation, "allocation"),
            (KeyKind::Reservation, "reservation"),
            (KeyKind::Health, "health"),
            (KeyKind::Queue, "queue"),
            (KeyKind::Tenant, "tenant"),
            (KeyKind::PriorityClass, "priority_class"),
            (KeyKind::Topology, "topology"),
            (KeyKind::Policy, "policy"),
            (KeyKind::Leader, "leader"),
            (KeyKind::Carry, "carry"),
            (KeyKind::Meta, "meta"),
            (KeyKind::GpuClaim, "gpu_claim"),
        ];
        assert_eq!(pinned.map(|(kind, _)| kind), KeyKind::ALL);
        for (kind, segment) in pinned {
            assert_eq!(kind.segment(), segment);
            assert_eq!(kind.to_string(), segment);
            assert_eq!(KeyKind::from_segment(segment), Some(kind));
            assert_eq!(prefix(kind), format!("/v1/{segment}/").into_bytes());
            // The serialized name of a kind is its segment.
            assert_eq!(
                serde_json::to_string(&kind).unwrap(),
                format!("\"{segment}\"")
            );
            assert_eq!(
                serde_json::from_str::<KeyKind>(&format!("\"{segment}\"")).unwrap(),
                kind
            );
        }
        assert_eq!(ROOT, "/v1/");
    }

    #[test]
    fn all_lists_every_kind_once() {
        // The match has no wildcard: a new kind does not compile until
        // it is counted here, and the count sends you to `ALL`.
        let counted = |kind: KeyKind| match kind {
            KeyKind::Workload
            | KeyKind::Allocation
            | KeyKind::Reservation
            | KeyKind::Health
            | KeyKind::Queue
            | KeyKind::Tenant
            | KeyKind::PriorityClass
            | KeyKind::Topology
            | KeyKind::Policy
            | KeyKind::Leader
            | KeyKind::Carry
            | KeyKind::Meta
            | KeyKind::GpuClaim => 1,
        };
        assert_eq!(KeyKind::ALL.into_iter().map(counted).sum::<usize>(), 13);
        let distinct: BTreeSet<&str> = KeyKind::ALL.iter().map(|kind| kind.segment()).collect();
        assert_eq!(distinct.len(), 13);
    }

    #[test]
    fn segments_keep_the_rules_that_make_keys_sort() {
        for kind in KeyKind::ALL {
            let segment = kind.segment();
            assert!(!segment.is_empty());
            // Lowercase letters and '_' only. Both sort after '/', which
            // is what makes byte order equal (segment, id) order even
            // when one segment starts with another.
            assert!(
                segment
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte == b'_'),
                "{segment}"
            );
            assert!(segment.bytes().all(|byte| byte > b'/'));
            assert!(
                segment.len() <= 14,
                "{segment} is longer than MAX_KEY_LEN allows"
            );
        }
        assert_eq!(
            KeyKind::ALL.iter().map(|kind| kind.segment().len()).max(),
            Some(14)
        );
        assert_eq!(MAX_KEY_LEN, 219);
        assert!(MAX_KEY_LEN <= crate::StoreLimits::default().max_key_bytes);
        assert_eq!(KeyKind::from_segment("workloads"), None);
        assert_eq!(KeyKind::from_segment(""), None);
        assert_eq!(KeyKind::from_segment("Workload"), None);
    }

    #[test]
    fn kinds_order_by_segment() {
        let mut kinds = KeyKind::ALL;
        kinds.sort();
        let segments: Vec<&str> = kinds.iter().map(|kind| kind.segment()).collect();
        assert_eq!(
            segments,
            [
                "allocation",
                "carry",
                "gpu_claim",
                "health",
                "leader",
                "meta",
                "policy",
                "priority_class",
                "queue",
                "reservation",
                "tenant",
                "topology",
                "workload",
            ]
        );
    }

    // -----------------------------------------------------------------
    // Building and parsing
    // -----------------------------------------------------------------

    /// The bytes of one key of every kind, as they are in stored data.
    #[test]
    fn every_typed_constructor_is_pinned() {
        let pinned: [(Key, &str); 19] = [
            (
                Key::workload(&"train-llm".parse().unwrap()),
                "/v1/workload/train-llm",
            ),
            (
                Key::allocation(&"alloc-train-llm".parse().unwrap()),
                "/v1/allocation/alloc-train-llm",
            ),
            (
                Key::reservation(&"resv-1".parse().unwrap()),
                "/v1/reservation/resv-1",
            ),
            (
                Key::queue(&"training".parse().unwrap()),
                "/v1/queue/training",
            ),
            (Key::tenant(&"acme".parse().unwrap()), "/v1/tenant/acme"),
            (
                Key::priority_class(&"high".parse().unwrap()),
                "/v1/priority_class/high",
            ),
            (
                Key::health(&ComponentRef::Gpu(GpuId::new(7))),
                "/v1/health/gpu:7",
            ),
            (
                Key::health(&ComponentRef::Nic(NicId::new(0))),
                "/v1/health/nic:0",
            ),
            (
                Key::health(&ComponentRef::Node(NodeId::new(31))),
                "/v1/health/node:31",
            ),
            (
                Key::health(&ComponentRef::Link(LinkId::new(1024))),
                "/v1/health/link:1024",
            ),
            (
                Key::health(&ComponentRef::Switch(SwitchId::new(3))),
                "/v1/health/switch:3",
            ),
            (
                Key::health(&ComponentRef::Plane(PlaneId::new(1))),
                "/v1/health/plane:1",
            ),
            (
                Key::health(&ComponentRef::Domain(DomainId::new(u32::MAX))),
                "/v1/health/domain:4294967295",
            ),
            (Key::gpu_claim(GpuId::new(7)), "/v1/gpu_claim/0000000007"),
            (Key::leader("scheduler").unwrap(), "/v1/leader/scheduler"),
            (Key::carry(), "/v1/carry/current"),
            (
                Key::topology("hgx-superpod").unwrap(),
                "/v1/topology/hgx-superpod",
            ),
            (
                Key::policy("default", 1).unwrap(),
                "/v1/policy/default:0000000001",
            ),
            (
                Key::meta("schema.version").unwrap(),
                "/v1/meta/schema.version",
            ),
        ];
        let mut kinds = BTreeSet::new();
        for (key, text) in &pinned {
            assert_eq!(key.to_bytes(), text.as_bytes());
            assert_eq!(key.to_string(), *text);
            assert_eq!(Vec::<u8>::from(key), text.as_bytes());
            assert_eq!(Vec::<u8>::from(key.clone()), text.as_bytes());
            assert_eq!(&Key::parse(text.as_bytes()).unwrap(), key);
            assert_eq!(&text.parse::<Key>().unwrap(), key);
            assert!(key.to_bytes().len() <= MAX_KEY_LEN);
            kinds.insert(key.kind());
        }
        // No kind is left without a pinned key.
        assert_eq!(kinds.len(), KeyKind::ALL.len());
    }

    #[test]
    fn a_key_serializes_as_its_path() {
        let key = Key::policy("default", 12).unwrap();
        let json = serde_json::to_string(&key).unwrap();
        assert_eq!(json, r#""/v1/policy/default:0000000012""#);
        assert_eq!(serde_json::from_str::<Key>(&json).unwrap(), key);
        assert!(serde_json::from_str::<Key>(r#""/v2/policy/default:1""#).is_err());
        assert!(serde_json::from_str::<Key>(r#""/v1/policy/""#).is_err());
    }

    #[test]
    fn ids_take_1_to_200_bytes_of_the_allowed_set() {
        key(KeyKind::Meta, "a");
        key(KeyKind::Meta, "az09._:-");
        key(KeyKind::Meta, &"x".repeat(200));
        assert_eq!(key(KeyKind::Meta, "a").id(), "a");
        assert_eq!(key(KeyKind::Meta, "a").kind(), KeyKind::Meta);

        let refused = |id: &str, why: &str| match Key::new(KeyKind::Meta, id) {
            Err(StoreError::KeyInvalid(text)) => {
                assert!(text.contains(why), "{id:?}: {text}");
            }
            other => panic!("{id:?} was not refused: {other:?}"),
        };
        refused("", "is empty");
        refused(&"x".repeat(201), "is longer than 200 bytes");
        for bad in [
            "a/b", "A", "a b", "a\n", "a\0", "é", "a+b", "a,b", "a@b", "a~", "a*", "a\\b", "a%2f",
        ] {
            refused(bad, "outside [a-z0-9._:-]");
        }
    }

    #[test]
    fn every_byte_is_judged_as_an_id_byte() {
        let allowed: Vec<u8> = (0..=u8::MAX)
            .filter(|&byte| {
                core::str::from_utf8(&[byte]).is_ok_and(|id| Key::new(KeyKind::Meta, id).is_ok())
            })
            .collect();
        assert_eq!(
            String::from_utf8(allowed).unwrap(),
            "-.0123456789:_abcdefghijklmnopqrstuvwxyz"
        );
    }

    #[test]
    fn parse_refuses_what_to_bytes_cannot_produce() {
        let cases: [(&[u8], &str); 14] = [
            (b"", "does not start with /v1/"),
            (b"/", "does not start with /v1/"),
            (b"/v1", "does not start with /v1/"),
            (b"v1/queue/a", "does not start with /v1/"),
            (b"/v2/queue/a", "does not start with /v1/"),
            (b"/V1/queue/a", "does not start with /v1/"),
            (b"/v1/", "has no id"),
            (b"/v1/queue", "has no id"),
            (b"/v1/queues/a", "names no kind of key"),
            (b"/v1//a", "names no kind of key"),
            (b"/v1/\xff/a", "names no kind of key"),
            (b"/v1/queue/", "is empty"),
            (b"/v1/queue/a/b", "outside [a-z0-9._:-]"),
            (b"/v1/queue/\xff", "has an id that is not text"),
        ];
        for (bytes, why) in cases {
            match Key::parse(bytes) {
                Err(StoreError::KeyInvalid(text)) => {
                    assert!(text.contains(why), "{bytes:?}: {text}");
                }
                other => panic!("{bytes:?} was not refused: {other:?}"),
            }
        }
        // A trailing slash, or a byte after the key, is not overlooked.
        assert!(Key::parse(b"/v1/queue/a/").is_err());
        assert!(Key::parse(b"/v1/queue/a\n").is_err());
        assert!(Key::parse(b" /v1/queue/a").is_err());
    }

    #[test]
    fn an_error_shows_a_long_key_cut_short() {
        let mut bytes = b"/v1/queue/".to_vec();
        bytes.extend(std::iter::repeat_n(b'!', 10_000));
        let Err(StoreError::KeyInvalid(text)) = Key::parse(&bytes) else {
            panic!("accepted");
        };
        assert!(text.len() < 300, "{} bytes of error", text.len());
    }

    // -----------------------------------------------------------------
    // Typed readers
    // -----------------------------------------------------------------

    #[test]
    fn typed_readers_give_back_what_the_constructors_took() {
        let workload: WorkloadId = "train-llm".parse().unwrap();
        assert_eq!(Key::workload(&workload).workload_id().unwrap(), workload);
        let allocation: AllocationId = "alloc-1".parse().unwrap();
        assert_eq!(
            Key::allocation(&allocation).allocation_id().unwrap(),
            allocation
        );
        let reservation: ReservationId = "resv-1".parse().unwrap();
        assert_eq!(
            Key::reservation(&reservation).reservation_id().unwrap(),
            reservation
        );
        let queue: QueueId = "training".parse().unwrap();
        assert_eq!(Key::queue(&queue).queue_id().unwrap(), queue);
        let tenant: TenantId = "acme".parse().unwrap();
        assert_eq!(Key::tenant(&tenant).tenant_id().unwrap(), tenant);
        let class: PriorityClassName = "high".parse().unwrap();
        assert_eq!(
            Key::priority_class(&class).priority_class_name().unwrap(),
            class
        );
        for number in [0, 1, 7, 10, 4_294_967_295] {
            for component in [
                ComponentRef::Gpu(GpuId::new(number)),
                ComponentRef::Nic(NicId::new(number)),
                ComponentRef::Node(NodeId::new(number)),
                ComponentRef::Link(LinkId::new(number)),
                ComponentRef::Switch(SwitchId::new(number)),
                ComponentRef::Plane(PlaneId::new(number)),
                ComponentRef::Domain(DomainId::new(number)),
            ] {
                assert_eq!(Key::health(&component).component().unwrap(), component);
            }
            let gpu = GpuId::new(number);
            assert_eq!(Key::gpu_claim(gpu).gpu().unwrap(), gpu);
            let policy = Key::policy("fair.v2_x-1", number).unwrap();
            assert_eq!(policy.policy_version().unwrap(), ("fair.v2_x-1", number));
        }
    }

    #[test]
    fn the_longest_names_of_the_model_fit_in_an_id() {
        let longest = "a".repeat(topsched_model::ids::MAX_NAME_LEN);
        let workload: WorkloadId = longest.parse().unwrap();
        let key = Key::workload(&workload);
        assert_eq!(Key::parse(&key.to_bytes()).unwrap(), key);
        const { assert!(topsched_model::ids::MAX_NAME_LEN <= MAX_ID_LEN) };
    }

    #[test]
    fn typed_readers_refuse_keys_of_another_kind() {
        let queue = Key::queue(&"training".parse().unwrap());
        assert!(matches!(
            queue.workload_id(),
            Err(StoreError::KeyInvalid(_))
        ));
        assert!(queue.allocation_id().is_err());
        assert!(queue.reservation_id().is_err());
        assert!(queue.tenant_id().is_err());
        assert!(queue.priority_class_name().is_err());
        assert!(queue.component().is_err());
        assert!(queue.gpu().is_err());
        assert!(queue.policy_version().is_err());
        assert!(Key::carry().queue_id().is_err());
        let Err(StoreError::KeyInvalid(text)) = queue.gpu() else {
            panic!("accepted");
        };
        assert_eq!(text, "/v1/queue/training is not a gpu_claim key");
    }

    #[test]
    fn a_name_the_model_refuses_is_refused_by_the_reader() {
        // Valid as an ID of the schema, not as a workload's name.
        for id in ["-a", "a-", "a.b", "a:b", "a_b", &"a".repeat(64)] {
            let key = key(KeyKind::Workload, id);
            assert!(key.workload_id().is_err(), "{id}");
        }
    }

    /// One object, one key: a second spelling of an ID names nothing.
    #[test]
    fn only_the_one_spelling_of_a_number_is_read() {
        for id in [
            "gpu:07",
            "gpu:-7",
            "gpu:",
            "gpu",
            "gpu:7:1",
            "gpu:4294967296",
            "gpu:1e3",
            "gpu:0x7",
            "gpu:00",
            ":7",
            "cpu:7",
            "gpus:7",
            "gpu.7",
            "gpu:7.",
        ] {
            assert!(key(KeyKind::Health, id).component().is_err(), "{id}");
        }
        assert_eq!(
            key(KeyKind::Health, "gpu:0").component().unwrap(),
            ComponentRef::Gpu(GpuId::new(0))
        );
        for id in [
            "7",
            "000000007",
            "00000000007",
            "000000000a",
            "4294967296",
            "9999999999",
            "-000000007",
            "0000000007:",
            "gpu:7",
        ] {
            assert!(key(KeyKind::GpuClaim, id).gpu().is_err(), "{id}");
        }
        for id in [
            "default",
            "default:1",
            "default:00000000001",
            ":0000000001",
            "a:b:0000000001",
            "default:4294967296",
            "default:000000000x",
        ] {
            assert!(key(KeyKind::Policy, id).policy_version().is_err(), "{id}");
        }
    }

    #[test]
    fn policy_names_take_1_to_189_bytes_without_a_colon() {
        Key::policy("a", 0).unwrap();
        Key::policy("fair.share_v2-x", u32::MAX).unwrap();
        let longest = "p".repeat(MAX_POLICY_NAME_LEN);
        let key = Key::policy(&longest, u32::MAX).unwrap();
        assert_eq!(key.id().len(), MAX_ID_LEN);
        assert_eq!(key.to_bytes().len(), 4 + 6 + 1 + 200);
        assert_eq!(MAX_POLICY_NAME_LEN, 189);

        for (name, why) in [
            ("", "is empty"),
            ("a:b", "holds a ':'"),
            ("Default", "outside [a-z0-9._:-]"),
            ("a b", "outside [a-z0-9._:-]"),
            ("a/b", "outside [a-z0-9._:-]"),
        ] {
            for result in [
                Key::policy(name, 1).map(|_| ()),
                Key::policy_versions(name).map(|_| ()),
            ] {
                match result {
                    Err(StoreError::KeyInvalid(text)) => assert!(text.contains(why), "{text}"),
                    other => panic!("{name:?}: {other:?}"),
                }
            }
        }
        let too_long = "p".repeat(MAX_POLICY_NAME_LEN + 1);
        assert!(matches!(
            Key::policy(&too_long, 1),
            Err(StoreError::KeyInvalid(text)) if text.contains("longer than 189 bytes")
        ));
    }

    #[test]
    fn named_keys_refuse_names_that_are_not_ids() {
        for name in ["", "a/b", "Scheduler", "a b"] {
            assert!(Key::leader(name).is_err(), "{name:?}");
            assert!(Key::topology(name).is_err(), "{name:?}");
            assert!(Key::meta(name).is_err(), "{name:?}");
        }
    }

    // -----------------------------------------------------------------
    // Order
    // -----------------------------------------------------------------

    #[test]
    fn padded_numbers_sort_as_numbers() {
        let numbers = [
            0u32,
            1,
            2,
            9,
            10,
            11,
            99,
            100,
            1_000,
            65_535,
            65_536,
            u32::MAX,
        ];
        let claims: Vec<Vec<u8>> = numbers
            .iter()
            .map(|&n| Key::gpu_claim(GpuId::new(n)).to_bytes())
            .collect();
        assert!(claims.windows(2).all(|pair| pair[0] < pair[1]));
        let versions: Vec<Vec<u8>> = numbers
            .iter()
            .map(|&n| Key::policy("default", n).unwrap().to_bytes())
            .collect();
        assert!(versions.windows(2).all(|pair| pair[0] < pair[1]));
        // Without the padding they would not: "10" < "9".
        assert!(
            Key::health(&ComponentRef::Gpu(GpuId::new(10))).to_bytes()
                < Key::health(&ComponentRef::Gpu(GpuId::new(9))).to_bytes()
        );
    }

    #[test]
    fn the_versions_of_a_policy_are_one_range_and_no_other_policy_is_in_it() {
        let range = Key::policy_versions("fair").unwrap();
        assert_eq!(range, b"/v1/policy/fair:");
        let end = prefix_end(&range);
        let inside = |key: &Key| {
            let bytes = key.to_bytes();
            bytes.as_slice() >= range.as_slice() && bytes < end
        };
        assert!(inside(&Key::policy("fair", 0).unwrap()));
        assert!(inside(&Key::policy("fair", u32::MAX).unwrap()));
        for other in [
            "fai", "fair-2", "fair.2", "fair_2", "fair2", "fairer", "a", "z",
        ] {
            assert!(!inside(&Key::policy(other, 5).unwrap()), "{other}");
        }
    }

    #[test]
    fn the_keys_of_a_kind_are_exactly_the_range_of_its_prefix() {
        let ids = ["-", ".", "0", "a", "zzzz", ":", "_"];
        let all: Vec<Key> = KeyKind::ALL
            .into_iter()
            .flat_map(|kind| ids.iter().map(move |id| key(kind, id)))
            .collect();
        for kind in KeyKind::ALL {
            let start = prefix(kind);
            let end = prefix_end(&start);
            assert_eq!(end.last(), Some(&b'0'), "'/' + 1");
            for key in &all {
                let bytes = key.to_bytes();
                let in_range = bytes >= start && bytes < end;
                assert_eq!(in_range, key.kind() == kind, "{key} against {kind}");
                assert_eq!(bytes.starts_with(&start), key.kind() == kind);
            }
        }
    }

    #[test]
    fn prefix_end_is_the_smallest_string_above_the_prefix() {
        assert_eq!(prefix_end(b"a"), b"b");
        assert_eq!(prefix_end(b"/v1/queue/"), b"/v1/queue0");
        assert_eq!(prefix_end(b"a\xff"), b"b");
        assert_eq!(prefix_end(b"a\xff\xff\xff"), b"b");
        assert_eq!(prefix_end(b"a\x00"), b"a\x01");
        assert_eq!(prefix_end(b"\xfe\xff"), b"\xff");
        // No end: everything from the prefix on has it.
        assert_eq!(prefix_end(b""), b"");
        assert_eq!(prefix_end(b"\xff"), b"");
        assert_eq!(prefix_end(b"\xff\xff\xff"), b"");
    }

    fn any_id() -> impl Strategy<Value = String> {
        "[a-z0-9._:-]{1,24}"
    }

    fn any_key() -> impl Strategy<Value = Key> {
        (0..KeyKind::ALL.len(), any_id()).prop_map(|(kind, id)| key(KeyKind::ALL[kind], &id))
    }

    proptest! {
        #[test]
        fn byte_order_is_segment_then_id_order(a in any_key(), b in any_key()) {
            let by_parts = (a.kind().segment(), a.id()).cmp(&(b.kind().segment(), b.id()));
            prop_assert_eq!(a.to_bytes().cmp(&b.to_bytes()), by_parts);
            prop_assert_eq!(a.cmp(&b), by_parts);
            prop_assert_eq!(a == b, a.to_bytes() == b.to_bytes());
        }

        #[test]
        fn parse_undoes_to_bytes(key in any_key()) {
            let bytes = key.to_bytes();
            let parsed = Key::parse(&bytes).unwrap();
            prop_assert_eq!(&parsed, &key);
            prop_assert_eq!(parsed.to_bytes(), bytes);
            prop_assert_eq!(key.to_string().into_bytes(), key.to_bytes());
        }

        #[test]
        fn whatever_parses_is_built_back_byte_for_byte(
            bytes in proptest::collection::vec(any::<u8>(), 0..40),
            tail in "[a-z0-9._:/-]{0,12}",
        ) {
            // Arbitrary bytes, and bytes that look like a key.
            let mut likely = b"/v1/queue/".to_vec();
            likely.extend_from_slice(tail.as_bytes());
            for candidate in [bytes, likely] {
                if let Ok(key) = Key::parse(&candidate) {
                    prop_assert_eq!(key.to_bytes(), candidate);
                }
            }
        }

        #[test]
        fn prefix_end_bounds_exactly_the_keys_with_the_prefix(
            prefix in proptest::collection::vec(prop_oneof![Just(0u8), Just(0x61), Just(0xfe), Just(0xff)], 0..4),
            other in proptest::collection::vec(prop_oneof![Just(0u8), Just(0x61), Just(0xfe), Just(0xff)], 0..6),
        ) {
            let end = prefix_end(&prefix);
            let in_range = other >= prefix && (end.is_empty() || other < end);
            prop_assert_eq!(in_range, other.starts_with(&prefix));
            if !end.is_empty() {
                prop_assert!(end > prefix);
                prop_assert!(!end.starts_with(&prefix));
            }
        }

        #[test]
        fn a_component_has_one_key_and_one_key_has_one_component(a in any::<u32>(), b in any::<u32>()) {
            let (ka, kb) = (Key::gpu_claim(GpuId::new(a)), Key::gpu_claim(GpuId::new(b)));
            prop_assert_eq!(ka == kb, a == b);
            prop_assert_eq!(ka.to_bytes().cmp(&kb.to_bytes()), a.cmp(&b));
            let (ha, hb) = (
                Key::health(&ComponentRef::Link(LinkId::new(a))),
                Key::health(&ComponentRef::Link(LinkId::new(b))),
            );
            prop_assert_eq!(ha == hb, a == b);
            prop_assert_eq!(
                Key::parse(&ha.to_bytes()).unwrap().component().unwrap(),
                ComponentRef::Link(LinkId::new(a))
            );
        }
    }
}
