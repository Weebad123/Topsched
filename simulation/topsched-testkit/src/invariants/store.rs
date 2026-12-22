//! Invariants of the store: what the next engine to start on it would
//! find.
//!
//! | Invariant | Holds if |
//! | --- | --- |
//! | [`StoreReadable`] | Every key of the cluster's state follows the schema, and its value is what the schema says it is. |
//! | [`ClaimsMatchAllocations`] | Every GPU claim names the occupying allocation that holds the GPU, and every GPU of an occupying allocation is claimed by it. |
//! | [`WorkloadRecordsConsistent`] | A running workload's record names an occupying allocation of its own; a waiting workload has no live allocation; no allocation is of a workload without a record. |
//! | [`SingleLeader`] | There is at most one leader key, it is the election's, it is held under a lease, and it says the term it was taken in. |
//! | [`CarryReferencesValid`] | The deadlines of the carried state are of allocations the store has, and its preemptions in flight of workloads it has. |
//!
//! All are [`Severity::Safety`].
//!
//! # One revision
//!
//! A [`StoreSubject`] is read at one revision: the one it was made
//! for, or the store's when it was made. Every key is read at it, once,
//! whatever is written meanwhile, so the invariants are about one state
//! the store was in and never about a mixture of two.
//!
//! The invariants hold of the states a cycle leaves behind. A cycle
//! writes its units and then its carried state, each in a transaction
//! of its own, and an engine takes the leader key and may then put the
//! term right in it; a revision between two such transactions is a
//! state on the way. [`SingleLeader`] knows the one of them it can
//! tell apart.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::DeserializeOwned;

use topsched_core::cycle::CarryState;
use topsched_model::allocation::{Allocation, AllocationState};
use topsched_model::ids::{AllocationId, GpuId, Revision, WorkloadId};
use topsched_runtime::engine::leader::{leader_key, LeaderRecord};
use topsched_runtime::engine::{WorkloadRecord, WorkloadStatus};
use topsched_runtime::store::keys::prefix;
use topsched_runtime::store::{AnyCodec, Codec, Key, KeyKind, KeyValue, KvStore, SCHEMA_V1};

use super::{occupies, Invariant, Severity, StoreSubject, Violation};

/// How many keys are read at a time.
const PAGE: u32 = 1_000;

/// A leader key as the store has it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredLeader {
    /// The key.
    pub key: Vec<u8>,
    /// What it holds, if that is a leader record.
    pub record: Option<LeaderRecord>,
    /// Whether it is held under a lease.
    pub leased: bool,
    /// The revision the key was created at.
    pub created: Revision,
    /// How many times it has been written since.
    pub version: u64,
}

/// What a store holds of a cluster's state, at one revision.
#[derive(Clone, Debug, Default)]
pub struct Stored {
    /// The revision it was read at.
    pub revision: Revision,
    /// The workload records, by workload.
    pub workloads: BTreeMap<WorkloadId, WorkloadRecord>,
    /// The allocations, by the ID in their key.
    pub allocations: BTreeMap<AllocationId, Allocation>,
    /// The GPU claims: the allocation each claimed GPU is said to be
    /// held by.
    pub claims: BTreeMap<GpuId, AllocationId>,
    /// The keys under the leader prefix.
    pub leaders: Vec<StoredLeader>,
    /// The carried state, if there is one.
    pub carry: Option<CarryState>,
    /// What could not be read: a key that does not follow the schema,
    /// a value that does not decode, a read the store refused.
    pub unreadable: Vec<String>,
}

fn decode<T: DeserializeOwned>(kv: &KeyValue) -> Result<T, String> {
    AnyCodec::default()
        .decode_as(&kv.value, SCHEMA_V1)
        .map_err(|error| format!("{}: {error}", String::from_utf8_lossy(&kv.key)))
}

impl Stored {
    /// Reads the state of `store` at `revision`.
    #[must_use]
    pub fn read(store: &dyn KvStore, revision: Revision) -> Self {
        let mut stored = Self {
            revision,
            ..Self::default()
        };
        for kv in stored.keys(store, KeyKind::Workload) {
            let parsed = Key::parse(&kv.key).and_then(|key| key.workload_id());
            match (parsed, decode::<WorkloadRecord>(&kv)) {
                (Ok(id), Ok(record)) => {
                    stored.workloads.insert(id, record);
                }
                (Err(error), _) => stored
                    .unreadable
                    .push(format!("{}: {error}", String::from_utf8_lossy(&kv.key))),
                (_, Err(error)) => stored.unreadable.push(error),
            }
        }
        for kv in stored.keys(store, KeyKind::Allocation) {
            let parsed = Key::parse(&kv.key).and_then(|key| key.allocation_id());
            match (parsed, decode::<Allocation>(&kv)) {
                (Ok(id), Ok(allocation)) => {
                    if &id != allocation.id() {
                        stored.unreadable.push(format!(
                            "{} holds allocation {}",
                            String::from_utf8_lossy(&kv.key),
                            allocation.id()
                        ));
                    }
                    stored.allocations.insert(id, allocation);
                }
                (Err(error), _) => stored
                    .unreadable
                    .push(format!("{}: {error}", String::from_utf8_lossy(&kv.key))),
                (_, Err(error)) => stored.unreadable.push(error),
            }
        }
        for kv in stored.keys(store, KeyKind::GpuClaim) {
            let parsed = Key::parse(&kv.key).and_then(|key| key.gpu());
            match (parsed, decode::<AllocationId>(&kv)) {
                (Ok(gpu), Ok(allocation)) => {
                    stored.claims.insert(gpu, allocation);
                }
                (Err(error), _) => stored
                    .unreadable
                    .push(format!("{}: {error}", String::from_utf8_lossy(&kv.key))),
                (_, Err(error)) => stored.unreadable.push(error),
            }
        }
        for kv in stored.keys(store, KeyKind::Leader) {
            stored.leaders.push(StoredLeader {
                record: LeaderRecord::decode(&kv.value).ok(),
                leased: kv.lease.is_some(),
                created: kv.create_revision,
                version: kv.version,
                key: kv.key,
            });
        }
        match store.get(&Key::carry().to_bytes(), Some(revision)) {
            Ok(Some(kv)) => match decode::<CarryState>(&kv) {
                Ok(carry) => stored.carry = Some(carry),
                Err(error) => stored.unreadable.push(error),
            },
            Ok(None) => {}
            Err(error) => stored
                .unreadable
                .push(format!("the carried state: {error}")),
        }
        stored
    }

    /// Every key of `kind` at the revision, in key order.
    fn keys(&mut self, store: &dyn KvStore, kind: KeyKind) -> Vec<KeyValue> {
        let under = prefix(kind);
        let mut all = Vec::new();
        let mut after: Option<Vec<u8>> = None;
        loop {
            match store.range(&under, Some(self.revision), after.as_deref(), PAGE) {
                Ok(page) => {
                    let more = page.more;
                    after = page.kvs.last().map(|kv| kv.key.clone());
                    all.extend(page.kvs);
                    if !more || after.is_none() {
                        return all;
                    }
                }
                Err(error) => {
                    self.unreadable.push(format!(
                        "the {kind:?} keys at revision {}: {error}",
                        self.revision
                    ));
                    return all;
                }
            }
        }
    }

    /// The allocations that hold hardware: every one that has not
    /// ended.
    pub fn occupying(&self) -> impl Iterator<Item = &Allocation> + '_ {
        self.allocations
            .values()
            .filter(|allocation| occupies(allocation.state()))
    }
}

/// Every key of the cluster's state follows the schema, and its value
/// is what the schema says it is: a workload record under a workload
/// key, an allocation under its own ID, an allocation ID under a GPU
/// claim, a carried state under the carry key.
#[derive(Clone, Copy, Debug, Default)]
pub struct StoreReadable;

impl Invariant<StoreSubject<'_>> for StoreReadable {
    fn name(&self) -> &'static str {
        "store_readable"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StoreSubject<'_>, out: &mut Vec<Violation>) {
        for unreadable in &subject.stored().unreadable {
            out.push(Violation::new(
                self.name(),
                self.severity(),
                unreadable.clone(),
            ));
        }
    }
}

/// GPU claims and allocations agree, both ways round:
///
/// * every claim names an allocation that exists, has not ended and
///   holds the GPU, as a rank or a spare;
/// * every GPU of an allocation that has not ended is claimed, by it.
///
/// Two occupying allocations that hold one GPU cannot both have its
/// claim: one of them fails the second rule.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClaimsMatchAllocations;

impl Invariant<StoreSubject<'_>> for ClaimsMatchAllocations {
    fn name(&self) -> &'static str {
        "claims_match_allocations"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StoreSubject<'_>, out: &mut Vec<Violation>) {
        let stored = subject.stored();
        let wrong = |what: String, gpu: GpuId, allocation: &AllocationId| {
            Violation::new(self.name(), self.severity(), what)
                .about(format!("gpu/{gpu}"))
                .about(format!("allocation/{allocation}"))
        };
        for (gpu, claimed_by) in &stored.claims {
            let what = match stored.allocations.get(claimed_by) {
                None => "which the store does not have".to_owned(),
                Some(allocation) if !occupies(allocation.state()) => {
                    format!("which is {}", allocation.state())
                }
                Some(allocation)
                    if !allocation.ranks().iter().any(|rank| rank.gpu == *gpu)
                        && !allocation.spares().contains(gpu) =>
                {
                    "which does not hold it".to_owned()
                }
                Some(_) => continue,
            };
            out.push(wrong(
                format!("GPU {gpu} is claimed by allocation {claimed_by}, {what}"),
                *gpu,
                claimed_by,
            ));
        }
        for allocation in stored.occupying() {
            let ranks = allocation.ranks().iter().map(|rank| rank.gpu);
            for gpu in ranks.chain(allocation.spares().iter().copied()) {
                let what = match stored.claims.get(&gpu) {
                    Some(claimed_by) if claimed_by == allocation.id() => continue,
                    Some(other) => format!("and the GPU is claimed by allocation {other}"),
                    None => "and the GPU is not claimed".to_owned(),
                };
                out.push(wrong(
                    format!(
                        "allocation {} ({}) holds GPU {gpu}, {what}",
                        allocation.id(),
                        allocation.state()
                    ),
                    gpu,
                    allocation.id(),
                ));
            }
        }
    }
}

/// Workload records and allocations agree:
///
/// * a record that says its workload runs names an allocation that
///   exists, has not ended, and is that workload's;
/// * a workload whose record says it waits has no allocation that
///   still holds hardware, and one whose record says it has ended has
///   none but one that is being released: a workload that completes or
///   is withdrawn has ended at once, and its hardware is handed back
///   after it;
/// * every allocation that holds hardware is of a workload that has a
///   record. One that has ended is kept for the record and may outlive
///   its workload's.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkloadRecordsConsistent;

impl Invariant<StoreSubject<'_>> for WorkloadRecordsConsistent {
    fn name(&self) -> &'static str {
        "workload_records_consistent"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StoreSubject<'_>, out: &mut Vec<Violation>) {
        let stored = subject.stored();
        let wrong = |what: String, workload: &WorkloadId, allocation: &AllocationId| {
            Violation::new(self.name(), self.severity(), what)
                .about(format!("workload/{workload}"))
                .about(format!("allocation/{allocation}"))
        };
        // The allocation each running workload says it runs on.
        let mut runs_on: BTreeMap<&WorkloadId, &AllocationId> = BTreeMap::new();
        for (id, record) in &stored.workloads {
            let WorkloadStatus::Running { running, .. } = &record.status else {
                continue;
            };
            runs_on.insert(id, &running.allocation);
            let named = &running.allocation;
            let what = match stored.allocations.get(named) {
                None => "which the store does not have".to_owned(),
                Some(allocation) if allocation.workload() != id => {
                    format!("which is workload {}'s", allocation.workload())
                }
                Some(allocation) if !occupies(allocation.state()) => {
                    format!("which is {}", allocation.state())
                }
                Some(_) => continue,
            };
            out.push(wrong(
                format!("workload {id} runs on allocation {named}, {what}"),
                id,
                named,
            ));
        }
        for allocation in stored.occupying() {
            let (id, workload) = (allocation.id(), allocation.workload());
            let what = match stored.workloads.get(workload) {
                None => "which has no record".to_owned(),
                Some(record) => match &record.status {
                    WorkloadStatus::Running { .. } if runs_on.get(workload) == Some(&id) => {
                        continue
                    }
                    WorkloadStatus::Running { running, .. } => {
                        format!("which runs on allocation {}", running.allocation)
                    }
                    _ if !record.is_live() && allocation.state() == AllocationState::Releasing => {
                        continue
                    }
                    other => format!("which is {}", other.kind()),
                },
            };
            out.push(wrong(
                format!(
                    "allocation {id} ({}) holds hardware for workload {workload}, {what}",
                    allocation.state()
                ),
                workload,
                id,
            ));
        }
    }
}

/// At most one engine leads, and its hold on the lead can end:
///
/// * there is at most one key under the leader prefix, and it is the
///   election's;
/// * it is held under a lease, so that it goes when its holder stops
///   renewing it: a leader key without one would outlive its leader
///   for ever;
/// * it holds a leader record, whose epoch is the revision the key
///   was taken at. A key that was taken a moment ago and still says an
///   earlier revision is on its way to being put right, and passes.
///
/// A store reads no clock, so whether the lease has run out *by now*
/// is not something a store can be asked: a lease that has run out
/// and not been reaped yet still holds its key. What can be told is
/// whether the key is under a lease that exists at all, and a key
/// never outlives its lease.
#[derive(Clone, Copy, Debug, Default)]
pub struct SingleLeader;

impl Invariant<StoreSubject<'_>> for SingleLeader {
    fn name(&self) -> &'static str {
        "single_leader"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StoreSubject<'_>, out: &mut Vec<Violation>) {
        let leaders = &subject.stored().leaders;
        let mut wrong = |what: String| out.push(Violation::new(self.name(), self.severity(), what));
        if leaders.len() > 1 {
            let keys: Vec<String> = leaders
                .iter()
                .map(|leader| String::from_utf8_lossy(&leader.key).into_owned())
                .collect();
            wrong(format!("there are {} leader keys: {keys:?}", leaders.len()));
        }
        for leader in leaders {
            let key = String::from_utf8_lossy(&leader.key);
            if leader.key != leader_key() {
                wrong(format!("{key} is a leader key and not the election's"));
            }
            if !leader.leased {
                wrong(format!(
                    "{key} is held under no lease: it would outlive its leader"
                ));
            }
            match &leader.record {
                None => wrong(format!("{key} does not hold a leader record")),
                Some(record) => {
                    let taken = leader.created.get();
                    let on_its_way = leader.version == 1 && record.epoch < taken;
                    if record.epoch != taken && !on_its_way {
                        wrong(format!(
                            "{key} says node {} leads in epoch {}, and the key was taken at \
                             revision {taken}",
                            record.node_id, record.epoch
                        ));
                    }
                }
            }
        }
    }
}

/// What the carried state refers to is there:
///
/// * every deadline is of an allocation the store has;
/// * every preemption in flight is filed under the workload it makes
///   room for, that workload has a record, and so has every victim.
///
/// A victim's allocation need not be there: one that has ended is
/// removed when it has been kept long enough, which may be before the
/// preemption is over.
#[derive(Clone, Copy, Debug, Default)]
pub struct CarryReferencesValid;

impl Invariant<StoreSubject<'_>> for CarryReferencesValid {
    fn name(&self) -> &'static str {
        "carry_references_valid"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StoreSubject<'_>, out: &mut Vec<Violation>) {
        let stored = subject.stored();
        let Some(carry) = &stored.carry else {
            return;
        };
        for (allocation, (state, deadline)) in &carry.deadlines {
            if !stored.allocations.contains_key(allocation) {
                out.push(
                    Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "the carried state has a deadline at {} ms for allocation \
                             {allocation} to leave {state}, and the store has no such allocation",
                            deadline.as_millis()
                        ),
                    )
                    .about(format!("allocation/{allocation}")),
                );
            }
        }
        for (workload, preemption) in &carry.preemptions_in_flight {
            let mut missing: BTreeSet<&WorkloadId> = BTreeSet::new();
            if !stored.workloads.contains_key(workload) {
                missing.insert(workload);
            }
            let requester = &preemption.requester.workload;
            if requester != workload {
                out.push(
                    Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "the preemption for workload {requester} is filed under workload \
                             {workload}"
                        ),
                    )
                    .about(format!("workload/{workload}"))
                    .about(format!("workload/{requester}")),
                );
            }
            for victim in &preemption.plan.victims {
                if !stored.workloads.contains_key(&victim.workload) {
                    missing.insert(&victim.workload);
                }
            }
            for gone in missing {
                out.push(
                    Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "the preemption in flight for workload {workload} refers to \
                             workload {gone}, which has no record"
                        ),
                    )
                    .about(format!("workload/{workload}"))
                    .about(format!("workload/{gone}")),
                );
            }
        }
    }
}
