//! The invariants of the cluster state, checked on the store itself.
//!
//! [`assert_invariants`] reads the keys of a store at one revision and
//! holds them against each other. It trusts nothing an engine keeps in
//! memory: what it finds is what the next engine to start on the store
//! would find.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::DeserializeOwned;

use topsched_runtime::core::index::occupies;
use topsched_runtime::core::model::reservation::{Reservation, ReservationState};
use topsched_runtime::prelude::*;
use topsched_runtime::store::keys::prefix;
use topsched_runtime::store::{AnyCodec, Codec, SCHEMA_V1};

/// The most violations of one kind that are spelled out; the rest are
/// counted.
const MOST_OF_A_KIND: usize = 12;

/// What a store holds of the cluster's state, at one revision.
#[derive(Debug, Default)]
pub struct Stored {
    /// The revision it was read at.
    pub revision: Revision,
    pub workloads: BTreeMap<WorkloadId, WorkloadRecord>,
    pub allocations: BTreeMap<AllocationId, Allocation>,
    pub reservations: Vec<Reservation>,
    /// The GPU claims: which allocation each claimed GPU is said to be
    /// held by.
    pub claims: BTreeMap<GpuId, AllocationId>,
    pub queues: BTreeMap<QueueId, Queue>,
}

/// Every value under the keys of `kind`, by key, at `at`. What cannot
/// be read is a violation.
fn read<T: DeserializeOwned>(
    store: &dyn KvStore,
    kind: KeyKind,
    at: Revision,
    violations: &mut Vec<String>,
) -> Vec<(Key, T)> {
    let under = prefix(kind);
    let mut values = Vec::new();
    let mut after: Option<Vec<u8>> = None;
    loop {
        let page = match store.range(&under, Some(at), after.as_deref(), 1_000) {
            Ok(page) => page,
            Err(error) => {
                violations.push(format!("{kind:?} keys cannot be read at {at}: {error}"));
                return values;
            }
        };
        let more = page.more;
        after = page.kvs.last().map(|kv| kv.key.clone());
        for kv in page.kvs {
            let name = String::from_utf8_lossy(&kv.key).into_owned();
            let Ok(key) = Key::parse(&kv.key) else {
                violations.push(format!("{name} is no key of the schema"));
                continue;
            };
            match AnyCodec::default().decode_as::<T>(&kv.value, SCHEMA_V1) {
                Ok(value) => values.push((key, value)),
                Err(error) => violations.push(format!("{name} cannot be decoded: {error}")),
            }
        }
        if !more || after.is_none() {
            return values;
        }
    }
}

impl Stored {
    /// Reads the cluster state of `store` at `at`, or as it is now.
    /// What cannot be read goes to `violations`.
    pub fn read(store: &dyn KvStore, at: Option<Revision>, violations: &mut Vec<String>) -> Self {
        let at = at.unwrap_or_else(|| store.current_revision());
        let mut stored = Self {
            revision: at,
            ..Self::default()
        };
        for (key, record) in read::<WorkloadRecord>(store, KeyKind::Workload, at, violations) {
            match key.workload_id() {
                Ok(id) => {
                    stored.workloads.insert(id, record);
                }
                Err(error) => violations.push(format!("{key}: {error}")),
            }
        }
        for (key, allocation) in read::<Allocation>(store, KeyKind::Allocation, at, violations) {
            if key.id() != allocation.id().as_str() {
                violations.push(format!("{key} holds allocation {}", allocation.id()));
            }
            stored
                .allocations
                .insert(allocation.id().clone(), allocation);
        }
        for (_, reservation) in read::<Reservation>(store, KeyKind::Reservation, at, violations) {
            stored.reservations.push(reservation);
        }
        for (key, allocation) in read::<AllocationId>(store, KeyKind::GpuClaim, at, violations) {
            match key.gpu() {
                Ok(gpu) => {
                    stored.claims.insert(gpu, allocation);
                }
                Err(error) => violations.push(format!("{key}: {error}")),
            }
        }
        for (_, queue) in read::<Queue>(store, KeyKind::Queue, at, violations) {
            stored.queues.insert(queue.id().clone(), queue);
        }
        stored
    }

    /// The allocations that hold GPUs: every one that has not ended.
    pub fn occupying(&self) -> impl Iterator<Item = &Allocation> + '_ {
        self.allocations
            .values()
            .filter(|allocation| occupies(allocation.state()))
    }

    /// How many keys of the cluster's state there are.
    pub fn len(&self) -> usize {
        self.workloads.len()
            + self.allocations.len()
            + self.reservations.len()
            + self.claims.len()
            + self.queues.len()
    }
}

/// Violations of one kind: the first few spelled out, the rest counted.
struct Found<'a> {
    all: &'a mut Vec<String>,
    kind: &'static str,
    count: usize,
}

impl<'a> Found<'a> {
    fn new(all: &'a mut Vec<String>, kind: &'static str) -> Self {
        Self {
            all,
            kind,
            count: 0,
        }
    }

    fn push(&mut self, what: String) {
        self.count += 1;
        if self.count <= MOST_OF_A_KIND {
            self.all.push(format!("{}: {what}", self.kind));
        }
    }
}

impl Drop for Found<'_> {
    fn drop(&mut self) {
        if self.count > MOST_OF_A_KIND {
            self.all.push(format!(
                "{}: and {} more",
                self.kind,
                self.count - MOST_OF_A_KIND
            ));
        }
    }
}

/// Checks the invariants of the cluster state in `store`, at the
/// revision `at` or as it is now, and returns every violation it
/// finds; nothing, as it should be.
///
/// The store is read directly and at one revision, so the check is of
/// one state the store was in, whoever writes meanwhile.
///
/// 1. **Claims and allocations agree.** Every GPU claim names an
///    allocation that exists, occupies and holds that GPU, and is the
///    only occupying allocation that does. Every GPU of an occupying
///    allocation is claimed, by it.
/// 2. **No GPU is held twice**: no two occupying allocations hold one
///    GPU.
/// 3. **No workload has two live allocations.**
/// 4. **Every Running workload has its allocation**: its record names
///    an allocation that exists, occupies and is the workload's.
/// 5. **Quota in use is what is held.** For every queue and GPU model,
///    what the Running records charge the queue with is what their
///    allocations hold, and is within the queue's limit.
/// 6. **Every Active reservation belongs to a Pending workload.**
pub fn assert_invariants(store: &dyn KvStore, at: Option<Revision>) -> Vec<String> {
    let mut violations = Vec::new();
    let stored = Stored::read(store, at, &mut violations);
    check(&stored, &mut violations);
    if !violations.is_empty() {
        violations.insert(0, format!("at revision {}", stored.revision));
    }
    violations
}

/// The invariants of [`assert_invariants`], on what was read.
pub fn check(stored: &Stored, violations: &mut Vec<String>) {
    // Who holds each GPU, by the allocations.
    let mut holders: BTreeMap<GpuId, Vec<&AllocationId>> = BTreeMap::new();
    for allocation in stored.occupying() {
        for gpu in allocation.gpus() {
            holders.entry(gpu).or_default().push(allocation.id());
        }
    }

    // 1. Claims and allocations agree.
    {
        let mut found = Found::new(violations, "claims");
        for (gpu, claimed_by) in &stored.claims {
            match stored.allocations.get(claimed_by) {
                None => found.push(format!(
                    "GPU {gpu} is claimed by {claimed_by}, which does not exist"
                )),
                Some(allocation) if !occupies(allocation.state()) => found.push(format!(
                    "GPU {gpu} is claimed by {claimed_by}, which is {:?}",
                    allocation.state()
                )),
                Some(allocation) if !allocation.gpus().contains(gpu) => found.push(format!(
                    "GPU {gpu} is claimed by {claimed_by}, which does not hold it"
                )),
                Some(_) => {}
            }
            let held_by = holders.get(gpu).map_or(0, Vec::len);
            if held_by != 1 {
                found.push(format!(
                    "GPU {gpu} is claimed and is held by {held_by} occupying allocations"
                ));
            }
        }
        for allocation in stored.occupying() {
            for gpu in allocation.gpus() {
                match stored.claims.get(&gpu) {
                    Some(claimed_by) if claimed_by == allocation.id() => {}
                    Some(other) => found.push(format!(
                        "GPU {gpu} of {} ({:?}) is claimed by {other}",
                        allocation.id(),
                        allocation.state()
                    )),
                    None => found.push(format!(
                        "GPU {gpu} of {} ({:?}) is not claimed",
                        allocation.id(),
                        allocation.state()
                    )),
                }
            }
        }
    }

    // 2. No GPU is held twice.
    {
        let mut found = Found::new(violations, "double hold");
        for (gpu, by) in &holders {
            if by.len() > 1 {
                found.push(format!("GPU {gpu} is held by {by:?}"));
            }
        }
    }

    // 3. No workload has two live allocations.
    let mut live: BTreeMap<&WorkloadId, Vec<&AllocationId>> = BTreeMap::new();
    for allocation in stored.occupying() {
        live.entry(allocation.workload())
            .or_default()
            .push(allocation.id());
    }
    {
        let mut found = Found::new(violations, "two allocations");
        for (workload, allocations) in &live {
            if allocations.len() > 1 {
                found.push(format!("workload {workload} has {allocations:?}"));
            }
        }
    }

    // 4. Every Running workload has its allocation; and
    // 5. quota in use is what is held.
    let mut charged: BTreeMap<(QueueId, GpuModel), u32> = BTreeMap::new();
    let mut held: BTreeMap<(QueueId, GpuModel), u32> = BTreeMap::new();
    {
        let mut found = Found::new(violations, "running");
        for (id, record) in &stored.workloads {
            let WorkloadStatus::Running { running, .. } = &record.status else {
                continue;
            };
            let of = (running.queue.clone(), running.model.clone());
            *charged.entry(of.clone()).or_default() += running.gpus;
            match stored.allocations.get(&running.allocation) {
                None => found.push(format!(
                    "workload {id} runs on {}, which does not exist",
                    running.allocation
                )),
                Some(allocation) if allocation.workload() != id => found.push(format!(
                    "workload {id} runs on {}, which is workload {}'s",
                    running.allocation,
                    allocation.workload()
                )),
                Some(allocation) if !occupies(allocation.state()) => found.push(format!(
                    "workload {id} runs on {}, which is {:?}",
                    running.allocation,
                    allocation.state()
                )),
                Some(allocation) => {
                    *held.entry(of).or_default() += allocation.gpus().len() as u32;
                }
            }
        }
    }
    {
        let mut found = Found::new(violations, "quota");
        let pairs: BTreeSet<&(QueueId, GpuModel)> = charged.keys().chain(held.keys()).collect();
        for pair in pairs {
            let (queue, model) = pair;
            let in_use = charged.get(pair).copied().unwrap_or(0);
            let holds = held.get(pair).copied().unwrap_or(0);
            if in_use != holds {
                found.push(format!(
                    "queue {queue} is charged {in_use} {model} and its running workloads hold \
                     {holds}"
                ));
            }
            match stored.queues.get(queue) {
                None => found.push(format!("queue {queue} holds GPUs and does not exist")),
                Some(known) if in_use > known.quota().limit_for(model) => found.push(format!(
                    "queue {queue} is charged {in_use} {model}, above its limit of {}",
                    known.quota().limit_for(model)
                )),
                Some(_) => {}
            }
        }
    }

    // 6. Every Active reservation belongs to a Pending workload.
    {
        let mut found = Found::new(violations, "reservation");
        for reservation in &stored.reservations {
            if reservation.state() != ReservationState::Active {
                continue;
            }
            let (id, workload) = (reservation.id(), reservation.workload());
            match stored.workloads.get(workload).map(|record| &record.status) {
                Some(WorkloadStatus::Pending(_)) => {}
                Some(other) => found.push(format!(
                    "reservation {id} is active for workload {workload}, which is {}",
                    other.kind()
                )),
                None => found.push(format!(
                    "reservation {id} is active for workload {workload}, which does not exist"
                )),
            }
        }
    }
}

/// [`assert_invariants`], failing with every violation at once.
#[track_caller]
pub fn expect_invariants(store: &dyn KvStore, at: Option<Revision>, context: &str) {
    let violations = assert_invariants(store, at);
    assert!(
        violations.is_empty(),
        "{context}: {} invariant violation(s):\n  {}",
        violations.len() - 1,
        violations.join("\n  ")
    );
}
