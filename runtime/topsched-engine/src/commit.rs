//! Committing what a cycle decided: each [`CommitUnit`] as one store
//! transaction.
//!
//! A cycle changes nothing; it hands back units. [`commit_cycle`]
//! writes them to the store, in order, each with [`build_txn`]: one
//! transaction that goes through whole or not at all, and only if
//!
//! * this engine still leads: the **fence**, the compare of
//!   [`Elector::fence_compare`], is the first condition of every
//!   transaction;
//! * nothing the unit builds on has changed since the mirror read it:
//!   every allocation it moves or removes and every workload it
//!   touches is compared by the revision of its key;
//! * every GPU it takes is free: the GPU's claim key is missing, or
//!   already names the allocation that takes it.
//!
//! A unit whose conditions fail is a **conflict**: the store is as it
//! was, the units after it are not tried, since they may build on it,
//! and the next cycle decides again on what is now true. If it was the
//! fence that failed, another engine leads: this one steps down, and
//! the report says [`EngineError::Fenced`].
//!
//! # The size of a unit
//!
//! A unit is one transaction, so it must fit one: a placement costs
//! two operations for each GPU, the compare of its claim and the put,
//! and a handful more. A store with the default limit of 10 000
//! operations takes a gang of just under 5 000 GPUs;
//! [`open_store`](crate::engine::open_store) opens stores with
//! [`ENGINE_STORE_LIMITS`](crate::engine::ENGINE_STORE_LIMITS), which
//! take one of over 500 000. A unit the store refuses for its size is
//! reported as a conflict of that unit: the units before it and the
//! carried state are committed all the same.
//!
//! # What a unit writes
//!
//! | Part of the unit | Keys |
//! | --- | --- |
//! | Allocation added, moved or removed | The allocation's key, put or deleted. |
//! | An allocation starts or stops holding a GPU | The GPU's claim key, put or deleted, in the same transaction. |
//! | Reservation added, moved or removed | The reservation's key. |
//! | Health record | The component's health key. |
//! | Queue operations on a workload | The workload's [`WorkloadRecord`], as the operations leave it. |
//! | Usage charged | The usage history. |
//!
//! Quota is not written: it is recounted from the running workloads.
//!
//! # The carried state
//!
//! After the last unit that committed, the cycle's [`CarryState`] is
//! written in a transaction of its own, fenced like the others.
//!
//! The carried state a cycle hands back describes the cycle's whole
//! output. If only some units committed, [`commit_cycle`] writes what
//! fits them: for everything a unit that did not commit was about, the
//! carried state says what it said before the cycle; for everything
//! else, what the cycle says now. [`prune_carry`] then drops what the
//! cluster no longer has. An engine that stops between the last unit
//! and the carried state leaves the old one behind; whoever leads next
//! prunes it before the first cycle, so no cycle is ever refused its
//! inputs over it.
//!
//! # Notices
//!
//! The [`CommitReport`] lists the notices of the units that committed,
//! in order, each with its [`NoticeId`]. Notices of units that did not
//! commit are not in it: what was not decided is not announced.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::Serialize;

use topsched_core::admission::SavedWorkload;
use topsched_core::cycle::decisions::{apply_queue_ops, CycleOutput, QueueOp};
use topsched_core::prelude::{
    Allocation, AllocationId, AllocationState, CarryState, ClusterSnapshot, CommitUnit,
    DecisionKind, Delta, GpuId, Notice, PendingEntry, QueueId, QueueState, QuotaLedger,
    Reservation, ReservationId, Revision, Timestamp, UsageHistory, WorkloadId,
};
use topsched_store::codec::{AnyCodec, Codec, JsonCodec, SCHEMA_V1};
use topsched_store::keys::Key;
use topsched_store::txn::{Compare, CompareTarget, Op, TxnRequest};
use topsched_store::{KeyValue, KvStore, StoreError};

use crate::leader::Elector;
use crate::lifecycle_driver::NoticeId;
use crate::snapshot_feed::{
    held_gpus, ClaimMismatch, Mirror, UsageRecord, WorkloadRecord, WorkloadStatus, USAGE_KEY,
};
use crate::telemetry::EngineMetrics;
use crate::{EngineError, Result};

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    Ok(JsonCodec.encode(value, SCHEMA_V1)?)
}

fn show(key: &[u8]) -> String {
    String::from_utf8_lossy(key).into_owned()
}

/// The unit cannot be written as a transaction against this mirror.
fn misfit(unit: &CommitUnit, what: impl fmt::Display) -> EngineError {
    EngineError::Mirror(format!(
        "unit {} ({}) does not fit the mirror: {what}",
        unit.seq, unit.kind
    ))
}

/// What a transaction writes, by key: a value to put, or `None` to
/// delete. A key is written once however many parts of the unit touch
/// it; the last word counts.
#[derive(Default)]
struct Writes(BTreeMap<Vec<u8>, Option<Vec<u8>>>);

impl Writes {
    fn put<T: Serialize>(&mut self, key: &Key, value: &T) -> Result<()> {
        self.0.insert(key.to_bytes(), Some(encode(value)?));
        Ok(())
    }

    fn delete(&mut self, key: &Key) {
        self.0.insert(key.to_bytes(), None);
    }

    fn into_ops(self) -> Vec<Op> {
        self.0
            .into_iter()
            .map(|(key, value)| match value {
                Some(value) => Op::put(key, value),
                None => Op::delete(key),
            })
            .collect()
    }
}

/// The transaction that commits `unit`.
///
/// `mirror` is the store as the engine knows it when the unit commits,
/// and `queue_view` the queues then: for the first unit of a cycle the
/// mirror the cycle read, for a later one that mirror with the earlier
/// units written to it. `fence` is the leader's
/// [`fence_compare`](Elector::fence_compare).
///
/// The compares:
///
/// * the fence;
/// * for an allocation the unit adds: its key is missing, and the claim
///   key of each of its rank and spare GPUs is missing, or already
///   names this allocation, or names an allocation that gives the GPU
///   up in this same unit;
/// * for an allocation the unit moves or removes: its key was last
///   written at the revision the mirror has for it;
/// * for a reservation: its key is missing if the unit adds it, there
///   if the unit moves or removes it;
/// * for each workload a queue operation touches: its key was last
///   written at the revision the mirror has for it.
///
/// The operations, if every compare holds, are those of the
/// [module documentation](self#what-a-unit-writes). There are none for
/// the case that one does not: a refused unit changes nothing.
///
/// Usage is charged as of the latest time a queue operation of the
/// unit carries: a cycle charges usage in the unit that ends the run,
/// at the time it ended. The stored history is advanced to that time
/// in whole decay steps only, so that what is written at every charge
/// still decays: its time may be up to one step, a 64th of the
/// half-life, behind.
///
/// A unit that writes nothing still gets its transaction, of the fence
/// alone: its notices are released only by a leader.
///
/// # Errors
///
/// [`EngineError::Mirror`] if the unit does not fit the mirror: it
/// moves an allocation the mirror does not have, or to a state it
/// cannot move to; takes a GPU the mirror shows claimed by an
/// allocation that keeps it; touches a workload without a record; or
/// holds a queue operation the queues refuse. A cycle run on this
/// mirror makes no such unit; one run on an older mirror may.
pub fn build_txn(
    unit: &CommitUnit,
    mirror: &Mirror,
    fence: Compare,
    queue_view: &QueueState,
) -> Result<TxnRequest> {
    let view = MirrorView {
        mirror,
        queues: queue_view,
    };
    Ok(plan_unit(unit, &view, fence)?.txn)
}

/// What the building of a transaction needs to know of the store.
trait StoreView {
    fn allocation(&self, id: &AllocationId) -> Option<&Allocation>;
    fn allocation_revision(&self, id: &AllocationId) -> Option<Revision>;
    fn reservation(&self, id: &ReservationId) -> Option<&Reservation>;
    fn claim(&self, gpu: GpuId) -> Option<&AllocationId>;
    fn record(&self, id: &WorkloadId) -> Option<(&WorkloadRecord, Revision)>;
    /// Everything the queues hold about the workload.
    fn saved(&self, id: &WorkloadId) -> SavedWorkload;
    fn quota(&self) -> &QuotaLedger;
    fn history(&self) -> &UsageHistory;
    fn base(&self) -> &Mirror;
}

/// A mirror as it is, with queues given beside it.
struct MirrorView<'a> {
    mirror: &'a Mirror,
    queues: &'a QueueState,
}

impl StoreView for MirrorView<'_> {
    fn allocation(&self, id: &AllocationId) -> Option<&Allocation> {
        self.mirror.snapshot.allocation(id)
    }
    fn allocation_revision(&self, id: &AllocationId) -> Option<Revision> {
        self.mirror.allocation_revs.get(id).copied()
    }
    fn reservation(&self, id: &ReservationId) -> Option<&Reservation> {
        self.mirror.snapshot.reservation(id)
    }
    fn claim(&self, gpu: GpuId) -> Option<&AllocationId> {
        self.mirror.claims.get(&gpu)
    }
    fn record(&self, id: &WorkloadId) -> Option<(&WorkloadRecord, Revision)> {
        self.mirror
            .records
            .get(id)
            .map(|(record, revision)| (record, *revision))
    }
    fn saved(&self, id: &WorkloadId) -> SavedWorkload {
        self.queues.save(id)
    }
    fn quota(&self) -> &QuotaLedger {
        &self.mirror.quota
    }
    fn history(&self) -> &UsageHistory {
        &self.mirror.history
    }
    fn base(&self) -> &Mirror {
        self.mirror
    }
}

/// What a unit changes of what a [`StoreView`] shows, once its
/// transaction has gone through.
#[derive(Default)]
struct Effects {
    /// Allocations written: as they are now, or `None` if deleted.
    allocations: Vec<(AllocationId, Option<Allocation>)>,
    reservations: Vec<(ReservationId, Option<Reservation>)>,
    /// Claims written, in order: the last word on a GPU counts.
    claims: Vec<(GpuId, Option<AllocationId>)>,
    /// Records written.
    records: Vec<(WorkloadId, WorkloadRecord)>,
    /// What the queues hold about each workload the unit touched.
    saved: Vec<(WorkloadId, SavedWorkload)>,
    quota: Option<QuotaLedger>,
    history: Option<UsageHistory>,
}

/// A mirror with the units a commit has written so far laid over it:
/// what the mirror will show once it has watched them. Only what the
/// units changed is held; the rest is read through to the mirror.
struct Overlay<'a> {
    mirror: &'a Mirror,
    allocations: BTreeMap<AllocationId, Option<(Allocation, Revision)>>,
    reservations: BTreeMap<ReservationId, Option<Reservation>>,
    claims: BTreeMap<GpuId, Option<AllocationId>>,
    records: BTreeMap<WorkloadId, (WorkloadRecord, Revision)>,
    saved: BTreeMap<WorkloadId, SavedWorkload>,
    quota: Option<QuotaLedger>,
    history: Option<UsageHistory>,
}

impl<'a> Overlay<'a> {
    fn new(mirror: &'a Mirror) -> Self {
        Self {
            mirror,
            allocations: BTreeMap::new(),
            reservations: BTreeMap::new(),
            claims: BTreeMap::new(),
            records: BTreeMap::new(),
            saved: BTreeMap::new(),
            quota: None,
            history: None,
        }
    }

    /// Lays over what a unit that committed at `revision` changed.
    fn advance(&mut self, effects: Effects, revision: Revision) {
        for (id, allocation) in effects.allocations {
            self.allocations
                .insert(id, allocation.map(|allocation| (allocation, revision)));
        }
        self.reservations.extend(effects.reservations);
        self.claims.extend(effects.claims);
        for (id, record) in effects.records {
            self.records.insert(id, (record, revision));
        }
        self.saved.extend(effects.saved);
        if effects.quota.is_some() {
            self.quota = effects.quota;
        }
        if effects.history.is_some() {
            self.history = effects.history;
        }
    }

    /// Every allocation of one of `workloads`.
    fn allocations_of(&self, workloads: &BTreeSet<WorkloadId>) -> Vec<AllocationId> {
        let laid_over = self
            .allocations
            .iter()
            .filter_map(|(id, allocation)| Some((id, &allocation.as_ref()?.0)));
        let beneath = self
            .mirror
            .snapshot
            .allocations()
            .iter()
            .filter(|(id, _)| !self.allocations.contains_key(*id));
        laid_over
            .chain(beneath)
            .filter(|(_, allocation)| workloads.contains(allocation.workload()))
            .map(|(id, _)| id.clone())
            .collect()
    }
}

impl StoreView for Overlay<'_> {
    fn allocation(&self, id: &AllocationId) -> Option<&Allocation> {
        match self.allocations.get(id) {
            Some(laid_over) => laid_over.as_ref().map(|(allocation, _)| allocation),
            None => self.mirror.snapshot.allocation(id),
        }
    }
    fn allocation_revision(&self, id: &AllocationId) -> Option<Revision> {
        match self.allocations.get(id) {
            Some(laid_over) => laid_over.as_ref().map(|(_, revision)| *revision),
            None => self.mirror.allocation_revs.get(id).copied(),
        }
    }
    fn reservation(&self, id: &ReservationId) -> Option<&Reservation> {
        match self.reservations.get(id) {
            Some(laid_over) => laid_over.as_ref(),
            None => self.mirror.snapshot.reservation(id),
        }
    }
    fn claim(&self, gpu: GpuId) -> Option<&AllocationId> {
        match self.claims.get(&gpu) {
            Some(laid_over) => laid_over.as_ref(),
            None => self.mirror.claims.get(&gpu),
        }
    }
    fn record(&self, id: &WorkloadId) -> Option<(&WorkloadRecord, Revision)> {
        self.records
            .get(id)
            .or_else(|| self.mirror.records.get(id))
            .map(|(record, revision)| (record, *revision))
    }
    fn saved(&self, id: &WorkloadId) -> SavedWorkload {
        match self.saved.get(id) {
            Some(laid_over) => laid_over.clone(),
            None => self.mirror.queues.save(id),
        }
    }
    fn quota(&self) -> &QuotaLedger {
        self.quota.as_ref().unwrap_or(&self.mirror.quota)
    }
    fn history(&self) -> &UsageHistory {
        self.history.as_ref().unwrap_or(&self.mirror.history)
    }
    fn base(&self) -> &Mirror {
        self.mirror
    }
}

/// A unit as a transaction, with what it changes.
struct Planned {
    txn: TxnRequest,
    effects: Effects,
}

fn plan_unit<V: StoreView>(unit: &CommitUnit, view: &V, fence: Compare) -> Result<Planned> {
    let mut compares = vec![fence];
    let mut writes = Writes::default();
    let mut effects = Effects::default();
    cluster_part(unit, view, &mut compares, &mut writes, &mut effects)?;
    workload_part(unit, view, &mut compares, &mut writes, &mut effects)?;
    Ok(Planned {
        txn: TxnRequest::when(compares).then(writes.into_ops()),
        effects,
    })
}

/// The allocations, reservations, claims and health records of a unit.
fn cluster_part<V: StoreView>(
    unit: &CommitUnit,
    view: &V,
    compares: &mut Vec<Compare>,
    writes: &mut Writes,
    effects: &mut Effects,
) -> Result<()> {
    if unit.deltas.is_empty() {
        return Ok(());
    }
    // What the unit leaves of each allocation and reservation it
    // touches: `None` once removed.
    let mut allocations: BTreeMap<AllocationId, Option<Allocation>> = BTreeMap::new();
    let mut added: BTreeSet<AllocationId> = BTreeSet::new();
    let mut reservations: BTreeMap<ReservationId, Option<Reservation>> = BTreeMap::new();

    for delta in &unit.deltas {
        match delta {
            Delta::AddAllocation(allocation) => {
                let id = allocation.id();
                let there = match allocations.get(id) {
                    Some(left) => left.is_some(),
                    None => view.allocation(id).is_some(),
                };
                if there {
                    return Err(misfit(unit, format_args!("allocation {id} already exists")));
                }
                allocations.insert(id.clone(), Some(allocation.clone()));
                added.insert(id.clone());
            }
            Delta::RemoveAllocation(id) => {
                let there = match allocations.get(id) {
                    Some(left) => left.is_some(),
                    None => view.allocation(id).is_some(),
                };
                if !there {
                    return Err(misfit(unit, format_args!("there is no allocation {id}")));
                }
                allocations.insert(id.clone(), None);
            }
            Delta::SetAllocationState { id, state } => {
                let current = match allocations.get(id) {
                    Some(left) => left.clone(),
                    None => view.allocation(id).cloned(),
                };
                let Some(mut allocation) = current else {
                    return Err(misfit(unit, format_args!("there is no allocation {id}")));
                };
                allocation
                    .transition_to(*state)
                    .map_err(|error| misfit(unit, format_args!("allocation {id}: {error}")))?;
                allocations.insert(id.clone(), Some(allocation));
            }
            Delta::AddReservation(reservation) => {
                let id = reservation.id();
                let there = match reservations.get(id) {
                    Some(left) => left.is_some(),
                    None => view.reservation(id).is_some(),
                };
                if there {
                    return Err(misfit(
                        unit,
                        format_args!("reservation {id} already exists"),
                    ));
                }
                reservations.insert(id.clone(), Some(reservation.clone()));
            }
            Delta::RemoveReservation(id) => {
                let there = match reservations.get(id) {
                    Some(left) => left.is_some(),
                    None => view.reservation(id).is_some(),
                };
                if !there {
                    return Err(misfit(unit, format_args!("there is no reservation {id}")));
                }
                reservations.insert(id.clone(), None);
            }
            Delta::SetReservationState { id, state } => {
                let current = match reservations.get(id) {
                    Some(left) => left.clone(),
                    None => view.reservation(id).cloned(),
                };
                let Some(reservation) = current else {
                    return Err(misfit(unit, format_args!("there is no reservation {id}")));
                };
                if !reservation.state().can_transition_to(*state) {
                    return Err(misfit(
                        unit,
                        format_args!(
                            "reservation {id} is {} and cannot become {state}",
                            reservation.state()
                        ),
                    ));
                }
                let moved = Reservation::new(
                    reservation.id().clone(),
                    reservation.workload().clone(),
                    reservation.claims().to_vec(),
                    reservation.created_at(),
                    reservation.expected_start(),
                    reservation.expires_at(),
                    *state,
                )
                .map_err(|error| misfit(unit, format_args!("reservation {id}: {error}")))?;
                reservations.insert(id.clone(), Some(moved));
            }
            Delta::Health(record) => writes.put(&Key::health(&record.component()), record)?,
            other => {
                return Err(misfit(
                    unit,
                    format_args!("a delta this engine does not know: {other:?}"),
                ))
            }
        }
    }

    // The allocation keys, and the claims given up. Claims taken come
    // after, so that a GPU one allocation gives up and another takes in
    // the same unit ends up claimed.
    let holds = |allocation: Option<&Allocation>| -> BTreeSet<GpuId> {
        allocation
            .map(held_gpus)
            .unwrap_or_default()
            .into_iter()
            .collect()
    };
    for (id, after) in &allocations {
        let key = Key::allocation(id);
        let before = view.allocation(id);
        match before {
            Some(_) => {
                let Some(revision) = view.allocation_revision(id) else {
                    return Err(misfit(
                        unit,
                        format_args!("the mirror has no key revision for allocation {id}"),
                    ));
                };
                compares.push(Compare::unchanged_since(key.to_bytes(), revision));
            }
            None => compares.push(Compare::missing(key.to_bytes())),
        }
        match after {
            Some(allocation) if before != Some(allocation) => {
                writes.put(&key, allocation)?;
                effects
                    .allocations
                    .push((id.clone(), Some(allocation.clone())));
            }
            Some(_) => {}
            None => {
                writes.delete(&key);
                effects.allocations.push((id.clone(), None));
            }
        }
        let still = holds(after.as_ref());
        for gpu in holds(before).difference(&still) {
            // Only a claim that is this allocation's is taken away.
            if view.claim(*gpu) == Some(id) {
                writes.delete(&Key::gpu_claim(*gpu));
                effects.claims.push((*gpu, None));
            }
        }
    }
    for (id, after) in &allocations {
        let had = holds(view.allocation(id));
        for gpu in holds(after.as_ref()) {
            if had.contains(&gpu) && !added.contains(id) {
                // Held before and after by an allocation that only
                // moved: its key's revision guards it.
                continue;
            }
            let key = Key::gpu_claim(gpu);
            match view.claim(gpu) {
                None => {
                    compares.push(Compare::missing(key.to_bytes()));
                    writes.put(&key, id)?;
                    effects.claims.push((gpu, Some(id.clone())));
                }
                Some(owner) if owner == id => {
                    compares.push(Compare::value_is(key.to_bytes(), encode(owner)?));
                }
                Some(owner) => {
                    // Taken over from an allocation that gives the GPU
                    // up in this unit, or not at all.
                    let given_up = allocations
                        .get(owner)
                        .is_some_and(|left| !holds(left.as_ref()).contains(&gpu));
                    if !given_up {
                        return Err(misfit(
                            unit,
                            format_args!(
                                "allocation {id} takes GPU {gpu}, which is claimed by \
                                 allocation {owner}"
                            ),
                        ));
                    }
                    compares.push(Compare::value_is(key.to_bytes(), encode(owner)?));
                    writes.put(&key, id)?;
                    effects.claims.push((gpu, Some(id.clone())));
                }
            }
        }
    }

    for (id, after) in &reservations {
        let key = Key::reservation(id);
        let before = view.reservation(id);
        compares.push(match before {
            Some(_) => Compare::exists(key.to_bytes()),
            None => Compare::missing(key.to_bytes()),
        });
        match after {
            Some(reservation) if before != Some(reservation) => {
                writes.put(&key, reservation)?;
                effects
                    .reservations
                    .push((id.clone(), Some(reservation.clone())));
            }
            Some(_) => {}
            None => {
                writes.delete(&key);
                effects.reservations.push((id.clone(), None));
            }
        }
    }
    Ok(())
}

/// The latest time a queue operation of the unit carries.
fn latest_time(ops: &[QueueOp]) -> Option<Timestamp> {
    ops.iter()
        .filter_map(|op| match op {
            QueueOp::RecordAttempt { at, .. }
            | QueueOp::Finish { at, .. }
            | QueueOp::Requeue { at, .. } => Some(*at),
            _ => None,
        })
        .max()
}

/// The latest time at or before `at` to which a history last updated
/// at `last` can be advanced without leaving part of a decay step
/// behind: `last` plus the whole steps that fit.
///
/// A [`UsageRecord`] does not hold how far a history is into its next
/// decay step. A history written at every charge and read back would
/// start that step afresh each time, and on a busy cluster, where
/// charges come more often than a step is long, would never decay.
/// Advancing only by whole steps loses nothing: the time that does not
/// fill a step stays between the record's time and now.
fn step_aligned(last: Timestamp, at: Timestamp, half_life: u64) -> Timestamp {
    const STEPS_PER_HALF_LIFE: u128 = 64;
    let elapsed = u128::from(at.saturating_sub(last).as_millis());
    if half_life == 0 {
        // Nothing is remembered: any time passing clears the history.
        return at.max(last);
    }
    let half_life = u128::from(half_life);
    let steps = elapsed * STEPS_PER_HALF_LIFE / half_life;
    // Rounded up, so that the steps are applied in full; still within
    // the time that has passed.
    let whole = (steps * half_life)
        .div_ceil(STEPS_PER_HALF_LIFE)
        .min(elapsed);
    last.checked_add(topsched_core::prelude::DurationMs::from_millis(
        u64::try_from(whole).unwrap_or(u64::MAX),
    ))
    .unwrap_or(at)
}

/// The workload records and the usage history of a unit.
fn workload_part<V: StoreView>(
    unit: &CommitUnit,
    view: &V,
    compares: &mut Vec<Compare>,
    writes: &mut Writes,
    effects: &mut Effects,
) -> Result<()> {
    // A submission the cycle refused before it ever waited has no
    // queue operation: its record is all there is to change.
    if let (DecisionKind::Rejected, Some(workload)) = (unit.kind, &unit.workload) {
        let touched = unit
            .queue_ops
            .iter()
            .any(|op| op.workload() == Some(workload));
        if let (false, Some((record, revision))) = (touched, view.record(workload)) {
            if record.status == WorkloadStatus::Submitted {
                let key = Key::workload(workload);
                compares.push(Compare::unchanged_since(key.to_bytes(), revision));
                let ended = WorkloadRecord {
                    spec: record.spec.clone(),
                    status: WorkloadStatus::Ended,
                };
                writes.put(&key, &ended)?;
                effects.records.push((workload.clone(), ended));
            }
        }
    }
    if unit.queue_ops.is_empty() {
        return Ok(());
    }

    // A queue state of the workloads the unit touches and no others,
    // each as the queues have it now.
    let mut affected: Vec<&WorkloadId> = Vec::new();
    for op in &unit.queue_ops {
        if let Some(workload) = op.workload() {
            if !affected.contains(&workload) {
                affected.push(workload);
            }
        }
    }
    let mut scratch = QueueState::new();
    let mut started: BTreeMap<&WorkloadId, PendingEntry> = BTreeMap::new();
    for id in &affected {
        let Some((record, revision)) = view.record(id) else {
            return Err(misfit(unit, format_args!("workload {id} has no record")));
        };
        compares.push(Compare::unchanged_since(
            Key::workload(id).to_bytes(),
            revision,
        ));
        scratch.restore(id, view.saved(id));
        if let WorkloadStatus::Running { started: entry, .. } = &record.status {
            started.insert(id, entry.clone());
        }
    }

    let mut quota = view.quota().clone();
    let mut history = view.history().clone();
    // Usage is charged at the time the unit's operations carry, as far
    // as whole decay steps go.
    let at = step_aligned(
        history.last_update(),
        latest_time(&unit.queue_ops).unwrap_or_else(|| history.last_update()),
        history.half_life().as_millis(),
    );
    let mut charged = false;
    for (index, op) in unit.queue_ops.iter().enumerate() {
        match op {
            // The entry a workload starts from is what it goes back to
            // waiting with: the record keeps it.
            QueueOp::Start { workload, .. } => {
                if let Some(entry) = scratch.pending().get(workload) {
                    started.insert(workload, entry.clone());
                }
            }
            QueueOp::ChargeUsage { .. } => charged = true,
            _ => {}
        }
        apply_queue_ops(
            &mut scratch,
            &mut quota,
            &mut history,
            std::slice::from_ref(op),
            at,
        )
        .map_err(|error| misfit(unit, format_args!("queue op {index} ({op}): {error}")))?;
    }

    for id in affected {
        let Some((record, _)) = view.record(id) else {
            continue;
        };
        let status = if let Some(entry) = scratch.pending().get(id) {
            WorkloadStatus::Pending(entry.clone())
        } else if let Some(running) = scratch.running().get(id) {
            let Some(entry) = started.get(id) else {
                return Err(misfit(
                    unit,
                    format_args!("workload {id} runs and never waited"),
                ));
            };
            WorkloadStatus::Running {
                started: entry.clone(),
                running: running.clone(),
            }
        } else {
            WorkloadStatus::Ended
        };
        if status != record.status {
            let changed = WorkloadRecord {
                spec: record.spec.clone(),
                status,
            };
            writes.put(&Key::workload(id), &changed)?;
            effects.records.push((id.clone(), changed));
        }
        effects.saved.push((id.clone(), scratch.save(id)));
    }
    // What a mirror recounts from the running workloads is what the
    // unit's own charges and releases come to.
    effects.quota = Some(quota);
    if charged {
        let mirror = view.base();
        let queues: Vec<QueueId> = mirror
            .queue_registry
            .queues()
            .iter()
            .map(|queue| queue.id().clone())
            .collect();
        let stored = UsageRecord::capture(&history, &queues);
        writes.put(&Key::meta(USAGE_KEY)?, &stored)?;
        // What a mirror will read back, not what was computed here:
        // the next unit charges on top of the stored history.
        effects.history = Some(stored.restore(&mirror.policy));
    }
    Ok(())
}

/// What became of a cycle's output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitReport {
    /// The units that committed, in order: each with the store's
    /// revision after its transaction.
    pub committed: Vec<(u32, Revision)>,
    /// The first unit that did not commit because the store, or the
    /// mirror, was not as the unit needs it, and what was in the way.
    /// The units after it were not tried.
    pub conflict: Option<(u32, String)>,
    /// The store's revision after the last transaction that went
    /// through: the mirror has caught up with the commit once it is at
    /// this revision. The mirror's own revision if none did.
    pub last_revision: Revision,
    /// Whether the carried state was written.
    pub carry_committed: bool,
    /// The notices of the units that committed, in the order to send
    /// them.
    pub notices: Vec<(NoticeId, Notice)>,
    /// What stopped the commit short, other than a conflict:
    /// [`EngineError::Fenced`] if the fence failed, in which case the
    /// elector has stepped down; [`EngineError::NotLeader`] if the
    /// elector was no leader to begin with; [`EngineError::Store`] if
    /// the store failed. Units that committed before it stay
    /// committed.
    pub failure: Option<EngineError>,
}

impl CommitReport {
    /// Whether every unit of an output of `units` units committed, and
    /// the carried state with them.
    #[must_use]
    pub fn is_complete(&self, units: usize) -> bool {
        self.committed.len() == units && self.carry_committed && self.failure.is_none()
    }

    /// Whether the fence failed: another engine leads.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        matches!(self.failure, Some(EngineError::Fenced { .. }))
    }

    /// `Ok` unless something other than a conflict stopped the commit.
    ///
    /// # Errors
    ///
    /// The [`failure`](Self::failure).
    pub fn result(&self) -> Result<()> {
        match &self.failure {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }
}

/// What a compare expected and what the store holds instead.
fn describe(compare: &Compare, current: Option<&KeyValue>) -> String {
    let key = show(&compare.key);
    let found = match current {
        Some(kv) => format!("it was last written at revision {}", kv.mod_revision.get()),
        None => "it does not exist".to_owned(),
    };
    match &compare.target {
        CompareTarget::Missing => format!("{key} was to be missing; {found}"),
        CompareTarget::Exists => format!("{key} was to exist; {found}"),
        CompareTarget::ModRevision(_, revision) => format!(
            "{key} was to be unchanged since revision {}; {found}",
            revision.get()
        ),
        CompareTarget::Value(_, value) => {
            let holds = current.map_or_else(
                || "it does not exist".to_owned(),
                |kv| format!("it holds {}", show(&kv.value[kv.value.len().min(3)..])),
            );
            format!(
                "{key} was to hold {}; {holds}",
                show(&value[value.len().min(3)..])
            )
        }
        other => format!("{key} was to be {other:?}; {found}"),
    }
}

/// Why a transaction's compares failed, as far as the store still
/// shows it: whether it was the first compare, the fence, and what the
/// first compare that does not hold expected and found.
fn refusal<S: KvStore + ?Sized>(store: &S, txn: &TxnRequest) -> Result<(bool, String)> {
    for (index, compare) in txn.compares.iter().enumerate() {
        let current = store.get(&compare.key, None)?;
        if !compare.holds(current.as_ref()) {
            return Ok((index == 0, describe(compare, current.as_ref())));
        }
    }
    Ok((
        false,
        "a compare failed and holds again: a concurrent write came and went".to_owned(),
    ))
}

/// Commits `output`, the output of a cycle run on `mirror`, to the
/// store: its units in order, each as the transaction of
/// [`build_txn`], then its carried state.
///
/// * It stops at the first unit whose compares fail, or that does not
///   fit: the [`conflict`](CommitReport::conflict). Counted in
///   `topsched_unit_conflicts_total`.
/// * If it was the fence that failed, the elector steps down and the
///   report's [`failure`](CommitReport::failure) is
///   [`EngineError::Fenced`]. Nothing more is written, not the
///   carried state either.
/// * After the last unit that committed, the carried state is written
///   in a fenced transaction of its own: the cycle's, if every unit
///   committed, and otherwise what fits the units that did. See the
///   [module documentation](self#the-carried-state).
///
/// The mirror is not changed: it learns of the commit as it learns of
/// everything, from its watch. Between units the function keeps, laid
/// over the mirror, what the units written so far changed, so that a
/// later unit can build on an earlier one.
///
/// The notices of the report carry the number of the cycle: one less
/// than the cycle counter of the output's carried state, which is the
/// counter the cycle ran with. Whoever runs cycles sees to it that no
/// two run with the same: see [`reserve_cycle`].
pub fn commit_cycle<S: KvStore + ?Sized>(
    store: &S,
    mirror: &Mirror,
    elector: &mut Elector,
    output: &CycleOutput,
    metrics: &EngineMetrics,
) -> CommitReport {
    let mut report = CommitReport {
        committed: Vec::new(),
        conflict: None,
        last_revision: mirror.revision,
        carry_committed: false,
        notices: Vec::new(),
        failure: None,
    };
    let (Some(fence), Some(epoch)) = (elector.fence_compare(), elector.epoch()) else {
        report.failure = Some(EngineError::NotLeader);
        return report;
    };
    let fenced = |elector: &mut Elector| {
        if let Err(error) = elector.step_down() {
            tracing::warn!(%error, "stepping down after a failed fence");
        }
        EngineError::Fenced {
            expected_epoch: epoch,
        }
    };
    if output.revision_base != mirror.snapshot.revision() {
        report.conflict = Some((
            0,
            format!(
                "the output is for revision {} and the mirror is at {}",
                output.revision_base.get(),
                mirror.snapshot.revision().get()
            ),
        ));
        metrics.unit_conflict();
        return report;
    }

    // The mirror with the units committed so far laid over it.
    let mut view = Overlay::new(mirror);
    for unit in &output.units {
        let Planned { txn, effects } = match plan_unit(unit, &view, fence.clone()) {
            Ok(planned) => planned,
            Err(error) => {
                report.conflict = Some((unit.seq, error.to_string()));
                break;
            }
        };
        let response = match store.txn(txn.clone()) {
            Ok(response) => response,
            // The unit is more than the store takes in one
            // transaction. It cannot be committed in parts, and it is
            // not the store that failed: the unit is refused, like one
            // that lost to another write.
            Err(
                error @ (StoreError::TxnTooLarge { .. }
                | StoreError::RequestTooLarge { .. }
                | StoreError::ValueTooLarge { .. }),
            ) => {
                report.conflict = Some((
                    unit.seq,
                    format!(
                        "unit {} ({}) is too large for one transaction of the store: {error}",
                        unit.seq, unit.kind
                    ),
                ));
                break;
            }
            Err(error) => {
                report.failure = Some(error.into());
                break;
            }
        };
        if !response.succeeded {
            match refusal(store, &txn) {
                Ok((true, _)) => report.failure = Some(fenced(elector)),
                Ok((false, why)) => report.conflict = Some((unit.seq, why)),
                Err(error) => report.failure = Some(error),
            }
            break;
        }
        report.committed.push((unit.seq, response.revision));
        report.last_revision = response.revision;
        metrics.units_committed(1);
        view.advance(effects, response.revision);
    }
    if report.conflict.is_some() {
        metrics.unit_conflict();
    }

    let cycle = output.carry.cycle_counter.saturating_sub(1);
    for (seq, _) in &report.committed {
        // Units are numbered by their place.
        let Some(unit) = output.units.get(*seq as usize) else {
            continue;
        };
        for (index, notice) in unit.notices.iter().enumerate() {
            let id = NoticeId {
                cycle,
                seq: *seq,
                index: u32::try_from(index).unwrap_or(u32::MAX),
            };
            report.notices.push((id, notice.clone()));
        }
    }
    if report.failure.is_some() {
        return report;
    }

    // The carried state.
    let committed = report.committed.len();
    let mut carry = if committed == output.units.len() {
        output.carry.clone()
    } else {
        carry_for_prefix(
            &mirror.carry,
            &output.carry,
            &output.units[committed..],
            &view,
        )
    };
    prune_carry_by(
        &mut carry,
        |id| view.allocation(id).map(Allocation::state),
        |id| in_queues(&view, id),
    );
    let written = encode(&carry).and_then(|bytes| {
        Ok(store.txn(TxnRequest::when([fence]).then([Op::put(Key::carry().to_bytes(), bytes)]))?)
    });
    match written {
        Ok(response) if response.succeeded => {
            report.carry_committed = true;
            report.last_revision = response.revision;
        }
        // The fence is its only compare.
        Ok(_) => report.failure = Some(fenced(elector)),
        Err(error) => report.failure = Some(error),
    }
    report
}

/// The workloads and allocations a set of units is about.
#[derive(Default)]
struct Subjects {
    workloads: BTreeSet<WorkloadId>,
    allocations: BTreeSet<AllocationId>,
}

impl Subjects {
    fn of(units: &[CommitUnit], view: &Overlay<'_>) -> Self {
        let mut subjects = Self::default();
        for unit in units {
            subjects.workloads.extend(unit.workload.iter().cloned());
            for delta in &unit.deltas {
                match delta {
                    Delta::AddAllocation(allocation) => {
                        subjects.allocations.insert(allocation.id().clone());
                        subjects.workloads.insert(allocation.workload().clone());
                    }
                    Delta::RemoveAllocation(id) | Delta::SetAllocationState { id, .. } => {
                        subjects.allocations.insert(id.clone());
                    }
                    Delta::AddReservation(reservation) => {
                        subjects.workloads.insert(reservation.workload().clone());
                    }
                    _ => {}
                }
            }
            for op in &unit.queue_ops {
                subjects.workloads.extend(op.workload().cloned());
            }
            for notice in &unit.notices {
                match notice {
                    Notice::CheckpointRequested { workload, .. } => {
                        subjects.workloads.insert(workload.clone());
                    }
                    Notice::PreemptRequested {
                        victim,
                        allocation,
                        requester,
                        ..
                    } => {
                        subjects.workloads.insert(victim.clone());
                        subjects.workloads.insert(requester.clone());
                        subjects.allocations.insert(allocation.clone());
                    }
                    Notice::ReleaseRequested { allocation }
                    | Notice::RebindRequired { allocation, .. } => {
                        subjects.allocations.insert(allocation.clone());
                    }
                    _ => {}
                }
            }
        }
        // An allocation is its workload's business and the other way
        // round.
        let of_allocations: Vec<WorkloadId> = subjects
            .allocations
            .iter()
            .filter_map(|id| view.allocation(id))
            .map(|allocation| allocation.workload().clone())
            .collect();
        subjects.workloads.extend(of_allocations);
        let of_workloads = view.allocations_of(&subjects.workloads);
        subjects.allocations.extend(of_workloads);
        subjects
    }
}

/// `new`, with the entries of the keys `is_subject` picks taken from
/// `old` instead.
fn merged<K: Ord + Clone, V: Clone>(
    old: &BTreeMap<K, V>,
    new: &BTreeMap<K, V>,
    is_subject: impl Fn(&K, &V) -> bool,
) -> BTreeMap<K, V> {
    let mut out: BTreeMap<K, V> = new
        .iter()
        .filter(|(key, value)| !is_subject(key, value))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    for (key, value) in old {
        if is_subject(key, value) || new.get(key).is_some_and(|value| is_subject(key, value)) {
            out.insert(key.clone(), value.clone());
        }
    }
    out
}

/// The carried state for a cycle of which only the first units
/// committed: `new`, the cycle's, except that for everything one of
/// the `uncommitted` units is about it says what `old`, the carried
/// state the cycle read, says.
fn carry_for_prefix(
    old: &CarryState,
    new: &CarryState,
    uncommitted: &[CommitUnit],
    view: &Overlay<'_>,
) -> CarryState {
    let subjects = Subjects::of(uncommitted, view);
    let workload = |id: &WorkloadId| subjects.workloads.contains(id);
    let allocation = |id: &AllocationId| subjects.allocations.contains(id);
    let mut requeue: BTreeSet<WorkloadId> = new
        .requeue_on_release
        .iter()
        .filter(|id| !workload(id))
        .cloned()
        .collect();
    requeue.extend(
        old.requeue_on_release
            .iter()
            .filter(|id| workload(id))
            .cloned(),
    );
    CarryState {
        deadlines: merged(&old.deadlines, &new.deadlines, |id, _| allocation(id)),
        preemptions_in_flight: merged(
            &old.preemptions_in_flight,
            &new.preemptions_in_flight,
            |requester, preemption| {
                workload(requester)
                    || preemption
                        .plan
                        .victims
                        .iter()
                        .any(|victim| workload(&victim.workload))
            },
        ),
        terminal_since: merged(&old.terminal_since, &new.terminal_since, |id, _| {
            allocation(id)
        }),
        stop_deadlines: merged(&old.stop_deadlines, &new.stop_deadlines, |id, _| {
            workload(id)
        }),
        requeue_on_release: requeue,
        cycle_counter: new.cycle_counter,
    }
}

/// Drops from `carry` what the cluster no longer has, so that a cycle
/// accepts it beside `snapshot` and `queues`:
///
/// * deadlines of allocations that are gone or have ended;
/// * `terminal_since` entries of allocations that are gone or have not
///   ended;
/// * preemptions in flight whose requester neither waits nor runs, or
///   that are filed under another workload; and, of those that stay,
///   acknowledgements by workloads that are not their victims.
///
/// A cycle sets what is missing afresh: a deadline for an allocation
/// that waits for a signal, the time an ended one ended. Returns how
/// many entries were dropped.
pub fn prune_carry(
    carry: &mut CarryState,
    snapshot: &ClusterSnapshot,
    queues: &QueueState,
) -> usize {
    prune_carry_by(
        carry,
        |id| snapshot.allocation(id).map(Allocation::state),
        |id| queues.pending().contains_key(id) || queues.running().contains_key(id),
    )
}

/// Whether the queues of `view` hold the workload, waiting or running.
/// The queues are what the records say: a record that waits or runs.
fn in_queues<V: StoreView>(view: &V, id: &WorkloadId) -> bool {
    view.record(id).is_some_and(|(record, _)| {
        matches!(
            record.status,
            WorkloadStatus::Pending(_) | WorkloadStatus::Running { .. }
        )
    })
}

/// [`prune_carry`], told the state of an allocation and whether the
/// queues hold a workload by whoever knows.
fn prune_carry_by(
    carry: &mut CarryState,
    state_of: impl Fn(&AllocationId) -> Option<AllocationState>,
    in_queues: impl Fn(&WorkloadId) -> bool,
) -> usize {
    let count = |carry: &CarryState| {
        carry.deadlines.len()
            + carry.terminal_since.len()
            + carry.preemptions_in_flight.len()
            + carry
                .preemptions_in_flight
                .values()
                .map(|preemption| preemption.acked.len())
                .sum::<usize>()
    };
    let before = count(carry);
    carry
        .deadlines
        .retain(|id, _| state_of(id).is_some_and(|state| !state.is_terminal()));
    carry
        .terminal_since
        .retain(|id, _| state_of(id).is_some_and(AllocationState::is_terminal));
    carry.preemptions_in_flight.retain(|id, preemption| {
        let requester = &preemption.requester.workload;
        requester == id && in_queues(requester)
    });
    for preemption in carry.preemptions_in_flight.values_mut() {
        let victims: BTreeSet<&WorkloadId> = preemption
            .plan
            .victims
            .iter()
            .map(|victim| &victim.workload)
            .collect();
        preemption.acked.retain(|acked| victims.contains(acked));
    }
    before - count(carry)
}

/// Takes a cycle number for this term: writes the carried state of
/// `mirror`, pruned, with its cycle counter one higher, in a fenced
/// transaction. Returns the number, which is the new counter, and the
/// store's revision after the write.
///
/// A cycle's number is part of every [`NoticeId`] the cycle gives out,
/// so no two cycles may ever have the same one, whoever ran them and
/// however they ended. A cycle normally takes the counter the cycle
/// before it wrote. A leader that cannot know that the stored counter
/// is unused — it has just begun to lead, or its last cycle ended
/// without its carried state being written — calls this first: the
/// number it gets is above every number the store has ever held, and
/// is in the store before any cycle uses it. A leader that is cut
/// short after that leaves the number behind as used.
///
/// # Errors
///
/// * [`EngineError::NotLeader`] if the elector does not lead.
/// * [`EngineError::Fenced`] if the fence failed; the elector has then
///   stepped down.
/// * [`EngineError::Store`] if the store fails.
pub fn reserve_cycle<S: KvStore + ?Sized>(
    store: &S,
    mirror: &Mirror,
    elector: &mut Elector,
) -> Result<(u64, Revision, usize)> {
    let (Some(fence), Some(epoch)) = (elector.fence_compare(), elector.epoch()) else {
        return Err(EngineError::NotLeader);
    };
    let mut carry = mirror.carry.clone();
    let pruned = prune_carry(&mut carry, &mirror.snapshot, &mirror.queues);
    carry.cycle_counter = carry.cycle_counter.saturating_add(1);
    let written = store
        .txn(TxnRequest::when([fence]).then([Op::put(Key::carry().to_bytes(), encode(&carry)?)]))?;
    if written.succeeded {
        return Ok((carry.cycle_counter, written.revision, pruned));
    }
    // The fence is its only compare.
    if let Err(error) = elector.step_down() {
        tracing::warn!(%error, "stepping down after a failed fence");
    }
    Err(EngineError::Fenced {
        expected_epoch: epoch,
    })
}

/// What a [`repair_claims`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClaimRepair {
    /// Claims of allocations that do not hold the GPU, deleted.
    pub removed: u32,
    /// Claims that were missing, put.
    pub added: u32,
    /// Claims that named another allocation than the one that holds
    /// the GPU, put right.
    pub replaced: u32,
    /// Mismatches left as they were, and why: the store had moved on,
    /// or there is no telling which side is right.
    pub skipped: Vec<String>,
}

impl ClaimRepair {
    /// How many claims were written or deleted.
    #[must_use]
    pub fn repaired(&self) -> u32 {
        self.removed + self.added + self.replaced
    }
}

/// Puts the GPU claims right where they disagree with the allocations,
/// by the allocations: [`Mirror::claim_mismatches`], one fenced
/// transaction each.
///
/// The allocations are what the scheduler places around; the claims
/// are what keeps two commits off one GPU. A claim without its
/// allocation makes a GPU the scheduler sees free and no commit can
/// take, which would be decided on, and refused, cycle after cycle. An
/// allocation without its claim leaves the GPU open to a commit by an
/// engine whose mirror is behind. Neither arises from the engine's own
/// commits, which write both in one transaction: they are what is left
/// by a store written by hand or restored in part.
///
/// Each repair goes through only if this engine leads and the claim
/// and the allocations it is about are still as the mirror shows them.
///
/// # Errors
///
/// * [`EngineError::NotLeader`] if the elector does not lead.
/// * [`EngineError::Fenced`] if the fence failed; the elector has then
///   stepped down.
/// * [`EngineError::Store`] if the store fails.
pub fn repair_claims<S: KvStore + ?Sized>(
    store: &S,
    mirror: &Mirror,
    elector: &mut Elector,
) -> Result<ClaimRepair> {
    let (Some(fence), Some(epoch)) = (elector.fence_compare(), elector.epoch()) else {
        return Err(EngineError::NotLeader);
    };
    let mut repair = ClaimRepair::default();
    // The allocation's key as the mirror knows it: unchanged, or
    // missing.
    let as_known = |id: &AllocationId| {
        let key = Key::allocation(id).to_bytes();
        match mirror.allocation_revs.get(id) {
            Some(revision) => Compare::unchanged_since(key, *revision),
            None => Compare::missing(key),
        }
    };
    for mismatch in mirror.claim_mismatches() {
        let claim_key = Key::gpu_claim(mismatch.gpu()).to_bytes();
        // The claim as it is now, which must be what the mirror saw.
        let stored = store.get(&claim_key, None)?;
        let names = |expected: &AllocationId| {
            stored.as_ref().is_some_and(|kv| {
                AnyCodec::default()
                    .decode_as::<AllocationId>(&kv.value, SCHEMA_V1)
                    .is_ok_and(|found| found == *expected)
            })
        };
        let unchanged =
            |kv: &KeyValue| Compare::unchanged_since(claim_key.clone(), kv.mod_revision);
        let (compares, op, counter): (Vec<Compare>, Op, &mut u32) = match (&mismatch, &stored) {
            (ClaimMismatch::Orphan { claimant, .. }, Some(kv)) if names(claimant) => (
                vec![unchanged(kv), as_known(claimant)],
                Op::delete(claim_key.clone()),
                &mut repair.removed,
            ),
            (ClaimMismatch::Unclaimed { holder, .. }, None) => (
                vec![Compare::missing(claim_key.clone()), as_known(holder)],
                Op::put(claim_key.clone(), encode(holder)?),
                &mut repair.added,
            ),
            (
                ClaimMismatch::ClaimedByAnother {
                    holder, claimant, ..
                },
                Some(kv),
            ) if names(claimant) => (
                vec![unchanged(kv), as_known(holder), as_known(claimant)],
                Op::put(claim_key.clone(), encode(holder)?),
                &mut repair.replaced,
            ),
            (ClaimMismatch::HeldTwice { .. }, _) => {
                repair
                    .skipped
                    .push(format!("{mismatch}: there is no telling whose it is"));
                continue;
            }
            _ => {
                repair
                    .skipped
                    .push(format!("{mismatch}: the claim has changed since"));
                continue;
            }
        };
        let mut all = vec![fence.clone()];
        all.extend(compares);
        let txn = TxnRequest::when(all).then([op]);
        let response = store.txn(txn.clone())?;
        if response.succeeded {
            *counter += 1;
            continue;
        }
        match refusal(store, &txn)? {
            (true, _) => {
                if let Err(error) = elector.step_down() {
                    tracing::warn!(%error, "stepping down after a failed fence");
                }
                return Err(EngineError::Fenced {
                    expected_epoch: epoch,
                });
            }
            (false, why) => repair.skipped.push(format!("{mismatch}: {why}")),
        }
    }
    Ok(repair)
}
