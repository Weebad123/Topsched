//! The changes a cluster goes through, and how each one moves the indexes.
//!
//! A [`Delta`] is one change: an allocation or reservation appearing,
//! changing state or going away, or a new health record. A [`DeltaBatch`]
//! is the changes of one revision, applied together by
//! [`ClusterSnapshot::apply`](crate::snapshot::ClusterSnapshot::apply).
//!
//! # What each delta does
//!
//! * **Allocations.** An allocation holds its GPUs and bandwidth while its
//!   state [occupies](crate::occupies()): from Committed up to and including
//!   Releasing. Adding an allocation in such a state occupies its rank
//!   GPUs, then its spares, then reserves its bandwidth — which must be
//!   admissible. Adding one in a final state only records it. Moving an
//!   allocation to a final state, or removing it, releases what it holds.
//!   A state change must be a legal
//!   [`AllocationState::transition`].
//! * **Reservations.** A reservation's claims count, for every GPU model,
//!   while it is Active. A state change must be legal: only an Active
//!   reservation can move, and only to a final state.
//! * **Health.** The record goes into the
//!   [`HealthView`](crate::HealthView), and whatever changed is passed on
//!   to the capacity, rail and bandwidth indexes.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use topsched_model::allocation::{Allocation, AllocationState};
use topsched_model::error::ModelError;
use topsched_model::health::HealthRecord;
use topsched_model::ids::{AllocationId, ReservationId, Revision};
use topsched_model::reservation::{Reservation, ReservationState};

use crate::capacity::Occupancy;
use crate::snapshot::ClusterSnapshot;
use crate::{occupies, IndexError};

/// One change to a cluster.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum Delta {
    /// A new allocation.
    AddAllocation(Allocation),
    /// An allocation is forgotten, whatever its state.
    RemoveAllocation(AllocationId),
    /// An allocation moves to another state.
    SetAllocationState {
        /// The allocation.
        id: AllocationId,
        /// The state it moves to.
        state: AllocationState,
    },
    /// A new reservation.
    AddReservation(Reservation),
    /// A reservation is forgotten, whatever its state.
    RemoveReservation(ReservationId),
    /// A reservation moves to another state.
    SetReservationState {
        /// The reservation.
        id: ReservationId,
        /// The state it moves to.
        state: ReservationState,
    },
    /// A component's health changed.
    Health(HealthRecord),
}

/// The changes that take a cluster to `revision`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaBatch {
    /// The revision the cluster is at once the batch is applied.
    pub revision: Revision,
    /// The changes, in the order they are applied.
    pub deltas: Vec<Delta>,
}

/// Why a delta or a batch was refused.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DeltaError {
    /// No allocation has this ID.
    #[error("unknown allocation {0}")]
    UnknownAllocation(AllocationId),

    /// No reservation has this ID.
    #[error("unknown reservation {0}")]
    UnknownReservation(ReservationId),

    /// An allocation with this ID already exists.
    #[error("duplicate allocation {0}")]
    DuplicateAllocation(AllocationId),

    /// A reservation with this ID already exists.
    #[error("duplicate reservation {0}")]
    DuplicateReservation(ReservationId),

    /// An index refused the change: a GPU is taken, bandwidth would be
    /// exceeded, a component is unknown or a state transition is illegal.
    #[error(transparent)]
    Index(#[from] IndexError),

    /// The batch is not newer than the snapshot it was applied to.
    #[error("stale revision: the snapshot is at {have}, the batch is for {got}")]
    StaleRevision {
        /// The snapshot's revision.
        have: Revision,
        /// The batch's revision.
        got: Revision,
    },
}

impl From<ModelError> for DeltaError {
    fn from(error: ModelError) -> Self {
        Self::Index(error.into())
    }
}

// The functions below update a snapshot in place, copying each part the
// first time they write to it (`Arc::make_mut`) and leaving the rest
// shared. A function that fails may have written some of its changes
// already: the caller applies deltas to a clone and drops it on an error.

/// Applies one delta of any kind.
pub(crate) fn apply(snapshot: &mut ClusterSnapshot, delta: &Delta) -> Result<(), DeltaError> {
    match delta {
        Delta::AddAllocation(allocation) => add_allocation(snapshot, allocation),
        Delta::RemoveAllocation(id) => remove_allocation(snapshot, id),
        Delta::SetAllocationState { id, state } => set_allocation_state(snapshot, id, *state),
        Delta::AddReservation(reservation) => add_reservation(snapshot, reservation),
        Delta::RemoveReservation(id) => remove_reservation(snapshot, id),
        Delta::SetReservationState { id, state } => set_reservation_state(snapshot, id, *state),
        Delta::Health(record) => health(snapshot, record),
    }
}

pub(crate) fn add_allocation(
    snapshot: &mut ClusterSnapshot,
    allocation: &Allocation,
) -> Result<(), DeltaError> {
    if snapshot.allocations.contains_key(allocation.id()) {
        return Err(DeltaError::DuplicateAllocation(allocation.id().clone()));
    }
    if occupies(allocation.state()) {
        occupy(snapshot, allocation)?;
    }
    Arc::make_mut(&mut snapshot.allocations).insert(allocation.id().clone(), allocation.clone());
    Ok(())
}

pub(crate) fn remove_allocation(
    snapshot: &mut ClusterSnapshot,
    id: &AllocationId,
) -> Result<(), DeltaError> {
    if !snapshot.allocations.contains_key(id) {
        return Err(DeltaError::UnknownAllocation(id.clone()));
    }
    let allocation = Arc::make_mut(&mut snapshot.allocations)
        .remove(id)
        .expect("the allocation was just found");
    if occupies(allocation.state()) {
        release(snapshot, &allocation)?;
    }
    Ok(())
}

pub(crate) fn set_allocation_state(
    snapshot: &mut ClusterSnapshot,
    id: &AllocationId,
    state: AllocationState,
) -> Result<(), DeltaError> {
    let current = snapshot
        .allocations
        .get(id)
        .ok_or_else(|| DeltaError::UnknownAllocation(id.clone()))?;
    let was = occupies(current.state());
    let mut moved = current.clone();
    moved.transition_to(state)?;
    match (was, occupies(state)) {
        (true, false) => release(snapshot, &moved)?,
        (false, true) => occupy(snapshot, &moved)?,
        _ => {}
    }
    Arc::make_mut(&mut snapshot.allocations).insert(id.clone(), moved);
    Ok(())
}

pub(crate) fn add_reservation(
    snapshot: &mut ClusterSnapshot,
    reservation: &Reservation,
) -> Result<(), DeltaError> {
    if snapshot.reservations.contains_key(reservation.id()) {
        return Err(DeltaError::DuplicateReservation(reservation.id().clone()));
    }
    if reservation.state() == ReservationState::Active {
        let capacity = Arc::make_mut(&mut snapshot.capacity);
        for claim in reservation.claims() {
            capacity.add_claim(&snapshot.topology, claim, None)?;
        }
    }
    Arc::make_mut(&mut snapshot.reservations).insert(reservation.id().clone(), reservation.clone());
    Ok(())
}

pub(crate) fn remove_reservation(
    snapshot: &mut ClusterSnapshot,
    id: &ReservationId,
) -> Result<(), DeltaError> {
    if !snapshot.reservations.contains_key(id) {
        return Err(DeltaError::UnknownReservation(id.clone()));
    }
    let reservation = Arc::make_mut(&mut snapshot.reservations)
        .remove(id)
        .expect("the reservation was just found");
    if reservation.state() == ReservationState::Active {
        drop_claims(snapshot, &reservation)?;
    }
    Ok(())
}

pub(crate) fn set_reservation_state(
    snapshot: &mut ClusterSnapshot,
    id: &ReservationId,
    state: ReservationState,
) -> Result<(), DeltaError> {
    let current = snapshot
        .reservations
        .get(id)
        .ok_or_else(|| DeltaError::UnknownReservation(id.clone()))?;
    if !current.state().can_transition_to(state) {
        return Err(ModelError::InvalidTransition {
            from: current.state().to_string(),
            to: state.to_string(),
        }
        .into());
    }
    // Only an Active reservation can move, and only away from Active, so
    // its claims are counted now and must stop being counted.
    let moved = Reservation::new(
        current.id().clone(),
        current.workload().clone(),
        current.claims().to_vec(),
        current.created_at(),
        current.expected_start(),
        current.expires_at(),
        state,
    )?;
    drop_claims(snapshot, &moved)?;
    Arc::make_mut(&mut snapshot.reservations).insert(id.clone(), moved);
    Ok(())
}

pub(crate) fn health(
    snapshot: &mut ClusterSnapshot,
    record: &HealthRecord,
) -> Result<(), DeltaError> {
    let topology = &*snapshot.topology;
    let changed = Arc::make_mut(&mut snapshot.health).try_apply(topology, record.clone())?;
    if !changed.gpus().is_empty() {
        Arc::make_mut(&mut snapshot.capacity).on_health_changed(
            topology,
            &snapshot.health,
            &changed,
        );
    }
    if !changed.gpus().is_empty() || !changed.nics().is_empty() {
        Arc::make_mut(&mut snapshot.rails).on_health_changed(
            topology,
            &snapshot.health,
            &snapshot.capacity,
            &changed,
        );
    }
    if !changed.links().is_empty() {
        Arc::make_mut(&mut snapshot.bandwidth).on_health_changed(
            topology,
            &snapshot.health,
            &changed,
        );
    }
    Ok(())
}

/// Gives `allocation` its rank GPUs, then its spares, then its bandwidth.
fn occupy(snapshot: &mut ClusterSnapshot, allocation: &Allocation) -> Result<(), DeltaError> {
    let topology = &*snapshot.topology;
    let id = allocation.id();
    let capacity = Arc::make_mut(&mut snapshot.capacity);
    for assignment in allocation.ranks() {
        capacity.occupy(topology, assignment.gpu, Occupancy::Rank(id.clone()))?;
    }
    for &spare in allocation.spares() {
        capacity.occupy(topology, spare, Occupancy::Spare(id.clone()))?;
    }
    recount_rails(snapshot, allocation);
    if !allocation.bandwidth().is_empty() {
        Arc::make_mut(&mut snapshot.bandwidth).reserve(allocation.bandwidth())?;
    }
    Ok(())
}

/// Takes back everything `allocation` holds.
fn release(snapshot: &mut ClusterSnapshot, allocation: &Allocation) -> Result<(), DeltaError> {
    let topology = &*snapshot.topology;
    let capacity = Arc::make_mut(&mut snapshot.capacity);
    let held = allocation.ranks().iter().map(|assignment| assignment.gpu);
    for gpu in held.chain(allocation.spares().iter().copied()) {
        capacity.release(topology, gpu, allocation.id().clone())?;
    }
    recount_rails(snapshot, allocation);
    if !allocation.bandwidth().is_empty() {
        Arc::make_mut(&mut snapshot.bandwidth).release(allocation.bandwidth());
    }
    Ok(())
}

/// Tells the rail index that the occupancy of `allocation`'s GPUs changed.
fn recount_rails(snapshot: &mut ClusterSnapshot, allocation: &Allocation) {
    let rails = Arc::make_mut(&mut snapshot.rails);
    let held = allocation.ranks().iter().map(|assignment| assignment.gpu);
    for gpu in held.chain(allocation.spares().iter().copied()) {
        rails.on_gpu_changed(
            &snapshot.topology,
            &snapshot.health,
            &snapshot.capacity,
            gpu,
        );
    }
}

/// Stops counting the claims of `reservation`.
fn drop_claims(
    snapshot: &mut ClusterSnapshot,
    reservation: &Reservation,
) -> Result<(), DeltaError> {
    let capacity = Arc::make_mut(&mut snapshot.capacity);
    for claim in reservation.claims() {
        capacity.remove_claim(&snapshot.topology, claim, None)?;
    }
    Ok(())
}
