//! An immutable view of a cluster at one revision.
//!
//! A [`ClusterSnapshot`] holds the topology, the four indexes and the
//! allocations and reservations behind them, each part behind its own
//! [`Arc`]. Readers share a snapshot freely across threads; nothing in it
//! ever changes.
//!
//! [`ClusterSnapshot::apply`] derives the next snapshot from a
//! [`DeltaBatch`]. It copies only the parts the batch writes to — a batch
//! of health records does not copy the allocations, a reservation does not
//! copy the rail index — and shares the rest with the snapshot it came
//! from. A batch applies whole or not at all.
//!
//! # Cost of reads
//!
//! Every read delegates to an index and allocates nothing, except
//! [`fragmentation_report`](ClusterSnapshot::fragmentation_report), which
//! builds a report, and [`check`](ClusterSnapshot::check), which rebuilds
//! everything.

use std::collections::BTreeMap;
use std::sync::Arc;

use topsched_model::allocation::Allocation;
use topsched_model::gpu::GpuModel;
use topsched_model::health::{HealthRecord, Placeability, RiskScore};
use topsched_model::ids::{
    AllocationId, DomainId, GpuId, LinkId, PlaneId, RailId, ReservationId, Revision, WorkloadId,
};
use topsched_model::reservation::{Reservation, ReservationState};
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::bandwidth::BandwidthLedger;
use crate::capacity::{CapacityIndex, Occupancy};
use crate::delta::{self, DeltaBatch, DeltaError};
use crate::fragmentation::{self, FragmentationReport};
use crate::health_view::HealthView;
use crate::rails::RailIndex;
use crate::recount::{self, IndexKind, IndicesRef, Mismatch, Subject};
use crate::{IndexConfig, IndexError};

/// A cluster at one revision: topology, indexes, allocations and
/// reservations.
///
/// See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct ClusterSnapshot {
    pub(crate) revision: Revision,
    pub(crate) topology: Arc<Topology>,
    pub(crate) config: Arc<IndexConfig>,
    pub(crate) health: Arc<HealthView>,
    pub(crate) capacity: Arc<CapacityIndex>,
    pub(crate) rails: Arc<RailIndex>,
    pub(crate) bandwidth: Arc<BandwidthLedger>,
    pub(crate) allocations: Arc<BTreeMap<AllocationId, Allocation>>,
    pub(crate) reservations: Arc<BTreeMap<ReservationId, Reservation>>,
}

impl ClusterSnapshot {
    /// A cluster with every component healthy, every GPU free and nothing
    /// reserved.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Model`] if `config` is invalid.
    pub fn empty(
        topology: Arc<Topology>,
        config: Arc<IndexConfig>,
        revision: Revision,
    ) -> Result<Self, IndexError> {
        let health = HealthView::new(&topology);
        let capacity = CapacityIndex::new(&topology, &health);
        let rails = RailIndex::new(&topology, &health, &capacity);
        let bandwidth = BandwidthLedger::new(&topology, &health, &config)?;
        Ok(Self {
            revision,
            health: Arc::new(health),
            capacity: Arc::new(capacity),
            rails: Arc::new(rails),
            bandwidth: Arc::new(bandwidth),
            allocations: Arc::default(),
            reservations: Arc::default(),
            topology,
            config,
        })
    }

    /// A cluster in a known state, with its indexes built by
    /// [`recount`](recount::recount).
    ///
    /// Allocations and reservations in any state are kept; only those
    /// that hold hardware or claims are counted.
    ///
    /// # Errors
    ///
    /// * [`DeltaError::DuplicateAllocation`] or
    ///   [`DeltaError::DuplicateReservation`] if an ID is given twice.
    /// * [`DeltaError::Index`] with whatever
    ///   [`recount`](recount::recount) refused, such as two allocations
    ///   claiming one GPU.
    pub fn from_parts(
        topology: Arc<Topology>,
        config: Arc<IndexConfig>,
        revision: Revision,
        records: impl IntoIterator<Item = HealthRecord>,
        allocations: impl IntoIterator<Item = Allocation>,
        reservations: impl IntoIterator<Item = Reservation>,
    ) -> Result<Self, DeltaError> {
        let mut allocation_map = BTreeMap::new();
        for allocation in allocations {
            let id = allocation.id().clone();
            if allocation_map.insert(id.clone(), allocation).is_some() {
                return Err(DeltaError::DuplicateAllocation(id));
            }
        }
        let mut reservation_map = BTreeMap::new();
        for reservation in reservations {
            let id = reservation.id().clone();
            if reservation_map.insert(id.clone(), reservation).is_some() {
                return Err(DeltaError::DuplicateReservation(id));
            }
        }
        let records: Vec<HealthRecord> = records.into_iter().collect();
        let indices = recount::recount(
            &topology,
            &config,
            &records,
            allocation_map.values(),
            reservation_map.values(),
        )?;
        Ok(Self {
            revision,
            topology,
            config,
            health: Arc::new(indices.health),
            capacity: Arc::new(indices.capacity),
            rails: Arc::new(indices.rails),
            bandwidth: Arc::new(indices.bandwidth),
            allocations: Arc::new(allocation_map),
            reservations: Arc::new(reservation_map),
        })
    }

    /// The snapshot `batch` leads to. This snapshot is not changed.
    ///
    /// The deltas apply in order, each seeing the effect of those before
    /// it. Parts the batch does not write to are shared with this
    /// snapshot rather than copied.
    ///
    /// # Errors
    ///
    /// * [`DeltaError::StaleRevision`] unless the batch's revision is
    ///   greater than this snapshot's.
    /// * The error of the first delta that was refused. No snapshot is
    ///   produced: a batch applies whole or not at all.
    pub fn apply(&self, batch: &DeltaBatch) -> Result<Self, DeltaError> {
        if batch.revision <= self.revision {
            return Err(DeltaError::StaleRevision {
                have: self.revision,
                got: batch.revision,
            });
        }
        // Cloning copies nine pointers. Each delta then copies the parts
        // it writes to, once; on an error the half-updated clone is dropped.
        let mut next = self.clone();
        for delta in &batch.deltas {
            delta::apply(&mut next, delta)?;
        }
        next.revision = batch.revision;
        Ok(next)
    }

    /// Applies `batch` to this snapshot itself, taking it to the batch's
    /// revision.
    ///
    /// [`apply`](Self::apply) keeps the snapshot it is called on, so
    /// every part the batch writes to has to be copied first. This
    /// writes in place: a part that no other snapshot shares is not
    /// copied at all. A caller that derives one working snapshot through
    /// many small batches, such as a scheduling cycle, pays for the
    /// copies once and not once per batch.
    ///
    /// The price is the guarantee: where `apply` either gives a new
    /// snapshot or changes nothing, a batch that is refused here may
    /// have been applied in part.
    ///
    /// # Errors
    ///
    /// As [`apply`](Self::apply). After an error the snapshot may hold
    /// some of the batch's changes, though not its revision: it must not
    /// be used any further. Keep a clone, which costs nine pointers, if
    /// the snapshot from before the batch is still needed.
    pub fn apply_in_place(&mut self, batch: &DeltaBatch) -> Result<(), DeltaError> {
        if batch.revision <= self.revision {
            return Err(DeltaError::StaleRevision {
                have: self.revision,
                got: batch.revision,
            });
        }
        for delta in &batch.deltas {
            delta::apply(self, delta)?;
        }
        self.revision = batch.revision;
        Ok(())
    }

    /// The revision this snapshot describes.
    #[must_use]
    pub fn revision(&self) -> Revision {
        self.revision
    }

    /// The cluster's topology.
    #[must_use]
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topology
    }

    /// The index settings.
    #[must_use]
    pub fn config(&self) -> &Arc<IndexConfig> {
        &self.config
    }

    /// The health index.
    #[must_use]
    pub fn health(&self) -> &Arc<HealthView> {
        &self.health
    }

    /// The capacity index.
    #[must_use]
    pub fn capacity(&self) -> &Arc<CapacityIndex> {
        &self.capacity
    }

    /// The rail index.
    #[must_use]
    pub fn rails(&self) -> &Arc<RailIndex> {
        &self.rails
    }

    /// The bandwidth ledger.
    #[must_use]
    pub fn bandwidth(&self) -> &Arc<BandwidthLedger> {
        &self.bandwidth
    }

    /// Every allocation, in any state, by ID.
    #[must_use]
    pub fn allocations(&self) -> &Arc<BTreeMap<AllocationId, Allocation>> {
        &self.allocations
    }

    /// Every reservation, in any state, by ID.
    #[must_use]
    pub fn reservations(&self) -> &Arc<BTreeMap<ReservationId, Reservation>> {
        &self.reservations
    }

    /// The allocation with this ID, if there is one.
    #[must_use]
    pub fn allocation(&self, id: &AllocationId) -> Option<&Allocation> {
        self.allocations.get(id)
    }

    /// The reservation with this ID, if there is one.
    #[must_use]
    pub fn reservation(&self, id: &ReservationId) -> Option<&Reservation> {
        self.reservations.get(id)
    }

    /// Who holds `gpu`.
    ///
    /// # Panics
    ///
    /// Panics if `gpu` is not from the snapshot's topology. So does every
    /// read below, for the IDs it takes.
    #[must_use]
    #[track_caller]
    pub fn occupancy(&self, gpu: GpuId) -> &Occupancy {
        self.capacity.occupancy(gpu)
    }

    /// The effective placeability and risk of `gpu`.
    #[must_use]
    #[track_caller]
    pub fn gpu_health(&self, gpu: GpuId) -> (Placeability, RiskScore) {
        self.health.gpu(gpu)
    }

    /// Free, non-Excluded GPUs of `model` in `domain`.
    #[must_use]
    #[track_caller]
    pub fn free(&self, domain: DomainId, model: &GpuModel) -> u32 {
        self.capacity.free(domain, model)
    }

    /// The free GPUs of `model` in `domain` that `workload` may take: what
    /// is free, less what Active reservations of *other* workloads claim
    /// in `domain` and below it, stopping at zero.
    ///
    /// The workload's own reservations do not count against it. Finding
    /// them looks at every reservation, so this takes time proportional to
    /// their number.
    #[must_use]
    #[track_caller]
    pub fn available_for(&self, domain: DomainId, model: &GpuModel, workload: &WorkloadId) -> u32 {
        let level = self
            .topology
            .domain(domain)
            .unwrap_or_else(|| panic!("ID {domain} does not belong to this topology"))
            .level();
        let own = self
            .reservations
            .values()
            .filter(|r| r.state() == ReservationState::Active && r.workload() == workload)
            .flat_map(Reservation::claims)
            .filter(|claim| self.topology.ancestor(claim.domain(), level) == Some(domain))
            .fold(0u32, |sum, claim| sum.saturating_add(claim.gpus()));
        let others = self
            .capacity
            .reserved_claims(domain, model)
            .saturating_sub(own);
        self.capacity.available(domain, model, others)
    }

    /// The free GPUs in `domain` with a working NIC on `plane` and `rail`.
    #[must_use]
    #[track_caller]
    pub fn free_on_rail(&self, domain: DomainId, plane: PlaneId, rail: RailId) -> u32 {
        self.rails.free_on_rail(domain, plane, rail)
    }

    /// The smallest [`free_on_rail`](Self::free_on_rail) over the rails of
    /// `plane` present in `domain`.
    #[must_use]
    #[track_caller]
    pub fn min_rail_free(&self, domain: DomainId, plane: PlaneId) -> u32 {
        self.rails.min_rail_free(domain, plane)
    }

    /// The Mbps that can still be reserved on `link`.
    #[must_use]
    #[track_caller]
    pub fn headroom(&self, link: LinkId) -> u64 {
        self.bandwidth.headroom(link)
    }

    /// See [`fragmentation::placeable`].
    #[must_use]
    #[track_caller]
    pub fn placeable(&self, domain: DomainId, model: &GpuModel, group_size: u32) -> u32 {
        fragmentation::placeable(&self.topology, &self.capacity, domain, model, group_size)
    }

    /// See [`fragmentation::largest_placeable_gang`].
    #[must_use]
    pub fn largest_placeable_gang(
        &self,
        level: TopologyLevel,
        model: &GpuModel,
        group_size: u32,
    ) -> (DomainId, u32) {
        fragmentation::largest_placeable_gang(
            &self.topology,
            &self.capacity,
            level,
            model,
            group_size,
        )
    }

    /// See [`fragmentation::fragmentation_bp`].
    #[must_use]
    pub fn fragmentation_bp(&self, level: TopologyLevel, model: &GpuModel, group_size: u32) -> u32 {
        fragmentation::fragmentation_bp(&self.topology, &self.capacity, level, model, group_size)
    }

    /// See [`fragmentation::report`].
    #[must_use]
    pub fn fragmentation_report(&self, model: &GpuModel) -> FragmentationReport {
        fragmentation::report(&self.topology, &self.capacity, model)
    }

    /// Rebuilds every index from the snapshot's own health records,
    /// allocations and reservations, and returns each value on which the
    /// rebuilt indexes (`a`) and the snapshot's (`b`) disagree.
    ///
    /// Empty for a consistent snapshot. Anything else is a bug in
    /// incremental maintenance. If the rebuild itself is refused, that is
    /// reported as a single mismatch about the whole cluster.
    #[must_use]
    pub fn check(&self) -> Vec<Mismatch> {
        let rebuilt = recount::recount(
            &self.topology,
            &self.config,
            self.health.records(),
            self.allocations.values(),
            self.reservations.values(),
        );
        match rebuilt {
            Ok(rebuilt) => {
                let mine = IndicesRef {
                    health: &self.health,
                    capacity: &self.capacity,
                    rails: &self.rails,
                    bandwidth: &self.bandwidth,
                };
                recount::diff_views(rebuilt.view(), mine, &self.topology)
            }
            Err(error) => vec![Mismatch {
                index: match error {
                    IndexError::BandwidthExceeded { .. } => IndexKind::Bandwidth,
                    _ => IndexKind::Capacity,
                },
                subject: Subject::Cluster,
                quantity: "recount".into(),
                a: error.to_string(),
                b: "built incrementally".into(),
            }],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshots_cross_threads() {
        fn check<T: Send + Sync + Clone + 'static>() {}
        check::<ClusterSnapshot>();
    }
}
