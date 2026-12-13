//! What each queue is guaranteed, may use at most, and uses.
//!
//! A [`QuotaLedger`] keeps three numbers for every queue and GPU model:
//!
//! * `guaranteed`: GPUs the queue can count on, from its
//!   [`Quota`](topsched_model::tenancy::Quota);
//! * `limit`: the most it may hold, from the same;
//! * `in_use`: what its running workloads hold now.
//!
//! The ledger is a book, not a gate. [`charge`](QuotaLedger::charge)
//! records what a queue holds whether or not that is within its limit, so
//! that the book stays true when quotas are lowered under running
//! workloads. [`within_limit`](QuotaLedger::within_limit) is the question
//! to ask before admitting, and
//! [`CohortView::can_borrow`](crate::cohort::CohortView::can_borrow) the
//! one that also knows about lending.
//!
//! A model a queue has no limit for has a limit of zero: the queue may
//! not use it.

use std::collections::BTreeMap;

use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::QueueId;

use crate::queue::{QueueRegistry, QueueState};
use crate::{AdmissionError, GpuDemand};

/// The numbers of one queue and model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Cell {
    guaranteed: u32,
    limit: u32,
    in_use: u32,
}

/// Guarantees, limits and usage, per queue and GPU model.
///
/// See the [module documentation](self).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuotaLedger {
    queues: BTreeMap<QueueId, BTreeMap<GpuModel, Cell>>,
}

impl QuotaLedger {
    /// A ledger for the queues of `registry`, with nothing in use.
    #[must_use]
    pub fn new(registry: &QueueRegistry) -> Self {
        let queues = registry
            .queues()
            .iter()
            .map(|queue| {
                let quota = queue.quota();
                // Every guaranteed model has a limit, so the limits name
                // every model of the quota.
                let cells = quota
                    .limit()
                    .iter()
                    .map(|(model, &limit)| {
                        let cell = Cell {
                            guaranteed: quota.guaranteed_for(model),
                            limit,
                            in_use: 0,
                        };
                        (model.clone(), cell)
                    })
                    .collect();
                (queue.id().clone(), cells)
            })
            .collect();
        Self { queues }
    }

    fn cell(&self, queue: &QueueId, model: &GpuModel) -> Cell {
        self.queues
            .get(queue)
            .and_then(|cells| cells.get(model))
            .copied()
            .unwrap_or_default()
    }

    fn cells_mut(
        &mut self,
        queue: &QueueId,
    ) -> Result<&mut BTreeMap<GpuModel, Cell>, AdmissionError> {
        self.queues
            .get_mut(queue)
            .ok_or_else(|| AdmissionError::UnknownQueue(queue.clone()))
    }

    /// Whether the ledger has `queue`.
    #[must_use]
    pub fn has_queue(&self, queue: &QueueId) -> bool {
        self.queues.contains_key(queue)
    }

    /// Records that `queue` holds `gpus` more GPUs of `model`.
    ///
    /// The limit is not enforced here; see the
    /// [module documentation](self).
    ///
    /// # Errors
    ///
    /// * [`AdmissionError::UnknownQueue`] if the ledger has no such
    ///   queue.
    /// * [`AdmissionError::Overflow`] if the queue's usage of the model
    ///   would overflow `u32`.
    ///
    /// Nothing changes on an error.
    pub fn charge(
        &mut self,
        queue: &QueueId,
        model: &GpuModel,
        gpus: u32,
    ) -> Result<(), AdmissionError> {
        let cells = self.cells_mut(queue)?;
        let in_use = cells.get(model).map_or(0, |cell| cell.in_use);
        let charged = in_use
            .checked_add(gpus)
            .ok_or(AdmissionError::Overflow("quota in use"))?;
        match cells.get_mut(model) {
            Some(cell) => cell.in_use = charged,
            // A model the queue has no quota for: recorded all the same.
            None if charged > 0 => {
                cells.entry(model.clone()).or_default().in_use = charged;
            }
            None => {}
        }
        Ok(())
    }

    /// Records that `queue` holds `gpus` fewer GPUs of `model`.
    ///
    /// # Errors
    ///
    /// * [`AdmissionError::UnknownQueue`] if the ledger has no such
    ///   queue.
    /// * [`AdmissionError::Model`] holding a
    ///   [`ModelError::InvalidQuantity`] if the queue holds fewer than
    ///   `gpus` GPUs of the model.
    ///
    /// Nothing changes on an error.
    pub fn release(
        &mut self,
        queue: &QueueId,
        model: &GpuModel,
        gpus: u32,
    ) -> Result<(), AdmissionError> {
        let cells = self.cells_mut(queue)?;
        let in_use = cells.get(model).map_or(0, |cell| cell.in_use);
        let left = in_use
            .checked_sub(gpus)
            .ok_or(ModelError::InvalidQuantity {
                field: "gpus",
                value: u64::from(gpus),
                reason: "releases more than the queue has in use",
            })?;
        if let Some(cell) = cells.get_mut(model) {
            cell.in_use = left;
        }
        Ok(())
    }

    /// Whether `queue` would stay within its limit for `model` holding
    /// `gpus` more. False for a queue the ledger does not have.
    #[must_use]
    pub fn within_limit(&self, queue: &QueueId, model: &GpuModel, gpus: u32) -> bool {
        let Some(cells) = self.queues.get(queue) else {
            return false;
        };
        let cell = cells.get(model).copied().unwrap_or_default();
        cell.in_use
            .checked_add(gpus)
            .is_some_and(|total| total <= cell.limit)
    }

    /// The GPUs of `model` that `queue` is guaranteed and does not use:
    /// `guaranteed − in_use`, stopping at zero.
    #[must_use]
    pub fn guaranteed_headroom(&self, queue: &QueueId, model: &GpuModel) -> u32 {
        let cell = self.cell(queue, model);
        cell.guaranteed.saturating_sub(cell.in_use)
    }

    /// The GPUs of `model` that `queue` holds.
    #[must_use]
    pub fn in_use(&self, queue: &QueueId, model: &GpuModel) -> u32 {
        self.cell(queue, model).in_use
    }

    /// The GPUs of `model` that `queue` is guaranteed.
    #[must_use]
    pub fn guaranteed(&self, queue: &QueueId, model: &GpuModel) -> u32 {
        self.cell(queue, model).guaranteed
    }

    /// The most GPUs of `model` that `queue` may hold.
    #[must_use]
    pub fn limit(&self, queue: &QueueId, model: &GpuModel) -> u32 {
        self.cell(queue, model).limit
    }

    /// What `queue` holds, model by model, in model order. Models it
    /// holds none of are left out.
    pub fn usage_of(&self, queue: &QueueId) -> impl Iterator<Item = (&GpuModel, u32)> + '_ {
        self.queues
            .get(queue)
            .into_iter()
            .flatten()
            .filter(|(_, cell)| cell.in_use > 0)
            .map(|(model, cell)| (model, cell.in_use))
    }

    /// What `queue` holds, as a [`GpuDemand`].
    #[must_use]
    pub fn usage(&self, queue: &QueueId) -> GpuDemand {
        self.usage_of(queue)
            .map(|(model, gpus)| (model.clone(), gpus))
            .collect()
    }

    /// Recounts what every queue holds from the running workloads of
    /// `state`. Guarantees and limits are kept.
    ///
    /// # Errors
    ///
    /// As [`charge`](Self::charge), for a running workload of a queue the
    /// ledger does not have or a usage that overflows. The ledger is then
    /// left as it was.
    pub fn rebuild(&mut self, state: &QueueState) -> Result<(), AdmissionError> {
        let mut recounted = self.clone();
        for cell in recounted.queues.values_mut().flat_map(BTreeMap::values_mut) {
            cell.in_use = 0;
        }
        for entry in state.running().values() {
            recounted.charge(&entry.queue, &entry.model, entry.gpus)?;
        }
        *self = recounted;
        Ok(())
    }
}
