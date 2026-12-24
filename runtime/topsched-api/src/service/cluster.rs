//! The cluster: queues, the scheduler's status, the topology,
//! allocations and reservations.
//!
//! Everything but the two listings of the store is read from the
//! engine's view of the cluster, [`ApiState::view`]: what its next cycle
//! decides on.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use topsched_engine::lifecycle_driver::TOPOLOGY_NAME;
use topsched_engine::topsched_core::admission::aging::effective_priority;
use topsched_engine::topsched_core::admission::fairshare::standing_bp;
use topsched_engine::topsched_core::admission::ordering::OrderedQueues;
use topsched_engine::topsched_core::admission::GpuDemand;
use topsched_engine::topsched_core::prelude::Topology;
use topsched_engine::topsched_core::topology::TopologySpec;
use topsched_engine::topsched_store::keys::{Key, KeyKind};
use topsched_engine::{EngineStatus, Mirror, WorkloadStatus};
use topsched_model::allocation::{Allocation, AllocationState};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DomainId, QueueId, WorkloadId};
use topsched_model::reservation::{Reservation, ReservationState};
use topsched_model::topology::{Domain, Endpoint, Gpu, Link, TopologyLevel};
use topsched_proto::convert::{list, req};
use topsched_proto::{v1, ConvertError, ConvertResult, ConvertResultExt};

use super::{pager, Caller};
use crate::auth::Operation;
use crate::convert::TopologySummary;
use crate::errors::ApiError;
use crate::pagination::{FilterHash, Page, PageFilter, PageRequest};
use crate::state::ApiState;

/// The most waiting workloads [`QueueStatus::order`] lists.
pub const MAX_ORDER: usize = 1_000;

/// What a queue holds of one GPU model, against its quota.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct QuotaUsage {
    /// The model.
    pub model: GpuModel,
    /// GPUs the queue is guaranteed.
    pub guaranteed: u32,
    /// The most GPUs the queue may use.
    pub limit: u32,
    /// GPUs the queue's running workloads hold.
    pub in_use: u32,
}

/// A waiting workload and its place in line.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct QueuedWorkload {
    /// The workload.
    pub workload: WorkloadId,
    /// Its place among the queue's waiting workloads, from zero.
    pub position: u32,
    /// Its priority with aging counted in.
    pub effective_priority: i64,
}

/// A queue at a glance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct QueueStatus {
    /// Its workloads that wait, those no cycle has taken in yet
    /// included.
    pub pending: u32,
    /// Its workloads that run.
    pub running: u32,
    /// Its fair-share standing, in basis points: lower is more
    /// deserving.
    pub standing_bp: u64,
    /// What it holds of each model it may use, in model order.
    pub usage: Vec<QuotaUsage>,
    /// The reservations held for its workloads, by ID.
    pub reservations: Vec<Reservation>,
    /// Its waiting workloads in the order they are tried, at most
    /// [`MAX_ORDER`] of them. Workloads that no cycle has taken in yet,
    /// or that wait for an admission check, have no place yet.
    pub order: Vec<QueuedWorkload>,
}

/// A domain, what is under it and what leaves it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DomainDetail {
    /// The domain.
    pub domain: Domain,
    /// Its child domains, by ID.
    pub children: Vec<Domain>,
    /// Its GPUs, by ID.
    pub gpus: Vec<Gpu>,
    /// The links with one end inside it and the other outside, by ID.
    pub uplinks: Vec<Link>,
    /// Its free GPUs of each model it has. In JSON, a list of
    /// `{ "model", "count" }`.
    #[serde(serialize_with = "crate::convert::serialize_model_counts")]
    pub free: BTreeMap<GpuModel, u32>,
}

/// Which allocations a listing holds. Every filter that is set must
/// match; no states match every state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllocationFilters {
    /// Only allocations in one of these states.
    pub states: Vec<AllocationState>,
    /// Only the allocations of this workload.
    pub workload: Option<WorkloadId>,
}

impl PageFilter<Allocation> for AllocationFilters {
    fn fingerprint(&self, hash: &mut FilterHash) {
        if let Some(workload) = &self.workload {
            hash.field("workload", workload);
        }
        let states: BTreeSet<String> = self.states.iter().map(|s| format!("{s:?}")).collect();
        for state in &states {
            hash.field("state", state);
        }
    }

    fn matches(&self, allocation: &Allocation) -> bool {
        self.workload
            .as_ref()
            .is_none_or(|workload| allocation.workload() == workload)
            && (self.states.is_empty() || self.states.contains(&allocation.state()))
    }
}

/// Which reservations a listing holds. Every filter that is set must
/// match; no states match every state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReservationFilters {
    /// Only reservations in one of these states.
    pub states: Vec<ReservationState>,
    /// Only the reservations of this workload.
    pub workload: Option<WorkloadId>,
}

impl PageFilter<Reservation> for ReservationFilters {
    fn fingerprint(&self, hash: &mut FilterHash) {
        if let Some(workload) = &self.workload {
            hash.field("workload", workload);
        }
        let states: BTreeSet<String> = self.states.iter().map(|s| format!("{s:?}")).collect();
        for state in &states {
            hash.field("state", state);
        }
    }

    fn matches(&self, reservation: &Reservation) -> bool {
        self.workload
            .as_ref()
            .is_none_or(|workload| reservation.workload() == workload)
            && (self.states.is_empty() || self.states.contains(&reservation.state()))
    }
}

/// Domains of one level, or of all.
struct LevelFilter(Option<TopologyLevel>);

impl PageFilter<Domain> for LevelFilter {
    fn fingerprint(&self, hash: &mut FilterHash) {
        if let Some(level) = self.0 {
            hash.field("level", &format_args!("{level:?}"));
        }
    }

    fn matches(&self, domain: &Domain) -> bool {
        self.0.is_none_or(|level| domain.level() == level)
    }
}

/// The GPUs of each model in `topology`.
fn capacity(topology: &Topology) -> GpuDemand {
    let mut capacity = GpuDemand::new();
    for gpu in topology.gpus() {
        *capacity.entry(gpu.spec.model().clone()).or_insert(0) += 1;
    }
    capacity
}

/// Whether `domain` is `ancestor` or lies under it.
fn within(topology: &Topology, mut domain: DomainId, ancestor: DomainId) -> bool {
    loop {
        if domain == ancestor {
            return true;
        }
        match topology.domain(domain).and_then(Domain::parent) {
            Some(parent) => domain = parent,
            None => return false,
        }
    }
}

/// The cluster. See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct ClusterService {
    state: ApiState,
}

impl ClusterService {
    /// The service over `state`.
    #[must_use]
    pub fn new(state: ApiState) -> Self {
        Self { state }
    }

    /// Queue `queue` at a glance.
    ///
    /// The order is the one a cycle starting now would begin with:
    /// highest effective priority first, then lowest standing, then the
    /// queue's ordering policy, then the workload ID. A cycle reorders as
    /// it admits, and with the policy's `tie_shuffle` breaks ties at
    /// random instead of by ID.
    ///
    /// # Errors
    ///
    /// [`ApiError::NotFound`] if there is no such queue.
    pub fn queue_status(&self, caller: &Caller, queue: &QueueId) -> Result<QueueStatus, ApiError> {
        caller.authorize(Operation::GetQueueStatus, None)?;
        let view = self.state.view();
        let mirror: &Mirror = view.mirror();
        let registered = mirror
            .queue_registry
            .get(queue)
            .ok_or_else(|| ApiError::not_found("queue", queue))?;
        let capacity = capacity(&mirror.topology);
        let admission = &mirror.policy.admission;
        let now = self.state.now();

        let submitted = mirror
            .records
            .values()
            .filter(|(record, _)| {
                matches!(record.status, WorkloadStatus::Submitted) && record.spec.queue() == queue
            })
            .count();
        let pending = mirror.queues.pending_count(queue) + submitted;
        let running = mirror
            .queues
            .running()
            .values()
            .filter(|entry| &entry.queue == queue)
            .count();
        let standing = standing_bp(
            queue,
            &mirror.history,
            &mirror.quota,
            &capacity,
            admission,
            registered.fair_share_weight(),
        );

        let quota = registered.quota();
        let models: BTreeSet<&GpuModel> = quota
            .limit()
            .keys()
            .chain(quota.guaranteed().keys())
            .collect();
        let usage = models
            .into_iter()
            .map(|model| QuotaUsage {
                model: model.clone(),
                guaranteed: mirror.quota.guaranteed(queue, model),
                limit: mirror.quota.limit(queue, model),
                in_use: mirror.quota.in_use(queue, model),
            })
            .collect();

        let reservations = mirror
            .snapshot
            .reservations()
            .values()
            .filter(|reservation| {
                mirror
                    .records
                    .get(reservation.workload())
                    .is_some_and(|(record, _)| record.spec.queue() == queue)
            })
            .cloned()
            .collect();

        let ordered = OrderedQueues::build(
            &mirror.queues,
            &mirror.priorities,
            &mirror.queue_registry,
            &mirror.quota,
            &mirror.history,
            &capacity,
            admission,
            now,
        )
        .map_err(|error| ApiError::internal(&error, caller.rid()))?;
        let order = ordered
            .filter(|entry| &entry.queue == queue)
            .take(MAX_ORDER)
            .enumerate()
            .map(|(position, entry)| QueuedWorkload {
                workload: entry.workload.clone(),
                position: u32::try_from(position).unwrap_or(u32::MAX),
                effective_priority: effective_priority(entry, &mirror.priorities, admission, now),
            })
            .collect();

        let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        Ok(QueueStatus {
            pending: count(pending),
            running: count(running),
            standing_bp: standing,
            usage,
            reservations,
            order,
        })
    }

    /// The scheduler and its cluster at a glance: the engine's status,
    /// the topology's summary and the free GPUs of each model the
    /// cluster has.
    ///
    /// # Errors
    ///
    /// [`ApiError::PermissionDenied`] only.
    pub fn cluster_status(
        &self,
        caller: &Caller,
    ) -> Result<(EngineStatus, TopologySummary, BTreeMap<GpuModel, u32>), ApiError> {
        caller.authorize(Operation::GetClusterStatus, None)?;
        let status = self.state.engine.status();
        let view = self.state.view();
        let topology = &view.topology;
        let root = topology.root();
        let free = capacity(topology)
            .into_keys()
            .map(|model| {
                let gpus = view.snapshot.free(root, &model);
                (model, gpus)
            })
            .collect();
        Ok((status, TopologySummary::of(topology), free))
    }

    /// The topology's summary and one page of its domains, of `level`
    /// or of every level, by ID.
    ///
    /// # Errors
    ///
    /// As [`Pager::page_in_memory`](crate::pagination::Pager::page_in_memory).
    pub fn topology(
        &self,
        caller: &Caller,
        level: Option<TopologyLevel>,
        page: &PageRequest,
    ) -> Result<(TopologySummary, Page<Domain>), ApiError> {
        caller.authorize(Operation::GetTopology, None)?;
        let view = self.state.view();
        let topology = &view.topology;
        let mut domains: Vec<(Vec<u8>, Domain)> = topology
            .domains()
            .map(|domain| (domain.id().get().to_be_bytes().to_vec(), domain.clone()))
            .collect();
        domains.sort_by(|a, b| a.0.cmp(&b.0));
        let page = pager(&self.state, caller).page_in_memory(
            domains,
            KeyKind::Topology,
            &LevelFilter(level),
            page.page_size,
            page.token.as_deref(),
            view.revision(),
        )?;
        Ok((TopologySummary::of(topology), page))
    }

    /// The spec the topology was bootstrapped from, as the store holds
    /// it. Building it gives the
    /// topology the server schedules, every element under the same ID,
    /// which the listing of domains alone does not: it has no nodes,
    /// NICs, switches or links.
    ///
    /// # Errors
    ///
    /// [`ApiError::NotFound`] if the store holds no topology.
    pub fn topology_spec(&self, caller: &Caller) -> Result<TopologySpec, ApiError> {
        caller.authorize(Operation::GetTopologySpec, None)?;
        let key = Key::topology(TOPOLOGY_NAME)
            .map_err(|error| ApiError::internal(&error, caller.rid()))?;
        self.state
            .typed
            .get_typed::<TopologySpec>(&key)
            .map_err(|error| ApiError::from_store(error, caller.rid()))?
            .map(|stored| stored.value)
            .ok_or_else(|| ApiError::not_found("topology", TOPOLOGY_NAME))
    }

    /// Domain `id`, what is under it and what leaves it.
    ///
    /// # Errors
    ///
    /// [`ApiError::NotFound`] if the topology has no such domain.
    pub fn domain(&self, caller: &Caller, id: DomainId) -> Result<DomainDetail, ApiError> {
        caller.authorize(Operation::GetDomain, None)?;
        let view = self.state.view();
        let topology: &Topology = &view.topology;
        let domain = topology
            .domain(id)
            .ok_or_else(|| ApiError::not_found("domain", id))?
            .clone();
        let mut children: Vec<Domain> = topology
            .children(id)
            .iter()
            .filter_map(|&child| topology.domain(child).cloned())
            .collect();
        children.sort_by_key(Domain::id);
        let gpu_ids: BTreeSet<_> = topology.gpus_in(id).iter().copied().collect();
        let gpus: Vec<Gpu> = gpu_ids
            .iter()
            .filter_map(|&gpu| topology.gpu(gpu).cloned())
            .collect();

        let inside = |endpoint: Endpoint| match endpoint {
            Endpoint::Gpu(gpu) => gpu_ids.contains(&gpu),
            Endpoint::Nic(nic) => topology
                .nic(nic)
                .and_then(|nic| topology.node(nic.node()))
                .is_some_and(|node| within(topology, node.domain(), id)),
            Endpoint::Switch(switch) => topology
                .switch(switch)
                .is_some_and(|switch| within(topology, switch.domain, id)),
        };
        let mut uplinks: Vec<Link> = topology
            .links()
            .filter(|link| inside(link.a()) != inside(link.b()))
            .cloned()
            .collect();
        uplinks.sort_by_key(Link::id);

        let models: BTreeSet<GpuModel> = gpus.iter().map(|gpu| gpu.spec.model().clone()).collect();
        let free = models
            .into_iter()
            .map(|model| {
                let gpus = view.snapshot.free(id, &model);
                (model, gpus)
            })
            .collect();
        Ok(DomainDetail {
            domain,
            children,
            gpus,
            uplinks,
            free,
        })
    }

    /// One page of the allocations `filters` select, in ID order.
    ///
    /// # Errors
    ///
    /// As [`Pager::read_page`](crate::pagination::Pager::read_page).
    pub fn allocations(
        &self,
        caller: &Caller,
        filters: &AllocationFilters,
        page: &PageRequest,
    ) -> Result<Page<Allocation>, ApiError> {
        caller.authorize(Operation::ListAllocations, None)?;
        let page = pager(&self.state, caller).read_page(
            &*self.state.store,
            KeyKind::Allocation,
            filters,
            page.page_size,
            page.token.as_deref(),
        )?;
        Ok(page.map(|(allocation, _)| allocation))
    }

    /// One page of the reservations `filters` select, in ID order.
    ///
    /// # Errors
    ///
    /// As [`Pager::read_page`](crate::pagination::Pager::read_page).
    pub fn reservations(
        &self,
        caller: &Caller,
        filters: &ReservationFilters,
        page: &PageRequest,
    ) -> Result<Page<Reservation>, ApiError> {
        caller.authorize(Operation::ListReservations, None)?;
        let page = pager(&self.state, caller).read_page(
            &*self.state.store,
            KeyKind::Reservation,
            filters,
            page.page_size,
            page.token.as_deref(),
        )?;
        Ok(page.map(|(reservation, _)| reservation))
    }
}

// ---------------------------------------------------------------------
// As messages
// ---------------------------------------------------------------------

impl From<&QueueStatus> for v1::GetQueueStatusResponse {
    fn from(status: &QueueStatus) -> Self {
        Self {
            pending: status.pending,
            running: status.running,
            standing_bp: status.standing_bp,
            usage: status
                .usage
                .iter()
                .map(|usage| v1::QueueQuotaUsage {
                    model: Some((&usage.model).into()),
                    guaranteed: usage.guaranteed,
                    limit: usage.limit,
                    in_use: usage.in_use,
                })
                .collect(),
            reservations: status
                .reservations
                .iter()
                .map(v1::Reservation::from)
                .collect(),
            order: status
                .order
                .iter()
                .map(|queued| v1::QueuedWorkload {
                    workload_id: queued.workload.to_string(),
                    position: queued.position,
                    effective_priority: queued.effective_priority,
                })
                .collect(),
        }
    }
}

impl From<&DomainDetail> for v1::GetDomainResponse {
    fn from(detail: &DomainDetail) -> Self {
        Self {
            domain: Some(v1::Domain::from(&detail.domain)),
            children: detail.children.iter().map(v1::Domain::from).collect(),
            gpus: detail.gpus.iter().map(v1::Gpu::from).collect(),
            uplinks: detail.uplinks.iter().map(v1::Link::from).collect(),
            free: crate::convert::model_counts(&detail.free),
        }
    }
}

impl TryFrom<v1::GetQueueStatusResponse> for QueueStatus {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At the field that is missing or does not convert.
    fn try_from(status: v1::GetQueueStatusResponse) -> ConvertResult<Self> {
        Ok(Self {
            pending: status.pending,
            running: status.running,
            standing_bp: status.standing_bp,
            usage: list(status.usage, "usage", |usage: v1::QueueQuotaUsage| {
                Ok(QuotaUsage {
                    model: req(usage.model, "model")
                        .and_then(|model| GpuModel::try_from(model).at("model"))?,
                    guaranteed: usage.guaranteed,
                    limit: usage.limit,
                    in_use: usage.in_use,
                })
            })?,
            reservations: list(status.reservations, "reservations", Reservation::try_from)?,
            order: list(status.order, "order", |queued: v1::QueuedWorkload| {
                Ok(QueuedWorkload {
                    workload: queued
                        .workload_id
                        .parse()
                        .map_err(|error| ConvertError::model("workload_id", error))?,
                    position: queued.position,
                    effective_priority: queued.effective_priority,
                })
            })?,
        })
    }
}

impl TryFrom<v1::GetDomainResponse> for DomainDetail {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At the field that is missing or does not convert.
    fn try_from(detail: v1::GetDomainResponse) -> ConvertResult<Self> {
        Ok(Self {
            domain: req(detail.domain, "domain")
                .and_then(|domain| Domain::try_from(domain).at("domain"))?,
            children: list(detail.children, "children", Domain::try_from)?,
            gpus: list(detail.gpus, "gpus", Gpu::try_from)?,
            uplinks: list(detail.uplinks, "uplinks", Link::try_from)?,
            free: crate::convert::model_counts_from(detail.free, "free")?,
        })
    }
}
