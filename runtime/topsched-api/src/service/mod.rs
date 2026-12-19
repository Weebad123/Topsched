//! The service layer: every endpoint of the API, once, for both
//! transports.
//!
//! Every method takes the [`Caller`] and core types, and returns core
//! types or an [`ApiError`]. Each authorizes the caller itself, with
//! [`authorize`], before it reads or writes anything a refusal would
//! reveal, so that both transports enforce the same rules.
//!
//! | Module | Service | Operations |
//! | --- | --- | --- |
//! | [`workloads`] | [`WorkloadService`] | Submit, withdraw, get, list, resize, preview, explain. |
//! | [`cluster`] | [`ClusterService`] | Queue and cluster status, the topology, allocations and reservations. |
//! | [`admin`] | [`AdminService`] | Bootstrap, signals, health, faults, cycles, policy, metrics. |
//!
//! # How writes are made
//!
//! * Submissions go through
//!   [`EngineHandle::submit_workload`](topsched_engine::EngineHandle::submit_workload).
//! * Lifecycle changes, a withdrawal or a resize, are signals pushed to
//!   the engine's inbox, for its next cycle.
//! * Health records and policies are put to the store directly, with a
//!   compare-and-swap on the key's revision.
//!
//! # Blocking
//!
//! The store and the engine answer synchronously, and a persistent store
//! reads from disk. The methods are synchronous accordingly; a handler
//! on an async runtime calls them where blocking is allowed. The one
//! method that computes at length, [`WorkloadService::preview`], is
//! async and runs on a blocking thread itself.

use topsched_engine::topsched_store::codec::{AnyCodec, Codec, SCHEMA_V1};
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::{EngineError, WorkloadRecord};
use topsched_model::ids::{Revision, TenantId, WorkloadId};

use crate::auth::{authorize, Operation, Principal};
use crate::errors::ApiError;
use crate::pagination::Pager;
use crate::state::{ApiState, RequestId};

pub mod admin;
pub mod cluster;
pub mod workloads;

pub use self::admin::{AdminService, BootstrapRequest, Fault, PolicyView};
pub use self::cluster::{
    AllocationFilters, ClusterService, DomainDetail, QueueStatus, QueuedWorkload, QuotaUsage,
    ReservationFilters, MAX_ORDER,
};
pub use self::workloads::{PreviewResult, WorkloadFilters, WorkloadService};

/// Who is asking, and which request this is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Caller {
    /// Who is asking.
    pub principal: Principal,
    /// The ID of the request, for the log and for internal errors.
    pub request_id: RequestId,
}

impl Caller {
    /// `principal`, asking in the request `request_id`.
    #[must_use]
    pub fn new(principal: Principal, request_id: RequestId) -> Self {
        Self {
            principal,
            request_id,
        }
    }

    /// The request ID as text.
    #[must_use]
    pub fn rid(&self) -> &str {
        self.request_id.as_str()
    }

    /// Whether the caller may ask for `operation`, for `tenant`: see
    /// [`authorize`].
    ///
    /// # Errors
    ///
    /// [`ApiError::PermissionDenied`].
    pub fn authorize(
        &self,
        operation: Operation,
        tenant: Option<&TenantId>,
    ) -> Result<(), ApiError> {
        authorize(&self.principal, operation, tenant)
    }

    /// Whether the caller's role allows `operation` at all, before the
    /// tenant it concerns is known. A write is authorized again, with
    /// its tenant, once the object has been read: this check keeps
    /// callers who may not write at all from learning what exists.
    ///
    /// # Errors
    ///
    /// [`ApiError::PermissionDenied`].
    pub fn authorize_role(&self, operation: Operation) -> Result<(), ApiError> {
        match operation.required_role() {
            Some(required) if self.principal.role < required => {
                Err(ApiError::PermissionDenied { required })
            }
            _ => Ok(()),
        }
    }

    /// An error of the engine, for this request.
    #[must_use]
    pub fn engine_error(&self, error: EngineError) -> ApiError {
        ApiError::from_engine(error, self.rid())
    }
}

/// Every service, over one state.
#[derive(Clone, Debug)]
pub struct Services {
    /// Workloads.
    pub workloads: WorkloadService,
    /// The cluster.
    pub cluster: ClusterService,
    /// Administration.
    pub admin: AdminService,
}

impl Services {
    /// The services of `state`.
    #[must_use]
    pub fn new(state: ApiState) -> Self {
        Self {
            workloads: WorkloadService::new(state.clone()),
            cluster: ClusterService::new(state.clone()),
            admin: AdminService::new(state),
        }
    }
}

/// A pager for `caller`'s request, with the sizes of `state`'s limits.
pub(crate) fn pager(state: &ApiState, caller: &Caller) -> Pager {
    Pager::new(&state.config.limits, caller.rid())
}

/// The stored record of workload `id`, with the revision it was written
/// at; none if there is no such workload.
pub(crate) fn read_record(
    state: &ApiState,
    caller: &Caller,
    id: &WorkloadId,
) -> Result<Option<(WorkloadRecord, Revision)>, ApiError> {
    let Some(kv) = state
        .store
        .get(&Key::workload(id).to_bytes(), None)
        .map_err(|error| ApiError::from_store(error, caller.rid()))?
    else {
        return Ok(None);
    };
    let record: WorkloadRecord = AnyCodec::default()
        .decode_as(&kv.value, SCHEMA_V1)
        .map_err(|error| {
            ApiError::internal(&format_args!("workload {id}: {error}"), caller.rid())
        })?;
    Ok(Some((record, kv.mod_revision)))
}

/// As [`read_record`], with [`ApiError::NotFound`] for a workload there
/// is not.
pub(crate) fn existing_record(
    state: &ApiState,
    caller: &Caller,
    id: &WorkloadId,
) -> Result<(WorkloadRecord, Revision), ApiError> {
    read_record(state, caller, id)?.ok_or_else(|| ApiError::not_found("workload", id))
}
