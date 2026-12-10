//! What is to be placed: a workload broken into placement requests.
//!
//! [`plan_workload`] reads a [`Workload`] and produces a [`WorkloadPlan`]:
//!
//! * Training, Batch and Interactive workloads become one [`GangRequest`]:
//!   every role set is placed, or none is.
//! * Inference workloads become [`WorkloadPlan::Replicas`]: one request
//!   describing a single replica, to be placed `count` times
//!   independently.
//!
//! # Rules
//!
//! * **A request's `total_gpus` always equals its shape's world size.**
//!   For training the model guarantees it. A Batch or Interactive role
//!   set whose shape disagrees with `replicas × gpus_per_replica` is
//!   refused.
//! * **A role set with no shape** gets one: tensor degree
//!   `gpus_per_replica` and, in a gang, data degree `replicas`. Each
//!   replica's GPUs then stay inside one NVLink domain, and the replicas
//!   may spread.
//! * **A role set with no communication profile** gets
//!   [`CommProfile::default_for`] its shape.
//! * **Gang requests are sorted by role name**, and each one's
//!   `rank_offset` is the GPUs of the requests before it, so the ranks of
//!   the whole gang are `0..total` with no gaps.
//! * **Spares** are [`SparePolicy::spares_for`] each role set's own GPUs.
//!   Inference replicas get no spares in this version.
//!
//! [`SparePolicy::spares_for`]: topsched_model::constraints::SparePolicy::spares_for

use serde::{Deserialize, Serialize};
use topsched_model::constraints::{Constraints, GpuSelector, Preferences};
use topsched_model::gpu::GpuSlice;
use topsched_model::ids::WorkloadId;
use topsched_model::shape::{CommProfile, ParallelismShape};
use topsched_model::workload::{RoleSet, Workload, WorkloadKind};

use crate::PlacementError;

/// What to place for one role set.
///
/// A plain record: the fields are public and
/// [`validate`](Self::validate) checks them. Requests made by
/// [`plan_workload`] are always valid.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementRequest {
    /// The workload the role set belongs to.
    pub workload: WorkloadId,
    /// The workload's kind.
    pub kind: WorkloadKind,
    /// The role set's name.
    pub role: String,
    /// Which GPUs are acceptable. A copy of the constraints' selector.
    pub gpu: GpuSelector,
    /// How much of each GPU is used. A copy of the constraints' slice.
    pub slice: GpuSlice,
    /// GPUs (or GPU slices) to place, spares not included. Equal to
    /// `shape.world_size()`.
    pub total_gpus: u32,
    /// How the ranks are parallelized.
    pub shape: ParallelismShape,
    /// How the ranks communicate.
    pub comm: CommProfile,
    /// The hard requirements.
    pub constraints: Constraints,
    /// The soft wishes.
    pub preferences: Preferences,
    /// Hot spares to hold beside the ranks.
    pub spares: u32,
    /// The workload-wide rank of this request's first rank.
    pub rank_offset: u32,
}

impl PlacementRequest {
    /// Checks the request against the rules of the
    /// [module documentation](self).
    ///
    /// # Errors
    ///
    /// * [`PlacementError::InvalidRequest`] if the role is unnamed, if
    ///   `total_gpus` is not the shape's world size, or if `gpu` or
    ///   `slice` differ from the constraints'.
    /// * [`PlacementError::Overflow`] if `rank_offset + total_gpus` or
    ///   `total_gpus + spares` overflows `u32`.
    /// * [`PlacementError::Model`] if the constraints contradict
    ///   themselves.
    pub fn validate(&self) -> Result<(), PlacementError> {
        let invalid = |what: String| Err(PlacementError::InvalidRequest(what));
        if self.role.is_empty() {
            return invalid("the role has no name".to_owned());
        }
        if self.total_gpus != self.shape.world_size() {
            return invalid(format!(
                "role {}: total_gpus {} does not equal the shape's world size {}",
                self.role,
                self.total_gpus,
                self.shape.world_size()
            ));
        }
        if &self.gpu != self.constraints.gpu() || &self.slice != self.constraints.slice() {
            return invalid(format!(
                "role {}: gpu and slice must repeat the constraints' selector and slice",
                self.role
            ));
        }
        if self.rank_offset.checked_add(self.total_gpus).is_none() {
            return Err(PlacementError::Overflow("rank offsets"));
        }
        if self.total_gpus.checked_add(self.spares).is_none() {
            return Err(PlacementError::Overflow("GPUs and spares"));
        }
        self.constraints.validate()?;
        Ok(())
    }

    /// The workload-wide ranks of this request:
    /// `rank_offset..rank_offset + total_gpus`.
    #[must_use]
    pub fn ranks(&self) -> std::ops::Range<u32> {
        self.rank_offset..self.rank_offset.saturating_add(self.total_gpus)
    }
}

/// The requests of a workload whose role sets are placed together or not
/// at all.
///
/// The requests are sorted by role name, no two share a role, and their
/// rank offsets run on from one another, starting at zero.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GangRequest {
    workload: WorkloadId,
    requests: Vec<PlacementRequest>,
}

impl GangRequest {
    /// Creates a gang. The requests may be in any order; they are stored
    /// sorted by role name and their rank offsets are set to match.
    ///
    /// # Errors
    ///
    /// * [`PlacementError::InvalidRequest`] if there are no requests, if
    ///   two share a role, if one belongs to another workload, or if one
    ///   fails [`PlacementRequest::validate`].
    /// * [`PlacementError::Overflow`] if the ranks together overflow
    ///   `u32`.
    pub fn new(
        workload: WorkloadId,
        mut requests: Vec<PlacementRequest>,
    ) -> Result<Self, PlacementError> {
        if requests.is_empty() {
            return Err(PlacementError::InvalidRequest(format!(
                "workload {workload} has no role sets to place"
            )));
        }
        requests.sort_by(|a, b| a.role.cmp(&b.role));
        if let Some(pair) = requests.windows(2).find(|w| w[0].role == w[1].role) {
            return Err(PlacementError::InvalidRequest(format!(
                "workload {workload} has two requests for role {}",
                pair[0].role
            )));
        }
        let mut offset = 0u32;
        for request in &mut requests {
            if request.workload != workload {
                return Err(PlacementError::InvalidRequest(format!(
                    "role {} belongs to workload {}, not {workload}",
                    request.role, request.workload
                )));
            }
            request.rank_offset = offset;
            request.validate()?;
            offset = offset
                .checked_add(request.total_gpus)
                .ok_or(PlacementError::Overflow("rank offsets"))?;
        }
        Ok(Self { workload, requests })
    }

    /// The workload being placed.
    #[must_use]
    pub fn workload(&self) -> &WorkloadId {
        &self.workload
    }

    /// The requests, sorted by role name. Never empty.
    #[must_use]
    pub fn requests(&self) -> &[PlacementRequest] {
        &self.requests
    }

    /// The request for `role`.
    ///
    /// # Errors
    ///
    /// Returns [`PlacementError::UnknownRole`] if the gang has no such
    /// role.
    pub fn request(&self, role: &str) -> Result<&PlacementRequest, PlacementError> {
        self.requests
            .binary_search_by(|request| request.role.as_str().cmp(role))
            .map(|index| &self.requests[index])
            .map_err(|_| PlacementError::UnknownRole(role.to_owned()))
    }

    /// GPUs all requests need together, spares not included. Also the
    /// number of ranks.
    #[must_use]
    pub fn total_gpus(&self) -> u32 {
        // `new` proved with checked arithmetic that the sum fits.
        self.requests.iter().map(|r| r.total_gpus).sum()
    }

    /// Spares all requests ask for together, stopping at `u32::MAX`.
    #[must_use]
    pub fn total_spares(&self) -> u32 {
        self.requests
            .iter()
            .fold(0, |sum, r| sum.saturating_add(r.spares))
    }
}

/// How a workload is to be placed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
// One plan is made per workload and moved, not stored in bulk, so the
// size of the larger variant costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub enum WorkloadPlan {
    /// All role sets together: Training, Batch and Interactive.
    Gang(GangRequest),
    /// Independent copies of one request: Inference.
    Replicas {
        /// The workload being placed.
        workload: WorkloadId,
        /// What one replica needs. Its `rank_offset` and `spares` are 0.
        request: PlacementRequest,
        /// How many replicas to place. Never zero.
        count: u32,
    },
}

impl WorkloadPlan {
    /// The workload being placed.
    #[must_use]
    pub fn workload(&self) -> &WorkloadId {
        match self {
            Self::Gang(gang) => gang.workload(),
            Self::Replicas { workload, .. } => workload,
        }
    }

    /// GPUs the whole plan needs, spares not included: the gang's total,
    /// or one replica's GPUs times the replica count.
    #[must_use]
    pub fn total_gpus(&self) -> u32 {
        match self {
            Self::Gang(gang) => gang.total_gpus(),
            // The role set proved that replicas x gpus_per_replica fits.
            Self::Replicas { request, count, .. } => request.total_gpus.saturating_mul(*count),
        }
    }
}

/// Breaks `workload` into placement requests. See the
/// [module documentation](self) for the rules.
///
/// # Errors
///
/// * [`PlacementError::InvalidRequest`] if a Batch or Interactive role
///   set has a shape whose world size is not
///   `replicas × gpus_per_replica`, or if an Inference workload has more
///   than one role set, which this version does not place.
/// * [`PlacementError::Model`] if a default shape cannot be built.
pub fn plan_workload(workload: &Workload) -> Result<WorkloadPlan, PlacementError> {
    let id = workload.id();
    if workload.kind() == WorkloadKind::Inference {
        let [role_set] = workload.role_sets() else {
            return Err(PlacementError::InvalidRequest(format!(
                "inference workload {id} has {} role sets; only one is supported",
                workload.role_sets().len()
            )));
        };
        let request = request_for(workload, role_set, 1, 0)?;
        return Ok(WorkloadPlan::Replicas {
            workload: id.clone(),
            request,
            count: role_set.replicas(),
        });
    }

    let requests = workload
        .role_sets()
        .iter()
        .map(|role_set| {
            let spares = workload.spares().spares_for(role_set.total_gpus());
            request_for(workload, role_set, role_set.replicas(), spares)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(WorkloadPlan::Gang(GangRequest::new(id.clone(), requests)?))
}

/// The request for `replicas` replicas of `role_set`, at rank offset 0.
fn request_for(
    workload: &Workload,
    role_set: &RoleSet,
    replicas: u32,
    spares: u32,
) -> Result<PlacementRequest, PlacementError> {
    // The role set proved that its own replicas x gpus_per_replica fits,
    // and `replicas` is that count or 1.
    let total_gpus = replicas * role_set.gpus_per_replica();
    let shape = match role_set.shape() {
        Some(shape) => *shape,
        None => ParallelismShape::new(role_set.gpus_per_replica(), 1, replicas, 1, 1)?,
    };
    if shape.world_size() != total_gpus {
        return Err(PlacementError::InvalidRequest(format!(
            "workload {}, role set {}: shape world size {} does not equal the {total_gpus} GPUs \
             to place",
            workload.id(),
            role_set.name(),
            shape.world_size()
        )));
    }
    let comm = role_set
        .comm()
        .cloned()
        .unwrap_or_else(|| CommProfile::default_for(&shape));
    let constraints = workload.constraints();
    Ok(PlacementRequest {
        workload: workload.id().clone(),
        kind: workload.kind(),
        role: role_set.name().to_owned(),
        gpu: constraints.gpu().clone(),
        slice: constraints.slice().clone(),
        total_gpus,
        shape,
        comm,
        constraints: constraints.clone(),
        preferences: workload.preferences().clone(),
        spares,
        rank_offset: 0,
    })
}
