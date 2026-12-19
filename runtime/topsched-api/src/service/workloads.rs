//! Workloads: submit, withdraw, read, list, resize, preview and explain.
//!
//! # Preview
//!
//! [`WorkloadService::preview`] answers what the engine's next cycle
//! would do with the workload if it were the only one waiting: it takes
//! the very steps a cycle takes to place one workload, on the engine's
//! current view of the cluster.
//!
//! 1. [`plan_workload`] breaks the workload into placement requests.
//! 2. The placers are built as the engine builds its own: from the
//!    view's topology and the placement settings and budget of its
//!    policy, under the builtin policy hooks and without a performance
//!    model, and they score with the weights the policy gives the
//!    workload.
//! 3. A gang is placed with [`Placer::place_gang`] and its ranks and
//!    spares read off the allocation it would become; inference replicas
//!    are placed with [`ReplicaPlacer::place_replicas`], every replica
//!    or none, and their ranks numbered in the order placed.
//! 4. The scope is the narrowest domain that holds every candidate and
//!    the score the candidates' scores added up, as a decision records
//!    them.
//!
//! A preview considers placement only. Whether the workload's queue may
//! hold the GPUs, and when its turn comes, are for admission, which the
//! preview does not run. Nothing is taken or written.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde::Serialize;

use topsched_engine::topsched_core::cycle::{PolicySet, Signal};
use topsched_engine::topsched_core::placement::{
    plan_workload, Candidate, PlacementOutcome, Placer, ReplicaPlacer, ScoreBreakdown, Weights,
    WorkloadPlan,
};
use topsched_engine::topsched_core::prelude::{DecisionRecord, Topology};
use topsched_engine::topsched_store::keys::KeyKind;
use topsched_engine::{EngineError, EngineHandle, Mirror, WorkloadRecord, WorkloadStatus};
use topsched_model::allocation::RankAssignment;
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, Epoch, GpuId, QueueId, Revision, TenantId, WorkloadId,
};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::workload::{Workload, WorkloadKind};
use topsched_proto::convert::{list, workload_from_submission};
use topsched_proto::{v1, ConvertError, ConvertResult, ConvertResultExt};

use super::{existing_record, pager, read_record, Caller};
use crate::auth::Operation;
use crate::convert::{WorkloadPhase, WorkloadView};
use crate::errors::ApiError;
use crate::pagination::{FilterHash, Page, PageFilter, PageRequest};
use crate::state::ApiState;

/// Which workloads a listing holds. Every filter that is set must
/// match; an empty set of phases matches every phase.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkloadFilters {
    /// Only workloads of this queue.
    pub queue: Option<QueueId>,
    /// Only workloads of this tenant.
    pub tenant: Option<TenantId>,
    /// Only workloads in one of these phases.
    pub phases: BTreeSet<WorkloadPhase>,
}

/// The filters, with the engine to read the phase of a workload that
/// ended from.
struct WorkloadMatcher<'a> {
    filters: &'a WorkloadFilters,
    engine: &'a EngineHandle,
}

impl PageFilter<WorkloadRecord> for WorkloadMatcher<'_> {
    fn fingerprint(&self, hash: &mut FilterHash) {
        let filters = self.filters;
        if let Some(queue) = &filters.queue {
            hash.field("queue", queue);
        }
        if let Some(tenant) = &filters.tenant {
            hash.field("tenant", tenant);
        }
        // A set: the same phases in any order hash the same.
        for phase in &filters.phases {
            hash.field("phase", phase);
        }
    }

    fn matches(&self, record: &WorkloadRecord) -> bool {
        let filters = self.filters;
        let spec = &record.spec;
        if filters
            .queue
            .as_ref()
            .is_some_and(|queue| spec.queue() != queue)
            || filters
                .tenant
                .as_ref()
                .is_some_and(|tenant| spec.tenant() != tenant)
        {
            return false;
        }
        if filters.phases.is_empty() {
            return true;
        }
        // The engine's decisions are consulted only for workloads that
        // ended.
        let latest = matches!(record.status, WorkloadStatus::Ended)
            .then(|| self.engine.explain(spec.id()))
            .flatten();
        filters
            .phases
            .contains(&WorkloadPhase::of(record, latest.as_ref()))
    }
}

/// What the next cycle would do with a workload. See the
/// [module documentation](self#preview).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PreviewResult {
    /// Whether it would be placed.
    pub placeable: bool,
    /// Where each rank would run, by rank. Empty if not placeable.
    pub ranks: Vec<RankAssignment>,
    /// The GPUs that would be held as hot spares, sorted.
    pub spares: Vec<GpuId>,
    /// How the placement scores, if placeable.
    pub score: Option<ScoreBreakdown>,
    /// The narrowest domain holding the placement, if placeable.
    pub scope: Option<DomainId>,
    /// Why it would not be placed, if not.
    pub reasons: ReasonTrail,
}

impl PreviewResult {
    fn pending(reasons: ReasonTrail) -> Self {
        Self {
            placeable: false,
            ranks: Vec::new(),
            spares: Vec::new(),
            score: None,
            scope: None,
            reasons,
        }
    }

    /// Every GPU the placement would take: the ranks' and the spares'.
    #[must_use]
    pub fn gpus(&self) -> BTreeSet<GpuId> {
        self.ranks
            .iter()
            .map(|rank| rank.gpu)
            .chain(self.spares.iter().copied())
            .collect()
    }
}

impl From<&PreviewResult> for v1::PreviewPlacementResponse {
    fn from(preview: &PreviewResult) -> Self {
        Self {
            placeable: preview.placeable,
            ranks: preview.ranks.iter().map(v1::RankAssignment::from).collect(),
            spares: preview.spares.iter().map(|gpu| gpu.get()).collect(),
            score: preview.score.as_ref().map(v1::ScoreBreakdown::from),
            scope_domain_id: preview.scope.map(DomainId::get),
            reasons: Some(v1::ReasonTrail::from(&preview.reasons)),
        }
    }
}

/// Workloads. See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct WorkloadService {
    state: ApiState,
}

impl WorkloadService {
    /// The service over `state`.
    #[must_use]
    pub fn new(state: ApiState) -> Self {
        Self { state }
    }

    /// Hands in `workload`, as submitted now: whatever it says it was
    /// submitted at is replaced by the engine's clock.
    ///
    /// # Errors
    ///
    /// * [`ApiError::PermissionDenied`] unless the caller may submit for
    ///   the workload's tenant.
    /// * [`ApiError::AlreadyExists`] if a workload of its ID is stored.
    /// * [`ApiError::FailedPrecondition`] if the cluster's queues refuse
    ///   it: an unknown queue, a class the queue does not allow, a tenant
    ///   or project that is not the queue's.
    /// * [`ApiError::Unavailable`] if the engine is stopping.
    pub fn submit(
        &self,
        caller: &Caller,
        workload: Workload,
    ) -> Result<(WorkloadId, Revision), ApiError> {
        caller.authorize(Operation::SubmitWorkload, Some(workload.tenant()))?;
        let workload = workload_from_submission(v1::Workload::from(&workload), self.state.now())
            .map_err(|error| ApiError::from_convert(error.at("workload"), caller.rid()))?;
        let id = workload.id().clone();
        match self.state.engine.submit_workload(workload) {
            Ok(revision) => Ok((id, revision)),
            // The engine says why in words; whether the ID is taken is
            // read from the store, not from them.
            Err(EngineError::Refused(why)) => match read_record(&self.state, caller, &id)? {
                Some(_) => Err(ApiError::already_exists("workload", &id)),
                None => Err(ApiError::failed_precondition(why)),
            },
            Err(error) => Err(caller.engine_error(error)),
        }
    }

    /// Asks for workload `id` to be withdrawn, by its next cycle.
    ///
    /// # Errors
    ///
    /// * [`ApiError::PermissionDenied`] unless the caller may withdraw
    ///   for the workload's tenant.
    /// * [`ApiError::NotFound`] if there is no such workload.
    /// * [`ApiError::FailedPrecondition`] if it has already ended.
    /// * [`ApiError::Unavailable`] if the engine takes no signal now.
    pub fn withdraw(&self, caller: &Caller, id: &WorkloadId) -> Result<(), ApiError> {
        caller.authorize_role(Operation::WithdrawWorkload)?;
        let (record, _) = existing_record(&self.state, caller, id)?;
        caller.authorize(Operation::WithdrawWorkload, Some(record.spec.tenant()))?;
        if !record.is_live() {
            return Err(ApiError::failed_precondition(format!(
                "workload {id} has already ended"
            )));
        }
        self.signal(Signal::Withdraw {
            workload: id.clone(),
        })
    }

    fn signal(&self, signal: Signal) -> Result<(), ApiError> {
        self.state.engine.push_signal(signal).map_err(|dropped| {
            ApiError::unavailable(format!(
                "{dropped}: the scheduler's inbox is full or it is stopping; retry"
            ))
        })
    }

    /// Workload `id`, and the revision its record was written at.
    ///
    /// # Errors
    ///
    /// [`ApiError::NotFound`] if there is no such workload.
    pub fn get(
        &self,
        caller: &Caller,
        id: &WorkloadId,
    ) -> Result<(WorkloadRecord, Revision), ApiError> {
        caller.authorize(Operation::GetWorkload, None)?;
        existing_record(&self.state, caller, id)
    }

    /// The view of a record the service returned, with the engine's
    /// latest decision about it read in.
    #[must_use]
    pub fn view_of(&self, record: &WorkloadRecord, revision: Revision) -> WorkloadView {
        let latest = self.state.engine.explain(record.spec.id());
        WorkloadView::of(record, revision, latest.as_ref())
    }

    /// One page of the workloads `filters` select, in ID order.
    ///
    /// # Errors
    ///
    /// As [`Pager::read_page`](crate::pagination::Pager::read_page).
    pub fn list(
        &self,
        caller: &Caller,
        filters: &WorkloadFilters,
        page: &PageRequest,
    ) -> Result<Page<(WorkloadRecord, Revision)>, ApiError> {
        caller.authorize(Operation::ListWorkloads, None)?;
        let matcher = WorkloadMatcher {
            filters,
            engine: &self.state.engine,
        };
        pager(&self.state, caller).read_page(
            &*self.state.store,
            KeyKind::Workload,
            &matcher,
            page.page_size,
            page.token.as_deref(),
        )
    }

    /// Asks for the running inference workload `id` to be scaled to
    /// `replicas`, by its next cycle. Returns the revision of the record
    /// the request was accepted against.
    ///
    /// The bounds are those the cycle holds a resize to: from the
    /// workload's `min_replicas`, or one, to its `max_replicas`, or the
    /// replicas it was submitted with.
    ///
    /// # Errors
    ///
    /// * [`ApiError::PermissionDenied`] unless the caller may resize for
    ///   the workload's tenant.
    /// * [`ApiError::NotFound`] if there is no such workload.
    /// * [`ApiError::FailedPrecondition`] if it is not an inference
    ///   workload, or does not run.
    /// * [`ApiError::InvalidArgument`] at `replicas` outside the bounds.
    /// * [`ApiError::Unavailable`] if the engine takes no signal now.
    pub fn resize(
        &self,
        caller: &Caller,
        id: &WorkloadId,
        replicas: u32,
    ) -> Result<Revision, ApiError> {
        caller.authorize_role(Operation::ResizeWorkload)?;
        let (record, revision) = existing_record(&self.state, caller, id)?;
        let spec = &record.spec;
        caller.authorize(Operation::ResizeWorkload, Some(spec.tenant()))?;
        if spec.kind() != WorkloadKind::Inference {
            return Err(ApiError::failed_precondition(format!(
                "workload {id} is a {:?} workload; only inference workloads are resized",
                spec.kind()
            )));
        }
        if !matches!(record.status, WorkloadStatus::Running { .. }) {
            return Err(ApiError::failed_precondition(format!(
                "workload {id} does not run; only a running workload is resized"
            )));
        }
        let submitted: u32 = spec.role_sets().iter().map(|set| set.replicas()).sum();
        let lifecycle = spec.lifecycle();
        let lowest = lifecycle.min_replicas().unwrap_or(1).max(1);
        let highest = lifecycle.max_replicas().unwrap_or(submitted);
        if replicas < lowest || replicas > highest {
            return Err(ApiError::invalid_argument(
                "replicas",
                format!("workload {id} may run {lowest} to {highest} replicas, not {replicas}"),
            ));
        }
        self.signal(Signal::ScaleReplicas {
            workload: id.clone(),
            replicas,
        })?;
        Ok(revision)
    }

    /// What the next cycle would do with `workload`. See the
    /// [module documentation](self#preview).
    ///
    /// # Errors
    ///
    /// * [`ApiError::InvalidArgument`] at `workload` if it cannot be
    ///   planned as specified.
    /// * [`ApiError::Internal`] if the placers cannot be built from the
    ///   policy in force.
    pub async fn preview(
        &self,
        caller: &Caller,
        workload: Workload,
    ) -> Result<PreviewResult, ApiError> {
        caller.authorize(Operation::PreviewPlacement, None)?;
        let view = self.state.view();
        let request_id = caller.request_id.clone();
        tokio::task::spawn_blocking(move || {
            preview_on(view.mirror(), &workload, request_id.as_str())
        })
        .await
        .map_err(|error| ApiError::internal(&error, caller.rid()))?
    }

    /// The latest committed decision about workload `id`; none if the
    /// engine has made none since it started.
    ///
    /// # Errors
    ///
    /// [`ApiError::NotFound`] if there is no such workload.
    pub fn explain(
        &self,
        caller: &Caller,
        id: &WorkloadId,
    ) -> Result<Option<DecisionRecord>, ApiError> {
        caller.authorize(Operation::Explain, None)?;
        if let Some(decision) = self.state.engine.explain(id) {
            return Ok(Some(decision));
        }
        existing_record(&self.state, caller, id)?;
        Ok(None)
    }
}

/// The preview of `workload` on `mirror`. See the
/// [module documentation](self#preview).
///
/// # Errors
///
/// As [`WorkloadService::preview`].
pub fn preview_on(
    mirror: &Mirror,
    workload: &Workload,
    request_id: &str,
) -> Result<PreviewResult, ApiError> {
    let plan = plan_workload(workload)
        .map_err(|error| ApiError::invalid_argument("workload", error.to_string()))?;
    let policy = PolicySet::builtin(mirror.policy.clone());
    let config = policy.config();
    let weights = policy.weights().weights(workload);
    let topology = Arc::clone(&mirror.topology);
    let internal = |error: &dyn std::fmt::Display| ApiError::internal(error, request_id);
    match plan {
        WorkloadPlan::Gang(gang) => {
            let mut placer = Placer::new(
                Arc::clone(&topology),
                config.placement,
                Weights::default(),
                config.budget,
                None,
            )
            .map_err(|error| internal(&error))?;
            placer.set_weights(weights);
            match placer.place_gang(&mirror.snapshot, &gang) {
                PlacementOutcome::Pending(trail) => Ok(PreviewResult::pending(trail)),
                PlacementOutcome::Placed(placement) => {
                    let (scope, score) = summary(&topology, &placement.candidates);
                    // The allocation the cycle would make of it, for its
                    // ranks and spares in the cycle's own order.
                    let id = AllocationId::new("preview").map_err(|error| internal(&error))?;
                    let allocation = placement
                        .into_allocation(id, Attempt::new(0), Epoch::new(0))
                        .map_err(|error| internal(&error))?;
                    Ok(PreviewResult {
                        placeable: true,
                        ranks: allocation.ranks().to_vec(),
                        spares: allocation.spares().to_vec(),
                        score: Some(score),
                        scope,
                        reasons: ReasonTrail::default(),
                    })
                }
            }
        }
        WorkloadPlan::Replicas { request, count, .. } => {
            let mut placer = ReplicaPlacer::new(
                Arc::clone(&topology),
                config.placement,
                Weights::default(),
                config.budget,
                None,
            )
            .map_err(|error| internal(&error))?;
            placer.set_weights(weights);
            let mut candidates = Vec::new();
            for outcome in placer.place_replicas(&mirror.snapshot, &request, count, &[]) {
                match outcome {
                    PlacementOutcome::Placed(placement) => candidates.extend(placement.candidates),
                    // Every replica or none.
                    PlacementOutcome::Pending(trail) => return Ok(PreviewResult::pending(trail)),
                }
            }
            if candidates.is_empty() {
                return Ok(PreviewResult::pending(ReasonTrail::from(vec![
                    Reason::new(ReasonCode::InsufficientCapacity),
                ])));
            }
            let (scope, score) = summary(&topology, &candidates);
            let mut ranks = Vec::new();
            let mut spares = Vec::new();
            for candidate in &candidates {
                let mut slots = candidate.ranks().to_vec();
                slots.sort_by_key(|slot| slot.rank);
                for slot in slots {
                    ranks.push(RankAssignment {
                        rank: u32::try_from(ranks.len()).unwrap_or(u32::MAX),
                        role: slot.role,
                        gpu: slot.gpu,
                        nic: slot.nic,
                    });
                }
                spares.extend_from_slice(candidate.spares());
            }
            spares.sort_unstable();
            Ok(PreviewResult {
                placeable: true,
                ranks,
                spares,
                score: Some(score),
                scope,
                reasons: ReasonTrail::default(),
            })
        }
    }
}

/// What a decision records of a placement: the narrowest domain that
/// holds every candidate, and the candidates' scores added up.
fn summary(topology: &Topology, candidates: &[Candidate]) -> (Option<DomainId>, ScoreBreakdown) {
    let scope = candidates
        .iter()
        .map(Candidate::scope)
        .reduce(|a, b| topology.lca(a, b));
    let mut score = ScoreBreakdown::new();
    for candidate in candidates {
        for (&term, &value) in &candidate.score().terms {
            let total = score.terms.entry(term).or_insert(0);
            *total = total.saturating_add(value);
        }
        score.total = score.total.saturating_add(candidate.score().total);
    }
    (scope, score)
}

impl TryFrom<v1::PreviewPlacementResponse> for PreviewResult {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At the field that does not convert.
    fn try_from(preview: v1::PreviewPlacementResponse) -> ConvertResult<Self> {
        Ok(Self {
            placeable: preview.placeable,
            ranks: list(preview.ranks, "ranks", RankAssignment::try_from)?,
            spares: preview.spares.into_iter().map(GpuId::new).collect(),
            score: preview
                .score
                .map(ScoreBreakdown::try_from)
                .transpose()
                .at("score")?,
            scope: preview.scope_domain_id.map(DomainId::new),
            reasons: match preview.reasons {
                Some(trail) => ReasonTrail::try_from(trail).at("reasons")?,
                None => ReasonTrail::default(),
            },
        })
    }
}
