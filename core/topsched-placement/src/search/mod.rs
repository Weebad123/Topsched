//! The placement search.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`budget`] | [`Budget`] and [`Meter`]: how much work a search may do. |
//! | [`beam`] | [`Beam`](beam::Beam): the best few of the items pushed into it. |
//! | [`descent`] | [`search_role`]: the search for one role set. |
//!
//! [`Placer`] runs the search for a whole gang.
//!
//! # Placing a gang
//!
//! [`Placer::place_gang`] places the role sets of a [`GangRequest`] one
//! after another, in role order. For each it compiles the filters, plans
//! the shape and runs [`search_role`]; the GPUs, spares and bandwidth of
//! the candidate found are then taken in the placer's [`Overlay`], so that
//! the next role set is placed around them. If a role set cannot be
//! placed the gang is not placed: the outcome is
//! [`PlacementOutcome::Pending`] with that role set's trail.
//!
//! One [`Meter`] of [`Budget::max_expansions`] serves the whole gang.
//!
//! Nothing outlives a call. The snapshot is never changed, and the
//! overlay is the placer's own and is emptied before the call returns, so
//! placing a gang twice on the same snapshot gives the same outcome
//! twice. Committing a placement is the caller's business.

use std::sync::Arc;

use topsched_index::ClusterSnapshot;
use topsched_model::constraints::GpuSelector;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DomainId, ReservationId, WorkloadId};
use topsched_model::reasons::{Reason, ReasonTrail};
use topsched_model::reservation::ReservationState;
use topsched_model::topology::TopologyLevel;
use topsched_perfmodel::estimate::Estimator;
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_topology::Topology;

use crate::candidate::{Candidate, GangPlacement, Overlay, PlacementOutcome, RankSlot};
use crate::filters::{gpu_acceptable, FilterSet};
use crate::request::{GangRequest, PlacementRequest};
use crate::scoring::weights::Weights;
use crate::{malformed, shape_planner, PlacementConfig, PlacementError};

pub mod beam;
pub mod budget;
pub mod descent;

use budget::{Budget, Meter};
use descent::{search_role, DescentScratch};

/// The GPU models `request` accepts that `topology` has, each with its
/// index in the overlay's model table, in index order.
///
/// A [`GpuSelector::Model`] or [`GpuSelector::AnyOf`] is answered from the
/// model table; a [`GpuSelector::MinMemory`] takes a pass over the GPUs.
pub(crate) fn acceptable_models(
    topology: &Topology,
    overlay: &Overlay,
    request: &PlacementRequest,
    out: &mut Vec<(GpuModel, u8)>,
) {
    out.clear();
    let indexed = |model: &GpuModel| {
        overlay
            .model_index(model)
            .map(|index| (model.clone(), index))
    };
    match &request.gpu {
        GpuSelector::Model(model) => out.extend(indexed(model)),
        // A set iterates in model order, which is index order.
        GpuSelector::AnyOf(models) => out.extend(models.iter().filter_map(indexed)),
        GpuSelector::MinMemory { .. } => {
            let mut accepted = [false; 256];
            for gpu in topology.gpus() {
                if gpu_acceptable(&request.gpu, &request.slice, &gpu.spec) {
                    if let Some(index) = overlay.model_index(gpu.spec.model()) {
                        accepted[usize::from(index)] = true;
                    }
                }
            }
            out.extend(
                (0u8..=u8::MAX)
                    .zip(overlay.models())
                    .filter(|&(index, _)| accepted[usize::from(index)])
                    .map(|(index, model)| (model.clone(), index)),
            );
        }
    }
}

/// Collects into `out` the claims that do not count against `workload`:
/// those of its own Active reservations, which hold capacity for it,
/// and those of the Active reservations in `ignored`, which it was told
/// to disregard.
pub(crate) fn own_claims(
    snapshot: &ClusterSnapshot,
    workload: &WorkloadId,
    ignored: &[ReservationId],
    out: &mut Vec<(DomainId, u32)>,
) {
    out.clear();
    out.extend(
        snapshot
            .reservations()
            .values()
            .filter(|held| held.state() == ReservationState::Active)
            .filter(|held| held.workload() == workload || ignored.contains(held.id()))
            .flat_map(|held| held.claims())
            .map(|claim| (claim.domain(), claim.gpus())),
    );
}

/// GPUs that Active reservations of other workloads claim in `domain`
/// and below it, of the `models` a request accepts.
///
/// The capacity index counts a claim for every model that may meet it,
/// so the claims on a domain are the largest count on any one accepted
/// model, less the claims in `own`, which are the asking workload's.
/// O(1) where nothing is claimed.
///
/// # Panics
///
/// Panics if `domain` is not from the snapshot's topology.
#[track_caller]
pub(crate) fn claimed_by_others(
    snapshot: &ClusterSnapshot,
    models: &[(GpuModel, u8)],
    own: &[(DomainId, u32)],
    domain: DomainId,
) -> u32 {
    let capacity = snapshot.capacity();
    let claimed = models
        .iter()
        .map(|(model, _)| capacity.reserved_claims(domain, model))
        .max()
        .unwrap_or(0);
    if claimed == 0 || own.is_empty() {
        return claimed;
    }
    let topology = snapshot.topology();
    let level = topology
        .domain(domain)
        .map_or(TopologyLevel::Site, |found| found.level());
    let ours = own
        .iter()
        .filter(|&&(held, _)| topology.ancestor(held, level) == Some(domain))
        .fold(0u32, |sum, &(_, gpus)| sum.saturating_add(gpus));
    claimed.saturating_sub(ours)
}

/// The narrowest domain that holds the GPU of every slot: the scope a
/// candidate reports. The root if there are no slots.
///
/// # Panics
///
/// Panics if a slot names a GPU that is not from `topology`.
#[track_caller]
pub(crate) fn narrowest_scope(topology: &Topology, slots: &[RankSlot]) -> DomainId {
    let home = |slot: &RankSlot| match topology.gpu(slot.gpu) {
        Some(device) => device.pcie_switch,
        None => panic!("ID {} does not belong to this topology", slot.gpu),
    };
    let mut slots = slots.iter();
    let Some(first) = slots.next() else {
        return topology.root();
    };
    slots.fold(home(first), |scope, slot| topology.lca(scope, home(slot)))
}

/// Takes the GPUs, spares and bandwidth of `candidate` in `overlay`.
///
/// # Panics
///
/// Panics if the candidate or the overlay is not of `topology`.
#[track_caller]
pub(crate) fn take_candidate(overlay: &mut Overlay, topology: &Topology, candidate: &Candidate) {
    let gpus = candidate
        .ranks()
        .iter()
        .map(|slot| slot.gpu)
        .chain(candidate.spares().iter().copied());
    for gpu in gpus {
        let model = topology
            .gpu(gpu)
            .and_then(|device| overlay.model_index(device.spec.model()));
        match model {
            Some(model) => overlay.take(topology, gpu, model),
            None => panic!("ID {gpu} does not belong to this topology"),
        };
    }
    overlay.add_bandwidth(candidate.bandwidth());
}

/// Whether `snapshot` describes `topology`, as far as can be told
/// cheaply: the same object, or one with the same number of everything.
pub(crate) fn same_topology(topology: &Arc<Topology>, snapshot: &ClusterSnapshot) -> bool {
    let other = snapshot.topology();
    Arc::ptr_eq(topology, other)
        || (topology.gpu_count() == other.gpu_count()
            && topology.domain_count() == other.domain_count()
            && topology.link_count() == other.link_count()
            && topology.nic_count() == other.nic_count())
}

/// The performance context a placer scores with: the one supplied, or
/// one with default parameters.
pub(crate) fn perf_context(
    topology: &Arc<Topology>,
    perf: Option<PerfContext>,
) -> Result<PerfContext, PlacementError> {
    match perf {
        Some(ctx) => {
            let described = ctx.topology();
            if !Arc::ptr_eq(described, topology) && described.gpu_count() != topology.gpu_count() {
                return Err(PlacementError::InvalidRequest(
                    "the performance context describes a different topology".to_owned(),
                ));
            }
            Ok(ctx)
        }
        None => PerfContext::from_arc(Arc::clone(topology), PerfParams::default())
            .map_err(|error| PlacementError::InvalidRequest(error.to_string())),
    }
}

/// A trail holding one reason.
pub(crate) fn trail_of(reason: Reason) -> ReasonTrail {
    ReasonTrail::from(vec![reason])
}

/// Places gangs: every role set of a workload, or none.
///
/// See the [module documentation](self#placing-a-gang). A placer belongs
/// to one topology and keeps its overlay and buffers between calls, so
/// one placer should serve a whole scheduling cycle and the cycles after
/// it.
#[derive(Clone, Debug)]
pub struct Placer {
    topology: Arc<Topology>,
    config: PlacementConfig,
    weights: Weights,
    budget: Budget,
    ctx: PerfContext,
    /// Whether a performance context was supplied, and with it the right
    /// to score by estimated step time.
    estimates: bool,
    overlay: Overlay,
    scratch: DescentScratch,
    /// Expansions the last call spent.
    spent: u64,
}

impl Placer {
    /// A placer for `topology`.
    ///
    /// `perf` is the calibrated performance context of the topology, if
    /// there is one. With it, and a Perf weight above zero, candidates are
    /// scored by their estimated step time as well. Without it the Perf
    /// term is left out whatever its weight, and the hop counts the Hops
    /// term needs are read from a context built here with default
    /// parameters, which takes time proportional to the size of the
    /// topology.
    ///
    /// # Errors
    ///
    /// Returns [`PlacementError::InvalidRequest`] if `config` fails
    /// [`PlacementConfig::validate`] or `perf` describes another topology.
    pub fn new(
        topology: Arc<Topology>,
        config: PlacementConfig,
        weights: Weights,
        budget: Budget,
        perf: Option<PerfContext>,
    ) -> Result<Self, PlacementError> {
        config.validate()?;
        let estimates = perf.is_some();
        let ctx = perf_context(&topology, perf)?;
        Ok(Self {
            overlay: Overlay::new(&topology),
            topology,
            config,
            weights,
            budget,
            ctx,
            estimates,
            scratch: DescentScratch::new(),
            spent: 0,
        })
    }

    /// The topology gangs are placed on.
    #[must_use]
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topology
    }

    /// The placer's settings.
    #[must_use]
    pub fn config(&self) -> &PlacementConfig {
        &self.config
    }

    /// The weights candidates are scored with, before a request's bias is
    /// applied.
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// The limits of one search.
    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// The performance context candidates are scored against.
    #[must_use]
    pub fn perf_context(&self) -> &PerfContext {
        &self.ctx
    }

    /// Sets the weights candidates are scored with from now on, before
    /// a request's bias is applied.
    pub fn set_weights(&mut self, weights: Weights) {
        self.weights = weights;
    }

    /// Sets the reservations that placements disregard from now on:
    /// capacity they hold for other workloads may be taken. The
    /// reservations of the workload being placed never count against
    /// it, listed or not. An empty list, the default, disregards none.
    ///
    /// This is how a workload is let onto reserved capacity that it
    /// will have left in time: backfill.
    pub fn set_ignored_reservations(&mut self, reservations: &[ReservationId]) {
        self.scratch.set_ignored_reservations(reservations);
    }

    /// The expansions the last [`place_gang`](Self::place_gang) or
    /// [`preview`](Self::preview) spent of its
    /// [`max_expansions`](Budget::max_expansions).
    #[must_use]
    pub fn expansions(&self) -> u64 {
        self.spent
    }

    /// Places every role set of `gang` on `snapshot`, or none.
    ///
    /// See the [module documentation](self#placing-a-gang). Each role set
    /// is scored with the placer's weights adjusted for its
    /// [bias](Weights::with_bias). The call leaves nothing behind: the
    /// snapshot is not changed and the placer's overlay is empty again
    /// when it returns.
    ///
    /// The outcome is [`PlacementOutcome::Pending`] with
    ///
    /// * the trail of [`search_role`] for the first role set that could
    ///   not be placed;
    /// * the code of [`shape_planner::plan`] if a role set can never be
    ///   placed on this topology;
    /// * a reason whose detail starts `malformed input` if the snapshot is
    ///   of another topology or a request's constraints cannot be
    ///   compiled.
    pub fn place_gang(
        &mut self,
        snapshot: &ClusterSnapshot,
        gang: &GangRequest,
    ) -> PlacementOutcome {
        self.overlay.reset();
        let mut meter = Meter::for_search(&self.budget);
        let placed = self.place_roles(snapshot, gang, &mut meter);
        self.spent = meter.spent();
        // Whatever was taken was taken to place the later role sets.
        self.overlay.reset();
        match placed {
            Ok(candidates) => PlacementOutcome::Placed(GangPlacement {
                workload: gang.workload().clone(),
                candidates,
            }),
            Err(trail) => PlacementOutcome::Pending(trail),
        }
    }

    /// What [`place_gang`](Self::place_gang) would answer. The two are the
    /// same: neither changes anything.
    pub fn preview(&mut self, snapshot: &ClusterSnapshot, gang: &GangRequest) -> PlacementOutcome {
        self.place_gang(snapshot, gang)
    }

    fn place_roles(
        &mut self,
        snapshot: &ClusterSnapshot,
        gang: &GangRequest,
        meter: &mut Meter,
    ) -> Result<Vec<Candidate>, ReasonTrail> {
        if !same_topology(&self.topology, snapshot) {
            return Err(trail_of(malformed(
                "the snapshot is of a different topology than the placer",
            )));
        }
        let topology: &Topology = snapshot.topology();
        let Self {
            config,
            weights,
            budget,
            ctx,
            estimates,
            overlay,
            scratch,
            ..
        } = self;
        let mut estimator = (*estimates && weights.perf > 0).then(|| Estimator::new(ctx));
        let mut candidates = Vec::with_capacity(gang.requests().len());
        for request in gang.requests() {
            let in_role = |reason: Reason| {
                let detail = match reason.detail.as_str() {
                    "" => format!("role {}", request.role),
                    detail => format!("role {}: {detail}", request.role),
                };
                trail_of(reason.with_detail(detail))
            };
            let filters = FilterSet::compile(topology, request, config)
                .map_err(|error| in_role(malformed(error.to_string())))?;
            let plan = shape_planner::plan(topology, request, config)
                .map_err(|code| in_role(Reason::new(code)))?;
            let role_weights = weights.with_bias(request.preferences.bias);
            let candidate = search_role(
                snapshot,
                overlay,
                &filters,
                &plan,
                request,
                config,
                &role_weights,
                budget,
                meter,
                ctx,
                estimator.as_mut(),
                scratch,
            )?;
            take_candidate(overlay, topology, &candidate);
            candidates.push(candidate);
        }
        Ok(candidates)
    }
}
