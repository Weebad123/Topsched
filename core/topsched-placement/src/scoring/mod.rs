//! Scoring candidate placements.
//!
//! [`score`] gives a mapped candidate a [`ScoreBreakdown`]: the value of
//! each [`ScoreTerm`] and their weighted sum. Every term is a cost, so a
//! lower total is a better candidate. [`better`] orders two candidates by
//! it.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`weights`] | [`ScoreTerm`] and [`Weights`]. |
//! | [`terms`] | One function per term, with its definition and unit. |
//!
//! ```text
//! total = Σ over terms of weight × value, stopping at u64::MAX
//! ```
//!
//! A term whose weight is zero is not computed and has no entry in the
//! breakdown.

use std::cmp::Ordering;

use topsched_index::ClusterSnapshot;
use topsched_model::ids::GpuId;
use topsched_model::shape::ParallelismShape;
use topsched_perfmodel::estimate::Estimator;
use topsched_perfmodel::PerfContext;

use crate::candidate::{Candidate, Overlay, RankSlot, ScoreBreakdown};
use crate::request::PlacementRequest;
use crate::shape_planner::PlacementPlan;

pub mod terms;
pub mod weights;

use weights::{ScoreTerm, Weights};

/// The parts of a candidate that its score depends on, before the
/// candidate itself is built.
#[derive(Clone, Copy, Debug)]
pub struct CandidateParts<'a> {
    /// The role set's slots in rank order: `ranks[i]` is local rank `i`.
    pub ranks: &'a [RankSlot],
    /// The hot spares chosen beside them.
    pub spares: &'a [GpuId],
}

/// Scores a mapped candidate. See the [module documentation](self) and
/// [`terms`] for what each term measures.
///
/// * `ctx` is the performance context of the snapshot's topology.
/// * `overlay` holds what was taken before this candidate. The
///   candidate's own GPUs must not be in it yet.
/// * `existing_replicas` holds the GPUs of each replica of the same
///   workload that is already placed; it matters to the Spread term only.
/// * The Perf term is computed only if its weight is above zero and an
///   `estimator` is supplied. Without one it is left out, whatever its
///   weight.
///
/// Neither the snapshot nor the overlay is changed.
///
/// # Panics
///
/// Panics if a GPU or NIC of the candidate is not from the snapshot's
/// topology, or if the overlay was made for a different topology.
#[allow(clippy::too_many_arguments)]
#[must_use]
#[track_caller]
pub fn score(
    ctx: &PerfContext,
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    req: &PlacementRequest,
    candidate_parts: &CandidateParts<'_>,
    weights: &Weights,
    existing_replicas: &[Vec<GpuId>],
    mut estimator: Option<&mut Estimator<'_>>,
) -> ScoreBreakdown {
    let topology = snapshot.topology();
    let CandidateParts { ranks, spares } = *candidate_parts;
    let mut breakdown = ScoreBreakdown::new();
    for term in ScoreTerm::ALL {
        let weight = weights.get(term);
        if weight == 0 {
            continue;
        }
        let value = match term {
            ScoreTerm::Hops => terms::hops(ctx, shape, &req.comm, ranks),
            ScoreTerm::OversubCrossings => {
                terms::oversub_crossings(topology, plan, shape, &req.comm, ranks)
            }
            ScoreTerm::Fragmentation => terms::fragmentation(snapshot, overlay, ranks, spares),
            ScoreTerm::HealthRisk => terms::health_risk(snapshot, ranks, spares),
            ScoreTerm::RailMisalignment => terms::rail_misalignment(topology, plan, shape, ranks),
            ScoreTerm::Spread => terms::spread(topology, req, ranks, existing_replicas),
            ScoreTerm::Perf => match estimator.as_deref_mut() {
                Some(estimator) => terms::perf(estimator, shape, &req.comm, ranks),
                None => continue,
            },
        };
        breakdown.add(term, value, weight);
    }
    breakdown
}

/// Orders two candidates, the better one first: [`Ordering::Less`] means
/// `a` is the better.
///
/// The lower total wins. Equal totals are separated so that the order is
/// total and the same on every run: by the GPUs of the ranks, compared
/// rank by rank with the lower ID first, then by the spares, the role and
/// the scope. Only candidates that are equal in all of these compare
/// equal.
#[must_use]
pub fn better(a: &Candidate, b: &Candidate) -> Ordering {
    fn gpus(candidate: &Candidate) -> impl Iterator<Item = GpuId> + '_ {
        candidate.ranks().iter().map(|slot| slot.gpu)
    }
    a.score()
        .total
        .cmp(&b.score().total)
        .then_with(|| gpus(a).cmp(gpus(b)))
        .then_with(|| a.spares().cmp(b.spares()))
        .then_with(|| a.role().cmp(b.role()))
        .then_with(|| a.scope().cmp(&b.scope()))
}
