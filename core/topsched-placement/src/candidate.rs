//! Candidate placements, and the overlay of tentative takes.
//!
//! A [`Candidate`] is one way of placing one role set: a GPU for every
//! rank, plus the NVLink partitions, link bandwidth and spares that go
//! with it. A [`GangPlacement`] holds one candidate per role set of a
//! workload and turns into an [`Allocation`]. A [`PlacementOutcome`] is
//! either that or the reasons there is none.
//!
//! # The overlay
//!
//! A [`ClusterSnapshot`] never changes, but a search has to remember what
//! it has tentatively given away: to earlier role sets of the same gang,
//! or to workloads placed earlier in the same cycle. An [`Overlay`] is
//! that memory, laid over a snapshot:
//!
//! * which GPUs are taken, one bit each;
//! * how many GPUs of each model are taken in every domain, kept up to
//!   date as GPUs are taken by touching the GPU's ancestor at each level
//!   once;
//! * how much extra bandwidth is spoken for on each link.
//!
//! [`Overlay::reset`] empties it in time proportional to what was taken
//! and keeps its memory, so one overlay serves a whole search.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use topsched_index::ClusterSnapshot;
use topsched_model::allocation::{
    Allocation, AllocationState, BandwidthReservation, PartitionClaim, RankAssignment,
};
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, Epoch, GpuId, LinkId, NicId, WorkloadId,
};
use topsched_model::reasons::ReasonTrail;
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::scoring::weights::ScoreTerm;
use crate::{Bits, PlacementError};

/// Where one rank is placed.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RankSlot {
    /// The rank's index within the workload: the request's `rank_offset`
    /// plus the rank's index within the role set.
    pub rank: u32,
    /// The name of the role set the rank belongs to.
    pub role: String,
    /// The GPU the rank runs on.
    pub gpu: GpuId,
    /// The NIC the rank sends through, if it uses the network.
    pub nic: Option<NicId>,
}

impl From<RankSlot> for RankAssignment {
    fn from(slot: RankSlot) -> Self {
        Self {
            rank: slot.rank,
            role: slot.role,
            gpu: slot.gpu,
            nic: slot.nic,
        }
    }
}

/// A candidate's score, term by term. Lower is better.
///
/// `terms` holds each term's own value, before weighting; `total` is the
/// weighted sum. A term whose weight is zero is not computed and has no
/// entry. Built by [`score`](crate::scoring::score).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    /// The value of each term that was computed, unweighted.
    pub terms: BTreeMap<ScoreTerm, u64>,
    /// The sum over the terms of weight × value, stopping at `u64::MAX`.
    pub total: u64,
}

impl ScoreBreakdown {
    /// A score with no terms and a total of zero.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records `value` for `term`, on top of anything already there, and
    /// adds `weight × value` to the total. Everything stops at `u64::MAX`.
    pub fn add(&mut self, term: ScoreTerm, value: u64, weight: u64) {
        let entry = self.terms.entry(term).or_insert(0);
        *entry = entry.saturating_add(value);
        self.total = self.total.saturating_add(weight.saturating_mul(value));
    }

    /// The value recorded for `term`; zero if it was not computed.
    #[must_use]
    pub fn get(&self, term: ScoreTerm) -> u64 {
        self.terms.get(&term).copied().unwrap_or(0)
    }
}

/// One way of placing one role set.
///
/// Built by [`Candidate::new`], which establishes that
///
/// * the ranks are sorted by rank and each sits on a different GPU inside
///   `scope`;
/// * there is exactly one partition per NVLink domain the ranks touch,
///   holding the rank GPUs in that domain, and the partitions are sorted
///   by domain;
/// * bandwidth is sorted by link, one entry per link;
/// * the spares are sorted and are none of the rank GPUs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Candidate {
    role: String,
    scope: DomainId,
    ranks: Vec<RankSlot>,
    partitions: Vec<PartitionClaim>,
    bandwidth: Vec<BandwidthReservation>,
    spares: Vec<GpuId>,
    score: ScoreBreakdown,
}

impl Candidate {
    /// Creates a candidate, deriving its partitions from `topology`.
    ///
    /// `ranks`, `bandwidth` and `spares` may be in any order. Reservations
    /// on the same link are added up.
    ///
    /// # Errors
    ///
    /// * [`PlacementError::InvalidRequest`] if there are no ranks, if a
    ///   slot names another role, if `scope` or a GPU is not in the
    ///   topology, or if a rank's GPU lies outside `scope`.
    /// * [`PlacementError::Model`] holding a
    ///   [`ModelError::DuplicateEntry`] if a rank number repeats or a GPU
    ///   appears twice among the ranks and spares taken together.
    /// * [`PlacementError::Overflow`] if the bandwidth on one link
    ///   overflows `u64`.
    pub fn new(
        topology: &Topology,
        role: impl Into<String>,
        scope: DomainId,
        mut ranks: Vec<RankSlot>,
        bandwidth: Vec<BandwidthReservation>,
        mut spares: Vec<GpuId>,
        score: ScoreBreakdown,
    ) -> Result<Self, PlacementError> {
        let role = role.into();
        let invalid = |what: String| PlacementError::InvalidRequest(what);
        if ranks.is_empty() {
            return Err(invalid(format!(
                "the candidate for role {role} has no ranks"
            )));
        }
        let scope_level = topology
            .domain(scope)
            .ok_or_else(|| invalid(format!("scope domain {scope} is not in the topology")))?
            .level();

        ranks.sort_by_key(|slot| slot.rank);
        if let Some(pair) = ranks.windows(2).find(|w| w[0].rank == w[1].rank) {
            return Err(duplicate("rank", pair[0].rank));
        }

        // (NVLink domain, GPU) of every rank; sorting groups the domains
        // and brings a GPU used twice together.
        let mut placed = Vec::with_capacity(ranks.len());
        for slot in &ranks {
            if slot.role != role {
                return Err(invalid(format!(
                    "rank {} belongs to role {}, not {role}",
                    slot.rank, slot.role
                )));
            }
            let gpu = topology.gpu(slot.gpu).ok_or_else(|| {
                invalid(format!(
                    "GPU {} of rank {} is not in the topology",
                    slot.gpu, slot.rank
                ))
            })?;
            if topology.ancestor(gpu.pcie_switch, scope_level) != Some(scope) {
                return Err(invalid(format!(
                    "GPU {} of rank {} lies outside scope domain {scope}",
                    slot.gpu, slot.rank
                )));
            }
            placed.push((gpu.nvlink_domain, slot.gpu));
        }
        placed.sort_unstable();
        let partitions = placed
            .chunk_by(|a, b| a.0 == b.0)
            .map(|run| PartitionClaim::new(run[0].0, run.iter().map(|&(_, gpu)| gpu).collect()))
            .collect::<Result<Vec<_>, _>>()?;

        spares.sort_unstable();
        if let Some(pair) = spares.windows(2).find(|w| w[0] == w[1]) {
            return Err(duplicate("GpuId", pair[0]));
        }
        for &spare in &spares {
            let Some(gpu) = topology.gpu(spare) else {
                return Err(invalid(format!("spare GPU {spare} is not in the topology")));
            };
            if placed.binary_search(&(gpu.nvlink_domain, spare)).is_ok() {
                return Err(duplicate("GpuId", spare));
            }
        }

        Ok(Self {
            role,
            scope,
            ranks,
            partitions,
            bandwidth: sum_per_link(bandwidth)?,
            spares,
            score,
        })
    }

    /// The role set placed.
    #[must_use]
    pub fn role(&self) -> &str {
        &self.role
    }

    /// The domain the ranks were placed in: every rank's GPU is inside it.
    #[must_use]
    pub fn scope(&self) -> DomainId {
        self.scope
    }

    /// The ranks, sorted by rank. Never empty.
    #[must_use]
    pub fn ranks(&self) -> &[RankSlot] {
        &self.ranks
    }

    /// One partition per NVLink domain the ranks touch, sorted by domain.
    #[must_use]
    pub fn partitions(&self) -> &[PartitionClaim] {
        &self.partitions
    }

    /// The bandwidth to hold, sorted by link, one entry per link.
    #[must_use]
    pub fn bandwidth(&self) -> &[BandwidthReservation] {
        &self.bandwidth
    }

    /// The hot spares, sorted. Disjoint from the rank GPUs.
    #[must_use]
    pub fn spares(&self) -> &[GpuId] {
        &self.spares
    }

    /// The candidate's score.
    #[must_use]
    pub fn score(&self) -> &ScoreBreakdown {
        &self.score
    }

    /// Replaces the candidate's score.
    pub fn set_score(&mut self, score: ScoreBreakdown) {
        self.score = score;
    }
}

fn duplicate(kind: &'static str, value: impl ToString) -> PlacementError {
    PlacementError::Model(ModelError::DuplicateEntry {
        kind,
        value: value.to_string(),
    })
}

/// Adds up the reservations on each link; the result is sorted by link.
fn sum_per_link(
    mut bandwidth: Vec<BandwidthReservation>,
) -> Result<Vec<BandwidthReservation>, PlacementError> {
    bandwidth.sort_unstable_by_key(BandwidthReservation::link);
    let mut summed: Vec<BandwidthReservation> = Vec::with_capacity(bandwidth.len());
    for reservation in bandwidth {
        match summed.last_mut() {
            Some(last) if last.link() == reservation.link() => {
                let mbps = last
                    .mbps()
                    .checked_add(reservation.mbps())
                    .ok_or(PlacementError::Overflow("bandwidth on one link"))?;
                *last = BandwidthReservation::new(last.link(), mbps)?;
            }
            _ => summed.push(reservation),
        }
    }
    Ok(summed)
}

/// A placement of every role set of one workload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GangPlacement {
    /// The workload placed.
    pub workload: WorkloadId,
    /// One candidate per role set, in any order.
    pub candidates: Vec<Candidate>,
}

impl GangPlacement {
    /// Turns the placement into a Committed allocation with no network
    /// isolation claim.
    ///
    /// The candidates are merged in role order: their ranks are joined,
    /// partitions in the same NVLink domain become one, bandwidth on the
    /// same link is added up and the spares are concatenated. The result
    /// goes through [`Allocation::new`], which checks it as a whole.
    ///
    /// # Errors
    ///
    /// * [`PlacementError::InvalidRequest`] if there are no candidates or
    ///   two are for the same role.
    /// * [`PlacementError::Overflow`] if the bandwidth on one link
    ///   overflows `u64`.
    /// * [`PlacementError::Model`] with whatever [`Allocation::new`]
    ///   refused: ranks that are not exactly `0..n`, or a GPU used twice
    ///   across the candidates.
    pub fn into_allocation(
        self,
        id: AllocationId,
        attempt: Attempt,
        epoch: Epoch,
    ) -> Result<Allocation, PlacementError> {
        let Self {
            workload,
            mut candidates,
        } = self;
        if candidates.is_empty() {
            return Err(PlacementError::InvalidRequest(format!(
                "the placement of workload {workload} has no candidates"
            )));
        }
        candidates.sort_by(|a, b| a.role.cmp(&b.role));
        if let Some(pair) = candidates.windows(2).find(|w| w[0].role == w[1].role) {
            return Err(PlacementError::InvalidRequest(format!(
                "the placement of workload {workload} has two candidates for role {}",
                pair[0].role
            )));
        }

        let mut ranks = Vec::with_capacity(candidates.iter().map(|c| c.ranks.len()).sum());
        let mut partitions = Vec::new();
        let mut bandwidth = Vec::new();
        let mut spares = Vec::new();
        for candidate in candidates {
            ranks.extend(candidate.ranks.into_iter().map(RankAssignment::from));
            partitions.extend(candidate.partitions);
            bandwidth.extend(candidate.bandwidth);
            spares.extend(candidate.spares);
        }

        // Partitions sort by domain first, so claims on one NVLink domain
        // end up next to each other.
        partitions.sort_unstable();
        let partitions = partitions
            .chunk_by(|a, b| a.nvlink_domain() == b.nvlink_domain())
            .map(|run| match run {
                [only] => Ok(only.clone()),
                _ => PartitionClaim::new(
                    run[0].nvlink_domain(),
                    run.iter().flat_map(|claim| claim.gpus()).copied().collect(),
                ),
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Allocation::new(
            id,
            workload,
            attempt,
            epoch,
            ranks,
            partitions,
            None,
            sum_per_link(bandwidth)?,
            spares,
            AllocationState::Committed,
        )?)
    }
}

/// What placing a workload came to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlacementOutcome {
    /// Every role set was placed.
    Placed(GangPlacement),
    /// Nothing was placed, and why. Not an error: the workload waits.
    Pending(ReasonTrail),
}

impl PlacementOutcome {
    /// Whether the workload was placed.
    #[must_use]
    pub fn is_placed(&self) -> bool {
        matches!(self, Self::Placed(_))
    }
}

/// GPUs and bandwidth tentatively given away on top of a snapshot.
///
/// See the [module documentation](self#the-overlay). An overlay belongs
/// to the topology it was made for.
#[derive(Clone, Debug)]
pub struct Overlay {
    /// Every distinct GPU model in the topology, sorted: the same table,
    /// with the same indices, as the capacity index keeps.
    models: Vec<GpuModel>,
    domain_count: usize,
    /// Per GPU: whether it is taken.
    taken: Bits,
    /// The taken GPUs, in the order they were taken.
    taken_gpus: Vec<GpuId>,
    /// Per domain and model, at `domain × models.len() + model`: GPUs
    /// taken in the domain's subtree.
    counts: Vec<u32>,
    /// The cells of `counts` that are not zero.
    touched_cells: Vec<u32>,
    /// Per link: extra Mbps spoken for.
    extra: Vec<u64>,
    /// The links whose `extra` is not zero.
    touched_links: Vec<u32>,
}

impl Overlay {
    /// An overlay for `topology` with nothing taken.
    ///
    /// # Panics
    ///
    /// Panics if the topology has more than 256 GPU models, which the
    /// capacity index cannot hold either.
    #[must_use]
    pub fn new(topology: &Topology) -> Self {
        let mut models: Vec<GpuModel> = topology
            .gpus()
            .map(|gpu| gpu.spec.model().clone())
            .collect();
        models.sort_unstable();
        models.dedup();
        assert!(
            models.len() <= usize::from(u8::MAX) + 1,
            "a topology may have at most 256 GPU models"
        );
        let domain_count = topology.domain_count();
        Self {
            taken: Bits::new(topology.gpu_count(), false),
            taken_gpus: Vec::new(),
            counts: vec![0; domain_count * models.len()],
            touched_cells: Vec::new(),
            extra: vec![0; topology.link_count()],
            touched_links: Vec::new(),
            models,
            domain_count,
        }
    }

    /// The models of the topology's GPUs, sorted. A model's position is
    /// its index, and equals
    /// [`CapacityIndex::model_index`](topsched_index::CapacityIndex::model_index).
    #[must_use]
    pub fn models(&self) -> &[GpuModel] {
        &self.models
    }

    /// The index of `model`, if the topology has a GPU of that model.
    #[must_use]
    pub fn model_index(&self, model: &GpuModel) -> Option<u8> {
        // `new` keeps the table within `u8`.
        self.models.binary_search(model).ok().map(|i| i as u8)
    }

    /// Takes `gpu`, a GPU of the model at `model_idx`. Returns whether it
    /// was newly taken: taking a taken GPU changes nothing.
    ///
    /// Touches the GPU's ancestor at each topology level once.
    ///
    /// # Panics
    ///
    /// Panics if `topology` is not the overlay's, if `gpu` is not from it,
    /// or if `model_idx` is not an index into [`models`](Self::models).
    #[track_caller]
    pub fn take(&mut self, topology: &Topology, gpu: GpuId, model_idx: u8) -> bool {
        assert!(
            topology.gpu_count() == self.taken.len()
                && topology.domain_count() == self.domain_count,
            "the overlay was made for a different topology"
        );
        let model = usize::from(model_idx);
        assert!(
            model < self.models.len(),
            "model index {model_idx} is out of range"
        );
        if self.taken.get(gpu.get()) {
            return false;
        }
        self.taken.set(gpu.get());
        self.taken_gpus.push(gpu);
        for level in TopologyLevel::ALL {
            let Some(domain) = topology.gpu_ancestor(gpu, level) else {
                continue;
            };
            let cell = domain.get() as usize * self.models.len() + model;
            if self.counts[cell] == 0 {
                // Cell indices fit `u32`: at most 2^32 domains x 256 models
                // would not, but such a topology cannot be built.
                self.touched_cells.push(cell as u32);
            }
            self.counts[cell] += 1;
        }
        true
    }

    /// Whether `gpu` is taken. O(1).
    ///
    /// # Panics
    ///
    /// Panics if `gpu` is not from the overlay's topology.
    #[must_use]
    #[track_caller]
    pub fn is_taken(&self, gpu: GpuId) -> bool {
        self.taken.get(gpu.get())
    }

    /// The taken GPUs, in the order they were taken.
    #[must_use]
    pub fn taken(&self) -> &[GpuId] {
        &self.taken_gpus
    }

    /// GPUs of `model` taken in `domain`'s subtree. Zero for a model the
    /// topology does not have.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the overlay's topology.
    #[must_use]
    #[track_caller]
    pub fn taken_in(&self, domain: DomainId, model: &GpuModel) -> u32 {
        match self.model_index(model) {
            Some(index) => self.taken_in_idx(domain, index),
            None => {
                self.check_domain(domain);
                0
            }
        }
    }

    /// As [`taken_in`](Self::taken_in), for the model at `model_idx`.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the overlay's topology or
    /// `model_idx` is not an index into [`models`](Self::models).
    #[must_use]
    #[track_caller]
    pub fn taken_in_idx(&self, domain: DomainId, model_idx: u8) -> u32 {
        self.check_domain(domain);
        let model = usize::from(model_idx);
        assert!(
            model < self.models.len(),
            "model index {model_idx} is out of range"
        );
        self.counts[domain.get() as usize * self.models.len() + model]
    }

    /// Speaks for more bandwidth: each reservation's Mbps is added to its
    /// link, stopping at `u64::MAX`.
    ///
    /// # Panics
    ///
    /// Panics if a link is not from the overlay's topology; nothing is
    /// added in that case.
    #[track_caller]
    pub fn add_bandwidth(&mut self, reservations: &[BandwidthReservation]) {
        for reservation in reservations {
            self.check_link(reservation.link());
        }
        for reservation in reservations {
            let link = reservation.link().get();
            let extra = &mut self.extra[link as usize];
            if *extra == 0 {
                self.touched_links.push(link);
            }
            *extra = extra.saturating_add(reservation.mbps());
        }
    }

    /// The extra Mbps spoken for on `link`.
    ///
    /// # Panics
    ///
    /// Panics if `link` is not from the overlay's topology.
    #[must_use]
    #[track_caller]
    pub fn extra_mbps(&self, link: LinkId) -> u64 {
        self.check_link(link);
        self.extra[link.get() as usize]
    }

    /// The free GPUs of `model` in `domain` that `workload` may still
    /// take: the snapshot's
    /// [`available_for`](ClusterSnapshot::available_for), less what the
    /// overlay has taken there, stopping at zero.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the overlay's topology.
    #[must_use]
    #[track_caller]
    pub fn effective_free(
        &self,
        snapshot: &ClusterSnapshot,
        domain: DomainId,
        model: &GpuModel,
        workload: &WorkloadId,
    ) -> u32 {
        snapshot
            .available_for(domain, model, workload)
            .saturating_sub(self.taken_in(domain, model))
    }

    /// Empties the overlay, keeping its memory for reuse. Takes time
    /// proportional to what was taken, not to the size of the cluster.
    pub fn reset(&mut self) {
        for gpu in self.taken_gpus.drain(..) {
            self.taken.clear(gpu.get());
        }
        for cell in self.touched_cells.drain(..) {
            self.counts[cell as usize] = 0;
        }
        for link in self.touched_links.drain(..) {
            self.extra[link as usize] = 0;
        }
    }

    #[track_caller]
    fn check_domain(&self, domain: DomainId) {
        assert!(
            (domain.get() as usize) < self.domain_count,
            "ID {domain} does not belong to this topology"
        );
    }

    #[track_caller]
    fn check_link(&self, link: LinkId) {
        assert!(
            (link.get() as usize) < self.extra.len(),
            "ID {link} does not belong to this topology"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hold(link: u32, mbps: u64) -> BandwidthReservation {
        BandwidthReservation::new(LinkId::new(link), mbps).unwrap()
    }

    #[test]
    fn score_terms_add_up() {
        let mut score = ScoreBreakdown::new();
        assert_eq!(score, ScoreBreakdown::default());
        score.add(ScoreTerm::Hops, 40, 100);
        score.add(ScoreTerm::HealthRisk, 2, 50);
        score.add(ScoreTerm::Hops, 1, 100);
        assert_eq!(score.get(ScoreTerm::Hops), 41);
        assert_eq!(score.terms[&ScoreTerm::HealthRisk], 2);
        assert_eq!(score.get(ScoreTerm::Perf), 0);
        // 41 × 100 + 2 × 50.
        assert_eq!(score.total, 4_200);
        // A weight of zero records the value and adds nothing.
        score.add(ScoreTerm::Spread, 9, 0);
        assert_eq!((score.get(ScoreTerm::Spread), score.total), (9, 4_200));
        score.add(ScoreTerm::Perf, u64::MAX, u64::MAX);
        assert_eq!(score.total, u64::MAX);
        score.add(ScoreTerm::Perf, 1, 1);
        assert_eq!(score.get(ScoreTerm::Perf), u64::MAX);
    }

    #[test]
    fn bandwidth_is_summed_per_link() {
        let summed = sum_per_link(vec![hold(4, 10), hold(1, 5), hold(4, 7)]).unwrap();
        assert_eq!(summed, [hold(1, 5), hold(4, 17)]);
        assert_eq!(sum_per_link(Vec::new()).unwrap(), []);
        assert_eq!(
            sum_per_link(vec![hold(2, u64::MAX), hold(2, 1)]),
            Err(PlacementError::Overflow("bandwidth on one link"))
        );
    }
}
