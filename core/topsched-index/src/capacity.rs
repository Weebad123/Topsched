//! GPU occupancy and per-domain capacity counters.
//!
//! A [`CapacityIndex`] records which allocation holds each GPU and keeps,
//! for every domain, counters the placement search reads instead of
//! walking GPUs.
//!
//! # What is counted
//!
//! Per domain and per GPU model, over the GPUs in the domain's subtree:
//!
//! * `total` — all of them.
//! * `excluded` — those whose effective placeability is Excluded, held or
//!   not.
//! * `free` — those no allocation holds and that are not Excluded. Avoid
//!   GPUs are free: they are usable, just not preferred.
//! * `free_avoid` — the free ones that are Avoid. `free - free_avoid` is
//!   the number of free GPUs that are fully Placeable.
//! * `reserved` — GPUs claimed by reservations at the domain or below it.
//!
//! Per domain, across all models:
//!
//! * `max_free_in_nvlink_domain` — the largest `free` of any
//!   NvlinkDomain-level domain in the subtree, the domain itself included.
//!   Zero for a domain narrower than an NVLink domain.
//! * `fully_free_nodes` and `fully_free_nvlink_domains` — how many
//!   Node-level and NvlinkDomain-level domains in the subtree, the domain
//!   itself included, have at least one GPU and have every GPU free.
//!
//! # Cost
//!
//! Every query is O(1), apart from a binary search over the handful of
//! models. Changing one GPU touches its ancestor at each of the eight
//! topology levels once, through [`Topology::gpu_ancestor`], and does a
//! constant amount of work per level. The maximum over NVLink domains is
//! kept exact without scanning by a small histogram per domain: how many
//! NVLink domains below it have each free count.

use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::health::Placeability;
use topsched_model::ids::{AllocationId, DomainId, GpuId};
use topsched_model::reservation::DomainClaim;
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::health_view::{Changed, HealthView};
use crate::{at, IndexError};

/// The number of topology levels.
const LEVELS: usize = TopologyLevel::ALL.len();

/// The most GPU models one index can tell apart.
const MAX_MODELS: usize = u8::MAX as usize + 1;

/// Marks a domain that has no histogram.
const NO_HISTOGRAM: u32 = u32::MAX;

const NVLINK: usize = TopologyLevel::NvlinkDomain as usize;
const NODE: usize = TopologyLevel::Node as usize;

/// Who holds a GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Occupancy {
    /// Nobody.
    #[default]
    Free,
    /// The allocation runs a rank on it.
    Rank(AllocationId),
    /// The allocation keeps it as a hot spare.
    Spare(AllocationId),
}

impl Occupancy {
    /// Whether nobody holds the GPU.
    #[must_use]
    pub fn is_free(&self) -> bool {
        matches!(self, Self::Free)
    }

    /// The allocation holding the GPU, if any.
    #[must_use]
    pub fn holder(&self) -> Option<&AllocationId> {
        match self {
            Self::Free => None,
            Self::Rank(id) | Self::Spare(id) => Some(id),
        }
    }
}

/// The counters of one domain for one GPU model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    free: u32,
    free_avoid: u32,
    excluded: u32,
    total: u32,
    reserved: u32,
}

/// What one GPU adds to the counters of the domains holding it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Share {
    free: bool,
    free_avoid: bool,
    excluded: bool,
}

impl Share {
    fn of(unheld: bool, placeability: Placeability) -> Self {
        Self {
            free: unheld && placeability != Placeability::Excluded,
            free_avoid: unheld && placeability == Placeability::Avoid,
            excluded: placeability == Placeability::Excluded,
        }
    }
}

/// Moves `counter` by one when a flag went from `old` to `new`.
fn step(counter: &mut u32, old: bool, new: bool) {
    match (old, new) {
        (false, true) => *counter += 1,
        (true, false) => *counter -= 1,
        _ => {}
    }
}

/// GPU occupancy and the capacity counters derived from it.
///
/// See the [module documentation](self) for what is counted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapacityIndex {
    /// Every distinct GPU model in the topology, sorted.
    models: Vec<GpuModel>,
    /// Per GPU: the index of its model in `models`.
    gpu_model: Vec<u8>,
    /// Per GPU: who holds it.
    occupancy: Vec<Occupancy>,
    /// Per GPU: its effective placeability as last told.
    placeability: Vec<Placeability>,

    /// Per domain and model, at `domain * models.len() + model`.
    counts: Vec<Counts>,
    /// Per domain: free GPUs of every model.
    free_all: Vec<u32>,
    /// Per domain: GPUs of every model.
    total_all: Vec<u32>,
    /// Per domain: the largest `free_all` of an NVLink domain in it.
    max_free_nvlink: Vec<u32>,
    /// Per domain: Node-level domains in it whose GPUs are all free.
    full_nodes: Vec<u32>,
    /// Per domain: NvlinkDomain-level domains in it whose GPUs are all free.
    full_nvlinks: Vec<u32>,

    /// Per domain: where its histogram starts in `histogram`, or
    /// [`NO_HISTOGRAM`]. Only domains wider than an NVLink domain that
    /// have one below them get a histogram.
    histogram_start: Vec<u32>,
    /// Histograms back to back. Entry `v` of a domain's histogram is the
    /// number of NVLink domains below it whose `free_all` is `v`.
    histogram: Vec<u32>,
}

impl CapacityIndex {
    /// Builds the index for `topology` with every GPU free, taking each
    /// GPU's placeability from `health`.
    ///
    /// # Panics
    ///
    /// Panics if the topology has more than 256 distinct GPU models, or if
    /// `health` is not a view of `topology`.
    #[must_use]
    pub fn new(topology: &Topology, health: &HealthView) -> Self {
        let mut models: Vec<GpuModel> = topology.gpus().map(|g| g.spec.model().clone()).collect();
        models.sort_unstable();
        models.dedup();
        assert!(
            models.len() <= MAX_MODELS,
            "a capacity index tells apart at most {MAX_MODELS} GPU models, found {}",
            models.len()
        );
        let gpu_model: Vec<u8> = topology
            .gpus()
            .map(|gpu| {
                let index = models
                    .binary_search(gpu.spec.model())
                    .expect("the model was listed");
                index as u8
            })
            .collect();
        let placeability: Vec<Placeability> = topology.gpus().map(|g| health.gpu(g.id).0).collect();

        let domains = topology.domain_count();
        let mut counts = vec![Counts::default(); domains * models.len()];
        let mut free_all = vec![0u32; domains];
        let mut total_all = vec![0u32; domains];
        for gpu in topology.gpus() {
            let index = gpu.id.get() as usize;
            let share = Share::of(true, placeability[index]);
            for domain in path(topology, gpu.id).into_iter().flatten() {
                let domain = domain.get() as usize;
                let cell = &mut counts[domain * models.len() + usize::from(gpu_model[index])];
                cell.total += 1;
                cell.free += u32::from(share.free);
                cell.free_avoid += u32::from(share.free_avoid);
                cell.excluded += u32::from(share.excluded);
                total_all[domain] += 1;
                free_all[domain] += u32::from(share.free);
            }
        }

        // Size each histogram for the largest NVLink domain below it.
        let nvlinks = topology.domains_at(TopologyLevel::NvlinkDomain);
        let wider = |domain: DomainId| {
            TopologyLevel::ALL[..NVLINK]
                .iter()
                .filter_map(move |&level| topology.ancestor(domain, level))
        };
        let mut largest: Vec<Option<u32>> = vec![None; domains];
        for &nvlink in nvlinks {
            let size = total_all[nvlink.get() as usize];
            for holder in wider(nvlink) {
                let slot = &mut largest[holder.get() as usize];
                *slot = Some(slot.map_or(size, |s| s.max(size)));
            }
        }
        let mut histogram_start = vec![NO_HISTOGRAM; domains];
        let mut len = 0u32;
        for (start, largest) in histogram_start.iter_mut().zip(&largest) {
            if let Some(largest) = largest {
                *start = len;
                len = len
                    .checked_add(largest + 1)
                    .filter(|&len| len != NO_HISTOGRAM)
                    .expect("capacity histograms hold fewer than 2^32 entries");
            }
        }
        let mut histogram = vec![0u32; len as usize];

        let mut max_free_nvlink = vec![0u32; domains];
        let mut full_nodes = vec![0u32; domains];
        let mut full_nvlinks = vec![0u32; domains];
        let is_full = |domain: DomainId| {
            let domain = domain.get() as usize;
            total_all[domain] > 0 && free_all[domain] == total_all[domain]
        };
        for &nvlink in nvlinks {
            let free = free_all[nvlink.get() as usize];
            max_free_nvlink[nvlink.get() as usize] = free;
            for holder in wider(nvlink) {
                let holder = holder.get() as usize;
                histogram[(histogram_start[holder] + free) as usize] += 1;
                max_free_nvlink[holder] = max_free_nvlink[holder].max(free);
            }
            if is_full(nvlink) {
                for level in &TopologyLevel::ALL[..=NVLINK] {
                    if let Some(holder) = topology.ancestor(nvlink, *level) {
                        full_nvlinks[holder.get() as usize] += 1;
                    }
                }
            }
        }
        for &node in topology.domains_at(TopologyLevel::Node) {
            if is_full(node) {
                for level in &TopologyLevel::ALL[..=NODE] {
                    if let Some(holder) = topology.ancestor(node, *level) {
                        full_nodes[holder.get() as usize] += 1;
                    }
                }
            }
        }

        Self {
            occupancy: vec![Occupancy::Free; topology.gpu_count()],
            models,
            gpu_model,
            placeability,
            counts,
            free_all,
            total_all,
            max_free_nvlink,
            full_nodes,
            full_nvlinks,
            histogram_start,
            histogram,
        }
    }

    /// Hands a free GPU to an allocation.
    ///
    /// A GPU's health is not checked: an Excluded GPU can be occupied,
    /// which is what restoring an existing allocation needs.
    ///
    /// # Errors
    ///
    /// * [`IndexError::UnknownComponent`] if `topology` has no such GPU.
    /// * [`IndexError::GpuOccupied`] if an allocation already holds it.
    /// * [`IndexError::Model`] if `occupancy` is [`Occupancy::Free`]; use
    ///   [`release`](Self::release) to free a GPU.
    ///
    /// Nothing changes on an error.
    pub fn occupy(
        &mut self,
        topology: &Topology,
        gpu: GpuId,
        occupancy: Occupancy,
    ) -> Result<(), IndexError> {
        let index = gpu.get() as usize;
        let current = self.occupancy.get(index).ok_or_else(|| unknown_gpu(gpu))?;
        if let Some(by) = current.holder() {
            return Err(IndexError::GpuOccupied {
                gpu,
                by: by.clone(),
            });
        }
        if occupancy.is_free() {
            return Err(ModelError::Inconsistent {
                reason: format!("gpu {gpu} cannot be occupied by nobody"),
            }
            .into());
        }
        self.occupancy[index] = occupancy;
        let placeability = self.placeability[index];
        self.shift(
            topology,
            gpu,
            Share::of(true, placeability),
            Share::of(false, placeability),
        );
        Ok(())
    }

    /// Frees a GPU held by the allocation `expected`, as a rank or a spare.
    ///
    /// # Errors
    ///
    /// * [`IndexError::UnknownComponent`] if `topology` has no such GPU.
    /// * [`IndexError::GpuNotHeldBy`] if the GPU is free or held by another
    ///   allocation.
    ///
    /// Nothing changes on an error.
    pub fn release(
        &mut self,
        topology: &Topology,
        gpu: GpuId,
        expected: AllocationId,
    ) -> Result<(), IndexError> {
        let index = gpu.get() as usize;
        let current = self.occupancy.get(index).ok_or_else(|| unknown_gpu(gpu))?;
        if current.holder() != Some(&expected) {
            return Err(IndexError::GpuNotHeldBy { gpu, expected });
        }
        self.occupancy[index] = Occupancy::Free;
        let placeability = self.placeability[index];
        self.shift(
            topology,
            gpu,
            Share::of(false, placeability),
            Share::of(true, placeability),
        );
        Ok(())
    }

    /// Picks up the new effective placeability of every GPU in `changed`.
    ///
    /// # Panics
    ///
    /// Panics if `changed` names a GPU that is not from `topology`.
    pub fn on_health_changed(
        &mut self,
        topology: &Topology,
        health: &HealthView,
        changed: &Changed,
    ) {
        for &gpu in changed.gpus() {
            let index = gpu.get() as usize;
            let (old, new) = (*at(&self.placeability, gpu.get()), health.gpu(gpu).0);
            if old == new {
                continue; // Only the risk changed.
            }
            self.placeability[index] = new;
            let unheld = self.occupancy[index].is_free();
            self.shift(
                topology,
                gpu,
                Share::of(unheld, old),
                Share::of(unheld, new),
            );
        }
    }

    /// Counts a reservation's claim at its domain and at every ancestor.
    ///
    /// With a `model_hint` the claim is counted for that model only;
    /// without one it is counted for every model, since it may be met by
    /// any of them.
    ///
    /// # Errors
    ///
    /// * [`IndexError::UnknownComponent`] if `topology` has no such domain
    ///   or no GPU of the hinted model.
    /// * [`IndexError::Model`] if a counter would overflow.
    ///
    /// Nothing changes on an error.
    pub fn add_claim(
        &mut self,
        topology: &Topology,
        claim: &DomainClaim,
        model_hint: Option<GpuModel>,
    ) -> Result<(), IndexError> {
        let cells = self.claim_cells(topology, claim, model_hint.as_ref())?;
        if cells.clone().any(|cell| {
            self.counts[cell]
                .reserved
                .checked_add(claim.gpus())
                .is_none()
        }) {
            return Err(ModelError::InvalidQuantity {
                field: "reserved_claims",
                value: u64::from(claim.gpus()),
                reason: "claims on one domain overflow u32",
            }
            .into());
        }
        for cell in cells {
            self.counts[cell].reserved += claim.gpus();
        }
        Ok(())
    }

    /// Undoes an [`add_claim`](Self::add_claim) made with the same claim
    /// and the same `model_hint`.
    ///
    /// Removing more than was added is a caller bug: it trips a debug
    /// assertion, and in release builds the counters stop at zero.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::UnknownComponent`] if `topology` has no such
    /// domain or no GPU of the hinted model. Nothing changes on an error.
    pub fn remove_claim(
        &mut self,
        topology: &Topology,
        claim: &DomainClaim,
        model_hint: Option<GpuModel>,
    ) -> Result<(), IndexError> {
        for cell in self.claim_cells(topology, claim, model_hint.as_ref())? {
            let reserved = &mut self.counts[cell].reserved;
            debug_assert!(
                *reserved >= claim.gpus(),
                "removing a claim of {} GPUs from a domain with {reserved} reserved",
                claim.gpus()
            );
            *reserved = reserved.saturating_sub(claim.gpus());
        }
        Ok(())
    }

    /// The models of the topology's GPUs, sorted. A model's position here
    /// is its index in the model table.
    #[must_use]
    pub fn models(&self) -> &[GpuModel] {
        &self.models
    }

    /// The index of `model` in the model table, if the topology has a GPU
    /// of that model.
    #[must_use]
    pub fn model_index(&self, model: &GpuModel) -> Option<u8> {
        // `new` keeps the table within `u8`.
        self.models.binary_search(model).ok().map(|i| i as u8)
    }

    /// Who holds `gpu`.
    ///
    /// # Panics
    ///
    /// Panics if `gpu` is not from the index's topology.
    #[must_use]
    #[track_caller]
    pub fn occupancy(&self, gpu: GpuId) -> &Occupancy {
        at(&self.occupancy, gpu.get())
    }

    /// Free, non-Excluded GPUs of `model` in `domain`. Zero for a model
    /// the topology does not have.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the index's topology; so do all the
    /// queries below.
    #[must_use]
    #[track_caller]
    pub fn free(&self, domain: DomainId, model: &GpuModel) -> u32 {
        self.cell(domain, model).free
    }

    /// The free GPUs of `model` in `domain` that are Avoid.
    #[must_use]
    #[track_caller]
    pub fn free_avoid(&self, domain: DomainId, model: &GpuModel) -> u32 {
        self.cell(domain, model).free_avoid
    }

    /// The Excluded GPUs of `model` in `domain`, held or not.
    #[must_use]
    #[track_caller]
    pub fn excluded(&self, domain: DomainId, model: &GpuModel) -> u32 {
        self.cell(domain, model).excluded
    }

    /// All GPUs of `model` in `domain`.
    #[must_use]
    #[track_caller]
    pub fn total(&self, domain: DomainId, model: &GpuModel) -> u32 {
        self.cell(domain, model).total
    }

    /// GPUs of `model` claimed by reservations at `domain` and below it.
    #[must_use]
    #[track_caller]
    pub fn reserved_claims(&self, domain: DomainId, model: &GpuModel) -> u32 {
        self.cell(domain, model).reserved
    }

    /// Free, non-Excluded GPUs of every model in `domain`.
    #[must_use]
    #[track_caller]
    pub fn free_all_models(&self, domain: DomainId) -> u32 {
        *at(&self.free_all, domain.get())
    }

    /// The free GPUs of `model` in `domain` that a workload may take when
    /// reservations of other workloads claim `reserved_by_others` of them:
    /// `free - reserved_by_others`, stopping at zero.
    ///
    /// The index does not know whose a claim is. The caller takes
    /// [`reserved_claims`](Self::reserved_claims) and subtracts what the
    /// workload itself reserved.
    #[must_use]
    #[track_caller]
    pub fn available(&self, domain: DomainId, model: &GpuModel, reserved_by_others: u32) -> u32 {
        self.free(domain, model).saturating_sub(reserved_by_others)
    }

    /// The largest number of free GPUs, of every model, in any one NVLink
    /// domain of `domain`'s subtree.
    #[must_use]
    #[track_caller]
    pub fn max_free_in_nvlink_domain(&self, domain: DomainId) -> u32 {
        *at(&self.max_free_nvlink, domain.get())
    }

    /// The nodes in `domain`'s subtree that have GPUs, all of them free.
    #[must_use]
    #[track_caller]
    pub fn fully_free_nodes(&self, domain: DomainId) -> u32 {
        *at(&self.full_nodes, domain.get())
    }

    /// The NVLink domains in `domain`'s subtree that have GPUs, all of
    /// them free.
    #[must_use]
    #[track_caller]
    pub fn fully_free_nvlink_domains(&self, domain: DomainId) -> u32 {
        *at(&self.full_nvlinks, domain.get())
    }

    #[track_caller]
    fn cell(&self, domain: DomainId, model: &GpuModel) -> Counts {
        // Check the domain even when the model is unknown.
        let domain = domain.get() as usize;
        assert!(
            domain < self.free_all.len(),
            "ID {domain} does not belong to this topology"
        );
        match self.model_index(model) {
            Some(model) => self.counts[domain * self.models.len() + usize::from(model)],
            None => Counts::default(),
        }
    }

    /// The counter cells a claim is counted in: its domain and every
    /// ancestor, for the hinted model or for all of them.
    fn claim_cells(
        &self,
        topology: &Topology,
        claim: &DomainClaim,
        model_hint: Option<&GpuModel>,
    ) -> Result<impl Iterator<Item = usize> + Clone, IndexError> {
        let domain = claim.domain();
        if topology.domain(domain).is_none() {
            return Err(IndexError::UnknownComponent(format!("domain/{domain}")));
        }
        let models = match model_hint {
            Some(model) => {
                let index = self
                    .model_index(model)
                    .ok_or_else(|| IndexError::UnknownComponent(format!("gpu-model/{model}")))?;
                usize::from(index)..usize::from(index) + 1
            }
            None => 0..self.models.len(),
        };
        let width = self.models.len();
        let holders: [Option<DomainId>; LEVELS] =
            TopologyLevel::ALL.map(|level| topology.ancestor(domain, level));
        Ok(holders.into_iter().flatten().flat_map(move |holder| {
            models
                .clone()
                .map(move |model| holder.get() as usize * width + model)
        }))
    }

    fn is_full(&self, domain: DomainId) -> bool {
        let domain = domain.get() as usize;
        self.total_all[domain] > 0 && self.free_all[domain] == self.total_all[domain]
    }

    /// Moves one GPU's share of the counters from `old` to `new` in every
    /// domain holding the GPU.
    fn shift(&mut self, topology: &Topology, gpu: GpuId, old: Share, new: Share) {
        if old == new {
            return;
        }
        let path = path(topology, gpu);
        let model = usize::from(self.gpu_model[gpu.get() as usize]);
        let width = self.models.len();

        // The NVLink domain and the node before anything moves.
        let nvlink = path[NVLINK].map(|d| (d, self.free_all[d.get() as usize], self.is_full(d)));
        let node = path[NODE].map(|d| (d, self.is_full(d)));

        for domain in path.into_iter().flatten() {
            let domain = domain.get() as usize;
            let cell = &mut self.counts[domain * width + model];
            step(&mut cell.free, old.free, new.free);
            step(&mut cell.free_avoid, old.free_avoid, new.free_avoid);
            step(&mut cell.excluded, old.excluded, new.excluded);
            step(&mut self.free_all[domain], old.free, new.free);
        }
        if old.free == new.free {
            return; // The aggregates depend on the free counts alone.
        }

        if let Some((nvlink, before, was_full)) = nvlink {
            let after = self.free_all[nvlink.get() as usize];
            self.max_free_nvlink[nvlink.get() as usize] = after;
            for holder in path[..NVLINK].iter().flatten() {
                let holder = holder.get() as usize;
                let start = self.histogram_start[holder];
                self.histogram[(start + before) as usize] -= 1;
                self.histogram[(start + after) as usize] += 1;
                let max = &mut self.max_free_nvlink[holder];
                if after > *max {
                    *max = after;
                } else if before == *max && self.histogram[(start + before) as usize] == 0 {
                    // The only NVLink domain at the maximum just left it,
                    // one step down, so that is where the maximum is now.
                    *max = after;
                }
            }
            let is_full = self.is_full(nvlink);
            for holder in path[..=NVLINK].iter().flatten() {
                step(
                    &mut self.full_nvlinks[holder.get() as usize],
                    was_full,
                    is_full,
                );
            }
        }
        if let Some((node, was_full)) = node {
            let is_full = self.is_full(node);
            for holder in path[..=NODE].iter().flatten() {
                step(
                    &mut self.full_nodes[holder.get() as usize],
                    was_full,
                    is_full,
                );
            }
        }
    }
}

/// The domain holding `gpu` at each level, widest first.
fn path(topology: &Topology, gpu: GpuId) -> [Option<DomainId>; LEVELS] {
    TopologyLevel::ALL.map(|level| topology.gpu_ancestor(gpu, level))
}

fn unknown_gpu(gpu: GpuId) -> IndexError {
    IndexError::UnknownComponent(format!("gpu/{gpu}"))
}
