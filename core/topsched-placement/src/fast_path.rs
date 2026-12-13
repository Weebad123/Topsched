//! The fast path: placing inference replicas.
//!
//! An inference replica is small and self-contained: a few GPUs that
//! share NVLink, talking to nothing but each other. Placing one needs no
//! search over scopes. [`ReplicaPlacer::place_replicas`] builds a
//! [`SlotTable`] of the NVLink domains that can hold a replica, once, and
//! then places the replicas one at a time, each in the best slot left.
//!
//! # Slots
//!
//! A [`Slot`] is an NVLink domain with room for at least one replica.
//! [`SlotTable::build`] looks at the counters of every NVLink domain and
//! at the GPUs of those whose counters leave room, so it costs O(number
//! of NVLink domains) plus the GPU checks inside the candidate domains.
//!
//! # Which slot a replica gets
//!
//! Of the slots that can still hold a replica, in this order:
//!
//! 1. one inside any of the request's
//!    [`preferred_domains`](topsched_model::constraints::Preferences::preferred_domains);
//! 2. the one whose Leaf-level domain holds the fewest replicas of the
//!    workload;
//! 3. the one whose NVLink domain holds the fewest;
//! 4. the best fit: the fewest usable GPUs;
//! 5. the lowest ID.
//!
//! The replicas counted are those in `existing` and those placed earlier
//! in the same call; a replica counts once for each domain it has a GPU
//! in. The slots are kept in a sorted set, so choosing one does not look
//! at the others.
//!
//! # Inside the slot
//!
//! The replica is one group of `total_gpus` GPUs picked by
//! [`affinity::pick_in_nvlink_domain`]: inside one node when it fits one.
//! Each rank gets the NIC of [`affinity::choose_nic`]. No bandwidth is
//! reserved, since nothing leaves the NVLink domain, and there are no
//! spares. The candidate is scored with the placer's weights and the
//! Spread term switched on: with its own weight if that is above zero,
//! and with [`SPREAD_BIAS_WEIGHT`] if not.
//!
//! Capacity that Active reservations of other workloads claim is left
//! alone: a slot whose GPUs would break a claim on any domain around them
//! is passed over.
//!
//! # The budget
//!
//! Each replica has [`Budget::fast_path_max_expansions`] to spend. Trying
//! a slot costs one expansion plus one for every GPU of its NVLink
//! domain, which the pick looks at. A replica whose meter runs out is
//! [`Pending`](PlacementOutcome::Pending) with
//! [`ReasonCode::TimeBudgetExceeded`], and can be given to the full
//! search. Building the table is not charged.
//!
//! [`affinity::pick_in_nvlink_domain`]: crate::rank_map::affinity::pick_in_nvlink_domain
//! [`affinity::choose_nic`]: crate::rank_map::affinity::choose_nic

use std::collections::BTreeSet;
use std::sync::Arc;

use topsched_index::ClusterSnapshot;
use topsched_model::constraints::{DomainSelector, IsolationLevel};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DomainId, GpuId, ReservationId};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::shape::ParallelDim;
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::WorkloadKind;
use topsched_perfmodel::estimate::Estimator;
use topsched_perfmodel::PerfContext;
use topsched_topology::Topology;

use crate::candidate::{Candidate, GangPlacement, Overlay, PlacementOutcome, RankSlot};
use crate::filters::{resolve, FilterSet};
use crate::rank_map::affinity::{choose_nic, pick_in_nvlink_domain, widest_node};
use crate::request::PlacementRequest;
use crate::scoring::weights::{ScoreTerm, Weights, SPREAD_BIAS_WEIGHT};
use crate::scoring::{self, CandidateParts};
use crate::search::budget::{Budget, Exhausted, Meter};
use crate::search::{
    acceptable_models, claimed_by_others, narrowest_scope, own_claims, perf_context, same_topology,
    take_candidate, trail_of,
};
use crate::shape_planner::PlacementPlan;
use crate::{malformed, PlacementConfig, PlacementError};

/// What the Spread term charges for each sibling replica under the same
/// Leaf-level domain.
const SAME_LEAF_COST: u64 = 1_000;
/// What it charges on top for each one in the same NVLink domain.
const SAME_NVLINK_COST: u64 = 100;

/// An NVLink domain with room for a replica.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot {
    /// The NVLink domain.
    pub nvlink_domain: DomainId,
    /// Its usable GPUs: those that pass [`FilterSet::gpu_ok`] and sit on
    /// hardware that passes [`FilterSet::isolation_ok`].
    pub usable: u32,
    /// The Leaf-level domain around it, if it is under one.
    pub leaf: Option<DomainId>,
    /// The usable GPUs of its best node: the node with the most.
    pub best_node_usable: u32,
    /// The GPUs of its largest node, usable or not. A group no larger
    /// than this must fit one node.
    pub node_gpus: u32,
}

impl Slot {
    /// Whether the slot has room for a group of `group_size` GPUs: on
    /// its best node if such a group fits a node, in the domain as a
    /// whole if not.
    #[must_use]
    pub fn holds(&self, group_size: u32) -> bool {
        group_size > 0
            && if group_size <= self.node_gpus {
                self.best_node_usable >= group_size
            } else {
                self.usable >= group_size
            }
    }
}

/// The usable GPUs of `domain` and of its best node.
fn measure(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    filters: &FilterSet,
    domain: DomainId,
) -> (u32, u32) {
    let topology: &Topology = snapshot.topology();
    let isolation = filters.isolation();
    if isolation == IsolationLevel::ExclusiveNvlinkDomain
        && !filters.isolation_ok(snapshot, overlay, domain)
    {
        return (0, 0);
    }
    let (mut usable, mut best) = (0u32, 0u32);
    for &id in topology.nodes_in(domain) {
        let Some(node) = topology.node(id) else {
            continue;
        };
        if isolation == IsolationLevel::ExclusiveNode
            && !filters.isolation_ok(snapshot, overlay, node.domain())
        {
            continue;
        }
        let on_node = node
            .gpus()
            .iter()
            .filter(|&&gpu| filters.gpu_ok(snapshot, overlay, gpu).is_ok())
            .count() as u32;
        usable += on_node;
        best = best.max(on_node);
    }
    (usable, best)
}

/// The NVLink domains with room for a group, in ID order.
///
/// See the [module documentation](self#slots).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotTable {
    group_size: u32,
    slots: Vec<Slot>,
}

impl SlotTable {
    /// Records every NVLink domain of the snapshot's topology with at
    /// least `group_size` usable GPUs.
    ///
    /// `model` is the GPU model the request asks for. A domain with fewer
    /// than `group_size` free GPUs of it, by the capacity index, is
    /// passed over without a look at its GPUs, and so is one the filters
    /// do not [admit](FilterSet::domain_admissible). A `group_size` of
    /// zero gives an empty table.
    ///
    /// The GPUs are checked against the snapshot alone, through an empty
    /// overlay made here, which takes time proportional to the topology.
    /// [`build_over`](Self::build_over) uses an overlay that exists.
    ///
    /// # Panics
    ///
    /// Panics if the filter set was made for a different topology.
    #[must_use]
    #[track_caller]
    pub fn build(
        snapshot: &ClusterSnapshot,
        filters: &FilterSet,
        model: &GpuModel,
        group_size: u32,
    ) -> Self {
        let overlay = Overlay::new(snapshot.topology());
        Self::build_over(
            snapshot,
            &overlay,
            filters,
            std::slice::from_ref(model),
            group_size,
        )
    }

    /// As [`build`](Self::build), for a request that accepts any of
    /// `models`, and counting what `overlay` has taken as gone.
    ///
    /// # Panics
    ///
    /// Panics if the filter set or the overlay was made for a different
    /// topology.
    #[must_use]
    #[track_caller]
    pub fn build_over(
        snapshot: &ClusterSnapshot,
        overlay: &Overlay,
        filters: &FilterSet,
        models: &[GpuModel],
        group_size: u32,
    ) -> Self {
        let topology: &Topology = snapshot.topology();
        let capacity = snapshot.capacity();
        let mut slots = Vec::new();
        if group_size == 0 {
            return Self { group_size, slots };
        }
        for &domain in topology.domains_at(TopologyLevel::NvlinkDomain) {
            let free = models.iter().fold(0u32, |sum, model| {
                let left = capacity
                    .free(domain, model)
                    .saturating_sub(overlay.taken_in(domain, model));
                sum.saturating_add(left)
            });
            if free < group_size || filters.domain_admissible(topology, domain).is_err() {
                continue;
            }
            let (usable, best_node_usable) = measure(snapshot, overlay, filters, domain);
            if usable < group_size {
                continue;
            }
            slots.push(Slot {
                nvlink_domain: domain,
                usable,
                leaf: topology.ancestor(domain, TopologyLevel::Leaf),
                best_node_usable,
                node_gpus: u32::try_from(widest_node(topology, domain)).unwrap_or(u32::MAX),
            });
        }
        slots.sort_unstable_by_key(|slot| slot.nvlink_domain);
        Self { group_size, slots }
    }

    /// The group size the table was built for.
    #[must_use]
    pub fn group_size(&self) -> u32 {
        self.group_size
    }

    /// The slots, in ID order of their NVLink domains.
    #[must_use]
    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }

    /// The number of slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether no NVLink domain has room.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The slot of `nvlink_domain`, if it has one.
    #[must_use]
    pub fn slot(&self, nvlink_domain: DomainId) -> Option<&Slot> {
        self.slots
            .binary_search_by_key(&nvlink_domain, |slot| slot.nvlink_domain)
            .ok()
            .map(|index| &self.slots[index])
    }
}

/// What slots are ordered by, best first: not preferred, replicas under
/// the same Leaf-level domain, replicas in the NVLink domain, usable
/// GPUs, the domain's ID, and the slot's index in the table.
type SlotKey = (bool, u32, u32, u32, DomainId, u32);

/// Places inference replicas, one NVLink domain each.
///
/// See the [module documentation](self). A placer belongs to one
/// topology and keeps its overlay and buffers between calls.
#[derive(Clone, Debug)]
pub struct ReplicaPlacer {
    topology: Arc<Topology>,
    config: PlacementConfig,
    weights: Weights,
    budget: Budget,
    /// Shared, so that a call can read it while the placer's buffers
    /// change.
    ctx: Arc<PerfContext>,
    /// Whether a performance context was supplied.
    estimates: bool,
    overlay: Overlay,
    /// Per domain: the replicas of the workload with a GPU in it. Zero
    /// between calls.
    replicas_in: Vec<u32>,
    /// The domains whose count is not zero.
    counted: Vec<DomainId>,
    gpus: Vec<GpuId>,
    models: Vec<(GpuModel, u8)>,
    touched: Vec<DomainId>,
    /// The claims of the workload's own reservations, and of those in
    /// `ignored`.
    own: Vec<(DomainId, u32)>,
    /// Reservations whose claims do not count against the request.
    ignored: Vec<ReservationId>,
}

impl ReplicaPlacer {
    /// A replica placer for `topology`.
    ///
    /// `perf` is as for [`Placer::new`](crate::search::Placer::new): with
    /// it, and a Perf weight above zero, replicas are scored by their
    /// estimated step time as well; without it a context with default
    /// parameters is built for the Hops term.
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
        let ctx = Arc::new(perf_context(&topology, perf)?);
        Ok(Self {
            overlay: Overlay::new(&topology),
            replicas_in: vec![0; topology.domain_count()],
            counted: Vec::new(),
            gpus: Vec::new(),
            models: Vec::new(),
            touched: Vec::new(),
            own: Vec::new(),
            ignored: Vec::new(),
            topology,
            config,
            weights,
            budget,
            ctx,
            estimates,
        })
    }

    /// The topology replicas are placed on.
    #[must_use]
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topology
    }

    /// The limits of one placement.
    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// The weights replicas are scored with, before the Spread term is
    /// switched on.
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Sets the weights replicas are scored with from now on.
    pub fn set_weights(&mut self, weights: Weights) {
        self.weights = weights;
    }

    /// Sets the reservations that placements disregard from now on: see
    /// [`Placer::set_ignored_reservations`](crate::search::Placer::set_ignored_reservations).
    pub fn set_ignored_reservations(&mut self, reservations: &[ReservationId]) {
        self.ignored.clear();
        self.ignored.extend_from_slice(reservations);
    }

    /// Places `count` replicas of `request` on `snapshot`, one at a time,
    /// and returns one outcome per replica, in order.
    ///
    /// `request` describes one replica, as
    /// [`plan_workload`](crate::plan_workload) makes it. `existing` holds
    /// the GPUs of each replica of the workload that is already placed;
    /// the new replicas are spread away from those and from each other.
    /// See the [module documentation](self) for how a slot is chosen and
    /// filled.
    ///
    /// Every replica placed is a [`PlacementOutcome::Placed`] holding one
    /// candidate with the request's ranks. A replica that is not placed
    /// is [`PlacementOutcome::Pending`] with
    ///
    /// * [`ReasonCode::NoNvlinkDomainFits`] if no NVLink domain has room
    ///   left for it, or [`ReasonCode::InsufficientCapacity`] if the
    ///   whole cluster has too few free GPUs;
    /// * the reason each slot tried for it was passed over, if any was;
    /// * [`ReasonCode::TimeBudgetExceeded`] if its meter ran out;
    /// * a reason whose detail starts `malformed input`, the same for
    ///   every replica, if the request is not valid, its constraints
    ///   cannot be compiled or the snapshot is of another topology.
    ///
    /// The call leaves nothing behind: the snapshot is not changed and
    /// the placer's overlay is empty again when it returns.
    pub fn place_replicas(
        &mut self,
        snapshot: &ClusterSnapshot,
        request: &PlacementRequest,
        count: u32,
        existing: &[Vec<GpuId>],
    ) -> Vec<PlacementOutcome> {
        self.overlay.reset();
        let mut outcomes = Vec::new();
        if let Err(trail) = self.place_all(snapshot, request, count, existing, &mut outcomes) {
            outcomes.clear();
            outcomes.extend((0..count).map(|_| PlacementOutcome::Pending(trail.clone())));
        }
        for domain in self.counted.drain(..) {
            self.replicas_in[domain.get() as usize] = 0;
        }
        self.overlay.reset();
        outcomes
    }

    /// Counts a replica on `gpus` in the Leaf-level and NVLink domains it
    /// touches, once each. GPUs the topology does not have are ignored.
    fn count_replica(&mut self, topology: &Topology, gpus: &[GpuId]) {
        self.touched.clear();
        for &gpu in gpus {
            let Some(device) = topology.gpu(gpu) else {
                continue;
            };
            self.touched.push(device.nvlink_domain);
            self.touched
                .extend(topology.gpu_ancestor(gpu, TopologyLevel::Leaf));
        }
        self.touched.sort_unstable();
        self.touched.dedup();
        for &domain in &self.touched {
            let count = &mut self.replicas_in[domain.get() as usize];
            if *count == 0 {
                self.counted.push(domain);
            }
            *count = count.saturating_add(1);
        }
    }

    /// A domain whose reservations for other workloads the GPUs in
    /// `self.gpus` would break, if there is one.
    fn reservation_conflict(&mut self, snapshot: &ClusterSnapshot) -> Option<DomainId> {
        let topology: &Topology = snapshot.topology();
        let (models, own) = (&self.models, &self.own);
        let claimed = |domain: DomainId| claimed_by_others(snapshot, models, own, domain);
        // A claim anywhere shows at the root.
        if claimed(topology.root()) == 0 {
            return None;
        }
        self.touched.clear();
        for &gpu in &self.gpus {
            for level in TopologyLevel::ALL {
                if let Some(domain) = topology.gpu_ancestor(gpu, level) {
                    if claimed(domain) > 0 {
                        self.touched.push(domain);
                    }
                }
            }
        }
        self.touched.sort_unstable();
        let capacity = snapshot.capacity();
        let overlay = &self.overlay;
        self.touched
            .chunk_by(|a, b| a == b)
            .find(|run| {
                let domain = run[0];
                let free = models.iter().fold(0u32, |sum, (model, index)| {
                    let left = capacity
                        .free(domain, model)
                        .saturating_sub(overlay.taken_in_idx(domain, *index));
                    sum.saturating_add(left)
                });
                run.len() as u64 > u64::from(free.saturating_sub(claimed(domain)))
            })
            .map(|run| run[0])
    }

    /// Places the replicas, pushing one outcome each. An error is a
    /// reason no replica can be placed for.
    fn place_all(
        &mut self,
        snapshot: &ClusterSnapshot,
        request: &PlacementRequest,
        count: u32,
        existing: &[Vec<GpuId>],
        outcomes: &mut Vec<PlacementOutcome>,
    ) -> Result<(), ReasonTrail> {
        if !same_topology(&self.topology, snapshot) {
            return Err(trail_of(malformed(
                "the snapshot is of a different topology than the placer",
            )));
        }
        let topology: &Topology = snapshot.topology();
        let bad = |error: PlacementError| trail_of(malformed(error.to_string()));
        request.validate().map_err(bad)?;
        let filters = FilterSet::compile(topology, request, &self.config).map_err(bad)?;
        let group = request.total_gpus;
        let shape = &request.shape;

        // The replica is kept whole in one NVLink domain: nothing is cut,
        // and no pair of ranks leaves the domain to need a rail.
        let data_bytes = request
            .comm
            .get(ParallelDim::Data)
            .map_or(0, |entry| entry.bytes_per_step);
        let plan = PlacementPlan {
            total_gpus: group,
            required_group: shape.tp(),
            preferred_group: shape.tp().saturating_mul(shape.cp()),
            group_count: group / shape.tp().max(1),
            rail_aligned: shape.dp() > 1 && data_bytes > 0,
            cut_order: Vec::new(),
            scope_levels: vec![TopologyLevel::NvlinkDomain],
        };

        acceptable_models(topology, &self.overlay, request, &mut self.models);
        own_claims(snapshot, &request.workload, &self.ignored, &mut self.own);
        let models: Vec<GpuModel> = self.models.iter().map(|(model, _)| model.clone()).collect();
        let mut table =
            SlotTable::build_over(snapshot, &self.overlay, &filters, &models, group).slots;

        // Which slots are inside a preferred domain. A selector that
        // names a domain the topology does not have prefers nothing.
        let preferred: Vec<DomainId> = request
            .preferences
            .preferred_domains
            .iter()
            .flat_map(|selector: &DomainSelector| {
                resolve(topology, std::slice::from_ref(selector)).unwrap_or_default()
            })
            .collect();
        let is_preferred = |nvlink: DomainId| {
            preferred.iter().any(|&wanted| {
                let inside = topology
                    .domain(wanted)
                    .and_then(|domain| topology.ancestor(nvlink, domain.level()));
                // A preferred domain narrower than the NVLink domain
                // prefers the NVLink domain around it.
                inside == Some(wanted)
                    || topology.ancestor(wanted, TopologyLevel::NvlinkDomain) == Some(nvlink)
            })
        };
        let unpreferred: Vec<bool> = table
            .iter()
            .map(|slot| !is_preferred(slot.nvlink_domain))
            .collect();

        // The slots of each Leaf-level domain, for when its count changes.
        let mut by_leaf: Vec<(Option<DomainId>, u32)> = (0u32..)
            .zip(&table)
            .map(|(i, slot)| (slot.leaf, i))
            .collect();
        by_leaf.sort_unstable();

        for replica in existing {
            self.count_replica(topology, replica);
        }
        let key = |placer: &Self, table: &[Slot], index: u32| -> SlotKey {
            let slot = &table[index as usize];
            let count = |domain: DomainId| placer.replicas_in[domain.get() as usize];
            (
                unpreferred[index as usize],
                slot.leaf.map_or(0, count),
                count(slot.nvlink_domain),
                slot.usable,
                slot.nvlink_domain,
                index,
            )
        };
        let mut open: BTreeSet<SlotKey> = (0u32..)
            .zip(&table)
            .filter(|(_, slot)| slot.holds(group))
            .map(|(index, _)| key(self, &table, index))
            .collect();

        let spread_weight = match self.weights.spread {
            0 => SPREAD_BIAS_WEIGHT,
            weight => weight,
        };
        let weights = Weights {
            spread: 0,
            ..self.weights
        };
        let ctx = Arc::clone(&self.ctx);
        let mut estimator = (self.estimates && weights.perf > 0).then(|| Estimator::new(&ctx));
        let cluster_free = |placer: &Self| {
            let capacity = snapshot.capacity();
            placer.models.iter().fold(0u32, |sum, (model, index)| {
                let left = capacity
                    .free(topology.root(), model)
                    .saturating_sub(placer.overlay.taken_in_idx(topology.root(), *index));
                sum.saturating_add(left)
            })
        };

        for _ in 0..count {
            let mut meter = Meter::for_fast_path(&self.budget);
            let mut trail = ReasonTrail::new();
            let placed = loop {
                let Some(&best) = open.first() else {
                    let code = if cluster_free(self) < group {
                        ReasonCode::InsufficientCapacity
                    } else {
                        ReasonCode::NoNvlinkDomainFits
                    };
                    trail.push(
                        Reason::new(code)
                            .at_level(TopologyLevel::NvlinkDomain)
                            .with_detail(format!(
                                "no NVLink domain has room for a replica of {group} GPUs"
                            )),
                    );
                    break None;
                };
                let index = best.5;
                let slot = table[index as usize];
                let domain = slot.nvlink_domain;
                let cost = (topology.gpus_in(domain).len() as u64).saturating_add(1);
                if meter.charge(cost).is_err() {
                    trail.push(
                        Reason::new(ReasonCode::from(Exhausted)).with_detail(format!(
                            "the fast path spent its {} expansions",
                            meter.limit()
                        )),
                    );
                    break None;
                }
                let pass_over = |code| {
                    Reason::new(code)
                        .at_level(TopologyLevel::NvlinkDomain)
                        .in_domain(domain)
                };

                self.gpus.clear();
                if let Err(code) = pick_in_nvlink_domain(
                    snapshot,
                    &self.overlay,
                    &filters,
                    domain,
                    1,
                    group,
                    None,
                    &mut self.gpus,
                ) {
                    open.remove(&best);
                    trail.push(pass_over(code));
                    continue;
                }
                if self.reservation_conflict(snapshot).is_some() {
                    open.remove(&best);
                    trail.push(pass_over(ReasonCode::ReservationHeld));
                    continue;
                }

                let slots: Vec<RankSlot> = (0u32..)
                    .zip(&self.gpus)
                    .map(|(rank, &gpu)| RankSlot {
                        // `validate` proved the offset leaves room.
                        rank: request.rank_offset + rank,
                        role: request.role.clone(),
                        gpu,
                        nic: choose_nic(snapshot, &filters, gpu),
                    })
                    .collect();
                let mut breakdown = scoring::score(
                    &ctx,
                    snapshot,
                    &self.overlay,
                    &plan,
                    shape,
                    request,
                    &CandidateParts {
                        ranks: &slots,
                        spares: &[],
                    },
                    &weights,
                    &[],
                    estimator.as_mut(),
                );
                // The Spread term, from the counts the slots are ordered
                // by: what `scoring::terms::spread` works out from the
                // replicas themselves.
                let crowding = if request.kind == WorkloadKind::Inference {
                    u64::from(best.1)
                        .saturating_mul(SAME_LEAF_COST)
                        .saturating_add(u64::from(best.2).saturating_mul(SAME_NVLINK_COST))
                } else {
                    0
                };
                breakdown.add(ScoreTerm::Spread, crowding, spread_weight);

                let scope = narrowest_scope(topology, &slots);
                let candidate = match Candidate::new(
                    topology,
                    request.role.as_str(),
                    scope,
                    slots,
                    Vec::new(),
                    Vec::new(),
                    breakdown,
                ) {
                    Ok(candidate) => candidate,
                    Err(error) => {
                        open.remove(&best);
                        trail.push(malformed(error.to_string()).in_domain(domain));
                        continue;
                    }
                };

                // Keep it: the keys of every slot under the same leaf
                // change, and this slot has less room.
                let members = match slot.leaf {
                    Some(_) => {
                        let first = by_leaf.partition_point(|&(leaf, _)| leaf < slot.leaf);
                        let end = by_leaf.partition_point(|&(leaf, _)| leaf <= slot.leaf);
                        first..end
                    }
                    None => 0..0,
                };
                let was_open = |open: &mut BTreeSet<SlotKey>, placer: &Self, other: u32| {
                    open.remove(&key(placer, &table, other))
                };
                let mut reopened: Vec<u32> = by_leaf[members]
                    .iter()
                    .map(|&(_, other)| other)
                    .filter(|&other| other != index && was_open(&mut open, self, other))
                    .collect();
                open.remove(&best);
                reopened.push(index);

                take_candidate(&mut self.overlay, topology, &candidate);
                let gpus = std::mem::take(&mut self.gpus);
                self.count_replica(topology, &gpus);
                self.gpus = gpus;
                let (usable, best_node_usable) = measure(snapshot, &self.overlay, &filters, domain);
                table[index as usize].usable = usable;
                table[index as usize].best_node_usable = best_node_usable;
                for other in reopened {
                    if table[other as usize].holds(group) {
                        open.insert(key(self, &table, other));
                    }
                }
                break Some(candidate);
            };
            outcomes.push(match placed {
                Some(candidate) => PlacementOutcome::Placed(GangPlacement {
                    workload: request.workload.clone(),
                    candidates: vec![candidate],
                }),
                None => PlacementOutcome::Pending(trail),
            });
        }
        Ok(())
    }
}
