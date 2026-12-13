//! Hierarchical descent: the search for one role set.
//!
//! [`search_role`] finds the best [`Candidate`] for one
//! [`PlacementRequest`], or says why there is none. It reads the snapshot
//! and the overlay and changes neither: the caller takes the GPUs and the
//! bandwidth of the candidate it keeps.
//!
//! # The algorithm
//!
//! 1. **Scopes.** For each level of the plan's
//!    [`scope_levels`](PlacementPlan::scope_levels), narrowest first, every
//!    domain at that level is tested with counters only, no GPU is looked
//!    at:
//!
//!    * it must be [admissible](FilterSet::domain_admissible) under the
//!      request's required and forbidden domains;
//!    * its [`placeable`](fragmentation::placeable) GPUs in groups of
//!      `tp`, less what the overlay took there and less what Active
//!      reservations of other workloads claim there, must reach
//!      `total_gpus`, and no domain around it may be reserved so far that
//!      fewer than `total_gpus` remain;
//!    * when the plan is rail aligned and the domain is wider than an
//!      NVLink domain, every rail must have `total_gpus / rails` free GPUs
//!      (see [below](self#the-rail-test)).
//!
//!    A domain that fails gets a [`Reason`] naming the code, its level and
//!    itself (but see [the trail](self#the-trail) for levels where very
//!    many fail). The others are ranked by their slack, the placeable GPUs
//!    beyond `total_gpus`: the least slack first for
//!    [`PlacementBias::Pack`], the most first for
//!    [`PlacementBias::Spread`], the lower ID first among equals. The best
//!    [`beam_width`](Budget::beam_width) of each level are kept.
//!
//! 2. **Selections.** Each scope kept is turned into up to three
//!    [`Selection`]s, one per [`Ordering`]. The descent goes down from the
//!    scope for as long as one child can hold the whole request, into that
//!    child alone. Where no child can, the request is shared out among
//!    the children by [`min_cut::split`], or, when the children are NVLink
//!    domains or no dimension can be cut to fit, given to the domain as a
//!    whole. The NVLink domains of each part are listed in the order of
//!    the [`Ordering`]: best fit, first fit or lowest risk.
//!
//! 3. **Candidates.** Each selection is mapped
//!    ([`map_ranks`]), its bandwidth reserved
//!    ([`bandwidth::reservations`]), its spares chosen
//!    ([`spares::choose`]) and the result scored ([`scoring::score`]). The
//!    best [`max_candidates`](Budget::max_candidates) are kept.
//!
//! 4. **The answer** is the best candidate by [`scoring::better`].
//!
//! # Exact capacities
//!
//! The scope test is a bound: it counts GPUs that are free and not
//! Excluded, and knows nothing of the request's other constraints. The
//! descent therefore decides with exact numbers. The capacity of an NVLink
//! domain is the whole tensor groups [`map_ranks`] can place in it, found
//! by putting every GPU of the domain through [`FilterSet::gpu_ok`]; the
//! capacity of a wider domain is the sum over its children. Capacities
//! are computed when first asked for and remembered until the search
//! ends, so no GPU is checked twice.
//!
//! A scope whose exact capacity reaches `total_gpus` always yields a
//! selection that maps.
//!
//! # Reservations
//!
//! Capacity that Active reservations of other workloads claim is left
//! alone. A domain with such claims is worth what remains after them, and
//! is used in whole children only, so that the mapper cannot take more:
//! children are kept in ID order while they fit what remains, and the
//! others are left out. Every mapped candidate is checked once more, GPU
//! by GPU and spares included, and one that would take claimed capacity
//! is refused with [`ReasonCode::ReservationHeld`].
//!
//! The workload's own reservations never count against it. With a
//! selector that accepts several GPU models, the claims on a domain are
//! counted once, as the largest count on any one accepted model.
//!
//! # The rail test
//!
//! A request pinned to a plane is tested on that plane:
//! [`min_rail_free`] must reach `total_gpus / rails_in(domain).len()`. A
//! request that is not pinned is tested on every plane the domain has:
//! each rail of each plane must have `total_gpus / rails` free GPUs, where
//! `rails` counts the rails of all planes. On a fabric with a single
//! plane the two are the same test. On fabrics where every rail is its
//! own plane, as the HGX and NVL72 generators build them, testing one
//! plane alone would look at one rail and a fraction of the GPUs.
//!
//! Inside an NVLink domain data-parallel peers never reach a NIC, so
//! scopes no wider than one are not tested.
//!
//! # Scopes narrower than an NVLink domain
//!
//! The mapper places ranks by NVLink domain, so a scope at Node or PCIe
//! switch level is searched as the NVLink domain around it. The scope a
//! candidate reports is always the narrowest domain that holds all its
//! ranks.
//!
//! # The budget
//!
//! The [`Meter`] is charged one unit for every domain examined and one
//! for every GPU checked; mapping a selection is charged one unit per
//! rank. When the meter runs out the search stops and returns the best
//! candidate found so far, or a trail ending in
//! [`ReasonCode::TimeBudgetExceeded`] if there is none.
//!
//! # The trail
//!
//! A failed search returns every reason it met: one per scope domain that
//! failed its test, and one per selection that could not be mapped,
//! reserved or spared. The trail is only assembled when the search fails.
//!
//! A trail is a tally, and [`ReasonTrail::push`] looks through it for an
//! entry with the same key, so a trail with an entry for each of ten
//! thousand domains takes a hundred million comparisons to build and
//! tells nobody anything. At each level the first
//! [`MAX_NAMED_DOMAINS`] domains that fail are therefore named, each
//! with a reason of its own, and those after them are counted: one
//! reason per code at that level, with no domain and a count of the
//! domains it stands for. Every domain that fails is in the trail either
//! way, and the counts add up to their number.
//!
//! [`min_rail_free`]: topsched_index::rails::RailIndex::min_rail_free

use topsched_index::{fragmentation, ClusterSnapshot};
use topsched_model::constraints::{IsolationLevel, PlacementBias};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DomainId, GpuId, ReservationId};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::topology::TopologyLevel;
use topsched_perfmodel::estimate::Estimator;
use topsched_perfmodel::PerfContext;
use topsched_topology::Topology;

use crate::candidate::{Candidate, Overlay, RankSlot};
use crate::filters::FilterSet;
use crate::rank_map::affinity::widest_node;
use crate::rank_map::{map_ranks, min_cut, MapScratch, Selection, SelectionPart};
use crate::request::PlacementRequest;
use crate::scoring::weights::Weights;
use crate::scoring::{self, CandidateParts};
use crate::search::beam::Beam;
use crate::search::budget::{Budget, Exhausted, Meter};
use crate::search::{acceptable_models, claimed_by_others, narrowest_scope, own_claims};
use crate::shape_planner::PlacementPlan;
use crate::{bandwidth, malformed, spares, PlacementConfig};

/// The order a selection lists NVLink domains in, and with it the order
/// the mapper fills them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ordering {
    /// The domain that the remaining ranks fit most tightly; when none
    /// holds them all, the largest. Leaves the largest holes whole.
    BestFit,
    /// The lowest ID first.
    FirstFit,
    /// The lowest mean risk of the usable GPUs first.
    LowestRisk,
}

impl Ordering {
    /// Every ordering, in the order the search tries them.
    pub const ALL: [Self; 3] = [Self::BestFit, Self::FirstFit, Self::LowestRisk];
}

/// The most failing scope domains of one level that a trail names one by
/// one; see [the trail](self#the-trail). The rest are counted.
pub const MAX_NAMED_DOMAINS: usize = 64;

/// The detail of the reason that counts the failing domains of a level
/// that are not named.
pub const UNNAMED_DETAIL: &str = "further domains";

/// The most selections one scope yields: one per [`Ordering`].
pub const VARIANTS_PER_SCOPE: usize = Ordering::ALL.len();

/// What ties between candidates of equal score are broken by: the GPUs of
/// the ranks, the spares and the scope, as in [`scoring::better`].
type CandidateKey = (Vec<GpuId>, Vec<GpuId>, DomainId);

/// What the search remembers about one domain. A field is valid when its
/// stamp is the current generation.
#[derive(Clone, Copy, Debug, Default)]
struct Cell {
    capacity_stamp: u32,
    /// GPUs the request can take here, in whole tensor groups, after
    /// reservations.
    capacity: u32,
    /// The same before reservations.
    raw: u32,
    /// GPUs that pass the filters and the isolation.
    usable: u32,
    /// The risk of those GPUs, added up.
    risk: u64,
    reserved_stamp: u32,
    /// GPUs that reservations of other workloads claim here and below.
    reserved: u32,
    /// Left out of its parent to keep the parent within its reservations.
    excluded_stamp: u32,
    /// Already searched as a scope.
    expanded_stamp: u32,
}

/// Per-domain memory of one search, emptied by bumping a generation.
#[derive(Clone, Debug, Default)]
struct Memo {
    generation: u32,
    cells: Vec<Cell>,
}

impl Memo {
    fn begin(&mut self, domains: usize) {
        if self.cells.len() != domains || self.generation == u32::MAX {
            self.cells.clear();
            self.cells.resize(domains, Cell::default());
            self.generation = 0;
        }
        self.generation += 1;
    }

    fn cell(&mut self, domain: DomainId) -> &mut Cell {
        let index = domain.get() as usize;
        match self.cells.get_mut(index) {
            Some(cell) => cell,
            None => panic!("ID {domain} does not belong to this topology"),
        }
    }
}

/// Buffers [`search_role`] reuses from call to call.
///
/// One scratch serves any number of searches on any topology; it grows to
/// the largest it has seen.
#[derive(Clone, Debug)]
pub struct DescentScratch {
    map: MapScratch,
    /// The scopes of the level being tested.
    scopes: Beam<DomainId, DomainId>,
    /// The candidates of the search.
    candidates: Beam<Candidate, CandidateKey>,
    /// The scopes kept, narrowest level first.
    scope_list: Vec<DomainId>,
    /// The GPU models the request accepts, each with its overlay index.
    models: Vec<(GpuModel, u8)>,
    /// The reasons met, in order; turned into a trail if the search fails.
    failures: Vec<Reason>,
    memo: Memo,
    /// Children being put in order: (key, child, capacity).
    stack: Vec<(u64, DomainId, u32)>,
    spares: Vec<GpuId>,
    /// The selections already mapped.
    evaluated: Vec<Selection>,
    /// Domains with reservations that a candidate touches.
    claimed: Vec<DomainId>,
    /// The claims of the workload's own reservations, and of those in
    /// `ignored`.
    own: Vec<(DomainId, u32)>,
    /// Reservations whose claims do not count against the request.
    ignored: Vec<ReservationId>,
}

impl Default for DescentScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl DescentScratch {
    /// Empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            map: MapScratch::new(),
            scopes: Beam::new(0),
            candidates: Beam::new(0),
            scope_list: Vec::new(),
            models: Vec::new(),
            failures: Vec::new(),
            memo: Memo::default(),
            stack: Vec::new(),
            spares: Vec::new(),
            evaluated: Vec::new(),
            claimed: Vec::new(),
            own: Vec::new(),
            ignored: Vec::new(),
        }
    }

    /// Sets the reservations whose claims searches with this scratch
    /// disregard: see
    /// [`Placer::set_ignored_reservations`](crate::search::Placer::set_ignored_reservations).
    pub fn set_ignored_reservations(&mut self, reservations: &[ReservationId]) {
        self.ignored.clear();
        self.ignored.extend_from_slice(reservations);
    }

    /// Readies the buffers for a search on `topology` under `budget`.
    fn begin(&mut self, topology: &Topology, plan: &PlacementPlan, budget: &Budget) {
        // No level has more domains than the topology, and no search more
        // candidates than its scopes times the orderings: widths beyond
        // those would only reserve memory.
        let domains = topology.domain_count();
        let beam_width = (budget.beam_width as usize).min(domains);
        let most_candidates = beam_width
            .saturating_mul(plan.scope_levels.len())
            .saturating_mul(VARIANTS_PER_SCOPE);
        let candidate_width = (budget.max_candidates as usize).min(most_candidates);
        if self.scopes.width() != beam_width {
            self.scopes = Beam::new(beam_width);
        }
        if self.candidates.width() != candidate_width {
            self.candidates = Beam::new(candidate_width);
        }
        self.scopes.clear();
        self.candidates.clear();
        self.scope_list.clear();
        self.failures.clear();
        self.stack.clear();
        self.evaluated.clear();
        self.memo.begin(domains);
    }
}

/// What the counters say about one domain.
#[derive(Clone, Copy, Debug)]
struct Bound {
    /// Free, non-Excluded GPUs of the accepted models, less the overlay's.
    free: u32,
    /// Those in whole groups, before the overlay's are taken off.
    groups: u32,
    /// Those in whole groups, less the overlay's.
    placeable: u32,
    /// What reservations of other workloads claim.
    reserved: u32,
}

impl Bound {
    /// What the request may count on.
    fn usable(&self) -> u32 {
        self.placeable.saturating_sub(self.reserved)
    }
}

/// The inputs of a search and the memory of what it has worked out.
struct Walk<'a> {
    snapshot: &'a ClusterSnapshot,
    topology: &'a Topology,
    overlay: &'a Overlay,
    filters: &'a FilterSet,
    plan: &'a PlacementPlan,
    request: &'a PlacementRequest,
    models: &'a [(GpuModel, u8)],
    /// The claims of the workload's own reservations.
    own: &'a [(DomainId, u32)],
    spread: bool,
    memo: &'a mut Memo,
    stack: &'a mut Vec<(u64, DomainId, u32)>,
    meter: &'a mut Meter,
}

impl Walk<'_> {
    #[track_caller]
    fn level(&self, domain: DomainId) -> TopologyLevel {
        match self.topology.domain(domain) {
            Some(found) => found.level(),
            None => panic!("ID {domain} does not belong to this topology"),
        }
    }

    /// GPUs that reservations of other workloads claim in `domain` and
    /// below it.
    fn reserved(&mut self, domain: DomainId) -> u32 {
        let generation = self.memo.generation;
        let cell = *self.memo.cell(domain);
        if cell.reserved_stamp == generation {
            return cell.reserved;
        }
        let reserved = claimed_by_others(self.snapshot, self.models, self.own, domain);
        let cell = self.memo.cell(domain);
        cell.reserved_stamp = generation;
        cell.reserved = reserved;
        reserved
    }

    /// Free GPUs of the accepted models in `domain`, less the overlay's.
    fn free(&self, domain: DomainId) -> u32 {
        let capacity = self.snapshot.capacity();
        let (mut free, mut taken) = (0u32, 0u32);
        for (model, index) in self.models {
            free = free.saturating_add(capacity.free(domain, model));
            taken = taken.saturating_add(self.overlay.taken_in_idx(domain, *index));
        }
        free.saturating_sub(taken)
    }

    /// The GPUs the request may take in `domain` without touching what
    /// other workloads reserved there: `u32::MAX` if nothing is reserved.
    fn availability(&mut self, domain: DomainId) -> u32 {
        match self.reserved(domain) {
            0 => u32::MAX,
            reserved => self.free(domain).saturating_sub(reserved),
        }
    }

    /// The cheap bound on what `domain` can hold. Looks at no GPU.
    fn bound(&mut self, domain: DomainId) -> Bound {
        let capacity = self.snapshot.capacity();
        let tp = self.plan.required_group;
        let (mut free, mut groups, mut taken) = (0u32, 0u32, 0u32);
        for (model, index) in self.models {
            free = free.saturating_add(capacity.free(domain, model));
            groups = groups.saturating_add(fragmentation::placeable(
                self.topology,
                capacity,
                domain,
                model,
                tp,
            ));
            taken = taken.saturating_add(self.overlay.taken_in_idx(domain, *index));
        }
        Bound {
            free: free.saturating_sub(taken),
            groups,
            placeable: groups.saturating_sub(taken),
            reserved: self.reserved(domain),
        }
    }

    /// The [rail test](self#the-rail-test).
    fn rails_ok(&self, domain: DomainId) -> bool {
        let rails = self.snapshot.rails();
        let total = self.plan.total_gpus;
        let count = |plane| u32::try_from(rails.rails_in(domain, plane).len()).unwrap_or(u32::MAX);
        match self.filters.plane() {
            Some(plane) => {
                let present = count(plane);
                present > 0 && rails.min_rail_free(domain, plane) >= total / present
            }
            None => {
                let present = rails
                    .planes_in(domain)
                    .fold(0u32, |sum, plane| sum.saturating_add(count(plane)));
                present > 0
                    && rails
                        .planes_in(domain)
                        .all(|plane| rails.min_rail_free(domain, plane) >= total / present)
            }
        }
    }

    /// Tests `domain` as a scope. Returns its slack, or why it fails.
    fn scope_check(&mut self, domain: DomainId, level: TopologyLevel) -> Result<u32, Reason> {
        let total = self.plan.total_gpus;
        let fails = |code| Reason::new(code).at_level(level).in_domain(domain);
        self.filters
            .domain_admissible(self.topology, domain)
            .map_err(fails)?;
        let bound = self.bound(domain);
        if bound.usable() < total {
            let code = if bound.placeable >= total {
                ReasonCode::ReservationHeld
            } else if bound.free >= total {
                // Enough GPUs, but not in whole groups.
                ReasonCode::NoNvlinkDomainFits
            } else {
                ReasonCode::InsufficientCapacity
            };
            return Err(fails(code));
        }
        // A reservation on a domain around this one counts against it too.
        for wider in TopologyLevel::ALL {
            if wider >= level {
                break;
            }
            let around = self.topology.ancestor(domain, wider);
            if around.is_some_and(|around| self.availability(around) < total) {
                return Err(fails(ReasonCode::ReservationHeld));
            }
        }
        if self.plan.rail_aligned && level < TopologyLevel::NvlinkDomain && !self.rails_ok(domain) {
            return Err(fails(ReasonCode::RailAlignmentImpossible));
        }
        Ok(bound.usable() - total)
    }

    fn is_excluded(&mut self, domain: DomainId) -> bool {
        let generation = self.memo.generation;
        self.memo.cell(domain).excluded_stamp == generation
    }

    /// The exact number of GPUs the request can take in `domain`, in
    /// whole tensor groups. See
    /// [the module documentation](self#exact-capacities).
    fn capacity(&mut self, domain: DomainId) -> Result<u32, Exhausted> {
        let generation = self.memo.generation;
        let known = *self.memo.cell(domain);
        if known.capacity_stamp == generation {
            return Ok(known.capacity);
        }
        let topology = self.topology;
        let level = self.level(domain);
        let (raw, usable, risk) = match level.cmp(&TopologyLevel::NvlinkDomain) {
            std::cmp::Ordering::Equal => {
                let gpus = topology.gpus_in(domain).len() as u64;
                self.meter.charge(gpus.saturating_add(1))?;
                self.measure(domain)
            }
            // Narrower than an NVLink domain: the mapper cannot be told to
            // stay inside it.
            std::cmp::Ordering::Greater => (0, 0, 0),
            std::cmp::Ordering::Less => {
                self.meter.charge(1)?;
                let (mut raw, mut usable, mut risk) = (0u32, 0u32, 0u64);
                // A subtree without one whole free group has nothing to
                // count.
                if self.bound(domain).groups > 0 {
                    for &child in topology.children(domain) {
                        raw = raw.saturating_add(self.capacity(child)?);
                        let cell = *self.memo.cell(child);
                        usable = usable.saturating_add(cell.usable);
                        risk = risk.saturating_add(cell.risk);
                    }
                }
                (raw, usable, risk)
            }
        };

        // Stay within what other workloads' reservations leave, using
        // whole children only: the mapper fills what it is given.
        let allowed = self.availability(domain);
        let mut capacity = raw;
        if raw > allowed {
            capacity = 0;
            if level < TopologyLevel::NvlinkDomain {
                for &child in topology.children(domain) {
                    let cell = self.memo.cell(child);
                    if cell.capacity_stamp != generation {
                        continue;
                    }
                    match capacity.checked_add(cell.capacity) {
                        Some(sum) if sum <= allowed => capacity = sum,
                        _ => cell.excluded_stamp = generation,
                    }
                }
            }
        }

        let cell = self.memo.cell(domain);
        cell.capacity_stamp = generation;
        cell.capacity = capacity;
        cell.raw = raw;
        cell.usable = usable;
        cell.risk = risk;
        Ok(capacity)
    }

    /// Checks every GPU of an NVLink domain: the GPUs the mapper can
    /// place in whole tensor groups, the usable GPUs and their risk.
    fn measure(&self, domain: DomainId) -> (u32, u32, u64) {
        let (snapshot, overlay, filters) = (self.snapshot, self.overlay, self.filters);
        let topology = self.topology;
        let tp = self.plan.required_group;
        let isolation = filters.isolation();
        if isolation == IsolationLevel::ExclusiveNvlinkDomain
            && !filters.isolation_ok(snapshot, overlay, domain)
        {
            return (0, 0, 0);
        }
        // Groups that fit a node are carved node by node, as the mapper
        // carves them.
        let per_node = tp as usize <= widest_node(topology, domain);
        let (mut groups, mut usable, mut risk) = (0u32, 0u32, 0u64);
        for &id in topology.nodes_in(domain) {
            let Some(node) = topology.node(id) else {
                continue;
            };
            if isolation == IsolationLevel::ExclusiveNode
                && !filters.isolation_ok(snapshot, overlay, node.domain())
            {
                continue;
            }
            let mut on_node = 0u32;
            for &gpu in node.gpus() {
                if filters.gpu_ok(snapshot, overlay, gpu).is_ok() {
                    on_node += 1;
                    risk += u64::from(snapshot.gpu_health(gpu).1.get());
                }
            }
            usable += on_node;
            if per_node {
                groups += on_node / tp;
            }
        }
        if !per_node {
            groups = usable / tp;
        }
        (groups * tp, usable, risk)
    }

    /// The mean risk of the usable GPUs of a domain whose capacity is
    /// known, in thousandths of a risk point.
    fn mean_risk(&mut self, domain: DomainId) -> u64 {
        let cell = *self.memo.cell(domain);
        cell.risk.saturating_mul(1_000) / u64::from(cell.usable.max(1))
    }

    /// What `ordering` sorts a child of known capacity by.
    fn order_key(&mut self, child: DomainId, capacity: u32, ordering: Ordering) -> u64 {
        match ordering {
            Ordering::BestFit => u64::from(capacity),
            Ordering::FirstFit => 0,
            Ordering::LowestRisk => self.mean_risk(child),
        }
    }

    /// The child of `at` to descend into alone: one that can hold the
    /// whole request, if there is one.
    ///
    /// Children are first sifted with the cheap bound. Of those that pass,
    /// an NVLink domain is chosen by the `ordering`; a wider child by the
    /// bias, the least slack first when packing and the most when
    /// spreading, except that first fit takes the lowest ID. The first
    /// whose exact capacity holds the request is the answer.
    fn child_that_holds(
        &mut self,
        at: DomainId,
        ordering: Ordering,
    ) -> Result<Option<DomainId>, Exhausted> {
        let total = self.plan.total_gpus;
        let topology = self.topology;
        // Reservations on `at` may leave some of its children out.
        if self.reserved(at) > 0 {
            self.capacity(at)?;
        }
        let base = self.stack.len();
        for &child in topology.children(at) {
            if self.is_excluded(child) {
                continue;
            }
            self.meter.charge(1)?;
            let bound = self.bound(child).usable();
            if bound < total {
                continue;
            }
            let key = if self.level(child) == TopologyLevel::NvlinkDomain {
                let capacity = self.capacity(child)?;
                if capacity < total {
                    continue;
                }
                self.order_key(child, capacity, ordering)
            } else {
                match ordering {
                    Ordering::FirstFit => 0,
                    _ if self.spread => u64::from(u32::MAX - bound),
                    _ => u64::from(bound),
                }
            };
            self.stack.push((key, child, bound));
        }
        self.stack[base..].sort_unstable_by_key(|&(key, child, _)| (key, child));
        let mut found = None;
        for index in base..self.stack.len() {
            let child = self.stack[index].1;
            if self.capacity(child)? >= total {
                found = Some(child);
                break;
            }
        }
        self.stack.truncate(base);
        Ok(found)
    }

    /// Appends to `out` the NVLink domains under `domain` that are to
    /// hold `demand` GPUs, in the order to fill them.
    ///
    /// The order is hierarchical: the children of `domain` are put in the
    /// `ordering`'s order, and each is given as much of the demand as it
    /// can hold before the next is opened, so the ranks stay together as
    /// far down the topology as they can. `demand` must not exceed the
    /// domain's capacity.
    fn order(
        &mut self,
        domain: DomainId,
        mut demand: u32,
        ordering: Ordering,
        out: &mut Vec<DomainId>,
    ) -> Result<(), Exhausted> {
        if self.level(domain) >= TopologyLevel::NvlinkDomain {
            out.push(domain);
            return Ok(());
        }
        let topology = self.topology;
        let base = self.stack.len();
        for &child in topology.children(domain) {
            if self.is_excluded(child) {
                continue;
            }
            let capacity = self.capacity(child)?;
            if capacity > 0 {
                let key = self.order_key(child, capacity, ordering);
                self.stack.push((key, child, capacity));
            }
        }
        self.stack[base..].sort_unstable_by_key(|&(key, child, _)| (key, child));
        let mut end = self.stack.len();
        if ordering == Ordering::BestFit {
            // Sorted by capacity: the tightest child that holds all that
            // is left, or else the largest.
            while demand > 0 && end > base {
                let fit = base + self.stack[base..end].partition_point(|&(_, _, c)| c < demand);
                if fit < end {
                    let child = self.stack[fit].1;
                    self.order(child, demand, ordering, out)?;
                    demand = 0;
                } else {
                    end -= 1;
                    let (_, child, capacity) = self.stack[end];
                    self.order(child, capacity, ordering, out)?;
                    demand -= capacity;
                }
            }
        } else {
            for index in base..end {
                if demand == 0 {
                    break;
                }
                let (_, child, capacity) = self.stack[index];
                let share = capacity.min(demand);
                self.order(child, share, ordering, out)?;
                demand -= share;
            }
        }
        self.stack.truncate(base);
        Ok(())
    }

    /// Why a scope whose bound was enough cannot hold the request.
    fn shortfall(&mut self, scope: DomainId) -> Reason {
        let (total, tp) = (self.plan.total_gpus, self.plan.required_group);
        let cell = *self.memo.cell(scope);
        let code = if cell.raw >= total {
            ReasonCode::ReservationHeld
        } else if cell.usable >= total {
            ReasonCode::NoNvlinkDomainFits
        } else {
            ReasonCode::InsufficientCapacity
        };
        Reason::new(code)
            .at_level(self.level(scope))
            .in_domain(scope)
            .with_detail(format!(
                "{} of {total} GPUs can be placed in groups of {tp}",
                cell.capacity
            ))
    }

    /// Builds the selection of `scope` for `ordering`, or says why the
    /// scope cannot hold the request. See
    /// [the module documentation](self#the-algorithm), step 2.
    fn build(
        &mut self,
        scope: DomainId,
        ordering: Ordering,
    ) -> Result<Result<Selection, Reason>, Exhausted> {
        let total = self.plan.total_gpus;
        let topology = self.topology;
        let mut at = scope;
        while self.level(at) < TopologyLevel::NvlinkDomain {
            match self.child_that_holds(at, ordering)? {
                Some(child) => at = child,
                None => break,
            }
        }
        // Below the scope this is known to hold; for the scope itself it
        // is the first exact look.
        if self.capacity(at)? < total {
            return Ok(Err(self.shortfall(at)));
        }

        let mut parts = Vec::new();
        let children = topology.children(at);
        let splits = self.level(at) < TopologyLevel::NvlinkDomain
            && children
                .iter()
                .any(|&child| self.level(child) < TopologyLevel::NvlinkDomain);
        if splits {
            let mut room = Vec::with_capacity(children.len());
            for &child in children {
                if self.is_excluded(child) {
                    continue;
                }
                let capacity = self.capacity(child)?;
                if capacity > 0 {
                    room.push((child, capacity));
                }
            }
            // If no dimension can be cut into blocks that fit, the domain
            // is filled as a whole instead.
            if let Ok(assignment) = min_cut::split(self.plan, &self.request.shape, &room) {
                for (child, ranks) in assignment {
                    let mut nvlink_domains = Vec::new();
                    // A part never holds more ranks than the role set.
                    self.order(child, ranks.len() as u32, ordering, &mut nvlink_domains)?;
                    parts.push(SelectionPart {
                        child,
                        nvlink_domains,
                        ranks,
                    });
                }
            }
        }
        if parts.is_empty() {
            let mut nvlink_domains = Vec::new();
            self.order(at, total, ordering, &mut nvlink_domains)?;
            parts.push(SelectionPart {
                child: at,
                nvlink_domains,
                ranks: (0..total).collect(),
            });
        }
        Ok(Ok(Selection { scope, parts }))
    }

    /// A domain whose reservations the GPUs of a mapped candidate would
    /// break, if there is one.
    fn reservation_conflict(
        &mut self,
        slots: &[RankSlot],
        spares: &[GpuId],
        touched: &mut Vec<DomainId>,
    ) -> Option<DomainId> {
        // A claim anywhere shows at the root.
        if self.reserved(self.topology.root()) == 0 {
            return None;
        }
        touched.clear();
        let gpus = slots
            .iter()
            .map(|slot| slot.gpu)
            .chain(spares.iter().copied());
        for gpu in gpus {
            for level in TopologyLevel::ALL {
                if let Some(domain) = self.topology.gpu_ancestor(gpu, level) {
                    if self.reserved(domain) > 0 {
                        touched.push(domain);
                    }
                }
            }
        }
        touched.sort_unstable();
        touched
            .chunk_by(|a, b| a == b)
            .find(|run| run.len() as u64 > u64::from(self.availability(run[0])))
            .map(|run| run[0])
    }
}

/// Finds the best candidate for one role set.
///
/// See the [module documentation](self) for the algorithm.
///
/// * `overlay` holds what was taken before this role set: by earlier
///   role sets of the same gang, or by workloads placed earlier in the
///   cycle. Nothing is added to it.
/// * `plan` and `filters` must have been made for `request` on the
///   snapshot's topology, and `ctx` must describe that topology.
/// * `meter` is charged for the work done; see
///   [the budget](self#the-budget). One meter may serve several role
///   sets.
/// * With an `estimator` and a Perf weight above zero, candidates are
///   also scored by their estimated step time.
///
/// # Errors
///
/// A [`ReasonTrail`] with every reason the search met: see
/// [the trail](self#the-trail). It is never empty, and ends in
/// [`ReasonCode::TimeBudgetExceeded`] if the meter ran out before a
/// candidate was found. A plan that does not match the request is a bug
/// in the caller, reported as [`ReasonCode::ConstraintUnsatisfiable`]
/// with a detail that starts `malformed input`.
///
/// # Panics
///
/// Panics if the filter set, the overlay or the context was made for a
/// different topology than the snapshot's.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn search_role(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    filters: &FilterSet,
    plan: &PlacementPlan,
    request: &PlacementRequest,
    config: &PlacementConfig,
    weights: &Weights,
    budget: &Budget,
    meter: &mut Meter,
    ctx: &PerfContext,
    mut estimator: Option<&mut Estimator<'_>>,
    scratch: &mut DescentScratch,
) -> Result<Candidate, ReasonTrail> {
    let topology: &Topology = snapshot.topology();
    let (total, tp) = (plan.total_gpus, plan.required_group);
    if tp == 0
        || total == 0
        || request.shape.tp() != tp
        || request.shape.world_size() != total
        || request.total_gpus != total
    {
        let reason = malformed(format!(
            "the plan ({total} GPUs in groups of {tp}) does not match the request of role {}",
            request.role
        ));
        return Err(ReasonTrail::from(vec![reason]));
    }

    scratch.begin(topology, plan, budget);
    acceptable_models(topology, overlay, request, &mut scratch.models);
    own_claims(
        snapshot,
        &request.workload,
        &scratch.ignored,
        &mut scratch.own,
    );
    let DescentScratch {
        map,
        scopes,
        candidates,
        scope_list,
        models,
        failures,
        memo,
        stack,
        spares,
        evaluated,
        claimed,
        own,
        ignored: _,
    } = scratch;
    let spread = request.preferences.bias == PlacementBias::Spread;
    let mut walk = Walk {
        snapshot,
        topology,
        overlay,
        filters,
        plan,
        request,
        models,
        own,
        spread,
        memo,
        stack,
        meter,
    };

    let mut run = || -> Result<(), Exhausted> {
        // 1. The scopes worth searching, level by level.
        for &level in &plan.scope_levels {
            scopes.clear();
            let mut named = 0usize;
            // The failures past the named ones, by code.
            let mut unnamed: Vec<(ReasonCode, u32)> = Vec::new();
            let mut out_of_budget = false;
            for &domain in topology.domains_at(level) {
                if walk.meter.charge(1).is_err() {
                    out_of_budget = true;
                    break;
                }
                match walk.scope_check(domain, level) {
                    Ok(slack) => {
                        let cost = if spread { u32::MAX - slack } else { slack };
                        scopes.push(u64::from(cost), domain, domain);
                    }
                    Err(reason) if named < MAX_NAMED_DOMAINS => {
                        named += 1;
                        failures.push(reason);
                    }
                    Err(reason) => {
                        match unnamed.iter_mut().find(|(code, _)| *code == reason.code) {
                            Some((_, count)) => *count = count.saturating_add(1),
                            None => unnamed.push((reason.code, 1)),
                        }
                    }
                }
            }
            failures.extend(unnamed.into_iter().map(|(code, count)| {
                Reason::new(code)
                    .at_level(level)
                    .with_count(count)
                    .with_detail(UNNAMED_DETAIL)
            }));
            scope_list.extend(scopes.drain_sorted());
            if out_of_budget {
                return Err(Exhausted);
            }
        }

        // 2 and 3. Selections for each scope, and a candidate for each.
        for &listed in scope_list.iter() {
            let scope = if walk.level(listed) > TopologyLevel::NvlinkDomain {
                match topology.ancestor(listed, TopologyLevel::NvlinkDomain) {
                    Some(around) => around,
                    None => continue,
                }
            } else {
                listed
            };
            let generation = walk.memo.generation;
            let cell = walk.memo.cell(scope);
            if cell.expanded_stamp == generation {
                continue;
            }
            cell.expanded_stamp = generation;

            for ordering in Ordering::ALL {
                let selection = match walk.build(scope, ordering)? {
                    Ok(selection) => selection,
                    Err(reason) => {
                        // No ordering changes what a scope can hold.
                        failures.push(reason);
                        break;
                    }
                };
                if evaluated.iter().any(|seen| seen.parts == selection.parts) {
                    continue;
                }
                walk.meter.charge(u64::from(total))?;
                let mapped = map_ranks(
                    snapshot,
                    overlay,
                    filters,
                    plan,
                    &request.shape,
                    request,
                    &selection,
                    map,
                );
                evaluated.push(selection);
                let slots = match mapped {
                    Ok(slots) => slots,
                    Err(reason) => {
                        failures.push(reason);
                        continue;
                    }
                };
                let held = match bandwidth::reservations(
                    snapshot,
                    overlay,
                    plan,
                    &request.shape,
                    request,
                    &slots,
                    config,
                ) {
                    Ok(held) => held,
                    Err(reason) => {
                        failures.push(reason);
                        continue;
                    }
                };
                spares.clear();
                if let Err(reason) = spares::choose(
                    snapshot,
                    overlay,
                    filters,
                    plan,
                    &slots,
                    request.spares,
                    spares,
                ) {
                    failures.push(reason);
                    continue;
                }
                if let Some(domain) = walk.reservation_conflict(&slots, spares, claimed) {
                    failures.push(
                        Reason::new(ReasonCode::ReservationHeld)
                            .at_level(walk.level(domain))
                            .in_domain(domain),
                    );
                    continue;
                }

                let breakdown = scoring::score(
                    ctx,
                    snapshot,
                    overlay,
                    plan,
                    &request.shape,
                    request,
                    &CandidateParts {
                        ranks: &slots,
                        spares,
                    },
                    weights,
                    &[],
                    estimator.as_deref_mut(),
                );
                let cost = breakdown.total;
                if candidates.is_full() && candidates.worst_cost().is_some_and(|worst| cost > worst)
                {
                    continue;
                }
                let scope = narrowest_scope(topology, &slots);
                let mut spare_key = spares.clone();
                spare_key.sort_unstable();
                let key: CandidateKey = (
                    slots.iter().map(|slot| slot.gpu).collect(),
                    spare_key,
                    scope,
                );
                // Two selections can come to the same GPUs.
                if candidates.contains(cost, &key) || !candidates.accepts(cost, &key) {
                    continue;
                }
                match Candidate::new(
                    topology,
                    request.role.as_str(),
                    scope,
                    slots,
                    held,
                    spares.clone(),
                    breakdown,
                ) {
                    Ok(candidate) => {
                        candidates.push(cost, key, candidate);
                    }
                    Err(error) => failures.push(malformed(error.to_string()).in_domain(scope)),
                }
            }
        }
        Ok(())
    };
    let exhausted = run().is_err();

    // 4. The best by `better`, which is also the beam's order.
    if let Some(best) = candidates.drain_sorted().min_by(scoring::better) {
        failures.clear();
        evaluated.clear();
        return Ok(best);
    }
    evaluated.clear();
    let mut trail: ReasonTrail = failures.drain(..).collect();
    if exhausted {
        trail.push(
            Reason::new(ReasonCode::from(Exhausted)).with_detail(format!(
                "the search for role {} spent its {} expansions",
                request.role,
                walk.meter.limit()
            )),
        );
    }
    if trail.is_empty() {
        trail.push(Reason::new(ReasonCode::InsufficientCapacity));
    }
    Err(trail)
}
