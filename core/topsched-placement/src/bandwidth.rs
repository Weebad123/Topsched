//! Bandwidth to reserve for a mapped role set.
//!
//! Ranks under one leaf switch talk through it and need no reservation.
//! Traffic that leaves a Leaf-level domain goes over that domain's
//! uplinks, which are shared, so bandwidth is reserved on them.
//!
//! # The rule
//!
//! For each Leaf-level domain `D` that the ranks touch:
//!
//! 1. `crossing(D)` is the ranks in `D` that have a group peer outside
//!    `D`, in any dimension that moves data (`bytes_per_step > 0`). A rank
//!    counts once however many dimensions take it outside: it has one
//!    NIC.
//! 2. `demand(D)` is the NIC bandwidth of those ranks, added up, times
//!    `cross_domain_share_bp / 10 000`, rounded down. A rank with no NIC
//!    adds nothing.
//! 3. The demand is spread evenly over the uplinks of `D`
//!    ([`Topology::uplinks`]), each taking `demand / uplinks`, rounded up.
//!    Uplinks whose health is Excluded carry nothing and are left out.
//! 4. Each link must have room: its share may not exceed its
//!    [`headroom`](ClusterSnapshot::headroom) less what the overlay has
//!    already spoken for on it.
//!
//! A link that leaves two of the domains gets both shares, as one
//! reservation.
//!
//! [`Topology::uplinks`]: topsched_topology::Topology::uplinks

use topsched_index::ClusterSnapshot;
use topsched_model::allocation::BandwidthReservation;
use topsched_model::health::Placeability;
use topsched_model::ids::{DomainId, LinkId};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::shape::ParallelismShape;
use topsched_model::topology::{Endpoint, TopologyLevel};
use topsched_topology::Topology;

use crate::candidate::{Overlay, RankSlot};
use crate::rank_map::Axis;
use crate::request::PlacementRequest;
use crate::shape_planner::PlacementPlan;
use crate::{malformed, PlacementConfig, FULL_SHARE_BP};

/// The Leaf-level domain an endpoint of a link is in, if any.
fn leaf_of(topology: &Topology, endpoint: Endpoint) -> Option<DomainId> {
    let home = match endpoint {
        Endpoint::Gpu(id) => topology.node(topology.gpu(id)?.node)?.domain(),
        Endpoint::Nic(id) => topology.node(topology.nic(id)?.node())?.domain(),
        Endpoint::Switch(id) => topology.switch(id)?.domain,
    };
    topology.ancestor(home, TopologyLevel::Leaf)
}

/// The reservations the mapped ranks of one role set need. See the
/// [module documentation](self) for the rule.
///
/// `ranks` is the role set's slots in rank order, as
/// [`map_ranks`](crate::rank_map::map_ranks) returns them. The result is
/// sorted by link, one reservation per link, and is empty when no group
/// leaves its Leaf-level domain. Neither the snapshot nor the overlay is
/// changed.
///
/// Takes time proportional to the ranks and, when anything crosses, to
/// the links of the topology.
///
/// # Errors
///
/// * [`ReasonCode::BandwidthExceeded`], at Leaf level and naming the
///   domain `D`, if one of its uplinks lacks room for its share, or if
///   `D` has demand and no usable uplink. When several domains fail, the
///   one with the lowest ID is named.
/// * [`ReasonCode::ConstraintUnsatisfiable`] with a detail starting
///   `malformed input` if `ranks` is not `plan.total_gpus` slots or the
///   plan does not match the shape: a bug in the caller.
///
/// # Panics
///
/// Panics if a slot names a GPU or NIC that is not from the snapshot's
/// topology.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn reservations(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    req: &PlacementRequest,
    ranks: &[RankSlot],
    config: &PlacementConfig,
) -> Result<Vec<BandwidthReservation>, Reason> {
    let topology = snapshot.topology();
    let world = plan.total_gpus;
    if ranks.len() != world as usize || shape.world_size() != world {
        return Err(malformed(format!(
            "{} rank slots for a plan of {world} GPUs",
            ranks.len()
        )));
    }

    // 1. Which ranks have a peer outside their Leaf-level domain.
    let leaf: Vec<Option<DomainId>> = ranks
        .iter()
        .map(|slot| topology.gpu_ancestor(slot.gpu, TopologyLevel::Leaf))
        .collect();
    let mut crossing = vec![false; ranks.len()];
    let mut any = false;
    for (&dim, entry) in req.comm.entries() {
        let axis = Axis::of(shape, dim);
        if entry.bytes_per_step == 0 || axis.size() < 2 {
            continue;
        }
        for start in axis.group_starts(world) {
            let home = leaf[start as usize];
            let members = || (0..axis.size()).map(|k| axis.member(start, k) as usize);
            if members().any(|rank| leaf[rank] != home) {
                members().for_each(|rank| crossing[rank] = true);
                any = true;
            }
        }
    }
    if !any {
        return Ok(Vec::new());
    }

    // 2. Demand per domain, sorted by domain.
    let mut demand: Vec<(DomainId, u128)> = Vec::new();
    for ((slot, &home), _) in ranks.iter().zip(&leaf).zip(&crossing).filter(|(_, &c)| c) {
        let Some(home) = home else { continue };
        let mbps = slot.nic.map_or(0, |id| match topology.nic(id) {
            Some(nic) => u128::from(nic.bandwidth_mbps()),
            None => panic!("ID {id} does not belong to this topology"),
        });
        demand.push((home, mbps));
    }
    demand.sort_unstable_by_key(|&(domain, _)| domain);
    demand.dedup_by(|next, kept| {
        let same = next.0 == kept.0;
        if same {
            kept.1 += next.1;
        }
        same
    });
    for (_, mbps) in &mut demand {
        *mbps = *mbps * u128::from(config.cross_domain_share_bp) / u128::from(FULL_SHARE_BP);
    }
    demand.retain(|&(_, mbps)| mbps > 0);

    // 3. The usable uplinks of those domains, in one pass over the links:
    //    a link leaves a domain if exactly one of its ends is inside.
    let slot_of = |domain: Option<DomainId>| {
        demand
            .binary_search_by_key(&domain?, |&(domain, _)| domain)
            .ok()
    };
    let health = snapshot.health();
    let mut uplinks: Vec<(usize, LinkId)> = Vec::new();
    for link in topology.links() {
        let (a, b) = (leaf_of(topology, link.a()), leaf_of(topology, link.b()));
        if a == b || health.link(link.id()).0 == Placeability::Excluded {
            continue;
        }
        uplinks.extend(
            [a, b]
                .into_iter()
                .filter_map(slot_of)
                .map(|i| (i, link.id())),
        );
    }
    uplinks.sort_unstable();

    // Shares per link, each remembering the domain it is for.
    let exceeded = |domain: DomainId, detail: String| {
        Reason::new(ReasonCode::BandwidthExceeded)
            .at_level(TopologyLevel::Leaf)
            .in_domain(domain)
            .with_detail(detail)
    };
    let mut shares: Vec<(LinkId, DomainId, u128)> = Vec::with_capacity(uplinks.len());
    let mut rest = uplinks.as_slice();
    for (index, &(domain, mbps)) in demand.iter().enumerate() {
        let count = rest.iter().take_while(|&&(i, _)| i == index).count();
        let (own, later) = rest.split_at(count);
        rest = later;
        if own.is_empty() {
            return Err(exceeded(
                domain,
                format!("{mbps} Mbps to carry and no usable uplink"),
            ));
        }
        let share = mbps.div_ceil(own.len() as u128);
        shares.extend(own.iter().map(|&(_, link)| (link, domain, share)));
    }
    shares.sort_unstable();

    // 4. One reservation per link, if every link has room.
    let mut out = Vec::with_capacity(shares.len());
    let mut failed: Option<(DomainId, String)> = None;
    for run in shares.chunk_by(|a, b| a.0 == b.0) {
        let link = run[0].0;
        let needed: u128 = run.iter().map(|&(_, _, share)| share).sum();
        let room = snapshot
            .headroom(link)
            .saturating_sub(overlay.extra_mbps(link));
        match u64::try_from(needed) {
            Ok(mbps) if mbps <= room => {
                // Shares are never zero, so the constructor accepts them.
                out.extend(BandwidthReservation::new(link, mbps).ok());
            }
            _ => {
                // A run is sorted by domain, so its first is its lowest.
                let domain = run[0].1;
                if failed.as_ref().is_none_or(|(worst, _)| domain < *worst) {
                    failed = Some((
                        domain,
                        format!("link {link} needs {needed} Mbps and has {room} Mbps of room"),
                    ));
                }
            }
        }
    }
    match failed {
        Some((domain, detail)) => Err(exceeded(domain, detail)),
        None => Ok(out),
    }
}
