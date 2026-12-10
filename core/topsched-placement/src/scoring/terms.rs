//! The terms of a candidate's score.
//!
//! Every term is a cost: a `u64`, never negative, where lower is better.
//! Each function here computes one term on its own, so it can be read and
//! tested alone; [`score`](crate::scoring::score) combines them.
//!
//! `ranks` is always one role set's slots in rank order (`ranks[i]` is
//! local rank `i`), as [`map_ranks`](crate::rank_map::map_ranks) returns
//! them, and groups are those of the
//! [standard rank layout](crate::rank_map#the-standard-rank-layout).
//!
//! # Traffic shares
//!
//! Hops and OversubCrossings weigh each parallelism dimension by its
//! share of the job's traffic. The dimensions that count are those with a
//! profile entry of more than zero bytes per step and a degree above 1;
//! a dimension's share is its bytes over the bytes of all of them.
//!
//! # Units
//!
//! | Term | Unit |
//! | --- | --- |
//! | [`hops`] | Thousandths of a switch hop. |
//! | [`oversub_crossings`] | Thousandths of a crossing group. |
//! | [`fragmentation`] | 1 000 per NVLink domain broken, 1 per GPU stranded. |
//! | [`health_risk`] | Risk points, 0 to 1 000 per device. |
//! | [`rail_misalignment`] | Basis points of data-parallel pairs off their rail. |
//! | [`spread`] | 1 000 per sibling replica in the same leaf domain, 100 more if in the same NVLink domain. |
//! | [`perf`] | Microseconds of communication per step. |

use topsched_index::ClusterSnapshot;
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::shape::{Collective, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::WorkloadKind;
use topsched_perfmodel::estimate::Estimator;
use topsched_perfmodel::PerfContext;
use topsched_topology::Topology;

use crate::candidate::{Overlay, RankSlot};
use crate::rank_map::rail_align::rail_alignment_bp;
use crate::rank_map::{min_cut, Axis};
use crate::request::PlacementRequest;
use crate::shape_planner::PlacementPlan;
use crate::FULL_SHARE_BP;

/// The hops a pair of GPUs that cannot reach each other is charged: more
/// than any real path, which is at most 254 switches long.
pub const UNREACHABLE_HOPS: u64 = 255;

/// What [`fragmentation`] charges for each fully free NVLink domain a
/// candidate breaks.
pub const BROKEN_DOMAIN_COST: u64 = 1_000;

/// Thousandths per unit, for the terms measured in thousandths.
const MILLI: u128 = 1_000;

fn saturate(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// The dimensions that carry traffic, each with its collective and bytes
/// per step, and the bytes of all of them together.
fn traffic<'a>(
    shape: &'a ParallelismShape,
    comm: &'a CommProfile,
) -> (
    impl Iterator<Item = (ParallelDim, Collective, u64)> + 'a,
    u128,
) {
    let dims = move || {
        comm.entries()
            .iter()
            .filter(|(&dim, entry)| entry.bytes_per_step > 0 && Axis::of(shape, dim).size() > 1)
            .map(|(&dim, entry)| (dim, entry.collective, entry.bytes_per_step))
    };
    let total = dims().map(|(_, _, bytes)| u128::from(bytes)).sum();
    (dims(), total)
}

/// Hops: how many switches the job's traffic passes through.
///
/// For each dimension that carries traffic, the mean number of fabric
/// switches between neighbouring ranks of its groups, in thousandths of a
/// hop, weighted by the dimension's share of the bytes. Neighbours are
/// ring neighbours, the last rank of a group wrapping round to the first;
/// for a point-to-point dimension they are consecutive ranks only, as
/// stage `k` talks to stage `k + 1`.
///
/// The hops between two GPUs are those of
/// [`Topology::network_hops`], read from the performance context: 0 in
/// one NVLink domain, 1 under one leaf switch, and so on. A pair that
/// cannot reach each other, or that has a rank missing from `ranks`, is
/// charged [`UNREACHABLE_HOPS`]. Each dimension's weighted mean rounds
/// down. Zero when nothing carries traffic.
#[must_use]
pub fn hops(
    ctx: &PerfContext,
    shape: &ParallelismShape,
    comm: &CommProfile,
    ranks: &[RankSlot],
) -> u64 {
    let (dims, total_bytes) = traffic(shape, comm);
    let world = shape.world_size();
    let mut term = 0u128;
    for (dim, collective, bytes) in dims {
        let wrap = collective != Collective::PointToPoint;
        let (mut pairs, mut hops) = (0u128, 0u128);
        for (a, b) in Axis::of(shape, dim).pairs(world, wrap) {
            pairs += 1;
            hops += match (ranks.get(a as usize), ranks.get(b as usize)) {
                (Some(a), Some(b)) => ctx
                    .path(a.gpu, b.gpu)
                    .map_or(UNREACHABLE_HOPS, |path| u64::from(path.hops)),
                _ => UNREACHABLE_HOPS,
            } as u128;
        }
        if pairs > 0 {
            term += hops * MILLI * u128::from(bytes) / (pairs * total_bytes);
        }
    }
    saturate(term)
}

/// For each local rank, a number that is the same for two ranks exactly
/// when their GPUs are under the same Leaf-level domain. A GPU under no
/// Leaf-level domain is grouped with the others like it.
fn leaf_cells(topology: &Topology, ranks: &[RankSlot]) -> Vec<u32> {
    ranks
        .iter()
        .map(|slot| {
            topology
                .gpu_ancestor(slot.gpu, TopologyLevel::Leaf)
                .map_or(min_cut::UNASSIGNED, DomainId::get)
        })
        .collect()
}

/// OversubCrossings: how many communication groups leave their leaf
/// domain.
///
/// For each dimension that carries traffic, the number of its groups
/// whose ranks are not all under one Leaf-level domain
/// ([`min_cut::crossing_groups`], with the ranks assigned to their
/// Leaf-level domains), times the dimension's share of the bytes, in
/// thousandths. Each dimension's product rounds down.
///
/// A group that stays under one leaf switch never touches an uplink; one
/// that leaves crosses the links where oversubscription is. The term
/// counts those groups whatever the links' ratios: the ratios themselves
/// are what [`perf`] prices.
///
/// # Panics
///
/// Panics if a slot names a GPU that is not from `topology`.
#[must_use]
#[track_caller]
pub fn oversub_crossings(
    topology: &Topology,
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    comm: &CommProfile,
    ranks: &[RankSlot],
) -> u64 {
    let (dims, total_bytes) = traffic(shape, comm);
    let mut cells = leaf_cells(topology, ranks);
    // Ranks without a slot are somewhere else.
    cells.resize(plan.total_gpus as usize, min_cut::UNASSIGNED - 1);
    let mut term = 0u128;
    for (dim, _, bytes) in dims {
        let crossing = u128::from(min_cut::crossing_groups_in(&cells, shape, dim));
        term += crossing * MILLI * u128::from(bytes) / total_bytes;
    }
    saturate(term)
}

/// Fragmentation: how much free capacity the candidate breaks up.
///
/// [`BROKEN_DOMAIN_COST`] for every NVLink domain that is fully free
/// before the candidate and that it takes a GPU from, plus the number of
/// GPUs left free in the NVLink domains it touches. A candidate that
/// finishes off domains others have started costs nothing; one that takes
/// a little from an untouched domain costs the most.
///
/// "Free" is as the capacity index counts it (held by no allocation and
/// not Excluded), less what the overlay has taken. The candidate's GPUs
/// are its ranks and its spares. Only the counters of the snapshot and
/// the overlay are read; no index is copied.
///
/// # Panics
///
/// Panics if a GPU is not from the snapshot's topology, or if the overlay
/// was made for a different topology.
#[must_use]
#[track_caller]
pub fn fragmentation(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    ranks: &[RankSlot],
    spares: &[GpuId],
) -> u64 {
    let topology = snapshot.topology();
    let mut touched: Vec<DomainId> = ranks
        .iter()
        .map(|slot| slot.gpu)
        .chain(spares.iter().copied())
        .map(|gpu| match topology.gpu(gpu) {
            Some(device) => device.nvlink_domain,
            None => panic!("ID {gpu} does not belong to this topology"),
        })
        .collect();
    touched.sort_unstable();

    // The overlay's model table is at most 256 long.
    let models = overlay.models().len() as u16;
    let (mut broken, mut stranded) = (0u64, 0u64);
    for run in touched.chunk_by(|a, b| a == b) {
        let domain = run[0];
        let taken: u32 = (0..models)
            .map(|model| overlay.taken_in_idx(domain, model as u8))
            .sum();
        let free = snapshot
            .capacity()
            .free_all_models(domain)
            .saturating_sub(taken);
        if free as usize == topology.gpus_in(domain).len() {
            broken += 1;
        }
        stranded += u64::from(free).saturating_sub(run.len() as u64);
    }
    broken
        .saturating_mul(BROKEN_DOMAIN_COST)
        .saturating_add(stranded)
}

/// HealthRisk: how risky the chosen hardware is.
///
/// The effective risk of every GPU the candidate holds, ranks and spares
/// alike, plus the effective risk of every rank's NIC, added up. A NIC
/// two ranks share counts for both.
///
/// # Panics
///
/// Panics if a GPU or NIC is not from the snapshot's topology.
#[must_use]
#[track_caller]
pub fn health_risk(snapshot: &ClusterSnapshot, ranks: &[RankSlot], spares: &[GpuId]) -> u64 {
    let health = snapshot.health();
    let gpus = ranks
        .iter()
        .map(|slot| slot.gpu)
        .chain(spares.iter().copied());
    let nics = ranks.iter().filter_map(|slot| slot.nic);
    gpus.map(|gpu| u64::from(health.gpu(gpu).1.get()))
        .chain(nics.map(|nic| u64::from(health.nic(nic).1.get())))
        .sum()
}

/// RailMisalignment: how far data-parallel peers are from sharing rails.
///
/// `10 000 −` [`rail_alignment_bp`] when the plan is rail aligned, and
/// zero when it is not: a job whose data-parallel dimension moves no data
/// has no use for matching rails.
///
/// # Panics
///
/// Panics if a slot names a GPU or NIC that is not from `topology`.
#[must_use]
#[track_caller]
pub fn rail_misalignment(
    topology: &Topology,
    plan: &PlacementPlan,
    shape: &ParallelismShape,
    ranks: &[RankSlot],
) -> u64 {
    if !plan.rail_aligned {
        return 0;
    }
    u64::from(FULL_SHARE_BP - rail_alignment_bp(topology, ranks, shape))
}

/// Spread: how close an inference replica sits to its siblings.
///
/// For an Inference request, 1 000 for every existing replica of the
/// workload with a GPU under a Leaf-level domain the candidate's ranks
/// are under, and 100 more for every one with a GPU in an NVLink domain
/// the candidate is in. Zero for every other kind of workload.
///
/// `existing_replicas` holds the GPUs of each replica already placed. A
/// GPU in it that the topology does not have is ignored.
///
/// # Panics
///
/// Panics if a slot names a GPU that is not from `topology`.
#[must_use]
#[track_caller]
pub fn spread(
    topology: &Topology,
    req: &PlacementRequest,
    ranks: &[RankSlot],
    existing_replicas: &[Vec<GpuId>],
) -> u64 {
    if req.kind != WorkloadKind::Inference || existing_replicas.is_empty() {
        return 0;
    }
    let leaf_of = |gpu: GpuId| topology.gpu_ancestor(gpu, TopologyLevel::Leaf);
    let nvlink_of = |gpu: GpuId| topology.gpu(gpu).map(|device| device.nvlink_domain);
    let sorted = |mut domains: Vec<DomainId>| {
        domains.sort_unstable();
        domains.dedup();
        domains
    };
    let leaves = sorted(ranks.iter().filter_map(|slot| leaf_of(slot.gpu)).collect());
    let nvlinks = sorted(
        ranks
            .iter()
            .filter_map(|slot| nvlink_of(slot.gpu))
            .collect(),
    );

    let known = |replica: &[GpuId]| {
        replica
            .iter()
            .copied()
            .filter(|&gpu| topology.gpu(gpu).is_some())
            .collect::<Vec<GpuId>>()
    };
    let (mut same_leaf, mut same_nvlink) = (0u64, 0u64);
    for replica in existing_replicas {
        let gpus = known(replica);
        let shares = |set: &[DomainId], of: &dyn Fn(GpuId) -> Option<DomainId>| {
            gpus.iter()
                .any(|&gpu| of(gpu).is_some_and(|domain| set.binary_search(&domain).is_ok()))
        };
        same_leaf += u64::from(shares(&leaves, &leaf_of));
        same_nvlink += u64::from(shares(&nvlinks, &nvlink_of));
    }
    same_leaf
        .saturating_mul(1_000)
        .saturating_add(same_nvlink.saturating_mul(100))
}

/// Perf: the estimated communication time of one step, in microseconds:
/// [`StepEstimate::total_ns`](topsched_perfmodel::StepEstimate::total_ns)
/// over 1 000, rounding down.
///
/// `u64::MAX` if the estimate cannot be made: if two ranks that must talk
/// cannot reach each other, or `ranks` is not the whole role set.
#[must_use]
pub fn perf(
    estimator: &mut Estimator<'_>,
    shape: &ParallelismShape,
    comm: &CommProfile,
    ranks: &[RankSlot],
) -> u64 {
    let gpus: Vec<GpuId> = ranks.iter().map(|slot| slot.gpu).collect();
    estimator
        .estimate(shape, comm, &gpus)
        .map_or(u64::MAX, |step| step.total_ns / 1_000)
}
