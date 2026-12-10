//! Choosing hot spares for a mapped role set.
//!
//! A spare stands in for a failed rank, so the best spare is one that
//! could take over with the least disturbance: close to the ranks, on a
//! rail the job already uses, and not on hardware that would fail
//! together with the rank it replaces.
//!
//! # Candidates
//!
//! A GPU can be a spare if
//!
//! * its health is Placeable, never Avoid: a spare must be dependable;
//! * it passes [`FilterSet::gpu_ok`], so it is free, not taken in the
//!   overlay and suits the request;
//! * it is not one of the ranks' GPUs; and
//! * under exclusive isolation, the node or NVLink domain it is on passes
//!   [`FilterSet::isolation_ok`].
//!
//! # Preference
//!
//! Among the candidates, in this order:
//!
//! 1. those in the Leaf-level domain that holds the most ranks, the one
//!    with the lowest ID among equals;
//! 2. those whose position on their node
//!    ([`local_index`]) is one
//!    some rank uses, so that the spare is on a rail the job is on;
//! 3. those on a node with none of the job's ranks;
//! 4. the lowest ID.

use topsched_index::ClusterSnapshot;
use topsched_model::constraints::IsolationLevel;
use topsched_model::health::Placeability;
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::topology::TopologyLevel;

use crate::candidate::{Overlay, RankSlot};
use crate::filters::FilterSet;
use crate::rank_map::affinity::local_index;
use crate::shape_planner::PlacementPlan;
use crate::Bits;

/// The detail of the [`Reason`] [`choose`] fails with.
pub const SPARES_DETAIL: &str = "spares";

/// Chooses `count` spares for the mapped `ranks`, appending them to
/// `out`, best first. See the [module documentation](self) for the
/// candidates and the preference among them.
///
/// The Leaf-level domain with the most ranks is searched first, and the
/// rest of the cluster only if it does not have enough. Neither the
/// snapshot nor the overlay is changed. The plan does not influence the
/// choice today; it is part of the signature so that it can.
///
/// # Errors
///
/// Returns [`ReasonCode::InsufficientCapacity`] with the detail
/// [`SPARES_DETAIL`] if the cluster has fewer than `count` candidates.
/// `out` is then left as it was.
///
/// # Panics
///
/// Panics if a slot names a GPU that is not from the snapshot's topology,
/// or if the filter set or the overlay was made for a different topology.
#[track_caller]
pub fn choose(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    filters: &FilterSet,
    _plan: &PlacementPlan,
    ranks: &[RankSlot],
    count: u32,
    out: &mut Vec<GpuId>,
) -> Result<(), Reason> {
    if count == 0 {
        return Ok(());
    }
    let topology = snapshot.topology();
    let start = out.len();
    let wanted = count as usize;

    // What the ranks use: their GPUs, their nodes, their positions on
    // those nodes and their Leaf-level domains.
    let mut is_rank = Bits::new(topology.gpu_count(), false);
    let mut node_has_rank = Bits::new(topology.node_count(), false);
    let mut index_used = [false; 256];
    let mut leaves: Vec<DomainId> = Vec::with_capacity(ranks.len());
    for slot in ranks {
        let Some(device) = topology.gpu(slot.gpu) else {
            panic!("ID {} does not belong to this topology", slot.gpu);
        };
        is_rank.set(slot.gpu.get());
        node_has_rank.set(device.node.get());
        index_used[usize::from(local_index(topology, slot.gpu))] = true;
        leaves.extend(topology.gpu_ancestor(slot.gpu, TopologyLevel::Leaf));
    }
    leaves.sort_unstable();
    // The longest run; the first of equals is the lowest ID.
    let home = leaves
        .chunk_by(|a, b| a == b)
        .max_by(|a, b| a.len().cmp(&b.len()).then(b[0].cmp(&a[0])))
        .map(|run| run[0]);

    let candidate = |gpu: GpuId| {
        !is_rank.get(gpu.get())
            && snapshot.gpu_health(gpu).0 == Placeability::Placeable
            && filters.gpu_ok(snapshot, overlay, gpu).is_ok()
            && (filters.isolation() == IsolationLevel::Shared
                || topology
                    .gpu(gpu)
                    .and_then(|device| topology.node(device.node))
                    .is_some_and(|node| filters.isolation_ok(snapshot, overlay, node.domain())))
    };
    let in_home = |gpu: GpuId| {
        home.is_some_and(|leaf| topology.gpu_ancestor(gpu, TopologyLevel::Leaf) == Some(leaf))
    };

    if let Some(leaf) = home {
        out.extend(
            topology
                .gpus_in(leaf)
                .iter()
                .copied()
                .filter(|&g| candidate(g)),
        );
    }
    if out.len() - start < wanted {
        out.extend(
            topology
                .gpus()
                .map(|device| device.id)
                .filter(|&gpu| !in_home(gpu) && candidate(gpu)),
        );
    }
    if out.len() - start < wanted {
        out.truncate(start);
        return Err(Reason::new(ReasonCode::InsufficientCapacity).with_detail(SPARES_DETAIL));
    }

    out[start..].sort_unstable_by_key(|&gpu| {
        let on_job_node = topology
            .gpu(gpu)
            .is_some_and(|device| node_has_rank.get(device.node.get()));
        (
            !in_home(gpu),
            !index_used[usize::from(local_index(topology, gpu))],
            on_job_node,
            gpu,
        )
    });
    out.truncate(start + wanted);
    Ok(())
}
