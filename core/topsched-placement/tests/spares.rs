//! Choosing hot spares.
//!
//! The cluster is an HGX pod of 2 units of 4 nodes of 8 GPUs: GPU `g` is
//! position `g % 8` of node `g / 8`; nodes 0–3 are unit 0 and nodes 4–7
//! unit 1.

mod common;

use std::sync::Arc;

use common::{
    any_h100, by_id, empty_snapshot, gpu, gpus, hgx, job, mini, record, running, shape, slot,
    snapshot_with, Job, Rules,
};
use topsched_index::ClusterSnapshot;
use topsched_model::constraints::{Constraints, IsolationLevel};
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::GpuId;
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::topology::TopologyLevel;
use topsched_placement::spares::{choose, SPARES_DETAIL};
use topsched_placement::{Overlay, RankSlot};
use topsched_topology::Topology;

fn pod() -> Arc<Topology> {
    hgx(2, 4)
}

fn h100_job(topology: &Topology, constraints: Constraints) -> Job {
    job(topology, shape(1, 1, 1, 1, 1), None, constraints)
}

/// Rank `i` on `gpu_ids[i]`.
fn ranks_on(gpu_ids: &[u32]) -> Vec<RankSlot> {
    (0u32..)
        .zip(gpu_ids)
        .map(|(rank, &g)| slot(rank, g, Some(g)))
        .collect()
}

fn spares(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    constraints: Constraints,
    ranks: &[RankSlot],
    count: u32,
) -> Result<Vec<u32>, Reason> {
    let j = h100_job(snapshot.topology(), constraints);
    let mut out = Vec::new();
    choose(
        snapshot, overlay, &j.filters, &j.plan, ranks, count, &mut out,
    )?;
    Ok(out.iter().map(|g| g.get()).collect())
}

/// Spares for ranks on positions 0–3 of node 0, on an idle pod.
fn beside_node_0(count: u32) -> Result<Vec<u32>, Reason> {
    let topology = pod();
    spares(
        &empty_snapshot(&topology),
        &Overlay::new(&topology),
        any_h100(),
        &ranks_on(&[0, 1, 2, 3]),
        count,
    )
}

#[test]
fn the_best_spare_is_near_on_a_used_rail_and_on_another_node() {
    // Unit 0 holds the ranks. Position 0 is one the ranks use, node 1
    // has none of the job's ranks, and GPU 8 is the lowest such ID.
    assert_eq!(beside_node_0(1), Ok(vec![8]));
    assert_eq!(beside_node_0(0), Ok(vec![]));
}

#[test]
fn spares_come_in_preference_order() {
    // 1. In unit 0, on positions 0–3, on nodes 1–3: twelve GPUs.
    let used_rails: Vec<u32> = vec![8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
    assert_eq!(beside_node_0(5), Ok(used_rails[..5].to_vec()));
    assert_eq!(beside_node_0(12), Ok(used_rails.clone()));
    // 2. In unit 0, on positions 4–7 that no rank uses, other nodes
    //    first: twelve more.
    let other_rails: Vec<u32> = vec![12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31];
    // 3. Then the rest of the ranks' own node: a spare that shares the
    //    ranks' node fails with it.
    let own_node: Vec<u32> = vec![4, 5, 6, 7];
    let unit_0: Vec<u32> = [used_rails, other_rails, own_node].concat();
    assert_eq!(beside_node_0(13), Ok(unit_0[..13].to_vec()));
    assert_eq!(beside_node_0(25), Ok(unit_0[..25].to_vec()));
    assert_eq!(beside_node_0(28), Ok(unit_0.clone()));
    // 4. Only then the other unit, again used positions first.
    let mut all = unit_0;
    all.extend([
        32, 33, 34, 35, 40, 41, 42, 43, 48, 49, 50, 51, 56, 57, 58, 59,
    ]);
    assert_eq!(beside_node_0(29), Ok(all[..29].to_vec()));
    assert_eq!(beside_node_0(44), Ok(all.clone()));
    all.extend([
        36, 37, 38, 39, 44, 45, 46, 47, 52, 53, 54, 55, 60, 61, 62, 63,
    ]);
    assert_eq!(beside_node_0(60), Ok(all));
}

#[test]
fn too_few_candidates_is_insufficient_capacity_for_spares() {
    // 64 GPUs less the 4 ranks: 60 candidates.
    let reason = beside_node_0(61).unwrap_err();
    assert_eq!(reason.code, ReasonCode::InsufficientCapacity);
    assert_eq!(reason.detail, "spares");
    assert_eq!(reason.detail, SPARES_DETAIL);

    // `out` is left as it was.
    let topology = pod();
    let j = h100_job(&topology, any_h100());
    let mut out = gpus([63]);
    let failed = choose(
        &empty_snapshot(&topology),
        &Overlay::new(&topology),
        &j.filters,
        &j.plan,
        &ranks_on(&[0]),
        64,
        &mut out,
    );
    assert!(failed.is_err());
    assert_eq!(out, gpus([63]));
}

#[test]
fn spares_are_appended() {
    let topology = pod();
    let j = h100_job(&topology, any_h100());
    let mut out = gpus([63]);
    choose(
        &empty_snapshot(&topology),
        &Overlay::new(&topology),
        &j.filters,
        &j.plan,
        &ranks_on(&[0, 1, 2, 3]),
        2,
        &mut out,
    )
    .unwrap();
    assert_eq!(out, gpus([63, 8, 9]));
}

#[test]
fn only_dependable_free_gpus_are_spares() {
    let topology = pod();
    let ranks = ranks_on(&[0, 1, 2, 3]);
    // GPU 8 is degraded (Avoid), GPU 9 quarantined, GPU 10 held as a
    // rank and GPU 11 as a spare of another job, GPU 16 taken in the
    // overlay.
    let snapshot = snapshot_with(
        &topology,
        vec![
            record(ComponentRef::Gpu(gpu(8)), HealthState::Degraded),
            record(ComponentRef::Gpu(gpu(9)), HealthState::Quarantined),
        ],
        vec![running("other", &gpus([10]), &gpus([11]))],
        vec![],
    );
    let mut overlay = Overlay::new(&topology);
    let h100 = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    overlay.take(&topology, gpu(16), h100);
    assert_eq!(
        spares(&snapshot, &overlay, any_h100(), &ranks, 4),
        Ok(vec![17, 18, 19, 24])
    );
    // An Avoid GPU is never a spare, even as the last resort: 64 GPUs
    // less 4 ranks, less the 5 above.
    assert_eq!(
        spares(&snapshot, &overlay, any_h100(), &ranks, 55).map(|s| s.len()),
        Ok(55)
    );
    let reason = spares(&snapshot, &overlay, any_h100(), &ranks, 56).unwrap_err();
    assert_eq!(reason.detail, "spares");
    // Nothing was taken.
    assert_eq!(overlay.taken(), gpus([16]));
}

#[test]
fn the_ranks_themselves_are_never_spares() {
    let topology = pod();
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let ranks = ranks_on(&[8, 9, 0, 17]);
    let chosen = spares(&snapshot, &overlay, any_h100(), &ranks, 60).unwrap();
    assert_eq!(chosen.len(), 60);
    assert!(chosen.iter().all(|g| ![8, 9, 0, 17].contains(g)));
    let mut sorted = chosen.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 60, "no spare twice");
}

#[test]
fn the_home_leaf_is_the_one_with_the_most_ranks() {
    let topology = pod();
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let near =
        |ranks: &[u32]| spares(&snapshot, &overlay, any_h100(), &ranks_on(ranks), 1).map(|s| s[0]);
    // Four ranks in unit 0 (node 0) and eight in unit 1 (nodes 4 and 5):
    // unit 1 is home, and node 6 is its first node without ranks.
    assert_eq!(near(&[0, 1, 2, 3, 32, 33, 34, 35, 40, 41, 42, 43]), Ok(48));
    // Equal numbers: the lower unit. Node 1 is its first other node.
    assert_eq!(near(&[0, 1, 2, 3, 32, 33, 34, 35]), Ok(8));
    assert_eq!(near(&[32, 33, 0, 1]), Ok(8));
    // Positions 4 and 5 are the ones in use.
    assert_eq!(near(&[36, 37]), Ok(44));
}

#[test]
fn a_short_home_leaf_is_topped_up_from_elsewhere() {
    let topology = pod();
    let overlay = Overlay::new(&topology);
    // Another job holds all of unit 0 but nodes 0 and 1; our ranks hold
    // node 0. Unit 0 has the 8 GPUs of node 1 left.
    let snapshot = snapshot_with(
        &topology,
        vec![],
        vec![running("other", &gpus(16..32), &[])],
        vec![],
    );
    let ranks = ranks_on(&[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(
        spares(&snapshot, &overlay, any_h100(), &ranks, 10),
        Ok(vec![8, 9, 10, 11, 12, 13, 14, 15, 32, 33])
    );
}

#[test]
fn spares_must_satisfy_the_request() {
    let topology = pod();
    let units = topology.domains_at(TopologyLevel::Leaf);
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let ranks = ranks_on(&[0, 1, 2, 3]);
    // Confined to unit 0: 28 candidates and no more.
    let confined = || {
        Rules {
            require: vec![by_id(units[0])],
            ..Rules::default()
        }
        .h100()
    };
    assert_eq!(
        spares(&snapshot, &overlay, confined(), &ranks, 28).map(|s| s.len()),
        Ok(28)
    );
    assert!(spares(&snapshot, &overlay, confined(), &ranks, 29).is_err());

    // On the mini cluster the B200s (GPUs 12–15) are no use to an H100
    // job: 16 H100s less one rank.
    let m = mini();
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    let chosen = spares(&snapshot, &overlay, any_h100(), &[slot(0, 0, Some(0))], 15).unwrap();
    assert!(chosen.iter().all(|g| !(12..16).contains(g)));
    assert!(spares(&snapshot, &overlay, any_h100(), &[slot(0, 0, Some(0))], 16).is_err());
}

#[test]
fn exclusive_isolation_keeps_spares_off_shared_nodes() {
    let topology = pod();
    let overlay = Overlay::new(&topology);
    // Another job runs on GPU 15, the last of node 1.
    let snapshot = snapshot_with(
        &topology,
        vec![],
        vec![running("other", &gpus([15]), &[])],
        vec![],
    );
    let ranks = ranks_on(&[0, 1, 2, 3]);
    let exclusive = Rules {
        isolation: IsolationLevel::ExclusiveNode,
        ..Rules::default()
    }
    .h100();
    // Node 1 is shared with the other job, so node 2 is the nearest.
    assert_eq!(
        spares(&snapshot, &overlay, exclusive, &ranks, 2),
        Ok(vec![16, 17])
    );
    // Without isolation node 1 is fine.
    assert_eq!(
        spares(&snapshot, &overlay, any_h100(), &ranks, 2),
        Ok(vec![8, 9])
    );
}

#[test]
fn choosing_spares_is_deterministic() {
    let topology = pod();
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let ranks = ranks_on(&[40, 41, 3, 9, 22]);
    let first = spares(&snapshot, &overlay, any_h100(), &ranks, 30);
    assert!(first.is_ok());
    for _ in 0..3 {
        assert_eq!(spares(&snapshot, &overlay, any_h100(), &ranks, 30), first);
    }
    let _: Vec<GpuId> = gpus([0]);
}

#[test]
#[should_panic(expected = "ID 64 does not belong to this topology")]
fn spares_reject_a_foreign_rank_gpu() {
    let topology = pod();
    let _ = spares(
        &empty_snapshot(&topology),
        &Overlay::new(&topology),
        any_h100(),
        &ranks_on(&[64]),
        1,
    );
}
