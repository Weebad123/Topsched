//! Occupancy, per-model counters, claims and the pruning aggregates.

mod common;

use topsched_index::{CapacityIndex, HealthView, IndexError, Occupancy};
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::reservation::DomainClaim;

use common::world::World;
use common::{alloc, mixed, Mixed};

use GpuModel::{Gb200, H100Sxm, B200};
use HealthState::{Healthy, Quarantined, Suspect};

fn world() -> (Mixed, World) {
    let m = mixed();
    let world = World::new(m.topology.clone());
    (m, world)
}

fn rank(name: &str) -> Occupancy {
    Occupancy::Rank(alloc(name))
}

#[test]
fn a_new_index_counts_every_gpu_as_free() {
    let (m, mut w) = world();
    let c = &w.capacity;
    assert_eq!(
        c.models(),
        [H100Sxm, B200, Gb200],
        "sorted, so deterministic"
    );
    assert_eq!(c.model_index(&B200), Some(1));
    assert_eq!(c.model_index(&GpuModel::B300), None);

    assert_eq!(c.free(m.site, &H100Sxm), 8);
    assert_eq!(c.free(m.site, &B200), 4);
    assert_eq!(c.free(m.site, &Gb200), 4);
    assert_eq!(c.free_all_models(m.site), 16);
    assert_eq!(c.free(m.leaves[0], &H100Sxm), 8);
    assert_eq!(c.free(m.leaves[0], &B200), 0);
    assert_eq!(c.free(m.nvlinks[2], &B200), 4);
    assert_eq!(c.free(m.nvlinks[2], &Gb200), 4);
    assert_eq!(c.free(m.pcie[3][1], &Gb200), 2);
    assert_eq!(c.total(m.site, &H100Sxm), 8);
    assert_eq!(c.free_avoid(m.site, &H100Sxm), 0);
    assert_eq!(c.excluded(m.site, &H100Sxm), 0);

    // NVLink domains hold 4, 4 and 8 GPUs.
    assert_eq!(c.max_free_in_nvlink_domain(m.site), 8);
    assert_eq!(c.max_free_in_nvlink_domain(m.leaves[0]), 4);
    assert_eq!(c.max_free_in_nvlink_domain(m.nvlinks[1]), 4);
    assert_eq!(
        c.max_free_in_nvlink_domain(m.node_domains[0]),
        0,
        "no NVLink domain inside a node"
    );
    assert_eq!(c.fully_free_nodes(m.site), 4);
    assert_eq!(c.fully_free_nodes(m.nvlinks[2]), 2);
    assert_eq!(c.fully_free_nodes(m.node_domains[0]), 1);
    assert_eq!(c.fully_free_nodes(m.pcie[0][0]), 0);
    assert_eq!(c.fully_free_nvlink_domains(m.site), 3);
    assert_eq!(c.fully_free_nvlink_domains(m.leaves[0]), 2);
    assert_eq!(c.fully_free_nvlink_domains(m.node_domains[0]), 0);
    assert!(m.topology.gpus().all(|g| c.occupancy(g.id).is_free()));
    w.assert_consistent();
}

#[test]
fn a_model_the_cluster_lacks_counts_zero() {
    let (m, w) = world();
    let absent = GpuModel::other("tesla-k80").unwrap();
    assert_eq!(w.capacity.free(m.site, &absent), 0);
    assert_eq!(w.capacity.total(m.site, &absent), 0);
    assert_eq!(w.capacity.available(m.site, &absent, 0), 0);
}

#[test]
fn occupy_and_release_move_the_counters_at_every_level() {
    let (m, mut w) = world();
    let gpu = m.gpus[2][3]; // A B200 on PCIe switch 1 of node 2.

    w.occupy(gpu, rank("job-a")).unwrap();
    assert_eq!(w.capacity.occupancy(gpu), &rank("job-a"));
    for domain in [
        m.pcie[2][1],
        m.node_domains[2],
        m.nvlinks[2],
        m.leaves[1],
        m.spine_group,
        m.site,
    ] {
        assert_eq!(
            w.capacity.total(domain, &B200) - w.capacity.free(domain, &B200),
            1
        );
    }
    assert_eq!(
        w.capacity.free(m.site, &Gb200),
        4,
        "other models are untouched"
    );
    assert_eq!(
        w.capacity.free(m.pcie[2][0], &B200),
        2,
        "and so are siblings"
    );
    assert_eq!(w.capacity.free_all_models(m.site), 15);
    w.assert_consistent();

    w.release(gpu, alloc("job-a")).unwrap();
    assert!(w.capacity.occupancy(gpu).is_free());
    assert_eq!(w.capacity.free(m.site, &B200), 4);
    w.assert_consistent();
}

#[test]
fn spares_occupy_like_ranks() {
    let (m, mut w) = world();
    let gpu = m.gpus[0][0];
    w.occupy(gpu, Occupancy::Spare(alloc("job-a"))).unwrap();
    assert_eq!(w.capacity.occupancy(gpu).holder(), Some(&alloc("job-a")));
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 7);
    w.release(gpu, alloc("job-a")).unwrap();
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 8);
}

#[test]
fn occupy_fails_unless_the_gpu_is_free() {
    let (m, mut w) = world();
    let gpu = m.gpus[0][0];
    w.occupy(gpu, rank("job-a")).unwrap();

    for attempt in [
        rank("job-b"),
        rank("job-a"),
        Occupancy::Spare(alloc("job-b")),
    ] {
        assert_eq!(
            w.occupy(gpu, attempt),
            Err(IndexError::GpuOccupied {
                gpu,
                by: alloc("job-a")
            })
        );
    }
    assert_eq!(
        w.capacity.occupancy(gpu),
        &rank("job-a"),
        "the holder is unchanged"
    );
    assert_eq!(
        w.capacity.free(m.site, &H100Sxm),
        7,
        "and nothing was counted twice"
    );
    w.assert_consistent();
}

#[test]
fn release_fails_unless_the_expected_allocation_holds_the_gpu() {
    let (m, mut w) = world();
    let gpu = m.gpus[0][0];
    let not_held = |expected: &str| {
        Err(IndexError::GpuNotHeldBy {
            gpu,
            expected: alloc(expected),
        })
    };
    assert_eq!(
        w.release(gpu, alloc("job-a")),
        not_held("job-a"),
        "the GPU is free"
    );

    w.occupy(gpu, rank("job-a")).unwrap();
    assert_eq!(w.release(gpu, alloc("job-b")), not_held("job-b"));
    assert_eq!(w.capacity.occupancy(gpu), &rank("job-a"));
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 7);

    w.release(gpu, alloc("job-a")).unwrap();
    assert_eq!(
        w.release(gpu, alloc("job-a")),
        not_held("job-a"),
        "not twice"
    );
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 8);
    w.assert_consistent();
}

#[test]
fn unknown_gpus_and_empty_occupancies_are_refused() {
    let m = mixed();
    let mut c = CapacityIndex::new(&m.topology, &HealthView::new(&m.topology));
    let foreign = GpuId::new(16);
    let unknown = Err(IndexError::UnknownComponent("gpu/16".into()));
    assert_eq!(c.occupy(&m.topology, foreign, rank("job-a")), unknown);
    assert_eq!(c.release(&m.topology, foreign, alloc("job-a")), unknown);
    assert!(matches!(
        c.occupy(&m.topology, m.gpus[0][0], Occupancy::Free),
        Err(IndexError::Model(ModelError::Inconsistent { .. }))
    ));
    assert_eq!(c.free_all_models(m.site), 16);
}

#[test]
fn health_moves_gpus_between_free_avoid_and_excluded() {
    let (m, mut w) = world();
    let (a, b) = (m.gpus[0][0], m.gpus[0][1]);

    // Avoid: still free, and counted as free_avoid.
    w.set_health(ComponentRef::Gpu(a), Suspect, 1);
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 8);
    assert_eq!(w.capacity.free_avoid(m.site, &H100Sxm), 1);
    assert_eq!(w.capacity.free_avoid(m.node_domains[0], &H100Sxm), 1);
    assert_eq!(w.capacity.fully_free_nodes(m.site), 4, "Avoid is free");

    // Excluded: not free.
    w.set_health(ComponentRef::Gpu(a), Quarantined, 1);
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 7);
    assert_eq!(w.capacity.free_avoid(m.site, &H100Sxm), 0);
    assert_eq!(w.capacity.excluded(m.site, &H100Sxm), 1);
    assert_eq!(w.capacity.fully_free_nodes(m.site), 3);
    assert_eq!(w.capacity.fully_free_nvlink_domains(m.leaves[0]), 1);
    assert_eq!(
        w.capacity.max_free_in_nvlink_domain(m.leaves[0]),
        4,
        "node 1 still has 4"
    );

    // A held GPU that turns Avoid or Excluded was not free to begin with.
    w.occupy(b, rank("job-a")).unwrap();
    w.set_health(ComponentRef::Gpu(b), Suspect, 1);
    assert_eq!(w.capacity.free_avoid(m.site, &H100Sxm), 0);
    w.set_health(ComponentRef::Gpu(b), Quarantined, 1);
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 6);
    assert_eq!(w.capacity.excluded(m.site, &H100Sxm), 2);

    // Releasing an Excluded GPU does not make it free; repair does.
    w.release(b, alloc("job-a")).unwrap();
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 6);
    w.set_health(ComponentRef::Gpu(b), Healthy, 0);
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 7);
    w.assert_consistent();

    // An Excluded GPU can still be occupied, to restore an allocation.
    w.occupy(a, rank("job-b")).unwrap();
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 7);
    assert_eq!(w.capacity.excluded(m.site, &H100Sxm), 1);
    w.assert_consistent();
}

#[test]
fn inherited_health_reaches_the_counters() {
    let (m, mut w) = world();
    w.set_health(ComponentRef::Node(m.nodes[3]), Quarantined, 1);
    assert_eq!(w.capacity.free(m.site, &Gb200), 0);
    assert_eq!(w.capacity.excluded(m.nvlinks[2], &Gb200), 4);
    assert_eq!(w.capacity.max_free_in_nvlink_domain(m.site), 4);
    assert_eq!(w.capacity.fully_free_nodes(m.site), 3);
    assert_eq!(w.capacity.fully_free_nvlink_domains(m.site), 2);

    w.set_health(ComponentRef::Domain(m.leaves[0]), Suspect, 1);
    assert_eq!(w.capacity.free_avoid(m.site, &H100Sxm), 8);
    assert_eq!(w.capacity.free(m.site, &H100Sxm), 8);
    w.assert_consistent();
}

#[test]
fn the_nvlink_maximum_stays_exact_through_ties_and_drops() {
    let (m, mut w) = world();
    let max = |w: &World, domain: DomainId| w.capacity.max_free_in_nvlink_domain(domain);

    // Leaf 0 has two NVLink domains of 4. Taking from one leaves the tie
    // partner at the maximum.
    w.occupy(m.gpus[0][0], rank("job-a")).unwrap();
    assert_eq!(max(&w, m.leaves[0]), 4);
    assert_eq!(max(&w, m.nvlinks[0]), 3);
    // Taking from the other drops it.
    w.occupy(m.gpus[1][0], rank("job-a")).unwrap();
    assert_eq!(max(&w, m.leaves[0]), 3);
    w.occupy(m.gpus[1][1], rank("job-a")).unwrap();
    assert_eq!(max(&w, m.leaves[0]), 3, "domain 0 still has 3");
    w.occupy(m.gpus[0][1], rank("job-a")).unwrap();
    assert_eq!(max(&w, m.leaves[0]), 2);

    // The site follows the big domain down past the small ones.
    assert_eq!(max(&w, m.site), 8);
    for gpu in m.gpus[2].into_iter().chain(m.gpus[3]) {
        w.occupy(gpu, rank("job-b")).unwrap();
    }
    assert_eq!(max(&w, m.leaves[1]), 0);
    assert_eq!(max(&w, m.site), 2);
    w.assert_consistent();

    // And back up.
    w.release(m.gpus[0][0], alloc("job-a")).unwrap();
    assert_eq!(max(&w, m.site), 3);
    for gpu in m.gpus[2] {
        w.release(gpu, alloc("job-b")).unwrap();
    }
    assert_eq!(max(&w, m.site), 4);
    w.assert_consistent();
}

#[test]
fn fully_free_counts_follow_single_gpus() {
    let (m, mut w) = world();
    let gpu = m.gpus[2][0];
    w.occupy(gpu, rank("job-a")).unwrap();
    assert_eq!(w.capacity.fully_free_nodes(m.site), 3);
    assert_eq!(
        w.capacity.fully_free_nodes(m.nvlinks[2]),
        1,
        "node 3 is still whole"
    );
    assert_eq!(w.capacity.fully_free_nodes(m.node_domains[2]), 0);
    assert_eq!(w.capacity.fully_free_nvlink_domains(m.site), 2);
    assert_eq!(w.capacity.fully_free_nvlink_domains(m.nvlinks[2]), 0);

    // A second GPU of the same node changes nothing more.
    w.occupy(m.gpus[2][1], rank("job-a")).unwrap();
    assert_eq!(w.capacity.fully_free_nodes(m.site), 3);

    w.release(gpu, alloc("job-a")).unwrap();
    assert_eq!(
        w.capacity.fully_free_nodes(m.site),
        3,
        "one GPU is still held"
    );
    w.release(m.gpus[2][1], alloc("job-a")).unwrap();
    assert_eq!(w.capacity.fully_free_nodes(m.site), 4);
    assert_eq!(w.capacity.fully_free_nvlink_domains(m.site), 3);
    w.assert_consistent();
}

#[test]
fn claims_count_at_their_domain_and_above() {
    let (m, mut w) = world();
    w.add_claim(m.nvlinks[2], 3, Some(B200));
    for domain in [m.nvlinks[2], m.leaves[1], m.spine_group, m.site] {
        assert_eq!(w.capacity.reserved_claims(domain, &B200), 3);
        assert_eq!(
            w.capacity.reserved_claims(domain, &Gb200),
            0,
            "the hint names one model"
        );
    }
    assert_eq!(
        w.capacity.reserved_claims(m.node_domains[2], &B200),
        0,
        "not below"
    );
    assert_eq!(
        w.capacity.reserved_claims(m.leaves[0], &B200),
        0,
        "not beside"
    );

    // Without a hint the claim may be met by any model, so it counts for all.
    w.add_claim(m.leaves[1], 2, None);
    assert_eq!(w.capacity.reserved_claims(m.site, &B200), 5);
    assert_eq!(w.capacity.reserved_claims(m.site, &Gb200), 2);
    assert_eq!(w.capacity.reserved_claims(m.site, &H100Sxm), 2);
    assert_eq!(w.capacity.reserved_claims(m.nvlinks[2], &B200), 3);
    w.assert_consistent();

    // Claims do not change what is free; `available` nets them off.
    assert_eq!(w.capacity.free(m.site, &B200), 4);
    assert_eq!(w.capacity.available(m.site, &B200, 0), 4);
    assert_eq!(w.capacity.available(m.site, &B200, 3), 1);
    assert_eq!(w.capacity.available(m.site, &B200, 5), 0, "stops at zero");

    w.remove_claim(0);
    w.remove_claim(0);
    for model in [H100Sxm, B200, Gb200] {
        assert_eq!(w.capacity.reserved_claims(m.site, &model), 0);
    }
    w.assert_consistent();
}

#[test]
fn claims_on_unknown_domains_or_models_are_refused() {
    let m = mixed();
    let mut c = CapacityIndex::new(&m.topology, &HealthView::new(&m.topology));
    let foreign = DomainClaim::new(DomainId::new(999), 1).unwrap();
    let unknown_domain = Err(IndexError::UnknownComponent("domain/999".into()));
    assert_eq!(c.add_claim(&m.topology, &foreign, None), unknown_domain);
    assert_eq!(c.remove_claim(&m.topology, &foreign, None), unknown_domain);

    let claim = DomainClaim::new(m.site, 1).unwrap();
    assert_eq!(
        c.add_claim(&m.topology, &claim, Some(GpuModel::B300)),
        Err(IndexError::UnknownComponent("gpu-model/b300".into()))
    );

    // A claim that would overflow is refused whole.
    let huge = DomainClaim::new(m.nvlinks[0], u32::MAX).unwrap();
    c.add_claim(&m.topology, &claim, None).unwrap();
    assert!(matches!(
        c.add_claim(&m.topology, &huge, None),
        Err(IndexError::Model(ModelError::InvalidQuantity { .. }))
    ));
    assert_eq!(c.reserved_claims(m.nvlinks[0], &H100Sxm), 0);
    assert_eq!(c.reserved_claims(m.site, &H100Sxm), 1);
}

#[test]
fn an_index_built_on_existing_health_starts_from_it() {
    let m = mixed();
    let mut health = HealthView::new(&m.topology);
    health.apply(
        &m.topology,
        common::record(ComponentRef::Node(m.nodes[0]), Quarantined, 1),
    );
    health.apply(
        &m.topology,
        common::record(ComponentRef::Gpu(m.gpus[1][0]), Suspect, 1),
    );
    let c = CapacityIndex::new(&m.topology, &health);
    assert_eq!(c.free(m.site, &H100Sxm), 4);
    assert_eq!(c.free_avoid(m.site, &H100Sxm), 1);
    assert_eq!(c.excluded(m.site, &H100Sxm), 4);
    assert_eq!(c.fully_free_nodes(m.site), 3);
    assert_eq!(c.max_free_in_nvlink_domain(m.leaves[0]), 4);
    assert_eq!(c.max_free_in_nvlink_domain(m.nvlinks[0]), 0);
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn queries_panic_on_a_foreign_domain_even_for_an_unknown_model() {
    let m = mixed();
    let c = CapacityIndex::new(&m.topology, &HealthView::new(&m.topology));
    let _ = c.free(DomainId::new(999), &GpuModel::B300);
}
