//! The reference implementation: rebuilding the indexes and comparing two
//! sets of them.

mod common;

use topsched_index::recount::{diff, recount, IndexKind, Mismatch, Subject};
use topsched_index::{
    BandwidthLedger, CapacityIndex, HealthView, IndexConfig, IndexError, Indices, Occupancy,
    RailIndex,
};
use topsched_model::allocation::{Allocation, AllocationState};
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability};
use topsched_model::ids::{GpuId, LinkId, PlaneId, RailId};
use topsched_model::reservation::{Reservation, ReservationState};

use common::{alloc, allocation, mixed, record, reservation, risk, Mixed};

use AllocationState::{Committed, Released, Releasing, RolledBack, Running};
use GpuModel::{Gb200, H100Sxm, B200};

fn build(
    m: &Mixed,
    records: &[HealthRecord],
    allocations: &[Allocation],
    reservations: &[Reservation],
) -> Result<Indices, IndexError> {
    recount(
        &m.topology,
        &IndexConfig::default(),
        records,
        allocations,
        reservations,
    )
}

/// A cluster with a bit of everything going on.
fn busy(m: &Mixed) -> (Vec<HealthRecord>, Vec<Allocation>, Vec<Reservation>) {
    let records = vec![
        record(
            ComponentRef::Gpu(m.gpus[0][3]),
            HealthState::Quarantined,
            700,
        ),
        record(ComponentRef::Node(m.nodes[3]), HealthState::Suspect, 200),
        record(
            ComponentRef::Link(m.uplinks[1][0][0]),
            HealthState::Degraded,
            50,
        ),
    ];
    let allocations = vec![
        allocation(
            "job-b",
            &[m.gpus[2][0], m.gpus[2][1]],
            &[m.gpus[3][0]],
            &[(m.uplinks[1][0][0], 150_000)],
            Running,
        ),
        allocation(
            "job-a",
            &[m.gpus[0][0]],
            &[],
            &[(m.uplinks[0][0][0], 1_000)],
            Committed,
        ),
        allocation("job-c", &[m.gpus[1][0]], &[], &[], Releasing),
        allocation("job-old", &[m.gpus[0][0], m.gpus[2][0]], &[], &[], Released),
    ];
    let reservations = vec![
        reservation(
            "res-b",
            "w-big",
            &[(m.leaves[0], 3)],
            ReservationState::Active,
        ),
        reservation(
            "res-a",
            "w-big",
            &[(m.nvlinks[2], 2)],
            ReservationState::Active,
        ),
        reservation(
            "res-gone",
            "w-big",
            &[(m.site, 9)],
            ReservationState::Cancelled,
        ),
    ];
    (records, allocations, reservations)
}

#[test]
fn a_recount_of_nothing_is_a_fresh_set_of_indexes() {
    let m = mixed();
    let rebuilt = build(&m, &[], &[], &[]).unwrap();
    let health = HealthView::new(&m.topology);
    let capacity = CapacityIndex::new(&m.topology, &health);
    let fresh = Indices {
        rails: RailIndex::new(&m.topology, &health, &capacity),
        bandwidth: BandwidthLedger::new(&m.topology, &health, &IndexConfig::default()).unwrap(),
        health,
        capacity,
    };
    assert_eq!(rebuilt, fresh);
    assert!(diff(&rebuilt, &fresh, &m.topology).is_empty());
}

#[test]
fn a_recount_applies_health_then_allocations_then_reservations() {
    let m = mixed();
    let (records, allocations, reservations) = busy(&m);
    let i = build(&m, &records, &allocations, &reservations).unwrap();

    // Health.
    assert_eq!(
        i.health.gpu(m.gpus[0][3]),
        (Placeability::Excluded, risk(700))
    );
    assert_eq!(i.health.gpu(m.gpus[3][1]), (Placeability::Avoid, risk(200)));
    assert_eq!(i.health.records().count(), 3);

    // Occupancy: ranks and spares of the occupying allocations only.
    assert_eq!(
        i.capacity.occupancy(m.gpus[0][0]),
        &Occupancy::Rank(alloc("job-a"))
    );
    assert_eq!(
        i.capacity.occupancy(m.gpus[2][1]),
        &Occupancy::Rank(alloc("job-b"))
    );
    assert_eq!(
        i.capacity.occupancy(m.gpus[3][0]),
        &Occupancy::Spare(alloc("job-b"))
    );
    assert_eq!(
        i.capacity.occupancy(m.gpus[1][0]),
        &Occupancy::Rank(alloc("job-c")),
        "Releasing still holds its GPUs"
    );
    let held = m
        .topology
        .gpus()
        .filter(|g| !i.capacity.occupancy(g.id).is_free());
    assert_eq!(held.count(), 5, "the Released allocation holds nothing");

    // Counters see both health and occupancy.
    assert_eq!(
        i.capacity.free(m.site, &H100Sxm),
        5,
        "8, less 2 held and 1 Excluded"
    );
    assert_eq!(i.capacity.free(m.site, &B200), 2);
    assert_eq!(i.capacity.free(m.site, &Gb200), 3);
    assert_eq!(i.capacity.free_avoid(m.site, &Gb200), 3);
    assert_eq!(i.capacity.excluded(m.site, &H100Sxm), 1);

    // Claims of Active reservations, for every model.
    for model in [H100Sxm, B200, Gb200] {
        assert_eq!(i.capacity.reserved_claims(m.site, &model), 5);
        assert_eq!(i.capacity.reserved_claims(m.leaves[0], &model), 3);
        assert_eq!(i.capacity.reserved_claims(m.nvlinks[2], &model), 2);
    }

    // Rails are built on top of both.
    let (p0, r0, r1) = (PlaneId::new(0), RailId::new(0), RailId::new(1));
    assert_eq!(
        i.rails.free_on_rail(m.site, p0, r0),
        3,
        "all 5 held GPUs are on rail 0"
    );
    assert_eq!(i.rails.free_on_rail(m.site, p0, r1), 7, "one is Excluded");

    // Bandwidth.
    assert_eq!(i.bandwidth.committed(m.uplinks[0][0][0]), 1_000);
    assert_eq!(i.bandwidth.committed(m.uplinks[1][0][0]), 150_000);
    assert_eq!(
        i.bandwidth.admissible(m.uplinks[1][0][0]),
        180_000,
        "the link is Avoid"
    );
}

#[test]
fn the_order_things_are_given_in_does_not_matter() {
    let m = mixed();
    let (records, mut allocations, mut reservations) = busy(&m);
    let first = build(&m, &records, &allocations, &reservations).unwrap();
    allocations.reverse();
    reservations.rotate_left(1);
    let second = build(&m, &records, &allocations, &reservations).unwrap();
    assert_eq!(first, second);
}

#[test]
fn a_later_record_of_a_component_replaces_an_earlier_one() {
    let m = mixed();
    let gpu = ComponentRef::Gpu(m.gpus[0][0]);
    let records = [
        record(gpu, HealthState::Quarantined, 900),
        record(gpu, HealthState::Healthy, 0),
    ];
    let i = build(&m, &records, &[], &[]).unwrap();
    assert_eq!(i.health.gpu(m.gpus[0][0]).0, Placeability::Placeable);
    assert_eq!(i.capacity.free(m.site, &H100Sxm), 8);
}

#[test]
fn two_allocations_claiming_one_gpu_are_refused() {
    let m = mixed();
    let shared = m.gpus[1][2];
    let allocations = [
        allocation("job-b", &[m.gpus[0][0], shared], &[], &[], Running),
        allocation("job-a", &[shared], &[], &[], Committed),
    ];
    // Applied in ID order, so job-a has the GPU when job-b asks.
    assert_eq!(
        build(&m, &[], &allocations, &[]).unwrap_err(),
        IndexError::GpuOccupied {
            gpu: shared,
            by: alloc("job-a")
        }
    );
    // A spare and a rank collide just the same.
    let allocations = [
        allocation("job-a", &[m.gpus[0][0]], &[shared], &[], Running),
        allocation("job-b", &[shared], &[], &[], Running),
    ];
    assert!(matches!(
        build(&m, &[], &allocations, &[]),
        Err(IndexError::GpuOccupied { gpu, .. }) if gpu == shared
    ));
    // Unless one of them no longer holds it.
    let allocations = [
        allocation("job-a", &[shared], &[], &[], RolledBack),
        allocation("job-b", &[shared], &[], &[], Running),
    ];
    assert!(build(&m, &[], &allocations, &[]).is_ok());
}

#[test]
fn repeated_ids_and_unknown_components_are_refused() {
    let m = mixed();
    let twice = [
        allocation("job-a", &[m.gpus[0][0]], &[], &[], Running),
        allocation("job-a", &[m.gpus[0][1]], &[], &[], Running),
    ];
    assert_eq!(
        build(&m, &[], &twice, &[]).unwrap_err(),
        IndexError::Model(ModelError::DuplicateEntry {
            kind: "AllocationId",
            value: "job-a".into()
        })
    );
    let twice = [
        reservation("res-a", "w", &[(m.site, 1)], ReservationState::Active),
        reservation("res-a", "w", &[(m.site, 2)], ReservationState::Active),
    ];
    assert!(matches!(
        build(&m, &[], &[], &twice),
        Err(IndexError::Model(ModelError::DuplicateEntry {
            kind: "ReservationId",
            ..
        }))
    ));

    let unknown = |what: &str| Err(IndexError::UnknownComponent(what.into()));
    let foreign_gpu = [allocation("job-a", &[GpuId::new(99)], &[], &[], Running)];
    assert_eq!(
        build(&m, &[], &foreign_gpu, &[]).map(drop),
        unknown("gpu/99")
    );
    let foreign_link = [allocation(
        "job-a",
        &[m.gpus[0][0]],
        &[],
        &[(LinkId::new(999), 1)],
        Running,
    )];
    assert_eq!(
        build(&m, &[], &foreign_link, &[]).map(drop),
        unknown("link/999")
    );
    let foreign_record = [record(
        ComponentRef::Gpu(GpuId::new(99)),
        HealthState::Suspect,
        1,
    )];
    assert_eq!(
        build(&m, &foreign_record, &[], &[]).map(drop),
        unknown("gpu/99")
    );
}

#[test]
fn bandwidth_already_committed_survives_a_degraded_link() {
    let m = mixed();
    let link = m.uplinks[0][0][0];
    // 300 000 Mbps on a link that is now Avoid (180 000 admissible) and
    // 1 000 on one that is Excluded: both were admitted earlier, and a
    // rebuild must take them as they are.
    let dead = m.uplinks[1][1][1];
    let records = [
        record(ComponentRef::Link(link), HealthState::Degraded, 1),
        record(ComponentRef::Link(dead), HealthState::Quarantined, 1),
    ];
    let allocations = [allocation(
        "job-a",
        &[m.gpus[0][0]],
        &[],
        &[(link, 300_000), (dead, 1_000)],
        Running,
    )];
    let i = build(&m, &records, &allocations, &[]).unwrap();
    assert_eq!(i.bandwidth.committed(link), 300_000);
    assert_eq!(i.bandwidth.headroom(link), 0);
    assert_eq!(i.bandwidth.committed(dead), 1_000);
    assert_eq!(i.bandwidth.admissible(dead), 0);
}

#[test]
fn an_invalid_config_is_refused() {
    let m = mixed();
    let config = IndexConfig {
        admissible_share_bp: 10_001,
        ..IndexConfig::default()
    };
    let none: [&HealthRecord; 0] = [];
    assert!(matches!(
        recount(&m.topology, &config, none, &[], &[]),
        Err(IndexError::Model(ModelError::InvalidQuantity { .. }))
    ));
}

#[test]
fn diff_is_empty_for_equal_indexes() {
    let m = mixed();
    let (records, allocations, reservations) = busy(&m);
    let a = build(&m, &records, &allocations, &reservations).unwrap();
    let b = build(&m, &records, &allocations, &reservations).unwrap();
    assert!(diff(&a, &b, &m.topology).is_empty());
    assert!(diff(&a, &a, &m.topology).is_empty());
}

#[test]
fn diff_names_the_index_the_subject_and_both_values() {
    let m = mixed();
    let gpu = m.gpus[2][3]; // A B200 on PCIe switch 1 of node 2: rail 1.
    let a = build(&m, &[], &[], &[]).unwrap();
    let b = build(
        &m,
        &[],
        &[allocation("job-a", &[gpu], &[], &[], Running)],
        &[],
    )
    .unwrap();
    let found = diff(&a, &b, &m.topology);

    let mismatch = |index, subject, quantity: &str, a: &str, b: &str| Mismatch {
        index,
        subject,
        quantity: quantity.into(),
        a: a.into(),
        b: b.into(),
    };
    let occupancy = mismatch(
        IndexKind::Capacity,
        Subject::Component(ComponentRef::Gpu(gpu)),
        "occupancy",
        "Free",
        r#"Rank(AllocationId("job-a"))"#,
    );
    assert!(found.contains(&occupancy), "{found:#?}");
    assert_eq!(
        occupancy.to_string(),
        format!(r#"capacity: occupancy of gpu/{gpu}: Free != Rank(AllocationId("job-a"))"#)
    );

    // One GPU moves `free` at each of its six domains, and no other model.
    let holders = [
        m.pcie[2][1],
        m.node_domains[2],
        m.nvlinks[2],
        m.leaves[1],
        m.spine_group,
        m.site,
    ];
    for (holder, before) in holders.into_iter().zip([2, 4, 4, 4, 4, 4]) {
        let expected = mismatch(
            IndexKind::Capacity,
            Subject::Domain(holder),
            "free[b200]",
            &before.to_string(),
            &(before - 1).to_string(),
        );
        assert!(found.contains(&expected), "missing {expected}");
    }
    let about = |quantity: &str| found.iter().filter(|m| m.quantity == quantity).count();
    assert_eq!(about("free[b200]"), 6);
    assert_eq!(about("free[gb200]"), 0);
    assert_eq!(about("free_all_models"), 6);
    assert_eq!(
        about("fully_free_nodes"),
        5,
        "the node and everything above it"
    );
    assert_eq!(about("fully_free_nvlink_domains"), 4);
    assert_eq!(about("free_on_rail[plane 0, rail 1]"), 6);
    assert_eq!(about("free_on_rail[plane 1, rail 1]"), 6);
    assert_eq!(about("free_on_rail[plane 0, rail 0]"), 0);
    assert!(found.contains(&mismatch(
        IndexKind::Rails,
        Subject::Domain(m.site),
        "free_on_rail[plane 1, rail 1]",
        "8",
        "7",
    )));
    assert!(found.contains(&mismatch(
        IndexKind::Capacity,
        Subject::Domain(m.site),
        "max_free_in_nvlink_domain",
        "8",
        "7",
    )));

    // Nothing about health or bandwidth, and nothing is reported twice.
    assert!(found
        .iter()
        .all(|m| matches!(m.index, IndexKind::Capacity | IndexKind::Rails)));
    for (i, one) in found.iter().enumerate() {
        assert!(!found[i + 1..].contains(one), "repeated: {one}");
    }
    // The other way round, the values swap.
    let reversed = diff(&b, &a, &m.topology);
    assert_eq!(reversed.len(), found.len());
    assert_eq!(
        (reversed[0].a.as_str(), reversed[0].b.as_str()),
        (found[0].b.as_str(), found[0].a.as_str())
    );
}

#[test]
fn diff_sees_health_claims_and_bandwidth() {
    let m = mixed();
    let link = m.uplinks[0][1][0];
    let a = build(&m, &[], &[], &[]).unwrap();
    let b = build(
        &m,
        &[record(ComponentRef::Link(link), HealthState::Degraded, 40)],
        &[allocation(
            "job-a",
            &[m.gpus[0][0]],
            &[],
            &[(link, 7)],
            Released,
        )],
        &[reservation(
            "res-a",
            "w",
            &[(m.nvlinks[0], 2)],
            ReservationState::Active,
        )],
    )
    .unwrap();
    let found = diff(&a, &b, &m.topology);
    let has = |index, subject, quantity: &str| {
        found
            .iter()
            .any(|m| m.index == index && m.subject == subject && m.quantity == quantity)
    };
    let the_link = Subject::Component(ComponentRef::Link(link));
    assert!(has(IndexKind::Health, the_link, "effective health"));
    assert!(has(IndexKind::Health, the_link, "stored record"));
    assert!(has(IndexKind::Bandwidth, the_link, "admissible"));
    assert!(
        !has(IndexKind::Bandwidth, the_link, "committed"),
        "the allocation is Released"
    );
    assert!(has(
        IndexKind::Capacity,
        Subject::Domain(m.nvlinks[0]),
        "reserved_claims[h100-sxm]"
    ));
    assert!(has(
        IndexKind::Capacity,
        Subject::Domain(m.site),
        "reserved_claims[gb200]"
    ));
    assert!(!has(
        IndexKind::Capacity,
        Subject::Domain(m.nvlinks[1]),
        "reserved_claims[h100-sxm]"
    ));
    // Ordered index by index.
    let order: Vec<IndexKind> = found.iter().map(|m| m.index).collect();
    assert!(order.windows(2).all(|pair| pair[0] <= pair[1]));

    // Committed bandwidth, once the allocation holds it.
    let c = build(
        &m,
        &[],
        &[allocation(
            "job-a",
            &[m.gpus[0][0]],
            &[],
            &[(link, 7)],
            Running,
        )],
        &[],
    )
    .unwrap();
    let found = diff(&a, &c, &m.topology);
    let committed = found
        .iter()
        .find(|m| m.index == IndexKind::Bandwidth)
        .unwrap();
    assert_eq!(
        (
            committed.subject,
            committed.quantity.as_str(),
            committed.a.as_str(),
            committed.b.as_str()
        ),
        (the_link, "committed", "0", "7")
    );
}
