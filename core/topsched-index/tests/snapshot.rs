//! Cluster snapshots: applying delta batches, reading back, sharing.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use topsched_index::{
    ClusterSnapshot, Delta, DeltaBatch, DeltaError, IndexConfig, IndexError, Occupancy,
};
use topsched_model::allocation::{Allocation, AllocationState};
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState, Placeability};
use topsched_model::ids::{AllocationId, GpuId, LinkId, PlaneId, RailId, Revision};
use topsched_model::reservation::ReservationState;
use topsched_model::topology::TopologyLevel;

use common::{
    alloc, allocation, mixed, nvl72_racks, record, reservation, reservation_id, risk, workload,
    Mixed,
};

use AllocationState::{Bound, Committed, FabricReady, Released, Releasing, RolledBack, Running};
use GpuModel::{Gb200, H100Sxm, B200};

fn rev(n: u64) -> Revision {
    Revision::new(n)
}

fn batch(revision: u64, deltas: Vec<Delta>) -> DeltaBatch {
    DeltaBatch {
        revision: rev(revision),
        deltas,
    }
}

fn empty(m: &Mixed) -> ClusterSnapshot {
    ClusterSnapshot::empty(
        Arc::new(m.topology.clone()),
        Arc::new(IndexConfig::default()),
        rev(1),
    )
    .unwrap()
}

fn set_state(id: &str, state: AllocationState) -> Delta {
    Delta::SetAllocationState {
        id: alloc(id),
        state,
    }
}

#[track_caller]
fn assert_consistent(snapshot: &ClusterSnapshot) {
    let mismatches = snapshot.check();
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

/// What every GPU's occupancy should be, from the allocations alone.
fn occupancy_by_allocation(snapshot: &ClusterSnapshot) -> BTreeMap<GpuId, Occupancy> {
    let mut expected = BTreeMap::new();
    for allocation in snapshot.allocations().values() {
        if allocation.state().is_terminal() {
            continue;
        }
        for rank in allocation.ranks() {
            let holder = Occupancy::Rank(allocation.id().clone());
            assert!(expected.insert(rank.gpu, holder).is_none());
        }
        for &spare in allocation.spares() {
            let holder = Occupancy::Spare(allocation.id().clone());
            assert!(expected.insert(spare, holder).is_none());
        }
    }
    expected
}

// ---- The measured tests ----

/// Every rack of an NVL72 cluster gets an allocation of a different size.
/// The occupancy of each rack is then counted GPU by GPU from the snapshot
/// and compared with what was asked for.
#[test]
fn gpu_occupancy_is_measured_correct_in_every_rack() {
    let topology = Arc::new(nvl72_racks());
    let racks = topology.domains_at(TopologyLevel::NvlinkDomain).to_vec();
    assert_eq!(racks.len(), 8);
    let start = ClusterSnapshot::empty(topology.clone(), Arc::default(), rev(0)).unwrap();

    // Rack r: 5 × (r + 1) ranks and r spares, taken from the middle of
    // the rack so that the allocations do not line up with node borders.
    let plan: Vec<(AllocationId, Vec<GpuId>, Vec<GpuId>)> = racks
        .iter()
        .enumerate()
        .map(|(r, &rack)| {
            let gpus = topology.gpus_in(rack);
            assert_eq!(gpus.len(), 72);
            let (ranks, spares) = gpus[7..].split_at(5 * (r + 1));
            (
                alloc(&format!("rack-{r}")),
                ranks.to_vec(),
                spares[..r].to_vec(),
            )
        })
        .collect();
    let deltas = plan
        .iter()
        .map(|(id, ranks, spares)| {
            Delta::AddAllocation(allocation(id.as_str(), ranks, spares, &[], Running))
        })
        .collect();
    let snapshot = start.apply(&batch(1, deltas)).unwrap();

    let (mut total_ranks, mut total_spares, mut total_free) = (0, 0, 0);
    for (r, &rack) in racks.iter().enumerate() {
        let (id, ranks, spares) = &plan[r];
        let (mut as_rank, mut as_spare, mut free) = (0u32, 0u32, 0u32);
        for &gpu in topology.gpus_in(rack) {
            match snapshot.occupancy(gpu) {
                Occupancy::Free => {
                    free += 1;
                    assert!(!ranks.contains(&gpu) && !spares.contains(&gpu), "gpu {gpu}");
                }
                Occupancy::Rank(holder) => {
                    as_rank += 1;
                    assert_eq!(holder, id, "gpu {gpu} is held by another rack's allocation");
                    assert!(
                        ranks.contains(&gpu),
                        "gpu {gpu} was not asked for as a rank"
                    );
                }
                Occupancy::Spare(holder) => {
                    as_spare += 1;
                    assert_eq!(holder, id, "gpu {gpu} is held by another rack's allocation");
                    assert!(
                        spares.contains(&gpu),
                        "gpu {gpu} was not asked for as a spare"
                    );
                }
            }
        }
        println!(
            "rack {r}: {as_rank:>2} ranks, {as_spare} spares, {free:>2} free of 72 \
             (index says {} free)",
            snapshot.free(rack, &Gb200)
        );
        assert_eq!(as_rank as usize, 5 * (r + 1), "rack {r} ranks");
        assert_eq!(as_spare as usize, r, "rack {r} spares");
        assert_eq!(as_rank + as_spare + free, 72, "rack {r}");
        // The counters agree with the GPU-by-GPU count.
        assert_eq!(snapshot.free(rack, &Gb200), free, "rack {r} free counter");
        assert_eq!(snapshot.capacity().free_all_models(rack), free);
        assert_eq!(snapshot.capacity().total(rack, &Gb200), 72);
        assert_eq!(snapshot.capacity().max_free_in_nvlink_domain(rack), free);
        assert_eq!(snapshot.capacity().fully_free_nvlink_domains(rack), 0);
        total_ranks += as_rank;
        total_spares += as_spare;
        total_free += free;
    }
    // 5 × (1 + … + 8) ranks and 0 + … + 7 spares.
    assert_eq!((total_ranks, total_spares), (180, 28));
    assert_eq!(total_free, 576 - 208);
    assert_eq!(snapshot.free(topology.root(), &Gb200), total_free);
    assert_eq!(
        snapshot
            .capacity()
            .max_free_in_nvlink_domain(topology.root()),
        67
    );
    println!("cluster: {total_ranks} ranks, {total_spares} spares, {total_free} free of 576");
    assert_consistent(&snapshot);

    // Releasing racks 0 and 7 empties exactly those two.
    let released = snapshot
        .apply(&batch(
            2,
            vec![
                Delta::RemoveAllocation(alloc("rack-0")),
                set_state("rack-7", Releasing),
            ],
        ))
        .and_then(|s| s.apply(&batch(3, vec![set_state("rack-7", Released)])))
        .unwrap();
    for (r, &rack) in racks.iter().enumerate() {
        let held = topology
            .gpus_in(rack)
            .iter()
            .filter(|&&gpu| !released.occupancy(gpu).is_free())
            .count();
        let expected = if r == 0 || r == 7 { 0 } else { 5 * (r + 1) + r };
        assert_eq!(held, expected, "rack {r} after the release");
        assert_eq!(released.free(rack, &Gb200) as usize, 72 - expected);
    }
    assert_eq!(
        released
            .capacity()
            .fully_free_nvlink_domains(topology.root()),
        2
    );
    assert_consistent(&released);
}

/// What goes into a snapshot as allocations comes back out unchanged, and
/// every index reflects it.
#[test]
fn allocations_read_back_from_the_snapshot_are_the_ones_applied() {
    let m = mixed();
    let link = m.uplinks[0][0][0];
    let given = [
        allocation(
            "job-a",
            &[m.gpus[0][0], m.gpus[0][1], m.gpus[1][0]],
            &[m.gpus[1][3]],
            &[(link, 120_000), (m.nic_links[0][0][0][0], 40_000)],
            Committed,
        ),
        allocation(
            "job-b",
            &[m.gpus[2][2], m.gpus[3][2]],
            &[],
            &[(link, 30_000)],
            Running,
        ),
        allocation(
            "job-done",
            &[m.gpus[0][0], m.gpus[2][2]],
            &[m.gpus[3][3]],
            &[(link, 999)],
            Released,
        ),
    ];
    let deltas = given.iter().cloned().map(Delta::AddAllocation).collect();
    let snapshot = empty(&m).apply(&batch(2, deltas)).unwrap();
    assert_eq!(snapshot.revision(), rev(2));

    // The allocations themselves, by ID and in ID order.
    for allocation in &given {
        assert_eq!(snapshot.allocation(allocation.id()), Some(allocation));
    }
    assert_eq!(snapshot.allocation(&alloc("job-zzz")), None);
    let stored: Vec<&Allocation> = snapshot.allocations().values().collect();
    assert_eq!(stored, [&given[0], &given[1], &given[2]]);

    // Every GPU: held exactly as the occupying allocations say.
    let expected = occupancy_by_allocation(&snapshot);
    assert_eq!(expected.len(), 6, "job-done holds nothing");
    let mut measured = 0;
    for gpu in m.topology.gpus() {
        let want = expected.get(&gpu.id).cloned().unwrap_or(Occupancy::Free);
        assert_eq!(snapshot.occupancy(gpu.id), &want, "gpu {}", gpu.id);
        measured += 1;
    }
    assert_eq!(measured, 16);
    assert_eq!(
        snapshot.occupancy(m.gpus[0][1]),
        &Occupancy::Rank(alloc("job-a"))
    );
    assert_eq!(
        snapshot.occupancy(m.gpus[1][3]),
        &Occupancy::Spare(alloc("job-a"))
    );
    assert_eq!(
        snapshot.occupancy(m.gpus[3][2]),
        &Occupancy::Rank(alloc("job-b"))
    );
    assert_eq!(snapshot.occupancy(m.gpus[3][3]), &Occupancy::Free);

    // Capacity, rails and bandwidth follow.
    assert_eq!(snapshot.free(m.site, &H100Sxm), 4);
    assert_eq!(snapshot.free(m.site, &B200), 3);
    assert_eq!(snapshot.free(m.site, &Gb200), 3);
    assert_eq!(snapshot.free(m.node_domains[0], &H100Sxm), 2);
    let (p0, r0, r1) = (PlaneId::new(0), RailId::new(0), RailId::new(1));
    assert_eq!(snapshot.free_on_rail(m.site, p0, r0), 5);
    assert_eq!(snapshot.free_on_rail(m.site, p0, r1), 5);
    assert_eq!(snapshot.min_rail_free(m.leaves[0], p0), 1);
    assert_eq!(
        snapshot.headroom(link),
        360_000 - 150_000,
        "job-done's 999 is not held"
    );
    assert_eq!(snapshot.headroom(m.nic_links[0][0][0][0]), 320_000);
    assert_eq!(
        snapshot.placeable(m.site, &H100Sxm, 2),
        4,
        "a pair in each NVLink domain"
    );
    assert_consistent(&snapshot);

    // Built in one go from the same parts, the snapshot is the same.
    let rebuilt = ClusterSnapshot::from_parts(
        snapshot.topology().clone(),
        snapshot.config().clone(),
        rev(2),
        [],
        given.iter().cloned(),
        [],
    )
    .unwrap();
    assert_eq!(rebuilt.allocations(), snapshot.allocations());
    assert_eq!(rebuilt.capacity(), snapshot.capacity());
    assert_eq!(rebuilt.rails(), snapshot.rails());
    assert_eq!(rebuilt.bandwidth(), snapshot.bandwidth());
    assert_eq!(rebuilt.health(), snapshot.health());
}

/// Every kind of invalid batch is refused with the error that names the
/// problem, nothing of it is applied, and the snapshot stays usable.
#[test]
fn invalid_batches_are_rejected_whole() {
    let m = mixed();
    let link = m.uplinks[0][0][0];
    let held = m.gpus[0][0];
    let base = empty(&m)
        .apply(&batch(
            5,
            vec![
                Delta::AddAllocation(allocation(
                    "job-a",
                    &[held],
                    &[],
                    &[(link, 300_000)],
                    Committed,
                )),
                Delta::AddAllocation(allocation("job-done", &[m.gpus[3][3]], &[], &[], Released)),
                Delta::AddReservation(reservation(
                    "res-a",
                    "w",
                    &[(m.site, 2)],
                    ReservationState::Active,
                )),
                Delta::AddReservation(reservation(
                    "res-used",
                    "w",
                    &[(m.site, 2)],
                    ReservationState::Consumed,
                )),
            ],
        ))
        .unwrap();
    let free_gpu = m.gpus[1][1];
    let good = Delta::AddAllocation(allocation("job-good", &[free_gpu], &[], &[], Running));
    let add = |id: &str, ranks: &[GpuId], spares: &[GpuId], bandwidth: &[(LinkId, u64)]| {
        Delta::AddAllocation(allocation(id, ranks, spares, bandwidth, Running))
    };
    let index = |error: IndexError| DeltaError::Index(error);
    let illegal = |from: &str, to: &str| {
        index(IndexError::Model(ModelError::InvalidTransition {
            from: from.into(),
            to: to.into(),
        }))
    };

    // The bad deltas use a GPU of their own, so that what is refused is
    // the fault under test and not a clash with `job-good`.
    let other_gpu = m.gpus[1][2];
    let cases: Vec<(&str, Vec<Delta>, DeltaError)> = vec![
        (
            "a GPU another allocation holds",
            vec![add("job-b", &[m.gpus[0][1], held], &[], &[])],
            index(IndexError::GpuOccupied {
                gpu: held,
                by: alloc("job-a"),
            }),
        ),
        (
            "a spare another allocation holds",
            vec![add("job-b", &[m.gpus[0][1]], &[held], &[])],
            index(IndexError::GpuOccupied {
                gpu: held,
                by: alloc("job-a"),
            }),
        ),
        (
            "two allocations of one batch claiming one GPU",
            vec![
                add("job-b", &[other_gpu], &[], &[]),
                add("job-c", &[m.gpus[2][0], other_gpu], &[], &[]),
            ],
            index(IndexError::GpuOccupied {
                gpu: other_gpu,
                by: alloc("job-b"),
            }),
        ),
        (
            "a GPU the cluster does not have",
            vec![add("job-b", &[GpuId::new(16)], &[], &[])],
            index(IndexError::UnknownComponent("gpu/16".into())),
        ),
        (
            "an allocation ID in use",
            vec![add("job-a", &[other_gpu], &[], &[])],
            DeltaError::DuplicateAllocation(alloc("job-a")),
        ),
        (
            "an allocation ID in use by a finished allocation",
            vec![add("job-done", &[other_gpu], &[], &[])],
            DeltaError::DuplicateAllocation(alloc("job-done")),
        ),
        (
            "more bandwidth than the link admits",
            vec![add(
                "job-b",
                &[other_gpu],
                &[],
                &[(m.uplinks[1][0][0], 1), (link, 60_001)],
            )],
            index(IndexError::BandwidthExceeded { links: vec![link] }),
        ),
        (
            "bandwidth on a link the cluster does not have",
            vec![add("job-b", &[other_gpu], &[], &[(LinkId::new(999), 1)])],
            index(IndexError::UnknownComponent("link/999".into())),
        ),
        (
            "removing an allocation that does not exist",
            vec![Delta::RemoveAllocation(alloc("job-x"))],
            DeltaError::UnknownAllocation(alloc("job-x")),
        ),
        (
            "moving an allocation that does not exist",
            vec![set_state("job-x", Running)],
            DeltaError::UnknownAllocation(alloc("job-x")),
        ),
        (
            "skipping states",
            vec![set_state("job-a", Running)],
            illegal("committed", "running"),
        ),
        (
            "moving to the state the allocation is in",
            vec![set_state("job-a", Committed)],
            illegal("committed", "committed"),
        ),
        (
            "reviving a finished allocation",
            vec![set_state("job-done", Running)],
            illegal("released", "running"),
        ),
        (
            "removing an allocation twice",
            vec![
                Delta::RemoveAllocation(alloc("job-a")),
                Delta::RemoveAllocation(alloc("job-a")),
            ],
            DeltaError::UnknownAllocation(alloc("job-a")),
        ),
        (
            "a reservation ID in use",
            vec![Delta::AddReservation(reservation(
                "res-a",
                "w",
                &[(m.site, 1)],
                ReservationState::Active,
            ))],
            DeltaError::DuplicateReservation(reservation_id("res-a")),
        ),
        (
            "a reservation on a domain the cluster does not have",
            vec![Delta::AddReservation(reservation(
                "res-b",
                "w",
                &[(m.site, 1), (topsched_model::ids::DomainId::new(999), 1)],
                ReservationState::Active,
            ))],
            index(IndexError::UnknownComponent("domain/999".into())),
        ),
        (
            "removing a reservation that does not exist",
            vec![Delta::RemoveReservation(reservation_id("res-x"))],
            DeltaError::UnknownReservation(reservation_id("res-x")),
        ),
        (
            "moving a reservation that does not exist",
            vec![Delta::SetReservationState {
                id: reservation_id("res-x"),
                state: ReservationState::Expired,
            }],
            DeltaError::UnknownReservation(reservation_id("res-x")),
        ),
        (
            "moving a finished reservation",
            vec![Delta::SetReservationState {
                id: reservation_id("res-used"),
                state: ReservationState::Cancelled,
            }],
            illegal("consumed", "cancelled"),
        ),
        (
            "moving a reservation to Active",
            vec![Delta::SetReservationState {
                id: reservation_id("res-a"),
                state: ReservationState::Active,
            }],
            illegal("active", "active"),
        ),
        (
            "health of a component the cluster does not have",
            vec![Delta::Health(record(
                ComponentRef::Gpu(GpuId::new(16)),
                HealthState::Suspect,
                1,
            ))],
            index(IndexError::UnknownComponent("gpu/16".into())),
        ),
    ];

    let mut rejected = 0;
    for (what, bad, expected) in cases {
        // The bad deltas go last, behind a delta that is fine on its own:
        // if the batch were applied piecemeal, `job-good` would get in.
        let mut deltas = vec![good.clone()];
        deltas.extend(bad);
        assert_eq!(
            base.apply(&batch(6, deltas)).unwrap_err(),
            expected,
            "{what}"
        );
        rejected += 1;

        // Nothing of the batch happened, and the snapshot still works.
        assert_eq!(base.revision(), rev(5), "{what}");
        assert_eq!(base.allocation(&alloc("job-good")), None, "{what}");
        assert!(base.occupancy(free_gpu).is_free(), "{what}");
        assert_eq!(base.free(m.site, &H100Sxm), 7, "{what}");
        assert_eq!(base.headroom(link), 60_000, "{what}");
        assert_eq!(base.allocations().len(), 2, "{what}");
        assert_eq!(base.reservations().len(), 2, "{what}");
        assert_consistent(&base);
        let after = base.apply(&batch(6, vec![good.clone()])).unwrap();
        assert_eq!(
            after.occupancy(free_gpu),
            &Occupancy::Rank(alloc("job-good")),
            "{what}"
        );
    }

    // A batch must be newer than the snapshot, whatever is in it.
    for stale in [0, 4, 5] {
        for deltas in [vec![], vec![good.clone()]] {
            assert_eq!(
                base.apply(&batch(stale, deltas)).unwrap_err(),
                DeltaError::StaleRevision {
                    have: rev(5),
                    got: rev(stale)
                }
            );
            rejected += 1;
        }
    }
    println!("{rejected} invalid batches rejected, none of them partly applied");
    assert_eq!(rejected, 21 + 6);
}

// ---- Scenarios ----

#[test]
fn an_empty_snapshot_has_everything_free() {
    let m = mixed();
    let s = empty(&m);
    assert_eq!(s.revision(), rev(1));
    assert_eq!(s.topology().gpu_count(), 16);
    assert_eq!(s.free(m.site, &H100Sxm), 8);
    assert!(m.topology.gpus().all(|g| s.occupancy(g.id).is_free()));
    assert_eq!(
        s.gpu_health(m.gpus[0][0]),
        (Placeability::Placeable, risk(0))
    );
    assert!(s.allocations().is_empty() && s.reservations().is_empty());
    assert_eq!(s.headroom(m.uplinks[0][0][0]), 360_000);
    assert_consistent(&s);

    let bad = IndexConfig {
        degraded_share_bp: 10_001,
        ..IndexConfig::default()
    };
    assert!(ClusterSnapshot::empty(s.topology().clone(), Arc::new(bad), rev(0)).is_err());
}

#[test]
fn an_allocation_holds_its_hardware_until_it_reaches_a_final_state() {
    let m = mixed();
    let link = m.uplinks[0][0][0];
    let gpus = [m.gpus[0][0], m.gpus[0][1]];
    let add = Delta::AddAllocation(allocation(
        "job-a",
        &gpus,
        &[m.gpus[0][2]],
        &[(link, 1_000)],
        Committed,
    ));
    let mut s = empty(&m).apply(&batch(2, vec![add.clone()])).unwrap();

    let mut revision = 2;
    for state in [FabricReady, Bound, Running, Releasing] {
        revision += 1;
        s = s
            .apply(&batch(revision, vec![set_state("job-a", state)]))
            .unwrap();
        assert_eq!(s.allocation(&alloc("job-a")).unwrap().state(), state);
        assert_eq!(s.free(m.site, &H100Sxm), 5, "{state} still holds the GPUs");
        assert_eq!(
            s.headroom(link),
            359_000,
            "{state} still holds the bandwidth"
        );
        assert_consistent(&s);
    }
    let done = s
        .apply(&batch(9, vec![set_state("job-a", Released)]))
        .unwrap();
    assert_eq!(done.free(m.site, &H100Sxm), 8);
    assert_eq!(done.headroom(link), 360_000);
    assert!(done.occupancy(m.gpus[0][2]).is_free());
    assert_eq!(
        done.allocation(&alloc("job-a")).unwrap().state(),
        Released,
        "kept on record"
    );
    assert_consistent(&done);
    // The earlier snapshot is untouched.
    assert_eq!(s.free(m.site, &H100Sxm), 5);

    // The GPUs can go to someone else in the same batch that frees them.
    let handed_over = s
        .apply(&batch(
            9,
            vec![
                set_state("job-a", Released),
                Delta::AddAllocation(allocation("job-b", &gpus, &[], &[], Committed)),
            ],
        ))
        .unwrap();
    assert_eq!(
        handed_over.occupancy(gpus[0]),
        &Occupancy::Rank(alloc("job-b"))
    );
    assert_consistent(&handed_over);

    // Rolling back and removing free the hardware too.
    let fresh = empty(&m).apply(&batch(2, vec![add])).unwrap();
    for delta in [
        set_state("job-a", RolledBack),
        Delta::RemoveAllocation(alloc("job-a")),
    ] {
        let after = fresh.apply(&batch(3, vec![delta])).unwrap();
        assert_eq!(after.free(m.site, &H100Sxm), 8);
        assert_eq!(after.headroom(link), 360_000);
        assert_consistent(&after);
    }
    let removed = fresh
        .apply(&batch(3, vec![Delta::RemoveAllocation(alloc("job-a"))]))
        .unwrap();
    assert_eq!(removed.allocation(&alloc("job-a")), None);
}

#[test]
fn an_allocation_added_in_a_final_state_is_recorded_and_holds_nothing() {
    let m = mixed();
    let gpu = m.gpus[0][0];
    let old = allocation(
        "job-old",
        &[gpu],
        &[],
        &[(m.uplinks[0][0][0], 500_000)],
        RolledBack,
    );
    let s = empty(&m)
        .apply(&batch(2, vec![Delta::AddAllocation(old.clone())]))
        .unwrap();
    assert_eq!(s.allocation(old.id()), Some(&old));
    assert!(s.occupancy(gpu).is_free());
    assert_eq!(s.headroom(m.uplinks[0][0][0]), 360_000);
    // Removing it frees nothing, and does not trip over what it never held.
    let s = s
        .apply(&batch(3, vec![Delta::RemoveAllocation(alloc("job-old"))]))
        .unwrap();
    assert_eq!(s.free(m.site, &H100Sxm), 8);
    assert_consistent(&s);
}

#[test]
fn reservations_claim_capacity_only_while_active() {
    let m = mixed();
    let (big, small) = (workload("w-big"), workload("w-small"));
    let s = empty(&m)
        .apply(&batch(
            2,
            vec![
                Delta::AddReservation(reservation(
                    "res-a",
                    "w-big",
                    &[(m.nvlinks[2], 3)],
                    ReservationState::Active,
                )),
                Delta::AddReservation(reservation(
                    "res-b",
                    "w-small",
                    &[(m.leaves[1], 1)],
                    ReservationState::Active,
                )),
                Delta::AddReservation(reservation(
                    "res-c",
                    "w-big",
                    &[(m.site, 9)],
                    ReservationState::Expired,
                )),
            ],
        ))
        .unwrap();
    assert_eq!(
        s.reservation(&reservation_id("res-a"))
            .unwrap()
            .total_gpus(),
        3
    );
    assert_eq!(s.reservations().len(), 3);
    // Claims do not change what is free.
    assert_eq!(s.free(m.site, &B200), 4);
    assert_eq!(
        s.capacity().reserved_claims(m.site, &B200),
        4,
        "the Expired one is not counted"
    );

    // Each workload sees the other's claims, not its own.
    assert_eq!(s.available_for(m.site, &B200, &big), 3, "less res-b");
    assert_eq!(s.available_for(m.site, &B200, &small), 1, "less res-a");
    assert_eq!(
        s.available_for(m.site, &B200, &workload("w-other")),
        0,
        "less both"
    );
    assert_eq!(
        s.available_for(m.site, &H100Sxm, &workload("w-other")),
        4,
        "8 less 4"
    );
    // Inside the NVLink domain only res-a counts; res-b is on the leaf above.
    assert_eq!(s.available_for(m.nvlinks[2], &Gb200, &big), 4);
    assert_eq!(s.available_for(m.nvlinks[2], &Gb200, &small), 1);
    // Elsewhere nobody has claimed anything.
    assert_eq!(s.available_for(m.leaves[0], &H100Sxm, &small), 8);
    assert_eq!(
        s.available_for(m.site, &GpuModel::B300, &big),
        0,
        "no such GPUs"
    );
    assert_consistent(&s);

    // Consuming or removing a reservation lets go of its claims.
    let consumed = s
        .apply(&batch(
            3,
            vec![Delta::SetReservationState {
                id: reservation_id("res-a"),
                state: ReservationState::Consumed,
            }],
        ))
        .unwrap();
    assert_eq!(consumed.available_for(m.site, &B200, &small), 4);
    assert_eq!(
        consumed
            .reservation(&reservation_id("res-a"))
            .unwrap()
            .state(),
        ReservationState::Consumed
    );
    assert_consistent(&consumed);
    let removed = consumed
        .apply(&batch(
            4,
            vec![
                Delta::RemoveReservation(reservation_id("res-b")),
                Delta::RemoveReservation(reservation_id("res-a")),
                Delta::RemoveReservation(reservation_id("res-c")),
            ],
        ))
        .unwrap();
    assert_eq!(removed.capacity().reserved_claims(m.site, &B200), 0);
    assert!(removed.reservations().is_empty());
    assert_consistent(&removed);
}

#[test]
fn health_reaches_every_index() {
    let m = mixed();
    let link = m.uplinks[1][0][0];
    let s = empty(&m)
        .apply(&batch(
            2,
            vec![Delta::AddAllocation(allocation(
                "job-a",
                &[m.gpus[2][0]],
                &[],
                &[(link, 300_000)],
                Running,
            ))],
        ))
        .unwrap();
    let s = s
        .apply(&batch(
            3,
            vec![
                Delta::Health(record(
                    ComponentRef::Node(m.nodes[3]),
                    HealthState::Quarantined,
                    600,
                )),
                Delta::Health(record(
                    ComponentRef::Nic(m.nics[0][1][0]),
                    HealthState::InRepair,
                    1,
                )),
                Delta::Health(record(ComponentRef::Link(link), HealthState::Degraded, 1)),
            ],
        ))
        .unwrap();
    assert_eq!(
        s.gpu_health(m.gpus[3][0]),
        (Placeability::Excluded, risk(600))
    );
    assert_eq!(s.free(m.site, &Gb200), 0);
    assert_eq!(s.capacity().excluded(m.site, &Gb200), 4);
    assert_eq!(
        s.free_on_rail(m.leaves[0], PlaneId::new(0), RailId::new(1)),
        2,
        "one NIC is out"
    );
    assert_eq!(
        s.free_on_rail(m.leaves[0], PlaneId::new(1), RailId::new(1)),
        4
    );
    assert_eq!(
        s.bandwidth().committed(link),
        300_000,
        "the commitment stays"
    );
    assert_eq!(s.headroom(link), 0);
    assert_eq!(s.health().records().count(), 3);
    assert_consistent(&s);

    // The degraded link admits no new work, but its allocation can leave.
    let more = Delta::AddAllocation(allocation(
        "job-b",
        &[m.gpus[2][1]],
        &[],
        &[(link, 1)],
        Running,
    ));
    assert_eq!(
        s.apply(&batch(4, vec![more])).unwrap_err(),
        DeltaError::Index(IndexError::BandwidthExceeded { links: vec![link] })
    );
    let left = s
        .apply(&batch(4, vec![Delta::RemoveAllocation(alloc("job-a"))]))
        .unwrap();
    assert_eq!(left.headroom(link), 180_000);
    assert_consistent(&left);
}

#[test]
fn a_batch_copies_only_what_it_writes_to() {
    let m = mixed();
    let base = empty(&m)
        .apply(&batch(
            2,
            vec![
                Delta::AddAllocation(allocation("job-a", &[m.gpus[0][0]], &[], &[], Running)),
                Delta::AddReservation(reservation(
                    "res-a",
                    "w",
                    &[(m.site, 1)],
                    ReservationState::Active,
                )),
            ],
        ))
        .unwrap();

    /// Which of the six parts two snapshots share:
    /// health, capacity, rails, bandwidth, allocations, reservations.
    fn shared(a: &ClusterSnapshot, b: &ClusterSnapshot) -> [bool; 6] {
        assert!(
            Arc::ptr_eq(a.topology(), b.topology()),
            "the topology is never copied"
        );
        assert!(Arc::ptr_eq(a.config(), b.config()), "nor is the config");
        [
            Arc::ptr_eq(a.health(), b.health()),
            Arc::ptr_eq(a.capacity(), b.capacity()),
            Arc::ptr_eq(a.rails(), b.rails()),
            Arc::ptr_eq(a.bandwidth(), b.bandwidth()),
            Arc::ptr_eq(a.allocations(), b.allocations()),
            Arc::ptr_eq(a.reservations(), b.reservations()),
        ]
    }
    let (y, n) = (true, false);
    let link = m.uplinks[0][0][0];
    let health = |component, state| Delta::Health(record(component, state, 5));
    let cases: Vec<(&str, Vec<Delta>, [bool; 6])> = vec![
        ("nothing", vec![], [y, y, y, y, y, y]),
        (
            "a GPU fails",
            vec![health(
                ComponentRef::Gpu(m.gpus[1][0]),
                HealthState::Quarantined,
            )],
            [n, n, n, y, y, y],
        ),
        (
            "a NIC fails",
            vec![health(
                ComponentRef::Nic(m.nics[1][0][0]),
                HealthState::Quarantined,
            )],
            [n, y, n, y, y, y],
        ),
        (
            "a link degrades",
            vec![health(ComponentRef::Link(link), HealthState::Degraded)],
            [n, y, y, n, y, y],
        ),
        (
            "a switch is suspect",
            vec![health(
                ComponentRef::Switch(m.spines[0]),
                HealthState::Suspect,
            )],
            [n, y, y, y, y, y],
        ),
        (
            "an allocation without bandwidth",
            vec![Delta::AddAllocation(allocation(
                "job-b",
                &[m.gpus[1][0]],
                &[],
                &[],
                Running,
            ))],
            [y, n, n, y, n, y],
        ),
        (
            "an allocation with bandwidth",
            vec![Delta::AddAllocation(allocation(
                "job-b",
                &[m.gpus[1][0]],
                &[],
                &[(link, 1)],
                Running,
            ))],
            [y, n, n, n, n, y],
        ),
        (
            "an allocation that holds nothing",
            vec![Delta::AddAllocation(allocation(
                "job-b",
                &[m.gpus[1][0]],
                &[],
                &[(link, 1)],
                Released,
            ))],
            [y, y, y, y, n, y],
        ),
        (
            "a state change that keeps the hardware",
            vec![set_state("job-a", Releasing)],
            [y, y, y, y, n, y],
        ),
        (
            "an allocation leaves",
            vec![Delta::RemoveAllocation(alloc("job-a"))],
            [y, n, n, y, n, y],
        ),
        (
            "a reservation",
            vec![Delta::AddReservation(reservation(
                "res-b",
                "w",
                &[(m.leaves[0], 1)],
                ReservationState::Active,
            ))],
            [y, n, y, y, y, n],
        ),
        (
            "a reservation that claims nothing",
            vec![Delta::AddReservation(reservation(
                "res-b",
                "w",
                &[(m.leaves[0], 1)],
                ReservationState::Cancelled,
            ))],
            [y, y, y, y, y, n],
        ),
        (
            "a reservation ends",
            vec![Delta::RemoveReservation(reservation_id("res-a"))],
            [y, n, y, y, y, n],
        ),
    ];
    for (what, deltas, expected) in cases {
        let next = base.apply(&batch(3, deltas)).unwrap();
        assert_eq!(shared(&base, &next), expected, "{what}");
        assert_eq!(next.revision(), rev(3));
        assert_consistent(&next);
    }
    // The snapshot the batches were applied to never moved.
    assert_eq!(base.revision(), rev(2));
    assert_eq!(base.free(m.site, &H100Sxm), 7);
    assert_consistent(&base);
    // A plain clone shares everything.
    assert_eq!(shared(&base, &base.clone()), [y; 6]);
}

#[test]
fn from_parts_builds_the_state_a_history_of_batches_leads_to() {
    let m = mixed();
    let link = m.uplinks[0][1][1];
    let records = [
        record(ComponentRef::Domain(m.leaves[1]), HealthState::Suspect, 300),
        record(
            ComponentRef::Gpu(m.gpus[0][3]),
            HealthState::Quarantined,
            900,
        ),
        record(ComponentRef::Link(link), HealthState::Degraded, 10),
    ];
    let allocations = [
        allocation(
            "job-a",
            &[m.gpus[0][0], m.gpus[1][1]],
            &[m.gpus[1][2]],
            &[(link, 170_000)],
            Bound,
        ),
        allocation("job-b", &[m.gpus[2][0]], &[], &[], Releasing),
        allocation("job-c", &[m.gpus[2][0]], &[], &[], RolledBack),
    ];
    let reservations = [
        reservation(
            "res-a",
            "w-job-a",
            &[(m.leaves[0], 4)],
            ReservationState::Active,
        ),
        reservation("res-b", "w", &[(m.site, 1)], ReservationState::Cancelled),
    ];
    let built = ClusterSnapshot::from_parts(
        Arc::new(m.topology.clone()),
        Arc::default(),
        rev(7),
        records.iter().cloned(),
        allocations.iter().cloned(),
        reservations.iter().cloned(),
    )
    .unwrap();
    assert_eq!(built.revision(), rev(7));
    assert_consistent(&built);

    // The same facts arriving one batch at a time, in another order.
    let mut stepped = empty(&m);
    let deltas = allocations
        .iter()
        .cloned()
        .map(Delta::AddAllocation)
        .chain(reservations.iter().cloned().map(Delta::AddReservation))
        .chain(records.iter().cloned().map(Delta::Health));
    for (revision, delta) in (2..).zip(deltas) {
        stepped = stepped.apply(&batch(revision, vec![delta])).unwrap();
    }
    assert_eq!(stepped.health(), built.health());
    assert_eq!(stepped.capacity(), built.capacity());
    assert_eq!(stepped.rails(), built.rails());
    assert_eq!(stepped.bandwidth(), built.bandwidth());
    assert_eq!(stepped.allocations(), built.allocations());
    assert_eq!(stepped.reservations(), built.reservations());
    assert_eq!(
        built.available_for(m.leaves[0], &H100Sxm, &workload("w-job-a")),
        4
    );
    assert_eq!(
        built.available_for(m.leaves[0], &H100Sxm, &workload("w-job-b")),
        0
    );

    // Parts that contradict each other are refused.
    let parts = |allocations: Vec<Allocation>, reservations| {
        ClusterSnapshot::from_parts(
            Arc::new(m.topology.clone()),
            Arc::default(),
            rev(0),
            [],
            allocations,
            reservations,
        )
        .map(drop)
    };
    let one = |id: &str| allocation(id, &[m.gpus[0][0]], &[], &[], Running);
    assert_eq!(
        parts(vec![one("job-a"), one("job-b")], vec![]),
        Err(DeltaError::Index(IndexError::GpuOccupied {
            gpu: m.gpus[0][0],
            by: alloc("job-a")
        }))
    );
    assert_eq!(
        parts(
            vec![
                one("job-a"),
                allocation("job-a", &[m.gpus[0][1]], &[], &[], Released)
            ],
            vec![]
        ),
        Err(DeltaError::DuplicateAllocation(alloc("job-a")))
    );
    let res = || reservation("res-a", "w", &[(m.site, 1)], ReservationState::Active);
    assert_eq!(
        parts(vec![], vec![res(), res()]),
        Err(DeltaError::DuplicateReservation(reservation_id("res-a")))
    );
}

#[test]
fn snapshots_are_read_from_many_threads_while_new_ones_are_derived() {
    let m = mixed();
    let base = empty(&m);
    let site = m.site;
    let readers: Vec<_> = (0..4)
        .map(|_| {
            let snapshot = base.clone();
            std::thread::spawn(move || {
                (0..1_000)
                    .map(|_| snapshot.free(site, &H100Sxm))
                    .sum::<u32>()
            })
        })
        .collect();
    let mut latest = base.clone();
    for (revision, gpu) in (2..).zip(m.gpus[0]) {
        let name = format!("job-{revision}");
        let add = Delta::AddAllocation(allocation(&name, &[gpu], &[], &[], Running));
        latest = latest.apply(&batch(revision, vec![add])).unwrap();
    }
    for reader in readers {
        assert_eq!(
            reader.join().unwrap(),
            8_000,
            "readers see the snapshot they hold"
        );
    }
    assert_eq!(latest.free(site, &H100Sxm), 4);
    assert_eq!(base.free(site, &H100Sxm), 8);
}

#[test]
fn fragmentation_helpers_delegate_to_the_capacity_index() {
    let m = mixed();
    let s = empty(&m)
        .apply(&batch(
            2,
            vec![Delta::AddAllocation(allocation(
                "job-a",
                &[m.gpus[0][0]],
                &[],
                &[],
                Running,
            ))],
        ))
        .unwrap();
    assert_eq!(s.placeable(m.leaves[0], &H100Sxm, 4), 4);
    assert_eq!(
        s.largest_placeable_gang(TopologyLevel::NvlinkDomain, &H100Sxm, 4),
        (m.nvlinks[1], 4)
    );
    assert_eq!(s.fragmentation_bp(TopologyLevel::Site, &H100Sxm, 4), 4285);
    let report = s.fragmentation_report(&H100Sxm);
    assert_eq!(report.total_free, 7);
    assert_eq!(
        report
            .entry(TopologyLevel::Site, 4)
            .unwrap()
            .fragmentation_bp,
        4285
    );
}

#[test]
fn deltas_and_batches_round_trip_through_json() {
    let m = mixed();
    let original = batch(
        9,
        vec![
            Delta::AddAllocation(allocation(
                "job-a",
                &[m.gpus[0][0]],
                &[m.gpus[0][1]],
                &[(m.uplinks[0][0][0], 5)],
                Running,
            )),
            Delta::RemoveAllocation(alloc("job-a")),
            set_state("job-a", Releasing),
            Delta::AddReservation(reservation(
                "res-a",
                "w",
                &[(m.site, 2)],
                ReservationState::Active,
            )),
            Delta::RemoveReservation(reservation_id("res-a")),
            Delta::SetReservationState {
                id: reservation_id("res-a"),
                state: ReservationState::Expired,
            },
            Delta::Health(record(
                ComponentRef::Gpu(m.gpus[0][0]),
                HealthState::Suspect,
                5,
            )),
        ],
    );
    let json = serde_json::to_string(&original).unwrap();
    assert_eq!(serde_json::from_str::<DeltaBatch>(&json).unwrap(), original);
    assert!(
        json.contains(r#"{"set-allocation-state":{"id":"job-a","state":"releasing"}}"#),
        "{json}"
    );
    assert!(json.contains(r#"{"remove-reservation":"res-a"}"#), "{json}");
}

#[test]
fn delta_errors_name_the_problem() {
    assert_eq!(
        DeltaError::UnknownAllocation(alloc("job-a")).to_string(),
        "unknown allocation job-a"
    );
    assert_eq!(
        DeltaError::DuplicateReservation(reservation_id("res-a")).to_string(),
        "duplicate reservation res-a"
    );
    assert_eq!(
        DeltaError::StaleRevision {
            have: rev(5),
            got: rev(4)
        }
        .to_string(),
        "stale revision: the snapshot is at 5, the batch is for 4"
    );
    let inner = IndexError::UnknownComponent("gpu/9".into());
    assert_eq!(
        DeltaError::from(inner.clone()).to_string(),
        inner.to_string()
    );
}

#[test]
fn applying_in_place_gives_the_snapshot_apply_gives() {
    let topology = Arc::new(nvl72_racks());
    let racks = topology.domains_at(TopologyLevel::NvlinkDomain).to_vec();
    let start = ClusterSnapshot::empty(topology.clone(), Arc::default(), rev(0)).unwrap();
    let on = |rack: usize, from: usize, to: usize| topology.gpus_in(racks[rack])[from..to].to_vec();
    let batches = vec![
        batch(
            1,
            vec![
                Delta::AddAllocation(allocation("a", &on(0, 0, 8), &on(0, 8, 9), &[], Committed)),
                Delta::AddAllocation(allocation("b", &on(1, 0, 16), &[], &[], Running)),
                Delta::AddReservation(reservation(
                    "r",
                    "w",
                    &[(racks[2], 40)],
                    ReservationState::Active,
                )),
            ],
        ),
        batch(
            2,
            vec![
                set_state("a", FabricReady),
                set_state("b", Releasing),
                Delta::Health(record(
                    ComponentRef::Gpu(on(3, 0, 1)[0]),
                    HealthState::Quarantined,
                    0,
                )),
            ],
        ),
        batch(
            5,
            vec![
                set_state("b", Released),
                Delta::RemoveAllocation(alloc("b")),
                Delta::SetReservationState {
                    id: reservation_id("r"),
                    state: ReservationState::Cancelled,
                },
                Delta::RemoveReservation(reservation_id("r")),
            ],
        ),
        // A batch without deltas still moves the revision.
        batch(6, vec![]),
    ];
    let mut copied = start.clone();
    let mut in_place = start.clone();
    for batch in &batches {
        copied = copied.apply(batch).unwrap();
        in_place.apply_in_place(batch).unwrap();
        assert_eq!(in_place.revision(), copied.revision());
        assert_eq!(in_place.allocations(), copied.allocations());
        assert_eq!(in_place.reservations(), copied.reservations());
        assert_eq!(
            occupancy_by_allocation(&in_place),
            occupancy_by_allocation(&copied)
        );
        for &rack in &racks {
            assert_eq!(in_place.free(rack, &Gb200), copied.free(rack, &Gb200));
        }
        assert_consistent(&in_place);
    }
    // The snapshot it was cloned from is untouched: clones share
    // nothing that changes.
    assert_eq!(start.revision(), rev(0));
    assert!(start.allocations().is_empty());
    assert_consistent(&start);
}

#[test]
fn applying_in_place_refuses_what_apply_refuses() {
    let topology = Arc::new(nvl72_racks());
    let rack = topology.domains_at(TopologyLevel::NvlinkDomain)[0];
    let gpus = topology.gpus_in(rack)[..4].to_vec();
    let mut snapshot = ClusterSnapshot::empty(topology.clone(), Arc::default(), rev(3)).unwrap();
    // A revision that is not above the snapshot's: nothing is touched.
    for stale in [0, 3] {
        let add = Delta::AddAllocation(allocation("a", &gpus, &[], &[], Running));
        let error = snapshot
            .apply_in_place(&batch(stale, vec![add]))
            .unwrap_err();
        assert!(
            matches!(error, DeltaError::StaleRevision { .. }),
            "{error:?}"
        );
        assert_eq!(snapshot.revision(), rev(3));
        assert!(snapshot.allocations().is_empty());
        assert_consistent(&snapshot);
    }
    // A delta that is refused is reported as `apply` reports it.
    let bad = batch(4, vec![set_state("nobody", Running)]);
    let expected = snapshot.apply(&bad).unwrap_err();
    let mut scratch = snapshot.clone();
    assert_eq!(scratch.apply_in_place(&bad).unwrap_err(), expected);
    // The copy it was tried on is to be thrown away; the original is
    // as it was.
    assert_eq!(snapshot.revision(), rev(3));
    assert_consistent(&snapshot);
}
