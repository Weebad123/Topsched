//! The fixtures are the clusters they say, and their facts hold: GPU
//! and NVLink domain counts, the switches between named GPUs, and the
//! largest gang of each group size, each checked against the core's
//! own answer. And a fixture snapshot is what its steps make it.

use topsched_testkit::fixtures::{
    all, degraded_link, dual_plane_small, one_nvl72_rack, oversubscribed_two_zone,
    two_node_two_rail, SnapshotFixture,
};
use topsched_testkit::topsched_core::model::allocation::AllocationState;
use topsched_testkit::topsched_core::model::health::{
    ComponentRef, HealthRecord, HealthState, Placeability, RiskScore,
};
use topsched_testkit::topsched_core::model::ids::{GpuId, Timestamp};
use topsched_testkit::topsched_core::model::topology::{Endpoint, TopologyLevel};
use topsched_testkit::TestkitError;

#[test]
fn every_fixture_is_the_cluster_its_facts_say() {
    for (topology, facts) in all() {
        let name = facts.name;
        assert_eq!(topology.gpu_count() as u32, facts.gpus, "{name}");
        assert_eq!(
            topology.domains_at(TopologyLevel::NvlinkDomain).len() as u32,
            facts.nvlink_domains,
            "{name}"
        );
        assert!(
            topology.gpus().all(|gpu| gpu.spec.model() == &facts.model),
            "{name}"
        );
        // Every GPU has a name, and the names are the IDs in order.
        assert_eq!(facts.gpu_names.len(), topology.gpu_count(), "{name}");
        // The switches between named GPUs, as the core counts them,
        // both ways round.
        for (a, b, hops) in &facts.hops {
            let (x, y) = (facts.gpu(a), facts.gpu(b));
            assert_eq!(topology.network_hops(x, y), *hops, "{name}: {a} to {b}");
            assert_eq!(topology.network_hops(y, x), *hops, "{name}: {b} to {a}");
            assert_eq!(facts.hops(b, a), Some(*hops));
        }
        // The largest gang of each group size, on the empty cluster.
        let snapshot = SnapshotFixture::new(topology).build().unwrap();
        for (group, gpus) in &facts.largest_gang {
            let (_, largest) =
                snapshot.largest_placeable_gang(TopologyLevel::Site, &facts.model, *group);
            assert_eq!(largest, *gpus, "{name}: groups of {group}");
        }
        assert!(snapshot.check().is_empty(), "{name}");
        println!(
            "fixture {name}: {} GPUs, {} NVLink domains, {} distances and {} gang sizes as \
             stated",
            facts.gpus,
            facts.nvlink_domains,
            facts.hops.len(),
            facts.largest_gang.len()
        );
    }
}

#[test]
fn the_fixtures_have_what_makes_each_of_them_what_it_is() {
    // Two rails: GPUs on different rails of different hosts are not
    // joined.
    let (_, facts) = two_node_two_rail();
    assert_eq!(facts.hops("n0g0", "n1g1"), Some(None));

    // One rack: every GPU in one NVLink domain.
    let (rack, facts) = one_nvl72_rack();
    let domain = rack.gpu(facts.gpu("t0g0")).unwrap().nvlink_domain;
    assert!(rack.gpus().all(|gpu| gpu.nvlink_domain == domain));

    // Two zones: every uplink at 2:1, and only the uplinks.
    let (zones, facts) = oversubscribed_two_zone();
    for name in [
        "leaf0-spine0",
        "leaf0-spine1",
        "leaf1-spine0",
        "leaf1-spine1",
    ] {
        let link = zones.link(facts.link(name)).unwrap();
        assert_eq!(link.oversubscription_bp(), 20_000, "{name}");
        assert!(matches!(
            (link.a(), link.b()),
            (Endpoint::Switch(_), Endpoint::Switch(_))
        ));
    }
    assert_eq!(
        zones
            .links()
            .filter(|link| link.oversubscription_bp() == 20_000)
            .count(),
        4
    );

    // Two planes: every GPU has a NIC on each.
    let (planes, _) = dual_plane_small();
    for gpu in planes.gpus() {
        let on: Vec<u32> = planes
            .nics_of(gpu.id)
            .iter()
            .map(|nic| planes.nic(*nic).unwrap().plane().get())
            .collect();
        assert!(on.contains(&0) && on.contains(&1), "GPU {}: {on:?}", gpu.id);
    }

    // A degraded link: a quarter of the line rate, beside a healthy one.
    let (degraded, facts) = degraded_link();
    let slow = degraded
        .link(facts.link("degraded"))
        .unwrap()
        .bandwidth_mbps();
    let fast = degraded
        .link(facts.link("healthy"))
        .unwrap()
        .bandwidth_mbps();
    assert_eq!(slow * 4, fast);
}

#[test]
fn a_snapshot_fixture_is_what_its_steps_make_it() {
    let (topology, facts) = two_node_two_rail();
    let quarantined = HealthRecord::new(
        ComponentRef::Gpu(facts.gpu("n1g1")),
        HealthState::Quarantined,
        RiskScore::MAX,
        vec!["test".into()],
        Timestamp::UNIX_EPOCH,
    );
    let nvl1 = topology.gpu(facts.gpu("n1g0")).unwrap().nvlink_domain;
    let snapshot = SnapshotFixture::new(topology)
        .occupy(&[facts.gpu("n0g0"), facts.gpu("n0g1")], "train")
        .health(quarantined)
        .reserve("rsv-0", "serve", nvl1, 1)
        .build()
        .unwrap();
    // Two GPUs held by one Running allocation; one quarantined; one
    // reserved; and the indexes agree with all of it.
    let allocations = snapshot.allocations();
    assert_eq!(allocations.len(), 1);
    let allocation = allocations.values().next().unwrap();
    assert_eq!(allocation.id().as_str(), "train-a0");
    assert_eq!(allocation.state(), AllocationState::Running);
    assert_eq!(
        allocation.partitions().len(),
        1,
        "one NVLink domain, one partition"
    );
    assert_eq!(
        snapshot.gpu_health(facts.gpu("n1g1")).0,
        Placeability::Excluded
    );
    assert_eq!(snapshot.reservations().len(), 1);
    assert!(snapshot.check().is_empty());
    // Revision 1 empty, and one more for each of the three steps.
    assert_eq!(snapshot.revision().get(), 4);
    // Only GPU n1g0 is free and placeable.
    let (_, largest) = snapshot.largest_placeable_gang(TopologyLevel::Site, &facts.model, 1);
    assert_eq!(largest, 1);
}

#[test]
fn a_snapshot_fixture_that_cannot_be_made_says_why() {
    let (topology, facts) = two_node_two_rail();
    // One GPU held twice.
    let twice = SnapshotFixture::new(topology.clone())
        .occupy(&[facts.gpu("n0g0")], "a")
        .occupy(&[facts.gpu("n0g0")], "b")
        .build();
    assert!(
        matches!(&twice, Err(TestkitError::Unsatisfiable(why)) if why.contains("step 1")),
        "{twice:?}"
    );
    // A GPU the cluster does not have.
    let missing = SnapshotFixture::new(topology.clone())
        .occupy(&[GpuId::new(99)], "a")
        .build();
    assert!(
        matches!(&missing, Err(TestkitError::Unsatisfiable(why)) if why.contains("no GPU 99")),
        "{missing:?}"
    );
    // A name that is no ID.
    let named = SnapshotFixture::new(topology)
        .occupy(&[facts.gpu("n0g0")], "Not An Id")
        .build();
    assert!(named.is_err());
}
