//! Committed and admissible bandwidth per link.

mod common;

use std::collections::BTreeMap;

use topsched_index::{BandwidthLedger, HealthView, IndexConfig, IndexError};
use topsched_model::allocation::BandwidthReservation;
use topsched_model::error::ModelError;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::LinkId;
use topsched_model::topology::LinkKind;

use common::world::World;
use common::{mixed, Mixed, ETH_MBPS, IB_MBPS};

use HealthState::{Degraded, Healthy, Quarantined};

fn world() -> (Mixed, World) {
    let m = mixed();
    let world = World::new(m.topology.clone());
    (m, world)
}

fn hold(link: LinkId, mbps: u64) -> BandwidthReservation {
    BandwidthReservation::new(link, mbps).unwrap()
}

fn exceeded(links: &[LinkId]) -> Result<(), IndexError> {
    Err(IndexError::BandwidthExceeded {
        links: links.to_vec(),
    })
}

#[test]
fn admissible_is_the_configured_share_of_the_line_rate() {
    let (m, mut w) = world();
    let [ib, eth] = m.nic_links[0][0][0];
    assert_eq!(w.ledger.admissible(ib), IB_MBPS * 9 / 10);
    assert_eq!(w.ledger.admissible(eth), ETH_MBPS * 9 / 10);
    assert_eq!(w.ledger.headroom(ib), 360_000);
    assert_eq!(w.ledger.committed(ib), 0);
    w.assert_consistent();
}

#[test]
fn a_per_kind_override_replaces_the_default_share() {
    let m = mixed();
    let config = IndexConfig {
        per_kind_share_bp: BTreeMap::from([(LinkKind::Ethernet, 5_000)]),
        ..IndexConfig::default()
    };
    let mut w = World::with_config(m.topology.clone(), config);
    let [ib, eth] = m.nic_links[0][0][0];
    assert_eq!(w.ledger.admissible(ib), 360_000);
    assert_eq!(w.ledger.admissible(eth), 50_000);
    // The degraded share applies on top of the override.
    w.set_health(ComponentRef::Link(eth), Degraded, 1);
    assert_eq!(w.ledger.admissible(eth), 25_000);
    w.assert_consistent();
}

#[test]
fn an_invalid_config_is_refused() {
    let m = mixed();
    let config = IndexConfig {
        degraded_share_bp: 10_001,
        ..IndexConfig::default()
    };
    let health = HealthView::new(&m.topology);
    assert!(matches!(
        BandwidthLedger::new(&m.topology, &health, &config),
        Err(IndexError::Model(ModelError::InvalidQuantity {
            field: "degraded_share_bp",
            ..
        }))
    ));
}

#[test]
fn health_scales_admissible_and_keeps_commitments() {
    let (m, mut w) = world();
    let [link, _] = m.nic_links[1][0][1];
    w.reserve(&[hold(link, 300_000)]).unwrap();
    assert_eq!(w.ledger.headroom(link), 60_000);

    // Avoid: half of the admissible share. The commitment stays, even
    // though it is now above the line; headroom stops at zero.
    w.set_health(ComponentRef::Link(link), Degraded, 1);
    assert_eq!(w.ledger.admissible(link), 180_000);
    assert_eq!(w.ledger.committed(link), 300_000);
    assert_eq!(w.ledger.headroom(link), 0);
    assert_eq!(w.reserve(&[hold(link, 1)]), exceeded(&[link]));

    // Releasing part brings it back under the line.
    w.release_bandwidth(&[hold(link, 200_000)]);
    assert_eq!(w.ledger.committed(link), 100_000);
    assert_eq!(w.ledger.headroom(link), 80_000);
    w.reserve(&[hold(link, 80_000)]).unwrap();
    assert_eq!(w.ledger.headroom(link), 0);

    // Excluded: nothing is admissible, the commitment still stays.
    w.set_health(ComponentRef::Link(link), Quarantined, 1);
    assert_eq!(w.ledger.admissible(link), 0);
    assert_eq!(w.ledger.committed(link), 180_000);
    assert_eq!(w.ledger.headroom(link), 0);
    assert_eq!(w.reserve(&[hold(link, 1)]), exceeded(&[link]));

    w.set_health(ComponentRef::Link(link), Healthy, 0);
    assert_eq!(w.ledger.headroom(link), 180_000);
    w.assert_consistent();
}

#[test]
fn links_excluded_through_a_switch_admit_nothing() {
    let (m, mut w) = world();
    let switch = m.leaf_switches[1][0][0];
    let uplink = m.uplinks[1][0][0];
    let [nic_link, other] = m.nic_links[2][0][0];
    w.set_health(ComponentRef::Switch(switch), Quarantined, 1);
    assert_eq!(w.ledger.admissible(uplink), 0);
    assert_eq!(w.ledger.admissible(nic_link), 0);
    assert_eq!(
        w.ledger.admissible(other),
        90_000,
        "the link to switch B is fine"
    );
    w.set_health(ComponentRef::Switch(switch), Healthy, 0);
    assert_eq!(w.ledger.admissible(uplink), 360_000);
    w.assert_consistent();
}

#[test]
fn reserve_is_all_or_nothing_and_names_every_exceeded_link() {
    let (m, mut w) = world();
    let [a, b] = m.nic_links[0][0][0];
    let c = m.uplinks[0][0][0];
    w.reserve(&[hold(a, 350_000), hold(b, 80_000)]).unwrap();

    // `a` and `b` would be exceeded, `c` would not. Listed sorted,
    // whatever the order asked in.
    let request = [hold(c, 10_000), hold(b, 10_001), hold(a, 10_001)];
    assert_eq!(w.ledger.can_reserve(&request), Err(vec![a, b]));
    assert_eq!(w.reserve(&request), exceeded(&[a, b]));
    assert_eq!(
        w.ledger.committed(c),
        0,
        "nothing was committed, not even on c"
    );
    assert_eq!(w.ledger.committed(a), 350_000);

    // Exactly up to the line is fine.
    let request = [hold(c, 360_000), hold(b, 10_000), hold(a, 10_000)];
    assert_eq!(w.ledger.can_reserve(&request), Ok(()));
    w.reserve(&request).unwrap();
    assert_eq!(w.ledger.headroom(a), 0);
    assert_eq!(w.ledger.headroom(b), 0);
    assert_eq!(w.ledger.headroom(c), 0);
    w.assert_consistent();
}

#[test]
fn reservations_on_one_link_add_up() {
    let (m, mut w) = world();
    let [link, _] = m.nic_links[0][0][0];
    // Each fits alone; together they do not. The link is named once.
    let request = [hold(link, 200_000), hold(link, 200_000)];
    assert_eq!(w.reserve(&request), exceeded(&[link]));
    assert_eq!(w.ledger.committed(link), 0);

    w.reserve(&[hold(link, 200_000), hold(link, 160_000)])
        .unwrap();
    assert_eq!(w.ledger.committed(link), 360_000);
    w.release_bandwidth(&[hold(link, 160_000), hold(link, 200_000)]);
    assert_eq!(w.ledger.committed(link), 0);
    w.assert_consistent();
}

#[test]
fn an_empty_request_is_fine() {
    let (_, mut w) = world();
    assert_eq!(w.reserve(&[]), Ok(()));
    w.release_bandwidth(&[]);
    w.assert_consistent();
}

#[test]
fn huge_requests_are_refused_without_overflow() {
    let (m, mut w) = world();
    let [link, _] = m.nic_links[0][0][0];
    w.reserve(&[hold(link, 1)]).unwrap();
    let request = [hold(link, u64::MAX), hold(link, u64::MAX)];
    assert_eq!(w.reserve(&request), exceeded(&[link]));
    assert_eq!(w.ledger.committed(link), 1);
}

#[test]
fn unknown_links_are_refused() {
    let m = mixed();
    let health = HealthView::new(&m.topology);
    let mut ledger = BandwidthLedger::new(&m.topology, &health, &IndexConfig::default()).unwrap();
    let known = m.uplinks[0][0][0];
    let foreign = LinkId::new(999);
    let request = [hold(known, 1), hold(foreign, 1)];
    assert_eq!(ledger.can_reserve(&request), Err(vec![foreign]));
    assert_eq!(
        ledger.reserve(&request),
        Err(IndexError::UnknownComponent("link/999".into()))
    );
    assert_eq!(ledger.committed(known), 0);
}

/// Releasing more than is committed is a caller bug: loud in debug
/// builds, harmless in release builds.
#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "which has 10 committed"))]
fn release_never_underflows() {
    let m = mixed();
    let health = HealthView::new(&m.topology);
    let mut ledger = BandwidthLedger::new(&m.topology, &health, &IndexConfig::default()).unwrap();
    let link = m.uplinks[0][0][0];
    ledger.reserve(&[hold(link, 10)]).unwrap();
    ledger.release(&[hold(link, 11)]);
    assert_eq!(ledger.committed(link), 0);
    assert_eq!(ledger.headroom(link), 360_000);
}

#[test]
fn a_ledger_built_on_existing_health_starts_from_it() {
    let m = mixed();
    let mut health = HealthView::new(&m.topology);
    let [a, b] = m.nic_links[0][0][0];
    health.apply(
        &m.topology,
        common::record(ComponentRef::Link(a), Degraded, 1),
    );
    health.apply(
        &m.topology,
        common::record(ComponentRef::Link(b), Quarantined, 1),
    );
    let ledger = BandwidthLedger::new(&m.topology, &health, &IndexConfig::default()).unwrap();
    assert_eq!(ledger.admissible(a), 180_000);
    assert_eq!(ledger.admissible(b), 0);
}
