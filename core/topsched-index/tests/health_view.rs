//! Effective health: inheritance rules, change sets and stored records.

mod common;

use topsched_index::{HealthView, IndexError};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability, RiskScore};
use topsched_model::ids::{GpuId, LinkId, NicId, PlaneId, Timestamp};

use common::world::World;
use common::{mixed, record, risk, Mixed};

use HealthState::{Degraded, Healthy, InRepair, Quarantined, Suspect};
use Placeability::{Avoid, Excluded, Placeable};

const CLEAR: (Placeability, RiskScore) = (Placeable, RiskScore::MIN);

fn world() -> (Mixed, World) {
    let m = mixed();
    let world = World::new(m.topology.clone());
    (m, world)
}

#[test]
fn a_new_view_has_everything_placeable() {
    let m = mixed();
    let view = HealthView::new(&m.topology);
    assert!(m.topology.gpus().all(|g| view.gpu(g.id) == CLEAR));
    assert!(m.topology.nics().all(|n| view.nic(n.id()) == CLEAR));
    assert!(m.topology.links().all(|l| view.link(l.id()) == CLEAR));
    assert!(m.topology.switches().all(|s| view.switch(s.id) == CLEAR));
    assert_eq!(view.records().count(), 0);
}

#[test]
fn a_gpu_record_touches_that_gpu_only() {
    let (m, mut w) = world();
    let gpu = m.gpus[1][2];
    let changed = w.set_health(ComponentRef::Gpu(gpu), Suspect, 300);
    assert_eq!(changed.gpus(), [gpu]);
    assert!(changed.nics().is_empty() && changed.links().is_empty());
    assert_eq!(w.health.gpu(gpu), (Avoid, risk(300)));
    assert_eq!(w.health.gpu(m.gpus[1][3]), CLEAR);
    w.assert_consistent();
}

#[test]
fn a_later_record_replaces_the_earlier_one() {
    let (m, mut w) = world();
    let gpu = ComponentRef::Gpu(m.gpus[0][0]);
    w.set_health(gpu, Quarantined, 900);
    assert_eq!(w.health.gpu(m.gpus[0][0]), (Excluded, risk(900)));

    // Replacing lowers the state: nothing of the old record lingers.
    let changed = w.set_health(gpu, Healthy, 0);
    assert_eq!(changed.gpus(), [m.gpus[0][0]]);
    assert_eq!(w.health.gpu(m.gpus[0][0]), CLEAR);
    assert_eq!(w.health.records().count(), 1);
    assert_eq!(w.health.record(gpu).unwrap().state(), Healthy);
    w.assert_consistent();
}

#[test]
fn a_change_of_risk_alone_is_reported() {
    let (m, mut w) = world();
    let gpu = ComponentRef::Gpu(m.gpus[0][0]);
    w.set_health(gpu, Suspect, 100);
    let changed = w.set_health(gpu, Degraded, 250);
    assert_eq!(changed.gpus(), [m.gpus[0][0]]);
    assert_eq!(w.health.gpu(m.gpus[0][0]), (Avoid, risk(250)));
}

#[test]
fn a_record_that_changes_nothing_reports_nothing_but_is_stored() {
    let (m, mut w) = world();
    let gpu = ComponentRef::Gpu(m.gpus[0][0]);
    w.set_health(gpu, Suspect, 100);
    let newer = HealthRecord::new(
        gpu,
        Degraded, // Still Avoid.
        risk(100),
        vec!["xid-79".into()],
        Timestamp::from_millis(7),
    );
    assert!(w.apply(newer.clone()).is_empty());
    assert_eq!(w.health.record(gpu), Some(&newer));
    w.assert_consistent();
}

#[test]
fn a_node_record_reaches_its_gpus_and_nics() {
    let (m, mut w) = world();
    let changed = w.set_health(ComponentRef::Node(m.nodes[2]), Degraded, 400);
    assert_eq!(changed.gpus(), m.gpus[2]);
    let nics: Vec<NicId> = m.nics[2].iter().flatten().copied().collect();
    assert_eq!(changed.nics(), nics);
    assert!(changed.links().is_empty());
    for gpu in m.gpus[2] {
        assert_eq!(w.health.gpu(gpu), (Avoid, risk(400)));
    }
    for nic in nics {
        assert_eq!(w.health.nic(nic), (Avoid, risk(400)));
    }
    // The other node of the same NVLink domain is untouched.
    assert_eq!(w.health.gpu(m.gpus[3][0]), CLEAR);
    w.assert_consistent();
}

#[test]
fn a_domain_record_reaches_its_whole_subtree_at_every_level() {
    let (m, mut w) = world();

    // A PCIe switch domain: its two GPUs and two NICs.
    let changed = w.set_health(ComponentRef::Domain(m.pcie[0][1]), Suspect, 50);
    assert_eq!(changed.gpus(), [m.gpus[0][2], m.gpus[0][3]]);
    assert_eq!(changed.nics(), m.nics[0][1]);

    // An NVLink domain of two nodes.
    let changed = w.set_health(ComponentRef::Domain(m.nvlinks[2]), Suspect, 60);
    let gpus: Vec<GpuId> = m.gpus[2].into_iter().chain(m.gpus[3]).collect();
    assert_eq!(changed.gpus(), gpus);
    assert_eq!(changed.nics().len(), 8);

    // A leaf: GPUs, NICs and the leaf's own switches, but not the spines.
    w.set_health(ComponentRef::Domain(m.leaves[0]), Degraded, 70);
    assert_eq!(w.health.gpu(m.gpus[1][0]), (Avoid, risk(70)));
    assert_eq!(w.health.nic(m.nics[1][0][0]), (Avoid, risk(70)));
    assert_eq!(w.health.switch(m.leaf_switches[0][1][0]), (Avoid, risk(70)));
    assert_eq!(w.health.switch(m.leaf_switches[1][1][0]), CLEAR);
    assert_eq!(w.health.switch(m.spines[0]), CLEAR);
    // The narrower record's risk is beaten by the wider one's.
    assert_eq!(w.health.gpu(m.gpus[0][2]), (Avoid, risk(70)));

    // The site: everything, spines included.
    let changed = w.set_health(ComponentRef::Domain(m.site), Suspect, 999);
    assert_eq!(changed.gpus().len(), 16);
    assert_eq!(changed.nics().len(), 16);
    assert!(
        changed.links().is_empty(),
        "an Avoid switch leaves its links alone"
    );
    assert_eq!(w.health.switch(m.spines[1]), (Avoid, risk(999)));
    w.assert_consistent();
}

#[test]
fn an_excluded_domain_takes_its_switches_links_with_it() {
    let (m, mut w) = world();
    let changed = w.set_health(ComponentRef::Domain(m.leaves[1]), InRepair, 10);
    // Leaf 1 holds nodes 2 and 3 and four leaf switches. Every link of
    // those switches is Excluded: 16 NIC links and 4 uplinks.
    assert_eq!(changed.gpus().len(), 8);
    assert_eq!(changed.nics().len(), 8);
    assert_eq!(changed.links().len(), 20);
    let uplink = m.uplinks[1][0][0];
    assert_eq!(w.health.link(uplink), (Excluded, RiskScore::MIN));
    assert_eq!(w.health.link(m.uplinks[0][0][0]), CLEAR);
    w.assert_consistent();
}

#[test]
fn a_plane_record_reaches_nics_and_switches_but_not_gpus() {
    let (m, mut w) = world();
    let changed = w.set_health(ComponentRef::Plane(PlaneId::new(1)), Degraded, 120);
    assert!(changed.gpus().is_empty());
    assert_eq!(changed.nics().len(), 8);
    assert!(changed.links().is_empty());
    assert_eq!(w.health.nic(m.nics[0][0][1]), (Avoid, risk(120)));
    assert_eq!(w.health.nic(m.nics[0][0][0]), CLEAR);
    assert_eq!(w.health.switch(m.spines[1]), (Avoid, risk(120)));
    assert_eq!(w.health.switch(m.spines[0]), CLEAR);
    assert_eq!(w.health.gpu(m.gpus[0][0]), CLEAR);
    w.assert_consistent();

    // Excluding the plane excludes its switches, so their links, so the
    // NICs — which the plane record excludes directly as well.
    let changed = w.set_health(ComponentRef::Plane(PlaneId::new(1)), Quarantined, 120);
    assert_eq!(changed.links().len(), 16 + 4);
    assert_eq!(w.health.nic(m.nics[3][1][1]), (Excluded, risk(120)));
    w.assert_consistent();
}

#[test]
fn links_follow_excluded_switches_and_nics_follow_their_links() {
    let (m, mut w) = world();
    let nic = m.nics[0][0][0];
    let [link_a, link_b] = m.nic_links[0][0][0];
    let [switch_a, switch_b] = m.leaf_switches[0][0];

    // Rule 4: switch A goes, and so does every link touching it — the
    // links of the four NICs of leaf 0 on plane 0, and A's uplink.
    let changed = w.set_health(ComponentRef::Switch(switch_a), Quarantined, 800);
    let mut links: Vec<LinkId> = vec![m.uplinks[0][0][0]];
    links.extend(
        [0, 1]
            .iter()
            .flat_map(|&n| [0, 1].map(|s| m.nic_links[n][s][0][0])),
    );
    links.sort();
    assert_eq!(changed.links(), links);
    assert_eq!(
        w.health.link(link_a),
        (Excluded, RiskScore::MIN),
        "no risk comes along"
    );
    // The NICs still have their link to B.
    assert!(changed.nics().is_empty());
    assert_eq!(w.health.nic(nic), CLEAR);

    // Rule 6: the remaining link degrades; all links are Avoid or worse.
    let changed = w.set_health(ComponentRef::Link(link_b), Degraded, 40);
    assert_eq!(changed.links(), [link_b]);
    assert_eq!(changed.nics(), [nic]);
    assert_eq!(w.health.nic(nic), (Avoid, RiskScore::MIN));

    // Rule 5: switch B goes too; all of the NIC's links are Excluded.
    let changed = w.set_health(ComponentRef::Switch(switch_b), InRepair, 0);
    assert_eq!(changed.nics().len(), 4);
    assert_eq!(w.health.nic(nic), (Excluded, RiskScore::MIN));
    assert_eq!(
        w.health.link(link_b),
        (Excluded, risk(40)),
        "the link keeps its own risk"
    );
    // GPUs are not judged by their NICs here; the rail index does that.
    assert!(changed.gpus().is_empty());
    w.assert_consistent();

    // Repairs unwind in any order.
    w.set_health(ComponentRef::Switch(switch_a), Healthy, 0);
    assert_eq!(w.health.nic(nic), CLEAR);
    assert_eq!(w.health.nic(m.nics[1][1][0]), CLEAR);
    w.set_health(ComponentRef::Switch(switch_b), Healthy, 0);
    assert_eq!(
        w.health.nic(nic),
        CLEAR,
        "link A is fine, so B being Avoid is no matter"
    );
    assert_eq!(w.health.link(link_b), (Avoid, risk(40)));
    w.assert_consistent();
}

#[test]
fn an_avoid_switch_does_not_touch_its_links() {
    let (m, mut w) = world();
    let changed = w.set_health(ComponentRef::Switch(m.spines[0]), Suspect, 500);
    assert!(
        changed.is_empty(),
        "switches are not listed, and nothing else moved"
    );
    assert_eq!(w.health.switch(m.spines[0]), (Avoid, risk(500)));
    assert_eq!(w.health.link(m.uplinks[0][0][0]), CLEAR);
    w.assert_consistent();
}

#[test]
fn a_link_risk_stays_on_the_link() {
    let (m, mut w) = world();
    let [link_a, _] = m.nic_links[2][1][1];
    let changed = w.set_health(ComponentRef::Link(link_a), Healthy, 333);
    assert_eq!(changed.links(), [link_a]);
    assert!(changed.nics().is_empty());
    assert_eq!(w.health.link(link_a), (Placeable, risk(333)));
    w.assert_consistent();
}

#[test]
fn inherited_states_combine_as_the_worst_and_the_riskiest() {
    let (m, mut w) = world();
    let gpu = m.gpus[3][1];
    w.set_health(ComponentRef::Gpu(gpu), Suspect, 10);
    w.set_health(ComponentRef::Node(m.nodes[3]), Healthy, 700);
    w.set_health(ComponentRef::Domain(m.spine_group), Quarantined, 5);
    assert_eq!(w.health.gpu(gpu), (Excluded, risk(700)));

    // Taking one source away leaves the rest.
    let changed = w.set_health(ComponentRef::Domain(m.spine_group), Healthy, 0);
    assert_eq!(changed.gpus().len(), 16);
    assert_eq!(w.health.gpu(gpu), (Avoid, risk(700)));
    assert_eq!(w.health.gpu(m.gpus[3][0]), (Placeable, risk(700)));
    w.assert_consistent();
}

#[test]
fn change_sets_are_sorted_and_free_of_duplicates() {
    let (m, mut w) = world();
    // The site reaches every NIC twice over: directly, and through links.
    let changed = w.set_health(ComponentRef::Domain(m.site), Quarantined, 1);
    for ids in [
        changed.gpus().iter().map(|g| g.get()).collect::<Vec<_>>(),
        changed.nics().iter().map(|n| n.get()).collect(),
        changed.links().iter().map(|l| l.get()).collect(),
    ] {
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]), "{ids:?}");
    }
    assert_eq!(changed.gpus().len(), m.topology.gpu_count());
    assert_eq!(changed.nics().len(), m.topology.nic_count());
    assert_eq!(changed.links().len(), m.topology.link_count());
}

#[test]
fn records_come_back_in_component_order() {
    let (m, mut w) = world();
    let components = [
        ComponentRef::Domain(m.leaves[0]),
        ComponentRef::Plane(PlaneId::new(0)),
        ComponentRef::Switch(m.spines[1]),
        ComponentRef::Link(m.uplinks[0][0][0]),
        ComponentRef::Node(m.nodes[1]),
        ComponentRef::Nic(m.nics[0][0][0]),
        ComponentRef::Gpu(m.gpus[2][0]),
        ComponentRef::Gpu(m.gpus[0][0]),
    ];
    for component in components {
        w.set_health(component, Suspect, 1);
    }
    let stored: Vec<ComponentRef> = w.health.records().map(HealthRecord::component).collect();
    let mut sorted = components.to_vec();
    sorted.sort();
    assert_eq!(stored, sorted);
}

#[test]
fn a_record_of_an_unknown_component_is_refused() {
    let m = mixed();
    let mut view = HealthView::new(&m.topology);
    let foreign = [
        (ComponentRef::Gpu(GpuId::new(16)), "gpu/16"),
        (ComponentRef::Nic(NicId::new(99)), "nic/99"),
        (ComponentRef::Link(LinkId::new(40)), "link/40"),
        (ComponentRef::Plane(PlaneId::new(2)), "plane/2"),
    ];
    for (component, name) in foreign {
        let bad = record(component, Quarantined, 1);
        assert_eq!(
            view.try_apply(&m.topology, bad.clone()),
            Err(IndexError::UnknownComponent(name.into()))
        );
        assert!(view.apply(&m.topology, bad).is_empty());
    }
    assert_eq!(view.records().count(), 0);
    assert!(m.topology.gpus().all(|g| view.gpu(g.id) == CLEAR));
}

#[test]
#[should_panic(expected = "does not belong to this topology")]
fn lookups_panic_on_a_foreign_id() {
    let m = mixed();
    let _ = HealthView::new(&m.topology).gpu(GpuId::new(16));
}
