//! Free GPUs per domain, plane and rail.

mod common;

use topsched_index::Occupancy;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{PlaneId, RailId};
use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};

use common::world::World;
use common::{alloc, mixed, Mixed};

use HealthState::{Healthy, Quarantined, Suspect};

const P0: PlaneId = PlaneId::new(0);
const P1: PlaneId = PlaneId::new(1);
const R0: RailId = RailId::new(0);
const R1: RailId = RailId::new(1);

fn world() -> (Mixed, World) {
    let m = mixed();
    let world = World::new(m.topology.clone());
    (m, world)
}

fn rank(name: &str) -> Occupancy {
    Occupancy::Rank(alloc(name))
}

#[test]
fn rails_are_laid_out_per_domain_and_plane() {
    let (m, mut w) = world();
    // Rail r is PCIe switch r of every node, on both planes.
    for domain in [m.site, m.leaves[1], m.nvlinks[0], m.node_domains[3]] {
        assert_eq!(w.rails.rails_in(domain, P0), [R0, R1]);
        assert_eq!(w.rails.rails_in(domain, P1), [R0, R1]);
    }
    assert_eq!(w.rails.rails_in(m.pcie[0][0], P0), [R0]);
    assert_eq!(w.rails.rails_in(m.pcie[0][1], P1), [R1]);
    assert!(w.rails.rails_in(m.site, PlaneId::new(2)).is_empty());

    // Two GPUs per PCIe switch, so two per rail per node.
    assert_eq!(w.rails.free_on_rail(m.site, P0, R0), 8);
    assert_eq!(w.rails.free_on_rail(m.leaves[0], P1, R1), 4);
    assert_eq!(w.rails.free_on_rail(m.node_domains[2], P0, R1), 2);
    assert_eq!(w.rails.free_on_rail(m.pcie[2][1], P0, R1), 2);
    assert_eq!(
        w.rails.free_on_rail(m.pcie[2][1], P0, R0),
        0,
        "not present there"
    );
    assert_eq!(w.rails.free_on_rail(m.site, PlaneId::new(2), R0), 0);
    assert_eq!(w.rails.free_on_rail(m.site, P0, RailId::new(7)), 0);
    assert_eq!(w.rails.min_rail_free(m.site, P0), 8);
    assert_eq!(w.rails.min_rail_free(m.site, PlaneId::new(2)), 0);
    w.assert_consistent();
}

#[test]
fn occupancy_moves_the_gpu_on_every_rail_it_reaches() {
    let (m, mut w) = world();
    let gpu = m.gpus[1][0]; // PCIe switch 0, so rail 0 on both planes.
    w.occupy(gpu, rank("job-a")).unwrap();
    for plane in [P0, P1] {
        assert_eq!(w.rails.free_on_rail(m.site, plane, R0), 7);
        assert_eq!(w.rails.free_on_rail(m.node_domains[1], plane, R0), 1);
        assert_eq!(w.rails.free_on_rail(m.site, plane, R1), 8);
        assert_eq!(w.rails.min_rail_free(m.site, plane), 7);
        assert_eq!(w.rails.min_rail_free(m.node_domains[1], plane), 1);
        assert_eq!(w.rails.min_rail_free(m.leaves[1], plane), 4);
    }
    w.assert_consistent();

    w.release(gpu, alloc("job-a")).unwrap();
    assert_eq!(w.rails.free_on_rail(m.site, P0, R0), 8);
    w.assert_consistent();
}

#[test]
fn an_excluded_gpu_leaves_its_rails_and_an_avoid_one_stays() {
    let (m, mut w) = world();
    let gpu = ComponentRef::Gpu(m.gpus[0][3]);
    w.set_health(gpu, Suspect, 1);
    assert_eq!(w.rails.free_on_rail(m.site, P0, R1), 8);
    w.set_health(gpu, Quarantined, 1);
    assert_eq!(w.rails.free_on_rail(m.site, P0, R1), 7);
    assert_eq!(w.rails.free_on_rail(m.site, P1, R1), 7);
    assert_eq!(w.rails.free_on_rail(m.site, P0, R0), 8);
    w.set_health(gpu, Healthy, 0);
    assert_eq!(w.rails.free_on_rail(m.site, P0, R1), 8);
    w.assert_consistent();
}

#[test]
fn an_excluded_nic_takes_its_gpus_off_that_plane_only() {
    let (m, mut w) = world();
    // The plane-0 NIC of PCIe switch 1 of node 2 serves two GPUs.
    let nic = ComponentRef::Nic(m.nics[2][1][0]);
    w.set_health(nic, Suspect, 1);
    assert_eq!(
        w.rails.free_on_rail(m.node_domains[2], P0, R1),
        2,
        "Avoid still counts"
    );

    w.set_health(nic, Quarantined, 1);
    assert_eq!(w.rails.free_on_rail(m.node_domains[2], P0, R1), 0);
    assert_eq!(w.rails.free_on_rail(m.site, P0, R1), 6);
    assert_eq!(
        w.rails.free_on_rail(m.site, P1, R1),
        8,
        "the other plane's NIC works"
    );
    assert_eq!(w.rails.min_rail_free(m.node_domains[2], P0), 0);
    assert_eq!(w.rails.min_rail_free(m.node_domains[2], P1), 2);
    // The GPUs themselves are as free as ever.
    assert_eq!(w.capacity.free_all_models(m.node_domains[2]), 4);
    w.assert_consistent();

    // A GPU that is held while its NIC recovers does not come back.
    w.occupy(m.gpus[2][2], rank("job-a")).unwrap();
    w.set_health(nic, Healthy, 0);
    assert_eq!(w.rails.free_on_rail(m.node_domains[2], P0, R1), 1);
    w.assert_consistent();
}

#[test]
fn nics_cut_off_by_the_fabric_take_their_gpus_off_the_rail() {
    let (m, mut w) = world();
    // Both leaf switches of leaf 0 on plane 1 go: every plane-1 NIC under
    // leaf 0 loses all its links and is Excluded by inheritance.
    for switch in m.leaf_switches[0][1] {
        w.set_health(ComponentRef::Switch(switch), Quarantined, 1);
    }
    assert_eq!(w.rails.free_on_rail(m.leaves[0], P1, R0), 0);
    assert_eq!(w.rails.free_on_rail(m.leaves[0], P1, R1), 0);
    assert_eq!(w.rails.free_on_rail(m.leaves[0], P0, R0), 4);
    assert_eq!(w.rails.free_on_rail(m.site, P1, R0), 4);
    assert_eq!(w.rails.min_rail_free(m.spine_group, P1), 4);
    w.assert_consistent();

    // One switch back is enough.
    w.set_health(ComponentRef::Switch(m.leaf_switches[0][1][1]), Healthy, 0);
    assert_eq!(w.rails.free_on_rail(m.leaves[0], P1, R0), 4);
    w.assert_consistent();
}

#[test]
fn a_plane_record_empties_that_plane() {
    let (m, mut w) = world();
    w.set_health(ComponentRef::Plane(P0), Quarantined, 1);
    assert_eq!(w.rails.min_rail_free(m.site, P0), 0);
    assert_eq!(w.rails.min_rail_free(m.site, P1), 8);
    assert_eq!(
        w.rails.rails_in(m.site, P0),
        [R0, R1],
        "the layout never changes"
    );
    w.assert_consistent();
}

#[test]
fn one_rail_per_plane_clusters_have_one_slot_per_plane() {
    // HGX: GPU r of every node is on rail r, and rail r is plane r.
    let topology = hgx_superpod::generate(&HgxSuperpodParams {
        num_sus: 2,
        nodes_per_su: 4,
        ..HgxSuperpodParams::default()
    })
    .unwrap();
    let mut w = World::new(topology.clone());
    let root = topology.root();
    // Default nodes have 4 PCIe switches of 2 GPUs. The two GPUs of a
    // switch share its two NICs, so each rail is within reach of two GPUs
    // per node: 16 over the 8 nodes.
    for r in 0..8u16 {
        let (plane, rail) = (PlaneId::new(u32::from(r)), RailId::new(r));
        assert_eq!(w.rails.rails_in(root, plane), [rail]);
        assert_eq!(w.rails.free_on_rail(root, plane, rail), 16);
        assert_eq!(w.rails.min_rail_free(root, plane), 16);
    }
    // GPU 0 is on the PCIe switch of rails 0 and 1.
    let gpu = topology.gpus().next().unwrap().id;
    w.occupy(gpu, rank("job-a")).unwrap();
    assert_eq!(w.rails.free_on_rail(root, P0, R0), 15);
    assert_eq!(w.rails.free_on_rail(root, P1, R1), 15);
    assert_eq!(
        w.rails.free_on_rail(root, PlaneId::new(2), RailId::new(2)),
        16
    );
    w.assert_consistent();
}
