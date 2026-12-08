//! Integration and property tests for `topology`.

use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;
use serde_json::json;

use topsched_model::error::ModelError;
use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, RailId, SwitchId};
use topsched_model::topology::{
    Domain, Endpoint, Gpu, Link, LinkKind, Nic, Node, Switch, SwitchRole, TopologyLevel,
    NO_OVERSUBSCRIPTION_BP,
};

// ---------------------------------------------------------------------------
// Levels
// ---------------------------------------------------------------------------

#[test]
fn level_order_is_widest_first() {
    use TopologyLevel as L;
    let expected = [
        L::Site,
        L::Plane,
        L::SpineGroup,
        L::Leaf,
        L::NvlinkDomain,
        L::Node,
        L::PcieSwitch,
        L::Gpu,
    ];
    assert_eq!(TopologyLevel::ALL, expected);
    for pair in expected.windows(2) {
        assert!(
            pair[0] < pair[1],
            "{:?} should sort before {:?}",
            pair[0],
            pair[1]
        );
    }
    assert_eq!(expected.iter().min(), Some(&L::Site));
    assert_eq!(expected.iter().max(), Some(&L::Gpu));
}

#[test]
fn walking_parents_from_gpu_reaches_site_in_seven_steps() {
    let mut level = TopologyLevel::Gpu;
    let mut path = vec![level];
    while let Some(parent) = level.parent_level() {
        level = parent;
        path.push(level);
    }
    path.reverse();
    assert_eq!(path, TopologyLevel::ALL);
}

#[test]
fn walking_children_from_site_reaches_gpu_in_seven_steps() {
    let mut level = TopologyLevel::Site;
    let mut path = vec![level];
    while let Some(child) = level.child_level() {
        level = child;
        path.push(level);
    }
    assert_eq!(path, TopologyLevel::ALL);
}

#[test]
fn only_the_ends_lack_a_neighbour() {
    for level in TopologyLevel::ALL {
        assert_eq!(
            level.parent_level().is_none(),
            level == TopologyLevel::Site,
            "{level:?}"
        );
        assert_eq!(
            level.child_level().is_none(),
            level == TopologyLevel::Gpu,
            "{level:?}"
        );
    }
}

#[test]
fn parent_is_wider_and_child_is_narrower() {
    for level in TopologyLevel::ALL {
        if let Some(parent) = level.parent_level() {
            assert!(parent < level);
            assert_eq!(parent.child_level(), Some(level));
        }
        if let Some(child) = level.child_level() {
            assert!(child > level);
            assert_eq!(child.parent_level(), Some(level));
        }
    }
}

#[test]
fn level_wire_names() {
    let names = [
        "site",
        "plane",
        "spine-group",
        "leaf",
        "nvlink-domain",
        "node",
        "pcie-switch",
        "gpu",
    ];
    for (level, name) in TopologyLevel::ALL.into_iter().zip(names) {
        assert_eq!(serde_json::to_value(level).unwrap(), json!(name));
        assert_eq!(
            serde_json::from_value::<TopologyLevel>(json!(name)).unwrap(),
            level
        );
    }
}

// ---------------------------------------------------------------------------
// Elements and their wire forms
// ---------------------------------------------------------------------------

#[test]
fn domain_deserialization_enforces_parent_rules() {
    let ok = json!({"id": 1, "level": "leaf", "parent": 0, "name": "leaf-1",
                    "labels": {"rack": "r12"}});
    let domain: Domain = serde_json::from_value(ok).unwrap();
    assert_eq!(domain.labels()["rack"], "r12");
    assert_eq!(domain.parent(), Some(DomainId::new(0)));

    // Labels are optional.
    let site = json!({"id": 0, "level": "site", "parent": null, "name": "dc-1"});
    assert!(serde_json::from_value::<Domain>(site)
        .unwrap()
        .labels()
        .is_empty());

    for bad in [
        json!({"id": 0, "level": "site", "parent": 9, "name": "x"}),
        json!({"id": 1, "level": "node", "parent": null, "name": "x"}),
        json!({"id": 1, "level": "node", "parent": 1, "name": "x"}),
    ] {
        let err = serde_json::from_value::<Domain>(bad.clone()).unwrap_err();
        assert!(err.to_string().contains("domain"), "{bad}: {err}");
    }
}

#[test]
fn gpu_round_trip_validates_nested_spec() {
    let gpu = Gpu {
        id: GpuId::new(3),
        node: NodeId::new(0),
        spec: GpuSpec::new(GpuModel::Gb200, 189_471, 1_800_000, true).unwrap(),
        nvlink_domain: DomainId::new(10),
        pcie_switch: DomainId::new(20),
        numa_node: 1,
    };
    let mut wire = serde_json::to_value(&gpu).unwrap();
    assert_eq!(serde_json::from_value::<Gpu>(wire.clone()).unwrap(), gpu);
    wire["spec"]["memory_mib"] = json!(0);
    assert!(serde_json::from_value::<Gpu>(wire).is_err());
}

#[test]
fn nic_deserialization_rejects_zero_bandwidth() {
    let mut wire = json!({"id": 0, "node": 0, "rail": 3, "plane": 1, "pcie_switch": 2,
                          "numa_node": 0, "bandwidth_mbps": 400_000});
    let nic: Nic = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(nic.rail(), RailId::new(3));
    assert_eq!(serde_json::to_value(&nic).unwrap(), wire);
    wire["bandwidth_mbps"] = json!(0);
    assert!(serde_json::from_value::<Nic>(wire.clone()).is_err());
    wire["bandwidth_mbps"] = json!(1);
    wire["rail"] = json!(65_536); // RailId is u16
    assert!(serde_json::from_value::<Nic>(wire).is_err());
}

#[test]
fn node_deserialization_sorts_and_rejects_duplicates() {
    let node: Node =
        serde_json::from_value(json!({"id": 0, "domain": 5, "gpus": [3, 1, 2], "nics": [7, 6]}))
            .unwrap();
    assert_eq!(node.gpus(), [GpuId::new(1), GpuId::new(2), GpuId::new(3)]);
    assert_eq!(serde_json::to_value(&node).unwrap()["nics"], json!([6, 7]));

    let err = serde_json::from_value::<Node>(json!({"id": 0, "domain": 5, "gpus": [1, 1],
                                                    "nics": []}))
    .unwrap_err();
    assert!(err.to_string().contains("duplicate GpuId: 1"), "{err}");
}

#[test]
fn switch_round_trip() {
    for switch in [
        Switch {
            id: SwitchId::new(0),
            role: SwitchRole::Leaf,
            plane: Some(PlaneId::new(1)),
            domain: DomainId::new(2),
        },
        Switch {
            id: SwitchId::new(1),
            role: SwitchRole::NvSwitch,
            plane: None,
            domain: DomainId::new(3),
        },
    ] {
        let wire = serde_json::to_value(switch).unwrap();
        assert_eq!(serde_json::from_value::<Switch>(wire).unwrap(), switch);
    }
    assert_eq!(
        serde_json::to_value(SwitchRole::NvSwitch).unwrap(),
        json!("nv-switch")
    );
}

#[test]
fn link_oversubscription_boundary() {
    let link = |os| {
        Link::new(
            LinkId::new(0),
            Endpoint::Nic(NicId::new(0)),
            Endpoint::Switch(SwitchId::new(0)),
            LinkKind::Infiniband,
            400_000,
            os,
        )
    };
    assert!(link(0).is_err());
    assert!(link(NO_OVERSUBSCRIPTION_BP - 1).is_err());
    assert_eq!(
        link(NO_OVERSUBSCRIPTION_BP).unwrap().oversubscription_bp(),
        10_000
    );
    assert!(link(NO_OVERSUBSCRIPTION_BP + 1).is_ok());
    assert!(link(u32::MAX).is_ok());
}

#[test]
fn link_deserialization_rejects_self_loops() {
    let wire = json!({"id": 0, "a": {"gpu": 1}, "b": {"gpu": 1}, "kind": "nvlink",
                      "bandwidth_mbps": 1, "oversubscription_bp": 10_000});
    let err = serde_json::from_value::<Link>(wire).unwrap_err();
    assert!(err.to_string().contains("to itself"), "{err}");

    let wire = json!({"id": 0, "a": {"gpu": 1}, "b": {"switch": 1}, "kind": "nvlink",
                      "bandwidth_mbps": 1, "oversubscription_bp": 10_000});
    assert!(serde_json::from_value::<Link>(wire).is_ok());
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

fn any_level() -> impl Strategy<Value = TopologyLevel> {
    prop::sample::select(TopologyLevel::ALL.to_vec())
}

fn any_endpoint() -> impl Strategy<Value = Endpoint> {
    // Small IDs so that equal endpoints come up often.
    prop_oneof![
        (0u32..3).prop_map(|n| Endpoint::Gpu(GpuId::new(n))),
        (0u32..3).prop_map(|n| Endpoint::Nic(NicId::new(n))),
        (0u32..3).prop_map(|n| Endpoint::Switch(SwitchId::new(n))),
    ]
}

proptest! {
    #[test]
    fn level_order_matches_position_in_all(a in any_level(), b in any_level()) {
        let pos = |l| TopologyLevel::ALL.iter().position(|x| *x == l).unwrap();
        prop_assert_eq!(a.cmp(&b), pos(a).cmp(&pos(b)));
    }

    #[test]
    fn parent_and_child_are_inverse(level in any_level()) {
        if let Some(p) = level.parent_level() {
            prop_assert_eq!(p.child_level(), Some(level));
        }
        if let Some(c) = level.child_level() {
            prop_assert_eq!(c.parent_level(), Some(level));
        }
    }

    #[test]
    fn domain_is_valid_iff_parent_rules_hold(
        id in 0u32..4, level in any_level(), parent in prop::option::of(0u32..4),
    ) {
        let parent = parent.map(DomainId::new);
        let id = DomainId::new(id);
        let result = Domain::new(id, level, parent, "d", BTreeMap::new());
        let expected_ok = match parent {
            None => level == TopologyLevel::Site,
            Some(p) => level != TopologyLevel::Site && p != id,
        };
        prop_assert_eq!(result.is_ok(), expected_ok);
        if let Err(err) = result {
            let is_inconsistent = matches!(err, ModelError::Inconsistent { .. });
            prop_assert!(is_inconsistent);
        }
    }

    #[test]
    fn node_accepts_exactly_duplicate_free_lists(
        gpus in prop::collection::vec(0u32..16, 0..10),
        nics in prop::collection::vec(0u32..16, 0..10),
    ) {
        let unique = |v: &[u32]| v.iter().collect::<BTreeSet<_>>().len() == v.len();
        let result = Node::new(
            NodeId::new(0),
            DomainId::new(0),
            gpus.iter().copied().map(GpuId::new).collect(),
            nics.iter().copied().map(NicId::new).collect(),
        );
        prop_assert_eq!(result.is_ok(), unique(&gpus) && unique(&nics));
        match result {
            Ok(node) => {
                let mut sorted = gpus.clone();
                sorted.sort_unstable();
                prop_assert_eq!(node.gpus().iter().map(|g| g.get()).collect::<Vec<_>>(), sorted);
                let mut sorted = nics.clone();
                sorted.sort_unstable();
                prop_assert_eq!(node.nics().iter().map(|n| n.get()).collect::<Vec<_>>(), sorted);
                let text = serde_json::to_string(&node).unwrap();
                prop_assert_eq!(serde_json::from_str::<Node>(&text).unwrap(), node);
            }
            Err(err) => {
                let is_duplicate = matches!(err, ModelError::DuplicateEntry { .. });
                prop_assert!(is_duplicate);
            }
        }
    }

    #[test]
    fn link_is_valid_iff_rules_hold(
        a in any_endpoint(),
        b in any_endpoint(),
        bw in prop_oneof![Just(0u64), 1u64..=u64::MAX],
        os in prop_oneof![0u32..10_000, Just(10_000u32), 10_000u32..=u32::MAX],
    ) {
        let result = Link::new(LinkId::new(0), a, b, LinkKind::Ethernet, bw, os);
        prop_assert_eq!(result.is_ok(), a != b && bw > 0 && os >= NO_OVERSUBSCRIPTION_BP);
        if let Ok(link) = result {
            prop_assert!(link.touches(a) && link.touches(b));
            let text = serde_json::to_string(&link).unwrap();
            prop_assert_eq!(serde_json::from_str::<Link>(&text).unwrap(), link);
        }
    }

    #[test]
    fn nic_is_valid_iff_bandwidth_positive(bw in prop_oneof![Just(0u64), any::<u64>()]) {
        let result = Nic::new(
            NicId::new(0), NodeId::new(0), RailId::new(0), PlaneId::new(0),
            DomainId::new(0), 0, bw,
        );
        prop_assert_eq!(result.is_ok(), bw > 0);
    }
}
