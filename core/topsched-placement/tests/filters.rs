//! Compiled filters: per-GPU checks, domain pruning and isolation.
//!
//! See `common::Mini` for the cluster: nodes 0, 1, 2 and 4 hold H100s
//! (GPUs 0–11 and 16–19), node 3 holds B200s (GPUs 12–15), and node 4 is
//! on plane 1 only.

mod common;

use common::{
    any_h100, by_id, by_label, empty_snapshot, gpu, gpus, mini, record, running, shape,
    snapshot_with, training_request, Mini, Rules,
};
use topsched_index::ClusterSnapshot;
use topsched_model::constraints::{Constraints, GpuSelector, IsolationLevel};
use topsched_model::gpu::{GpuModel, GpuSlice, MigProfile};
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{DomainId, GpuId, NicId, PlaneId};
use topsched_model::reasons::ReasonCode::{
    self, ConstraintUnsatisfiable, HealthExcluded, InsufficientCapacity, PlaneUnavailable,
};
use topsched_model::topology::TopologyLevel;
use topsched_placement::{FilterSet, Overlay, PlacementConfig, PlacementError};
use topsched_topology::generators::{nvl72_su, Nvl72SuParams};

fn compile_with(m: &Mini, constraints: Constraints, config: &PlacementConfig) -> FilterSet {
    let request = training_request(shape(1, 1, 1, 1, 1), None, constraints);
    FilterSet::compile(&m.topology, &request, config).unwrap()
}

fn compile(m: &Mini, constraints: Constraints) -> FilterSet {
    compile_with(m, constraints, &PlacementConfig::default())
}

fn try_compile(m: &Mini, constraints: Constraints) -> Result<FilterSet, PlacementError> {
    let request = training_request(shape(1, 1, 1, 1, 1), None, constraints);
    FilterSet::compile(&m.topology, &request, &PlacementConfig::default())
}

/// The verdict on every GPU of the mini cluster, in ID order.
fn verdicts(
    filters: &FilterSet,
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
) -> Vec<Result<(), ReasonCode>> {
    (0..20)
        .map(|g| filters.gpu_ok(snapshot, overlay, gpu(g)))
        .collect()
}

/// The GPUs that pass, on an empty cluster.
fn passing(m: &Mini, filters: &FilterSet) -> Vec<u32> {
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    (0..20)
        .filter(|&g| filters.gpu_ok(&snapshot, &overlay, gpu(g)).is_ok())
        .collect()
}

/// Expected verdicts: `Ok` everywhere except the listed GPUs.
fn all_ok_but(failing: &[(std::ops::Range<u32>, ReasonCode)]) -> Vec<Result<(), ReasonCode>> {
    (0..20)
        .map(|g| {
            failing
                .iter()
                .find(|(range, _)| range.contains(&g))
                .map_or(Ok(()), |&(_, code)| Err(code))
        })
        .collect()
}

const H100S: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19];

// ---------------------------------------------------------------------
// gpu_ok, one check at a time
// ---------------------------------------------------------------------

#[test]
fn check_1_model_and_memory() {
    let m = mini();
    assert_eq!(passing(&m, &compile(&m, any_h100())), H100S);

    let b200 = Constraints::for_gpu(GpuSelector::Model(GpuModel::B200));
    assert_eq!(passing(&m, &compile(&m, b200)), [12, 13, 14, 15]);

    let roomy = Constraints::for_gpu(GpuSelector::MinMemory { mib: 100_000 });
    assert_eq!(passing(&m, &compile(&m, roomy)), [12, 13, 14, 15]);

    let any = Constraints::for_gpu(GpuSelector::MinMemory { mib: 1 });
    assert_eq!(passing(&m, &compile(&m, any)), (0..20).collect::<Vec<_>>());

    let none = Constraints::for_gpu(GpuSelector::AnyOf(Default::default()));
    assert!(passing(&m, &compile(&m, none)).is_empty());

    // The wrong model is a constraint failure.
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    assert_eq!(
        verdicts(&compile(&m, any_h100()), &snapshot, &overlay),
        all_ok_but(&[(12..16, ConstraintUnsatisfiable)])
    );
}

#[test]
fn check_1_a_mig_slice_needs_a_capable_gpu_with_room() {
    let m = mini();
    let mig = |memory_mib| {
        Constraints::new(
            GpuSelector::MinMemory { mib: 1 },
            GpuSlice::Mig(MigProfile::new("1g.10gb", 1, memory_mib).unwrap()),
            vec![],
            vec![],
            None,
            IsolationLevel::Shared,
            None,
            None,
        )
    };
    // The fixture's B200s are not MIG capable.
    assert_eq!(passing(&m, &compile(&m, mig(9_728))), H100S);
    // A profile larger than an H100's 81 920 MiB fits nothing.
    assert!(passing(&m, &compile(&m, mig(100_000))).is_empty());
}

#[test]
fn check_2_occupancy_and_the_overlay() {
    let m = mini();
    let filters = compile(&m, any_h100());
    // GPU 1 runs a rank, GPU 2 is a spare, of someone else's job.
    let snapshot = snapshot_with(
        &m.topology,
        vec![],
        vec![running("other", &gpus([1]), &gpus([2]))],
        vec![],
    );
    let mut overlay = Overlay::new(&m.topology);
    assert_eq!(
        verdicts(&filters, &snapshot, &overlay),
        all_ok_but(&[
            (1..3, InsufficientCapacity),
            (12..16, ConstraintUnsatisfiable)
        ])
    );

    // GPUs 8 and 9 are taken tentatively.
    let h100 = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    overlay.take(&m.topology, gpu(8), h100);
    overlay.take(&m.topology, gpu(9), h100);
    assert_eq!(
        verdicts(&filters, &snapshot, &overlay),
        all_ok_but(&[
            (1..3, InsufficientCapacity),
            (8..10, InsufficientCapacity),
            (12..16, ConstraintUnsatisfiable)
        ])
    );
    overlay.reset();
    assert_eq!(filters.gpu_ok(&snapshot, &overlay, gpu(8)), Ok(()));
}

#[test]
fn check_3_health() {
    let m = mini();
    let node_1 = m.topology.gpu(gpu(4)).unwrap().node;
    let snapshot = snapshot_with(
        &m.topology,
        vec![
            record(ComponentRef::Gpu(gpu(0)), HealthState::Quarantined),
            record(ComponentRef::Gpu(gpu(1)), HealthState::Degraded),
            record(ComponentRef::Gpu(gpu(2)), HealthState::Suspect),
            // A whole node in repair takes its GPUs with it.
            record(ComponentRef::Node(node_1), HealthState::InRepair),
        ],
        vec![],
        vec![],
    );
    let overlay = Overlay::new(&m.topology);

    // Avoid GPUs are usable by default.
    assert_eq!(
        verdicts(&compile(&m, any_h100()), &snapshot, &overlay),
        all_ok_but(&[
            (0..1, HealthExcluded),
            (4..8, HealthExcluded),
            (12..16, ConstraintUnsatisfiable)
        ])
    );
    // ... and refused when the configuration says so.
    let strict = PlacementConfig {
        allow_avoid_gpus: false,
        ..PlacementConfig::default()
    };
    assert_eq!(
        verdicts(&compile_with(&m, any_h100(), &strict), &snapshot, &overlay),
        all_ok_but(&[
            (0..3, HealthExcluded),
            (4..8, HealthExcluded),
            (12..16, ConstraintUnsatisfiable)
        ])
    );
}

#[test]
fn check_4_required_domains() {
    let m = mini();
    let require = |selectors| {
        compile(
            &m,
            Rules {
                require: selectors,
                ..Rules::default()
            }
            .h100(),
        )
    };
    // One domain.
    let rg1 = require(vec![by_id(m.leaves[1])]);
    assert_eq!(passing(&m, &rg1), [8, 9, 10, 11]);
    assert_eq!(rg1.required(), [m.leaves[1]]);
    assert!(rg1.has_required());

    // Several: inside any one of them is enough.
    let two = require(vec![by_id(m.node[0]), by_id(m.pcie[2][1])]);
    assert_eq!(passing(&m, &two), [0, 1, 2, 3, 10, 11]);

    // By label: zone a is rg0 and rg2. The B200s in rg2 still fail on model.
    let zone_a = require(vec![by_label(TopologyLevel::Leaf, "zone", "a")]);
    assert_eq!(zone_a.required(), [m.leaves[0], m.leaves[2]]);
    assert_eq!(
        passing(&m, &zone_a),
        [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19]
    );

    // A label and an ID together, overlapping: still a set.
    let both = require(vec![
        by_label(TopologyLevel::Leaf, "zone", "b"),
        by_id(m.leaves[1]),
    ]);
    assert_eq!(both.required(), [m.leaves[1]]);

    // The reason is a constraint failure.
    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    assert_eq!(
        rg1.gpu_ok(&snapshot, &overlay, gpu(0)),
        Err(ConstraintUnsatisfiable)
    );
}

#[test]
fn check_4_a_required_selector_that_matches_nothing_leaves_nowhere() {
    let m = mini();
    for selector in [
        by_label(TopologyLevel::Leaf, "zone", "z"),
        by_label(TopologyLevel::Leaf, "no-such-key", "a"),
        // The label exists, but not at this level.
        by_label(TopologyLevel::SpineGroup, "zone", "a"),
    ] {
        let filters = compile(
            &m,
            Rules {
                require: vec![selector.clone()],
                ..Rules::default()
            }
            .h100(),
        );
        assert!(filters.has_required(), "{selector}");
        assert!(filters.required().is_empty(), "{selector}");
        assert!(passing(&m, &filters).is_empty(), "{selector}");
    }
}

#[test]
fn check_4_forbidden_domains() {
    let m = mini();
    let forbid = |selectors| {
        compile(
            &m,
            Rules {
                forbid: selectors,
                ..Rules::default()
            }
            .h100(),
        )
    };
    let no_node_1 = forbid(vec![by_id(m.node[1])]);
    assert_eq!(
        passing(&m, &no_node_1),
        [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19]
    );
    assert_eq!(no_node_1.forbidden(), [m.node[1]]);
    assert!(!no_node_1.has_required());

    let no_zone_a = forbid(vec![by_label(TopologyLevel::Leaf, "zone", "a")]);
    assert_eq!(passing(&m, &no_zone_a), [8, 9, 10, 11]);

    // A forbidden label that matches nothing forbids nothing.
    let nothing = forbid(vec![by_label(TopologyLevel::Leaf, "zone", "z")]);
    assert_eq!(passing(&m, &nothing), H100S);

    // Required and forbidden together: inside rg0 but off node 0.
    let carved = compile(
        &m,
        Rules {
            require: vec![by_id(m.leaves[0])],
            forbid: vec![by_id(m.node[0])],
            ..Rules::default()
        }
        .h100(),
    );
    assert_eq!(passing(&m, &carved), [4, 5, 6, 7]);
}

#[test]
fn check_5_plane() {
    let m = mini();
    let on_plane = |p| {
        compile(
            &m,
            Rules {
                plane: Some(PlaneId::new(p)),
                ..Rules::default()
            }
            .h100(),
        )
    };
    // Node 4 is cabled to plane 1 only; everything else to plane 0 only.
    assert_eq!(
        passing(&m, &on_plane(0)),
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    );
    assert_eq!(passing(&m, &on_plane(1)), [16, 17, 18, 19]);
    assert!(passing(&m, &on_plane(2)).is_empty());

    // NIC 0 serves GPUs 0 and 1. Once it is out, they have no working NIC
    // on plane 0; NIC 1 (GPUs 2 and 3) is merely degraded, which is fine.
    let snapshot = snapshot_with(
        &m.topology,
        vec![
            record(ComponentRef::Nic(NicId::new(0)), HealthState::Quarantined),
            record(ComponentRef::Nic(NicId::new(1)), HealthState::Degraded),
        ],
        vec![],
        vec![],
    );
    let overlay = Overlay::new(&m.topology);
    assert_eq!(
        verdicts(&on_plane(0), &snapshot, &overlay),
        all_ok_but(&[
            (0..2, PlaneUnavailable),
            (12..16, ConstraintUnsatisfiable),
            (16..20, PlaneUnavailable)
        ])
    );
    // Without a plane constraint a dead NIC does not disqualify the GPU.
    assert_eq!(
        verdicts(&compile(&m, any_h100()), &snapshot, &overlay),
        all_ok_but(&[(12..16, ConstraintUnsatisfiable)])
    );
}

#[test]
fn check_6_firmware() {
    let m = mini();
    let at_least = |version: &str, selector| {
        compile(
            &m,
            Rules {
                min_firmware: Some(version.into()),
                ..Rules::default()
            }
            .on(selector),
        )
    };
    let any = || GpuSelector::MinMemory { mib: 1 };
    // Firmware: node 0 1.2.0, node 1 1.10.0, node 2 2.0, node 3 1.9,
    // node 4 unlabelled.
    let node = |n: u32| (4 * n..4 * n + 4).collect::<Vec<u32>>();
    let nodes = |ns: &[u32]| ns.iter().flat_map(|&n| node(n)).collect::<Vec<u32>>();

    assert_eq!(passing(&m, &at_least("1.0", any())), nodes(&[0, 1, 2, 3]));
    assert_eq!(passing(&m, &at_least("1.2", any())), nodes(&[0, 1, 2, 3]));
    assert_eq!(passing(&m, &at_least("1.2.1", any())), nodes(&[1, 2, 3]));
    // Numeric, not lexical: 1.10.0 is newer than 1.9.
    assert_eq!(passing(&m, &at_least("1.9", any())), nodes(&[1, 2, 3]));
    assert_eq!(passing(&m, &at_least("1.9.1", any())), nodes(&[1, 2]));
    assert_eq!(passing(&m, &at_least("1.10", any())), nodes(&[1, 2]));
    assert_eq!(passing(&m, &at_least("2", any())), nodes(&[2]));
    assert_eq!(passing(&m, &at_least("2.0.0.0", any())), nodes(&[2]));
    assert!(passing(&m, &at_least("2.0.1", any())).is_empty());
    // An unlabelled node fails even the lowest minimum.
    assert_eq!(passing(&m, &at_least("0", any())), nodes(&[0, 1, 2, 3]));

    let snapshot = empty_snapshot(&m.topology);
    let overlay = Overlay::new(&m.topology);
    let h100_19 = at_least("1.9", GpuSelector::Model(GpuModel::H100Sxm));
    assert_eq!(
        verdicts(&h100_19, &snapshot, &overlay),
        all_ok_but(&[
            (0..4, ConstraintUnsatisfiable),
            (12..16, ConstraintUnsatisfiable),
            (16..20, ConstraintUnsatisfiable)
        ])
    );
}

#[test]
fn the_first_failing_check_decides_the_code() {
    let m = mini();
    // Everything at once: H100s, in rg0, on plane 0, firmware ≥ 1.9.
    let filters = compile(
        &m,
        Rules {
            require: vec![by_id(m.leaves[0]), by_id(m.leaves[2])],
            plane: Some(PlaneId::new(0)),
            min_firmware: Some("1.9".into()),
            ..Rules::default()
        }
        .h100(),
    );
    let snapshot = snapshot_with(
        &m.topology,
        vec![
            record(ComponentRef::Gpu(gpu(4)), HealthState::Quarantined),
            record(ComponentRef::Gpu(gpu(5)), HealthState::Quarantined),
            record(ComponentRef::Gpu(gpu(8)), HealthState::Quarantined),
            record(ComponentRef::Gpu(gpu(12)), HealthState::Quarantined),
        ],
        // GPU 5 is quarantined and held; GPU 13 is a held B200.
        vec![running("other", &gpus([5, 13]), &[])],
        vec![],
    );
    let overlay = Overlay::new(&m.topology);
    let verdict = |g| filters.gpu_ok(&snapshot, &overlay, gpu(g));

    // Wrong model beats held and excluded.
    assert_eq!(verdict(12), Err(ConstraintUnsatisfiable));
    assert_eq!(verdict(13), Err(ConstraintUnsatisfiable));
    // Held beats excluded.
    assert_eq!(verdict(5), Err(InsufficientCapacity));
    // Excluded beats everything after it, here the required domain (GPU 8
    // is in rg1).
    assert_eq!(verdict(4), Err(HealthExcluded));
    assert_eq!(verdict(8), Err(HealthExcluded));
    // Outside the required domains.
    assert_eq!(verdict(9), Err(ConstraintUnsatisfiable));
    // In a required domain (rg2), but on plane 1 only; its firmware is
    // unlabelled too, and the plane is checked first.
    assert_eq!(verdict(16), Err(PlaneUnavailable));
    // In rg0 on plane 0 with firmware 1.2.0: the firmware fails.
    assert_eq!(verdict(0), Err(ConstraintUnsatisfiable));
    // Node 1, firmware 1.10.0: passes every check.
    assert_eq!(verdict(6), Ok(()));
    assert_eq!(verdict(7), Ok(()));
}

// ---------------------------------------------------------------------
// compile
// ---------------------------------------------------------------------

#[test]
fn compile_exposes_what_it_resolved() {
    let m = mini();
    let open = compile(&m, any_h100());
    assert!(open.required().is_empty() && open.forbidden().is_empty());
    assert!(!open.has_required());
    assert_eq!(open.plane(), None);
    assert_eq!(open.isolation(), IsolationLevel::Shared);

    let tight = compile(
        &m,
        Rules {
            // Out of order and repeated through a label.
            require: vec![
                by_id(m.leaves[2]),
                by_id(m.leaves[0]),
                by_label(TopologyLevel::Leaf, "zone", "a"),
            ],
            forbid: vec![by_id(m.node[4]), by_id(m.node[3])],
            plane: Some(PlaneId::new(0)),
            isolation: IsolationLevel::ExclusiveNode,
            min_firmware: None,
        }
        .h100(),
    );
    assert_eq!(tight.required(), [m.leaves[0], m.leaves[2]]);
    assert_eq!(tight.forbidden(), [m.node[3], m.node[4]]);
    assert_eq!(tight.plane(), Some(PlaneId::new(0)));
    assert_eq!(tight.isolation(), IsolationLevel::ExclusiveNode);
}

#[test]
fn compile_refuses_input_errors() {
    let m = mini();
    let unknown = DomainId::new(10_000);
    for rules in [
        Rules {
            require: vec![by_id(unknown)],
            ..Rules::default()
        },
        Rules {
            forbid: vec![by_id(unknown)],
            ..Rules::default()
        },
    ] {
        assert!(matches!(
            try_compile(&m, rules.h100()),
            Err(PlacementError::InvalidRequest(m)) if m.contains("domain/10000")
        ));
    }

    for bad in ["", "latest", "1.2-rc1", "v2", "1..2", "1.2."] {
        let rules = Rules {
            min_firmware: Some(bad.into()),
            ..Rules::default()
        };
        assert!(
            matches!(
                try_compile(&m, rules.h100()),
                Err(PlacementError::InvalidRequest(m)) if m.contains("min_firmware")
            ),
            "{bad:?}"
        );
    }

    let request = training_request(shape(1, 1, 1, 1, 1), None, any_h100());
    let config = PlacementConfig {
        cross_domain_share_bp: 20_000,
        ..PlacementConfig::default()
    };
    assert!(matches!(
        FilterSet::compile(&m.topology, &request, &config),
        Err(PlacementError::InvalidRequest(m)) if m.contains("cross_domain_share_bp")
    ));
}

// ---------------------------------------------------------------------
// domain_admissible
// ---------------------------------------------------------------------

/// Every domain of the mini cluster that is admissible.
fn admissible(m: &Mini, filters: &FilterSet) -> Vec<DomainId> {
    m.topology
        .domains()
        .map(|d| d.id())
        .filter(|&d| filters.domain_admissible(&m.topology, d).is_ok())
        .collect()
}

fn sorted(mut domains: Vec<DomainId>) -> Vec<DomainId> {
    domains.sort_unstable();
    domains
}

#[test]
fn every_domain_is_admissible_without_domain_constraints() {
    let m = mini();
    let filters = compile(&m, any_h100());
    assert_eq!(admissible(&m, &filters).len(), m.topology.domain_count());
}

#[test]
fn a_domain_inside_a_forbidden_domain_is_pruned() {
    let m = mini();
    let filters = compile(
        &m,
        Rules {
            forbid: vec![by_id(m.node[1]), by_id(m.leaves[2])],
            ..Rules::default()
        }
        .h100(),
    );
    let check = |d| filters.domain_admissible(&m.topology, d);
    // The forbidden domains themselves, and everything inside them.
    for inside in [
        m.node[1],
        m.pcie[1][0],
        m.pcie[1][1],
        m.leaves[2],
        m.nvl[3],
        m.node[3],
        m.pcie[4][1],
    ] {
        assert_eq!(check(inside), Err(ConstraintUnsatisfiable), "{inside}");
    }
    // Domains that merely contain a forbidden one stay: NVLink domain 1
    // holds nothing but node 1, yet it is not *inside* node 1.
    for around in [
        m.nvl[1],
        m.leaves[0],
        m.pods[0],
        m.pods[1],
        m.site,
        m.node[0],
        m.node[2],
    ] {
        assert_eq!(check(around), Ok(()), "{around}");
    }
}

#[test]
fn only_ancestors_and_descendants_of_required_domains_are_kept() {
    let m = mini();
    let filters = compile(
        &m,
        Rules {
            require: vec![by_id(m.leaves[1]), by_id(m.node[4])],
            ..Rules::default()
        }
        .h100(),
    );
    assert_eq!(
        admissible(&m, &filters),
        sorted(vec![
            // Ancestors of rg1, the domain itself, and what is inside it.
            m.site,
            m.pods[0],
            m.leaves[1],
            m.nvl[2],
            m.node[2],
            m.pcie[2][0],
            m.pcie[2][1],
            // Ancestors of node 4, the node, and its PCIe switches.
            m.pods[1],
            m.leaves[2],
            m.nvl[4],
            m.node[4],
            m.pcie[4][0],
            m.pcie[4][1],
        ])
    );
    assert_eq!(
        filters.domain_admissible(&m.topology, m.leaves[0]),
        Err(ConstraintUnsatisfiable)
    );
}

#[test]
fn required_and_forbidden_prune_together() {
    let m = mini();
    let filters = compile(
        &m,
        Rules {
            require: vec![by_id(m.leaves[0])],
            forbid: vec![by_id(m.node[0])],
            ..Rules::default()
        }
        .h100(),
    );
    assert_eq!(
        admissible(&m, &filters),
        sorted(vec![
            m.site,
            m.pods[0],
            m.leaves[0],
            // Node 0's NVLink domain contains the forbidden node; it stays.
            m.nvl[0],
            m.nvl[1],
            m.node[1],
            m.pcie[1][0],
            m.pcie[1][1],
        ])
    );
}

#[test]
fn nothing_is_admissible_when_required_selectors_match_nothing() {
    let m = mini();
    let filters = compile(
        &m,
        Rules {
            require: vec![by_label(TopologyLevel::Leaf, "zone", "z")],
            ..Rules::default()
        }
        .h100(),
    );
    assert!(admissible(&m, &filters).is_empty());
}

#[test]
fn pruning_agrees_with_the_per_gpu_check() {
    // A pruned domain never holds a GPU that gpu_ok would accept.
    let m = mini();
    let filters = compile(
        &m,
        Rules {
            require: vec![by_label(TopologyLevel::Leaf, "zone", "a")],
            forbid: vec![by_id(m.pcie[0][0]), by_id(m.node[1])],
            ..Rules::default()
        }
        .on(GpuSelector::MinMemory { mib: 1 }),
    );
    let ok = passing(&m, &filters);
    for domain in m.topology.domains() {
        if filters.domain_admissible(&m.topology, domain.id()).is_err() {
            let inside = m.topology.gpus_in(domain.id());
            assert!(
                inside.iter().all(|g| !ok.contains(&g.get())),
                "{} was pruned but holds a usable GPU",
                domain.name()
            );
        }
    }
    assert_eq!(ok, [2, 3, 12, 13, 14, 15, 16, 17, 18, 19]);
}

// ---------------------------------------------------------------------
// isolation_ok
// ---------------------------------------------------------------------

fn isolated(m: &Mini, isolation: IsolationLevel) -> FilterSet {
    compile(
        m,
        Rules {
            isolation,
            ..Rules::default()
        }
        .h100(),
    )
}

#[test]
fn shared_isolation_is_always_available() {
    let m = mini();
    let filters = isolated(&m, IsolationLevel::Shared);
    let snapshot = snapshot_with(
        &m.topology,
        vec![],
        vec![running("other", &gpus(0..12), &[])],
        vec![],
    );
    let overlay = Overlay::new(&m.topology);
    for domain in m.topology.domains() {
        assert!(filters.isolation_ok(&snapshot, &overlay, domain.id()));
    }
}

#[test]
fn exclusive_node_needs_every_gpu_of_the_node_free() {
    let m = mini();
    let filters = isolated(&m, IsolationLevel::ExclusiveNode);
    // GPU 0 runs a rank and GPU 9 is a spare of someone else's job; GPU 5
    // is quarantined but held by no one.
    let snapshot = snapshot_with(
        &m.topology,
        vec![record(ComponentRef::Gpu(gpu(5)), HealthState::Quarantined)],
        vec![running("other", &gpus([0]), &gpus([9]))],
        vec![],
    );
    let mut overlay = Overlay::new(&m.topology);
    let ok = |overlay: &Overlay, d| filters.isolation_ok(&snapshot, overlay, d);

    assert!(!ok(&overlay, m.node[0]));
    // A broken GPU is not another workload: node 1 is still exclusive.
    assert!(ok(&overlay, m.node[1]));
    assert!(!ok(&overlay, m.node[2]));
    assert!(ok(&overlay, m.node[3]));
    assert!(ok(&overlay, m.node[4]));

    // A PCIe switch stands for its whole node: GPU 0 is on node 0's
    // first switch, and the second switch is refused with it.
    assert!(!ok(&overlay, m.pcie[0][1]));
    assert!(ok(&overlay, m.pcie[1][0]));
    // Here an NVLink domain is one node, so it gives the same answer.
    assert!(!ok(&overlay, m.nvl[0]));
    assert!(ok(&overlay, m.nvl[1]));

    // A tentative take counts as much as an allocation.
    let b200 = overlay.model_index(&GpuModel::B200).unwrap();
    overlay.take(&m.topology, gpu(14), b200);
    assert!(!ok(&overlay, m.node[3]));
    overlay.reset();
    assert!(ok(&overlay, m.node[3]));
}

#[test]
fn exclusive_nvlink_domain_covers_every_node_of_the_domain() {
    // An NVL72 rack is one NVLink domain of 18 trays of 4 GPUs: GPUs
    // 0–71 are rack 0, 72–143 rack 1. One GPU of rack 0 is in use.
    let topology = std::sync::Arc::new(nvl72_su::generate(&Nvl72SuParams::default()).unwrap());
    let snapshot = snapshot_with(
        &topology,
        vec![],
        vec![running("other", &gpus([70]), &[])],
        vec![],
    );
    let overlay = Overlay::new(&topology);
    let gb200 = || Constraints::for_gpu(GpuSelector::Model(GpuModel::Gb200));
    let filters = |isolation| {
        let constraints = Constraints::new(
            GpuSelector::Model(GpuModel::Gb200),
            GpuSlice::Whole,
            vec![],
            vec![],
            None,
            isolation,
            None,
            None,
        );
        assert_eq!(constraints.gpu(), gb200().gpu());
        let request = training_request(shape(1, 1, 1, 1, 1), None, constraints);
        FilterSet::compile(&topology, &request, &PlacementConfig::default()).unwrap()
    };
    let node_of = |g: u32| {
        let device = topology.gpu(GpuId::new(g)).unwrap();
        topology.node(device.node).unwrap().domain()
    };
    let rack_of = |g: u32| topology.gpu(GpuId::new(g)).unwrap().nvlink_domain;
    assert_ne!(node_of(0), node_of(70));
    assert_eq!(rack_of(0), rack_of(70));
    assert_ne!(rack_of(0), rack_of(72));

    // Node isolation: the first tray of rack 0 is untouched.
    let by_node = filters(IsolationLevel::ExclusiveNode);
    assert!(by_node.isolation_ok(&snapshot, &overlay, node_of(0)));
    assert!(!by_node.isolation_ok(&snapshot, &overlay, node_of(70)));
    // Given the whole rack, node isolation is asked of all of it.
    assert!(!by_node.isolation_ok(&snapshot, &overlay, rack_of(0)));

    // NVLink isolation: the busy GPU spoils the whole rack, whichever
    // tray or rack domain is asked about.
    let by_rack = filters(IsolationLevel::ExclusiveNvlinkDomain);
    assert!(!by_rack.isolation_ok(&snapshot, &overlay, node_of(0)));
    assert!(!by_rack.isolation_ok(&snapshot, &overlay, rack_of(0)));
    assert!(by_rack.isolation_ok(&snapshot, &overlay, node_of(72)));
    assert!(by_rack.isolation_ok(&snapshot, &overlay, rack_of(72)));
}

// ---------------------------------------------------------------------
// Foreign IDs
// ---------------------------------------------------------------------

#[test]
#[should_panic(expected = "ID 20 does not belong to this topology")]
fn gpu_ok_rejects_a_foreign_gpu() {
    let m = mini();
    let filters = compile(&m, any_h100());
    let _ = filters.gpu_ok(
        &empty_snapshot(&m.topology),
        &Overlay::new(&m.topology),
        gpu(20),
    );
}

#[test]
#[should_panic(expected = "ID 999 does not belong to this topology")]
fn domain_admissible_rejects_a_foreign_domain() {
    let m = mini();
    let _ = compile(&m, any_h100()).domain_admissible(&m.topology, DomainId::new(999));
}
