//! Loading topologies from specs, JSON and YAML.

use std::collections::BTreeMap;

use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, LinkKind, SwitchRole, TopologyLevel as L};
use topsched_topology::generators::{
    self, DualPlaneParams, FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};
use topsched_topology::loader::{from_json_str, from_spec};
use topsched_topology::spec::{
    DomainSpec, GpuSpecEntry, LinkSpec, NicSpec, NodeSpec, SwitchSpec, TopologySpec,
};
use topsched_topology::{LoadError, Topology, TopologyError, ValidationIssue};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Two one-GPU nodes under one leaf switch. Entries deliberately refer
/// forward: children are listed before parents, and the second node first.
const EXPLICIT_JSON: &str = r#"{
  "kind": "Explicit",
  "domains": [
    { "name": "b/pcie", "level": "pcie-switch", "parent": "b" },
    { "name": "b", "level": "node", "parent": "nvl-b" },
    { "name": "nvl-b", "level": "nvlink-domain", "parent": "leaf" },
    { "name": "a/pcie", "level": "pcie-switch", "parent": "a" },
    { "name": "a", "level": "node", "parent": "nvl-a" },
    { "name": "nvl-a", "level": "nvlink-domain", "parent": "leaf" },
    { "name": "leaf", "level": "leaf", "parent": "dc", "labels": { "row": "7" } },
    { "name": "dc", "level": "site" }
  ],
  "nodes": [
    { "name": "b", "domain": "b" },
    { "name": "a", "domain": "a" }
  ],
  "gpus": [
    {
      "name": "b0", "node": "b", "nvlink_domain": "nvl-b", "pcie_switch": "b/pcie", "numa_node": 1,
      "spec": { "model": "h100-sxm", "memory_mib": 81920, "nvlink_bandwidth_mbps": 7200000, "mig_capable": true }
    },
    {
      "node": "a", "nvlink_domain": "nvl-a", "pcie_switch": "a/pcie",
      "spec": { "model": { "other": "t4" }, "memory_mib": 16384, "nvlink_bandwidth_mbps": 0, "mig_capable": false }
    }
  ],
  "nics": [
    { "name": "b-nic", "node": "b", "rail": 3, "plane": 1, "pcie_switch": "b/pcie", "numa_node": 1, "bandwidth_mbps": 200000 },
    { "name": "a-nic", "node": "a", "rail": 0, "plane": 1, "pcie_switch": "a/pcie", "bandwidth_mbps": 100000 }
  ],
  "switches": [
    { "name": "tor", "role": "leaf", "plane": 1, "domain": "leaf" },
    { "name": "agg", "role": "spine", "domain": "dc" }
  ],
  "links": [
    { "a": "switch:tor", "b": "switch:agg", "kind": "ethernet", "bandwidth_mbps": 800000, "oversubscription_bp": 25000 },
    { "a": "nic:a-nic", "b": "switch:tor", "kind": "infiniband", "bandwidth_mbps": 100000 },
    { "a": "switch:tor", "b": "nic:b-nic", "kind": "infiniband", "bandwidth_mbps": 200000 }
  ]
}"#;

fn explicit() -> TopologySpec {
    serde_json::from_str(EXPLICIT_JSON).unwrap()
}

/// The lists of an explicit spec, for editing.
struct Lists {
    domains: Vec<DomainSpec>,
    nodes: Vec<NodeSpec>,
    gpus: Vec<GpuSpecEntry>,
    nics: Vec<NicSpec>,
    switches: Vec<SwitchSpec>,
    links: Vec<LinkSpec>,
}

impl Lists {
    fn of(spec: TopologySpec) -> Self {
        let TopologySpec::Explicit {
            domains,
            nodes,
            gpus,
            nics,
            switches,
            links,
        } = spec
        else {
            panic!("not an explicit spec");
        };
        Self {
            domains,
            nodes,
            gpus,
            nics,
            switches,
            links,
        }
    }

    fn spec(self) -> TopologySpec {
        TopologySpec::Explicit {
            domains: self.domains,
            nodes: self.nodes,
            gpus: self.gpus,
            nics: self.nics,
            switches: self.switches,
            links: self.links,
        }
    }
}

/// Loads the fixture after `edit` has changed it.
fn load_edited(edit: impl FnOnce(&mut Lists)) -> Result<Topology, LoadError> {
    let mut lists = Lists::of(explicit());
    edit(&mut lists);
    from_spec(&lists.spec())
}

fn unknown(kind: &'static str, name: &str) -> LoadError {
    LoadError::UnknownReference {
        kind,
        name: name.to_owned(),
    }
}

fn duplicate(kind: &'static str, name: &str) -> LoadError {
    LoadError::DuplicateName {
        kind,
        name: name.to_owned(),
    }
}

/// Writes `t` out as an explicit spec, naming every element after its ID.
fn to_explicit(t: &Topology) -> TopologySpec {
    let domain = |id: DomainId| t.domain(id).unwrap().name().to_owned();
    let endpoint = |e: Endpoint| match e {
        Endpoint::Gpu(id) => format!("gpu:g{id}"),
        Endpoint::Nic(id) => format!("nic:nic{id}"),
        Endpoint::Switch(id) => format!("switch:sw{id}"),
    };
    TopologySpec::Explicit {
        domains: t
            .domains()
            .map(|d| DomainSpec {
                name: d.name().to_owned(),
                level: d.level(),
                parent: d.parent().map(domain),
                labels: d.labels().clone(),
            })
            .collect(),
        nodes: t
            .nodes()
            .map(|n| NodeSpec {
                name: format!("n{}", n.id()),
                domain: domain(n.domain()),
            })
            .collect(),
        gpus: t
            .gpus()
            .map(|g| GpuSpecEntry {
                name: Some(format!("g{}", g.id)),
                node: format!("n{}", g.node),
                spec: g.spec.clone(),
                nvlink_domain: domain(g.nvlink_domain),
                pcie_switch: domain(g.pcie_switch),
                numa_node: g.numa_node,
            })
            .collect(),
        nics: t
            .nics()
            .map(|n| NicSpec {
                name: format!("nic{}", n.id()),
                node: format!("n{}", n.node()),
                rail: n.rail().get(),
                plane: n.plane().get(),
                pcie_switch: domain(n.pcie_switch()),
                numa_node: n.numa_node(),
                bandwidth_mbps: n.bandwidth_mbps(),
            })
            .collect(),
        switches: t
            .switches()
            .map(|s| SwitchSpec {
                name: format!("sw{}", s.id),
                role: s.role,
                plane: s.plane.map(PlaneId::get),
                domain: domain(s.domain),
            })
            .collect(),
        links: t
            .links()
            .map(|l| LinkSpec {
                a: endpoint(l.a()),
                b: endpoint(l.b()),
                kind: l.kind(),
                bandwidth_mbps: l.bandwidth_mbps(),
                oversubscription_bp: l.oversubscription_bp(),
            })
            .collect(),
    }
}

/// One small parameter set per generator.
fn small_generators() -> [GeneratorSpec; 4] {
    [
        GeneratorSpec::FatTree(FatTreeParams {
            gpus_per_node: 2,
            ..FatTreeParams::default()
        }),
        GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
            num_sus: 2,
            nodes_per_su: 2,
            ..HgxSuperpodParams::default()
        }),
        GeneratorSpec::Nvl72Su(Nvl72SuParams {
            num_sus: 2,
            racks_per_su: 2,
            trays_per_rack: 2,
            leaves_per_rail: 2,
            ..Nvl72SuParams::default()
        }),
        GeneratorSpec::DualPlane(DualPlaneParams {
            nodes_per_segment: 2,
            gpus_per_node: 4,
            ..DualPlaneParams::default()
        }),
    ]
}

// ---------------------------------------------------------------------------
// Explicit specs
// ---------------------------------------------------------------------------

#[test]
fn explicit_spec_loads_with_ids_in_file_order() {
    let t = from_json_str(EXPLICIT_JSON).unwrap();
    assert_eq!(
        (
            t.domain_count(),
            t.node_count(),
            t.gpu_count(),
            t.nic_count(),
            t.switch_count(),
            t.link_count()
        ),
        (8, 2, 2, 2, 2, 3)
    );

    // Domains are numbered as listed, although each is listed before its
    // parent; the root is the last.
    let names: Vec<&str> = t.domains().map(|d| d.name()).collect();
    assert_eq!(
        names,
        ["b/pcie", "b", "nvl-b", "a/pcie", "a", "nvl-a", "leaf", "dc"]
    );
    assert_eq!(t.root(), DomainId::new(7));
    let leaf = t.domain(DomainId::new(6)).unwrap();
    assert_eq!(
        (leaf.level(), leaf.parent()),
        (L::Leaf, Some(DomainId::new(7)))
    );
    assert_eq!(
        leaf.labels(),
        &BTreeMap::from([("row".to_owned(), "7".to_owned())])
    );
    assert!(t.domain(t.root()).unwrap().labels().is_empty());

    // Node "b" is listed first, so it is node 0.
    let (b, a) = (NodeId::new(0), NodeId::new(1));
    assert_eq!(t.node(b).unwrap().domain(), DomainId::new(1));
    assert_eq!(t.node(a).unwrap().domain(), DomainId::new(4));
    assert_eq!(t.node(b).unwrap().gpus(), [GpuId::new(0)]);
    assert_eq!(t.node(a).unwrap().nics(), [NicId::new(1)]);

    let gpu_b = t.gpu(GpuId::new(0)).unwrap();
    assert_eq!((gpu_b.node, gpu_b.numa_node), (b, 1));
    assert_eq!(gpu_b.nvlink_domain, DomainId::new(2));
    assert_eq!(gpu_b.pcie_switch, DomainId::new(0));
    assert_eq!(gpu_b.spec.memory_mib(), 81_920);
    let gpu_a = t.gpu(GpuId::new(1)).unwrap();
    // `numa_node` defaults to 0.
    assert_eq!((gpu_a.node, gpu_a.numa_node), (a, 0));
    assert_eq!(gpu_a.spec.model().to_string(), "other:t4");

    let nic_b = t.nic(NicId::new(0)).unwrap();
    assert_eq!(
        (nic_b.node(), nic_b.rail().get(), nic_b.plane().get()),
        (b, 3, 1)
    );
    assert_eq!((nic_b.numa_node(), nic_b.bandwidth_mbps()), (1, 200_000));
    let nic_a = t.nic(NicId::new(1)).unwrap();
    assert_eq!((nic_a.numa_node(), nic_a.bandwidth_mbps()), (0, 100_000));

    let tor = t.switch(SwitchId::new(0)).unwrap();
    assert_eq!(
        (tor.role, tor.plane),
        (SwitchRole::Leaf, Some(PlaneId::new(1)))
    );
    assert_eq!(tor.domain, DomainId::new(6));
    let agg = t.switch(SwitchId::new(1)).unwrap();
    assert_eq!(
        (agg.role, agg.plane, agg.domain),
        (SwitchRole::Spine, None, t.root())
    );

    // Links keep their order, their endpoints' order and their settings.
    let uplink = t.link(LinkId::new(0)).unwrap();
    assert_eq!(uplink.a(), Endpoint::Switch(SwitchId::new(0)));
    assert_eq!(uplink.b(), Endpoint::Switch(SwitchId::new(1)));
    assert_eq!(uplink.kind(), LinkKind::Ethernet);
    assert_eq!(
        (uplink.bandwidth_mbps(), uplink.oversubscription_bp()),
        (800_000, 25_000)
    );
    let to_a = t.link(LinkId::new(1)).unwrap();
    assert_eq!(to_a.a(), Endpoint::Nic(NicId::new(1)));
    // `oversubscription_bp` defaults to 10 000.
    assert_eq!(
        (to_a.kind(), to_a.oversubscription_bp()),
        (LinkKind::Infiniband, 10_000)
    );
    let to_b = t.link(LinkId::new(2)).unwrap();
    assert_eq!(
        (to_b.a(), to_b.b()),
        (
            Endpoint::Switch(SwitchId::new(0)),
            Endpoint::Nic(NicId::new(0))
        )
    );

    // And the result is a working topology.
    assert_eq!(t.network_hops(GpuId::new(0), GpuId::new(1)), Some(1));
    assert_eq!(t.gpus_in(DomainId::new(6)), [GpuId::new(0), GpuId::new(1)]);
}

#[test]
fn from_spec_and_from_json_str_agree() {
    let direct = from_spec(&explicit()).unwrap();
    let parsed = from_json_str(EXPLICIT_JSON).unwrap();
    assert_eq!(format!("{direct:?}"), format!("{parsed:?}"));
}

#[test]
fn kinds_have_separate_namespaces() {
    // The fixture names a domain, a node and nothing else "a" and "b".
    let t = load_edited(|lists| {
        lists.switches[0].name = "a".into();
        lists.nics[1].name = "a".into();
        lists.gpus[1].name = Some("a".into());
        lists.links[1].a = "nic:a".into();
        lists.links[1].b = "switch:a".into();
        lists.links[0].a = "switch:a".into();
        lists.links[2].a = "switch:a".into();
    })
    .unwrap();
    let to_a = t.link(LinkId::new(1)).unwrap();
    assert_eq!(
        (to_a.a(), to_a.b()),
        (
            Endpoint::Nic(NicId::new(1)),
            Endpoint::Switch(SwitchId::new(0))
        )
    );
}

#[test]
fn an_empty_explicit_spec_has_no_root() {
    let error = from_json_str(r#"{"kind": "Explicit"}"#).unwrap_err();
    assert_eq!(
        error,
        LoadError::Topology(TopologyError::Invalid(vec![ValidationIssue::InvalidRoot {
            roots: vec![]
        }]))
    );
}

#[test]
fn a_site_alone_is_a_topology() {
    let t = from_json_str(r#"{"kind": "Explicit", "domains": [{"name": "dc", "level": "site"}]}"#)
        .unwrap();
    assert_eq!((t.domain_count(), t.gpu_count()), (1, 0));
}

#[test]
fn a_link_may_name_a_gpu() {
    // The fabric convention is not a loader rule: "gpu:NAME" resolves.
    let t = load_edited(|lists| {
        lists.links.push(LinkSpec {
            a: "gpu:b0".into(),
            b: "switch:agg".into(),
            kind: LinkKind::Ethernet,
            bandwidth_mbps: 1,
            oversubscription_bp: 10_000,
        });
    })
    .unwrap();
    assert_eq!(
        t.link(LinkId::new(3)).unwrap().a(),
        Endpoint::Gpu(GpuId::new(0))
    );
}

// ---------------------------------------------------------------------------
// Name errors
// ---------------------------------------------------------------------------

#[test]
fn duplicate_names_are_refused_per_kind() {
    assert_eq!(
        load_edited(|l| l.domains[3].name = "leaf".into()).unwrap_err(),
        duplicate("domain", "leaf")
    );
    assert_eq!(
        load_edited(|l| l.nodes[1].name = "b".into()).unwrap_err(),
        duplicate("node", "b")
    );
    assert_eq!(
        load_edited(|l| l.gpus[1].name = Some("b0".into())).unwrap_err(),
        duplicate("gpu", "b0")
    );
    assert_eq!(
        load_edited(|l| l.nics[1].name = "b-nic".into()).unwrap_err(),
        duplicate("nic", "b-nic")
    );
    assert_eq!(
        load_edited(|l| l.switches[1].name = "tor".into()).unwrap_err(),
        duplicate("switch", "tor")
    );
}

#[test]
fn unnamed_gpus_never_collide() {
    let t = load_edited(|l| {
        l.gpus[0].name = None;
        let twin = l.gpus[1].clone();
        l.gpus.push(twin);
    })
    .unwrap();
    assert_eq!(t.gpu_count(), 3);
}

#[test]
fn every_reference_is_checked() {
    type Edit = fn(&mut Lists);
    let cases: [(Edit, &str, &str); 12] = [
        (
            |l| l.domains[1].parent = Some("nvl-x".into()),
            "domain",
            "nvl-x",
        ),
        (|l| l.nodes[0].domain = "c".into(), "domain", "c"),
        (|l| l.gpus[0].node = "c".into(), "node", "c"),
        (
            |l| l.gpus[0].nvlink_domain = "nvl-c".into(),
            "domain",
            "nvl-c",
        ),
        (
            |l| l.gpus[1].pcie_switch = "a/pcie9".into(),
            "domain",
            "a/pcie9",
        ),
        (|l| l.nics[0].node = "c".into(), "node", "c"),
        (
            |l| l.nics[1].pcie_switch = "a/pcie9".into(),
            "domain",
            "a/pcie9",
        ),
        (|l| l.switches[1].domain = "site".into(), "domain", "site"),
        (|l| l.links[1].a = "nic:c-nic".into(), "nic", "c-nic"),
        (|l| l.links[0].b = "switch:core".into(), "switch", "core"),
        (|l| l.links[2].b = "gpu:a0".into(), "gpu", "a0"),
        // A name of another kind does not count: "tor" is a switch.
        (|l| l.links[1].a = "nic:tor".into(), "nic", "tor"),
    ];
    for (edit, kind, name) in cases {
        assert_eq!(load_edited(edit).unwrap_err(), unknown(kind, name));
    }
}

#[test]
fn names_are_matched_exactly() {
    for name in ["Leaf", "leaf ", " leaf", ""] {
        let error = load_edited(|l| l.switches[0].domain = name.into()).unwrap_err();
        assert_eq!(error, unknown("domain", name));
    }
}

#[test]
fn bad_endpoints_are_refused() {
    for text in ["tor", "nic:", "port:a-nic", "switch", "Switch:tor", ""] {
        let error = load_edited(|l| l.links[0].a = text.into()).unwrap_err();
        assert_eq!(error, LoadError::BadEndpoint(text.to_owned()));
        let error = load_edited(|l| l.links[2].b = text.into()).unwrap_err();
        assert_eq!(error, LoadError::BadEndpoint(text.to_owned()));
    }
}

#[test]
fn duplicates_are_reported_before_unknown_references() {
    let error = load_edited(|l| {
        l.nodes[0].domain = "nowhere".into();
        l.switches[1].name = "tor".into();
    })
    .unwrap_err();
    assert_eq!(error, duplicate("switch", "tor"));
}

#[test]
fn the_first_unknown_reference_in_file_order_is_reported() {
    let error = load_edited(|l| {
        l.links[0].a = "switch:x".into();
        l.nics[0].node = "y".into();
        l.gpus[1].node = "z".into();
    })
    .unwrap_err();
    assert_eq!(error, unknown("node", "z"));
}

// ---------------------------------------------------------------------------
// Validation errors
// ---------------------------------------------------------------------------

#[test]
fn a_resolved_spec_must_still_pass_validation() {
    // Dropping a NIC's link leaves the NIC unlinked.
    let error = load_edited(|l| {
        l.links.remove(1);
    })
    .unwrap_err();
    let LoadError::Topology(TopologyError::Invalid(issues)) = &error else {
        panic!("unexpected {error:?}");
    };
    assert_eq!(
        issues,
        &[ValidationIssue::Unlinked {
            endpoint: Endpoint::Nic(NicId::new(1))
        }]
    );
    assert!(error
        .to_string()
        .starts_with("invalid topology: 1 validation issue(s)"));

    // Every issue is carried, not just the first.
    let error = load_edited(|l| {
        l.domains[7].level = L::Leaf;
        l.nics[0].bandwidth_mbps = 0;
        l.links[2].oversubscription_bp = 1;
    })
    .unwrap_err();
    let LoadError::Topology(error) = error else {
        panic!("unexpected {error:?}");
    };
    assert!(error.issues().len() >= 4, "{:#?}", error.issues());
}

#[test]
fn a_misplaced_gpu_is_a_validation_issue_naming_ids() {
    let error = load_edited(|l| l.gpus[1].nvlink_domain = "nvl-b".into()).unwrap_err();
    assert_eq!(
        error,
        LoadError::Topology(TopologyError::Invalid(vec![
            ValidationIssue::InvalidNvlinkDomain {
                gpu: GpuId::new(1),
                nvlink_domain: DomainId::new(2),
            }
        ]))
    );
}

// ---------------------------------------------------------------------------
// Generated specs
// ---------------------------------------------------------------------------

#[test]
fn generated_spec_runs_the_generator() {
    let t = from_json_str(r#"{"kind": "Generated", "generator": {"kind": "fat_tree", "k": 6}}"#)
        .unwrap();
    let expected = generators::generate(&GeneratorSpec::FatTree(FatTreeParams {
        k: 6,
        ..FatTreeParams::default()
    }))
    .unwrap();
    assert_eq!(format!("{t:?}"), format!("{expected:?}"));

    for generator in small_generators() {
        let expected = generators::generate(&generator).unwrap();
        let spec = TopologySpec::Generated { generator };
        let json = serde_json::to_string(&spec).unwrap();
        assert_eq!(
            format!("{:?}", from_spec(&spec).unwrap()),
            format!("{expected:?}")
        );
        assert_eq!(
            format!("{:?}", from_json_str(&json).unwrap()),
            format!("{expected:?}")
        );
    }
}

#[test]
fn generated_spec_with_bad_params_is_a_topology_error() {
    let error =
        from_json_str(r#"{"kind": "Generated", "generator": {"kind": "fat_tree", "k": 3}}"#)
            .unwrap_err();
    assert_eq!(
        error,
        LoadError::Topology(TopologyError::InvalidParams {
            generator: "fat_tree",
            reason: "k must be even and at least 2, got 3".into()
        })
    );
    assert_eq!(
        error.to_string(),
        "invalid fat_tree parameters: k must be even and at least 2, got 3"
    );
}

#[test]
fn lower_case_kinds_are_accepted_too() {
    assert!(from_json_str(r#"{"kind": "generated", "generator": {"kind": "dual_plane"}}"#).is_ok());
    let lower = EXPLICIT_JSON.replace(r#""kind": "Explicit""#, r#""kind": "explicit""#);
    assert!(from_json_str(&lower).is_ok());
}

// ---------------------------------------------------------------------------
// Round trips
// ---------------------------------------------------------------------------

#[test]
fn a_generated_topology_written_out_explicitly_loads_back_identical() {
    for generator in small_generators() {
        let original = generators::generate(&generator).unwrap();
        let spec = to_explicit(&original);
        let json = serde_json::to_string_pretty(&spec).unwrap();
        assert_eq!(serde_json::from_str::<TopologySpec>(&json).unwrap(), spec);

        let loaded = from_json_str(&json).unwrap();
        assert_eq!(
            format!("{loaded:?}"),
            format!("{original:?}"),
            "{generator:?}"
        );
        // Same graph, so the same answers.
        for (a, b) in [(0, 1), (0, original.gpu_count() as u32 - 1)] {
            let (a, b) = (GpuId::new(a), GpuId::new(b));
            assert_eq!(loaded.network_hops(a, b), original.network_hops(a, b));
        }
    }
}

#[test]
fn the_explicit_fixture_survives_a_round_trip() {
    let original = from_json_str(EXPLICIT_JSON).unwrap();
    let json = serde_json::to_string(&to_explicit(&original)).unwrap();
    let loaded = from_json_str(&json).unwrap();
    assert_eq!(format!("{loaded:?}"), format!("{original:?}"));
}

// ---------------------------------------------------------------------------
// Parse errors
// ---------------------------------------------------------------------------

fn parse_error(result: Result<Topology, LoadError>) -> (String, Option<usize>, Option<usize>) {
    match result.unwrap_err() {
        LoadError::Parse {
            message,
            line,
            column,
        } => (message, line, column),
        other => panic!("expected a parse error, got {other:?}"),
    }
}

#[test]
fn json_syntax_errors_carry_line_and_column() {
    let text = "{\n  \"kind\": \"Generated\",\n  \"generator\": }\n";
    let (message, line, column) = parse_error(from_json_str(text));
    assert_eq!((line, column), (Some(3), Some(16)));
    assert_eq!(message, "expected value at line 3 column 16");

    let (message, line, column) = parse_error(from_json_str(""));
    assert_eq!((line, column), (Some(1), Some(0)));
    assert!(message.starts_with("EOF while parsing a value"));

    let (_, line, _) = parse_error(from_json_str("{\n\n\n\"kind\": \"Explicit\",\n"));
    assert_eq!(line, Some(5));
}

#[test]
fn json_shape_errors_say_what_is_wrong() {
    let message = |text: &str| parse_error(from_json_str(text)).0;
    assert!(message(r#"{"generator": {"kind": "fat_tree"}}"#).contains("missing field `kind`"));
    assert!(message(r#"{"kind": "Imported"}"#).contains("unknown variant `Imported`"));
    assert!(message(r#"{"kind": "Generated"}"#).contains("missing field `generator`"));
    assert!(
        message(r#"{"kind": "Generated", "generator": {"kind": "ring"}}"#)
            .contains("unknown variant `ring`")
    );
    assert!(message(r#"{"kind": "Explicit", "racks": []}"#).contains("unknown field `racks`"));
    assert!(message(r#"{"kind": "Explicit", "nodes": [{"name": "a"}]}"#)
        .contains("missing field `domain`"));
    assert!(
        message(r#"{"kind": "Explicit", "domains": [{"name": "a", "level": "rack"}]}"#)
            .contains("unknown variant `rack`")
    );
    assert!(message(
        r#"{"kind": "Explicit", "domains": [{"name": "a", "level": "site", "colour": 1}]}"#
    )
    .contains("unknown field `colour`"));
    assert!(message(
        r#"{"kind": "Explicit", "switches": [{"name": "s", "role": "leaf", "plane": -1, "domain": "d"}]}"#
    )
    .contains("invalid value"));
    // The model's own checks run while reading.
    let no_memory = EXPLICIT_JSON.replace("\"memory_mib\": 16384", "\"memory_mib\": 0");
    assert!(message(&no_memory).contains("a GPU must have memory"));
}

#[test]
fn shape_errors_inside_a_tagged_value_have_no_position() {
    // A `kind`-tagged value is read whole before its fields are checked,
    // so by then the parser no longer knows where the field was. The
    // message still names the field.
    let (message, line, column) = parse_error(from_json_str(
        "{\n  \"kind\": \"Explicit\",\n  \"nodes\": [ { \"name\": \"a\" } ]\n}",
    ));
    assert_eq!(message, "missing field `domain`");
    assert_eq!((line, column), (None, None));

    // A value that is not a tagged map at all is caught while reading.
    let (message, line, column) = parse_error(from_json_str("[1]"));
    assert_eq!((line, column), (Some(1), Some(2)), "{message}");
}

// ---------------------------------------------------------------------------
// YAML
// ---------------------------------------------------------------------------

#[cfg(feature = "yaml")]
mod yaml {
    use super::*;
    use topsched_topology::loader::from_yaml_str;

    const EXPLICIT_YAML: &str = "\
kind: Explicit
domains:
  - { name: b/pcie, level: pcie-switch, parent: b }
  - { name: b, level: node, parent: nvl-b }
  - { name: nvl-b, level: nvlink-domain, parent: leaf }
  - { name: a/pcie, level: pcie-switch, parent: a }
  - { name: a, level: node, parent: nvl-a }
  - { name: nvl-a, level: nvlink-domain, parent: leaf }
  - name: leaf
    level: leaf
    parent: dc
    labels:
      row: '7'
  - { name: dc, level: site }
nodes:
  - { name: b, domain: b }
  - { name: a, domain: a }
gpus:
  - name: b0
    node: b
    nvlink_domain: nvl-b
    pcie_switch: b/pcie
    numa_node: 1
    spec: { model: h100-sxm, memory_mib: 81920, nvlink_bandwidth_mbps: 7200000, mig_capable: true }
  - node: a
    nvlink_domain: nvl-a
    pcie_switch: a/pcie
    spec: { model: { other: t4 }, memory_mib: 16384, nvlink_bandwidth_mbps: 0, mig_capable: false }
nics:
  - { name: b-nic, node: b, rail: 3, plane: 1, pcie_switch: b/pcie, numa_node: 1, bandwidth_mbps: 200000 }
  - { name: a-nic, node: a, rail: 0, plane: 1, pcie_switch: a/pcie, bandwidth_mbps: 100000 }
switches:
  - { name: tor, role: leaf, plane: 1, domain: leaf }
  - { name: agg, role: spine, domain: dc }
links:
  - { a: 'switch:tor', b: 'switch:agg', kind: ethernet, bandwidth_mbps: 800000, oversubscription_bp: 25000 }
  - { a: 'nic:a-nic', b: 'switch:tor', kind: infiniband, bandwidth_mbps: 100000 }
  - { a: 'switch:tor', b: 'nic:b-nic', kind: infiniband, bandwidth_mbps: 200000 }
";

    #[test]
    fn yaml_and_json_describe_the_same_topology() {
        let from_yaml = from_yaml_str(EXPLICIT_YAML).unwrap();
        let from_json = from_json_str(EXPLICIT_JSON).unwrap();
        assert_eq!(format!("{from_yaml:?}"), format!("{from_json:?}"));
    }

    #[test]
    fn generated_spec_from_yaml() {
        let t = from_yaml_str(
            "kind: Generated\ngenerator:\n  kind: hgx_superpod\n  num_sus: 2\n  nodes_per_su: 3\n  fabric:\n    oversubscription_bp: 20000\n",
        )
        .unwrap();
        assert_eq!((t.node_count(), t.gpu_count()), (6, 48));
        assert!(t.links().all(|l| l.oversubscription_bp() == 20_000));

        for kind in ["fat_tree", "hgx_superpod", "nvl72_su", "dual_plane"] {
            let text = format!("kind: Generated\ngenerator:\n  kind: {kind}\n");
            assert!(from_yaml_str(&text).is_ok(), "{kind}");
        }
    }

    #[test]
    fn generated_topologies_round_trip_through_yaml() {
        for generator in small_generators() {
            let original = generators::generate(&generator).unwrap();
            let yaml = serde_norway::to_string(&to_explicit(&original)).unwrap();
            let loaded = from_yaml_str(&yaml).unwrap();
            assert_eq!(
                format!("{loaded:?}"),
                format!("{original:?}"),
                "{generator:?}"
            );

            let yaml = serde_norway::to_string(&TopologySpec::Generated { generator }).unwrap();
            let loaded = from_yaml_str(&yaml).unwrap();
            assert_eq!(format!("{loaded:?}"), format!("{original:?}"));
        }
    }

    #[test]
    fn yaml_syntax_errors_carry_line_and_column() {
        let text = "kind: Explicit\ndomains:\n  - { name: a, level: site\nnodes: []\n";
        let (message, line, column) = parse_error(from_yaml_str(text));
        // The parser notices the unclosed `{` at the `:` of the next line.
        assert_eq!((line, column), (Some(4), Some(6)), "{message}");
        assert!(message.contains("line 4 column 6"), "{message}");
        assert!(message.contains("while parsing a flow mapping at line 3 column 5"));

        let (_, line, column) = parse_error(from_yaml_str("kind: [unclosed"));
        assert!(line.is_some() && column.is_some());
    }

    #[test]
    fn yaml_shape_errors_say_what_is_wrong() {
        let message = |text: &str| parse_error(from_yaml_str(text)).0;
        assert!(message("generator: {kind: fat_tree}").contains("missing field `kind`"));
        assert!(message("kind: Explicit\nracks: []\n").contains("unknown field `racks`"));
        assert!(
            message("kind: Generated\ngenerator: {kind: fat_tree, kk: 4}\n")
                .contains("unknown field `kk`")
        );
        assert!(
            message("kind: Explicit\ndomains:\n  - {name: a, level: rack}\n")
                .contains("unknown variant `rack`")
        );
        assert!(message("").contains("expected internally tagged enum TopologySpec"));
        // As with JSON, a wrong field inside a tagged value has no position.
        let (_, line, column) = parse_error(from_yaml_str("kind: Explicit\nracks: []\n"));
        assert_eq!((line, column), (None, None));
    }

    #[test]
    fn yaml_name_and_validation_errors_match_json() {
        let unknown_parent = EXPLICIT_YAML.replace("parent: dc", "parent: dc2");
        assert_eq!(
            from_yaml_str(&unknown_parent).unwrap_err(),
            unknown("domain", "dc2")
        );
        let twice = EXPLICIT_YAML.replace("name: agg", "name: tor");
        assert_eq!(
            from_yaml_str(&twice).unwrap_err(),
            duplicate("switch", "tor")
        );
        let bad = EXPLICIT_YAML.replace("'nic:a-nic'", "'a-nic'");
        assert_eq!(
            from_yaml_str(&bad).unwrap_err(),
            LoadError::BadEndpoint("a-nic".into())
        );
        let unlinked = EXPLICIT_YAML.replace("'nic:a-nic'", "'switch:agg'");
        assert!(matches!(
            from_yaml_str(&unlinked).unwrap_err(),
            LoadError::Topology(TopologyError::Invalid(_))
        ));
    }

    /// The YAML examples in the `spec` module documentation.
    fn documented_examples() -> Vec<String> {
        let source = include_str!("../src/spec.rs");
        let mut examples = Vec::new();
        let mut current: Option<String> = None;
        for line in source.lines() {
            let Some(doc) = line.strip_prefix("//!") else {
                break;
            };
            let doc = doc.strip_prefix(' ').unwrap_or(doc);
            match &mut current {
                None if doc == "```yaml" => current = Some(String::new()),
                None => {}
                Some(_) if doc == "```" => examples.extend(current.take()),
                Some(text) => {
                    text.push_str(doc);
                    text.push('\n');
                }
            }
        }
        examples
    }

    #[test]
    fn the_documented_examples_load() {
        let examples = documented_examples();
        assert_eq!(examples.len(), 2);

        let generated = from_yaml_str(&examples[0]).unwrap();
        assert_eq!(generated.node_count(), 64);

        let explicit = from_yaml_str(&examples[1]).unwrap();
        assert_eq!(
            (
                explicit.gpu_count(),
                explicit.nic_count(),
                explicit.link_count()
            ),
            (1, 1, 1)
        );
        assert_eq!(explicit.domain(explicit.root()).unwrap().name(), "site");
    }
}
