//! Generated topologies: validation, conventions, shape and network hops.
//!
//! Every check that matters runs over [`cases`], a list of parameter sets
//! covering the defaults and the edges of all four generators:
//!
//! * `validate` finds no issue in what the generator put in the builder;
//! * an independent re-check of the conventions, written against the
//!   built `Topology` rather than the validator, agrees;
//! * `network_hops` equals, for every pair of GPUs, both a closed-form
//!   expectation derived from the domain tree and a search of the link
//!   graph that shares no code with the leaf-distance matrix.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, LinkKind, SwitchRole, TopologyLevel as L};
use topsched_topology::generators::{
    self, dual_plane, fat_tree, hgx_superpod, nvl72_su, DualPlaneParams, FabricParams,
    FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};
use topsched_topology::{validate, Topology, TopologyError};

// ---------------------------------------------------------------------------
// The cases
// ---------------------------------------------------------------------------

struct Case {
    name: &'static str,
    spec: GeneratorSpec,
}

fn fat(k: u32, gpus_per_node: u32) -> GeneratorSpec {
    GeneratorSpec::FatTree(FatTreeParams {
        k,
        gpus_per_node,
        ..FatTreeParams::default()
    })
}

fn hgx(num_sus: u32, nodes_per_su: u32, pcie: u32, spines_per_rail: u32) -> GeneratorSpec {
    GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
        num_sus,
        nodes_per_su,
        pcie_switches_per_node: pcie,
        spines_per_rail,
        ..HgxSuperpodParams::default()
    })
}

/// `[num_sus, racks_per_su, trays_per_rack, gpus_per_tray, leaves_per_rail,
/// spines_per_rail, cores_per_rail]`.
fn nvl(p: [u32; 7]) -> GeneratorSpec {
    GeneratorSpec::Nvl72Su(Nvl72SuParams {
        num_sus: p[0],
        racks_per_su: p[1],
        trays_per_rack: p[2],
        gpus_per_tray: p[3],
        leaves_per_rail: p[4],
        spines_per_rail: p[5],
        cores_per_rail: p[6],
        ..Nvl72SuParams::default()
    })
}

fn dual(segments: u32, nodes_per_segment: u32, gpus_per_node: u32, aggs: u32) -> GeneratorSpec {
    GeneratorSpec::DualPlane(DualPlaneParams {
        segments,
        nodes_per_segment,
        gpus_per_node,
        aggs_per_plane: aggs,
        ..DualPlaneParams::default()
    })
}

fn cases() -> Vec<Case> {
    let case = |name, spec| Case { name, spec };
    vec![
        case(
            "fat_tree default",
            GeneratorSpec::FatTree(FatTreeParams::default()),
        ),
        case("fat_tree smallest", fat(2, 1)),
        case("fat_tree k=4, 4 GPUs", fat(4, 4)),
        case("fat_tree k=6, 2 GPUs", fat(6, 2)),
        case("fat_tree k=8", fat(8, 1)),
        case(
            "hgx default",
            GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
        ),
        case("hgx one node", hgx(1, 1, 4, 1)),
        case("hgx 2 units of 4", hgx(2, 4, 4, 2)),
        case("hgx one PCIe switch", hgx(3, 2, 1, 2)),
        case("hgx two PCIe switches", hgx(2, 3, 2, 1)),
        case("hgx eight PCIe switches", hgx(2, 3, 8, 3)),
        case(
            "nvl72 default",
            GeneratorSpec::Nvl72Su(Nvl72SuParams::default()),
        ),
        case("nvl72 one tray", nvl([1, 1, 1, 2, 1, 1, 0])),
        case("nvl72 2 units", nvl([2, 2, 2, 4, 2, 2, 2])),
        case("nvl72 racks share leaves", nvl([1, 5, 3, 2, 2, 3, 1])),
        case("nvl72 3 units, shared leaf", nvl([3, 3, 1, 8, 1, 1, 1])),
        case("nvl72 3 units, 6 rails", nvl([3, 4, 2, 6, 3, 2, 3])),
        case(
            "dual_plane default",
            GeneratorSpec::DualPlane(DualPlaneParams::default()),
        ),
        case("dual_plane one node", dual(1, 1, 4, 1)),
        case("dual_plane 2 segments of 2", dual(2, 2, 4, 1)),
        case("dual_plane 3 segments", dual(3, 2, 4, 3)),
        case("dual_plane 12 GPUs", dual(2, 3, 12, 2)),
    ]
}

fn build(spec: &GeneratorSpec) -> Topology {
    generators::generate(spec).unwrap_or_else(|error| panic!("{spec:?}: {error}"))
}

/// The NICs each GPU has in `spec`'s generator.
fn nics_per_gpu(spec: &GeneratorSpec) -> usize {
    match spec {
        GeneratorSpec::DualPlane(_) => 2,
        _ => 1,
    }
}

// ---------------------------------------------------------------------------
// Every generated topology passes validation
// ---------------------------------------------------------------------------

#[test]
fn the_cases_cover_every_generator() {
    let mut per_kind = BTreeMap::new();
    for case in cases() {
        let kind = match case.spec {
            GeneratorSpec::FatTree(_) => "fat_tree",
            GeneratorSpec::HgxSuperpod(_) => "hgx_superpod",
            GeneratorSpec::Nvl72Su(_) => "nvl72_su",
            GeneratorSpec::DualPlane(_) => "dual_plane",
        };
        *per_kind.entry(kind).or_insert(0) += 1;
    }
    let expected = [
        ("dual_plane", 5),
        ("fat_tree", 5),
        ("hgx_superpod", 6),
        ("nvl72_su", 6),
    ];
    assert_eq!(per_kind, BTreeMap::from(expected));
}

#[test]
fn every_generated_topology_passes_validation() {
    let mut checked = 0;
    let mut elements = 0;
    for case in cases() {
        let b = generators::builder(&case.spec)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let issues = validate(b.parts());
        assert_eq!(issues.len(), 0, "{}: {issues:#?}", case.name);

        // `build` runs the same validation and must agree, as must the
        // one-step `generate`.
        let built = b
            .build()
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let generated = build(&case.spec);
        assert_eq!(
            format!("{built:?}"),
            format!("{generated:?}"),
            "{}",
            case.name
        );

        assert!(built.gpu_count() > 0, "{}", case.name);
        elements += built.domain_count() + built.gpu_count() + built.link_count();
        checked += 1;
    }
    assert_eq!(checked, 22);
    // The cases are not all toys: together they hold thousands of elements.
    assert!(elements > 5_000, "only {elements} elements validated");
}

#[test]
fn each_generator_module_agrees_with_the_spec_dispatcher() {
    let debug = |t: Result<Topology, TopologyError>| format!("{:?}", t.unwrap());
    let f = FatTreeParams::default();
    let h = HgxSuperpodParams::default();
    let n = Nvl72SuParams::default();
    let d = DualPlaneParams::default();
    assert_eq!(
        debug(fat_tree::generate(&f)),
        debug(generators::generate(&GeneratorSpec::FatTree(f.clone())))
    );
    assert_eq!(
        debug(hgx_superpod::generate(&h)),
        debug(generators::generate(&GeneratorSpec::HgxSuperpod(h.clone())))
    );
    assert_eq!(
        debug(nvl72_su::generate(&n)),
        debug(generators::generate(&GeneratorSpec::Nvl72Su(n.clone())))
    );
    assert_eq!(
        debug(dual_plane::generate(&d)),
        debug(generators::generate(&GeneratorSpec::DualPlane(d.clone())))
    );
    // The per-module builders validate cleanly too.
    assert_eq!(validate(fat_tree::builder(&f).unwrap().parts()), []);
    assert_eq!(validate(hgx_superpod::builder(&h).unwrap().parts()), []);
    assert_eq!(validate(nvl72_su::builder(&n).unwrap().parts()), []);
    assert_eq!(validate(dual_plane::builder(&d).unwrap().parts()), []);
}

#[test]
fn generation_is_deterministic() {
    for case in cases() {
        let first = format!("{:?}", build(&case.spec));
        let second = format!("{:?}", build(&case.spec));
        assert_eq!(first, second, "{}", case.name);
    }
}

// ---------------------------------------------------------------------------
// An independent re-check of the conventions
// ---------------------------------------------------------------------------

/// `domain` and its ancestors, narrowest first, by walking parents.
fn chain(t: &Topology, domain: DomainId) -> Vec<DomainId> {
    let mut path = vec![domain];
    while let Some(parent) = t.domain(*path.last().unwrap()).unwrap().parent() {
        path.push(parent);
    }
    path
}

fn switch_of(endpoint: Endpoint) -> Option<SwitchId> {
    match endpoint {
        Endpoint::Switch(id) => Some(id),
        _ => None,
    }
}

/// Checks the crate's conventions and the generators' shared rules on a
/// built topology, without using the validator.
fn check_conventions(name: &str, t: &Topology, nics_per_gpu: usize) {
    // One root, at Site level, named "site".
    assert_eq!(t.domains_at(L::Site), [t.root()], "{name}");
    let root = t.domain(t.root()).unwrap();
    assert_eq!((root.parent(), root.name()), (None, "site"), "{name}");
    assert_eq!(t.root().get(), 0, "{name}: the root is added first");

    // Parents are strictly wider, names are unique paths, and domain IDs
    // follow a depth-first walk.
    let mut names = BTreeSet::new();
    for d in t.domains() {
        assert!(
            names.insert(d.name()),
            "{name}: duplicate domain name {}",
            d.name()
        );
        let Some(parent_id) = d.parent() else {
            assert_eq!(d.id(), t.root(), "{name}");
            continue;
        };
        let parent = t.domain(parent_id).unwrap();
        assert!(parent.level() < d.level(), "{name}: {}", d.name());
        if parent_id == t.root() {
            assert!(!d.name().contains('/'), "{name}: {}", d.name());
        } else {
            let (head, tail) = d.name().rsplit_once('/').unwrap();
            assert_eq!(head, parent.name(), "{name}: {}", d.name());
            assert!(!tail.is_empty(), "{name}: {}", d.name());
        }
        // Depth-first: the previous domain is this one's parent, or lies
        // in an earlier branch below this one's parent.
        let previous = DomainId::new(d.id().get() - 1);
        assert!(
            chain(t, previous).contains(&parent_id),
            "{name}: {} is out of depth-first order",
            d.name()
        );
    }
    for d in t.domains() {
        assert!(t.children(d.id()).is_sorted(), "{name}");
    }

    // Each Node-level domain holds exactly one node, in order, and has
    // only PCIe switch children.
    let node_domains: Vec<DomainId> = t.nodes().map(|n| n.domain()).collect();
    assert_eq!(node_domains, t.domains_at(L::Node), "{name}");
    for node in t.nodes() {
        let children = t.children(node.domain());
        assert!(!children.is_empty(), "{name}");
        for child in children {
            assert_eq!(t.domain(*child).unwrap().level(), L::PcieSwitch, "{name}");
        }
        assert!(!node.gpus().is_empty(), "{name}");
    }
    assert!(t.domains_at(L::Gpu).is_empty(), "{name}");

    // GPUs: in node order, in the right NVLink domain and PCIe switch,
    // spread evenly over the PCIe switches in index order.
    let mut previous_node = None;
    for gpu in t.gpus() {
        assert!(
            previous_node <= Some(gpu.node),
            "{name}: GPUs out of node order"
        );
        previous_node = Some(gpu.node);
        let node = t.node(gpu.node).unwrap();
        let nvlink = t.domain(gpu.nvlink_domain).unwrap();
        assert_eq!(nvlink.level(), L::NvlinkDomain, "{name}");
        assert!(
            chain(t, node.domain())[1..].contains(&gpu.nvlink_domain),
            "{name}"
        );
        let pcie = t.domain(gpu.pcie_switch).unwrap();
        assert_eq!(pcie.level(), L::PcieSwitch, "{name}");
        assert_eq!(pcie.parent(), Some(node.domain()), "{name}");
    }
    for node in t.nodes() {
        let pcie = t.children(node.domain());
        let per_pcie = node.gpus().len() / pcie.len();
        assert_eq!(
            per_pcie * pcie.len(),
            node.gpus().len(),
            "{name}: uneven spread"
        );
        for (local, gpu) in node.gpus().iter().enumerate() {
            let gpu = t.gpu(*gpu).unwrap();
            assert_eq!(gpu.pcie_switch, pcie[local / per_pcie], "{name}");
            let numa = (local / per_pcie) * 2 / pcie.len();
            assert_eq!(usize::from(gpu.numa_node), numa, "{name}");
        }
    }

    // NICs: in (node, rail, plane) order; each GPU has `nics_per_gpu` of
    // them, on its rail, its PCIe switch and its NUMA node, on distinct
    // planes.
    assert_eq!(t.nic_count(), t.gpu_count() * nics_per_gpu, "{name}");
    let order: Vec<_> = t.nics().map(|n| (n.node(), n.rail(), n.plane())).collect();
    assert!(
        order.windows(2).all(|w| w[0] < w[1]),
        "{name}: NICs out of order"
    );
    for node in t.nodes() {
        for (local, gpu) in node.gpus().iter().enumerate() {
            let gpu = t.gpu(*gpu).unwrap();
            let own: Vec<_> = node
                .nics()
                .iter()
                .map(|id| t.nic(*id).unwrap())
                .filter(|nic| usize::from(nic.rail().get()) == local)
                .collect();
            assert_eq!(own.len(), nics_per_gpu, "{name}: NICs of GPU {}", gpu.id);
            let planes: BTreeSet<PlaneId> = own.iter().map(|nic| nic.plane()).collect();
            assert_eq!(planes.len(), nics_per_gpu, "{name}: one NIC per plane");
            for nic in own {
                assert_eq!(nic.pcie_switch(), gpu.pcie_switch, "{name}");
                assert_eq!(nic.numa_node(), gpu.numa_node, "{name}");
                assert!(t.nics_of(gpu.id).contains(&nic.id()), "{name}");
            }
        }
    }

    // Switches: fabric roles only, each with a plane and a link.
    for switch in t.switches() {
        assert_ne!(switch.role, SwitchRole::NvSwitch, "{name}");
        assert!(switch.plane.is_some(), "{name}");
        assert!(
            !t.links_of(Endpoint::Switch(switch.id)).is_empty(),
            "{name}"
        );
    }

    // Links: the NIC links first, in NIC order, each from a NIC up to a
    // leaf switch of the NIC's plane; then switch-to-switch links between
    // neighbouring tiers of one plane. No GPU endpoints, no duplicates.
    let mut pairs = BTreeSet::new();
    for link in t.links() {
        assert!(
            matches!(link.kind(), LinkKind::Infiniband | LinkKind::Ethernet),
            "{name}: link {} is {:?}",
            link.id(),
            link.kind()
        );
        let pair = (link.a().min(link.b()), link.a().max(link.b()));
        assert!(pairs.insert(pair), "{name}: duplicate link {}", link.id());
        let upper = t
            .switch(switch_of(link.b()).expect("links end at a switch"))
            .unwrap();
        if (link.id().get() as usize) < t.nic_count() {
            assert_eq!(
                link.a(),
                Endpoint::Nic(NicId::new(link.id().get())),
                "{name}"
            );
            let nic = t.nic(NicId::new(link.id().get())).unwrap();
            assert_eq!(upper.role, SwitchRole::Leaf, "{name}");
            assert_eq!(upper.plane, Some(nic.plane()), "{name}");
            // The leaf switch serves the Leaf-level domain the NIC is in.
            let home = t.node(nic.node()).unwrap().domain();
            assert_eq!(t.ancestor(home, L::Leaf), Some(upper.domain), "{name}");
        } else {
            let lower = t
                .switch(switch_of(link.a()).expect("a switch link"))
                .unwrap();
            assert_eq!(lower.plane, upper.plane, "{name}");
            assert!(
                matches!(
                    (lower.role, upper.role),
                    (SwitchRole::Leaf, SwitchRole::Spine) | (SwitchRole::Spine, SwitchRole::Core)
                ),
                "{name}: link {} joins {:?} to {:?}",
                link.id(),
                lower.role,
                upper.role
            );
        }
    }
    for nic in t.nics() {
        assert_eq!(t.links_of(Endpoint::Nic(nic.id())).len(), 1, "{name}");
    }

    // Within each plane every leaf switch reaches every other.
    let fabric = Fabric::new(t);
    let mut by_plane: BTreeMap<Option<PlaneId>, Vec<SwitchId>> = BTreeMap::new();
    for switch in t.switches().filter(|s| s.role == SwitchRole::Leaf) {
        by_plane.entry(switch.plane).or_default().push(switch.id);
    }
    for leaves in by_plane.values() {
        for leaf in leaves {
            assert!(
                fabric.distance(leaves[0], *leaf).is_some(),
                "{name}: leaf {leaf}"
            );
        }
    }
}

#[test]
fn every_generated_topology_follows_the_conventions() {
    for case in cases() {
        check_conventions(case.name, &build(&case.spec), nics_per_gpu(&case.spec));
    }
}

// ---------------------------------------------------------------------------
// Network hops
// ---------------------------------------------------------------------------

/// Switch-to-switch distances found by a plain breadth-first search over
/// the links, and each NIC's leaf switch read off its link.
struct Fabric {
    /// `distance[a][b]`, or `u32::MAX` if unreachable.
    distance: Vec<Vec<u32>>,
    nic_leaf: Vec<Option<SwitchId>>,
}

impl Fabric {
    fn new(t: &Topology) -> Self {
        let mut near = vec![Vec::new(); t.switch_count()];
        let mut nic_leaf = vec![None; t.nic_count()];
        for link in t.links() {
            match (link.a(), link.b()) {
                (Endpoint::Switch(a), Endpoint::Switch(b)) => {
                    near[a.get() as usize].push(b.get() as usize);
                    near[b.get() as usize].push(a.get() as usize);
                }
                (Endpoint::Nic(nic), Endpoint::Switch(s))
                | (Endpoint::Switch(s), Endpoint::Nic(nic)) => {
                    let slot = &mut nic_leaf[nic.get() as usize];
                    if slot.is_none() && t.switch(s).unwrap().role == SwitchRole::Leaf {
                        *slot = Some(s);
                    }
                }
                _ => {}
            }
        }
        let distance = (0..near.len())
            .map(|start| {
                let mut depth = vec![u32::MAX; near.len()];
                depth[start] = 0;
                let mut queue = VecDeque::from([start]);
                while let Some(at) = queue.pop_front() {
                    for &next in &near[at] {
                        if depth[next] == u32::MAX {
                            depth[next] = depth[at] + 1;
                            queue.push_back(next);
                        }
                    }
                }
                depth
            })
            .collect();
        Self { distance, nic_leaf }
    }

    fn distance(&self, a: SwitchId, b: SwitchId) -> Option<u32> {
        let d = self.distance[a.get() as usize][b.get() as usize];
        (d != u32::MAX).then_some(d)
    }

    /// The definition of `network_hops`, applied directly: the NICs of a
    /// GPU are those of its node on its PCIe switch.
    fn hops(&self, t: &Topology, a: GpuId, b: GpuId) -> Option<u32> {
        let (ga, gb) = (t.gpu(a).unwrap(), t.gpu(b).unwrap());
        if ga.nvlink_domain == gb.nvlink_domain {
            return Some(0);
        }
        let nics = |g: &topsched_model::topology::Gpu| {
            let all = t.node(g.node).unwrap().nics().iter();
            let on_switch = all.map(|id| t.nic(*id).unwrap());
            let pcie = g.pcie_switch;
            on_switch.filter(move |nic| nic.pcie_switch() == pcie)
        };
        let mut best: Option<u32> = None;
        for x in nics(ga) {
            for y in nics(gb) {
                if x.plane() != y.plane() {
                    continue;
                }
                let leaves =
                    self.nic_leaf[x.id().get() as usize].zip(self.nic_leaf[y.id().get() as usize]);
                if let Some(d) = leaves.and_then(|(from, to)| self.distance(from, to)) {
                    best = Some(best.map_or(d + 1, |b| b.min(d + 1)));
                }
            }
        }
        best
    }
}

/// Where a GPU sits in the domain tree.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Place {
    spine_group: Option<DomainId>,
    leaf: DomainId,
    nvlink: DomainId,
    /// The NVLink domain's position among its Leaf domain's children.
    nvlink_index: usize,
    node: DomainId,
    /// The PCIe switch's position among its node's children.
    pcie_index: usize,
}

fn places(t: &Topology) -> Vec<Place> {
    t.gpus()
        .map(|gpu| {
            let leaf = t.gpu_ancestor(gpu.id, L::Leaf).unwrap();
            let node = t.gpu_ancestor(gpu.id, L::Node).unwrap();
            let index = |parent: DomainId, child: DomainId| {
                t.children(parent).iter().position(|c| *c == child).unwrap()
            };
            Place {
                spine_group: t.gpu_ancestor(gpu.id, L::SpineGroup),
                leaf,
                nvlink: gpu.nvlink_domain,
                nvlink_index: index(leaf, gpu.nvlink_domain),
                node,
                pcie_index: index(node, gpu.pcie_switch),
            }
        })
        .collect()
}

/// What each generator documents about the distance between two GPUs,
/// worked out from the domain tree alone.
fn expected_hops(spec: &GeneratorSpec, a: Place, b: Place) -> Option<u8> {
    if a.nvlink == b.nvlink {
        return Some(0);
    }
    match spec {
        GeneratorSpec::FatTree(_) => Some(if a.leaf == b.leaf {
            1
        } else if a.spine_group == b.spine_group {
            3
        } else {
            5
        }),
        // Rails never meet: only GPUs behind PCIe switches of the same
        // index share a rail.
        GeneratorSpec::HgxSuperpod(_) => {
            (a.pcie_index == b.pcie_index).then_some(if a.leaf == b.leaf { 1 } else { 3 })
        }
        GeneratorSpec::Nvl72Su(params) => {
            let leaf_of = |p: Place| p.nvlink_index % params.leaves_per_rail as usize;
            (a.pcie_index == b.pcie_index).then_some(if a.leaf != b.leaf {
                5
            } else if leaf_of(a) == leaf_of(b) {
                1
            } else {
                3
            })
        }
        // Every leaf of a plane meets at the aggregation switches.
        GeneratorSpec::DualPlane(_) => Some(if a.leaf == b.leaf && a.pcie_index == b.pcie_index {
            1
        } else {
            3
        }),
    }
}

/// How many ordered GPU pairs are at each distance.
type Histogram = BTreeMap<Option<u8>, usize>;

/// Checks `network_hops` for every ordered pair of GPUs and returns the
/// histogram of the answers.
fn check_hops(name: &str, spec: &GeneratorSpec, t: &Topology) -> Histogram {
    let fabric = Fabric::new(t);
    let place = places(t);
    let mut histogram = Histogram::new();
    for a in t.gpus() {
        for b in t.gpus() {
            let hops = t.network_hops(a.id, b.id);
            let (pa, pb) = (place[a.id.get() as usize], place[b.id.get() as usize]);
            assert_eq!(
                hops,
                expected_hops(spec, pa, pb),
                "{name}: GPUs {} and {} against the documented distance",
                a.id,
                b.id
            );
            assert_eq!(
                hops.map(u32::from),
                fabric.hops(t, a.id, b.id),
                "{name}: GPUs {} and {} against a search of the links",
                a.id,
                b.id
            );
            assert_eq!(
                hops == Some(0),
                t.same_nvlink_domain(a.id, b.id),
                "{name}: zero hops means shared NVLink"
            );
            *histogram.entry(hops).or_insert(0) += 1;
        }
    }
    histogram
}

#[test]
fn network_hops_is_right_for_every_pair_in_every_generated_topology() {
    let mut pairs = 0;
    for case in cases() {
        let t = build(&case.spec);
        let histogram = check_hops(case.name, &case.spec, &t);
        let total: usize = histogram.values().sum();
        assert_eq!(total, t.gpu_count() * t.gpu_count(), "{}", case.name);
        // Every GPU is zero hops from itself, and only odd distances
        // occur on the fabric: up to a tier and down again.
        assert!(histogram[&Some(0)] >= t.gpu_count(), "{}", case.name);
        for hops in histogram.keys().flatten() {
            assert!(matches!(hops, 0 | 1 | 3 | 5), "{}: {hops} hops", case.name);
        }
        pairs += total;
    }
    assert!(pairs > 500_000, "only {pairs} pairs checked");
}

fn histogram(entries: &[(Option<u8>, usize)]) -> Histogram {
    entries.iter().copied().collect()
}

#[test]
fn fat_tree_hop_histogram() {
    // k = 4: 16 hosts of one GPU; 2 hosts per edge, 4 per pod.
    let spec = fat(4, 1);
    let found = check_hops("fat_tree", &spec, &build(&spec));
    let expected = [
        (Some(0), 16),     // itself
        (Some(1), 16),     // the other host on its edge
        (Some(3), 16 * 2), // the other edge of its pod
        (Some(5), 16 * 12),
    ];
    assert_eq!(found, histogram(&expected));

    // With 4 GPUs per node the node's own GPUs are NVLink neighbours.
    let spec = fat(4, 4);
    let found = check_hops("fat_tree", &spec, &build(&spec));
    let expected = [
        (Some(0), 64 * 4),
        (Some(1), 64 * 4),
        (Some(3), 64 * 8),
        (Some(5), 64 * 48),
    ];
    assert_eq!(found, histogram(&expected));
}

#[test]
fn hgx_superpod_hop_histogram() {
    // 2 units of 4 nodes; 8 GPUs per node, 2 per PCIe switch.
    let spec = hgx(2, 4, 4, 2);
    let found = check_hops("hgx", &spec, &build(&spec));
    let expected = [
        (Some(0), 64 * 8),     // its own node
        (Some(1), 64 * 3 * 2), // 3 other nodes in the unit, 2 GPUs on its rails
        (Some(3), 64 * 4 * 2), // 4 nodes in the other unit
        (None, 64 * 7 * 6),    // GPUs on other rails of any other node
    ];
    assert_eq!(found, histogram(&expected));

    // With one PCIe switch a GPU can use every rail of its node.
    let spec = hgx(3, 2, 1, 2);
    let found = check_hops("hgx", &spec, &build(&spec));
    let expected = [(Some(0), 48 * 8), (Some(1), 48 * 8), (Some(3), 48 * 32)];
    assert_eq!(found, histogram(&expected));

    // With eight, only its own.
    let spec = hgx(2, 3, 8, 3);
    let found = check_hops("hgx", &spec, &build(&spec));
    let expected = [
        (Some(0), 48 * 8),
        (Some(1), 48 * 2),
        (Some(3), 48 * 3),
        (None, 48 * 5 * 7),
    ];
    assert_eq!(found, histogram(&expected));
}

#[test]
fn nvl72_su_hop_histogram() {
    // 2 units of 2 racks of 2 trays of 4 GPUs; one leaf per rack and rail.
    let spec = nvl([2, 2, 2, 4, 2, 2, 2]);
    let found = check_hops("nvl72", &spec, &build(&spec));
    let expected = [
        (Some(0), 32 * 8), // its rack: NVLink
        (Some(3), 32 * 4), // the unit's other rack, GPUs on its rails
        (Some(5), 32 * 8), // the other unit's two racks
        (None, 32 * 12),
    ];
    assert_eq!(found, histogram(&expected));

    // 5 racks sharing 2 leaves per rail: racks 0, 2 and 4 use leaf 0 and
    // racks 1 and 3 use leaf 1. Each rack has 3 trays of 2 GPUs, one GPU
    // per PCIe switch, so a GPU has 3 rail-mates in every other rack.
    let spec = nvl([1, 5, 3, 2, 2, 3, 1]);
    let found = check_hops("nvl72", &spec, &build(&spec));
    // Ordered pairs of distinct racks on one leaf: 3 * 2 on leaf 0, 2 on leaf 1.
    let same_leaf = 3 * 2 + 2;
    let other_leaf = 5 * 4 - same_leaf;
    let expected = [
        (Some(0), 30 * 6),
        (Some(1), same_leaf * 6 * 3),
        (Some(3), other_leaf * 6 * 3),
        (None, 5 * 4 * 6 * 3),
    ];
    assert_eq!(found, histogram(&expected));
}

#[test]
fn nvl72_su_default_rack_is_one_72_gpu_nvlink_domain() {
    let t = build(&GeneratorSpec::Nvl72Su(Nvl72SuParams::default()));
    let racks = t.domains_at(L::NvlinkDomain);
    assert_eq!(racks.len(), 8);
    for rack in racks {
        let gpus = t.gpus_in(*rack);
        assert_eq!(gpus.len(), 72);
        assert_eq!(t.nodes_in(*rack).len(), 18);
        assert_eq!(t.network_hops(gpus[0], gpus[71]), Some(0));
    }
    // Rack to rack inside the unit: leaf, spine, leaf.
    let (first, second) = (t.gpus_in(racks[0])[0], t.gpus_in(racks[1])[0]);
    assert_eq!(t.network_hops(first, second), Some(3));
}

#[test]
fn dual_plane_hop_histogram() {
    // 2 segments of 2 nodes of 4 GPUs, one GPU per PCIe switch.
    let spec = dual(2, 2, 4, 1);
    let found = check_hops("dual_plane", &spec, &build(&spec));
    let expected = [
        (Some(0), 16 * 4),          // its own node
        (Some(1), 16),              // its rail-mate on the segment's other node
        (Some(3), 16 * 3 + 16 * 8), // other rails there, and the other segment
    ];
    assert_eq!(found, histogram(&expected));
}

#[test]
fn dual_plane_distances_hold_on_each_plane_alone() {
    let spec = dual(2, 2, 4, 2);
    let t = build(&spec);
    let fabric = Fabric::new(&t);
    // Any two GPUs on different nodes can talk over either plane, at the
    // same distance: losing a plane costs nothing but capacity.
    for a in t.gpus() {
        for b in t.gpus().filter(|b| b.node != a.node) {
            let mut per_plane = BTreeMap::new();
            for x in t.nics_of(a.id) {
                for y in t.nics_of(b.id) {
                    let (x, y) = (t.nic(*x).unwrap(), t.nic(*y).unwrap());
                    if x.plane() != y.plane() {
                        continue;
                    }
                    let from = fabric.nic_leaf[x.id().get() as usize].unwrap();
                    let to = fabric.nic_leaf[y.id().get() as usize].unwrap();
                    let hops = fabric.distance(from, to).unwrap() + 1;
                    let best = per_plane.entry(x.plane()).or_insert(hops);
                    *best = (*best).min(hops);
                }
            }
            let overall = u32::from(t.network_hops(a.id, b.id).unwrap());
            let expected = [(PlaneId::new(0), overall), (PlaneId::new(1), overall)];
            assert_eq!(per_plane, BTreeMap::from(expected));
        }
    }
    // The planes share no switch.
    for link in t.links().skip(t.nic_count()) {
        let (a, b) = (switch_of(link.a()).unwrap(), switch_of(link.b()).unwrap());
        assert_eq!(t.switch(a).unwrap().plane, t.switch(b).unwrap().plane);
    }
    let plane_0 = t
        .switches()
        .find(|s| s.plane == Some(PlaneId::new(0)))
        .unwrap();
    let plane_1 = t
        .switches()
        .find(|s| s.plane == Some(PlaneId::new(1)))
        .unwrap();
    assert_eq!(fabric.distance(plane_0.id, plane_1.id), None);
}

// ---------------------------------------------------------------------------
// The shape of each generator
// ---------------------------------------------------------------------------

fn names_at(t: &Topology, level: L) -> Vec<&str> {
    t.domains_at(level)
        .iter()
        .map(|d| t.domain(*d).unwrap().name())
        .collect()
}

fn switches_with(t: &Topology, role: SwitchRole) -> Vec<SwitchId> {
    t.switches()
        .filter(|s| s.role == role)
        .map(|s| s.id)
        .collect()
}

/// The switches `switch` is linked to, with link IDs, in link order.
fn switch_neighbours(t: &Topology, switch: SwitchId) -> Vec<SwitchId> {
    t.links_of(Endpoint::Switch(switch))
        .iter()
        .filter_map(|id| {
            let link = t.link(*id).unwrap();
            match (switch_of(link.a()), switch_of(link.b())) {
                (Some(a), Some(b)) => Some(if a == switch { b } else { a }),
                _ => None,
            }
        })
        .collect()
}

#[test]
fn fat_tree_shape() {
    for (k, gpus_per_node) in [(2_usize, 1_usize), (4, 1), (4, 4), (6, 2), (8, 1)] {
        let t = build(&fat(k as u32, gpus_per_node as u32));
        let half = k / 2;
        let hosts = k * half * half;
        assert_eq!(t.domains_at(L::SpineGroup).len(), k);
        assert_eq!(t.domains_at(L::Leaf).len(), k * half);
        assert_eq!(t.domains_at(L::NvlinkDomain).len(), hosts);
        assert_eq!(t.domains_at(L::Node).len(), hosts);
        assert_eq!(t.domains_at(L::PcieSwitch).len(), hosts);
        assert_eq!(t.domains_at(L::Plane).len(), 0);
        assert_eq!(t.domain_count(), 1 + k + k * half + 3 * hosts);
        assert_eq!(t.node_count(), hosts);
        assert_eq!(t.gpu_count(), hosts * gpus_per_node);
        assert_eq!(t.nic_count(), hosts * gpus_per_node);
        assert_eq!(t.switch_count(), k * half * 2 + half * half);
        assert_eq!(t.link_count(), hosts * gpus_per_node + 2 * k * half * half);

        // Switch order and placement: edges, aggregations, cores.
        let edges = switches_with(&t, SwitchRole::Leaf);
        let aggregations = switches_with(&t, SwitchRole::Spine);
        let cores = switches_with(&t, SwitchRole::Core);
        assert_eq!(
            (edges.len(), aggregations.len(), cores.len()),
            (k * half, k * half, half * half)
        );
        assert!(edges.last() < aggregations.first() && aggregations.last() < cores.first());
        let domain_of = |s: &SwitchId| t.switch(*s).unwrap().domain;
        assert_eq!(
            edges.iter().map(domain_of).collect::<Vec<_>>(),
            t.domains_at(L::Leaf)
        );
        for (i, aggregation) in aggregations.iter().enumerate() {
            assert_eq!(
                domain_of(aggregation),
                t.domains_at(L::SpineGroup)[i / half]
            );
        }
        assert!(cores.iter().all(|c| domain_of(c) == t.root()));
        assert!(t.switches().all(|s| s.plane == Some(PlaneId::new(0))));

        // Wiring.
        for pod in 0..k {
            let pod_aggregations = &aggregations[pod * half..(pod + 1) * half];
            for e in 0..half {
                let edge = edges[pod * half + e];
                assert_eq!(switch_neighbours(&t, edge), pod_aggregations, "k={k}");
                let nic_links = t.links_of(Endpoint::Switch(edge)).len() - half;
                assert_eq!(nic_links, half * gpus_per_node, "k={k}");
            }
            for j in 0..half {
                let mut expected: Vec<SwitchId> = edges[pod * half..(pod + 1) * half].to_vec();
                expected.extend(&cores[j * half..(j + 1) * half]);
                assert_eq!(
                    switch_neighbours(&t, aggregations[pod * half + j]),
                    expected,
                    "k={k}"
                );
            }
        }
        for (c, core) in cores.iter().enumerate() {
            // Aggregation switch c / (k/2) of every pod.
            let expected: Vec<SwitchId> = (0..k)
                .map(|pod| aggregations[pod * half + c / half])
                .collect();
            assert_eq!(switch_neighbours(&t, *core), expected, "k={k}");
        }
        // Every NIC is on plane 0 and its rail is its GPU's index.
        for nic in t.nics() {
            assert_eq!(nic.plane(), PlaneId::new(0));
            assert_eq!(
                usize::from(nic.rail().get()),
                nic.id().get() as usize % gpus_per_node
            );
        }
    }
}

#[test]
fn fat_tree_names_are_paths() {
    let t = build(&fat(4, 1));
    assert_eq!(
        names_at(&t, L::SpineGroup),
        ["pod0", "pod1", "pod2", "pod3"]
    );
    assert_eq!(
        names_at(&t, L::Leaf)[..3],
        ["pod0/edge0", "pod0/edge1", "pod1/edge0"]
    );
    assert_eq!(
        names_at(&t, L::NvlinkDomain)[..3],
        ["pod0/edge0/nvl0", "pod0/edge0/nvl1", "pod0/edge1/nvl0"]
    );
    assert_eq!(names_at(&t, L::Node)[1], "pod0/edge0/nvl1/node1");
    assert_eq!(
        names_at(&t, L::PcieSwitch)[15],
        "pod3/edge1/nvl1/node1/pcie0"
    );
    // Depth-first: the first seven domains walk down the first branch.
    let first: Vec<&str> = t.domains().take(7).map(|d| d.name()).collect();
    assert_eq!(
        first,
        [
            "site",
            "pod0",
            "pod0/edge0",
            "pod0/edge0/nvl0",
            "pod0/edge0/nvl0/node0",
            "pod0/edge0/nvl0/node0/pcie0",
            "pod0/edge0/nvl1",
        ]
    );
}

#[test]
fn hgx_superpod_shape() {
    for (sus, nodes, pcie, spines) in [
        (1_usize, 32_usize, 4_usize, 4_usize),
        (2, 4, 4, 2),
        (3, 2, 1, 2),
        (2, 3, 8, 3),
    ] {
        let t = build(&hgx(sus as u32, nodes as u32, pcie as u32, spines as u32));
        assert_eq!(t.domains_at(L::Leaf).len(), sus);
        assert_eq!(t.domains_at(L::SpineGroup).len(), 0);
        assert_eq!(t.domains_at(L::NvlinkDomain).len(), sus * nodes);
        assert_eq!(t.domains_at(L::PcieSwitch).len(), sus * nodes * pcie);
        assert_eq!(t.domain_count(), 1 + sus + sus * nodes * (2 + pcie));
        assert_eq!(t.node_count(), sus * nodes);
        assert_eq!(t.gpu_count(), sus * nodes * 8);
        assert_eq!(t.nic_count(), t.gpu_count());
        assert_eq!(t.switch_count(), sus * 8 + 8 * spines);
        assert_eq!(t.link_count(), t.nic_count() + sus * 8 * spines);

        // One node per NVLink domain, 8 GPUs spread evenly.
        for nvlink in t.domains_at(L::NvlinkDomain) {
            assert_eq!(t.nodes_in(*nvlink).len(), 1);
            assert_eq!(t.gpus_in(*nvlink).len(), 8);
        }
        for pcie_switch in t.domains_at(L::PcieSwitch) {
            assert_eq!(t.gpus_in(*pcie_switch).len(), 8 / pcie);
        }

        // Leaves: per unit, one per rail, in the unit's domain. Spines:
        // per rail, in the site domain.
        let leaves = switches_with(&t, SwitchRole::Leaf);
        let spine_switches = switches_with(&t, SwitchRole::Spine);
        assert_eq!((leaves.len(), spine_switches.len()), (sus * 8, 8 * spines));
        assert!(leaves.last() < spine_switches.first());
        assert!(switches_with(&t, SwitchRole::Core).is_empty());
        for (i, leaf) in leaves.iter().enumerate() {
            let (su, rail) = (i / 8, i % 8);
            let switch = t.switch(*leaf).unwrap();
            assert_eq!(switch.domain, t.domains_at(L::Leaf)[su]);
            assert_eq!(switch.plane, Some(PlaneId::new(rail as u32)));
            // Every rail-r leaf to every rail-r spine, and nothing else.
            assert_eq!(
                switch_neighbours(&t, *leaf),
                &spine_switches[rail * spines..(rail + 1) * spines]
            );
            // The rail-r NIC of each of the unit's nodes.
            assert_eq!(t.links_of(Endpoint::Switch(*leaf)).len(), nodes + spines);
        }
        for (i, spine) in spine_switches.iter().enumerate() {
            let switch = t.switch(*spine).unwrap();
            assert_eq!(switch.domain, t.root());
            assert_eq!(switch.plane, Some(PlaneId::new((i / spines) as u32)));
        }
        // GPU r's NIC is on rail r, plane r, cabled to its unit's rail-r leaf.
        for nic in t.nics() {
            let rail = nic.id().get() as usize % 8;
            assert_eq!(usize::from(nic.rail().get()), rail);
            assert_eq!(nic.plane(), PlaneId::new(rail as u32));
            let su = nic.node().get() as usize / nodes;
            let link = t.link(t.links_of(Endpoint::Nic(nic.id()))[0]).unwrap();
            assert_eq!(link.b(), Endpoint::Switch(leaves[su * 8 + rail]));
        }
    }
}

#[test]
fn hgx_superpod_names_are_paths() {
    let t = build(&hgx(2, 3, 4, 1));
    assert_eq!(names_at(&t, L::Leaf), ["su0", "su1"]);
    assert_eq!(
        names_at(&t, L::NvlinkDomain)[..4],
        ["su0/nvl0", "su0/nvl1", "su0/nvl2", "su1/nvl0"]
    );
    assert_eq!(names_at(&t, L::Node)[4], "su1/nvl1/node1");
    assert_eq!(
        names_at(&t, L::PcieSwitch)[20..],
        [
            "su1/nvl2/node2/pcie0",
            "su1/nvl2/node2/pcie1",
            "su1/nvl2/node2/pcie2",
            "su1/nvl2/node2/pcie3"
        ]
    );
}

#[test]
fn nvl72_su_shape() {
    for p in [
        [1, 8, 18, 4, 8, 4, 2],
        [2, 2, 2, 4, 2, 2, 2],
        [1, 5, 3, 2, 2, 3, 1],
        [3, 4, 2, 6, 3, 2, 3],
    ] {
        let t = build(&nvl(p));
        let [sus, racks, trays, gpus, leaves_per_rail, spines_per_rail, cores_per_rail] =
            p.map(|v| v as usize);
        let cores_per_rail = if sus > 1 { cores_per_rail } else { 0 };
        assert_eq!(t.domains_at(L::Leaf).len(), sus);
        assert_eq!(t.domains_at(L::NvlinkDomain).len(), sus * racks);
        assert_eq!(t.domains_at(L::Node).len(), sus * racks * trays);
        assert_eq!(t.domains_at(L::PcieSwitch).len(), sus * racks * trays * 2);
        assert_eq!(t.domain_count(), 1 + sus + sus * racks * (1 + 3 * trays));
        assert_eq!(t.gpu_count(), sus * racks * trays * gpus);
        assert_eq!(t.nic_count(), t.gpu_count());

        // A rack is one NVLink domain holding all its trays.
        for rack in t.domains_at(L::NvlinkDomain) {
            assert_eq!(t.nodes_in(*rack).len(), trays);
            assert_eq!(t.gpus_in(*rack).len(), trays * gpus);
        }
        for pcie_switch in t.domains_at(L::PcieSwitch) {
            assert_eq!(t.gpus_in(*pcie_switch).len(), gpus / 2);
        }

        let leaves = switches_with(&t, SwitchRole::Leaf);
        let spines = switches_with(&t, SwitchRole::Spine);
        let cores = switches_with(&t, SwitchRole::Core);
        assert_eq!(leaves.len(), sus * gpus * leaves_per_rail);
        assert_eq!(spines.len(), sus * gpus * spines_per_rail);
        assert_eq!(cores.len(), gpus * cores_per_rail);
        assert!(leaves.last() < spines.first());
        assert!(cores.is_empty() || spines.last() < cores.first());
        assert_eq!(
            t.link_count(),
            t.nic_count() + leaves.len() * spines_per_rail + spines.len() * cores_per_rail
        );

        for (i, leaf) in leaves.iter().enumerate() {
            let (su, rail) = (i / (gpus * leaves_per_rail), i / leaves_per_rail % gpus);
            let switch = t.switch(*leaf).unwrap();
            assert_eq!(switch.domain, t.domains_at(L::Leaf)[su]);
            assert_eq!(switch.plane, Some(PlaneId::new(rail as u32)));
            let first = (su * gpus + rail) * spines_per_rail;
            assert_eq!(
                switch_neighbours(&t, *leaf),
                &spines[first..first + spines_per_rail]
            );
        }
        for (i, spine) in spines.iter().enumerate() {
            let (su, rail) = (i / (gpus * spines_per_rail), i / spines_per_rail % gpus);
            let switch = t.switch(*spine).unwrap();
            assert_eq!(switch.domain, t.root());
            assert_eq!(switch.plane, Some(PlaneId::new(rail as u32)));
            let first = (su * gpus + rail) * leaves_per_rail;
            let mut expected = leaves[first..first + leaves_per_rail].to_vec();
            expected.extend(&cores[rail * cores_per_rail..(rail + 1) * cores_per_rail]);
            assert_eq!(switch_neighbours(&t, *spine), expected);
        }
        for (i, core) in cores.iter().enumerate() {
            let rail = i / cores_per_rail;
            let switch = t.switch(*core).unwrap();
            assert_eq!(switch.domain, t.root());
            assert_eq!(switch.plane, Some(PlaneId::new(rail as u32)));
            // Every spine of the rail, in every unit.
            assert_eq!(switch_neighbours(&t, *core).len(), sus * spines_per_rail);
        }
        // Leaf i of a rail serves rack i, wrapping when leaves are fewer.
        for nic in t.nics() {
            let rail = nic.id().get() as usize % gpus;
            let tray = nic.node().get() as usize;
            let (su, rack) = (tray / (racks * trays), tray / trays % racks);
            assert_eq!(usize::from(nic.rail().get()), rail);
            assert_eq!(nic.plane(), PlaneId::new(rail as u32));
            let link = t.link(t.links_of(Endpoint::Nic(nic.id()))[0]).unwrap();
            let leaf = leaves[(su * gpus + rail) * leaves_per_rail + rack % leaves_per_rail];
            assert_eq!(link.b(), Endpoint::Switch(leaf));
        }
    }
}

#[test]
fn nvl72_su_has_cores_only_with_several_units() {
    let one = build(&nvl([1, 2, 2, 4, 2, 2, 5]));
    assert!(switches_with(&one, SwitchRole::Core).is_empty());
    let two = build(&nvl([2, 2, 2, 4, 2, 2, 5]));
    assert_eq!(switches_with(&two, SwitchRole::Core).len(), 4 * 5);
}

#[test]
fn nvl72_su_names_are_paths() {
    let t = build(&Nvl72SuParams::default().into_spec());
    assert_eq!(names_at(&t, L::Leaf), ["su0"]);
    assert_eq!(names_at(&t, L::NvlinkDomain)[3], "su0/rack3");
    // Rack 3 holds trays 54..72 of the unit.
    assert_eq!(names_at(&t, L::Node)[3 * 18 + 12], "su0/rack3/node12");
    assert_eq!(
        names_at(&t, L::PcieSwitch)[(3 * 18 + 12) * 2 + 1],
        "su0/rack3/node12/pcie1"
    );
}

trait IntoSpec {
    fn into_spec(self) -> GeneratorSpec;
}

impl IntoSpec for Nvl72SuParams {
    fn into_spec(self) -> GeneratorSpec {
        GeneratorSpec::Nvl72Su(self)
    }
}

#[test]
fn dual_plane_shape() {
    for (segments, nodes, gpus, aggs) in [
        (2_usize, 16_usize, 8_usize, 2_usize),
        (1, 1, 4, 1),
        (3, 2, 4, 3),
        (2, 3, 12, 2),
    ] {
        let t = build(&dual(
            segments as u32,
            nodes as u32,
            gpus as u32,
            aggs as u32,
        ));
        assert_eq!(t.domains_at(L::Leaf).len(), segments);
        assert_eq!(t.domains_at(L::NvlinkDomain).len(), segments * nodes);
        assert_eq!(t.domains_at(L::PcieSwitch).len(), segments * nodes * 4);
        assert_eq!(t.domain_count(), 1 + segments + segments * nodes * 6);
        assert_eq!(t.gpu_count(), segments * nodes * gpus);
        assert_eq!(t.nic_count(), 2 * t.gpu_count());
        assert_eq!(t.switch_count(), segments * 2 * gpus + 2 * aggs);
        assert_eq!(t.link_count(), t.nic_count() + segments * 2 * gpus * aggs);
        for pcie_switch in t.domains_at(L::PcieSwitch) {
            assert_eq!(t.gpus_in(*pcie_switch).len(), gpus / 4);
        }

        let leaves = switches_with(&t, SwitchRole::Leaf);
        let agg_switches = switches_with(&t, SwitchRole::Spine);
        assert_eq!(
            (leaves.len(), agg_switches.len()),
            (segments * 2 * gpus, 2 * aggs)
        );
        assert!(leaves.last() < agg_switches.first());
        for (i, leaf) in leaves.iter().enumerate() {
            let (segment, plane) = (i / (2 * gpus), i / gpus % 2);
            let switch = t.switch(*leaf).unwrap();
            assert_eq!(switch.domain, t.domains_at(L::Leaf)[segment]);
            assert_eq!(switch.plane, Some(PlaneId::new(plane as u32)));
            assert_eq!(
                switch_neighbours(&t, *leaf),
                &agg_switches[plane * aggs..(plane + 1) * aggs]
            );
            // One NIC per node of the segment: its rail, its plane.
            assert_eq!(t.links_of(Endpoint::Switch(*leaf)).len(), nodes + aggs);
        }
        for (i, agg) in agg_switches.iter().enumerate() {
            let switch = t.switch(*agg).unwrap();
            assert_eq!(switch.domain, t.root());
            assert_eq!(switch.plane, Some(PlaneId::new((i / aggs) as u32)));
        }

        // Each GPU has two NIC records on one rail and PCIe switch, one
        // per plane, cabled to the matching leaf.
        for gpu in t.gpus() {
            let nics = t.nics_of(gpu.id);
            let rail = gpu.id.get() as usize % gpus;
            let own: Vec<_> = nics
                .iter()
                .map(|id| t.nic(*id).unwrap())
                .filter(|nic| usize::from(nic.rail().get()) == rail)
                .collect();
            let planes: Vec<u32> = own.iter().map(|nic| nic.plane().get()).collect();
            assert_eq!(planes, [0, 1]);
            let segment = gpu.node.get() as usize / nodes;
            for nic in own {
                assert_eq!(nic.pcie_switch(), gpu.pcie_switch);
                let link = t.link(t.links_of(Endpoint::Nic(nic.id()))[0]).unwrap();
                let plane = nic.plane().get() as usize;
                let leaf = leaves[(segment * 2 + plane) * gpus + rail];
                assert_eq!(link.b(), Endpoint::Switch(leaf));
            }
        }
    }
}

#[test]
fn dual_plane_names_are_paths() {
    let t = build(&dual(2, 2, 4, 1));
    assert_eq!(names_at(&t, L::Leaf), ["seg0", "seg1"]);
    assert_eq!(
        names_at(&t, L::NvlinkDomain),
        ["seg0/nvl0", "seg0/nvl1", "seg1/nvl0", "seg1/nvl1"]
    );
    assert_eq!(names_at(&t, L::Node)[3], "seg1/nvl1/node1");
    assert_eq!(names_at(&t, L::PcieSwitch)[15], "seg1/nvl1/node1/pcie3");
}

// ---------------------------------------------------------------------------
// Insertion order
// ---------------------------------------------------------------------------

#[test]
fn elements_are_inserted_in_the_documented_order() {
    for case in cases() {
        let t = build(&case.spec);
        let name = case.name;
        // Domains depth-first: each subtree is one contiguous run of IDs
        // starting at its root.
        for d in t.domains() {
            let mut below = vec![d.id()];
            let mut next = 0;
            while next < below.len() {
                below.extend(t.children(below[next]));
                next += 1;
            }
            below.sort();
            let run: Vec<DomainId> = (d.id().get()..d.id().get() + below.len() as u32)
                .map(DomainId::new)
                .collect();
            assert_eq!(below, run, "{name}: subtree of {}", d.name());
        }
        // Nodes follow their domains; GPUs their nodes; NICs their GPUs.
        assert!(t.nodes().map(|n| n.domain()).is_sorted(), "{name}");
        assert!(
            t.gpus().map(|g| (g.node, g.pcie_switch)).is_sorted(),
            "{name}"
        );
        let per_gpu = nics_per_gpu(&case.spec);
        for nic in t.nics() {
            let gpu = t.gpu(GpuId::new(nic.id().get() / per_gpu as u32)).unwrap();
            assert_eq!(
                (nic.node(), nic.pcie_switch()),
                (gpu.node, gpu.pcie_switch),
                "{name}"
            );
        }
        // Switches by tier; links by tier, the lower end never decreasing.
        let tier = |role| match role {
            SwitchRole::Leaf => 0,
            SwitchRole::Spine => 1,
            SwitchRole::Core => 2,
            SwitchRole::NvSwitch => 3,
        };
        assert!(t.switches().map(|s| tier(s.role)).is_sorted(), "{name}");
        let link_tier = |id: LinkId| {
            let link = t.link(id).unwrap();
            match link.a() {
                Endpoint::Nic(nic) => (0, nic.get()),
                Endpoint::Switch(s) => (1 + tier(t.switch(s).unwrap().role), s.get()),
                Endpoint::Gpu(gpu) => (9, gpu.get()),
            }
        };
        assert!(t.links().map(|l| link_tier(l.id())).is_sorted(), "{name}");
    }
}

// ---------------------------------------------------------------------------
// Fabric and GPU settings
// ---------------------------------------------------------------------------

#[test]
fn nics_and_links_default_to_400g_without_oversubscription() {
    for case in cases() {
        let t = build(&case.spec);
        assert!(
            t.nics().all(|n| n.bandwidth_mbps() == 400_000),
            "{}",
            case.name
        );
        for link in t.links() {
            assert_eq!(link.bandwidth_mbps(), 400_000, "{}", case.name);
            assert_eq!(link.oversubscription_bp(), 10_000, "{}", case.name);
            assert_eq!(link.kind(), LinkKind::Infiniband, "{}", case.name);
        }
    }
}

#[test]
fn fabric_settings_are_applied_by_every_generator() {
    let fabric = FabricParams {
        nic_bandwidth_mbps: 200_000,
        link_bandwidth_mbps: 800_000,
        oversubscription_bp: 30_000,
        link_kind: LinkKind::Ethernet,
    };
    let gpu = GpuSpec::new(GpuModel::B200, 183_000, 1_000, false).unwrap();
    let specs = [
        GeneratorSpec::FatTree(FatTreeParams {
            fabric,
            gpu: gpu.clone(),
            ..FatTreeParams::default()
        }),
        GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
            fabric,
            gpu: gpu.clone(),
            nodes_per_su: 2,
            ..HgxSuperpodParams::default()
        }),
        GeneratorSpec::Nvl72Su(Nvl72SuParams {
            fabric,
            gpu: gpu.clone(),
            racks_per_su: 2,
            leaves_per_rail: 2,
            trays_per_rack: 2,
            ..Nvl72SuParams::default()
        }),
        GeneratorSpec::DualPlane(DualPlaneParams {
            fabric,
            gpu: gpu.clone(),
            nodes_per_segment: 2,
            ..DualPlaneParams::default()
        }),
    ];
    for spec in specs {
        let t = build(&spec);
        assert!(t.gpus().all(|g| g.spec == gpu), "{spec:?}");
        assert!(t.nics().all(|n| n.bandwidth_mbps() == 200_000), "{spec:?}");
        for link in t.links() {
            assert_eq!(link.bandwidth_mbps(), 800_000);
            assert_eq!(link.oversubscription_bp(), 30_000);
            assert_eq!(link.kind(), LinkKind::Ethernet);
        }
    }
}

#[test]
fn default_gpu_specs() {
    let h100 = GpuSpec::new(GpuModel::H100Sxm, 81_920, 7_200_000, true).unwrap();
    let gb200 = GpuSpec::new(GpuModel::Gb200, 196_608, 14_400_000, true).unwrap();
    assert_eq!(FatTreeParams::default().gpu, h100);
    assert_eq!(HgxSuperpodParams::default().gpu, h100);
    assert_eq!(DualPlaneParams::default().gpu, h100);
    assert_eq!(Nvl72SuParams::default().gpu, gb200);
    let t = build(&GeneratorSpec::Nvl72Su(Nvl72SuParams::default()));
    assert!(t.gpus().all(|g| g.spec == gb200));
}

// ---------------------------------------------------------------------------
// Refused parameters
// ---------------------------------------------------------------------------

#[test]
fn bad_parameters_are_refused_before_anything_is_built() {
    let bad = [
        (
            fat(0, 1),
            "fat_tree",
            "k must be even and at least 2, got 0",
        ),
        (
            fat(5, 1),
            "fat_tree",
            "k must be even and at least 2, got 5",
        ),
        (fat(4, 0), "fat_tree", "gpus_per_node must not be zero"),
        (hgx(0, 4, 4, 2), "hgx_superpod", "num_sus must not be zero"),
        (
            hgx(1, 0, 4, 2),
            "hgx_superpod",
            "nodes_per_su must not be zero",
        ),
        (
            hgx(1, 4, 3, 2),
            "hgx_superpod",
            "pcie_switches_per_node must divide 8 (1, 2, 4 or 8), got 3",
        ),
        (
            hgx(1, 4, 4, 0),
            "hgx_superpod",
            "spines_per_rail must not be zero",
        ),
        (
            nvl([0, 2, 2, 4, 2, 2, 2]),
            "nvl72_su",
            "num_sus must not be zero",
        ),
        (
            nvl([1, 0, 2, 4, 2, 2, 2]),
            "nvl72_su",
            "racks_per_su must not be zero",
        ),
        (
            nvl([1, 2, 0, 4, 2, 2, 2]),
            "nvl72_su",
            "trays_per_rack must not be zero",
        ),
        (
            nvl([1, 2, 2, 0, 2, 2, 2]),
            "nvl72_su",
            "gpus_per_tray must not be zero",
        ),
        (
            nvl([1, 2, 2, 4, 0, 2, 2]),
            "nvl72_su",
            "leaves_per_rail must not be zero",
        ),
        (
            nvl([1, 2, 2, 4, 2, 0, 2]),
            "nvl72_su",
            "spines_per_rail must not be zero",
        ),
        (
            nvl([2, 2, 2, 4, 2, 2, 0]),
            "nvl72_su",
            "cores_per_rail must not be zero when num_sus is more than 1",
        ),
        (dual(0, 2, 4, 1), "dual_plane", "segments must not be zero"),
        (
            dual(2, 0, 4, 1),
            "dual_plane",
            "nodes_per_segment must not be zero",
        ),
        (
            dual(2, 2, 0, 1),
            "dual_plane",
            "gpus_per_node must not be zero",
        ),
        (
            dual(2, 2, 4, 0),
            "dual_plane",
            "aggs_per_plane must not be zero",
        ),
    ];
    for (spec, generator, reason) in bad {
        let expected = TopologyError::InvalidParams {
            generator,
            reason: reason.to_owned(),
        };
        assert_eq!(generators::generate(&spec).unwrap_err(), expected);
        assert_eq!(generators::builder(&spec).unwrap_err(), expected);
        assert!(expected.issues().is_empty());
        assert_eq!(
            expected.to_string(),
            format!("invalid {generator} parameters: {reason}")
        );
    }
}

#[test]
fn impossible_values_are_refused_with_the_reason() {
    let reason = |spec: GeneratorSpec| match generators::generate(&spec).unwrap_err() {
        TopologyError::InvalidParams { reason, .. } => reason,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(
        reason(nvl([1, 2, 2, 3, 2, 2, 2])),
        "gpus_per_tray must be a multiple of 2, the number of PCIe switches per node, got 3"
    );
    assert_eq!(
        reason(nvl([1, 2, 2, 4, 3, 2, 2])),
        "leaves_per_rail must be at most racks_per_su (2), since each leaf serves at least one rack, got 3"
    );
    assert_eq!(
        reason(dual(2, 2, 6, 1)),
        "gpus_per_node must be a multiple of 4, the number of PCIe switches per node, got 6"
    );
    assert_eq!(
        reason(fat(4, 65_537)),
        "gpus_per_node must be at most 65536, got 65537"
    );
    assert_eq!(
        reason(GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
            gpus_per_node: 4,
            ..HgxSuperpodParams::default()
        })),
        "gpus_per_node is fixed at 8 for HGX nodes, got 4"
    );
    assert_eq!(
        reason(fat(100_000, 1)),
        "the cluster is too large: it would have more than 4294967295 domains"
    );
    let mut slow = DualPlaneParams::default();
    slow.fabric.nic_bandwidth_mbps = 0;
    assert_eq!(
        reason(GeneratorSpec::DualPlane(slow)),
        "fabric.nic_bandwidth_mbps must not be zero"
    );
    let mut undersubscribed = Nvl72SuParams::default();
    undersubscribed.fabric.oversubscription_bp = 5_000;
    assert_eq!(
        reason(GeneratorSpec::Nvl72Su(undersubscribed)),
        "fabric.oversubscription_bp must be at least 10000 (1:1), got 5000"
    );
}

// ---------------------------------------------------------------------------
// GeneratorSpec on the wire
// ---------------------------------------------------------------------------

#[test]
fn a_bare_kind_selects_a_generator_with_its_defaults() {
    let parse = |json: &str| serde_json::from_str::<GeneratorSpec>(json).unwrap();
    assert_eq!(
        parse(r#"{"kind": "fat_tree"}"#),
        GeneratorSpec::FatTree(FatTreeParams::default())
    );
    assert_eq!(
        parse(r#"{"kind": "hgx_superpod"}"#),
        GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default())
    );
    assert_eq!(
        parse(r#"{"kind": "nvl72_su"}"#),
        GeneratorSpec::Nvl72Su(Nvl72SuParams::default())
    );
    assert_eq!(
        parse(r#"{"kind": "dual_plane"}"#),
        GeneratorSpec::DualPlane(DualPlaneParams::default())
    );
}

#[test]
fn given_fields_override_defaults_one_by_one() {
    let spec: GeneratorSpec = serde_json::from_str(
        r#"{
            "kind": "nvl72_su",
            "num_sus": 2,
            "fabric": { "oversubscription_bp": 20000, "link_kind": "ethernet" },
            "gpu": { "model": "b300", "memory_mib": 300000, "nvlink_bandwidth_mbps": 1, "mig_capable": false }
        }"#,
    )
    .unwrap();
    let GeneratorSpec::Nvl72Su(params) = spec else {
        panic!("wrong kind");
    };
    let defaults = Nvl72SuParams::default();
    assert_eq!(params.num_sus, 2);
    assert_eq!(params.racks_per_su, defaults.racks_per_su);
    assert_eq!(params.fabric.oversubscription_bp, 20_000);
    assert_eq!(params.fabric.link_kind, LinkKind::Ethernet);
    assert_eq!(params.fabric.nic_bandwidth_mbps, 400_000);
    assert_eq!(params.gpu.model(), &GpuModel::B300);
}

#[test]
fn unknown_kinds_and_fields_are_parse_errors() {
    let error = |json: &str| {
        serde_json::from_str::<GeneratorSpec>(json)
            .unwrap_err()
            .to_string()
    };
    assert!(error(r#"{"kind": "torus"}"#).contains("unknown variant `torus`"));
    assert!(error(r#"{"k": 4}"#).contains("missing field `kind`"));
    // A misspelt or misplaced field is not silently ignored.
    assert!(error(r#"{"kind": "fat_tree", "kk": 4}"#).contains("unknown field `kk`"));
    assert!(error(r#"{"kind": "fat_tree", "num_sus": 4}"#).contains("unknown field `num_sus`"));
    assert!(
        error(r#"{"kind": "fat_tree", "fabric": {"speed": 1}}"#).contains("unknown field `speed`")
    );
    assert!(error(r#"{"kind": "fat_tree", "k": -2}"#).contains("invalid value"));
    // The GPU spec is validated by the model as it is read.
    let no_memory = r#"{"kind": "fat_tree", "gpu": {"model": "b200", "memory_mib": 0, "nvlink_bandwidth_mbps": 0, "mig_capable": false}}"#;
    assert!(error(no_memory).contains("a GPU must have memory"));
}

#[test]
fn specs_round_trip_through_json() {
    for case in cases() {
        let json = serde_json::to_string(&case.spec).unwrap();
        let back: GeneratorSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, case.spec, "{}", case.name);
    }
}

#[test]
fn default_fat_tree_wire_format() {
    let value = serde_json::to_value(GeneratorSpec::FatTree(FatTreeParams::default())).unwrap();
    let expected = serde_json::json!({
        "kind": "fat_tree",
        "k": 4,
        "gpus_per_node": 1,
        "gpu": {
            "model": "h100-sxm",
            "memory_mib": 81_920,
            "nvlink_bandwidth_mbps": 7_200_000,
            "mig_capable": true
        },
        "fabric": {
            "nic_bandwidth_mbps": 400_000,
            "link_bandwidth_mbps": 400_000,
            "oversubscription_bp": 10_000,
            "link_kind": "infiniband"
        }
    });
    assert_eq!(value, expected);
}
