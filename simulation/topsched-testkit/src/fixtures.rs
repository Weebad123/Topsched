//! Small clusters built by hand, with answers known in advance.
//!
//! Each fixture is a cluster small enough to draw on paper, written
//! out element by element, and the facts about it that a test can hold
//! the core to: how many GPUs and NVLink domains it has, how many
//! switches apart its named GPUs are, and the largest gang of each
//! group size that fits it while it is empty.
//!
//! | Fixture | Cluster |
//! | --- | --- |
//! | [`two_node_two_rail`] | Two hosts of two GPUs, each GPU on its own rail and plane. |
//! | [`one_nvl72_rack`] | One NVL72 rack: 18 trays of 4 GPUs, one NVLink domain of 72. |
//! | [`oversubscribed_two_zone`] | Two zones of two hosts, joined through two spines at 2:1. |
//! | [`dual_plane_small`] | Two hosts of four GPUs, every GPU on both planes. |
//! | [`degraded_link`] | Two leaves under one spine, one of the two uplinks at a quarter of the line rate. |
//!
//! [`SnapshotFixture`] puts a cluster into a known state: jobs on
//! GPUs, health records, reservations, applied as deltas to an empty
//! snapshot as the engine applies a cycle.
//!
//! ```
//! use topsched_testkit::fixtures::{two_node_two_rail, SnapshotFixture};
//! use topsched_testkit::topsched_core::model::gpu::GpuModel;
//! use topsched_testkit::topsched_core::model::topology::TopologyLevel;
//!
//! let (cluster, facts) = two_node_two_rail();
//! assert_eq!(facts.hops("n0g0", "n1g1"), Some(None));
//! let snapshot = SnapshotFixture::new(cluster)
//!     .occupy(&[facts.gpu("n0g0")], "train")
//!     .build()
//!     .unwrap();
//! // One GPU of each host is free: no group of two fits.
//! let (_, largest) = snapshot.largest_placeable_gang(TopologyLevel::Site, &GpuModel::H100Sxm, 2);
//! assert_eq!(largest, 2);
//! ```

use std::collections::BTreeMap;
use std::sync::Arc;

use topsched_core::index::{ClusterSnapshot, Delta, DeltaBatch, IndexConfig};
use topsched_model::allocation::AllocationState;
use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::health::HealthRecord;
use topsched_model::ids::{
    AllocationId, DomainId, GpuId, LinkId, ReservationId, Revision, Timestamp, WorkloadId,
};
use topsched_model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_model::topology::{LinkKind, SwitchRole, TopologyLevel, NO_OVERSUBSCRIPTION_BP};
use topsched_topology::loader::from_spec;
use topsched_topology::spec::{DomainSpec, GpuSpecEntry, LinkSpec, NicSpec, NodeSpec, SwitchSpec};
use topsched_topology::{Topology, TopologySpec};

use crate::gen::topology::allocation_of;
use crate::{Result, TestkitError};

/// The line rate of every NIC and link of the fixtures: 400 Gb/s.
pub const LINE_RATE_MBPS: u64 = 400_000;

/// What is known about a fixture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixtureFacts {
    /// The fixture's name.
    pub name: &'static str,
    /// How many GPUs it has.
    pub gpus: u32,
    /// How many NVLink domains it has.
    pub nvlink_domains: u32,
    /// The GPU model of every GPU.
    pub model: GpuModel,
    /// Its GPUs by name, such as `n0g1`: GPU 1 of host 0.
    pub gpu_names: BTreeMap<String, GpuId>,
    /// Its links of note, by name.
    pub link_names: BTreeMap<String, LinkId>,
    /// Pairs of named GPUs and the number of switches between them:
    /// 0 within an NVLink domain, `None` where the fabric does not join
    /// them.
    pub hops: Vec<(String, String, Option<u8>)>,
    /// For a group size, the largest gang of groups of that size that
    /// fits the empty cluster, every group inside one NVLink domain.
    pub largest_gang: BTreeMap<u32, u32>,
}

impl FixtureFacts {
    /// The GPU called `name`.
    ///
    /// # Panics
    ///
    /// If the fixture has no GPU of that name.
    #[must_use]
    #[track_caller]
    pub fn gpu(&self, name: &str) -> GpuId {
        *self
            .gpu_names
            .get(name)
            .unwrap_or_else(|| panic!("{} has no GPU {name}", self.name))
    }

    /// The link called `name`.
    ///
    /// # Panics
    ///
    /// If the fixture has no link of that name.
    #[must_use]
    #[track_caller]
    pub fn link(&self, name: &str) -> LinkId {
        *self
            .link_names
            .get(name)
            .unwrap_or_else(|| panic!("{} has no link {name}", self.name))
    }

    /// The switches between `a` and `b` as the facts have them, either
    /// way round: `Some(None)` where the fabric does not join them,
    /// and `None` if the facts do not say.
    #[must_use]
    pub fn hops(&self, a: &str, b: &str) -> Option<Option<u8>> {
        self.hops
            .iter()
            .find(|(x, y, _)| (x == a && y == b) || (x == b && y == a))
            .map(|(_, _, hops)| *hops)
    }
}

/// An H100, as the core's generators make it.
fn h100() -> GpuSpec {
    GpuSpec::new(GpuModel::H100Sxm, 81_920, 7_200_000, true).expect("a valid GPU")
}

/// A GB200, as the core's NVL72 generator makes it.
fn gb200() -> GpuSpec {
    GpuSpec::new(GpuModel::Gb200, 196_608, 14_400_000, true).expect("a valid GPU")
}

/// An explicit specification as it is written, by name.
#[derive(Default)]
struct Draft {
    domains: Vec<DomainSpec>,
    nodes: Vec<NodeSpec>,
    gpus: Vec<GpuSpecEntry>,
    nics: Vec<NicSpec>,
    switches: Vec<SwitchSpec>,
    links: Vec<LinkSpec>,
    gpu_names: BTreeMap<String, GpuId>,
    link_names: BTreeMap<String, LinkId>,
}

impl Draft {
    fn domain(&mut self, name: &str, level: TopologyLevel, parent: Option<&str>) -> &mut Self {
        self.domains.push(DomainSpec {
            name: name.to_owned(),
            level,
            parent: parent.map(str::to_owned),
            labels: BTreeMap::new(),
        });
        self
    }

    /// A host `name` with its Node-level domain under `parent` and the
    /// PCIe switch domains `name/pcie{i}`.
    fn host(&mut self, name: &str, parent: &str, pcie_switches: u32) -> &mut Self {
        self.domain(name, TopologyLevel::Node, Some(parent));
        for index in 0..pcie_switches {
            let pcie = format!("{name}/pcie{index}");
            self.domain(&pcie, TopologyLevel::PcieSwitch, Some(name));
        }
        self.nodes.push(NodeSpec {
            name: name.to_owned(),
            domain: name.to_owned(),
        });
        self
    }

    fn gpu(&mut self, name: &str, host: &str, spec: GpuSpec, nvlink: &str, pcie: u32) -> &mut Self {
        let id = GpuId::new(self.gpus.len() as u32);
        self.gpu_names.insert(name.to_owned(), id);
        self.gpus.push(GpuSpecEntry {
            name: Some(name.to_owned()),
            node: host.to_owned(),
            spec,
            nvlink_domain: nvlink.to_owned(),
            pcie_switch: format!("{host}/pcie{pcie}"),
            numa_node: 0,
        });
        self
    }

    fn nic(&mut self, name: &str, host: &str, rail: u16, plane: u32, pcie: u32) -> &mut Self {
        self.nics.push(NicSpec {
            name: name.to_owned(),
            node: host.to_owned(),
            rail,
            plane,
            pcie_switch: format!("{host}/pcie{pcie}"),
            numa_node: 0,
            bandwidth_mbps: LINE_RATE_MBPS,
        });
        self
    }

    fn switch(&mut self, name: &str, role: SwitchRole, plane: u32, domain: &str) -> &mut Self {
        self.switches.push(SwitchSpec {
            name: name.to_owned(),
            role,
            plane: Some(plane),
            domain: domain.to_owned(),
        });
        self
    }

    /// A link from `a` to `b`, written `nic:NAME` or `switch:NAME`,
    /// remembered as `name` if one is given.
    fn link(
        &mut self,
        a: &str,
        b: &str,
        mbps: u64,
        oversubscription_bp: u32,
        name: Option<&str>,
    ) -> &mut Self {
        if let Some(name) = name {
            self.link_names
                .insert(name.to_owned(), LinkId::new(self.links.len() as u32));
        }
        self.links.push(LinkSpec {
            a: a.to_owned(),
            b: b.to_owned(),
            kind: LinkKind::Infiniband,
            bandwidth_mbps: mbps,
            oversubscription_bp,
        });
        self
    }

    fn build(
        self,
        facts: impl FnOnce(BTreeMap<String, GpuId>, BTreeMap<String, LinkId>) -> FixtureFacts,
    ) -> (Topology, FixtureFacts) {
        let spec = TopologySpec::Explicit {
            domains: self.domains,
            nodes: self.nodes,
            gpus: self.gpus,
            nics: self.nics,
            switches: self.switches,
            links: self.links,
        };
        let topology = from_spec(&spec).expect("a fixture is a valid cluster");
        (topology, facts(self.gpu_names, self.link_names))
    }
}

fn pairs(list: &[(&str, &str, Option<u8>)]) -> Vec<(String, String, Option<u8>)> {
    list.iter()
        .map(|(a, b, hops)| ((*a).to_owned(), (*b).to_owned(), *hops))
        .collect()
}

/// Two hosts of two H100s, each host its own NVLink domain. GPU `g` of
/// a host has one NIC, on its own PCIe switch, on rail and plane `g`;
/// each rail has one leaf switch.
///
/// ```text
/// site ── pod (leaf domain): leaves rail0 (plane 0) and rail1 (plane 1)
///         ├── nvl0 ── n0: g0 ─ nic ─ rail0, g1 ─ nic ─ rail1
///         └── nvl1 ── n1: g0 ─ nic ─ rail0, g1 ─ nic ─ rail1
/// ```
///
/// GPUs of a host are 0 switches apart; GPU `g` of one host and GPU
/// `g` of the other are 1 apart, under their rail's leaf; GPUs on
/// different rails of different hosts are not joined at all.
#[must_use]
pub fn two_node_two_rail() -> (Topology, FixtureFacts) {
    let mut d = Draft::default();
    d.domain("site", TopologyLevel::Site, None)
        .domain("pod", TopologyLevel::Leaf, Some("site"));
    for n in 0..2 {
        let (nvl, host) = (format!("nvl{n}"), format!("n{n}"));
        d.domain(&nvl, TopologyLevel::NvlinkDomain, Some("pod"))
            .host(&host, &nvl, 2);
        for g in 0..2_u32 {
            d.gpu(&format!("n{n}g{g}"), &host, h100(), &nvl, g).nic(
                &format!("n{n}nic{g}"),
                &host,
                g as u16,
                g,
                g,
            );
        }
    }
    for rail in 0..2_u32 {
        d.switch(&format!("rail{rail}"), SwitchRole::Leaf, rail, "pod");
    }
    for n in 0..2 {
        for g in 0..2 {
            d.link(
                &format!("nic:n{n}nic{g}"),
                &format!("switch:rail{g}"),
                LINE_RATE_MBPS,
                NO_OVERSUBSCRIPTION_BP,
                None,
            );
        }
    }
    d.build(|gpu_names, link_names| FixtureFacts {
        name: "two_node_two_rail",
        gpus: 4,
        nvlink_domains: 2,
        model: GpuModel::H100Sxm,
        gpu_names,
        link_names,
        hops: pairs(&[
            ("n0g0", "n0g1", Some(0)),
            ("n0g0", "n1g0", Some(1)),
            ("n0g1", "n1g1", Some(1)),
            ("n0g0", "n1g1", None),
            ("n0g1", "n1g0", None),
        ]),
        largest_gang: BTreeMap::from([(1, 4), (2, 4), (3, 0), (4, 0)]),
    })
}

/// One NVL72 rack: 18 compute trays of 4 GB200s, all 72 in one NVLink
/// domain. GPU `g` of a tray has a NIC on rail and plane `g`, on the
/// tray's PCIe switch `g / 2`, cabled to the rack's leaf of that rail.
///
/// Every two GPUs are 0 switches apart: the rack is one NVLink domain.
#[must_use]
pub fn one_nvl72_rack() -> (Topology, FixtureFacts) {
    let mut d = Draft::default();
    d.domain("site", TopologyLevel::Site, None)
        .domain("su0", TopologyLevel::Leaf, Some("site"))
        .domain("rack0", TopologyLevel::NvlinkDomain, Some("su0"));
    for t in 0..18 {
        let tray = format!("t{t}");
        d.host(&tray, "rack0", 2);
        for g in 0..4_u32 {
            d.gpu(&format!("t{t}g{g}"), &tray, gb200(), "rack0", g / 2)
                .nic(&format!("t{t}nic{g}"), &tray, g as u16, g, g / 2);
        }
    }
    for rail in 0..4_u32 {
        d.switch(&format!("rail{rail}"), SwitchRole::Leaf, rail, "su0");
    }
    for t in 0..18 {
        for g in 0..4 {
            d.link(
                &format!("nic:t{t}nic{g}"),
                &format!("switch:rail{g}"),
                LINE_RATE_MBPS,
                NO_OVERSUBSCRIPTION_BP,
                None,
            );
        }
    }
    d.build(|gpu_names, link_names| FixtureFacts {
        name: "one_nvl72_rack",
        gpus: 72,
        nvlink_domains: 1,
        model: GpuModel::Gb200,
        gpu_names,
        link_names,
        hops: pairs(&[
            ("t0g0", "t0g3", Some(0)),
            ("t0g0", "t17g3", Some(0)),
            ("t5g1", "t12g2", Some(0)),
        ]),
        largest_gang: BTreeMap::from([
            (1, 72),
            (4, 72),
            (7, 70),
            (8, 72),
            (36, 72),
            (72, 72),
            (73, 0),
        ]),
    })
}

/// Two zones, each a leaf domain of two hosts of four H100s, every
/// host its own NVLink domain. Every GPU has a NIC on plane 0, rail
/// its index, cabled to its zone's leaf; each leaf has an uplink to
/// each of two spines, at 2:1.
///
/// ```text
///            spine0    spine1          (uplinks at 2:1)
///            /    \    /    \
///        leaf-z0          leaf-z1
///        /     \          /     \
///      n0      n1       n2      n3     (4 GPUs each)
/// ```
///
/// GPUs of a host are 0 switches apart, of one zone 1, of different
/// zones 3: leaf, spine, leaf.
#[must_use]
pub fn oversubscribed_two_zone() -> (Topology, FixtureFacts) {
    let mut d = Draft::default();
    d.domain("site", TopologyLevel::Site, None);
    for z in 0..2 {
        let zone = format!("z{z}");
        d.domain(&zone, TopologyLevel::Leaf, Some("site"));
        for local in 0..2 {
            let n = z * 2 + local;
            let (nvl, host) = (format!("nvl{n}"), format!("n{n}"));
            d.domain(&nvl, TopologyLevel::NvlinkDomain, Some(&zone))
                .host(&host, &nvl, 1);
            for g in 0..4_u32 {
                d.gpu(&format!("n{n}g{g}"), &host, h100(), &nvl, 0).nic(
                    &format!("n{n}nic{g}"),
                    &host,
                    g as u16,
                    0,
                    0,
                );
            }
        }
        d.switch(&format!("leaf{z}"), SwitchRole::Leaf, 0, &zone);
    }
    d.switch("spine0", SwitchRole::Spine, 0, "site")
        .switch("spine1", SwitchRole::Spine, 0, "site");
    for n in 0..4 {
        for g in 0..4 {
            d.link(
                &format!("nic:n{n}nic{g}"),
                &format!("switch:leaf{}", n / 2),
                LINE_RATE_MBPS,
                NO_OVERSUBSCRIPTION_BP,
                None,
            );
        }
    }
    for z in 0..2 {
        for s in 0..2 {
            d.link(
                &format!("switch:leaf{z}"),
                &format!("switch:spine{s}"),
                LINE_RATE_MBPS,
                20_000,
                Some(&format!("leaf{z}-spine{s}")),
            );
        }
    }
    d.build(|gpu_names, link_names| FixtureFacts {
        name: "oversubscribed_two_zone",
        gpus: 16,
        nvlink_domains: 4,
        model: GpuModel::H100Sxm,
        gpu_names,
        link_names,
        hops: pairs(&[
            ("n0g0", "n0g3", Some(0)),
            ("n0g0", "n1g0", Some(1)),
            ("n0g2", "n1g3", Some(1)),
            ("n0g0", "n2g0", Some(3)),
            ("n1g3", "n3g1", Some(3)),
        ]),
        largest_gang: BTreeMap::from([(1, 16), (2, 16), (3, 12), (4, 16), (5, 0)]),
    })
}

/// Two hosts of four H100s, each host its own NVLink domain, on two
/// PCIe switches of two GPUs. Every GPU has two NICs on its PCIe
/// switch, rail its index: one on plane 0 and one on plane 1. Each
/// plane has one leaf that every NIC of the plane is cabled to.
///
/// GPUs of a host are 0 switches apart, of different hosts 1: either
/// plane joins them, and so does the other if one goes down.
#[must_use]
pub fn dual_plane_small() -> (Topology, FixtureFacts) {
    let mut d = Draft::default();
    d.domain("site", TopologyLevel::Site, None)
        .domain("seg0", TopologyLevel::Leaf, Some("site"));
    for n in 0..2 {
        let (nvl, host) = (format!("nvl{n}"), format!("n{n}"));
        d.domain(&nvl, TopologyLevel::NvlinkDomain, Some("seg0"))
            .host(&host, &nvl, 2);
        for g in 0..4_u32 {
            d.gpu(&format!("n{n}g{g}"), &host, h100(), &nvl, g / 2);
            for plane in 0..2 {
                d.nic(
                    &format!("n{n}nic{g}p{plane}"),
                    &host,
                    g as u16,
                    plane,
                    g / 2,
                );
            }
        }
    }
    for plane in 0..2_u32 {
        d.switch(&format!("plane{plane}"), SwitchRole::Leaf, plane, "seg0");
    }
    for n in 0..2 {
        for g in 0..4 {
            for plane in 0..2 {
                d.link(
                    &format!("nic:n{n}nic{g}p{plane}"),
                    &format!("switch:plane{plane}"),
                    LINE_RATE_MBPS,
                    NO_OVERSUBSCRIPTION_BP,
                    None,
                );
            }
        }
    }
    d.build(|gpu_names, link_names| FixtureFacts {
        name: "dual_plane_small",
        gpus: 8,
        nvlink_domains: 2,
        model: GpuModel::H100Sxm,
        gpu_names,
        link_names,
        hops: pairs(&[
            ("n0g0", "n0g3", Some(0)),
            ("n0g0", "n1g0", Some(1)),
            ("n0g1", "n1g3", Some(1)),
        ]),
        largest_gang: BTreeMap::from([(1, 8), (2, 8), (3, 6), (4, 8), (8, 0)]),
    })
}

/// Two leaves, each over one host of two H100s, under one spine. The
/// uplink of leaf 1, named `degraded`, runs at a quarter of the line
/// rate; that of leaf 0, `healthy`, at all of it.
///
/// GPUs of a host are 0 switches apart and of different hosts 3.
#[must_use]
pub fn degraded_link() -> (Topology, FixtureFacts) {
    let mut d = Draft::default();
    d.domain("site", TopologyLevel::Site, None);
    for n in 0..2 {
        let (leaf, nvl, host) = (format!("l{n}"), format!("nvl{n}"), format!("n{n}"));
        d.domain(&leaf, TopologyLevel::Leaf, Some("site"))
            .domain(&nvl, TopologyLevel::NvlinkDomain, Some(&leaf))
            .host(&host, &nvl, 1);
        for g in 0..2_u32 {
            d.gpu(&format!("n{n}g{g}"), &host, h100(), &nvl, 0).nic(
                &format!("n{n}nic{g}"),
                &host,
                g as u16,
                0,
                0,
            );
        }
        d.switch(&format!("leaf{n}"), SwitchRole::Leaf, 0, &leaf);
    }
    d.switch("spine", SwitchRole::Spine, 0, "site");
    for n in 0..2 {
        for g in 0..2 {
            d.link(
                &format!("nic:n{n}nic{g}"),
                &format!("switch:leaf{n}"),
                LINE_RATE_MBPS,
                NO_OVERSUBSCRIPTION_BP,
                None,
            );
        }
    }
    d.link(
        "switch:leaf0",
        "switch:spine",
        LINE_RATE_MBPS,
        NO_OVERSUBSCRIPTION_BP,
        Some("healthy"),
    )
    .link(
        "switch:leaf1",
        "switch:spine",
        LINE_RATE_MBPS / 4,
        NO_OVERSUBSCRIPTION_BP,
        Some("degraded"),
    );
    d.build(|gpu_names, link_names| FixtureFacts {
        name: "degraded_link",
        gpus: 4,
        nvlink_domains: 2,
        model: GpuModel::H100Sxm,
        gpu_names,
        link_names,
        hops: pairs(&[("n0g0", "n0g1", Some(0)), ("n0g0", "n1g0", Some(3))]),
        largest_gang: BTreeMap::from([(1, 4), (2, 4), (3, 0)]),
    })
}

/// Every fixture, by name.
#[must_use]
pub fn all() -> Vec<(Topology, FixtureFacts)> {
    vec![
        two_node_two_rail(),
        one_nvl72_rack(),
        oversubscribed_two_zone(),
        dual_plane_small(),
        degraded_link(),
    ]
}

/// A cluster put into a known state: jobs on GPUs, health records and
/// reservations, applied as deltas to an empty snapshot, one batch for
/// each call, in the order of the calls.
#[derive(Clone, Debug)]
pub struct SnapshotFixture {
    topology: Arc<Topology>,
    config: Arc<IndexConfig>,
    /// One batch for each call, or why it could not be made.
    batches: Vec<core::result::Result<Vec<Delta>, String>>,
    jobs: u32,
}

impl SnapshotFixture {
    /// The empty, healthy `topology`.
    #[must_use]
    pub fn new(topology: impl Into<Arc<Topology>>) -> Self {
        Self {
            topology: topology.into(),
            config: Arc::new(IndexConfig::default()),
            batches: Vec::new(),
            jobs: 0,
        }
    }

    /// The index settings the snapshot is built with, instead of the
    /// default.
    #[must_use]
    pub fn config(mut self, config: IndexConfig) -> Self {
        self.config = Arc::new(config);
        self
    }

    /// A Running job of `workload` on `gpus`, rank by rank in that
    /// order: an allocation named `{workload}-a{n}`, `n` counted over
    /// the jobs of the fixture.
    #[must_use]
    pub fn occupy(self, gpus: &[GpuId], workload: &str) -> Self {
        self.occupy_as(gpus, workload, AllocationState::Running)
    }

    /// [`occupy`](Self::occupy), in `state`.
    #[must_use]
    pub fn occupy_as(mut self, gpus: &[GpuId], workload: &str, state: AllocationState) -> Self {
        let id = format!("{workload}-a{}", self.jobs);
        self.jobs += 1;
        let made = WorkloadId::new(workload)
            .map_err(TestkitError::from)
            .and_then(|workload| {
                allocation_of(
                    &self.topology,
                    AllocationId::new(id)?,
                    workload,
                    gpus,
                    state,
                )
            });
        // What could not be made is kept for `build` to report.
        self.batches.push(
            made.map(|allocation| vec![Delta::AddAllocation(allocation)])
                .map_err(|error| error.to_string()),
        );
        self
    }

    /// A health record.
    #[must_use]
    pub fn health(mut self, record: HealthRecord) -> Self {
        self.batches.push(Ok(vec![Delta::Health(record)]));
        self
    }

    /// An Active reservation `id` for `workload` of `gpus` GPUs in
    /// `domain`, made at time zero, expected to start at one hour and
    /// expiring at two.
    #[must_use]
    pub fn reserve(mut self, id: &str, workload: &str, domain: DomainId, gpus: u32) -> Self {
        let hour = 60 * 60 * 1_000;
        let made = (|| -> Result<Reservation> {
            Ok(Reservation::new(
                ReservationId::new(id)?,
                WorkloadId::new(workload)?,
                vec![DomainClaim::new(domain, gpus)?],
                Timestamp::UNIX_EPOCH,
                Timestamp::from_millis(hour),
                Timestamp::from_millis(2 * hour),
                ReservationState::Active,
            )?)
        })();
        self.batches.push(
            made.map(|reservation| vec![Delta::AddReservation(reservation)])
                .map_err(|error| error.to_string()),
        );
        self
    }

    /// The snapshot: the empty cluster at revision 1, and every batch
    /// applied to it in turn, at revisions 2, 3 and so on.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Unsatisfiable`] with the first thing that could
    /// not be made or that a batch refused: a GPU the cluster does not
    /// have, a GPU held twice, a name that is no ID.
    pub fn build(self) -> Result<ClusterSnapshot> {
        let mut snapshot =
            ClusterSnapshot::empty(self.topology.clone(), self.config.clone(), Revision::new(1))
                .map_err(|error| TestkitError::Unsatisfiable(error.to_string()))?;
        for (index, deltas) in self.batches.into_iter().enumerate() {
            let deltas = deltas
                .map_err(|why| TestkitError::Unsatisfiable(format!("step {index}: {why}")))?;
            let batch = DeltaBatch {
                revision: Revision::new(index as u64 + 2),
                deltas,
            };
            snapshot
                .apply_in_place(&batch)
                .map_err(|error| TestkitError::Unsatisfiable(format!("step {index}: {error}")))?;
        }
        Ok(snapshot)
    }
}
