//! `topology.proto`: GPUs and their models, the topology as the server
//! returns it, the specs a cluster is bootstrapped from, and health.
//!
//! # Specs
//!
//! The spec types of `topsched-topology` are plain records: what makes
//! one a cluster is decided when it is built, by
//! [`topsched_topology::loader::from_spec`], which names every element
//! that does not fit. The conversions here check what the wire can get
//! wrong, an enum, a number too wide, labels out of order, and leave the
//! rest to it. A parameter of a generator that is left out takes the
//! core's default; the way back writes every parameter out.

use std::collections::BTreeMap;

use topsched_model::gpu::{GpuModel, GpuSpec, MigProfile, MAX_MIG_COMPUTE_SLICES};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability, RiskScore};
use topsched_model::ids::{
    DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, RailId, SwitchId, Timestamp,
};
use topsched_model::topology::{
    Domain, Endpoint, Gpu, Link, LinkKind, Nic, Node, Switch, SwitchRole, TopologyLevel,
    NO_OVERSUBSCRIPTION_BP,
};
use topsched_topology::generators::{
    DualPlaneParams, FabricParams, FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};
use topsched_topology::spec::{
    DomainSpec, GpuSpecEntry, LinkSpec, NicSpec, NodeSpec, SwitchSpec, TopologySpec,
};
use topsched_topology::Topology;

use super::common::{labels_from_proto, labels_to_proto};
use super::{
    core_enum, count, enum_from_i32, list, model_error, narrow, opt_core_enum, req, sorted_unique,
    unit_enum,
};
use crate::error::{ConvertError, ConvertResult, ConvertResultExt};
use crate::v1;

/// The largest NUMA node the core holds.
const MAX_NUMA_NODE: u32 = u8::MAX as u32;
/// The largest rail the core holds.
const MAX_RAIL: u32 = u16::MAX as u32;

// ---------------------------------------------------------------------
// GPUs
// ---------------------------------------------------------------------

impl From<&GpuModel> for v1::GpuModel {
    fn from(model: &GpuModel) -> Self {
        use v1::gpu_model::Kind;
        let known = |known: v1::KnownGpuModel| Some(Kind::Known(known.into()));
        let kind = match model {
            GpuModel::H100Sxm => known(v1::KnownGpuModel::H100Sxm),
            GpuModel::H200Sxm => known(v1::KnownGpuModel::H200Sxm),
            GpuModel::B200 => known(v1::KnownGpuModel::B200),
            GpuModel::Gb200 => known(v1::KnownGpuModel::Gb200),
            GpuModel::B300 => known(v1::KnownGpuModel::B300),
            GpuModel::Other(name) => Some(Kind::Other(name.clone())),
            // The core's enum is non-exhaustive. A model added to it is
            // added to `KnownGpuModel` and here in the same change:
            // `tests/convert_round_trip.rs` fails until it is, so no model
            // ever travels as this.
            _ => None,
        };
        Self { kind }
    }
}

impl TryFrom<v1::GpuModel> for GpuModel {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if neither is set; at `known`
    /// for a value that is unknown or unspecified; at `other` for a name
    /// the core refuses.
    fn try_from(model: v1::GpuModel) -> ConvertResult<Self> {
        use v1::gpu_model::Kind;
        match req(model.kind, "kind")? {
            Kind::Known(value) => Ok(match enum_from_i32::<v1::KnownGpuModel>(value, "known")? {
                v1::KnownGpuModel::Unspecified => unreachable!("refused by `enum_from_i32`"),
                v1::KnownGpuModel::H100Sxm => Self::H100Sxm,
                v1::KnownGpuModel::H200Sxm => Self::H200Sxm,
                v1::KnownGpuModel::B200 => Self::B200,
                v1::KnownGpuModel::Gb200 => Self::Gb200,
                v1::KnownGpuModel::B300 => Self::B300,
            }),
            Kind::Other(name) => {
                Self::other(name).map_err(|source| ConvertError::model("other", source))
            }
        }
    }
}

impl From<&GpuSpec> for v1::GpuSpec {
    fn from(spec: &GpuSpec) -> Self {
        Self {
            model: Some(spec.model().into()),
            memory_mib: spec.memory_mib(),
            nvlink_bandwidth_mbps: spec.nvlink_bandwidth_mbps(),
            mig_capable: spec.mig_capable(),
        }
    }
}

impl TryFrom<v1::GpuSpec> for GpuSpec {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `model` for a model that is missing or does not convert, and
    /// at `memory_mib` for no memory.
    fn try_from(spec: v1::GpuSpec) -> ConvertResult<Self> {
        let model = GpuModel::try_from(req(spec.model, "model")?).at("model")?;
        Self::new(
            model,
            spec.memory_mib,
            spec.nvlink_bandwidth_mbps,
            spec.mig_capable,
        )
        .map_err(|source| model_error(source, "", &[("memory_mib", "memory_mib")]))
    }
}

impl From<&MigProfile> for v1::MigProfile {
    fn from(profile: &MigProfile) -> Self {
        Self {
            name: profile.name().to_owned(),
            compute_slices: u32::from(profile.compute_slices()),
            memory_mib: profile.memory_mib(),
        }
    }
}

impl TryFrom<v1::MigProfile> for MigProfile {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::OutOfRange`] at `compute_slices` for more than
    /// seven; what the core refuses at `name`, `compute_slices` or
    /// `memory_mib`.
    fn try_from(profile: v1::MigProfile) -> ConvertResult<Self> {
        let slices = narrow::<u8>(
            profile.compute_slices,
            u32::from(MAX_MIG_COMPUTE_SLICES),
            "compute_slices",
        )?;
        Self::new(profile.name, slices, profile.memory_mib).map_err(|source| {
            model_error(
                source,
                "",
                &[
                    ("MigProfile", "name"),
                    ("compute_slices", "compute_slices"),
                    ("memory_mib", "memory_mib"),
                ],
            )
        })
    }
}

// ---------------------------------------------------------------------
// The topology, as the server returns it
// ---------------------------------------------------------------------

unit_enum!(SwitchRole {
    Leaf => Leaf,
    Spine => Spine,
    Core => Core,
    NvSwitch => Nvswitch,
});

unit_enum!(LinkKind {
    Nvlink => Nvlink,
    Infiniband => Infiniband,
    Ethernet => Ethernet,
    Pcie => Pcie,
});

impl From<Endpoint> for v1::Endpoint {
    fn from(endpoint: Endpoint) -> Self {
        use v1::endpoint::Kind;
        Self {
            kind: Some(match endpoint {
                Endpoint::Gpu(id) => Kind::GpuId(id.get()),
                Endpoint::Nic(id) => Kind::NicId(id.get()),
                Endpoint::Switch(id) => Kind::SwitchId(id.get()),
            }),
        }
    }
}

impl From<&Endpoint> for v1::Endpoint {
    fn from(endpoint: &Endpoint) -> Self {
        Self::from(*endpoint)
    }
}

impl TryFrom<v1::Endpoint> for Endpoint {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if no end is set.
    fn try_from(endpoint: v1::Endpoint) -> ConvertResult<Self> {
        use v1::endpoint::Kind;
        Ok(match req(endpoint.kind, "kind")? {
            Kind::GpuId(id) => Self::Gpu(GpuId::new(id)),
            Kind::NicId(id) => Self::Nic(NicId::new(id)),
            Kind::SwitchId(id) => Self::Switch(SwitchId::new(id)),
        })
    }
}

impl From<&Domain> for v1::Domain {
    fn from(domain: &Domain) -> Self {
        Self {
            id: domain.id().get(),
            level: v1::TopologyLevel::from(domain.level()).into(),
            parent_id: domain.parent().map(DomainId::get),
            name: domain.name().to_owned(),
            labels: labels_to_proto(domain.labels()),
        }
    }
}

impl TryFrom<v1::Domain> for Domain {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `level` for a level that is unknown or unspecified, at
    /// `labels[i]` for labels out of order or repeated, and at
    /// `parent_id` for a site with a parent, another domain without one,
    /// or a domain that is its own parent.
    fn try_from(domain: v1::Domain) -> ConvertResult<Self> {
        let level = core_enum::<v1::TopologyLevel, _>(domain.level, "level")?;
        let labels = labels_from_proto(domain.labels, "labels")?;
        Self::new(
            DomainId::new(domain.id),
            level,
            domain.parent_id.map(DomainId::new),
            domain.name,
            labels,
        )
        .map_err(|source| model_error(source, "parent_id", &[]))
    }
}

impl From<&Gpu> for v1::Gpu {
    fn from(gpu: &Gpu) -> Self {
        Self {
            id: gpu.id.get(),
            node_id: gpu.node.get(),
            spec: Some((&gpu.spec).into()),
            nvlink_domain_id: gpu.nvlink_domain.get(),
            pcie_switch_id: gpu.pcie_switch.get(),
            numa_node: u32::from(gpu.numa_node),
        }
    }
}

impl TryFrom<v1::Gpu> for Gpu {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `spec` for hardware that is missing or does not convert, and
    /// [`ConvertError::OutOfRange`] at `numa_node` above 255.
    fn try_from(gpu: v1::Gpu) -> ConvertResult<Self> {
        Ok(Self {
            id: GpuId::new(gpu.id),
            node: NodeId::new(gpu.node_id),
            spec: GpuSpec::try_from(req(gpu.spec, "spec")?).at("spec")?,
            nvlink_domain: DomainId::new(gpu.nvlink_domain_id),
            pcie_switch: DomainId::new(gpu.pcie_switch_id),
            numa_node: narrow(gpu.numa_node, MAX_NUMA_NODE, "numa_node")?,
        })
    }
}

impl From<&Nic> for v1::Nic {
    fn from(nic: &Nic) -> Self {
        Self {
            id: nic.id().get(),
            node_id: nic.node().get(),
            rail_id: u32::from(nic.rail().get()),
            plane_id: nic.plane().get(),
            pcie_switch_id: nic.pcie_switch().get(),
            numa_node: u32::from(nic.numa_node()),
            bandwidth_mbps: nic.bandwidth_mbps(),
        }
    }
}

impl TryFrom<v1::Nic> for Nic {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::OutOfRange`] at `rail_id` above 65535 or
    /// `numa_node` above 255, and at `bandwidth_mbps` for no bandwidth.
    fn try_from(nic: v1::Nic) -> ConvertResult<Self> {
        Self::new(
            NicId::new(nic.id),
            NodeId::new(nic.node_id),
            RailId::new(narrow(nic.rail_id, MAX_RAIL, "rail_id")?),
            PlaneId::new(nic.plane_id),
            DomainId::new(nic.pcie_switch_id),
            narrow(nic.numa_node, MAX_NUMA_NODE, "numa_node")?,
            nic.bandwidth_mbps,
        )
        .map_err(|source| model_error(source, "", &[("bandwidth_mbps", "bandwidth_mbps")]))
    }
}

impl From<&Node> for v1::Node {
    fn from(node: &Node) -> Self {
        Self {
            id: node.id().get(),
            domain_id: node.domain().get(),
            gpu_ids: node.gpus().iter().map(|id| id.get()).collect(),
            nic_ids: node.nics().iter().map(|id| id.get()).collect(),
        }
    }
}

impl TryFrom<v1::Node> for Node {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `gpu_ids[i]` or `nic_ids[i]` for a list out of order or with
    /// an ID twice.
    fn try_from(node: v1::Node) -> ConvertResult<Self> {
        sorted_unique(&node.gpu_ids, |id| *id, "gpu_ids")?;
        sorted_unique(&node.nic_ids, |id| *id, "nic_ids")?;
        Self::new(
            NodeId::new(node.id),
            DomainId::new(node.domain_id),
            node.gpu_ids.into_iter().map(GpuId::new).collect(),
            node.nic_ids.into_iter().map(NicId::new).collect(),
        )
        .map_err(|source| model_error(source, "", &[("GpuId", "gpu_ids"), ("NicId", "nic_ids")]))
    }
}

impl From<&Switch> for v1::Switch {
    fn from(switch: &Switch) -> Self {
        Self {
            id: switch.id.get(),
            role: v1::SwitchRole::from(switch.role).into(),
            plane_id: switch.plane.map(PlaneId::get),
            domain_id: switch.domain.get(),
        }
    }
}

impl TryFrom<v1::Switch> for Switch {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `role` for a role that is unknown or unspecified.
    fn try_from(switch: v1::Switch) -> ConvertResult<Self> {
        Ok(Self {
            id: SwitchId::new(switch.id),
            role: core_enum::<v1::SwitchRole, _>(switch.role, "role")?,
            plane: switch.plane_id.map(PlaneId::new),
            domain: DomainId::new(switch.domain_id),
        })
    }
}

impl From<&Link> for v1::Link {
    fn from(link: &Link) -> Self {
        Self {
            id: link.id().get(),
            a: Some(link.a().into()),
            b: Some(link.b().into()),
            kind: v1::LinkKind::from(link.kind()).into(),
            bandwidth_mbps: link.bandwidth_mbps(),
            oversubscription_bp: link.oversubscription_bp(),
        }
    }
}

impl TryFrom<v1::Link> for Link {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `a` or `b` for an end that is missing or not set, at `kind`
    /// for a kind that is unknown or unspecified, at `b` for a link from
    /// an end to itself, and at `bandwidth_mbps` or
    /// `oversubscription_bp` for what the core refuses of them.
    fn try_from(link: v1::Link) -> ConvertResult<Self> {
        let a = Endpoint::try_from(req(link.a, "a")?).at("a")?;
        let b = Endpoint::try_from(req(link.b, "b")?).at("b")?;
        let kind = core_enum::<v1::LinkKind, _>(link.kind, "kind")?;
        Self::new(
            LinkId::new(link.id),
            a,
            b,
            kind,
            link.bandwidth_mbps,
            link.oversubscription_bp,
        )
        .map_err(|source| {
            model_error(
                source,
                "b",
                &[
                    ("bandwidth_mbps", "bandwidth_mbps"),
                    ("oversubscription_bp", "oversubscription_bp"),
                ],
            )
        })
    }
}

/// A topology at a glance: how much of everything it has, its domains
/// level by level and its GPUs model by model.
#[must_use]
pub fn topology_summary(topology: &Topology) -> v1::TopologySummary {
    let levels = TopologyLevel::ALL
        .into_iter()
        .map(|level| (level, topology.domains_at(level).len()))
        .filter(|(_, domains)| *domains > 0)
        .map(|(level, domains)| v1::LevelCount {
            level: v1::TopologyLevel::from(level).into(),
            count: count(domains),
        })
        .collect();
    // By model, in the order models sort.
    let mut models: BTreeMap<&GpuModel, usize> = BTreeMap::new();
    for gpu in topology.gpus() {
        *models.entry(gpu.spec.model()).or_default() += 1;
    }
    v1::TopologySummary {
        domain_count: count(topology.domain_count()),
        node_count: count(topology.node_count()),
        gpu_count: count(topology.gpu_count()),
        nic_count: count(topology.nic_count()),
        switch_count: count(topology.switch_count()),
        link_count: count(topology.link_count()),
        levels,
        gpu_models: models
            .into_iter()
            .map(|(model, gpus)| v1::GpuModelCount {
                model: Some(model.into()),
                count: count(gpus),
            })
            .collect(),
    }
}

/// The domain `id` of `topology` as the API shows it; `None` if the
/// topology has no such domain.
#[must_use]
pub fn domain_view(topology: &Topology, id: DomainId) -> Option<v1::Domain> {
    topology.domain(id).map(v1::Domain::from)
}

// ---------------------------------------------------------------------
// Topology specs
// ---------------------------------------------------------------------

impl From<&FabricParams> for v1::FabricParams {
    fn from(fabric: &FabricParams) -> Self {
        Self {
            nic_bandwidth_mbps: Some(fabric.nic_bandwidth_mbps),
            link_bandwidth_mbps: Some(fabric.link_bandwidth_mbps),
            oversubscription_bp: Some(fabric.oversubscription_bp),
            link_kind: Some(v1::LinkKind::from(fabric.link_kind).into()),
        }
    }
}

impl TryFrom<v1::FabricParams> for FabricParams {
    type Error = ConvertError;

    /// A field left out takes the core's default.
    ///
    /// # Errors
    ///
    /// At `link_kind` for a kind that is unknown, or present and
    /// unspecified.
    fn try_from(fabric: v1::FabricParams) -> ConvertResult<Self> {
        let default = Self::default();
        Ok(Self {
            nic_bandwidth_mbps: fabric
                .nic_bandwidth_mbps
                .unwrap_or(default.nic_bandwidth_mbps),
            link_bandwidth_mbps: fabric
                .link_bandwidth_mbps
                .unwrap_or(default.link_bandwidth_mbps),
            oversubscription_bp: fabric
                .oversubscription_bp
                .unwrap_or(default.oversubscription_bp),
            link_kind: opt_core_enum::<v1::LinkKind, _>(fabric.link_kind, "link_kind")?
                .unwrap_or(default.link_kind),
        })
    }
}

/// The GPU of a generator's parameters: as given, or the default.
fn gpu_or(gpu: Option<v1::GpuSpec>, default: GpuSpec) -> ConvertResult<GpuSpec> {
    gpu.map_or(Ok(default), |gpu| GpuSpec::try_from(gpu).at("gpu"))
}

/// The fabric of a generator's parameters: as given, or the default.
fn fabric_or(
    fabric: Option<v1::FabricParams>,
    default: FabricParams,
) -> ConvertResult<FabricParams> {
    fabric.map_or(Ok(default), |fabric| {
        FabricParams::try_from(fabric).at("fabric")
    })
}

impl From<&FatTreeParams> for v1::FatTreeParams {
    fn from(params: &FatTreeParams) -> Self {
        Self {
            k: Some(params.k),
            gpus_per_node: Some(params.gpus_per_node),
            gpu: Some((&params.gpu).into()),
            fabric: Some((&params.fabric).into()),
        }
    }
}

impl TryFrom<v1::FatTreeParams> for FatTreeParams {
    type Error = ConvertError;

    /// A field left out takes the core's default.
    ///
    /// # Errors
    ///
    /// At `gpu` or `fabric` for one that is present and does not
    /// convert.
    fn try_from(params: v1::FatTreeParams) -> ConvertResult<Self> {
        let default = Self::default();
        Ok(Self {
            k: params.k.unwrap_or(default.k),
            gpus_per_node: params.gpus_per_node.unwrap_or(default.gpus_per_node),
            gpu: gpu_or(params.gpu, default.gpu)?,
            fabric: fabric_or(params.fabric, default.fabric)?,
        })
    }
}

impl From<&HgxSuperpodParams> for v1::HgxSuperpodParams {
    fn from(params: &HgxSuperpodParams) -> Self {
        Self {
            num_sus: Some(params.num_sus),
            nodes_per_su: Some(params.nodes_per_su),
            gpus_per_node: Some(params.gpus_per_node),
            pcie_switches_per_node: Some(params.pcie_switches_per_node),
            spines_per_rail: Some(params.spines_per_rail),
            gpu: Some((&params.gpu).into()),
            fabric: Some((&params.fabric).into()),
        }
    }
}

impl TryFrom<v1::HgxSuperpodParams> for HgxSuperpodParams {
    type Error = ConvertError;

    /// A field left out takes the core's default.
    ///
    /// # Errors
    ///
    /// At `gpu` or `fabric` for one that is present and does not
    /// convert.
    fn try_from(params: v1::HgxSuperpodParams) -> ConvertResult<Self> {
        let default = Self::default();
        Ok(Self {
            num_sus: params.num_sus.unwrap_or(default.num_sus),
            nodes_per_su: params.nodes_per_su.unwrap_or(default.nodes_per_su),
            gpus_per_node: params.gpus_per_node.unwrap_or(default.gpus_per_node),
            pcie_switches_per_node: params
                .pcie_switches_per_node
                .unwrap_or(default.pcie_switches_per_node),
            spines_per_rail: params.spines_per_rail.unwrap_or(default.spines_per_rail),
            gpu: gpu_or(params.gpu, default.gpu)?,
            fabric: fabric_or(params.fabric, default.fabric)?,
        })
    }
}

impl From<&Nvl72SuParams> for v1::Nvl72SuParams {
    fn from(params: &Nvl72SuParams) -> Self {
        Self {
            num_sus: Some(params.num_sus),
            racks_per_su: Some(params.racks_per_su),
            trays_per_rack: Some(params.trays_per_rack),
            gpus_per_tray: Some(params.gpus_per_tray),
            leaves_per_rail: Some(params.leaves_per_rail),
            spines_per_rail: Some(params.spines_per_rail),
            cores_per_rail: Some(params.cores_per_rail),
            gpu: Some((&params.gpu).into()),
            fabric: Some((&params.fabric).into()),
        }
    }
}

impl TryFrom<v1::Nvl72SuParams> for Nvl72SuParams {
    type Error = ConvertError;

    /// A field left out takes the core's default.
    ///
    /// # Errors
    ///
    /// At `gpu` or `fabric` for one that is present and does not
    /// convert.
    fn try_from(params: v1::Nvl72SuParams) -> ConvertResult<Self> {
        let default = Self::default();
        Ok(Self {
            num_sus: params.num_sus.unwrap_or(default.num_sus),
            racks_per_su: params.racks_per_su.unwrap_or(default.racks_per_su),
            trays_per_rack: params.trays_per_rack.unwrap_or(default.trays_per_rack),
            gpus_per_tray: params.gpus_per_tray.unwrap_or(default.gpus_per_tray),
            leaves_per_rail: params.leaves_per_rail.unwrap_or(default.leaves_per_rail),
            spines_per_rail: params.spines_per_rail.unwrap_or(default.spines_per_rail),
            cores_per_rail: params.cores_per_rail.unwrap_or(default.cores_per_rail),
            gpu: gpu_or(params.gpu, default.gpu)?,
            fabric: fabric_or(params.fabric, default.fabric)?,
        })
    }
}

impl From<&DualPlaneParams> for v1::DualPlaneParams {
    fn from(params: &DualPlaneParams) -> Self {
        Self {
            segments: Some(params.segments),
            nodes_per_segment: Some(params.nodes_per_segment),
            gpus_per_node: Some(params.gpus_per_node),
            aggs_per_plane: Some(params.aggs_per_plane),
            gpu: Some((&params.gpu).into()),
            fabric: Some((&params.fabric).into()),
        }
    }
}

impl TryFrom<v1::DualPlaneParams> for DualPlaneParams {
    type Error = ConvertError;

    /// A field left out takes the core's default.
    ///
    /// # Errors
    ///
    /// At `gpu` or `fabric` for one that is present and does not
    /// convert.
    fn try_from(params: v1::DualPlaneParams) -> ConvertResult<Self> {
        let default = Self::default();
        Ok(Self {
            segments: params.segments.unwrap_or(default.segments),
            nodes_per_segment: params
                .nodes_per_segment
                .unwrap_or(default.nodes_per_segment),
            gpus_per_node: params.gpus_per_node.unwrap_or(default.gpus_per_node),
            aggs_per_plane: params.aggs_per_plane.unwrap_or(default.aggs_per_plane),
            gpu: gpu_or(params.gpu, default.gpu)?,
            fabric: fabric_or(params.fabric, default.fabric)?,
        })
    }
}

impl From<&GeneratorSpec> for v1::GeneratorSpec {
    fn from(spec: &GeneratorSpec) -> Self {
        use v1::generator_spec::Kind;
        Self {
            kind: Some(match spec {
                GeneratorSpec::FatTree(params) => Kind::FatTree(params.into()),
                GeneratorSpec::HgxSuperpod(params) => Kind::HgxSuperpod(params.into()),
                GeneratorSpec::Nvl72Su(params) => Kind::Nvl72Su(params.into()),
                GeneratorSpec::DualPlane(params) => Kind::DualPlane(params.into()),
            }),
        }
    }
}

impl TryFrom<v1::GeneratorSpec> for GeneratorSpec {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if no generator is set, and
    /// the errors of its parameters under the generator's name.
    fn try_from(spec: v1::GeneratorSpec) -> ConvertResult<Self> {
        use v1::generator_spec::Kind;
        match req(spec.kind, "kind")? {
            Kind::FatTree(params) => FatTreeParams::try_from(params)
                .map(Self::FatTree)
                .at("fat_tree"),
            Kind::HgxSuperpod(params) => HgxSuperpodParams::try_from(params)
                .map(Self::HgxSuperpod)
                .at("hgx_superpod"),
            Kind::Nvl72Su(params) => Nvl72SuParams::try_from(params)
                .map(Self::Nvl72Su)
                .at("nvl72_su"),
            Kind::DualPlane(params) => DualPlaneParams::try_from(params)
                .map(Self::DualPlane)
                .at("dual_plane"),
        }
    }
}

impl From<&DomainSpec> for v1::DomainSpec {
    fn from(domain: &DomainSpec) -> Self {
        Self {
            name: domain.name.clone(),
            level: v1::TopologyLevel::from(domain.level).into(),
            parent: domain.parent.clone(),
            labels: labels_to_proto(&domain.labels),
        }
    }
}

impl TryFrom<v1::DomainSpec> for DomainSpec {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `level` for a level that is unknown or unspecified, and at
    /// `labels[i]` for labels out of order or repeated.
    fn try_from(domain: v1::DomainSpec) -> ConvertResult<Self> {
        Ok(Self {
            level: core_enum::<v1::TopologyLevel, _>(domain.level, "level")?,
            labels: labels_from_proto(domain.labels, "labels")?,
            name: domain.name,
            parent: domain.parent,
        })
    }
}

impl From<&NodeSpec> for v1::NodeSpec {
    fn from(node: &NodeSpec) -> Self {
        Self {
            name: node.name.clone(),
            domain: node.domain.clone(),
        }
    }
}

impl TryFrom<v1::NodeSpec> for NodeSpec {
    type Error = ConvertError;

    /// Never fails: a node's spec is two names, checked when the
    /// cluster is built.
    fn try_from(node: v1::NodeSpec) -> ConvertResult<Self> {
        Ok(Self {
            name: node.name,
            domain: node.domain,
        })
    }
}

impl From<&GpuSpecEntry> for v1::GpuSpecEntry {
    fn from(gpu: &GpuSpecEntry) -> Self {
        Self {
            name: gpu.name.clone(),
            node: gpu.node.clone(),
            spec: Some((&gpu.spec).into()),
            nvlink_domain: gpu.nvlink_domain.clone(),
            pcie_switch: gpu.pcie_switch.clone(),
            numa_node: u32::from(gpu.numa_node),
        }
    }
}

impl TryFrom<v1::GpuSpecEntry> for GpuSpecEntry {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `spec` for hardware that is missing or does not convert, and
    /// [`ConvertError::OutOfRange`] at `numa_node` above 255.
    fn try_from(gpu: v1::GpuSpecEntry) -> ConvertResult<Self> {
        Ok(Self {
            spec: GpuSpec::try_from(req(gpu.spec, "spec")?).at("spec")?,
            numa_node: narrow(gpu.numa_node, MAX_NUMA_NODE, "numa_node")?,
            name: gpu.name,
            node: gpu.node,
            nvlink_domain: gpu.nvlink_domain,
            pcie_switch: gpu.pcie_switch,
        })
    }
}

impl From<&NicSpec> for v1::NicSpec {
    fn from(nic: &NicSpec) -> Self {
        Self {
            name: nic.name.clone(),
            node: nic.node.clone(),
            rail: u32::from(nic.rail),
            plane: nic.plane,
            pcie_switch: nic.pcie_switch.clone(),
            numa_node: u32::from(nic.numa_node),
            bandwidth_mbps: nic.bandwidth_mbps,
        }
    }
}

impl TryFrom<v1::NicSpec> for NicSpec {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::OutOfRange`] at `rail` above 65535 or `numa_node`
    /// above 255.
    fn try_from(nic: v1::NicSpec) -> ConvertResult<Self> {
        Ok(Self {
            rail: narrow(nic.rail, MAX_RAIL, "rail")?,
            numa_node: narrow(nic.numa_node, MAX_NUMA_NODE, "numa_node")?,
            name: nic.name,
            node: nic.node,
            plane: nic.plane,
            pcie_switch: nic.pcie_switch,
            bandwidth_mbps: nic.bandwidth_mbps,
        })
    }
}

impl From<&SwitchSpec> for v1::SwitchSpec {
    fn from(switch: &SwitchSpec) -> Self {
        Self {
            name: switch.name.clone(),
            role: v1::SwitchRole::from(switch.role).into(),
            plane: switch.plane,
            domain: switch.domain.clone(),
        }
    }
}

impl TryFrom<v1::SwitchSpec> for SwitchSpec {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `role` for a role that is unknown or unspecified.
    fn try_from(switch: v1::SwitchSpec) -> ConvertResult<Self> {
        Ok(Self {
            role: core_enum::<v1::SwitchRole, _>(switch.role, "role")?,
            name: switch.name,
            plane: switch.plane,
            domain: switch.domain,
        })
    }
}

impl From<&LinkSpec> for v1::LinkSpec {
    fn from(link: &LinkSpec) -> Self {
        Self {
            a: link.a.clone(),
            b: link.b.clone(),
            kind: v1::LinkKind::from(link.kind).into(),
            bandwidth_mbps: link.bandwidth_mbps,
            oversubscription_bp: Some(link.oversubscription_bp),
        }
    }
}

impl TryFrom<v1::LinkSpec> for LinkSpec {
    type Error = ConvertError;

    /// An oversubscription left out is 1:1, the core's default.
    ///
    /// # Errors
    ///
    /// At `kind` for a kind that is unknown or unspecified.
    fn try_from(link: v1::LinkSpec) -> ConvertResult<Self> {
        Ok(Self {
            kind: core_enum::<v1::LinkKind, _>(link.kind, "kind")?,
            a: link.a,
            b: link.b,
            bandwidth_mbps: link.bandwidth_mbps,
            oversubscription_bp: link.oversubscription_bp.unwrap_or(NO_OVERSUBSCRIPTION_BP),
        })
    }
}

impl From<&TopologySpec> for v1::TopologySpec {
    fn from(spec: &TopologySpec) -> Self {
        use v1::topology_spec::Kind;
        Self {
            kind: Some(match spec {
                TopologySpec::Generated { generator } => Kind::Generated(generator.into()),
                TopologySpec::Explicit {
                    domains,
                    nodes,
                    gpus,
                    nics,
                    switches,
                    links,
                } => Kind::Explicit(v1::ExplicitTopology {
                    domains: domains.iter().map(Into::into).collect(),
                    nodes: nodes.iter().map(Into::into).collect(),
                    gpus: gpus.iter().map(Into::into).collect(),
                    nics: nics.iter().map(Into::into).collect(),
                    switches: switches.iter().map(Into::into).collect(),
                    links: links.iter().map(Into::into).collect(),
                }),
            }),
        }
    }
}

impl TryFrom<v1::TopologySpec> for TopologySpec {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if no form is set; the errors
    /// of a generator under `generated`, and those of the elements of an
    /// explicit topology under `explicit`, each at its index:
    /// `explicit.gpus[3].spec.memory_mib`.
    fn try_from(spec: v1::TopologySpec) -> ConvertResult<Self> {
        use v1::topology_spec::Kind;
        match req(spec.kind, "kind")? {
            Kind::Generated(generator) => GeneratorSpec::try_from(generator)
                .map(|generator| Self::Generated { generator })
                .at("generated"),
            Kind::Explicit(explicit) => (|| {
                Ok(Self::Explicit {
                    domains: list(explicit.domains, "domains", DomainSpec::try_from)?,
                    nodes: list(explicit.nodes, "nodes", NodeSpec::try_from)?,
                    gpus: list(explicit.gpus, "gpus", GpuSpecEntry::try_from)?,
                    nics: list(explicit.nics, "nics", NicSpec::try_from)?,
                    switches: list(explicit.switches, "switches", SwitchSpec::try_from)?,
                    links: list(explicit.links, "links", LinkSpec::try_from)?,
                })
            })()
            .at("explicit"),
        }
    }
}

// ---------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------

unit_enum!(HealthState {
    Healthy => Healthy,
    Suspect => Suspect,
    Degraded => Degraded,
    Quarantined => Quarantined,
    InRepair => InRepair,
    BurnIn => BurnIn,
});

unit_enum!(Placeability {
    Placeable => Placeable,
    Avoid => Avoid,
    Excluded => Excluded,
});

impl From<ComponentRef> for v1::ComponentRef {
    fn from(component: ComponentRef) -> Self {
        use v1::component_ref::Kind;
        Self {
            kind: Some(match component {
                ComponentRef::Gpu(id) => Kind::GpuId(id.get()),
                ComponentRef::Nic(id) => Kind::NicId(id.get()),
                ComponentRef::Node(id) => Kind::NodeId(id.get()),
                ComponentRef::Link(id) => Kind::LinkId(id.get()),
                ComponentRef::Switch(id) => Kind::SwitchId(id.get()),
                ComponentRef::Plane(id) => Kind::PlaneId(id.get()),
                ComponentRef::Domain(id) => Kind::DomainId(id.get()),
            }),
        }
    }
}

impl From<&ComponentRef> for v1::ComponentRef {
    fn from(component: &ComponentRef) -> Self {
        Self::from(*component)
    }
}

impl TryFrom<v1::ComponentRef> for ComponentRef {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if no component is set.
    fn try_from(component: v1::ComponentRef) -> ConvertResult<Self> {
        use v1::component_ref::Kind;
        Ok(match req(component.kind, "kind")? {
            Kind::GpuId(id) => Self::Gpu(GpuId::new(id)),
            Kind::NicId(id) => Self::Nic(NicId::new(id)),
            Kind::NodeId(id) => Self::Node(NodeId::new(id)),
            Kind::LinkId(id) => Self::Link(LinkId::new(id)),
            Kind::SwitchId(id) => Self::Switch(SwitchId::new(id)),
            Kind::PlaneId(id) => Self::Plane(PlaneId::new(id)),
            Kind::DomainId(id) => Self::Domain(DomainId::new(id)),
        })
    }
}

impl From<&HealthRecord> for v1::HealthRecord {
    fn from(record: &HealthRecord) -> Self {
        Self {
            component: Some(record.component().into()),
            state: v1::HealthState::from(record.state()).into(),
            risk: u32::from(record.risk().get()),
            reasons: record.reasons().to_vec(),
            since_ms: record.since().as_millis(),
        }
    }
}

impl TryFrom<v1::HealthRecord> for HealthRecord {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `component` for one that is missing or not set, at `state` for
    /// a state that is unknown or unspecified,
    /// [`ConvertError::OutOfRange`] at `risk` above 1000, and at
    /// `reasons[i]` for reasons out of order or repeated.
    fn try_from(record: v1::HealthRecord) -> ConvertResult<Self> {
        let component =
            ComponentRef::try_from(req(record.component, "component")?).at("component")?;
        let state = core_enum::<v1::HealthState, _>(record.state, "state")?;
        let risk = narrow::<u16>(record.risk, u32::from(RiskScore::MAX.get()), "risk")?;
        let risk = RiskScore::new(risk).map_err(|source| ConvertError::model("risk", source))?;
        sorted_unique(&record.reasons, |reason| reason.as_str(), "reasons")?;
        Ok(Self::new(
            component,
            state,
            risk,
            record.reasons,
            Timestamp::from_millis(record.since_ms),
        ))
    }
}
