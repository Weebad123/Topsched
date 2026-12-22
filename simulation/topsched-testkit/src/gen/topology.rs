//! Clusters, the work already on them, and noise in their health.
//!
//! | Function | Generates |
//! | --- | --- |
//! | [`random_spec`] | The specification of a cluster of a [`Family`] whose GPU count is within [`ScaleBounds`]. |
//! | [`to_explicit`] | A built cluster written out element by element, as an explicit specification. |
//! | [`irregular`] | A cluster with a share of its switch-to-switch links taken out, as fabrics are after cables fail. |
//! | [`occupancy`] | The background jobs that hold a share of a cluster's GPUs, in one of four [`OccupancyPattern`]s. |
//! | [`health_noise`] | Health records for a share of a cluster's GPUs, NICs and links. |
//! | [`allocation_of`] | One allocation on given GPUs, as every generator here builds them. |
//!
//! Every function takes the [`Rng`] to draw from; the
//! [`GenConfig`](super::GenConfig) of a scenario hands out the
//! streams.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use topsched_model::allocation::{Allocation, AllocationState, PartitionClaim, RankAssignment};
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, Epoch, GpuId, LinkId, NicId, Timestamp, WorkloadId,
};
use topsched_model::topology::{Endpoint, SwitchRole, TopologyLevel, NO_OVERSUBSCRIPTION_BP};
use topsched_topology::generators::{
    DualPlaneParams, FabricParams, FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};
use topsched_topology::loader::from_spec;
use topsched_topology::spec::{DomainSpec, GpuSpecEntry, LinkSpec, NicSpec, NodeSpec, SwitchSpec};
use topsched_topology::{Topology, TopologySpec};

use super::LogUniform;
use crate::seed::Rng;
use crate::{Result, TestkitError};

/// One hundred percent, in basis points.
const FULL_BP: u64 = 10_000;

/// How often [`irregular`] tries before it gives up.
const IRREGULAR_ATTEMPTS: u32 = 10;

// ---------------------------------------------------------------------
// Specifications
// ---------------------------------------------------------------------

/// The kinds of cluster [`random_spec`] makes: one of the core's four
/// generators each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Family {
    /// A k-ary fat tree of single-node NVLink domains.
    FatTree,
    /// Scalable units of 8-GPU HGX nodes on a rail-optimised fabric.
    Hgx,
    /// Scalable units of NVL72 racks, a rack to an NVLink domain.
    Nvl72,
    /// Segments of nodes on two independent fabric planes.
    DualPlane,
}

impl Family {
    /// Every family.
    pub const ALL: [Self; 4] = [Self::FatTree, Self::Hgx, Self::Nvl72, Self::DualPlane];
}

/// How many GPUs a cluster may have: from `min_gpus` to `max_gpus`,
/// both included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScaleBounds {
    /// The fewest.
    pub min_gpus: u64,
    /// The most.
    pub max_gpus: u64,
}

impl ScaleBounds {
    /// From `min_gpus` to `max_gpus` GPUs.
    #[must_use]
    pub const fn new(min_gpus: u64, max_gpus: u64) -> Self {
        Self { min_gpus, max_gpus }
    }

    /// Whether a cluster of `gpus` GPUs is within the bounds.
    #[must_use]
    pub fn contains(&self, gpus: u64) -> bool {
        (self.min_gpus..=self.max_gpus).contains(&gpus)
    }
}

/// A legal combination of a family's sizes, before the rest of its
/// parameters are drawn.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    gpus: u64,
    /// The family's own counts, in the order [`spec_of`] reads them.
    counts: [u32; 4],
}

/// Every legal combination of `family`'s sizes, as far as the
/// generators go here:
///
/// | Family | GPUs | Ranges |
/// | --- | --- | --- |
/// | FatTree | k³/4 × GPUs per node | k even from 2 to 48; 1, 2, 4 or 8 GPUs a node |
/// | Hgx | units × nodes × 8 | 1 to 256 units of 1 to 32 nodes |
/// | Nvl72 | units × racks × trays × GPUs per tray | 1 to 16 units of 1 to 8 racks of 1 to 18 trays of 2 or 4 GPUs |
/// | DualPlane | segments × nodes × GPUs per node | 1 to 32 segments of 1 to 32 nodes of 4 or 8 GPUs |
fn sizes(family: Family) -> Vec<Sizes> {
    let mut all = Vec::new();
    let mut push = |gpus: u64, counts: [u32; 4]| all.push(Sizes { gpus, counts });
    match family {
        Family::FatTree => {
            for k in (2..=48_u32).step_by(2) {
                for gpn in [1, 2, 4, 8] {
                    let nodes = u64::from(k).pow(3) / 4;
                    push(nodes * u64::from(gpn), [k, gpn, 0, 0]);
                }
            }
        }
        Family::Hgx => {
            for sus in 1..=256_u32 {
                for nodes in 1..=32_u32 {
                    push(u64::from(sus * nodes * 8), [sus, nodes, 0, 0]);
                }
            }
        }
        Family::Nvl72 => {
            for sus in 1..=16_u32 {
                for racks in 1..=8_u32 {
                    for trays in 1..=18_u32 {
                        for per_tray in [2, 4] {
                            let gpus = u64::from(sus * racks * trays * per_tray);
                            push(gpus, [sus, racks, trays, per_tray]);
                        }
                    }
                }
            }
        }
        Family::DualPlane => {
            for segments in 1..=32_u32 {
                for nodes in 1..=32_u32 {
                    for per_node in [4, 8] {
                        let gpus = u64::from(segments * nodes * per_node);
                        push(gpus, [segments, nodes, per_node, 0]);
                    }
                }
            }
        }
    }
    all
}

/// The fabric of a drawn cluster: the default line rates, without
/// oversubscription or at 1.5:1 or 2:1.
fn fabric(rng: &mut Rng) -> FabricParams {
    let oversubscription = [NO_OVERSUBSCRIPTION_BP, 15_000, 20_000];
    FabricParams {
        oversubscription_bp: *rng
            .pick(&oversubscription)
            .unwrap_or(&NO_OVERSUBSCRIPTION_BP),
        ..FabricParams::default()
    }
}

/// The specification of `family` with the sizes `chosen`, and the rest
/// of its parameters drawn.
fn spec_of(family: Family, chosen: Sizes, rng: &mut Rng) -> GeneratorSpec {
    let [a, b, c, d] = chosen.counts;
    match family {
        Family::FatTree => GeneratorSpec::FatTree(FatTreeParams {
            k: a,
            gpus_per_node: b,
            fabric: fabric(rng),
            ..FatTreeParams::default()
        }),
        Family::Hgx => GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
            num_sus: a,
            nodes_per_su: b,
            pcie_switches_per_node: *rng.pick(&[1, 2, 4, 8]).unwrap_or(&4),
            spines_per_rail: rng.range_inclusive_u32(1, 4),
            fabric: fabric(rng),
            ..HgxSuperpodParams::default()
        }),
        Family::Nvl72 => GeneratorSpec::Nvl72Su(Nvl72SuParams {
            num_sus: a,
            racks_per_su: b,
            trays_per_rack: c,
            gpus_per_tray: d,
            // A leaf for every rack.
            leaves_per_rail: b,
            spines_per_rail: rng.range_inclusive_u32(1, 4),
            cores_per_rail: rng.range_inclusive_u32(1, 2),
            fabric: fabric(rng),
            ..Nvl72SuParams::default()
        }),
        Family::DualPlane => GeneratorSpec::DualPlane(DualPlaneParams {
            segments: a,
            nodes_per_segment: b,
            gpus_per_node: c,
            aggs_per_plane: rng.range_inclusive_u32(1, 4),
            fabric: fabric(rng),
            ..DualPlaneParams::default()
        }),
    }
}

/// The specification of a cluster of `family` with a GPU count within
/// `scale`.
///
/// A size is drawn log-uniformly from the bounds, so that small and
/// large clusters are as likely, and the legal combination of the
/// family's sizes nearest to it is taken; of several equally near,
/// any. The rest of the parameters are drawn within what the family's
/// generator accepts:
///
/// * FatTree: `k` even.
/// * Hgx: 8 GPUs a node; 1, 2, 4 or 8 PCIe switches a node, which
///   divides 8; 1 to 4 spines a rail.
/// * Nvl72: a leaf for every rack (`leaves_per_rail = racks_per_su`);
///   2 or 4 GPUs a tray; 1 to 4 spines and 1 or 2 cores a rail.
/// * DualPlane: 4 or 8 GPUs a node, a multiple of its 4 PCIe
///   switches; 1 to 4 aggregation switches a plane.
///
/// Every family draws a fabric without oversubscription, or at 1.5:1
/// or 2:1.
///
/// # Errors
///
/// [`TestkitError::Unsatisfiable`] if the bounds are the wrong way
/// round, or no legal combination of the family has a GPU count within
/// them.
pub fn random_spec(rng: &mut Rng, family: Family, scale: ScaleBounds) -> Result<TopologySpec> {
    if scale.min_gpus > scale.max_gpus {
        return Err(TestkitError::Unsatisfiable(format!(
            "the bounds {}..={} GPUs are the wrong way round",
            scale.min_gpus, scale.max_gpus
        )));
    }
    let legal: Vec<Sizes> = sizes(family)
        .into_iter()
        .filter(|sizes| scale.contains(sizes.gpus))
        .collect();
    if legal.is_empty() {
        return Err(TestkitError::Unsatisfiable(format!(
            "no {family:?} cluster has {} to {} GPUs",
            scale.min_gpus, scale.max_gpus
        )));
    }
    let target = rng.log_uniform(scale.min_gpus, scale.max_gpus);
    let nearest = legal
        .iter()
        .map(|sizes| sizes.gpus.abs_diff(target))
        .min()
        .unwrap_or(0);
    let ties: Vec<Sizes> = legal
        .into_iter()
        .filter(|sizes| sizes.gpus.abs_diff(target) == nearest)
        .collect();
    let chosen = *rng.pick(&ties).expect("there is a nearest combination");
    Ok(TopologySpec::Generated {
        generator: spec_of(family, chosen, rng),
    })
}

/// `topology` written out element by element: an explicit
/// specification that the loader builds into the same cluster, with
/// the same IDs.
///
/// Domains keep their names, which the generators make paths and
/// therefore unique; nodes, GPUs, NICs and switches are named
/// `node{id}`, `gpu{id}`, `nic{id}` and `sw{id}`.
#[must_use]
pub fn to_explicit(topology: &Topology) -> TopologySpec {
    let domain_name = |id: DomainId| -> String {
        topology
            .domain(id)
            .map_or_else(|| format!("domain{id}"), |domain| domain.name().to_owned())
    };
    let node_name = |id: topsched_model::ids::NodeId| format!("node{id}");
    let endpoint = |end: Endpoint| match end {
        Endpoint::Gpu(id) => format!("gpu:gpu{id}"),
        Endpoint::Nic(id) => format!("nic:nic{id}"),
        Endpoint::Switch(id) => format!("switch:sw{id}"),
    };
    TopologySpec::Explicit {
        domains: topology
            .domains()
            .map(|domain| DomainSpec {
                name: domain.name().to_owned(),
                level: domain.level(),
                parent: domain.parent().map(domain_name),
                labels: domain.labels().clone(),
            })
            .collect(),
        nodes: topology
            .nodes()
            .map(|node| NodeSpec {
                name: node_name(node.id()),
                domain: domain_name(node.domain()),
            })
            .collect(),
        gpus: topology
            .gpus()
            .map(|gpu| GpuSpecEntry {
                name: Some(format!("gpu{}", gpu.id)),
                node: node_name(gpu.node),
                spec: gpu.spec.clone(),
                nvlink_domain: domain_name(gpu.nvlink_domain),
                pcie_switch: domain_name(gpu.pcie_switch),
                numa_node: gpu.numa_node,
            })
            .collect(),
        nics: topology
            .nics()
            .map(|nic| NicSpec {
                name: format!("nic{}", nic.id()),
                node: node_name(nic.node()),
                rail: nic.rail().get(),
                plane: nic.plane().get(),
                pcie_switch: domain_name(nic.pcie_switch()),
                numa_node: nic.numa_node(),
                bandwidth_mbps: nic.bandwidth_mbps(),
            })
            .collect(),
        switches: topology
            .switches()
            .map(|switch| SwitchSpec {
                name: format!("sw{}", switch.id),
                role: switch.role,
                plane: switch.plane.map(|plane| plane.get()),
                domain: domain_name(switch.domain),
            })
            .collect(),
        links: topology
            .links()
            .map(|link| LinkSpec {
                a: endpoint(link.a()),
                b: endpoint(link.b()),
                kind: link.kind(),
                bandwidth_mbps: link.bandwidth_mbps(),
                oversubscription_bp: link.oversubscription_bp(),
            })
            .collect(),
    }
}

/// The switch-to-switch links of `topology`, and what may be taken out
/// of them.
struct Fabric {
    /// Per link: its two switches, or `None` for one to a NIC or GPU.
    ends: Vec<Option<(usize, usize)>>,
    /// Per switch: its links to other switches.
    adjacent: Vec<Vec<(usize, usize)>>,
    /// Per switch: how many links it has, of any kind.
    degree: Vec<usize>,
    /// Per switch: its plane, as a group of its own for one without.
    plane: Vec<Option<u32>>,
    leaf: Vec<bool>,
}

impl Fabric {
    fn of(topology: &Topology) -> Self {
        let switches = topology.switch_count();
        let mut fabric = Self {
            ends: Vec::with_capacity(topology.link_count()),
            adjacent: vec![Vec::new(); switches],
            degree: vec![0; switches],
            plane: topology
                .switches()
                .map(|switch| switch.plane.map(|plane| plane.get()))
                .collect(),
            leaf: topology
                .switches()
                .map(|switch| switch.role == SwitchRole::Leaf)
                .collect(),
        };
        for (index, link) in topology.links().enumerate() {
            let switch = |end| match end {
                Endpoint::Switch(id) => Some(id.get() as usize),
                _ => None,
            };
            for end in [link.a(), link.b()] {
                if let Some(s) = switch(end) {
                    fabric.degree[s] += 1;
                }
            }
            let ends = switch(link.a()).zip(switch(link.b()));
            if let Some((a, b)) = ends {
                fabric.adjacent[a].push((b, index));
                fabric.adjacent[b].push((a, index));
            }
            fabric.ends.push(ends);
        }
        fabric
    }

    /// Whether every leaf of `plane` reaches every other over the
    /// switch-to-switch links that are not `dropped`.
    fn plane_connected(&self, plane: Option<u32>, dropped: &[bool]) -> bool {
        let leaves: Vec<usize> = (0..self.leaf.len())
            .filter(|s| self.leaf[*s] && self.plane[*s] == plane)
            .collect();
        let Some(&start) = leaves.first() else {
            return true;
        };
        let mut seen = vec![false; self.leaf.len()];
        let mut queue = VecDeque::from([start]);
        seen[start] = true;
        while let Some(at) = queue.pop_front() {
            for &(next, link) in &self.adjacent[at] {
                if !dropped[link] && !seen[next] {
                    seen[next] = true;
                    queue.push_back(next);
                }
            }
        }
        leaves.iter().all(|leaf| seen[*leaf])
    }

    /// Takes out `count` of the switch-to-switch links, in an order
    /// drawn from `rng`, passing over any whose loss would leave a
    /// switch without a link or a plane in two. `None` if fewer than
    /// `count` can go.
    fn drop(&self, count: usize, rng: &mut Rng) -> Option<Vec<bool>> {
        let mut candidates: Vec<usize> = (0..self.ends.len())
            .filter(|link| self.ends[*link].is_some())
            .collect();
        rng.shuffle(&mut candidates);
        let mut dropped = vec![false; self.ends.len()];
        let mut degree = self.degree.clone();
        let mut taken = 0;
        for link in candidates {
            if taken == count {
                break;
            }
            let (a, b) = self.ends[link]?;
            if degree[a] <= 1 || degree[b] <= 1 {
                continue;
            }
            dropped[link] = true;
            if self.plane_connected(self.plane[a], &dropped)
                && (self.plane[a] == self.plane[b] || self.plane_connected(self.plane[b], &dropped))
            {
                degree[a] -= 1;
                degree[b] -= 1;
                taken += 1;
            } else {
                dropped[link] = false;
            }
        }
        (taken == count).then_some(dropped)
    }
}

/// The cluster `spec` describes, with `drop_bp` of its
/// switch-to-switch links taken out: a fabric after cables have
/// failed, or one that was never cabled in full.
///
/// The cluster is generated, written out with [`to_explicit`], and
/// links are taken out in a random order, each only if, without it,
/// every switch still has a link and every leaf still reaches every
/// other of its plane. No link to a NIC is touched, so no NIC loses
/// its only link. The result is loaded and validated; if the links
/// taken out cannot be that many, or the result does not pass, it is
/// tried again in another order, ten times at most.
///
/// # Errors
///
/// * [`TestkitError::Topology`] or [`TestkitError::Unsatisfiable`] if
///   `spec` is no cluster.
/// * [`TestkitError::Unsatisfiable`] if `drop_bp` is above 10 000, or
///   ten tries found no way to take out that many links: a fabric with
///   no redundancy, such as a single switch per plane, has none to
///   lose.
pub fn irregular(spec: &TopologySpec, rng: &mut Rng, drop_bp: u32) -> Result<TopologySpec> {
    if u64::from(drop_bp) > FULL_BP {
        return Err(TestkitError::Unsatisfiable(format!(
            "{drop_bp} basis points of the links is more than all of them"
        )));
    }
    let topology = from_spec(spec)?;
    let fabric = Fabric::of(&topology);
    let between_switches = fabric.ends.iter().filter(|ends| ends.is_some()).count();
    let count = (between_switches as u64 * u64::from(drop_bp) / FULL_BP) as usize;
    let TopologySpec::Explicit {
        domains,
        nodes,
        gpus,
        nics,
        switches,
        links,
    } = to_explicit(&topology)
    else {
        unreachable!("to_explicit writes an explicit specification");
    };
    let mut last = String::from("no try was made");
    for _ in 0..IRREGULAR_ATTEMPTS {
        let Some(dropped) = fabric.drop(count, rng) else {
            last = format!(
                "fewer than {count} of the {between_switches} switch-to-switch links can go \
                 without cutting a plane in two"
            );
            continue;
        };
        let kept = links
            .iter()
            .zip(&dropped)
            .filter(|(_, dropped)| !**dropped)
            .map(|(link, _)| link.clone())
            .collect();
        let candidate = TopologySpec::Explicit {
            domains: domains.clone(),
            nodes: nodes.clone(),
            gpus: gpus.clone(),
            nics: nics.clone(),
            switches: switches.clone(),
            links: kept,
        };
        match from_spec(&candidate) {
            Ok(_) => return Ok(candidate),
            Err(error) => last = error.to_string(),
        }
    }
    Err(TestkitError::Unsatisfiable(format!(
        "{drop_bp} basis points of the fabric could not be taken out in \
         {IRREGULAR_ATTEMPTS} tries: {last}"
    )))
}

// ---------------------------------------------------------------------
// Occupancy
// ---------------------------------------------------------------------

/// How the background jobs of [`occupancy`] lie on the cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OccupancyPattern {
    /// Jobs of 8 to 64 GPUs, each tensor group in an NVLink domain
    /// drawn at random.
    Uniform,
    /// Jobs of 8 to 64 GPUs packed, first fit, into a few zones of the
    /// cluster: its spine groups, or its leaf domains where it has no
    /// spine groups. The zones fill one after the other, in an order
    /// drawn at random.
    Clustered,
    /// Jobs of 1 to 4 GPUs, each in an NVLink domain that nothing has
    /// touched yet while there is one: few domains stay whole.
    Fragmented,
    /// One GPU in every NVLink domain, and no more, in jobs of up to
    /// eight: no domain is whole, and almost nothing is held.
    Adversarial,
}

impl OccupancyPattern {
    /// Every pattern.
    pub const ALL: [Self; 4] = [
        Self::Uniform,
        Self::Clustered,
        Self::Fragmented,
        Self::Adversarial,
    ];
}

/// A job that occupies part of a cluster before a scenario begins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundJob {
    /// What it holds: a Running allocation.
    pub allocation: Allocation,
    /// When it started.
    pub started_at: Timestamp,
    /// When it is expected to end: after `now`, always.
    pub expected_end: Timestamp,
    /// The size of its tensor groups: every `group` consecutive ranks,
    /// from rank 0, are on one NVLink domain. The largest power of two
    /// up to eight that the job's size and the cluster's NVLink domains
    /// allow, or smaller where no domain had room for a group as large.
    pub group: u32,
}

impl BackgroundJob {
    /// The allocations of `jobs`, in order.
    #[must_use]
    pub fn allocations(jobs: &[Self]) -> Vec<Allocation> {
        jobs.iter().map(|job| job.allocation.clone()).collect()
    }
}

/// How long a background job runs in all: from half an hour to a week.
const BACKGROUND_RUNTIME: LogUniform = LogUniform::new(30 * 60 * 1_000, 7 * 24 * 60 * 60 * 1_000);

/// A Running or other allocation `id` of `workload` on `gpus`, as the
/// generators here build them: rank `i` on the `i`-th GPU, as role
/// `worker`, with the first NIC beside its GPU; the GPUs of each
/// NVLink domain claimed as one partition; attempt 0 of epoch 1.
///
/// # Errors
///
/// [`TestkitError::Unsatisfiable`] if a GPU is not in `topology`, and
/// [`TestkitError::Model`] with what [`Allocation::new`] refuses: no
/// GPUs, or one GPU twice.
pub fn allocation_of(
    topology: &Topology,
    id: AllocationId,
    workload: WorkloadId,
    gpus: &[GpuId],
    state: AllocationState,
) -> Result<Allocation> {
    let mut ranks = Vec::with_capacity(gpus.len());
    let mut partitions: BTreeMap<DomainId, Vec<GpuId>> = BTreeMap::new();
    for (rank, gpu) in (0_u32..).zip(gpus) {
        let found = topology
            .gpu(*gpu)
            .ok_or_else(|| TestkitError::Unsatisfiable(format!("the cluster has no GPU {gpu}")))?;
        partitions
            .entry(found.nvlink_domain)
            .or_default()
            .push(*gpu);
        ranks.push(RankAssignment {
            rank,
            role: "worker".to_owned(),
            gpu: *gpu,
            nic: topology.nics_of(*gpu).first().copied(),
        });
    }
    let partitions = partitions
        .into_iter()
        .map(|(domain, gpus)| PartitionClaim::new(domain, gpus))
        .collect::<core::result::Result<Vec<_>, _>>()?;
    Ok(Allocation::new(
        id,
        workload,
        Attempt::new(0),
        Epoch::new(1),
        ranks,
        partitions,
        None,
        Vec::new(),
        Vec::new(),
        state,
    )?)
}

/// The free GPUs of each NVLink domain of a cluster, as jobs take
/// them.
struct FreeGpus {
    domains: Vec<DomainId>,
    /// Per domain: its free GPUs, lowest ID first.
    free: Vec<VecDeque<GpuId>>,
    /// Per domain: how many GPUs it has in all.
    size: Vec<usize>,
    held: u64,
    /// The largest NVLink domain.
    largest: usize,
}

impl FreeGpus {
    fn of(topology: &Topology) -> Self {
        let domains = topology.domains_at(TopologyLevel::NvlinkDomain).to_vec();
        let free: Vec<VecDeque<GpuId>> = domains
            .iter()
            .map(|domain| {
                let mut gpus = topology.gpus_in(*domain).to_vec();
                gpus.sort_unstable();
                gpus.into()
            })
            .collect();
        let size: Vec<usize> = free.iter().map(VecDeque::len).collect();
        Self {
            largest: size.iter().copied().max().unwrap_or(0),
            domains,
            free,
            size,
            held: 0,
        }
    }

    fn take(&mut self, domain: usize, count: usize) -> Vec<GpuId> {
        let taken: Vec<GpuId> = self.free[domain].drain(..count).collect();
        self.held += taken.len() as u64;
        taken
    }

    fn whole(&self, domain: usize) -> bool {
        self.free[domain].len() == self.size[domain]
    }

    /// A domain with at least `group` free GPUs, drawn at random: a few
    /// random tries, and then the first after a random start.
    fn random_with(&self, group: usize, rng: &mut Rng) -> Option<usize> {
        let count = self.domains.len() as u64;
        for _ in 0..8 {
            let at = rng.below(count) as usize;
            if self.free[at].len() >= group {
                return Some(at);
            }
        }
        let start = rng.below(count) as usize;
        (0..self.domains.len())
            .map(|step| (start + step) % self.domains.len())
            .find(|at| self.free[*at].len() >= group)
    }
}

/// The largest power of two at most `n`; 1 for 0.
fn pow2_at_most(n: u64) -> u64 {
    if n == 0 {
        1
    } else {
        1 << n.ilog2()
    }
}

/// The background jobs that hold `target_bp` of the GPUs of
/// `topology`, laid out as `pattern` says, as of `now`.
///
/// * Every job is a Running allocation `bg-{n}` of a workload of the
///   same name, numbered from 0 in the order the jobs were placed.
/// * Its ranks are in tensor groups of the largest power of two up to
///   eight that its size allows and an NVLink domain holds, each group
///   inside one NVLink domain, claimed as a partition there.
/// * It started up to its runtime before `now` and ends after it: its
///   runtime is drawn from half an hour to a week.
///
/// Jobs are placed until at least `target_bp` of the GPUs are held,
/// and the last is cut to what is left, so that no more than one
/// tensor group too many are held: within one job of the target. A job
/// whose groups no NVLink domain has room for any more is made of
/// smaller groups. [`OccupancyPattern::Adversarial`] holds one GPU in
/// every NVLink domain whatever the target.
///
/// # Errors
///
/// [`TestkitError::Unsatisfiable`] if `target_bp` is above 10 000.
pub fn occupancy(
    topology: &Topology,
    rng: &mut Rng,
    target_bp: u32,
    pattern: OccupancyPattern,
    now: Timestamp,
) -> Result<Vec<BackgroundJob>> {
    if u64::from(target_bp) > FULL_BP {
        return Err(TestkitError::Unsatisfiable(format!(
            "{target_bp} basis points of the GPUs is more than all of them"
        )));
    }
    let mut free = FreeGpus::of(topology);
    let total = topology.gpu_count() as u64;
    let target = (total * u64::from(target_bp)).div_ceil(FULL_BP);
    let largest_group = pow2_at_most(free.largest.min(8) as u64);
    // Each job's GPUs, rank by rank, and the smallest of the runs they
    // were taken from a domain in.
    let mut jobs: Vec<(Vec<GpuId>, u64)> = Vec::new();

    match pattern {
        OccupancyPattern::Uniform | OccupancyPattern::Clustered => {
            // The NVLink domains in the order a clustered layout fills
            // them: zone by zone, in a drawn order of zones.
            let order: Vec<usize> = if pattern == OccupancyPattern::Clustered {
                fill_order(topology, &free, rng)
            } else {
                Vec::new()
            };
            let mut cursor = 0;
            while free.held < target {
                let left = target - free.held;
                let groups =
                    rng.range_inclusive(8_u64.div_ceil(largest_group), (64 / largest_group).max(1));
                let size = (groups * largest_group).min(left.next_multiple_of(largest_group));
                let job = if pattern == OccupancyPattern::Clustered {
                    place_in_order(&mut free, &order, &mut cursor, size, largest_group)
                } else {
                    place_at_random(&mut free, size, largest_group, rng)
                };
                if job.0.is_empty() {
                    break;
                }
                jobs.push(job);
            }
        }
        OccupancyPattern::Fragmented => {
            let mut whole: Vec<usize> = (0..free.domains.len()).collect();
            rng.shuffle(&mut whole);
            while free.held < target {
                let left = target - free.held;
                let size = rng.range_inclusive(1, 4).min(left);
                let mut gpus = Vec::new();
                let mut run = u64::MAX;
                let mut group = pow2_at_most(size).min(largest_group);
                while (gpus.len() as u64) < size {
                    let wanted = group as usize;
                    // A domain nothing has touched, while there is one.
                    while whole.last().is_some_and(|d| !free.whole(*d)) {
                        whole.pop();
                    }
                    let domain = match whole.last() {
                        Some(&d) if free.free[d].len() >= wanted => Some(d),
                        _ => free.random_with(wanted, rng),
                    };
                    match domain {
                        Some(d) => {
                            let take = wanted.min(size as usize - gpus.len());
                            run = run.min(take as u64);
                            gpus.extend(free.take(d, take));
                        }
                        None if group > 1 => group /= 2,
                        None => break,
                    }
                }
                if gpus.is_empty() {
                    break;
                }
                jobs.push((gpus, run));
            }
        }
        OccupancyPattern::Adversarial => {
            let mut order: Vec<usize> = (0..free.domains.len()).collect();
            rng.shuffle(&mut order);
            for chunk in order.chunks(8) {
                let mut gpus: Vec<GpuId> = Vec::with_capacity(chunk.len());
                for domain in chunk {
                    if !free.free[*domain].is_empty() {
                        gpus.extend(free.take(*domain, 1));
                    }
                }
                if !gpus.is_empty() {
                    jobs.push((gpus, 1));
                }
            }
        }
    }

    jobs.into_iter()
        .enumerate()
        .map(|(n, (gpus, group))| {
            let name = format!("bg-{n}");
            let allocation = allocation_of(
                topology,
                AllocationId::new(name.clone())?,
                WorkloadId::new(name)?,
                &gpus,
                AllocationState::Running,
            )?;
            let runtime = BACKGROUND_RUNTIME.sample(rng);
            let elapsed = rng.below(runtime);
            let started_at = Timestamp::from_millis(now.as_millis().saturating_sub(elapsed));
            let expected_end =
                Timestamp::from_millis(started_at.as_millis().saturating_add(runtime));
            Ok(BackgroundJob {
                allocation,
                started_at,
                expected_end: expected_end.max(Timestamp::from_millis(now.as_millis() + 1)),
                group: u32::try_from(group).unwrap_or(1),
            })
        })
        .collect()
}

/// The NVLink domains in the order a clustered layout fills them: by
/// zone, the zones in a drawn order, and within a zone by ID. The
/// zones are the spine groups, or the leaf domains where there are
/// fewer than two spine groups, or the whole cluster.
fn fill_order(topology: &Topology, free: &FreeGpus, rng: &mut Rng) -> Vec<usize> {
    let level = [TopologyLevel::SpineGroup, TopologyLevel::Leaf]
        .into_iter()
        .find(|level| topology.domains_at(*level).len() >= 2);
    let mut zones: Vec<Option<DomainId>> = match level {
        Some(level) => topology
            .domains_at(level)
            .iter()
            .copied()
            .map(Some)
            .collect(),
        None => vec![None],
    };
    rng.shuffle(&mut zones);
    let rank: BTreeMap<Option<DomainId>, usize> = zones
        .iter()
        .enumerate()
        .map(|(rank, zone)| (*zone, rank))
        .collect();
    let mut order: Vec<(usize, DomainId, usize)> = free
        .domains
        .iter()
        .enumerate()
        .map(|(index, domain)| {
            let zone = level.and_then(|level| topology.ancestor(*domain, level));
            (
                rank.get(&zone).copied().unwrap_or(usize::MAX),
                *domain,
                index,
            )
        })
        .collect();
    order.sort_unstable();
    order.into_iter().map(|(_, _, index)| index).collect()
}

/// `size` GPUs in groups of `group`, each group in an NVLink domain
/// drawn at random; smaller groups where no domain has room for one.
/// The GPUs, and the smallest group they were taken in.
fn place_at_random(free: &mut FreeGpus, size: u64, group: u64, rng: &mut Rng) -> (Vec<GpuId>, u64) {
    let mut gpus = Vec::with_capacity(size as usize);
    let mut group = group;
    let mut run = group;
    while (gpus.len() as u64) < size {
        let wanted = group.min(size - gpus.len() as u64) as usize;
        match free.random_with(wanted, rng) {
            Some(domain) => {
                run = run.min(wanted as u64);
                gpus.extend(free.take(domain, wanted));
            }
            None if group > 1 => group /= 2,
            None => break,
        }
    }
    (gpus, run)
}

/// `size` GPUs in groups of `group`, first fit in `order` from
/// `cursor`, which moves past what is full; smaller groups where no
/// domain has room for one.
fn place_in_order(
    free: &mut FreeGpus,
    order: &[usize],
    cursor: &mut usize,
    size: u64,
    group: u64,
) -> (Vec<GpuId>, u64) {
    let mut gpus = Vec::with_capacity(size as usize);
    let mut group = group;
    let mut run = group;
    while (gpus.len() as u64) < size {
        while *cursor < order.len() && free.free[order[*cursor]].is_empty() {
            *cursor += 1;
        }
        let wanted = group.min(size - gpus.len() as u64) as usize;
        let found = order[*cursor..]
            .iter()
            .copied()
            .find(|d| free.free[*d].len() >= wanted);
        match found {
            Some(domain) => {
                run = run.min(wanted as u64);
                gpus.extend(free.take(domain, wanted));
            }
            None if group > 1 => group /= 2,
            None => break,
        }
    }
    (gpus, run)
}

// ---------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------

/// The risk a record of `state` carries, as the API's fault injection
/// gives it: 1 000 for a component that is out (quarantined or in
/// repair), 0 for a healthy one, 500 for the rest.
pub(crate) fn risk_of(state: HealthState) -> RiskScore {
    let risk = match state {
        HealthState::Healthy => 0,
        HealthState::Quarantined | HealthState::InRepair => 1_000,
        _ => 500,
    };
    RiskScore::new(risk).expect("within 0 to 1 000")
}

/// Health records for `degraded_bp` of the GPUs, NICs and links of
/// `topology`, each in a state that makes the scheduler avoid it
/// (suspect or degraded), and for `excluded_bp` more in a state that
/// keeps it out (quarantined, in repair or burning in). No component
/// gets two records.
///
/// The counts are exact: of 20 480 GPUs and 200 basis points, 409 are
/// degraded. The components are drawn at random, and so is each one's
/// state within its kind. Risks are those the API's fault injection
/// gives; every record is as of the epoch, for the reason `noise`.
///
/// # Errors
///
/// [`TestkitError::Unsatisfiable`] if the two shares together are
/// above 10 000.
pub fn health_noise(
    topology: &Topology,
    rng: &mut Rng,
    degraded_bp: u32,
    excluded_bp: u32,
) -> Result<Vec<HealthRecord>> {
    let shares = u64::from(degraded_bp) + u64::from(excluded_bp);
    if shares > FULL_BP {
        return Err(TestkitError::Unsatisfiable(format!(
            "{degraded_bp} and {excluded_bp} basis points together are more than all"
        )));
    }
    let avoid = [HealthState::Suspect, HealthState::Degraded];
    let out = [
        HealthState::Quarantined,
        HealthState::InRepair,
        HealthState::BurnIn,
    ];
    type Kind = (usize, fn(u32) -> ComponentRef);
    let kinds: [Kind; 3] = [
        (topology.gpu_count(), |id| ComponentRef::Gpu(GpuId::new(id))),
        (topology.nic_count(), |id| ComponentRef::Nic(NicId::new(id))),
        (topology.link_count(), |id| {
            ComponentRef::Link(LinkId::new(id))
        }),
    ];
    let mut records = Vec::new();
    for (count, component) in kinds {
        let count = count as u64;
        let degraded = count * u64::from(degraded_bp) / FULL_BP;
        let excluded = count * u64::from(excluded_bp) / FULL_BP;
        let mut chosen = rng.sample_distinct(count, degraded + excluded);
        rng.shuffle(&mut chosen);
        for (index, id) in chosen.into_iter().enumerate() {
            let states: &[HealthState] = if (index as u64) < degraded {
                &avoid
            } else {
                &out
            };
            let state = *rng.pick(states).expect("a state");
            records.push(HealthRecord::new(
                component(id as u32),
                state,
                risk_of(state),
                vec!["noise".to_owned()],
                Timestamp::UNIX_EPOCH,
            ));
        }
    }
    records.sort_unstable_by_key(HealthRecord::component);
    Ok(records)
}

/// The GPU model most GPUs of `topology` are of.
#[must_use]
pub fn main_model(topology: &Topology) -> Option<GpuModel> {
    let mut counts: BTreeMap<&GpuModel, usize> = BTreeMap::new();
    for gpu in topology.gpus() {
        *counts.entry(gpu.spec.model()).or_default() += 1;
    }
    counts
        .into_iter()
        .max_by_key(|(model, count)| (*count, std::cmp::Reverse(*model)))
        .map(|(model, _)| model.clone())
}

/// The size of the largest NVLink domain of `topology`.
#[must_use]
pub fn largest_nvlink_domain(topology: &Topology) -> u32 {
    topology
        .domains_at(TopologyLevel::NvlinkDomain)
        .iter()
        .map(|domain| topology.gpus_in(*domain).len() as u32)
        .max()
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seed::Seed;

    #[test]
    fn powers_of_two_are_at_most_their_bound() {
        assert_eq!(pow2_at_most(0), 1);
        assert_eq!(pow2_at_most(72), 64);
        assert_eq!(pow2_at_most(8), 8);
    }

    #[test]
    fn every_family_has_sizes_and_they_are_legal() {
        for family in Family::ALL {
            let all = sizes(family);
            assert!(all.len() > 50, "{family:?}");
            let mut rng = Rng::new(Seed::new(1));
            for chosen in all.iter().filter(|s| s.gpus <= 4_096).step_by(37) {
                let spec = TopologySpec::Generated {
                    generator: spec_of(family, *chosen, &mut rng),
                };
                let built = from_spec(&spec).unwrap_or_else(|e| panic!("{family:?}: {e}"));
                assert_eq!(built.gpu_count() as u64, chosen.gpus, "{family:?}");
            }
        }
    }

    #[test]
    fn bounds_no_family_can_meet_are_refused() {
        let mut rng = Rng::new(Seed::new(2));
        // No HGX cluster has 3 GPUs; none has fewer than 8.
        assert!(matches!(
            random_spec(&mut rng, Family::Hgx, ScaleBounds::new(1, 7)),
            Err(TestkitError::Unsatisfiable(_))
        ));
        assert!(random_spec(&mut rng, Family::Hgx, ScaleBounds::new(9, 8)).is_err());
        assert!(random_spec(&mut rng, Family::FatTree, ScaleBounds::new(2, 2)).is_ok());
    }
}
