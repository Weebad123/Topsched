//! Faults over time: what strikes a large cluster, how often, and what
//! it does to the health of the cluster.
//!
//! * [`FaultEvent`] is one thing that happens: a GPU that fails, a link
//!   that goes down, a rack that loses power, a scheduler that
//!   crashes. A [`FaultPlan`] is a list of them in time.
//! * [`FaultModel`] says how often faults come, of what kind, and how
//!   long they take to repair. [`generate_plan`] draws a plan from it
//!   for a cluster and a span of time.
//! * [`expand`] turns an event into the health records it writes, as
//!   the API's fault injection writes them; the events that are not
//!   about health are left to the simulator's injector.
//!
//! # How often
//!
//! The default rate is that of the largest published training run of
//! its kind. Over 54 days of pre-training Llama 3 405B on 16 384 H100
//! GPUs, Meta counted 419 unexpected interruptions (Llama Team, *The
//! Llama 3 Herd of Models*, 2024, section 3.3.4):
//!
//! ```text
//! 54 days × 24 h × 16 384 GPUs = 21 233 664 GPU-hours
//! 419 / 21.233 664 million GPU-hours ≈ 19.7 per million GPU-hours
//! ```
//!
//! which [`FaultModel::default`] rounds to 20. On 16 384 GPUs that is
//! one fault every three hours.
//!
//! Of those interruptions the paper attributes 58.7 % to GPUs, the
//! largest part to faulty GPUs and their HBM3 memory; the rest to
//! software, the network, the hosts and their parts. The default
//! [`CategoryWeights`] split the same way, rounded:
//!
//! | Category | Weight (bp) | Taken from |
//! | --- | ---: | --- |
//! | [`Gpu`](FaultCategory::Gpu) | 4 150 | Faulty GPUs, SRAM, the system processor, thermals, silent data corruption |
//! | [`HbmEcc`](FaultCategory::HbmEcc) | 1 720 | HBM3 memory |
//! | [`Nic`](FaultCategory::Nic) | 170 | Network cards |
//! | [`Link`](FaultCategory::Link) | 500 | Cables |
//! | [`Node`](FaultCategory::Node) | 1 030 | Host maintenance, power supplies, chassis, storage |
//! | [`Switch`](FaultCategory::Switch) | 340 | Network switches |
//! | [`Software`](FaultCategory::Software) | 2 090 | Software bugs, collective timeouts, dependencies, and what is left |
//!
//! GPUs and their memory together are 5 870 basis points, the paper's
//! 58.7 %. The split of the rest is our rounding of its table, not a
//! measurement of our own.
//!
//! # How a plan is drawn
//!
//! Time is cut into simulated minutes. In every minute, every category
//! comes or does not, with the chance of its rate:
//!
//! ```text
//! rate (per million GPU-hours) × weight / 10 000 × GPUs / 1 000 000 / 60
//! ```
//!
//! drawn exactly as that ratio of integers with [`Rng::chance`]. A
//! category therefore comes at most once a minute, where a Poisson
//! process may come twice. That is the approximation, and it is small:
//! the chance of two in one minute is about half the square of the
//! chance of one, a relative error of half the per-minute chance in
//! the spread of the counts, and none in their mean. On 16 384 GPUs the
//! busiest category comes with a chance of 0.0023 a minute. On clusters
//! so large that a category would come more than once a minute it comes
//! every minute, and the plan is short of faults.
//!
//! A fault that comes falls at a millisecond of its minute drawn at
//! random, on a component of its category drawn at random. With a
//! chance of `correlated_bp` a hardware fault strikes a whole rack or
//! fabric plane instead. Its repair, if it comes before the horizon, is
//! in the plan too.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, SwitchId, Timestamp};
use topsched_model::topology::{Endpoint, TopologyLevel};
use topsched_runtime::api::service::Fault;
use topsched_topology::Topology;

use super::LogUniform;
use crate::seed::Rng;

/// Milliseconds in a minute.
const MINUTE_MS: u64 = 60_000;

/// One hundred percent, in basis points.
const FULL_BP: u64 = 10_000;

/// The kinds of fault a [`FaultModel`] weighs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FaultCategory {
    /// A GPU fails: it is quarantined.
    Gpu,
    /// A GPU's memory reports errors: it is degraded.
    HbmEcc,
    /// A network card fails: its link to the fabric goes down.
    Nic,
    /// A cable between two switches fails: the link goes down.
    Link,
    /// A host goes down.
    Node,
    /// A switch fails: every link of it goes down.
    Switch,
    /// Software on a GPU's host fails: the GPU is suspect until it has
    /// been looked at.
    Software,
}

impl FaultCategory {
    /// Every category, in the order of [`CategoryWeights`].
    pub const ALL: [Self; 7] = [
        Self::Gpu,
        Self::HbmEcc,
        Self::Nic,
        Self::Link,
        Self::Node,
        Self::Switch,
        Self::Software,
    ];

    /// Whether a fault of the category may strike a whole rack or plane
    /// instead of one component.
    #[must_use]
    pub fn can_correlate(self) -> bool {
        self != Self::Software
    }
}

/// The weight of each [`FaultCategory`], in basis points of all
/// faults. See the [module documentation](self#how-often) for the
/// defaults and where they come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CategoryWeights(pub [u32; 7]);

impl Default for CategoryWeights {
    fn default() -> Self {
        Self([4_150, 1_720, 170, 500, 1_030, 340, 2_090])
    }
}

impl CategoryWeights {
    /// The weight of `category`.
    #[must_use]
    pub fn of(&self, category: FaultCategory) -> u32 {
        self.0[category as usize]
    }

    /// The weights together.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.0.iter().map(|weight| u64::from(*weight)).sum()
    }
}

/// How often faults come, of what kind, and how long they take to
/// repair. See the [module documentation](self). A field left out of
/// what is read is its default; a field that is not one is refused.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FaultModel {
    /// Unexpected interruptions per million GPU-hours. Default 20: see
    /// the [module documentation](self#how-often).
    pub rate_per_million_gpu_hours: u32,
    /// How the faults divide into categories. The weights are shares of
    /// [`rate_per_million_gpu_hours`](Self::rate_per_million_gpu_hours)
    /// out of 10 000; weights that add up to less leave the rest of the
    /// rate unused, and to more raise it.
    pub weights: CategoryWeights,
    /// How long a component takes to come back. Default 10 minutes to
    /// 3 days, short repairs as likely as long ones.
    pub repair_after_ms: LogUniform,
    /// The chance, in basis points, that a hardware fault strikes the
    /// whole rack of its component (GPU, HBM and host faults) or its
    /// fabric plane (NIC, link and switch faults) instead. Default 200.
    pub correlated_bp: u32,
    /// Firmware waves per billion GPU-hours: a firmware rollout that
    /// takes a share of the GPUs of one model through an update. Default
    /// 50, one every two and a half months on 16 384 GPUs.
    pub mass_events_per_billion_gpu_hours: u32,
}

impl Default for FaultModel {
    fn default() -> Self {
        Self {
            rate_per_million_gpu_hours: 20,
            weights: CategoryWeights::default(),
            repair_after_ms: LogUniform::new(10 * MINUTE_MS, 3 * 24 * 60 * MINUTE_MS),
            correlated_bp: 200,
            mass_events_per_billion_gpu_hours: 50,
        }
    }
}

impl FaultModel {
    /// How many faults of `category` come in `gpu_hours` on average.
    #[must_use]
    pub fn expected(&self, category: FaultCategory, gpu_hours: f64) -> f64 {
        f64::from(self.rate_per_million_gpu_hours) * f64::from(self.weights.of(category))
            / FULL_BP as f64
            * gpu_hours
            / 1e6
    }

    /// How many firmware waves come in `gpu_hours` on average.
    #[must_use]
    pub fn expected_mass_events(&self, gpu_hours: f64) -> f64 {
        f64::from(self.mass_events_per_billion_gpu_hours) * gpu_hours / 1e9
    }
}

/// Something that happens to a cluster. The health events (those
/// [`expand`] turns into records) are the first six and
/// [`Repair`](Self::Repair); the rest are for the simulator's injector
/// to carry out.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum FaultEvent {
    /// A GPU goes into `state`.
    GpuHealth {
        /// The GPU.
        gpu: GpuId,
        /// The state it goes into.
        state: HealthState,
    },
    /// A link goes down.
    LinkDown {
        /// The link.
        link: LinkId,
    },
    /// A link goes down and up again `count` times: down for
    /// `period_ms`, then up for `period_ms`, and so on.
    LinkFlap {
        /// The link.
        link: LinkId,
        /// How long the link stays down, and then how long it stays up
        /// before it goes down the next time.
        period_ms: u64,
        /// How many times.
        count: u32,
    },
    /// A host goes down.
    NodeDown {
        /// The host.
        node: NodeId,
    },
    /// A rack loses power: every host of its NVLink domain goes down.
    RackPower {
        /// The NVLink domain of the rack.
        nvlink_domain: DomainId,
    },
    /// A fabric plane goes down.
    PlaneDown {
        /// The plane.
        plane: PlaneId,
    },
    /// A firmware rollout takes `share_bp` of the GPUs of `model`
    /// through an update.
    FirmwareWave {
        /// The model.
        model: GpuModel,
        /// The share of its GPUs, in basis points.
        share_bp: u32,
    },
    /// A component is repaired: it is healthy again.
    Repair {
        /// The component.
        component: ComponentRef,
    },
    /// The fabric controller fails to program `bp` of what it is asked
    /// to, from now on.
    FabricFailRate {
        /// The share that fails, in basis points.
        bp: u32,
    },
    /// The node agents answer `extra_ms` later than they would, for
    /// `duration_ms`.
    AgentDelay {
        /// How much later.
        extra_ms: u64,
        /// For how long.
        duration_ms: u64,
    },
    /// The scheduler's engine crashes.
    EngineCrash,
    /// The scheduler on `node` stops for `duration_ms`.
    LeaderPause {
        /// The scheduler node.
        node: String,
        /// For how long.
        duration_ms: u64,
    },
    /// The store compacts its history.
    StoreCompact,
}

impl FaultEvent {
    /// The event's place in the order of [`FaultPlan`]: the order of
    /// the variants.
    #[must_use]
    pub fn rank(&self) -> u8 {
        match self {
            Self::GpuHealth { .. } => 0,
            Self::LinkDown { .. } => 1,
            Self::LinkFlap { .. } => 2,
            Self::NodeDown { .. } => 3,
            Self::RackPower { .. } => 4,
            Self::PlaneDown { .. } => 5,
            Self::FirmwareWave { .. } => 6,
            Self::Repair { .. } => 7,
            Self::FabricFailRate { .. } => 8,
            Self::AgentDelay { .. } => 9,
            Self::EngineCrash => 10,
            Self::LeaderPause { .. } => 11,
            Self::StoreCompact => 12,
        }
    }
}

/// A fault that came, as [`generate_plan`] drew it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Arrival {
    /// When, in milliseconds from the start of the plan.
    pub time_ms: u64,
    /// Of which category; `None` for a firmware wave.
    pub category: Option<FaultCategory>,
    /// Whether it struck a whole rack or plane.
    pub correlated: bool,
}

/// Faults in time.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultPlan {
    /// The events, each with its time in milliseconds from the start,
    /// in the order of time and, at one time, of [`FaultEvent::rank`];
    /// events of one rank at one time in the order they were made.
    pub events: Vec<(u64, FaultEvent)>,
    /// The faults [`generate_plan`] drew, in time: what the events were
    /// made of. Empty for a plan put together by hand.
    pub arrivals: Vec<Arrival>,
}

impl FaultPlan {
    /// A plan of `events`, put in order.
    #[must_use]
    pub fn new(events: Vec<(u64, FaultEvent)>) -> Self {
        let mut plan = Self {
            events,
            arrivals: Vec::new(),
        };
        plan.sort();
        plan
    }

    /// Puts the events in order: by time, then by rank, keeping the
    /// order of events of one rank at one time.
    pub fn sort(&mut self) {
        self.events
            .sort_by_key(|(time, event)| (*time, event.rank()));
    }

    /// Whether the events are in order.
    #[must_use]
    pub fn is_sorted(&self) -> bool {
        self.events
            .windows(2)
            .all(|pair| (pair[0].0, pair[0].1.rank()) <= (pair[1].0, pair[1].1.rank()))
    }
}

/// The links of `topology` between two switches.
fn fabric_links(topology: &Topology) -> Vec<LinkId> {
    topology
        .links()
        .filter(|link| {
            matches!(
                (link.a(), link.b()),
                (Endpoint::Switch(_), Endpoint::Switch(_))
            )
        })
        .map(|link| link.id())
        .collect()
}

/// What a plan is drawn on: the components of each category.
struct Targets {
    gpus: u32,
    nics: u32,
    nodes: u32,
    switches: u32,
    fabric_links: Vec<LinkId>,
    models: Vec<GpuModel>,
}

/// A fault plan for `topology` over `horizon_ms`, drawn from `model`.
/// See the [module documentation](self#how-a-plan-is-drawn).
///
/// | Category | Event | Correlated | Repair |
/// | --- | --- | --- | --- |
/// | Gpu | [`GpuHealth`](FaultEvent::GpuHealth) quarantined | [`RackPower`](FaultEvent::RackPower) of its NVLink domain | the GPU; every host of the rack |
/// | HbmEcc | [`GpuHealth`](FaultEvent::GpuHealth) degraded | as Gpu | as Gpu |
/// | Nic | [`LinkDown`](FaultEvent::LinkDown) of its link | [`PlaneDown`](FaultEvent::PlaneDown) of its plane | the link; the plane |
/// | Link | [`LinkDown`](FaultEvent::LinkDown) of a switch-to-switch link | the plane of its switches | as Nic |
/// | Node | [`NodeDown`](FaultEvent::NodeDown) | its rack | the host; the rack's hosts |
/// | Switch | [`LinkDown`](FaultEvent::LinkDown) of every link of it | its plane | every link; the plane |
/// | Software | [`GpuHealth`](FaultEvent::GpuHealth) suspect | never | the GPU |
///
/// Firmware waves come at their own rate and take 10 % to 50 % of the
/// GPUs of a model the cluster has; they have no repair. A cluster
/// without a component of a category — no switch-to-switch links, no
/// switches with a plane — gets the fault on what is nearest: a NIC's
/// link, or the switch alone.
#[must_use]
pub fn generate_plan(
    model: &FaultModel,
    topology: &Topology,
    horizon_ms: u64,
    rng: &mut Rng,
) -> FaultPlan {
    let mut models: Vec<GpuModel> = topology
        .gpus()
        .map(|gpu| gpu.spec.model().clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    models.sort();
    let targets = Targets {
        gpus: topology.gpu_count() as u32,
        nics: topology.nic_count() as u32,
        nodes: topology.node_count() as u32,
        switches: topology.switch_count() as u32,
        fabric_links: fabric_links(topology),
        models,
    };
    let gpus = u64::from(targets.gpus);
    // The chance of each category in a minute, as a ratio:
    // rate × weight × GPUs / (10⁶ × 60 × 10⁴).
    let denominator = 1_000_000 * 60 * FULL_BP;
    let numerators: Vec<u64> = FaultCategory::ALL
        .iter()
        .map(|category| {
            u64::from(model.rate_per_million_gpu_hours)
                * u64::from(model.weights.of(*category))
                * gpus
        })
        .collect();
    let mass_numerator = u64::from(model.mass_events_per_billion_gpu_hours) * gpus;
    let mass_denominator = 1_000_000_000 * 60;

    let mut plan = FaultPlan::default();
    let minutes = horizon_ms.div_ceil(MINUTE_MS);
    for minute in 0..minutes {
        for (category, numerator) in FaultCategory::ALL.iter().zip(&numerators) {
            if !rng.chance(*numerator, denominator) {
                continue;
            }
            let Some(time_ms) = moment(minute, horizon_ms, rng) else {
                continue;
            };
            let correlated = category.can_correlate() && rng.bernoulli_bp(model.correlated_bp);
            plan.arrivals.push(Arrival {
                time_ms,
                category: Some(*category),
                correlated,
            });
            strike(
                &mut plan, topology, &targets, *category, correlated, time_ms, model, horizon_ms,
                rng,
            );
        }
        if rng.chance(mass_numerator, mass_denominator) {
            let Some(time_ms) = moment(minute, horizon_ms, rng) else {
                continue;
            };
            if let Some(gpu_model) = rng.pick(&targets.models).cloned() {
                plan.arrivals.push(Arrival {
                    time_ms,
                    category: None,
                    correlated: false,
                });
                let share_bp = rng.range_inclusive_u32(1_000, 5_000);
                plan.events.push((
                    time_ms,
                    FaultEvent::FirmwareWave {
                        model: gpu_model,
                        share_bp,
                    },
                ));
            }
        }
    }
    plan.sort();
    // Faults of one minute fall at drawn milliseconds of it, in the
    // order their categories were drawn: put them in time.
    plan.arrivals.sort_by_key(|arrival| arrival.time_ms);
    plan
}

/// A millisecond of `minute` drawn at random, if it is before the
/// horizon.
fn moment(minute: u64, horizon_ms: u64, rng: &mut Rng) -> Option<u64> {
    let time = minute * MINUTE_MS + rng.below(MINUTE_MS);
    (time < horizon_ms).then_some(time)
}

/// Puts the events of one fault of `category` at `time_ms` into
/// `plan`, with the repairs that come before the horizon.
#[allow(clippy::too_many_arguments)]
fn strike(
    plan: &mut FaultPlan,
    topology: &Topology,
    targets: &Targets,
    category: FaultCategory,
    correlated: bool,
    time_ms: u64,
    model: &FaultModel,
    horizon_ms: u64,
    rng: &mut Rng,
) {
    let repair_at = time_ms.saturating_add(model.repair_after_ms.sample(rng));
    let mut events: Vec<FaultEvent> = Vec::new();
    let mut repairs: Vec<ComponentRef> = Vec::new();
    let random = |rng: &mut Rng, count: u32| rng.below(u64::from(count)) as u32;

    // The rack of a GPU or host, and every host in it.
    let rack = |domain: DomainId, events: &mut Vec<FaultEvent>, repairs: &mut Vec<ComponentRef>| {
        events.push(FaultEvent::RackPower {
            nvlink_domain: domain,
        });
        for node in hosts_of(topology, domain) {
            repairs.push(ComponentRef::Node(node));
        }
    };
    let plane = |plane: PlaneId, events: &mut Vec<FaultEvent>, repairs: &mut Vec<ComponentRef>| {
        events.push(FaultEvent::PlaneDown { plane });
        repairs.push(ComponentRef::Plane(plane));
    };

    match category {
        FaultCategory::Gpu | FaultCategory::HbmEcc | FaultCategory::Software => {
            let gpu = GpuId::new(random(rng, targets.gpus));
            let domain = topology.gpu(gpu).map(|found| found.nvlink_domain);
            match domain {
                Some(domain) if correlated => rack(domain, &mut events, &mut repairs),
                _ => {
                    let state = match category {
                        FaultCategory::Gpu => HealthState::Quarantined,
                        FaultCategory::HbmEcc => HealthState::Degraded,
                        _ => HealthState::Suspect,
                    };
                    events.push(FaultEvent::GpuHealth { gpu, state });
                    repairs.push(ComponentRef::Gpu(gpu));
                }
            }
        }
        FaultCategory::Node => {
            let node = NodeId::new(random(rng, targets.nodes));
            let domain = topology
                .node(node)
                .and_then(|found| topology.ancestor(found.domain(), TopologyLevel::NvlinkDomain));
            match domain {
                Some(domain) if correlated => rack(domain, &mut events, &mut repairs),
                _ => {
                    events.push(FaultEvent::NodeDown { node });
                    repairs.push(ComponentRef::Node(node));
                }
            }
        }
        FaultCategory::Nic | FaultCategory::Link => {
            // A switch-to-switch link for a cable; a NIC's own link for
            // a card, and for a cable where there is no other kind.
            let link = if category == FaultCategory::Link && !targets.fabric_links.is_empty() {
                *rng.pick(&targets.fabric_links)
                    .expect("there are fabric links")
            } else {
                let nic = NicId::new(random(rng, targets.nics));
                match topology.links_of(Endpoint::Nic(nic)).first() {
                    Some(link) => *link,
                    None => return,
                }
            };
            let on_plane = plane_of_link(topology, link);
            match on_plane {
                Some(p) if correlated => plane(p, &mut events, &mut repairs),
                _ => {
                    events.push(FaultEvent::LinkDown { link });
                    repairs.push(ComponentRef::Link(link));
                }
            }
        }
        FaultCategory::Switch => {
            if targets.switches == 0 {
                return;
            }
            let switch = SwitchId::new(random(rng, targets.switches));
            let on_plane = topology.switch(switch).and_then(|found| found.plane);
            match on_plane {
                Some(p) if correlated => plane(p, &mut events, &mut repairs),
                _ => {
                    for link in topology.links_of(Endpoint::Switch(switch)) {
                        events.push(FaultEvent::LinkDown { link: *link });
                        repairs.push(ComponentRef::Link(*link));
                    }
                }
            }
        }
    }
    plan.events
        .extend(events.into_iter().map(|event| (time_ms, event)));
    if repair_at < horizon_ms {
        plan.events.extend(
            repairs
                .into_iter()
                .map(|component| (repair_at, FaultEvent::Repair { component })),
        );
    }
}

/// The hosts of the NVLink domain `domain`.
fn hosts_of(topology: &Topology, domain: DomainId) -> Vec<NodeId> {
    let mut nodes: Vec<NodeId> = topology
        .gpus_in(domain)
        .iter()
        .filter_map(|gpu| topology.gpu(*gpu).map(|found| found.node))
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

/// The plane of a link: that of the NIC or switch at either end.
fn plane_of_link(topology: &Topology, link: LinkId) -> Option<PlaneId> {
    let found = topology.link(link)?;
    [found.a(), found.b()]
        .into_iter()
        .find_map(|end| match end {
            Endpoint::Nic(nic) => topology.nic(nic).map(|nic| nic.plane()),
            Endpoint::Switch(switch) => topology.switch(switch).and_then(|switch| switch.plane),
            Endpoint::Gpu(_) => None,
        })
}

/// The health records `event` writes at `at`, exactly as the API's
/// fault injection writes them: the same component, state, risk and
/// reason, through [`Fault::record`].
///
/// | Event | Records |
/// | --- | --- |
/// | [`GpuHealth`](FaultEvent::GpuHealth) | The GPU in its state. |
/// | [`LinkDown`](FaultEvent::LinkDown) | The link, quarantined. |
/// | [`NodeDown`](FaultEvent::NodeDown) | The host, quarantined. |
/// | [`RackPower`](FaultEvent::RackPower) | Every host of the NVLink domain, quarantined, as a host that goes down. |
/// | [`PlaneDown`](FaultEvent::PlaneDown) | The plane, quarantined. |
/// | [`Repair`](FaultEvent::Repair) | The component, healthy. |
/// | Anything else | Nothing: it is not about health, and the simulator's injector carries it out. |
///
/// Quarantined records carry a risk of 1 000 and healthy ones 0.
#[must_use]
pub fn expand(event: &FaultEvent, topology: &Topology, at: Timestamp) -> Vec<HealthRecord> {
    let faults: Vec<Fault> = match event {
        FaultEvent::GpuHealth { gpu, state } => vec![Fault::GpuFault {
            gpu: *gpu,
            state: *state,
            reason: String::new(),
        }],
        FaultEvent::LinkDown { link } => vec![Fault::LinkDown { link: *link }],
        FaultEvent::NodeDown { node } => vec![Fault::NodeDown { node: *node }],
        FaultEvent::RackPower { nvlink_domain } => hosts_of(topology, *nvlink_domain)
            .into_iter()
            .map(|node| Fault::NodeDown { node })
            .collect(),
        FaultEvent::PlaneDown { plane } => vec![Fault::PlaneDown { plane: *plane }],
        FaultEvent::Repair { component } => vec![Fault::RepairComponent {
            component: *component,
        }],
        FaultEvent::LinkFlap { .. }
        | FaultEvent::FirmwareWave { .. }
        | FaultEvent::FabricFailRate { .. }
        | FaultEvent::AgentDelay { .. }
        | FaultEvent::EngineCrash
        | FaultEvent::LeaderPause { .. }
        | FaultEvent::StoreCompact => Vec::new(),
    };
    faults.iter().map(|fault| fault.record(at)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seed::Seed;
    use topsched_model::health::RiskScore;
    use topsched_topology::generators::{generate, GeneratorSpec, HgxSuperpodParams};

    fn cluster() -> Topology {
        generate(&GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
            num_sus: 2,
            nodes_per_su: 4,
            ..HgxSuperpodParams::default()
        }))
        .unwrap()
    }

    #[test]
    fn the_default_weights_are_the_papers_and_add_up_to_all() {
        let weights = CategoryWeights::default();
        assert_eq!(weights.total(), 10_000);
        assert_eq!(
            weights.of(FaultCategory::Gpu) + weights.of(FaultCategory::HbmEcc),
            5_870
        );
        // 419 interruptions in 54 days on 16 384 GPUs.
        let measured: f64 = 419.0 / (54.0 * 24.0 * 16_384.0) * 1e6;
        assert!((measured - 19.73).abs() < 0.01, "{measured}");
        assert_eq!(FaultModel::default().rate_per_million_gpu_hours, 20);
    }

    #[test]
    fn health_events_expand_as_the_api_injects_them() {
        let topology = cluster();
        let at = Timestamp::from_millis(7);
        let gpu = expand(
            &FaultEvent::GpuHealth {
                gpu: GpuId::new(3),
                state: HealthState::Quarantined,
            },
            &topology,
            at,
        );
        assert_eq!(gpu.len(), 1);
        assert_eq!(gpu[0].component(), ComponentRef::Gpu(GpuId::new(3)));
        assert_eq!(gpu[0].risk(), RiskScore::MAX);
        assert_eq!(gpu[0].reasons(), ["injected fault: Quarantined"]);
        assert_eq!(gpu[0].since(), at);

        let repaired = expand(
            &FaultEvent::Repair {
                component: ComponentRef::Link(LinkId::new(2)),
            },
            &topology,
            at,
        );
        assert_eq!(repaired[0].state(), HealthState::Healthy);
        assert_eq!(repaired[0].risk(), RiskScore::MIN);
        assert_eq!(repaired[0].reasons(), ["repaired"]);

        // A rack is every host of its NVLink domain: here, one host.
        let domain = topology.gpu(GpuId::new(9)).unwrap().nvlink_domain;
        let rack = expand(
            &FaultEvent::RackPower {
                nvlink_domain: domain,
            },
            &topology,
            at,
        );
        assert_eq!(rack.len(), 1);
        assert_eq!(rack[0].component(), ComponentRef::Node(NodeId::new(1)));
        assert_eq!(rack[0].reasons(), ["injected fault: node down"]);

        for event in [
            FaultEvent::EngineCrash,
            FaultEvent::StoreCompact,
            FaultEvent::FabricFailRate { bp: 100 },
            FaultEvent::LinkFlap {
                link: LinkId::new(0),
                period_ms: 1,
                count: 2,
            },
        ] {
            assert!(expand(&event, &topology, at).is_empty(), "{event:?}");
        }
    }

    #[test]
    fn a_plan_is_in_order_and_repairs_follow_their_faults() {
        let topology = cluster();
        let model = FaultModel {
            rate_per_million_gpu_hours: 200_000,
            correlated_bp: 2_000,
            mass_events_per_billion_gpu_hours: 20_000_000,
            ..FaultModel::default()
        };
        let mut rng = Rng::new(Seed::new(3));
        let plan = generate_plan(&model, &topology, 7 * 24 * 60 * MINUTE_MS, &mut rng);
        assert!(plan.is_sorted());
        assert!(plan.arrivals.len() > 50, "{}", plan.arrivals.len());
        let ranks: BTreeSet<u8> = plan.events.iter().map(|(_, event)| event.rank()).collect();
        for rank in [0, 1, 3, 4, 5, 6, 7] {
            assert!(ranks.contains(&rank), "rank {rank} in {ranks:?}");
        }
        // Serialized and read back, the same.
        let text = serde_json::to_string(&plan).unwrap();
        assert_eq!(serde_json::from_str::<FaultPlan>(&text).unwrap(), plan);
    }
}
