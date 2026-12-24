//! Streams of workloads, and three sets made to trip a scheduler up.
//!
//! The workloads are made by the runtime's
//! [`topsched_runtime::testing::WorkloadFactory`],
//! which gives them their IDs, tenants, projects, queues, classes and
//! constraints. What this module adds is what to ask it for: a size,
//! a shape, traffic, spares and a runtime, drawn from a
//! [`WorkloadDist`].
//!
//! # Shapes
//!
//! A training gang of `n` GPUs is cut by [`shape_for`]: tensor
//! parallel within an NVLink domain as far as it divides `n`, a
//! pipeline of 1, 2, 4 or 8 stages where that divides the rest, and
//! data parallel across what is left.
//!
//! # Traffic
//!
//! Every gang says what it sends a step, by [`comm_profile_for`], in
//! every dimension of its shape whose degree is above one:
//!
//! | Dimension | Collective | Bytes per step |
//! | --- | --- | ---: |
//! | Tensor | all-reduce | 268 435 456 (256 MiB) |
//! | Pipeline | point-to-point | 67 108 864 (64 MiB) |
//! | Data | all-reduce | 8 589 934 592 / (tp × pp): 8 GiB of gradients, split over the model's shards |
//! | Expert | all-to-all | 536 870 912 (512 MiB) |
//! | Context | all-gather | 134 217 728 (128 MiB) |
//!
//! The numbers are of the order a model of a few billion parameters
//! sends in bf16, not a measurement; they are integers, so a stream is
//! the same on every platform.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use topsched_core::admission::{PriorityRegistry, QueueRegistry};
use topsched_model::constraints::SparePolicy;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DurationMs, Timestamp};
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::tenancy::{PriorityClass, Queue, Tenant};
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_runtime::testing::{BootstrapBundle, TenancyPreset, WorkloadFactory};
use topsched_topology::Topology;

use super::topology::{largest_nvlink_domain, main_model};
use super::{GenConfig, LogUniform};
use crate::seed::Rng;
use crate::{Result, TestkitError};

/// One hundred percent, in basis points.
const FULL_BP: u32 = 10_000;

/// The spare policy of a gang that asks for spares: one for every 64
/// GPUs.
const ONE_PER_64: (u32, u32) = (1, 64);

/// How long a workload has to checkpoint when it is told to stop.
const CHECKPOINT_GRACE: DurationMs = DurationMs::from_millis(60_000);

/// How many GPUs a training gang asks for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SizeDist {
    /// A power of two, `2^min_exp` to `2^max_exp`, each as often as its
    /// weight says: `weights[i]` is the weight of `2^(min_exp + i)`.
    Pow2 {
        /// The smallest exponent.
        min_exp: u32,
        /// The largest exponent, at most 31.
        max_exp: u32,
        /// One weight per exponent.
        weights: Vec<u32>,
    },
    /// Sizes of GPUs, each with its weight.
    Explicit(Vec<(u32, u32)>),
}

impl SizeDist {
    /// Checks that a size can be drawn: exponents in order and at most
    /// 31, one weight per exponent, no size of no GPUs, and a weight
    /// that is not zero.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Unsatisfiable`] saying which of those fails.
    pub fn check(&self) -> Result<()> {
        let refuse = |why: String| Err(TestkitError::Unsatisfiable(format!("size: {why}")));
        match self {
            Self::Pow2 {
                min_exp,
                max_exp,
                weights,
            } => {
                if min_exp > max_exp || *max_exp > 31 {
                    return refuse(format!("exponents {min_exp} to {max_exp}"));
                }
                if weights.len() != (max_exp - min_exp + 1) as usize {
                    return refuse(format!(
                        "{} weights for {} exponents",
                        weights.len(),
                        max_exp - min_exp + 1
                    ));
                }
                if weights.iter().all(|weight| *weight == 0) {
                    return refuse("every weight is zero".into());
                }
            }
            Self::Explicit(sizes) => {
                if sizes.iter().any(|(gpus, weight)| *gpus == 0 && *weight > 0) {
                    return refuse("a size of no GPUs".into());
                }
                if sizes.iter().all(|(_, weight)| *weight == 0) {
                    return refuse("every weight is zero".into());
                }
            }
        }
        Ok(())
    }

    /// A size drawn from the distribution.
    pub fn sample(&self, rng: &mut Rng) -> u32 {
        match self {
            Self::Pow2 {
                min_exp, weights, ..
            } => {
                let exponents: Vec<(u32, u32)> =
                    (*min_exp..).zip(weights.iter().copied()).collect();
                1 << rng.weighted(&exponents).copied().unwrap_or(*min_exp)
            }
            Self::Explicit(sizes) => rng.weighted(sizes).copied().unwrap_or(1),
        }
    }
}

/// What an inference service asks for. A field left out of what is
/// read is its default; a field that is not one is refused.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InferenceDist {
    /// The fewest and the most replicas.
    pub replicas: (u32, u32),
    /// The GPUs a replica may have, tensor parallel; those an NVLink
    /// domain cannot hold are passed over.
    pub tp_choices: Vec<u32>,
}

impl Default for InferenceDist {
    fn default() -> Self {
        Self {
            replicas: (1, 8),
            tp_choices: vec![1, 2, 4, 8],
        }
    }
}

/// The workloads [`generate`] draws. A field left out of what is read
/// is its default; a field that is not one is refused.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WorkloadDist {
    /// The share of training gangs, in basis points; the rest are
    /// inference services. Default 7 000.
    pub training_bp: u32,
    /// How many GPUs a training gang asks for. Default: 1 to 64 GPUs,
    /// the smaller more often.
    pub size: SizeDist,
    /// How long a training gang expects to run. Default one minute to
    /// a day. Inference services run until they are stopped.
    pub runtime_ms: LogUniform,
    /// The priority classes, by name, with their weights. Default the
    /// standard tenancy's `low`, `normal` and `high`, 2:6:2.
    pub priority_mix: Vec<(String, u32)>,
    /// The queues, by ID, with their weights. Default the standard
    /// tenancy's three queues, alike.
    pub queue_mix: Vec<(String, u32)>,
    /// What an inference service asks for.
    pub inference: InferenceDist,
    /// The share of training gangs that ask for spares, one for every
    /// 64 GPUs, in basis points. Default 1 000.
    pub spares_bp: u32,
}

impl Default for WorkloadDist {
    fn default() -> Self {
        Self {
            training_bp: 7_000,
            size: SizeDist::Pow2 {
                min_exp: 0,
                max_exp: 6,
                weights: vec![20, 20, 20, 15, 12, 8, 5],
            },
            runtime_ms: LogUniform::new(60_000, 24 * 60 * 60 * 1_000),
            priority_mix: vec![("low".into(), 2), ("normal".into(), 6), ("high".into(), 2)],
            queue_mix: vec![
                ("research-batch".into(), 1),
                ("research-prod".into(), 1),
                ("platform".into(), 1),
            ],
            inference: InferenceDist::default(),
            spares_bp: 1_000,
        }
    }
}

/// What workloads are made for: the tenancy of a cluster, the cluster's
/// GPUs, and the factory that numbers them.
///
/// Workloads are named `w-{root seed:x}-{n}`, `n` counted from zero
/// over every workload the context makes, so that two calls of
/// [`generate`] on one context never make the same ID.
#[derive(Clone, Debug)]
pub struct WorkloadCtx {
    factory: WorkloadFactory,
    tenants: Vec<Tenant>,
    queues: Vec<Queue>,
    classes: Vec<PriorityClass>,
    model: GpuModel,
    gpus_per_nvlink_domain: u32,
    cluster_gpus: u32,
    now: Timestamp,
}

impl WorkloadCtx {
    /// The context of `topology` shared out as `tenancy` says, its
    /// queues' quotas in the cluster's own GPUs, with the root seed of
    /// `config`.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Unsatisfiable`] if the cluster has no GPU.
    pub fn new(config: &GenConfig, topology: &Topology, tenancy: TenancyPreset) -> Result<Self> {
        let model = main_model(topology)
            .ok_or_else(|| TestkitError::Unsatisfiable("the cluster has no GPU".into()))?;
        let gpus = u32::try_from(topology.gpu_count()).unwrap_or(u32::MAX);
        Ok(Self::of(
            config,
            topology,
            tenancy.tenants(),
            tenancy.queues(&model, gpus),
            tenancy.classes(),
            model,
        ))
    }

    /// The context of `topology` shared out among the `tenants`,
    /// `queues` and `classes` given, with the root seed of `config`:
    /// for a tenancy that is none of the presets. The workloads ask
    /// for the model most of the cluster's GPUs are.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Unsatisfiable`] if the cluster has no GPU or
    /// there is no queue.
    pub fn from_parts(
        config: &GenConfig,
        topology: &Topology,
        tenants: Vec<Tenant>,
        queues: Vec<Queue>,
        classes: Vec<PriorityClass>,
    ) -> Result<Self> {
        let model = main_model(topology)
            .ok_or_else(|| TestkitError::Unsatisfiable("the cluster has no GPU".into()))?;
        if queues.is_empty() {
            return Err(TestkitError::Unsatisfiable(
                "the tenancy has no queue".into(),
            ));
        }
        Ok(Self::of(config, topology, tenants, queues, classes, model))
    }

    /// The context of the tenancy of `bundle` on `topology`, its
    /// cluster.
    #[must_use]
    pub fn from_bundle(config: &GenConfig, bundle: &BootstrapBundle, topology: &Topology) -> Self {
        Self::of(
            config,
            topology,
            bundle.tenants.clone(),
            bundle.queues.clone(),
            bundle.classes.clone(),
            bundle.cluster.gpu_model(),
        )
    }

    fn of(
        config: &GenConfig,
        topology: &Topology,
        tenants: Vec<Tenant>,
        queues: Vec<Queue>,
        classes: Vec<PriorityClass>,
        model: GpuModel,
    ) -> Self {
        let per_node = topology
            .nodes()
            .map(|node| node.gpus().len() as u32)
            .max()
            .unwrap_or(1);
        Self {
            factory: WorkloadFactory::for_cluster(
                queues.clone(),
                model.clone(),
                per_node,
                config.seed.get(),
            ),
            tenants,
            queues,
            classes,
            model,
            gpus_per_nvlink_domain: largest_nvlink_domain(topology),
            cluster_gpus: u32::try_from(topology.gpu_count()).unwrap_or(u32::MAX),
            now: Timestamp::UNIX_EPOCH,
        }
    }

    /// The workloads made from now on say they were submitted at
    /// `now`.
    pub fn at(&mut self, now: Timestamp) -> &mut Self {
        self.now = now;
        self.factory.at(now);
        self
    }

    /// How many workloads the context has made.
    #[must_use]
    pub fn made(&self) -> u64 {
        self.factory.made()
    }

    /// The registries admission checks a workload of the context
    /// against.
    ///
    /// # Panics
    ///
    /// If the tenancy does not make registries, which a preset's does.
    #[must_use]
    pub fn registries(&self) -> (PriorityRegistry, QueueRegistry) {
        (
            PriorityRegistry::new(self.classes.clone()).expect("the classes make a registry"),
            QueueRegistry::new(self.queues.clone(), self.tenants.clone())
                .expect("the queues make a registry"),
        )
    }

    /// The tenants.
    #[must_use]
    pub fn tenants(&self) -> &[Tenant] {
        &self.tenants
    }

    /// The queues.
    #[must_use]
    pub fn queues(&self) -> &[Queue] {
        &self.queues
    }

    /// The priority classes.
    #[must_use]
    pub fn classes(&self) -> &[PriorityClass] {
        &self.classes
    }

    /// The GPU model of the cluster: the one most of its GPUs are of.
    #[must_use]
    pub fn model(&self) -> &GpuModel {
        &self.model
    }

    /// The GPUs of the largest NVLink domain.
    #[must_use]
    pub fn gpus_per_nvlink_domain(&self) -> u32 {
        self.gpus_per_nvlink_domain
    }

    /// The GPUs of the cluster.
    #[must_use]
    pub fn cluster_gpus(&self) -> u32 {
        self.cluster_gpus
    }

    /// Chooses the queue and class of the next workload.
    fn select_queue(&mut self, queue: &str, class: &str) -> Result<()> {
        self.factory.use_queue(queue)?.use_class(class)?;
        Ok(())
    }

    /// The class named `wanted` if `queue` allows it, or else the one
    /// `queue` allows that `pick` prefers.
    fn class_for(
        &self,
        queue: &Queue,
        wanted: &str,
        pick: impl Fn(&[&PriorityClass]) -> Option<usize>,
    ) -> Result<String> {
        let allowed: Vec<&PriorityClass> = self
            .classes
            .iter()
            .filter(|class| queue.allows(&class.name))
            .collect();
        if let Some(class) = allowed.iter().find(|class| class.name.as_str() == wanted) {
            return Ok(class.name.to_string());
        }
        pick(&allowed)
            .map(|index| allowed[index].name.to_string())
            .ok_or_else(|| {
                TestkitError::Unsatisfiable(format!("queue {} allows no class", queue.id()))
            })
    }
}

/// The largest power of two that is at most `most` and divides `gpus`.
fn group_for(gpus: u32, most: u32) -> u32 {
    let mut group = 1;
    while group * 2 <= most && gpus.is_multiple_of(group * 2) {
        group *= 2;
    }
    group
}

/// The shape of a training gang of `gpus` GPUs on a cluster whose
/// NVLink domains hold `gpus_per_nvlink_domain`:
///
/// * `tp` is the largest power of two that divides `gpus` and is at
///   most eight and at most an NVLink domain;
/// * `pp` is one of 1, 2, 4 and 8 that divides what is left, drawn at
///   random;
/// * `dp` is what is left after that; `ep` and `cp` are 1.
///
/// A gang of no GPUs is taken as one of one.
pub fn shape_for(gpus: u32, gpus_per_nvlink_domain: u32, rng: &mut Rng) -> ParallelismShape {
    let gpus = gpus.max(1);
    let tp = group_for(gpus, gpus_per_nvlink_domain.clamp(1, 8));
    let rest = gpus / tp;
    let stages: Vec<u32> = [1, 2, 4, 8]
        .into_iter()
        .filter(|pp| rest.is_multiple_of(*pp))
        .collect();
    let pp = *rng.pick(&stages).unwrap_or(&1);
    ParallelismShape::new(tp, pp, rest / pp, 1, 1).expect("a product of its divisors")
}

/// The traffic of `shape`: an entry for every dimension whose degree
/// is above one, from the table in the
/// [module documentation](self#traffic).
#[must_use]
pub fn comm_profile_for(shape: &ParallelismShape) -> CommProfile {
    let shards = u64::from(shape.tp()) * u64::from(shape.pp());
    let entries = ParallelDim::ALL
        .into_iter()
        .filter(|dim| shape.degree(*dim) > 1)
        .map(|dim| {
            let (collective, bytes_per_step) = match dim {
                ParallelDim::Tensor => (Collective::AllReduce, 256 << 20),
                ParallelDim::Pipeline => (Collective::PointToPoint, 64 << 20),
                ParallelDim::Data => (Collective::AllReduce, (8_u64 << 30) / shards),
                ParallelDim::Expert => (Collective::AllToAll, 512 << 20),
                ParallelDim::Context => (Collective::AllGather, 128 << 20),
            };
            (
                dim,
                CommEntry {
                    collective,
                    bytes_per_step,
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    CommProfile::new(entries)
}

/// A training gang of `shape`, with its traffic.
fn gang_role(shape: ParallelismShape) -> Result<RoleSet> {
    let gpus = shape.world_size();
    Ok(RoleSet::new(
        "worker",
        gpus / shape.tp(),
        shape.tp(),
        Some(shape),
        Some(comm_profile_for(&shape)),
    )?)
}

/// The lifecycle of a training gang expected to run `runtime_ms`.
fn training_lifecycle(runtime_ms: u64) -> Result<LifecyclePolicy> {
    Ok(LifecyclePolicy::new(
        true,
        CHECKPOINT_GRACE,
        None,
        None,
        Some(DurationMs::from_millis(runtime_ms)),
    )?)
}

/// Checks `dist` against `ctx`: what it names exists, and every queue
/// it may choose allows every class it may choose.
fn check(dist: &WorkloadDist, ctx: &WorkloadCtx) -> Result<()> {
    let refuse = |why: String| Err(TestkitError::Unsatisfiable(why));
    dist.size.check()?;
    if dist.training_bp > FULL_BP || dist.spares_bp > FULL_BP {
        return refuse("a share above 10 000 basis points".into());
    }
    let (lo, hi) = dist.inference.replicas;
    if dist.training_bp < FULL_BP && (lo == 0 || lo > hi || dist.inference.tp_choices.is_empty()) {
        return refuse(format!(
            "inference: replicas {lo} to {hi}, tp from {:?}",
            dist.inference.tp_choices
        ));
    }
    if dist.inference.tp_choices.contains(&0) {
        return refuse("inference: a replica of no GPUs".into());
    }
    let chosen = |mix: &[(String, u32)]| -> Vec<String> {
        mix.iter()
            .filter(|(_, weight)| *weight > 0)
            .map(|(name, _)| name.clone())
            .collect()
    };
    let queues = chosen(&dist.queue_mix);
    let classes = chosen(&dist.priority_mix);
    if queues.is_empty() || classes.is_empty() {
        return refuse("no queue or no class has a weight".into());
    }
    for name in &queues {
        let Some(queue) = ctx.queues.iter().find(|queue| queue.id().as_str() == name) else {
            return refuse(format!("there is no queue {name}"));
        };
        for class in &classes {
            if !queue.allows(&class.parse()?) {
                return refuse(format!("queue {name} does not allow class {class}"));
            }
        }
    }
    for class in &classes {
        if !ctx.classes.iter().any(|known| known.name.as_str() == class) {
            return refuse(format!("there is no class {class}"));
        }
    }
    Ok(())
}

/// `n` workloads drawn from `dist`, for `ctx`.
///
/// Each one, in this order of draws: a queue and a class from the
/// mixes; whether it is a training gang; then, for a gang, its size,
/// its [shape](shape_for) and [traffic](comm_profile_for), whether it
/// asks for spares, and its runtime; for an inference service, its
/// replicas and their tensor parallelism. A service may be resized to
/// twice its replicas.
///
/// # Errors
///
/// [`TestkitError::Unsatisfiable`] if `dist` names a queue or class
/// `ctx` does not have, a queue does not allow a class, a weight list
/// is all zero, or a size or share is impossible. Nothing is made then.
pub fn generate(
    dist: &WorkloadDist,
    ctx: &mut WorkloadCtx,
    rng: &mut Rng,
    n: usize,
) -> Result<Vec<Workload>> {
    check(dist, ctx)?;
    let domain = ctx.gpus_per_nvlink_domain;
    let tp_choices: Vec<u32> = {
        let fitting: Vec<u32> = dist
            .inference
            .tp_choices
            .iter()
            .copied()
            .filter(|tp| *tp <= domain)
            .collect();
        if fitting.is_empty() {
            vec![1]
        } else {
            fitting
        }
    };
    let mut made = Vec::with_capacity(n);
    for _ in 0..n {
        let queue = rng.weighted(&dist.queue_mix).cloned().expect("checked");
        let class = rng.weighted(&dist.priority_mix).cloned().expect("checked");
        ctx.select_queue(&queue, &class)?;
        let workload = if rng.bernoulli_bp(dist.training_bp) {
            let gpus = dist.size.sample(rng);
            let shape = shape_for(gpus, domain, rng);
            let spares = if rng.bernoulli_bp(dist.spares_bp) {
                SparePolicy::new(Some(ONE_PER_64))?
            } else {
                SparePolicy::NONE
            };
            let runtime = dist.runtime_ms.sample(rng).max(1);
            ctx.factory.custom(
                WorkloadKind::Training,
                gang_role(shape)?,
                spares,
                training_lifecycle(runtime)?,
            )?
        } else {
            let (lo, hi) = dist.inference.replicas;
            let replicas = rng.range_inclusive_u32(lo, hi);
            let tp = *rng.pick(&tp_choices).expect("there is a choice");
            let shape = ParallelismShape::new(tp, 1, 1, 1, 1)?;
            let servers = RoleSet::new(
                "server",
                replicas,
                tp,
                Some(shape),
                Some(comm_profile_for(&shape)),
            )?;
            let lifecycle = LifecyclePolicy::new(
                true,
                CHECKPOINT_GRACE,
                Some(1),
                Some(replicas.saturating_mul(2)),
                None,
            )?;
            ctx.factory.custom(
                WorkloadKind::Inference,
                servers,
                SparePolicy::NONE,
                lifecycle,
            )?
        };
        made.push(workload);
    }
    Ok(made)
}

/// The class of `queue` of the highest value it allows.
fn highest(classes: &[&PriorityClass]) -> Option<usize> {
    (0..classes.len()).max_by_key(|index| (classes[*index].value, std::cmp::Reverse(*index)))
}

/// The class of `queue` nearest the middle of those it allows.
fn middle(classes: &[&PriorityClass]) -> Option<usize> {
    let mut order: Vec<usize> = (0..classes.len()).collect();
    order.sort_by_key(|index| classes[*index].value);
    order.get(order.len() / 2).copied()
}

/// The first queue of `ctx`, and its class named `wanted` or the one
/// `pick` prefers.
fn first_queue(
    ctx: &mut WorkloadCtx,
    wanted: &str,
    pick: impl Fn(&[&PriorityClass]) -> Option<usize>,
) -> Result<()> {
    let queue = ctx
        .queues
        .first()
        .cloned()
        .ok_or_else(|| TestkitError::Unsatisfiable("the tenancy has no queue".into()))?;
    let class = ctx.class_for(&queue, wanted, pick)?;
    ctx.select_queue(queue.id().as_str(), &class)
}

/// The first queue of `ctx` that can hold `gpus` GPUs of the cluster's
/// model — by its own guarantee and what the other queues of its
/// cohort can lend it — or, if none can, the first queue; and its
/// class named `wanted` or the one `pick` prefers.
///
/// A gang handed to a queue that can never hold it waits for its
/// quota for ever, whatever the scheduler does about anything else.
fn roomy_queue(
    ctx: &mut WorkloadCtx,
    gpus: u32,
    wanted: &str,
    pick: impl Fn(&[&PriorityClass]) -> Option<usize>,
) -> Result<()> {
    let model = ctx.model.clone();
    let reach = |queue: &Queue| -> u64 {
        let own = u64::from(queue.quota().guaranteed_for(&model));
        let lent: u64 = match queue.cohort() {
            None => 0,
            Some(cohort) => ctx
                .queues
                .iter()
                .filter(|other| other.id() != queue.id() && other.cohort() == Some(cohort))
                .map(|other| u64::from(other.quota().guaranteed_for(&model)))
                .sum(),
        };
        (own + lent).min(u64::from(queue.quota().limit_for(&model)))
    };
    let queue = ctx
        .queues
        .iter()
        .find(|queue| reach(queue) >= u64::from(gpus))
        .or(ctx.queues.first())
        .cloned()
        .ok_or_else(|| TestkitError::Unsatisfiable("the tenancy has no queue".into()))?;
    let class = ctx.class_for(&queue, wanted, pick)?;
    ctx.select_queue(queue.id().as_str(), &class)
}

/// A set that fragments a cluster and then needs it whole: a
/// single-GPU job for every NVLink domain of `topology`, in the
/// context's first queue at its lowest class and running for a day,
/// and then one gang of tensor groups as large as an NVLink domain,
/// over half the domains, at the middle class of the first queue
/// whose quota can hold it.
///
/// A scheduler that scatters the small jobs one to a domain has no
/// whole domain left for the gang; one that packs them leaves half the
/// cluster whole.
///
/// # Errors
///
/// [`TestkitError::Unsatisfiable`] if the tenancy has no queue or its
/// first queue allows no class.
pub fn fragmentation_trap(ctx: &mut WorkloadCtx, topology: &Topology) -> Result<Vec<Workload>> {
    let domains = topology
        .domains_at(topsched_model::topology::TopologyLevel::NvlinkDomain)
        .len()
        .max(1) as u32;
    let domain_size = largest_nvlink_domain(topology);
    let lowest = |classes: &[&PriorityClass]| {
        (0..classes.len()).min_by_key(|index| (classes[*index].value, *index))
    };
    let mut set = Vec::new();
    first_queue(ctx, "low", lowest)?;
    for _ in 0..domains {
        let single = ParallelismShape::new(1, 1, 1, 1, 1)?;
        set.push(ctx.factory.custom(
            WorkloadKind::Training,
            gang_role(single)?,
            SparePolicy::NONE,
            training_lifecycle(24 * 60 * 60 * 1_000)?,
        )?);
    }
    let replicas = (domains / 2).max(1);
    let shape = ParallelismShape::new(domain_size, 1, replicas, 1, 1)?;
    roomy_queue(ctx, shape.world_size(), "normal", middle)?;
    set.push(ctx.factory.custom(
        WorkloadKind::Training,
        gang_role(shape)?,
        SparePolicy::NONE,
        training_lifecycle(60 * 60 * 1_000)?,
    )?);
    Ok(set)
}

/// A set that starves a large gang: one gang of half the cluster,
/// whole NVLink domains of it, at the middle class of the first queue
/// whose quota can hold it, and `small` jobs of one or two GPUs at the
/// highest class of the context's first queue, handed in one every 30
/// seconds from the context's time on and each running five minutes.
///
/// A scheduler that always admits the higher class first never finds
/// half the cluster free for the gang, unless it reserves room for it.
///
/// # Errors
///
/// As [`fragmentation_trap`].
pub fn starvation_trap(
    ctx: &mut WorkloadCtx,
    topology: &Topology,
    small: u32,
) -> Result<Vec<Workload>> {
    let start = ctx.now;
    let domain_size = largest_nvlink_domain(topology);
    let domains = (u32::try_from(topology.gpu_count()).unwrap_or(u32::MAX) / domain_size).max(2);
    let tp = group_for(domain_size, 8.min(domain_size));
    let mut set = Vec::new();
    let gang = ParallelismShape::new(tp, 1, (domains / 2) * domain_size / tp, 1, 1)?;
    roomy_queue(ctx, gang.world_size(), "normal", middle)?;
    set.push(ctx.factory.custom(
        WorkloadKind::Training,
        gang_role(gang)?,
        SparePolicy::NONE,
        training_lifecycle(4 * 60 * 60 * 1_000)?,
    )?);
    first_queue(ctx, "high", highest)?;
    for n in 0..small {
        ctx.at(Timestamp::from_millis(
            start.as_millis() + u64::from(n) * 30_000,
        ));
        let gpus = 1 + n % 2;
        let shape = ParallelismShape::new(gpus.min(domain_size), 1, 1, 1, 1)?;
        let shape = if shape.world_size() == gpus {
            shape
        } else {
            ParallelismShape::new(1, 1, gpus, 1, 1)?
        };
        set.push(ctx.factory.custom(
            WorkloadKind::Training,
            gang_role(shape)?,
            SparePolicy::NONE,
            training_lifecycle(5 * 60 * 1_000)?,
        )?);
    }
    ctx.at(start);
    Ok(set)
}

/// A storm on the quota: every queue of the context hands in, at once,
/// gangs of up to 64 GPUs that together ask for exactly its limit of
/// the cluster's GPU model, at the middle class it allows, each running
/// an hour.
///
/// # Errors
///
/// [`TestkitError::Unsatisfiable`] if a queue allows no class.
pub fn quota_storm(ctx: &mut WorkloadCtx) -> Result<Vec<Workload>> {
    let queues = ctx.queues.clone();
    let domain = ctx.gpus_per_nvlink_domain;
    let mut set = Vec::new();
    for queue in &queues {
        let class = ctx.class_for(queue, "normal", middle)?;
        ctx.select_queue(queue.id().as_str(), &class)?;
        let mut left = queue.quota().limit_for(&ctx.model);
        while left > 0 {
            let gpus = left.min(64);
            let tp = group_for(gpus, domain.clamp(1, 8));
            let shape = ParallelismShape::new(tp, 1, gpus / tp, 1, 1)?;
            set.push(ctx.factory.custom(
                WorkloadKind::Training,
                gang_role(shape)?,
                SparePolicy::NONE,
                training_lifecycle(60 * 60 * 1_000)?,
            )?);
            left -= gpus;
        }
    }
    Ok(set)
}

/// The GPU models a set of workloads asks for by name.
#[must_use]
pub fn models_asked(workloads: &[Workload]) -> BTreeSet<GpuModel> {
    workloads
        .iter()
        .filter_map(|workload| match workload.constraints().gpu() {
            topsched_model::constraints::GpuSelector::Model(model) => Some(model.clone()),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seed::Seed;

    #[test]
    fn a_shape_fills_its_gpus_tensor_parallel_within_a_domain() {
        let mut rng = Rng::new(Seed::new(1));
        for (gpus, domain, tp) in [
            (16, 8, 8),
            (12, 8, 4),
            (13, 8, 1),
            (64, 4, 4),
            (8, 72, 8),
            (6, 1, 1),
        ] {
            for _ in 0..20 {
                let shape = shape_for(gpus, domain, &mut rng);
                assert_eq!(shape.world_size(), gpus, "{gpus} on {domain}");
                assert_eq!(shape.tp(), tp, "{gpus} on {domain}");
                assert!([1, 2, 4, 8].contains(&shape.pp()));
                assert_eq!((shape.ep(), shape.cp()), (1, 1));
            }
        }
        assert!(shape_for(0, 8, &mut rng).is_single_gpu());
    }

    #[test]
    fn traffic_is_the_tables() {
        let shape = ParallelismShape::new(8, 2, 4, 1, 1).unwrap();
        let profile = comm_profile_for(&shape);
        let entry = |dim| {
            profile
                .get(dim)
                .map(|entry| (entry.collective, entry.bytes_per_step))
        };
        assert_eq!(
            entry(ParallelDim::Tensor),
            Some((Collective::AllReduce, 268_435_456))
        );
        assert_eq!(
            entry(ParallelDim::Pipeline),
            Some((Collective::PointToPoint, 67_108_864))
        );
        assert_eq!(
            entry(ParallelDim::Data),
            Some((Collective::AllReduce, 536_870_912))
        );
        assert_eq!(entry(ParallelDim::Expert), None);
        assert!(
            comm_profile_for(&ParallelismShape::new(1, 1, 1, 1, 1).unwrap())
                .entries()
                .is_empty()
        );
    }

    #[test]
    fn sizes_are_drawn_as_their_weights_say() {
        let mut rng = Rng::new(Seed::new(2));
        let pow2 = SizeDist::Pow2 {
            min_exp: 2,
            max_exp: 4,
            weights: vec![1, 0, 3],
        };
        let mut counts = BTreeMap::new();
        for _ in 0..4_000 {
            *counts.entry(pow2.sample(&mut rng)).or_insert(0_u32) += 1;
        }
        assert_eq!(counts.keys().copied().collect::<Vec<_>>(), [4, 16]);
        assert!((850..=1_150).contains(&counts[&4]), "{counts:?}");
        let explicit = SizeDist::Explicit(vec![(3, 1), (100, 0)]);
        assert_eq!(explicit.sample(&mut rng), 3);
        assert!(SizeDist::Pow2 {
            min_exp: 3,
            max_exp: 2,
            weights: vec![]
        }
        .check()
        .is_err());
        assert!(SizeDist::Pow2 {
            min_exp: 0,
            max_exp: 2,
            weights: vec![1]
        }
        .check()
        .is_err());
        assert!(SizeDist::Explicit(vec![(0, 1)]).check().is_err());
        assert!(SizeDist::Explicit(vec![(4, 0)]).check().is_err());
    }
}
