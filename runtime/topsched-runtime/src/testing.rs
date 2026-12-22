//! Fixtures for tests of the runtime layer: clusters, tenants and
//! workloads that are the same every time they are made.
//!
//! | Item | What it is |
//! | --- | --- |
//! | [`ClusterPreset`] | Five clusters, from 16 GPUs to 20 480. |
//! | [`TenancyPreset`] | Two tenants, two projects, three queues and three priority classes. |
//! | [`BootstrapBundle`] | A cluster, its tenancy and a policy: everything a bootstrap writes. |
//! | [`WorkloadFactory`] | Workloads for a bundle, by hand or at random from a [`WorkloadMix`]. |
//!
//! The stand-in for the world outside the scheduler,
//! [`AutoAgent`], is re-exported here from
//! [`embedded::agent`](crate::embedded::agent).
//!
//! # Determinism
//!
//! Nothing here reads a clock or a source of randomness. A preset is
//! the same value every time; a factory made with a seed hands out the
//! same workloads, with the same IDs, in the same order, for ever and
//! on every platform. Its randomness is a
//! [`SplitMix64`] of its own.
//!
//! ```
//! use topsched_runtime::prelude::*;
//! use topsched_runtime::testing::{
//!     BootstrapBundle, ClusterPreset, TenancyPreset, WorkloadFactory, WorkloadMix,
//! };
//!
//! let bundle = BootstrapBundle::new(
//!     ClusterPreset::Tiny,
//!     TenancyPreset::Standard,
//!     PolicyConfig::default(),
//! );
//! let store = MemoryStore::default();
//! bundle.apply(&store).unwrap();
//!
//! let mut factory = WorkloadFactory::new(&bundle, 7);
//! let first = factory.training(4, 2, 1, None).unwrap();
//! assert_eq!(first.id().as_str(), "w-7-0");
//! let second = factory.random(WorkloadMix::default());
//! assert_eq!(second.id().as_str(), "w-7-1");
//! // The same seed, the same workloads.
//! let mut again = WorkloadFactory::new(&bundle, 7);
//! assert_eq!(again.training(4, 2, 1, None).unwrap(), first);
//! assert_eq!(again.random(WorkloadMix::default()), second);
//! ```

use std::collections::BTreeMap;

use topsched_api::service::BootstrapRequest;
use topsched_engine::lifecycle_driver::BootstrapReport;
use topsched_engine::topsched_core::cycle::rng::{DetRng, SplitMix64};
use topsched_engine::topsched_core::model::error::ModelError;
use topsched_engine::topsched_core::model::tenancy::Project;
use topsched_engine::topsched_core::prelude::{
    Constraints, DurationMs, GpuModel, GpuSelector, LifecyclePolicy, ParallelismShape,
    PolicyConfig, Preferences, PriorityClass, PriorityClassName, Queue, Quota, RoleSet,
    SparePolicy, Tenant, Timestamp, Workload, WorkloadKind,
};
use topsched_engine::topsched_core::topology::generators::{
    FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};
use topsched_engine::topsched_core::topology::TopologySpec;
use topsched_engine::EngineError;
use topsched_store::KvStore;

pub use crate::embedded::agent::{AgentBehaviour, AgentEvent, AutoAgent, DelayRange};

// ---------------------------------------------------------------------
// Clusters
// ---------------------------------------------------------------------

/// A cluster to test on.
///
/// Written in a file by its name in kebab case: `tiny`, `hgx-su`,
/// `nvl72-su`, `nvl72-two`, `hgx-large`.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum ClusterPreset {
    /// A fat tree of arity 4: 16 nodes of one H100 each.
    Tiny,
    /// One scalable unit of an HGX SuperPOD: 32 nodes of eight H100s,
    /// 256 GPUs.
    HgxSu,
    /// One scalable unit of NVL72 racks: 8 racks of 72 GB200s, 576
    /// GPUs.
    Nvl72Su,
    /// Two scalable units of NVL72 racks, under a core tier: 1 152
    /// GPUs.
    Nvl72Two,
    /// Eighty scalable units of an HGX SuperPOD: 20 480 H100s.
    HgxLarge,
}

impl ClusterPreset {
    /// Every preset, smallest first.
    pub const ALL: [Self; 5] = [
        Self::Tiny,
        Self::HgxSu,
        Self::Nvl72Su,
        Self::Nvl72Two,
        Self::HgxLarge,
    ];

    /// The cluster, as the specification a bootstrap takes.
    #[must_use]
    pub fn topology_spec(self) -> TopologySpec {
        let generator = match self {
            Self::Tiny => GeneratorSpec::FatTree(FatTreeParams {
                k: 4,
                ..FatTreeParams::default()
            }),
            Self::HgxSu => GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
                num_sus: 1,
                ..HgxSuperpodParams::default()
            }),
            Self::Nvl72Su => GeneratorSpec::Nvl72Su(Nvl72SuParams {
                num_sus: 1,
                ..Nvl72SuParams::default()
            }),
            Self::Nvl72Two => GeneratorSpec::Nvl72Su(Nvl72SuParams {
                num_sus: 2,
                ..Nvl72SuParams::default()
            }),
            Self::HgxLarge => GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
                num_sus: 80,
                ..HgxSuperpodParams::default()
            }),
        };
        TopologySpec::Generated { generator }
    }

    /// The model of the cluster's GPUs: every preset has one.
    #[must_use]
    pub fn gpu_model(self) -> GpuModel {
        match self {
            Self::Tiny | Self::HgxSu | Self::HgxLarge => GpuModel::H100Sxm,
            Self::Nvl72Su | Self::Nvl72Two => GpuModel::Gb200,
        }
    }

    /// How many GPUs the cluster has.
    #[must_use]
    pub fn gpu_count(self) -> u32 {
        match self {
            Self::Tiny => 16,
            Self::HgxSu => 256,
            Self::Nvl72Su => 576,
            Self::Nvl72Two => 1_152,
            Self::HgxLarge => 20_480,
        }
    }

    /// The most GPUs one node of the cluster has: what a replica that
    /// must stay on a node can be given.
    #[must_use]
    pub fn gpus_per_node(self) -> u32 {
        match self {
            Self::Tiny => 1,
            Self::HgxSu | Self::HgxLarge => 8,
            Self::Nvl72Su | Self::Nvl72Two => 4,
        }
    }
}

// ---------------------------------------------------------------------
// Tenancy
// ---------------------------------------------------------------------

/// Who uses a cluster, and how its GPUs are shared out.
///
/// Written in a file by its name in kebab case: `standard`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum TenancyPreset {
    /// The standard set:
    ///
    /// * the tenants `acme` and `globex`;
    /// * the projects `research` of `acme` and `platform` of `globex`;
    /// * the queues `research-batch` (weight 1) and `research-prod`
    ///   (weight 2) of `acme`'s `research`, both in the cohort
    ///   `research`, and `platform` (weight 4) of `globex`'s
    ///   `platform`, in none;
    /// * the priority classes `low` (10), `normal` (100) and `high`
    ///   (1 000). All but `high` can be preempted; only `high`
    ///   preempts.
    ///
    /// Each queue is guaranteed its weight's share of the cluster,
    /// sevenths rounded down, and may use all of it.
    #[default]
    Standard,
}

/// The names of the standard priority classes, least first.
pub const STANDARD_CLASSES: [&str; 3] = ["low", "normal", "high"];

/// The standard queues: ID, tenant, project, weight and cohort.
const STANDARD_QUEUES: [(&str, &str, &str, u32, Option<&str>); 3] = [
    ("research-batch", "acme", "research", 1, Some("research")),
    ("research-prod", "acme", "research", 2, Some("research")),
    ("platform", "globex", "platform", 4, None),
];

/// A name the fixtures spell themselves.
fn name<T: std::str::FromStr>(text: &str) -> T
where
    T::Err: std::fmt::Debug,
{
    text.parse().expect("the fixtures' names are valid")
}

impl TenancyPreset {
    /// The tenants.
    #[must_use]
    pub fn tenants(self) -> Vec<Tenant> {
        vec![
            Tenant {
                id: name("acme"),
                display_name: "ACME".into(),
            },
            Tenant {
                id: name("globex"),
                display_name: "Globex".into(),
            },
        ]
    }

    /// The projects.
    #[must_use]
    pub fn projects(self) -> Vec<Project> {
        vec![
            Project {
                id: name("research"),
                tenant: name("acme"),
            },
            Project {
                id: name("platform"),
                tenant: name("globex"),
            },
        ]
    }

    /// The priority classes, least first.
    #[must_use]
    pub fn classes(self) -> Vec<PriorityClass> {
        [
            ("low", 10, false),
            ("normal", 100, false),
            ("high", 1_000, true),
        ]
        .into_iter()
        .map(|(class, value, can_preempt)| PriorityClass {
            name: name(class),
            value,
            preemptible: !can_preempt,
            can_preempt,
        })
        .collect()
    }

    /// The queues, for a cluster of `gpus` GPUs of `model`.
    #[must_use]
    pub fn queues(self, model: &GpuModel, gpus: u32) -> Vec<Queue> {
        let weights: u64 = STANDARD_QUEUES.iter().map(|queue| u64::from(queue.3)).sum();
        STANDARD_QUEUES
            .into_iter()
            .map(|(id, tenant, project, weight, cohort)| {
                let share = u64::from(gpus) * u64::from(weight) / weights;
                let guaranteed = u32::try_from(share).unwrap_or(gpus);
                let quota = Quota::new(
                    BTreeMap::from([(model.clone(), guaranteed)]),
                    BTreeMap::from([(model.clone(), gpus)]),
                )
                .expect("a share of the cluster is within the cluster");
                Queue::new(
                    name(id),
                    name(tenant),
                    name(project),
                    weight,
                    quota,
                    STANDARD_CLASSES.map(name).to_vec(),
                    cohort.map(str::to_owned),
                )
                .expect("the standard queues are valid")
            })
            .collect()
    }
}

// ---------------------------------------------------------------------
// The bundle
// ---------------------------------------------------------------------

/// Everything a bootstrap writes: a cluster, its tenancy and a policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootstrapBundle {
    /// The cluster the rest was made for.
    pub cluster: ClusterPreset,
    /// The cluster, as a specification.
    pub topology: TopologySpec,
    /// The tenants.
    pub tenants: Vec<Tenant>,
    /// Their projects.
    pub projects: Vec<Project>,
    /// The queues, with quotas in the cluster's GPUs.
    pub queues: Vec<Queue>,
    /// The priority classes.
    pub classes: Vec<PriorityClass>,
    /// The policy cycles decide by.
    pub policy: PolicyConfig,
}

impl BootstrapBundle {
    /// The bundle of `cluster` shared out as `tenancy` says, decided
    /// on by `policy`.
    #[must_use]
    pub fn new(cluster: ClusterPreset, tenancy: TenancyPreset, policy: PolicyConfig) -> Self {
        Self {
            cluster,
            topology: cluster.topology_spec(),
            tenants: tenancy.tenants(),
            projects: tenancy.projects(),
            queues: tenancy.queues(&cluster.gpu_model(), cluster.gpu_count()),
            classes: tenancy.classes(),
            policy,
        }
    }

    /// The standard tenancy on `cluster`, under the default policy.
    #[must_use]
    pub fn standard(cluster: ClusterPreset) -> Self {
        Self::new(cluster, TenancyPreset::Standard, PolicyConfig::default())
    }

    /// Bootstraps `store` with the bundle, as the engine's
    /// [`bootstrap`](topsched_engine::bootstrap) does: nothing that is
    /// there already is overwritten, and a second call writes nothing.
    ///
    /// # Errors
    ///
    /// As [`bootstrap`](topsched_engine::bootstrap).
    pub fn apply<S: KvStore + ?Sized>(&self, store: &S) -> Result<BootstrapReport, EngineError> {
        topsched_engine::bootstrap(
            store,
            &self.topology,
            &self.tenants,
            &self.queues,
            &self.classes,
            &self.policy,
        )
    }

    /// The bundle as the request the API's `Bootstrap` call takes, for
    /// [`RuntimeClient::bootstrap`](crate::client::RuntimeClient::bootstrap).
    ///
    /// # Errors
    ///
    /// [`EngineError::Bootstrap`] if the policy cannot be written as
    /// TOML.
    pub fn request(&self) -> Result<BootstrapRequest, EngineError> {
        let policy_toml = toml::to_string(&self.policy).map_err(|error| {
            EngineError::Bootstrap(format!("policy {}: {error}", self.policy.label()))
        })?;
        Ok(BootstrapRequest {
            topology: self.topology.clone(),
            tenants: self.tenants.clone(),
            projects: self.projects.clone(),
            queues: self.queues.clone(),
            classes: self.classes.clone(),
            policy_toml,
        })
    }
}

// ---------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------

/// What [`WorkloadFactory::random`] draws from.
///
/// Every number is a weight, not a percentage: a kind, a size or a
/// class is drawn as often as its weight is of the sum of its
/// siblings'. A distribution whose weights are all zero is its first
/// entry, always.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkloadMix {
    /// The share of training gangs. Default 70.
    pub training: u32,
    /// The share of inference services. Default 30.
    pub inference: u32,
    /// How many GPUs a workload asks for: sizes and their weights. A
    /// size of zero counts as one. Default: 1, 2, 4, 8 and 16 GPUs,
    /// the small ones most often.
    pub sizes: Vec<(u32, u32)>,
    /// The priority classes, as weights of `low`, `normal` and `high`.
    /// Default 20, 60 and 20.
    pub priorities: [u32; 3],
    /// How long a training gang expects to run, at least and at most,
    /// in milliseconds. Default 5 to 60 seconds.
    pub runtime_ms: (u64, u64),
}

impl Default for WorkloadMix {
    fn default() -> Self {
        Self {
            training: 70,
            inference: 30,
            sizes: vec![(1, 25), (2, 25), (4, 20), (8, 20), (16, 10)],
            priorities: [20, 60, 20],
            runtime_ms: (5_000, 60_000),
        }
    }
}

/// The index drawn from `weights`; zero if they are all zero or there
/// are none.
fn draw(rng: &mut SplitMix64, weights: impl Iterator<Item = u32> + Clone) -> usize {
    let total: u64 = weights.clone().map(u64::from).sum();
    if total == 0 {
        return 0;
    }
    let mut at = rng.below(total);
    for (index, weight) in weights.enumerate() {
        let weight = u64::from(weight);
        if at < weight {
            return index;
        }
        at -= weight;
    }
    0
}

/// Makes workloads for the cluster and the queues of a
/// [`BootstrapBundle`]. See the [module documentation](self).
///
/// The workloads it makes by hand, with
/// [`training`](Self::training) and [`inference`](Self::inference), go
/// to the queue and priority class last chosen with
/// [`use_queue`](Self::use_queue) and [`use_class`](Self::use_class):
/// at first the bundle's first queue and the class `normal`, or the
/// queue's first if it has no such class. Those it makes at
/// [`random`](Self::random) choose for themselves.
#[derive(Clone, Debug)]
pub struct WorkloadFactory {
    seed: u64,
    made: u64,
    rng: SplitMix64,
    model: GpuModel,
    per_node: u32,
    targets: Vec<Queue>,
    queue: usize,
    class: PriorityClassName,
    now: Timestamp,
}

impl WorkloadFactory {
    /// A factory for `bundle`, seeded with `seed`.
    ///
    /// # Panics
    ///
    /// If the bundle has no queue.
    #[must_use]
    pub fn new(bundle: &BootstrapBundle, seed: u64) -> Self {
        Self::for_cluster(
            bundle.queues.clone(),
            bundle.cluster.gpu_model(),
            bundle.cluster.gpus_per_node(),
            seed,
        )
    }

    /// A factory for the `queues` of a cluster of `model` GPUs, at most
    /// `gpus_per_node` to a node, seeded with `seed`: for a cluster
    /// that is none of the [presets](ClusterPreset).
    ///
    /// # Panics
    ///
    /// If there is no queue.
    #[must_use]
    pub fn for_cluster(queues: Vec<Queue>, model: GpuModel, gpus_per_node: u32, seed: u64) -> Self {
        let targets = queues;
        let first = targets.first().expect("a factory needs a queue");
        let normal: PriorityClassName = name("normal");
        let class = if first.allows(&normal) {
            normal
        } else {
            first.allowed_priority_classes()[0].clone()
        };
        Self {
            seed,
            made: 0,
            rng: SplitMix64::for_stream(seed, "workload-factory"),
            model,
            per_node: gpus_per_node.max(1),
            targets,
            queue: 0,
            class,
            now: Timestamp::UNIX_EPOCH,
        }
    }

    /// The seed the factory was made with.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// How many workloads the factory has made.
    #[must_use]
    pub fn made(&self) -> u64 {
        self.made
    }

    /// The workloads made from now on say they were submitted at
    /// `now`. At first, time zero.
    pub fn at(&mut self, now: Timestamp) -> &mut Self {
        self.now = now;
        self
    }

    /// The workloads made by hand from now on go to `queue`.
    ///
    /// # Errors
    ///
    /// [`ModelError::Inconsistent`] if the bundle has no such queue.
    pub fn use_queue(&mut self, queue: &str) -> Result<&mut Self, ModelError> {
        let found = self
            .targets
            .iter()
            .position(|target| target.id().as_str() == queue);
        match found {
            Some(index) => {
                self.queue = index;
                Ok(self)
            }
            None => Err(ModelError::Inconsistent {
                reason: format!("the bundle has no queue {queue}"),
            }),
        }
    }

    /// The workloads made by hand from now on have the priority class
    /// `class`.
    ///
    /// # Errors
    ///
    /// As parsing a [`PriorityClassName`], if `class` is no name.
    pub fn use_class(&mut self, class: &str) -> Result<&mut Self, ModelError> {
        self.class = class.parse()?;
        Ok(self)
    }

    /// A workload of one role set, under the next ID:
    /// `w-{seed:x}-{n}`, with `n` counted from zero. A workload that
    /// cannot be made uses up no number.
    fn make(
        &mut self,
        queue: usize,
        class: PriorityClassName,
        kind: WorkloadKind,
        role_set: RoleSet,
        spares: SparePolicy,
        lifecycle: LifecyclePolicy,
    ) -> Result<Workload, ModelError> {
        let target = self.targets[queue].clone();
        let workload = Workload::new(
            name(&format!("w-{:x}-{}", self.seed, self.made)),
            target.tenant().clone(),
            target.project().clone(),
            target.id().clone(),
            class,
            kind,
            vec![role_set],
            Constraints::for_gpu(GpuSelector::Model(self.model.clone())),
            Preferences::default(),
            spares,
            lifecycle,
            self.now,
        )?;
        self.made += 1;
        Ok(workload)
    }

    fn training_in(
        &mut self,
        queue: usize,
        class: PriorityClassName,
        gpus: u32,
        tp: u32,
        pp: u32,
        runtime: Option<DurationMs>,
    ) -> Result<Workload, ModelError> {
        let group = tp.checked_mul(pp).filter(|group| *group > 0);
        let dp = match group {
            Some(group) if gpus > 0 && gpus.is_multiple_of(group) => gpus / group,
            _ => {
                return Err(ModelError::InvalidShape {
                    reason: format!(
                        "{gpus} GPUs are not a whole number of groups of tp {tp} x pp {pp}"
                    ),
                })
            }
        };
        let shape = ParallelismShape::new(tp, pp, dp, 1, 1)?;
        let workers = RoleSet::new("worker", gpus / tp, tp, Some(shape), None)?;
        let lifecycle =
            LifecyclePolicy::new(true, DurationMs::from_millis(1_000), None, None, runtime)?;
        self.make(
            queue,
            class,
            WorkloadKind::Training,
            workers,
            SparePolicy::NONE,
            lifecycle,
        )
    }

    fn inference_in(
        &mut self,
        queue: usize,
        class: PriorityClassName,
        replicas: u32,
        tp: u32,
    ) -> Result<Workload, ModelError> {
        let shape = ParallelismShape::new(tp, 1, 1, 1, 1)?;
        let servers = RoleSet::new("server", replicas, tp, Some(shape), None)?;
        let lifecycle =
            LifecyclePolicy::new(true, DurationMs::from_millis(1_000), None, None, None)?;
        self.make(
            queue,
            class,
            WorkloadKind::Inference,
            servers,
            SparePolicy::NONE,
            lifecycle,
        )
    }

    /// A training gang of `gpus` GPUs: workers of `tp` GPUs each,
    /// tensor parallel within a worker, `pp` of them a pipeline, and
    /// as many pipelines side by side, data parallel, as `gpus` makes.
    /// It expects to run for `runtime`, if that is given, and can be
    /// preempted.
    ///
    /// # Errors
    ///
    /// [`ModelError::InvalidShape`] unless `gpus` is a multiple of
    /// `tp × pp`, and whatever [`Workload::new`] refuses.
    pub fn training(
        &mut self,
        gpus: u32,
        tp: u32,
        pp: u32,
        runtime: Option<DurationMs>,
    ) -> Result<Workload, ModelError> {
        self.training_in(self.queue, self.class.clone(), gpus, tp, pp, runtime)
    }

    /// An inference service of `replicas` copies of a model, each on
    /// `tp` GPUs, tensor parallel. It runs until it is withdrawn or
    /// preempted.
    ///
    /// # Errors
    ///
    /// Whatever [`Workload::new`] refuses: no replicas, no GPUs.
    pub fn inference(&mut self, replicas: u32, tp: u32) -> Result<Workload, ModelError> {
        self.inference_in(self.queue, self.class.clone(), replicas, tp)
    }

    /// A workload of `kind` made of the one role set `role_set`, with
    /// the spare and lifecycle policies given, in the queue and class
    /// last chosen, under the next ID: for a workload the factory's
    /// own builders do not make, such as one whose traffic is given.
    ///
    /// # Errors
    ///
    /// Whatever [`Workload::new`] refuses: a shape that does not agree
    /// with the role set as `kind` reads it.
    pub fn custom(
        &mut self,
        kind: WorkloadKind,
        role_set: RoleSet,
        spares: SparePolicy,
        lifecycle: LifecyclePolicy,
    ) -> Result<Workload, ModelError> {
        self.make(
            self.queue,
            self.class.clone(),
            kind,
            role_set,
            spares,
            lifecycle,
        )
    }

    /// A workload drawn from `mix`: its kind, its size and its
    /// priority class as the mix weighs them, and its queue any of the
    /// bundle's, each as often as the others.
    ///
    /// A workload of `n` GPUs is made of groups of the largest power
    /// of two that divides `n` and fits on one node of the cluster,
    /// eight at most: the workers of a training gang, the replicas of
    /// an inference service.
    #[must_use]
    pub fn random(&mut self, mix: WorkloadMix) -> Workload {
        let training = draw(&mut self.rng, [mix.training, mix.inference].into_iter()) == 0;
        let size = mix
            .sizes
            .get(draw(&mut self.rng, mix.sizes.iter().map(|size| size.1)))
            .map_or(1, |size| size.0.max(1));
        let queue = self.rng.below(self.targets.len() as u64) as usize;
        let allowed = self.targets[queue].clone();
        let drawn: PriorityClassName =
            name(STANDARD_CLASSES[draw(&mut self.rng, mix.priorities.into_iter())]);
        let class = if allowed.allows(&drawn) {
            drawn
        } else {
            allowed.allowed_priority_classes()[0].clone()
        };
        let (least, most) = (mix.runtime_ms.0, mix.runtime_ms.1.max(mix.runtime_ms.0));
        let runtime = least + self.rng.below(most - least + 1);

        // The largest power of two that divides the size, fits a node
        // and is at most eight.
        let mut group = 1;
        while group * 2 <= self.per_node.min(8) && size.is_multiple_of(group * 2) {
            group *= 2;
        }
        let made = if training {
            self.training_in(
                queue,
                class,
                size,
                group,
                1,
                Some(DurationMs::from_millis(runtime)),
            )
        } else {
            self.inference_in(queue, class, size / group, group)
        };
        made.expect("a group divides its size, and neither is zero")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_engine::topsched_core::topology::loader::from_spec;
    use topsched_engine::{CollectingSink, EngineConfig, EngineCore};
    use topsched_store::MemoryStore;

    fn bundle(cluster: ClusterPreset) -> BootstrapBundle {
        BootstrapBundle::standard(cluster)
    }

    #[test]
    fn the_small_presets_are_the_clusters_they_say() {
        for preset in [
            ClusterPreset::Tiny,
            ClusterPreset::HgxSu,
            ClusterPreset::Nvl72Su,
            ClusterPreset::Nvl72Two,
        ] {
            let topology = from_spec(&preset.topology_spec()).unwrap();
            assert_eq!(
                topology.gpu_count() as u32,
                preset.gpu_count(),
                "{preset:?}"
            );
            let models: Vec<_> = topsched_engine::lifecycle_driver::cluster_models(&topology)
                .into_iter()
                .collect();
            assert_eq!(models, [preset.gpu_model()], "{preset:?}");
            assert_eq!(
                topology.gpu_count() / topology.node_count(),
                preset.gpus_per_node() as usize,
                "{preset:?}"
            );
        }
        assert_eq!(ClusterPreset::ALL.len(), 5);
        assert_eq!(ClusterPreset::HgxLarge.gpu_count(), 80 * 32 * 8);
    }

    #[test]
    fn the_standard_tenancy_is_two_tenants_two_projects_three_queues_and_three_classes() {
        let bundle = bundle(ClusterPreset::HgxSu);
        assert_eq!(bundle.tenants.len(), 2);
        assert_eq!(bundle.projects.len(), 2);
        assert_eq!(bundle.classes.len(), 3);
        let weights: Vec<u32> = bundle.queues.iter().map(Queue::fair_share_weight).collect();
        assert_eq!(weights, [1, 2, 4]);
        let cohorts: Vec<Option<&str>> = bundle.queues.iter().map(Queue::cohort).collect();
        assert_eq!(cohorts, [Some("research"), Some("research"), None]);
        // Shares of 256 in sevenths, rounded down; the whole cluster
        // at most.
        let model = GpuModel::H100Sxm;
        let guaranteed: Vec<u32> = bundle
            .queues
            .iter()
            .map(|queue| queue.quota().guaranteed_for(&model))
            .collect();
        assert_eq!(guaranteed, [36, 73, 146]);
        assert!(guaranteed.iter().sum::<u32>() <= 256);
        for queue in &bundle.queues {
            assert_eq!(queue.quota().limit_for(&model), 256);
            // Every queue's project is one of the projects, and its
            // tenant's.
            assert!(
                bundle
                    .projects
                    .iter()
                    .any(|project| &project.id == queue.project()
                        && &project.tenant == queue.tenant())
            );
        }
        // Classes in rising order; only the highest preempts.
        let values: Vec<i32> = bundle.classes.iter().map(|class| class.value).collect();
        assert_eq!(values, [10, 100, 1_000]);
        assert!(bundle.classes[2].can_preempt && !bundle.classes[2].preemptible);
        assert!(bundle.classes[..2]
            .iter()
            .all(|class| class.preemptible && !class.can_preempt));
    }

    #[test]
    fn a_bundle_bootstraps_a_store_once_and_an_engine_opens_on_it() {
        for preset in [
            ClusterPreset::Tiny,
            ClusterPreset::HgxSu,
            ClusterPreset::Nvl72Su,
            ClusterPreset::Nvl72Two,
        ] {
            let bundle = bundle(preset);
            let store = std::sync::Arc::new(MemoryStore::default());
            let first = bundle.apply(&*store).unwrap();
            assert!(!first.was_bootstrapped(), "{preset:?}");
            let second = bundle.apply(&*store).unwrap();
            assert!(second.was_bootstrapped() && second.differing.is_empty());
            let engine = EngineCore::open(
                EngineConfig::default(),
                store,
                std::sync::Arc::new(CollectingSink::new()),
            )
            .unwrap();
            assert_eq!(
                engine.mirror().topology.gpu_count() as u32,
                preset.gpu_count()
            );
            assert_eq!(engine.mirror().policy, bundle.policy);
        }
    }

    #[test]
    fn a_bundle_is_the_request_the_api_takes() {
        let bundle = bundle(ClusterPreset::Tiny);
        let request = bundle.request().unwrap();
        assert_eq!(request.topology, bundle.topology);
        assert_eq!(request.queues, bundle.queues);
        assert_eq!(request.projects, bundle.projects);
        // The policy comes back out of its TOML as it went in.
        let policy: PolicyConfig = toml::from_str(&request.policy_toml).unwrap();
        assert_eq!(policy, bundle.policy);
    }

    #[test]
    fn ids_are_the_seed_in_hex_and_a_count_from_zero() {
        let bundle = bundle(ClusterPreset::HgxSu);
        let mut factory = WorkloadFactory::new(&bundle, 0xbeef);
        let mut ids = Vec::new();
        for _ in 0..3 {
            ids.push(factory.training(8, 8, 1, None).unwrap().id().to_string());
        }
        for _ in 0..2 {
            ids.push(factory.inference(2, 1).unwrap().id().to_string());
        }
        for _ in 0..2 {
            ids.push(factory.random(WorkloadMix::default()).id().to_string());
        }
        assert_eq!(
            ids,
            ["w-beef-0", "w-beef-1", "w-beef-2", "w-beef-3", "w-beef-4", "w-beef-5", "w-beef-6"]
        );
        assert_eq!(factory.made(), 7);
        // A workload that cannot be made uses up no number.
        assert!(factory.training(10, 4, 1, None).is_err());
        assert!(factory.inference(0, 1).is_err());
        assert_eq!(
            factory.training(4, 4, 1, None).unwrap().id().as_str(),
            "w-beef-7"
        );
    }

    #[test]
    fn a_training_gang_has_the_shape_asked_for() {
        let bundle = bundle(ClusterPreset::HgxSu);
        let mut factory = WorkloadFactory::new(&bundle, 1);
        let runtime = DurationMs::from_millis(30_000);
        let gang = factory.training(32, 4, 2, Some(runtime)).unwrap();
        assert_eq!(gang.kind(), WorkloadKind::Training);
        assert_eq!(gang.total_gpus(), 32);
        let workers = &gang.role_sets()[0];
        assert_eq!((workers.replicas(), workers.gpus_per_replica()), (8, 4));
        let shape = workers.shape().unwrap();
        assert_eq!((shape.tp(), shape.pp(), shape.dp()), (4, 2, 4));
        assert_eq!(gang.lifecycle().expected_runtime(), Some(runtime));
        assert_eq!(gang.queue().as_str(), "research-batch");
        assert_eq!(gang.priority_class().as_str(), "normal");

        let service = factory.inference(3, 2).unwrap();
        assert_eq!(service.kind(), WorkloadKind::Inference);
        let servers = &service.role_sets()[0];
        assert_eq!((servers.replicas(), servers.gpus_per_replica()), (3, 2));
        assert_eq!(service.lifecycle().expected_runtime(), None);

        factory
            .use_queue("platform")
            .unwrap()
            .use_class("high")
            .unwrap();
        let other = factory
            .at(Timestamp::from_millis(5))
            .inference(1, 1)
            .unwrap();
        assert_eq!(other.queue().as_str(), "platform");
        assert_eq!(other.tenant().as_str(), "globex");
        assert_eq!(other.priority_class().as_str(), "high");
        assert_eq!(other.submitted_at(), Timestamp::from_millis(5));
        assert!(factory.use_queue("nowhere").is_err());
    }

    #[test]
    fn the_same_seed_makes_the_same_workloads_and_another_seed_others() {
        let bundle = bundle(ClusterPreset::HgxSu);
        let run = |seed: u64| -> Vec<Workload> {
            let mut factory = WorkloadFactory::new(&bundle, seed);
            (0..200)
                .map(|_| factory.random(WorkloadMix::default()))
                .collect()
        };
        let (first, second, other) = (run(42), run(42), run(43));
        assert_eq!(first, second);
        // Byte for byte, as they are stored.
        let bytes = |workloads: &[Workload]| serde_json::to_vec(workloads).unwrap();
        assert_eq!(bytes(&first), bytes(&second));
        let hashes = |workloads: &[Workload]| -> Vec<u64> {
            workloads.iter().map(Workload::spec_hash).collect()
        };
        assert_ne!(hashes(&first), hashes(&other));
    }

    #[test]
    fn a_mix_is_drawn_from_as_it_weighs() {
        let bundle = bundle(ClusterPreset::HgxSu);
        let mut factory = WorkloadFactory::new(&bundle, 9);
        let mix = WorkloadMix::default();
        let drawn: Vec<Workload> = (0..4_000).map(|_| factory.random(mix.clone())).collect();

        let share = |count: usize| count as f64 / drawn.len() as f64;
        let training = drawn
            .iter()
            .filter(|workload| workload.kind() == WorkloadKind::Training)
            .count();
        assert!((share(training) - 0.7).abs() < 0.04, "{training} training");
        for (index, class) in STANDARD_CLASSES.iter().enumerate() {
            let count = drawn
                .iter()
                .filter(|workload| workload.priority_class().as_str() == *class)
                .count();
            let expected = f64::from(mix.priorities[index]) / 100.0;
            assert!((share(count) - expected).abs() < 0.04, "{count} {class}");
        }
        for (size, weight) in &mix.sizes {
            let count = drawn
                .iter()
                .filter(|workload| workload.total_gpus() == *size)
                .count();
            assert!(
                (share(count) - f64::from(*weight) / 100.0).abs() < 0.04,
                "{count} of {size} GPUs"
            );
        }
        for queue in &bundle.queues {
            let count = drawn
                .iter()
                .filter(|workload| workload.queue() == queue.id())
                .count();
            assert!(
                (share(count) - 1.0 / 3.0).abs() < 0.04,
                "{count} in {}",
                queue.id()
            );
        }
        // Every one is what the mix allows, and fits a node.
        for workload in &drawn {
            let set = &workload.role_sets()[0];
            assert!(set.gpus_per_replica() <= 8);
            assert!(mix.sizes.iter().any(|size| size.0 == workload.total_gpus()));
            if let Some(runtime) = workload.lifecycle().expected_runtime() {
                assert!((5_000..=60_000).contains(&runtime.as_millis()));
            }
        }
    }

    #[test]
    fn a_mix_of_nothing_and_of_one_thing() {
        let bundle = bundle(ClusterPreset::Tiny);
        let mut factory = WorkloadFactory::new(&bundle, 3);
        // All weights zero: the first of each; no sizes: one GPU.
        let nothing = WorkloadMix {
            training: 0,
            inference: 0,
            sizes: Vec::new(),
            priorities: [0, 0, 0],
            runtime_ms: (10, 5),
        };
        let workload = factory.random(nothing);
        assert_eq!(workload.kind(), WorkloadKind::Training);
        assert_eq!(workload.total_gpus(), 1);
        assert_eq!(workload.priority_class().as_str(), "low");
        assert_eq!(
            workload.lifecycle().expected_runtime(),
            Some(DurationMs::from_millis(10))
        );
        // Only inference, only six GPUs, on a cluster of one GPU a
        // node: six replicas of one.
        let services = WorkloadMix {
            training: 0,
            inference: 1,
            sizes: vec![(6, 1), (0, 0)],
            priorities: [0, 0, 1],
            runtime_ms: (0, 0),
        };
        for _ in 0..50 {
            let workload = factory.random(services.clone());
            assert_eq!(workload.kind(), WorkloadKind::Inference);
            let set = &workload.role_sets()[0];
            assert_eq!((set.replicas(), set.gpus_per_replica()), (6, 1));
            assert_eq!(workload.priority_class().as_str(), "high");
        }
    }

    #[test]
    fn what_a_factory_makes_the_engine_takes() {
        let bundle = bundle(ClusterPreset::HgxSu);
        let store = std::sync::Arc::new(MemoryStore::default());
        bundle.apply(&*store).unwrap();
        let engine = EngineCore::open(
            EngineConfig::default(),
            store.clone(),
            std::sync::Arc::new(CollectingSink::new()),
        )
        .unwrap();
        let mut factory = WorkloadFactory::new(&bundle, 11);
        for _ in 0..100 {
            let workload = factory.random(WorkloadMix::default());
            topsched_engine::submit_workload(
                &*store,
                engine.mirror(),
                workload,
                Timestamp::from_millis(1),
            )
            .unwrap();
        }
    }
}
