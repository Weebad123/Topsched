//! `workload.proto`: shapes, constraints and preferences, workloads, and
//! the tenants, projects, queues and priority classes they belong to.
//!
//! # What has a default
//!
//! A workload's preferences, spare policy and lifecycle policy may be
//! left out: the core's defaults stand in. The way back writes all three
//! out, so that a client reads what is in force without knowing the
//! defaults.

use std::collections::{BTreeMap, BTreeSet};

use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, PlacementBias, Preferences,
    SparePolicy,
};
use topsched_model::gpu::{GpuModel, GpuSlice, MigProfile};
use topsched_model::ids::{DomainId, DurationMs, PlaneId, Timestamp};
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::tenancy::{PriorityClass, Project, Queue, Quota, Tenant};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};

use super::{
    core_enum, list, model_error, name_id, opt_core_enum, req, sorted_unique, unit_enum, By,
};
use crate::error::{ConvertError, ConvertResult, ConvertResultExt};
use crate::v1;

// ---------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------

impl From<&ParallelismShape> for v1::ParallelismShape {
    fn from(shape: &ParallelismShape) -> Self {
        Self {
            tp: shape.tp(),
            pp: shape.pp(),
            dp: shape.dp(),
            ep: shape.ep(),
            cp: shape.cp(),
        }
    }
}

impl TryFrom<v1::ParallelismShape> for ParallelismShape {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At the degree that is zero; at the shape as a whole for an `ep`
    /// that does not divide `dp`, or a world size that overflows.
    fn try_from(shape: v1::ParallelismShape) -> ConvertResult<Self> {
        Self::new(shape.tp, shape.pp, shape.dp, shape.ep, shape.cp).map_err(|source| {
            model_error(
                source,
                "",
                &[
                    ("tp", "tp"),
                    ("pp", "pp"),
                    ("dp", "dp"),
                    ("ep", "ep"),
                    ("cp", "cp"),
                ],
            )
        })
    }
}

unit_enum!(ParallelDim {
    Tensor => Tensor,
    Pipeline => Pipeline,
    Data => Data,
    Expert => Expert,
    Context => Context,
});

unit_enum!(Collective {
    AllReduce => AllReduce,
    AllGather => AllGather,
    ReduceScatter => ReduceScatter,
    AllToAll => AllToAll,
    PointToPoint => PointToPoint,
});

impl From<&CommProfile> for v1::CommProfile {
    fn from(profile: &CommProfile) -> Self {
        Self {
            entries: profile
                .entries()
                .iter()
                .map(|(dim, entry)| v1::CommEntry {
                    dim: v1::ParallelDim::from(*dim).into(),
                    collective: v1::Collective::from(entry.collective).into(),
                    bytes_per_step: entry.bytes_per_step,
                })
                .collect(),
        }
    }
}

impl TryFrom<v1::CommProfile> for CommProfile {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `entries[i].dim` or `entries[i].collective` for an enum that
    /// is unknown or unspecified, and at `entries[i]` for entries out of
    /// the order of their dimensions, or a dimension twice.
    fn try_from(profile: v1::CommProfile) -> ConvertResult<Self> {
        let entries = list(profile.entries, "entries", |entry| {
            let dim: ParallelDim = core_enum::<v1::ParallelDim, _>(entry.dim, "dim")?;
            let collective = core_enum::<v1::Collective, _>(entry.collective, "collective")?;
            Ok((
                dim,
                CommEntry {
                    collective,
                    bytes_per_step: entry.bytes_per_step,
                },
            ))
        })?;
        sorted_unique(
            &entries,
            |(dim, _)| By(*dim, v1::ParallelDim::from(*dim).as_str_name()),
            "entries",
        )?;
        Ok(Self::new(entries.into_iter().collect()))
    }
}

// ---------------------------------------------------------------------
// Constraints and preferences
// ---------------------------------------------------------------------

impl From<&GpuSelector> for v1::GpuSelector {
    fn from(selector: &GpuSelector) -> Self {
        use v1::gpu_selector::Kind;
        Self {
            kind: Some(match selector {
                GpuSelector::Model(model) => Kind::Model(model.into()),
                GpuSelector::AnyOf(models) => Kind::AnyOf(v1::GpuModelSet {
                    models: models.iter().map(Into::into).collect(),
                }),
                GpuSelector::MinMemory { mib } => Kind::MinMemoryMib(*mib),
            }),
        }
    }
}

impl TryFrom<v1::GpuSelector> for GpuSelector {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if nothing is set; at `model`
    /// for a model that does not convert; at `any_of.models[i]` for one
    /// that does not, or that is out of the order models sort in, or
    /// there twice.
    fn try_from(selector: v1::GpuSelector) -> ConvertResult<Self> {
        use v1::gpu_selector::Kind;
        Ok(match req(selector.kind, "kind")? {
            Kind::Model(model) => Self::Model(GpuModel::try_from(model).at("model")?),
            Kind::AnyOf(set) => {
                let models: ConvertResult<BTreeSet<GpuModel>> = (|| {
                    let models = list(set.models, "models", GpuModel::try_from)?;
                    sorted_unique(&models, |model| model, "models")?;
                    Ok(models.into_iter().collect())
                })();
                Self::AnyOf(models.at("any_of")?)
            }
            Kind::MinMemoryMib(mib) => Self::MinMemory { mib },
        })
    }
}

impl From<&GpuSlice> for v1::GpuSlice {
    fn from(slice: &GpuSlice) -> Self {
        use v1::gpu_slice::Kind;
        Self {
            kind: Some(match slice {
                GpuSlice::Whole => Kind::Whole(v1::gpu_slice::Whole {}),
                GpuSlice::Mig(profile) => Kind::Mig(profile.into()),
            }),
        }
    }
}

impl TryFrom<v1::GpuSlice> for GpuSlice {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if nothing is set, and the
    /// errors of a MIG profile under `mig`.
    fn try_from(slice: v1::GpuSlice) -> ConvertResult<Self> {
        use v1::gpu_slice::Kind;
        Ok(match req(slice.kind, "kind")? {
            Kind::Whole(v1::gpu_slice::Whole {}) => Self::Whole,
            Kind::Mig(profile) => Self::Mig(MigProfile::try_from(profile).at("mig")?),
        })
    }
}

impl From<&DomainSelector> for v1::DomainSelector {
    fn from(selector: &DomainSelector) -> Self {
        use v1::domain_selector::Kind;
        Self {
            kind: Some(match selector {
                DomainSelector::ById(id) => Kind::ById(id.get()),
                DomainSelector::ByLabel { level, key, value } => Kind::ByLabel(v1::LabelSelector {
                    level: v1::TopologyLevel::from(*level).into(),
                    key: key.clone(),
                    value: value.clone(),
                }),
            }),
        }
    }
}

impl TryFrom<v1::DomainSelector> for DomainSelector {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if nothing is set, and at
    /// `by_label.level` for a level that is unknown or unspecified.
    fn try_from(selector: v1::DomainSelector) -> ConvertResult<Self> {
        use v1::domain_selector::Kind;
        Ok(match req(selector.kind, "kind")? {
            Kind::ById(id) => Self::ById(DomainId::new(id)),
            Kind::ByLabel(label) => Self::ByLabel {
                level: core_enum::<v1::TopologyLevel, _>(label.level, "level").at("by_label")?,
                key: label.key,
                value: label.value,
            },
        })
    }
}

unit_enum!(IsolationLevel {
    Shared => Shared,
    ExclusiveNode => ExclusiveNode,
    ExclusiveNvlinkDomain => ExclusiveNvlinkDomain,
});

/// The selectors of a field that the schema says is sorted, each once.
fn sorted_selectors(
    selectors: Vec<v1::DomainSelector>,
    path: &str,
) -> ConvertResult<Vec<DomainSelector>> {
    let selectors = list(selectors, path, DomainSelector::try_from)?;
    sorted_unique(&selectors, |selector| selector, path)?;
    Ok(selectors)
}

impl From<&Constraints> for v1::Constraints {
    fn from(constraints: &Constraints) -> Self {
        Self {
            gpu: Some(constraints.gpu().into()),
            slice: Some(constraints.slice().into()),
            require_domains: constraints
                .require_domains()
                .iter()
                .map(Into::into)
                .collect(),
            forbid_domains: constraints
                .forbid_domains()
                .iter()
                .map(Into::into)
                .collect(),
            plane_id: constraints.plane().map(PlaneId::get),
            isolation: v1::IsolationLevel::from(constraints.isolation()).into(),
            spread_across: constraints
                .spread_across()
                .map(|level| v1::TopologyLevel::from(level).into()),
            min_firmware: constraints.min_firmware().map(str::to_owned),
        }
    }
}

impl TryFrom<v1::Constraints> for Constraints {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `gpu` or `slice` for one that is missing or does not convert;
    /// at `require_domains[i]` or `forbid_domains[i]` for a selector
    /// that does not, is out of order or is there twice; at `isolation`
    /// or `spread_across` for an enum that is unknown or unspecified;
    /// and at the constraints as a whole for a domain both required and
    /// forbidden, or a MIG slice with exclusive isolation.
    fn try_from(constraints: v1::Constraints) -> ConvertResult<Self> {
        let gpu = GpuSelector::try_from(req(constraints.gpu, "gpu")?).at("gpu")?;
        let slice = GpuSlice::try_from(req(constraints.slice, "slice")?).at("slice")?;
        let require_domains = sorted_selectors(constraints.require_domains, "require_domains")?;
        let forbid_domains = sorted_selectors(constraints.forbid_domains, "forbid_domains")?;
        let isolation = core_enum::<v1::IsolationLevel, _>(constraints.isolation, "isolation")?;
        let spread_across: Option<TopologyLevel> =
            opt_core_enum::<v1::TopologyLevel, _>(constraints.spread_across, "spread_across")?;
        let constraints = Self::new(
            gpu,
            slice,
            require_domains,
            forbid_domains,
            constraints.plane_id.map(PlaneId::new),
            isolation,
            spread_across,
            constraints.min_firmware,
        );
        constraints
            .validate()
            .map_err(|source| ConvertError::model("", source))?;
        Ok(constraints)
    }
}

unit_enum!(PlacementBias {
    Pack => Pack,
    Spread => Spread,
});

impl From<&Preferences> for v1::Preferences {
    fn from(preferences: &Preferences) -> Self {
        Self {
            bias: v1::PlacementBias::from(preferences.bias).into(),
            preferred_domains: preferences
                .preferred_domains
                .iter()
                .map(Into::into)
                .collect(),
            max_oversubscribed_crossings: preferences.max_oversubscribed_crossings,
        }
    }
}

impl TryFrom<v1::Preferences> for Preferences {
    type Error = ConvertError;

    /// The preferred domains keep their order, the most preferred first.
    ///
    /// # Errors
    ///
    /// At `bias` for a bias that is unknown or unspecified, and at
    /// `preferred_domains[i]` for a selector that does not convert.
    fn try_from(preferences: v1::Preferences) -> ConvertResult<Self> {
        Ok(Self {
            bias: core_enum::<v1::PlacementBias, _>(preferences.bias, "bias")?,
            preferred_domains: list(
                preferences.preferred_domains,
                "preferred_domains",
                DomainSelector::try_from,
            )?,
            max_oversubscribed_crossings: preferences.max_oversubscribed_crossings,
        })
    }
}

impl From<&SparePolicy> for v1::SparePolicy {
    fn from(policy: &SparePolicy) -> Self {
        let (spares_per, per_gpus) = policy.spares_per_gpus().unzip();
        Self {
            spares_per,
            per_gpus,
        }
    }
}

impl TryFrom<v1::SparePolicy> for SparePolicy {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at the one of `spares_per` and
    /// `per_gpus` that is left out when the other is set; what the core
    /// says of a zero, at the one that is zero.
    fn try_from(policy: v1::SparePolicy) -> ConvertResult<Self> {
        let ratio = match (policy.spares_per, policy.per_gpus) {
            (None, None) => None,
            (Some(spares), Some(gpus)) => Some((spares, gpus)),
            (Some(_), None) => return Err(ConvertError::missing("per_gpus")),
            (None, Some(_)) => return Err(ConvertError::missing("spares_per")),
        };
        Self::new(ratio).map_err(|source| {
            model_error(
                source,
                "",
                &[("spares", "spares_per"), ("gpus", "per_gpus")],
            )
        })
    }
}

impl From<&LifecyclePolicy> for v1::LifecyclePolicy {
    fn from(policy: &LifecyclePolicy) -> Self {
        Self {
            preemptible: policy.preemptible(),
            checkpoint_grace_ms: policy.checkpoint_grace().as_millis(),
            min_replicas: policy.min_replicas(),
            max_replicas: policy.max_replicas(),
            expected_runtime_ms: policy.expected_runtime().map(DurationMs::as_millis),
        }
    }
}

impl TryFrom<v1::LifecyclePolicy> for LifecyclePolicy {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `min_replicas` if it is above `max_replicas`.
    fn try_from(policy: v1::LifecyclePolicy) -> ConvertResult<Self> {
        Self::new(
            policy.preemptible,
            DurationMs::from_millis(policy.checkpoint_grace_ms),
            policy.min_replicas,
            policy.max_replicas,
            policy.expected_runtime_ms.map(DurationMs::from_millis),
        )
        .map_err(|source| model_error(source, "", &[("min_replicas", "min_replicas")]))
    }
}

// ---------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------

unit_enum!(WorkloadKind {
    Training => Training,
    Inference => Inference,
    Batch => Batch,
    Interactive => Interactive,
});

impl From<&RoleSet> for v1::RoleSet {
    fn from(role_set: &RoleSet) -> Self {
        Self {
            name: role_set.name().to_owned(),
            replicas: role_set.replicas(),
            gpus_per_replica: role_set.gpus_per_replica(),
            shape: role_set.shape().map(Into::into),
            comm: role_set.comm().map(Into::into),
        }
    }
}

impl TryFrom<v1::RoleSet> for RoleSet {
    type Error = ConvertError;

    /// # Errors
    ///
    /// The errors of a shape under `shape` and of a profile under
    /// `comm`; at `name`, `replicas` or `gpus_per_replica` for what the
    /// core refuses of them.
    fn try_from(role_set: v1::RoleSet) -> ConvertResult<Self> {
        let shape = role_set
            .shape
            .map(ParallelismShape::try_from)
            .transpose()
            .at("shape")?;
        let comm = role_set
            .comm
            .map(CommProfile::try_from)
            .transpose()
            .at("comm")?;
        Self::new(
            role_set.name,
            role_set.replicas,
            role_set.gpus_per_replica,
            shape,
            comm,
        )
        .map_err(|source| {
            model_error(
                source,
                "",
                &[
                    ("role set", "name"),
                    ("replicas", "replicas"),
                    ("gpus_per_replica", "gpus_per_replica"),
                ],
            )
        })
    }
}

impl From<&Workload> for v1::Workload {
    fn from(workload: &Workload) -> Self {
        Self {
            id: workload.id().as_str().to_owned(),
            tenant_id: workload.tenant().as_str().to_owned(),
            project_id: workload.project().as_str().to_owned(),
            queue_id: workload.queue().as_str().to_owned(),
            priority_class: workload.priority_class().as_str().to_owned(),
            kind: v1::WorkloadKind::from(workload.kind()).into(),
            role_sets: workload.role_sets().iter().map(Into::into).collect(),
            constraints: Some(workload.constraints().into()),
            preferences: Some(workload.preferences().into()),
            spares: Some((&workload.spares()).into()),
            lifecycle: Some(workload.lifecycle().into()),
            submitted_at_ms: workload.submitted_at().as_millis(),
        }
    }
}

impl TryFrom<v1::Workload> for Workload {
    type Error = ConvertError;

    /// Preferences, spares and a lifecycle policy that are left out are
    /// the core's defaults.
    ///
    /// # Errors
    ///
    /// At `id`, `tenant_id`, `project_id`, `queue_id` or
    /// `priority_class` for a name the core refuses; at `kind` for a
    /// kind that is unknown or unspecified; under `role_sets[i]`,
    /// `constraints`, `preferences`, `spares` and `lifecycle` for theirs;
    /// [`ConvertError::Duplicate`] at `role_sets[i].name` for the second
    /// role set of a name; at `role_sets[i].shape` for a shape that does
    /// not fit its role set under the workload's kind; at `role_sets`
    /// for none at all, or more GPUs than the core counts; and at
    /// `constraints` for requirements that contradict each other.
    fn try_from(workload: v1::Workload) -> ConvertResult<Self> {
        let id = name_id(workload.id, "id")?;
        let tenant = name_id(workload.tenant_id, "tenant_id")?;
        let project = name_id(workload.project_id, "project_id")?;
        let queue = name_id(workload.queue_id, "queue_id")?;
        let priority_class = name_id(workload.priority_class, "priority_class")?;
        let kind: WorkloadKind = core_enum::<v1::WorkloadKind, _>(workload.kind, "kind")?;
        let role_sets = list(workload.role_sets, "role_sets", RoleSet::try_from)?;
        // The core checks both of these too, and does not say which role
        // set: say it here.
        for (index, role_set) in role_sets.iter().enumerate() {
            if role_sets[..index]
                .iter()
                .any(|earlier| earlier.name() == role_set.name())
            {
                return Err(ConvertError::Duplicate {
                    path: format!("role_sets[{index}].name"),
                    key: role_set.name().to_owned(),
                });
            }
            role_set
                .validate_for(kind)
                .map_err(|source| ConvertError::model("shape", source))
                .at_index("role_sets", index)?;
        }
        let constraints =
            Constraints::try_from(req(workload.constraints, "constraints")?).at("constraints")?;
        let preferences = workload
            .preferences
            .map(Preferences::try_from)
            .transpose()
            .at("preferences")?
            .unwrap_or_default();
        let spares = workload
            .spares
            .map(SparePolicy::try_from)
            .transpose()
            .at("spares")?
            .unwrap_or_default();
        let lifecycle = workload
            .lifecycle
            .map(LifecyclePolicy::try_from)
            .transpose()
            .at("lifecycle")?
            .unwrap_or_default();
        Self::new(
            id,
            tenant,
            project,
            queue,
            priority_class,
            kind,
            role_sets,
            constraints,
            preferences,
            spares,
            lifecycle,
            Timestamp::from_millis(workload.submitted_at_ms),
        )
        .map_err(|source| {
            model_error(
                source,
                "constraints",
                &[("role_sets", "role_sets"), ("role set", "role_sets")],
            )
        })
    }
}

/// The workload a client submits, taken in at `now`: whatever the client
/// wrote in `submitted_at_ms` is replaced by the server's own clock.
///
/// # Errors
///
/// As `Workload::try_from`.
pub fn workload_from_submission(
    mut workload: v1::Workload,
    now: Timestamp,
) -> ConvertResult<Workload> {
    workload.submitted_at_ms = now.as_millis();
    Workload::try_from(workload)
}

// ---------------------------------------------------------------------
// Tenancy
// ---------------------------------------------------------------------

impl From<&Tenant> for v1::Tenant {
    fn from(tenant: &Tenant) -> Self {
        Self {
            id: tenant.id.as_str().to_owned(),
            display_name: tenant.display_name.clone(),
        }
    }
}

impl TryFrom<v1::Tenant> for Tenant {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `id` for a name the core refuses.
    fn try_from(tenant: v1::Tenant) -> ConvertResult<Self> {
        Ok(Self {
            id: name_id(tenant.id, "id")?,
            display_name: tenant.display_name,
        })
    }
}

impl From<&Project> for v1::Project {
    fn from(project: &Project) -> Self {
        Self {
            id: project.id.as_str().to_owned(),
            tenant_id: project.tenant.as_str().to_owned(),
        }
    }
}

impl TryFrom<v1::Project> for Project {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `id` or `tenant_id` for a name the core refuses.
    fn try_from(project: v1::Project) -> ConvertResult<Self> {
        Ok(Self {
            id: name_id(project.id, "id")?,
            tenant: name_id(project.tenant_id, "tenant_id")?,
        })
    }
}

/// A quota as entries: one per model with a limit, in the order models
/// sort, with the model's guarantee, zero if it has none.
fn quota_to_proto(quota: &Quota) -> Vec<v1::QuotaEntry> {
    quota
        .limit()
        .iter()
        .map(|(model, limit)| v1::QuotaEntry {
            model: Some(model.into()),
            guaranteed: quota.guaranteed_for(model),
            limit: *limit,
        })
        .collect()
}

/// The quota of the entries of the field `path`. A guarantee of zero is
/// no guarantee.
fn quota_from_proto(entries: Vec<v1::QuotaEntry>, path: &str) -> ConvertResult<Quota> {
    let entries = list(entries, path, |entry| {
        let model = GpuModel::try_from(req(entry.model, "model")?).at("model")?;
        // The core's own check, on this entry alone: it says what is
        // wrong, and here is where.
        Quota::new(
            BTreeMap::from([(model.clone(), entry.guaranteed)]),
            BTreeMap::from([(model.clone(), entry.limit)]),
        )
        .map_err(|source| ConvertError::model("guaranteed", source))?;
        Ok((model, entry.guaranteed, entry.limit))
    })?;
    sorted_unique(&entries, |(model, _, _)| model, path)?;
    let mut guaranteed = BTreeMap::new();
    let mut limit = BTreeMap::new();
    for (model, guarantee, most) in entries {
        if guarantee > 0 {
            guaranteed.insert(model.clone(), guarantee);
        }
        limit.insert(model, most);
    }
    Quota::new(guaranteed, limit).map_err(|source| ConvertError::model(path, source))
}

impl From<&Queue> for v1::Queue {
    fn from(queue: &Queue) -> Self {
        Self {
            id: queue.id().as_str().to_owned(),
            tenant_id: queue.tenant().as_str().to_owned(),
            project_id: queue.project().as_str().to_owned(),
            fair_share_weight: queue.fair_share_weight(),
            quota: quota_to_proto(queue.quota()),
            allowed_priority_classes: queue
                .allowed_priority_classes()
                .iter()
                .map(|class| class.as_str().to_owned())
                .collect(),
            cohort: queue.cohort().map(str::to_owned),
        }
    }
}

impl TryFrom<v1::Queue> for Queue {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `id`, `tenant_id`, `project_id`, `cohort` or
    /// `allowed_priority_classes[i]` for a name the core refuses; at
    /// `quota[i].model` for a model that is missing or does not convert,
    /// at `quota[i].guaranteed` for a guarantee above its limit, and at
    /// `quota[i]` for entries out of order or a model twice; at
    /// `allowed_priority_classes[i]` for classes out of order or
    /// repeated, and at `allowed_priority_classes` for none; at
    /// `fair_share_weight` for a weight outside 1 to 10000.
    fn try_from(queue: v1::Queue) -> ConvertResult<Self> {
        let id = name_id(queue.id, "id")?;
        let tenant = name_id(queue.tenant_id, "tenant_id")?;
        let project = name_id(queue.project_id, "project_id")?;
        let quota = quota_from_proto(queue.quota, "quota")?;
        let classes = list(
            queue.allowed_priority_classes,
            "allowed_priority_classes",
            |class| name_id(class, ""),
        )?;
        sorted_unique(&classes, |class| class, "allowed_priority_classes")?;
        Self::new(
            id,
            tenant,
            project,
            queue.fair_share_weight,
            quota,
            classes,
            queue.cohort,
        )
        .map_err(|source| {
            model_error(
                source,
                "",
                &[
                    ("fair_share_weight", "fair_share_weight"),
                    ("allowed_priority_classes", "allowed_priority_classes"),
                    ("PriorityClassName", "allowed_priority_classes"),
                    ("cohort", "cohort"),
                ],
            )
        })
    }
}

impl From<&PriorityClass> for v1::PriorityClass {
    fn from(class: &PriorityClass) -> Self {
        Self {
            name: class.name.as_str().to_owned(),
            value: class.value,
            preemptible: class.preemptible,
            can_preempt: class.can_preempt,
        }
    }
}

impl TryFrom<v1::PriorityClass> for PriorityClass {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `name` for a name the core refuses.
    fn try_from(class: v1::PriorityClass) -> ConvertResult<Self> {
        Ok(Self {
            name: name_id(class.name, "name")?,
            value: class.value,
            preemptible: class.preemptible,
            can_preempt: class.can_preempt,
        })
    }
}
