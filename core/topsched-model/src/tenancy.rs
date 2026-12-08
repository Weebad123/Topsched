//! Who may use the cluster, how much of it, and at what priority.
//!
//! Each type checks only what it can check about itself. Rules that span
//! objects, such as "a queue's project belongs to the queue's tenant" or "a
//! queue names only priority classes that exist", belong to the admission
//! layer, which sees all of them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::gpu::GpuModel;
use crate::ids::{validate_name, PriorityClassName, ProjectId, QueueId, TenantId};
use crate::topology::sorted_unique;

/// A named priority level for workloads.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PriorityClass {
    /// The class name.
    pub name: PriorityClassName,
    /// Priority; higher runs first.
    pub value: i32,
    /// Whether workloads in this class may be preempted.
    pub preemptible: bool,
    /// Whether workloads in this class may preempt others.
    pub can_preempt: bool,
}

/// Lowest accepted [`Queue`] fair-share weight.
pub const MIN_FAIR_SHARE_WEIGHT: u32 = 1;

/// Highest accepted [`Queue`] fair-share weight.
pub const MAX_FAIR_SHARE_WEIGHT: u32 = 10_000;

/// How many GPUs of each model a queue is guaranteed, and may use at most.
///
/// Every guaranteed model also has a limit, and no guarantee exceeds its
/// limit. A model with a limit but no guarantee is guaranteed nothing.
/// A model with no limit may not be used at all.
///
/// Serialized as two lists of `{"model": …, "gpus": n}` entries, because
/// `GpuModel::Other` cannot be a JSON object key.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "QuotaRepr", into = "QuotaRepr")]
pub struct Quota {
    guaranteed: BTreeMap<GpuModel, u32>,
    limit: BTreeMap<GpuModel, u32>,
}

impl Quota {
    /// Creates a quota.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::ConstraintConflict`] if a model is guaranteed
    /// without a limit, or is guaranteed more than its limit.
    pub fn new(
        guaranteed: BTreeMap<GpuModel, u32>,
        limit: BTreeMap<GpuModel, u32>,
    ) -> Result<Self> {
        for (model, &gpus) in &guaranteed {
            match limit.get(model) {
                None => {
                    return Err(ModelError::ConstraintConflict {
                        reason: format!("{model} has a guarantee of {gpus} but no limit"),
                    })
                }
                Some(&max) if gpus > max => {
                    return Err(ModelError::ConstraintConflict {
                        reason: format!(
                            "{model} has a guarantee of {gpus} above its limit of {max}"
                        ),
                    })
                }
                Some(_) => {}
            }
        }
        Ok(Self { guaranteed, limit })
    }

    /// GPUs guaranteed per model.
    #[must_use]
    pub fn guaranteed(&self) -> &BTreeMap<GpuModel, u32> {
        &self.guaranteed
    }

    /// Most GPUs usable per model.
    #[must_use]
    pub fn limit(&self) -> &BTreeMap<GpuModel, u32> {
        &self.limit
    }

    /// GPUs of `model` guaranteed; zero if none.
    #[must_use]
    pub fn guaranteed_for(&self, model: &GpuModel) -> u32 {
        self.guaranteed.get(model).copied().unwrap_or(0)
    }

    /// Most GPUs of `model` usable; zero if the model has no limit.
    #[must_use]
    pub fn limit_for(&self, model: &GpuModel) -> u32 {
        self.limit.get(model).copied().unwrap_or(0)
    }
}

#[derive(Serialize, Deserialize)]
struct QuotaRepr {
    #[serde(default)]
    guaranteed: Vec<QuotaEntry>,
    #[serde(default)]
    limit: Vec<QuotaEntry>,
}

#[derive(Serialize, Deserialize)]
struct QuotaEntry {
    model: GpuModel,
    gpus: u32,
}

fn entries_to_map(entries: Vec<QuotaEntry>) -> Result<BTreeMap<GpuModel, u32>> {
    let mut map = BTreeMap::new();
    for QuotaEntry { model, gpus } in entries {
        if map.contains_key(&model) {
            return Err(ModelError::DuplicateEntry {
                kind: "GpuModel",
                value: model.to_string(),
            });
        }
        map.insert(model, gpus);
    }
    Ok(map)
}

fn map_to_entries(map: BTreeMap<GpuModel, u32>) -> Vec<QuotaEntry> {
    map.into_iter()
        .map(|(model, gpus)| QuotaEntry { model, gpus })
        .collect()
}

impl TryFrom<QuotaRepr> for Quota {
    type Error = ModelError;

    fn try_from(r: QuotaRepr) -> Result<Self> {
        Self::new(entries_to_map(r.guaranteed)?, entries_to_map(r.limit)?)
    }
}

impl From<Quota> for QuotaRepr {
    fn from(q: Quota) -> Self {
        Self {
            guaranteed: map_to_entries(q.guaranteed),
            limit: map_to_entries(q.limit),
        }
    }
}

/// An organization that owns projects and queues.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Tenant {
    /// The tenant's ID.
    pub id: TenantId,
    /// A human-readable name.
    pub display_name: String,
}

/// A unit of work within a tenant.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Project {
    /// The project's ID.
    pub id: ProjectId,
    /// The tenant that owns the project.
    pub tenant: TenantId,
}

/// A scheduling queue: where workloads wait, and what they may consume.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "QueueRepr")]
pub struct Queue {
    id: QueueId,
    tenant: TenantId,
    project: ProjectId,
    fair_share_weight: u32,
    quota: Quota,
    allowed_priority_classes: Vec<PriorityClassName>,
    cohort: Option<String>,
}

impl Queue {
    /// Creates a queue. `allowed_priority_classes` may be in any order; it
    /// is stored sorted.
    ///
    /// # Errors
    ///
    /// * [`ModelError::InvalidQuantity`] if `fair_share_weight` is outside
    ///   1–10 000 or `allowed_priority_classes` is empty.
    /// * [`ModelError::DuplicateEntry`] if a priority class is listed twice.
    /// * [`ModelError::InvalidId`] if `cohort` breaks the name-ID rule.
    pub fn new(
        id: QueueId,
        tenant: TenantId,
        project: ProjectId,
        fair_share_weight: u32,
        quota: Quota,
        allowed_priority_classes: Vec<PriorityClassName>,
        cohort: Option<String>,
    ) -> Result<Self> {
        if !(MIN_FAIR_SHARE_WEIGHT..=MAX_FAIR_SHARE_WEIGHT).contains(&fair_share_weight) {
            return Err(ModelError::InvalidQuantity {
                field: "fair_share_weight",
                value: u64::from(fair_share_weight),
                reason: "must be between 1 and 10000",
            });
        }
        if allowed_priority_classes.is_empty() {
            return Err(ModelError::InvalidQuantity {
                field: "allowed_priority_classes",
                value: 0,
                reason: "must name at least one priority class",
            });
        }
        let allowed_priority_classes =
            sorted_unique("PriorityClassName", allowed_priority_classes)?;
        if let Some(cohort) = &cohort {
            validate_name("cohort", cohort)?;
        }
        Ok(Self {
            id,
            tenant,
            project,
            fair_share_weight,
            quota,
            allowed_priority_classes,
            cohort,
        })
    }

    /// The queue's ID.
    #[must_use]
    pub fn id(&self) -> &QueueId {
        &self.id
    }

    /// The tenant that owns the queue.
    #[must_use]
    pub fn tenant(&self) -> &TenantId {
        &self.tenant
    }

    /// The project the queue serves.
    #[must_use]
    pub fn project(&self) -> &ProjectId {
        &self.project
    }

    /// Relative share of contended capacity, from 1 to 10 000.
    #[must_use]
    pub fn fair_share_weight(&self) -> u32 {
        self.fair_share_weight
    }

    /// The queue's GPU quota.
    #[must_use]
    pub fn quota(&self) -> &Quota {
        &self.quota
    }

    /// Priority classes workloads in this queue may use: sorted, unique and
    /// never empty.
    #[must_use]
    pub fn allowed_priority_classes(&self) -> &[PriorityClassName] {
        &self.allowed_priority_classes
    }

    /// Whether workloads in this queue may use `class`.
    #[must_use]
    pub fn allows(&self, class: &PriorityClassName) -> bool {
        self.allowed_priority_classes.binary_search(class).is_ok()
    }

    /// The cohort the queue borrows from and lends to, if any.
    #[must_use]
    pub fn cohort(&self) -> Option<&str> {
        self.cohort.as_deref()
    }
}

#[derive(Deserialize)]
struct QueueRepr {
    id: QueueId,
    tenant: TenantId,
    project: ProjectId,
    fair_share_weight: u32,
    #[serde(default)]
    quota: Quota,
    allowed_priority_classes: Vec<PriorityClassName>,
    #[serde(default)]
    cohort: Option<String>,
}

impl TryFrom<QueueRepr> for Queue {
    type Error = ModelError;

    fn try_from(r: QueueRepr) -> Result<Self> {
        Self::new(
            r.id,
            r.tenant,
            r.project,
            r.fair_share_weight,
            r.quota,
            r.allowed_priority_classes,
            r.cohort,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(entries: &[(GpuModel, u32)]) -> BTreeMap<GpuModel, u32> {
        entries.iter().cloned().collect()
    }

    fn class(name: &str) -> PriorityClassName {
        name.parse().unwrap()
    }

    fn queue(weight: u32, classes: Vec<PriorityClassName>, cohort: Option<&str>) -> Result<Queue> {
        Queue::new(
            "q".parse().unwrap(),
            "t".parse().unwrap(),
            "p".parse().unwrap(),
            weight,
            Quota::default(),
            classes,
            cohort.map(str::to_owned),
        )
    }

    #[test]
    fn quota_guarantee_boundary() {
        let h = GpuModel::H100Sxm;
        assert!(Quota::new(map(&[(h.clone(), 8)]), map(&[(h.clone(), 8)])).is_ok());
        assert!(Quota::new(map(&[(h.clone(), 7)]), map(&[(h.clone(), 8)])).is_ok());
        let err = Quota::new(map(&[(h.clone(), 9)]), map(&[(h.clone(), 8)])).unwrap_err();
        assert_eq!(
            err,
            ModelError::ConstraintConflict {
                reason: "h100-sxm has a guarantee of 9 above its limit of 8".into()
            }
        );
    }

    #[test]
    fn quota_guarantee_needs_a_limit() {
        let err = Quota::new(map(&[(GpuModel::B200, 0)]), map(&[(GpuModel::B300, 8)])).unwrap_err();
        assert!(matches!(err, ModelError::ConstraintConflict { .. }));
        // A limit with no guarantee is fine.
        let q = Quota::new(BTreeMap::new(), map(&[(GpuModel::B300, 8)])).unwrap();
        assert_eq!(q.guaranteed_for(&GpuModel::B300), 0);
        assert_eq!(q.limit_for(&GpuModel::B300), 8);
        assert_eq!(q.limit_for(&GpuModel::B200), 0);
    }

    #[test]
    fn queue_weight_boundary() {
        let ok = |w| queue(w, vec![class("high")], None).is_ok();
        assert!(!ok(0));
        assert!(ok(1));
        assert!(ok(10_000));
        assert!(!ok(10_001));
    }

    #[test]
    fn queue_priority_classes() {
        let q = queue(1, vec![class("low"), class("high")], None).unwrap();
        assert_eq!(q.allowed_priority_classes(), [class("high"), class("low")]);
        assert!(q.allows(&class("low")));
        assert!(!q.allows(&class("medium")));

        assert!(matches!(
            queue(1, vec![], None).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "allowed_priority_classes",
                ..
            }
        ));
        assert_eq!(
            queue(1, vec![class("a"), class("a")], None).unwrap_err(),
            ModelError::DuplicateEntry {
                kind: "PriorityClassName",
                value: "a".into()
            }
        );
    }

    #[test]
    fn queue_cohort_uses_the_name_rule() {
        assert_eq!(
            queue(1, vec![class("a")], Some("ml-research"))
                .unwrap()
                .cohort(),
            Some("ml-research")
        );
        assert!(matches!(
            queue(1, vec![class("a")], Some("ML Research")).unwrap_err(),
            ModelError::InvalidId { kind: "cohort", .. }
        ));
        assert!(queue(1, vec![class("a")], Some("")).is_err());
    }
}
