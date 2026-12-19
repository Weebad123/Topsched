//! Conversions of what the engine owns.
//!
//! `topsched-proto` converts every core type to its message and back.
//! What it cannot convert are the types of the engine: a stored
//! [`WorkloadRecord`] and an [`EngineStatus`]. This module does, through
//! core-side views of its own, so that each mapping can be converted
//! back and checked:
//!
//! | Engine | View | Message |
//! | --- | --- | --- |
//! | [`WorkloadRecord`] and its revision | [`WorkloadView`] | `v1::WorkloadView` |
//! | the record's status | [`WorkloadStatusView`], [`WorkloadPhase`] | `v1::WorkloadStatus`, `v1::WorkloadPhase` |
//! | a `Topology` | [`TopologySummary`] | `v1::TopologySummary` |
//! | [`EngineStatus`], a summary and the free GPUs | [`ClusterStatus`] | `v1::GetClusterStatusResponse` |
//!
//! Core to message never fails; message to core checks what the schema
//! promises, with a [`ConvertError`] at the field at fault, as the
//! proto crate's own conversions do.
//!
//! # How a workload's phase is read
//!
//! | Stored status | Phase | Also shown |
//! | --- | --- | --- |
//! | `Submitted` | `PENDING` | `pending_since`: when it was submitted |
//! | `Pending` | `PENDING` | `pending_since`, `attempts`, `last_reasons` |
//! | `Running` | `RUNNING` | `allocation_id`, `started_at`, `attempts` |
//! | `Ended`, last decision `Withdrawn` | `WITHDRAWN` | |
//! | `Ended`, last decision `Rejected` | `REJECTED` | `rejected_reason`: the decision's first reason |
//! | `Ended`, anything else | `FINISHED` | |
//!
//! The store records that a workload ended, not why. Why is read from
//! the engine's latest decision about it,
//! [`EngineHandle::explain`](topsched_engine::EngineHandle::explain),
//! which the engine keeps in memory: a workload that ended before the
//! engine last started reads as `FINISHED`, whatever ended it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize, Serializer};

use topsched_engine::topsched_core::cycle::decisions::DecisionKind;
use topsched_engine::topsched_core::prelude::{DecisionRecord, Topology};
use topsched_engine::{EngineStatus, WorkloadRecord, WorkloadStatus};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{AllocationId, Revision, Timestamp};
use topsched_model::reasons::{Reason, ReasonTrail};
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::Workload;
use topsched_proto::convert::{enum_from_i32, req};
use topsched_proto::{v1, ConvertError, ConvertResult, ConvertResultExt};

// ---------------------------------------------------------------------
// Phases
// ---------------------------------------------------------------------

/// Where a workload stands, in the five words of the API.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkloadPhase {
    /// Waiting to be placed, or not yet seen by a cycle.
    Pending,
    /// Holding GPUs.
    Running,
    /// Ran to its end.
    Finished,
    /// Withdrawn by its owner.
    Withdrawn,
    /// Refused for good.
    Rejected,
}

impl WorkloadPhase {
    /// Every phase, in the schema's order.
    pub const ALL: [Self; 5] = [
        Self::Pending,
        Self::Running,
        Self::Finished,
        Self::Withdrawn,
        Self::Rejected,
    ];

    /// The phase's name, in lower case.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Finished => "finished",
            Self::Withdrawn => "withdrawn",
            Self::Rejected => "rejected",
        }
    }

    /// Whether the workload has ended: finished, withdrawn or rejected.
    #[must_use]
    pub const fn has_ended(self) -> bool {
        matches!(self, Self::Finished | Self::Withdrawn | Self::Rejected)
    }

    /// The phase of `record`, given the engine's latest decision about
    /// it, if there is one. See the [module documentation](self).
    #[must_use]
    pub fn of(record: &WorkloadRecord, latest: Option<&DecisionRecord>) -> Self {
        match &record.status {
            WorkloadStatus::Submitted | WorkloadStatus::Pending(_) => Self::Pending,
            WorkloadStatus::Running { .. } => Self::Running,
            WorkloadStatus::Ended => match latest.map(|decision| decision.kind) {
                Some(DecisionKind::Withdrawn) => Self::Withdrawn,
                Some(DecisionKind::Rejected) => Self::Rejected,
                _ => Self::Finished,
            },
        }
    }

    /// The phase an enum field holds.
    ///
    /// # Errors
    ///
    /// [`ConvertError::UnknownEnum`] or [`ConvertError::Unspecified`] at
    /// `path`.
    pub fn from_i32(value: i32, path: &str) -> ConvertResult<Self> {
        let phase: v1::WorkloadPhase = enum_from_i32(value, path)?;
        Self::try_from(phase).at(path)
    }
}

impl std::fmt::Display for WorkloadPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<WorkloadPhase> for v1::WorkloadPhase {
    fn from(phase: WorkloadPhase) -> Self {
        match phase {
            WorkloadPhase::Pending => Self::Pending,
            WorkloadPhase::Running => Self::Running,
            WorkloadPhase::Finished => Self::Finished,
            WorkloadPhase::Withdrawn => Self::Withdrawn,
            WorkloadPhase::Rejected => Self::Rejected,
        }
    }
}

impl TryFrom<v1::WorkloadPhase> for WorkloadPhase {
    type Error = ConvertError;

    fn try_from(phase: v1::WorkloadPhase) -> ConvertResult<Self> {
        Ok(match phase {
            v1::WorkloadPhase::Unspecified => {
                return Err(ConvertError::Unspecified {
                    path: String::new(),
                })
            }
            v1::WorkloadPhase::Pending => Self::Pending,
            v1::WorkloadPhase::Running => Self::Running,
            v1::WorkloadPhase::Finished => Self::Finished,
            v1::WorkloadPhase::Withdrawn => Self::Withdrawn,
            v1::WorkloadPhase::Rejected => Self::Rejected,
        })
    }
}

// ---------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------

/// Where a workload stands, as the API shows it.
///
/// Built from a stored record by [`WorkloadStatusView::of`]; what each
/// field holds in each phase is in the
/// [module documentation](self#how-a-workloads-phase-is-read).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WorkloadStatusView {
    /// Its phase.
    pub phase: WorkloadPhase,
    /// The allocation it runs on, while it runs.
    pub allocation: Option<AllocationId>,
    /// How often placement was tried and did not place it.
    pub attempts: u32,
    /// Since when it has waited, while it waits.
    pub pending_since: Option<Timestamp>,
    /// When its current run started, while it runs.
    pub started_at: Option<Timestamp>,
    /// When it ended, if that is known. The store does not keep it.
    pub finished_at: Option<Timestamp>,
    /// Why its last attempt did not place it, while it waits.
    pub last_reasons: ReasonTrail,
    /// Why it was refused for good, if it was and the reason is known.
    pub rejected_reason: Option<Reason>,
}

impl WorkloadStatusView {
    /// The status of `record`, given the engine's latest decision about
    /// it.
    #[must_use]
    pub fn of(record: &WorkloadRecord, latest: Option<&DecisionRecord>) -> Self {
        let phase = WorkloadPhase::of(record, latest);
        let mut view = Self {
            phase,
            allocation: None,
            attempts: 0,
            pending_since: None,
            started_at: None,
            finished_at: None,
            last_reasons: ReasonTrail::default(),
            rejected_reason: None,
        };
        match &record.status {
            WorkloadStatus::Submitted => {
                view.pending_since = Some(record.spec.submitted_at());
            }
            WorkloadStatus::Pending(entry) => {
                view.attempts = entry.attempts;
                view.pending_since = Some(entry.pending_since);
                view.last_reasons = entry.last_reasons.clone();
            }
            WorkloadStatus::Running { started, running } => {
                view.allocation = Some(running.allocation.clone());
                view.attempts = started.attempts;
                view.started_at = Some(running.started_at);
            }
            WorkloadStatus::Ended => {
                if phase == WorkloadPhase::Rejected {
                    view.rejected_reason =
                        latest.and_then(|decision| decision.top_reasons.first().cloned());
                }
            }
        }
        view
    }
}

impl From<&WorkloadStatusView> for v1::WorkloadStatus {
    fn from(view: &WorkloadStatusView) -> Self {
        Self {
            phase: v1::WorkloadPhase::from(view.phase).into(),
            allocation_id: view.allocation.as_ref().map(ToString::to_string),
            attempts: view.attempts,
            pending_since_ms: view.pending_since.map(Timestamp::as_millis),
            started_at_ms: view.started_at.map(Timestamp::as_millis),
            finished_at_ms: view.finished_at.map(Timestamp::as_millis),
            last_reasons: Some(v1::ReasonTrail::from(&view.last_reasons)),
            rejected_reason: view.rejected_reason.as_ref().map(v1::Reason::from),
        }
    }
}

impl TryFrom<v1::WorkloadStatus> for WorkloadStatusView {
    type Error = ConvertError;

    /// Refuses a status that contradicts its phase: a running workload
    /// without an allocation, an allocation or a start time outside
    /// `RUNNING`, a wait outside `PENDING`, a rejection reason outside
    /// `REJECTED`.
    fn try_from(status: v1::WorkloadStatus) -> ConvertResult<Self> {
        let phase = WorkloadPhase::from_i32(status.phase, "phase")?;
        let running = phase == WorkloadPhase::Running;
        let allocation = match (status.allocation_id, running) {
            (Some(id), true) => Some(
                id.parse::<AllocationId>()
                    .map_err(|error| ConvertError::model("allocation_id", error))?,
            ),
            (None, true) => return Err(ConvertError::missing("allocation_id")),
            (Some(_), false) => {
                return Err(ConvertError::invalid(
                    "allocation_id",
                    format!("set while the workload is {phase}"),
                ))
            }
            (None, false) => None,
        };
        let only_in = |set: bool, path: &str, allowed: WorkloadPhase| {
            if set && phase != allowed {
                Err(ConvertError::invalid(
                    path,
                    format!("set while the workload is {phase}"),
                ))
            } else {
                Ok(())
            }
        };
        only_in(
            status.pending_since_ms.is_some(),
            "pending_since_ms",
            WorkloadPhase::Pending,
        )?;
        only_in(
            status.started_at_ms.is_some(),
            "started_at_ms",
            WorkloadPhase::Running,
        )?;
        only_in(
            status.rejected_reason.is_some(),
            "rejected_reason",
            WorkloadPhase::Rejected,
        )?;
        if status.finished_at_ms.is_some() && !phase.has_ended() {
            return Err(ConvertError::invalid(
                "finished_at_ms",
                format!("set while the workload is {phase}"),
            ));
        }
        let last_reasons = match status.last_reasons {
            Some(trail) => ReasonTrail::try_from(trail).at("last_reasons")?,
            None => ReasonTrail::default(),
        };
        let rejected_reason = status
            .rejected_reason
            .map(Reason::try_from)
            .transpose()
            .at("rejected_reason")?;
        Ok(Self {
            phase,
            allocation,
            attempts: status.attempts,
            pending_since: status.pending_since_ms.map(Timestamp::from_millis),
            started_at: status.started_at_ms.map(Timestamp::from_millis),
            finished_at: status.finished_at_ms.map(Timestamp::from_millis),
            last_reasons,
            rejected_reason,
        })
    }
}

/// A workload and where it stands, read at a revision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WorkloadView {
    /// What was asked for.
    pub spec: Workload,
    /// Where it stands.
    pub status: WorkloadStatusView,
    /// The store revision the record was last written at.
    pub revision: Revision,
}

impl WorkloadView {
    /// The view of `record`, written at `revision`, given the engine's
    /// latest decision about it.
    #[must_use]
    pub fn of(
        record: &WorkloadRecord,
        revision: Revision,
        latest: Option<&DecisionRecord>,
    ) -> Self {
        Self {
            spec: record.spec.clone(),
            status: WorkloadStatusView::of(record, latest),
            revision,
        }
    }
}

impl From<&WorkloadView> for v1::WorkloadView {
    fn from(view: &WorkloadView) -> Self {
        Self {
            spec: Some(v1::Workload::from(&view.spec)),
            status: Some(v1::WorkloadStatus::from(&view.status)),
            revision: view.revision.get(),
        }
    }
}

impl TryFrom<v1::WorkloadView> for WorkloadView {
    type Error = ConvertError;

    fn try_from(view: v1::WorkloadView) -> ConvertResult<Self> {
        Ok(Self {
            spec: Workload::try_from(req(view.spec, "spec")?).at("spec")?,
            status: WorkloadStatusView::try_from(req(view.status, "status")?).at("status")?,
            revision: Revision::new(view.revision),
        })
    }
}

/// `v1::WorkloadView` of `record`, written at `revision`: shorthand for
/// [`WorkloadView::of`] and its conversion.
#[must_use]
pub fn workload_view(
    record: &WorkloadRecord,
    revision: Revision,
    latest: Option<&DecisionRecord>,
) -> v1::WorkloadView {
    v1::WorkloadView::from(&WorkloadView::of(record, revision, latest))
}

// ---------------------------------------------------------------------
// The topology at a glance
// ---------------------------------------------------------------------

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// A topology at a glance: how much of everything it has, its domains
/// level by level and its GPUs model by model.
///
/// In JSON the two maps are lists, of `{ "level", "count" }` and of
/// `{ "model", "count" }`: a GPU model is not always a string, and so
/// cannot be the key of a JSON object.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TopologySummary {
    /// Domains, at every level together.
    pub domain_count: u32,
    /// Compute nodes.
    pub node_count: u32,
    /// GPUs.
    pub gpu_count: u32,
    /// NICs.
    pub nic_count: u32,
    /// Switches.
    pub switch_count: u32,
    /// Links.
    pub link_count: u32,
    /// The domains of each level that has any, widest level first.
    #[serde(serialize_with = "serialize_level_counts")]
    pub levels: BTreeMap<TopologyLevel, u32>,
    /// The GPUs of each model.
    #[serde(serialize_with = "serialize_model_counts")]
    pub gpu_models: BTreeMap<GpuModel, u32>,
}

impl TopologySummary {
    /// The summary of `topology`.
    #[must_use]
    pub fn of(topology: &Topology) -> Self {
        let mut gpu_models = BTreeMap::new();
        for gpu in topology.gpus() {
            *gpu_models.entry(gpu.spec.model().clone()).or_insert(0_u32) += 1;
        }
        Self {
            domain_count: count(topology.domain_count()),
            node_count: count(topology.node_count()),
            gpu_count: count(topology.gpu_count()),
            nic_count: count(topology.nic_count()),
            switch_count: count(topology.switch_count()),
            link_count: count(topology.link_count()),
            levels: TopologyLevel::ALL
                .into_iter()
                .map(|level| (level, count(topology.domains_at(level).len())))
                .filter(|&(_, domains)| domains > 0)
                .collect(),
            gpu_models,
        }
    }
}

impl From<&TopologySummary> for v1::TopologySummary {
    fn from(summary: &TopologySummary) -> Self {
        Self {
            domain_count: summary.domain_count,
            node_count: summary.node_count,
            gpu_count: summary.gpu_count,
            nic_count: summary.nic_count,
            switch_count: summary.switch_count,
            link_count: summary.link_count,
            levels: summary
                .levels
                .iter()
                .map(|(&level, &count)| v1::LevelCount {
                    level: v1::TopologyLevel::from(level).into(),
                    count,
                })
                .collect(),
            gpu_models: model_counts(&summary.gpu_models),
        }
    }
}

impl TryFrom<v1::TopologySummary> for TopologySummary {
    type Error = ConvertError;

    fn try_from(summary: v1::TopologySummary) -> ConvertResult<Self> {
        let mut levels = BTreeMap::new();
        let mut previous = None;
        for (index, entry) in summary.levels.into_iter().enumerate() {
            let path = format!("levels[{index}]");
            let level: v1::TopologyLevel = enum_from_i32(entry.level, &format!("{path}.level"))?;
            let level = TopologyLevel::try_from(level).at(&format!("{path}.level"))?;
            ordered(previous, level, &path, |level| format!("{level:?}"))?;
            previous = Some(level);
            levels.insert(level, entry.count);
        }
        Ok(Self {
            domain_count: summary.domain_count,
            node_count: summary.node_count,
            gpu_count: summary.gpu_count,
            nic_count: summary.nic_count,
            switch_count: summary.switch_count,
            link_count: summary.link_count,
            levels,
            gpu_models: model_counts_from(summary.gpu_models, "gpu_models")?,
        })
    }
}

/// Checks that `next` comes after `previous` in a list the schema keeps
/// sorted and unique.
fn ordered<K: Ord + Copy>(
    previous: Option<K>,
    next: K,
    path: &str,
    show: impl Fn(K) -> String,
) -> ConvertResult<()> {
    match previous {
        Some(before) if before == next => Err(ConvertError::Duplicate {
            path: path.to_owned(),
            key: show(next),
        }),
        Some(before) if before > next => Err(ConvertError::Unsorted {
            path: path.to_owned(),
        }),
        _ => Ok(()),
    }
}

/// GPUs by model as JSON: a list of `{ "model", "count" }`, in the
/// order models sort. For `#[serde(serialize_with)]`.
///
/// # Errors
///
/// Whatever the serializer gives.
pub fn serialize_model_counts<S: Serializer>(
    counts: &BTreeMap<GpuModel, u32>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Entry<'a> {
        model: &'a GpuModel,
        count: u32,
    }
    serializer.collect_seq(counts.iter().map(|(model, &count)| Entry { model, count }))
}

fn serialize_level_counts<S: Serializer>(
    counts: &BTreeMap<TopologyLevel, u32>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Entry {
        level: TopologyLevel,
        count: u32,
    }
    serializer.collect_seq(counts.iter().map(|(&level, &count)| Entry { level, count }))
}

/// GPUs by model, as the schema lists them: in the order models sort.
#[must_use]
pub fn model_counts(counts: &BTreeMap<GpuModel, u32>) -> Vec<v1::GpuModelCount> {
    counts
        .iter()
        .map(|(model, &count)| v1::GpuModelCount {
            model: Some(model.into()),
            count,
        })
        .collect()
}

/// GPUs by model, from the schema's list: sorted by model, each model
/// once.
///
/// # Errors
///
/// [`ConvertError`] at `path[i]` for an entry without a model, with a
/// model the core refuses, or out of order.
pub fn model_counts_from(
    entries: Vec<v1::GpuModelCount>,
    path: &str,
) -> ConvertResult<BTreeMap<GpuModel, u32>> {
    let mut counts = BTreeMap::new();
    let mut previous: Option<GpuModel> = None;
    for (index, entry) in entries.into_iter().enumerate() {
        let at = format!("{path}[{index}]");
        let model = req(entry.model, "model")
            .and_then(|model| GpuModel::try_from(model).at("model"))
            .at(&at)?;
        match &previous {
            Some(before) if *before == model => {
                return Err(ConvertError::Duplicate {
                    path: at,
                    key: format!("{model:?}"),
                })
            }
            Some(before) if *before > model => return Err(ConvertError::Unsorted { path: at }),
            _ => {}
        }
        previous = Some(model.clone());
        counts.insert(model, entry.count);
    }
    Ok(counts)
}

// ---------------------------------------------------------------------
// The cluster at a glance
// ---------------------------------------------------------------------

/// The scheduler and its cluster at a glance, as one server sees them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ClusterStatus {
    /// Whether the server leads.
    pub leader: bool,
    /// The epoch of its term, if it leads.
    pub epoch: Option<u64>,
    /// The store revision its view of the cluster is at.
    pub mirror_revision: Revision,
    /// When it last ran a cycle, if it has run one.
    pub last_cycle_at: Option<Timestamp>,
    /// Workloads waiting, those not yet taken into a queue included.
    pub pending: u32,
    /// Workloads running.
    pub running: u32,
    /// The free GPUs of each model the cluster has. In JSON, a list of
    /// `{ "model", "count" }`.
    #[serde(serialize_with = "serialize_model_counts")]
    pub free_gpus: BTreeMap<GpuModel, u32>,
    /// The topology at a glance.
    pub topology: TopologySummary,
}

impl ClusterStatus {
    /// The status made of the engine's, the topology's summary and the
    /// free GPUs of each model.
    ///
    /// The epoch travels as a number where zero means none: an engine
    /// leads from epoch 1 on.
    #[must_use]
    pub fn of(
        status: &EngineStatus,
        topology: TopologySummary,
        free_gpus: BTreeMap<GpuModel, u32>,
    ) -> Self {
        Self {
            leader: status.leader,
            epoch: status.epoch.filter(|&epoch| epoch > 0),
            mirror_revision: status.mirror_revision,
            last_cycle_at: status.last_cycle.as_ref().map(|cycle| cycle.at),
            pending: count(status.pending),
            running: count(status.running),
            free_gpus,
            topology,
        }
    }
}

impl From<&ClusterStatus> for v1::GetClusterStatusResponse {
    fn from(status: &ClusterStatus) -> Self {
        Self {
            leader: status.leader,
            epoch: status.epoch.unwrap_or(0),
            mirror_revision: status.mirror_revision.get(),
            last_cycle_ms: status.last_cycle_at.map(Timestamp::as_millis),
            pending: status.pending,
            running: status.running,
            free_gpus: model_counts(&status.free_gpus),
            topology: Some(v1::TopologySummary::from(&status.topology)),
        }
    }
}

impl TryFrom<v1::GetClusterStatusResponse> for ClusterStatus {
    type Error = ConvertError;

    fn try_from(response: v1::GetClusterStatusResponse) -> ConvertResult<Self> {
        Ok(Self {
            leader: response.leader,
            epoch: (response.epoch > 0).then_some(response.epoch),
            mirror_revision: Revision::new(response.mirror_revision),
            last_cycle_at: response.last_cycle_ms.map(Timestamp::from_millis),
            pending: response.pending,
            running: response.running,
            free_gpus: model_counts_from(response.free_gpus, "free_gpus")?,
            topology: TopologySummary::try_from(req(response.topology, "topology")?)
                .at("topology")?,
        })
    }
}

/// `v1::GetClusterStatusResponse` of the engine's status, the
/// topology's summary and the free GPUs: shorthand for
/// [`ClusterStatus::of`] and its conversion.
#[must_use]
pub fn cluster_status_response(
    status: &EngineStatus,
    topology: &TopologySummary,
    free_gpus: &BTreeMap<GpuModel, u32>,
) -> v1::GetClusterStatusResponse {
    v1::GetClusterStatusResponse::from(&ClusterStatus::of(
        status,
        topology.clone(),
        free_gpus.clone(),
    ))
}
