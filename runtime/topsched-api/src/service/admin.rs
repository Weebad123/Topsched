//! Administration: bootstrap, signals, health and faults, cycles, the
//! policy and the metrics. Every operation needs the Admin role.
//!
//! Health records and policies are written to the store directly, each
//! with a compare-and-swap on its key, so that two administrators
//! changing one key at once cannot both succeed unawares: the second is
//! told [`ApiError::Conflict`].
//!
//! # Faults
//!
//! [`AdminService::inject_fault`] turns a [`Fault`] into one health
//! record:
//!
//! | Fault | Component | State |
//! | --- | --- | --- |
//! | `GpuFault` | the GPU | as given |
//! | `LinkDown` | the link | Quarantined |
//! | `NodeDown` | the node | Quarantined |
//! | `PlaneDown` | the plane | Quarantined |
//! | `RepairComponent` | as given | Healthy |
//!
//! Its risk is [`RiskScore::MIN`] when Healthy, [`RiskScore::MAX`] when
//! Quarantined or in repair, and half way otherwise; it holds since now,
//! on the engine's clock.

use serde::{Deserialize, Serialize};

use topsched_engine::topsched_core::cycle::{PolicyConfig, PolicySet, Signal};
use topsched_engine::topsched_core::prelude::Topology;
use topsched_engine::topsched_core::topology::TopologySpec;
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::topsched_store::CasOutcome;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_model::ids::{GpuId, LinkId, NodeId, PlaneId, Revision, Timestamp};
use topsched_model::tenancy::{PriorityClass, Project, Queue, Tenant};

use super::Caller;
use crate::auth::Operation;
use crate::errors::ApiError;
use crate::state::ApiState;

/// A fault to inject, or a repair. See the
/// [module documentation](self#faults).
///
/// In JSON the `kind` field says which: `gpu-fault`, `link-down`,
/// `node-down`, `plane-down` or `repair-component`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Fault {
    /// A GPU goes to `state`, for `reason`.
    GpuFault {
        /// The GPU.
        gpu: GpuId,
        /// The state it goes to.
        state: HealthState,
        /// Why, for people.
        #[serde(default)]
        reason: String,
    },
    /// A link goes down.
    LinkDown {
        /// The link.
        link: LinkId,
    },
    /// A node goes down.
    NodeDown {
        /// The node.
        node: NodeId,
    },
    /// A fabric plane goes down.
    PlaneDown {
        /// The plane.
        plane: PlaneId,
    },
    /// A component is repaired.
    RepairComponent {
        /// The component.
        component: ComponentRef,
    },
}

impl Fault {
    /// The health record injecting the fault at `now` writes: the
    /// component, the state the fault puts it in, a risk of 1 000 for
    /// a state that excludes it from placement and is not passing
    /// (quarantined, in repair), 0 for healthy and 500 for the rest,
    /// the reason, and `now`.
    ///
    /// [`AdminService::inject_fault`] writes exactly this; whoever
    /// injects faults elsewhere, such as a simulator, writes the same.
    #[must_use]
    pub fn record(&self, now: Timestamp) -> HealthRecord {
        let (component, state, reason) = self.record_parts();
        HealthRecord::new(component, state, risk_of(state), vec![reason], now)
    }

    /// The component the fault concerns, the state it puts it in and
    /// why.
    fn record_parts(&self) -> (ComponentRef, HealthState, String) {
        match self {
            Self::GpuFault { gpu, state, reason } => {
                let reason = if reason.trim().is_empty() {
                    format!("injected fault: {state:?}")
                } else {
                    reason.clone()
                };
                (ComponentRef::Gpu(*gpu), *state, reason)
            }
            Self::LinkDown { link } => (
                ComponentRef::Link(*link),
                HealthState::Quarantined,
                "injected fault: link down".to_owned(),
            ),
            Self::NodeDown { node } => (
                ComponentRef::Node(*node),
                HealthState::Quarantined,
                "injected fault: node down".to_owned(),
            ),
            Self::PlaneDown { plane } => (
                ComponentRef::Plane(*plane),
                HealthState::Quarantined,
                "injected fault: plane down".to_owned(),
            ),
            Self::RepairComponent { component } => {
                (*component, HealthState::Healthy, "repaired".to_owned())
            }
        }
    }
}

/// What a bootstrap writes. See [`AdminService::bootstrap`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BootstrapRequest {
    /// The cluster.
    pub topology: TopologySpec,
    /// Its tenants.
    pub tenants: Vec<Tenant>,
    /// Their projects: every queue's project must be one of them.
    pub projects: Vec<Project>,
    /// Its queues.
    pub queues: Vec<Queue>,
    /// Its priority classes.
    pub classes: Vec<PriorityClass>,
    /// The policy, as TOML; empty for the default policy.
    #[serde(default)]
    pub policy_toml: String,
}

/// A policy as stored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PolicyView {
    /// Its name.
    pub name: String,
    /// Its version.
    pub version: u32,
    /// Its settings, as TOML.
    pub toml: String,
    /// The fingerprint every decision made under it records.
    pub fingerprint: u64,
    /// The revision its key was last written at: what
    /// [`AdminService::set_policy`] expects to replace it.
    pub revision: Revision,
}

/// Reads a policy from TOML and checks it. A `name` or `version` in the
/// TOML must agree with the ones given; they are filled in from them if
/// the TOML leaves them out.
fn parse_policy(
    text: &str,
    name: Option<&str>,
    version: Option<u32>,
) -> Result<PolicyConfig, ApiError> {
    const PATH: &str = "policy_toml";
    let mut table: toml::Table = toml::from_str(text)
        .map_err(|error| ApiError::invalid_argument(PATH, format!("not TOML: {error}")))?;
    if let Some(name) = name {
        match table.get("name") {
            Some(toml::Value::String(given)) if given != name => {
                return Err(ApiError::invalid_argument(
                    PATH,
                    format!("names policy {given:?}, and the request {name:?}"),
                ))
            }
            _ => {
                table.insert("name".to_owned(), toml::Value::String(name.to_owned()));
            }
        }
    }
    if let Some(version) = version {
        match table.get("version") {
            Some(toml::Value::Integer(given)) if *given != i64::from(version) => {
                return Err(ApiError::invalid_argument(
                    PATH,
                    format!("is version {given}, and the request version {version}"),
                ))
            }
            _ => {
                table.insert("version".to_owned(), toml::Value::Integer(version.into()));
            }
        }
    }
    let config: PolicyConfig = toml::Value::Table(table)
        .try_into()
        .map_err(|error| ApiError::invalid_argument(PATH, format!("not a policy: {error}")))?;
    config
        .validate()
        .map_err(|error| ApiError::invalid_argument(PATH, error.to_string()))?;
    Ok(config)
}

/// Whether `component` is part of `topology`.
fn exists(topology: &Topology, component: ComponentRef) -> bool {
    match component {
        ComponentRef::Gpu(id) => topology.gpu(id).is_some(),
        ComponentRef::Nic(id) => topology.nic(id).is_some(),
        ComponentRef::Node(id) => topology.node(id).is_some(),
        ComponentRef::Link(id) => topology.link(id).is_some(),
        ComponentRef::Switch(id) => topology.switch(id).is_some(),
        ComponentRef::Domain(id) => topology.domain(id).is_some(),
        ComponentRef::Plane(id) => {
            topology.nics().any(|nic| nic.plane() == id)
                || topology.switches().any(|switch| switch.plane == Some(id))
        }
    }
}

/// The risk a record of `state` carries. See the
/// [module documentation](self#faults).
fn risk_of(state: HealthState) -> RiskScore {
    match state {
        HealthState::Healthy => RiskScore::MIN,
        HealthState::Quarantined | HealthState::InRepair => RiskScore::MAX,
        _ => RiskScore::new(RiskScore::MAX.get() / 2).unwrap_or(RiskScore::MAX),
    }
}

/// Administration. See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct AdminService {
    state: ApiState,
}

impl AdminService {
    /// The service over `state`.
    #[must_use]
    pub fn new(state: ApiState) -> Self {
        Self { state }
    }

    /// Writes what a cluster needs before an engine can run on it, as
    /// [`bootstrap`](topsched_engine::bootstrap) does: every key only if
    /// it is missing, so that a second call changes nothing. Returns the
    /// store's revision after it and whether anything was written.
    ///
    /// Projects are not stored: they are checked against the tenants and
    /// the queues, and are what a queue's project must be one of.
    ///
    /// # Errors
    ///
    /// * [`ApiError::InvalidArgument`] at `policy_toml` for a policy
    ///   that does not parse or validate, at `projects[i]` for a project
    ///   of an unknown tenant or given twice, and at `queues[i]` for a
    ///   queue whose project is not given for its tenant.
    /// * [`ApiError::FailedPrecondition`] for what the engine refuses: a
    ///   registry that does not agree with itself, a topology that cannot
    ///   be built, a stored topology or policy that differs.
    pub fn bootstrap(
        &self,
        caller: &Caller,
        request: BootstrapRequest,
    ) -> Result<(Revision, bool), ApiError> {
        caller.authorize(Operation::Bootstrap, None)?;
        let policy = parse_policy(&request.policy_toml, None, None)?;
        let mut projects = std::collections::BTreeSet::new();
        for (index, project) in request.projects.iter().enumerate() {
            if !request
                .tenants
                .iter()
                .any(|tenant| tenant.id == project.tenant)
            {
                return Err(ApiError::invalid_argument(
                    format!("projects[{index}].tenant_id"),
                    format!("tenant {} is not among the tenants", project.tenant),
                ));
            }
            if !projects.insert((&project.tenant, &project.id)) {
                return Err(ApiError::invalid_argument(
                    format!("projects[{index}]"),
                    format!(
                        "project {} of tenant {} is given twice",
                        project.id, project.tenant
                    ),
                ));
            }
        }
        for (index, queue) in request.queues.iter().enumerate() {
            if !projects.contains(&(queue.tenant(), queue.project())) {
                return Err(ApiError::invalid_argument(
                    format!("queues[{index}].project_id"),
                    format!(
                        "project {} of tenant {} is not among the projects",
                        queue.project(),
                        queue.tenant()
                    ),
                ));
            }
        }
        let report = topsched_engine::bootstrap(
            &*self.state.store,
            &request.topology,
            &request.tenants,
            &request.queues,
            &request.classes,
            &policy,
        )
        .map_err(|error| caller.engine_error(error))?;
        Ok((
            self.state.store.current_revision(),
            !report.written.is_empty(),
        ))
    }

    /// Pushes `signal` into the engine's inbox, for its next cycle.
    ///
    /// # Errors
    ///
    /// [`ApiError::Unavailable`] if the inbox is full or the engine is
    /// stopping.
    pub fn push_signal(&self, caller: &Caller, signal: Signal) -> Result<(), ApiError> {
        caller.authorize(Operation::PushSignal, None)?;
        self.state.engine.push_signal(signal).map_err(|dropped| {
            ApiError::unavailable(format!(
                "{dropped}: the scheduler's inbox is full or it is stopping; retry"
            ))
        })
    }

    /// Writes `record` as the health of its component. Returns the
    /// revision of the write.
    ///
    /// # Errors
    ///
    /// * [`ApiError::NotFound`] if the topology has no such component.
    /// * [`ApiError::Conflict`] if the component's health was written
    ///   by someone else between this call's read and its write.
    pub fn set_health(&self, caller: &Caller, record: HealthRecord) -> Result<Revision, ApiError> {
        caller.authorize(Operation::SetHealth, None)?;
        self.put_health(caller, &record)
    }

    fn put_health(&self, caller: &Caller, record: &HealthRecord) -> Result<Revision, ApiError> {
        let component = record.component();
        if !exists(&self.state.view().topology, component) {
            return Err(ApiError::not_found("component", component));
        }
        let key = Key::health(&component);
        let store_error = |error| ApiError::from_store(error, caller.rid());
        let current = self
            .state
            .store
            .get(&key.to_bytes(), None)
            .map_err(store_error)?
            .map(|kv| kv.mod_revision);
        match self
            .state
            .typed
            .cas_put(&key, record, current)
            .map_err(store_error)?
        {
            CasOutcome::Committed { revision } => Ok(revision),
            CasOutcome::Conflict { .. } => Err(ApiError::conflict(format!(
                "the health of {component} was changed concurrently; read it and retry"
            ))),
        }
    }

    /// Injects `fault`: writes the health record it makes, and returns
    /// it with the revision of the write. See the
    /// [module documentation](self#faults).
    ///
    /// # Errors
    ///
    /// As [`set_health`](Self::set_health).
    pub fn inject_fault(
        &self,
        caller: &Caller,
        fault: Fault,
    ) -> Result<(Vec<HealthRecord>, Revision), ApiError> {
        caller.authorize(Operation::InjectFault, None)?;
        let record = fault.record(self.state.now());
        let revision = self.put_health(caller, &record)?;
        Ok((vec![record], revision))
    }

    /// Asks for a cycle as soon as the minimum gap allows. Returns
    /// whether it was asked for.
    ///
    /// # Errors
    ///
    /// [`ApiError::NotLeader`] if this server does not lead: only the
    /// leader runs cycles.
    pub fn trigger_cycle(&self, caller: &Caller) -> Result<bool, ApiError> {
        caller.authorize(Operation::TriggerCycle, None)?;
        if !self.state.engine.status().leader {
            return Err(ApiError::NotLeader);
        }
        self.state.engine.trigger_now();
        Ok(true)
    }

    /// The policy the engine runs under, as stored.
    ///
    /// # Errors
    ///
    /// [`ApiError::NotFound`] if the store holds no such policy.
    pub fn get_policy(&self, caller: &Caller) -> Result<PolicyView, ApiError> {
        caller.authorize(Operation::GetPolicy, None)?;
        let wanted = &self.state.config.engine.policy;
        let label = format!("{}@{}", wanted.name, wanted.version);
        let key = Key::policy(&wanted.name, wanted.version)
            .map_err(|error| ApiError::internal(&error, caller.rid()))?;
        let stored = self
            .state
            .typed
            .get_typed::<PolicyConfig>(&key)
            .map_err(|error| ApiError::from_store(error, caller.rid()))?
            .ok_or_else(|| ApiError::not_found("policy", &label))?;
        let toml = toml::to_string(&stored.value)
            .map_err(|error| ApiError::internal(&error, caller.rid()))?;
        Ok(PolicyView {
            fingerprint: PolicySet::builtin(stored.value.clone()).fingerprint(),
            revision: stored.mod_revision(),
            name: stored.value.name,
            version: stored.value.version,
            toml,
        })
    }

    /// Writes policy `name` at `version` from `toml`. With
    /// `expected_revision`, only over the policy written at that
    /// revision; without, only if there is no such policy yet. Returns
    /// the revision of the write.
    ///
    /// The engine runs under the policy its configuration names, and
    /// loads it again when it is written; writing another name or
    /// version stores it for later.
    ///
    /// # Errors
    ///
    /// * [`ApiError::InvalidArgument`] at `name` for a name the store's
    ///   keys cannot hold, and at `policy_toml` for TOML that does not
    ///   parse, validate, or agree with `name` and `version`.
    /// * [`ApiError::Conflict`] if the policy is not as expected.
    pub fn set_policy(
        &self,
        caller: &Caller,
        name: &str,
        version: u32,
        toml: &str,
        expected_revision: Option<Revision>,
    ) -> Result<Revision, ApiError> {
        caller.authorize(Operation::SetPolicy, None)?;
        let key = Key::policy(name, version)
            .map_err(|error| ApiError::invalid_argument("name", error.to_string()))?;
        let config = parse_policy(toml, Some(name), Some(version))?;
        match self
            .state
            .typed
            .cas_put(&key, &config, expected_revision)
            .map_err(|error| ApiError::from_store(error, caller.rid()))?
        {
            CasOutcome::Committed { revision } => Ok(revision),
            CasOutcome::Conflict { current } => Err(ApiError::conflict(match current {
                Some(kv) => format!(
                    "policy {name}@{version} was written at revision {}, not {}",
                    kv.mod_revision,
                    expected_revision.map_or("none".to_owned(), |r| r.to_string())
                ),
                None => format!(
                    "policy {name}@{version} does not exist; write it without an expected \
                     revision"
                ),
            })),
        }
    }

    /// The engine's metrics in the Prometheus text format, for whoever
    /// scrapes them over HTTP: the same text as
    /// [`metrics`](Self::metrics), and a Viewer may read it.
    ///
    /// # Errors
    ///
    /// [`ApiError::PermissionDenied`] only.
    pub fn scrape(&self, caller: &Caller) -> Result<String, ApiError> {
        caller.authorize(Operation::Metrics, None)?;
        Ok(self.state.engine.metrics_text())
    }

    /// The engine's metrics in the Prometheus text format.
    ///
    /// # Errors
    ///
    /// [`ApiError::PermissionDenied`] only.
    pub fn metrics(&self, caller: &Caller) -> Result<String, ApiError> {
        caller.authorize(Operation::GetMetrics, None)?;
        Ok(self.state.engine.metrics_text())
    }
}
