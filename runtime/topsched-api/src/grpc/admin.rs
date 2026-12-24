//! `topsched.v1.AdminService`: the scheduler as its operators see it.
//!
//! Every RPC is the pattern of the [module above](super): the caller,
//! the request converted, the service layer called, its answer
//! converted. The service layer holds every one of them to the Admin
//! role.

use tonic::{Request, Response, Status};

use topsched_engine::topsched_core::cycle::Signal;
use topsched_engine::topsched_core::topology::TopologySpec;
use topsched_model::allocation::AllocationState;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState};
use topsched_model::ids::{DomainId, GpuId, LinkId, NodeId, PlaneId, Revision, WorkloadId};
use topsched_model::reservation::ReservationState;
use topsched_model::tenancy::{PriorityClass, Project, Queue, Tenant};
use topsched_model::topology::TopologyLevel;
use topsched_proto::convert::{enum_from_i32, list, req};
use topsched_proto::v1::admin_service_server::AdminService;
use topsched_proto::v1::fault_spec::Kind as FaultKind;
use topsched_proto::{v1, ConvertError, ConvertResult, ConvertResultExt};

use super::{opt_name_id, page_info, page_request, under_page, Call};
use crate::auth::Operation;
use crate::service::{AllocationFilters, BootstrapRequest, Fault, ReservationFilters, Services};
use crate::state::ApiState;

/// The administrator's service over an [`ApiState`].
#[derive(Clone, Debug)]
pub struct AdminApi {
    state: ApiState,
    services: Services,
}

impl AdminApi {
    /// The service over `state`.
    #[must_use]
    pub fn new(state: ApiState) -> Self {
        Self {
            services: Services::new(state.clone()),
            state,
        }
    }
}

/// The states a listing is filtered by: each a state the schema
/// defines, and each once.
fn states<P, C>(values: &[i32], path: &str) -> ConvertResult<Vec<C>>
where
    P: TryFrom<i32> + Default + PartialEq,
    C: TryFrom<P, Error = ConvertError> + PartialEq + std::fmt::Debug,
{
    let mut states = Vec::with_capacity(values.len());
    for (index, &value) in values.iter().enumerate() {
        let at = format!("{path}[{index}]");
        let state = C::try_from(enum_from_i32::<P>(value, &at)?).at(&at)?;
        if states.contains(&state) {
            return Err(ConvertError::Duplicate {
                path: at,
                key: format!("{state:?}"),
            });
        }
        states.push(state);
    }
    Ok(states)
}

/// What a `Bootstrap` request asks to be written.
fn bootstrap_request(request: v1::BootstrapRequest) -> ConvertResult<BootstrapRequest> {
    Ok(BootstrapRequest {
        topology: TopologySpec::try_from(req(request.topology, "topology")?).at("topology")?,
        tenants: list(request.tenants, "tenants", Tenant::try_from)?,
        projects: list(request.projects, "projects", Project::try_from)?,
        queues: list(request.queues, "queues", Queue::try_from)?,
        classes: list(request.classes, "classes", PriorityClass::try_from)?,
        policy_toml: request.policy_toml,
    })
}

/// The fault an `InjectFault` request names.
fn fault(spec: Option<v1::FaultSpec>) -> ConvertResult<Fault> {
    let kind = req(req(spec, "fault")?.kind, "fault.kind")?;
    Ok(match kind {
        FaultKind::GpuFault(fault) => {
            let state: v1::HealthState = enum_from_i32(fault.state, "fault.gpu_fault.state")?;
            Fault::GpuFault {
                gpu: GpuId::new(fault.gpu_id),
                state: HealthState::try_from(state).at("fault.gpu_fault.state")?,
                reason: fault.reason,
            }
        }
        FaultKind::LinkDown(fault) => Fault::LinkDown {
            link: LinkId::new(fault.link_id),
        },
        FaultKind::NodeDown(fault) => Fault::NodeDown {
            node: NodeId::new(fault.node_id),
        },
        FaultKind::PlaneDown(fault) => Fault::PlaneDown {
            plane: PlaneId::new(fault.plane_id),
        },
        FaultKind::RepairComponent(repair) => Fault::RepairComponent {
            component: ComponentRef::try_from(req(
                repair.component,
                "fault.repair_component.component",
            )?)
            .at("fault.repair_component.component")?,
        },
    })
}

#[tonic::async_trait]
impl AdminService for AdminApi {
    async fn bootstrap(
        &self,
        request: Request<v1::BootstrapRequest>,
    ) -> Result<Response<v1::BootstrapResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::Bootstrap)?;
        let bootstrap = call.convert(bootstrap_request(request.into_inner()))?;
        let service = self.services.admin.clone();
        let (revision, changed) = call
            .run(move |caller| service.bootstrap(caller, bootstrap))
            .await?;
        Ok(call.respond(v1::BootstrapResponse {
            revision: revision.get(),
            changed,
        }))
    }

    async fn get_topology(
        &self,
        request: Request<v1::GetTopologyRequest>,
    ) -> Result<Response<v1::GetTopologyResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::GetTopology)?;
        let level = call.convert(
            request
                .get_ref()
                .level
                .map(|level| {
                    let level: v1::TopologyLevel = enum_from_i32(level, "level")?;
                    TopologyLevel::try_from(level).at("level")
                })
                .transpose(),
        )?;
        let page = page_request(request.into_inner().page);
        let service = self.services.cluster.clone();
        let (summary, page) = call
            .run(move |caller| service.topology(caller, level, &page).map_err(under_page))
            .await?;
        Ok(call.respond(v1::GetTopologyResponse {
            summary: Some(v1::TopologySummary::from(&summary)),
            domains: page.items.iter().map(v1::Domain::from).collect(),
            page: Some(page_info(&page)),
        }))
    }

    async fn get_topology_spec(
        &self,
        request: Request<v1::GetTopologySpecRequest>,
    ) -> Result<Response<v1::GetTopologySpecResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::GetTopologySpec)?;
        let service = self.services.cluster.clone();
        let spec = call
            .run(move |caller| service.topology_spec(caller))
            .await?;
        Ok(call.respond(v1::GetTopologySpecResponse {
            spec: Some(v1::TopologySpec::from(&spec)),
        }))
    }

    async fn get_domain(
        &self,
        request: Request<v1::GetDomainRequest>,
    ) -> Result<Response<v1::GetDomainResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::GetDomain)?;
        let id = DomainId::new(request.get_ref().domain_id);
        let service = self.services.cluster.clone();
        let detail = call.run(move |caller| service.domain(caller, id)).await?;
        Ok(call.respond(v1::GetDomainResponse::from(&detail)))
    }

    async fn list_allocations(
        &self,
        request: Request<v1::ListAllocationsRequest>,
    ) -> Result<Response<v1::ListAllocationsResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::ListAllocations)?;
        let message = request.into_inner();
        let filters = call.convert((|| {
            Ok(AllocationFilters {
                states: states::<v1::AllocationState, AllocationState>(&message.states, "states")?,
                workload: opt_name_id::<WorkloadId>(message.workload_id.as_deref(), "workload_id")?,
            })
        })())?;
        let page = page_request(message.page);
        let service = self.services.cluster.clone();
        let page = call
            .run(move |caller| {
                service
                    .allocations(caller, &filters, &page)
                    .map_err(under_page)
            })
            .await?;
        Ok(call.respond(v1::ListAllocationsResponse {
            allocations: page.items.iter().map(v1::Allocation::from).collect(),
            page: Some(page_info(&page)),
        }))
    }

    async fn list_reservations(
        &self,
        request: Request<v1::ListReservationsRequest>,
    ) -> Result<Response<v1::ListReservationsResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::ListReservations)?;
        let message = request.into_inner();
        let filters = call.convert((|| {
            Ok(ReservationFilters {
                states: states::<v1::ReservationState, ReservationState>(
                    &message.states,
                    "states",
                )?,
                workload: opt_name_id::<WorkloadId>(message.workload_id.as_deref(), "workload_id")?,
            })
        })())?;
        let page = page_request(message.page);
        let service = self.services.cluster.clone();
        let page = call
            .run(move |caller| {
                service
                    .reservations(caller, &filters, &page)
                    .map_err(under_page)
            })
            .await?;
        Ok(call.respond(v1::ListReservationsResponse {
            reservations: page.items.iter().map(v1::Reservation::from).collect(),
            page: Some(page_info(&page)),
        }))
    }

    async fn push_signal(
        &self,
        request: Request<v1::PushSignalRequest>,
    ) -> Result<Response<v1::PushSignalResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::PushSignal)?;
        let signal = call.convert(
            req(request.into_inner().signal, "signal")
                .and_then(|signal| Signal::try_from(signal).at("signal")),
        )?;
        let service = self.services.admin.clone();
        call.run(move |caller| service.push_signal(caller, signal))
            .await?;
        Ok(call.respond(v1::PushSignalResponse {}))
    }

    async fn set_health(
        &self,
        request: Request<v1::SetHealthRequest>,
    ) -> Result<Response<v1::SetHealthResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::SetHealth)?;
        let record = call.convert(
            req(request.into_inner().record, "record")
                .and_then(|record| HealthRecord::try_from(record).at("record")),
        )?;
        let service = self.services.admin.clone();
        let revision = call
            .run(move |caller| service.set_health(caller, record))
            .await?;
        Ok(call.respond(v1::SetHealthResponse {
            revision: revision.get(),
        }))
    }

    async fn inject_fault(
        &self,
        request: Request<v1::InjectFaultRequest>,
    ) -> Result<Response<v1::InjectFaultResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::InjectFault)?;
        let fault = call.convert(fault(request.into_inner().fault))?;
        let service = self.services.admin.clone();
        let (applied, revision) = call
            .run(move |caller| service.inject_fault(caller, fault))
            .await?;
        Ok(call.respond(v1::InjectFaultResponse {
            applied: applied.iter().map(v1::HealthRecord::from).collect(),
            revision: revision.get(),
        }))
    }

    async fn trigger_cycle(
        &self,
        request: Request<v1::TriggerCycleRequest>,
    ) -> Result<Response<v1::TriggerCycleResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::TriggerCycle)?;
        let service = self.services.admin.clone();
        let accepted = call
            .run(move |caller| service.trigger_cycle(caller))
            .await?;
        Ok(call.respond(v1::TriggerCycleResponse { accepted }))
    }

    async fn get_policy(
        &self,
        request: Request<v1::GetPolicyRequest>,
    ) -> Result<Response<v1::GetPolicyResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::GetPolicy)?;
        let service = self.services.admin.clone();
        let policy = call.run(move |caller| service.get_policy(caller)).await?;
        Ok(call.respond(v1::GetPolicyResponse {
            name: policy.name,
            version: policy.version,
            policy_toml: policy.toml,
            fingerprint: policy.fingerprint,
        }))
    }

    async fn set_policy(
        &self,
        request: Request<v1::SetPolicyRequest>,
    ) -> Result<Response<v1::SetPolicyResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::SetPolicy)?;
        let message = request.into_inner();
        let expected = message.expected_revision.map(Revision::new);
        let service = self.services.admin.clone();
        let revision = call
            .run(move |caller| {
                service.set_policy(
                    caller,
                    &message.name,
                    message.version,
                    &message.policy_toml,
                    expected,
                )
            })
            .await?;
        Ok(call.respond(v1::SetPolicyResponse {
            revision: revision.get(),
        }))
    }

    async fn get_metrics(
        &self,
        request: Request<v1::GetMetricsRequest>,
    ) -> Result<Response<v1::GetMetricsResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::GetMetrics)?;
        let service = self.services.admin.clone();
        let prometheus_text = call.run(move |caller| service.metrics(caller)).await?;
        Ok(call.respond(v1::GetMetricsResponse { prometheus_text }))
    }
}
