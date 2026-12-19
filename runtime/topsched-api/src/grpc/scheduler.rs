//! `topsched.v1.SchedulerService`: the scheduler as users see it.
//!
//! Every RPC is the pattern of the [module above](super): the caller,
//! the request converted, the service layer called, its answer
//! converted.

use std::collections::BTreeSet;
use std::pin::Pin;

use futures_core::Stream;
use futures_util::StreamExt;
use tonic::{Request, Response, Status};

use topsched_model::ids::{QueueId, TenantId, WorkloadId};
use topsched_proto::convert::{req, workload_from_submission};
use topsched_proto::v1::scheduler_service_server::SchedulerService;
use topsched_proto::{v1, ConvertError, ConvertResult, ConvertResultExt};

use super::{name_id, opt_name_id, page_info, page_request, under_page, Call};
use crate::auth::Operation;
use crate::convert::{cluster_status_response, WorkloadPhase};
use crate::service::{Services, WorkloadFilters};
use crate::state::ApiState;
use crate::streams::{watch_decisions, watch_notices};

/// What a streaming RPC returns: a boxed stream of messages, ended by
/// the first error.
pub type ResponseStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send + 'static>>;

/// The scheduler's service over an [`ApiState`].
#[derive(Clone, Debug)]
pub struct SchedulerApi {
    state: ApiState,
    services: Services,
}

impl SchedulerApi {
    /// The service over `state`.
    #[must_use]
    pub fn new(state: ApiState) -> Self {
        Self {
            services: Services::new(state.clone()),
            state,
        }
    }

    /// The workload a request carries, taken in as of now.
    fn workload(
        &self,
        workload: Option<v1::Workload>,
    ) -> ConvertResult<topsched_model::workload::Workload> {
        workload_from_submission(req(workload, "workload")?, self.state.now()).at("workload")
    }
}

/// The filters of a `ListWorkloads` request.
fn workload_filters(request: &v1::ListWorkloadsRequest) -> ConvertResult<WorkloadFilters> {
    let mut phases = BTreeSet::new();
    for (index, &phase) in request.phases.iter().enumerate() {
        let path = format!("phases[{index}]");
        let phase = WorkloadPhase::from_i32(phase, &path)?;
        if !phases.insert(phase) {
            return Err(ConvertError::Duplicate {
                path,
                key: phase.to_string(),
            });
        }
    }
    Ok(WorkloadFilters {
        queue: opt_name_id::<QueueId>(request.queue_id.as_deref(), "queue_id")?,
        tenant: opt_name_id::<TenantId>(request.tenant_id.as_deref(), "tenant_id")?,
        phases,
    })
}

#[tonic::async_trait]
impl SchedulerService for SchedulerApi {
    async fn submit_workload(
        &self,
        request: Request<v1::SubmitWorkloadRequest>,
    ) -> Result<Response<v1::SubmitWorkloadResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::SubmitWorkload)?;
        let workload = call.convert(self.workload(request.into_inner().workload))?;
        let service = self.services.workloads.clone();
        let (id, revision) = call
            .run(move |caller| service.submit(caller, workload))
            .await?;
        Ok(call.respond(v1::SubmitWorkloadResponse {
            workload_id: id.to_string(),
            revision: revision.get(),
        }))
    }

    async fn withdraw_workload(
        &self,
        request: Request<v1::WithdrawWorkloadRequest>,
    ) -> Result<Response<v1::WithdrawWorkloadResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::WithdrawWorkload)?;
        let id: WorkloadId =
            call.convert(name_id(&request.get_ref().workload_id, "workload_id"))?;
        let service = self.services.workloads.clone();
        call.run(move |caller| service.withdraw(caller, &id))
            .await?;
        Ok(call.respond(v1::WithdrawWorkloadResponse {}))
    }

    async fn get_workload(
        &self,
        request: Request<v1::GetWorkloadRequest>,
    ) -> Result<Response<v1::GetWorkloadResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::GetWorkload)?;
        let id: WorkloadId =
            call.convert(name_id(&request.get_ref().workload_id, "workload_id"))?;
        let service = self.services.workloads.clone();
        let view = call
            .run(move |caller| {
                let (record, revision) = service.get(caller, &id)?;
                Ok(v1::WorkloadView::from(&service.view_of(&record, revision)))
            })
            .await?;
        Ok(call.respond(v1::GetWorkloadResponse { view: Some(view) }))
    }

    async fn list_workloads(
        &self,
        request: Request<v1::ListWorkloadsRequest>,
    ) -> Result<Response<v1::ListWorkloadsResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::ListWorkloads)?;
        let filters = call.convert(workload_filters(request.get_ref()))?;
        let page = page_request(request.into_inner().page);
        let service = self.services.workloads.clone();
        let response = call
            .run(move |caller| {
                let page = service.list(caller, &filters, &page).map_err(under_page)?;
                Ok(v1::ListWorkloadsResponse {
                    page: Some(page_info(&page)),
                    workloads: page
                        .items
                        .iter()
                        .map(|(record, revision)| {
                            v1::WorkloadView::from(&service.view_of(record, *revision))
                        })
                        .collect(),
                })
            })
            .await?;
        Ok(call.respond(response))
    }

    async fn resize_workload(
        &self,
        request: Request<v1::ResizeWorkloadRequest>,
    ) -> Result<Response<v1::ResizeWorkloadResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::ResizeWorkload)?;
        let id: WorkloadId =
            call.convert(name_id(&request.get_ref().workload_id, "workload_id"))?;
        let replicas = request.get_ref().replicas;
        let service = self.services.workloads.clone();
        let revision = call
            .run(move |caller| service.resize(caller, &id, replicas))
            .await?;
        Ok(call.respond(v1::ResizeWorkloadResponse {
            revision: revision.get(),
        }))
    }

    async fn preview_placement(
        &self,
        request: Request<v1::PreviewPlacementRequest>,
    ) -> Result<Response<v1::PreviewPlacementResponse>, Status> {
        use tracing::Instrument as _;

        let call = Call::begin(&self.state, &request, Operation::PreviewPlacement)?;
        let workload = call.convert(self.workload(request.into_inner().workload))?;
        // The preview takes itself to a blocking thread.
        let preview = self
            .services
            .workloads
            .preview(&call.caller, workload)
            .instrument(call.span.clone())
            .await;
        let preview = call.check(preview)?;
        Ok(call.respond(v1::PreviewPlacementResponse::from(&preview)))
    }

    async fn explain(
        &self,
        request: Request<v1::ExplainRequest>,
    ) -> Result<Response<v1::ExplainResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::Explain)?;
        let id: WorkloadId =
            call.convert(name_id(&request.get_ref().workload_id, "workload_id"))?;
        let service = self.services.workloads.clone();
        let latest = call.run(move |caller| service.explain(caller, &id)).await?;
        Ok(call.respond(v1::ExplainResponse {
            latest: latest.as_ref().map(v1::DecisionRecord::from),
        }))
    }

    async fn get_queue_status(
        &self,
        request: Request<v1::GetQueueStatusRequest>,
    ) -> Result<Response<v1::GetQueueStatusResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::GetQueueStatus)?;
        let queue: QueueId = call.convert(name_id(&request.get_ref().queue_id, "queue_id"))?;
        let service = self.services.cluster.clone();
        let status = call
            .run(move |caller| service.queue_status(caller, &queue))
            .await?;
        Ok(call.respond(v1::GetQueueStatusResponse::from(&status)))
    }

    async fn get_cluster_status(
        &self,
        request: Request<v1::GetClusterStatusRequest>,
    ) -> Result<Response<v1::GetClusterStatusResponse>, Status> {
        let call = Call::begin(&self.state, &request, Operation::GetClusterStatus)?;
        let service = self.services.cluster.clone();
        let (status, summary, free) = call
            .run(move |caller| service.cluster_status(caller))
            .await?;
        Ok(call.respond(cluster_status_response(&status, &summary, &free)))
    }

    type WatchNoticesStream = ResponseStream<v1::WatchNoticesResponse>;

    async fn watch_notices(
        &self,
        request: Request<v1::WatchNoticesRequest>,
    ) -> Result<Response<Self::WatchNoticesStream>, Status> {
        let call = Call::begin(&self.state, &request, Operation::WatchNotices)?;
        let from_cycle = request.get_ref().from_cycle;
        let stream = call.check(watch_notices(&self.state, &call.caller, from_cycle))?;
        let ended = call.stream_end();
        let stream = stream.into_stream().map(move |event| match event {
            Ok(event) => {
                let (id, notice) = &event.item;
                Ok(v1::WatchNoticesResponse {
                    event: Some(v1::NoticeEvent::from((id.cycle, id.seq, id.index, notice))),
                })
            }
            Err(error) => Err(ended(&error)),
        });
        Ok(call.respond(Box::pin(stream) as Self::WatchNoticesStream))
    }

    type WatchDecisionsStream = ResponseStream<v1::WatchDecisionsResponse>;

    async fn watch_decisions(
        &self,
        request: Request<v1::WatchDecisionsRequest>,
    ) -> Result<Response<Self::WatchDecisionsStream>, Status> {
        let call = Call::begin(&self.state, &request, Operation::WatchDecisions)?;
        let workload = call.convert(opt_name_id::<WorkloadId>(
            request.get_ref().workload_id.as_deref(),
            "workload_id",
        ))?;
        let stream = call.check(watch_decisions(
            &self.state,
            &call.caller,
            workload,
            request.get_ref().from_cycle,
        ))?;
        let ended = call.stream_end();
        let stream = stream.into_stream().map(move |event| match event {
            Ok(event) => Ok(v1::WatchDecisionsResponse {
                record: Some(v1::DecisionRecord::from(&event.item)),
            }),
            Err(error) => Err(ended(&error)),
        });
        Ok(call.respond(Box::pin(stream) as Self::WatchDecisionsStream))
    }
}
