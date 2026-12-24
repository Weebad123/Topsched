//! The generated code, end to end: from the `.proto` files to a client
//! that calls a server.
//!
//! A small scheduler that lives in memory implements both generated
//! server traits. The generated clients are put straight on top of the
//! generated servers, with nothing in between but a recorder of the paths
//! called, so every request is encoded by the client's codec, routed by
//! the server's generated dispatch, decoded, answered, encoded again and
//! decoded by the client: every byte of the generated code is on the path.
//! The recorder then proves that every RPC of the descriptor was called.
//!
//! The same pair is then put on a real socket, when the crate is built
//! with its transport, and a few messages are held to bytes written out
//! by hand: the numbers and the types of the schema, as the generated
//! code puts them on the wire.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use prost::Message;
use prost_types::FileDescriptorSet;
use tonic::codegen::tokio_stream;
use tonic::codegen::{http, Context, Poll, Service};
use tonic::{Code, Request, Response, Status};
use topsched_proto::convert::{detail_from_status, error_detail, status_from_detail};
use topsched_proto::v1;
use topsched_proto::v1::admin_service_client::AdminServiceClient;
use topsched_proto::v1::admin_service_server::{AdminService, AdminServiceServer};
use topsched_proto::v1::scheduler_service_client::SchedulerServiceClient;
use topsched_proto::v1::scheduler_service_server::{SchedulerService, SchedulerServiceServer};
use topsched_proto::{FILE_DESCRIPTOR_SET, PACKAGE};

// ---------------------------------------------------------------------
// A scheduler in memory
// ---------------------------------------------------------------------

#[derive(Default)]
struct State {
    revision: u64,
    bootstrap: Option<v1::BootstrapRequest>,
    workloads: BTreeMap<String, v1::WorkloadView>,
    decisions: Vec<v1::DecisionRecord>,
    notices: Vec<v1::NoticeEvent>,
    signals: Vec<v1::Signal>,
    health: Vec<v1::HealthRecord>,
    allocations: Vec<v1::Allocation>,
    reservations: Vec<v1::Reservation>,
    domains: Vec<v1::Domain>,
    policy: (String, u32, String),
    cycles_asked: u32,
}

#[derive(Clone, Default)]
struct Fake {
    state: Arc<Mutex<State>>,
}

/// A status as the API sends it: its `ErrorDetail` in the details.
fn refuse(code: v1::ErrorCode, field_path: &str, message: &str) -> Status {
    status_from_detail(&error_detail(code, field_path, message))
}

fn detail_of(status: &Status) -> v1::ErrorDetail {
    detail_from_status(status).expect("the details hold an ErrorDetail")
}

/// One page of `items`: the token is the index the page starts at.
fn page_of<T: Clone>(
    items: &[T],
    page: Option<&v1::PageRequest>,
) -> Result<(Vec<T>, v1::PageInfo), Status> {
    let (size, token) = page.map_or((0, ""), |page| {
        (page.page_size as usize, page.page_token.as_str())
    });
    let start: usize = if token.is_empty() {
        0
    } else {
        token.parse().map_err(|_| {
            refuse(
                v1::ErrorCode::InvalidArgument,
                "page.page_token",
                "not a token of this list",
            )
        })?
    };
    let end = if size == 0 {
        items.len()
    } else {
        items.len().min(start + size)
    };
    let next = if end < items.len() {
        end.to_string()
    } else {
        String::new()
    };
    Ok((
        items[start.min(end)..end].to_vec(),
        v1::PageInfo {
            next_page_token: next,
            total: Some(items.len() as u64),
            revision: None,
        },
    ))
}

fn h100() -> v1::GpuModel {
    v1::GpuModel {
        kind: Some(v1::gpu_model::Kind::Known(
            v1::KnownGpuModel::H100Sxm as i32,
        )),
    }
}

fn gpus_asked(workload: &v1::Workload) -> u32 {
    workload
        .role_sets
        .iter()
        .map(|role| role.replicas * role.gpus_per_replica)
        .sum()
}

type Stream<T> = tokio_stream::Iter<std::vec::IntoIter<Result<T, Status>>>;

#[tonic::async_trait]
impl SchedulerService for Fake {
    async fn submit_workload(
        &self,
        request: Request<v1::SubmitWorkloadRequest>,
    ) -> Result<Response<v1::SubmitWorkloadResponse>, Status> {
        let workload = request.into_inner().workload.ok_or_else(|| {
            refuse(
                v1::ErrorCode::InvalidArgument,
                "workload",
                "a workload is required",
            )
        })?;
        let mut state = self.state.lock().unwrap();
        if state.workloads.contains_key(&workload.id) {
            return Err(refuse(
                v1::ErrorCode::AlreadyExists,
                "workload.id",
                "a workload of this ID exists",
            ));
        }
        state.revision += 1;
        let revision = state.revision;
        let id = workload.id.clone();
        state.decisions.push(v1::DecisionRecord {
            cycle: revision,
            revision,
            policy_fingerprint: 0x5eed,
            workload_id: Some(id.clone()),
            kind: v1::DecisionKind::Pending as i32,
            admission: Some("queued".to_owned()),
            scope_domain_id: None,
            score: None,
            top_reasons: vec![v1::Reason {
                code: v1::ReasonCode::QuotaExceeded as i32,
                level: Some(v1::TopologyLevel::Site as i32),
                domain_id: Some(0),
                detail: String::new(),
                count: 1,
            }],
            notes: Vec::new(),
        });
        state.workloads.insert(
            id.clone(),
            v1::WorkloadView {
                status: Some(v1::WorkloadStatus {
                    phase: v1::WorkloadPhase::Pending as i32,
                    pending_since_ms: Some(workload.submitted_at_ms),
                    ..Default::default()
                }),
                spec: Some(workload),
                revision,
            },
        );
        Ok(Response::new(v1::SubmitWorkloadResponse {
            workload_id: id,
            revision,
        }))
    }

    async fn withdraw_workload(
        &self,
        request: Request<v1::WithdrawWorkloadRequest>,
    ) -> Result<Response<v1::WithdrawWorkloadResponse>, Status> {
        let workload_id = request.into_inner().workload_id;
        let mut state = self.state.lock().unwrap();
        if !state.workloads.contains_key(&workload_id) {
            return Err(refuse(
                v1::ErrorCode::NotFound,
                "workload_id",
                "no such workload",
            ));
        }
        state.signals.push(v1::Signal {
            kind: Some(v1::signal::Kind::Withdraw(v1::signal::Withdraw {
                workload_id,
            })),
        });
        Ok(Response::new(v1::WithdrawWorkloadResponse {}))
    }

    async fn get_workload(
        &self,
        request: Request<v1::GetWorkloadRequest>,
    ) -> Result<Response<v1::GetWorkloadResponse>, Status> {
        let state = self.state.lock().unwrap();
        let view = state
            .workloads
            .get(&request.into_inner().workload_id)
            .cloned()
            .ok_or_else(|| refuse(v1::ErrorCode::NotFound, "workload_id", "no such workload"))?;
        Ok(Response::new(v1::GetWorkloadResponse { view: Some(view) }))
    }

    async fn list_workloads(
        &self,
        request: Request<v1::ListWorkloadsRequest>,
    ) -> Result<Response<v1::ListWorkloadsResponse>, Status> {
        let request = request.into_inner();
        let state = self.state.lock().unwrap();
        let matching: Vec<v1::WorkloadView> = state
            .workloads
            .values()
            .filter(|view| {
                let spec = view.spec.as_ref().unwrap();
                let phase = view.status.as_ref().unwrap().phase;
                request
                    .queue_id
                    .as_ref()
                    .is_none_or(|q| *q == spec.queue_id)
                    && request
                        .tenant_id
                        .as_ref()
                        .is_none_or(|t| *t == spec.tenant_id)
                    && (request.phases.is_empty() || request.phases.contains(&phase))
            })
            .cloned()
            .collect();
        let (workloads, page) = page_of(&matching, request.page.as_ref())?;
        Ok(Response::new(v1::ListWorkloadsResponse {
            workloads,
            page: Some(page),
        }))
    }

    async fn resize_workload(
        &self,
        request: Request<v1::ResizeWorkloadRequest>,
    ) -> Result<Response<v1::ResizeWorkloadResponse>, Status> {
        let request = request.into_inner();
        let mut state = self.state.lock().unwrap();
        if !state.workloads.contains_key(&request.workload_id) {
            return Err(refuse(
                v1::ErrorCode::NotFound,
                "workload_id",
                "no such workload",
            ));
        }
        if request.replicas == 0 {
            return Err(refuse(
                v1::ErrorCode::InvalidArgument,
                "replicas",
                "a workload has at least one replica",
            ));
        }
        state.signals.push(v1::Signal {
            kind: Some(v1::signal::Kind::ScaleReplicas(v1::signal::ScaleReplicas {
                workload_id: request.workload_id,
                replicas: request.replicas,
            })),
        });
        Ok(Response::new(v1::ResizeWorkloadResponse {
            revision: state.revision,
        }))
    }

    async fn preview_placement(
        &self,
        request: Request<v1::PreviewPlacementRequest>,
    ) -> Result<Response<v1::PreviewPlacementResponse>, Status> {
        let workload = request.into_inner().workload.ok_or_else(|| {
            refuse(
                v1::ErrorCode::InvalidArgument,
                "workload",
                "a workload is required",
            )
        })?;
        let gpus = gpus_asked(&workload);
        // The cluster of this scheduler has four GPUs.
        if gpus > 4 {
            return Ok(Response::new(v1::PreviewPlacementResponse {
                placeable: false,
                reasons: Some(v1::ReasonTrail {
                    reasons: vec![v1::Reason {
                        code: v1::ReasonCode::NoNvlinkDomainFits as i32,
                        level: Some(v1::TopologyLevel::NvlinkDomain as i32),
                        domain_id: None,
                        detail: format!("{gpus} asked, 4 free"),
                        count: 1,
                    }],
                }),
                ..Default::default()
            }));
        }
        Ok(Response::new(v1::PreviewPlacementResponse {
            placeable: true,
            ranks: (0..gpus)
                .map(|rank| v1::RankAssignment {
                    rank,
                    role: workload.role_sets[0].name.clone(),
                    gpu_id: rank,
                    // GPU 0 has its NIC numbered 0: present, and zero.
                    nic_id: (rank % 2 == 0).then_some(rank / 2),
                })
                .collect(),
            spares: vec![3],
            score: Some(v1::ScoreBreakdown {
                terms: vec![
                    v1::ScoreTermValue {
                        term: v1::ScoreTerm::Hops as i32,
                        value: 2,
                    },
                    v1::ScoreTermValue {
                        term: v1::ScoreTerm::Fragmentation as i32,
                        value: 0,
                    },
                ],
                total: 20,
            }),
            scope_domain_id: Some(0),
            reasons: None,
        }))
    }

    async fn explain(
        &self,
        request: Request<v1::ExplainRequest>,
    ) -> Result<Response<v1::ExplainResponse>, Status> {
        let workload_id = request.into_inner().workload_id;
        let state = self.state.lock().unwrap();
        if !state.workloads.contains_key(&workload_id) {
            return Err(refuse(
                v1::ErrorCode::NotFound,
                "workload_id",
                "no such workload",
            ));
        }
        let latest = state
            .decisions
            .iter()
            .rev()
            .find(|record| record.workload_id.as_deref() == Some(workload_id.as_str()))
            .cloned();
        Ok(Response::new(v1::ExplainResponse { latest }))
    }

    async fn get_queue_status(
        &self,
        request: Request<v1::GetQueueStatusRequest>,
    ) -> Result<Response<v1::GetQueueStatusResponse>, Status> {
        let queue_id = request.into_inner().queue_id;
        let state = self.state.lock().unwrap();
        let waiting: Vec<&v1::WorkloadView> = state
            .workloads
            .values()
            .filter(|view| view.spec.as_ref().unwrap().queue_id == queue_id)
            .collect();
        Ok(Response::new(v1::GetQueueStatusResponse {
            pending: waiting.len() as u32,
            running: 0,
            // Far over its share: more than 32 bits hold.
            standing_bp: 5_000_000_000,
            usage: vec![v1::QueueQuotaUsage {
                model: Some(h100()),
                guaranteed: 64,
                limit: 128,
                in_use: 0,
            }],
            reservations: state.reservations.clone(),
            order: waiting
                .iter()
                .enumerate()
                .map(|(position, view)| v1::QueuedWorkload {
                    workload_id: view.spec.as_ref().unwrap().id.clone(),
                    position: position as u32,
                    // The first is at its own priority; the rest are below zero.
                    effective_priority: 1_000 - 2_000 * position as i64,
                })
                .collect(),
        }))
    }

    async fn get_cluster_status(
        &self,
        _: Request<v1::GetClusterStatusRequest>,
    ) -> Result<Response<v1::GetClusterStatusResponse>, Status> {
        let state = self.state.lock().unwrap();
        Ok(Response::new(v1::GetClusterStatusResponse {
            leader: true,
            epoch: 5,
            mirror_revision: state.revision,
            last_cycle_ms: (state.cycles_asked > 0).then_some(1_765_152_000_000),
            pending: state.workloads.len() as u32,
            running: 0,
            free_gpus: vec![v1::GpuModelCount {
                model: Some(h100()),
                count: 4,
            }],
            topology: Some(summary(&state.domains)),
        }))
    }

    type WatchNoticesStream = Stream<v1::WatchNoticesResponse>;

    async fn watch_notices(
        &self,
        request: Request<v1::WatchNoticesRequest>,
    ) -> Result<Response<Self::WatchNoticesStream>, Status> {
        let from = request.into_inner().from_cycle.unwrap_or(0);
        let state = self.state.lock().unwrap();
        let events: Vec<Result<v1::WatchNoticesResponse, Status>> = state
            .notices
            .iter()
            .filter(|event| event.cycle >= from)
            .cloned()
            .map(|event| Ok(v1::WatchNoticesResponse { event: Some(event) }))
            .collect();
        Ok(Response::new(tokio_stream::iter(events)))
    }

    type WatchDecisionsStream = Stream<v1::WatchDecisionsResponse>;

    async fn watch_decisions(
        &self,
        request: Request<v1::WatchDecisionsRequest>,
    ) -> Result<Response<Self::WatchDecisionsStream>, Status> {
        let only = request.into_inner().workload_id;
        let state = self.state.lock().unwrap();
        let mut records: Vec<Result<v1::WatchDecisionsResponse, Status>> = state
            .decisions
            .iter()
            .filter(|record| only.is_none() || record.workload_id == only)
            .cloned()
            .map(|record| {
                Ok(v1::WatchDecisionsResponse {
                    record: Some(record),
                })
            })
            .collect();
        // A watch of a workload that is not there ends in an error, after
        // whatever it had to say: here, nothing.
        if let Some(workload_id) = &only {
            if !state.workloads.contains_key(workload_id) {
                records.push(Err(refuse(
                    v1::ErrorCode::NotFound,
                    "workload_id",
                    "no such workload",
                )));
            }
        }
        Ok(Response::new(tokio_stream::iter(records)))
    }
}

fn summary(domains: &[v1::Domain]) -> v1::TopologySummary {
    let mut levels: BTreeMap<i32, u32> = BTreeMap::new();
    for domain in domains {
        *levels.entry(domain.level).or_default() += 1;
    }
    v1::TopologySummary {
        domain_count: domains.len() as u32,
        node_count: 2,
        gpu_count: 4,
        nic_count: 2,
        switch_count: 1,
        link_count: 2,
        levels: levels
            .into_iter()
            .map(|(level, count)| v1::LevelCount { level, count })
            .collect(),
        gpu_models: vec![v1::GpuModelCount {
            model: Some(h100()),
            count: 4,
        }],
    }
}

fn component(kind: v1::component_ref::Kind) -> Option<v1::ComponentRef> {
    Some(v1::ComponentRef { kind: Some(kind) })
}

fn quarantined(kind: v1::component_ref::Kind, why: &str) -> v1::HealthRecord {
    v1::HealthRecord {
        component: component(kind),
        state: v1::HealthState::Quarantined as i32,
        risk: 10_000,
        reasons: vec![why.to_owned()],
        since_ms: 1_765_152_000_000,
    }
}

#[tonic::async_trait]
impl AdminService for Fake {
    async fn bootstrap(
        &self,
        request: Request<v1::BootstrapRequest>,
    ) -> Result<Response<v1::BootstrapResponse>, Status> {
        let request = request.into_inner();
        if request.topology.is_none() {
            return Err(refuse(
                v1::ErrorCode::InvalidArgument,
                "topology",
                "a topology is required",
            ));
        }
        let mut state = self.state.lock().unwrap();
        let changed = state.bootstrap.as_ref() != Some(&request);
        if changed {
            if state.bootstrap.is_some() {
                return Err(refuse(
                    v1::ErrorCode::FailedPrecondition,
                    "",
                    "the store holds another cluster",
                ));
            }
            state.revision += 1;
            state.policy = ("default".to_owned(), 1, request.policy_toml.clone());
            state.domains = vec![
                v1::Domain {
                    id: 0,
                    level: v1::TopologyLevel::Site as i32,
                    parent_id: None,
                    name: "site".to_owned(),
                    labels: Vec::new(),
                },
                v1::Domain {
                    id: 1,
                    level: v1::TopologyLevel::Leaf as i32,
                    // The site is domain 0: present, and zero.
                    parent_id: Some(0),
                    name: "leaf0".to_owned(),
                    labels: vec![v1::Label {
                        key: "rack".to_owned(),
                        value: "r12".to_owned(),
                    }],
                },
                v1::Domain {
                    id: 2,
                    level: v1::TopologyLevel::Leaf as i32,
                    parent_id: Some(0),
                    name: "leaf1".to_owned(),
                    labels: Vec::new(),
                },
            ];
            state.bootstrap = Some(request);
        }
        Ok(Response::new(v1::BootstrapResponse {
            revision: state.revision,
            changed,
        }))
    }

    async fn get_topology(
        &self,
        request: Request<v1::GetTopologyRequest>,
    ) -> Result<Response<v1::GetTopologyResponse>, Status> {
        let request = request.into_inner();
        let state = self.state.lock().unwrap();
        let matching: Vec<v1::Domain> = state
            .domains
            .iter()
            .filter(|domain| request.level.is_none_or(|level| level == domain.level))
            .cloned()
            .collect();
        let (domains, page) = page_of(&matching, request.page.as_ref())?;
        Ok(Response::new(v1::GetTopologyResponse {
            summary: Some(summary(&state.domains)),
            domains,
            page: Some(page),
        }))
    }

    async fn get_topology_spec(
        &self,
        _: Request<v1::GetTopologySpecRequest>,
    ) -> Result<Response<v1::GetTopologySpecResponse>, Status> {
        let state = self.state.lock().unwrap();
        let spec = state
            .bootstrap
            .as_ref()
            .and_then(|bootstrap| bootstrap.topology.clone())
            .ok_or_else(|| refuse(v1::ErrorCode::NotFound, "", "no topology is stored"))?;
        Ok(Response::new(v1::GetTopologySpecResponse {
            spec: Some(spec),
        }))
    }

    async fn get_domain(
        &self,
        request: Request<v1::GetDomainRequest>,
    ) -> Result<Response<v1::GetDomainResponse>, Status> {
        let id = request.into_inner().domain_id;
        let state = self.state.lock().unwrap();
        let domain = state
            .domains
            .iter()
            .find(|domain| domain.id == id)
            .cloned()
            .ok_or_else(|| refuse(v1::ErrorCode::NotFound, "domain_id", "no such domain"))?;
        Ok(Response::new(v1::GetDomainResponse {
            children: state
                .domains
                .iter()
                .filter(|child| child.parent_id == Some(id))
                .cloned()
                .collect(),
            gpus: vec![v1::Gpu {
                id: 0,
                node_id: 0,
                spec: Some(v1::GpuSpec {
                    model: Some(h100()),
                    memory_mib: 81_920,
                    nvlink_bandwidth_mbps: 7_200_000,
                    mig_capable: true,
                }),
                nvlink_domain_id: 3,
                pcie_switch_id: 4,
                numa_node: 0,
            }],
            uplinks: vec![v1::Link {
                id: 0,
                a: Some(v1::Endpoint {
                    kind: Some(v1::endpoint::Kind::NicId(0)),
                }),
                b: Some(v1::Endpoint {
                    kind: Some(v1::endpoint::Kind::SwitchId(0)),
                }),
                kind: v1::LinkKind::Infiniband as i32,
                bandwidth_mbps: 400_000,
                oversubscription_bp: 10_000,
            }],
            free: vec![v1::GpuModelCount {
                model: Some(h100()),
                count: 4,
            }],
            domain: Some(domain),
        }))
    }

    async fn list_allocations(
        &self,
        request: Request<v1::ListAllocationsRequest>,
    ) -> Result<Response<v1::ListAllocationsResponse>, Status> {
        let request = request.into_inner();
        let state = self.state.lock().unwrap();
        let matching: Vec<v1::Allocation> = state
            .allocations
            .iter()
            .filter(|allocation| {
                (request.states.is_empty() || request.states.contains(&allocation.state))
                    && request
                        .workload_id
                        .as_ref()
                        .is_none_or(|id| *id == allocation.workload_id)
            })
            .cloned()
            .collect();
        let (allocations, page) = page_of(&matching, request.page.as_ref())?;
        Ok(Response::new(v1::ListAllocationsResponse {
            allocations,
            page: Some(page),
        }))
    }

    async fn list_reservations(
        &self,
        request: Request<v1::ListReservationsRequest>,
    ) -> Result<Response<v1::ListReservationsResponse>, Status> {
        let request = request.into_inner();
        let state = self.state.lock().unwrap();
        let matching: Vec<v1::Reservation> = state
            .reservations
            .iter()
            .filter(|reservation| {
                (request.states.is_empty() || request.states.contains(&reservation.state))
                    && request
                        .workload_id
                        .as_ref()
                        .is_none_or(|id| *id == reservation.workload_id)
            })
            .cloned()
            .collect();
        let (reservations, page) = page_of(&matching, request.page.as_ref())?;
        Ok(Response::new(v1::ListReservationsResponse {
            reservations,
            page: Some(page),
        }))
    }

    async fn push_signal(
        &self,
        request: Request<v1::PushSignalRequest>,
    ) -> Result<Response<v1::PushSignalResponse>, Status> {
        let signal = request
            .into_inner()
            .signal
            .filter(|signal| signal.kind.is_some())
            .ok_or_else(|| {
                refuse(
                    v1::ErrorCode::InvalidArgument,
                    "signal",
                    "a signal of some kind is required",
                )
            })?;
        self.state.lock().unwrap().signals.push(signal);
        Ok(Response::new(v1::PushSignalResponse {}))
    }

    async fn set_health(
        &self,
        request: Request<v1::SetHealthRequest>,
    ) -> Result<Response<v1::SetHealthResponse>, Status> {
        let record = request.into_inner().record.ok_or_else(|| {
            refuse(
                v1::ErrorCode::InvalidArgument,
                "record",
                "a record is required",
            )
        })?;
        let mut state = self.state.lock().unwrap();
        state.revision += 1;
        state.health.push(record);
        Ok(Response::new(v1::SetHealthResponse {
            revision: state.revision,
        }))
    }

    async fn inject_fault(
        &self,
        request: Request<v1::InjectFaultRequest>,
    ) -> Result<Response<v1::InjectFaultResponse>, Status> {
        use v1::component_ref::Kind as Component;
        use v1::fault_spec::Kind as Fault;
        let fault = request
            .into_inner()
            .fault
            .and_then(|fault| fault.kind)
            .ok_or_else(|| {
                refuse(
                    v1::ErrorCode::InvalidArgument,
                    "fault",
                    "a fault of some kind is required",
                )
            })?;
        let applied = match fault {
            Fault::GpuFault(gpu) => vec![v1::HealthRecord {
                component: component(Component::GpuId(gpu.gpu_id)),
                state: gpu.state,
                risk: 5_000,
                reasons: vec![gpu.reason],
                since_ms: 1_765_152_000_000,
            }],
            Fault::LinkDown(link) => {
                vec![quarantined(Component::LinkId(link.link_id), "link down")]
            }
            // The node, and the two GPUs in it.
            Fault::NodeDown(node) => vec![
                quarantined(Component::NodeId(node.node_id), "node down"),
                quarantined(Component::GpuId(node.node_id * 2), "node down"),
                quarantined(Component::GpuId(node.node_id * 2 + 1), "node down"),
            ],
            Fault::PlaneDown(plane) => {
                vec![quarantined(
                    Component::PlaneId(plane.plane_id),
                    "plane down",
                )]
            }
            Fault::RepairComponent(repair) => vec![v1::HealthRecord {
                component: repair.component,
                state: v1::HealthState::Healthy as i32,
                risk: 0,
                reasons: Vec::new(),
                since_ms: 1_765_152_000_000,
            }],
        };
        let mut state = self.state.lock().unwrap();
        state.revision += 1;
        state.health.extend(applied.iter().cloned());
        Ok(Response::new(v1::InjectFaultResponse {
            applied,
            revision: state.revision,
        }))
    }

    async fn trigger_cycle(
        &self,
        _: Request<v1::TriggerCycleRequest>,
    ) -> Result<Response<v1::TriggerCycleResponse>, Status> {
        self.state.lock().unwrap().cycles_asked += 1;
        Ok(Response::new(v1::TriggerCycleResponse { accepted: true }))
    }

    async fn get_policy(
        &self,
        _: Request<v1::GetPolicyRequest>,
    ) -> Result<Response<v1::GetPolicyResponse>, Status> {
        let state = self.state.lock().unwrap();
        let (name, version, policy_toml) = state.policy.clone();
        Ok(Response::new(v1::GetPolicyResponse {
            fingerprint: u64::from(version) << 40 | policy_toml.len() as u64,
            name,
            version,
            policy_toml,
        }))
    }

    async fn set_policy(
        &self,
        request: Request<v1::SetPolicyRequest>,
    ) -> Result<Response<v1::SetPolicyResponse>, Status> {
        let request = request.into_inner();
        let mut state = self.state.lock().unwrap();
        if request
            .expected_revision
            .is_some_and(|expected| expected != state.revision)
        {
            return Err(refuse(
                v1::ErrorCode::Conflict,
                "expected_revision",
                "the store moved on",
            ));
        }
        if request.version <= state.policy.1 {
            return Err(refuse(
                v1::ErrorCode::AlreadyExists,
                "version",
                "a version that exists is never overwritten",
            ));
        }
        state.revision += 1;
        state.policy = (request.name, request.version, request.policy_toml);
        Ok(Response::new(v1::SetPolicyResponse {
            revision: state.revision,
        }))
    }

    async fn get_metrics(
        &self,
        _: Request<v1::GetMetricsRequest>,
    ) -> Result<Response<v1::GetMetricsResponse>, Status> {
        let state = self.state.lock().unwrap();
        Ok(Response::new(v1::GetMetricsResponse {
            prometheus_text: format!(
                "# TYPE topsched_cycles_asked counter\ntopsched_cycles_asked {}\n\
                 # TYPE topsched_signals counter\ntopsched_signals {}\n",
                state.cycles_asked,
                state.signals.len()
            ),
        }))
    }
}

// ---------------------------------------------------------------------
// The client on top of the server, and a record of what was called
// ---------------------------------------------------------------------

/// A service that notes the path of every request on its way through.
#[derive(Clone)]
struct Recording<S> {
    inner: S,
    paths: Arc<Mutex<Vec<String>>>,
}

impl<S, B> Service<http::Request<B>> for Recording<S>
where
    S: Service<http::Request<B>>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = S::Future;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        self.paths
            .lock()
            .unwrap()
            .push(request.uri().path().to_owned());
        self.inner.call(request)
    }
}

type Scheduler = SchedulerServiceClient<Recording<SchedulerServiceServer<Fake>>>;
type Admin = AdminServiceClient<Recording<AdminServiceServer<Fake>>>;

/// Both generated clients, each on its generated server, over one
/// scheduler; and the paths they call.
fn pair() -> (Scheduler, Admin, Fake, Arc<Mutex<Vec<String>>>) {
    let fake = Fake::default();
    let paths = Arc::new(Mutex::new(Vec::new()));
    let scheduler = SchedulerServiceClient::new(Recording {
        inner: SchedulerServiceServer::new(fake.clone()),
        paths: Arc::clone(&paths),
    });
    let admin = AdminServiceClient::new(Recording {
        inner: AdminServiceServer::new(fake.clone()),
        paths: Arc::clone(&paths),
    });
    (scheduler, admin, fake, paths)
}

/// Every RPC of the descriptor the crate ships, as the path it is called
/// at: `/package.Service/Method`.
fn rpc_paths() -> BTreeSet<String> {
    let fds = FileDescriptorSet::decode(FILE_DESCRIPTOR_SET).unwrap();
    fds.file
        .iter()
        .flat_map(|file| {
            file.service.iter().flat_map(move |service| {
                service.method.iter().map(move |method| {
                    format!("/{}.{}/{}", file.package(), service.name(), method.name())
                })
            })
        })
        .collect()
}

// ---------------------------------------------------------------------
// What is sent
// ---------------------------------------------------------------------

/// A workload with every kind of field the schema has: nested messages,
/// oneofs, optional scalars, repeated messages and enums.
fn workload(id: &str, replicas: u32) -> v1::Workload {
    v1::Workload {
        id: id.to_owned(),
        tenant_id: "acme".to_owned(),
        project_id: "research".to_owned(),
        queue_id: "training".to_owned(),
        priority_class: "normal".to_owned(),
        kind: v1::WorkloadKind::Training as i32,
        role_sets: vec![v1::RoleSet {
            name: "worker".to_owned(),
            replicas,
            gpus_per_replica: 2,
            shape: None,
            comm: None,
        }],
        constraints: Some(v1::Constraints {
            gpu: Some(v1::GpuSelector {
                kind: Some(v1::gpu_selector::Kind::Model(h100())),
            }),
            ..Default::default()
        }),
        preferences: Some(v1::Preferences {
            bias: v1::PlacementBias::Pack as i32,
            // Present, and zero: no crossing is acceptable.
            max_oversubscribed_crossings: Some(0),
            ..Default::default()
        }),
        spares: None,
        lifecycle: None,
        submitted_at_ms: 1_765_152_000_000,
    }
}

fn bootstrap_request() -> v1::BootstrapRequest {
    v1::BootstrapRequest {
        topology: Some(v1::TopologySpec {
            kind: Some(v1::topology_spec::Kind::Generated(v1::GeneratorSpec {
                kind: Some(v1::generator_spec::Kind::HgxSuperpod(
                    v1::HgxSuperpodParams {
                        num_sus: Some(1),
                        ..Default::default()
                    },
                )),
            })),
        }),
        tenants: vec![v1::Tenant {
            id: "acme".to_owned(),
            display_name: "ACME".to_owned(),
        }],
        projects: vec![v1::Project {
            id: "research".to_owned(),
            tenant_id: "acme".to_owned(),
        }],
        queues: vec![v1::Queue {
            id: "training".to_owned(),
            tenant_id: "acme".to_owned(),
            project_id: "research".to_owned(),
            fair_share_weight: 10,
            quota: vec![v1::QuotaEntry {
                model: Some(h100()),
                guaranteed: 64,
                limit: 128,
            }],
            allowed_priority_classes: vec!["normal".to_owned()],
            cohort: None,
        }],
        classes: vec![v1::PriorityClass {
            name: "normal".to_owned(),
            value: 0,
            preemptible: true,
            can_preempt: false,
        }],
        policy_toml: String::new(),
    }
}

fn allocation(id: &str, workload_id: &str, state: v1::AllocationState) -> v1::Allocation {
    v1::Allocation {
        id: id.to_owned(),
        workload_id: workload_id.to_owned(),
        attempt: 1,
        epoch: 5,
        ranks: vec![
            v1::RankAssignment {
                rank: 0,
                role: "worker".to_owned(),
                gpu_id: 0,
                nic_id: Some(0),
            },
            v1::RankAssignment {
                rank: 1,
                role: "worker".to_owned(),
                gpu_id: 1,
                nic_id: None,
            },
        ],
        partitions: vec![v1::PartitionClaim {
            nvlink_domain_id: 3,
            gpu_ids: vec![0, 1],
        }],
        isolation: Some(v1::IsolationClaim {
            kind: Some(v1::isolation_claim::Kind::IbPkey(0x8001)),
        }),
        bandwidth: vec![v1::BandwidthReservation {
            link_id: 0,
            mbps: 100_000,
        }],
        spares: vec![3],
        state: state as i32,
    }
}

fn reservation(id: &str, state: v1::ReservationState) -> v1::Reservation {
    v1::Reservation {
        id: id.to_owned(),
        workload_id: "train-big".to_owned(),
        claims: vec![v1::DomainClaim {
            domain_id: 1,
            gpus: 8,
        }],
        created_at_ms: 1_765_152_000_000,
        expected_start_ms: 1_765_152_600_000,
        expires_at_ms: 1_765_153_200_000,
        state: state as i32,
    }
}

/// One notice of every kind, each numbered as the engine numbers them.
fn notices() -> Vec<v1::NoticeEvent> {
    use v1::notice::Kind;
    let kinds = vec![
        Kind::CheckpointRequested(v1::notice::CheckpointRequested {
            workload_id: "batch-9".to_owned(),
            deadline_ms: 1_765_152_060_000,
            reason: Some(v1::Reason {
                code: v1::ReasonCode::QuotaExceeded as i32,
                level: None,
                domain_id: None,
                detail: "preempted".to_owned(),
                count: 1,
            }),
        }),
        Kind::PreemptRequested(v1::notice::PreemptRequested {
            victim_id: "batch-9".to_owned(),
            allocation_id: "alloc-1".to_owned(),
            requester_id: "train-a".to_owned(),
            deadline_ms: 1_765_152_060_000,
        }),
        Kind::ReleaseRequested(v1::notice::ReleaseRequested {
            allocation_id: "alloc-1".to_owned(),
        }),
        Kind::RebindRequired(v1::notice::RebindRequired {
            allocation_id: "alloc-2".to_owned(),
            added: vec![3],
            removed: vec![0],
        }),
        Kind::ReservationCreated(v1::notice::ReservationCreated {
            reservation_id: "resv-1".to_owned(),
        }),
        Kind::Warning(v1::notice::Warning {
            code: "unknown-allocation".to_owned(),
            detail: "a signal named alloc-0".to_owned(),
        }),
    ];
    kinds
        .into_iter()
        .enumerate()
        .map(|(index, kind)| v1::NoticeEvent {
            // Two cycles, three notices each.
            cycle: 7 + (index / 3) as u64,
            seq: 0,
            index: (index % 3) as u32,
            notice: Some(v1::Notice { kind: Some(kind) }),
        })
        .collect()
}

/// One signal of every kind.
fn signals() -> Vec<v1::Signal> {
    use v1::signal::Kind;
    let allocation_id = || "alloc-1".to_owned();
    let workload_id = || "train-a".to_owned();
    [
        Kind::FabricReady(v1::signal::FabricReady {
            allocation_id: allocation_id(),
        }),
        Kind::FabricFailed(v1::signal::FabricFailed {
            allocation_id: allocation_id(),
            detail: "pkey table full".to_owned(),
        }),
        Kind::Bound(v1::signal::Bound {
            allocation_id: allocation_id(),
        }),
        Kind::BindFailed(v1::signal::BindFailed {
            allocation_id: allocation_id(),
            detail: "node gone".to_owned(),
        }),
        Kind::Started(v1::signal::Started {
            allocation_id: allocation_id(),
        }),
        Kind::JobFinished(v1::signal::JobFinished {
            workload_id: workload_id(),
        }),
        Kind::ReleaseConfirmed(v1::signal::ReleaseConfirmed {
            allocation_id: allocation_id(),
        }),
        Kind::CheckpointAck(v1::signal::CheckpointAck {
            workload_id: workload_id(),
        }),
        Kind::Withdraw(v1::signal::Withdraw {
            workload_id: workload_id(),
        }),
        Kind::AdmissionCheck(v1::signal::AdmissionCheck {
            workload_id: workload_id(),
            check: "budget".to_owned(),
            state: Some(v1::CheckState {
                kind: Some(v1::check_state::Kind::Rejected(
                    v1::check_state::Rejected {},
                )),
            }),
        }),
        Kind::SpareSwap(v1::signal::SpareSwap {
            allocation_id: allocation_id(),
            failed_gpu_id: 0,
        }),
        Kind::ScaleReplicas(v1::signal::ScaleReplicas {
            workload_id: workload_id(),
            replicas: 4,
        }),
    ]
    .into_iter()
    .map(|kind| v1::Signal { kind: Some(kind) })
    .collect()
}

async fn drain<T>(mut stream: tonic::Streaming<T>) -> (Vec<T>, Option<Status>) {
    let mut items = Vec::new();
    loop {
        match stream.message().await {
            Ok(Some(item)) => items.push(item),
            Ok(None) => return (items, None),
            Err(status) => return (items, Some(status)),
        }
    }
}

// ---------------------------------------------------------------------
// Every RPC, through the generated client and the generated server
// ---------------------------------------------------------------------

#[tokio::test]
async fn every_rpc_of_both_services_goes_from_a_generated_client_to_a_generated_server_and_back() {
    let (mut scheduler, mut admin, fake, paths) = pair();
    {
        let mut state = fake.state.lock().unwrap();
        state.notices = notices();
        state.allocations = vec![
            allocation("alloc-1", "train-a", v1::AllocationState::Running),
            allocation("alloc-2", "train-b", v1::AllocationState::Releasing),
            allocation("alloc-3", "train-a", v1::AllocationState::Released),
        ];
        state.reservations = vec![
            reservation("resv-1", v1::ReservationState::Active),
            reservation("resv-2", v1::ReservationState::Expired),
        ];
    }

    // --- AdminService.Bootstrap: a request of nested oneofs arrives whole.
    let request = bootstrap_request();
    let response = admin.bootstrap(request.clone()).await.unwrap().into_inner();
    assert_eq!(
        response,
        v1::BootstrapResponse {
            revision: 1,
            changed: true
        }
    );
    assert_eq!(fake.state.lock().unwrap().bootstrap, Some(request.clone()));
    // Idempotent: the same again writes nothing.
    let again = admin.bootstrap(request).await.unwrap().into_inner();
    assert_eq!(
        again,
        v1::BootstrapResponse {
            revision: 1,
            changed: false
        }
    );

    // --- SchedulerService.SubmitWorkload.
    for (id, replicas) in [("train-a", 1), ("train-b", 2), ("train-c", 1)] {
        let sent = workload(id, replicas);
        let response = scheduler
            .submit_workload(v1::SubmitWorkloadRequest {
                workload: Some(sent.clone()),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(response.workload_id, id);
        // What the server holds is what the client sent, field for field.
        assert_eq!(
            fake.state.lock().unwrap().workloads[id].spec,
            Some(sent),
            "{id}"
        );
    }

    // --- SchedulerService.GetWorkload.
    let view = scheduler
        .get_workload(v1::GetWorkloadRequest {
            workload_id: "train-b".to_owned(),
        })
        .await
        .unwrap()
        .into_inner()
        .view
        .unwrap();
    assert_eq!(view.spec, Some(workload("train-b", 2)));
    assert_eq!(view.revision, 3);
    let status = view.status.unwrap();
    assert_eq!(status.phase(), v1::WorkloadPhase::Pending);
    assert_eq!(status.pending_since_ms, Some(1_765_152_000_000));
    assert_eq!(status.started_at_ms, None);
    assert_eq!(
        view.spec
            .unwrap()
            .preferences
            .unwrap()
            .max_oversubscribed_crossings,
        Some(0),
        "a present zero is not an absent one"
    );

    // --- SchedulerService.ListWorkloads: pages, filters and totals.
    let first = scheduler
        .list_workloads(v1::ListWorkloadsRequest {
            page: Some(v1::PageRequest {
                page_size: 2,
                page_token: String::new(),
            }),
            queue_id: Some("training".to_owned()),
            tenant_id: None,
            phases: vec![v1::WorkloadPhase::Pending as i32],
        })
        .await
        .unwrap()
        .into_inner();
    let ids = |views: &[v1::WorkloadView]| -> Vec<String> {
        views
            .iter()
            .map(|view| view.spec.as_ref().unwrap().id.clone())
            .collect()
    };
    assert_eq!(ids(&first.workloads), ["train-a", "train-b"]);
    let page = first.page.unwrap();
    assert_eq!(page.total, Some(3));
    assert_eq!(page.next_page_token, "2");
    let second = scheduler
        .list_workloads(v1::ListWorkloadsRequest {
            page: Some(v1::PageRequest {
                page_size: 2,
                page_token: page.next_page_token,
            }),
            queue_id: Some("training".to_owned()),
            tenant_id: None,
            phases: Vec::new(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(ids(&second.workloads), ["train-c"]);
    assert_eq!(second.page.unwrap().next_page_token, "");
    let none = scheduler
        .list_workloads(v1::ListWorkloadsRequest {
            phases: vec![v1::WorkloadPhase::Running as i32],
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(none.workloads.is_empty());
    assert_eq!(none.page.unwrap().total, Some(0));

    // --- SchedulerService.ResizeWorkload.
    let resized = scheduler
        .resize_workload(v1::ResizeWorkloadRequest {
            workload_id: "train-b".to_owned(),
            replicas: 3,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(resized.revision, 4);

    // --- SchedulerService.WithdrawWorkload: an empty response is one.
    let withdrawn = scheduler
        .withdraw_workload(v1::WithdrawWorkloadRequest {
            workload_id: "train-c".to_owned(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(withdrawn, v1::WithdrawWorkloadResponse {});
    assert_eq!(
        fake.state.lock().unwrap().signals,
        vec![
            v1::Signal {
                kind: Some(v1::signal::Kind::ScaleReplicas(v1::signal::ScaleReplicas {
                    workload_id: "train-b".to_owned(),
                    replicas: 3,
                })),
            },
            v1::Signal {
                kind: Some(v1::signal::Kind::Withdraw(v1::signal::Withdraw {
                    workload_id: "train-c".to_owned(),
                })),
            },
        ]
    );

    // --- SchedulerService.PreviewPlacement: found, and not.
    let preview = scheduler
        .preview_placement(v1::PreviewPlacementRequest {
            workload: Some(workload("preview", 2)),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(preview.placeable);
    assert_eq!(
        preview
            .ranks
            .iter()
            .map(|rank| (rank.rank, rank.gpu_id, rank.nic_id))
            .collect::<Vec<_>>(),
        [(0, 0, Some(0)), (1, 1, None), (2, 2, Some(1)), (3, 3, None)]
    );
    assert_eq!(preview.spares, [3]);
    assert_eq!(preview.scope_domain_id, Some(0));
    let score = preview.score.unwrap();
    assert_eq!(score.total, 20);
    assert_eq!(
        score
            .terms
            .iter()
            .map(|term| (term.term(), term.value))
            .collect::<Vec<_>>(),
        [(v1::ScoreTerm::Hops, 2), (v1::ScoreTerm::Fragmentation, 0)]
    );
    assert_eq!(preview.reasons, None);
    let too_big = scheduler
        .preview_placement(v1::PreviewPlacementRequest {
            workload: Some(workload("preview", 36)),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(!too_big.placeable);
    assert_eq!(too_big.scope_domain_id, None);
    assert_eq!(too_big.score, None);
    let reasons = too_big.reasons.unwrap().reasons;
    assert_eq!(reasons.len(), 1);
    assert_eq!(reasons[0].code(), v1::ReasonCode::NoNvlinkDomainFits);
    assert_eq!(reasons[0].level(), v1::TopologyLevel::NvlinkDomain);
    assert_eq!(reasons[0].domain_id, None);
    assert_eq!(reasons[0].detail, "72 asked, 4 free");

    // --- SchedulerService.Explain.
    let latest = scheduler
        .explain(v1::ExplainRequest {
            workload_id: "train-a".to_owned(),
        })
        .await
        .unwrap()
        .into_inner()
        .latest
        .unwrap();
    assert_eq!(latest.workload_id.as_deref(), Some("train-a"));
    assert_eq!(latest.kind(), v1::DecisionKind::Pending);
    assert_eq!(latest.admission.as_deref(), Some("queued"));
    assert_eq!(latest.scope_domain_id, None);
    assert_eq!(latest.top_reasons[0].domain_id, Some(0));

    // --- SchedulerService.GetQueueStatus: the wide ratio and the signed
    // priority survive the wire.
    let queue = scheduler
        .get_queue_status(v1::GetQueueStatusRequest {
            queue_id: "training".to_owned(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!((queue.pending, queue.running), (3, 0));
    assert_eq!(queue.standing_bp, 5_000_000_000);
    assert!(queue.standing_bp > u64::from(u32::MAX));
    assert_eq!(
        queue.usage,
        vec![v1::QueueQuotaUsage {
            model: Some(h100()),
            guaranteed: 64,
            limit: 128,
            in_use: 0
        }]
    );
    assert_eq!(
        queue
            .order
            .iter()
            .map(|entry| (
                entry.workload_id.as_str(),
                entry.position,
                entry.effective_priority
            ))
            .collect::<Vec<_>>(),
        [
            ("train-a", 0, 1_000),
            ("train-b", 1, -1_000),
            ("train-c", 2, -3_000)
        ]
    );
    assert_eq!(
        queue.reservations,
        vec![
            reservation("resv-1", v1::ReservationState::Active),
            reservation("resv-2", v1::ReservationState::Expired)
        ]
    );

    // --- SchedulerService.GetClusterStatus: before any cycle was asked.
    let cluster = scheduler
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(cluster.leader);
    assert_eq!((cluster.epoch, cluster.mirror_revision), (5, 4));
    assert_eq!(cluster.last_cycle_ms, None);
    assert_eq!(cluster.pending, 3);
    assert_eq!(cluster.topology.as_ref().unwrap().domain_count, 3);
    assert_eq!(
        cluster.topology.unwrap().levels,
        vec![
            v1::LevelCount {
                level: v1::TopologyLevel::Site as i32,
                count: 1
            },
            v1::LevelCount {
                level: v1::TopologyLevel::Leaf as i32,
                count: 2
            },
        ]
    );

    // --- SchedulerService.WatchNotices: a stream, every kind of notice,
    // in order, and then its end.
    let stream = scheduler
        .watch_notices(v1::WatchNoticesRequest { from_cycle: None })
        .await
        .unwrap()
        .into_inner();
    let (received, end) = drain(stream).await;
    assert!(end.is_none());
    let received: Vec<v1::NoticeEvent> = received
        .into_iter()
        .map(|message| message.event.unwrap())
        .collect();
    assert_eq!(received, notices());
    // From a cycle on: the later three.
    let stream = scheduler
        .watch_notices(v1::WatchNoticesRequest {
            from_cycle: Some(8),
        })
        .await
        .unwrap()
        .into_inner();
    let (later, end) = drain(stream).await;
    assert!(end.is_none());
    assert_eq!(
        later
            .iter()
            .map(|message| {
                let event = message.event.as_ref().unwrap();
                (event.cycle, event.seq, event.index)
            })
            .collect::<Vec<_>>(),
        [(8, 0, 0), (8, 0, 1), (8, 0, 2)]
    );

    // --- SchedulerService.WatchDecisions: all, then one workload's.
    let stream = scheduler
        .watch_decisions(v1::WatchDecisionsRequest {
            workload_id: None,
            from_cycle: None,
        })
        .await
        .unwrap()
        .into_inner();
    let (all, end) = drain(stream).await;
    assert!(end.is_none());
    assert_eq!(
        all.iter()
            .map(|message| message
                .record
                .as_ref()
                .unwrap()
                .workload_id
                .clone()
                .unwrap())
            .collect::<Vec<_>>(),
        ["train-a", "train-b", "train-c"]
    );
    let stream = scheduler
        .watch_decisions(v1::WatchDecisionsRequest {
            workload_id: Some("train-b".to_owned()),
            from_cycle: None,
        })
        .await
        .unwrap()
        .into_inner();
    let (one, end) = drain(stream).await;
    assert!(end.is_none());
    assert_eq!(one.len(), 1);
    assert_eq!(
        one[0].record,
        Some(fake.state.lock().unwrap().decisions[1].clone())
    );

    // --- AdminService.GetTopology: a level filter and a page.
    let topology = admin
        .get_topology(v1::GetTopologyRequest {
            level: Some(v1::TopologyLevel::Leaf as i32),
            page: Some(v1::PageRequest {
                page_size: 1,
                page_token: String::new(),
            }),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(topology.domains.len(), 1);
    assert_eq!(topology.domains[0].name, "leaf0");
    assert_eq!(topology.domains[0].parent_id, Some(0));
    assert_eq!(
        topology.domains[0].labels,
        vec![v1::Label {
            key: "rack".to_owned(),
            value: "r12".to_owned()
        }]
    );
    assert_eq!(topology.page.as_ref().unwrap().total, Some(2));
    assert_eq!(topology.page.unwrap().next_page_token, "1");
    assert_eq!(topology.summary.unwrap().gpu_count, 4);
    let whole = admin
        .get_topology(v1::GetTopologyRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(whole.domains.len(), 3);
    assert_eq!(whole.domains[0].parent_id, None);

    // --- AdminService.GetTopologySpec: the spec as it was bootstrapped.
    let stored = admin
        .get_topology_spec(v1::GetTopologySpecRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(stored.spec, bootstrap_request().topology);
    assert!(stored.spec.is_some());

    // --- AdminService.GetDomain: domain 0, whose ID is the default value.
    let site = admin
        .get_domain(v1::GetDomainRequest { domain_id: 0 })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(site.domain.unwrap().name, "site");
    assert_eq!(
        site.children.iter().map(|d| d.id).collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(site.gpus[0].spec.as_ref().unwrap().memory_mib, 81_920);
    assert_eq!(
        site.uplinks[0].b,
        Some(v1::Endpoint {
            kind: Some(v1::endpoint::Kind::SwitchId(0))
        })
    );
    assert_eq!(site.free[0].count, 4);

    // --- AdminService.ListAllocations: states and a workload.
    let listed = admin
        .list_allocations(v1::ListAllocationsRequest {
            page: None,
            states: vec![
                v1::AllocationState::Running as i32,
                v1::AllocationState::Releasing as i32,
            ],
            workload_id: None,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        listed.allocations,
        vec![
            allocation("alloc-1", "train-a", v1::AllocationState::Running),
            allocation("alloc-2", "train-b", v1::AllocationState::Releasing)
        ]
    );
    let of_a = admin
        .list_allocations(v1::ListAllocationsRequest {
            page: None,
            states: Vec::new(),
            workload_id: Some("train-a".to_owned()),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        of_a.allocations
            .iter()
            .map(|a| a.id.as_str())
            .collect::<Vec<_>>(),
        ["alloc-1", "alloc-3"]
    );
    assert_eq!(
        of_a.allocations[0].isolation,
        Some(v1::IsolationClaim {
            kind: Some(v1::isolation_claim::Kind::IbPkey(0x8001))
        })
    );

    // --- AdminService.ListReservations.
    let active = admin
        .list_reservations(v1::ListReservationsRequest {
            page: None,
            states: vec![v1::ReservationState::Active as i32],
            workload_id: Some("train-big".to_owned()),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        active.reservations,
        vec![reservation("resv-1", v1::ReservationState::Active)]
    );
    assert_eq!(active.page.unwrap().total, Some(1));

    // --- AdminService.PushSignal: every kind of signal arrives as sent.
    fake.state.lock().unwrap().signals.clear();
    for signal in signals() {
        let response = admin
            .push_signal(v1::PushSignalRequest {
                signal: Some(signal),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(response, v1::PushSignalResponse {});
    }
    assert_eq!(fake.state.lock().unwrap().signals, signals());

    // --- AdminService.SetHealth.
    let record = v1::HealthRecord {
        component: component(v1::component_ref::Kind::GpuId(0)),
        state: v1::HealthState::Suspect as i32,
        risk: 250,
        reasons: vec!["xid 79".to_owned()],
        since_ms: 1_765_152_000_000,
    };
    let set = admin
        .set_health(v1::SetHealthRequest {
            record: Some(record.clone()),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(set.revision, 5);
    assert_eq!(fake.state.lock().unwrap().health, vec![record]);

    // --- AdminService.InjectFault: every kind of fault.
    use v1::component_ref::Kind as Component;
    use v1::fault_spec::Kind as Fault;
    let faults: Vec<(Fault, Vec<(Component, v1::HealthState)>)> = vec![
        (
            Fault::GpuFault(v1::fault_spec::GpuFault {
                gpu_id: 2,
                state: v1::HealthState::Degraded as i32,
                reason: "ecc errors".to_owned(),
            }),
            vec![(Component::GpuId(2), v1::HealthState::Degraded)],
        ),
        (
            Fault::LinkDown(v1::fault_spec::LinkDown { link_id: 1 }),
            vec![(Component::LinkId(1), v1::HealthState::Quarantined)],
        ),
        (
            Fault::NodeDown(v1::fault_spec::NodeDown { node_id: 1 }),
            vec![
                (Component::NodeId(1), v1::HealthState::Quarantined),
                (Component::GpuId(2), v1::HealthState::Quarantined),
                (Component::GpuId(3), v1::HealthState::Quarantined),
            ],
        ),
        (
            Fault::PlaneDown(v1::fault_spec::PlaneDown { plane_id: 0 }),
            vec![(Component::PlaneId(0), v1::HealthState::Quarantined)],
        ),
        (
            Fault::RepairComponent(v1::fault_spec::RepairComponent {
                component: component(Component::NodeId(1)),
            }),
            vec![(Component::NodeId(1), v1::HealthState::Healthy)],
        ),
    ];
    for (revision, (fault, expected)) in (6..).zip(faults) {
        let injected = admin
            .inject_fault(v1::InjectFaultRequest {
                fault: Some(v1::FaultSpec { kind: Some(fault) }),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(injected.revision, revision);
        assert_eq!(
            injected
                .applied
                .iter()
                .map(|record| (
                    record.component.as_ref().unwrap().kind.unwrap(),
                    record.state()
                ))
                .collect::<Vec<_>>(),
            expected
        );
    }

    // --- AdminService.TriggerCycle, seen through GetClusterStatus.
    let triggered = admin
        .trigger_cycle(v1::TriggerCycleRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(triggered.accepted);
    let cluster = scheduler
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(cluster.last_cycle_ms, Some(1_765_152_000_000));
    assert_eq!(cluster.mirror_revision, 10);

    // --- AdminService.SetPolicy and GetPolicy.
    let toml = "[scoring]\nhops = 10\n";
    let set = admin
        .set_policy(v1::SetPolicyRequest {
            name: "tight".to_owned(),
            version: 2,
            policy_toml: toml.to_owned(),
            expected_revision: Some(10),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(set.revision, 11);
    let policy = admin
        .get_policy(v1::GetPolicyRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        policy,
        v1::GetPolicyResponse {
            name: "tight".to_owned(),
            version: 2,
            policy_toml: toml.to_owned(),
            fingerprint: 2 << 40 | toml.len() as u64,
        }
    );

    // --- AdminService.GetMetrics.
    let metrics = admin
        .get_metrics(v1::GetMetricsRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        metrics.prometheus_text,
        "# TYPE topsched_cycles_asked counter\ntopsched_cycles_asked 1\n\
         # TYPE topsched_signals counter\ntopsched_signals 12\n"
    );

    // Every RPC of the descriptor was called, at the path the descriptor
    // gives it, and nothing else was.
    let called: BTreeSet<String> = paths.lock().unwrap().iter().cloned().collect();
    let declared = rpc_paths();
    assert_eq!(declared.len(), 24);
    assert_eq!(called, declared);
}

// ---------------------------------------------------------------------
// What goes wrong arrives as it was sent
// ---------------------------------------------------------------------

#[tokio::test]
async fn a_refusal_arrives_with_its_code_its_message_and_its_error_detail() {
    let (mut scheduler, mut admin, _fake, _) = pair();

    // Unary: a missing message field.
    let status = scheduler
        .submit_workload(v1::SubmitWorkloadRequest { workload: None })
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(status.message(), "a workload is required");
    assert_eq!(
        detail_of(&status),
        v1::ErrorDetail {
            code: v1::ErrorCode::InvalidArgument as i32,
            field_path: "workload".to_owned(),
            message: "a workload is required".to_owned(),
            reasons: Vec::new(),
        }
    );

    // Each code the API has a use for here, as gRPC's.
    let status = scheduler
        .get_workload(v1::GetWorkloadRequest {
            workload_id: "nobody".to_owned(),
        })
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::NotFound);
    assert_eq!(detail_of(&status).code(), v1::ErrorCode::NotFound);

    scheduler
        .submit_workload(v1::SubmitWorkloadRequest {
            workload: Some(workload("train-a", 1)),
        })
        .await
        .unwrap();
    let status = scheduler
        .submit_workload(v1::SubmitWorkloadRequest {
            workload: Some(workload("train-a", 1)),
        })
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::AlreadyExists);
    assert_eq!(detail_of(&status).field_path, "workload.id");

    let status = admin
        .bootstrap(v1::BootstrapRequest::default())
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(detail_of(&status).field_path, "topology");

    admin.bootstrap(bootstrap_request()).await.unwrap();
    let mut other = bootstrap_request();
    other.tenants[0].display_name = "Another".to_owned();
    let status = admin.bootstrap(other).await.unwrap_err();
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert_eq!(detail_of(&status).code(), v1::ErrorCode::FailedPrecondition);

    // A conflict is ABORTED on the wire and CONFLICT in the detail.
    let status = admin
        .set_policy(v1::SetPolicyRequest {
            name: "tight".to_owned(),
            version: 2,
            policy_toml: String::new(),
            expected_revision: Some(0),
        })
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::Aborted);
    assert_eq!(detail_of(&status).code(), v1::ErrorCode::Conflict);
    assert_eq!(detail_of(&status).field_path, "expected_revision");

    // A oneof with nothing set is a message like any other on the wire:
    // the server sees it, and refuses it.
    let status = admin
        .push_signal(v1::PushSignalRequest {
            signal: Some(v1::Signal { kind: None }),
        })
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    let status = admin
        .inject_fault(v1::InjectFaultRequest {
            fault: Some(v1::FaultSpec { kind: None }),
        })
        .await
        .unwrap_err();
    assert_eq!(detail_of(&status).field_path, "fault");

    // A page token that is none.
    let status = scheduler
        .list_workloads(v1::ListWorkloadsRequest {
            page: Some(v1::PageRequest {
                page_size: 1,
                page_token: "x".to_owned(),
            }),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(detail_of(&status).field_path, "page.page_token");
}

#[tokio::test]
async fn a_stream_that_fails_delivers_what_came_before_and_then_the_status() {
    let (mut scheduler, _admin, _fake, _) = pair();
    scheduler
        .submit_workload(v1::SubmitWorkloadRequest {
            workload: Some(workload("train-a", 1)),
        })
        .await
        .unwrap();

    // The call itself succeeds: the error is in the stream.
    let stream = scheduler
        .watch_decisions(v1::WatchDecisionsRequest {
            workload_id: Some("nobody".to_owned()),
            from_cycle: None,
        })
        .await
        .unwrap()
        .into_inner();
    let (records, end) = drain(stream).await;
    assert!(records.is_empty());
    let status = end.expect("the stream ends in a status");
    assert_eq!(status.code(), Code::NotFound);
    assert_eq!(detail_of(&status).field_path, "workload_id");

    // An empty stream is a stream: it opens, and ends.
    let stream = scheduler
        .watch_notices(v1::WatchNoticesRequest { from_cycle: None })
        .await
        .unwrap()
        .into_inner();
    let (events, end) = drain(stream).await;
    assert!(events.is_empty());
    assert!(end.is_none());

    // And a stream can be left before its end.
    let mut stream = scheduler
        .watch_decisions(v1::WatchDecisionsRequest {
            workload_id: None,
            from_cycle: None,
        })
        .await
        .unwrap()
        .into_inner();
    let first = stream.message().await.unwrap().unwrap();
    assert_eq!(
        first.record.unwrap().workload_id.as_deref(),
        Some("train-a")
    );
    drop(stream);
    scheduler
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap();
}

#[tokio::test]
async fn a_path_no_rpc_has_is_unimplemented_and_a_service_answers_only_its_own() {
    let call = |path: &'static str| async move {
        let request = http::Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/grpc")
            .body(tonic::body::Body::empty())
            .unwrap();
        let response = SchedulerServiceServer::new(Fake::default())
            .call(request)
            .await
            .unwrap();
        response
            .headers()
            .get("grpc-status")
            .map(|value| value.to_str().unwrap().to_owned())
    };
    let unimplemented = Some((Code::Unimplemented as i32).to_string());
    assert_eq!(
        call("/topsched.v1.SchedulerService/Nope").await,
        unimplemented
    );
    // An RPC of the other service is not one of this one.
    assert_eq!(
        call("/topsched.v1.AdminService/GetMetrics").await,
        unimplemented
    );
    // The names are the schema's, to the letter.
    assert_eq!(
        call("/topsched.v1.SchedulerService/get_cluster_status").await,
        unimplemented
    );
    // A real one, with an empty body where a message belongs, is known:
    // whatever it answers, it is not "unimplemented".
    assert_ne!(
        call("/topsched.v1.SchedulerService/GetClusterStatus").await,
        unimplemented
    );
}

// ---------------------------------------------------------------------
// The descriptor, and the names the generated code carries
// ---------------------------------------------------------------------

#[test]
fn the_generated_services_are_the_descriptors() {
    use tonic::server::NamedService;
    use topsched_proto::v1::{admin_service_server, scheduler_service_server};

    assert_eq!(PACKAGE, "topsched.v1");
    assert_eq!(
        <SchedulerServiceServer<Fake> as NamedService>::NAME,
        "topsched.v1.SchedulerService"
    );
    assert_eq!(
        <AdminServiceServer<Fake> as NamedService>::NAME,
        "topsched.v1.AdminService"
    );
    assert_eq!(
        scheduler_service_server::SERVICE_NAME,
        "topsched.v1.SchedulerService"
    );
    assert_eq!(
        admin_service_server::SERVICE_NAME,
        "topsched.v1.AdminService"
    );

    let fds = FileDescriptorSet::decode(FILE_DESCRIPTOR_SET).unwrap();
    // A method: its name, whether the client streams, whether the server does.
    type Method<'a> = (&'a str, bool, bool);
    let services: Vec<(String, &str, Vec<Method<'_>>)> = fds
        .file
        .iter()
        .flat_map(|file| {
            file.service.iter().map(move |service| {
                (
                    format!("{}.{}", file.package(), service.name()),
                    file.name(),
                    service
                        .method
                        .iter()
                        .map(|m| (m.name(), m.client_streaming(), m.server_streaming()))
                        .collect(),
                )
            })
        })
        .collect();
    assert_eq!(services.len(), 2);
    let (admin, scheduler) = (&services[0], &services[1]);
    assert_eq!(
        (admin.0.as_str(), admin.1),
        ("topsched.v1.AdminService", "topsched/v1/admin.proto")
    );
    assert_eq!(
        (scheduler.0.as_str(), scheduler.1),
        (
            "topsched.v1.SchedulerService",
            "topsched/v1/scheduler.proto"
        )
    );
    assert_eq!(
        admin.2.iter().map(|m| m.0).collect::<Vec<_>>(),
        [
            "Bootstrap",
            "GetTopology",
            "GetTopologySpec",
            "GetDomain",
            "ListAllocations",
            "ListReservations",
            "PushSignal",
            "SetHealth",
            "InjectFault",
            "TriggerCycle",
            "GetPolicy",
            "SetPolicy",
            "GetMetrics"
        ]
    );
    assert_eq!(
        scheduler.2.iter().map(|m| m.0).collect::<Vec<_>>(),
        [
            "SubmitWorkload",
            "WithdrawWorkload",
            "GetWorkload",
            "ListWorkloads",
            "ResizeWorkload",
            "PreviewPlacement",
            "Explain",
            "GetQueueStatus",
            "GetClusterStatus",
            "WatchNotices",
            "WatchDecisions"
        ]
    );
    // No client streams; the server streams the two watches and nothing
    // else.
    let streams: Vec<&str> = services
        .iter()
        .flat_map(|service| service.2.iter())
        .inspect(|method| assert!(!method.1, "{} streams from the client", method.0))
        .filter(|method| method.2)
        .map(|method| method.0)
        .collect();
    assert_eq!(streams, ["WatchNotices", "WatchDecisions"]);
}

#[test]
fn the_generated_enums_carry_the_schemas_names_and_numbers() {
    // The names on the wire in JSON and in logs are the schema's.
    assert_eq!(
        v1::AllocationState::RolledBack.as_str_name(),
        "ALLOCATION_STATE_ROLLED_BACK"
    );
    assert_eq!(v1::AllocationState::RolledBack as i32, 7);
    assert_eq!(
        v1::DecisionKind::from_str_name("DECISION_KIND_LIFECYCLE_ADVANCED"),
        Some(v1::DecisionKind::LifecycleAdvanced)
    );
    assert_eq!(v1::DecisionKind::LifecycleAdvanced as i32, 13);
    assert_eq!(v1::ScoreTerm::Perf as i32, 7);
    assert_eq!(v1::ReservationState::Cancelled as i32, 4);
    // Every enum starts unspecified, and that is its default: a field
    // left out is not mistaken for a value.
    assert_eq!(v1::AllocationState::default() as i32, 0);
    assert_eq!(
        v1::AllocationState::default().as_str_name(),
        "ALLOCATION_STATE_UNSPECIFIED"
    );
    assert_eq!(
        v1::Allocation::default().state(),
        v1::AllocationState::Unspecified
    );
    // A number from a newer schema is kept as it came, and reads as
    // unspecified.
    let newer = v1::Allocation {
        state: 99,
        ..Default::default()
    };
    let back = v1::Allocation::decode(newer.encode_to_vec().as_slice()).unwrap();
    assert_eq!(back.state, 99);
    assert_eq!(back.state(), v1::AllocationState::Unspecified);
    assert!(v1::AllocationState::try_from(99).is_err());
}

// ---------------------------------------------------------------------
// The bytes
// ---------------------------------------------------------------------

/// `message` encodes to exactly `bytes`, and `bytes` decode to it.
#[track_caller]
fn wire<M: Message + Default + PartialEq + std::fmt::Debug>(message: &M, bytes: &[u8]) {
    assert_eq!(message.encode_to_vec(), bytes, "{message:?}");
    assert_eq!(&M::decode(bytes).unwrap(), message);
}

#[test]
fn the_generated_types_put_the_schemas_numbers_and_types_on_the_wire() {
    // Written out by hand from the schema: tag = number << 3 | wire type.
    // A oneof of scalars: one member, by its number.
    wire(
        &v1::IsolationClaim {
            kind: Some(v1::isolation_claim::Kind::IbPkey(0x8001)),
        },
        &[0x08, 0x81, 0x80, 0x02],
    );
    wire(
        &v1::IsolationClaim {
            kind: Some(v1::isolation_claim::Kind::TenantVni(5)),
        },
        &[0x10, 0x05],
    );
    // sint64 is zigzag: -1 is one byte, not ten.
    wire(
        &v1::QueuedWorkload {
            workload_id: "w".to_owned(),
            position: 2,
            effective_priority: -1,
        },
        &[0x0a, 0x01, b'w', 0x10, 0x02, 0x18, 0x01],
    );
    // The wide ratio: field 3, a varint of more than 32 bits.
    wire(
        &v1::GetQueueStatusResponse {
            standing_bp: 5_000_000_000,
            ..Default::default()
        },
        &[0x18, 0x80, 0xe4, 0x97, 0xd0, 0x12],
    );
    // A notice event: three numbers and a notice, whose kind is field 5.
    wire(
        &v1::NoticeEvent {
            cycle: 3,
            seq: 1,
            index: 2,
            notice: Some(v1::Notice {
                kind: Some(v1::notice::Kind::ReservationCreated(
                    v1::notice::ReservationCreated {
                        reservation_id: "r".to_owned(),
                    },
                )),
            }),
        },
        &[
            0x08, 0x03, 0x10, 0x01, 0x18, 0x02, 0x22, 0x05, 0x2a, 0x03, 0x0a, 0x01, b'r',
        ],
    );
    // A signal: member 10, and inside it a check state whose member 3 is
    // an empty message, which is on the wire all the same.
    wire(
        &v1::Signal {
            kind: Some(v1::signal::Kind::AdmissionCheck(
                v1::signal::AdmissionCheck {
                    workload_id: "w".to_owned(),
                    check: "c".to_owned(),
                    state: Some(v1::CheckState {
                        kind: Some(v1::check_state::Kind::Rejected(
                            v1::check_state::Rejected {},
                        )),
                    }),
                },
            )),
        },
        &[
            0x52, 0x0a, 0x0a, 0x01, b'w', 0x12, 0x01, b'c', 0x1a, 0x02, 0x1a, 0x00,
        ],
    );
    // The first member of a oneof of empty messages is not nothing.
    wire(
        &v1::CheckState {
            kind: Some(v1::check_state::Kind::Pending(v1::check_state::Pending {})),
        },
        &[0x0a, 0x00],
    );
    wire(&v1::CheckState { kind: None }, &[]);
    // A fault: member 4.
    wire(
        &v1::FaultSpec {
            kind: Some(v1::fault_spec::Kind::PlaneDown(v1::fault_spec::PlaneDown {
                plane_id: 1,
            })),
        },
        &[0x22, 0x02, 0x08, 0x01],
    );
    // Plane 0 is a plane: the member is there, and empty.
    wire(
        &v1::FaultSpec {
            kind: Some(v1::fault_spec::Kind::PlaneDown(v1::fault_spec::PlaneDown {
                plane_id: 0,
            })),
        },
        &[0x22, 0x00],
    );
    // `optional`: a present zero is on the wire, an absent one is not.
    wire(
        &v1::RankAssignment {
            nic_id: Some(0),
            ..Default::default()
        },
        &[0x20, 0x00],
    );
    wire(&v1::RankAssignment::default(), &[]);
    wire(
        &v1::DecisionRecord {
            scope_domain_id: Some(0),
            admission: Some(String::new()),
            ..Default::default()
        },
        &[0x32, 0x00, 0x38, 0x00],
    );
    // Repeated numbers are packed; repeated messages are one after another.
    wire(
        &v1::PartitionClaim {
            nvlink_domain_id: 3,
            gpu_ids: vec![0, 1, 300],
        },
        &[0x08, 0x03, 0x12, 0x04, 0x00, 0x01, 0xac, 0x02],
    );
    wire(
        &v1::ScoreBreakdown {
            terms: vec![
                v1::ScoreTermValue {
                    term: v1::ScoreTerm::Hops as i32,
                    value: 4,
                },
                v1::ScoreTermValue {
                    term: v1::ScoreTerm::Perf as i32,
                    value: 0,
                },
            ],
            total: 40,
        },
        &[
            0x0a, 0x04, 0x08, 0x01, 0x10, 0x04, 0x0a, 0x02, 0x08, 0x07, 0x10, 0x28,
        ],
    );
    // The streamed messages wrap what they carry at field 1.
    wire(
        &v1::WatchDecisionsResponse {
            record: Some(v1::DecisionRecord {
                cycle: 1,
                ..Default::default()
            }),
        },
        &[0x0a, 0x02, 0x08, 0x01],
    );
    wire(
        &v1::WatchNoticesResponse {
            event: Some(v1::NoticeEvent {
                index: 1,
                ..Default::default()
            }),
        },
        &[0x0a, 0x02, 0x18, 0x01],
    );
}

#[test]
fn a_field_from_a_newer_schema_is_skipped_and_the_rest_is_read() {
    // Field 15 of a message that has three: a newer server's addition.
    let bytes = [0x08, 0x07, 0x7a, 0x03, b'n', b'e', b'w', 0x18, 0x02];
    let event = v1::NoticeEvent::decode(&bytes[..]).unwrap();
    assert_eq!(
        event,
        v1::NoticeEvent {
            cycle: 7,
            seq: 0,
            index: 2,
            notice: None
        }
    );
    // A member of a oneof this schema does not have leaves the oneof
    // unset: the reader sees "no kind", which every server refuses.
    let unknown_member = [0x7a, 0x00];
    assert_eq!(
        v1::Signal::decode(&unknown_member[..]).unwrap(),
        v1::Signal { kind: None }
    );
    // The last member set wins, as proto3 has it.
    let two_members = [0x08, 0x01, 0x10, 0x02];
    assert_eq!(
        v1::IsolationClaim::decode(&two_members[..]).unwrap(),
        v1::IsolationClaim {
            kind: Some(v1::isolation_claim::Kind::TenantVni(2))
        }
    );
}

// ---------------------------------------------------------------------
// On a socket
// ---------------------------------------------------------------------

#[cfg(feature = "transport")]
#[tokio::test]
async fn the_generated_clients_connect_to_the_generated_servers_over_tcp() {
    use tonic::transport::server::TcpIncoming;
    use tonic::transport::Server;

    let fake = Fake::default();
    fake.state.lock().unwrap().notices = notices();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(
        Server::builder()
            .add_service(SchedulerServiceServer::new(fake.clone()))
            .add_service(AdminServiceServer::new(fake.clone()))
            .serve_with_incoming_shutdown(TcpIncoming::from(listener), async {
                let _ = stopped.await;
            }),
    );

    // `connect` is what the build generates with the transport.
    let endpoint = format!("http://{address}");
    let mut scheduler = SchedulerServiceClient::connect(endpoint.clone())
        .await
        .unwrap();
    let mut admin = AdminServiceClient::connect(endpoint).await.unwrap();

    // One server, both services: a unary call of each.
    let bootstrapped = admin
        .bootstrap(bootstrap_request())
        .await
        .unwrap()
        .into_inner();
    assert!(bootstrapped.changed);
    let sent = workload("train-a", 2);
    let submitted = scheduler
        .submit_workload(v1::SubmitWorkloadRequest {
            workload: Some(sent.clone()),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(submitted.workload_id, "train-a");
    let view = scheduler
        .get_workload(v1::GetWorkloadRequest {
            workload_id: "train-a".to_owned(),
        })
        .await
        .unwrap()
        .into_inner()
        .view
        .unwrap();
    assert_eq!(view.spec, Some(sent));

    // A stream, over HTTP/2 frames this time.
    let stream = scheduler
        .watch_notices(v1::WatchNoticesRequest { from_cycle: None })
        .await
        .unwrap()
        .into_inner();
    let (events, end) = drain(stream).await;
    assert!(end.is_none());
    assert_eq!(
        events
            .into_iter()
            .map(|message| message.event.unwrap())
            .collect::<Vec<_>>(),
        notices()
    );

    // A refusal, with its detail in the trailers.
    let status = scheduler
        .explain(v1::ExplainRequest {
            workload_id: "nobody".to_owned(),
        })
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::NotFound);
    assert_eq!(detail_of(&status).field_path, "workload_id");

    // A stream that ends in a refusal.
    let stream = scheduler
        .watch_decisions(v1::WatchDecisionsRequest {
            workload_id: Some("nobody".to_owned()),
            from_cycle: None,
        })
        .await
        .unwrap()
        .into_inner();
    let (_, end) = drain(stream).await;
    assert_eq!(end.unwrap().code(), Code::NotFound);

    drop((scheduler, admin));
    stop.send(()).unwrap();
    server.await.unwrap().unwrap();
}
