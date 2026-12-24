//! The route table of the REST API.
//!
//! # The scheduler
//!
//! | Method and path | Does | Answers |
//! | --- | --- | --- |
//! | `POST /v1/workloads` | Submits the workload in the body. | 201 `{ workload_id, revision }` |
//! | `GET /v1/workloads?queue=&tenant=&phase=&page_size=&page_token=` | Lists workloads. | 200 `{ workloads, next_page_token? }` |
//! | `GET /v1/workloads/{id}` | Reads one. | 200, the workload's view |
//! | `DELETE /v1/workloads/{id}` | Asks for it to be withdrawn. | 202 `{}` |
//! | `POST /v1/workloads/{id}/resize` | Scales it to `{ replicas }`. | 202 `{ revision }` |
//! | `POST /v1/workloads/preview` | Previews the workload in the body. | 200, the preview |
//! | `GET /v1/workloads/{id}/explain` | The latest decision about it. | 200, the decision; 404 if there is none |
//! | `GET /v1/queues/{id}/status` | Describes a queue. | 200 |
//! | `GET /v1/cluster/status` | Describes the scheduler and its cluster. | 200 |
//! | `GET /v1/notices/stream?from_cycle=` | Streams notices. | 200, Server-Sent Events |
//! | `GET /v1/decisions/stream?workload=&from_cycle=` | Streams decisions. | 200, Server-Sent Events |
//!
//! # The administrator
//!
//! | Method and path | Does | Answers |
//! | --- | --- | --- |
//! | `POST /v1/admin/bootstrap` | Writes what a cluster needs to start. | 200 `{ revision, changed }` |
//! | `GET /v1/admin/topology?level=&page_size=&page_token=` | Lists domains. | 200 `{ summary, domains, next_page_token? }` |
//! | `GET /v1/admin/topology/spec` | Returns the spec the topology was bootstrapped from, as stored. | 200 `{ spec }` |
//! | `GET /v1/admin/domains/{id}` | Describes a domain. | 200 |
//! | `GET /v1/admin/allocations?state=&workload=&page_size=&page_token=` | Lists allocations. | 200 `{ allocations, next_page_token? }` |
//! | `GET /v1/admin/reservations?state=&workload=&page_size=&page_token=` | Lists reservations. | 200 `{ reservations, next_page_token? }` |
//! | `POST /v1/admin/signals` | Pushes the signal in the body. | 202 `{}` |
//! | `PUT /v1/admin/health` | Writes the health record in the body. | 200 `{ revision }` |
//! | `POST /v1/admin/faults` | Injects the fault in the body. | 200 `{ applied, revision }` |
//! | `POST /v1/admin/cycles` | Asks for a cycle. | 202 `{ accepted }`; 503 if this server does not lead |
//! | `GET /v1/admin/policy` | Reads the policy in force. | 200 |
//! | `PUT /v1/admin/policy` | Writes `{ name, version, policy_toml, expected_revision? }`. | 200 `{ revision }` |
//!
//! # Operations
//!
//! | Method and path | Does | Answers |
//! | --- | --- | --- |
//! | `GET /healthz` | Says the process answers. Needs no token. | 200 |
//! | `GET /readyz` | Says whether the server takes requests. Needs no token. | 200; 503 once it drains |
//! | `GET {metrics_path}` | The engine's metrics. | 200, Prometheus text |
//!
//! # Notes
//!
//! * A parameter left empty, `?queue=`, is a parameter left out. A list
//!   is given by repeating the parameter or with commas:
//!   `?phase=pending&phase=running`, `?phase=pending,running`. A
//!   parameter the path does not take is refused.
//! * `preview` is also a workload ID. `GET` and `DELETE` on
//!   `/v1/workloads/preview` are therefore the workload of that name,
//!   and only `POST` is the preview.

use axum::routing::{get, post, put};
use axum::Router;

use super::handlers as h;
use super::{Rest, HEALTHZ, READYZ};

/// The routes that answer once: everything but the streams and the
/// probes. The metrics are among them, at `metrics_path`.
pub fn unary(metrics_path: &str) -> Router<Rest> {
    Router::new()
        // The scheduler.
        .route(
            "/v1/workloads",
            post(h::submit_workload).get(h::list_workloads),
        )
        .route(
            "/v1/workloads/preview",
            post(h::preview_placement)
                .get(h::get_workload)
                .delete(h::withdraw_workload),
        )
        .route(
            "/v1/workloads/{id}",
            get(h::get_workload).delete(h::withdraw_workload),
        )
        .route("/v1/workloads/{id}/resize", post(h::resize_workload))
        .route("/v1/workloads/{id}/explain", get(h::explain))
        .route("/v1/queues/{id}/status", get(h::queue_status))
        .route("/v1/cluster/status", get(h::cluster_status))
        // The administrator.
        .route("/v1/admin/bootstrap", post(h::bootstrap))
        .route("/v1/admin/topology", get(h::topology))
        .route("/v1/admin/topology/spec", get(h::topology_spec))
        .route("/v1/admin/domains/{id}", get(h::domain))
        .route("/v1/admin/allocations", get(h::allocations))
        .route("/v1/admin/reservations", get(h::reservations))
        .route("/v1/admin/signals", post(h::push_signal))
        .route("/v1/admin/health", put(h::set_health))
        .route("/v1/admin/faults", post(h::inject_fault))
        .route("/v1/admin/cycles", post(h::trigger_cycle))
        .route("/v1/admin/policy", get(h::get_policy).put(h::set_policy))
        // Operations.
        .route(metrics_path, get(h::metrics))
}

/// The two streams, as Server-Sent Events.
pub fn streams() -> Router<Rest> {
    Router::new()
        .route("/v1/notices/stream", get(h::watch_notices))
        .route("/v1/decisions/stream", get(h::watch_decisions))
}

/// The two probes, which need no token and pass no limit.
pub fn probes() -> Router<Rest> {
    Router::new()
        .route(HEALTHZ, get(h::healthz))
        .route(READYZ, get(h::readyz))
}
