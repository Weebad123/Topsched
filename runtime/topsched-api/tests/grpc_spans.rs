//! That every call of an RPC runs in a span that names it, its caller
//! and its request, and that the request's ID is sent back.
//!
//! Alone in its file: what a callsite logs is decided once a process,
//! and here no other test's threads decide it first.

mod common;

use common::grpc::{config, Served};
use common::{Harness, VIEWER_TOKEN};
use topsched_api::topsched_proto::v1;

#[tokio::test]
async fn every_call_has_a_request_id_and_a_span() {
    // One thread: what the handlers log is logged where the test
    // listens.
    let (_guard, log) = common::logging();
    let h = Harness::start_with(config("node-a"));
    let served = Served::start(h.state.clone()).await;
    let mut viewer = served.scheduler(Some(VIEWER_TOKEN)).await;

    let response = viewer
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap();
    let ok_id = response
        .metadata()
        .get("x-request-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let status = viewer
        .get_workload(v1::GetWorkloadRequest {
            workload_id: "ghost".into(),
        })
        .await
        .unwrap_err();
    let failed_id = status
        .metadata()
        .get("x-request-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    // The node's name and a counter; no two requests share one.
    assert!(ok_id.starts_with("node-a-") && failed_id.starts_with("node-a-"));
    assert_ne!(ok_id, failed_id);
    // A refusal of the layer itself carries one too.
    let status = served
        .scheduler(None)
        .await
        .get_cluster_status(v1::GetClusterStatusRequest {})
        .await
        .unwrap_err();
    assert!(status.metadata().get("x-request-id").is_some());

    let lines = log.lines();
    let in_span = |rpc: &str, id: &str| {
        lines
            .iter()
            .filter(|line| {
                line.contains("rpc{")
                    && line.contains(&format!("rpc=\"{rpc}\""))
                    && line.contains("service=\"SchedulerService\"")
                    && line.contains("subject=vera")
                    && line.contains(&format!("request_id={id}"))
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    let answered = in_span("GetClusterStatus", &ok_id);
    assert!(
        answered.iter().any(|line| line.contains("answered")),
        "no span of the call that was answered in:\n{}",
        lines.join("\n")
    );
    let refused = in_span("GetWorkload", &failed_id);
    assert!(
        refused
            .iter()
            .any(|line| line.contains("refused") && line.contains("NOT_FOUND")),
        "no span of the call that was refused in:\n{}",
        lines.join("\n")
    );
    // The token is in no line of the log.
    assert!(!log.text().contains(VIEWER_TOKEN));
    drop(served);
    h.stop().await;
}
