//! The runtime layer in one process, from nothing to running work.
//!
//! Starts a live runtime on a store in memory, with one scalable unit
//! of NVL72 racks, the standard tenants and queues, and an agent in
//! the place of the fabric controllers and node agents; hands in three
//! workloads through the client SDK; prints the scheduler's decisions
//! as they are made, until all three run; prints the cluster's status;
//! and shuts down.
//!
//! ```text
//! cargo run --example quickstart --features testing
//! ```

use std::collections::BTreeSet;
use std::error::Error;
use std::time::Duration;

use topsched_runtime::api::service::AllocationFilters;
use topsched_runtime::embedded::{AgentBehaviour, LiveConfig, LiveRuntime};
use topsched_runtime::prelude::*;
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, TenancyPreset, WorkloadFactory};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    // The cluster: 576 GB200s in eight racks; two tenants, three
    // queues, three priority classes; the default policy.
    let bundle = BootstrapBundle::new(
        ClusterPreset::Nvl72Su,
        TenancyPreset::Standard,
        PolicyConfig::default(),
    );

    // Store, engine and API in this process, on loopback ports the
    // system chooses, and an agent that programs the fabric, binds and
    // starts whatever the scheduler places.
    let runtime = LiveRuntime::start(LiveConfig {
        bundle: Some(bundle.clone()),
        agent: Some(AgentBehaviour::default()),
        ..LiveConfig::default()
    })
    .await?;
    println!("gRPC  http://{}", runtime.grpc_addr());
    println!("HTTP  http://{}", runtime.http_addr());

    // The decisions, from now on.
    let client = runtime.client().await?;
    let mut decisions = client
        .decisions(DecisionFilter {
            workload: None,
            from_cycle: None,
        })
        .await?;

    // Three workloads: a training gang of 16 GPUs, a larger one of 64
    // with a pipeline of two stages, and an inference service of four
    // replicas.
    let mut factory = WorkloadFactory::new(&bundle, 1);
    let workloads = [
        factory.training(16, 4, 1, Some(DurationMs::from_millis(3_600_000)))?,
        factory.use_queue("research-prod")?.training(
            64,
            4,
            2,
            Some(DurationMs::from_millis(7_200_000)),
        )?,
        factory
            .use_queue("platform")?
            .use_class("high")?
            .inference(4, 2)?,
    ];
    let mut waiting: BTreeSet<WorkloadId> = BTreeSet::new();
    for workload in workloads {
        let gpus = workload.total_gpus();
        let (id, revision) = client.submit(workload).await?;
        println!("submitted {id}: {gpus} GPUs, at revision {revision}");
        waiting.insert(id);
    }

    // The decisions as they come, until all three run.
    let running = |id: WorkloadId| {
        let client = client.clone();
        async move {
            let filter = AllocationFilters {
                states: vec![AllocationState::Running],
                workload: Some(id),
            };
            client
                .allocations(filter)
                .collect_all(1)
                .await
                .map(|found| !found.is_empty())
        }
    };
    let all_run = async {
        while !waiting.is_empty() {
            let Some(item) = decisions.next().await else {
                return Err("the decisions ended".into());
            };
            let DecisionItem::Decision(record) = item? else {
                continue;
            };
            let about = record
                .workload
                .as_ref()
                .map_or("-".to_owned(), ToString::to_string);
            println!(
                "cycle {:>3}  {:<18}  {about:<8}  {}",
                record.cycle,
                format!("{:?}", record.kind),
                record.notes.join("; ")
            );
            if let Some(id) = record.workload.filter(|id| waiting.contains(id)) {
                if running(id.clone()).await? {
                    println!("           {id} runs");
                    waiting.remove(&id);
                }
            }
        }
        Ok::<(), Box<dyn Error>>(())
    };
    tokio::time::timeout(Duration::from_secs(60), all_run)
        .await
        .map_err(|_| "the workloads did not all run within a minute")??;

    // The cluster, at a glance.
    let status = client.cluster_status().await?;
    println!(
        "cluster: leader {} (epoch {}), {} running, {} pending, revision {}",
        status.leader,
        status
            .epoch
            .map_or("-".to_owned(), |epoch| epoch.to_string()),
        status.running,
        status.pending,
        status.mirror_revision
    );
    for (model, free) in &status.free_gpus {
        println!(
            "         {free} of {} {model} GPUs free, on {} nodes",
            status.topology.gpu_count, status.topology.node_count
        );
    }

    let report = runtime.shutdown().await;
    println!(
        "shut down {} in {:?}",
        if report.is_clean() {
            "cleanly"
        } else {
            "with tasks cut"
        },
        report.took
    );
    Ok(())
}
