//! A busy HGX cluster, for the benchmark and for the test of speed:
//! both measure the same thing.

use std::collections::BTreeMap;
use std::sync::Arc;

use topsched_testkit::gen::allocation_of;
use topsched_viz::model::FrameInput;
use topsched_viz::topsched_core::model::allocation::AllocationState;
use topsched_viz::topsched_core::model::health::{
    ComponentRef, HealthRecord, HealthState, RiskScore,
};
use topsched_viz::topsched_core::model::ids::{AllocationId, GpuId, Timestamp, WorkloadId};
use topsched_viz::topsched_core::topology::generators::{GeneratorSpec, HgxSuperpodParams};
use topsched_viz::topsched_core::topology::loader::from_spec;
use topsched_viz::topsched_core::topology::spec::TopologySpec;
use topsched_viz::topsched_core::topology::Topology;

/// The scalable units of the benchmark's cluster: 20 480 GPUs.
pub const BENCH_SUS: u32 = 80;

/// The allocations on the benchmark's cluster.
pub const BENCH_ALLOCATIONS: usize = 2_000;

/// An HGX SuperPOD of `num_sus` scalable units: 256 GPUs each, in
/// nodes of eight.
pub fn hgx(num_sus: u32) -> Arc<Topology> {
    let params = HgxSuperpodParams {
        num_sus,
        ..HgxSuperpodParams::default()
    };
    let spec = TopologySpec::Generated {
        generator: GeneratorSpec::HgxSuperpod(params),
    };
    Arc::new(from_spec(&spec).expect("the HGX generator's defaults are legal"))
}

/// `topology` with 70 % of its GPUs held by exactly `allocations`
/// allocations, and what a source knows besides: jobs of a whole node
/// of eight GPUs and of half a node, as many of each as it takes;
/// nine in ten running and the others on their way; and of the nodes
/// that are left over, one in sixteen out of service.
///
/// On the benchmark's cluster: 1 584 jobs of eight GPUs and 416 of
/// four, 14 336 GPUs of 20 480.
pub fn occupied(topology: &Arc<Topology>, allocations: usize) -> FrameInput {
    let total = topology.gpu_count();
    // 70 %, as whole half-nodes.
    let held = total * 7 / 10 / 4 * 4;
    assert!(
        (4 * allocations..=8 * allocations).contains(&held),
        "{held} GPUs cannot be held by {allocations} jobs of four or eight"
    );
    let of_eight = (held - 4 * allocations) / 4;
    let mut nodes = topology.nodes();
    let mut left_over: Vec<GpuId> = Vec::new();
    let mut made = BTreeMap::new();
    for number in 0..allocations {
        let size = if number < of_eight { 8 } else { 4 };
        if left_over.len() < size {
            let node = nodes.next().expect("70 % of the nodes are enough");
            assert_eq!(node.gpus().len(), 8, "an HGX node has eight GPUs");
            left_over.extend_from_slice(node.gpus());
        }
        let gpus: Vec<GpuId> = left_over.drain(..size).collect();
        let state = if number % 10 == 9 {
            AllocationState::Bound
        } else {
            AllocationState::Running
        };
        let id: AllocationId = format!("alloc-{number:05}").parse().expect("a legal ID");
        let workload: WorkloadId = format!("job-{number:05}").parse().expect("a legal ID");
        let allocation = allocation_of(topology, id.clone(), workload, &gpus, state)
            .expect("the GPUs are the cluster's, each once");
        made.insert(id, allocation);
    }
    let health: BTreeMap<ComponentRef, HealthRecord> = nodes
        .step_by(16)
        .map(|node| {
            let component = ComponentRef::Node(node.id());
            let record = HealthRecord::new(
                component,
                HealthState::Quarantined,
                RiskScore::MAX,
                vec!["bench".to_owned()],
                Timestamp::UNIX_EPOCH,
            );
            (component, record)
        })
        .collect();
    let mut input = FrameInput::new(topology.clone());
    input.time_ms = 60_000;
    input.allocations = Arc::new(made);
    input.health = Some(health);
    input
}
