#![allow(dead_code)]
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
use topsched_viz::topsched_core::model::ids::{
    AllocationId, GpuId, Revision, Timestamp, WorkloadId,
};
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

// ---------------------------------------------------------------------
// A day
// ---------------------------------------------------------------------

use topsched_testkit::{Rng, Seed};
use topsched_viz::model::{EventKind, EventRow, PendingRow, QueueRow};
use topsched_viz::topsched_core::model::allocation::Allocation;

/// The seconds of a day.
pub const DAY_SECONDS: u64 = 24 * 60 * 60;

/// A busy cluster as it goes through a day, a second at a time: the
/// cluster of [`occupied`], on which, every four seconds on average,
/// a job ends and another starts in its place — a job runs for a
/// little over two hours — and a job that was on its way comes to
/// run; with a queue of workloads that wait, which changes every few
/// seconds, four queues, and an event for everything that happens.
pub struct Day {
    topology: Arc<Topology>,
    input: FrameInput,
    /// The jobs, by number, each with the GPUs it holds.
    jobs: Vec<(AllocationId, Vec<GpuId>)>,
    started: u64,
    second: u64,
    rng: Rng,
}

impl Day {
    /// The start of the day on `topology`, with `allocations` jobs.
    pub fn new(topology: &Arc<Topology>, allocations: usize) -> Self {
        let mut input = occupied(topology, allocations);
        input.time_ms = 0;
        let jobs = input
            .allocations
            .values()
            .map(|allocation| (allocation.id().clone(), allocation.rank_gpus()))
            .collect();
        input.queues = ["batch", "research", "serving", "training"]
            .into_iter()
            .map(|name| QueueRow {
                queue: name.parse().expect("a legal ID"),
                pending: 0,
                running: (allocations / 4) as u32,
                standing_bp: 7_000,
            })
            .collect();
        input.summary.gpus_running = (topology.gpu_count() * 7 / 10) as u32;
        Self {
            topology: topology.clone(),
            input,
            jobs,
            started: allocations as u64,
            second: 0,
            rng: Rng::new(Seed(0xda7)),
        }
    }

    fn event(&mut self, kind: EventKind, workload: &WorkloadId, text: &str) {
        self.input.push_event(EventRow {
            time_ms: self.input.time_ms,
            kind,
            workload: Some(workload.clone()),
            text: text.to_owned(),
        });
    }

    /// The cluster a second later.
    pub fn next(&mut self) -> &FrameInput {
        self.second += 1;
        self.input.time_ms = self.second * 1_000;

        // A job ends, and another starts on the GPUs it gave up.
        if self.rng.chance(1, 4) {
            let place = self.rng.below(self.jobs.len() as u64) as usize;
            let (ended, gpus) = self.jobs[place].clone();
            let number = self.started;
            self.started += 1;
            let id: AllocationId = format!("alloc-{number:05}").parse().expect("a legal ID");
            let workload: WorkloadId = format!("job-{number:05}").parse().expect("a legal ID");
            let starting = allocation_of(
                &self.topology,
                id.clone(),
                workload.clone(),
                &gpus,
                AllocationState::Bound,
            )
            .expect("the GPUs are free again");
            let allocations = Arc::make_mut(&mut self.input.allocations);
            let gone = allocations.remove(&ended).expect("the job is there");
            allocations.insert(id.clone(), starting);
            self.jobs[place] = (id, gpus);
            self.input.revision = Revision::new(self.input.revision.get() + 1);
            self.event(
                EventKind::Signal,
                gone.workload(),
                "the job finishes its work",
            );
            self.event(EventKind::Decision, &workload, "placed");
        }
        // A job that was on its way comes to run.
        if self.rng.chance(1, 4) {
            let place = self.rng.below(self.jobs.len() as u64) as usize;
            let (id, gpus) = self.jobs[place].clone();
            let waiting = self.input.allocations[&id].state() != AllocationState::Running;
            if waiting {
                let workload = self.input.allocations[&id].workload().clone();
                let running: Allocation = allocation_of(
                    &self.topology,
                    id.clone(),
                    workload.clone(),
                    &gpus,
                    AllocationState::Running,
                )
                .expect("the GPUs are its own");
                Arc::make_mut(&mut self.input.allocations).insert(id, running);
                self.input.revision = Revision::new(self.input.revision.get() + 1);
                self.event(EventKind::Signal, &workload, "an agent reports started");
            }
        }
        // The queue of those that wait: one comes or one goes, and
        // those that wait have waited a second longer.
        if self.rng.chance(1, 6) {
            let rows = &mut self.input.pending;
            if rows.len() < 40 && (rows.is_empty() || self.rng.chance(1, 2)) {
                rows.push(PendingRow {
                    workload: format!("wait-{:06}", self.second)
                        .parse()
                        .expect("a legal ID"),
                    queue: "research".parse().expect("a legal ID"),
                    class: "normal".parse().expect("a legal name"),
                    gpus: 8,
                    waited_ms: 0,
                    top_reason: None,
                });
            } else {
                rows.remove(0);
            }
            self.input.summary.pending = rows.len() as u32;
            self.input.queues[1].pending = rows.len() as u32;
        }
        if self.second.is_multiple_of(10) {
            for row in &mut self.input.pending {
                row.waited_ms += 10_000;
            }
        }
        &self.input
    }
}
