//! Fixtures shared by the integration tests.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};

pub mod cluster;

use topsched_admission::{
    AdmissionConfig, GpuDemand, PendingEntry, PriorityRegistry, QueueRegistry, RunningEntry,
};
use topsched_model::constraints::{Constraints, GpuSelector, Preferences, SparePolicy};
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DurationMs, PriorityClassName, QueueId, Timestamp, WorkloadId};
use topsched_model::tenancy::{PriorityClass, Queue, Quota, Tenant};
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};

pub const H100: GpuModel = GpuModel::H100Sxm;
pub const B200: GpuModel = GpuModel::B200;

pub const SECOND: u64 = 1_000;
pub const MINUTE: u64 = 60 * SECOND;
pub const HOUR: u64 = 60 * MINUTE;

pub fn at(ms: u64) -> Timestamp {
    Timestamp::from_millis(ms)
}

pub fn ms(ms: u64) -> DurationMs {
    DurationMs::from_millis(ms)
}

pub fn qid(name: &str) -> QueueId {
    name.parse().unwrap()
}

pub fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

pub fn class_name(name: &str) -> PriorityClassName {
    name.parse().unwrap()
}

pub fn demand(entries: &[(GpuModel, u32)]) -> GpuDemand {
    entries.iter().cloned().collect()
}

pub fn models(of: &[GpuModel]) -> BTreeSet<GpuModel> {
    of.iter().cloned().collect()
}

pub fn class(name: &str, value: i32, preemptible: bool) -> PriorityClass {
    PriorityClass {
        name: class_name(name),
        value,
        preemptible,
        can_preempt: !preemptible,
    }
}

/// `low` (100, preemptible), `normal` (200, preemptible) and `high`
/// (1 000, not preemptible).
pub fn priorities() -> PriorityRegistry {
    PriorityRegistry::new(vec![
        class("low", 100, true),
        class("normal", 200, true),
        class("high", 1_000, false),
    ])
    .unwrap()
}

pub fn tenant(id: &str) -> Tenant {
    Tenant {
        id: id.parse().unwrap(),
        display_name: id.to_uppercase(),
    }
}

pub fn quota(guaranteed: &[(GpuModel, u32)], limit: &[(GpuModel, u32)]) -> Quota {
    Quota::new(demand(guaranteed), demand(limit)).unwrap()
}

/// A queue of tenant `acme`, project `research`, that allows `low`,
/// `normal` and `high`.
pub fn queue(id: &str, weight: u32, quota: Quota, cohort: Option<&str>) -> Queue {
    Queue::new(
        qid(id),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        weight,
        quota,
        vec![class_name("low"), class_name("normal"), class_name("high")],
        cohort.map(str::to_owned),
    )
    .unwrap()
}

/// A queue with one guarantee and one limit, both of H100s.
pub fn h100_queue(
    id: &str,
    weight: u32,
    guaranteed: u32,
    limit: u32,
    cohort: Option<&str>,
) -> Queue {
    queue(
        id,
        weight,
        quota(&[(H100, guaranteed)], &[(H100, limit)]),
        cohort,
    )
}

pub fn registry(queues: Vec<Queue>) -> QueueRegistry {
    QueueRegistry::new(queues, vec![tenant("acme")]).unwrap()
}

/// What varies between test workloads.
#[derive(Clone)]
pub struct Spec {
    pub queue: &'static str,
    pub class: &'static str,
    pub gpus: u32,
    pub selector: GpuSelector,
    pub spares: SparePolicy,
    pub lifecycle: LifecyclePolicy,
    pub submitted_ms: u64,
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            queue: "a",
            class: "normal",
            gpus: 1,
            selector: GpuSelector::Model(H100),
            spares: SparePolicy::NONE,
            lifecycle: LifecyclePolicy::default(),
            submitted_ms: 0,
        }
    }
}

/// A batch workload of tenant `acme`, project `research`: one role set
/// of `gpus` single-GPU replicas.
pub fn workload(id: &str, spec: &Spec) -> Workload {
    workload_in(id, spec.queue, spec)
}

/// As [`workload`], in the queue called `queue`.
pub fn workload_in(id: &str, queue: &str, spec: &Spec) -> Workload {
    Workload::new(
        wid(id),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        qid(queue),
        class_name(spec.class),
        WorkloadKind::Batch,
        vec![RoleSet::new("worker", spec.gpus, 1, None, None).unwrap()],
        Constraints::for_gpu(spec.selector.clone()),
        Preferences::default(),
        spec.spares,
        spec.lifecycle,
        at(spec.submitted_ms),
    )
    .unwrap()
}

/// The pending entry of [`workload`] on a cluster of H100s and B200s.
pub fn pending(id: &str, spec: &Spec, queues: &QueueRegistry) -> PendingEntry {
    PendingEntry::from_workload(
        &workload(id, spec),
        &priorities(),
        queues,
        &models(&[H100, B200]),
    )
    .unwrap()
}

/// A pending entry built by hand, for tests that need thousands and do
/// not exercise `from_workload`.
pub fn entry(
    id: &str,
    queue: &str,
    class: (&str, i32),
    gpus: u32,
    submitted_ms: u64,
) -> PendingEntry {
    PendingEntry {
        workload: wid(id),
        queue: qid(queue),
        tenant: "acme".parse().unwrap(),
        class: class_name(class.0),
        class_value: class.1,
        preemptible: true,
        demand_models: models(&[H100]),
        gpus,
        expected_runtime: None,
        submitted_at: at(submitted_ms),
        pending_since: at(submitted_ms),
        attempts: 0,
        attained_gpu_ms: 0,
        last_reasons: Default::default(),
        last_attempt_at: None,
        admission_checks: BTreeMap::new(),
    }
}

/// The running entry of `pending` on all its GPUs of H100, none of them
/// borrowed, started at `now_ms`.
pub fn run(pending: &PendingEntry, now_ms: u64) -> RunningEntry {
    RunningEntry::starting(
        pending,
        format!("alloc-{}", pending.workload).parse().unwrap(),
        H100,
        pending.gpus,
        0,
        ms(0),
        at(now_ms),
    )
}

/// A configuration with a one-hour half-life and aging of one point a
/// minute, up to 50.
pub fn config() -> AdmissionConfig {
    AdmissionConfig {
        half_life: ms(HOUR),
        aging_step: ms(MINUTE),
        aging_cap: 50,
        ..AdmissionConfig::default()
    }
}

/// A small deterministic generator (xorshift64*), so that a failure can
/// be reproduced from its seed.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 33) as u32 % n
    }

    pub fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }

    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u32) as usize]
    }
}
