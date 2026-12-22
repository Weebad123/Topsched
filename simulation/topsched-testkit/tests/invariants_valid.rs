//! Zero false positives: the invariants say nothing about states and
//! runs that are valid.
//!
//! * **1 000 generated states.** For each of 1 000 seeds: a cluster of
//!   a random family and size, the standard tenancy on it, a stream of
//!   generated workloads, and the real scheduler stepped on them, with
//!   an agent in the place of the world outside; withdrawals, resizes
//!   and, for every other seed, faults and repairs. The state the
//!   engine holds, the store and the event log are each put to their
//!   standard set of invariants, mid-run and at the end. And for every
//!   seed, a state made by the generators alone — background jobs and
//!   health noise on the cluster — is put to the state set as well.
//! * **A 1 000-step run** on one scalable unit of NVL72 racks, with a
//!   stream that keeps the cluster busy: the state and the store are
//!   checked after every step, the log every hundred.
//!
//! A run with faults leaves [`EventualAdmission`] out: GPUs taken out
//! of service are not in a log, so it cannot tell capacity that is
//! free from capacity that is gone.
//!
//! [`EventualAdmission`]: topsched_testkit::invariants::liveness::EventualAdmission

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use topsched_testkit::gen::{
    expand, generate, health_noise, occupancy, random_spec, BackgroundJob, Family, FaultEvent,
    GenConfig, InferenceDist, LogUniform, OccupancyPattern, ScaleBounds, SizeDist, WorkloadCtx,
    WorkloadDist,
};
use topsched_testkit::invariants::liveness::{
    NoStuckLifecycle, PreemptionsComplete, ReservationsHonoured,
};
use topsched_testkit::invariants::{
    report, InvariantSet, StateSubject, StoreSubject, TraceSubject, Violation,
};
use topsched_testkit::seed::SEED_ENV;
use topsched_testkit::topsched_core::cycle::{PolicyConfig, Signal};
use topsched_testkit::topsched_core::index::{ClusterSnapshot, IndexConfig};
use topsched_testkit::topsched_core::model::constraints::{Constraints, DomainSelector};
use topsched_testkit::topsched_core::model::health::{ComponentRef, HealthState};
use topsched_testkit::topsched_core::model::ids::{
    DurationMs, GpuId, NodeId, PlaneId, Revision, Timestamp,
};
use topsched_testkit::topsched_core::model::topology::TopologyLevel;
use topsched_testkit::topsched_core::model::workload::{Workload, WorkloadKind};
use topsched_testkit::topsched_core::topology::loader::from_spec;
use topsched_testkit::topsched_core::topology::{Topology, TopologySpec};
use topsched_testkit::topsched_runtime::embedded::{AgentBehaviour, DelayRange, SteppedRuntime};
use topsched_testkit::topsched_runtime::engine::EngineConfig;
use topsched_testkit::topsched_runtime::store::{AnyCodec, Key, TypedStore};
use topsched_testkit::topsched_runtime::testing::{BootstrapBundle, ClusterPreset, TenancyPreset};
use topsched_testkit::{ReproLine, Rng, Seed};

/// How far the clock moves between two steps.
const STEP_MS: u64 = 500;

/// A policy with timeouts short enough to run out in a short run.
fn policy() -> PolicyConfig {
    PolicyConfig {
        fabric_ready_timeout: DurationMs::from_millis(6_000),
        bind_timeout: DurationMs::from_millis(6_000),
        release_timeout: DurationMs::from_millis(6_000),
        retain_terminal_for: DurationMs::from_millis(8_000),
        ..PolicyConfig::default()
    }
}

/// An agent that answers within a second, and whose fabric fails now
/// and then.
fn agent(seed: Seed) -> AgentBehaviour {
    AgentBehaviour {
        fabric_delay_ms: DelayRange::new(50, 600),
        bind_delay_ms: DelayRange::new(50, 300),
        start_delay_ms: DelayRange::new(50, 600),
        fabric_failure_bp: 300,
        runtime_from_workload: true,
        checkpoint_ack_delay_ms: DelayRange::new(50, 400),
        release_delay_ms: DelayRange::new(50, 300),
        seed: seed.get(),
    }
}

/// A scheduler on a cluster, with what makes workloads for it.
struct World {
    runtime: SteppedRuntime,
    ctx: WorkloadCtx,
    topology: Arc<Topology>,
    handed_in: Vec<Workload>,
    down: Vec<ComponentRef>,
}

impl World {
    /// The standard tenancy on the cluster `spec` describes.
    fn new(config: &GenConfig, spec: TopologySpec) -> Self {
        let topology = Arc::new(from_spec(&spec).unwrap());
        let ctx = WorkloadCtx::new(config, &topology, TenancyPreset::Standard).unwrap();
        let bundle = BootstrapBundle {
            // The preset is not looked at: the topology is the spec.
            cluster: ClusterPreset::Tiny,
            topology: spec,
            tenants: ctx.tenants().to_vec(),
            projects: TenancyPreset::Standard.projects(),
            queues: ctx.queues().to_vec(),
            classes: ctx.classes().to_vec(),
            policy: policy(),
        };
        let runtime =
            SteppedRuntime::new(bundle, EngineConfig::default(), Some(agent(config.seed))).unwrap();
        Self {
            runtime,
            ctx,
            topology,
            handed_in: Vec::new(),
            down: Vec::new(),
        }
    }

    fn submit(&mut self, dist: &WorkloadDist, rng: &mut Rng, n: usize) {
        self.ctx.at(self.runtime.now());
        for workload in generate(dist, &mut self.ctx, rng, n).unwrap() {
            let workload = constrained(&workload, &self.topology, rng);
            self.handed_in.push(workload.clone());
            self.runtime.submit(workload).unwrap();
        }
    }

    fn step(&mut self) {
        self.runtime.step().unwrap();
        self.runtime.advance(STEP_MS);
    }

    /// Writes the health records of `event`, as an administrator would.
    fn inject(&mut self, event: &FaultEvent) {
        let typed = TypedStore::new(self.runtime.store().clone(), AnyCodec::default());
        for record in expand(event, &self.topology, self.runtime.now()) {
            typed
                .put_typed(&Key::health(&record.component()), &record, None)
                .unwrap();
        }
    }

    /// Something from outside: a withdrawal, a resize, and with
    /// `faults`, a fault or a repair.
    fn disturb(&mut self, rng: &mut Rng, faults: bool) -> &'static str {
        let any = rng.pick(&self.handed_in).cloned();
        match rng.below(if faults { 6 } else { 3 }) {
            0 => {
                // Refused if it has ended: that happens too.
                if let Some(workload) = any {
                    let _ = self.runtime.withdraw(workload.id());
                }
                "withdrawals"
            }
            1 | 2 => {
                let service = self
                    .handed_in
                    .iter()
                    .filter(|workload| workload.kind() == WorkloadKind::Inference)
                    .nth(rng.below(4) as usize)
                    .cloned();
                if let Some(service) = service {
                    let most = service.lifecycle().max_replicas().unwrap_or(1);
                    let signal = Signal::ScaleReplicas {
                        workload: service.id().clone(),
                        replicas: rng.range_inclusive_u32(1, most),
                    };
                    self.runtime.push_signal(signal).unwrap();
                }
                "resizes"
            }
            3 | 4 => {
                let event = if rng.bernoulli_bp(5_000) {
                    let node = NodeId::new(rng.below(self.topology.node_count() as u64) as u32);
                    self.down.push(ComponentRef::Node(node));
                    FaultEvent::NodeDown { node }
                } else {
                    let gpu = GpuId::new(rng.below(self.topology.gpu_count() as u64) as u32);
                    self.down.push(ComponentRef::Gpu(gpu));
                    let states = [HealthState::Quarantined, HealthState::Degraded];
                    FaultEvent::GpuHealth {
                        gpu,
                        state: *rng.pick(&states).unwrap(),
                    }
                };
                self.inject(&event);
                "faults"
            }
            _ => {
                if !self.down.is_empty() {
                    let index = rng.below(self.down.len() as u64) as usize;
                    let component = self.down.swap_remove(index);
                    self.inject(&FaultEvent::Repair { component });
                }
                "repairs"
            }
        }
    }

    /// Every violation of the three standard sets, of the state the
    /// engine holds, the store and the log.
    fn violations(&self, with_admission: bool, log: bool) -> Vec<Violation> {
        let mirror = self.runtime.engine().mirror();
        let mut found =
            InvariantSet::<StateSubject<'_>>::standard().check(&StateSubject::of_mirror(mirror));
        // The store as of the mirror's revision: the state the engine
        // has taken in.
        let store = StoreSubject::at(&**self.runtime.store(), mirror.revision);
        found.extend(InvariantSet::<StoreSubject<'_>>::standard().check(&store));
        if log {
            let trace = TraceSubject::new(self.runtime.log(), &mirror.policy);
            let set = if with_admission {
                InvariantSet::<TraceSubject<'_>>::standard()
            } else {
                InvariantSet::new()
                    .add(NoStuckLifecycle::default())
                    .add(ReservationsHonoured::default())
                    .add(PreemptionsComplete::default())
            };
            found.extend(set.check(&trace));
        }
        found
    }
}

/// `workload`, and one time in six with a constraint on where it may
/// run: inside a leaf or a spine group, outside a node or an NVLink
/// domain, or on one plane. The generators ask for a GPU model alone.
fn constrained(workload: &Workload, topology: &Topology, rng: &mut Rng) -> Workload {
    let (mut require, mut forbid, mut plane) = (Vec::new(), Vec::new(), None);
    let any_at = |rng: &mut Rng, level| {
        rng.pick(topology.domains_at(level))
            .copied()
            .map(DomainSelector::ById)
    };
    match rng.below(24) {
        0 => require.extend(any_at(rng, TopologyLevel::Leaf)),
        1 => require.extend(any_at(rng, TopologyLevel::SpineGroup)),
        2 => forbid.extend(any_at(rng, TopologyLevel::Node)),
        3 => forbid.extend(any_at(rng, TopologyLevel::NvlinkDomain)),
        4 => plane = Some(PlaneId::new(rng.below(2) as u32)),
        _ => return workload.clone(),
    }
    let had = workload.constraints();
    let constraints = Constraints::new(
        had.gpu().clone(),
        had.slice().clone(),
        require,
        forbid,
        plane,
        had.isolation(),
        had.spread_across(),
        had.min_firmware().map(str::to_owned),
    );
    Workload::new(
        workload.id().clone(),
        workload.tenant().clone(),
        workload.project().clone(),
        workload.queue().clone(),
        workload.priority_class().clone(),
        workload.kind(),
        workload.role_sets().to_vec(),
        constraints,
        workload.preferences().clone(),
        workload.spares(),
        *workload.lifecycle(),
        workload.submitted_at(),
    )
    .unwrap()
}

/// A distribution for a small cluster: gangs of 1 to 16 GPUs that run
/// for seconds, and services of a few replicas.
fn dist(rng: &mut Rng) -> WorkloadDist {
    WorkloadDist {
        training_bp: rng.range_inclusive_u32(5_000, 9_500),
        size: SizeDist::Pow2 {
            min_exp: 0,
            max_exp: 4,
            weights: vec![3, 3, 3, 2, 1],
        },
        runtime_ms: LogUniform::new(1_000, 9_000),
        inference: InferenceDist {
            replicas: (1, 3),
            tp_choices: vec![1, 2, 4],
        },
        spares_bp: 1_500,
        ..WorkloadDist::default()
    }
}

/// Runs `check` for `seeds` seeds on all cores and returns what the
/// runs counted, added up; fails with the seeds whose check failed.
fn sweep(
    seeds: u64,
    check: impl Fn(Seed, &mut BTreeMap<&'static str, u64>) -> Result<(), String> + Sync,
) -> BTreeMap<&'static str, u64> {
    let base = Seed::from_env_or(&[SEED_ENV], Seed::new(0)).get();
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    let next = AtomicU64::new(0);
    let parts: Vec<(Vec<String>, BTreeMap<&'static str, u64>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let (mut failures, mut counts) = (Vec::new(), BTreeMap::new());
                    loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        if n >= seeds {
                            break (failures, counts);
                        }
                        let seed = Seed::new(base.wrapping_add(n));
                        if let Err(why) = check(seed, &mut counts) {
                            failures.push(format!("seed {seed}: {why}"));
                        }
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    });
    let mut failures = Vec::new();
    let mut counts: BTreeMap<&'static str, u64> = BTreeMap::new();
    for (failed, counted) in parts {
        failures.extend(failed);
        for (key, value) in counted {
            *counts.entry(key).or_default() += value;
        }
    }
    failures.sort();
    assert!(
        failures.is_empty(),
        "{} of {seeds} seeds had violations; the first:\n{}\n{}",
        failures.len(),
        failures
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n"),
        ReproLine::new(Seed::new(base), "invariants_valid", "topsched-testkit")
    );
    counts
}

fn count(counts: &mut BTreeMap<&'static str, u64>, key: &'static str, by: u64) {
    *counts.entry(key).or_default() += by;
}

#[test]
fn a_thousand_generated_states_violate_nothing() {
    const SEEDS: u64 = 1_000;
    let counts = sweep(SEEDS, |seed, counts| {
        let config = GenConfig::new(seed);
        let family = Family::ALL[(seed.get() % 4) as usize];
        let spec = random_spec(
            &mut config.topology_rng(),
            family,
            ScaleBounds::new(32, 320),
        )
        .map_err(|error| error.to_string())?;
        let faults = seed.get() % 2 == 1;

        // 1. A state the scheduler made.
        let mut world = World::new(&config, spec);
        let mut rng = config.workloads_rng();
        let dist = dist(&mut rng);
        let steps = 12 + rng.below(28);
        let mid = steps / 2;
        for step in 0..steps {
            if step < steps / 2 {
                let n = rng.below(5) as usize;
                world.submit(&dist, &mut rng, n);
            }
            if rng.bernoulli_bp(2_500) {
                let what = world.disturb(&mut rng, faults);
                count(counts, what, 1);
            }
            world.step();
            if step == mid || step + 1 == steps {
                let found = world.violations(!faults, step + 1 == steps);
                if !found.is_empty() {
                    return Err(format!("{family:?}, after step {step}: {}", report(&found)));
                }
                count(counts, "states checked", 1);
            }
        }
        let mirror = world.runtime.engine().mirror();
        count(counts, "gpus", mirror.topology.gpu_count() as u64);
        count(counts, "workloads", world.handed_in.len() as u64);
        count(
            counts,
            "allocations",
            mirror.snapshot.allocations().len() as u64,
        );
        count(counts, "log entries", world.runtime.log().len() as u64);
        count(
            counts,
            "reservations",
            mirror.snapshot.reservations().len() as u64,
        );

        // 2. A state the generators made: background jobs and health
        //    noise on the same cluster.
        let pattern = OccupancyPattern::ALL[(seed.get() / 4 % 4) as usize];
        let mut rng = config.occupancy_rng();
        let target = rng.range_inclusive_u32(0, 9_500);
        let jobs = occupancy(
            &world.topology,
            &mut rng,
            target,
            pattern,
            Timestamp::from_millis(1 << 40),
        )
        .map_err(|error| error.to_string())?;
        let noise = health_noise(&world.topology, &mut config.topology_rng(), 300, 200)
            .map_err(|error| error.to_string())?;
        let snapshot = ClusterSnapshot::from_parts(
            world.topology.clone(),
            Arc::new(IndexConfig::default()),
            Revision::new(1),
            noise,
            BackgroundJob::allocations(&jobs),
            [],
        )
        .map_err(|error| error.to_string())?;
        let nobody = BTreeMap::new();
        let subject = StateSubject::new(&world.topology, &snapshot, &nobody);
        let found = InvariantSet::<StateSubject<'_>>::standard().check(&subject);
        if !found.is_empty() {
            return Err(format!("{family:?}, {pattern:?}: {}", report(&found)));
        }
        count(counts, "generated states checked", 1);
        count(counts, "background jobs", jobs.len() as u64);
        Ok(())
    });
    println!("valid: {SEEDS} seeds, 0 violations; {counts:?}");
    assert_eq!(counts["generated states checked"], SEEDS);
    assert_eq!(counts["states checked"], 2 * SEEDS);
    for what in [
        "withdrawals",
        "resizes",
        "faults",
        "repairs",
        "allocations",
        "reservations",
    ] {
        assert!(
            counts.get(what).copied().unwrap_or(0) > 0,
            "{what}: {counts:?}"
        );
    }
}

#[test]
fn a_thousand_step_run_violates_nothing() {
    const STEPS: u64 = 1_000;
    let seed = Seed::from_env_or(&[SEED_ENV], Seed::new(72));
    let config = GenConfig::new(seed);
    let mut world = World::new(&config, ClusterPreset::Nvl72Su.topology_spec());
    let mut rng = config.workloads_rng();
    // Gangs of up to 64 GPUs: large enough for reservations.
    let dist = WorkloadDist {
        size: SizeDist::Pow2 {
            min_exp: 0,
            max_exp: 6,
            weights: vec![2, 2, 3, 3, 3, 2, 1],
        },
        runtime_ms: LogUniform::new(2_000, 20_000),
        ..dist(&mut rng)
    };
    let mut checks = 0;
    let mut disturbances: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut peak_allocations = 0;
    for step in 0..STEPS {
        // A stream of one workload every other step: some hundred
        // GPUs of gangs that come and go, and services that stay.
        if step % 2 == 0 {
            world.submit(&dist, &mut rng, 1);
        }
        if rng.bernoulli_bp(1_000) {
            *disturbances
                .entry(world.disturb(&mut rng, false))
                .or_default() += 1;
        }
        world.step();
        let log = (step + 1) % 100 == 0;
        let found = world.violations(true, log);
        assert!(
            found.is_empty(),
            "after step {step}: {}\n{}",
            report(&found),
            ReproLine::new(seed, "a_thousand_step_run", "topsched-testkit")
        );
        checks += 1;
        peak_allocations = peak_allocations.max(world.runtime.allocations().len());
    }
    let counts = world.runtime.log().counts();
    let kinds: BTreeMap<String, usize> =
        world
            .runtime
            .log()
            .decisions()
            .fold(BTreeMap::new(), |mut kinds, record| {
                *kinds.entry(format!("{:?}", record.kind)).or_default() += 1;
                kinds
            });
    println!(
        "valid: a {STEPS}-step run on 576 GPUs: {checks} states and stores checked, the log 10 \
         times, 0 violations; {} workloads handed in, at most {peak_allocations} allocations at \
         once; {disturbances:?}; log {counts:?}; decisions {kinds:?}",
        world.handed_in.len()
    );
    assert_eq!(checks, STEPS);
    // The run did what a run does.
    assert!(world.handed_in.len() >= 500, "{}", world.handed_in.len());
    for kind in [
        "Placed",
        "Released",
        "Pending",
        "Resized",
        "RolledBack",
        "Withdrawn",
    ] {
        assert!(
            kinds.get(kind).copied().unwrap_or(0) > 0,
            "{kind}: {kinds:?}"
        );
    }
}
