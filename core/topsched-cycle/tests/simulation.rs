//! Many cycles in a row on a cluster where everything happens:
//! workloads of every kind come and go, signals arrive late, twice or
//! never, GPUs fail, replicas are scaled, time jumps. After every
//! cycle the world must be whole: the snapshot recounts clean, the
//! inputs of the next cycle are consistent, no queue is over its
//! quota and the ledger says what the allocations hold, no gang runs
//! on part of its GPUs, and every decision that leaves a workload
//! waiting says why.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{cohort_queue, hgx, ms, queue, spec_with, wid, Rng, World, H100, MINUTE};
use topsched_cycle::decisions::{CycleOutput, DecisionKind, Notice, QueueOp};
use topsched_cycle::explain::{DecisionRecord, ExplainIndex};
use topsched_cycle::inputs::Signal;
use topsched_cycle::{CycleError, PolicyConfig, PolicyRegistry, PolicySet, Scheduler};
use topsched_model::allocation::AllocationState;
use topsched_model::constraints::SparePolicy;
use topsched_model::ids::{AllocationId, GpuId, WorkloadId};
use topsched_model::workload::{LifecyclePolicy, Workload, WorkloadKind};

/// What a simulation saw, added up.
#[derive(Default, Debug)]
struct Tally {
    cycles: u64,
    units: u64,
    kinds: BTreeMap<DecisionKind, u64>,
    submitted: u64,
    finished: u64,
    withdrawn: u64,
    warnings: u64,
}

impl Tally {
    fn add(&mut self, other: &Tally) {
        self.cycles += other.cycles;
        self.units += other.units;
        for (kind, count) in &other.kinds {
            *self.kinds.entry(*kind).or_insert(0) += count;
        }
        self.submitted += other.submitted;
        self.finished += other.finished;
        self.withdrawn += other.withdrawn;
        self.warnings += other.warnings;
    }

    fn of(&self, kind: DecisionKind) -> u64 {
        self.kinds.get(&kind).copied().unwrap_or(0)
    }
}

/// A cluster of 64 H100s under three queues: `a` and `b` lend to each
/// other, `c` stands alone.
fn cluster() -> World {
    World::new(
        hgx(2, 4),
        vec![
            cohort_queue("a", 24, 48, "pool"),
            cohort_queue("b", 24, 48, "pool"),
            queue("c", 16, 16),
        ],
    )
}

struct Sim {
    world: World,
    scheduler: Scheduler,
    rng: Rng,
    explain: ExplainIndex,
    tally: Tally,
    /// When each running workload ends by itself.
    ends: BTreeMap<WorkloadId, u64>,
    /// Workloads asked to checkpoint that have not acknowledged yet.
    asked: BTreeSet<WorkloadId>,
    next_id: u32,
}

impl Sim {
    fn new(seed: u64, config: PolicyConfig) -> Self {
        let mut world = cluster();
        world.seed = seed;
        let scheduler = Scheduler::new(
            world.snapshot.topology().clone(),
            PolicyRegistry::new(PolicySet::builtin(config)).unwrap(),
            None,
        )
        .unwrap();
        Self {
            world,
            scheduler,
            rng: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
            explain: ExplainIndex::new(),
            tally: Tally::default(),
            ends: BTreeMap::new(),
            asked: BTreeSet::new(),
            next_id: 0,
        }
    }

    /// A workload of a random kind, size, queue and class. Every one
    /// fits its queue's guarantee, so that it can always run once the
    /// cluster is quiet.
    fn workload(&mut self) -> Workload {
        let id = format!("w{}", self.next_id);
        self.next_id += 1;
        let queue = self.rng.pick(&["a", "a", "b", "b", "c"]);
        let class = self.rng.pick(&["low", "low", "normal", "normal", "high"]);
        let runtime = self
            .rng
            .chance(60)
            .then(|| ms(u64::from(2 + self.rng.below(30)) * MINUTE));
        let grace = ms(u64::from(self.rng.below(3)) * MINUTE);
        let submitted = self.world.now;
        match self.rng.below(10) {
            // Inference: replicas of one, two or four GPUs.
            0..=2 => {
                let per_replica = self.rng.pick(&[1, 2, 4]);
                let replicas = 1 + self.rng.below(16 / per_replica.max(2));
                let lifecycle =
                    LifecyclePolicy::new(true, grace, Some(1), Some(replicas + 2), runtime)
                        .unwrap();
                spec_with(
                    &id,
                    queue,
                    class,
                    WorkloadKind::Inference,
                    replicas,
                    per_replica,
                    SparePolicy::NONE,
                    lifecycle,
                    submitted,
                )
            }
            // Training gangs, some with a hot spare for every eight GPUs.
            3..=6 => {
                let gpus = self.rng.pick(&[2, 4, 8, 8, 12, 16]);
                let spares = if (8..16).contains(&gpus) && self.rng.chance(40) {
                    SparePolicy::new(Some((1, 8))).unwrap()
                } else {
                    SparePolicy::NONE
                };
                let lifecycle = LifecyclePolicy::new(true, grace, None, None, runtime).unwrap();
                spec_with(
                    &id,
                    queue,
                    class,
                    WorkloadKind::Training,
                    gpus,
                    1,
                    spares,
                    lifecycle,
                    submitted,
                )
            }
            // Batch jobs of any small size.
            _ => {
                let gpus = 1 + self.rng.below(12);
                let preemptible = self.rng.chance(80);
                let lifecycle =
                    LifecyclePolicy::new(preemptible, grace, None, None, runtime).unwrap();
                spec_with(
                    &id,
                    queue,
                    class,
                    WorkloadKind::Batch,
                    gpus,
                    1,
                    SparePolicy::NONE,
                    lifecycle,
                    submitted,
                )
            }
        }
    }

    /// The signals the world sends before the next cycle. With `quiet`
    /// nothing goes wrong any more: no failures, withdrawals or resizes.
    fn signals(&mut self, quiet: bool) -> Vec<Signal> {
        let mut signals = Vec::new();
        let allocations: Vec<(AllocationId, AllocationState, WorkloadId, Vec<GpuId>)> = self
            .world
            .snapshot
            .allocations()
            .iter()
            .map(|(id, found)| {
                (
                    id.clone(),
                    found.state(),
                    found.workload().clone(),
                    found.rank_gpus(),
                )
            })
            .collect();
        for (allocation, state, workload, gpus) in allocations {
            let runs_on = self
                .world
                .queues
                .running()
                .get(&workload)
                .is_some_and(|run| run.allocation == allocation);
            // Most signals arrive; some are late, a few never come.
            let arrives = self.rng.chance(if quiet { 100 } else { 80 });
            match state {
                AllocationState::Committed if !quiet && self.rng.chance(3) => {
                    signals.push(Signal::FabricFailed {
                        allocation,
                        detail: "partition refused".into(),
                    });
                }
                AllocationState::Committed if arrives => {
                    signals.push(Signal::FabricReady { allocation });
                }
                AllocationState::FabricReady if !quiet && self.rng.chance(3) => {
                    signals.push(Signal::BindFailed {
                        allocation,
                        detail: "node unreachable".into(),
                    });
                }
                AllocationState::FabricReady if arrives => {
                    signals.push(Signal::Bound { allocation });
                }
                AllocationState::Bound if arrives => {
                    signals.push(Signal::Started { allocation });
                }
                AllocationState::Running if runs_on => {
                    let now = self.world.now;
                    let length = u64::from(1 + self.rng.below(20)) * MINUTE;
                    let ends = *self.ends.entry(workload.clone()).or_insert(now + length);
                    if now >= ends {
                        self.ends.remove(&workload);
                        signals.push(Signal::JobFinished {
                            workload: workload.clone(),
                        });
                    } else if !quiet && self.rng.chance(2) {
                        // A GPU fails.
                        let failed = gpus[self.rng.below(gpus.len() as u32) as usize];
                        signals.push(Signal::SpareSwap {
                            allocation,
                            failed_gpu: failed,
                        });
                    } else if !quiet && self.rng.chance(4) {
                        let replicas = 1 + self.rng.below(10);
                        signals.push(Signal::ScaleReplicas {
                            workload: workload.clone(),
                            replicas,
                        });
                    }
                }
                AllocationState::Releasing if arrives => {
                    signals.push(Signal::ReleaseConfirmed { allocation });
                }
                _ => {}
            }
        }
        // Workloads asked to checkpoint mostly do.
        let asked: Vec<WorkloadId> = self.asked.iter().cloned().collect();
        for workload in asked {
            if quiet || self.rng.chance(70) {
                self.asked.remove(&workload);
                signals.push(Signal::CheckpointAck { workload });
            }
        }
        if !quiet {
            // Owners change their minds.
            let known: Vec<WorkloadId> = self.world.specs.keys().cloned().collect();
            if !known.is_empty() && self.rng.chance(6) {
                let workload = self.rng.pick(&known);
                signals.push(Signal::Withdraw { workload });
            }
            // Noise: repeats, and signals about nothing.
            if !signals.is_empty() && self.rng.chance(20) {
                let repeat = self.rng.pick(&signals);
                signals.push(repeat);
            }
            if self.rng.chance(10) {
                signals.push(Signal::Started {
                    allocation: "nobody-c0".parse().unwrap(),
                });
                signals.push(Signal::JobFinished {
                    workload: wid("nobody"),
                });
            }
            // In the order they happened to arrive.
            for index in (1..signals.len()).rev() {
                signals.swap(index, self.rng.below(index as u32 + 1) as usize);
            }
        }
        signals
    }

    /// One cycle: run it, check the output, commit it, check the world.
    fn cycle(&mut self, signals: Vec<Signal>) -> CycleOutput {
        let inputs = self.world.inputs(signals);
        let output = self
            .scheduler
            .run(inputs.clone())
            .unwrap_or_else(|error| panic!("cycle {}: {error}", self.tally.cycles));
        // The same inputs again give the same output.
        assert_eq!(self.scheduler.run(inputs).unwrap(), output);
        self.check_output(&output);
        self.world.commit(&output);
        self.world.check_invariants();

        for unit in &output.units {
            *self.tally.kinds.entry(unit.kind).or_insert(0) += 1;
            for op in &unit.queue_ops {
                match op {
                    QueueOp::Submit(_) => self.tally.submitted += 1,
                    QueueOp::Finish { workload, .. } => {
                        self.tally.finished += 1;
                        self.ends.remove(workload);
                        self.asked.remove(workload);
                    }
                    QueueOp::Withdraw { workload } => {
                        self.tally.withdrawn += 1;
                        self.asked.remove(workload);
                    }
                    QueueOp::Requeue { workload, .. } => {
                        self.ends.remove(workload);
                        self.asked.remove(workload);
                    }
                    _ => {}
                }
            }
            for notice in &unit.notices {
                if let Notice::CheckpointRequested { workload, .. } = notice {
                    self.asked.insert(workload.clone());
                }
            }
        }
        self.tally.warnings += output.metrics.warnings;
        self.tally.units += output.units.len() as u64;
        self.tally.cycles += 1;
        self.explain.ingest(&output.records);
        output
    }

    fn check_output(&self, output: &CycleOutput) {
        let cycle = self.tally.cycles;
        output.validate().unwrap();
        assert_eq!(output.revision_base, self.world.snapshot.revision());
        assert_eq!(
            output.carry.cycle_counter,
            self.world.carry.cycle_counter + 1
        );
        assert_eq!(output.records.len(), output.units.len());
        for (unit, record) in output.units.iter().zip(&output.records) {
            assert_eq!(record.cycle, self.world.carry.cycle_counter);
            // A decision that leaves a workload waiting says why.
            if DecisionRecord::needs_reason(unit.kind) {
                assert!(!record.top_reasons.is_empty(), "cycle {cycle}: {unit:?}");
            }
            match unit.kind {
                // A placement is one whole allocation, started and
                // charged in the same unit.
                DecisionKind::Placed | DecisionKind::Backfilled => {
                    let added: Vec<_> = unit
                        .deltas
                        .iter()
                        .filter_map(|delta| match delta {
                            topsched_index::Delta::AddAllocation(found) => Some(found),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(added.len(), 1, "cycle {cycle}");
                    assert_eq!(added[0].state(), AllocationState::Committed);
                    let spec = &self.world.specs[unit.workload.as_ref().unwrap()];
                    assert_eq!(added[0].ranks().len() as u32, spec.total_gpus());
                    let starts = unit
                        .queue_ops
                        .iter()
                        .filter(|op| matches!(op, QueueOp::Start { .. }))
                        .count();
                    assert_eq!(starts, 1);
                    let charged: u32 = unit
                        .queue_ops
                        .iter()
                        .map(|op| match op {
                            QueueOp::ChargeQuota { gpus, .. } => *gpus,
                            _ => 0,
                        })
                        .sum();
                    assert_eq!(charged as usize, added[0].gpus().len(), "cycle {cycle}");
                }
                // A workload that is not placed takes nothing.
                DecisionKind::Pending | DecisionKind::Rejected => {
                    assert!(
                        unit.deltas
                            .iter()
                            .all(|delta| !matches!(delta, topsched_index::Delta::AddAllocation(_))),
                        "cycle {cycle}"
                    );
                }
                _ => {}
            }
        }
    }

    fn advance(&mut self) {
        // Half a minute, and now and then a pause long enough for
        // deadlines to pass.
        self.world.now += if self.rng.chance(4) {
            u64::from(3 + self.rng.below(4)) * MINUTE
        } else {
            30_000
        };
    }

    /// `cycles` cycles of a busy cluster.
    fn busy(&mut self, cycles: u32, arrivals_percent: u32) {
        for _ in 0..cycles {
            while self.rng.chance(arrivals_percent) {
                let spec = self.workload();
                self.world.submit(spec);
            }
            let signals = self.signals(false);
            self.cycle(signals);
            self.advance();
        }
    }

    /// Runs until nothing is left, with nothing new coming in and
    /// nothing going wrong. Returns the cycles it took.
    fn drain(&mut self, most: u32) -> u32 {
        for cycle in 0..most {
            if self.world.specs.is_empty()
                && self
                    .world
                    .snapshot
                    .allocations()
                    .values()
                    .all(|found| found.state().is_terminal())
            {
                return cycle;
            }
            let signals = self.signals(true);
            self.cycle(signals);
            self.world.now += MINUTE;
        }
        let left: Vec<String> = self
            .world
            .specs
            .keys()
            .map(|id| {
                let why = self.explain.why(id).map(|record| {
                    format!(
                        "{}: {:?} {:?}",
                        record.kind, record.top_reasons, record.notes
                    )
                });
                format!("{id} ({why:?})")
            })
            .collect();
        panic!("not drained after {most} cycles: {left:?}");
    }

    fn assert_empty(&self) {
        let world = &self.world;
        assert!(world.queues.pending().is_empty() && world.queues.running().is_empty());
        let root = world.snapshot.topology().root();
        assert_eq!(world.snapshot.free(root, &H100), 64);
        for queue in world.registry.queues() {
            assert_eq!(world.quota.in_use(queue.id(), &H100), 0);
        }
        assert!(world.carry.preemptions_in_flight.is_empty());
        assert!(world.carry.deadlines.is_empty());
        assert!(world.carry.stop_deadlines.is_empty());
        assert!(world.carry.requeue_on_release.is_empty());
        assert!(world
            .snapshot
            .reservations()
            .values()
            .all(|held| held.state() != topsched_model::reservation::ReservationState::Active));
    }
}

fn simulate(seed: u64, config: PolicyConfig, cycles: u32) -> Tally {
    let mut sim = Sim::new(seed, config);
    sim.busy(cycles, 45);
    let drained = sim.drain(600);
    assert!(drained > 0);
    sim.assert_empty();
    // Everything that came in went out again, one way or the other.
    assert_eq!(
        sim.tally.submitted,
        sim.tally.finished + sim.tally.withdrawn,
        "seed {seed}: {:?}",
        sim.tally
    );
    // The index answers for the last cycle: nobody is left waiting.
    assert!(sim.explain.pending_summary().is_empty());
    sim.tally
}

#[test]
fn the_world_stays_whole_across_cycles_under_the_default_policy() {
    let mut total = Tally::default();
    for seed in 1..=8 {
        total.add(&simulate(seed, PolicyConfig::default(), 120));
    }
    println!("{total:?}");
    assert!(total.cycles > 8 * 120);
    assert!(total.submitted > 250, "{total:?}");
    // The simulation went through everything a cycle can decide.
    for kind in [
        DecisionKind::Placed,
        DecisionKind::Pending,
        DecisionKind::Reserved,
        DecisionKind::Backfilled,
        DecisionKind::RolledBack,
        DecisionKind::Released,
        DecisionKind::Resized,
        DecisionKind::SpareSwapped,
        DecisionKind::Withdrawn,
        DecisionKind::LifecycleAdvanced,
    ] {
        assert!(total.of(kind) > 0, "no {kind} decision in {total:?}");
    }
    assert!(total.warnings > 0);
}

#[test]
fn the_world_stays_whole_when_room_is_made_by_preemption() {
    let config = PolicyConfig {
        reservations_enabled: false,
        tie_shuffle: true,
        ..PolicyConfig::default()
    };
    let mut total = Tally::default();
    for seed in 101..=106 {
        total.add(&simulate(seed, config.clone(), 120));
    }
    println!("{total:?}");
    for kind in [
        DecisionKind::Placed,
        DecisionKind::PreemptionPlanned,
        DecisionKind::PreemptionExecuted,
        DecisionKind::Released,
    ] {
        assert!(total.of(kind) > 0, "no {kind} decision in {total:?}");
    }
    assert_eq!(total.of(DecisionKind::Reserved), 0);
}

#[test]
fn the_world_stays_whole_under_tight_budgets_and_short_deadlines() {
    // Two admissions' worth of work per cycle, deadlines that pass
    // while signals are still on their way, nothing kept for long.
    let config = PolicyConfig {
        max_cycle_work_units: 400,
        fabric_ready_timeout: ms(45_000),
        bind_timeout: ms(45_000),
        release_timeout: ms(MINUTE),
        retain_terminal_for: ms(MINUTE),
        inference_first: false,
        reservation_min_gpus: 4,
        ..PolicyConfig::default()
    };
    let mut total = Tally::default();
    for seed in 201..=205 {
        total.add(&simulate(seed, config.clone(), 120));
    }
    println!("{total:?}");
    assert!(total.of(DecisionKind::RolledBack) > 0, "{total:?}");
    assert!(total.of(DecisionKind::Released) > 0, "{total:?}");
}

#[test]
fn a_simulation_is_the_same_every_time() {
    let run = |seed| {
        let mut sim = Sim::new(seed, PolicyConfig::default());
        let mut outputs = Vec::new();
        for _ in 0..60 {
            while sim.rng.chance(45) {
                let spec = sim.workload();
                sim.world.submit(spec);
            }
            let signals = sim.signals(false);
            outputs.push(sim.cycle(signals));
            sim.advance();
        }
        (
            outputs,
            sim.world.snapshot.allocations().clone(),
            sim.world.carry.clone(),
        )
    };
    let (first, allocations, carry) = run(7);
    let (second, allocations_again, carry_again) = run(7);
    assert_eq!(first, second);
    assert_eq!(allocations, allocations_again);
    assert_eq!(carry, carry_again);
    // Another seed is another story.
    assert_ne!(run(8).0, first);
}

#[test]
fn a_driver_that_loses_part_of_a_unit_is_caught_by_the_next_cycle() {
    let mut sim = Sim::new(3, PolicyConfig::default());
    sim.busy(20, 60);
    assert!(!sim.world.queues.running().is_empty());
    let good = sim.world.clone();

    // The queues moved on and the cluster did not: a placement whose
    // deltas were dropped.
    let mut world = good.clone();
    let spec = sim.workload();
    let id = spec.id().clone();
    world.submit(spec);
    let output = sim.scheduler.run(world.inputs(Vec::new())).unwrap();
    let placed = output
        .units
        .iter()
        .find(|unit| unit.workload.as_ref() == Some(&id) && unit.kind == DecisionKind::Placed);
    if let Some(unit) = placed {
        topsched_cycle::decisions::apply_queue_ops(
            &mut world.queues,
            &mut world.quota,
            &mut world.history,
            &unit.queue_ops,
            common::at(world.now),
        )
        .unwrap();
        match sim.scheduler.run(world.inputs(Vec::new())) {
            Err(CycleError::InconsistentInputs(text)) => {
                assert!(text.starts_with("running-has-allocation"), "{text}");
            }
            other => panic!("{other:?}"),
        }
    }

    // The cluster moved on and the queues did not: an allocation the
    // queues know nothing of.
    let mut world = good.clone();
    let running = world.queues.running().keys().next().unwrap().clone();
    let saved = world.queues.save(&running);
    // What is saved of a workload nobody knows is nothing; restoring
    // that removes the workload.
    let nothing = world.queues.save(&wid("nobody-at-all"));
    world.queues.restore(&running, nothing);
    match sim.scheduler.run(world.inputs(Vec::new())) {
        Err(CycleError::InconsistentInputs(text)) => {
            assert!(
                text.starts_with("held-by-running") || text.starts_with("workload-has-spec"),
                "{text}"
            );
        }
        other => panic!("{other:?}"),
    }
    world.queues.restore(&running, saved);
    // Put right, the world runs again.
    assert!(sim.scheduler.run(world.inputs(Vec::new())).is_ok());

    // The carried state of another cycle: an allocation that is gone.
    let mut world = good;
    world.carry.deadlines.insert(
        "gone-c0".parse().unwrap(),
        (AllocationState::Committed, common::at(0)),
    );
    match sim.scheduler.run(world.inputs(Vec::new())) {
        Err(CycleError::InconsistentInputs(text)) => {
            assert!(text.starts_with("deadline-for-live"), "{text}");
        }
        other => panic!("{other:?}"),
    }
}
