//! What the world does when something happens: one small run for each
//! reaction, with delays that are fixed so that times can be held to
//! the millisecond.
//!
//! The cluster is one scalable unit of HGX nodes: 32 hosts of eight
//! GPUs, each host an NVLink domain.

use std::collections::BTreeSet;
use std::path::Path;

use topsched_simulator::events::SimEvent;
use topsched_simulator::faults::injector::{inject, COMPACT_KEEPS};
use topsched_simulator::metrics::Hold;
use topsched_simulator::scenario::{ArrivalPattern, Scenario, TimedWorkload, WorkloadSource};
use topsched_simulator::topsched_core::cycle::Signal;
use topsched_simulator::topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_simulator::topsched_core::model::constraints::SparePolicy;
use topsched_simulator::topsched_core::model::health::{ComponentRef, HealthState, Placeability};
use topsched_simulator::topsched_core::model::ids::{DurationMs, GpuId, NodeId, WorkloadId};
use topsched_simulator::topsched_core::model::shape::ParallelismShape;
use topsched_simulator::topsched_core::model::workload::{
    LifecyclePolicy, RoleSet, Workload, WorkloadKind,
};
use topsched_simulator::topsched_runtime::embedded::Sender;
use topsched_simulator::topsched_runtime::store::KvStore;
use topsched_simulator::topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, WorkloadFactory,
};
use topsched_simulator::workload::jobs::JobPhase;
use topsched_simulator::world::World;
use topsched_testkit::gen::{comm_profile_for, FaultEvent, WorkloadDist};
use topsched_testkit::invariants::{report, InvariantSet, StateSubject, StoreSubject};

/// Two hours, an engine that runs a cycle a second when there is
/// something to do and every ten seconds otherwise, and agents whose
/// every step takes a fixed time.
const BASE: &str = r"
name: reactions
seed: 11
horizon_ms: 7200000
cluster: { preset: hgx-su }
workloads: { explicit: [] }
agents:
  behaviour:
    fabric_delay_ms: { min: 200, max: 200 }
    bind_delay_ms: { min: 100, max: 100 }
    start_delay_ms: { min: 300, max: 300 }
    release_delay_ms: { min: 150, max: 150 }
    fabric_failure_bp: 0
jobs: { checkpoint_every_ms: 120000, checkpoint_cost_ms: 5000, restore_cost_ms: 8000, startup_ms: 2000 }
engine: { cycle_interval_ms: 10000, min_gap_ms: 1000 }
metrics: { sample_every_ms: 60000 }
";

const STARTUP_MS: u64 = 2_000;
const CHECKPOINT_EVERY_MS: u64 = 120_000;
const CHECKPOINT_COST_MS: u64 = 5_000;
const RESTORE_COST_MS: u64 = 8_000;
const BIND_DELAY_MS: u64 = 100;

fn factory() -> WorkloadFactory {
    WorkloadFactory::new(&BootstrapBundle::standard(ClusterPreset::HgxSu), 11)
}

/// A gang of `tp × dp` GPUs that runs for `runtime_ms`.
fn gang(factory: &mut WorkloadFactory, tp: u32, dp: u32, runtime_ms: u64) -> Workload {
    factory
        .training(tp * dp, tp, 1, Some(DurationMs::from_millis(runtime_ms)))
        .unwrap()
}

/// The world of [`BASE`], changed by `change`, with `workloads`
/// arriving at their times.
fn world_of(workloads: Vec<(u64, Workload)>, change: impl FnOnce(&mut Scenario)) -> World {
    let mut scenario = Scenario::from_yaml_str(BASE).unwrap();
    scenario.workloads = WorkloadSource::Explicit(
        workloads
            .into_iter()
            .map(|(at_ms, workload)| TimedWorkload { at_ms, workload })
            .collect(),
    );
    change(&mut scenario);
    World::build(scenario).unwrap()
}

/// Steps until `done` holds, and returns the events on the way.
fn drive(world: &mut World, done: impl Fn(&World) -> bool) -> Vec<(u64, SimEvent)> {
    let mut events = Vec::new();
    while !done(world) {
        match world.step().unwrap() {
            Some(event) => events.push(event),
            None => panic!("the run ended at {} ms before it got there", world.now_ms()),
        }
    }
    events
}

/// Runs up to the moment `to`: every event before it is carried out,
/// and the clock says `to`.
fn drive_to(world: &mut World, to: u64) -> Vec<(u64, SimEvent)> {
    let events = world.run_until(to).unwrap();
    assert_eq!(world.now_ms(), to);
    events
}

fn phase(world: &World, workload: &WorkloadId) -> JobPhase {
    // Not handed in yet: it waits.
    let Some(job) = world.jobs.get(workload) else {
        return JobPhase::Waiting;
    };
    let mut job = job.clone();
    job.advance(world.now_ms()).unwrap();
    job.phase()
}

fn allocation_of(world: &World, workload: &WorkloadId) -> Option<Allocation> {
    world
        .allocations()
        .find(|allocation| allocation.workload() == workload)
        .cloned()
}

fn running(world: &World, workload: &WorkloadId) -> bool {
    phase(world, workload) == JobPhase::Running
}

fn assert_sound(world: &World) {
    let mut found = InvariantSet::<StateSubject<'_>>::standard().check(&world.state_subject());
    found.extend(InvariantSet::<StoreSubject<'_>>::standard().check(&world.store_subject()));
    assert!(
        found.is_empty(),
        "at {} ms: {}",
        world.now_ms(),
        report(&found)
    );
    let conservation = world.summary().conservation;
    assert!(conservation.holds(), "{conservation:?}");
    for (workload, job) in &world.jobs {
        assert!(
            job.accounting().is_conserved(),
            "{workload}: {:?}",
            job.accounting()
        );
    }
}

/// The signals the world sent, in order, by their kind.
fn sent(world: &World) -> Vec<&'static str> {
    world
        .event_log
        .signals()
        .filter(|(from, _)| *from == Sender::Caller)
        .map(|(_, signal)| signal.kind())
        .collect()
}

fn down(gpu: GpuId) -> FaultEvent {
    FaultEvent::GpuHealth {
        gpu,
        state: HealthState::Quarantined,
    }
}

// ---------------------------------------------------------------------
// A job's life
// ---------------------------------------------------------------------

#[test]
fn a_workload_arrives_is_brought_up_runs_and_ends() {
    let mut factory = factory();
    let runtime = 600_000;
    let job = gang(&mut factory, 8, 1, runtime);
    let id = job.id().clone();
    let mut world = world_of(vec![(1_000, job)], |_| {});
    let events = drive(&mut world, |world| world.is_over());
    assert_eq!(world.now_ms(), 7_200_000);

    // Brought up by the agents, one signal for each state, and
    // released when it was done.
    assert_eq!(
        sent(&world),
        [
            "fabric-ready",
            "bound",
            "started",
            "job-finished",
            "release-confirmed"
        ]
    );
    // Each signal came its agent's delay after the cycle that made
    // the state: cycles run on the second, the fabric takes 200 ms,
    // the bind 100 and the start 300.
    let signal_times: Vec<u64> = events
        .iter()
        .filter(|(_, event)| matches!(event, SimEvent::AgentSignal { .. }))
        .map(|(at, _)| *at)
        .collect();
    assert_eq!(signal_times[..3], [1_200, 2_100, 3_300]);

    // The job started when its allocation ran, 4 s in; it started up
    // for 2 s, worked for ten minutes and wrote four checkpoints of
    // 5 s on the way.
    let outcome = &world.metrics.outcomes[0];
    assert_eq!(outcome.workload, id);
    assert_eq!(outcome.wait_ms, Some(3_000));
    let end = events
        .iter()
        .find(|(_, event)| matches!(event, SimEvent::JobEnd { .. }))
        .map(|(at, _)| *at)
        .unwrap();
    let checkpoints = (runtime - 1) / CHECKPOINT_EVERY_MS;
    assert_eq!(
        end,
        4_000 + STARTUP_MS + runtime + checkpoints * CHECKPOINT_COST_MS
    );
    let taken = events
        .iter()
        .filter(|(_, event)| matches!(event, SimEvent::Checkpoint { .. }))
        .count() as u64;
    assert_eq!(taken, checkpoints);

    // It completed, a little slower than its work takes: the wait,
    // the start and the checkpoints.
    assert!(outcome.completed);
    assert!(outcome.finished_ms > end && outcome.finished_ms < end + 3_000);
    assert_eq!(outcome.completion_ms, outcome.finished_ms - 1_000);
    assert_eq!(
        outcome.slowdown_bp,
        Some(outcome.completion_ms * 10_000 / runtime)
    );
    assert_eq!(outcome.speed_bp, 10_000);
    let accounting = outcome.accounting;
    assert_eq!(accounting.useful, 8 * runtime);
    assert_eq!((accounting.lost, accounting.slowdown), (0, 0));
    assert_eq!(
        accounting.overhead,
        8 * (STARTUP_MS + checkpoints * CHECKPOINT_COST_MS + outcome.finished_ms - end)
    );
    assert_eq!(phase(&world, &id), JobPhase::Done);

    // The counters and the summary say the same.
    let summary = world.summary();
    let counters = &summary.counters;
    assert_eq!(
        (counters.submitted, counters.placements, counters.completed),
        (1, 1, 1)
    );
    assert_eq!(counters.rollbacks, 0);
    assert_eq!(summary.wait_ms["normal"].p50, 3_000);
    assert_eq!(summary.completion_ms.p50, outcome.completion_ms);
    assert_eq!(summary.accounting, accounting);
    assert_eq!(
        summary.goodput_bp as u64,
        accounting.useful * 10_000 / accounting.allocated
    );
    // The cluster held the job's GPUs from the cycle that placed it,
    // at 1 s, until the release was seen.
    let conservation = summary.conservation;
    assert_eq!(conservation.allocated_ms, 8 * (outcome.finished_ms - 1_000));
    assert_eq!(conservation.down_ms, 0);
    // Its GPUs ran from when the allocation ran until its release
    // was asked for: after the job's end, before the workload's.
    let ran = world.metrics.running_gpu_ms();
    assert!(
        8 * (end - 4_000) <= ran && ran < 8 * (outcome.finished_ms - 4_000),
        "{ran}"
    );
    assert_eq!(
        summary.utilisation_bp as u64,
        ran * 10_000 / (256 * 7_200_000)
    );
    // A sample a minute: 121 of them, the job in those of its time.
    let samples = &world.metrics.samples;
    assert_eq!(samples.len(), 121);
    assert_eq!((samples[0].at_ms, samples[0].gpus_allocated), (0, 0));
    assert_eq!(
        (
            samples[5].gpus_total,
            samples[5].gpus_healthy,
            samples[5].gpus_running
        ),
        (256, 256, 8)
    );
    assert_eq!(samples[120].gpus_allocated, 0);
    assert_eq!(samples[5].largest_gang_8, 248);
    assert_sound(&world);
}

#[test]
fn a_job_slowed_by_its_placement_takes_as_much_longer() {
    // Two workers of eight GPUs with traffic, on a cluster where the
    // only free hosts are two that share no leaf... on one HGX unit
    // every placement of two hosts is as good as any other: full
    // speed. So the speed is held to the model's own word for it.
    let shape = ParallelismShape::new(8, 1, 2, 1, 1).unwrap();
    let workers =
        RoleSet::new("worker", 2, 8, Some(shape), Some(comm_profile_for(&shape))).unwrap();
    let lifecycle = LifecyclePolicy::new(
        true,
        DurationMs::from_millis(60_000),
        None,
        None,
        Some(DurationMs::from_millis(300_000)),
    )
    .unwrap();
    let job = factory()
        .custom(
            WorkloadKind::Training,
            workers,
            SparePolicy::NONE,
            lifecycle,
        )
        .unwrap();
    let id = job.id().clone();
    let mut world = world_of(vec![(0, job.clone())], |_| {});
    drive(&mut world, |world| running(world, &id));
    let allocation = allocation_of(&world, &id).unwrap();
    let share = world.scenario.jobs.comm_share_bp;
    let expected = world.perf.speed(&job, &allocation, share).unwrap();
    assert_eq!(world.jobs[&id].speed_bp(), expected);
    assert_eq!(expected, 10_000);
    // The ideal placement of the shape was worked out once, and asked
    // for twice: by the world and by the test.
    assert_eq!(world.perf.cache_stats(), (2, 1));
}

// ---------------------------------------------------------------------
// Failed hardware
// ---------------------------------------------------------------------

#[test]
fn a_failed_gpu_is_swapped_for_a_free_one_and_the_job_goes_on() {
    let mut factory = factory();
    let job = gang(&mut factory, 4, 1, 900_000);
    let id = job.id().clone();
    let mut world = world_of(vec![(0, job)], |_| {});
    // Three minutes in: one checkpoint written, a minute of work past
    // it.
    drive_to(&mut world, 190_000);
    assert!(running(&world, &id));
    let before = allocation_of(&world, &id).unwrap();
    let failed = before.ranks()[1].gpu;
    let node = world.topology().gpu(failed).unwrap().node;
    let progress_before = {
        let mut job = world.jobs[&id].clone();
        job.advance(190_000).unwrap();
        (job.progress_ms(), job.last_checkpoint_ms())
    };
    assert_eq!(progress_before.1, CHECKPOINT_EVERY_MS);

    inject(&mut world, &down(failed)).unwrap();
    // Failed at once: back at its checkpoint, and the scheduler told.
    assert_eq!(phase(&world, &id), JobPhase::Failed);
    assert_eq!(world.jobs[&id].progress_ms(), CHECKPOINT_EVERY_MS);
    let failure = &world.failures()[0];
    assert_eq!(
        (
            failure.at_ms,
            &failure.workload,
            failure.allocation.clone(),
            failure.gpu,
            failure.cause.as_str()
        ),
        (190_000, &id, before.id().clone(), failed, "gpu")
    );
    assert_eq!(sent(&world).last(), Some(&"spare-swap"));
    assert_eq!(
        world.on_failed_hardware(),
        [(before.id().clone(), id.clone(), failed, 190_000)]
    );
    let lost = 4 * (progress_before.0 - CHECKPOINT_EVERY_MS);
    assert_eq!(world.metrics.lost_gpu_ms["gpu"], lost);
    assert_eq!(world.metrics.gpu(failed), Some((Hold::Running, true)));

    // The scheduler gives it a free GPU of the same host; the agents
    // bind afresh; the job restores and goes on.
    let events = drive(&mut world, |world| running(world, &id));
    let after = allocation_of(&world, &id).unwrap();
    assert_eq!(after.id(), before.id(), "the same allocation");
    assert_eq!(after.state(), AllocationState::Running);
    let replacement = after.ranks()[1].gpu;
    assert_ne!(replacement, failed);
    assert_eq!(world.topology().gpu(replacement).unwrap().node, node);
    assert!(!after.gpus().contains(&failed));
    assert_eq!(world.metrics.counters.spare_swaps, 1);
    assert_eq!(world.agents.stats().rebinds, 1);
    assert!(world.on_failed_hardware().is_empty());
    // The cycle that swapped the GPU ran the moment the scheduler was
    // told; the rebind took the agents' bind delay from there, and
    // the restore its cost from the rebind.
    let rebound = events
        .iter()
        .find(|(_, event)| {
            matches!(
                event,
                SimEvent::AgentSignal {
                    signal: Signal::Bound { .. },
                    ..
                }
            )
        })
        .map(|(at, _)| *at)
        .unwrap();
    assert_eq!(rebound, 190_000 + BIND_DELAY_MS);
    let mut restoring = world.jobs[&id].clone();
    restoring.advance(rebound + RESTORE_COST_MS - 1).unwrap();
    assert_eq!(restoring.phase(), JobPhase::Restoring);
    restoring.advance(rebound + RESTORE_COST_MS).unwrap();
    assert_eq!(restoring.phase(), JobPhase::Running);
    // The scheduler never heard of the rebind: it is the agents' own.
    assert_eq!(
        sent(&world).iter().filter(|kind| **kind == "bound").count(),
        1
    );
    // The failed GPU is free of the job, and still down.
    assert_eq!(world.metrics.gpu(failed), Some((Hold::None, true)));
    assert_eq!(world.metrics.gpu(replacement), Some((Hold::Running, false)));

    // And it runs to its end, having lost what it lost.
    drive(&mut world, |world| phase(world, &id) == JobPhase::Done);
    drive(&mut world, |world| !world.metrics.outcomes.is_empty());
    let outcome = &world.metrics.outcomes[0];
    assert!(outcome.completed);
    assert_eq!(outcome.accounting.lost, lost);
    assert_eq!(outcome.accounting.useful, 4 * 900_000);
    assert_eq!(world.summary().lost_gpu_hours_milli["gpu"], lost / 3_600);
    assert_eq!(world.metrics.counters.failures["gpu"], 1);
    assert_sound(&world);
}

#[test]
fn a_job_whose_host_goes_down_is_stopped_and_placed_afresh() {
    let mut factory = factory();
    let job = gang(&mut factory, 8, 1, 600_000);
    let id = job.id().clone();
    let mut world = world_of(vec![(0, job)], |_| {});
    drive_to(&mut world, 200_000);
    let before = allocation_of(&world, &id).unwrap();
    let node = world.topology().gpu(before.ranks()[0].gpu).unwrap().node;

    inject(&mut world, &FaultEvent::NodeDown { node }).unwrap();
    assert_eq!(phase(&world, &id), JobPhase::Failed);
    assert_eq!(world.failures()[0].cause, "node");
    assert_eq!(world.failures()[0].gpu, before.ranks()[0].gpu);
    for gpu in before.gpus() {
        assert!(world.faults.gpu_down(gpu));
    }

    // No GPU of the host is left to swap in: the scheduler asks the
    // job to checkpoint, which it has nothing to, stops it and places
    // it afresh, on another host.
    drive(&mut world, |world| {
        allocation_of(world, &id).is_some_and(|allocation| allocation.id() != before.id())
            && running(world, &id)
    });
    let after = allocation_of(&world, &id).unwrap();
    for gpu in after.gpus() {
        assert_ne!(world.topology().gpu(gpu).unwrap().node, node);
    }
    let kinds = sent(&world);
    let swap = kinds.iter().position(|kind| *kind == "spare-swap").unwrap();
    assert_eq!(
        kinds[swap + 1..swap + 3],
        ["checkpoint-ack", "release-confirmed"]
    );
    // It kept its checkpoint, and restored it after starting up.
    let job = &world.jobs[&id];
    assert_eq!(job.last_checkpoint_ms(), CHECKPOINT_EVERY_MS);
    assert!(job.generation() >= 3, "failed, asked, released");
    assert_eq!(world.agents.stats().rebinds, 0);
    assert_eq!(world.metrics.counters.placements, 2);
    // Stopped within seconds of the failure.
    let released = world.metrics.samples.len();
    assert!(released > 0);
    assert!(world.now_ms() < 200_000 + 30_000, "{}", world.now_ms());

    drive(&mut world, |world| !world.metrics.outcomes.is_empty());
    assert!(world.metrics.outcomes[0].completed);
    assert_eq!(world.metrics.outcomes[0].accounting.useful, 8 * 600_000);
    assert_sound(&world);
}

#[test]
fn a_job_that_starts_on_failed_hardware_fails_as_it_starts() {
    let mut factory = factory();
    let job = gang(&mut factory, 4, 1, 600_000);
    let id = job.id().clone();
    // Agents that do not look at the hardware, so that the bring-up
    // goes through.
    let mut world = world_of(vec![(0, job)], |scenario| {
        scenario.agents.bind_fails_on_down_hardware = false;
    });
    // Placed and not started: a GPU of it goes down.
    drive(&mut world, |world| allocation_of(world, &id).is_some());
    let allocation = allocation_of(&world, &id).unwrap();
    assert_eq!(allocation.state(), AllocationState::Committed);
    let gpu = allocation.ranks()[2].gpu;
    inject(&mut world, &down(gpu)).unwrap();
    // Nothing fails yet: the job has not started.
    assert!(world.failures().is_empty());
    assert_eq!(phase(&world, &id), JobPhase::Waiting);

    drive(&mut world, |world| !world.failures().is_empty());
    let failure = &world.failures()[0];
    assert_eq!((failure.gpu, failure.cause.as_str()), (gpu, "gpu"));
    assert_eq!(phase(&world, &id), JobPhase::Failed);
    // And it goes on once the scheduler has swapped the GPU.
    drive(&mut world, |world| running(world, &id));
    assert!(!allocation_of(&world, &id).unwrap().gpus().contains(&gpu));
    assert_sound(&world);

    // With agents that do look, the bind fails instead, and the
    // workload is placed again without that GPU.
    let mut factory = self::factory();
    let job = gang(&mut factory, 4, 1, 600_000);
    let id = job.id().clone();
    let mut world = world_of(vec![(0, job)], |_| {});
    drive(&mut world, |world| allocation_of(world, &id).is_some());
    let first = allocation_of(&world, &id).unwrap();
    inject(&mut world, &down(first.ranks()[2].gpu)).unwrap();
    drive(&mut world, |world| running(world, &id));
    assert!(world.failures().is_empty());
    assert_eq!(world.agents.stats().hardware_failures, 1);
    assert_eq!(world.metrics.counters.rollbacks, 1);
    let second = allocation_of(&world, &id).unwrap();
    assert_ne!(second.id(), first.id());
    assert!(!second.gpus().contains(&first.ranks()[2].gpu));
    // Rolled back before it ran: a new generation, and nothing lost.
    assert!(world.jobs[&id].generation() >= 1);
    assert_eq!(world.jobs[&id].accounting().lost, 0);
    assert_sound(&world);
}

#[test]
fn overlapping_faults_heal_when_the_last_is_repaired() {
    let mut world = world_of(Vec::new(), |_| {});
    let node = NodeId::new(5);
    let gpus = world.topology().node(node).unwrap().gpus().to_vec();
    let gpu = gpus[3];
    let healthy = |world: &World, gpu: GpuId| {
        let mirror = world.runtime.engine().mirror();
        mirror.snapshot.gpu_health(gpu).0 == Placeability::Placeable
    };

    drive_to(&mut world, 100_000);
    inject(&mut world, &FaultEvent::NodeDown { node }).unwrap();
    drive_to(&mut world, 150_000);
    inject(&mut world, &down(gpu)).unwrap();
    assert_eq!(world.faults.count(ComponentRef::Gpu(gpu)), 1);
    assert_eq!(world.faults.count(ComponentRef::Node(node)), 1);
    drive_to(&mut world, 200_000);
    assert!(gpus.iter().all(|gpu| !healthy(&world, *gpu)));

    // The host is repaired: the GPU with a fault of its own stays
    // down, in the world's view and in the scheduler's.
    inject(
        &mut world,
        &FaultEvent::Repair {
            component: ComponentRef::Node(node),
        },
    )
    .unwrap();
    drive_to(&mut world, 300_000);
    assert!(world.faults.gpu_down(gpu));
    assert!(!healthy(&world, gpu));
    for other in gpus.iter().filter(|other| **other != gpu) {
        assert!(!world.faults.gpu_down(*other));
        assert!(healthy(&world, *other), "{other}");
    }
    // A second fault on the host while the first GPU is still down,
    // and two repairs: the first heals nothing.
    inject(&mut world, &FaultEvent::NodeDown { node }).unwrap();
    inject(&mut world, &FaultEvent::NodeDown { node }).unwrap();
    assert_eq!(world.faults.count(ComponentRef::Node(node)), 2);
    drive_to(&mut world, 400_000);
    inject(
        &mut world,
        &FaultEvent::Repair {
            component: ComponentRef::Node(node),
        },
    )
    .unwrap();
    assert!(world.faults.gpu_down(gpus[0]));
    drive_to(&mut world, 500_000);
    assert!(!healthy(&world, gpus[0]));
    inject(
        &mut world,
        &FaultEvent::Repair {
            component: ComponentRef::Node(node),
        },
    )
    .unwrap();
    inject(
        &mut world,
        &FaultEvent::Repair {
            component: ComponentRef::Gpu(gpu),
        },
    )
    .unwrap();
    drive_to(&mut world, 600_000);
    assert!(gpus
        .iter()
        .all(|gpu| healthy(&world, *gpu) && !world.faults.gpu_down(*gpu)));
    assert_eq!(world.faults.active().count(), 0);

    // Down time, to the millisecond: eight GPUs from 100 s to 200 s,
    // one from 200 s to 300 s, eight from 300 s to 500 s.
    let conservation = world.summary().conservation;
    assert_eq!(conservation.down_ms, 8 * 100_000 + 100_000 + 8 * 200_000);
    assert_eq!(conservation.allocated_ms, 0);
    assert!(conservation.holds());
    let faults = &world.metrics.counters.faults;
    assert_eq!(
        (faults["node_down"], faults["gpu_health"], faults["repair"]),
        (3, 1, 4)
    );
    assert_sound(&world);
}

#[test]
fn a_link_flaps_as_often_as_it_is_told_and_fails_what_crosses_it() {
    // The NIC of a rank is on the link: every time it goes down, the
    // job on it fails; every time it comes up, nothing does.
    let mut factory = factory();
    let job = gang(&mut factory, 4, 1, 3_000_000);
    let id = job.id().clone();
    let mut world = world_of(vec![(0, job)], |_| {});
    drive_to(&mut world, 60_000);
    let allocation = allocation_of(&world, &id).unwrap();
    let rank = &allocation.ranks()[2];
    let nic = rank.nic.expect("a rank of a gang sends through a NIC");
    let link = world
        .topology()
        .links_of(topsched_simulator::topsched_core::model::topology::Endpoint::Nic(nic))[0];

    inject(
        &mut world,
        &FaultEvent::LinkFlap {
            link,
            period_ms: 20_000,
            count: 3,
        },
    )
    .unwrap();
    let events = drive_to(&mut world, 200_000);
    let toggles: Vec<(u64, u32)> = events
        .iter()
        .filter_map(|(at, event)| match event {
            SimEvent::FlapToggle {
                link: flapped,
                remaining,
            } if *flapped == link => Some((*at, *remaining)),
            _ => None,
        })
        .collect();
    // Down, up, down, up, down, up: a period apart.
    assert_eq!(
        toggles,
        [
            (60_000, 5),
            (80_000, 4),
            (100_000, 3),
            (120_000, 2),
            (140_000, 1),
            (160_000, 0)
        ]
    );
    assert!(!world.faults.link_down(link));
    assert_eq!(world.faults.count(ComponentRef::Link(link)), 0);
    // The first time down failed the job, for the link, at the GPU
    // whose NIC is on it; the scheduler moved the rank to another GPU,
    // whose NIC is on another link, so the flaps after that passed it
    // by.
    assert_eq!(world.failures().len(), 1);
    let failure = &world.failures()[0];
    assert_eq!(
        (failure.at_ms, failure.gpu, failure.cause.as_str()),
        (60_000, rank.gpu, "flap")
    );
    assert!(running(&world, &id));
    let after = allocation_of(&world, &id).unwrap();
    assert_ne!(after.ranks()[2].gpu, rank.gpu);
    assert_eq!(world.metrics.counters.faults["link_flap"], 1);
    // A flap of no times is no flap.
    inject(
        &mut world,
        &FaultEvent::LinkFlap {
            link,
            period_ms: 5,
            count: 0,
        },
    )
    .unwrap();
    assert!(drive_to(&mut world, 210_000)
        .iter()
        .all(|(_, event)| !matches!(event, SimEvent::FlapToggle { .. })));
    assert_sound(&world);
}

#[test]
fn a_firmware_wave_quarantines_its_share_at_once_and_each_gpu_is_repaired() {
    let mut factory = factory();
    let jobs: Vec<(u64, Workload)> = (0..12)
        .map(|n| (n * 1_000, gang(&mut factory, 8, 2, 4_000_000)))
        .collect();
    let run = || {
        let mut world = world_of(jobs.clone(), |_| {});
        drive_to(&mut world, 300_000);
        let model = world
            .topology()
            .gpu(GpuId::new(0))
            .unwrap()
            .spec
            .model()
            .clone();
        let plan_before = world.plan().len();
        let ran: Vec<Allocation> = world
            .allocations()
            .filter(|allocation| allocation.state() == AllocationState::Running)
            .cloned()
            .collect();
        inject(
            &mut world,
            &FaultEvent::FirmwareWave {
                model,
                share_bp: 2_500,
            },
        )
        .unwrap();
        let down: BTreeSet<GpuId> = world
            .topology()
            .gpus()
            .map(|gpu| gpu.id)
            .filter(|gpu| world.faults.gpu_down(*gpu))
            .collect();
        (world, down, plan_before, ran)
    };
    let (mut world, down, plan_before, ran) = run();
    // A quarter of 256, all at one instant.
    assert_eq!(down.len(), 64);
    // Every one has its repair in the plan, at a time of its own.
    let repairs: Vec<(u64, GpuId)> = world.plan()[plan_before..]
        .iter()
        .map(|(at, event)| match event {
            FaultEvent::Repair {
                component: ComponentRef::Gpu(gpu),
            } => (*at, *gpu),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        repairs.iter().map(|(_, gpu)| *gpu).collect::<BTreeSet<_>>(),
        down
    );
    let range = topsched_testkit::gen::FaultModel::default().repair_after_ms;
    assert!(repairs.iter().all(|(at, _)| range.contains(*at - 300_000)));
    assert!(
        repairs
            .iter()
            .map(|(at, _)| *at)
            .collect::<BTreeSet<_>>()
            .len()
            > 50
    );
    // Every job with a rank on one of them failed, for the firmware:
    // of gangs of 16 GPUs, nearly all that ran.
    let hit: BTreeSet<_> = ran
        .iter()
        .filter(|allocation| {
            allocation
                .ranks()
                .iter()
                .any(|rank| down.contains(&rank.gpu))
        })
        .map(|allocation| allocation.id().clone())
        .collect();
    assert!(
        hit.len() >= 4,
        "{} of {} jobs that ran",
        hit.len(),
        ran.len()
    );
    let failed: BTreeSet<_> = world
        .failures()
        .iter()
        .map(|failure| failure.allocation.clone())
        .collect();
    assert_eq!(failed, hit);
    assert_eq!(world.failures().len(), hit.len(), "each failed once");
    assert!(world
        .failures()
        .iter()
        .all(|failure| failure.cause == "firmware"));
    assert!(world
        .failures()
        .iter()
        .all(|failure| down.contains(&failure.gpu)));
    // The same seed, the same GPUs.
    assert_eq!(run().1, down);

    // The scheduler gets every job off what is down: GPU by GPU where
    // the host has one free, and by placing it afresh where not.
    drive_to(&mut world, 420_000);
    assert!(
        world.on_failed_hardware().is_empty(),
        "{:?}",
        world.on_failed_hardware()
    );
    for allocation in world.allocations() {
        assert!(
            allocation.gpus().iter().all(|gpu| !down.contains(gpu)),
            "{}",
            allocation.id()
        );
    }
    // As the repairs come, the GPUs come back.
    let first_repairs: Vec<GpuId> = repairs
        .iter()
        .filter(|(at, _)| *at <= 3_600_000)
        .map(|(_, gpu)| *gpu)
        .collect();
    drive_to(&mut world, 3_600_001);
    assert!(!first_repairs.is_empty());
    for gpu in &first_repairs {
        assert!(!world.faults.gpu_down(*gpu));
    }
    assert_sound(&world);
}

// ---------------------------------------------------------------------
// The agents and the engine
// ---------------------------------------------------------------------

#[test]
fn a_fabric_that_fails_rolls_the_placement_back_and_slow_agents_are_slow() {
    let mut factory = factory();
    let job = gang(&mut factory, 8, 1, 300_000);
    let id = job.id().clone();
    let mut world = world_of(vec![(1_000, job)], |_| {});
    inject(&mut world, &FaultEvent::FabricFailRate { bp: 10_000 }).unwrap();
    assert_eq!(world.agents.fabric_failure_bp(), 10_000);
    // Placed, failed, rolled back, placed again: three times over.
    drive(&mut world, |world| world.metrics.counters.rollbacks >= 3);
    assert!(world.agents.stats().fabric_failures >= 3);
    assert_eq!(phase(&world, &id), JobPhase::Waiting);
    assert_eq!(world.jobs[&id].generation(), 3);
    assert_eq!(*world.jobs[&id].accounting(), Default::default());
    assert!(sent(&world).iter().all(|kind| *kind == "fabric-failed"));

    // The fabric is mended, and the agents are slow for a while: every
    // step of the bring-up takes 30 s longer.
    inject(&mut world, &FaultEvent::FabricFailRate { bp: 0 }).unwrap();
    let now = world.now_ms();
    inject(
        &mut world,
        &FaultEvent::AgentDelay {
            extra_ms: 30_000,
            duration_ms: 70_000,
        },
    )
    .unwrap();
    let events = drive(&mut world, |world| running(world, &id));
    let times: Vec<u64> = events
        .iter()
        .filter(|(_, event)| matches!(event, SimEvent::AgentSignal { .. }))
        .map(|(at, _)| *at)
        .collect();
    // FabricReady, Bound and Started, 30 s late each while the delay
    // lasts; the pending FabricFailed of before is among the first.
    let late: Vec<u64> = times
        .iter()
        .copied()
        .filter(|at| *at > now + 30_000)
        .collect();
    assert!(late.len() >= 2, "{times:?}");
    assert!(late[1] - late[0] >= 30_000, "{times:?}");
    assert_eq!(
        world.metrics.counters.rollbacks,
        world.agents.stats().fabric_failures
    );
    drive(&mut world, |world| !world.metrics.outcomes.is_empty());
    assert!(world.metrics.outcomes[0].completed);
    assert_sound(&world);
}

#[test]
fn an_engine_that_crashes_loses_no_signal_and_leads_again_after_its_lease() {
    let mut factory = factory();
    let job = gang(&mut factory, 8, 1, 300_000);
    let id = job.id().clone();
    let mut world = world_of(vec![(1_000, job)], |_| {});
    // Up to the moment the agents say the workload has started: the
    // signal is in the engine's inbox, and no cycle has taken it.
    drive(&mut world, |world| sent(world).last() == Some(&"started"));
    let crashed = world.now_ms();
    assert!(!world.runtime.engine().inbox().is_empty());
    inject(&mut world, &FaultEvent::EngineCrash).unwrap();
    assert_eq!(world.counters.engine_restarts, 1);
    assert_eq!(world.counters.signals_redelivered, 1);
    assert!(!world.runtime.engine().status().leader);
    // The engine that follows has the signal.
    assert!(!world.runtime.engine().inbox().is_empty());
    assert!(world
        .event_log
        .notes()
        .any(|(_, code, _)| code == "engine_crash"));

    // Nothing is decided until the old lease has run out: 40 s, four
    // cycle intervals. Then the workload runs.
    drive_to(&mut world, crashed + 30_000);
    assert!(!world.runtime.engine().status().leader);
    assert_eq!(
        allocation_of(&world, &id).unwrap().state(),
        AllocationState::Bound
    );
    drive(&mut world, |world| running(world, &id));
    let waited = world.now_ms() - crashed;
    assert!((30_000..=52_000).contains(&waited), "{waited} ms");
    assert!(world.runtime.engine().status().leader);
    drive(&mut world, |world| !world.metrics.outcomes.is_empty());
    assert!(world.metrics.outcomes[0].completed);
    assert_sound(&world);
}

#[test]
fn the_store_is_compacted_and_a_leader_pause_is_only_a_warning() {
    let mut factory = factory();
    // Enough work for the store to have a history.
    let jobs: Vec<(u64, Workload)> = (0..60)
        .map(|n| (n * 5_000, gang(&mut factory, 2, 1, 120_000)))
        .collect();
    let mut world = world_of(jobs, |_| {});
    // Nothing to compact yet.
    inject(&mut world, &FaultEvent::StoreCompact).unwrap();
    assert_eq!(world.runtime.store().compacted_revision().get(), 0);

    drive(&mut world, |world| {
        world.runtime.store().current_revision().get() > COMPACT_KEEPS + 500
    });
    let current = world.runtime.store().current_revision().get();
    inject(&mut world, &FaultEvent::StoreCompact).unwrap();
    assert_eq!(
        world.runtime.store().compacted_revision().get(),
        current - COMPACT_KEEPS
    );
    assert!(world
        .event_log
        .notes()
        .any(|(_, code, detail)| code == "store_compact" && detail.contains(&current.to_string())));

    // A pause of the leader is something a simulation of one engine
    // cannot do: it says so, and goes on.
    let warnings = world.metrics.counters.warnings;
    let pause = FaultEvent::LeaderPause {
        node: "node-0".to_owned(),
        duration_ms: 30_000,
    };
    inject(&mut world, &pause).unwrap();
    assert_eq!(world.metrics.counters.warnings, warnings + 1);
    let (_, code, detail) = world.event_log.notes().last().unwrap();
    assert_eq!(code, "warning");
    assert!(
        detail.contains("unsupported in single-engine simulation"),
        "{detail}"
    );

    // The run goes on as if nothing had happened.
    drive(&mut world, |world| world.is_over());
    assert_eq!(world.metrics.counters.completed, 60);
    assert_eq!(world.metrics.counters.faults["store_compact"], 2);
    assert_sound(&world);
}

// ---------------------------------------------------------------------
// Where the work comes from
// ---------------------------------------------------------------------

#[test]
fn background_jobs_run_from_the_start_and_free_their_gpus() {
    let mut world = world_of(Vec::new(), |scenario| {
        *scenario = Scenario::from_yaml_str(&BASE.replace(
            "workloads: { explicit: [] }",
            "workloads: { explicit: [] }\nbackground: { target_bp: 5000, pattern: uniform, runtime: { lo: 600000, hi: 3600000 } }",
        ))
        .unwrap();
    });
    let jobs = world.counters.background_jobs;
    assert!(jobs >= 2, "{jobs}");
    // Before the first event they are in the store, and nowhere else.
    assert_eq!(world.jobs.len() as u64, jobs);
    assert!(world
        .jobs
        .values()
        .all(|job| job.phase() == JobPhase::Waiting));

    // The engine's first step takes them for workloads that run.
    drive_to(&mut world, 1);
    let held: usize = world
        .allocations()
        .map(|allocation| allocation.gpus().len())
        .sum();
    assert!(world
        .allocations()
        .all(|allocation| allocation.state() == AllocationState::Running));
    // Half the cluster, to within what was left out and one job.
    assert!((96..=128 + 64).contains(&held), "{held} GPUs held");
    assert_eq!(world.metrics.samples[0].gpus_running as usize, held);
    assert!(world.jobs.values().all(|job| job.allocation().is_some()));
    assert_sound(&world);

    // They run for the time drawn for them, and end.
    drive(&mut world, |world| world.is_over());
    assert_eq!(world.metrics.counters.completed, jobs);
    assert_eq!(world.allocations().count(), 0);
    for outcome in &world.metrics.outcomes {
        assert!(outcome.completed);
        assert!(outcome.workload.as_str().starts_with("bg-"));
        // Background jobs did not wait: they have no wait to count.
        assert_eq!(outcome.wait_ms, None);
        let ran = outcome.accounting.useful / u64::from(outcome.gpus);
        assert!((600_000..=3_600_000).contains(&ran), "{ran}");
    }
    assert!(world.summary().wait_ms.is_empty());
    assert_eq!(world.metrics.samples.last().unwrap().gpus_allocated, 0);
    assert_sound(&world);
}

#[test]
fn a_closed_loop_has_no_more_workloads_out_than_it_has_users() {
    let mut world = world_of(Vec::new(), |scenario| {
        scenario.workloads = WorkloadSource::Synthetic {
            dist: WorkloadDist {
                training_bp: 10_000,
                runtime_ms: topsched_testkit::gen::LogUniform::new(60_000, 300_000),
                ..WorkloadDist::default()
            },
            arrivals: ArrivalPattern::ClosedLoop {
                users: 3,
                think_ms: (10_000, 60_000),
            },
            count: None,
        };
    });
    let mut most = 0;
    while world.step().unwrap().is_some() {
        let out = world.metrics.counters.submitted - world.metrics.outcomes.len() as u64;
        assert!(out <= 3, "{out} workloads out at {} ms", world.now_ms());
        most = most.max(out);
    }
    // Every user came back again and again.
    let submitted = world.metrics.counters.submitted;
    assert_eq!(most, 3);
    assert!(submitted >= 30, "{submitted}");
    assert!(world.metrics.counters.completed >= submitted - 3);
    assert_sound(&world);
}

#[test]
fn two_worlds_of_one_scenario_are_one_run() {
    let text = BASE
        .replace("horizon_ms: 7200000", "horizon_ms: 3600000")
        .replace(
            "workloads: { explicit: [] }",
            "background: { target_bp: 3000, pattern: clustered }\n\
             workloads:\n  synthetic:\n    arrivals: { poisson: { mean_gap_ms: 60000 } }\n\
             faults:\n  model: { rate_per_million_gpu_hours: 40000, repair_after_ms: { lo: 60000, hi: 900000 } }",
        );
    let run = |text: &str| {
        let mut world = World::build(Scenario::from_yaml_str(text).unwrap()).unwrap();
        let events = world.run_to_end().unwrap();
        let summary = serde_json::to_string(&world.summary()).unwrap();
        (
            events,
            world.event_log.to_json_lines(),
            summary,
            world.failures().to_vec(),
        )
    };
    let first = run(&text);
    let second = run(&text);
    assert!(first.0 > 500, "{} events", first.0);
    assert!(!first.3.is_empty(), "jobs failed");
    assert_eq!(first.0, second.0);
    assert_eq!(
        first.1, second.1,
        "the event logs are the same, byte for byte"
    );
    assert_eq!(first.2, second.2);
    assert_eq!(first.3, second.3);
    // Another seed is another run.
    let other = run(&text.replace("seed: 11", "seed: 12"));
    assert_ne!(other.1, first.1);
}

#[test]
fn every_bundled_scenario_builds_and_begins() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "yaml"))
        .map(|path| path.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names.len(), 7);
    for name in names {
        // The cluster of 20 480 GPUs takes minutes to schedule on
        // without optimisation: it is built and begun in release.
        if name == "large-20k" && cfg!(debug_assertions) {
            continue;
        }
        let began = std::time::Instant::now();
        let scenario = Scenario::load(dir.join(format!("{name}.yaml"))).unwrap();
        let fingerprint = scenario.fingerprint();
        let mut world = World::build(scenario).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(world.scenario.fingerprint(), fingerprint);
        // Its first ten minutes, or four hundred events.
        while world.counters.events < 400 && world.now_ms() < 600_000 {
            if world.step().unwrap().is_none() {
                break;
            }
        }
        assert_sound(&world);
        let counters = &world.metrics.counters;
        println!(
            "world: {name}: {} GPUs, {} background jobs, {} fault events planned; after {} \
             events and {} s: {} handed in, {} placed, {} cycles ({:?})",
            world.topology().gpu_count(),
            world.counters.background_jobs,
            world.plan().len(),
            world.counters.events,
            world.now_ms() / 1_000,
            counters.submitted,
            counters.placements,
            counters.cycles,
            began.elapsed()
        );
        assert!(counters.cycles > 0, "{name}");
        assert!(
            counters.submitted + world.counters.background_jobs > 0,
            "{name}"
        );
    }
}

/// A cluster from a generator, a tenancy written out, a trace, a fault
/// plan in a file and overrides of the policy: a world is built from
/// each as from the presets.
#[test]
fn a_world_is_built_from_every_kind_of_source() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("world-sources");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let trace = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/traces/native.jsonl");
    std::fs::copy(trace, dir.join("trace.jsonl")).unwrap();
    // A plan written out of order: a host down, an engine crash, the
    // host repaired.
    let plan = topsched_testkit::gen::FaultPlan {
        events: vec![
            (
                900_000,
                FaultEvent::Repair {
                    component: ComponentRef::Node(NodeId::new(0)),
                },
            ),
            (
                60_000,
                FaultEvent::NodeDown {
                    node: NodeId::new(0),
                },
            ),
            (120_000, FaultEvent::EngineCrash),
        ],
        arrivals: Vec::new(),
    };
    let mut sorted = plan.clone();
    sorted.sort();
    std::fs::write(
        dir.join("plan.json"),
        serde_json::to_string(&sorted).unwrap(),
    )
    .unwrap();
    // The standard tenancy, written out for 64 GPUs.
    let preset = topsched_simulator::topsched_runtime::testing::TenancyPreset::Standard;
    let model = ClusterPreset::HgxSu.gpu_model();
    let tenancy = serde_json::json!({ "explicit": {
        "tenants": preset.tenants(),
        "projects": preset.projects(),
        "queues": preset.queues(&model, 64),
        "classes": preset.classes(),
    }});
    let text = format!(
        r#"
name: sources
seed: 5
horizon_ms: 1800000
cluster: {{ generator: {{ kind: hgx_superpod, num_sus: 1, nodes_per_su: 8 }} }}
tenancy: {tenancy}
policy: {{ toml: "tie_shuffle = true" }}
policy_overrides: {{ reservation_min_gpus: 4 }}
workloads:
  trace: {{ path: trace.jsonl, format: native_jsonl, time_scale_bp: 20000 }}
faults: {{ plan: plan.json }}
engine: {{ cycle_interval_ms: 10000, min_gap_ms: 1000 }}
"#
    );
    std::fs::write(dir.join("sources.yaml"), text).unwrap();
    let scenario = Scenario::load(dir.join("sources.yaml")).unwrap();
    let mut world = World::build(scenario).unwrap();
    assert_eq!(world.topology().gpu_count(), 64);
    assert!(world.policy().tie_shuffle);
    assert_eq!(world.policy().reservation_min_gpus, 4);
    assert_eq!(world.plan(), &sorted.events[..]);
    world.run_to_end().unwrap();
    // The trace's seven workloads were handed in, twice as fast: the
    // last, 17 s into the trace, at 8.5 s.
    assert_eq!(world.metrics.counters.submitted, 7);
    let last = world
        .jobs
        .keys()
        .map(|id| id.as_str().to_owned())
        .max()
        .unwrap();
    assert!(last.starts_with("t-"), "{last}");
    let in_phase = |phase: JobPhase| -> Vec<&str> {
        let mut ids: Vec<&str> = world
            .jobs
            .iter()
            .filter(|(_, job)| job.phase() == phase)
            .map(|(id, _)| id.as_str())
            .collect();
        ids.sort_unstable();
        ids
    };
    // The three short ones finished, the host's failure notwithstanding;
    // the two long ones run past the horizon; and the two that ask for
    // more than their queue has on 64 GPUs wait.
    assert_eq!(in_phase(JobPhase::Done), ["t-10", "t-11", "t-7"]);
    assert_eq!(in_phase(JobPhase::Running), ["t-1", "t-2"]);
    assert_eq!(in_phase(JobPhase::Waiting), ["t-8", "t-9"]);
    assert_eq!(world.metrics.counters.completed, 3);
    assert_eq!(world.metrics.counters.failures["node"], 2);
    let faults = &world.metrics.counters.faults;
    assert_eq!(
        (
            faults["node_down"],
            faults["engine_crash"],
            faults["repair"]
        ),
        (1, 1, 1)
    );
    assert_eq!(world.counters.engine_restarts, 1);
    // The host was down from one minute to fifteen.
    assert_eq!(world.summary().conservation.down_ms, 8 * 840_000);
    assert_sound(&world);

    // A source that cannot be read is said with its field.
    std::fs::write(dir.join("plan.json"), "{").unwrap();
    let broken = Scenario::load(dir.join("sources.yaml")).unwrap_err();
    assert_eq!(broken.path(), Some("faults.plan"));
}

// ---------------------------------------------------------------------
// A finding
// ---------------------------------------------------------------------

/// A gang's tensor-parallel group stays inside one NVLink domain when
/// one of its GPUs fails and a hot spare takes over.
///
/// It does not: the scheduler takes the gang's own spare for the
/// failed GPU wherever the spare is, and the spare of a gang that
/// fills a host is on another host. The core's `resize` module calls
/// a replacement from elsewhere "a stopgap that the next placement of
/// the workload puts right"; the testkit's `tensor_groups_local`
/// calls it a violation of safety. The simulator shows it, and puts
/// nothing right.
#[test]
#[ignore = "finding: a hot spare in another NVLink domain takes over a rank of a tensor group"]
fn a_spare_that_takes_over_keeps_its_tensor_group_in_one_nvlink_domain() {
    let shape = ParallelismShape::new(8, 1, 1, 1, 1).unwrap();
    let workers = RoleSet::new("worker", 1, 8, Some(shape), None).unwrap();
    let lifecycle = LifecyclePolicy::new(
        true,
        DurationMs::from_millis(60_000),
        None,
        None,
        Some(DurationMs::from_millis(900_000)),
    )
    .unwrap();
    let spares = SparePolicy::new(Some((1, 8))).unwrap();
    let job = factory()
        .custom(WorkloadKind::Training, workers, spares, lifecycle)
        .unwrap();
    let id = job.id().clone();
    let mut world = world_of(vec![(0, job)], |_| {});
    drive(&mut world, |world| running(world, &id));
    let allocation = allocation_of(&world, &id).unwrap();
    assert_eq!(allocation.spares().len(), 1);
    inject(&mut world, &down(allocation.ranks()[0].gpu)).unwrap();
    drive(&mut world, |world| running(world, &id));
    let found = InvariantSet::<StateSubject<'_>>::standard().check(&world.state_subject());
    let split: Vec<_> = found
        .iter()
        .filter(|violation| violation.invariant == "tensor_groups_local")
        .collect();
    assert!(split.is_empty(), "{}", report(&found));
}
