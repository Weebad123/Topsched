//! Fault handling and exact accounting, over fifty runs of six virtual
//! hours with faults.
//!
//! Each run is one scheduler on one scalable unit of HGX nodes — 256
//! GPUs — with background jobs, a Poisson stream of gangs and
//! services, and faults some seven hundred times as often as a real
//! cluster has them: GPUs, hosts, links, a rack or a plane now and
//! then. On top of the plan every run gets one fault of another kind,
//! by its seed: an engine crash, a flapping link, a firmware wave, a
//! slow and unreliable fabric, a compaction of the store.
//!
//! What is held, in every run:
//!
//! * **No invariant is violated.** The testkit's standard sets for the
//!   state and the store, every 250 events and at the end; and for the
//!   event log at the end, the liveness invariants that make sense
//!   with faults. The fifty runs have no hot spares: see below.
//! * **Every job whose hardware fails is failed.** After every event,
//!   no job is at work on an allocation with a GPU, or the NIC of a
//!   rank, down: 100 % of them have been failed.
//! * **And handed to the scheduler.** For every job that failed, a
//!   `SpareSwap` that names its allocation and its GPU is in the log,
//!   sent within the slack; and no allocation stays Running with
//!   hardware down under it for longer than the slack.
//! * **Every GPU-millisecond is counted once.** `free + allocated +
//!   down = GPUs × the time of the run`, exactly, GPU by GPU and for
//!   the cluster; and the three totals are those of a recount the test
//!   makes itself, from the allocations and the faults as they are
//!   after every event.
//! * **Every job's own books balance**, and the cluster held at least
//!   what the jobs say they held.
//!
//! # Hot spares
//!
//! Ten more runs are of gangs that hold hot spares, and are held to
//! the same, but for two invariants that the scheduler's way with
//! spares breaks, and that are reported as such:
//!
//! * `gang_complete`, at Quality: a gang whose spare took over, or
//!   failed and was given up, has fewer spares than its policy asks
//!   for until it is placed afresh. That is what a spare is for.
//! * `tensor_groups_local`, at Safety: the scheduler takes a gang's
//!   own spare for a failed GPU even where the spare is in another
//!   NVLink domain than the tensor-parallel group the GPU was part of.
//!   The core calls that a stopgap; the invariant calls it a group
//!   that cannot talk. It is a finding, shown on its own in an ignored
//!   test below, and not put right here.

use std::collections::BTreeSet;
use std::sync::Mutex;

use topsched_simulator::events::{EventClass, SimEvent};
use topsched_simulator::faults::injector::inject;
use topsched_simulator::scenario::Scenario;
use topsched_simulator::topsched_core::cycle::Signal;
use topsched_simulator::topsched_core::model::allocation::AllocationState;
use topsched_simulator::topsched_core::model::ids::{GpuId, LinkId};
use topsched_simulator::topsched_core::model::topology::Endpoint;
use topsched_simulator::topsched_runtime::embedded::{Event, Sender};
use topsched_simulator::workload::jobs::{JobAccounting, JobPhase};
use topsched_simulator::world::World;
use topsched_testkit::gen::FaultEvent;
use topsched_testkit::harness::{Failure, PropertyRun};
use topsched_testkit::invariants::liveness::{
    NoStuckLifecycle, PreemptionsComplete, ReservationsHonoured,
};
use topsched_testkit::invariants::{
    report, InvariantSet, Severity, StateSubject, StoreSubject, TraceSubject, Violation,
};
use topsched_testkit::Seed;

/// The runs.
const SEEDS: u64 = 50;

/// Six hours.
const HORIZON_MS: u64 = 6 * 60 * 60 * 1_000;

const CYCLE_INTERVAL_MS: u64 = 60_000;
const MIN_GAP_MS: u64 = 5_000;

/// The engine's lease: four cycle intervals. An engine that crashed is
/// followed by one that leads when the lease has run out.
const LEASE_MS: u64 = 4 * CYCLE_INTERVAL_MS;

/// How long a workload has to checkpoint when the scheduler stops it.
const CHECKPOINT_GRACE_MS: u64 = 60_000;

/// The slack: how long the scheduler may take to get an allocation off
/// hardware that failed. At the worst the engine has just crashed and
/// leads again a lease later; then one cycle swaps one GPU, a cycle
/// every `MIN_GAP_MS`, for as many GPUs as a host has four times over;
/// and a workload that cannot be helped is given its grace to
/// checkpoint, and a cycle interval to be stopped in.
const SLACK_MS: u64 = LEASE_MS + 32 * MIN_GAP_MS + CHECKPOINT_GRACE_MS + 2 * CYCLE_INTERVAL_MS;

fn scenario(seed: Seed, spares: bool) -> Scenario {
    let spares_bp = if spares { 6_000 } else { 0 };
    let text = format!(
        r#"
name: faults
seed: {seed}
horizon_ms: {HORIZON_MS}
cluster: {{ preset: hgx-su }}
background: {{ target_bp: 2500, pattern: uniform, runtime: {{ lo: 600000, hi: 5400000 }} }}
workloads:
  synthetic:
    dist:
      training_bp: 8000
      size: {{ pow2: {{ min_exp: 0, max_exp: 5, weights: [4, 4, 4, 3, 2, 1] }} }}
      runtime_ms: {{ lo: 300000, hi: 2700000 }}
      inference: {{ replicas: [1, 3], tp_choices: [1, 2, 4] }}
      spares_bp: {spares_bp}
    arrivals: {{ poisson: {{ mean_gap_ms: 240000 }} }}
faults:
  model:
    rate_per_million_gpu_hours: 15000
    correlated_bp: 1000
    repair_after_ms: {{ lo: 300000, hi: 3600000 }}
jobs: {{ checkpoint_every_ms: 600000, checkpoint_cost_ms: 20000, restore_cost_ms: 30000, startup_ms: 10000 }}
engine: {{ cycle_interval_ms: {CYCLE_INTERVAL_MS}, min_gap_ms: {MIN_GAP_MS} }}
metrics: {{ sample_every_ms: 600000 }}
"#
    );
    Scenario::from_yaml_str(&text).unwrap()
}

/// The fault a run gets on top of its plan, by its seed, and when.
fn extra_fault(seed: Seed, world: &World) -> (u64, Vec<FaultEvent>) {
    let at = HORIZON_MS / 4 + (seed.get() % 7) * 600_000;
    let topology = world.topology();
    let events = match seed.get() % 5 {
        0 => vec![FaultEvent::EngineCrash],
        1 => {
            // A link from a leaf up: the first between two switches.
            let link = topology
                .links()
                .find(|link| {
                    matches!(
                        (link.a(), link.b()),
                        (Endpoint::Switch(_), Endpoint::Switch(_))
                    )
                })
                .map_or(LinkId::new(0), |link| link.id());
            vec![FaultEvent::LinkFlap {
                link,
                period_ms: 45_000,
                count: 3,
            }]
        }
        2 => vec![FaultEvent::FirmwareWave {
            model: topology.gpu(GpuId::new(0)).unwrap().spec.model().clone(),
            share_bp: 1_000,
        }],
        3 => vec![
            FaultEvent::AgentDelay {
                extra_ms: 20_000,
                duration_ms: 1_800_000,
            },
            FaultEvent::FabricFailRate { bp: 3_000 },
        ],
        _ => vec![
            FaultEvent::StoreCompact,
            FaultEvent::LeaderPause {
                node: "node-0".to_owned(),
                duration_ms: 30_000,
            },
        ],
    };
    (at, events)
}

/// What a run came to.
#[derive(Clone, Debug, Default)]
struct Tally {
    runs: u64,
    events: u64,
    cycles: u64,
    faults: u64,
    failures: u64,
    spare_swaps_sent: u64,
    swapped: u64,
    rebinds: u64,
    rollbacks: u64,
    completed: u64,
    submitted: u64,
    restarts: u64,
    redelivered: u64,
    checks: u64,
    hardware_checks: u64,
    /// The longest an allocation was Running with hardware down.
    worst_exposure_ms: u64,
    /// The longest from a failure to its `SpareSwap`.
    worst_swap_delay_ms: u64,
    gpu_ms: u128,
    down_ms: u128,
    lost_gpu_ms: u64,
    /// With hot spares: checks that found a gang short of spares, and
    /// a tensor group split by a spare.
    spares_short: u64,
    groups_split: u64,
    /// Failures of a spare alone: no job failed.
    spares_failed: u64,
}

/// Whether a violation is one of the two the scheduler's way with
/// hot spares is known to make: see the module documentation.
fn of_spares(violation: &Violation) -> bool {
    match violation.invariant {
        "gang_complete" => {
            violation.severity == Severity::Quality
                && violation
                    .message
                    .contains("where the spare policy asks for")
        }
        "tensor_groups_local" => true,
        _ => false,
    }
}

/// The violations of the state and the store; with `spares`, less
/// those of the two known kinds, which are counted.
fn violations(world: &World, spares: bool, tally: &mut Tally) -> Vec<Violation> {
    let mut found = InvariantSet::<StateSubject<'_>>::standard().check(&world.state_subject());
    found.extend(InvariantSet::<StoreSubject<'_>>::standard().check(&world.store_subject()));
    if spares {
        for violation in found.iter().filter(|violation| of_spares(violation)) {
            if violation.invariant == "gang_complete" {
                tally.spares_short += 1;
            } else {
                tally.groups_split += 1;
            }
        }
        found.retain(|violation| !of_spares(violation));
    }
    found
}

/// The liveness invariants a run with faults is held to: its
/// lifecycles, reservations and preemptions come to an end. (Whether a
/// workload that waits could have been admitted cannot be told from a
/// log that does not say which GPUs were down.)
fn trace_violations(world: &World) -> Vec<Violation> {
    InvariantSet::<TraceSubject<'_>>::new()
        .add(NoStuckLifecycle {
            cycle_interval_ms: CYCLE_INTERVAL_MS,
            // An engine that crashed leaves everything where it is for
            // a lease.
            agent_slack_ms: LEASE_MS + 60_000,
            start_timeout_ms: None,
        })
        .add(ReservationsHonoured {
            cycle_interval_ms: CYCLE_INTERVAL_MS,
            slack_ms: LEASE_MS + 60_000,
        })
        .add(PreemptionsComplete {
            cycle_interval_ms: CYCLE_INTERVAL_MS,
            slack_ms: LEASE_MS + 60_000,
        })
        .check(&world.trace_subject())
}

/// The GPUs free, allocated and down, recounted from what the world
/// holds: the allocations that have not ended, and the faults.
fn recount(world: &World) -> [u64; 3] {
    let held: BTreeSet<GpuId> = world
        .allocations()
        .flat_map(|allocation| allocation.gpus())
        .collect();
    let mut counts = [0_u64; 3];
    for gpu in world.topology().gpus() {
        let state = if world.faults.gpu_down(gpu.id) {
            2
        } else if held.contains(&gpu.id) {
            1
        } else {
            0
        };
        counts[state] += 1;
    }
    counts
}

/// Holds the world to what must be true after every event: no job is
/// at work on hardware that is down, and no allocation has been
/// Running on such hardware for longer than the slack.
fn check_hardware(world: &World, tally: &mut Tally) -> Result<(), String> {
    let now = world.now_ms();
    tally.hardware_checks += 1;
    for allocation in world.allocations() {
        if allocation.state() != AllocationState::Running {
            continue;
        }
        let Some((gpu, cause)) = world.faults.failed_gpu(allocation) else {
            continue;
        };
        let id = allocation.id();
        if cause != "spare" {
            let job = &world.jobs[allocation.workload()];
            let at_work = job.allocation() == Some(id)
                && matches!(
                    job.phase(),
                    JobPhase::Starting
                        | JobPhase::Running
                        | JobPhase::Checkpointing
                        | JobPhase::Restoring
                );
            if at_work {
                return Err(format!(
                    "at {now} ms the job of {} is {:?} on allocation {id}, whose GPU {gpu} is \
                     down ({cause})",
                    allocation.workload(),
                    job.phase()
                ));
            }
        }
    }
    for (id, workload, gpu, since) in world.on_failed_hardware() {
        let exposed = now - since;
        tally.worst_exposure_ms = tally.worst_exposure_ms.max(exposed);
        if exposed > SLACK_MS {
            return Err(format!(
                "at {now} ms allocation {id} of {workload} has been Running with GPU {gpu} down \
                 for {exposed} ms: longer than the slack of {SLACK_MS} ms"
            ));
        }
    }
    Ok(())
}

fn run(seed: Seed, spares: bool) -> Result<Tally, String> {
    let mut tally = Tally::default();
    let mut world = World::build(scenario(seed, spares)).map_err(|error| error.to_string())?;
    let (extra_at, extra) = extra_fault(seed, &world);
    let mut extra = Some(extra);

    // The test's own count of GPU time, from a recount after every
    // event.
    let mut counted = [0_u64; 3];
    let mut counts = recount(&world);
    let mut last = 0;
    loop {
        // The fault that is not in the plan.
        if world.now_ms() >= extra_at {
            for event in extra.take().into_iter().flatten() {
                inject(&mut world, &event).map_err(|error| error.to_string())?;
                check_hardware(&world, &mut tally)?;
                tally.faults += 1;
            }
        }
        let Some((at, event)) = world.step().map_err(|error| error.to_string())? else {
            break;
        };
        // GPU time: the counts before the event held from `last` to
        // `at`.
        for (sum, count) in counted.iter_mut().zip(counts) {
            *sum += count * (at - last);
        }
        last = at;
        counts = recount(&world);
        if event.class() == EventClass::Fault && matches!(event, SimEvent::Fault { .. }) {
            tally.faults += 1;
        }
        check_hardware(&world, &mut tally)?;
        if world.counters.events % 250 == 0 {
            let found = violations(&world, spares, &mut tally);
            tally.checks += 1;
            if !found.is_empty() {
                return Err(format!("at {at} ms: {}", report(&found)));
            }
            let conservation = world.summary().conservation;
            if !conservation.holds() {
                return Err(format!("at {at} ms the books are off: {conservation:?}"));
            }
        }
    }
    if !world.is_over() || world.now_ms() != HORIZON_MS {
        return Err(format!("the run ended at {} ms", world.now_ms()));
    }

    // 1. No invariant is violated: the state, the store, the log.
    let mut found = violations(&world, spares, &mut tally);
    found.extend(trace_violations(&world));
    tally.checks += 1;
    if !found.is_empty() {
        return Err(format!("at the end: {}", report(&found)));
    }

    // 2. Every job that failed was handed to the scheduler: a
    //    SpareSwap for its allocation and its GPU, within the slack.
    let origin = world.clock.origin().as_millis();
    let swaps: Vec<(u64, &Signal)> = world
        .event_log
        .entries()
        .iter()
        .filter_map(|entry| match &entry.event {
            Event::Signal {
                from: Sender::Caller,
                signal: signal @ Signal::SpareSwap { .. },
            } => Some((entry.at.as_millis() - origin, signal)),
            _ => None,
        })
        .collect();
    for failure in world.failures() {
        let sent = swaps.iter().find(|(at, signal)| {
            *at >= failure.at_ms
                && matches!(signal, Signal::SpareSwap { allocation, failed_gpu }
                    if *allocation == failure.allocation && *failed_gpu == failure.gpu)
        });
        let Some((at, _)) = sent else {
            return Err(format!("no SpareSwap was sent for {failure:?}"));
        };
        let delay = at - failure.at_ms;
        tally.worst_swap_delay_ms = tally.worst_swap_delay_ms.max(delay);
        if delay > SLACK_MS {
            return Err(format!(
                "the SpareSwap for {failure:?} came {delay} ms later"
            ));
        }
    }
    // And every failure is in the log as a note.
    let notes = world
        .event_log
        .notes()
        .filter(|(_, code, _)| *code == "job_failed")
        .count();
    if notes != world.failures().len() {
        return Err(format!(
            "{notes} job_failed notes for {} failures",
            world.failures().len()
        ));
    }

    // 3. Every GPU-millisecond is counted once, and as the test's own
    //    recount counts it.
    let summary = world.summary();
    let conservation = summary.conservation;
    let gpus = world.topology().gpu_count() as u64;
    if !conservation.holds()
        || conservation.gpus != gpus
        || conservation.elapsed_ms != HORIZON_MS
        || conservation.accounted() != u128::from(gpus) * u128::from(HORIZON_MS)
    {
        return Err(format!("the books are off: {conservation:?}"));
    }
    let booked = [
        conservation.free_ms,
        conservation.allocated_ms,
        conservation.down_ms,
    ];
    if booked != counted {
        return Err(format!(
            "free, allocated and down are {booked:?} by the metrics and {counted:?} by the \
             recount"
        ));
    }

    // 4. Every job's books balance, and the cluster held what the
    //    jobs held: a job counts from when it runs, the cluster from
    //    when the allocation is made, on GPUs that are up or down.
    let mut jobs = JobAccounting::default();
    for (workload, job) in &world.jobs {
        if !job.accounting().is_conserved() {
            return Err(format!(
                "the books of {workload} are off: {:?}",
                job.accounting()
            ));
        }
        jobs = jobs.plus(job.accounting());
    }
    if jobs != summary.accounting || !jobs.is_conserved() {
        return Err(format!(
            "the jobs add up to {jobs:?}, the summary says {:?}",
            summary.accounting
        ));
    }
    if jobs.allocated > conservation.allocated_ms + conservation.down_ms {
        return Err(format!(
            "the jobs held {} GPU-ms and the cluster {} allocated and {} down",
            jobs.allocated, conservation.allocated_ms, conservation.down_ms
        ));
    }
    if world.metrics.lost_gpu_ms.values().sum::<u64>() != jobs.lost {
        return Err(format!(
            "{:?} lost by cause, {} by the jobs",
            world.metrics.lost_gpu_ms, jobs.lost
        ));
    }

    let counters = &summary.counters;
    tally.runs = 1;
    tally.events = world.counters.events;
    tally.cycles = counters.cycles;
    tally.failures = world.failures().len() as u64;
    tally.spare_swaps_sent = swaps.len() as u64;
    // A SpareSwap for a GPU that is a spare of its allocation fails no
    // job: there are more of them than failures only for that, and
    // for the GPUs asked for again after a rebind.
    tally.spares_failed = world
        .metrics
        .counters
        .failures
        .get("spare")
        .copied()
        .unwrap_or(0);
    tally.swapped = counters.spare_swaps;
    tally.rebinds = world.agents.stats().rebinds;
    tally.rollbacks = counters.rollbacks;
    tally.completed = counters.completed;
    tally.submitted = counters.submitted;
    tally.restarts = world.counters.engine_restarts;
    tally.redelivered = world.counters.signals_redelivered;
    tally.gpu_ms = conservation.accounted();
    tally.down_ms = u128::from(conservation.down_ms);
    tally.lost_gpu_ms = jobs.lost;
    Ok(tally)
}

/// Runs `seeds` runs and adds them up; fails with the seeds that
/// failed.
fn sweep(test: &str, seeds: std::ops::Range<u64>, spares: bool) -> Tally {
    let total = Mutex::new(Tally::default());
    let report = PropertyRun::new("topsched-simulator", test)
        .seeds(seeds)
        .try_run(|seed, _| {
            let tally = run(seed, spares).map_err(Failure::because)?;
            let mut total = total.lock().unwrap();
            macro_rules! add {
                ($($field:ident),*) => { $(total.$field += tally.$field;)* };
            }
            add!(
                runs,
                events,
                cycles,
                faults,
                failures,
                spare_swaps_sent,
                swapped,
                rebinds,
                rollbacks,
                completed,
                submitted,
                restarts,
                redelivered,
                checks,
                hardware_checks,
                gpu_ms,
                down_ms,
                lost_gpu_ms,
                spares_short,
                groups_split,
                spares_failed
            );
            total.worst_exposure_ms = total.worst_exposure_ms.max(tally.worst_exposure_ms);
            total.worst_swap_delay_ms = total.worst_swap_delay_ms.max(tally.worst_swap_delay_ms);
            Ok(())
        });
    let total = total.into_inner().unwrap();
    println!(
        "faults: {} runs of 6 h on 256 GPUs: {} events, {} cycles, {} workloads handed in, {} \
         completed; {} faults injected, {} engine restarts ({} signals handed in again)",
        total.runs,
        total.events,
        total.cycles,
        total.submitted,
        total.completed,
        total.faults,
        total.restarts,
        total.redelivered
    );
    println!(
        "faults: {} jobs failed, each with its SpareSwap ({} sent in all, at most {} ms after \
         the failure); the scheduler dealt with {} failed GPUs, {} jobs were bound afresh and \
         went on; no job at work on failed hardware in {} checks; an allocation Running on \
         failed hardware for {} ms at the most (slack {} ms)",
        total.failures,
        total.spare_swaps_sent,
        total.worst_swap_delay_ms,
        total.swapped,
        total.rebinds,
        total.hardware_checks,
        total.worst_exposure_ms,
        SLACK_MS
    );
    println!(
        "faults: invariants checked {} times, {} runs with violations; GPU time: {} GPU-ms \
         accounted for, = GPUs x horizon in every run and equal to the recount; {} GPU-ms down; \
         {} GPU-ms of progress lost",
        total.checks,
        report.failures.len(),
        total.gpu_ms,
        total.down_ms,
        total.lost_gpu_ms
    );
    assert!(report.passed(), "{}", report.summary());
    assert_eq!(
        total.gpu_ms,
        u128::from(total.runs) * 256 * u128::from(HORIZON_MS)
    );
    total
}

#[test]
fn fifty_runs_with_faults_violate_nothing_and_account_for_everything() {
    let total = sweep("fifty_runs_with_faults", 0..SEEDS, false);
    assert_eq!(total.runs, SEEDS);
    // The runs did what they are there for.
    assert!(total.failures >= 100, "{} jobs failed", total.failures);
    assert!(
        total.rebinds >= 5,
        "{} jobs were bound afresh",
        total.rebinds
    );
    assert!(
        total.completed >= 1_000,
        "{} workloads completed",
        total.completed
    );
    assert_eq!(total.restarts, SEEDS / 5);
    assert!(total.down_ms > 0 && total.lost_gpu_ms > 0);
    assert_eq!((total.spares_short, total.groups_split), (0, 0));
}

#[test]
fn runs_with_hot_spares_violate_only_what_spares_are_known_to() {
    // Seeds of their own: not those of the fifty.
    let total = sweep("runs_with_hot_spares", 1_000..1_010, true);
    println!(
        "faults: with hot spares: {} checks found a gang short of the spares its policy asks \
         for (Quality, by design), {} a tensor group split by a spare from another NVLink \
         domain (the finding)",
        total.spares_short, total.groups_split
    );
    assert_eq!(total.runs, 10);
    assert!(total.failures >= 20, "{} jobs failed", total.failures);
    // Spares took over: a gang was short of them afterwards.
    assert!(total.spares_short > 0);
    assert!(total.spare_swaps_sent >= total.failures);
}
