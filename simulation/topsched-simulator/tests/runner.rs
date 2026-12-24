//! The runner: its loop, who watches it, when it stops, what it
//! checks, the cycles it passes over, and the reports of its runs.
//!
//! The test of the cycles that are passed over is the one the runner's
//! documentation points to: runs that step the engine at every cycle
//! interval and runs that pass over the cycles with nothing to decide
//! are held against each other event by event.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use topsched_simulator::events::{EventClass, SimEvent};
use topsched_simulator::metrics::Sample;
use topsched_simulator::replay::{ReplayFile, Replayer};
use topsched_simulator::report::SimReport;
use topsched_simulator::runner::{Observer, Reached, Runner, SimResult, StepLimit, StopReason};
use topsched_simulator::scenario::Scenario;
use topsched_simulator::topsched_core::cycle::{DecisionKind, DecisionRecord};
use topsched_simulator::topsched_core::model::allocation::AllocationState;
use topsched_simulator::topsched_core::model::ids::{GpuId, WorkloadId};
use topsched_simulator::topsched_runtime::embedded::EventLog;
use topsched_simulator::topsched_runtime::engine::StepReport;
use topsched_simulator::world::World;
use topsched_simulator::{Seed, SimError};
use topsched_testkit::invariants::{InvariantSet, Severity, StateSubject, StoreSubject, Violation};

const HOUR_MS: u64 = 60 * 60 * 1_000;

/// A scalable unit of 256 GPUs for `hours` hours: gangs and services
/// about every `gap_s` seconds, background jobs, faults — a crash of
/// the engine among them, by the plan the seed draws — and whatever
/// `extra` adds, at the top level of the scenario.
fn scenario(seed: u64, hours: u64, gap_s: u64, extra: &str) -> Scenario {
    let text = format!(
        r#"
name: runner
description: "A scalable unit, | and its day."
seed: {seed}
horizon_ms: {horizon}
cluster: {{ preset: hgx-su }}
background: {{ target_bp: 2000, pattern: uniform, runtime: {{ lo: 600000, hi: 5400000 }} }}
workloads:
  synthetic:
    dist:
      training_bp: 8000
      size: {{ pow2: {{ min_exp: 0, max_exp: 5, weights: [4, 4, 4, 3, 2, 1] }} }}
      runtime_ms: {{ lo: 300000, hi: 2700000 }}
      inference: {{ replicas: [1, 3], tp_choices: [1, 2, 4] }}
      spares_bp: 0
    arrivals: {{ poisson: {{ mean_gap_ms: {gap} }} }}
faults:
  model:
    rate_per_million_gpu_hours: 8000
    correlated_bp: 1000
    repair_after_ms: {{ lo: 300000, hi: 3600000 }}
jobs: {{ checkpoint_every_ms: 600000, checkpoint_cost_ms: 20000, restore_cost_ms: 30000, startup_ms: 10000 }}
engine: {{ cycle_interval_ms: 10000, min_gap_ms: 2000 }}
metrics: {{ sample_every_ms: 300000 }}
{extra}
"#,
        horizon = hours * HOUR_MS,
        gap = gap_s * 1_000,
    );
    Scenario::from_yaml_str(&text).unwrap()
}

// ---------------------------------------------------------------------
// Watching
// ---------------------------------------------------------------------

/// What an observer saw.
#[derive(Debug, Default)]
struct Seen {
    events: Vec<(u64, EventClass)>,
    steps: u64,
    cycles: u64,
    decisions: Vec<(DecisionKind, Option<WorkloadId>)>,
    samples: Vec<Sample>,
    violations: Vec<Violation>,
    /// What was called, in order: e, s, d, m (a sample), v.
    calls: String,
}

struct Watcher(Arc<Mutex<Seen>>);

impl Observer for Watcher {
    fn on_event(&mut self, time_ms: u64, event: &SimEvent) {
        let mut seen = self.0.lock().unwrap();
        seen.events.push((time_ms, event.class()));
        seen.calls.push('e');
    }

    fn on_step(&mut self, _time_ms: u64, report: &StepReport) {
        let mut seen = self.0.lock().unwrap();
        seen.steps += 1;
        seen.cycles += u64::from(report.ran_cycle);
        seen.calls.push('s');
    }

    fn on_decision(&mut self, record: &DecisionRecord) {
        let mut seen = self.0.lock().unwrap();
        seen.decisions.push((record.kind, record.workload.clone()));
        seen.calls.push('d');
    }

    fn on_sample(&mut self, time_ms: u64, sample: &Sample) {
        let mut seen = self.0.lock().unwrap();
        assert_eq!(time_ms, sample.at_ms);
        seen.samples.push(sample.clone());
        seen.calls.push('m');
    }

    fn on_violation(&mut self, violation: &Violation) {
        let mut seen = self.0.lock().unwrap();
        seen.violations.push(violation.clone());
        seen.calls.push('v');
    }
}

/// An observer that writes nothing: every method has a default.
struct Idle;
impl Observer for Idle {}

#[test]
fn a_run_is_carried_out_in_order_and_its_watchers_see_all_of_it() {
    let scenario = scenario(11, 2, 120, "");
    let seen = Arc::new(Mutex::new(Seen::default()));
    let again = Arc::new(Mutex::new(Seen::default()));
    let result = Runner::new(scenario.clone())
        .unwrap()
        .observer(Box::new(Watcher(seen.clone())))
        .observer(Box::new(Idle))
        .observer(Box::new(Watcher(again.clone())))
        .run()
        .unwrap();
    let seen = seen.lock().unwrap();

    // Every event, in the order of time, and within a millisecond in
    // the order of the classes — but for what an event of the
    // millisecond schedules into it: the engine is woken again by what
    // its own step led to.
    assert_eq!(seen.events.len() as u64, result.event_count);
    assert!(result.event_count > 500, "{}", result.event_count);
    assert!(seen.events.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    let mut at_once: BTreeMap<u64, Vec<EventClass>> = BTreeMap::new();
    for (at, class) in &seen.events {
        at_once.entry(*at).or_default().push(*class);
    }
    for (at, classes) in &at_once {
        let before_the_engine: Vec<EventClass> = classes
            .iter()
            .copied()
            .take_while(|class| *class != EventClass::EngineWake)
            .collect();
        assert!(
            before_the_engine.windows(2).all(|pair| pair[0] <= pair[1]),
            "at {at} ms: {classes:?}"
        );
    }
    // It ends with the end, at the horizon.
    assert_eq!(seen.events.last(), Some(&(2 * HOUR_MS, EventClass::End)));
    assert_eq!(result.stop, StopReason::Horizon);
    assert_eq!(result.end_ms, 2 * HOUR_MS);
    assert_eq!(result.summary.elapsed_ms, 2 * HOUR_MS);

    // Every step of the engine, and every cycle.
    assert_eq!(seen.steps, result.steps);
    assert_eq!(seen.cycles, result.summary.counters.cycles);
    assert!(seen.cycles > 100);
    // Every decision that is in the log, in its order.
    let logged: Vec<(DecisionKind, Option<WorkloadId>)> = result
        .event_log
        .decisions()
        .map(|record| (record.kind, record.workload.clone()))
        .collect();
    assert_eq!(seen.decisions, logged);
    assert!(logged.iter().any(|(kind, _)| *kind == DecisionKind::Placed));
    // Every sample: one at the start and one every five minutes.
    assert_eq!(seen.samples, result.series);
    assert_eq!(result.series.len(), 25);
    assert!(result
        .series
        .iter()
        .enumerate()
        .all(|(index, sample)| sample.at_ms == index as u64 * 300_000));
    // An event is told before what it led to: steps follow an event,
    // decisions a step.
    assert!(seen.calls.starts_with('e'));
    assert!(!seen.calls.contains("ed") && !seen.calls.contains("md"));
    // And no violation, on a run that has none.
    assert_eq!(result.violations, Vec::new());
    assert!(seen.violations.is_empty());

    // The second watcher saw the same, and watching changes nothing.
    let again = again.lock().unwrap();
    assert_eq!(again.calls, seen.calls);
    let unwatched = Runner::new(scenario).unwrap().run().unwrap();
    assert_eq!(strip(&unwatched), strip(&result));
}

/// A result without what the clock on the wall says.
fn strip(result: &SimResult) -> SimResult {
    let mut result = result.clone();
    result.perf = Default::default();
    result
}

// ---------------------------------------------------------------------
// Stopping
// ---------------------------------------------------------------------

#[test]
fn a_run_stops_at_the_first_of_its_conditions() {
    // At the horizon: the end is the last event.
    let whole = Runner::new(scenario(3, 1, 120, "")).unwrap().run().unwrap();
    assert_eq!((whole.stop, whole.end_ms), (StopReason::Horizon, HOUR_MS));
    assert!(whole.summary.conservation.holds());

    // After so many events: stopped where it is, with every count
    // brought up to that moment and no further.
    let capped = Runner::new(scenario(3, 1, 120, "stop: { max_events: 400 }"))
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(capped.stop, StopReason::MaxEvents);
    assert_eq!(capped.event_count, 400);
    assert!(capped.end_ms < HOUR_MS && capped.end_ms > 0);
    assert_eq!(capped.summary.elapsed_ms, capped.end_ms);
    assert!(capped.summary.conservation.holds());
    assert_eq!(
        capped.summary.conservation.expected(),
        256 * u128::from(capped.end_ms)
    );
    // The same events as the whole run began with.
    assert_eq!(
        capped.event_log.entries(),
        &whole.event_log.entries()[..capped.event_log.len()]
    );

    // When every workload is over: twelve gangs on a quiet cluster, a
    // horizon that is no end.
    let text = r#"
name: all-done
seed: 5
horizon_ms: 600000
cluster: { preset: hgx-su }
workloads:
  synthetic:
    dist:
      training_bp: 10000
      size: { pow2: { min_exp: 0, max_exp: 3, weights: [1, 1, 1, 1] } }
      runtime_ms: { lo: 60000, hi: 900000 }
      spares_bp: 0
    arrivals: { poisson: { mean_gap_ms: 20000 } }
    count: 12
jobs: { startup_ms: 5000 }
stop: { at_horizon: false, when_all_done: true }
"#;
    let done = Runner::new(Scenario::from_yaml_str(text).unwrap())
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(done.stop, StopReason::AllDone);
    let counters = &done.summary.counters;
    assert_eq!((counters.submitted, counters.completed), (12, 12));
    assert_eq!(done.outcomes.len(), 12);
    assert!(done.outcomes.iter().all(|outcome| outcome.completed));
    // It stopped when the last was over, and that is after its horizon.
    let last = done.outcomes.iter().map(|o| o.finished_ms).max().unwrap();
    assert!(done.end_ms >= last && done.end_ms <= last + 60_000);
    assert!(done.end_ms > 600_000, "{}", done.end_ms);
    assert!(done.summary.conservation.holds());
    assert_eq!(done.violations, Vec::new());

    // By hand: a run that is stepped and then finished where it is.
    let mut runner = Runner::new(scenario(3, 1, 120, "")).unwrap();
    for _ in 0..250 {
        assert!(runner.advance().unwrap().is_some());
    }
    assert_eq!((runner.events(), runner.stopped()), (250, None));
    let now = runner.world().now_ms();
    let cut = runner.finish().unwrap();
    assert_eq!((cut.stop, cut.event_count), (StopReason::Interrupted, 250));
    assert_eq!(cut.end_ms, now);
    assert!(cut.summary.conservation.holds());
    // A run that has stopped stays stopped.
    let mut runner = Runner::new(scenario(3, 1, 120, "stop: { max_events: 10 }")).unwrap();
    while runner.advance().unwrap().is_some() {}
    assert_eq!(runner.stopped(), Some(StopReason::MaxEvents));
    assert_eq!(runner.advance().unwrap(), None);
    assert_eq!(runner.events(), 10);
}

// ---------------------------------------------------------------------
// Invariants
// ---------------------------------------------------------------------

#[test]
fn invariants_are_checked_when_their_turn_comes() {
    let run = |extra: &str| {
        Runner::new(scenario(21, 1, 120, extra))
            .unwrap()
            .run()
            .unwrap()
    };
    // Every 100 events the state, every 250 the store, and the log at
    // the end.
    let result = run("invariants: { state_every_events: 100, store_every_events: 250 }");
    let events = result.event_count;
    assert_eq!(
        result.summary.counters.invariant_checks,
        events / 100 + events / 250 + 1
    );
    assert_eq!(result.violations, Vec::new());
    // Never, and not at the end either.
    let result =
        run("invariants: { state_every_events: 0, store_every_events: 0, liveness_at_end: false }");
    assert_eq!(result.summary.counters.invariant_checks, 0);
    // The checks are no part of what happens.
    let checked = run("invariants: { state_every_events: 1, store_every_events: 7 }");
    assert_eq!(checked.event_log, result.event_log);
    assert_eq!(checked.series, result.series);
    assert_eq!(checked.violations, Vec::new());
    assert_eq!(
        checked.summary.counters.invariant_checks,
        checked.event_count + checked.event_count / 7 + 1
    );
}

/// A run that breaks an invariant: gangs with hot spares on a cluster
/// whose GPUs fail. The scheduler takes a gang's own spare for a
/// failed GPU even where the spare is in another NVLink domain than
/// the tensor-parallel group the GPU was part of, which the testkit's
/// `tensor_groups_local` calls a group that cannot talk: the finding
/// `tests/world_faults.rs` tells of.
fn with_spares(seed: u64, extra: &str) -> Scenario {
    let text = format!(
        r#"
name: spares
seed: {seed}
horizon_ms: {horizon}
cluster: {{ preset: hgx-su }}
workloads:
  synthetic:
    dist:
      training_bp: 10000
      size: {{ pow2: {{ min_exp: 4, max_exp: 6, weights: [2, 2, 1] }} }}
      runtime_ms: {{ lo: 1800000, hi: 7200000 }}
      spares_bp: 10000
    arrivals: {{ poisson: {{ mean_gap_ms: 300000 }} }}
faults:
  model:
    rate_per_million_gpu_hours: 40000
    correlated_bp: 0
    repair_after_ms: {{ lo: 300000, hi: 3600000 }}
engine: {{ cycle_interval_ms: 30000, min_gap_ms: 5000 }}
invariants: {{ state_every_events: 20, store_every_events: 200 }}
{extra}
"#,
        horizon = 4 * HOUR_MS,
    );
    Scenario::from_yaml_str(&text).unwrap()
}

/// A seed whose run with spares breaks an invariant, and that run.
fn a_run_that_breaks_an_invariant() -> (u64, SimResult) {
    (2_000..2_020)
        .map(|seed| {
            let result = Runner::new(with_spares(seed, "")).unwrap().run().unwrap();
            (seed, result)
        })
        .find(|(_, result)| {
            result
                .violations
                .iter()
                .any(|violation| violation.severity == Severity::Safety)
        })
        .expect("of twenty runs with spares and faults, one splits a tensor group")
}

#[test]
fn a_violation_is_reported_once_and_stops_a_run_that_fails_fast() {
    let (seed, result) = a_run_that_breaks_an_invariant();
    // It ran to its end, and says what it found: each thing once,
    // where it was first seen.
    assert_eq!(result.stop, StopReason::Horizon);
    let first = result.violations[0].clone();
    let at = first.at.expect("a violation says where it was found");
    assert_eq!(at.step % 20, 0, "found at a check: {at:?}");
    assert!(at.step > 0 && at.step <= result.event_count);
    assert!(at.revision.is_some());
    let keys: BTreeSet<(&str, &[String], &str)> = result
        .violations
        .iter()
        .map(|v| (v.invariant, v.entities.as_slice(), v.message.as_str()))
        .collect();
    assert_eq!(keys.len(), result.violations.len(), "each thing once");
    let checked: Vec<u64> = result
        .violations
        .iter()
        .filter(|violation| violation.severity != Severity::Liveness)
        .filter_map(|violation| Some(violation.at?.step))
        .collect();
    assert!(
        checked.windows(2).all(|pair| pair[0] <= pair[1]),
        "{checked:?}"
    );
    // As an error, it is all of them.
    let all = result.violations.clone();
    assert_eq!(
        result.into_result().unwrap_err(),
        SimError::InvariantViolated(all)
    );

    // Failing fast, the run stops at the check that found the first,
    // and its watchers are told.
    let seen = Arc::new(Mutex::new(Seen::default()));
    let fast = Runner::new(with_spares(seed, "").tap(|s| s.invariants.fail_fast = true))
        .unwrap()
        .observer(Box::new(Watcher(seen.clone())))
        .run()
        .unwrap();
    assert_eq!(fast.stop, StopReason::Violation);
    assert_eq!(fast.event_count, at.step);
    assert_eq!(fast.end_ms, at.time_ms);
    assert!(fast.end_ms < 4 * HOUR_MS);
    assert_eq!(fast.violations.first(), Some(&first));
    assert_eq!(seen.lock().unwrap().violations, fast.violations);
    assert!(seen.lock().unwrap().calls.ends_with('v'));
    assert!(fast.summary.conservation.holds());

    // And the replay of the run stops where the violation was found,
    // with a world in which it is found again.
    let scenario = with_spares(seed, "");
    let whole = Runner::new(scenario.clone()).unwrap().run().unwrap();
    let file = ReplayFile::new(&scenario, &whole).unwrap();
    let world: World = Replayer::reproduce_violation(&file, &first).unwrap();
    assert_eq!(world.now_ms(), at.time_ms);
    assert_eq!(world.counters.events, at.step);
    assert!(!world.is_over());
    let mut found = InvariantSet::<StateSubject<'_>>::standard().check(&world.state_subject());
    found.extend(InvariantSet::<StoreSubject<'_>>::standard().check(&world.store_subject()));
    assert!(
        found.iter().any(|again| {
            again.invariant == first.invariant
                && again.entities == first.entities
                && again.message == first.message
        }),
        "{first} is not among {found:?}"
    );
    // A violation that does not say where it was found cannot be gone
    // back to.
    let nowhere = Violation::new("made_up", Severity::Safety, "nothing");
    let error = Replayer::reproduce_violation(&file, &nowhere).unwrap_err();
    assert!(error.to_string().contains("does not say where"), "{error}");
}

/// `.tap(|x| ...)`: a value, changed in passing.
trait Tap: Sized {
    fn tap(mut self, change: impl FnOnce(&mut Self)) -> Self {
        change(&mut self);
        self
    }
}
impl Tap for Scenario {}

// ---------------------------------------------------------------------
// Cycles that are passed over
// ---------------------------------------------------------------------

/// The cluster as a world holds it, without what counts cycles: every
/// allocation that has not ended, by its workload, with its state and
/// its GPUs.
fn picture(world: &World) -> BTreeMap<WorkloadId, (AllocationState, Vec<GpuId>)> {
    world
        .allocations()
        .map(|allocation| {
            (
                allocation.workload().clone(),
                (allocation.state(), allocation.gpus()),
            )
        })
        .collect()
}

/// An event with its time, as text, with the number of the cycle taken
/// out of every allocation's ID: `w-7-c52` and `w-7-c2` are both
/// `w-7-c#`. An allocation is named after its workload and the cycle
/// that placed it, and the cycles are what the two runs count
/// differently.
fn without_cycle_numbers(event: &(u64, SimEvent)) -> String {
    let text = format!("{event:?}");
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(at) = rest.find("-c") {
        let (head, tail) = rest.split_at(at + 2);
        out.push_str(head);
        let digits = tail.chars().take_while(char::is_ascii_digit).count();
        if digits > 0 && tail[digits..].starts_with('"') {
            out.push('#');
            rest = &tail[digits..];
        } else {
            rest = tail;
        }
    }
    out.push_str(rest);
    out
}

/// The jobs of a world, without the IDs of their allocations: how far
/// each is, at what speed, and what it has done with its GPUs.
fn jobs(world: &World) -> Vec<String> {
    world
        .jobs
        .values()
        .map(|job| {
            format!(
                "{} {:?} gen {} held {} speed {} progress {} saved {} gpus {} {:?}",
                job.workload(),
                job.phase(),
                job.generation(),
                job.allocation().is_some(),
                job.speed_bp(),
                job.progress_ms(),
                job.last_checkpoint_ms(),
                job.gpus(),
                job.accounting(),
            )
        })
        .collect()
}

/// What a run decided, without what counts cycles: every decision's
/// time, kind, workload and reasons, in order.
fn decisions(log: &EventLog) -> Vec<String> {
    log.entries()
        .iter()
        .filter_map(|entry| match &entry.event {
            topsched_simulator::topsched_runtime::embedded::Event::Decision(record) => {
                Some(format!(
                    "{} {:?} {:?} {:?} {:?}",
                    entry.at.as_millis(),
                    record.kind,
                    record.workload,
                    record.score,
                    record
                        .top_reasons
                        .iter()
                        .map(|reason| reason.code)
                        .collect::<Vec<_>>(),
                ))
            }
            _ => None,
        })
        .collect()
}

/// Runs `scenario` twice, the engine stepped at every interval and
/// with the cycles that have nothing to decide passed over, and holds
/// the two against each other after every event. Returns the cycles
/// run by the one and by the other, and those passed over.
fn hold_lazy_against_eager(scenario: &Scenario) -> (u64, u64, u64) {
    let mut eager = Runner::new(scenario.clone()).unwrap().step_every_interval();
    let mut lazy = Runner::new(scenario.clone()).unwrap();
    assert!(!eager.world().is_lazy());
    assert!(lazy.world().is_lazy());
    loop {
        let (a, b) = (eager.advance().unwrap(), lazy.advance().unwrap());
        // The same event at the same time: the engine wakes when it
        // would have, whether or not its cycle is run.
        assert_eq!(
            a.as_ref().map(without_cycle_numbers),
            b.as_ref().map(without_cycle_numbers),
            "after {} events",
            eager.events()
        );
        if a.is_none() {
            break;
        }
        // The same workloads on the same GPUs in the same states, and
        // the same jobs as far along.
        let (one, other) = (eager.world(), lazy.world());
        assert_eq!(
            picture(one),
            picture(other),
            "after {} events",
            eager.events()
        );
        assert_eq!(jobs(one), jobs(other), "after {} events", eager.events());
    }
    let (eager, lazy) = (eager.finish().unwrap(), lazy.finish().unwrap());

    // The same came of it: every sample, the outcome of every
    // workload, every decision, every violation.
    assert_eq!(eager.series, lazy.series);
    assert_eq!(eager.outcomes, lazy.outcomes);
    assert_eq!(decisions(&eager.event_log), decisions(&lazy.event_log));
    assert_eq!(eager.violations, lazy.violations);
    assert_eq!((eager.stop, eager.end_ms), (lazy.stop, lazy.end_ms));
    assert_eq!(eager.event_count, lazy.event_count);
    // And the same summary, but for the count of the cycles.
    let cycles = (
        eager.summary.counters.cycles,
        lazy.summary.counters.cycles,
        lazy.cycles_passed_over,
    );
    let mut eager_summary = eager.summary.clone();
    eager_summary.counters.cycles = 0;
    let mut lazy_summary = lazy.summary.clone();
    lazy_summary.counters.cycles = 0;
    assert_eq!(eager_summary, lazy_summary);
    assert!(lazy_summary.conservation.holds());
    // What differs is what counts cycles: every cycle the one ran, the
    // other ran or passed over.
    assert_eq!(eager.cycles_passed_over, 0);
    assert_eq!(cycles.0, cycles.1 + cycles.2);
    assert!(lazy.steps <= eager.steps);
    cycles
}

#[test]
fn passing_over_the_cycles_with_nothing_to_decide_changes_no_result() {
    let mut total = (0, 0, 0);
    // Eight stretches of four hours in which little happens — a
    // workload every ten minutes, faults — and two hours in which much
    // does.
    for seed in 0..10_u64 {
        let scenario = if seed < 8 {
            scenario(700 + seed, 4, 600, "")
        } else {
            scenario(700 + seed, 1, 45, "")
        };
        let cycles = hold_lazy_against_eager(&scenario);
        if seed < 8 {
            // On a quiet day, most cycles are passed over.
            assert!(
                cycles.2 > cycles.1,
                "seed {seed}: {} cycles run and {} passed over",
                cycles.1,
                cycles.2
            );
        }
        total = (total.0 + cycles.0, total.1 + cycles.1, total.2 + cycles.2);
    }
    println!(
        "cycles: {} stepping at every interval; {} run and {} passed over ({} %) otherwise",
        total.0,
        total.1,
        total.2,
        total.2 * 100 / total.0.max(1)
    );
    assert!(total.2 > 5_000, "{total:?}");

    // A day with a fault of the engine in a plan of its own: the
    // engine that follows one that crashed leads when the lease of the
    // first has run out, which is kept alive by steps whose cycle is
    // passed over as by any.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("runner-crash");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("plan.yaml"),
        "arrivals: []\nevents:\n  - [1800000, { kind: engine-crash }]\n  - [1801000, { kind: engine-crash }]\n  - [5400000, { kind: engine-crash }]\n",
    )
    .unwrap();
    let mut crashing = scenario(31, 2, 900, "");
    let text = serde_json::to_string(&crashing).unwrap();
    std::fs::write(dir.join("scenario.json"), text).unwrap();
    crashing = Scenario::load(dir.join("scenario.json")).unwrap();
    crashing.faults = topsched_simulator::scenario::FaultSource::Plan("plan.yaml".into());
    let cycles = hold_lazy_against_eager(&crashing);
    assert!(cycles.2 > 0);

    // Under a policy that draws the order of equal workloads from the
    // number of the cycle, nothing is passed over, whatever is asked.
    let shuffled = scenario(700, 1, 600, "policy_overrides: { tie_shuffle: true }");
    let runner = Runner::new(shuffled).unwrap();
    assert!(!runner.world().is_lazy());
    let result = runner.run().unwrap();
    assert_eq!(result.cycles_passed_over, 0);
}

// ---------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------

/// Every number in `value`, with the path to it.
fn numbers(value: &Value, path: &str, out: &mut Vec<(String, serde_json::Number)>) {
    match value {
        Value::Number(number) => out.push((path.to_owned(), number.clone())),
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                numbers(item, &format!("{path}[{index}]"), out);
            }
        }
        Value::Object(fields) => {
            for (key, item) in fields {
                numbers(item, &format!("{path}.{key}"), out);
            }
        }
        _ => {}
    }
}

#[test]
fn a_report_is_written_three_ways_and_in_integers() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("runner-report");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut scenario = scenario(77, 2, 60, "");
    std::fs::write(
        dir.join("day.json"),
        serde_json::to_string(&scenario).unwrap(),
    )
    .unwrap();
    scenario = Scenario::load(dir.join("day.json")).unwrap();
    let result = Runner::new(scenario.clone()).unwrap().run().unwrap();
    let report = SimReport::from(&result, &scenario);

    // -- JSON: canonical, two sections, integers only -----------------
    let json = report.to_json();
    assert!(json.ends_with('\n') && json.trim_end().lines().count() == 1);
    let value: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        value.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["deterministic", "perf"]
    );
    // Canonical: written again from what was read, it is the same.
    assert_eq!(
        topsched_testkit::invariants::canonical_json(&value),
        json.trim_end()
    );
    let mut found = Vec::new();
    numbers(&value, "", &mut found);
    assert!(found.len() > 500);
    for (path, number) in &found {
        assert!(number.is_u64() || number.is_i64(), "{path} is {number}");
    }
    let deterministic = &value["deterministic"];
    assert_eq!(deterministic["scenario"]["name"], "runner");
    assert_eq!(
        deterministic["scenario"]["fingerprint"],
        format!("{:#018x}", scenario.fingerprint())
    );
    assert_eq!(deterministic["seed"], "0x000000000000004d");
    assert_eq!(deterministic["stop"], "horizon");
    assert_eq!(deterministic["event_count"], result.event_count);
    assert_eq!(
        deterministic["summary"]["utilisation_bp"],
        result.summary.utilisation_bp
    );
    assert_eq!(
        deterministic["series"].as_array().unwrap().len(),
        result.series.len()
    );
    assert_eq!(
        deterministic["outcomes"].as_array().unwrap().len(),
        result.outcomes.len()
    );
    assert_eq!(deterministic["violations"], Value::Array(Vec::new()));
    assert_eq!(
        deterministic["event_log"]["entries"],
        result.event_log.len()
    );
    // Nothing of the wall clock is in the deterministic part, and all
    // of it is in the other.
    assert_eq!(
        value["perf"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        [
            "build_ms",
            "events_per_sec",
            "step_p50_us",
            "step_p99_us",
            "wall_ms"
        ]
    );
    assert_eq!(
        format!(
            "{}\n",
            topsched_testkit::invariants::canonical_json(deterministic)
        ),
        format!("{}\n", report.deterministic_json())
    );
    // A second run has the same deterministic part, to the byte.
    let again = Runner::new(scenario.clone()).unwrap().run().unwrap();
    assert_eq!(
        SimReport::from(&again, &scenario).deterministic_json(),
        report.deterministic_json()
    );

    // -- Markdown ------------------------------------------------------
    let markdown = report.to_markdown();
    assert!(
        markdown.starts_with("# Simulation report: runner\n\nA scalable unit, | and its day.\n")
    );
    let summary = &result.summary;
    let percent = |bp: u32| format!("{}.{:02} %", bp / 100, bp % 100);
    let seconds = |ms: u64| format!("{}.{:03} s", ms / 1_000, ms % 1_000);
    for row in [
        format!("| Utilisation | {} |", percent(summary.utilisation_bp)),
        format!("| Goodput | {} |", percent(summary.goodput_bp)),
        format!("| JCT p50 | {} |", seconds(summary.completion_ms.p50)),
        format!("| JCT p99 | {} |", seconds(summary.completion_ms.p99)),
        format!("| Fairness (Jain) | {} |", percent(summary.fairness_bp)),
        format!(
            "| Inference availability | {} |",
            percent(summary.inference_availability_bp)
        ),
        format!("| Workloads handed in | {} |", summary.counters.submitted),
        format!("| Workloads completed | {} |", summary.counters.completed),
        "| Virtual time | 7200.000 s |".to_owned(),
        "| Stopped by | the horizon |".to_owned(),
        "| Seed | `0x000000000000004d` |".to_owned(),
    ] {
        assert!(markdown.contains(&row), "no row {row:?} in\n{markdown}");
    }
    for class in summary.wait_ms.keys() {
        assert!(markdown.contains(&format!("| Wait p50, class {class} | ")));
        assert!(markdown.contains(&format!("| Wait p99, class {class} | ")));
    }
    for heading in [
        "## The run",
        "## Summary",
        "## Counts",
        "## To run it again",
        "## Violations\n\nNone.",
        "## Wall-clock time",
    ] {
        assert!(markdown.contains(heading), "no {heading:?}");
    }
    assert!(markdown.contains("| Mean slowdown | "));
    assert!(markdown.contains("| Fragmentation, groups of 8 (mean of samples) | "));
    assert!(markdown.contains("| Lost GPU-hours"));
    // The command that runs it again: the seed, and the file.
    let line = report.repro_line();
    assert_eq!(
        line,
        format!(
            "TOPSCHED_SEED=0x000000000000004d cargo run --release -p topsched-simulator \
             --example simulate -- {}",
            dir.join("day.json").display()
        )
    );
    assert!(markdown.contains(&line));

    // -- CSV -----------------------------------------------------------
    let csv = report.to_csv_series();
    let rows: Vec<&str> = csv.lines().collect();
    assert_eq!(rows.len(), result.series.len() + 1);
    let header: Vec<&str> = rows[0].split(',').collect();
    assert_eq!(
        header[..7],
        [
            "at_ms",
            "gpus_total",
            "gpus_healthy",
            "gpus_allocated",
            "gpus_running",
            "gpus_idle_allocated",
            "pending"
        ]
    );
    assert_eq!(
        header[header.len() - 4..],
        [
            "fragmentation_bp_8",
            "fragmentation_bp_72",
            "largest_gang_8",
            "largest_gang_72"
        ]
    );
    for (row, sample) in rows[1..].iter().zip(&result.series) {
        let fields: Vec<u64> = row.split(',').map(|field| field.parse().unwrap()).collect();
        assert_eq!(fields.len(), header.len());
        assert_eq!(fields[0], sample.at_ms);
        assert_eq!(fields[1], 256);
        assert_eq!(fields[3], u64::from(sample.gpus_allocated));
        assert_eq!(
            fields[6],
            sample.pending.values().map(|n| u64::from(*n)).sum::<u64>()
        );
        assert_eq!(fields[6], fields[7..header.len() - 4].iter().sum::<u64>());
        assert_eq!(
            fields[header.len() - 4],
            u64::from(sample.fragmentation_bp_8)
        );
    }

    // -- Everything, in a directory -----------------------------------
    let out = dir.join("out");
    let written = report.write_all(&out).unwrap();
    let names: Vec<String> = written
        .iter()
        .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        [
            "report.json",
            "report.md",
            "series.csv",
            "events.jsonl",
            "replay.json"
        ]
    );
    let read = |name: &str| std::fs::read_to_string(out.join(name)).unwrap();
    assert_eq!(read("report.json"), json);
    assert_eq!(read("series.csv"), csv);
    assert!(read("report.md").starts_with("# Simulation report: runner"));
    let log = EventLog::from_json_lines(&read("events.jsonl")).unwrap();
    assert_eq!(log, result.event_log);
    assert_eq!(read("events.jsonl").lines().count(), result.event_log.len());
    // The replay file finds the log beside it, and the run is run
    // again from the directory alone.
    let file = ReplayFile::load(out.join("replay.json")).unwrap();
    assert_eq!(file.log(), Some(&result.event_log));
    assert_eq!(file.checkpoints, result.checkpoints);
    Replayer::verify(&file).unwrap();
    // A result that is not of the scenario is not written.
    let other = self::scenario(78, 2, 60, "");
    let error = SimReport::from(&result, &other)
        .write_all(&out)
        .unwrap_err();
    assert!(error.to_string().contains("fingerprint"), "{error}");
    // A directory that cannot be made is said.
    std::fs::write(dir.join("file"), "").unwrap();
    let error = report
        .write_all(dir.join("file").join("under"))
        .unwrap_err();
    assert!(matches!(error, SimError::Io(_)), "{error}");
    let _ = Seed::new(0);
}

// ---------------------------------------------------------------------
// A piece at a time
// ---------------------------------------------------------------------

/// A run cut into pieces — by time, by events, by the engine's
/// wake-ups, at random — is the run that was not cut: the same events,
/// the same log, the same checkpoints, the same summary.
#[test]
fn a_run_stepped_a_piece_at_a_time_is_the_run() {
    let scenario = scenario(23, 1, 90, "");
    let whole = Runner::new(scenario.clone()).unwrap().run().unwrap();

    let mut rng = topsched_testkit::Rng::new(Seed(7));
    let mut runner = Runner::new(scenario).unwrap();
    let (mut events, mut wakes, mut pieces) = (0, 0, 0);
    let stop = loop {
        let before = runner.world().now_ms();
        let limit = match rng.below(4) {
            0 => StepLimit::time(before + rng.below(120_000)),
            1 => StepLimit::events(rng.below(40)),
            2 => StepLimit::wakes(1 + rng.below(3)),
            _ => StepLimit::time(before + rng.below(600_000)).and_events(1 + rng.below(25)),
        };
        let status = runner.step_until(limit).unwrap();
        pieces += 1;
        events += status.events;
        wakes += status.wakes;
        assert_eq!(status.time_ms, runner.world().now_ms());
        assert_eq!(runner.events(), events);
        // No limit is passed.
        assert!(limit.events.is_none_or(|most| status.events <= most));
        assert!(limit.wakes.is_none_or(|most| status.wakes <= most));
        if let Some(until) = limit.time_ms {
            assert!(
                status.time_ms <= until.max(before),
                "{status:?} past {until}"
            );
        }
        match status.reached {
            // Everything at or before the time is done: what comes
            // next is later.
            Reached::Time => {
                let until = limit.time_ms.unwrap();
                assert!(status.next_ms.is_none_or(|next| next > until));
            }
            Reached::Events => assert_eq!(Some(status.events), limit.events),
            Reached::Wakes => assert_eq!(Some(status.wakes), limit.wakes),
            Reached::Stopped(reason) => {
                assert_eq!((status.next_ms, runner.stopped()), (None, Some(reason)));
                break reason;
            }
        }
    };
    assert!(pieces > 20, "only {pieces} pieces");
    // Stopped, it goes no further.
    let after = runner.step_until(StepLimit::NONE).unwrap();
    assert_eq!((after.events, after.reached), (0, Reached::Stopped(stop)));
    assert_eq!(runner.next_event_ms(), None);

    let stepped = runner.finish().unwrap();
    assert_eq!(stepped.stop, whole.stop);
    assert_eq!(
        (events, stepped.event_count),
        (whole.event_count, whole.event_count)
    );
    assert!(wakes > 0);
    assert_eq!(stepped.end_ms, whole.end_ms);
    assert_eq!(stepped.checkpoints, whole.checkpoints);
    assert_eq!(stepped.summary, whole.summary);
    assert_eq!(stepped.series, whole.series);
    assert_eq!(stepped.outcomes, whole.outcomes);
    assert_eq!(stepped.event_log, whole.event_log);
}
