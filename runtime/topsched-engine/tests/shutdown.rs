//! Stopping tasks: the signal, the grace period, the order of stages,
//! and that nothing is left running afterwards.
//!
//! The first half pins single behaviours. The second half runs
//! shutdowns over randomly made sets of tasks, some well behaved and
//! some not, and both asserts what must hold of every run and
//! measures how long the runs took, on a paused clock, where the time
//! a shutdown takes can be predicted to the millisecond. The same on
//! the real clock, with real threads, is in `shutdown_realtime.rs`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use proptest::prelude::*;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use topsched_engine::shutdown::{Shutdown, ShutdownPlan, ShutdownReport, ENGINE_STAGES};
use topsched_engine::topsched_core::prelude::DurationMs;
use topsched_engine::EngineError;

fn ms(millis: u64) -> DurationMs {
    DurationMs::from_millis(millis)
}

/// How a task of these tests behaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Stops as soon as it is told to.
    Prompt,
    /// Takes this many milliseconds to stop once told to.
    Slow(u64),
    /// Ends by itself at once, without being told to.
    Done,
    /// Ends by itself after this many milliseconds; never listens.
    Finite(u64),
    /// Never listens and never ends.
    Stubborn,
    /// Panics when told to stop.
    Panics,
}

impl Kind {
    fn listens(self) -> bool {
        matches!(self, Kind::Prompt | Kind::Slow(_) | Kind::Panics)
    }
}

/// Counts a task as live from the moment it is made until its future
/// is gone, however it goes: by returning, panicking or being aborted.
struct Live(Arc<AtomicUsize>);

impl Live {
    fn new(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(counter))
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Spawns a task of `kind` that listens to `shutdown`. `on_stop` runs
/// when a listening task hears the signal.
fn spawn_task(
    kind: Kind,
    shutdown: &Shutdown,
    live: &Arc<AtomicUsize>,
    on_stop: impl FnOnce() + Send + 'static,
) -> JoinHandle<()> {
    let shutdown = shutdown.clone();
    let live = Live::new(live);
    tokio::spawn(async move {
        let _live = live;
        match kind {
            Kind::Prompt => {
                shutdown.wait().await;
                on_stop();
            }
            Kind::Slow(millis) => {
                shutdown.wait().await;
                on_stop();
                tokio::time::sleep(Duration::from_millis(millis)).await;
            }
            Kind::Done => {}
            Kind::Finite(millis) => tokio::time::sleep(Duration::from_millis(millis)).await,
            Kind::Stubborn => loop {
                tokio::time::sleep(Duration::from_secs(3_600)).await;
            },
            Kind::Panics => {
                shutdown.wait().await;
                on_stop();
                // A panic without the hook's message on the test output.
                std::panic::resume_unwind(Box::new("task failed while stopping"));
            }
        }
    })
}

fn names(report: &[String]) -> Vec<&str> {
    report.iter().map(String::as_str).collect()
}

// ---------------------------------------------------------------------
// The signal
// ---------------------------------------------------------------------

#[tokio::test]
async fn a_shutdown_starts_untriggered_and_stays_triggered() {
    let shutdown = Shutdown::new();
    assert!(!shutdown.is_triggered());
    assert_eq!(shutdown.task_count(), 0);
    shutdown.trigger();
    assert!(shutdown.is_triggered());
    shutdown.trigger();
    assert!(shutdown.is_triggered());
    assert!(!Shutdown::default().is_triggered());
}

#[tokio::test]
async fn clones_are_the_same_shutdown() {
    let shutdown = Shutdown::new();
    let clone = shutdown.clone();
    let live = Arc::new(AtomicUsize::new(0));
    clone.register("a", spawn_task(Kind::Prompt, &clone, &live, || {}));
    assert_eq!(shutdown.task_count(), 1);
    clone.trigger();
    assert!(shutdown.is_triggered());
    let report = shutdown.join_all(ms(1_000)).await;
    assert_eq!(names(&report.joined), ["a"]);
    assert_eq!(clone.task_count(), 0);
}

#[tokio::test]
async fn a_child_follows_its_parent_but_not_the_other_way() {
    let parent = Shutdown::new();
    let child = parent.child();
    let grandchild = child.child();
    let sibling = parent.child();

    child.trigger();
    assert!(child.is_triggered());
    assert!(grandchild.is_triggered());
    assert!(!parent.is_triggered());
    assert!(!sibling.is_triggered());

    parent.trigger();
    assert!(sibling.is_triggered());
    // A child made after the fact is born triggered.
    assert!(parent.child().is_triggered());
}

#[tokio::test]
async fn a_child_has_tasks_of_its_own() {
    let parent = Shutdown::new();
    let child = parent.child();
    let live = Arc::new(AtomicUsize::new(0));
    parent.register("p", spawn_task(Kind::Prompt, &parent, &live, || {}));
    child.register("c", spawn_task(Kind::Prompt, &child, &live, || {}));
    assert_eq!((parent.task_count(), child.task_count()), (1, 1));
    parent.trigger();
    assert_eq!(names(&child.join_all(ms(1_000)).await.joined), ["c"]);
    assert_eq!(names(&parent.join_all(ms(1_000)).await.joined), ["p"]);
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn wait_returns_when_triggered_and_not_before() {
    let shutdown = Shutdown::new();
    assert!(
        tokio::time::timeout(Duration::from_secs(60), shutdown.wait())
            .await
            .is_err()
    );
    let waiters: Vec<_> = (0..5)
        .map(|_| {
            let shutdown = shutdown.clone();
            tokio::spawn(async move { shutdown.wait().await })
        })
        .collect();
    tokio::task::yield_now().await;
    assert!(waiters.iter().all(|waiter| !waiter.is_finished()));
    shutdown.trigger();
    for waiter in waiters {
        waiter.await.unwrap();
    }
    // Already triggered: at once, every time.
    shutdown.wait().await;
    shutdown.wait().await;
    shutdown.child().wait().await;
}

// ---------------------------------------------------------------------
// Joining
// ---------------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn tasks_that_stop_are_joined_in_the_order_registered() {
    let shutdown = Shutdown::new();
    let live = Arc::new(AtomicUsize::new(0));
    for (name, kind) in [
        ("slow", Kind::Slow(300)),
        ("prompt", Kind::Prompt),
        ("done", Kind::Done),
        ("finite", Kind::Finite(100)),
    ] {
        shutdown.register(name, spawn_task(kind, &shutdown, &live, || {}));
    }
    assert_eq!(shutdown.task_count(), 4);
    let start = Instant::now();
    shutdown.trigger();
    let report = shutdown.join_all(ms(1_000)).await;
    assert_eq!(names(&report.joined), ["slow", "prompt", "done", "finite"]);
    assert!(report.timed_out.is_empty());
    assert!(report.is_clean());
    assert_eq!((report.len(), report.is_empty()), (4, false));
    // As long as the slowest task, not the whole grace period.
    assert_eq!(start.elapsed(), Duration::from_millis(300));
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn tasks_still_running_after_the_grace_period_are_aborted() {
    let shutdown = Shutdown::new();
    let live = Arc::new(AtomicUsize::new(0));
    for (name, kind) in [
        ("stubborn", Kind::Stubborn),
        ("prompt", Kind::Prompt),
        ("too-slow", Kind::Slow(1_001)),
        ("just-in-time", Kind::Slow(999)),
        ("outlives", Kind::Finite(5_000)),
    ] {
        shutdown.register(name, spawn_task(kind, &shutdown, &live, || {}));
    }
    let start = Instant::now();
    shutdown.trigger();
    let report = shutdown.join_all(ms(1_000)).await;
    assert_eq!(names(&report.joined), ["prompt", "just-in-time"]);
    assert_eq!(
        names(&report.timed_out),
        ["stubborn", "too-slow", "outlives"]
    );
    assert!(!report.is_clean());
    // The grace period, and not a moment longer.
    assert_eq!(start.elapsed(), Duration::from_millis(1_000));
    // Aborted means gone: the futures were dropped before join_all
    // returned.
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn join_all_does_not_trigger() {
    let shutdown = Shutdown::new();
    let live = Arc::new(AtomicUsize::new(0));
    shutdown.register("waits", spawn_task(Kind::Prompt, &shutdown, &live, || {}));
    let report = shutdown.join_all(ms(500)).await;
    assert!(!shutdown.is_triggered());
    assert_eq!(names(&report.timed_out), ["waits"]);
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn a_grace_of_zero_keeps_what_has_ended_and_aborts_the_rest() {
    let shutdown = Shutdown::new();
    let live = Arc::new(AtomicUsize::new(0));
    shutdown.register("ended", spawn_task(Kind::Done, &shutdown, &live, || {}));
    shutdown.register(
        "running",
        spawn_task(Kind::Stubborn, &shutdown, &live, || {}),
    );
    shutdown.register(
        "ended-too",
        spawn_task(Kind::Finite(10), &shutdown, &live, || {}),
    );
    tokio::time::sleep(Duration::from_millis(20)).await;
    let start = Instant::now();
    shutdown.trigger();
    let report = shutdown.join_all(DurationMs::ZERO).await;
    assert_eq!(names(&report.joined), ["ended", "ended-too"]);
    assert_eq!(names(&report.timed_out), ["running"]);
    assert_eq!(start.elapsed(), Duration::ZERO);
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn the_longest_grace_there_is_does_not_overflow() {
    let shutdown = Shutdown::new();
    let live = Arc::new(AtomicUsize::new(0));
    shutdown.register("slow", spawn_task(Kind::Slow(50), &shutdown, &live, || {}));
    shutdown.trigger();
    let report = shutdown.join_all(ms(u64::MAX)).await;
    assert_eq!(names(&report.joined), ["slow"]);
}

#[tokio::test(start_paused = true)]
async fn a_task_that_panics_has_ended() {
    let shutdown = Shutdown::new();
    let live = Arc::new(AtomicUsize::new(0));
    shutdown.register("panics", spawn_task(Kind::Panics, &shutdown, &live, || {}));
    shutdown.register("prompt", spawn_task(Kind::Prompt, &shutdown, &live, || {}));
    shutdown.trigger();
    let report = shutdown.join_all(ms(1_000)).await;
    // It is not running, so it was not aborted; and it did not take
    // the shutdown down with it.
    assert_eq!(names(&report.joined), ["panics", "prompt"]);
    assert!(report.is_clean());
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn joining_takes_the_tasks_off_the_list() {
    let shutdown = Shutdown::new();
    let live = Arc::new(AtomicUsize::new(0));
    assert_eq!(
        shutdown.join_all(ms(1_000)).await,
        ShutdownReport::default()
    );
    assert!(ShutdownReport::default().is_empty() && ShutdownReport::default().is_clean());

    shutdown.register("first", spawn_task(Kind::Prompt, &shutdown, &live, || {}));
    shutdown.trigger();
    assert_eq!(names(&shutdown.join_all(ms(1_000)).await.joined), ["first"]);
    assert_eq!(
        shutdown.join_all(ms(1_000)).await,
        ShutdownReport::default()
    );

    // Registered after the trigger: stops at once, and is reported by
    // the next join only.
    shutdown.register("late", spawn_task(Kind::Prompt, &shutdown, &live, || {}));
    shutdown.register("late", spawn_task(Kind::Prompt, &shutdown, &live, || {}));
    assert_eq!(
        names(&shutdown.join_all(ms(1_000)).await.joined),
        ["late", "late"]
    );
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

// ---------------------------------------------------------------------
// The plan
// ---------------------------------------------------------------------

#[test]
fn the_engine_plan_has_the_engine_stages_in_order() {
    assert_eq!(
        ENGINE_STAGES,
        ["triggers", "cycle", "notices", "leader", "mirror"]
    );
    let plan = ShutdownPlan::engine();
    assert_eq!(plan.stage_names().collect::<Vec<_>>(), ENGINE_STAGES);
    for stage in ENGINE_STAGES {
        assert!(!plan.stage(stage).unwrap().is_triggered());
    }
    assert!(plan.stage("api").is_none());
    assert!(plan.stage("").is_none());
}

#[test]
fn a_plan_refuses_stages_without_a_name_or_named_twice() {
    for (stages, needle) in [
        (vec!["a", "b", "a"], "\"a\""),
        (vec!["a", ""], "needs a name"),
    ] {
        match ShutdownPlan::new(stages) {
            Err(EngineError::Config(why)) => assert!(why.contains(needle), "{why}"),
            other => panic!("expected a Config error, got {other:?}"),
        }
    }
    let plan = ShutdownPlan::new(["only".to_string()]).unwrap();
    assert_eq!(plan.stage_names().len(), 1);
    assert_eq!(
        ShutdownPlan::new(Vec::<String>::new())
            .unwrap()
            .stage_names()
            .len(),
        0
    );
}

#[tokio::test(start_paused = true)]
async fn stages_are_independent_until_the_plan_runs() {
    let plan = ShutdownPlan::engine();
    plan.stage("cycle").unwrap().trigger();
    for stage in ENGINE_STAGES {
        assert_eq!(plan.stage(stage).unwrap().is_triggered(), stage == "cycle");
    }
    // Clones of a plan are the same plan.
    assert!(plan.clone().stage("cycle").unwrap().is_triggered());
    let report = plan.run(ms(1_000)).await;
    assert!(report.is_empty());
    for stage in ENGINE_STAGES {
        assert!(plan.stage(stage).unwrap().is_triggered());
    }
}

#[tokio::test(start_paused = true)]
async fn a_plan_stops_its_stages_one_at_a_time_in_order() {
    let plan = ShutdownPlan::engine();
    let live = Arc::new(AtomicUsize::new(0));
    let log = Arc::new(Mutex::new(Vec::new()));
    let start = Instant::now();
    // Registered against the order of the plan, to show that the plan
    // and not the registration decides. Each stage takes 100 ms.
    for stage in ["mirror", "leader", "notices", "cycle", "triggers"] {
        let shutdown = plan.stage(stage).unwrap();
        for task in ["a", "b"] {
            let log = Arc::clone(&log);
            shutdown.register(
                task,
                spawn_task(Kind::Slow(100), shutdown, &live, move || {
                    log.lock()
                        .unwrap()
                        .push((stage, start.elapsed().as_millis()));
                }),
            );
        }
    }
    let report = plan.run(ms(10_000)).await;
    assert_eq!(
        names(&report.joined),
        [
            "triggers/a",
            "triggers/b",
            "cycle/a",
            "cycle/b",
            "notices/a",
            "notices/b",
            "leader/a",
            "leader/b",
            "mirror/a",
            "mirror/b"
        ]
    );
    assert!(report.is_clean());
    // Each stage heard the signal only when the one before had ended.
    assert_eq!(
        *log.lock().unwrap(),
        [
            ("triggers", 0),
            ("triggers", 0),
            ("cycle", 100),
            ("cycle", 100),
            ("notices", 200),
            ("notices", 200),
            ("leader", 300),
            ("leader", 300),
            ("mirror", 400),
            ("mirror", 400)
        ]
    );
    assert_eq!(start.elapsed(), Duration::from_millis(500));
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn the_grace_of_a_plan_is_for_the_whole_plan() {
    let plan = ShutdownPlan::new(["first", "second", "third"]).unwrap();
    let live = Arc::new(AtomicUsize::new(0));
    let first = plan.stage("first").unwrap();
    first.register("slow", spawn_task(Kind::Slow(600), first, &live, || {}));
    let second = plan.stage("second").unwrap();
    second.register("fits", spawn_task(Kind::Slow(300), second, &live, || {}));
    second.register(
        "does-not",
        spawn_task(Kind::Slow(500), second, &live, || {}),
    );
    let third = plan.stage("third").unwrap();
    third.register("ended", spawn_task(Kind::Finite(50), third, &live, || {}));
    third.register("stubborn", spawn_task(Kind::Stubborn, third, &live, || {}));

    let start = Instant::now();
    let report = plan.run(ms(1_000)).await;
    assert_eq!(
        names(&report.joined),
        ["first/slow", "second/fits", "third/ended"]
    );
    assert_eq!(
        names(&report.timed_out),
        ["second/does-not", "third/stubborn"]
    );
    // One budget, however many stages overrun it.
    assert_eq!(start.elapsed(), Duration::from_millis(1_000));
    assert!(third.is_triggered());
    assert_eq!(live.load(Ordering::SeqCst), 0);
    // Running it again finds nothing left to stop.
    assert!(plan.run(ms(1_000)).await.is_empty());
}

// ---------------------------------------------------------------------
// Random tasks, on a paused clock
// ---------------------------------------------------------------------

fn kind() -> impl Strategy<Value = Kind> {
    prop_oneof![
        4 => Just(Kind::Prompt),
        4 => (0u64..2_000).prop_map(Kind::Slow),
        2 => Just(Kind::Done),
        2 => (0u64..2_000).prop_map(Kind::Finite),
        1 => Just(Kind::Stubborn),
        1 => Just(Kind::Panics),
    ]
}

fn paused_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .unwrap()
}

/// What the runs of a property test took, for the summary.
#[derive(Default)]
struct Measured {
    runs: usize,
    tasks: usize,
    joined: usize,
    timed_out: usize,
    clean_runs: usize,
    longest_ms: u128,
}

static SINGLE: Mutex<Option<Measured>> = Mutex::new(None);
static PLANS: Mutex<Option<Measured>> = Mutex::new(None);

fn measure(into: &Mutex<Option<Measured>>, report: &ShutdownReport, elapsed: Duration) {
    let mut guard = into.lock().unwrap();
    let measured = guard.get_or_insert_with(Measured::default);
    measured.runs += 1;
    measured.tasks += report.len();
    measured.joined += report.joined.len();
    measured.timed_out += report.timed_out.len();
    measured.clean_runs += usize::from(report.is_clean());
    measured.longest_ms = measured.longest_ms.max(elapsed.as_millis());
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 1_000,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// Whatever the tasks do, a shutdown sorts every one of them into
    /// the right list, takes exactly as long as it must and never
    /// longer than the grace period, and leaves nothing running.
    #[test]
    fn a_shutdown_of_random_tasks_is_clean(
        kinds in prop::collection::vec(kind(), 0..24),
        grace in 1u64..2_000,
    ) {
        // A task that ends in the very millisecond the grace period
        // does could go either way; keep clear of it.
        let kinds: Vec<Kind> = kinds
            .into_iter()
            .map(|kind| match kind {
                Kind::Slow(d) if d == grace => Kind::Slow(d + 1),
                Kind::Finite(d) if d == grace => Kind::Finite(d + 1),
                other => other,
            })
            .collect();
        let ends = |kind: Kind| match kind {
            Kind::Prompt | Kind::Done | Kind::Panics => Some(0),
            Kind::Slow(d) | Kind::Finite(d) => Some(d),
            Kind::Stubborn => None,
        };
        let in_time = |kind: Kind| ends(kind).is_some_and(|end| end < grace);

        let live = Arc::new(AtomicUsize::new(0));
        let heard = Arc::new(AtomicUsize::new(0));
        let (report, elapsed, left) = paused_runtime().block_on(async {
            let shutdown = Shutdown::new();
            for (index, kind) in kinds.iter().enumerate() {
                let heard = Arc::clone(&heard);
                shutdown.register(
                    format!("t{index}"),
                    spawn_task(*kind, &shutdown, &live, move || {
                        heard.fetch_add(1, Ordering::SeqCst);
                    }),
                );
            }
            let start = Instant::now();
            shutdown.trigger();
            let report = shutdown.join_all(ms(grace)).await;
            (report, start.elapsed(), shutdown.task_count())
        });

        // Every task is in exactly one list, in the right one, in the
        // order registered.
        let expect = |wanted: bool| -> Vec<String> {
            kinds
                .iter()
                .enumerate()
                .filter(|(_, kind)| in_time(**kind) == wanted)
                .map(|(index, _)| format!("t{index}"))
                .collect()
        };
        prop_assert_eq!(&report.joined, &expect(true));
        prop_assert_eq!(&report.timed_out, &expect(false));
        prop_assert_eq!(report.len(), kinds.len());

        // Nothing is left: no task registered, no future alive.
        prop_assert_eq!(left, 0);
        prop_assert_eq!(live.load(Ordering::SeqCst), 0);
        // Every task that listens heard the signal.
        let listeners = kinds.iter().filter(|kind| kind.listens()).count();
        prop_assert_eq!(heard.load(Ordering::SeqCst), listeners);

        // It took as long as the slowest task that made it, or the
        // whole grace period if any did not: never longer.
        let expected = if report.is_clean() {
            kinds.iter().filter_map(|kind| ends(*kind)).max().unwrap_or(0)
        } else {
            grace
        };
        prop_assert_eq!(elapsed, Duration::from_millis(expected));
        prop_assert!(elapsed <= Duration::from_millis(grace));
        measure(&SINGLE, &report, elapsed);
    }

    /// A plan over random stages of random tasks stops them in order:
    /// no task hears the signal while a task of an earlier stage is
    /// alive. The whole plan keeps to one grace period.
    #[test]
    fn a_plan_over_random_stages_stops_them_in_order(
        stages in prop::collection::vec(prop::collection::vec(kind(), 0..6), 1..7),
        grace in 1u64..4_000,
    ) {
        let lives: Vec<Arc<AtomicUsize>> =
            stages.iter().map(|_| Arc::new(AtomicUsize::new(0))).collect();
        let out_of_order = Arc::new(Mutex::new(Vec::new()));
        let stage_names: Vec<String> = (0..stages.len()).map(|s| format!("s{s}")).collect();

        let (report, elapsed, triggered) = paused_runtime().block_on(async {
            let plan = ShutdownPlan::new(stage_names.clone()).unwrap();
            for (s, kinds) in stages.iter().enumerate() {
                let shutdown = plan.stage(&stage_names[s]).unwrap();
                for (t, kind) in kinds.iter().enumerate() {
                    let earlier: Vec<Arc<AtomicUsize>> = lives[..s].to_vec();
                    let out_of_order = Arc::clone(&out_of_order);
                    shutdown.register(
                        format!("t{t}"),
                        spawn_task(*kind, shutdown, &lives[s], move || {
                            for (e, live) in earlier.iter().enumerate() {
                                let alive = live.load(Ordering::SeqCst);
                                if alive > 0 {
                                    out_of_order.lock().unwrap().push((s, t, e, alive));
                                }
                            }
                        }),
                    );
                }
            }
            let start = Instant::now();
            let report = plan.run(ms(grace)).await;
            let triggered = stage_names
                .iter()
                .all(|stage| plan.stage(stage).unwrap().is_triggered());
            (report, start.elapsed(), triggered)
        });

        // The order held.
        let out_of_order = out_of_order.lock().unwrap();
        prop_assert!(
            out_of_order.is_empty(),
            "(stage, task, earlier stage, tasks alive there): {:?}",
            *out_of_order
        );
        // Every stage was reached and nothing is left running.
        prop_assert!(triggered);
        for live in &lives {
            prop_assert_eq!(live.load(Ordering::SeqCst), 0);
        }

        // Work out when each stage is told to stop, and from that
        // what must become of each task. `None` where the task ends,
        // or is told to stop, in the very millisecond the budget
        // runs out: that could go either way.
        let mut now = 0u64;
        let mut verdicts = Vec::new();
        for (s, kinds) in stages.iter().enumerate() {
            let mut all_joined = true;
            let mut last_end = now;
            for (t, kind) in kinds.iter().enumerate() {
                let end = match *kind {
                    Kind::Prompt | Kind::Panics => Some(now),
                    Kind::Slow(d) => Some(now + d),
                    Kind::Done => Some(0),
                    Kind::Finite(d) => Some(d),
                    Kind::Stubborn => None,
                };
                let verdict = match end {
                    Some(end) if end < grace => Some(true),
                    Some(end) if end == grace => None,
                    _ => Some(false),
                };
                if verdict == Some(true) {
                    last_end = last_end.max(end.unwrap());
                } else {
                    all_joined = false;
                }
                verdicts.push((format!("s{s}/t{t}"), verdict));
            }
            now = if all_joined { last_end } else { grace };
        }

        let all: Vec<&String> = verdicts.iter().map(|(name, _)| name).collect();
        let mut reported: Vec<&String> =
            report.joined.iter().chain(&report.timed_out).collect();
        reported.sort_by_key(|name| all.iter().position(|other| other == name));
        prop_assert_eq!(&reported, &all, "every task is reported exactly once");
        for (name, verdict) in &verdicts {
            match verdict {
                Some(true) => prop_assert!(report.joined.contains(name), "{} should be joined", name),
                Some(false) => {
                    prop_assert!(report.timed_out.contains(name), "{} should be timed out", name);
                }
                None => {}
            }
        }
        // Both lists follow the order of the stages.
        for list in [&report.joined, &report.timed_out] {
            let positions: Vec<_> = list
                .iter()
                .map(|name| all.iter().position(|other| *other == name))
                .collect();
            prop_assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
        }

        // One budget for the whole plan, used exactly as far as needed.
        prop_assert_eq!(elapsed, Duration::from_millis(now));
        prop_assert!(elapsed <= Duration::from_millis(grace));
        measure(&PLANS, &report, elapsed);
    }
}

/// The property tests above, run once more and measured: they must
/// have seen clean and unclean shutdowns alike, and the summary says
/// what they covered.
#[test]
fn the_random_shutdowns_cover_clean_and_unclean_runs() {
    a_shutdown_of_random_tasks_is_clean();
    a_plan_over_random_stages_stops_them_in_order();
    for (what, measured) in [("shutdowns", &SINGLE), ("plans", &PLANS)] {
        let guard = measured.lock().unwrap();
        let measured = guard.as_ref().expect("the property test ran");
        println!(
            "random {what}: {} runs, {} tasks ({} joined, {} aborted), {} clean runs, \
             longest {} ms of virtual time",
            measured.runs,
            measured.tasks,
            measured.joined,
            measured.timed_out,
            measured.clean_runs,
            measured.longest_ms
        );
        assert!(measured.runs >= 1_000);
        assert!(measured.clean_runs >= 50, "{}", measured.clean_runs);
        assert!(measured.runs - measured.clean_runs >= 50);
        assert!(measured.joined >= 1_000 && measured.timed_out >= 500);
        assert_eq!(measured.tasks, measured.joined + measured.timed_out);
    }
}

// ---------------------------------------------------------------------
// Abort: stopping the way a crash would
// ---------------------------------------------------------------------

#[tokio::test]
async fn abort_all_cuts_tasks_where_they_stand_and_triggers_nothing() {
    let shutdown = Shutdown::new();
    let did = Arc::new(AtomicUsize::new(0));
    for _ in 0..3 {
        // A task that would do something on the signal.
        let (stop, did) = (shutdown.clone(), did.clone());
        shutdown.register(
            "waits",
            tokio::spawn(async move {
                stop.wait().await;
                did.fetch_add(1, Ordering::SeqCst);
            }),
        );
    }
    assert_eq!(shutdown.task_count(), 3);
    assert_eq!(shutdown.abort_all().await, 3);
    // Gone, without the signal, and without having done what they
    // would have done on it.
    assert_eq!(shutdown.task_count(), 0);
    assert!(!shutdown.is_triggered());
    assert_eq!(did.load(Ordering::SeqCst), 0);
    // Nothing is left to abort, or to wait for.
    assert_eq!(shutdown.abort_all().await, 0);
    shutdown.trigger();
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(did.load(Ordering::SeqCst), 0);
    assert!(shutdown.join_all(ms(0)).await.is_empty());
}

#[tokio::test]
async fn a_plan_that_is_aborted_runs_no_stage() {
    let plan = ShutdownPlan::engine();
    let did = Arc::new(Mutex::new(Vec::new()));
    for name in ENGINE_STAGES {
        let stage = plan.stage(name).unwrap().clone();
        let (stop, did) = (stage.clone(), did.clone());
        stage.register(
            "task",
            tokio::spawn(async move {
                stop.wait().await;
                did.lock().unwrap().push(name);
            }),
        );
    }
    assert_eq!(plan.abort().await, ENGINE_STAGES.len());
    for name in ENGINE_STAGES {
        let stage = plan.stage(name).unwrap();
        assert!(!stage.is_triggered(), "{name}");
        assert_eq!(stage.task_count(), 0, "{name}");
    }
    // A run after it finds nothing to stop, and nothing was done.
    let report = plan.run(ms(100)).await;
    assert!(report.is_empty(), "{report:?}");
    assert!(did.lock().unwrap().is_empty());
}
