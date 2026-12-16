//! Shutdowns on the real clock, with real threads, measured.
//!
//! These tests assert on wall-clock time, so they live in a binary of
//! their own: beside the property tests of `shutdown.rs`, which keep
//! every core busy, their timings would say more about the machine
//! than about the shutdown.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::task::JoinHandle;

use topsched_engine::shutdown::{Shutdown, ABORT_SETTLE};
use topsched_engine::topsched_core::prelude::DurationMs;

fn ms(millis: u64) -> DurationMs {
    DurationMs::from_millis(millis)
}

/// What a loaded machine may add to any wait.
const SLACK: Duration = Duration::from_millis(3_000);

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

/// A task that blocks its thread cannot be aborted. The shutdown must
/// still come back, a bounded time after the grace period.
#[test]
fn a_task_that_blocks_its_thread_does_not_hang_the_shutdown() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let release = Arc::new(AtomicBool::new(false));
    let (report, elapsed) = runtime.block_on(async {
        let shutdown = Shutdown::new();
        let blocked = Arc::clone(&release);
        shutdown.register(
            "blocking",
            tokio::spawn(async move {
                while !blocked.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }),
        );
        let start = std::time::Instant::now();
        shutdown.trigger();
        let report = shutdown.join_all(ms(100)).await;
        (report, start.elapsed())
    });
    release.store(true, Ordering::SeqCst);
    assert_eq!(report.timed_out, ["blocking"]);
    assert!(elapsed >= Duration::from_millis(100), "{elapsed:?}");
    assert!(
        elapsed < Duration::from_millis(100) + ABORT_SETTLE + SLACK,
        "{elapsed:?}"
    );
}

/// A small generator with a fixed seed, so that the runs are random
/// but the same every time.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below
    }
}

/// Shutdowns of random tasks on real threads and the real clock,
/// measured: a clean one is over well within the grace period, an
/// unclean one at the grace period and a bounded time after, and
/// neither leaves a task alive.
#[test]
fn real_shutdowns_of_random_tasks_are_clean_and_on_time() {
    const RUNS: usize = 20;
    // A run in which every task stops is over as soon as they have,
    // so its grace period costs nothing and can be long enough that
    // a loaded machine does not turn a late task into an aborted one.
    const CLEAN_GRACE_MS: u64 = 10_000;
    // A run with tasks that will not stop takes its whole grace period.
    const UNRULY_GRACE_MS: u64 = 1_000;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    let mut rng = Lcg(0x7095_c4ed);
    let mut clean_times = Vec::new();
    let mut unclean_times = Vec::new();
    let mut tasks_total = 0;

    for run in 0..RUNS {
        // Every fifth run has tasks that will not stop.
        let unruly = run % 5 == 4;
        let grace_ms = if unruly {
            UNRULY_GRACE_MS
        } else {
            CLEAN_GRACE_MS
        };
        let grace = Duration::from_millis(grace_ms);
        let count = 1 + rng.next(16) as usize;
        let kinds: Vec<Kind> = (0..count)
            .map(|index| {
                // An unruly run has at least one task that will not stop.
                if unruly && index == 0 {
                    return Kind::Stubborn;
                }
                match rng.next(if unruly { 7 } else { 6 }) {
                    0 | 1 => Kind::Prompt,
                    2 => Kind::Slow(rng.next(40)),
                    3 => Kind::Done,
                    4 => Kind::Panics,
                    5 => Kind::Finite(rng.next(40)),
                    _ => Kind::Stubborn,
                }
            })
            .collect();
        tasks_total += kinds.len();

        let live = Arc::new(AtomicUsize::new(0));
        let (report, elapsed) = runtime.block_on(async {
            let shutdown = Shutdown::new();
            for (index, kind) in kinds.iter().enumerate() {
                shutdown.register(
                    format!("t{index}"),
                    spawn_task(*kind, &shutdown, &live, || {}),
                );
            }
            // Let the tasks get going before they are told to stop.
            tokio::time::sleep(Duration::from_millis(rng.next(10))).await;
            let start = std::time::Instant::now();
            shutdown.trigger();
            let report = shutdown.join_all(ms(grace_ms)).await;
            (report, start.elapsed())
        });

        let stubborn: Vec<String> = kinds
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == Kind::Stubborn)
            .map(|(index, _)| format!("t{index}"))
            .collect();
        assert_eq!(report.timed_out, stubborn, "run {run}: {kinds:?}");
        assert_eq!(report.len(), kinds.len(), "run {run}");
        assert_eq!(report.is_clean(), !unruly, "run {run}");
        assert_eq!(
            live.load(Ordering::SeqCst),
            0,
            "run {run}: tasks left alive"
        );
        if report.is_clean() {
            assert!(elapsed < grace, "run {run}: clean but took {elapsed:?}");
            clean_times.push(elapsed);
        } else {
            assert!(elapsed >= grace, "run {run}: gave up after {elapsed:?}");
            assert!(
                elapsed < grace + ABORT_SETTLE + SLACK,
                "run {run}: took {elapsed:?}"
            );
            unclean_times.push(elapsed);
        }
    }

    let summary = |times: &[Duration]| {
        let total: Duration = times.iter().sum();
        (
            times.len(),
            *times.iter().min().unwrap(),
            total / times.len() as u32,
            *times.iter().max().unwrap(),
        )
    };
    let (clean, clean_min, clean_mean, clean_max) = summary(&clean_times);
    let (unclean, unclean_min, unclean_mean, unclean_max) = summary(&unclean_times);
    println!(
        "real shutdowns: {RUNS} runs, {tasks_total} tasks, grace {CLEAN_GRACE_MS} ms \
         ({UNRULY_GRACE_MS} ms for runs with tasks that will not stop)\n  \
         clean:   {clean} runs, min {clean_min:?}, mean {clean_mean:?}, max {clean_max:?}\n  \
         unclean: {unclean} runs, min {unclean_min:?}, mean {unclean_mean:?}, max {unclean_max:?}"
    );
    assert_eq!((clean, unclean), (16, 4));
    // A clean shutdown is bounded by its slowest task (under 40 ms
    // here), not by the grace period.
    assert!(
        clean_mean < Duration::from_millis(CLEAN_GRACE_MS / 10),
        "{clean_mean:?}"
    );
}
