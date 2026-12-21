//! Stopping the engine's tasks.
//!
//! * A [`Shutdown`] is a signal to stop and the list of tasks that
//!   listen for it. Tasks are [registered](Shutdown::register) under a
//!   name, watch for the signal with [`wait`](Shutdown::wait), and are
//!   collected with [`join_all`](Shutdown::join_all), which aborts
//!   whatever is still running when the grace period ends.
//! * A [`ShutdownPlan`] is an ordered list of stages, each with a
//!   `Shutdown` of its own. Running the plan stops the stages one at a
//!   time: a stage is told to stop only when every task of the stage
//!   before it has ended.
//! * [`install_signal_handlers`] triggers a `Shutdown` when the
//!   process is asked to end.
//!
//! The engine stops in the order of [`ENGINE_STAGES`]: first what
//! starts cycles, then the cycle itself, then the sending of what it
//! decided, then the lease, and last the mirror everything else reads.
//!
//! ```
//! use topsched_engine::shutdown::{install_signal_handlers, Shutdown, ShutdownPlan};
//! use topsched_core::prelude::DurationMs;
//!
//! # tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
//! let root = Shutdown::new();
//! let _signals = install_signal_handlers(root.clone()).unwrap();
//! let plan = ShutdownPlan::engine();
//!
//! let cycle = plan.stage("cycle").unwrap().clone();
//! let stop = cycle.clone();
//! cycle.register("driver", tokio::spawn(async move {
//!     stop.wait().await; // …or work, in a `select!` with this
//! }));
//!
//! root.trigger(); // what SIGTERM does
//! root.wait().await;
//! let report = plan.run(DurationMs::from_millis(10_000)).await;
//! assert_eq!(report.joined, ["cycle/driver"]);
//! assert!(report.is_clean());
//! # });
//! ```

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use topsched_core::prelude::DurationMs;

use crate::{EngineError, Result};

/// The stages the engine stops in, in order.
pub const ENGINE_STAGES: [&str; 5] = ["triggers", "cycle", "notices", "leader", "mirror"];

/// How long [`Shutdown::join_all`] waits, after the grace period, for
/// the tasks it aborted to be gone. An aborted task ends the next time
/// it yields, which is at once unless it is blocking its thread; such
/// a task is left behind rather than waited for without end.
pub const ABORT_SETTLE: Duration = Duration::from_millis(100);

/// The registered tasks, by name, in the order they were registered.
type Tasks = Vec<(String, JoinHandle<()>)>;

/// A signal to stop, and the tasks that listen for it.
///
/// Clones are the same `Shutdown`: they share the signal and the
/// tasks. A [`child`](Self::child) is a new one that is also triggered
/// when its parent is.
#[derive(Clone, Debug, Default)]
pub struct Shutdown {
    token: CancellationToken,
    tasks: Arc<Mutex<Tasks>>,
}

/// What became of the tasks of a [`Shutdown`] or a [`ShutdownPlan`].
/// Every task that was registered is named in exactly one of the two
/// lists.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShutdownReport {
    /// The tasks that ended within the grace period, in the order they
    /// were registered. A task that panicked ended, and is listed here;
    /// the panic is logged.
    pub joined: Vec<String>,
    /// The tasks that were still running when the grace period ended,
    /// and were aborted, in the order they were registered.
    pub timed_out: Vec<String>,
}

impl ShutdownReport {
    /// Whether every task ended by itself: none had to be aborted.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.timed_out.is_empty()
    }

    /// How many tasks the report names.
    #[must_use]
    pub fn len(&self) -> usize {
        self.joined.len() + self.timed_out.len()
    }

    /// Whether the report names no task.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `grace` from now; the far future if that is past the end of time.
fn deadline_after(grace: DurationMs) -> Instant {
    let now = Instant::now();
    now.checked_add(Duration::from_millis(grace.as_millis()))
        .unwrap_or_else(|| now + Duration::from_secs(60 * 60 * 24 * 365 * 30))
}

impl Shutdown {
    /// A `Shutdown` that is not triggered and has no tasks.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Tells every listener to stop. Triggering twice is triggering
    /// once, and there is no way back.
    pub fn trigger(&self) {
        self.token.cancel();
    }

    /// Whether [`trigger`](Self::trigger) was called, here or on a
    /// parent.
    #[must_use]
    pub fn is_triggered(&self) -> bool {
        self.token.is_cancelled()
    }

    /// A new `Shutdown`, with no tasks, that is triggered when this one
    /// is. Triggering the child leaves the parent alone.
    #[must_use]
    pub fn child(&self) -> Self {
        Self {
            token: self.token.child_token(),
            tasks: Arc::default(),
        }
    }

    /// Waits until the `Shutdown` is triggered; returns at once if it
    /// already is.
    pub async fn wait(&self) {
        self.token.cancelled().await;
    }

    /// Puts `task` among those [`join_all`](Self::join_all) waits for,
    /// under `name`. Names need not differ.
    pub fn register(&self, name: impl Into<String>, task: JoinHandle<()>) {
        self.lock().push((name.into(), task));
    }

    /// How many tasks are registered and not yet collected.
    #[must_use]
    pub fn task_count(&self) -> usize {
        self.lock().len()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Tasks> {
        self.tasks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits up to `grace` for every registered task to end, and aborts
    /// those that have not.
    ///
    /// It does not trigger: a task that waits for the signal ends only
    /// if [`trigger`](Self::trigger) was called before. A task that has
    /// ended by the time it is looked at counts as joined, even with a
    /// grace of zero. Aborted tasks are given [`ABORT_SETTLE`] to be
    /// gone before the call returns.
    ///
    /// The tasks are taken off the list: a second call reports only
    /// tasks registered since the first.
    pub async fn join_all(&self, grace: DurationMs) -> ShutdownReport {
        self.join_until(deadline_after(grace)).await
    }

    /// Aborts every registered task where it stands, without
    /// triggering: a task that waits for the signal never gets to do
    /// what it would have done on it. The tasks are given
    /// [`ABORT_SETTLE`] to be gone before the call returns, and are
    /// taken off the list. Returns how many there were.
    pub async fn abort_all(&self) -> usize {
        let tasks = std::mem::take(&mut *self.lock());
        for (_, task) in &tasks {
            task.abort();
        }
        let count = tasks.len();
        let settle = Instant::now() + ABORT_SETTLE;
        for (_, task) in tasks {
            if tokio::time::timeout_at(settle, task).await.is_err() {
                break;
            }
        }
        count
    }

    async fn join_until(&self, deadline: Instant) -> ShutdownReport {
        let tasks = std::mem::take(&mut *self.lock());
        let mut report = ShutdownReport::default();
        let mut aborted = Vec::new();
        // The tasks run side by side whatever order they are awaited
        // in, and `timeout_at` polls the task before the timer, so one
        // that has ended is never reported as timed out.
        for (name, mut task) in tasks {
            match tokio::time::timeout_at(deadline, &mut task).await {
                Ok(ended) => {
                    if let Err(error) = ended {
                        if error.is_panic() {
                            tracing::error!(task = %name, "task panicked before shutdown finished");
                        }
                    }
                    report.joined.push(name);
                }
                Err(_) => {
                    tracing::warn!(task = %name, "task did not stop within the grace period; aborting");
                    task.abort();
                    aborted.push(task);
                    report.timed_out.push(name);
                }
            }
        }
        if !aborted.is_empty() {
            let settle = Instant::now() + ABORT_SETTLE;
            for task in aborted {
                if tokio::time::timeout_at(settle, task).await.is_err() {
                    break;
                }
            }
        }
        report
    }
}

/// Triggers `shutdown` when the process is asked to end: on SIGINT or
/// SIGTERM, or on Ctrl-C where there are no Unix signals.
///
/// The handlers stay in place for the rest of the process, so a second
/// signal does not kill it; the grace period of
/// [`Shutdown::join_all`] is what bounds a shutdown. The returned task
/// ends once `shutdown` is triggered, by a signal or otherwise.
///
/// # Errors
///
/// [`EngineError::Bootstrap`] if called outside a tokio runtime, or if
/// the handlers cannot be installed.
pub fn install_signal_handlers(shutdown: Shutdown) -> Result<JoinHandle<()>> {
    let failed = |why: &dyn core::fmt::Display| {
        EngineError::Bootstrap(format!("cannot install signal handlers: {why}"))
    };
    let runtime = tokio::runtime::Handle::try_current().map_err(|error| failed(&error))?;

    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut interrupt = signal(SignalKind::interrupt()).map_err(|error| failed(&error))?;
        let mut terminate = signal(SignalKind::terminate()).map_err(|error| failed(&error))?;
        Ok(runtime.spawn(async move {
            let received = tokio::select! {
                _ = interrupt.recv() => "SIGINT",
                _ = terminate.recv() => "SIGTERM",
                () = shutdown.wait() => return,
            };
            tracing::info!(signal = received, "shutdown requested");
            shutdown.trigger();
        }))
    }
    #[cfg(not(unix))]
    {
        Ok(runtime.spawn(async move {
            tokio::select! {
                result = tokio::signal::ctrl_c() => match result {
                    Ok(()) => tracing::info!(signal = "ctrl-c", "shutdown requested"),
                    Err(error) => {
                        tracing::error!(%error, "cannot listen for ctrl-c; shutting down");
                    }
                },
                () = shutdown.wait() => return,
            }
            shutdown.trigger();
        }))
    }
}

/// An ordered list of stages to stop one at a time. See the
/// [module documentation](self).
///
/// Each stage has a [`Shutdown`] of its own, which the tasks of the
/// stage are registered with and listen to. The stages are not
/// children of anything: nothing but [`run`](Self::run), or a task of
/// the stage itself, triggers them, so nothing can stop them out of
/// order.
#[derive(Clone, Debug)]
pub struct ShutdownPlan {
    stages: Vec<(String, Shutdown)>,
}

impl ShutdownPlan {
    /// A plan that stops `stages` in the order given.
    ///
    /// # Errors
    ///
    /// [`EngineError::Config`] if a name is empty or given twice.
    pub fn new<S: Into<String>>(stages: impl IntoIterator<Item = S>) -> Result<Self> {
        let stages: Vec<(String, Shutdown)> = stages
            .into_iter()
            .map(|name| (name.into(), Shutdown::new()))
            .collect();
        let mut seen = BTreeSet::new();
        for (name, _) in &stages {
            if name.is_empty() {
                return Err(EngineError::Config(
                    "shutdown plan: a stage needs a name".into(),
                ));
            }
            if !seen.insert(name.as_str()) {
                return Err(EngineError::Config(format!(
                    "shutdown plan: stage {name:?} is listed twice"
                )));
            }
        }
        Ok(Self { stages })
    }

    /// The plan of the engine: the stages of [`ENGINE_STAGES`].
    #[must_use]
    pub fn engine() -> Self {
        Self {
            stages: ENGINE_STAGES
                .iter()
                .map(|name| ((*name).to_owned(), Shutdown::new()))
                .collect(),
        }
    }

    /// The `Shutdown` of the stage called `name`, if there is one.
    #[must_use]
    pub fn stage(&self, name: &str) -> Option<&Shutdown> {
        self.stages
            .iter()
            .find(|(stage, _)| stage == name)
            .map(|(_, shutdown)| shutdown)
    }

    /// The names of the stages, in the order they stop.
    pub fn stage_names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.stages.iter().map(|(name, _)| name.as_str())
    }

    /// Aborts the tasks of every stage, as [`Shutdown::abort_all`]
    /// does, and triggers none: nothing is stopped in order and
    /// nothing a stage does on its signal is done. Returns how many
    /// tasks there were.
    pub async fn abort(&self) -> usize {
        // All of them first, so that none sees another go.
        let mut count = 0;
        for (_, shutdown) in &self.stages {
            for (_, task) in shutdown.lock().iter() {
                task.abort();
            }
        }
        for (_, shutdown) in &self.stages {
            count += shutdown.abort_all().await;
        }
        count
    }

    /// Stops the stages in order: triggers a stage, waits for its
    /// tasks as [`Shutdown::join_all`] does, and only then goes on to
    /// the next.
    ///
    /// `grace` is the budget of the whole plan, not of each stage: a
    /// stage gets what the stages before it left, and once nothing is
    /// left the remaining stages are triggered and whatever of theirs
    /// has not ended at once is aborted.
    ///
    /// The report names each task as `stage/task`, in the order of the
    /// stages.
    pub async fn run(&self, grace: DurationMs) -> ShutdownReport {
        let deadline = deadline_after(grace);
        let mut report = ShutdownReport::default();
        for (stage, shutdown) in &self.stages {
            shutdown.trigger();
            let of_stage = shutdown.join_until(deadline).await;
            let named =
                |tasks: Vec<String>| tasks.into_iter().map(move |task| format!("{stage}/{task}"));
            report.joined.extend(named(of_stage.joined));
            report.timed_out.extend(named(of_stage.timed_out));
        }
        report
    }
}
