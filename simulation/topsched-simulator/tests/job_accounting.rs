//! Exact accounting: over 10 000 random job histories, every
//! GPU-millisecond a job held is accounted for, exactly, with no
//! exception.
//!
//! A history is a job and what happens to it: it is placed, runs,
//! writes its checkpoints, fails and is bound again, is asked to
//! checkpoint and released, is resized, is placed anew — at random
//! times, at random speeds, on random numbers of GPUs, with random
//! costs — until its work is done and its allocation released. The
//! events the job model schedules are kept in a queue and processed in
//! time, the stale ones passed over by their generation, as the world
//! will do it.
//!
//! After every step of every history:
//!
//! * `allocated = useful + lost + overhead + slowdown`, exactly;
//! * `allocated` is what the test counted itself: the GPUs the job
//!   held, times how long;
//! * and, for the histories short enough to do it, the whole state is
//!   what a **reference model that ticks every millisecond** has: a
//!   job model written the plain way — no closed forms, no carried
//!   fractions, nothing lazy — which is what the lazy one must agree
//!   with.
//!
//! The events are held to the reference too: a job's end must come in
//! the very millisecond its work is done, a checkpoint in the very
//! millisecond it is due, and neither a millisecond late.

use std::sync::{Mutex, OnceLock};

use topsched_simulator::events::SimEvent;
use topsched_simulator::topsched_core::cycle::Signal;
use topsched_simulator::topsched_core::model::constraints::SparePolicy;
use topsched_simulator::topsched_core::model::ids::{AllocationId, DurationMs, GpuId};
use topsched_simulator::topsched_core::model::shape::ParallelismShape;
use topsched_simulator::topsched_core::model::workload::{
    LifecyclePolicy, RoleSet, Workload, WorkloadKind,
};
use topsched_simulator::topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, WorkloadFactory,
};
use topsched_simulator::workload::jobs::{
    Held, InferenceRuntime, JobAccounting, JobEffect, JobModelConfig, JobPhase, JobState, Step,
    UNBOUNDED,
};
use topsched_testkit::harness::{Failure, PropertyRun};
use topsched_testkit::{Rng, Seed};

/// The histories.
const HISTORIES: u64 = 10_000;

/// One history in four is short enough to tick through.
const TICKED_EVERY: u64 = 4;

// ---------------------------------------------------------------------
// The reference: a job that ticks
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Then {
    Run,
    Restore,
    Pause,
}

/// The job model, the plain way: one millisecond at a time.
#[derive(Clone, Debug)]
struct Ticking {
    config: JobModelConfig,
    stateless: bool,
    target: u64,
    phase: JobPhase,
    held: bool,
    gpus: u64,
    speed: u64,
    /// The milliseconds left of a timed phase.
    left: u64,
    then: Then,
    progress: u64,
    last_checkpoint: u64,
    /// Ten-thousandths of a millisecond of progress, not yet one.
    fraction: u64,
    /// GPU-milliseconds of progress since the last checkpoint.
    unsaved: u64,
    accounting: JobAccounting,
    now: u64,
}

impl Ticking {
    fn new(config: JobModelConfig, stateless: bool, target: u64) -> Self {
        Self {
            config,
            stateless,
            target,
            phase: JobPhase::Waiting,
            held: false,
            gpus: 0,
            speed: 10_000,
            left: 0,
            then: Then::Run,
            progress: 0,
            last_checkpoint: 0,
            fraction: 0,
            unsaved: 0,
            accounting: JobAccounting::default(),
            now: 0,
        }
    }

    fn timed(&self) -> bool {
        matches!(
            self.phase,
            JobPhase::Starting | JobPhase::Checkpointing | JobPhase::Restoring
        )
    }

    /// Ends the timed phases that have no time left.
    fn settle(&mut self) {
        while self.held && self.timed() && self.left == 0 {
            if self.phase == JobPhase::Checkpointing {
                self.last_checkpoint = self.progress;
                self.unsaved = 0;
            }
            match self.then {
                Then::Run => self.phase = JobPhase::Running,
                Then::Pause => self.phase = JobPhase::Paused,
                Then::Restore => {
                    self.phase = JobPhase::Restoring;
                    self.left = self.config.restore_cost_ms;
                    self.then = Then::Run;
                }
            }
        }
    }

    /// One millisecond.
    fn tick(&mut self) {
        self.settle();
        if self.held {
            self.accounting.allocated += self.gpus;
            if self.timed() {
                self.accounting.overhead += self.gpus;
                self.left -= 1;
            } else if self.phase == JobPhase::Running {
                self.fraction += self.speed;
                if self.progress < self.target && self.fraction >= 10_000 {
                    self.fraction -= 10_000;
                    self.progress += 1;
                    self.accounting.useful += self.gpus;
                    if self.stateless {
                        self.last_checkpoint = self.progress;
                    } else {
                        self.unsaved += self.gpus;
                    }
                } else {
                    if self.progress >= self.target {
                        self.fraction = 0;
                    }
                    self.accounting.slowdown += self.gpus;
                }
            } else {
                self.accounting.overhead += self.gpus;
            }
        }
        self.now += 1;
        self.settle();
    }

    fn run_to(&mut self, to: u64) {
        while self.now < to {
            self.tick();
        }
        self.settle();
    }

    fn roll_back(&mut self) {
        self.accounting.useful -= self.unsaved;
        self.accounting.lost += self.unsaved;
        self.unsaved = 0;
        self.progress = self.last_checkpoint;
        self.fraction = 0;
    }

    fn started(&mut self, gpus: u32, speed: u32) {
        self.held = true;
        self.gpus = u64::from(gpus);
        self.speed = u64::from(speed);
        self.phase = JobPhase::Starting;
        self.left = self.config.startup_ms;
        self.then = if !self.stateless && self.last_checkpoint > 0 {
            Then::Restore
        } else {
            Then::Run
        };
        self.settle();
    }

    fn checkpoint(&mut self) {
        self.phase = JobPhase::Checkpointing;
        self.left = self.config.checkpoint_cost_ms;
        self.then = Then::Run;
        self.settle();
    }

    fn failure(&mut self) {
        if self.phase != JobPhase::Done {
            self.roll_back();
            self.phase = JobPhase::Failed;
        }
    }

    fn rebound(&mut self, speed: u32) {
        self.speed = u64::from(speed);
        self.phase = JobPhase::Restoring;
        self.left = self.config.restore_cost_ms;
        self.then = Then::Run;
        self.settle();
    }

    fn checkpoint_requested(&mut self) {
        match self.phase {
            JobPhase::Running if self.progress > self.last_checkpoint => {
                self.phase = JobPhase::Checkpointing;
                self.left = self.config.checkpoint_cost_ms;
                self.then = Then::Pause;
            }
            JobPhase::Checkpointing => self.then = Then::Pause,
            _ => self.phase = JobPhase::Paused,
        }
        self.settle();
    }

    fn released(&mut self) {
        if self.phase != JobPhase::Done {
            self.roll_back();
            self.phase = JobPhase::Paused;
        }
        self.held = false;
        self.gpus = 0;
    }

    fn resized(&mut self, gpus: u32, speed: u32) {
        self.gpus = u64::from(gpus);
        self.speed = u64::from(speed);
    }

    fn end(&mut self) {
        self.phase = JobPhase::Done;
        self.last_checkpoint = self.progress;
        self.unsaved = 0;
    }

    /// Whether the job runs and its work is done.
    fn work_done(&self) -> bool {
        self.phase == JobPhase::Running && self.progress >= self.target
    }

    /// Whether the job runs and a checkpoint is due.
    fn checkpoint_due(&self) -> bool {
        let every = self.config.checkpoint_every_ms;
        self.phase == JobPhase::Running
            && !self.stateless
            && every > 0
            && self.progress - self.last_checkpoint >= every
    }
}

// ---------------------------------------------------------------------
// A history
// ---------------------------------------------------------------------

/// What the histories did, counted.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    histories: u64,
    ticked: u64,
    done: u64,
    steps: u64,
    checks: u64,
    starts: u64,
    checkpoints: u64,
    failures: u64,
    rebinds: u64,
    requests: u64,
    releases: u64,
    resizes: u64,
    ends: u64,
    stale: u64,
    refused: u64,
    ticks: u64,
    all: JobAccounting,
}

fn bundle() -> &'static BootstrapBundle {
    static BUNDLE: OnceLock<BootstrapBundle> = OnceLock::new();
    BUNDLE.get_or_init(|| BootstrapBundle::standard(ClusterPreset::HgxSu))
}

/// A workload that expects to run for `runtime`: a gang, or a service.
fn workload(seed: Seed, service: bool, runtime: Option<u64>) -> Workload {
    let mut factory = WorkloadFactory::new(bundle(), seed.get());
    let runtime = runtime.map(DurationMs::from_millis);
    if service {
        let shape = ParallelismShape::new(2, 1, 1, 1, 1).unwrap();
        let servers = RoleSet::new("server", 2, 2, Some(shape), None).unwrap();
        let lifecycle = LifecyclePolicy::new(
            true,
            DurationMs::from_millis(1_000),
            Some(1),
            Some(4),
            runtime,
        )
        .unwrap();
        factory
            .custom(
                WorkloadKind::Inference,
                servers,
                SparePolicy::NONE,
                lifecycle,
            )
            .unwrap()
    } else {
        factory.training(4, 2, 1, runtime).unwrap()
    }
}

struct History<'a> {
    rng: &'a mut Rng,
    job: JobState,
    reference: Option<Ticking>,
    pending: Vec<(u64, SimEvent)>,
    now: u64,
    /// The GPUs the job holds, as the test knows it.
    gpus: u64,
    /// The GPU-milliseconds held, as the test counts them.
    wall: u64,
    allocations: u32,
    /// How far ahead things happen.
    span: u64,
    least_speed: u32,
    tally: Tally,
}

impl History<'_> {
    fn speed(&mut self) -> u32 {
        let least = self.least_speed;
        match self.rng.below(7) {
            0 | 1 => 10_000,
            2 => 9_999,
            3 => 7_500,
            4 => 3_333.max(least),
            5 => least,
            _ => self.rng.range_inclusive_u32(least, 10_000),
        }
    }

    fn held(&mut self) -> Held {
        self.allocations += 1;
        Held {
            allocation: AllocationId::new(format!("job-c{}", self.allocations)).unwrap(),
            gpus: self.rng.range_inclusive_u32(1, 64),
        }
    }

    /// Moves the time on to `to`, counting what is held meanwhile.
    fn move_to(&mut self, to: u64) {
        self.wall += self.gpus * (to - self.now);
        self.now = to;
        if let Some(reference) = &mut self.reference {
            self.tally.ticks += to - reference.now;
            reference.run_to(to);
        }
    }

    fn take(&mut self, step: Step) {
        self.job = step.state;
        self.pending.extend(step.schedule);
        self.tally.steps += 1;
    }

    /// Holds the job to the rule, to the test's own count, and to the
    /// reference.
    fn check(&mut self) -> Result<(), String> {
        let mut job = self.job.clone();
        job.advance(self.now).map_err(|error| error.to_string())?;
        let accounting = *job.accounting();
        self.tally.checks += 1;
        if !accounting.is_conserved() {
            return Err(format!(
                "at {} ms the rule is broken: {accounting:?}",
                self.now
            ));
        }
        if accounting.allocated != self.wall {
            return Err(format!(
                "at {} ms {} GPU-ms are allocated, and {} were held",
                self.now, accounting.allocated, self.wall
            ));
        }
        if u64::from(job.gpus()) != self.gpus || job.allocation().is_some() != (self.gpus > 0) {
            return Err(format!(
                "at {} ms the job holds {} GPUs",
                self.now,
                job.gpus()
            ));
        }
        if job.progress_ms() > job.target_ms() || job.last_checkpoint_ms() > job.progress_ms() {
            return Err(format!("at {} ms: {job:?}", self.now));
        }
        if let Some(reference) = &self.reference {
            let same = reference.phase == job.phase()
                && reference.progress == job.progress_ms()
                && reference.last_checkpoint == job.last_checkpoint_ms()
                && reference.accounting == accounting
                && reference.gpus == u64::from(job.gpus());
            if !same {
                return Err(format!(
                    "at {} ms the job and the reference differ:\n  job {job:?}\n  reference \
                     {reference:?}",
                    self.now
                ));
            }
        }
        Ok(())
    }

    /// The job as it is at `at`.
    fn view(&self, at: u64) -> JobState {
        let mut job = self.job.clone();
        job.advance(at).expect("time does not go back");
        job
    }

    /// Something happens to the job at `at`, from outside.
    fn disturb(&mut self, at: u64) -> Result<bool, String> {
        self.move_to(at);
        let view = self.view(at);
        let refused = |what: &str| format!("at {at} ms {what} was refused: {view:?}");
        if view.allocation().is_none() {
            // Nothing can happen to a job that holds nothing but a start.
            for step in [
                view.on_failure(at, GpuId::new(0)),
                view.on_released(at),
                view.on_checkpoint_requested(at),
                view.on_rebound(at, 10_000),
                view.on_end(at),
                view.on_checkpoint(at),
                view.on_resized(at, 2, 10_000),
            ] {
                if step.is_ok() {
                    return Err(format!("at {at} ms a job on no allocation took a step"));
                }
                self.tally.refused += 1;
            }
            let (held, speed) = (self.held(), self.speed());
            let step = self
                .job
                .on_started(at, &held, speed)
                .map_err(|_| refused("a start"))?;
            self.gpus = u64::from(held.gpus);
            if let Some(reference) = &mut self.reference {
                reference.started(held.gpus, speed);
            }
            self.tally.starts += 1;
            self.take(step);
            return Ok(false);
        }
        // A job that holds an allocation cannot be started.
        let held = self.held();
        if view.on_started(at, &held, 10_000).is_ok() {
            return Err(format!("at {at} ms a job on an allocation was started"));
        }
        self.tally.refused += 1;
        if view.phase() == JobPhase::Done {
            let step = self.job.on_released(at).map_err(|_| refused("a release"))?;
            self.gpus = 0;
            if let Some(reference) = &mut self.reference {
                reference.released();
            }
            self.tally.releases += 1;
            self.take(step);
            return Ok(true);
        }
        let waits = matches!(view.phase(), JobPhase::Failed | JobPhase::Paused);
        let choice = self.rng.below(if waits { 13 } else { 9 });
        match choice {
            0..=2 => {
                let gpu = GpuId::new(self.rng.below(64) as u32);
                let step = self
                    .job
                    .on_failure(at, gpu)
                    .map_err(|_| refused("a failure"))?;
                let asks = matches!(
                    &step.effect,
                    Some(JobEffect::SpareSwap { failed_gpu, allocation })
                        if *failed_gpu == gpu && Some(allocation) == view.allocation()
                );
                if !asks || step.state.generation() != view.generation() + 1 {
                    return Err(format!("at {at} ms a failure gave {step:?}"));
                }
                if let Some(reference) = &mut self.reference {
                    reference.failure();
                }
                self.tally.failures += 1;
                self.take(step);
            }
            3 | 4 => {
                let step = self
                    .job
                    .on_checkpoint_requested(at)
                    .map_err(|_| refused("a checkpoint request"))?;
                let acknowledged = matches!(
                    &step.schedule[..],
                    [(when, SimEvent::AgentSignal { signal: Signal::CheckpointAck { .. }, .. })]
                        if *when >= at
                );
                if !acknowledged {
                    return Err(format!("at {at} ms a checkpoint request gave {step:?}"));
                }
                if let Some(reference) = &mut self.reference {
                    reference.checkpoint_requested();
                }
                self.tally.requests += 1;
                self.take(step);
            }
            5 => {
                let step = self.job.on_released(at).map_err(|_| refused("a release"))?;
                self.gpus = 0;
                if let Some(reference) = &mut self.reference {
                    reference.released();
                }
                self.tally.releases += 1;
                self.take(step);
            }
            6 => {
                let (gpus, speed) = (self.rng.range_inclusive_u32(1, 64), self.speed());
                let step = self
                    .job
                    .on_resized(at, gpus, speed)
                    .map_err(|_| refused("a resize"))?;
                self.gpus = u64::from(gpus);
                if let Some(reference) = &mut self.reference {
                    reference.resized(gpus, speed);
                }
                self.tally.resizes += 1;
                self.take(step);
            }
            7 | 8 => {
                // Nothing happens: the job is only looked at. A job
                // that neither failed nor was stopped cannot be bound
                // again.
                if !waits {
                    if view.on_rebound(at, 10_000).is_ok() {
                        return Err(format!("at {at} ms a job that runs was bound again"));
                    }
                    self.tally.refused += 1;
                }
                self.job = view;
            }
            _ => {
                let speed = self.speed();
                let step = self
                    .job
                    .on_rebound(at, speed)
                    .map_err(|_| refused("a rebind"))?;
                if let Some(reference) = &mut self.reference {
                    reference.rebound(speed);
                }
                self.tally.rebinds += 1;
                self.take(step);
            }
        }
        Ok(false)
    }

    /// The next event of the job's own, if one is due: the stale ones
    /// are passed over.
    fn next_event(&mut self) -> Option<(u64, SimEvent)> {
        let generation = self.job.generation();
        let before = self.pending.len();
        self.pending
            .retain(|(_, event)| event.generation() == Some(generation));
        self.tally.stale += (before - self.pending.len()) as u64;
        let earliest = self
            .pending
            .iter()
            .enumerate()
            .min_by_key(|(_, (at, event))| (*at, event.class()))
            .map(|(index, _)| index)?;
        Some(self.pending.swap_remove(earliest))
    }

    /// An event the job scheduled comes due.
    fn process(&mut self, at: u64, event: &SimEvent) -> Result<(), String> {
        // A millisecond earlier it must not have been due.
        let early = at.checked_sub(1).filter(|before| *before >= self.now);
        let mut before = self.reference.clone();
        if let (Some(before), Some(early)) = (&mut before, early) {
            before.run_to(early);
        }
        let before = before.filter(|_| early.is_some());
        self.move_to(at);
        match event {
            SimEvent::Checkpoint { .. } => {
                if at > 0 && self.job.on_checkpoint(at - 1).is_ok() {
                    return Err(format!("the checkpoint at {at} ms was due before"));
                }
                if let Some(reference) = &self.reference {
                    if !reference.checkpoint_due() || before.is_some_and(|b| b.checkpoint_due()) {
                        return Err(format!(
                            "a checkpoint came at {at} ms, and by the reference it is due \
                             otherwise: {reference:?}"
                        ));
                    }
                }
                let step = self
                    .job
                    .on_checkpoint(at)
                    .map_err(|error| format!("the checkpoint at {at} ms: {error}"))?;
                if let Some(reference) = &mut self.reference {
                    reference.checkpoint();
                }
                self.tally.checkpoints += 1;
                self.take(step);
            }
            SimEvent::JobEnd { .. } => {
                if at > 0 && self.job.on_end(at - 1).is_ok() {
                    return Err(format!("the end at {at} ms was due before"));
                }
                if let Some(reference) = &self.reference {
                    if !reference.work_done() || before.is_some_and(|b| b.work_done()) {
                        return Err(format!(
                            "the end came at {at} ms, and by the reference the work is done \
                             otherwise: {reference:?}"
                        ));
                    }
                }
                let step = self
                    .job
                    .on_end(at)
                    .map_err(|error| format!("the end at {at} ms: {error}"))?;
                let finished = matches!(
                    &step.effect,
                    Some(JobEffect::Finished(finished)) if finished.at_ms == at
                );
                if !finished || step.state.phase() != JobPhase::Done {
                    return Err(format!("the end at {at} ms gave {step:?}"));
                }
                if let Some(reference) = &mut self.reference {
                    reference.end();
                }
                self.tally.ends += 1;
                self.take(step);
            }
            SimEvent::AgentSignal { .. } => {
                // The acknowledgement: the checkpoint is written, and
                // all the job did is kept. (It is Paused, unless it had
                // nothing to write and was bound again that very
                // millisecond.)
                let view = self.view(at);
                if view.phase() == JobPhase::Checkpointing
                    || view.progress_ms() != view.last_checkpoint_ms()
                {
                    return Err(format!(
                        "a checkpoint was acknowledged at {at} ms: {view:?}"
                    ));
                }
                self.job = view;
            }
            other => return Err(format!("the job scheduled {other:?}")),
        }
        Ok(())
    }

    /// Runs the history to its end.
    fn run(&mut self, mut disturbances: u64) -> Result<(), String> {
        for _ in 0..100_000 {
            let next = self.next_event();
            let ahead = self.now + self.rng.below(self.span);
            let due = next.as_ref().map(|(at, _)| *at);
            let finished = if disturbances > 0
                && self.rng.bernoulli_bp(5_000)
                && due.is_none_or(|due| ahead <= due)
            {
                // Before the event, or at its very millisecond: what
                // comes from outside goes first.
                disturbances -= 1;
                self.pending.extend(next);
                self.disturb(ahead)?
            } else if let Some((at, event)) = next {
                self.process(at, &event)?;
                false
            } else {
                // Nothing is scheduled: the job waits for the world.
                let view = self.view(self.now);
                match (view.allocation().is_some(), view.phase()) {
                    (true, JobPhase::Starting | JobPhase::Checkpointing | JobPhase::Restoring) => {
                        self.move_to(ahead + 1);
                        false
                    }
                    (true, JobPhase::Running) => {
                        // It runs with no end in sight: a service, let
                        // go by the horizon.
                        if view.target_ms() != UNBOUNDED {
                            return Err(format!("a job runs with no end scheduled: {view:?}"));
                        }
                        self.move_to(ahead);
                        let step = self
                            .job
                            .on_released(ahead)
                            .map_err(|error| error.to_string())?;
                        self.gpus = 0;
                        if let Some(reference) = &mut self.reference {
                            reference.released();
                        }
                        self.tally.releases += 1;
                        self.take(step);
                        true
                    }
                    // Placed, bound again or released: one of the
                    // things that may happen to it does.
                    _ => {
                        disturbances += 1;
                        false
                    }
                }
            };
            self.check()?;
            if finished {
                let job = self.view(self.now);
                let done = job.phase() == JobPhase::Done;
                if done && job.progress_ms() != job.target_ms() {
                    return Err(format!("done with its work undone: {job:?}"));
                }
                if done && job.accounting().useful == 0 {
                    return Err(format!("done, and nothing useful: {job:?}"));
                }
                self.tally.done += u64::from(done);
                self.tally.all = self.tally.all.plus(job.accounting());
                return Ok(());
            }
        }
        Err("the history did not end".to_owned())
    }
}

/// One history, from its seed.
fn history(seed: Seed, rng: &mut Rng) -> Result<Tally, String> {
    let ticked = seed.get().is_multiple_of(TICKED_EVERY);
    // Short histories are in milliseconds what long ones are in
    // seconds.
    let scale = if ticked { 1 } else { 1_000 };
    let every = match rng.below(4) {
        0 => 0,
        1 => 1 + rng.below(40),
        _ => 1 + rng.below(600),
    };
    let config = JobModelConfig {
        comm_share_bp: 3_000,
        checkpoint_every_ms: every * scale,
        checkpoint_cost_ms: rng.below(60) * scale * rng.below(2),
        restore_cost_ms: rng.below(120) * scale * rng.below(2),
        startup_ms: rng.below(50) * scale * rng.below(3).min(1),
        inference_runtime: if rng.bernoulli_bp(5_000) {
            InferenceRuntime::Expected
        } else {
            InferenceRuntime::Unbounded
        },
    };
    let service = rng.bernoulli_bp(1_500);
    let runtime = if service && rng.bernoulli_bp(3_000) {
        None
    } else {
        Some((1 + rng.below(3_000)) * scale)
    };
    let workload = workload(seed, service, runtime);
    let job = JobState::new(&workload, &config);
    let unbounded =
        runtime.is_none() || (service && config.inference_runtime == InferenceRuntime::Unbounded);
    if (job.target_ms() == UNBOUNDED) != unbounded || job.is_stateless() != service {
        return Err(format!("the job is not its workload's: {job:?}"));
    }
    let reference = ticked.then(|| Ticking::new(config, service, job.target_ms()));
    let disturbances = rng.below(14);
    let mut history = History {
        span: 400 * scale,
        // A job that is ticked through must get somewhere.
        least_speed: if ticked { 2_000 } else { 1 },
        rng,
        job,
        reference,
        pending: Vec::new(),
        now: rng_start(seed),
        gpus: 0,
        wall: 0,
        allocations: 0,
        tally: Tally::default(),
    };
    if let Some(reference) = &mut history.reference {
        reference.now = history.now;
    }
    history
        .job
        .advance(history.now)
        .map_err(|error| error.to_string())?;
    history.run(disturbances)?;
    history.tally.histories = 1;
    history.tally.ticked = u64::from(ticked);
    Ok(history.tally)
}

/// When a history begins: not always at zero.
fn rng_start(seed: Seed) -> u64 {
    (seed.get() % 7) * 1_000
}

#[test]
fn ten_thousand_job_histories_account_for_every_gpu_millisecond() {
    let total = Mutex::new(Tally::default());
    let report = PropertyRun::new("topsched-simulator", "ten_thousand_job_histories")
        .seeds(HISTORIES)
        .try_run(|seed, rng| {
            let tally = history(seed, rng).map_err(Failure::because)?;
            let mut total = total.lock().unwrap();
            let all = total.all.plus(&tally.all);
            macro_rules! add {
                ($($field:ident),*) => { $(total.$field += tally.$field;)* };
            }
            add!(
                histories,
                ticked,
                done,
                steps,
                checks,
                starts,
                checkpoints,
                failures,
                rebinds,
                requests,
                releases,
                resizes,
                ends,
                stale,
                refused,
                ticks
            );
            total.all = all;
            Ok(())
        });
    let total = total.into_inner().unwrap();
    println!(
        "accounting: {} histories ({} against the ticking reference, {} ms ticked), {} ran to \
         their end; {} steps: {} starts, {} checkpoints, {} failures, {} rebinds, {} checkpoint \
         requests, {} releases, {} resizes, {} ends; {} stale events passed over, {} steps that \
         cannot be taken refused; the rule checked {} times, {} exceptions",
        total.histories,
        total.ticked,
        total.ticks,
        total.done,
        total.steps,
        total.starts,
        total.checkpoints,
        total.failures,
        total.rebinds,
        total.requests,
        total.releases,
        total.resizes,
        total.ends,
        total.stale,
        total.refused,
        total.checks,
        report.failures.len(),
    );
    let all = total.all;
    println!(
        "accounting: in all, {} GPU-ms allocated = {} useful + {} lost + {} overhead + {} \
         slowdown",
        all.allocated, all.useful, all.lost, all.overhead, all.slowdown
    );
    assert!(report.passed(), "{}", report.summary());
    assert_eq!(total.histories, HISTORIES);
    assert_eq!(total.ticked, HISTORIES / TICKED_EVERY);
    // The histories did what histories do, every kind of step often.
    assert!(all.is_conserved());
    for (what, count) in [
        ("starts", total.starts),
        ("checkpoints", total.checkpoints),
        ("failures", total.failures),
        ("rebinds", total.rebinds),
        ("requests", total.requests),
        ("releases", total.releases),
        ("resizes", total.resizes),
        ("ends", total.ends),
        ("stale events", total.stale),
    ] {
        assert!(count >= 2_000, "only {count} {what}");
    }
    assert!(
        total.done >= HISTORIES / 2,
        "{} ran to their end",
        total.done
    );
    for part in [all.useful, all.lost, all.overhead, all.slowdown] {
        assert!(part > 0);
    }
}

/// The reference is not blind: a job model that loses a millisecond is
/// caught by it.
#[test]
fn the_reference_catches_a_model_that_is_off_by_one() {
    let config = JobModelConfig {
        checkpoint_every_ms: 100,
        checkpoint_cost_ms: 7,
        restore_cost_ms: 11,
        startup_ms: 5,
        ..JobModelConfig::default()
    };
    let job = JobState::new(&workload(Seed::new(1), false, Some(1_000)), &config);
    let held = Held {
        allocation: AllocationId::new("job-c1").unwrap(),
        gpus: 3,
    };
    let started = job.on_started(0, &held, 6_667).unwrap();
    let mut reference = Ticking::new(config, false, 1_000);
    reference.started(3, 6_667);
    // The first checkpoint, by the job's own schedule.
    let (due, _) = started
        .schedule
        .iter()
        .find(|(_, event)| matches!(event, SimEvent::Checkpoint { .. }))
        .unwrap();
    reference.run_to(*due - 1);
    assert!(
        !reference.checkpoint_due(),
        "a millisecond early it is not due"
    );
    reference.run_to(*due);
    assert!(reference.checkpoint_due());
    let mut job = started.state;
    job.advance(*due).unwrap();
    assert_eq!(*job.accounting(), reference.accounting);
    // A model one millisecond of progress off differs.
    let mut off = reference.clone();
    off.tick();
    assert_ne!(off.accounting, *job.accounting());
}
