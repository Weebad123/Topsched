//! Soak: the runtime layer under load that goes on.
//!
//! * **Stepped**: a stepped runtime on the 20 480-GPU cluster with an
//!   agent, and a stream of gangs that keeps a steady number of them
//!   in the system, until 100 000 workloads have finished. Every
//!   thousand steps the invariants are checked on the store and the
//!   store's key count, the size of its snapshot and the p99 of a
//!   step are taken down. At the end nothing has grown: the key count
//!   is within 5 % of its median over the second half of the run.
//! * **Live**: a live runtime on one HGX scalable unit for ten minutes
//!   of real time, with twenty clients that hand in work and read. The
//!   p99 of an API call and the errors are taken down minute by
//!   minute, and the memory of the process, from `/proc/self/statm`.
//!
//! # Housekeeping
//!
//! Nothing in the runtime layer removes the record of a workload that
//! has ended, or compacts the history the store keeps of every key.
//! Left alone, a store that 100 000 workloads have passed through
//! holds 100 000 records and every version of everything. Both soaks
//! therefore do what an operator's housekeeping job would: they delete
//! the records of workloads that have ended and that no allocation
//! refers to any more, and compact the store, as they go. What is
//! measured is that nothing *else* is left behind.
//!
//! # Sizes
//!
//! The sizes are the full ones unless the environment says otherwise:
//! `TOPSCHED_SOAK_WORKLOADS` (100 000) and `TOPSCHED_SOAK_SECS` (600).
//! The stepped soak takes long in an unoptimised build: run it with
//! `--release`, or with fewer workloads.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{assert_invariants, Stored};
use topsched_runtime::api::service::WorkloadFilters;
use topsched_runtime::core::cycle::rng::{DetRng, SplitMix64};
use topsched_runtime::embedded::{
    AgentBehaviour, DelayRange, Event, LiveConfig, LiveRuntime, SteppedRuntime,
};
use topsched_runtime::prelude::*;
use topsched_runtime::store::keys::ROOT;
use topsched_runtime::store::{Op, TxnRequest};
use topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, TenancyPreset, WorkloadFactory, WorkloadMix,
};

fn from_env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(default)
}

/// A policy that keeps an allocation that has ended for ten seconds.
fn policy() -> PolicyConfig {
    PolicyConfig {
        retain_terminal_for: DurationMs::from_millis(10_000),
        ..PolicyConfig::default()
    }
}

/// An agent that is quick, and whose fabric fails one time in a
/// hundred.
fn agent(seed: u64) -> AgentBehaviour {
    AgentBehaviour {
        fabric_delay_ms: DelayRange::new(50, 250),
        bind_delay_ms: DelayRange::new(20, 100),
        start_delay_ms: DelayRange::new(50, 250),
        fabric_failure_bp: 100,
        runtime_from_workload: true,
        checkpoint_ack_delay_ms: DelayRange::new(50, 200),
        release_delay_ms: DelayRange::new(20, 100),
        seed,
    }
}

// ---------------------------------------------------------------------
// Housekeeping and measuring
// ---------------------------------------------------------------------

/// How many keys the store holds.
fn key_count(store: &dyn KvStore) -> u64 {
    let at = store.current_revision();
    let mut count = 0;
    let mut after: Option<Vec<u8>> = None;
    loop {
        let page = store
            .range(ROOT.as_bytes(), Some(at), after.as_deref(), 1_000)
            .expect("the store is read");
        count += page.kvs.len() as u64;
        after = page.kvs.last().map(|kv| kv.key.clone());
        if !page.more || after.is_none() {
            return count;
        }
    }
}

/// Deletes the records of `ended` workloads, and compacts the store up
/// to `seen`: what an operator's housekeeping does.
fn housekeep(store: &dyn KvStore, ended: &[WorkloadId], seen: Revision) {
    for some in ended.chunks(500) {
        let deletes: Vec<Op> = some
            .iter()
            .map(|id| Op::delete(Key::workload(id).to_bytes()))
            .collect();
        store
            .txn(TxnRequest::when([]).then(deletes))
            .expect("the records are deleted");
    }
    if seen > store.compacted_revision() {
        store.compact(seen).expect("the store is compacted");
    }
}

/// The value at the `percent`th hundredth of `values`.
fn percentile<T: Copy + Ord>(values: &[T], percent: usize) -> T {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[(sorted.len() - 1) * percent / 100]
}

fn median(values: &[u64]) -> u64 {
    percentile(values, 50)
}

/// What is taken down at a checkpoint of the stepped soak.
#[derive(Clone, Copy, Debug)]
struct Checkpoint {
    step: u64,
    finished: u64,
    keys: u64,
    snapshot_bytes: u64,
    p99_step: Duration,
}

// ---------------------------------------------------------------------
// Stepped
// ---------------------------------------------------------------------

#[test]
fn a_hundred_thousand_workloads_pass_through_20_480_gpus_and_leave_nothing_behind() {
    /// How many GPUs' worth of workloads the stream keeps in the
    /// system: some two hundred gangs.
    const IN_SYSTEM_GPUS: u64 = 3_400;
    /// How far the clock moves between two steps.
    const STEP_MS: u64 = 500;
    /// How often the housekeeping is done, in steps.
    const HOUSEKEEP_EVERY: u64 = 20;

    let target = from_env("TOPSCHED_SOAK_WORKLOADS", 100_000);
    // Every thousand steps, as long as the run is long enough to have
    // several thousands.
    let check_every = if target >= 20_000 {
        1_000
    } else {
        (target / 16).clamp(20, 1_000)
    };
    let bundle = BootstrapBundle::new(ClusterPreset::HgxLarge, TenancyPreset::Standard, policy());
    let mut factory = WorkloadFactory::new(&bundle, 20_480);
    let mut runtime =
        SteppedRuntime::new(bundle, EngineConfig::default(), Some(agent(20_480))).unwrap();
    assert_eq!(runtime.engine().mirror().topology.gpu_count(), 20_480);

    // Gangs of four to 64 GPUs that run three to nine seconds, in
    // every queue and class.
    let mix = WorkloadMix {
        training: 1,
        inference: 0,
        sizes: vec![(4, 2), (8, 3), (16, 3), (32, 1), (64, 1)],
        priorities: [2, 6, 2],
        runtime_ms: (3_000, 9_000),
    };

    let started = Instant::now();
    // The workloads in the system: when each was handed in, how long
    // it expects to run, and how many GPUs it asks for.
    let mut in_system: BTreeMap<WorkloadId, (Timestamp, u64, u64)> = BTreeMap::new();
    let mut gpus_in_system = 0_u64;
    let (mut submitted, mut finished) = (0_u64, 0_u64);
    // Of the workloads that finished: how long they were in the
    // system, and how long of that they ran.
    let (mut turnaround_ms, mut ran_ms, mut worst_turnaround_ms) = (0_u64, 0_u64, 0_u64);
    let mut kinds: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut window: Vec<Duration> = Vec::new();
    let mut checkpoints: Vec<Checkpoint> = Vec::new();
    let mut archived = 0_u64;
    let mut checks = 0_u64;

    while finished < target {
        assert!(
            runtime.steps() < 40 * target + 10_000,
            "{finished} of {target} workloads finished in {} steps",
            runtime.steps()
        );
        // The stream: what has finished is made up for, GPU for GPU,
        // so that the load on the cluster stays what it is.
        while gpus_in_system < IN_SYSTEM_GPUS {
            let workload = factory.at(runtime.now()).random(mix.clone());
            let runtime_ms = workload
                .lifecycle()
                .expected_runtime()
                .map_or(0, DurationMs::as_millis);
            let gpus = u64::from(workload.total_gpus());
            gpus_in_system += gpus;
            in_system.insert(workload.id().clone(), (runtime.now(), runtime_ms, gpus));
            runtime.submit(workload).unwrap();
            submitted += 1;
        }

        let before = Instant::now();
        runtime.step().unwrap();
        window.push(before.elapsed());

        // What the step did, off the log, which is not kept.
        let now = runtime.now();
        for entry in runtime.take_log().entries() {
            match &entry.event {
                Event::Decision(record) => {
                    *kinds.entry(kind_name(record.kind)).or_default() += 1;
                    // A release that does not put the workload back in
                    // its queue is its end.
                    let ended = record.kind == DecisionKind::Released
                        && !record.notes.iter().any(|note| note.contains("waits again"));
                    if let (true, Some(id)) = (ended, &record.workload) {
                        if let Some((since, runtime_ms, gpus)) = in_system.remove(id) {
                            gpus_in_system -= gpus;
                            let took = now.saturating_sub(since).as_millis();
                            finished += 1;
                            turnaround_ms += took;
                            ran_ms += runtime_ms;
                            worst_turnaround_ms = worst_turnaround_ms.max(took);
                        }
                    }
                }
                Event::Lost { decisions } => panic!("{decisions} decisions were not taken down"),
                _ => {}
            }
        }
        runtime.advance(STEP_MS);
        let steps = runtime.steps();

        if steps.is_multiple_of(HOUSEKEEP_EVERY) || finished >= target {
            // The records of workloads that have ended and that no
            // allocation, kept for the record, still names.
            let mirror = runtime.engine().mirror();
            let named: BTreeSet<&WorkloadId> = mirror
                .snapshot
                .allocations()
                .values()
                .map(Allocation::workload)
                .collect();
            let ended: Vec<WorkloadId> = mirror
                .records
                .iter()
                .filter(|(id, (record, _))| !record.is_live() && !named.contains(id))
                .map(|(id, _)| id.clone())
                .collect();
            archived += ended.len() as u64;
            housekeep(&**runtime.store(), &ended, mirror.revision);
        }

        if steps.is_multiple_of(check_every) || finished >= target {
            let violations = assert_invariants(&**runtime.store(), None);
            assert!(
                violations.is_empty(),
                "after step {steps}: {} invariant violation(s):\n  {}",
                violations.len() - 1,
                violations.join("\n  ")
            );
            checks += 1;
            let checkpoint = Checkpoint {
                step: steps,
                finished,
                keys: key_count(&**runtime.store()),
                snapshot_bytes: runtime.store().snapshot_bytes().unwrap().len() as u64,
                p99_step: percentile(&window, 99),
            };
            println!(
                "soak (stepped): step {:>6}: {:>6} finished; {:>5} keys; snapshot {:>8} bytes; \
                 p99 step {:?}; {:?} in all",
                checkpoint.step,
                checkpoint.finished,
                checkpoint.keys,
                checkpoint.snapshot_bytes,
                checkpoint.p99_step,
                started.elapsed()
            );
            checkpoints.push(checkpoint);
            window.clear();
        }
    }

    let steps = runtime.steps();
    let last = *checkpoints.last().unwrap();
    let second_half: Vec<Checkpoint> = checkpoints
        .iter()
        .filter(|checkpoint| checkpoint.step * 2 >= steps)
        .copied()
        .collect();
    let first_half: Vec<Checkpoint> = checkpoints
        .iter()
        .filter(|checkpoint| checkpoint.step * 2 < steps)
        .copied()
        .collect();
    assert!(second_half.len() >= 2, "{} checkpoints", checkpoints.len());

    // Nothing is left behind: the key count at the end is within 5 %
    // of its median over the second half of the run.
    let keys = median(&second_half.iter().map(|c| c.keys).collect::<Vec<_>>());
    assert!(
        last.keys.abs_diff(keys) * 20 <= keys,
        "{} keys at the end, a median of {keys} over the second half",
        last.keys
    );
    // Nor does the snapshot grow. Its size goes up and down with the
    // history the store has taken on since it was last compacted, so
    // it is held to twice its median and not to a few per cent.
    let snapshot = median(
        &second_half
            .iter()
            .map(|c| c.snapshot_bytes)
            .collect::<Vec<_>>(),
    );
    assert!(
        last.snapshot_bytes <= snapshot * 2,
        "a snapshot of {} bytes at the end, a median of {snapshot} over the second half",
        last.snapshot_bytes
    );
    // A step takes no longer late than early.
    let p99 = |half: &[Checkpoint]| {
        median(
            &half
                .iter()
                .map(|c| c.p99_step.as_micros() as u64)
                .collect::<Vec<_>>(),
        )
    };
    if !first_half.is_empty() {
        let (early, late) = (p99(&first_half), p99(&second_half));
        assert!(
            late <= early * 3 + 50_000,
            "the p99 of a step went from {early} to {late} microseconds"
        );
    }

    // The work was done, and done efficiently: workloads are in the
    // system for little longer than they run.
    assert!(finished >= target);
    let mean_turnaround = turnaround_ms / finished;
    let mean_ran = ran_ms / finished;
    let per_step = finished as f64 / steps as f64;
    println!(
        "soak (stepped): {finished} workloads finished in {steps} steps and {:?}: {per_step:.1} \
         a step, {:.0} a second of real time; in the system {mean_turnaround} ms at the mean \
         and {worst_turnaround_ms} ms at worst, of which they ran {mean_ran} ms; {submitted} \
         handed in, {archived} records archived; {checks} checks of the invariants, 0 \
         violations; decisions {kinds:?}",
        started.elapsed(),
        finished as f64 / started.elapsed().as_secs_f64(),
    );
    // What a workload is in the system for beyond its running is its
    // way through the lifecycle: placed, fabric, bound, started,
    // released, each a signal that the next cycle takes and the step
    // after shows the agent. Sixteen steps cover that; nothing waited
    // for capacity on top of it, and nobody was left behind.
    assert!(
        mean_turnaround <= mean_ran + 16 * STEP_MS,
        "{mean_turnaround} ms in the system for {mean_ran} ms of running"
    );
    assert!(worst_turnaround_ms <= 60_000, "{worst_turnaround_ms} ms");
    // Every workload that finished was placed once or, where the
    // fabric failed, again.
    assert!(kinds["placed"] >= finished, "{kinds:?}");
    // And the store holds what is in the system and little else: the
    // workloads on their way, and none of the 100 000 that are done.
    let mut unreadable = Vec::new();
    let stored = Stored::read(&**runtime.store(), None, &mut unreadable);
    assert!(unreadable.is_empty(), "{unreadable:?}");
    assert!(
        stored.workloads.len() <= 2 * in_system.len() + 500,
        "{} workload records are left for {} workloads in the system",
        stored.workloads.len(),
        in_system.len()
    );
    assert_eq!(archived + stored.workloads.len() as u64, submitted);
}

fn kind_name(kind: DecisionKind) -> &'static str {
    match kind {
        DecisionKind::Placed => "placed",
        DecisionKind::Pending => "pending",
        DecisionKind::Rejected => "rejected",
        DecisionKind::Reserved => "reserved",
        DecisionKind::Backfilled => "backfilled",
        DecisionKind::PreemptionPlanned => "preemption-planned",
        DecisionKind::PreemptionExecuted => "preemption-executed",
        DecisionKind::RolledBack => "rolled-back",
        DecisionKind::Released => "released",
        DecisionKind::Resized => "resized",
        DecisionKind::SpareSwapped => "spare-swapped",
        DecisionKind::Withdrawn => "withdrawn",
        DecisionKind::LifecycleAdvanced => "lifecycle-advanced",
    }
}

// ---------------------------------------------------------------------
// Live
// ---------------------------------------------------------------------

/// The memory the process holds, in bytes, from `/proc/self/statm`;
/// `None` where there is no such file.
fn resident_bytes() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    // Pages of four kibibytes, as on every Linux this runs on.
    Some(pages * 4_096)
}

/// What the clients of the live soak count together.
#[derive(Default)]
struct Shared {
    /// When each call ended and how long it took, window by window.
    latencies: Mutex<Vec<Vec<(Instant, Duration)>>>,
    /// The times the whole process stood still, as the watchdog saw
    /// them: from when to when.
    freezes: Mutex<Vec<(Instant, Instant)>>,
    /// The workloads their clients have seen finished: what the
    /// housekeeping may archive.
    done: Mutex<Vec<WorkloadId>>,
    calls: AtomicU64,
    errors: AtomicU64,
    submitted: AtomicU64,
    finished: AtomicU64,
    /// Of the workloads that finished: how long they were in the
    /// system and how long they ran, in milliseconds.
    turnaround_ms: AtomicU64,
    ran_ms: AtomicU64,
    stop: AtomicBool,
    first_error: Mutex<Option<String>>,
}

impl Shared {
    /// How much of the time from `from` to `to` the process stood
    /// still.
    fn frozen(&self, from: Instant, to: Instant) -> Duration {
        self.freezes
            .lock()
            .unwrap()
            .iter()
            .map(|(began, ended)| {
                let (began, ended) = ((*began).max(from), (*ended).min(to));
                ended.saturating_duration_since(began)
            })
            .sum()
    }

    /// The latencies of window `number`, in microseconds, of the calls
    /// that were not under way while the process stood still; and how
    /// many were.
    fn undisturbed(&self, number: usize) -> (Vec<u64>, usize) {
        let samples = self
            .latencies
            .lock()
            .unwrap()
            .get(number)
            .cloned()
            .unwrap_or_default();
        let clean: Vec<u64> = samples
            .iter()
            .filter(|(ended, took)| self.frozen(*ended - *took, *ended).is_zero())
            .map(|(_, took)| took.as_micros() as u64)
            .collect();
        let disturbed = samples.len() - clean.len();
        (clean, disturbed)
    }

    /// Times `call`, and files it under `window`.
    async fn timed<T, E: std::fmt::Debug>(
        &self,
        window: usize,
        call: impl std::future::Future<Output = Result<T, E>>,
    ) -> Option<T> {
        let before = Instant::now();
        let answer = call.await;
        let after = Instant::now();
        self.calls.fetch_add(1, Ordering::Relaxed);
        {
            let mut latencies = self.latencies.lock().unwrap();
            if latencies.len() <= window {
                latencies.resize(window + 1, Vec::new());
            }
            latencies[window].push((after, after - before));
        }
        match answer {
            Ok(value) => Some(value),
            Err(error) => {
                self.errors.fetch_add(1, Ordering::Relaxed);
                self.first_error
                    .lock()
                    .unwrap()
                    .get_or_insert_with(|| format!("{error:?}"));
                None
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn twenty_clients_for_ten_minutes_and_the_api_stays_quick_and_small() {
    const CLIENTS: u64 = 20;
    let seconds = from_env("TOPSCHED_SOAK_SECS", 600);
    // Minute by minute; a shorter run in ten parts.
    let window = Duration::from_secs(if seconds >= 600 {
        60
    } else {
        (seconds / 10).max(1)
    });
    let length = Duration::from_secs(seconds);

    let bundle = BootstrapBundle::new(ClusterPreset::HgxSu, TenancyPreset::Standard, policy());
    let mut config = LiveConfig {
        bundle: Some(bundle.clone()),
        agent: Some(AgentBehaviour {
            fabric_failure_bp: 0,
            ..agent(256)
        }),
        ..LiveConfig::default()
    };
    config.api.engine.cycle.interval = DurationMs::from_millis(200);
    let runtime = LiveRuntime::start(config).await.unwrap();
    let shared = Arc::new(Shared::default());
    let started = Instant::now();

    // A watchdog on a thread of its own, which nothing in the test or
    // the runtime can hold up: it sleeps five milliseconds at a time,
    // and a sleep that takes a tenth of a second longer is the whole
    // process standing still, as it does on a machine that is busy
    // with other things. Calls under way at such a time say nothing
    // about the API, and are counted apart.
    let watchdog = {
        let shared = shared.clone();
        std::thread::spawn(move || {
            while !shared.stop.load(Ordering::Relaxed) {
                let before = Instant::now();
                std::thread::sleep(Duration::from_millis(5));
                let after = Instant::now();
                if after - before > Duration::from_millis(105) {
                    shared.freezes.lock().unwrap().push((before, after));
                }
            }
        })
    };

    // Twenty clients. Each hands in a gang, reads while it runs — its
    // own workload, the cluster, its queue, a page of the list, the
    // last decision — and hands in the next when it has finished.
    let mut clients = Vec::new();
    for n in 0..CLIENTS {
        let client = runtime.client().await.unwrap();
        let shared = shared.clone();
        let bundle = bundle.clone();
        clients.push(tokio::spawn(async move {
            let mut factory = WorkloadFactory::new(&bundle, 1_000 + n);
            let mut rng = SplitMix64::for_stream(n, "soak-client");
            let queues = ["research-batch", "research-prod", "platform"];
            let queue: QueueId = queues[n as usize % 3].parse().unwrap();
            factory.use_queue(queue.as_str()).unwrap();
            let at = || (started.elapsed().as_nanos() / window.as_nanos()) as usize;
            while !shared.stop.load(Ordering::Relaxed) {
                let tp = [1, 2, 4][rng.below(3) as usize];
                let runs = 500 + rng.below(1_500);
                let gang = factory
                    .training(tp * 2, tp, 1, Some(DurationMs::from_millis(runs)))
                    .unwrap();
                let handed_in = Instant::now();
                let Some((id, _)) = shared.timed(at(), client.submit(gang)).await else {
                    continue;
                };
                shared.submitted.fetch_add(1, Ordering::Relaxed);
                // Reads, until it has finished.
                loop {
                    let read = rng.below(10);
                    let phase = match read {
                        0 => {
                            shared.timed(at(), client.cluster_status()).await;
                            None
                        }
                        1 => {
                            shared.timed(at(), client.queue_status(&queue)).await;
                            None
                        }
                        2 => {
                            let mut page =
                                client.workloads(WorkloadFilters::default()).page_size(20);
                            shared.timed(at(), page.next_page()).await;
                            None
                        }
                        3 => {
                            shared.timed(at(), client.explain(&id)).await;
                            None
                        }
                        _ => shared
                            .timed(at(), client.workload(&id))
                            .await
                            .map(|view| view.status.phase),
                    };
                    if phase == Some(WorkloadPhase::Finished) {
                        // In the system from when it was handed in to
                        // now, less the time nothing at all ran.
                        let now = Instant::now();
                        let took = (now - handed_in).saturating_sub(shared.frozen(handed_in, now));
                        shared.finished.fetch_add(1, Ordering::Relaxed);
                        shared
                            .turnaround_ms
                            .fetch_add(took.as_millis() as u64, Ordering::Relaxed);
                        shared.ran_ms.fetch_add(runs, Ordering::Relaxed);
                        shared.done.lock().unwrap().push(id.clone());
                        break;
                    }
                    // Given up on only after a minute in which the
                    // process ran.
                    let now = Instant::now();
                    let waited = (now - handed_in).saturating_sub(shared.frozen(handed_in, now));
                    if shared.stop.load(Ordering::Relaxed) && waited > Duration::from_secs(60) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10 + rng.below(30))).await;
                }
            }
        }));
    }

    // Meanwhile: the housekeeping every five seconds, and at the end
    // of every window the invariants, the memory and the latencies.
    let store = runtime.store();
    let mut memory: Vec<u64> = Vec::new();
    // The p99 of each window; none for one the process stood still
    // all through.
    let mut p99s: Vec<Option<u64>> = Vec::new();
    let mut checks = 0;
    let mut archived = 0_u64;
    let mut next_window = window;
    // Ten minutes in which the process ran: time it stood still does
    // not count, up to three times the length in all.
    let ran = |shared: &Shared| {
        started
            .elapsed()
            .saturating_sub(shared.frozen(started, Instant::now()))
    };
    while ran(&shared) < length && started.elapsed() < 3 * length {
        tokio::time::sleep(Duration::from_secs(5).min(window)).await;
        let mut unreadable = Vec::new();
        let stored = Stored::read(&*store, None, &mut unreadable);
        assert!(unreadable.is_empty(), "{unreadable:?}");
        let named: BTreeSet<&WorkloadId> = stored
            .allocations
            .values()
            .map(Allocation::workload)
            .collect();
        // What has ended, no allocation names any more, and its client
        // has seen finished; the rest waits for the next round.
        let mut done = std::mem::take(&mut *shared.done.lock().unwrap());
        let ended: Vec<WorkloadId> = done
            .iter()
            .filter(|id| {
                stored
                    .workloads
                    .get(*id)
                    .is_some_and(|record| !record.is_live())
                    && !named.contains(id)
            })
            .cloned()
            .collect();
        done.retain(|id| !ended.contains(id));
        shared.done.lock().unwrap().extend(done);
        archived += ended.len() as u64;
        // Up to what the engine has seen: its watch is not cut off.
        let seen = runtime
            .engine()
            .status()
            .mirror_revision
            .min(stored.revision);
        housekeep(&*store, &ended, seen);

        if started.elapsed() >= next_window {
            let number = p99s.len();
            next_window += window;
            let violations = assert_invariants(&*store, None);
            assert!(
                violations.is_empty(),
                "in window {number}: {} invariant violation(s):\n  {}",
                violations.len() - 1,
                violations.join("\n  ")
            );
            checks += 1;
            let (latencies, disturbed) = shared.undisturbed(number);
            let resident = resident_bytes();
            if latencies.is_empty() {
                // The process stood still for all of it.
                println!("soak (live): window {number:>2}: no call undisturbed, {disturbed} not");
                memory.extend(resident);
                p99s.push(None);
                continue;
            }
            let p99 = percentile(&latencies, 99);
            println!(
                "soak (live): window {number:>2} of {window:?}: {:>6} calls (and {disturbed} \
                 while the process stood still), p50 {:>6} us, p99 {p99:>7} us; {} errors so \
                 far; {} finished; {} keys; memory {}",
                latencies.len(),
                percentile(&latencies, 50),
                shared.errors.load(Ordering::Relaxed),
                shared.finished.load(Ordering::Relaxed),
                key_count(&*store),
                resident.map_or("unknown".to_owned(), |bytes| format!("{} MiB", bytes >> 20)),
            );
            p99s.push(Some(p99));
            memory.extend(resident);
        }
    }
    shared.stop.store(true, Ordering::Relaxed);
    for client in clients {
        client.await.unwrap();
    }
    watchdog.join().unwrap();
    let frozen = shared.frozen(started, Instant::now());
    let freezes = shared.freezes.lock().unwrap().len();
    let p99s: Vec<u64> = p99s.into_iter().flatten().collect();

    let calls = shared.calls.load(Ordering::Relaxed);
    let errors = shared.errors.load(Ordering::Relaxed);
    let finished = shared.finished.load(Ordering::Relaxed);
    let submitted = shared.submitted.load(Ordering::Relaxed);
    let mean_turnaround = shared.turnaround_ms.load(Ordering::Relaxed) / finished.max(1);
    let mean_ran = shared.ran_ms.load(Ordering::Relaxed) / finished.max(1);
    println!(
        "soak (live): {CLIENTS} clients for {:?}, of which the process stood still {frozen:?} in \
         {freezes} freezes: {calls} calls, {errors} errors; p99 by window {p99s:?} us; {submitted} workloads handed in, {finished} finished, in the system \
         {mean_turnaround} ms at the mean of which they ran {mean_ran} ms; {archived} records \
         archived; {checks} checks of the invariants, 0 violations; memory by window {:?} MiB",
        started.elapsed(),
        memory.iter().map(|bytes| bytes >> 20).collect::<Vec<_>>()
    );

    // No call failed.
    assert_eq!(
        errors,
        0,
        "the first error: {:?}",
        shared.first_error.lock().unwrap()
    );
    // The API stays quick: a p99 under a second in every window, on a
    // machine that may be busy with other things, and no slower late
    // than early.
    assert!(
        p99s.len() >= 3,
        "{} windows with calls that were not disturbed: the machine is too busy to measure on",
        p99s.len()
    );
    for (number, p99) in p99s.iter().enumerate() {
        assert!(*p99 < 1_000_000, "p99 of window {number}: {p99} us");
    }
    let (early, late) = p99s.split_at(p99s.len() / 2);
    assert!(
        median(late) <= median(early) * 3 + 50_000,
        "the p99 of a call went from {} to {} microseconds",
        median(early),
        median(late)
    );
    // Workloads finish, steadily and soon after they have run.
    assert_eq!(submitted, finished, "every workload handed in finished");
    let ran_for = started.elapsed().saturating_sub(frozen).as_secs();
    assert!(
        finished >= ran_for * CLIENTS / 8,
        "{finished} workloads finished in {ran_for} seconds"
    );
    assert!(
        mean_turnaround <= mean_ran + 3_000,
        "{mean_turnaround} ms in the system for {mean_ran} ms of running"
    );
    // The process stays small: over the second half of the run its
    // memory grows by less than a fifth, and by less than 64 MiB.
    if memory.len() >= 4 {
        let (early, late) = memory.split_at(memory.len() / 2);
        let (before, after) = (median(early), *late.last().unwrap());
        assert!(
            after <= before + before / 5 + (64 << 20),
            "memory went from {} to {} MiB over the second half",
            before >> 20,
            after >> 20
        );
    }
    // And the store holds little: what is on its way, and what ended
    // in the last seconds.
    let violations = assert_invariants(&*store, None);
    assert!(violations.is_empty(), "{violations:?}");
    drop(store);
    assert!(runtime.shutdown().await.is_clean());
}
