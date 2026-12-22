//! Recovery: a runtime on a redb file is killed at random points and
//! started again on the same file, two hundred times over, and after
//! every restart what the store holds is whole.
//!
//! The clock is manual, so that leases run out and lifecycle timeouts
//! pass as fast as the test moves it; and it goes on across restarts
//! from where the killed runtime's stopped.
//!
//! After every restart:
//!
//! * the invariants hold on the store, at once and as it runs on;
//! * every workload accepted before the crash is there. (The record
//!   of a workload that ended is archived by the test two crashes
//!   later, as an operator's housekeeping would: nothing in the
//!   runtime removes it, and a store that only grows makes every
//!   restart slower than the last.)
//! * every allocation committed before the crash is still live, or has
//!   ended, within `fabric_ready_timeout + bind_timeout`: none is left
//!   waiting for its fabric or to be bound for ever. Every fourth restart is without
//!   an agent, as if the controllers had died with the scheduler:
//!   there the scheduler's own lifecycle timeouts must roll back what
//!   nobody carries on;
//! * with an agent, every workload is Running or has ended within ten
//!   minutes of the clock.
//!
//! `TOPSCHED_RECOVERY_CRASHES` sets the number of crash points; 200 if
//! it is not set.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};

use common::{assert_invariants, tick, Stored};
use topsched_runtime::core::cycle::rng::{DetRng, SplitMix64};
use topsched_runtime::core::index::occupies;
use topsched_runtime::embedded::{
    AgentBehaviour, DelayRange, LiveClock, LiveConfig, LiveRuntime, LiveStore,
};
use topsched_runtime::prelude::*;
use topsched_runtime::store::{Op, TxnRequest};
use topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, TenancyPreset, WorkloadFactory, WorkloadMix,
};

/// The lifecycle timeouts of the test's policy, in milliseconds of
/// the clock.
const FABRIC_READY_TIMEOUT: u64 = 2_000;
const BIND_TIMEOUT: u64 = 2_000;
/// The lease of the leader, and how often it is looked after.
const LEASE_TTL: u64 = 1_500;
const KEEPALIVE_EVERY: u64 = 500;
const REAPER_EVERY: u64 = 250;
/// How far the clock is moved at a time.
const TICK: u64 = 250;
/// Ten minutes of the clock.
const TEN_MINUTES: u64 = 600_000;

fn crashes() -> u64 {
    std::env::var("TOPSCHED_RECOVERY_CRASHES")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(200)
}

fn bundle() -> BootstrapBundle {
    let policy = PolicyConfig {
        fabric_ready_timeout: DurationMs::from_millis(FABRIC_READY_TIMEOUT),
        bind_timeout: DurationMs::from_millis(BIND_TIMEOUT),
        release_timeout: DurationMs::from_millis(2_000),
        retain_terminal_for: DurationMs::from_millis(20_000),
        ..PolicyConfig::default()
    };
    BootstrapBundle::new(ClusterPreset::HgxSu, TenancyPreset::Standard, policy)
}

/// A runtime on the database at `path`, with its clock at `now`.
async fn start(path: &Path, now: Option<Timestamp>, agent: Option<u64>) -> LiveRuntime {
    let mut config = LiveConfig {
        store: LiveStore::Redb {
            path: path.to_owned(),
        },
        bundle: Some(bundle()),
        agent: agent.map(|seed| AgentBehaviour {
            fabric_delay_ms: DelayRange::new(100, 400),
            bind_delay_ms: DelayRange::new(50, 200),
            start_delay_ms: DelayRange::new(100, 500),
            checkpoint_ack_delay_ms: DelayRange::new(100, 300),
            release_delay_ms: DelayRange::new(50, 300),
            ..AgentBehaviour::default().with_seed(seed)
        }),
        clock: now.map_or(LiveClock::Manual, LiveClock::ManualAt),
        // The lease is the killed runtime's until the clock is moved:
        // nobody leads, and there is nothing to wait for.
        ready_timeout: Some(Duration::ZERO),
        ..LiveConfig::default()
    };
    let engine = &mut config.api.engine;
    engine.leader.ttl = DurationMs::from_millis(LEASE_TTL);
    engine.leader.keepalive_every = DurationMs::from_millis(KEEPALIVE_EVERY);
    engine.leader.reaper_every = DurationMs::from_millis(REAPER_EVERY);
    engine.cycle.interval = DurationMs::from_millis(500);
    LiveRuntime::start(config)
        .await
        .expect("the runtime starts")
}

/// The invariants on the store of `runtime`, with every violation in
/// the failure.
fn check(runtime: &LiveRuntime, context: &str) {
    let violations = assert_invariants(&*runtime.store(), None);
    assert!(
        violations.is_empty(),
        "{context}: {} invariant violation(s):\n  {}",
        violations.len().saturating_sub(1),
        violations.join("\n  ")
    );
}

fn read(runtime: &LiveRuntime) -> Stored {
    let mut unreadable = Vec::new();
    let stored = Stored::read(&*runtime.store(), None, &mut unreadable);
    assert!(unreadable.is_empty(), "{unreadable:?}");
    stored
}

/// How far an allocation has come in its life.
fn progress(state: AllocationState) -> u8 {
    match state {
        AllocationState::Committed => 0,
        AllocationState::FabricReady => 1,
        AllocationState::Bound => 2,
        AllocationState::Running => 3,
        AllocationState::Releasing => 4,
        AllocationState::Released | AllocationState::RolledBack => 5,
    }
}

/// Whether every workload is Running or has ended.
fn settled(stored: &Stored) -> bool {
    stored.workloads.values().all(|record| {
        matches!(
            record.status,
            WorkloadStatus::Running { .. } | WorkloadStatus::Ended
        )
    })
}

#[derive(Default)]
struct Tally {
    crashes: u64,
    without_agent: u64,
    checks: u64,
    /// Allocations that were on the way to running when the runtime
    /// was killed, and what became of them.
    in_flight: u64,
    carried_on: u64,
    rolled_back: u64,
    /// The longest any restart took to lead, and to settle, on the
    /// clock.
    slowest_lead: u64,
    slowest_settle: u64,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_runtime_killed_at_random_points_comes_back_whole() {
    let crashes = crashes();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cluster.redb");
    let bundle = bundle();
    let mut factory = WorkloadFactory::new(&bundle, 0xdead);
    let mut rng = SplitMix64::for_stream(0xdead, "crash-points");
    let mix = WorkloadMix {
        training: 9,
        inference: 1,
        sizes: vec![(1, 3), (2, 3), (4, 2), (8, 2)],
        priorities: [2, 6, 2],
        runtime_ms: (1_000, 6_000),
    };
    let started = Instant::now();
    let mut tally = Tally::default();
    let mut accepted: BTreeSet<WorkloadId> = BTreeSet::new();
    // The workloads seen ended in the store, with the crash after
    // which each was first seen so; and those archived since.
    let mut seen_ended: BTreeMap<WorkloadId, u64> = BTreeMap::new();
    let mut archived: BTreeSet<WorkloadId> = BTreeSet::new();
    // Services have no end of their own: the stream ends each a while
    // after it was handed in.
    let mut services: Vec<(WorkloadId, u64)> = Vec::new();

    let mut runtime = start(&path, None, Some(0)).await;
    // The first runtime finds no lease in its way.
    for _ in 0..8 {
        tick(&[&runtime], TICK).await;
    }
    assert!(runtime.leads());

    for crash in 0..crashes {
        let crash_started = Instant::now();
        // 1. The stream goes on, up to the crash point: a few moments
        //    of the clock, with workloads handed in at each.
        let client = runtime.client().await.unwrap();
        if runtime.leads() {
            let due: Vec<WorkloadId> = services
                .iter()
                .filter(|(_, since)| *since + 2 <= crash)
                .map(|(id, _)| id.clone())
                .collect();
            for id in due {
                let finished = Signal::JobFinished {
                    workload: id.clone(),
                };
                // Refused if it has ended meanwhile, or does not run
                // yet: then it is tried again later.
                if client.push_signal(&finished).await.is_ok() {
                    services.retain(|(service, _)| service != &id);
                }
            }
        }
        for _ in 0..1 + rng.below(10) {
            for _ in 0..rng.below(3) {
                let workload = factory.at(runtime.now()).random(mix.clone());
                let service = workload.kind() == WorkloadKind::Inference;
                let (id, _) = client.submit(workload).await.expect("a submission");
                if service {
                    services.push((id.clone(), crash));
                }
                accepted.insert(id);
            }
            tick(&[&runtime], TICK).await;
        }
        // The crash point is anywhere: also right after the clock has
        // moved and workloads have come in, with the engine at work.
        if rng.below(2) == 0 {
            for _ in 0..rng.below(4) {
                let workload = factory.at(runtime.now()).random(mix.clone());
                accepted.insert(client.submit(workload).await.expect("a submission").0);
            }
            runtime.advance(rng.below(600));
            tokio::time::sleep(Duration::from_micros(rng.below(3_000))).await;
        }
        drop(client);

        // 2. Killed. What it had committed by then is what was read
        //    just before.
        let before = read(&runtime);
        let now = runtime.now();
        runtime.kill().await;
        tally.crashes += 1;

        // 3. Started again on the same file: every fourth time without
        //    an agent.
        let with_agent = crash % 4 != 3;
        tally.without_agent += u64::from(!with_agent);
        runtime = start(&path, Some(now), with_agent.then_some(crash + 1)).await;
        let context = format!("after crash {crash}");

        // 4. At once: the invariants hold, and nothing accepted or
        //    committed before the crash is gone.
        check(&runtime, &context);
        tally.checks += 1;
        let after = read(&runtime);
        assert!(after.revision >= before.revision, "{context}");
        for id in &accepted {
            assert!(
                after.workloads.contains_key(id) || archived.contains(id),
                "{context}: workload {id} was accepted and is gone"
            );
        }
        for id in &archived {
            assert!(
                !after.workloads.contains_key(id),
                "{context}: workload {id} was archived and is back"
            );
        }
        // Housekeeping, as an operator's job would do it, since
        // nothing in the runtime does: the record of a workload that
        // was seen ended after two crashes already, and that no
        // allocation names any more, is archived. Every record has
        // thus come through every crash of its life and two more.
        let named: BTreeSet<&WorkloadId> = after
            .allocations
            .values()
            .map(Allocation::workload)
            .collect();
        let old: Vec<WorkloadId> = seen_ended
            .iter()
            .filter(|(id, since)| **since + 2 <= crash && !named.contains(id))
            .map(|(id, _)| id.clone())
            .collect();
        for some in old.chunks(200) {
            let deletes: Vec<Op> = some
                .iter()
                .map(|id| Op::delete(Key::workload(id).to_bytes()))
                .collect();
            runtime
                .store()
                .txn(TxnRequest::when([]).then(deletes))
                .expect("the records are archived");
        }
        for id in old {
            seen_ended.remove(&id);
            archived.insert(id);
        }
        for (id, record) in &after.workloads {
            if !record.is_live() && !archived.contains(id) {
                seen_ended.entry(id.clone()).or_insert(crash);
            }
        }
        // The engine may have gone a step further between the read
        // and the kill: an allocation is where it was, or further on.
        for (id, allocation) in &before.allocations {
            let Some(found) = after.allocations.get(id) else {
                // One that had ended is removed when it has been kept
                // long enough; one that holds GPUs never is.
                assert!(
                    !occupies(allocation.state()),
                    "{context}: allocation {id} was {:?} and is gone",
                    allocation.state()
                );
                continue;
            };
            assert_eq!(found.workload(), allocation.workload(), "{context}: {id}");
            assert_eq!(found.ranks(), allocation.ranks(), "{context}: {id}");
            assert!(
                progress(found.state()) >= progress(allocation.state()),
                "{context}: allocation {id} was {:?} and is {:?}",
                allocation.state(),
                found.state()
            );
        }

        // 5. It runs on. The killed runtime's lease runs out, and the
        //    new one leads.
        let restarted_at = runtime.now();
        let mut waited = 0;
        while !runtime.leads() {
            assert!(
                waited <= LEASE_TTL + REAPER_EVERY + KEEPALIVE_EVERY + TICK,
                "{context}: nobody leads {waited} ms after the restart"
            );
            tick(&[&runtime], TICK).await;
            waited += TICK;
        }
        tally.slowest_lead = tally.slowest_lead.max(waited);

        // 6. Within the two timeouts, no allocation of before the
        //    crash still waits for its fabric or to be bound, which
        //    is what the timeouts are for: each has gone on, or has
        //    ended; and one that was rolled back has let go of its
        //    GPUs, and its workload waits again, runs elsewhere or has
        //    ended. (One that was bound is live: no timeout takes it
        //    back, and it starts when somebody says it has.)
        // (As the store has them after the restart: that is what the
        // killed runtime had committed when it was killed.)
        let in_flight: BTreeMap<&AllocationId, &Allocation> = after
            .allocations
            .iter()
            .filter(|(_, allocation)| {
                matches!(
                    allocation.state(),
                    AllocationState::Committed | AllocationState::FabricReady
                )
            })
            .collect();
        let mut moved = 0;
        while runtime.now().saturating_sub(restarted_at).as_millis()
            < FABRIC_READY_TIMEOUT + BIND_TIMEOUT + waited
        {
            tick(&[&runtime], TICK).await;
            moved += 1;
            // The whole store is read for a check: every fourth
            // moment, and the last.
            if moved % 4 == 0 {
                check(&runtime, &context);
                tally.checks += 1;
            }
        }
        check(&runtime, &context);
        tally.checks += 1;
        let later = read(&runtime);
        for (id, was) in &in_flight {
            tally.in_flight += 1;
            match later.allocations.get(*id).map(Allocation::state) {
                Some(state @ (AllocationState::Committed | AllocationState::FabricReady)) => {
                    panic!(
                        "{context}: allocation {id} was {:?} at the crash and is {state:?} after \
                     both timeouts",
                        was.state()
                    )
                }
                Some(AllocationState::RolledBack) => {
                    tally.rolled_back += 1;
                    assert!(
                        !later.claims.values().any(|claimed_by| &claimed_by == id),
                        "{context}: {id} was rolled back and still claims GPUs"
                    );
                    let record = &later.workloads[was.workload()];
                    let elsewhere = match &record.status {
                        WorkloadStatus::Running { running, .. } => &running.allocation != *id,
                        _ => true,
                    };
                    assert!(
                        elsewhere,
                        "{context}: {} runs on rolled back {id}",
                        was.workload()
                    );
                }
                // It runs, or ran and is over, or is over and pruned.
                Some(_) | None => tally.carried_on += 1,
            }
        }
        // And what is live is some workload's: every occupying
        // allocation is the one its workload's record names.
        for allocation in later.occupying() {
            let named = match later
                .workloads
                .get(allocation.workload())
                .map(|r| &r.status)
            {
                Some(WorkloadStatus::Running { running, .. }) => {
                    &running.allocation == allocation.id()
                }
                _ => false,
            };
            assert!(
                named || !occupies(allocation.state()),
                "{context}: {} holds GPUs and its workload {} does not run on it",
                allocation.id(),
                allocation.workload()
            );
        }
        if !with_agent {
            // Nobody carried anything on: what was on its way was
            // rolled back, all of it, by the timeouts alone.
            for id in in_flight.keys() {
                let state = later.allocations.get(*id).map(Allocation::state);
                assert!(
                    matches!(state, Some(AllocationState::RolledBack) | None),
                    "{context}: without an agent {id} is {state:?}"
                );
            }
            continue;
        }

        // 7. With an agent, and nothing more handed in, every workload
        //    comes to run or to its end, within ten minutes.
        let mut took = 0;
        while !settled(&read(&runtime)) {
            assert!(
                took < TEN_MINUTES,
                "{context}: not every workload runs or has ended after ten minutes: {:?}",
                read(&runtime)
                    .workloads
                    .iter()
                    .filter(|(_, record)| record.status.is_waiting())
                    .map(|(id, _)| id.to_string())
                    .collect::<Vec<_>>()
            );
            tick(&[&runtime], 2 * TICK).await;
            took += 2 * TICK;
        }
        check(&runtime, &context);
        tally.checks += 1;
        tally.slowest_settle = tally.slowest_settle.max(took);
        if crash_started.elapsed() > Duration::from_secs(15) {
            println!("recovery: crash {crash} took {:?}", crash_started.elapsed());
        }
        if (crash + 1) % 10 == 0 {
            println!(
                "recovery: {} of {crashes} crashes in {:?}; {} workloads accepted",
                crash + 1,
                started.elapsed(),
                accepted.len()
            );
        }
    }

    let stored = read(&runtime);
    let ended = archived.len()
        + stored
            .workloads
            .values()
            .filter(|record| !record.is_live())
            .count();
    println!(
        "recovery: {} crashes at random points ({} restarts without an agent) in {:?}; {} \
         workloads accepted and none lost, {ended} of them ended; {} states of the store \
         checked, 0 invariant violations; {} allocations were on the way at a crash: {} \
         carried on, {} rolled back, none left behind; a restart led within {} ms and settled \
         within {} ms of the clock at worst",
        tally.crashes,
        tally.without_agent,
        started.elapsed(),
        accepted.len(),
        tally.checks,
        tally.in_flight,
        tally.carried_on,
        tally.rolled_back,
        tally.slowest_lead,
        tally.slowest_settle,
    );
    assert_eq!(tally.crashes, crashes);
    assert_eq!(stored.workloads.len() + archived.len(), accepted.len());
    if crashes >= 40 {
        // The crash points found work in flight, and both ways out of
        // it were taken.
        assert!(
            tally.carried_on > 0 && tally.rolled_back > 0,
            "{}",
            tally.in_flight
        );
        assert!(
            ended * 2 > accepted.len(),
            "{ended} of {} ended",
            accepted.len()
        );
    }
    runtime.shutdown().await;
}
