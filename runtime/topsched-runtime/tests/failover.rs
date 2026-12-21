//! Failover: two schedulers on one store, and the one that leads
//! stalls.
//!
//! [`LiveRuntime::start_pair`] gives two nodes that share a store in
//! memory, a manual clock and an agent. Node A leads and runs work.
//! Then A's writes are held: its keepalives no longer reach the store.
//! The clock is moved past the lease, node B takes over, A's writes
//! are let through late, and the work goes on under B.
//!
//! For every seed, with the moment of the stall drawn from it:
//!
//! * the leadership changes within `ttl + reaper_every` of the stall,
//!   and not before the lease could have run out;
//! * the epoch of the new term is greater than that of the old;
//! * no write of the deposed node succeeds: not those it had under
//!   way, which reach the store late, and not writes made under its
//!   fence afterwards;
//! * the invariants hold on the store at every moment;
//! * a client of node A is told `NotLeader` by calls only a leader
//!   answers, and the same calls succeed against node B.
//!
//! `TOPSCHED_FAILOVER_SEEDS` sets the number of seeds; 50 if it is not
//! set.

mod common;

use std::collections::BTreeSet;
use std::time::Instant;

use common::{assert_invariants, tick, Stored};
use topsched_runtime::client::{ClientConfig, ClientError, RetryPolicy, RuntimeClient};
use topsched_runtime::core::cycle::rng::{DetRng, SplitMix64};
use topsched_runtime::embedded::{AgentBehaviour, DelayRange, LiveClock, LiveConfig, LiveRuntime};
use topsched_runtime::engine::leader::{leader_key, LeaderRecord};
use topsched_runtime::prelude::*;
use topsched_runtime::store::{Compare, Op, TxnRequest};
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory};

/// The lease, in milliseconds of the clock.
const TTL: u64 = 2_000;
const KEEPALIVE_EVERY: u64 = 500;
const REAPER_EVERY: u64 = 200;
/// How far the clock is moved at a time. It divides the three above,
/// so that what is due at a time is done at that time.
const TICK: u64 = 100;

fn seeds() -> u64 {
    std::env::var("TOPSCHED_FAILOVER_SEEDS")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(50)
}

fn bundle() -> BootstrapBundle {
    BootstrapBundle::standard(ClusterPreset::HgxSu)
}

/// A pair, the node that leads first.
async fn pair(seed: u64) -> (LiveRuntime, LiveRuntime) {
    let mut config = LiveConfig {
        bundle: Some(bundle()),
        agent: Some(AgentBehaviour {
            fabric_delay_ms: DelayRange::new(50, 300),
            bind_delay_ms: DelayRange::new(50, 200),
            start_delay_ms: DelayRange::new(50, 300),
            fabric_failure_bp: 0,
            checkpoint_ack_delay_ms: DelayRange::new(50, 200),
            release_delay_ms: DelayRange::new(50, 200),
            ..AgentBehaviour::default().with_seed(seed)
        }),
        clock: LiveClock::Manual,
        ..LiveConfig::default()
    };
    let engine = &mut config.api.engine;
    engine.leader.ttl = DurationMs::from_millis(TTL);
    engine.leader.keepalive_every = DurationMs::from_millis(KEEPALIVE_EVERY);
    engine.leader.reaper_every = DurationMs::from_millis(REAPER_EVERY);
    engine.cycle.interval = DurationMs::from_millis(500);
    let (first, second) = LiveRuntime::start_pair(config).await.expect("a pair");
    for _ in 0..3 {
        tick(&[&first, &second], TICK).await;
    }
    assert!(first.leads() != second.leads(), "one of the pair leads");
    if first.leads() {
        (first, second)
    } else {
        (second, first)
    }
}

/// A client of `runtime` that asks once: what it is told is what the
/// node said.
async fn client_of(runtime: &LiveRuntime) -> RuntimeClient {
    let mut config = ClientConfig::new(format!("http://{}", runtime.grpc_addr()));
    config.retry = RetryPolicy::NEVER;
    RuntimeClient::connect(config).await.expect("a client")
}

/// Checks the invariants on the store the pair shares.
fn check(runtime: &LiveRuntime, checks: &mut u64, context: &str) {
    let violations = assert_invariants(&*runtime.store(), None);
    assert!(
        violations.is_empty(),
        "{context}: {} invariant violation(s):\n  {}",
        violations.len().saturating_sub(1),
        violations.join("\n  ")
    );
    *checks += 1;
}

fn read(runtime: &LiveRuntime) -> Stored {
    let mut unreadable = Vec::new();
    let stored = Stored::read(&*runtime.store(), None, &mut unreadable);
    assert!(unreadable.is_empty(), "{unreadable:?}");
    stored
}

/// Who the store says leads.
fn leader_in_store(runtime: &LiveRuntime) -> Option<LeaderRecord> {
    let kv = runtime.store().get(&leader_key(), None).unwrap()?;
    Some(LeaderRecord::decode(&kv.value).expect("a leader record"))
}

#[derive(Default)]
struct Tally {
    checks: u64,
    /// The quickest and the slowest takeover, on the clock.
    quickest: u64,
    slowest: u64,
    /// Writes of the deposed node that were held, went to the store
    /// late, and succeeded there.
    held: u64,
    late: u64,
    late_succeeded: u64,
    /// Writes made under the deposed node's fence, and those of them
    /// the store took.
    fenced: u64,
    fenced_succeeded: u64,
    workloads: u64,
    resyncs: u64,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_leader_that_stalls_is_replaced_and_its_late_writes_are_fenced() {
    let seeds = seeds();
    let started = Instant::now();
    let mut tally = Tally {
        quickest: u64::MAX,
        ..Tally::default()
    };
    for seed in 0..seeds {
        let context = format!("seed {seed}");
        let mut rng = SplitMix64::for_stream(seed, "failover");
        let mut factory = WorkloadFactory::new(&bundle(), seed);
        let (a, b) = pair(seed).await;
        let nodes = [&a, &b];
        let checks = &mut tally.checks;

        // Node A leads, and work is handed to it and runs.
        let on_a = client_of(&a).await;
        let epoch_a = a.engine().status().epoch.expect("the leader has an epoch");
        let record_a = leader_in_store(&a).expect("somebody leads");
        assert_eq!(
            (record_a.node_id.as_str(), record_a.epoch),
            (a.node_id(), epoch_a)
        );
        // The fence every write of A's term carries: the leader key
        // holds A's record.
        let fence_a = a.store().get(&leader_key(), None).unwrap().unwrap().value;
        let mut gangs: Vec<WorkloadId> = Vec::new();
        let mut hand_in =
            |factory: &mut WorkloadFactory, rng: &mut SplitMix64, now: Timestamp| -> Workload {
                let queue = ["research-batch", "research-prod", "platform"][rng.below(3) as usize];
                factory.use_queue(queue).unwrap();
                let tp = [1, 2, 4, 8][rng.below(4) as usize];
                let runtime = DurationMs::from_millis(2_000 + rng.below(5_000));
                let gang = factory
                    .at(now)
                    .training(tp * 2, tp, 1, Some(runtime))
                    .unwrap();
                gangs.push(gang.id().clone());
                gang
            };
        for _ in 0..4 + rng.below(4) {
            let gang = hand_in(&mut factory, &mut rng, a.now());
            on_a.submit(gang).await.expect("node A takes a submission");
        }
        let service = factory.at(a.now()).inference(2, 2).unwrap();
        let (service, _) = on_a.submit(service).await.unwrap();
        // The stall comes at any moment of the next three seconds:
        // with work placed, starting, running or ending.
        for _ in 0..5 + rng.below(30) {
            tick(&nodes, TICK).await;
            check(&a, checks, &context);
        }
        assert!(a.leads() && !b.leads(), "{context}");
        let before_stall: BTreeSet<AllocationId> = read(&a).allocations.into_keys().collect();
        assert!(!before_stall.is_empty(), "{context}: work was placed");

        // A's writes are held: its keepalives stop.
        a.pause_writes();
        let stalled_at = a.now();
        let mut took = 0;
        while !b.leads() {
            assert!(
                took < TTL + REAPER_EVERY,
                "{context}: node B does not lead {took} ms after the stall"
            );
            tick(&nodes, TICK).await;
            took += TICK;
            check(&a, checks, &context);
        }
        assert_eq!(a.now().saturating_sub(stalled_at).as_millis(), took);
        // Within the lease and one round of the reaper; and not before
        // the lease could have run out, which is its length after A's
        // last keepalive.
        assert!(took <= TTL + REAPER_EVERY, "{context}: {took} ms");
        assert!(took + KEEPALIVE_EVERY + TICK >= TTL, "{context}: {took} ms");
        tally.quickest = tally.quickest.min(took);
        tally.slowest = tally.slowest.max(took);

        // The epochs go up, and the store says B leads.
        let epoch_b = b.engine().status().epoch.expect("the leader has an epoch");
        assert!(epoch_b > epoch_a, "{context}: {epoch_a} then {epoch_b}");
        let record_b = leader_in_store(&b).expect("somebody leads");
        assert_eq!(
            (record_b.node_id.as_str(), record_b.epoch),
            (b.node_id(), epoch_b)
        );
        let taken_over_at = b.store().current_revision();

        // Writes made under A's fence now are refused, whatever they
        // are: a workload's record, an allocation, a claim, the
        // carried state.
        let ghost: WorkloadId = "ghost".parse().unwrap();
        let stale: Vec<Op> = vec![
            Op::put(Key::workload(&ghost).to_bytes(), b"late".to_vec()),
            Op::put(
                Key::allocation(&"ghost-c1".parse().unwrap()).to_bytes(),
                b"late".to_vec(),
            ),
            Op::put(Key::gpu_claim(GpuId::new(0)).to_bytes(), b"late".to_vec()),
            Op::delete(Key::gpu_claim(GpuId::new(1)).to_bytes()),
            Op::put(Key::carry().to_bytes(), b"late".to_vec()),
        ];
        for op in stale {
            let late =
                TxnRequest::when([Compare::value_is(leader_key(), fence_a.clone())]).then([op]);
            let answer = b.store().txn(late).expect("the store answers");
            tally.fenced += 1;
            tally.fenced_succeeded += u64::from(answer.succeeded);
        }
        assert_eq!(b.store().current_revision(), taken_over_at, "{context}");
        check(&b, checks, &context);

        // A's own writes, held since the stall, reach the store late.
        let held = a.write_stats();
        assert!(held.held >= 1, "{context}: {held:?}");
        a.resume_writes();
        for _ in 0..3 {
            tick(&nodes, TICK).await;
            check(&a, checks, &context);
        }
        let stats = a.write_stats();
        assert_eq!(
            (stats.late, stats.dropped),
            (stats.held, 0),
            "{context}: {stats:?}"
        );
        // None of them changed the store.
        assert_eq!(stats.late_succeeded, 0, "{context}: {stats:?}");
        tally.held += stats.held;
        tally.late += stats.late;
        tally.late_succeeded += stats.late_succeeded;
        // A knows it has been deposed; B leads on.
        assert!(!a.leads() && b.leads(), "{context}");
        assert_eq!(leader_in_store(&b), Some(record_b.clone()), "{context}");

        // A client of A is told so by what only a leader answers, and
        // is answered by what any node answers.
        let refused = on_a.trigger_cycle().await.unwrap_err();
        assert!(
            matches!(refused, ClientError::NotLeader),
            "{context}: {refused:?}"
        );
        let status = on_a.cluster_status().await.unwrap();
        assert!(!status.leader, "{context}");
        // Pointed at B, the same client code succeeds.
        let on_b = client_of(&b).await;
        assert!(on_b.trigger_cycle().await.unwrap(), "{context}");
        assert!(on_b.cluster_status().await.unwrap().leader, "{context}");
        for _ in 0..2 + rng.below(3) {
            let gang = hand_in(&mut factory, &mut rng, b.now());
            on_b.submit(gang).await.expect("node B takes a submission");
        }

        // All the work goes on: every gang, of before the stall and of
        // after, runs to its end, and the service runs.
        let mut waited = 0;
        loop {
            let stored = read(&b);
            let ended = gangs
                .iter()
                .filter(|id| !stored.workloads[*id].is_live())
                .count();
            if ended == gangs.len() {
                assert!(
                    matches!(
                        stored.workloads[&service].status,
                        WorkloadStatus::Running { .. }
                    ),
                    "{context}: the service runs"
                );
                // What was placed since B took over was placed by B.
                for (id, allocation) in &stored.allocations {
                    let by = allocation.epoch().get();
                    if before_stall.contains(id) {
                        assert_eq!(by, epoch_a, "{context}: {id}");
                    } else {
                        assert_eq!(by, epoch_b, "{context}: {id} was placed after the takeover");
                    }
                }
                break;
            }
            assert!(
                waited < 120_000,
                "{context}: {ended} of {} gangs ended in two minutes after the takeover",
                gangs.len()
            );
            tick(&nodes, 5 * TICK).await;
            waited += 5 * TICK;
            check(&b, checks, &context);
        }
        // A wrote nothing more under its old term, and still follows.
        assert_eq!(a.write_stats().late_succeeded, 0, "{context}");
        assert!(!a.leads() && b.leads(), "{context}");
        assert_eq!(b.engine().status().epoch, Some(epoch_b), "{context}");
        tally.workloads += gangs.len() as u64 + 1;
        tally.resyncs += b.agent_stats().resyncs;

        drop((on_a, on_b));
        a.shutdown().await;
        b.shutdown().await;
    }

    println!(
        "failover: {seeds} seeds in {:?}; the follower led {} to {} ms after the stall (lease \
         {TTL} ms, reaper every {REAPER_EVERY} ms); {} writes of the deposed leader were held \
         and {} reached the store late, {} of them succeeded; {} writes under its fence, {} \
         succeeded; {} workloads ran on to their end; {} states of the store checked, 0 \
         invariant violations",
        started.elapsed(),
        tally.quickest,
        tally.slowest,
        tally.held,
        tally.late,
        tally.late_succeeded,
        tally.fenced,
        tally.fenced_succeeded,
        tally.workloads,
        tally.checks,
    );
    assert_eq!(tally.late_succeeded + tally.fenced_succeeded, 0);
    assert_eq!(tally.fenced, seeds * 5);
    assert!(tally.late >= seeds);
    // The agent began again under the new leader, every time.
    assert!(tally.resyncs >= seeds, "{} resyncs", tally.resyncs);
}
