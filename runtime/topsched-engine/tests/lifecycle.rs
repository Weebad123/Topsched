//! Signals in, notices out, workloads in, and the bootstrap of a
//! store.

// Tests change one field of a value at a time.
#![allow(clippy::field_reassign_with_default)]

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use common::*;
use topsched_engine::lifecycle_driver::{
    bootstrap, cluster_models, submit_workload, withdraw_workload, BroadcastSink, CollectingSink,
    Dropped, FanoutSink, NoticeId, NoticeSink, SignalInbox, TOPOLOGY_NAME,
};
use topsched_engine::snapshot_feed::{Mirror, WorkloadRecord, WorkloadStatus};
use topsched_engine::telemetry::EngineMetrics;
use topsched_engine::topsched_core::admission::CheckState;
use topsched_engine::topsched_core::prelude::*;
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::topsched_store::{KvStore, MemoryStore};
use topsched_engine::EngineError;

fn refused<T: std::fmt::Debug>(result: Result<T, EngineError>) -> String {
    match result {
        Err(EngineError::Refused(why)) => why,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn metric(metrics: &EngineMetrics, name: &str) -> u64 {
    metrics
        .encode_text()
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} ")))
        .unwrap_or_else(|| panic!("no metric {name}"))
        .parse()
        .unwrap()
}

// ---------------------------------------------------------------------
// The inbox
// ---------------------------------------------------------------------

fn fabric_ready(name: &str) -> Signal {
    Signal::FabricReady {
        allocation: aid(name),
    }
}

fn finished(name: &str) -> Signal {
    Signal::JobFinished {
        workload: wid(name),
    }
}

#[test]
fn the_inbox_is_bounded_and_counts_what_it_takes_and_drops() {
    let metrics = EngineMetrics::new();
    let inbox = SignalInbox::new(3, metrics.clone());
    assert_eq!((inbox.capacity(), inbox.len()), (3, 0));
    assert!(inbox.is_empty());

    for name in ["a", "b", "c"] {
        inbox.push(finished(name)).unwrap();
    }
    // Full: the signal comes back, and nothing in the inbox is lost
    // for it.
    assert_eq!(inbox.push(finished("d")), Err(Dropped(finished("d"))));
    assert_eq!(
        inbox.push(finished("d")).unwrap_err().to_string(),
        "the job-finished signal was dropped"
    );
    assert_eq!(inbox.len(), 3);
    assert_eq!(metric(&metrics, "topsched_signals_received_total"), 3);
    assert_eq!(metric(&metrics, "topsched_signals_dropped_total"), 2);

    // Drained, there is room again.
    assert_eq!(inbox.drain().len(), 3);
    assert!(inbox.is_empty());
    inbox.push(finished("d")).unwrap();
    assert_eq!(metric(&metrics, "topsched_signals_received_total"), 4);

    // An inbox with no room drops everything; one that counts nothing
    // still works.
    let none = SignalInbox::uncounted(0);
    assert!(none.push(finished("a")).is_err());
    let quiet = SignalInbox::uncounted(1);
    quiet.push(finished("a")).unwrap();
    assert_eq!(quiet.drain(), [finished("a")]);
}

#[test]
fn draining_gives_the_signals_once_each_in_the_order_a_cycle_applies_them() {
    let inbox = SignalInbox::uncounted(64);
    let check = Signal::AdmissionCheck {
        workload: wid("w1"),
        check: "budget".into(),
        state: CheckState::Ready,
    };
    let pushed = [
        Signal::Withdraw {
            workload: wid("w2"),
        },
        finished("w2"),
        Signal::ReleaseConfirmed {
            allocation: aid("x"),
        },
        finished("w1"),
        Signal::Started {
            allocation: aid("x"),
        },
        Signal::BindFailed {
            allocation: aid("x"),
            detail: "no device".into(),
        },
        Signal::Bound {
            allocation: aid("x"),
        },
        fabric_ready("y"),
        Signal::FabricFailed {
            allocation: aid("x"),
            detail: "port down".into(),
        },
        fabric_ready("x"),
        Signal::ScaleReplicas {
            workload: wid("w1"),
            replicas: 4,
        },
        Signal::SpareSwap {
            allocation: aid("x"),
            failed_gpu: GpuId::new(7),
        },
        Signal::CheckpointAck {
            workload: wid("w1"),
        },
        check.clone(),
        // Repeats, of the first and of the last.
        Signal::Withdraw {
            workload: wid("w2"),
        },
        check.clone(),
        fabric_ready("x"),
        fabric_ready("x"),
    ];
    for signal in pushed.clone() {
        inbox.push(signal).unwrap();
    }
    assert_eq!(inbox.len(), pushed.len());
    let drained = inbox.drain();
    let kinds: Vec<&str> = drained.iter().map(Signal::kind).collect();
    assert_eq!(
        kinds,
        [
            "admission-check",
            "fabric-ready",
            "fabric-ready",
            "fabric-failed",
            "bound",
            "bind-failed",
            "started",
            "checkpoint-ack",
            "spare-swap",
            "scale-replicas",
            "job-finished",
            "job-finished",
            "release-confirmed",
            "withdraw",
        ]
    );
    // Within a kind, by what the signal is about.
    assert_eq!(drained[1], fabric_ready("x"));
    assert_eq!(drained[2], fabric_ready("y"));
    assert_eq!(drained[10], finished("w1"));
    // Each once.
    let distinct: BTreeSet<String> = drained.iter().map(|signal| format!("{signal:?}")).collect();
    assert_eq!(distinct.len(), drained.len());
    assert!(inbox.drain().is_empty());

    // A scheduler takes them in exactly this order: the same signals
    // in any order of arrival drain alike.
    for signal in pushed.iter().rev().cloned() {
        inbox.push(signal).unwrap();
    }
    assert_eq!(inbox.drain(), drained);
}

#[test]
fn signals_that_differ_in_anything_are_both_kept() {
    let inbox = SignalInbox::uncounted(8);
    let scale = |replicas| Signal::ScaleReplicas {
        workload: wid("w"),
        replicas,
    };
    let failed = |detail: &str| Signal::FabricFailed {
        allocation: aid("x"),
        detail: detail.into(),
    };
    for signal in [
        scale(4),
        scale(8),
        scale(4),
        failed("a"),
        failed("b"),
        failed("a"),
    ] {
        inbox.push(signal).unwrap();
    }
    assert_eq!(
        inbox.drain(),
        [failed("a"), failed("b"), scale(4), scale(8)]
    );
}

#[test]
fn signals_put_back_come_first_and_are_not_counted_again() {
    let metrics = EngineMetrics::new();
    let inbox = SignalInbox::new(2, metrics.clone());
    inbox.push(finished("a")).unwrap();
    inbox.push(finished("b")).unwrap();
    let taken = inbox.drain();
    inbox.push(finished("c")).unwrap();
    inbox.push(finished("d")).unwrap();
    // Back they go, though the inbox is full: they were in it before.
    inbox.put_back(taken);
    inbox.put_back(Vec::new());
    assert_eq!(inbox.len(), 4);
    assert_eq!(metric(&metrics, "topsched_signals_received_total"), 4);
    assert_eq!(metric(&metrics, "topsched_signals_dropped_total"), 0);
    assert_eq!(
        inbox.drain(),
        [finished("a"), finished("b"), finished("c"), finished("d")]
    );
}

#[test]
fn a_closed_inbox_drops_what_is_pushed_and_keeps_what_it_has() {
    let metrics = EngineMetrics::new();
    let inbox = SignalInbox::new(8, metrics.clone());
    let clone = inbox.clone();
    inbox.push(finished("a")).unwrap();
    assert!(!inbox.is_closed());
    clone.close();
    assert!(inbox.is_closed());
    assert_eq!(inbox.push(finished("b")), Err(Dropped(finished("b"))));
    assert_eq!(metric(&metrics, "topsched_signals_dropped_total"), 1);
    assert_eq!(inbox.drain(), [finished("a")]);
}

#[tokio::test]
async fn a_push_wakes_whoever_waits_for_signals() {
    let inbox = SignalInbox::uncounted(8);
    let waiter = {
        let inbox = inbox.clone();
        tokio::spawn(async move {
            inbox.arrived().await;
            inbox.drain()
        })
    };
    tokio::task::yield_now().await;
    assert!(!waiter.is_finished());
    inbox.push(finished("a")).unwrap();
    let drained = tokio::time::timeout(std::time::Duration::from_secs(20), waiter)
        .await
        .expect("the push wakes the waiter")
        .unwrap();
    assert_eq!(drained, [finished("a")]);

    // A push with nobody waiting is remembered: the next wait returns
    // at once. So does closing.
    inbox.push(finished("b")).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(20), inbox.arrived())
        .await
        .unwrap();
    inbox.close();
    tokio::time::timeout(std::time::Duration::from_secs(20), inbox.arrived())
        .await
        .unwrap();
}

#[test]
fn pushes_from_many_threads_all_arrive() {
    let metrics = EngineMetrics::new();
    let inbox = SignalInbox::new(100_000, metrics.clone());
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let inbox = inbox.clone();
            scope.spawn(move || {
                for index in 0..1_000 {
                    inbox.push(finished(&format!("w{thread}-{index}"))).unwrap();
                }
            });
        }
    });
    assert_eq!(inbox.drain().len(), 8_000);
    assert_eq!(metric(&metrics, "topsched_signals_received_total"), 8_000);
}

// ---------------------------------------------------------------------
// Notices
// ---------------------------------------------------------------------

fn id(cycle: u64, seq: u32, index: u32) -> NoticeId {
    NoticeId { cycle, seq, index }
}

fn release(name: &str) -> Notice {
    Notice::ReleaseRequested {
        allocation: aid(name),
    }
}

#[test]
fn notice_ids_order_as_the_notices_were_decided() {
    let mut ids = vec![
        id(2, 0, 0),
        id(1, 9, 9),
        id(1, 2, 0),
        id(1, 1, 5),
        id(1, 1, 0),
    ];
    ids.sort();
    assert_eq!(
        ids,
        [
            id(1, 1, 0),
            id(1, 1, 5),
            id(1, 2, 0),
            id(1, 9, 9),
            id(2, 0, 0)
        ]
    );
    assert_eq!(id(7, 3, 1).to_string(), "7.3.1");
    let json = serde_json::to_string(&id(7, 3, 1)).unwrap();
    assert_eq!(json, r#"{"cycle":7,"seq":3,"index":1}"#);
    assert_eq!(
        serde_json::from_str::<NoticeId>(&json).unwrap(),
        id(7, 3, 1)
    );
}

#[test]
fn a_collecting_sink_keeps_every_notice_in_order() {
    let sink = CollectingSink::new();
    assert!(sink.is_empty());
    sink.send(id(1, 0, 0), &release("a"));
    sink.send(id(1, 0, 1), &release("b"));
    // The same notice again is the same ID again: a receiver can tell.
    sink.send(id(1, 0, 0), &release("a"));
    assert_eq!(sink.len(), 3);
    assert_eq!(
        sink.notices(),
        [
            (id(1, 0, 0), release("a")),
            (id(1, 0, 1), release("b")),
            (id(1, 0, 0), release("a"))
        ]
    );
    let distinct: BTreeSet<NoticeId> = sink.notices().iter().map(|(id, _)| *id).collect();
    assert_eq!(distinct.len(), 2);
    assert_eq!(sink.take().len(), 3);
    assert!(sink.is_empty());
}

#[tokio::test]
async fn a_broadcast_sink_hands_every_notice_to_every_subscriber() {
    let sink = BroadcastSink::new(8);
    assert_eq!((sink.capacity(), sink.subscribers()), (8, 0));
    // Nobody listens: the notice is dropped, and nothing fails.
    sink.send(id(1, 0, 0), &release("early"));

    let mut first = sink.subscribe();
    let mut second = sink.subscribe();
    assert_eq!(sink.subscribers(), 2);
    sink.send(id(1, 1, 0), &release("a"));
    sink.send(id(1, 1, 1), &release("b"));
    for receiver in [&mut first, &mut second] {
        assert_eq!(receiver.recv().await.unwrap(), (id(1, 1, 0), release("a")));
        assert_eq!(receiver.recv().await.unwrap(), (id(1, 1, 1), release("b")));
    }
    // A subscriber sees what is sent after it subscribed.
    let mut late = sink.subscribe();
    sink.send(id(2, 0, 0), &release("c"));
    assert_eq!(late.recv().await.unwrap(), (id(2, 0, 0), release("c")));

    // Closed: what was sent is still read, then the stream ends.
    sink.send(id(2, 0, 1), &release("d"));
    sink.close();
    sink.send(id(3, 0, 0), &release("after"));
    assert_eq!(late.recv().await.unwrap(), (id(2, 0, 1), release("d")));
    assert!(matches!(
        late.recv().await,
        Err(tokio::sync::broadcast::error::RecvError::Closed)
    ));
    assert!(matches!(
        sink.subscribe().recv().await,
        Err(tokio::sync::broadcast::error::RecvError::Closed)
    ));
    assert_eq!(sink.subscribers(), 0);
}

#[tokio::test]
async fn a_subscriber_that_falls_behind_is_told_how_far() {
    let sink = BroadcastSink::new(4);
    let mut slow = sink.subscribe();
    for index in 0..10 {
        sink.send(id(1, 0, index), &release("a"));
    }
    match slow.recv().await {
        Err(tokio::sync::broadcast::error::RecvError::Lagged(missed)) => assert_eq!(missed, 6),
        other => panic!("expected to be told of the lag, got {other:?}"),
    }
    // And goes on from the oldest still there, in order.
    for index in 6..10 {
        assert_eq!(slow.recv().await.unwrap().0, id(1, 0, index));
    }
    // A capacity of zero is one, not a panic.
    assert_eq!(BroadcastSink::new(0).capacity(), 1);
}

#[test]
fn a_fanout_sink_hands_on_to_each_of_its_sinks() {
    let (one, two) = (
        Arc::new(CollectingSink::new()),
        Arc::new(CollectingSink::new()),
    );
    let fanout = FanoutSink::new(vec![one.clone(), two.clone()]);
    fanout.send(id(1, 0, 0), &release("a"));
    // A sink behind an `Arc` is a sink.
    let shared: Arc<dyn NoticeSink> = Arc::new(fanout);
    shared.send(id(1, 0, 1), &release("b"));
    assert_eq!(one.notices(), two.notices());
    assert_eq!(one.len(), 2);
    FanoutSink::default().send(id(1, 0, 0), &release("nobody"));
}

// ---------------------------------------------------------------------
// Submitting and withdrawing
// ---------------------------------------------------------------------

fn job(name: &str) -> Workload {
    spec(name, "a", "normal", WorkloadKind::Batch, 4, 1, NOW)
}

#[test]
fn a_submitted_workload_waits_in_its_queue() {
    let (store, _) = bootstrapped(2, 2);
    let mirror = load(&store);
    assert_eq!(cluster_models(&mirror.topology), BTreeSet::from([H100]));
    let before = store.current_revision();
    let revision = submit_workload(&*store, &mirror, job("w1"), at(NOW + 5)).unwrap();
    assert_eq!(revision, before.checked_next().unwrap());

    let after = load(&store);
    let (record, written) = &after.records[&wid("w1")];
    assert_eq!(*written, revision);
    assert_eq!(record.spec, job("w1"));
    let WorkloadStatus::Pending(entry) = &record.status else {
        panic!("the record is {}", record.status.kind());
    };
    assert_eq!(entry.queue, qid("a"));
    assert_eq!((entry.gpus, entry.class_value, entry.attempts), (4, 200, 0));
    assert_eq!(entry.submitted_at, at(NOW));
    // It waits since the scheduler got it.
    assert_eq!(entry.pending_since, at(NOW + 5));
    assert_eq!(after.queues.pending_count(&qid("a")), 1);
    assert_eq!(after.check(), Vec::<String>::new());
    after
        .cycle_inputs(Vec::new(), at(NOW + 5), Epoch::new(1), 1)
        .validate()
        .unwrap();

    // A sender that backdates a workload gains nothing by it; one
    // whose clock is ahead keeps its own time.
    let backdated = spec("w2", "a", "normal", WorkloadKind::Batch, 1, 1, 5);
    submit_workload(&*store, &mirror, backdated, at(NOW)).unwrap();
    let ahead = spec("w3", "a", "normal", WorkloadKind::Batch, 1, 1, NOW + HOUR);
    submit_workload(&*store, &mirror, ahead, at(NOW)).unwrap();
    let after = load(&store);
    let since = |name: &str| after.queues.pending()[&wid(name)].pending_since;
    assert_eq!(since("w2"), at(NOW));
    assert_eq!(since("w3"), at(NOW + HOUR));
}

#[test]
fn a_workload_that_does_not_fit_the_registries_is_refused_and_nothing_written() {
    let (store, _) = bootstrapped(2, 2);
    let mirror = load(&store);
    let before = store.current_revision();
    let with = |queue: &str, class: &str| spec("w1", queue, class, WorkloadKind::Batch, 1, 1, NOW);

    let why = refused(submit_workload(
        &*store,
        &mirror,
        with("nowhere", "normal"),
        at(NOW),
    ));
    assert!(why.contains("w1") && why.contains("nowhere"), "{why}");
    let why = refused(submit_workload(
        &*store,
        &mirror,
        with("a", "urgent"),
        at(NOW),
    ));
    assert!(why.contains("urgent"), "{why}");

    // A queue of another tenant, and one that does not allow the class.
    let other_tenant = Workload::new(
        wid("w1"),
        "globex".parse().unwrap(),
        "research".parse().unwrap(),
        qid("a"),
        "normal".parse().unwrap(),
        WorkloadKind::Batch,
        vec![RoleSet::new("worker", 1, 1, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        at(NOW),
    )
    .unwrap();
    let why = refused(submit_workload(&*store, &mirror, other_tenant, at(NOW)));
    assert!(why.contains("globex") || why.contains("tenant"), "{why}");

    assert_eq!(store.current_revision(), before);
    assert!(load(&store).records.is_empty());
}

#[test]
fn a_workload_is_submitted_once_whatever_became_of_it() {
    let (store, queues) = bootstrapped(2, 2);
    let mirror = load(&store);
    submit_workload(&*store, &mirror, job("w1"), at(NOW)).unwrap();
    let before = store.current_revision();

    // Again, the same or another spec under the same ID, and against a
    // mirror that has not seen the first: the store decides.
    for again in [
        job("w1"),
        spec("w1", "b", "low", WorkloadKind::Batch, 1, 1, NOW),
    ] {
        let why = refused(submit_workload(&*store, &mirror, again, at(NOW)));
        assert_eq!(why, "workload w1 already exists");
    }
    assert_eq!(store.current_revision(), before);
    assert_eq!(load(&store).records[&wid("w1")].0.spec, job("w1"));

    // Nor over one that runs, or one that has ended.
    let runs = spec("w2", "a", "normal", WorkloadKind::Batch, 1, 1, NOW);
    let over = WorkloadRecord {
        spec: job("w3"),
        status: WorkloadStatus::Ended,
    };
    let mut ops = put_allocation(&allocation("w2", &[0], AllocationState::Running));
    ops.extend([
        put_record(&running_record(&runs, &queues, NOW)),
        put_record(&over),
    ]);
    write(&*store, ops);
    for taken in ["w2", "w3"] {
        let why = refused(submit_workload(&*store, &mirror, job(taken), at(NOW)));
        assert!(why.contains("already exists"), "{why}");
    }
}

#[test]
fn of_many_submitting_one_id_at_once_one_gets_through() {
    let (store, _) = bootstrapped(2, 2);
    let mirror = load(&store);
    let start = std::sync::Barrier::new(8);
    let results: Vec<Result<Revision, EngineError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    submit_workload(&*store, &mirror, job("w1"), at(NOW))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });
    assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
    assert_eq!(load(&store).records.len(), 1);
}

#[test]
fn withdrawing_asks_the_next_cycle_and_only_for_a_workload_that_lives() {
    let (store, _) = bootstrapped(2, 2);
    let mirror = load(&store);
    let inbox = SignalInbox::uncounted(1);
    submit_workload(&*store, &mirror, job("w1"), at(NOW)).unwrap();
    let before = store.current_revision();

    let why = refused(withdraw_workload(&*store, &inbox, &wid("nobody")));
    assert_eq!(why, "there is no workload nobody");
    assert!(inbox.is_empty());

    withdraw_workload(&*store, &inbox, &wid("w1")).unwrap();
    // Nothing is written: the cycle decides.
    assert_eq!(store.current_revision(), before);
    assert_eq!(inbox.len(), 1);
    // No room for a second.
    let why = refused(withdraw_workload(&*store, &inbox, &wid("w1")));
    assert!(why.contains("withdraw") && why.contains("full"), "{why}");
    assert_eq!(
        inbox.drain(),
        [Signal::Withdraw {
            workload: wid("w1")
        }]
    );

    let over = WorkloadRecord {
        spec: job("w2"),
        status: WorkloadStatus::Ended,
    };
    write(&*store, vec![put_record(&over)]);
    let why = refused(withdraw_workload(&*store, &inbox, &wid("w2")));
    assert_eq!(why, "workload w2 has already ended");
    assert!(inbox.is_empty());
}

// ---------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------

fn boot(
    store: &MemoryStore,
    queues: &[Queue],
) -> Result<topsched_engine::lifecycle_driver::BootstrapReport, EngineError> {
    bootstrap(
        store,
        &hgx_spec(2, 2),
        &[tenant()],
        queues,
        &classes(),
        &PolicyConfig::default(),
    )
}

fn bootstrap_error<T: std::fmt::Debug>(result: Result<T, EngineError>) -> String {
    match result {
        Err(EngineError::Bootstrap(why)) => why,
        other => panic!("expected a Bootstrap error, got {other:?}"),
    }
}

fn two_queues() -> Vec<Queue> {
    vec![queue("a", 16, 32), queue("b", 16, 32)]
}

#[test]
fn a_bootstrapped_store_is_one_an_engine_starts_on() {
    let store = MemoryStore::default();
    assert!(Mirror::load(&store, &policy_ref()).is_err());
    let report = boot(&store, &two_queues()).unwrap();
    assert!(!report.was_bootstrapped());
    // Classes, the tenant, the queues, the policy, the carried state,
    // the usage history and, last, the topology.
    assert_eq!(report.written.len(), 3 + 1 + 2 + 1 + 1 + 1 + 1);
    assert_eq!(
        report.written.last().unwrap(),
        &format!("/v1/topology/{TOPOLOGY_NAME}")
    );
    assert!(report.kept.is_empty() && report.differing.is_empty());

    let mirror = load(&store);
    assert_eq!(mirror.topology.gpu_count(), 32);
    assert_eq!(mirror.queue_registry.queues(), &two_queues()[..]);
    assert_eq!(mirror.priorities.len(), 3);
    assert_eq!(mirror.policy, PolicyConfig::default());
    assert_eq!(mirror.carry, CarryState::default());
    assert_eq!(mirror.history.last_update(), Timestamp::UNIX_EPOCH);
    assert_eq!(mirror.check(), Vec::<String>::new());
    mirror
        .cycle_inputs(Vec::new(), at(NOW), Epoch::new(1), 1)
        .validate()
        .unwrap();
}

#[test]
fn bootstrapping_again_writes_nothing() {
    let store = MemoryStore::default();
    let first = boot(&store, &two_queues()).unwrap();
    let revision = store.current_revision();
    let before = store.snapshot_bytes().unwrap();
    for _ in 0..3 {
        let again = boot(&store, &two_queues()).unwrap();
        assert!(again.was_bootstrapped());
        assert!(again.written.is_empty() && again.differing.is_empty());
        assert_eq!(again.kept, first.written);
    }
    // Not a revision, not a byte: a watcher is told of nothing.
    assert_eq!(store.current_revision(), revision);
    assert_eq!(store.snapshot_bytes().unwrap(), before);
}

#[test]
fn a_bootstrap_does_not_overwrite_a_cluster_that_runs() {
    let store = MemoryStore::default();
    boot(&store, &two_queues()).unwrap();
    // The cluster has run: there is carried state, and an operator has
    // changed a queue.
    let carry = CarryState {
        cycle_counter: 41,
        ..CarryState::default()
    };
    let changed = queue("a", 8, 32);
    write(
        &store,
        vec![
            put(&Key::carry(), &carry),
            put(&Key::queue(changed.id()), &changed),
        ],
    );
    let revision = store.current_revision();

    let report = boot(&store, &two_queues()).unwrap();
    assert_eq!(report.differing, ["/v1/queue/a"]);
    assert!(report.written.is_empty());
    assert_eq!(store.current_revision(), revision);
    let mirror = load(&store);
    assert_eq!(mirror.carry, carry);
    assert_eq!(mirror.queue_registry.get(&qid("a")), Some(&changed));
}

#[test]
fn an_interrupted_bootstrap_is_finished_by_calling_again() {
    // A store that fails after so many writes, at every point a
    // bootstrap can be interrupted.
    let whole = {
        let store = MemoryStore::default();
        boot(&store, &two_queues()).unwrap().written
    };
    for done in 0..whole.len() {
        let store = MemoryStore::default();
        // The first `done` keys, as an interrupted bootstrap leaves
        // them: in its order, the topology last.
        let full = MemoryStore::default();
        boot(&full, &two_queues()).unwrap();
        for key in &whole[..done] {
            let kv = full.get(key.as_bytes(), None).unwrap().unwrap();
            write(
                &store,
                vec![topsched_engine::topsched_store::txn::Op::put(
                    kv.key, kv.value,
                )],
            );
        }
        // Half done, no engine starts: the topology is not there.
        assert!(
            Mirror::load(&store, &policy_ref()).is_err(),
            "after {done} keys"
        );

        let report = boot(&store, &two_queues()).unwrap();
        assert_eq!(report.kept, whole[..done], "after {done} keys");
        assert_eq!(report.written, whole[done..], "after {done} keys");
        let mirror = load(&store);
        assert_eq!(mirror.check(), Vec::<String>::new());
        assert_eq!(
            mirror
                .differences(&{
                    let mut expected = load(&full);
                    expected.revision = mirror.revision;
                    expected
                })
                .into_iter()
                .filter(|part| part != "snapshot revision")
                .collect::<Vec<_>>(),
            Vec::<String>::new()
        );
    }
}

#[test]
fn a_bootstrap_checks_everything_before_it_writes_anything() {
    type Spoil = fn() -> Result<topsched_engine::lifecycle_driver::BootstrapReport, EngineError>;
    fn on(
        topology: &topsched_engine::topsched_core::topology::TopologySpec,
        tenants: &[Tenant],
        queues: &[Queue],
        classes: &[PriorityClass],
        policy: &PolicyConfig,
    ) -> (
        Result<topsched_engine::lifecycle_driver::BootstrapReport, EngineError>,
        Revision,
    ) {
        let store = MemoryStore::default();
        let result = bootstrap(&store, topology, tenants, queues, classes, policy);
        (result, store.current_revision())
    }
    let _: Option<Spoil> = None;
    let good_policy = PolicyConfig::default();
    let mut bad_policy = PolicyConfig::default();
    bad_policy.max_cycle_work_units = 0;
    let mut two_classes = classes();
    two_classes.push(classes()[0].clone());

    let cases = [
        (
            "a topology that cannot be built",
            on(
                &hgx_spec(0, 2),
                &[tenant()],
                &two_queues(),
                &classes(),
                &good_policy,
            ),
        ),
        (
            "a queue of a tenant that is not given",
            on(
                &hgx_spec(2, 2),
                &[],
                &two_queues(),
                &classes(),
                &good_policy,
            ),
        ),
        (
            "a queue that allows a class that is not given",
            on(
                &hgx_spec(2, 2),
                &[tenant()],
                &two_queues(),
                &classes()[..2],
                &good_policy,
            ),
        ),
        (
            "a class given twice",
            on(
                &hgx_spec(2, 2),
                &[tenant()],
                &two_queues(),
                &two_classes,
                &good_policy,
            ),
        ),
        (
            "a queue given twice",
            on(
                &hgx_spec(2, 2),
                &[tenant()],
                &[queue("a", 1, 2), queue("a", 1, 2)],
                &classes(),
                &good_policy,
            ),
        ),
        (
            "an invalid policy",
            on(
                &hgx_spec(2, 2),
                &[tenant()],
                &two_queues(),
                &classes(),
                &bad_policy,
            ),
        ),
    ];
    for (what, (result, revision)) in cases {
        let why = bootstrap_error(result);
        assert!(!why.is_empty(), "{what}");
        assert_eq!(revision, Revision::ZERO, "{what}: something was written");
    }
}

#[test]
fn a_bootstrap_refuses_another_topology_or_policy_than_the_stored_one() {
    let store = MemoryStore::default();
    boot(&store, &two_queues()).unwrap();
    let revision = store.current_revision();

    // Another cluster under the same name.
    let why = bootstrap_error(bootstrap(
        &store,
        &hgx_spec(4, 2),
        &[tenant()],
        &two_queues(),
        &classes(),
        &PolicyConfig::default(),
    ));
    assert!(why.contains("different topology"), "{why}");

    // Other rules under the same name and version.
    let mut changed = PolicyConfig::default();
    changed.preemption_enabled = false;
    let why = bootstrap_error(bootstrap(
        &store,
        &hgx_spec(2, 2),
        &[tenant()],
        &two_queues(),
        &classes(),
        &changed,
    ));
    assert!(
        why.contains("default@1") && why.contains("new version"),
        "{why}"
    );
    assert_eq!(store.current_revision(), revision);

    // A new version is a new key: written, beside the old one.
    changed.version = 2;
    let report = bootstrap(
        &store,
        &hgx_spec(2, 2),
        &[tenant()],
        &two_queues(),
        &classes(),
        &changed,
    )
    .unwrap();
    assert_eq!(report.written, ["/v1/policy/default:0000000002"]);

    // A store that holds a topology under another name is not given a
    // second.
    let other = MemoryStore::default();
    write(
        &other,
        vec![put(&Key::topology("legacy").unwrap(), &hgx_spec(2, 2))],
    );
    let why = bootstrap_error(boot(&other, &two_queues()));
    assert!(why.contains("/v1/topology/legacy"), "{why}");
    assert_eq!(other.current_revision(), Revision::new(1));
}
