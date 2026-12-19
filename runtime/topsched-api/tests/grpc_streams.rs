//! The two streaming RPCs, over a loopback socket: that a stream is
//! whole, in order and only what its caller may see; that it replays,
//! ends and is cut off as the feeds say; and how fast it goes.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::broadcast;
use tonic::{Code, Streaming};

use common::grpc::{config, leading, Served, GLOBEX_USER_TOKEN};
use common::{inference, job, Harness, ACME_USER_TOKEN, USER_TOKEN, VIEWER_TOKEN};
use topsched_api::streams::{
    DecisionFeed, FeedOptions, NoticeFeed, NoticeItem, StoreTenants, NOT_BUFFERED,
};
use topsched_api::topsched_engine::topsched_core::cycle::decisions::DecisionKind;
use topsched_api::topsched_engine::topsched_core::prelude::{DecisionRecord, Notice};
use topsched_api::topsched_engine::topsched_store::KvStore;
use topsched_api::topsched_engine::NoticeId;
use topsched_api::topsched_model::ids::{Revision, WorkloadId};
use topsched_api::topsched_proto::prost::Message;
use topsched_api::topsched_proto::v1;
use topsched_api::ApiState;

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

fn submit(
    workload: &topsched_api::topsched_model::workload::Workload,
) -> v1::SubmitWorkloadRequest {
    v1::SubmitWorkloadRequest {
        workload: Some(v1::Workload::from(workload)),
    }
}

async fn decisions_of(
    served: &Served,
    token: &str,
    workload: Option<&str>,
) -> Streaming<v1::WatchDecisionsResponse> {
    served
        .scheduler(Some(token))
        .await
        .watch_decisions(v1::WatchDecisionsRequest {
            workload_id: workload.map(str::to_owned),
            from_cycle: None,
        })
        .await
        .unwrap()
        .into_inner()
}

async fn notices_of(
    served: &Served,
    token: &str,
    from_cycle: Option<u64>,
) -> Streaming<v1::WatchNoticesResponse> {
    served
        .scheduler(Some(token))
        .await
        .watch_notices(v1::WatchNoticesRequest { from_cycle })
        .await
        .unwrap()
        .into_inner()
}

/// The next decision of a stream, within a few seconds.
async fn next_decision(stream: &mut Streaming<v1::WatchDecisionsResponse>) -> v1::DecisionRecord {
    tokio::time::timeout(Duration::from_secs(20), stream.message())
        .await
        .expect("a decision in time")
        .expect("no error")
        .expect("the stream goes on")
        .record
        .expect("a record")
}

async fn next_notice(stream: &mut Streaming<v1::WatchNoticesResponse>) -> v1::NoticeEvent {
    tokio::time::timeout(Duration::from_secs(20), stream.message())
        .await
        .expect("a notice in time")
        .expect("no error")
        .expect("the stream goes on")
        .event
        .expect("an event")
}

/// That nothing more comes for a moment.
async fn quiet<T>(stream: &mut Streaming<T>) {
    let next = tokio::time::timeout(Duration::from_millis(300), stream.message()).await;
    assert!(next.is_err(), "the stream was not quiet");
}

/// Keeps the engine's clock moving, so that it runs cycles, until
/// dropped.
fn driving(h: &Harness) -> tokio::task::JoinHandle<()> {
    let (clock, handle) = (h.clock.clone(), h.handle.clone());
    tokio::spawn(async move {
        loop {
            clock.advance(topsched_api::topsched_model::ids::DurationMs::from_millis(
                200,
            ));
            handle.wake();
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
}

// ---------------------------------------------------------------------
// Decisions and notices of a real engine
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decisions_are_streamed_as_they_commit_whole_and_in_order() {
    let (h, served) = leading("node-a").await;
    let mut all = decisions_of(&served, VIEWER_TOKEN, None).await;
    let mut only_w3 = decisions_of(&served, VIEWER_TOKEN, Some("w3")).await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;
    for n in 0..6 {
        user.submit_workload(submit(&job(&format!("w{n}"), 2)))
            .await
            .unwrap();
    }
    let driver = driving(&h);

    // Every workload's placement comes, once, and in the order the
    // cycles committed.
    let mut placed = Vec::new();
    let mut last_cycle = 0;
    while placed.len() < 6 {
        let record = next_decision(&mut all).await;
        assert!(
            record.cycle >= last_cycle,
            "cycle {} after {last_cycle}",
            record.cycle
        );
        last_cycle = record.cycle;
        if record.kind() == v1::DecisionKind::Placed {
            placed.push(record);
        }
    }
    let ids: BTreeSet<&str> = placed
        .iter()
        .filter_map(|r| r.workload_id.as_deref())
        .collect();
    assert_eq!(ids.len(), 6, "{ids:?}");
    // What was streamed is what the engine explains.
    let fingerprint = h.handle.explain(&wid("w0")).unwrap().policy_fingerprint;
    for record in &placed {
        assert_eq!(record.policy_fingerprint, fingerprint);
        assert!(record.score.is_some() && record.scope_domain_id.is_some());
        let explained = h
            .handle
            .explain(&wid(record.workload_id.as_deref().unwrap()))
            .unwrap();
        if explained.kind == DecisionKind::Placed {
            assert_eq!(*record, v1::DecisionRecord::from(&explained));
        }
    }

    // The stream of one workload is that workload's decisions alone.
    let record = next_decision(&mut only_w3).await;
    assert_eq!(record.workload_id.as_deref(), Some("w3"));
    assert_eq!(record.kind(), v1::DecisionKind::Placed);
    driver.abort();
    quiet(&mut only_w3).await;

    // A workload ID that is none is refused before any stream opens.
    let status = served
        .scheduler(Some(VIEWER_TOKEN))
        .await
        .watch_decisions(v1::WatchDecisionsRequest {
            workload_id: Some("Not An Id".into()),
            from_cycle: None,
        })
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(
        v1::ErrorDetail::decode(status.details())
            .unwrap()
            .field_path,
        "workload_id"
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_caller_held_to_tenants_is_streamed_the_decisions_of_those_alone() {
    let (h, served) = leading("node-a").await;
    let mut everything = decisions_of(&served, VIEWER_TOKEN, None).await;
    let mut acme = decisions_of(&served, ACME_USER_TOKEN, None).await;
    let mut globex = decisions_of(&served, GLOBEX_USER_TOKEN, None).await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;
    for n in 0..4 {
        user.submit_workload(submit(&job(&format!("w{n}"), 2)))
            .await
            .unwrap();
    }
    let driver = driving(&h);

    let mut seen = 0;
    while seen < 4 {
        if next_decision(&mut everything).await.kind() == v1::DecisionKind::Placed {
            seen += 1;
        }
    }
    // The tenant's own caller sees them too, and only decisions about
    // workloads.
    let mut of_acme = 0;
    while of_acme < 4 {
        let record = next_decision(&mut acme).await;
        assert!(record.workload_id.is_some(), "{record:?}");
        if record.kind() == v1::DecisionKind::Placed {
            of_acme += 1;
        }
    }
    driver.abort();
    // Another tenant's caller was shown none of it.
    quiet(&mut globex).await;
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn notices_are_streamed_replayed_and_refused_when_no_longer_buffered() {
    let (h, served) = leading("node-a").await;
    let mut live = notices_of(&served, VIEWER_TOKEN, None).await;
    let mut acme = notices_of(&served, ACME_USER_TOKEN, None).await;
    let mut globex = notices_of(&served, GLOBEX_USER_TOKEN, None).await;
    let mut user = served.scheduler(Some(USER_TOKEN)).await;

    // An inference workload placed and then grown: its runtime is told
    // to bind the new GPUs.
    user.submit_workload(submit(&inference("serve", 2, 2, 1, 4)))
        .await
        .unwrap();
    let state = h.state.clone();
    h.drive_until("serve is placed", || {
        state
            .view()
            .snapshot
            .allocations()
            .values()
            .any(|a| a.workload() == &wid("serve"))
    })
    .await;
    user.resize_workload(v1::ResizeWorkloadRequest {
        workload_id: "serve".into(),
        replicas: 3,
    })
    .await
    .unwrap();
    let driver = driving(&h);
    let first = next_notice(&mut live).await;
    driver.abort();
    let allocation = h
        .state
        .view()
        .snapshot
        .allocations()
        .values()
        .find(|a| a.workload() == &wid("serve"))
        .unwrap()
        .id()
        .to_string();
    match first
        .notice
        .as_ref()
        .and_then(|notice| notice.kind.as_ref())
    {
        Some(v1::notice::Kind::RebindRequired(rebind)) => {
            assert_eq!(rebind.allocation_id, allocation);
            assert_eq!(rebind.added.len(), 2);
            assert!(rebind.removed.is_empty());
        }
        other => panic!("{other:?}"),
    }
    assert!(first.cycle > 0);

    // The tenant's caller is told the same; another tenant's nothing.
    assert_eq!(next_notice(&mut acme).await, first);
    quiet(&mut globex).await;

    // Replayed from its cycle: the very same event, and then what
    // follows.
    let mut replayed = notices_of(&served, VIEWER_TOKEN, Some(first.cycle)).await;
    assert_eq!(next_notice(&mut replayed).await, first);
    // From the cycle after it: not that one.
    let mut later = notices_of(&served, VIEWER_TOKEN, Some(first.cycle + 1)).await;
    quiet(&mut later).await;
    quiet(&mut replayed).await;

    // From before the feed began: no longer buffered.
    for token in [VIEWER_TOKEN, ACME_USER_TOKEN] {
        let status = served
            .scheduler(Some(token))
            .await
            .watch_notices(v1::WatchNoticesRequest {
                from_cycle: Some(0),
            })
            .await
            .expect_err("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(status.message(), NOT_BUFFERED);
        let detail = v1::ErrorDetail::decode(status.details()).unwrap();
        assert_eq!(detail.code(), v1::ErrorCode::FailedPrecondition);
        assert_eq!(detail.message, "requested cycle no longer buffered");
    }
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streams_end_when_the_engine_stops() {
    let (h, served) = leading("node-a").await;
    let mut notices = notices_of(&served, VIEWER_TOKEN, None).await;
    let mut decisions = decisions_of(&served, VIEWER_TOKEN, None).await;
    h.handle.shutdown().await;
    // Not an error: the end, after whatever was still to come.
    let ended = async {
        while notices.message().await.expect("no error").is_some() {}
        while decisions.message().await.expect("no error").is_some() {}
    };
    tokio::time::timeout(Duration::from_secs(20), ended)
        .await
        .expect("both streams end");
    // A stream opened now is at its end at once.
    let mut late = decisions_of(&served, VIEWER_TOKEN, None).await;
    let next = tokio::time::timeout(Duration::from_secs(20), late.message()).await;
    assert!(matches!(next, Ok(Ok(None))), "{next:?}");
}

// ---------------------------------------------------------------------
// Feeds the tests send into
// ---------------------------------------------------------------------

fn decision(n: u64) -> DecisionRecord {
    DecisionRecord {
        cycle: n,
        revision: Revision::new(n),
        policy_fingerprint: 7,
        workload: None,
        kind: DecisionKind::LifecycleAdvanced,
        admission: None,
        scope: None,
        score: None,
        top_reasons: Vec::new(),
        notes: vec![format!("decision {n}")],
    }
}

fn notice(n: u64) -> NoticeItem {
    (
        NoticeId {
            cycle: n / 8,
            seq: (n % 8) as u32 / 2,
            index: (n % 2) as u32,
        },
        Notice::Warning {
            code: "test".into(),
            detail: format!("notice {n}"),
        },
    )
}

/// The API over `h`'s engine, with feeds the test sends into in the
/// place of the engine's.
fn fed_by_hand(
    h: &Harness,
    buffer: usize,
) -> (
    ApiState,
    broadcast::Sender<DecisionRecord>,
    broadcast::Sender<NoticeItem>,
) {
    let options = FeedOptions {
        replay: buffer,
        stream_buffer: buffer,
        from_cycle: 0,
    };
    let tenants = StoreTenants::new(h.store.clone() as Arc<dyn KvStore>);
    let (decisions, decisions_rx) = broadcast::channel(1 << 17);
    let (notices, notices_rx) = broadcast::channel(1 << 17);
    let mut state = h.state.clone();
    state.decisions = DecisionFeed::decisions(decisions_rx, tenants.clone(), options).unwrap();
    state.notices = NoticeFeed::notices(notices_rx, tenants, options).unwrap();
    (state, decisions, notices)
}

#[tokio::test]
async fn a_client_that_falls_behind_is_ended_with_resource_exhausted() {
    const BUFFER: usize = 4;
    let h = Harness::start_with(config("node-a"));
    let (state, decisions, _notices) = fed_by_hand(&h, BUFFER);
    let feed = state.decisions.clone();
    let served = Served::start(state).await;
    let mut stream = decisions_of(&served, VIEWER_TOKEN, None).await;
    let mut other = decisions_of(&served, VIEWER_TOKEN, None).await;

    // While it keeps up, it is sent everything.
    for n in 0..20 {
        decisions.send(decision(n)).unwrap();
        assert_eq!(next_decision(&mut stream).await.cycle, n);
        assert_eq!(next_decision(&mut other).await.cycle, n);
    }

    // Far more than its buffer, while the one thread of this runtime is
    // held: the server's side of the stream cannot read meanwhile.
    for n in 20..1_020 {
        decisions.send(decision(n)).unwrap();
    }
    while feed.stats().received < 1_020 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let status = loop {
        match tokio::time::timeout(Duration::from_secs(20), stream.message())
            .await
            .expect("an answer in time")
        {
            Ok(Some(_)) => {}
            Ok(None) => panic!("the stream ended without saying why"),
            Err(status) => break status,
        }
    };
    assert_eq!(status.code(), Code::ResourceExhausted, "{status:?}");
    assert!(status.message().contains("4 events behind"), "{status:?}");
    let detail = v1::ErrorDetail::decode(status.details()).unwrap();
    assert_eq!(detail.code(), v1::ErrorCode::ResourceExhausted);
    assert!(status.metadata().get("x-request-id").is_some());
    // The other, as far behind, is ended as well; a new one is served.
    let ended = loop {
        match other.message().await {
            Ok(Some(_)) => {}
            Ok(None) => panic!("the stream ended without saying why"),
            Err(status) => break status,
        }
    };
    assert_eq!(ended.code(), Code::ResourceExhausted);
    let mut again = decisions_of(&served, VIEWER_TOKEN, None).await;
    decisions.send(decision(5_000)).unwrap();
    assert_eq!(next_decision(&mut again).await.cycle, 5_000);
    drop(served);
    h.stop().await;
}

// ---------------------------------------------------------------------
// Integrity and speed
// ---------------------------------------------------------------------

/// Messages a second, at the least, that one stream carries to a client
/// over a loopback socket. Far below what it does: about 50 000 in a
/// debug build on four cores with nothing else running, and 10 000
/// beside the other tests of this file.
const MIN_MESSAGES_PER_SECOND: f64 = 2_000.0;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_of_decisions_is_whole_in_order_and_fast() {
    const MESSAGES: u64 = 50_000;
    let h = Harness::start_with(config("node-a"));
    let (state, decisions, _notices) = fed_by_hand(&h, 1 << 17);
    let feed = state.decisions.clone();
    let served = Served::start(state).await;
    let mut stream = decisions_of(&served, VIEWER_TOKEN, None).await;

    let started = Instant::now();
    let producer = tokio::task::spawn_blocking(move || {
        for n in 0..MESSAGES {
            decisions.send(decision(n)).unwrap();
        }
        decisions
    });
    for n in 0..MESSAGES {
        let record = stream
            .message()
            .await
            .expect("no error")
            .expect("the stream goes on")
            .record
            .expect("a record");
        // Every one, once, in the order sent, and as it was sent.
        assert_eq!(record.cycle, n, "out of order, repeated or skipped");
        if n % 997 == 0 {
            assert_eq!(record, v1::DecisionRecord::from(&decision(n)));
        }
    }
    let took = started.elapsed();
    let _decisions = producer.await.unwrap();
    let rate = MESSAGES as f64 / took.as_secs_f64();
    println!("grpc: {MESSAGES} decisions streamed in {took:?}: {rate:.0} messages/s");
    assert_eq!(feed.stats().gaps, 0);
    assert!(
        rate >= MIN_MESSAGES_PER_SECOND,
        "{rate:.0} messages/s is below {MIN_MESSAGES_PER_SECOND}"
    );
    quiet(&mut stream).await;
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn many_clients_are_each_streamed_every_notice_once_and_in_order() {
    const MESSAGES: u64 = 8_000;
    const CLIENTS: usize = 8;
    let h = Harness::start_with(config("node-a"));
    let (state, _decisions, notices) = fed_by_hand(&h, 1 << 17);
    let served = Served::start(state).await;
    let mut readers = Vec::new();
    for client in 0..CLIENTS {
        // Half of them through a channel of their own, half replaying
        // from the start: all must read the same.
        let from_cycle = (client % 2 == 0).then_some(0);
        let mut stream = notices_of(&served, VIEWER_TOKEN, from_cycle).await;
        readers.push(tokio::spawn(async move {
            let mut ids = Vec::with_capacity(MESSAGES as usize);
            for n in 0..MESSAGES {
                let event = stream
                    .message()
                    .await
                    .expect("no error")
                    .expect("the stream goes on")
                    .event
                    .expect("an event");
                let (id, sent) = notice(n);
                assert_eq!(
                    (event.cycle, event.seq, event.index),
                    (id.cycle, id.seq, id.index)
                );
                assert_eq!(event.notice, Some(v1::Notice::from(&sent)), "notice {n}");
                ids.push((event.cycle, event.seq, event.index));
            }
            ids
        }));
    }
    let started = Instant::now();
    let producer = tokio::task::spawn_blocking(move || {
        for n in 0..MESSAGES {
            notices.send(notice(n)).unwrap();
        }
        notices
    });
    let mut first: Option<Vec<(u64, u32, u32)>> = None;
    for reader in readers {
        let ids = reader.await.unwrap();
        // Ordered as decided: by cycle, then unit, then place.
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        match &first {
            Some(first) => assert_eq!(&ids, first),
            None => first = Some(ids),
        }
    }
    let took = started.elapsed();
    let _notices = producer.await.unwrap();
    let rate = (MESSAGES * CLIENTS as u64) as f64 / took.as_secs_f64();
    println!(
        "grpc: {MESSAGES} notices to each of {CLIENTS} clients in {took:?}: {rate:.0} messages/s \
         in all"
    );
    assert!(
        rate >= MIN_MESSAGES_PER_SECOND,
        "{rate:.0} messages/s in all"
    );
    h.stop().await;
}
