//! The two streams of the REST API, as Server-Sent Events: what an
//! event looks like, resuming with `Last-Event-ID`, the keep-alive, who
//! sees what, and how a stream the server ends says so.

mod common;

use std::time::Duration;

use axum::Router;
use http::StatusCode;
use serde_json::{json, Value};

use common::grpc::{config, GLOBEX_USER_TOKEN};
use common::rest::{call, get, open, post, Sse};
use common::{
    decision, decision_about, fed_by_hand, job, notice, Harness, ACME_USER_TOKEN, USER_TOKEN,
    VIEWER_TOKEN,
};
use topsched_api::rest::handlers::KEEP_ALIVE;
use topsched_api::rest::router;
use topsched_api::streams::{NOT_BUFFERED, SHUTTING_DOWN};
use topsched_api::topsched_model::ids::WorkloadId;

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

/// The data a notice travels as.
fn notice_data(n: u64) -> Value {
    let (id, notice) = notice(n);
    json!({ "cycle": id.cycle, "seq": id.seq, "index": id.index, "notice": notice })
}

async fn notices(api: &Router, request: common::rest::Req) -> Sse<axum::body::Body> {
    let (status, headers, stream) = open(api, request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "text/event-stream");
    assert_eq!(headers["cache-control"], "no-cache");
    assert!(headers.contains_key("x-request-id"));
    stream
}

/// Waits until the feed has taken in `count` events.
async fn taken_in<T>(feed: &topsched_api::streams::Feed<T>, count: u64) {
    common::until("the feed has taken the events in", || {
        feed.stats().received >= count
    })
    .await;
}

// ---------------------------------------------------------------------
// What an event is
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_notice_is_an_event_with_its_id() {
    let h = Harness::start_with(config("node-a"));
    let (state, _decisions, sender) = fed_by_hand(&h, 1_024, 1_024);
    let api = router(state);
    let mut stream = notices(&api, get("/v1/notices/stream").token(VIEWER_TOKEN)).await;
    for n in 0..20 {
        sender.send(notice(n)).unwrap();
    }
    for n in 0..20 {
        let event = stream.expect().await;
        let (id, _) = notice(n);
        // The ID is the notice's: cycle, unit, place.
        assert_eq!(event.id.as_deref(), Some(id.to_string().as_str()));
        assert_eq!(
            event.id,
            Some(format!("{}.{}.{}", id.cycle, id.seq, id.index))
        );
        assert_eq!(event.event.as_deref(), Some("notice"));
        assert_eq!(event.json(), notice_data(n), "notice {n}");
    }
    stream.quiet().await;
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_decision_is_an_event_with_its_cycle() {
    let h = Harness::start_with(config("node-a"));
    let (state, sender, _notices) = fed_by_hand(&h, 1_024, 1_024);
    let api = router(state);
    let mut all = notices(&api, get("/v1/decisions/stream").token(VIEWER_TOKEN)).await;
    let mut of_w1 = notices(
        &api,
        get("/v1/decisions/stream?workload=w1").token(VIEWER_TOKEN),
    )
    .await;
    let sent = [
        decision_about(3, None),
        decision_about(3, Some("w1")),
        decision_about(4, Some("w2")),
        decision_about(5, Some("w1")),
    ];
    for record in &sent {
        sender.send(record.clone()).unwrap();
    }
    for record in &sent {
        let event = all.expect().await;
        assert_eq!(event.id, Some(record.cycle.to_string()));
        assert_eq!(event.event.as_deref(), Some("decision"));
        // The decision, as the core's serde writes it.
        assert_eq!(event.json(), serde_json::to_value(record).unwrap());
    }
    for record in [&sent[1], &sent[3]] {
        assert_eq!(
            of_w1.expect().await.json(),
            serde_json::to_value(record).unwrap()
        );
    }
    of_w1.quiet().await;

    for (query, path) in [
        ("?workload=Not%20An%20Id", "workload"),
        ("?from_cycle=soon", "from_cycle"),
        ("?tenant=acme", "tenant"),
    ] {
        call(
            &api,
            get(&format!("/v1/decisions/stream{query}")).token(VIEWER_TOKEN),
        )
        .await
        .expect_error(400, "INVALID_ARGUMENT", Some(path));
    }
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_streams_of_a_real_engine() {
    let h = Harness::start_with(config("node-a"));
    h.lead().await;
    let api = router(h.state.clone());
    let mut stream = notices(
        &api,
        get("/v1/decisions/stream?workload=w1").token(VIEWER_TOKEN),
    )
    .await;
    let mut globex = notices(&api, get("/v1/decisions/stream").token(GLOBEX_USER_TOKEN)).await;
    let body = {
        let mut value = serde_json::to_value(job("w1", 2)).unwrap();
        value.as_object_mut().unwrap().remove("submitted_at");
        value
    };
    call(&api, post("/v1/workloads").token(USER_TOKEN).json(&body))
        .await
        .expect(201);
    let handle = h.handle.clone();
    h.drive_until("w1 is decided", || handle.explain(&wid("w1")).is_some())
        .await;
    let event = stream.expect().await;
    let explained = h.handle.explain(&wid("w1")).unwrap();
    assert_eq!(event.json()["workload"], "w1");
    assert_eq!(event.id, Some(event.json()["cycle"].to_string()));
    if event.json()["cycle"] == json!(explained.cycle) {
        assert_eq!(event.json(), serde_json::to_value(&explained).unwrap());
    }
    // Another tenant's caller is shown none of it.
    globex.quiet().await;
    h.stop().await;
}

// ---------------------------------------------------------------------
// Resuming
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replay_and_resume_of_notices() {
    let h = Harness::start_with(config("node-a"));
    let (state, _decisions, sender) = fed_by_hand(&h, 1_024, 1_024);
    let feed = state.notices.clone();
    let api = router(state);
    // Cycles 0 to 4, eight notices each.
    for n in 0..40 {
        sender.send(notice(n)).unwrap();
    }
    taken_in(&feed, 40).await;

    // From a cycle: its notices and those after it.
    let mut from_3 = notices(
        &api,
        get("/v1/notices/stream?from_cycle=3").token(VIEWER_TOKEN),
    )
    .await;
    for n in 24..40 {
        assert_eq!(from_3.expect().await.json(), notice_data(n));
    }

    // After the last event a client saw: exactly the ones after it, in
    // the middle of a cycle and of a unit.
    let (last, _) = notice(19);
    assert_eq!(last.to_string(), "2.1.1");
    let mut resumed = notices(
        &api,
        get("/v1/notices/stream")
            .token(VIEWER_TOKEN)
            .header("Last-Event-ID", "2.1.1"),
    )
    .await;
    for n in 20..40 {
        let event = resumed.expect().await;
        assert_eq!(event.json(), notice_data(n), "notice {n}");
    }
    // And what is sent from then on, once.
    sender.send(notice(40)).unwrap();
    assert_eq!(resumed.expect().await.json(), notice_data(40));
    assert_eq!(from_3.expect().await.json(), notice_data(40));
    resumed.quiet().await;

    // The header wins over the parameter: a reconnect is a reconnect.
    let mut both = notices(
        &api,
        get("/v1/notices/stream?from_cycle=0")
            .token(VIEWER_TOKEN)
            .header("Last-Event-ID", "4.3.0"),
    )
    .await;
    assert_eq!(both.expect().await.json(), notice_data(39));
    assert_eq!(both.expect().await.json(), notice_data(40));

    // An ID that is none.
    for bad in ["soon", "1.2", "1.2.3.4", "1.x.3", "-1.0.0", "1..3"] {
        let reply = call(
            &api,
            get("/v1/notices/stream")
                .token(VIEWER_TOKEN)
                .header("Last-Event-ID", bad),
        )
        .await;
        reply.expect_error(400, "INVALID_ARGUMENT", Some("Last-Event-ID"));
    }
    call(
        &api,
        get("/v1/notices/stream?from_cycle=x").token(VIEWER_TOKEN),
    )
    .await
    .expect_error(400, "INVALID_ARGUMENT", Some("from_cycle"));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cycle_that_is_no_longer_buffered_is_a_412() {
    let h = Harness::start_with(config("node-a"));
    // The ring holds sixteen notices: two cycles.
    let (state, decisions, sender) = fed_by_hand(&h, 16, 16);
    let (feed, decision_feed) = (state.notices.clone(), state.decisions.clone());
    let api = router(state);
    for n in 0..40 {
        sender.send(notice(n)).unwrap();
        decisions.send(decision(n)).unwrap();
    }
    taken_in(&feed, 40).await;
    taken_in(&decision_feed, 40).await;
    for request in [
        get("/v1/notices/stream?from_cycle=1").token(VIEWER_TOKEN),
        get("/v1/notices/stream")
            .token(VIEWER_TOKEN)
            .header("Last-Event-ID", "1.0.0"),
        get("/v1/decisions/stream?from_cycle=3").token(VIEWER_TOKEN),
        get("/v1/decisions/stream")
            .token(VIEWER_TOKEN)
            .header("Last-Event-ID", "3"),
    ] {
        let reply = call(&api, request).await;
        let body = reply.expect_error(412, "FAILED_PRECONDITION", None);
        assert_eq!(body["message"], NOT_BUFFERED);
    }
    // What it still holds whole, it replays.
    let mut stream = notices(
        &api,
        get("/v1/notices/stream?from_cycle=3").token(VIEWER_TOKEN),
    )
    .await;
    assert_eq!(stream.expect().await.json(), notice_data(24));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decisions_resume_from_the_cycle_of_the_last_event() {
    let h = Harness::start_with(config("node-a"));
    let (state, sender, _notices) = fed_by_hand(&h, 1_024, 1_024);
    let feed = state.decisions.clone();
    let api = router(state);
    // Three decisions a cycle.
    let sent: Vec<_> = (0..12)
        .map(|n| decision_about(n / 3, Some(["w1", "w2", "w3"][n as usize % 3])))
        .collect();
    for record in &sent {
        sender.send(record.clone()).unwrap();
    }
    taken_in(&feed, 12).await;
    // The last event the client saw was of cycle 2; it cannot say which
    // of the three. All of cycle 2 comes again, and what follows.
    let mut resumed = notices(
        &api,
        get("/v1/decisions/stream")
            .token(VIEWER_TOKEN)
            .header("Last-Event-ID", "2"),
    )
    .await;
    for record in &sent[6..] {
        let event = resumed.expect().await;
        assert_eq!(event.json(), serde_json::to_value(record).unwrap());
    }
    resumed.quiet().await;
    // With a filter, the same.
    let mut of_w2 = notices(
        &api,
        get("/v1/decisions/stream?workload=w2&from_cycle=1").token(VIEWER_TOKEN),
    )
    .await;
    for record in [&sent[4], &sent[7], &sent[10]] {
        assert_eq!(
            of_w2.expect().await.json(),
            serde_json::to_value(record).unwrap()
        );
    }
    call(
        &api,
        get("/v1/decisions/stream")
            .token(VIEWER_TOKEN)
            .header("Last-Event-ID", "2.0.0"),
    )
    .await
    .expect_error(400, "INVALID_ARGUMENT", Some("Last-Event-ID"));
    h.stop().await;
}

// ---------------------------------------------------------------------
// Keep-alive
// ---------------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn an_idle_stream_is_sent_a_comment_every_fifteen_seconds() {
    assert_eq!(KEEP_ALIVE, Duration::from_secs(15));
    let h = Harness::start_with(config("node-a"));
    let (state, _decisions, sender) = fed_by_hand(&h, 64, 64);
    let api = router(state);
    let mut stream = notices(&api, get("/v1/notices/stream").token(VIEWER_TOKEN)).await;

    // Time is the test's: it moves when everything waits.
    let opened = tokio::time::Instant::now();
    for round in 1..=3_u32 {
        let comment = stream.next_any().await.expect("the stream goes on");
        assert!(comment.is_comment(), "{comment:?}");
        assert_eq!(comment.comment.as_deref(), Some("keep-alive"));
        let waited = opened.elapsed();
        assert!(
            waited >= KEEP_ALIVE * round && waited < KEEP_ALIVE * round + Duration::from_secs(1),
            "comment {round} after {waited:?}"
        );
    }
    // An event resets the wait: the next comment is fifteen seconds
    // after it.
    tokio::time::sleep(Duration::from_secs(7)).await;
    sender.send(notice(0)).unwrap();
    let event = stream.next_any().await.unwrap();
    assert_eq!(event.event.as_deref(), Some("notice"));
    let after_event = tokio::time::Instant::now();
    let comment = stream.next_any().await.unwrap();
    assert!(comment.is_comment());
    let waited = after_event.elapsed();
    assert!(
        waited >= KEEP_ALIVE - Duration::from_secs(1)
            && waited <= KEEP_ALIVE + Duration::from_secs(1),
        "{waited:?}"
    );
    drop(stream);
    h.stop().await;
}

// ---------------------------------------------------------------------
// What ends a stream
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_client_is_sent_a_last_error_event_with_where_to_resume() {
    const BUFFER: u64 = 8;
    let h = Harness::start_with(config("node-a"));
    // The ring keeps more than a stream may fall behind.
    let (state, _decisions, sender) = fed_by_hand(&h, 4_096, BUFFER as usize);
    let feed = state.notices.clone();
    let api = router(state);
    let mut stream = notices(&api, get("/v1/notices/stream").token(VIEWER_TOKEN)).await;
    let mut other = notices(&api, get("/v1/notices/stream").token(VIEWER_TOKEN)).await;

    // While it reads along, it is sent everything.
    let mut seen = Vec::new();
    for n in 0..20 {
        sender.send(notice(n)).unwrap();
        seen.push(stream.expect().await.json());
        other.expect().await;
    }
    // It stops reading, and a hundred notices go by. The other reads.
    for n in 20..120 {
        sender.send(notice(n)).unwrap();
        assert_eq!(other.expect().await.json(), notice_data(n));
    }
    taken_in(&feed, 120).await;

    // What it is sent next is the end: one error event, then nothing.
    let last = stream.expect().await;
    assert_eq!(last.event.as_deref(), Some("error"));
    assert_eq!(last.id, None);
    let end = last.json();
    assert_eq!(end["code"], "RESOURCE_EXHAUSTED");
    assert!(
        end["message"].as_str().unwrap().contains("8 events behind"),
        "{end}"
    );
    assert!(end["request_id"].as_str().unwrap().starts_with("node-a-"));
    let resume = end["resume_cycle"].as_u64().expect("a resume cycle");
    // The cycle of the last notice it was sent.
    assert_eq!(resume, notice(19).0.cycle);
    assert_eq!(end.as_object().unwrap().len(), 4);
    stream.closed().await;

    // Resumed from there, nothing is missed: with what it had, it has
    // every notice, and those of the resume cycle twice at the most.
    let mut resumed = notices(
        &api,
        get(&format!("/v1/notices/stream?from_cycle={resume}")).token(VIEWER_TOKEN),
    )
    .await;
    let first = resume * 8;
    for _ in first..120 {
        seen.push(resumed.expect().await.json());
    }
    resumed.quiet().await;
    for n in 0..120 {
        let times = seen.iter().filter(|data| **data == notice_data(n)).count();
        let expected = if (first..20).contains(&n) { 2 } else { 1 };
        assert_eq!(times, expected, "notice {n}");
    }
    // The other stream never noticed.
    sender.send(notice(120)).unwrap();
    assert_eq!(other.expect().await.json(), notice_data(120));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_server_that_shuts_down_ends_its_streams_with_an_error_event() {
    let h = Harness::start_with(config("node-a"));
    let (state, decisions, sender) = fed_by_hand(&h, 1_024, 1_024);
    let api = router(state.clone());
    let mut idle = notices(&api, get("/v1/notices/stream").token(VIEWER_TOKEN)).await;
    let mut busy = notices(
        &api,
        get("/v1/notices/stream?from_cycle=0").token(VIEWER_TOKEN),
    )
    .await;
    let mut decided = notices(&api, get("/v1/decisions/stream").token(VIEWER_TOKEN)).await;
    // Held to a tenant: shown nothing of what follows, and ended all
    // the same.
    let mut acme = notices(&api, get("/v1/decisions/stream").token(ACME_USER_TOKEN)).await;
    for n in 0..30 {
        sender.send(notice(n)).unwrap();
    }
    decisions.send(decision(9)).unwrap();
    assert_eq!(decided.expect().await.id.as_deref(), Some("9"));
    for n in 0..30 {
        assert_eq!(busy.expect().await.json(), notice_data(n));
        assert_eq!(idle.expect().await.json(), notice_data(n));
    }

    state.lifecycle.end_streams();
    let last = acme.expect().await;
    assert_eq!(last.event.as_deref(), Some("error"));
    assert_eq!(last.json()["code"], "UNAVAILABLE");
    acme.closed().await;
    for (stream, resume) in [(&mut idle, 3), (&mut busy, 3), (&mut decided, 9)] {
        let last = stream.expect().await;
        assert_eq!(last.event.as_deref(), Some("error"));
        let end = last.json();
        assert_eq!(end["code"], "UNAVAILABLE");
        assert_eq!(end["message"], SHUTTING_DOWN);
        // Where it had got to: the cycle of the last event it reached,
        // shown to it or not.
        assert_eq!(end["resume_cycle"], resume, "{end}");
        stream.closed().await;
    }
    // A stream opened now is ended at once, the same way.
    let mut late = notices(&api, get("/v1/notices/stream").token(VIEWER_TOKEN)).await;
    let last = late.expect().await;
    assert_eq!(last.event.as_deref(), Some("error"));
    assert_eq!(last.json()["code"], "UNAVAILABLE");
    late.closed().await;
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn when_the_engine_stops_by_itself_a_stream_just_ends() {
    let h = Harness::start_with(config("node-a"));
    let api = router(h.state.clone());
    let mut stream = notices(&api, get("/v1/notices/stream").token(VIEWER_TOKEN)).await;
    h.handle.shutdown().await;
    // No error: there is nothing to resume.
    stream.closed().await;
}
