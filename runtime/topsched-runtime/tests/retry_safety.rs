//! Retry safety, measured: against a real server behind a network that
//! loses requests and answers at random, a client that retries must
//! get every safe call through, make no unsafe call twice, and never
//! submit a workload twice or mistake whose workload one is.
//!
//! Every run is drawn from a seed: one that fails, fails again.

mod common;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::{brisk, inference, job, until, wid, Chaotic, Fault, Plan, Proxy};
use topsched_runtime::api::service::WorkloadFilters;
use topsched_runtime::api::Limits;
use topsched_runtime::client::{RetryPolicy, RuntimeClient};
use topsched_runtime::core::cycle::rng::{DetRng, SplitMix64};
use topsched_runtime::core::model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_runtime::prelude::*;

/// The workloads the store holds, by ID.
async fn stored(client: &RuntimeClient) -> Vec<WorkloadView> {
    client
        .workloads(WorkloadFilters::default())
        .page_size(1_000)
        .collect_all(usize::MAX)
        .await
        .unwrap()
}

fn health(gpu: u32) -> HealthRecord {
    HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(gpu)),
        HealthState::Suspect,
        RiskScore::MIN,
        vec!["flaky".into()],
        Timestamp::from_millis(1),
    )
}

// ---------------------------------------------------------------------
// The submit rule, one case at a time
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_submission_whose_answer_was_lost_is_found_again_and_not_made_twice() {
    let server = Chaotic::start("node-a", Limits::default()).await;
    let client = server.client(brisk(), 1).await;

    // The server takes the workload, and the answer is lost. The
    // second attempt is told it exists; the client looks, finds its
    // own, and says so.
    server.chaos.force("SubmitWorkload", [Fault::After]);
    let (id, revision) = client.submit(job("lost-answer", 2)).await.unwrap();
    assert_eq!(id, wid("lost-answer"));
    let seen = server.chaos.seen("SubmitWorkload");
    assert_eq!((seen.requests, seen.reached), (2, 2));
    let view = client.workload(&id).await.unwrap();
    assert_eq!(view.spec.spec_hash(), job("lost-answer", 2).spec_hash());
    assert!(revision > Revision::ZERO && revision <= view.revision.max(revision));
    assert_eq!(stored(&client).await.len(), 1);

    // Lost before the server saw it: sent again, and made once.
    server
        .chaos
        .force("SubmitWorkload", [Fault::Before, Fault::Before]);
    client.submit(job("lost-request", 2)).await.unwrap();
    assert_eq!(server.chaos.seen("SubmitWorkload").requests, 5);
    assert_eq!(stored(&client).await.len(), 2);

    // Lost again and again, in every way: still once.
    server.chaos.force(
        "SubmitWorkload",
        [Fault::Before, Fault::After, Fault::Before, Fault::After],
    );
    client.submit(job("lost-often", 2)).await.unwrap();
    assert_eq!(stored(&client).await.len(), 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn somebody_elses_workload_is_never_taken_for_ones_own() {
    let server = Chaotic::start("node-a", Limits::default()).await;
    let client = server.client(brisk(), 1).await;
    let taken = ClientError::AlreadyExists {
        kind: "workload".into(),
        id: "taken".into(),
    };
    client.submit(job("taken", 2)).await.unwrap();

    // Another spec under the same ID: refused, whatever the network
    // does to the attempts before the one that is answered.
    for faults in [
        vec![],
        vec![Fault::Before],
        vec![Fault::After],
        vec![Fault::Before, Fault::After, Fault::Before],
    ] {
        server.chaos.force("SubmitWorkload", faults.clone());
        assert_eq!(
            client.submit(job("taken", 3)).await,
            Err(taken.clone()),
            "{faults:?}"
        );
    }
    // The very same spec, on the first attempt: nothing of this call
    // can have made it.
    assert_eq!(client.submit(job("taken", 2)).await, Err(taken.clone()));
    // What is there is what was there: two GPUs, not three.
    let view = client.workload(&wid("taken")).await.unwrap();
    assert_eq!(view.spec.spec_hash(), job("taken", 2).spec_hash());

    // One that is over is not one this call submitted, same spec or
    // not: a new run was asked for, and there is none.
    let engine = server.state.engine.clone();
    until("the engine leads", || engine.status().leader).await;
    client.submit(job("over", 64)).await.unwrap();
    until("over waits", || {
        server
            .state
            .view()
            .queues
            .pending_count(&"a".parse().unwrap())
            >= 1
    })
    .await;
    client.withdraw(&wid("over")).await.unwrap();
    client
        .wait_for_phase(
            &wid("over"),
            WorkloadPhase::Withdrawn,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    server.chaos.force("SubmitWorkload", [Fault::Before]);
    assert_eq!(
        client.submit(job("over", 64)).await,
        Err(ClientError::AlreadyExists {
            kind: "workload".into(),
            id: "over".into()
        })
    );

    // And when the look itself fails for good, the error is the
    // look's: the client does not guess.
    server.chaos.force("SubmitWorkload", [Fault::After]);
    server.chaos.force("GetWorkload", [Fault::Before; 5]);
    let error = client.submit(job("unsure", 1)).await.unwrap_err();
    assert!(error.is_transient(), "{error:?}");
    assert_eq!(
        client.workload(&wid("unsure")).await.unwrap().spec.id(),
        &wid("unsure")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unsafe_call_is_made_once_and_a_safe_one_until_it_is_answered() {
    let server = Chaotic::start("node-a", Limits::default()).await;
    let client = server.client(brisk(), 1).await;

    // A compare-and-swap whose answer is lost: the error, and no
    // second attempt. The policy was written, and the client was not
    // told; asked again by the caller, it is a conflict.
    server.chaos.force("SetPolicy", [Fault::After]);
    let error = client.set_policy("spare", 1, "", None).await.unwrap_err();
    assert!(error.is_transient(), "{error:?}");
    assert_eq!(server.chaos.seen("SetPolicy").requests, 1);
    assert!(matches!(
        client.set_policy("spare", 1, "", None).await,
        Err(ClientError::Conflict(_))
    ));
    // Lost before it arrived: nothing written, and one attempt.
    server.chaos.force("SetPolicy", [Fault::Before]);
    assert!(client.set_policy("other", 1, "", None).await.is_err());
    assert_eq!(server.chaos.seen("SetPolicy").requests, 3);
    client.set_policy("other", 1, "", None).await.unwrap();

    // Safe calls: four faults in a row, and the fifth attempt answers.
    for rpc in [
        "GetClusterStatus",
        "SetHealth",
        "PushSignal",
        "ListWorkloads",
    ] {
        server.chaos.force(
            rpc,
            [Fault::Before, Fault::After, Fault::Before, Fault::After],
        );
    }
    client.cluster_status().await.unwrap();
    client.set_health(&health(1)).await.unwrap();
    client
        .push_signal(&Signal::JobFinished {
            workload: wid("ghost"),
        })
        .await
        .unwrap();
    stored(&client).await;
    for rpc in [
        "GetClusterStatus",
        "SetHealth",
        "PushSignal",
        "ListWorkloads",
    ] {
        assert_eq!(server.chaos.seen(rpc).requests, 5, "{rpc}");
    }
    // Five in a row is one too many: the error, after five attempts.
    server.chaos.force("GetClusterStatus", [Fault::Before; 5]);
    assert!(client.cluster_status().await.unwrap_err().is_transient());
    assert_eq!(server.chaos.seen("GetClusterStatus").requests, 10);
    // An error that will not pass is not asked about twice.
    assert!(matches!(
        client.workload(&wid("ghost")).await,
        Err(ClientError::NotFound { .. })
    ));
    assert_eq!(server.chaos.seen("GetWorkload").requests, 1);
    // And a client told never to retry does not.
    let once = server.client(RetryPolicy::NEVER, 1).await;
    server.chaos.force("GetClusterStatus", [Fault::Before]);
    assert!(once.cluster_status().await.is_err());
    assert_eq!(server.chaos.seen("GetClusterStatus").requests, 11);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_withdrawal_whose_answer_was_lost_is_not_an_error_the_second_time() {
    let server = Chaotic::start("node-a", Limits::default()).await;
    let engine = server.state.engine.clone();
    until("the engine leads", || engine.status().leader).await;
    // A client that waits long between attempts: long enough for the
    // scheduler to carry the first one out.
    let patient = server
        .client(
            RetryPolicy {
                max_attempts: 3,
                base_delay_ms: 600,
                max_delay_ms: 600,
                jitter: false,
            },
            1,
        )
        .await;
    for id in ["mine", "theirs"] {
        patient.submit(job(id, 64)).await.unwrap();
    }
    until("both wait", || {
        server
            .state
            .view()
            .queues
            .pending_count(&"a".parse().unwrap())
            == 2
    })
    .await;

    // The withdrawal is taken, and the answer lost. By the second
    // attempt the workload is gone, and the server says so: but gone
    // is what was asked for.
    server.chaos.force("WithdrawWorkload", [Fault::After]);
    patient.withdraw(&wid("mine")).await.unwrap();
    assert_eq!(server.chaos.seen("WithdrawWorkload").requests, 2);
    let view = patient.workload(&wid("mine")).await.unwrap();
    assert_eq!(view.status.phase, WorkloadPhase::Withdrawn);

    // On a first attempt, a workload that has ended had ended before
    // the call: that is an error, as it always was.
    patient.withdraw(&wid("theirs")).await.unwrap();
    patient
        .wait_for_phase(
            &wid("theirs"),
            WorkloadPhase::Withdrawn,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    let error = patient.withdraw(&wid("theirs")).await.unwrap_err();
    assert!(
        matches!(error, ClientError::FailedPrecondition { .. }),
        "{error:?}"
    );
    // And one that is not there is not there, lost attempts or not.
    server.chaos.force("WithdrawWorkload", [Fault::Before]);
    assert!(matches!(
        patient.withdraw(&wid("ghost")).await,
        Err(ClientError::NotFound { .. })
    ));
}

// ---------------------------------------------------------------------
// Randomized runs
// ---------------------------------------------------------------------

/// What the runs came to, all together.
#[derive(Default)]
struct Tally {
    calls: u64,
    attempts: u64,
    lost_requests: u64,
    lost_answers: u64,
    submissions: u64,
    submissions_found_again: u64,
    refused_as_somebody_elses: u64,
    unsafe_calls: u64,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn random_runs_lose_nothing_and_do_nothing_twice() {
    const RUNS: u64 = 24;
    const SUBMITS: u64 = 6;
    let server = Chaotic::start("node-a", Limits::default()).await;
    let engine = server.state.engine.clone();
    until("the engine leads", || engine.status().leader).await;
    let calm = server.client(brisk(), 0).await;
    // Something for the safe writes to act on.
    calm.submit(inference("serve", 1, 1, 1, 3)).await.unwrap();
    calm.wait_for_phase(
        &wid("serve"),
        WorkloadPhase::Running,
        Duration::from_secs(30),
    )
    .await
    .unwrap();
    calm.submit(job("taken", 1)).await.unwrap();

    let mut tally = Tally::default();
    for run in 0..RUNS {
        let mut rng = SplitMix64::for_stream(run, "run");
        // Up to two requests in five lost one way or the other, and
        // never more than three in a row on one RPC: a client that
        // tries five times always gets through.
        let plan = Plan {
            before: 50 + rng.below(200),
            after: 50 + rng.below(200),
            cut: 0,
            max_streak: 3,
        };
        let client = server.client(brisk(), run).await;
        let before = stored(&calm).await.len() as u64;
        server.chaos.begin(plan, run);

        // Submissions: every one is made, once.
        let mut calls = 0_u64;
        let mut submitted = BTreeSet::new();
        for n in 0..SUBMITS {
            let workload = job(&format!("r{run}-w{n}"), 1 + (n as u32 % 3));
            let (id, _) = client
                .submit(workload.clone())
                .await
                .unwrap_or_else(|error| panic!("run {run}: submit {n}: {error:?}"));
            assert_eq!(&id, workload.id());
            submitted.insert(id);
            calls += 1;
        }
        // Somebody else's workload stays somebody else's, however the
        // attempts went.
        let refused = client.submit(job("taken", 2)).await;
        assert!(
            matches!(refused, Err(ClientError::AlreadyExists { .. })),
            "run {run}: {refused:?}"
        );
        calls += 1;

        // Safe calls of every kind: all answered.
        for n in 0..4 {
            client
                .cluster_status()
                .await
                .unwrap_or_else(|e| panic!("run {run}: {e:?}"));
            client
                .workload(&wid(&format!("r{run}-w{n}")))
                .await
                .unwrap_or_else(|e| panic!("run {run}: {e:?}"));
            client
                .set_health(&health(n))
                .await
                .unwrap_or_else(|e| panic!("run {run}: {e:?}"));
            client
                .push_signal(&Signal::JobFinished {
                    workload: wid("ghost"),
                })
                .await
                .unwrap_or_else(|e| panic!("run {run}: {e:?}"));
            client
                .resize(&wid("serve"), 1 + n % 3)
                .await
                .unwrap_or_else(|e| panic!("run {run}: {e:?}"));
            client
                .trigger_cycle()
                .await
                .unwrap_or_else(|e| panic!("run {run}: {e:?}"));
            calls += 6;
        }
        client
            .withdraw(&wid(&format!("r{run}-w0")))
            .await
            .unwrap_or_else(|e| panic!("run {run}: {e:?}"));
        calls += 1;

        // Unsafe calls: each made once, answered or not.
        const POLICIES: u64 = 5;
        let mut written = 0;
        for version in 0..POLICIES {
            let name = format!("run-{run}");
            match client.set_policy(&name, version as u32 + 1, "", None).await {
                Ok(_) => written += 1,
                Err(error) => assert!(error.is_transient(), "run {run}: {error:?}"),
            }
            calls += 1;
        }
        server.chaos.calm();

        // What the network saw.
        let policies = server.chaos.seen("SetPolicy");
        assert_eq!(
            policies.requests, POLICIES,
            "run {run}: an unsafe call was made again"
        );
        assert_eq!(
            written,
            POLICIES - policies.before - policies.after,
            "run {run}"
        );
        let submits = server.chaos.seen("SubmitWorkload");
        // What the store holds: the submissions of the run, each once,
        // each what was submitted.
        let now = stored(&calm).await;
        assert_eq!(now.len() as u64, before + SUBMITS, "run {run}");
        for (n, id) in submitted.iter().enumerate() {
            let found = now.iter().find(|view| view.spec.id() == id);
            let found = found.unwrap_or_else(|| panic!("run {run}: {id} is not there"));
            let expected = job(id.as_str(), 1 + (n as u32 % 3)).spec_hash();
            assert_eq!(found.spec.spec_hash(), expected, "run {run}: {id}");
        }
        let total = server.chaos.total();
        assert!(total.requests >= calls, "run {run}");
        tally.calls += calls;
        tally.attempts += total.requests;
        tally.lost_requests += total.before;
        tally.lost_answers += total.after;
        tally.submissions += SUBMITS;
        tally.submissions_found_again += submits.after;
        tally.refused_as_somebody_elses += 1;
        tally.unsafe_calls += POLICIES;
    }
    println!(
        "retry safety: {RUNS} random runs, {} calls in {} attempts; the network lost {} requests \
         and {} answers; {} submissions each made once, {} of them after an answer was lost; {} \
         of somebody else's refused; {} unsafe calls each made once",
        tally.calls,
        tally.attempts,
        tally.lost_requests,
        tally.lost_answers,
        tally.submissions,
        tally.submissions_found_again,
        tally.refused_as_somebody_elses,
        tally.unsafe_calls
    );
    // The runs met what they were meant to meet.
    assert!(tally.lost_requests > 100 && tally.lost_answers > 100);
    assert!(tally.submissions_found_again > 10);
    assert!(tally.attempts > tally.calls + 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_same_seed_makes_the_same_run() {
    // Two servers, two clients, one seed: the network does the same
    // to both, and both make the same number of attempts.
    let mut attempts = Vec::new();
    for _ in 0..2 {
        let server = Chaotic::start("node-a", Limits::default()).await;
        let client = server.client(brisk(), 42).await;
        server.chaos.begin(
            Plan {
                before: 250,
                after: 250,
                cut: 0,
                max_streak: 3,
            },
            42,
        );
        for n in 0..12 {
            client.submit(job(&format!("w{n}"), 1)).await.unwrap();
            client.cluster_status().await.unwrap();
        }
        let (submits, reads) = (
            server.chaos.seen("SubmitWorkload"),
            server.chaos.seen("GetClusterStatus"),
        );
        attempts.push((submits, reads, server.chaos.seen("GetWorkload")));
    }
    assert_eq!(attempts[0], attempts[1]);
    assert!(attempts[0].0.requests > 12, "{:?}", attempts[0]);
}

// ---------------------------------------------------------------------
// Connections that are cut
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls_survive_connections_that_are_cut_at_random() {
    const SUBMITS: usize = 40;
    let server = Chaotic::start("node-a", Limits::default()).await;
    let proxy = Arc::new(Proxy::start(server.addr).await);
    // Through the proxy, with attempts to spare: how many a cut costs
    // is the network's to say, not the test's.
    let mut config = common::client_config(proxy.addr, None);
    config.retry = RetryPolicy {
        max_attempts: 12,
        base_delay_ms: 5,
        max_delay_ms: 100,
        jitter: true,
    };
    config.seed = 9;
    let client = RuntimeClient::connect(config).await.unwrap();

    // Every so often, every connection there is is cut.
    let done = Arc::new(AtomicBool::new(false));
    let cutter = {
        let (proxy, done) = (proxy.clone(), done.clone());
        tokio::spawn(async move {
            let mut rng = SplitMix64::for_stream(5, "cuts");
            while !done.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(40 + rng.below(120))).await;
                proxy.cut();
            }
        })
    };

    let mut reads = 0;
    for n in 0..SUBMITS {
        let workload = job(&format!("w{n:02}"), 1);
        let (id, _) = client
            .submit(workload)
            .await
            .unwrap_or_else(|error| panic!("submit {n}: {error:?}"));
        assert_eq!(id, wid(&format!("w{n:02}")));
        client
            .workload(&id)
            .await
            .unwrap_or_else(|error| panic!("read {n}: {error:?}"));
        client
            .cluster_status()
            .await
            .unwrap_or_else(|error| panic!("status {n}: {error:?}"));
        reads += 2;
    }
    done.store(true, Ordering::Relaxed);
    cutter.await.unwrap();

    // Each submission is there once, and nothing else.
    let direct = server.client(brisk(), 1).await;
    let now = stored(&direct).await;
    let ids: Vec<String> = now.iter().map(|view| view.spec.id().to_string()).collect();
    let expected: Vec<String> = (0..SUBMITS).map(|n| format!("w{n:02}")).collect();
    assert_eq!(ids, expected);
    let attempts = server.chaos.seen("SubmitWorkload").requests;
    println!(
        "retry safety: {} connections cut under {SUBMITS} submissions and {reads} reads; the \
         submissions took {attempts} attempts that reached the server, and each was made once",
        proxy.cuts()
    );
    assert!(proxy.cuts() >= 5, "{} cuts", proxy.cuts());
    // Every connection that was cut was one the client had made: it
    // came back that often.
    assert!(proxy.accepted() >= proxy.cuts(), "the client reconnected");
}
