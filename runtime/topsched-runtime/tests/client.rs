//! The client against a whole server: every RPC in core types, the
//! errors as the client names them, paging, waiting for a phase, the
//! time limit and TLS.

mod common;

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use futures_util::StreamExt;

use common::{
    client_config, cluster, inference, job, training, until, wid, Chaotic, Cluster, Fault,
    ADMIN_TOKEN, USER_TOKEN, VIEWER_TOKEN,
};
use topsched_runtime::api::service::{AllocationFilters, WorkloadFilters};
use topsched_runtime::api::{grpc, Caller, Limits, Services};
use topsched_runtime::client::{ClientConfig, ClientTls, RuntimeClient};
use topsched_runtime::core::model::allocation::AllocationState;
use topsched_runtime::core::model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_runtime::core::model::topology::TopologyLevel;
use topsched_runtime::prelude::*;

// ---------------------------------------------------------------------
// Every RPC
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_scheduler_in_core_types() {
    let server = Cluster::leading("node-a").await;
    let user = server.client(Some(USER_TOKEN)).await;
    let viewer = server.client(Some(VIEWER_TOKEN)).await;
    let services = Services::new(server.state().clone());
    let direct = Caller::new(
        Principal {
            subject: "test".into(),
            role: Role::Admin,
            tenants: None,
        },
        server.state().next_request_id(),
    );

    // Submit: the ID and a revision; the server's clock says when.
    let (id, revision) = user.submit(job("w1", 2)).await.unwrap();
    assert_eq!(id, wid("w1"));
    assert!(revision > Revision::ZERO);
    let view = viewer.workload(&id).await.unwrap();
    assert_eq!(view.spec.id(), &id);
    assert_eq!(view.spec.spec_hash(), job("w1", 2).spec_hash());
    assert!(view.spec.submitted_at() > Timestamp::from_millis(1));
    assert!(view.revision >= revision);

    // Waiting for a phase.
    let running = viewer
        .wait_for_phase(&id, WorkloadPhase::Running, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(running.status.phase, WorkloadPhase::Running);
    assert!(running.status.allocation.is_some());
    // The same view the service gives.
    let (record, at) = services.workloads.get(&direct, &id).unwrap();
    assert_eq!(running, services.workloads.view_of(&record, at));

    // Explain.
    let decision = viewer.explain(&id).await.unwrap().expect("a decision");
    assert_eq!(decision.kind, DecisionKind::Placed);
    assert_eq!(Some(decision), server.state().engine.explain(&id));

    // Preview: what the service says, to the last field.
    let preview = viewer.preview(training("probe", 2, 4)).await.unwrap();
    let expected = services
        .workloads
        .preview(&direct, training("probe", 2, 4))
        .await
        .unwrap();
    assert_eq!(preview, expected);
    assert!(preview.placeable);
    assert_eq!(preview.ranks.len(), 8);
    let too_big = viewer.preview(training("huge", 5, 8)).await.unwrap();
    assert!(!too_big.placeable && !too_big.reasons.is_empty());

    // Resize.
    user.submit(inference("serve", 2, 2, 1, 4)).await.unwrap();
    viewer
        .wait_for_phase(
            &wid("serve"),
            WorkloadPhase::Running,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    let accepted = user.resize(&wid("serve"), 3).await.unwrap();
    assert!(accepted > Revision::ZERO);
    let state = server.state().clone();
    until("serve runs three replicas", || {
        state
            .view()
            .snapshot
            .allocations()
            .values()
            .any(|a| a.workload() == &wid("serve") && a.ranks().len() == 6)
    })
    .await;

    // A queue and the cluster, once what they show stands still.
    user.submit(job("waiting", 64)).await.unwrap();
    until("waiting waits", || {
        state.view().queues.pending_count(&"a".parse().unwrap()) == 1
    })
    .await;
    let queue = "a".parse().unwrap();
    let mut same = false;
    for _ in 0..100 {
        let before = services.cluster.queue_status(&direct, &queue).unwrap();
        let got = viewer.queue_status(&queue).await.unwrap();
        if got == before {
            assert_eq!((got.pending, got.running), (1, 2));
            assert!(got.usage[0].in_use >= 6, "{:?}", got.usage);
            assert_eq!(got.order[0].workload, wid("waiting"));
            same = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(same, "the queue's status never stood still");
    let status = viewer.cluster_status().await.unwrap();
    assert!(status.leader && status.epoch.is_some());
    assert_eq!(status.topology.gpu_count, 32);
    assert_eq!(status.free_gpus.get(&common::H100), Some(&24));

    // Withdraw, and wait for it.
    user.withdraw(&wid("waiting")).await.unwrap();
    let gone = viewer
        .wait_for_phase(
            &wid("waiting"),
            WorkloadPhase::Withdrawn,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    assert_eq!(gone.status.phase, WorkloadPhase::Withdrawn);
    assert!(server.server.shutdown().await.is_clean());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lists_are_followed_page_by_page() {
    let server = Cluster::leading("node-a").await;
    let user = server.client(Some(USER_TOKEN)).await;
    let admin = server.client(Some(ADMIN_TOKEN)).await;
    for n in 0..11 {
        user.submit(job(&format!("w{n:02}"), 1)).await.unwrap();
    }
    server.placed("w10").await;
    user.submit(job("waiting", 64)).await.unwrap();
    let state = server.state().clone();
    until("waiting waits", || {
        state.view().queues.pending_count(&"a".parse().unwrap()) == 1
    })
    .await;
    let mut expected: Vec<String> = (0..11).map(|n| format!("w{n:02}")).collect();
    expected.push("waiting".into());

    // Every page size gives the same whole list, in ID order.
    for size in [0, 1, 3, 5, 12, 100] {
        let listing = user.workloads(WorkloadFilters::default()).page_size(size);
        let views = listing.collect_all(usize::MAX).await.unwrap();
        let ids: Vec<String> = views
            .iter()
            .map(|view| view.spec.id().to_string())
            .collect();
        assert_eq!(ids, expected, "page size {size}");
    }
    // Page by page, with the pages counted.
    let mut listing = user.workloads(WorkloadFilters::default()).page_size(5);
    let mut sizes = Vec::new();
    while let Some(page) = listing.next_page().await.unwrap() {
        sizes.push(page.len());
    }
    assert_eq!(sizes.iter().sum::<usize>(), 12);
    assert!(sizes.iter().all(|&size| size <= 5));
    assert!(listing.pages_fetched() >= 3 && listing.is_done());
    // A limit asks for no more pages than it needs.
    let listing = user.workloads(WorkloadFilters::default()).page_size(4);
    assert_eq!(listing.collect_all(6).await.unwrap().len(), 6);
    // As a stream.
    let ids: Vec<String> = user
        .workloads(WorkloadFilters::default())
        .page_size(2)
        .into_stream()
        .map(|view| view.unwrap().spec.id().to_string())
        .collect()
        .await;
    assert_eq!(ids, expected);

    // Filters.
    let filtered = |filter: WorkloadFilters| {
        let user = user.clone();
        async move {
            user.workloads(filter)
                .page_size(4)
                .collect_all(usize::MAX)
                .await
                .unwrap()
                .len()
        }
    };
    let phase = |phase| WorkloadFilters {
        phases: BTreeSet::from([phase]),
        ..WorkloadFilters::default()
    };
    assert_eq!(filtered(phase(WorkloadPhase::Running)).await, 11);
    assert_eq!(filtered(phase(WorkloadPhase::Pending)).await, 1);
    assert_eq!(filtered(phase(WorkloadPhase::Rejected)).await, 0);
    let queue_b = WorkloadFilters {
        queue: Some("b".parse().unwrap()),
        ..WorkloadFilters::default()
    };
    assert_eq!(filtered(queue_b).await, 0);
    // A page size the server refuses is an error of the listing.
    let mut refused = user
        .workloads(WorkloadFilters::default())
        .page_size(1_000_000);
    let error = refused.next().await.unwrap().unwrap_err();
    assert!(
        matches!(&error, ClientError::InvalidArgument { path, .. } if path == "page.page_size"),
        "{error:?}"
    );
    assert!(refused.next().await.is_none());

    // The administrator's lists.
    let view = state.view();
    let domains = admin
        .topology(None)
        .page_size(4)
        .collect_all(usize::MAX)
        .await
        .unwrap();
    let mut all: Vec<_> = view.topology.domains().cloned().collect();
    all.sort_by_key(|domain| domain.id());
    assert_eq!(domains, all);
    let nodes = admin
        .topology(Some(TopologyLevel::Node))
        .collect_all(usize::MAX)
        .await
        .unwrap();
    assert_eq!(nodes.len(), 4);
    let allocations = admin
        .allocations(AllocationFilters::default())
        .page_size(3)
        .collect_all(usize::MAX)
        .await
        .unwrap();
    let held: Vec<_> = view.snapshot.allocations().values().cloned().collect();
    assert_eq!(allocations, held);
    let of_w3 = admin
        .allocations(AllocationFilters {
            states: vec![AllocationState::Committed],
            workload: Some(wid("w03")),
        })
        .collect_all(10)
        .await
        .unwrap();
    assert_eq!(of_w3.len(), 1);
    let reservations = admin.reservations().collect_all(usize::MAX).await.unwrap();
    assert_eq!(reservations.len(), view.snapshot.reservations().len());
    assert!(server.server.shutdown().await.is_clean());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_administrator_in_core_types() {
    let server = Cluster::leading("node-a").await;
    let admin = server.client(Some(ADMIN_TOKEN)).await;
    let user = server.client(Some(USER_TOKEN)).await;
    let services = Services::new(server.state().clone());
    let direct = Caller::new(
        Principal {
            subject: "test".into(),
            role: Role::Admin,
            tenants: None,
        },
        server.state().next_request_id(),
    );

    // Bootstrapped already: nothing to write.
    let (revision, changed) = admin.bootstrap(&cluster()).await.unwrap();
    assert!(!changed);
    // The engine writes too, so the store may have moved on since.
    assert!(revision > Revision::ZERO && revision <= server.store.current_revision());
    let mut wrong = cluster();
    wrong.projects.clear();
    let error = admin.bootstrap(&wrong).await.unwrap_err();
    assert!(
        matches!(&error, ClientError::InvalidArgument { path, .. } if path == "queues[0].project_id"),
        "{error:?}"
    );

    // A domain, as the service describes it.
    let node = server
        .state()
        .view()
        .topology
        .domains_at(TopologyLevel::Node)[0];
    let detail = admin.domain(node).await.unwrap();
    assert_eq!(detail, services.cluster.domain(&direct, node).unwrap());
    assert_eq!(detail.gpus.len(), 8);

    // A signal reaches the next cycle.
    user.submit(job("big", 64)).await.unwrap();
    let state = server.state().clone();
    until("big waits", || {
        state.view().queues.pending_count(&"a".parse().unwrap()) == 1
    })
    .await;
    admin
        .push_signal(&Signal::Withdraw {
            workload: wid("big"),
        })
        .await
        .unwrap();
    user.wait_for_phase(
        &wid("big"),
        WorkloadPhase::Withdrawn,
        Duration::from_secs(30),
    )
    .await
    .unwrap();

    // Health, written twice: the later revision is the later write.
    let record = HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(3)),
        HealthState::Degraded,
        RiskScore::new(300).unwrap(),
        vec!["ecc errors".into()],
        Timestamp::from_millis(5),
    );
    let first = admin.set_health(&record).await.unwrap();
    let second = admin.set_health(&record).await.unwrap();
    assert!(second > first);

    // A fault: the generated message in, core records out.
    let (applied, at) = admin
        .inject_fault(v1::FaultSpec {
            kind: Some(v1::fault_spec::Kind::GpuFault(v1::fault_spec::GpuFault {
                gpu_id: 5,
                state: v1::HealthState::Quarantined as i32,
                reason: "xid 79".into(),
            })),
        })
        .await
        .unwrap();
    assert!(at > second);
    assert_eq!(applied.len(), 1);
    assert_eq!(applied[0].component(), ComponentRef::Gpu(GpuId::new(5)));
    assert_eq!(applied[0].state(), HealthState::Quarantined);

    // A cycle.
    assert!(admin.trigger_cycle().await.unwrap());

    // The policy, read and written by compare-and-swap.
    let policy = admin.policy().await.unwrap();
    assert_eq!((policy.name.as_str(), policy.version), ("default", 1));
    assert!(policy.toml.contains("tie_shuffle"));
    assert_eq!(
        policy.fingerprint,
        PolicySet::builtin(PolicyConfig::default()).fingerprint()
    );
    let written = admin.set_policy("default", 2, "", None).await.unwrap();
    let rewritten = admin
        .set_policy("default", 2, "tie_shuffle = true", Some(written))
        .await
        .unwrap();
    assert!(rewritten > written);
    assert_eq!(
        admin.set_policy("default", 2, "", Some(written)).await,
        Err(ClientError::Conflict(format!(
            "policy default@2 was written at revision {rewritten}, not {written}"
        )))
    );

    // The metrics.
    assert!(admin.metrics().await.unwrap().contains("topsched_"));
    assert!(server.server.shutdown().await.is_clean());
}

// ---------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn errors_come_back_as_the_server_had_them() {
    let server = Cluster::leading("node-a").await;
    let user = server.client(Some(USER_TOKEN)).await;
    let viewer = server.client(Some(VIEWER_TOKEN)).await;
    let admin = server.client(Some(ADMIN_TOKEN)).await;
    user.submit(inference("serve", 1, 1, 1, 2)).await.unwrap();
    user.submit(training("train", 1, 4)).await.unwrap();
    server.placed("serve").await;
    server.placed("train").await;

    assert_eq!(
        viewer.workload(&wid("ghost")).await,
        Err(ClientError::NotFound {
            kind: "workload".into(),
            id: "ghost".into()
        })
    );
    assert_eq!(
        viewer.explain(&wid("ghost")).await,
        Err(ClientError::NotFound {
            kind: "workload".into(),
            id: "ghost".into()
        })
    );
    // On the first attempt, a workload that is there is somebody
    // else's.
    assert_eq!(
        user.submit(job("serve", 3)).await,
        Err(ClientError::AlreadyExists {
            kind: "workload".into(),
            id: "serve".into()
        })
    );
    let error = user.resize(&wid("serve"), 9).await.unwrap_err();
    assert!(
        matches!(&error, ClientError::InvalidArgument { path, message }
            if path == "replicas" && message.contains("1 to 2 replicas")),
        "{error:?}"
    );
    let error = user.resize(&wid("train"), 2).await.unwrap_err();
    assert!(
        matches!(&error, ClientError::FailedPrecondition { .. }),
        "{error:?}"
    );
    let mut nowhere = serde_json::to_value(job("lost", 1)).unwrap();
    nowhere["queue"] = "nowhere".into();
    let nowhere: Workload = serde_json::from_value(nowhere).unwrap();
    let error = user.submit(nowhere).await.unwrap_err();
    assert!(
        matches!(&error, ClientError::FailedPrecondition { message, .. } if message.contains("nowhere")),
        "{error:?}"
    );
    let error = admin.set_policy("default", 1, "", None).await.unwrap_err();
    assert!(
        matches!(&error, ClientError::Conflict(text) if text.contains("default@1")),
        "{error:?}"
    );
    assert!(!error.is_transient());

    // Who is asking.
    assert_eq!(
        viewer.submit(job("v", 1)).await,
        Err(ClientError::PermissionDenied)
    );
    assert_eq!(user.policy().await, Err(ClientError::PermissionDenied));
    assert_eq!(
        user.topology(None).collect_all(1).await,
        Err(ClientError::PermissionDenied)
    );
    for token in [None, Some("no-such-token")] {
        let nobody = server.client(token).await;
        assert_eq!(
            nobody.cluster_status().await,
            Err(ClientError::Unauthenticated)
        );
        assert!(matches!(
            nobody.notices(None).await,
            Err(ClientError::Unauthenticated)
        ));
    }
    // None of them is worth asking again.
    assert!(!ClientError::PermissionDenied.is_transient());

    // A server that does not lead: asked as often as the policy
    // allows, and then the error.
    let follower = Cluster::start_on("node-b", server.store.clone());
    let admin_b = follower.client(Some(ADMIN_TOKEN)).await;
    let engine = follower.state().engine.clone();
    until("the follower has looked", || {
        engine.status().mirror_revision > Revision::ZERO
    })
    .await;
    assert_eq!(admin_b.trigger_cycle().await, Err(ClientError::NotLeader));
    assert!(!admin_b.cluster_status().await.unwrap().leader);
    follower.server.shutdown().await;
    server.server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn waiting_for_a_phase_that_does_not_come() {
    let server = Cluster::leading("node-a").await;
    let user = server.client(Some(USER_TOKEN)).await;
    // More than the cluster has: it waits, and never runs.
    user.submit(job("big", 64)).await.unwrap();
    let started = Instant::now();
    let error = user
        .wait_for_phase(
            &wid("big"),
            WorkloadPhase::Running,
            Duration::from_millis(600),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&error, ClientError::Unavailable(text)
            if text.contains("was not running within 600 ms") && text.contains("it is pending")),
        "{error:?}"
    );
    let took = started.elapsed();
    assert!(
        took >= Duration::from_millis(600) && took < Duration::from_secs(10),
        "{took:?}"
    );
    // The phase it is in, it is in at once.
    user.wait_for_phase(&wid("big"), WorkloadPhase::Pending, Duration::ZERO)
        .await
        .unwrap();

    // Ended another way, it will never get there: not waited for.
    user.withdraw(&wid("big")).await.unwrap();
    user.wait_for_phase(
        &wid("big"),
        WorkloadPhase::Withdrawn,
        Duration::from_secs(30),
    )
    .await
    .unwrap();
    let started = Instant::now();
    let error = user
        .wait_for_phase(&wid("big"), WorkloadPhase::Running, Duration::from_secs(60))
        .await
        .unwrap_err();
    assert_eq!(
        error,
        ClientError::FailedPrecondition {
            message: "workload big is withdrawn, and will not be running".into(),
            reasons: Vec::new(),
        }
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    // And one that is not there is not waited for either.
    assert!(matches!(
        user.wait_for_phase(
            &wid("ghost"),
            WorkloadPhase::Running,
            Duration::from_secs(60)
        )
        .await,
        Err(ClientError::NotFound { .. })
    ));
    server.server.shutdown().await;
}

// ---------------------------------------------------------------------
// The streams of a real engine
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_streams_of_a_real_engine() {
    let server = Cluster::leading("node-a").await;
    let user = server.client(Some(USER_TOKEN)).await;
    let mut decisions = user.decisions(DecisionFilter::default()).await.unwrap();
    let mut of_w2 = user
        .decisions(DecisionFilter {
            workload: Some(wid("w2")),
            from_cycle: None,
        })
        .await
        .unwrap();
    let mut notices = user.notices(None).await.unwrap();

    for n in 0..4 {
        user.submit(job(&format!("w{n}"), 2)).await.unwrap();
    }
    // Every placement is streamed, once, in the order of the cycles.
    let mut placed = BTreeSet::new();
    let mut last_cycle = 0;
    while placed.len() < 4 {
        let item = tokio::time::timeout(Duration::from_secs(30), decisions.next())
            .await
            .expect("a decision in time")
            .expect("the stream goes on")
            .unwrap();
        let DecisionItem::Decision(record) = item else {
            panic!("a gap in a stream nobody cut: {item:?}");
        };
        assert!(record.cycle >= last_cycle);
        last_cycle = record.cycle;
        if record.kind == DecisionKind::Placed {
            assert!(
                placed.insert(record.workload.clone().unwrap()),
                "{record:?} twice"
            );
        }
    }
    let item = of_w2.next().await.unwrap().unwrap();
    assert!(
        matches!(&item, DecisionItem::Decision(record) if record.workload == Some(wid("w2"))),
        "{item:?}"
    );
    assert_eq!(decisions.stats().reconnects, 0);
    assert_eq!(decisions.resume_cycle(), Some(last_cycle));

    // A resize tells the workload's runtime to bind the new GPUs.
    user.submit(inference("serve", 1, 2, 1, 3)).await.unwrap();
    server.placed("serve").await;
    user.resize(&wid("serve"), 2).await.unwrap();
    let item = tokio::time::timeout(Duration::from_secs(30), notices.next())
        .await
        .expect("a notice in time")
        .unwrap()
        .unwrap();
    let NoticeItem::Notice(id, notice) = item else {
        panic!("{item:?}");
    };
    assert!(
        matches!(&notice, Notice::RebindRequired { added, .. } if added.len() == 2),
        "{notice:?}"
    );
    assert_eq!(notices.last_id(), Some(id));
    // Asked for again from its cycle, it comes again; from the start
    // of time, the stream begins with what is missing.
    let mut replayed = user.notices(Some(id.cycle)).await.unwrap();
    assert_eq!(
        replayed.next().await.unwrap().unwrap(),
        NoticeItem::Notice(id, notice)
    );
    let mut from_the_start = user.notices(Some(0)).await.unwrap();
    let first = from_the_start.next().await.unwrap().unwrap();
    assert!(
        matches!(first, NoticeItem::Gap { from: 0, to } if to >= 1 && to <= id.cycle),
        "{first:?}"
    );

    // When the server goes, a subscription tries again, and then says
    // so.
    let stopping = server.server.clone();
    tokio::spawn(async move { stopping.shutdown().await });
    let ended = loop {
        match tokio::time::timeout(Duration::from_secs(30), notices.next())
            .await
            .expect("an end in time")
        {
            Some(Ok(_)) => {}
            Some(Err(error)) => break error,
            None => panic!("the subscription ended without saying why"),
        }
    };
    assert!(ended.is_transient(), "{ended:?}");
    assert!(notices.next().await.is_none());
}

// ---------------------------------------------------------------------
// The time limit
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_that_is_not_answered_in_time_is_unavailable() {
    let server = Chaotic::start("node-a", Limits::default()).await;
    let mut config = client_config(server.addr, None);
    config.request_timeout_ms = 150;
    config.retry.max_attempts = 3;
    let client = RuntimeClient::connect(config).await.unwrap();
    client.cluster_status().await.unwrap();

    // A read that is never answered: asked three times, each for its
    // 150 ms, and then the error.
    server.chaos.force("GetClusterStatus", [Fault::Stall; 3]);
    let started = Instant::now();
    let error = client.cluster_status().await.unwrap_err();
    let took = started.elapsed();
    assert!(
        matches!(&error, ClientError::Unavailable(text) if text.contains("no answer within 150 ms")),
        "{error:?}"
    );
    assert!(
        took >= Duration::from_millis(450) && took < Duration::from_secs(10),
        "{took:?}"
    );
    assert_eq!(server.chaos.seen("GetClusterStatus").requests, 4);
    // Answered the third time, it is answered.
    server.chaos.force("GetClusterStatus", [Fault::Stall; 2]);
    client.cluster_status().await.unwrap();

    // A write that may not be made twice is asked once.
    server.chaos.force("SetPolicy", [Fault::Stall]);
    let error = client.set_policy("spare", 1, "", None).await.unwrap_err();
    assert!(matches!(error, ClientError::Unavailable(_)));
    assert_eq!(server.chaos.seen("SetPolicy").requests, 1);

    // A stream has the limit for its opening, not for its life.
    server
        .chaos
        .force("WatchNotices", [Fault::Stall, Fault::Stall]);
    let mut notices = client.notices(None).await.unwrap();
    assert_eq!(server.chaos.seen("WatchNotices").requests, 3);
    let quiet = tokio::time::timeout(Duration::from_millis(600), notices.next()).await;
    assert!(quiet.is_err(), "an idle stream ended: {quiet:?}");
}

// ---------------------------------------------------------------------
// TLS
// ---------------------------------------------------------------------

/// A certificate authority, and certificates it signed, as PEM.
struct Pki {
    ca: String,
    server: (String, String),
    client: (String, String),
    /// An authority nobody trusts, and a client certificate of its.
    stranger_ca: String,
    stranger: (String, String),
}

fn pki() -> Pki {
    use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair};
    let authority = |name: &str| {
        let key = KeyPair::generate().unwrap();
        let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, name);
        let cert = params.self_signed(&key).unwrap();
        (cert.pem(), Issuer::new(params, key))
    };
    let signed = |issuer: &Issuer<'static, KeyPair>, names: &[&str]| {
        let key = KeyPair::generate().unwrap();
        let params = CertificateParams::new(
            names
                .iter()
                .map(|name| (*name).to_owned())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let cert = params.signed_by(&key, issuer).unwrap();
        (cert.pem(), key.serialize_pem())
    };
    let (ca, issuer) = authority("topsched test authority");
    let (stranger_ca, stranger_issuer) = authority("somebody else");
    Pki {
        server: signed(&issuer, &["localhost", "127.0.0.1"]),
        client: signed(&issuer, &["client"]),
        stranger: signed(&stranger_issuer, &["client"]),
        ca,
        stranger_ca,
    }
}

/// Serves the API of `server` over TLS, asking clients for a
/// certificate if `mutual`. Returns where.
async fn serve_tls(server: &Chaotic, pki: &Pki, mutual: bool) -> std::net::SocketAddr {
    use tonic::transport::{Certificate, Identity, ServerTlsConfig};
    let mut tls = ServerTlsConfig::new().identity(Identity::from_pem(&pki.server.0, &pki.server.1));
    if mutual {
        tls = tls.client_ca_root(Certificate::from_pem(&pki.ca));
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let routes = grpc::router(server.state.clone());
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .tls_config(tls)
            .unwrap()
            .add_routes(routes)
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
            .await
            .unwrap();
    });
    addr
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_client_speaks_tls_and_presents_its_certificate() {
    let pki = pki();
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, pem: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, pem).unwrap();
        path.to_string_lossy().into_owned()
    };
    let ca = file("ca.pem", &pki.ca);
    let stranger_ca = file("stranger-ca.pem", &pki.stranger_ca);
    let cert = file("client.pem", &pki.client.0);
    let key = file("client.key", &pki.client.1);
    let stranger_cert = file("stranger.pem", &pki.stranger.0);
    let stranger_key = file("stranger.key", &pki.stranger.1);

    let server = Chaotic::start("node-a", Limits::default()).await;
    let plain = serve_tls(&server, &pki, false).await;
    let mutual = serve_tls(&server, &pki, true).await;
    let config = |addr: std::net::SocketAddr, tls: ClientTls| {
        let mut config = ClientConfig::new(format!("https://{addr}"));
        config.tls = Some(tls);
        config.retry = common::brisk();
        config.connect_timeout_ms = 3_000;
        config.request_timeout_ms = 3_000;
        config
    };
    let trusting = |ca: &str| ClientTls {
        ca_path: ca.to_owned(),
        cert_path: None,
        key_path: None,
    };

    // The server's certificate, signed by the authority the client
    // trusts: calls and streams work.
    let client = RuntimeClient::connect(config(plain, trusting(&ca)))
        .await
        .unwrap();
    assert_eq!(
        client.cluster_status().await.unwrap().topology.gpu_count,
        32
    );
    client.submit(job("over-tls", 1)).await.unwrap();
    assert_eq!(
        client.workload(&wid("over-tls")).await.unwrap().spec.id(),
        &wid("over-tls")
    );
    client.notices(None).await.unwrap();

    // Signed by one it does not: no connection, and nothing sent.
    let error = match RuntimeClient::connect(config(plain, trusting(&stranger_ca))).await {
        Err(error) => error,
        // If the handshake is put off until the first call, it fails
        // there.
        Ok(client) => client.cluster_status().await.unwrap_err(),
    };
    assert!(error.is_transient(), "{error:?}");

    // A server that asks for a certificate: with one it trusts, yes.
    let with_cert = |cert: &str, key: &str| ClientTls {
        ca_path: ca.clone(),
        cert_path: Some(cert.to_owned()),
        key_path: Some(key.to_owned()),
    };
    let client = RuntimeClient::connect(config(mutual, with_cert(&cert, &key)))
        .await
        .unwrap();
    assert!(client.cluster_status().await.is_ok());
    // Without one, or with one of another authority, no.
    for tls in [trusting(&ca), with_cert(&stranger_cert, &stranger_key)] {
        let refused = match RuntimeClient::connect(config(mutual, tls)).await {
            Err(error) => error,
            Ok(client) => client.cluster_status().await.unwrap_err(),
        };
        assert!(refused.is_transient(), "{refused:?}");
    }
    // A key that is none: refused, one way or the other.
    let refused = match RuntimeClient::connect(config(mutual, with_cert(&cert, &ca))).await {
        Err(error) => error,
        Ok(client) => client.cluster_status().await.unwrap_err(),
    };
    assert!(
        matches!(&refused, ClientError::InvalidArgument { .. }) || refused.is_transient(),
        "{refused:?}"
    );
    // A plain client is not let in by a TLS server.
    let mut in_the_clear = ClientConfig::new(format!("http://{plain}"));
    in_the_clear.retry = common::brisk();
    in_the_clear.request_timeout_ms = 2_000;
    let refused = match RuntimeClient::connect(in_the_clear).await {
        Err(error) => error,
        Ok(client) => client.cluster_status().await.unwrap_err(),
    };
    assert!(refused.is_transient(), "{refused:?}");
}
