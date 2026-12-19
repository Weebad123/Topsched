//! The cluster service, in front of a running engine: queues, the
//! scheduler's status, the topology, allocations and reservations.

mod common;

use std::collections::BTreeSet;

use common::{admin, job, training, user, viewer, Harness, H100};
use topsched_api::pagination::PageRequest;
use topsched_api::service::{AllocationFilters, ReservationFilters, MAX_ORDER};
use topsched_api::topsched_engine::topsched_store::KvStore;
use topsched_api::topsched_model::allocation::AllocationState;
use topsched_api::topsched_model::constraints::{
    Constraints, GpuSelector, Preferences, SparePolicy,
};
use topsched_api::topsched_model::ids::{DomainId, QueueId, Timestamp, WorkloadId};
use topsched_api::topsched_model::topology::{Endpoint, TopologyLevel};
use topsched_api::topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_api::{ApiError, Role};

fn qid(name: &str) -> QueueId {
    name.parse().unwrap()
}

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

/// A batch job of `gpus` H100s in `queue`, of priority `class`.
fn queued(id: &str, queue: &str, class: &str, gpus: u32) -> Workload {
    Workload::new(
        wid(id),
        common::tenant_id("acme"),
        "research".parse().unwrap(),
        qid(queue),
        class.parse().unwrap(),
        WorkloadKind::Batch,
        vec![RoleSet::new("worker", gpus, 1, None, None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(H100)),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        Timestamp::from_millis(common::NOW),
    )
    .unwrap()
}

/// Fills the cluster: a 16-GPU gang in each queue.
async fn fill(h: &Harness) {
    let workloads = &h.services.workloads;
    workloads.submit(&user(), training("fill-a", 2, 8)).unwrap();
    let mut b = queued("fill-b", "b", "normal", 16);
    b = Workload::new(
        b.id().clone(),
        b.tenant().clone(),
        b.project().clone(),
        b.queue().clone(),
        b.priority_class().clone(),
        WorkloadKind::Training,
        vec![RoleSet::new("worker", 2, 8, None, None).unwrap()],
        b.constraints().clone(),
        b.preferences().clone(),
        b.spares(),
        *b.lifecycle(),
        b.submitted_at(),
    )
    .unwrap();
    workloads.submit(&user(), b).unwrap();
    let state = h.state.clone();
    h.drive_until("the cluster is full", || {
        state.view().snapshot.allocations().len() == 2
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_empty_queue_and_one_that_does_not_exist() {
    let h = Harness::start("node-a");
    let status = h
        .services
        .cluster
        .queue_status(&viewer(), &qid("a"))
        .unwrap();
    assert_eq!(status.pending, 0);
    assert_eq!(status.running, 0);
    assert_eq!(status.standing_bp, 0);
    assert!(status.order.is_empty());
    assert!(status.reservations.is_empty());
    assert_eq!(status.usage.len(), 1);
    let usage = &status.usage[0];
    assert_eq!(
        (
            usage.model.clone(),
            usage.guaranteed,
            usage.limit,
            usage.in_use
        ),
        (H100, 16, 32, 0)
    );
    assert_eq!(
        h.services.cluster.queue_status(&viewer(), &qid("nowhere")),
        Err(ApiError::not_found("queue", "nowhere"))
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_queue_shows_its_usage_standing_and_order() {
    let h = Harness::start("node-a");
    h.lead().await;
    fill(&h).await;
    let workloads = &h.services.workloads;
    // Waiting behind the full cluster, in three classes.
    workloads
        .submit(&user(), queued("low-1", "a", "low", 4))
        .unwrap();
    workloads
        .submit(&user(), queued("high-1", "a", "high", 4))
        .unwrap();
    workloads
        .submit(&user(), queued("normal-1", "a", "normal", 4))
        .unwrap();
    workloads
        .submit(&user(), queued("normal-2", "a", "normal", 2))
        .unwrap();
    let state = h.state.clone();
    h.drive_until("the four wait in queue a", || {
        state.view().queues.pending_count(&qid("a")) == 4
    })
    .await;

    let status = h
        .services
        .cluster
        .queue_status(&viewer(), &qid("a"))
        .unwrap();
    assert_eq!(status.pending, 4);
    assert_eq!(status.running, 1);
    assert_eq!(status.usage[0].in_use, 16);
    assert!(status.standing_bp > 0);
    let order: Vec<&str> = status.order.iter().map(|q| q.workload.as_str()).collect();
    assert_eq!(order[0], "high-1");
    assert_eq!(*order.last().unwrap(), "low-1");
    assert_eq!(
        status.order.iter().map(|q| q.position).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    let priorities: Vec<i64> = status.order.iter().map(|q| q.effective_priority).collect();
    assert!(
        priorities.windows(2).all(|pair| pair[0] >= pair[1]),
        "{priorities:?}"
    );
    assert!(priorities[0] >= 1_000 && priorities[3] >= 100 && priorities[3] < 200);

    // Queue b: one running, none waiting.
    let b = h
        .services
        .cluster
        .queue_status(&viewer(), &qid("b"))
        .unwrap();
    assert_eq!((b.pending, b.running, b.usage[0].in_use), (0, 1, 16));
    assert!(b.order.is_empty());

    // A submission no cycle has taken in yet waits, with no place yet.
    workloads
        .submit(&user(), queued("fresh", "a", "high", 1))
        .unwrap();
    h.settle().await;
    let status = h
        .services
        .cluster
        .queue_status(&viewer(), &qid("a"))
        .unwrap();
    if matches!(
        h.state.view().records.get(&wid("fresh")),
        Some((record, _)) if matches!(record.status, topsched_api::topsched_engine::WorkloadStatus::Submitted)
    ) {
        assert_eq!(status.pending, 5);
        assert_eq!(status.order.len(), 4);
    }
    // The reservations shown are those of the queue's workloads.
    let view = h.state.view();
    for reservation in &status.reservations {
        let (record, _) = &view.records[reservation.workload()];
        assert_eq!(record.spec.queue(), &qid("a"));
    }
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_order_is_capped() {
    let h = Harness::start("node-a");
    h.lead().await;
    fill(&h).await;
    let extra = MAX_ORDER + 7;
    for n in 0..extra {
        h.services
            .workloads
            .submit(&user(), queued(&format!("w{n:05}"), "a", "normal", 1))
            .unwrap();
    }
    let state = h.state.clone();
    h.drive_until("they all wait in queue a", || {
        state.view().queues.pending_count(&qid("a")) == extra
    })
    .await;
    let status = h
        .services
        .cluster
        .queue_status(&viewer(), &qid("a"))
        .unwrap();
    assert_eq!(status.pending as usize, extra);
    assert_eq!(status.order.len(), MAX_ORDER);
    assert_eq!(
        status.order.last().unwrap().position as usize,
        MAX_ORDER - 1
    );
    let distinct: BTreeSet<_> = status.order.iter().map(|q| &q.workload).collect();
    assert_eq!(distinct.len(), MAX_ORDER);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_cluster_status_counts_what_is_free() {
    let h = Harness::start("node-a");
    h.lead().await;
    let (status, summary, free) = h.services.cluster.cluster_status(&viewer()).unwrap();
    assert!(status.leader);
    assert_eq!(summary.gpu_count, 32);
    assert_eq!(free.get(&H100), Some(&32));

    h.services.workloads.submit(&user(), job("w1", 8)).unwrap();
    let state = h.state.clone();
    h.drive_until("w1 is placed", || {
        state.view().snapshot.allocations().len() == 1
    })
    .await;
    let handle = h.handle.clone();
    common::until("the status counts it", || handle.status().running == 1).await;
    let (status, _, free) = h.services.cluster.cluster_status(&viewer()).unwrap();
    assert_eq!(free.get(&H100), Some(&24));
    assert_eq!(status.running, 1);
    assert_eq!(status.free_gpus, 24);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_topology_pages_its_domains_by_id_and_level() {
    let h = Harness::start("node-a");
    let cluster = &h.services.cluster;
    let topology = h.state.view().topology.clone();
    let mut expected: Vec<DomainId> = topology.domains().map(|domain| domain.id()).collect();
    expected.sort();

    let list = |level: Option<TopologyLevel>, size: u32| {
        let mut token: Option<String> = None;
        let mut ids = Vec::new();
        loop {
            let (summary, page) = cluster
                .topology(
                    &admin(),
                    level,
                    &PageRequest {
                        page_size: size,
                        token: token.clone(),
                    },
                )
                .unwrap();
            assert_eq!(summary.gpu_count, 32);
            assert!(page.items.len() <= size as usize);
            ids.extend(page.items.iter().map(|domain| domain.id()));
            token = page.next_token;
            if token.is_none() {
                return ids;
            }
        }
    };
    for size in [1, 3, 10, 1_000] {
        assert_eq!(list(None, size), expected, "{size}");
    }
    let nodes = list(Some(TopologyLevel::Node), 3);
    assert_eq!(nodes.len(), 4);
    assert_eq!(nodes, topology.domains_at(TopologyLevel::Node).to_vec());
    assert!(list(Some(TopologyLevel::Gpu), 5).is_empty());

    // A token of one level is refused with another.
    let (_, page) = cluster
        .topology(&admin(), Some(TopologyLevel::Node), &PageRequest::of(1))
        .unwrap();
    let result = cluster.topology(
        &admin(),
        None,
        &PageRequest::after(1, page.next_token.unwrap()),
    );
    assert!(matches!(&result, Err(ApiError::InvalidArgument { path, .. }) if path == "page_token"));
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_domain_shows_its_children_gpus_uplinks_and_what_is_free() {
    let h = Harness::start("node-a");
    h.lead().await;
    let cluster = &h.services.cluster;
    let topology = h.state.view().topology.clone();
    let root = topology.root();

    let detail = cluster.domain(&admin(), root).unwrap();
    assert_eq!(detail.domain.id(), root);
    assert_eq!(detail.gpus.len(), 32);
    assert_eq!(detail.children.len(), topology.children(root).len());
    // Nothing leaves the whole cluster.
    assert!(detail.uplinks.is_empty());
    assert_eq!(detail.free.get(&H100), Some(&32));

    let node = topology.domains_at(TopologyLevel::Node)[0];
    let detail = cluster.domain(&admin(), node).unwrap();
    assert_eq!(detail.domain.level(), TopologyLevel::Node);
    assert_eq!(detail.gpus.len(), 8);
    let gpus: BTreeSet<_> = detail.gpus.iter().map(|gpu| gpu.id).collect();
    assert_eq!(gpus.len(), 8);
    assert!(!detail.uplinks.is_empty());
    let ids: Vec<_> = detail.uplinks.iter().map(|link| link.id()).collect();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(ids, sorted);
    // Every uplink has one end in the node and one outside it.
    for link in &detail.uplinks {
        let inside = |end: Endpoint| match end {
            Endpoint::Gpu(gpu) => gpus.contains(&gpu),
            Endpoint::Nic(nic) => topology
                .nic(nic)
                .is_some_and(|nic| gpus.contains(&topology.node(nic.node()).unwrap().gpus()[0])),
            Endpoint::Switch(_) => false,
        };
        assert_ne!(inside(link.a()), inside(link.b()), "{link:?}");
    }
    assert_eq!(detail.free.get(&H100), Some(&8));

    // A gang on the node: its GPUs are no longer free.
    h.services
        .workloads
        .submit(&user(), training("w1", 1, 8))
        .unwrap();
    let state = h.state.clone();
    h.drive_until("w1 is placed", || {
        state.view().snapshot.allocations().len() == 1
    })
    .await;
    let total: u32 = topology
        .domains_at(TopologyLevel::Node)
        .iter()
        .map(|&node| cluster.domain(&admin(), node).unwrap().free[&H100])
        .sum();
    assert_eq!(total, 24);

    assert_eq!(
        cluster.domain(&admin(), DomainId::new(9_999)),
        Err(ApiError::not_found("domain", 9_999))
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn allocations_and_reservations_are_listed_from_the_store() {
    let h = Harness::start("node-a");
    h.lead().await;
    for n in 0..5 {
        h.services
            .workloads
            .submit(&user(), job(&format!("w{n}"), 2))
            .unwrap();
    }
    let state = h.state.clone();
    h.drive_until("all five are placed", || {
        state.view().snapshot.allocations().len() == 5
    })
    .await;
    let cluster = &h.services.cluster;

    let list = |filters: &AllocationFilters, size: u32| {
        let mut token: Option<String> = None;
        let mut all = Vec::new();
        loop {
            let page = cluster
                .allocations(
                    &admin(),
                    filters,
                    &PageRequest {
                        page_size: size,
                        token: token.clone(),
                    },
                )
                .unwrap();
            all.extend(page.items);
            token = page.next_token;
            if token.is_none() {
                return all;
            }
        }
    };
    let everything = list(&AllocationFilters::default(), 2);
    assert_eq!(everything.len(), 5);
    let ids: Vec<_> = everything.iter().map(|a| a.id().clone()).collect();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(ids, sorted);
    // The same as the engine's view.
    let view = h.state.view();
    let viewed: Vec<_> = view.snapshot.allocations().values().cloned().collect();
    assert_eq!(everything, viewed);

    let one = list(
        &AllocationFilters {
            workload: Some(wid("w3")),
            ..AllocationFilters::default()
        },
        1,
    );
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].workload(), &wid("w3"));
    let committed = list(
        &AllocationFilters {
            states: vec![AllocationState::Committed],
            ..AllocationFilters::default()
        },
        3,
    );
    assert_eq!(committed.len(), 5);
    let released = list(
        &AllocationFilters {
            states: vec![AllocationState::Released, AllocationState::RolledBack],
            ..AllocationFilters::default()
        },
        3,
    );
    assert!(released.is_empty());
    // States in any order are the same filters.
    let a = AllocationFilters {
        states: vec![AllocationState::Running, AllocationState::Bound],
        ..AllocationFilters::default()
    };
    let b = AllocationFilters {
        states: vec![AllocationState::Bound, AllocationState::Running],
        ..AllocationFilters::default()
    };
    use topsched_api::pagination::PageFilter;
    assert_eq!(
        PageFilter::<topsched_api::topsched_model::allocation::Allocation>::filter_hash(&a),
        PageFilter::<topsched_api::topsched_model::allocation::Allocation>::filter_hash(&b)
    );

    let reservations = cluster
        .reservations(
            &admin(),
            &ReservationFilters::default(),
            &PageRequest::first(),
        )
        .unwrap();
    assert_eq!(reservations.items.len(), view.snapshot.reservations().len());
    assert!(reservations.is_last());
    assert_eq!(
        reservations.revision,
        h.store.current_revision().min(reservations.revision)
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn who_may_read_what() {
    let h = Harness::start("node-a");
    let cluster = &h.services.cluster;
    let admin_only = Err::<(), _>(ApiError::PermissionDenied {
        required: Role::Admin,
    });
    for who in [viewer(), user()] {
        // The scheduler's reads are anybody's.
        cluster.queue_status(&who, &qid("a")).unwrap();
        cluster.cluster_status(&who).unwrap();
        // The administrator's are not.
        assert_eq!(
            cluster
                .topology(&who, None, &PageRequest::first())
                .map(|_| ()),
            admin_only
        );
        assert_eq!(
            cluster.domain(&who, DomainId::new(0)).map(|_| ()),
            admin_only
        );
        assert_eq!(
            cluster
                .allocations(&who, &AllocationFilters::default(), &PageRequest::first())
                .map(|_| ()),
            admin_only
        );
        assert_eq!(
            cluster
                .reservations(&who, &ReservationFilters::default(), &PageRequest::first())
                .map(|_| ()),
            admin_only
        );
        // Not even for a domain that does not exist.
        assert_eq!(
            cluster.domain(&who, DomainId::new(9_999)).map(|_| ()),
            admin_only
        );
    }
    cluster
        .topology(&admin(), None, &PageRequest::first())
        .unwrap();
    h.stop().await;
}
