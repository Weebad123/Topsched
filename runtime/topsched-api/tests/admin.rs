//! The admin service, in front of a running engine: bootstrap, signals,
//! health and faults, cycles, the policy and the metrics, and that only
//! an administrator may ask for any of them.

mod common;

use std::sync::Arc;

use common::{
    admin, api_config, caller, classes, job, queues, tenants, tokens, topology_spec, user, viewer,
    Harness,
};
use topsched_api::service::{AdminService, BootstrapRequest, Fault, Services};
use topsched_api::topsched_engine::topsched_core::cycle::{PolicyConfig, PolicySet, Signal};
use topsched_api::topsched_engine::topsched_core::topology::generators::{
    GeneratorSpec, HgxSuperpodParams,
};
use topsched_api::topsched_engine::topsched_core::topology::TopologySpec;
use topsched_api::topsched_engine::topsched_store::{KvStore, MemoryStore};
use topsched_api::topsched_engine::{CollectingSink, Engine, SharedClock};
use topsched_api::topsched_model::health::{
    ComponentRef, HealthRecord, HealthState, Placeability, RiskScore,
};
use topsched_api::topsched_model::ids::{
    DomainId, GpuId, LinkId, NodeId, PlaneId, Revision, WorkloadId,
};
use topsched_api::topsched_model::tenancy::Project;
use topsched_api::{ApiError, ApiState, Role};

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

fn projects() -> Vec<Project> {
    vec![Project {
        id: "research".parse().unwrap(),
        tenant: common::tenant_id("acme"),
    }]
}

fn request(policy_toml: &str) -> BootstrapRequest {
    BootstrapRequest {
        topology: topology_spec(),
        tenants: tenants(),
        projects: projects(),
        queues: queues(),
        classes: classes(),
        policy_toml: policy_toml.to_owned(),
    }
}

/// An admin service that writes to `store`, beside a running engine
/// that has a store of its own: to bootstrap a store nobody has
/// written.
fn admin_over(h: &Harness, store: Arc<MemoryStore>) -> AdminService {
    let state = ApiState::new(h.handle.clone(), store, api_config("node-a", tokens())).unwrap();
    AdminService::new(state)
}

// ---------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_bootstrap_writes_once_and_then_changes_nothing() {
    let h = Harness::start("node-a");
    let fresh = Arc::new(MemoryStore::default());
    let service = admin_over(&h, fresh.clone());
    let (revision, changed) = service.bootstrap(&admin(), request("")).unwrap();
    assert!(changed);
    assert_eq!(revision, fresh.current_revision());
    assert!(revision > Revision::ZERO);
    let (again, changed) = service.bootstrap(&admin(), request("")).unwrap();
    assert!(!changed);
    assert_eq!(again, revision);
    // The engine's own store, bootstrapped already: nothing to write.
    let (_, changed) = h.services.admin.bootstrap(&admin(), request("")).unwrap();
    assert!(!changed);
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_bootstrap_checks_its_policy_projects_and_cluster() {
    let h = Harness::start("node-a");
    let fresh = Arc::new(MemoryStore::default());
    let service = admin_over(&h, fresh.clone());
    let path_of = |result: Result<(Revision, bool), ApiError>| match result {
        Err(ApiError::InvalidArgument { path, .. }) => path,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        path_of(service.bootstrap(&admin(), request("not = [toml"))),
        "policy_toml"
    );
    assert_eq!(
        path_of(service.bootstrap(&admin(), request("no_such_field = 1"))),
        "policy_toml"
    );
    assert_eq!(
        path_of(service.bootstrap(
            &admin(),
            request("[placement]\ncross_domain_share_bp = 20000")
        )),
        "policy_toml"
    );

    let mut no_projects = request("");
    no_projects.projects.clear();
    assert_eq!(
        path_of(service.bootstrap(&admin(), no_projects)),
        "queues[0].project_id"
    );
    let mut stranger = request("");
    stranger.projects.push(Project {
        id: "other".parse().unwrap(),
        tenant: common::tenant_id("globex"),
    });
    assert_eq!(
        path_of(service.bootstrap(&admin(), stranger)),
        "projects[1].tenant_id"
    );
    let mut twice = request("");
    twice.projects.push(projects()[0].clone());
    assert_eq!(path_of(service.bootstrap(&admin(), twice)), "projects[1]");
    // Nothing was written by any of them.
    assert_eq!(fresh.current_revision(), Revision::ZERO);

    // The engine's store holds another cluster than this one.
    let mut bigger = request("");
    bigger.topology = TopologySpec::Generated {
        generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
            num_sus: 3,
            nodes_per_su: 2,
            ..HgxSuperpodParams::default()
        }),
    };
    assert!(matches!(
        h.services.admin.bootstrap(&admin(), bigger),
        Err(ApiError::FailedPrecondition { .. })
    ));
    h.stop().await;
}

// ---------------------------------------------------------------------
// Signals, health and faults
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_signal_pushed_by_an_administrator_reaches_the_cycle() {
    let h = Harness::start("node-a");
    h.lead().await;
    h.services
        .workloads
        .submit(&user(), job("big", 64))
        .unwrap();
    h.settle().await;
    h.services
        .admin
        .push_signal(
            &admin(),
            Signal::Withdraw {
                workload: wid("big"),
            },
        )
        .unwrap();
    let state = h.state.clone();
    h.drive_until(
        "big has ended",
        || matches!(state.view().records.get(&wid("big")), Some((record, _)) if !record.is_live()),
    )
    .await;
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_is_written_only_for_components_that_exist() {
    let h = Harness::start("node-a");
    let service = &h.services.admin;
    let record = |component, state| {
        HealthRecord::new(
            component,
            state,
            RiskScore::MIN,
            vec!["check".into()],
            h.state.now(),
        )
    };
    let first = service
        .set_health(
            &admin(),
            record(ComponentRef::Gpu(GpuId::new(3)), HealthState::Suspect),
        )
        .unwrap();
    let second = service
        .set_health(
            &admin(),
            record(ComponentRef::Gpu(GpuId::new(3)), HealthState::Degraded),
        )
        .unwrap();
    assert!(second > first);
    h.settle().await;
    assert_eq!(
        h.state.view().snapshot.gpu_health(GpuId::new(3)).0,
        Placeability::Avoid
    );
    for component in [
        ComponentRef::Gpu(GpuId::new(32)),
        ComponentRef::Node(NodeId::new(40)),
        ComponentRef::Link(LinkId::new(100_000)),
        ComponentRef::Plane(PlaneId::new(99)),
        ComponentRef::Domain(DomainId::new(9_999)),
    ] {
        let result = service.set_health(&admin(), record(component, HealthState::Quarantined));
        assert!(
            matches!(
                &result,
                Err(ApiError::NotFound {
                    kind: "component",
                    ..
                })
            ),
            "{component:?}: {result:?}"
        );
    }
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_fault_makes_its_record_and_a_repair_undoes_it() {
    let h = Harness::start("node-a");
    let service = &h.services.admin;
    let (link, node) = {
        let view = h.state.view();
        (
            view.topology.links().next().unwrap().id(),
            view.topology.nodes().nth(1).unwrap().id(),
        )
    };
    let now = h.state.now();
    let cases = [
        (
            Fault::GpuFault {
                gpu: GpuId::new(5),
                state: HealthState::Quarantined,
                reason: "xid 79".into(),
            },
            ComponentRef::Gpu(GpuId::new(5)),
            HealthState::Quarantined,
            RiskScore::MAX,
            "xid 79",
        ),
        (
            Fault::GpuFault {
                gpu: GpuId::new(6),
                state: HealthState::Suspect,
                reason: String::new(),
            },
            ComponentRef::Gpu(GpuId::new(6)),
            HealthState::Suspect,
            RiskScore::new(500).unwrap(),
            "injected fault: Suspect",
        ),
        (
            Fault::LinkDown { link },
            ComponentRef::Link(link),
            HealthState::Quarantined,
            RiskScore::MAX,
            "injected fault: link down",
        ),
        (
            Fault::NodeDown { node },
            ComponentRef::Node(node),
            HealthState::Quarantined,
            RiskScore::MAX,
            "injected fault: node down",
        ),
        (
            Fault::PlaneDown {
                plane: PlaneId::new(3),
            },
            ComponentRef::Plane(PlaneId::new(3)),
            HealthState::Quarantined,
            RiskScore::MAX,
            "injected fault: plane down",
        ),
    ];
    let mut last = Revision::ZERO;
    for (fault, component, state, risk, reason) in cases {
        let (records, revision) = service.inject_fault(&admin(), fault.clone()).unwrap();
        assert_eq!(
            records,
            vec![HealthRecord::new(
                component,
                state,
                risk,
                vec![reason.into()],
                now
            )],
            "{fault:?}"
        );
        assert!(revision > last);
        last = revision;
    }
    h.settle().await;
    assert_eq!(
        h.state.view().snapshot.gpu_health(GpuId::new(5)).0,
        Placeability::Excluded
    );

    let (records, _) = service
        .inject_fault(
            &admin(),
            Fault::RepairComponent {
                component: ComponentRef::Gpu(GpuId::new(5)),
            },
        )
        .unwrap();
    assert_eq!(records[0].state(), HealthState::Healthy);
    assert_eq!(records[0].risk(), RiskScore::MIN);
    h.settle().await;
    assert_eq!(
        h.state.view().snapshot.gpu_health(GpuId::new(5)).0,
        Placeability::Placeable
    );

    assert!(matches!(
        service.inject_fault(
            &admin(),
            Fault::PlaneDown {
                plane: PlaneId::new(99)
            }
        ),
        Err(ApiError::NotFound { .. })
    ));
    h.stop().await;
}

// ---------------------------------------------------------------------
// Cycles
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_the_leader_runs_a_cycle_when_asked() {
    let h = Harness::start("node-a");
    h.lead().await;
    // A second engine on the same store follows.
    let follower = Engine::start(
        common::engine_config("node-b"),
        h.store.clone(),
        h.clock.clone() as SharedClock,
        Arc::new(CollectingSink::new()),
    )
    .unwrap();
    let following = Services::new(
        ApiState::new(
            follower.clone(),
            h.store.clone(),
            api_config("node-b", tokens()),
        )
        .unwrap(),
    );
    common::until("node-b has stepped", || !follower.status().leader).await;
    assert_eq!(
        following.admin.trigger_cycle(&admin()),
        Err(ApiError::NotLeader)
    );

    let before = h.handle.status().last_cycle.map_or(0, |cycle| cycle.number);
    assert_eq!(h.services.admin.trigger_cycle(&admin()), Ok(true));
    let handle = h.handle.clone();
    h.drive_until("a cycle ran", || {
        handle
            .status()
            .last_cycle
            .is_some_and(|cycle| cycle.number > before)
    })
    .await;
    follower.shutdown().await;
    h.stop().await;
}

// ---------------------------------------------------------------------
// The topology's spec
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_topology_spec_reads_as_bootstrapped_and_builds_the_servers_topology() {
    use topsched_api::topsched_engine::topsched_core::topology::loader::from_spec;

    let h = Harness::start("node-a");
    h.lead().await;
    let spec = h.services.cluster.topology_spec(&admin()).unwrap();
    assert_eq!(spec, common::topology_spec());
    // Built again, it is the topology the server schedules: every
    // element under the same ID.
    let built = from_spec(&spec).unwrap();
    let view = h.state.view();
    assert_eq!(format!("{built:?}"), format!("{:?}", view.topology));
    // The administrator's alone, as every call of the service.
    for who in [user(), viewer()] {
        assert!(matches!(
            h.services.cluster.topology_spec(&who),
            Err(ApiError::PermissionDenied { .. })
        ));
    }
}

// ---------------------------------------------------------------------
// The policy
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_policy_reads_as_stored_and_is_the_one_decisions_record() {
    let h = Harness::start("node-a");
    h.lead().await;
    let policy = h.services.admin.get_policy(&admin()).unwrap();
    assert_eq!((policy.name.as_str(), policy.version), ("default", 1));
    let parsed: PolicyConfig = toml::from_str(&policy.toml).unwrap();
    assert_eq!(parsed, PolicyConfig::default());
    assert_eq!(
        policy.fingerprint,
        PolicySet::builtin(PolicyConfig::default()).fingerprint()
    );
    h.services.workloads.submit(&user(), job("w1", 1)).unwrap();
    let handle = h.handle.clone();
    h.drive_until("w1 is decided", || handle.explain(&wid("w1")).is_some())
        .await;
    assert_eq!(
        h.handle.explain(&wid("w1")).unwrap().policy_fingerprint,
        policy.fingerprint
    );
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_policy_is_written_by_compare_and_swap() {
    let h = Harness::start("node-a");
    let service = &h.services.admin;
    let conflict = |result: Result<Revision, ApiError>| {
        assert!(
            matches!(result, Err(ApiError::Conflict { .. })),
            "{result:?}"
        );
    };

    // A new version: only if there is none yet.
    let first = service
        .set_policy(&admin(), "default", 2, "", None)
        .unwrap();
    conflict(service.set_policy(&admin(), "default", 2, "", None));
    conflict(service.set_policy(
        &admin(),
        "default",
        2,
        "",
        Some(Revision::new(first.get() - 1)),
    ));
    let second = service
        .set_policy(&admin(), "default", 2, "tie_shuffle = true", Some(first))
        .unwrap();
    assert!(second > first);
    conflict(service.set_policy(&admin(), "default", 2, "", Some(first)));
    // Expecting a policy that is not there.
    conflict(service.set_policy(&admin(), "default", 3, "", Some(second)));

    // What does not parse, validate or agree with the request.
    let path_of = |result: Result<Revision, ApiError>| match result {
        Err(ApiError::InvalidArgument { path, .. }) => path,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        path_of(service.set_policy(&admin(), "default", 4, "x = [", None)),
        "policy_toml"
    );
    assert_eq!(
        path_of(service.set_policy(&admin(), "default", 4, "name = \"other\"", None)),
        "policy_toml"
    );
    assert_eq!(
        path_of(service.set_policy(&admin(), "default", 4, "version = 5", None)),
        "policy_toml"
    );
    assert_eq!(
        path_of(service.set_policy(
            &admin(),
            "default",
            4,
            "[placement]\nmax_scope_level = \"gpu\"",
            None
        )),
        "policy_toml"
    );
    assert_eq!(
        path_of(service.set_policy(&admin(), "Bad Name!", 4, "", None)),
        "name"
    );
    // Agreeing values are fine.
    service
        .set_policy(
            &admin(),
            "default",
            4,
            "name = \"default\"\nversion = 4",
            None,
        )
        .unwrap();
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rewriting_the_policy_in_force_takes_effect() {
    let h = Harness::start("node-a");
    let service = &h.services.admin;
    let before = service.get_policy(&admin()).unwrap();
    let revision = service
        .set_policy(
            &admin(),
            "default",
            1,
            "tie_shuffle = true\nreservation_min_gpus = 16",
            Some(before.revision),
        )
        .unwrap();
    let after = service.get_policy(&admin()).unwrap();
    assert_eq!(after.revision, revision);
    assert_ne!(after.fingerprint, before.fingerprint);
    let parsed: PolicyConfig = toml::from_str(&after.toml).unwrap();
    assert!(parsed.tie_shuffle);
    assert_eq!(parsed.reservation_min_gpus, 16);
    // The engine loads it again.
    let state = h.state.clone();
    h.drive_until("the engine runs under it", || state.view().policy == parsed)
        .await;
    // The revision read before is stale now.
    assert!(matches!(
        service.set_policy(&admin(), "default", 1, "", Some(before.revision)),
        Err(ApiError::Conflict { .. })
    ));
    h.stop().await;
}

// ---------------------------------------------------------------------
// Metrics, and who may ask
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_metrics_are_the_engines() {
    let h = Harness::start("node-a");
    h.lead().await;
    let text = h.services.admin.metrics(&admin()).unwrap();
    assert!(text.contains("topsched_"), "{text}");
    h.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_an_administrator_may_administer() {
    let h = Harness::start("node-a");
    // The engine's own writes done first: the lease it leads under.
    h.lead().await;
    h.settle().await;
    let service = &h.services.admin;
    let denied = Err::<(), _>(ApiError::PermissionDenied {
        required: Role::Admin,
    });
    let gpu = HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(0)),
        HealthState::Quarantined,
        RiskScore::MAX,
        vec![],
        h.state.now(),
    );
    let revision = h.store.current_revision();
    for who in [viewer(), user(), caller(Role::User, Some(&["acme"]))] {
        assert_eq!(service.bootstrap(&who, request("")).map(|_| ()), denied);
        assert_eq!(
            service
                .push_signal(&who, Signal::Withdraw { workload: wid("x") })
                .map(|_| ()),
            denied
        );
        assert_eq!(service.set_health(&who, gpu.clone()).map(|_| ()), denied);
        assert_eq!(
            service
                .inject_fault(
                    &who,
                    Fault::NodeDown {
                        node: NodeId::new(0)
                    }
                )
                .map(|_| ()),
            denied
        );
        assert_eq!(service.trigger_cycle(&who).map(|_| ()), denied);
        assert_eq!(service.get_policy(&who).map(|_| ()), denied);
        assert_eq!(
            service.set_policy(&who, "default", 9, "", None).map(|_| ()),
            denied
        );
        assert_eq!(service.metrics(&who).map(|_| ()), denied);
    }
    // None of the refusals wrote anything.
    assert_eq!(h.store.current_revision(), revision);
    // A tenant list does not stop an administrator administering.
    service
        .get_policy(&caller(Role::Admin, Some(&["acme"])))
        .unwrap();
    h.stop().await;
}
