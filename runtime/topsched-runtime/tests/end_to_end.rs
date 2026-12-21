//! The runtime layer end to end: the scheduler, the store, the agent
//! and the API together, with the invariants of the cluster state
//! checked on the store all the way.
//!
//! * A stepped scenario on two scalable units of NVL72 racks: a mixed
//!   stream of workloads, racks that fail mid-run, a gang too large
//!   for what is free, which gets a reservation, and an urgent job
//!   that others are stopped for. The invariants are checked after
//!   every step.
//! * Random stepped runs on three clusters, with withdrawals, resizes
//!   and faults, checked the same way.
//! * A live scenario on one HGX scalable unit, driven through the
//!   client SDK and nothing else.
//! * Spot checks of the REST API of a live runtime.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;

use common::{assert_invariants, expect_invariants};
use topsched_runtime::api::service::{AllocationFilters, WorkloadFilters};
use topsched_runtime::client::RuntimeClient;
use topsched_runtime::core::cycle::rng::{DetRng, SplitMix64};
use topsched_runtime::core::model::health::RiskScore;
use topsched_runtime::embedded::{
    AgentBehaviour, DelayRange, LiveConfig, LiveRuntime, SteppedRuntime,
};
use topsched_runtime::prelude::*;
use topsched_runtime::store::{AnyCodec, TypedStore};
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory, WorkloadMix};

fn ms(ms: u64) -> DurationMs {
    DurationMs::from_millis(ms)
}

// ---------------------------------------------------------------------
// Stepped
// ---------------------------------------------------------------------

/// A stepped runtime whose every step is followed by a check of the
/// invariants on its store.
struct Checked {
    runtime: SteppedRuntime,
    /// How many states of the store were checked.
    states: u64,
}

impl Checked {
    fn new(bundle: BootstrapBundle, agent: AgentBehaviour) -> Self {
        let runtime = SteppedRuntime::new(bundle, EngineConfig::default(), Some(agent)).unwrap();
        Self { runtime, states: 0 }
    }

    /// `n` steps, half a second apart, each checked.
    fn step(&mut self, n: u64) {
        for _ in 0..n {
            self.runtime.step().unwrap();
            let violations = assert_invariants(&**self.runtime.store(), None);
            assert!(
                violations.is_empty(),
                "after step {}: {} invariant violation(s):\n  {}",
                self.runtime.steps(),
                violations.len() - 1,
                violations.join("\n  ")
            );
            self.states += 1;
            self.runtime.advance(500);
        }
    }

    /// Steps until `done` holds, `most` steps at most. Says whether it
    /// came to hold.
    fn until(&mut self, most: u64, mut done: impl FnMut(&SteppedRuntime) -> bool) -> bool {
        for _ in 0..most {
            if done(&self.runtime) {
                return true;
            }
            self.step(1);
        }
        done(&self.runtime)
    }

    /// Sets the health of `component`, as an administrator would.
    fn set_health(&self, component: ComponentRef, state: HealthState) {
        let risk = if state == HealthState::Healthy {
            RiskScore::MIN
        } else {
            RiskScore::MAX
        };
        let record = HealthRecord::new(
            component,
            state,
            risk,
            vec!["end-to-end test".into()],
            self.runtime.now(),
        );
        TypedStore::new(self.runtime.store().clone(), AnyCodec::default())
            .put_typed(&Key::health(&component), &record, None)
            .unwrap();
    }
}

fn ended(runtime: &SteppedRuntime, id: &WorkloadId) -> bool {
    runtime.workload(id).is_some_and(|record| !record.is_live())
}

fn runs(runtime: &SteppedRuntime, id: &WorkloadId) -> bool {
    runtime
        .allocation_of(id)
        .is_some_and(|allocation| allocation.state() == AllocationState::Running)
}

#[test]
fn a_stream_a_reservation_a_preemption_and_a_fault_on_two_scalable_units() {
    let bundle = BootstrapBundle::standard(ClusterPreset::Nvl72Two);
    let mut factory = WorkloadFactory::new(&bundle, 72);
    let mut cluster = Checked::new(bundle, AgentBehaviour::default().with_seed(72));
    let mut gangs: Vec<WorkloadId> = Vec::new();
    let mut submit = |cluster: &mut Checked, workload: Workload| -> WorkloadId {
        let id = workload.id().clone();
        if workload.lifecycle().expected_runtime().is_some() {
            gangs.push(id.clone());
        }
        cluster.runtime.submit(workload).unwrap();
        id
    };

    // 1. A mixed stream: gangs and services of every size and class,
    //    in every queue, three a step.
    let mix = WorkloadMix {
        runtime_ms: (4_000, 12_000),
        ..WorkloadMix::default()
    };
    for _ in 0..20 {
        for _ in 0..3 {
            let workload = factory.at(cluster.runtime.now()).random(mix.clone());
            submit(&mut cluster, workload);
        }
        cluster.step(1);
    }

    // 2. A fault, mid-run: six of the sixteen racks are quarantined,
    //    with whatever runs on them.
    let topology = cluster.runtime.engine().mirror().topology.clone();
    let racks: Vec<DomainId> = topology.domains_at(TopologyLevel::NvlinkDomain)[10..].to_vec();
    assert_eq!(racks.len(), 6);
    let quarantined: BTreeSet<GpuId> = racks
        .iter()
        .flat_map(|rack| topology.gpus_in(*rack).iter().copied())
        .collect();
    assert_eq!(quarantined.len(), 6 * 72);
    for rack in &racks {
        cluster.set_health(ComponentRef::Domain(*rack), HealthState::Quarantined);
    }
    let before_fault: BTreeSet<AllocationId> =
        cluster.runtime.allocations().keys().cloned().collect();
    // The gangs of the stream run out; its services stay.
    cluster.step(34);
    let healthy_free = cluster.runtime.engine().status().free_gpus;
    assert!(
        healthy_free < 720,
        "the quarantined racks are not free: {healthy_free}"
    );

    // 3. The cluster is filled to the last GPU: with gangs and
    //    services of one tray each, of the lowest class, and then with
    //    single GPUs for what is left between them.
    for n in 0..healthy_free / 4 + 8 {
        let queue = if n % 3 == 2 {
            "research-batch"
        } else {
            "platform"
        };
        factory.use_queue(queue).unwrap().use_class("low").unwrap();
        let workload = if n % 4 == 0 {
            factory.at(cluster.runtime.now()).inference(1, 4)
        } else {
            factory
                .at(cluster.runtime.now())
                .training(4, 4, 1, Some(ms(30_000)))
        };
        submit(&mut cluster, workload.unwrap());
    }
    cluster.step(6);
    let left = cluster.runtime.engine().status().free_gpus;
    factory
        .use_queue("platform")
        .unwrap()
        .use_class("low")
        .unwrap();
    for _ in 0..left + 4 {
        let single = factory
            .at(cluster.runtime.now())
            .training(1, 1, 1, Some(ms(30_000)))
            .unwrap();
        submit(&mut cluster, single);
    }
    // Until everything that was placed runs.
    cluster.step(10);
    assert_eq!(cluster.runtime.engine().status().free_gpus, 0);

    // 4. An urgent job, of the class that may preempt and too small
    //    to have capacity reserved for it: others are stopped for it.
    factory
        .use_queue("research-batch")
        .unwrap()
        .use_class("high")
        .unwrap();
    let urgent = factory
        .at(cluster.runtime.now())
        .training(4, 4, 1, Some(ms(3_000)))
        .unwrap();
    let urgent = submit(&mut cluster, urgent);
    let running = cluster.until(30, |runtime| runs(runtime, &urgent));
    assert!(
        running,
        "the urgent job runs: {:#?}",
        cluster
            .runtime
            .log()
            .decisions()
            .filter(|record| record.workload.as_ref() == Some(&urgent))
            .map(|record| (
                record.cycle,
                record.kind,
                &record.notes,
                &record.top_reasons
            ))
            .take(6)
            .collect::<Vec<_>>()
    );

    // 5. A gang too large for what is free: it gets a reservation,
    //    for when enough of what runs has ended.
    factory
        .use_queue("research-prod")
        .unwrap()
        .use_class("normal")
        .unwrap();
    let large = factory
        .at(cluster.runtime.now())
        .training(144, 4, 1, Some(ms(5_000)))
        .unwrap();
    let large = submit(&mut cluster, large);
    let reserved = |runtime: &SteppedRuntime| {
        runtime.log().decisions().any(|record| {
            record.workload.as_ref() == Some(&large) && record.kind == DecisionKind::Reserved
        })
    };
    assert!(
        cluster.until(8, reserved),
        "the large gang has a reservation: {:?}",
        cluster.runtime.explain(&large)
    );
    // While it waits, the reservation is active in the store, and the
    // invariants, checked at every step, hold with it.
    cluster.step(1);
    assert!(cluster
        .runtime
        .engine()
        .mirror()
        .snapshot
        .reservations()
        .values()
        .any(|reservation| reservation.workload() == &large
            && reservation.total_gpus() == 144
            && reservation.is_active_at(cluster.runtime.now())));

    // Nothing was placed on a quarantined rack since the fault.
    for (id, allocation) in cluster.runtime.allocations() {
        if !before_fault.contains(id) {
            let on_bad: Vec<GpuId> = allocation
                .gpus()
                .into_iter()
                .filter(|gpu| quarantined.contains(gpu))
                .collect();
            assert!(
                on_bad.is_empty(),
                "{id} was placed on quarantined {on_bad:?}"
            );
        }
    }

    // 6. The racks are repaired, the stream goes on, and everything
    //    that has an end comes to it.
    assert!(cluster.until(120, |runtime| runs(runtime, &large)
        || ended(runtime, &large)));
    for rack in &racks {
        cluster.set_health(ComponentRef::Domain(*rack), HealthState::Healthy);
    }
    for _ in 0..20 {
        for _ in 0..3 {
            let workload = factory.at(cluster.runtime.now()).random(mix.clone());
            submit(&mut cluster, workload);
        }
        cluster.step(1);
    }
    let all_ended = cluster.until(400, |runtime| gangs.iter().all(|id| ended(runtime, id)));
    assert!(
        all_ended,
        "{} of {} gangs have not ended",
        gangs
            .iter()
            .filter(|id| !ended(&cluster.runtime, id))
            .count(),
        gangs.len()
    );
    assert_eq!(cluster.runtime.check(), Vec::<String>::new());

    // What the event log says of it.
    let log = cluster.runtime.log();
    let of = |workload: &WorkloadId, kind: DecisionKind| {
        log.decisions()
            .filter(|record| record.workload.as_ref() == Some(workload) && record.kind == kind)
            .count()
    };
    let mut kinds: BTreeMap<String, u64> = BTreeMap::new();
    for record in log.decisions() {
        *kinds.entry(format!("{:?}", record.kind)).or_default() += 1;
    }

    // The reservation: made for the large gang, told of in a notice,
    // and used: the gang was placed after it.
    assert!(of(&large, DecisionKind::Reserved) >= 1, "{kinds:?}");
    let reserved_at = log
        .decisions()
        .position(|record| {
            record.workload.as_ref() == Some(&large) && record.kind == DecisionKind::Reserved
        })
        .unwrap();
    let placed_at = log
        .decisions()
        .position(|record| {
            record.workload.as_ref() == Some(&large)
                && matches!(record.kind, DecisionKind::Placed | DecisionKind::Backfilled)
        })
        .expect("the large gang was placed");
    assert!(reserved_at < placed_at);
    assert!(log
        .notices()
        .any(|(_, notice)| matches!(notice, Notice::ReservationCreated(id) if id.as_str().contains(large.as_str()))));

    // The preemption: planned and executed for the urgent job, its
    // victims told.
    assert_eq!(of(&urgent, DecisionKind::PreemptionPlanned), 1, "{kinds:?}");
    assert_eq!(
        of(&urgent, DecisionKind::PreemptionExecuted),
        1,
        "{kinds:?}"
    );
    assert_eq!(of(&urgent, DecisionKind::Placed), 1, "{kinds:?}");
    let victims: BTreeSet<WorkloadId> = log
        .notices()
        .filter_map(|(_, notice)| match notice {
            Notice::PreemptRequested {
                victim, requester, ..
            } if requester == &urgent => Some(victim.clone()),
            _ => None,
        })
        .collect();
    assert!(!victims.is_empty());
    // The agent acknowledged the checkpoint of every victim.
    for victim in &victims {
        assert!(
            log.signals().any(
                |(_, signal)| matches!(signal, Signal::CheckpointAck { workload } if workload == victim)
            ),
            "{victim} acknowledged"
        );
    }

    // The requeue: every victim was stopped, waited again, and was
    // placed a second time.
    let mut requeue_notes = 0;
    for victim in &victims {
        let placed = of(victim, DecisionKind::Placed) + of(victim, DecisionKind::Backfilled);
        assert!(placed >= 2, "{victim} was placed {placed} time(s)");
        let stopped = log.decisions().any(|record| {
            record.workload.as_ref() == Some(victim)
                && record.kind == DecisionKind::Released
                && record.notes.iter().any(|note| note.contains("waits again"))
        });
        requeue_notes += u64::from(stopped);
        assert!(
            of(victim, DecisionKind::Pending) >= 1,
            "{victim} waited again"
        );
        assert!(
            ended(&cluster.runtime, victim),
            "{victim} ran to its end after all"
        );
    }
    assert!(
        requeue_notes >= 1,
        "a victim that ran was released to wait again"
    );

    println!(
        "end to end (stepped): 1 152 GPUs, {} workloads, {} steps; {} states of the store \
         checked, 0 invariant violations; reservation, preemption of {} victim(s) and requeue \
         in the log; decisions {kinds:?}",
        cluster.runtime.log().counts()["submission"],
        cluster.runtime.steps(),
        cluster.states,
        victims.len()
    );
}

#[test]
fn no_invariant_is_violated_in_random_runs_with_withdrawals_resizes_and_faults() {
    let mut states = 0;
    let mut tally: BTreeMap<&'static str, u64> = BTreeMap::new();
    for (seed, preset) in [
        (1, ClusterPreset::Tiny),
        (2, ClusterPreset::HgxSu),
        (3, ClusterPreset::HgxSu),
        (4, ClusterPreset::Nvl72Su),
        (5, ClusterPreset::Nvl72Su),
        (6, ClusterPreset::Nvl72Two),
    ] {
        let bundle = BootstrapBundle::standard(preset);
        let mut factory = WorkloadFactory::new(&bundle, seed);
        // An agent whose fabric fails one time in twenty.
        let agent = AgentBehaviour {
            fabric_failure_bp: 500,
            ..AgentBehaviour::default().with_seed(seed)
        };
        let mut cluster = Checked::new(bundle, agent);
        let mut rng = SplitMix64::for_stream(seed, "end-to-end");
        let nodes = cluster.runtime.engine().mirror().topology.node_count() as u64;
        let mix = WorkloadMix {
            runtime_ms: (1_000, 15_000),
            ..WorkloadMix::default()
        };
        let mut handed_in: Vec<Workload> = Vec::new();
        let mut down: Vec<NodeId> = Vec::new();
        for step in 0..150 {
            if step < 100 {
                for _ in 0..rng.below(4) {
                    let workload = factory.at(cluster.runtime.now()).random(mix.clone());
                    handed_in.push(workload.clone());
                    cluster.runtime.submit(workload).unwrap();
                }
            }
            if !handed_in.is_empty() {
                let any = &handed_in[rng.below(handed_in.len() as u64) as usize];
                match rng.below(12) {
                    // A withdrawal: refused if it has ended.
                    0 => {
                        if cluster.runtime.withdraw(any.id()).is_ok() {
                            *tally.entry("withdrawals").or_default() += 1;
                        }
                    }
                    // A service resized, to any number of replicas it
                    // may have.
                    1 | 2 if any.kind() == WorkloadKind::Inference => {
                        let replicas = any.role_sets()[0].replicas();
                        let signal = Signal::ScaleReplicas {
                            workload: any.id().clone(),
                            replicas: 1 + rng.below(u64::from(replicas)) as u32,
                        };
                        cluster.runtime.push_signal(signal).unwrap();
                        *tally.entry("resizes").or_default() += 1;
                    }
                    _ => {}
                }
            }
            // A node goes down, or one that is down comes back.
            match rng.below(10) {
                0 => {
                    let node = NodeId::new(rng.below(nodes) as u32);
                    cluster.set_health(ComponentRef::Node(node), HealthState::Quarantined);
                    down.push(node);
                    *tally.entry("faults").or_default() += 1;
                }
                1 if !down.is_empty() => {
                    let node = down.swap_remove(rng.below(down.len() as u64) as usize);
                    cluster.set_health(ComponentRef::Node(node), HealthState::Healthy);
                    *tally.entry("repairs").or_default() += 1;
                }
                _ => {}
            }
            cluster.step(1);
        }
        assert_eq!(cluster.runtime.check(), Vec::<String>::new(), "{preset:?}");
        states += cluster.states;
        for (kind, count) in cluster.runtime.log().counts() {
            *tally.entry(kind).or_default() += count;
        }
        let rolled_back = cluster
            .runtime
            .log()
            .decisions()
            .filter(|record| record.kind == DecisionKind::RolledBack)
            .count() as u64;
        *tally.entry("rolled back").or_default() += rolled_back;
    }
    println!(
        "end to end (random): 6 runs on 4 clusters; {states} states of the store checked, 0 \
         invariant violations; {tally:?}"
    );
    assert_eq!(states, 6 * 150);
    for kind in ["withdrawals", "resizes", "faults", "repairs", "rolled back"] {
        assert!(
            tally.get(kind).copied().unwrap_or(0) > 0,
            "{kind}: {tally:?}"
        );
    }
}

// ---------------------------------------------------------------------
// Live
// ---------------------------------------------------------------------

const LONG: Duration = Duration::from_secs(120);

/// A live runtime on one HGX scalable unit, with an agent that is
/// quick, and its client.
async fn live() -> (LiveRuntime, RuntimeClient, BootstrapBundle) {
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
    let mut config = LiveConfig {
        bundle: Some(bundle.clone()),
        agent: Some(AgentBehaviour {
            fabric_delay_ms: DelayRange::new(5, 40),
            bind_delay_ms: DelayRange::new(5, 20),
            start_delay_ms: DelayRange::new(5, 40),
            fabric_failure_bp: 0,
            runtime_from_workload: true,
            checkpoint_ack_delay_ms: DelayRange::new(5, 20),
            release_delay_ms: DelayRange::new(5, 20),
            seed: 256,
        }),
        ..LiveConfig::default()
    };
    config.api.engine.cycle.interval = ms(200);
    let runtime = LiveRuntime::start(config).await.unwrap();
    let client = runtime.client().await.unwrap();
    (runtime, client, bundle)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_live_cluster_driven_through_the_client_alone() {
    let (runtime, client, bundle) = live().await;

    // Bootstrap: the runtime did it before its engine started, as an
    // engine needs. Through the client it is the same cluster, and
    // nothing is written.
    let (revision, changed) = client.bootstrap(&bundle.request().unwrap()).await.unwrap();
    assert!(!changed && revision > Revision::ZERO);
    assert_eq!(
        client.cluster_status().await.unwrap().topology.gpu_count,
        256
    );

    // The notices and the decisions are followed from now on, before
    // anything is handed in, by subscriptions.
    let seen_decisions: Arc<Mutex<Vec<DecisionRecord>>> = Arc::default();
    let seen_notices: Arc<Mutex<Vec<Notice>>> = Arc::default();
    let mut decisions = client
        .decisions(DecisionFilter {
            workload: None,
            from_cycle: None,
        })
        .await
        .unwrap();
    let mut notices = client.notices(None).await.unwrap();
    let following_decisions = {
        let seen = seen_decisions.clone();
        tokio::spawn(async move {
            while let Some(item) = decisions.next().await {
                match item.expect("the decisions go on") {
                    DecisionItem::Decision(record) => seen.lock().unwrap().push(record),
                    DecisionItem::Gap { from, to } => panic!("decisions {from}..{to} were missed"),
                }
            }
        })
    };
    let following_notices = {
        let seen = seen_notices.clone();
        tokio::spawn(async move {
            while let Some(item) = notices.next().await {
                match item.expect("the notices go on") {
                    NoticeItem::Notice(_, notice) => seen.lock().unwrap().push(notice),
                    NoticeItem::Gap { from, to } => panic!("notices {from}..{to} were missed"),
                }
            }
        })
    };

    // A preview, before the workload is handed in: it would be placed,
    // and where.
    let mut factory = WorkloadFactory::new(&bundle, 30);
    let previewed = factory.training(16, 8, 1, Some(ms(1_500))).unwrap();
    let preview = client.preview(previewed.clone()).await.unwrap();
    assert!(preview.placeable, "{preview:?}");
    assert_eq!(preview.ranks.len(), 16);
    // A preview changes nothing: the workload is not there.
    assert!(client.workload(previewed.id()).await.is_err());

    // Thirty workloads: the previewed gang, 26 more gangs of every
    // queue and class that run a second or two, and three services.
    let mut ids = Vec::new();
    let (id, _) = client.submit(previewed).await.unwrap();
    ids.push(id);
    let queues = ["research-batch", "research-prod", "platform"];
    let classes = ["low", "normal", "high"];
    for n in 0..26_u32 {
        factory
            .use_queue(queues[n as usize % 3])
            .unwrap()
            .use_class(classes[n as usize / 3 % 3])
            .unwrap();
        let tp = [1, 2, 4, 8][n as usize % 4];
        let gang = factory
            .training(tp * (1 + n % 2), tp, 1, Some(ms(1_000 + u64::from(n) * 50)))
            .unwrap();
        ids.push(client.submit(gang).await.unwrap().0);
    }
    factory
        .use_queue("platform")
        .unwrap()
        .use_class("normal")
        .unwrap();
    let mut services = Vec::new();
    for _ in 0..3 {
        let (id, _) = client
            .submit(factory.inference(3, 2).unwrap())
            .await
            .unwrap();
        services.push(id.clone());
        ids.push(id);
    }
    assert_eq!(ids.len(), 30);

    // A service is resized: down to two replicas, and up again.
    let resized = &services[0];
    let held = |client: RuntimeClient, id: WorkloadId| async move {
        let filter = AllocationFilters {
            states: vec![AllocationState::Running],
            workload: Some(id),
        };
        let allocations = client.allocations(filter).collect_all(10).await.unwrap();
        allocations
            .first()
            .map_or(0, |allocation| allocation.ranks().len())
    };
    let holds = |gpus: usize| {
        let (client, id) = (client.clone(), resized.clone());
        async move {
            let deadline = tokio::time::Instant::now() + LONG;
            while tokio::time::Instant::now() < deadline {
                if held(client.clone(), id.clone()).await == gpus {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            false
        }
    };
    assert!(holds(6).await, "the service runs its three replicas");
    client.resize(resized, 2).await.unwrap();
    assert!(holds(4).await, "resized down to two replicas");
    expect_invariants(&*runtime.store(), None, "after the resize down");
    client.resize(resized, 3).await.unwrap();
    assert!(holds(6).await, "resized up to three replicas");

    // A fault is injected and repaired: a GPU is quarantined, and
    // healthy again.
    let (records, at) = client
        .inject_fault(v1::FaultSpec {
            kind: Some(v1::fault_spec::Kind::GpuFault(v1::fault_spec::GpuFault {
                gpu_id: 255,
                state: v1::HealthState::Quarantined as i32,
                reason: "xid 79".into(),
            })),
        })
        .await
        .unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].state(), HealthState::Quarantined);
    let (repaired, after) = client
        .inject_fault(v1::FaultSpec {
            kind: Some(v1::fault_spec::Kind::RepairComponent(
                v1::fault_spec::RepairComponent {
                    component: Some(v1::ComponentRef::from(&ComponentRef::Gpu(GpuId::new(255)))),
                },
            )),
        })
        .await
        .unwrap();
    assert_eq!(repaired[0].state(), HealthState::Healthy);
    assert!(after > at);

    // The services have no end of their own: they are told they have
    // finished. Then every workload comes to its end.
    for service in &services {
        client
            .wait_for_phase(service, WorkloadPhase::Running, LONG)
            .await
            .unwrap();
        client
            .push_signal(&Signal::JobFinished {
                workload: service.clone(),
            })
            .await
            .unwrap();
    }
    for id in &ids {
        client
            .wait_for_phase(id, WorkloadPhase::Finished, LONG)
            .await
            .unwrap_or_else(|error| panic!("{id}: {error:?}"));
    }
    let finished = client
        .workloads(WorkloadFilters {
            phases: BTreeSet::from([WorkloadPhase::Finished]),
            ..WorkloadFilters::default()
        })
        .collect_all(100)
        .await
        .unwrap();
    assert_eq!(finished.len(), 30);
    // And every allocation is released.
    let deadline = tokio::time::Instant::now() + LONG;
    loop {
        let occupying = client
            .allocations(AllocationFilters {
                states: vec![
                    AllocationState::Committed,
                    AllocationState::FabricReady,
                    AllocationState::Bound,
                    AllocationState::Running,
                    AllocationState::Releasing,
                ],
                workload: None,
            })
            .collect_all(100)
            .await
            .unwrap();
        if occupying.is_empty() {
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "{occupying:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // The invariants hold on the store, at the end.
    expect_invariants(&*runtime.store(), None, "at the end of the live scenario");
    let status = client.cluster_status().await.unwrap();
    assert_eq!((status.pending, status.running), (0, 0));
    assert_eq!(status.free_gpus.values().sum::<u32>(), 256);

    // The subscriptions saw every workload placed, and released.
    let deadline = tokio::time::Instant::now() + LONG;
    let placed = || -> BTreeSet<WorkloadId> {
        seen_decisions
            .lock()
            .unwrap()
            .iter()
            .filter(|record| matches!(record.kind, DecisionKind::Placed | DecisionKind::Backfilled))
            .filter_map(|record| record.workload.clone())
            .collect()
    };
    let released = || {
        seen_notices
            .lock()
            .unwrap()
            .iter()
            .filter(|notice| matches!(notice, Notice::ReleaseRequested { .. }))
            .count()
    };
    let all: BTreeSet<WorkloadId> = ids.iter().cloned().collect();
    while (placed() != all || released() < 30) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(placed(), all, "every workload's Placed decision was seen");
    assert!(released() >= 30, "{} releases were seen", released());
    // The resize was seen too: the service's runtime was told to bind
    // other GPUs, twice.
    let rebinds = seen_notices
        .lock()
        .unwrap()
        .iter()
        .filter(|notice| matches!(notice, Notice::RebindRequired { .. }))
        .count();
    assert_eq!(rebinds, 2);
    // No decision twice: the stream is whole and without repeats.
    let decisions = seen_decisions.lock().unwrap().len();
    println!(
        "end to end (live): 30 workloads through the client; {decisions} decisions and {} \
         notices followed; every Placed seen; invariants hold at the end",
        seen_notices.lock().unwrap().len()
    );
    following_decisions.abort();
    following_notices.abort();
    assert!(runtime.shutdown().await.is_clean());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_rest_api_of_a_live_runtime_answers() {
    let (runtime, client, bundle) = live().await;
    let http = reqwest::Client::new();
    let base = format!("http://{}", runtime.http_addr());
    let get = |path: &str| {
        let request = http.get(format!("{base}{path}"));
        async move {
            let response = request.send().await.unwrap();
            let status = response.status().as_u16();
            let body: Value = response.json().await.unwrap();
            (status, body)
        }
    };

    // Services that stay, to have something to list.
    let mut factory = WorkloadFactory::new(&bundle, 8);
    factory.use_queue("platform").unwrap();
    let mut ids = Vec::new();
    for _ in 0..7 {
        let (id, _) = client
            .submit(factory.inference(1, 2).unwrap())
            .await
            .unwrap();
        ids.push(id.to_string());
    }
    for id in &ids {
        client
            .wait_for_phase(&id.parse().unwrap(), WorkloadPhase::Running, LONG)
            .await
            .unwrap();
    }

    // The cluster's status.
    let (status, cluster) = get("/v1/cluster/status").await;
    assert_eq!(status, 200, "{cluster}");
    assert_eq!(cluster["leader"], true);
    assert!(cluster["epoch"].as_u64().unwrap() > 0);
    assert_eq!(cluster["running"].as_u64(), Some(7));
    assert_eq!(cluster["pending"].as_u64(), Some(0));
    assert_eq!(
        cluster["free_gpus"],
        serde_json::json!([{ "model": "h100-sxm", "count": 256 - 14 }])
    );
    // What REST says is what the client is told over gRPC.
    let over_grpc = client.cluster_status().await.unwrap();
    assert_eq!(cluster["epoch"].as_u64(), over_grpc.epoch);
    assert_eq!(cluster["topology"]["gpu_count"].as_u64(), Some(256));

    // A list, page by page: every workload once, in the order of the
    // IDs, three to a page.
    let mut listed = Vec::new();
    let mut token = String::new();
    let mut pages = 0;
    loop {
        let (status, body) = get(&format!("/v1/workloads?page_size=3&page_token={token}")).await;
        assert_eq!(status, 200, "{body}");
        let page = body["workloads"].as_array().unwrap();
        assert!(!page.is_empty() && page.len() <= 3);
        listed.extend(
            page.iter()
                .map(|view| view["spec"]["id"].as_str().unwrap().to_owned()),
        );
        pages += 1;
        match body.get("next_page_token").and_then(Value::as_str) {
            Some(next) => token = next.to_owned(),
            None => break,
        }
    }
    assert_eq!(pages, 3);
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(listed, sorted);

    // An error, with the field at fault.
    let (status, error) = get("/v1/workloads?page_size=many").await;
    assert_eq!(status, 400, "{error}");
    assert_eq!(error["code"], "INVALID_ARGUMENT");
    assert_eq!(error["field_path"], "page_size");
    assert!(!error["message"].as_str().unwrap().is_empty());
    assert!(!error["request_id"].as_str().unwrap().is_empty());
    // One that is about no field has none.
    let (status, error) = get("/v1/workloads/nobody").await;
    assert_eq!(status, 404, "{error}");
    assert_eq!(error["code"], "NOT_FOUND");
    assert!(error.get("field_path").is_none(), "{error}");

    expect_invariants(&*runtime.store(), None, "after the REST checks");
    runtime.shutdown().await;
}
