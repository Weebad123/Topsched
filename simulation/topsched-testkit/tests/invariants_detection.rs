//! Detection power: every deliberate corruption is caught by the
//! invariant it is aimed at.
//!
//! A scheduler is run until it holds a state worth corrupting: gangs
//! and a service that run, gangs that wait. That state, its store and
//! hand-written event logs are first shown to be clean, and then
//! corrupted, one fault at a time; after each, the standard set of the
//! subject must report the invariant the fault is aimed at, with the
//! severity it is expected to have. A fault may trip other invariants
//! as well — a GPU moved to another node is in the wrong place *and*
//! at odds with the index — and that is not held against it.
//!
//! The last test is not a corruption but a finding: the scheduler
//! itself does not keep an exclusive workload alone. It is ignored,
//! and fails for as long as the finding stands.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use topsched_testkit::invariants::determinism::{check_deterministic, check_thread_independent};
use topsched_testkit::invariants::quota::ReservationsSane;
use topsched_testkit::invariants::{
    report, InvariantSet, Severity, StateSubject, StoreSubject, TraceSubject, Violation,
};
use topsched_testkit::topsched_core::admission::preemption::{
    PreemptionCause, PreemptionPlan, Victim,
};
use topsched_testkit::topsched_core::admission::QueueRegistry;
use topsched_testkit::topsched_core::cycle::{
    CarryState, DecisionKind, DecisionRecord, InFlightPreemption, PolicyConfig,
};
use topsched_testkit::topsched_core::index::capacity::Occupancy;
use topsched_testkit::topsched_core::index::ClusterSnapshot;
use topsched_testkit::topsched_core::model::allocation::{
    Allocation, AllocationState, BandwidthReservation, PartitionClaim, RankAssignment,
};
use topsched_testkit::topsched_core::model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, SparePolicy,
};
use topsched_testkit::topsched_core::model::gpu::GpuModel;
use topsched_testkit::topsched_core::model::health::{
    ComponentRef, HealthRecord, HealthState, RiskScore,
};
use topsched_testkit::topsched_core::model::ids::{
    AllocationId, DomainId, DurationMs, GpuId, LinkId, PlaneId, ReservationId, Revision, Timestamp,
    WorkloadId,
};
use topsched_testkit::topsched_core::model::reasons::{Reason, ReasonCode};
use topsched_testkit::topsched_core::model::reservation::{
    DomainClaim, Reservation, ReservationState,
};
use topsched_testkit::topsched_core::model::tenancy::{Queue, Quota};
use topsched_testkit::topsched_core::model::topology::TopologyLevel;
use topsched_testkit::topsched_core::model::workload::Workload;
use topsched_testkit::topsched_core::topology::Topology;
use topsched_testkit::topsched_runtime::embedded::{
    AgentBehaviour, Event, EventLog, SteppedRuntime,
};
use topsched_testkit::topsched_runtime::engine::leader::{leader_key, LeaderRecord};
use topsched_testkit::topsched_runtime::engine::{
    EngineConfig, Mirror, WorkloadRecord, WorkloadStatus,
};
use topsched_testkit::topsched_runtime::store::{
    AnyCodec, Key, KvStore, MemoryStore, Op, TxnRequest, TypedStore,
};
use topsched_testkit::topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, WorkloadFactory,
};

// ---------------------------------------------------------------------
// The cases
// ---------------------------------------------------------------------

/// One corruption: what was done, the invariant that must report it,
/// with what severity, and what was reported.
struct Case {
    name: &'static str,
    target: &'static str,
    severity: Severity,
    found: Vec<Violation>,
}

impl Case {
    fn caught(&self) -> bool {
        self.found
            .iter()
            .any(|found| found.invariant == self.target && found.severity == self.severity)
    }
}

#[derive(Default)]
struct Cases(Vec<Case>);

impl Cases {
    fn add(&mut self, name: &'static str, target: &'static str, found: Vec<Violation>) {
        self.add_as(name, target, Severity::Safety, found);
    }

    fn add_as(
        &mut self,
        name: &'static str,
        target: &'static str,
        severity: Severity,
        found: Vec<Violation>,
    ) {
        self.0.push(Case {
            name,
            target,
            severity,
            found,
        });
    }

    /// Prints the table and fails unless every case was caught.
    fn settle(&self, what: &str) {
        let mut missed = Vec::new();
        for case in &self.0 {
            let others: BTreeSet<&str> = case
                .found
                .iter()
                .map(|found| found.invariant)
                .filter(|invariant| *invariant != case.target)
                .collect();
            println!(
                "detection: {:<8} {:<44} -> {:<30} {:<8} {}{}",
                what,
                case.name,
                case.target,
                case.severity,
                if case.caught() { "caught" } else { "MISSED" },
                if others.is_empty() {
                    String::new()
                } else {
                    format!(
                        " (also: {})",
                        others.into_iter().collect::<Vec<_>>().join(", ")
                    )
                }
            );
            if !case.caught() {
                missed.push(format!(
                    "{} was not caught by {} as {}; reported: {}",
                    case.name,
                    case.target,
                    case.severity,
                    report(&case.found)
                ));
            }
        }
        assert!(missed.is_empty(), "{}", missed.join("\n"));
    }

    fn targets(&self) -> BTreeSet<&'static str> {
        self.0.iter().map(|case| case.target).collect()
    }
}

// ---------------------------------------------------------------------
// The state to corrupt
// ---------------------------------------------------------------------

/// A scheduler on one scalable unit of HGX nodes — 256 GPUs, eight to
/// a node — with four workloads that run and two that wait.
struct Base {
    runtime: SteppedRuntime,
    bundle: BootstrapBundle,
    /// A gang of 16: four workers of four GPUs, tensor parallel.
    gang: WorkloadId,
    /// A gang of eight, one tensor-parallel group.
    wide: WorkloadId,
    /// A service of two replicas of four GPUs.
    service: WorkloadId,
    /// A gang of two.
    small: WorkloadId,
    /// Two gangs too large to start beside the rest.
    waiting: [WorkloadId; 2],
}

impl Base {
    fn new() -> Self {
        let bundle = BootstrapBundle::standard(ClusterPreset::HgxSu);
        let mut factory = WorkloadFactory::new(&bundle, 7);
        let mut runtime = SteppedRuntime::new(
            bundle.clone(),
            EngineConfig::default(),
            Some(AgentBehaviour::instant()),
        )
        .unwrap();
        // Nothing starts at time zero: what degrades "before" a start
        // needs a before.
        runtime.advance(5_000);
        factory.at(runtime.now());
        let running = [
            factory.training(16, 4, 1, None).unwrap(),
            factory.training(8, 8, 1, None).unwrap(),
            factory.inference(2, 4).unwrap(),
            factory.training(2, 1, 1, None).unwrap(),
        ];
        let ids: Vec<WorkloadId> = running
            .iter()
            .map(|workload| workload.id().clone())
            .collect();
        for workload in running {
            runtime.submit(workload).unwrap();
        }
        for _ in 0..6 {
            runtime.step().unwrap();
            runtime.advance(500);
        }
        factory.at(runtime.now());
        let waiting = [
            factory.training(240, 8, 1, None).unwrap(),
            factory.training(232, 8, 1, None).unwrap(),
        ];
        let waiting_ids = [waiting[0].id().clone(), waiting[1].id().clone()];
        for workload in waiting {
            runtime.submit(workload).unwrap();
        }
        for _ in 0..4 {
            runtime.step().unwrap();
            runtime.advance(500);
        }
        let base = Self {
            runtime,
            bundle,
            gang: ids[0].clone(),
            wide: ids[1].clone(),
            service: ids[2].clone(),
            small: ids[3].clone(),
            waiting: waiting_ids,
        };
        for id in &ids {
            assert_eq!(
                base.allocation(id).state(),
                AllocationState::Running,
                "workload {id} runs"
            );
        }
        let queues = &base.mirror().queues;
        for id in &base.waiting {
            assert!(queues.pending().contains_key(id), "workload {id} waits");
        }
        base
    }

    fn mirror(&self) -> &Mirror {
        self.runtime.engine().mirror()
    }

    fn topology(&self) -> &Topology {
        &self.mirror().topology
    }

    fn allocation(&self, workload: &WorkloadId) -> &Allocation {
        self.runtime
            .allocation_of(workload)
            .unwrap_or_else(|| panic!("workload {workload} has an allocation"))
    }

    fn allocations(&self) -> BTreeMap<AllocationId, Allocation> {
        (**self.mirror().snapshot.allocations()).clone()
    }

    /// The GPUs nothing holds, in ID order.
    fn free(&self) -> Vec<GpuId> {
        let snapshot = &self.mirror().snapshot;
        self.topology()
            .gpus()
            .map(|gpu| gpu.id)
            .filter(|gpu| matches!(snapshot.occupancy(*gpu), Occupancy::Free))
            .collect()
    }

    /// A free GPU outside the NVLink domain of `gpu`.
    fn free_elsewhere(&self, gpu: GpuId) -> GpuId {
        let topology = self.topology();
        let domain = topology.gpu(gpu).unwrap().nvlink_domain;
        self.free()
            .into_iter()
            .find(|free| topology.gpu(*free).unwrap().nvlink_domain != domain)
            .expect("a free GPU in another NVLink domain")
    }

    /// The mirror's snapshot, with more health records and
    /// reservations.
    fn snapshot_with(
        &self,
        records: Vec<HealthRecord>,
        reservations: Vec<Reservation>,
    ) -> ClusterSnapshot {
        let snapshot = &self.mirror().snapshot;
        ClusterSnapshot::from_parts(
            snapshot.topology().clone(),
            snapshot.config().clone(),
            snapshot.revision(),
            snapshot.health().records().cloned().chain(records),
            snapshot.allocations().values().cloned(),
            snapshot
                .reservations()
                .values()
                .cloned()
                .chain(reservations),
        )
        .unwrap()
    }
}

/// What an allocation is made of, to be changed and put together
/// again.
struct Parts {
    id: AllocationId,
    workload: WorkloadId,
    ranks: Vec<RankAssignment>,
    partitions: Vec<PartitionClaim>,
    bandwidth: Vec<BandwidthReservation>,
    spares: Vec<GpuId>,
}

/// `allocation`, changed by `change`. Its partitions are dropped
/// first: they name the GPUs of the ranks as they were.
fn changed(allocation: &Allocation, change: impl FnOnce(&mut Parts)) -> Allocation {
    let mut parts = Parts {
        id: allocation.id().clone(),
        workload: allocation.workload().clone(),
        ranks: allocation.ranks().to_vec(),
        partitions: Vec::new(),
        bandwidth: allocation.bandwidth().to_vec(),
        spares: allocation.spares().to_vec(),
    };
    change(&mut parts);
    Allocation::new(
        parts.id,
        parts.workload,
        allocation.attempt(),
        allocation.epoch(),
        parts.ranks,
        parts.partitions,
        allocation.isolation(),
        parts.bandwidth,
        parts.spares,
        allocation.state(),
    )
    .unwrap()
}

/// What a workload asks of where it runs, to be changed.
struct Asks {
    gpu: GpuSelector,
    require: Vec<DomainSelector>,
    forbid: Vec<DomainSelector>,
    plane: Option<PlaneId>,
    isolation: IsolationLevel,
    min_firmware: Option<String>,
    spares: SparePolicy,
}

/// `workload`, asking for what `change` makes of what it asked for.
fn asking(workload: &Workload, change: impl FnOnce(&mut Asks)) -> Workload {
    let had = workload.constraints();
    let mut asks = Asks {
        gpu: had.gpu().clone(),
        require: had.require_domains().to_vec(),
        forbid: had.forbid_domains().to_vec(),
        plane: had.plane(),
        isolation: had.isolation(),
        min_firmware: had.min_firmware().map(str::to_owned),
        spares: workload.spares(),
    };
    change(&mut asks);
    let constraints = Constraints::new(
        asks.gpu,
        had.slice().clone(),
        asks.require,
        asks.forbid,
        asks.plane,
        asks.isolation,
        had.spread_across(),
        asks.min_firmware,
    );
    Workload::new(
        workload.id().clone(),
        workload.tenant().clone(),
        workload.project().clone(),
        workload.queue().clone(),
        workload.priority_class().clone(),
        workload.kind(),
        workload.role_sets().to_vec(),
        constraints,
        workload.preferences().clone(),
        asks.spares,
        *workload.lifecycle(),
        workload.submitted_at(),
    )
    .unwrap()
}

/// `queue`, with another quota of `model`.
fn requota(queue: &Queue, model: &GpuModel, guaranteed: u32, limit: u32) -> Queue {
    let quota = Quota::new(
        BTreeMap::from([(model.clone(), guaranteed)]),
        BTreeMap::from([(model.clone(), limit)]),
    )
    .unwrap();
    Queue::new(
        queue.id().clone(),
        queue.tenant().clone(),
        queue.project().clone(),
        queue.fair_share_weight(),
        quota,
        queue.allowed_priority_classes().to_vec(),
        queue.cohort().map(str::to_owned),
    )
    .unwrap()
}

fn allocation_id(id: &str) -> AllocationId {
    AllocationId::new(id).unwrap()
}

fn workload_id(id: &str) -> WorkloadId {
    WorkloadId::new(id).unwrap()
}

fn check_state(subject: &StateSubject<'_>) -> Vec<Violation> {
    InvariantSet::<StateSubject<'_>>::standard().check(subject)
}

// ---------------------------------------------------------------------
// States
// ---------------------------------------------------------------------

#[test]
fn every_corruption_of_a_state_is_caught_by_its_invariant() {
    let base = Base::new();
    let mirror = base.mirror();
    let topology = base.topology();
    let clean = check_state(&StateSubject::of_mirror(mirror));
    assert!(clean.is_empty(), "the state is clean: {}", report(&clean));

    let mut cases = Cases::default();
    let (gang, wide, service, small) = (
        base.allocation(&base.gang).clone(),
        base.allocation(&base.wide).clone(),
        base.allocation(&base.service).clone(),
        base.allocation(&base.small).clone(),
    );
    let free = base.free();
    assert!(free.len() > 16);

    // The state with other allocations than the snapshot's.
    let with_allocations = |change: &dyn Fn(&mut BTreeMap<AllocationId, Allocation>)| {
        let mut allocations = base.allocations();
        change(&mut allocations);
        check_state(&StateSubject::of_mirror(mirror).with_allocations(&allocations))
    };
    let replace = |allocation: Allocation| {
        with_allocations(&|allocations| {
            allocations.insert(allocation.id().clone(), allocation.clone());
        })
    };
    // The state with one workload asking for something else.
    let with_asks = |workload: &WorkloadId, change: &dyn Fn(&mut Asks)| {
        let mut workloads = mirror.workloads.clone();
        let asked = asking(&workloads[workload], change);
        workloads.insert(workload.clone(), asked);
        let mut subject = StateSubject::of_mirror(mirror);
        subject.workloads = &workloads;
        check_state(&subject)
    };

    // --- allocation.rs ------------------------------------------------
    let taken = gang.ranks()[0].gpu;
    cases.add(
        "two allocations hold one GPU as a rank",
        "no_double_occupancy",
        replace(changed(&small, |parts| parts.ranks[0].gpu = taken)),
    );
    cases.add(
        "a spare of one is a rank of another",
        "no_double_occupancy",
        replace(changed(&small, |parts| parts.spares.push(taken))),
    );
    cases.add(
        "an allocation the index knows nothing of",
        "occupancy_matches_allocations",
        with_allocations(&|allocations| {
            let stray = changed(&small, |parts| {
                parts.id = allocation_id("stray-c1");
                parts.workload = workload_id("stray");
                parts.ranks[0].gpu = free[0];
                parts.ranks[1].gpu = free[1];
            });
            allocations.insert(stray.id().clone(), stray);
        }),
    );
    cases.add(
        "the index holds GPUs for an allocation that is gone",
        "occupancy_matches_allocations",
        with_allocations(&|allocations| {
            allocations.remove(small.id());
        }),
    );
    cases.add(
        "a rank the index has as a spare",
        "occupancy_matches_allocations",
        replace(changed(&small, |parts| {
            let rank = parts.ranks.pop().unwrap();
            parts.spares.push(rank.gpu);
        })),
    );
    cases.add(
        "a rank on a GPU the cluster does not have",
        "allocation_well_formed",
        replace(changed(&small, |parts| {
            parts.ranks[1].gpu = GpuId::new(999_999)
        })),
    );
    cases.add(
        "a spare the cluster does not have",
        "allocation_well_formed",
        replace(changed(&small, |parts| {
            parts.spares.push(GpuId::new(888_888))
        })),
    );
    cases.add(
        "a partition under another NVLink domain",
        "allocation_well_formed",
        replace(changed(&wide, |parts| {
            let gpus = parts.ranks.iter().map(|rank| rank.gpu).collect();
            let own = topology.gpu(parts.ranks[0].gpu).unwrap().nvlink_domain;
            let other = topology
                .domains_at(TopologyLevel::NvlinkDomain)
                .iter()
                .copied()
                .find(|domain| *domain != own)
                .unwrap();
            parts.partitions = vec![PartitionClaim::new(other, gpus).unwrap()];
        })),
    );
    cases.add(
        "an allocation kept under another ID",
        "allocation_well_formed",
        with_allocations(&|allocations| {
            let kept = allocations.remove(small.id()).unwrap();
            allocations.insert(allocation_id("somebody-else-c1"), kept);
        }),
    );
    cases.add(
        "GPUs of a model the workload did not ask for",
        "gpu_model_matches",
        with_asks(&base.gang, &|asks| {
            asks.gpu = GpuSelector::Model(GpuModel::Gb200)
        }),
    );

    // --- gang.rs ------------------------------------------------------
    cases.add(
        "a gang with a rank missing",
        "gang_complete",
        replace(changed(&gang, |parts| {
            parts.ranks.pop();
        })),
    );
    cases.add(
        "a gang with a rank too many",
        "gang_complete",
        replace(changed(&small, |parts| {
            let mut extra = parts.ranks[1].clone();
            extra.rank = 2;
            extra.gpu = free[0];
            parts.ranks.push(extra);
        })),
    );
    cases.add(
        "more spares than the spare policy gives",
        "gang_complete",
        replace(changed(&small, |parts| {
            parts.spares.extend([free[0], free[1], free[2]])
        })),
    );
    cases.add_as(
        "fewer spares than the spare policy asks for",
        "gang_complete",
        Severity::Quality,
        with_asks(&base.gang, &|asks| {
            asks.spares = SparePolicy::new(Some((1, 8))).unwrap()
        }),
    );
    cases.add(
        "a tensor-parallel group over two NVLink domains",
        "tensor_groups_local",
        replace(changed(&gang, |parts| {
            parts.ranks[1].gpu = base.free_elsewhere(parts.ranks[0].gpu);
        })),
    );
    cases.add(
        "a replica over two NVLink domains",
        "replicas_local",
        replace(changed(&service, |parts| {
            parts.ranks[5].gpu = base.free_elsewhere(parts.ranks[4].gpu);
        })),
    );
    cases.add(
        "a service with part of a replica",
        "replicas_local",
        replace(changed(&service, |parts| {
            parts.ranks.pop();
        })),
    );
    // The gang of two has its node to itself, or shares it: either
    // way another allocation beside it breaks what it now asks for.
    let beside = |level: IsolationLevel| {
        let mut workloads = mirror.workloads.clone();
        let asked = asking(&workloads[&base.small], |asks| asks.isolation = level);
        workloads.insert(base.small.clone(), asked);
        let mut allocations = base.allocations();
        let home = topology.gpu(small.ranks()[0].gpu).unwrap();
        let neighbour = free.iter().copied().find(|gpu| {
            let found = topology.gpu(*gpu).unwrap();
            found.node == home.node && found.nvlink_domain == home.nvlink_domain
        });
        if let Some(neighbour) = neighbour {
            let intruder = changed(&small, |parts| {
                parts.id = allocation_id("intruder-c1");
                parts.workload = workload_id("intruder");
                parts.ranks.truncate(1);
                parts.ranks[0].gpu = neighbour;
            });
            allocations.insert(intruder.id().clone(), intruder);
        }
        let mut subject = StateSubject::of_mirror(mirror).with_allocations(&allocations);
        subject.workloads = &workloads;
        check_state(&subject)
    };
    cases.add(
        "another allocation on an exclusive node",
        "isolation_respected",
        beside(IsolationLevel::ExclusiveNode),
    );
    cases.add(
        "another allocation in an exclusive NVLink domain",
        "isolation_respected",
        beside(IsolationLevel::ExclusiveNvlinkDomain),
    );
    let home = small.ranks()[0].gpu;
    let own_node = topology.gpu_ancestor(home, TopologyLevel::Node).unwrap();
    let other_node = topology
        .domains_at(TopologyLevel::Node)
        .iter()
        .copied()
        .find(|node| *node != own_node)
        .unwrap();
    cases.add(
        "GPUs outside the required domain",
        "constraints_respected",
        with_asks(&base.small, &|asks| {
            asks.require = vec![DomainSelector::ById(other_node)]
        }),
    );
    cases.add(
        "GPUs inside a forbidden domain",
        "constraints_respected",
        with_asks(&base.small, &|asks| {
            asks.forbid = vec![DomainSelector::ById(own_node)]
        }),
    );
    cases.add(
        "GPUs outside the domains a label selects",
        "constraints_respected",
        with_asks(&base.small, &|asks| {
            asks.require = vec![DomainSelector::ByLabel {
                level: TopologyLevel::Leaf,
                key: "no-such-label".to_owned(),
                value: "anything".to_owned(),
            }];
        }),
    );
    cases.add(
        "ranks that send on another plane",
        "constraints_respected",
        with_asks(&base.gang, &|asks| asks.plane = Some(PlaneId::new(9))),
    );
    cases.add(
        "nodes with firmware older than asked for",
        "constraints_respected",
        with_asks(&base.gang, &|asks| {
            asks.min_firmware = Some("999.0".to_owned())
        }),
    );
    cases.add(
        "two live allocations of one workload",
        "one_live_allocation",
        with_allocations(&|allocations| {
            let second = changed(&small, |parts| {
                parts.id = allocation_id(&format!("{}-c99", base.small));
                parts.ranks[0].gpu = free[0];
                parts.ranks[1].gpu = free[1];
            });
            allocations.insert(second.id().clone(), second);
        }),
    );

    // --- quota.rs -----------------------------------------------------
    let model = ClusterPreset::HgxSu.gpu_model();
    let with_queues = |requota: &dyn Fn(&Queue) -> Queue| {
        let queues = base.bundle.queues.iter().map(requota).collect();
        let registry = QueueRegistry::new(queues, base.bundle.tenants.clone()).unwrap();
        let mut subject = StateSubject::of_mirror(mirror);
        subject.registries = Some((&mirror.priorities, &registry));
        // The ledger was made for the limits as they were.
        subject.ledger = None;
        check_state(&subject)
    };
    let gang_queue = mirror.workloads[&base.gang].queue().clone();
    cases.add(
        "a queue that holds more than its limit",
        "within_limits",
        with_queues(&|queue| {
            if queue.id() == &gang_queue {
                requota(queue, &model, 1, 2)
            } else {
                queue.clone()
            }
        }),
    );
    cases.add(
        "a ledger that says more than the queue holds",
        "ledger_consistent",
        {
            let mut ledger = mirror.quota.clone();
            ledger.charge(&gang_queue, &model, 3).unwrap();
            check_state(&StateSubject::of_mirror(mirror).with_ledger(&ledger))
        },
    );
    cases.add(
        "a ledger that says less than the queue holds",
        "ledger_consistent",
        {
            let mut ledger = mirror.quota.clone();
            ledger.release(&gang_queue, &model, 5).unwrap();
            check_state(&StateSubject::of_mirror(mirror).with_ledger(&ledger))
        },
    );
    cases.add(
        "borrowing where nobody has anything to lend",
        "borrowing_bounded",
        with_queues(&|queue| requota(queue, &model, 0, 256)),
    );
    let now = base.runtime.now();
    let later = |ms: u64| Timestamp::from_millis(now.as_millis() + ms);
    let reservation = |id: &str, workload: &WorkloadId| {
        Reservation::new(
            ReservationId::new(id).unwrap(),
            workload.clone(),
            vec![DomainClaim::new(topology.root(), 1).unwrap()],
            now,
            later(10_000),
            later(60_000),
            ReservationState::Active,
        )
        .unwrap()
    };
    // With `most`, the invariant that is given a most; else the
    // standard set, which knows of none.
    let with_reservations = |reservations: Vec<Reservation>, most: Option<usize>| {
        let snapshot = base.snapshot_with(Vec::new(), reservations);
        let mut subject = StateSubject::of_mirror(mirror);
        subject.snapshot = &snapshot;
        match most {
            None => check_state(&subject),
            Some(_) => InvariantSet::new()
                .add(ReservationsSane { max_active: most })
                .check(&subject),
        }
    };
    cases.add(
        "an active reservation of a workload that runs",
        "reservations_sane",
        with_reservations(vec![reservation("r-running", &base.gang)], None),
    );
    cases.add(
        "an active reservation of a workload nobody knows",
        "reservations_sane",
        with_reservations(vec![reservation("r-nobody", &workload_id("nobody"))], None),
    );
    cases.add(
        "two active reservations of one workload",
        "reservations_sane",
        with_reservations(
            vec![
                reservation("r-one", &base.waiting[0]),
                reservation("r-two", &base.waiting[0]),
            ],
            None,
        ),
    );
    cases.add(
        "more active reservations than the most allowed",
        "reservations_sane",
        with_reservations(
            vec![
                reservation("r-first", &base.waiting[0]),
                reservation("r-second", &base.waiting[1]),
            ],
            Some(1),
        ),
    );

    // --- bandwidth.rs -------------------------------------------------
    let link = topology.links().next().unwrap();
    let config = mirror.snapshot.config();
    let admissible = link.bandwidth_mbps() * u64::from(config.share_bp(link.kind())) / 10_000;
    assert!(admissible > 1);
    let reserving = |link: LinkId, mbps: u64| {
        changed(&gang, |parts| {
            parts.bandwidth = vec![BandwidthReservation::new(link, mbps).unwrap()];
        })
    };
    cases.add(
        "bandwidth reserved that the ledger does not have",
        "ledger_matches",
        replace(reserving(link.id(), 1)),
    );
    cases.add(
        "more reserved than a healthy link admits",
        "within_admissible",
        replace(reserving(link.id(), admissible + 1)),
    );
    let degraded = |since: Timestamp| {
        let record = HealthRecord::new(
            ComponentRef::Link(link.id()),
            HealthState::Degraded,
            RiskScore::new(500).unwrap(),
            vec!["bit errors".to_owned()],
            since,
        );
        let snapshot = base.snapshot_with(vec![record], Vec::new());
        let mut allocations = base.allocations();
        // All a healthy link admits: too much for a degraded one.
        let reserving = reserving(link.id(), admissible);
        allocations.insert(reserving.id().clone(), reserving);
        let mut subject = StateSubject::of_mirror(mirror).with_allocations(&allocations);
        subject.snapshot = &snapshot;
        check_state(&subject)
    };
    cases.add_as(
        "a link that degraded under its reservations",
        "within_admissible",
        Severity::Quality,
        degraded(now),
    );
    cases.add(
        "a reservation made on a link already degraded",
        "within_admissible",
        degraded(Timestamp::from_millis(1)),
    );
    cases.add(
        "bandwidth reserved on a link that does not exist",
        "links_exist",
        replace(reserving(LinkId::new(9_999_999), 1)),
    );

    cases.settle("state");
    assert!(cases.0.len() >= 30, "{} corruptions", cases.0.len());
    // No invariant of the standard set goes untested.
    let targets = cases.targets();
    for name in InvariantSet::<StateSubject<'_>>::standard().names() {
        assert!(targets.contains(name), "no corruption is aimed at {name}");
    }
}

// ---------------------------------------------------------------------
// Stores
// ---------------------------------------------------------------------

/// A copy of the base's store, to be corrupted.
struct Shelf {
    store: Arc<MemoryStore>,
    typed: TypedStore<Arc<MemoryStore>, AnyCodec>,
}

impl Shelf {
    fn copy_of(store: &MemoryStore) -> Self {
        let store = Arc::new(MemoryStore::from_snapshot(&store.snapshot_bytes().unwrap()).unwrap());
        Self {
            typed: TypedStore::new(store.clone(), AnyCodec::default()),
            store,
        }
    }

    fn put<T: serde::Serialize>(&self, key: &Key, value: &T) {
        self.typed.put_typed(key, value, None).unwrap();
    }

    fn put_raw(&self, key: Vec<u8>, value: Vec<u8>) {
        self.store
            .txn(TxnRequest::when([]).then([Op::put(key, value)]))
            .unwrap();
    }

    fn delete(&self, key: &Key) {
        assert!(
            self.typed.delete(key).unwrap().is_some(),
            "{key:?} was there"
        );
    }

    fn record(&self, workload: &WorkloadId) -> WorkloadRecord {
        self.typed
            .get_typed::<WorkloadRecord>(&Key::workload(workload))
            .unwrap()
            .unwrap()
            .value
    }

    fn carry(&self) -> CarryState {
        self.typed
            .get_typed::<CarryState>(&Key::carry())
            .unwrap()
            .map(|carry| carry.value)
            .unwrap_or_default()
    }

    fn check(&self) -> Vec<Violation> {
        InvariantSet::<StoreSubject<'_>>::standard().check(&StoreSubject::new(&*self.store))
    }
}

#[test]
fn every_corruption_of_a_store_is_caught_by_its_invariant() {
    let base = Base::new();
    // The store as the scheduler left it, and with a leader as an
    // election leaves one: the key under a lease, its epoch the
    // revision it was taken at.
    let original = Shelf::copy_of(base.runtime.store());
    let clean = original.check();
    assert!(clean.is_empty(), "the store is clean: {}", report(&clean));
    if original.store.get(&leader_key(), None).unwrap().is_none() {
        let lease = original
            .store
            .lease_grant(DurationMs::from_millis(10_000), base.runtime.now())
            .unwrap();
        let record = LeaderRecord {
            node_id: "scheduler-0".to_owned(),
            epoch: original.store.current_revision().get() + 1,
        };
        original
            .store
            .txn(TxnRequest::when([]).then([Op::put_leased(
                leader_key(),
                record.encode().unwrap(),
                lease,
            )]))
            .unwrap();
    }
    let clean = original.check();
    assert!(
        clean.is_empty(),
        "the store with a leader is clean: {}",
        report(&clean)
    );

    let mut cases = Cases::default();
    let corrupt = |change: &dyn Fn(&Shelf)| {
        let shelf = Shelf::copy_of(&original.store);
        change(&shelf);
        shelf.check()
    };
    let gang = base.allocation(&base.gang).clone();
    let small = base.allocation(&base.small).clone();
    let free = base.free();

    // --- claims -------------------------------------------------------
    cases.add(
        "a claim on a GPU its allocation does not hold",
        "claims_match_allocations",
        corrupt(&|shelf| shelf.put(&Key::gpu_claim(free[0]), small.id())),
    );
    cases.add(
        "a held GPU without a claim",
        "claims_match_allocations",
        corrupt(&|shelf| shelf.delete(&Key::gpu_claim(gang.ranks()[3].gpu))),
    );
    cases.add(
        "a claim that names another allocation",
        "claims_match_allocations",
        corrupt(&|shelf| shelf.put(&Key::gpu_claim(gang.ranks()[0].gpu), small.id())),
    );
    cases.add(
        "a claim for an allocation that does not exist",
        "claims_match_allocations",
        corrupt(&|shelf| shelf.put(&Key::gpu_claim(free[1]), &allocation_id("ghost-c1"))),
    );
    cases.add(
        "claims of an allocation that has ended",
        "claims_match_allocations",
        corrupt(&|shelf| {
            let mut ended = small.clone();
            ended.transition_to(AllocationState::Releasing).unwrap();
            ended.transition_to(AllocationState::Released).unwrap();
            shelf.put(&Key::allocation(ended.id()), &ended);
            // Its workload has ended with it: only the claims stay.
            let mut record = shelf.record(&base.small);
            record.status = WorkloadStatus::Ended;
            shelf.put(&Key::workload(&base.small), &record);
        }),
    );

    // --- records ------------------------------------------------------
    cases.add(
        "a running workload whose allocation is gone",
        "workload_records_consistent",
        corrupt(&|shelf| shelf.delete(&Key::allocation(small.id()))),
    );
    cases.add(
        "a running workload on another's allocation",
        "workload_records_consistent",
        corrupt(&|shelf| {
            let mut record = shelf.record(&base.small);
            if let WorkloadStatus::Running { running, .. } = &mut record.status {
                running.allocation = gang.id().clone();
            }
            shelf.put(&Key::workload(&base.small), &record);
        }),
    );
    cases.add(
        "a waiting workload with a live allocation",
        "workload_records_consistent",
        corrupt(&|shelf| {
            let mut record = shelf.record(&base.small);
            let WorkloadStatus::Running { started, .. } = record.status else {
                panic!("the workload runs");
            };
            record.status = WorkloadStatus::Pending(started);
            shelf.put(&Key::workload(&base.small), &record);
        }),
    );
    cases.add(
        "an ended workload whose allocation still runs",
        "workload_records_consistent",
        corrupt(&|shelf| {
            let mut record = shelf.record(&base.small);
            record.status = WorkloadStatus::Ended;
            shelf.put(&Key::workload(&base.small), &record);
        }),
    );
    cases.add(
        "a live allocation of a workload without a record",
        "workload_records_consistent",
        corrupt(&|shelf| shelf.delete(&Key::workload(&base.small))),
    );
    cases.add(
        "a running workload whose allocation has ended",
        "workload_records_consistent",
        corrupt(&|shelf| {
            let mut ended = small.clone();
            ended.transition_to(AllocationState::Releasing).unwrap();
            ended.transition_to(AllocationState::Released).unwrap();
            shelf.put(&Key::allocation(ended.id()), &ended);
        }),
    );

    // --- the leader ---------------------------------------------------
    cases.add(
        "two leader keys",
        "single_leader",
        corrupt(&|shelf| {
            let lease = shelf
                .store
                .lease_grant(DurationMs::from_millis(10_000), base.runtime.now())
                .unwrap();
            let record = LeaderRecord {
                node_id: "scheduler-1".to_owned(),
                epoch: shelf.store.current_revision().get() + 1,
            };
            let key = Key::leader("scheduler-b").unwrap().to_bytes();
            shelf
                .store
                .txn(TxnRequest::when([]).then([Op::put_leased(
                    key,
                    record.encode().unwrap(),
                    lease,
                )]))
                .unwrap();
        }),
    );
    cases.add(
        "a leader key that is under no lease",
        "single_leader",
        corrupt(&|shelf| {
            let record = LeaderRecord {
                node_id: "scheduler-0".to_owned(),
                epoch: shelf.store.current_revision().get() + 1,
            };
            let key = leader_key();
            shelf
                .store
                .txn(TxnRequest::when([]).then([Op::delete(key.clone())]))
                .unwrap();
            shelf.put_raw(key, record.encode().unwrap());
        }),
    );
    cases.add(
        "a leader whose epoch is not when it took the lead",
        "single_leader",
        corrupt(&|shelf| {
            let held = shelf.store.get(&leader_key(), None).unwrap().unwrap();
            let record = LeaderRecord {
                node_id: "scheduler-0".to_owned(),
                epoch: 1_000_000_000,
            };
            shelf
                .store
                .txn(TxnRequest::when([]).then([Op::put_leased(
                    leader_key(),
                    record.encode().unwrap(),
                    held.lease.unwrap(),
                )]))
                .unwrap();
        }),
    );
    cases.add(
        "a leader key that holds no leader record",
        "single_leader",
        corrupt(&|shelf| {
            let held = shelf.store.get(&leader_key(), None).unwrap().unwrap();
            shelf
                .store
                .txn(TxnRequest::when([]).then([Op::put_leased(
                    leader_key(),
                    b"not a record".to_vec(),
                    held.lease.unwrap(),
                )]))
                .unwrap();
        }),
    );

    // --- the carried state --------------------------------------------
    cases.add(
        "a carried deadline for an allocation that does not exist",
        "carry_references_valid",
        corrupt(&|shelf| {
            let mut carry = shelf.carry();
            carry.deadlines.insert(
                allocation_id("ghost-c1"),
                (AllocationState::Committed, base.runtime.now()),
            );
            shelf.put(&Key::carry(), &carry);
        }),
    );
    let preemption = |shelf: &Shelf, requester: &WorkloadId, victim: &str| {
        let WorkloadStatus::Running { started, .. } = shelf.record(requester).status else {
            panic!("the workload runs");
        };
        InFlightPreemption {
            plan: PreemptionPlan {
                domain: DomainId::new(0),
                level: TopologyLevel::Site,
                victims: vec![Victim {
                    workload: workload_id(victim),
                    allocation: allocation_id(&format!("{victim}-c1")),
                    queue: started.queue.clone(),
                    class_value: 0,
                    gpus: 2,
                    lost_gpu_ms: 0,
                    checkpoint_grace: DurationMs::from_millis(1_000),
                    cause: PreemptionCause::Priority,
                }],
                lost_gpu_ms: 0,
                ready_by: base.runtime.now(),
            },
            requester: started,
            deadline: base.runtime.now(),
            acked: BTreeSet::new(),
        }
    };
    cases.add(
        "a carried preemption filed under a workload nobody knows",
        "carry_references_valid",
        corrupt(&|shelf| {
            let mut carry = shelf.carry();
            let preemption = preemption(shelf, &base.gang, base.small.as_str());
            carry
                .preemptions_in_flight
                .insert(workload_id("ghost"), preemption);
            shelf.put(&Key::carry(), &carry);
        }),
    );
    cases.add(
        "a carried preemption of a victim nobody knows",
        "carry_references_valid",
        corrupt(&|shelf| {
            let mut carry = shelf.carry();
            let preemption = preemption(shelf, &base.gang, "ghost");
            carry
                .preemptions_in_flight
                .insert(base.gang.clone(), preemption);
            shelf.put(&Key::carry(), &carry);
        }),
    );

    // --- reading ------------------------------------------------------
    cases.add(
        "a workload record that cannot be read",
        "store_readable",
        corrupt(&|shelf| {
            shelf.put_raw(
                Key::workload(&base.small).to_bytes(),
                b"\xff\x00garbage".to_vec(),
            );
        }),
    );
    cases.add(
        "an allocation under another allocation's key",
        "store_readable",
        corrupt(&|shelf| shelf.put(&Key::allocation(&allocation_id("mislaid-c1")), &small)),
    );

    cases.settle("store");
    assert!(cases.0.len() >= 15, "{} corruptions", cases.0.len());
    let targets = cases.targets();
    for name in InvariantSet::<StoreSubject<'_>>::standard().names() {
        assert!(targets.contains(name), "no corruption is aimed at {name}");
    }

    // A subject reads at the revision it was made at: what is written
    // afterwards is not seen by it.
    let shelf = Shelf::copy_of(&original.store);
    let before = StoreSubject::new(&*shelf.store);
    shelf.delete(&Key::workload(&base.small));
    let set = InvariantSet::<StoreSubject<'_>>::standard();
    assert!(set.check(&before).is_empty());
    assert!(!set.check(&StoreSubject::new(&*shelf.store)).is_empty());
    let pinned = StoreSubject::at(&*shelf.store, Revision::new(before.revision().get()));
    assert!(set.check(&pinned).is_empty());
}

// ---------------------------------------------------------------------
// Traces
// ---------------------------------------------------------------------

/// An event log written by hand, as the scheduler writes one: a cycle
/// a second, a step a cycle.
struct Trace {
    log: EventLog,
    step: u64,
}

impl Trace {
    fn new() -> Self {
        Self {
            log: EventLog::new(),
            step: 0,
        }
    }

    fn now(&self) -> Timestamp {
        Timestamp::from_millis(self.step * 1_000)
    }

    fn submit(&mut self, workload: &str, gpus: u32) {
        let event = Event::Submission {
            workload: workload_id(workload),
            spec_hash: 0,
            gpus,
            revision: Revision::new(self.step + 1),
        };
        self.log.record(self.step, self.now(), event);
    }

    /// The next cycle begins.
    fn cycle(&mut self) {
        self.step += 1;
        let event = Event::Unit {
            cycle: self.step,
            seq: 0,
            revision: Revision::new(self.step + 1),
        };
        self.log.record(self.step, self.now(), event);
    }

    fn cycles(&mut self, n: u64) {
        for _ in 0..n {
            self.cycle();
        }
    }

    fn decide(
        &mut self,
        workload: &str,
        kind: DecisionKind,
        admission: Option<&str>,
        notes: &[&str],
    ) {
        let capacity = admission == Some("blocked on capacity");
        let record = DecisionRecord {
            cycle: self.step,
            revision: Revision::new(self.step + 1),
            policy_fingerprint: 0,
            workload: Some(workload_id(workload)),
            kind,
            admission: admission.map(str::to_owned),
            scope: None,
            score: None,
            top_reasons: if capacity {
                vec![Reason {
                    code: ReasonCode::InsufficientCapacity,
                    level: None,
                    domain: None,
                    detail: "fewer than 4 GPUs are free and not held for another workload"
                        .to_owned(),
                    count: 1,
                }]
            } else {
                Vec::new()
            },
            notes: notes.iter().map(|note| (*note).to_owned()).collect(),
        };
        self.log
            .record(self.step, self.now(), Event::Decision(record));
    }

    /// A workload is placed and brought up to running, a state a
    /// cycle.
    fn start(&mut self, workload: &str) {
        self.cycle();
        self.decide(workload, DecisionKind::Placed, Some("admitted"), &[]);
        for state in ["fabric-ready", "bound", "running"] {
            self.cycle();
            let note = format!("allocation {workload}-c1 is {state}");
            self.decide(workload, DecisionKind::LifecycleAdvanced, None, &[&note]);
        }
    }

    fn check(&self) -> Vec<Violation> {
        let policy = PolicyConfig::default();
        let found = InvariantSet::<TraceSubject<'_>>::standard()
            .check(&TraceSubject::new(&self.log, &policy));
        found
    }
}

/// The names the lifecycle writes of the states: what a hand-written
/// note must say to be read.
#[test]
fn hand_written_notes_say_what_the_lifecycle_says() {
    assert_eq!(AllocationState::FabricReady.as_str(), "fabric-ready");
    assert_eq!(AllocationState::Bound.as_str(), "bound");
    assert_eq!(AllocationState::Running.as_str(), "running");
    assert_eq!(AllocationState::Releasing.as_str(), "releasing");
}

#[test]
fn every_corruption_of_a_trace_is_caught_by_its_invariant() {
    let policy = PolicyConfig::default();
    let fabric = policy.fabric_ready_timeout.as_millis() / 1_000;
    let bind = policy.bind_timeout.as_millis() / 1_000;
    let release = policy.release_timeout.as_millis() / 1_000;
    let slip = policy.admission.reservation_slip_tolerance.as_millis() / 1_000;
    // More cycles than any limit and its slack.
    let long = |limit: u64| limit + 10;

    // A log in which everything comes to its end is clean.
    let mut clean = Trace::new();
    clean.submit("a", 8);
    clean.start("a");
    clean.submit("b", 8);
    clean.cycle();
    clean.decide(
        "b",
        DecisionKind::Reserved,
        Some("blocked on capacity"),
        &["reservation r-b holds 8 GPU(s), expected to start at 9000 ms"],
    );
    clean.cycle();
    clean.decide(
        "a",
        DecisionKind::LifecycleAdvanced,
        None,
        &["allocation a-c1 is releasing"],
    );
    clean.cycle();
    clean.decide("a", DecisionKind::Released, None, &[]);
    clean.start("b");
    clean.submit("c", 8);
    clean.cycle();
    clean.decide(
        "c",
        DecisionKind::PreemptionPlanned,
        None,
        &["1 workload(s) are stopped by 14000 ms to make room for workload c"],
    );
    clean.cycle();
    clean.decide("c", DecisionKind::PreemptionExecuted, None, &[]);
    clean.decide(
        "b",
        DecisionKind::Released,
        None,
        &["workload b waits again"],
    );
    clean.start("c");
    clean.cycles(long(fabric.max(bind).max(release).max(slip)));
    let found = clean.check();
    assert!(found.is_empty(), "the trace is clean: {}", report(&found));

    let mut cases = Cases::default();
    let mut add = |name: &'static str, target: &'static str, trace: &Trace| {
        cases.add_as(name, target, Severity::Liveness, trace.check());
    };

    // --- the lifecycle ------------------------------------------------
    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.cycle();
    trace.decide("a", DecisionKind::Placed, Some("admitted"), &[]);
    trace.cycles(long(fabric));
    add(
        "an allocation that stays committed",
        "no_stuck_lifecycle",
        &trace,
    );

    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.cycle();
    trace.decide("a", DecisionKind::Placed, Some("admitted"), &[]);
    trace.cycle();
    trace.decide(
        "a",
        DecisionKind::LifecycleAdvanced,
        None,
        &["allocation a-c1 is fabric-ready"],
    );
    trace.cycles(long(bind));
    add(
        "an allocation that stays fabric-ready",
        "no_stuck_lifecycle",
        &trace,
    );

    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.cycle();
    trace.decide("a", DecisionKind::Placed, Some("admitted"), &[]);
    trace.cycle();
    trace.decide(
        "a",
        DecisionKind::LifecycleAdvanced,
        None,
        &["allocation a-c1 is fabric-ready"],
    );
    trace.cycle();
    trace.decide(
        "a",
        DecisionKind::LifecycleAdvanced,
        None,
        &["allocation a-c1 is bound"],
    );
    trace.cycles(long(bind));
    add(
        "an allocation that is bound and never starts",
        "no_stuck_lifecycle",
        &trace,
    );

    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.start("a");
    trace.cycle();
    trace.decide(
        "a",
        DecisionKind::LifecycleAdvanced,
        None,
        &["allocation a-c1 is releasing"],
    );
    trace.cycles(long(release));
    add(
        "an allocation that is never released",
        "no_stuck_lifecycle",
        &trace,
    );

    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.start("a");
    trace.cycle();
    trace.decide(
        "a",
        DecisionKind::LifecycleAdvanced,
        None,
        &["allocation a-c1 is releasing"],
    );
    trace.cycles(long(release));
    trace.decide("a", DecisionKind::Released, None, &[]);
    add(
        "an allocation released long after its timeout",
        "no_stuck_lifecycle",
        &trace,
    );

    // --- reservations -------------------------------------------------
    let mut trace = Trace::new();
    trace.submit("b", 8);
    trace.cycle();
    trace.decide(
        "b",
        DecisionKind::Reserved,
        Some("blocked on capacity"),
        &["reservation r-b holds 8 GPU(s), expected to start at 5000 ms"],
    );
    trace.cycles(long(5 + slip));
    add(
        "a reservation that is held and never honoured",
        "reservations_honoured",
        &trace,
    );

    let mut trace = Trace::new();
    trace.submit("b", 8);
    trace.cycle();
    trace.decide(
        "b",
        DecisionKind::Reserved,
        Some("blocked on capacity"),
        &["reservation r-b holds 8 GPU(s), expected to start at 5000 ms"],
    );
    trace.cycles(long(5 + slip));
    trace.decide("b", DecisionKind::Placed, Some("admitted"), &[]);
    add(
        "a reserved workload that starts long after",
        "reservations_honoured",
        &trace,
    );

    // --- preemptions --------------------------------------------------
    let mut trace = Trace::new();
    trace.submit("c", 8);
    trace.cycle();
    trace.decide(
        "c",
        DecisionKind::PreemptionPlanned,
        None,
        &["1 workload(s) are stopped by 5000 ms to make room for workload c"],
    );
    trace.cycles(long(5));
    add(
        "a preemption that is planned and never executed",
        "preemptions_complete",
        &trace,
    );

    let mut trace = Trace::new();
    trace.submit("c", 8);
    trace.cycle();
    trace.decide(
        "c",
        DecisionKind::PreemptionPlanned,
        None,
        &["1 workload(s) are stopped by 5000 ms to make room for workload c"],
    );
    trace.cycles(long(5));
    trace.decide("c", DecisionKind::PreemptionExecuted, None, &[]);
    add(
        "a preemption executed long after its deadline",
        "preemptions_complete",
        &trace,
    );

    // --- admission ----------------------------------------------------
    // Eight GPUs are known to be there, and all are free again.
    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.start("a");
    trace.cycle();
    trace.decide("a", DecisionKind::Released, None, &[]);
    trace.submit("d", 4);
    for _ in 0..12 {
        trace.cycle();
        trace.decide("d", DecisionKind::Pending, Some("blocked on capacity"), &[]);
    }
    add(
        "a workload told to wait for capacity that is free",
        "eventual_admission",
        &trace,
    );

    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.start("a");
    trace.cycle();
    trace.decide("a", DecisionKind::Released, None, &[]);
    trace.submit("d", 4);
    trace.cycles(12);
    add(
        "a waiting workload the cycles say nothing about",
        "eventual_admission",
        &trace,
    );

    cases.settle("trace");
    let targets = cases.targets();
    for name in InvariantSet::<TraceSubject<'_>>::standard().names() {
        assert!(targets.contains(name), "no corruption is aimed at {name}");
    }

    // And what is no fault is not reported: the same wait, with the
    // GPUs held by another workload, and with ten cycles, not more.
    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.start("a");
    trace.submit("d", 4);
    for _ in 0..12 {
        trace.cycle();
        trace.decide("d", DecisionKind::Pending, Some("blocked on capacity"), &[]);
    }
    let found = trace.check();
    assert!(found.is_empty(), "{}", report(&found));
    let mut trace = Trace::new();
    trace.submit("a", 8);
    trace.start("a");
    trace.cycle();
    trace.decide("a", DecisionKind::Released, None, &[]);
    trace.submit("d", 4);
    for _ in 0..10 {
        trace.cycle();
        trace.decide("d", DecisionKind::Pending, Some("blocked on capacity"), &[]);
    }
    let found = trace.check();
    assert!(found.is_empty(), "{}", report(&found));
}

// ---------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------

#[test]
fn every_kind_of_nondeterminism_is_caught() {
    #[derive(serde::Serialize)]
    struct Outcome {
        placed: Vec<u64>,
        score: BTreeMap<&'static str, u64>,
    }

    // A function that counts its calls.
    let calls = AtomicU64::new(0);
    let (run, difference) = check_deterministic(5, || Outcome {
        placed: vec![1, 2, 3],
        score: BTreeMap::from([
            ("fit", 7),
            ("calls", calls.fetch_add(1, Ordering::SeqCst) / 3),
        ]),
    })
    .unwrap_err();
    println!("detection: determinism: a call counter: run {run} differs {difference}");
    assert_eq!(run, 3);
    assert_eq!(difference.path, "$.score.calls");
    assert_eq!(
        (difference.left.as_str(), difference.right.as_str()),
        ("0", "1")
    );

    // A function that iterates a hash map, whose order is drawn anew
    // for every map.
    let unordered = check_deterministic(20, || {
        let map: std::collections::HashMap<u64, u64> = (0..64).map(|n| (n, n)).collect();
        map.into_keys().collect::<Vec<_>>()
    });
    let (_, difference) = unordered.unwrap_err();
    println!("detection: determinism: a hash map's order: {difference}");
    assert!(difference.path.starts_with("$["), "{}", difference.path);

    // A function that reads the thread it runs on.
    let (threads, difference) =
        check_thread_independent(|| format!("{:?}", std::thread::current().id())).unwrap_err();
    println!("detection: determinism: a thread's ID: with {threads} thread(s) {difference}");
    assert_eq!(difference.path, "$");

    // A function that shares a counter between threads.
    let shared = AtomicU64::new(0);
    let (threads, _) =
        check_thread_independent(|| shared.fetch_add(1, Ordering::SeqCst) >= 1).unwrap_err();
    assert_eq!(threads, 2);

    // And functions that are neither.
    check_deterministic(5, || Outcome {
        placed: vec![1, 2, 3],
        score: BTreeMap::from([("fit", 7)]),
    })
    .unwrap();
    check_thread_independent(|| (0..1_000_u64).sum::<u64>()).unwrap();
}

// ---------------------------------------------------------------------
// A finding
// ---------------------------------------------------------------------

/// The scheduler keeps a workload that asked for a node, or an NVLink
/// domain, to itself alone on it.
///
/// It does not: isolation is looked at when the exclusive workload is
/// placed — the node must be empty then — and not when a later
/// workload is placed beside it. `isolation_respected` reports it.
#[test]
#[ignore = "finding: the placement filters let a shared workload land beside an exclusive one"]
fn the_scheduler_keeps_an_exclusive_workload_alone() {
    for (preset, level) in [
        (ClusterPreset::HgxSu, IsolationLevel::ExclusiveNode),
        (
            ClusterPreset::Nvl72Su,
            IsolationLevel::ExclusiveNvlinkDomain,
        ),
    ] {
        let bundle = BootstrapBundle::standard(preset);
        let mut factory = WorkloadFactory::new(&bundle, 1);
        let mut runtime = SteppedRuntime::new(
            bundle,
            EngineConfig::default(),
            Some(AgentBehaviour::instant()),
        )
        .unwrap();
        let alone = asking(&factory.training(2, 1, 1, None).unwrap(), |asks| {
            asks.isolation = level;
        });
        runtime.submit(alone).unwrap();
        for _ in 0..4 {
            runtime.step().unwrap();
            runtime.advance(500);
        }
        for _ in 0..40 {
            runtime
                .submit(factory.training(2, 1, 1, None).unwrap())
                .unwrap();
        }
        for _ in 0..12 {
            runtime.step().unwrap();
            runtime.advance(500);
        }
        let mirror = runtime.engine().mirror();
        let found = check_state(&StateSubject::of_mirror(mirror));
        assert!(
            found.is_empty(),
            "{preset:?}, {level:?}: {}",
            report(&found)
        );
    }
}
