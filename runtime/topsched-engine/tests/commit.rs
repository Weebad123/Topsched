//! Committing a cycle's output: what transaction a unit becomes, what
//! the store refuses, and that what is committed is what the cycle
//! decided.
//!
//! The first part builds units by hand and reads the transactions made
//! of them. The second commits them against a store that has moved on,
//! or that another engine leads. The third runs real cycles through
//! [`commit_cycle`] and holds the store against the same decisions
//! committed in memory.

// Tests change one field of a value at a time.
#![allow(clippy::field_reassign_with_default)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use common::*;
use topsched_engine::commit::{build_txn, commit_cycle, prune_carry, repair_claims, CommitReport};
use topsched_engine::config::LeaderConfig;
use topsched_engine::leader::{leader_key, reap, Elector};
use topsched_engine::lifecycle_driver::{submit_workload, NoticeId};
use topsched_engine::snapshot_feed::{
    ClaimMismatch, Mirror, MirrorFeed, UsageRecord, WorkloadRecord, WorkloadStatus,
};
use topsched_engine::telemetry::EngineMetrics;
use topsched_engine::topsched_core::cycle::decisions::{CycleMetrics, CycleOutput, QueueOp};
use topsched_engine::topsched_core::cycle::InFlightPreemption;
use topsched_engine::topsched_core::model::reservation::DomainClaim;
use topsched_engine::topsched_core::prelude::*;
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::topsched_store::txn::{Compare, CompareTarget, Op, TxnRequest};
use topsched_engine::topsched_store::{KvStore, MemoryStore};
use topsched_engine::EngineError;

const TTL: u64 = 10_000;

/// A store, a leader and the leader's mirror.
struct Fx {
    store: Arc<MemoryStore>,
    queues: Vec<Queue>,
    feed: MirrorFeed,
    elector: Elector,
    metrics: EngineMetrics,
}

fn elector(store: &Arc<MemoryStore>, node: &str) -> Elector {
    Elector::new(store.clone(), node, LeaderConfig::default()).unwrap()
}

impl Fx {
    fn new() -> Self {
        let (store, queues) = bootstrapped(2, 2);
        let mut leader = elector(&store, "node-a");
        assert!(leader.try_acquire(at(NOW)).unwrap().is_leader());
        let feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
        Self {
            store,
            queues,
            feed,
            elector: leader,
            metrics: EngineMetrics::new(),
        }
    }

    fn mirror(&self) -> &Mirror {
        self.feed.mirror()
    }

    /// Catches the mirror up with the store.
    fn sync(&mut self) -> &Mirror {
        self.feed.poll().unwrap();
        self.feed.mirror()
    }

    fn fence(&self) -> Compare {
        self.elector.fence_compare().unwrap()
    }

    fn txn(&self, unit: &CommitUnit) -> TxnRequest {
        build_txn(unit, self.mirror(), self.fence(), &self.mirror().queues).unwrap()
    }

    fn misfit(&self, unit: &CommitUnit) -> String {
        match build_txn(unit, self.mirror(), self.fence(), &self.mirror().queues) {
            Err(EngineError::Mirror(why)) => why,
            other => panic!("expected a unit that does not fit, got {other:?}"),
        }
    }

    /// The output of a cycle on the mirror as it is, with `units` and
    /// the carried state the mirror has, one cycle on.
    fn output(&self, units: Vec<CommitUnit>) -> CycleOutput {
        let mut carry = self.mirror().carry.clone();
        carry.cycle_counter += 1;
        self.output_with(units, carry)
    }

    fn output_with(&self, units: Vec<CommitUnit>, carry: CarryState) -> CycleOutput {
        CycleOutput {
            revision_base: self.mirror().snapshot.revision(),
            units,
            records: Vec::new(),
            carry,
            metrics: CycleMetrics::default(),
            policy_fingerprint: 0,
        }
    }

    fn commit(&mut self, output: &CycleOutput) -> CommitReport {
        commit_cycle(
            &*self.store,
            self.feed.mirror(),
            &mut self.elector,
            output,
            &self.metrics,
        )
    }

    /// Commits `units`, which must all go through, and catches up.
    fn commit_all(&mut self, units: Vec<CommitUnit>) -> CommitReport {
        let output = self.output(units);
        let report = self.commit(&output);
        assert!(
            report.is_complete(output.units.len()),
            "the commit stopped short: {report:?}"
        );
        self.sync();
        assert_same_as_fresh_load(self.mirror(), &self.store);
        report
    }

    /// A workload of `gpus` single-GPU replicas that waits in queue
    /// `a`; returns its entry.
    fn waiting(&mut self, name: &str, gpus: u32) -> PendingEntry {
        let job = spec(name, "a", "normal", WorkloadKind::Batch, gpus, 1, NOW);
        submit_workload(&*self.store, self.feed.mirror(), job, at(NOW)).unwrap();
        self.sync().queues.pending()[&wid(name)].clone()
    }

    /// A workload that runs on `gpus`, its allocation in `state`.
    fn running(&mut self, name: &str, gpus: &[u32], state: AllocationState) {
        let job = spec(
            name,
            "a",
            "normal",
            WorkloadKind::Batch,
            gpus.len() as u32,
            1,
            NOW,
        );
        let mut ops = put_allocation(&allocation(name, gpus, state));
        ops.push(put_record(&running_record(&job, &self.queues, NOW)));
        write(&*self.store, ops);
        self.sync();
    }

    fn record(&self, name: &str) -> &WorkloadRecord {
        &self.mirror().records[&wid(name)].0
    }
}

/// What another writer commits behind the mirror's back: a workload
/// running on `gpus`, whole, as an engine writes it.
fn intrude(fx: &Fx, name: &str, gpus: &[u32]) {
    let job = spec(
        name,
        "b",
        "normal",
        WorkloadKind::Batch,
        gpus.len() as u32,
        1,
        NOW,
    );
    let mut ops = put_allocation(&allocation(name, gpus, AllocationState::Committed));
    ops.push(put_record(&running_record(&job, &fx.queues, NOW)));
    write(&*fx.store, ops);
}

fn unit(seq: u32, kind: DecisionKind, workload: Option<&str>) -> CommitUnit {
    CommitUnit {
        seq,
        workload: workload.map(wid),
        kind,
        deltas: Vec::new(),
        queue_ops: Vec::new(),
        notices: Vec::new(),
    }
}

fn alloc_of(name: &str) -> AllocationId {
    aid(&format!("alloc-{name}"))
}

/// The unit that places the waiting workload `entry` on `gpus`.
fn place(seq: u32, entry: &PendingEntry, gpus: &[u32]) -> CommitUnit {
    let name = entry.workload.to_string();
    let running = RunningEntry::starting(
        entry,
        alloc_of(&name),
        H100,
        gpus.len() as u32,
        0,
        ms(MINUTE),
        at(NOW + 100),
    );
    CommitUnit {
        deltas: vec![Delta::AddAllocation(allocation(
            &name,
            gpus,
            AllocationState::Committed,
        ))],
        queue_ops: vec![
            QueueOp::Start {
                workload: entry.workload.clone(),
                running,
            },
            QueueOp::ChargeQuota {
                queue: entry.queue.clone(),
                model: H100,
                gpus: gpus.len() as u32,
            },
        ],
        ..unit(seq, DecisionKind::Placed, Some(&name))
    }
}

fn moved(seq: u32, name: &str, state: AllocationState) -> CommitUnit {
    CommitUnit {
        deltas: vec![Delta::SetAllocationState {
            id: alloc_of(name),
            state,
        }],
        ..unit(seq, DecisionKind::LifecycleAdvanced, Some(name))
    }
}

fn claim_key(gpu: u32) -> Vec<u8> {
    Key::gpu_claim(GpuId::new(gpu)).to_bytes()
}

/// The operations of a transaction, as `put <key>` and `delete <key>`.
fn writes(txn: &TxnRequest) -> Vec<String> {
    txn.success
        .iter()
        .map(|op| match op {
            Op::Put { key, .. } => format!("put {}", String::from_utf8_lossy(key)),
            Op::Delete { key, .. } => format!("delete {}", String::from_utf8_lossy(key)),
            other => panic!("an operation a commit does not make: {other:?}"),
        })
        .collect()
}

/// The compares of a transaction after the fence, as `<key> <what>`.
fn conditions(txn: &TxnRequest) -> Vec<String> {
    txn.compares[1..]
        .iter()
        .map(|compare| {
            let key = String::from_utf8_lossy(&compare.key);
            match &compare.target {
                CompareTarget::Missing => format!("{key} missing"),
                CompareTarget::Exists => format!("{key} exists"),
                CompareTarget::ModRevision(_, revision) => format!("{key} at {}", revision.get()),
                CompareTarget::Value(_, value) => {
                    format!("{key} holds {}", String::from_utf8_lossy(&value[3..]))
                }
                other => panic!("a compare a commit does not make: {other:?}"),
            }
        })
        .collect()
}

fn reserve(mirror: &Mirror, id: &str, gpus: u32, state: ReservationState) -> Reservation {
    Reservation::new(
        id.parse().unwrap(),
        wid("someone"),
        vec![DomainClaim::new(mirror.topology.root(), gpus).unwrap()],
        at(NOW),
        at(NOW + HOUR),
        at(NOW + 2 * HOUR),
        state,
    )
    .unwrap()
}

// ---------------------------------------------------------------------
// What transaction a unit becomes
// ---------------------------------------------------------------------

#[test]
fn every_transaction_starts_with_the_fence_and_has_no_other_branch() {
    let mut fx = Fx::new();
    let entry = fx.waiting("w1", 2);
    for unit in [
        unit(0, DecisionKind::Pending, Some("w1")),
        place(1, &entry, &[0, 1]),
    ] {
        let txn = fx.txn(&unit);
        assert_eq!(txn.compares[0], fx.fence());
        assert_eq!(txn.compares[0].key, leader_key());
        assert!(txn.failure.is_empty(), "a refused unit changes nothing");
    }
    // A unit that writes nothing is still asked of the leader only.
    let nothing = fx.txn(&unit(0, DecisionKind::Pending, Some("w1")));
    assert_eq!(nothing.compares.len(), 1);
    assert!(nothing.success.is_empty());
}

#[test]
fn placing_a_workload_takes_its_gpus_and_starts_it_in_one_transaction() {
    let mut fx = Fx::new();
    let entry = fx.waiting("w1", 3);
    let record_at = fx.mirror().records[&wid("w1")].1.get();
    let txn = fx.txn(&place(0, &entry, &[4, 5, 9]));

    assert_eq!(
        conditions(&txn),
        [
            "/v1/allocation/alloc-w1 missing".to_owned(),
            "/v1/gpu_claim/0000000004 missing".to_owned(),
            "/v1/gpu_claim/0000000005 missing".to_owned(),
            "/v1/gpu_claim/0000000009 missing".to_owned(),
            format!("/v1/workload/w1 at {record_at}"),
        ]
    );
    assert_eq!(
        writes(&txn),
        [
            "put /v1/allocation/alloc-w1",
            "put /v1/gpu_claim/0000000004",
            "put /v1/gpu_claim/0000000005",
            "put /v1/gpu_claim/0000000009",
            "put /v1/workload/w1",
        ]
    );

    // Committed, the store holds the allocation, its claims and the
    // workload running on it, and its queue is charged.
    let report = fx.commit_all(vec![place(0, &entry, &[4, 5, 9])]);
    assert_eq!(report.committed.len(), 1);
    assert_eq!(report.committed[0].0, 0);
    let mirror = fx.mirror();
    assert_eq!(
        mirror.claims,
        [4, 5, 9]
            .map(|gpu| (GpuId::new(gpu), alloc_of("w1")))
            .into()
    );
    assert_eq!(
        mirror.allocation_revs[&alloc_of("w1")],
        report.committed[0].1
    );
    let WorkloadStatus::Running { started, running } = &fx.record("w1").status else {
        panic!("the record is {}", fx.record("w1").status.kind());
    };
    // The entry it waited with is kept: it goes back to waiting with it.
    assert_eq!(*started, entry);
    assert_eq!(
        (running.allocation.clone(), running.gpus),
        (alloc_of("w1"), 3)
    );
    assert_eq!(mirror.quota.in_use(&qid("a"), &H100), 3);
    assert_eq!(mirror.snapshot.free(mirror.topology.root(), &H100), 29);
}

#[test]
fn moving_an_allocation_compares_its_key_and_writes_only_it() {
    let mut fx = Fx::new();
    fx.running("w1", &[0, 1, 2, 3], AllocationState::Committed);
    let alloc_at = fx.mirror().allocation_revs[&alloc_of("w1")].get();
    let txn = fx.txn(&moved(0, "w1", AllocationState::FabricReady));
    // Not its claims, which it keeps: its key's revision guards it.
    assert_eq!(
        conditions(&txn),
        [format!("/v1/allocation/alloc-w1 at {alloc_at}")]
    );
    assert_eq!(writes(&txn), ["put /v1/allocation/alloc-w1"]);

    // Through its whole life, one unit after the other in one cycle:
    // a later unit builds on what an earlier one wrote.
    let report = fx.commit_all(vec![
        moved(0, "w1", AllocationState::FabricReady),
        moved(1, "w1", AllocationState::Bound),
        moved(2, "w1", AllocationState::Running),
    ]);
    assert_eq!(report.committed.len(), 3);
    let revisions: Vec<u64> = report.committed.iter().map(|(_, at)| at.get()).collect();
    assert!(
        revisions.windows(2).all(|pair| pair[0] < pair[1]),
        "{revisions:?}"
    );
    assert_eq!(
        fx.mirror()
            .snapshot
            .allocation(&alloc_of("w1"))
            .unwrap()
            .state(),
        AllocationState::Running
    );
    assert_eq!(fx.mirror().claims.len(), 4);
}

#[test]
fn ending_a_run_writes_the_record_and_the_usage_and_releasing_gives_up_the_claims() {
    let mut fx = Fx::new();
    fx.running("w1", &[0, 1, 2, 3], AllocationState::Running);
    let ended = at(NOW + 30 * MINUTE);
    let finish = CommitUnit {
        deltas: vec![Delta::SetAllocationState {
            id: alloc_of("w1"),
            state: AllocationState::Releasing,
        }],
        queue_ops: vec![
            QueueOp::Finish {
                workload: wid("w1"),
                at: ended,
            },
            QueueOp::ChargeUsage {
                queue: qid("a"),
                model: H100,
                gpu_ms: 4 * 30 * MINUTE,
            },
            QueueOp::ReleaseQuota {
                queue: qid("a"),
                model: H100,
                gpus: 4,
            },
        ],
        ..unit(0, DecisionKind::Released, Some("w1"))
    };
    let txn = fx.txn(&finish);
    assert_eq!(
        writes(&txn),
        [
            "put /v1/allocation/alloc-w1",
            "put /v1/meta/usage-history",
            "put /v1/workload/w1",
        ]
    );
    fx.commit_all(vec![finish]);
    // Releasing still holds the GPUs.
    assert_eq!(fx.mirror().claims.len(), 4);
    assert_eq!(fx.record("w1").status, WorkloadStatus::Ended);
    assert!(!fx.mirror().workloads.contains_key(&wid("w1")));
    assert_eq!(fx.mirror().quota.in_use(&qid("a"), &H100), 0);
    assert_eq!(
        fx.mirror().history.decayed(&qid("a"), &H100),
        4 * 30 * MINUTE
    );

    // Released: the claims go with the state, in one transaction.
    let release = moved(0, "w1", AllocationState::Released);
    let txn = fx.txn(&release);
    assert_eq!(
        writes(&txn),
        [
            "put /v1/allocation/alloc-w1",
            "delete /v1/gpu_claim/0000000000",
            "delete /v1/gpu_claim/0000000001",
            "delete /v1/gpu_claim/0000000002",
            "delete /v1/gpu_claim/0000000003",
        ]
    );
    fx.commit_all(vec![release]);
    assert!(fx.mirror().claims.is_empty());
    assert_eq!(
        fx.mirror()
            .snapshot
            .free(fx.mirror().topology.root(), &H100),
        32
    );

    // Removed, once it has been kept long enough: only its key.
    let remove = CommitUnit {
        deltas: vec![Delta::RemoveAllocation(alloc_of("w1"))],
        ..unit(0, DecisionKind::LifecycleAdvanced, None)
    };
    assert_eq!(writes(&fx.txn(&remove)), ["delete /v1/allocation/alloc-w1"]);
    fx.commit_all(vec![remove]);
    assert!(fx.mirror().snapshot.allocations().is_empty());
    assert!(fx.mirror().allocation_revs.is_empty());
}

#[test]
fn usage_written_at_every_charge_still_decays() {
    // A day's half-life: a decay step is 22.5 minutes long. Usage is
    // charged every minute for two days, which never leaves a whole
    // step between two writes.
    let mut fx = Fx::new();
    let half_life = fx.mirror().policy.admission.half_life.as_millis();
    assert_eq!(half_life, 24 * HOUR);
    let charge = |seq: u32, minute: u64| CommitUnit {
        queue_ops: vec![
            QueueOp::RecordAttempt {
                workload: wid("w1"),
                trail: ReasonTrail::new(),
                at: at(NOW + minute * MINUTE),
            },
            QueueOp::ChargeUsage {
                queue: qid("a"),
                model: H100,
                gpu_ms: 1_000,
            },
        ],
        ..unit(seq, DecisionKind::Pending, Some("w1"))
    };
    fx.waiting("w1", 1);
    let minutes = 2 * 24 * 60;
    for minute in 1..=minutes {
        let output = fx.output(vec![charge(0, minute)]);
        assert!(fx.commit(&output).is_complete(1));
        fx.sync();
    }
    let stored = fx.mirror().history.decayed(&qid("a"), &H100);
    // What a history that was never written down holds after the same
    // charges at the same times.
    let mut in_memory = UsageRecord::default().restore(&fx.mirror().policy);
    for minute in 1..=minutes {
        in_memory.advance(at(NOW + minute * MINUTE));
        in_memory.charge(&qid("a"), &H100, 1_000);
    }
    let expected = in_memory.decayed(&qid("a"), &H100);
    assert!(expected < minutes * 1_000 * 6 / 10, "the reference decays");
    // Had every write started the step afresh, nothing would have
    // decayed at all.
    let off = stored.abs_diff(expected);
    println!(
        "usage after {minutes} charges over two half-lives: {stored} stored, {expected} in \
         memory, {} charged; off by {off}",
        minutes * 1_000
    );
    assert!(off * 50 < expected, "{stored} against {expected}");
    // The stored time is never ahead of the clock, and less than a
    // step behind.
    let behind = (NOW + minutes * MINUTE) - fx.mirror().history.last_update().as_millis();
    assert!(behind <= half_life / 64, "{behind} ms behind");
}

#[test]
fn an_allocation_put_on_other_gpus_keeps_what_it_keeps() {
    let mut fx = Fx::new();
    fx.running("w1", &[0, 1, 2, 3], AllocationState::Running);
    // A resize: the same allocation, without GPU 0 and 1, with 8 and 9.
    let regroup = CommitUnit {
        deltas: vec![
            Delta::RemoveAllocation(alloc_of("w1")),
            Delta::AddAllocation(allocation("w1", &[2, 3, 8, 9], AllocationState::Running)),
        ],
        ..unit(0, DecisionKind::Resized, Some("w1"))
    };
    let alloc_at = fx.mirror().allocation_revs[&alloc_of("w1")].get();
    let txn = fx.txn(&regroup);
    assert_eq!(
        conditions(&txn),
        [
            format!("/v1/allocation/alloc-w1 at {alloc_at}"),
            // Kept: already this allocation's.
            "/v1/gpu_claim/0000000002 holds \"alloc-w1\"".to_owned(),
            "/v1/gpu_claim/0000000003 holds \"alloc-w1\"".to_owned(),
            // Taken: free.
            "/v1/gpu_claim/0000000008 missing".to_owned(),
            "/v1/gpu_claim/0000000009 missing".to_owned(),
        ]
    );
    assert_eq!(
        writes(&txn),
        [
            "put /v1/allocation/alloc-w1",
            "delete /v1/gpu_claim/0000000000",
            "delete /v1/gpu_claim/0000000001",
            "put /v1/gpu_claim/0000000008",
            "put /v1/gpu_claim/0000000009",
        ]
    );
    fx.commit_all(vec![regroup]);
    assert_eq!(
        fx.mirror()
            .claims
            .keys()
            .map(|gpu| gpu.get())
            .collect::<Vec<_>>(),
        [2, 3, 8, 9]
    );
}

#[test]
fn gpus_one_allocation_gives_up_can_be_taken_by_another_in_the_same_unit() {
    let mut fx = Fx::new();
    fx.running("old", &[0, 1], AllocationState::Releasing);
    let entry = fx.waiting("new", 2);
    let mut handover = place(0, &entry, &[0, 1]);
    handover.deltas.insert(
        0,
        Delta::SetAllocationState {
            id: alloc_of("old"),
            state: AllocationState::Released,
        },
    );
    let txn = fx.txn(&handover);
    let all = conditions(&txn);
    // The claims must still be the old allocation's: they are taken
    // over, not found free.
    assert!(
        all.contains(&"/v1/gpu_claim/0000000000 holds \"alloc-old\"".to_owned()),
        "{all:?}"
    );
    assert!(
        all.contains(&"/v1/gpu_claim/0000000001 holds \"alloc-old\"".to_owned()),
        "{all:?}"
    );
    let all = writes(&txn);
    assert!(
        all.contains(&"put /v1/gpu_claim/0000000000".to_owned()),
        "{all:?}"
    );
    assert!(!all.iter().any(|op| op.starts_with("delete")), "{all:?}");

    fx.commit_all(vec![handover]);
    assert_eq!(fx.mirror().claims[&GpuId::new(0)], alloc_of("new"));
    assert_eq!(fx.mirror().claims[&GpuId::new(1)], alloc_of("new"));
}

#[test]
fn reservations_and_health_records_are_put_and_deleted() {
    let mut fx = Fx::new();
    let active = reserve(fx.mirror(), "resv-1", 8, ReservationState::Active);
    let sick = health(
        ComponentRef::Gpu(GpuId::new(7)),
        HealthState::Quarantined,
        NOW,
    );
    let make = CommitUnit {
        deltas: vec![
            Delta::AddReservation(active.clone()),
            Delta::Health(sick.clone()),
        ],
        ..unit(0, DecisionKind::Reserved, Some("someone"))
    };
    let txn = fx.txn(&make);
    assert_eq!(conditions(&txn), ["/v1/reservation/resv-1 missing"]);
    assert_eq!(
        writes(&txn),
        ["put /v1/health/gpu:7", "put /v1/reservation/resv-1"]
    );
    fx.commit_all(vec![make]);
    assert_eq!(fx.mirror().snapshot.reservation(active.id()), Some(&active));
    assert_eq!(
        fx.mirror().snapshot.health().record(sick.component()),
        Some(&sick)
    );

    let consume = CommitUnit {
        deltas: vec![Delta::SetReservationState {
            id: active.id().clone(),
            state: ReservationState::Consumed,
        }],
        ..unit(0, DecisionKind::LifecycleAdvanced, None)
    };
    let txn = fx.txn(&consume);
    assert_eq!(conditions(&txn), ["/v1/reservation/resv-1 exists"]);
    fx.commit_all(vec![consume]);
    assert_eq!(
        fx.mirror()
            .snapshot
            .reservation(active.id())
            .unwrap()
            .state(),
        ReservationState::Consumed
    );

    let remove = CommitUnit {
        deltas: vec![Delta::RemoveReservation(active.id().clone())],
        ..unit(0, DecisionKind::LifecycleAdvanced, None)
    };
    assert_eq!(writes(&fx.txn(&remove)), ["delete /v1/reservation/resv-1"]);
    fx.commit_all(vec![remove]);
    assert!(fx.mirror().snapshot.reservations().is_empty());
}

#[test]
fn queue_operations_leave_the_record_as_they_leave_the_queues() {
    let mut fx = Fx::new();

    // A submission the cycle takes into its queue and tries.
    let fresh = spec("s1", "b", "low", WorkloadKind::Batch, 2, 1, NOW);
    write(
        &*fx.store,
        vec![put_record(&WorkloadRecord::submitted(fresh.clone()))],
    );
    fx.sync();
    let entry = entry_of(&fresh, &fx.queues);
    let take_in = CommitUnit {
        queue_ops: vec![
            QueueOp::Submit(entry.clone()),
            QueueOp::RecordAttempt {
                workload: wid("s1"),
                trail: ReasonTrail::new(),
                at: at(NOW + 7),
            },
        ],
        ..unit(0, DecisionKind::Pending, Some("s1"))
    };
    fx.commit_all(vec![take_in]);
    let WorkloadStatus::Pending(waiting) = &fx.record("s1").status else {
        panic!("the record is {}", fx.record("s1").status.kind());
    };
    assert_eq!(waiting.attempts, 1);
    assert_eq!(waiting.last_attempt_at, Some(at(NOW + 7)));
    assert_eq!(fx.mirror().queues.pending_count(&qid("b")), 1);

    // An admission check answers.
    let checked = CommitUnit {
        queue_ops: vec![QueueOp::SetCheck {
            workload: wid("s1"),
            check: "budget".into(),
            state: topsched_engine::topsched_core::admission::CheckState::Ready,
        }],
        ..unit(0, DecisionKind::LifecycleAdvanced, Some("s1"))
    };
    fx.commit_all(vec![checked]);
    assert!(fx.mirror().queues.pending()[&wid("s1")]
        .admission_checks
        .contains_key("budget"));

    // Started, then preempted: back to waiting with the entry it had,
    // its run counted.
    let waiting = fx.mirror().queues.pending()[&wid("s1")].clone();
    fx.commit_all(vec![
        place(0, &waiting, &[10, 11]),
        moved(1, "s1", AllocationState::FabricReady),
        moved(2, "s1", AllocationState::Bound),
        moved(3, "s1", AllocationState::Running),
    ]);
    let preempt = CommitUnit {
        deltas: vec![Delta::SetAllocationState {
            id: alloc_of("s1"),
            state: AllocationState::Releasing,
        }],
        queue_ops: vec![QueueOp::Requeue {
            workload: wid("s1"),
            at: at(NOW + 100 + HOUR),
        }],
        ..unit(0, DecisionKind::PreemptionExecuted, Some("s1"))
    };
    fx.commit_all(vec![preempt]);
    let WorkloadStatus::Pending(back) = &fx.record("s1").status else {
        panic!("the record is {}", fx.record("s1").status.kind());
    };
    assert_eq!(back.attained_gpu_ms, 2 * HOUR);
    assert_eq!(back.pending_since, at(NOW + 100 + HOUR));
    assert_eq!(back.submitted_at, waiting.submitted_at);
    assert_eq!(back.attempts, waiting.attempts);

    // Withdrawn: ended, and out of what a cycle reads.
    let withdraw = CommitUnit {
        queue_ops: vec![QueueOp::Withdraw {
            workload: wid("s1"),
        }],
        ..unit(0, DecisionKind::Withdrawn, Some("s1"))
    };
    fx.commit_all(vec![withdraw]);
    assert_eq!(fx.record("s1").status, WorkloadStatus::Ended);
    assert_eq!(fx.mirror().queues, QueueState::new());
}

#[test]
fn a_submission_refused_before_it_waited_is_ended_and_one_left_over_is_left() {
    let mut fx = Fx::new();
    for name in ["refused", "later"] {
        let fresh = spec(name, "a", "low", WorkloadKind::Batch, 1, 1, NOW);
        write(
            &*fx.store,
            vec![put_record(&WorkloadRecord::submitted(fresh))],
        );
    }
    fx.sync();

    // Refused for good, with no queue operation: the record is all
    // there is to change.
    let refused = unit(0, DecisionKind::Rejected, Some("refused"));
    let txn = fx.txn(&refused);
    assert_eq!(writes(&txn), ["put /v1/workload/refused"]);
    assert_eq!(conditions(&txn).len(), 1);
    // Its turn did not come: nothing to write, it is seen again.
    let later = unit(1, DecisionKind::Pending, Some("later"));
    assert!(fx.txn(&later).success.is_empty());

    fx.commit_all(vec![refused, later]);
    assert_eq!(fx.record("refused").status, WorkloadStatus::Ended);
    assert_eq!(fx.record("later").status, WorkloadStatus::Submitted);
    assert_eq!(
        fx.mirror().workloads.keys().collect::<Vec<_>>(),
        [&wid("later")]
    );

    // A workload that waits and is refused again stays where it is:
    // the cycle recorded an attempt, and that is what is written.
    let entry = fx.waiting("w1", 1);
    let again = CommitUnit {
        queue_ops: vec![QueueOp::RecordAttempt {
            workload: wid("w1"),
            trail: ReasonTrail::new(),
            at: at(NOW + 1),
        }],
        ..unit(0, DecisionKind::Rejected, Some("w1"))
    };
    fx.commit_all(vec![again]);
    assert_eq!(
        fx.mirror().queues.pending()[&wid("w1")].attempts,
        entry.attempts + 1
    );
}

#[test]
fn a_record_the_operations_leave_as_it_was_is_compared_and_not_written() {
    let mut fx = Fx::new();
    fx.running("w1", &[0], AllocationState::Running);
    // Quota charged and released: nothing of the workload changes, and
    // quota is not stored.
    let nothing = CommitUnit {
        queue_ops: vec![
            QueueOp::ChargeQuota {
                queue: qid("a"),
                model: H100,
                gpus: 1,
            },
            QueueOp::ReleaseQuota {
                queue: qid("a"),
                model: H100,
                gpus: 1,
            },
        ],
        ..unit(0, DecisionKind::LifecycleAdvanced, None)
    };
    let txn = fx.txn(&nothing);
    assert!(txn.success.is_empty());
    assert_eq!(txn.compares.len(), 1);
}

#[test]
fn a_unit_that_does_not_fit_the_mirror_is_refused_before_the_store_is_asked() {
    let mut fx = Fx::new();
    fx.running("w1", &[0, 1], AllocationState::Running);
    let entry = fx.waiting("w2", 2);
    let revision = fx.store.current_revision();

    let cases: Vec<(&str, CommitUnit, &str)> = vec![
        (
            "moves an allocation there is not",
            moved(0, "nobody", AllocationState::Bound),
            "there is no allocation alloc-nobody",
        ),
        (
            "moves an allocation where it cannot go",
            moved(0, "w1", AllocationState::Committed),
            "alloc-w1",
        ),
        (
            "removes an allocation there is not",
            CommitUnit {
                deltas: vec![Delta::RemoveAllocation(alloc_of("nobody"))],
                ..unit(0, DecisionKind::LifecycleAdvanced, None)
            },
            "there is no allocation",
        ),
        (
            "adds an allocation that exists",
            CommitUnit {
                deltas: vec![Delta::AddAllocation(allocation(
                    "w1",
                    &[5],
                    AllocationState::Committed,
                ))],
                ..unit(0, DecisionKind::Placed, Some("w1"))
            },
            "already exists",
        ),
        (
            "takes a GPU another allocation keeps",
            place(0, &entry, &[1, 2]),
            "GPU 1, which is claimed by allocation alloc-w1",
        ),
        (
            "touches a workload without a record",
            CommitUnit {
                queue_ops: vec![QueueOp::Withdraw {
                    workload: wid("nobody"),
                }],
                ..unit(0, DecisionKind::Withdrawn, Some("nobody"))
            },
            "workload nobody has no record",
        ),
        (
            "finishes a workload that waits",
            CommitUnit {
                queue_ops: vec![QueueOp::Finish {
                    workload: wid("w2"),
                    at: at(NOW),
                }],
                ..unit(0, DecisionKind::Released, Some("w2"))
            },
            "queue op 0 (finish w2)",
        ),
        (
            "releases more quota than is held",
            CommitUnit {
                queue_ops: vec![QueueOp::ReleaseQuota {
                    queue: qid("a"),
                    model: H100,
                    gpus: 99,
                }],
                ..unit(0, DecisionKind::Released, None)
            },
            "release-quota",
        ),
        (
            "moves a reservation there is not",
            CommitUnit {
                deltas: vec![Delta::SetReservationState {
                    id: "resv-none".parse().unwrap(),
                    state: ReservationState::Expired,
                }],
                ..unit(0, DecisionKind::LifecycleAdvanced, None)
            },
            "there is no reservation",
        ),
    ];
    for (what, unit, needle) in cases {
        let why = fx.misfit(&unit);
        assert!(why.contains(needle), "{what}: {why}");
        assert!(why.starts_with("unit 0 ("), "{what}: {why}");
        // Committed as a cycle, it is a conflict at that unit, and the
        // store is not written to.
        let output = fx.output(vec![unit]);
        let report = fx.commit(&output);
        let (seq, detail) = report.conflict.clone().expect(what);
        assert_eq!(seq, 0, "{what}");
        assert!(detail.contains(needle), "{what}: {detail}");
        assert!(
            report.committed.is_empty() && report.failure.is_none(),
            "{what}"
        );
        fx.sync();
    }
    // Only the carried state moved the store: once per cycle.
    assert_eq!(fx.store.current_revision().get(), revision.get() + 9);
    assert_same_as_fresh_load(fx.mirror(), &fx.store);
}

// ---------------------------------------------------------------------
// What the store refuses
// ---------------------------------------------------------------------

/// The store, key by key, without the leader's lease and the carried
/// state: what a refused commit must leave as it was.
fn stored(store: &MemoryStore) -> BTreeMap<String, Vec<u8>> {
    let mut all = BTreeMap::new();
    let mut after: Option<Vec<u8>> = None;
    loop {
        let page = store.range(b"/v1/", None, after.as_deref(), 1_000).unwrap();
        after = page.kvs.last().map(|kv| kv.key.clone());
        for kv in page.kvs {
            all.insert(String::from_utf8(kv.key).unwrap(), kv.value);
        }
        if !page.more {
            break;
        }
    }
    all.remove("/v1/carry/current");
    all
}

#[test]
fn a_gpu_taken_since_the_mirror_looked_is_a_conflict_and_nothing_is_written() {
    let mut fx = Fx::new();
    let entry = fx.waiting("w1", 4);
    let other = fx.waiting("w2", 1);
    // Since the mirror looked, somebody put an allocation on GPU 2.
    intrude(&fx, "intruder", &[2]);
    let before = stored(&fx.store);

    let output = fx.output(vec![
        place(0, &other, &[20]),
        place(1, &entry, &[0, 1, 2, 3]),
        moved(2, "w2", AllocationState::FabricReady),
    ]);
    let report = fx.commit(&output);

    // The unit before it committed; it did not, whole; the unit after
    // it was not tried.
    assert_eq!(
        report
            .committed
            .iter()
            .map(|(seq, _)| *seq)
            .collect::<Vec<_>>(),
        [0]
    );
    let (seq, why) = report.conflict.clone().unwrap();
    assert_eq!(seq, 1);
    assert!(
        why.contains("/v1/gpu_claim/0000000002 was to be missing"),
        "{why}"
    );
    assert!(report.failure.is_none() && !report.is_fenced());
    assert!(!report.is_complete(3));
    assert!(report.result().is_ok());
    // The carried state is still written, for what did commit.
    assert!(report.carry_committed);

    let after = stored(&fx.store);
    let changed: BTreeSet<&String> = after
        .iter()
        .filter(|(key, value)| before.get(*key) != Some(*value))
        .map(|(key, _)| key)
        .collect();
    assert_eq!(
        changed.into_iter().map(String::as_str).collect::<Vec<_>>(),
        [
            "/v1/allocation/alloc-w2",
            "/v1/gpu_claim/0000000020",
            "/v1/workload/w2"
        ],
        "only the first unit's keys"
    );
    // Not one GPU of the refused gang is claimed for it.
    for gpu in [0, 1, 3] {
        assert!(fx.store.get(&claim_key(gpu), None).unwrap().is_none());
    }
    fx.sync();
    assert_same_as_fresh_load(fx.mirror(), &fx.store);
    assert_eq!(fx.record("w1").status.kind(), "pending");
    assert_eq!(fx.record("w2").status.kind(), "running");
    // Still Committed: unit 2 was not tried.
    assert_eq!(
        fx.mirror()
            .snapshot
            .allocation(&alloc_of("w2"))
            .unwrap()
            .state(),
        AllocationState::Committed
    );
}

#[test]
fn an_allocation_or_a_workload_changed_since_is_a_conflict() {
    // The allocation.
    let mut fx = Fx::new();
    fx.running("w1", &[0, 1], AllocationState::Committed);
    let mut changed = allocation("w1", &[0, 1], AllocationState::Committed);
    changed.transition_to(AllocationState::FabricReady).unwrap();
    write(
        &*fx.store,
        vec![put(&Key::allocation(changed.id()), &changed)],
    );
    let output = fx.output(vec![moved(0, "w1", AllocationState::FabricReady)]);
    let report = fx.commit(&output);
    let (seq, why) = report.conflict.unwrap();
    assert_eq!(seq, 0);
    assert!(
        why.contains("/v1/allocation/alloc-w1 was to be unchanged since revision"),
        "{why}"
    );
    assert!(report.committed.is_empty());

    // The allocation deleted.
    let mut fx = Fx::new();
    fx.running("w1", &[0, 1], AllocationState::Released);
    write(&*fx.store, vec![delete(&Key::allocation(&alloc_of("w1")))]);
    let remove = CommitUnit {
        deltas: vec![Delta::RemoveAllocation(alloc_of("w1"))],
        ..unit(0, DecisionKind::LifecycleAdvanced, None)
    };
    let output = fx.output(vec![remove]);
    let (_, why) = fx.commit(&output).conflict.unwrap();
    assert!(why.contains("it does not exist"), "{why}");

    // The workload: withdrawn by a record written since.
    let mut fx = Fx::new();
    let entry = fx.waiting("w1", 2);
    let over = WorkloadRecord {
        spec: fx.record("w1").spec.clone(),
        status: WorkloadStatus::Ended,
    };
    write(&*fx.store, vec![put_record(&over)]);
    let before = stored(&fx.store);
    let output = fx.output(vec![place(0, &entry, &[0, 1])]);
    let report = fx.commit(&output);
    let (_, why) = report.conflict.unwrap();
    assert!(why.contains("/v1/workload/w1 was to be unchanged"), "{why}");
    // The workload that ended was not started behind its owner's back.
    assert_eq!(stored(&fx.store), before);

    // An allocation that appeared under the ID the unit adds.
    let mut fx = Fx::new();
    let entry = fx.waiting("w1", 1);
    write(
        &*fx.store,
        vec![put(
            &Key::allocation(&alloc_of("w1")),
            &allocation("w1", &[9], AllocationState::Released),
        )],
    );
    let output = fx.output(vec![place(0, &entry, &[0])]);
    let (_, why) = fx.commit(&output).conflict.unwrap();
    assert!(
        why.contains("/v1/allocation/alloc-w1 was to be missing"),
        "{why}"
    );
}

#[test]
fn a_conflict_is_counted_and_the_units_committed_too() {
    let mut fx = Fx::new();
    let first = fx.waiting("w1", 1);
    let second = fx.waiting("w2", 1);
    intrude(&fx, "intruder", &[5]);
    let output = fx.output(vec![place(0, &first, &[4]), place(1, &second, &[5])]);
    fx.commit(&output);
    let text = fx.metrics.encode_text();
    assert!(
        text.contains("topsched_units_committed_total 1\n"),
        "{text}"
    );
    assert!(text.contains("topsched_unit_conflicts_total 1\n"), "{text}");
}

#[test]
fn an_output_for_another_revision_than_the_mirrors_is_not_committed() {
    let mut fx = Fx::new();
    let entry = fx.waiting("w1", 1);
    let output = fx.output(vec![place(0, &entry, &[0])]);
    // The mirror moves on before the commit.
    write(
        &*fx.store,
        vec![Op::put(b"/v1/meta/tick".to_vec(), b"1".to_vec())],
    );
    fx.sync();
    let before = stored(&fx.store);
    let revision = fx.store.current_revision();
    let report = fx.commit(&output);
    let (seq, why) = report.conflict.unwrap();
    assert_eq!(seq, 0);
    assert!(why.contains("the output is for revision"), "{why}");
    assert!(!report.carry_committed);
    assert_eq!(fx.store.current_revision(), revision);
    assert_eq!(stored(&fx.store), before);
}

#[test]
fn a_follower_commits_nothing() {
    let mut fx = Fx::new();
    let entry = fx.waiting("w1", 1);
    let output = fx.output(vec![place(0, &entry, &[0])]);
    let mut follower = elector(&fx.store, "node-b");
    let revision = fx.store.current_revision();
    let report = commit_cycle(
        &*fx.store,
        fx.feed.mirror(),
        &mut follower,
        &output,
        &fx.metrics,
    );
    assert_eq!(report.failure, Some(EngineError::NotLeader));
    assert_eq!(report.result(), Err(EngineError::NotLeader));
    assert!(report.committed.is_empty() && report.notices.is_empty());
    assert_eq!(fx.store.current_revision(), revision);
}

/// Takes the leadership away from whoever has it, as of `now`, and
/// gives it to `node`.
fn depose(store: &Arc<MemoryStore>, node: &str, now: u64) -> Elector {
    reap(&**store, at(now)).unwrap();
    let mut successor = elector(store, node);
    assert!(successor.try_acquire(at(now)).unwrap().is_leader());
    successor
}

#[test]
fn a_deposed_leader_is_fenced_writes_nothing_and_steps_down() {
    let mut fx = Fx::new();
    let entry = fx.waiting("w1", 2);
    let epoch = fx.elector.epoch().unwrap();
    let mut output = fx.output(vec![place(0, &entry, &[0, 1])]);
    output.units[0].notices.push(Notice::ReleaseRequested {
        allocation: alloc_of("w1"),
    });

    // The leader stalls past its lease; another engine takes over.
    let successor = depose(&fx.store, "node-b", NOW + TTL);
    // It has not noticed: it believes it leads, and has its fence.
    assert!(fx.elector.state().is_leader());
    assert!(fx.elector.fence_compare().is_some());
    let before = stored(&fx.store);
    let revision = fx.store.current_revision();

    let report = fx.commit(&output);
    assert_eq!(
        report.failure,
        Some(EngineError::Fenced {
            expected_epoch: epoch
        })
    );
    assert!(report.is_fenced());
    assert!(report.committed.is_empty());
    assert!(
        report.conflict.is_none(),
        "a failed fence is not a conflict"
    );
    // Nothing was written, not the carried state either, and nothing
    // is announced.
    assert!(!report.carry_committed);
    assert!(report.notices.is_empty());
    assert_eq!(fx.store.current_revision(), revision);
    assert_eq!(stored(&fx.store), before);
    // It has stepped down, without touching the new leader's key.
    assert!(!fx.elector.state().is_leader());
    assert!(fx.elector.fence_compare().is_none());
    assert_eq!(
        fx.store.get(&leader_key(), None).unwrap().unwrap().value,
        match successor.fence_compare().unwrap().target {
            CompareTarget::Value(_, value) => value,
            other => panic!("{other:?}"),
        }
    );
    // The fence is not a conflict in the metrics either.
    assert!(fx
        .metrics
        .encode_text()
        .contains("topsched_unit_conflicts_total 0\n"));

    // The new leader commits the same decision, on its own mirror.
    let mut feed = MirrorFeed::start(fx.store.clone(), policy_ref()).unwrap();
    let mut new_leader = successor;
    let output = CycleOutput {
        revision_base: feed.mirror().snapshot.revision(),
        ..output
    };
    let report = commit_cycle(
        &*fx.store,
        feed.mirror(),
        &mut new_leader,
        &output,
        &fx.metrics,
    );
    assert!(report.is_complete(1), "{report:?}");
    feed.poll().unwrap();
    assert_same_as_fresh_load(feed.mirror(), &fx.store);
}

#[test]
fn a_leader_deposed_in_the_middle_of_a_commit_stops_where_it_is() {
    let (store, _) = bootstrapped(2, 2);
    let faulty = FaultyStore::new(store.clone());
    let mut leader = Elector::new(faulty.clone(), "node-a", LeaderConfig::default()).unwrap();
    leader.try_acquire(at(NOW)).unwrap();
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    let mirror_at = |feed: &mut MirrorFeed| {
        feed.poll().unwrap();
    };
    for name in ["w1", "w2", "w3"] {
        let job = spec(name, "a", "normal", WorkloadKind::Batch, 1, 1, NOW);
        submit_workload(&*store, feed.mirror(), job, at(NOW)).unwrap();
    }
    mirror_at(&mut feed);
    let entry = |name: &str| feed.mirror().queues.pending()[&wid(name)].clone();
    let mut units = vec![
        place(0, &entry("w1"), &[0]),
        place(1, &entry("w2"), &[1]),
        place(2, &entry("w3"), &[2]),
    ];
    for unit in &mut units {
        unit.notices.push(Notice::ReleaseRequested {
            allocation: alloc_of(unit.workload.as_ref().unwrap().as_str()),
        });
    }
    let mut carry = feed.mirror().carry.clone();
    carry.cycle_counter = 8;
    let output = CycleOutput {
        revision_base: feed.mirror().snapshot.revision(),
        units,
        records: Vec::new(),
        carry,
        metrics: CycleMetrics::default(),
        policy_fingerprint: 0,
    };

    // Between the first unit and the second, the lease runs out and
    // another engine takes the key.
    let successor = Arc::new(std::sync::Mutex::new(None));
    let slot = successor.clone();
    let shared = store.clone();
    faulty.before_txn(2, move |_| {
        *slot.lock().unwrap() = Some(depose(&shared, "node-b", NOW + TTL));
    });
    let metrics = EngineMetrics::new();
    let report = commit_cycle(&*faulty, feed.mirror(), &mut leader, &output, &metrics);

    assert_eq!(
        report
            .committed
            .iter()
            .map(|(seq, _)| *seq)
            .collect::<Vec<_>>(),
        [0]
    );
    assert!(report.is_fenced());
    assert!(!leader.state().is_leader());
    assert!(
        !report.carry_committed,
        "a deposed leader writes no carried state"
    );
    // What committed under its term stays committed, and is announced;
    // what did not, is not.
    assert_eq!(
        report.notices,
        [(
            NoticeId {
                cycle: 7,
                seq: 0,
                index: 0
            },
            Notice::ReleaseRequested {
                allocation: alloc_of("w1")
            }
        )]
    );
    mirror_at(&mut feed);
    assert_same_as_fresh_load(feed.mirror(), &store);
    assert_eq!(feed.mirror().snapshot.allocations().len(), 1);
    assert!(successor.lock().unwrap().is_some());
}

#[test]
fn a_store_that_fails_stops_the_commit_and_says_so() {
    let (store, _) = bootstrapped(2, 2);
    let faulty = FaultyStore::new(store.clone());
    let mut leader = Elector::new(faulty.clone(), "node-a", LeaderConfig::default()).unwrap();
    leader.try_acquire(at(NOW)).unwrap();
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    for name in ["w1", "w2"] {
        let job = spec(name, "a", "normal", WorkloadKind::Batch, 1, 1, NOW);
        submit_workload(&*store, feed.mirror(), job, at(NOW)).unwrap();
    }
    feed.poll().unwrap();
    let entry = |name: &str| feed.mirror().queues.pending()[&wid(name)].clone();
    let output = CycleOutput {
        revision_base: feed.mirror().snapshot.revision(),
        units: vec![place(0, &entry("w1"), &[0]), place(1, &entry("w2"), &[1])],
        records: Vec::new(),
        carry: CarryState::default(),
        metrics: CycleMetrics::default(),
        policy_fingerprint: 0,
    };
    faulty.die_at_txn(2);
    let report = commit_cycle(
        &*faulty,
        feed.mirror(),
        &mut leader,
        &output,
        &EngineMetrics::new(),
    );
    assert_eq!(report.committed.len(), 1);
    assert!(
        matches!(report.failure, Some(EngineError::Store(_))),
        "{report:?}"
    );
    assert!(report.result().is_err());
    assert!(!report.carry_committed && report.conflict.is_none());
    // It still believes it leads: a store it cannot reach has not told
    // it otherwise.
    assert!(leader.state().is_leader());
    feed.poll().unwrap();
    assert_same_as_fresh_load(feed.mirror(), &store);
}

#[test]
fn a_unit_that_writes_nothing_is_committed_only_by_a_leader() {
    let mut fx = Fx::new();
    fx.waiting("w1", 1);
    let mut warn = unit(0, DecisionKind::Pending, Some("w1"));
    warn.notices.push(Notice::Warning {
        code: "late-signal".into(),
        detail: "nobody knows alloc-x".into(),
    });
    let output = fx.output(vec![warn.clone()]);

    let revision = fx.store.current_revision();
    let report = fx.commit(&output);
    assert_eq!(
        report.committed,
        [(0, revision)],
        "no revision was made for it"
    );
    assert_eq!(report.notices.len(), 1);

    // Deposed, not even a warning is released.
    fx.sync();
    let output = fx.output(vec![warn]);
    depose(&fx.store, "node-b", NOW + TTL);
    let report = fx.commit(&output);
    assert!(report.is_fenced());
    assert!(report.committed.is_empty() && report.notices.is_empty());
}

// ---------------------------------------------------------------------
// Notices
// ---------------------------------------------------------------------

#[test]
fn notices_are_released_for_committed_units_only_in_order_with_their_ids() {
    let mut fx = Fx::new();
    let first = fx.waiting("w1", 1);
    let second = fx.waiting("w2", 1);
    let third = fx.waiting("w3", 1);
    intrude(&fx, "intruder", &[9]);
    let release = |name: &str| Notice::ReleaseRequested {
        allocation: alloc_of(name),
    };
    let warning = |detail: &str| Notice::Warning {
        code: "test".into(),
        detail: detail.into(),
    };
    let mut units = vec![
        place(0, &first, &[0]),
        place(1, &second, &[1]),
        // Refused: GPU 9 was taken.
        place(2, &third, &[9]),
        unit(3, DecisionKind::Pending, Some("w1")),
    ];
    units[0].notices = vec![release("w1"), warning("one")];
    units[1].notices = vec![warning("two")];
    units[2].notices = vec![release("w3"), warning("never")];
    units[3].notices = vec![warning("nor this")];
    let mut carry = fx.mirror().carry.clone();
    carry.cycle_counter = 42;
    let output = fx.output_with(units, carry);

    let report = fx.commit(&output);
    assert_eq!(report.conflict.as_ref().unwrap().0, 2);
    let id = |seq, index| NoticeId {
        cycle: 41,
        seq,
        index,
    };
    assert_eq!(
        report.notices,
        [
            (id(0, 0), release("w1")),
            (id(0, 1), warning("one")),
            (id(1, 0), warning("two")),
        ]
    );
    // The same output committed again by a leader that never heard of
    // the first try gives the same IDs: a receiver can tell a repeat.
    let ids: Vec<NoticeId> = report.notices.iter().map(|(id, _)| *id).collect();
    assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
}

// ---------------------------------------------------------------------
// The carried state
// ---------------------------------------------------------------------

#[test]
fn the_carried_state_is_written_after_the_last_unit_in_a_fenced_transaction_of_its_own() {
    let mut fx = Fx::new();
    fx.running("w1", &[0], AllocationState::Committed);
    let mut carry = CarryState {
        cycle_counter: 5,
        ..CarryState::default()
    };
    carry.deadlines.insert(
        alloc_of("w1"),
        (AllocationState::FabricReady, at(NOW + 5 * MINUTE)),
    );
    let output = fx.output_with(
        vec![moved(0, "w1", AllocationState::FabricReady)],
        carry.clone(),
    );
    let report = fx.commit(&output);
    assert!(report.is_complete(1));
    // One revision for the unit, one for the carried state.
    assert_eq!(report.last_revision.get(), report.committed[0].1.get() + 1);
    assert_eq!(report.last_revision, fx.store.current_revision());
    let kv = fx
        .store
        .get(&Key::carry().to_bytes(), None)
        .unwrap()
        .unwrap();
    assert_eq!(kv.mod_revision, report.last_revision);
    fx.sync();
    assert_eq!(fx.mirror().carry, carry);

    // A cycle that decided nothing still counts.
    carry.cycle_counter = 6;
    let output = fx.output_with(Vec::new(), carry.clone());
    let report = fx.commit(&output);
    assert!(report.is_complete(0));
    assert!(report.carry_committed && report.committed.is_empty());
    fx.sync();
    assert_eq!(fx.mirror().carry.cycle_counter, 6);
}

#[test]
fn after_a_conflict_the_carried_state_fits_what_committed() {
    let mut fx = Fx::new();
    fx.running("moves", &[0], AllocationState::Committed);
    fx.running("stays", &[1], AllocationState::Committed);
    fx.running("victim", &[2], AllocationState::Running);
    let entry = fx.waiting("blocked", 1);
    let later = fx.waiting("later", 1);

    // What the last cycle left.
    let t = |minutes: u64| at(NOW + minutes * MINUTE);
    let mut old = CarryState {
        cycle_counter: 10,
        ..CarryState::default()
    };
    old.deadlines
        .insert(alloc_of("moves"), (AllocationState::Committed, t(1)));
    old.deadlines
        .insert(alloc_of("stays"), (AllocationState::Committed, t(1)));
    write(&*fx.store, vec![put(&Key::carry(), &old)]);
    fx.sync();
    // GPU 9 is taken behind the mirror's back.
    intrude(&fx, "intruder", &[9]);

    // The cycle: `moves` advances; `blocked` is placed on GPU 9, which
    // will be refused; then `stays` advances, `later` is placed, and
    // `victim` is told to stop for it.
    let mut stop = unit(4, DecisionKind::PreemptionPlanned, Some("later"));
    stop.notices.push(Notice::CheckpointRequested {
        workload: wid("victim"),
        deadline: t(9),
        reason: Reason::new(ReasonCode::InsufficientCapacity),
    });
    let units = vec![
        moved(0, "moves", AllocationState::FabricReady),
        place(1, &entry, &[9]),
        moved(2, "stays", AllocationState::FabricReady),
        place(3, &later, &[5]),
        stop,
    ];
    let mut new = CarryState {
        cycle_counter: 11,
        ..CarryState::default()
    };
    new.deadlines
        .insert(alloc_of("moves"), (AllocationState::FabricReady, t(5)));
    new.deadlines
        .insert(alloc_of("stays"), (AllocationState::FabricReady, t(5)));
    new.deadlines
        .insert(alloc_of("blocked"), (AllocationState::Committed, t(2)));
    new.deadlines
        .insert(alloc_of("later"), (AllocationState::Committed, t(2)));
    new.stop_deadlines.insert(wid("victim"), t(9));
    new.requeue_on_release.insert(wid("victim"));
    let output = fx.output_with(units, new);

    let report = fx.commit(&output);
    assert_eq!(report.committed.len(), 1);
    assert_eq!(report.conflict.as_ref().unwrap().0, 1);
    assert!(report.carry_committed);
    fx.sync();
    let carry = &fx.mirror().carry;

    // The cycle ran: it counts.
    assert_eq!(carry.cycle_counter, 11);
    let mut expected = BTreeMap::new();
    // Committed: what the cycle says now.
    expected.insert(alloc_of("moves"), (AllocationState::FabricReady, t(5)));
    // Its unit did not commit: what was said before the cycle.
    expected.insert(alloc_of("stays"), (AllocationState::Committed, t(1)));
    // Never came to be: no deadline for an allocation there is not.
    assert_eq!(carry.deadlines, expected);
    // The victim was not told to stop, so it is not held to a deadline
    // it never heard of, nor put back to waiting when it ends.
    assert!(carry.stop_deadlines.is_empty(), "{carry:?}");
    assert!(carry.requeue_on_release.is_empty(), "{carry:?}");

    // And a cycle takes the store as it now is.
    let inputs = fx.mirror().cycle_inputs(Vec::new(), t(1), Epoch::new(1), 1);
    assert_eq!(inputs.inconsistencies(), Vec::new());
    assert_same_as_fresh_load(fx.mirror(), &fx.store);
}

#[test]
fn pruning_drops_what_the_cluster_no_longer_has_and_nothing_else() {
    let mut fx = Fx::new();
    fx.running("live", &[0], AllocationState::Bound);
    write(
        &*fx.store,
        put_allocation(&allocation("over", &[1], AllocationState::Released)),
    );
    let entry = fx.waiting("asks", 1);
    let mirror = fx.mirror();
    let later = at(NOW + MINUTE);

    let preemption = |requester: &PendingEntry, acked: &[&str]| {
        InFlightPreemption {
        plan: topsched_engine::topsched_core::admission::PreemptionPlan {
            domain: mirror.topology.root(),
            level: TopologyLevel::Site,
            lost_gpu_ms: 0,
            ready_by: later,
            victims: vec![topsched_engine::topsched_core::admission::preemption::Victim {
                workload: wid("live"),
                allocation: alloc_of("live"),
                queue: qid("a"),
                class_value: 200,
                gpus: 1,
                lost_gpu_ms: 0,
                checkpoint_grace: ms(MINUTE),
                cause: topsched_engine::topsched_core::admission::preemption::PreemptionCause::Priority,
            }],
        },
        requester: requester.clone(),
        deadline: later,
        acked: acked.iter().map(|name| wid(name)).collect(),
    }
    };
    let mut gone = entry.clone();
    gone.workload = wid("gone");

    let mut carry = CarryState {
        cycle_counter: 3,
        ..CarryState::default()
    };
    // Kept.
    carry
        .deadlines
        .insert(alloc_of("live"), (AllocationState::Bound, later));
    carry.terminal_since.insert(alloc_of("over"), later);
    carry
        .preemptions_in_flight
        .insert(wid("asks"), preemption(&entry, &["live", "stranger"]));
    carry.stop_deadlines.insert(wid("live"), later);
    carry.requeue_on_release.insert(wid("live"));
    // Dropped: an allocation that is gone, one that has ended, one
    // that has not; a requester nobody knows, and one filed under
    // another's name.
    carry
        .deadlines
        .insert(alloc_of("ghost"), (AllocationState::Committed, later));
    carry
        .deadlines
        .insert(alloc_of("over"), (AllocationState::Releasing, later));
    carry.terminal_since.insert(alloc_of("ghost"), later);
    carry.terminal_since.insert(alloc_of("live"), later);
    carry
        .preemptions_in_flight
        .insert(wid("gone"), preemption(&gone, &[]));
    carry
        .preemptions_in_flight
        .insert(wid("misfiled"), preemption(&entry, &[]));

    // A cycle refuses it as it is.
    let mut inputs = mirror.cycle_inputs(Vec::new(), later, Epoch::new(1), 1);
    inputs.carry = carry.clone();
    assert_eq!(inputs.inconsistencies().len(), 7);

    let dropped = prune_carry(&mut carry, &mirror.snapshot, &mirror.queues);
    // Six entries, and one acknowledgement by a workload that is no
    // victim.
    assert_eq!(dropped, 7);
    assert_eq!(
        carry.deadlines.keys().collect::<Vec<_>>(),
        [&alloc_of("live")]
    );
    assert_eq!(
        carry.terminal_since.keys().collect::<Vec<_>>(),
        [&alloc_of("over")]
    );
    assert_eq!(
        carry.preemptions_in_flight.keys().collect::<Vec<_>>(),
        [&wid("asks")]
    );
    assert_eq!(
        carry.preemptions_in_flight[&wid("asks")].acked,
        BTreeSet::from([wid("live")])
    );
    assert_eq!(carry.stop_deadlines.len(), 1);
    assert_eq!(carry.requeue_on_release.len(), 1);
    assert_eq!(carry.cycle_counter, 3);
    inputs.carry = carry.clone();
    assert_eq!(inputs.inconsistencies(), Vec::new());
    // Pruned, there is nothing more to prune.
    assert_eq!(prune_carry(&mut carry, &mirror.snapshot, &mirror.queues), 0);
}

// ---------------------------------------------------------------------
// Claims and allocations that disagree
// ---------------------------------------------------------------------

#[test]
fn claims_that_disagree_with_the_allocations_are_put_right_by_the_allocations() {
    let mut fx = Fx::new();
    fx.running("w1", &[0, 1, 2], AllocationState::Running);
    fx.running("w2", &[8], AllocationState::Running);
    // By hand: a claim deleted, one given to another allocation, one
    // left behind by an allocation that is gone, one for an allocation
    // that never was.
    write(
        &*fx.store,
        vec![
            delete(&Key::gpu_claim(GpuId::new(0))),
            put(&Key::gpu_claim(GpuId::new(1)), &alloc_of("w2")),
            put(&Key::gpu_claim(GpuId::new(20)), &alloc_of("w2")),
            // In the other format: a repair reads what is there.
            Op::put(claim_key(21), postcard(&alloc_of("ghost"))),
        ],
    );
    fx.sync();
    let gpu = GpuId::new;
    assert_eq!(
        fx.mirror().claim_mismatches(),
        [
            ClaimMismatch::Unclaimed {
                gpu: gpu(0),
                holder: alloc_of("w1")
            },
            ClaimMismatch::ClaimedByAnother {
                gpu: gpu(1),
                holder: alloc_of("w1"),
                claimant: alloc_of("w2")
            },
            ClaimMismatch::Orphan {
                gpu: gpu(20),
                claimant: alloc_of("w2")
            },
            ClaimMismatch::Orphan {
                gpu: gpu(21),
                claimant: alloc_of("ghost")
            },
        ]
    );
    assert_eq!(fx.mirror().check().len(), 4);

    let repair = repair_claims(&*fx.store, fx.feed.mirror(), &mut fx.elector).unwrap();
    assert_eq!((repair.added, repair.replaced, repair.removed), (1, 1, 2));
    assert_eq!(repair.repaired(), 4);
    assert!(repair.skipped.is_empty(), "{:?}", repair.skipped);
    fx.sync();
    assert_eq!(fx.mirror().claim_mismatches(), Vec::new());
    assert_same_as_fresh_load(fx.mirror(), &fx.store);
    assert_eq!(fx.mirror().claims.len(), 4);
    // Nothing left to repair: nothing written.
    let revision = fx.store.current_revision();
    let again = repair_claims(&*fx.store, fx.feed.mirror(), &mut fx.elector).unwrap();
    assert_eq!(again.repaired(), 0);
    assert_eq!(fx.store.current_revision(), revision);
}

#[test]
fn a_repair_leaves_what_has_changed_since_and_is_only_a_leaders() {
    let mut fx = Fx::new();
    fx.running("w1", &[0], AllocationState::Running);
    write(
        &*fx.store,
        vec![
            delete(&Key::gpu_claim(GpuId::new(0))),
            put(&Key::gpu_claim(GpuId::new(5)), &alloc_of("ghost")),
        ],
    );
    fx.sync();
    // Since the mirror looked: the allocation moved on, and the orphan
    // claim got its allocation.
    let mut released = allocation("w1", &[0], AllocationState::Running);
    released.transition_to(AllocationState::Releasing).unwrap();
    write(
        &*fx.store,
        vec![
            put(&Key::allocation(released.id()), &released),
            put(
                &Key::allocation(&alloc_of("ghost")),
                &allocation("ghost", &[5], AllocationState::Committed),
            ),
        ],
    );
    let revision = fx.store.current_revision();
    let repair = repair_claims(&*fx.store, fx.feed.mirror(), &mut fx.elector).unwrap();
    assert_eq!(repair.repaired(), 0);
    assert_eq!(repair.skipped.len(), 2, "{:?}", repair.skipped);
    assert_eq!(fx.store.current_revision(), revision);

    // A follower repairs nothing; a deposed leader is fenced.
    let mut follower = elector(&fx.store, "node-b");
    assert_eq!(
        repair_claims(&*fx.store, fx.feed.mirror(), &mut follower),
        Err(EngineError::NotLeader)
    );
    fx.sync();
    let epoch = fx.elector.epoch().unwrap();
    depose(&fx.store, "node-c", NOW + TTL);
    assert_eq!(
        repair_claims(&*fx.store, fx.feed.mirror(), &mut fx.elector),
        Err(EngineError::Fenced {
            expected_epoch: epoch
        })
    );
    assert!(!fx.elector.state().is_leader());
    assert_eq!(fx.store.current_revision().get(), revision.get() + 2);
}

// ---------------------------------------------------------------------
// Real cycles
// ---------------------------------------------------------------------

/// A scheduler runs on the mirror, cycle after cycle, on a cluster too
/// small for what is asked of it, and every output is committed by
/// [`commit_cycle`]. After every cycle the mirror that watched it must
/// show what committing the same decisions in memory gives, and what a
/// fresh load of the store gives.
#[test]
fn what_real_cycles_decide_is_what_the_store_then_holds() {
    let (store, _) = bootstrapped(2, 4);
    let mut driver = Driver::new(store.clone());
    let mut leader = elector(&store, "node-a");
    leader.try_acquire(at(NOW)).unwrap();
    driver.catch_up();
    let metrics = EngineMetrics::new();
    let (mut transactions, mut notices) = (0, 0);
    let mut last_notice: Option<NoticeId> = None;

    for cycle in 0..100 {
        let class = if cycle % 7 == 3 { "high" } else { "normal" };
        let arrivals = driver.rng.below(4) as usize;
        if arrivals > 0 {
            driver.submit_some(arrivals, class, 16);
            driver.catch_up();
        }
        let mut signals = driver.progress();
        for workload in driver.some_running(1 + (cycle % 3)) {
            signals.push(Signal::JobFinished { workload });
        }
        if cycle % 5 == 4 {
            let waiting: Vec<WorkloadId> = driver
                .mirror()
                .queues
                .pending()
                .keys()
                .take(2)
                .cloned()
                .collect();
            signals.extend(
                waiting
                    .into_iter()
                    .map(|workload| Signal::Withdraw { workload }),
            );
        }

        let before = store.current_revision();
        let (output, reference, report) = driver.engine_cycle(&mut leader, &metrics, signals);
        assert!(
            report.is_complete(output.units.len()),
            "cycle {cycle}: {report:?}"
        );
        assert_eq!(report.last_revision, store.current_revision());
        transactions += store.current_revision().get() - before.get();
        // Every notice of the output, in order, each ID once and later
        // than every ID before it.
        let expected: usize = output.units.iter().map(|unit| unit.notices.len()).sum();
        assert_eq!(report.notices.len(), expected);
        for (id, _) in &report.notices {
            assert!(last_notice < Some(*id), "{id} after {last_notice:?}");
            last_notice = Some(*id);
        }
        notices += expected;

        driver.catch_up();
        // The usage history is stored by whole decay steps: its use is
        // what is compared, not its time.
        let mirror = driver.mirror();
        assert_eq!(
            mirror.snapshot.allocations(),
            reference.snapshot.allocations()
        );
        assert_eq!(
            mirror.snapshot.reservations(),
            reference.snapshot.reservations()
        );
        assert_eq!(mirror.workloads, reference.specs, "cycle {cycle}");
        assert_eq!(mirror.queues, reference.queues, "cycle {cycle}");
        assert_eq!(mirror.quota, reference.quota, "cycle {cycle}");
        assert_eq!(mirror.carry, reference.carry, "cycle {cycle}");
        for queue in ["a", "b"] {
            assert_eq!(
                mirror.history.decayed(&qid(queue), &H100),
                reference.history.decayed(&qid(queue), &H100),
                "cycle {cycle}"
            );
        }
        assert_eq!(mirror.check(), Vec::<String>::new(), "cycle {cycle}");
        if cycle % 10 == 9 {
            assert_same_as_fresh_load(driver.mirror(), &store);
        }
    }
    assert_eq!(driver.feed.reloads(), 0);
    let by = &driver.totals.by_kind;
    println!(
        "commit under real cycles: 100 cycles, {} units in {transactions} write transactions, \
         {notices} notices; by decision: {by:?}",
        driver.totals.units
    );
    let decided = |kind: DecisionKind| by.get(&kind).copied().unwrap_or(0);
    assert!(decided(DecisionKind::Placed) + decided(DecisionKind::Backfilled) >= 50);
    assert!(decided(DecisionKind::Released) >= 30);
    assert!(decided(DecisionKind::LifecycleAdvanced) >= 80);
    assert!(decided(DecisionKind::Pending) + decided(DecisionKind::Reserved) >= 30);
    assert!(decided(DecisionKind::Withdrawn) >= 5);
    assert!(notices >= 30, "{notices}");
    let text = metrics.encode_text();
    assert!(text.contains(&format!(
        "topsched_units_committed_total {}\n",
        driver.totals.units
    )));
    assert!(text.contains("topsched_unit_conflicts_total 0\n"));
}

// ---------------------------------------------------------------------
// Cycle numbers, and units the store has no room for
// ---------------------------------------------------------------------

use topsched_engine::commit::reserve_cycle;

#[test]
fn a_cycle_number_is_in_the_store_before_any_cycle_uses_it() {
    let mut fx = Fx::new();
    fx.running("live", &[0], AllocationState::Bound);
    // What a leader that was cut short left: a counter, and a deadline
    // for an allocation that is gone.
    let mut left = CarryState {
        cycle_counter: 7,
        ..CarryState::default()
    };
    left.deadlines
        .insert(alloc_of("live"), (AllocationState::Bound, at(NOW + MINUTE)));
    left.deadlines
        .insert(alloc_of("ghost"), (AllocationState::Committed, at(NOW)));
    write(&*fx.store, vec![put(&Key::carry(), &left)]);
    fx.sync();

    let before = fx.store.current_revision();
    let (number, revision, pruned) =
        reserve_cycle(&*fx.store, fx.feed.mirror(), &mut fx.elector).unwrap();
    // Above the stored counter, written, and the carried state pruned
    // on the way.
    assert_eq!((number, pruned), (8, 1));
    assert_eq!(revision, before.checked_next().unwrap());
    fx.sync();
    assert_eq!(fx.mirror().carry.cycle_counter, 8);
    assert_eq!(
        fx.mirror().carry.deadlines.keys().collect::<Vec<_>>(),
        [&alloc_of("live")]
    );
    // Taken again, without a cycle in between, it is the next: a
    // number is given once.
    let (again, ..) = reserve_cycle(&*fx.store, fx.feed.mirror(), &mut fx.elector).unwrap();
    assert_eq!(again, 9);

    // A follower takes none; a deposed leader is fenced, and writes
    // none.
    let mut follower = elector(&fx.store, "node-b");
    assert_eq!(
        reserve_cycle(&*fx.store, fx.feed.mirror(), &mut follower),
        Err(EngineError::NotLeader)
    );
    fx.sync();
    let epoch = fx.elector.epoch().unwrap();
    depose(&fx.store, "node-c", NOW + TTL);
    let revision = fx.store.current_revision();
    assert_eq!(
        reserve_cycle(&*fx.store, fx.feed.mirror(), &mut fx.elector),
        Err(EngineError::Fenced {
            expected_epoch: epoch
        })
    );
    assert!(!fx.elector.state().is_leader());
    assert_eq!(fx.store.current_revision(), revision);
}

#[test]
fn a_unit_too_large_for_one_transaction_is_refused_whole_and_stops_nothing_else() {
    // A store that takes forty operations a transaction: a gang of
    // eight GPUs fits, one of twenty-four does not.
    let limits = topsched_engine::topsched_store::StoreLimits {
        max_txn_ops: 40,
        ..topsched_engine::topsched_store::StoreLimits::default()
    };
    let store = Arc::new(MemoryStore::new(limits).unwrap());
    let queues = vec![queue("a", 16, 32), queue("b", 16, 32)];
    // Bootstrapped key by key: no transaction of it is large.
    topsched_engine::lifecycle_driver::bootstrap(
        &*store,
        &hgx_spec(2, 2),
        &[tenant()],
        &queues,
        &classes(),
        &PolicyConfig::default(),
    )
    .unwrap();
    let mut leader = elector(&store, "node-a");
    leader.try_acquire(at(NOW)).unwrap();
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    for (name, gpus) in [("fits", 8), ("too-big", 24), ("after", 2)] {
        let job = spec(name, "a", "normal", WorkloadKind::Batch, gpus, 1, NOW);
        submit_workload(&*store, feed.mirror(), job, at(NOW)).unwrap();
    }
    feed.poll().unwrap();
    let entry = |name: &str| feed.mirror().queues.pending()[&wid(name)].clone();
    let gpus = |range: std::ops::Range<u32>| range.collect::<Vec<u32>>();
    let mut carry = feed.mirror().carry.clone();
    carry.cycle_counter += 1;
    let output = CycleOutput {
        revision_base: feed.mirror().snapshot.revision(),
        units: vec![
            place(0, &entry("fits"), &gpus(0..8)),
            place(1, &entry("too-big"), &gpus(8..32)),
            place(2, &entry("after"), &[30, 31]),
        ],
        records: Vec::new(),
        carry,
        metrics: CycleMetrics::default(),
        policy_fingerprint: 0,
    };
    // The second unit could not go through even on free GPUs: it is
    // the size that is refused, before anything else is looked at.
    let metrics = EngineMetrics::new();
    let report = commit_cycle(&*store, feed.mirror(), &mut leader, &output, &metrics);
    assert_eq!(
        report
            .committed
            .iter()
            .map(|(seq, _)| *seq)
            .collect::<Vec<_>>(),
        [0]
    );
    let (seq, why) = report.conflict.clone().unwrap();
    assert_eq!(seq, 1);
    assert!(why.contains("too large for one transaction"), "{why}");
    assert!(why.contains("exceeds the limit of 40"), "{why}");
    // Not a failure of the store, and the leader still leads: the
    // carried state is written for what did commit.
    assert_eq!(report.failure, None);
    assert!(report.carry_committed);
    assert!(leader.state().is_leader());
    feed.poll().unwrap();
    assert_same_as_fresh_load(feed.mirror(), &store);
    assert_eq!(feed.mirror().claims.len(), 8);
    assert_eq!(
        feed.mirror().records[&wid("too-big")].0.status.kind(),
        "pending"
    );
}
