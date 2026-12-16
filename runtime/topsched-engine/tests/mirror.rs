//! The mirror: loading it, keeping it current, and that the two ways
//! of getting to a revision give the same mirror.
//!
//! The equivalence at the heart of it is tested twice. Once over
//! random store transactions of every kind the mirror takes in, each
//! applied through the watch and held against a fresh load. And once
//! with real cycles: a scheduler runs on the mirror's inputs, its
//! decisions are committed to the store, and the mirror that watched
//! that must show what committing the same decisions in memory gives.

// Tests change one field of a value at a time.
#![allow(clippy::field_reassign_with_default)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use proptest::prelude::*;

use common::Rng;
use common::*;
use topsched_engine::config::{LeaderConfig, PolicyRef};
use topsched_engine::leader::{leader_key, Elector, LeaderRecord};
use topsched_engine::snapshot_feed::{
    Mirror, MirrorChange, MirrorFeed, UsageEntry, UsageRecord, WorkloadRecord, WorkloadStatus,
    LOAD_ATTEMPTS, LOAD_PAGE_SIZE, USAGE_KEY,
};
use topsched_engine::topsched_core::cycle::decisions::DecisionKind;
use topsched_engine::topsched_core::model::reservation::DomainClaim;
use topsched_engine::topsched_core::prelude::*;
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::topsched_store::mvcc::MvccState;
use topsched_engine::topsched_store::traits::RangePage;
use topsched_engine::topsched_store::txn::{Op, TxnRequest, TxnResponse};
use topsched_engine::topsched_store::watch::{WatchResponse, WatchStream};
use topsched_engine::topsched_store::{
    KeyValue, KvStore, LeaseId, MemoryStore, Result as StoreResult, StoreError,
};
use topsched_engine::EngineError;

fn none() -> Vec<String> {
    Vec::new()
}

fn mirror_error<T: std::fmt::Debug>(result: Result<T, EngineError>) -> String {
    match result {
        Err(EngineError::Mirror(why)) => why,
        other => panic!("expected a Mirror error, got {other:?}"),
    }
}

fn bootstrap_error<T: std::fmt::Debug>(result: Result<T, EngineError>) -> String {
    match result {
        Err(EngineError::Bootstrap(why)) => why,
        other => panic!("expected a Bootstrap error, got {other:?}"),
    }
}

/// A mirror of `store` and the watch that continues it.
fn watched(store: &MemoryStore) -> (Mirror, WatchStream) {
    let mirror = load(store);
    let watch = mirror.watch(store).unwrap();
    (mirror, watch)
}

/// Applies everything the watch has delivered; returns the changes,
/// one per transaction.
fn catch_up(mirror: &mut Mirror, watch: &mut WatchStream) -> Vec<MirrorChange> {
    let mut changes = Vec::new();
    while let Some(response) = watch.try_next() {
        changes.push(mirror.apply(&response.unwrap()).unwrap());
    }
    changes
}

/// Writes one transaction and applies it; returns what changed.
fn apply_one(
    store: &MemoryStore,
    mirror: &mut Mirror,
    watch: &mut WatchStream,
    ops: Vec<Op>,
) -> MirrorChange {
    let revision = write(store, ops);
    let mut changes = catch_up(mirror, watch);
    assert_eq!(changes.len(), 1, "one transaction is one response");
    let change = changes.remove(0);
    assert_eq!(change.revision, revision);
    assert_eq!(mirror.revision, revision);
    change
}

fn reservation(
    id: &str,
    workload: &str,
    mirror: &Mirror,
    gpus: u32,
    state: ReservationState,
) -> Reservation {
    Reservation::new(
        id.parse().unwrap(),
        wid(workload),
        vec![DomainClaim::new(mirror.topology.root(), gpus).unwrap()],
        at(NOW),
        at(NOW + HOUR),
        at(NOW + 2 * HOUR),
        state,
    )
    .unwrap()
}

// ---------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------

#[test]
fn a_seeded_store_loads_into_an_empty_cluster() {
    let (store, queues) = seeded(2, 2);
    let mirror = load(&store);
    assert_eq!(mirror.revision, store.current_revision());
    assert_eq!(mirror.snapshot.revision(), mirror.revision);
    assert_eq!(mirror.topology.gpu_count(), 32);
    assert!(Arc::ptr_eq(mirror.snapshot.topology(), &mirror.topology));
    assert!(mirror.snapshot.allocations().is_empty());
    assert!(mirror.snapshot.reservations().is_empty());
    assert_eq!(mirror.snapshot.free(mirror.topology.root(), &H100), 32);
    assert!(mirror.workloads.is_empty() && mirror.records.is_empty());
    assert_eq!(mirror.queues, QueueState::new());
    assert_eq!(mirror.queue_registry.queues(), &queues[..]);
    assert_eq!(mirror.queue_registry.tenants().len(), 1);
    assert_eq!(mirror.priorities.len(), 3);
    assert_eq!(mirror.policy, PolicyConfig::default());
    assert_eq!(mirror.carry, CarryState::default());
    assert_eq!(mirror.history.last_update(), Timestamp::UNIX_EPOCH);
    assert!(mirror.allocation_revs.is_empty() && mirror.claims.is_empty());
    assert!(!mirror.needs_reload);
    assert_eq!(mirror.broken(), None);
    assert_eq!(mirror.check(), none());
    // A scheduler takes its inputs.
    mirror
        .cycle_inputs(Vec::new(), at(NOW), Epoch::new(1), 7)
        .validate()
        .unwrap();
}

#[test]
fn everything_stored_is_loaded_where_it_belongs() {
    let (store, queues) = seeded(2, 2);
    let running = spec("r1", "a", "normal", WorkloadKind::Batch, 4, 1, NOW);
    let waiting = spec("p1", "b", "high", WorkloadKind::Training, 8, 1, NOW);
    let fresh = spec("s1", "a", "low", WorkloadKind::Batch, 1, 1, NOW);
    let over = spec("e1", "a", "low", WorkloadKind::Batch, 1, 1, NOW);
    let held = allocation("r1", &[0, 1, 2, 3], AllocationState::Running);
    let ended = allocation("e1", &[8], AllocationState::Released);
    let carry = CarryState {
        cycle_counter: 9,
        terminal_since: BTreeMap::from([(ended.id().clone(), at(NOW))]),
        ..CarryState::default()
    };
    let usage = UsageRecord {
        last_update: at(NOW - MINUTE),
        usage: vec![UsageEntry {
            queue: qid("a"),
            model: H100,
            gpu_ms: 4 * HOUR,
        }],
    };
    let sick = health(
        ComponentRef::Gpu(GpuId::new(31)),
        HealthState::Quarantined,
        NOW,
    );

    let mut ops = put_allocation(&held);
    ops.extend(put_allocation(&ended));
    ops.extend([
        put_record(&running_record(&running, &queues, NOW)),
        put_record(&pending_record(&waiting, &queues)),
        put_record(&WorkloadRecord::submitted(fresh.clone())),
        put_record(&WorkloadRecord {
            spec: over.clone(),
            status: WorkloadStatus::Ended,
        }),
        put(&Key::carry(), &carry),
        put(&Key::meta(USAGE_KEY).unwrap(), &usage),
        put(&Key::health(&sick.component()), &sick),
    ]);
    let revision = write(&*store, ops);
    let reservation = reservation("resv-p1", "p1", &load(&store), 8, ReservationState::Active);
    let reserved_at = write(
        &*store,
        vec![put(&Key::reservation(reservation.id()), &reservation)],
    );

    let mirror = load(&store);
    assert_eq!(mirror.revision, reserved_at);
    assert_eq!(mirror.snapshot.allocation(held.id()), Some(&held));
    assert_eq!(mirror.snapshot.allocation(ended.id()), Some(&ended));
    assert_eq!(
        mirror.snapshot.reservation(reservation.id()),
        Some(&reservation)
    );
    assert_eq!(
        mirror.allocation_revs,
        BTreeMap::from([
            (held.id().clone(), revision),
            (ended.id().clone(), revision)
        ])
    );
    // Only the allocation that holds hardware has claims.
    assert_eq!(
        mirror.claims,
        (0..4)
            .map(|gpu| (GpuId::new(gpu), held.id().clone()))
            .collect()
    );
    assert_eq!(
        mirror.snapshot.health().record(sick.component()),
        Some(&sick)
    );
    assert_eq!(
        mirror.snapshot.free(mirror.topology.root(), &H100),
        32 - 4 - 1
    );

    // Every record is kept; cycles are shown the three that live.
    assert_eq!(mirror.records.len(), 4);
    assert!(mirror
        .records
        .values()
        .all(|(_, written)| *written == revision));
    assert_eq!(
        mirror.workloads.keys().cloned().collect::<Vec<_>>(),
        [wid("p1"), wid("r1"), wid("s1")]
    );
    assert_eq!(mirror.workloads[&wid("s1")], fresh);
    assert_eq!(
        mirror.queues.pending().keys().collect::<Vec<_>>(),
        [&wid("p1")]
    );
    assert_eq!(
        mirror.queues.running().keys().collect::<Vec<_>>(),
        [&wid("r1")]
    );
    assert_eq!(mirror.queues.pending_count(&qid("b")), 1);
    assert_eq!(mirror.quota.in_use(&qid("a"), &H100), 4);
    assert_eq!(mirror.quota.in_use(&qid("b"), &H100), 0);
    assert_eq!(mirror.carry, carry);
    assert_eq!(mirror.history.last_update(), at(NOW - MINUTE));
    assert_eq!(mirror.history.decayed(&qid("a"), &H100), 4 * HOUR);
    assert_eq!(
        mirror.history.half_life(),
        mirror.policy.admission.half_life
    );
    assert_eq!(mirror.check(), none());

    let inputs = mirror.cycle_inputs(Vec::new(), at(NOW), Epoch::new(1), 7);
    assert_eq!(inputs.inconsistencies(), Vec::new());
}

#[test]
fn a_store_without_what_an_engine_needs_does_not_load() {
    // Nothing at all.
    let empty = MemoryStore::default();
    let why = bootstrap_error(Mirror::load(&empty, &policy_ref()));
    assert!(why.contains("no topology"), "{why}");

    // Two topologies.
    let (store, _) = seeded(1, 1);
    write(
        &*store,
        vec![put(&Key::topology("other").unwrap(), &hgx_spec(1, 2))],
    );
    let why = bootstrap_error(Mirror::load(&*store, &policy_ref()));
    assert!(why.contains("2 topologies"), "{why}");

    // A topology that cannot be built.
    let (store, _) = seeded(1, 1);
    write(
        &*store,
        vec![put(&Key::topology("cluster").unwrap(), &hgx_spec(0, 1))],
    );
    let why = bootstrap_error(Mirror::load(&*store, &policy_ref()));
    assert!(why.contains("topology"), "{why}");

    // No policy of the name, or of the version.
    let (store, _) = seeded(1, 1);
    for policy_ref in [
        PolicyRef {
            name: "fast".into(),
            version: 1,
        },
        PolicyRef {
            name: "default".into(),
            version: 2,
        },
    ] {
        let why = bootstrap_error(Mirror::load(&*store, &policy_ref));
        assert!(
            why.contains(&format!("{}@{}", policy_ref.name, policy_ref.version)),
            "{why}"
        );
    }
    // A policy name that is no key.
    let bad = PolicyRef {
        name: "Not A Name".into(),
        version: 1,
    };
    assert!(matches!(
        Mirror::load(&*store, &bad),
        Err(EngineError::Config(_))
    ));

    // An invalid policy.
    let mut policy = PolicyConfig::default();
    policy.max_cycle_work_units = 0;
    write(
        &*store,
        vec![put(&Key::policy("default", 1).unwrap(), &policy)],
    );
    let why = bootstrap_error(Mirror::load(&*store, &policy_ref()));
    assert!(why.contains("max_cycle_work_units"), "{why}");
}

#[test]
fn values_under_the_wrong_key_or_of_the_wrong_shape_do_not_load() {
    type Spoil = fn(&MemoryStore, &[Queue]) -> Vec<Op>;
    let cases: [(&str, Spoil, &str); 9] = [
        (
            "a policy under another's key",
            |_, _| {
                vec![put(
                    &Key::policy("fast", 3).unwrap(),
                    &PolicyConfig::default(),
                )]
            },
            "",
        ),
        (
            "an allocation under another's key",
            |_, _| {
                vec![put(
                    &Key::allocation(&aid("alloc-x")),
                    &allocation("y", &[0], AllocationState::Committed),
                )]
            },
            "alloc-y",
        ),
        (
            "bytes that are no allocation",
            |_, _| {
                vec![Op::put(
                    Key::allocation(&aid("alloc-x")).to_bytes(),
                    b"junk".to_vec(),
                )]
            },
            "alloc-x",
        ),
        (
            "a workload where an allocation belongs",
            |_, _| {
                vec![put(
                    &Key::allocation(&aid("alloc-x")),
                    &spec("x", "a", "low", WorkloadKind::Batch, 1, 1, NOW),
                )]
            },
            "alloc-x",
        ),
        (
            "two allocations on one GPU",
            |_, _| {
                vec![
                    put(
                        &Key::allocation(&aid("alloc-x")),
                        &allocation("x", &[3], AllocationState::Running),
                    ),
                    put(
                        &Key::allocation(&aid("alloc-y")),
                        &allocation("y", &[3], AllocationState::Bound),
                    ),
                ]
            },
            "",
        ),
        (
            "an allocation on a GPU the cluster does not have",
            |_, _| {
                vec![put(
                    &Key::allocation(&aid("alloc-x")),
                    &allocation("x", &[8], AllocationState::Running),
                )]
            },
            "",
        ),
        (
            "a record under another workload's key",
            |_, queues| {
                let other = spec("y", "a", "low", WorkloadKind::Batch, 1, 1, NOW);
                vec![put(
                    &Key::workload(&wid("x")),
                    &pending_record(&other, queues),
                )]
            },
            "workload y",
        ),
        (
            "a workload running in a queue that does not exist",
            |_, _| {
                let elsewhere = [queue("zz", 4, 8)];
                let runs = spec("x", "zz", "low", WorkloadKind::Batch, 1, 1, NOW);
                vec![put_record(&running_record(&runs, &elsewhere, NOW))]
            },
            "zz",
        ),
        (
            "the health of another component",
            |_, _| {
                vec![put(
                    &Key::health(&ComponentRef::Gpu(GpuId::new(1))),
                    &health(ComponentRef::Gpu(GpuId::new(2)), HealthState::Suspect, NOW),
                )]
            },
            "gpu",
        ),
    ];
    for (what, spoil, needle) in cases {
        let (store, queues) = seeded(1, 1);
        write(&*store, spoil(&store, &queues));
        let policy_ref = if what.starts_with("a policy") {
            PolicyRef {
                name: "fast".into(),
                version: 3,
            }
        } else {
            policy_ref()
        };
        let why = mirror_error(Mirror::load(&*store, &policy_ref));
        assert!(why.contains(needle), "{what}: {why}");
    }
}

#[test]
fn a_running_record_that_contradicts_itself_does_not_load() {
    type Spoil = fn(&mut PendingEntry, &mut RunningEntry);
    let cases: [(&str, Spoil); 4] = [
        ("another workload's running entry", |_, running| {
            running.workload = wid("other");
        }),
        ("another workload's pending entry", |started, _| {
            started.workload = wid("other");
        }),
        ("two queues", |_, running| running.queue = qid("b")),
        ("more borrowed than held", |_, running| {
            running.borrowed = running.gpus + 1;
        }),
    ];
    for (what, spoil) in cases {
        let (store, queues) = seeded(1, 1);
        let mut record = running_record(
            &spec("x", "a", "low", WorkloadKind::Batch, 2, 1, NOW),
            &queues,
            NOW,
        );
        if let WorkloadStatus::Running { started, running } = &mut record.status {
            spoil(started, running);
        }
        assert!(record.validate(&wid("x")).is_err(), "{what}");
        write(&*store, vec![put_record(&record)]);
        let why = mirror_error(Mirror::load(&*store, &policy_ref()));
        assert!(why.contains("/v1/workload/x"), "{what}: {why}");
    }
}

#[test]
fn more_keys_than_a_page_are_all_loaded() {
    let (store, queues) = seeded(1, 1);
    let count = 2 * LOAD_PAGE_SIZE as usize + 37;
    let mut expected = BTreeSet::new();
    for chunk in (0..count).collect::<Vec<_>>().chunks(500) {
        let ops = chunk
            .iter()
            .map(|index| {
                let waiting = spec(
                    &format!("w{index}"),
                    "a",
                    "low",
                    WorkloadKind::Batch,
                    1,
                    1,
                    NOW,
                );
                expected.insert(waiting.id().clone());
                put_record(&pending_record(&waiting, &queues))
            })
            .collect();
        write(&*store, ops);
    }
    let mirror = load(&store);
    assert_eq!(mirror.records.len(), count);
    assert_eq!(
        mirror.workloads.keys().cloned().collect::<BTreeSet<_>>(),
        expected
    );
    assert_eq!(mirror.queues.pending_count(&qid("a")), count);
    assert_eq!(mirror.check(), none());
}

/// What a test does to the store before one of a load's reads.
type RangeHook = Box<dyn FnMut(&MemoryStore) + Send>;

/// A store that lets a test get in between the reads of a load.
struct Hooked {
    inner: Arc<MemoryStore>,
    ranges: AtomicU64,
    /// Runs on the store before the nth range read, counted from one.
    on_range: Mutex<Vec<(u64, RangeHook)>>,
}

impl Hooked {
    fn new(inner: Arc<MemoryStore>) -> Self {
        Self {
            inner,
            ranges: AtomicU64::new(0),
            on_range: Mutex::new(Vec::new()),
        }
    }

    fn before_range(&self, nth: u64, hook: impl FnMut(&MemoryStore) + Send + 'static) {
        self.on_range.lock().unwrap().push((nth, Box::new(hook)));
    }
}

impl KvStore for Hooked {
    fn current_revision(&self) -> Revision {
        self.inner.current_revision()
    }
    fn compacted_revision(&self) -> Revision {
        self.inner.compacted_revision()
    }
    fn get(&self, key: &[u8], at: Option<Revision>) -> StoreResult<Option<KeyValue>> {
        self.inner.get(key, at)
    }
    fn range(
        &self,
        prefix: &[u8],
        at: Option<Revision>,
        after_key: Option<&[u8]>,
        limit: u32,
    ) -> StoreResult<RangePage> {
        let nth = self.ranges.fetch_add(1, Ordering::SeqCst) + 1;
        for (when, hook) in self.on_range.lock().unwrap().iter_mut() {
            if *when == nth {
                hook(&self.inner);
            }
        }
        self.inner.range(prefix, at, after_key, limit)
    }
    fn txn(&self, req: TxnRequest) -> StoreResult<TxnResponse> {
        self.inner.txn(req)
    }
    fn watch(&self, prefix: &[u8], from_revision: Revision) -> StoreResult<WatchStream> {
        self.inner.watch(prefix, from_revision)
    }
    fn compact(&self, revision: Revision) -> StoreResult<()> {
        self.inner.compact(revision)
    }
    fn lease_grant(&self, ttl: DurationMs, now: Timestamp) -> StoreResult<LeaseId> {
        self.inner.lease_grant(ttl, now)
    }
    fn lease_keepalive(&self, id: LeaseId, now: Timestamp) -> StoreResult<Timestamp> {
        self.inner.lease_keepalive(id, now)
    }
    fn lease_revoke(&self, id: LeaseId) -> StoreResult<()> {
        self.inner.lease_revoke(id)
    }
    fn expire_leases(&self, now: Timestamp) -> StoreResult<Vec<LeaseId>> {
        self.inner.expire_leases(now)
    }
    fn request_progress(&self) {
        self.inner.request_progress();
    }
}

#[test]
fn a_load_reads_one_revision_however_the_store_moves_meanwhile() {
    let (store, queues) = seeded(2, 2);
    let first = allocation("x", &[0, 1], AllocationState::Running);
    let x = spec("x", "a", "low", WorkloadKind::Batch, 2, 1, NOW);
    let mut ops = put_allocation(&first);
    ops.push(put_record(&running_record(&x, &queues, NOW)));
    let before = write(&*store, ops);

    // While the load is under way, at every one of its reads, somebody
    // commits another allocation with its claims and its record: a
    // load that read each kind as it then was would see the claims and
    // not the allocation, or the record and not the claims.
    let hooked = Hooked::new(store.clone());
    for nth in 1..=12 {
        let queues = queues.clone();
        hooked.before_range(nth, move |inner| {
            let name = format!("late{nth}");
            let gpu = 8 + nth as u32;
            let mut ops = put_allocation(&allocation(&name, &[gpu], AllocationState::Running));
            let late = spec(&name, "b", "low", WorkloadKind::Batch, 1, 1, NOW);
            ops.push(put_record(&running_record(&late, &queues, NOW)));
            write(inner, ops);
        });
    }
    let mut mirror = Mirror::load(&hooked, &policy_ref()).unwrap();
    assert!(hooked.ranges.load(Ordering::SeqCst) >= 8, "the hooks ran");
    assert!(store.current_revision() > before);

    // The mirror is the store as it was when the load began.
    assert_eq!(mirror.revision, before);
    assert_eq!(mirror.snapshot.allocations().len(), 1);
    assert_eq!(mirror.claims.len(), 2);
    assert_eq!(mirror.records.len(), 1);
    assert_eq!(mirror.check(), none());

    // And the watch brings the rest, without a gap or a repeat.
    let mut watch = mirror.watch(&*store).unwrap();
    let changes = catch_up(&mut mirror, &mut watch);
    assert_eq!(
        changes.len() as u64,
        store.current_revision().get() - before.get()
    );
    assert_same_as_fresh_load(&mirror, &store);
}

#[test]
fn a_load_starts_over_when_its_revision_is_compacted_away() {
    let (store, _) = seeded(1, 1);
    let hooked = Hooked::new(store.clone());
    // Once, in the middle of the first attempt.
    hooked.before_range(3, |inner| {
        write(
            inner,
            vec![Op::put(b"/v1/meta/tick".to_vec(), b"1".to_vec())],
        );
        inner.compact(inner.current_revision()).unwrap();
    });
    let mirror = Mirror::load(&hooked, &policy_ref()).unwrap();
    assert_eq!(mirror.revision, store.current_revision());
    assert_eq!(mirror.check(), none());

    // Every time: the load gives up, with the store's own error.
    let hooked = Hooked::new(store.clone());
    for nth in 1..=200 {
        hooked.before_range(nth, |inner| {
            write(
                inner,
                vec![Op::put(b"/v1/meta/tick".to_vec(), b"1".to_vec())],
            );
            inner.compact(inner.current_revision()).unwrap();
        });
    }
    let result = Mirror::load(&hooked, &policy_ref());
    assert!(
        matches!(
            result,
            Err(EngineError::Store(StoreError::Compacted { .. }))
        ),
        "{result:?}"
    );
    // It tried as often as it says, and each attempt stopped at its
    // first read.
    assert_eq!(
        hooked.ranges.load(Ordering::SeqCst),
        u64::from(LOAD_ATTEMPTS)
    );
}

// ---------------------------------------------------------------------
// Applying
// ---------------------------------------------------------------------

#[test]
fn an_allocation_is_added_moved_replaced_and_removed() {
    let (store, _) = seeded(2, 2);
    let (mut mirror, mut watch) = watched(&store);
    let root = mirror.topology.root();
    let id = aid("alloc-x");

    // New: added.
    let mut placed = allocation("x", &[0, 1, 2, 3], AllocationState::Committed);
    let change = apply_one(&store, &mut mirror, &mut watch, put_allocation(&placed));
    assert_eq!(change.events, 5);
    assert!(change.signals_relevant && change.wants_cycle());
    assert_eq!((change.released_gpus, change.new_pending), (0, 0));
    assert!(!change.health_changed && !change.needs_reload && !change.leader_changed);
    assert_eq!(mirror.snapshot.allocation(&id), Some(&placed));
    assert_eq!(mirror.snapshot.free(root, &H100), 28);
    assert_eq!(mirror.allocation_revs[&id], mirror.revision);
    assert_eq!(mirror.claims.len(), 4);
    assert_same_as_fresh_load(&mirror, &store);

    // Only the state changed: moved, through every state that holds.
    for state in [
        AllocationState::FabricReady,
        AllocationState::Bound,
        AllocationState::Running,
        AllocationState::Releasing,
    ] {
        placed.transition_to(state).unwrap();
        let change = apply_one(
            &store,
            &mut mirror,
            &mut watch,
            vec![put(&Key::allocation(&id), &placed)],
        );
        assert!(change.signals_relevant);
        assert_eq!(change.released_gpus, 0, "{state}");
        assert_eq!(mirror.snapshot.allocation(&id).unwrap().state(), state);
        assert_eq!(mirror.allocation_revs[&id], mirror.revision);
        assert_same_as_fresh_load(&mirror, &store);
    }

    // The same value written again: nothing but the key's revision.
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![put(&Key::allocation(&id), &placed)],
    );
    assert!(!change.wants_cycle(), "{change:?}");
    assert_eq!(mirror.allocation_revs[&id], mirror.revision);

    // Released: its GPUs are free, and it is still on record.
    placed.transition_to(AllocationState::Released).unwrap();
    let mut ops = vec![put(&Key::allocation(&id), &placed)];
    ops.extend((0..4).map(|gpu| delete(&Key::gpu_claim(GpuId::new(gpu)))));
    let change = apply_one(&store, &mut mirror, &mut watch, ops);
    assert_eq!(change.released_gpus, 4);
    assert_eq!(mirror.snapshot.free(root, &H100), 32);
    assert!(mirror.snapshot.allocation(&id).is_some());
    assert!(mirror.claims.is_empty());
    assert_same_as_fresh_load(&mirror, &store);

    // Deleted: removed, and its revision forgotten.
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![delete(&Key::allocation(&id))],
    );
    assert!(change.signals_relevant);
    assert_eq!(change.released_gpus, 0);
    assert!(mirror.snapshot.allocations().is_empty());
    assert!(mirror.allocation_revs.is_empty());
    assert_same_as_fresh_load(&mirror, &store);

    // Deleting what is not there is nothing: the store makes no
    // revision of it, and the watch has nothing to say.
    let revision = write(&*store, vec![delete(&Key::allocation(&id))]);
    assert_eq!(revision, mirror.revision);
    assert!(catch_up(&mut mirror, &mut watch).is_empty());
}

#[test]
fn any_other_change_to_an_allocation_removes_it_and_adds_it_again() {
    let (store, _) = seeded(2, 2);
    let (mut mirror, mut watch) = watched(&store);
    let root = mirror.topology.root();
    let id = aid("alloc-x");
    apply_one(
        &store,
        &mut mirror,
        &mut watch,
        put_allocation(&allocation("x", &[0, 1, 2, 3], AllocationState::Running)),
    );

    // Other GPUs, same state: two given up, one taken.
    let moved = allocation("x", &[2, 3, 9], AllocationState::Running);
    let mut ops = put_allocation(&moved);
    ops.extend([
        delete(&Key::gpu_claim(GpuId::new(0))),
        delete(&Key::gpu_claim(GpuId::new(1))),
    ]);
    let change = apply_one(&store, &mut mirror, &mut watch, ops);
    assert_eq!(change.released_gpus, 2);
    assert!(!change.signals_relevant, "the state did not change");
    assert_eq!(mirror.snapshot.allocation(&id), Some(&moved));
    assert_eq!(mirror.snapshot.free(root, &H100), 29);
    assert_same_as_fresh_load(&mirror, &store);

    // A state it may not move to from where it is: not a move, a
    // replacement. The store is the truth; the mirror follows it.
    let back = allocation("x", &[2, 3, 9], AllocationState::Committed);
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![put(&Key::allocation(&id), &back)],
    );
    assert!(change.signals_relevant);
    assert_eq!(mirror.snapshot.allocation(&id), Some(&back));
    assert_same_as_fresh_load(&mirror, &store);

    // The state and the GPUs at once.
    let both = allocation("x", &[20, 21], AllocationState::FabricReady);
    let mut ops = put_allocation(&both);
    ops.extend([2, 3, 9].map(|gpu| delete(&Key::gpu_claim(GpuId::new(gpu)))));
    let change = apply_one(&store, &mut mirror, &mut watch, ops);
    assert_eq!(change.released_gpus, 3);
    assert_eq!(mirror.snapshot.free(root, &H100), 30);
    assert_same_as_fresh_load(&mirror, &store);
}

#[test]
fn gpus_freed_and_taken_in_one_transaction_apply_in_any_order() {
    let (store, _) = seeded(2, 2);
    let (mut mirror, mut watch) = watched(&store);
    apply_one(
        &store,
        &mut mirror,
        &mut watch,
        put_allocation(&allocation("old", &[0, 1, 2, 3], AllocationState::Running)),
    );
    apply_one(
        &store,
        &mut mirror,
        &mut watch,
        put_allocation(&allocation("leaving", &[4, 5], AllocationState::Releasing)),
    );

    // The new allocation is written first, on GPUs that the same
    // transaction frees further down: by a delete and by a release.
    let new = allocation("new", &[0, 1, 2, 3, 4, 5], AllocationState::Committed);
    let mut ops = put_allocation(&new);
    ops.push(put(
        &Key::allocation(&aid("alloc-leaving")),
        &allocation("leaving", &[4, 5], AllocationState::Released),
    ));
    ops.push(delete(&Key::allocation(&aid("alloc-old"))));
    let change = apply_one(&store, &mut mirror, &mut watch, ops);

    assert_eq!(change.released_gpus, 6);
    assert_eq!(mirror.snapshot.allocation(new.id()), Some(&new));
    assert!(mirror.snapshot.allocation(&aid("alloc-old")).is_none());
    assert_eq!(mirror.claims.values().collect::<BTreeSet<_>>().len(), 1);
    assert_same_as_fresh_load(&mirror, &store);
}

#[test]
fn reservations_follow_the_same_pattern() {
    let (store, _) = seeded(2, 2);
    let (mut mirror, mut watch) = watched(&store);
    let root = mirror.topology.root();
    let key = Key::reservation(&"resv-x".parse().unwrap());

    let active = reservation("resv-x", "x", &mirror, 8, ReservationState::Active);
    let change = apply_one(&store, &mut mirror, &mut watch, vec![put(&key, &active)]);
    assert_eq!(change.released_gpus, 0);
    assert!(!change.wants_cycle(), "a reservation made frees nothing");
    assert_eq!(mirror.snapshot.reservation(active.id()), Some(&active));
    assert_same_as_fresh_load(&mirror, &store);

    // Another claim: replaced.
    let smaller = reservation("resv-x", "x", &mirror, 6, ReservationState::Active);
    let change = apply_one(&store, &mut mirror, &mut watch, vec![put(&key, &smaller)]);
    assert_eq!(change.released_gpus, 2);
    assert_same_as_fresh_load(&mirror, &store);

    // Only the state: moved, and what it claimed is free for others.
    let consumed = reservation("resv-x", "x", &mirror, 6, ReservationState::Consumed);
    let change = apply_one(&store, &mut mirror, &mut watch, vec![put(&key, &consumed)]);
    assert_eq!(change.released_gpus, 6);
    assert!(change.wants_cycle());
    assert_eq!(
        mirror.snapshot.available_for(root, &H100, &wid("other")),
        32
    );
    assert_same_as_fresh_load(&mirror, &store);

    // A final state cannot move: back to Active is a replacement.
    let again = reservation("resv-x", "x", &mirror, 6, ReservationState::Active);
    apply_one(&store, &mut mirror, &mut watch, vec![put(&key, &again)]);
    assert_same_as_fresh_load(&mirror, &store);

    let change = apply_one(&store, &mut mirror, &mut watch, vec![delete(&key)]);
    assert_eq!(change.released_gpus, 6);
    assert!(mirror.snapshot.reservations().is_empty());
    assert_same_as_fresh_load(&mirror, &store);
}

#[test]
fn a_health_record_is_a_health_delta_and_its_deletion_a_reload() {
    let (store, _) = seeded(2, 2);
    let (mut mirror, mut watch) = watched(&store);
    let root = mirror.topology.root();
    let gpu = ComponentRef::Gpu(GpuId::new(5));

    let sick = health(gpu, HealthState::Quarantined, NOW);
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![put(&Key::health(&gpu), &sick)],
    );
    assert!(change.health_changed && change.wants_cycle());
    assert!(!change.needs_reload && !change.signals_relevant);
    assert_eq!(mirror.snapshot.health().record(gpu), Some(&sick));
    assert_eq!(mirror.snapshot.free(root, &H100), 31);
    assert_same_as_fresh_load(&mirror, &store);

    let well = health(gpu, HealthState::Healthy, NOW + 1);
    apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![put(&Key::health(&gpu), &well)],
    );
    assert_eq!(mirror.snapshot.free(root, &H100), 32);
    assert_same_as_fresh_load(&mirror, &store);

    // There is no delta that forgets a record: load again.
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![delete(&Key::health(&gpu))],
    );
    assert!(change.health_changed && change.needs_reload);
    assert!(mirror.needs_reload);
    assert!(load(&store).snapshot.health().record(gpu).is_none());
}

#[test]
fn a_workload_record_replaces_the_workloads_queue_entry() {
    let (store, queues) = seeded(2, 2);
    let (mut mirror, mut watch) = watched(&store);
    let job = spec("x", "a", "normal", WorkloadKind::Batch, 4, 1, NOW);
    let id = wid("x");

    // Handed in.
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![put_record(&WorkloadRecord::submitted(job.clone()))],
    );
    assert_eq!(change.new_pending, 1);
    assert!(change.wants_cycle() && !change.signals_relevant);
    assert_eq!(mirror.workloads.get(&id), Some(&job));
    assert!(mirror.queues.pending().is_empty(), "the cycle takes it in");
    assert_same_as_fresh_load(&mirror, &store);

    // Taken into its queue: still waiting, nothing new.
    let mut waiting = pending_record(&job, &queues);
    let change = apply_one(&store, &mut mirror, &mut watch, vec![put_record(&waiting)]);
    assert_eq!(change.new_pending, 0);
    assert!(!change.wants_cycle());
    assert_eq!(mirror.queues.pending_count(&qid("a")), 1);
    assert_eq!(mirror.records[&id].1, mirror.revision);

    // An attempt recorded: the entry is replaced, and no cycle is
    // asked for. A full cluster writes these every cycle.
    if let WorkloadStatus::Pending(entry) = &mut waiting.status {
        entry.attempts = 3;
        entry.last_attempt_at = Some(at(NOW + 5));
    }
    let change = apply_one(&store, &mut mirror, &mut watch, vec![put_record(&waiting)]);
    assert!(!change.wants_cycle(), "{change:?}");
    assert_eq!(mirror.queues.pending()[&id].attempts, 3);
    assert_same_as_fresh_load(&mirror, &store);

    // Started: it runs, its queue is charged.
    let runs = running_record(&job, &queues, NOW + 10);
    let change = apply_one(&store, &mut mirror, &mut watch, vec![put_record(&runs)]);
    assert!(change.signals_relevant);
    assert_eq!(change.new_pending, 0);
    assert!(mirror.queues.pending().is_empty());
    assert!(mirror.queues.running().contains_key(&id));
    assert_eq!(mirror.quota.in_use(&qid("a"), &H100), 4);
    assert_same_as_fresh_load(&mirror, &store);

    // Preempted: back to waiting, which is new work, and uncharged.
    let change = apply_one(&store, &mut mirror, &mut watch, vec![put_record(&waiting)]);
    assert_eq!(change.new_pending, 1);
    assert!(change.signals_relevant);
    assert_eq!(mirror.quota.in_use(&qid("a"), &H100), 0);
    assert_same_as_fresh_load(&mirror, &store);

    // Ended: on record, and out of everything a cycle reads.
    apply_one(&store, &mut mirror, &mut watch, vec![put_record(&runs)]);
    let over = WorkloadRecord {
        spec: job.clone(),
        status: WorkloadStatus::Ended,
    };
    let change = apply_one(&store, &mut mirror, &mut watch, vec![put_record(&over)]);
    assert!(change.signals_relevant);
    assert!(mirror.workloads.is_empty());
    assert_eq!(mirror.queues, QueueState::new());
    assert_eq!(mirror.quota.in_use(&qid("a"), &H100), 0);
    assert_eq!(mirror.records.len(), 1);
    assert_same_as_fresh_load(&mirror, &store);

    // Deleted: gone from the records too.
    apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![delete(&Key::workload(&id))],
    );
    assert!(mirror.records.is_empty());
    assert_same_as_fresh_load(&mirror, &store);

    // Deleted while running: taken out of the queues and uncharged.
    apply_one(&store, &mut mirror, &mut watch, vec![put_record(&runs)]);
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![delete(&Key::workload(&id))],
    );
    assert!(change.signals_relevant);
    assert_eq!(mirror.queues, QueueState::new());
    assert_eq!(mirror.quota.in_use(&qid("a"), &H100), 0);
    assert_same_as_fresh_load(&mirror, &store);
}

#[test]
fn claims_carry_and_usage_are_replaced_and_other_keys_ignored() {
    let (store, _) = seeded(2, 2);
    let (mut mirror, mut watch) = watched(&store);

    let carry = CarryState {
        cycle_counter: 4,
        ..CarryState::default()
    };
    let usage = UsageRecord {
        last_update: at(NOW),
        usage: vec![UsageEntry {
            queue: qid("b"),
            model: H100,
            gpu_ms: 77,
        }],
    };
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![
            put(&Key::carry(), &carry),
            put(&Key::meta(USAGE_KEY).unwrap(), &usage),
            put(&Key::gpu_claim(GpuId::new(3)), &aid("alloc-x")),
            put(&Key::meta("schema-version").unwrap(), &1u16),
            // Not a key of the schema at all.
            Op::put(b"/v1/unknown_kind/x".to_vec(), b"?".to_vec()),
            Op::put(b"/v1/workload/Not An Id".to_vec(), b"?".to_vec()),
        ],
    );
    assert_eq!(change.events, 6);
    assert!(!change.wants_cycle(), "{change:?}");
    assert_eq!(mirror.carry, carry);
    assert_eq!(mirror.history.decayed(&qid("b"), &H100), 77);
    assert_eq!(mirror.history.last_update(), at(NOW));
    assert_eq!(
        mirror.claims,
        BTreeMap::from([(GpuId::new(3), aid("alloc-x"))])
    );
    // The claim has no allocation behind it: the mirror shows what is
    // stored, and its check says what is wrong with it.
    assert_eq!(mirror.check().len(), 1);
    assert_eq!(mirror.differences(&load(&store)), none());

    // Deleted: back to nothing.
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![
            delete(&Key::carry()),
            delete(&Key::meta(USAGE_KEY).unwrap()),
            delete(&Key::gpu_claim(GpuId::new(3))),
        ],
    );
    assert_eq!(change.events, 3);
    assert_eq!(mirror.carry, CarryState::default());
    assert_eq!(mirror.history.decayed(&qid("b"), &H100), 0);
    assert!(mirror.claims.is_empty());
    assert_same_as_fresh_load(&mirror, &store);
}

#[test]
fn the_leader_key_is_noted_and_changes_nothing() {
    let (store, _) = seeded(1, 1);
    let (mut mirror, mut watch) = watched(&store);
    let record = LeaderRecord {
        node_id: "node-a".into(),
        epoch: 5,
    };
    let change = apply_one(
        &store,
        &mut mirror,
        &mut watch,
        vec![Op::put(leader_key(), record.encode().unwrap())],
    );
    assert!(change.leader_changed);
    assert!(!change.wants_cycle());
    assert_same_as_fresh_load(&mirror, &store);
}

#[test]
fn a_registry_topology_or_policy_key_asks_for_a_reload() {
    type Change = fn() -> Op;
    let cases: [(&str, Change); 8] = [
        ("a queue put", || {
            put(&Key::queue(&qid("c")), &queue("c", 1, 2))
        }),
        ("a queue deleted", || delete(&Key::queue(&qid("b")))),
        ("a tenant put", || {
            put(&Key::tenant(&tenant().id), &tenant())
        }),
        ("a class put", || {
            put(&Key::priority_class(&classes()[0].name), &classes()[0])
        }),
        ("a class deleted", || {
            delete(&Key::priority_class(&classes()[0].name))
        }),
        ("the topology put", || {
            put(&Key::topology("cluster").unwrap(), &hgx_spec(1, 2))
        }),
        ("the policy put", || {
            put(
                &Key::policy("default", 1).unwrap(),
                &PolicyConfig::default(),
            )
        }),
        ("another policy put", || {
            put(&Key::policy("fast", 2).unwrap(), &PolicyConfig::default())
        }),
    ];
    for (what, op) in cases {
        let (store, _) = seeded(1, 1);
        let (mut mirror, mut watch) = watched(&store);
        // In one transaction with something the mirror does take in.
        let placed = allocation("x", &[0], AllocationState::Committed);
        let mut ops = put_allocation(&placed);
        ops.push(op());
        let change = apply_one(&store, &mut mirror, &mut watch, ops);
        assert!(change.needs_reload && change.wants_cycle(), "{what}");
        assert!(mirror.needs_reload, "{what}");
        // The rest of the transaction was applied.
        assert_eq!(
            mirror.snapshot.allocation(placed.id()),
            Some(&placed),
            "{what}"
        );
        assert_eq!(mirror.broken(), None, "{what}");
        // It stays asked for.
        let change = apply_one(
            &store,
            &mut mirror,
            &mut watch,
            vec![Op::put(b"/v1/meta/tick".to_vec(), b"1".to_vec())],
        );
        assert!(!change.needs_reload);
        assert!(mirror.needs_reload, "{what}");
    }
}

#[test]
fn a_progress_notification_moves_the_revision_and_nothing_else() {
    let (store, _) = seeded(1, 1);
    let (mut mirror, _watch) = watched(&store);
    let before = mirror.revision;
    let later = Revision::new(before.get() + 10);

    let change = mirror.apply(&WatchResponse::progress(later)).unwrap();
    assert_eq!(change, MirrorChange::none(later));
    assert!(change.is_empty() && !change.wants_cycle());
    assert_eq!(mirror.revision, later);
    assert_eq!(mirror.snapshot.revision(), later);
    assert_eq!(mirror.check(), none());

    // One that is old news is no error, and no step back.
    for old in [before, later] {
        let change = mirror.apply(&WatchResponse::progress(old)).unwrap();
        assert_eq!(change.revision, later);
        assert_eq!(mirror.revision, later);
    }
    assert_eq!(mirror.broken(), None);
}

#[test]
fn what_cannot_be_applied_breaks_the_mirror() {
    type Spoil = fn(&[Queue]) -> Vec<Op>;
    let cases: [(&str, Spoil); 7] = [
        ("bytes that are no allocation", |_| {
            vec![Op::put(
                Key::allocation(&aid("alloc-x")).to_bytes(),
                b"junk".to_vec(),
            )]
        }),
        ("an allocation under another's key", |_| {
            vec![put(
                &Key::allocation(&aid("alloc-x")),
                &allocation("y", &[9], AllocationState::Committed),
            )]
        }),
        ("an allocation on a GPU another holds", |_| {
            put_allocation(&allocation("thief", &[0], AllocationState::Committed))
        }),
        ("an allocation on a GPU the cluster does not have", |_| {
            vec![put(
                &Key::allocation(&aid("alloc-x")),
                &allocation("x", &[4_000], AllocationState::Committed),
            )]
        }),
        ("a record under another workload's key", |queues| {
            let other = spec("y", "a", "low", WorkloadKind::Batch, 1, 1, NOW);
            vec![put(
                &Key::workload(&wid("x")),
                &pending_record(&other, queues),
            )]
        }),
        ("a workload running in a queue that does not exist", |_| {
            let elsewhere = [queue("zz", 4, 8)];
            let runs = spec("x", "zz", "low", WorkloadKind::Batch, 1, 1, NOW);
            vec![put_record(&running_record(&runs, &elsewhere, NOW))]
        }),
        ("a carry that is not one", |_| {
            vec![Op::put(Key::carry().to_bytes(), json(&"carry"))]
        }),
    ];
    for (what, spoil) in cases {
        let (store, queues) = seeded(2, 2);
        write(
            &*store,
            put_allocation(&allocation("owner", &[0, 1], AllocationState::Running)),
        );
        let (mut mirror, mut watch) = watched(&store);
        let before = mirror.revision;

        write(&*store, spoil(&queues));
        let response = watch.try_next().unwrap().unwrap();
        let why = mirror_error(mirror.apply(&response));
        assert!(!why.is_empty(), "{what}");
        assert_eq!(mirror.broken(), Some(why.as_str()), "{what}");
        // It did not move on, says so when checked, and takes nothing
        // more: not the same response again, nor a good one.
        assert_eq!(mirror.revision, before, "{what}");
        assert!(
            mirror
                .check()
                .iter()
                .any(|found| found.starts_with("broken: ")),
            "{what}"
        );
        let again = mirror_error(mirror.apply(&response));
        assert!(again.contains("must be loaded again"), "{what}: {again}");
        write(
            &*store,
            vec![Op::put(b"/v1/meta/tick".to_vec(), b"1".to_vec())],
        );
        let good = watch.try_next().unwrap().unwrap();
        assert!(mirror.apply(&good).is_err(), "{what}");
    }
}

#[test]
fn events_that_are_not_later_than_the_mirror_are_refused() {
    let (store, _) = seeded(1, 1);
    let (mut mirror, mut watch) = watched(&store);
    write(
        &*store,
        put_allocation(&allocation("x", &[0], AllocationState::Committed)),
    );
    let response = watch.try_next().unwrap().unwrap();
    mirror.apply(&response).unwrap();
    // The same transaction twice would add the allocation twice.
    let why = mirror_error(mirror.apply(&response));
    assert!(why.contains("revision"), "{why}");
    assert!(mirror.broken().is_some());
}

// ---------------------------------------------------------------------
// Checking
// ---------------------------------------------------------------------

fn sound_mirror() -> (Arc<MemoryStore>, Mirror) {
    let (store, queues) = seeded(2, 2);
    let mut ops = put_allocation(&allocation("r1", &[0, 1, 2, 3], AllocationState::Running));
    ops.extend(put_allocation(&allocation(
        "r2",
        &[8, 9],
        AllocationState::Bound,
    )));
    ops.extend(put_allocation(&allocation(
        "old",
        &[20],
        AllocationState::Released,
    )));
    for (name, gpus) in [("r1", 4), ("r2", 2)] {
        let runs = spec(name, "a", "normal", WorkloadKind::Batch, gpus, 1, NOW);
        ops.push(put_record(&running_record(&runs, &queues, NOW)));
    }
    let waits = spec("p1", "b", "normal", WorkloadKind::Batch, 2, 1, NOW);
    ops.push(put_record(&pending_record(&waits, &queues)));
    write(&*store, ops);
    let mirror = load(&store);
    assert_eq!(mirror.check(), none());
    (store, mirror)
}

#[test]
fn the_check_finds_claims_that_do_not_match_the_allocations() {
    let (_, sound) = sound_mirror();
    let gpu = GpuId::new;

    let mut mirror = sound.clone();
    mirror.claims.remove(&gpu(2));
    assert_eq!(
        mirror.check(),
        ["claims: GPU 2 is held by allocation alloc-r1 and not claimed"]
    );

    let mut mirror = sound.clone();
    mirror.claims.insert(gpu(2), aid("alloc-r2"));
    assert_eq!(
        mirror.check(),
        ["claims: GPU 2 is held by allocation alloc-r1 and claimed by alloc-r2"]
    );

    // A GPU nobody holds, and the GPU of an allocation that has ended.
    for stray in [30, 20] {
        let mut mirror = sound.clone();
        mirror.claims.insert(gpu(stray), aid("alloc-old"));
        assert_eq!(
            mirror.check(),
            [format!(
                "claims: GPU {stray} is claimed by allocation alloc-old, which does not hold it"
            )]
        );
    }

    // Many findings are counted, not all spelt out.
    let mut mirror = sound.clone();
    mirror.claims.clear();
    for stray in 10..31 {
        mirror.claims.insert(gpu(stray), aid("alloc-old"));
    }
    let found = mirror.check();
    assert_eq!(found.len(), 17, "{found:?}");
    assert_eq!(found[16], "claims: and 11 more");
}

#[test]
fn the_check_finds_queues_quota_and_specs_that_do_not_follow_from_the_records() {
    let (_, sound) = sound_mirror();

    let mut mirror = sound.clone();
    mirror.queues.withdraw(&wid("p1")).unwrap();
    let found = mirror.check();
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(
        found[0].starts_with("queues: differ from a rebuild"),
        "{found:?}"
    );

    // A running entry that differs in one field.
    let mut mirror = sound.clone();
    mirror
        .queues
        .set_preemption_pending(&wid("r1"), true)
        .unwrap();
    assert!(mirror.check()[0].starts_with("queues: "));

    let mut mirror = sound.clone();
    mirror.quota.charge(&qid("a"), &H100, 1).unwrap();
    assert_eq!(
        mirror.check(),
        ["quota: differs from a recount from the queues"]
    );

    let mut mirror = sound.clone();
    mirror.workloads.remove(&wid("p1"));
    assert_eq!(
        mirror.check(),
        ["workloads: differ from the specs of the records"]
    );

    // A record that changed without its queue entry.
    let mut mirror = sound.clone();
    mirror.records.get_mut(&wid("p1")).unwrap().0.status = WorkloadStatus::Ended;
    let found = mirror.check();
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found[0].starts_with("queues: ") && found[1].starts_with("workloads: "));
}

#[test]
fn the_check_finds_revisions_out_of_step() {
    let (_, sound) = sound_mirror();

    let mut mirror = sound.clone();
    mirror.allocation_revs.remove(&aid("alloc-r2"));
    assert_eq!(
        mirror.check(),
        ["allocation revisions: allocation alloc-r2 has no key revision"]
    );

    let mut mirror = sound.clone();
    mirror
        .allocation_revs
        .insert(aid("alloc-ghost"), Revision::new(1));
    assert_eq!(mirror.check().len(), 1);

    let mut mirror = sound.clone();
    mirror.revision = Revision::new(mirror.revision.get() + 1);
    let found = mirror.check();
    assert_eq!(found.len(), 1);
    assert!(
        found[0].contains("the snapshot is at revision"),
        "{found:?}"
    );
}

#[test]
fn differences_names_each_part_that_differs() {
    let (_, sound) = sound_mirror();
    assert_eq!(sound.differences(&sound.clone()), none());

    type Change = fn(&mut Mirror);
    let cases: [(&str, Change); 8] = [
        ("revision", |m| m.revision = Revision::new(999)),
        ("workloads", |m| {
            m.workloads.clear();
        }),
        ("records", |m| {
            m.records.clear();
        }),
        ("queues", |m| {
            m.queues.withdraw(&wid("p1")).unwrap();
        }),
        ("quota", |m| m.quota.charge(&qid("b"), &H100, 1).unwrap()),
        ("carry", |m| m.carry.cycle_counter += 1),
        ("allocation revisions", |m| {
            m.allocation_revs.clear();
        }),
        ("claims", |m| {
            m.claims.clear();
        }),
    ];
    for (part, change) in cases {
        let mut other = sound.clone();
        change(&mut other);
        assert_eq!(sound.differences(&other), [part]);
        assert_eq!(other.differences(&sound), [part]);
    }
}

// ---------------------------------------------------------------------
// Cycle inputs
// ---------------------------------------------------------------------

#[test]
fn cycle_inputs_are_the_mirror_and_share_its_snapshot() {
    let (_, mirror) = sound_mirror();
    let signals = vec![Signal::Withdraw {
        workload: wid("p1"),
    }];
    let inputs = mirror.cycle_inputs(signals.clone(), at(NOW + 5), Epoch::new(9), 1234);

    assert_eq!(inputs.signals, signals);
    assert_eq!(
        (inputs.now, inputs.epoch, inputs.seed),
        (at(NOW + 5), Epoch::new(9), 1234)
    );
    assert_eq!(inputs.workloads, mirror.workloads);
    assert_eq!(inputs.queues, mirror.queues);
    assert_eq!(inputs.quota, mirror.quota);
    assert_eq!(inputs.history, mirror.history);
    assert_eq!(inputs.priorities, mirror.priorities);
    assert_eq!(inputs.queue_registry, mirror.queue_registry);
    assert_eq!(inputs.carry, mirror.carry);
    assert_eq!(inputs.inconsistencies(), Vec::new());
    // Not copied: the same allocations, the same indexes.
    assert!(Arc::ptr_eq(
        inputs.snapshot.allocations(),
        mirror.snapshot.allocations()
    ));
    assert!(Arc::ptr_eq(
        inputs.snapshot.capacity(),
        mirror.snapshot.capacity()
    ));
    assert!(Arc::ptr_eq(inputs.snapshot.topology(), &mirror.topology));
}

#[test]
fn inputs_handed_out_are_not_changed_by_what_the_mirror_applies_later() {
    let (store, mut mirror) = sound_mirror();
    let mut watch = mirror.watch(&*store).unwrap();
    let inputs = mirror.cycle_inputs(Vec::new(), at(NOW), Epoch::new(1), 1);
    let revision = inputs.snapshot.revision();
    let root = mirror.topology.root();
    let free = inputs.snapshot.free(root, &H100);

    apply_one(
        &store,
        &mut mirror,
        &mut watch,
        put_allocation(&allocation(
            "late",
            &[24, 25, 26],
            AllocationState::Committed,
        )),
    );
    assert_eq!(mirror.snapshot.free(root, &H100), free - 3);
    // The cycle that holds the inputs still sees its own revision.
    assert_eq!(inputs.snapshot.revision(), revision);
    assert_eq!(inputs.snapshot.free(root, &H100), free);
    assert!(inputs.snapshot.allocation(&aid("alloc-late")).is_none());
    assert_eq!(inputs.snapshot.check(), Vec::new());
    assert_same_as_fresh_load(&mirror, &store);
}

// ---------------------------------------------------------------------
// The feed
// ---------------------------------------------------------------------

#[test]
fn a_feed_keeps_its_mirror_current() {
    let (store, queues) = seeded(2, 2);
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    assert_eq!(feed.mirror().revision, store.current_revision());
    // Nothing happened: nothing to take in.
    let change = feed.poll().unwrap();
    assert!(change.is_empty() && !change.wants_cycle());

    // Three transactions are one poll.
    write(
        &*store,
        put_allocation(&allocation("x", &[0, 1], AllocationState::Committed)),
    );
    let job = spec("p1", "a", "normal", WorkloadKind::Batch, 2, 1, NOW);
    write(
        &*store,
        vec![put_record(&WorkloadRecord::submitted(job.clone()))],
    );
    write(&*store, vec![put_record(&pending_record(&job, &queues))]);
    let change = feed.poll().unwrap();
    assert_eq!(change.events, 5);
    assert_eq!(change.new_pending, 1);
    assert!(change.signals_relevant && !change.reloaded);
    assert_eq!(change.revision, store.current_revision());
    assert_eq!(feed.reloads(), 0);
    assert_same_as_fresh_load(feed.mirror(), &store);
}

#[test]
fn a_feed_loads_again_when_the_registries_change() {
    let (store, queues) = seeded(2, 2);
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    assert_eq!(feed.mirror().queue_registry.len(), 2);

    // A new queue, and a workload that waits in it, and more after.
    let new = queue("c", 4, 8);
    let mut all = queues.clone();
    all.push(new.clone());
    let job = spec("p1", "c", "normal", WorkloadKind::Batch, 2, 1, NOW);
    write(&*store, vec![put(&Key::queue(new.id()), &new)]);
    write(&*store, vec![put_record(&pending_record(&job, &all))]);
    write(
        &*store,
        put_allocation(&allocation("x", &[0], AllocationState::Committed)),
    );

    let change = feed.poll().unwrap();
    assert!(change.reloaded && change.wants_cycle());
    assert!(!change.needs_reload, "it has been done");
    assert_eq!(feed.reloads(), 1);
    let mirror = feed.mirror();
    assert!(!mirror.needs_reload);
    assert_eq!(mirror.queue_registry.len(), 3);
    assert_eq!(mirror.queues.pending_count(&qid("c")), 1);
    assert_eq!(mirror.revision, store.current_revision());
    assert_same_as_fresh_load(mirror, &store);

    // And it goes on watching from there, with nothing twice.
    write(
        &*store,
        put_allocation(&allocation("y", &[5], AllocationState::Committed)),
    );
    let change = feed.poll().unwrap();
    assert_eq!(change.events, 2);
    assert!(!change.reloaded);
    assert_same_as_fresh_load(feed.mirror(), &store);
}

#[test]
fn a_feed_loads_again_when_its_watch_falls_too_far_behind() {
    // A store whose watchers have room for four responses.
    let store = Arc::new(MemoryStore::from_state(MvccState::default(), 4).unwrap());
    let queues = vec![queue("a", 16, 32), queue("b", 16, 32)];
    seed(&*store, &hgx_spec(2, 2), &queues);
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();

    // Far more transactions than the watcher has room for, and the
    // history behind them compacted away.
    for gpu in 0..20 {
        write(
            &*store,
            put_allocation(&allocation(
                &format!("x{gpu}"),
                &[gpu],
                AllocationState::Running,
            )),
        );
    }
    store.compact(store.current_revision()).unwrap();

    let change = feed.poll().unwrap();
    assert!(change.reloaded, "{change:?}");
    assert_eq!(feed.reloads(), 1);
    assert_eq!(feed.mirror().snapshot.allocations().len(), 20);
    assert_eq!(feed.mirror().revision, store.current_revision());
    assert_same_as_fresh_load(feed.mirror(), &store);

    // The new watch works.
    write(
        &*store,
        put_allocation(&allocation("y", &[30], AllocationState::Running)),
    );
    let change = feed.poll().unwrap();
    assert!(!change.reloaded);
    assert_eq!(feed.mirror().snapshot.allocations().len(), 21);
}

#[test]
fn a_feed_loads_again_when_a_transaction_cannot_be_applied() {
    let (store, _) = seeded(2, 2);
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    // A record the mirror cannot take in, then put right, before the
    // feed looks: the fresh load sees only what is there now.
    write(
        &*store,
        vec![Op::put(Key::carry().to_bytes(), b"junk".to_vec())],
    );
    write(&*store, vec![put(&Key::carry(), &CarryState::default())]);
    let change = feed.poll().unwrap();
    assert!(change.reloaded);
    assert_eq!(feed.mirror().broken(), None);
    assert_same_as_fresh_load(feed.mirror(), &store);

    // Not put right: the reload fails too, with what is wrong, and the
    // feed says so every time it is asked until it is.
    write(
        &*store,
        vec![Op::put(Key::carry().to_bytes(), b"junk".to_vec())],
    );
    for _ in 0..2 {
        let why = mirror_error(feed.poll());
        assert!(why.contains("/v1/carry/current"), "{why}");
    }
    write(&*store, vec![put(&Key::carry(), &CarryState::default())]);
    assert!(feed.poll().unwrap().reloaded);
    assert_same_as_fresh_load(feed.mirror(), &store);
}

#[test]
fn a_feed_shows_the_elector_the_leader_key() {
    let (store, _) = seeded(1, 1);
    let config = LeaderConfig::default();
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    let mut a = Elector::new(store.clone(), "node-a", config.clone()).unwrap();
    let mut b = Elector::new(store.clone(), "node-b", config).unwrap();

    a.try_acquire(at(0)).unwrap();
    let change = feed
        .poll_with(|response| response.events.iter().for_each(|event| a.observe(event)))
        .unwrap();
    assert!(change.leader_changed);
    assert!(a.state().is_leader());

    // `a` stalls and `b` takes over; `a` learns it from the feed.
    topsched_engine::leader::reap(&*store, at(60_000)).unwrap();
    b.try_acquire(at(60_000)).unwrap();
    let change = feed
        .poll_with(|response| response.events.iter().for_each(|event| a.observe(event)))
        .unwrap();
    assert!(change.leader_changed);
    assert!(!a.state().is_leader());
    assert_eq!(a.last_seen().unwrap().node_id, "node-b");
    assert_same_as_fresh_load(feed.mirror(), &store);
}

#[tokio::test]
async fn a_feed_can_be_waited_on() {
    let (store, _) = seeded(1, 1);
    let mut feed = MirrorFeed::start(store.clone(), policy_ref()).unwrap();
    let writer = {
        let store = store.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            write(
                &*store,
                put_allocation(&allocation("x", &[0], AllocationState::Committed)),
            );
        })
    };
    // Nothing yet: `next` waits for the writer.
    let change = tokio::time::timeout(std::time::Duration::from_secs(20), feed.next())
        .await
        .expect("the write wakes the feed")
        .unwrap();
    writer.await.unwrap();
    assert_eq!(change.events, 2);
    assert_eq!(feed.mirror().snapshot.allocations().len(), 1);
}

// ---------------------------------------------------------------------
// Equivalence: random transactions
// ---------------------------------------------------------------------

/// What the random transactions did, for the summary.
#[derive(Default)]
struct Mix {
    cases: usize,
    transactions: usize,
    events: usize,
    kinds: BTreeMap<&'static str, usize>,
}

static MIX: Mutex<Option<Mix>> = Mutex::new(None);

/// One random transaction against the cluster as `truth` shows it.
/// Returns its kind and its operations; `None` if the kind drawn has
/// nothing to work on.
fn random_txn(
    rng: &mut Rng,
    truth: &Mirror,
    queues: &[Queue],
    next_id: &mut u32,
) -> Option<(&'static str, Vec<Op>)> {
    let gpus = truth.topology.gpu_count() as u32;
    let held: BTreeSet<GpuId> = truth
        .snapshot
        .allocations()
        .values()
        .filter(|found| !found.state().is_terminal())
        .flat_map(|found| found.gpus())
        .collect();
    let free: Vec<u32> = (0..gpus)
        .filter(|gpu| !held.contains(&GpuId::new(*gpu)))
        .collect();
    let some_free = |rng: &mut Rng, most: u32| -> Vec<u32> {
        let mut pool = free.clone();
        let count = (1 + rng.below(most)).min(pool.len() as u32);
        (0..count)
            .map(|_| pool.swap_remove(rng.below(pool.len() as u32) as usize))
            .collect()
    };
    let live: Vec<&Allocation> = truth
        .snapshot
        .allocations()
        .values()
        .filter(|found| !found.state().is_terminal())
        .collect();
    let any: Vec<&Allocation> = truth.snapshot.allocations().values().collect();
    let mut fresh = |prefix: &str| {
        *next_id += 1;
        format!("{prefix}{next_id}")
    };
    let record_of = |name: &str, gpus: u32| {
        let queue = ["a", "b"][name.len() % 2];
        running_record(
            &spec(name, queue, "normal", WorkloadKind::Batch, gpus, 1, NOW),
            queues,
            NOW,
        )
    };
    let unclaim = |gpus: Vec<GpuId>| gpus.into_iter().map(|gpu| delete(&Key::gpu_claim(gpu)));

    Some(match rng.below(16) {
        0 | 1 => {
            if free.is_empty() {
                return None;
            }
            let name = fresh("w");
            let on = some_free(rng, 6);
            let mut ops = put_allocation(&allocation(&name, &on, AllocationState::Committed));
            ops.push(put_record(&record_of(&name, on.len() as u32)));
            ("place", ops)
        }
        2 | 3 => {
            // Any state it may move to from where it is.
            let found = *live.get(rng.below(live.len().max(1) as u32) as usize)?;
            let next: Vec<AllocationState> = AllocationState::ALL
                .into_iter()
                .filter(|next| found.state().can_transition_to(*next))
                .collect();
            let state = rng.pick(&next);
            let mut moved = found.clone();
            moved.transition_to(state).unwrap();
            let mut ops = vec![put(&Key::allocation(found.id()), &moved)];
            if state.is_terminal() {
                ops.extend(unclaim(found.gpus()));
                ops.push(if rng.chance(50) {
                    delete(&Key::workload(found.workload()))
                } else {
                    let mut record = truth.records[found.workload()].0.clone();
                    record.status = WorkloadStatus::Ended;
                    put_record(&record)
                });
            }
            ("move", ops)
        }
        4 => {
            let found = *any.get(rng.below(any.len().max(1) as u32) as usize)?;
            let mut ops = vec![delete(&Key::allocation(found.id()))];
            if !found.state().is_terminal() {
                ops.extend(unclaim(found.gpus()));
                ops.push(delete(&Key::workload(found.workload())));
            }
            ("remove", ops)
        }
        5 => {
            // One allocation ends, by release or by deletion, and
            // another takes its GPUs in the same transaction. The new
            // one is written first.
            let found = *live.get(rng.below(live.len().max(1) as u32) as usize)?;
            let name = fresh("w");
            let on: Vec<u32> = found.gpus().iter().map(|gpu| gpu.get()).collect();
            let new = allocation(&name, &on, AllocationState::Committed);
            let mut ops = vec![put(&Key::allocation(new.id()), &new)];
            ops.extend(
                on.iter()
                    .map(|gpu| put(&Key::gpu_claim(GpuId::new(*gpu)), new.id())),
            );
            ops.push(put_record(&record_of(&name, on.len() as u32)));
            let releasable = found.state().can_transition_to(AllocationState::Released);
            if releasable && rng.chance(50) {
                let mut over = found.clone();
                over.transition_to(AllocationState::Released).unwrap();
                ops.push(put(&Key::allocation(found.id()), &over));
            } else {
                ops.push(delete(&Key::allocation(found.id())));
            }
            ops.push(delete(&Key::workload(found.workload())));
            ("hand over", ops)
        }
        6 => {
            // The same allocation on other GPUs: one given up, some
            // taken.
            let found = *live.get(rng.below(live.len().max(1) as u32) as usize)?;
            let mut on: Vec<u32> = found.gpus().iter().map(|gpu| gpu.get()).collect();
            let given_up = on.swap_remove(rng.below(on.len() as u32) as usize);
            if !free.is_empty() {
                on.extend(some_free(rng, 2));
            }
            if on.is_empty() {
                return None;
            }
            let name = found.workload().to_string();
            let changed = allocation(&name, &on, found.state());
            let mut ops = put_allocation(&changed);
            ops.push(delete(&Key::gpu_claim(GpuId::new(given_up))));
            ("regroup", ops)
        }
        7 => {
            // A state it may not move to: back to Committed.
            let found = *live.iter().find(|found| {
                !found.state().can_transition_to(AllocationState::Committed)
                    && found.state() != AllocationState::Committed
            })?;
            let on: Vec<u32> = found.gpus().iter().map(|gpu| gpu.get()).collect();
            let name = found.workload().to_string();
            let back = allocation(&name, &on, AllocationState::Committed);
            ("set back", vec![put(&Key::allocation(found.id()), &back)])
        }
        8 | 9 => {
            let component = if rng.chance(70) {
                ComponentRef::Gpu(GpuId::new(rng.below(gpus)))
            } else {
                ComponentRef::Node(NodeId::new(rng.below(gpus / 8)))
            };
            let state = rng.pick(&HealthState::ALL);
            let record = health(component, state, NOW + u64::from(rng.below(1_000)));
            ("health", vec![put(&Key::health(&component), &record)])
        }
        10 => {
            let name = fresh("p");
            let job = spec(
                &name,
                rng.pick(&["a", "b"]),
                "low",
                WorkloadKind::Batch,
                1 + rng.below(4),
                1,
                NOW,
            );
            let record = if rng.chance(50) {
                WorkloadRecord::submitted(job)
            } else {
                pending_record(&job, queues)
            };
            ("submit", vec![put_record(&record)])
        }
        11 => {
            // A waiting workload's record written again, or withdrawn.
            let (id, (record, _)) = truth
                .records
                .iter()
                .find(|(_, (record, _))| record.status.is_waiting())?;
            if rng.chance(30) {
                ("withdraw", vec![delete(&Key::workload(id))])
            } else {
                let mut again = pending_record(&record.spec, queues);
                if let WorkloadStatus::Pending(entry) = &mut again.status {
                    entry.attempts = rng.below(50);
                }
                ("attempt", vec![put_record(&again)])
            }
        }
        12 => {
            let existing: Vec<&Reservation> = truth.snapshot.reservations().values().collect();
            match existing.get(rng.below(existing.len() as u32 + 1) as usize) {
                None => {
                    let made = reservation(
                        &fresh("resv"),
                        "someone",
                        truth,
                        1 + rng.below(4),
                        ReservationState::Active,
                    );
                    ("reserve", vec![put(&Key::reservation(made.id()), &made)])
                }
                Some(found) if rng.chance(40) => {
                    ("unreserve", vec![delete(&Key::reservation(found.id()))])
                }
                Some(found) => {
                    let state = rng.pick(&ReservationState::ALL);
                    let name = found.id().to_string();
                    let changed = reservation(&name, "someone", truth, found.total_gpus(), state);
                    (
                        "reservation state",
                        vec![put(&Key::reservation(found.id()), &changed)],
                    )
                }
            }
        }
        13 => {
            let carry = CarryState {
                cycle_counter: rng.next(),
                stop_deadlines: BTreeMap::from([(wid("someone"), at(rng.next() >> 20))]),
                ..CarryState::default()
            };
            ("carry", vec![put(&Key::carry(), &carry)])
        }
        14 => {
            let mut used = Vec::new();
            for queue in ["a", "b"] {
                if rng.chance(70) {
                    used.push(UsageEntry {
                        queue: qid(queue),
                        model: H100,
                        gpu_ms: 1 + (rng.next() >> 30),
                    });
                }
            }
            let usage = UsageRecord {
                last_update: at(NOW + u64::from(rng.below(HOUR as u32))),
                usage: used,
            };
            let key = Key::meta(USAGE_KEY).unwrap();
            if rng.chance(15) {
                ("usage", vec![delete(&key)])
            } else {
                ("usage", vec![put(&key, &usage)])
            }
        }
        _ => {
            let record = LeaderRecord {
                node_id: "node-a".into(),
                epoch: rng.next(),
            };
            (
                "elsewhere",
                vec![
                    Op::put(leader_key(), record.encode().unwrap()),
                    Op::put(b"/v1/meta/tick".to_vec(), rng.next().to_string()),
                ],
            )
        }
    })
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 150,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// However the store got to a revision, the mirror that watched it
    /// get there is the mirror a fresh load gives: after every
    /// transaction, of every kind, in any order.
    #[test]
    fn a_watched_mirror_is_a_freshly_loaded_one(seed in any::<u64>(), steps in 20usize..60) {
        let (store, queues) = seeded(1, 4);
        let (mut mirror, mut watch) = watched(&store);
        let mut rng = Rng(seed | 1);
        let mut next_id = 0;
        let mut mix = Mix { cases: 1, ..Mix::default() };

        for step in 0..steps {
            // The truth to draw the next transaction from is a load,
            // not the mirror under test.
            let truth = load(&store);
            let Some((kind, ops)) = random_txn(&mut rng, &truth, &queues, &mut next_id) else {
                continue;
            };
            let before = store.current_revision();
            let revision = write(&*store, ops);
            let changes = catch_up(&mut mirror, &mut watch);
            if revision == before {
                // It deleted what was not there: no revision, no event.
                prop_assert!(changes.is_empty());
                continue;
            }
            prop_assert_eq!(changes.len(), 1, "step {}: {}", step, kind);
            mix.transactions += 1;
            mix.events += changes[0].events;
            *mix.kinds.entry(kind).or_default() += 1;

            let fresh = load(&store);
            prop_assert_eq!(mirror.revision, revision);
            prop_assert_eq!(mirror.differences(&fresh), none(), "step {}: {}", step, kind);
            prop_assert_eq!(mirror.check(), none(), "step {}: {}", step, kind);
            prop_assert_eq!(fresh.check(), none(), "step {}: {} (the load)", step, kind);
            // A cycle reads the same from both.
            let (watched, loaded) = (
                mirror.cycle_inputs(Vec::new(), at(NOW), Epoch::new(1), 1),
                fresh.cycle_inputs(Vec::new(), at(NOW), Epoch::new(1), 1),
            );
            prop_assert_eq!(watched.inconsistencies(), loaded.inconsistencies());
            let root = mirror.topology.root();
            prop_assert_eq!(
                watched.snapshot.free(root, &H100),
                loaded.snapshot.free(root, &H100)
            );
        }

        let mut guard = MIX.lock().unwrap();
        let total = guard.get_or_insert_with(Mix::default);
        total.cases += mix.cases;
        total.transactions += mix.transactions;
        total.events += mix.events;
        for (kind, count) in mix.kinds {
            *total.kinds.entry(kind).or_default() += count;
        }
    }
}

/// The property above, run once more and measured: it must have
/// exercised every kind of transaction.
#[test]
fn the_random_transactions_cover_every_kind() {
    a_watched_mirror_is_a_freshly_loaded_one();
    let guard = MIX.lock().unwrap();
    let mix = guard.as_ref().expect("the property ran");
    println!(
        "mirror equivalence: {} histories, {} transactions, {} events, each held against a \
         fresh load; by kind: {:?}",
        mix.cases, mix.transactions, mix.events, mix.kinds
    );
    assert!(mix.cases >= 150);
    assert!(mix.transactions >= 4_000, "{}", mix.transactions);
    for kind in [
        "place",
        "move",
        "remove",
        "hand over",
        "regroup",
        "set back",
        "health",
        "submit",
        "withdraw",
        "attempt",
        "reserve",
        "unreserve",
        "reservation state",
        "carry",
        "usage",
        "elsewhere",
    ] {
        let count = mix.kinds.get(kind).copied().unwrap_or(0);
        assert!(count >= 20, "only {count} transactions of kind {kind:?}");
    }
}

// ---------------------------------------------------------------------
// Equivalence: real cycles
// ---------------------------------------------------------------------

/// A scheduler runs on the mirror's inputs, cycle after cycle, on a
/// cluster that is too small for what is asked of it. Every decision
/// is committed to the store, and after every cycle the mirror that
/// watched it must show what committing the same decisions in memory
/// gives; every few cycles it is also held against a fresh load.
#[test]
fn a_mirror_follows_what_real_cycles_commit() {
    let (store, _) = seeded(2, 4);
    let mut driver = Driver::new(store.clone());
    let mut finished = 0;
    let mut withdrawn = 0;

    for cycle in 0..80 {
        // Work arrives: mostly normal, now and then something that
        // may preempt.
        let class = if cycle % 7 == 3 { "high" } else { "normal" };
        let arrivals = driver.rng.below(4) as usize;
        if arrivals > 0 {
            driver.submit_some(arrivals, class, 16);
            let change = driver.catch_up();
            assert_eq!(change.new_pending as usize, arrivals);
        }
        // The world moves on: allocations progress, some jobs finish,
        // some of those waiting are withdrawn.
        let mut signals = driver.progress();
        for workload in driver.some_running(1 + (cycle % 3)) {
            signals.push(Signal::JobFinished { workload });
            finished += 1;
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
            for workload in waiting {
                signals.push(Signal::Withdraw { workload });
                withdrawn += 1;
            }
        }
        driver.step(signals);
        assert_eq!(driver.mirror().check(), none(), "cycle {cycle}");
        if cycle % 8 == 7 {
            assert_same_as_fresh_load(driver.mirror(), &store);
        }
    }
    assert_same_as_fresh_load(driver.mirror(), &store);
    assert_eq!(driver.feed.reloads(), 0, "the watch alone kept it current");

    let totals = &driver.totals;
    println!(
        "mirror under real cycles: 80 cycles, {} units in {} transactions of {} operations, \
         {} events applied; {finished} finish signals, {withdrawn} withdrawals; by decision: {:?}",
        totals.units, totals.transactions, totals.ops, driver.events, totals.by_kind
    );
    // The cycles did what the test is about.
    let decided = |kind: DecisionKind| totals.by_kind.get(&kind).copied().unwrap_or(0);
    assert!(decided(DecisionKind::Placed) + decided(DecisionKind::Backfilled) >= 40);
    assert!(decided(DecisionKind::Released) >= 20);
    assert!(decided(DecisionKind::LifecycleAdvanced) >= 60);
    assert!(decided(DecisionKind::Pending) + decided(DecisionKind::Reserved) >= 20);
    assert!(driver.events >= 1_000, "{}", driver.events);
}
