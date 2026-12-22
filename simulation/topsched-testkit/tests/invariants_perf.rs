//! Performance: the standard sets on a large cluster.
//!
//! The state is that of eighty scalable units of HGX nodes — 20 480
//! GPUs — on which 2 000 gangs of eight GPUs run, each on a node of
//! its own: 16 000 GPUs held, 2 000 allocations, 2 000 workload
//! records and 16 000 claims in the store. The records are written to
//! the store as the scheduler writes them and the state is what an
//! engine reads back from it, so the two subjects describe one
//! cluster.
//!
//! In release mode the standard set of a [`StateSubject`] must run in
//! under 50 ms and that of a [`StoreSubject`] — reading the store
//! included, which is most of it — in under 200 ms. Unoptimised, the
//! limits are a hundred times that: the measure is taken, and what is
//! asserted is that nothing is out of all proportion.
//!
//! Each set is run fifteen times and the fastest run is what is held
//! to the limit: a run can only be slowed by whatever else the machine
//! is doing, never sped up, so the fastest is the nearest to what the
//! set costs. The median is printed beside it.
//!
//! ```text
//! cargo test --release -p topsched-testkit --test invariants_perf -- --nocapture
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use topsched_testkit::invariants::{report, InvariantSet, StateSubject, StoreSubject};
use topsched_testkit::topsched_core::admission::{PendingEntry, RunningEntry};
use topsched_testkit::topsched_core::model::allocation::{
    Allocation, AllocationState, PartitionClaim, RankAssignment,
};
use topsched_testkit::topsched_core::model::ids::{
    AllocationId, Attempt, DurationMs, Epoch, GpuId, NodeId, Timestamp,
};
use topsched_testkit::topsched_runtime::embedded::SteppedRuntime;
use topsched_testkit::topsched_runtime::engine::{
    EngineConfig, Mirror, WorkloadRecord, WorkloadStatus,
};
use topsched_testkit::topsched_runtime::store::{AnyCodec, Key, KvStore, MemoryStore, TypedStore};
use topsched_testkit::topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, WorkloadFactory,
};

const GPUS: usize = 20_480;
const ALLOCATIONS: usize = 2_000;
/// The GPUs of a gang: those of one node.
const GANG: u32 = 8;
/// How often each set is run; the fastest run is what is held to the
/// limit.
const RUNS: usize = 15;

/// The limits of the state set and of the store set.
fn limits() -> (Duration, Duration) {
    let (state, store) = (Duration::from_millis(50), Duration::from_millis(200));
    if cfg!(debug_assertions) {
        (state * 100, store * 100)
    } else {
        (state, store)
    }
}

/// A store with the large cluster and 2 000 gangs running on it, and
/// the state an engine reads from it.
fn large() -> (std::sync::Arc<MemoryStore>, Mirror) {
    let bundle = BootstrapBundle::standard(ClusterPreset::HgxLarge);
    let mut factory = WorkloadFactory::new(&bundle, 20_480);
    // The runtime is only asked to bootstrap the store: no cycle runs.
    let runtime = SteppedRuntime::new(bundle.clone(), EngineConfig::default(), None).unwrap();
    let store = runtime.store().clone();
    let empty = runtime.engine().mirror();
    let topology = empty.topology.clone();
    assert_eq!(topology.gpu_count(), GPUS);

    let mut nodes: BTreeMap<NodeId, Vec<GpuId>> = BTreeMap::new();
    for gpu in topology.gpus() {
        nodes.entry(gpu.node).or_default().push(gpu.id);
    }
    let mut nodes = nodes.into_values();
    let model = ClusterPreset::HgxLarge.gpu_model();
    let models = BTreeSet::from([model.clone()]);
    let typed = TypedStore::new(store.clone(), AnyCodec::default());
    let now = Timestamp::from_millis(60_000);
    factory.at(now);

    // Every queue runs what it is guaranteed, the queues in turn,
    // until 2 000 gangs run: nobody borrows.
    let mut made = 0;
    'queues: for queue in &bundle.queues {
        factory.use_queue(queue.id().as_str()).unwrap();
        let guaranteed = queue.quota().guaranteed_for(&model);
        for _ in 0..guaranteed / GANG {
            if made == ALLOCATIONS {
                break 'queues;
            }
            let workload = factory.training(GANG, GANG, 1, None).unwrap();
            let gpus = nodes.next().expect("a node for every gang");
            assert_eq!(gpus.len(), GANG as usize);
            let domain = topology.gpu(gpus[0]).unwrap().nvlink_domain;
            let ranks = (0_u32..)
                .zip(&gpus)
                .map(|(rank, gpu)| RankAssignment {
                    rank,
                    role: workload.role_sets()[0].name().to_owned(),
                    gpu: *gpu,
                    nic: None,
                })
                .collect();
            let allocation = Allocation::new(
                AllocationId::new(format!("{}-c1", workload.id())).unwrap(),
                workload.id().clone(),
                Attempt::new(1),
                Epoch::new(1),
                ranks,
                vec![PartitionClaim::new(domain, gpus.clone()).unwrap()],
                None,
                Vec::new(),
                Vec::new(),
                AllocationState::Running,
            )
            .unwrap();
            let started = PendingEntry::from_workload(
                &workload,
                &empty.priorities,
                &empty.queue_registry,
                &models,
            )
            .unwrap();
            let running = RunningEntry {
                workload: workload.id().clone(),
                allocation: allocation.id().clone(),
                queue: started.queue.clone(),
                class_value: started.class_value,
                preemptible: started.preemptible,
                can_be_reclaimed_from: false,
                model: model.clone(),
                gpus: GANG,
                borrowed: 0,
                started_at: now,
                expected_end: None,
                last_checkpoint_at: None,
                checkpoint_grace: DurationMs::from_millis(1_000),
                preemption_pending: false,
            };
            let record = WorkloadRecord {
                spec: workload.clone(),
                status: WorkloadStatus::Running { started, running },
            };
            typed
                .put_typed(&Key::workload(workload.id()), &record, None)
                .unwrap();
            typed
                .put_typed(&Key::allocation(allocation.id()), &allocation, None)
                .unwrap();
            for gpu in gpus {
                typed
                    .put_typed(&Key::gpu_claim(gpu), allocation.id(), None)
                    .unwrap();
            }
            made += 1;
        }
    }
    assert_eq!(made, ALLOCATIONS, "the guarantees have room for the gangs");
    let mirror = Mirror::load(&*store, &EngineConfig::default().policy).unwrap();
    assert_eq!(mirror.snapshot.allocations().len(), ALLOCATIONS);
    assert_eq!(mirror.queues.running().len(), ALLOCATIONS);
    assert!(mirror.check().is_empty(), "{:?}", mirror.check());
    (store, mirror)
}

/// The median and the least of `RUNS` runs of `run`.
fn measure(mut run: impl FnMut()) -> (Duration, Duration) {
    let mut times: Vec<Duration> = (0..RUNS)
        .map(|_| {
            let begun = Instant::now();
            run();
            begun.elapsed()
        })
        .collect();
    times.sort();
    (times[RUNS / 2], times[0])
}

#[test]
fn the_standard_sets_are_fast_on_a_large_cluster() {
    let built = Instant::now();
    let (store, mirror) = large();
    let built = built.elapsed();
    let (state_limit, store_limit) = limits();
    let mode = if cfg!(debug_assertions) {
        "unoptimised"
    } else {
        "release"
    };

    // The state: the subject is a set of references, the set is what
    // is timed.
    let state_set = InvariantSet::<StateSubject<'_>>::standard();
    let subject = StateSubject::of_mirror(&mirror);
    let found = state_set.check(&subject);
    assert!(found.is_empty(), "the state is clean: {}", report(&found));
    let (state_median, state_least) = measure(|| {
        let found = state_set.check(&StateSubject::of_mirror(&mirror));
        assert!(found.is_empty());
    });

    // The store: a subject reads the store when it is first asked, so
    // a new subject is made for every run and the read is timed.
    let store_set = InvariantSet::<StoreSubject<'_>>::standard();
    let found = store_set.check(&StoreSubject::new(&*store));
    assert!(found.is_empty(), "the store is clean: {}", report(&found));
    let (store_median, store_least) = measure(|| {
        let found = store_set.check(&StoreSubject::new(&*store));
        assert!(found.is_empty());
    });
    // Of which the invariants themselves, on a store already read.
    let read = StoreSubject::new(&*store);
    let _ = read.stored();
    let (checks_median, _) = measure(|| {
        assert!(store_set.check(&read).is_empty());
    });

    for (what, timings) in [
        ("state", state_set.timings(&subject)),
        ("store", store_set.timings(&StoreSubject::new(&*store))),
    ] {
        for (name, took, _) in timings {
            println!("perf ({mode}): {what:<5} {name:<30} {took:?}");
        }
    }
    println!(
        "perf ({mode}): {GPUS} GPUs, {ALLOCATIONS} allocations, {} keys in the store, built in \
         {built:?}; state set ({} invariants): median {state_median:?}, least {state_least:?}, \
         limit {state_limit:?}; store set ({} invariants): median {store_median:?}, least \
         {store_least:?}, limit {store_limit:?}, of which the checks {checks_median:?}",
        3 * ALLOCATIONS + ALLOCATIONS * (GANG as usize - 1),
        state_set.len(),
        store_set.len(),
    );
    assert!(
        state_least < state_limit,
        "the state set took {state_least:?} at best, over {state_limit:?} ({mode})"
    );
    assert!(
        store_least < store_limit,
        "the store set took {store_least:?} at best, over {store_limit:?} ({mode})"
    );

    // The sets that were timed see what is wrong at this size: one
    // claim of 16 000 gone, one GPU of 16 000 held twice.
    let held = mirror
        .snapshot
        .allocations()
        .values()
        .next()
        .unwrap()
        .clone();
    TypedStore::new(store.clone(), AnyCodec::default())
        .delete(&Key::gpu_claim(held.ranks()[0].gpu))
        .unwrap();
    let found = store_set.check(&StoreSubject::new(&*store));
    assert_eq!(found.len(), 1, "{}", report(&found));
    assert_eq!(found[0].invariant, "claims_match_allocations");
    assert_eq!(
        store.current_revision(),
        StoreSubject::new(&*store).revision()
    );

    let mut allocations = (**mirror.snapshot.allocations()).clone();
    let other = allocations.values().nth(1_000).unwrap().clone();
    let doubled = Allocation::new(
        other.id().clone(),
        other.workload().clone(),
        other.attempt(),
        other.epoch(),
        other.ranks().to_vec(),
        Vec::new(),
        None,
        Vec::new(),
        vec![held.ranks()[0].gpu],
        other.state(),
    )
    .unwrap();
    allocations.insert(doubled.id().clone(), doubled);
    let found = InvariantSet::<StateSubject<'_>>::standard()
        .check(&StateSubject::of_mirror(&mirror).with_allocations(&allocations));
    assert!(
        found
            .iter()
            .any(|found| found.invariant == "no_double_occupancy"),
        "{}",
        report(&found)
    );
}
