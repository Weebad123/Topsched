//! End-to-end safety: what must hold of the store whatever happens to
//! the engines that write to it.
//!
//! Each part breaks the engines in one way, checks after every step
//! that the store is sound, and at the end measures what the run
//! covered and asserts that it covered what it is about:
//!
//! * **Crash and restart.** An engine dies at every transaction of a
//!   commit in turn, and then at random over a long run. Whoever leads
//!   next runs on what was left.
//! * **Split brain.** A leader is deposed in the middle of its own
//!   commit, at every transaction in turn; and three engines run on
//!   three threads with clocks that disagree, stalling at random. No
//!   engine ever writes cluster state that the store has not checked
//!   against the leader key.
//! * **Allocation mismatches.** GPU claims and allocations are made to
//!   disagree, by hand and by a write that races a commit. No GPU ends
//!   up held twice, and the engine puts the claims right.
//!
//! "Sound" is [`assert_store_sound`]: a fresh load of the store checks
//! out against itself, a cycle accepts it, no GPU is held twice and no
//! workload is lost or has two live allocations.

// Tests change one field of a configuration at a time.
#![allow(clippy::field_reassign_with_default)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use common::*;
use topsched_engine::config::{EngineConfig, LeaderConfig};
use topsched_engine::engine::{EngineCore, StepReport};
use topsched_engine::leader::{leader_key, reap, Elector, LeaderRecord};
use topsched_engine::lifecycle_driver::{CollectingSink, NoticeId, SignalInbox};
use topsched_engine::snapshot_feed::{ClaimMismatch, Mirror};
use topsched_engine::topsched_core::prelude::*;
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::topsched_store::traits::RangePage;
use topsched_engine::topsched_store::txn::{CompareTarget, Op, TxnRequest, TxnResponse};
use topsched_engine::topsched_store::watch::WatchStream;
use topsched_engine::topsched_store::{
    KeyValue, KvStore, LeaseId, MemoryStore, Result as StoreResult,
};
use topsched_engine::EngineError;

const TTL: u64 = 10_000;

// ---------------------------------------------------------------------
// An audit of what an engine writes
// ---------------------------------------------------------------------

/// One transaction of an engine that wrote something.
#[derive(Clone, Debug)]
struct Written {
    node: String,
    /// The store's revision after it.
    revision: Revision,
    /// The value its first compare required of the leader key, if its
    /// first compare was on the leader key and required a value.
    fence: Option<Vec<u8>>,
    /// Whether it wrote anything but the leader key.
    cluster_state: bool,
}

/// A handle to a store that keeps a record of every transaction that
/// went through it and wrote something.
struct Audited {
    inner: Arc<dyn KvStore>,
    node: String,
    log: Arc<Mutex<Vec<Written>>>,
}

impl Audited {
    fn new(inner: Arc<dyn KvStore>, node: &str, log: &Arc<Mutex<Vec<Written>>>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            node: node.to_owned(),
            log: log.clone(),
        })
    }
}

impl KvStore for Audited {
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
        self.inner.range(prefix, at, after_key, limit)
    }
    fn txn(&self, req: TxnRequest) -> StoreResult<TxnResponse> {
        let leader = leader_key();
        let fence = req
            .compares
            .first()
            .and_then(|compare| match &compare.target {
                CompareTarget::Value(_, value) if compare.key == leader => Some(value.clone()),
                _ => None,
            });
        let keys: Vec<&Vec<u8>> = req
            .success
            .iter()
            .filter_map(|op| match op {
                Op::Put { key, .. } | Op::Delete { key, .. } => Some(key),
                _ => None,
            })
            .collect();
        let wrote = !keys.is_empty();
        let cluster_state = keys.iter().any(|key| **key != leader);
        let response = self.inner.txn(req.clone())?;
        if response.succeeded && wrote {
            self.log.lock().unwrap().push(Written {
                node: self.node.clone(),
                revision: response.revision,
                fence,
                cluster_state,
            });
        }
        Ok(response)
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

/// What an audit found.
#[derive(Debug, Default)]
struct Audit {
    /// Transactions that wrote cluster state.
    commits: usize,
    /// The terms that committed, by epoch: the node and how many
    /// transactions.
    by_epoch: BTreeMap<u64, (String, usize)>,
}

/// Holds every transaction the engines wrote against the store's own
/// history: each one that wrote cluster state required a value of the
/// leader key, and at the revision it committed at the leader key held
/// exactly that value, a record of the node that wrote. The store's
/// history is read, not the engines' word taken.
fn audit(store: &MemoryStore, log: &[Written]) -> Audit {
    let mut found = Audit::default();
    for written in log {
        if !written.cluster_state {
            continue;
        }
        let fence = written.fence.as_ref().unwrap_or_else(|| {
            panic!(
                "{} wrote cluster state at revision {} without a fence",
                written.node,
                written.revision.get()
            )
        });
        let held = store
            .get(&leader_key(), Some(written.revision))
            .unwrap()
            .unwrap_or_else(|| {
                panic!(
                    "{} committed at revision {} while nobody led",
                    written.node,
                    written.revision.get()
                )
            });
        assert_eq!(
            &held.value,
            fence,
            "{} committed at revision {} under another leader's key",
            written.node,
            written.revision.get()
        );
        let record = LeaderRecord::decode(&held.value).unwrap();
        assert_eq!(
            record.node_id, written.node,
            "a commit under another node's name"
        );
        let term = found
            .by_epoch
            .entry(record.epoch)
            .or_insert_with(|| (written.node.clone(), 0));
        assert_eq!(
            term.0, written.node,
            "two nodes committed in epoch {}",
            record.epoch
        );
        term.1 += 1;
        found.commits += 1;
    }
    // A term's commits all lie between the revision it began at and the
    // first commit of the next: no term commits once a later one has.
    let mut last: BTreeMap<u64, Revision> = BTreeMap::new();
    let mut first: BTreeMap<u64, Revision> = BTreeMap::new();
    for written in log.iter().filter(|written| written.cluster_state) {
        let held = store
            .get(&leader_key(), Some(written.revision))
            .unwrap()
            .unwrap();
        let epoch = LeaderRecord::decode(&held.value).unwrap().epoch;
        first.entry(epoch).or_insert(written.revision);
        let latest = last.entry(epoch).or_insert(written.revision);
        *latest = (*latest).max(written.revision);
    }
    let epochs: Vec<u64> = first.keys().copied().collect();
    for pair in epochs.windows(2) {
        assert!(
            last[&pair[0]] < first[&pair[1]],
            "epoch {} committed after epoch {} had",
            pair[0],
            pair[1]
        );
    }
    found
}

/// Asserts that no notice ID was given twice, by whichever engines.
fn assert_notice_ids_unique(sinks: &[Arc<CollectingSink>]) -> usize {
    let mut seen: BTreeMap<NoticeId, Notice> = BTreeMap::new();
    let mut total = 0;
    for sink in sinks {
        for (id, notice) in sink.notices() {
            total += 1;
            if let Some(other) = seen.insert(id, notice.clone()) {
                panic!("notice {id} was sent twice: {other:?} and {notice:?}");
            }
        }
    }
    total
}

/// The signals the world sends at a moment: what moves every
/// allocation on, and a finish for every workload that was told to
/// finish and still runs.
fn signals_of(mirror: &Mirror, finishing: &BTreeSet<WorkloadId>) -> Vec<Signal> {
    let mut signals = progress_of(mirror);
    for workload in running_of(mirror) {
        if finishing.contains(&workload) {
            signals.push(Signal::JobFinished { workload });
        }
    }
    signals
}

fn push_all(inbox: &SignalInbox, signals: &[Signal]) {
    // An engine that does not lead takes no signals out: do not bury
    // it.
    if inbox.len() < 512 {
        for signal in signals {
            let _ = inbox.push(signal.clone());
        }
    }
}

/// One tick of a lone engine: the world's signals for what the
/// engine's mirror shows, a step 100 ms on, and a second step at the
/// same time, in which no cycle runs and the mirror takes in what the
/// first committed.
fn tick(world: &mut World, node: &mut Node, finishing: &BTreeSet<WorkloadId>) -> StepReport {
    push_all(
        node.core.inbox(),
        &signals_of(node.core.mirror(), finishing),
    );
    world.now += 100;
    let report = node.step(world.now);
    node.step(world.now);
    report
}

/// Runs `node` alone until the cluster has come to rest: nothing
/// handed in is left half-way. Returns the ticks it took.
fn settle(world: &mut World, node: &mut Node, finishing: &BTreeSet<WorkloadId>) -> usize {
    for ticks in 0..400 {
        let mirror = node.core.mirror();
        let moving = mirror.snapshot.allocations().values().any(|allocation| {
            !allocation.state().is_terminal() && allocation.state() != AllocationState::Running
        });
        let finishing_runs = running_of(mirror).iter().any(|id| finishing.contains(id));
        if !moving && !finishing_runs && node.leads() && ticks > 2 {
            return ticks;
        }
        tick(world, node, finishing);
    }
    panic!("the cluster did not come to rest");
}

/// Asserts that everything handed in is accounted for once the cluster
/// has come to rest: ended, running on exactly the GPUs it asked for,
/// or waiting with a reason while the cluster has no room for it.
fn assert_all_accounted(world: &World, finishing: &BTreeSet<WorkloadId>) -> (usize, usize, usize) {
    let mirror = assert_store_sound(world);
    let (mut ended, mut running, mut waiting) = (0, 0, 0);
    for (id, gpus) in &world.submitted {
        let (record, _) = &mirror.records[id];
        match record.status.kind() {
            "ended" => ended += 1,
            "running" => {
                running += 1;
                let run = &mirror.queues.running()[id];
                let allocation = mirror.snapshot.allocation(&run.allocation).unwrap();
                assert_eq!(allocation.state(), AllocationState::Running, "{id}");
                if record.spec.kind() != WorkloadKind::Inference {
                    assert_eq!(
                        allocation.ranks().len() as u32,
                        *gpus,
                        "{id} has its whole gang"
                    );
                }
                assert!(!finishing.contains(id), "{id} was told to finish");
            }
            "pending" => waiting += 1,
            other => panic!("workload {id} is {other}"),
        }
    }
    // Every GPU held is held by a workload that runs.
    let held: usize = mirror
        .snapshot
        .allocations()
        .values()
        .filter(|allocation| !allocation.state().is_terminal())
        .map(|allocation| allocation.gpus().len())
        .sum();
    assert_eq!(held, mirror.claims.len());
    assert!(held <= mirror.topology.gpu_count());
    (ended, running, waiting)
}

// ---------------------------------------------------------------------
// Crash and restart
// ---------------------------------------------------------------------

/// A cluster in the middle of things, and a burst of work for the next
/// cycle: finishes, releases, arrivals. Returns what was told to
/// finish; the signals of the burst are in the engine's inbox.
fn busy(world: &mut World, node: &mut Node) -> BTreeSet<WorkloadId> {
    node.step(world.now);
    world.submit(10, "normal", 16);
    let nothing = BTreeSet::new();
    for _ in 0..8 {
        tick(world, node, &nothing);
    }
    let running = running_of(node.core.mirror());
    assert!(running.len() >= 6, "{} workloads run", running.len());
    // Three are told to finish and are being released: the carried
    // state holds a deadline for each release.
    let mut finishing: BTreeSet<WorkloadId> = running.iter().take(3).cloned().collect();
    tick(world, node, &finishing);
    assert_eq!(node.core.mirror().carry.deadlines.len(), 3);
    // The burst: those three are released, two more finish, six
    // arrive.
    finishing.extend(running.into_iter().skip(3).take(2));
    world.submit(6, "normal", 8);
    node.step(world.now);
    push_all(
        node.core.inbox(),
        &signals_of(node.core.mirror(), &finishing),
    );
    finishing
}

/// How many transactions the cycle that takes the burst of [`busy`]
/// in sends to the store, the carried state's included.
fn transactions_of_the_burst() -> u64 {
    let mut world = World::new(2, 4);
    let faulty = FaultyStore::new(world.store.clone());
    let mut node = Node::new(faulty.clone(), "node-a");
    busy(&mut world, &mut node);
    let before = faulty.txns();
    world.now += 100;
    let report = node.step(world.now);
    assert!(report.ran_cycle && report.conflict.is_none(), "{report:?}");
    assert!(report.units_committed >= 9, "{report:?}");
    faulty.txns() - before
}

/// An engine dies at each transaction of a commit in turn: after no
/// unit, after one, …, after the last and before the carried state,
/// and after it. Whatever it left, the store is sound, and the engine
/// that leads next carries on from it.
#[test]
fn a_crash_at_any_transaction_of_a_commit_leaves_a_store_the_next_engine_runs_on() {
    let transactions = transactions_of_the_burst();
    let mut pruned_runs = 0;
    let mut all_ids = 0;
    let mut units_before_the_crash = BTreeSet::new();
    for die_at in 1..=transactions {
        let mut world = World::new(2, 4);
        let faulty = FaultyStore::new(world.store.clone());
        let mut first = Node::new(faulty.clone(), "node-a");
        let finishing = busy(&mut world, &mut first);
        let before = world.store.current_revision();

        // The cycle that takes the burst in dies at its nth
        // transaction.
        faulty.die_at_txn(die_at);
        world.now += 100;
        let died = first.core.step(at(world.now));
        assert!(matches!(died, Err(EngineError::Store(_))), "{died:?}");
        // What was written before it died: so many whole units.
        let written = world.store.current_revision().get() - before.get();
        units_before_the_crash.insert(written);
        // Whatever was written is whole units: sound as it stands.
        assert_store_sound(&world);
        let mut sinks = vec![first.sink.clone()];
        drop(first);

        // Another engine waits the dead one's lease out and leads.
        let mut second = world.node("node-b");
        world.now += TTL;
        let report = second.step(world.now);
        assert!(
            report.leader && report.ran_cycle,
            "crash at transaction {die_at}: {report:?}"
        );
        assert_eq!(report.conflict, None, "crash at transaction {die_at}");
        if report
            .warnings
            .iter()
            .any(|warning| warning.contains("carried state"))
        {
            pruned_runs += 1;
        }
        second.step(world.now);
        assert_store_sound(&world);
        let ticks = settle(&mut world, &mut second, &finishing);
        let (ended, running, waiting) = assert_all_accounted(&world, &finishing);
        assert_eq!(ended + running + waiting, 16);
        assert!(
            ended >= 3,
            "crash at transaction {die_at}: the finished have ended"
        );
        sinks.push(second.sink.clone());
        all_ids += assert_notice_ids_unique(&sinks);
        assert!(
            ticks < 100,
            "crash at transaction {die_at} after {written} writes"
        );
    }
    println!(
        "crash at every transaction: {transactions} crash points in one commit of \
         {transactions} transactions, each followed by a takeover; the dead engine had written \
         {} different numbers of units; the new leader had carried state to prune in \
         {pruned_runs} of them; {all_ids} notices, no ID twice",
        units_before_the_crash.len()
    );
    assert!(transactions >= 12, "only {transactions} crash points");
    // From nothing written to everything but the carried state.
    assert!(units_before_the_crash.contains(&0));
    assert!(units_before_the_crash.len() as u64 >= transactions / 2);
    assert!(pruned_runs >= 1, "no crash left carried state to prune");
}

/// A long run in which the leader keeps dying at random, in the
/// middle of commits and between them, while work keeps arriving and
/// finishing.
#[test]
fn engines_that_keep_crashing_lose_nothing_and_double_book_nothing() {
    const ROUNDS: usize = 40;
    let mut world = World::new(2, 4);
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut rng = Rng(0x5AFE_C2A5);
    let mut finishing: BTreeSet<WorkloadId> = BTreeSet::new();
    let mut sinks: Vec<Arc<CollectingSink>> = Vec::new();
    let (mut crashes, mut mid_commit, mut cycles, mut steps) = (0, 0, 0, 0);

    for round in 0..ROUNDS {
        // A new process each round, on a store that will fail it.
        let name = format!("node-{}", round % 3);
        let faulty = FaultyStore::new(world.store.clone());
        let audited = Audited::new(faulty.clone(), &name, &log);
        let mut node = Node::new(audited, &name);
        sinks.push(node.sink.clone());
        // The lease of whoever died last has to run out first.
        world.now += TTL;
        faulty.die_at_txn(5 + u64::from(rng.below(150)));

        for _ in 0..200 {
            if rng.chance(30) && node.core.mirror().queues.pending().len() < 6 {
                world.submit(1 + rng.below(3) as usize, "normal", 16);
            }
            if rng.chance(25) {
                let running = running_of(node.core.mirror());
                if !running.is_empty() {
                    finishing.insert(rng.pick(&running));
                }
            }
            push_all(
                node.core.inbox(),
                &signals_of(node.core.mirror(), &finishing),
            );
            world.now += 100;
            let before = world.store.current_revision();
            steps += 1;
            match node.core.step(at(world.now)) {
                Ok(report) => {
                    cycles += usize::from(report.ran_cycle);
                    assert!(
                        report.conflict.is_none(),
                        "a lone engine conflicts: {report:?}"
                    );
                }
                Err(error) => {
                    assert!(matches!(error, EngineError::Store(_)), "{error}");
                    crashes += 1;
                    // Died with part of a cycle written?
                    mid_commit += usize::from(world.store.current_revision() > before);
                    assert_store_sound(&world);
                    break;
                }
            }
            assert_store_sound(&world);
        }
    }

    // A healthy engine brings it all to rest.
    let mut last = world.node("node-last");
    sinks.push(last.sink.clone());
    world.now += TTL;
    last.step(world.now);
    settle(&mut world, &mut last, &finishing);
    let (ended, running, waiting) = assert_all_accounted(&world, &finishing);
    let notices = assert_notice_ids_unique(&sinks);
    let found = audit(&world.store, &log.lock().unwrap());
    println!(
        "crash-restart soak: {ROUNDS} processes, {crashes} died ({mid_commit} with part of a \
         cycle written), {steps} steps, {cycles} cycles; {} workloads handed in: {ended} ended, \
         {running} running, {waiting} waiting; {} commits over {} terms audited; {notices} \
         notices, no ID twice",
        world.submitted.len(),
        found.commits,
        found.by_epoch.len(),
    );
    assert_eq!(ended + running + waiting, world.submitted.len());
    assert!(crashes >= ROUNDS * 3 / 4, "only {crashes} crashes");
    assert!(
        mid_commit >= 5,
        "only {mid_commit} crashes in the middle of a commit"
    );
    assert!(world.submitted.len() >= 50 && ended >= 25);
    assert!(found.by_epoch.len() >= 20, "{} terms", found.by_epoch.len());
}

// ---------------------------------------------------------------------
// Split brain
// ---------------------------------------------------------------------

/// Takes the leadership away from whoever has it and gives it to a
/// bare elector called `node`, as of `now`.
fn depose(store: &Arc<MemoryStore>, node: &str, now: u64) -> Elector {
    reap(&**store, at(now)).unwrap();
    let mut successor = Elector::new(store.clone(), node, LeaderConfig::default()).unwrap();
    assert!(successor.try_acquire(at(now)).unwrap().is_leader());
    successor
}

/// A leader is deposed between two transactions of its own commit, at
/// every transaction in turn. It has read its mirror, believes it
/// leads and is in the middle of writing: the store stops it there.
#[test]
fn a_leader_deposed_at_any_transaction_of_its_commit_writes_nothing_more() {
    let transactions = transactions_of_the_burst();
    let mut announced_then_fenced = 0;
    for deposed_at in 1..=transactions {
        let mut world = World::new(2, 4);
        let log = Arc::new(Mutex::new(Vec::new()));
        let faulty = FaultyStore::new(world.store.clone());
        let mut first = Node::new(Audited::new(faulty.clone(), "node-a", &log), "node-a");
        let finishing = busy(&mut world, &mut first);
        let epoch = first.core.status().epoch.unwrap();
        let sink = first.sink.clone();
        let announced_before = sink.len();
        let signals_before = first.core.inbox().len();
        assert!(signals_before > 0);

        // Just before the nth transaction of its commit, its lease
        // runs out and another engine takes the key.
        let usurper: Arc<Mutex<Option<Elector>>> = Arc::new(Mutex::new(None));
        let (slot, shared, when) = (usurper.clone(), world.store.clone(), world.now + 100 + TTL);
        faulty.before_txn(deposed_at, move |_| {
            *slot.lock().unwrap() = Some(depose(&shared, "node-b", when));
        });
        world.now += 100;
        let report = first.step(world.now);
        assert!(usurper.lock().unwrap().is_some());
        let revision = world.store.current_revision();

        // It ran the cycle believing it led; the store stopped it, and
        // it knows.
        assert!(report.ran_cycle, "{report:?}");
        assert!(
            !report.leader,
            "deposed at transaction {deposed_at}: {report:?}"
        );
        assert!(!first.leads());
        let commit = first.core.last_commit().unwrap();
        assert!(commit.is_fenced(), "{commit:?}");
        assert_eq!(
            commit.failure,
            Some(EngineError::Fenced {
                expected_epoch: epoch
            })
        );
        assert!(!commit.carry_committed);
        assert!(commit.conflict.is_none());
        // Exactly the transactions before the nth went through.
        assert_eq!(commit.committed.len() as u64, deposed_at - 1);
        assert_eq!(report.units_committed as u64, deposed_at - 1);
        // What it announced is what committed before it was stopped,
        // and no more.
        assert_eq!(sink.len() - announced_before, commit.notices.len());
        announced_then_fenced += usize::from(!commit.notices.is_empty());
        // Its signals were not lost with the cycle.
        assert_eq!(first.core.inbox().len(), signals_before);

        // The key is the usurper's, untouched by the engine stepping
        // down.
        let held =
            LeaderRecord::decode(&world.store.get(&leader_key(), None).unwrap().unwrap().value)
                .unwrap();
        assert_eq!(held.node_id, "node-b");
        assert!(held.epoch > epoch);
        assert_store_sound(&world);

        // However often it is stepped now, it writes nothing.
        for _ in 0..20 {
            world.now += 100;
            let report = first.step(world.now);
            assert!(!report.leader && !report.ran_cycle);
        }
        assert_eq!(world.store.current_revision(), revision);
        // Every write it ever made was under its own key.
        audit(&world.store, &log.lock().unwrap());

        // A whole engine takes over from the usurper and finishes.
        usurper.lock().unwrap().take().unwrap().step_down().unwrap();
        let mut second = world.node("node-c");
        second.step(world.now);
        settle(&mut world, &mut second, &finishing);
        let (ended, running, waiting) = assert_all_accounted(&world, &finishing);
        assert_eq!(ended + running + waiting, 16);
        assert_notice_ids_unique(&[sink, second.sink.clone()]);
    }
    println!(
        "deposed mid-commit: at each of the {transactions} transactions of one cycle; in \
         {announced_then_fenced} of them the deposed leader had already committed and \
         announced units, which stayed"
    );
    assert!(transactions >= 12, "only {transactions} points");
    assert!(announced_then_fenced >= 3);
}

/// Two engines both believe they lead: one stalled past its lease and
/// has not looked at the store since. Stepped, it looks first, and
/// never gets as far as a commit.
#[test]
fn a_stalled_leader_that_wakes_up_follows() {
    let mut world = World::new(2, 4);
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut first = Node::new(Audited::new(world.store.clone(), "node-a", &log), "node-a");
    let mut second = Node::new(Audited::new(world.store.clone(), "node-b", &log), "node-b");
    let finishing = busy(&mut world, &mut first);
    second.step(world.now);
    let epoch = first.core.status().epoch.unwrap();

    // The first stalls. The second takes over and works.
    let stalled_at = world.now;
    world.now += TTL;
    for _ in 0..30 {
        tick(&mut world, &mut second, &finishing);
    }
    assert!(second.leads());
    let second_epoch = second.core.status().epoch.unwrap();
    assert!(second_epoch > epoch);
    // Both believe they lead.
    assert!(first.leads() && second.leads());

    // The first wakes with its own idea of the time: a moment after it
    // stalled, when by its clock its lease has not run out; or now.
    let revision = world.store.current_revision();
    for its_time in [stalled_at + 1, stalled_at + TTL - 1, world.now] {
        let report = first.step(its_time);
        assert!(
            !report.leader && !report.ran_cycle,
            "at {its_time}: {report:?}"
        );
    }
    assert!(!first.leads());
    assert_eq!(world.store.current_revision(), revision, "it wrote nothing");

    // With a clock an hour ahead it takes the lead back, by the rules:
    // to it, the second's lease has long run out. Now the second is
    // the one that believes, and the one the store stops.
    let report = first.step(world.now + HOUR);
    assert!(report.leader, "{report:?}");
    assert!(first.core.status().epoch.unwrap() > second_epoch);
    assert!(second.leads(), "it has not looked yet");
    world.now += 100;
    let report = second.step(world.now);
    assert!(!report.leader && !report.ran_cycle, "{report:?}");

    let found = audit(&world.store, &log.lock().unwrap());
    assert!(found.by_epoch.len() >= 2, "{found:?}");
    assert_store_sound(&world);
    assert_notice_ids_unique(&[first.sink.clone(), second.sink.clone()]);
}

/// Three engines on three threads, with clocks that disagree by more
/// than a lease is long and that stall at random, while work arrives
/// and finishes. Whatever each believes at any moment, every write of
/// cluster state was checked by the store against the leader key.
#[test]
fn three_engines_with_disagreeing_clocks_never_commit_under_each_others_feet() {
    const TICKS: u64 = 2_400;
    // The clocks swap their errors this often.
    const ROTATE_EVERY: u64 = 30;
    let mut world = World::new(2, 4);
    let log = Arc::new(Mutex::new(Vec::new()));
    let clock = Arc::new(AtomicU64::new(world.now));
    let stop = Arc::new(AtomicBool::new(false));
    // Leases short enough to be lost to a stall of a few milliseconds.
    let config = |name: &str| {
        let mut config: EngineConfig = engine_config(name);
        config.leader.ttl = ms(2_000);
        config.leader.keepalive_every = ms(500);
        config.leader.reaper_every = ms(200);
        config.cycle.interval = ms(100);
        config
    };
    // One clock on time, one behind, one ahead: by more than a lease.
    let skews: [i64; 3] = [0, -2_500, 3_000];

    struct Tally {
        steps: u64,
        cycles: u64,
        units: u64,
        conflicts: u64,
        fenced: u64,
        terms: BTreeSet<u64>,
        errors: Vec<String>,
    }
    let mut inboxes = Vec::new();
    let mut sinks = Vec::new();
    let mut threads = Vec::new();
    let mut drifts = Vec::new();
    for (index, skew) in skews.into_iter().enumerate() {
        let name = format!("node-{index}");
        let store: Arc<dyn KvStore> = Audited::new(world.store.clone(), &name, &log);
        let sink = Arc::new(CollectingSink::new());
        let mut core = EngineCore::open(config(&name), store, sink.clone()).unwrap();
        inboxes.push(core.inbox().clone());
        sinks.push(sink);
        let (clock, stop) = (clock.clone(), stop.clone());
        let drift = Arc::new(AtomicI64::new(skew));
        drifts.push(drift.clone());
        threads.push(std::thread::spawn(move || {
            let mut rng = Rng(0xC10C_0000 + index as u64);
            let mut tally = Tally {
                steps: 0,
                cycles: 0,
                units: 0,
                conflicts: 0,
                fenced: 0,
                terms: BTreeSet::new(),
                errors: Vec::new(),
            };
            while !stop.load(Ordering::SeqCst) {
                // A stall: the process does nothing while the world
                // goes on, sometimes for longer than its lease.
                if rng.chance(1) {
                    std::thread::sleep(std::time::Duration::from_micros(
                        200 + u64::from(rng.below(20_000)),
                    ));
                }
                let now = clock
                    .load(Ordering::SeqCst)
                    .saturating_add_signed(drift.load(Ordering::SeqCst));
                tally.steps += 1;
                match core.step(at(now)) {
                    Ok(report) => {
                        tally.cycles += u64::from(report.ran_cycle);
                        tally.units += report.units_committed as u64;
                        tally.conflicts += u64::from(report.conflict.is_some());
                        if report.ran_cycle && core.last_commit().is_some_and(|c| c.is_fenced()) {
                            tally.fenced += 1;
                        }
                        if let Some(epoch) = core.status().epoch {
                            tally.terms.insert(epoch);
                        }
                    }
                    Err(error) => tally.errors.push(error.to_string()),
                }
                std::thread::yield_now();
            }
            (core, tally)
        }));
    }

    // The world: time, work, signals, and a look at the store.
    let mut finishing: BTreeSet<WorkloadId> = BTreeSet::new();
    let mut checks = 0;
    let mut watching =
        topsched_engine::snapshot_feed::MirrorFeed::start(world.store.clone(), policy_ref())
            .unwrap();
    for tick in 0..TICKS {
        world.now += 50;
        clock.store(world.now, Ordering::SeqCst);
        // Whose clock is ahead and whose behind changes: the engine
        // that leads by its clock finds itself deposed by another's.
        if tick % ROTATE_EVERY == ROTATE_EVERY - 1 {
            let first = drifts[0].load(Ordering::SeqCst);
            for index in 0..drifts.len() - 1 {
                drifts[index].store(drifts[index + 1].load(Ordering::SeqCst), Ordering::SeqCst);
            }
            drifts[drifts.len() - 1].store(first, Ordering::SeqCst);
        }
        watching.poll().unwrap();
        let mirror = watching.mirror();
        if tick % 20 == 0 && mirror.queues.pending().len() < 8 {
            let count = 1 + world.rng.below(3) as usize;
            world.submit(count, "normal", 16);
        }
        if tick % 15 == 7 {
            let running = running_of(mirror);
            if !running.is_empty() {
                finishing.insert(world.rng.pick(&running));
            }
        }
        let signals = signals_of(mirror, &finishing);
        for inbox in &inboxes {
            push_all(inbox, &signals);
        }
        // A fresh load reads one revision: sound at any moment, with
        // engines in the middle of whatever they are doing.
        if tick % 40 == 0 {
            assert_store_sound(&world);
            checks += 1;
        }
        std::thread::sleep(std::time::Duration::from_micros(250));
    }
    stop.store(true, Ordering::SeqCst);
    let mut cores = Vec::new();
    let mut tallies = Vec::new();
    for thread in threads {
        let (core, tally) = thread.join().unwrap();
        cores.push(core);
        tallies.push(tally);
    }
    for (index, tally) in tallies.iter().enumerate() {
        assert_eq!(tally.errors, Vec::<String>::new(), "node-{index}");
    }
    assert_store_sound(&world);

    // The audit: the store's own history against what each engine
    // wrote.
    let found = audit(&world.store, &log.lock().unwrap());
    let notices = assert_notice_ids_unique(&sinks);
    let total = |pick: fn(&Tally) -> u64| tallies.iter().map(pick).sum::<u64>();
    let terms: BTreeSet<u64> = tallies
        .iter()
        .flat_map(|tally| tally.terms.clone())
        .collect();
    let nodes_that_led: BTreeSet<&String> = found.by_epoch.values().map(|(node, _)| node).collect();
    println!(
        "three engines, clocks {skews:?} ms apart, {TICKS} ticks: {} steps, {} cycles, {} units \
         committed, {} conflicts, {} commits stopped by the fence; {} terms begun, {} of them \
         committed, by {} nodes; {} commits audited against the store's history; {} workloads \
         handed in; {notices} notices, no ID twice; the store checked {checks} times mid-run",
        total(|t| t.steps),
        total(|t| t.cycles),
        total(|t| t.units),
        total(|t| t.conflicts),
        total(|t| t.fenced),
        terms.len(),
        found.by_epoch.len(),
        nodes_that_led.len(),
        found.commits,
        world.submitted.len(),
    );
    assert!(found.commits >= 500, "{} commits", found.commits);
    assert!(
        found.by_epoch.len() >= 20,
        "{} terms committed",
        found.by_epoch.len()
    );
    assert_eq!(
        nodes_that_led.len(),
        3,
        "only {nodes_that_led:?} ever committed"
    );
    assert!(world.submitted.len() >= 60);

    // With one engine left and one clock, it all comes to rest.
    drop(cores);
    world.now += 10 * TTL;
    let mut last = world.node("node-last");
    last.step(world.now);
    settle(&mut world, &mut last, &finishing);
    let (ended, running, waiting) = assert_all_accounted(&world, &finishing);
    assert_eq!(ended + running + waiting, world.submitted.len());
    assert!(ended >= 30, "{ended} workloads ended");
}

// ---------------------------------------------------------------------
// Allocation mismatches
// ---------------------------------------------------------------------

/// A workload written to the store behind the engines' backs, whole:
/// an allocation on `gpus`, its claims and its record.
fn intrude(queues: &[Queue], name: &str, gpus: &[u32]) -> Vec<Op> {
    let job = spec(
        name,
        "b",
        "normal",
        WorkloadKind::Batch,
        gpus.len() as u32,
        1,
        NOW,
    );
    let mut ops = put_allocation(&allocation(name, gpus, AllocationState::Running));
    ops.push(put_record(&running_record(&job, queues, NOW)));
    ops
}

fn free_gpus(mirror: &Mirror) -> Vec<u32> {
    (0..mirror.topology.gpu_count() as u32)
        .filter(|gpu| mirror.snapshot.occupancy(GpuId::new(*gpu)).is_free())
        .collect()
}

/// A write that takes every free GPU lands between the engine's
/// decision and its commit. The engine's gang must not get one GPU of
/// them, nor a single claim.
#[test]
fn gpus_taken_between_the_decision_and_the_commit_are_not_taken_twice() {
    let mut world = World::new(2, 4);
    let faulty = FaultyStore::new(world.store.clone());
    let mut node = Node::new(faulty.clone(), "node-a");
    node.step(world.now);
    world.submit_spec(spec(
        "gang",
        "a",
        "normal",
        WorkloadKind::Training,
        16,
        1,
        NOW,
    ));
    world.submit_spec(spec("small", "a", "normal", WorkloadKind::Batch, 2, 1, NOW));

    // Before the engine's next transaction, the first of its commit,
    // somebody takes every GPU that is free.
    let (shared, queues) = (world.store.clone(), world.queues.clone());
    faulty.before_txn(1, move |inner| {
        let free = free_gpus(&load(inner));
        assert_eq!(free.len(), 64);
        write(&*shared, intrude(&queues, "intruder", &free));
    });
    world.now += 100;
    let report = node.step(world.now);
    assert!(report.ran_cycle);
    let (seq, why) = report.conflict.clone().expect("the commit lost");
    assert_eq!((seq, report.units_committed), (0, 0), "{report:?}");
    assert!(
        why.contains("/v1/gpu_claim/") && why.contains("was to be missing"),
        "{why}"
    );

    // Not one GPU is held twice, not one claim is the gang's, and the
    // gang still waits.
    let mirror = assert_store_sound(&world);
    assert_eq!(mirror.claims.len(), 64);
    assert!(mirror
        .claims
        .values()
        .all(|owner| owner.as_str() == "alloc-intruder"));
    assert_eq!(mirror.records[&wid("gang")].0.status.kind(), "pending");
    assert_eq!(mirror.snapshot.allocations().len(), 1);

    // Decided again on what is now true: there is no room, and both
    // wait with a reason.
    world.now += 50;
    let report = node.step(world.now);
    assert!(report.ran_cycle && report.conflict.is_none(), "{report:?}");
    for name in ["gang", "small"] {
        let why = node.core.explain(&wid(name)).unwrap();
        assert!(!why.top_reasons.is_empty(), "{name}: {why:?}");
    }
    // The intruder ends; the engine places both.
    let finishing = BTreeSet::from([wid("intruder")]);
    world.submitted.insert(wid("intruder"), 64);
    settle(&mut world, &mut node, &finishing);
    let (ended, running, waiting) = assert_all_accounted(&world, &finishing);
    assert_eq!((ended, running, waiting), (1, 2, 0));
}

/// Claims left behind with no allocation: GPUs the scheduler sees free
/// and no commit can take. Unrepaired, every cycle would place on them
/// and lose.
#[test]
fn claims_without_allocations_are_removed_before_they_block_a_single_cycle() {
    let mut world = World::new(2, 4);
    // Every GPU is claimed by an allocation there is not.
    let ghosts: Vec<Op> = (0..64)
        .map(|gpu| {
            put(
                &Key::gpu_claim(GpuId::new(gpu)),
                &aid(&format!("ghost-{}", gpu / 8)),
            )
        })
        .collect();
    write(&*world.store, ghosts);
    assert_eq!(world.load().claim_mismatches().len(), 64);
    world.submit(6, "normal", 16);

    let mut node = world.node("node-a");
    let report = node.step(world.now);
    assert!(report.leader && report.ran_cycle);
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("64 removed, 0 added, 0 replaced, 0 left")),
        "{:?}",
        report.warnings
    );
    // The very first cycle committed: nothing was lost to a claim.
    assert_eq!(report.conflict, None);
    assert!(report.units_committed >= 6, "{report:?}");
    let finishing = BTreeSet::new();
    settle(&mut world, &mut node, &finishing);
    let (ended, running, waiting) = assert_all_accounted(&world, &finishing);
    assert_eq!((ended, waiting), (0, 0));
    assert_eq!(running, 6);
    let text = node.core.metrics().encode_text();
    assert!(text.contains("topsched_unit_conflicts_total 0\n"), "{text}");
}

/// Claims lost while workloads run, as after a store restored in part:
/// the allocations hold their GPUs and nothing in the store says so.
#[test]
fn claims_lost_under_running_workloads_are_put_back() {
    let mut world = World::new(2, 4);
    let mut node = world.node("node-a");
    world.submit(8, "normal", 8);
    let finishing = BTreeSet::new();
    settle(&mut world, &mut node, &finishing);
    let held = world.load().claims.len();
    assert!(held >= 16);

    // Every other claim is deleted, and one is given to another
    // allocation.
    let mirror = world.load();
    let claims: Vec<(GpuId, AllocationId)> = mirror
        .claims
        .iter()
        .map(|(gpu, owner)| (*gpu, owner.clone()))
        .collect();
    let mut ops: Vec<Op> = claims
        .iter()
        .step_by(2)
        .map(|(gpu, _)| delete(&Key::gpu_claim(*gpu)))
        .collect();
    let (stolen, owner) = &claims[1];
    let thief = claims
        .iter()
        .find(|(_, other)| other != owner)
        .unwrap()
        .1
        .clone();
    ops.push(put(&Key::gpu_claim(*stolen), &thief));
    write(&*world.store, ops);
    let broken = world.load().claim_mismatches();
    assert_eq!(broken.len(), held / 2 + held % 2 + 1);
    assert!(broken
        .iter()
        .any(|found| matches!(found, ClaimMismatch::ClaimedByAnother { .. })));

    // Within one interval of an idle engine, they are back.
    let mut repaired_after = None;
    for step in 1..=12 {
        world.now += 100;
        let report = node.step(world.now);
        if report
            .warnings
            .iter()
            .any(|warning| warning.contains("GPU claims disagreed"))
        {
            repaired_after = Some(step);
            break;
        }
    }
    let after = repaired_after.expect("the claims were not repaired within an interval");
    world.now += 1;
    node.step(world.now);
    let mirror = assert_store_sound(&world);
    assert_eq!(mirror.claims.len(), held);
    println!(
        "{} of {held} claims lost or misdirected under running workloads: repaired after \
         {after} steps of 100 ms",
        broken.len()
    );
    assert_all_accounted(&world, &finishing);
}

/// Two allocations on one GPU: a state no commit of an engine can
/// produce and no engine can decide about. It is refused, loudly, not
/// scheduled around.
#[test]
fn a_store_with_a_gpu_held_twice_is_not_run_on() {
    let mut world = World::new(2, 4);
    let mut node = world.node("node-a");
    world.submit(2, "normal", 8);
    let finishing = BTreeSet::new();
    settle(&mut world, &mut node, &finishing);
    let taken = *world.load().claims.keys().next().unwrap();

    // By hand: a second allocation on a GPU that is held.
    write(
        &*world.store,
        intrude(&world.queues, "double", &[taken.get(), 63]),
    );

    // A new engine does not start on it, and says which GPU.
    let result = EngineCore::open(
        engine_config("node-b"),
        world.store.clone(),
        Arc::new(CollectingSink::new()),
    );
    match result {
        Err(EngineError::Mirror(why)) => {
            assert!(why.contains(&format!("{}", taken.get())), "{why}");
        }
        other => panic!("expected the store to be refused, got {other:?}"),
    }
    // The engine that was running stops deciding: its mirror cannot
    // take the write in, and cannot be loaded again.
    let revision = world.store.current_revision();
    for _ in 0..20 {
        world.now += 100;
        let stepped = node.core.step(at(world.now));
        assert!(
            matches!(stepped, Err(EngineError::Mirror(_))),
            "{stepped:?}"
        );
    }
    assert_eq!(
        world.store.current_revision(),
        revision,
        "it decided on nothing"
    );

    // Put right by hand, the engine carries on by itself.
    let mut ops = vec![
        delete(&Key::allocation(&aid("alloc-double"))),
        delete(&Key::workload(&wid("double"))),
        delete(&Key::gpu_claim(GpuId::new(63))),
    ];
    // The claim of the GPU that was held twice went to the intruder.
    let owner = world
        .store
        .get(&Key::gpu_claim(taken).to_bytes(), None)
        .unwrap()
        .unwrap();
    assert_eq!(owner.value, json(&aid("alloc-double")));
    ops.push(delete(&Key::gpu_claim(taken)));
    write(&*world.store, ops);
    let mut recovered = false;
    for _ in 0..20 {
        world.now += 100;
        if let Ok(report) = node.core.step(at(world.now)) {
            recovered |= report.ran_cycle;
        }
    }
    assert!(recovered, "the engine did not recover");
    // The claim the intruder had overwritten is the holder's again.
    world.now += 1;
    node.step(world.now);
    assert_all_accounted(&world, &finishing);
}
