//! [`MvccState`] against a reference model.
//!
//! The model is the slowest, plainest store there is: it keeps a full
//! copy of every key at every revision, and the events of every
//! revision, and answers every question by looking them up. Nothing in
//! it is shared with `MvccState` except the request validator, which
//! has its own tests.
//!
//! Random workloads (transactions with every kind of compare and
//! operation, leases granted, kept alive, revoked and expired,
//! compactions, snapshot round trips) run against both. After every
//! step the answers must agree, and every few steps a sweep compares:
//!
//! * a read of every key at every revision, compacted and future ones
//!   included, where both must refuse alike;
//! * a range read of every prefix at every revision, page by page at
//!   several page sizes;
//! * the history from every revision, whole and under prefixes,
//!   against the model *and* against the events the steps returned
//!   live;
//! * `MvccState::check`, which must find nothing.
//!
//! Beside them runs a replica: a second `MvccState` that is handed only
//! the record of each step, as a store that recovers from its log is.
//! Every step is first planned, then done; the plan must be what was
//! done, and after every step the replica must be the very state the
//! real one is.
//!
//! Every comparison counts. The test prints the counts, asserts that
//! the disagreements are zero, and asserts that the workloads reached
//! every corner they are meant to reach.

use std::collections::BTreeMap;
use std::fmt::Debug;

use topsched_model::ids::{DurationMs, Timestamp};
use topsched_store::txn::{CmpOp, Compare, CompareTarget, Op, OpResult, TxnRequest, TxnResponse};
use topsched_store::watch::{EventKind, WatchEvent};
use topsched_store::{
    KeyValue, LeaseId, MvccState, RangePage, Result, Revision, StoreError, StoreLimits, TxnRecord,
};

// ---------------------------------------------------------------------
// The reference model
// ---------------------------------------------------------------------

type State = BTreeMap<Vec<u8>, KeyValue>;

#[derive(Clone, Debug)]
struct ModelLease {
    ttl: u64,
    expires_at: u64,
}

#[derive(Clone, Debug)]
struct Model {
    limits: StoreLimits,
    compacted: u64,
    /// `states[r]`: every key at revision `r`. The last is now.
    states: Vec<State>,
    /// `events[r]`: what revision `r` changed.
    events: Vec<Vec<WatchEvent>>,
    leases: BTreeMap<u64, ModelLease>,
    next_lease: u64,
}

fn holds<T: Ord + ?Sized>(op: CmpOp, stored: &T, given: &T) -> bool {
    match op {
        CmpOp::Eq => stored == given,
        CmpOp::Ne => stored != given,
        CmpOp::Lt => stored < given,
        CmpOp::Gt => stored > given,
    }
}

fn deleted(prev: KeyValue, revision: u64) -> WatchEvent {
    WatchEvent {
        kind: EventKind::Delete,
        kv: KeyValue {
            key: prev.key.clone(),
            value: Vec::new(),
            create_revision: Revision::ZERO,
            mod_revision: Revision::new(revision),
            version: 0,
            lease: None,
        },
        prev: Some(prev),
    }
}

impl Model {
    fn new(limits: StoreLimits) -> Self {
        Self {
            limits,
            compacted: 0,
            states: vec![State::new()],
            events: vec![Vec::new()],
            leases: BTreeMap::new(),
            next_lease: 1,
        }
    }

    fn revision(&self) -> u64 {
        self.states.len() as u64 - 1
    }

    fn now_state(&self) -> &State {
        self.states.last().unwrap()
    }

    /// Records a step: a new revision if it changed anything.
    fn commit(&mut self, state: State, events: Vec<WatchEvent>) {
        if !events.is_empty() {
            self.states.push(state);
            self.events.push(events);
        }
    }

    fn judge(&self, compare: &Compare) -> bool {
        let current = self.now_state().get(&compare.key);
        let number = |pick: fn(&KeyValue) -> u64| current.map_or(0, pick);
        match &compare.target {
            CompareTarget::Exists => current.is_some(),
            CompareTarget::Missing => current.is_none(),
            CompareTarget::ModRevision(op, r) => {
                holds(*op, &number(|kv| kv.mod_revision.get()), &r.get())
            }
            CompareTarget::CreateRevision(op, r) => {
                holds(*op, &number(|kv| kv.create_revision.get()), &r.get())
            }
            CompareTarget::Version(op, v) => holds(*op, &number(|kv| kv.version), v),
            CompareTarget::Value(op, v) => {
                current.is_some_and(|kv| holds(*op, kv.value.as_slice(), v.as_slice()))
            }
            CompareTarget::Lease(lease) => current.and_then(|kv| kv.lease) == *lease,
        }
    }

    fn apply_txn(&mut self, req: &TxnRequest) -> Result<(TxnResponse, Vec<WatchEvent>)> {
        req.validate(&self.limits)?;
        let succeeded = req.compares.iter().all(|compare| self.judge(compare));
        let ops = if succeeded {
            &req.success
        } else {
            &req.failure
        };
        for op in ops {
            if let Op::Put {
                lease: Some(id), ..
            } = op
            {
                if !self.leases.contains_key(&id.get()) {
                    return Err(StoreError::LeaseNotFound(*id));
                }
            }
        }
        let next = self.revision() + 1;
        let mut work = self.now_state().clone();
        let mut events = Vec::new();
        let mut results = Vec::new();
        for op in ops {
            results.push(match op {
                Op::Put {
                    key,
                    value,
                    lease,
                    prev_kv,
                } => {
                    let prev = work.get(key).cloned();
                    let kv = KeyValue {
                        key: key.clone(),
                        value: value.clone(),
                        create_revision: prev
                            .as_ref()
                            .map_or(Revision::new(next), |p| p.create_revision),
                        mod_revision: Revision::new(next),
                        version: prev.as_ref().map_or(1, |p| p.version + 1),
                        lease: *lease,
                    };
                    work.insert(key.clone(), kv.clone());
                    events.push(WatchEvent {
                        kind: EventKind::Put,
                        kv,
                        prev: prev.clone(),
                    });
                    OpResult::Put {
                        prev: if *prev_kv { prev } else { None },
                    }
                }
                Op::Delete { key, prev_kv } => match work.remove(key) {
                    Some(prev) => {
                        events.push(deleted(prev.clone(), next));
                        OpResult::Delete {
                            deleted: 1,
                            prevs: if *prev_kv { vec![prev] } else { vec![] },
                        }
                    }
                    None => OpResult::Delete {
                        deleted: 0,
                        prevs: vec![],
                    },
                },
                Op::DeletePrefix { prefix, prev_kv } => {
                    let doomed: Vec<Vec<u8>> = work
                        .keys()
                        .filter(|k| k.starts_with(prefix))
                        .cloned()
                        .collect();
                    let mut prevs = Vec::new();
                    for key in &doomed {
                        let prev = work.remove(key).unwrap();
                        events.push(deleted(prev.clone(), next));
                        prevs.push(prev);
                    }
                    OpResult::Delete {
                        deleted: doomed.len() as u64,
                        prevs: if *prev_kv { prevs } else { vec![] },
                    }
                }
                Op::Get { key } => OpResult::Get(work.get(key).cloned()),
                Op::Range { prefix, limit } => OpResult::Range(
                    work.values()
                        .filter(|kv| kv.key.starts_with(prefix))
                        .take(*limit as usize)
                        .cloned()
                        .collect(),
                ),
            });
        }
        self.commit(work, events.clone());
        let response = TxnResponse {
            succeeded,
            revision: Revision::new(self.revision()),
            results,
        };
        Ok((response, events))
    }

    fn lease_grant(&mut self, ttl: u64, now: u64) -> Result<LeaseId> {
        if ttl == 0 {
            return Err(StoreError::InvalidArgument(
                "a lease's ttl must be above zero".into(),
            ));
        }
        let id = self.next_lease;
        self.next_lease += 1;
        self.leases.insert(
            id,
            ModelLease {
                ttl,
                expires_at: now + ttl,
            },
        );
        Ok(LeaseId::new(id))
    }

    fn lease_keepalive(&mut self, id: LeaseId, now: u64) -> Result<Timestamp> {
        match self.leases.get_mut(&id.get()) {
            Some(lease) if lease.expires_at > now => {
                lease.expires_at = now + lease.ttl;
                Ok(Timestamp::from_millis(lease.expires_at))
            }
            _ => Err(StoreError::LeaseNotFound(id)),
        }
    }

    /// Ends `ids` in order, deleting the keys held under each.
    fn end(&mut self, ids: &[u64]) -> (Revision, Vec<WatchEvent>) {
        let next = self.revision() + 1;
        let mut work = self.now_state().clone();
        let mut events = Vec::new();
        for id in ids {
            self.leases.remove(id);
            let held: Vec<Vec<u8>> = work
                .values()
                .filter(|kv| kv.lease == Some(LeaseId::new(*id)))
                .map(|kv| kv.key.clone())
                .collect();
            for key in held {
                events.push(deleted(work.remove(&key).unwrap(), next));
            }
        }
        self.commit(work, events.clone());
        (Revision::new(self.revision()), events)
    }

    fn lease_revoke(&mut self, id: LeaseId) -> Result<(Revision, Vec<WatchEvent>)> {
        if !self.leases.contains_key(&id.get()) {
            return Err(StoreError::LeaseNotFound(id));
        }
        Ok(self.end(&[id.get()]))
    }

    fn expire(&mut self, now: u64) -> (Vec<LeaseId>, Revision, Vec<WatchEvent>) {
        let due: Vec<u64> = self
            .leases
            .iter()
            .filter(|(_, l)| l.expires_at <= now)
            .map(|(id, _)| *id)
            .collect();
        let (revision, events) = self.end(&due);
        (
            due.into_iter().map(LeaseId::new).collect(),
            revision,
            events,
        )
    }

    fn compact(&mut self, revision: u64) -> Result<()> {
        if revision > self.revision() {
            return Err(StoreError::FutureRevision {
                requested: Revision::new(revision),
                current: Revision::new(self.revision()),
            });
        }
        if revision < self.compacted {
            return Err(StoreError::Compacted {
                requested: Revision::new(revision),
                compacted: Revision::new(self.compacted),
            });
        }
        self.compacted = revision;
        Ok(())
    }

    fn readable(&self, at: Option<Revision>) -> Result<u64> {
        let at = at.map_or(self.revision(), Revision::get);
        if at > self.revision() {
            return Err(StoreError::FutureRevision {
                requested: Revision::new(at),
                current: Revision::new(self.revision()),
            });
        }
        if at < self.compacted {
            return Err(StoreError::Compacted {
                requested: Revision::new(at),
                compacted: Revision::new(self.compacted),
            });
        }
        Ok(at)
    }

    fn get(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>> {
        let at = self.readable(at)?;
        Ok(self.states[at as usize].get(key).cloned())
    }

    fn range(
        &self,
        prefix: &[u8],
        at: Option<Revision>,
        after: Option<&[u8]>,
        limit: u32,
    ) -> Result<RangePage> {
        let at = self.readable(at)?;
        let mut found = self.states[at as usize].values().filter(|kv| {
            kv.key.starts_with(prefix) && after.is_none_or(|after| kv.key.as_slice() > after)
        });
        let kvs: Vec<KeyValue> = found.by_ref().take(limit as usize).cloned().collect();
        Ok(RangePage {
            kvs,
            more: found.next().is_some(),
            revision: Revision::new(at),
        })
    }

    fn history(&self, prefix: &[u8], from: u64) -> Result<Vec<(Revision, Vec<WatchEvent>)>> {
        if self.compacted > 0 && from <= self.compacted {
            return Err(StoreError::Compacted {
                requested: Revision::new(from),
                compacted: Revision::new(self.compacted),
            });
        }
        Ok((from.max(1)..=self.revision())
            .filter_map(|r| {
                let events: Vec<WatchEvent> = self.events[r as usize]
                    .iter()
                    .filter(|e| e.kv.key.starts_with(prefix))
                    .cloned()
                    .collect();
                (!events.is_empty()).then(|| (Revision::new(r), events))
            })
            .collect())
    }
}

// ---------------------------------------------------------------------
// The workload
// ---------------------------------------------------------------------

/// SplitMix64: the test's own reproducible randomness.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

/// Few keys, nested prefixes: writes collide and ranges overlap.
const KEYS: [&[u8]; 10] = [
    b"/a/0", b"/a/1", b"/a/2", b"/a/x/0", b"/a/x/1", b"/b/0", b"/b/1", b"/b/2", b"/c", b"/a",
];
const PREFIXES: [&[u8]; 8] = [b"", b"/", b"/a", b"/a/", b"/a/x/", b"/b/", b"/c", b"/zz/"];
const VALUES: [&[u8]; 5] = [b"", b"v0", b"v1", b"v2", b"\xff"];

fn any_op(rng: &mut Rng, leases: &[u64]) -> Op {
    let key = rng.pick(&KEYS).to_vec();
    let op = match rng.below(100) {
        0..=44 => {
            let lease = if rng.chance(30) && !leases.is_empty() {
                Some(LeaseId::new(*rng.pick(leases)))
            } else if rng.chance(2) {
                Some(LeaseId::new(9_999))
            } else {
                None
            };
            Op::Put {
                key,
                value: rng.pick(&VALUES).to_vec(),
                lease,
                prev_kv: false,
            }
        }
        45..=64 => Op::delete(key),
        65..=71 => Op::delete_prefix(rng.pick(&PREFIXES[1..]).to_vec()),
        72..=85 => Op::get(key),
        _ => Op::range(rng.pick(&PREFIXES).to_vec(), 1 + rng.below(4) as u32),
    };
    if rng.chance(50) {
        op.with_prev_kv()
    } else {
        op
    }
}

/// The ops of one branch, leaving out writes that would write a key a
/// second time, which validation refuses.
fn branch(rng: &mut Rng, leases: &[u64], max: u64) -> Vec<Op> {
    let mut ops: Vec<Op> = Vec::new();
    for _ in 0..rng.below(max + 1) {
        let op = any_op(rng, leases);
        let mut candidate = TxnRequest::when([]).then(ops.clone());
        candidate.success.push(op.clone());
        if candidate.validate(&StoreLimits::default()).is_ok() || rng.chance(3) {
            ops.push(op);
        }
    }
    ops
}

fn any_compare(rng: &mut Rng, revision: u64, leases: &[u64]) -> Compare {
    let op = *rng.pick(&CmpOp::ALL);
    let near = Revision::new(rng.below(revision + 2));
    let target = match rng.below(7) {
        0 => CompareTarget::Exists,
        1 => CompareTarget::Missing,
        2 => CompareTarget::ModRevision(op, near),
        3 => CompareTarget::CreateRevision(op, near),
        4 => CompareTarget::Version(op, rng.below(4)),
        5 => CompareTarget::Value(op, rng.pick(&VALUES).to_vec()),
        _ => CompareTarget::Lease(
            (!leases.is_empty() && rng.chance(60)).then(|| LeaseId::new(*rng.pick(leases))),
        ),
    };
    Compare::new(rng.pick(&KEYS).to_vec(), target)
}

// ---------------------------------------------------------------------
// The comparison
// ---------------------------------------------------------------------

/// What was compared, and how often the two disagreed.
#[derive(Default)]
struct Tally {
    checks: BTreeMap<&'static str, u64>,
    disagreements: BTreeMap<&'static str, u64>,
    first: Vec<String>,
    /// How often each corner of the behaviour was reached.
    reached: BTreeMap<&'static str, u64>,
}

impl Tally {
    fn compare<T: PartialEq + Debug>(&mut self, what: &'static str, real: &T, model: &T) {
        *self.checks.entry(what).or_default() += 1;
        if real != model {
            *self.disagreements.entry(what).or_default() += 1;
            if self.first.len() < 5 {
                self.first
                    .push(format!("{what}:\n  real:  {real:?}\n  model: {model:?}"));
            }
        }
    }

    fn reach(&mut self, corner: &'static str) {
        *self.reached.entry(corner).or_default() += 1;
    }
}

/// The two stores, the events the real one returned live, and time.
struct Run {
    real: MvccState,
    /// A second `MvccState` that is never asked to do anything: it is
    /// only handed the record of each step, as a store that recovers
    /// from its log is. It must stay the very state `real` is.
    replica: MvccState,
    model: Model,
    live: BTreeMap<Revision, Vec<WatchEvent>>,
    now: u64,
}

impl Run {
    fn record_live(&mut self, revision: Revision, events: &[WatchEvent]) {
        if !events.is_empty() {
            assert!(
                self.live.insert(revision, events.to_vec()).is_none(),
                "revision {revision} twice"
            );
        }
    }

    fn leases(&self) -> Vec<u64> {
        self.model.leases.keys().copied().collect()
    }

    /// Hands the replica the record a plan made, if the plan succeeded.
    fn replicate<T>(&mut self, planned: &Result<(T, TxnRecord)>, tally: &mut Tally) {
        if let Ok((_, record)) = planned {
            let applied = self.replica.apply_record(record);
            tally.compare("record applied to the replica", &applied, &Ok(()));
        }
    }

    fn step(&mut self, rng: &mut Rng, tally: &mut Tally) {
        let leases = self.leases();
        match rng.below(100) {
            0..=61 => {
                let compares: Vec<Compare> = (0..rng.below(3))
                    .map(|_| any_compare(rng, self.model.revision(), &leases))
                    .collect();
                let mut req = TxnRequest::when(compares);
                req.success = branch(rng, &leases, 4);
                req.failure = branch(rng, &leases, 3);
                // The plan, made on the state before the step, is what the
                // step then does.
                let planned = self.real.plan_txn(&req);
                let real = self.real.apply_txn(&req);
                let model = self.model.apply_txn(&req);
                tally.compare("transaction", &real, &model);
                tally.compare(
                    "plan against its application",
                    &planned
                        .clone()
                        .map(|(response, record)| (response, record.events)),
                    &real,
                );
                self.replicate(&planned, tally);
                match &real {
                    Ok((response, events)) => {
                        tally.reach(if response.succeeded {
                            "success branch"
                        } else {
                            "failure branch"
                        });
                        if events.is_empty() {
                            tally.reach("transaction without change");
                        }
                        for event in events {
                            tally.reach(match (event.kind, event.prev.is_some()) {
                                (EventKind::Put, false) => "put creating a key",
                                (EventKind::Put, true) => "put replacing a value",
                                (EventKind::Delete, _) => "delete",
                            });
                        }
                        let (revision, events) = (response.revision, events.clone());
                        self.record_live(revision, &events);
                    }
                    Err(StoreError::LeaseNotFound(_)) => tally.reach("refused: unknown lease"),
                    Err(_) => tally.reach("refused: invalid request"),
                }
            }
            62..=69 => {
                let ttl = rng.below(40);
                let (ttl_ms, now) = (
                    DurationMs::from_millis(ttl),
                    Timestamp::from_millis(self.now),
                );
                let planned = self.real.plan_lease_grant(ttl_ms, now);
                let real = self.real.lease_grant(ttl_ms, now);
                let model = self.model.lease_grant(ttl, self.now);
                tally.compare("lease grant", &real, &model);
                tally.compare(
                    "plan against its application",
                    &planned.clone().map(|(id, _)| id),
                    &real,
                );
                self.replicate(&planned, tally);
            }
            70..=77 => {
                let id = LeaseId::new(rng.below(self.model.next_lease + 1));
                let now = Timestamp::from_millis(self.now);
                let planned = self.real.plan_lease_keepalive(id, now);
                let real = self.real.lease_keepalive(id, now);
                tally.compare(
                    "plan against its application",
                    &planned.clone().map(|(expiry, _)| expiry),
                    &real,
                );
                self.replicate(&planned, tally);
                tally.compare(
                    "lease keepalive",
                    &real,
                    &self.model.lease_keepalive(id, self.now),
                );
                tally.reach(if real.is_ok() {
                    "keepalive kept"
                } else {
                    "keepalive refused"
                });
            }
            78..=81 => {
                // Mostly a lease that holds keys, so that revoking deletes some.
                let holding: Vec<u64> = self
                    .model
                    .now_state()
                    .values()
                    .filter_map(|kv| kv.lease.map(LeaseId::get))
                    .collect();
                let id = if !holding.is_empty() && rng.chance(80) {
                    LeaseId::new(*rng.pick(&holding))
                } else {
                    LeaseId::new(rng.below(self.model.next_lease + 1))
                };
                let planned = self.real.plan_lease_revoke(id).map(|record| ((), record));
                let real = self.real.lease_revoke(id);
                tally.compare("lease revoke", &real, &self.model.lease_revoke(id));
                tally.compare(
                    "plan against its application",
                    &planned
                        .clone()
                        .map(|(_, record)| (record.revision, record.events)),
                    &real,
                );
                self.replicate(&planned, tally);
                if let Ok((revision, events)) = &real {
                    let (revision, events) = (*revision, events.clone());
                    if !events.is_empty() {
                        tally.reach("revoke deleting keys");
                    }
                    self.record_live(revision, &events);
                }
            }
            82..=92 => {
                self.now += rng.below(15);
                let planned = self
                    .real
                    .plan_expire(Timestamp::from_millis(self.now))
                    .map(|record| ((), record));
                self.replicate(&planned, tally);
                let real = self.real.expire(Timestamp::from_millis(self.now)).unwrap();
                let record = planned.unwrap().1;
                tally.compare(
                    "plan against its application",
                    &(
                        record.ended().collect::<Vec<_>>(),
                        record.revision,
                        &record.events,
                    ),
                    &(real.expired.clone(), real.revision, &real.events),
                );
                let (expired, revision, events) = self.model.expire(self.now);
                tally.compare(
                    "lease expiry",
                    &(&real.expired, real.revision, &real.events),
                    &(&expired, revision, &events),
                );
                if !real.events.is_empty() {
                    tally.reach("expiry deleting keys");
                }
                self.record_live(real.revision, &real.events);
            }
            93..=96 => {
                let (low, high) = (self.model.compacted, self.model.revision());
                let target = match rng.below(10) {
                    0 => low.saturating_sub(1),
                    1 => high + 1,
                    _ => low + rng.below(high - low + 1),
                };
                let real = self.real.compact(Revision::new(target));
                tally.compare("compaction", &real, &self.model.compact(target));
                tally.compare(
                    "compaction",
                    &self.replica.compact(Revision::new(target)),
                    &real,
                );
                tally.reach(if real.is_ok() {
                    "compaction"
                } else {
                    "compaction refused"
                });
            }
            _ => {
                let bytes = self.real.snapshot_bytes().unwrap();
                let back = MvccState::from_snapshot_bytes(&bytes).unwrap();
                tally.compare("snapshot round trip", &back, &self.real);
                tally.compare("snapshot bytes", &back.snapshot_bytes().unwrap(), &bytes);
                self.real = back;
                tally.reach("snapshot round trip");
            }
        }
        tally.compare(
            "revision",
            &self.real.revision().get(),
            &self.model.revision(),
        );
        tally.compare(
            "compacted revision",
            &self.real.compacted().get(),
            &self.model.compacted,
        );
        // Fed nothing but records, the replica is the state the real one
        // is: every version of every key, every lease.
        tally.compare("replica fed by records", &self.replica, &self.real);
    }

    /// Compares everything that can be read.
    fn sweep(&self, tally: &mut Tally) {
        let (real, model) = (&self.real, &self.model);
        let top = model.revision() + 1;
        let ats = (0..=top).map(|r| Some(Revision::new(r))).chain([None]);
        let absent: &[u8] = b"/a/9";

        for at in ats.clone() {
            for key in KEYS.iter().chain([&absent]) {
                let got = real.get_at(key, at);
                if matches!(got, Err(StoreError::Compacted { .. })) {
                    tally.reach("read below the compacted revision");
                }
                tally.compare("read at a revision", &got, &model.get(key, at));
            }
        }

        for at in ats {
            for prefix in PREFIXES {
                for limit in [1, 2, 3, 50] {
                    // Page through, as a client would.
                    let mut after: Option<Vec<u8>> = None;
                    loop {
                        let real_page = real.range_at(prefix, at, after.as_deref(), limit);
                        let model_page = model.range(prefix, at, after.as_deref(), limit);
                        tally.compare("range page at a revision", &real_page, &model_page);
                        match real_page {
                            Ok(page) if page.more => {
                                tally.reach("range page with more");
                                after = page.kvs.last().map(|kv| kv.key.clone());
                            }
                            _ => break,
                        }
                    }
                }
            }
        }

        for from in 0..=top {
            let from_revision = Revision::new(from);
            let whole = real.history(from_revision);
            tally.compare("history", &whole, &model.history(b"", from));
            if let Ok(whole) = &whole {
                // Replayed history against what was returned live.
                let live: Vec<(Revision, Vec<WatchEvent>)> = self
                    .live
                    .range(from_revision..)
                    .map(|(r, e)| (*r, e.clone()))
                    .collect();
                tally.compare("history against live events", whole, &live);
            }
            for prefix in [&b"/a/"[..], b"/b/", b"/a/x/", b"/zz/"] {
                tally.compare(
                    "history under a prefix",
                    &real.history_under(prefix, from_revision),
                    &model.history(prefix, from),
                );
            }
        }

        tally.compare("consistency check", &real.check(), &Vec::<String>::new());
        let leases: Vec<u64> = real.leases().keys().map(|id| id.get()).collect();
        tally.compare(
            "leases held",
            &leases,
            &model.leases.keys().copied().collect::<Vec<_>>(),
        );
        for (id, lease) in real.leases() {
            let expected = &model.leases[&id.get()];
            tally.compare(
                "lease expiry",
                &lease.expires_at.as_millis(),
                &expected.expires_at,
            );
        }
    }
}

const SEEDS: u64 = 24;
const STEPS: usize = 300;
const SWEEP_EVERY: usize = 50;

#[test]
fn mvcc_state_agrees_with_the_reference_model() {
    let mut tally = Tally::default();
    let mut steps = 0;
    for seed in 0..SEEDS {
        let mut rng = Rng(0x5eed_0000 + seed);
        let mut run = Run {
            real: MvccState::default(),
            replica: MvccState::default(),
            model: Model::new(StoreLimits::default()),
            live: BTreeMap::new(),
            now: 0,
        };
        for step in 1..=STEPS {
            run.step(&mut rng, &mut tally);
            steps += 1;
            if step % SWEEP_EVERY == 0 {
                run.sweep(&mut tally);
            }
        }
    }

    let total: u64 = tally.checks.values().sum();
    let wrong: u64 = tally.disagreements.values().sum();
    println!("{steps} steps over {SEEDS} seeds: {total} comparisons, {wrong} disagreements");
    println!(
        "{:<34} {:>10} {:>14}",
        "compared", "checks", "disagreements"
    );
    for (what, checks) in &tally.checks {
        println!(
            "{what:<34} {checks:>10} {:>14}",
            tally.disagreements.get(what).unwrap_or(&0)
        );
    }
    println!("\n{:<34} {:>10}", "reached", "times");
    for (corner, times) in &tally.reached {
        println!("{corner:<34} {times:>10}");
    }
    assert_eq!(
        wrong,
        0,
        "{} disagreement(s), first:\n{}",
        wrong,
        tally.first.join("\n")
    );

    // The workloads must have reached every corner, often enough to mean
    // something.
    for corner in [
        "success branch",
        "failure branch",
        "transaction without change",
        "put creating a key",
        "put replacing a value",
        "delete",
        "refused: unknown lease",
        "refused: invalid request",
        "keepalive kept",
        "keepalive refused",
        "revoke deleting keys",
        "expiry deleting keys",
        "compaction",
        "compaction refused",
        "snapshot round trip",
        "read below the compacted revision",
        "range page with more",
    ] {
        let times = tally.reached.get(corner).copied().unwrap_or(0);
        assert!(
            times >= 5,
            "the workloads reached `{corner}` only {times} time(s)"
        );
    }
    for what in [
        "read at a revision",
        "range page at a revision",
        "history",
        "history against live events",
        "plan against its application",
        "record applied to the replica",
        "replica fed by records",
    ] {
        assert!(
            tally.checks[what] >= 1_000,
            "only {} checks of {what}",
            tally.checks[what]
        );
    }
}

/// The comparison itself must be able to fail: a model that is wrong in
/// one small way is caught.
#[test]
fn the_comparison_catches_a_wrong_answer() {
    let mut real = MvccState::default();
    let mut model = Model::new(StoreLimits::default());
    let txn = TxnRequest::when([]).then([Op::put(b"k", b"v")]);
    let mut tally = Tally::default();
    let real_answer = real.apply_txn(&txn);
    let model_answer = model.apply_txn(&txn);
    tally.compare("transaction", &real_answer, &model_answer);
    // Break the model: its key is one version further on.
    model
        .states
        .last_mut()
        .unwrap()
        .get_mut(&b"k"[..])
        .unwrap()
        .version = 2;
    tally.compare("read", &real.get_at(b"k", None), &model.get(b"k", None));
    assert_eq!(tally.disagreements.get("transaction"), None);
    assert_eq!(tally.disagreements.get("read"), Some(&1));
}
