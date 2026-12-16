//! The mirror: the engine's in-memory copy of everything a cycle
//! reads.
//!
//! A cycle reads a [`CycleInputs`]; the truth is in the store. A
//! [`Mirror`] is built from the store once, by [`Mirror::load`], and
//! then kept current by one watch on the `/v1/` prefix: every
//! [`WatchResponse`] is the events of one store transaction, and
//! [`Mirror::apply`] turns them into one [`DeltaBatch`] for the
//! cluster snapshot and updates everything else beside it.
//! [`Mirror::cycle_inputs`] hands the lot to a cycle.
//!
//! [`MirrorFeed`] ties the three together for a caller that just wants
//! a current mirror: it loads, watches, applies, and loads again when
//! it must.
//!
//! # What is stored where
//!
//! | Key | Value | Becomes |
//! | --- | --- | --- |
//! | `/v1/topology/{name}` | [`TopologySpec`], exactly one | `topology` |
//! | `/v1/policy/{name}:{version}` | [`PolicyConfig`] | `policy` |
//! | `/v1/health/{component}` | [`HealthRecord`] | `snapshot` |
//! | `/v1/allocation/{id}` | [`Allocation`] | `snapshot`, `allocation_revs` |
//! | `/v1/reservation/{id}` | [`Reservation`] | `snapshot` |
//! | `/v1/gpu_claim/{gpu}` | [`AllocationId`] | `claims` |
//! | `/v1/workload/{id}` | [`WorkloadRecord`] | `records`, `workloads`, `queues`, `quota` |
//! | `/v1/queue/{id}`, `/v1/tenant/{id}` | [`Queue`], [`Tenant`] | `queue_registry` |
//! | `/v1/priority_class/{name}` | [`PriorityClass`] | `priorities` |
//! | `/v1/carry/current` | [`CarryState`] | `carry` |
//! | `/v1/meta/usage-history` | [`UsageRecord`] | `history` |
//!
//! The queues are not stored as such. Each workload's key holds a
//! [`WorkloadRecord`]: its spec and where it stands, and the
//! [`QueueState`] is rebuilt from those. The quota ledger is recounted
//! from the queues.
//!
//! # Reloading
//!
//! Three things make the caller load again and watch from the new
//! revision:
//!
//! * [`MirrorChange::needs_reload`]: a queue, tenant, priority class,
//!   topology or policy key changed, or a health record was deleted.
//!   The rest of that transaction has been applied, but the registries
//!   are those of the last load.
//! * An error from [`Mirror::apply`]. The mirror may then hold part of
//!   a transaction and refuses further use.
//! * A [`StoreError::Compacted`] from the watch: the watcher fell so
//!   far behind that the store let it go, or history the mirror has
//!   not seen was compacted away.
//!
//! [`MirrorFeed`] does all three by itself.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use topsched_core::cycle::CycleInputs;
use topsched_core::index::occupies;
use topsched_core::model::gpu::GpuModel;
use topsched_core::prelude::{
    Allocation, AllocationId, CarryState, ClusterSnapshot, Delta, DeltaBatch, Epoch, GpuId,
    HealthRecord, PendingEntry, PolicyConfig, PriorityClass, PriorityRegistry, Queue, QueueId,
    QueueRegistry, QueueState, QuotaLedger, Reservation, ReservationId, ReservationState, Revision,
    RunningEntry, Signal, Tenant, Timestamp, Topology, UsageHistory, Workload, WorkloadId,
};
use topsched_core::topology::TopologySpec;
use topsched_store::codec::{AnyCodec, Codec, SCHEMA_V1};
use topsched_store::keys::{prefix, Key, KeyKind, ROOT};
use topsched_store::watch::{EventKind, WatchEvent, WatchResponse, WatchStream};
use topsched_store::{KeyValue, KvStore, StoreError};

use crate::config::PolicyRef;
use crate::{EngineError, Result};

/// The ID of the meta key that holds the [`UsageRecord`].
pub const USAGE_KEY: &str = "usage-history";

/// How many keys [`Mirror::load`] reads at a time.
pub const LOAD_PAGE_SIZE: u32 = 1_000;

/// How often [`Mirror::load`] starts over when the revision it reads
/// at is compacted away under it, before it gives up.
pub const LOAD_ATTEMPTS: u32 = 3;

/// How many findings of one kind [`Mirror::check`] spells out before it
/// only counts them.
const MAX_FINDINGS_PER_KIND: usize = 16;

/// Where a workload stands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkloadStatus {
    /// Handed in and not yet seen by a cycle: the next cycle takes it
    /// into its queue.
    Submitted,
    /// Waiting to be placed.
    Pending(PendingEntry),
    /// Holding GPUs.
    Running {
        /// The entry the workload waited with when it started; it goes
        /// back to waiting with it if it is preempted.
        started: PendingEntry,
        /// How it runs.
        running: RunningEntry,
    },
    /// Finished, withdrawn or refused for good. Kept for the record;
    /// cycles are not shown it.
    Ended,
}

impl WorkloadStatus {
    /// The status's name as serialized, for example `pending`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Submitted => "submitted",
            Self::Pending(_) => "pending",
            Self::Running { .. } => "running",
            Self::Ended => "ended",
        }
    }

    /// Whether the workload waits for GPUs: submitted or pending.
    #[must_use]
    pub fn is_waiting(&self) -> bool {
        matches!(self, Self::Submitted | Self::Pending(_))
    }
}

/// What a workload's key holds: its spec and where it stands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadRecord {
    /// The workload as it was handed in.
    pub spec: Workload,
    /// Where it stands.
    pub status: WorkloadStatus,
}

impl WorkloadRecord {
    /// The record of a workload that was just handed in.
    #[must_use]
    pub fn submitted(spec: Workload) -> Self {
        Self {
            spec,
            status: WorkloadStatus::Submitted,
        }
    }

    /// Whether cycles are shown the workload: every status but
    /// [`WorkloadStatus::Ended`].
    #[must_use]
    pub fn is_live(&self) -> bool {
        !matches!(self.status, WorkloadStatus::Ended)
    }

    /// Checks that the record is one a queue entry can be made of, for
    /// the workload `id` it is stored under.
    ///
    /// # Errors
    ///
    /// Says what is wrong: the spec or an entry is of another workload,
    /// a running entry is in another queue than the entry it started
    /// from, or says it borrowed more GPUs than it holds.
    pub fn validate(&self, id: &WorkloadId) -> core::result::Result<(), String> {
        if self.spec.id() != id {
            return Err(format!("holds the spec of workload {}", self.spec.id()));
        }
        let of_other = |what: &str, found: &WorkloadId| {
            if found == id {
                Ok(())
            } else {
                Err(format!("holds the {what} entry of workload {found}"))
            }
        };
        match &self.status {
            WorkloadStatus::Submitted | WorkloadStatus::Ended => Ok(()),
            WorkloadStatus::Pending(entry) => of_other("pending", &entry.workload),
            WorkloadStatus::Running { started, running } => {
                of_other("pending", &started.workload)?;
                of_other("running", &running.workload)?;
                if running.queue != started.queue {
                    return Err(format!(
                        "waited in queue {} and runs in queue {}",
                        started.queue, running.queue
                    ));
                }
                if running.borrowed > running.gpus {
                    return Err(format!(
                        "borrowed {} GPUs and holds {}",
                        running.borrowed, running.gpus
                    ));
                }
                Ok(())
            }
        }
    }
}

/// The GPU time one queue has used of one model, as stored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageEntry {
    /// The queue.
    pub queue: QueueId,
    /// The GPU model.
    pub model: GpuModel,
    /// The decayed use, in GPU-milliseconds.
    pub gpu_ms: u64,
}

/// The stored form of a [`UsageHistory`]: what each queue has used, as
/// of a time.
///
/// The history's half-life is the policy's and is not stored. Neither
/// is the fraction of a decay step the history had carried, less than
/// 1/64 of a half-life: a history read back starts its next step
/// afresh. Whoever writes the record at every charge therefore moves
/// `last_update` forward by whole steps only, as
/// [`build_txn`](crate::commit::build_txn) does.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageRecord {
    /// The time the use is counted as of.
    pub last_update: Timestamp,
    /// The use, by queue and model. Entries of nothing are left out.
    pub usage: Vec<UsageEntry>,
}

impl UsageRecord {
    /// What `history` says of `queues`, to be stored.
    #[must_use]
    pub fn capture<'a>(
        history: &UsageHistory,
        queues: impl IntoIterator<Item = &'a QueueId>,
    ) -> Self {
        let mut usage = Vec::new();
        for queue in queues {
            for (model, gpu_ms) in history.usage_of(queue) {
                if gpu_ms > 0 {
                    usage.push(UsageEntry {
                        queue: queue.clone(),
                        model: model.clone(),
                        gpu_ms,
                    });
                }
            }
        }
        Self {
            last_update: history.last_update(),
            usage,
        }
    }

    /// The history this record describes, decaying as `policy` says.
    #[must_use]
    pub fn restore(&self, policy: &PolicyConfig) -> UsageHistory {
        let mut history = UsageHistory::new(&policy.admission, self.last_update);
        for entry in &self.usage {
            history.charge(&entry.queue, &entry.model, entry.gpu_ms);
        }
        history
    }
}

/// What one [`Mirror::apply`], or several taken together, changed: what
/// the triggers need to know to decide whether a cycle should run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MirrorChange {
    /// The revision the mirror is at.
    pub revision: Revision,
    /// How many store events were taken in.
    pub events: usize,
    /// Workloads that started to wait: handed in, or back from running.
    /// A waiting workload whose record was only updated is not counted.
    pub new_pending: u32,
    /// GPUs that allocations stopped holding, and GPUs that
    /// reservations stopped claiming.
    pub released_gpus: u32,
    /// Whether a component's health changed.
    pub health_changed: bool,
    /// Whether something changed that lifecycle signals are about: an
    /// allocation appeared, moved to another state or went away, or a
    /// workload started or stopped running.
    pub signals_relevant: bool,
    /// Whether the leader key changed.
    pub leader_changed: bool,
    /// Whether the mirror must be loaded again: see the
    /// [module documentation](self#reloading).
    pub needs_reload: bool,
    /// Whether the mirror was loaded again. Only a [`MirrorFeed`] sets
    /// this; anything may then have changed.
    pub reloaded: bool,
}

impl MirrorChange {
    /// No change, at `revision`.
    #[must_use]
    pub fn none(revision: Revision) -> Self {
        Self {
            revision,
            ..Self::default()
        }
    }

    /// Whether the change is a reason to run a cycle: there is new
    /// work, room, a health change or movement in a lifecycle, or
    /// everything was loaded afresh.
    #[must_use]
    pub fn wants_cycle(&self) -> bool {
        self.new_pending > 0
            || self.released_gpus > 0
            || self.health_changed
            || self.signals_relevant
            || self.needs_reload
            || self.reloaded
    }

    /// Whether nothing at all was taken in.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events == 0 && !self.reloaded
    }

    /// Adds `later`, a change that came after this one, to it.
    pub fn merge(&mut self, later: &Self) {
        self.revision = self.revision.max(later.revision);
        self.events += later.events;
        self.new_pending = self.new_pending.saturating_add(later.new_pending);
        self.released_gpus = self.released_gpus.saturating_add(later.released_gpus);
        self.health_changed |= later.health_changed;
        self.signals_relevant |= later.signals_relevant;
        self.leader_changed |= later.leader_changed;
        self.needs_reload |= later.needs_reload;
        self.reloaded |= later.reloaded;
    }
}

/// One GPU on which the claims and the allocations disagree: see
/// [`Mirror::claim_mismatches`].
///
/// The claim keys are what keeps two allocations off one GPU at commit
/// time, and the allocations are what the scheduler places around, so
/// each kind of disagreement is a different hazard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClaimMismatch {
    /// An allocation holds the GPU and nothing claims it: nothing in
    /// the store keeps another allocation off it.
    Unclaimed {
        /// The GPU.
        gpu: GpuId,
        /// The allocation that holds it.
        holder: AllocationId,
    },
    /// An allocation holds the GPU and another has the claim.
    ClaimedByAnother {
        /// The GPU.
        gpu: GpuId,
        /// The allocation that holds it.
        holder: AllocationId,
        /// The allocation the claim names.
        claimant: AllocationId,
    },
    /// The GPU is claimed by an allocation that does not hold it: the
    /// scheduler sees it free, and no commit can take it.
    Orphan {
        /// The GPU.
        gpu: GpuId,
        /// The allocation the claim names.
        claimant: AllocationId,
    },
    /// Two allocations hold the GPU. A snapshot refuses this, so a
    /// loaded mirror never shows it.
    HeldTwice {
        /// The GPU.
        gpu: GpuId,
        /// One of the allocations.
        first: AllocationId,
        /// The other.
        second: AllocationId,
    },
}

impl ClaimMismatch {
    /// The GPU the mismatch is about.
    #[must_use]
    pub fn gpu(&self) -> GpuId {
        match self {
            Self::Unclaimed { gpu, .. }
            | Self::ClaimedByAnother { gpu, .. }
            | Self::Orphan { gpu, .. }
            | Self::HeldTwice { gpu, .. } => *gpu,
        }
    }
}

impl fmt::Display for ClaimMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unclaimed { gpu, holder } => {
                write!(
                    f,
                    "GPU {gpu} is held by allocation {holder} and not claimed"
                )
            }
            Self::ClaimedByAnother {
                gpu,
                holder,
                claimant,
            } => write!(
                f,
                "GPU {gpu} is held by allocation {holder} and claimed by {claimant}"
            ),
            Self::Orphan { gpu, claimant } => write!(
                f,
                "GPU {gpu} is claimed by allocation {claimant}, which does not hold it"
            ),
            Self::HeldTwice { gpu, first, second } => {
                write!(f, "GPU {gpu} is held by allocations {first} and {second}")
            }
        }
    }
}

/// The engine's copy of everything a cycle reads. See the
/// [module documentation](self).
///
/// The fields are public, to be read. Whoever writes to them answers
/// for what [`check`](Self::check) then says.
#[derive(Clone, Debug)]
pub struct Mirror {
    /// The store revision the mirror is at.
    pub revision: Revision,
    /// The cluster's topology.
    pub topology: Arc<Topology>,
    /// The cluster: health, allocations and reservations, indexed.
    pub snapshot: ClusterSnapshot,
    /// The spec of every workload cycles are shown, by ID.
    pub workloads: BTreeMap<WorkloadId, Workload>,
    /// Every workload's record, with the revision it was written at.
    pub records: BTreeMap<WorkloadId, (WorkloadRecord, Revision)>,
    /// Who waits and who runs: rebuilt from `records`.
    pub queues: QueueState,
    /// What each queue holds: recounted from `queues`.
    pub quota: QuotaLedger,
    /// What each queue has used.
    pub history: UsageHistory,
    /// The priority classes.
    pub priorities: PriorityRegistry,
    /// The queues and their tenants.
    pub queue_registry: QueueRegistry,
    /// The policy cycles run under.
    pub policy: PolicyConfig,
    /// What the last cycle left unfinished.
    pub carry: CarryState,
    /// The revision each allocation's key was last written at: what a
    /// commit compares against to change the allocation only if nobody
    /// else has.
    pub allocation_revs: BTreeMap<AllocationId, Revision>,
    /// The GPU claims: which allocation holds each claimed GPU.
    pub claims: BTreeMap<GpuId, AllocationId>,
    /// Whether the mirror must be loaded again before its registries,
    /// topology or policy can be trusted. Set by [`apply`](Self::apply)
    /// and never cleared: a new mirror takes this one's place.
    pub needs_reload: bool,
    /// Why the mirror can no longer be used, if it cannot.
    broken: Option<String>,
}

fn mirror_error(what: impl fmt::Display) -> EngineError {
    EngineError::Mirror(what.to_string())
}

fn decode<T: DeserializeOwned>(kv: &KeyValue) -> Result<T> {
    AnyCodec::default()
        .decode_as(&kv.value, SCHEMA_V1)
        .map_err(|error| {
            mirror_error(format_args!(
                "{}: {error}",
                String::from_utf8_lossy(&kv.key)
            ))
        })
}

/// Every key under `prefix` as it was at `at`, in key order.
fn read_all<S: KvStore + ?Sized>(store: &S, prefix: &[u8], at: Revision) -> Result<Vec<KeyValue>> {
    let mut all = Vec::new();
    let mut after: Option<Vec<u8>> = None;
    loop {
        let page = store.range(prefix, Some(at), after.as_deref(), LOAD_PAGE_SIZE)?;
        let more = page.more;
        after = page.kvs.last().map(|kv| kv.key.clone());
        all.extend(page.kvs);
        if !more || after.is_none() {
            return Ok(all);
        }
    }
}

/// Every value of `kind` at `at`, with its key, in key order.
///
/// A key that does not follow the schema is left out, as
/// [`Mirror::apply`] leaves out an event on one: the store takes any
/// bytes for a key, and such a key is nobody's the mirror knows.
fn read_kind<S: KvStore + ?Sized, T: DeserializeOwned>(
    store: &S,
    kind: KeyKind,
    at: Revision,
) -> Result<Vec<(Key, T, Revision)>> {
    let mut values = Vec::new();
    for kv in read_all(store, &prefix(kind), at)? {
        let Ok(key) = Key::parse(&kv.key) else {
            continue;
        };
        values.push((key, decode(&kv)?, kv.mod_revision));
    }
    Ok(values)
}

fn under_wrong_key(key: &Key, found: impl fmt::Display) -> EngineError {
    mirror_error(format_args!("{key} holds {found}"))
}

/// The queues the records describe.
fn rebuild_queues(
    records: &BTreeMap<WorkloadId, (WorkloadRecord, Revision)>,
) -> core::result::Result<QueueState, String> {
    let mut queues = QueueState::new();
    for (id, (record, _)) in records {
        enter(&mut queues, id, record)?;
    }
    Ok(queues)
}

/// Puts workload `id`, which the queues do not know, into them as
/// `record` says.
fn enter(
    queues: &mut QueueState,
    id: &WorkloadId,
    record: &WorkloadRecord,
) -> core::result::Result<(), String> {
    let refused = |error: &dyn fmt::Display| format!("workload {id}: {error}");
    record.validate(id).map_err(|why| refused(&why))?;
    match &record.status {
        WorkloadStatus::Submitted | WorkloadStatus::Ended => Ok(()),
        WorkloadStatus::Pending(entry) => queues.submit(entry.clone()).map_err(|e| refused(&e)),
        WorkloadStatus::Running { started, running } => {
            queues.submit(started.clone()).map_err(|e| refused(&e))?;
            queues.start(id, running.clone()).map_err(|e| refused(&e))
        }
    }
}

/// Takes workload `id` out of the queues, wherever it is in them.
fn leave(queues: &mut QueueState, id: &WorkloadId) {
    if queues.pending().contains_key(id) {
        let _ = queues.withdraw(id);
    } else if queues.running().contains_key(id) {
        // The time only decides the GPU time `finish` reports, which
        // nobody reads here.
        let _ = queues.finish(id, Timestamp::UNIX_EPOCH);
    }
}

/// The ledger of `registry`, charged with what runs in `queues`.
fn recount_quota(
    registry: &QueueRegistry,
    queues: &QueueState,
) -> core::result::Result<QuotaLedger, String> {
    let mut quota = QuotaLedger::new(registry);
    quota
        .rebuild(queues)
        .map_err(|error| format!("quota: {error}"))?;
    Ok(quota)
}

fn live_specs(
    records: &BTreeMap<WorkloadId, (WorkloadRecord, Revision)>,
) -> BTreeMap<WorkloadId, Workload> {
    records
        .iter()
        .filter(|(_, (record, _))| record.is_live())
        .map(|(id, (record, _))| (id.clone(), record.spec.clone()))
        .collect()
}

/// Whether `new` is `old` moved to another state it may move to, and
/// nothing else.
fn only_allocation_state_moved(old: &Allocation, new: &Allocation) -> bool {
    old.state() != new.state()
        && old.state().can_transition_to(new.state())
        && old.workload() == new.workload()
        && old.attempt() == new.attempt()
        && old.epoch() == new.epoch()
        && old.ranks() == new.ranks()
        && old.partitions() == new.partitions()
        && old.isolation() == new.isolation()
        && old.bandwidth() == new.bandwidth()
        && old.spares() == new.spares()
}

fn only_reservation_state_moved(old: &Reservation, new: &Reservation) -> bool {
    old.state() != new.state()
        && old.state().can_transition_to(new.state())
        && old.workload() == new.workload()
        && old.claims() == new.claims()
        && old.created_at() == new.created_at()
        && old.expected_start() == new.expected_start()
        && old.expires_at() == new.expires_at()
}

/// The GPUs `allocation` holds: all of them while it occupies, none
/// once it has ended.
pub(crate) fn held_gpus(allocation: &Allocation) -> Vec<GpuId> {
    if occupies(allocation.state()) {
        allocation.gpus()
    } else {
        Vec::new()
    }
}

fn claimed_gpus(reservation: &Reservation) -> u32 {
    if reservation.state() == ReservationState::Active {
        reservation.total_gpus()
    } else {
        0
    }
}

fn count_u32(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// The changes of one transaction, decoded and sorted out, before any
/// of them is made.
#[derive(Default)]
struct Staged {
    removes: Vec<Delta>,
    moves: Vec<Delta>,
    adds: Vec<Delta>,
    health: Vec<Delta>,
    allocation_revs: Vec<(AllocationId, Option<Revision>)>,
    records: Vec<(WorkloadId, Option<(WorkloadRecord, Revision)>)>,
    claims: Vec<(GpuId, Option<AllocationId>)>,
    carry: Option<CarryState>,
    usage: Option<Option<UsageRecord>>,
    change: MirrorChange,
}

impl Mirror {
    /// Builds a mirror of `store` as it is now.
    ///
    /// Everything is read at one revision, so the parts agree with each
    /// other as they did in the store at that moment; the mirror's
    /// `revision` is that revision, and a watch from the one after it
    /// continues without a gap.
    ///
    /// If the store is compacted past that revision while it is being
    /// read, the load starts over, up to [`LOAD_ATTEMPTS`] times.
    ///
    /// # Errors
    ///
    /// * [`EngineError::Bootstrap`] if the store holds no topology or
    ///   more than one, a topology that cannot be built, or no policy
    ///   `policy_ref` names, or an invalid one.
    /// * [`EngineError::Mirror`] if a value cannot be decoded or is
    ///   stored under another object's key, or the parts contradict
    ///   each other: two allocations hold one GPU, a workload runs in a
    ///   queue that does not exist.
    /// * [`EngineError::Store`] if the store fails.
    pub fn load<S: KvStore + ?Sized>(store: &S, policy_ref: &PolicyRef) -> Result<Self> {
        let mut attempt = 1;
        loop {
            match Self::load_at(store, policy_ref, store.current_revision()) {
                Err(EngineError::Store(StoreError::Compacted { .. }))
                    if attempt < LOAD_ATTEMPTS =>
                {
                    attempt += 1;
                }
                loaded => return loaded,
            }
        }
    }

    fn load_at<S: KvStore + ?Sized>(
        store: &S,
        policy_ref: &PolicyRef,
        at: Revision,
    ) -> Result<Self> {
        let bootstrap = |what: fmt::Arguments<'_>| EngineError::Bootstrap(what.to_string());

        // The topology.
        let mut topologies: Vec<(Key, TopologySpec, Revision)> =
            read_kind(store, KeyKind::Topology, at)?;
        let spec = match topologies.len() {
            1 => topologies.remove(0).1,
            0 => return Err(bootstrap(format_args!("the store holds no topology"))),
            found => {
                return Err(bootstrap(format_args!(
                    "the store holds {found} topologies; the engine schedules one cluster"
                )))
            }
        };
        let topology = topsched_core::topology::loader::from_spec(&spec)
            .map(Arc::new)
            .map_err(|error| bootstrap(format_args!("the stored topology: {error}")))?;

        // The policy.
        let policy_key = Key::policy(&policy_ref.name, policy_ref.version)
            .map_err(|error| EngineError::Config(format!("policy.name: {error}")))?;
        let policy: PolicyConfig = match store.get(&policy_key.to_bytes(), Some(at))? {
            Some(kv) => decode(&kv)?,
            None => {
                return Err(bootstrap(format_args!(
                    "the store holds no policy {}@{}",
                    policy_ref.name, policy_ref.version
                )))
            }
        };
        if policy.name != policy_ref.name || policy.version != policy_ref.version {
            return Err(under_wrong_key(
                &policy_key,
                format_args!("policy {}", policy.label()),
            ));
        }
        policy
            .validate()
            .map_err(|error| bootstrap(format_args!("policy {}: {error}", policy.label())))?;

        // The cluster.
        let mut health = Vec::new();
        for (key, record, _) in read_kind::<_, HealthRecord>(store, KeyKind::Health, at)? {
            if key.component().map_err(mirror_error)? != record.component() {
                return Err(under_wrong_key(
                    &key,
                    format_args!("the health of {}", record.component()),
                ));
            }
            health.push(record);
        }
        let mut allocations = Vec::new();
        let mut allocation_revs = BTreeMap::new();
        for (key, allocation, revision) in
            read_kind::<_, Allocation>(store, KeyKind::Allocation, at)?
        {
            if key.id() != allocation.id().as_str() {
                return Err(under_wrong_key(
                    &key,
                    format_args!("allocation {}", allocation.id()),
                ));
            }
            allocation_revs.insert(allocation.id().clone(), revision);
            allocations.push(allocation);
        }
        let mut reservations = Vec::new();
        for (key, reservation, _) in read_kind::<_, Reservation>(store, KeyKind::Reservation, at)? {
            if key.id() != reservation.id().as_str() {
                return Err(under_wrong_key(
                    &key,
                    format_args!("reservation {}", reservation.id()),
                ));
            }
            reservations.push(reservation);
        }
        let snapshot = ClusterSnapshot::from_parts(
            Arc::clone(&topology),
            Arc::new(policy.index.clone()),
            at,
            health,
            allocations,
            reservations,
        )
        .map_err(|error| mirror_error(format_args!("the stored cluster: {error}")))?;

        let mut claims = BTreeMap::new();
        for (key, allocation, _) in read_kind::<_, AllocationId>(store, KeyKind::GpuClaim, at)? {
            claims.insert(key.gpu().map_err(mirror_error)?, allocation);
        }

        // The registries.
        let mut classes = Vec::new();
        for (key, class, _) in read_kind::<_, PriorityClass>(store, KeyKind::PriorityClass, at)? {
            if key.id() != class.name.as_str() {
                return Err(under_wrong_key(
                    &key,
                    format_args!("priority class {}", class.name),
                ));
            }
            classes.push(class);
        }
        let priorities = PriorityRegistry::new(classes).map_err(mirror_error)?;
        let mut queue_list = Vec::new();
        for (key, queue, _) in read_kind::<_, Queue>(store, KeyKind::Queue, at)? {
            if key.id() != queue.id().as_str() {
                return Err(under_wrong_key(&key, format_args!("queue {}", queue.id())));
            }
            queue_list.push(queue);
        }
        let mut tenants = Vec::new();
        for (key, tenant, _) in read_kind::<_, Tenant>(store, KeyKind::Tenant, at)? {
            if key.id() != tenant.id.as_str() {
                return Err(under_wrong_key(&key, format_args!("tenant {}", tenant.id)));
            }
            tenants.push(tenant);
        }
        let queue_registry = QueueRegistry::new(queue_list, tenants).map_err(mirror_error)?;

        // The workloads, and what is rebuilt from them.
        let mut records = BTreeMap::new();
        for (key, record, revision) in read_kind::<_, WorkloadRecord>(store, KeyKind::Workload, at)?
        {
            let id = key.workload_id().map_err(mirror_error)?;
            record
                .validate(&id)
                .map_err(|why| mirror_error(format_args!("{key} {why}")))?;
            records.insert(id, (record, revision));
        }
        let queues = rebuild_queues(&records).map_err(mirror_error)?;
        let quota = recount_quota(&queue_registry, &queues).map_err(mirror_error)?;

        // What cycles leave behind.
        let usage_key = Key::meta(USAGE_KEY).map_err(mirror_error)?;
        let history = match store.get(&usage_key.to_bytes(), Some(at))? {
            Some(kv) => decode::<UsageRecord>(&kv)?.restore(&policy),
            None => UsageRecord::default().restore(&policy),
        };
        let carry = match store.get(&Key::carry().to_bytes(), Some(at))? {
            Some(kv) => decode(&kv)?,
            None => CarryState::default(),
        };

        Ok(Self {
            revision: at,
            topology,
            snapshot,
            workloads: live_specs(&records),
            records,
            queues,
            quota,
            history,
            priorities,
            queue_registry,
            policy,
            carry,
            allocation_revs,
            claims,
            needs_reload: false,
            broken: None,
        })
    }

    /// A watch that continues where the mirror is: every change under
    /// `/v1/` after its revision.
    ///
    /// # Errors
    ///
    /// [`EngineError::Store`] holding [`StoreError::Compacted`] if the
    /// store has been compacted past the mirror's revision, so that
    /// what happened since is gone: load again.
    pub fn watch<S: KvStore + ?Sized>(&self, store: &S) -> Result<WatchStream> {
        let from = self.revision.checked_next().unwrap_or(self.revision);
        Ok(store.watch(ROOT.as_bytes(), from)?)
    }

    /// Why the mirror can no longer be used, if an
    /// [`apply`](Self::apply) failed.
    #[must_use]
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// Takes in the events of one store transaction and moves the
    /// mirror to its revision.
    ///
    /// The changes to allocations, reservations and health become one
    /// [`DeltaBatch`] at `resp.revision`:
    ///
    /// * an allocation that is put is added if it is new; moved to its
    ///   new state if only the state changed, in a way states may;
    ///   and removed and added again for any other change. One that
    ///   is deleted is removed. Reservations go the same way;
    /// * a health record that is put is a health delta.
    ///
    /// Whatever the order of the events, the batch removes first, then
    /// moves, then adds: a transaction that frees GPUs and gives them
    /// to another allocation applies. Everything else is updated
    /// beside it: a workload's record replaces its queue entry, and the
    /// quota is recounted if a running workload was touched; GPU
    /// claims, the carried state and the usage history are replaced.
    ///
    /// A progress notification moves the revision and nothing else.
    ///
    /// # Errors
    ///
    /// [`EngineError::Mirror`] if the response is not later than the
    /// mirror, a value cannot be decoded or is stored under another
    /// object's key, or the cluster refuses the batch. The mirror is
    /// then [broken](Self::broken): it may hold part of the
    /// transaction, refuses every later response, and has to be
    /// loaded again.
    pub fn apply(&mut self, resp: &WatchResponse) -> Result<MirrorChange> {
        if let Some(why) = &self.broken {
            return Err(mirror_error(format_args!(
                "the mirror is broken and must be loaded again: {why}"
            )));
        }
        match self.apply_unchecked(resp) {
            Ok(change) => Ok(change),
            Err(error) => {
                self.broken = Some(match &error {
                    EngineError::Mirror(why) => why.clone(),
                    other => other.to_string(),
                });
                Err(error)
            }
        }
    }

    fn apply_unchecked(&mut self, resp: &WatchResponse) -> Result<MirrorChange> {
        if resp.revision <= self.revision {
            if resp.progress {
                // Old news, and true: the mirror is past it.
                return Ok(MirrorChange::none(self.revision));
            }
            return Err(mirror_error(format_args!(
                "events of revision {} arrived at a mirror that is at revision {}",
                resp.revision, self.revision
            )));
        }
        let mut staged = Staged::default();
        for event in &resp.events {
            self.stage(event, &mut staged)?;
        }
        let Staged {
            mut removes,
            moves,
            adds,
            health,
            allocation_revs,
            records,
            claims,
            carry,
            usage,
            mut change,
        } = staged;

        // The cluster. Also for no deltas at all: the snapshot is then
        // the same cluster at a later revision.
        removes.extend(moves);
        removes.extend(adds);
        removes.extend(health);
        let batch = DeltaBatch {
            revision: resp.revision,
            deltas: removes,
        };
        self.snapshot
            .apply_in_place(&batch)
            .map_err(|error| mirror_error(format_args!("revision {}: {error}", resp.revision)))?;
        for (id, revision) in allocation_revs {
            match revision {
                Some(revision) => self.allocation_revs.insert(id, revision),
                None => self.allocation_revs.remove(&id),
            };
        }

        // The workloads.
        let mut recount = false;
        for (id, new) in records {
            let was_running = self.queues.running().contains_key(&id);
            leave(&mut self.queues, &id);
            self.workloads.remove(&id);
            match new {
                Some((record, revision)) => {
                    enter(&mut self.queues, &id, &record).map_err(mirror_error)?;
                    recount |=
                        was_running || matches!(record.status, WorkloadStatus::Running { .. });
                    if record.is_live() {
                        self.workloads.insert(id.clone(), record.spec.clone());
                    }
                    self.records.insert(id, (record, revision));
                }
                None => {
                    recount |= was_running;
                    self.records.remove(&id);
                }
            }
        }
        if recount {
            self.quota = recount_quota(&self.queue_registry, &self.queues).map_err(mirror_error)?;
        }

        // The rest.
        for (gpu, allocation) in claims {
            match allocation {
                Some(allocation) => self.claims.insert(gpu, allocation),
                None => self.claims.remove(&gpu),
            };
        }
        if let Some(carry) = carry {
            self.carry = carry;
        }
        if let Some(usage) = usage {
            self.history = usage.unwrap_or_default().restore(&self.policy);
        }
        self.revision = resp.revision;
        self.needs_reload |= change.needs_reload;
        change.revision = resp.revision;
        change.events = resp.events.len();
        Ok(change)
    }

    /// Decodes one event and files what it changes in `staged`.
    fn stage(&self, event: &WatchEvent, staged: &mut Staged) -> Result<()> {
        // The store takes any bytes for a key. What does not follow
        // the schema is nobody's the mirror knows.
        let Ok(key) = Key::parse(event.key()) else {
            return Ok(());
        };
        let put = event.kind == EventKind::Put;
        let change = &mut staged.change;
        match key.kind() {
            KeyKind::Allocation => {
                let id = key.allocation_id().map_err(mirror_error)?;
                let old = self.snapshot.allocation(&id);
                let new: Option<Allocation> = put.then(|| decode(&event.kv)).transpose()?;
                if let Some(new) = &new {
                    if new.id() != &id {
                        return Err(under_wrong_key(
                            &key,
                            format_args!("allocation {}", new.id()),
                        ));
                    }
                }
                staged
                    .allocation_revs
                    .push((id.clone(), new.as_ref().map(|_| event.kv.mod_revision)));
                let was_held = old.map(held_gpus).unwrap_or_default();
                let now_held = new.as_ref().map(held_gpus).unwrap_or_default();
                match (old, new) {
                    (None, None) => {}
                    (Some(old), Some(new)) if *old == new => {}
                    (None, Some(new)) => {
                        change.signals_relevant = true;
                        staged.adds.push(Delta::AddAllocation(new));
                    }
                    (Some(_), None) => {
                        change.signals_relevant = true;
                        staged.removes.push(Delta::RemoveAllocation(id));
                    }
                    (Some(old), Some(new)) => {
                        change.signals_relevant |= old.state() != new.state();
                        if only_allocation_state_moved(old, &new) {
                            staged.moves.push(Delta::SetAllocationState {
                                id,
                                state: new.state(),
                            });
                        } else {
                            staged.removes.push(Delta::RemoveAllocation(id));
                            staged.adds.push(Delta::AddAllocation(new));
                        }
                    }
                }
                let still: BTreeSet<&GpuId> = now_held.iter().collect();
                let freed = was_held.iter().filter(|gpu| !still.contains(gpu)).count();
                change.released_gpus = change.released_gpus.saturating_add(count_u32(freed));
            }
            KeyKind::Reservation => {
                let id: ReservationId = key.reservation_id().map_err(mirror_error)?;
                let old = self.snapshot.reservation(&id);
                let new: Option<Reservation> = put.then(|| decode(&event.kv)).transpose()?;
                if let Some(new) = &new {
                    if new.id() != &id {
                        return Err(under_wrong_key(
                            &key,
                            format_args!("reservation {}", new.id()),
                        ));
                    }
                }
                let was_claimed = old.map_or(0, claimed_gpus);
                let now_claimed = new.as_ref().map_or(0, claimed_gpus);
                match (old, new) {
                    (None, None) => {}
                    (Some(old), Some(new)) if *old == new => {}
                    (None, Some(new)) => staged.adds.push(Delta::AddReservation(new)),
                    (Some(_), None) => staged.removes.push(Delta::RemoveReservation(id)),
                    (Some(old), Some(new)) => {
                        if only_reservation_state_moved(old, &new) {
                            staged.moves.push(Delta::SetReservationState {
                                id,
                                state: new.state(),
                            });
                        } else {
                            staged.removes.push(Delta::RemoveReservation(id));
                            staged.adds.push(Delta::AddReservation(new));
                        }
                    }
                }
                change.released_gpus = change
                    .released_gpus
                    .saturating_add(was_claimed.saturating_sub(now_claimed));
            }
            KeyKind::Health => {
                change.health_changed = true;
                if put {
                    let record: HealthRecord = decode(&event.kv)?;
                    if key.component().map_err(mirror_error)? != record.component() {
                        return Err(under_wrong_key(
                            &key,
                            format_args!("the health of {}", record.component()),
                        ));
                    }
                    staged.health.push(Delta::Health(record));
                } else {
                    // There is no delta that forgets a record.
                    change.needs_reload = true;
                }
            }
            KeyKind::Workload => {
                let id = key.workload_id().map_err(mirror_error)?;
                let old = self.records.get(&id).map(|(record, _)| &record.status);
                let new: Option<WorkloadRecord> = put.then(|| decode(&event.kv)).transpose()?;
                if let Some(new) = &new {
                    new.validate(&id)
                        .map_err(|why| mirror_error(format_args!("{key} {why}")))?;
                    if new.status.is_waiting() && !old.is_some_and(WorkloadStatus::is_waiting) {
                        change.new_pending = change.new_pending.saturating_add(1);
                    }
                }
                let ran = |status: Option<&WorkloadStatus>| {
                    matches!(status, Some(WorkloadStatus::Running { .. }))
                };
                change.signals_relevant |=
                    ran(old) != ran(new.as_ref().map(|record| &record.status));
                staged
                    .records
                    .push((id, new.map(|record| (record, event.kv.mod_revision))));
            }
            KeyKind::GpuClaim => {
                let gpu = key.gpu().map_err(mirror_error)?;
                let allocation = put.then(|| decode(&event.kv)).transpose()?;
                staged.claims.push((gpu, allocation));
            }
            KeyKind::Carry => {
                staged.carry = Some(if put {
                    decode(&event.kv)?
                } else {
                    CarryState::default()
                });
            }
            KeyKind::Meta => {
                if key.id() == USAGE_KEY {
                    staged.usage = Some(put.then(|| decode(&event.kv)).transpose()?);
                }
            }
            KeyKind::Leader => change.leader_changed = true,
            KeyKind::Queue
            | KeyKind::Tenant
            | KeyKind::PriorityClass
            | KeyKind::Topology
            | KeyKind::Policy => change.needs_reload = true,
        }
        Ok(())
    }

    /// What a cycle at `now` reads, with the `signals` that arrived
    /// since the last one.
    ///
    /// The snapshot, which is most of the mirror, is shared and not
    /// copied; the workloads, the queues and the registries are copied,
    /// which costs time in proportion to the workloads there are.
    #[must_use]
    pub fn cycle_inputs(
        &self,
        signals: Vec<Signal>,
        now: Timestamp,
        epoch: Epoch,
        seed: u64,
    ) -> CycleInputs {
        CycleInputs {
            snapshot: self.snapshot.clone(),
            workloads: self.workloads.clone(),
            queues: self.queues.clone(),
            quota: self.quota.clone(),
            history: self.history.clone(),
            priorities: self.priorities.clone(),
            queue_registry: self.queue_registry.clone(),
            signals,
            carry: self.carry.clone(),
            now,
            epoch,
            seed,
        }
    }

    /// Checks the mirror against itself and returns what does not add
    /// up; nothing, for a sound mirror.
    ///
    /// * The snapshot's indexes agree with a recount from its own
    ///   allocations, reservations and health records
    ///   ([`ClusterSnapshot::check`]), and it is at the mirror's
    ///   revision.
    /// * The GPU claims are exactly the GPUs of the allocations that
    ///   hold hardware: every such GPU is claimed by its allocation,
    ///   and nothing else is claimed.
    /// * The queues are what a rebuild from the records gives, the
    ///   quota what a recount from the queues gives, and the specs
    ///   those of the records.
    /// * Every allocation has the revision of its key, and no other
    ///   revision is kept.
    ///
    /// This recounts everything, in time proportional to the cluster:
    /// it is for tests and for an engine that doubts itself, not for
    /// every cycle.
    #[must_use]
    pub fn check(&self) -> Vec<String> {
        let mut found = Vec::new();
        if let Some(why) = &self.broken {
            found.push(format!("broken: {why}"));
        }
        if self.snapshot.revision() != self.revision {
            found.push(format!(
                "the snapshot is at revision {}, the mirror at {}",
                self.snapshot.revision(),
                self.revision
            ));
        }
        found.extend(
            self.snapshot
                .check()
                .iter()
                .map(|mismatch| format!("snapshot: {mismatch}")),
        );

        // Claims against allocations.
        let claim_findings = self
            .claim_mismatches()
            .iter()
            .map(ToString::to_string)
            .collect();
        report_capped(&mut found, "claims", claim_findings);

        // What is rebuilt from the records.
        match rebuild_queues(&self.records) {
            Ok(rebuilt) => {
                if rebuilt != self.queues {
                    found.push(queue_difference(&rebuilt, &self.queues));
                }
            }
            Err(why) => found.push(format!("queues: the records do not rebuild: {why}")),
        }
        match recount_quota(&self.queue_registry, &self.queues) {
            Ok(recounted) => {
                if recounted != self.quota {
                    found.push("quota: differs from a recount from the queues".to_owned());
                }
            }
            Err(why) => found.push(why),
        }
        if live_specs(&self.records) != self.workloads {
            found.push("workloads: differ from the specs of the records".to_owned());
        }

        let mut rev_findings = Vec::new();
        for id in self.snapshot.allocations().keys() {
            if !self.allocation_revs.contains_key(id) {
                rev_findings.push(format!("allocation {id} has no key revision"));
            }
        }
        for id in self.allocation_revs.keys() {
            if self.snapshot.allocation(id).is_none() {
                rev_findings.push(format!(
                    "a key revision is kept for allocation {id}, which is not in the snapshot"
                ));
            }
        }
        report_capped(&mut found, "allocation revisions", rev_findings);
        found
    }

    /// Every GPU on which the claims and the allocations disagree, in
    /// GPU order within each kind; nothing, if the claims are exactly
    /// the GPUs of the allocations that hold hardware.
    ///
    /// Takes time in proportion to the GPUs held and claimed.
    #[must_use]
    pub fn claim_mismatches(&self) -> Vec<ClaimMismatch> {
        let mut expected: BTreeMap<GpuId, &AllocationId> = BTreeMap::new();
        let mut found = Vec::new();
        for (id, allocation) in self.snapshot.allocations().iter() {
            for gpu in held_gpus(allocation) {
                if let Some(other) = expected.insert(gpu, id) {
                    found.push(ClaimMismatch::HeldTwice {
                        gpu,
                        first: other.clone(),
                        second: id.clone(),
                    });
                }
            }
        }
        for (gpu, holder) in &expected {
            match self.claims.get(gpu) {
                Some(claimant) if claimant == *holder => {}
                Some(claimant) => found.push(ClaimMismatch::ClaimedByAnother {
                    gpu: *gpu,
                    holder: (*holder).clone(),
                    claimant: claimant.clone(),
                }),
                None => found.push(ClaimMismatch::Unclaimed {
                    gpu: *gpu,
                    holder: (*holder).clone(),
                }),
            }
        }
        for (gpu, claimant) in &self.claims {
            if !expected.contains_key(gpu) {
                found.push(ClaimMismatch::Orphan {
                    gpu: *gpu,
                    claimant: claimant.clone(),
                });
            }
        }
        found
    }

    /// Where this mirror and `other` differ, part by part; nothing, if
    /// a cycle would read the same from both.
    ///
    /// The snapshots are compared by what they are made of: revision,
    /// allocations, reservations and health records. Their indexes
    /// follow from those, as [`check`](Self::check) verifies for each.
    #[must_use]
    pub fn differences(&self, other: &Self) -> Vec<String> {
        let mut found = Vec::new();
        let mut differ = |what: &str, same: bool| {
            if !same {
                found.push(what.to_owned());
            }
        };
        differ("revision", self.revision == other.revision);
        differ(
            "snapshot revision",
            self.snapshot.revision() == other.snapshot.revision(),
        );
        differ(
            "topology",
            Arc::ptr_eq(&self.topology, &other.topology)
                || (self.topology.gpu_count() == other.topology.gpu_count()
                    && format!("{:?}", self.topology) == format!("{:?}", other.topology)),
        );
        differ(
            "allocations",
            self.snapshot.allocations() == other.snapshot.allocations(),
        );
        differ(
            "reservations",
            self.snapshot.reservations() == other.snapshot.reservations(),
        );
        differ(
            "health",
            self.snapshot
                .health()
                .records()
                .eq(other.snapshot.health().records()),
        );
        differ("workloads", self.workloads == other.workloads);
        differ("records", self.records == other.records);
        differ("queues", self.queues == other.queues);
        differ("quota", self.quota == other.quota);
        differ("history", self.history == other.history);
        differ("priorities", self.priorities == other.priorities);
        differ(
            "queue registry",
            self.queue_registry == other.queue_registry,
        );
        differ("policy", self.policy == other.policy);
        differ("carry", self.carry == other.carry);
        differ(
            "allocation revisions",
            self.allocation_revs == other.allocation_revs,
        );
        differ("claims", self.claims == other.claims);
        found
    }
}

fn report_capped(found: &mut Vec<String>, kind: &str, mut findings: Vec<String>) {
    let total = findings.len();
    findings.truncate(MAX_FINDINGS_PER_KIND);
    found.extend(
        findings
            .into_iter()
            .map(|finding| format!("{kind}: {finding}")),
    );
    if total > MAX_FINDINGS_PER_KIND {
        found.push(format!(
            "{kind}: and {} more",
            total - MAX_FINDINGS_PER_KIND
        ));
    }
}

fn queue_difference(rebuilt: &QueueState, kept: &QueueState) -> String {
    let ids = |state: &QueueState| -> (BTreeSet<WorkloadId>, BTreeSet<WorkloadId>) {
        (
            state.pending().keys().cloned().collect(),
            state.running().keys().cloned().collect(),
        )
    };
    let (pending, running) = ids(rebuilt);
    let (kept_pending, kept_running) = ids(kept);
    format!(
        "queues: differ from a rebuild from the records \
         ({} pending and {} running by the records, {} and {} kept)",
        pending.len(),
        running.len(),
        kept_pending.len(),
        kept_running.len()
    )
}

/// A mirror that keeps itself current: it loads, watches, applies, and
/// loads again when it must. See the
/// [module documentation](self#reloading).
pub struct MirrorFeed {
    store: Arc<dyn KvStore>,
    policy_ref: PolicyRef,
    mirror: Mirror,
    stream: WatchStream,
    reloads: u64,
    /// A reload is due and has not succeeded yet.
    reload_owed: bool,
}

impl fmt::Debug for MirrorFeed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MirrorFeed")
            .field("policy_ref", &self.policy_ref)
            .field("revision", &self.mirror.revision)
            .field("reloads", &self.reloads)
            .finish_non_exhaustive()
    }
}

/// Loads a mirror and opens the watch that continues it. The store may
/// be compacted between the two; then both are done again.
fn load_and_watch(store: &dyn KvStore, policy_ref: &PolicyRef) -> Result<(Mirror, WatchStream)> {
    let mut attempt = 1;
    loop {
        let mirror = Mirror::load(store, policy_ref)?;
        match mirror.watch(store) {
            Ok(stream) => return Ok((mirror, stream)),
            Err(EngineError::Store(StoreError::Compacted { .. })) if attempt < LOAD_ATTEMPTS => {
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

impl MirrorFeed {
    /// Loads a mirror of `store` and starts to watch.
    ///
    /// # Errors
    ///
    /// As [`Mirror::load`] and [`Mirror::watch`].
    pub fn start(store: Arc<dyn KvStore>, policy_ref: PolicyRef) -> Result<Self> {
        let (mirror, stream) = load_and_watch(&*store, &policy_ref)?;
        Ok(Self {
            store,
            policy_ref,
            mirror,
            stream,
            reloads: 0,
            reload_owed: false,
        })
    }

    /// The mirror, as current as the last [`poll`](Self::poll) or
    /// [`next`](Self::next) made it.
    #[must_use]
    pub fn mirror(&self) -> &Mirror {
        &self.mirror
    }

    /// How often the mirror was loaded again since the feed started.
    #[must_use]
    pub fn reloads(&self) -> u64 {
        self.reloads
    }

    /// Loads the mirror again and watches from its new revision.
    ///
    /// # Errors
    ///
    /// As [`start`](Self::start). The feed then keeps the mirror it
    /// had, and its watch; a later call may succeed.
    pub fn resync(&mut self) -> Result<()> {
        let (mirror, stream) = load_and_watch(&*self.store, &self.policy_ref)?;
        self.mirror = mirror;
        self.stream = stream;
        self.reloads += 1;
        self.reload_owed = false;
        Ok(())
    }

    /// Takes in one item of the watch. `Ok(true)` if the mirror has to
    /// be loaded again.
    fn take(
        &mut self,
        item: topsched_store::Result<WatchResponse>,
        tap: &mut dyn FnMut(&WatchResponse),
        change: &mut MirrorChange,
    ) -> Result<bool> {
        match item {
            Ok(response) => {
                tap(&response);
                match self.mirror.apply(&response) {
                    Ok(applied) => {
                        change.merge(&applied);
                        Ok(applied.needs_reload)
                    }
                    // The mirror says why it broke; a fresh one will
                    // say whether the store itself is at fault.
                    Err(EngineError::Mirror(_)) => Ok(true),
                    Err(error) => Err(error),
                }
            }
            // The watch was let go: what it missed is not coming.
            Err(StoreError::Compacted { .. } | StoreError::WatchClosed) => Ok(true),
            Err(error) => Err(error.into()),
        }
    }

    fn drain(
        &mut self,
        first: Option<topsched_store::Result<WatchResponse>>,
        tap: &mut dyn FnMut(&WatchResponse),
    ) -> Result<MirrorChange> {
        let mut change = MirrorChange::none(self.mirror.revision);
        let mut next = first;
        // A reload that failed before is still due: what the watch has
        // to say to the mirror it would replace no longer matters.
        while !self.reload_owed {
            let Some(item) = next.take().or_else(|| self.stream.try_next()) else {
                break;
            };
            self.reload_owed = self.take(item, tap, &mut change)?;
        }
        if self.reload_owed {
            self.resync()?;
            change.reloaded = true;
            change.needs_reload = false;
        }
        change.revision = self.mirror.revision;
        Ok(change)
    }

    /// Takes in everything the watch has delivered so far, without
    /// waiting, and says what changed. If the mirror had to be loaded
    /// again, [`MirrorChange::reloaded`] is set.
    ///
    /// # Errors
    ///
    /// As [`resync`](Self::resync), if a reload was needed and failed:
    /// the reload stays due, and every later call tries it again
    /// before anything else. [`EngineError::Store`] if the watch
    /// failed in a way a reload does not mend.
    pub fn poll(&mut self) -> Result<MirrorChange> {
        self.drain(None, &mut |_| {})
    }

    /// [`poll`](Self::poll), showing every response to `tap` before it
    /// is applied: the elector learns of the leader key this way.
    ///
    /// # Errors
    ///
    /// As [`poll`](Self::poll).
    pub fn poll_with(&mut self, mut tap: impl FnMut(&WatchResponse)) -> Result<MirrorChange> {
        self.drain(None, &mut tap)
    }

    /// Waits until the watch delivers something, then takes in that and
    /// everything else already there.
    ///
    /// # Errors
    ///
    /// As [`poll`](Self::poll), and [`EngineError::Shutdown`] if the
    /// store is gone and the watch has ended.
    pub async fn next(&mut self) -> Result<MirrorChange> {
        match self.stream.next().await {
            Some(item) => self.drain(Some(item), &mut |_| {}),
            None => Err(EngineError::Shutdown),
        }
    }
}
