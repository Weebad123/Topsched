//! What must always hold: invariants of the cluster state, of the
//! store, and of what a scheduler did over time.
//!
//! An [`Invariant`] looks at a *subject* and reports every
//! [`Violation`] it finds. There are three kinds of subject:
//!
//! | Subject | What it is | Invariants |
//! | --- | --- | --- |
//! | [`StateSubject`] | A cluster as an engine has it in memory: the topology, the snapshot, the workloads, and what is known of the queues, the quota and the policy. | [`allocation`], [`gang`], [`quota`], [`bandwidth`] |
//! | [`StoreSubject`] | The store, read at one revision. | [`store`] |
//! | [`TraceSubject`] | The event log of a run, and the policy it ran under. | [`liveness`] |
//!
//! An [`InvariantSet`] holds invariants of one kind of subject and
//! checks them together; [`InvariantSet::standard`] is the set of
//! every invariant here for that subject. [`determinism`] is apart: it
//! checks functions, not subjects.
//!
//! ```
//! use topsched_testkit::fixtures::{two_node_two_rail, SnapshotFixture};
//! use topsched_testkit::invariants::{InvariantSet, StateSubject};
//!
//! let (cluster, facts) = two_node_two_rail();
//! let snapshot = SnapshotFixture::new(cluster.clone())
//!     .occupy(&[facts.gpu("n0g0"), facts.gpu("n0g1")], "train")
//!     .build()
//!     .unwrap();
//! let workloads = Default::default();
//! let subject = StateSubject::new(&cluster, &snapshot, &workloads);
//! InvariantSet::<StateSubject<'_>>::standard().assert_ok(&subject);
//! ```
//!
//! # Severity
//!
//! * [`Severity::Safety`]: something is wrong now. A GPU is held
//!   twice, a gang is split, a queue is over its limit.
//! * [`Severity::Liveness`]: something that should have happened has
//!   not. An allocation is stuck, a reservation was not honoured.
//! * [`Severity::Quality`]: nothing is broken, and it is worse than
//!   it should be: a link carries more than it admits because it
//!   degraded after the bandwidth was committed.
//!
//! # Independence
//!
//! An invariant that decided what is right by asking the code under
//! test would agree with its bugs. The invariants here work out what
//! they expect from the raw facts — the topology's elements, the
//! allocations' ranks, the records — with loops of their own. They do
//! not ask the indexes of the snapshot, the placement filters or the
//! admission ledger what is right. Where they call those at all, it is
//! to hold their answers against the independent recount: the
//! snapshot's occupancy against the allocations, the bandwidth
//! ledger's commitments against the reservations, a quota ledger
//! against the running workloads.
//!
//! # What a subject does not have
//!
//! A subject need not be whole. An allocation whose workload has no
//! spec among the subject's workloads is checked for what an
//! allocation can be checked for alone; the invariants that need the
//! queues, the registries or a ledger say nothing when the subject
//! has none.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use serde::Serialize;

use topsched_core::admission::{PriorityRegistry, QueueRegistry, QueueState, QuotaLedger};
use topsched_core::cycle::PolicyConfig;
use topsched_core::index::ClusterSnapshot;
use topsched_model::allocation::{Allocation, AllocationState};
use topsched_model::ids::{AllocationId, Revision, WorkloadId};
use topsched_model::workload::Workload;
use topsched_runtime::embedded::EventLog;
use topsched_runtime::engine::Mirror;
use topsched_runtime::store::KvStore;
use topsched_topology::Topology;

pub mod allocation;
pub mod bandwidth;
pub mod determinism;
pub mod gang;
pub mod liveness;
pub mod quota;
pub mod store;

pub use self::determinism::{assert_deterministic, assert_thread_independent, canonical_json};

/// How bad a [`Violation`] is. See the
/// [module documentation](self#severity).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Severity {
    /// Something is wrong now.
    Safety,
    /// Something that should have happened has not.
    Liveness,
    /// Nothing is broken, and it is worse than it should be.
    Quality,
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Safety => "safety",
            Self::Liveness => "liveness",
            Self::Quality => "quality",
        })
    }
}

/// When a violation was found: the step and time of a run, and the
/// store revision if one is known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct At {
    /// The step of the run.
    pub step: u64,
    /// The time on the run's clock, in milliseconds.
    pub time_ms: u64,
    /// The store revision the subject was at.
    pub revision: Option<Revision>,
}

/// The most characters a [`Violation`]'s message has.
pub const MAX_MESSAGE_CHARS: usize = 512;

/// One thing an invariant found wrong.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct Violation {
    /// How bad it is.
    pub severity: Severity,
    /// The name of the invariant that found it.
    pub invariant: &'static str,
    /// What it is about: `gpu/3`, `allocation/train-c2`, `workload/train`,
    /// `queue/research`, `link/7`. Sorted, without repeats.
    pub entities: Vec<String>,
    /// What is wrong, in at most [`MAX_MESSAGE_CHARS`] characters.
    pub message: String,
    /// When it was found, if the invariant or the caller knows.
    pub at: Option<At>,
}

impl Violation {
    /// A violation of `invariant`. A message of more than
    /// [`MAX_MESSAGE_CHARS`] characters is cut short and ends in `…`.
    #[must_use]
    pub fn new(invariant: &'static str, severity: Severity, message: impl Into<String>) -> Self {
        let mut message: String = message.into();
        if message.chars().count() > MAX_MESSAGE_CHARS {
            message = message.chars().take(MAX_MESSAGE_CHARS - 1).collect();
            message.push('…');
        }
        Self {
            severity,
            invariant,
            entities: Vec::new(),
            message,
            at: None,
        }
    }

    /// The violation, also about `entity`.
    #[must_use]
    pub fn about(mut self, entity: impl fmt::Display) -> Self {
        let entity = entity.to_string();
        if let Err(place) = self.entities.binary_search(&entity) {
            self.entities.insert(place, entity);
        }
        self
    }

    /// The violation, found at `at`.
    #[must_use]
    pub fn found_at(mut self, at: At) -> Self {
        self.at = Some(at);
        self
    }
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {}: {}",
            self.severity, self.invariant, self.message
        )?;
        if !self.entities.is_empty() {
            write!(f, " ({})", self.entities.join(", "))?;
        }
        if let Some(at) = self.at {
            write!(f, " at step {}, {} ms", at.step, at.time_ms)?;
            if let Some(revision) = at.revision {
                write!(f, ", revision {revision}")?;
            }
        }
        Ok(())
    }
}

/// The registries of a cluster: its priority classes, and its queues
/// with their tenants.
pub type Registries<'a> = (&'a PriorityRegistry, &'a QueueRegistry);

/// A cluster as an engine has it in memory.
///
/// Only the topology, the snapshot and the workloads are needed; what
/// else is given decides which invariants have something to say. See
/// the [module documentation](self#what-a-subject-does-not-have).
#[derive(Clone, Copy, Debug)]
pub struct StateSubject<'a> {
    /// The cluster.
    pub topology: &'a Topology,
    /// Its state: health, allocations, reservations, and the indexes
    /// over them.
    pub snapshot: &'a ClusterSnapshot,
    /// The spec of every workload that is known, by ID.
    pub workloads: &'a BTreeMap<WorkloadId, Workload>,
    /// Who waits and who runs.
    pub queues: Option<&'a QueueState>,
    /// The priority classes and the queues.
    pub registries: Option<Registries<'a>>,
    /// The policy cycles run under.
    pub policy: Option<&'a PolicyConfig>,
    /// The quota ledger, to be held against a recount.
    pub ledger: Option<&'a QuotaLedger>,
    /// The allocations to check, if they are not the snapshot's own:
    /// those of another source, such as the store, to be held against
    /// the snapshot's indexes.
    pub allocations: Option<&'a BTreeMap<AllocationId, Allocation>>,
}

impl<'a> StateSubject<'a> {
    /// The subject of `topology`, `snapshot` and `workloads`, with
    /// nothing else known.
    #[must_use]
    pub fn new(
        topology: &'a Topology,
        snapshot: &'a ClusterSnapshot,
        workloads: &'a BTreeMap<WorkloadId, Workload>,
    ) -> Self {
        Self {
            topology,
            snapshot,
            workloads,
            queues: None,
            registries: None,
            policy: None,
            ledger: None,
            allocations: None,
        }
    }

    /// Everything an engine's mirror of the store holds: the cluster,
    /// the workloads that have not ended, the queues, the registries,
    /// the quota ledger and the policy.
    #[must_use]
    pub fn of_mirror(mirror: &'a Mirror) -> Self {
        Self {
            topology: &mirror.topology,
            snapshot: &mirror.snapshot,
            workloads: &mirror.workloads,
            queues: Some(&mirror.queues),
            registries: Some((&mirror.priorities, &mirror.queue_registry)),
            policy: Some(&mirror.policy),
            ledger: Some(&mirror.quota),
            allocations: None,
        }
    }

    /// The subject, with the queues.
    #[must_use]
    pub fn with_queues(mut self, queues: &'a QueueState) -> Self {
        self.queues = Some(queues);
        self
    }

    /// The subject, with the registries.
    #[must_use]
    pub fn with_registries(
        mut self,
        priorities: &'a PriorityRegistry,
        queues: &'a QueueRegistry,
    ) -> Self {
        self.registries = Some((priorities, queues));
        self
    }

    /// The subject, with the policy.
    #[must_use]
    pub fn with_policy(mut self, policy: &'a PolicyConfig) -> Self {
        self.policy = Some(policy);
        self
    }

    /// The subject, with a quota ledger.
    #[must_use]
    pub fn with_ledger(mut self, ledger: &'a QuotaLedger) -> Self {
        self.ledger = Some(ledger);
        self
    }

    /// The subject, with `allocations` in the place of the snapshot's.
    #[must_use]
    pub fn with_allocations(mut self, allocations: &'a BTreeMap<AllocationId, Allocation>) -> Self {
        self.allocations = Some(allocations);
        self
    }

    /// The allocations the invariants check: those given, or the
    /// snapshot's.
    #[must_use]
    pub fn allocations(&self) -> &'a BTreeMap<AllocationId, Allocation> {
        match self.allocations {
            Some(allocations) => allocations,
            None => self.snapshot.allocations(),
        }
    }

    /// The allocations that hold hardware: every one that has not
    /// ended.
    pub fn occupying(&self) -> impl Iterator<Item = &'a Allocation> + 'a {
        self.allocations()
            .values()
            .filter(|allocation| occupies(allocation.state()))
    }
}

/// Whether an allocation in `state` holds its GPUs: every state but
/// the two it ends in.
#[must_use]
pub fn occupies(state: AllocationState) -> bool {
    !matches!(
        state,
        AllocationState::Released | AllocationState::RolledBack
    )
}

/// The store, read at one revision.
///
/// The revision is fixed when the subject is made, so that every
/// invariant of a set reads the same state whatever is written
/// meanwhile, and the keys are read once, by the first invariant that
/// asks.
pub struct StoreSubject<'a> {
    /// The store.
    pub store: &'a dyn KvStore,
    /// The revision everything is read at.
    pub at: Option<Revision>,
    stored: OnceLock<store::Stored>,
}

impl fmt::Debug for StoreSubject<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoreSubject")
            .field("at", &self.at)
            .finish_non_exhaustive()
    }
}

impl<'a> StoreSubject<'a> {
    /// The store as it is now: at its current revision, read once.
    #[must_use]
    pub fn new(store: &'a dyn KvStore) -> Self {
        Self::at(store, store.current_revision())
    }

    /// The store as it was at `revision`.
    #[must_use]
    pub fn at(store: &'a dyn KvStore, revision: Revision) -> Self {
        Self {
            store,
            at: Some(revision),
            stored: OnceLock::new(),
        }
    }

    /// The revision the subject is read at.
    #[must_use]
    pub fn revision(&self) -> Revision {
        self.at.unwrap_or_else(|| self.store.current_revision())
    }

    /// What the store holds at the subject's revision, read the first
    /// time it is asked for.
    #[must_use]
    pub fn stored(&self) -> &store::Stored {
        self.stored
            .get_or_init(|| store::Stored::read(self.store, self.revision()))
    }
}

/// The event log of a run, and the policy it ran under.
#[derive(Clone, Copy, Debug)]
pub struct TraceSubject<'a> {
    /// Everything that happened, in order.
    pub log: &'a EventLog,
    /// The policy: its timeouts are what liveness is measured by.
    pub policy: &'a PolicyConfig,
}

impl<'a> TraceSubject<'a> {
    /// The subject of `log`, run under `policy`.
    #[must_use]
    pub fn new(log: &'a EventLog, policy: &'a PolicyConfig) -> Self {
        Self { log, policy }
    }
}

/// Something that must hold of a subject of type `S`.
///
/// An invariant is told nothing but the subject. What it needs beside
/// it — a limit, a slack — it holds itself.
pub trait Invariant<S>: Send + Sync {
    /// The invariant's name: lower case, with underscores, the same
    /// for ever. It is what a [`Violation`] is filed under.
    fn name(&self) -> &'static str;

    /// How bad a violation of it is. An invariant may report a single
    /// violation as milder where it can tell that it is.
    fn severity(&self) -> Severity;

    /// Looks at `subject` and adds every violation to `out`.
    fn check(&self, subject: &S, out: &mut Vec<Violation>);
}

/// Invariants of one kind of subject, checked together.
///
/// A set is cheap to make: make one where it is used, for the subject
/// it is used on.
pub struct InvariantSet<S> {
    invariants: Vec<Box<dyn Invariant<S>>>,
}

impl<S> Default for InvariantSet<S> {
    fn default() -> Self {
        Self {
            invariants: Vec::new(),
        }
    }
}

impl<S> fmt::Debug for InvariantSet<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.names()).finish()
    }
}

impl<S> InvariantSet<S> {
    /// A set of no invariants.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The set, with `invariant` added.
    #[must_use]
    // The set with one more: a builder's `add`, not an operator's.
    #[allow(clippy::should_implement_trait)]
    pub fn add(mut self, invariant: impl Invariant<S> + 'static) -> Self {
        self.invariants.push(Box::new(invariant));
        self
    }

    /// The names of the invariants, in the order they were added.
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.invariants
            .iter()
            .map(|invariant| invariant.name())
            .collect()
    }

    /// How many invariants the set has.
    #[must_use]
    pub fn len(&self) -> usize {
        self.invariants.len()
    }

    /// Whether the set has no invariant.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.invariants.is_empty()
    }

    /// Every violation of every invariant, sorted: the worst first,
    /// then by invariant, then by what they are about. The same
    /// subject gives the same list, whatever order the invariants
    /// were added in.
    #[must_use]
    pub fn check(&self, subject: &S) -> Vec<Violation> {
        let mut found = Vec::new();
        for invariant in &self.invariants {
            invariant.check(subject, &mut found);
        }
        found.sort();
        found.dedup();
        found
    }

    /// How long each invariant takes on `subject`, and how many
    /// violations it reports, in the order the invariants were added:
    /// for finding the one that makes a set slow.
    ///
    /// The first invariant of a [`StoreSubject`] that has not been
    /// read yet is charged with the read.
    #[must_use]
    pub fn timings(&self, subject: &S) -> Vec<(&'static str, std::time::Duration, usize)> {
        self.invariants
            .iter()
            .map(|invariant| {
                let mut found = Vec::new();
                let begun = std::time::Instant::now();
                invariant.check(subject, &mut found);
                (invariant.name(), begun.elapsed(), found.len())
            })
            .collect()
    }

    /// [`check`](Self::check), with every violation that does not say
    /// when it was found marked as found at `at`.
    #[must_use]
    pub fn check_at(&self, subject: &S, at: At) -> Vec<Violation> {
        let mut found = self.check(subject);
        for violation in &mut found {
            violation.at.get_or_insert(at);
        }
        found
    }

    /// Checks `subject` and panics if anything is violated, listing
    /// every violation.
    ///
    /// # Panics
    ///
    /// If an invariant of the set is violated.
    #[track_caller]
    pub fn assert_ok(&self, subject: &S) {
        let found = self.check(subject);
        assert!(found.is_empty(), "{}", report(&found));
    }
}

/// `violations` as a failure says them: how many, and each on a line.
#[must_use]
pub fn report(violations: &[Violation]) -> String {
    let mut text = format!("{} invariant violation(s):", violations.len());
    for violation in violations {
        text.push_str("\n  ");
        text.push_str(&violation.to_string());
    }
    text
}

impl InvariantSet<StateSubject<'_>> {
    /// Every invariant of a cluster's state: those of [`allocation`],
    /// [`gang`], [`quota`] and [`bandwidth`].
    #[must_use]
    pub fn standard() -> Self {
        Self::new()
            .add(allocation::NoDoubleOccupancy)
            .add(allocation::OccupancyMatchesAllocations)
            .add(allocation::AllocationWellFormed)
            .add(allocation::GpuModelMatches)
            .add(gang::GangComplete)
            .add(gang::TensorGroupsLocal)
            .add(gang::ReplicasLocal)
            .add(gang::IsolationRespected)
            .add(gang::ConstraintsRespected)
            .add(gang::OneLiveAllocation)
            .add(quota::WithinLimits)
            .add(quota::LedgerConsistent)
            .add(quota::BorrowingBounded)
            .add(quota::ReservationsSane::default())
            .add(bandwidth::LedgerMatches)
            .add(bandwidth::WithinAdmissible)
            .add(bandwidth::LinksExist)
    }
}

impl InvariantSet<StoreSubject<'_>> {
    /// Every invariant of the store: those of [`store`].
    #[must_use]
    pub fn standard() -> Self {
        Self::new()
            .add(store::StoreReadable)
            .add(store::ClaimsMatchAllocations)
            .add(store::WorkloadRecordsConsistent)
            .add(store::SingleLeader)
            .add(store::CarryReferencesValid)
    }
}

impl InvariantSet<TraceSubject<'_>> {
    /// Every invariant of a run: those of [`liveness`], with their
    /// default slacks.
    #[must_use]
    pub fn standard() -> Self {
        Self::new()
            .add(liveness::NoStuckLifecycle::default())
            .add(liveness::ReservationsHonoured::default())
            .add(liveness::PreemptionsComplete::default())
            .add(liveness::EventualAdmission::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Always(&'static str, Severity);

    impl Invariant<u32> for Always {
        fn name(&self) -> &'static str {
            self.0
        }
        fn severity(&self) -> Severity {
            self.1
        }
        fn check(&self, subject: &u32, out: &mut Vec<Violation>) {
            for n in (0..*subject).rev() {
                out.push(
                    Violation::new(self.0, self.1, format!("number {n}")).about(format!("n/{n}")),
                );
            }
        }
    }

    #[test]
    fn a_message_is_cut_at_512_characters_and_entities_are_sorted() {
        let long = "é".repeat(600);
        let violation = Violation::new("x", Severity::Safety, long);
        assert_eq!(violation.message.chars().count(), MAX_MESSAGE_CHARS);
        assert!(violation.message.ends_with('…'));
        let exact = Violation::new("x", Severity::Safety, "a".repeat(512));
        assert_eq!(exact.message.len(), 512);

        let about = Violation::new("x", Severity::Quality, "m")
            .about("gpu/9")
            .about("allocation/a")
            .about("gpu/10")
            .about("gpu/9");
        assert_eq!(about.entities, ["allocation/a", "gpu/10", "gpu/9"]);
        let at = At {
            step: 3,
            time_ms: 1_500,
            revision: Some(Revision::new(12)),
        };
        assert_eq!(
            about.found_at(at).to_string(),
            "[quality] x: m (allocation/a, gpu/10, gpu/9) at step 3, 1500 ms, revision 12"
        );
    }

    #[test]
    fn a_set_checks_every_invariant_and_sorts_what_they_find() {
        let set = InvariantSet::new()
            .add(Always("zeta", Severity::Quality))
            .add(Always("beta", Severity::Safety))
            .add(Always("alpha", Severity::Liveness));
        assert_eq!(set.names(), ["zeta", "beta", "alpha"]);
        assert_eq!((set.len(), set.is_empty()), (3, false));
        assert!(set.check(&0).is_empty());
        set.assert_ok(&0);

        let found = set.check(&2);
        let order: Vec<(&str, &str)> = found
            .iter()
            .map(|violation| (violation.invariant, violation.message.as_str()))
            .collect();
        // The worst first, then by what it is about.
        assert_eq!(
            order,
            [
                ("beta", "number 0"),
                ("beta", "number 1"),
                ("alpha", "number 0"),
                ("alpha", "number 1"),
                ("zeta", "number 0"),
                ("zeta", "number 1"),
            ]
        );
        // The order the invariants were added in changes nothing.
        let other = InvariantSet::new()
            .add(Always("alpha", Severity::Liveness))
            .add(Always("beta", Severity::Safety))
            .add(Always("zeta", Severity::Quality));
        assert_eq!(other.check(&2), found);

        let at = At {
            step: 1,
            time_ms: 2,
            revision: None,
        };
        assert!(set
            .check_at(&1, at)
            .iter()
            .all(|violation| violation.at == Some(at)));
        assert!(InvariantSet::<u32>::new().is_empty());
    }

    #[test]
    fn assert_ok_lists_every_violation() {
        let set = InvariantSet::new().add(Always("beta", Severity::Safety));
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| set.assert_ok(&3)))
            .unwrap_err();
        let said = failed.downcast_ref::<String>().unwrap();
        assert!(said.starts_with("3 invariant violation(s):"), "{said}");
        for n in 0..3 {
            assert!(
                said.contains(&format!("[safety] beta: number {n} (n/{n})")),
                "{said}"
            );
        }
    }

    #[test]
    fn the_standard_sets_have_every_invariant_once() {
        let state = InvariantSet::<StateSubject<'_>>::standard().names();
        let store = InvariantSet::<StoreSubject<'_>>::standard().names();
        let trace = InvariantSet::<TraceSubject<'_>>::standard().names();
        assert_eq!((state.len(), store.len(), trace.len()), (17, 5, 4));
        let mut all: Vec<&str> = state.iter().chain(&store).chain(&trace).copied().collect();
        all.sort_unstable();
        let count = all.len();
        all.dedup();
        assert_eq!(all.len(), count, "no name twice");
        assert!(all
            .iter()
            .all(|name| name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')));
    }
}
