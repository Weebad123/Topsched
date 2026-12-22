//! Invariants of the quota: what every queue holds, recounted from
//! the workloads that run, against its limit, against the ledger, and
//! against what its cohort can lend; and the reservations.
//!
//! | Invariant | Holds if | Needs |
//! | --- | --- | --- |
//! | [`WithinLimits`] | No queue holds more GPUs of a model than its limit. | queues, registries |
//! | [`LedgerConsistent`] | The quota ledger says of every queue and model what the recount says. | queues, registries, a ledger |
//! | [`BorrowingBounded`] | In every cohort, what its members hold beyond their guarantees is no more than the guarantees of the members that hold no more than theirs. | queues, registries |
//! | [`ReservationsSane`] | Every active reservation is a waiting workload's, no workload has two, and every reservation's times are in order. | queues |
//!
//! All four are [`Severity::Safety`]. An invariant says nothing if the
//! subject lacks what it needs.
//!
//! # The recount
//!
//! What a queue holds is counted from the raw facts: for every
//! workload the queues have as running, the GPUs of the allocation it
//! runs on, spares included, each under the model the topology says
//! the GPU is. An allocation that is missing or has ended holds
//! nothing. The admission ledger is not asked.

use std::collections::{BTreeMap, BTreeSet};

use topsched_model::gpu::GpuModel;
use topsched_model::ids::{QueueId, WorkloadId};
use topsched_model::reservation::ReservationState;
use topsched_model::tenancy::Queue;

use super::{occupies, Invariant, Severity, StateSubject, Violation};

/// What every queue holds of every model, recounted. See
/// [the module documentation](self#the-recount). `None` if the subject
/// has no queues.
fn recount(subject: &StateSubject<'_>) -> Option<BTreeMap<(QueueId, GpuModel), u32>> {
    let queues = subject.queues?;
    let allocations = subject.allocations();
    let mut in_use: BTreeMap<(QueueId, GpuModel), u32> = BTreeMap::new();
    for entry in queues.running().values() {
        let Some(allocation) = allocations.get(&entry.allocation) else {
            continue;
        };
        if !occupies(allocation.state()) {
            continue;
        }
        for gpu in allocation.gpus() {
            if let Some(found) = subject.topology.gpu(gpu) {
                *in_use
                    .entry((entry.queue.clone(), found.spec.model().clone()))
                    .or_default() += 1;
            }
        }
    }
    Some(in_use)
}

/// The queues of the subject's registry, by ID.
fn queues_of<'a>(subject: &StateSubject<'a>) -> Option<BTreeMap<&'a QueueId, &'a Queue>> {
    let (_, registry) = subject.registries?;
    Some(
        registry
            .queues()
            .iter()
            .map(|queue| (queue.id(), queue))
            .collect(),
    )
}

/// No queue holds more GPUs of a model than its limit; a model a
/// queue has no limit for has a limit of zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct WithinLimits;

impl Invariant<StateSubject<'_>> for WithinLimits {
    fn name(&self) -> &'static str {
        "within_limits"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let (Some(in_use), Some(queues)) = (recount(subject), queues_of(subject)) else {
            return;
        };
        for ((queue, model), held) in &in_use {
            let found = match queues.get(queue) {
                None => Violation::new(
                    self.name(),
                    self.severity(),
                    format!("queue {queue} holds {held} {model} GPU(s) and is not a queue"),
                ),
                Some(known) if *held > known.quota().limit_for(model) => Violation::new(
                    self.name(),
                    self.severity(),
                    format!(
                        "queue {queue} holds {held} {model} GPU(s), above its limit of {}",
                        known.quota().limit_for(model)
                    ),
                ),
                Some(_) => continue,
            };
            out.push(found.about(format!("queue/{queue}")));
        }
    }
}

/// The quota ledger says of every queue and model what the recount
/// says.
///
/// This holds the ledger against the recount: the ledger is asked what
/// it says, and the running workloads decide what is right.
#[derive(Clone, Copy, Debug, Default)]
pub struct LedgerConsistent;

impl Invariant<StateSubject<'_>> for LedgerConsistent {
    fn name(&self) -> &'static str {
        "ledger_consistent"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let (Some(ledger), Some(in_use), Some(queues)) =
            (subject.ledger, recount(subject), queues_of(subject))
        else {
            return;
        };
        // Every model the cluster has, and every model something is
        // held of.
        let mut models: BTreeSet<GpuModel> = subject
            .topology
            .gpus()
            .map(|gpu| gpu.spec.model().clone())
            .collect();
        models.extend(in_use.keys().map(|(_, model)| model.clone()));
        let mut pairs: BTreeSet<(QueueId, GpuModel)> = in_use.keys().cloned().collect();
        for queue in queues.keys() {
            pairs.extend(models.iter().map(|model| ((*queue).clone(), model.clone())));
        }
        for pair in pairs {
            let counted = in_use.get(&pair).copied().unwrap_or(0);
            let (queue, model) = &pair;
            let said = ledger.in_use(queue, model);
            if said != counted {
                out.push(
                    Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "the ledger says queue {queue} holds {said} {model} GPU(s), and its \
                             running workloads hold {counted}"
                        ),
                    )
                    .about(format!("queue/{queue}")),
                );
            }
        }
    }
}

/// In every cohort, and for every GPU model, what its members hold
/// beyond their guarantees is no more than the members that hold no
/// more than theirs can lend: their guarantees.
///
/// ```text
/// Σ over members with u > g of (u − g)  ≤  Σ over members with u ≤ g of g
/// ```
///
/// A queue in no cohort is a cohort of its own: it holds no more than
/// its guarantee.
///
/// This is weaker than "the cohort holds no more than it is
/// guaranteed", and on purpose. A queue may always take what its own
/// guarantee covers, even while other members hold what they borrowed
/// of it, so a cohort can stand above its guarantees without anything
/// being wrong. What cannot happen is that the borrowers hold more
/// than the others could ever have lent them.
#[derive(Clone, Copy, Debug, Default)]
pub struct BorrowingBounded;

impl Invariant<StateSubject<'_>> for BorrowingBounded {
    fn name(&self) -> &'static str {
        "borrowing_bounded"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let (Some(in_use), Some(queues)) = (recount(subject), queues_of(subject)) else {
            return;
        };
        // The cohorts, read off the queues themselves.
        let mut cohorts: BTreeMap<String, Vec<&Queue>> = BTreeMap::new();
        for queue in queues.values() {
            let name = match queue.cohort() {
                Some(cohort) => format!("cohort {cohort}"),
                None => format!("queue {} (in no cohort)", queue.id()),
            };
            cohorts.entry(name).or_default().push(queue);
        }
        let models: BTreeSet<&GpuModel> = in_use.keys().map(|(_, model)| model).collect();
        for (cohort, members) in &cohorts {
            for model in &models {
                let (mut borrowed, mut lendable) = (0_u64, 0_u64);
                let mut borrowers = Vec::new();
                for queue in members {
                    let held = in_use
                        .get(&(queue.id().clone(), (*model).clone()))
                        .copied()
                        .unwrap_or(0);
                    let guaranteed = queue.quota().guaranteed_for(model);
                    if held > guaranteed {
                        borrowed += u64::from(held - guaranteed);
                        borrowers.push(queue.id());
                    } else {
                        lendable += u64::from(guaranteed);
                    }
                }
                if borrowed > lendable {
                    let mut found = Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "{cohort}: {borrowers:?} hold {borrowed} {model} GPU(s) beyond their \
                             guarantees, and the other members can lend {lendable}"
                        ),
                    );
                    for queue in borrowers {
                        found = found.about(format!("queue/{queue}"));
                    }
                    out.push(found);
                }
            }
        }
    }
}

/// The reservations make sense:
///
/// * every active reservation is for a workload that waits;
/// * no workload has two active reservations, and there are no more
///   of them than [`max_active`](Self::max_active), if that is set;
/// * every reservation, active or not, was made no later than it is
///   expected to start, and lapses after that.
///
/// The first two need the subject's queues.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReservationsSane {
    /// The most active reservations a cluster may have at once; `None`
    /// for no limit beyond one for each waiting workload. The policy
    /// has no such setting: whoever runs the scheduler with a limit of
    /// their own sets it here.
    pub max_active: Option<usize>,
}

impl Invariant<StateSubject<'_>> for ReservationsSane {
    fn name(&self) -> &'static str {
        "reservations_sane"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let mut active: BTreeMap<&WorkloadId, Vec<String>> = BTreeMap::new();
        let mut count = 0;
        for reservation in subject.snapshot.reservations().values() {
            let id = reservation.id();
            let about = |violation: Violation| {
                violation
                    .about(format!("reservation/{id}"))
                    .about(format!("workload/{}", reservation.workload()))
            };
            let (made, start, lapses) = (
                reservation.created_at(),
                reservation.expected_start(),
                reservation.expires_at(),
            );
            if made > start || start >= lapses {
                out.push(about(Violation::new(
                    self.name(),
                    self.severity(),
                    format!(
                        "reservation {id} was made at {} ms, is expected to start at {} ms and \
                         lapses at {} ms",
                        made.as_millis(),
                        start.as_millis(),
                        lapses.as_millis()
                    ),
                )));
            }
            if reservation.state() != ReservationState::Active {
                continue;
            }
            count += 1;
            active
                .entry(reservation.workload())
                .or_default()
                .push(id.to_string());
            if let Some(queues) = subject.queues {
                let owner = reservation.workload();
                if !queues.pending().contains_key(owner) {
                    let standing = if queues.running().contains_key(owner) {
                        "runs"
                    } else {
                        "is not in the queues"
                    };
                    out.push(about(Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "reservation {id} is active for workload {owner}, which {standing}"
                        ),
                    )));
                }
            }
        }
        for (workload, reservations) in active {
            if reservations.len() > 1 {
                let mut found = Violation::new(
                    self.name(),
                    self.severity(),
                    format!(
                        "workload {workload} has {} active reservations",
                        reservations.len()
                    ),
                )
                .about(format!("workload/{workload}"));
                for id in reservations {
                    found = found.about(format!("reservation/{id}"));
                }
                out.push(found);
            }
        }
        if let Some(most) = self.max_active.filter(|most| count > *most) {
            out.push(Violation::new(
                self.name(),
                self.severity(),
                format!("{count} reservations are active, and at most {most} may be"),
            ));
        }
    }
}
