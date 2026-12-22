//! Invariants of a run: that what should happen does, in time.
//!
//! These read the [`EventLog`](topsched_runtime::embedded::EventLog) of
//! a run and nothing else. What they know of the cluster they know
//! from what the scheduler said it did: its decisions, the notes on
//! them, and the notices it sent.
//!
//! | Invariant | Holds if |
//! | --- | --- |
//! | [`NoStuckLifecycle`] | No allocation waits for its fabric, to be bound, to be started or to be released for longer than its timeout and some slack. |
//! | [`ReservationsHonoured`] | A workload with a reservation starts by the time the reservation lapses, or the reservation is replaced, expires or is given up by then. |
//! | [`PreemptionsComplete`] | Every planned preemption is executed, called off or overtaken by its deadline and some slack. |
//! | [`EventualAdmission`] | No workload is kept waiting for want of capacity, cycle after cycle, while the log shows enough GPUs free. |
//!
//! All are [`Severity::Liveness`].
//!
//! # What a log says, and how it is read
//!
//! Within a step, the log has the units of the step's cycle, then the
//! decisions those units carry, in the same order, then the notices.
//! The invariants follow every workload through its decisions:
//!
//! | Decision | Read as |
//! | --- | --- |
//! | Placed, Backfilled | The workload has an allocation, Committed. |
//! | LifecycleAdvanced, with a note `allocation … is <state>` | Its allocation is in that state from now. |
//! | Released | Its allocation is gone; with a note that it `waits again`, it waits. |
//! | RolledBack | Its allocation is gone, and it waits. |
//! | Pending, Reserved, PreemptionPlanned | It waits: whatever it held, it holds no more. |
//! | Withdrawn, Rejected | It is over. |
//!
//! and a `ReleaseRequested` notice puts the allocation it names into
//! Releasing. The notes are the scheduler's own words; an invariant
//! that cannot read one says nothing about what it would have told.
//!
//! # Slack
//!
//! A timeout is noticed by the first cycle after it has passed, and a
//! signal acted on by the first cycle after it arrived. The invariants
//! allow two cycle intervals and a second for the agents on top of
//! every limit; both are fields, for a run that is stepped more
//! coarsely.

use std::collections::{BTreeMap, BTreeSet};

use topsched_core::cycle::{DecisionKind, DecisionRecord, Notice};
use topsched_model::allocation::AllocationState;
use topsched_model::ids::{AllocationId, WorkloadId};
use topsched_model::reasons::ReasonCode;
use topsched_runtime::embedded::{Entry, Event};

use super::{At, Invariant, Severity, TraceSubject, Violation};

/// The engine's default interval between two cycles, in milliseconds.
pub const DEFAULT_CYCLE_INTERVAL_MS: u64 = 1_000;

/// The slack allowed for the agents outside the scheduler to answer,
/// in milliseconds.
pub const DEFAULT_AGENT_SLACK_MS: u64 = 1_000;

/// When an entry happened.
fn at(entry: &Entry) -> At {
    At {
        step: entry.step,
        time_ms: entry.at.as_millis(),
        revision: None,
    }
}

/// The allocation and the state of a note `allocation <id> is
/// <state>`, as the lifecycle writes it.
fn lifecycle_note(note: &str) -> Option<(AllocationId, AllocationState)> {
    let rest = note.strip_prefix("allocation ")?;
    let (subject, state) = rest.rsplit_once(" is ")?;
    let state = AllocationState::ALL
        .into_iter()
        .find(|known| known.as_str() == state)?;
    let id = subject.split(' ').next()?;
    Some((AllocationId::new(id).ok()?, state))
}

/// The number before ` ms` that follows `marker` in `note`.
fn millis_after(note: &str, marker: &str) -> Option<u64> {
    let rest = &note[note.find(marker)? + marker.len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Whether `note` says a reservation is over: used up, given up or
/// lapsed.
fn reservation_ended(note: &str) -> bool {
    note.starts_with("reservation ")
        && [" has expired", " is cancelled", " is consumed"]
            .iter()
            .any(|ending| note.contains(ending))
}

/// Whether `record` says its workload waits again after a release.
fn waits_again(record: &DecisionRecord) -> bool {
    record.notes.iter().any(|note| note.contains("waits again"))
}

fn late(invariant: &'static str, workload: &WorkloadId, message: String, found: At) -> Violation {
    Violation::new(invariant, Severity::Liveness, message)
        .about(format!("workload/{workload}"))
        .found_at(found)
}

// ---------------------------------------------------------------------
// The lifecycle
// ---------------------------------------------------------------------

/// No allocation stays on its way for longer than it may:
///
/// | State | Limit |
/// | --- | --- |
/// | Committed | the policy's `fabric_ready_timeout` |
/// | FabricReady | the policy's `bind_timeout` |
/// | Bound | [`start_timeout_ms`](Self::start_timeout_ms), by default the policy's `bind_timeout` |
/// | Releasing | the policy's `release_timeout` |
///
/// each with [the slack](self#slack) on top. An allocation that is
/// still in such a state when the log ends is held to the limit as of
/// the log's last entry.
///
/// The scheduler itself has no timeout for a Bound allocation: one
/// whose start is never reported stays bound for good. That is what
/// this invariant is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoStuckLifecycle {
    /// The interval between two cycles of the run, in milliseconds.
    pub cycle_interval_ms: u64,
    /// How long the agents may take beyond the timeouts.
    pub agent_slack_ms: u64,
    /// How long an allocation may stay Bound; `None` for the policy's
    /// `bind_timeout`.
    pub start_timeout_ms: Option<u64>,
}

impl Default for NoStuckLifecycle {
    fn default() -> Self {
        Self {
            cycle_interval_ms: DEFAULT_CYCLE_INTERVAL_MS,
            agent_slack_ms: DEFAULT_AGENT_SLACK_MS,
            start_timeout_ms: None,
        }
    }
}

impl NoStuckLifecycle {
    fn slack(&self) -> u64 {
        2 * self.cycle_interval_ms + self.agent_slack_ms
    }
}

/// Where a workload's allocation stands, by the log.
#[derive(Clone, Debug)]
struct Standing {
    state: AllocationState,
    since: At,
    allocation: Option<AllocationId>,
}

impl Invariant<TraceSubject<'_>> for NoStuckLifecycle {
    fn name(&self) -> &'static str {
        "no_stuck_lifecycle"
    }

    fn severity(&self) -> Severity {
        Severity::Liveness
    }

    fn check(&self, subject: &TraceSubject<'_>, out: &mut Vec<Violation>) {
        let policy = subject.policy;
        let limit = |state: AllocationState| -> Option<u64> {
            let timeout = match state {
                AllocationState::Committed => policy.fabric_ready_timeout.as_millis(),
                AllocationState::FabricReady => policy.bind_timeout.as_millis(),
                AllocationState::Bound => self
                    .start_timeout_ms
                    .unwrap_or(policy.bind_timeout.as_millis()),
                AllocationState::Releasing => policy.release_timeout.as_millis(),
                _ => return None,
            };
            Some(timeout)
        };
        let mut standing: BTreeMap<WorkloadId, Standing> = BTreeMap::new();
        let mut owner: BTreeMap<AllocationId, WorkloadId> = BTreeMap::new();
        // Holds a state that is being left, or outlasted, to its limit.
        let leave = |workload: &WorkloadId, was: &Standing, now: At, out: &mut Vec<Violation>| {
            let Some(timeout) = limit(was.state) else {
                return;
            };
            let stayed = now.time_ms.saturating_sub(was.since.time_ms);
            if stayed > timeout + self.slack() {
                let mut found = late(
                    self.name(),
                    workload,
                    format!(
                        "the allocation of workload {workload} was {} from {} ms (step {}) for \
                         {stayed} ms: longer than its timeout of {timeout} ms and {} ms of slack",
                        was.state,
                        was.since.time_ms,
                        was.since.step,
                        self.slack()
                    ),
                    now,
                );
                if let Some(allocation) = &was.allocation {
                    found = found.about(format!("allocation/{allocation}"));
                }
                out.push(found);
            }
        };
        let mut last = None;
        for entry in subject.log.entries() {
            let now = at(entry);
            last = Some(now);
            match &entry.event {
                Event::Decision(record) => {
                    let Some(workload) = &record.workload else {
                        continue;
                    };
                    match record.kind {
                        DecisionKind::Placed | DecisionKind::Backfilled => {
                            standing.insert(
                                workload.clone(),
                                Standing {
                                    state: AllocationState::Committed,
                                    since: now,
                                    allocation: None,
                                },
                            );
                        }
                        DecisionKind::LifecycleAdvanced => {
                            for (allocation, state) in
                                record.notes.iter().filter_map(|note| lifecycle_note(note))
                            {
                                owner.insert(allocation.clone(), workload.clone());
                                if let Some(was) = standing.get(workload) {
                                    if was.state == state {
                                        continue;
                                    }
                                    leave(workload, was, now, out);
                                }
                                standing.insert(
                                    workload.clone(),
                                    Standing {
                                        state,
                                        since: now,
                                        allocation: Some(allocation),
                                    },
                                );
                            }
                        }
                        DecisionKind::Released | DecisionKind::RolledBack => {
                            if let Some(was) = standing.remove(workload) {
                                leave(workload, &was, now, out);
                            }
                        }
                        // It waits, or is over: it holds nothing.
                        DecisionKind::Pending
                        | DecisionKind::Reserved
                        | DecisionKind::PreemptionPlanned
                        | DecisionKind::Withdrawn
                        | DecisionKind::Rejected => {
                            standing.remove(workload);
                        }
                        _ => {}
                    }
                }
                Event::Notice {
                    notice: Notice::ReleaseRequested { allocation },
                    ..
                } => {
                    let Some(workload) = owner.get(allocation) else {
                        continue;
                    };
                    if let Some(was) = standing.get_mut(workload) {
                        if was.state != AllocationState::Releasing {
                            was.state = AllocationState::Releasing;
                            was.since = now;
                        }
                    }
                }
                _ => {}
            }
        }
        // What the log leaves on its way.
        if let Some(end) = last {
            for (workload, was) in &standing {
                leave(workload, was, end, out);
            }
        }
    }
}

// ---------------------------------------------------------------------
// Reservations
// ---------------------------------------------------------------------

/// A workload that holds a reservation starts by the time the
/// reservation lapses — its expected start and the policy's
/// `reservation_slip_tolerance` — unless, by then, the reservation is
/// replaced by another, has expired or was cancelled, or the workload
/// is withdrawn or refused.
///
/// A reservation that is still held when [the slack](self#slack) after
/// its lapse has passed, with nothing of the kind in the log, was not
/// honoured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservationsHonoured {
    /// The interval between two cycles of the run, in milliseconds.
    pub cycle_interval_ms: u64,
    /// How long beyond that a reservation's end may take to show.
    pub slack_ms: u64,
}

impl Default for ReservationsHonoured {
    fn default() -> Self {
        Self {
            cycle_interval_ms: DEFAULT_CYCLE_INTERVAL_MS,
            slack_ms: DEFAULT_AGENT_SLACK_MS,
        }
    }
}

impl Invariant<TraceSubject<'_>> for ReservationsHonoured {
    fn name(&self) -> &'static str {
        "reservations_honoured"
    }

    fn severity(&self) -> Severity {
        Severity::Liveness
    }

    fn check(&self, subject: &TraceSubject<'_>, out: &mut Vec<Violation>) {
        let slip = subject
            .policy
            .admission
            .reservation_slip_tolerance
            .as_millis();
        let slack = 2 * self.cycle_interval_ms + self.slack_ms;
        // Per workload: when its reservation is expected to start, and
        // when it was made.
        let mut held: BTreeMap<WorkloadId, (u64, At)> = BTreeMap::new();
        let settle = |workload: &WorkloadId,
                      (start, made): (u64, At),
                      how: &str,
                      now: At,
                      out: &mut Vec<Violation>| {
            let lapse = start.saturating_add(slip);
            if now.time_ms > lapse.saturating_add(slack) {
                out.push(late(
                    self.name(),
                    workload,
                    format!(
                        "workload {workload} was given a reservation at {} ms (step {}) to start \
                         by {start} ms, which lapses at {lapse} ms; it {how} at {} ms",
                        made.time_ms, made.step, now.time_ms
                    ),
                    now,
                ));
            }
        };
        let mut last = None;
        for entry in subject.log.entries() {
            let now = at(entry);
            last = Some(now);
            let Event::Decision(record) = &entry.event else {
                continue;
            };
            let Some(workload) = &record.workload else {
                continue;
            };
            match record.kind {
                DecisionKind::Reserved => {
                    if let Some(old) = held.remove(workload) {
                        settle(workload, old, "was replaced", now, out);
                    }
                    let start = record
                        .notes
                        .iter()
                        .find_map(|note| millis_after(note, "expected to start at "));
                    if let Some(start) = start {
                        held.insert(workload.clone(), (start, now));
                    }
                }
                DecisionKind::Placed | DecisionKind::Backfilled => {
                    if let Some(old) = held.remove(workload) {
                        settle(workload, old, "started", now, out);
                    }
                }
                DecisionKind::Withdrawn | DecisionKind::Rejected => {
                    held.remove(workload);
                }
                DecisionKind::LifecycleAdvanced
                    if record.notes.iter().any(|note| reservation_ended(note)) =>
                {
                    if let Some(old) = held.remove(workload) {
                        settle(workload, old, "was given up", now, out);
                    }
                }
                _ => {}
            }
        }
        if let Some(end) = last {
            for (workload, old) in held {
                settle(
                    &workload,
                    old,
                    "was still held when the log ended",
                    end,
                    out,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------
// Preemptions
// ---------------------------------------------------------------------

/// Every planned preemption comes to an end: by its deadline — the
/// time by which the victims that have not acknowledged are stopped
/// anyway — and [the slack](self#slack), it is executed or called off,
/// another is planned in its place, or the workload it makes room for
/// has started or is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreemptionsComplete {
    /// The interval between two cycles of the run, in milliseconds.
    pub cycle_interval_ms: u64,
    /// How long beyond that the execution may take to show.
    pub slack_ms: u64,
}

impl Default for PreemptionsComplete {
    fn default() -> Self {
        Self {
            cycle_interval_ms: DEFAULT_CYCLE_INTERVAL_MS,
            slack_ms: DEFAULT_AGENT_SLACK_MS,
        }
    }
}

impl Invariant<TraceSubject<'_>> for PreemptionsComplete {
    fn name(&self) -> &'static str {
        "preemptions_complete"
    }

    fn severity(&self) -> Severity {
        Severity::Liveness
    }

    fn check(&self, subject: &TraceSubject<'_>, out: &mut Vec<Violation>) {
        let slack = 2 * self.cycle_interval_ms + self.slack_ms;
        // Per workload room is made for: the deadline, and when the
        // preemption was planned.
        let mut planned: BTreeMap<WorkloadId, (u64, At)> = BTreeMap::new();
        let settle = |workload: &WorkloadId,
                      (deadline, made): (u64, At),
                      how: &str,
                      now: At,
                      out: &mut Vec<Violation>| {
            if now.time_ms > deadline.saturating_add(slack) {
                out.push(late(
                    self.name(),
                    workload,
                    format!(
                        "a preemption was planned for workload {workload} at {} ms (step {}), \
                         its victims to be stopped by {deadline} ms; it {how} at {} ms",
                        made.time_ms, made.step, now.time_ms
                    ),
                    now,
                ));
            }
        };
        let mut last = None;
        for entry in subject.log.entries() {
            let now = at(entry);
            last = Some(now);
            match &entry.event {
                Event::Notice {
                    notice:
                        Notice::PreemptRequested {
                            requester,
                            deadline,
                            ..
                        },
                    ..
                } => {
                    // The notices of a plan say its deadline exactly.
                    if let Some(plan) = planned.get_mut(requester) {
                        plan.0 = plan.0.max(deadline.as_millis());
                    }
                }
                Event::Decision(record) => {
                    let Some(workload) = &record.workload else {
                        continue;
                    };
                    match record.kind {
                        DecisionKind::PreemptionPlanned => {
                            if let Some(old) = planned.remove(workload) {
                                settle(workload, old, "was planned again", now, out);
                            }
                            let deadline = record
                                .notes
                                .iter()
                                .find_map(|note| millis_after(note, "stopped by "))
                                .unwrap_or(now.time_ms);
                            planned.insert(workload.clone(), (deadline, now));
                        }
                        DecisionKind::PreemptionExecuted => {
                            if let Some(old) = planned.remove(workload) {
                                settle(workload, old, "was executed", now, out);
                            }
                        }
                        DecisionKind::Placed
                        | DecisionKind::Backfilled
                        | DecisionKind::Withdrawn
                        | DecisionKind::Rejected => {
                            planned.remove(workload);
                        }
                        DecisionKind::LifecycleAdvanced
                            if record
                                .notes
                                .iter()
                                .any(|note| note.contains("was called off")) =>
                        {
                            planned.remove(workload);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        if let Some(end) = last {
            for (workload, old) in planned {
                settle(
                    &workload,
                    old,
                    "was still under way when the log ended",
                    end,
                    out,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------
// Admission
// ---------------------------------------------------------------------

/// No workload is kept waiting for want of capacity while the log
/// shows the capacity is there.
///
/// A waiting workload is *held up for capacity* in a cycle if the
/// cycle's decision about it says it is blocked on capacity, or if
/// the cycle says nothing about it at all. If that goes on for more
/// than [`cycles`](Self::cycles) cycles in a row, in every one of
/// which enough GPUs were free, the workload is reported, with the
/// stretch and the reasons it was last given.
///
/// *Enough* is counted from the log:
///
/// ```text
/// free = capacity − held − reserved for others − taken this cycle
/// enough: free ≥ gpus + max(gpus / 8, 2)
/// ```
///
/// * `capacity` is [`capacity`](Self::capacity), or else the most GPUs
///   the log ever shows held at once: what the cluster is known to
///   have room for.
/// * `held` is the GPUs of the workloads that hold an allocation.
/// * `reserved for others` is the GPUs of the other workloads that
///   have a reservation, of their own or for a preemption.
/// * `taken this cycle` is the GPUs of the workloads the cycle
///   admitted and did not place: admission counts them as given.
///
/// A workload whose decision gives another cause — its queue's quota,
/// an admission check, a placement that did not work out, a
/// reservation or a preemption of its own — is not held up for
/// capacity, and neither is one too large for the cluster.
///
/// # What a log cannot say
///
/// A workload's GPUs are those it was submitted with: spares, and
/// replicas added later, are not in the log, and the margin above is
/// for them. GPUs taken out of service are not in the log either, nor
/// is which model a GPU is of. On a cluster of several GPU models, or
/// one with many GPUs out of service, give the capacity that is
/// usable, or leave this invariant out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventualAdmission {
    /// How many cycles in a row a workload may be held up for capacity
    /// that is there. Default 10.
    pub cycles: u32,
    /// The GPUs of the cluster, if the log's own evidence is not to be
    /// relied on.
    pub capacity: Option<u64>,
}

impl Default for EventualAdmission {
    fn default() -> Self {
        Self {
            cycles: 10,
            capacity: None,
        }
    }
}

/// A workload that waits, by the log.
#[derive(Clone, Debug)]
struct Waiting {
    gpus: u64,
    /// How many cycles the log had shown when it began to wait.
    since_cycle: u64,
    /// The stretch it has been held up for: where it began, and how
    /// many cycles it has lasted.
    stretch: Option<(At, u64)>,
    reported: bool,
}

/// What one cycle said about a workload that waits.
#[derive(Clone, Debug, Default)]
struct Verdict {
    /// Blocked on capacity, and nothing else.
    for_capacity: bool,
    /// Admitted and not placed.
    admitted: bool,
    reasons: Vec<String>,
}

/// Who holds what, by the log.
#[derive(Clone, Debug, Default)]
struct Holdings {
    gpus: BTreeMap<WorkloadId, u64>,
    holding: BTreeSet<WorkloadId>,
    held: u64,
}

impl Holdings {
    fn take(&mut self, workload: &WorkloadId) {
        if self.holding.insert(workload.clone()) {
            self.held += self.gpus.get(workload).copied().unwrap_or(0);
        }
    }

    fn give_up(&mut self, workload: &WorkloadId) {
        if self.holding.remove(workload) {
            self.held -= self.gpus.get(workload).copied().unwrap_or(0);
        }
    }

    /// Follows one entry. Returns the workload and what became of it,
    /// for a decision that changed where a workload stands.
    fn follow<'a>(&mut self, entry: &'a Entry) -> Option<(&'a WorkloadId, Became)> {
        match &entry.event {
            Event::Submission { workload, gpus, .. } => {
                self.gpus.insert(workload.clone(), u64::from(*gpus));
                Some((workload, Became::Waiting))
            }
            Event::Decision(record) => {
                let workload = record.workload.as_ref()?;
                match record.kind {
                    DecisionKind::Placed | DecisionKind::Backfilled => {
                        self.take(workload);
                        Some((workload, Became::Holding))
                    }
                    DecisionKind::Released => {
                        self.give_up(workload);
                        let became = if waits_again(record) {
                            Became::Waiting
                        } else {
                            Became::Over
                        };
                        Some((workload, became))
                    }
                    DecisionKind::RolledBack => {
                        self.give_up(workload);
                        Some((workload, Became::Waiting))
                    }
                    DecisionKind::Pending
                    | DecisionKind::Reserved
                    | DecisionKind::PreemptionPlanned => {
                        // One that was stopped for another waits again
                        // without a decision of its own saying so.
                        let stopped = self.holding.contains(workload);
                        self.give_up(workload);
                        stopped.then_some((workload, Became::Waiting))
                    }
                    DecisionKind::Withdrawn | DecisionKind::Rejected => {
                        self.give_up(workload);
                        Some((workload, Became::Over))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// Where a decision left a workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Became {
    Waiting,
    Holding,
    Over,
}

impl Invariant<TraceSubject<'_>> for EventualAdmission {
    fn name(&self) -> &'static str {
        "eventual_admission"
    }

    fn severity(&self) -> Severity {
        Severity::Liveness
    }

    fn check(&self, subject: &TraceSubject<'_>, out: &mut Vec<Violation>) {
        let entries = subject.log.entries();
        // Decisions that were lost leave the log unable to say who
        // holds what.
        if entries
            .iter()
            .any(|entry| matches!(entry.event, Event::Lost { .. }))
        {
            return;
        }
        // The most GPUs ever held at once.
        let capacity = self.capacity.unwrap_or_else(|| {
            let mut holdings = Holdings::default();
            let mut peak = 0;
            for entry in entries {
                holdings.follow(entry);
                peak = peak.max(holdings.held);
            }
            peak
        });

        let mut holdings = Holdings::default();
        let mut waiting: BTreeMap<WorkloadId, Waiting> = BTreeMap::new();
        let mut reserved: BTreeMap<WorkloadId, u64> = BTreeMap::new();
        let mut cycles_shown = 0_u64;
        // The step being read: whether its cycle has begun, and what
        // the cycle said about those that wait.
        let mut step = None;
        let mut in_cycle = false;
        let mut verdicts: BTreeMap<WorkloadId, Verdict> = BTreeMap::new();
        let mut cycle_end = None;

        let close = |waiting: &mut BTreeMap<WorkloadId, Waiting>,
                     verdicts: &mut BTreeMap<WorkloadId, Verdict>,
                     holdings: &Holdings,
                     reserved: &BTreeMap<WorkloadId, u64>,
                     cycles_shown: u64,
                     now: At,
                     out: &mut Vec<Violation>| {
            let taken: u64 = verdicts
                .iter()
                .filter(|(_, verdict)| verdict.admitted)
                .map(|(workload, _)| holdings.gpus.get(workload).copied().unwrap_or(0))
                .sum();
            let reserved_all: u64 = reserved.values().sum();
            for (workload, waits) in waiting.iter_mut() {
                // It began to wait before this cycle did.
                if waits.since_cycle >= cycles_shown {
                    continue;
                }
                let verdict = verdicts.get(workload);
                let for_capacity = verdict.is_none_or(|verdict| verdict.for_capacity);
                let own = reserved.get(workload).copied();
                let free = capacity
                    .saturating_sub(holdings.held)
                    .saturating_sub(reserved_all - own.unwrap_or(0))
                    .saturating_sub(taken);
                let enough = waits.gpus <= capacity && free >= waits.gpus + (waits.gpus / 8).max(2);
                if !(for_capacity && own.is_none() && enough) {
                    waits.stretch = None;
                    continue;
                }
                let (began, lasted) = waits.stretch.get_or_insert((now, 0));
                *lasted += 1;
                if *lasted > u64::from(self.cycles) && !waits.reported {
                    waits.reported = true;
                    let reasons = verdict.map_or_else(
                        || "the cycles said nothing about it".to_owned(),
                        |verdict| format!("its last reasons: {}", verdict.reasons.join("; ")),
                    );
                    out.push(late(
                        self.name(),
                        workload,
                        format!(
                            "workload {workload} asks for {} GPU(s) and has waited for capacity \
                             through {lasted} cycles, from {} ms (step {}) to {} ms (step {}), \
                             while at least {free} of {capacity} GPU(s) were free; {reasons}",
                            waits.gpus, began.time_ms, began.step, now.time_ms, now.step
                        ),
                        now,
                    ));
                }
            }
            verdicts.clear();
        };

        for entry in entries {
            let now = at(entry);
            if step != Some(entry.step) {
                if in_cycle {
                    let end = cycle_end.unwrap_or(now);
                    close(
                        &mut waiting,
                        &mut verdicts,
                        &holdings,
                        &reserved,
                        cycles_shown,
                        end,
                        out,
                    );
                }
                step = Some(entry.step);
                in_cycle = false;
            }
            if matches!(entry.event, Event::Unit { .. } | Event::Decision(_)) && !in_cycle {
                in_cycle = true;
                cycles_shown += 1;
            }
            if in_cycle {
                cycle_end = Some(now);
            }
            match holdings.follow(entry) {
                Some((workload, Became::Waiting)) => {
                    let gpus = holdings.gpus.get(workload).copied().unwrap_or(0);
                    waiting.entry(workload.clone()).or_insert(Waiting {
                        gpus,
                        since_cycle: cycles_shown,
                        stretch: None,
                        reported: false,
                    });
                }
                Some((workload, _)) => {
                    waiting.remove(workload);
                }
                None => {}
            }
            let Event::Decision(record) = &entry.event else {
                continue;
            };
            let Some(workload) = &record.workload else {
                continue;
            };
            // Reservations, of the workload's own or for a preemption.
            match record.kind {
                DecisionKind::Reserved | DecisionKind::PreemptionPlanned => {
                    let gpus = record
                        .notes
                        .iter()
                        .find_map(|note| {
                            let rest = &note[note.find(" holds ")? + " holds ".len()..];
                            let digits: String =
                                rest.chars().take_while(char::is_ascii_digit).collect();
                            digits.parse::<u64>().ok()
                        })
                        .or_else(|| holdings.gpus.get(workload).copied())
                        .unwrap_or(0);
                    reserved.insert(workload.clone(), gpus);
                }
                DecisionKind::Placed
                | DecisionKind::Backfilled
                | DecisionKind::Withdrawn
                | DecisionKind::Rejected => {
                    reserved.remove(workload);
                }
                DecisionKind::LifecycleAdvanced
                    if record
                        .notes
                        .iter()
                        .any(|note| reservation_ended(note) || note.contains("was called off")) =>
                {
                    reserved.remove(workload);
                }
                _ => {}
            }
            // What the cycle said about one that waits.
            if matches!(
                record.kind,
                DecisionKind::Pending | DecisionKind::Reserved | DecisionKind::PreemptionPlanned
            ) {
                let admission = record.admission.as_deref().unwrap_or("");
                let capacity_only = record.kind == DecisionKind::Pending
                    && admission == "blocked on capacity"
                    && record
                        .top_reasons
                        .iter()
                        .all(|reason| reason.code == ReasonCode::InsufficientCapacity);
                verdicts.insert(
                    workload.clone(),
                    Verdict {
                        for_capacity: capacity_only,
                        admitted: record.kind == DecisionKind::Pending
                            && admission.starts_with("admitted"),
                        reasons: record
                            .top_reasons
                            .iter()
                            .map(|reason| format!("{:?}: {}", reason.code, reason.detail))
                            .collect(),
                    },
                );
            }
        }
        if in_cycle {
            if let Some(end) = cycle_end {
                close(
                    &mut waiting,
                    &mut verdicts,
                    &holdings,
                    &reserved,
                    cycles_shown,
                    end,
                    out,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_notes_are_read_as_the_lifecycle_writes_them() {
        let id = |text: &str| AllocationId::new(text).unwrap();
        assert_eq!(
            lifecycle_note("allocation w-1-0-c2 is fabric-ready"),
            Some((id("w-1-0-c2"), AllocationState::FabricReady))
        );
        assert_eq!(
            lifecycle_note("allocation train-c7-1 is releasing"),
            Some((id("train-c7-1"), AllocationState::Releasing))
        );
        assert_eq!(
            lifecycle_note("allocation a of workload w is running"),
            Some((id("a"), AllocationState::Running))
        );
        for other in [
            "allocation a is not in the snapshot",
            "3 allocation(s) that had ended were removed",
            "reservation r stands",
            "allocation  is bound",
            "",
        ] {
            assert_eq!(lifecycle_note(other), None, "{other:?}");
        }
    }

    #[test]
    fn times_and_endings_are_read_out_of_notes() {
        let reserved = "reservation rsv-w-1 holds 144 GPU(s), expected to start at 1032000 ms";
        assert_eq!(
            millis_after(reserved, "expected to start at "),
            Some(1_032_000)
        );
        let planned = "4 workload(s) are stopped by 1034000 ms to make room for workload w";
        assert_eq!(millis_after(planned, "stopped by "), Some(1_034_000));
        assert_eq!(millis_after(planned, "expected to start at "), None);
        assert_eq!(millis_after("stopped by soon", "stopped by "), None);
        for ended in [
            "reservation r of workload w has expired",
            "reservation r is cancelled: workload w is gone",
            "reservation r is consumed: workload w runs",
        ] {
            assert!(reservation_ended(ended), "{ended}");
        }
        assert!(!reservation_ended("reservation r stands"));
        assert!(!reservation_ended("allocation a has expired"));
    }
}
