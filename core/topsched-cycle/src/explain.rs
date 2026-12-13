//! Why a decision came out as it did.
//!
//! Every [`CommitUnit`] of a cycle comes with a [`DecisionRecord`]: the
//! decision, the cycle and policy it was made under, and what stood in
//! the way. An [`ExplainIndex`] keeps the latest record of every
//! workload, so that "why is my job not running?" has an answer long
//! after the cycle that decided it.
//!
//! # The rule
//!
//! A decision that leaves a workload without what it asked for says
//! why: every [`Pending`](DecisionKind::Pending),
//! [`Rejected`](DecisionKind::Rejected) and
//! [`Reserved`](DecisionKind::Reserved) record carries at least one
//! [`Reason`]. [`DecisionRecord::validate`] checks it, and a cycle's
//! output does not validate without it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use topsched_model::ids::{DomainId, Revision, WorkloadId};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_placement::ScoreBreakdown;

use crate::decisions::{CommitUnit, DecisionKind};
use crate::CycleError;

/// The most reasons a [`DecisionRecord`] carries: the most frequent of
/// the decision's trail.
pub const MAX_TOP_REASONS: usize = 5;

/// One decision of a cycle, explained.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionRecord {
    /// The number of the cycle that made the decision: the
    /// [`cycle_counter`](crate::CarryState::cycle_counter) it ran with.
    pub cycle: u64,
    /// The revision of the snapshot the cycle read.
    pub revision: Revision,
    /// The [fingerprint](crate::PolicySet::fingerprint) of the policy
    /// the cycle ran under.
    pub policy_fingerprint: u64,
    /// The workload the decision is about, if it is about one.
    pub workload: Option<WorkloadId>,
    /// What kind of decision it is.
    pub kind: DecisionKind,
    /// What admission said about the workload, in a few words, if it
    /// was asked.
    pub admission: Option<String>,
    /// The domain the workload was placed in, if it was placed: the
    /// narrowest that holds all its ranks.
    pub scope: Option<DomainId>,
    /// The score of the placement, if the workload was placed.
    pub score: Option<ScoreBreakdown>,
    /// The obstacles met, the most frequent first: at most
    /// [`MAX_TOP_REASONS`]. Never empty for a Pending, Rejected or
    /// Reserved decision.
    pub top_reasons: Vec<Reason>,
    /// Anything else worth knowing, in sentences.
    pub notes: Vec<String>,
}

impl DecisionRecord {
    /// Whether the record must carry a reason: see
    /// [the rule](self#the-rule).
    #[must_use]
    pub fn needs_reason(kind: DecisionKind) -> bool {
        matches!(
            kind,
            DecisionKind::Pending | DecisionKind::Rejected | DecisionKind::Reserved
        )
    }

    /// Checks [the rule](self#the-rule) and that the record carries no
    /// more than [`MAX_TOP_REASONS`] reasons.
    ///
    /// # Errors
    ///
    /// Returns [`CycleError::InconsistentInputs`] saying which.
    pub fn validate(&self) -> Result<(), CycleError> {
        let about = || match &self.workload {
            Some(workload) => format!("the {} record of workload {workload}", self.kind),
            None => format!("a {} record", self.kind),
        };
        if Self::needs_reason(self.kind) && self.top_reasons.is_empty() {
            return Err(CycleError::InconsistentInputs(format!(
                "{} carries no reason",
                about()
            )));
        }
        if self.top_reasons.len() > MAX_TOP_REASONS {
            return Err(CycleError::InconsistentInputs(format!(
                "{} carries {} reasons; the most is {MAX_TOP_REASONS}",
                about(),
                self.top_reasons.len()
            )));
        }
        Ok(())
    }

    /// The reason the decision is filed under: the first of
    /// `top_reasons`, the most frequent obstacle.
    #[must_use]
    pub fn primary_reason(&self) -> Option<ReasonCode> {
        self.top_reasons.first().map(|reason| reason.code)
    }
}

/// The most frequent reasons of `trail`, as a record carries them.
#[must_use]
pub fn top_reasons(trail: &ReasonTrail) -> Vec<Reason> {
    trail.top(MAX_TOP_REASONS).into_iter().cloned().collect()
}

/// A unit a part of the cycle has decided on, with the material for
/// its record. The cycle numbers it, files it and writes the record.
#[derive(Clone, Debug)]
pub(crate) struct Draft {
    pub(crate) unit: CommitUnit,
    pub(crate) admission: Option<String>,
    pub(crate) scope: Option<DomainId>,
    pub(crate) score: Option<ScoreBreakdown>,
    pub(crate) trail: ReasonTrail,
    pub(crate) notes: Vec<String>,
}

impl Draft {
    /// A draft of `kind` about `workload`, with nothing in it yet.
    pub(crate) fn new(kind: DecisionKind, workload: Option<WorkloadId>) -> Self {
        Self {
            unit: CommitUnit {
                seq: 0,
                workload,
                kind,
                deltas: Vec::new(),
                queue_ops: Vec::new(),
                notices: Vec::new(),
            },
            admission: None,
            scope: None,
            score: None,
            trail: ReasonTrail::new(),
            notes: Vec::new(),
        }
    }

    pub(crate) fn note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub(crate) fn reason(mut self, reason: Reason) -> Self {
        self.trail.push(reason);
        self
    }
}

/// The latest decision about every workload, and what keeps the
/// waiting ones waiting.
///
/// Feed it the records of every cycle with [`ingest`](Self::ingest).
/// It never forgets a workload by itself:
/// [`forget`](Self::forget) those that are gone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExplainIndex {
    latest: BTreeMap<WorkloadId, DecisionRecord>,
    /// The highest cycle number seen.
    cycle: Option<u64>,
    /// Per reason code: the workloads whose latest record is of the
    /// most recent cycle, leaves them waiting and is filed under it.
    waiting: BTreeMap<ReasonCode, u32>,
}

impl ExplainIndex {
    /// An index that knows nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `record` leaves its workload waiting, and under which
    /// reason it is filed if so.
    fn filed_under(record: &DecisionRecord) -> Option<ReasonCode> {
        let waits = matches!(
            record.kind,
            DecisionKind::Pending | DecisionKind::Reserved | DecisionKind::PreemptionPlanned
        );
        record.primary_reason().filter(|_| waits)
    }

    /// Takes in `records`, in the order given.
    ///
    /// * Of the records about one workload, the one of the latest cycle
    ///   is kept; of several of the same cycle, the last given. Records
    ///   about no workload are not kept.
    /// * [`pending_summary`](Self::pending_summary) counts the
    ///   workloads of the most recent cycle seen. A record of a newer
    ///   cycle starts the count afresh.
    ///
    /// Taking in the same records twice changes nothing.
    pub fn ingest(&mut self, records: &[DecisionRecord]) {
        for record in records {
            if self.cycle.is_none_or(|seen| record.cycle > seen) {
                self.cycle = Some(record.cycle);
                self.waiting.clear();
            }
            let Some(workload) = &record.workload else {
                continue;
            };
            let current = self.cycle == Some(record.cycle);
            match self.latest.get(workload) {
                Some(kept) if kept.cycle > record.cycle => continue,
                Some(kept) => {
                    // The record it replaces no longer counts.
                    if self.cycle == Some(kept.cycle) {
                        if let Some(code) = Self::filed_under(kept) {
                            self.uncount(code);
                        }
                    }
                }
                None => {}
            }
            if current {
                if let Some(code) = Self::filed_under(record) {
                    *self.waiting.entry(code).or_insert(0) += 1;
                }
            }
            self.latest.insert(workload.clone(), record.clone());
        }
    }

    fn uncount(&mut self, code: ReasonCode) {
        if let Some(count) = self.waiting.get_mut(&code) {
            *count -= 1;
            if *count == 0 {
                self.waiting.remove(&code);
            }
        }
    }

    /// The latest decision about `workload`, if there was one.
    #[must_use]
    pub fn why(&self, workload: &WorkloadId) -> Option<&DecisionRecord> {
        self.latest.get(workload)
    }

    /// What kept workloads waiting in the most recent cycle: per reason
    /// code, the number of workloads whose decision in that cycle left
    /// them waiting (Pending, Reserved or PreemptionPlanned) and is
    /// filed under it: its first, most frequent, reason. Each workload
    /// counts once, by its last decision of the cycle.
    #[must_use]
    pub fn pending_summary(&self) -> BTreeMap<ReasonCode, u32> {
        self.waiting.clone()
    }

    /// The number of the most recent cycle seen, if any record was.
    #[must_use]
    pub fn latest_cycle(&self) -> Option<u64> {
        self.cycle
    }

    /// Forgets `workload`, and returns the record that was kept of it.
    pub fn forget(&mut self, workload: &WorkloadId) -> Option<DecisionRecord> {
        let kept = self.latest.remove(workload)?;
        if self.cycle == Some(kept.cycle) {
            if let Some(code) = Self::filed_under(&kept) {
                self.uncount(code);
            }
        }
        Some(kept)
    }

    /// The number of workloads a record is kept of.
    #[must_use]
    pub fn len(&self) -> usize {
        self.latest.len()
    }

    /// Whether no record is kept.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.latest.is_empty()
    }

    /// Every record kept, by workload.
    pub fn records(&self) -> impl ExactSizeIterator<Item = &DecisionRecord> + '_ {
        self.latest.values()
    }
}
