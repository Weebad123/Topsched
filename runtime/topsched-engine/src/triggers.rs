//! When a cycle runs.
//!
//! A [`TriggerPolicy`] is told what happens, by `on_…` calls, and
//! asked two things: whether a cycle should start now
//! ([`should_run`](TriggerPolicy::should_run)) and, if not, when to ask
//! again ([`next_wakeup`](TriggerPolicy::next_wakeup)). It is
//! synchronous and reads no clock: every call takes `now`. The loop
//! that drives cycles sleeps until the wakeup or until something
//! happens, whichever is first.
//!
//! # The rules
//!
//! 1. **No sooner than `min_gap`.** A cycle never starts less than
//!    `min_gap` after the one before it started, whatever is waiting.
//! 2. **When something waits.** A change of the mirror that
//!    [wants a cycle](MirrorChange::wants_cycle), a signal or a manual
//!    request starts a cycle as soon as rule 1 allows.
//! 3. **At least every `interval`.** With nothing waiting, a cycle
//!    starts once `interval` has passed since the last one started:
//!    deadlines and aging move on by themselves. The first cycle of all
//!    starts at once.
//! 4. **After a conflict.** A commit that lost to a concurrent write
//!    starts a cycle as soon as rule 1 allows, to decide again on what
//!    is now true: at most `max_conflict_retries` times in a row. After
//!    that the conflict waits for the interval like everything else.
//!    The row ends with a cycle in which no conflict is reported.
//! 5. **One run for all.** Whatever is waiting when a cycle starts is
//!    answered by that cycle. The reason given is the first that
//!    applies of manual, conflict retry, signal, change, timer.
//!
//! ```
//! use topsched_core::prelude::Timestamp;
//! use topsched_engine::config::CycleTiming;
//! use topsched_engine::triggers::{TriggerPolicy, TriggerReason};
//!
//! let at = Timestamp::from_millis;
//! // interval 1 s, min_gap 50 ms
//! let mut triggers = TriggerPolicy::new(&CycleTiming::default());
//! assert_eq!(triggers.should_run(at(0)), Some(TriggerReason::Timer));
//! triggers.on_cycle_finished(at(5), false);
//!
//! triggers.on_signal(at(10));
//! assert_eq!(triggers.should_run(at(10)), None); // too soon
//! assert_eq!(triggers.next_wakeup(at(10)), at(50));
//! assert_eq!(triggers.should_run(at(50)), Some(TriggerReason::Signal));
//! assert_eq!(triggers.next_wakeup(at(60)), at(1_050)); // the interval
//! ```

use topsched_core::prelude::{DurationMs, Timestamp};

use crate::config::CycleTiming;
use crate::snapshot_feed::MirrorChange;

/// Why a cycle starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TriggerReason {
    /// The mirror changed in a way that may let a cycle decide
    /// something.
    Change,
    /// A signal arrived.
    Signal,
    /// Somebody asked for a cycle.
    Manual,
    /// The interval has passed.
    Timer,
    /// A commit lost to a concurrent write and is decided again.
    ConflictRetry,
}

impl TriggerReason {
    /// Every reason, in the order in which one is given when several
    /// apply.
    pub const BY_PRECEDENCE: [Self; 5] = [
        Self::Manual,
        Self::ConflictRetry,
        Self::Signal,
        Self::Change,
        Self::Timer,
    ];

    /// The reason's name, for logs and metric labels.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Change => "change",
            Self::Signal => "signal",
            Self::Manual => "manual",
            Self::Timer => "timer",
            Self::ConflictRetry => "conflict-retry",
        }
    }
}

impl core::fmt::Display for TriggerReason {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Decides when cycles run. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriggerPolicy {
    interval: DurationMs,
    min_gap: DurationMs,
    max_conflict_retries: u32,
    /// When the last cycle started.
    last_start: Option<Timestamp>,
    manual: bool,
    signal: bool,
    change: bool,
    /// A conflict is waiting to be decided again.
    conflict: bool,
    /// How many cycles in a row started as conflict retries.
    conflict_streak: u32,
    /// Whether a conflict was reported since the last cycle started.
    conflict_in_cycle: bool,
    /// Since when the oldest unanswered trigger has waited.
    waiting_since: Option<Timestamp>,
    cycles: u64,
    idle_cycles: u64,
}

fn later(time: Timestamp, by: DurationMs) -> Timestamp {
    time.checked_add(by)
        .unwrap_or(Timestamp::from_millis(u64::MAX))
}

impl TriggerPolicy {
    /// A policy with the timing of `config`, with no cycle run yet and
    /// nothing waiting.
    ///
    /// The timing is taken as it is.
    /// [`EngineConfig::validate`](crate::config::EngineConfig::validate)
    /// is what keeps `min_gap` above zero and within `interval`; with a
    /// `min_gap` of zero rule 1 holds nothing back, and with one above
    /// `interval` it also holds back the timer.
    #[must_use]
    pub fn new(config: &CycleTiming) -> Self {
        Self {
            interval: config.interval,
            min_gap: config.min_gap,
            max_conflict_retries: config.max_conflict_retries,
            last_start: None,
            manual: false,
            signal: false,
            change: false,
            conflict: false,
            conflict_streak: 0,
            conflict_in_cycle: false,
            waiting_since: None,
            cycles: 0,
            idle_cycles: 0,
        }
    }

    fn wait_from(&mut self, now: Timestamp) {
        self.waiting_since = Some(self.waiting_since.map_or(now, |since| since.min(now)));
    }

    /// The mirror changed. Counts as something waiting only if the
    /// change [wants a cycle](MirrorChange::wants_cycle): a workload's
    /// record being written again, say, does not.
    pub fn on_change(&mut self, change: &MirrorChange, now: Timestamp) {
        if change.wants_cycle() {
            self.change = true;
            self.wait_from(now);
        }
    }

    /// A signal arrived.
    pub fn on_signal(&mut self, now: Timestamp) {
        self.signal = true;
        self.wait_from(now);
    }

    /// Somebody asked for a cycle.
    pub fn on_manual(&mut self, now: Timestamp) {
        self.manual = true;
        self.wait_from(now);
    }

    /// A commit lost to a concurrent write. Several conflicts before
    /// the next cycle starts are one.
    pub fn on_conflict(&mut self, now: Timestamp) {
        self.conflict = true;
        self.conflict_in_cycle = true;
        self.wait_from(now);
    }

    /// The cycle that [`should_run`](Self::should_run) started has
    /// finished. `had_work` says whether it decided anything.
    ///
    /// A cycle in which no conflict was reported ends the row of
    /// conflict retries (rule 4). `had_work` starts no cycle: a cycle
    /// that decided something is followed by another when what it
    /// committed comes back as a change of the mirror, or at the
    /// interval. It is counted, for
    /// [`idle_cycles`](Self::idle_cycles).
    pub fn on_cycle_finished(&mut self, _now: Timestamp, had_work: bool) {
        if !self.conflict_in_cycle {
            self.conflict_streak = 0;
        }
        if !had_work {
            self.idle_cycles = self.idle_cycles.saturating_add(1);
        }
    }

    /// The earliest time rule 1 lets a cycle start, as seen at `now`.
    fn gap_over(&self, now: Timestamp) -> Timestamp {
        match self.last_start {
            // A clock that was set back: the gap is counted from where
            // it is now, rather than waited out until the clock has
            // caught up with itself.
            Some(start) if start > now => later(now, self.min_gap),
            Some(start) => later(start, self.min_gap),
            None => now,
        }
    }

    /// The time the interval is up, as seen at `now`; never before the
    /// gap is.
    fn timer_due(&self, now: Timestamp) -> Timestamp {
        match self.last_start {
            Some(start) if start > now => later(now, self.interval),
            Some(start) => later(start, self.interval),
            None => now,
        }
        .max(self.gap_over(now))
    }

    /// Whether a conflict is waiting that may still be retried at once.
    fn retry_allowed(&self) -> bool {
        self.conflict && self.conflict_streak < self.max_conflict_retries
    }

    /// What is waiting, by precedence; the timer does not wait.
    fn waiting_reason(&self) -> Option<TriggerReason> {
        if self.manual {
            Some(TriggerReason::Manual)
        } else if self.retry_allowed() {
            Some(TriggerReason::ConflictRetry)
        } else if self.signal {
            Some(TriggerReason::Signal)
        } else if self.change {
            Some(TriggerReason::Change)
        } else {
            None
        }
    }

    /// Whether a cycle should start at `now`, and why.
    ///
    /// `Some` means the cycle starts: the caller runs it and then calls
    /// [`on_cycle_finished`](Self::on_cycle_finished). Everything that
    /// was waiting counts as answered by it, and `min_gap` and
    /// `interval` are counted from `now`. `None` changes nothing.
    pub fn should_run(&mut self, now: Timestamp) -> Option<TriggerReason> {
        if now < self.gap_over(now) {
            return None;
        }
        let reason = match self.waiting_reason() {
            Some(reason) => reason,
            None if now >= self.timer_due(now) => TriggerReason::Timer,
            None => return None,
        };
        // A conflict that waits is decided again by this cycle,
        // whatever started it. It counts in the row only if it was
        // still allowed to start one.
        if self.retry_allowed() {
            self.conflict_streak = self.conflict_streak.saturating_add(1);
        }
        self.manual = false;
        self.signal = false;
        self.change = false;
        self.conflict = false;
        self.conflict_in_cycle = false;
        self.waiting_since = None;
        self.last_start = Some(now);
        self.cycles = self.cycles.saturating_add(1);
        Some(reason)
    }

    /// The earliest time at or after `now` at which
    /// [`should_run`](Self::should_run) will say yes, if nothing else
    /// happens until then: what the loop sleeps until.
    ///
    /// It is `now` itself if a cycle should start now.
    #[must_use]
    pub fn next_wakeup(&self, now: Timestamp) -> Timestamp {
        let due = if self.waiting_reason().is_some() {
            self.gap_over(now)
        } else {
            self.timer_due(now)
        };
        due.max(now)
    }

    /// Whether anything is waiting for a cycle: a change, a signal, a
    /// manual request or a conflict, retried at once or not.
    #[must_use]
    pub fn is_waiting(&self) -> bool {
        self.manual || self.signal || self.change || self.conflict
    }

    /// Since when the oldest trigger not yet answered by a cycle has
    /// waited.
    #[must_use]
    pub fn waiting_since(&self) -> Option<Timestamp> {
        self.waiting_since
    }

    /// When the last cycle started.
    #[must_use]
    pub fn last_start(&self) -> Option<Timestamp> {
        self.last_start
    }

    /// How many cycles in a row started as conflict retries.
    #[must_use]
    pub fn conflict_streak(&self) -> u32 {
        self.conflict_streak
    }

    /// How many cycles were started.
    #[must_use]
    pub fn cycles(&self) -> u64 {
        self.cycles
    }

    /// How many finished cycles had no work.
    #[must_use]
    pub fn idle_cycles(&self) -> u64 {
        self.idle_cycles
    }
}
