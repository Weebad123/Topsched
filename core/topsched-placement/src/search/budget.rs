//! How much work a placement search may do.
//!
//! A [`Budget`] holds the limits; a [`Meter`] counts work against one of
//! them. The unit of work is an *expansion*: one step of the search, such
//! as looking at one domain or one GPU. Counting steps rather than
//! reading a clock keeps the search deterministic: the same inputs always
//! stop at the same point.
//!
//! A search whose meter runs out reports
//! [`ReasonCode::TimeBudgetExceeded`]; [`Exhausted`] converts into it.

use serde::{Deserialize, Serialize};
use thiserror::Error;
use topsched_model::reasons::ReasonCode;

/// The limits of one placement search.
///
/// Deserialization fills in missing fields from [`Default`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Budget {
    /// Partial placements kept per step of the beam search. Default 8.
    pub beam_width: u32,
    /// Expansions the full search may make. Default 200 000.
    pub max_expansions: u64,
    /// Complete candidates kept for scoring. Default 16.
    pub max_candidates: u32,
    /// Expansions the fast path may make before giving way to the full
    /// search. Default 2 000.
    pub fast_path_max_expansions: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            beam_width: 8,
            max_expansions: 200_000,
            max_candidates: 16,
            fast_path_max_expansions: 2_000,
        }
    }
}

/// A [`Meter`] was asked for more than it had left.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Error)]
#[error("the search budget is exhausted")]
pub struct Exhausted;

impl From<Exhausted> for ReasonCode {
    fn from(_: Exhausted) -> Self {
        Self::TimeBudgetExceeded
    }
}

/// Counts work against a limit.
///
/// `spent` never exceeds `limit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Meter {
    spent: u64,
    limit: u64,
}

impl Meter {
    /// A meter with nothing spent.
    #[must_use]
    pub const fn new(limit: u64) -> Self {
        Self { spent: 0, limit }
    }

    /// A meter for the full search: [`Budget::max_expansions`].
    #[must_use]
    pub const fn for_search(budget: &Budget) -> Self {
        Self::new(budget.max_expansions)
    }

    /// A meter for the fast path: [`Budget::fast_path_max_expansions`].
    #[must_use]
    pub const fn for_fast_path(budget: &Budget) -> Self {
        Self::new(budget.fast_path_max_expansions)
    }

    /// Spends `units`.
    ///
    /// # Errors
    ///
    /// Returns [`Exhausted`] if fewer than `units` remain. The meter is
    /// then spent in full, so every later charge of one unit or more
    /// fails too: a search that ran out stays out.
    pub fn charge(&mut self, units: u64) -> Result<(), Exhausted> {
        if units > self.remaining() {
            self.spent = self.limit;
            return Err(Exhausted);
        }
        self.spent += units;
        Ok(())
    }

    /// Units spent so far.
    #[must_use]
    pub const fn spent(&self) -> u64 {
        self.spent
    }

    /// The most that may be spent.
    #[must_use]
    pub const fn limit(&self) -> u64 {
        self.limit
    }

    /// Units that may still be spent.
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.limit - self.spent
    }

    /// Whether nothing remains.
    #[must_use]
    pub const fn is_exhausted(&self) -> bool {
        self.spent >= self.limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let budget = Budget::default();
        assert_eq!(budget.beam_width, 8);
        assert_eq!(budget.max_expansions, 200_000);
        assert_eq!(budget.max_candidates, 16);
        assert_eq!(budget.fast_path_max_expansions, 2_000);
    }

    #[test]
    fn budget_round_trips_and_fills_defaults() {
        let budget = Budget {
            beam_width: 2,
            ..Budget::default()
        };
        let json = serde_json::to_string(&budget).unwrap();
        assert_eq!(serde_json::from_str::<Budget>(&json).unwrap(), budget);
        assert_eq!(
            serde_json::from_str::<Budget>("{}").unwrap(),
            Budget::default()
        );
        let partial: Budget = serde_json::from_str(r#"{"max_candidates": 3}"#).unwrap();
        assert_eq!(partial.max_candidates, 3);
        assert_eq!(partial.max_expansions, 200_000);
        assert!(serde_json::from_str::<Budget>(r#"{"beam": 3}"#).is_err());
    }

    #[test]
    fn meters_take_their_limit_from_the_budget() {
        let budget = Budget::default();
        assert_eq!(Meter::for_search(&budget).limit(), 200_000);
        assert_eq!(Meter::for_fast_path(&budget).limit(), 2_000);
    }

    #[test]
    fn charging_up_to_the_limit_succeeds() {
        let mut meter = Meter::new(10);
        assert_eq!((meter.spent(), meter.remaining()), (0, 10));
        assert!(!meter.is_exhausted());
        assert_eq!(meter.charge(4), Ok(()));
        assert_eq!(meter.charge(0), Ok(()));
        assert_eq!((meter.spent(), meter.remaining()), (4, 6));
        assert_eq!(meter.charge(6), Ok(()));
        assert_eq!((meter.spent(), meter.remaining()), (10, 0));
        // Spent exactly: exhausted, though no charge has failed yet.
        assert!(meter.is_exhausted());
        assert_eq!(meter.charge(0), Ok(()));
        assert_eq!(meter.charge(1), Err(Exhausted));
    }

    #[test]
    fn a_failed_charge_exhausts_the_meter() {
        let mut meter = Meter::new(10);
        meter.charge(3).unwrap();
        assert_eq!(meter.charge(8), Err(Exhausted));
        assert!(meter.is_exhausted());
        assert_eq!((meter.spent(), meter.remaining()), (10, 0));
        // Even a charge that would have fitted before now fails.
        assert_eq!(meter.charge(1), Err(Exhausted));
    }

    #[test]
    fn huge_charges_do_not_overflow() {
        let mut meter = Meter::new(u64::MAX);
        meter.charge(u64::MAX - 1).unwrap();
        assert_eq!(meter.charge(u64::MAX), Err(Exhausted));
        assert_eq!(meter.spent(), u64::MAX);

        let mut empty = Meter::new(0);
        assert!(empty.is_exhausted());
        assert_eq!(empty.charge(0), Ok(()));
        assert_eq!(empty.charge(1), Err(Exhausted));
    }

    #[test]
    fn exhaustion_is_time_budget_exceeded() {
        assert_eq!(ReasonCode::from(Exhausted), ReasonCode::TimeBudgetExceeded);
        let run = || -> Result<(), ReasonCode> {
            Meter::new(1).charge(2)?;
            Ok(())
        };
        assert_eq!(run(), Err(ReasonCode::TimeBudgetExceeded));
        assert_eq!(Exhausted.to_string(), "the search budget is exhausted");
    }
}
