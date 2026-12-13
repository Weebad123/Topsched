//! Where the driver of a cycle gets the time from.
//!
//! A cycle never reads a clock: `now` is one of its inputs. The code
//! that *calls* cycles needs one, and gets it through [`Clock`], so that
//! a simulation can put its own time in the place of the wall clock.
//!
//! * [`FixedClock`] always says the same time.
//! * [`ManualClock`] says the time it was last set to, and can be shared
//!   between threads: a simulator advances it, a scheduler reads it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use topsched_model::ids::{DurationMs, Timestamp};

/// A source of the current time.
pub trait Clock: Send + Sync {
    /// The current time.
    fn now(&self) -> Timestamp;
}

impl<C: Clock + ?Sized> Clock for &C {
    fn now(&self) -> Timestamp {
        (**self).now()
    }
}

impl<C: Clock + ?Sized> Clock for Box<C> {
    fn now(&self) -> Timestamp {
        (**self).now()
    }
}

impl<C: Clock + ?Sized> Clock for Arc<C> {
    fn now(&self) -> Timestamp {
        (**self).now()
    }
}

/// A clock that always says the same time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FixedClock(pub Timestamp);

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        self.0
    }
}

/// A clock that says the time it was last set to.
///
/// It is set through a shared reference, so one clock behind an
/// [`Arc`] can be moved by one thread and read by others. Nothing keeps
/// it from being set back: a test that wants time to run backwards can
/// have it.
#[derive(Debug, Default)]
pub struct ManualClock {
    millis: AtomicU64,
}

impl ManualClock {
    /// A clock that says `now`.
    #[must_use]
    pub fn new(now: Timestamp) -> Self {
        Self {
            millis: AtomicU64::new(now.as_millis()),
        }
    }

    /// Sets the clock to `now`.
    pub fn set(&self, now: Timestamp) {
        self.millis.store(now.as_millis(), Ordering::SeqCst);
    }

    /// Moves the clock on by `by` and returns the time it then says.
    /// The clock stops at the last time there is rather than wrapping
    /// round.
    ///
    /// Two threads that advance the clock at once both take effect.
    pub fn advance(&self, by: DurationMs) -> Timestamp {
        let step = by.as_millis();
        let mut current = self.millis.load(Ordering::SeqCst);
        loop {
            let next = current.saturating_add(step);
            match self.millis.compare_exchange_weak(
                current,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return Timestamp::from_millis(next),
                Err(seen) => current = seen,
            }
        }
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_millis(self.millis.load(Ordering::SeqCst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(ms: u64) -> Timestamp {
        Timestamp::from_millis(ms)
    }

    fn ms(ms: u64) -> DurationMs {
        DurationMs::from_millis(ms)
    }

    #[test]
    fn a_fixed_clock_never_moves() {
        let clock = FixedClock(at(1_765_152_000_000));
        assert_eq!(clock.now(), at(1_765_152_000_000));
        assert_eq!(clock.now(), clock.now());
        assert_eq!(FixedClock::default().now(), Timestamp::UNIX_EPOCH);
    }

    #[test]
    fn a_manual_clock_says_what_it_was_set_to() {
        let clock = ManualClock::new(at(1_000));
        assert_eq!(clock.now(), at(1_000));
        assert_eq!(clock.advance(ms(500)), at(1_500));
        assert_eq!(clock.now(), at(1_500));
        assert_eq!(clock.advance(DurationMs::ZERO), at(1_500));
        clock.set(at(10));
        assert_eq!(clock.now(), at(10));
        assert_eq!(ManualClock::default().now(), Timestamp::UNIX_EPOCH);
    }

    #[test]
    fn advancing_stops_at_the_end_of_time() {
        let clock = ManualClock::new(at(u64::MAX - 5));
        assert_eq!(clock.advance(ms(5)), at(u64::MAX));
        assert_eq!(clock.advance(ms(1)), at(u64::MAX));
        assert_eq!(clock.advance(ms(u64::MAX)), at(u64::MAX));
        assert_eq!(clock.now(), at(u64::MAX));
    }

    #[test]
    fn clocks_work_behind_references_boxes_and_arcs() {
        fn read(clock: impl Clock) -> Timestamp {
            clock.now()
        }
        let fixed = FixedClock(at(7));
        assert_eq!(read(fixed), at(7));
        // By reference: the clock is still the caller's afterwards.
        let manual = ManualClock::new(at(7));
        assert_eq!(read(&manual), at(7));
        assert_eq!(manual.advance(ms(1)), at(8));
        let boxed: Box<dyn Clock> = Box::new(fixed);
        assert_eq!(read(&boxed), at(7));
        assert_eq!(read(boxed), at(7));
        let shared = Arc::new(ManualClock::new(at(1)));
        let reader: Arc<dyn Clock> = shared.clone();
        shared.advance(ms(2));
        assert_eq!(read(reader), at(3));
    }

    #[test]
    fn advances_from_several_threads_all_count() {
        let clock = Arc::new(ManualClock::new(at(0)));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let clock = Arc::clone(&clock);
                scope.spawn(move || {
                    for _ in 0..1_000 {
                        clock.advance(ms(3));
                    }
                });
            }
        });
        assert_eq!(clock.now(), at(8 * 1_000 * 3));
    }
}
