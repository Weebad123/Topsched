//! The clocks an engine runs on.
//!
//! The core's [`Clock`] trait is where a driver of cycles gets the time
//! from. The core brings the clocks of tests and simulation,
//! [`ManualClock`] and [`FixedClock`]; this module adds the one a real
//! engine uses, [`SystemClock`], and [`SharedClock`], the form in which
//! the engine's tasks share whichever clock they were given.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use topsched_core::prelude::Timestamp;

pub use topsched_core::prelude::{Clock, FixedClock, ManualClock};

/// A clock shared between the tasks of an engine.
pub type SharedClock = Arc<dyn Clock>;

/// The wall clock: milliseconds since the Unix epoch, as the operating
/// system says.
///
/// The wall clock can be set back, so two readings need not be in
/// order. A system clock set before 1970 reads as the epoch itself, and
/// one further ahead than a [`Timestamp`] holds reads as the last time
/// there is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SystemClock;

impl SystemClock {
    /// The wall clock, ready to be shared.
    #[must_use]
    pub fn shared() -> SharedClock {
        Arc::new(Self)
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Timestamp {
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| {
                u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
            });
        Timestamp::from_millis(millis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_core::prelude::DurationMs;

    fn wall_millis() -> u64 {
        u64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis(),
        )
        .unwrap()
    }

    #[test]
    fn the_system_clock_reads_the_wall_clock_in_milliseconds() {
        let before = wall_millis();
        let now = SystemClock.now().as_millis();
        let after = wall_millis();
        assert!(
            before <= now && now <= after,
            "{before} <= {now} <= {after}"
        );
        // Milliseconds, not seconds or microseconds: after 2020 and
        // before 2100.
        assert!(now > 1_577_836_800_000 && now < 4_102_444_800_000);
    }

    #[test]
    fn the_system_clock_moves() {
        let first = SystemClock.now();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let elapsed = SystemClock.now().saturating_sub(first);
        assert!(elapsed >= DurationMs::from_millis(15), "{elapsed:?}");
    }

    #[test]
    fn any_clock_can_be_shared() {
        let manual = Arc::new(ManualClock::new(Timestamp::from_millis(5)));
        let clocks: [SharedClock; 3] = [
            SystemClock::shared(),
            Arc::new(FixedClock(Timestamp::from_millis(9))),
            manual.clone(),
        ];
        assert!(clocks[0].now().as_millis() > 0);
        assert_eq!(clocks[1].now(), Timestamp::from_millis(9));
        manual.advance(DurationMs::from_millis(2));
        assert_eq!(clocks[2].now(), Timestamp::from_millis(7));

        // A shared clock crosses into a task.
        let clock = clocks[1].clone();
        let read = std::thread::spawn(move || clock.now()).join().unwrap();
        assert_eq!(read, Timestamp::from_millis(9));
    }
}
