//! Identifiers, counters and logical time.
//!
//! * **Numeric IDs** ([`GpuId`], [`NodeId`], …) index dense topology
//!   elements. They are cheap `Copy` integers with no validation.
//! * **Name IDs** ([`WorkloadId`], [`TenantId`], …) name user-facing objects.
//!   They are validated strings and cannot be constructed in an invalid state.
//! * **Counters** ([`Revision`], [`Epoch`], [`Attempt`]) are monotonically
//!   increasing integers.
//! * **Time** ([`Timestamp`], [`DurationMs`]) is plain millisecond arithmetic
//!   with no dependency on `std::time`, so it works equally under a real or a
//!   simulated clock.

use core::fmt;
use core::str::FromStr;

use serde::{Deserialize, Serialize, Serializer};

use crate::error::{ModelError, Result};

/// Defines a `Copy` integer newtype with `new`, `get` and `Display`.
macro_rules! numeric_newtype {
    ($(#[$meta:meta])* $name:ident($int:ty)) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name($int);

        impl $name {
            /// Wraps a raw value.
            #[must_use]
            pub const fn new(value: $int) -> Self {
                Self(value)
            }

            /// Returns the raw value.
            #[must_use]
            pub const fn get(self) -> $int {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.0, f)
            }
        }
    };
}

numeric_newtype!(
    /// Index of a GPU within the cluster.
    GpuId(u32)
);
numeric_newtype!(
    /// Index of a network interface card within the cluster.
    NicId(u32)
);
numeric_newtype!(
    /// Index of a compute node within the cluster.
    NodeId(u32)
);
numeric_newtype!(
    /// Index of an NVLink domain.
    DomainId(u32)
);
numeric_newtype!(
    /// Index of a network link.
    LinkId(u32)
);
numeric_newtype!(
    /// Index of a network switch.
    SwitchId(u32)
);
numeric_newtype!(
    /// Index of a fabric plane.
    PlaneId(u32)
);
numeric_newtype!(
    /// Index of a NIC rail.
    RailId(u16)
);

/// Defines a counter: a numeric newtype that starts at zero and can advance.
macro_rules! counter {
    ($(#[$meta:meta])* $name:ident($int:ty)) => {
        numeric_newtype!(
            $(#[$meta])*
            #[derive(Default)]
            $name($int)
        );

        impl $name {
            /// The first value of the counter.
            pub const ZERO: Self = Self(0);

            /// Returns the next value, or `None` if the counter is exhausted.
            #[must_use]
            pub const fn checked_next(self) -> Option<Self> {
                match self.0.checked_add(1) {
                    Some(next) => Some(Self(next)),
                    None => None,
                }
            }
        }
    };
}

counter!(
    /// Version of a stored object or of the cluster state as a whole.
    Revision(u64)
);
counter!(
    /// Generation of the scheduler, bumped on events such as leader change.
    Epoch(u64)
);
counter!(
    /// Number of the scheduling attempt made for a workload.
    Attempt(u32)
);

/// Longest permitted name ID, in characters.
pub const MAX_NAME_LEN: usize = 63;

/// Checks the shared name-ID rule: 1–63 characters from `[a-z0-9-]`,
/// starting and ending with an alphanumeric character.
pub(crate) fn validate_name(kind: &'static str, value: &str) -> Result<()> {
    let is_alnum = |b: &u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    let bytes = value.as_bytes();

    let reason = if bytes.is_empty() {
        "must not be empty"
    } else if !bytes.iter().all(|b| is_alnum(b) || *b == b'-') {
        "must contain only lowercase letters, digits and '-'"
    } else if bytes.len() > MAX_NAME_LEN {
        // Everything is ASCII by now, so bytes and characters coincide.
        "must be at most 63 characters long"
    } else if !bytes.first().is_some_and(is_alnum) || !bytes.last().is_some_and(is_alnum) {
        "must start and end with a lowercase letter or digit"
    } else {
        return Ok(());
    };
    Err(ModelError::invalid_id(kind, value, reason))
}

/// Defines a validated string newtype naming a user-facing object.
macro_rules! name_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        ///
        /// Holds 1–63 characters from `[a-z0-9-]`, starting and ending with
        /// an alphanumeric character. The rule is enforced by every
        /// constructor and by deserialization.
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
        #[serde(try_from = "String")]
        pub struct $name(String);

        impl $name {
            /// Validates `value` and wraps it.
            ///
            /// # Errors
            ///
            /// Returns [`ModelError::InvalidId`] if `value` breaks the
            /// naming rule.
            pub fn new(value: impl Into<String>) -> Result<Self> {
                Self::try_from(value.into())
            }

            /// Returns the name as a string slice.
            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl TryFrom<String> for $name {
            type Error = ModelError;

            fn try_from(value: String) -> Result<Self> {
                validate_name(stringify!($name), &value)?;
                Ok(Self(value))
            }
        }

        impl FromStr for $name {
            type Err = ModelError;

            fn from_str(value: &str) -> Result<Self> {
                validate_name(stringify!($name), value)?;
                Ok(Self(value.to_owned()))
            }
        }

        impl From<$name> for String {
            fn from(id: $name) -> Self {
                id.0
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(&self.0)
            }
        }
    };
}

name_id!(
    /// Name of a submitted workload.
    WorkloadId
);
name_id!(
    /// Name of a committed allocation.
    AllocationId
);
name_id!(
    /// Name of a capacity reservation.
    ReservationId
);
name_id!(
    /// Name of a tenant.
    TenantId
);
name_id!(
    /// Name of a project within a tenant.
    ProjectId
);
name_id!(
    /// Name of a scheduling queue.
    QueueId
);
name_id!(
    /// Name of a priority class.
    PriorityClassName
);

/// A point in time, in milliseconds since the Unix epoch.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Timestamp(u64);

impl Timestamp {
    /// The Unix epoch itself.
    pub const UNIX_EPOCH: Self = Self(0);

    /// Creates a timestamp from milliseconds since the Unix epoch.
    #[must_use]
    pub const fn from_millis(millis: u64) -> Self {
        Self(millis)
    }

    /// Returns the milliseconds since the Unix epoch.
    #[must_use]
    pub const fn as_millis(self) -> u64 {
        self.0
    }

    /// Returns the timestamp `duration` later, or `None` on overflow.
    #[must_use]
    pub const fn checked_add(self, duration: DurationMs) -> Option<Self> {
        match self.0.checked_add(duration.0) {
            Some(millis) => Some(Self(millis)),
            None => None,
        }
    }

    /// Returns the time elapsed from `earlier` to `self`, or a zero duration
    /// if `earlier` is in fact later.
    #[must_use]
    pub const fn saturating_sub(self, earlier: Self) -> DurationMs {
        DurationMs(self.0.saturating_sub(earlier.0))
    }
}

/// A span of time, in milliseconds.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct DurationMs(u64);

impl DurationMs {
    /// A span of no time at all.
    pub const ZERO: Self = Self(0);

    /// Creates a duration from a number of milliseconds.
    #[must_use]
    pub const fn from_millis(millis: u64) -> Self {
        Self(millis)
    }

    /// Returns the number of milliseconds.
    #[must_use]
    pub const fn as_millis(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_ids_round_trip_and_display() {
        const GPU: GpuId = GpuId::new(7);
        assert_eq!(GPU.get(), 7);
        assert_eq!(GPU.to_string(), "7");
        assert_eq!(RailId::new(u16::MAX).get(), u16::MAX);
        assert_eq!(NodeId::new(u32::MAX).to_string(), "4294967295");
    }

    #[test]
    fn numeric_ids_order_by_value() {
        let mut ids = [LinkId::new(3), LinkId::new(1), LinkId::new(2)];
        ids.sort();
        assert_eq!(ids, [LinkId::new(1), LinkId::new(2), LinkId::new(3)]);
    }

    #[test]
    fn counters_start_at_zero_and_stop_at_max() {
        assert_eq!(Revision::default(), Revision::ZERO);
        assert_eq!(Revision::ZERO.checked_next(), Some(Revision::new(1)));
        assert_eq!(
            Epoch::new(u64::MAX - 1).checked_next(),
            Some(Epoch::new(u64::MAX))
        );
        assert_eq!(Epoch::new(u64::MAX).checked_next(), None);
        assert_eq!(Attempt::new(u32::MAX).checked_next(), None);
        assert!(Attempt::new(1) < Attempt::new(2));
    }

    #[test]
    fn validate_name_reports_the_specific_reason() {
        let reason = |input: &str| match validate_name("K", input) {
            Err(ModelError::InvalidId {
                kind: "K", reason, ..
            }) => reason,
            other => panic!("expected InvalidId for {input:?}, got {other:?}"),
        };
        assert_eq!(reason(""), "must not be empty");
        assert_eq!(
            reason("a_b"),
            "must contain only lowercase letters, digits and '-'"
        );
        assert_eq!(
            reason(&"a".repeat(64)),
            "must be at most 63 characters long"
        );
        assert_eq!(
            reason("-a"),
            "must start and end with a lowercase letter or digit"
        );
        assert_eq!(
            reason("a-"),
            "must start and end with a lowercase letter or digit"
        );
    }

    #[test]
    fn name_id_conversions_agree() {
        let id = WorkloadId::new("train-1024").unwrap();
        assert_eq!(id, "train-1024".parse().unwrap());
        assert_eq!(id, WorkloadId::try_from("train-1024".to_owned()).unwrap());
        assert_eq!(id.as_str(), "train-1024");
        assert_eq!(id.as_ref(), "train-1024");
        assert_eq!(id.to_string(), "train-1024");
        assert_eq!(String::from(id), "train-1024");
    }

    #[test]
    fn name_id_error_names_its_own_type() {
        let kind = |err| match err {
            ModelError::InvalidId { kind, .. } => kind,
            other => panic!("unexpected {other:?}"),
        };
        assert_eq!(kind(WorkloadId::new("").unwrap_err()), "WorkloadId");
        assert_eq!(kind(QueueId::new("").unwrap_err()), "QueueId");
    }

    #[test]
    fn timestamp_arithmetic() {
        let t = Timestamp::from_millis(1_000);
        assert_eq!(
            t.checked_add(DurationMs::from_millis(500)),
            Some(Timestamp::from_millis(1_500))
        );
        assert_eq!(t.checked_add(DurationMs::ZERO), Some(t));
        assert_eq!(
            t.saturating_sub(Timestamp::from_millis(400)).as_millis(),
            600
        );
        assert_eq!(t.saturating_sub(t), DurationMs::ZERO);
        assert!(Timestamp::UNIX_EPOCH < t);
        assert!(DurationMs::from_millis(1) < DurationMs::from_millis(2));
    }

    #[test]
    fn timestamp_arithmetic_at_the_limits() {
        let max = Timestamp::from_millis(u64::MAX);
        assert_eq!(max.checked_add(DurationMs::ZERO), Some(max));
        assert_eq!(max.checked_add(DurationMs::from_millis(1)), None);
        assert_eq!(
            Timestamp::from_millis(u64::MAX - 1).checked_add(DurationMs::from_millis(1)),
            Some(max)
        );
        // Subtracting a later time clamps to zero instead of wrapping.
        assert_eq!(Timestamp::UNIX_EPOCH.saturating_sub(max), DurationMs::ZERO);
        assert_eq!(
            max.saturating_sub(Timestamp::UNIX_EPOCH).as_millis(),
            u64::MAX
        );
    }
}
