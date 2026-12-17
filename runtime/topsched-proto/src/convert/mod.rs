//! Conversions between the messages of `topsched.v1` and the core types.
//!
//! There is no trait of this crate's own to learn: the conversions are
//! the standard library's.
//!
//! * **Core to message** never fails: `impl From<&core::X> for v1::X`.
//!   Enums that carry nothing are `Copy`, and convert by value as well:
//!   `v1::LinkKind::from(kind)`.
//! * **Message to core** checks everything the schema promises and the
//!   core relies on: `impl TryFrom<v1::X> for core::X`, with
//!   [`ConvertError`] as its error. An enum travels as an `i32`:
//!   [`enum_from_i32`] makes a generated enum of it, and
//!   `TryFrom<v1::E> for core::E` the core's.
//!
//! One module per `.proto` file holds them: [`common`], [`topology`],
//! [`workload`] and [`state`].
//!
//! ```
//! use topsched_proto::topsched_model::shape::ParallelismShape;
//! use topsched_proto::{v1, ConvertError};
//!
//! // Core to message, and back.
//! let shape = ParallelismShape::new(2, 1, 4, 2, 1).unwrap();
//! let message = v1::ParallelismShape::from(&shape);
//! assert_eq!(ParallelismShape::try_from(message), Ok(shape));
//!
//! // What the core refuses is refused at its field.
//! let error = ParallelismShape::try_from(v1::ParallelismShape { tp: 0, ..message }).unwrap_err();
//! assert!(matches!(error, ConvertError::Model { .. }));
//! assert_eq!(error.path(), "tp");
//! ```
//!
//! # Paths
//!
//! A [`ConvertError`] names the field at fault by its dotted path,
//! relative to the message converted and in the schema's own names:
//! `role_sets[2].shape.tp`. A oneof nothing is set in is `kind`, the name
//! every oneof of the schema has. Whoever converts a message inside
//! another puts the field's name in front with
//! [`ConvertResultExt::at`]; the helpers here do it for the field they
//! are given.
//!
//! # What is checked, and by whom
//!
//! Every `TryFrom` builds its core value through the core's validating
//! constructor: `Workload::new`, `Allocation::new`, `ParallelismShape::new`
//! and so on. What the core refuses comes back as
//! [`ConvertError::Model`], at the field the core named where it named
//! one. Before that, the conversion checks what only the wire can get
//! wrong:
//!
//! * a message field that is required and absent: [`req`];
//! * an enum that is unknown or left unspecified: [`enum_from_i32`];
//! * a list the schema says is sorted and unique, and is not:
//!   [`sorted_unique`]. The core's constructors would sort such a list
//!   quietly; the conversion refuses it instead, so that a message which
//!   converts is the message its core value converts back to;
//! * a number that does not fit the core's narrower type, a `uint32`
//!   that holds a NUMA node or a rail: [`ConvertError::OutOfRange`].
//!
//! # Round trips
//!
//! A core value turned into a message and back is the value it was, with
//! one exception: a queue's guarantee of zero GPUs for a model, written
//! out, comes back as no guarantee for it, which the core reads the same
//! way. A message turned into a core value and back is the message it
//! was if it says everything in full; a message that leaves out what has
//! a default, a workload's preferences or a generator's parameters,
//! comes back with the default written out, and stays as it is from then
//! on. `tests/convert_round_trip.rs` holds the conversions to both.

use std::fmt;

use topsched_model::error::ModelError;

use crate::error::{ConvertError, ConvertResult, ConvertResultExt};

pub mod common;
pub mod state;
pub mod topology;
pub mod workload;

pub use self::common::{
    detail_from_status, error_detail, grpc_code, labels_from_proto, labels_to_proto, page_size,
    status_from_detail, MAX_PAGE_SIZE,
};
pub use self::topology::{domain_view, topology_summary};
pub use self::workload::workload_from_submission;

// ---------------------------------------------------------------------
// The helpers every conversion is built from
// ---------------------------------------------------------------------

/// The value of a message field, which prost generates as an `Option`.
///
/// # Errors
///
/// [`ConvertError::Missing`] at `path` if the field is not set.
pub fn req<T>(opt: Option<T>, path: &str) -> ConvertResult<T> {
    opt.ok_or_else(|| ConvertError::missing(path))
}

/// The value of an enum field as the generated enum `E`: a value the
/// schema defines, other than `_UNSPECIFIED`.
///
/// Every enum of the schema has `_UNSPECIFIED = 0`, which is the default
/// of the generated enum: that is how it is told apart here.
///
/// # Errors
///
/// [`ConvertError::UnknownEnum`] at `path` for a number the schema does
/// not define, [`ConvertError::Unspecified`] at `path` for zero.
pub fn enum_from_i32<E>(value: i32, path: &str) -> ConvertResult<E>
where
    E: TryFrom<i32> + Default + PartialEq,
{
    let Ok(known) = E::try_from(value) else {
        return Err(ConvertError::UnknownEnum {
            path: path.to_owned(),
            value,
        });
    };
    if known == E::default() {
        return Err(ConvertError::Unspecified {
            path: path.to_owned(),
        });
    }
    Ok(known)
}

/// Checks that `items`, the entries of a repeated field in the order they
/// came, are sorted by `key_fn` with each key once: what the schema
/// promises of every list the core keeps sorted and unique.
///
/// A key may borrow from its entry: `|label| label.key.as_str()`.
///
/// # Errors
///
/// [`ConvertError::Duplicate`] at `path[i]` for the first entry whose key
/// is that of the entry before it, with the key as text;
/// [`ConvertError::Unsorted`] at `path[i]` for the first that sorts
/// before the entry ahead of it.
pub fn sorted_unique<'a, T, K>(
    items: &'a [T],
    key_fn: impl Fn(&'a T) -> K,
    path: &str,
) -> ConvertResult<()>
where
    K: Ord + fmt::Display,
{
    let mut previous: Option<K> = None;
    for (index, item) in items.iter().enumerate() {
        let key = key_fn(item);
        if let Some(previous) = &previous {
            match previous.cmp(&key) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => {
                    return Err(ConvertError::Duplicate {
                        path: format!("{path}[{index}]"),
                        key: key.to_string(),
                    })
                }
                std::cmp::Ordering::Greater => {
                    return Err(ConvertError::Unsorted {
                        path: format!("{path}[{index}]"),
                    })
                }
            }
        }
        previous = Some(key);
    }
    Ok(())
}

/// Converts every item of a repeated field with `f`, in order.
///
/// # Errors
///
/// The first error of `f`, with `path[i]` put in front of its path: the
/// `tp` of the third role set fails at `role_sets[2].tp`.
pub fn list<T, U>(
    items: Vec<T>,
    path: &str,
    mut f: impl FnMut(T) -> ConvertResult<U>,
) -> ConvertResult<Vec<U>> {
    items
        .into_iter()
        .enumerate()
        .map(|(index, item)| f(item).at_index(path, index))
        .collect()
}

// ---------------------------------------------------------------------
// What the modules share among themselves
// ---------------------------------------------------------------------

/// The value of an enum field as the core's enum `C`, by way of the
/// generated enum `P`.
pub(crate) fn core_enum<P, C>(value: i32, path: &str) -> ConvertResult<C>
where
    P: TryFrom<i32> + Default + PartialEq,
    C: TryFrom<P, Error = ConvertError>,
{
    C::try_from(enum_from_i32::<P>(value, path)?).at(path)
}

/// [`core_enum`] for an `optional` enum field: absent is `None`, and
/// present must be a value.
pub(crate) fn opt_core_enum<P, C>(value: Option<i32>, path: &str) -> ConvertResult<Option<C>>
where
    P: TryFrom<i32> + Default + PartialEq,
    C: TryFrom<P, Error = ConvertError>,
{
    value
        .map(|value| core_enum::<P, C>(value, path))
        .transpose()
}

/// A name ID, through the core's validating constructor.
pub(crate) fn name_id<T>(value: String, path: &str) -> ConvertResult<T>
where
    T: TryFrom<String, Error = ModelError>,
{
    T::try_from(value).map_err(|source| ConvertError::model(path, source))
}

/// A `uint32` field as the core's narrower integer `N`. `max` is the
/// most the core accepts, which may be less than `N` holds.
pub(crate) fn narrow<N>(value: u32, max: u32, path: &str) -> ConvertResult<N>
where
    N: TryFrom<u32>,
{
    let out_of_range = || ConvertError::OutOfRange {
        path: path.to_owned(),
        value: u64::from(value),
        max: u64::from(max),
    };
    if value > max {
        return Err(out_of_range());
    }
    N::try_from(value).map_err(|_| out_of_range())
}

/// What a core constructor refused, at the field it is about.
///
/// The core names a quantity by its field, and an ID or a duplicate by
/// its kind; `fields` says which field of the message each is, by the
/// core's name. Anything else, a contradiction between fields, is at
/// `otherwise`.
pub(crate) fn model_error(
    source: ModelError,
    otherwise: &str,
    fields: &[(&str, &str)],
) -> ConvertError {
    let named = match &source {
        ModelError::InvalidQuantity { field, .. } => Some(*field),
        ModelError::InvalidId { kind, .. } | ModelError::DuplicateEntry { kind, .. } => Some(*kind),
        _ => None,
    };
    let path = named
        .and_then(|name| fields.iter().find(|(core, _)| *core == name))
        .map_or(otherwise, |(_, field)| field);
    ConvertError::model(path, source)
}

/// A key that sorts by `K` and is shown as `D`: for [`sorted_unique`],
/// where the core's key has no text of its own.
pub(crate) struct By<K, D>(pub(crate) K, pub(crate) D);

impl<K: PartialEq, D> PartialEq for By<K, D> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<K: Eq, D> Eq for By<K, D> {}

impl<K: Ord, D> PartialOrd for By<K, D> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Ord, D> Ord for By<K, D> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl<K, D: fmt::Display> fmt::Display for By<K, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.1.fmt(f)
    }
}

/// A count as the schema carries it. The core numbers everything it
/// counts with `u32` IDs, so nothing it holds is cut short.
pub(crate) fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Both directions for a core enum that carries nothing and its
/// generated twin of the same name: `From<Core>` and `From<&Core>` for
/// the generated enum, and `TryFrom<Generated>` for the core's, which
/// refuses `_UNSPECIFIED`.
///
/// The matches have no wildcard: a variant the core gains does not
/// compile until it is listed here, and so until the schema has it.
macro_rules! unit_enum {
    ($name:ident { $($core:ident => $proto:ident),+ $(,)? }) => {
        impl From<$name> for v1::$name {
            fn from(value: $name) -> Self {
                match value {
                    $($name::$core => Self::$proto),+
                }
            }
        }

        impl From<&$name> for v1::$name {
            fn from(value: &$name) -> Self {
                Self::from(*value)
            }
        }

        impl TryFrom<v1::$name> for $name {
            type Error = $crate::error::ConvertError;

            /// # Errors
            ///
            /// [`ConvertError::Unspecified`](crate::ConvertError::Unspecified),
            /// with an empty path, for the `_UNSPECIFIED` value.
            fn try_from(value: v1::$name) -> $crate::error::ConvertResult<Self> {
                match value {
                    v1::$name::Unspecified => Err($crate::error::ConvertError::Unspecified {
                        path: String::new(),
                    }),
                    $(v1::$name::$proto => Ok(Self::$core)),+
                }
            }
        }
    };
}
pub(crate) use unit_enum;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1;

    #[test]
    fn a_required_field_is_there_or_missing_at_its_path() {
        assert_eq!(req(Some(7), "spec"), Ok(7));
        assert_eq!(req(None::<u8>, "spec"), Err(ConvertError::missing("spec")));
        assert_eq!(req(None::<u8>, ""), Err(ConvertError::missing("")));
    }

    #[test]
    fn an_enum_is_known_and_specified_or_refused_at_its_path() {
        assert_eq!(
            enum_from_i32::<v1::LinkKind>(2, "kind"),
            Ok(v1::LinkKind::Infiniband)
        );
        assert_eq!(
            enum_from_i32::<v1::LinkKind>(0, "kind"),
            Err(ConvertError::Unspecified {
                path: "kind".into()
            })
        );
        for value in [-1, 5, i32::MAX, i32::MIN] {
            assert_eq!(
                enum_from_i32::<v1::LinkKind>(value, "link.kind"),
                Err(ConvertError::UnknownEnum {
                    path: "link.kind".into(),
                    value
                })
            );
        }
    }

    #[test]
    fn a_sorted_list_passes_and_the_first_entry_out_of_place_is_named() {
        let id = |n: &u32| *n;
        assert_eq!(sorted_unique(&[1u32, 2, 5, 9], id, "gpu_ids"), Ok(()));
        assert_eq!(sorted_unique(&[] as &[u32], id, "gpu_ids"), Ok(()));
        assert_eq!(sorted_unique(&[4u32], id, "gpu_ids"), Ok(()));
        assert_eq!(
            sorted_unique(&[1u32, 5, 3, 2], id, "gpu_ids"),
            Err(ConvertError::Unsorted {
                path: "gpu_ids[2]".into()
            })
        );
        assert_eq!(
            sorted_unique(&[7u32, 7, 3], id, "gpu_ids"),
            Err(ConvertError::Duplicate {
                path: "gpu_ids[1]".into(),
                key: "7".into()
            })
        );
        // By a key of the entries, shown as itself.
        let entries = [("a", 1), ("b", 2), ("b", 3)];
        assert_eq!(
            sorted_unique(&entries, |entry| entry.0, "labels"),
            Err(ConvertError::Duplicate {
                path: "labels[2]".into(),
                key: "b".into()
            })
        );
        // A key that sorts by one thing and is shown as another.
        let dims = [(2, "DATA"), (1, "TENSOR")];
        assert_eq!(
            sorted_unique(&dims, |dim| By(dim.0, dim.1), "entries"),
            Err(ConvertError::Unsorted {
                path: "entries[1]".into()
            })
        );
        let dims = [(1, "TENSOR"), (1, "TENSOR")];
        assert_eq!(
            sorted_unique(&dims, |dim| By(dim.0, dim.1), "entries"),
            Err(ConvertError::Duplicate {
                path: "entries[1]".into(),
                key: "TENSOR".into()
            })
        );
    }

    #[test]
    fn a_list_converts_in_order_and_fails_at_the_index() {
        let double = |n: u32| -> ConvertResult<u32> {
            if n == 0 {
                Err(ConvertError::invalid("tp", "zero"))
            } else {
                Ok(n * 2)
            }
        };
        assert_eq!(list(vec![1, 2, 3], "role_sets", double), Ok(vec![2, 4, 6]));
        assert_eq!(list(Vec::new(), "role_sets", double), Ok(Vec::new()));
        assert_eq!(
            list(vec![1, 2, 0, 0], "role_sets", double),
            Err(ConvertError::invalid("role_sets[2].tp", "zero"))
        );
        // An error about the item as a whole is at the item.
        let whole = |_: u32| -> ConvertResult<u32> { Err(ConvertError::missing("")) };
        assert_eq!(
            list(vec![9], "claims", whole),
            Err(ConvertError::missing("claims[0]"))
        );
    }

    #[test]
    fn a_number_too_wide_for_the_core_is_out_of_range() {
        assert_eq!(narrow::<u8>(255, 255, "numa_node"), Ok(255u8));
        assert_eq!(
            narrow::<u8>(256, 255, "numa_node"),
            Err(ConvertError::OutOfRange {
                path: "numa_node".into(),
                value: 256,
                max: 255
            })
        );
        // The core's own limit, where it is below the type's.
        assert_eq!(narrow::<u16>(1_000, 1_000, "risk"), Ok(1_000u16));
        assert_eq!(
            narrow::<u16>(1_001, 1_000, "risk"),
            Err(ConvertError::OutOfRange {
                path: "risk".into(),
                value: 1_001,
                max: 1_000
            })
        );
    }

    #[test]
    fn what_the_core_refuses_is_at_the_field_it_named() {
        let fields = [("memory_mib", "memory_mib"), ("MigProfile", "name")];
        let quantity = ModelError::InvalidQuantity {
            field: "memory_mib",
            value: 0,
            reason: "a GPU must have memory",
        };
        assert_eq!(
            model_error(quantity.clone(), "", &fields),
            ConvertError::model("memory_mib", quantity)
        );
        let id = ModelError::InvalidId {
            kind: "MigProfile",
            value: "X".into(),
            reason: "nope",
        };
        assert_eq!(
            model_error(id.clone(), "", &fields),
            ConvertError::model("name", id)
        );
        // A field the table does not have, or no field at all.
        let other = ModelError::InvalidQuantity {
            field: "tp",
            value: 0,
            reason: "nope",
        };
        assert_eq!(
            model_error(other.clone(), "", &fields),
            ConvertError::model("", other)
        );
        let whole = ModelError::Inconsistent { reason: "x".into() };
        assert_eq!(
            model_error(whole.clone(), "parent_id", &fields),
            ConvertError::model("parent_id", whole)
        );
    }

    #[test]
    fn counts_stop_at_the_largest_u32() {
        assert_eq!(count(0), 0);
        assert_eq!(count(20_480), 20_480);
        assert_eq!(count(usize::MAX), u32::MAX);
    }
}
