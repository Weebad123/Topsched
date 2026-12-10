//! The placement search.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`budget`] | [`Budget`](budget::Budget) and [`Meter`](budget::Meter): how much work a search may do. |
//! | [`descent`] | Not yet implemented. |
//! | [`beam`] | Not yet implemented. |

/// Beam search over candidate scopes. Not yet implemented.
pub mod beam;
pub mod budget;
/// Descent through the topology levels. Not yet implemented.
pub mod descent;
