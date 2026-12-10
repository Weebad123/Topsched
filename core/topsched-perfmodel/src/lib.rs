//! Communication performance model for the topsched scheduler.
//!
//! Given a [`Topology`](topsched_topology::Topology), a job's
//! [`ParallelismShape`](topsched_model::shape::ParallelismShape), its
//! [`CommProfile`](topsched_model::shape::CommProfile) and a placement (the
//! GPU of every rank), this crate estimates how long the job's
//! communication takes per training step. The scheduler uses the estimate
//! to compare candidate placements; it is a ranking tool, not a simulator.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`links`] | [`Tier`], [`PathClass`](links::PathClass) and [`PerfContext`]: how fast two GPUs can talk. |
//! | [`calibration`] | [`PerfParams`], [`TierParams`](calibration::TierParams) and fitting them to measurements. |
//! | [`collectives`] | Alpha–beta cost formulas for each collective. |
//! | [`estimate`] | [`StepEstimate`] and the [`Estimator`](estimate::Estimator) that builds it. |
//!
//! # Conventions
//!
//! * Bandwidths are in megabits per second, times in nanoseconds, sizes
//!   in bytes and ratios in basis points (10 000 = 1).
//! * Arithmetic is integer only and deterministic. Cost formulas saturate
//!   at `u64::MAX` rather than wrapping; a saturated time means "too slow
//!   to matter".
//!
//! # Example
//!
//! ```
//! use topsched_model::ids::GpuId;
//! use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};
//! use topsched_perfmodel::{estimate::estimate, PerfContext, PerfParams};
//! use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};
//!
//! let topology = hgx_superpod::generate(&HgxSuperpodParams::default()).unwrap();
//! let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
//!
//! let shape = ParallelismShape::new(8, 1, 2, 1, 1).unwrap();
//! let comm = CommProfile::new(
//!     [(ParallelDim::Data, CommEntry { collective: Collective::AllReduce, bytes_per_step: 1 << 30 })]
//!         .into(),
//! );
//! let ranks: Vec<GpuId> = (0..16).map(GpuId::new).collect();
//! let step = estimate(&ctx, &shape, &comm, &ranks).unwrap();
//! assert!(step.total_ns > 0);
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use thiserror::Error;
use topsched_model::ids::GpuId;

pub mod calibration;
pub mod collectives;
pub mod estimate;
pub mod links;

pub use topsched_model;
pub use topsched_topology;

pub use crate::calibration::PerfParams;
pub use crate::estimate::StepEstimate;
pub use crate::links::{PerfContext, Tier};

/// Why an estimate, a path query or a calibration failed.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PerfError {
    /// The two GPUs share no NVLink domain and no connected fabric plane,
    /// or one of them is not in the topology.
    #[error("GPU {a} cannot reach GPU {b}")]
    Unreachable {
        /// The first GPU.
        a: GpuId,
        /// The second GPU.
        b: GpuId,
    },

    /// The placement does not have one GPU per rank.
    #[error("the shape has {expected} ranks but the placement lists {got} GPUs")]
    ShapeMismatch {
        /// The shape's world size.
        expected: u32,
        /// The number of GPUs given, saturated at `u32::MAX`.
        got: u32,
    },

    /// The placement lists a GPU more than once.
    #[error("GPU {0} appears more than once in the placement")]
    DuplicateGpu(GpuId),

    /// The placement lists no GPUs.
    #[error("the placement is empty")]
    EmptyGroup,

    /// An intermediate value did not fit its integer type.
    #[error("arithmetic overflow while computing {0}")]
    Overflow(&'static str),

    /// Parameters, samples or a placement were refused; says which and why.
    #[error("invalid parameters: {0}")]
    InvalidParams(String),
}
