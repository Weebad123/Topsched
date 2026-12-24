//! What most uses of the simulator need, in one import.
//!
//! ```
//! use topsched_simulator::prelude::*;
//!
//! let scenario = Scenario::from_yaml_str(
//!     "
//! name: small
//! seed: 7
//! horizon_ms: 600000
//! cluster: { preset: tiny }
//! workloads:
//!   synthetic:
//!     dist: { training_bp: 10000, spares_bp: 0 }
//!     arrivals: { poisson: { mean_gap_ms: 30000 } }
//! ",
//! )?;
//! let result: SimResult = Runner::new(scenario.clone())?.run()?;
//! assert!(result.violations.is_empty());
//! let report = SimReport::from(&result, &scenario);
//! assert!(report.to_markdown().starts_with("# Simulation report: small"));
//! // The same scenario is the same run.
//! Replayer::verify(&ReplayFile::new(&scenario, &result)?)?;
//! # Ok::<(), SimError>(())
//! ```
//!
//! | From | Items |
//! | --- | --- |
//! | [`scenario`](crate::scenario) | [`Scenario`] |
//! | [`runner`](crate::runner) | [`Runner`], [`SimResult`], [`Observer`], [`PerfStats`], [`StopReason`], and for a run a piece at a time [`StepLimit`], [`RunStatus`], [`Reached`] |
//! | [`report`](mod@crate::report) | [`SimReport`] |
//! | [`replay`](crate::replay) | [`Replayer`], [`ReplayFile`], [`Checkpoint`] |
//! | [`compare`](crate::compare) | [`Comparison`], [`ComparisonReport`], [`Variant`] |
//! | The crate | [`SimError`], [`Result`](crate::Result) as `SimResultOf`, [`Seed`] |

pub use crate::compare::{Comparison, ComparisonReport, Variant};
pub use crate::replay::{Checkpoint, ReplayFile, Replayer};
pub use crate::report::SimReport;
pub use crate::runner::{
    Observer, PerfStats, Reached, RunStatus, Runner, SimResult, StepLimit, StopReason,
};
pub use crate::scenario::Scenario;
pub use crate::Result as SimResultOf;
pub use crate::{Seed, SimError};
