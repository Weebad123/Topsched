//! The workloads of a run: where they come from, when they arrive, and
//! how they progress once they are placed.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`traces`] | Workloads read from a trace: the native JSON Lines format, and CSV through a mapping of its columns. |
//! | [`arrivals`] | When generated workloads arrive: Poisson, diurnal, bursts, a closed loop of users, a fixed gap; and the arithmetic that draws the gaps without floating point. |
//! | [`jobs`] | How a job progresses: its speed on its placement, its checkpoints, what a failure costs it, and an exact account of the GPU time it held. |

pub mod arrivals;
pub mod jobs;
pub mod traces;

pub use self::arrivals::{exp_gap, ArrivalGenerator, ArrivalPattern, ArrivalTimes};
pub use self::jobs::{
    speed_bp, Held, JobAccounting, JobEffect, JobFinished, JobModelConfig, JobPhase, JobState,
    SpeedModel, Step,
};
pub use self::traces::{
    import, import_file, CsvMapping, ImportOptions, ImportStats, Imported, TraceFormat, TraceRecord,
};
