//! Generators that scale: clusters, the work already on them, the
//! work that arrives, and the faults that strike.
//!
//! These are for scenarios of thousands of workloads on tens of
//! thousands of GPUs, where [proptest](mod@proptest) would be too slow
//! and shrinking means nothing. They draw from a [`Rng`] directly, and
//! every one of them follows from one root [`Seed`].
//!
//! | Module | Generates |
//! | --- | --- |
//! | [`topology`] | Cluster specifications of a family within a size; irregular fabrics with links taken out; the background jobs that occupy a cluster; noise in its health. |
//! | [`workload`] | Streams of workloads from a distribution, the shape and traffic of a gang, and three adversarial sets. |
//! | [`faults`] | Plans of faults over time, at the rates large clusters see, and what each fault does to the health of the cluster. |
//!
//! # One seed, separate streams
//!
//! A [`GenConfig`] holds the root seed of a scenario. Each generator
//! draws from a stream of its own, derived from the root with a label:
//!
//! | Stream | Label | For |
//! | --- | --- | --- |
//! | [`GenConfig::topology_rng`] | `topology` | [`random_spec`], [`irregular`], [`health_noise`] |
//! | [`GenConfig::occupancy_rng`] | `occupancy` | [`occupancy`] |
//! | [`GenConfig::workloads_rng`] | `workloads` | [`generate`] |
//! | [`GenConfig::faults_rng`] | `faults` | [`generate_plan`] |
//!
//! Changing the parameters of one generator — more workloads, a
//! different fault rate — changes what that generator draws and
//! nothing else: the cluster, its occupancy and the other streams
//! stay as they were.
//!
//! ```
//! use topsched_testkit::gen::{
//!     generate_plan, occupancy, random_spec, Family, FaultModel, GenConfig, OccupancyPattern,
//!     ScaleBounds,
//! };
//! use topsched_testkit::topsched_core::model::ids::Timestamp;
//! use topsched_testkit::topsched_core::topology::loader::from_spec;
//! use topsched_testkit::Seed;
//!
//! let config = GenConfig::new(Seed::new(7));
//! let spec = random_spec(
//!     &mut config.topology_rng(),
//!     Family::Hgx,
//!     ScaleBounds::new(64, 512),
//! )
//! .unwrap();
//! let cluster = from_spec(&spec).unwrap();
//! let jobs = occupancy(
//!     &cluster,
//!     &mut config.occupancy_rng(),
//!     5_000,
//!     OccupancyPattern::Uniform,
//!     Timestamp::from_millis(1_000_000),
//! )
//! .unwrap();
//! assert!(!jobs.is_empty());
//! let plan = generate_plan(
//!     &FaultModel::default(),
//!     &cluster,
//!     24 * 60 * 60 * 1_000,
//!     &mut config.faults_rng(),
//! );
//! assert!(plan.events.windows(2).all(|pair| pair[0].0 <= pair[1].0));
//! ```

use serde::{Deserialize, Serialize};

use crate::seed::{Rng, Seed};

pub mod faults;
pub mod topology;
pub mod workload;

pub use self::faults::{
    expand, generate_plan, Arrival, CategoryWeights, FaultCategory, FaultEvent, FaultModel,
    FaultPlan,
};
pub use self::topology::{
    allocation_of, health_noise, irregular, largest_nvlink_domain, main_model, occupancy,
    random_spec, to_explicit, BackgroundJob, Family, OccupancyPattern, ScaleBounds,
};
pub use self::workload::{
    comm_profile_for, fragmentation_trap, generate, quota_storm, shape_for, starvation_trap,
    InferenceDist, SizeDist, WorkloadCtx, WorkloadDist,
};

/// The root seed of a scenario, and the streams its generators draw
/// from. See the [module documentation](self#one-seed-separate-streams).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GenConfig {
    /// The seed everything follows from.
    pub seed: Seed,
}

impl GenConfig {
    /// The configuration of a scenario with root seed `seed`.
    #[must_use]
    pub const fn new(seed: Seed) -> Self {
        Self { seed }
    }

    /// The stream labelled `label`, for a generator of the caller's own.
    #[must_use]
    pub fn rng(&self, label: &str) -> Rng {
        Rng::new(self.seed.derive(label))
    }

    /// The stream of the cluster: its specification, its irregularity
    /// and its health.
    #[must_use]
    pub fn topology_rng(&self) -> Rng {
        self.rng("topology")
    }

    /// The stream of the background jobs that occupy the cluster.
    #[must_use]
    pub fn occupancy_rng(&self) -> Rng {
        self.rng("occupancy")
    }

    /// The stream of the workloads that arrive.
    #[must_use]
    pub fn workloads_rng(&self) -> Rng {
        self.rng("workloads")
    }

    /// The stream of the faults.
    #[must_use]
    pub fn faults_rng(&self) -> Rng {
        self.rng("faults")
    }
}

/// A span of milliseconds from `lo` to `hi`, both included, short ones
/// as likely as long ones: every number of binary digits between the
/// two equally likely. See [`Rng::log_uniform`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogUniform {
    /// The shortest, in milliseconds.
    pub lo: u64,
    /// The longest, in milliseconds. One below `lo` counts as `lo`.
    pub hi: u64,
}

impl LogUniform {
    /// From `lo` to `hi` milliseconds.
    #[must_use]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    /// A span drawn from the range.
    pub fn sample(&self, rng: &mut Rng) -> u64 {
        rng.log_uniform(self.lo, self.hi.max(self.lo))
    }

    /// Whether `value` is within the range.
    #[must_use]
    pub fn contains(&self, value: u64) -> bool {
        (self.lo..=self.hi.max(self.lo)).contains(&value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_generator_has_a_stream_of_its_own() {
        let config = GenConfig::new(Seed::new(42));
        let first = |mut rng: Rng| rng.next_u64();
        let streams = [
            first(config.topology_rng()),
            first(config.occupancy_rng()),
            first(config.workloads_rng()),
            first(config.faults_rng()),
        ];
        let distinct: std::collections::BTreeSet<u64> = streams.iter().copied().collect();
        assert_eq!(distinct.len(), 4);
        // The same as deriving by hand, and the same every time.
        assert_eq!(
            first(config.workloads_rng()),
            Rng::new(Seed::new(42).derive("workloads")).next_u64()
        );
        assert_eq!(first(config.faults_rng()), streams[3]);
        // Another root, other streams.
        assert_ne!(
            first(GenConfig::new(Seed::new(43)).faults_rng()),
            streams[3]
        );
    }

    #[test]
    fn a_log_uniform_span_is_within_its_bounds() {
        let mut rng = Rng::new(Seed::new(1));
        let span = LogUniform::new(60_000, 86_400_000);
        for _ in 0..2_000 {
            assert!(span.contains(span.sample(&mut rng)));
        }
        let backwards = LogUniform::new(10, 5);
        assert_eq!(backwards.sample(&mut rng), 10);
        assert!(backwards.contains(10) && !backwards.contains(5));
    }
}
