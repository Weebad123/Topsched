//! Capacity studies: what-if planning on the simulated cluster.
//!
//! A study asks how far a scenario can be pushed and still meet a
//! service level, an [`Slo`]: how much load ([`max_load`]), how small
//! a cluster ([`min_cluster`]), how many faults
//! ([`failure_headroom`]). It answers by running the scenario — the
//! real scheduler, on the simulated cluster — at the points in
//! question, each with several seeds, and holding the medians across
//! the seeds to the service level.
//!
//! ```no_run
//! use topsched_sim::prelude::*;
//!
//! let catalog = Catalog::builtin();
//! let mut base = catalog.load("nvl72-mixed", &Overrides::default())?;
//! base.horizon_ms = 6 * 60 * 60 * 1_000;
//! let slo = Slo::default()
//!     .wait_p99_ms("high", 5 * 60 * 1_000)
//!     .min_availability_bp(9_900);
//! let study = CapacityStudy::new(base, slo, (1..=5).map(Seed::new).collect())?;
//! // How much of the load, from a quarter of it to four times it?
//! let report: CapacityReport = study.max_load(2_500, 40_000)?;
//! println!("{}", report.to_markdown());
//! # Ok::<(), SimError>(())
//! ```
//!
//! # The service level
//!
//! An [`Slo`] passes at a point if, with the medians across the seeds:
//!
//! | Bound | Holds if |
//! | --- | --- |
//! | `wait_p99_ms`, for each class it names | `wait_censored_p99_ms.<class>` ≤ the bound: the 99th percentile of the class's waits, with the workloads still waiting when a run ends counted as having waited until then. A class of which no workload arrived in any run has no wait, and passes. |
//! | `min_goodput_bp` | `goodput_bp` ≥ the bound. |
//! | `min_availability_bp` | `inference_availability_bp` ≥ the bound. |
//! | violations | The runs found none: [`Slo::MAX_VIOLATIONS`] is 0, and is not for setting. A run that breaks an invariant has no service level to speak of. |
//!
//! The waits are the censored ones on purpose. The plain 99th
//! percentile is over the workloads that started: a cluster so
//! overloaded that most of a class never starts would pass it.
//!
//! # The median across seeds
//!
//! A point is run with every seed of the study, and every metric is
//! summed up over the seeds by nearest rank ([`Spread`]). The verdict
//! is on the medians: of five seeds the third value in order, of four
//! the second. One unlucky seed does not fail a point, and one lucky
//! one does not pass it. Every evaluated point keeps all of it — every
//! run's metrics and every metric's spread — in the report.
//!
//! # The search for the highest load
//!
//! [`max_load`] bisects on the load scale ([`Scenario::scale_load`])
//! between `lo_bp` and `hi_bp`:
//!
//! 1. `lo_bp` is evaluated. If it fails, the answer is
//!    [`InfeasibleAtLow`](Outcome::InfeasibleAtLow): the service level
//!    is not met even there, and nothing else is run.
//! 2. `hi_bp` is evaluated. If it passes, the answer is
//!    [`SatisfiedAtHigh`](Outcome::SatisfiedAtHigh): the threshold, if
//!    there is one, is above the range. No threshold is made up.
//! 3. Otherwise the midpoint of the highest load known to pass and
//!    the lowest known to fail is evaluated, and takes the place of
//!    the one it agrees with, until the two are within
//!    `resolution_bp` of each other or `max_iters` midpoints have
//!    been evaluated. The answer is
//!    [`Bracketed`](Outcome::Bracketed): the highest passing load and
//!    the lowest failing load, both of them evaluated, never
//!    interpolated.
//!
//! At most `2 + max_iters + probes` points are evaluated:
//! [`Search::max_evaluations`].
//!
//! # Monotonicity
//!
//! Bisection assumes that more load never helps: that above a load
//! that fails every load fails. A scheduler does not promise that —
//! at a higher rate another gang may arrive in time to take a place
//! that stood empty. Every evaluation is recorded, and if any
//! evaluated load passes while a lower one fails, the report says
//! [`non_monotone`](CapacityReport::non_monotone) and lists the
//! points: the threshold it gives is then one of several, and
//! uncertain.
//!
//! Bisection alone never looks above a load it has seen fail or below
//! one it has seen pass, so by itself it cannot see such a pair. The
//! search therefore *probes*: once the bracket is found, it evaluates
//! [`probes`](Search::probes) further points, by default two — one
//! midway between `lo_bp` and the highest passing load, one midway
//! between the lowest failing load and `hi_bp`. A probe that fails
//! below, or passes above, is such a pair. Two probes are evidence,
//! not proof; more can be asked for.
//!
//! [`failure_headroom`] evaluates every multiplier it is given, and is
//! checked the same way: more faults should never help. [`min_cluster`]
//! stops at the first preset that passes, as it is asked to, and so
//! has nothing above it to check.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use topsched_runtime::testing::ClusterPreset;
use topsched_simulator::scenario::{ClusterSource, Scenario};
use topsched_simulator::{Result, SimError};
use topsched_testkit::invariants::canonical_json;
use topsched_testkit::Seed;

use crate::catalog::Overrides;
use crate::suites::{shown, Spread};
use crate::sweep::{measure, Measured};

/// How close the highest passing and the lowest failing load are
/// brought, in basis points of load, unless a study says otherwise.
pub const DEFAULT_RESOLUTION_BP: u32 = 250;

/// How many midpoints a search evaluates at the most, unless a study
/// says otherwise.
pub const DEFAULT_MAX_ITERS: u32 = 12;

/// How many points a search probes for monotonicity, unless a study
/// says otherwise.
pub const DEFAULT_PROBES: u32 = 2;

/// A service level: what a scenario must come to for a point to pass.
/// See [the table](self#the-service-level).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Slo {
    /// The longest the 99th percentile of the waits of a priority
    /// class may be, in milliseconds, by class. A class that is not
    /// named is held to nothing.
    pub wait_p99_ms: BTreeMap<String, u64>,
    /// The least goodput, in basis points; `None` for no bound.
    pub min_goodput_bp: Option<u32>,
    /// The least availability of the inference services, in basis
    /// points; `None` for no bound.
    pub min_availability_bp: Option<u32>,
}

impl Slo {
    /// The most violations of invariants the runs of a point may
    /// find: none. Fixed.
    pub const MAX_VIOLATIONS: u64 = 0;

    /// The level, with the waits of `class` bounded by `limit_ms`.
    #[must_use]
    pub fn wait_p99_ms(mut self, class: impl Into<String>, limit_ms: u64) -> Self {
        self.wait_p99_ms.insert(class.into(), limit_ms);
        self
    }

    /// The level, with goodput of at least `bp`.
    #[must_use]
    pub fn min_goodput_bp(mut self, bp: u32) -> Self {
        self.min_goodput_bp = Some(bp);
        self
    }

    /// The level, with inference availability of at least `bp`.
    #[must_use]
    pub fn min_availability_bp(mut self, bp: u32) -> Self {
        self.min_availability_bp = Some(bp);
        self
    }

    /// The metrics the level looks at, each with its bound and whether
    /// the bound is the most (`true`) or the least it may be.
    #[must_use]
    pub fn bounds(&self) -> Vec<(String, i64, bool)> {
        let to_i64 = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
        let mut bounds: Vec<(String, i64, bool)> = self
            .wait_p99_ms
            .iter()
            .map(|(class, limit)| {
                (
                    format!("wait_censored_p99_ms.{class}"),
                    to_i64(*limit),
                    true,
                )
            })
            .collect();
        if let Some(bp) = self.min_goodput_bp {
            bounds.push(("goodput_bp".into(), i64::from(bp), false));
        }
        if let Some(bp) = self.min_availability_bp {
            bounds.push(("inference_availability_bp".into(), i64::from(bp), false));
        }
        bounds
    }

    /// Holds what was `measured` to the level.
    #[must_use]
    pub fn judge(&self, measured: Measured) -> SloVerdict {
        let mut failing = Vec::new();
        for (metric, bound, at_most) in self.bounds() {
            let median = measured.median(&metric);
            let holds = match median {
                Some(median) if at_most => median <= bound,
                Some(median) => median >= bound,
                // Nothing of the kind happened: nothing to hold.
                None => true,
            };
            if !holds {
                failing.push(SloFailure {
                    metric,
                    bound,
                    at_most,
                    median,
                });
            }
        }
        if measured.violations > Self::MAX_VIOLATIONS {
            failing.push(SloFailure {
                metric: "violations".into(),
                bound: i64::try_from(Self::MAX_VIOLATIONS).unwrap_or(0),
                at_most: true,
                median: Some(i64::try_from(measured.violations).unwrap_or(i64::MAX)),
            });
        }
        SloVerdict {
            passed: failing.is_empty(),
            medians: measured
                .metrics
                .iter()
                .map(|(name, spread)| (name.clone(), spread.median))
                .collect(),
            failing,
            measured,
        }
    }
}

/// A bound of a service level that did not hold.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SloFailure {
    /// The metric; `violations` for the violations of invariants.
    pub metric: String,
    /// The bound.
    pub bound: i64,
    /// Whether the bound is the most the metric may be, or the least.
    pub at_most: bool,
    /// What the metric was: its median across the seeds; for
    /// `violations`, their number over all seeds.
    pub median: Option<i64>,
}

/// What holding a point to a service level came to.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SloVerdict {
    /// Whether every bound held.
    pub passed: bool,
    /// The median of every metric across the seeds.
    pub medians: BTreeMap<String, i64>,
    /// The bounds that did not hold.
    pub failing: Vec<SloFailure>,
    /// Everything that was measured: every run's metrics, and every
    /// metric's spread across the seeds.
    pub measured: Measured,
}

/// Runs `scenario` with each of `seeds`, on as many threads as the
/// machine has, and holds the medians across the seeds to `slo`.
///
/// # Errors
///
/// [`SimError::Scenario`] at `seeds` if there is none; otherwise as
/// the [runs](crate::suites::run_scenarios) have it.
pub fn evaluate(scenario: &Scenario, seeds: &[Seed], slo: &Slo) -> Result<SloVerdict> {
    evaluate_on(scenario, seeds, slo, machine_threads())
}

/// As [`evaluate`], on `threads` threads.
///
/// # Errors
///
/// As [`evaluate`].
pub fn evaluate_on(
    scenario: &Scenario,
    seeds: &[Seed],
    slo: &Slo,
    threads: usize,
) -> Result<SloVerdict> {
    if seeds.is_empty() {
        return Err(SimError::scenario("seeds", "there is no seed to run with"));
    }
    let measured = measure(std::slice::from_ref(scenario), seeds, threads)?
        .pop()
        .unwrap_or_default();
    Ok(slo.judge(measured))
}

fn machine_threads() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// Where and how finely [`max_load_with`] searches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Search {
    /// The lowest load, in basis points of the base's. Above zero.
    pub lo_bp: u32,
    /// The highest load. Above `lo_bp`.
    pub hi_bp: u32,
    /// How close the highest passing and the lowest failing load are
    /// brought. Above zero.
    pub resolution_bp: u32,
    /// How many midpoints are evaluated at the most.
    pub max_iters: u32,
    /// How many further points are evaluated to check that more load
    /// never helps.
    pub probes: u32,
}

impl Search {
    /// A search between `lo_bp` and `hi_bp`, to
    /// [`DEFAULT_RESOLUTION_BP`], with at most [`DEFAULT_MAX_ITERS`]
    /// midpoints and [`DEFAULT_PROBES`] probes.
    #[must_use]
    pub fn new(lo_bp: u32, hi_bp: u32) -> Self {
        Self {
            lo_bp,
            hi_bp,
            resolution_bp: DEFAULT_RESOLUTION_BP,
            max_iters: DEFAULT_MAX_ITERS,
            probes: DEFAULT_PROBES,
        }
    }

    /// The most points the search evaluates: the two ends, the
    /// midpoints and the probes.
    #[must_use]
    pub fn max_evaluations(&self) -> u32 {
        2u32.saturating_add(self.max_iters)
            .saturating_add(self.probes)
    }

    fn check(&self) -> Result<()> {
        if self.lo_bp == 0 {
            return Err(SimError::scenario("lo_bp", "must be above zero"));
        }
        if self.hi_bp <= self.lo_bp {
            return Err(SimError::scenario(
                "hi_bp",
                format!("{} is not above lo_bp, {}", self.hi_bp, self.lo_bp),
            ));
        }
        if self.resolution_bp == 0 {
            return Err(SimError::scenario("resolution_bp", "must be above zero"));
        }
        Ok(())
    }
}

/// What a study found.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The threshold lies between two evaluated points: the highest
    /// that passes and the lowest that fails.
    Bracketed {
        /// The highest value that was evaluated and passed.
        highest_passing: u64,
        /// The lowest value that was evaluated and failed.
        lowest_failing: u64,
        /// Whether the two are within the resolution asked for: not,
        /// if the midpoints ran out first.
        resolved: bool,
    },
    /// The lowest point of the range fails: the service level is not
    /// met anywhere the study looked.
    InfeasibleAtLow {
        /// The lowest point.
        lo: u64,
    },
    /// The highest point of the range passes: the threshold, if there
    /// is one, is above it.
    SatisfiedAtHigh {
        /// The highest point.
        hi: u64,
    },
    /// The first of a list that passes: the smallest cluster.
    FirstPassing {
        /// Its value: a cluster's GPUs.
        value: u64,
        /// What it is called.
        label: String,
    },
    /// The largest of a list that passes: the most faults.
    LargestPassing {
        /// Its value.
        value: u64,
    },
    /// Nothing of the list passes.
    NonePasses,
}

/// Which study a report is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyKind {
    /// [`max_load`]: points are loads, in basis points of the base's.
    MaxLoad,
    /// [`min_cluster`]: points are clusters, by their GPUs.
    MinCluster,
    /// [`failure_headroom`]: points are fault multipliers, in basis
    /// points.
    FailureHeadroom,
}

impl StudyKind {
    /// What the study's points are, in a few words.
    #[must_use]
    pub const fn point(self) -> &'static str {
        match self {
            Self::MaxLoad => "load scale (bp)",
            Self::MinCluster => "cluster",
            Self::FailureHeadroom => "fault multiplier (bp)",
        }
    }

    const fn title(self) -> &'static str {
        match self {
            Self::MaxLoad => "the highest load",
            Self::MinCluster => "the smallest cluster",
            Self::FailureHeadroom => "the headroom for faults",
        }
    }
}

/// A point a study evaluated.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Evaluation {
    /// The point: a load or a multiplier in basis points, a cluster's
    /// GPUs.
    pub value: u64,
    /// What the point is called: the number, or the cluster's name.
    pub label: String,
    /// What it came to.
    pub verdict: SloVerdict,
}

/// Two evaluated points that contradict the assumption that more
/// never helps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct NonMonotone {
    /// A point that fails.
    pub fails_at: u64,
    /// A higher point that passes.
    pub passes_at: u64,
}

/// The pairs of `evaluations` in which a higher point passes while a
/// lower one fails, by the failing point and then the passing.
#[must_use]
pub fn non_monotone_pairs(evaluations: &[Evaluation]) -> Vec<NonMonotone> {
    let mut pairs: Vec<NonMonotone> = evaluations
        .iter()
        .filter(|low| !low.verdict.passed)
        .flat_map(|low| {
            evaluations
                .iter()
                .filter(move |high| high.verdict.passed && high.value > low.value)
                .map(move |high| NonMonotone {
                    fails_at: low.value,
                    passes_at: high.value,
                })
        })
        .collect();
    pairs.sort_unstable_by_key(|pair| (pair.fails_at, pair.passes_at));
    pairs.dedup();
    pairs
}

/// What [`max_load_with`] found: the outcome, and every point it
/// evaluated, in the order it did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadSearch {
    /// What was found.
    pub outcome: Outcome,
    /// Every evaluation, in order: the two ends, the midpoints, the
    /// probes.
    pub evaluations: Vec<Evaluation>,
}

/// The search of [`max_load`], with `evaluator` in place of the
/// simulations: it is asked for the verdict at a load, in basis
/// points, and never twice for the same. See
/// [the search](self#the-search-for-the-highest-load).
///
/// # Errors
///
/// [`SimError::Scenario`] at the field of `search` that is off: a
/// `lo_bp` of 0, a `hi_bp` not above it, a `resolution_bp` of 0; and
/// whatever `evaluator` fails with.
pub fn max_load_with(
    search: &Search,
    mut evaluator: impl FnMut(u32) -> Result<SloVerdict>,
) -> Result<LoadSearch> {
    search.check()?;
    let mut evaluations: Vec<Evaluation> = Vec::new();
    let mut ask = |load: u32, evaluations: &mut Vec<Evaluation>| -> Result<bool> {
        let verdict = evaluator(load)?;
        let passed = verdict.passed;
        evaluations.push(Evaluation {
            value: u64::from(load),
            label: load.to_string(),
            verdict,
        });
        Ok(passed)
    };

    if !ask(search.lo_bp, &mut evaluations)? {
        return Ok(LoadSearch {
            outcome: Outcome::InfeasibleAtLow {
                lo: u64::from(search.lo_bp),
            },
            evaluations,
        });
    }
    if ask(search.hi_bp, &mut evaluations)? {
        return Ok(LoadSearch {
            outcome: Outcome::SatisfiedAtHigh {
                hi: u64::from(search.hi_bp),
            },
            evaluations,
        });
    }
    let (mut passing, mut failing) = (search.lo_bp, search.hi_bp);
    let mut midpoints = 0;
    while failing - passing > search.resolution_bp && midpoints < search.max_iters {
        let middle = passing + (failing - passing) / 2;
        if ask(middle, &mut evaluations)? {
            passing = middle;
        } else {
            failing = middle;
        }
        midpoints += 1;
    }

    // The probes: below the bracket first, then above, each evenly
    // spaced between the end of the range and the bracket.
    let below = search.probes.div_ceil(2);
    let above = search.probes / 2;
    let spaced = |from: u32, to: u32, count: u32| -> Vec<u32> {
        (1..=count)
            .map(|place| {
                let step = u64::from(to - from) * u64::from(place) / u64::from(count + 1);
                from + u32::try_from(step).unwrap_or(0)
            })
            .collect()
    };
    let mut probes = spaced(search.lo_bp, passing, below);
    probes.extend(spaced(failing, search.hi_bp, above));
    for load in probes {
        let seen = evaluations.iter().any(|e| e.value == u64::from(load));
        if !seen {
            ask(load, &mut evaluations)?;
        }
    }
    Ok(LoadSearch {
        outcome: Outcome::Bracketed {
            highest_passing: u64::from(passing),
            lowest_failing: u64::from(failing),
            resolved: failing - passing <= search.resolution_bp,
        },
        evaluations,
    })
}

/// What a capacity study came to. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapacityReport {
    /// Which study.
    pub study: StudyKind,
    /// The base scenario's name.
    pub scenario: String,
    /// The seeds every point was run with.
    pub seeds: Vec<Seed>,
    /// The service level.
    pub slo: Slo,
    /// The search, for [`max_load`].
    pub search: Option<Search>,
    /// What was found.
    pub outcome: Outcome,
    /// Every point that was evaluated, in the order it was, with
    /// everything that was measured at it.
    pub evaluations: Vec<Evaluation>,
    /// Whether a higher point passes while a lower one fails: the
    /// assumption the answer rests on does not hold, and the
    /// threshold is uncertain. Never set for [`min_cluster`], which
    /// has nothing to check it by.
    pub non_monotone: bool,
    /// The pairs of points that show it.
    pub non_monotone_points: Vec<NonMonotone>,
    /// How long it took, in milliseconds of wall time. Not
    /// deterministic.
    pub wall_ms: u64,
    /// On how many threads. No part of the result.
    pub threads: usize,
}

impl CapacityReport {
    /// The evaluation of the point `value`, if it was evaluated.
    #[must_use]
    pub fn evaluation(&self, value: u64) -> Option<&Evaluation> {
        self.evaluations.iter().find(|e| e.value == value)
    }

    fn deterministic(&self) -> Value {
        json!({
            "study": self.study,
            "scenario": self.scenario,
            "seeds": self.seeds,
            "rule": "a point passes if the medians across the seeds meet the service level and \
                     no run breaks an invariant",
            "slo": self.slo,
            "max_violations": Slo::MAX_VIOLATIONS,
            "search": self.search,
            "outcome": self.outcome,
            "non_monotone": self.non_monotone,
            "non_monotone_points": self.non_monotone_points,
            "evaluations": self.evaluations,
        })
    }

    /// What follows from the study alone, as canonical JSON: the
    /// outcome and every evaluation with all its metrics. The same,
    /// byte for byte, on any number of threads.
    #[must_use]
    pub fn deterministic_json(&self) -> String {
        canonical_json(&self.deterministic())
    }

    /// The report as canonical JSON, on one line: `deterministic`, and
    /// `perf`, the time the study took.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut text = canonical_json(&json!({
            "deterministic": self.deterministic(),
            "perf": { "wall_ms": self.wall_ms, "threads": self.threads },
        }));
        text.push('\n');
        text
    }

    /// The outcome in a sentence.
    #[must_use]
    pub fn answer(&self) -> String {
        let point = self.study.point();
        match &self.outcome {
            Outcome::Bracketed {
                highest_passing,
                lowest_failing,
                resolved,
            } => {
                let short = if *resolved {
                    String::new()
                } else {
                    " The midpoints ran out before the two were within the resolution asked \
                     for."
                        .to_owned()
                };
                format!(
                    "The service level is met at {highest_passing} and not at {lowest_failing} \
                     ({point}): both were run, and the threshold lies between them.{short}"
                )
            }
            Outcome::InfeasibleAtLow { lo } => format!(
                "Infeasible: the service level is not met even at the lowest point, {lo} \
                 ({point}). Nothing above it was run, and no threshold is given."
            ),
            Outcome::SatisfiedAtHigh { hi } => format!(
                "The service level is met at the highest point, {hi} ({point}): the \
                 threshold, if there is one, is above the range. None is given."
            ),
            Outcome::FirstPassing { label, value } => format!(
                "The smallest of the clusters that meets the service level is {label}, of \
                 {value} GPUs."
            ),
            Outcome::LargestPassing { value } => format!(
                "The service level is met with up to {value} basis points of the fault rate, \
                 of the multipliers that were run."
            ),
            Outcome::NonePasses => "Nothing that was run meets the service level.".to_owned(),
        }
    }

    /// The report as Markdown: the question, the seeds and the rule of
    /// the median across them, the service level, the answer, whether
    /// the answer can be relied on, and a table of every point that
    /// was evaluated, in the order it was.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# Capacity study: {} of {}\n",
            self.study.title(),
            self.scenario
        );
        let _ = writeln!(out, "**{}**\n", self.answer());
        if self.non_monotone {
            let pairs: Vec<String> = self
                .non_monotone_points
                .iter()
                .map(|pair| format!("{} fails and {} passes", pair.fails_at, pair.passes_at))
                .collect();
            let _ = writeln!(
                out,
                "**Not monotone: the threshold is uncertain.** The answer assumes that more \
                 never helps, and the points that were run say otherwise: {}.\n",
                pairs.join("; ")
            );
        }
        let seeds: Vec<String> = self.seeds.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            out,
            "Seeds: {}. Every point was run with each of these {} seeds, and passes if the \
             medians across the seeds — by nearest rank: a value one of the runs had — meet \
             the service level and no run breaks an invariant.\n",
            seeds.join(", "),
            self.seeds.len()
        );
        let _ = writeln!(out, "Service level:\n");
        for (metric, bound, at_most) in self.slo.bounds() {
            let _ = writeln!(
                out,
                "- `{metric}` {} {}",
                if at_most { "at most" } else { "at least" },
                shown(&metric, bound)
            );
        }
        let _ = writeln!(
            out,
            "- violations of invariants: {} (fixed)\n",
            Slo::MAX_VIOLATIONS
        );
        if let Some(search) = &self.search {
            let _ = writeln!(
                out,
                "Search: from {} to {} bp of the load, to within {} bp, at most {} midpoints \
                 and {} probes: at most {} points.\n",
                search.lo_bp,
                search.hi_bp,
                search.resolution_bp,
                search.max_iters,
                search.probes,
                search.max_evaluations()
            );
        }
        let bounds = self.slo.bounds();
        let _ = write!(out, "| # | {} | Verdict |", self.study.point());
        for (metric, _, _) in &bounds {
            let _ = write!(out, " `{metric}` |");
        }
        let _ = write!(
            out,
            " Utilisation | Violations | Failing |\n| ---: | ---: | --- |"
        );
        for _ in &bounds {
            let _ = write!(out, " ---: |");
        }
        let _ = writeln!(out, " ---: | ---: | --- |");
        for (place, evaluation) in self.evaluations.iter().enumerate() {
            let verdict = &evaluation.verdict;
            let _ = write!(
                out,
                "| {} | {} | {} |",
                place + 1,
                evaluation.label,
                if verdict.passed {
                    "✅ passes"
                } else {
                    "❌ fails"
                }
            );
            let median = |metric: &str| {
                verdict
                    .medians
                    .get(metric)
                    .map_or_else(|| "–".to_owned(), |value| shown(metric, *value))
            };
            for (metric, _, _) in &bounds {
                let _ = write!(out, " {} |", median(metric));
            }
            let failing: Vec<&str> = verdict.failing.iter().map(|f| f.metric.as_str()).collect();
            let _ = writeln!(
                out,
                " {} | {} | {} |",
                median("utilisation_bp"),
                verdict.measured.violations,
                failing.join(", ")
            );
        }
        let _ = writeln!(
            out,
            "\nTook {} s on {} thread(s): no part of the result.",
            topsched_simulator::report::fixed(self.wall_ms, 3),
            self.threads
        );
        out
    }
}

/// A scenario, a service level and the seeds to hold the one to the
/// other with. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq)]
pub struct CapacityStudy {
    base: Scenario,
    slo: Slo,
    seeds: Vec<Seed>,
    threads: usize,
    resolution_bp: u32,
    max_iters: u32,
    probes: u32,
}

impl CapacityStudy {
    /// A study of `base` against `slo`, every point run with each of
    /// `seeds`, on as many threads as the machine has.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at `seeds` if there is none or one comes
    /// twice, and with the field at fault if `base` does not
    /// [validate](Scenario::validate).
    pub fn new(base: Scenario, slo: Slo, seeds: Vec<Seed>) -> Result<Self> {
        if seeds.is_empty() {
            return Err(SimError::scenario("seeds", "there is no seed to run with"));
        }
        let distinct: BTreeSet<u64> = seeds.iter().map(|seed| seed.get()).collect();
        if distinct.len() != seeds.len() {
            return Err(SimError::scenario("seeds", "a seed comes twice"));
        }
        base.validate()?;
        Ok(Self {
            base,
            slo,
            seeds,
            threads: machine_threads(),
            resolution_bp: DEFAULT_RESOLUTION_BP,
            max_iters: DEFAULT_MAX_ITERS,
            probes: DEFAULT_PROBES,
        })
    }

    /// The study, on `threads` threads; 0 is taken as 1. The reports
    /// are the same.
    #[must_use]
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// The study, with [`max_load`](Self::max_load) searching to within
    /// `resolution_bp`.
    #[must_use]
    pub fn resolution_bp(mut self, resolution_bp: u32) -> Self {
        self.resolution_bp = resolution_bp;
        self
    }

    /// The study, with at most `max_iters` midpoints.
    #[must_use]
    pub fn max_iters(mut self, max_iters: u32) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// The study, with `probes` points probed for monotonicity.
    #[must_use]
    pub fn probes(mut self, probes: u32) -> Self {
        self.probes = probes;
        self
    }

    /// The base scenario at `load_bp` basis points of its load.
    ///
    /// # Errors
    ///
    /// As [`Scenario::scale_load`], and if the result does not
    /// validate.
    pub fn at_load(&self, load_bp: u32) -> Result<Scenario> {
        let mut scenario = self.base.clone();
        scenario.scale_load(load_bp)?;
        scenario.validate()?;
        Ok(scenario)
    }

    /// Runs `scenario` with the study's seeds and holds it to the
    /// study's service level.
    ///
    /// # Errors
    ///
    /// As [`evaluate`].
    pub fn evaluate(&self, scenario: &Scenario) -> Result<SloVerdict> {
        evaluate_on(scenario, &self.seeds, &self.slo, self.threads)
    }

    fn report(
        &self,
        study: StudyKind,
        search: Option<Search>,
        outcome: Outcome,
        evaluations: Vec<Evaluation>,
        begun: Instant,
    ) -> CapacityReport {
        let pairs = match study {
            StudyKind::MinCluster => Vec::new(),
            StudyKind::MaxLoad | StudyKind::FailureHeadroom => non_monotone_pairs(&evaluations),
        };
        CapacityReport {
            study,
            scenario: self.base.name.clone(),
            seeds: self.seeds.clone(),
            slo: self.slo.clone(),
            search,
            outcome,
            evaluations,
            non_monotone: !pairs.is_empty(),
            non_monotone_points: pairs,
            wall_ms: u64::try_from(begun.elapsed().as_millis()).unwrap_or(u64::MAX),
            threads: self.threads.clamp(1, self.seeds.len()),
        }
    }

    /// The highest load, between `lo_bp` and `hi_bp` basis points of
    /// the base's, at which the service level is met: see
    /// [the search](self#the-search-for-the-highest-load).
    ///
    /// # Errors
    ///
    /// As [`max_load_with`], [`at_load`](Self::at_load) and
    /// [`evaluate`](Self::evaluate).
    pub fn max_load(&self, lo_bp: u32, hi_bp: u32) -> Result<CapacityReport> {
        let begun = Instant::now();
        let search = Search {
            lo_bp,
            hi_bp,
            resolution_bp: self.resolution_bp,
            max_iters: self.max_iters,
            probes: self.probes,
        };
        let found = max_load_with(&search, |load| self.evaluate(&self.at_load(load)?))?;
        Ok(self.report(
            StudyKind::MaxLoad,
            Some(search),
            found.outcome,
            found.evaluations,
            begun,
        ))
    }

    /// The smallest of `presets` on which the service level is met:
    /// walks up the list, which is in the order of the clusters'
    /// sizes, and stops at the first that passes. The report has the
    /// evidence of every preset tried.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at `presets` if there is none or they are
    /// not in the order of their GPUs, smallest first, each larger than
    /// the last; as [`evaluate`](Self::evaluate), and if the base does
    /// not validate on a preset.
    pub fn min_cluster(&self, presets: Vec<ClusterPreset>) -> Result<CapacityReport> {
        let begun = Instant::now();
        if presets.is_empty() {
            return Err(SimError::scenario("presets", "there is no cluster to try"));
        }
        if presets
            .windows(2)
            .any(|pair| pair[0].gpu_count() >= pair[1].gpu_count())
        {
            return Err(SimError::scenario(
                "presets",
                "the clusters are not in the order of their sizes, each larger than the last",
            ));
        }
        let mut evaluations = Vec::new();
        let mut outcome = Outcome::NonePasses;
        for preset in presets {
            let mut scenario = self.base.clone();
            scenario.cluster = ClusterSource::Preset(preset);
            scenario.validate()?;
            let verdict = self.evaluate(&scenario)?;
            let passed = verdict.passed;
            let value = u64::from(preset.gpu_count());
            let label = match serde_json::to_value(preset) {
                Ok(Value::String(name)) => name,
                _ => format!("{preset:?}"),
            };
            evaluations.push(Evaluation {
                value,
                label: label.clone(),
                verdict,
            });
            if passed {
                outcome = Outcome::FirstPassing { value, label };
                break;
            }
        }
        Ok(self.report(StudyKind::MinCluster, None, outcome, evaluations, begun))
    }

    /// The largest of `multipliers`, in basis points of the base's
    /// fault rate, at which the service level is still met. Every
    /// multiplier is evaluated, lowest first, so that the report can
    /// say whether more faults ever helped.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at `multipliers` if there is none; as
    /// [`Overrides::apply`] for a base whose faults are not drawn from
    /// a model; and as [`evaluate`](Self::evaluate).
    pub fn failure_headroom(&self, multipliers: Vec<u32>) -> Result<CapacityReport> {
        let begun = Instant::now();
        let multipliers: BTreeSet<u32> = multipliers.into_iter().collect();
        if multipliers.is_empty() {
            return Err(SimError::scenario(
                "multipliers",
                "there is no multiplier to try",
            ));
        }
        let mut evaluations = Vec::new();
        for multiplier in multipliers {
            let mut scenario = self.base.clone();
            Overrides {
                fault_multiplier_bp: Some(multiplier),
                ..Overrides::default()
            }
            .apply(&mut scenario)?;
            evaluations.push(Evaluation {
                value: u64::from(multiplier),
                label: multiplier.to_string(),
                verdict: self.evaluate(&scenario)?,
            });
        }
        let outcome = evaluations
            .iter()
            .filter(|evaluation| evaluation.verdict.passed)
            .map(|evaluation| evaluation.value)
            .max()
            .map_or(Outcome::NonePasses, |value| Outcome::LargestPassing {
                value,
            });
        Ok(self.report(
            StudyKind::FailureHeadroom,
            None,
            outcome,
            evaluations,
            begun,
        ))
    }
}

/// The highest load at which `base` meets `slo`, between `lo_bp` and
/// `hi_bp` basis points of its own, to within `resolution_bp` — by
/// default [`DEFAULT_RESOLUTION_BP`] — with at most `max_iters`
/// midpoints — by default [`DEFAULT_MAX_ITERS`]: a [`CapacityStudy`]
/// with those, [`DEFAULT_PROBES`] probes and the machine's threads.
///
/// # Errors
///
/// As [`CapacityStudy::new`] and [`CapacityStudy::max_load`].
pub fn max_load(
    base: &Scenario,
    slo: &Slo,
    seeds: &[Seed],
    lo_bp: u32,
    hi_bp: u32,
    resolution_bp: Option<u32>,
    max_iters: Option<u32>,
) -> Result<CapacityReport> {
    CapacityStudy::new(base.clone(), slo.clone(), seeds.to_vec())?
        .resolution_bp(resolution_bp.unwrap_or(DEFAULT_RESOLUTION_BP))
        .max_iters(max_iters.unwrap_or(DEFAULT_MAX_ITERS))
        .max_load(lo_bp, hi_bp)
}

/// The smallest of `presets`, which are in the order of their sizes,
/// on which `base` meets `slo`: [`CapacityStudy::min_cluster`].
///
/// # Errors
///
/// As [`CapacityStudy::new`] and [`CapacityStudy::min_cluster`].
pub fn min_cluster(
    base: &Scenario,
    slo: &Slo,
    seeds: &[Seed],
    presets: Vec<ClusterPreset>,
) -> Result<CapacityReport> {
    CapacityStudy::new(base.clone(), slo.clone(), seeds.to_vec())?.min_cluster(presets)
}

/// The largest of `multipliers` of its fault rate at which `base`
/// still meets `slo`: [`CapacityStudy::failure_headroom`].
///
/// # Errors
///
/// As [`CapacityStudy::new`] and [`CapacityStudy::failure_headroom`].
pub fn failure_headroom(
    base: &Scenario,
    slo: &Slo,
    seeds: &[Seed],
    multipliers: Vec<u32>,
) -> Result<CapacityReport> {
    CapacityStudy::new(base.clone(), slo.clone(), seeds.to_vec())?.failure_headroom(multipliers)
}

/// The [`Spread`] of a metric at a point, for whoever reads a report's
/// evaluations: `None` if no run of the point had it.
#[must_use]
pub fn spread_at<'a>(evaluation: &'a Evaluation, metric: &str) -> Option<&'a Spread> {
    evaluation.verdict.measured.metrics.get(metric)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verdict(passed: bool) -> SloVerdict {
        SloVerdict {
            passed,
            ..SloVerdict::default()
        }
    }

    #[test]
    fn a_search_evaluates_the_ends_then_midpoints_then_probes() {
        // Passes up to 6 000.
        let search = Search {
            resolution_bp: 500,
            ..Search::new(1_000, 9_000)
        };
        let mut asked = Vec::new();
        let found = max_load_with(&search, |load| {
            asked.push(load);
            Ok(verdict(load <= 6_000))
        })
        .unwrap();
        // 1 000 passes, 9 000 fails; 5 000 passes, 7 000 fails, 6 000
        // passes, 6 500 fails: within 500. Then a probe midway between
        // 1 000 and 6 000, and one midway between 6 500 and 9 000.
        assert_eq!(
            asked,
            [1_000, 9_000, 5_000, 7_000, 6_000, 6_500, 3_500, 7_750]
        );
        assert_eq!(
            found.outcome,
            Outcome::Bracketed {
                highest_passing: 6_000,
                lowest_failing: 6_500,
                resolved: true
            }
        );
        assert!(non_monotone_pairs(&found.evaluations).is_empty());
        assert!(asked.len() as u32 <= search.max_evaluations());
    }

    #[test]
    fn the_ends_are_never_made_into_a_threshold() {
        let search = Search::new(1_000, 9_000);
        let mut asked = 0;
        let low = max_load_with(&search, |_| {
            asked += 1;
            Ok(verdict(false))
        })
        .unwrap();
        assert_eq!(low.outcome, Outcome::InfeasibleAtLow { lo: 1_000 });
        assert_eq!((asked, low.evaluations.len()), (1, 1));
        let high = max_load_with(&search, |_| Ok(verdict(true))).unwrap();
        assert_eq!(high.outcome, Outcome::SatisfiedAtHigh { hi: 9_000 });
        assert_eq!(high.evaluations.len(), 2);
        for (search, field) in [
            (Search::new(0, 10), "lo_bp"),
            (Search::new(10, 10), "hi_bp"),
            (
                Search {
                    resolution_bp: 0,
                    ..Search::new(1, 2)
                },
                "resolution_bp",
            ),
        ] {
            let error = max_load_with(&search, |_| Ok(verdict(true))).unwrap_err();
            assert_eq!(error.path(), Some(field));
        }
    }

    #[test]
    fn a_level_is_held_on_the_medians() {
        use crate::sweep::SeedRun;
        let run = |seed: u64, wait: i64, goodput: i64, violations: u64| SeedRun {
            seed: Seed::new(seed),
            scenario_fingerprint: crate::suites::Fingerprint(0),
            policy_fingerprint: crate::suites::Fingerprint(0),
            event_count: 0,
            end_ms: 0,
            metrics: BTreeMap::from([
                ("wait_censored_p99_ms.high".to_owned(), wait),
                ("goodput_bp".to_owned(), goodput),
            ]),
            violations,
        };
        let slo = Slo::default()
            .wait_p99_ms("high", 1_000)
            .wait_p99_ms("low", 5)
            .min_goodput_bp(9_000);
        // One bad seed of three does not fail the point; a class that
        // never arrived holds nothing.
        let fine = slo.judge(Measured::of(vec![
            run(1, 900, 9_500, 0),
            run(2, 50_000, 100, 0),
            run(3, 1_000, 9_000, 0),
        ]));
        assert!(fine.passed, "{:?}", fine.failing);
        assert_eq!(fine.medians["wait_censored_p99_ms.high"], 1_000);
        // One unit past either bound fails, and says which.
        let late = slo.judge(Measured::of(vec![run(1, 1_001, 9_000, 0)]));
        assert_eq!(late.failing.len(), 1);
        assert_eq!(late.failing[0].metric, "wait_censored_p99_ms.high");
        assert_eq!(
            (late.failing[0].bound, late.failing[0].median),
            (1_000, Some(1_001))
        );
        let wasteful = slo.judge(Measured::of(vec![run(1, 1_000, 8_999, 0)]));
        assert_eq!(wasteful.failing[0].metric, "goodput_bp");
        // A violation fails whatever the medians say.
        let broken = slo.judge(Measured::of(vec![
            run(1, 0, 10_000, 0),
            run(2, 0, 10_000, 1),
        ]));
        assert!(!broken.passed);
        assert_eq!(broken.failing[0].metric, "violations");
    }
}
