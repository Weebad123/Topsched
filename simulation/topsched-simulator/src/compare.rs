//! Comparing policies: the same days, lived under each.
//!
//! A [`Comparison`] runs one scenario under several policies — its
//! *variants* — and with several seeds, and says, metric by metric,
//! what each variant changed against the first, the *baseline*.
//!
//! ```no_run
//! use topsched_simulator::compare::{Comparison, Variant};
//! use topsched_simulator::scenario::{PolicySource, Scenario};
//! use topsched_simulator::Seed;
//!
//! let base = Scenario::load("scenarios/nvl72-mixed.yaml")?;
//! let no_backfill = serde_json::json!({ "backfill_enabled": false });
//! let report = Comparison::new(
//!     base,
//!     vec![
//!         ("default".into(), Variant::Policy(PolicySource::Default)),
//!         ("no-backfill".into(), Variant::overrides(no_backfill)?),
//!     ],
//!     (1..=20).map(Seed::new).collect(),
//! )?
//! .run()?;
//! println!("{}", report.to_markdown());
//! # Ok::<(), topsched_simulator::SimError>(())
//! ```
//!
//! # Common random numbers
//!
//! Every variant is run with every seed, and with one seed every
//! variant meets the same world: the same workloads arriving at the
//! same times, asking for the same and running as long; the same
//! faults at the same moments, repaired after the same time; the same
//! background jobs on the same GPUs. That is so because each of those
//! is drawn from a stream of its own — `arrivals`, `faults`,
//! `background`, `trace` — that follows from the seed and from nothing
//! a policy decides. What the variants do with the same day is then
//! the policy's doing, and the difference between two variants on one
//! seed is far less noisy than the difference between two days.
//!
//! Each run says what it was given — the [digest](RunRecord::inputs)
//! of its fault plan and of every workload handed in, with its time —
//! and the report says for which seeds the variants were given the
//! same ([`ComparisonReport::common_inputs`]). They are not given the
//! same where the scenario makes what arrives depend on what the
//! scheduler did: a closed loop, in which a user hands in the next
//! workload when the last one is over.
//!
//! # What is compared
//!
//! | Metric | Better |
//! | --- | --- |
//! | `utilisation_bp`, `goodput_bp` | higher |
//! | `wait_p50_ms.<class>`, `wait_p99_ms.<class>`, for every priority class | lower |
//! | `jct_p50_ms`, `jct_p99_ms` | lower |
//! | `mean_slowdown_bp` | lower |
//! | `fragmentation_bp_8`, `fragmentation_bp_72`: the mean over the samples | lower |
//! | `mean_hops_milli`: the switch hops of a placement, in thousandths, on average | lower |
//! | `lost_gpu_hours_milli`: all causes together | lower |
//! | `fairness_bp`, `inference_availability_bp` | higher |
//! | `completed` | higher |
//!
//! For every metric and every variant but the baseline, over the seeds
//! for which both have the metric (a class in which nothing ran has no
//! waiting time):
//!
//! * the **paired differences**, variant less baseline, seed by seed;
//! * their **mean** and **median**, in thousandths of the metric's
//!   unit, exact;
//! * **wins, losses and ties**: the seeds on which the variant was
//!   better, worse and the same, by whether the metric is better
//!   higher or lower;
//! * a **sign test**: see below.
//!
//! # The sign test
//!
//! If a variant made no difference, each seed would be a win or a
//! loss as a coin falls. With `n` seeds that are not ties, the test
//! asks how likely so lopsided a split is by chance: the difference
//! is *significant at the 5 % level* if the smaller of wins and
//! losses is at most the critical value for `n` in
//! [`SIGN_TEST_CRITICAL`], the largest `k` for which a fair coin
//! gives `k` or fewer heads, or `k` or fewer tails, in `n` throws less
//! than once in twenty times. Below six seeds nothing is: the most
//! lopsided split of five happens by chance once in sixteen.
//!
//! The test looks only at the direction of each difference. It makes
//! no assumption about how the differences are distributed, which
//! suits metrics as skewed as waiting times, and it is all integers.
//!
//! # Threads
//!
//! The runs are independent and are run on several threads. Which
//! thread runs which is left to chance; what comes out is not: the
//! list of runs is made first, in the order of variants and seeds,
//! every run is the deterministic run of its scenario, and the results
//! are gathered by variant and seed. A comparison gives the same
//! report on one thread and on sixteen.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use serde::Serialize;
use serde_json::{json, Map, Value};

use topsched_runtime::embedded::Event;
use topsched_testkit::invariants::canonical_json;
use topsched_testkit::Seed;

use crate::replay::hex64;
use crate::report::{fixed, grouped};
use crate::runner::{Runner, SimResult};
use crate::scenario::{fnv1a, PolicySource, Scenario};
use crate::{Result, SimError};

/// The critical values of the two-sided sign test at the 5 % level,
/// for `n` = 0 to 200 differences that are not ties:
/// `SIGN_TEST_CRITICAL[n]` is the largest `k` with
///
/// ```text
/// 2 × P(X ≤ k) ≤ 0.05,   X ~ Binomial(n, ½)
/// ```
///
/// and −1 where there is none, for `n` below 6. A split is significant
/// if the smaller of wins and losses is at most the value.
///
/// # How it was generated
///
/// Exactly, in integers, with Python's `math.comb`: the condition is
/// `40 × Σᵢ₌₀ᵏ C(n, i) ≤ 2ⁿ`.
///
/// ```python
/// from math import comb
/// table = []
/// for n in range(201):
///     k, below = -1, 0
///     for i in range(n + 1):
///         below += comb(n, i)
///         if 40 * below > 2 ** n:
///             break
///         k = i
///     table.append(k)
/// ```
///
/// A test of this module works every value out again with integers of
/// its own, wide enough for C(200, 100).
pub const SIGN_TEST_CRITICAL: [i8; 201] = [
    -1, -1, -1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, // 0
    5, 5, 5, 6, 6, 7, 7, 7, 8, 8, 9, 9, 9, 10, 10, 11, 11, 12, 12, 12, // 20
    13, 13, 14, 14, 15, 15, 15, 16, 16, 17, 17, 18, 18, 18, 19, 19, 20, 20, 21, 21, // 40
    21, 22, 22, 23, 23, 24, 24, 25, 25, 25, 26, 26, 27, 27, 28, 28, 28, 29, 29, 30, // 60
    30, 31, 31, 32, 32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 39, // 80
    39, 40, 40, 41, 41, 41, 42, 42, 43, 43, 44, 44, 45, 45, 46, 46, 46, 47, 47, 48, // 100
    48, 49, 49, 50, 50, 51, 51, 51, 52, 52, 53, 53, 54, 54, 55, 55, 56, 56, 57, 57, // 120
    57, 58, 58, 59, 59, 60, 60, 61, 61, 62, 62, 62, 63, 63, 64, 64, 65, 65, 66, 66, // 140
    67, 67, 68, 68, 68, 69, 69, 70, 70, 71, 71, 72, 72, 73, 73, 74, 74, 74, 75, 75, // 160
    76, 76, 77, 77, 78, 78, 79, 79, 80, 80, 81, 81, 81, 82, 82, 83, 83, 84, 84, 85, // 180
    85, // 200
];

/// What a sign test came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The variant is better, beyond what chance gives once in twenty.
    Better,
    /// The variant is worse, beyond that.
    Worse,
    /// Neither: the split is one chance gives readily.
    Undecided,
    /// More seeds than the table of critical values covers.
    Untested,
}

impl Verdict {
    /// The verdict in a few words.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Better => "better",
            Self::Worse => "worse",
            Self::Undecided => "not significant",
            Self::Untested => "not tested",
        }
    }
}

/// The sign test on `wins` and `losses`: see the
/// [module documentation](self#the-sign-test).
///
/// ```
/// use topsched_simulator::compare::{sign_test, Verdict};
///
/// // Twenty seeds: at most five on the other side.
/// assert_eq!(sign_test(15, 5), Verdict::Better);
/// assert_eq!(sign_test(14, 6), Verdict::Undecided);
/// assert_eq!(sign_test(2, 18), Verdict::Worse);
/// // Five seeds decide nothing, however they fall.
/// assert_eq!(sign_test(5, 0), Verdict::Undecided);
/// ```
#[must_use]
pub fn sign_test(wins: u32, losses: u32) -> Verdict {
    let n = wins as usize + losses as usize;
    let Some(critical) = SIGN_TEST_CRITICAL.get(n) else {
        return Verdict::Untested;
    };
    if i64::from(wins.min(losses)) > i64::from(*critical) {
        Verdict::Undecided
    } else if wins > losses {
        Verdict::Better
    } else {
        Verdict::Worse
    }
}

/// What a metric is counted in, for printing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    /// Basis points: printed as per cent, differences as percentage
    /// points.
    BasisPoints,
    /// Milliseconds: printed as seconds.
    Millis,
    /// Thousandths of a GPU-hour: printed as GPU-hours.
    MilliGpuHours,
    /// A count.
    Count,
    /// Thousandths of a unit that has no name of its own, such as a
    /// switch hop: printed with three decimals.
    Thousandths,
}

impl Unit {
    /// How many decimals the unit's printed form has more than its
    /// integer, and what follows the number.
    const fn form(self) -> (u32, &'static str, &'static str) {
        match self {
            Self::BasisPoints => (2, " %", " pp"),
            Self::Millis => (3, " s", " s"),
            Self::MilliGpuHours => (3, " GPU-h", " GPU-h"),
            Self::Count => (0, "", ""),
            Self::Thousandths => (3, "", ""),
        }
    }

    /// A value of the metric, as a decimal number with its unit:
    /// `7123` basis points is `71.23 %`.
    #[must_use]
    pub fn value(self, value: i64) -> String {
        let (decimals, suffix, _) = self.form();
        format!("{}{suffix}", signed(i128::from(value), decimals, false))
    }

    /// A difference of two values, with its sign: `-250` basis
    /// points is `-2.50 pp`.
    #[must_use]
    pub fn difference(self, value: i64) -> String {
        let (decimals, _, suffix) = self.form();
        format!("{}{suffix}", signed(i128::from(value), decimals, true))
    }

    /// A mean or median of differences, in thousandths of the unit.
    fn milli(self, value: i128) -> String {
        let (decimals, _, suffix) = self.form();
        format!("{}{suffix}", signed(value, decimals + 3, true))
    }
}

/// `value`, an integer that stands for a number with `decimals`
/// decimals, written as that number, with a minus if it is below zero
/// and, if `plus`, a plus if it is above.
fn signed(value: i128, decimals: u32, plus: bool) -> String {
    let sign = match value {
        v if v < 0 => "-",
        v if v > 0 && plus => "+",
        _ => "",
    };
    let size = u64::try_from(value.unsigned_abs()).unwrap_or(u64::MAX);
    format!("{sign}{}", fixed(size, decimals))
}

/// Whether more of the metric `name` is better, and its unit: see the
/// [module documentation](self#what-is-compared). A metric of a class,
/// `wait_p99_ms.high`, is of the kind of its stem, `wait_p99_ms`; a
/// name that is none of those is taken as a time, lower better.
///
/// ```
/// use topsched_simulator::compare::{metric_kind, Unit};
///
/// assert_eq!(metric_kind("utilisation_bp"), (true, Unit::BasisPoints));
/// assert_eq!(metric_kind("wait_p99_ms.high"), (false, Unit::Millis));
/// assert_eq!(metric_kind("mean_hops_milli"), (false, Unit::Thousandths));
/// ```
#[must_use]
pub fn metric_kind(name: &str) -> (bool, Unit) {
    kind_of(name)
}

fn kind_of(name: &str) -> (bool, Unit) {
    let stem = name.split('.').next().unwrap_or(name);
    match stem {
        "utilisation_bp" | "goodput_bp" | "fairness_bp" | "inference_availability_bp" => {
            (true, Unit::BasisPoints)
        }
        "completed" => (true, Unit::Count),
        "mean_slowdown_bp" | "fragmentation_bp_8" | "fragmentation_bp_72" => {
            (false, Unit::BasisPoints)
        }
        "lost_gpu_hours_milli" => (false, Unit::MilliGpuHours),
        "mean_hops_milli" => (false, Unit::Thousandths),
        _ => (false, Unit::Millis),
    }
}

fn to_i64(value: impl TryInto<i64>) -> i64 {
    value.try_into().unwrap_or(i64::MAX)
}

/// The metrics of one run, by name: see the
/// [module documentation](self#what-is-compared).
#[must_use]
pub fn metrics_of(result: &SimResult) -> BTreeMap<String, i64> {
    let summary = &result.summary;
    let mut metrics = BTreeMap::new();
    let mut put = |name: &str, value: i64| {
        metrics.insert(name.to_owned(), value);
    };
    put("utilisation_bp", i64::from(summary.utilisation_bp));
    put("goodput_bp", i64::from(summary.goodput_bp));
    for (class, wait) in &summary.wait_ms {
        if wait.count > 0 {
            put(&format!("wait_p50_ms.{class}"), to_i64(wait.p50));
            put(&format!("wait_p99_ms.{class}"), to_i64(wait.p99));
        }
    }
    if summary.completion_ms.count > 0 {
        put("jct_p50_ms", to_i64(summary.completion_ms.p50));
        put("jct_p99_ms", to_i64(summary.completion_ms.p99));
        put("mean_slowdown_bp", to_i64(summary.mean_slowdown_bp));
    }
    if summary.counters.placements > 0 {
        put("mean_hops_milli", to_i64(summary.mean_hops_milli));
    }
    if !result.series.is_empty() {
        let samples = result.series.len() as u64;
        let mean = |of: fn(&crate::metrics::Sample) -> u32| {
            to_i64(result.series.iter().map(|s| u64::from(of(s))).sum::<u64>() / samples)
        };
        put("fragmentation_bp_8", mean(|s| s.fragmentation_bp_8));
        put("fragmentation_bp_72", mean(|s| s.fragmentation_bp_72));
    }
    put(
        "lost_gpu_hours_milli",
        to_i64(summary.lost_gpu_hours_milli.values().sum::<u64>()),
    );
    put("fairness_bp", i64::from(summary.fairness_bp));
    put(
        "inference_availability_bp",
        i64::from(summary.inference_availability_bp),
    );
    put("completed", to_i64(summary.counters.completed));
    metrics
}

/// What a variant changes of the base scenario's policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Variant {
    /// Another policy altogether, in place of the base scenario's
    /// policy and its overrides.
    Policy(PolicySource),
    /// Fields set over the base scenario's policy, and over its own
    /// overrides: a mapping of the policy's fields, nested as the
    /// policy nests them, as
    /// [`policy_overrides`](Scenario::policy_overrides) is.
    Overrides(Map<String, Value>),
}

impl Variant {
    /// Overrides from a JSON object, such as
    /// `json!({ "backfill_enabled": false })`.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if `fields` is not an object.
    pub fn overrides(fields: Value) -> Result<Self> {
        match fields {
            Value::Object(fields) => Ok(Self::Overrides(fields)),
            other => Err(SimError::scenario(
                "policy_overrides",
                format!("overrides are a mapping of the policy's fields, and this is {other}"),
            )),
        }
    }

    /// `base` with this variant's policy.
    fn of(&self, base: &Scenario) -> Scenario {
        let mut scenario = base.clone();
        match self {
            Self::Policy(source) => {
                scenario.policy = source.clone();
                scenario.policy_overrides = None;
            }
            Self::Overrides(fields) => {
                let mut merged = scenario.policy_overrides.take().unwrap_or_default();
                merge(&mut merged, fields);
                scenario.policy_overrides = Some(merged);
            }
        }
        scenario
    }
}

/// The fields of `over` set in `base`, objects merged field by field.
fn merge(base: &mut Map<String, Value>, over: &Map<String, Value>) {
    for (key, value) in over {
        match (base.get_mut(key), value) {
            (Some(Value::Object(existing)), Value::Object(nested)) => merge(existing, nested),
            _ => {
                base.insert(key.clone(), value.clone());
            }
        }
    }
}

/// One run of a comparison.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RunRecord {
    /// The fingerprint of the scenario that was run.
    #[serde(with = "hex64")]
    pub scenario_fingerprint: u64,
    /// The fingerprint of its policy.
    #[serde(with = "hex64")]
    pub policy_fingerprint: u64,
    /// The digest of what the run was given: its fault plan, and every
    /// workload handed in, with its time. Variants with one seed have
    /// one digest, unless what arrives depends on the scheduler.
    #[serde(with = "hex64")]
    pub inputs: u64,
    /// How many events the run carried out.
    pub event_count: u64,
    /// How many violations of invariants it found.
    pub violations: u64,
    /// Its metrics, by name.
    pub metrics: BTreeMap<String, i64>,
}

/// A variant against the baseline, on one metric.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VariantDelta {
    /// The variant.
    pub variant: String,
    /// The variant's value less the baseline's, seed by seed; `None`
    /// where either has no such metric.
    pub differences: Vec<Option<i64>>,
    /// How many seeds have a difference.
    pub pairs: u32,
    /// The mean of the differences, in thousandths of the metric's
    /// unit, rounded towards zero; `None` of no difference.
    pub mean_milli: Option<i64>,
    /// Their median, in thousandths: exact, the mean of the two in
    /// the middle if there is an even number.
    pub median_milli: Option<i64>,
    /// Seeds on which the variant was better.
    pub wins: u32,
    /// Seeds on which it was worse.
    pub losses: u32,
    /// Seeds on which it made no difference.
    pub ties: u32,
    /// The critical value of the sign test for the seeds that are not
    /// ties; `None` if there is none.
    pub critical: Option<u32>,
    /// What the sign test says, at the 5 % level.
    pub verdict: Verdict,
}

impl VariantDelta {
    /// The comparison of `values` with `baseline`, seed by seed.
    fn of(
        variant: &str,
        baseline: &[Option<i64>],
        values: &[Option<i64>],
        higher_is_better: bool,
    ) -> Self {
        let differences: Vec<Option<i64>> = baseline
            .iter()
            .zip(values)
            .map(|(base, value)| Some(value.as_ref()?.saturating_sub(*base.as_ref()?)))
            .collect();
        let mut present: Vec<i64> = differences.iter().flatten().copied().collect();
        present.sort_unstable();
        let pairs = present.len();
        let (mut wins, mut losses, mut ties) = (0, 0, 0);
        for difference in &present {
            let better = if higher_is_better {
                *difference > 0
            } else {
                *difference < 0
            };
            match (*difference == 0, better) {
                (true, _) => ties += 1,
                (false, true) => wins += 1,
                (false, false) => losses += 1,
            }
        }
        let thousand = |value: i128| i64::try_from(value).unwrap_or(i64::MAX);
        let mean_milli = (pairs > 0).then(|| {
            let sum: i128 = present.iter().map(|d| i128::from(*d)).sum();
            thousand(sum * 1_000 / pairs as i128)
        });
        let median_milli = (pairs > 0).then(|| {
            let (low, high) = (present[(pairs - 1) / 2], present[pairs / 2]);
            thousand((i128::from(low) + i128::from(high)) * 500)
        });
        let critical = SIGN_TEST_CRITICAL
            .get((wins + losses) as usize)
            .and_then(|value| u32::try_from(*value).ok());
        Self {
            variant: variant.to_owned(),
            differences,
            pairs: u32::try_from(pairs).unwrap_or(u32::MAX),
            mean_milli,
            median_milli,
            wins,
            losses,
            ties,
            critical,
            verdict: sign_test(wins, losses),
        }
    }
}

/// One metric, over the variants.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MetricComparison {
    /// The metric.
    pub metric: String,
    /// Whether more of it is better.
    pub higher_is_better: bool,
    /// What it is counted in.
    pub unit: Unit,
    /// Its values, variant by variant in their order, and for each
    /// seed by seed; `None` where a run has no such metric.
    pub values: Vec<Vec<Option<i64>>>,
    /// Every variant but the first against the first.
    pub against_baseline: Vec<VariantDelta>,
}

/// What a comparison came to. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComparisonReport {
    /// The name of the base scenario.
    pub scenario: String,
    /// The variants, in their order: the first is the baseline.
    pub variants: Vec<String>,
    /// The seeds, in their order.
    pub seeds: Vec<Seed>,
    /// Every run, by variant and by seed, as indices into
    /// [`variants`](Self::variants) and [`seeds`](Self::seeds).
    pub runs: BTreeMap<(usize, usize), RunRecord>,
    /// Every metric, in the order of their names.
    pub metrics: Vec<MetricComparison>,
    /// How long all of it took, by the clock on the wall, in
    /// milliseconds. Not deterministic.
    pub wall_ms: u64,
    /// On how many threads. No part of what was compared.
    pub threads: usize,
}

impl ComparisonReport {
    /// Puts the runs together: the metrics, each over variants and
    /// seeds, and each variant against the first.
    fn of(
        scenario: &str,
        variants: Vec<String>,
        seeds: Vec<Seed>,
        runs: BTreeMap<(usize, usize), RunRecord>,
    ) -> Self {
        let names: BTreeSet<&String> = runs.values().flat_map(|run| run.metrics.keys()).collect();
        let metrics = names
            .into_iter()
            .map(|name| {
                let (higher_is_better, unit) = kind_of(name);
                let values: Vec<Vec<Option<i64>>> = (0..variants.len())
                    .map(|variant| {
                        (0..seeds.len())
                            .map(|seed| runs.get(&(variant, seed))?.metrics.get(name).copied())
                            .collect()
                    })
                    .collect();
                let against_baseline = (1..variants.len())
                    .map(|variant| {
                        VariantDelta::of(
                            &variants[variant],
                            &values[0],
                            &values[variant],
                            higher_is_better,
                        )
                    })
                    .collect();
                MetricComparison {
                    metric: name.clone(),
                    higher_is_better,
                    unit,
                    values,
                    against_baseline,
                }
            })
            .collect();
        Self {
            scenario: scenario.to_owned(),
            variants,
            seeds,
            runs,
            metrics,
            wall_ms: 0,
            threads: 1,
        }
    }

    /// For each seed, whether every variant was given the same: the
    /// same faults and the same workloads at the same times. See
    /// [the module documentation](self#common-random-numbers).
    #[must_use]
    pub fn common_inputs(&self) -> Vec<bool> {
        (0..self.seeds.len())
            .map(|seed| {
                let mut inputs = (0..self.variants.len())
                    .filter_map(|v| Some(self.runs.get(&(v, seed))?.inputs));
                let first = inputs.next();
                inputs.all(|other| Some(other) == first)
            })
            .collect()
    }

    /// How many violations of invariants each variant's runs found,
    /// all seeds together.
    #[must_use]
    pub fn violations(&self) -> Vec<u64> {
        (0..self.variants.len())
            .map(|variant| {
                (0..self.seeds.len())
                    .filter_map(|seed| Some(self.runs.get(&(variant, seed))?.violations))
                    .sum()
            })
            .collect()
    }

    /// The metric `name`, if any run has it.
    #[must_use]
    pub fn metric(&self, name: &str) -> Option<&MetricComparison> {
        self.metrics.iter().find(|metric| metric.metric == name)
    }

    /// What follows from the scenario, the variants and the seeds.
    fn deterministic(&self) -> Value {
        let runs: Vec<Value> = self
            .runs
            .iter()
            .map(|((variant, seed), run)| {
                json!({
                    "variant": self.variants[*variant],
                    "seed": self.seeds[*seed],
                    "run": run,
                })
            })
            .collect();
        json!({
            "scenario": self.scenario,
            "baseline": self.variants.first(),
            "variants": self.variants,
            "seeds": self.seeds,
            "common_inputs": self.common_inputs(),
            "violations": self.violations(),
            "metrics": self.metrics,
            "runs": runs,
        })
    }

    /// The report as canonical JSON, on one line: `deterministic`,
    /// which is the same whenever and on however many threads the
    /// comparison is run, and `perf`, which is the time it took.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut text = canonical_json(&json!({
            "deterministic": self.deterministic(),
            "perf": { "wall_ms": self.wall_ms, "threads": self.threads },
        }));
        text.push('\n');
        text
    }

    /// The `deterministic` section of [`to_json`](Self::to_json) on
    /// its own.
    #[must_use]
    pub fn deterministic_json(&self) -> String {
        canonical_json(&self.deterministic())
    }

    /// The report as Markdown: for every metric a table of the
    /// variants, each with its mean, and against the baseline its mean
    /// and median difference, wins, losses and ties and the sign
    /// test, and under it the differences seed by seed.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        // Writing to a `String` does not fail.
        let _ = writeln!(out, "# Policy comparison: {}\n", self.scenario);
        let baseline = self.variants.first().map_or("", String::as_str);
        let _ = writeln!(
            out,
            "{} variants, {} seeds, {} runs. The baseline is `{baseline}`; every other variant \
             is held against it seed by seed.\n",
            self.variants.len(),
            self.seeds.len(),
            self.runs.len(),
        );
        let seeds: Vec<String> = self.seeds.iter().map(ToString::to_string).collect();
        let _ = writeln!(out, "Seeds: {}.\n", seeds.join(", "));
        let common = self.common_inputs();
        let apart: Vec<&str> = common
            .iter()
            .zip(&seeds)
            .filter(|(same, _)| !**same)
            .map(|(_, seed)| seed.as_str())
            .collect();
        if apart.is_empty() {
            let _ = writeln!(
                out,
                "With every seed, every variant was given the same workloads at the same times \
                 and the same faults.\n"
            );
        } else {
            let _ = writeln!(
                out,
                "The variants were **not** given the same workloads and faults with these \
                 seeds: {}. What arrives depends on what the scheduler did.\n",
                apart.join(", ")
            );
        }
        let _ = writeln!(out, "| Variant | Invariant violations |\n| --- | ---: |");
        for (variant, violations) in self.variants.iter().zip(self.violations()) {
            let _ = writeln!(out, "| `{variant}` | {} |", grouped(violations));
        }
        let _ = writeln!(out);

        for metric in &self.metrics {
            let unit = metric.unit;
            let _ = writeln!(
                out,
                "## `{}` ({} is better)\n",
                metric.metric,
                if metric.higher_is_better {
                    "higher"
                } else {
                    "lower"
                }
            );
            let _ = writeln!(
                out,
                "| Variant | Mean | Mean difference | Median difference | Wins | Losses | Ties \
                 | Sign test at 5 % |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
            );
            for (index, variant) in self.variants.iter().enumerate() {
                let present: Vec<i64> = metric.values[index].iter().flatten().copied().collect();
                let mean = if present.is_empty() {
                    "–".to_owned()
                } else {
                    let sum: i128 = present.iter().map(|v| i128::from(*v)).sum();
                    unit.value(to_i64(sum / present.len() as i128))
                };
                let Some(delta) = index
                    .checked_sub(1)
                    .and_then(|at| metric.against_baseline.get(at))
                else {
                    let _ = writeln!(out, "| `{variant}` | {mean} | baseline | | | | | |");
                    continue;
                };
                let milli = |value: Option<i64>| {
                    value.map_or_else(|| "–".to_owned(), |v| unit.milli(i128::from(v)))
                };
                let test = match (delta.verdict, delta.critical) {
                    (Verdict::Untested, _) => "not tested: more than 200 seeds".to_owned(),
                    (verdict, Some(critical)) => format!(
                        "{} (n = {}, critical value {critical})",
                        verdict.as_str(),
                        delta.wins + delta.losses
                    ),
                    (verdict, None) => format!(
                        "{} (n = {}: too few)",
                        verdict.as_str(),
                        delta.wins + delta.losses
                    ),
                };
                let _ = writeln!(
                    out,
                    "| `{variant}` | {mean} | {} | {} | {} | {} | {} | {test} |",
                    milli(delta.mean_milli),
                    milli(delta.median_milli),
                    delta.wins,
                    delta.losses,
                    delta.ties,
                );
            }
            let _ = writeln!(out);
            for delta in &metric.against_baseline {
                let by_seed: Vec<String> = delta
                    .differences
                    .iter()
                    .map(|d| d.map_or_else(|| "–".to_owned(), |d| unit.difference(d)))
                    .collect();
                let _ = writeln!(
                    out,
                    "Differences of `{}` by seed: {}.\n",
                    delta.variant,
                    by_seed.join(", ")
                );
            }
        }
        let _ = writeln!(
            out,
            "Took {} s on {} thread(s): no part of the comparison.",
            fixed(self.wall_ms, 3),
            self.threads
        );
        out
    }
}

/// A scenario under several policies, with several seeds. See the
/// [module documentation](self).
#[derive(Clone, Debug)]
pub struct Comparison {
    base: Scenario,
    variants: Vec<(String, Variant)>,
    seeds: Vec<Seed>,
    threads: usize,
}

impl Comparison {
    /// A comparison of `variants` of `base`'s policy, the first of
    /// them the baseline, each run with every one of `seeds` in place
    /// of the scenario's own.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if there is no variant or no seed, a
    /// name or a seed comes twice, or a variant does not make a
    /// scenario that [validates](Scenario::validate): at
    /// `variants[i]`, with the field of the scenario at fault.
    pub fn new(base: Scenario, variants: Vec<(String, Variant)>, seeds: Vec<Seed>) -> Result<Self> {
        if variants.is_empty() {
            return Err(SimError::scenario("variants", "there is no variant to run"));
        }
        if seeds.is_empty() {
            return Err(SimError::scenario("seeds", "there is no seed to run with"));
        }
        let mut names = BTreeSet::new();
        for (index, (name, variant)) in variants.iter().enumerate() {
            if name.trim().is_empty() {
                return Err(SimError::scenario("name", "a variant needs a name")
                    .at_index("variants", index));
            }
            if !names.insert(name) {
                return Err(
                    SimError::scenario("name", format!("variant {name:?} comes twice"))
                        .at_index("variants", index),
                );
            }
            variant
                .of(&base)
                .validate()
                .map_err(|error| error.at_index("variants", index))?;
        }
        let mut distinct = BTreeSet::new();
        for (index, seed) in seeds.iter().enumerate() {
            if !distinct.insert(seed.0) {
                return Err(SimError::scenario(
                    format!("seeds[{index}]"),
                    format!("seed {seed} comes twice"),
                ));
            }
        }
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        Ok(Self {
            base,
            variants,
            seeds,
            threads,
        })
    }

    /// The comparison, run on `threads` threads instead of as many as
    /// the machine has; 0 is taken as 1. The report is the same.
    #[must_use]
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// The runs, in the order they are listed in: variant by variant,
    /// and for each seed by seed.
    #[must_use]
    pub fn jobs(&self) -> Vec<(usize, usize)> {
        (0..self.variants.len())
            .flat_map(|variant| (0..self.seeds.len()).map(move |seed| (variant, seed)))
            .collect()
    }

    /// The scenario of one run: the base's, with the variant's policy
    /// and the seed.
    #[must_use]
    pub fn scenario_of(&self, variant: usize, seed: usize) -> Option<Scenario> {
        let mut scenario = self.variants.get(variant)?.1.of(&self.base);
        scenario.seed = *self.seeds.get(seed)?;
        Some(scenario)
    }

    /// One run.
    fn run_one(&self, variant: usize, seed: usize) -> Result<RunRecord> {
        let scenario = self
            .scenario_of(variant, seed)
            .ok_or_else(|| SimError::Runtime(format!("there is no run {variant}, {seed}")))?;
        // A run of a comparison is not replayed: no checkpoints.
        let runner = Runner::new(scenario)?.checkpoint_every(0);
        let plan = canonical_json(runner.world().plan());
        let result = runner.run()?;
        // What the run was given: the plan, and the workloads handed
        // in, each with its time.
        let mut inputs = plan;
        for entry in result.event_log.entries() {
            if let Event::Submission {
                workload,
                spec_hash,
                gpus,
                ..
            } = &entry.event
            {
                let _ = write!(
                    inputs,
                    "\n{} {workload} {spec_hash} {gpus}",
                    entry.at.as_millis()
                );
            }
        }
        Ok(RunRecord {
            scenario_fingerprint: result.scenario_fingerprint,
            policy_fingerprint: result.policy_fingerprint,
            inputs: fnv1a(inputs.as_bytes()),
            event_count: result.event_count,
            violations: result.violations.len() as u64,
            metrics: metrics_of(&result),
        })
    }

    /// Runs every variant with every seed and compares them.
    ///
    /// # Errors
    ///
    /// The error of the first run, in the order of [`jobs`](Self::jobs),
    /// that failed: as [`Runner::run`].
    pub fn run(&self) -> Result<ComparisonReport> {
        let begun = Instant::now();
        let jobs = self.jobs();
        let next = AtomicUsize::new(0);
        let done: Mutex<BTreeMap<(usize, usize), Result<RunRecord>>> = Mutex::new(BTreeMap::new());
        let threads = self.threads.min(jobs.len()).max(1);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    while let Some(&(variant, seed)) =
                        jobs.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let record = self.run_one(variant, seed);
                        done.lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .insert((variant, seed), record);
                    }
                });
            }
        });
        let done = done.into_inner().unwrap_or_else(PoisonError::into_inner);
        let mut runs = BTreeMap::new();
        for job in &jobs {
            match done.get(job) {
                Some(Ok(record)) => {
                    runs.insert(*job, record.clone());
                }
                Some(Err(error)) => return Err(error.clone()),
                None => {
                    return Err(SimError::Runtime(format!(
                        "run {job:?} of the comparison did not come back"
                    )));
                }
            }
        }
        let mut report = ComparisonReport::of(
            &self.base.name,
            self.variants.iter().map(|(name, _)| name.clone()).collect(),
            self.seeds.clone(),
            runs,
        );
        report.wall_ms = u64::try_from(begun.elapsed().as_millis()).unwrap_or(u64::MAX);
        report.threads = threads;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A whole number of any size, in limbs of 32 bits, lowest first:
    /// enough to count the ways of 200 coins.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Big(Vec<u32>);

    impl Big {
        fn from(value: u64) -> Self {
            Self(vec![value as u32, (value >> 32) as u32]).trimmed()
        }

        fn trimmed(mut self) -> Self {
            while self.0.last() == Some(&0) {
                self.0.pop();
            }
            self
        }

        fn add(&self, other: &Self) -> Self {
            let mut limbs = Vec::new();
            let mut carry = 0_u64;
            for index in 0..self.0.len().max(other.0.len()) {
                let sum = carry
                    + u64::from(self.0.get(index).copied().unwrap_or(0))
                    + u64::from(other.0.get(index).copied().unwrap_or(0));
                limbs.push(sum as u32);
                carry = sum >> 32;
            }
            limbs.push(carry as u32);
            Self(limbs).trimmed()
        }

        fn times(&self, factor: u32) -> Self {
            let mut limbs = Vec::new();
            let mut carry = 0_u64;
            for limb in &self.0 {
                let product = u64::from(*limb) * u64::from(factor) + carry;
                limbs.push(product as u32);
                carry = product >> 32;
            }
            limbs.push(carry as u32);
            Self(limbs).trimmed()
        }

        fn at_most(&self, other: &Self) -> bool {
            if self.0.len() != other.0.len() {
                return self.0.len() < other.0.len();
            }
            for (mine, theirs) in self.0.iter().rev().zip(other.0.iter().rev()) {
                if mine != theirs {
                    return mine < theirs;
                }
            }
            true
        }
    }

    #[test]
    fn big_numbers_add_multiply_and_compare() {
        let max = Big::from(u64::MAX);
        let one = Big::from(1);
        let sum = max.add(&one);
        assert_eq!(sum, Big(vec![0, 0, 1]));
        assert_eq!(
            Big::from(u64::from(u32::MAX)).times(u32::MAX),
            Big::from(0xffff_fffe_0000_0001)
        );
        assert!(max.at_most(&sum) && !sum.at_most(&max) && max.at_most(&max));
        assert_eq!(Big::from(0), Big(vec![]));
        assert!(Big::from(0).at_most(&one));
    }

    /// Every critical value, worked out again: the largest `k` with
    /// `40 × Σ C(n, i) ≤ 2ⁿ`, by Pascal's triangle in exact integers.
    #[test]
    fn the_critical_values_are_those_of_the_binomial_distribution() {
        let mut row = vec![Big::from(1)];
        let mut power = Big::from(1);
        for (n, listed) in SIGN_TEST_CRITICAL.iter().enumerate() {
            if n > 0 {
                // The next row of the triangle, and the next power of two.
                let mut next = vec![Big::from(1)];
                for pair in row.windows(2) {
                    next.push(pair[0].add(&pair[1]));
                }
                next.push(Big::from(1));
                row = next;
                power = power.times(2);
            }
            assert_eq!(row.len(), n + 1);
            let mut critical: i64 = -1;
            let mut below = Big::from(0);
            for (k, ways) in row.iter().enumerate() {
                below = below.add(ways);
                if !below.times(40).at_most(&power) {
                    break;
                }
                critical = k as i64;
            }
            assert_eq!(i64::from(*listed), critical, "n = {n}");
        }
        // The row of 200 sums to 2²⁰⁰: the triangle was built right.
        let total = row.iter().fold(Big::from(0), |sum, ways| sum.add(ways));
        assert_eq!(total, power);
        // Values a printed table has.
        for (n, k) in [
            (6, 0),
            (9, 1),
            (12, 2),
            (20, 5),
            (25, 7),
            (30, 9),
            (50, 17),
            (100, 39),
        ] {
            assert_eq!(SIGN_TEST_CRITICAL[n], k, "n = {n}");
        }
    }

    #[test]
    fn the_sign_test_is_two_sided_and_drops_nothing_but_ties() {
        // Below six, nothing is significant.
        for n in 0..6 {
            assert_eq!(sign_test(n, 0), Verdict::Undecided, "{n}");
            assert_eq!(sign_test(0, n), Verdict::Undecided, "{n}");
        }
        assert_eq!(sign_test(6, 0), Verdict::Better);
        assert_eq!(sign_test(0, 6), Verdict::Worse);
        assert_eq!(sign_test(5, 1), Verdict::Undecided);
        // Twenty: five or fewer on the smaller side.
        assert_eq!(sign_test(15, 5), Verdict::Better);
        assert_eq!(sign_test(5, 15), Verdict::Worse);
        assert_eq!(sign_test(14, 6), Verdict::Undecided);
        assert_eq!(sign_test(10, 10), Verdict::Undecided);
        // The edge of the table, and beyond it.
        assert_eq!(sign_test(115, 85), Verdict::Better);
        assert_eq!(sign_test(114, 86), Verdict::Undecided);
        assert_eq!(sign_test(200, 1), Verdict::Untested);
    }

    #[test]
    fn a_delta_counts_wins_by_the_direction_of_the_metric() {
        let baseline = [Some(100), Some(100), Some(100), None, Some(100), Some(100)];
        let values = [Some(90), Some(120), Some(100), Some(5), None, Some(70)];
        // Lower is better: 90 and 70 win, 120 loses, 100 ties, and two
        // seeds have no pair.
        let lower = VariantDelta::of("v", &baseline, &values, false);
        assert_eq!(
            lower.differences,
            [Some(-10), Some(20), Some(0), None, None, Some(-30)]
        );
        assert_eq!(
            (lower.pairs, lower.wins, lower.losses, lower.ties),
            (4, 2, 1, 1)
        );
        // −20 over four, and the median of −30, −10, 0, 20 is −5.
        assert_eq!(lower.mean_milli, Some(-5_000));
        assert_eq!(lower.median_milli, Some(-5_000));
        assert_eq!((lower.critical, lower.verdict), (None, Verdict::Undecided));
        // Higher is better: the same differences the other way round.
        let higher = VariantDelta::of("v", &baseline, &values, true);
        assert_eq!((higher.wins, higher.losses, higher.ties), (1, 2, 1));
        assert_eq!(higher.differences, lower.differences);

        // A mean that is no whole number, towards zero; a median of an
        // even number that falls between two.
        let odd = VariantDelta::of("v", &[Some(0); 3], &[Some(1), Some(1), Some(2)], true);
        assert_eq!(
            (odd.mean_milli, odd.median_milli),
            (Some(1_333), Some(1_000))
        );
        let even = VariantDelta::of("v", &[Some(0); 2], &[Some(-1), Some(-2)], true);
        assert_eq!(
            (even.mean_milli, even.median_milli),
            (Some(-1_500), Some(-1_500))
        );
        // No pair at all.
        let none = VariantDelta::of("v", &[None], &[Some(1)], true);
        assert_eq!(
            (none.pairs, none.mean_milli, none.median_milli),
            (0, None, None)
        );

        // Seven wins of seven are significant: the critical value is 0.
        let seven = VariantDelta::of("v", &[Some(10); 7], &[Some(9); 7], false);
        assert_eq!(
            (seven.wins, seven.critical, seven.verdict),
            (7, Some(0), Verdict::Better)
        );
    }

    #[test]
    fn metrics_know_their_direction_and_their_unit() {
        for (name, higher, unit) in [
            ("utilisation_bp", true, Unit::BasisPoints),
            ("goodput_bp", true, Unit::BasisPoints),
            ("fairness_bp", true, Unit::BasisPoints),
            ("inference_availability_bp", true, Unit::BasisPoints),
            ("completed", true, Unit::Count),
            ("mean_slowdown_bp", false, Unit::BasisPoints),
            ("fragmentation_bp_8", false, Unit::BasisPoints),
            ("fragmentation_bp_72", false, Unit::BasisPoints),
            ("lost_gpu_hours_milli", false, Unit::MilliGpuHours),
            ("mean_hops_milli", false, Unit::Thousandths),
            ("jct_p50_ms", false, Unit::Millis),
            ("jct_p99_ms", false, Unit::Millis),
            ("wait_p50_ms.normal", false, Unit::Millis),
            ("wait_p99_ms.high", false, Unit::Millis),
        ] {
            assert_eq!(kind_of(name), (higher, unit), "{name}");
        }
    }

    #[test]
    fn numbers_are_printed_from_integers_with_their_sign() {
        assert_eq!(Unit::BasisPoints.value(7_123), "71.23 %");
        assert_eq!(Unit::BasisPoints.difference(-250), "-2.50 pp");
        assert_eq!(Unit::BasisPoints.difference(0), "0.00 pp");
        assert_eq!(Unit::BasisPoints.milli(1_333), "+0.01333 pp");
        assert_eq!(Unit::Millis.value(61_250), "61.250 s");
        assert_eq!(Unit::Millis.difference(1_500), "+1.500 s");
        assert_eq!(Unit::Millis.milli(-1_500_500), "-1.500500 s");
        assert_eq!(Unit::MilliGpuHours.value(12_345), "12.345 GPU-h");
        assert_eq!(Unit::Count.value(42), "42");
        assert_eq!(Unit::Count.difference(-3), "-3");
        assert_eq!(Unit::Count.milli(2_500), "+2.500");
    }

    #[test]
    fn overrides_are_merged_field_by_field() {
        let mut base = serde_json::from_value::<Map<String, Value>>(json!({
            "backfill_enabled": true,
            "admission": { "aging_cap": 5, "half_life": 100 },
        }))
        .unwrap();
        let over = serde_json::from_value::<Map<String, Value>>(json!({
            "preemption_enabled": false,
            "admission": { "aging_cap": 0 },
        }))
        .unwrap();
        merge(&mut base, &over);
        assert_eq!(
            Value::Object(base),
            json!({
                "backfill_enabled": true,
                "preemption_enabled": false,
                "admission": { "aging_cap": 0, "half_life": 100 },
            })
        );
        assert!(Variant::overrides(json!([1])).is_err());
        assert!(Variant::overrides(json!({})).is_ok());
    }
}
