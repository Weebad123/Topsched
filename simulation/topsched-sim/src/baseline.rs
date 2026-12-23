//! Baselines and the regression gate.
//!
//! A [`Baseline`] is what a suite came to once, kept: for every entry,
//! the median of every metric across its seeds, with the fingerprints
//! of what was run. A [`Gate`] holds a later run of the suite against
//! it, metric by metric, each within the tolerance its [`MetricSpec`]
//! allows, and says in a [`GateReport`] whether the later run passes:
//!
//! ```no_run
//! use topsched_sim::baseline::{Baseline, Gate};
//! use topsched_sim::catalog::Catalog;
//! use topsched_sim::suites::{run_suite, Suite};
//!
//! let catalog = Catalog::builtin();
//! let result = run_suite(&Suite::regression(&catalog), &catalog, 8, None)?;
//! let baseline = Baseline::load("baselines/regression.json")?;
//! let report = Gate::default().check(&result, &baseline);
//! println!("{}", report.to_markdown());
//! assert!(report.passed);
//! # Ok::<(), topsched_sim::prelude::SimError>(())
//! ```
//!
//! # The default specs
//!
//! [`MetricSpec::defaults`]: a metric that is worse than the baseline's
//! median by more than its tolerance is a regression.
//!
//! | Metric | Better | Tolerance |
//! | --- | --- | --- |
//! | `utilisation_bp` | higher | 100 bp absolute: one percentage point |
//! | `goodput_bp` | higher | 100 bp absolute |
//! | `wait_p99_ms.<class>`, every class | lower | 1 000 bp relative: 10 % |
//! | `jct_p50_ms` | lower | 500 bp relative: 5 % |
//! | `mean_slowdown_bp` | lower | 500 bp relative |
//! | `fragmentation_bp_8` | lower | 200 bp absolute |
//! | `mean_hops_milli` | lower | 300 bp relative: 3 % |
//! | `fairness_bp` | higher | 200 bp absolute |
//! | `inference_availability_bp` | higher | 50 bp absolute |
//! | `lost_gpu_hours_milli` | lower | 1 000 bp relative |
//!
//! Metrics no spec names are not judged.
//!
//! # The rules
//!
//! For each metric a spec names, of each entry that both have, the
//! *worsening* is how far the run's median is from the baseline's in
//! the direction that is worse — `current − baseline` for a metric
//! that is better lower, `baseline − current` for one that is better
//! higher — and the *allowance* is the tolerance in the metric's own
//! units:
//!
//! | Tolerance | Allowance |
//! | --- | --- |
//! | [`AbsoluteBp(n)`](Tolerance::AbsoluteBp) | `n`, for a metric in basis points |
//! | [`AbsoluteMs(n)`](Tolerance::AbsoluteMs) | `n`, for a metric in milliseconds |
//! | [`RelativeBp(n)`](Tolerance::RelativeBp) | `⌊abs(baseline) × n / 10 000⌋`: of a baseline of 0, nothing |
//!
//! * A worsening above the allowance is a **regression**, and fails.
//!   One at the allowance passes: the tolerance is what is allowed.
//! * An improvement — a worsening below zero — larger than the
//!   allowance is an **improvement**, and passes.
//! * Anything between is **unchanged**.
//! * **Any violation of an invariant fails**, whatever the metrics say.
//! * A metric the baseline has and the run has not, or the other way
//!   round, is **missing**: listed, and not failed on, since a class of
//!   which nothing ran has no waiting time.
//! * The run is **stale** if it is not the experiment the baseline
//!   recorded: another suite, an entry the one has and the other has
//!   not, an entry whose scenario fingerprint differs — another
//!   scenario file, other seeds, other overrides — or another policy.
//!   A stale run fails unless the gate
//!   [allows it](Gate::allow_stale): the metrics of different
//!   experiments are compared all the same and reported, and the gate
//!   does not pretend they are the same experiment.
//!
//! The comparisons are of integers, exact: a relative tolerance is
//! held as `worsening × 10 000 > |baseline| × n`, which no rounding
//! can tip.
//!
//! # Keeping a baseline up to date
//!
//! A baseline is canonical JSON — compact, keys sorted — in a file
//! committed with the code, `baselines/regression.json` for the
//! regression suite. When a change is meant to move a metric, the
//! baseline is written again from a run of the changed code:
//! [`update_if_requested`] writes it when `UPDATE_BASELINE=1` is set.
//!
//! ```text
//! UPDATE_BASELINE=1 cargo test --release -p topsched-sim --test gate -- --nocapture
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use topsched_simulator::{Result, SimError};
use topsched_testkit::invariants::canonical_json;

use crate::suites::{shown, shown_change, Fingerprint, SuiteResult};

/// The variable that asks [`update_if_requested`] to write a baseline:
/// it does when the variable is `1`.
pub const UPDATE_VAR: &str = "UPDATE_BASELINE";

/// All of something, in basis points.
const FULL_BP: i128 = 10_000;

/// Which way a metric is better.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// Less is better: a time, a slowdown, what was lost.
    LowerIsBetter,
    /// More is better: utilisation, fairness.
    HigherIsBetter,
}

/// How far a metric may be worse than the baseline and still pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tolerance {
    /// So many basis points, of a metric in basis points.
    AbsoluteBp(u32),
    /// So many basis points of the baseline's value.
    RelativeBp(u32),
    /// So many milliseconds, of a metric in milliseconds.
    AbsoluteMs(u64),
}

impl Tolerance {
    /// What may be worse, in the metric's units, than `baseline`. See
    /// [the rules](self#the-rules).
    #[must_use]
    pub fn allowance(self, baseline: i64) -> i64 {
        match self {
            Self::AbsoluteBp(bp) => i64::from(bp),
            Self::AbsoluteMs(ms) => i64::try_from(ms).unwrap_or(i64::MAX),
            Self::RelativeBp(bp) => {
                let allowed = i128::from(baseline).abs() * i128::from(bp) / FULL_BP;
                i64::try_from(allowed).unwrap_or(i64::MAX)
            }
        }
    }

    /// Whether `worse` units worse than `baseline` is more than the
    /// tolerance allows, held exactly.
    fn exceeded(self, baseline: i64, worse: i64) -> bool {
        match self {
            Self::RelativeBp(bp) => {
                i128::from(worse) * FULL_BP > i128::from(baseline).abs() * i128::from(bp)
            }
            _ => worse > self.allowance(baseline),
        }
    }

    /// The tolerance in a few words.
    #[must_use]
    pub fn describe(self) -> String {
        match self {
            Self::AbsoluteBp(bp) => format!("{bp} bp absolute"),
            Self::RelativeBp(bp) => format!("{bp} bp relative"),
            Self::AbsoluteMs(ms) => format!("{ms} ms absolute"),
        }
    }
}

/// What a metric is held to.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MetricSpec {
    /// The metric: a name of
    /// [`metrics_of`](topsched_simulator::compare::metrics_of), which
    /// also names every metric of a class, `wait_p99_ms` naming
    /// `wait_p99_ms.high` and the rest.
    pub name: String,
    /// Which way it is better.
    pub direction: Direction,
    /// How much worse it may be.
    pub tolerance: Tolerance,
}

impl MetricSpec {
    /// A spec.
    #[must_use]
    pub fn new(name: impl Into<String>, direction: Direction, tolerance: Tolerance) -> Self {
        Self {
            name: name.into(),
            direction,
            tolerance,
        }
    }

    /// The default specs: see the [module documentation](self#the-default-specs).
    #[must_use]
    pub fn defaults() -> Vec<Self> {
        use Direction::{HigherIsBetter as Higher, LowerIsBetter as Lower};
        use Tolerance::{AbsoluteBp, RelativeBp};
        vec![
            Self::new("utilisation_bp", Higher, AbsoluteBp(100)),
            Self::new("goodput_bp", Higher, AbsoluteBp(100)),
            Self::new("wait_p99_ms", Lower, RelativeBp(1_000)),
            Self::new("jct_p50_ms", Lower, RelativeBp(500)),
            Self::new("mean_slowdown_bp", Lower, RelativeBp(500)),
            Self::new("fragmentation_bp_8", Lower, AbsoluteBp(200)),
            Self::new("mean_hops_milli", Lower, RelativeBp(300)),
            Self::new("fairness_bp", Higher, AbsoluteBp(200)),
            Self::new("inference_availability_bp", Higher, AbsoluteBp(50)),
            Self::new("lost_gpu_hours_milli", Lower, RelativeBp(1_000)),
        ]
    }

    /// Whether the spec is for the metric `metric`: its name, or a
    /// metric of a class of it.
    #[must_use]
    pub fn covers(&self, metric: &str) -> bool {
        metric == self.name
            || metric
                .strip_prefix(&self.name)
                .is_some_and(|rest| rest.starts_with('.'))
    }

    /// How far `current` is worse than `baseline`: below zero if it is
    /// better.
    #[must_use]
    pub fn worsening(&self, baseline: i64, current: i64) -> i64 {
        match self.direction {
            Direction::LowerIsBetter => current.saturating_sub(baseline),
            Direction::HigherIsBetter => baseline.saturating_sub(current),
        }
    }

    /// What `current` against `baseline` comes to. See
    /// [the rules](self#the-rules).
    #[must_use]
    pub fn judge(&self, baseline: i64, current: i64) -> Verdict {
        let worse = self.worsening(baseline, current);
        if self.tolerance.exceeded(baseline, worse) {
            Verdict::Regression
        } else if self.tolerance.exceeded(baseline, worse.saturating_neg()) {
            Verdict::Improvement
        } else {
            Verdict::Unchanged
        }
    }
}

/// What one metric came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Worse than the baseline by more than its tolerance: fails.
    Regression,
    /// Better than the baseline by more than its tolerance.
    Improvement,
    /// Within the tolerance either way.
    Unchanged,
}

impl Verdict {
    /// The verdict in a word.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Regression => "regression",
            Self::Improvement => "improvement",
            Self::Unchanged => "unchanged",
        }
    }
}

/// What a suite came to once, kept. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Baseline {
    /// The suite.
    pub suite: String,
    /// The version of this crate the suite was run with.
    pub crate_version: String,
    /// Every entry's [fingerprint](crate::suites::EntryResult::fingerprint):
    /// of its scenario, its seeds and its overrides.
    pub fingerprints: BTreeMap<String, Fingerprint>,
    /// The [policy](SuiteResult::policy_fingerprint) the suite ran.
    pub policy_fingerprint: Fingerprint,
    /// Per entry, the median of every metric across its seeds.
    pub entries: BTreeMap<String, BTreeMap<String, i64>>,
}

impl Baseline {
    /// The baseline of `result`: its fingerprints and its medians.
    #[must_use]
    pub fn from_result(result: &SuiteResult) -> Self {
        Self {
            suite: result.suite.clone(),
            crate_version: crate::VERSION.to_owned(),
            fingerprints: result
                .entries
                .iter()
                .map(|entry| (entry.scenario.clone(), entry.fingerprint()))
                .collect(),
            policy_fingerprint: result.policy_fingerprint(),
            entries: result
                .entries
                .iter()
                .map(|entry| {
                    let medians = entry
                        .metrics
                        .iter()
                        .map(|(name, spread)| (name.clone(), spread.median))
                        .collect();
                    (entry.scenario.clone(), medians)
                })
                .collect(),
        }
    }

    /// The baseline as canonical JSON: compact, keys sorted, ended by
    /// a line feed.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut text = canonical_json(self);
        text.push('\n');
        text
    }

    /// A baseline read back from its JSON.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] with the path of the field at fault if
    /// the text is not a baseline.
    pub fn from_json(text: &str) -> Result<Self> {
        let mut from = serde_json::Deserializer::from_str(text);
        serde_path_to_error::deserialize(&mut from).map_err(|error| {
            let path = error.path().to_string();
            let path = if path == "." { String::new() } else { path };
            SimError::scenario(path, format!("not a baseline: {}", error.inner()))
        })
    }

    /// The baseline in the file at `path`.
    ///
    /// # Errors
    ///
    /// [`SimError::Io`] if it cannot be read; as
    /// [`from_json`](Self::from_json).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|error| SimError::Io(format!("{}: {error}", path.display())))?;
        Self::from_json(&text).map_err(|error| match error {
            SimError::Scenario { path: at, message } => SimError::Scenario {
                path: at,
                message: format!("{}: {message}", path.display()),
            },
            other => other,
        })
    }

    /// Writes the baseline to `path`, making its directory if it is not
    /// there.
    ///
    /// # Errors
    ///
    /// [`SimError::Io`] if it cannot be written.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let failed = |error: std::io::Error| SimError::Io(format!("{}: {error}", path.display()));
        if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(failed)?;
        }
        std::fs::write(path, self.to_json()).map_err(failed)
    }
}

/// Writes the baseline of `result` to `path` if `vars` has
/// [`UPDATE_BASELINE`](UPDATE_VAR) set to `1`, as
/// `update_if_requested(path, &result, std::env::vars())` has it when
/// the variable is set for the process. Returns whether it wrote.
///
/// # Errors
///
/// As [`Baseline::save`].
pub fn update_if_requested<K, V>(
    path: impl AsRef<Path>,
    result: &SuiteResult,
    vars: impl IntoIterator<Item = (K, V)>,
) -> Result<bool>
where
    K: AsRef<str>,
    V: AsRef<str>,
{
    let requested = vars
        .into_iter()
        .any(|(name, value)| name.as_ref() == UPDATE_VAR && value.as_ref() == "1");
    if requested {
        Baseline::from_result(result).save(path)?;
    }
    Ok(requested)
}

/// One metric of one entry, against the baseline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MetricChange {
    /// The entry: its scenario.
    pub entry: String,
    /// The metric.
    pub metric: String,
    /// The baseline's median.
    pub baseline: i64,
    /// The run's median.
    pub current: i64,
    /// `current − baseline`.
    pub change: i64,
    /// How much worse it could have been and passed, in its units.
    pub allowance: i64,
    /// The spec it was held to.
    pub spec: MetricSpec,
    /// What it came to.
    pub verdict: Verdict,
}

/// What a [`Gate`] found. See [the rules](self#the-rules).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GateReport {
    /// Whether the run passes: no violation, no regression and, unless
    /// that is allowed, nothing stale.
    pub passed: bool,
    /// The suite.
    pub suite: String,
    /// The violations of the invariants the run found.
    pub violations: u64,
    /// Metrics worse than the baseline by more than their tolerance.
    pub regressions: Vec<MetricChange>,
    /// Metrics better by more than their tolerance.
    pub improvements: Vec<MetricChange>,
    /// Metrics within their tolerance.
    pub unchanged: Vec<MetricChange>,
    /// Metrics one has and the other has not: `entry: metric (…)`.
    pub missing: Vec<String>,
    /// Why the run is not the experiment the baseline recorded, if it
    /// is not.
    pub stale: Vec<String>,
    /// Whether a stale run was allowed to pass.
    pub allow_stale: bool,
}

impl GateReport {
    /// Every metric compared, in the order of entries and names.
    #[must_use]
    pub fn changes(&self) -> Vec<&MetricChange> {
        let mut all: Vec<&MetricChange> = self
            .regressions
            .iter()
            .chain(&self.improvements)
            .chain(&self.unchanged)
            .collect();
        all.sort_by(|a, b| (&a.entry, &a.metric).cmp(&(&b.entry, &b.metric)));
        all
    }

    /// The report as Markdown, for a comment on a pull request: the
    /// verdict, what failed, and a table of every metric compared —
    /// its baseline, its value now, the change, and the verdict.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let mark = if self.passed {
            "✅ passed"
        } else {
            "❌ failed"
        };
        let _ = writeln!(out, "## Regression gate: {} — {mark}\n", self.suite);
        let _ = writeln!(
            out,
            "{} regressions, {} improvements, {} unchanged; {} invariant violations.\n",
            self.regressions.len(),
            self.improvements.len(),
            self.unchanged.len(),
            self.violations,
        );
        if self.violations > 0 {
            let _ = writeln!(
                out,
                "**{} invariant violations**: a run that breaks an invariant fails, whatever \
                 its metrics.\n",
                self.violations
            );
        }
        if !self.stale.is_empty() {
            let allowed = if self.allow_stale {
                "allowed, and compared all the same"
            } else {
                "this fails: the baseline is of another experiment"
            };
            let _ = writeln!(out, "**Stale baseline** ({allowed}):\n");
            for why in &self.stale {
                let _ = writeln!(out, "- {why}");
            }
            let _ = writeln!(out);
        }
        let _ = writeln!(
            out,
            "| Entry | Metric | Baseline | Current | Change | Tolerance | Verdict |\n\
             | --- | --- | ---: | ---: | ---: | --- | --- |"
        );
        for change in self.changes() {
            let relative = if change.baseline == 0 {
                String::new()
            } else {
                let bp = i128::from(change.change) * FULL_BP / i128::from(change.baseline).abs();
                let sign = if bp > 0 {
                    "+"
                } else if bp < 0 {
                    "-"
                } else {
                    ""
                };
                let size = u64::try_from(bp.unsigned_abs()).unwrap_or(u64::MAX);
                format!(" ({sign}{} %)", topsched_simulator::report::fixed(size, 2))
            };
            let verdict = match change.verdict {
                Verdict::Regression => "❌ regression",
                Verdict::Improvement => "✅ improvement",
                Verdict::Unchanged => "unchanged",
            };
            let _ = writeln!(
                out,
                "| {} | `{}` | {} | {} | {}{relative} | {} | {verdict} |",
                change.entry,
                change.metric,
                shown(&change.metric, change.baseline),
                shown(&change.metric, change.current),
                shown_change(&change.metric, change.change),
                change.spec.tolerance.describe(),
            );
        }
        if !self.missing.is_empty() {
            let _ = writeln!(out, "\nNot compared, being in one and not the other:\n");
            for missing in &self.missing {
                let _ = writeln!(out, "- {missing}");
            }
        }
        out
    }
}

/// Holds suite results against a baseline. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gate {
    specs: Vec<MetricSpec>,
    allow_stale: bool,
}

impl Default for Gate {
    /// A gate with the [default specs](MetricSpec::defaults), that
    /// fails a stale run.
    fn default() -> Self {
        Self::new(MetricSpec::defaults())
    }
}

impl Gate {
    /// A gate that holds the metrics `specs` name, and fails a stale
    /// run. Where two specs cover one metric, the first is taken.
    #[must_use]
    pub fn new(specs: Vec<MetricSpec>) -> Self {
        Self {
            specs,
            allow_stale: false,
        }
    }

    /// The gate, letting a stale run pass — or not — on its metrics.
    #[must_use]
    pub fn allow_stale(mut self, allow: bool) -> Self {
        self.allow_stale = allow;
        self
    }

    /// The specs it holds metrics to.
    #[must_use]
    pub fn specs(&self) -> &[MetricSpec] {
        &self.specs
    }

    /// The spec `metric` is held to, if one covers it.
    #[must_use]
    pub fn spec_of(&self, metric: &str) -> Option<&MetricSpec> {
        self.specs.iter().find(|spec| spec.covers(metric))
    }

    /// Holds `result` against `baseline`. See [the rules](self#the-rules).
    #[must_use]
    pub fn check(&self, result: &SuiteResult, baseline: &Baseline) -> GateReport {
        let mut stale = Vec::new();
        if result.suite != baseline.suite {
            stale.push(format!(
                "the run is of suite {:?}, and the baseline of {:?}",
                result.suite, baseline.suite
            ));
        }
        let policy = result.policy_fingerprint();
        if policy != baseline.policy_fingerprint {
            stale.push(format!(
                "the policy is {policy}, and the baseline's was {}",
                baseline.policy_fingerprint
            ));
        }
        let ran: BTreeSet<&String> = result.entries.iter().map(|entry| &entry.scenario).collect();
        for name in baseline.entries.keys().filter(|name| !ran.contains(name)) {
            stale.push(format!("entry {name} is in the baseline and was not run"));
        }

        let (mut regressions, mut improvements, mut unchanged, mut missing) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for entry in &result.entries {
            let name = &entry.scenario;
            let Some(recorded) = baseline.entries.get(name) else {
                stale.push(format!("entry {name} was run and is not in the baseline"));
                continue;
            };
            let fingerprint = entry.fingerprint();
            match baseline.fingerprints.get(name) {
                Some(kept) if *kept == fingerprint => {}
                Some(kept) => stale.push(format!(
                    "entry {name} has fingerprint {fingerprint}, and the baseline's was {kept}: \
                     another scenario, other seeds or other overrides"
                )),
                None => stale.push(format!("entry {name} has no fingerprint in the baseline")),
            }
            let metrics: BTreeSet<&String> = entry.metrics.keys().chain(recorded.keys()).collect();
            for metric in metrics {
                let Some(spec) = self.spec_of(metric) else {
                    continue;
                };
                let (Some(current), Some(kept)) = (
                    entry.metrics.get(metric).map(|s| s.median),
                    recorded.get(metric),
                ) else {
                    let which = if recorded.contains_key(metric) {
                        "in the baseline, not in this run"
                    } else {
                        "in this run, not in the baseline"
                    };
                    missing.push(format!("{name}: {metric} ({which})"));
                    continue;
                };
                let verdict = spec.judge(*kept, current);
                let change = MetricChange {
                    entry: name.clone(),
                    metric: metric.clone(),
                    baseline: *kept,
                    current,
                    change: current.saturating_sub(*kept),
                    allowance: spec.tolerance.allowance(*kept),
                    spec: spec.clone(),
                    verdict,
                };
                match verdict {
                    Verdict::Regression => regressions.push(change),
                    Verdict::Improvement => improvements.push(change),
                    Verdict::Unchanged => unchanged.push(change),
                }
            }
        }
        let violations = result.violations();
        let passed =
            violations == 0 && regressions.is_empty() && (stale.is_empty() || self.allow_stale);
        GateReport {
            passed,
            suite: result.suite.clone(),
            violations,
            regressions,
            improvements,
            unchanged,
            missing,
            stale,
            allow_stale: self.allow_stale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relative_allowance_is_rounded_down_and_held_exactly() {
        let ten_percent = Tolerance::RelativeBp(1_000);
        assert_eq!(ten_percent.allowance(1_000), 100);
        assert_eq!(ten_percent.allowance(1_005), 100);
        assert_eq!(ten_percent.allowance(-1_000), 100);
        assert_eq!(ten_percent.allowance(0), 0);
        // 100.5 allowed of 1 005: 100 passes, 101 does not.
        assert!(!ten_percent.exceeded(1_005, 100));
        assert!(ten_percent.exceeded(1_005, 101));
        assert_eq!(Tolerance::AbsoluteBp(7).allowance(123), 7);
        assert_eq!(Tolerance::AbsoluteMs(u64::MAX).allowance(1), i64::MAX);
    }

    #[test]
    fn a_spec_covers_its_metric_and_the_metrics_of_its_classes() {
        let spec = MetricSpec::new(
            "wait_p99_ms",
            Direction::LowerIsBetter,
            Tolerance::RelativeBp(1),
        );
        assert!(spec.covers("wait_p99_ms"));
        assert!(spec.covers("wait_p99_ms.high"));
        assert!(!spec.covers("wait_p99_ms_total"));
        assert!(!spec.covers("wait_p50_ms.high"));
    }
}
