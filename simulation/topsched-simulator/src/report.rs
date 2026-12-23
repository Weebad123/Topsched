//! Reports: what a run came to, written for people and for programs.
//!
//! A [`SimReport`] is a [`SimResult`] with the [`Scenario`] it is of,
//! and writes it three ways:
//!
//! | Output | What it is |
//! | --- | --- |
//! | [`to_json`](SimReport::to_json) | Canonical JSON — compact, keys sorted — with two sections: `deterministic`, which is everything that follows from the scenario and is the same, byte for byte, in every run of it; and `perf`, the wall-clock times, which are not. |
//! | [`to_markdown`](SimReport::to_markdown) | The scenario, its seed and fingerprints, the command that runs it again, a table of the summary, the counts and the violations. |
//! | [`to_csv_series`](SimReport::to_csv_series) | The samples of the cluster, one row a sample. |
//!
//! [`write_all`](SimReport::write_all) writes them to a directory, with
//! the event log and the [replay file](crate::replay::ReplayFile) of
//! the run beside them.
//!
//! # Numbers
//!
//! Nothing here is a floating-point number: the metrics are integers,
//! and they are printed as the decimals they stand for by moving the
//! point. Basis points become a percentage with two decimals, `7123`
//! is `71.23 %`; milliseconds become seconds with three, `61250` is
//! `61.250 s`; thousandths of a GPU-hour become GPU-hours with three.
//! So a report is the same on every machine, to the last digit.
//!
//! ```
//! use topsched_simulator::report::{fixed, percent, seconds};
//!
//! assert_eq!(fixed(61_250, 3), "61.250");
//! assert_eq!(fixed(7, 2), "0.07");
//! assert_eq!(percent(7_123), "71.23 %");
//! assert_eq!(seconds(61_250), "61.250 s");
//! ```

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use topsched_testkit::invariants::canonical_json;
use topsched_testkit::seed::SEED_ENV;

use crate::replay::{digest, hex64, ReplayFile, EVENTS_FILE};
use crate::runner::SimResult;
use crate::scenario::Scenario;
use crate::{Result, SimError};

/// The name of the example that runs a scenario file, and that the
/// command of a report names.
pub const RUN_EXAMPLE: &str = "simulate";

/// `value`, an integer that stands for a number with `decimals`
/// decimals, written as that number: the point moved, nothing rounded.
#[must_use]
pub fn fixed(value: u64, decimals: u32) -> String {
    if decimals == 0 {
        return value.to_string();
    }
    let scale = 10_u64.saturating_pow(decimals);
    format!(
        "{}.{:0width$}",
        value / scale,
        value % scale,
        width = decimals as usize
    )
}

/// Basis points as a percentage with two decimals.
#[must_use]
pub fn percent(bp: u64) -> String {
    format!("{} %", fixed(bp, 2))
}

/// Milliseconds as seconds with three decimals.
#[must_use]
pub fn seconds(ms: u64) -> String {
    format!("{} s", fixed(ms, 3))
}

/// A whole number with its thousands set apart: `20 480`.
#[must_use]
pub fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(digit);
    }
    out
}

/// The mean of `values`, rounded down; 0 of none.
fn mean(values: impl Iterator<Item = u64>) -> u64 {
    let (sum, count) = values.fold((0_u128, 0_u128), |(sum, count), value| {
        (sum + u128::from(value), count + 1)
    });
    sum.checked_div(count)
        .map_or(0, |mean| u64::try_from(mean).unwrap_or(u64::MAX))
}

/// A cell of a Markdown table: what would end the cell or the row is
/// taken out of it.
fn cell(text: &str) -> String {
    text.replace('|', "\\|").replace(['\n', '\r'], " ")
}

/// A field of a CSV row: quoted if it holds what would end it.
fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

/// A run and its scenario, to be written. See the
/// [module documentation](self).
#[derive(Clone, Copy, Debug)]
pub struct SimReport<'a> {
    result: &'a SimResult,
    scenario: &'a Scenario,
}

impl<'a> SimReport<'a> {
    /// The report of `result`, a run of `scenario`.
    #[must_use]
    pub fn from(result: &'a SimResult, scenario: &'a Scenario) -> Self {
        Self { result, scenario }
    }

    /// The run.
    #[must_use]
    pub fn result(&self) -> &'a SimResult {
        self.result
    }

    /// The command that runs the scenario again with the seed of this
    /// run, in the manner of the testkit's
    /// [`ReproLine`](topsched_testkit::ReproLine): the seed in
    /// `TOPSCHED_SEED`, and the example that runs a scenario file, on
    /// the file the scenario was loaded from. A scenario that was not
    /// loaded from a file has `<scenario.yaml>` in its place.
    #[must_use]
    pub fn repro_line(&self) -> String {
        let file = self.scenario.source().map_or_else(
            || "<scenario.yaml>".to_owned(),
            |path| path.display().to_string(),
        );
        format!(
            "{SEED_ENV}={} cargo run --release -p topsched-simulator --example {RUN_EXAMPLE} -- {file}",
            self.result.seed
        )
    }

    /// The mean fragmentation over the samples, for groups of 8 and of
    /// 72, in basis points.
    fn fragmentation_bp(&self) -> (u64, u64) {
        let series = &self.result.series;
        (
            mean(series.iter().map(|s| u64::from(s.fragmentation_bp_8))),
            mean(series.iter().map(|s| u64::from(s.fragmentation_bp_72))),
        )
    }

    /// The part of the report that follows from the scenario alone.
    fn deterministic(&self) -> Value {
        let result = self.result;
        let (frag_8, frag_72) = self.fragmentation_bp();
        json!({
            "scenario": {
                "name": self.scenario.name,
                "description": self.scenario.description,
                "fingerprint": hex64::text(result.scenario_fingerprint),
                "horizon_ms": self.scenario.horizon_ms,
            },
            "seed": result.seed,
            "policy_fingerprint": hex64::text(result.policy_fingerprint),
            "repro": self.repro_line(),
            "end_ms": result.end_ms,
            "stop": result.stop,
            "event_count": result.event_count,
            "steps": result.steps,
            "cycles_passed_over": result.cycles_passed_over,
            "summary": result.summary,
            "mean_fragmentation_bp": { "groups_of_8": frag_8, "groups_of_72": frag_72 },
            "series": result.series,
            "outcomes": result.outcomes,
            "violations": result.violations,
            "event_log": {
                "entries": result.event_log.len(),
                "digest": hex64::text(digest(result.event_log.entries())),
            },
            "checkpoints": result.checkpoints.len(),
        })
    }

    /// The report as canonical JSON, on one line: an object with
    /// `deterministic` — everything that follows from the scenario —
    /// and `perf`, the wall-clock times of this run.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut text = canonical_json(&json!({
            "deterministic": self.deterministic(),
            "perf": self.result.perf,
        }));
        text.push('\n');
        text
    }

    /// The `deterministic` section of [`to_json`](Self::to_json) on
    /// its own, as canonical JSON: what two runs of one scenario have
    /// byte for byte in common.
    #[must_use]
    pub fn deterministic_json(&self) -> String {
        canonical_json(&self.deterministic())
    }

    /// The report as Markdown.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let result = self.result;
        let summary = &result.summary;
        let counters = &summary.counters;
        let mut out = String::new();
        // Writing to a `String` does not fail.
        let _ = writeln!(out, "# Simulation report: {}\n", self.scenario.name);
        if !self.scenario.description.trim().is_empty() {
            let _ = writeln!(out, "{}\n", self.scenario.description.trim());
        }

        let mut table = |title: &str, rows: &[(String, String)]| {
            let _ = writeln!(out, "## {title}\n");
            let _ = writeln!(out, "| | |\n| --- | ---: |");
            for (name, value) in rows {
                let _ = writeln!(out, "| {} | {} |", cell(name), cell(value));
            }
            let _ = writeln!(out);
        };

        table(
            "The run",
            &[
                (
                    "Scenario fingerprint".into(),
                    format!("`{}`", hex64::text(result.scenario_fingerprint)),
                ),
                ("Seed".into(), format!("`{}`", result.seed)),
                (
                    "Policy fingerprint".into(),
                    format!("`{}`", hex64::text(result.policy_fingerprint)),
                ),
                ("Virtual time".into(), seconds(result.end_ms)),
                ("Stopped by".into(), result.stop.as_str().into()),
                ("Events".into(), grouped(result.event_count)),
                ("Engine steps".into(), grouped(result.steps)),
                ("Cycles run".into(), grouped(counters.cycles)),
                (
                    "Cycles passed over".into(),
                    grouped(result.cycles_passed_over),
                ),
            ],
        );

        let mut rows: Vec<(String, String)> = vec![
            (
                "Utilisation".into(),
                percent(u64::from(summary.utilisation_bp)),
            ),
            ("Goodput".into(), percent(u64::from(summary.goodput_bp))),
        ];
        for (class, wait) in &summary.wait_ms {
            rows.push((format!("Wait p50, class {class}"), seconds(wait.p50)));
            rows.push((format!("Wait p99, class {class}"), seconds(wait.p99)));
        }
        for (class, wait) in &summary.censored_wait_ms {
            rows.push((
                format!("Wait p99 with those still waiting, class {class}"),
                seconds(wait.p99),
            ));
        }
        let (frag_8, frag_72) = self.fragmentation_bp();
        rows.extend([
            ("JCT p50".into(), seconds(summary.completion_ms.p50)),
            ("JCT p99".into(), seconds(summary.completion_ms.p99)),
            ("Mean slowdown".into(), percent(summary.mean_slowdown_bp)),
            (
                "Mean switch hops per placement".into(),
                fixed(summary.mean_hops_milli, 3),
            ),
            (
                "Fragmentation, groups of 8 (mean of samples)".into(),
                percent(frag_8),
            ),
            (
                "Fragmentation, groups of 72 (mean of samples)".into(),
                percent(frag_72),
            ),
        ]);
        for (cause, lost) in &summary.lost_gpu_hours_milli {
            rows.push((format!("Lost GPU-hours, {cause}"), fixed(*lost, 3)));
        }
        if summary.lost_gpu_hours_milli.is_empty() {
            rows.push(("Lost GPU-hours".into(), fixed(0, 3)));
        }
        rows.extend([
            (
                "Fairness (Jain)".into(),
                percent(u64::from(summary.fairness_bp)),
            ),
            (
                "Inference availability".into(),
                percent(u64::from(summary.inference_availability_bp)),
            ),
        ]);
        table("Summary", &rows);

        let mut rows: Vec<(String, String)> = [
            ("Workloads handed in", counters.submitted),
            ("Workloads refused", counters.rejected),
            ("Workloads completed", counters.completed),
            ("Placements", counters.placements),
            ("Backfills", counters.backfills),
            ("Rollbacks", counters.rollbacks),
            ("Reservations", counters.reservations),
            ("Preemptions planned", counters.preemptions_planned),
            ("Preemptions executed", counters.preemptions_executed),
            ("Spare swaps", counters.spare_swaps),
            ("Resizes", counters.resizes),
            ("Invariant checks", counters.invariant_checks),
            ("Warnings", counters.warnings),
        ]
        .into_iter()
        .map(|(name, count)| (name.to_owned(), grouped(count)))
        .collect();
        for (cause, count) in &counters.failures {
            rows.push((format!("Job failures, {cause}"), grouped(*count)));
        }
        for (kind, count) in &counters.faults {
            rows.push((format!("Faults, {kind}"), grouped(*count)));
        }
        table("Counts", &rows);

        let _ = writeln!(out, "## To run it again\n");
        let _ = writeln!(out, "```text\n{}\n```\n", self.repro_line());

        let _ = writeln!(out, "## Violations\n");
        if result.violations.is_empty() {
            let _ = writeln!(out, "None.\n");
        } else {
            for violation in &result.violations {
                let _ = writeln!(out, "- {}", cell(&violation.to_string()));
            }
            let _ = writeln!(out);
        }

        let perf = &result.perf;
        let _ = writeln!(out, "## Wall-clock time\n");
        let _ = writeln!(
            out,
            "Of this run on this machine; it is no part of what the scenario determines.\n"
        );
        let _ = writeln!(out, "| | |\n| --- | ---: |");
        for (name, value) in [
            ("Building the world", seconds(perf.build_ms)),
            ("Running", seconds(perf.wall_ms)),
            ("Events per second", grouped(perf.events_per_sec)),
            (
                "Engine wake-up, p50",
                format!("{} ms", fixed(perf.step_p50_us, 3)),
            ),
            (
                "Engine wake-up, p99",
                format!("{} ms", fixed(perf.step_p99_us, 3)),
            ),
        ] {
            let _ = writeln!(out, "| {name} | {value} |");
        }
        out
    }

    /// The samples as CSV: a header, and one row a sample. The columns
    /// are the fields of a [`Sample`](crate::metrics::Sample); the
    /// workloads that wait are there in total, `pending`, and class by
    /// class, `pending_<class>`, for every class that waits in any
    /// sample.
    #[must_use]
    pub fn to_csv_series(&self) -> String {
        let series = &self.result.series;
        let classes: BTreeSet<&str> = series
            .iter()
            .flat_map(|sample| sample.pending.keys().map(String::as_str))
            .collect();
        let mut out = String::from(
            "at_ms,gpus_total,gpus_healthy,gpus_allocated,gpus_running,gpus_idle_allocated,pending",
        );
        for class in &classes {
            let _ = write!(out, ",{}", csv_field(&format!("pending_{class}")));
        }
        out.push_str(",fragmentation_bp_8,fragmentation_bp_72,largest_gang_8,largest_gang_72\n");
        for sample in series {
            let _ = write!(
                out,
                "{},{},{},{},{},{},{}",
                sample.at_ms,
                sample.gpus_total,
                sample.gpus_healthy,
                sample.gpus_allocated,
                sample.gpus_running,
                sample.gpus_idle_allocated,
                sample.pending.values().map(|n| u64::from(*n)).sum::<u64>(),
            );
            for class in &classes {
                let _ = write!(out, ",{}", sample.pending.get(*class).copied().unwrap_or(0));
            }
            let _ = writeln!(
                out,
                ",{},{},{},{}",
                sample.fragmentation_bp_8,
                sample.fragmentation_bp_72,
                sample.largest_gang_8,
                sample.largest_gang_72,
            );
        }
        out
    }

    /// Writes the report to the directory `dir`, which is made if it
    /// is not there: `report.json`, `report.md`, `series.csv`,
    /// `events.jsonl` — the event log, one entry a line — and
    /// `replay.json`, the [replay file](ReplayFile) of the run, which
    /// finds the log beside it. Returns the files written.
    ///
    /// # Errors
    ///
    /// [`SimError::Io`] if the directory cannot be made or a file
    /// cannot be written; as [`ReplayFile::new`] if the result is not
    /// of the scenario.
    pub fn write_all(&self, dir: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
        let dir = dir.as_ref();
        let failed = |path: &Path, error: std::io::Error| {
            SimError::Io(format!("{}: {error}", path.display()))
        };
        std::fs::create_dir_all(dir).map_err(|error| failed(dir, error))?;
        let replay = ReplayFile::new(self.scenario, self.result)?;
        let files = [
            ("report.json", self.to_json()),
            ("report.md", self.to_markdown()),
            ("series.csv", self.to_csv_series()),
            (EVENTS_FILE, self.result.event_log.to_json_lines()),
            ("replay.json", replay.to_json()),
        ];
        let mut written = Vec::with_capacity(files.len());
        for (name, text) in files {
            let path = dir.join(name);
            std::fs::write(&path, text).map_err(|error| failed(&path, error))?;
            written.push(path);
        }
        Ok(written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_are_printed_as_the_decimals_they_stand_for() {
        for (value, decimals, text) in [
            (0, 0, "0"),
            (42, 0, "42"),
            (0, 2, "0.00"),
            (7, 2, "0.07"),
            (70, 2, "0.70"),
            (10_000, 2, "100.00"),
            (7_123, 2, "71.23"),
            (61_250, 3, "61.250"),
            (999, 3, "0.999"),
            (1_000, 3, "1.000"),
            (u64::MAX, 3, "18446744073709551.615"),
        ] {
            assert_eq!(fixed(value, decimals), text);
        }
        assert_eq!(percent(0), "0.00 %");
        assert_eq!(percent(9_999), "99.99 %");
        assert_eq!(percent(12_345), "123.45 %");
        assert_eq!(seconds(1), "0.001 s");
        assert_eq!(seconds(86_400_000), "86400.000 s");
    }

    #[test]
    fn thousands_are_set_apart() {
        for (value, text) in [
            (0, "0"),
            (999, "999"),
            (1_000, "1 000"),
            (20_480, "20 480"),
            (1_234_567, "1 234 567"),
            (100_000_000, "100 000 000"),
        ] {
            assert_eq!(grouped(value), text);
        }
    }

    #[test]
    fn a_mean_is_of_integers_and_rounds_down() {
        assert_eq!(mean([].into_iter()), 0);
        assert_eq!(mean([10].into_iter()), 10);
        assert_eq!(mean([1, 2].into_iter()), 1);
        assert_eq!(mean([u64::MAX, u64::MAX].into_iter()), u64::MAX);
    }

    #[test]
    fn cells_and_fields_cannot_break_their_table() {
        assert_eq!(cell("a|b\nc"), "a\\|b c");
        assert_eq!(csv_field("plain"), "plain");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
    }
}
