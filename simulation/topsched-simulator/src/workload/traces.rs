//! Workloads read from a trace.
//!
//! A trace is a record of what was handed in to a cluster: when, how
//! many GPUs, for how long. [`import`] reads one and makes of every
//! record a [`Workload`] the scheduler takes, with the time it
//! arrives.
//!
//! # The native format
//!
//! JSON Lines: one [`TraceRecord`] a line.
//!
//! ```text
//! {"submit_ms": 0, "kind": "training", "gpus": 16, "runtime_ms": 7200000}
//! {"submit_ms": 4000, "kind": "inference", "gpus": 8, "runtime_ms": 86400000, "replicas": 2, "queue": "platform"}
//! ```
//!
//! # CSV
//!
//! Anything else is read as CSV through a [`CsvMapping`], which says
//! which column is which: by number, from 0, or by its name in the
//! header. Fields may be quoted, and a quoted field may hold the
//! delimiter, line breaks, and quotes written twice. Times are whole
//! or decimal numbers, in milliseconds or seconds.
//!
//! The public GPU-cluster traces are imported this way: write a
//! mapping for the file's columns. No trace's layout is built in. The
//! two below are **examples only — verify against the dataset's
//! README** before use: column names and units differ between releases
//! of a trace, and a wrong column gives a workload that looks right.
//!
//! A table in the style of Alibaba's PAI GPU trace, where tasks have a
//! start and an end in seconds and ask for GPUs in hundredths
//! (*verify against the dataset's README*):
//!
//! ```yaml
//! format:
//!   csv:
//!     has_header: true
//!     submit_col: start_time     # verify: the trace may have no submit time
//!     submit_unit: s
//!     gpus_col: plan_gpu         # verify: hundredths of a GPU, per instance
//!     gpus_divisor: 100
//!     start_col: start_time
//!     end_col: end_time
//!     runtime_unit: s
//!     default_queue: research-batch
//!     min_gpus: 1
//! ```
//!
//! A job log in the style of Microsoft's Philly trace, flattened to
//! one job a line first — it is published as JSON — with the columns
//! by position (*verify against the dataset's README*):
//!
//! ```yaml
//! format:
//!   csv:
//!     has_header: false
//!     submit_col: 1              # verify: seconds since the trace began
//!     submit_unit: s
//!     gpus_col: 4
//!     runtime_col: 5
//!     runtime_unit: s
//!     queue_col: 2               # verify: the virtual cluster, if your queues are named after it
//!     default_queue: platform
//! ```
//!
//! # What import does
//!
//! 1. Reads record by record. A record that cannot be read is an
//!    error with its line, [`SimError::Trace`]; nothing is imported.
//! 2. Drops the records that ask for no GPUs or run for no time, those
//!    below the mapping's `min_gpus`, and those that ask for more GPUs
//!    than a workload of the tenancy may, counting each.
//! 3. Puts the rest in the order of their submission, the first at
//!    time 0, and divides the times by the speed asked for.
//! 4. Keeps the first `limit` of them.
//! 5. Makes each a workload, with the testkit's
//!    [`shape_for`] and the runtime's
//!    [`WorkloadFactory`]: its expected runtime is the trace's, and
//!    its ID is `t-{line}`, the line of the file it was read from.
//!
//! [`ImportStats`] says how many records were read, dropped for which
//! reason, and kept.

use std::io::BufRead;
use std::path::Path;

use serde::{Deserialize, Serialize};

use topsched_core::model::constraints::SparePolicy;
use topsched_core::model::ids::{DurationMs, Timestamp, WorkloadId};
use topsched_core::model::shape::ParallelismShape;
use topsched_core::model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_runtime::embedded::SteppedRuntime;
use topsched_runtime::testing::WorkloadFactory;
use topsched_testkit::gen::{comm_profile_for, shape_for};
use topsched_testkit::strategies::TenancyCtx;
use topsched_testkit::Rng;

use crate::scenario::TimedWorkload;
use crate::{Result, SimError};

/// All of something, in basis points: a trace at the speed it was
/// recorded at.
const REAL_SPEED_BP: u32 = 10_000;

/// How long an imported workload has to checkpoint when it is told to
/// stop: the testkit's generated workloads have the same.
const CHECKPOINT_GRACE: DurationMs = DurationMs::from_millis(60_000);

// ---------------------------------------------------------------------
// Formats
// ---------------------------------------------------------------------

/// One record of the native format: one workload that was handed in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceRecord {
    /// When it was handed in, in milliseconds on the trace's own
    /// clock.
    pub submit_ms: u64,
    /// What kind of workload it is.
    pub kind: WorkloadKind,
    /// The GPUs it asks for, all together.
    pub gpus: u32,
    /// How long it runs.
    pub runtime_ms: u64,
    /// The queue it goes to. Default the tenancy's first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue: Option<String>,
    /// Its priority class. Default `normal` if its queue allows that,
    /// and the queue's first class if not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<String>,
    /// The GPUs of one tensor-parallel group, which is one worker of a
    /// gang or one replica of a service: it divides `gpus` and fits an
    /// NVLink domain. Default: for a gang, as [`shape_for`] cuts it;
    /// for a service, the largest power of two that divides `gpus`,
    /// eight at most.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tp: Option<u32>,
    /// The workers of a gang or the replicas of a service: it divides
    /// `gpus`. Default `gpus / tp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replicas: Option<u32>,
    /// What the trace calls the workload: kept for looking a record
    /// up, and not used. The workload's ID is `t-{line}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

/// How a trace is written.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
// A scenario holds one format: the size of a mapping is of no account.
#[allow(clippy::large_enum_variant)]
pub enum TraceFormat {
    /// JSON Lines, a [`TraceRecord`] a line: `native_jsonl`.
    NativeJsonl,
    /// Comma-separated values, read through a mapping:
    /// `{ csv: { ... } }`.
    Csv(CsvMapping),
}

/// A column of a CSV file: its number, from 0, or its name in the
/// header.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Column {
    /// The column's number, from 0.
    Index(usize),
    /// The column's name in the header line.
    Name(String),
}

impl From<usize> for Column {
    fn from(index: usize) -> Self {
        Self::Index(index)
    }
}

impl From<&str> for Column {
    fn from(name: &str) -> Self {
        Self::Name(name.to_owned())
    }
}

impl std::fmt::Display for Column {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Index(index) => write!(f, "column {index}"),
            Self::Name(name) => write!(f, "column {name:?}"),
        }
    }
}

/// The unit a column of times is in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeUnit {
    /// Milliseconds.
    #[default]
    Ms,
    /// Seconds; decimals are read down to the millisecond.
    S,
}

/// Which column of a CSV file is which. See the
/// [module documentation](self#csv).
///
/// How long a job runs is in `runtime_col`, or is the time from
/// `start_col` to `end_col`: one of the two ways must be given.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CsvMapping {
    /// Whether the first line names the columns. Default true.
    #[serde(default = "yes")]
    pub has_header: bool,
    /// What separates two fields. Default a comma.
    #[serde(default = "comma")]
    pub delimiter: char,
    /// When the job was handed in.
    pub submit_col: Column,
    /// The unit of `submit_col`. Default milliseconds.
    #[serde(default)]
    pub submit_unit: TimeUnit,
    /// The GPUs the job asks for. An empty field is none.
    pub gpus_col: Column,
    /// What one GPU is in `gpus_col`: 100 for a column in hundredths
    /// of a GPU. A job is given whole GPUs, rounded up. Default 1.
    #[serde(default = "one")]
    pub gpus_divisor: u32,
    /// How long the job ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_col: Option<Column>,
    /// When the job began to run, where there is no `runtime_col`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_col: Option<Column>,
    /// When the job stopped running, where there is no `runtime_col`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_col: Option<Column>,
    /// The unit of `runtime_col`, or of `start_col` and `end_col`.
    /// Default milliseconds.
    #[serde(default)]
    pub runtime_unit: TimeUnit,
    /// The kind of workload: `training`, `inference`, `batch` or
    /// `interactive`, in any case. Without the column, and for an
    /// empty field, training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind_col: Option<Column>,
    /// The queue the job goes to. Without the column, and for an empty
    /// field, `default_queue`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_col: Option<Column>,
    /// The queue of a job that names none. Default the tenancy's
    /// first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_queue: Option<String>,
    /// The priority class of every job. Default `normal` if the job's
    /// queue allows that, and the queue's first class if not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_priority: Option<String>,
    /// Jobs that ask for fewer GPUs are left out. Default 1.
    #[serde(default = "one")]
    pub min_gpus: u32,
}

fn yes() -> bool {
    true
}

fn comma() -> char {
    ','
}

fn one() -> u32 {
    1
}

impl CsvMapping {
    /// A mapping with the defaults: a header, commas, milliseconds,
    /// the job's runtime in `runtime_col`.
    #[must_use]
    pub fn new(
        submit_col: impl Into<Column>,
        gpus_col: impl Into<Column>,
        runtime_col: impl Into<Column>,
    ) -> Self {
        Self {
            has_header: true,
            delimiter: ',',
            submit_col: submit_col.into(),
            submit_unit: TimeUnit::Ms,
            gpus_col: gpus_col.into(),
            gpus_divisor: 1,
            runtime_col: Some(runtime_col.into()),
            start_col: None,
            end_col: None,
            runtime_unit: TimeUnit::Ms,
            kind_col: None,
            queue_col: None,
            default_queue: None,
            default_priority: None,
            min_gpus: 1,
        }
    }

    /// The columns the mapping names, each with its field's name.
    fn columns(&self) -> Vec<(&'static str, &Column)> {
        [
            ("submit_col", Some(&self.submit_col)),
            ("gpus_col", Some(&self.gpus_col)),
            ("runtime_col", self.runtime_col.as_ref()),
            ("start_col", self.start_col.as_ref()),
            ("end_col", self.end_col.as_ref()),
            ("kind_col", self.kind_col.as_ref()),
            ("queue_col", self.queue_col.as_ref()),
        ]
        .into_iter()
        .filter_map(|(field, column)| Some((field, column?)))
        .collect()
    }

    /// What is wrong with the mapping: each a [`SimError::Scenario`]
    /// whose path is the field's name.
    #[must_use]
    pub fn problems(&self) -> Vec<SimError> {
        let mut found = Vec::new();
        if matches!(self.delimiter, '"' | '\n' | '\r') {
            found.push(SimError::scenario(
                "delimiter",
                "a quote or a line break cannot separate fields",
            ));
        }
        if self.gpus_divisor == 0 {
            found.push(SimError::scenario("gpus_divisor", "must be above zero"));
        }
        match (&self.runtime_col, &self.start_col, &self.end_col) {
            (Some(_), None, None) | (None, Some(_), Some(_)) => {}
            (Some(_), _, _) => found.push(SimError::scenario(
                "runtime_col",
                "give the runtime, or a start and an end, not both",
            )),
            (None, Some(_), None) => found.push(SimError::scenario(
                "end_col",
                "a start needs an end to make a runtime",
            )),
            (None, None, Some(_)) => found.push(SimError::scenario(
                "start_col",
                "an end needs a start to make a runtime",
            )),
            (None, None, None) => found.push(SimError::scenario(
                "runtime_col",
                "give the runtime, or a start and an end",
            )),
        }
        if !self.has_header {
            for (field, column) in self.columns() {
                if let Column::Name(name) = column {
                    found.push(SimError::scenario(
                        field,
                        format!("names the column {name:?}, and the file has no header"),
                    ));
                }
            }
        }
        found
    }
}

// ---------------------------------------------------------------------
// Options and what comes back
// ---------------------------------------------------------------------

/// How a trace is fitted to a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImportOptions {
    /// How fast the trace's clock runs, in basis points of the speed
    /// it was recorded at: at 20 000 the workloads arrive twice as
    /// close together. Their runtimes are as recorded. Above zero.
    pub time_scale_bp: u32,
    /// The most workloads to keep: the first so many, by when they
    /// were handed in. `None` for all.
    pub limit: Option<u32>,
    /// When the run begins: a workload that arrives `t` milliseconds
    /// in says it was submitted at `origin + t`.
    pub origin: Timestamp,
}

impl Default for ImportOptions {
    /// The trace as recorded, all of it, in a run that begins when a
    /// stepped runtime's clock does.
    fn default() -> Self {
        Self {
            time_scale_bp: REAL_SPEED_BP,
            limit: None,
            origin: SteppedRuntime::START,
        }
    }
}

/// The records an import left out, by why.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Dropped {
    /// They ask for no GPUs.
    pub zero_gpus: u64,
    /// They run for no time, or the trace does not say how long.
    pub zero_runtime: u64,
    /// They ask for fewer GPUs than the mapping's `min_gpus`.
    pub below_min_gpus: u64,
    /// They ask for more GPUs than a workload of the tenancy may.
    pub too_large: u64,
    /// They come after the first `limit`.
    pub beyond_limit: u64,
}

impl Dropped {
    /// All of them.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.zero_gpus
            + self.zero_runtime
            + self.below_min_gpus
            + self.too_large
            + self.beyond_limit
    }
}

/// What an import read and what became of it: `read` is `kept` and
/// `dropped` together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImportStats {
    /// The records read.
    pub read: u64,
    /// Those left out.
    pub dropped: Dropped,
    /// Those made into workloads.
    pub kept: u64,
}

/// A trace, imported.
#[derive(Clone, Debug, PartialEq)]
pub struct Imported {
    /// The workloads, in the order they arrive.
    pub workloads: Vec<TimedWorkload>,
    /// What was read and what became of it.
    pub stats: ImportStats,
}

// ---------------------------------------------------------------------
// CSV
// ---------------------------------------------------------------------

/// Why a record could not be split into fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CsvError {
    /// A quoted field is still open at the end: the record may go on
    /// on the next line.
    Open,
    /// Something follows the quote that closes a field.
    AfterQuote(usize),
}

/// Splits one record into its fields. A field that begins with a quote
/// runs to the quote that closes it, with `""` for a quote in it, and
/// may hold the delimiter and line breaks; any other field runs to the
/// next delimiter, and a quote in it is a character like any other.
fn split_record(text: &str, delimiter: char) -> core::result::Result<Vec<String>, CsvError> {
    let mut fields = Vec::new();
    let mut chars = text.chars().peekable();
    loop {
        let mut field = String::new();
        if chars.peek() == Some(&'"') {
            chars.next();
            loop {
                match chars.next() {
                    None => return Err(CsvError::Open),
                    Some('"') if chars.peek() == Some(&'"') => {
                        chars.next();
                        field.push('"');
                    }
                    Some('"') => break,
                    Some(other) => field.push(other),
                }
            }
            match chars.next() {
                None => {
                    fields.push(field);
                    return Ok(fields);
                }
                Some(next) if next == delimiter => fields.push(field),
                Some(_) => return Err(CsvError::AfterQuote(fields.len())),
            }
        } else {
            loop {
                match chars.next() {
                    None => {
                        fields.push(field);
                        return Ok(fields);
                    }
                    Some(next) if next == delimiter => break,
                    Some(other) => field.push(other),
                }
            }
            fields.push(field);
        }
    }
}

/// A whole or decimal number, in thousandths: `12.5` is 12 500.
/// Digits past the third decimal are dropped. An empty text is `None`.
fn thousandths(text: &str) -> core::result::Result<Option<u64>, String> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }
    let (whole, decimals) = text.split_once('.').unwrap_or((text, ""));
    let digits = |part: &str| part.chars().all(|c| c.is_ascii_digit());
    if (whole.is_empty() && decimals.is_empty()) || !digits(whole) || !digits(decimals) {
        return Err(format!("{text:?} is not a number that is zero or above"));
    }
    let too_large = || format!("{text:?} is too large");
    let whole: u64 = if whole.is_empty() {
        0
    } else {
        whole.parse().map_err(|_| too_large())?
    };
    let mut fraction = 0;
    let mut place = 100;
    for digit in decimals.chars().take(3) {
        fraction += u64::from(digit.to_digit(10).unwrap_or(0)) * place;
        place /= 10;
    }
    whole
        .checked_mul(1_000)
        .and_then(|value| value.checked_add(fraction))
        .map(Some)
        .ok_or_else(too_large)
}

/// A time in `unit`, in milliseconds; `None` for an empty field.
fn time_ms(text: &str, unit: TimeUnit) -> core::result::Result<Option<u64>, String> {
    Ok(thousandths(text)?.map(|value| match unit {
        TimeUnit::S => value,
        TimeUnit::Ms => value / 1_000,
    }))
}

/// The kind a field names.
fn kind_of(text: &str) -> core::result::Result<WorkloadKind, String> {
    match text.trim().to_ascii_lowercase().as_str() {
        "" | "training" => Ok(WorkloadKind::Training),
        "inference" => Ok(WorkloadKind::Inference),
        "batch" => Ok(WorkloadKind::Batch),
        "interactive" => Ok(WorkloadKind::Interactive),
        other => Err(format!(
            "{other:?} is no kind of workload: training, inference, batch or interactive"
        )),
    }
}

/// The columns of a mapping, by number.
struct Resolved<'a> {
    mapping: &'a CsvMapping,
    submit: usize,
    gpus: usize,
    runtime: Option<usize>,
    start: Option<usize>,
    end: Option<usize>,
    kind: Option<usize>,
    queue: Option<usize>,
}

impl<'a> Resolved<'a> {
    fn new(
        mapping: &'a CsvMapping,
        header: Option<&[String]>,
    ) -> core::result::Result<Self, String> {
        let find = |column: &Column| -> core::result::Result<usize, String> {
            match (column, header) {
                (Column::Index(index), _) => Ok(*index),
                (Column::Name(name), Some(header)) => header
                    .iter()
                    .position(|title| title.trim() == name)
                    .ok_or_else(|| format!("the header has no column {name:?}")),
                (Column::Name(name), None) => Err(format!(
                    "the column {name:?} is named, and the file has no header"
                )),
            }
        };
        let maybe = |column: &Option<Column>| column.as_ref().map(find).transpose();
        Ok(Self {
            mapping,
            submit: find(&mapping.submit_col)?,
            gpus: find(&mapping.gpus_col)?,
            runtime: maybe(&mapping.runtime_col)?,
            start: maybe(&mapping.start_col)?,
            end: maybe(&mapping.end_col)?,
            kind: maybe(&mapping.kind_col)?,
            queue: maybe(&mapping.queue_col)?,
        })
    }

    /// The record the fields of one line make.
    fn record(&self, fields: &[String]) -> core::result::Result<TraceRecord, String> {
        let field = |column: usize, what: &str| -> core::result::Result<&str, String> {
            fields.get(column).map(String::as_str).ok_or_else(|| {
                format!(
                    "{what} is in column {column}, and the line has {} field(s)",
                    fields.len()
                )
            })
        };
        let named = |what: &str, why: String| format!("{what}: {why}");
        let mapping = self.mapping;
        let submit_ms = time_ms(field(self.submit, "the submit time")?, mapping.submit_unit)
            .map_err(|why| named("the submit time", why))?
            .ok_or("the submit time is empty")?;
        let gpus = match thousandths(field(self.gpus, "the GPUs")?)
            .map_err(|why| named("the GPUs", why))?
        {
            None => 0,
            Some(value) => {
                let unit = 1_000 * u64::from(mapping.gpus_divisor.max(1));
                u32::try_from(value.div_ceil(unit)).map_err(|_| "the GPUs: too many".to_owned())?
            }
        };
        let time = |column: usize, what: &str| -> core::result::Result<Option<u64>, String> {
            time_ms(field(column, what)?, mapping.runtime_unit).map_err(|why| named(what, why))
        };
        let runtime_ms = match (self.runtime, self.start, self.end) {
            (Some(runtime), _, _) => time(runtime, "the runtime")?.unwrap_or(0),
            (None, Some(start), Some(end)) => {
                match (time(start, "the start")?, time(end, "the end")?) {
                    (Some(start), Some(end)) => end.checked_sub(start).ok_or_else(|| {
                        format!("it ends at {end} ms, before it starts at {start} ms")
                    })?,
                    // It never started, or never ended.
                    _ => 0,
                }
            }
            _ => return Err("the mapping gives no runtime".to_owned()),
        };
        let kind = match self.kind {
            Some(column) => kind_of(field(column, "the kind")?)?,
            None => WorkloadKind::Training,
        };
        let queue = match self.queue {
            Some(column) => Some(field(column, "the queue")?.trim())
                .filter(|queue| !queue.is_empty())
                .map(str::to_owned),
            None => None,
        };
        Ok(TraceRecord {
            submit_ms,
            kind,
            gpus,
            runtime_ms,
            queue: queue.or_else(|| mapping.default_queue.clone()),
            priority: mapping.default_priority.clone(),
            tp: None,
            replicas: None,
            id: None,
        })
    }
}

// ---------------------------------------------------------------------
// Import
// ---------------------------------------------------------------------

fn at_line(line: u64, message: impl Into<String>) -> SimError {
    SimError::Trace {
        line,
        message: message.into(),
    }
}

/// The records of a trace, each with the line it begins on.
fn read_records<R: BufRead>(reader: R, format: &TraceFormat) -> Result<Vec<(u64, TraceRecord)>> {
    let mut records = Vec::new();
    let mut lines = reader.lines();
    let mut number = 0_u64;
    let mut next_line = |number: &mut u64| -> Result<Option<String>> {
        match lines.next() {
            None => Ok(None),
            Some(Ok(mut line)) => {
                *number += 1;
                if line.ends_with('\r') {
                    line.pop();
                }
                Ok(Some(line))
            }
            Some(Err(error)) => Err(at_line(*number + 1, format!("cannot be read: {error}"))),
        }
    };
    match format {
        TraceFormat::NativeJsonl => {
            while let Some(line) = next_line(&mut number)? {
                if line.trim().is_empty() {
                    continue;
                }
                let json = &mut serde_json::Deserializer::from_str(&line);
                let record: TraceRecord =
                    serde_path_to_error::deserialize(json).map_err(|error| {
                        let field = error.path().to_string();
                        let message = error.inner().to_string();
                        at_line(
                            number,
                            if field == "." {
                                message
                            } else {
                                format!("{field}: {message}")
                            },
                        )
                    })?;
                records.push((number, record));
            }
        }
        TraceFormat::Csv(mapping) => {
            if let Some(problem) = mapping.problems().into_iter().next() {
                return Err(problem.at("csv"));
            }
            let mut resolved = (!mapping.has_header)
                .then(|| Resolved::new(mapping, None))
                .transpose()
                .map_err(|why| at_line(1, why))?;
            while let Some(first) = next_line(&mut number)? {
                let began = number;
                if first.trim().is_empty() {
                    continue;
                }
                // A quoted field may run over lines.
                let mut text = first;
                let fields = loop {
                    match split_record(&text, mapping.delimiter) {
                        Ok(fields) => break fields,
                        Err(CsvError::AfterQuote(field)) => {
                            return Err(at_line(
                                began,
                                format!(
                                    "field {field}: something follows the quote that closes it"
                                ),
                            ));
                        }
                        Err(CsvError::Open) => match next_line(&mut number)? {
                            Some(more) => {
                                text.push('\n');
                                text.push_str(&more);
                            }
                            None => {
                                return Err(at_line(began, "a quoted field is never closed"));
                            }
                        },
                    }
                };
                match &resolved {
                    None => {
                        resolved = Some(
                            Resolved::new(mapping, Some(&fields))
                                .map_err(|why| at_line(began, why))?,
                        );
                    }
                    Some(columns) => {
                        let record = columns.record(&fields).map_err(|why| at_line(began, why))?;
                        records.push((began, record));
                    }
                }
            }
        }
    }
    Ok(records)
}

/// The workers or replicas of a record, and the GPUs of each.
fn layout(
    record: &TraceRecord,
    gpus_per_nvlink_domain: u32,
) -> core::result::Result<Option<(u32, u32)>, String> {
    let gpus = record.gpus;
    let (replicas, tp) = match (record.replicas, record.tp) {
        (None, None) => return Ok(None),
        (Some(replicas), Some(tp)) => (replicas, tp),
        (Some(replicas), None) if replicas > 0 => (replicas, gpus / replicas),
        (None, Some(tp)) if tp > 0 => (gpus / tp, tp),
        _ => (0, 0),
    };
    if replicas == 0 || tp == 0 || u64::from(replicas) * u64::from(tp) != u64::from(gpus) {
        return Err(format!(
            "{gpus} GPU(s) are not {} of {} GPU(s) each",
            record
                .replicas
                .map_or("groups".to_owned(), |replicas| format!(
                    "{replicas} group(s)"
                )),
            record.tp.map_or("so many".to_owned(), |tp| tp.to_string()),
        ));
    }
    if tp > gpus_per_nvlink_domain {
        return Err(format!(
            "a group of {tp} GPUs fits no NVLink domain: the largest has \
             {gpus_per_nvlink_domain}"
        ));
    }
    Ok(Some((replicas, tp)))
}

/// The largest power of two that divides `gpus` and is at most `most`.
fn group_for(gpus: u32, most: u32) -> u32 {
    let mut group = 1;
    while group * 2 <= most && gpus.is_multiple_of(group * 2) {
        group *= 2;
    }
    group
}

/// `workload` under another ID.
fn renamed(workload: &Workload, id: WorkloadId) -> core::result::Result<Workload, String> {
    Workload::new(
        id,
        workload.tenant().clone(),
        workload.project().clone(),
        workload.queue().clone(),
        workload.priority_class().clone(),
        workload.kind(),
        workload.role_sets().to_vec(),
        workload.constraints().clone(),
        workload.preferences().clone(),
        workload.spares(),
        *workload.lifecycle(),
        workload.submitted_at(),
    )
    .map_err(|error| error.to_string())
}

/// The workload a record describes, handed in at `submitted`.
fn workload_of(
    record: &TraceRecord,
    line: u64,
    submitted: Timestamp,
    ctx: &TenancyCtx,
    gpus_per_nvlink_domain: u32,
    factory: &mut WorkloadFactory,
    rng: &mut Rng,
) -> core::result::Result<Workload, String> {
    let model = |error: topsched_core::model::error::ModelError| error.to_string();
    // The queue and the class.
    let queue = match &record.queue {
        Some(name) => ctx
            .queues()
            .iter()
            .find(|queue| queue.id().as_str() == name)
            .ok_or_else(|| format!("there is no queue {name:?} in the tenancy"))?,
        None => ctx.queues().first().ok_or("the tenancy has no queue")?,
    };
    let class = match &record.priority {
        Some(name) => {
            let class = name
                .parse()
                .map_err(|_| format!("{name:?} is no name of a priority class"))?;
            if !ctx.classes().iter().any(|known| known.name == class) {
                return Err(format!(
                    "there is no priority class {name:?} in the tenancy"
                ));
            }
            if !queue.allows(&class) {
                return Err(format!(
                    "queue {} does not allow class {name:?}",
                    queue.id()
                ));
            }
            class
        }
        None => match "normal".parse() {
            Ok(normal) if queue.allows(&normal) => normal,
            _ => queue
                .allowed_priority_classes()
                .first()
                .cloned()
                .ok_or_else(|| format!("queue {} allows no class", queue.id()))?,
        },
    };
    factory
        .use_queue(queue.id().as_str())
        .map_err(model)?
        .use_class(class.as_str())
        .map_err(model)?
        .at(submitted);

    // The shape.
    let domain = gpus_per_nvlink_domain.max(1);
    let runtime = Some(DurationMs::from_millis(record.runtime_ms));
    let given = layout(record, domain)?;
    let (role_set, lifecycle) = if record.kind == WorkloadKind::Inference {
        let (replicas, tp) = given.unwrap_or_else(|| {
            let tp = group_for(record.gpus, domain.min(8));
            (record.gpus / tp, tp)
        });
        let shape = ParallelismShape::new(tp, 1, 1, 1, 1).map_err(model)?;
        let servers = RoleSet::new(
            "server",
            replicas,
            tp,
            Some(shape),
            Some(comm_profile_for(&shape)),
        )
        .map_err(model)?;
        let lifecycle = LifecyclePolicy::new(
            true,
            CHECKPOINT_GRACE,
            Some(1),
            Some(replicas.saturating_mul(2)),
            runtime,
        )
        .map_err(model)?;
        (servers, lifecycle)
    } else {
        let shape = match given {
            Some((workers, tp)) => ParallelismShape::new(tp, 1, workers, 1, 1).map_err(model)?,
            None => shape_for(record.gpus, domain, rng),
        };
        let workers = RoleSet::new(
            "worker",
            shape.world_size() / shape.tp(),
            shape.tp(),
            Some(shape),
            Some(comm_profile_for(&shape)),
        )
        .map_err(model)?;
        let lifecycle =
            LifecyclePolicy::new(true, CHECKPOINT_GRACE, None, None, runtime).map_err(model)?;
        (workers, lifecycle)
    };
    let made = factory
        .custom(record.kind, role_set, SparePolicy::NONE, lifecycle)
        .map_err(model)?;
    let id = WorkloadId::new(format!("t-{line}")).map_err(model)?;
    renamed(&made, id)
}

/// Imports the trace `reader` gives, written as `format` says, for
/// the tenancy `ctx` on a cluster whose largest NVLink domain has
/// `gpus_per_nvlink_domain` GPUs. See the
/// [module documentation](self#what-import-does).
///
/// `rng` draws what a record leaves open: the pipeline stages of a
/// gang, as [`shape_for`] draws them. The workloads ask for the first
/// GPU model of the tenancy's cluster.
///
/// # Errors
///
/// [`SimError::Trace`] with the line of the first record that cannot
/// be read or made into a workload: a field that is no number, a line
/// with too few fields, a quoted field that is never closed, a queue
/// or class the tenancy lacks, a group that does not divide the GPUs
/// or fits no NVLink domain. [`SimError::Scenario`] if the mapping or
/// the options are not valid. Nothing is imported then.
pub fn import<R: BufRead>(
    reader: R,
    format: &TraceFormat,
    options: &ImportOptions,
    ctx: &TenancyCtx,
    gpus_per_nvlink_domain: u32,
    rng: &mut Rng,
) -> Result<Imported> {
    if options.time_scale_bp == 0 {
        return Err(SimError::scenario("time_scale_bp", "must be above zero"));
    }
    let records = read_records(reader, format)?;
    let mut stats = ImportStats {
        read: records.len() as u64,
        ..ImportStats::default()
    };
    let min_gpus = match format {
        TraceFormat::Csv(mapping) => mapping.min_gpus,
        TraceFormat::NativeJsonl => 0,
    };

    // What is left out.
    let mut kept: Vec<(u64, TraceRecord)> = Vec::with_capacity(records.len());
    for (line, record) in records {
        let dropped = &mut stats.dropped;
        if record.gpus == 0 {
            dropped.zero_gpus += 1;
        } else if record.runtime_ms == 0 {
            dropped.zero_runtime += 1;
        } else if record.gpus < min_gpus {
            dropped.below_min_gpus += 1;
        } else if record.gpus > ctx.max_gpus() {
            dropped.too_large += 1;
        } else {
            kept.push((line, record));
        }
    }

    // In the order of submission, the first at 0; lines break ties.
    kept.sort_by_key(|(line, record)| (record.submit_ms, *line));
    if let Some(limit) = options.limit {
        let limit = limit as usize;
        if kept.len() > limit {
            stats.dropped.beyond_limit = (kept.len() - limit) as u64;
            kept.truncate(limit);
        }
    }
    let first = kept.first().map_or(0, |(_, record)| record.submit_ms);

    let model = ctx
        .models()
        .iter()
        .next()
        .cloned()
        .ok_or_else(|| SimError::Runtime("the tenancy's cluster has no GPU model".into()))?;
    let mut factory = WorkloadFactory::for_cluster(ctx.queues().to_vec(), model, ctx.max_tp(), 0);
    let mut workloads = Vec::with_capacity(kept.len());
    for (line, record) in &kept {
        let rebased = u128::from(record.submit_ms - first);
        let scaled = rebased * u128::from(REAL_SPEED_BP) / u128::from(options.time_scale_bp);
        let at_ms = u64::try_from(scaled).unwrap_or(u64::MAX);
        let submitted = Timestamp::from_millis(options.origin.as_millis().saturating_add(at_ms));
        let workload = workload_of(
            record,
            *line,
            submitted,
            ctx,
            gpus_per_nvlink_domain,
            &mut factory,
            rng,
        )
        .map_err(|why| at_line(*line, why))?;
        workloads.push(TimedWorkload { at_ms, workload });
    }
    stats.kept = workloads.len() as u64;
    Ok(Imported { workloads, stats })
}

/// [`import`], from the file at `path`.
///
/// # Errors
///
/// [`SimError::Io`] if the file cannot be opened; and as [`import`].
pub fn import_file(
    path: impl AsRef<Path>,
    format: &TraceFormat,
    options: &ImportOptions,
    ctx: &TenancyCtx,
    gpus_per_nvlink_domain: u32,
    rng: &mut Rng,
) -> Result<Imported> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .map_err(|error| SimError::Io(format!("{}: {error}", path.display())))?;
    import(
        std::io::BufReader::new(file),
        format,
        options,
        ctx,
        gpus_per_nvlink_domain,
        rng,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<String> {
        split_record(text, ',').unwrap()
    }

    #[test]
    fn a_record_is_split_at_its_delimiters() {
        assert_eq!(split("a,b,c"), ["a", "b", "c"]);
        assert_eq!(split("a,,c"), ["a", "", "c"]);
        assert_eq!(split(",a,"), ["", "a", ""]);
        assert_eq!(split(""), [""]);
        assert_eq!(split(" a , b "), [" a ", " b "]);
        assert_eq!(split_record("a;b,c;d", ';').unwrap(), ["a", "b,c", "d"]);
        assert_eq!(split_record("a\tb", '\t').unwrap(), ["a", "b"]);
    }

    #[test]
    fn a_quoted_field_holds_delimiters_line_breaks_and_doubled_quotes() {
        assert_eq!(split(r#""a,b",c"#), ["a,b", "c"]);
        assert_eq!(
            split(r#"a,"b ""quoted"" c",d"#),
            ["a", r#"b "quoted" c"#, "d"]
        );
        assert_eq!(split("\"\"\"\""), ["\""]);
        assert_eq!(split(r#""",a"#), ["", "a"]);
        assert_eq!(split("\"two\nlines\",x"), ["two\nlines", "x"]);
        assert_eq!(split(r#"a,"""#), ["a", ""]);
        // A quote inside a field that did not begin with one is a
        // character.
        assert_eq!(split(r#"5" disk,x"#), [r#"5" disk"#, "x"]);
        // Still open; and something after the closing quote.
        assert_eq!(split_record(r#"a,"b"#, ','), Err(CsvError::Open));
        assert_eq!(split_record("a,\"b\"\"", ','), Err(CsvError::Open));
        assert_eq!(split_record(r#"a,"b"c"#, ','), Err(CsvError::AfterQuote(1)));
    }

    #[test]
    fn numbers_are_read_in_thousandths() {
        assert_eq!(thousandths("12"), Ok(Some(12_000)));
        assert_eq!(thousandths(" 12.5 "), Ok(Some(12_500)));
        assert_eq!(thousandths("0.001"), Ok(Some(1)));
        assert_eq!(thousandths("0.0019"), Ok(Some(1)));
        assert_eq!(thousandths(".25"), Ok(Some(250)));
        assert_eq!(thousandths("7."), Ok(Some(7_000)));
        assert_eq!(thousandths(""), Ok(None));
        assert_eq!(thousandths("   "), Ok(None));
        for refused in [
            "-1",
            "1e3",
            "abc",
            ".",
            "1.2.3",
            "+4",
            "99999999999999999999",
        ] {
            assert!(thousandths(refused).is_err(), "{refused}");
        }
        assert_eq!(time_ms("1.5", TimeUnit::S), Ok(Some(1_500)));
        assert_eq!(time_ms("1500.9", TimeUnit::Ms), Ok(Some(1_500)));
        assert_eq!(time_ms("", TimeUnit::S), Ok(None));
    }

    #[test]
    fn a_mapping_names_what_is_wrong_with_it() {
        let paths = |mapping: &CsvMapping| -> Vec<String> {
            mapping
                .problems()
                .iter()
                .map(|problem| problem.path().unwrap().to_owned())
                .collect()
        };
        let good = CsvMapping::new(0, 1, 2);
        assert!(paths(&good).is_empty());
        let both = CsvMapping {
            start_col: Some(3.into()),
            end_col: Some(4.into()),
            ..good.clone()
        };
        assert_eq!(paths(&both), ["runtime_col"]);
        let neither = CsvMapping {
            runtime_col: None,
            ..good.clone()
        };
        assert_eq!(paths(&neither), ["runtime_col"]);
        let half = CsvMapping {
            runtime_col: None,
            start_col: Some(3.into()),
            ..good.clone()
        };
        assert_eq!(paths(&half), ["end_col"]);
        let other_half = CsvMapping {
            runtime_col: None,
            end_col: Some(3.into()),
            ..good.clone()
        };
        assert_eq!(paths(&other_half), ["start_col"]);
        let unnamed = CsvMapping {
            has_header: false,
            gpus_col: "gpus".into(),
            ..good.clone()
        };
        assert_eq!(paths(&unnamed), ["gpus_col"]);
        let odd = CsvMapping {
            delimiter: '"',
            gpus_divisor: 0,
            ..good
        };
        assert_eq!(paths(&odd), ["delimiter", "gpus_divisor"]);
    }

    #[test]
    fn formats_are_written_by_their_names() {
        assert_eq!(
            serde_json::to_string(&TraceFormat::NativeJsonl).unwrap(),
            r#""native_jsonl""#
        );
        let read: TraceFormat = serde_json::from_str(
            r#"{"csv":{"submit_col":"submitted","gpus_col":3,"start_col":4,"end_col":5,
                "runtime_unit":"s","delimiter":";"}}"#,
        )
        .unwrap();
        let TraceFormat::Csv(mapping) = &read else {
            panic!("csv");
        };
        assert_eq!(mapping.submit_col, Column::Name("submitted".into()));
        assert_eq!(mapping.gpus_col, Column::Index(3));
        assert_eq!(
            (mapping.has_header, mapping.delimiter, mapping.min_gpus),
            (true, ';', 1)
        );
        assert_eq!(
            (mapping.submit_unit, mapping.runtime_unit),
            (TimeUnit::Ms, TimeUnit::S)
        );
        let again: TraceFormat =
            serde_json::from_str(&serde_json::to_string(&read).unwrap()).unwrap();
        assert_eq!(again, read);
        assert!(serde_json::from_str::<TraceFormat>(r#"{"csv":{"submit_col":0}}"#).is_err());
        assert!(serde_json::from_str::<TraceFormat>(
            r#"{"csv":{"submit_col":0,"gpus_col":1,"runtime":2}}"#
        )
        .is_err());
    }

    #[test]
    fn groups_are_the_largest_power_of_two_that_divides() {
        assert_eq!(group_for(8, 8), 8);
        assert_eq!(group_for(12, 8), 4);
        assert_eq!(group_for(7, 8), 1);
        assert_eq!(group_for(64, 8), 8);
        assert_eq!(group_for(64, 4), 4);
        assert_eq!(group_for(6, 1), 1);
    }
}
