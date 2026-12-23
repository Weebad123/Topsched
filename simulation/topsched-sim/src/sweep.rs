//! Sweeps: one scenario run over a grid of its parameters.
//!
//! A [`Grid`] is a base scenario, [axes](Axis) — each a parameter and
//! the values to try — and seeds. Its *cells* are every combination of
//! one value from each axis; [`Sweep::run`] runs every cell with every
//! seed and gives a [`SweepReport`]: per cell the load it offers, the
//! violations of the invariants, and every metric's median and 10th to
//! 90th percentile across the seeds.
//!
//! ```no_run
//! use topsched_sim::prelude::*;
//!
//! let catalog = Catalog::builtin();
//! let mut base = catalog.load("nvl72-mixed", &Overrides::default())?;
//! base.horizon_ms = 6 * 60 * 60 * 1_000;
//! let grid = Grid::new(
//!     base,
//!     vec![
//!         Axis::LoadScaleBp(vec![2_500, 5_000, 7_500, 10_000]),
//!         Axis::Policy(vec![
//!             ("default".into(), PolicySource::Default),
//!             ("no-backfill".into(), PolicySource::Toml("backfill_enabled = false".into())),
//!         ]),
//!     ],
//!     (1..=5).map(Seed::new).collect(),
//! );
//! let report = Sweep::run(&grid, 8)?;
//! // The waiting time of the normal class against offered load, one
//! // line per policy.
//! for curve in report.curves(XAxis::OfferedBp, "wait_p99_ms.normal")? {
//!     println!("{}: {:?}", curve.label, curve.points);
//! }
//! # Ok::<(), SimError>(())
//! ```
//!
//! # The axes
//!
//! | Axis | What a value sets |
//! | --- | --- |
//! | [`LoadScaleBp`](Axis::LoadScaleBp) | The rate workloads arrive at, in basis points of the base's: [`Scenario::scale_load`]. 10 000 is as written, 20 000 twice the rate. |
//! | [`FaultMultiplierBp`](Axis::FaultMultiplierBp) | The rate of the base's fault model, as [`Overrides::fault_multiplier_bp`](crate::catalog::Overrides::fault_multiplier_bp) does. |
//! | [`Cluster`](Axis::Cluster) | The cluster, one of the presets. The standard tenancy's quotas follow it. |
//! | [`BackgroundBp`](Axis::BackgroundBp) | The share of the cluster background jobs hold as the run begins; 0 for none. A base without background jobs is given them with the defaults of a scenario file. |
//! | [`Policy`](Axis::Policy) | The policy, each with a name: in place of the base's policy and its overrides, as a [`Variant::Policy`] of a comparison. |
//! | [`CycleIntervalMs`](Axis::CycleIntervalMs) | The longest time between two cycles; a minimum gap above it is lowered to it. |
//!
//! # The order of the cells
//!
//! The cells are the cartesian product of the axes in a fixed, nested
//! order: the first axis is the outermost — its value changes the
//! slowest — and the last the innermost. A grid of loads `[a, b]` and
//! policies `[x, y, z]` has the cells `ax, ay, az, bx, by, bz`. A grid
//! with more cells than its [`max_cells`](Grid::max_cells) is refused,
//! with their number.
//!
//! # Common random numbers
//!
//! Every cell is run with the same seeds. With one seed, two cells
//! that differ in a policy or a cycle interval meet the same day —
//! the same workloads at the same times, the same faults — as the
//! variants of a [comparison](topsched_simulator::compare) do; two
//! that differ in the load meet the same workloads in the same order,
//! sooner; so cells differ by their axis values, and not by their
//! luck.
//!
//! # Offered load
//!
//! Before anything runs, the load every run offers its cluster is
//! worked out from the arrivals the run will generate
//! ([`offered_load`]): the GPU time its workloads ask for within the
//! horizon, over the GPU time of the cluster's GPUs for the horizon,
//! in basis points. A cell's is the median over its seeds. The report
//! has it beside the utilisation that was measured: where more is
//! offered than there is, the difference is what waited.
//!
//! # The numbers
//!
//! A run's metrics are the simulator's
//! [`study_metrics_of`]: those a comparison compares, and the waiting
//! time of every class with the workloads still waiting at the end
//! counted. Across a cell's seeds each is summed up by nearest rank,
//! as a suite's are: [`Spread`]. A run keeps its metrics and gives up
//! its event log: a sweep of eighty runs does not hold eighty logs.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::time::Instant;

use serde::Serialize;
use serde_json::{json, Value};

use topsched_runtime::testing::ClusterPreset;
use topsched_simulator::compare::{study_metrics_of, Variant};
use topsched_simulator::runner::{in_order, SimResult};
use topsched_simulator::scenario::{ClusterSource, PolicySource, Scenario};
use topsched_simulator::world::{offered_load, OfferedLoad};
use topsched_simulator::{Result, SimError};
use topsched_testkit::invariants::canonical_json;
use topsched_testkit::Seed;

use crate::catalog::Overrides;
use crate::suites::{run_scenarios, shown, Fingerprint, Spread};

/// The most cells a grid has, unless it says otherwise.
pub const DEFAULT_MAX_CELLS: u32 = 256;

/// Which parameter an [`Axis`] is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisKind {
    /// [`Axis::LoadScaleBp`].
    LoadScaleBp,
    /// [`Axis::FaultMultiplierBp`].
    FaultMultiplierBp,
    /// [`Axis::Cluster`].
    Cluster,
    /// [`Axis::BackgroundBp`].
    BackgroundBp,
    /// [`Axis::Policy`].
    Policy,
    /// [`Axis::CycleIntervalMs`].
    CycleIntervalMs,
}

impl AxisKind {
    /// The axis's name, as a report's columns have it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LoadScaleBp => "load_scale_bp",
            Self::FaultMultiplierBp => "fault_multiplier_bp",
            Self::Cluster => "cluster",
            Self::BackgroundBp => "background_bp",
            Self::Policy => "policy",
            Self::CycleIntervalMs => "cycle_interval_ms",
        }
    }
}

impl fmt::Display for AxisKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A parameter of a scenario, and the values of it to try. See
/// [the table](self#the-axes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Axis {
    /// The rate workloads arrive at, in basis points of the base's.
    LoadScaleBp(Vec<u32>),
    /// The rate of the fault model, in basis points of the base's.
    FaultMultiplierBp(Vec<u32>),
    /// The cluster.
    Cluster(Vec<ClusterPreset>),
    /// The share of the cluster background jobs hold, in basis points.
    BackgroundBp(Vec<u32>),
    /// The policy, each with the name it is reported by.
    Policy(Vec<(String, PolicySource)>),
    /// The longest time between two cycles, in milliseconds.
    CycleIntervalMs(Vec<u64>),
}

/// The name a cluster preset is written by.
fn preset_name(preset: ClusterPreset) -> String {
    match serde_json::to_value(preset) {
        Ok(Value::String(name)) => name,
        _ => format!("{preset:?}"),
    }
}

impl Axis {
    /// Which parameter the axis is of.
    #[must_use]
    pub fn kind(&self) -> AxisKind {
        match self {
            Self::LoadScaleBp(_) => AxisKind::LoadScaleBp,
            Self::FaultMultiplierBp(_) => AxisKind::FaultMultiplierBp,
            Self::Cluster(_) => AxisKind::Cluster,
            Self::BackgroundBp(_) => AxisKind::BackgroundBp,
            Self::Policy(_) => AxisKind::Policy,
            Self::CycleIntervalMs(_) => AxisKind::CycleIntervalMs,
        }
    }

    /// How many values it has.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::LoadScaleBp(values)
            | Self::FaultMultiplierBp(values)
            | Self::BackgroundBp(values) => values.len(),
            Self::Cluster(values) => values.len(),
            Self::Policy(values) => values.len(),
            Self::CycleIntervalMs(values) => values.len(),
        }
    }

    /// Whether it has none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Its value at `place`, as a cell has it: what it is called, and
    /// the number it is, if it is one — a cluster is its GPUs, a
    /// policy is none.
    fn coordinate(&self, place: usize) -> Coordinate {
        let axis = self.kind();
        let (value, number) = match self {
            Self::LoadScaleBp(values)
            | Self::FaultMultiplierBp(values)
            | Self::BackgroundBp(values) => {
                (values[place].to_string(), Some(u64::from(values[place])))
            }
            Self::Cluster(values) => (
                preset_name(values[place]),
                Some(u64::from(values[place].gpu_count())),
            ),
            Self::Policy(values) => (values[place].0.clone(), None),
            Self::CycleIntervalMs(values) => (values[place].to_string(), Some(values[place])),
        };
        Coordinate {
            axis,
            value,
            number,
        }
    }

    /// Sets its value at `place` over `scenario`.
    fn apply(&self, place: usize, scenario: &mut Scenario) -> Result<()> {
        match self {
            Self::LoadScaleBp(values) => scenario.scale_load(values[place]),
            Self::FaultMultiplierBp(values) => Overrides {
                fault_multiplier_bp: Some(values[place]),
                ..Overrides::default()
            }
            .apply(scenario),
            Self::Cluster(values) => {
                scenario.cluster = ClusterSource::Preset(values[place]);
                Ok(())
            }
            Self::BackgroundBp(values) => {
                let target_bp = values[place];
                match &mut scenario.background {
                    _ if target_bp == 0 => scenario.background = None,
                    Some(background) => background.target_bp = target_bp,
                    // As a scenario file that says no more of it.
                    None => {
                        scenario.background = serde_json::from_value(
                            json!({ "target_bp": target_bp }),
                        )
                        .map_err(|error| SimError::scenario("background", error.to_string()))?;
                    }
                }
                Ok(())
            }
            Self::Policy(values) => {
                *scenario = Variant::Policy(values[place].1.clone()).of(scenario);
                Ok(())
            }
            Self::CycleIntervalMs(values) => Overrides {
                cycle_interval_ms: Some(values[place]),
                ..Overrides::default()
            }
            .apply(scenario),
        }
    }

    /// Its values, by what each is called.
    fn values(&self) -> Vec<String> {
        (0..self.len())
            .map(|place| self.coordinate(place).value)
            .collect()
    }
}

/// The value a cell has on one axis.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Coordinate {
    /// The axis.
    pub axis: AxisKind,
    /// What the value is called: the number, the preset's or the
    /// policy's name.
    pub value: String,
    /// The value as a number, if it is one: a cluster is its GPUs.
    pub number: Option<u64>,
}

/// One combination of the axes' values: the scenario it is, before a
/// seed is set over it.
#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    /// Its place among the cells.
    pub index: usize,
    /// Its value on every axis, in the order of the axes.
    pub coordinates: Vec<Coordinate>,
    /// The base scenario with those values set.
    pub scenario: Scenario,
}

/// A base scenario, the axes to vary it along and the seeds to run
/// every cell with. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    /// The scenario every cell is a variation of.
    pub base: Scenario,
    /// The axes, the outermost first.
    pub axes: Vec<Axis>,
    /// The seeds every cell is run with, in place of the base's.
    pub seeds: Vec<Seed>,
    /// The most cells the grid may have. Default
    /// [`DEFAULT_MAX_CELLS`].
    pub max_cells: u32,
}

impl Grid {
    /// A grid of at most [`DEFAULT_MAX_CELLS`] cells.
    #[must_use]
    pub fn new(base: Scenario, axes: Vec<Axis>, seeds: Vec<Seed>) -> Self {
        Self {
            base,
            axes,
            seeds,
            max_cells: DEFAULT_MAX_CELLS,
        }
    }

    /// The grid, with at most `max_cells` cells.
    #[must_use]
    pub fn max_cells(mut self, max_cells: u32) -> Self {
        self.max_cells = max_cells;
        self
    }

    /// How many cells the axes come to: the product of their lengths,
    /// one for no axis.
    #[must_use]
    pub fn cell_count(&self) -> u128 {
        self.axes.iter().map(|axis| axis.len() as u128).product()
    }

    /// The cells, in [their order](self#the-order-of-the-cells), each
    /// validated.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`]: at `seeds` if there is none or one comes
    /// twice; at `axes[i]` if an axis has no value, a value twice, or
    /// is of a parameter an earlier axis is of; at `axes` if there are
    /// more cells than [`max_cells`](Self::max_cells), with their
    /// number; and at `cells[i]`, with the field of the scenario at
    /// fault, if a cell's values do not make a scenario that
    /// validates.
    pub fn cells(&self) -> Result<Vec<Cell>> {
        if self.seeds.is_empty() {
            return Err(SimError::scenario("seeds", "there is no seed to run with"));
        }
        let distinct: BTreeSet<u64> = self.seeds.iter().map(|seed| seed.get()).collect();
        if distinct.len() != self.seeds.len() {
            return Err(SimError::scenario("seeds", "a seed comes twice"));
        }
        let mut kinds = BTreeSet::new();
        for (index, axis) in self.axes.iter().enumerate() {
            let wrong = |message: String| SimError::scenario(format!("axes[{index}]"), message);
            if axis.is_empty() {
                return Err(wrong(format!("axis {} has no value to try", axis.kind())));
            }
            if !kinds.insert(axis.kind()) {
                return Err(wrong(format!("there are two axes of {}", axis.kind())));
            }
            let values = axis.values();
            let distinct: BTreeSet<&String> = values.iter().collect();
            if distinct.len() != values.len() {
                return Err(wrong(format!("axis {} has a value twice", axis.kind())));
            }
        }
        let count = self.cell_count();
        if count > u128::from(self.max_cells) {
            return Err(SimError::scenario(
                "axes",
                format!(
                    "the grid has {count} cells, and at most {} are allowed: {} runs with its \
                     {} seeds",
                    self.max_cells,
                    count.saturating_mul(self.seeds.len() as u128),
                    self.seeds.len()
                ),
            ));
        }
        let count = usize::try_from(count).unwrap_or(usize::MAX);
        let mut cells = Vec::with_capacity(count);
        for index in 0..count {
            // The place on each axis: the last axis is the innermost.
            let mut places = vec![0; self.axes.len()];
            let mut rest = index;
            for (axis, place) in self.axes.iter().zip(&mut places).rev() {
                *place = rest % axis.len();
                rest /= axis.len();
            }
            let mut scenario = self.base.clone();
            let mut coordinates = Vec::with_capacity(self.axes.len());
            for (axis, place) in self.axes.iter().zip(places) {
                coordinates.push(axis.coordinate(place));
                axis.apply(place, &mut scenario)
                    .map_err(|error| error.at_index("cells", index))?;
            }
            scenario
                .validate()
                .map_err(|error| error.at_index("cells", index))?;
            cells.push(Cell {
                index,
                coordinates,
                scenario,
            });
        }
        Ok(cells)
    }
}

/// One run of a study: what it was, and its metrics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SeedRun {
    /// The seed it ran with.
    pub seed: Seed,
    /// The fingerprint of its scenario.
    pub scenario_fingerprint: Fingerprint,
    /// The fingerprint of the policy it ran.
    pub policy_fingerprint: Fingerprint,
    /// How many events it carried out.
    pub event_count: u64,
    /// When it stopped, in milliseconds from its start.
    pub end_ms: u64,
    /// Its [metrics](study_metrics_of), by name.
    pub metrics: BTreeMap<String, i64>,
    /// How many violations of invariants it found.
    pub violations: u64,
}

impl SeedRun {
    /// What a study keeps of `result`.
    #[must_use]
    pub fn of(result: &SimResult) -> Self {
        Self {
            seed: result.seed,
            scenario_fingerprint: Fingerprint(result.scenario_fingerprint),
            policy_fingerprint: Fingerprint(result.policy_fingerprint),
            event_count: result.event_count,
            end_ms: result.end_ms,
            metrics: study_metrics_of(result),
            violations: result.violations.len() as u64,
        }
    }
}

/// One scenario run with several seeds, summed up: what a cell of a
/// sweep and a point of a capacity study come to.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Measured {
    /// The runs, seed by seed.
    pub runs: Vec<SeedRun>,
    /// Every metric any run had, across the runs that had it.
    pub metrics: BTreeMap<String, Spread>,
    /// The violations the runs found, all seeds together.
    pub violations: u64,
}

impl Measured {
    /// `runs`, summed up.
    #[must_use]
    pub fn of(runs: Vec<SeedRun>) -> Self {
        let mut values: BTreeMap<&String, Vec<i64>> = BTreeMap::new();
        for run in &runs {
            for (name, value) in &run.metrics {
                values.entry(name).or_default().push(*value);
            }
        }
        let metrics = values
            .into_iter()
            .filter_map(|(name, values)| Some((name.clone(), Spread::of(&values)?)))
            .collect();
        let violations = runs.iter().map(|run| run.violations).sum();
        Self {
            runs,
            metrics,
            violations,
        }
    }

    /// The median of `metric` across the seeds, if any run had it.
    #[must_use]
    pub fn median(&self, metric: &str) -> Option<i64> {
        self.metrics.get(metric).map(|spread| spread.median)
    }
}

/// Runs every one of `scenarios` with every one of `seeds`, on
/// `threads` threads, and sums each scenario up over its seeds: one
/// [`Measured`] a scenario, in their order. The runs are those of
/// [`run_scenarios`], scenario by scenario and within one seed by
/// seed; only their metrics are kept.
///
/// # Errors
///
/// As [`run_scenarios`].
pub fn measure(scenarios: &[Scenario], seeds: &[Seed], threads: usize) -> Result<Vec<Measured>> {
    let runs: Vec<Scenario> = scenarios
        .iter()
        .flat_map(|scenario| {
            seeds.iter().map(move |seed| {
                let mut scenario = scenario.clone();
                scenario.seed = *seed;
                scenario
            })
        })
        .collect();
    let ran = run_scenarios(&runs, threads, None, false, |result| SeedRun::of(&result))?;
    let mut ran = ran.into_iter();
    Ok(scenarios
        .iter()
        .map(|_| Measured::of(ran.by_ref().take(seeds.len()).collect()))
        .collect())
}

/// A cell of a sweep, run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CellResult {
    /// Its place among the cells.
    pub index: usize,
    /// Its value on every axis.
    pub coordinates: Vec<Coordinate>,
    /// The load it offers, in basis points: the median over its seeds.
    pub offered_bp: u32,
    /// The load each of its runs offers, seed by seed.
    pub offered: Vec<OfferedLoad>,
    /// Its runs, and their metrics across the seeds.
    #[serde(flatten)]
    pub measured: Measured,
}

impl CellResult {
    /// What the cell is called: `load_scale_bp=5000, policy=default`.
    #[must_use]
    pub fn label(&self) -> String {
        label_of(&self.coordinates, None)
    }

    /// Its value on the axis `axis`, if the grid has it.
    #[must_use]
    pub fn coordinate(&self, axis: AxisKind) -> Option<&Coordinate> {
        self.coordinates.iter().find(|c| c.axis == axis)
    }
}

/// `axis=value` for each of `coordinates` but those of `without`.
fn label_of(coordinates: &[Coordinate], without: Option<AxisKind>) -> String {
    let parts: Vec<String> = coordinates
        .iter()
        .filter(|c| Some(c.axis) != without)
        .map(|c| format!("{}={}", c.axis, c.value))
        .collect();
    if parts.is_empty() {
        "all".to_owned()
    } else {
        parts.join(", ")
    }
}

/// What a curve has on its x axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum XAxis {
    /// The cell's offered load, in basis points. A line runs along the
    /// axis that moves it: the load scale, or else the cluster.
    OfferedBp,
    /// The cell's value on an axis whose values are numbers.
    Axis(AxisKind),
}

/// A point of a [`Curve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct CurvePoint {
    /// The x value.
    pub x: u64,
    /// The metric's median across the seeds.
    pub median: i64,
    /// Its 10th percentile.
    pub p10: i64,
    /// Its 90th percentile.
    pub p90: i64,
    /// The cell the point is of.
    pub cell: usize,
}

/// A series for plotting: one line of a metric against an x value,
/// the cells that differ in nothing but the x axis.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Curve {
    /// What the line is of: the values its cells share on the other
    /// axes, `policy=default`; `all` if there is no other axis.
    pub label: String,
    /// Its points, by x. A cell none of whose runs had the metric has
    /// no point.
    pub points: Vec<CurvePoint>,
}

/// What a sweep came to. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SweepReport {
    /// The base scenario's name.
    pub scenario: String,
    /// The axes, the outermost first, each with its values.
    pub axes: Vec<(AxisKind, Vec<String>)>,
    /// The seeds every cell was run with.
    pub seeds: Vec<Seed>,
    /// The cells, in [their order](self#the-order-of-the-cells).
    pub cells: Vec<CellResult>,
    /// How long it took, in milliseconds of wall time. Not
    /// deterministic.
    pub wall_ms: u64,
    /// On how many threads. No part of the result.
    pub threads: usize,
}

/// A CSV field: quoted if it holds what would end it.
fn csv(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

impl SweepReport {
    /// The violations of every run, all cells together.
    #[must_use]
    pub fn violations(&self) -> u64 {
        self.cells.iter().map(|cell| cell.measured.violations).sum()
    }

    /// Every metric any run had, in the order of their names.
    #[must_use]
    pub fn metric_names(&self) -> Vec<&str> {
        let names: BTreeSet<&str> = self
            .cells
            .iter()
            .flat_map(|cell| cell.measured.metrics.keys().map(String::as_str))
            .collect();
        names.into_iter().collect()
    }

    /// The cell with the values `values` on the axes, in their order,
    /// by what each is called.
    #[must_use]
    pub fn cell(&self, values: &[&str]) -> Option<&CellResult> {
        self.cells.iter().find(|cell| {
            cell.coordinates.len() == values.len()
                && cell
                    .coordinates
                    .iter()
                    .zip(values)
                    .all(|(c, v)| c.value == *v)
        })
    }

    /// The series of `metric` against `x`, for plotting: one
    /// [`Curve`] for every combination of the values of the other
    /// axes, in the order of the cells, each with its points by x.
    /// Plain data: nothing is drawn here.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at `x_axis` if the grid has no such
    /// axis, the axis is of policies, which are no numbers, or — for
    /// offered load — the grid has neither a load-scale nor a cluster
    /// axis for a line to run along; and at `metric` if no run had
    /// such a metric.
    pub fn curves(&self, x: XAxis, metric: &str) -> Result<Vec<Curve>> {
        let has = |kind: AxisKind| self.axes.iter().any(|(axis, _)| *axis == kind);
        let along = match x {
            XAxis::Axis(AxisKind::Policy) => {
                return Err(SimError::scenario(
                    "x_axis",
                    "a policy is no number: it is what a line is of, not what it runs along",
                ));
            }
            XAxis::Axis(kind) if has(kind) => kind,
            XAxis::Axis(kind) => {
                return Err(SimError::scenario(
                    "x_axis",
                    format!("the grid has no axis {kind}"),
                ));
            }
            XAxis::OfferedBp if has(AxisKind::LoadScaleBp) => AxisKind::LoadScaleBp,
            XAxis::OfferedBp if has(AxisKind::Cluster) => AxisKind::Cluster,
            XAxis::OfferedBp => {
                return Err(SimError::scenario(
                    "x_axis",
                    "the grid has neither a load-scale nor a cluster axis: nothing in it moves \
                     the offered load",
                ));
            }
        };
        if !self.metric_names().contains(&metric) {
            return Err(SimError::scenario(
                "metric",
                format!(
                    "no run had a metric {metric:?}; they had {}",
                    self.metric_names().join(", ")
                ),
            ));
        }
        let mut curves: Vec<Curve> = Vec::new();
        for cell in &self.cells {
            let label = label_of(&cell.coordinates, Some(along));
            let Some(spread) = cell.measured.metrics.get(metric) else {
                continue;
            };
            let x = match x {
                XAxis::OfferedBp => u64::from(cell.offered_bp),
                XAxis::Axis(kind) => cell
                    .coordinate(kind)
                    .and_then(|c| c.number)
                    .unwrap_or_default(),
            };
            let point = CurvePoint {
                x,
                median: spread.median,
                p10: spread.p10,
                p90: spread.p90,
                cell: cell.index,
            };
            match curves.iter_mut().find(|curve| curve.label == label) {
                Some(curve) => curve.points.push(point),
                None => curves.push(Curve {
                    label,
                    points: vec![point],
                }),
            }
        }
        for curve in &mut curves {
            curve.points.sort_by_key(|point| (point.x, point.cell));
        }
        Ok(curves)
    }

    /// The runs as CSV: a header, and a row for every cell and seed —
    /// the cell, its value on every axis, the seed, the load the run
    /// offers, its violations, and every metric, empty where the run
    /// has none.
    #[must_use]
    pub fn runs_csv(&self) -> String {
        let metrics = self.metric_names();
        let mut out = String::from("cell");
        for (axis, _) in &self.axes {
            let _ = write!(out, ",{axis}");
        }
        out.push_str(",seed,offered_bp,violations");
        for metric in &metrics {
            let _ = write!(out, ",{}", csv(metric));
        }
        out.push('\n');
        for cell in &self.cells {
            for (run, offered) in cell.measured.runs.iter().zip(&cell.offered) {
                let _ = write!(out, "{}", cell.index);
                for coordinate in &cell.coordinates {
                    let _ = write!(out, ",{}", csv(&coordinate.value));
                }
                let _ = write!(
                    out,
                    ",{},{},{}",
                    run.seed,
                    offered.offered_bp(),
                    run.violations
                );
                for metric in &metrics {
                    match run.metrics.get(*metric) {
                        Some(value) => {
                            let _ = write!(out, ",{value}");
                        }
                        None => out.push(','),
                    }
                }
                out.push('\n');
            }
        }
        out
    }

    /// The cells as CSV: a header, and a row for every cell — its
    /// value on every axis, the load it offers, its violations, its
    /// runs, and for every metric the median and the 10th and 90th
    /// percentiles across the seeds, `<metric>_median`, `_p10` and
    /// `_p90`.
    #[must_use]
    pub fn medians_csv(&self) -> String {
        let metrics = self.metric_names();
        let mut out = String::from("cell");
        for (axis, _) in &self.axes {
            let _ = write!(out, ",{axis}");
        }
        out.push_str(",offered_bp,violations,runs");
        for metric in &metrics {
            for part in ["median", "p10", "p90"] {
                let _ = write!(out, ",{}", csv(&format!("{metric}_{part}")));
            }
        }
        out.push('\n');
        for cell in &self.cells {
            let _ = write!(out, "{}", cell.index);
            for coordinate in &cell.coordinates {
                let _ = write!(out, ",{}", csv(&coordinate.value));
            }
            let _ = write!(
                out,
                ",{},{},{}",
                cell.offered_bp,
                cell.measured.violations,
                cell.measured.runs.len()
            );
            for metric in &metrics {
                match cell.measured.metrics.get(*metric) {
                    Some(spread) => {
                        let _ = write!(out, ",{},{},{}", spread.median, spread.p10, spread.p90);
                    }
                    None => out.push_str(",,,"),
                }
            }
            out.push('\n');
        }
        out
    }

    /// Both tables as CSV: the [runs](Self::runs_csv), an empty line,
    /// and the [medians](Self::medians_csv). The numbers are the
    /// metrics' own integers, each in its unit.
    #[must_use]
    pub fn to_csv(&self) -> String {
        format!("{}\n{}", self.runs_csv(), self.medians_csv())
    }

    fn deterministic(&self) -> Value {
        json!({
            "scenario": self.scenario,
            "axes": self.axes.iter().map(|(axis, values)| json!({
                "axis": axis,
                "values": values,
            })).collect::<Vec<_>>(),
            "seeds": self.seeds,
            "violations": self.violations(),
            "cells": self.cells,
        })
    }

    /// What follows from the grid alone, as canonical JSON: the same,
    /// byte for byte, on any number of threads.
    #[must_use]
    pub fn deterministic_json(&self) -> String {
        canonical_json(&self.deterministic())
    }

    /// The report as canonical JSON, on one line: `deterministic`, and
    /// `perf`, the time this sweep took.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut text = canonical_json(&json!({
            "deterministic": self.deterministic(),
            "perf": { "wall_ms": self.wall_ms, "threads": self.threads },
        }));
        text.push('\n');
        text
    }

    /// The report as Markdown: the axes and the seeds, a table of the
    /// cells with the load each offers beside the utilisation that
    /// was measured, and a table for every metric with its median and
    /// its 10th to 90th percentile in every cell.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Sweep: {}\n", self.scenario);
        let runs: usize = self.cells.iter().map(|cell| cell.measured.runs.len()).sum();
        let _ = writeln!(
            out,
            "{} cells, {} seeds, {runs} runs, {} invariant violations.\n",
            self.cells.len(),
            self.seeds.len(),
            self.violations(),
        );
        for (axis, values) in &self.axes {
            let _ = writeln!(out, "- `{axis}`: {}", values.join(", "));
        }
        let seeds: Vec<String> = self.seeds.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            out,
            "\nSeeds: {}. Every cell is run with every seed, so that cells differ by their \
             axis values and not by their luck; a figure is the median across the seeds, with \
             the 10th to 90th percentile beside it.\n",
            seeds.join(", ")
        );
        let head = |out: &mut String, columns: &[&str]| {
            let _ = write!(out, "| Cell |");
            for (axis, _) in &self.axes {
                let _ = write!(out, " `{axis}` |");
            }
            for column in columns {
                let _ = write!(out, " {column} |");
            }
            let _ = write!(out, "\n| ---: |");
            for _ in &self.axes {
                let _ = write!(out, " --- |");
            }
            for _ in columns {
                let _ = write!(out, " ---: |");
            }
            let _ = writeln!(out);
        };
        let row = |out: &mut String, cell: &CellResult| {
            let _ = write!(out, "| {} |", cell.index);
            for coordinate in &cell.coordinates {
                let _ = write!(out, " {} |", coordinate.value);
            }
        };
        let range = |metric: &str, spread: &Spread| {
            format!(
                "{} – {}",
                shown(metric, spread.p10),
                shown(metric, spread.p90)
            )
        };

        let _ = writeln!(out, "## Offered load and utilisation\n");
        head(
            &mut out,
            &["Offered load", "Utilisation", "p10 – p90", "Violations"],
        );
        for cell in &self.cells {
            row(&mut out, cell);
            let utilisation = cell.measured.metrics.get("utilisation_bp");
            let _ = writeln!(
                out,
                " {} | {} | {} | {} |",
                shown("utilisation_bp", i64::from(cell.offered_bp)),
                utilisation.map_or_else(|| "–".into(), |s| shown("utilisation_bp", s.median)),
                utilisation.map_or_else(|| "–".into(), |s| range("utilisation_bp", s)),
                cell.measured.violations,
            );
        }
        for metric in self.metric_names() {
            if metric == "utilisation_bp" {
                continue;
            }
            let _ = writeln!(out, "\n## `{metric}`\n");
            head(&mut out, &["Median", "p10 – p90", "Runs"]);
            for cell in &self.cells {
                row(&mut out, cell);
                match cell.measured.metrics.get(metric) {
                    Some(spread) => {
                        let _ = writeln!(
                            out,
                            " {} | {} | {} |",
                            shown(metric, spread.median),
                            range(metric, spread),
                            spread.count
                        );
                    }
                    None => {
                        let _ = writeln!(out, " – | – | 0 |");
                    }
                }
            }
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

/// Runs grids. See the [module documentation](self).
#[derive(Clone, Copy, Debug, Default)]
pub struct Sweep;

impl Sweep {
    /// Runs every cell of `grid` with every seed, on `threads` threads
    /// — 0 is taken as 1 — and sums each cell up.
    ///
    /// The cells are made and validated, and the load of every run
    /// worked out, before anything runs.
    ///
    /// # Errors
    ///
    /// As [`Grid::cells`], and as [`run_scenarios`] for the first run,
    /// in the order of cells and seeds, that failed.
    pub fn run(grid: &Grid, threads: usize) -> Result<SweepReport> {
        let begun = Instant::now();
        let cells = grid.cells()?;
        // The load of every run, from its own arrivals.
        let runs: Vec<Scenario> = cells
            .iter()
            .flat_map(|cell| {
                grid.seeds.iter().map(|seed| {
                    let mut scenario = cell.scenario.clone();
                    scenario.seed = *seed;
                    scenario
                })
            })
            .collect();
        let offered: Vec<OfferedLoad> =
            in_order(&runs, threads, |_, scenario| offered_load(scenario))
                .into_iter()
                .collect::<Result<_>>()?;
        drop(runs);

        let scenarios: Vec<Scenario> = cells.iter().map(|cell| cell.scenario.clone()).collect();
        let measured = measure(&scenarios, &grid.seeds, threads)?;
        let per_cell = grid.seeds.len();
        let cells = cells
            .into_iter()
            .zip(measured)
            .map(|(cell, measured)| {
                let offered = offered[cell.index * per_cell..(cell.index + 1) * per_cell].to_vec();
                let each: Vec<i64> = offered.iter().map(|o| i64::from(o.offered_bp())).collect();
                let median = Spread::of(&each).map_or(0, |spread| spread.median);
                CellResult {
                    index: cell.index,
                    coordinates: cell.coordinates,
                    offered_bp: u32::try_from(median).unwrap_or(u32::MAX),
                    offered,
                    measured,
                }
            })
            .collect::<Vec<_>>();
        let runs = cells.len() * per_cell;
        Ok(SweepReport {
            scenario: grid.base.name.clone(),
            axes: grid
                .axes
                .iter()
                .map(|axis| (axis.kind(), axis.values()))
                .collect(),
            seeds: grid.seeds.clone(),
            cells,
            wall_ms: u64::try_from(begun.elapsed().as_millis()).unwrap_or(u64::MAX),
            threads: threads.clamp(1, runs.max(1)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_simulator::scenario::{ArrivalPattern, WorkloadSource};

    fn base() -> Scenario {
        Scenario::new(
            "base",
            Seed::new(1),
            3_600_000,
            ClusterSource::Preset(ClusterPreset::Tiny),
            WorkloadSource::Synthetic {
                dist: Default::default(),
                arrivals: ArrivalPattern::Poisson {
                    mean_gap_ms: 60_000,
                },
                count: None,
            },
        )
    }

    #[test]
    fn the_cells_are_the_product_of_the_axes_the_last_axis_innermost() {
        let grid = Grid::new(
            base(),
            vec![
                Axis::LoadScaleBp(vec![5_000, 10_000]),
                Axis::Policy(vec![
                    ("x".into(), PolicySource::Default),
                    (
                        "y".into(),
                        PolicySource::Toml("backfill_enabled = false".into()),
                    ),
                    (
                        "z".into(),
                        PolicySource::Toml("preemption_enabled = false".into()),
                    ),
                ]),
            ],
            vec![Seed::new(1)],
        );
        assert_eq!(grid.cell_count(), 6);
        let cells = grid.cells().unwrap();
        let labels: Vec<String> = cells
            .iter()
            .map(|cell| {
                cell.coordinates
                    .iter()
                    .map(|c| c.value.clone())
                    .collect::<Vec<_>>()
                    .join("/")
            })
            .collect();
        assert_eq!(
            labels,
            ["5000/x", "5000/y", "5000/z", "10000/x", "10000/y", "10000/z"]
        );
        assert!(cells.iter().enumerate().all(|(i, cell)| cell.index == i));
        // No axis: the base alone.
        let alone = Grid::new(base(), Vec::new(), vec![Seed::new(1)]);
        assert_eq!(alone.cells().unwrap().len(), 1);
    }

    #[test]
    fn a_label_leaves_out_the_axis_a_line_runs_along() {
        let coordinates = vec![
            Coordinate {
                axis: AxisKind::LoadScaleBp,
                value: "5000".into(),
                number: Some(5_000),
            },
            Coordinate {
                axis: AxisKind::Policy,
                value: "default".into(),
                number: None,
            },
        ];
        assert_eq!(
            label_of(&coordinates, None),
            "load_scale_bp=5000, policy=default"
        );
        assert_eq!(
            label_of(&coordinates, Some(AxisKind::LoadScaleBp)),
            "policy=default"
        );
        assert_eq!(
            label_of(&coordinates[..1], Some(AxisKind::LoadScaleBp)),
            "all"
        );
        assert_eq!(csv("a,b"), "\"a,b\"");
        assert_eq!(preset_name(ClusterPreset::HgxSu), "hgx-su");
    }
}
