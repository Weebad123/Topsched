//! Grids: the cluster as rows of blocks and columns of NVLink
//! domains, with a number in every cell.
//!
//! | Function | The number |
//! | --- | --- |
//! | [`occupancy_grid`] | How full the NVLink domain is, in eighths: a frame's [`fill_eighths`](crate::model::DomainAggregate::fill_eighths). |
//! | [`free_grid`] | Its free GPUs of one model, as the core's capacity index counts them. |
//!
//! A [`Grid`] is written as text — a character a cell, on a ramp of
//! nine shades — or as CSV. [`fragmentation_series`] is not a grid but
//! goes with them: how fragmented the free capacity was, frame by
//! frame.
//!
//! ```
//! # use std::sync::Arc;
//! # use topsched_viz::export::heatmap::occupancy_grid;
//! # use topsched_viz::model::{Frame, FrameInput, JobSlots, Layout};
//! # use topsched_viz::topsched_core::topology::generators::{GeneratorSpec, HgxSuperpodParams};
//! # use topsched_viz::topsched_core::topology::loader::from_spec;
//! # use topsched_viz::topsched_core::topology::spec::TopologySpec;
//! # let spec = TopologySpec::Generated {
//! #     generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
//! # };
//! # let topology = Arc::new(from_spec(&spec).unwrap());
//! # let layout = Layout::new(topology.clone());
//! # let frame = Frame::build(&layout, &FrameInput::new(topology), &mut JobSlots::new());
//! let grid = occupancy_grid(&layout, &frame);
//! // One block, `su0`, of 32 NVLink domains; nothing runs.
//! assert_eq!((grid.rows.len(), grid.rows[0].values.len()), (1, 32));
//! assert!(grid.to_text().starts_with("su0 |"));
//! ```
//!
//! # Whose numbers these are
//!
//! Free capacity and fragmentation are the scheduler's to say. A
//! [`ClusterSnapshot`] has the core's [`CapacityIndex`]; of a frame,
//! [`capacity_of`] makes one — the core's own, told which GPUs are
//! held and which are out of service as the frame's cells show them —
//! and the core's functions are asked. Nothing here counts free GPUs
//! or works out a fragmentation for itself.

use std::borrow::Cow;
use std::fmt::{Display, Write as _};

use topsched_core::index::capacity::{CapacityIndex, Occupancy};
use topsched_core::index::fragmentation;
use topsched_core::index::{ClusterSnapshot, HealthView};
use topsched_core::model::gpu::GpuModel;
use topsched_core::model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_core::model::ids::{AllocationId, DomainId, GpuId, Timestamp};
use topsched_core::model::topology::TopologyLevel;
use topsched_core::topology::Topology;

use crate::model::{
    Block, CellState, Frame, History, Layout, REPORTED_FRAGMENTATION_GROUP,
    REPORTED_FRAGMENTATION_LEVEL,
};

// ---------------------------------------------------------------------
// The grid
// ---------------------------------------------------------------------

/// A row of a [`Grid`]: a block, and the number of each of its NVLink
/// domains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridRow<T> {
    /// The block's name.
    pub label: String,
    /// The block's domain.
    pub block: DomainId,
    /// Its NVLink domains, in the order of their IDs.
    pub domains: Vec<DomainId>,
    /// The number of each, in the same order.
    pub values: Vec<T>,
}

/// Rows of blocks, columns of NVLink domains within a block. See the
/// [module documentation](self).
///
/// The rows need not be of one length: a block has as many columns as
/// it has NVLink domains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid<T> {
    /// What the numbers are, in a few words: the title of a chart.
    pub title: String,
    /// The rows, in the order of the blocks' domains' IDs.
    pub rows: Vec<GridRow<T>>,
}

/// The characters a grid is written with as text, lightest first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Ramp {
    /// Nine shades: a space and the eight block elements, `▁▂▃▄▅▆▇█`.
    #[default]
    Shade,
    /// Ten characters every terminal and every font has:
    /// `" .:-=+*#%@"`. What `--ascii` asks for.
    Ascii,
}

impl Ramp {
    /// The ramp's characters, lightest first.
    #[must_use]
    pub const fn chars(self) -> &'static str {
        match self {
            Self::Shade => " ▁▂▃▄▅▆▇█",
            Self::Ascii => " .:-=+*#%@",
        }
    }

    /// The character of step `step` of nine, 0 to 8: the lightest for
    /// 0 and the darkest for 8, whatever the ramp's length.
    #[must_use]
    pub fn at(self, step: u8) -> char {
        const SHADE: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
        const ASCII: [char; 10] = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];
        let chars: &[char] = match self {
            Self::Shade => &SHADE,
            Self::Ascii => &ASCII,
        };
        let last = chars.len() - 1;
        chars[((usize::from(step.min(8)) * last + 4) / 8).min(last)]
    }
}

/// A number a grid can shade: it says which of nine steps it is.
pub trait Shade: Copy + Display + Ord + Default {
    /// The most a value can be, if that is known whatever the grid
    /// holds; `None` if the scale ends at the grid's largest value.
    const FULL: Option<Self>;

    /// The value as a count.
    fn count(self) -> u64;

    /// The step of nine the value is at on a scale that ends at
    /// `max`: 0 for nothing, 8 for `max`, and never 0 for something.
    fn step(self, max: Self) -> u8 {
        let (value, max) = (self.count(), max.count());
        if value == 0 || max == 0 {
            return 0;
        }
        // Rounded up, so that the least there is still shows.
        (value.min(max) * 8).div_ceil(max) as u8
    }
}

impl Shade for u8 {
    /// Eighths: a domain that is full is at 8.
    const FULL: Option<Self> = Some(8);

    fn count(self) -> u64 {
        u64::from(self)
    }
}

impl Shade for u32 {
    const FULL: Option<Self> = None;

    fn count(self) -> u64 {
        u64::from(self)
    }
}

/// A field of a CSV file: quoted if it holds what would end it.
fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

impl<T: Shade> Grid<T> {
    /// The largest value of the grid; the default of none.
    #[must_use]
    pub fn max(&self) -> T {
        self.rows
            .iter()
            .flat_map(|row| row.values.iter().copied())
            .max()
            .unwrap_or_default()
    }

    /// The value the scale ends at: what the type says is full, or
    /// the grid's largest.
    #[must_use]
    pub fn scale_max(&self) -> T {
        T::FULL.unwrap_or_else(|| self.max())
    }

    /// The most columns a row has.
    #[must_use]
    pub fn width(&self) -> usize {
        self.rows
            .iter()
            .map(|row| row.values.len())
            .max()
            .unwrap_or(0)
    }

    /// The grid as text on the nine shades of [`Ramp::Shade`]: see
    /// [`to_text_with`](Self::to_text_with).
    #[must_use]
    pub fn to_text(&self) -> String {
        self.to_text_with(Ramp::Shade)
    }

    /// The grid as text on [`Ramp::Ascii`]: see
    /// [`to_text_with`](Self::to_text_with).
    #[must_use]
    pub fn to_text_ascii(&self) -> String {
        self.to_text_with(Ramp::Ascii)
    }

    /// The grid as text: a line for every block — its name, and a
    /// character for each of its NVLink domains between two bars —
    /// and a last line that says what the characters stand for.
    ///
    /// ```text
    /// su0 |▁▁█  ▄▄█|
    /// su1 |████▂   |
    /// scale: ' ' = 0; '▁▂▃▄▅▆▇█' = up to 8, in eighths
    /// ```
    #[must_use]
    pub fn to_text_with(&self, ramp: Ramp) -> String {
        let max = self.scale_max();
        let label_width = self
            .rows
            .iter()
            .map(|row| row.label.chars().count())
            .max()
            .unwrap_or(0);
        let mut out = String::new();
        for row in &self.rows {
            let pad = label_width - row.label.chars().count();
            out.push_str(&row.label);
            out.extend(std::iter::repeat_n(' ', pad));
            out.push_str(" |");
            out.extend(row.values.iter().map(|value| ramp.at(value.step(max))));
            out.push_str("|\n");
        }
        let steps: String = (1..=8).map(|step| ramp.at(step)).collect();
        let _ = writeln!(
            out,
            "scale: '{}' = 0; '{steps}' = up to {max}, in eighths",
            ramp.at(0)
        );
        out
    }

    /// The grid as CSV: a header — `block`, and the number of every
    /// column — and a line for every block, its name first. A row
    /// shorter than the widest ends in empty fields.
    #[must_use]
    pub fn to_csv(&self) -> String {
        let width = self.width();
        let mut out = String::from("block");
        for column in 0..width {
            let _ = write!(out, ",{column}");
        }
        out.push('\n');
        for row in &self.rows {
            out.push_str(&csv_field(&row.label));
            for column in 0..width {
                out.push(',');
                if let Some(value) = row.values.get(column) {
                    let _ = write!(out, "{value}");
                }
            }
            out.push('\n');
        }
        out
    }
}

/// A grid of `blocks` with `value` for every NVLink domain.
fn grid_of<T>(title: String, blocks: &[Block], mut value: impl FnMut(DomainId) -> T) -> Grid<T> {
    Grid {
        title,
        rows: blocks
            .iter()
            .map(|block| GridRow {
                label: block.title.clone(),
                block: block.domain,
                domains: block.nvlink_domains.clone(),
                values: block.nvlink_domains.iter().map(|d| value(*d)).collect(),
            })
            .collect(),
    }
}

/// How full every NVLink domain is, in eighths, as `frame` has it:
/// the share of its GPUs an allocation holds, rounded down.
#[must_use]
pub fn occupancy_grid(layout: &Layout, frame: &Frame) -> Grid<u8> {
    grid_of(
        "occupancy, in eighths".to_owned(),
        layout.blocks(),
        |domain| frame.domain(domain).map_or(0, |found| found.fill_eighths),
    )
}

// ---------------------------------------------------------------------
// Free capacity
// ---------------------------------------------------------------------

/// The identity of whoever holds a GPU in a capacity index made of a
/// frame: a frame's cells say that a GPU is held, not by which
/// allocation.
const HELD: &str = "viz-frame";

/// The core's capacity index of the cluster as `frame` shows it:
/// every GPU whose cell an allocation holds is occupied, every GPU
/// whose cell is [`Down`](CellState::Down) is excluded, and every one
/// that is [`FreeAvoid`](CellState::FreeAvoid) is to be avoided. What
/// the index then says of free capacity is what the core says of such
/// a cluster.
///
/// A GPU that is held and out of service at once is held: a frame
/// shows the job. It is not free either way.
#[must_use]
pub fn capacity_of(frame: &Frame) -> CapacityIndex {
    let topology = frame.topology();
    let mut health = HealthView::new(topology);
    for (index, cell) in frame.cells.iter().enumerate() {
        let state = match cell {
            CellState::Down => HealthState::Quarantined,
            CellState::FreeAvoid => HealthState::Degraded,
            _ => continue,
        };
        let record = HealthRecord::new(
            ComponentRef::Gpu(GpuId::new(index as u32)),
            state,
            RiskScore::MIN,
            Vec::new(),
            Timestamp::UNIX_EPOCH,
        );
        // A cell is of a GPU the topology has.
        let _ = health.try_apply(topology, record);
    }
    let mut capacity = CapacityIndex::new(topology, &health);
    let Ok(holder) = HELD.parse::<AllocationId>() else {
        return capacity;
    };
    for (index, cell) in frame.cells.iter().enumerate() {
        let occupancy = match cell {
            CellState::Spare { .. } => Occupancy::Spare(holder.clone()),
            held if held.is_held() => Occupancy::Rank(holder.clone()),
            _ => continue,
        };
        // Each GPU has one cell, and is occupied once.
        let _ = capacity.occupy(topology, GpuId::new(index as u32), occupancy);
    }
    capacity
}

/// Something that knows the cluster's free capacity as the core
/// counts it: a snapshot, which has the core's index, or a frame, of
/// which [`capacity_of`] makes one.
pub trait FreeCapacity {
    /// The core's capacity index of the cluster.
    fn capacity_index(&self) -> Cow<'_, CapacityIndex>;
}

impl FreeCapacity for ClusterSnapshot {
    fn capacity_index(&self) -> Cow<'_, CapacityIndex> {
        Cow::Borrowed(self.capacity())
    }
}

impl FreeCapacity for Frame {
    fn capacity_index(&self) -> Cow<'_, CapacityIndex> {
        Cow::Owned(capacity_of(self))
    }
}

impl FreeCapacity for CapacityIndex {
    fn capacity_index(&self) -> Cow<'_, CapacityIndex> {
        Cow::Borrowed(self)
    }
}

/// The free GPUs of `model` in every NVLink domain of `topology`, as
/// the core's capacity index of `source` counts them
/// ([`CapacityIndex::free`]): nobody holds them, and their health does
/// not exclude them.
///
/// `source` is a [`ClusterSnapshot`] or a [`Frame`] of `topology`.
#[must_use]
pub fn free_grid<S: FreeCapacity + ?Sized>(
    topology: &Topology,
    source: &S,
    model: &GpuModel,
) -> Grid<u32> {
    let capacity = source.capacity_index();
    let known = capacity.model_index(model).is_some();
    grid_of(
        format!("free {model} GPUs"),
        &Block::all(topology),
        |domain| {
            if known {
                capacity.free(domain, model)
            } else {
                0
            }
        },
    )
}

// ---------------------------------------------------------------------
// Fragmentation over time
// ---------------------------------------------------------------------

/// The GPU model most of the cluster's GPUs are of; of several with as
/// many, the first in the models' own order. `None` of a cluster
/// without GPUs.
fn main_model(topology: &Topology) -> Option<GpuModel> {
    let mut counts: std::collections::BTreeMap<&GpuModel, usize> = Default::default();
    for gpu in topology.gpus() {
        *counts.entry(gpu.spec.model()).or_default() += 1;
    }
    let most = counts.values().copied().max()?;
    counts
        .into_iter()
        .find(|(_, count)| *count == most)
        .map(|(model, _)| model.clone())
}

/// How fragmented the free capacity was at every frame `frames`
/// keeps: the time of each, in milliseconds, with the fragmentation
/// in basis points for one job in groups of `group_size` GPUs in one
/// domain at `level` — the core's
/// [`fragmentation_bp`](fragmentation::fragmentation_bp).
///
/// The number is the scheduler's:
///
/// * where a frame's source reported it — a simulation does, for
///   groups of [`REPORTED_FRAGMENTATION_GROUP`] at
///   [`REPORTED_FRAGMENTATION_LEVEL`] — and that is what is asked for,
///   it is the reported number;
/// * otherwise the core's function is asked, of the core's capacity
///   index of the frame ([`capacity_of`]).
///
/// It is for the model most of the cluster's GPUs are of;
/// [`fragmentation_series_of`] takes another.
///
/// Rebuilding a frame and asking the core takes about as long as
/// building the frame did. A frame whose cells are those of the frame
/// before it is not asked about again.
#[must_use]
pub fn fragmentation_series(
    frames: &History,
    level: TopologyLevel,
    group_size: u32,
) -> Vec<(u64, u32)> {
    series(frames, level, group_size, None)
}

/// As [`fragmentation_series`], for the free capacity of `model`. The
/// number a source reported is for the cluster's main model, and is
/// used only if `model` is that one.
#[must_use]
pub fn fragmentation_series_of(
    frames: &History,
    level: TopologyLevel,
    group_size: u32,
    model: &GpuModel,
) -> Vec<(u64, u32)> {
    series(frames, level, group_size, Some(model))
}

fn series(
    frames: &History,
    level: TopologyLevel,
    group_size: u32,
    model: Option<&GpuModel>,
) -> Vec<(u64, u32)> {
    let as_reported =
        (level, group_size) == (REPORTED_FRAGMENTATION_LEVEL, REPORTED_FRAGMENTATION_GROUP);
    let mut out = Vec::with_capacity(frames.len());
    // The cells last asked about, with what the core said of them.
    let mut asked: Option<(Vec<CellState>, u32)> = None;
    for index in frames.first_index()..frames.end_index() {
        let Some(frame) = frames.get(index) else {
            continue;
        };
        let topology = frame.topology();
        let main = main_model(topology);
        let Some(model) = model.or(main.as_ref()) else {
            out.push((frame.time_ms, 0));
            continue;
        };
        let reported = frame
            .summary
            .fragmentation_bp
            .filter(|_| as_reported && main.as_ref() == Some(model));
        let bp = match (reported, &asked) {
            (Some(bp), _) => bp,
            (None, Some((cells, bp))) if *cells == frame.cells => *bp,
            (None, _) => {
                let capacity = capacity_of(&frame);
                let bp = if capacity.model_index(model).is_some() {
                    fragmentation::fragmentation_bp(topology, &capacity, level, model, group_size)
                } else {
                    0
                };
                asked = Some((frame.cells.clone(), bp));
                bp
            }
        };
        out.push((frame.time_ms, bp));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(rows: &[(&str, &[u32])]) -> Grid<u32> {
        Grid {
            title: "test".to_owned(),
            rows: rows
                .iter()
                .enumerate()
                .map(|(place, (label, values))| GridRow {
                    label: (*label).to_owned(),
                    block: DomainId::new(place as u32),
                    domains: (0..values.len() as u32).map(DomainId::new).collect(),
                    values: values.to_vec(),
                })
                .collect(),
        }
    }

    #[test]
    fn a_ramp_has_nine_steps_whatever_its_length() {
        let shade: String = (0..=8).map(|step| Ramp::Shade.at(step)).collect();
        assert_eq!(shade, " ▁▂▃▄▅▆▇█");
        let ascii: String = (0..=8).map(|step| Ramp::Ascii.at(step)).collect();
        // Ten characters on nine steps: one is passed over, and the
        // ends are the ends.
        assert_eq!(ascii, " .:-+*#%@");
        assert_eq!(Ramp::Ascii.chars(), " .:-=+*#%@");
        assert_eq!((Ramp::Shade.at(200), Ramp::Ascii.at(9)), ('█', '@'));
    }

    #[test]
    fn a_value_is_at_a_step_and_never_at_none_if_it_is_something() {
        assert_eq!([0_u8, 1, 4, 8, 9].map(|v| v.step(8)), [0, 1, 4, 8, 8]);
        assert_eq!(
            [0_u32, 1, 9, 36, 71, 72].map(|v| v.step(72)),
            [0, 1, 1, 4, 8, 8]
        );
        assert_eq!((5_u32.step(0), 1_u32.step(1_000_000)), (0, 1));
        assert_eq!(u32::MAX.step(u32::MAX), 8);
    }

    #[test]
    fn a_grid_is_written_as_text_and_as_csv() {
        let grid = grid(&[("su0", &[0, 1, 8, 4]), ("a,\"b\"", &[8, 8])]);
        assert_eq!((grid.max(), grid.scale_max(), grid.width()), (8, 8, 4));
        assert_eq!(
            grid.to_text(),
            "su0   | ▁█▄|\na,\"b\" |██|\nscale: ' ' = 0; '▁▂▃▄▅▆▇█' = up to 8, in eighths\n"
        );
        assert_eq!(
            grid.to_text_ascii(),
            "su0   | .@+|\na,\"b\" |@@|\nscale: ' ' = 0; '.:-+*#%@' = up to 8, in eighths\n"
        );
        assert_eq!(
            grid.to_csv(),
            "block,0,1,2,3\nsu0,0,1,8,4\n\"a,\"\"b\"\"\",8,8,,\n"
        );
        let empty: Grid<u8> = Grid {
            title: String::new(),
            rows: Vec::new(),
        };
        assert_eq!(
            empty.to_text(),
            "scale: ' ' = 0; '▁▂▃▄▅▆▇█' = up to 8, in eighths\n"
        );
        assert_eq!(empty.to_csv(), "block\n");
    }
}
