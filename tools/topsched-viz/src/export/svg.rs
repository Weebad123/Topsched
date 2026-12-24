//! Charts as SVG, written by hand: no chart library, no font files,
//! nothing but text.
//!
//! | Function | Draws |
//! | --- | --- |
//! | [`line_chart`] | Series of points as lines. |
//! | [`sweep_chart`] | A sweep's curves: the median across the seeds as a line, the 10th to 90th percentile as a band. |
//! | [`capacity_chart`] | A capacity study: the points it evaluated, passing and failing, and the bracket the answer lies in. |
//! | [`heatmap_svg`] | A [`Grid`] of counts, shaded. |
//! | [`placement_svg`] | One allocation on the blocks it touches, every GPU of it marked with its rank. |
//!
//! # What every chart keeps to
//!
//! * **Whole numbers.** Every coordinate and every size is an
//!   integer; a scale maps a value to a pixel by integer division, and
//!   the steps between ticks are 1, 2 or 5 times a power of ten,
//!   worked out in integers. No float is ever formatted, so the same
//!   input gives the same bytes on every machine.
//! * **A `viewBox`, a `<title>` and a `<desc>`.** The chart scales to
//!   whatever it is put in, and says what it is to whoever cannot see
//!   it: the title names it, the description gives its series and
//!   their ranges.
//! * **Text of at least 11 px**, in the text colour: a name is never
//!   written in its series' colour, which is for the mark beside it.
//! * **One palette, defined once**: [`OKABE_ITO`], eight colours that
//!   stay apart for the common kinds of colour blindness. Series take
//!   them in a fixed order.
//! * **Never colour alone.** A series has its own marker shape beside
//!   its colour, and its name at the end of its line or in a legend;
//!   a state — passing or failing, held or free, rank or spare — has
//!   a fill pattern, a shape or a word. A heatmap's cells carry their
//!   numbers.
//! * **Escaped text.** Whatever a name holds is written as character
//!   data: `&`, `<`, `>` and quotes are escaped, and characters XML
//!   does not allow are left out.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use topsched_core::model::allocation::Allocation;
use topsched_core::model::ids::{DomainId, GpuId};
use topsched_sim::capacity::{CapacityReport, Outcome};
use topsched_sim::sweep::{SweepReport, XAxis};

use super::heatmap::{Grid, Shade};
use crate::model::{CellState, CellTarget, Frame, Layout, Zoom};
use crate::Result;

// ---------------------------------------------------------------------
// The palette
// ---------------------------------------------------------------------

/// The Okabe-Ito palette: eight colours chosen to stay apart for
/// people with the common kinds of colour blindness. Black, orange,
/// sky blue, bluish green, yellow, blue, vermillion, reddish purple.
/// Every colour a chart gives a series or a state is one of these.
pub const OKABE_ITO: [&str; 8] = [
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
];

/// The order series take the palette's colours in: the ones that
/// stand out against white first, yellow last.
const SERIES_ORDER: [usize; 8] = [5, 1, 3, 6, 7, 2, 0, 4];

const BLUE: &str = OKABE_ITO[5];
const ORANGE: &str = OKABE_ITO[1];
const VERMILLION: &str = OKABE_ITO[6];

/// The colours that are no data: the surface, the text, the quieter
/// text of ticks and notes, and the grid.
const SURFACE: &str = "#FFFFFF";
const INK: &str = "#1A1A1A";
const MUTED: &str = "#595959";
const GRID: &str = "#D9D9D9";

/// One hue from light to dark, for magnitudes: nine steps of blue.
const SEQUENTIAL: [&str; 9] = [
    "#F7FBFF", "#DEEBF7", "#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C",
    "#08306B",
];

const FONT: &str = "Helvetica, Arial, sans-serif";

/// The size of the smallest text, in pixels.
const SMALL: i32 = 11;
const NORMAL: i32 = 12;
const TITLE: i32 = 15;

// ---------------------------------------------------------------------
// Writing SVG
// ---------------------------------------------------------------------

/// `text` as XML character data: the five characters XML takes for
/// markup escaped, and the characters it does not allow left out.
fn esc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' | '\n' | '\r' => out.push(' '),
            c if (c as u32) < 0x20 || c == '\u{FFFE}' || c == '\u{FFFF}' => {}
            c => out.push(c),
        }
    }
    out
}

/// `text` cut to `most` characters, the last an ellipsis if it was
/// longer.
fn cut(text: &str, most: usize) -> String {
    if text.chars().count() <= most {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(most.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// About how wide `text` is at `size` pixels: for leaving room, not
/// for placing anything exactly.
fn width_of(text: &str, size: i32) -> i32 {
    text.chars().count() as i32 * size * 3 / 5
}

/// Where a text is anchored.
#[derive(Clone, Copy)]
enum Anchor {
    Start,
    Middle,
    End,
}

/// An SVG document as it is written.
struct Doc {
    out: String,
}

impl Doc {
    /// A document of `width` by `height` pixels, with its title, its
    /// description, and the patterns states are told apart by.
    fn open(width: i32, height: i32, title: &str, desc: &str) -> Self {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\" \
             width=\"{width}\" height=\"{height}\" role=\"img\" \
             aria-labelledby=\"title desc\" font-family=\"{FONT}\" font-size=\"{NORMAL}\" \
             fill=\"{INK}\">"
        );
        let _ = writeln!(out, "<title id=\"title\">{}</title>", esc(title));
        let _ = writeln!(out, "<desc id=\"desc\">{}</desc>", esc(desc));
        out.push_str(
            "<defs>\n\
             <pattern id=\"hatch\" width=\"6\" height=\"6\" patternUnits=\"userSpaceOnUse\">\
             <path d=\"M0 6L6 0\" stroke=\"#595959\" stroke-width=\"1\"/></pattern>\n\
             <pattern id=\"dots\" width=\"6\" height=\"6\" patternUnits=\"userSpaceOnUse\">\
             <circle cx=\"3\" cy=\"3\" r=\"1\" fill=\"#595959\"/></pattern>\n\
             </defs>\n",
        );
        let _ = writeln!(
            out,
            "<rect x=\"0\" y=\"0\" width=\"{width}\" height=\"{height}\" fill=\"{SURFACE}\"/>"
        );
        Self { out }
    }

    fn finish(mut self) -> String {
        self.out.push_str("</svg>\n");
        self.out
    }

    fn raw(&mut self, text: &str) {
        self.out.push_str(text);
        self.out.push('\n');
    }

    #[allow(clippy::too_many_arguments)]
    fn text(
        &mut self,
        x: i32,
        y: i32,
        size: i32,
        anchor: Anchor,
        fill: &str,
        bold: bool,
        text: &str,
    ) {
        let anchor = match anchor {
            Anchor::Start => "start",
            Anchor::Middle => "middle",
            Anchor::End => "end",
        };
        let weight = if bold { " font-weight=\"bold\"" } else { "" };
        let _ = writeln!(
            self.out,
            "<text x=\"{x}\" y=\"{y}\" font-size=\"{}\" text-anchor=\"{anchor}\" \
             fill=\"{fill}\"{weight}>{}</text>",
            size.max(SMALL),
            esc(text)
        );
    }

    /// A text turned a quarter to the left about its anchor: the
    /// label of a vertical axis.
    fn text_up(&mut self, x: i32, y: i32, text: &str) {
        let _ = writeln!(
            self.out,
            "<text x=\"{x}\" y=\"{y}\" font-size=\"{NORMAL}\" text-anchor=\"middle\" \
             fill=\"{INK}\" transform=\"rotate(-90 {x} {y})\">{}</text>",
            esc(text)
        );
    }

    fn line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, stroke: &str, width: i32) {
        let _ = writeln!(
            self.out,
            "<line x1=\"{x1}\" y1=\"{y1}\" x2=\"{x2}\" y2=\"{y2}\" stroke=\"{stroke}\" \
             stroke-width=\"{width}\"/>"
        );
    }

    /// A rectangle, with `more` attributes and a hover text if it has
    /// one.
    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, more: &str, hover: Option<&str>) {
        let _ = write!(
            self.out,
            "<rect x=\"{x}\" y=\"{y}\" width=\"{}\" height=\"{}\" {more}",
            w.max(0),
            h.max(0)
        );
        match hover {
            Some(hover) => {
                let _ = writeln!(self.out, "><title>{}</title></rect>", esc(hover));
            }
            None => self.out.push_str("/>\n"),
        }
    }

    /// The marker of series `series` at a point: its shape in its
    /// colour, ringed in the surface's colour so that it stands off
    /// what is under it; hollow, the ring is its own colour and the
    /// inside the surface's.
    fn marker(&mut self, series: usize, x: i32, y: i32, hollow: bool, hover: Option<&str>) {
        let colour = colour_of(series);
        let (fill, stroke) = if hollow {
            (SURFACE, colour)
        } else {
            (colour, SURFACE)
        };
        let paint = format!("fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"2\"");
        let points = |points: &[(i32, i32)]| {
            let list: Vec<String> = points
                .iter()
                .map(|(dx, dy)| format!("{},{}", x + dx, y + dy))
                .collect();
            format!("<polygon points=\"{}\" {paint}", list.join(" "))
        };
        let shape = match shape_of(series) {
            0 => format!("<circle cx=\"{x}\" cy=\"{y}\" r=\"4\" {paint}"),
            1 => format!(
                "<rect x=\"{}\" y=\"{}\" width=\"8\" height=\"8\" {paint}",
                x - 4,
                y - 4
            ),
            2 => points(&[(0, -5), (5, 4), (-5, 4)]),
            3 => points(&[(0, -5), (5, 0), (0, 5), (-5, 0)]),
            4 => points(&[(-5, -4), (5, -4), (0, 5)]),
            5 => points(&[
                (-2, -5),
                (2, -5),
                (2, -2),
                (5, -2),
                (5, 2),
                (2, 2),
                (2, 5),
                (-2, 5),
                (-2, 2),
                (-5, 2),
                (-5, -2),
                (-2, -2),
            ]),
            6 => points(&[(-3, -5), (3, -5), (6, 0), (3, 5), (-3, 5), (-6, 0)]),
            _ => points(&[(-6, -3), (6, -3), (6, 3), (-6, 3)]),
        };
        self.out.push_str(&shape);
        match hover {
            Some(hover) => {
                let closing = match shape_of(series) {
                    0 => "circle",
                    1 => "rect",
                    _ => "polygon",
                };
                let _ = writeln!(self.out, "><title>{}</title></{closing}>", esc(hover));
            }
            None => self.out.push_str("/>\n"),
        }
    }
}

/// The colour of series `series`: the palette's, in the series' order,
/// round again after eight.
fn colour_of(series: usize) -> &'static str {
    OKABE_ITO[SERIES_ORDER[series % 8]]
}

/// The marker shape of series `series`: one of eight, and after eight
/// series another for the same colour.
fn shape_of(series: usize) -> usize {
    (series % 8 + series / 8) % 8
}

/// How the line of series `series` is dashed: solid for the first
/// eight, and another dash for every eight after.
fn dash_of(series: usize) -> &'static str {
    match series / 8 % 4 {
        0 => "",
        1 => " stroke-dasharray=\"8 4\"",
        2 => " stroke-dasharray=\"2 4\"",
        _ => " stroke-dasharray=\"8 4 2 4\"",
    }
}

// ---------------------------------------------------------------------
// Scales
// ---------------------------------------------------------------------

/// The smallest of 1, 2 and 5 times a power of ten that takes at most
/// `most` steps to cover `span`: the step between two ticks.
fn nice_step(span: i128, most: i128) -> i128 {
    let needed = (span.max(1) + most.max(1) - 1) / most.max(1);
    let mut power: i128 = 1;
    loop {
        for factor in [1, 2, 5] {
            if factor * power >= needed {
                return factor * power;
            }
        }
        power = power.saturating_mul(10);
    }
}

/// A linear scale from values to pixels, with ticks at nice steps.
#[derive(Clone, Copy, Debug)]
struct Scale {
    /// The value at the scale's start and at its end: multiples of
    /// the step, the first at most the least value and the last at
    /// least the greatest.
    lo: i128,
    hi: i128,
    step: i128,
    /// The pixels the two are at.
    from: i32,
    to: i32,
}

impl Scale {
    /// A scale that covers `min` to `max` — and zero, with
    /// `from_zero` — between the pixels `from` and `to`, with at most
    /// `most` steps between its ticks.
    fn new(min: i128, max: i128, from_zero: bool, from: i32, to: i32, most: i128) -> Self {
        let (mut min, mut max) = (min.min(max), min.max(max));
        if from_zero {
            min = min.min(0);
            max = max.max(0);
        }
        if min == max {
            max = min + 1;
        }
        let step = nice_step(max - min, most);
        let lo = min.div_euclid(step) * step;
        let hi = -((-max).div_euclid(step)) * step;
        Self {
            lo,
            hi,
            step,
            from,
            to,
        }
    }

    /// The pixel of `value`: by integer division, rounded down.
    fn at(&self, value: i128) -> i32 {
        let span = (self.hi - self.lo).max(1);
        let offset = (value - self.lo) * i128::from(self.to - self.from);
        self.from + (offset.div_euclid(span)) as i32
    }

    /// The values of the ticks.
    fn ticks(&self) -> Vec<i128> {
        let count = (self.hi - self.lo) / self.step;
        (0..=count).map(|n| self.lo + n * self.step).collect()
    }

    /// A tick's value in a few characters: thousands as `k` and
    /// millions as `M` where every tick is a whole number of them.
    fn label(&self, value: i128) -> String {
        if self.step % 1_000_000 == 0 {
            format!("{}M", value / 1_000_000)
        } else if self.step % 1_000 == 0 {
            format!("{}k", value / 1_000)
        } else {
            value.to_string()
        }
    }
}

// ---------------------------------------------------------------------
// Lines
// ---------------------------------------------------------------------

/// A named series of points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Series {
    /// What the series is of.
    pub name: String,
    /// Its points, x and y, in the order they are joined in.
    pub points: Vec<(i64, i64)>,
}

/// What the axes of a [`line_chart`] are of.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Axes {
    /// What x is.
    pub x_label: String,
    /// What y is.
    pub y_label: String,
    /// The unit of x; empty for none.
    pub x_unit: String,
    /// The unit of y; empty for none.
    pub y_unit: String,
    /// Whether the y axis starts at zero whatever the values are.
    pub y_from_zero: bool,
}

/// `count` of something, in words: `1 spare`, `4 ranks`.
fn counted(count: usize, one: &str) -> String {
    if count == 1 {
        format!("1 {one}")
    } else {
        format!("{count} {one}s")
    }
}

/// A label with its unit: `wait (ms)`.
fn with_unit(label: &str, unit: &str) -> String {
    if unit.is_empty() {
        label.to_owned()
    } else {
        format!("{label} ({unit})")
    }
}

/// A line of a plot: a series, and the band round it if it has one.
struct Line {
    name: String,
    points: Vec<(i64, i64)>,
    /// For each x, the band's lower and upper edge.
    band: Vec<(i64, i64, i64)>,
}

/// A plot of lines, before it is drawn.
struct Plot {
    title: String,
    /// A line under the title; empty for none.
    subtitle: String,
    axes: Axes,
    lines: Vec<Line>,
}

/// The most series that are named at the ends of their lines; more
/// have a legend.
const DIRECT_LABELS: usize = 6;

/// The most points of a series that each get a marker; a longer
/// series has one at its end.
const MARKED_POINTS: usize = 40;

const PLOT_WIDTH: i32 = 760;
const PLOT_HEIGHT: i32 = 440;
const LEFT: i32 = 76;
const RIGHT: i32 = 180;
const TOP: i32 = 64;
const BOTTOM: i32 = 60;

/// The description of a plot: what it is of, and every series with
/// how many points it has and what it spans.
fn describe(plot: &Plot) -> String {
    let mut desc = format!(
        "Line chart of {} against {}. ",
        with_unit(&plot.axes.y_label, &plot.axes.y_unit),
        with_unit(&plot.axes.x_label, &plot.axes.x_unit)
    );
    if plot.lines.iter().all(|line| line.points.is_empty()) {
        desc.push_str("No data.");
        return desc;
    }
    let _ = write!(desc, "{} series: ", plot.lines.len());
    let parts: Vec<String> = plot
        .lines
        .iter()
        .map(|line| {
            let ys = line.points.iter().map(|(_, y)| *y);
            match (ys.clone().min(), ys.max()) {
                (Some(low), Some(high)) => format!(
                    "{} ({} points, from {low} to {high})",
                    line.name,
                    line.points.len()
                ),
                _ => format!("{} (no points)", line.name),
            }
        })
        .collect();
    desc.push_str(&parts.join("; "));
    desc.push('.');
    desc
}

fn draw(plot: &Plot) -> String {
    let direct = plot.lines.len() <= DIRECT_LABELS;
    let legend_rows = if direct { 0 } else { plot.lines.len() as i32 };
    let height = PLOT_HEIGHT.max(TOP + legend_rows * 18 + BOTTOM);
    let (left, right) = (LEFT, PLOT_WIDTH - RIGHT);
    let (top, bottom) = (TOP, height - BOTTOM);
    let mut doc = Doc::open(PLOT_WIDTH, height, &plot.title, &describe(plot));
    doc.text(left, 28, TITLE, Anchor::Start, INK, true, &plot.title);
    if !plot.subtitle.is_empty() {
        doc.text(left, 46, SMALL, Anchor::Start, MUTED, false, &plot.subtitle);
    }

    // What the axes cover: every point, and every edge of a band.
    let xs = plot
        .lines
        .iter()
        .flat_map(|line| line.points.iter().map(|(x, _)| i128::from(*x)));
    let ys = plot.lines.iter().flat_map(|line| {
        let points = line.points.iter().map(|(_, y)| i128::from(*y));
        let band = line
            .band
            .iter()
            .flat_map(|(_, low, high)| [i128::from(*low), i128::from(*high)]);
        points.chain(band)
    });
    let (Some(x_min), Some(x_max), Some(y_min), Some(y_max)) =
        (xs.clone().min(), xs.max(), ys.clone().min(), ys.max())
    else {
        doc.text(
            (left + right) / 2,
            (top + bottom) / 2,
            NORMAL,
            Anchor::Middle,
            MUTED,
            false,
            "no data",
        );
        return doc.finish();
    };
    let x = Scale::new(x_min, x_max, false, left, right, 8);
    let y = Scale::new(y_min, y_max, plot.axes.y_from_zero, bottom, top, 6);

    // The grid and the axes: quiet, behind everything.
    for tick in y.ticks() {
        let at = y.at(tick);
        doc.line(left, at, right, at, GRID, 1);
        doc.text(
            left - 8,
            at + 4,
            SMALL,
            Anchor::End,
            MUTED,
            false,
            &y.label(tick),
        );
    }
    doc.line(left, bottom, right, bottom, MUTED, 1);
    for tick in x.ticks() {
        let at = x.at(tick);
        doc.line(at, bottom, at, bottom + 5, MUTED, 1);
        doc.text(
            at,
            bottom + 19,
            SMALL,
            Anchor::Middle,
            MUTED,
            false,
            &x.label(tick),
        );
    }
    doc.text(
        (left + right) / 2,
        height - 16,
        NORMAL,
        Anchor::Middle,
        INK,
        false,
        &with_unit(&plot.axes.x_label, &plot.axes.x_unit),
    );
    doc.text_up(
        20,
        (top + bottom) / 2,
        &with_unit(&plot.axes.y_label, &plot.axes.y_unit),
    );

    // The bands, under the lines.
    for (series, line) in plot.lines.iter().enumerate() {
        if line.band.is_empty() {
            continue;
        }
        let upper = line.band.iter().map(|(at, _, high)| (*at, *high));
        let lower = line.band.iter().rev().map(|(at, low, _)| (*at, *low));
        let points: Vec<String> = upper
            .chain(lower)
            .map(|(px, py)| format!("{},{}", x.at(px.into()), y.at(py.into())))
            .collect();
        doc.raw(&format!(
            "<polygon points=\"{}\" fill=\"{}\" fill-opacity=\"0.18\" stroke=\"none\"/>",
            points.join(" "),
            colour_of(series)
        ));
    }
    // The lines, and then the markers on top of all of them.
    for (series, line) in plot.lines.iter().enumerate() {
        if line.points.len() < 2 {
            continue;
        }
        let points: Vec<String> = line
            .points
            .iter()
            .map(|(px, py)| format!("{},{}", x.at((*px).into()), y.at((*py).into())))
            .collect();
        doc.raw(&format!(
            "<polyline points=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"2\" \
             stroke-linejoin=\"round\" stroke-linecap=\"round\"{}/>",
            points.join(" "),
            colour_of(series),
            dash_of(series)
        ));
    }
    for (series, line) in plot.lines.iter().enumerate() {
        let all = line.points.len() <= MARKED_POINTS;
        for (place, (px, py)) in line.points.iter().enumerate() {
            if all || place + 1 == line.points.len() {
                let hover = format!("{}: {py} at {px}", line.name);
                doc.marker(
                    series,
                    x.at((*px).into()),
                    y.at((*py).into()),
                    false,
                    Some(&hover),
                );
            }
        }
    }

    // The names: at the ends of the lines, moved apart where they
    // would run into each other; or in a legend.
    let name_x = right + 14;
    if direct {
        let mut ends: Vec<(i32, usize)> = plot
            .lines
            .iter()
            .enumerate()
            .filter_map(|(series, line)| Some((y.at(line.points.last()?.1.into()), series)))
            .collect();
        ends.sort_unstable();
        let mut placed: Vec<(i32, usize)> = Vec::new();
        for (at, series) in ends {
            let least = placed.last().map_or(top, |(above, _)| above + 15);
            placed.push((at.max(least), series));
        }
        // If the last ran off the bottom, all move up as far as needed.
        let over = placed.last().map_or(0, |(at, _)| (at - bottom).max(0));
        for (at, series) in placed {
            let at = at - over;
            doc.marker(series, name_x, at, false, None);
            let name = &plot.lines[series].name;
            doc.text(
                name_x + 12,
                at + 4,
                NORMAL,
                Anchor::Start,
                INK,
                false,
                &cut(name, 22),
            );
        }
    } else {
        for (series, line) in plot.lines.iter().enumerate() {
            let at = top + 6 + series as i32 * 18;
            doc.raw(&format!(
                "<line x1=\"{}\" y1=\"{at}\" x2=\"{}\" y2=\"{at}\" stroke=\"{}\" \
                 stroke-width=\"2\"{}/>",
                name_x - 8,
                name_x + 16,
                colour_of(series),
                dash_of(series)
            ));
            doc.marker(series, name_x + 4, at, false, None);
            doc.text(
                name_x + 24,
                at + 4,
                NORMAL,
                Anchor::Start,
                INK,
                false,
                &cut(&line.name, 20),
            );
        }
    }
    doc.finish()
}

/// `series` as lines, on the axes `axes` say.
///
/// Each series has its colour and its marker shape. With at most six
/// series each is named at the end of its line; with more there is a
/// legend. A series of at most 40 points has a marker at each; a
/// longer one at its end. Ticks are at steps of 1, 2 or 5 times a
/// power of ten.
///
/// ```
/// use topsched_viz::export::svg::{line_chart, Axes, Series};
///
/// let waits = Series {
///     name: "p99 wait".to_owned(),
///     points: vec![(0, 120), (60, 180), (120, 90)],
/// };
/// let axes = Axes {
///     x_label: "time".to_owned(),
///     x_unit: "s".to_owned(),
///     y_label: "wait".to_owned(),
///     y_unit: "ms".to_owned(),
///     y_from_zero: true,
/// };
/// let svg = line_chart(&[waits], &axes);
/// assert!(svg.starts_with("<svg ") && svg.contains("viewBox=\"0 0 760 440\""));
/// assert!(svg.contains("<title id=\"title\">wait (ms) against time (s)</title>"));
/// ```
#[must_use]
pub fn line_chart(series: &[Series], axes: &Axes) -> String {
    draw(&Plot {
        title: format!(
            "{} against {}",
            with_unit(&axes.y_label, &axes.y_unit),
            with_unit(&axes.x_label, &axes.x_unit)
        ),
        subtitle: String::new(),
        axes: axes.clone(),
        lines: series
            .iter()
            .map(|series| Line {
                name: series.name.clone(),
                points: series.points.clone(),
                band: Vec::new(),
            })
            .collect(),
    })
}

/// The curves of `metric` in `report` against `x_axis`
/// ([`SweepReport::curves`]): for each, the median across the seeds
/// as a line, and the 10th to 90th percentile as a band of the same
/// colour round it.
///
/// # Errors
///
/// [`VizError::Sim`](crate::VizError::Sim) as [`SweepReport::curves`]:
/// the grid has no such axis, the axis is of policies, or no run had
/// the metric.
pub fn sweep_chart(report: &SweepReport, x_axis: XAxis, metric: &str) -> Result<String> {
    let curves = report.curves(x_axis, metric)?;
    let (x_label, x_unit) = match x_axis {
        XAxis::OfferedBp => ("offered load".to_owned(), "bp".to_owned()),
        XAxis::Axis(kind) => (kind.as_str().to_owned(), String::new()),
    };
    let clamp = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
    Ok(draw(&Plot {
        title: format!("{}: {metric} against {x_label}", report.scenario),
        subtitle: format!(
            "line: median of {} seeds; band: 10th to 90th percentile",
            report.seeds.len()
        ),
        axes: Axes {
            x_label,
            x_unit,
            y_label: metric.to_owned(),
            y_unit: String::new(),
            y_from_zero: false,
        },
        lines: curves
            .iter()
            .map(|curve| Line {
                name: curve.label.clone(),
                points: curve
                    .points
                    .iter()
                    .map(|point| (clamp(point.x), point.median))
                    .collect(),
                band: curve
                    .points
                    .iter()
                    .map(|point| (clamp(point.x), point.p10, point.p90))
                    .collect(),
            })
            .collect(),
    }))
}

// ---------------------------------------------------------------------
// A capacity study
// ---------------------------------------------------------------------

/// The points `report`'s study evaluated, against what it varied —
/// the load, the cluster's size, the fault multiplier: a filled
/// marker in the upper lane for a point that passes the service
/// level, a hollow one in the lower lane for one that fails. If the
/// study bracketed its answer, the stretch between the highest point
/// that passes and the lowest that fails is hatched and labelled; any
/// other outcome is said in words.
///
/// If the report is [`non_monotone`](CapacityReport::non_monotone) —
/// a higher point passes while a lower one fails — a note under the
/// chart says so, with the points that show it: the answer rests on
/// an assumption that did not hold.
#[must_use]
pub fn capacity_chart(report: &CapacityReport) -> String {
    const WIDTH: i32 = 760;
    const HEIGHT: i32 = 320;
    let (left, right) = (LEFT + 20, WIDTH - 40);
    let (pass_y, fail_y, axis_y) = (112, 168, 206);
    let what = report.study.point();
    let title = format!("{}: service level against {what}", report.scenario);
    let passing = report
        .evaluations
        .iter()
        .filter(|e| e.verdict.passed)
        .count();
    let mut desc = format!(
        "Capacity study of {}. {} points evaluated against {what}: {passing} pass, {} fail. {}",
        report.scenario,
        report.evaluations.len(),
        report.evaluations.len() - passing,
        report.answer()
    );
    if report.non_monotone {
        desc.push_str(" Not monotone: a higher point passes while a lower one fails.");
    }
    let mut doc = Doc::open(WIDTH, HEIGHT, &title, &desc);
    doc.text(LEFT - 56, 28, TITLE, Anchor::Start, INK, true, &title);
    doc.text(
        LEFT - 56,
        46,
        SMALL,
        Anchor::Start,
        MUTED,
        false,
        &cut(&report.answer(), 120),
    );

    let values = report.evaluations.iter().map(|e| i128::from(e.value));
    let (Some(min), Some(max)) = (values.clone().min(), values.max()) else {
        doc.text(
            WIDTH / 2,
            150,
            NORMAL,
            Anchor::Middle,
            MUTED,
            false,
            "no points evaluated",
        );
        return doc.finish();
    };
    let x = Scale::new(min, max, false, left, right, 8);

    // The lanes, the axis and its ticks.
    for (at, name) in [(pass_y, "passes"), (fail_y, "fails")] {
        doc.line(left, at, right, at, GRID, 1);
        doc.text(left - 12, at + 4, NORMAL, Anchor::End, INK, false, name);
    }
    doc.line(left, axis_y, right, axis_y, MUTED, 1);
    for tick in x.ticks() {
        let at = x.at(tick);
        doc.line(at, axis_y, at, axis_y + 5, MUTED, 1);
        doc.text(
            at,
            axis_y + 19,
            SMALL,
            Anchor::Middle,
            MUTED,
            false,
            &x.label(tick),
        );
    }
    doc.text(
        (left + right) / 2,
        axis_y + 40,
        NORMAL,
        Anchor::Middle,
        INK,
        false,
        what,
    );

    // The bracket: hatched, outlined and named.
    if let Outcome::Bracketed {
        highest_passing,
        lowest_failing,
        resolved,
    } = &report.outcome
    {
        let (from, to) = (
            x.at((*highest_passing).into()),
            x.at((*lowest_failing).into()),
        );
        let (from, to) = (from.min(to), from.max(to));
        doc.rect(
            from,
            pass_y - 22,
            (to - from).max(2),
            fail_y - pass_y + 44,
            &format!("fill=\"url(#hatch)\" stroke=\"{MUTED}\" stroke-width=\"1\""),
            Some(&format!(
                "the threshold is between {highest_passing} and {lowest_failing}"
            )),
        );
        let how = if *resolved { "" } else { " (not resolved)" };
        doc.text(
            ((from + to) / 2).clamp(left + 90, right - 90),
            pass_y - 30,
            SMALL,
            Anchor::Middle,
            INK,
            false,
            &format!("threshold: {highest_passing} to {lowest_failing}{how}"),
        );
    }

    // The points: passing filled, in blue; failing hollow, in
    // vermillion; each in its lane.
    let mut evaluations: Vec<_> = report.evaluations.iter().collect();
    evaluations.sort_by_key(|evaluation| (evaluation.value, evaluation.verdict.passed));
    for evaluation in evaluations {
        let at = x.at(evaluation.value.into());
        let passed = evaluation.verdict.passed;
        let hover = format!(
            "{}: {}",
            evaluation.label,
            if passed { "passes" } else { "fails" }
        );
        let (y, colour) = if passed {
            (pass_y, BLUE)
        } else {
            (fail_y, VERMILLION)
        };
        let fill = if passed { colour } else { SURFACE };
        doc.raw(&format!(
            "<circle cx=\"{at}\" cy=\"{y}\" r=\"6\" fill=\"{fill}\" stroke=\"{colour}\" \
             stroke-width=\"2\"><title>{}</title></circle>",
            esc(&hover)
        ));
    }

    if report.non_monotone {
        doc.text(
            LEFT - 56,
            HEIGHT - 34,
            NORMAL,
            Anchor::Start,
            INK,
            true,
            "Not monotone: a higher point passes while a lower one fails. The threshold is \
             uncertain.",
        );
        let shown = 3;
        let mut pairs: Vec<String> = report
            .non_monotone_points
            .iter()
            .take(shown)
            .map(|pair| format!("fails at {}, passes at {}", pair.fails_at, pair.passes_at))
            .collect();
        let more = report.non_monotone_points.len().saturating_sub(shown);
        if more > 0 {
            pairs.push(format!("and {more} more"));
        }
        if !pairs.is_empty() {
            let pairs = cut(&pairs.join("; "), 120);
            doc.text(
                LEFT - 56,
                HEIGHT - 16,
                SMALL,
                Anchor::Start,
                MUTED,
                false,
                &pairs,
            );
        }
    }
    doc.finish()
}

// ---------------------------------------------------------------------
// A heatmap
// ---------------------------------------------------------------------

/// `grid` as a heatmap called `title`: a row for every block, a cell
/// for every NVLink domain, shaded on one hue from light for nothing
/// to dark for the grid's largest value, with the value written in
/// it; and under it the scale, with the values its ends stand for.
#[must_use]
pub fn heatmap_svg(grid: &Grid<u32>, title: &str) -> String {
    let max = grid.scale_max();
    let digits = max.to_string().len() as i32;
    let (cell_w, cell_h, gap) = ((digits * 7 + 10).max(24), 20, 2);
    let label_w = grid
        .rows
        .iter()
        .map(|row| width_of(&cut(&row.label, 24), SMALL))
        .max()
        .unwrap_or(0)
        + 16;
    let (left, top) = (label_w.max(24), 56);
    let columns = grid.width() as i32;
    let rows = grid.rows.len() as i32;
    let scale_w = 9 * 28;
    let width = (left + columns * (cell_w + gap) + 24)
        .max(left + scale_w + 120)
        .max(width_of(title, TITLE) + 40);
    let height = top + rows * (cell_h + gap) + 76;
    let total: u64 = grid
        .rows
        .iter()
        .flat_map(|row| row.values.iter().map(|value| u64::from(*value)))
        .sum();
    let desc = format!(
        "Heatmap of {}: {rows} blocks of up to {columns} NVLink domains, a cell each, shaded \
         from 0 to {max}; {total} in all.",
        grid.title
    );
    let mut doc = Doc::open(width, height, title, &desc);
    doc.text(16, 28, TITLE, Anchor::Start, INK, true, title);
    doc.text(16, 46, SMALL, Anchor::Start, MUTED, false, &grid.title);
    for (place, row) in grid.rows.iter().enumerate() {
        let y = top + place as i32 * (cell_h + gap);
        doc.text(
            left - 8,
            y + 14,
            SMALL,
            Anchor::End,
            INK,
            false,
            &cut(&row.label, 24),
        );
        for (column, value) in row.values.iter().enumerate() {
            let x = left + column as i32 * (cell_w + gap);
            let step = usize::from(value.step(max));
            let hover = format!("{} column {column}: {value}", row.label);
            doc.rect(
                x,
                y,
                cell_w,
                cell_h,
                &format!("fill=\"{}\"", SEQUENTIAL[step]),
                Some(&hover),
            );
            // The number is what the shade stands for: dark on the
            // light steps, light on the dark.
            let ink = if step >= 5 { SURFACE } else { INK };
            doc.text(
                x + cell_w / 2,
                y + 14,
                SMALL,
                Anchor::Middle,
                ink,
                false,
                &value.to_string(),
            );
        }
    }
    // The scale: the nine steps, and what the ends are.
    let y = top + rows * (cell_h + gap) + 22;
    doc.text(left, y - 6, SMALL, Anchor::Start, MUTED, false, "scale");
    for (step, colour) in SEQUENTIAL.iter().enumerate() {
        doc.rect(
            left + step as i32 * 28,
            y,
            28,
            14,
            &format!("fill=\"{colour}\" stroke=\"{GRID}\" stroke-width=\"1\""),
            None,
        );
    }
    doc.text(left, y + 30, SMALL, Anchor::Start, MUTED, false, "0");
    doc.text(
        left + scale_w,
        y + 30,
        SMALL,
        Anchor::End,
        MUTED,
        false,
        &max.to_string(),
    );
    doc.finish()
}

// ---------------------------------------------------------------------
// A placement
// ---------------------------------------------------------------------

/// The width the blocks of a [`placement_svg`] are laid out for, in
/// character cells.
const PLACEMENT_WIDTH: u16 = 120;

/// The pixels of a character cell of the layout.
const COLUMN: i32 = 16;
const ROW: i32 = 24;

/// What a GPU's cell shows in a placement.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Mark {
    Rank(u32),
    /// A rank as the legend shows it: with `n` for its number.
    AnyRank,
    Spare,
    Other,
    Reserved,
    Down,
    Avoid,
    Free,
}

/// `allocation` on the blocks it touches: each at its Domain zoom —
/// a row for every node, a cell for every GPU — one under the other
/// in the order of their domains' IDs.
///
/// A GPU one of the allocation's ranks runs on is filled and carries
/// the rank's number; a hot spare of it is filled in another colour
/// and marked `S`. Every other GPU is as `frame` shows it, by
/// pattern: hatched if another allocation holds it, dotted if it is
/// reserved, crossed out if it is out of service, outlined in dashes
/// if it is to be avoided, and empty if it is free. A legend under
/// the blocks says so in words.
///
/// What the cluster does not have of the allocation's GPUs is left
/// out, and the description says how many were.
#[must_use]
pub fn placement_svg(layout: &Layout, frame: &Frame, allocation: &Allocation) -> String {
    let mut marks: BTreeMap<GpuId, Mark> = BTreeMap::new();
    for rank in allocation.ranks() {
        marks.insert(rank.gpu, Mark::Rank(rank.rank));
    }
    for spare in allocation.spares() {
        marks.insert(*spare, Mark::Spare);
    }
    let mut blocks: BTreeSet<DomainId> = BTreeSet::new();
    let mut missing = 0;
    for gpu in marks.keys() {
        match layout.zoom_of(CellTarget::Gpu(*gpu)) {
            Some(Zoom::Domain(block)) => {
                blocks.insert(block);
            }
            _ => missing += 1,
        }
    }

    // Where each block goes: one under the other.
    let (left, top) = (16, 64);
    let mut placed = Vec::new();
    let (mut y, mut widest) = (top, 0);
    for block in &blocks {
        let found = layout.layout_for(Zoom::Domain(*block), PLACEMENT_WIDTH);
        placed.push((y, found));
        y += i32::from(found.size.1) * ROW + 20;
        widest = widest.max(i32::from(found.size.0) * COLUMN);
    }
    let title = format!(
        "placement of {} ({}): {}, {}",
        allocation.workload(),
        allocation.id(),
        counted(allocation.ranks().len(), "rank"),
        counted(allocation.spares().len(), "spare")
    );
    let legend_y = y + 8;
    let width = (left + widest + 16)
        .max(720)
        .max(width_of(&title, TITLE) + 40);
    let height = legend_y + 64;
    let mut desc = format!(
        "{} and {} of workload {} in {} of the cluster, each GPU of a rank marked with the \
         rank's number.",
        counted(allocation.ranks().len(), "rank"),
        counted(allocation.spares().len(), "hot spare"),
        allocation.workload(),
        counted(blocks.len(), "block")
    );
    if missing > 0 {
        let _ = write!(
            desc,
            " {missing} of its GPUs are not in this cluster and are left out."
        );
    }
    let mut doc = Doc::open(width, height, &title, &desc);
    doc.text(left, 28, TITLE, Anchor::Start, INK, true, &title);
    doc.text(
        left,
        46,
        SMALL,
        Anchor::Start,
        MUTED,
        false,
        &format!("allocation state: {}", allocation.state()),
    );

    let cell = |doc: &mut Doc, x: i32, y: i32, w: i32, mark: Mark, hover: Option<&str>| {
        let h = ROW - 4;
        match mark {
            Mark::Rank(rank) => {
                doc.rect(x, y, w, h, &format!("fill=\"{BLUE}\""), hover);
                doc.text(
                    x + w / 2,
                    y + 14,
                    SMALL,
                    Anchor::Middle,
                    SURFACE,
                    true,
                    &rank.to_string(),
                );
            }
            Mark::AnyRank => {
                doc.rect(x, y, w, h, &format!("fill=\"{BLUE}\""), hover);
                doc.text(x + w / 2, y + 14, SMALL, Anchor::Middle, SURFACE, true, "n");
            }
            Mark::Spare => {
                doc.rect(x, y, w, h, &format!("fill=\"{ORANGE}\""), hover);
                doc.text(x + w / 2, y + 14, SMALL, Anchor::Middle, INK, true, "S");
            }
            Mark::Other => {
                let paint = format!("fill=\"url(#hatch)\" stroke=\"{MUTED}\" stroke-width=\"1\"");
                doc.rect(x, y, w, h, &paint, hover);
            }
            Mark::Reserved => {
                let paint = format!("fill=\"url(#dots)\" stroke=\"{MUTED}\" stroke-width=\"1\"");
                doc.rect(x, y, w, h, &paint, hover);
            }
            Mark::Down => {
                let paint = format!("fill=\"{SURFACE}\" stroke=\"{INK}\" stroke-width=\"1\"");
                doc.rect(x, y, w, h, &paint, hover);
                doc.line(x, y, x + w, y + h, INK, 1);
                doc.line(x, y + h, x + w, y, INK, 1);
            }
            Mark::Avoid => {
                let paint = format!(
                    "fill=\"{SURFACE}\" stroke=\"{MUTED}\" stroke-width=\"1\" \
                     stroke-dasharray=\"3 2\""
                );
                doc.rect(x, y, w, h, &paint, hover);
            }
            Mark::Free => {
                let paint = format!("fill=\"{SURFACE}\" stroke=\"{GRID}\" stroke-width=\"1\"");
                doc.rect(x, y, w, h, &paint, hover);
            }
        }
    };

    for (offset, found) in placed {
        for group in &found.groups {
            let (x, y) = (
                left + i32::from(group.x) * COLUMN,
                offset + i32::from(group.y) * ROW,
            );
            let (w, h) = (i32::from(group.w) * COLUMN, i32::from(group.h) * ROW);
            doc.rect(
                x + COLUMN / 2,
                y + ROW / 2,
                w - COLUMN,
                h - ROW,
                &format!("fill=\"none\" stroke=\"{MUTED}\" stroke-width=\"1\""),
                None,
            );
            // The title sits on the border, on a patch of the surface.
            let name = cut(&group.title, (group.w as usize).max(4));
            let patch = width_of(&name, SMALL) + 8;
            doc.rect(
                x + COLUMN,
                y + 4,
                patch,
                16,
                &format!("fill=\"{SURFACE}\""),
                None,
            );
            doc.text(
                x + COLUMN + 4,
                y + 16,
                SMALL,
                Anchor::Start,
                INK,
                false,
                &name,
            );
        }
        for label in &found.labels {
            doc.text(
                left + i32::from(label.x) * COLUMN,
                offset + i32::from(label.y) * ROW + 16,
                SMALL,
                Anchor::Start,
                MUTED,
                false,
                &label.text,
            );
        }
        for found in &found.cells {
            let CellTarget::Gpu(gpu) = found.target else {
                continue;
            };
            let state = frame
                .cells
                .get(gpu.get() as usize)
                .copied()
                .unwrap_or_default();
            let mark = marks.get(&gpu).copied().unwrap_or(match state {
                CellState::Free => Mark::Free,
                CellState::FreeAvoid => Mark::Avoid,
                CellState::Down => Mark::Down,
                CellState::Reserved { .. } => Mark::Reserved,
                _ => Mark::Other,
            });
            let hover = match mark {
                Mark::Rank(rank) => format!("gpu {gpu}: rank {rank}"),
                Mark::AnyRank => String::new(),
                Mark::Spare => format!("gpu {gpu}: hot spare"),
                Mark::Other => format!("gpu {gpu}: held by another allocation"),
                Mark::Reserved => format!("gpu {gpu}: reserved"),
                Mark::Down => format!("gpu {gpu}: out of service"),
                Mark::Avoid => format!("gpu {gpu}: free, to be avoided"),
                Mark::Free => format!("gpu {gpu}: free"),
            };
            cell(
                &mut doc,
                left + i32::from(found.x) * COLUMN + 1,
                offset + i32::from(found.y) * ROW + 2,
                i32::from(found.w) * COLUMN - 2,
                mark,
                Some(&hover),
            );
        }
    }

    // The legend: every mark, and the word for it.
    let entries = [
        (Mark::AnyRank, "rank n"),
        (Mark::Spare, "hot spare"),
        (Mark::Other, "held by another"),
        (Mark::Reserved, "reserved"),
        (Mark::Down, "out of service"),
        (Mark::Avoid, "free, avoid"),
        (Mark::Free, "free"),
    ];
    let mut x = left;
    let mut y = legend_y;
    for (mark, word) in entries {
        let needed = 30 + 6 + width_of(word, SMALL) + 18;
        if x + needed > width - 8 {
            x = left;
            y += 26;
        }
        cell(&mut doc, x, y, 30, mark, None);
        doc.text(x + 36, y + 14, SMALL, Anchor::Start, INK, false, word);
        x += needed;
    }
    doc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_one_two_or_five_times_a_power_of_ten() {
        let step = |span: i128, most: i128| nice_step(span, most);
        assert_eq!(
            [step(1, 5), step(5, 5), step(6, 5), step(10, 5)],
            [1, 1, 2, 2]
        );
        assert_eq!(
            [step(11, 5), step(25, 5), step(26, 5), step(50, 5)],
            [5, 5, 10, 10]
        );
        assert_eq!([step(99, 6), step(100, 6), step(1_234, 6)], [20, 20, 500]);
        assert_eq!(step(0, 5), 1);
        assert_eq!(step(i128::from(u64::MAX), 8), 5_000_000_000_000_000_000);
        // Every step is a 1, a 2 or a 5 followed by zeros, and covers
        // the span in at most as many steps as asked.
        for span in (1..5_000).chain([123_456_789, i128::from(i64::MAX)]) {
            for most in [4, 6, 8] {
                let found = step(span, most);
                let text = found.to_string();
                assert!(matches!(text.as_bytes()[0], b'1' | b'2' | b'5'), "{found}");
                assert!(text[1..].bytes().all(|digit| digit == b'0'), "{found}");
                assert!(found * most >= span, "{span} in {most} of {found}");
            }
        }
    }

    #[test]
    fn a_scale_covers_its_values_at_whole_steps() {
        let scale = Scale::new(3, 97, false, 100, 600, 5);
        assert_eq!((scale.lo, scale.hi, scale.step), (0, 100, 20));
        assert_eq!(scale.ticks(), [0, 20, 40, 60, 80, 100]);
        assert_eq!((scale.at(0), scale.at(50), scale.at(100)), (100, 350, 600));
        // Below zero, and upside down as a y axis is.
        let scale = Scale::new(-35, 12, false, 400, 0, 5);
        assert_eq!((scale.lo, scale.hi, scale.step), (-40, 20, 10));
        assert_eq!((scale.at(-40), scale.at(20)), (400, 0));
        // From zero; and one value alone still has a span.
        let scale = Scale::new(4_000, 9_000, true, 0, 100, 5);
        assert_eq!((scale.lo, scale.hi, scale.step), (0, 10_000, 2_000));
        assert_eq!(scale.label(4_000), "4k");
        let scale = Scale::new(7, 7, false, 0, 100, 5);
        assert_eq!((scale.lo, scale.hi), (7, 8));
        // The ends of what an i64 holds do not overflow.
        let scale = Scale::new(i64::MIN.into(), i64::MAX.into(), false, 0, 500, 8);
        assert!(scale.at(i64::MIN.into()) >= 0 && scale.at(i64::MAX.into()) <= 500);
        assert_eq!(
            Scale::new(0, 6_000_000, false, 0, 1, 6).label(2_000_000),
            "2M"
        );
    }

    #[test]
    fn text_is_escaped_and_cut() {
        assert_eq!(esc("a<b>&\"c'"), "a&lt;b&gt;&amp;&quot;c&apos;");
        assert_eq!(esc("line\nbreak\u{1}\u{FFFF}"), "line break");
        assert_eq!(cut("short", 10), "short");
        assert_eq!(cut("much too long", 6), "much …");
    }

    #[test]
    fn series_take_the_palette_in_a_fixed_order_with_a_shape_each() {
        let colours: Vec<&str> = (0..8).map(colour_of).collect();
        let mut sorted = colours.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 8, "eight series, eight colours");
        assert_eq!(colours[0], "#0072B2");
        assert_eq!(colours[7], "#F0E442", "yellow last");
        // The ninth has the first's colour, and another shape and dash.
        assert_eq!(colour_of(8), colour_of(0));
        assert_ne!(shape_of(8), shape_of(0));
        assert_ne!(dash_of(8), dash_of(0));
        let pairs: BTreeSet<(usize, &str, &str)> = (0..32)
            .map(|series| (shape_of(series), colour_of(series), dash_of(series)))
            .collect();
        assert_eq!(pairs.len(), 32);
    }
}
