//! The terminal UI: the cluster, its queues and its events, drawn in
//! a terminal and moved about in with the keyboard.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`theme`] | How things look: [`Theme`], in colour, in one colour, or in plain ASCII; the glyph of every cell state; the legend. |
//! | [`cluster_view`] | The cluster at the current zoom, with a cursor, a details pane and the selected workload outlined. |
//! | [`queue_view`] | The queues, and the workloads that wait. |
//! | [`events_view`] | The event log. |
//! | [`app`] | The application: its [state](app::AppState) and what a [key](app::handle_key) does to it, the loop, and the entry points [`run_sim`], [`run_replay`], [`run_live`] and [`run`]. |
//!
//! # What the views draw
//!
//! A view draws a [`Frame`](crate::model::Frame) and what the model
//! says of it — [`gpu_detail`](crate::model::Frame::gpu_detail),
//! [`domain_detail`](crate::model::Frame::domain_detail),
//! [`workload_detail`](crate::model::Frame::workload_detail) — laid
//! out by a [`Layout`](crate::model::Layout). It reads nothing else:
//! no view names a crate of the scheduler, and what it shows of the
//! scheduler's it has from the model. Where frames come from is the
//! application's business, and it knows them only as a
//! [`FrameSource`](crate::model::FrameSource).
//!
//! # Nothing by colour alone
//!
//! Every state has a glyph of its own, the selected workload is
//! outlined with brackets, the cursor is in reverse video, and a
//! warning is marked and in capitals. The colours add to that and are
//! never needed: [`ThemeMode::Mono`] draws the same screen without
//! them, and [`ThemeMode::Ascii`] without anything but ASCII.

pub mod app;
pub mod cluster_view;
pub mod events_view;
pub mod queue_view;
pub mod theme;

pub use self::app::{
    draw, guarded, handle_key, run, run_live, run_replay, run_sim, run_with, App, AppOptions,
    AppState, Background, Direction, Effect, Focus, HistoryOptions, Input, InputEvent, Key,
    RunReport, SourceInfo, TerminalHandle, Tick,
};
pub use self::cluster_view::{ClusterView, ClusterViewState};
pub use self::events_view::{EventsView, EventsViewState, KindFilter};
pub use self::queue_view::{PendingSort, QueueView, QueueViewState};
pub use self::theme::{Legend, Theme, ThemeMode};

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Style;

use crate::model::ClockKind;

/// Writes `text` at `(x, y)` in `clip`, as far as it fits: nothing
/// is written outside `clip`. Returns the column after the last one
/// written.
pub(crate) fn put(buf: &mut Buffer, clip: Rect, x: u16, y: u16, text: &str, style: Style) -> u16 {
    if y < clip.y || y >= clip.bottom() || x < clip.x || x >= clip.right() {
        return x;
    }
    let room = usize::from(clip.right() - x);
    let (end, _) = buf.set_stringn(x, y, text, room, style);
    end
}

/// Writes the character `ch` at `(x, y)` if that is inside `clip`.
/// The coordinates may be anywhere: what is outside is left alone.
pub(crate) fn dot(buf: &mut Buffer, clip: Rect, x: i32, y: i32, ch: char, style: Style) {
    let inside = x >= i32::from(clip.x)
        && x < i32::from(clip.right())
        && y >= i32::from(clip.y)
        && y < i32::from(clip.bottom());
    if inside {
        if let Some(cell) = buf.cell_mut((x as u16, y as u16)) {
            cell.set_char(ch).set_style(style);
        }
    }
}

/// Blanks `area`.
pub(crate) fn clear(buf: &mut Buffer, area: Rect) {
    for y in area.y..area.bottom() {
        for x in area.x..area.right() {
            if let Some(cell) = buf.cell_mut((x, y)) {
                cell.reset();
            }
        }
    }
}

/// Draws a box round `area` with `title` on its top border, marked if
/// the pane has the focus, and returns what is inside it.
pub(crate) fn pane(
    buf: &mut Buffer,
    area: Rect,
    title: &str,
    theme: &Theme,
    focused: bool,
) -> Rect {
    if area.width < 2 || area.height < 2 {
        return Rect::new(area.x, area.y, 0, 0);
    }
    let lines = theme.box_chars();
    let style = if focused {
        theme.strong()
    } else {
        theme.faint()
    };
    let (right, bottom) = (area.right() - 1, area.bottom() - 1);
    for x in area.x + 1..right {
        dot(buf, area, x.into(), area.y.into(), lines.horizontal, style);
        dot(buf, area, x.into(), bottom.into(), lines.horizontal, style);
    }
    for y in area.y + 1..bottom {
        dot(buf, area, area.x.into(), y.into(), lines.vertical, style);
        dot(buf, area, right.into(), y.into(), lines.vertical, style);
    }
    dot(
        buf,
        area,
        area.x.into(),
        area.y.into(),
        lines.top_left,
        style,
    );
    dot(
        buf,
        area,
        right.into(),
        area.y.into(),
        lines.top_right,
        style,
    );
    dot(
        buf,
        area,
        area.x.into(),
        bottom.into(),
        lines.bottom_left,
        style,
    );
    dot(
        buf,
        area,
        right.into(),
        bottom.into(),
        lines.bottom_right,
        style,
    );
    let mark = if focused { theme.focus_mark() } else { ' ' };
    let title = format!(" {mark} {title} ");
    let top = Rect::new(area.x + 1, area.y, area.width - 2, 1);
    put(
        buf,
        top,
        area.x + 1,
        area.y,
        &fit(&title, usize::from(top.width), theme),
        theme.title(focused),
    );
    Rect::new(area.x + 1, area.y + 1, area.width - 2, area.height - 2)
}

/// `text` in at most `width` columns: as it is, or cut, its last
/// column the theme's mark for something left out.
pub(crate) fn fit(text: &str, width: usize, theme: &Theme) -> String {
    if text.chars().count() <= width {
        return text.to_owned();
    }
    if width == 0 {
        return String::new();
    }
    let mut out: String = text.chars().take(width - 1).collect();
    out.push(theme.ellipsis());
    out
}

/// A span of time in a few characters: `45s`, `3m05s`, `2h07m`,
/// `3d04h`.
#[must_use]
pub fn span_text(ms: u64) -> String {
    let seconds = ms / 1_000;
    let (days, hours, minutes) = (seconds / 86_400, seconds / 3_600, seconds / 60);
    if days > 0 {
        format!("{days}d{:02}h", hours % 24)
    } else if hours > 0 {
        format!("{hours}h{:02}m", minutes % 60)
    } else if minutes > 0 {
        format!("{minutes}m{:02}s", seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

/// A moment on a source's clock: of a simulation the time since its
/// start, `h:mm:ss`; of a wall clock the time of day in UTC,
/// `hh:mm:ssZ`.
#[must_use]
pub fn clock_text(time_ms: u64, clock: ClockKind) -> String {
    let seconds = time_ms / 1_000;
    let (minutes, second) = (seconds / 60 % 60, seconds % 60);
    match clock {
        ClockKind::Virtual => format!("{}:{minutes:02}:{second:02}", seconds / 3_600),
        ClockKind::Wall => format!("{:02}:{minutes:02}:{second:02}Z", seconds / 3_600 % 24),
    }
}

/// A basis-point share as a percentage with one decimal: `70.0%`.
#[must_use]
pub fn percent_text(bp: u32) -> String {
    format!("{}.{}%", bp / 100, bp % 100 / 10)
}

/// The name of a value of one of the model's enums, as its `Debug`
/// has it, in lower case with hyphens: `NvlinkDomain` is
/// `nvlink-domain`.
pub(crate) fn kebab(value: &impl std::fmt::Debug) -> String {
    let name = format!("{value:?}");
    let mut out = String::with_capacity(name.len() + 4);
    for (place, c) in name.chars().enumerate() {
        if c.is_ascii_uppercase() && place > 0 {
            out.push('-');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_and_clocks_are_short() {
        let spans = [0, 45_000, 185_000, 7_620_000, 273_600_000].map(span_text);
        assert_eq!(spans, ["0s", "45s", "3m05s", "2h07m", "3d04h"]);
        assert_eq!(clock_text(725_250, ClockKind::Virtual), "0:12:05");
        assert_eq!(clock_text(94_210_000, ClockKind::Virtual), "26:10:10");
        // Thursday 24 December 2026, 10:15:02 UTC.
        assert_eq!(clock_text(1_798_107_302_000, ClockKind::Wall), "10:15:02Z");
        assert_eq!(
            [0, 7_000, 12_345, 10_000].map(percent_text),
            ["0.0%", "70.0%", "123.4%", "100.0%"]
        );
    }

    #[test]
    fn names_are_in_lower_case_with_hyphens() {
        #[derive(Debug)]
        enum Level {
            NvlinkDomain,
            Leaf,
        }
        assert_eq!(kebab(&Level::NvlinkDomain), "nvlink-domain");
        assert_eq!(kebab(&Level::Leaf), "leaf");
    }

    #[test]
    fn text_is_cut_to_fit() {
        let (colour, ascii) = (Theme::new(ThemeMode::Color), Theme::new(ThemeMode::Ascii));
        assert_eq!(fit("short", 10, &colour), "short");
        assert_eq!(fit("much too long", 6, &colour), "much …");
        assert_eq!(fit("much too long", 6, &ascii), "much ~");
        assert_eq!(fit("x", 0, &colour), "");
    }

    /// The views draw frames and what the model says of them: none
    /// names a crate of the scheduler.
    #[test]
    fn no_view_names_a_scheduler_crate() {
        let views = [
            ("theme.rs", include_str!("theme.rs")),
            ("cluster_view.rs", include_str!("cluster_view.rs")),
            ("queue_view.rs", include_str!("queue_view.rs")),
            ("events_view.rs", include_str!("events_view.rs")),
        ];
        for (name, source) in views {
            for scheduler in [
                "topsched_core",
                "topsched_runtime",
                "topsched_simulator",
                "topsched_sim",
            ] {
                let used = source
                    .lines()
                    .filter(|line| !line.trim_start().starts_with("//"))
                    .any(|line| line.contains(scheduler));
                assert!(!used, "{name} names {scheduler}");
            }
        }
    }
}
