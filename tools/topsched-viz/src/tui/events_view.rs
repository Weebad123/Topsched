//! The event log.
//!
//! A line for every event the frame has, the newest at the bottom:
//! its time on the source's clock — the time since the start of a
//! simulation, or the time of day of a live server — its kind, the
//! workload it is about, and what happened.
//!
//! # Following
//!
//! The log *follows*: the newest events are on show, and as more come
//! the log moves up. Scrolling up stops that — the lines stay where
//! they are while they are read, whatever comes in below — and `End`
//! starts it again.
//!
//! # Filters
//!
//! The log shows [every kind](KindFilter::All) of event, or one:
//! the scheduler's decisions, its notices, the faults, or the
//! warnings — and with them the violations of the scheduler's
//! invariants. It can be held to the events about the selected
//! workload as well.
//!
//! # What must not be overlooked
//!
//! A warning's line begins with `!`, a violation's with `!!`; their
//! kinds are written in capitals, and the lines are bold. None of
//! that is a colour.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::widgets::StatefulWidget;

use super::theme::Theme;
use super::{clock_text, fit, pane, put};
use crate::model::{ClockKind, EventKind, EventRow, Frame, WorkloadId};

/// Which kinds of event the log shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KindFilter {
    /// Every kind.
    #[default]
    All,
    /// The scheduler's decisions.
    Decisions,
    /// What the scheduler told the world outside.
    Notices,
    /// Faults, and hardware that changed its health.
    Faults,
    /// Warnings, and violations of the scheduler's invariants.
    Warnings,
}

impl KindFilter {
    /// Every filter, in the order of their keys: `0` to `4`.
    pub const ALL: [Self; 5] = [
        Self::All,
        Self::Decisions,
        Self::Notices,
        Self::Faults,
        Self::Warnings,
    ];

    /// The filter in a word.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Decisions => "decisions",
            Self::Notices => "notices",
            Self::Faults => "faults",
            Self::Warnings => "warnings",
        }
    }

    /// Whether the filter lets an event of `kind` through.
    #[must_use]
    pub const fn admits(self, kind: EventKind) -> bool {
        match self {
            Self::All => true,
            Self::Decisions => matches!(kind, EventKind::Decision),
            Self::Notices => matches!(kind, EventKind::Notice),
            Self::Faults => matches!(kind, EventKind::Fault),
            Self::Warnings => kind.is_alarm(),
        }
    }
}

/// Where the event log stands.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EventsViewState {
    /// Whether the log follows the newest events.
    pub follow: bool,
    /// Which kinds are shown.
    pub filter: KindFilter,
    /// Whether only the events about the selected workload are shown.
    pub only_selected: bool,
    /// Lines to scroll by when the log is next drawn: up if below
    /// zero. What the keys add to; the view takes it.
    pub scroll: i32,
    /// The line at the top while the log does not follow: the time of
    /// its event, and which of the events of that time it is.
    pub anchor: Option<(u64, usize)>,
}

impl Default for EventsViewState {
    /// Following, every kind, about any workload.
    fn default() -> Self {
        Self {
            follow: true,
            filter: KindFilter::All,
            only_selected: false,
            scroll: 0,
            anchor: None,
        }
    }
}

impl EventsViewState {
    /// Scrolls by `lines`, up if below zero. Scrolling up stops the
    /// log following; scrolling down while it follows does nothing.
    pub fn scroll_by(&mut self, lines: i32) {
        if lines < 0 {
            self.follow = false;
        }
        if !self.follow {
            self.scroll = self.scroll.saturating_add(lines);
        }
    }

    /// Follows the newest events again.
    pub fn follow(&mut self) {
        self.follow = true;
        self.scroll = 0;
        self.anchor = None;
    }

    /// The events of `frame` the state's filters let through, oldest
    /// first.
    #[must_use]
    pub fn rows<'a>(&self, frame: &'a Frame, selection: Option<&WorkloadId>) -> Vec<&'a EventRow> {
        frame
            .recent
            .iter()
            .filter(|row| self.filter.admits(row.kind))
            .filter(|row| {
                !self.only_selected || (selection.is_some() && row.workload.as_ref() == selection)
            })
            .collect()
    }
}

/// The kind of an event as the log writes it: a word, in capitals for
/// what must not be overlooked.
#[must_use]
pub const fn kind_word(kind: EventKind) -> &'static str {
    match kind {
        EventKind::Submission => "submit",
        EventKind::Decision => "decide",
        EventKind::Notice => "notice",
        EventKind::Signal => "signal",
        EventKind::Fault => "fault",
        EventKind::Warning => "WARNING",
        EventKind::Violation => "VIOLATION",
        _ => "note",
    }
}

/// The mark a line of `kind` begins with: `!` for a warning, `!!`
/// for a violation, nothing otherwise.
#[must_use]
pub const fn kind_mark(kind: EventKind) -> &'static str {
    match kind {
        EventKind::Warning => "! ",
        EventKind::Violation => "!!",
        _ => "  ",
    }
}

/// An event as a line of the log.
#[must_use]
pub fn event_line(row: &EventRow, clock: ClockKind) -> String {
    let about = row
        .workload
        .as_ref()
        .map_or_else(String::new, |workload| format!("{workload}: "));
    format!(
        "{} {} {:<9} {about}{}",
        kind_mark(row.kind),
        clock_text(row.time_ms, clock),
        kind_word(row.kind),
        row.text
    )
}

/// The event log, as a widget. See the [module documentation](self).
#[derive(Clone, Copy, Debug)]
pub struct EventsView<'a> {
    /// The frame.
    pub frame: &'a Frame,
    /// How it is drawn.
    pub theme: &'a Theme,
    /// The selected workload.
    pub selection: Option<&'a WorkloadId>,
    /// Whose clock the events' times are on.
    pub clock: ClockKind,
    /// Whether the view has the focus.
    pub focused: bool,
}

impl StatefulWidget for EventsView<'_> {
    type State = EventsViewState;

    fn render(self, area: Rect, buf: &mut Buffer, state: &mut EventsViewState) {
        let theme = self.theme;
        let rows = state.rows(self.frame, self.selection);
        let mut title = format!(
            "events: {}",
            if state.follow {
                "following"
            } else {
                "held (End follows)"
            }
        );
        if state.filter != KindFilter::All {
            title.push_str(&format!(", {} only", state.filter.as_str()));
        }
        if state.only_selected {
            match self.selection {
                Some(workload) => title.push_str(&format!(", about {workload}")),
                None => title.push_str(", about the selected workload (none is)"),
            }
        }
        let inner = pane(buf, area, &title, theme, self.focused);
        if inner.height == 0 || inner.width == 0 {
            return;
        }
        let height = usize::from(inner.height);
        let last_top = rows.len().saturating_sub(height);

        // The line at the top: the newest that fit, or where the log
        // was left, moved by what the keys asked for.
        let top = if state.follow {
            state.scroll = 0;
            state.anchor = None;
            last_top
        } else {
            let held = state.anchor.map_or(last_top, |(time, nth)| {
                // The first event of that time, and `nth` on from it;
                // if those have gone from the log, the oldest there is.
                let first = rows.partition_point(|row| row.time_ms < time);
                (first + nth).min(last_top)
            });
            let moved = held as i64 + i64::from(state.scroll);
            let top = moved.clamp(0, last_top as i64) as usize;
            state.scroll = 0;
            state.anchor = rows.get(top).map(|row| {
                let first = rows.partition_point(|other| other.time_ms < row.time_ms);
                (row.time_ms, top - first)
            });
            top
        };

        if rows.is_empty() {
            let none = if self.frame.recent.is_empty() {
                "nothing has happened yet"
            } else {
                "no event passes the filters"
            };
            put(buf, inner, inner.x, inner.y, none, theme.faint());
            return;
        }
        let width = usize::from(inner.width);
        for (row, y) in rows.iter().skip(top).zip(inner.y..inner.bottom()) {
            let style = if row.kind.is_alarm() {
                theme.alarm()
            } else if self.selection.is_some() && row.workload.as_ref() == self.selection {
                theme.strong()
            } else {
                Style::new()
            };
            put(
                buf,
                inner,
                inner.x,
                y,
                &fit(&event_line(row, self.clock), width, theme),
                style,
            );
        }
        // How far up the log is held.
        if !state.follow {
            let place = format!(
                " {}-{} of {} ",
                top + 1,
                (top + height).min(rows.len()),
                rows.len()
            );
            let x = area.right().saturating_sub(place.len() as u16 + 2);
            put(buf, area, x, area.bottom() - 1, &place, theme.faint());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filter_lets_its_kinds_through() {
        let kinds = [
            EventKind::Submission,
            EventKind::Decision,
            EventKind::Notice,
            EventKind::Signal,
            EventKind::Fault,
            EventKind::Note,
            EventKind::Warning,
            EventKind::Violation,
        ];
        let admitted = |filter: KindFilter| -> Vec<EventKind> {
            kinds
                .into_iter()
                .filter(|kind| filter.admits(*kind))
                .collect()
        };
        assert_eq!(admitted(KindFilter::All), kinds);
        assert_eq!(admitted(KindFilter::Decisions), [EventKind::Decision]);
        assert_eq!(admitted(KindFilter::Notices), [EventKind::Notice]);
        assert_eq!(admitted(KindFilter::Faults), [EventKind::Fault]);
        assert_eq!(
            admitted(KindFilter::Warnings),
            [EventKind::Warning, EventKind::Violation]
        );
        assert_eq!(
            KindFilter::ALL.map(KindFilter::as_str),
            ["all", "decisions", "notices", "faults", "warnings"]
        );
    }

    #[test]
    fn what_must_not_be_overlooked_is_marked_and_in_capitals() {
        let line = |kind: EventKind| {
            event_line(
                &EventRow {
                    time_ms: 3_725_000,
                    kind,
                    workload: None,
                    text: "something".to_owned(),
                },
                ClockKind::Virtual,
            )
        };
        assert_eq!(line(EventKind::Decision), "   1:02:05 decide    something");
        assert_eq!(line(EventKind::Warning), "!  1:02:05 WARNING   something");
        assert_eq!(line(EventKind::Violation), "!! 1:02:05 VIOLATION something");
        for kind in [
            EventKind::Submission,
            EventKind::Notice,
            EventKind::Signal,
            EventKind::Fault,
            EventKind::Note,
        ] {
            assert!(line(kind).starts_with("   ") && line(kind) == line(kind).to_lowercase());
        }
    }

    #[test]
    fn scrolling_up_stops_the_log_following_and_end_starts_it_again() {
        let mut state = EventsViewState::default();
        assert!(state.follow);
        // Down while following: nothing to scroll to.
        state.scroll_by(3);
        assert_eq!((state.follow, state.scroll), (true, 0));
        state.scroll_by(-1);
        assert_eq!((state.follow, state.scroll), (false, -1));
        state.scroll_by(-10);
        state.scroll_by(4);
        assert_eq!((state.follow, state.scroll), (false, -7));
        state.anchor = Some((5, 0));
        state.follow();
        assert_eq!(state, EventsViewState::default());
    }
}
