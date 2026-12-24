//! The application: what is on the screen, what a key does, and the
//! loop that keeps both going.
//!
//! ```no_run
//! use topsched_viz::topsched_simulator::scenario::Scenario;
//! use topsched_viz::tui::{run_sim, AppOptions, Theme, ThemeMode};
//!
//! let scenario = Scenario::load("scenarios/nvl72-mixed.yaml")?;
//! let opts = AppOptions {
//!     theme: Theme::from_env(ThemeMode::Color, std::env::vars()),
//!     ..AppOptions::default()
//! };
//! run_sim(scenario, opts)?;
//! # Ok::<(), topsched_viz::VizError>(())
//! ```
//!
//! # The screen
//!
//! ```text
//! ┌ ▸ cluster / su0 ─────────────────────┐┌   queues ──────────────┐
//! │                                      ││                        │
//! │  the cluster view, three fifths      │└────────────────────────┘
//! │  of the width                        │┌   events ──────────────┐
//! │                                      ││                        │
//! └──────────────────────────────────────┘└────────────────────────┘
//!  the source │ time │ speed │ paused or running │ following │ lag
//!  the summary: GPUs, running, committing, down, pending     message
//! ```
//!
//! # The keys
//!
//! [`KEYS`] is the list, and what `?` shows. In short: `q` quits,
//! `Tab` moves the focus from pane to pane, `Space` pauses, `n` steps,
//! `+` and `-` change the speed, `[` and `]` go back and forth in
//! history, `z` and `Z` zoom, `/` searches for a workload, `f`
//! follows, `e` exports and `Esc` clears the selection; the arrows and
//! `Enter` belong to the pane that has the focus.
//!
//! A key the source has no control for — pausing a live server — says
//! so in the status bar, "pause is not available in live mode", and
//! does nothing else.
//!
//! # State, keys and effects
//!
//! What the application shows is an [`AppState`]: the focus, the
//! selection, the zoom and the cursor, the scroll of every pane, the
//! place in history, the message. It is plain data, and
//! [`handle_key`] is a function of it and a [`Key`] alone: it changes
//! the state and returns an [`Effect`] for what the state cannot do by
//! itself — move the cursor on the layout, tell the source something,
//! write a file. So what a key does is tested without a terminal, a
//! source or a clock.
//!
//! # The loop
//!
//! [`run_with`] goes round:
//!
//! 1. **Input**: every key that waits is handled. With nothing new
//!    from the source the loop waits a few milliseconds for a key;
//!    while the source is busy it does not wait at all.
//! 2. **The source** is [polled](FrameSource::poll) once. It runs on
//!    a thread of its own — a [`Background`] — where each of its
//!    polls is held to the [budget](AppOptions::poll_budget), so the
//!    loop's poll takes what is there and never waits.
//! 3. **A frame** is built of a new input, and pushed into the
//!    [`History`].
//! 4. **The screen** is drawn if something changed: for new frames at
//!    most [`fps`](AppOptions::fps) times a second, and for a key at
//!    once — a key is not kept waiting for the next frame — but no
//!    more often than every [`KEY_REDRAW`].
//!
//! Drawing never waits for the source: the screen answers while a
//! simulation runs flat out, however long one of its events takes —
//! and a single cycle of the scheduler on a busy cluster can take a
//! good part of a second.
//!
//! # The terminal
//!
//! [`run`] puts the terminal into raw mode on the alternate screen,
//! and [`guarded`] sees that it is put back however the loop ends: at
//! its end, on an error, and on a panic — a panic hook puts the
//! terminal back *before* the panic's message is printed, so that the
//! message is on a screen that can be read.

use std::collections::BTreeSet;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ratatui::backend::{Backend, CrosstermBackend};
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::crossterm::{cursor, execute};
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::widgets::StatefulWidget;
use ratatui::Terminal;

use topsched_core::topology::Topology;
use topsched_runtime::client::{ClientConfig, RuntimeClient};
use topsched_simulator::replay::ReplayFile;
use topsched_simulator::scenario::Scenario;

pub use super::cluster_view::Direction;
use super::cluster_view::{ClusterView, ClusterViewState};
use super::events_view::{EventsView, EventsViewState, KindFilter};
use super::queue_view::{sorted_pending, QueueView, QueueViewState};
use super::theme::Theme;
use super::{clear, clock_text, fit, pane, percent_text, put};
use crate::export::json::{canonical, frame_json};
use crate::export::svg::placement_svg;
use crate::model::{
    CellTarget, ControlCmd, Frame, FrameInput, FrameSource, GapStream, History, JobSlots, Layout,
    LiveFeed, LiveFeedConfig, PollBudget, ReplayFeed, SimFeed, SourceControls, SourceMode,
    SourceStatus, SourceUpdate, Speed, StepKind, WorkloadId, Zoom, DEFAULT_CAP_BYTES,
    DEFAULT_KEYFRAME_EVERY,
};
use crate::{Result, VizError};

// ---------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------

/// How much history the application keeps: the settings of its
/// [`History`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HistoryOptions {
    /// How many frames lie between two keyframes.
    pub keyframe_every: u32,
    /// How many bytes the history may weigh before its oldest frames
    /// go.
    pub cap_bytes: usize,
}

impl Default for HistoryOptions {
    /// A keyframe every [`DEFAULT_KEYFRAME_EVERY`] frames, and
    /// [`DEFAULT_CAP_BYTES`].
    fn default() -> Self {
        Self {
            keyframe_every: DEFAULT_KEYFRAME_EVERY,
            cap_bytes: DEFAULT_CAP_BYTES,
        }
    }
}

/// How the application runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppOptions {
    /// How it looks. [`Theme::from_env`] makes one that honours
    /// `NO_COLOR`.
    pub theme: Theme,
    /// The most frames a second that are drawn for new data from the
    /// source. A key is answered without waiting for the next of
    /// them: see [the loop](self#the-loop). Zero is taken as one.
    pub fps: u32,
    /// How much the source may do in one poll.
    pub poll_budget: PollBudget,
    /// How much history is kept.
    pub history: HistoryOptions,
    /// The zoom it starts at. One the cluster does not have is taken
    /// as [`Zoom::Cluster`].
    pub start_zoom: Zoom,
}

impl Default for AppOptions {
    /// In colour, ten frames a second, the default budget and
    /// history, at Cluster zoom.
    fn default() -> Self {
        Self {
            theme: Theme::default(),
            fps: 10,
            poll_budget: PollBudget::default(),
            history: HistoryOptions::default(),
            start_zoom: Zoom::Cluster,
        }
    }
}

/// The least time between two redraws that keys ask for: a sixtieth
/// of a second.
pub const KEY_REDRAW: Duration = Duration::from_millis(16);

/// How long the loop waits for a key when the source has nothing new.
const IDLE_WAIT: Duration = Duration::from_millis(5);

/// How long a message stays in the status bar, in milliseconds.
pub const MESSAGE_MS: u64 = 4_000;

/// The speeds `+` and `-` step through, in virtual milliseconds a
/// second, and after the last of them as fast as possible.
pub const SPEEDS: [u64; 11] = [
    1_000, 2_000, 5_000, 10_000, 30_000, 60_000, 120_000, 300_000, 600_000, 1_800_000, 3_600_000,
];

/// The speed a simulation or a replay is watched at unless it is told
/// otherwise: a virtual minute a second.
pub const WATCH_SPEED: Speed = Speed::PerSecond(60_000);

/// How many frames `{` and `}` jump.
pub const HISTORY_JUMP: usize = 60;

// ---------------------------------------------------------------------
// Keys
// ---------------------------------------------------------------------

/// A key, as the application knows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    /// A character: a letter, a digit, a sign, the space.
    Char(char),
    /// Enter.
    Enter,
    /// Backspace.
    Backspace,
    /// Escape.
    Esc,
    /// Tab.
    Tab,
    /// Shift and Tab.
    BackTab,
    /// The arrow up.
    Up,
    /// The arrow down.
    Down,
    /// The arrow to the left.
    Left,
    /// The arrow to the right.
    Right,
    /// Home.
    Home,
    /// End.
    End,
    /// Page up.
    PageUp,
    /// Page down.
    PageDown,
    /// Control and C.
    CtrlC,
}

impl Key {
    /// The key of a terminal's key event; `None` for one the
    /// application has no use for.
    #[must_use]
    pub fn from_crossterm(key: KeyEvent) -> Option<Self> {
        if key.kind == KeyEventKind::Release {
            return None;
        }
        Some(match key.code {
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => Self::CtrlC,
            KeyCode::Char(c) => Self::Char(c),
            KeyCode::Enter => Self::Enter,
            KeyCode::Backspace => Self::Backspace,
            KeyCode::Esc => Self::Esc,
            KeyCode::Tab => Self::Tab,
            KeyCode::BackTab => Self::BackTab,
            KeyCode::Up => Self::Up,
            KeyCode::Down => Self::Down,
            KeyCode::Left => Self::Left,
            KeyCode::Right => Self::Right,
            KeyCode::Home => Self::Home,
            KeyCode::End => Self::End,
            KeyCode::PageUp => Self::PageUp,
            KeyCode::PageDown => Self::PageDown,
            _ => return None,
        })
    }
}

/// The keys, as the help shows them: where a key holds — everywhere,
/// or in one pane — the key, and what it does.
pub const KEYS: [(&str, &str, &str); 34] = [
    ("everywhere", "q", "quit"),
    ("everywhere", "Tab", "move the focus to the next pane"),
    ("everywhere", "?", "show or hide this help"),
    ("everywhere", "Space", "pause the source, or let it go on"),
    (
        "everywhere",
        "n",
        "step one event (N: one cycle of the scheduler)",
    ),
    ("everywhere", "+", "faster"),
    ("everywhere", "-", "slower"),
    ("everywhere", "[", "back one frame in history"),
    ("everywhere", "]", "forward one frame in history"),
    ("everywhere", "{", "back 60 frames"),
    ("everywhere", "}", "forward 60 frames"),
    ("everywhere", "z", "zoom in on what the cursor is on"),
    ("everywhere", "Z", "zoom out"),
    (
        "everywhere",
        "/",
        "search for a workload by its ID, and select it",
    ),
    (
        "everywhere",
        "f",
        "follow the latest frame, or hold this one",
    ),
    (
        "everywhere",
        "e",
        "export the frame (and the selected workload's placement)",
    ),
    ("everywhere", "Esc", "clear the selection"),
    ("cluster", "arrows", "move the cursor (also h, j, k, l)"),
    (
        "cluster",
        "Enter",
        "zoom in; at a node, select the workload under the cursor",
    ),
    ("cluster", "Backspace", "zoom out"),
    ("cluster", "w", "select the workload under the cursor"),
    ("queues", "Up", "the row above (also k)"),
    ("queues", "Down", "the row below (also j)"),
    ("queues", "s", "sort by the wait, or by the size"),
    (
        "queues",
        "Enter",
        "select the row's workload everywhere, and show what is known of it",
    ),
    (
        "events",
        "Up",
        "scroll up, and stop following (also k, PageUp, Home)",
    ),
    ("events", "Down", "scroll down (also j, PageDown)"),
    ("events", "End", "follow the newest events again"),
    ("events", "0", "show every kind of event"),
    ("events", "1", "show the decisions only"),
    ("events", "2", "show the notices only"),
    ("events", "3", "show the faults only"),
    ("events", "4", "show the warnings and violations only"),
    (
        "events",
        "o",
        "show only the events about the selected workload, or all",
    ),
];

/// The pane the keys of a pane go to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Focus {
    /// The cluster view.
    #[default]
    Cluster,
    /// The queue view.
    Queue,
    /// The event log.
    Events,
}

impl Focus {
    /// Every pane, in the order `Tab` goes through them.
    pub const ALL: [Self; 3] = [Self::Cluster, Self::Queue, Self::Events];

    /// The pane after this one, round again after the last.
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Cluster => Self::Queue,
            Self::Queue => Self::Events,
            Self::Events => Self::Cluster,
        }
    }

    /// The pane before this one.
    #[must_use]
    pub const fn previous(self) -> Self {
        self.next().next()
    }
}

/// What a key asks for that the state cannot do by itself. See
/// [the module documentation](self#state-keys-and-effects).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    /// Nothing more: the state has changed, or the key means nothing.
    None,
    /// Leave.
    Quit,
    /// Tell the source this.
    Control(ControlCmd),
    /// Move the cluster view's cursor.
    MoveCursor(Direction),
    /// Zoom in on what the cursor is on; at a node, select the
    /// workload under it.
    ZoomIn,
    /// Zoom out.
    ZoomOut,
    /// Select the workload under the cluster view's cursor.
    PickUnderCursor,
    /// Select the workload of the queue view's row.
    PickPendingRow,
    /// Find the workload with this in its ID, and select it.
    Search(String),
    /// Write the frame to a file.
    Export,
}

/// What the application knows of its source, as of the last look.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceInfo {
    /// The source in a line.
    pub description: String,
    /// What kind of source it is.
    pub mode: SourceMode,
    /// Which controls it has.
    pub controls: SourceControls,
    /// How it is doing.
    pub status: SourceStatus,
    /// The speed its time passes at, if it has one.
    pub speed: Option<Speed>,
    /// Whether it stands still because it was told to.
    pub paused: bool,
    /// Whether it has ended, and if so with what.
    pub ended: Option<Option<String>>,
}

impl SourceInfo {
    /// What `source` says of itself.
    #[must_use]
    pub fn of(source: &dyn FrameSource) -> Self {
        Self {
            description: source.describe(),
            mode: source.mode(),
            controls: source.controls(),
            status: source.status(),
            speed: source.current_speed(),
            paused: source.is_paused(),
            ended: None,
        }
    }
}

/// Everything the application shows, as plain data. See
/// [the module documentation](self#state-keys-and-effects).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppState {
    /// How everything looks.
    pub theme: Theme,
    /// The pane that has the focus.
    pub focus: Focus,
    /// The cluster view: its zoom, its cursor and its scroll.
    pub cluster: ClusterViewState,
    /// The queue view: its order, its row and its scroll.
    pub queue: QueueViewState,
    /// The event log: whether it follows, its filters and its scroll.
    pub events: EventsViewState,
    /// The selected workload.
    pub selection: Option<WorkloadId>,
    /// The frame of the history that is on show; `None` while the
    /// latest is followed.
    pub history_index: Option<usize>,
    /// The frames the history keeps: the index of the oldest, and one
    /// past the latest.
    pub history: (usize, usize),
    /// How many workloads wait in the frame on show.
    pub pending_rows: usize,
    /// Whether the help is on show.
    pub help: bool,
    /// The search that is being typed, if one is.
    pub search: Option<String>,
    /// The message in the status bar, and when it was put there, in
    /// milliseconds on the application's clock.
    pub message: Option<(String, u64)>,
    /// The application's clock: milliseconds since it started.
    pub now_ms: u64,
    /// What is known of the source.
    pub source: SourceInfo,
}

impl AppState {
    /// The state the application starts in: the focus on the cluster,
    /// at `zoom`, nothing selected, following.
    #[must_use]
    pub fn new(theme: Theme, zoom: Zoom) -> Self {
        Self {
            theme,
            focus: Focus::Cluster,
            cluster: ClusterViewState::at(zoom),
            queue: QueueViewState::default(),
            events: EventsViewState::default(),
            selection: None,
            history_index: None,
            history: (0, 0),
            pending_rows: 0,
            help: false,
            search: None,
            message: None,
            now_ms: 0,
            source: SourceInfo::default(),
        }
    }

    /// Puts `text` in the status bar, for a few seconds.
    pub fn say(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), self.now_ms));
    }

    /// Says that the source has no control for `what`: "pause is not
    /// available in live mode".
    fn unavailable(&mut self, what: &str) {
        let mode = self.source.mode.as_str();
        self.say(format!("{what} is not available in {mode} mode"));
    }

    /// Moves the application's clock to `now_ms`, and takes the
    /// message away if it has been there long enough. Returns whether
    /// it did.
    pub fn tick(&mut self, now_ms: u64) -> bool {
        self.now_ms = now_ms;
        match &self.message {
            Some((_, since)) if now_ms.saturating_sub(*since) >= MESSAGE_MS => {
                self.message = None;
                true
            }
            _ => false,
        }
    }

    /// Whether the latest frame is followed.
    #[must_use]
    pub const fn following(&self) -> bool {
        self.history_index.is_none()
    }

    /// Goes `frames` back in history, or forward if above zero.
    /// Going forward past the latest frame follows it again.
    fn travel(&mut self, frames: i64) {
        let (first, end) = self.history;
        if end <= first {
            self.say("there is no history yet");
            return;
        }
        let last = end - 1;
        let from = self.history_index.unwrap_or(last).clamp(first, last);
        let to = (from as i64 + frames).clamp(first as i64, end as i64) as usize;
        if to >= last && frames > 0 {
            if self.history_index.take().is_some() {
                self.say("following the latest frame");
            }
        } else {
            if to == first && from == first && frames < 0 {
                self.say("this is the oldest frame the history keeps");
            }
            self.history_index = Some(to.min(last));
        }
    }

    /// The speed after `speed` among [`SPEEDS`], or before it.
    fn next_speed(speed: Speed, faster: bool) -> Speed {
        match (speed, faster) {
            (Speed::Max, true) => Speed::Max,
            (Speed::Max, false) => Speed::PerSecond(SPEEDS[SPEEDS.len() - 1]),
            (Speed::PerSecond(rate), true) => SPEEDS
                .iter()
                .find(|step| **step > rate)
                .map_or(Speed::Max, |step| Speed::PerSecond(*step)),
            (Speed::PerSecond(rate), false) => SPEEDS
                .iter()
                .rev()
                .find(|step| **step < rate)
                .map_or(Speed::PerSecond(SPEEDS[0]), |step| Speed::PerSecond(*step)),
        }
    }
}

/// A speed in a few characters: `60x`, `0.5x`, `max`.
#[must_use]
pub fn speed_text(speed: Speed) -> String {
    match speed {
        Speed::Max => "max".to_owned(),
        Speed::PerSecond(rate) => {
            let (whole, part) = (rate / 1_000, rate % 1_000);
            if part == 0 {
                format!("{whole}x")
            } else {
                let digits = format!("{part:03}");
                format!("{whole}.{}x", digits.trim_end_matches('0'))
            }
        }
    }
}

/// What `key` does: changes `state`, and returns what is left to do.
/// See [`KEYS`] for the keys, and
/// [the module documentation](self#state-keys-and-effects).
pub fn handle_key(state: &mut AppState, key: Key) -> Effect {
    if key == Key::CtrlC {
        return Effect::Quit;
    }
    // A search that is being typed takes every key.
    if let Some(text) = &mut state.search {
        match key {
            Key::Char(c) => text.push(c),
            Key::Backspace => {
                text.pop();
            }
            Key::Esc => state.search = None,
            Key::Enter => {
                let text = state.search.take().unwrap_or_default();
                if !text.is_empty() {
                    return Effect::Search(text);
                }
            }
            _ => {}
        }
        return Effect::None;
    }
    // The help goes at any key; `q` still quits.
    if state.help {
        state.help = false;
        return if key == Key::Char('q') {
            Effect::Quit
        } else {
            Effect::None
        };
    }
    let controls = state.source.controls;
    match key {
        Key::Char('q') => return Effect::Quit,
        Key::Tab => state.focus = state.focus.next(),
        Key::BackTab => state.focus = state.focus.previous(),
        Key::Char('?') => state.help = true,
        Key::Char(' ') => {
            if !controls.pause {
                state.unavailable("pause");
            } else if state.source.paused {
                return Effect::Control(ControlCmd::Resume);
            } else {
                return Effect::Control(ControlCmd::Pause);
            }
        }
        Key::Char(step @ ('n' | 'N')) => {
            if !controls.step {
                state.unavailable("step");
            } else if step == 'n' {
                return Effect::Control(ControlCmd::Step(StepKind::Event));
            } else {
                return Effect::Control(ControlCmd::Step(StepKind::Cycle));
            }
        }
        Key::Char(sign @ ('+' | '=' | '-' | '_')) => {
            let faster = matches!(sign, '+' | '=');
            match state.source.speed {
                Some(speed) if controls.speed => {
                    let next = AppState::next_speed(speed, faster);
                    if next == speed {
                        state.say(format!("the speed is {} already", speed_text(speed)));
                    } else {
                        return Effect::Control(ControlCmd::SetSpeed(next));
                    }
                }
                _ => state.unavailable("speed"),
            }
        }
        Key::Char('[') => state.travel(-1),
        Key::Char(']') => state.travel(1),
        Key::Char('{') => state.travel(-(HISTORY_JUMP as i64)),
        Key::Char('}') => state.travel(HISTORY_JUMP as i64),
        Key::Char('z') => return Effect::ZoomIn,
        Key::Char('Z') => return Effect::ZoomOut,
        Key::Char('/') => state.search = Some(String::new()),
        Key::Char('f') => {
            if state.history_index.take().is_some() {
                state.events.follow();
                state.say("following the latest frame");
            } else if state.history.1 > state.history.0 {
                state.history_index = Some(state.history.1 - 1);
                state.say("holding this frame; f follows again");
            } else {
                state.say("there is no frame to hold yet");
            }
        }
        Key::Char('e') => return Effect::Export,
        Key::Esc => {
            state.selection = None;
            state.message = None;
        }
        key => return focus_key(state, key),
    }
    Effect::None
}

/// What a key that belongs to the pane with the focus does.
fn focus_key(state: &mut AppState, key: Key) -> Effect {
    match state.focus {
        Focus::Cluster => match key {
            Key::Left | Key::Char('h') => Effect::MoveCursor(Direction::Left),
            Key::Down | Key::Char('j') => Effect::MoveCursor(Direction::Down),
            Key::Up | Key::Char('k') => Effect::MoveCursor(Direction::Up),
            Key::Right | Key::Char('l') => Effect::MoveCursor(Direction::Right),
            Key::Enter => Effect::ZoomIn,
            Key::Backspace => Effect::ZoomOut,
            Key::Char('w') => Effect::PickUnderCursor,
            _ => Effect::None,
        },
        Focus::Queue => {
            let last = state.pending_rows.saturating_sub(1);
            let row = &mut state.queue.row;
            match key {
                Key::Up | Key::Char('k') => *row = row.saturating_sub(1),
                Key::Down | Key::Char('j') => *row = (*row + 1).min(last),
                Key::PageUp => *row = row.saturating_sub(10),
                Key::PageDown => *row = (*row + 10).min(last),
                Key::Home => *row = 0,
                Key::End => *row = last,
                Key::Char('s') => {
                    state.queue.sort = state.queue.sort.toggled();
                    state.queue.row = 0;
                }
                Key::Enter => return Effect::PickPendingRow,
                _ => {}
            }
            Effect::None
        }
        Focus::Events => {
            let events = &mut state.events;
            match key {
                Key::Up | Key::Char('k') => events.scroll_by(-1),
                Key::Down | Key::Char('j') => events.scroll_by(1),
                Key::PageUp => events.scroll_by(-10),
                Key::PageDown => events.scroll_by(10),
                Key::Home => events.scroll_by(-100_000),
                Key::End => events.follow(),
                Key::Char(digit @ '0'..='4') => {
                    events.filter = KindFilter::ALL[digit as usize - '0' as usize];
                    events.anchor = None;
                }
                Key::Char('o') => {
                    events.only_selected = !events.only_selected;
                    events.anchor = None;
                }
                _ => {}
            }
            Effect::None
        }
    }
}

// ---------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------

/// The smallest screen the application draws its panes on.
pub const MIN_SIZE: (u16, u16) = (60, 14);

/// The lines of the status bar: the source, the time, the speed,
/// whether it is paused, whether the latest frame is followed, how
/// far the source lags; and the summary.
fn status_lines(state: &AppState, frame: &Frame) -> (String, String) {
    let theme = &state.theme;
    let source = &state.source;
    let bar = theme.separator();
    let clock = source.mode.clock();
    let mut first = vec![
        source.description.clone(),
        format!("t {}", clock_text(frame.time_ms, clock)),
    ];
    if let Some(speed) = source.speed {
        first.push(format!("speed {}", speed_text(speed)));
    }
    first.push(match (&source.ended, source.paused) {
        (Some(Some(why)), _) => format!("ENDED: {why}"),
        (Some(None), _) => "ended".to_owned(),
        (None, true) => "paused".to_owned(),
        (None, false) => "running".to_owned(),
    });
    first.push(match state.history_index {
        None => "following".to_owned(),
        Some(index) => format!(
            "history {} of {}",
            index.saturating_sub(state.history.0) + 1,
            state.history.1.saturating_sub(state.history.0)
        ),
    });
    let mut lag = if source.status.lagging {
        "LAGGING".to_owned()
    } else {
        "lag none".to_owned()
    };
    if source.status.gaps > 0 {
        lag.push_str(&format!(", {} gaps", source.status.gaps));
        if let Some(gap) = source.status.last_gap {
            let stream = match gap.stream {
                GapStream::Notices => "notices",
                GapStream::Decisions => "decisions",
            };
            lag.push_str(&format!(
                " (last: {stream} of cycles {} to {})",
                gap.from, gap.to
            ));
        }
    }
    first.push(lag);

    let summary = &frame.summary;
    let mut second = vec![
        format!(
            "GPUs {}: {} running, {} committing, {} down",
            summary.gpus_total, summary.gpus_running, summary.gpus_committing, summary.gpus_down
        ),
        format!("{} pending", summary.pending),
    ];
    if let Some(bp) = summary.fragmentation_bp {
        second.push(format!("fragmentation {}", percent_text(bp)));
    }
    if !frame.health_known {
        second.push("health unknown".to_owned());
    }
    (first.join(bar), second.join(bar))
}

/// Draws the help over the middle of `area`.
fn help(area: Rect, buf: &mut Buffer, theme: &Theme) {
    // A line for every key, and for every pane its name and a blank
    // line before it but the first; and the box.
    let panes: BTreeSet<&str> = KEYS.iter().map(|(place, _, _)| *place).collect();
    let lines = KEYS.len() + 2 * panes.len() - 1;
    let width = 86.min(area.width.saturating_sub(4));
    let height = (lines as u16 + 2).min(area.height);
    let overlay = Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    );
    clear(buf, overlay);
    let inner = pane(buf, overlay, "keys (any key closes this)", theme, true);
    let mut y = inner.y;
    let mut scope = "";
    for (place, key, what) in KEYS {
        if y >= inner.bottom() {
            break;
        }
        if place != scope {
            scope = place;
            if y > inner.y {
                y += 1;
            }
            if y >= inner.bottom() {
                break;
            }
            put(
                buf,
                inner,
                inner.x + 1,
                y,
                &format!("{place}:"),
                theme.strong(),
            );
            y += 1;
            if y >= inner.bottom() {
                break;
            }
        }
        put(buf, inner, inner.x + 3, y, key, theme.strong());
        let text = fit(what, usize::from(inner.width.saturating_sub(15)), theme);
        put(buf, inner, inner.x + 14, y, &text, Style::new());
        y += 1;
    }
}

/// Draws the whole screen in `area`: the three panes, the status bar,
/// and over them the help if it is on show.
///
/// The screen is a function of the state, the layout and the frame:
/// the same three give the same screen. The state's scroll positions
/// are brought up to what is drawn — a cursor that was moved off the
/// view is scrolled back onto it — which is all the drawing changes.
pub fn draw(area: Rect, buf: &mut Buffer, state: &mut AppState, layout: &Layout, frame: &Frame) {
    let theme = state.theme;
    if area.width < MIN_SIZE.0 || area.height < MIN_SIZE.1 {
        let text = format!(
            "the terminal is {} by {}: topsched-viz needs {} by {}",
            area.width, area.height, MIN_SIZE.0, MIN_SIZE.1
        );
        put(
            buf,
            area,
            area.x,
            area.y,
            &fit(&text, usize::from(area.width), &theme),
            theme.strong(),
        );
        return;
    }
    state.pending_rows = frame.pending.len();
    let panes = Rect::new(area.x, area.y, area.width, area.height - 2);
    let left = Rect::new(panes.x, panes.y, panes.width * 3 / 5, panes.height);
    let right_x = left.right();
    let right_width = panes.width - left.width;
    let queue_height = panes.height / 2;
    let queue = Rect::new(right_x, panes.y, right_width, queue_height);
    let events = Rect::new(
        right_x,
        panes.y + queue_height,
        right_width,
        panes.height - queue_height,
    );
    let selection = state.selection.as_ref();

    ClusterView {
        layout,
        frame,
        theme: &theme,
        selection,
        focused: state.focus == Focus::Cluster,
    }
    .render(left, buf, &mut state.cluster);
    QueueView {
        frame,
        theme: &theme,
        selection,
        focused: state.focus == Focus::Queue,
    }
    .render(queue, buf, &mut state.queue);
    EventsView {
        frame,
        theme: &theme,
        selection,
        clock: state.source.mode.clock(),
        focused: state.focus == Focus::Events,
    }
    .render(events, buf, &mut state.events);

    // The status bar: the source, and under it the summary with the
    // message — or the search that is being typed.
    let (first, second) = status_lines(state, frame);
    let width = usize::from(area.width.saturating_sub(2));
    let bar = Rect::new(area.x, area.bottom() - 2, area.width, 2);
    let ended_badly = matches!(state.source.ended, Some(Some(_))) || state.source.status.lagging;
    let style = if ended_badly {
        theme.alarm()
    } else {
        Style::new()
    };
    put(
        buf,
        bar,
        bar.x + 1,
        bar.y,
        &fit(&first, width, &theme),
        style,
    );
    match (&state.search, &state.message) {
        (Some(text), _) => {
            let prompt = format!("/{text}_   (Enter selects the workload, Esc gives up)");
            put(
                buf,
                bar,
                bar.x + 1,
                bar.y + 1,
                &fit(&prompt, width, &theme),
                theme.strong(),
            );
        }
        (None, message) => {
            put(
                buf,
                bar,
                bar.x + 1,
                bar.y + 1,
                &fit(&second, width, &theme),
                theme.faint(),
            );
            if let Some((text, _)) = message {
                // The message is at the right, and what it covers of
                // the summary is covered.
                let text = fit(&format!(" {text} "), width, &theme);
                let x = bar.right().saturating_sub(text.chars().count() as u16 + 1);
                put(buf, bar, x.max(bar.x), bar.y + 1, &text, theme.cursor());
            }
        }
    }
    if state.help {
        help(panes, buf, &theme);
    }
}

// ---------------------------------------------------------------------
// The application
// ---------------------------------------------------------------------

/// The workload of `frame` that `text` names: the one with that ID,
/// or the only one of those it shows that has `text` in its ID.
fn find_workload(frame: &Frame, text: &str) -> core::result::Result<WorkloadId, String> {
    if let Ok(id) = text.parse::<WorkloadId>() {
        if frame.workload_detail(&id).is_ok() {
            return Ok(id);
        }
    }
    let known: BTreeSet<&WorkloadId> = frame
        .legend
        .iter()
        .map(|(_, workload)| workload)
        .chain(frame.pending.iter().map(|row| &row.workload))
        .filter(|workload| workload.as_str().contains(text))
        .collect();
    let mut found = known.iter();
    match (found.next(), known.len()) {
        (Some(only), 1) => Ok((*only).clone()),
        (None, _) => Err(format!("no workload on show has '{text}' in its ID")),
        (Some(first), many) => Err(format!(
            "{many} workloads have '{text}' in their IDs: {first} and others; type more of it"
        )),
    }
}

/// The time now as a stamp for a file's name: `20261224-101502`, in
/// UTC.
#[must_use]
pub fn stamp_now() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    stamp_of(seconds)
}

/// The stamp of the moment `seconds` after the start of 1970.
fn stamp_of(seconds: u64) -> String {
    // The civil date of a day number: Howard Hinnant's algorithm.
    let days = (seconds / 86_400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let of_era = days.rem_euclid(146_097);
    let year_of_era = (of_era - of_era / 1_460 + of_era / 36_524 - of_era / 146_096) / 365;
    let day_of_year = of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted + 2) / 5 + 1;
    let month = if shifted < 10 {
        shifted + 3
    } else {
        shifted - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    let of_day = seconds % 86_400;
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        of_day / 3_600,
        of_day / 60 % 60,
        of_day % 60
    )
}

/// A path in `dir` for a file called `stem` with the ending
/// `ending` that is not there yet: with `-2`, `-3` after the stem if
/// it has to be.
fn fresh_path(dir: &Path, stem: &str, ending: &str) -> PathBuf {
    let mut path = dir.join(format!("{stem}.{ending}"));
    let mut number = 2;
    while path.exists() {
        path = dir.join(format!("{stem}-{number}.{ending}"));
        number += 1;
    }
    path
}

/// The application: its state, and what the state is of — the source,
/// the layout, the history and the frame on show. See the
/// [module documentation](self).
pub struct App {
    /// What is shown.
    pub state: AppState,
    opts: AppOptions,
    source: Box<dyn FrameSource>,
    layout: Layout,
    slots: JobSlots,
    history: History,
    /// The latest frame, with the scheduler's records behind it.
    latest: Option<Frame>,
    /// The frame of the history that is on show, with its index.
    shown: Option<(usize, Frame)>,
    /// What is shown before the source has handed out anything.
    blank: Frame,
    inputs: u64,
}

impl std::fmt::Debug for App {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("App")
            .field("state", &self.state)
            .field("opts", &self.opts)
            .field("frames", &self.history.len())
            .finish_non_exhaustive()
    }
}

impl App {
    /// The application on `source`, before anything has been polled
    /// or drawn.
    #[must_use]
    pub fn new(source: Box<dyn FrameSource>, opts: AppOptions) -> Self {
        let topology = source.topology();
        let layout = Layout::new(topology.clone());
        let zoom = if layout.has_zoom(opts.start_zoom) {
            opts.start_zoom
        } else {
            Zoom::Cluster
        };
        let mut state = AppState::new(opts.theme, zoom);
        state.source = SourceInfo::of(&*source);
        let blank = Frame::build(&layout, &FrameInput::new(topology), &mut JobSlots::new());
        Self {
            state,
            opts,
            source,
            history: History::new(opts.history.keyframe_every, opts.history.cap_bytes),
            layout,
            slots: JobSlots::new(),
            latest: None,
            shown: None,
            blank,
            inputs: 0,
        }
    }

    /// The layout of the source's cluster.
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The frames so far.
    #[must_use]
    pub fn history(&self) -> &History {
        &self.history
    }

    /// How many inputs the source has handed out.
    #[must_use]
    pub fn inputs(&self) -> u64 {
        self.inputs
    }

    /// The frame on show: the latest, or while the history is gone
    /// back in, the frame of it the state is at.
    #[must_use]
    pub fn frame(&self) -> &Frame {
        match (&self.shown, &self.latest) {
            (Some((_, frame)), _) | (None, Some(frame)) => frame,
            (None, None) => &self.blank,
        }
    }

    /// Looks at the source again: its description, its speed, whether
    /// it is paused, how it is doing.
    pub fn refresh(&mut self) {
        let ended = self.state.source.ended.take();
        self.state.source = SourceInfo::of(&*self.source);
        self.state.source.ended = ended;
    }

    /// Polls the source once, within the budget, and takes in what it
    /// hands out. Returns whether that was a new input.
    pub fn poll_source(&mut self) -> bool {
        if self.state.source.ended.is_some() {
            return false;
        }
        match self.source.poll(self.opts.poll_budget) {
            SourceUpdate::NewInput(input) => {
                self.on_input(&input);
                true
            }
            SourceUpdate::NoChange => false,
            SourceUpdate::Ended(why) => {
                match &why {
                    Some(why) => self.state.say(format!("the source has ended: {why}")),
                    None => self.state.say("the source has ended"),
                }
                self.state.source.ended = Some(why);
                true
            }
        }
    }

    /// Builds the frame of `input`, keeps it in the history, and
    /// shows it if the latest frame is followed.
    pub fn on_input(&mut self, input: &FrameInput) {
        let frame = Frame::build(&self.layout, input, &mut self.slots);
        self.history.push(frame.clone());
        self.latest = Some(frame);
        self.inputs += 1;
        self.state.history = (self.history.first_index(), self.history.end_index());
    }

    /// Brings the frame on show up to the state: fetches the frame of
    /// the history the state is at, if it is another than the one at
    /// hand.
    fn sync(&mut self) {
        let (first, end) = self.state.history;
        let Some(index) = self.state.history_index else {
            self.shown = None;
            return;
        };
        // A frame the cap has dropped since: the oldest that is kept.
        let index = index.clamp(first, end.saturating_sub(1).max(first));
        self.state.history_index = Some(index);
        if self.shown.as_ref().map(|(at, _)| *at) != Some(index) {
            self.shown = self.history.get(index).map(|frame| (index, frame));
        }
        if self.shown.is_none() {
            self.state.history_index = None;
        }
    }

    /// Handles `key`: what [`handle_key`] makes of it, and then the
    /// effect. Returns whether the application is to leave.
    ///
    /// # Errors
    ///
    /// [`VizError::Io`] if an export cannot be written.
    pub fn key(&mut self, key: Key) -> Result<bool> {
        let effect = handle_key(&mut self.state, key);
        self.apply(effect)
    }

    /// Carries out `effect`. Returns whether the application is to
    /// leave.
    ///
    /// # Errors
    ///
    /// [`VizError::Io`] if an export cannot be written.
    pub fn apply(&mut self, effect: Effect) -> Result<bool> {
        self.sync();
        let frame = match (&self.shown, &self.latest) {
            (Some((_, frame)), _) | (None, Some(frame)) => frame,
            (None, None) => &self.blank,
        };
        let (layout, state) = (&self.layout, &mut self.state);
        match effect {
            Effect::None => {}
            Effect::Quit => return Ok(true),
            Effect::Control(cmd) => {
                if let Err(error) = self.source.control(cmd) {
                    state.say(error.to_string());
                }
                self.refresh();
            }
            Effect::MoveCursor(direction) => {
                state.cluster.move_cursor(layout, direction);
            }
            Effect::ZoomIn => {
                if !state.cluster.zoom_in(layout, frame) {
                    // Nothing is closer than a node: the workload
                    // under the cursor is what there is to pick.
                    Self::pick(state, frame);
                }
            }
            Effect::ZoomOut => {
                if !state.cluster.zoom_out(layout, frame) {
                    state.say("this is the whole cluster");
                }
            }
            Effect::PickUnderCursor => Self::pick(state, frame),
            Effect::PickPendingRow => {
                let rows = sorted_pending(frame, state.queue.sort);
                match rows.get(state.queue.row) {
                    Some(row) => {
                        state.selection = Some(row.workload.clone());
                        state.say(format!("selected {}", row.workload));
                    }
                    None => state.say("nothing waits"),
                }
            }
            Effect::Search(text) => match find_workload(frame, &text) {
                Ok(workload) => {
                    state.say(format!("selected {workload}"));
                    state.selection = Some(workload);
                }
                Err(why) => state.say(why),
            },
            Effect::Export => {
                let said = match self.export(Path::new("."), &stamp_now()) {
                    Ok(paths) => {
                        let names: Vec<String> = paths
                            .iter()
                            .map(|path| path.display().to_string())
                            .collect();
                        format!("exported {}", names.join(" and "))
                    }
                    Err(error) => format!("the export failed: {error}"),
                };
                self.state.say(said);
            }
        }
        Ok(false)
    }

    /// Selects the workload under the cluster view's cursor.
    fn pick(state: &mut AppState, frame: &Frame) {
        let by_slot = |slot: Option<u8>| {
            let slot = slot?;
            let (_, workload) = frame.legend.iter().find(|(of, _)| *of == slot)?;
            Some(workload.clone())
        };
        let found: core::result::Result<WorkloadId, String> = match state.cluster.cursor {
            None => Err("the cursor is on no cell".to_owned()),
            Some(CellTarget::Gpu(gpu)) => frame
                .gpu_detail(gpu)
                .ok()
                .and_then(|detail| detail.workload.or_else(|| by_slot(detail.state.slot())))
                .ok_or_else(|| format!("no workload holds gpu {gpu}")),
            Some(CellTarget::Nic(nic)) => frame
                .nic_detail(nic)
                .ok()
                .and_then(|detail| {
                    detail
                        .ranks
                        .first()
                        .map(|(workload, _, _)| workload.clone())
                })
                .ok_or_else(|| format!("no rank sends through nic {nic}")),
            Some(CellTarget::NvlinkDomain(domain)) => {
                let workloads = frame
                    .domain_detail(domain)
                    .map(|detail| detail.workloads)
                    .unwrap_or_default();
                match workloads.as_slice() {
                    [only] => Ok(only.workload.clone()),
                    [] => Err("no workload holds a GPU here".to_owned()),
                    many => Err(format!(
                        "{} workloads are here: zoom in to pick one",
                        many.len()
                    )),
                }
            }
        };
        match found {
            Ok(workload) => {
                state.say(format!("selected {workload}"));
                state.selection = Some(workload);
            }
            Err(why) => state.say(why),
        }
    }

    /// Writes the frame on show into `dir`: as JSON, at the zoom on
    /// show, in `topsched-frame-{stamp}.json`; and, if a workload is
    /// selected and the frame knows its allocation, its placement as
    /// SVG in `topsched-placement-{workload}-{stamp}.svg`. Returns
    /// the files written. A frame from history knows no allocation,
    /// and has the JSON alone.
    ///
    /// # Errors
    ///
    /// [`VizError::Io`] if a file cannot be written.
    pub fn export(&mut self, dir: &Path, stamp: &str) -> Result<Vec<PathBuf>> {
        self.sync();
        let frame = self.frame();
        let mut written = Vec::new();
        let mut json = canonical(&frame_json(&self.layout, frame, self.state.cluster.zoom));
        json.push('\n');
        let path = fresh_path(dir, &format!("topsched-frame-{stamp}"), "json");
        std::fs::write(&path, json)?;
        written.push(path);
        let allocation = self
            .state
            .selection
            .as_ref()
            .and_then(|workload| Some((workload, frame.allocation_of(workload)?)));
        if let Some((workload, allocation)) = allocation {
            let safe: String = workload
                .as_str()
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || "-_.".contains(c) {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let svg = placement_svg(&self.layout, frame, allocation);
            let path = fresh_path(dir, &format!("topsched-placement-{safe}-{stamp}"), "svg");
            std::fs::write(&path, svg)?;
            written.push(path);
        }
        Ok(written)
    }

    /// Draws the screen in `area`: [`draw`], of the state and the
    /// frame on show.
    pub fn draw(&mut self, area: Rect, buf: &mut Buffer) {
        self.sync();
        let frame = match (&self.shown, &self.latest) {
            (Some((_, frame)), _) | (None, Some(frame)) => frame,
            (None, None) => &self.blank,
        };
        draw(area, buf, &mut self.state, &self.layout, frame);
    }

    /// Tells the source to stop, if it can be told.
    fn stop(&mut self) {
        if self.state.source.controls.stop {
            let _ = self.source.control(ControlCmd::Stop);
        }
    }
}

// ---------------------------------------------------------------------
// A source on a thread of its own
// ---------------------------------------------------------------------

/// How many inputs may wait for the loop to take them. A source that
/// is ahead by as many waits: it is not run faster than its frames
/// are taken in.
const AHEAD: usize = 4;

/// How long [`Background::control`] waits for the source to have done
/// as it was told, before it leaves the source to it.
const CONTROL_WAIT: Duration = Duration::from_millis(30);

/// A poll that took at least this long and handed out nothing was
/// at work, not idle.
const WORKED: Duration = Duration::from_millis(1);

type Order = (ControlCmd, std::sync::mpsc::Sender<Result<()>>);

/// A source, run on a thread of its own.
///
/// A poll of a source may take as long as the source's work does: a
/// simulation carries out at least one event, and one event — a cycle
/// of the scheduler on a large cluster with many workloads waiting —
/// can take a good part of a second. On the thread that draws, that
/// is a key that is not answered. A `Background` polls the source on
/// another thread and hands what it gets through a channel, so that
/// its own [`poll`](FrameSource::poll) never waits: it takes what is
/// there.
///
/// What the source says of itself — its description, its speed,
/// whether it is paused — is as of its last poll. A control is sent
/// to the thread, which carries it out between two polls; `control`
/// waits a moment for the answer, and if the source is in the middle
/// of something longer, returns without it: the control is carried
/// out when the source gets to it.
///
/// If the source panics, the panic is passed on to the thread that
/// polls: a source that is gone is not something to carry on from.
pub struct Background {
    topology: Arc<Topology>,
    updates: Option<Receiver<SourceUpdate>>,
    orders: Option<std::sync::mpsc::Sender<Order>>,
    seen: Arc<Mutex<SourceInfo>>,
    thread: Option<JoinHandle<()>>,
    ended: Option<Option<String>>,
}

impl std::fmt::Debug for Background {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Background")
            .field("source", &self.info().description)
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

/// The source's side of a [`Background`]: polls the source, hands on
/// what it gets, and does as it is told in between.
fn work(
    mut source: Box<dyn FrameSource>,
    budget: PollBudget,
    updates: &SyncSender<SourceUpdate>,
    orders: &Receiver<Order>,
    seen: &Mutex<SourceInfo>,
) {
    let look = |source: &dyn FrameSource| {
        *seen.lock().unwrap_or_else(PoisonError::into_inner) = SourceInfo::of(source);
    };
    let mut ended = false;
    loop {
        // What it was told since the last poll; and while there is
        // nothing to poll for, what it is told next.
        loop {
            let order = if ended {
                match orders.recv_timeout(Duration::from_millis(20)) {
                    Ok(order) => order,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            } else {
                match orders.try_recv() {
                    Ok(order) => order,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            };
            let (cmd, answer) = order;
            let done = source.control(cmd);
            look(&*source);
            let _ = answer.send(done);
            // A source that was told something may have more to give.
            ended = false;
        }
        let polled = Instant::now();
        match source.poll(budget) {
            SourceUpdate::NewInput(input) => {
                look(&*source);
                if updates.send(SourceUpdate::NewInput(input)).is_err() {
                    return;
                }
            }
            // Nothing new yet, after work: its budget ran out on the
            // way to the next frame. It goes straight on.
            SourceUpdate::NoChange if polled.elapsed() >= WORKED => {}
            SourceUpdate::NoChange => {
                look(&*source);
                // Nothing new and nothing to do — it is paused, or
                // ahead of its speed: a moment's rest, unless it is
                // told something.
                match orders.recv_timeout(Duration::from_millis(2)) {
                    Ok((cmd, answer)) => {
                        let done = source.control(cmd);
                        look(&*source);
                        let _ = answer.send(done);
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
            SourceUpdate::Ended(why) => {
                look(&*source);
                ended = true;
                if updates.send(SourceUpdate::Ended(why)).is_err() {
                    return;
                }
            }
        }
    }
}

impl Background {
    /// Runs `source` on a thread of its own, polled with `budget`.
    ///
    /// # Errors
    ///
    /// [`VizError::Io`] if the thread cannot be started.
    pub fn spawn(source: Box<dyn FrameSource>, budget: PollBudget) -> Result<Self> {
        let topology = source.topology();
        let seen = Arc::new(Mutex::new(SourceInfo::of(&*source)));
        let (updates_in, updates) = std::sync::mpsc::sync_channel(AHEAD);
        let (orders, orders_out) = std::sync::mpsc::channel();
        let shared = seen.clone();
        let thread = std::thread::Builder::new()
            .name("topsched-viz-source".to_owned())
            .spawn(move || work(source, budget, &updates_in, &orders_out, &shared))?;
        Ok(Self {
            topology,
            updates: Some(updates),
            orders: Some(orders),
            seen,
            thread: Some(thread),
            ended: None,
        })
    }

    fn info(&self) -> SourceInfo {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The thread is gone: if it panicked, so does this one, with
    /// what it panicked with; otherwise the source has ended.
    fn gone(&mut self) -> SourceUpdate {
        if let Some(thread) = self.thread.take() {
            if let Err(panic) = thread.join() {
                std::panic::resume_unwind(panic);
            }
        }
        let why = Some("the source's thread has stopped".to_owned());
        self.ended = Some(why.clone());
        SourceUpdate::Ended(why)
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        // With both ends gone the thread's next send or receive
        // fails, and it stops.
        self.orders = None;
        self.updates = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl FrameSource for Background {
    /// What the source has handed out since the last poll, one input
    /// a poll; it never waits. The budget is the one the source was
    /// started with.
    fn poll(&mut self, _budget: PollBudget) -> SourceUpdate {
        let Some(updates) = &self.updates else {
            return SourceUpdate::Ended(None);
        };
        match updates.try_recv() {
            Ok(SourceUpdate::Ended(why)) => {
                self.ended = Some(why.clone());
                SourceUpdate::Ended(why)
            }
            Ok(update) => {
                self.ended = None;
                update
            }
            Err(TryRecvError::Empty) => match &self.ended {
                Some(why) => SourceUpdate::Ended(why.clone()),
                None => SourceUpdate::NoChange,
            },
            Err(TryRecvError::Disconnected) => self.gone(),
        }
    }

    fn controls(&self) -> SourceControls {
        self.info().controls
    }

    fn control(&mut self, cmd: ControlCmd) -> Result<()> {
        let stopped = || VizError::Sim("the source has stopped".to_owned());
        let (answer, answered) = std::sync::mpsc::channel();
        self.orders
            .as_ref()
            .ok_or_else(stopped)?
            .send((cmd, answer))
            .map_err(|_| stopped())?;
        match answered.recv_timeout(CONTROL_WAIT) {
            Ok(done) => done,
            Err(RecvTimeoutError::Disconnected) => Err(stopped()),
            Err(RecvTimeoutError::Timeout) => {
                // The source is in the middle of something: it does
                // as it was told when it gets to it. Until it has
                // said so itself, what is known of it is what it was
                // told.
                let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
                match cmd {
                    ControlCmd::Pause | ControlCmd::Step(_) => seen.paused = true,
                    ControlCmd::Resume => seen.paused = false,
                    ControlCmd::SetSpeed(speed) => seen.speed = Some(speed),
                    ControlCmd::Seek(_) | ControlCmd::Stop => {}
                }
                Ok(())
            }
        }
    }

    fn topology(&self) -> Arc<Topology> {
        self.topology.clone()
    }

    fn describe(&self) -> String {
        self.info().description
    }

    fn status(&self) -> SourceStatus {
        self.info().status
    }

    fn mode(&self) -> SourceMode {
        self.info().mode
    }

    fn current_speed(&self) -> Option<Speed> {
        self.info().speed
    }

    fn is_paused(&self) -> bool {
        self.info().paused
    }
}

// ---------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------

/// Something the terminal tells the application.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputEvent {
    /// A key was pressed.
    Key(Key),
    /// The terminal has another size: so many columns and rows.
    Resize(u16, u16),
}

/// Where keys come from: a terminal, or in a test a script.
pub trait Input {
    /// The next event, waiting for it at most `timeout`; `None` if
    /// none came.
    ///
    /// # Errors
    ///
    /// [`VizError::Terminal`] if the terminal cannot be read.
    fn next(&mut self, timeout: Duration) -> Result<Option<InputEvent>>;
}

/// The keys of the terminal the process is on.
#[derive(Clone, Copy, Debug, Default)]
pub struct TerminalInput;

fn terminal_error(error: impl Display) -> VizError {
    VizError::Terminal(error.to_string())
}

impl Input for TerminalInput {
    fn next(&mut self, timeout: Duration) -> Result<Option<InputEvent>> {
        if !event::poll(timeout).map_err(terminal_error)? {
            return Ok(None);
        }
        Ok(match event::read().map_err(terminal_error)? {
            Event::Key(key) => Key::from_crossterm(key).map(InputEvent::Key),
            Event::Resize(columns, rows) => Some(InputEvent::Resize(columns, rows)),
            _ => None,
        })
    }
}

/// A screen the loop has just drawn, as whoever watches the loop is
/// shown it.
#[derive(Debug)]
pub struct Tick<'a> {
    /// How many keys had been handled when the screen was drawn: it
    /// shows what they came to.
    pub keys: u64,
    /// How many inputs the source had handed out.
    pub inputs: u64,
    /// The state the screen is of.
    pub state: &'a AppState,
    /// The screen.
    pub buffer: &'a Buffer,
}

/// What a run of the loop came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunReport {
    /// How many screens were drawn.
    pub draws: u64,
    /// How many inputs the source handed out, each of which a frame
    /// was built of.
    pub inputs: u64,
    /// How many keys were handled.
    pub keys: u64,
    /// How often the source was polled.
    pub polls: u64,
    /// How long the loop ran.
    pub elapsed: Duration,
}

/// Runs the application on `source`, drawing on `terminal` and taking
/// its keys from `input`, until a key quits it; `watch` is shown
/// every screen once it is drawn. See
/// [the module documentation](self#the-loop).
///
/// This is the loop alone: it does nothing to the terminal but draw
/// on it. [`run`] is this on the real terminal, inside [`guarded`].
///
/// # Errors
///
/// [`VizError::Terminal`] if the terminal cannot be drawn on or read
/// from; [`VizError::Io`] if an export cannot be written.
pub fn run_with<B>(
    terminal: &mut Terminal<B>,
    input: &mut dyn Input,
    source: Box<dyn FrameSource>,
    opts: AppOptions,
    watch: &mut dyn FnMut(&Tick<'_>),
) -> Result<RunReport>
where
    B: Backend,
    B::Error: Display,
{
    let started = Instant::now();
    let frame_every = Duration::from_micros(1_000_000 / u64::from(opts.fps.max(1)));
    // The source on a thread of its own: polling it never waits.
    let source = Background::spawn(source, opts.poll_budget)?;
    let mut app = App::new(Box::new(source), opts);
    let mut report = RunReport::default();
    let mut last_draw: Option<Instant> = None;
    // What there is to draw: something a key did, something the
    // source handed out.
    let (mut for_key, mut for_data) = (true, true);
    let mut busy = false;
    'running: loop {
        // 1. Every key that waits; and with an idle source, a short
        //    wait for one.
        let mut wait = if busy { Duration::ZERO } else { IDLE_WAIT };
        while let Some(event) = input.next(wait)? {
            wait = Duration::ZERO;
            match event {
                InputEvent::Key(key) => {
                    report.keys += 1;
                    if app.key(key)? {
                        break 'running;
                    }
                }
                InputEvent::Resize(..) => {
                    terminal.autoresize().map_err(terminal_error)?;
                }
            }
            for_key = true;
        }

        // 2, 3. The source, once; and a frame of what it handed out.
        let new = app.poll_source();
        report.polls += 1;
        for_data |= new;
        // A source that had something may have more: it is not kept
        // waiting for a key.
        busy = new && app.state.source.ended.is_none();

        // 4. The screen, if something changed and it is time.
        let now = Instant::now();
        let now_ms = u64::try_from(now.duration_since(started).as_millis()).unwrap_or(u64::MAX);
        for_key |= app.state.tick(now_ms);
        let due = match last_draw {
            None => true,
            Some(last) => {
                let since = now.duration_since(last);
                (for_key && since >= KEY_REDRAW) || (for_data && since >= frame_every)
            }
        };
        if due {
            app.refresh();
            let drawn = terminal
                .draw(|screen| app.draw(screen.area(), screen.buffer_mut()))
                .map_err(terminal_error)?;
            report.draws += 1;
            watch(&Tick {
                keys: report.keys,
                inputs: app.inputs(),
                state: &app.state,
                buffer: drawn.buffer,
            });
            (for_key, for_data) = (false, false);
            last_draw = Some(now);
        }
    }
    app.stop();
    report.inputs = app.inputs();
    report.elapsed = started.elapsed();
    Ok(report)
}

// ---------------------------------------------------------------------
// The terminal
// ---------------------------------------------------------------------

/// A terminal that can be taken over and given back.
pub trait TerminalHandle: Send + Sync + 'static {
    /// Takes the terminal over: raw mode, the alternate screen.
    ///
    /// # Errors
    ///
    /// Whatever the terminal refuses with.
    fn enter(&self) -> std::io::Result<()>;

    /// Gives the terminal back as it was. May be called more than
    /// once, and after an `enter` that failed half-way.
    ///
    /// # Errors
    ///
    /// Whatever the terminal refuses with.
    fn restore(&self) -> std::io::Result<()>;
}

/// The terminal the process is on: its standard output.
#[derive(Clone, Copy, Debug, Default)]
pub struct StdoutTerminal;

impl TerminalHandle for StdoutTerminal {
    fn enter(&self) -> std::io::Result<()> {
        enable_raw_mode()?;
        execute!(std::io::stdout(), EnterAlternateScreen, cursor::Hide)
    }

    fn restore(&self) -> std::io::Result<()> {
        let screen = execute!(std::io::stdout(), cursor::Show, LeaveAlternateScreen);
        disable_raw_mode().and(screen)
    }
}

/// Gives a terminal back, once.
struct Restore {
    handle: Arc<dyn TerminalHandle>,
    done: AtomicBool,
}

impl Restore {
    fn now(&self) {
        if !self.done.swap(true, Ordering::SeqCst) {
            let _ = self.handle.restore();
        }
    }
}

type PanicHook = dyn Fn(&std::panic::PanicHookInfo<'_>) + Send + Sync + 'static;

/// Gives the terminal back, and the panic hook to whoever had it,
/// when the guarded part is over — however it is over.
struct Guard {
    restore: Arc<Restore>,
    previous: Arc<PanicHook>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.restore.now();
        // The hook cannot be changed while the thread panics; the one
        // that is left there gives the terminal back, which is done,
        // and calls the one before it.
        if !std::thread::panicking() {
            let previous = self.previous.clone();
            std::panic::set_hook(Box::new(move |info| previous(info)));
        }
    }
}

/// Runs `body` with the terminal `handle` taken over, and gives the
/// terminal back when `body` is over: when it returns, with a value
/// or an error, and when it panics. For a panic a hook is installed
/// that gives the terminal back before the hook that was there —
/// which prints the panic — is called, so that the message is not
/// lost on the alternate screen; the hook that was there is put back
/// afterwards.
///
/// # Errors
///
/// [`VizError::Terminal`] if the terminal cannot be taken over, and
/// whatever `body` returns.
pub fn guarded<T>(handle: Arc<dyn TerminalHandle>, body: impl FnOnce() -> Result<T>) -> Result<T> {
    let restore = Arc::new(Restore {
        handle: handle.clone(),
        done: AtomicBool::new(false),
    });
    if let Err(error) = handle.enter() {
        // What was taken over before it failed is given back.
        restore.now();
        return Err(terminal_error(error));
    }
    let previous: Arc<PanicHook> = Arc::from(std::panic::take_hook());
    {
        let (restore, previous) = (restore.clone(), previous.clone());
        std::panic::set_hook(Box::new(move |info| {
            restore.now();
            previous(info);
        }));
    }
    let _guard = Guard { restore, previous };
    body()
}

/// Runs the application on `source` in the terminal the process is
/// on, until `q` is pressed: the alternate screen and raw mode for as
/// long as it runs, and the terminal as it was afterwards — on a
/// panic too. See the [module documentation](self).
///
/// # Errors
///
/// [`VizError::Terminal`] if the terminal cannot be taken over, drawn
/// on or read from; [`VizError::Io`] if an export cannot be written.
pub fn run(source: Box<dyn FrameSource>, opts: AppOptions) -> Result<()> {
    guarded(Arc::new(StdoutTerminal), move || {
        let backend = CrosstermBackend::new(std::io::stdout());
        let mut terminal = Terminal::new(backend).map_err(terminal_error)?;
        run_with(&mut terminal, &mut TerminalInput, source, opts, &mut |_| {}).map(|_| ())
    })
}

/// Watches a simulation of `scenario` as it runs, at a virtual minute
/// a second ([`WATCH_SPEED`]) until `+` or `-` say otherwise.
///
/// # Errors
///
/// [`VizError::Sim`] if the scenario's world cannot be built, and as
/// [`run`].
pub fn run_sim(scenario: Scenario, opts: AppOptions) -> Result<()> {
    let feed = SimFeed::new(scenario)?.speed(WATCH_SPEED);
    run(Box::new(feed), opts)
}

/// Watches the recorded run `file` holds run again, at a virtual
/// minute a second ([`WATCH_SPEED`]) until `+` or `-` say otherwise.
/// The replay is held against the recording as it goes, and ends
/// saying so if the two part.
///
/// # Errors
///
/// [`VizError::Sim`] if the file is not valid or its scenario's world
/// cannot be built, and as [`run`].
pub fn run_replay(file: ReplayFile, opts: AppOptions) -> Result<()> {
    let feed = ReplayFeed::new(file)?.speed(WATCH_SPEED);
    run(Box::new(feed), opts)
}

/// Watches the server `client` is connected to. The client must be an
/// administrator's, and the runtime it was connected on must go on
/// running while the application does: see
/// [`LiveFeed::with_client`].
///
/// # Errors
///
/// [`VizError::Client`] if the server's topology cannot be read or
/// its streams opened, and as [`run`].
pub fn run_live(client: RuntimeClient, opts: AppOptions) -> Result<()> {
    let config = LiveFeedConfig::new(ClientConfig::new(client.endpoint()));
    let feed = LiveFeed::with_client(client, config)?;
    run(Box::new(feed), opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stamp_is_the_date_and_the_time_in_utc() {
        assert_eq!(stamp_of(0), "19700101-000000");
        // Thursday 24 December 2026, 10:15:02 UTC.
        assert_eq!(stamp_of(1_798_107_302), "20261224-101502");
        // The last day of a February in a leap year, and the day after.
        assert_eq!(stamp_of(1_709_251_199), "20240229-235959");
        assert_eq!(stamp_of(1_709_251_200), "20240301-000000");
        assert_eq!(stamp_of(946_684_800), "20000101-000000");
        assert_eq!(stamp_now().len(), 15);
    }

    #[test]
    fn a_speed_reads_as_a_factor() {
        let texts = [
            Speed::Max,
            Speed::PerSecond(1_000),
            Speed::PerSecond(60_000),
            Speed::PerSecond(500),
            Speed::PerSecond(1_250),
        ]
        .map(speed_text);
        assert_eq!(texts, ["max", "1x", "60x", "0.5x", "1.25x"]);
    }

    #[test]
    fn the_speeds_step_up_and_down() {
        let step = AppState::next_speed;
        assert_eq!(
            step(Speed::PerSecond(60_000), true),
            Speed::PerSecond(120_000)
        );
        assert_eq!(
            step(Speed::PerSecond(60_000), false),
            Speed::PerSecond(30_000)
        );
        // From a speed that is no step, to the nearest step that way.
        assert_eq!(step(Speed::PerSecond(1_500), true), Speed::PerSecond(2_000));
        assert_eq!(
            step(Speed::PerSecond(1_500), false),
            Speed::PerSecond(1_000)
        );
        // The ends.
        assert_eq!(step(Speed::PerSecond(3_600_000), true), Speed::Max);
        assert_eq!(step(Speed::Max, true), Speed::Max);
        assert_eq!(step(Speed::Max, false), Speed::PerSecond(3_600_000));
        assert_eq!(
            step(Speed::PerSecond(1_000), false),
            Speed::PerSecond(1_000)
        );
        assert_eq!(step(Speed::PerSecond(10), false), Speed::PerSecond(1_000));
        // Up through all of them, and down again.
        let mut speed = Speed::PerSecond(SPEEDS[0]);
        for expected in &SPEEDS[1..] {
            speed = step(speed, true);
            assert_eq!(speed, Speed::PerSecond(*expected));
        }
        assert_eq!(step(speed, true), Speed::Max);
    }

    #[test]
    fn the_keys_of_the_help_are_each_there_once() {
        let listed: BTreeSet<(&str, &str)> =
            KEYS.iter().map(|(place, key, _)| (*place, *key)).collect();
        assert_eq!(listed.len(), KEYS.len());
        for (place, _, what) in KEYS {
            assert!(["everywhere", "cluster", "queues", "events"].contains(&place));
            assert!(!what.is_empty() && what.is_ascii(), "{what}");
        }
    }
}
