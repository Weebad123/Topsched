//! How things look.
//!
//! A [`Theme`] says, for everything a view draws, which character and
//! which style: in one of three [modes](ThemeMode).
//!
//! | | Colour | Glyphs | Borders |
//! | --- | --- | --- | --- |
//! | [`Color`](ThemeMode::Color) | A workload's cells in its slot's colour. | Unicode | Box-drawing characters. |
//! | [`Mono`](ThemeMode::Mono) | None: bold and dim only. | Unicode | Box-drawing characters. |
//! | [`Ascii`](ThemeMode::Ascii) | None: bold and dim only. | ASCII | `+`, `-`, `\|`. |
//!
//! # States
//!
//! Every [`CellState`] has a glyph of its own, the same in colour and
//! without:
//!
//! | State | Glyph | In ASCII |
//! | --- | --- | --- |
//! | Free | `·` | `.` |
//! | FreeAvoid | `∘` | `o` |
//! | Down | `×` | `x` |
//! | Reserved | `▒` | `:` |
//! | Committing | `◌` | `+` |
//! | Running | `█` | `#` |
//! | Spare | `s` | `s` |
//! | Releasing | `░` | `-` |
//!
//! # Slots
//!
//! A workload is told from another by its [slot](crate::model::JobSlots).
//!
//! * **In colour** a slot has one of [twelve colours](SLOT_COLOURS),
//!   taken round again for the slots from 12 to 63; so that two slots
//!   of one colour are not taken for one, the fill of a running cell
//!   is another glyph in every round: `█`, `▓`, `■`, `◆`, `●`, `▲`.
//! * **Without colour** a slot has a [label](Theme::slot_label) — a
//!   digit or a letter — written in the second column of each of its
//!   cells: `█a`.
//!
//! The [`Legend`] says both: the states, and the slots that are on
//! show with their workloads.
//!
//! # `NO_COLOR`
//!
//! [`Theme::from_env`] honours the [`NO_COLOR`](https://no-color.org)
//! convention: if the variable is there and not empty, a theme that
//! was to be in colour is [`Mono`](ThemeMode::Mono). The variables are
//! given to it; it reads no environment itself.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::widgets::Widget;

use super::{fit, put};
use crate::export::heatmap::Ramp;
use crate::model::{CellState, Frame, OTHER_SLOT};

/// The variable of the `NO_COLOR` convention.
pub const NO_COLOR: &str = "NO_COLOR";

/// How a [`Theme`] draws. See the [module documentation](self).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ThemeMode {
    /// In colour, with Unicode glyphs.
    #[default]
    Color,
    /// With Unicode glyphs, bold and dim, and no colour.
    Mono,
    /// With ASCII alone, bold and dim: for a terminal that has
    /// nothing else.
    Ascii,
}

/// The twelve colours of the slots: the seven of the Okabe-Ito
/// palette that are not black, which stay apart for the common kinds
/// of colour blindness, and five that fill the gaps between them.
/// Every one of them has a hue of its own — none reads as grey —
/// and stands out from a dark background by three to one or more.
/// Under the common kinds of colour blindness some of the twelve come
/// close to each other, which is why colour is never all that tells
/// two slots apart: see [the module documentation](self#slots).
pub const SLOT_COLOURS: [Color; 12] = [
    Color::Rgb(0x56, 0xB4, 0xE9), // sky blue
    Color::Rgb(0xE6, 0x9F, 0x00), // orange
    Color::Rgb(0x00, 0x9E, 0x73), // bluish green
    Color::Rgb(0xCC, 0x79, 0xA7), // reddish purple
    Color::Rgb(0xF0, 0xE4, 0x42), // yellow
    Color::Rgb(0x00, 0x72, 0xB2), // blue
    Color::Rgb(0xD5, 0x5E, 0x00), // vermillion
    Color::Rgb(0x99, 0x88, 0xDD), // lavender
    Color::Rgb(0x33, 0xBB, 0xAA), // teal
    Color::Rgb(0xAA, 0x44, 0x99), // purple
    Color::Rgb(0x99, 0x99, 0x33), // olive
    Color::Rgb(0xEE, 0x66, 0x77), // rose
];

/// The fill of a running cell in each round of the colours.
const ROUND_FILLS: [char; 6] = ['█', '▓', '■', '◆', '●', '▲'];

/// The labels of the slots without colour: the digits, the small
/// letters, the capitals, `+` for slot 62 and `*` for the slot every
/// further workload shares.
const SLOT_LABELS: &[u8; 64] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+*";

/// The characters of a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoxChars {
    /// The top and the bottom edge.
    pub horizontal: char,
    /// The left and the right edge.
    pub vertical: char,
    /// The corners, from the top left round to the bottom left.
    pub top_left: char,
    /// The top right corner.
    pub top_right: char,
    /// The bottom right corner.
    pub bottom_right: char,
    /// The bottom left corner.
    pub bottom_left: char,
}

/// What a cell is drawn with: its glyph, the label of its slot if the
/// theme writes one, and its style.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellLook {
    /// The glyph the cell is filled with.
    pub glyph: char,
    /// The label written in the cell's second column, if it has two:
    /// its slot's, in a theme without colour.
    pub label: Option<char>,
    /// The style of both.
    pub style: Style,
}

/// How things look. See the [module documentation](self).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Theme {
    /// The mode.
    pub mode: ThemeMode,
}

impl Theme {
    /// A theme in `mode`.
    #[must_use]
    pub const fn new(mode: ThemeMode) -> Self {
        Self { mode }
    }

    /// The theme that was asked for, `wanted`, as the environment
    /// `vars` allows it: with a `NO_COLOR` that is not empty among
    /// them, a theme in colour is [`ThemeMode::Mono`] instead.
    ///
    /// ```
    /// use topsched_viz::tui::{Theme, ThemeMode};
    ///
    /// let none: [(&str, &str); 0] = [];
    /// assert_eq!(Theme::from_env(ThemeMode::Color, none).mode, ThemeMode::Color);
    /// let set = [("TERM", "xterm"), ("NO_COLOR", "1")];
    /// assert_eq!(Theme::from_env(ThemeMode::Color, set).mode, ThemeMode::Mono);
    /// // Empty is not set; and what has no colour stays as it is.
    /// assert_eq!(Theme::from_env(ThemeMode::Color, [("NO_COLOR", "")]).mode, ThemeMode::Color);
    /// assert_eq!(Theme::from_env(ThemeMode::Ascii, set).mode, ThemeMode::Ascii);
    /// ```
    ///
    /// A program gives it `std::env::vars()`.
    #[must_use]
    pub fn from_env<K, V>(wanted: ThemeMode, vars: impl IntoIterator<Item = (K, V)>) -> Self
    where
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let no_colour = vars
            .into_iter()
            .any(|(name, value)| name.as_ref() == NO_COLOR && !value.as_ref().is_empty());
        let mode = match wanted {
            ThemeMode::Color if no_colour => ThemeMode::Mono,
            wanted => wanted,
        };
        Self { mode }
    }

    /// Whether the theme has colours.
    #[must_use]
    pub const fn has_colour(&self) -> bool {
        matches!(self.mode, ThemeMode::Color)
    }

    /// Whether the theme has ASCII alone.
    #[must_use]
    pub const fn is_ascii(&self) -> bool {
        matches!(self.mode, ThemeMode::Ascii)
    }

    /// The glyph of `state`: see [the table](self#states).
    #[must_use]
    pub const fn glyph(&self, state: CellState) -> char {
        let ascii = self.is_ascii();
        match state {
            CellState::Free => ['·', '.'][ascii as usize],
            CellState::FreeAvoid => ['∘', 'o'][ascii as usize],
            CellState::Down => ['×', 'x'][ascii as usize],
            CellState::Reserved { .. } => ['▒', ':'][ascii as usize],
            CellState::Committing { .. } => ['◌', '+'][ascii as usize],
            CellState::Running { .. } => ['█', '#'][ascii as usize],
            CellState::Spare { .. } => 's',
            CellState::Releasing { .. } => ['░', '-'][ascii as usize],
        }
    }

    /// The name of `state`, as the legend has it.
    #[must_use]
    pub const fn state_name(state: CellState) -> &'static str {
        match state {
            CellState::Free => "free",
            CellState::FreeAvoid => "avoid",
            CellState::Down => "down",
            CellState::Reserved { .. } => "reserved",
            CellState::Committing { .. } => "committing",
            CellState::Running { .. } => "running",
            CellState::Spare { .. } => "spare",
            CellState::Releasing { .. } => "releasing",
        }
    }

    /// The label of `slot`: a character that is its own. What a theme
    /// without colour writes beside a cell's glyph.
    #[must_use]
    pub const fn slot_label(slot: u8) -> char {
        SLOT_LABELS[if slot > OTHER_SLOT { OTHER_SLOT } else { slot } as usize] as char
    }

    /// The colour of `slot`: one of [`SLOT_COLOURS`], round again
    /// after twelve.
    #[must_use]
    pub const fn slot_colour(slot: u8) -> Color {
        SLOT_COLOURS[slot as usize % SLOT_COLOURS.len()]
    }

    /// The fill of a running cell of `slot`: in colour, the glyph of
    /// the slot's round of the colours; without, the one glyph of a
    /// running cell.
    #[must_use]
    pub const fn slot_fill(&self, slot: u8) -> char {
        match self.mode {
            ThemeMode::Color => {
                let round = slot as usize / SLOT_COLOURS.len();
                ROUND_FILLS[if round < ROUND_FILLS.len() {
                    round
                } else {
                    ROUND_FILLS.len() - 1
                }]
            }
            ThemeMode::Mono => '█',
            ThemeMode::Ascii => '#',
        }
    }

    /// What the cell of a GPU in `state` is drawn with.
    #[must_use]
    pub fn cell(&self, state: CellState) -> CellLook {
        let plain = Style::new();
        let glyph = match state {
            CellState::Running { slot, .. } => self.slot_fill(slot),
            state => self.glyph(state),
        };
        let style = match (state, state.slot()) {
            (CellState::Free, _) => self.faint(),
            (CellState::FreeAvoid, _) => plain,
            (CellState::Down, _) if self.has_colour() => plain
                .fg(Color::Rgb(0xD5, 0x5E, 0x00))
                .add_modifier(Modifier::BOLD),
            (CellState::Down, _) => plain.add_modifier(Modifier::BOLD),
            (_, Some(slot)) if self.has_colour() => plain.fg(Self::slot_colour(slot)),
            (CellState::Running { .. }, _) => plain.add_modifier(Modifier::BOLD),
            _ => plain,
        };
        let label = match state.slot() {
            Some(slot) if !self.has_colour() => Some(Self::slot_label(slot)),
            _ => None,
        };
        CellLook {
            glyph,
            label,
            style,
        }
    }

    /// The glyph of an NVLink domain that is `eighths` eighths full,
    /// at Cluster zoom: one of the eighth blocks `▁▂▃▄▅▆▇█`, or of the
    /// ASCII ramp `:-=+*#%@`; and for a domain nothing is held in, the
    /// glyph of a free cell.
    #[must_use]
    pub fn shade(&self, eighths: u8) -> char {
        if eighths == 0 {
            return self.glyph(CellState::Free);
        }
        // Of the ASCII ramp's ten characters the first two are the
        // blank and the dot of nothing held: the eight after them are
        // the eighths.
        let (ramp, skip) = if self.is_ascii() {
            (Ramp::Ascii, 1)
        } else {
            (Ramp::Shade, 0)
        };
        let step = usize::from(eighths.min(8)) + skip;
        ramp.chars().chars().nth(step).unwrap_or('#')
    }

    /// The characters boxes are drawn with: box-drawing characters,
    /// or in ASCII `+`, `-` and `|`.
    #[must_use]
    pub const fn box_chars(&self) -> BoxChars {
        if self.is_ascii() {
            BoxChars {
                horizontal: '-',
                vertical: '|',
                top_left: '+',
                top_right: '+',
                bottom_right: '+',
                bottom_left: '+',
            }
        } else {
            BoxChars {
                horizontal: '─',
                vertical: '│',
                top_left: '┌',
                top_right: '┐',
                bottom_right: '┘',
                bottom_left: '└',
            }
        }
    }

    /// The mark of something cut short.
    #[must_use]
    pub const fn ellipsis(&self) -> char {
        if self.is_ascii() {
            '~'
        } else {
            '…'
        }
    }

    /// The mark in the title of the pane that has the focus.
    #[must_use]
    pub const fn focus_mark(&self) -> char {
        if self.is_ascii() {
            '>'
        } else {
            '▸'
        }
    }

    /// What stands between two things on a line.
    #[must_use]
    pub const fn separator(&self) -> &'static str {
        if self.is_ascii() {
            " | "
        } else {
            " │ "
        }
    }

    /// The mark of a column a table is sorted by.
    #[must_use]
    pub const fn sort_mark(&self) -> char {
        if self.is_ascii() {
            'v'
        } else {
            '▼'
        }
    }

    /// The style of what matters: bold.
    #[must_use]
    pub fn strong(&self) -> Style {
        Style::new().add_modifier(Modifier::BOLD)
    }

    /// The style of what is in the background: dim.
    #[must_use]
    pub fn faint(&self) -> Style {
        Style::new().add_modifier(Modifier::DIM)
    }

    /// The style of a pane's title: bold where the focus is.
    #[must_use]
    pub fn title(&self, focused: bool) -> Style {
        if focused {
            self.strong()
        } else {
            Style::new()
        }
    }

    /// The style of the cursor and of a selected row: reverse video.
    #[must_use]
    pub fn cursor(&self) -> Style {
        Style::new().add_modifier(Modifier::REVERSED)
    }

    /// The style of what must not be overlooked: bold, and in colour
    /// vermillion. The words and marks beside it say so without it.
    #[must_use]
    pub fn alarm(&self) -> Style {
        let bold = self.strong();
        if self.has_colour() {
            bold.fg(Color::Rgb(0xD5, 0x5E, 0x00))
        } else {
            bold
        }
    }

    /// The style of the brackets round the selected workload's cells:
    /// bold, and in colour yellow.
    #[must_use]
    pub fn outline(&self) -> Style {
        let bold = self.strong();
        if self.has_colour() {
            bold.fg(Color::Rgb(0xF0, 0xE4, 0x42))
        } else {
            bold
        }
    }
}

/// Every state, as the legend lists them.
const STATES: [CellState; 8] = [
    CellState::Free,
    CellState::FreeAvoid,
    CellState::Down,
    CellState::Reserved { slot: 0 },
    CellState::Committing { slot: 0 },
    CellState::Running { slot: 0, rank: 0 },
    CellState::Spare { slot: 0 },
    CellState::Releasing { slot: 0 },
];

/// What the glyphs and the colours stand for: a line of the states,
/// and under it the slots that are on show, each with its workload.
///
/// The first line is the states, each glyph with its name, and a
/// word if the frame's health is not known. The lines after it are
/// the slots `slots` lists, as many as fit, each as its cells are
/// drawn — the fill in its colour, or the fill and its label — with
/// the workload it is of.
#[derive(Clone, Copy, Debug)]
pub struct Legend<'a> {
    /// How it is drawn.
    pub theme: &'a Theme,
    /// The frame the slots are of.
    pub frame: &'a Frame,
    /// The slots on show, in the order they are to be listed.
    pub slots: &'a [u8],
}

impl Legend<'_> {
    /// The states in a line: `· free  ∘ avoid  × down  …`.
    #[must_use]
    pub fn states_line(theme: &Theme) -> String {
        STATES
            .iter()
            .map(|state| format!("{} {}", theme.glyph(*state), Theme::state_name(*state)))
            .collect::<Vec<_>>()
            .join("  ")
    }

    /// The states in a line for a frame whose health is not known:
    /// in the place of the two states of health, which no cell of
    /// such a frame is in, the word that it is not known.
    #[must_use]
    pub fn states_line_without_health(theme: &Theme) -> String {
        let unwell = |state: &CellState| matches!(state, CellState::FreeAvoid | CellState::Down);
        let mut parts: Vec<String> = Vec::new();
        for state in STATES {
            if unwell(&state) {
                if state == CellState::FreeAvoid {
                    parts.push(format!(
                        "({} {} health unknown)",
                        theme.glyph(CellState::FreeAvoid),
                        theme.glyph(CellState::Down)
                    ));
                }
            } else {
                parts.push(format!(
                    "{} {}",
                    theme.glyph(state),
                    Theme::state_name(state)
                ));
            }
        }
        parts.join("  ")
    }

    /// The workload `slot` is of, as the legend names it: its ID, or
    /// for the slot that is shared how many share it.
    fn name_of(&self, slot: u8) -> String {
        if slot >= OTHER_SLOT {
            return format!("{} others", self.frame.in_other);
        }
        self.frame
            .legend
            .iter()
            .find(|(of, _)| *of == slot)
            .map_or_else(
                || format!("slot {slot}"),
                |(_, workload)| workload.to_string(),
            )
    }
}

impl Widget for Legend<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.height == 0 || area.width == 0 {
            return;
        }
        let theme = self.theme;
        let states = if self.frame.health_known {
            Self::states_line(theme)
        } else {
            Self::states_line_without_health(theme)
        };
        let width = usize::from(area.width);
        put(
            buf,
            area,
            area.x,
            area.y,
            &fit(&states, width, theme),
            theme.faint(),
        );

        // The slots, one after the other, on as many lines as there
        // are.
        let (mut x, mut y) = (area.x, area.y + 1);
        if y >= area.bottom() {
            return;
        }
        if self.slots.is_empty() {
            put(
                buf,
                area,
                x,
                y,
                "no workload's cells are on show at this zoom",
                theme.faint(),
            );
            return;
        }
        for (place, slot) in self.slots.iter().enumerate() {
            let look = theme.cell(CellState::Running {
                slot: *slot,
                rank: 0,
            });
            let name = fit(&self.name_of(*slot), 24, theme);
            let needed = 2 + 1 + name.chars().count() as u16 + 2;
            if x + needed > area.right() && x > area.x {
                (x, y) = (area.x, y + 1);
            }
            let left = self.slots.len() - place;
            if y >= area.bottom()
                || (y + 1 == area.bottom() && x + needed + 10 > area.right() && left > 1)
            {
                // No room for the rest: say how many are left out.
                let more = format!("+{left} more");
                let y = y.min(area.bottom() - 1);
                let x = area.right().saturating_sub(more.len() as u16).max(area.x);
                put(buf, area, x, y, &more, theme.faint());
                return;
            }
            let fill: String = [look.glyph, look.label.unwrap_or(look.glyph)]
                .iter()
                .collect();
            put(buf, area, x, y, &fill, look.style);
            put(buf, area, x + 3, y, &name, Style::new());
            x += needed;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    const THEMES: [Theme; 3] = [
        Theme::new(ThemeMode::Color),
        Theme::new(ThemeMode::Mono),
        Theme::new(ThemeMode::Ascii),
    ];

    #[test]
    fn every_state_has_a_glyph_of_its_own_in_every_theme() {
        for theme in THEMES {
            let glyphs: BTreeSet<char> = STATES.iter().map(|state| theme.glyph(*state)).collect();
            assert_eq!(glyphs.len(), STATES.len(), "{theme:?}");
            if theme.is_ascii() {
                assert!(glyphs.iter().all(char::is_ascii), "{glyphs:?}");
            }
        }
        let unicode: String = STATES.iter().map(|state| THEMES[0].glyph(*state)).collect();
        assert_eq!(unicode, "·∘×▒◌█s░");
        let ascii: String = STATES.iter().map(|state| THEMES[2].glyph(*state)).collect();
        assert_eq!(ascii, ".ox:+#s-");
    }

    #[test]
    fn a_slot_is_told_from_every_other_in_every_theme() {
        // In colour: by its colour and the fill of its round.
        let colour = THEMES[0];
        let looks: BTreeSet<String> = (0..64)
            .map(|slot| format!("{:?}{}", Theme::slot_colour(slot), colour.slot_fill(slot)))
            .collect();
        assert_eq!(looks.len(), 64);
        assert_eq!(Theme::slot_colour(12), Theme::slot_colour(0));
        assert_ne!(colour.slot_fill(12), colour.slot_fill(0));
        // No fill is the glyph of another state.
        for slot in 0..64 {
            let fill = colour.slot_fill(slot);
            let clash = STATES
                .iter()
                .filter(|state| !matches!(state, CellState::Running { .. }))
                .any(|state| colour.glyph(*state) == fill);
            assert!(!clash, "slot {slot} is filled with {fill}");
        }
        // Without: by its label.
        let labels: BTreeSet<char> = (0..64).map(Theme::slot_label).collect();
        assert_eq!(labels.len(), 64);
        assert!(labels.iter().all(char::is_ascii_graphic));
        assert_eq!(
            (
                Theme::slot_label(0),
                Theme::slot_label(10),
                Theme::slot_label(63)
            ),
            ('0', 'a', '*')
        );
        for theme in &THEMES[1..] {
            let look = theme.cell(CellState::Running { slot: 11, rank: 3 });
            assert_eq!(look.label, Some('b'));
            assert_eq!(look.style.fg, None, "no colour in {theme:?}");
        }
        assert_eq!(
            colour.cell(CellState::Running { slot: 11, rank: 3 }).label,
            None
        );
    }

    #[test]
    fn without_colour_there_is_bold_and_dim_only() {
        for theme in &THEMES[1..] {
            let styles = STATES.iter().map(|state| theme.cell(*state).style).chain([
                theme.alarm(),
                theme.outline(),
                theme.cursor(),
                theme.strong(),
                theme.faint(),
            ]);
            for style in styles {
                assert_eq!((style.fg, style.bg), (None, None), "{theme:?}");
            }
        }
        assert!(THEMES[0].alarm().fg.is_some() && THEMES[0].outline().fg.is_some());
    }

    #[test]
    fn the_shade_of_a_domain_is_its_eighths() {
        let shades: String = (0..=8).map(|eighths| THEMES[0].shade(eighths)).collect();
        assert_eq!(shades, "·▁▂▃▄▅▆▇█");
        let shades: String = (0..=8).map(|eighths| THEMES[2].shade(eighths)).collect();
        assert_eq!(shades, ".:-=+*#%@");
    }

    #[test]
    fn ascii_has_no_box_drawing_characters() {
        let ascii = THEMES[2];
        let lines = ascii.box_chars();
        for c in [
            lines.horizontal,
            lines.vertical,
            lines.top_left,
            lines.top_right,
            lines.bottom_left,
            lines.bottom_right,
            ascii.ellipsis(),
            ascii.focus_mark(),
            ascii.sort_mark(),
        ] {
            assert!(c.is_ascii(), "{c}");
        }
        assert!(ascii.separator().is_ascii());
        assert!(Legend::states_line(&ascii).is_ascii());
        assert_eq!(THEMES[1].box_chars().top_left, '┌');
    }
}
