//! The cluster, at the current zoom.
//!
//! The view draws what the [`Layout`] lays out for the
//! [`Zoom`] — a cell for every NVLink domain of the cluster, or for
//! every GPU of a block, or for every GPU and NIC of a node — with
//! what the [`Frame`] says each cell shows, inside the boxes of their
//! groups with the groups' names on them.
//!
//! ```text
//! ┌ ▸ cluster / su0 ────────────────────────────┐
//! │┌su0/rack0──────────┐┌su0/rack1──────────┐   │   the cells, in their
//! ││t0  ██ ██ ▒▒ ··    ││t0  [▓▓|▓▓]·· ··   │   │   groups' boxes
//! │└───────────────────┘└───────────────────┘   │
//! │· free  ∘ avoid  × down  ▒ reserved …        │   the legend
//! │██ job-1  ▓▓ job-7                           │
//! │─────────────────────────────────────────────│
//! │gpu 17: gb200 on node 2, in su0/rack1        │   the details of what
//! │running rank 3 (worker) of job-7 …           │   the cursor is on
//! └─────────────────────────────────────────────┘
//! ```
//!
//! # The cursor
//!
//! The cursor is on a cell — an NVLink domain, a GPU, a NIC — and is
//! drawn in reverse video. The arrows, or `h`, `j`, `k` and `l`, move
//! it to the nearest cell in their direction; a layout that is larger
//! than the view is scrolled so that the cursor stays on show. `Enter`
//! zooms in on what the cursor is on, and `Backspace` out again, and
//! the cursor goes along: into the block of its NVLink domain, onto
//! the node of its GPU, and back.
//!
//! # The details
//!
//! A pane says what the model knows of the cell under the cursor —
//! its [`gpu_detail`](Frame::gpu_detail),
//! [`domain_detail`](Frame::domain_detail) or
//! [`nic_detail`](Frame::nic_detail) — and of the selected workload,
//! its [`workload_detail`](Frame::workload_detail). It is under the
//! cells, or beside them where the view is much wider than it is
//! high.
//!
//! # The selected workload
//!
//! A workload that is selected, in any view, is outlined here at
//! every zoom: its cells stand between brackets, `[██|██]`. At
//! Cluster zoom those are the NVLink domains it has GPUs in.

use std::collections::BTreeSet;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::widgets::{StatefulWidget, Widget};

use super::queue_view::workload_lines;
use super::theme::{Legend, Theme};
use super::{dot, fit, kebab, pane, put};
use crate::model::{
    CellPos, CellState, CellTarget, DomainDetail, DomainId, Frame, GpuDetail, Layout, NicDetail,
    WorkloadId, Zoom, ZoomLayout, OTHER_SLOT,
};

/// A direction the cursor moves in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// To the left.
    Left,
    /// To the right.
    Right,
    /// Up.
    Up,
    /// Down.
    Down,
}

/// Where the cluster view stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClusterViewState {
    /// How closely the cluster is looked at.
    pub zoom: Zoom,
    /// The cell the cursor is on, if it is on one.
    pub cursor: Option<CellTarget>,
    /// How far the layout is scrolled: the column and the row of it
    /// at the top left of the view.
    pub scroll: (u16, u16),
    /// The size of the part of the view the cells are drawn in, as
    /// it was when the view was last drawn: what the layout is made
    /// for.
    pub viewport: (u16, u16),
}

impl Default for ClusterViewState {
    fn default() -> Self {
        Self::at(Zoom::Cluster)
    }
}

/// The cell nearest to `from` in the direction `direction`; the first
/// cell — the topmost, and of those the leftmost — if `from` is none
/// or not in the layout. `None` if there is no cell that way.
#[must_use]
pub fn step(
    cells: &ZoomLayout,
    from: Option<CellTarget>,
    direction: Direction,
) -> Option<CellTarget> {
    let Some(at) = from.and_then(|target| cells.position_of(target)) else {
        return cells
            .cells
            .iter()
            .min_by_key(|cell| (cell.y, cell.x))
            .map(|cell| cell.target);
    };
    let same_row = |cell: &&CellPos| cell.y < at.y + at.h && at.y < cell.y + cell.h;
    let aside = |cell: &CellPos| cell.x.abs_diff(at.x);
    let found = match direction {
        Direction::Left => cells
            .cells
            .iter()
            .filter(same_row)
            .filter(|cell| cell.x < at.x)
            .max_by_key(|cell| cell.x),
        Direction::Right => cells
            .cells
            .iter()
            .filter(same_row)
            .filter(|cell| cell.x > at.x)
            .min_by_key(|cell| cell.x),
        Direction::Up => cells
            .cells
            .iter()
            .filter(|cell| cell.y < at.y)
            .min_by_key(|cell| (at.y - cell.y, aside(cell), cell.x)),
        Direction::Down => cells
            .cells
            .iter()
            .filter(|cell| cell.y > at.y)
            .min_by_key(|cell| (cell.y - at.y, aside(cell), cell.x)),
    };
    found.map(|cell| cell.target)
}

impl ClusterViewState {
    /// A view at `zoom`, with the cursor on nothing.
    #[must_use]
    pub const fn at(zoom: Zoom) -> Self {
        Self {
            zoom,
            cursor: None,
            scroll: (0, 0),
            viewport: (80, 24),
        }
    }

    /// The layout the view shows: the zoom's, made for the view's
    /// width.
    fn cells<'a>(&self, layout: &'a Layout) -> &'a ZoomLayout {
        layout.layout_for(self.zoom, self.viewport.0)
    }

    /// Moves the cursor to the nearest cell in `direction`, or onto
    /// the first cell if it was on none. Returns whether it moved.
    pub fn move_cursor(&mut self, layout: &Layout, direction: Direction) -> bool {
        match step(self.cells(layout), self.cursor, direction) {
            Some(target) if Some(target) != self.cursor => {
                self.cursor = Some(target);
                true
            }
            _ => false,
        }
    }

    /// Looks at `zoom`, with the cursor on `cursor` if the zoom has
    /// such a cell.
    fn look(&mut self, layout: &Layout, zoom: Zoom, cursor: Option<CellTarget>) {
        self.zoom = zoom;
        self.scroll = (0, 0);
        let cells = self.cells(layout);
        self.cursor = cursor.filter(|target| cells.position_of(*target).is_some());
    }

    /// Zooms in on what the cursor is on: from the cluster into the
    /// block of its NVLink domain, from a block onto the node of its
    /// GPU; with the cursor on nothing, into the first block or onto
    /// the block's first node. The cursor goes along. Returns whether
    /// there was anything closer to look at: at a node there is not.
    pub fn zoom_in(&mut self, layout: &Layout, frame: &Frame) -> bool {
        match (self.zoom, self.cursor) {
            (Zoom::Cluster, cursor) => {
                let domain = match cursor {
                    Some(CellTarget::NvlinkDomain(domain)) => Some(domain),
                    _ => None,
                };
                let block = domain
                    .and_then(|domain| layout.block_of_nvlink_domain(domain))
                    .or_else(|| layout.blocks().first().map(|block| block.domain));
                let Some(block) = block else {
                    return false;
                };
                // The first GPU of the NVLink domain the cursor was on.
                let cells = layout.layout_for(Zoom::Domain(block), self.viewport.0);
                let first = domain.and_then(|domain| {
                    let mut gpus: Vec<&CellPos> = cells
                        .cells
                        .iter()
                        .filter(|cell| match cell.target {
                            CellTarget::Gpu(gpu) => {
                                let place = layout.nvlink_index_of_gpu(gpu.get() as usize);
                                layout.nvlink_domains().get(place) == Some(&domain)
                            }
                            _ => false,
                        })
                        .collect();
                    gpus.sort_by_key(|cell| (cell.y, cell.x));
                    gpus.first().map(|cell| cell.target)
                });
                self.look(layout, Zoom::Domain(block), first);
                true
            }
            (Zoom::Domain(block), cursor) => {
                let node = match cursor {
                    Some(CellTarget::Gpu(gpu)) => frame.gpu_detail(gpu).ok().map(|gpu| gpu.node),
                    _ => None,
                };
                let node =
                    node.or_else(|| layout.block(block).and_then(|b| b.nodes.first().copied()));
                let Some(node) = node else {
                    return false;
                };
                self.look(layout, Zoom::Node(node), cursor);
                true
            }
            (Zoom::Node(_), _) => false,
        }
    }

    /// Zooms out: from a node to its block, from a block to the
    /// cluster. The cursor goes along: onto the GPU it was on or
    /// beside, onto the NVLink domain of its GPU. Returns whether
    /// there was anything wider to look at.
    pub fn zoom_out(&mut self, layout: &Layout, frame: &Frame) -> bool {
        match self.zoom {
            Zoom::Cluster => false,
            Zoom::Domain(block) => {
                let domain = match self.cursor {
                    Some(CellTarget::Gpu(gpu)) => layout
                        .nvlink_domains()
                        .get(layout.nvlink_index_of_gpu(gpu.get() as usize))
                        .copied(),
                    _ => layout
                        .block(block)
                        .and_then(|block| block.nvlink_domains.first().copied()),
                };
                self.look(layout, Zoom::Cluster, domain.map(CellTarget::NvlinkDomain));
                true
            }
            Zoom::Node(node) => {
                let Some(block) = layout.block_of_node(node) else {
                    self.look(layout, Zoom::Cluster, None);
                    return true;
                };
                // The GPU the cursor was on; from a NIC, a GPU of its
                // node, the first.
                let gpu = match self.cursor {
                    Some(CellTarget::Gpu(gpu)) => Some(CellTarget::Gpu(gpu)),
                    _ => {
                        let _ = frame;
                        self.cells(layout)
                            .cells
                            .iter()
                            .filter(|cell| matches!(cell.target, CellTarget::Gpu(_)))
                            .min_by_key(|cell| (cell.y, cell.x))
                            .map(|cell| cell.target)
                    }
                };
                self.look(layout, Zoom::Domain(block), gpu);
                true
            }
        }
    }

    /// The zoom in words: `cluster`, `cluster / su0`,
    /// `cluster / su0 / node 12`.
    #[must_use]
    pub fn path(&self, layout: &Layout) -> String {
        let title = |block: DomainId| {
            layout
                .block(block)
                .map_or_else(|| format!("domain {block}"), |block| block.title.clone())
        };
        match self.zoom {
            Zoom::Cluster => "cluster".to_owned(),
            Zoom::Domain(block) => format!("cluster / {}", title(block)),
            Zoom::Node(node) => match layout.block_of_node(node) {
                Some(block) => format!("cluster / {} / node {node}", title(block)),
                None => format!("cluster / node {node}"),
            },
        }
    }
}

// ---------------------------------------------------------------------
// The details
// ---------------------------------------------------------------------

/// The name of `domain`, or its number if the frame's cluster has no
/// such domain.
fn domain_name(frame: &Frame, domain: DomainId) -> String {
    frame
        .domain_detail(domain)
        .map_or_else(|_| format!("domain {domain}"), |detail| detail.name)
}

/// The workload a slot is of, as the frame's legend has it.
fn slot_name(frame: &Frame, slot: u8) -> String {
    if slot >= OTHER_SLOT {
        return format!("one of {} others", frame.in_other);
    }
    frame.legend.iter().find(|(of, _)| *of == slot).map_or_else(
        || format!("slot {slot}"),
        |(_, workload)| workload.to_string(),
    )
}

/// What is known of a GPU, a line each.
#[must_use]
pub fn gpu_lines(frame: &Frame, detail: &GpuDetail) -> Vec<String> {
    let mut lines = vec![format!(
        "gpu {}: {} on node {}, in {}",
        detail.gpu,
        detail.model,
        detail.node,
        domain_name(frame, detail.nvlink_domain)
    )];
    let state = Theme::state_name(detail.state);
    let whose = match (&detail.workload, detail.state.slot()) {
        (Some(workload), _) => format!(" of {workload}"),
        (None, Some(slot)) => format!(" for {}", slot_name(frame, slot)),
        (None, None) => String::new(),
    };
    let rank = match (detail.rank, &detail.role) {
        (Some(rank), Some(role)) => format!(" rank {rank} ({role})"),
        (Some(rank), None) => format!(" rank {rank}"),
        _ => match detail.state {
            CellState::Running { rank, .. } => format!(" rank {rank}"),
            _ => String::new(),
        },
    };
    lines.push(format!("{state}{rank}{whose}"));
    if let (Some(allocation), Some(state)) = (&detail.allocation, detail.allocation_state) {
        lines.push(format!("held by {allocation} ({state})"));
    }
    match (detail.nic, detail.rail, detail.plane) {
        (Some(nic), Some(rail), Some(plane)) => {
            lines.push(format!(
                "sends through nic {nic}: rail {rail}, plane {plane}"
            ));
        }
        (Some(nic), _, _) => lines.push(format!("sends through nic {nic}")),
        _ => {}
    }
    match &detail.health {
        Some(health) => {
            lines.push(format!(
                "health: {}, {}, risk {}",
                kebab(&health.state),
                kebab(&health.placeability),
                health.risk
            ));
            if !health.reasons.is_empty() {
                lines.push(format!("  {}", health.reasons.join("; ")));
            }
        }
        None => lines.push("health: not known".to_owned()),
    }
    lines
}

/// What is known of a domain, a line each.
#[must_use]
pub fn domain_lines(frame: &Frame, detail: &DomainDetail) -> Vec<String> {
    let counts = &detail.counts;
    let mut lines = vec![
        format!(
            "{} ({}): {} GPUs, {} held",
            detail.name,
            kebab(&detail.level),
            counts.total(),
            counts.occupied()
        ),
        format!(
            "running {}, committing {}, spare {}, releasing {}",
            counts.running, counts.committing, counts.spare, counts.releasing
        ),
        format!(
            "free {}, avoid {}, down {}, reserved {}",
            counts.free, counts.free_avoid, counts.down, counts.reserved
        ),
    ];
    if !detail.free_by_model.is_empty() {
        let free: Vec<String> = detail
            .free_by_model
            .iter()
            .map(|(model, count)| format!("{count} {model}"))
            .collect();
        lines.push(format!("to be had: {}", free.join(", ")));
    }
    if !detail.workloads.is_empty() {
        let shown: Vec<String> = detail
            .workloads
            .iter()
            .take(4)
            .map(|found| format!("{} ({})", found.workload, found.gpus))
            .collect();
        let more = match detail.workloads.len() - shown.len() {
            0 => String::new(),
            more => format!(" and {more} more"),
        };
        lines.push(format!("workloads: {}{more}", shown.join(", ")));
    }
    for reservation in detail.reservations.iter().take(2) {
        lines.push(format!(
            "reserved: {} GPUs in {} for {}",
            reservation.gpus,
            domain_name(frame, reservation.claim),
            reservation.workload
        ));
    }
    if detail.reservations.len() > 2 {
        lines.push(format!(
            "and {} more reservations",
            detail.reservations.len() - 2
        ));
    }
    lines
}

/// What is known of a NIC, a line each.
#[must_use]
pub fn nic_lines(frame: &Frame, detail: &NicDetail) -> Vec<String> {
    let mut lines = vec![format!(
        "nic {} on node {}: rail {}, plane {}, on {}",
        detail.nic,
        detail.node,
        detail.rail,
        detail.plane,
        domain_name(frame, detail.pcie_switch)
    )];
    if detail.ranks.is_empty() {
        lines.push("no rank sends through it".to_owned());
    }
    for (workload, rank, gpu) in detail.ranks.iter().take(4) {
        lines.push(format!("carries rank {rank} of {workload}, on gpu {gpu}"));
    }
    if detail.ranks.len() > 4 {
        lines.push(format!("and {} more ranks", detail.ranks.len() - 4));
    }
    lines
}

// ---------------------------------------------------------------------
// The view
// ---------------------------------------------------------------------

/// The cluster at the current zoom, as a widget. See the
/// [module documentation](self).
#[derive(Clone, Copy, Debug)]
pub struct ClusterView<'a> {
    /// Where everything goes.
    pub layout: &'a Layout,
    /// What every cell shows.
    pub frame: &'a Frame,
    /// How it is drawn.
    pub theme: &'a Theme,
    /// The selected workload.
    pub selection: Option<&'a WorkloadId>,
    /// Whether the view has the focus.
    pub focused: bool,
}

/// Which cells are the selected workload's.
enum Marked {
    /// None: nothing is selected, or the selected workload has no
    /// cell.
    None,
    /// Those of a slot the workload has to itself.
    Slot(u8),
    /// These GPUs, by ID: of a workload that shares its slot.
    Gpus(Vec<bool>),
}

impl Marked {
    fn of(frame: &Frame, selection: Option<&WorkloadId>) -> Self {
        let Some(workload) = selection else {
            return Self::None;
        };
        match frame.slot_of(workload) {
            Some(slot) if slot < OTHER_SLOT => Self::Slot(slot),
            Some(_) => {
                let mut gpus = vec![false; frame.cells.len()];
                if let Ok(detail) = frame.workload_detail(workload) {
                    for gpu in detail.gpus.iter().chain(&detail.spares) {
                        if let Some(marked) = gpus.get_mut(gpu.get() as usize) {
                            *marked = true;
                        }
                    }
                }
                Self::Gpus(gpus)
            }
            None => Self::None,
        }
    }

    fn gpu(&self, index: usize, state: CellState) -> bool {
        match self {
            Self::None => false,
            Self::Slot(slot) => state.slot() == Some(*slot),
            Self::Gpus(gpus) => gpus.get(index).copied().unwrap_or(false),
        }
    }

    /// The NVLink domains with a marked GPU, by their place among the
    /// layout's.
    fn domains(&self, layout: &Layout, frame: &Frame) -> Vec<bool> {
        let mut domains = vec![false; layout.nvlink_domains().len()];
        if matches!(self, Self::None) {
            return domains;
        }
        for (index, state) in frame.cells.iter().enumerate() {
            if self.gpu(index, *state) {
                if let Some(marked) = domains.get_mut(layout.nvlink_index_of_gpu(index)) {
                    *marked = true;
                }
            }
        }
        domains
    }
}

impl ClusterView<'_> {
    /// The lines of the details pane: what the cursor is on.
    fn cursor_lines(&self, state: &ClusterViewState) -> Vec<String> {
        let frame = self.frame;
        let unknown = |what: String| vec![format!("{what} is not in this cluster")];
        match state.cursor {
            None => vec![
                "the cursor is on no cell".to_owned(),
                "arrows or hjkl move it; Enter zooms in, Backspace out".to_owned(),
            ],
            Some(CellTarget::Gpu(gpu)) => frame
                .gpu_detail(gpu)
                .map_or_else(|_| unknown(format!("gpu {gpu}")), |d| gpu_lines(frame, &d)),
            Some(CellTarget::NvlinkDomain(domain)) => frame.domain_detail(domain).map_or_else(
                |_| unknown(format!("domain {domain}")),
                |d| domain_lines(frame, &d),
            ),
            Some(CellTarget::Nic(nic)) => frame
                .nic_detail(nic)
                .map_or_else(|_| unknown(format!("nic {nic}")), |d| nic_lines(frame, &d)),
        }
    }

    /// The lines of the details pane about the selected workload.
    fn selection_lines(&self) -> Vec<String> {
        let Some(workload) = self.selection else {
            return Vec::new();
        };
        match self.frame.workload_detail(workload) {
            Ok(detail) => workload_lines(self.frame, &detail),
            Err(_) => vec![format!("workload {workload}: not in this frame")],
        }
    }

    /// Draws the cells in `grid`, and returns the slots of the GPUs
    /// that are on show.
    fn cells(&self, grid: Rect, buf: &mut Buffer, state: &mut ClusterViewState) -> Vec<u8> {
        let (layout, frame, theme) = (self.layout, self.frame, self.theme);
        state.viewport = (grid.width, grid.height);
        let cells = layout.layout_for(state.zoom, grid.width);
        let cursor = state.cursor.and_then(|target| cells.position_of(target));

        // Scrolled so that the cursor, and the border beside it, is
        // on show; and no further than the layout goes.
        let (mut sx, mut sy) = state.scroll;
        if let Some(at) = cursor {
            let (left, right) = (at.x.saturating_sub(1), at.x + at.w + 1);
            if left < sx {
                sx = left;
            } else if right > sx + grid.width {
                sx = right - grid.width;
            }
            let (top, bottom) = (at.y.saturating_sub(1), at.y + at.h + 1);
            if top < sy {
                sy = top;
            } else if bottom > sy + grid.height {
                sy = bottom - grid.height;
            }
        }
        sx = sx.min(cells.size.0.saturating_sub(grid.width));
        sy = sy.min(cells.size.1.saturating_sub(grid.height));
        state.scroll = (sx, sy);
        let at = |x: u16, y: u16| {
            (
                i32::from(grid.x) + i32::from(x) - i32::from(sx),
                i32::from(grid.y) + i32::from(y) - i32::from(sy),
            )
        };
        let on_show = |x: u16, y: u16, w: u16, h: u16| {
            x < sx + grid.width && x + w > sx && y < sy + grid.height && y + h > sy
        };

        // The boxes of the groups, with their names.
        let lines = theme.box_chars();
        let faint = theme.faint();
        for group in &cells.groups {
            if !on_show(group.x, group.y, group.w, group.h) || group.w < 2 || group.h < 2 {
                continue;
            }
            let (right, bottom) = (group.x + group.w - 1, group.y + group.h - 1);
            for x in group.x + 1..right {
                for y in [group.y, bottom] {
                    let (px, py) = at(x, y);
                    dot(buf, grid, px, py, lines.horizontal, faint);
                }
            }
            for y in group.y + 1..bottom {
                for x in [group.x, right] {
                    let (px, py) = at(x, y);
                    dot(buf, grid, px, py, lines.vertical, faint);
                }
            }
            for (x, y, corner) in [
                (group.x, group.y, lines.top_left),
                (right, group.y, lines.top_right),
                (group.x, bottom, lines.bottom_left),
                (right, bottom, lines.bottom_right),
            ] {
                let (px, py) = at(x, y);
                dot(buf, grid, px, py, corner, faint);
            }
            let title = group.visible_title();
            for (place, c) in title.chars().enumerate() {
                let (px, py) = at(group.x + 1 + place as u16, group.y);
                dot(buf, grid, px, py, c, Style::new());
            }
        }
        for label in &cells.labels {
            if !on_show(label.x, label.y, label.text.chars().count() as u16, 1) {
                continue;
            }
            for (place, c) in label.text.chars().enumerate() {
                let (px, py) = at(label.x + place as u16, label.y);
                dot(buf, grid, px, py, c, faint);
            }
        }

        // The cells; those of the selected workload between brackets.
        let marked = Marked::of(frame, self.selection);
        let marked_domains = match state.zoom {
            Zoom::Cluster => marked.domains(layout, frame),
            _ => Vec::new(),
        };
        let mut slots: BTreeSet<u8> = BTreeSet::new();
        let mut opened: BTreeSet<(i32, i32)> = BTreeSet::new();
        let mut closed: BTreeSet<(i32, i32)> = BTreeSet::new();
        for cell in &cells.cells {
            if !on_show(cell.x.saturating_sub(1), cell.y, cell.w + 2, cell.h) {
                continue;
            }
            let mut outlined = false;
            let (text, style): (Vec<char>, Style) = match cell.target {
                CellTarget::Gpu(gpu) => {
                    let index = gpu.get() as usize;
                    let shown = frame.cells.get(index).copied().unwrap_or_default();
                    if let Some(slot) = shown.slot() {
                        slots.insert(slot);
                    }
                    outlined = marked.gpu(index, shown);
                    let look = theme.cell(shown);
                    let mut text = vec![look.glyph; usize::from(cell.w)];
                    if let (Some(label), Some(second)) = (look.label, text.get_mut(1)) {
                        *second = label;
                    }
                    (text, look.style)
                }
                CellTarget::NvlinkDomain(domain) => {
                    let aggregate = frame.domain(domain);
                    let eighths = aggregate.map_or(0, |found| found.fill_eighths);
                    let down =
                        aggregate.is_some_and(|found| found.counts.down > 0 || found.held_down > 0);
                    outlined = aggregate.is_some_and(|found| {
                        frame
                            .domains
                            .binary_search_by_key(&found.domain, |a| a.domain)
                            .ok()
                            .and_then(|place| marked_domains.get(place).copied())
                            .unwrap_or(false)
                    });
                    let mut text = vec![theme.shade(eighths); usize::from(cell.w)];
                    // A domain with a GPU out of service says so in
                    // its last column.
                    if let (true, Some(last)) = (down && cell.w > 1, text.last_mut()) {
                        *last = theme.glyph(CellState::Down);
                    }
                    let style = if eighths == 0 { faint } else { Style::new() };
                    (text, style)
                }
                CellTarget::Nic(nic) => {
                    let text = frame.nic_detail(nic).map_or_else(
                        |_| format!("nic {nic}"),
                        |detail| {
                            let used = if detail.ranks.is_empty() { "" } else { "*" };
                            format!("r{} p{}{used}", detail.rail, detail.plane)
                        },
                    );
                    let mut text: Vec<char> = text.chars().take(usize::from(cell.w)).collect();
                    text.resize(usize::from(cell.w), ' ');
                    (text, Style::new())
                }
            };
            for row in 0..cell.h {
                for (place, c) in text.iter().enumerate() {
                    let (px, py) = at(cell.x + place as u16, cell.y + row);
                    dot(buf, grid, px, py, *c, style);
                }
                if outlined {
                    let (open, y) = at(cell.x, cell.y + row);
                    opened.insert((open - 1, y));
                    closed.insert((open + i32::from(cell.w), y));
                }
            }
        }
        // The brackets: one that closes a cell and opens the next is
        // a bar between the two.
        let outline = theme.outline();
        for (x, y) in &opened {
            let c = if closed.contains(&(*x, *y)) { '|' } else { '[' };
            dot(buf, grid, *x, *y, c, outline);
        }
        for (x, y) in closed.difference(&opened) {
            dot(buf, grid, *x, *y, ']', outline);
        }

        // The cursor, in reverse video.
        if let Some(cursor) = cursor {
            for row in 0..cursor.h {
                for column in 0..cursor.w {
                    let (px, py) = at(cursor.x + column, cursor.y + row);
                    let inside = px >= i32::from(grid.x)
                        && px < i32::from(grid.right())
                        && py >= i32::from(grid.y)
                        && py < i32::from(grid.bottom());
                    if inside {
                        if let Some(cell) = buf.cell_mut((px as u16, py as u16)) {
                            cell.set_style(theme.cursor());
                        }
                    }
                }
            }
        }
        slots.into_iter().collect()
    }
}

impl StatefulWidget for ClusterView<'_> {
    type State = ClusterViewState;

    fn render(self, area: Rect, buf: &mut Buffer, state: &mut ClusterViewState) {
        let theme = self.theme;
        let title = state.path(self.layout);
        let inner = pane(buf, area, &title, theme, self.focused);
        if inner.width < 4 || inner.height < 2 {
            return;
        }

        // The details: beside the cells where the view is much wider
        // than it is high, and under them otherwise.
        let beside = inner.width >= 100 && inner.width >= 3 * inner.height;
        let lines = theme.box_chars();
        let (main, details) = if beside {
            let width = (inner.width / 3).clamp(30, 60);
            let rule = inner.right() - width - 1;
            for y in inner.y..inner.bottom() {
                dot(
                    buf,
                    inner,
                    rule.into(),
                    y.into(),
                    lines.vertical,
                    theme.faint(),
                );
            }
            (
                Rect::new(inner.x, inner.y, rule - inner.x, inner.height),
                Rect::new(rule + 1, inner.y, width, inner.height),
            )
        } else {
            let height = (inner.height / 4)
                .clamp(2, 9)
                .min(inner.height.saturating_sub(4));
            let rule = inner.bottom() - height - 1;
            for x in inner.x..inner.right() {
                dot(
                    buf,
                    inner,
                    x.into(),
                    rule.into(),
                    lines.horizontal,
                    theme.faint(),
                );
            }
            (
                Rect::new(inner.x, inner.y, inner.width, rule - inner.y),
                Rect::new(inner.x, rule + 1, inner.width, height),
            )
        };

        // The cells, and under them the legend.
        let legend_rows = match main.height {
            0..=7 => 0,
            8..=15 => 2,
            _ => 3,
        };
        let grid = Rect::new(main.x, main.y, main.width, main.height - legend_rows);
        let slots = self.cells(grid, buf, state);
        if legend_rows > 0 {
            Legend {
                theme,
                frame: self.frame,
                slots: &slots,
            }
            .render(
                Rect::new(main.x, grid.bottom(), main.width, legend_rows),
                buf,
            );
        }
        // Where the view is in a layout that does not all fit.
        let cells = self.layout.layout_for(state.zoom, grid.width);
        if cells.size.1 > grid.height || cells.size.0 > grid.width {
            let place = format!(
                " rows {}-{} of {} ",
                state.scroll.1 + 1,
                (state.scroll.1 + grid.height).min(cells.size.1),
                cells.size.1
            );
            let x = area.right().saturating_sub(place.len() as u16 + 2);
            put(buf, area, x, area.bottom() - 1, &place, theme.faint());
        }

        // The details: what the cursor is on, and the selected
        // workload — side by side if there is the room.
        let about_cursor = self.cursor_lines(state);
        let about_selection = self.selection_lines();
        let two = !beside && details.width >= 90 && !about_selection.is_empty();
        let left_width = if two {
            details.width / 2 - 1
        } else {
            details.width
        };
        let mut y = details.y;
        for line in &about_cursor {
            if y >= details.bottom() {
                break;
            }
            let text = fit(line, usize::from(left_width), theme);
            put(buf, details, details.x, y, &text, Style::new());
            y += 1;
        }
        let (x, mut y, width) = if two {
            let rule = details.x + left_width;
            for y in details.y..details.bottom() {
                dot(
                    buf,
                    details,
                    rule.into(),
                    y.into(),
                    lines.vertical,
                    theme.faint(),
                );
            }
            (rule + 2, details.y, details.right() - rule - 2)
        } else {
            (details.x, y + 1, details.width)
        };
        for line in &about_selection {
            if y >= details.bottom() {
                break;
            }
            put(
                buf,
                details,
                x,
                y,
                &fit(line, usize::from(width), theme),
                Style::new(),
            );
            y += 1;
        }
    }
}
