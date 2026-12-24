//! The queues, and the workloads that wait.
//!
//! The view is two tables and, once a workload is selected, what is
//! known of it:
//!
//! * **The queues**: each with how many of its workloads wait and
//!   run, and its standing — what it holds over what it is
//!   guaranteed — as a percentage.
//! * **The waiting**: each workload with its queue, its priority
//!   class, the GPUs it asks for, how long it has waited, and the
//!   scheduler's first reason for not placing it, in a few
//!   [plain words](reason_label). The table is
//!   [sorted](PendingSort) by the wait, longest first, or by the
//!   size, largest first.
//! * **The selected workload**: its
//!   [`workload_detail`](crate::model::Frame::workload_detail) — what
//!   it holds, where, the scheduler's latest decision about it with
//!   its score, and the reasons the decision gave.
//!
//! A row of the waiting has the view's cursor, marked `>`; the row of
//! the selected workload is marked `*`.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::widgets::StatefulWidget;

use super::theme::Theme;
use super::{fit, kebab, pane, percent_text, put, span_text};
use crate::model::{Frame, PendingRow, ReasonCode, WorkloadDetail, WorkloadId};

/// What the table of the waiting is sorted by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PendingSort {
    /// By how long each has waited, the longest first.
    #[default]
    Wait,
    /// By the GPUs each asks for, the most first.
    Size,
}

impl PendingSort {
    /// The other order.
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Wait => Self::Size,
            Self::Size => Self::Wait,
        }
    }

    /// The order in a word.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wait => "wait",
            Self::Size => "size",
        }
    }
}

/// Where the queue view stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct QueueViewState {
    /// What the waiting are sorted by.
    pub sort: PendingSort,
    /// The row of the waiting the cursor is on. One past the last is
    /// brought back when the view is drawn.
    pub row: usize,
    /// The first row of the waiting that is shown.
    pub top: usize,
}

/// The workloads that wait in `frame`, in the order `sort` says:
/// by the wait, longest first; or by the size, largest first, and
/// among those of one size the one that has waited longest. Ties are
/// broken by the workloads' IDs, so the order is the same every time.
#[must_use]
pub fn sorted_pending(frame: &Frame, sort: PendingSort) -> Vec<&PendingRow> {
    let mut rows: Vec<&PendingRow> = frame.pending.iter().collect();
    match sort {
        PendingSort::Wait => {
            rows.sort_by(|a, b| (b.waited_ms, &a.workload).cmp(&(a.waited_ms, &b.workload)))
        }
        PendingSort::Size => rows.sort_by(|a, b| {
            (b.gpus, b.waited_ms, &a.workload).cmp(&(a.gpus, a.waited_ms, &b.workload))
        }),
    }
    rows
}

/// The scheduler's reason `code` in a few plain words: what the table
/// of the waiting says in its last column. A code this does not know
/// — one added to the scheduler since — is shown as it is.
///
/// ```
/// use topsched_viz::model::ReasonCode;
/// use topsched_viz::tui::queue_view::reason_label;
///
/// assert_eq!(reason_label(ReasonCode::NoNvlinkDomainFits), "no NVLink domain fits");
/// assert_eq!(reason_label(ReasonCode::QuotaExceeded), "over quota");
/// ```
#[must_use]
pub fn reason_label(code: ReasonCode) -> &'static str {
    match code.as_str() {
        "QUOTA_EXCEEDED" => "over quota",
        "INSUFFICIENT_CAPACITY" => "not enough free GPUs",
        "NO_NVLINK_DOMAIN_FITS" => "no NVLink domain fits",
        "RAIL_ALIGNMENT_IMPOSSIBLE" => "rails cannot be aligned",
        "OVERSUBSCRIPTION_LIMIT" => "fabric too oversubscribed",
        "BANDWIDTH_EXCEEDED" => "not enough bandwidth",
        "HEALTH_EXCLUDED" => "hardware out of service",
        "PLANE_UNAVAILABLE" => "fabric plane down",
        "CONSTRAINT_UNSATISFIABLE" => "constraints cannot be met",
        "ISOLATION_UNAVAILABLE" => "no isolated capacity",
        "RESERVATION_HELD" => "reserved for another",
        "PREEMPTION_PENDING" => "waiting for a preemption",
        "AWAITING_CHECKPOINT" => "waiting for a checkpoint",
        "ADMISSION_CHECK_PENDING" => "admission check pending",
        "TIME_BUDGET_EXCEEDED" => "scheduler out of time",
        other => other,
    }
}

/// The name of `domain` in `frame`'s cluster, or its number if the
/// cluster has no such domain.
fn domain_name(frame: &Frame, domain: crate::model::DomainId) -> String {
    frame
        .domain_detail(domain)
        .map_or_else(|_| format!("domain {domain}"), |detail| detail.name)
}

/// What is known of a workload, a line each: what it holds and where,
/// the scheduler's latest decision about it with its score, the
/// reasons the decision gave, and how long it has waited if it does.
#[must_use]
pub fn workload_lines(frame: &Frame, detail: &WorkloadDetail) -> Vec<String> {
    let mut lines = Vec::new();
    let slot = detail.slot.map_or_else(String::new, |slot| {
        format!("  slot {}", Theme::slot_label(slot))
    });
    lines.push(format!("workload {}{slot}", detail.workload));
    match (&detail.allocation, detail.allocation_state) {
        (Some(allocation), Some(state)) => {
            let spares = match detail.spares.len() {
                0 => String::new(),
                1 => ", 1 spare".to_owned(),
                n => format!(", {n} spares"),
            };
            lines.push(format!(
                "holds {} GPUs{spares} by {allocation} ({state})",
                detail.gpus.len()
            ));
        }
        _ if detail.pending.is_none() && frame.is_detached() => {
            lines.push("what it holds is not kept in history".to_owned());
        }
        _ => lines.push("holds no GPUs".to_owned()),
    }
    if !detail.nvlink_domains.is_empty() {
        let names: Vec<String> = detail
            .nvlink_domains
            .iter()
            .take(4)
            .map(|domain| domain_name(frame, *domain))
            .collect();
        let more = match detail.nvlink_domains.len().saturating_sub(names.len()) {
            0 => String::new(),
            more => format!(" and {more} more"),
        };
        lines.push(format!(
            "in {} NVLink domains: {}{more}",
            detail.nvlink_domains.len(),
            names.join(", ")
        ));
    }
    if let Some(row) = &detail.pending {
        lines.push(format!(
            "waits {} for {} GPUs in {} ({})",
            span_text(row.waited_ms),
            row.gpus,
            row.queue,
            row.class
        ));
    }
    match detail.decision {
        Some(kind) => {
            let mut line = format!("decision: {kind}");
            if let Some(scope) = detail.scope {
                line.push_str(&format!(", scope {}", domain_name(frame, scope)));
            }
            if let Some(score) = &detail.score {
                line.push_str(&format!(", score {}", score.total));
            }
            lines.push(line);
            if let Some(score) = &detail.score {
                let terms: Vec<String> = score
                    .terms
                    .iter()
                    .map(|(term, value)| format!("{} {value}", kebab(term)))
                    .collect();
                if !terms.is_empty() {
                    lines.push(format!("  {}", terms.join(", ")));
                }
            }
        }
        None => lines.push("decision: none at hand".to_owned()),
    }
    for reason in &detail.top_reasons {
        let mut line = format!("why: {}", reason_label(reason.code));
        if reason.count > 1 {
            line.push_str(&format!(" x{}", reason.count));
        }
        if let Some(level) = &reason.level {
            line.push_str(&format!(" at {}", kebab(level)));
        }
        if let Some(domain) = reason.domain {
            line.push_str(&format!(" in {}", domain_name(frame, domain)));
        }
        if !reason.detail.is_empty() {
            line.push_str(&format!(": {}", reason.detail));
        }
        lines.push(line);
    }
    lines
}

/// The queues and the waiting, as a widget. See the
/// [module documentation](self).
#[derive(Clone, Copy, Debug)]
pub struct QueueView<'a> {
    /// The frame.
    pub frame: &'a Frame,
    /// How it is drawn.
    pub theme: &'a Theme,
    /// The selected workload.
    pub selection: Option<&'a WorkloadId>,
    /// Whether the view has the focus.
    pub focused: bool,
}

/// A column of a table: its heading, its width, and whether it is
/// set to the right.
struct Column {
    heading: String,
    width: usize,
    right: bool,
}

/// Writes a row of a table at `y`: every field in its column.
fn row(
    buf: &mut Buffer,
    area: Rect,
    y: u16,
    columns: &[Column],
    fields: &[String],
    style: Style,
    theme: &Theme,
) {
    let mut x = area.x;
    for (column, field) in columns.iter().zip(fields) {
        let text = fit(field, column.width, theme);
        let pad = column.width - text.chars().count();
        let at = if column.right { x + pad as u16 } else { x };
        put(buf, area, at, y, &text, style);
        x += column.width as u16 + 1;
    }
}

impl StatefulWidget for QueueView<'_> {
    type State = QueueViewState;

    fn render(self, area: Rect, buf: &mut Buffer, state: &mut QueueViewState) {
        let (frame, theme) = (self.frame, self.theme);
        let title = format!(
            "queues: {} waiting, by {}",
            frame.pending.len(),
            state.sort.as_str()
        );
        let inner = pane(buf, area, &title, theme, self.focused);
        if inner.height == 0 || inner.width < 8 {
            return;
        }
        let width = usize::from(inner.width);
        let mut y = inner.y;

        // The selected workload, at the bottom, in at most a third.
        let detail = self
            .selection
            .and_then(|workload| frame.workload_detail(workload).ok());
        let lines = detail
            .as_ref()
            .map(|detail| workload_lines(frame, detail))
            .or_else(|| {
                self.selection
                    .map(|workload| vec![format!("workload {workload}: not in this frame")])
            });
        let detail_rows = lines
            .as_ref()
            .map_or(0, |lines| (lines.len() as u16 + 1).min(inner.height / 3));
        let tables_bottom = inner.bottom() - detail_rows;

        // The queues.
        let name_width = width.saturating_sub(3 * 9).clamp(8, 28);
        let columns = [
            Column {
                heading: "queue".to_owned(),
                width: name_width,
                right: false,
            },
            Column {
                heading: "pending".to_owned(),
                width: 8,
                right: true,
            },
            Column {
                heading: "running".to_owned(),
                width: 8,
                right: true,
            },
            Column {
                heading: "standing".to_owned(),
                width: 8,
                right: true,
            },
        ];
        let headings: Vec<String> = columns.iter().map(|c| c.heading.clone()).collect();
        row(buf, inner, y, &columns, &headings, theme.strong(), theme);
        y += 1;
        let room = usize::from((tables_bottom.saturating_sub(y) / 3).max(2));
        for queue in frame.queues.iter().take(room) {
            if y >= tables_bottom {
                break;
            }
            let fields = [
                queue.queue.to_string(),
                queue.pending.to_string(),
                queue.running.to_string(),
                percent_text(queue.standing_bp),
            ];
            row(buf, inner, y, &columns, &fields, Style::new(), theme);
            y += 1;
        }
        if frame.queues.len() > room && y < tables_bottom {
            let more = format!("+{} more queues", frame.queues.len() - room);
            put(buf, inner, inner.x, y, &more, theme.faint());
            y += 1;
        }
        if frame.queues.is_empty() && y < tables_bottom {
            put(buf, inner, inner.x, y, "no queue has work", theme.faint());
            y += 1;
        }
        y += 1;

        // The waiting.
        if y < tables_bottom {
            let mark = theme.sort_mark();
            let by = |sort: PendingSort, heading: &str| {
                if state.sort == sort {
                    format!("{heading}{mark}")
                } else {
                    heading.to_owned()
                }
            };
            // The columns of names are as wide as their longest name,
            // within bounds, so that the reason has what is left.
            let longest = |of: &dyn Fn(&PendingRow) -> usize, least: usize, most: usize| {
                frame
                    .pending
                    .iter()
                    .map(of)
                    .max()
                    .unwrap_or(0)
                    .clamp(least, most)
            };
            let queue_width = longest(&|row| row.queue.as_str().len(), 5, 15);
            let class_width = longest(&|row| row.class.as_str().len(), 5, 7);
            let name_most = (width / 3).clamp(8, 24);
            let name_width = longest(&|row| row.workload.as_str().len(), 8, name_most);
            let fixed = 1 + 1 + name_width + 1 + queue_width + 1 + class_width + 1 + 5 + 1 + 6 + 1;
            let reason_width = width.saturating_sub(fixed);
            let columns = [
                Column {
                    heading: String::new(),
                    width: 1,
                    right: false,
                },
                Column {
                    heading: "workload".to_owned(),
                    width: name_width,
                    right: false,
                },
                Column {
                    heading: "queue".to_owned(),
                    width: queue_width,
                    right: false,
                },
                Column {
                    heading: "class".to_owned(),
                    width: class_width,
                    right: false,
                },
                Column {
                    heading: by(PendingSort::Size, "gpus"),
                    width: 5,
                    right: true,
                },
                Column {
                    heading: by(PendingSort::Wait, "wait"),
                    width: 6,
                    right: true,
                },
                Column {
                    heading: "why it waits".to_owned(),
                    width: reason_width,
                    right: false,
                },
            ];
            let headings: Vec<String> = columns.iter().map(|c| c.heading.clone()).collect();
            row(buf, inner, y, &columns, &headings, theme.strong(), theme);
            y += 1;

            let rows = sorted_pending(frame, state.sort);
            let shown = usize::from(tables_bottom.saturating_sub(y));
            state.row = state.row.min(rows.len().saturating_sub(1));
            if state.row < state.top {
                state.top = state.row;
            } else if shown > 0 && state.row >= state.top + shown {
                state.top = state.row + 1 - shown;
            }
            state.top = state.top.min(rows.len().saturating_sub(shown));
            if rows.is_empty() && y < tables_bottom {
                put(buf, inner, inner.x, y, "nothing waits", theme.faint());
            }
            for (place, pending) in rows.iter().enumerate().skip(state.top).take(shown) {
                let cursor = place == state.row;
                let selected = self.selection == Some(&pending.workload);
                let marker = match (cursor, selected) {
                    (true, _) => ">",
                    (false, true) => "*",
                    (false, false) => " ",
                };
                let fields = [
                    marker.to_owned(),
                    pending.workload.to_string(),
                    pending.queue.to_string(),
                    pending.class.to_string(),
                    pending.gpus.to_string(),
                    span_text(pending.waited_ms),
                    pending.top_reason.map_or("-", reason_label).to_owned(),
                ];
                let style = match (cursor && self.focused, selected) {
                    (true, _) => theme.cursor(),
                    (false, true) => theme.strong(),
                    (false, false) => Style::new(),
                };
                row(buf, inner, y, &columns, &fields, style, theme);
                y += 1;
            }
            // How far down the table goes, if it does not all fit.
            if rows.len() > shown && shown > 0 {
                let place = format!(
                    " {}-{} of {} ",
                    state.top + 1,
                    (state.top + shown).min(rows.len()),
                    rows.len()
                );
                let x = area.right().saturating_sub(place.len() as u16 + 2);
                put(buf, area, x, area.bottom() - 1, &place, theme.faint());
            }
        }

        // The selected workload.
        if let Some(lines) = lines {
            if detail_rows > 0 {
                let top = inner.bottom() - detail_rows;
                let rule: String =
                    std::iter::repeat_n(theme.box_chars().horizontal, width).collect();
                put(buf, inner, inner.x, top, &rule, theme.faint());
                put(buf, inner, inner.x + 1, top, " selected ", theme.strong());
                for (line, y) in lines.iter().zip(top + 1..inner.bottom()) {
                    put(
                        buf,
                        inner,
                        inner.x,
                        y,
                        &fit(line, width, theme),
                        Style::new(),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_reason_the_scheduler_has_reads_as_plain_words() {
        for code in ReasonCode::ALL {
            let label = reason_label(code);
            assert_ne!(label, code.as_str(), "{code} has no words of its own");
            assert!(label.len() <= 26, "{label} is too long for its column");
            assert!(!label.contains('_') && label.is_ascii(), "{label}");
        }
        let labels: std::collections::BTreeSet<&str> =
            ReasonCode::ALL.into_iter().map(reason_label).collect();
        assert_eq!(
            labels.len(),
            ReasonCode::ALL.len(),
            "two reasons read the same"
        );
    }

    #[test]
    fn the_orders_are_each_others_other() {
        assert_eq!(PendingSort::default(), PendingSort::Wait);
        assert_eq!(PendingSort::Wait.toggled(), PendingSort::Size);
        assert_eq!(PendingSort::Size.toggled(), PendingSort::Wait);
        assert_eq!(
            (PendingSort::Wait.as_str(), PendingSort::Size.as_str()),
            ("wait", "size")
        );
    }
}
