//! What each cell shows at one moment.
//!
//! A [`Frame`] is the cluster at one moment as it is drawn: a
//! [`CellState`] for every GPU, an aggregate for every NVLink domain,
//! and the rows of the side panels. It is built from a [`FrameInput`],
//! which is everything a source knows of that moment in the
//! scheduler's own terms, and from nothing else.
//!
//! # What a cell shows
//!
//! A GPU's state is worked out in this order:
//!
//! 1. **Held.** A GPU that an allocation holds shows the allocation:
//!    [`Committing`](CellState::Committing) while the allocation is
//!    Committed, FabricReady or Bound, [`Running`](CellState::Running)
//!    with its rank once it runs, [`Releasing`](CellState::Releasing)
//!    while it is released; a hot spare of an allocation that is not
//!    being released is a [`Spare`](CellState::Spare). An allocation
//!    that has ended holds nothing.
//! 2. **Down.** A GPU nothing holds whose effective health excludes it
//!    is [`Down`](CellState::Down).
//! 3. **Reserved.** A GPU that is neither held nor down and lies in a
//!    domain an Active reservation claims is
//!    [`Reserved`](CellState::Reserved), for the first such
//!    reservation in the order of their IDs.
//! 4. **Free.** What is left is [`Free`](CellState::Free), or
//!    [`FreeAvoid`](CellState::FreeAvoid) if its effective health says
//!    to avoid it.
//!
//! Being held comes first: a GPU that fails under a job is still the
//! job's until the scheduler has taken it away, and the job is what a
//! person has to find. Its health is in its
//! [detail](Frame::gpu_detail), and an NVLink domain's aggregate
//! counts the GPUs that are held and excluded at once.
//!
//! What a health record means for a GPU is not decided here. The
//! records are given to the scheduler's own
//! [`HealthView`], which knows that a node's record applies to its
//! GPUs and a domain's to everything under it, and the frame asks it.
//! With a `health` of `None` — a source that does not know — no cell
//! is Down or FreeAvoid, and the frame says that health is unknown.
//!
//! # Slots
//!
//! A workload is coloured by its *slot*, a small number that is its
//! own for as long as it is on the cluster: [`JobSlots`]. A workload
//! has a slot while it has an allocation that holds GPUs or an Active
//! reservation, so that the cells reserved for a workload have the
//! colour its job will have. A new workload takes the lowest slot that
//! is free; a slot is free again when its workload holds and has
//! reserved nothing. There are [`MAX_SLOTS`] slots: the last,
//! [`OTHER_SLOT`], is shared by every workload that came when the
//! others were taken, and such a workload stays there. Workloads are
//! given their slots in the order of the allocations' IDs and then of
//! the reservations', so the same frames in the same order give the
//! same slots.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use topsched_core::cycle::{DecisionKind, DecisionRecord};
use topsched_core::index::HealthView;
use topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_core::model::gpu::GpuModel;
use topsched_core::model::health::{
    ComponentRef, HealthRecord, HealthState, Placeability, RiskScore,
};
use topsched_core::model::ids::{
    AllocationId, DomainId, GpuId, NicId, NodeId, PlaneId, PriorityClassName, QueueId, RailId,
    ReservationId, Revision, Timestamp, WorkloadId,
};
use topsched_core::model::reasons::{Reason, ReasonCode};
use topsched_core::model::reservation::{Reservation, ReservationState};
use topsched_core::model::topology::TopologyLevel;
use topsched_core::placement::ScoreBreakdown;
use topsched_core::topology::Topology;

use super::layout::Layout;
use crate::{Result, VizError};

/// How many slots there are.
pub const MAX_SLOTS: usize = 64;

/// The slot of every workload that came when the others were taken.
pub const OTHER_SLOT: u8 = 63;

/// The level a [`SummaryRow::fragmentation_bp`] is of: the whole site.
pub const REPORTED_FRAGMENTATION_LEVEL: TopologyLevel = TopologyLevel::Site;

/// The group size a [`SummaryRow::fragmentation_bp`] is for.
pub const REPORTED_FRAGMENTATION_GROUP: u32 = 8;

/// The most events a frame keeps: the latest.
pub const MAX_RECENT_EVENTS: usize = 500;

// ---------------------------------------------------------------------
// Cells
// ---------------------------------------------------------------------

/// What a GPU's cell shows. See
/// [the module documentation](self#what-a-cell-shows).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellState {
    /// Nothing holds it, and nothing is known against it.
    #[default]
    Free,
    /// Nothing holds it; it may be placed on, and is degraded: to be
    /// avoided while there is better.
    FreeAvoid,
    /// Its health excludes it: nothing is placed on it.
    Down,
    /// Free, in a domain that a reservation claims.
    Reserved {
        /// The slot of the workload the reservation is for.
        slot: u8,
    },
    /// Held by an allocation on its way to running: Committed,
    /// FabricReady or Bound.
    Committing {
        /// The slot of the allocation's workload.
        slot: u8,
    },
    /// A rank runs on it.
    Running {
        /// The slot of the workload.
        slot: u8,
        /// The rank.
        rank: u32,
    },
    /// Held as a hot spare.
    Spare {
        /// The slot of the workload.
        slot: u8,
    },
    /// Held by an allocation that is being released.
    Releasing {
        /// The slot of the workload.
        slot: u8,
    },
}

impl CellState {
    /// Whether an allocation holds the GPU.
    #[must_use]
    pub const fn is_held(self) -> bool {
        matches!(
            self,
            Self::Committing { .. }
                | Self::Running { .. }
                | Self::Spare { .. }
                | Self::Releasing { .. }
        )
    }

    /// The slot of the workload the cell is of, if it is of one.
    #[must_use]
    pub const fn slot(self) -> Option<u8> {
        match self {
            Self::Free | Self::FreeAvoid | Self::Down => None,
            Self::Reserved { slot }
            | Self::Committing { slot }
            | Self::Running { slot, .. }
            | Self::Spare { slot }
            | Self::Releasing { slot } => Some(slot),
        }
    }
}

/// How many GPUs are in each state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateCounts {
    /// [`CellState::Free`].
    pub free: u32,
    /// [`CellState::FreeAvoid`].
    pub free_avoid: u32,
    /// [`CellState::Down`].
    pub down: u32,
    /// [`CellState::Reserved`].
    pub reserved: u32,
    /// [`CellState::Committing`].
    pub committing: u32,
    /// [`CellState::Running`].
    pub running: u32,
    /// [`CellState::Spare`].
    pub spare: u32,
    /// [`CellState::Releasing`].
    pub releasing: u32,
}

impl StateCounts {
    /// Counts `state`.
    pub fn add(&mut self, state: CellState) {
        let count = match state {
            CellState::Free => &mut self.free,
            CellState::FreeAvoid => &mut self.free_avoid,
            CellState::Down => &mut self.down,
            CellState::Reserved { .. } => &mut self.reserved,
            CellState::Committing { .. } => &mut self.committing,
            CellState::Running { .. } => &mut self.running,
            CellState::Spare { .. } => &mut self.spare,
            CellState::Releasing { .. } => &mut self.releasing,
        };
        *count += 1;
    }

    /// The GPUs an allocation holds: committing, running, spare and
    /// releasing.
    #[must_use]
    pub const fn occupied(&self) -> u32 {
        self.committing + self.running + self.spare + self.releasing
    }

    /// All of them.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.free + self.free_avoid + self.down + self.reserved + self.occupied()
    }

    /// The share that is held, in eighths, rounded down: 0 of none, 8
    /// when every GPU is held. For shading a cell that stands for
    /// many.
    #[must_use]
    pub const fn fill_eighths(&self) -> u8 {
        match self.total() {
            0 => 0,
            // At most 8: no more are held than there are.
            total => (self.occupied() as u64 * 8 / total as u64) as u8,
        }
    }
}

/// An NVLink domain at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DomainAggregate {
    /// The NVLink domain.
    pub domain: DomainId,
    /// How many of its GPUs are in each state.
    pub counts: StateCounts,
    /// Its [`StateCounts::fill_eighths`].
    pub fill_eighths: u8,
    /// How many of its GPUs are held by an allocation while their
    /// health excludes them: failed under a job, and not yet given up.
    /// Always 0 where health is not known.
    pub held_down: u32,
}

// ---------------------------------------------------------------------
// Slots
// ---------------------------------------------------------------------

/// The slot of every workload on the cluster. See
/// [the module documentation](self#slots).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JobSlots {
    by_workload: BTreeMap<WorkloadId, u8>,
    /// The slots below [`OTHER_SLOT`] that are taken, a bit each.
    taken: u64,
    overflowed: u64,
}

impl JobSlots {
    /// No workload has a slot.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The slot of `workload`, if it has one.
    #[must_use]
    pub fn slot_of(&self, workload: &WorkloadId) -> Option<u8> {
        self.by_workload.get(workload).copied()
    }

    /// The workload that has `slot` to itself. `None` for a slot
    /// nobody has, and for [`OTHER_SLOT`], which is shared.
    #[must_use]
    pub fn workload_of(&self, slot: u8) -> Option<&WorkloadId> {
        if slot >= OTHER_SLOT {
            return None;
        }
        self.by_workload
            .iter()
            .find(|(_, taken)| **taken == slot)
            .map(|(workload, _)| workload)
    }

    /// Every workload with its slot, in the order of the workloads'
    /// IDs.
    pub fn assigned(&self) -> impl Iterator<Item = (&WorkloadId, u8)> + '_ {
        self.by_workload
            .iter()
            .map(|(workload, slot)| (workload, *slot))
    }

    /// How many workloads have a slot.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_workload.len()
    }

    /// Whether no workload has a slot.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_workload.is_empty()
    }

    /// How many workloads share [`OTHER_SLOT`] now.
    #[must_use]
    pub fn in_other(&self) -> usize {
        self.by_workload
            .values()
            .filter(|slot| **slot == OTHER_SLOT)
            .count()
    }

    /// How many workloads were ever given [`OTHER_SLOT`] because no
    /// slot of their own was free.
    #[must_use]
    pub fn overflowed(&self) -> u64 {
        self.overflowed
    }

    /// Brings the slots up to a moment at which the workloads `present`
    /// are on the cluster: the slots of those that are no longer are
    /// freed, and then those that are new are given theirs, in the
    /// order they are listed in, each the lowest that is free.
    pub fn update<'a>(&mut self, present: impl IntoIterator<Item = &'a WorkloadId>) {
        let present: Vec<&WorkloadId> = present.into_iter().collect();
        let still: BTreeSet<&WorkloadId> = present.iter().copied().collect();
        let mut taken = self.taken;
        self.by_workload.retain(|workload, slot| {
            let stays = still.contains(workload);
            if !stays && *slot < OTHER_SLOT {
                taken &= !(1_u64 << *slot);
            }
            stays
        });
        self.taken = taken;
        for workload in present {
            if self.by_workload.contains_key(workload) {
                continue;
            }
            // The lowest slot that is free, below the shared one.
            let lowest = self.taken.trailing_ones() as u8;
            let slot = if lowest < OTHER_SLOT {
                self.taken |= 1_u64 << lowest;
                lowest
            } else {
                self.overflowed += 1;
                OTHER_SLOT
            };
            self.by_workload.insert(workload.clone(), slot);
        }
    }
}

// ---------------------------------------------------------------------
// The input
// ---------------------------------------------------------------------

/// A workload that waits, as the panel of the queue shows it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PendingRow {
    /// The workload.
    pub workload: WorkloadId,
    /// Its queue.
    pub queue: QueueId,
    /// Its priority class.
    pub class: PriorityClassName,
    /// The GPUs it asks for.
    pub gpus: u32,
    /// How long it has waited, in milliseconds.
    pub waited_ms: u64,
    /// The scheduler's first reason for not placing it, if it has
    /// given one.
    pub top_reason: Option<ReasonCode>,
}

/// A queue, as the panel of the queues shows it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QueueRow {
    /// The queue.
    pub queue: QueueId,
    /// How many of its workloads wait.
    pub pending: u32,
    /// How many run.
    pub running: u32,
    /// Its standing: the GPUs it holds over its guarantee, in basis
    /// points. Above 10 000 it borrows.
    pub standing_bp: u32,
}

/// What kind of thing an event is: for colouring and for filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventKind {
    /// A workload was handed in.
    Submission,
    /// The scheduler decided something.
    Decision,
    /// The scheduler told the world outside something.
    Notice,
    /// The world outside told the scheduler something.
    Signal,
    /// A fault was injected, or hardware changed its health.
    Fault,
    /// Anything else worth a line.
    Note,
    /// Something is not as it should be, and whoever watches should
    /// know: a warning of the scheduler's, events a stream missed, a
    /// refresh that failed.
    Warning,
    /// An invariant of the scheduler was found broken.
    Violation,
}

impl EventKind {
    /// Whether the event is one that must not be overlooked: a
    /// warning or a violation.
    #[must_use]
    pub const fn is_alarm(self) -> bool {
        matches!(self, Self::Warning | Self::Violation)
    }
}

/// A line of the event log.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EventRow {
    /// When, in milliseconds on the source's clock.
    pub time_ms: u64,
    /// What kind of thing happened.
    pub kind: EventKind,
    /// The workload it is about, if it is about one.
    pub workload: Option<WorkloadId>,
    /// What happened, in a line.
    pub text: String,
}

/// The cluster in a few numbers, as its source counts them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SummaryRow {
    /// The GPUs of the cluster.
    pub gpus_total: u32,
    /// Those a rank runs on.
    pub gpus_running: u32,
    /// Those held and not yet run on.
    pub gpus_committing: u32,
    /// Those out of service.
    pub gpus_down: u32,
    /// The workloads that wait.
    pub pending: u32,
    /// How fragmented the free capacity is, in basis points, as the
    /// scheduler's own index reports it, if the source has it: for one
    /// job in groups of eight GPUs anywhere on the site
    /// ([`REPORTED_FRAGMENTATION_LEVEL`],
    /// [`REPORTED_FRAGMENTATION_GROUP`]).
    pub fragmentation_bp: Option<u32>,
}

/// Everything a frame is made of, whatever it came from: the boundary
/// every source fills. See the
/// [module documentation](super#the-boundary).
#[derive(Clone, Debug)]
pub struct FrameInput {
    /// The cluster.
    pub topology: Arc<Topology>,
    /// The moment, in milliseconds on the source's clock.
    pub time_ms: u64,
    /// The revision of the scheduler's state the rest is as of.
    pub revision: Revision,
    /// The allocations, by ID. Those that have ended are passed over.
    pub allocations: Arc<BTreeMap<AllocationId, Allocation>>,
    /// The reservations, by ID. Those that are not Active are passed
    /// over.
    pub reservations: Arc<BTreeMap<ReservationId, Reservation>>,
    /// The latest health record of every component that has one, or
    /// `None` if the source does not know the cluster's health. An
    /// empty map is a cluster with nothing known against it.
    pub health: Option<BTreeMap<ComponentRef, HealthRecord>>,
    /// The scheduler's latest decision about each workload it has
    /// decided about, as far as the source has them: where a
    /// workload's score and scope are read from.
    pub decisions: Arc<BTreeMap<WorkloadId, DecisionRecord>>,
    /// The workloads that wait, in the order they are to be shown in.
    pub pending: Vec<PendingRow>,
    /// The queues, in the order they are to be shown in.
    pub queues: Vec<QueueRow>,
    /// The latest events, oldest first: at most
    /// [`MAX_RECENT_EVENTS`] are kept.
    pub recent: Vec<EventRow>,
    /// The cluster in a few numbers.
    pub summary: SummaryRow,
}

impl FrameInput {
    /// An input of `topology` with nothing on it and nothing known:
    /// time and revision zero, no allocation, no reservation, health
    /// unknown, and empty panels.
    #[must_use]
    pub fn new(topology: Arc<Topology>) -> Self {
        let gpus_total = u32::try_from(topology.gpu_count()).unwrap_or(u32::MAX);
        Self {
            topology,
            time_ms: 0,
            revision: Revision::ZERO,
            allocations: Arc::default(),
            reservations: Arc::default(),
            health: None,
            decisions: Arc::default(),
            pending: Vec::new(),
            queues: Vec::new(),
            recent: Vec::new(),
            summary: SummaryRow {
                gpus_total,
                ..SummaryRow::default()
            },
        }
    }

    /// Adds `event` to the latest events, and drops the oldest if
    /// there are more than [`MAX_RECENT_EVENTS`].
    pub fn push_event(&mut self, event: EventRow) {
        self.recent.push(event);
        if self.recent.len() > MAX_RECENT_EVENTS {
            let extra = self.recent.len() - MAX_RECENT_EVENTS;
            self.recent.drain(..extra);
        }
    }
}

// ---------------------------------------------------------------------
// Differences
// ---------------------------------------------------------------------

/// A GPU whose cell changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CellChange {
    /// The GPU.
    pub gpu: GpuId,
    /// What its cell showed.
    pub from: CellState,
    /// What it shows now.
    pub to: CellState,
}

/// What changed in a list of rows.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RowsDiff<T> {
    /// The rows of the list as it is now that are new or other than
    /// they were, each with its place, in the order of the places.
    pub changed: Vec<(usize, T)>,
    /// How many rows there were.
    pub len_before: usize,
    /// How many there are. Rows from here on are gone.
    pub len_after: usize,
}

impl<T> Default for RowsDiff<T> {
    fn default() -> Self {
        Self {
            changed: Vec::new(),
            len_before: 0,
            len_after: 0,
        }
    }
}

impl<T: Clone + PartialEq> RowsDiff<T> {
    fn of(before: &[T], after: &[T]) -> Self {
        Self {
            changed: after
                .iter()
                .enumerate()
                .filter(|(place, row)| before.get(*place) != Some(*row))
                .map(|(place, row)| (place, row.clone()))
                .collect(),
            len_before: before.len(),
            len_after: after.len(),
        }
    }

    /// Makes of `rows`, the list as it was, the list as it is.
    fn apply(&self, rows: &mut Vec<T>) {
        rows.truncate(self.len_after);
        for (place, row) in &self.changed {
            match rows.get_mut(*place) {
                Some(old) => *old = row.clone(),
                // New rows come in the order of their places.
                None => rows.push(row.clone()),
            }
        }
    }
}

impl<T> RowsDiff<T> {
    /// Whether nothing changed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changed.is_empty() && self.len_before == self.len_after
    }

    /// The places of the rows that are new or other than they were.
    pub fn places(&self) -> impl Iterator<Item = usize> + '_ {
        self.changed.iter().map(|(place, _)| *place)
    }
}

/// What changed in the event log: it lost its oldest `dropped` events
/// and gained `appended` at its end.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EventsDiff {
    /// How many of the events there were are gone, from the oldest.
    pub dropped: usize,
    /// The events that are new, at the end, oldest first.
    pub appended: Vec<EventRow>,
}

impl EventsDiff {
    /// The fewest events to drop from the front of `before` for what
    /// is left to be the front of `after`.
    fn of(before: &[EventRow], after: &[EventRow]) -> Self {
        let dropped = (0..=before.len())
            .find(|dropped| {
                let kept = &before[*dropped..];
                kept.len() <= after.len() && kept == &after[..kept.len()]
            })
            .unwrap_or(before.len());
        Self {
            dropped,
            appended: after[before.len() - dropped..].to_vec(),
        }
    }

    /// Makes of `events`, the log as it was, the log as it is.
    fn apply(&self, events: &mut Vec<EventRow>) {
        events.drain(..self.dropped.min(events.len()));
        events.extend(self.appended.iter().cloned());
    }

    /// Whether nothing changed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dropped == 0 && self.appended.is_empty()
    }
}

/// What changed from one frame to the next, with what it changed to:
/// what there is to draw again, and what it takes to make the later
/// frame's view of the earlier — [`Frame::apply`] — which is how a
/// [`History`](super::history::History) keeps the frames between its
/// keyframes.
///
/// A diff is of what is [drawn](Frame#what-is-drawn-and-what-is-behind-it):
/// the scheduler's records behind a frame are not in it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameDiff {
    /// The frames are of clusters of different sizes: nothing of the
    /// one says anything about the other, and everything is to be
    /// drawn again. `cells` and `domains` then list every GPU and
    /// NVLink domain of the later frame, and the diff cannot be
    /// [applied](Frame::apply).
    pub resized: bool,
    /// The GPUs whose cells changed, in the order of their IDs.
    pub cells: Vec<CellChange>,
    /// The NVLink domains whose aggregates changed, as they are now,
    /// in the order of their IDs.
    pub domains: Vec<DomainAggregate>,
    /// What changed among the workloads that wait.
    pub pending: RowsDiff<PendingRow>,
    /// What changed among the queues.
    pub queues: RowsDiff<QueueRow>,
    /// What changed in the event log.
    pub events: EventsDiff,
    /// The summary, if it changed.
    pub summary: Option<SummaryRow>,
    /// The time and the revision, if either changed.
    pub clock: Option<(u64, Revision)>,
    /// The legend and how many workloads share [`OTHER_SLOT`], if
    /// either changed.
    pub legend: Option<(Vec<(u8, WorkloadId)>, usize)>,
    /// Whether the cluster's health is known, if that changed.
    pub health_known: Option<bool>,
}

impl FrameDiff {
    /// Whether nothing changed at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        !self.resized
            && self.cells.is_empty()
            && self.domains.is_empty()
            && self.pending.is_empty()
            && self.queues.is_empty()
            && self.events.is_empty()
            && self.summary.is_none()
            && self.clock.is_none()
            && self.legend.is_none()
            && self.health_known.is_none()
    }

    /// About how many bytes the diff holds: counted from its cells,
    /// aggregates and rows, as [`Frame::size_estimate`] counts a
    /// frame.
    #[must_use]
    pub fn size_estimate(&self) -> usize {
        size_of::<Self>()
            + self.cells.len() * size_of::<CellChange>()
            + self.domains.len() * size_of::<DomainAggregate>()
            + self
                .pending
                .changed
                .iter()
                .map(|(_, row)| size_of::<usize>() + row.size_estimate())
                .sum::<usize>()
            + self
                .queues
                .changed
                .iter()
                .map(|(_, row)| size_of::<usize>() + row.size_estimate())
                .sum::<usize>()
            + self
                .events
                .appended
                .iter()
                .map(EventRow::size_estimate)
                .sum::<usize>()
            + self
                .legend
                .as_ref()
                .map_or(0, |(legend, _)| legend_size(legend))
    }
}

/// About how many bytes a legend holds.
fn legend_size(legend: &[(u8, WorkloadId)]) -> usize {
    legend
        .iter()
        .map(|(_, workload)| size_of::<(u8, WorkloadId)>() + workload.as_str().len())
        .sum()
}

impl PendingRow {
    /// About how many bytes the row holds: itself and its names.
    #[must_use]
    pub fn size_estimate(&self) -> usize {
        size_of::<Self>()
            + self.workload.as_str().len()
            + self.queue.as_str().len()
            + self.class.as_str().len()
    }
}

impl QueueRow {
    /// About how many bytes the row holds: itself and its name.
    #[must_use]
    pub fn size_estimate(&self) -> usize {
        size_of::<Self>() + self.queue.as_str().len()
    }
}

impl EventRow {
    /// About how many bytes the row holds: itself, its text and the
    /// name of its workload.
    #[must_use]
    pub fn size_estimate(&self) -> usize {
        size_of::<Self>()
            + self.text.len()
            + self
                .workload
                .as_ref()
                .map_or(0, |workload| workload.as_str().len())
    }
}

// ---------------------------------------------------------------------
// Details
// ---------------------------------------------------------------------

/// The health of a GPU, as the scheduler takes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuHealth {
    /// The state its own record says; Healthy if it has none.
    pub state: HealthState,
    /// Whether work may be placed on it: its own state and what it
    /// inherits from its node and the domains it is in.
    pub placeability: Placeability,
    /// Its risk: the largest of its own and what it inherits.
    pub risk: RiskScore,
    /// Why, by its own record.
    pub reasons: Vec<String>,
}

/// Everything about one GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDetail {
    /// The GPU.
    pub gpu: GpuId,
    /// What it is.
    pub model: GpuModel,
    /// The node it is in.
    pub node: NodeId,
    /// Its NVLink domain.
    pub nvlink_domain: DomainId,
    /// What its cell shows.
    pub state: CellState,
    /// The workload that holds it.
    pub workload: Option<WorkloadId>,
    /// The allocation that holds it.
    pub allocation: Option<AllocationId>,
    /// The state of that allocation.
    pub allocation_state: Option<AllocationState>,
    /// The rank that runs on it; `None` for a spare.
    pub rank: Option<u32>,
    /// The role set of the rank.
    pub role: Option<String>,
    /// The NIC the rank sends through, as the scheduler assigned it.
    pub nic: Option<NicId>,
    /// The rail of that NIC.
    pub rail: Option<RailId>,
    /// The plane of that NIC.
    pub plane: Option<PlaneId>,
    /// Its health; `None` where health is not known.
    pub health: Option<GpuHealth>,
}

/// A workload in a domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkloadPresence {
    /// The workload.
    pub workload: WorkloadId,
    /// Its slot.
    pub slot: u8,
    /// How many of the domain's GPUs it holds.
    pub gpus: u32,
}

/// A reservation that touches a domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReservationInfo {
    /// The reservation.
    pub reservation: ReservationId,
    /// The workload it is for.
    pub workload: WorkloadId,
    /// The domain it claims GPUs in: the domain asked about, one
    /// around it or one inside it.
    pub claim: DomainId,
    /// How many GPUs it claims there.
    pub gpus: u32,
    /// When the workload is expected to start.
    pub expected_start: Timestamp,
}

/// Everything about one domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainDetail {
    /// The domain.
    pub domain: DomainId,
    /// Its name.
    pub name: String,
    /// Its level.
    pub level: TopologyLevel,
    /// How many of its GPUs are in each state.
    pub counts: StateCounts,
    /// Its GPUs that nothing holds and that are not down, by model: as
    /// the scheduler counts what is free.
    pub free_by_model: BTreeMap<GpuModel, u32>,
    /// The workloads that hold GPUs in it, in the order of their IDs.
    pub workloads: Vec<WorkloadPresence>,
    /// The Active reservations that claim GPUs in it, around it or
    /// inside it, in the order of their IDs.
    pub reservations: Vec<ReservationInfo>,
}

/// Everything about one workload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkloadDetail {
    /// The workload.
    pub workload: WorkloadId,
    /// Its slot, if it is on the cluster.
    pub slot: Option<u8>,
    /// The allocation it holds GPUs by.
    pub allocation: Option<AllocationId>,
    /// The state of that allocation.
    pub allocation_state: Option<AllocationState>,
    /// The GPUs its ranks are on, in the order of the ranks.
    pub gpus: Vec<GpuId>,
    /// Its hot spares.
    pub spares: Vec<GpuId>,
    /// The NVLink domains it holds GPUs in, in the order of their IDs.
    pub nvlink_domains: Vec<DomainId>,
    /// The kind of the scheduler's latest decision about it, if the
    /// frame has one.
    pub decision: Option<DecisionKind>,
    /// The domain the scheduler placed it in, by that decision.
    pub scope: Option<DomainId>,
    /// How the scheduler scored the placement, by that decision.
    pub score: Option<ScoreBreakdown>,
    /// The scheduler's first reasons, by that decision: why the
    /// workload waits, if it does.
    pub top_reasons: Vec<Reason>,
    /// Its row among the waiting, if it waits.
    pub pending: Option<PendingRow>,
}

/// Everything about one NIC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NicDetail {
    /// The NIC.
    pub nic: NicId,
    /// The node it is in.
    pub node: NodeId,
    /// Its rail.
    pub rail: RailId,
    /// Its plane.
    pub plane: PlaneId,
    /// The PCIe switch it is on.
    pub pcie_switch: DomainId,
    /// The ranks that send through it, as the scheduler assigned
    /// them: the workload, the rank and its GPU, in the order of the
    /// workloads' IDs and then of the ranks. Empty in a frame with
    /// nothing behind it.
    pub ranks: Vec<(WorkloadId, u32, GpuId)>,
}

// ---------------------------------------------------------------------
// The frame
// ---------------------------------------------------------------------

/// What is known of the cluster's health.
#[derive(Clone, Debug)]
enum Health {
    /// The source does not say.
    Unknown,
    /// Nothing is known against any component.
    Clear,
    /// What the scheduler's view makes of the records.
    View(Arc<HealthView>),
}

/// The cluster at one moment, as it is drawn. See the
/// [module documentation](self).
///
/// # What is drawn and what is behind it
///
/// A frame is two things. What is **drawn** is in its public fields:
/// the time, the cells, the aggregates, the legend, the rows, the
/// summary. That is what a frame is [written out](Serialize) as, what
/// a [`FrameDiff`] is of, what [`same_view`](Self::same_view)
/// compares, and what a [`History`](super::history::History) keeps.
///
/// **Behind** it are the scheduler's records of the moment — the
/// allocations, the reservations, the health records, the latest
/// decisions — which a frame that was [built](Self::build) shares
/// with its source, and which the inspection helpers
/// ([`gpu_detail`](Self::gpu_detail),
/// [`domain_detail`](Self::domain_detail),
/// [`workload_detail`](Self::workload_detail)) read. A frame without
/// them is [detached](Self::is_detached): its helpers answer from the
/// cells and the legend alone — a GPU's state and model, a domain's
/// counts and free GPUs, a workload's slot — and have no allocation,
/// rank, NIC, health, reservation or decision to tell of.
#[derive(Clone, Debug)]
pub struct Frame {
    /// The moment, in milliseconds on the source's clock.
    pub time_ms: u64,
    /// The revision of the scheduler's state it is as of.
    pub revision: Revision,
    /// What every GPU's cell shows, by the GPU's ID.
    pub cells: Vec<CellState>,
    /// Every NVLink domain, in the order of their IDs.
    pub domains: Vec<DomainAggregate>,
    /// Whether the cluster's health is known. If not, no cell is Down
    /// or FreeAvoid, whatever the hardware is like.
    pub health_known: bool,
    /// The workloads that have a slot of their own, each with it, in
    /// the order of the slots: what the colours stand for.
    pub legend: Vec<(u8, WorkloadId)>,
    /// How many workloads share [`OTHER_SLOT`].
    pub in_other: usize,
    /// The workloads that wait.
    pub pending: Vec<PendingRow>,
    /// The queues.
    pub queues: Vec<QueueRow>,
    /// The latest events, oldest first.
    pub recent: Vec<EventRow>,
    /// The cluster in a few numbers, as the source counted them.
    pub summary: SummaryRow,

    topology: Arc<Topology>,
    allocations: Arc<BTreeMap<AllocationId, Allocation>>,
    reservations: Arc<BTreeMap<ReservationId, Reservation>>,
    decisions: Arc<BTreeMap<WorkloadId, DecisionRecord>>,
    slots: BTreeMap<WorkloadId, u8>,
    health: Health,
    /// Whether what is behind the frame has been dropped.
    detached: bool,
}

/// A frame is written out as what it shows: the time, the revision,
/// the cells, the aggregates, the legend, the rows and the summary.
impl Serialize for Frame {
    fn serialize<S: serde::Serializer>(&self, to: S) -> core::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct View<'a> {
            time_ms: u64,
            revision: Revision,
            cells: &'a [CellState],
            domains: &'a [DomainAggregate],
            health_known: bool,
            legend: &'a [(u8, WorkloadId)],
            in_other: usize,
            pending: &'a [PendingRow],
            queues: &'a [QueueRow],
            recent: &'a [EventRow],
            summary: SummaryRow,
        }
        View {
            time_ms: self.time_ms,
            revision: self.revision,
            cells: &self.cells,
            domains: &self.domains,
            health_known: self.health_known,
            legend: &self.legend,
            in_other: self.in_other,
            pending: &self.pending,
            queues: &self.queues,
            recent: &self.recent,
            summary: self.summary,
        }
        .serialize(to)
    }
}

/// The cell of a GPU that `allocation`, in `state`, holds: as a rank,
/// or as a spare.
fn held(state: AllocationState, slot: u8, rank: Option<u32>) -> Option<CellState> {
    Some(match (state, rank) {
        (AllocationState::Released | AllocationState::RolledBack, _) => return None,
        (AllocationState::Releasing, _) => CellState::Releasing { slot },
        (_, None) => CellState::Spare { slot },
        (AllocationState::Running, Some(rank)) => CellState::Running { slot, rank },
        (
            AllocationState::Committed | AllocationState::FabricReady | AllocationState::Bound,
            Some(_),
        ) => CellState::Committing { slot },
    })
}

impl Frame {
    /// The frame of `input`, on the cluster `layout` is of, with the
    /// workloads' slots kept in `slots` from the frame before. See
    /// [the module documentation](self#what-a-cell-shows).
    ///
    /// The cluster is the layout's: `input.topology` is expected to be
    /// the topology the layout was made of. What `input` names that
    /// the cluster does not have — a GPU, a domain, a component — is
    /// passed over.
    #[must_use]
    pub fn build(layout: &Layout, input: &FrameInput, slots: &mut JobSlots) -> Self {
        let topology = layout.topology();
        let gpus = topology.gpu_count();
        let mut cells = vec![CellState::Free; gpus];

        // The health, by the scheduler's own view of the records.
        let health = match &input.health {
            None => Health::Unknown,
            Some(records) if records.is_empty() => Health::Clear,
            Some(records) => {
                let mut view = layout.clear_health().clone();
                for record in records.values() {
                    // A record of a component the cluster does not
                    // have changes nothing.
                    let _ = view.try_apply(topology, record.clone());
                }
                Health::View(Arc::new(view))
            }
        };
        if let Health::View(view) = &health {
            for (index, cell) in cells.iter_mut().enumerate() {
                *cell = match view.gpu(GpuId::new(index as u32)).0 {
                    Placeability::Placeable => CellState::Free,
                    Placeability::Avoid => CellState::FreeAvoid,
                    Placeability::Excluded => CellState::Down,
                };
            }
        }

        // The slots: of the workloads that hold GPUs, then of those
        // that have reserved.
        let live = |allocation: &&Allocation| !allocation.state().is_terminal();
        let active = |reservation: &&Reservation| reservation.state() == ReservationState::Active;
        slots.update(
            input
                .allocations
                .values()
                .filter(live)
                .map(Allocation::workload)
                .chain(
                    input
                        .reservations
                        .values()
                        .filter(active)
                        .map(Reservation::workload),
                ),
        );

        // What is held.
        let mut held_down = vec![0_u32; layout.nvlink_domains().len()];
        let mut hold = |gpu: GpuId, state: CellState| {
            let index = gpu.get() as usize;
            if let Some(cell) = cells.get_mut(index) {
                if *cell == CellState::Down {
                    held_down[layout.nvlink_index_of_gpu(index)] += 1;
                }
                *cell = state;
            }
        };
        for allocation in input.allocations.values().filter(live) {
            let slot = slots.slot_of(allocation.workload()).unwrap_or(OTHER_SLOT);
            let state = allocation.state();
            for rank in allocation.ranks() {
                if let Some(cell) = held(state, slot, Some(rank.rank)) {
                    hold(rank.gpu, cell);
                }
            }
            for spare in allocation.spares() {
                if let Some(cell) = held(state, slot, None) {
                    hold(*spare, cell);
                }
            }
        }

        // What is reserved: the free cells of every claimed domain,
        // for the first reservation that claims them.
        for reservation in input.reservations.values().filter(active) {
            let slot = slots.slot_of(reservation.workload()).unwrap_or(OTHER_SLOT);
            for claim in reservation.claims() {
                if topology.domain(claim.domain()).is_none() {
                    continue;
                }
                for gpu in topology.gpus_in(claim.domain()) {
                    let cell = &mut cells[gpu.get() as usize];
                    if matches!(cell, CellState::Free | CellState::FreeAvoid) {
                        *cell = CellState::Reserved { slot };
                    }
                }
            }
        }

        // The NVLink domains.
        let mut counts = vec![StateCounts::default(); layout.nvlink_domains().len()];
        for (index, cell) in cells.iter().enumerate() {
            counts[layout.nvlink_index_of_gpu(index)].add(*cell);
        }
        let domains = layout
            .nvlink_domains()
            .iter()
            .zip(counts)
            .zip(held_down)
            .map(|((domain, counts), held_down)| DomainAggregate {
                domain: *domain,
                counts,
                fill_eighths: counts.fill_eighths(),
                held_down,
            })
            .collect();

        let mut legend: Vec<(u8, WorkloadId)> = slots
            .assigned()
            .filter(|(_, slot)| *slot < OTHER_SLOT)
            .map(|(workload, slot)| (slot, workload.clone()))
            .collect();
        legend.sort_unstable();
        let skip = input.recent.len().saturating_sub(MAX_RECENT_EVENTS);
        Self {
            time_ms: input.time_ms,
            revision: input.revision,
            cells,
            domains,
            health_known: !matches!(health, Health::Unknown),
            legend,
            in_other: slots.in_other(),
            pending: input.pending.clone(),
            queues: input.queues.clone(),
            recent: input.recent[skip..].to_vec(),
            summary: input.summary,
            topology: topology.clone(),
            allocations: input.allocations.clone(),
            reservations: input.reservations.clone(),
            decisions: input.decisions.clone(),
            slots: slots
                .assigned()
                .map(|(w, slot)| (w.clone(), slot))
                .collect(),
            health,
            detached: false,
        }
    }

    /// The cluster the frame is of.
    #[must_use]
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topology
    }

    /// How many GPUs of the whole cluster are in each state.
    #[must_use]
    pub fn counts(&self) -> StateCounts {
        let mut all = StateCounts::default();
        for cell in &self.cells {
            all.add(*cell);
        }
        all
    }

    /// The aggregate of the NVLink domain `domain`, if it is one.
    #[must_use]
    pub fn domain(&self, domain: DomainId) -> Option<&DomainAggregate> {
        self.domains
            .binary_search_by_key(&domain, |aggregate| aggregate.domain)
            .ok()
            .map(|index| &self.domains[index])
    }

    /// The slot of `workload` in this frame, if it is on the cluster.
    #[must_use]
    pub fn slot_of(&self, workload: &WorkloadId) -> Option<u8> {
        self.slots.get(workload).copied()
    }

    /// What changed since `prev`, the frame before this one, and what
    /// it changed to: `prev` with the diff [applied](Self::apply)
    /// shows what this frame shows.
    #[must_use]
    pub fn diff(&self, prev: &Self) -> FrameDiff {
        let resized =
            self.cells.len() != prev.cells.len() || self.domains.len() != prev.domains.len();
        let cells = self
            .cells
            .iter()
            .enumerate()
            .filter_map(|(index, to)| {
                let from = prev.cells.get(index).copied();
                (resized || from != Some(*to)).then(|| CellChange {
                    gpu: GpuId::new(index as u32),
                    from: from.unwrap_or_default(),
                    to: *to,
                })
            })
            .collect();
        let domains = self
            .domains
            .iter()
            .enumerate()
            .filter(|(index, aggregate)| resized || prev.domains.get(*index) != Some(*aggregate))
            .map(|(_, aggregate)| *aggregate)
            .collect();
        let clock = (self.time_ms, self.revision);
        FrameDiff {
            resized,
            cells,
            domains,
            pending: RowsDiff::of(&prev.pending, &self.pending),
            queues: RowsDiff::of(&prev.queues, &self.queues),
            events: EventsDiff::of(&prev.recent, &self.recent),
            summary: (self.summary != prev.summary).then_some(self.summary),
            clock: (clock != (prev.time_ms, prev.revision)).then_some(clock),
            legend: (self.legend != prev.legend || self.in_other != prev.in_other)
                .then(|| (self.legend.clone(), self.in_other)),
            health_known: (self.health_known != prev.health_known).then_some(self.health_known),
        }
    }

    /// Makes this frame show what the next one shows: `diff` is what
    /// the next frame [differs](Self::diff) from this one by. Returns
    /// whether it did: a diff between clusters of different sizes
    /// cannot be applied, and nothing is changed.
    ///
    /// Only what is drawn is in a diff. The frame is
    /// [detached](Self::is_detached) afterwards: the scheduler's
    /// records it had are of the moment before, and are dropped.
    #[must_use]
    pub fn apply(&mut self, diff: &FrameDiff) -> bool {
        if diff.resized {
            return false;
        }
        for change in &diff.cells {
            if let Some(cell) = self.cells.get_mut(change.gpu.get() as usize) {
                *cell = change.to;
            }
        }
        for aggregate in &diff.domains {
            let found = self
                .domains
                .binary_search_by_key(&aggregate.domain, |old| old.domain);
            if let Ok(index) = found {
                self.domains[index] = *aggregate;
            }
        }
        diff.pending.apply(&mut self.pending);
        diff.queues.apply(&mut self.queues);
        diff.events.apply(&mut self.recent);
        if let Some(summary) = diff.summary {
            self.summary = summary;
        }
        if let Some((time_ms, revision)) = diff.clock {
            (self.time_ms, self.revision) = (time_ms, revision);
        }
        if let Some((legend, in_other)) = &diff.legend {
            (self.legend, self.in_other) = (legend.clone(), *in_other);
        }
        if let Some(known) = diff.health_known {
            self.health_known = known;
        }
        self.detach();
        true
    }

    /// Drops the scheduler's records behind the frame, and leaves
    /// what is drawn.
    pub(crate) fn detach(&mut self) {
        if self.detached {
            return;
        }
        self.detached = true;
        self.allocations = Arc::default();
        self.reservations = Arc::default();
        self.decisions = Arc::default();
        self.health = Health::Unknown;
        self.slots = self
            .legend
            .iter()
            .map(|(slot, workload)| (workload.clone(), *slot))
            .collect();
    }

    /// A frame of what is drawn alone, with nothing behind it: what a
    /// [`History`](super::history::History) makes of what it kept.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn detached(
        topology: Arc<Topology>,
        time_ms: u64,
        revision: Revision,
        cells: Vec<CellState>,
        domains: Vec<DomainAggregate>,
        health_known: bool,
        legend: Vec<(u8, WorkloadId)>,
        in_other: usize,
        pending: Vec<PendingRow>,
        queues: Vec<QueueRow>,
        recent: Vec<EventRow>,
        summary: SummaryRow,
    ) -> Self {
        let slots = legend
            .iter()
            .map(|(slot, workload)| (workload.clone(), *slot))
            .collect();
        Self {
            time_ms,
            revision,
            cells,
            domains,
            health_known,
            legend,
            in_other,
            pending,
            queues,
            recent,
            summary,
            topology,
            allocations: Arc::default(),
            reservations: Arc::default(),
            decisions: Arc::default(),
            slots,
            health: Health::Unknown,
            detached: true,
        }
    }

    /// Whether the frame is what is drawn alone, without the
    /// scheduler's records behind it: one that a diff was
    /// [applied](Self::apply) to, or that comes from a
    /// [`History`](super::history::History). See
    /// [what is drawn and what is behind it](Self#what-is-drawn-and-what-is-behind-it).
    #[must_use]
    pub fn is_detached(&self) -> bool {
        self.detached
    }

    /// Whether this frame and `other` show the same: every cell, every
    /// aggregate, the legend, every row, the summary, the time and the
    /// revision. What is behind the two is not compared.
    #[must_use]
    pub fn same_view(&self, other: &Self) -> bool {
        (self.time_ms, self.revision) == (other.time_ms, other.revision)
            && self.cells == other.cells
            && self.domains == other.domains
            && self.health_known == other.health_known
            && self.legend == other.legend
            && self.in_other == other.in_other
            && self.pending == other.pending
            && self.queues == other.queues
            && self.recent == other.recent
            && self.summary == other.summary
    }

    /// About how many bytes what the frame shows takes: its cells and
    /// aggregates by their number, its rows by their number and the
    /// length of their texts. Counted by the frame itself, and no
    /// allocator is asked; what is behind the frame, which it shares
    /// with its source, is not counted.
    #[must_use]
    pub fn size_estimate(&self) -> usize {
        size_of::<Self>()
            + self.cells.len() * size_of::<CellState>()
            + self.domains.len() * size_of::<DomainAggregate>()
            + legend_size(&self.legend)
            + self
                .pending
                .iter()
                .map(PendingRow::size_estimate)
                .sum::<usize>()
            + self
                .queues
                .iter()
                .map(QueueRow::size_estimate)
                .sum::<usize>()
            + self
                .recent
                .iter()
                .map(EventRow::size_estimate)
                .sum::<usize>()
    }

    /// The live allocation that holds `gpu`, with the rank that runs
    /// on it: `None` for the rank of a spare.
    fn holder(&self, gpu: GpuId) -> Option<(&Allocation, Option<usize>)> {
        self.allocations
            .values()
            .filter(|allocation| !allocation.state().is_terminal())
            .find_map(|allocation| {
                let rank = allocation.ranks().iter().position(|rank| rank.gpu == gpu);
                (rank.is_some() || allocation.spares().contains(&gpu)).then_some((allocation, rank))
            })
    }

    /// Everything about `gpu`: who holds it and how, the NIC its rank
    /// sends through, and its health.
    ///
    /// # Errors
    ///
    /// [`VizError::UnknownEntity`] if the cluster has no such GPU.
    pub fn gpu_detail(&self, gpu: GpuId) -> Result<GpuDetail> {
        let unknown = || VizError::UnknownEntity(format!("gpu/{gpu}"));
        let found = self.topology.gpu(gpu).ok_or_else(unknown)?;
        let state = *self.cells.get(gpu.get() as usize).ok_or_else(unknown)?;
        let holder = self.holder(gpu);
        let rank = holder.and_then(|(allocation, rank)| Some(&allocation.ranks()[rank?]));
        let nic = rank.and_then(|rank| rank.nic);
        let wired = nic.and_then(|nic| self.topology.nic(nic));
        let health = match &self.health {
            Health::Unknown => None,
            Health::Clear => Some(GpuHealth {
                state: HealthState::Healthy,
                placeability: Placeability::Placeable,
                risk: RiskScore::MIN,
                reasons: Vec::new(),
            }),
            Health::View(view) => {
                let own = view.record(ComponentRef::Gpu(gpu));
                let (placeability, risk) = view.gpu(gpu);
                Some(GpuHealth {
                    state: own.map_or(HealthState::Healthy, HealthRecord::state),
                    placeability,
                    risk,
                    reasons: own.map_or_else(Vec::new, |record| record.reasons().to_vec()),
                })
            }
        };
        Ok(GpuDetail {
            gpu,
            model: found.spec.model().clone(),
            node: found.node,
            nvlink_domain: found.nvlink_domain,
            state,
            workload: holder.map(|(allocation, _)| allocation.workload().clone()),
            allocation: holder.map(|(allocation, _)| allocation.id().clone()),
            allocation_state: holder.map(|(allocation, _)| allocation.state()),
            rank: rank.map(|rank| rank.rank),
            role: rank.map(|rank| rank.role.clone()),
            nic,
            rail: wired.map(|nic| nic.rail()),
            plane: wired.map(|nic| nic.plane()),
            health,
        })
    }

    /// Everything about `domain`, of any level: its GPUs by state,
    /// what is free in it by model, the workloads in it and the
    /// reservations that touch it.
    ///
    /// # Errors
    ///
    /// [`VizError::UnknownEntity`] if the cluster has no such domain.
    pub fn domain_detail(&self, domain: DomainId) -> Result<DomainDetail> {
        let found = self
            .topology
            .domain(domain)
            .ok_or_else(|| VizError::UnknownEntity(format!("domain/{domain}")))?;
        let inside = self.topology.gpus_in(domain);
        let mut counts = StateCounts::default();
        let mut free_by_model: BTreeMap<GpuModel, u32> = BTreeMap::new();
        for gpu in inside {
            let Some(cell) = self.cells.get(gpu.get() as usize) else {
                continue;
            };
            counts.add(*cell);
            if !cell.is_held() && *cell != CellState::Down {
                if let Some(gpu) = self.topology.gpu(*gpu) {
                    *free_by_model.entry(gpu.spec.model().clone()).or_default() += 1;
                }
            }
        }
        let mut present: BTreeMap<&WorkloadId, u32> = BTreeMap::new();
        for allocation in self.allocations.values() {
            if allocation.state().is_terminal() {
                continue;
            }
            let here = allocation
                .gpus()
                .iter()
                .filter(|gpu| inside.binary_search(gpu).is_ok())
                .count() as u32;
            if here > 0 {
                *present.entry(allocation.workload()).or_default() += here;
            }
        }
        let workloads = present
            .into_iter()
            .map(|(workload, gpus)| WorkloadPresence {
                workload: workload.clone(),
                slot: self.slot_of(workload).unwrap_or(OTHER_SLOT),
                gpus,
            })
            .collect();
        // A claim touches the domain if it is on it, around it or
        // inside it: if either is the other's ancestor.
        let touches = |claim: DomainId| {
            let level_of = |id: DomainId| self.topology.domain(id).map(|found| found.level());
            let under = |inner: DomainId, outer: DomainId| {
                level_of(outer)
                    .is_some_and(|level| self.topology.ancestor(inner, level) == Some(outer))
            };
            self.topology.domain(claim).is_some() && (under(claim, domain) || under(domain, claim))
        };
        let reservations = self
            .reservations
            .values()
            .filter(|reservation| reservation.state() == ReservationState::Active)
            .flat_map(|reservation| {
                reservation
                    .claims()
                    .iter()
                    .filter(|claim| touches(claim.domain()))
                    .map(move |claim| ReservationInfo {
                        reservation: reservation.id().clone(),
                        workload: reservation.workload().clone(),
                        claim: claim.domain(),
                        gpus: claim.gpus(),
                        expected_start: reservation.expected_start(),
                    })
            })
            .collect();
        Ok(DomainDetail {
            domain,
            name: found.name().to_owned(),
            level: found.level(),
            counts,
            free_by_model,
            workloads,
            reservations,
        })
    }

    /// Everything about `workload`: the GPUs it holds, the NVLink
    /// domains it is in, and the scope and the score of its placement
    /// from the scheduler's latest decision about it, where the frame
    /// has one.
    ///
    /// Of several allocations that hold GPUs for it, the one that is
    /// not being released is told of; of several such, the last in
    /// the order of their IDs.
    ///
    /// # Errors
    ///
    /// [`VizError::UnknownEntity`] if the frame knows nothing of the
    /// workload: it holds nothing, has reserved nothing, does not
    /// wait, and no decision about it is at hand.
    pub fn workload_detail(&self, workload: &WorkloadId) -> Result<WorkloadDetail> {
        let allocation = self
            .allocations
            .values()
            .filter(|allocation| {
                allocation.workload() == workload && !allocation.state().is_terminal()
            })
            .max_by_key(|allocation| allocation.state() != AllocationState::Releasing);
        let decision = self.decisions.get(workload);
        let pending = self.pending.iter().find(|row| &row.workload == workload);
        let slot = self.slot_of(workload);
        if allocation.is_none() && decision.is_none() && pending.is_none() && slot.is_none() {
            return Err(VizError::UnknownEntity(format!("workload/{workload}")));
        }
        let gpus = allocation.map_or_else(Vec::new, Allocation::rank_gpus);
        let spares = allocation.map_or_else(Vec::new, |found| found.spares().to_vec());
        let nvlink_domains: BTreeSet<DomainId> = gpus
            .iter()
            .chain(&spares)
            .filter_map(|gpu| Some(self.topology.gpu(*gpu)?.nvlink_domain))
            .collect();
        Ok(WorkloadDetail {
            workload: workload.clone(),
            slot,
            allocation: allocation.map(|found| found.id().clone()),
            allocation_state: allocation.map(Allocation::state),
            gpus,
            spares,
            nvlink_domains: nvlink_domains.into_iter().collect(),
            decision: decision.map(|record| record.kind),
            scope: decision.and_then(|record| record.scope),
            score: decision.and_then(|record| record.score.clone()),
            top_reasons: decision.map_or_else(Vec::new, |record| record.top_reasons.clone()),
            pending: pending.cloned(),
        })
    }

    /// Everything about `nic`: where it is, and the ranks that send
    /// through it.
    ///
    /// # Errors
    ///
    /// [`VizError::UnknownEntity`] if the cluster has no such NIC.
    pub fn nic_detail(&self, nic: NicId) -> Result<NicDetail> {
        let found = self
            .topology
            .nic(nic)
            .ok_or_else(|| VizError::UnknownEntity(format!("nic/{nic}")))?;
        let mut ranks: Vec<(WorkloadId, u32, GpuId)> = self
            .allocations
            .values()
            .filter(|allocation| !allocation.state().is_terminal())
            .flat_map(|allocation| {
                allocation
                    .ranks()
                    .iter()
                    .filter(|rank| rank.nic == Some(nic))
                    .map(|rank| (allocation.workload().clone(), rank.rank, rank.gpu))
            })
            .collect();
        ranks.sort();
        Ok(NicDetail {
            nic,
            node: found.node(),
            rail: found.rail(),
            plane: found.plane(),
            pcie_switch: found.pcie_switch(),
            ranks,
        })
    }

    /// The allocation `workload` holds GPUs by, as
    /// [`workload_detail`](Self::workload_detail) picks it: the one
    /// that is not being released, if it has several. `None` if it
    /// holds nothing, and in a frame with nothing behind it.
    #[must_use]
    pub fn allocation_of(&self, workload: &WorkloadId) -> Option<&Allocation> {
        self.allocations
            .values()
            .filter(|allocation| {
                allocation.workload() == workload && !allocation.state().is_terminal()
            })
            .max_by_key(|allocation| allocation.state() != AllocationState::Releasing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(name: &str) -> WorkloadId {
        name.parse().unwrap()
    }

    #[test]
    fn a_new_workload_takes_the_lowest_free_slot() {
        let mut slots = JobSlots::new();
        let (a, b, c, d) = (id("a"), id("b"), id("c"), id("d"));
        slots.update([&c, &a, &b]);
        // In the order they are listed in, not of their names.
        assert_eq!(
            (slots.slot_of(&c), slots.slot_of(&a), slots.slot_of(&b)),
            (Some(0), Some(1), Some(2))
        );
        assert_eq!(slots.workload_of(1), Some(&a));
        // `a` goes and `d` comes: `d` has the slot `a` had; the others
        // keep theirs.
        slots.update([&b, &c, &d]);
        assert_eq!(slots.slot_of(&a), None);
        assert_eq!(
            (slots.slot_of(&c), slots.slot_of(&d), slots.slot_of(&b)),
            (Some(0), Some(1), Some(2))
        );
        // Listed twice, a workload has one slot.
        slots.update([&b, &b, &d]);
        assert_eq!(slots.len(), 2);
        assert_eq!(slots.workload_of(0), None);
        // Nobody: every slot is free.
        slots.update([]);
        assert!(slots.is_empty());
        slots.update([&a]);
        assert_eq!(slots.slot_of(&a), Some(0));
    }

    #[test]
    fn workloads_beyond_the_slots_share_the_last() {
        let all: Vec<WorkloadId> = (0..70).map(|n| id(&format!("w{n:02}"))).collect();
        let mut slots = JobSlots::new();
        slots.update(&all);
        for (place, workload) in all.iter().enumerate() {
            let expected = (place as u8).min(OTHER_SLOT);
            assert_eq!(slots.slot_of(workload), Some(expected), "{workload}");
        }
        assert_eq!(
            (slots.len(), slots.in_other(), slots.overflowed()),
            (70, 7, 7)
        );
        assert_eq!(slots.workload_of(OTHER_SLOT), None);
        assert_eq!(MAX_SLOTS, usize::from(OTHER_SLOT) + 1);
        // A slot comes free: who is in the shared one stays there, and
        // who comes new takes the free one.
        let newcomer = id("x");
        let mut next: Vec<&WorkloadId> = all.iter().filter(|w| w.as_str() != "w05").collect();
        next.push(&newcomer);
        slots.update(next);
        assert_eq!(slots.slot_of(&all[69]), Some(OTHER_SLOT));
        assert_eq!(slots.slot_of(&newcomer), Some(5));
        assert_eq!((slots.in_other(), slots.overflowed()), (7, 7));
    }

    #[test]
    fn fill_is_in_eighths_rounded_down() {
        let of = |occupied: u32, total: u32| {
            StateCounts {
                running: occupied,
                free: total - occupied,
                ..StateCounts::default()
            }
            .fill_eighths()
        };
        assert_eq!(of(0, 0), 0);
        assert_eq!((of(0, 8), of(1, 8), of(7, 8), of(8, 8)), (0, 1, 7, 8));
        assert_eq!((of(8, 72), of(9, 72), of(71, 72), of(72, 72)), (0, 1, 7, 8));
        assert_eq!(of(u32::MAX / 2, u32::MAX / 2), 8);
    }

    fn event(time_ms: u64) -> EventRow {
        EventRow {
            time_ms,
            kind: EventKind::Note,
            workload: None,
            text: format!("event {time_ms}"),
        }
    }

    #[test]
    fn the_event_log_differs_by_what_it_lost_and_gained() {
        let log = |range: std::ops::Range<u64>| range.map(event).collect::<Vec<_>>();
        let diff = |before: &[EventRow], after: &[EventRow]| {
            let found = EventsDiff::of(before, after);
            // What is left of the old, and then the new, is the log.
            let mut rebuilt = before.to_vec();
            found.apply(&mut rebuilt);
            assert_eq!(rebuilt, after);
            assert_eq!(found.is_empty(), before == after);
            (found.dropped, found.appended.len())
        };
        assert_eq!(diff(&log(0..5), &log(0..5)), (0, 0));
        assert_eq!(diff(&log(0..5), &log(0..8)), (0, 3));
        assert_eq!(diff(&log(0..5), &log(2..8)), (2, 3));
        assert_eq!(diff(&log(0..5), &log(9..12)), (5, 3));
        assert_eq!(diff(&log(0..5), &[]), (5, 0));
        assert_eq!(diff(&[], &log(0..2)), (0, 2));
        assert_eq!(diff(&log(0..5), &log(0..3)), (5, 3));
    }

    #[test]
    fn rows_differ_by_place() {
        let diff = |before: &[u32], after: &[u32]| {
            let found = RowsDiff::of(before, after);
            // The old rows with the diff applied are the new.
            let mut rebuilt = before.to_vec();
            found.apply(&mut rebuilt);
            assert_eq!(rebuilt, after);
            assert_eq!(found.is_empty(), before == after);
            assert_eq!(
                (found.len_before, found.len_after),
                (before.len(), after.len())
            );
            found.places().collect::<Vec<_>>()
        };
        assert_eq!(diff(&[1, 2, 3], &[1, 5, 3, 4]), [1, 3]);
        assert_eq!(diff(&[1, 2, 3], &[1]), [] as [usize; 0]);
        assert_eq!(diff(&[1, 2], &[1, 2]), [] as [usize; 0]);
        assert_eq!(diff(&[], &[7, 8, 9]), [0, 1, 2]);
        assert_eq!(diff(&[7, 8, 9], &[]), [] as [usize; 0]);
        assert_eq!(diff(&[1, 2, 3, 4], &[4, 2]), [0]);
    }
}
