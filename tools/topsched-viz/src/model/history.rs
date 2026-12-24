//! Going back within a session.
//!
//! A source hands out the present. A [`History`] keeps what was
//! shown, so that a person can stop, go back to a moment and look at
//! it again — whatever the source is, and without asking it: a live
//! server cannot be asked for yesterday, and a simulation that is
//! [run forward](super::feed::SimFeed) cannot run backwards.
//!
//! ```
//! # use std::sync::Arc;
//! # use topsched_viz::model::{Frame, FrameInput, History, JobSlots, Layout};
//! # use topsched_viz::topsched_core::topology::generators::{GeneratorSpec, HgxSuperpodParams};
//! # use topsched_viz::topsched_core::topology::loader::from_spec;
//! # use topsched_viz::topsched_core::topology::spec::TopologySpec;
//! # let spec = TopologySpec::Generated {
//! #     generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
//! # };
//! # let topology = Arc::new(from_spec(&spec).unwrap());
//! # let layout = Layout::new(topology.clone());
//! # let mut slots = JobSlots::new();
//! let mut history = History::default();
//! for second in 0..300_u64 {
//!     let mut input = FrameInput::new(topology.clone());
//!     input.time_ms = second * 1_000;
//!     history.push(Frame::build(&layout, &input, &mut slots));
//! }
//! assert_eq!(history.len(), 300);
//! // The frame that was on show two and a half minutes in.
//! let index = history.index_at(150_500).unwrap();
//! assert_eq!((index, history.time_of(index)), (150, Some(150_000)));
//! assert_eq!(history.get(index).unwrap().time_ms, 150_000);
//! ```
//!
//! # What is kept
//!
//! What a frame [shows](Frame#what-is-drawn-and-what-is-behind-it):
//! the time and the revision, every cell, every aggregate, the
//! legend, the rows of the panels, the events, the summary. A frame
//! that comes [back](History::get) shows exactly what the frame that
//! was pushed showed — [`Frame::same_view`] — and is
//! [detached](Frame::is_detached): the scheduler's records behind the
//! frame, its allocations, reservations, health records and
//! decisions, are not kept, and its inspection helpers answer from
//! the cells alone. Those records are most of what a frame weighs —
//! on a large cluster ten times what is drawn — and a history that
//! kept them would go back minutes where this one goes back hours.
//!
//! # How it is kept
//!
//! Every [`keyframe_every`](History::keyframe_every)th frame is kept
//! whole, as a *keyframe*; of the frames between, what each
//! [differs](Frame::diff) from the one before by. A frame is rebuilt
//! from the keyframe before it and the differences since: at most
//! `keyframe_every - 1` of them.
//!
//! A keyframe is a frame, packed:
//!
//! * a cell is two bytes — its state and its slot — and four more for
//!   the rank if a rank runs on it, where a [`CellState`] in a frame is
//!   eight;
//! * the aggregates are not kept, but counted again from the cells
//!   when the frame is rebuilt; only how many GPUs of a domain are
//!   held and down at once, which the cells do not say, is kept, for
//!   the domains that have any;
//! * the events are kept once for the whole history, in one log, and
//!   a frame knows which stretch of it is its own: the latest 500 of
//!   a frame are, but for a few, the latest 500 of the frame before.
//!
//! # How much is kept
//!
//! Until it weighs more than [`cap_bytes`](History::cap_bytes). Then
//! the oldest keyframe goes, with the differences that hang on it, and
//! the next oldest, until the history is under its cap again; the
//! newest keyframe is never dropped, so a history holds at least the
//! frames since. Frames keep their indices: the first frame pushed is
//! frame 0 for good, and once it is dropped, frame 0 is
//! [gone](History::get) and [`first_index`](History::first_index) is
//! above it.
//!
//! What the history weighs is [counted](History::size_estimate) by
//! the history itself, from the number of cells, changes and rows it
//! holds and the lengths of their texts. No allocator is asked. The
//! count is of what is held, not of what the allocator has set aside
//! for it, which is somewhat more.
//!
//! With the defaults — a keyframe every 60 frames, 256 MiB — a
//! cluster of 20 480 GPUs with 2 000 allocations, shown once a
//! second while every four seconds on average a job ends and another
//! starts in its place, keeps a whole day in about 160 MiB, three
//! fifths of its cap, and a push takes well under a millisecond:
//! `cargo bench -p topsched-viz` measures it, and `tests/history.rs`
//! holds it to both.

use std::collections::VecDeque;
use std::sync::Arc;

use topsched_core::model::ids::{DomainId, GpuId, Revision, WorkloadId};
use topsched_core::model::topology::TopologyLevel;
use topsched_core::topology::Topology;

use super::frame::{
    CellState, DomainAggregate, EventRow, Frame, FrameDiff, PendingRow, QueueRow, StateCounts,
    SummaryRow,
};

/// How many frames lie between two keyframes, unless a history is
/// told otherwise: a minute of frames that come once a second.
pub const DEFAULT_KEYFRAME_EVERY: u32 = 60;

/// How much a history may weigh, unless it is told otherwise:
/// 256 MiB.
pub const DEFAULT_CAP_BYTES: usize = 256 << 20;

// ---------------------------------------------------------------------
// A keyframe
// ---------------------------------------------------------------------

/// The cells of a frame, packed: two bytes a cell, and the ranks of
/// those a rank runs on, in the order of the cells.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct PackedCells {
    /// The state in the low byte, the slot in the high.
    codes: Vec<u16>,
    ranks: Vec<u32>,
}

impl PackedCells {
    fn pack(cells: &[CellState]) -> Self {
        let code = |tag: u16, slot: u8| tag | u16::from(slot) << 8;
        let mut ranks = Vec::new();
        let codes = cells
            .iter()
            .map(|cell| match *cell {
                CellState::Free => 0,
                CellState::FreeAvoid => 1,
                CellState::Down => 2,
                CellState::Reserved { slot } => code(3, slot),
                CellState::Committing { slot } => code(4, slot),
                CellState::Running { slot, rank } => {
                    ranks.push(rank);
                    code(5, slot)
                }
                CellState::Spare { slot } => code(6, slot),
                CellState::Releasing { slot } => code(7, slot),
            })
            .collect();
        ranks.shrink_to_fit();
        Self { codes, ranks }
    }

    fn unpack(&self) -> Vec<CellState> {
        let mut ranks = self.ranks.iter().copied();
        self.codes
            .iter()
            .map(|code| {
                let slot = (code >> 8) as u8;
                match code & 0xff {
                    0 => CellState::Free,
                    1 => CellState::FreeAvoid,
                    2 => CellState::Down,
                    3 => CellState::Reserved { slot },
                    4 => CellState::Committing { slot },
                    5 => CellState::Running {
                        slot,
                        // As many ranks were packed as cells run one.
                        rank: ranks.next().unwrap_or(0),
                    },
                    6 => CellState::Spare { slot },
                    _ => CellState::Releasing { slot },
                }
            })
            .collect()
    }

    fn bytes(&self) -> usize {
        self.codes.len() * size_of::<u16>() + self.ranks.len() * size_of::<u32>()
    }
}

/// Which NVLink domain each GPU of a topology is in: what it takes to
/// count the aggregates of a frame again from its cells.
#[derive(Debug)]
struct DomainIndex {
    topology: Arc<Topology>,
    /// The NVLink domains, in the order of their IDs: the order of a
    /// frame's aggregates.
    domains: Vec<DomainId>,
    /// For every GPU, by ID, the place of its NVLink domain among
    /// them.
    of_gpu: Vec<u32>,
}

impl DomainIndex {
    fn new(topology: &Arc<Topology>) -> Self {
        let domains = topology.domains_at(TopologyLevel::NvlinkDomain).to_vec();
        let of_gpu = (0..topology.gpu_count())
            .map(|index| {
                topology
                    .gpu(GpuId::new(index as u32))
                    .and_then(|gpu| domains.binary_search(&gpu.nvlink_domain).ok())
                    .map_or(u32::MAX, |place| place as u32)
            })
            .collect();
        Self {
            topology: topology.clone(),
            domains,
            of_gpu,
        }
    }

    fn bytes(&self) -> usize {
        self.domains.len() * size_of::<DomainId>() + self.of_gpu.len() * size_of::<u32>()
    }

    /// The aggregates of `cells`, with `held_down` for the domains
    /// that have GPUs held and down at once.
    fn aggregates(&self, cells: &[CellState], held_down: &[(u32, u32)]) -> Vec<DomainAggregate> {
        let mut counts = vec![StateCounts::default(); self.domains.len()];
        for (cell, place) in cells.iter().zip(&self.of_gpu) {
            if let Some(counts) = counts.get_mut(*place as usize) {
                counts.add(*cell);
            }
        }
        let mut aggregates: Vec<DomainAggregate> = self
            .domains
            .iter()
            .zip(counts)
            .map(|(domain, counts)| DomainAggregate {
                domain: *domain,
                counts,
                fill_eighths: counts.fill_eighths(),
                held_down: 0,
            })
            .collect();
        for (place, held) in held_down {
            if let Some(aggregate) = aggregates.get_mut(*place as usize) {
                aggregate.held_down = *held;
            }
        }
        aggregates
    }
}

/// A frame, whole and packed. See
/// [the module documentation](self#how-it-is-kept).
#[derive(Debug)]
struct Keyframe {
    index: Arc<DomainIndex>,
    time_ms: u64,
    revision: Revision,
    cells: PackedCells,
    /// The domains with GPUs held and down at once, by their place,
    /// each with how many.
    held_down: Vec<(u32, u32)>,
    health_known: bool,
    legend: Vec<(u8, WorkloadId)>,
    in_other: usize,
    pending: Vec<PendingRow>,
    queues: Vec<QueueRow>,
    summary: SummaryRow,
}

impl Keyframe {
    fn pack(frame: &Frame, index: Arc<DomainIndex>) -> Self {
        let held_down = frame
            .domains
            .iter()
            .enumerate()
            .filter(|(_, aggregate)| aggregate.held_down > 0)
            .map(|(place, aggregate)| (place as u32, aggregate.held_down))
            .collect();
        Self {
            index,
            time_ms: frame.time_ms,
            revision: frame.revision,
            cells: PackedCells::pack(&frame.cells),
            held_down,
            health_known: frame.health_known,
            legend: frame.legend.clone(),
            in_other: frame.in_other,
            pending: frame.pending.clone(),
            queues: frame.queues.clone(),
            summary: frame.summary,
        }
    }

    /// The frame again, without its events.
    fn unpack(&self) -> Frame {
        let cells = self.cells.unpack();
        let domains = self.index.aggregates(&cells, &self.held_down);
        Frame::detached(
            self.index.topology.clone(),
            self.time_ms,
            self.revision,
            cells,
            domains,
            self.health_known,
            self.legend.clone(),
            self.in_other,
            self.pending.clone(),
            self.queues.clone(),
            Vec::new(),
            self.summary,
        )
    }

    fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.cells.bytes()
            + self.held_down.len() * size_of::<(u32, u32)>()
            + self
                .legend
                .iter()
                .map(|(_, workload)| size_of::<(u8, WorkloadId)>() + workload.as_str().len())
                .sum::<usize>()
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
    }
}

/// What a frame differs from the one before by. Most frames of a
/// quiet cluster differ by the time alone, and such a step is a few
/// words: what else changed, if anything did, is kept apart.
#[derive(Debug)]
struct Step {
    /// The frame's time and revision.
    time_ms: u64,
    revision: Revision,
    /// How many events it lost from the front of its log, and how
    /// many it gained at the end: the events themselves are in the
    /// history's log.
    dropped: usize,
    appended: usize,
    /// What changed beside the time, the revision and the events;
    /// `None` if nothing did.
    rest: Option<Box<FrameDiff>>,
}

impl Step {
    fn bytes(&self) -> usize {
        size_of::<Self>() + self.rest.as_ref().map_or(0, |rest| rest.size_estimate())
    }
}

/// A keyframe and the frames that hang on it.
#[derive(Debug)]
struct Segment {
    /// The index of the keyframe.
    first: usize,
    key: Keyframe,
    /// Where in the log the keyframe's events end, and how many they
    /// are.
    events_end: u64,
    events_len: usize,
    steps: Vec<Step>,
    /// What the segment weighs, its events apart.
    bytes: usize,
}

// ---------------------------------------------------------------------
// The history
// ---------------------------------------------------------------------

/// The frames of a session, kept to go back to. See the
/// [module documentation](self).
#[derive(Debug)]
pub struct History {
    /// How many frames lie between two keyframes: every
    /// `keyframe_every`th frame is kept whole. More makes the history
    /// lighter and going back slower. Zero is taken as one. A change
    /// holds from the next keyframe on.
    pub keyframe_every: u32,
    /// How many bytes the history may weigh before its oldest frames
    /// go. A change holds from the next push on.
    pub cap_bytes: usize,
    segments: VecDeque<Segment>,
    /// The time of every frame that is kept.
    times: VecDeque<u64>,
    /// Whether no frame is earlier than the one before it.
    in_order: bool,
    /// The index of the oldest frame that is kept.
    first: usize,
    /// The events of the frames that are kept, each once.
    events: VecDeque<EventRow>,
    /// How many events came before the oldest in the log.
    events_base: u64,
    events_bytes: usize,
    segment_bytes: usize,
    /// The latest frame, as it was shown: what the next is compared
    /// with.
    last: Option<Frame>,
    last_bytes: usize,
    /// How many events the latest frame has.
    last_events: usize,
    index: Option<Arc<DomainIndex>>,
    dropped: u64,
}

impl Default for History {
    /// A history with a keyframe every [`DEFAULT_KEYFRAME_EVERY`]
    /// frames that may weigh [`DEFAULT_CAP_BYTES`].
    fn default() -> Self {
        Self::new(DEFAULT_KEYFRAME_EVERY, DEFAULT_CAP_BYTES)
    }
}

impl History {
    /// An empty history with a keyframe every `keyframe_every` frames
    /// that may weigh `cap_bytes` bytes.
    #[must_use]
    pub fn new(keyframe_every: u32, cap_bytes: usize) -> Self {
        Self {
            keyframe_every,
            cap_bytes,
            segments: VecDeque::new(),
            times: VecDeque::new(),
            in_order: true,
            first: 0,
            events: VecDeque::new(),
            events_base: 0,
            events_bytes: 0,
            segment_bytes: 0,
            last: None,
            last_bytes: 0,
            last_events: 0,
            index: None,
            dropped: 0,
        }
    }

    /// How many frames are kept.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Whether no frame is kept.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// The index of the oldest frame that is kept: 0 until the cap
    /// has dropped a frame.
    #[must_use]
    pub fn first_index(&self) -> usize {
        self.first
    }

    /// The index the next frame pushed will have: one above the
    /// latest. The frames kept are `first_index()..end_index()`.
    #[must_use]
    pub fn end_index(&self) -> usize {
        self.first + self.times.len()
    }

    /// How many frames the cap has dropped.
    #[must_use]
    pub fn frames_dropped(&self) -> u64 {
        self.dropped
    }

    /// How many keyframes are kept.
    #[must_use]
    pub fn keyframes(&self) -> usize {
        self.segments.len()
    }

    /// The latest frame, as it was shown: what `get` of the last
    /// index returns, without rebuilding it.
    #[must_use]
    pub fn latest(&self) -> Option<&Frame> {
        self.last.as_ref()
    }

    /// About how many bytes the history holds. See
    /// [the module documentation](self#how-much-is-kept).
    #[must_use]
    pub fn size_estimate(&self) -> usize {
        size_of::<Self>()
            + self.segment_bytes
            + self.events_bytes
            + self.times.len() * size_of::<u64>()
            + self.last_bytes
            + self.index.as_ref().map_or(0, |index| index.bytes())
    }

    /// Forgets every frame. The next frame pushed is frame 0 again.
    pub fn clear(&mut self) {
        *self = Self::new(self.keyframe_every, self.cap_bytes);
    }

    /// The index of GPUs to NVLink domains of `topology`: the one at
    /// hand, if it is of this topology.
    fn index_of(&mut self, topology: &Arc<Topology>) -> Arc<DomainIndex> {
        match &self.index {
            Some(index) if Arc::ptr_eq(&index.topology, topology) => index.clone(),
            _ => {
                let index = Arc::new(DomainIndex::new(topology));
                self.index = Some(index.clone());
                index
            }
        }
    }

    /// Takes `events` into the log.
    fn log(&mut self, events: impl IntoIterator<Item = EventRow>) {
        for event in events {
            self.events_bytes += event.size_estimate();
            self.events.push_back(event);
        }
    }

    /// Keeps `frame` as the latest, and returns its index. If the
    /// history then weighs more than its cap, its oldest frames go:
    /// see [the module documentation](self#how-much-is-kept).
    ///
    /// What is behind the frame is let go of here: the history holds
    /// on to nothing of the scheduler's records, so that a source is
    /// free to change them in place and nobody pays for an old copy.
    pub fn push(&mut self, mut frame: Frame) -> usize {
        frame.detach();
        let index = self.end_index();
        let every = self.keyframe_every.max(1) as usize;
        let events_end = self.events_base + self.events.len() as u64;

        // What the frame differs from the latest by, if there is one
        // and its segment has room: otherwise it is a keyframe.
        let diff = self.last.as_ref().map(|last| {
            let same_cluster = Arc::ptr_eq(last.topology(), frame.topology());
            (frame.diff(last), same_cluster)
        });
        let room = self
            .segments
            .back()
            .is_some_and(|segment| segment.steps.len() + 1 < every);
        match diff {
            Some((mut diff, same_cluster)) if room && same_cluster && !diff.resized => {
                // The events go into the log, the time into the step,
                // and what is left is kept only if it is anything.
                let events = std::mem::take(&mut diff.events);
                diff.clock = None;
                let step = Step {
                    time_ms: frame.time_ms,
                    revision: frame.revision,
                    dropped: events.dropped,
                    appended: events.appended.len(),
                    rest: (!diff.is_empty()).then(|| Box::new(diff)),
                };
                self.log(events.appended);
                self.last_events =
                    self.last_events - step.dropped.min(self.last_events) + step.appended;
                let bytes = step.bytes();
                if let Some(segment) = self.segments.back_mut() {
                    segment.steps.push(step);
                    segment.bytes += bytes;
                }
                self.segment_bytes += bytes;
            }
            diff => {
                // The events it has that the latest did not; all of
                // them, if there is no latest.
                let appended = match diff {
                    Some((diff, _)) => {
                        self.last_events -= diff.events.dropped.min(self.last_events);
                        diff.events.appended
                    }
                    None => frame.recent.clone(),
                };
                self.last_events += appended.len();
                let events_end = events_end + appended.len() as u64;
                self.log(appended);
                let key = Keyframe::pack(&frame, self.index_of(frame.topology()));
                let bytes = size_of::<Segment>() + key.bytes();
                self.segments.push_back(Segment {
                    first: index,
                    key,
                    events_end,
                    events_len: self.last_events,
                    steps: Vec::new(),
                    bytes,
                });
                self.segment_bytes += bytes;
            }
        }

        if self
            .times
            .back()
            .is_some_and(|latest| frame.time_ms < *latest)
        {
            self.in_order = false;
        }
        self.times.push_back(frame.time_ms);
        self.last_bytes = frame.size_estimate();
        self.last = Some(frame);

        while self.size_estimate() > self.cap_bytes && self.segments.len() > 1 {
            self.drop_oldest();
        }
        index
    }

    /// Drops the oldest keyframe and the frames that hang on it, and
    /// the events only they had.
    fn drop_oldest(&mut self) {
        let Some(gone) = self.segments.pop_front() else {
            return;
        };
        let frames = gone.steps.len() + 1;
        self.segment_bytes -= gone.bytes;
        self.times.drain(..frames.min(self.times.len()));
        self.first += frames;
        self.dropped += frames as u64;
        // The events before those of the keyframe that is now the
        // oldest: no frame that is kept has them.
        let needed = self
            .segments
            .front()
            .map_or(self.events_base + self.events.len() as u64, |oldest| {
                oldest.events_end - oldest.events_len as u64
            });
        while self.events_base < needed {
            match self.events.pop_front() {
                Some(event) => self.events_bytes -= event.size_estimate(),
                None => break,
            }
            self.events_base += 1;
        }
        if self.times.is_empty() {
            self.in_order = true;
        }
    }

    /// The frame with index `index`, as it was shown: rebuilt from the
    /// keyframe before it and what the frames since differed by.
    /// `None` if the history does not have it: it has not been
    /// pushed, or the cap has dropped it.
    ///
    /// The frame is [detached](Frame::is_detached): see
    /// [the module documentation](self#what-is-kept).
    #[must_use]
    pub fn get(&self, index: usize) -> Option<Frame> {
        if !(self.first..self.end_index()).contains(&index) {
            return None;
        }
        let place = self
            .segments
            .partition_point(|segment| segment.first <= index)
            .checked_sub(1)?;
        let segment = self.segments.get(place)?;
        let steps = segment.steps.get(..index - segment.first)?;
        let mut frame = segment.key.unpack();
        let (mut end, mut len) = (segment.events_end, segment.events_len);
        for step in steps {
            if let Some(rest) = &step.rest {
                // A difference that was kept is between frames of one
                // cluster, and applies.
                let _ = frame.apply(rest);
            }
            (frame.time_ms, frame.revision) = (step.time_ms, step.revision);
            end += step.appended as u64;
            len = len - step.dropped.min(len) + step.appended;
        }
        let end = usize::try_from(end.checked_sub(self.events_base)?).ok()?;
        let start = end.checked_sub(len)?;
        if end > self.events.len() {
            return None;
        }
        frame.recent = self.events.range(start..end).cloned().collect();
        Some(frame)
    }

    /// The time of the frame with index `index`, in milliseconds on
    /// its source's clock; `None` if the history does not have the
    /// frame.
    #[must_use]
    pub fn time_of(&self, index: usize) -> Option<u64> {
        self.times.get(index.checked_sub(self.first)?).copied()
    }

    /// The index of the latest frame at or before `time_ms`: the
    /// frame that was on show at that moment. `None` if every frame
    /// that is kept is later.
    ///
    /// Of frames whose times do not go forward — a replay that was
    /// sought back while it was recorded — the last pushed of those at
    /// or before the time.
    #[must_use]
    pub fn index_at(&self, time_ms: u64) -> Option<usize> {
        let place = if self.in_order {
            self.times
                .partition_point(|time| *time <= time_ms)
                .checked_sub(1)?
        } else {
            self.times.iter().rposition(|time| *time <= time_ms)?
        };
        Some(self.first + place)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_pack_into_two_bytes_and_come_back() {
        let cells = [
            CellState::Free,
            CellState::Running { slot: 63, rank: 7 },
            CellState::FreeAvoid,
            CellState::Down,
            CellState::Reserved { slot: 1 },
            CellState::Committing { slot: 2 },
            CellState::Running {
                slot: 0,
                rank: u32::MAX,
            },
            CellState::Spare { slot: 255 },
            CellState::Releasing { slot: 4 },
            CellState::Running { slot: 9, rank: 0 },
        ];
        let packed = PackedCells::pack(&cells);
        assert_eq!(packed.unpack(), cells);
        // Two bytes a cell, and four more for each of the three ranks.
        assert_eq!(packed.bytes(), cells.len() * 2 + 3 * 4);
        assert!(packed.bytes() < cells.len() * size_of::<CellState>());
        assert_eq!(PackedCells::pack(&[]).unpack(), []);
    }

    #[test]
    fn a_history_is_empty_until_it_is_pushed_to() {
        let history = History::default();
        assert_eq!(
            (history.keyframe_every, history.cap_bytes),
            (60, 256 * 1024 * 1024)
        );
        assert!(history.is_empty());
        assert_eq!(
            (history.len(), history.first_index(), history.end_index()),
            (0, 0, 0)
        );
        assert!(history.get(0).is_none() && history.latest().is_none());
        assert_eq!(
            (history.time_of(0), history.index_at(u64::MAX)),
            (None, None)
        );
        assert_eq!((history.keyframes(), history.frames_dropped()), (0, 0));
    }
}
