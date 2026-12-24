//! The model: what there is to show, and where it goes.
//!
//! | Item | What it is |
//! | --- | --- |
//! | [`Layout`] | Where each part of a cluster goes on screen, at each [`Zoom`]: built once per topology, and the same for the same topology and width every time. |
//! | [`FrameInput`] | Everything a frame is made of, whatever it came from. |
//! | [`Frame`] | What every cell shows at one moment: a [`CellState`] per GPU, a [`DomainAggregate`] per NVLink domain, and the rows of the queues, the waiting workloads and the event log. |
//! | [`JobSlots`] | The small, stable number each workload is coloured by. |
//! | [`FrameDiff`] | What changed between two frames, and what it changed to. |
//! | [`FrameSource`] | Where inputs come from, a moment at a time: a simulation as it runs ([`SimFeed`]), a recorded simulation run again ([`ReplayFeed`]), or a live server ([`LiveFeed`]). See [`feed`]. |
//! | [`History`] | The frames of a session, kept to go back to: a keyframe every so often and the differences between, under a cap on what it may weigh. See [`history`]. |
//!
//! Between a source and the screen:
//!
//! ```text
//! SimFeed ──┐                                         ┌── History (to go back)
//! ReplayFeed ├─ FrameSource::poll ─▶ FrameInput ─▶ Frame::build ─▶ Frame ─▶ what is drawn
//! LiveFeed ──┘                              Layout ───┘
//! ```
//!
//! # The boundary
//!
//! [`FrameInput`] is the boundary every source fills. A running
//! simulation fills it from its world, a live server from what the API
//! returns, a replay from a recording; each hands over the scheduler's
//! own values — the topology, the allocations, the reservations, the
//! health records, the reasons — and a few rows it has put together
//! for the side panels. [`Frame::build`] turns it into what is drawn,
//! and nothing from there on knows or asks where it came from. What a
//! source does not know it says: a live server does not report health,
//! and its `health` is `None`, which a frame shows as unknown and not
//! as healthy.
//!
//! ```
//! use std::sync::Arc;
//!
//! use topsched_viz::model::{CellState, Frame, FrameInput, JobSlots, Layout, Zoom};
//! use topsched_viz::topsched_core::topology::generators::{GeneratorSpec, HgxSuperpodParams};
//! use topsched_viz::topsched_core::topology::loader::from_spec;
//! use topsched_viz::topsched_core::topology::TopologySpec;
//!
//! let spec = TopologySpec::Generated {
//!     generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
//! };
//! let topology = Arc::new(from_spec(&spec).unwrap());
//!
//! // Where everything goes: 32 NVLink domains in one block, "su0".
//! let layout = Layout::new(topology.clone());
//! let cluster = layout.layout_for(Zoom::Cluster, 120);
//! assert_eq!(cluster.cells.len(), 32);
//! assert_eq!(cluster.groups[0].title, "su0");
//!
//! // What it shows: nothing runs, and nothing is known to be down.
//! let mut input = FrameInput::new(topology);
//! input.health = Some(Default::default());
//! let frame = Frame::build(&layout, &input, &mut JobSlots::new());
//! assert_eq!(frame.cells.len(), 256);
//! assert!(frame.cells.iter().all(|cell| *cell == CellState::Free));
//! ```

pub mod feed;
pub mod frame;
pub mod history;
pub mod layout;

pub use self::feed::{
    ClockKind, ControlCmd, FrameSource, Gap, GapStream, LiveFeed, LiveFeedConfig, PollBudget,
    ReplayFeed, SimCollector, SimFeed, SourceControls, SourceMode, SourceStatus, SourceUpdate,
    Speed, StepKind,
};

pub use self::frame::{
    CellChange, CellState, DomainAggregate, DomainDetail, EventKind, EventRow, EventsDiff, Frame,
    FrameDiff, FrameInput, GpuDetail, GpuHealth, JobSlots, NicDetail, PendingRow, QueueRow,
    ReservationInfo, RowsDiff, StateCounts, SummaryRow, WorkloadDetail, WorkloadPresence,
    MAX_RECENT_EVENTS, MAX_SLOTS, OTHER_SLOT, REPORTED_FRAGMENTATION_GROUP,
    REPORTED_FRAGMENTATION_LEVEL,
};
pub use self::history::{History, DEFAULT_CAP_BYTES, DEFAULT_KEYFRAME_EVERY};
pub use self::layout::{
    Block, CellPos, CellTarget, GroupBox, Label, Layout, Zoom, ZoomLayout, WIDTH_BUCKET,
};

/// The scheduler's own names for things, as the model's values carry
/// them: what a view needs to name a cell, a workload or a reason
/// without reaching past the model.
pub use topsched_core::model::ids::{AllocationId, DomainId, GpuId, NicId, NodeId, WorkloadId};
pub use topsched_core::model::reasons::{Reason, ReasonCode};
