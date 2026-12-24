//! Watching topsched place workloads, and looking at what it did.
//!
//! The crate shows a cluster as a person thinks of it — racks, NVLink
//! domains, nodes and GPUs filling up, the queues, and a log of what
//! happens — in a terminal, and exports the same picture for other
//! tools. It has three sources: a simulation as it runs, a live
//! topsched server, and the replay of a recorded simulation. It has
//! three layers: the [`model`], which says what there is to show at
//! one moment and where on the screen each part of the cluster goes;
//! the exports, which write that down; and the terminal UI, which
//! draws it and lets a person move about in it. Every source fills the
//! same [`FrameInput`](model::FrameInput), and nothing above the model
//! knows which source it is looking at. The cluster is shown at three
//! [zoom levels](model::Zoom): the whole cluster with a cell for every
//! NVLink domain, one leaf-level block with a cell for every GPU, and
//! one node with its GPUs, NICs, rails and PCIe switches.
//!
//! One rule holds throughout: **scheduling facts come from the
//! scheduler.** Which GPUs a workload holds, what a reservation
//! claims, what a health record means for a GPU, why a workload waits
//! and how a placement was scored are read from the scheduler's own
//! types and worked out by its own code; this crate arranges and
//! colours them, and decides nothing.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`model`] | [`Layout`](model::Layout): where each part of a cluster goes on screen. [`Frame`](model::Frame): what each cell shows at one moment, built from a [`FrameInput`](model::FrameInput). The three sources, each a [`FrameSource`](model::FrameSource): [`SimFeed`](model::SimFeed), [`ReplayFeed`](model::ReplayFeed) and [`LiveFeed`](model::LiveFeed). [`History`](model::History): the frames of a session, kept to go back to. |
//! | [`export`] | The picture written down for other tools, with or without the feature `tui`: a frame or a placement as [JSON](export::json), a topology or a placement as [Graphviz DOT](export::dot), occupancy and free capacity as [text and CSV heatmaps](export::heatmap), and charts as [SVG](export::svg). |
//! | `tui` | With the feature `tui`, which is on unless it is turned off: the terminal UI — the cluster, the queues and the event log side by side, moved about in with the keyboard — and the entry points `run_sim`, `run_replay` and `run_live`. |
//!
//! # Errors
//!
//! What can fail returns [`VizError`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use thiserror::Error;

pub use topsched_core;
pub use topsched_runtime;
pub use topsched_simulator;

pub mod export;
pub mod model;
#[cfg(feature = "tui")]
pub mod tui;

/// Why the visualisation could not do what it was asked.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum VizError {
    /// The simulation that is being watched or replayed failed.
    #[error("simulation: {0}")]
    Sim(String),

    /// The live server could not be reached, or refused.
    #[error("client: {0}")]
    Client(String),

    /// A file could not be read or written; says which and why.
    #[error("i/o: {0}")]
    Io(String),

    /// Something was asked about that is not there: a GPU, a domain, a
    /// node or a workload the cluster or the frame does not have.
    #[error("unknown entity: {0}")]
    UnknownEntity(String),

    /// The terminal could not be set up, drawn on or read from.
    #[error("terminal: {0}")]
    Terminal(String),

    /// An export was asked for something it does not do: says what,
    /// and the limit it is held to if it is one.
    #[error("export: {0}")]
    Export(String),
}

impl From<std::io::Error> for VizError {
    /// The error's text: an [`std::io::Error`] is neither `Clone` nor
    /// `Eq`, which a [`VizError`] is.
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

impl From<topsched_simulator::SimError> for VizError {
    /// The simulator's error, as its text: [`VizError::Sim`].
    fn from(error: topsched_simulator::SimError) -> Self {
        Self::Sim(error.to_string())
    }
}

impl From<topsched_runtime::client::ClientError> for VizError {
    /// The client's error, as its text: [`VizError::Client`].
    fn from(error: topsched_runtime::client::ClientError) -> Self {
        Self::Client(error.to_string())
    }
}

/// The result of a visualisation operation.
pub type Result<T> = core::result::Result<T, VizError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_errors_of_the_sources_become_the_crates_own() {
        let sim = topsched_simulator::SimError::scenario("seed", "must be a number");
        let text = sim.to_string();
        assert_eq!(VizError::from(sim), VizError::Sim(text));
        let client = topsched_runtime::client::ClientError::Unavailable("gone".into());
        let text = client.to_string();
        assert_eq!(VizError::from(client), VizError::Client(text));
    }

    #[test]
    fn errors_say_what_went_wrong() {
        for (error, text) in [
            (
                VizError::Sim("the run diverged".into()),
                "simulation: the run diverged",
            ),
            (
                VizError::Client("connection refused".into()),
                "client: connection refused",
            ),
            (
                VizError::Io("frames.json: not found".into()),
                "i/o: frames.json: not found",
            ),
            (
                VizError::UnknownEntity("gpu/99".into()),
                "unknown entity: gpu/99",
            ),
            (
                VizError::Terminal("not a tty".into()),
                "terminal: not a tty",
            ),
        ] {
            assert_eq!(error.to_string(), text);
        }
        let io = std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
        assert_eq!(VizError::from(io), VizError::Io("gone".into()));
        fn check<E: std::error::Error + Send + Sync + Clone + 'static>() {}
        check::<VizError>();
    }
}
