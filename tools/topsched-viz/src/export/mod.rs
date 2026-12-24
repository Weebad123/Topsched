//! The exports: the picture, written down for other tools.
//!
//! Everything here turns what the [model](crate::model) holds — a
//! topology, a frame, an allocation, a history — or what a study of
//! the simulator came to into text another program reads. Nothing here
//! touches a terminal, and all of it is there without the feature
//! `tui`.
//!
//! | Module | Writes | For |
//! | --- | --- | --- |
//! | [`json`] | A frame, or one placement, as JSON in a versioned schema. | A web viewer; scripts. |
//! | [`dot`] | A topology, or the part of it one allocation uses, as Graphviz DOT. | `dot -Tsvg`. |
//! | [`heatmap`] | Occupancy and free capacity as a grid, as text or CSV; fragmentation over time. | A terminal, a spreadsheet. |
//! | [`svg`] | Charts — lines, a sweep, a capacity study, a heatmap, a placement — as SVG. | A browser, a report. |
//!
//! # What every export keeps to
//!
//! * **The same input gives the same bytes.** Nothing is ordered by a
//!   hash, nothing reads a clock, and what is listed is listed by ID.
//! * **Scheduling facts are the scheduler's.** Free capacity and
//!   fragmentation are asked of the core's own index; the links an
//!   allocation crosses are the topology's links, picked by the
//!   topology's own leaf distances.
//! * **Nothing is said by colour alone.** A state has a pattern, a
//!   shape or a word beside its colour, in DOT and in SVG alike.

pub mod dot;
pub mod heatmap;
pub mod json;
pub mod svg;

pub use self::dot::{
    crossed_links, dot_id, placement_dot, topology_dot, DotLevel, DotOpts, HighlightSpec,
    DEFAULT_MAX_FULL_GPUS,
};
pub use self::heatmap::{
    capacity_of, fragmentation_series, fragmentation_series_of, free_grid, occupancy_grid,
    FreeCapacity, Grid, GridRow, Ramp, Shade,
};
pub use self::json::{
    canonical, frame_json, frame_json_at, placement_json, FRAME_SCHEMA, FRAME_WIDTH,
    PLACEMENT_SCHEMA,
};
pub use self::svg::{
    capacity_chart, heatmap_svg, line_chart, placement_svg, sweep_chart, Axes, Series, OKABE_ITO,
};
