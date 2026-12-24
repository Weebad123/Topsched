//! A frame and a placement as JSON, for a viewer that is not this
//! crate.
//!
//! Both documents say which schema they are in, in their `schema`
//! field, and a schema's fields are those listed here: a field is
//! only ever added to a version, and anything else is a new version.
//! Every field listed is always there; one with nothing to say is
//! `null`, or empty.
//!
//! The values are [`serde_json::Value`]s whose objects keep their
//! keys sorted, and [`canonical`] writes one out with the simulation
//! layer's `canonical_json`: compact, keys sorted, the same bytes for
//! the same value every time.
//!
//! # `topsched.viz.frame/v1`
//!
//! [`frame_json`]: the cluster at one moment, laid out at one zoom,
//! with everything a viewer needs to draw it. Coordinates are in
//! character cells, the origin at the top left.
//!
//! | Field | |
//! | --- | --- |
//! | `schema` | `"topsched.viz.frame/v1"` |
//! | `time_ms`, `revision` | The moment, and the revision of the scheduler's state it is as of. |
//! | `zoom` | `{ "kind": "cluster" }`, `{ "kind": "domain", "domain": id }` or `{ "kind": "node", "node": id }`. |
//! | `width` | The width the layout was made for, in character cells. |
//! | `size` | `{ "width", "height" }` of the layout. |
//! | `cells` | The cells: see below. |
//! | `groups` | The boxes round groups of cells: `{ "x", "y", "w", "h", "title", "domain" }`. |
//! | `labels` | The labels of rows: `{ "x", "y", "text" }`. |
//! | `legend` | What the slots stand for: `{ "slot", "workload" }`, in the order of the slots. |
//! | `other_slot`, `in_other` | The slot every further workload shares, and how many share it. |
//! | `health_known` | Whether the source knew the cluster's health. If not, no cell is `down` or `free_avoid`, whatever the hardware is like. |
//! | `summary` | `{ "gpus_total", "gpus_running", "gpus_committing", "gpus_down", "pending", "fragmentation_bp" }`, as the source counted them. |
//!
//! A cell is `{ "x", "y", "w", "h", "target", "state", "slot", "rank" }`
//! and what its kind adds:
//!
//! | `target` | `state` | Adds |
//! | --- | --- | --- |
//! | `{ "kind": "gpu", "id" }` | `free`, `free_avoid`, `down`, `reserved`, `committing`, `running`, `spare` or `releasing`; `slot` for all but the first three, `rank` for `running`. | — |
//! | `{ "kind": "nvlink_domain", "id" }` | `aggregate` | `name`, `fill_eighths`, `held_down`, and `counts`: how many of its GPUs are in each of the eight states. |
//! | `{ "kind": "nic", "id" }` | `nic` | `rail`, `plane`. |
//!
//! # `topsched.viz.placement/v1`
//!
//! [`placement_json`]: one allocation, rank by rank, with where each
//! rank is in the topology.
//!
//! | Field | |
//! | --- | --- |
//! | `schema` | `"topsched.viz.placement/v1"` |
//! | `allocation`, `workload`, `state`, `attempt`, `epoch` | The allocation. |
//! | `ranks` | `{ "rank", "role", "gpu", "node", "nvlink_domain", "nic", "rail", "plane" }`, in the order of the ranks. `nic`, `rail` and `plane` are `null` for a rank without a NIC; `node` and `nvlink_domain` for a GPU the topology does not have. |
//! | `partitions` | `{ "nvlink_domain", "gpus" }`: the NVLink partitions it claims. |
//! | `bandwidth` | `{ "link", "mbps" }`: the bandwidth it has reserved. |
//! | `spares` | `{ "gpu", "node", "nvlink_domain" }`: its hot spares. |
//! | `nvlink_domains` | The NVLink domains it holds GPUs in, by ID. |
//! | `decision` | `null`, or the decision that placed it: `{ "kind", "cycle", "revision", "scope", "score" }`, with `score` `null` or `{ "total", "terms": { term: value } }`. |

use serde_json::{json, Value};

use topsched_core::cycle::DecisionRecord;
use topsched_core::model::allocation::Allocation;
use topsched_core::model::ids::{DomainId, GpuId};
use topsched_core::topology::Topology;
use topsched_simulator::topsched_testkit::invariants::canonical_json;

use crate::model::{CellState, CellTarget, Frame, Layout, StateCounts, Zoom, OTHER_SLOT};

/// The schema of [`frame_json`].
pub const FRAME_SCHEMA: &str = "topsched.viz.frame/v1";

/// The schema of [`placement_json`].
pub const PLACEMENT_SCHEMA: &str = "topsched.viz.placement/v1";

/// The width [`frame_json`] lays the cluster out for, in character
/// cells.
pub const FRAME_WIDTH: u16 = 120;

/// `value` as text: compact, keys sorted, the same bytes for the same
/// value every time. The simulation layer's `canonical_json`.
#[must_use]
pub fn canonical(value: &Value) -> String {
    canonical_json(value)
}

/// The state of a GPU's cell, by name, with its slot and its rank.
fn state_of(cell: CellState) -> (&'static str, Option<u8>, Option<u32>) {
    match cell {
        CellState::Free => ("free", None, None),
        CellState::FreeAvoid => ("free_avoid", None, None),
        CellState::Down => ("down", None, None),
        CellState::Reserved { slot } => ("reserved", Some(slot), None),
        CellState::Committing { slot } => ("committing", Some(slot), None),
        CellState::Running { slot, rank } => ("running", Some(slot), Some(rank)),
        CellState::Spare { slot } => ("spare", Some(slot), None),
        CellState::Releasing { slot } => ("releasing", Some(slot), None),
    }
}

fn counts_json(counts: &StateCounts) -> Value {
    json!({
        "free": counts.free,
        "free_avoid": counts.free_avoid,
        "down": counts.down,
        "reserved": counts.reserved,
        "committing": counts.committing,
        "running": counts.running,
        "spare": counts.spare,
        "releasing": counts.releasing,
    })
}

/// `frame` at `zoom`, laid out for [`FRAME_WIDTH`] character cells,
/// in the schema [`FRAME_SCHEMA`]: see the
/// [module documentation](self#topschedvizframev1).
///
/// A zoom the cluster does not have — a domain that is no block, a
/// node it lacks — has no cells.
#[must_use]
pub fn frame_json(layout: &Layout, frame: &Frame, zoom: Zoom) -> Value {
    frame_json_at(layout, frame, zoom, FRAME_WIDTH)
}

/// As [`frame_json`], laid out for `width` character cells: the
/// Cluster zoom packs its blocks into rows of that width.
#[must_use]
pub fn frame_json_at(layout: &Layout, frame: &Frame, zoom: Zoom, width: u16) -> Value {
    let topology = layout.topology();
    let found = layout.layout_for(zoom, width);
    let cells: Vec<Value> = found
        .cells
        .iter()
        .map(|cell| {
            let mut out = json!({
                "x": cell.x, "y": cell.y, "w": cell.w, "h": cell.h,
                "slot": null, "rank": null,
            });
            match cell.target {
                CellTarget::Gpu(gpu) => {
                    let state = frame
                        .cells
                        .get(gpu.get() as usize)
                        .copied()
                        .unwrap_or_default();
                    let (name, slot, rank) = state_of(state);
                    out["target"] = json!({ "kind": "gpu", "id": gpu });
                    out["state"] = json!(name);
                    out["slot"] = json!(slot);
                    out["rank"] = json!(rank);
                }
                CellTarget::NvlinkDomain(domain) => {
                    let aggregate = frame.domain(domain);
                    out["target"] = json!({ "kind": "nvlink_domain", "id": domain });
                    out["state"] = json!("aggregate");
                    out["name"] = json!(topology.domain(domain).map(|found| found.name()));
                    out["fill_eighths"] = json!(aggregate.map_or(0, |a| a.fill_eighths));
                    out["held_down"] = json!(aggregate.map_or(0, |a| a.held_down));
                    out["counts"] = counts_json(&aggregate.map(|a| a.counts).unwrap_or_default());
                }
                CellTarget::Nic(nic) => {
                    let wired = topology.nic(nic);
                    out["target"] = json!({ "kind": "nic", "id": nic });
                    out["state"] = json!("nic");
                    out["rail"] = json!(wired.map(|nic| nic.rail()));
                    out["plane"] = json!(wired.map(|nic| nic.plane()));
                }
            }
            out
        })
        .collect();
    let groups: Vec<Value> = found
        .groups
        .iter()
        .map(|group| {
            json!({
                "x": group.x, "y": group.y, "w": group.w, "h": group.h,
                "title": group.title, "domain": group.domain,
            })
        })
        .collect();
    let labels: Vec<Value> = found
        .labels
        .iter()
        .map(|label| json!({ "x": label.x, "y": label.y, "text": label.text }))
        .collect();
    let legend: Vec<Value> = frame
        .legend
        .iter()
        .map(|(slot, workload)| json!({ "slot": slot, "workload": workload }))
        .collect();
    let zoom = match zoom {
        Zoom::Cluster => json!({ "kind": "cluster" }),
        Zoom::Domain(domain) => json!({ "kind": "domain", "domain": domain }),
        Zoom::Node(node) => json!({ "kind": "node", "node": node }),
    };
    let summary = &frame.summary;
    json!({
        "schema": FRAME_SCHEMA,
        "time_ms": frame.time_ms,
        "revision": frame.revision,
        "zoom": zoom,
        "width": found.max_width,
        "size": { "width": found.size.0, "height": found.size.1 },
        "cells": cells,
        "groups": groups,
        "labels": labels,
        "legend": legend,
        "other_slot": OTHER_SLOT,
        "in_other": frame.in_other,
        "health_known": frame.health_known,
        "summary": {
            "gpus_total": summary.gpus_total,
            "gpus_running": summary.gpus_running,
            "gpus_committing": summary.gpus_committing,
            "gpus_down": summary.gpus_down,
            "pending": summary.pending,
            "fragmentation_bp": summary.fragmentation_bp,
        },
    })
}

/// `allocation`, rank by rank, with where each rank is in `topology`,
/// and the score of `decision` — the decision that placed it — if it
/// is given, in the schema [`PLACEMENT_SCHEMA`]: see the
/// [module documentation](self#topschedvizplacementv1).
#[must_use]
pub fn placement_json(
    topology: &Topology,
    allocation: &Allocation,
    decision: Option<&DecisionRecord>,
) -> Value {
    let place = |gpu: GpuId| {
        let found = topology.gpu(gpu);
        (
            found.map(|gpu| gpu.node),
            found.map(|gpu| gpu.nvlink_domain),
        )
    };
    let ranks: Vec<Value> = allocation
        .ranks()
        .iter()
        .map(|rank| {
            let (node, nvlink_domain) = place(rank.gpu);
            let wired = rank.nic.and_then(|nic| topology.nic(nic));
            json!({
                "rank": rank.rank,
                "role": rank.role,
                "gpu": rank.gpu,
                "node": node,
                "nvlink_domain": nvlink_domain,
                "nic": rank.nic,
                "rail": wired.map(|nic| nic.rail()),
                "plane": wired.map(|nic| nic.plane()),
            })
        })
        .collect();
    let partitions: Vec<Value> = allocation
        .partitions()
        .iter()
        .map(|claim| json!({ "nvlink_domain": claim.nvlink_domain(), "gpus": claim.gpus() }))
        .collect();
    let bandwidth: Vec<Value> = allocation
        .bandwidth()
        .iter()
        .map(|reserved| json!({ "link": reserved.link(), "mbps": reserved.mbps() }))
        .collect();
    let spares: Vec<Value> = allocation
        .spares()
        .iter()
        .map(|gpu| {
            let (node, nvlink_domain) = place(*gpu);
            json!({ "gpu": gpu, "node": node, "nvlink_domain": nvlink_domain })
        })
        .collect();
    let mut domains: Vec<DomainId> = allocation
        .gpus()
        .into_iter()
        .filter_map(|gpu| place(gpu).1)
        .collect();
    domains.sort_unstable();
    domains.dedup();
    let decision = decision.map(|record| {
        let score = record
            .score
            .as_ref()
            .map(|score| json!({ "total": score.total, "terms": score.terms }));
        json!({
            "kind": record.kind,
            "cycle": record.cycle,
            "revision": record.revision,
            "scope": record.scope,
            "score": score,
        })
    });
    json!({
        "schema": PLACEMENT_SCHEMA,
        "allocation": allocation.id(),
        "workload": allocation.workload(),
        "state": allocation.state(),
        "attempt": allocation.attempt(),
        "epoch": allocation.epoch(),
        "ranks": ranks,
        "partitions": partitions,
        "bandwidth": bandwidth,
        "spares": spares,
        "nvlink_domains": domains,
        "decision": decision,
    })
}
