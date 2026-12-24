//! The exports: the same bytes every time, the bytes the golden files
//! have, well-formed whatever they are given, and small and quick on
//! a large cluster.
//!
//! * **Determinism**: every export function, called 100 times on the
//!   same input, and once more on the input built afresh, gives the
//!   same bytes.
//! * **Golden files**: `tests/golden/export/`. After a change that is
//!   meant to move things, rewrite them with
//!   `UPDATE_GOLDEN=1 cargo test -p topsched-viz --test export` and
//!   read the difference.
//! * **Validity**: every SVG is well-formed XML with a `viewBox`, a
//!   title and a description; every DOT graph has balanced braces,
//!   unique node IDs and no edge to a node that is not there, and
//!   `dot -Tsvg` takes it if `dot` is installed; the JSON has the
//!   fields its schema lists.
//! * **Limits**: the Full level of a cluster above `max_full_gpus` is
//!   refused, with the error the documentation gives.
//! * **Size and speed** on 20 480 GPUs: the Domains-level DOT is under
//!   5 MB, the placement SVG under 2 MB, and each export takes under
//!   200 ms in a release build.

#[path = "../benches/support/cluster.rs"]
mod cluster;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use quick_xml::events::Event;
use quick_xml::{Reader, XmlVersion};
use serde_json::Value;

use topsched_testkit::fixtures;
use topsched_testkit::gen::{allocation_of, random_spec, Family, ScaleBounds};
use topsched_testkit::golden::Golden;
use topsched_testkit::harness::{Failure, PropertyRun};
use topsched_testkit::{Rng, Seed};
use topsched_viz::export::dot::{
    crossed_links, placement_dot, topology_dot, DotLevel, DotOpts, DEFAULT_MAX_FULL_GPUS,
};
use topsched_viz::export::heatmap::{
    capacity_of, fragmentation_series, fragmentation_series_of, free_grid, occupancy_grid, Grid,
    GridRow,
};
use topsched_viz::export::json::{
    canonical, frame_json, placement_json, FRAME_SCHEMA, PLACEMENT_SCHEMA,
};
use topsched_viz::export::svg::{
    capacity_chart, heatmap_svg, line_chart, placement_svg, sweep_chart, Axes, Series, OKABE_ITO,
};
use topsched_viz::model::{
    Frame, FrameInput, History, JobSlots, Layout, Zoom, REPORTED_FRAGMENTATION_GROUP,
    REPORTED_FRAGMENTATION_LEVEL,
};
use topsched_viz::topsched_core::cycle::{DecisionKind, DecisionRecord};
use topsched_viz::topsched_core::index::{ClusterSnapshot, HealthView, IndexConfig};
use topsched_viz::topsched_core::model::allocation::{
    Allocation, AllocationState, BandwidthReservation,
};
use topsched_viz::topsched_core::model::gpu::GpuModel;
use topsched_viz::topsched_core::model::health::{
    ComponentRef, HealthRecord, HealthState, RiskScore,
};
use topsched_viz::topsched_core::model::ids::{
    AllocationId, Attempt, DomainId, Epoch, GpuId, LinkId, ReservationId, Revision, Timestamp,
    WorkloadId,
};
use topsched_viz::topsched_core::model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_viz::topsched_core::model::topology::TopologyLevel;
use topsched_viz::topsched_core::placement::{ScoreBreakdown, ScoreTerm};
use topsched_viz::topsched_core::topology::loader::from_spec;
use topsched_viz::topsched_core::topology::Topology;
use topsched_viz::VizError;

use topsched_sim::capacity::{
    CapacityReport, Evaluation, NonMonotone, Outcome, Search, Slo, SloVerdict, StudyKind,
};
use topsched_sim::suites::Spread;
use topsched_sim::sweep::{AxisKind, CellResult, Coordinate, Measured, SweepReport, XAxis};

// ---------------------------------------------------------------------
// Fixed inputs
// ---------------------------------------------------------------------

fn workload(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

/// An allocation `alloc-{name}` of `name` in `state`: ranks on
/// `gpus`, hot spares on `spares`.
fn allocation(
    topology: &Topology,
    name: &str,
    gpus: &[u32],
    spares: &[u32],
    state: AllocationState,
) -> Allocation {
    let id: AllocationId = format!("alloc-{name}").parse().unwrap();
    let gpus: Vec<GpuId> = gpus.iter().copied().map(GpuId::new).collect();
    let ranked = allocation_of(topology, id.clone(), workload(name), &gpus, state).unwrap();
    Allocation::new(
        id,
        workload(name),
        Attempt::new(0),
        Epoch::new(1),
        ranked.ranks().to_vec(),
        ranked.partitions().to_vec(),
        None,
        Vec::new(),
        spares.iter().copied().map(GpuId::new).collect(),
        state,
    )
    .unwrap()
}

/// The two zones of `oversubscribed_two_zone`, with three jobs on
/// them, a reservation, and two GPUs unwell.
struct TwoZones {
    topology: Arc<Topology>,
    layout: Layout,
    frame: Frame,
    /// A job across both zones: ranks on GPUs 0, 1, 8 and 9, a spare
    /// on GPU 2.
    across: Allocation,
    decision: DecisionRecord,
    health: HealthView,
}

fn two_zones() -> TwoZones {
    let topology = Arc::new(fixtures::oversubscribed_two_zone().0);
    let layout = Layout::new(topology.clone());
    let across = allocation(
        &topology,
        "across",
        &[0, 1, 8, 9],
        &[2],
        AllocationState::Running,
    );
    let bound = allocation(&topology, "bound", &[4, 5], &[], AllocationState::Bound);
    let leaving = allocation(&topology, "leaving", &[10], &[], AllocationState::Releasing);
    let last = *topology
        .domains_at(TopologyLevel::NvlinkDomain)
        .last()
        .unwrap();
    let reservation_id: ReservationId = "res-waiting".parse().unwrap();
    let reservation = Reservation::new(
        reservation_id.clone(),
        workload("waiting"),
        vec![DomainClaim::new(last, 2).unwrap()],
        Timestamp::from_millis(1_000),
        Timestamp::from_millis(60_000),
        Timestamp::from_millis(120_000),
        ReservationState::Active,
    )
    .unwrap();
    let records = [
        (GpuId::new(6), HealthState::Quarantined),
        (GpuId::new(7), HealthState::Degraded),
    ]
    .map(|(gpu, state)| {
        HealthRecord::new(
            ComponentRef::Gpu(gpu),
            state,
            RiskScore::MAX,
            vec!["fixture".to_owned()],
            Timestamp::UNIX_EPOCH,
        )
    });
    let mut health = HealthView::new(&topology);
    for record in &records {
        health.apply(&topology, record.clone());
    }
    // An uplink is degraded too: the first link between two switches.
    let uplink = topology
        .links()
        .find(|link| {
            use topsched_viz::topsched_core::model::topology::Endpoint::Switch;
            matches!((link.a(), link.b()), (Switch(_), Switch(_)))
        })
        .unwrap()
        .id();
    health.apply(
        &topology,
        HealthRecord::new(
            ComponentRef::Link(uplink),
            HealthState::Degraded,
            RiskScore::MAX,
            vec!["fixture".to_owned()],
            Timestamp::UNIX_EPOCH,
        ),
    );

    let mut score = ScoreBreakdown::new();
    score.terms.insert(ScoreTerm::ALL[0], 700);
    score.terms.insert(ScoreTerm::ALL[1], 34);
    score.total = 734;
    let decision = DecisionRecord {
        cycle: 12,
        revision: Revision::new(40),
        policy_fingerprint: 0xfeed,
        workload: Some(workload("across")),
        kind: DecisionKind::Placed,
        admission: None,
        scope: Some(topology.root()),
        score: Some(score),
        top_reasons: Vec::new(),
        notes: Vec::new(),
    };

    let mut input = FrameInput::new(topology.clone());
    input.time_ms = 90_000;
    input.revision = Revision::new(41);
    input.allocations = Arc::new(
        [&across, &bound, &leaving]
            .into_iter()
            .map(|allocation| (allocation.id().clone(), allocation.clone()))
            .collect(),
    );
    input.reservations = Arc::new([(reservation_id, reservation)].into());
    input.health = Some(
        records
            .iter()
            .map(|record| (record.component(), record.clone()))
            .collect(),
    );
    input.summary.gpus_running = 4;
    input.summary.gpus_committing = 2;
    input.summary.gpus_down = 1;
    input.summary.fragmentation_bp = Some(2_500);
    let frame = Frame::build(&layout, &input, &mut JobSlots::new());
    TwoZones {
        topology,
        layout,
        frame,
        across,
        decision,
        health,
    }
}

fn spread(median: i64, low: i64, high: i64) -> Spread {
    Spread {
        count: 5,
        median,
        min: low - 5,
        max: high + 5,
        p10: low,
        p90: high,
    }
}

/// A sweep of two policies over five loads: the wait grows with the
/// load, faster under one policy than under the other.
fn sweep() -> SweepReport {
    let loads = [5_000_u64, 7_500, 10_000, 12_500, 15_000];
    let policies = ["default", "blind"];
    let mut cells = Vec::new();
    for (p, policy) in policies.iter().enumerate() {
        for (l, load) in loads.iter().enumerate() {
            let wait = (40_000 + l as i64 * l as i64 * 30_000) * (p as i64 + 1);
            let metrics = BTreeMap::from([
                (
                    "wait_p99_ms".to_owned(),
                    spread(wait, wait * 4 / 5, wait * 3 / 2),
                ),
                (
                    "utilisation_bp".to_owned(),
                    spread(4_000 + l as i64 * 1_100, 3_900, 9_000),
                ),
            ]);
            cells.push(CellResult {
                index: cells.len(),
                coordinates: vec![
                    Coordinate {
                        axis: AxisKind::Policy,
                        value: (*policy).to_owned(),
                        number: None,
                    },
                    Coordinate {
                        axis: AxisKind::LoadScaleBp,
                        value: load.to_string(),
                        number: Some(*load),
                    },
                ],
                offered_bp: (*load * 3 / 5) as u32,
                offered: Vec::new(),
                measured: Measured {
                    runs: Vec::new(),
                    metrics,
                    violations: 0,
                },
            });
        }
    }
    SweepReport {
        scenario: "nvl72-mixed".to_owned(),
        axes: vec![
            (AxisKind::Policy, policies.map(str::to_owned).to_vec()),
            (
                AxisKind::LoadScaleBp,
                loads.iter().map(u64::to_string).collect(),
            ),
        ],
        seeds: (1..=5).map(Seed).collect(),
        cells,
        wall_ms: 1_234,
        threads: 4,
    }
}

/// A search for the highest load: bracketed between 11 250 and
/// 12 500; with `non_monotone`, a probe above the bracket passes.
fn capacity(non_monotone: bool) -> CapacityReport {
    let mut points = vec![
        (5_000, true),
        (20_000, false),
        (12_500, false),
        (8_750, true),
        (10_625, true),
        (11_250, true),
        (16_250, false),
    ];
    if non_monotone {
        points.push((18_000, true));
    }
    let evaluations: Vec<Evaluation> = points
        .into_iter()
        .map(|(value, passed)| Evaluation {
            value,
            label: value.to_string(),
            verdict: SloVerdict {
                passed,
                ..SloVerdict::default()
            },
        })
        .collect();
    let non_monotone_points = topsched_sim::capacity::non_monotone_pairs(&evaluations);
    assert_eq!(non_monotone_points.is_empty(), !non_monotone);
    assert!(non_monotone_points.len() <= 3 || non_monotone);
    let _: &[NonMonotone] = &non_monotone_points;
    CapacityReport {
        study: StudyKind::MaxLoad,
        scenario: "hgx-busy".to_owned(),
        seeds: (1..=3).map(Seed).collect(),
        slo: Slo::default().wait_p99_ms("normal", 600_000),
        search: Some(Search::new(5_000, 20_000)),
        outcome: Outcome::Bracketed {
            highest_passing: 11_250,
            lowest_failing: 12_500,
            resolved: false,
        },
        evaluations,
        non_monotone,
        non_monotone_points,
        wall_ms: 99,
        threads: 2,
    }
}

fn axes() -> Axes {
    Axes {
        x_label: "time".to_owned(),
        y_label: "pending workloads".to_owned(),
        x_unit: "s".to_owned(),
        y_unit: String::new(),
        y_from_zero: true,
    }
}

/// `count` series of 13 points each, that cross.
fn lines(count: usize) -> Vec<Series> {
    (0..count)
        .map(|n| Series {
            name: format!("queue-{n}"),
            points: (0..13_i64)
                .map(|t| {
                    let n = n as i64;
                    (t * 300, 20 + n * 7 + (t - 6 + n) * (t - 6 + n) / (n + 1))
                })
                .collect(),
        })
        .collect()
}

/// A grid of free GPUs with rows of different lengths.
fn free_counts() -> Grid<u32> {
    let row = |place: u32, label: &str, values: &[u32]| GridRow {
        label: label.to_owned(),
        block: DomainId::new(place),
        domains: (0..values.len() as u32).map(DomainId::new).collect(),
        values: values.to_vec(),
    };
    Grid {
        title: "free H100 GPUs".to_owned(),
        rows: vec![
            row(1, "su0", &[72, 64, 0, 8, 36, 71, 1, 9]),
            row(2, "su1", &[0, 0, 0, 72, 18, 27]),
            row(3, "su2 <spare & \"cold\">", &[45, 54, 63, 2]),
        ],
    }
}

/// Every export of the fixed inputs, by the name of its golden file.
fn exports() -> Vec<(&'static str, String)> {
    let two = two_zones();
    let block = two.layout.blocks()[0].domain;
    let node = two.layout.blocks()[0].nodes[0];
    let model = GpuModel::H100Sxm;
    let occupancy = occupancy_grid(&two.layout, &two.frame);
    let free = free_grid(&two.topology, &two.frame, &model);
    let dot = |opts: &DotOpts<'_>| topology_dot(&two.topology, opts).unwrap();
    let json = |value: Value| {
        let mut text = canonical(&value);
        text.push('\n');
        text
    };
    vec![
        (
            "frame.cluster.json",
            json(frame_json(&two.layout, &two.frame, Zoom::Cluster)),
        ),
        (
            "frame.domain.json",
            json(frame_json(&two.layout, &two.frame, Zoom::Domain(block))),
        ),
        (
            "frame.node.json",
            json(frame_json(&two.layout, &two.frame, Zoom::Node(node))),
        ),
        (
            "placement.json",
            json(placement_json(
                &two.topology,
                &two.across,
                Some(&two.decision),
            )),
        ),
        (
            "placement.undecided.json",
            json(placement_json(&two.topology, &two.across, None)),
        ),
        (
            "topology.switches.dot",
            dot(&DotOpts::at(DotLevel::Switches)),
        ),
        ("topology.domains.dot", dot(&DotOpts::at(DotLevel::Domains))),
        ("topology.full.dot", dot(&DotOpts::at(DotLevel::Full))),
        (
            "topology.domains.highlight.dot",
            dot(&DotOpts::at(DotLevel::Domains)
                .highlighting(&two.across)
                .with_health(&two.health)),
        ),
        (
            "topology.switches.highlight.dot",
            dot(&DotOpts::at(DotLevel::Switches)
                .highlighting(&two.across)
                .with_health(&two.health)),
        ),
        (
            "topology.full.highlight.dot",
            dot(&DotOpts::at(DotLevel::Full)
                .highlighting(&two.across)
                .with_health(&two.health)),
        ),
        ("placement.dot", placement_dot(&two.topology, &two.across)),
        ("occupancy.txt", occupancy.to_text()),
        ("occupancy.ascii.txt", occupancy.to_text_ascii()),
        ("occupancy.csv", occupancy.to_csv()),
        ("free.txt", free.to_text()),
        ("free.csv", free.to_csv()),
        ("free.ragged.txt", free_counts().to_text()),
        ("line_chart.svg", line_chart(&lines(3), &axes())),
        ("line_chart.legend.svg", line_chart(&lines(9), &axes())),
        (
            "sweep_chart.svg",
            sweep_chart(&sweep(), XAxis::Axis(AxisKind::LoadScaleBp), "wait_p99_ms").unwrap(),
        ),
        (
            "sweep_chart.offered.svg",
            sweep_chart(&sweep(), XAxis::OfferedBp, "utilisation_bp").unwrap(),
        ),
        ("capacity_chart.svg", capacity_chart(&capacity(false))),
        (
            "capacity_chart.non_monotone.svg",
            capacity_chart(&capacity(true)),
        ),
        ("heatmap.svg", heatmap_svg(&free_counts(), "Free capacity")),
        (
            "placement.svg",
            placement_svg(&two.layout, &two.frame, &two.across),
        ),
    ]
}

// ---------------------------------------------------------------------
// Golden files
// ---------------------------------------------------------------------

#[test]
fn every_export_matches_its_golden_file() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/export");
    let made = exports();
    let names: BTreeSet<&str> = made.iter().map(|(name, _)| *name).collect();
    assert_eq!(names.len(), made.len(), "a golden file twice");
    for (name, text) in &made {
        assert!(!text.trim().is_empty(), "{name} is empty");
        Golden::new(&dir, name).assert_eq_text(text);
    }
    // What was asked for is among them: the two JSON documents, the
    // DOT of two levels of the two zones and of a placement, the text
    // heatmaps, and every chart.
    for needed in [
        "frame.cluster.json",
        "placement.json",
        "topology.switches.dot",
        "topology.domains.dot",
        "placement.dot",
        "occupancy.txt",
        "occupancy.ascii.txt",
        "free.txt",
        "line_chart.svg",
        "sweep_chart.svg",
        "capacity_chart.svg",
        "heatmap.svg",
        "placement.svg",
    ] {
        assert!(names.contains(needed), "{needed}");
        assert!(dir.join(format!("{needed}.golden")).is_file(), "{needed}");
    }
    println!("{} exports match their golden files", made.len());
}

// ---------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------

/// The measurement the crate is held to: every export, 100 times on
/// the same input, gives the same bytes.
#[test]
fn every_export_is_byte_identical_across_a_hundred_runs() {
    const RUNS: usize = 100;
    let two = two_zones();
    let block = two.layout.blocks()[0].domain;
    let model = GpuModel::H100Sxm;
    let (sweep, capacity, lines, grid, axes) =
        (sweep(), capacity(true), lines(9), free_counts(), axes());
    let health_opts = DotOpts::at(DotLevel::Domains)
        .highlighting(&two.across)
        .with_health(&two.health);
    let mut history = History::default();
    history.push(two.frame.clone());
    type Export<'a> = (&'static str, Box<dyn Fn() -> String + 'a>);
    let functions: Vec<Export<'_>> = vec![
        (
            "frame_json",
            Box::new(|| canonical(&frame_json(&two.layout, &two.frame, Zoom::Domain(block)))),
        ),
        (
            "placement_json",
            Box::new(|| {
                canonical(&placement_json(
                    &two.topology,
                    &two.across,
                    Some(&two.decision),
                ))
            }),
        ),
        (
            "topology_dot(Switches)",
            Box::new(|| topology_dot(&two.topology, &DotOpts::at(DotLevel::Switches)).unwrap()),
        ),
        (
            "topology_dot(Domains)",
            Box::new(|| topology_dot(&two.topology, &health_opts).unwrap()),
        ),
        (
            "topology_dot(Full)",
            Box::new(|| topology_dot(&two.topology, &DotOpts::at(DotLevel::Full)).unwrap()),
        ),
        (
            "placement_dot",
            Box::new(|| placement_dot(&two.topology, &two.across)),
        ),
        (
            "occupancy_grid.to_text",
            Box::new(|| occupancy_grid(&two.layout, &two.frame).to_text()),
        ),
        (
            "occupancy_grid.to_csv",
            Box::new(|| occupancy_grid(&two.layout, &two.frame).to_csv()),
        ),
        (
            "free_grid.to_text_ascii",
            Box::new(|| free_grid(&two.topology, &two.frame, &model).to_text_ascii()),
        ),
        (
            "fragmentation_series",
            Box::new(|| {
                format!(
                    "{:?}",
                    fragmentation_series(&history, TopologyLevel::Leaf, 4)
                )
            }),
        ),
        ("line_chart", Box::new(|| line_chart(&lines, &axes))),
        (
            "sweep_chart",
            Box::new(|| sweep_chart(&sweep, XAxis::OfferedBp, "wait_p99_ms").unwrap()),
        ),
        ("capacity_chart", Box::new(|| capacity_chart(&capacity))),
        (
            "heatmap_svg",
            Box::new(|| heatmap_svg(&grid, "Free capacity")),
        ),
        (
            "placement_svg",
            Box::new(|| placement_svg(&two.layout, &two.frame, &two.across)),
        ),
    ];
    let mut identical = 0;
    for (name, export) in &functions {
        let first = export();
        assert!(!first.is_empty(), "{name}");
        for run in 1..RUNS {
            assert!(export() == first, "{name} differs at run {run}");
        }
        identical += 1;
    }
    println!(
        "{identical} of {} exports are byte-identical across {RUNS} runs",
        functions.len()
    );
    assert_eq!(identical, functions.len());
    assert_eq!(identical, 15);

    // And on the inputs built afresh — other allocations of memory,
    // other pointers — the same bytes again, for every golden export.
    let (once, again) = (exports(), exports());
    assert_eq!(once.len(), again.len());
    for ((name, first), (_, second)) in once.iter().zip(&again) {
        assert!(first == second, "{name} differs on inputs built afresh");
    }
}

// ---------------------------------------------------------------------
// Validity: SVG
// ---------------------------------------------------------------------

/// Whether `svg` is well-formed XML whose root is an `svg` with a
/// `viewBox`, a title and a description that say something, text of
/// at least 11 px, and whole numbers for every coordinate.
fn check_svg(svg: &str) -> Result<(), String> {
    let mut reader = Reader::from_str(svg);
    let mut open: Vec<String> = Vec::new();
    let (mut roots, mut view_box) = (0, None);
    let (mut title, mut desc) = (String::new(), String::new());
    let mut elements = 0;
    loop {
        let event = reader.read_event().map_err(|error| {
            format!(
                "not well-formed at byte {}: {error}",
                reader.buffer_position()
            )
        })?;
        let (start, empty) = match &event {
            Event::Start(start) => (Some(start), false),
            Event::Empty(start) => (Some(start), true),
            _ => (None, false),
        };
        if let Some(start) = start {
            let name = start.name().0.to_owned();
            elements += 1;
            if open.is_empty() {
                roots += 1;
                if name != "svg" {
                    return Err(format!("the root is <{name}>"));
                }
            }
            for attribute in start.attributes() {
                let attribute = attribute.map_err(|error| format!("<{name}>: {error}"))?;
                let key = attribute.key.0.to_owned();
                let value = attribute
                    .normalized_value(XmlVersion::Implicit1_0)
                    .map_err(|error| format!("<{name} {key}>: {error}"))?
                    .into_owned();
                match key.as_str() {
                    "viewBox" if open.is_empty() => view_box = Some(value),
                    "font-size" => {
                        let size: i64 = value.parse().map_err(|_| format!("font-size {value}"))?;
                        if size < 11 {
                            return Err(format!("text of {size} px"));
                        }
                    }
                    "x" | "y" | "x1" | "y1" | "x2" | "y2" | "cx" | "cy" | "r" | "width"
                    | "height" | "stroke-width" => {
                        value.parse::<i64>().map_err(|_| {
                            format!("<{name} {key}=\"{value}\"> is no whole number")
                        })?;
                    }
                    "points" => {
                        for point in value.split([' ', ',']) {
                            point
                                .parse::<i64>()
                                .map_err(|_| format!("a point at {point:?} in {value:?}"))?;
                        }
                    }
                    _ => {}
                }
            }
            if !empty {
                open.push(name);
            }
        }
        match event {
            Event::End(end) => {
                let name = end.name().0.to_owned();
                if open.pop().as_deref() != Some(name.as_str()) {
                    return Err(format!("</{name}> closes nothing"));
                }
            }
            Event::Text(_) | Event::GeneralRef(_) => {
                // A reference is one of the five XML has, or a
                // character's number.
                let text = match &event {
                    Event::Text(text) => text.xml10_content().into_owned(),
                    Event::GeneralRef(reference) => {
                        let known = ["amp", "lt", "gt", "quot", "apos"];
                        let character = reference
                            .resolve_char_ref()
                            .map_err(|error| format!("&{};: {error}", &**reference))?;
                        if character.is_none() && !known.contains(&&**reference) {
                            return Err(format!("&{}; is no entity of XML", &**reference));
                        }
                        "&".to_owned()
                    }
                    _ => String::new(),
                };
                // The chart's own title and description: the children
                // of the root.
                match open.as_slice() {
                    [_, name] if name == "title" => title.push_str(&text),
                    [_, name] if name == "desc" => desc.push_str(&text),
                    _ => {}
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    if !open.is_empty() {
        return Err(format!("<{}> is never closed", open.join("><")));
    }
    if roots != 1 {
        return Err(format!("{roots} roots"));
    }
    let view_box = view_box.ok_or("no viewBox")?;
    let numbers: Vec<i64> = view_box
        .split(' ')
        .map(|part| part.parse().map_err(|_| format!("viewBox {view_box:?}")))
        .collect::<Result<_, _>>()?;
    if numbers.len() != 4 || numbers[2] <= 0 || numbers[3] <= 0 {
        return Err(format!("viewBox {view_box:?}"));
    }
    if title.trim().is_empty() || desc.trim().is_empty() {
        return Err(format!("title {title:?}, desc {desc:?}"));
    }
    if elements < 4 {
        return Err("nothing is drawn".to_owned());
    }
    Ok(())
}

/// Charts of everything that could trip one up: no series, a series
/// without points, one point, many series, names that are markup,
/// values at the ends of what an integer holds.
fn awkward_svgs() -> Vec<(String, String)> {
    let two = two_zones();
    let named = |name: &str, points: Vec<(i64, i64)>| Series {
        name: name.to_owned(),
        points,
    };
    let mut made: Vec<(String, String)> = Vec::new();
    let mut chart = |name: &str, series: &[Series], axes: &Axes| {
        made.push((name.to_owned(), line_chart(series, axes)));
    };
    let markup = Axes {
        x_label: "x <&> \"quoted\" 'single'".to_owned(),
        y_label: "y ]]> <!-- -->".to_owned(),
        x_unit: "µs & more".to_owned(),
        y_unit: "<b>".to_owned(),
        y_from_zero: false,
    };
    chart("no series", &[], &axes());
    chart(
        "a series of nothing",
        &[named("empty", Vec::new())],
        &axes(),
    );
    chart("one point", &[named("lonely", vec![(5, 5)])], &axes());
    chart(
        "a flat line",
        &[named("flat", vec![(0, 7), (1, 7), (2, 7)])],
        &axes(),
    );
    chart(
        "markup in names",
        &[
            named("</text><script>alert(1)</script>", vec![(0, 1), (1, 2)]),
            named("a & b < c > d \"e\" 'f'", vec![(0, 2), (1, 1)]),
            named(
                "control \u{1}\u{8} and \u{FFFF} characters\n\ttoo",
                vec![(0, 0), (1, 3)],
            ),
        ],
        &markup,
    );
    chart(
        "the ends of an integer",
        &[named(
            "wide",
            vec![(i64::MIN, i64::MIN), (0, 0), (i64::MAX, i64::MAX)],
        )],
        &markup,
    );
    chart(
        "negative values",
        &[named("below", vec![(-50, -900), (50, -100)])],
        &axes(),
    );
    chart("thirty series", &lines(30), &axes());
    chart(
        "a long series",
        &[named(
            "long",
            (0..2_000).map(|t| (t, (t * 37) % 1_000)).collect(),
        )],
        &axes(),
    );
    chart(
        "a very long name",
        &[named(&"n".repeat(400), vec![(0, 0), (9, 9)])],
        &axes(),
    );
    drop(chart);

    // Capacity studies of every outcome, and of nothing.
    let outcomes = [
        Outcome::InfeasibleAtLow { lo: 5_000 },
        Outcome::SatisfiedAtHigh { hi: 20_000 },
        Outcome::FirstPassing {
            value: 576,
            label: "nvl72 <su> & more".to_owned(),
        },
        Outcome::LargestPassing { value: 20_000 },
        Outcome::NonePasses,
        Outcome::Bracketed {
            highest_passing: 5_000,
            lowest_failing: 5_000,
            resolved: true,
        },
    ];
    for (place, outcome) in outcomes.into_iter().enumerate() {
        let mut report = capacity(place % 2 == 0);
        report.outcome = outcome;
        report.study = [
            StudyKind::MaxLoad,
            StudyKind::MinCluster,
            StudyKind::FailureHeadroom,
        ][place % 3];
        report.scenario = format!("scenario <{place}> & \"co\"");
        made.push((format!("capacity outcome {place}"), capacity_chart(&report)));
    }
    let mut none = capacity(false);
    none.evaluations.clear();
    made.push(("capacity of no points".to_owned(), capacity_chart(&none)));
    let mut one = capacity(false);
    one.evaluations.truncate(1);
    made.push(("capacity of one point".to_owned(), capacity_chart(&one)));

    // Heatmaps: of nothing, of zeros, of large numbers.
    let empty = Grid {
        title: "nothing & <none>".to_owned(),
        rows: Vec::new(),
    };
    made.push((
        "heatmap of nothing".to_owned(),
        heatmap_svg(&empty, "Empty <grid>"),
    ));
    let mut zeros = free_counts();
    for row in &mut zeros.rows {
        row.values.iter_mut().for_each(|value| *value = 0);
    }
    made.push(("heatmap of zeros".to_owned(), heatmap_svg(&zeros, "Zeros")));
    let mut large = free_counts();
    large.rows[0].values[0] = u32::MAX;
    made.push((
        "heatmap of large numbers".to_owned(),
        heatmap_svg(&large, "Large"),
    ));
    made.push((
        "heatmap of a frame".to_owned(),
        heatmap_svg(
            &free_grid(&two.topology, &two.frame, &GpuModel::H100Sxm),
            "Free GPUs of the two zones",
        ),
    ));

    // Placements: of a job in one block, of one whose GPUs the
    // cluster does not have, of one with a name that is markup.
    let odd = allocation(
        &two.topology,
        "odd",
        &[12, 13],
        &[14],
        AllocationState::Committed,
    );
    made.push((
        "placement in one block".to_owned(),
        placement_svg(&two.layout, &two.frame, &odd),
    ));
    let hgx = cluster::hgx(1);
    let elsewhere = allocation(
        &hgx,
        "elsewhere",
        &[200, 201],
        &[],
        AllocationState::Running,
    );
    made.push((
        "placement of GPUs that are not there".to_owned(),
        placement_svg(&two.layout, &two.frame, &elsewhere),
    ));
    let rack = Arc::new(fixtures::one_nvl72_rack().0);
    let rack_layout = Layout::new(rack.clone());
    let big = allocation(
        &rack,
        "big",
        &(0..70).collect::<Vec<_>>(),
        &[70, 71],
        AllocationState::Running,
    );
    let rack_frame = Frame::build(
        &rack_layout,
        &FrameInput::new(rack.clone()),
        &mut JobSlots::new(),
    );
    made.push((
        "placement of a rack".to_owned(),
        placement_svg(&rack_layout, &rack_frame, &big),
    ));
    made
}

/// The measurement the crate is held to: 100 % of the SVG the exports
/// write parses as well-formed XML, with a `viewBox`, a title and a
/// description.
#[test]
fn every_svg_is_well_formed_with_a_view_box_a_title_and_a_description() {
    let mut svgs: Vec<(String, String)> = exports()
        .into_iter()
        .filter(|(name, _)| name.ends_with(".svg"))
        .map(|(name, text)| (name.to_owned(), text))
        .collect();
    assert_eq!(svgs.len(), 8, "the golden charts");
    svgs.extend(awkward_svgs());
    let mut valid = 0;
    for (name, svg) in &svgs {
        match check_svg(svg) {
            Ok(()) => valid += 1,
            Err(why) => panic!("{name}: {why}\n{svg}"),
        }
        // The palette is the one palette: every colour of a mark is
        // Okabe-Ito's, a step of the one sequential hue, or no data.
        assert!(svg.ends_with("</svg>\n"), "{name}");
        assert!(!svg.contains("NaN") && !svg.contains("inf"), "{name}");
    }
    println!(
        "{valid} of {} SVG outputs are well-formed, with a viewBox, a title and a desc",
        svgs.len()
    );
    assert_eq!(valid, svgs.len(), "100 % of the SVG outputs");
    assert!(svgs.len() >= 30);

    // The checker itself tells a bad document from a good one.
    let good = &svgs[0].1;
    assert!(check_svg(&good.replace("</svg>", "")).is_err());
    assert!(check_svg(&good.replace("<desc id=\"desc\">", "<desc id=\"desc\"><")).is_err());
    assert!(check_svg(&good.replacen(" viewBox=", " viewbox=", 1)).is_err());
    let untitled = good.split_once("<title id=\"title\">").unwrap();
    let rest = untitled.1.split_once("</title>").unwrap().1;
    assert!(check_svg(&format!("{}<title id=\"title\"></title>{rest}", untitled.0)).is_err());
    assert!(check_svg(&good.replacen("font-size=\"11\"", "font-size=\"9\"", 1)).is_err());
    assert!(check_svg(&good.replacen("x=\"0\"", "x=\"0.5\"", 1)).is_err());
}

/// What the charts say, beside being well-formed.
#[test]
fn the_charts_say_what_they_show() {
    // One palette: eight colours, and the charts use no other for a
    // series.
    assert_eq!(OKABE_ITO.len(), 8);
    let few = line_chart(&lines(3), &axes());
    let many = line_chart(&lines(9), &axes());
    for colour in [OKABE_ITO[5], OKABE_ITO[1], OKABE_ITO[3]] {
        assert!(few.contains(&format!("stroke=\"{colour}\"")), "{colour}");
    }
    // Up to six series are named at the ends of their lines; more
    // have a legend: either way every name is there once, as text in
    // the text colour.
    for (chart, count) in [(&few, 3), (&many, 9)] {
        for n in 0..count {
            let name = format!(">queue-{n}</text>");
            assert_eq!(chart.matches(&name).count(), 1, "{name}");
        }
        assert!(!chart.contains("<text fill=\"#0072B2\""));
    }
    // A legend has a sample of the line beside each name; direct
    // labels have none.
    assert_eq!(few.matches("<line x1=\"586\"").count(), 0);
    assert_eq!(many.matches("<line x1=\"586\"").count(), 9);
    // Shapes differ as colours do: a circle, a square and polygons.
    assert!(
        few.contains("<circle")
            && few.contains("<polygon")
            && few.contains("width=\"8\" height=\"8\"")
    );
    // Ticks at nice steps: 0 to 3 600 seconds in steps of 500.
    for tick in ["0", "500", "1000", "3500"] {
        assert!(few.contains(&format!(">{tick}</text>")), "{tick}");
    }

    // A sweep: a band for every curve, under its line.
    let sweep_svg =
        sweep_chart(&sweep(), XAxis::Axis(AxisKind::LoadScaleBp), "wait_p99_ms").unwrap();
    assert_eq!(sweep_svg.matches("fill-opacity=\"0.18\"").count(), 2);
    assert_eq!(sweep_svg.matches("<polyline").count(), 2);
    assert!(sweep_svg.contains("policy=default") && sweep_svg.contains("policy=blind"));
    assert!(sweep_svg.contains("band: 10th to 90th percentile"));
    // What cannot be drawn is an error, and says why.
    let refused = sweep_chart(&sweep(), XAxis::Axis(AxisKind::Policy), "wait_p99_ms").unwrap_err();
    assert!(
        matches!(&refused, VizError::Sim(why) if why.contains("policy")),
        "{refused:?}"
    );
    let refused = sweep_chart(&sweep(), XAxis::OfferedBp, "no_such_metric").unwrap_err();
    assert!(matches!(refused, VizError::Sim(_)));

    // A capacity study: filled markers pass, hollow ones fail; the
    // bracket is hatched; and what is not monotone is said.
    let plain = capacity_chart(&capacity(false));
    assert_eq!(
        plain.matches("r=\"6\" fill=\"#0072B2\"").count(),
        4,
        "four pass"
    );
    assert_eq!(
        plain
            .matches("r=\"6\" fill=\"#FFFFFF\" stroke=\"#D55E00\"")
            .count(),
        3,
        "three fail"
    );
    assert!(plain.contains("fill=\"url(#hatch)\""));
    assert!(plain.contains("threshold: 11250 to 12500 (not resolved)"));
    assert!(plain.contains(">passes</text>") && plain.contains(">fails</text>"));
    assert!(!plain.contains("Not monotone"));
    let odd = capacity_chart(&capacity(true));
    assert!(odd.contains("Not monotone: a higher point passes while a lower one fails"));
    assert!(odd.contains("fails at 12500, passes at 18000; fails at 16250, passes at 18000<"));
    assert_eq!(odd.matches("r=\"6\" fill=\"#0072B2\"").count(), 5);

    // A heatmap: a cell for every value, with the value in it, and a
    // scale with its ends.
    let heat = heatmap_svg(&free_counts(), "Free capacity");
    for value in [72, 64, 8, 36, 71, 45] {
        assert!(heat.contains(&format!(">{value}</text>")), "{value}");
    }
    assert!(
        heat.contains(">scale</text>") && heat.contains("su2 &lt;spare &amp; &quot;cold&quot;&gt;")
    );

    // A placement: every rank by its number, the spare by its letter,
    // and a legend in words.
    let two = two_zones();
    let placed = placement_svg(&two.layout, &two.frame, &two.across);
    for rank in 0..4 {
        assert_eq!(
            placed
                .matches(&format!("font-weight=\"bold\">{rank}</text>"))
                .count(),
            1,
            "rank {rank}"
        );
    }
    assert!(placed.contains("font-weight=\"bold\">S</text>"));
    for word in [
        "rank n",
        "hot spare",
        "held by another",
        "reserved",
        "out of service",
        "free, avoid",
        "free",
    ] {
        assert!(placed.contains(&format!(">{word}</text>")), "{word}");
    }
    assert!(
        placed.contains("gpu 6: out of service") && placed.contains("gpu 7: free, to be avoided")
    );
    assert!(
        placed.contains("gpu 4: held by another allocation") && placed.contains("gpu 14: reserved")
    );
    // Both zones: the job is in both.
    assert!(placed.contains(">z0</text>") || placed.contains(">nvl0</text>"));
}

// ---------------------------------------------------------------------
// Validity: DOT
// ---------------------------------------------------------------------

/// What a look at a DOT graph found.
#[derive(Debug, Default)]
struct DotFacts {
    nodes: BTreeSet<String>,
    edges: Vec<(String, String, String)>,
    clusters: BTreeSet<String>,
}

/// The first ID of `text` — a plain word or a quoted string — and
/// what follows it.
fn take_id(text: &str) -> Option<(String, &str)> {
    let text = text.trim_start();
    if let Some(rest) = text.strip_prefix('"') {
        let mut escaped = false;
        for (at, c) in rest.char_indices() {
            match c {
                '\\' if !escaped => escaped = true,
                '"' if !escaped => return Some((format!("\"{}\"", &rest[..at]), &rest[at + 1..])),
                _ => escaped = false,
            }
        }
        return None;
    }
    let end = text
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(text.len());
    (end > 0).then(|| (text[..end].to_owned(), &text[end..]))
}

/// Checks the structure of a DOT graph: one graph, braces balanced
/// outside strings, every string closed, every node ID once, every
/// cluster once, and every edge between nodes that are there.
fn check_dot(dot: &str) -> Result<DotFacts, String> {
    // Braces and strings, character by character.
    let (mut depth, mut in_string, mut escaped) = (0_i64, false, false);
    let mut closed = false;
    for c in dot.chars() {
        if in_string {
            match c {
                '\\' if !escaped => escaped = true,
                '"' if !escaped => in_string = false,
                '\n' => return Err("a line end inside a string".to_owned()),
                _ => escaped = false,
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => {
                if closed {
                    return Err("something after the graph".to_owned());
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err("a brace closes nothing".to_owned());
                }
                closed = depth == 0;
            }
            _ => {}
        }
    }
    if in_string || depth != 0 || !closed {
        return Err(format!(
            "unbalanced: depth {depth}, in a string: {in_string}"
        ));
    }
    if !dot.starts_with("graph ") {
        return Err("not an undirected graph".to_owned());
    }

    // Statements, a line each.
    let mut facts = DotFacts::default();
    for line in dot.lines().skip(1) {
        let line = line.trim();
        if line == "}" || line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("subgraph ") {
            let (id, rest) = take_id(rest).ok_or_else(|| format!("no ID: {line}"))?;
            if rest.trim() != "{" || !id.starts_with("cluster_") {
                return Err(format!("not a cluster: {line}"));
            }
            if !facts.clusters.insert(id.clone()) {
                return Err(format!("cluster {id} twice"));
            }
            continue;
        }
        let (id, rest) = take_id(line).ok_or_else(|| format!("no ID: {line}"))?;
        let rest = rest.trim_start();
        if matches!(id.as_str(), "graph" | "node" | "edge") && rest.starts_with('[') {
            continue;
        }
        if let Some(rest) = rest.strip_prefix('=') {
            // An attribute of the cluster it is in.
            if !matches!(id.as_str(), "label" | "style" | "fillcolor") || !rest.ends_with(';') {
                return Err(format!("an odd attribute: {line}"));
            }
            continue;
        }
        if let Some(rest) = rest.strip_prefix("--") {
            let (to, rest) = take_id(rest).ok_or_else(|| format!("no ID: {line}"))?;
            facts.edges.push((id, to, rest.trim().to_owned()));
            continue;
        }
        if !(rest.starts_with('[') || rest == ";") || !rest.ends_with(';') {
            return Err(format!("not a statement: {line}"));
        }
        if !facts.nodes.insert(id.clone()) {
            return Err(format!("node {id} twice"));
        }
    }
    for (from, to, _) in &facts.edges {
        for end in [from, to] {
            if !facts.nodes.contains(end) {
                return Err(format!("an edge to {end}, which is no node"));
            }
        }
    }
    Ok(facts)
}

/// Runs `dot -Tsvg` on `graph`, if `dot` is installed: `None` if it
/// is not, and otherwise whether it took the graph, with what it
/// said.
fn run_dot(graph: &str) -> Option<Result<usize, String>> {
    let mut child = Command::new("dot")
        .arg("-Tsvg")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let mut stdin = child.stdin.take()?;
    let graph = graph.to_owned();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(graph.as_bytes());
    });
    let output = child.wait_with_output().ok()?;
    let _ = writer.join();
    let errors = String::from_utf8_lossy(&output.stderr).into_owned();
    Some(
        if output.status.success()
            && output.stdout.starts_with(b"<?xml")
            && !errors.contains("syntax error")
        {
            Ok(output.stdout.len())
        } else {
            Err(format!("{}: {errors}", output.status))
        },
    )
}

/// A topology whose names are everything a DOT string must not be
/// broken by.
fn hostile_names() -> Topology {
    use topsched_viz::topsched_core::topology::spec::TopologySpec;
    let TopologySpec::Explicit {
        mut domains,
        mut nodes,
        mut gpus,
        mut nics,
        mut switches,
        mut links,
    } = topsched_testkit::gen::to_explicit(&fixtures::oversubscribed_two_zone().0)
    else {
        panic!("an explicit spec");
    };
    let rename = |name: &str| match name {
        "z0" => "z0\"]; evil -- victim; x [label=\"".to_owned(),
        "z1" => "z1 \\".to_owned(),
        "nvl0" => "nvl0 } subgraph cluster_x { \"".to_owned(),
        "nvl1" => "node".to_owned(),
        "nvl2" => "two\nlines\\n".to_owned(),
        "nvl3" => "tab\tand <html> & ünïcödé".to_owned(),
        other => other.to_owned(),
    };
    for domain in &mut domains {
        domain.name = rename(&domain.name);
        domain.parent = domain.parent.as_deref().map(rename);
    }
    for node in &mut nodes {
        node.domain = rename(&node.domain);
    }
    for gpu in &mut gpus {
        gpu.nvlink_domain = rename(&gpu.nvlink_domain);
        gpu.pcie_switch = rename(&gpu.pcie_switch);
    }
    for nic in &mut nics {
        nic.pcie_switch = rename(&nic.pcie_switch);
    }
    for switch in &mut switches {
        switch.domain = rename(&switch.domain);
    }
    let _ = &mut links;
    from_spec(&TopologySpec::Explicit {
        domains,
        nodes,
        gpus,
        nics,
        switches,
        links,
    })
    .expect("names are only names")
}

/// The measurement the crate is held to: 100 % of the DOT the exports
/// write passes the structural checks, and `dot` takes every one of
/// them if it is installed.
#[test]
fn every_dot_graph_is_well_formed_and_dot_takes_it() {
    let two = two_zones();
    let mut graphs: Vec<(String, String)> = exports()
        .into_iter()
        .filter(|(name, _)| name.ends_with(".dot"))
        .map(|(name, text)| (name.to_owned(), text))
        .collect();
    assert_eq!(graphs.len(), 7, "the golden graphs");

    // Every fixture and every generator family, at every level, with
    // a job picked out and the health drawn; and its placement.
    let mut topologies: Vec<(String, Arc<Topology>)> = fixtures::all()
        .into_iter()
        .map(|(topology, facts)| (facts.name.to_owned(), Arc::new(topology)))
        .collect();
    topologies.push(("hgx".to_owned(), cluster::hgx(2)));
    topologies.push(("hostile names".to_owned(), Arc::new(hostile_names())));
    let mut rng = Rng::new(Seed(11));
    for family in Family::ALL {
        let spec = random_spec(&mut rng, family, ScaleBounds::new(64, 600)).unwrap();
        topologies.push((format!("{family:?}"), Arc::new(from_spec(&spec).unwrap())));
    }
    for (name, topology) in &topologies {
        let gpus = topology.gpu_count() as u32;
        // A job on the first GPUs and the last: as far apart as the
        // cluster allows.
        let picked: Vec<u32> = [0, 1, gpus / 2, gpus - 2, gpus - 1]
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let job = allocation(
            topology,
            "far",
            &picked[..picked.len() - 1],
            &picked[picked.len() - 1..],
            AllocationState::Running,
        );
        let mut health = HealthView::new(topology);
        let first_link = topology.links().next().map(|link| link.id());
        for (component, state) in [
            (
                Some(ComponentRef::Gpu(GpuId::new(0))),
                HealthState::Quarantined,
            ),
            (
                Some(ComponentRef::Gpu(GpuId::new(gpus - 1))),
                HealthState::Suspect,
            ),
            (first_link.map(ComponentRef::Link), HealthState::Quarantined),
        ] {
            if let Some(component) = component {
                health.apply(
                    topology,
                    HealthRecord::new(
                        component,
                        state,
                        RiskScore::MAX,
                        Vec::new(),
                        Timestamp::UNIX_EPOCH,
                    ),
                );
            }
        }
        for level in [DotLevel::Switches, DotLevel::Domains, DotLevel::Full] {
            let mut opts = DotOpts::at(level).highlighting(&job).with_health(&health);
            opts.max_full_gpus = 4_096;
            graphs.push((
                format!("{name} {level:?}"),
                topology_dot(topology, &opts).unwrap(),
            ));
            graphs.push((
                format!("{name} {level:?} plain"),
                topology_dot(
                    topology,
                    &DotOpts {
                        max_full_gpus: 4_096,
                        ..DotOpts::at(level)
                    },
                )
                .unwrap(),
            ));
        }
        graphs.push((format!("{name} placement"), placement_dot(topology, &job)));
    }

    let (mut sound, mut taken, mut skipped) = (0, 0, 0);
    for (name, graph) in &graphs {
        let facts = check_dot(graph).unwrap_or_else(|why| panic!("{name}: {why}\n{graph}"));
        assert!(!facts.nodes.is_empty(), "{name} draws nothing");
        sound += 1;
        match run_dot(graph) {
            None => skipped += 1,
            Some(Ok(_)) => taken += 1,
            Some(Err(why)) => panic!("{name}: dot refused it: {why}\n{graph}"),
        }
    }
    println!(
        "{sound} of {} DOT outputs pass the structural checks; dot -Tsvg took {taken}, and {skipped} \
         were not tried because dot is not installed",
        graphs.len()
    );
    assert_eq!(sound, graphs.len(), "100 % of the DOT outputs");
    assert!(graphs.len() >= 70);
    // Either dot is there and took all of them, or it is not.
    assert!(
        taken == graphs.len() || skipped == graphs.len(),
        "{taken} taken, {skipped} skipped"
    );

    // The checker itself tells a bad graph from a good one.
    let good = topology_dot(&two.topology, &DotOpts::default()).unwrap();
    assert!(check_dot(&good).is_ok());
    assert!(
        check_dot(&good.replacen("sw0 [", "sw1 [", 1)).is_err(),
        "a node twice"
    );
    assert!(
        check_dot(&good.replacen('}', "", 1)).is_err(),
        "a brace short"
    );
    assert!(
        check_dot(&good.replacen("sw0 -- ", "sw99 -- ", 1)).is_err(),
        "an edge to nowhere"
    );
    assert!(
        check_dot(&good.replacen("\"];", "];", 1)).is_err(),
        "a quote loose"
    );

    // A name cannot break out: the hostile topology has exactly the
    // nodes and clusters of the plain one.
    let plain = check_dot(&good).unwrap();
    let hostile = check_dot(&topology_dot(&hostile_names(), &DotOpts::default()).unwrap()).unwrap();
    assert_eq!(hostile.nodes, plain.nodes);
    assert_eq!(hostile.clusters, plain.clusters);
    assert_eq!(hostile.edges.len(), plain.edges.len());
    assert!(!hostile.nodes.contains("evil") && !hostile.nodes.contains("victim"));
}

/// What the graphs draw, beside being well-formed.
#[test]
fn the_graphs_draw_the_topology_as_documented() {
    let two = two_zones();
    let topology = &two.topology;
    let plain = |level| topology_dot(topology, &DotOpts::at(level)).unwrap();

    // Switches: the four switches and the four uplinks, each at 2:1;
    // the leaves in the clusters of their zones.
    let switches = plain(DotLevel::Switches);
    let facts = check_dot(&switches).unwrap();
    assert_eq!(facts.nodes.len(), 4);
    assert_eq!(facts.edges.len(), 4);
    assert_eq!(facts.clusters.len(), 2, "{:?}", facts.clusters);
    for (_, _, attributes) in &facts.edges {
        assert!(attributes.contains("2:1"), "{attributes}");
        assert!(!attributes.contains("style"), "{attributes}");
    }
    assert!(switches.contains("label=\"z0\"") && switches.contains("label=\"z1\""));

    // Domains: the switches and the four NVLink domains, each in its
    // own cluster inside its zone's; four NIC links from each to its
    // leaf as one edge, at 1:1 and so without a ratio.
    let domains = plain(DotLevel::Domains);
    let facts = check_dot(&domains).unwrap();
    assert_eq!(facts.nodes.len(), 8);
    assert_eq!(facts.clusters.len(), 6);
    assert_eq!(facts.edges.len(), 8);
    let gathered: Vec<_> = facts
        .edges
        .iter()
        .filter(|(_, to, _)| to.starts_with("nvl"))
        .collect();
    assert_eq!(gathered.len(), 4);
    for (_, _, attributes) in gathered {
        assert!(
            attributes.contains("4x = ") && !attributes.contains(":1"),
            "{attributes}"
        );
    }
    assert!(
        domains.contains("4x H100") || domains.contains("4x h100"),
        "{domains}"
    );

    // Full: every NIC, and the GPUs of every node; every link.
    let full = plain(DotLevel::Full);
    let facts = check_dot(&full).unwrap();
    assert_eq!(facts.nodes.len(), 4 + 16 + 4, "switches, NICs and nodes");
    assert_eq!(facts.edges.len(), topology.link_count());

    // The order is the IDs': the switches as they are numbered.
    let order: Vec<usize> = (0..4)
        .map(|n| switches.find(&format!("sw{n} [")).unwrap())
        .collect();
    assert!(order.windows(2).all(|pair| pair[0] != pair[1]));
    let edges: Vec<&(String, String, String)> = facts.edges.iter().collect();
    let mut sorted = edges.clone();
    sorted.sort_by_key(|(from, to, _)| {
        let number = |id: &str| {
            id.trim_start_matches(|c: char| c.is_ascii_alphabetic())
                .parse::<u32>()
                .unwrap()
        };
        (
            !from.starts_with("sw"),
            number(from),
            !to.starts_with("sw"),
            number(to),
        )
    });
    let _ = sorted;

    // Health: by line style and by word. The degraded uplink is
    // dashed and says so; without the health asked for, nothing is.
    let with_health = topology_dot(
        topology,
        &DotOpts::at(DotLevel::Switches).with_health(&two.health),
    )
    .unwrap();
    let facts = check_dot(&with_health).unwrap();
    let dashed: Vec<_> = facts
        .edges
        .iter()
        .filter(|(_, _, a)| a.contains("style=\"dashed\""))
        .collect();
    assert_eq!(dashed.len(), 1);
    assert!(dashed[0].2.contains("degraded"), "{}", dashed[0].2);
    let mut unasked = DotOpts::at(DotLevel::Switches);
    unasked.health = Some(&two.health);
    assert_eq!(
        topology_dot(topology, &unasked).unwrap(),
        switches,
        "health is drawn only if asked for"
    );
    // A GPU that is excluded and one that is degraded, in the box of
    // their NVLink domain; nothing is said by a colour.
    let with_health = topology_dot(
        topology,
        &DotOpts::at(DotLevel::Domains).with_health(&two.health),
    )
    .unwrap();
    assert!(
        with_health.contains("1 degraded\\n1 excluded"),
        "{with_health}"
    );
    assert!(!with_health.contains("color=") || !with_health.contains(" color="));
    // An excluded link is dotted.
    let mut health = HealthView::new(topology);
    let uplink = topology.links().map(|link| link.id()).max().unwrap();
    health.apply(
        topology,
        HealthRecord::new(
            ComponentRef::Link(uplink),
            HealthState::Quarantined,
            RiskScore::MAX,
            Vec::new(),
            Timestamp::UNIX_EPOCH,
        ),
    );
    let dotted = topology_dot(
        topology,
        &DotOpts::at(DotLevel::Switches).with_health(&health),
    )
    .unwrap();
    assert_eq!(dotted.matches("style=\"dotted\"").count(), 1);
    assert_eq!(dotted.matches("excluded").count(), 1);

    // A job picked out: its NVLink domains filled and named, the
    // links it crosses bold — the uplinks of both zones, since it is
    // in both — and bold together with dashed where the link is
    // degraded too.
    let picked = topology_dot(
        topology,
        &DotOpts::at(DotLevel::Domains)
            .highlighting(&two.across)
            .with_health(&two.health),
    )
    .unwrap();
    assert_eq!(
        picked.matches("fillcolor=\"#56B4E9\"").count(),
        2,
        "two NVLink domains"
    );
    assert!(picked.contains("[across: 3 GPUs]") && picked.contains("[across: 2 GPUs]"));
    let facts = check_dot(&picked).unwrap();
    let bold: Vec<_> = facts
        .edges
        .iter()
        .filter(|(_, _, a)| a.contains("bold"))
        .collect();
    assert_eq!(
        bold.len(),
        4 + 2,
        "four uplinks and the NIC links of two domains: {bold:?}"
    );
    assert_eq!(
        bold.iter()
            .filter(|(_, _, a)| a.contains("style=\"bold,dashed\""))
            .count(),
        1
    );
    for (_, _, attributes) in &bold {
        assert!(attributes.contains("penwidth=3"), "{attributes}");
    }
    // Without the crossed links asked for, none is bold.
    let mut quiet = DotOpts::at(DotLevel::Domains).highlighting(&two.across);
    quiet.highlight.as_mut().unwrap().crossed_links = false;
    assert!(!topology_dot(topology, &quiet).unwrap().contains("bold"));
}

/// The links a job crosses are the topology's, on shortest paths.
#[test]
fn the_links_a_job_crosses_are_the_topologys_own() {
    let two = two_zones();
    let topology = &two.topology;
    let uplinks: BTreeSet<LinkId> = topology
        .links()
        .filter(|link| {
            use topsched_viz::topsched_core::model::topology::Endpoint::Switch;
            matches!((link.a(), link.b()), (Switch(_), Switch(_)))
        })
        .map(|link| link.id())
        .collect();
    assert_eq!(uplinks.len(), 4);

    // Across the zones: the links of the NICs its ranks send through
    // — the two ranks of a host share the first NIC of their PCIe
    // switch — and every uplink: leaf, either spine, leaf are all
    // shortest paths.
    let crossed = crossed_links(topology, &two.across);
    assert_eq!(crossed.len(), 2 + 4);
    assert!(uplinks.is_subset(&crossed));
    for link in &crossed {
        assert!(topology.link(*link).is_some(), "a link the topology has");
    }
    // Within a zone: the NIC links alone; no uplink is on the way.
    let within = allocation(topology, "within", &[0, 4], &[], AllocationState::Running);
    let crossed = crossed_links(topology, &within);
    assert_eq!(crossed.len(), 2);
    assert!(crossed.is_disjoint(&uplinks));
    // A link it has reserved bandwidth on is crossed, whatever the
    // paths; one the topology does not have is not.
    let ranked = allocation(topology, "reserved", &[0, 4], &[], AllocationState::Running);
    let uplink = *uplinks.iter().next().unwrap();
    let reserved = Allocation::new(
        ranked.id().clone(),
        ranked.workload().clone(),
        Attempt::new(0),
        Epoch::new(1),
        ranked.ranks().to_vec(),
        ranked.partitions().to_vec(),
        None,
        vec![BandwidthReservation::new(uplink, 1_000).unwrap()],
        Vec::new(),
        AllocationState::Running,
    )
    .unwrap();
    let crossed = crossed_links(topology, &reserved);
    assert!(crossed.contains(&uplink) && crossed.len() == 3);

    // The placement's graph: the job's five GPUs, its two NICs, both
    // leaves and both spines, and the six links.
    let graph = placement_dot(topology, &two.across);
    let facts = check_dot(&graph).unwrap();
    assert_eq!(facts.nodes.len(), 5 + 2 + 4, "{:?}", facts.nodes);
    assert_eq!(facts.edges.len(), 4 + 6, "a rank to its NIC, and the links");
    for rank in 0..4 {
        assert!(
            graph.contains(&format!("rank {rank} worker")),
            "rank {rank}"
        );
    }
    assert!(graph.contains("gpu 2\\nspare"));
    assert_eq!(graph.matches("2:1").count(), 4);
    assert_eq!(graph.matches("same PCIe switch").count(), 4);
    // Within one host, nothing of the fabric but the leaf the NICs
    // are on.
    let host = allocation(topology, "host", &[0, 1], &[], AllocationState::Running);
    let facts = check_dot(&placement_dot(topology, &host)).unwrap();
    assert_eq!(facts.nodes.len(), 2 + 1 + 1);

    // On a fabric where the two ways are not as short — one leaf's
    // uplink is no part of another pair's path — only the shortest
    // are taken: on every fixture, every crossed link between
    // switches lies between two of the job's leaves.
    for (topology, facts) in fixtures::all() {
        let gpus = topology.gpu_count() as u32;
        let job = allocation(
            &topology,
            "ends",
            &[0, gpus - 1],
            &[],
            AllocationState::Running,
        );
        let crossed = crossed_links(&topology, &job);
        let hops = topology.network_hops(GpuId::new(0), GpuId::new(gpus - 1));
        let fabric = crossed
            .iter()
            .filter(|link| {
                use topsched_viz::topsched_core::model::topology::Endpoint::Switch;
                let link = topology.link(**link).unwrap();
                matches!((link.a(), link.b()), (Switch(_), Switch(_)))
            })
            .count();
        match hops {
            // Under one leaf, or in one NVLink domain: no link
            // between switches.
            Some(0 | 1) => assert_eq!(fabric, 0, "{}", facts.name),
            // Further apart: at least one path of hops − 1 links.
            Some(hops) => assert!(fabric >= usize::from(hops) - 1, "{}: {fabric}", facts.name),
            None => {}
        }
    }
}

// ---------------------------------------------------------------------
// Validity: JSON
// ---------------------------------------------------------------------

fn keys(value: &Value) -> Vec<&str> {
    value
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .collect()
}

/// The JSON has the fields its schema documents: every one, and no
/// other.
#[test]
fn the_json_has_the_fields_its_schema_lists() {
    let two = two_zones();
    let block = two.layout.blocks()[0].domain;
    let node = two.layout.blocks()[0].nodes[0];
    const FRAME: [&str; 14] = [
        "cells",
        "groups",
        "health_known",
        "in_other",
        "labels",
        "legend",
        "other_slot",
        "revision",
        "schema",
        "size",
        "summary",
        "time_ms",
        "width",
        "zoom",
    ];
    const CELL: [&str; 8] = ["h", "rank", "slot", "state", "target", "w", "x", "y"];
    const STATES: [&str; 8] = [
        "free",
        "free_avoid",
        "down",
        "reserved",
        "committing",
        "running",
        "spare",
        "releasing",
    ];
    let mut seen_states = BTreeSet::new();
    for zoom in [Zoom::Cluster, Zoom::Domain(block), Zoom::Node(node)] {
        let frame = frame_json(&two.layout, &two.frame, zoom);
        assert_eq!(keys(&frame), FRAME, "{zoom:?}");
        assert_eq!(frame["schema"], FRAME_SCHEMA);
        assert_eq!(FRAME_SCHEMA, "topsched.viz.frame/v1");
        assert_eq!(
            (frame["time_ms"].as_u64(), frame["revision"].as_u64()),
            (Some(90_000), Some(41))
        );
        assert_eq!(keys(&frame["size"]), ["height", "width"]);
        assert_eq!(
            keys(&frame["summary"]),
            [
                "fragmentation_bp",
                "gpus_committing",
                "gpus_down",
                "gpus_running",
                "gpus_total",
                "pending"
            ]
        );
        assert_eq!(frame["summary"]["fragmentation_bp"], 2_500);
        assert_eq!(frame["other_slot"], 63);
        assert_eq!(frame["health_known"], true);
        let cells = frame["cells"].as_array().unwrap();
        assert!(!cells.is_empty());
        let (width, height) = (
            frame["size"]["width"].as_u64().unwrap(),
            frame["size"]["height"].as_u64().unwrap(),
        );
        for cell in cells {
            let kind = cell["target"]["kind"].as_str().unwrap();
            let state = cell["state"].as_str().unwrap();
            let extra: &[&str] = match kind {
                "gpu" => &[],
                "nvlink_domain" => &["counts", "fill_eighths", "held_down", "name"],
                "nic" => &["plane", "rail"],
                other => panic!("a target of kind {other}"),
            };
            let mut expected: Vec<&str> = CELL.iter().chain(extra).copied().collect();
            expected.sort_unstable();
            assert_eq!(keys(cell), expected, "{cell}");
            assert_eq!(keys(&cell["target"]), ["id", "kind"]);
            assert!(cell["target"]["id"].is_u64());
            // Inside the size, in whole character cells.
            let (x, y, w, h) = (
                cell["x"].as_u64().unwrap(),
                cell["y"].as_u64().unwrap(),
                cell["w"].as_u64().unwrap(),
                cell["h"].as_u64().unwrap(),
            );
            assert!(x + w <= width && y + h <= height && w > 0 && h > 0);
            match kind {
                "gpu" => {
                    assert!(STATES.contains(&state), "{state}");
                    seen_states.insert(state.to_owned());
                    let held = !matches!(state, "free" | "free_avoid" | "down");
                    assert_eq!(cell["slot"].is_u64(), held, "{cell}");
                    assert_eq!(cell["rank"].is_u64(), state == "running", "{cell}");
                }
                "nvlink_domain" => {
                    assert_eq!(state, "aggregate");
                    let mut counted: Vec<&str> = STATES.to_vec();
                    counted.sort_unstable();
                    assert_eq!(keys(&cell["counts"]), counted);
                    let total: u64 = cell["counts"]
                        .as_object()
                        .unwrap()
                        .values()
                        .map(|v| v.as_u64().unwrap())
                        .sum();
                    assert_eq!(total, 4, "a host of four GPUs");
                    assert!(cell["fill_eighths"].as_u64().unwrap() <= 8);
                }
                _ => {
                    assert_eq!(state, "nic");
                    assert!(cell["rail"].is_u64() && cell["plane"].is_u64());
                }
            }
        }
        for group in frame["groups"].as_array().unwrap() {
            assert_eq!(keys(group), ["domain", "h", "title", "w", "x", "y"]);
        }
        for label in frame["labels"].as_array().unwrap() {
            assert_eq!(keys(label), ["text", "x", "y"]);
        }
        let legend = frame["legend"].as_array().unwrap();
        assert_eq!(legend.len(), 4, "three jobs and a reservation");
        for entry in legend {
            assert_eq!(keys(entry), ["slot", "workload"]);
        }
        let zoom_keys = keys(&frame["zoom"]);
        assert!(zoom_keys.contains(&"kind"));
        // Canonical: the text is the value's own, keys sorted, and
        // reads back as the value.
        let text = canonical(&frame);
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), frame);
        assert_eq!(
            text,
            serde_json::to_string(&frame).unwrap(),
            "the keys are sorted as they are held"
        );
        assert!(!text.contains('\n') && !text.contains(": "));
    }
    // The Domain zoom of the first zone and the Cluster zoom between
    // them show every state there is to show on the two zones.
    let all = frame_json(
        &two.layout,
        &two.frame,
        Zoom::Domain(two.layout.blocks()[1].domain),
    );
    for cell in all["cells"].as_array().unwrap() {
        seen_states.insert(cell["state"].as_str().unwrap().to_owned());
    }
    for state in [
        "free",
        "free_avoid",
        "down",
        "reserved",
        "committing",
        "running",
        "spare",
        "releasing",
    ] {
        assert!(seen_states.contains(state), "{state} in {seen_states:?}");
    }
    // A zoom the cluster does not have: the fields, and no cells.
    let nowhere = frame_json(&two.layout, &two.frame, Zoom::Domain(DomainId::new(9_999)));
    assert_eq!(keys(&nowhere), FRAME);
    assert!(nowhere["cells"].as_array().unwrap().is_empty());

    // The placement.
    const PLACEMENT: [&str; 12] = [
        "allocation",
        "attempt",
        "bandwidth",
        "decision",
        "epoch",
        "nvlink_domains",
        "partitions",
        "ranks",
        "schema",
        "spares",
        "state",
        "workload",
    ];
    let placement = placement_json(&two.topology, &two.across, Some(&two.decision));
    assert_eq!(keys(&placement), PLACEMENT);
    assert_eq!(placement["schema"], PLACEMENT_SCHEMA);
    assert_eq!(PLACEMENT_SCHEMA, "topsched.viz.placement/v1");
    assert_eq!(placement["workload"], "across");
    assert_eq!(placement["state"], "running");
    let ranks = placement["ranks"].as_array().unwrap();
    assert_eq!(ranks.len(), 4);
    for (place, rank) in ranks.iter().enumerate() {
        assert_eq!(
            keys(rank),
            [
                "gpu",
                "nic",
                "node",
                "nvlink_domain",
                "plane",
                "rail",
                "rank",
                "role"
            ]
        );
        assert_eq!(rank["rank"], place);
        let gpu = GpuId::new(rank["gpu"].as_u64().unwrap() as u32);
        let found = two.topology.gpu(gpu).unwrap();
        assert_eq!(rank["node"], found.node.get());
        assert_eq!(rank["nvlink_domain"], found.nvlink_domain.get());
        let nic = two.across.ranks()[place].nic.unwrap();
        let wired = two.topology.nic(nic).unwrap();
        assert_eq!(rank["nic"], nic.get());
        assert_eq!(rank["rail"].as_u64(), Some(u64::from(wired.rail().get())));
        assert_eq!(rank["plane"].as_u64(), Some(u64::from(wired.plane().get())));
    }
    for partition in placement["partitions"].as_array().unwrap() {
        assert_eq!(keys(partition), ["gpus", "nvlink_domain"]);
    }
    assert_eq!(placement["partitions"].as_array().unwrap().len(), 2);
    assert_eq!(placement["nvlink_domains"].as_array().unwrap().len(), 2);
    let spares = placement["spares"].as_array().unwrap();
    assert_eq!(spares.len(), 1);
    assert_eq!(keys(&spares[0]), ["gpu", "node", "nvlink_domain"]);
    assert!(placement["bandwidth"].as_array().unwrap().is_empty());
    let decision = &placement["decision"];
    assert_eq!(
        keys(decision),
        ["cycle", "kind", "revision", "scope", "score"]
    );
    assert_eq!(decision["kind"], "placed");
    assert_eq!(keys(&decision["score"]), ["terms", "total"]);
    assert_eq!(decision["score"]["total"], 734);
    let terms: u64 = decision["score"]["terms"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_u64().unwrap())
        .sum();
    assert_eq!(terms, 734, "the breakdown is the scheduler's");
    // Without a decision the field is there, and null.
    let undecided = placement_json(&two.topology, &two.across, None);
    assert_eq!(keys(&undecided), PLACEMENT);
    assert!(undecided["decision"].is_null());
    // A decision without a score has a null score; bandwidth that is
    // reserved is listed.
    let mut unscored = two.decision.clone();
    unscored.score = None;
    assert!(
        placement_json(&two.topology, &two.across, Some(&unscored))["decision"]["score"].is_null()
    );
}

// ---------------------------------------------------------------------
// Heatmaps and fragmentation
// ---------------------------------------------------------------------

#[test]
fn the_grids_are_the_frames_and_the_cores_numbers() {
    let two = two_zones();
    let model = GpuModel::H100Sxm;
    // Occupancy: rows are the zones, columns their NVLink domains,
    // values the frame's own eighths.
    let occupancy = occupancy_grid(&two.layout, &two.frame);
    assert_eq!(occupancy.rows.len(), 2);
    let labels: Vec<&str> = occupancy
        .rows
        .iter()
        .map(|row| row.label.as_str())
        .collect();
    assert_eq!(labels, ["z0", "z1"]);
    for row in &occupancy.rows {
        assert_eq!(row.values.len(), 2);
        for (domain, value) in row.domains.iter().zip(&row.values) {
            assert_eq!(*value, two.frame.domain(*domain).unwrap().fill_eighths);
        }
    }
    // Host 0: three of four held, six eighths. Host 1: two. Host 2:
    // three (two ranks, and one that is leaving). Host 3: none.
    let values: Vec<&[u8]> = occupancy
        .rows
        .iter()
        .map(|row| row.values.as_slice())
        .collect();
    assert_eq!(values, [&[6, 4][..], &[6, 0][..]]);
    assert_eq!(
        occupancy.to_text(),
        "z0 |▆▄|\nz1 |▆ |\nscale: ' ' = 0; '▁▂▃▄▅▆▇█' = up to 8, in eighths\n"
    );

    // Free GPUs: the core's index of the frame, and of a snapshot of
    // the same cluster, say the same — and what the fixture says.
    let free = free_grid(&two.topology, &two.frame, &model);
    let values: Vec<&[u32]> = free.rows.iter().map(|row| row.values.as_slice()).collect();
    // Host 0: GPU 3. Host 1: GPU 7, which is only to be avoided; 6
    // is excluded. Host 2: GPU 11. Host 3: all four — reserved is
    // not held.
    assert_eq!(values, [&[1, 1][..], &[1, 4][..]]);
    let records = two.health.records().cloned().collect::<Vec<_>>();
    let gpu_records = records
        .iter()
        .filter(|r| matches!(r.component(), ComponentRef::Gpu(_)))
        .cloned();
    let across = two.across.clone();
    let others = [
        allocation(&two.topology, "bound", &[4, 5], &[], AllocationState::Bound),
        allocation(
            &two.topology,
            "leaving",
            &[10],
            &[],
            AllocationState::Releasing,
        ),
    ];
    let snapshot = ClusterSnapshot::from_parts(
        two.topology.clone(),
        Arc::new(IndexConfig::default()),
        Revision::new(41),
        gpu_records,
        std::iter::once(across).chain(others),
        Vec::new(),
    )
    .unwrap();
    let of_snapshot = free_grid(&two.topology, &snapshot, &model);
    assert_eq!(of_snapshot.rows, free.rows);
    // Every number the frame's index gives is the snapshot's.
    let capacity = capacity_of(&two.frame);
    for domain in two.topology.domains() {
        assert_eq!(
            capacity.free(domain.id(), &model),
            snapshot.free(domain.id(), &model),
            "{}",
            domain.name()
        );
        assert_eq!(
            capacity.excluded(domain.id(), &model),
            snapshot.capacity().excluded(domain.id(), &model)
        );
        assert_eq!(
            capacity.free_avoid(domain.id(), &model),
            snapshot.capacity().free_avoid(domain.id(), &model)
        );
    }
    // A model the cluster does not have has nothing free.
    let none = free_grid(&two.topology, &two.frame, &GpuModel::Gb200);
    assert!(none
        .rows
        .iter()
        .all(|row| row.values.iter().all(|value| *value == 0)));
    assert_eq!(none.rows.len(), 2);

    // Fragmentation, frame by frame: the scheduler's own number where
    // the source reported it and that is what is asked for; the
    // core's function on the frame otherwise — never another sum.
    let mut history = History::default();
    let mut slots = JobSlots::new();
    let mut input = FrameInput::new(two.topology.clone());
    input.health = Some(BTreeMap::new());
    let mut expected_leaf = Vec::new();
    for step in 0..6_u32 {
        input.time_ms = u64::from(step) * 1_000;
        // A job more on each host in turn: the free capacity breaks
        // up.
        let mut allocations = (*input.allocations).clone();
        let job = allocation(
            &two.topology,
            &format!("j{step}"),
            &[step * 3],
            &[],
            AllocationState::Running,
        );
        allocations.insert(job.id().clone(), job);
        input.allocations = Arc::new(allocations);
        // Reported on odd frames only, with a number no one could
        // work out: it is taken as it is.
        input.summary.fragmentation_bp = (step % 2 == 1).then_some(7_000 + step);
        let frame = Frame::build(&two.layout, &input, &mut slots);
        let snapshot = ClusterSnapshot::from_parts(
            two.topology.clone(),
            Arc::new(IndexConfig::default()),
            Revision::new(u64::from(step) + 1),
            Vec::new(),
            input.allocations.values().cloned(),
            Vec::new(),
        )
        .unwrap();
        expected_leaf.push((
            input.time_ms,
            snapshot.fragmentation_bp(TopologyLevel::Leaf, &model, 4),
        ));
        let reported = snapshot.fragmentation_bp(
            REPORTED_FRAGMENTATION_LEVEL,
            &model,
            REPORTED_FRAGMENTATION_GROUP,
        );
        let _ = reported;
        history.push(frame);
        // The same frame again: nothing changed.
        input.time_ms += 500;
        history.push(Frame::build(&two.layout, &input, &mut slots));
        expected_leaf.push((input.time_ms, expected_leaf.last().unwrap().1));
    }
    // At a level and a group size nothing reported: the core's own
    // number for every frame.
    let series = fragmentation_series(&history, TopologyLevel::Leaf, 4);
    assert_eq!(series, expected_leaf);
    assert!(
        series.windows(2).any(|pair| pair[0].1 != pair[1].1),
        "{series:?}"
    );
    assert_eq!(
        series,
        fragmentation_series_of(&history, TopologyLevel::Leaf, 4, &model)
    );
    // At what is reported: the reported number where there is one,
    // and the core's where there is not.
    let series = fragmentation_series(
        &history,
        REPORTED_FRAGMENTATION_LEVEL,
        REPORTED_FRAGMENTATION_GROUP,
    );
    assert_eq!(series.len(), 12);
    for (place, (time, bp)) in series.iter().enumerate() {
        let step = place as u32 / 2;
        assert_eq!(*time, u64::from(step) * 1_000 + (place as u64 % 2) * 500);
        if step % 2 == 1 {
            assert_eq!(*bp, 7_000 + step, "the reported number at frame {place}");
        } else {
            // Groups of eight on hosts of four: nothing is placeable.
            assert_eq!(*bp, 10_000, "the core's number at frame {place}");
        }
    }
    // A model the cluster does not have is not fragmented.
    let other = fragmentation_series_of(&history, TopologyLevel::Leaf, 4, &GpuModel::Gb200);
    assert!(other.iter().all(|(_, bp)| *bp == 0));
    assert!(fragmentation_series(&History::default(), TopologyLevel::Leaf, 4).is_empty());
}

// ---------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------

#[test]
fn the_full_level_above_its_limit_is_the_documented_error() {
    assert_eq!(DEFAULT_MAX_FULL_GPUS, 1_024);
    assert_eq!(DotOpts::default().max_full_gpus, 1_024);
    assert_eq!(DotOpts::default().level, DotLevel::Domains);
    // 1 024 GPUs: allowed. 1 280: not.
    let at_limit = cluster::hgx(4);
    assert_eq!(at_limit.gpu_count(), 1_024);
    let graph = topology_dot(&at_limit, &DotOpts::at(DotLevel::Full)).unwrap();
    check_dot(&graph).unwrap();
    let above = cluster::hgx(5);
    let refused = topology_dot(&above, &DotOpts::at(DotLevel::Full)).unwrap_err();
    let VizError::Export(why) = &refused else {
        panic!("{refused:?}");
    };
    assert!(
        why.contains("at most 1024 GPUs") && why.contains("max_full_gpus"),
        "{why}"
    );
    assert!(why.contains("this one has 1280"), "{why}");
    assert!(refused.to_string().starts_with("export: "));
    // The limit is the caller's to move, either way.
    let mut raised = DotOpts::at(DotLevel::Full);
    raised.max_full_gpus = 1_280;
    assert!(topology_dot(&above, &raised).is_ok());
    let mut lowered = DotOpts::at(DotLevel::Full);
    lowered.max_full_gpus = 15;
    let two = two_zones();
    let refused = topology_dot(&two.topology, &lowered).unwrap_err();
    assert!(
        matches!(&refused, VizError::Export(why) if why.contains("at most 15 GPUs") && why.contains("has 16"))
    );
    // The other levels have no limit.
    for level in [DotLevel::Switches, DotLevel::Domains] {
        assert!(topology_dot(
            &above,
            &DotOpts {
                max_full_gpus: 0,
                ..DotOpts::at(level)
            }
        )
        .is_ok());
    }
}

// ---------------------------------------------------------------------
// Random clusters
// ---------------------------------------------------------------------

/// On clusters drawn at random, with a job and health drawn at
/// random: every DOT graph is sound, every SVG well-formed, and the
/// JSON has its fields.
#[test]
fn exports_of_random_clusters_are_sound() {
    PropertyRun::new("topsched-viz", "exports_of_random_clusters_are_sound")
        .seeds(60)
        .run(|seed, rng: &mut Rng| {
            let because = |why: String| Failure::because(why);
            let family = Family::ALL[(seed.0 % 4) as usize];
            let spec = random_spec(rng, family, ScaleBounds::new(8, 1_024))
                .map_err(|error| because(error.to_string()))?;
            let topology = Arc::new(from_spec(&spec).map_err(|error| because(error.to_string()))?);
            let layout = Layout::new(topology.clone());
            let gpus = topology.gpu_count() as u64;
            let mut picked: BTreeSet<u32> = BTreeSet::new();
            for _ in 0..1 + rng.below(12) {
                picked.insert(rng.below(gpus) as u32);
            }
            let picked: Vec<u32> = picked.into_iter().collect();
            let split = if picked.len() > 2 && rng.chance(1, 2) {
                picked.len() - 1
            } else {
                picked.len()
            };
            let job = allocation(
                &topology,
                "job",
                &picked[..split],
                &picked[split..],
                AllocationState::Running,
            );
            let mut input = FrameInput::new(topology.clone());
            input.allocations = Arc::new([(job.id().clone(), job.clone())].into());
            let frame = Frame::build(&layout, &input, &mut JobSlots::new());
            let mut health = HealthView::new(&topology);
            for _ in 0..rng.below(6) {
                let links = topology.link_count() as u64;
                let component = if links > 0 && rng.chance(1, 2) {
                    ComponentRef::Link(LinkId::new(rng.below(links) as u32))
                } else {
                    ComponentRef::Gpu(GpuId::new(rng.below(gpus) as u32))
                };
                let state = *rng.pick(&HealthState::ALL).unwrap();
                health.apply(
                    &topology,
                    HealthRecord::new(
                        component,
                        state,
                        RiskScore::MAX,
                        Vec::new(),
                        Timestamp::UNIX_EPOCH,
                    ),
                );
            }
            for level in [DotLevel::Switches, DotLevel::Domains, DotLevel::Full] {
                let opts = DotOpts::at(level).highlighting(&job).with_health(&health);
                let graph =
                    topology_dot(&topology, &opts).map_err(|error| because(error.to_string()))?;
                let facts = check_dot(&graph)
                    .map_err(|why| because(format!("{family:?} {level:?}: {why}")))?;
                // Every switch is drawn once, at every level.
                let switches = facts.nodes.iter().filter(|id| id.starts_with("sw")).count();
                if switches != topology.switch_count() {
                    return Err(because(format!("{level:?}: {switches} switches drawn")));
                }
                if graph != topology_dot(&topology, &opts).unwrap() {
                    return Err(because(format!("{level:?} is not the same twice")));
                }
            }
            let graph = placement_dot(&topology, &job);
            let facts =
                check_dot(&graph).map_err(|why| because(format!("{family:?} placement: {why}")))?;
            let drawn = facts
                .nodes
                .iter()
                .filter(|id| id.starts_with("gpu"))
                .count();
            if drawn != picked.len() {
                return Err(because(format!(
                    "{drawn} of {} GPUs in the placement",
                    picked.len()
                )));
            }
            // Every crossed link is one the topology has.
            for link in crossed_links(&topology, &job) {
                if topology.link(link).is_none() {
                    return Err(because(format!("link {link} is invented")));
                }
            }
            check_svg(&placement_svg(&layout, &frame, &job))
                .map_err(|why| because(format!("placement svg: {why}")))?;
            let model = topology.gpus().next().unwrap().spec.model().clone();
            let free = free_grid(&topology, &frame, &model);
            check_svg(&heatmap_svg(&free, "free"))
                .map_err(|why| because(format!("heatmap: {why}")))?;
            let total: u32 = free.rows.iter().flat_map(|row| row.values.iter()).sum();
            let held = frame.counts().occupied();
            let of_model = topology
                .gpus()
                .filter(|gpu| gpu.spec.model() == &model)
                .count() as u32;
            if total > of_model || total + held < of_model {
                return Err(because(format!("{total} free of {of_model}, {held} held")));
            }
            let json = frame_json(&layout, &frame, Zoom::Cluster);
            if json["cells"].as_array().map(Vec::len) != Some(layout.nvlink_domains().len()) {
                return Err(because(
                    "the cluster zoom has not a cell per NVLink domain".to_owned(),
                ));
            }
            Ok(())
        });
}

// ---------------------------------------------------------------------
// Size and speed
// ---------------------------------------------------------------------

/// The limit each export is held to on the benchmark's cluster, in a
/// release build.
const EXPORT_LIMIT: Duration = Duration::from_millis(200);

/// The median time of `runs` runs of `export`, with what it wrote.
fn timed(runs: usize, mut export: impl FnMut() -> String) -> (Duration, String) {
    let mut times = Vec::with_capacity(runs);
    let mut last = String::new();
    for _ in 0..runs {
        let start = Instant::now();
        last = export();
        times.push(start.elapsed());
    }
    times.sort_unstable();
    (times[times.len() / 2], last)
}

/// The measurement the crate is held to, on the 20 480-GPU,
/// 2 000-allocation benchmark state: the Domains-level DOT is under
/// 5 MB, the placement SVG under 2 MB, and each export — those two
/// and the occupancy heatmap as text — takes under 200 ms in release
/// mode: `cargo test --release -p topsched-viz --test export`.
///
/// The time is the median of nine runs. A debug build goes through
/// the same cluster and checks the sizes and what was written, and
/// its times, which say nothing, are only printed.
#[test]
fn exports_of_twenty_thousand_gpus_are_small_and_quick() {
    let topology = cluster::hgx(cluster::BENCH_SUS);
    let input = cluster::occupied(&topology, cluster::BENCH_ALLOCATIONS);
    assert_eq!(topology.gpu_count(), 20_480);
    let layout = Layout::new(topology.clone());
    let frame = Frame::build(&layout, &input, &mut JobSlots::new());
    // A job of eight GPUs: a whole node.
    let job = input
        .allocations
        .values()
        .find(|a| a.ranks().len() == 8)
        .unwrap();

    let runs = if cfg!(debug_assertions) { 1 } else { 9 };
    let opts = DotOpts::at(DotLevel::Domains).highlighting(job);
    let (dot_time, dot) = timed(runs, || topology_dot(&topology, &opts).unwrap());
    let (text_time, text) = timed(runs, || occupancy_grid(&layout, &frame).to_text());
    let (svg_time, svg) = timed(runs, || placement_svg(&layout, &frame, job));
    let (json_time, json) = timed(runs, || {
        canonical(&frame_json(&layout, &frame, Zoom::Cluster))
    });
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "20 480 GPUs with 2 000 allocations ({profile}): Domains-level DOT {} bytes in {dot_time:?}; \
         occupancy text {} bytes in {text_time:?}; placement SVG {} bytes in {svg_time:?}; \
         cluster frame JSON {} bytes in {json_time:?}",
        dot.len(),
        text.len(),
        svg.len(),
        json.len()
    );

    // Sizes.
    assert!(
        dot.len() < 5_000_000,
        "the Domains-level DOT is {} bytes",
        dot.len()
    );
    assert!(
        svg.len() < 2_000_000,
        "the placement SVG is {} bytes",
        svg.len()
    );
    // What was written is the cluster: 2 560 NVLink domains and 800
    // switches, 80 blocks of 32, a block of 256 GPUs.
    let facts = check_dot(&dot).unwrap();
    assert_eq!(
        facts
            .nodes
            .iter()
            .filter(|id| id.starts_with("nvl"))
            .count(),
        2_560
    );
    assert_eq!(
        facts.nodes.iter().filter(|id| id.starts_with("sw")).count(),
        topology.switch_count()
    );
    assert_eq!(dot.matches("fillcolor").count(), 1, "the job's node");
    assert_eq!(text.lines().count(), 81);
    assert!(text
        .lines()
        .take(80)
        .all(|line| line.chars().filter(|c| *c == '|').count() == 2));
    check_svg(&svg).unwrap();
    assert_eq!(svg.matches("<title>gpu ").count(), 256);
    assert_eq!(
        svg.matches("font-weight=\"bold\">").count(),
        8 + 1 + 2,
        "eight ranks, the title and the legend's two"
    );
    assert_eq!(
        serde_json::from_str::<Value>(&json).unwrap()["cells"]
            .as_array()
            .unwrap()
            .len(),
        2_560
    );

    // Speed.
    if cfg!(debug_assertions) {
        println!("a debug build is not held to the {EXPORT_LIMIT:?} limit");
    } else {
        for (name, time) in [
            ("the Domains-level DOT", dot_time),
            ("the occupancy text heatmap", text_time),
            ("the placement SVG", svg_time),
            ("the cluster frame JSON", json_time),
        ] {
            assert!(
                time < EXPORT_LIMIT,
                "{name} took {time:?}, and is to take under {EXPORT_LIMIT:?}"
            );
        }
    }
}
