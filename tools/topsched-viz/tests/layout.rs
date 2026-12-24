//! The layout is correct: at every zoom everything is shown exactly
//! once, nothing overlaps, everything is inside the size reported, and
//! a position leads back to what is drawn there.
//!
//! Checked on every generator family, on the testkit's fixtures, on a
//! cluster without a Leaf level, and on 1 000 topologies drawn at
//! random. What is measured is counted — targets expected, targets
//! found once, overlaps, round trips — and the counts are asserted.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use topsched_testkit::fixtures;
use topsched_testkit::gen::{random_spec, to_explicit, Family, ScaleBounds};
use topsched_testkit::harness::{Failure, PropertyRun};
use topsched_testkit::Rng;
use topsched_viz::model::{CellPos, CellTarget, Layout, Zoom, ZoomLayout, WIDTH_BUCKET};
use topsched_viz::topsched_core::model::ids::{DomainId, GpuId};
use topsched_viz::topsched_core::model::topology::TopologyLevel;
use topsched_viz::topsched_core::topology::generators::{
    DualPlaneParams, FatTreeParams, GeneratorSpec, HgxSuperpodParams, Nvl72SuParams,
};
use topsched_viz::topsched_core::topology::loader::from_spec;
use topsched_viz::topsched_core::topology::spec::TopologySpec;
use topsched_viz::topsched_core::topology::Topology;

/// What the checks of one or more layouts counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    /// The zoomed layouts looked at.
    layouts: u64,
    /// The targets that were to be shown, over all of them.
    expected: u64,
    /// Those of them shown exactly once.
    once: u64,
    /// Cells that stand for something that was not to be shown.
    strangers: u64,
    /// Character cells that two things claim.
    overlaps: u64,
    /// Cells, boxes and labels that reach outside the size.
    outside: u64,
    /// Targets whose position was asked for and tested.
    round_trips: u64,
    /// Those that led back to the target, at every point of the cell.
    round_trips_ok: u64,
}

impl Tally {
    fn add(&mut self, other: Self) {
        self.layouts += other.layouts;
        self.expected += other.expected;
        self.once += other.once;
        self.strangers += other.strangers;
        self.overlaps += other.overlaps;
        self.outside += other.outside;
        self.round_trips += other.round_trips;
        self.round_trips_ok += other.round_trips_ok;
    }

    /// Everything once, nothing else, no overlap, nothing outside, and
    /// every round trip.
    fn perfect(&self) -> bool {
        self.once == self.expected
            && self.strangers == 0
            && self.overlaps == 0
            && self.outside == 0
            && self.round_trips == self.expected
            && self.round_trips_ok == self.round_trips
    }
}

/// Checks one zoomed layout against the targets it is to show.
fn check_zoom(
    layout: &Layout,
    zoom: Zoom,
    width: u16,
    expected: &[CellTarget],
) -> Result<Tally, String> {
    let found: &ZoomLayout = layout.layout_for(zoom, width);
    let mut tally = Tally {
        layouts: 1,
        expected: expected.len() as u64,
        ..Tally::default()
    };
    let (w, h) = (usize::from(found.size.0), usize::from(found.size.1));
    let context = |what: String| format!("{zoom:?} at width {width}: {what}");

    // Exactly once.
    let mut shown: BTreeMap<CellTarget, u32> = BTreeMap::new();
    for cell in &found.cells {
        *shown.entry(cell.target).or_default() += 1;
    }
    for target in expected {
        if shown.remove(target) == Some(1) {
            tally.once += 1;
        }
    }
    tally.strangers = shown.len() as u64;

    // Inside the size, and no two things on one character cell: cells,
    // the borders of the boxes, and the labels.
    let mut claimed = vec![false; w * h];
    let mut claim = |x: u16, y: u16, w_: u16, h_: u16, tally: &mut Tally| {
        let (x, y) = (usize::from(x), usize::from(y));
        let (w_, h_) = (usize::from(w_), usize::from(h_));
        if w_ == 0 || h_ == 0 || x + w_ > w || y + h_ > h {
            tally.outside += 1;
            return;
        }
        for row in y..y + h_ {
            for column in x..x + w_ {
                let at = &mut claimed[row * w + column];
                if *at {
                    tally.overlaps += 1;
                }
                *at = true;
            }
        }
    };
    for cell in &found.cells {
        claim(cell.x, cell.y, cell.w, cell.h, &mut tally);
    }
    for group in &found.groups {
        if group.w < 2 || group.h < 2 {
            tally.outside += 1;
            continue;
        }
        claim(group.x, group.y, group.w, 1, &mut tally);
        claim(group.x, group.y + group.h - 1, group.w, 1, &mut tally);
        claim(group.x, group.y + 1, 1, group.h - 2, &mut tally);
        claim(
            group.x + group.w - 1,
            group.y + 1,
            1,
            group.h - 2,
            &mut tally,
        );
    }
    for label in &found.labels {
        let len = u16::try_from(label.text.chars().count()).map_err(|e| e.to_string())?;
        claim(label.x, label.y, len, 1, &mut tally);
    }

    // A position leads back: by the target to the cell, and from every
    // point of the cell to the target.
    for target in expected {
        tally.round_trips += 1;
        let Some(cell) = layout.position_of(zoom, width, *target) else {
            continue;
        };
        let cell: CellPos = cell;
        let back = (cell.y..cell.y + cell.h).all(|y| {
            (cell.x..cell.x + cell.w).all(|x| {
                layout.hit_test(zoom, width, x, y) == Some(*target)
                    && found.hit_test(x, y) == Some(*target)
            })
        });
        if back && cell.target == *target && found.position_of(*target) == Some(cell) {
            tally.round_trips_ok += 1;
        }
    }
    // And where no cell is, nothing is hit.
    let cells_area: usize = found
        .cells
        .iter()
        .map(|cell| usize::from(cell.w) * usize::from(cell.h))
        .sum();
    let mut hits = 0_usize;
    for y in 0..found.size.1 {
        for x in 0..found.size.0 {
            hits += usize::from(found.hit_test(x, y).is_some());
        }
    }
    if hits != cells_area && tally.overlaps == 0 && tally.outside == 0 {
        return Err(context(format!(
            "{hits} points hit a cell, and the cells cover {cells_area}"
        )));
    }
    if found.hit_test(found.size.0, 0).is_some() || found.hit_test(0, found.size.1).is_some() {
        return Err(context("a point outside the size hits a cell".to_owned()));
    }

    // The same bucket of widths is the same layout, not another one.
    let bucket = (width / WIDTH_BUCKET) * WIDTH_BUCKET;
    if !std::ptr::eq(found, layout.layout_for(zoom, bucket.max(WIDTH_BUCKET)))
        && width >= WIDTH_BUCKET
    {
        return Err(context("the width's bucket has another layout".to_owned()));
    }
    if !tally.perfect() {
        return Err(context(format!("{tally:?}")));
    }
    Ok(tally)
}

/// Checks every zoom of `topology` at the widths `widths`.
fn check_topology(topology: Topology, widths: &[u16]) -> Result<Tally, String> {
    let topology = Arc::new(topology);
    let layout = Layout::new(topology.clone());
    let again = Layout::new(topology.clone());
    let mut tally = Tally::default();

    // Cluster: every NVLink domain, in blocks in the order of their
    // domains' IDs.
    let nvlink: Vec<CellTarget> = topology
        .domains_at(TopologyLevel::NvlinkDomain)
        .iter()
        .map(|domain| CellTarget::NvlinkDomain(*domain))
        .collect();
    let blocks = layout.blocks();
    if !blocks
        .windows(2)
        .all(|pair| pair[0].domain < pair[1].domain)
    {
        return Err("the blocks are not in the order of their domains".to_owned());
    }
    for width in widths {
        tally.add(check_zoom(&layout, Zoom::Cluster, *width, &nvlink)?);
        let found = layout.layout_for(Zoom::Cluster, *width);
        let boxes: Vec<DomainId> = found.groups.iter().map(|group| group.domain).collect();
        let expected: Vec<DomainId> = blocks.iter().map(|block| block.domain).collect();
        if boxes != expected {
            return Err(format!("Cluster at {width}: the boxes are {boxes:?}"));
        }
        // Each NVLink domain is inside the box of its block.
        for (group, block) in found.groups.iter().zip(blocks) {
            for domain in &block.nvlink_domains {
                let cell = found
                    .position_of(CellTarget::NvlinkDomain(*domain))
                    .ok_or_else(|| format!("{domain} is not shown"))?;
                let inside = cell.x > group.x
                    && cell.y > group.y
                    && cell.x + cell.w < group.x + group.w
                    && cell.y + cell.h < group.y + group.h;
                if !inside {
                    return Err(format!("{domain} is outside the box of its block"));
                }
            }
        }
        if found != again.layout_for(Zoom::Cluster, *width) {
            return Err(format!("Cluster at {width} is not the same twice"));
        }
    }

    // Domain: every GPU once, within its block; a node to a row, its
    // GPUs in the order of their local indices.
    let mut seen = vec![0_u32; topology.gpu_count()];
    for block in blocks {
        let zoom = Zoom::Domain(block.domain);
        let gpus: Vec<CellTarget> = block
            .nodes
            .iter()
            .flat_map(|node| topology.node(*node).expect("a node of the cluster").gpus())
            .map(|gpu| CellTarget::Gpu(*gpu))
            .collect();
        if gpus.len() != block.gpus as usize {
            return Err(format!("block {} says {} GPUs", block.domain, block.gpus));
        }
        for target in &gpus {
            if let CellTarget::Gpu(gpu) = target {
                seen[gpu.get() as usize] += 1;
            }
        }
        for width in widths {
            tally.add(check_zoom(&layout, zoom, *width, &gpus)?);
            let found = layout.layout_for(zoom, *width);
            for node in &block.nodes {
                let row: Vec<CellPos> = topology
                    .node(*node)
                    .expect("a node of the cluster")
                    .gpus()
                    .iter()
                    .filter_map(|gpu| found.position_of(CellTarget::Gpu(*gpu)))
                    .collect();
                let in_order = row
                    .windows(2)
                    .all(|pair| pair[0].y == pair[1].y && pair[0].x < pair[1].x);
                // Nothing else is between the first and the last of them.
                let alone = match (row.first(), row.last()) {
                    (Some(first), Some(last)) => {
                        found
                            .cells
                            .iter()
                            .filter(|cell| {
                                cell.y == first.y && (first.x..=last.x).contains(&cell.x)
                            })
                            .count()
                            == row.len()
                    }
                    _ => false,
                };
                if !in_order || !alone {
                    return Err(format!("{zoom:?} at {width}: node {node} is not one row"));
                }
            }
            if found != again.layout_for(zoom, *width) {
                return Err(format!("{zoom:?} at {width} is not the same twice"));
            }
        }
    }
    if seen.iter().any(|count| *count != 1) {
        return Err("a GPU is in no block, or in two".to_owned());
    }

    // Node: every GPU of the node once, a row to each, and every NIC
    // of the node once.
    let mut gpus_at_node_zoom = 0_usize;
    for node in topology.nodes() {
        let zoom = Zoom::Node(node.id());
        let mut targets: Vec<CellTarget> = node
            .gpus()
            .iter()
            .map(|gpu| CellTarget::Gpu(*gpu))
            .collect();
        gpus_at_node_zoom += targets.len();
        targets.extend(node.nics().iter().map(|nic| CellTarget::Nic(*nic)));
        let width = widths[0];
        tally.add(check_zoom(&layout, zoom, width, &targets)?);
        let found = layout.layout_for(zoom, width);
        let mut rows: Vec<u16> = node
            .gpus()
            .iter()
            .filter_map(|gpu| Some(found.position_of(CellTarget::Gpu(*gpu))?.y))
            .collect();
        rows.dedup();
        if rows.len() != node.gpus().len() || !rows.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(format!("{zoom:?}: the GPUs are not a row each, in order"));
        }
        // A NIC is on the row of a GPU of its own PCIe switch.
        for nic in node.nics() {
            let cell = found
                .position_of(CellTarget::Nic(*nic))
                .ok_or_else(|| format!("{zoom:?}: NIC {nic} is not shown"))?;
            let on_row = node.gpus().iter().any(|gpu| {
                topology.nics_of(*gpu).contains(nic)
                    && found.position_of(CellTarget::Gpu(*gpu)).map(|at| at.y) == Some(cell.y)
            });
            if !on_row {
                return Err(format!(
                    "{zoom:?}: NIC {nic} is not beside a GPU of its switch"
                ));
            }
        }
        if found != again.layout_for(zoom, width) {
            return Err(format!("{zoom:?} is not the same twice"));
        }
    }
    if gpus_at_node_zoom != topology.gpu_count() {
        return Err("the nodes' GPUs are not the cluster's".to_owned());
    }

    // What the cluster does not have has an empty layout.
    let nowhere = Zoom::Domain(DomainId::new(u32::MAX - 1));
    if layout.has_zoom(nowhere) || !layout.layout_for(nowhere, 80).cells.is_empty() {
        return Err("a domain the cluster does not have is laid out".to_owned());
    }
    if layout
        .hit_test(Zoom::Cluster, 80, u16::MAX, u16::MAX)
        .is_some()
        || layout
            .position_of(Zoom::Cluster, 80, CellTarget::Gpu(GpuId::new(0)))
            .is_some()
    {
        return Err("something is found where nothing is".to_owned());
    }
    Ok(tally)
}

fn generated(generator: GeneratorSpec) -> Topology {
    from_spec(&TopologySpec::Generated { generator }).expect("a legal generator")
}

/// Every generator family, at its defaults and at another size.
fn families() -> Vec<(&'static str, Topology)> {
    vec![
        (
            "fat_tree",
            generated(GeneratorSpec::FatTree(FatTreeParams::default())),
        ),
        (
            "fat_tree k=8",
            generated(GeneratorSpec::FatTree(FatTreeParams {
                k: 8,
                ..FatTreeParams::default()
            })),
        ),
        (
            "hgx_superpod",
            generated(GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default())),
        ),
        (
            "hgx_superpod num_sus=5",
            generated(GeneratorSpec::HgxSuperpod(HgxSuperpodParams {
                num_sus: 5,
                ..HgxSuperpodParams::default()
            })),
        ),
        (
            "nvl72_su",
            generated(GeneratorSpec::Nvl72Su(Nvl72SuParams::default())),
        ),
        (
            "dual_plane",
            generated(GeneratorSpec::DualPlane(DualPlaneParams::default())),
        ),
        (
            "dual_plane segments=6",
            generated(GeneratorSpec::DualPlane(DualPlaneParams {
                segments: 6,
                ..DualPlaneParams::default()
            })),
        ),
    ]
}

const WIDTHS: [u16; 6] = [80, 0, 20, 47, 200, u16::MAX];

#[test]
fn every_generator_family_is_laid_out_correctly() {
    let mut total = Tally::default();
    for (name, topology) in families() {
        let (gpus, nvlink) = (
            topology.gpu_count(),
            topology.domains_at(TopologyLevel::NvlinkDomain).len(),
        );
        let tally = check_topology(topology, &WIDTHS).unwrap_or_else(|why| panic!("{name}: {why}"));
        println!("{name}: {gpus} GPUs, {nvlink} NVLink domains: {tally:?}");
        assert!(tally.perfect(), "{name}: {tally:?}");
        total.add(tally);
    }
    assert!(total.expected > 0 && total.perfect(), "{total:?}");
}

#[test]
fn every_fixture_is_laid_out_correctly() {
    for (topology, facts) in fixtures::all() {
        let tally =
            check_topology(topology, &WIDTHS).unwrap_or_else(|why| panic!("{}: {why}", facts.name));
        assert!(tally.perfect(), "{}: {tally:?}", facts.name);
    }
}

/// A cluster whose NVLink domains hang from a wider level than Leaf:
/// the blocks are then by whatever their parents are.
#[test]
fn a_cluster_without_a_leaf_level_is_laid_out_by_the_parents() {
    let whole = generated(GeneratorSpec::FatTree(FatTreeParams::default()));
    let TopologySpec::Explicit {
        domains,
        nodes,
        gpus,
        nics,
        switches,
        links,
    } = to_explicit(&whole)
    else {
        panic!("an explicit spec");
    };
    // Take the Leaf domains out, and hang their children from their
    // parents.
    let parents: BTreeMap<String, Option<String>> = domains
        .iter()
        .filter(|domain| domain.level == TopologyLevel::Leaf)
        .map(|domain| (domain.name.clone(), domain.parent.clone()))
        .collect();
    assert!(!parents.is_empty(), "the fat tree has a Leaf level");
    let above = |name: &String| parents.get(name).cloned().flatten();
    let domains = domains
        .into_iter()
        .filter(|domain| domain.level != TopologyLevel::Leaf)
        .map(|mut domain| {
            if let Some(parent) = domain.parent.as_ref().and_then(above) {
                domain.parent = Some(parent);
            }
            domain
        })
        .collect();
    let switches = switches
        .into_iter()
        .map(|mut switch| {
            if let Some(parent) = above(&switch.domain) {
                switch.domain = parent;
            }
            switch
        })
        .collect();
    let spec = TopologySpec::Explicit {
        domains,
        nodes,
        gpus,
        nics,
        switches,
        links,
    };
    let topology = from_spec(&spec).expect("a cluster without a Leaf level is legal");
    assert!(topology.domains_at(TopologyLevel::Leaf).is_empty());
    let pods = topology.domains_at(TopologyLevel::SpineGroup).to_vec();
    let layout = Layout::new(Arc::new(topology.clone()));
    let blocks: Vec<DomainId> = layout.blocks().iter().map(|block| block.domain).collect();
    assert_eq!(blocks, pods, "the blocks are the pods");
    let tally = check_topology(topology, &WIDTHS).unwrap_or_else(|why| panic!("{why}"));
    assert!(tally.perfect(), "{tally:?}");
}

/// The measurement the crate is held to: across 1 000 topologies drawn
/// at random, of every family, every GPU and every NVLink domain is
/// shown exactly once at each zoom, no two cells overlap, and the
/// round trip from a target to its position and back holds for all of
/// them.
#[test]
fn a_thousand_random_topologies_are_laid_out_correctly() {
    const SEEDS: u64 = 1_000;
    let counted = [(); 8].map(|()| AtomicU64::new(0));
    let per_family = [(); 4].map(|()| AtomicU64::new(0));
    PropertyRun::new(
        "topsched-viz",
        "a_thousand_random_topologies_are_laid_out_correctly",
    )
    .seeds(SEEDS)
    .run(|seed, rng: &mut Rng| {
        let family = Family::ALL[(seed.0 % 4) as usize];
        let spec = random_spec(rng, family, ScaleBounds::new(1, 1_536))
            .map_err(|error| Failure::because(error.to_string()))?;
        let topology = from_spec(&spec).map_err(|error| Failure::because(error.to_string()))?;
        let widths = [
            80,
            u16::try_from(rng.below(400)).unwrap_or(0),
            u16::try_from(rng.below(u64::from(u16::MAX))).unwrap_or(0),
        ];
        let tally = check_topology(topology, &widths)
            .map_err(|why| Failure::because(format!("{family:?}: {why}")))?;
        for (count, value) in counted.iter().zip([
            tally.layouts,
            tally.expected,
            tally.once,
            tally.strangers,
            tally.overlaps,
            tally.outside,
            tally.round_trips,
            tally.round_trips_ok,
        ]) {
            count.fetch_add(value, Ordering::Relaxed);
        }
        per_family[(seed.0 % 4) as usize].fetch_add(1, Ordering::Relaxed);
        Ok(())
    });
    let [layouts, expected, once, strangers, overlaps, outside, round_trips, round_trips_ok] =
        counted.map(AtomicU64::into_inner);
    println!(
        "{SEEDS} topologies, {layouts} zoomed layouts: {once} of {expected} targets shown exactly \
         once, {strangers} strangers, {overlaps} overlaps, {outside} outside; {round_trips_ok} of \
         {round_trips} round trips"
    );
    assert_eq!(per_family.map(AtomicU64::into_inner), [SEEDS / 4; 4]);
    assert!(expected > 100_000, "only {expected} targets were looked at");
    assert_eq!(once, expected, "exactly once: 100 % of targets");
    assert_eq!((strangers, overlaps, outside), (0, 0, 0));
    assert_eq!(round_trips, expected);
    assert_eq!(round_trips_ok, round_trips, "round trips: 100 % of targets");
}

/// A wider terminal never needs more rows, and a row never holds less.
#[test]
fn a_wider_cluster_view_is_no_taller() {
    for (name, topology) in families() {
        let layout = Layout::new(Arc::new(topology));
        let mut last = u16::MAX;
        for width in (20..=400).step_by(20) {
            let found = layout.layout_for(Zoom::Cluster, width);
            assert!(found.size.1 <= last, "{name} at {width}");
            last = found.size.1;
            // It fits the width, unless a single block is wider.
            let widest = found.groups.iter().map(|group| group.w).max().unwrap_or(0);
            assert!(
                found.size.0 <= width.max(widest),
                "{name} at {width}: {:?}",
                found.size
            );
        }
    }
}
