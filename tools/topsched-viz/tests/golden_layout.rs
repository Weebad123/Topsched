//! The layouts of two small clusters, drawn with
//! `Layout::debug_grid`, are what the golden files say.
//!
//! After a change that is meant to move things, rewrite the files with
//! `UPDATE_GOLDEN=1 cargo test -p topsched-viz --test golden_layout`
//! and read the difference.

use std::path::PathBuf;
use std::sync::Arc;

use topsched_testkit::fixtures;
use topsched_testkit::golden::Golden;
use topsched_viz::model::{Layout, Zoom};
use topsched_viz::topsched_core::topology::generators::{GeneratorSpec, HgxSuperpodParams};
use topsched_viz::topsched_core::topology::loader::from_spec;
use topsched_viz::topsched_core::topology::spec::TopologySpec;
use topsched_viz::topsched_core::topology::Topology;

/// The width the golden layouts are made for.
const WIDTH: u16 = 80;

/// Checks the three zooms of `topology` — the cluster, its first
/// block and its first node — against the golden files `{name}.*`.
fn check(name: &str, topology: Topology) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let layout = Layout::new(Arc::new(topology));
    let block = layout.blocks().first().expect("a block").clone();
    let node = *block.nodes.first().expect("a node");
    for (zoom_name, zoom) in [
        ("cluster", Zoom::Cluster),
        ("domain", Zoom::Domain(block.domain)),
        ("node", Zoom::Node(node)),
    ] {
        let grid = layout.debug_grid(zoom, WIDTH);
        assert!(!grid.trim().is_empty(), "{name} at {zoom_name} is empty");
        Golden::new(&dir, &format!("{name}.{zoom_name}")).assert_eq_text(&grid);
    }
}

#[test]
fn one_nvl72_rack_matches_its_golden_layouts() {
    check("one_nvl72_rack", fixtures::one_nvl72_rack().0);
}

#[test]
fn hgx_superpod_of_one_su_matches_its_golden_layouts() {
    let params = HgxSuperpodParams {
        num_sus: 1,
        ..HgxSuperpodParams::default()
    };
    let spec = TopologySpec::Generated {
        generator: GeneratorSpec::HgxSuperpod(params),
    };
    check(
        "hgx_superpod_1su",
        from_spec(&spec).expect("a legal generator"),
    );
}
