//! Mapping and bandwidth on the 20 480-GPU benchmark: exact, fast and
//! deterministic.
//!
//! The cluster is an HGX SuperPOD of 80 scalable units × 32 nodes × 8
//! H100s, here with 32 spines per rail so that the fabric is not
//! oversubscribed: each unit has 8 rails × 32 spines = 256 uplinks. GPU
//! `g` is GPU `g % 8` of node `g / 8`; node `n` is in unit `n / 32`.
//!
//! # What is asserted
//!
//! * **Correctness.** Every rank's GPU and NIC and every reservation is
//!   compared with a value worked out from the layout.
//! * **Determinism.** The same inputs give the same answer on every
//!   call, with a reused or a fresh scratch, and on a second cluster
//!   built from scratch.
//! * **Speed.** A bound on the median time of a call, as in
//!   `tests/performance.rs`: the median ignores calls that the operating
//!   system interrupted, and the bounds hold in debug builds with room
//!   for slow machines. The measured times are printed.

mod common;

use std::hint::black_box;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use common::{any_h100, empty_snapshot, job, profile, selection_of, shape, Job, GIB, MIB};
use topsched_index::ClusterSnapshot;
use topsched_model::allocation::BandwidthReservation;
use topsched_model::ids::{DomainId, LinkId};
use topsched_model::reasons::ReasonCode;
use topsched_model::shape::{Collective, CommProfile, ParallelDim};
use topsched_model::topology::TopologyLevel;
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_placement::bandwidth::reservations;
use topsched_placement::rank_map::min_cut::{crossing_groups, split};
use topsched_placement::rank_map::rail_align::rail_alignment_bp;
use topsched_placement::scoring::{score, CandidateParts};
use topsched_placement::{
    map_ranks, MapScratch, Overlay, PlacementConfig, RankSlot, ScoreTerm, Selection, Weights,
};
use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};
use topsched_topology::Topology;

const GPUS: u32 = 20_480;
const UNITS: u32 = 80;
const UNIT_GPUS: u32 = 256;
const UPLINKS_PER_UNIT: usize = 256;

/// Timed calls per measurement.
const RUNS: usize = 11;

fn build() -> Arc<Topology> {
    let params = HgxSuperpodParams {
        num_sus: UNITS,
        nodes_per_su: 32,
        spines_per_rail: 32,
        ..HgxSuperpodParams::default()
    };
    let topology = hgx_superpod::generate(&params).unwrap();
    assert_eq!(topology.gpu_count(), GPUS as usize);
    Arc::new(topology)
}

/// The cluster, built once for the whole test binary.
fn cluster() -> &'static Arc<Topology> {
    static CLUSTER: OnceLock<Arc<Topology>> = OnceLock::new();
    CLUSTER.get_or_init(build)
}

fn comm() -> CommProfile {
    profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, GIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, 128 * MIB),
        (ParallelDim::Data, Collective::AllReduce, 2 * GIB),
    ])
}

/// The job that fills the cluster with whole nodes: tp 8 × pp 8 × dp 320.
fn whole_nodes(topology: &Topology) -> Job {
    job(topology, shape(8, 8, 320, 1, 1), Some(comm()), any_h100())
}

/// The job that fills it with half nodes, rail aligned: tp 4 × dp 5 120.
fn half_nodes(topology: &Topology) -> Job {
    job(topology, shape(4, 1, 5_120, 1, 1), Some(comm()), any_h100())
}

/// Splits `j` across the units, each with all its 256 GPUs free.
fn selection(topology: &Topology, j: &Job) -> Selection {
    let capacity: Vec<(DomainId, u32)> = topology
        .domains_at(TopologyLevel::Leaf)
        .iter()
        .map(|&unit| (unit, UNIT_GPUS))
        .collect();
    let parts = split(&j.plan, &j.request.shape, &capacity).unwrap();
    selection_of(topology, topology.root(), parts)
}

fn map(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    j: &Job,
    selection: &Selection,
    scratch: &mut MapScratch,
) -> Vec<RankSlot> {
    map_ranks(
        snapshot,
        overlay,
        &j.filters,
        &j.plan,
        &j.request.shape,
        &j.request,
        selection,
        scratch,
    )
    .unwrap()
}

fn reserve(
    snapshot: &ClusterSnapshot,
    overlay: &Overlay,
    j: &Job,
    slots: &[RankSlot],
) -> Vec<BandwidthReservation> {
    reservations(
        snapshot,
        overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        slots,
        &PlacementConfig::default(),
    )
    .unwrap()
}

/// Runs `work` once to warm up and `RUNS` more times on the clock,
/// checking every result, and returns the median and mean time of a call.
fn time<T>(mut work: impl FnMut() -> T, check: impl Fn(T)) -> (Duration, Duration) {
    check(work());
    let mut times = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let start = Instant::now();
        let out = black_box(work());
        times.push(start.elapsed());
        check(out);
    }
    times.sort_unstable();
    (
        times[RUNS / 2],
        times.iter().sum::<Duration>() / RUNS as u32,
    )
}

#[track_caller]
fn assert_fast(what: &str, (median, mean): (Duration, Duration), limit: Duration) {
    println!("{what}: median {median:?}, mean {mean:?} (limit {limit:?})");
    assert!(
        median < limit,
        "{what}: median {median:?} is over the {limit:?} limit"
    );
}

/// Where the whole-node job must land.
///
/// The cut is by Data: a pipeline block is 20 480 / 8 = 2 560 GPUs and
/// overflows a unit of 256, while a data block is 20 480 / 320 = 64, four
/// to a unit. Unit `u` gets data ranks `4u .. 4u + 4` of every stage.
/// Rank `t + 8(d + 320p)` is tensor rank `t` of the unit's group number
/// `4p + (d − 4u)`, in rank order, and so on node `32u + 4p + (d − 4u)`,
/// at position `t`. GPUs `2i` and `2i + 1` of a node share NIC `2i`.
fn check_whole_nodes(slots: &[RankSlot]) {
    assert_eq!(slots.len(), GPUS as usize);
    for (rank, slot) in (0u32..).zip(slots) {
        let (t, d, p) = (rank % 8, rank / 8 % 320, rank / 2_560);
        let unit = d / 4;
        let node = 32 * unit + 4 * p + d % 4;
        let gpu = 8 * node + t;
        assert_eq!(slot.rank, rank);
        assert_eq!(slot.gpu.get(), gpu, "rank {rank}");
        assert_eq!(
            slot.nic.map(|n| n.get()),
            Some(gpu - gpu % 2),
            "rank {rank}"
        );
    }
}

/// Where the half-node job must land.
///
/// Data is the only dimension to cut; a block is one tensor group of 4,
/// 64 to a unit. Unit `u` gets data ranks `64u .. 64u + 64`. A node holds
/// two groups in blocks 0 (positions 0–3) and 1 (positions 4–7). The
/// unit's group `s` goes to its node `s / 2`; even nodes fill block 0
/// first and odd nodes block 1 first, so that a data rank and the next
/// are on one node or in the same block.
fn check_half_nodes(slots: &[RankSlot]) {
    assert_eq!(slots.len(), GPUS as usize);
    for (rank, slot) in (0u32..).zip(slots) {
        let (t, d) = (rank % 4, rank / 4);
        let (unit, s) = (d / 64, d % 64);
        let node_in_unit = s / 2;
        let block = if node_in_unit % 2 == 0 {
            s % 2
        } else {
            1 - s % 2
        };
        let gpu = 8 * (32 * unit + node_in_unit) + 4 * block + t;
        assert_eq!(slot.gpu.get(), gpu, "rank {rank}");
        assert_eq!(
            slot.nic.map(|n| n.get()),
            Some(gpu - gpu % 2),
            "rank {rank}"
        );
    }
}

/// Every rank has data peers in other units, so every unit asks for
/// 256 ranks × 400 000 Mbps × 50 % = 51 200 000 Mbps, spread over its 256
/// uplinks: 200 000 Mbps on each, within the 360 000 the index admits.
fn check_reservations(topology: &Topology, held: &[BandwidthReservation]) {
    assert_eq!(held.len(), UNITS as usize * UPLINKS_PER_UNIT);
    assert!(held.iter().all(|r| r.mbps() == 200_000));
    assert!(held.windows(2).all(|w| w[0].link() < w[1].link()));
    // Spot-check against the topology's own, slower, answer.
    let units = topology.domains_at(TopologyLevel::Leaf);
    for &unit in [units[0], units[41], units[79]].iter() {
        let uplinks = topology.uplinks(unit);
        assert_eq!(uplinks.len(), UPLINKS_PER_UNIT);
        for link in uplinks {
            assert!(
                held.binary_search_by_key(&link, |r| r.link()).is_ok(),
                "{link}"
            );
        }
    }
}

#[test]
fn splitting_the_cluster_is_exact_and_fast() {
    let topology = cluster();
    let j = whole_nodes(topology);
    let units = topology.domains_at(TopologyLevel::Leaf).to_vec();
    let capacity: Vec<(DomainId, u32)> = units.iter().map(|&u| (u, UNIT_GPUS)).collect();
    let s = j.request.shape;
    assert_eq!(j.plan.cut_order, [ParallelDim::Pipeline, ParallelDim::Data]);

    let timing = time(
        || split(&j.plan, &s, &capacity).unwrap(),
        |parts| {
            assert_eq!(parts.len(), UNITS as usize);
            for (index, (unit, ranks)) in parts.iter().enumerate() {
                assert_eq!(*unit, units[index]);
                assert_eq!(ranks.len(), UNIT_GPUS as usize);
                assert!(ranks.is_sorted());
                // The first rank of unit u is tensor rank 0 of data rank
                // 4u in stage 0; the last is tensor rank 7 of data rank
                // 4u + 3 in stage 7.
                let u = index as u32;
                assert_eq!(ranks[0], 8 * 4 * u);
                assert_eq!(ranks[255], 7 + 8 * (4 * u + 3 + 320 * 7));
            }
        },
    );
    assert_fast(
        "min_cut::split, 20 480 ranks over 80 units",
        timing,
        LIMIT_SPLIT,
    );

    // The pipeline blocks overflowed, so no pipeline group is cut; all
    // 8 × 8 = 64 data groups are.
    let parts = split(&j.plan, &s, &capacity).unwrap();
    assert_eq!(
        crossing_groups(&j.plan, &s, &parts, ParallelDim::Pipeline),
        0
    );
    assert_eq!(crossing_groups(&j.plan, &s, &parts, ParallelDim::Tensor), 0);
    assert_eq!(crossing_groups(&j.plan, &s, &parts, ParallelDim::Data), 64);
    // One GPU short in one unit and the job no longer fits.
    let mut short = capacity.clone();
    short[17].1 = UNIT_GPUS - 1;
    assert_eq!(
        split(&j.plan, &s, &short),
        Err(ReasonCode::InsufficientCapacity)
    );
}

#[test]
fn mapping_is_exact_fast_and_deterministic() {
    let topology = cluster();
    let snapshot = empty_snapshot(topology);
    let overlay = Overlay::new(topology);
    let mut scratch = MapScratch::new();

    // Whole nodes: no alignment to do.
    let whole = whole_nodes(topology);
    assert!(whole.plan.rail_aligned);
    let whole_selection = selection(topology, &whole);
    let timing = time(
        || map(&snapshot, &overlay, &whole, &whole_selection, &mut scratch),
        |slots| check_whole_nodes(&slots),
    );
    assert_fast("map_ranks, 20 480 ranks in whole nodes", timing, LIMIT_MAP);

    // Half nodes: every group is placed by aligned offsets.
    let half = half_nodes(topology);
    assert!(half.plan.rail_aligned);
    let half_selection = selection(topology, &half);
    let timing = time(
        || map(&snapshot, &overlay, &half, &half_selection, &mut scratch),
        |slots| check_half_nodes(&slots),
    );
    assert_fast("map_ranks, 20 480 ranks rail aligned", timing, LIMIT_MAP);
    let aligned = map(&snapshot, &overlay, &half, &half_selection, &mut scratch);
    // All 20 480 data-parallel neighbour pairs share a rail or a node,
    // the step from each unit to the next and the ring's closing step
    // included.
    assert_eq!(
        rail_alignment_bp(topology, &aligned, &half.request.shape),
        10_000
    );

    // Deterministic: a reused scratch, a fresh scratch, and a second
    // cluster and snapshot built from nothing all agree, for both jobs.
    let first = map(&snapshot, &overlay, &whole, &whole_selection, &mut scratch);
    let other_cluster = build();
    let other_snapshot = empty_snapshot(&other_cluster);
    let other_overlay = Overlay::new(&other_cluster);
    for (j, s, expected) in [
        (&whole, &whole_selection, &first),
        (&half, &half_selection, &aligned),
    ] {
        for _ in 0..2 {
            assert_eq!(&map(&snapshot, &overlay, j, s, &mut scratch), expected);
        }
        assert_eq!(
            &map(&snapshot, &overlay, j, s, &mut MapScratch::new()),
            expected
        );
        let again = map(
            &other_snapshot,
            &other_overlay,
            j,
            s,
            &mut MapScratch::new(),
        );
        assert_eq!(&again, expected);
    }
    // Mapping took nothing.
    assert!(overlay.taken().is_empty());
}

#[test]
fn bandwidth_is_exact_fast_and_deterministic() {
    let topology = cluster();
    let snapshot = empty_snapshot(topology);
    let overlay = Overlay::new(topology);
    let j = whole_nodes(topology);
    let slots = map(
        &snapshot,
        &overlay,
        &j,
        &selection(topology, &j),
        &mut MapScratch::new(),
    );

    let timing = time(
        || reserve(&snapshot, &overlay, &j, &slots),
        |held| check_reservations(topology, &held),
    );
    assert_fast(
        "bandwidth::reservations, 20 480 ranks, 80 units",
        timing,
        LIMIT_BANDWIDTH,
    );

    // The half-node job crosses in the same way and reserves the same.
    let half = half_nodes(topology);
    let half_slots = map(
        &snapshot,
        &overlay,
        &half,
        &selection(topology, &half),
        &mut MapScratch::new(),
    );
    let first = reserve(&snapshot, &overlay, &j, &slots);
    assert_eq!(reserve(&snapshot, &overlay, &half, &half_slots), first);

    // Deterministic, here and on a second cluster built from nothing.
    for _ in 0..2 {
        assert_eq!(reserve(&snapshot, &overlay, &j, &slots), first);
    }
    let other_cluster = build();
    let other_snapshot = empty_snapshot(&other_cluster);
    let other_overlay = Overlay::new(&other_cluster);
    let other_slots = map(
        &other_snapshot,
        &other_overlay,
        &j,
        &selection(&other_cluster, &j),
        &mut MapScratch::new(),
    );
    assert_eq!(
        reserve(&other_snapshot, &other_overlay, &j, &other_slots),
        first
    );

    // The ledger accepts all 20 480 reservations, and none is repeated.
    assert_eq!(snapshot.bandwidth().can_reserve(&first), Ok(()));
    let mut links: Vec<LinkId> = first.iter().map(|r| r.link()).collect();
    links.dedup();
    assert_eq!(links.len(), first.len());

    // A placement that stays inside one unit reserves nothing, and says
    // so without looking at a single link.
    let small = job(topology, shape(8, 1, 32, 1, 1), Some(comm()), any_h100());
    let unit = topology.domains_at(TopologyLevel::Leaf)[3];
    let small_slots = map(
        &snapshot,
        &overlay,
        &small,
        &common::whole(topology, unit, unit, UNIT_GPUS),
        &mut MapScratch::new(),
    );
    let timing = time(
        || reserve(&snapshot, &overlay, &small, &small_slots),
        |held| assert!(held.is_empty()),
    );
    assert_fast(
        "bandwidth::reservations, one unit, nothing crosses",
        timing,
        LIMIT_BANDWIDTH_LOCAL,
    );
}

#[test]
fn bandwidth_fails_on_the_oversubscribed_default_fabric() {
    // The generator's default of 4 spines per rail gives a unit 32
    // uplinks for 256 NICs. Half of every NIC's rate does not fit:
    // 51 200 000 / 32 = 1 600 000 Mbps per link against 360 000.
    let params = HgxSuperpodParams {
        num_sus: 4,
        nodes_per_su: 32,
        ..HgxSuperpodParams::default()
    };
    let topology = Arc::new(hgx_superpod::generate(&params).unwrap());
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let j = job(&topology, shape(8, 1, 128, 1, 1), Some(comm()), any_h100());
    let slots = map(
        &snapshot,
        &overlay,
        &j,
        &selection(&topology, &j),
        &mut MapScratch::new(),
    );
    let reason = reservations(
        &snapshot,
        &overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        &slots,
        &PlacementConfig::default(),
    )
    .unwrap_err();
    let units = topology.domains_at(TopologyLevel::Leaf);
    assert_eq!(
        (reason.code, reason.level, reason.domain),
        (
            ReasonCode::BandwidthExceeded,
            Some(TopologyLevel::Leaf),
            Some(units[0])
        )
    );
    assert!(
        reason
            .detail
            .contains("needs 1600000 Mbps and has 360000 Mbps"),
        "{}",
        reason.detail
    );
    // At a 10 % share it fits: 320 000 Mbps per link.
    let modest = PlacementConfig {
        cross_domain_share_bp: 1_000,
        ..PlacementConfig::default()
    };
    let held = reservations(
        &snapshot,
        &overlay,
        &j.plan,
        &j.request.shape,
        &j.request,
        &slots,
        &modest,
    )
    .unwrap();
    assert_eq!(held.len(), 4 * 32);
    assert!(held.iter().all(|r| r.mbps() == 320_000));
}

#[test]
fn scoring_the_cluster_is_exact_and_fast() {
    let topology = cluster();
    let snapshot = empty_snapshot(topology);
    let overlay = Overlay::new(topology);
    let ctx = PerfContext::new(topology, PerfParams::default()).unwrap();
    let j = whole_nodes(topology);
    let slots = map(
        &snapshot,
        &overlay,
        &j,
        &selection(topology, &j),
        &mut MapScratch::new(),
    );
    let timing = time(
        || {
            score(
                &ctx,
                &snapshot,
                &overlay,
                &j.plan,
                &j.request.shape,
                &j.request,
                &CandidateParts {
                    ranks: &slots,
                    spares: &[],
                },
                &Weights::default(),
                &[],
                None,
            )
        },
        |s| {
            // Shares of the bytes: Tensor 1 GiB, Pipeline 128 MiB, Data
            // 2 GiB of 3 200 MiB: 0.32, 0.04 and 0.64.
            //
            // Hops. Tensor: 0. Pipeline: a stage and the next are 4
            // nodes apart in one unit, 1 switch: 1 000 × 0.04 = 40.
            // Data: of a ring of 320, 3 steps in 4 stay in the unit
            // (1 switch) and 1 crosses (3 switches), the closing step
            // included: mean 1.5, × 0.64 = 960.
            assert_eq!(s.get(ScoreTerm::Hops), 40 + 960);
            // The 64 data groups cross units: 64 000 × 0.64.
            assert_eq!(s.get(ScoreTerm::OversubCrossings), 40_960);
            // All 2 560 nodes were fully free and are taken whole.
            assert_eq!(s.get(ScoreTerm::Fragmentation), 2_560_000);
            assert_eq!(s.get(ScoreTerm::HealthRisk), 0);
            assert_eq!(s.get(ScoreTerm::RailMisalignment), 0);
            assert_eq!(s.total, 100 * 1_000 + 400 * 40_960 + 200 * 2_560_000);
        },
    );
    assert_fast("scoring::score, 20 480 ranks", timing, LIMIT_SCORE);
}

// The bounds. Each is about ten times the slowest median seen in a debug
// build on the development machine, given in the comment with the release
// figure after it: wide enough for a slow or busy machine, tight enough
// to catch code that has become an order of magnitude slower.

/// `min_cut::split` of 20 480 ranks over 80 units. 2.6 ms; 0.3 ms.
const LIMIT_SPLIT: Duration = Duration::from_millis(30);
/// `map_ranks` for 20 480 ranks, 2 µs a rank. 41 ms; 2.5 ms.
const LIMIT_MAP: Duration = Duration::from_millis(400);
/// `bandwidth::reservations` for 20 480 crossing ranks and 20 480
/// uplinks, out of 40 960 links. 42 ms; 2.9 ms.
const LIMIT_BANDWIDTH: Duration = Duration::from_millis(400);
/// The same for 256 ranks that stay in one unit. 0.08 ms; 0.003 ms.
const LIMIT_BANDWIDTH_LOCAL: Duration = Duration::from_millis(2);
/// `scoring::score` for 20 480 ranks, five terms. 64 ms; 5.9 ms.
const LIMIT_SCORE: Duration = Duration::from_millis(600);
