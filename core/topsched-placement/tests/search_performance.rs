//! The placers on the 20 480-GPU benchmark: exact, fast and
//! deterministic.
//!
//! The cluster is the HGX SuperPOD of `tests/mapping_performance.rs`: 80
//! scalable units × 32 nodes × 8 H100s, so 2 560 NVLink domains of one
//! node each. GPU `g` is GPU `g % 8` of node `g / 8`; node `n` is in unit
//! `n / 32`.
//!
//! # What is asserted
//!
//! * **Correctness.** Where every replica lands is worked out from the
//!   documented order of preference and compared GPU by GPU; so is the
//!   slot table. Gang placements are checked for the properties that
//!   make them placements.
//! * **Determinism.** The same call gives the same outcomes every time,
//!   on a placer that has been used and on one that has not.
//! * **Latency.** A bound on the median time of a call, as in
//!   `tests/performance.rs`: the median ignores calls that the operating
//!   system interrupted, and the bounds hold in debug builds with room
//!   for slow machines. The measured times are printed, with the time per
//!   replica where a call places many.

mod common;

use std::collections::BTreeSet;
use std::hint::black_box;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use common::{
    any_h100, data_comm, empty_snapshot, gpus, role, running, shape, snapshot_with, workload, GIB,
};
use topsched_index::ClusterSnapshot;
use topsched_model::constraints::SparePolicy;
use topsched_model::gpu::GpuModel;
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::reasons::ReasonCode;
use topsched_model::shape::ParallelismShape;
use topsched_model::topology::TopologyLevel;
use topsched_model::workload::WorkloadKind;
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_placement::search::budget::Budget;
use topsched_placement::search::descent::MAX_NAMED_DOMAINS;
use topsched_placement::search::Placer;
use topsched_placement::{
    plan_workload, FilterSet, GangRequest, Overlay, PlacementConfig, PlacementOutcome,
    PlacementRequest, ReplicaPlacer, ScoreTerm, SlotTable, Weights, WorkloadPlan,
};
use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};
use topsched_topology::Topology;

const GPUS: u32 = 20_480;
const UNITS: u32 = 80;
const NODES: u32 = 2_560;
const NODES_PER_UNIT: u32 = 32;

/// Timed calls per measurement.
const RUNS: usize = 11;

/// The cluster and its performance context, built once for the whole
/// test binary.
fn cluster() -> &'static (Arc<Topology>, PerfContext) {
    static CLUSTER: OnceLock<(Arc<Topology>, PerfContext)> = OnceLock::new();
    CLUSTER.get_or_init(|| {
        let params = HgxSuperpodParams {
            num_sus: UNITS,
            nodes_per_su: NODES_PER_UNIT,
            spines_per_rail: 32,
            ..HgxSuperpodParams::default()
        };
        let topology = Arc::new(hgx_superpod::generate(&params).unwrap());
        assert_eq!(topology.gpu_count(), GPUS as usize);
        assert_eq!(
            topology.domains_at(TopologyLevel::NvlinkDomain).len(),
            NODES as usize
        );
        let ctx = PerfContext::from_arc(Arc::clone(&topology), PerfParams::default()).unwrap();
        (topology, ctx)
    })
}

/// A cluster in use. Of every four nodes, by `n % 4`:
///
/// * 0: all eight GPUs held;
/// * 1: GPUs 0–3 held, four free;
/// * 2 and 3: whole.
///
/// So each unit has 8 full nodes, 8 half nodes and 16 whole ones.
fn busy(topology: &Arc<Topology>) -> ClusterSnapshot {
    let in_use = (0..NODES).flat_map(|n| {
        let held = match n % 4 {
            0 => 8,
            1 => 4,
            _ => 0,
        };
        (0..held).map(move |g| n * 8 + g)
    });
    snapshot_with(
        topology,
        vec![],
        vec![running("other", &gpus(in_use), &[])],
        vec![],
    )
}

/// The request for one replica of `group` GPUs.
fn replica(group: u32) -> PlacementRequest {
    let job = workload(
        "service",
        WorkloadKind::Inference,
        vec![role("server", 1, group, None, None)],
        any_h100(),
        SparePolicy::NONE,
    );
    match plan_workload(&job).unwrap() {
        WorkloadPlan::Replicas { request, .. } => request,
        other => panic!("expected replicas, got {other:?}"),
    }
}

fn replica_placer() -> ReplicaPlacer {
    let (topology, ctx) = cluster();
    ReplicaPlacer::new(
        Arc::clone(topology),
        PlacementConfig::default(),
        Weights::default(),
        Budget::default(),
        Some(ctx.clone()),
    )
    .unwrap()
}

fn gang_placer() -> Placer {
    let (topology, ctx) = cluster();
    Placer::new(
        Arc::clone(topology),
        PlacementConfig::default(),
        Weights::default(),
        Budget::default(),
        Some(ctx.clone()),
    )
    .unwrap()
}

fn gang(s: ParallelismShape) -> GangRequest {
    let roles = vec![role(
        "worker",
        s.world_size(),
        1,
        Some(s),
        Some(data_comm(GIB)),
    )];
    let job = workload(
        "job",
        WorkloadKind::Training,
        roles,
        any_h100(),
        SparePolicy::NONE,
    );
    match plan_workload(&job).unwrap() {
        WorkloadPlan::Gang(gang) => gang,
        other => panic!("expected a gang, got {other:?}"),
    }
}

/// The GPUs of each replica placed, and `None` for the pending.
fn replica_gpus(outcomes: &[PlacementOutcome]) -> Vec<Option<Vec<u32>>> {
    outcomes
        .iter()
        .map(|outcome| match outcome {
            PlacementOutcome::Placed(placement) => {
                assert_eq!(placement.candidates.len(), 1);
                Some(
                    placement.candidates[0]
                        .ranks()
                        .iter()
                        .map(|slot| slot.gpu.get())
                        .collect(),
                )
            }
            PlacementOutcome::Pending(_) => None,
        })
        .collect()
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

/// Prints a measurement and asserts its bound.
#[track_caller]
fn assert_fast(what: &str, (median, mean): (Duration, Duration), limit: Duration) {
    println!("{what}: median {median:?}, mean {mean:?} (limit {limit:?})");
    assert!(
        median < limit,
        "{what}: median {median:?} is over the {limit:?} limit"
    );
}

/// As [`assert_fast`], for a call that places `replicas` replicas: also
/// prints and bounds the time per replica.
#[track_caller]
fn assert_fast_each(
    what: &str,
    timing: (Duration, Duration),
    replicas: u32,
    limit: Duration,
    limit_each: Duration,
) {
    assert_fast(what, timing, limit);
    let each = timing.0 / replicas;
    println!("{what}: {each:?} a replica (limit {limit_each:?})");
    assert!(
        each < limit_each,
        "{what}: {each:?} a replica is over the {limit_each:?} limit"
    );
}

// ---------------------------------------------------------------------
// The slot table
// ---------------------------------------------------------------------

#[test]
fn the_slot_table_is_exact_and_fast() {
    let (topology, _) = cluster();
    let request = replica(8);
    let filters = FilterSet::compile(topology, &request, &PlacementConfig::default()).unwrap();
    let nvlinks = topology.domains_at(TopologyLevel::NvlinkDomain);
    let units = topology.domains_at(TopologyLevel::Leaf);
    let overlay = Overlay::new(topology);
    let h100 = [GpuModel::H100Sxm];

    // Empty: every node is a slot of eight.
    let empty = empty_snapshot(topology);
    let timing = time(
        || SlotTable::build_over(&empty, &overlay, &filters, &h100, 8),
        |table| {
            assert_eq!(table.len(), NODES as usize);
            for (n, slot) in table.slots().iter().enumerate() {
                assert_eq!(slot.nvlink_domain, nvlinks[n]);
                assert_eq!(
                    (slot.usable, slot.best_node_usable, slot.node_gpus),
                    (8, 8, 8)
                );
                assert_eq!(slot.leaf, Some(units[n / NODES_PER_UNIT as usize]));
            }
        },
    );
    assert_fast(
        "SlotTable, 2 560 NVLink domains, empty",
        timing,
        LIMIT_TABLE,
    );

    // In use: groups of four fit the half and the whole nodes; groups of
    // eight the whole ones only. The full nodes are passed over on their
    // counters, without a look at their GPUs.
    let busy = busy(topology);
    let timing = time(
        || SlotTable::build_over(&busy, &overlay, &filters, &h100, 4),
        |table| {
            assert_eq!(table.len(), 1_920);
            let usable: Vec<u32> = table.slots().iter().take(6).map(|s| s.usable).collect();
            // Nodes 1, 2, 3, 5, 6, 7.
            assert_eq!(usable, [4, 8, 8, 4, 8, 8]);
            assert_eq!(table.slots()[0].nvlink_domain, nvlinks[1]);
        },
    );
    assert_fast(
        "SlotTable, 2 560 NVLink domains, in use",
        timing,
        LIMIT_TABLE,
    );
    let whole = SlotTable::build_over(&busy, &overlay, &filters, &h100, 8);
    assert_eq!(whole.len(), 1_280);
    assert!(whole.slots().iter().all(|slot| slot.usable == 8));
    // The public constructor makes its own empty overlay.
    assert_eq!(
        SlotTable::build(&busy, &filters, &GpuModel::H100Sxm, 8),
        whole
    );
}

// ---------------------------------------------------------------------
// Replicas
// ---------------------------------------------------------------------

/// Where replica `k` of eight GPUs goes on the empty cluster: the units
/// in turn, and within a unit its nodes in turn.
fn expected_node(k: u32) -> u32 {
    (k % UNITS) * NODES_PER_UNIT + k / UNITS
}

#[test]
fn one_replica_is_placed_with_low_latency() {
    // The latency that matters to a request for one more replica: the
    // whole call, slot table included.
    let (topology, _) = cluster();
    let empty = empty_snapshot(topology);
    let request = replica(8);
    let mut placer = replica_placer();
    let timing = time(
        || placer.place_replicas(&empty, &request, 1, &[]),
        |outcomes| assert_eq!(replica_gpus(&outcomes), [Some((0..8).collect::<Vec<_>>())]),
    );
    assert_fast("1 replica of 8, empty cluster", timing, LIMIT_ONE_REPLICA);

    // On the cluster in use, beside 500 replicas that already run: one
    // on the first free GPUs of each of the first 500 whole nodes.
    let busy = busy(topology);
    let four = replica(4);
    let existing: Vec<Vec<GpuId>> = (0..NODES)
        .filter(|n| n % 4 >= 2)
        .take(500)
        .map(|n| gpus(n * 8..n * 8 + 4))
        .collect();
    let already: Vec<GpuId> = existing.iter().flatten().copied().collect();
    let mut in_use = (0..NODES)
        .flat_map(|n| {
            let held = match n % 4 {
                0 => 8,
                1 => 4,
                _ => 0,
            };
            (0..held).map(move |g| GpuId::new(n * 8 + g))
        })
        .collect::<Vec<_>>();
    in_use.extend(&already);
    let crowded = snapshot_with(
        topology,
        vec![],
        vec![running("other", &in_use, &[])],
        vec![],
    );
    // The 500 replicas fill the whole nodes of units 0 to 30 (16 each)
    // and four nodes of unit 31. Unit 32 has none: the new replica goes
    // there, to its tightest node, node 32 × 32 + 1.
    let node = 32 * NODES_PER_UNIT + 1;
    let timing = time(
        || placer.place_replicas(&crowded, &four, 1, &existing),
        |outcomes| {
            assert_eq!(
                replica_gpus(&outcomes),
                [Some((node * 8 + 4..node * 8 + 8).collect::<Vec<_>>())]
            );
        },
    );
    assert_fast(
        "1 replica of 4, cluster in use, 500 siblings",
        timing,
        LIMIT_ONE_REPLICA,
    );
    // The same snapshot without the siblings: unit 0's tightest node.
    let outcomes = placer.place_replicas(&busy, &four, 1, &[]);
    assert_eq!(replica_gpus(&outcomes), [Some(vec![12, 13, 14, 15])]);
}

#[test]
fn a_replica_per_unit_is_exact_and_fast() {
    let (topology, _) = cluster();
    let empty = empty_snapshot(topology);
    let request = replica(8);
    let mut placer = replica_placer();
    let expected: Vec<Option<Vec<u32>>> = (0..UNITS)
        .map(|k| Some((k * 256..k * 256 + 8).collect()))
        .collect();
    let timing = time(
        || placer.place_replicas(&empty, &request, UNITS, &[]),
        |outcomes| assert_eq!(replica_gpus(&outcomes), expected),
    );
    assert_fast_each(
        "80 replicas of 8, empty cluster",
        timing,
        UNITS,
        LIMIT_80_REPLICAS,
        LIMIT_EACH_OF_80,
    );
    // A placer that has never placed anything gives the same outcomes.
    let outcomes = placer.place_replicas(&empty, &request, UNITS, &[]);
    assert_eq!(
        replica_placer().place_replicas(&empty, &request, UNITS, &[]),
        outcomes
    );
    // No replica has a sibling under its leaf switch.
    for outcome in &outcomes {
        let PlacementOutcome::Placed(placement) = outcome else {
            panic!("placed");
        };
        let score = placement.candidates[0].score();
        assert_eq!(score.terms[&ScoreTerm::Spread], 0);
        // A whole node: one free NVLink domain broken, nothing stranded.
        assert_eq!(score.get(ScoreTerm::Fragmentation), 1_000);
    }
}

#[test]
fn filling_the_cluster_with_replicas_is_exact_and_fast() {
    // 2 560 replicas of eight: every GPU of the cluster, and one more
    // replica that has nowhere to go.
    let (topology, _) = cluster();
    let empty = empty_snapshot(topology);
    let request = replica(8);
    let mut placer = replica_placer();
    let timing = time(
        || placer.place_replicas(&empty, &request, NODES + 1, &[]),
        |outcomes| {
            assert_eq!(outcomes.len(), NODES as usize + 1);
            for (k, outcome) in (0u32..).zip(&outcomes[..NODES as usize]) {
                let PlacementOutcome::Placed(placement) = outcome else {
                    panic!("replica {k} is pending");
                };
                let candidate = &placement.candidates[0];
                let node = expected_node(k);
                assert!(
                    candidate
                        .ranks()
                        .iter()
                        .map(|slot| slot.gpu.get())
                        .eq(node * 8..node * 8 + 8),
                    "replica {k}"
                );
                // Round `k / 80` finds that many siblings in each unit.
                assert_eq!(
                    candidate.score().terms[&ScoreTerm::Spread],
                    u64::from(k / UNITS) * 1_000,
                    "replica {k}"
                );
            }
            let PlacementOutcome::Pending(trail) = &outcomes[NODES as usize] else {
                panic!("the cluster is full");
            };
            assert_eq!(trail.reasons()[0].code, ReasonCode::InsufficientCapacity);
        },
    );
    assert_fast_each(
        "2 560 replicas of 8, the whole cluster",
        timing,
        NODES,
        LIMIT_FILL,
        LIMIT_EACH_OF_FILL,
    );
}

#[test]
fn replicas_on_a_cluster_in_use_are_exact_and_fast() {
    let (topology, _) = cluster();
    let busy = busy(topology);
    let request = replica(4);
    let mut placer = replica_placer();
    const COUNT: u32 = 200;
    let timing = time(
        || placer.place_replicas(&busy, &request, COUNT, &[]),
        |outcomes| {
            let placed = replica_gpus(&outcomes);
            assert_eq!(placed.len(), COUNT as usize);
            let mut seen = BTreeSet::new();
            let mut per_unit = vec![0u32; UNITS as usize];
            for (k, replica) in (0u32..).zip(&placed) {
                let replica = replica.as_ref().expect("there is room for every replica");
                assert_eq!(replica.len(), 4);
                let node = replica[0] / 8;
                for &g in replica {
                    // One node, a free GPU, and nobody else's.
                    assert_eq!(g / 8, node, "replica {k}");
                    assert!(busy.occupancy(GpuId::new(g)).is_free(), "replica {k}");
                    assert!(seen.insert(g), "replica {k}");
                }
                per_unit[(node / NODES_PER_UNIT) as usize] += 1;
                // The units in turn; and in each, the half nodes first,
                // which fit a group of four exactly: nodes 1, 5, 9, …
                let (unit, round) = (k % UNITS, k / UNITS);
                assert_eq!(node, unit * NODES_PER_UNIT + 1 + 4 * round, "replica {k}");
                assert_eq!(replica[0] % 8, 4, "replica {k}");
            }
            // 200 replicas over 80 units: three in the first 40, two in
            // the rest.
            assert!(per_unit[..40].iter().all(|&n| n == 3));
            assert!(per_unit[40..].iter().all(|&n| n == 2));
        },
    );
    assert_fast_each(
        "200 replicas of 4, cluster in use",
        timing,
        COUNT,
        LIMIT_200_REPLICAS,
        LIMIT_EACH_OF_200,
    );
}

#[test]
fn replicas_with_nowhere_to_go_are_turned_away_fast() {
    // Every GPU is held. The table is empty without a look at a GPU, and
    // each replica is pending at once.
    let (topology, _) = cluster();
    let full = snapshot_with(
        topology,
        vec![],
        vec![running("other", &gpus(0..GPUS), &[])],
        vec![],
    );
    let request = replica(8);
    let mut placer = replica_placer();
    let timing = time(
        || placer.place_replicas(&full, &request, 100, &[]),
        |outcomes| {
            assert_eq!(outcomes.len(), 100);
            assert!(outcomes.iter().all(|outcome| !outcome.is_placed()));
        },
    );
    assert_fast("100 replicas, full cluster", timing, LIMIT_FULL_REPLICAS);
}

// ---------------------------------------------------------------------
// Gangs
// ---------------------------------------------------------------------

#[test]
fn a_gang_of_eight_nodes_is_exact_and_fast() {
    // tp 8 × dp 8 = 64 GPUs. Every unit holds it and all are equal, so
    // the candidates tie on score and the lowest GPUs win: unit 0, nodes
    // 0 to 7.
    let (topology, _) = cluster();
    let empty = empty_snapshot(topology);
    let job = gang(shape(8, 1, 8, 1, 1));
    let mut placer = gang_placer();
    let timing = time(
        || placer.place_gang(&empty, &job),
        |outcome| {
            let PlacementOutcome::Placed(placement) = outcome else {
                panic!("the gang fits");
            };
            let candidate = &placement.candidates[0];
            assert!(candidate
                .ranks()
                .iter()
                .map(|slot| slot.gpu.get())
                .eq(0..64));
            assert_eq!(
                candidate.scope(),
                topology.domains_at(TopologyLevel::Leaf)[0]
            );
            assert!(candidate.bandwidth().is_empty());
        },
    );
    assert_fast("place_gang, 64 GPUs of 20 480", timing, LIMIT_GANG_64);
    assert!(placer.expansions() < Budget::default().max_expansions);
    assert_eq!(
        gang_placer().preview(&empty, &job),
        placer.place_gang(&empty, &job)
    );
}

#[test]
fn a_gang_of_the_whole_cluster_is_placed_within_its_budget() {
    // tp 8 × pp 8 × dp 320: every GPU there is.
    let (topology, _) = cluster();
    let empty = empty_snapshot(topology);
    let job = gang(shape(8, 8, 320, 1, 1));
    let mut placer = gang_placer();
    let timing = time(
        || placer.place_gang(&empty, &job),
        |outcome| {
            let PlacementOutcome::Placed(placement) = outcome else {
                panic!("the gang fits");
            };
            let candidate = &placement.candidates[0];
            assert_eq!(candidate.ranks().len(), GPUS as usize);
            assert_eq!(candidate.scope(), topology.root());
            assert_eq!(candidate.partitions().len(), NODES as usize);
            // Every GPU once, and every tensor group on one node.
            let mut seen = vec![false; GPUS as usize];
            for group in candidate.ranks().chunks(8) {
                let node = group[0].gpu.get() / 8;
                for slot in group {
                    assert_eq!(slot.gpu.get() / 8, node);
                    assert!(!std::mem::replace(&mut seen[slot.gpu.get() as usize], true));
                }
            }
            assert!(!candidate.bandwidth().is_empty());
        },
    );
    assert_fast("place_gang, all 20 480 GPUs", timing, LIMIT_GANG_ALL);
    // The default budget is enough for the largest job there can be.
    assert!(placer.expansions() < Budget::default().max_expansions);
}

#[test]
fn a_gang_that_cannot_be_placed_is_turned_away_fast() {
    // Every GPU is held and the job wants one. Every domain of every
    // level fails its scope test: 15 441 of them.
    let (topology, _) = cluster();
    let full = snapshot_with(
        topology,
        vec![],
        vec![running("other", &gpus(0..GPUS), &[])],
        vec![],
    );
    let job = gang(shape(1, 1, 1, 1, 1));
    let domains = topology.domain_count();
    let levels: BTreeSet<TopologyLevel> = topology.domains().map(|d| d.level()).collect();
    let mut placer = gang_placer();
    let timing = time(
        || placer.place_gang(&full, &job),
        |outcome| {
            let PlacementOutcome::Pending(trail) = outcome else {
                panic!("nothing is free");
            };
            // Every domain is in the trail: the first of each level by
            // name, the rest counted.
            let counted: u64 = trail.reasons().iter().map(|r| u64::from(r.count)).sum();
            assert_eq!(counted, domains as u64);
            assert!(trail
                .reasons()
                .iter()
                .all(|r| r.code == ReasonCode::InsufficientCapacity));
            assert!(trail.len() <= levels.len() * (MAX_NAMED_DOMAINS + 1));
            let named: Vec<DomainId> = trail.reasons().iter().filter_map(|r| r.domain).collect();
            assert_eq!(
                named.len(),
                trail.reasons().iter().filter(|r| r.count == 1).count()
            );
        },
    );
    assert_fast(
        "place_gang, 1 GPU, full cluster",
        timing,
        LIMIT_GANG_PENDING,
    );
    assert_eq!(placer.expansions(), domains as u64);
}

// The bounds. Each is about ten times the slowest median seen in a debug
// build on the development machine, given in the comment with the release
// figure after it: wide enough for a slow or busy machine, tight enough
// to catch code that has become an order of magnitude slower.

/// `SlotTable::build_over` on 2 560 NVLink domains. 3.8 ms; 0.7 ms.
const LIMIT_TABLE: Duration = Duration::from_millis(40);
/// One call for one replica, slot table included. 5.2 ms; 1.8 ms.
const LIMIT_ONE_REPLICA: Duration = Duration::from_millis(50);
/// One call for 80 replicas. 16 ms; 3 ms.
const LIMIT_80_REPLICAS: Duration = Duration::from_millis(150);
/// The same, per replica. 205 µs; 40 µs.
const LIMIT_EACH_OF_80: Duration = Duration::from_millis(2);
/// One call for 2 561 replicas. 215 ms; 50 ms.
const LIMIT_FILL: Duration = Duration::from_millis(2_000);
/// The same, per replica. 84 µs; 20 µs.
const LIMIT_EACH_OF_FILL: Duration = Duration::from_micros(800);
/// One call for 200 replicas on the cluster in use. 24 ms; 4 ms.
const LIMIT_200_REPLICAS: Duration = Duration::from_millis(250);
/// The same, per replica. 120 µs; 20 µs.
const LIMIT_EACH_OF_200: Duration = Duration::from_micros(1_200);
/// One call for 100 replicas on a full cluster. 0.35 ms; 0.18 ms.
const LIMIT_FULL_REPLICAS: Duration = Duration::from_millis(4);
/// `place_gang` for 64 GPUs. 8.3 ms; 3 ms.
const LIMIT_GANG_64: Duration = Duration::from_millis(80);
/// `place_gang` for all 20 480 GPUs. 272 ms; 60 ms.
const LIMIT_GANG_ALL: Duration = Duration::from_millis(2_500);
/// `place_gang` for a job nothing has room for. 9.8 ms; 2.7 ms.
const LIMIT_GANG_PENDING: Duration = Duration::from_millis(100);
