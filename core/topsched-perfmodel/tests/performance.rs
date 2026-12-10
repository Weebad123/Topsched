//! The 20 480-GPU benchmark: an exact estimate, made fast.
//!
//! The cluster is an HGX SuperPOD of 80 scalable units × 32 nodes × 8
//! GPUs, with default fabric settings: 400 000 Mbps NICs, 1:1 links, 4
//! spines per rail, 7 200 000 Mbps NVLink. The job fills it: tp = 8,
//! pp = 8, dp = 320, rank r on GPU r.
//!
//! # What is asserted
//!
//! * **Correctness.** The estimate equals values computed by hand, below.
//! * **Speed.** A warm [`Estimator`] must estimate the whole job in under
//!   [`LIMIT`], judged on the median of [`RUNS`] calls so that a machine
//!   busy with other tests does not decide the result. This holds in debug
//!   builds, which is how `cargo test` runs it; the times are printed.
//!
//! Each call classifies about 60 000 GPU pairs: 20 480 tensor and 20 480
//! data ring pairs and 17 920 pipeline pairs.

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{profile, GIB, MIB};
use topsched_model::ids::GpuId;
use topsched_model::shape::{Collective, CommProfile, ParallelDim, ParallelismShape};
use topsched_perfmodel::estimate::{DimCost, Estimator};
use topsched_perfmodel::{PerfContext, PerfParams, StepEstimate, Tier};
use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};
use topsched_topology::Topology;

/// The bound on the median time of one whole-cluster estimate. Measured
/// at about 40 ms in a debug build and 5 ms in release; the margin absorbs
/// slow and busy machines while still catching an order-of-magnitude
/// regression.
const LIMIT: Duration = Duration::from_millis(250);

/// Timed calls per placement.
const RUNS: usize = 15;

const GPUS: usize = 20_480;

fn cluster() -> Topology {
    let params = HgxSuperpodParams {
        num_sus: 80,
        nodes_per_su: 32,
        ..HgxSuperpodParams::default()
    };
    let topology = hgx_superpod::generate(&params).unwrap();
    assert_eq!(topology.gpu_count(), GPUS);
    topology
}

fn job() -> (ParallelismShape, CommProfile) {
    let shape = ParallelismShape::new(8, 8, 320, 1, 1).unwrap();
    assert_eq!(shape.world_size() as usize, GPUS);
    let comm = profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, GIB),
        (ParallelDim::Data, Collective::AllReduce, 2 * GIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, 128 * MIB),
    ]);
    (shape, comm)
}

/// Rank r = tp_i + 8·(dp_i + 320·pp_i) on GPU r, which is GPU tp_i of
/// node dp_i + 320·pp_i. Scalable unit = node / 32.
///
/// * Tensor groups are whole nodes: NVLink at 7 200 000. Ring of 8:
///   14·1 000 + (14·1 GiB/8) × 8×10⁷ / (7.2×10⁶ × 8 000)
///   = 14 000 + 1 879 048 192 / 720 = 14 000 + 2 609 789 = 2 623 789.
/// * Data groups are GPU tp_i of 320 consecutive nodes: 10 whole units.
///   Neighbours in one unit share a leaf (Leaf); across units, and from
///   the last back to the first, they meet at a spine (3 hops, Spine).
///   All links are 1:1, so 400 000 throughout. One member per NVLink
///   domain: hierarchical is a single all-reduce of 320 at Spine, and
///   2 GiB is above the threshold, so a ring:
///   638·5 000 + (638·2 GiB/320) × 8×10⁷ / (4×10⁵ × 9 000)
///   = 3 190 000 + 1 370 094 567 424 / 14 400
///   = 3 190 000 + 95 145 456 = 98 335 456.
/// * Pipeline pairs join node n to node n + 320, 10 units apart: Spine at
///   400 000. 5 000 + 134 217 728 / 45 = 5 000 + 2 982 616 = 2 987 616.
///
/// Total 2 623 789 + 98 335 456 + 2 987 616 = 103 946 861.
fn check_identity(step: &StepEstimate) {
    let dim = |time_ns, worst_tier, bottleneck_mbps| DimCost {
        time_ns,
        worst_tier,
        bottleneck_mbps,
    };
    assert_eq!(
        step.per_dim[&ParallelDim::Tensor],
        dim(2_623_789, Tier::Nvlink, 7_200_000)
    );
    assert_eq!(
        step.per_dim[&ParallelDim::Data],
        dim(98_335_456, Tier::Spine, 400_000)
    );
    assert_eq!(
        step.per_dim[&ParallelDim::Pipeline],
        dim(2_987_616, Tier::Spine, 400_000)
    );
    assert_eq!(step.per_dim.len(), 3);
    assert_eq!(step.total_ns, 103_946_861);
    assert!(step.oversubscribed_groups.is_empty());
}

/// The median and mean of `RUNS` timed estimates, checking each result.
fn time(
    estimator: &mut Estimator<'_>,
    ranks: &[GpuId],
    check: impl Fn(&StepEstimate),
) -> (Duration, Duration) {
    let (shape, comm) = job();
    // Warm the scratch buffers.
    check(&estimator.estimate(&shape, &comm, ranks).unwrap());
    let mut times = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let start = Instant::now();
        let step = black_box(estimator.estimate(&shape, &comm, black_box(ranks))).unwrap();
        times.push(start.elapsed());
        check(&step);
    }
    times.sort_unstable();
    let mean = times.iter().sum::<Duration>() / RUNS as u32;
    (times[RUNS / 2], mean)
}

#[test]
fn twenty_thousand_gpus_exact_and_fast() {
    let topology = cluster();
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let mut estimator = Estimator::new(&ctx);

    let identity: Vec<GpuId> = (0..GPUS as u32).map(GpuId::new).collect();
    let (median, mean) = time(&mut estimator, &identity, check_identity);
    println!("20 480 GPUs, rank r on GPU r: median {median:?}, mean {mean:?}");
    assert!(
        median < LIMIT,
        "median estimate took {median:?}, over the {LIMIT:?} limit"
    );

    // Swapping whole nodes within each pipeline stage's 10 units keeps
    // every tensor group on one node and every pipeline pair 10 units
    // apart, so the estimate is unchanged; only the work order moves.
    let mut shuffled = identity.clone();
    for stage in shuffled.chunks_mut(320 * 8) {
        let nodes: Vec<Vec<GpuId>> = stage.chunks(8).map(<[GpuId]>::to_vec).collect();
        for (i, slot) in stage.chunks_mut(8).enumerate() {
            // Units in reverse order, nodes in order within a unit.
            let (unit, node) = (i / 32, i % 32);
            slot.copy_from_slice(&nodes[(9 - unit) * 32 + node]);
        }
    }
    assert_ne!(shuffled, identity);
    let (median, mean) = time(&mut estimator, &shuffled, |step| {
        // Pipeline pairs are still 10 units apart in both directions,
        // and data rings still cross units: same costs.
        assert_eq!(step.total_ns, 103_946_861);
    });
    println!("20 480 GPUs, units reversed: median {median:?}, mean {mean:?}");
    assert!(
        median < LIMIT,
        "median estimate took {median:?}, over the {LIMIT:?} limit"
    );
}
