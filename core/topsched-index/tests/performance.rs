//! Speed of the single-GPU hot path.
//!
//! Occupying or releasing one GPU must average under five microseconds.
//! The test measures the average on two large clusters of different
//! shapes, prints it, and asserts the bound; it holds in debug builds,
//! which is how `cargo test` runs it.
//!
//! # What is asserted
//!
//! The calls are timed in batches of a few hundred, and each batch gives
//! one average. The test asserts the bound on the median of those batch
//! averages, for occupy and for release.
//!
//! The reason is that this is a wall-clock measurement. On a machine
//! with more runnable processes than cores, the test is interrupted for
//! whole scheduler time slices, and the mean over all calls then measures
//! the machine rather than the code: it was seen to swing from 1.5 µs to
//! 29 µs with the code unchanged. A batch is short enough to usually run
//! undisturbed, and the median ignores the batches that did not. Slower
//! code is slower in every batch, so a real regression still fails. The
//! mean over all calls is printed as well.

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use topsched_index::{CapacityIndex, HealthView, Occupancy};
use topsched_model::ids::{AllocationId, GpuId};
use topsched_model::topology::TopologyLevel;
use topsched_topology::generators::{hgx_superpod, nvl72_su, HgxSuperpodParams, Nvl72SuParams};
use topsched_topology::Topology;

use common::alloc;

/// The bound on the average cost of one occupy or one release.
const LIMIT: Duration = Duration::from_micros(5);

/// Passes over the whole cluster. Each pass occupies and then releases
/// every GPU once.
const ROUNDS: usize = 16;

/// Calls timed together. At a few microseconds each, a batch takes well
/// under a scheduler time slice.
const BATCH: usize = 256;

/// Average times of one call.
struct Timing {
    /// The median of the batch averages.
    typical: Duration,
    /// The average over every call.
    mean: Duration,
}

/// Times occupy and release over `ROUNDS × gpu_count` calls each, in an
/// order that hops between nodes.
fn measure(topology: &Topology) -> (Timing, Timing) {
    let health = HealthView::new(topology);
    let mut capacity = CapacityIndex::new(topology, &health);
    let count = topology.gpu_count();

    // A stride coprime to the GPU count visits every GPU once per pass
    // while jumping across the cluster, as real placements do.
    let stride = (1..)
        .map(|i| count / 2 + i)
        .find(|s| gcd(*s, count) == 1)
        .unwrap();
    let order: Vec<GpuId> = (0..count)
        .map(|i| GpuId::new(((i * stride) % count) as u32))
        .collect();
    let holders: Vec<AllocationId> = (0..64).map(|i| alloc(&format!("job-{i}"))).collect();
    let holder = |i: usize| holders[i % holders.len()].clone();

    let (mut occupy, mut release) = (Vec::new(), Vec::new());
    for _ in 0..ROUNDS {
        // Everything a call needs is built before the clock starts.
        let occupancies: Vec<Occupancy> = (0..count)
            .map(|i| {
                if i % 8 == 0 {
                    Occupancy::Spare(holder(i))
                } else {
                    Occupancy::Rank(holder(i))
                }
            })
            .collect();
        let expected: Vec<AllocationId> = (0..count).map(holder).collect();

        let mut occupancies = occupancies.into_iter();
        for batch in order.chunks(BATCH) {
            let start = Instant::now();
            for (&gpu, occupancy) in batch.iter().zip(&mut occupancies) {
                black_box(capacity.occupy(topology, gpu, occupancy)).unwrap();
            }
            occupy.push(start.elapsed() / batch.len() as u32);
        }
        assert_eq!(capacity.free_all_models(topology.root()), 0);

        let mut expected = expected.into_iter();
        for batch in order.chunks(BATCH) {
            let start = Instant::now();
            for (&gpu, expected) in batch.iter().zip(&mut expected) {
                black_box(capacity.release(topology, gpu, expected)).unwrap();
            }
            release.push(start.elapsed() / batch.len() as u32);
        }
        assert_eq!(capacity.free_all_models(topology.root()), count as u32);
    }

    // The work was real: the index ends exactly where it began.
    let nvlinks = topology.domains_at(TopologyLevel::NvlinkDomain).len() as u32;
    assert_eq!(capacity.fully_free_nvlink_domains(topology.root()), nvlinks);
    assert_eq!(
        capacity.fully_free_nodes(topology.root()),
        topology.node_count() as u32
    );

    // Every batch but the last of a pass is full, so the mean of the
    // batch averages is the mean over all calls to within a rounding.
    let timing = |batches: &mut Vec<Duration>| {
        batches.sort_unstable();
        Timing {
            typical: batches[batches.len() / 2],
            mean: batches.iter().sum::<Duration>() / batches.len() as u32,
        }
    };
    (timing(&mut occupy), timing(&mut release))
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

#[test]
fn one_gpu_occupy_or_release_averages_under_five_microseconds() {
    let clusters = [
        (
            "hgx_superpod, 8 192 GPUs in 1 024 single-node NVLink domains",
            hgx_superpod::generate(&HgxSuperpodParams {
                num_sus: 16,
                nodes_per_su: 64,
                ..HgxSuperpodParams::default()
            })
            .unwrap(),
        ),
        (
            "nvl72_su, 9 216 GPUs in 128 racks of 72",
            nvl72_su::generate(&Nvl72SuParams {
                num_sus: 16,
                ..Nvl72SuParams::default()
            })
            .unwrap(),
        ),
    ];
    for (name, topology) in &clusters {
        let (occupy, release) = measure(topology);
        let either = (occupy.typical + release.typical) / 2;
        println!(
            "{name}: occupy {:?}, release {:?}, either {either:?} per GPU \
             (limit {LIMIT:?}, {} build); mean of all calls: \
             occupy {:?}, release {:?}",
            occupy.typical,
            release.typical,
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            },
            occupy.mean,
            release.mean,
        );
        assert!(
            occupy.typical < LIMIT,
            "{name}: occupy averages {:?}",
            occupy.typical
        );
        assert!(
            release.typical < LIMIT,
            "{name}: release averages {:?}",
            release.typical
        );
        assert!(
            either < LIMIT,
            "{name}: occupy or release averages {either:?}"
        );
    }
}
