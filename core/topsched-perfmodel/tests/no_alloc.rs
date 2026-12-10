//! `PerfContext::path` never allocates, and a warm `Estimator` allocates
//! only the `StepEstimate` it returns.
//!
//! This binary installs a global allocator that counts allocations per
//! thread, so tests running in parallel do not disturb each other.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use common::{gpus, mini, profile, GIB, MIB};
use topsched_model::ids::GpuId;
use topsched_model::shape::{Collective, ParallelDim, ParallelismShape};
use topsched_perfmodel::estimate::Estimator;
use topsched_perfmodel::{PerfContext, PerfParams};
use topsched_topology::generators::{hgx_superpod, HgxSuperpodParams};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: defers to the system allocator; the counter has no destructor
// and `try_with` tolerates a thread that is shutting down.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations_in<T>(work: impl FnOnce() -> T) -> (u64, T) {
    let before = ALLOCATIONS.with(Cell::get);
    let out = work();
    (ALLOCATIONS.with(Cell::get) - before, out)
}

#[test]
fn the_counter_sees_allocations() {
    assert_eq!(allocations_in(|| ()).0, 0);
    assert_eq!(allocations_in(|| drop(black_box(Box::new(7_u64)))).0, 1);
}

#[test]
fn path_does_not_allocate() {
    let ctx = PerfContext::new(&mini(), PerfParams::default()).unwrap();
    let (count, _) = allocations_in(|| {
        for a in 0..12 {
            for b in 0..12 {
                // Includes unreachable and foreign GPUs: errors are free too.
                let _ = black_box(ctx.path(GpuId::new(a), GpuId::new(b)));
            }
        }
    });
    assert_eq!(count, 0);
}

#[test]
fn warm_estimator_allocates_only_its_result() {
    let ctx = PerfContext::new(&mini(), PerfParams::default()).unwrap();
    let mut estimator = Estimator::new(&ctx);
    let shape = ParallelismShape::new(2, 2, 2, 1, 1).unwrap();
    let comm = profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, 64 * MIB),
        (ParallelDim::Data, Collective::AllReduce, 256 * MIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, 32 * MIB),
    ]);
    let ranks = gpus(&[0, 1, 2, 3, 4, 5, 6, 7]);

    let (cold, _) = allocations_in(|| estimator.estimate(&shape, &comm, &ranks).unwrap());
    assert!(cold > 2, "the first call sizes the scratch buffers: {cold}");
    for _ in 0..3 {
        let (warm, step) = allocations_in(|| estimator.estimate(&shape, &comm, &ranks).unwrap());
        // One B-tree node for `per_dim`, one vector of oversubscribed groups.
        assert!(!step.oversubscribed_groups.is_empty());
        assert_eq!(warm, 2);
        // Dropping the result is not counted as an allocation.
        drop(step);
    }
}

#[test]
fn warm_estimator_at_scale_allocates_only_its_result() {
    // 2 048 GPUs with no oversubscription: the result needs one node.
    let params = HgxSuperpodParams {
        num_sus: 8,
        nodes_per_su: 32,
        ..HgxSuperpodParams::default()
    };
    let topology = hgx_superpod::generate(&params).unwrap();
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    let mut estimator = Estimator::new(&ctx);
    let shape = ParallelismShape::new(8, 4, 64, 1, 1).unwrap();
    let comm = profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, GIB),
        (ParallelDim::Data, Collective::AllReduce, GIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, MIB),
    ]);
    let ranks: Vec<GpuId> = (0..2_048).map(GpuId::new).collect();

    estimator.estimate(&shape, &comm, &ranks).unwrap();
    let (warm, step) = allocations_in(|| estimator.estimate(&shape, &comm, &ranks).unwrap());
    assert!(step.oversubscribed_groups.is_empty());
    assert_eq!(warm, 1);
}
