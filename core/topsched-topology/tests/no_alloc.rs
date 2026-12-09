//! The hot-path queries must not allocate.
//!
//! This binary installs a global allocator that counts allocations per
//! thread, so tests running in parallel do not disturb each other's counts.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use common::Cluster;
use topsched_model::topology::TopologyLevel;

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

/// The number of allocations this thread makes while running `work`.
fn allocations_in(work: impl FnOnce()) -> u64 {
    let before = ALLOCATIONS.with(Cell::get);
    work();
    ALLOCATIONS.with(Cell::get) - before
}

#[test]
fn the_counter_sees_allocations() {
    assert_eq!(allocations_in(|| ()), 0);
    assert_eq!(allocations_in(|| drop(black_box(Box::new(7_u64)))), 1);
    let grown = allocations_in(|| {
        let mut v = black_box(Vec::with_capacity(1));
        v.extend([1_u64, 2, 3, 4, 5, 6, 7, 8, 9]);
        black_box(v);
    });
    assert!(
        grown >= 2,
        "expected an allocation and a regrowth, saw {grown}"
    );
}

#[test]
fn network_hops_does_not_allocate() {
    let (t, ids) = Cluster::new().build();
    let gpus: Vec<_> = t.gpus().map(|g| g.id).collect();
    let mut total = 0_u32;
    let mut pairs = 0_u32;
    let allocations = allocations_in(|| {
        for &a in &gpus {
            for &b in &gpus {
                if let Some(hops) = black_box(t.network_hops(black_box(a), black_box(b))) {
                    total += u32::from(hops);
                }
                pairs += 1;
            }
        }
    });
    assert_eq!(allocations, 0);
    // The loop did real work: every pair, covering every distance class.
    assert_eq!(pairs, 256);
    // 64 pairs at 0 hops, 32 at 1, 64 at 3 and 96 at 5.
    assert_eq!(total, 32 + 64 * 3 + 96 * 5);
    assert_eq!(t.network_hops(ids.gpus[0][0], ids.gpus[3][0]), Some(5));
}

#[test]
fn network_hops_does_not_allocate_when_there_is_no_path() {
    let mut c = Cluster::new();
    let a = common::host(&mut c.b, c.leaves[0], None, &[0]);
    let b = common::host(&mut c.b, c.leaves[0], None, &[1]);
    common::link(
        &mut c.b,
        common::nic(a.nics[0]),
        common::sw(c.leaf_switches[0][0]),
    );
    common::link(
        &mut c.b,
        common::nic(b.nics[0]),
        common::sw(c.leaf_switches[0][1]),
    );
    let (t, _) = c.build();
    let mut answer = Some(0);
    let allocations = allocations_in(|| answer = black_box(t.network_hops(a.gpu, b.gpu)));
    assert_eq!(allocations, 0);
    assert_eq!(answer, None);
}

#[test]
fn table_lookups_do_not_allocate() {
    let (t, ids) = Cluster::new().build();
    let allocations = allocations_in(|| {
        for level in TopologyLevel::ALL {
            black_box(t.ancestor(ids.pcie[1][1], level));
            black_box(t.gpu_ancestor(ids.gpus[2][3], level));
        }
        black_box(t.lca(ids.pcie[0][0], ids.pcie[3][1]));
        black_box(t.lca_level(ids.pcie[0][0], ids.pcie[2][1]));
        black_box(t.same_nvlink_domain(ids.gpus[0][0], ids.gpus[0][1]));
        black_box(t.leaf_distance(ids.leaf_switches[0][0], ids.leaf_switches[2][0]));
        black_box(t.gpus_in(ids.site));
        black_box(t.nodes_in(ids.leaves[0]));
        black_box(t.children(ids.site));
        black_box(t.nics_of(ids.gpus[1][0]));
        black_box(t.links_of(common::sw(ids.core_switches[0])));
        black_box(t.domains_at(TopologyLevel::Leaf));
    });
    assert_eq!(allocations, 0);
}
