//! The per-GPU and per-domain checks must not allocate, and a reused
//! overlay must not either.
//!
//! This binary installs a global allocator that counts allocations per
//! thread, so tests running in parallel do not disturb each other.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use common::{
    by_id, by_label, gpu, gpus, mini, record, reservation, running, shape, snapshot_with,
    training_request, workload_id, Rules,
};
use topsched_model::constraints::IsolationLevel;
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::PlaneId;
use topsched_model::topology::TopologyLevel;
use topsched_placement::search::budget::{Budget, Meter};
use topsched_placement::{FilterSet, Overlay, PlacementConfig};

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
fn filter_checks_do_not_allocate() {
    let m = mini();
    // Every kind of constraint at once, on a cluster with held GPUs, bad
    // health and reservations, so that every branch runs.
    let constraints = Rules {
        require: vec![
            by_label(TopologyLevel::Leaf, "zone", "a"),
            by_id(m.leaves[1]),
        ],
        forbid: vec![by_id(m.pcie[0][0])],
        plane: Some(PlaneId::new(0)),
        isolation: IsolationLevel::ExclusiveNode,
        min_firmware: Some("1.9".into()),
    }
    .h100();
    let request = training_request(shape(1, 1, 1, 1, 1), None, constraints);
    let filters = FilterSet::compile(&m.topology, &request, &PlacementConfig::default()).unwrap();
    let snapshot = snapshot_with(
        &m.topology,
        vec![
            record(ComponentRef::Gpu(gpu(6)), HealthState::Quarantined),
            record(ComponentRef::Gpu(gpu(7)), HealthState::Degraded),
        ],
        vec![running("other", &gpus([4]), &gpus([9]))],
        vec![reservation("r-1", "theirs", &[(m.leaves[0], 2)])],
    );
    let mut overlay = Overlay::new(&m.topology);
    let h100 = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    overlay.take(&m.topology, gpu(10), h100);

    let (count, verdicts) = allocations_in(|| {
        let mut ok = 0;
        let mut refused = 0;
        for g in 0..20 {
            match black_box(filters.gpu_ok(&snapshot, &overlay, gpu(g))) {
                Ok(()) => ok += 1,
                Err(_) => refused += 1,
            }
        }
        for domain in m.topology.domains() {
            let _ = black_box(filters.domain_admissible(&m.topology, domain.id()));
            let _ = black_box(filters.isolation_ok(&snapshot, &overlay, domain.id()));
        }
        (ok, refused)
    });
    assert_eq!(count, 0);
    // The work was real: GPUs 5, 7 (degraded, still usable), 8 and 11
    // pass, and the rest are refused.
    assert_eq!(verdicts, (4, 16));
}

#[test]
fn overlay_queries_do_not_allocate() {
    let m = mini();
    let snapshot = snapshot_with(
        &m.topology,
        vec![],
        vec![],
        vec![reservation("r-1", "theirs", &[(m.leaves[0], 2)])],
    );
    let mut overlay = Overlay::new(&m.topology);
    let h100 = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    for g in [0, 5, 9] {
        overlay.take(&m.topology, gpu(g), h100);
    }
    let job = workload_id("job");
    let (count, free) = allocations_in(|| {
        let mut free = 0;
        for domain in m.topology.domains() {
            let id = domain.id();
            black_box(overlay.taken_in(id, &GpuModel::H100Sxm));
            black_box(overlay.taken_in_idx(id, h100));
            free += overlay.effective_free(&snapshot, id, &GpuModel::H100Sxm, &job);
        }
        for g in 0..20 {
            black_box(overlay.is_taken(gpu(g)));
        }
        for &link in &m.fabric {
            black_box(overlay.extra_mbps(link));
        }
        free
    });
    assert_eq!(count, 0);
    assert!(free > 0);
}

#[test]
fn a_reused_overlay_does_not_allocate() {
    let m = mini();
    let mut overlay = Overlay::new(&m.topology);
    let h100 = overlay.model_index(&GpuModel::H100Sxm).unwrap();
    let holds: Vec<_> = m
        .fabric
        .iter()
        .map(|&link| topsched_model::allocation::BandwidthReservation::new(link, 5).unwrap())
        .collect();
    let round = |overlay: &mut Overlay| {
        for g in (0..12).chain(16..20) {
            overlay.take(&m.topology, gpu(g), h100);
        }
        overlay.add_bandwidth(&holds);
        let taken = overlay.taken_in(m.site, &GpuModel::H100Sxm);
        overlay.reset();
        taken
    };
    // The first round sizes the overlay's lists.
    let (first, taken) = allocations_in(|| round(&mut overlay));
    assert!(first > 0);
    assert_eq!(taken, 16);
    for _ in 0..3 {
        let (again, taken) = allocations_in(|| round(&mut overlay));
        assert_eq!(again, 0);
        assert_eq!(taken, 16);
    }
}

#[test]
fn metering_does_not_allocate() {
    let (count, spent) = allocations_in(|| {
        let mut meter = Meter::for_search(&Budget::default());
        while meter.charge(7).is_ok() {}
        black_box(meter.is_exhausted());
        meter.spent()
    });
    assert_eq!(count, 0);
    assert_eq!(spent, 200_000);
}
