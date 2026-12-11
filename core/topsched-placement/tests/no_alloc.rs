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
use topsched_placement::search::beam::Beam;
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

// ---------------------------------------------------------------------
// Mapping
// ---------------------------------------------------------------------

use common::{any_h100, data_comm, empty_snapshot, hgx, job, whole, GIB};
use topsched_model::ids::GpuId;
use topsched_placement::rank_map::affinity::{choose_nic, local_index, pick_in_nvlink_domain};
use topsched_placement::rank_map::rail_align::rail_alignment_bp;
use topsched_placement::{map_ranks, MapScratch};

#[test]
fn picking_gpus_allocates_nothing_beyond_out() {
    let m = mini();
    // Held GPUs, bad health and a risk order, so that the preference
    // sort runs as well as the plain path.
    let snapshot = snapshot_with(
        &m.topology,
        vec![
            record(ComponentRef::Gpu(gpu(6)), HealthState::Quarantined),
            record(ComponentRef::Gpu(gpu(7)), HealthState::Degraded),
        ],
        vec![running("other", &gpus([1]), &[])],
        vec![],
    );
    let overlay = Overlay::new(&m.topology);
    let j = job(&m.topology, shape(1, 1, 1, 1, 1), None, any_h100());
    // Room for a whole NVLink domain: `out` never has to grow.
    let mut out: Vec<GpuId> = Vec::with_capacity(16);

    let (count, picked) = allocations_in(|| {
        let mut picked = 0;
        for &domain in &m.nvl {
            for (groups, size, offsets) in [
                (1, 2, None),
                (2, 2, None),
                (1, 3, None),
                (1, 4, None),
                (1, 5, None),
                (1, 2, Some(&[0u8, 1][..])),
                (1, 2, Some(&[2u8, 3][..])),
                (1, 2, Some(&[7u8, 9][..])),
            ] {
                out.clear();
                let result = pick_in_nvlink_domain(
                    &snapshot, &overlay, &j.filters, domain, groups, size, offsets, &mut out,
                );
                picked += usize::from(black_box(result).is_ok());
            }
        }
        for g in 0..20 {
            black_box(choose_nic(&snapshot, &j.filters, gpu(g)));
            black_box(local_index(&m.topology, gpu(g)));
        }
        picked
    });
    assert_eq!(count, 0);
    // The work was real: some picks succeeded and some did not.
    assert!((8..40).contains(&picked), "{picked}");
    assert_eq!(out.capacity(), 16);
}

#[test]
fn a_warm_mapper_allocates_only_its_slots() {
    // tp 4 × dp 8 = 32 ranks, rail aligned, on an HGX unit of 4 nodes.
    let topology = hgx(1, 4);
    let unit = topology.domains_at(TopologyLevel::Leaf)[0];
    let snapshot = empty_snapshot(&topology);
    let overlay = Overlay::new(&topology);
    let s = shape(4, 1, 8, 1, 1);
    let j = job(&topology, s, Some(data_comm(GIB)), any_h100());
    assert!(j.plan.rail_aligned);
    let selection = whole(&topology, unit, unit, 32);
    let mut scratch = MapScratch::new();
    let mut run = || {
        map_ranks(
            &snapshot,
            &overlay,
            &j.filters,
            &j.plan,
            &s,
            &j.request,
            &selection,
            &mut scratch,
        )
        .unwrap()
    };

    // The first call sizes the scratch.
    let (cold, first) = allocations_in(&mut run);
    for _ in 0..3 {
        let (warm, slots) = allocations_in(&mut run);
        // One vector of slots and one role name per slot.
        assert_eq!(warm, 1 + 32);
        assert!(cold > warm);
        assert_eq!(slots, first);
    }
    // Measuring the alignment of the result allocates nothing.
    let (count, bp) = allocations_in(|| rail_alignment_bp(&topology, &first, &s));
    assert_eq!((count, bp), (0, 10_000));
}

#[test]
fn a_beam_allocates_only_when_it_is_made() {
    // Room for its width up front: one allocation.
    let (made, mut beam) = allocations_in(|| Beam::<u32, u32>::new(8));
    assert_eq!(made, 1);
    // Pushing far more than it keeps, clearing, draining and pushing
    // again: none.
    let (count, kept) = allocations_in(|| {
        let mut kept = 0u32;
        for round in 0..4u32 {
            for i in 0..1_000u32 {
                let cost = u64::from(i.wrapping_mul(2_654_435_761) % 97);
                black_box(beam.push(cost, i, i + round));
                black_box(beam.accepts(cost, &i));
            }
            assert!(beam.is_full());
            black_box(beam.best());
            black_box(beam.worst_cost());
            if round % 2 == 0 {
                beam.clear();
            } else {
                kept += beam.drain_sorted().count() as u32;
            }
            assert!(beam.is_empty());
        }
        kept
    });
    assert_eq!(count, 0);
    assert_eq!(kept, 16);
    // Taking the items out of a full beam for good: none either.
    for i in 0..20u32 {
        beam.push(u64::from(20 - i), i, i);
    }
    let (count, best) = allocations_in(|| beam.into_sorted().next());
    assert_eq!(count, 0);
    assert_eq!(best, Some(19));
    // A beam of width zero needs no memory at all.
    assert_eq!(allocations_in(|| Beam::<u32, u32>::new(0)).0, 0);
}
