//! Property test: after any sequence of operations, every answer the
//! indexes give equals a recount from scratch.
//!
//! The run is measured as well as asserted: the test counts the cases
//! and operations it ran, the answers it compared and the mismatches it
//! found, prints the tally, and requires the mismatch count to be zero.

mod common;

use std::cell::{Cell, RefCell};

use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::{Config, TestCaseError, TestRunner};
use topsched_index::recount::diff;
use topsched_index::{BandwidthLedger, CapacityIndex, Indices, Occupancy, RailIndex};
use topsched_model::allocation::BandwidthReservation;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, SwitchId};
use topsched_topology::Topology;

use common::world::World;
use common::{alloc, small_clusters};

/// Random cases per cluster shape.
const CASES_PER_CLUSTER: u32 = 48;

/// Longest operation sequence in a case.
const MAX_OPS: usize = 40;

/// One operation. Indexes are reduced modulo the number of candidates.
#[derive(Clone, Debug)]
enum Op {
    Health {
        kind: u8,
        index: u32,
        state: u8,
        risk: u16,
    },
    Occupy {
        gpu: u32,
        allocation: u8,
        spare: bool,
    },
    Release {
        gpu: u32,
        /// Release as the GPU's holder if it has one; otherwise, or when
        /// unset, as `allocation`, which may well be the wrong one.
        as_holder: bool,
        allocation: u8,
    },
    AddClaim {
        domain: u32,
        gpus: u32,
        model: Option<u8>,
    },
    RemoveClaim {
        which: u32,
    },
    Reserve {
        /// Link and per-mille of its line rate.
        items: Vec<(u32, u16)>,
    },
    ReleaseBandwidth {
        which: u32,
    },
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        6 => (0u8..7, any::<u32>(), 0u8..6, 0u16..=1000).prop_map(|(kind, index, state, risk)| {
            Op::Health { kind, index, state, risk }
        }),
        6 => (any::<u32>(), 0u8..4, any::<bool>()).prop_map(|(gpu, allocation, spare)| {
            Op::Occupy { gpu, allocation, spare }
        }),
        4 => (any::<u32>(), any::<bool>(), 0u8..4).prop_map(|(gpu, as_holder, allocation)| {
            Op::Release { gpu, as_holder, allocation }
        }),
        2 => (any::<u32>(), 1u32..20, proptest::option::of(any::<u8>())).prop_map(
            |(domain, gpus, model)| Op::AddClaim { domain, gpus, model }
        ),
        1 => any::<u32>().prop_map(|which| Op::RemoveClaim { which }),
        3 => vec((any::<u32>(), 1u16..500), 1..5).prop_map(|items| Op::Reserve { items }),
        1 => any::<u32>().prop_map(|which| Op::ReleaseBandwidth { which }),
    ]
}

fn pick(index: u32, count: usize) -> u32 {
    index % u32::try_from(count).unwrap()
}

fn component(topology: &Topology, planes: &[PlaneId], kind: u8, index: u32) -> ComponentRef {
    match kind {
        0 => ComponentRef::Gpu(GpuId::new(pick(index, topology.gpu_count()))),
        1 => ComponentRef::Nic(NicId::new(pick(index, topology.nic_count()))),
        2 => ComponentRef::Node(NodeId::new(pick(index, topology.node_count()))),
        3 => ComponentRef::Link(LinkId::new(pick(index, topology.link_count()))),
        4 => ComponentRef::Switch(SwitchId::new(pick(index, topology.switch_count()))),
        5 => ComponentRef::Plane(planes[pick(index, planes.len()) as usize]),
        _ => ComponentRef::Domain(DomainId::new(pick(index, topology.domain_count()))),
    }
}

/// What one case added to the tally.
#[derive(Default)]
struct Tally {
    operations: u64,
    comparisons: u64,
    mismatches: Vec<String>,
}

/// Runs `ops` on a fresh world, recounting after every operation.
fn run_case(topology: &Topology, ops: &[Op]) -> Tally {
    let mut world = World::new(topology.clone());
    let mut planes: Vec<PlaneId> = topology.nics().map(|nic| nic.plane()).collect();
    planes.sort();
    planes.dedup();
    let allocations = ["job-a", "job-b", "job-c", "job-d"].map(alloc);
    let mut held: Vec<Vec<BandwidthReservation>> = Vec::new();
    let mut tally = Tally::default();

    let recount = |world: &mut World, tally: &mut Tally, after: &dyn std::fmt::Debug| {
        let report = world.check();
        tally.comparisons += report.comparisons;
        tally.mismatches.extend(
            report
                .mismatches
                .into_iter()
                .map(|line| format!("after {after:?}: {line}")),
        );
    };
    recount(&mut world, &mut tally, &"construction");

    for op in ops {
        match op {
            Op::Health {
                kind,
                index,
                state,
                risk,
            } => {
                let component = component(topology, &planes, *kind, *index);
                world.set_health(component, HealthState::ALL[*state as usize], *risk);
            }
            Op::Occupy {
                gpu,
                allocation,
                spare,
            } => {
                let gpu = GpuId::new(pick(*gpu, topology.gpu_count()));
                let holder = allocations[*allocation as usize].clone();
                let occupancy = if *spare {
                    Occupancy::Spare(holder)
                } else {
                    Occupancy::Rank(holder)
                };
                let _ = world.occupy(gpu, occupancy);
            }
            Op::Release {
                gpu,
                as_holder,
                allocation,
            } => {
                let gpu = GpuId::new(pick(*gpu, topology.gpu_count()));
                let holder = world.occupancy[gpu.get() as usize].holder().cloned();
                let expected = holder
                    .filter(|_| *as_holder)
                    .unwrap_or_else(|| allocations[*allocation as usize].clone());
                let _ = world.release(gpu, expected);
            }
            Op::AddClaim {
                domain,
                gpus,
                model,
            } => {
                let domain = DomainId::new(pick(*domain, topology.domain_count()));
                let model = model.map(|m| {
                    let models = world.models();
                    models[usize::from(m) % models.len()].clone()
                });
                world.add_claim(domain, *gpus, model);
            }
            Op::RemoveClaim { which } => {
                if !world.claims.is_empty() {
                    world.remove_claim(pick(*which, world.claims.len()) as usize);
                }
            }
            Op::Reserve { items } => {
                let reservations: Vec<BandwidthReservation> = items
                    .iter()
                    .map(|(link, per_mille)| {
                        let link = LinkId::new(pick(*link, topology.link_count()));
                        let rate = topology.link(link).unwrap().bandwidth_mbps();
                        let mbps = (rate * u64::from(*per_mille) / 1000).max(1);
                        BandwidthReservation::new(link, mbps).unwrap()
                    })
                    .collect();
                if world.reserve(&reservations).is_ok() {
                    held.push(reservations);
                }
            }
            Op::ReleaseBandwidth { which } => {
                if !held.is_empty() {
                    let reservations = held.swap_remove(pick(*which, held.len()) as usize);
                    world.release_bandwidth(&reservations);
                }
            }
        }
        tally.operations += 1;
        recount(&mut world, &mut tally, op);
    }

    // The indexes built afresh from where the case ended equal the ones
    // kept up to date along the way — which the recounts above tied to
    // the definitions. This is what `recount` and `diff` rest on.
    let drift = rebuilt_differences(&world);
    tally.comparisons += 1;
    tally.mismatches.extend(drift);
    tally
}

/// Rebuilds capacity, rails and bandwidth with their constructors from
/// the world's final state and lists where they differ from its
/// incrementally maintained indexes.
fn rebuilt_differences(world: &World) -> Vec<String> {
    let topology = &world.topology;
    let mut capacity = CapacityIndex::new(topology, &world.health);
    for (gpu, occupancy) in (0u32..).zip(&world.occupancy) {
        if !occupancy.is_free() {
            capacity
                .occupy(topology, GpuId::new(gpu), occupancy.clone())
                .unwrap();
        }
    }
    for (claim, model) in &world.claims {
        capacity.add_claim(topology, claim, model.clone()).unwrap();
    }
    let rails = RailIndex::new(topology, &world.health, &capacity);
    let mut bandwidth = BandwidthLedger::new(topology, &world.health, &world.config).unwrap();
    let held: Vec<BandwidthReservation> = (0u32..)
        .zip(&world.committed)
        .filter(|(_, mbps)| **mbps > 0)
        .map(|(link, mbps)| BandwidthReservation::new(LinkId::new(link), *mbps).unwrap())
        .collect();
    bandwidth.restore(&held).unwrap();

    let rebuilt = Indices {
        health: world.health.clone(),
        capacity,
        rails,
        bandwidth,
    };
    let kept = Indices {
        health: world.health.clone(),
        capacity: world.capacity.clone(),
        rails: world.rails.clone(),
        bandwidth: world.ledger.clone(),
    };
    let differences = diff(&rebuilt, &kept, topology);
    // `diff` and `==` must agree on whether there is a difference.
    assert_eq!(differences.is_empty(), rebuilt == kept);
    differences
        .iter()
        .map(|mismatch| format!("rebuilt vs kept: {mismatch}"))
        .collect()
}

/// The headline test: the property holds on every cluster shape, and the
/// measured mismatch count is exactly zero.
#[test]
fn property_runs_measure_zero_mismatches() {
    let clusters = small_clusters();
    let cases = Cell::new(0u64);
    let operations = Cell::new(0u64);
    let comparisons = Cell::new(0u64);
    let mismatches = Cell::new(0u64);
    let examples = RefCell::new(Vec::new());

    for (name, topology) in &clusters {
        let mut runner = TestRunner::new(Config {
            cases: CASES_PER_CLUSTER,
            failure_persistence: None,
            ..Config::default()
        });
        let outcome = runner.run(&vec(op(), 1..=MAX_OPS), |ops| {
            let tally = run_case(topology, &ops);
            cases.set(cases.get() + 1);
            operations.set(operations.get() + tally.operations);
            comparisons.set(comparisons.get() + tally.comparisons);
            mismatches.set(mismatches.get() + tally.mismatches.len() as u64);
            match tally.mismatches.first() {
                None => Ok(()),
                Some(first) => {
                    examples.borrow_mut().push(format!("{name}: {first}"));
                    Err(TestCaseError::fail(first.clone()))
                }
            }
        });
        assert!(
            outcome.is_ok(),
            "{name}: the indexes disagree with a recount: {outcome:?}"
        );
    }

    println!(
        "property run: {} clusters, {} cases, {} operations, {} answers compared, {} mismatches",
        clusters.len(),
        cases.get(),
        operations.get(),
        comparisons.get(),
        mismatches.get()
    );
    assert_eq!(
        mismatches.get(),
        0,
        "mismatches found, for example: {:?}",
        examples.borrow().first()
    );
    // Zero mismatches means something only if the run really happened.
    assert_eq!(
        cases.get(),
        u64::from(CASES_PER_CLUSTER) * clusters.len() as u64
    );
    assert!(operations.get() >= cases.get());
    assert!(comparisons.get() > 1_000 * cases.get());
}

/// The mismatch counter is not blind: an index changed behind the model's
/// back is caught, in every index.
#[test]
fn the_recount_notices_an_index_that_drifts() {
    for (name, topology) in small_clusters() {
        let first_gpu = GpuId::new(0);
        let first_link = LinkId::new(0);

        let mut world = World::new(topology.clone());
        assert!(world.check().mismatches.is_empty(), "{name}");

        // Capacity drifts; the rail index is not told and stays in step
        // with the model, so only capacity answers disagree.
        world
            .capacity
            .occupy(&topology, first_gpu, Occupancy::Rank(alloc("stray")))
            .unwrap();
        let report = world.check();
        assert!(
            !report.mismatches.is_empty(),
            "{name}: capacity drift missed"
        );
        assert!(
            report.mismatches.iter().all(|m| !m.contains("rail")),
            "{name}"
        );

        let mut world = World::new(topology.clone());
        world
            .ledger
            .reserve(&[BandwidthReservation::new(first_link, 1).unwrap()])
            .unwrap();
        assert_eq!(
            world.check().mismatches.len(),
            2,
            "{name}: committed and headroom"
        );

        let mut world = World::new(topology.clone());
        let record = common::record(ComponentRef::Gpu(first_gpu), HealthState::Quarantined, 9);
        world.health.apply(&topology, record);
        assert!(
            !world.check().mismatches.is_empty(),
            "{name}: health drift missed"
        );

        // The rail index alone misses an occupancy change it was not told of.
        let mut world = World::new(topology.clone());
        world.occupancy[0] = Occupancy::Rank(alloc("stray"));
        world
            .capacity
            .occupy(&topology, first_gpu, Occupancy::Rank(alloc("stray")))
            .unwrap();
        let report = world.check();
        assert!(!report.mismatches.is_empty(), "{name}: rail drift missed");
        assert!(
            report.mismatches.iter().all(|m| m.contains("rail")),
            "{name}"
        );
    }
}
