//! Property test: any history of delta batches leaves a snapshot whose
//! incremental indexes equal a recount, whose occupancy is exactly what
//! its allocations say, and which refused batches never touched.

mod common;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::{Config, TestCaseError, TestRunner};
use topsched_index::{occupies, ClusterSnapshot, Delta, DeltaBatch, Occupancy};
use topsched_model::allocation::AllocationState;
use topsched_model::health::{ComponentRef, HealthState};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, Revision, SwitchId};
use topsched_model::reservation::ReservationState;
use topsched_topology::Topology;

use common::{alloc, allocation, record, reservation, reservation_id, small_clusters};

const CASES_PER_CLUSTER: u32 = 32;
const MAX_BATCHES: usize = 24;
const ALLOCATIONS: [&str; 5] = ["job-a", "job-b", "job-c", "job-d", "job-e"];
const RESERVATIONS: [&str; 3] = ["res-a", "res-b", "res-c"];

/// One delta, with indexes to be reduced modulo what the cluster has.
#[derive(Clone, Debug)]
enum Op {
    Add {
        id: u8,
        first: u32,
        stride: u32,
        ranks: u8,
        spares: u8,
        links: Vec<(u32, u16)>,
        state: u8,
    },
    Remove {
        id: u8,
    },
    Move {
        id: u8,
        state: u8,
    },
    Reserve {
        id: u8,
        domain: u32,
        gpus: u32,
        state: u8,
    },
    Unreserve {
        id: u8,
    },
    MoveReservation {
        id: u8,
        state: u8,
    },
    Health {
        kind: u8,
        index: u32,
        state: u8,
        risk: u16,
    },
}

fn op() -> impl Strategy<Value = Op> {
    let ids = 0u8..ALLOCATIONS.len() as u8;
    let reservations = 0u8..RESERVATIONS.len() as u8;
    prop_oneof![
        6 => (
            ids.clone(),
            any::<u32>(),
            1u32..7,
            1u8..5,
            0u8..3,
            vec((any::<u32>(), 1u16..400), 0..3),
            // Mostly states that hold hardware.
            prop_oneof![4 => 0u8..5, 1 => 5u8..7],
        )
            .prop_map(|(id, first, stride, ranks, spares, links, state)| Op::Add {
                id, first, stride, ranks, spares, links, state,
            }),
        2 => ids.clone().prop_map(|id| Op::Remove { id }),
        5 => (ids, 0u8..7).prop_map(|(id, state)| Op::Move { id, state }),
        2 => (reservations.clone(), any::<u32>(), 1u32..9, 0u8..4).prop_map(
            |(id, domain, gpus, state)| Op::Reserve { id, domain, gpus, state }
        ),
        1 => reservations.clone().prop_map(|id| Op::Unreserve { id }),
        1 => (reservations, 0u8..4).prop_map(|(id, state)| Op::MoveReservation { id, state }),
        4 => (0u8..6, any::<u32>(), 0u8..6, 0u16..=1000).prop_map(
            |(kind, index, state, risk)| Op::Health { kind, index, state, risk }
        ),
    ]
}

fn pick(index: u32, count: usize) -> u32 {
    index % count as u32
}

fn delta(topology: &Topology, op: &Op) -> Delta {
    match op {
        Op::Add {
            id,
            first,
            stride,
            ranks,
            spares,
            links,
            state,
        } => {
            // Distinct GPUs: at most six steps of a stride below seven.
            let count = topology.gpu_count();
            let wanted = usize::from(*ranks + *spares).min(count / 7);
            let gpus: Vec<GpuId> = (0..wanted.max(1) as u32)
                .map(|i| GpuId::new(pick(first % count as u32 + i * stride, count)))
                .collect();
            let (ranks, spares) = gpus.split_at((*ranks as usize).min(gpus.len()));
            let mut bandwidth: BTreeMap<LinkId, u64> = BTreeMap::new();
            for (link, per_mille) in links {
                let link = LinkId::new(pick(*link, topology.link_count()));
                let rate = topology.link(link).unwrap().bandwidth_mbps();
                bandwidth.insert(link, (rate * u64::from(*per_mille) / 1000).max(1));
            }
            let bandwidth: Vec<(LinkId, u64)> = bandwidth.into_iter().collect();
            Delta::AddAllocation(allocation(
                ALLOCATIONS[*id as usize],
                ranks,
                spares,
                &bandwidth,
                AllocationState::ALL[*state as usize],
            ))
        }
        Op::Remove { id } => Delta::RemoveAllocation(alloc(ALLOCATIONS[*id as usize])),
        Op::Move { id, state } => Delta::SetAllocationState {
            id: alloc(ALLOCATIONS[*id as usize]),
            state: AllocationState::ALL[*state as usize],
        },
        Op::Reserve {
            id,
            domain,
            gpus,
            state,
        } => Delta::AddReservation(reservation(
            RESERVATIONS[*id as usize],
            &format!("w-{}", ALLOCATIONS[*id as usize]),
            &[(DomainId::new(pick(*domain, topology.domain_count())), *gpus)],
            ReservationState::ALL[*state as usize],
        )),
        Op::Unreserve { id } => {
            Delta::RemoveReservation(reservation_id(RESERVATIONS[*id as usize]))
        }
        Op::MoveReservation { id, state } => Delta::SetReservationState {
            id: reservation_id(RESERVATIONS[*id as usize]),
            state: ReservationState::ALL[*state as usize],
        },
        Op::Health {
            kind,
            index,
            state,
            risk,
        } => {
            let component = match kind {
                0 => ComponentRef::Gpu(GpuId::new(pick(*index, topology.gpu_count()))),
                1 => ComponentRef::Nic(NicId::new(pick(*index, topology.nic_count()))),
                2 => ComponentRef::Node(NodeId::new(pick(*index, topology.node_count()))),
                3 => ComponentRef::Link(LinkId::new(pick(*index, topology.link_count()))),
                4 => ComponentRef::Switch(SwitchId::new(pick(*index, topology.switch_count()))),
                _ => ComponentRef::Domain(DomainId::new(pick(*index, topology.domain_count()))),
            };
            Delta::Health(record(component, HealthState::ALL[*state as usize], *risk))
        }
    }
}

/// Everything wrong with `snapshot`, in words.
fn faults(snapshot: &ClusterSnapshot) -> Vec<String> {
    let mut found: Vec<String> = snapshot.check().iter().map(ToString::to_string).collect();

    // Occupancy and committed bandwidth, straight from the allocations.
    let topology = snapshot.topology();
    let mut holders: BTreeMap<GpuId, Occupancy> = BTreeMap::new();
    let mut committed = vec![0u64; topology.link_count()];
    for allocation in snapshot.allocations().values() {
        if !occupies(allocation.state()) {
            continue;
        }
        for rank in allocation.ranks() {
            if holders
                .insert(rank.gpu, Occupancy::Rank(allocation.id().clone()))
                .is_some()
            {
                found.push(format!("gpu {} is held twice", rank.gpu));
            }
        }
        for &spare in allocation.spares() {
            if holders
                .insert(spare, Occupancy::Spare(allocation.id().clone()))
                .is_some()
            {
                found.push(format!("gpu {spare} is held twice"));
            }
        }
        for held in allocation.bandwidth() {
            committed[held.link().get() as usize] += held.mbps();
        }
    }
    for gpu in topology.gpus() {
        let want = holders.get(&gpu.id).cloned().unwrap_or(Occupancy::Free);
        if snapshot.occupancy(gpu.id) != &want {
            found.push(format!(
                "gpu {}: occupancy {:?}, allocations say {want:?}",
                gpu.id,
                snapshot.occupancy(gpu.id)
            ));
        }
    }
    for link in topology.links() {
        let got = snapshot.bandwidth().committed(link.id());
        let want = committed[link.id().get() as usize];
        if got != want {
            found.push(format!(
                "link {}: committed {got}, allocations say {want}",
                link.id()
            ));
        }
    }
    found
}

#[test]
fn any_history_of_batches_leaves_a_consistent_snapshot() {
    let clusters = small_clusters();
    let (applied, refused, faulty) = (Cell::new(0u64), Cell::new(0u64), Cell::new(0u64));

    for (name, topology) in &clusters {
        let topology = Arc::new(topology.clone());
        let start =
            ClusterSnapshot::empty(topology.clone(), Arc::default(), Revision::ZERO).unwrap();
        let mut runner = TestRunner::new(Config {
            cases: CASES_PER_CLUSTER,
            failure_persistence: None,
            ..Config::default()
        });
        let batches = vec(vec(op(), 1..4), 1..=MAX_BATCHES);
        let outcome = runner.run(&batches, |batches| {
            let mut snapshot = start.clone();
            for (revision, ops) in (1u64..).zip(&batches) {
                let batch = DeltaBatch {
                    revision: Revision::new(revision),
                    deltas: ops.iter().map(|op| delta(&topology, op)).collect(),
                };
                let before = snapshot.clone();
                let problems = match snapshot.apply(&batch) {
                    Ok(next) => {
                        applied.set(applied.get() + 1);
                        snapshot = next;
                        faults(&snapshot)
                    }
                    Err(_) => {
                        refused.set(refused.get() + 1);
                        // A refused batch leaves no trace.
                        let mut problems = faults(&snapshot);
                        if snapshot.revision() != before.revision()
                            || snapshot.allocations() != before.allocations()
                            || snapshot.reservations() != before.reservations()
                            || snapshot.capacity() != before.capacity()
                        {
                            problems.push("a refused batch changed the snapshot".into());
                        }
                        problems
                    }
                };
                if let Some(first) = problems.first() {
                    faulty.set(faulty.get() + problems.len() as u64);
                    return Err(TestCaseError::fail(format!("after {batch:?}: {first}")));
                }
            }
            Ok(())
        });
        assert!(outcome.is_ok(), "{name}: {outcome:?}");
    }

    println!(
        "snapshot run: {} clusters, {} batches applied, {} refused, {} faults",
        clusters.len(),
        applied.get(),
        refused.get(),
        faulty.get()
    );
    assert_eq!(faulty.get(), 0);
    // Both paths were really exercised.
    assert!(applied.get() > 200, "applied {}", applied.get());
    assert!(refused.get() > 200, "refused {}", refused.get());
}
