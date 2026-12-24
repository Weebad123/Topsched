//! The frame is accurate, and fast enough.
//!
//! Accurate: on clusters of every family with allocations in every
//! state, spares, reservations and health records at every level, the
//! state of every cell is what a recount says that is written here, on
//! its own, from the rules — and not from the scheduler's health view,
//! which the frame uses. The share of cells that agree is measured and
//! asserted to be all of them.
//!
//! Fast enough: on an HGX SuperPOD of 20 480 GPUs at 70 % occupancy
//! with 2 000 allocations, `Frame::build` takes under 10 ms in a
//! release build.

#[path = "../benches/support/cluster.rs"]
mod cluster;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use topsched_testkit::fixtures;
use topsched_testkit::gen::{
    allocation_of, health_noise, occupancy, random_spec, Family, OccupancyPattern, ScaleBounds,
};
use topsched_testkit::harness::{Failure, PropertyRun};
use topsched_testkit::Rng;
use topsched_viz::model::{
    CellState, EventKind, EventRow, Frame, FrameInput, JobSlots, Layout, PendingRow, QueueRow,
    StateCounts, MAX_RECENT_EVENTS, OTHER_SLOT,
};
use topsched_viz::topsched_core::cycle::{DecisionKind, DecisionRecord};
use topsched_viz::topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_viz::topsched_core::model::health::{
    ComponentRef, HealthRecord, HealthState, Placeability, RiskScore,
};
use topsched_viz::topsched_core::model::ids::{
    AllocationId, Attempt, DomainId, Epoch, GpuId, ReservationId, Revision, Timestamp, WorkloadId,
};
use topsched_viz::topsched_core::model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_viz::topsched_core::model::topology::TopologyLevel;
use topsched_viz::topsched_core::placement::ScoreBreakdown;
use topsched_viz::topsched_core::topology::loader::from_spec;
use topsched_viz::topsched_core::topology::Topology;
use topsched_viz::VizError;

fn workload(name: &str) -> WorkloadId {
    name.parse().expect("a legal ID")
}

fn allocation_id(name: &str) -> AllocationId {
    name.parse().expect("a legal ID")
}

/// A Running allocation `alloc-{name}` of the workload `name` on
/// `gpus`.
fn running(topology: &Topology, name: &str, gpus: &[u32]) -> (AllocationId, Allocation) {
    in_state(topology, name, gpus, AllocationState::Running)
}

fn in_state(
    topology: &Topology,
    name: &str,
    gpus: &[u32],
    state: AllocationState,
) -> (AllocationId, Allocation) {
    let id = allocation_id(&format!("alloc-{name}"));
    let gpus: Vec<GpuId> = gpus.iter().copied().map(GpuId::new).collect();
    let allocation =
        allocation_of(topology, id.clone(), workload(name), &gpus, state).expect("an allocation");
    (id, allocation)
}

fn reservation(
    name: &str,
    claims: &[(DomainId, u32)],
    state: ReservationState,
) -> (ReservationId, Reservation) {
    let id: ReservationId = format!("res-{name}").parse().expect("a legal ID");
    let claims = claims
        .iter()
        .map(|(domain, gpus)| DomainClaim::new(*domain, *gpus).expect("a claim"))
        .collect();
    let found = Reservation::new(
        id.clone(),
        workload(name),
        claims,
        Timestamp::from_millis(1_000),
        Timestamp::from_millis(60_000),
        Timestamp::from_millis(120_000),
        state,
    )
    .expect("a reservation");
    (id, found)
}

fn record(component: ComponentRef, state: HealthState) -> (ComponentRef, HealthRecord) {
    let found = HealthRecord::new(
        component,
        state,
        RiskScore::new(500).expect("a risk"),
        vec!["test".to_owned()],
        Timestamp::UNIX_EPOCH,
    );
    (component, found)
}

fn input_of(
    topology: &Arc<Topology>,
    allocations: impl IntoIterator<Item = (AllocationId, Allocation)>,
) -> FrameInput {
    let mut input = FrameInput::new(topology.clone());
    input.allocations = Arc::new(allocations.into_iter().collect());
    input.health = Some(BTreeMap::new());
    input
}

fn one_rack() -> Arc<Topology> {
    Arc::new(fixtures::one_nvl72_rack().0)
}

// ---------------------------------------------------------------------
// The recount
// ---------------------------------------------------------------------

/// A cell without its slot: slots are checked on their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Free,
    FreeAvoid,
    Down,
    Reserved,
    Committing,
    Running(u32),
    Spare,
    Releasing,
}

fn kind_of(state: CellState) -> Kind {
    match state {
        CellState::Free => Kind::Free,
        CellState::FreeAvoid => Kind::FreeAvoid,
        CellState::Down => Kind::Down,
        CellState::Reserved { .. } => Kind::Reserved,
        CellState::Committing { .. } => Kind::Committing,
        CellState::Running { rank, .. } => Kind::Running(rank),
        CellState::Spare { .. } => Kind::Spare,
        CellState::Releasing { .. } => Kind::Releasing,
    }
}

/// What each GPU's cell is to show, with the workload it is of, worked
/// out GPU by GPU from the allocations, the reservations and the
/// health records: by walking up from the GPU, and by looking through
/// everything for it. Nothing of the frame, the layout or the
/// scheduler's health view is used.
fn recount(input: &FrameInput) -> Vec<(Kind, Option<WorkloadId>)> {
    let topology = &input.topology;
    let records = input.health.as_ref();
    // The domains a GPU is in, from its PCIe switch up to the site.
    let chain = |gpu: GpuId| -> Vec<DomainId> {
        let found = topology.gpu(gpu).expect("a GPU of the cluster");
        let mut chain = Vec::new();
        let mut at = Some(found.pcie_switch);
        while let Some(domain) = at {
            chain.push(domain);
            at = topology.domain(domain).expect("a domain").parent();
        }
        chain
    };
    topology
        .gpus()
        .map(|gpu| {
            let id = gpu.id;
            // 1. Held.
            for allocation in input.allocations.values() {
                let state = allocation.state();
                if matches!(
                    state,
                    AllocationState::Released | AllocationState::RolledBack
                ) {
                    continue;
                }
                let rank = allocation.ranks().iter().find(|rank| rank.gpu == id);
                let spare = allocation.spares().contains(&id);
                let kind = match (state, rank, spare) {
                    (_, None, false) => continue,
                    (AllocationState::Releasing, _, _) => Kind::Releasing,
                    (_, None, true) => Kind::Spare,
                    (AllocationState::Running, Some(rank), _) => Kind::Running(rank.rank),
                    (_, Some(_), _) => Kind::Committing,
                };
                return (kind, Some(allocation.workload().clone()));
            }
            // 2. Health: the worst of the GPU's own record, its node's,
            //    and those of every domain it is in.
            let worst = records.map_or(Placeability::Placeable, |records| {
                let mut components = vec![ComponentRef::Gpu(id), ComponentRef::Node(gpu.node)];
                components.extend(chain(id).into_iter().map(ComponentRef::Domain));
                components
                    .iter()
                    .filter_map(|component| records.get(component))
                    .map(|record| record.state().placeability())
                    .max()
                    .unwrap_or(Placeability::Placeable)
            });
            if worst == Placeability::Excluded {
                return (Kind::Down, None);
            }
            // 3. Reserved: by the first Active reservation, in the
            //    order of their IDs, that claims a domain the GPU is in.
            let inside: BTreeSet<DomainId> = chain(id).into_iter().collect();
            for reservation in input.reservations.values() {
                if reservation.state() == ReservationState::Active
                    && reservation
                        .claims()
                        .iter()
                        .any(|claim| inside.contains(&claim.domain()))
                {
                    return (Kind::Reserved, Some(reservation.workload().clone()));
                }
            }
            // 4. Free.
            let kind = if worst == Placeability::Avoid {
                Kind::FreeAvoid
            } else {
                Kind::Free
            };
            (kind, None)
        })
        .collect()
}

/// Compares `frame` with the recount of `input`: how many cells there
/// are, and how many of them agree, in state and in whose they are.
/// Also checks the aggregates against a count of the recount.
fn agreement(frame: &Frame, input: &FrameInput) -> Result<(u64, u64), String> {
    let expected = recount(input);
    if frame.cells.len() != expected.len() {
        return Err(format!(
            "{} cells for {} GPUs",
            frame.cells.len(),
            expected.len()
        ));
    }
    let mut agree = 0_u64;
    for (cell, (kind, owner)) in frame.cells.iter().zip(&expected) {
        let slot = owner.as_ref().and_then(|workload| frame.slot_of(workload));
        let same_owner = match owner {
            None => cell.slot().is_none(),
            Some(_) => slot.is_some() && cell.slot() == slot,
        };
        agree += u64::from(kind_of(*cell) == *kind && same_owner);
    }
    // The aggregates: every NVLink domain, counted from the recount.
    let topology = &input.topology;
    let domains = topology.domains_at(TopologyLevel::NvlinkDomain);
    if frame.domains.len() != domains.len() {
        return Err(format!("{} aggregates", frame.domains.len()));
    }
    for (aggregate, domain) in frame.domains.iter().zip(domains) {
        let mut counts = StateCounts::default();
        for gpu in topology.gpus_in(*domain) {
            match expected[gpu.get() as usize].0 {
                Kind::Free => counts.free += 1,
                Kind::FreeAvoid => counts.free_avoid += 1,
                Kind::Down => counts.down += 1,
                Kind::Reserved => counts.reserved += 1,
                Kind::Committing => counts.committing += 1,
                Kind::Running(_) => counts.running += 1,
                Kind::Spare => counts.spare += 1,
                Kind::Releasing => counts.releasing += 1,
            }
        }
        let held = counts.committing + counts.running + counts.spare + counts.releasing;
        let total = topology.gpus_in(*domain).len() as u32;
        let eighths = (held * 8 / total.max(1)) as u8;
        if aggregate.domain != *domain
            || aggregate.counts != counts
            || aggregate.fill_eighths != eighths
        {
            return Err(format!(
                "the aggregate of {domain} is {aggregate:?}, not {counts:?}"
            ));
        }
    }
    Ok((expected.len() as u64, agree))
}

/// A busy cluster with everything on it: allocations in every state,
/// some with spares, reservations in every state on domains of every
/// level, and health records of GPUs, nodes and domains — or, one time
/// in eight, a source that does not know the health.
fn busy(topology: &Arc<Topology>, rng: &mut Rng) -> Result<FrameInput, String> {
    let error = |error: &dyn std::fmt::Display| error.to_string();
    let target_bp = 2_000 + rng.below(6_000) as u32;
    let pattern = *rng
        .pick(&[
            OccupancyPattern::Uniform,
            OccupancyPattern::Clustered,
            OccupancyPattern::Fragmented,
        ])
        .expect("one of three");
    let jobs = occupancy(
        topology,
        rng,
        target_bp,
        pattern,
        Timestamp::from_millis(10_000),
    )
    .map_err(|e| error(&e))?;
    const STATES: [AllocationState; 7] = [
        AllocationState::Running,
        AllocationState::Running,
        AllocationState::Committed,
        AllocationState::FabricReady,
        AllocationState::Bound,
        AllocationState::Releasing,
        AllocationState::Released,
    ];
    let mut allocations = BTreeMap::new();
    for (number, job) in jobs.iter().enumerate() {
        let had = &job.allocation;
        let state = if rng.chance(1, 20) {
            AllocationState::RolledBack
        } else {
            *rng.pick(&STATES).expect("a state")
        };
        let mut gpus = had.rank_gpus();
        // One in four gives its last GPUs up as spares.
        let spares = if gpus.len() >= 3 && rng.chance(1, 4) {
            gpus.split_off(gpus.len() - 1 - rng.below(2) as usize)
        } else {
            Vec::new()
        };
        let ranked = allocation_of(
            topology,
            had.id().clone(),
            had.workload().clone(),
            &gpus,
            state,
        )
        .map_err(|e| error(&e))?;
        let allocation = Allocation::new(
            had.id().clone(),
            // Now and then two allocations are one workload's.
            if number > 0 && rng.chance(1, 10) {
                jobs[number - 1].allocation.workload().clone()
            } else {
                had.workload().clone()
            },
            Attempt::new(0),
            Epoch::new(1),
            ranked.ranks().to_vec(),
            ranked.partitions().to_vec(),
            None,
            Vec::new(),
            spares,
            state,
        )
        .map_err(|e| error(&e))?;
        allocations.insert(had.id().clone(), allocation);
    }

    let domains: Vec<DomainId> = topology.domains().map(|domain| domain.id()).collect();
    let mut reservations = BTreeMap::new();
    for number in 0..rng.below(5) {
        let claims: Vec<(DomainId, u32)> = (0..=rng.below(2))
            .map(|_| {
                (
                    *rng.pick(&domains).expect("a domain"),
                    1 + rng.below(8) as u32,
                )
            })
            .collect::<BTreeMap<_, _>>()
            .into_iter()
            .collect();
        let state = *rng
            .pick(&[
                ReservationState::Active,
                ReservationState::Active,
                ReservationState::Active,
                ReservationState::Consumed,
                ReservationState::Expired,
                ReservationState::Cancelled,
            ])
            .expect("a state");
        let (id, found) = reservation(&format!("waiting-{number}"), &claims, state);
        reservations.insert(id, found);
    }

    let mut health = BTreeMap::new();
    let (degraded_bp, excluded_bp) = (rng.below(1_500) as u32, rng.below(1_000) as u32);
    let noise = health_noise(topology, rng, degraded_bp, excluded_bp).map_err(|e| error(&e))?;
    for found in noise {
        health.insert(found.component(), found);
    }
    let nodes: Vec<_> = topology.nodes().map(|node| node.id()).collect();
    for _ in 0..rng.below(4) {
        let state = *rng.pick(&HealthState::ALL).expect("a state");
        let component = if rng.chance(1, 2) {
            ComponentRef::Node(*rng.pick(&nodes).expect("a node"))
        } else {
            ComponentRef::Domain(*rng.pick(&domains[1..]).expect("a domain under the site"))
        };
        let (component, found) = record(component, state);
        health.insert(component, found);
    }

    let mut input = FrameInput::new(topology.clone());
    input.allocations = Arc::new(allocations);
    input.reservations = Arc::new(reservations);
    input.health = (!rng.chance(1, 8)).then_some(health);
    Ok(input)
}

// ---------------------------------------------------------------------
// Accuracy
// ---------------------------------------------------------------------

/// The measurement the crate is held to: the states of the cells match
/// the independent recount in 100 % of cells.
#[test]
fn every_cell_matches_an_independent_recount() {
    const SEEDS: u64 = 200;
    let cells = AtomicU64::new(0);
    let agreed = AtomicU64::new(0);
    let seen = [(); 8].map(|()| AtomicU64::new(0));
    PropertyRun::new("topsched-viz", "every_cell_matches_an_independent_recount")
        .seeds(SEEDS)
        .run(|seed, rng: &mut Rng| {
            let because = |why: String| Failure::because(why);
            let family = Family::ALL[(seed.0 % 4) as usize];
            let spec = random_spec(rng, family, ScaleBounds::new(16, 4_096))
                .map_err(|error| because(error.to_string()))?;
            let topology = Arc::new(from_spec(&spec).map_err(|error| because(error.to_string()))?);
            let input = busy(&topology, rng).map_err(because)?;
            let layout = Layout::new(topology.clone());
            let mut slots = JobSlots::new();
            let frame = Frame::build(&layout, &input, &mut slots);
            let (total, agree) = agreement(&frame, &input).map_err(because)?;
            if agree != total {
                return Err(because(format!("{agree} of {total} cells agree")));
            }
            if frame.health_known != input.health.is_some() {
                return Err(because(
                    "the frame is wrong about knowing the health".to_owned(),
                ));
            }
            // The same input again is the same frame, with the same
            // slots.
            let again = Frame::build(&layout, &input, &mut slots);
            if again.cells != frame.cells || !again.diff(&frame).is_empty() {
                return Err(because("the same input gave another frame".to_owned()));
            }
            cells.fetch_add(total, Ordering::Relaxed);
            agreed.fetch_add(agree, Ordering::Relaxed);
            let counts = frame.counts();
            for (count, value) in seen.iter().zip([
                counts.free,
                counts.free_avoid,
                counts.down,
                counts.reserved,
                counts.committing,
                counts.running,
                counts.spare,
                counts.releasing,
            ]) {
                count.fetch_add(u64::from(value), Ordering::Relaxed);
            }
            Ok(())
        });
    let (cells, agreed) = (cells.into_inner(), agreed.into_inner());
    let seen = seen.map(AtomicU64::into_inner);
    println!(
        "{agreed} of {cells} cells match the recount; by state \
         (free, avoid, down, reserved, committing, running, spare, releasing): {seen:?}"
    );
    assert!(cells > 50_000, "only {cells} cells were looked at");
    assert_eq!(agreed, cells, "100 % of cells");
    // Every state was there to be got wrong.
    assert!(seen.iter().all(|count| *count > 100), "{seen:?}");
}

/// The recount agrees on the fixtures too, where every rule can be
/// seen at work on a few named GPUs.
#[test]
fn the_rules_of_a_cell_on_one_rack() {
    let topology = one_rack();
    let layout = Layout::new(topology.clone());
    let rack = topology.domains_at(TopologyLevel::NvlinkDomain)[0];
    let node_of = |gpu: u32| topology.gpu(GpuId::new(gpu)).expect("a GPU").node;
    let mut allocations: Vec<(AllocationId, Allocation)> = vec![
        running(&topology, "a", &[0, 1, 2, 3]),
        in_state(&topology, "b", &[4, 5], AllocationState::Committed),
        in_state(&topology, "c", &[6], AllocationState::FabricReady),
        in_state(&topology, "d", &[7], AllocationState::Bound),
        in_state(&topology, "e", &[8, 9], AllocationState::Releasing),
        in_state(&topology, "f", &[10], AllocationState::Released),
        in_state(&topology, "g", &[11], AllocationState::RolledBack),
    ];
    // A running job with a spare.
    let (id, ranked) = running(&topology, "h", &[12, 13]);
    let with_spare = Allocation::new(
        id.clone(),
        workload("h"),
        Attempt::new(0),
        Epoch::new(1),
        ranked.ranks().to_vec(),
        ranked.partitions().to_vec(),
        None,
        Vec::new(),
        vec![GpuId::new(14)],
        AllocationState::Running,
    )
    .expect("an allocation with a spare");
    allocations.push((id, with_spare));
    let mut input = input_of(&topology, allocations);
    input.health = Some(
        [
            // Under a job: the job is shown.
            record(ComponentRef::Gpu(GpuId::new(1)), HealthState::Quarantined),
            record(ComponentRef::Gpu(GpuId::new(20)), HealthState::Quarantined),
            record(ComponentRef::Gpu(GpuId::new(21)), HealthState::Degraded),
            record(ComponentRef::Gpu(GpuId::new(22)), HealthState::Healthy),
            // A whole node: GPUs 24 to 27.
            record(ComponentRef::Node(node_of(24)), HealthState::InRepair),
            record(ComponentRef::Node(node_of(28)), HealthState::Suspect),
        ]
        .into(),
    );
    let mut slots = JobSlots::new();
    let frame = Frame::build(&layout, &input, &mut slots);
    let slot = |name: &str| frame.slot_of(&workload(name)).expect("a slot");
    let cell = |gpu: usize| frame.cells[gpu];
    assert_eq!(
        cell(0),
        CellState::Running {
            slot: slot("a"),
            rank: 0
        }
    );
    assert_eq!(
        cell(1),
        CellState::Running {
            slot: slot("a"),
            rank: 1
        }
    );
    assert_eq!(
        cell(3),
        CellState::Running {
            slot: slot("a"),
            rank: 3
        }
    );
    assert_eq!(cell(4), CellState::Committing { slot: slot("b") });
    assert_eq!(cell(6), CellState::Committing { slot: slot("c") });
    assert_eq!(cell(7), CellState::Committing { slot: slot("d") });
    assert_eq!(cell(9), CellState::Releasing { slot: slot("e") });
    assert_eq!((cell(10), cell(11)), (CellState::Free, CellState::Free));
    assert_eq!(
        cell(13),
        CellState::Running {
            slot: slot("h"),
            rank: 1
        }
    );
    assert_eq!(cell(14), CellState::Spare { slot: slot("h") });
    assert_eq!(
        (cell(20), cell(21), cell(22)),
        (CellState::Down, CellState::FreeAvoid, CellState::Free)
    );
    assert_eq!(
        [cell(24), cell(25), cell(26), cell(27)],
        [CellState::Down; 4]
    );
    assert_eq!([cell(28), cell(31)], [CellState::FreeAvoid; 2]);
    // Those that have ended have no slot.
    assert_eq!(frame.slot_of(&workload("f")), None);
    assert_eq!(frame.slot_of(&workload("g")), None);
    let aggregate = frame.domain(rack).expect("the rack");
    assert_eq!(aggregate.held_down, 1, "GPU 1 failed under its job");
    assert_eq!(aggregate.counts.total(), 72);
    assert_eq!(agreement(&frame, &input), Ok((72, 72)));

    // A reservation of the rack turns what is free in it Reserved, and
    // nothing else; one that is no longer Active turns nothing.
    let (first, second) = (
        reservation("z", &[(rack, 8)], ReservationState::Active),
        reservation("y", &[(rack, 8)], ReservationState::Active),
    );
    input.reservations = Arc::new([first, second].into());
    let reserved = Frame::build(&layout, &input, &mut slots);
    // `res-y` is before `res-z`: it is the first.
    let by = reserved.slot_of(&workload("y")).expect("a slot");
    assert_ne!(
        reserved.slot_of(&workload("z")),
        None,
        "a reserver has a slot"
    );
    for (was, is) in frame.cells.iter().zip(&reserved.cells) {
        match was {
            CellState::Free | CellState::FreeAvoid => {
                assert_eq!(*is, CellState::Reserved { slot: by });
            }
            _ => assert_eq!(is, was),
        }
    }
    assert_eq!(agreement(&reserved, &input), Ok((72, 72)));
    input.reservations =
        Arc::new([reservation("z", &[(rack, 8)], ReservationState::Expired)].into());
    let expired = Frame::build(&layout, &input, &mut slots);
    assert_eq!(expired.cells, frame.cells);

    // Health unknown: nothing is down, and the frame says so.
    input.health = None;
    let unknown = Frame::build(&layout, &input, &mut slots);
    assert!(!unknown.health_known);
    assert_eq!((unknown.counts().down, unknown.counts().free_avoid), (0, 0));
    assert_eq!(unknown.domain(rack).expect("the rack").held_down, 0);
    assert_eq!(
        unknown.gpu_detail(GpuId::new(20)).expect("a GPU").health,
        None
    );
    assert_eq!(agreement(&unknown, &input), Ok((72, 72)));
}

// ---------------------------------------------------------------------
// Slots
// ---------------------------------------------------------------------

#[test]
fn slots_are_stable_and_the_lowest_freed_is_reused() {
    let topology = one_rack();
    let layout = Layout::new(topology.clone());
    let mut slots = JobSlots::new();
    let jobs = |names: &[(&str, u32)]| {
        input_of(
            &topology,
            names
                .iter()
                .map(|(name, gpu)| running(&topology, name, &[*gpu])),
        )
    };
    let all = jobs(&[("a", 0), ("b", 1), ("c", 2), ("d", 3), ("e", 4)]);
    let first = Frame::build(&layout, &all, &mut slots);
    let slot = |frame: &Frame, name: &str| frame.slot_of(&workload(name));
    let of = |frame: &Frame| ["a", "b", "c", "d", "e", "f", "g"].map(|name| slot(frame, name));
    assert_eq!(
        of(&first),
        [Some(0), Some(1), Some(2), Some(3), Some(4), None, None]
    );
    assert_eq!(
        first.legend,
        ["a", "b", "c", "d", "e"]
            .iter()
            .enumerate()
            .map(|(slot, name)| (slot as u8, workload(name)))
            .collect::<Vec<_>>()
    );

    // Built again and again, nothing moves.
    for _ in 0..5 {
        let again = Frame::build(&layout, &all, &mut slots);
        assert_eq!(of(&again), of(&first));
        assert_eq!(again.cells, first.cells);
    }

    // `b` and `d` end: the others keep their slots.
    let fewer = Frame::build(&layout, &jobs(&[("a", 0), ("c", 2), ("e", 4)]), &mut slots);
    assert_eq!(
        of(&fewer),
        [Some(0), None, Some(2), None, Some(4), None, None]
    );
    assert_eq!(fewer.cells[2], CellState::Running { slot: 2, rank: 0 });

    // `g` comes, and then `f`: each takes the lowest slot that is free
    // when it comes — `g` the 1 that `b` had, `f` the 3.
    let more = jobs(&[("a", 0), ("c", 2), ("e", 4), ("g", 6)]);
    let with_g = Frame::build(&layout, &more, &mut slots);
    assert_eq!(
        of(&with_g),
        [Some(0), None, Some(2), None, Some(4), None, Some(1)]
    );
    let most = jobs(&[("a", 0), ("c", 2), ("e", 4), ("f", 5), ("g", 6)]);
    let with_f = Frame::build(&layout, &most, &mut slots);
    assert_eq!(
        of(&with_f),
        [Some(0), None, Some(2), None, Some(4), Some(3), Some(1)]
    );
    assert_eq!(with_f.cells[6], CellState::Running { slot: 1, rank: 0 });

    // A workload that is only being released keeps its slot until it
    // is gone; one that has ended has none.
    let mut releasing: BTreeMap<_, _> = (*most.allocations).clone();
    let (id, gone) = in_state(&topology, "a", &[0], AllocationState::Releasing);
    releasing.insert(id, gone);
    let (id, gone) = in_state(&topology, "c", &[2], AllocationState::Released);
    releasing.insert(id, gone);
    let after = Frame::build(&layout, &input_of(&topology, releasing), &mut slots);
    assert_eq!(
        of(&after),
        [Some(0), None, None, None, Some(4), Some(3), Some(1)]
    );
    assert_eq!(after.cells[0], CellState::Releasing { slot: 0 });
    assert_eq!(after.cells[2], CellState::Free);

    // The same sequence of frames, from the start, gives the same
    // slots.
    let mut replayed = JobSlots::new();
    for input in [&all, &jobs(&[("a", 0), ("c", 2), ("e", 4)]), &more, &most] {
        let _ = Frame::build(&layout, input, &mut replayed);
    }
    let _ = Frame::build(&layout, &most, &mut slots);
    assert_eq!(replayed, slots);
}

#[test]
fn more_workloads_than_slots_share_the_last() {
    let topology = one_rack();
    let layout = Layout::new(topology.clone());
    let mut slots = JobSlots::new();
    // 70 jobs of a GPU each: 63 slots of their own, and 7 in the
    // last.
    let names: Vec<String> = (0..70).map(|n| format!("job-{n:02}")).collect();
    let input = input_of(
        &topology,
        names
            .iter()
            .zip(0..)
            .map(|(name, gpu)| running(&topology, name, &[gpu])),
    );
    let frame = Frame::build(&layout, &input, &mut slots);
    for (gpu, cell) in frame.cells.iter().take(70).enumerate() {
        let slot = (gpu as u8).min(OTHER_SLOT);
        assert_eq!(*cell, CellState::Running { slot, rank: 0 });
    }
    assert_eq!((frame.legend.len(), frame.in_other), (63, 7));
    assert_eq!((slots.overflowed(), slots.in_other()), (7, 7));
    assert_eq!(agreement(&frame, &input), Ok((72, 72)));
}

// ---------------------------------------------------------------------
// Fill
// ---------------------------------------------------------------------

#[test]
fn fill_is_none_an_eighth_and_all() {
    // On HGX an NVLink domain is a node of eight GPUs.
    let topology = cluster::hgx(1);
    let layout = Layout::new(topology.clone());
    let nodes: Vec<Vec<u32>> = topology
        .nodes()
        .take(4)
        .map(|node| node.gpus().iter().map(|gpu| gpu.get()).collect())
        .collect();
    let input = input_of(
        &topology,
        [
            // Node 0: nothing. Node 1: one of eight. Node 2: all
            // eight, in every way of being held. Node 3: seven.
            running(&topology, "one", &nodes[1][..1]),
            running(&topology, "run", &nodes[2][..3]),
            in_state(
                &topology,
                "commit",
                &nodes[2][3..5],
                AllocationState::Committed,
            ),
            in_state(
                &topology,
                "release",
                &nodes[2][5..],
                AllocationState::Releasing,
            ),
            running(&topology, "seven", &nodes[3][..7]),
        ],
    );
    let frame = Frame::build(&layout, &input, &mut JobSlots::new());
    let fill = |node: usize| {
        let domain = topology
            .gpu(GpuId::new(nodes[node][0]))
            .expect("a GPU")
            .nvlink_domain;
        let aggregate = frame.domain(domain).expect("an NVLink domain");
        assert_eq!(aggregate.fill_eighths, aggregate.counts.fill_eighths());
        (
            aggregate.counts.occupied(),
            aggregate.counts.total(),
            aggregate.fill_eighths,
        )
    };
    assert_eq!(fill(0), (0, 8, 0), "0");
    assert_eq!(fill(1), (1, 8, 1), "1/8");
    assert_eq!(fill(2), (8, 8, 8), "8/8");
    assert_eq!(fill(3), (7, 8, 7));

    // On a rack of 72: eight are not yet an eighth, nine are; 71 are
    // not all, 72 are.
    let topology = one_rack();
    let layout = Layout::new(topology.clone());
    for (held, eighths) in [(0, 0), (8, 0), (9, 1), (17, 1), (18, 2), (71, 7), (72, 8)] {
        let gpus: Vec<u32> = (0..held).collect();
        let jobs = (held > 0).then(|| running(&topology, "job", &gpus));
        let frame = Frame::build(&layout, &input_of(&topology, jobs), &mut JobSlots::new());
        assert_eq!(frame.domains.len(), 1);
        assert_eq!(frame.domains[0].fill_eighths, eighths, "{held} of 72");
    }
}

// ---------------------------------------------------------------------
// Differences
// ---------------------------------------------------------------------

fn pending(name: &str, waited_ms: u64) -> PendingRow {
    PendingRow {
        workload: workload(name),
        queue: "research".parse().expect("a legal ID"),
        class: "normal".parse().expect("a legal name"),
        gpus: 8,
        waited_ms,
        top_reason: None,
    }
}

fn event(time_ms: u64) -> EventRow {
    EventRow {
        time_ms,
        kind: EventKind::Decision,
        workload: None,
        text: format!("event {time_ms}"),
    }
}

#[test]
fn a_diff_lists_exactly_what_changed() {
    let topology = cluster::hgx(1);
    let layout = Layout::new(topology.clone());
    let mut slots = JobSlots::new();
    let mut before = input_of(
        &topology,
        [
            running(&topology, "stays", &[0, 1, 2, 3]),
            running(&topology, "ends", &[8, 9]),
            in_state(&topology, "starts", &[16, 17, 18], AllocationState::Bound),
        ],
    );
    before.pending = vec![pending("p0", 10), pending("p1", 20), pending("p2", 30)];
    before.queues = vec![QueueRow {
        queue: "research".parse().expect("a legal ID"),
        pending: 3,
        running: 3,
        standing_bp: 5_000,
    }];
    before.recent = (0..10).map(event).collect();
    let first = Frame::build(&layout, &before, &mut slots);

    // Nothing changed: an empty diff.
    let same = Frame::build(&layout, &before, &mut slots);
    assert!(same.diff(&first).is_empty());

    // `ends` ends, `starts` starts running, `new` comes on 24 and 25,
    // and GPU 40 goes down.
    let mut after = before.clone();
    after.time_ms = 1_000;
    after.revision = Revision::new(7);
    after.allocations = Arc::new(
        [
            running(&topology, "stays", &[0, 1, 2, 3]),
            running(&topology, "starts", &[16, 17, 18]),
            running(&topology, "new", &[24, 25]),
        ]
        .into(),
    );
    after.health = Some(
        [record(
            ComponentRef::Gpu(GpuId::new(40)),
            HealthState::Quarantined,
        )]
        .into(),
    );
    after.pending = vec![pending("p0", 10), pending("p2", 1_030)];
    after.recent = (3..14).map(event).collect();
    after.summary.gpus_running = 9;
    let second = Frame::build(&layout, &after, &mut slots);
    let diff = second.diff(&first);

    let changed: Vec<u32> = diff.cells.iter().map(|change| change.gpu.get()).collect();
    assert_eq!(
        changed,
        [8, 9, 16, 17, 18, 24, 25, 40],
        "exactly the cells that changed"
    );
    // And exactly: every other cell is as it was, by comparing them all.
    let by_comparison: Vec<u32> = (0..first.cells.len())
        .filter(|gpu| first.cells[*gpu] != second.cells[*gpu])
        .map(|gpu| gpu as u32)
        .collect();
    assert_eq!(changed, by_comparison);
    for change in &diff.cells {
        let gpu = change.gpu.get() as usize;
        assert_eq!(
            (change.from, change.to),
            (first.cells[gpu], second.cells[gpu])
        );
    }
    let starts = second.slot_of(&workload("starts")).expect("a slot");
    assert_eq!(
        (diff.cells[2].from, diff.cells[2].to),
        (
            CellState::Committing { slot: starts },
            CellState::Running {
                slot: starts,
                rank: 0
            }
        )
    );
    assert_eq!(diff.cells[7].to, CellState::Down);
    // The NVLink domains of those GPUs — on HGX their nodes — and no
    // others.
    let touched: BTreeSet<DomainId> = [8, 16, 24, 40]
        .map(|gpu| topology.gpu(GpuId::new(gpu)).expect("a GPU").nvlink_domain)
        .into();
    let aggregates: Vec<DomainId> = diff.domains.iter().map(|found| found.domain).collect();
    assert_eq!(aggregates, touched.into_iter().collect::<Vec<_>>());
    for aggregate in &diff.domains {
        assert_eq!(Some(aggregate), second.domain(aggregate.domain));
    }
    // The rows: the second of the waiting is other, the third is gone;
    // the queues are as they were; three events went and four came.
    assert_eq!(
        (
            diff.pending.places().collect::<Vec<_>>().as_slice(),
            diff.pending.len_before,
            diff.pending.len_after
        ),
        (&[1][..], 3, 2)
    );
    assert!(diff.queues.is_empty());
    assert_eq!((diff.events.dropped, diff.events.appended.len()), (3, 4));
    assert_eq!(diff.summary, Some(second.summary));
    assert_eq!(diff.clock, Some((1_000, Revision::new(7))));
    assert!(diff.legend.is_some() && diff.health_known.is_none());
    assert!(!diff.resized && !diff.is_empty());

    // The earlier frame with the diff applied shows what the later
    // one shows, and no longer has anything behind it.
    let mut patched = first.clone();
    assert!(patched.apply(&diff));
    assert!(patched.same_view(&second) && !patched.same_view(&first));
    assert!(patched.is_detached() && !second.is_detached());
    assert_eq!(
        serde_json::to_string(&patched).unwrap(),
        serde_json::to_string(&second).unwrap()
    );

    // Only the clock.
    let mut later = after.clone();
    later.time_ms = 2_000;
    let third = Frame::build(&layout, &later, &mut slots);
    let diff = third.diff(&second);
    assert!(diff.cells.is_empty() && diff.domains.is_empty());
    assert!(diff.clock.is_some() && diff.summary.is_none() && diff.legend.is_none());

    // Another cluster: everything is to be drawn again.
    let other = one_rack();
    let small = Frame::build(
        &Layout::new(other.clone()),
        &input_of(&other, []),
        &mut JobSlots::new(),
    );
    let diff = small.diff(&second);
    assert!(diff.resized);
    assert!(
        !second.clone().apply(&diff),
        "a diff between two clusters cannot be applied"
    );
    assert_eq!((diff.cells.len(), diff.domains.len()), (72, 1));
}

#[test]
fn a_frame_keeps_the_latest_five_hundred_events() {
    let topology = one_rack();
    let layout = Layout::new(topology.clone());
    let mut input = input_of(&topology, []);
    input.recent = (0..620).map(event).collect();
    let frame = Frame::build(&layout, &input, &mut JobSlots::new());
    assert_eq!(frame.recent.len(), MAX_RECENT_EVENTS);
    assert_eq!(
        (frame.recent[0].time_ms, frame.recent[499].time_ms),
        (120, 619)
    );
    let mut pushed = input_of(&topology, []);
    for time in 0..620 {
        pushed.push_event(event(time));
    }
    assert_eq!(pushed.recent, frame.recent);
}

// ---------------------------------------------------------------------
// Inspection
// ---------------------------------------------------------------------

#[test]
fn details_say_what_the_scheduler_knows() {
    let topology = cluster::hgx(1);
    let layout = Layout::new(topology.clone());
    let su = topology.domains_at(TopologyLevel::Leaf)[0];
    let gpu = |id: u32| topology.gpu(GpuId::new(id)).expect("a GPU");
    let (id, ranked) = running(&topology, "train", &[0, 1, 2, 3, 8, 9]);
    let train = Allocation::new(
        id.clone(),
        workload("train"),
        Attempt::new(0),
        Epoch::new(1),
        ranked.ranks().to_vec(),
        ranked.partitions().to_vec(),
        None,
        Vec::new(),
        vec![GpuId::new(10)],
        AllocationState::Running,
    )
    .expect("an allocation");
    let mut input = input_of(
        &topology,
        [
            (id.clone(), train),
            in_state(&topology, "serve", &[4], AllocationState::Bound),
        ],
    );
    input.health = Some(
        [
            record(ComponentRef::Gpu(GpuId::new(5)), HealthState::Quarantined),
            record(ComponentRef::Node(gpu(8).node), HealthState::Degraded),
        ]
        .into(),
    );
    let node0 = gpu(0).nvlink_domain;
    input.reservations = Arc::new(
        [
            reservation("big", &[(su, 64)], ReservationState::Active),
            reservation("old", &[(node0, 2)], ReservationState::Cancelled),
        ]
        .into(),
    );
    let mut score = ScoreBreakdown::new();
    score.total = 4_321;
    let decision = DecisionRecord {
        cycle: 12,
        revision: Revision::new(40),
        policy_fingerprint: 0xfeed,
        workload: Some(workload("train")),
        kind: DecisionKind::Placed,
        admission: None,
        scope: Some(su),
        score: Some(score.clone()),
        top_reasons: Vec::new(),
        notes: Vec::new(),
    };
    input.decisions = Arc::new([(workload("train"), decision)].into());
    input.pending = vec![pending("big", 5_000)];
    let frame = Frame::build(&layout, &input, &mut JobSlots::new());

    // A GPU a rank runs on.
    let detail = frame.gpu_detail(GpuId::new(1)).expect("GPU 1");
    assert_eq!(detail.workload, Some(workload("train")));
    assert_eq!(detail.allocation, Some(id));
    assert_eq!(detail.allocation_state, Some(AllocationState::Running));
    assert_eq!(
        (detail.rank, detail.role.as_deref()),
        (Some(1), Some("worker"))
    );
    let nic = topology.nics_of(GpuId::new(1))[0];
    let wired = topology.nic(nic).expect("a NIC");
    assert_eq!(detail.nic, Some(nic));
    assert_eq!(
        (detail.rail, detail.plane),
        (Some(wired.rail()), Some(wired.plane()))
    );
    assert_eq!((detail.node, detail.nvlink_domain), (gpu(1).node, node0));
    let health = detail.health.expect("health is known");
    assert_eq!(
        (health.state, health.placeability),
        (HealthState::Healthy, Placeability::Placeable)
    );
    // A spare: no rank, no NIC.
    let spare = frame.gpu_detail(GpuId::new(10)).expect("GPU 10");
    assert_eq!(spare.workload, Some(workload("train")));
    assert_eq!((spare.rank, spare.nic, spare.rail), (None, None, None));
    assert!(matches!(spare.state, CellState::Spare { .. }));
    // Its node is degraded: it inherits that, and has no record itself.
    let health = spare.health.expect("health is known");
    assert_eq!(
        (health.state, health.placeability),
        (HealthState::Healthy, Placeability::Avoid)
    );
    // A GPU that is down, and one nobody has.
    let down = frame.gpu_detail(GpuId::new(5)).expect("GPU 5");
    assert_eq!((down.state, down.workload), (CellState::Down, None));
    let health = down.health.expect("health is known");
    assert_eq!(
        (health.state, health.placeability),
        (HealthState::Quarantined, Placeability::Excluded)
    );
    assert_eq!(health.reasons, ["test"]);
    assert!(matches!(
        frame.gpu_detail(GpuId::new(100_000)),
        Err(VizError::UnknownEntity(_))
    ));

    // The first node: four of train's, one of serve's, one down, two
    // reserved by `big` through the SU around it.
    let domain = frame.domain_detail(node0).expect("node 0");
    assert_eq!(domain.level, TopologyLevel::NvlinkDomain);
    let counts = domain.counts;
    assert_eq!(
        (
            counts.running,
            counts.committing,
            counts.down,
            counts.reserved
        ),
        (4, 1, 1, 2)
    );
    assert_eq!(
        domain.free_by_model.values().copied().collect::<Vec<_>>(),
        [2]
    );
    let present: Vec<(&str, u32)> = domain
        .workloads
        .iter()
        .map(|found| (found.workload.as_str(), found.gpus))
        .collect();
    assert_eq!(present, [("serve", 1), ("train", 4)]);
    assert_eq!(
        domain.reservations.len(),
        1,
        "the cancelled one is not told of"
    );
    let reserved = &domain.reservations[0];
    assert_eq!(
        (reserved.workload.as_str(), reserved.claim, reserved.gpus),
        ("big", su, 64)
    );
    assert_eq!(reserved.expected_start, Timestamp::from_millis(60_000));
    // The SU: everything.
    let whole = frame.domain_detail(su).expect("the SU");
    assert_eq!(whole.counts, frame.counts());
    assert_eq!(whole.name, "su0");
    assert_eq!(
        whole.workloads.iter().map(|found| found.gpus).sum::<u32>(),
        8
    );
    assert!(matches!(
        frame.domain_detail(DomainId::new(100_000)),
        Err(VizError::UnknownEntity(_))
    ));

    // The workload: its GPUs in the order of its ranks, its spare, the
    // NVLink domains, and the scheduler's own scope and score.
    let detail = frame.workload_detail(&workload("train")).expect("train");
    assert_eq!(detail.gpus, [0, 1, 2, 3, 8, 9].map(GpuId::new));
    assert_eq!(detail.spares, [GpuId::new(10)]);
    assert_eq!(detail.nvlink_domains, [node0, gpu(8).nvlink_domain]);
    assert_eq!(detail.allocation_state, Some(AllocationState::Running));
    assert_eq!(
        (detail.decision, detail.scope),
        (Some(DecisionKind::Placed), Some(su))
    );
    assert_eq!(detail.score, Some(score));
    assert_eq!(detail.slot, frame.slot_of(&workload("train")));
    // One the scheduler has said nothing of yet: no scope, no score.
    let serve = frame.workload_detail(&workload("serve")).expect("serve");
    assert_eq!(
        (serve.decision, serve.scope, serve.score.is_none()),
        (None, None, true)
    );
    assert_eq!(serve.gpus, [GpuId::new(4)]);
    // One that waits with a reservation: no GPUs, its row.
    let big = frame.workload_detail(&workload("big")).expect("big");
    assert!(big.gpus.is_empty() && big.allocation.is_none() && big.slot.is_some());
    assert_eq!(big.pending.map(|row| row.waited_ms), Some(5_000));
    assert!(matches!(
        frame.workload_detail(&workload("nobody")),
        Err(VizError::UnknownEntity(_))
    ));
}

// ---------------------------------------------------------------------
// Speed
// ---------------------------------------------------------------------

/// The limit `Frame::build` is held to on the benchmark's cluster, in
/// a release build.
const BUILD_LIMIT: Duration = Duration::from_millis(10);

/// The measurement the crate is held to: `Frame::build` takes under
/// 10 ms on the 20 480-GPU, 2 000-allocation benchmark in release
/// mode: `cargo test --release -p topsched-viz --test frame`.
///
/// The time taken is the median of 30 builds, and so is not at the
/// mercy of one slow moment of the machine; the slowest is printed
/// beside it. A debug build goes through the same cluster and checks
/// what was built, and its time, which says nothing, is only printed.
#[test]
fn frame_build_is_under_ten_milliseconds_on_twenty_thousand_gpus() {
    let topology = cluster::hgx(cluster::BENCH_SUS);
    let input = cluster::occupied(&topology, cluster::BENCH_ALLOCATIONS);
    assert_eq!(topology.gpu_count(), 20_480);
    assert_eq!(input.allocations.len(), 2_000);
    let layout = Layout::new(topology.clone());
    let mut slots = JobSlots::new();
    // Once to warm up: the first build gives the slots out.
    let frame = Frame::build(&layout, &input, &mut slots);
    let counts = frame.counts();
    assert_eq!(counts.occupied(), 14_336, "70 % of 20 480");
    assert_eq!(counts.total(), 20_480);
    assert!(counts.down > 0, "the health is part of what is measured");
    assert_eq!(slots.len(), 2_000);

    let mut times: Vec<Duration> = (0..30)
        .map(|_| {
            let start = Instant::now();
            let frame = Frame::build(&layout, &input, &mut slots);
            let taken = start.elapsed();
            assert_eq!(frame.cells.len(), 20_480);
            taken
        })
        .collect();
    times.sort_unstable();
    let (fastest, median, slowest) = (times[0], times[times.len() / 2], times[times.len() - 1]);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "Frame::build on 20 480 GPUs with 2 000 allocations ({profile}): \
         fastest {fastest:?}, median {median:?}, slowest {slowest:?}"
    );
    if cfg!(debug_assertions) {
        println!("a debug build is not held to the {BUILD_LIMIT:?} limit");
    } else {
        assert!(
            median < BUILD_LIMIT,
            "Frame::build took {median:?} (median of 30), and is to take under {BUILD_LIMIT:?}"
        );
    }
}
