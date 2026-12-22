//! Carrying out the events of a fault plan on a [`World`].
//!
//! | Event | What is done |
//! | --- | --- |
//! | `GpuHealth`, `LinkDown`, `NodeDown`, `RackPower`, `PlaneDown` | The health records the testkit's [`expand`] makes of it are counted as [active faults](super::ActiveFaults) and written to the store, as the API's `set_health` writes them. Then the jobs are looked at: see below. |
//! | `Repair` | One fault fewer on the component; when none is left, a healthy record is written. |
//! | `LinkFlap` | The link goes down now and comes up `period_ms` later, `count` times over, one [`FlapToggle`](SimEvent::FlapToggle) after the other. |
//! | `FirmwareWave` | `share_bp` of the GPUs of the model, drawn on the stream `faults`, are quarantined at this instant; each is repaired after a time drawn from the fault model's repair times. |
//! | `FabricFailRate` | The fabric fails that often by chance from now on. |
//! | `AgentDelay` | Every delay of the agents is longer by `extra_ms`, for `duration_ms`. |
//! | `EngineCrash` | The engine is started again: [`SteppedRuntime::restart_engine`](topsched_runtime::embedded::SteppedRuntime::restart_engine). |
//! | `StoreCompact` | The store's history is compacted up to 1 000 revisions before the current one. |
//! | `LeaderPause` | Nothing: a simulation has one engine, and nobody to take over from it. A warning says so in the log. |
//!
//! # Jobs on hardware that fails
//!
//! When a record makes hardware go down, every allocation that runs is
//! looked at, and its job fails if
//!
//! * a GPU one of its ranks is on went down, or the NIC of a rank
//!   did — its own record, its host's, its plane's, or its last link;
//! * or a link it has bandwidth reserved on went down.
//!
//! The job loses what it did since its last checkpoint
//! ([`JobState::on_failure`](crate::workload::jobs::JobState::on_failure)),
//! a `job_failed` note with the cause goes into the log, and the
//! scheduler is sent a `SpareSwap` naming the GPU of the first rank
//! that was hit — for a link, the first rank whose NIC is on that
//! link, or else on its plane. A hot spare that goes down fails
//! nothing: the scheduler is told, and gives it up.
//!
//! Hardware that is merely degraded or suspect — still placeable, if
//! only as a last resort — fails no job.
//!
//! Allocations that have not started are left to the agents, whose
//! fabric and bind fail on hardware that is down, and a job that
//! starts on failed hardware all the same fails as it starts.

use std::collections::BTreeSet;

use topsched_core::cycle::Signal;
use topsched_core::index::Changed;
use topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_core::model::health::{ComponentRef, HealthRecord, HealthState};
use topsched_core::model::ids::{GpuId, LinkId, NicId, PlaneId, Revision};
use topsched_core::model::topology::Endpoint;
use topsched_core::topology::Topology;
use topsched_runtime::store::KvStore;
use topsched_testkit::gen::{expand, FaultEvent};

use crate::events::SimEvent;
use crate::world::World;
use crate::{Result, SimError};

/// How much of its history a compaction leaves the store.
pub const COMPACT_KEEPS: u64 = 1_000;

/// The name a fault event is counted under.
#[must_use]
pub fn kind_of(event: &FaultEvent) -> &'static str {
    match event {
        FaultEvent::GpuHealth { .. } => "gpu_health",
        FaultEvent::LinkDown { .. } => "link_down",
        FaultEvent::LinkFlap { .. } => "link_flap",
        FaultEvent::NodeDown { .. } => "node_down",
        FaultEvent::RackPower { .. } => "rack_power",
        FaultEvent::PlaneDown { .. } => "plane_down",
        FaultEvent::FirmwareWave { .. } => "firmware_wave",
        FaultEvent::Repair { .. } => "repair",
        FaultEvent::FabricFailRate { .. } => "fabric_fail_rate",
        FaultEvent::AgentDelay { .. } => "agent_delay",
        FaultEvent::EngineCrash => "engine_crash",
        FaultEvent::LeaderPause { .. } => "leader_pause",
        FaultEvent::StoreCompact => "store_compact",
    }
}

/// What changed, of several records together.
#[derive(Default)]
struct Reach {
    gpus: BTreeSet<GpuId>,
    nics: BTreeSet<NicId>,
    links: BTreeSet<LinkId>,
}

impl Reach {
    fn add(&mut self, changed: &Changed) {
        self.gpus.extend(changed.gpus());
        self.nics.extend(changed.nics());
        self.links.extend(changed.links());
    }
}

fn runtime_error(error: impl std::fmt::Display) -> SimError {
    SimError::Runtime(error.to_string())
}

/// The plane a link is on: that of the NIC or the switch at either
/// end.
fn plane_of(topology: &Topology, link: LinkId) -> Option<PlaneId> {
    let found = topology.link(link)?;
    [found.a(), found.b()]
        .into_iter()
        .find_map(|end| match end {
            Endpoint::Nic(nic) => topology.nic(nic).map(|nic| nic.plane()),
            Endpoint::Switch(switch) => topology.switch(switch).and_then(|switch| switch.plane),
            Endpoint::Gpu(_) => None,
        })
}

/// The GPU of `allocation` to name for a link that went down: that of
/// the first rank whose NIC is on the link; else of the first whose
/// NIC is on the link's plane; else of the first rank.
fn gpu_on_link(topology: &Topology, allocation: &Allocation, link: LinkId) -> Option<GpuId> {
    let ranks = allocation.ranks();
    let found = topology.link(link);
    let at_end = |nic: NicId| {
        found
            .is_some_and(|found| found.a() == Endpoint::Nic(nic) || found.b() == Endpoint::Nic(nic))
    };
    let plane = plane_of(topology, link);
    let on_plane =
        |nic: NicId| plane.is_some() && topology.nic(nic).map(|nic| nic.plane()) == plane;
    ranks
        .iter()
        .find(|rank| rank.nic.is_some_and(at_end))
        .or_else(|| ranks.iter().find(|rank| rank.nic.is_some_and(on_plane)))
        .or(ranks.first())
        .map(|rank| rank.gpu)
}

/// Takes in what `reach` says changed: the GPUs that are down or up
/// again are counted so, and with a `cause`, the jobs on what went
/// down fail.
fn health_changed(world: &mut World, now: u64, reach: &Reach, cause: Option<&str>) -> Result<()> {
    for gpu in &reach.gpus {
        let down = world.faults.gpu_down(*gpu);
        world.metrics.set_down(*gpu, down, now);
    }
    if let Some(cause) = cause {
        let down_gpus: BTreeSet<GpuId> = reach
            .gpus
            .iter()
            .copied()
            .filter(|gpu| world.faults.gpu_down(*gpu))
            .collect();
        let down_nics: BTreeSet<NicId> = reach
            .nics
            .iter()
            .copied()
            .filter(|nic| world.faults.nic_down(*nic))
            .collect();
        let down_links: BTreeSet<LinkId> = reach
            .links
            .iter()
            .copied()
            .filter(|link| world.faults.link_down(*link))
            .collect();
        // The allocations that run and were hit: each with the GPU to
        // name, and whether a rank was hit or only a spare.
        let topology = world.topology().clone();
        let hit: Vec<(Allocation, GpuId, bool)> = world
            .allocations()
            .filter(|allocation| allocation.state() == AllocationState::Running)
            .filter_map(|allocation| {
                let rank = allocation.ranks().iter().find(|rank| {
                    down_gpus.contains(&rank.gpu)
                        || rank.nic.is_some_and(|nic| down_nics.contains(&nic))
                });
                if let Some(rank) = rank {
                    return Some((allocation.clone(), rank.gpu, true));
                }
                let link = allocation
                    .bandwidth()
                    .iter()
                    .map(|reserved| reserved.link())
                    .find(|link| down_links.contains(link));
                if let Some(link) = link {
                    let gpu = gpu_on_link(&topology, allocation, link)?;
                    return Some((allocation.clone(), gpu, true));
                }
                allocation
                    .spares()
                    .iter()
                    .find(|spare| down_gpus.contains(spare))
                    .map(|spare| (allocation.clone(), *spare, false))
            })
            .collect();
        for (allocation, gpu, rank) in hit {
            if rank {
                world.fail_job(now, &allocation, gpu, cause)?;
            } else {
                world.spare_failed(now, &allocation, gpu)?;
            }
        }
    }
    world.refresh_failing();
    world.request_wake(now)
}

/// Counts `records` as faults, writes what each makes of its
/// component, and fails the jobs on what went down.
fn raise(world: &mut World, now: u64, records: &[HealthRecord], cause: &str) -> Result<()> {
    let mut reach = Reach::default();
    for record in records {
        let change = world.faults.raise(record);
        world
            .runtime
            .set_health(&change.record)
            .map_err(runtime_error)?;
        reach.add(&change.changed);
    }
    health_changed(world, now, &reach, Some(cause))
}

/// Takes one fault off the component of each of `records`, which say
/// healthy, and writes the record of each that is healthy again.
fn lower(world: &mut World, now: u64, records: &[HealthRecord]) -> Result<()> {
    let mut reach = Reach::default();
    for record in records {
        if let Some(change) = world.faults.lower(record) {
            world
                .runtime
                .set_health(&change.record)
                .map_err(runtime_error)?;
            reach.add(&change.changed);
        }
    }
    health_changed(world, now, &reach, None)
}

/// Carries out `event` on `world`, at the world's time. See the
/// [module documentation](self).
///
/// # Errors
///
/// [`SimError::Runtime`] if the scheduler's store or engine fails, or
/// the event names a component the cluster does not have.
pub fn inject(world: &mut World, event: &FaultEvent) -> Result<()> {
    let now = world.now_ms();
    *world
        .metrics
        .counters
        .faults
        .entry(kind_of(event).to_owned())
        .or_default() += 1;
    let topology = world.topology().clone();
    let at = world.clock.now();
    match event {
        FaultEvent::GpuHealth { .. } => raise(world, now, &expand(event, &topology, at), "gpu"),
        FaultEvent::LinkDown { .. } => raise(world, now, &expand(event, &topology, at), "link"),
        FaultEvent::NodeDown { .. } => raise(world, now, &expand(event, &topology, at), "node"),
        FaultEvent::RackPower { .. } => raise(world, now, &expand(event, &topology, at), "rack"),
        FaultEvent::PlaneDown { .. } => raise(world, now, &expand(event, &topology, at), "plane"),
        FaultEvent::Repair { .. } => lower(world, now, &expand(event, &topology, at)),
        FaultEvent::LinkFlap {
            link,
            period_ms,
            count,
        } => {
            if *count == 0 {
                return Ok(());
            }
            world.flaps.insert(*link, (*period_ms).max(1));
            // Down and up, `count` times: twice as many changes.
            let remaining = count.saturating_mul(2) - 1;
            world.schedule(
                now,
                SimEvent::FlapToggle {
                    link: *link,
                    remaining,
                },
            )
        }
        FaultEvent::FirmwareWave { model, share_bp } => {
            let of_model: Vec<GpuId> = topology
                .gpus()
                .filter(|gpu| gpu.spec.model() == model)
                .map(|gpu| gpu.id)
                .collect();
            let share = u64::from((*share_bp).min(10_000));
            let taken = of_model.len() as u64 * share / 10_000;
            let mut chosen = world
                .rngs
                .faults
                .sample_distinct(of_model.len() as u64, taken);
            chosen.sort_unstable();
            let mut records = Vec::with_capacity(chosen.len());
            for place in chosen {
                let gpu = of_model[place as usize];
                let quarantined = FaultEvent::GpuHealth {
                    gpu,
                    state: HealthState::Quarantined,
                };
                records.extend(expand(&quarantined, &topology, at));
                // Its repair, as the plan's model has repairs take.
                let repaired =
                    now.saturating_add(world.repair_after_ms.sample(&mut world.rngs.faults));
                let index = u32::try_from(world.plan.len())
                    .map_err(|_| runtime_error("too many fault events"))?;
                world.plan.push((
                    repaired,
                    FaultEvent::Repair {
                        component: ComponentRef::Gpu(gpu),
                    },
                ));
                world.schedule(repaired, SimEvent::Repair { index })?;
            }
            raise(world, now, &records, "firmware")
        }
        FaultEvent::FabricFailRate { bp } => {
            world.agents.set_fabric_failure_bp(*bp);
            Ok(())
        }
        FaultEvent::AgentDelay {
            extra_ms,
            duration_ms,
        } => {
            world.agents.add_delay(now, *extra_ms, *duration_ms);
            Ok(())
        }
        FaultEvent::EngineCrash => {
            world.restart_engine()?;
            world.note(
                "engine_crash",
                "the engine was started again; it leads once the old lease has run out".to_owned(),
            );
            Ok(())
        }
        FaultEvent::StoreCompact => {
            let store = world.runtime.store().clone();
            let current = store.current_revision().get();
            let to = current.saturating_sub(COMPACT_KEEPS);
            if to > store.compacted_revision().get() {
                store.compact(Revision::new(to)).map_err(runtime_error)?;
                world.note(
                    "store_compact",
                    format!("the store was compacted to revision {to} of {current}"),
                );
            }
            Ok(())
        }
        FaultEvent::LeaderPause { node, duration_ms } => {
            world.warn(format!(
                "leader_pause of {node} for {duration_ms} ms: unsupported in single-engine \
                 simulation"
            ));
            Ok(())
        }
    }
}

/// Carries out event `index` of the world's plan: a fault.
pub(crate) fn fault(world: &mut World, _now: u64, index: u32) -> Result<()> {
    match world.plan.get(index as usize).cloned() {
        Some((_, event)) => inject(world, &event),
        None => Ok(()),
    }
}

/// Carries out event `index` of the world's plan: a repair.
pub(crate) fn repair(world: &mut World, now: u64, index: u32) -> Result<()> {
    fault(world, now, index)
}

/// A flapping link changes state: down while an odd number of changes
/// are left with this one, up otherwise. The next change, if one is
/// left, comes a period later.
pub(crate) fn flap_toggle(world: &mut World, now: u64, link: LinkId, remaining: u32) -> Result<()> {
    let topology = world.topology().clone();
    let at = world.clock.now();
    if remaining % 2 == 1 {
        let down = FaultEvent::LinkDown { link };
        raise(world, now, &expand(&down, &topology, at), "flap")?;
    } else {
        let up = FaultEvent::Repair {
            component: ComponentRef::Link(link),
        };
        lower(world, now, &expand(&up, &topology, at))?;
    }
    if remaining > 0 {
        let period = world.flaps.get(&link).copied().unwrap_or(1);
        world.schedule(
            now.saturating_add(period),
            SimEvent::FlapToggle {
                link,
                remaining: remaining - 1,
            },
        )?;
    }
    Ok(())
}

/// The signal that tells the scheduler of a failed GPU.
pub(crate) fn spare_swap(allocation: &Allocation, gpu: GpuId) -> Signal {
    Signal::SpareSwap {
        allocation: allocation.id().clone(),
        failed_gpu: gpu,
    }
}
