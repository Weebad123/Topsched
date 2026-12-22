//! The fabric controller and the node agents of a simulated cluster.
//!
//! A real cluster has controllers that program the fabric of an
//! allocation, and agents on every host that bind its processes,
//! start them, checkpoint them and tear them down. The scheduler asks
//! them with notices and hears from them in signals. [`SimAgents`]
//! plays both parts for the simulator, and unlike the runtime's own
//! `AutoAgent` it is driven by events: what it sends is scheduled on
//! the simulation's queue for the moment it is due, and it knows what
//! hardware is down.
//!
//! # What it reacts to
//!
//! | It sees | It schedules | After |
//! | --- | --- | --- |
//! | An allocation that is Committed | [`Signal::FabricReady`]; or [`Signal::FabricFailed`], if the fabric fails by chance or — with [`bind_fails_on_down_hardware`](AgentModel::bind_fails_on_down_hardware) — a GPU of the allocation, the NIC of a rank or a link it has bandwidth reserved on is down at that moment | `fabric_delay_ms` |
//! | An allocation that is FabricReady | [`Signal::Bound`]; or [`Signal::BindFailed`], if a GPU or a NIC of it is down at that moment | `bind_delay_ms` |
//! | An allocation that is Bound | [`Signal::Started`] | `start_delay_ms` |
//! | [`Notice::ReleaseRequested`](topsched_core::cycle::Notice::ReleaseRequested), or an allocation that is Releasing | [`Signal::ReleaseConfirmed`], once | `release_delay_ms` |
//! | [`Notice::RebindRequired`](topsched_core::cycle::Notice::RebindRequired) for an allocation that runs | a rebind: when it is due the job goes on, on its new GPUs | `bind_delay_ms` |
//!
//! Checkpoints are the job's own business: the world asks the job
//! model, which says when the checkpoint is written, and the
//! acknowledgement is sent then. The agents add to that time only
//! what a delay fault adds to everything.
//!
//! Every delay is drawn evenly from its range, on the stream `agents`
//! of the scenario's seed, and every delay is longer by the
//! `extra_ms` of each [delay fault](SimAgents::add_delay) that is
//! active when it is drawn.
//!
//! Three fields of the scenario's
//! [`AgentBehaviour`](topsched_runtime::testing::AgentBehaviour) are
//! the runtime's own agent's and mean nothing here:
//! `checkpoint_ack_delay_ms`, since a checkpoint takes what the job
//! model says it takes; `runtime_from_workload`, since the job model
//! ends jobs; and `seed`, since the scenario's seed is the seed.
//!
//! # Generations
//!
//! A signal is scheduled as a
//! [`SimEvent::AgentSignal`], with the
//! *generation* its allocation has with the agents at that moment.
//! The generation is raised whenever the allocation moves on in a way
//! that makes what is under way for it void — its release is asked
//! for, it is to be bound afresh — and an allocation that has ended
//! has none. When a signal comes due, [`SimAgents::deliver`] says
//! whether it still stands; one that does not is dropped, and never
//! reaches the scheduler. Nothing is ever looked for in the queue.
//!
//! (The acknowledgement of a checkpoint is the one signal that is not
//! the agents': it carries the generation of its *job*, and the world
//! holds it to that.)

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use topsched_core::cycle::Signal;
use topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_core::model::ids::AllocationId;
use topsched_runtime::testing::DelayRange;
use topsched_testkit::Rng;

use crate::events::SimEvent;
use crate::faults::ActiveFaults;
use crate::scenario::AgentModel;

/// All of something, in basis points.
const FULL_BP: u32 = 10_000;

/// What the agents know of one allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Known {
    generation: u32,
    /// The state the agents last saw it in.
    seen: AllocationState,
    /// Whether its release has been answered.
    confirming: bool,
    /// Whether a rebind is under way.
    rebinding: bool,
}

/// What is to be done with a signal that has come due.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Delivery {
    /// It stands: send it to the scheduler.
    Send,
    /// It is the end of a rebind: the job goes on, and the scheduler
    /// is not told.
    Rebound,
    /// Its allocation has moved on: drop it.
    Stale,
}

/// What the agents have done.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentStats {
    /// Signals scheduled, by kind.
    pub scheduled: BTreeMap<String, u64>,
    /// Signals that came due and were sent.
    pub sent: u64,
    /// Signals that came due after their allocation had moved on.
    pub stale: u64,
    /// Fabrics that failed by chance.
    pub fabric_failures: u64,
    /// Fabrics and binds that failed because hardware was down.
    pub hardware_failures: u64,
    /// Rebinds that came to their end.
    pub rebinds: u64,
}

/// The fabric controller and the node agents. See the
/// [module documentation](self).
#[derive(Clone, Debug)]
pub struct SimAgents {
    model: AgentModel,
    rng: Rng,
    fabric_failure_bp: u32,
    /// The delay faults that are active: until when, and how much.
    delays: Vec<(u64, u64)>,
    known: BTreeMap<AllocationId, Known>,
    stats: AgentStats,
}

impl SimAgents {
    /// Agents that behave as `model` says, drawing from `rng`: the
    /// stream `agents` of the scenario's seed.
    #[must_use]
    pub fn new(model: AgentModel, rng: Rng) -> Self {
        Self {
            fabric_failure_bp: model.behaviour.fabric_failure_bp,
            model,
            rng,
            delays: Vec::new(),
            known: BTreeMap::new(),
            stats: AgentStats::default(),
        }
    }

    /// What the agents have done.
    #[must_use]
    pub fn stats(&self) -> &AgentStats {
        &self.stats
    }

    /// How many allocations the agents know.
    #[must_use]
    pub fn known(&self) -> usize {
        self.known.len()
    }

    /// The generation `allocation` has; `None` if the agents do not
    /// know it, or it has ended.
    #[must_use]
    pub fn generation(&self, allocation: &AllocationId) -> Option<u32> {
        self.known.get(allocation).map(|known| known.generation)
    }

    /// From now on the fabric fails by chance `bp` times in 10 000.
    pub fn set_fabric_failure_bp(&mut self, bp: u32) {
        self.fabric_failure_bp = bp;
    }

    /// How often the fabric fails by chance, in basis points.
    #[must_use]
    pub fn fabric_failure_bp(&self) -> u32 {
        self.fabric_failure_bp
    }

    /// From `now` and for `duration_ms`, every delay is longer by
    /// `extra_ms`. Delays that are under way are not touched.
    pub fn add_delay(&mut self, now: u64, extra_ms: u64, duration_ms: u64) {
        self.delays
            .push((now.saturating_add(duration_ms), extra_ms));
    }

    /// How much longer every delay drawn at `now` is: the `extra_ms`
    /// of the delay faults that are active, together.
    pub fn extra_delay(&mut self, now: u64) -> u64 {
        self.delays.retain(|(until, _)| *until > now);
        self.delays
            .iter()
            .fold(0, |sum, (_, extra)| sum.saturating_add(*extra))
    }

    /// When something that begins at `now` and takes a time from
    /// `range` is done.
    fn after(&mut self, now: u64, range: DelayRange) -> u64 {
        let delay = self
            .rng
            .range_inclusive(range.min, range.max.max(range.min));
        now.saturating_add(delay)
            .saturating_add(self.extra_delay(now))
    }

    fn scheduled(&mut self, at: u64, signal: Signal, generation: u32) -> (u64, SimEvent) {
        *self
            .stats
            .scheduled
            .entry(signal.kind().to_owned())
            .or_default() += 1;
        (at, SimEvent::AgentSignal { signal, generation })
    }

    /// The agents see `allocation` as it is at `now`, with the
    /// hardware as `faults` has it. Returns the signals to schedule;
    /// none if they have seen the allocation in that state before. An
    /// allocation that has ended is forgotten.
    pub fn on_allocation(
        &mut self,
        now: u64,
        allocation: &Allocation,
        faults: &ActiveFaults,
    ) -> Vec<(u64, SimEvent)> {
        let id = allocation.id().clone();
        let state = allocation.state();
        if state.is_terminal() {
            self.known.remove(&id);
            return Vec::new();
        }
        let before = self.known.get(&id).map(|known| known.seen);
        let known = self.known.entry(id.clone()).or_insert(Known {
            generation: 0,
            seen: state,
            confirming: false,
            rebinding: false,
        });
        known.seen = state;
        if before == Some(state) {
            return Vec::new();
        }
        let generation = known.generation;
        let behaviour = self.model.behaviour.clone();
        match state {
            AllocationState::Committed => {
                let down = self
                    .model
                    .bind_fails_on_down_hardware
                    .then(|| faults.blocks_fabric(allocation))
                    .flatten();
                let at = self.after(now, behaviour.fabric_delay_ms);
                // The chance is drawn for every fabric, failed
                // hardware or not: what is down does not move the
                // draws of the allocations after it.
                let by_chance = self.rng.bernoulli_bp(self.fabric_failure_bp.min(FULL_BP));
                let signal = match down {
                    Some(detail) => {
                        self.stats.hardware_failures += 1;
                        Signal::FabricFailed {
                            allocation: id,
                            detail,
                        }
                    }
                    None if by_chance => {
                        self.stats.fabric_failures += 1;
                        Signal::FabricFailed {
                            allocation: id,
                            detail: "the fabric controller could not program the partition"
                                .to_owned(),
                        }
                    }
                    None => Signal::FabricReady { allocation: id },
                };
                vec![self.scheduled(at, signal, generation)]
            }
            AllocationState::FabricReady => {
                let down = self
                    .model
                    .bind_fails_on_down_hardware
                    .then(|| faults.blocks_bind(allocation))
                    .flatten();
                let at = self.after(now, behaviour.bind_delay_ms);
                let signal = match down {
                    Some(detail) => {
                        self.stats.hardware_failures += 1;
                        Signal::BindFailed {
                            allocation: id,
                            detail,
                        }
                    }
                    None => Signal::Bound { allocation: id },
                };
                vec![self.scheduled(at, signal, generation)]
            }
            AllocationState::Bound => {
                let at = self.after(now, behaviour.start_delay_ms);
                vec![self.scheduled(at, Signal::Started { allocation: id }, generation)]
            }
            AllocationState::Releasing => self.on_release_requested(now, &id),
            AllocationState::Running | AllocationState::Released | AllocationState::RolledBack => {
                Vec::new()
            }
        }
    }

    /// The release of `allocation` is asked for at `now`: whatever was
    /// under way for it is void, and its release is confirmed after
    /// `release_delay_ms`. Asked a second time, nothing more is
    /// scheduled; nor for an allocation the agents do not know.
    pub fn on_release_requested(
        &mut self,
        now: u64,
        allocation: &AllocationId,
    ) -> Vec<(u64, SimEvent)> {
        let Some(known) = self.known.get_mut(allocation) else {
            return Vec::new();
        };
        if known.confirming {
            return Vec::new();
        }
        known.confirming = true;
        known.rebinding = false;
        known.generation += 1;
        let generation = known.generation;
        let range = self.model.behaviour.release_delay_ms;
        let at = self.after(now, range);
        let signal = Signal::ReleaseConfirmed {
            allocation: allocation.clone(),
        };
        vec![self.scheduled(at, signal, generation)]
    }

    /// The processes of `allocation`, which runs, must be bound afresh
    /// at `now`: a rebind that was under way is void, and a new one is
    /// done after `bind_delay_ms`. It is scheduled as a
    /// [`Signal::Bound`] that [`deliver`](Self::deliver) answers with
    /// [`Delivery::Rebound`]. Nothing is scheduled for an allocation
    /// that is being released, or that the agents do not know.
    pub fn on_rebind_required(
        &mut self,
        now: u64,
        allocation: &AllocationId,
    ) -> Vec<(u64, SimEvent)> {
        let Some(known) = self.known.get_mut(allocation) else {
            return Vec::new();
        };
        if known.confirming {
            return Vec::new();
        }
        known.rebinding = true;
        known.generation += 1;
        let generation = known.generation;
        let range = self.model.behaviour.bind_delay_ms;
        let at = self.after(now, range);
        let signal = Signal::Bound {
            allocation: allocation.clone(),
        };
        vec![self.scheduled(at, signal, generation)]
    }

    /// A rebind of `allocation` that is under way is called off: the
    /// allocation is to be bound afresh once more, or not at all.
    pub fn cancel_rebind(&mut self, allocation: &AllocationId) {
        if let Some(known) = self.known.get_mut(allocation) {
            if known.rebinding {
                known.rebinding = false;
                known.generation += 1;
            }
        }
    }

    /// `allocation` has ended, or is gone: the agents forget it, and
    /// every signal scheduled for it is stale.
    pub fn on_gone(&mut self, allocation: &AllocationId) {
        self.known.remove(allocation);
    }

    /// A signal of the agents has come due, scheduled when its
    /// allocation had `generation`: what is to be done with it. A
    /// signal that is about no allocation is not the agents', and is
    /// to be sent.
    pub fn deliver(&mut self, signal: &Signal, generation: u32) -> Delivery {
        let Some(allocation) = signal.allocation() else {
            return Delivery::Send;
        };
        let Some(known) = self.known.get_mut(allocation) else {
            self.stats.stale += 1;
            return Delivery::Stale;
        };
        if known.generation != generation {
            self.stats.stale += 1;
            return Delivery::Stale;
        }
        if known.rebinding && matches!(signal, Signal::Bound { .. }) {
            known.rebinding = false;
            self.stats.rebinds += 1;
            return Delivery::Rebound;
        }
        self.stats.sent += 1;
        Delivery::Send
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use topsched_core::model::allocation::BandwidthReservation;
    use topsched_core::model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
    use topsched_core::model::ids::{Timestamp, WorkloadId};
    use topsched_runtime::testing::AgentBehaviour;
    use topsched_testkit::fixtures::{oversubscribed_two_zone, FixtureFacts};
    use topsched_testkit::gen::allocation_of;
    use topsched_testkit::Seed;

    fn model() -> AgentModel {
        AgentModel {
            behaviour: AgentBehaviour {
                fabric_delay_ms: DelayRange::fixed(100),
                bind_delay_ms: DelayRange::fixed(50),
                start_delay_ms: DelayRange::fixed(30),
                release_delay_ms: DelayRange::fixed(20),
                fabric_failure_bp: 0,
                ..AgentBehaviour::default()
            },
            bind_fails_on_down_hardware: true,
        }
    }

    fn agents(model: AgentModel) -> SimAgents {
        SimAgents::new(model, Rng::new(Seed::new(1)))
    }

    struct Cluster {
        faults: ActiveFaults,
        topology: Arc<topsched_core::topology::Topology>,
        facts: FixtureFacts,
    }

    fn cluster() -> Cluster {
        let (topology, facts) = oversubscribed_two_zone();
        let topology = Arc::new(topology);
        Cluster {
            faults: ActiveFaults::new(topology.clone()),
            topology,
            facts,
        }
    }

    impl Cluster {
        fn allocation(&self, state: AllocationState) -> Allocation {
            let gpus = [self.facts.gpu("n0g0"), self.facts.gpu("n0g1")];
            allocation_of(
                &self.topology,
                AllocationId::new("job-c1").unwrap(),
                WorkloadId::new("job").unwrap(),
                &gpus,
                state,
            )
            .unwrap()
        }

        fn down(&mut self, component: ComponentRef) {
            self.faults.raise(&HealthRecord::new(
                component,
                HealthState::Quarantined,
                RiskScore::MAX,
                Vec::new(),
                Timestamp::from_millis(0),
            ));
        }
    }

    fn only(mut events: Vec<(u64, SimEvent)>) -> (u64, Signal, u32) {
        assert_eq!(events.len(), 1, "{events:?}");
        match events.remove(0) {
            (at, SimEvent::AgentSignal { signal, generation }) => (at, signal, generation),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_allocation_is_brought_up_step_by_step() {
        let cluster = cluster();
        let mut agents = agents(model());
        let id = AllocationId::new("job-c1").unwrap();
        let seen = |agents: &mut SimAgents, now, state| {
            agents.on_allocation(now, &cluster.allocation(state), &cluster.faults)
        };
        let (at, signal, generation) = only(seen(&mut agents, 1_000, AllocationState::Committed));
        assert_eq!((at, generation), (1_100, 0));
        assert_eq!(
            signal,
            Signal::FabricReady {
                allocation: id.clone()
            }
        );
        // Seen again in the same state: nothing more.
        assert!(seen(&mut agents, 1_050, AllocationState::Committed).is_empty());
        assert_eq!(agents.deliver(&signal, generation), Delivery::Send);

        let (at, signal, _) = only(seen(&mut agents, 2_000, AllocationState::FabricReady));
        assert_eq!(
            (at, &signal),
            (
                2_050,
                &Signal::Bound {
                    allocation: id.clone()
                }
            )
        );
        assert_eq!(agents.deliver(&signal, 0), Delivery::Send);
        let (at, signal, _) = only(seen(&mut agents, 3_000, AllocationState::Bound));
        assert_eq!(
            (at, &signal),
            (
                3_030,
                &Signal::Started {
                    allocation: id.clone()
                }
            )
        );
        assert!(seen(&mut agents, 4_000, AllocationState::Running).is_empty());

        // Its release is confirmed once, whether the notice or the
        // state is seen first.
        let (at, signal, generation) = only(agents.on_release_requested(5_000, &id));
        assert_eq!((at, generation), (5_020, 1));
        assert_eq!(
            signal,
            Signal::ReleaseConfirmed {
                allocation: id.clone()
            }
        );
        assert!(seen(&mut agents, 5_001, AllocationState::Releasing).is_empty());
        assert!(agents.on_release_requested(5_002, &id).is_empty());
        assert_eq!(agents.deliver(&signal, generation), Delivery::Send);
        // Ended: forgotten.
        assert!(seen(&mut agents, 6_000, AllocationState::Released).is_empty());
        assert_eq!((agents.known(), agents.generation(&id)), (0, None));
        assert_eq!(agents.stats().sent, 3);
        assert_eq!(agents.stats().scheduled["release-confirmed"], 1);
    }

    #[test]
    fn a_signal_for_an_allocation_that_moved_on_is_dropped() {
        let cluster = cluster();
        let mut agents = agents(model());
        let id = AllocationId::new("job-c1").unwrap();
        let (_, signal, generation) = only(agents.on_allocation(
            0,
            &cluster.allocation(AllocationState::Bound),
            &cluster.faults,
        ));
        // Its release is asked for before it starts.
        agents.on_release_requested(10, &id);
        assert_eq!(agents.deliver(&signal, generation), Delivery::Stale);
        // Rolled back, or gone: everything for it is stale.
        agents.on_gone(&id);
        let (_, started, generation) = only(agents.on_allocation(
            0,
            &cluster.allocation(AllocationState::Bound),
            &cluster.faults,
        ));
        assert!(agents
            .on_allocation(
                5,
                &cluster.allocation(AllocationState::RolledBack),
                &cluster.faults
            )
            .is_empty());
        assert_eq!(agents.deliver(&started, generation), Delivery::Stale);
        agents.on_gone(&id);
        assert!(agents.on_release_requested(20, &id).is_empty());
        assert!(agents.on_rebind_required(20, &id).is_empty());
        assert_eq!(agents.stats().stale, 2);
        // A signal that is about no allocation is not theirs to drop.
        let ack = Signal::CheckpointAck {
            workload: WorkloadId::new("job").unwrap(),
        };
        assert_eq!(agents.deliver(&ack, 99), Delivery::Send);
    }

    #[test]
    fn down_hardware_fails_the_fabric_and_the_bind() {
        let mut cluster = cluster();
        let committed = cluster.allocation(AllocationState::Committed);
        let ready = cluster.allocation(AllocationState::FabricReady);
        let failed = |agents: &mut SimAgents, cluster: &Cluster, allocation: &Allocation| {
            let (_, signal, _) = only(agents.on_allocation(0, allocation, &cluster.faults));
            match signal {
                Signal::FabricFailed { detail, .. } | Signal::BindFailed { detail, .. } => {
                    Some(detail)
                }
                _ => None,
            }
        };
        assert_eq!(failed(&mut agents(model()), &cluster, &committed), None);

        // A GPU of it is down.
        let gpu = cluster.facts.gpu("n0g1");
        cluster.down(ComponentRef::Gpu(gpu));
        let detail = failed(&mut agents(model()), &cluster, &committed).unwrap();
        assert_eq!(detail, format!("GPU {gpu} is down"));
        assert!(failed(&mut agents(model()), &cluster, &ready).is_some());
        // Unless the agents are told not to look.
        let blind = AgentModel {
            bind_fails_on_down_hardware: false,
            ..model()
        };
        assert_eq!(failed(&mut agents(blind), &cluster, &committed), None);

        // A link it has bandwidth on is down: the fabric fails, a bind
        // does not.
        let mut cluster = self::cluster();
        let uplink = cluster.facts.link("leaf0-spine0");
        let base = cluster.allocation(AllocationState::Committed);
        let with_bandwidth = |state| {
            Allocation::new(
                base.id().clone(),
                base.workload().clone(),
                base.attempt(),
                base.epoch(),
                base.ranks().to_vec(),
                base.partitions().to_vec(),
                None,
                vec![BandwidthReservation::new(uplink, 1_000).unwrap()],
                Vec::new(),
                state,
            )
            .unwrap()
        };
        cluster.down(ComponentRef::Link(uplink));
        let detail = failed(
            &mut agents(model()),
            &cluster,
            &with_bandwidth(AllocationState::Committed),
        );
        assert_eq!(detail.unwrap(), format!("link {uplink} is down"));
        assert_eq!(
            failed(
                &mut agents(model()),
                &cluster,
                &with_bandwidth(AllocationState::FabricReady)
            ),
            None
        );
        // The NIC of a rank: its only link is down.
        let nic = cluster.topology.nics_of(cluster.facts.gpu("n0g0"))[0];
        cluster.down(ComponentRef::Nic(nic));
        let detail = failed(&mut agents(model()), &cluster, &ready).unwrap();
        assert_eq!(detail, format!("NIC {nic} is down"));
    }

    #[test]
    fn the_fabric_fails_as_often_as_it_is_told_to() {
        let cluster = cluster();
        let committed = cluster.allocation(AllocationState::Committed);
        let failures = |agents: &mut SimAgents| {
            (0..2_000)
                .filter(|n| {
                    agents.on_gone(committed.id());
                    let (_, signal, _) =
                        only(agents.on_allocation(*n, &committed, &cluster.faults));
                    matches!(signal, Signal::FabricFailed { .. })
                })
                .count()
        };
        let mut agents = agents(model());
        assert_eq!(failures(&mut agents), 0);
        agents.set_fabric_failure_bp(2_500);
        let failed = failures(&mut agents);
        assert!((400..600).contains(&failed), "{failed} of 2 000");
        assert_eq!(agents.stats().fabric_failures as usize, failed);
        agents.set_fabric_failure_bp(99_999);
        assert_eq!(failures(&mut agents), 2_000);
        assert_eq!(agents.fabric_failure_bp(), 99_999);
    }

    #[test]
    fn delays_are_drawn_from_their_ranges_and_delay_faults_add_to_them() {
        let cluster = cluster();
        let committed = cluster.allocation(AllocationState::Committed);
        let ranged = AgentModel {
            behaviour: AgentBehaviour {
                fabric_delay_ms: DelayRange::new(100, 500),
                fabric_failure_bp: 0,
                ..AgentBehaviour::default()
            },
            bind_fails_on_down_hardware: true,
        };
        let mut agents = agents(ranged.clone());
        let draw = |agents: &mut SimAgents, now: u64| {
            agents.on_gone(committed.id());
            only(agents.on_allocation(now, &committed, &cluster.faults)).0 - now
        };
        let delays: Vec<u64> = (0..500).map(|_| draw(&mut agents, 0)).collect();
        assert!(delays.iter().all(|delay| (100..=500).contains(delay)));
        assert!(delays.iter().any(|delay| *delay < 150) && delays.iter().any(|delay| *delay > 450));
        // The same seed, the same delays.
        let mut again = self::agents(ranged);
        let repeated: Vec<u64> = (0..500).map(|_| draw(&mut again, 0)).collect();
        assert_eq!(repeated, delays);

        // Two delay faults overlap from 1 000 to 2 000.
        agents.add_delay(0, 10_000, 2_000);
        assert!((10_100..=10_500).contains(&draw(&mut agents, 500)));
        agents.add_delay(1_000, 500, 5_000);
        assert!((10_600..=11_000).contains(&draw(&mut agents, 1_500)));
        assert!((600..=1_000).contains(&draw(&mut agents, 2_000)));
        assert!((100..=500).contains(&draw(&mut agents, 6_000)));
        assert_eq!(agents.extra_delay(6_000), 0);
    }

    #[test]
    fn a_rebind_ends_with_the_job_going_on_and_only_the_last_counts() {
        let cluster = cluster();
        let mut agents = agents(model());
        let running = cluster.allocation(AllocationState::Running);
        let id = running.id().clone();
        agents.on_allocation(0, &running, &cluster.faults);
        let (at, first, first_generation) = only(agents.on_rebind_required(1_000, &id));
        assert_eq!(
            (at, &first),
            (
                1_050,
                &Signal::Bound {
                    allocation: id.clone()
                }
            )
        );
        // Bound afresh once more before the first is done.
        let (_, second, second_generation) = only(agents.on_rebind_required(1_020, &id));
        assert_eq!(agents.deliver(&first, first_generation), Delivery::Stale);
        assert_eq!(
            agents.deliver(&second, second_generation),
            Delivery::Rebound
        );
        assert_eq!(agents.stats().rebinds, 1);
        // Called off: stale.
        let (_, third, generation) = only(agents.on_rebind_required(2_000, &id));
        agents.cancel_rebind(&id);
        assert_eq!(agents.deliver(&third, generation), Delivery::Stale);
        // A release ends a rebind that is under way, and none begins
        // after it.
        let (_, fourth, generation) = only(agents.on_rebind_required(3_000, &id));
        agents.on_release_requested(3_010, &id);
        assert_eq!(agents.deliver(&fourth, generation), Delivery::Stale);
        assert!(agents.on_rebind_required(3_020, &id).is_empty());
    }
}
