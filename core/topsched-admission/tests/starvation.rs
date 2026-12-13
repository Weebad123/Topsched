//! Reservations against starvation, measured.
//!
//! A cluster of 128 GPUs is kept full of small workloads: there are
//! always more waiting than fit, each wants 1 to 4 GPUs and runs for 5
//! to 40 minutes. Into this come large workloads that want half the
//! cluster at once. The simulation runs a scheduling cycle every 30
//! seconds, with the crate making every decision: the order and the
//! admissions ([`admit_cycle`]), the reservations
//! ([`ReservationPlanner`]) and who may use reserved capacity meanwhile
//! ([`BackfillAdvisor`]). The harness only does what it is told, with a
//! placer that takes the fullest nodes first and leaves reserved
//! capacity alone.
//!
//! # What is asserted
//!
//! * **Starvation is real.** Without reservations the large workload
//!   does not start in twelve hours: a few GPUs come free in every
//!   cycle and are gone in the same cycle.
//! * **Reservations end it, on time.** With them, every large workload
//!   starts no later than its first reservation promised: by its
//!   expected start plus the slip tolerance. No reservation has to be
//!   replaced. The wait is no longer than the longest small workload
//!   runs, plus the tolerance.
//! * **And cheaply.** With backfill, small workloads that will be gone
//!   in time run on the reserved capacity, and the cluster stays busier
//!   during the wait than without it.
//! * **Two at once.** Two large workloads waiting together both start
//!   when promised: the later reservation does not hold up the earlier.
//! * **For groups, it ends starvation but the promise can slip.** A
//!   large workload that needs whole nodes is promised a start that
//!   counts released GPUs node by node. A claim holds a number of GPUs,
//!   not whole nodes, so small workloads can still land on a node that
//!   was expected to drain. The workload starts, where without a
//!   reservation it never does, but later than first promised. How
//!   much later is measured and printed, and asserted only loosely:
//!   this is a limit of what a claim can hold, not something the
//!   planner can promise away.
//!
//! The measured waits and utilizations are printed.

mod common;

use std::collections::BTreeMap;

use common::cluster::Cluster;
use common::{
    at, demand, entry, h100_queue, ms, priorities, registry, wid, Rng, H100, HOUR, MINUTE,
};
use topsched_admission::admit::{admit_cycle, AdmissionDecision, BlockKind};
use topsched_admission::backfill::BackfillAdvisor;
use topsched_admission::reservation::{ReservationAction, ReservationPlanner};
use topsched_admission::{
    AdmissionConfig, GpuDemand, OrderedQueues, PendingEntry, QueueRegistry, QueueState,
    QuotaLedger, RunningEntry, UsageHistory,
};
use topsched_model::ids::{DomainId, GpuId, ReservationId, WorkloadId};
use topsched_model::reservation::Reservation;

const TICK: u64 = 30_000;
const GPUS: u32 = 128;
/// The GPUs' worth of small workloads kept waiting.
const BACKLOG: u32 = 160;
/// The longest a small workload runs.
const LONGEST_SMALL: u64 = 40 * MINUTE;
const SLIP: u64 = 10 * MINUTE;

/// What the scheduler under test may use.
#[derive(Clone, Copy, Debug)]
struct Mode {
    reserve: bool,
    backfill: bool,
    /// The group size of the large workloads: 8 is a whole node.
    group: u32,
}

/// A large workload and what became of it.
#[derive(Clone, Debug)]
struct Large {
    id: &'static str,
    gpus: u32,
    submit_at: u64,
    runtime: u64,
    /// The expected start and the expiry of its first reservation.
    promised: Option<(u64, u64)>,
    replaced: u32,
    started_at: Option<u64>,
}

impl Large {
    fn new(id: &'static str, gpus: u32, submit_at: u64) -> Self {
        Self {
            id,
            gpus,
            submit_at,
            runtime: HOUR,
            promised: None,
            replaced: 0,
            started_at: None,
        }
    }

    fn wait(&self) -> Option<u64> {
        self.started_at.map(|start| start - self.submit_at)
    }
}

struct Sim {
    mode: Mode,
    cluster: Cluster,
    queues: QueueRegistry,
    state: QueueState,
    ledger: QuotaLedger,
    history: UsageHistory,
    config: AdmissionConfig,
    capacity: GpuDemand,
    now: u64,
    rng: Rng,
    next_small: u32,
    large: Vec<Large>,
    /// GPUs in use at the end of every cycle.
    in_use: Vec<u32>,
    small_started: u32,
    backfilled: u32,
}

impl Sim {
    fn new(mode: Mode, large: Vec<Large>, seed: u64) -> Self {
        // 4 units of 4 nodes of 8 H100s; one queue whose quota is the
        // cluster, so that only capacity decides.
        let queues = registry(vec![h100_queue("a", 1, GPUS, GPUS, None)]);
        let config = AdmissionConfig {
            aging_cap: 0,
            ..AdmissionConfig::default()
        };
        assert_eq!(config.reservation_slip_tolerance, ms(SLIP));
        Self {
            mode,
            cluster: Cluster::hgx(4, 4),
            ledger: QuotaLedger::new(&queues),
            history: UsageHistory::new(&config, at(0)),
            state: QueueState::new(),
            capacity: demand(&[(H100, GPUS)]),
            queues,
            config,
            now: 0,
            rng: Rng(seed),
            next_small: 0,
            large,
            in_use: Vec::new(),
            small_started: 0,
            backfilled: 0,
        }
    }

    fn is_large(&self, id: &WorkloadId) -> bool {
        self.large.iter().any(|large| large.id == id.as_str())
    }

    /// Free GPUs in each domain a reservation claims, less the claims
    /// there and below, for a workload that must leave the reservations
    /// `held` alone: what it may still take inside each such domain.
    fn budgets(&self, held: &[&Reservation]) -> BTreeMap<DomainId, i64> {
        let topology = &self.cluster.topology;
        let free = self.cluster.free_gpus();
        let mut budgets = BTreeMap::new();
        for domain in held
            .iter()
            .flat_map(|r| r.claims())
            .map(|claim| claim.domain())
        {
            let level = topology.domain(domain).unwrap().level();
            let inside = free
                .iter()
                .filter(|&&gpu| topology.gpu_ancestor(GpuId::new(gpu), level) == Some(domain))
                .count() as i64;
            let claimed: i64 = held
                .iter()
                .flat_map(|r| r.claims())
                .filter(|claim| topology.ancestor(claim.domain(), level) == Some(domain))
                .map(|claim| i64::from(claim.gpus()))
                .sum();
            budgets.insert(domain, inside - claimed);
        }
        budgets
    }

    /// Finds GPUs for `waiting` in groups of `group`, each group on one
    /// node, leaving alone what reservations hold: all but the
    /// workload's own, those `ignore` names, and those that yield to
    /// the workload's own. The fullest nodes are used first, so that
    /// whole nodes stay whole.
    fn place(
        &self,
        waiting: &PendingEntry,
        group: u32,
        ignore: &[ReservationId],
    ) -> Option<Vec<u32>> {
        let topology = &self.cluster.topology;
        let yielding = ReservationPlanner::yielding(
            &waiting.workload,
            &self.cluster.reservations,
            at(self.now),
        );
        let held: Vec<&Reservation> = self
            .cluster
            .reservations
            .iter()
            .filter(|r| r.is_active_at(at(self.now)))
            .filter(|r| r.workload() != &waiting.workload)
            .filter(|r| !ignore.contains(r.id()) && !yielding.contains(r.id()))
            .collect();
        let mut budgets = self.budgets(&held);
        let mut by_node: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for gpu in self.cluster.free_gpus() {
            by_node.entry(gpu / 8).or_default().push(gpu);
        }
        let mut nodes: Vec<(usize, u32)> =
            by_node.iter().map(|(&n, free)| (free.len(), n)).collect();
        nodes.sort_unstable();
        let mut chosen: Vec<u32> = Vec::new();
        for (_, node) in nodes {
            let wanted = (waiting.gpus as usize - chosen.len()).min(by_node[&node].len());
            let whole = wanted - wanted % group as usize;
            let mut taken = Vec::new();
            for &gpu in &by_node[&node] {
                if taken.len() == whole {
                    break;
                }
                let around: Vec<DomainId> = budgets
                    .keys()
                    .copied()
                    .filter(|&domain| {
                        let level = topology.domain(domain).unwrap().level();
                        topology.gpu_ancestor(GpuId::new(gpu), level) == Some(domain)
                    })
                    .collect();
                if around.iter().all(|domain| budgets[domain] > 0) {
                    for domain in around {
                        *budgets.get_mut(&domain).unwrap() -= 1;
                    }
                    taken.push(gpu);
                }
            }
            // Only whole groups: the rest of a node is no use.
            taken.truncate(taken.len() - taken.len() % group as usize);
            chosen.extend(taken);
            if chosen.len() == waiting.gpus as usize {
                return Some(chosen);
            }
        }
        None
    }

    fn start(&mut self, waiting: &PendingEntry, gpus: &[u32]) {
        let allocation = self.cluster.hold(waiting.workload.as_str(), gpus);
        let running = RunningEntry::starting(
            waiting,
            allocation,
            H100,
            waiting.gpus,
            0,
            ms(0),
            at(self.now),
        );
        self.state.start(&waiting.workload, running).unwrap();
        self.ledger
            .charge(&waiting.queue, &H100, waiting.gpus)
            .unwrap();
    }

    fn cycle(&mut self) {
        self.now += TICK;
        let now = at(self.now);

        // What is over is over.
        let ended: Vec<WorkloadId> = self
            .state
            .running()
            .values()
            .filter(|run| run.expected_end.is_some_and(|end| end <= now))
            .map(|run| run.workload.clone())
            .collect();
        for id in ended {
            let done = self.state.finish(&id, now).unwrap().entry;
            self.ledger
                .release(&done.queue, &done.model, done.gpus)
                .unwrap();
            self.cluster.release(&id);
        }

        // There is always more small work than fits.
        loop {
            let waiting: u32 = self
                .state
                .pending()
                .values()
                .filter(|e| !self.is_large(&e.workload))
                .map(|e| e.gpus)
                .sum();
            if waiting >= BACKLOG {
                break;
            }
            let mut small = entry(
                &format!("s{:06}", self.next_small),
                "a",
                ("normal", 200),
                1 + self.rng.below(4),
                self.now,
            );
            // 5 to 40 minutes, in whole cycles.
            let cycles = 10 + u64::from(self.rng.below(71));
            small.expected_runtime = Some(ms(cycles * TICK));
            self.next_small += 1;
            self.state.submit(small).unwrap();
        }
        for large in &self.large {
            if large.submit_at == self.now {
                let mut waiting = entry(large.id, "a", ("normal", 200), large.gpus, self.now);
                waiting.expected_runtime = Some(ms(large.runtime));
                self.state.submit(waiting).unwrap();
            }
        }

        // Every large workload that waits has a reservation.
        if self.mode.reserve {
            for index in 0..self.large.len() {
                let id = wid(self.large[index].id);
                let Some(waiting) = self.state.pending().get(&id) else {
                    continue;
                };
                let action = ReservationPlanner::plan(
                    waiting,
                    &H100,
                    self.mode.group,
                    &self.cluster.snapshot(),
                    &self.state,
                    &self.cluster.reservations,
                    &self.config,
                    now,
                );
                let new = match action {
                    ReservationAction::Keep(_) => continue,
                    ReservationAction::Create(new) => new,
                    ReservationAction::Replace { old, new } => {
                        self.cluster.reservations.retain(|r| r.id() != &old);
                        self.large[index].replaced += 1;
                        new
                    }
                    ReservationAction::None(reason) => panic!("no reservation: {reason:?}"),
                };
                self.large[index].promised.get_or_insert((
                    new.expected_start().as_millis(),
                    new.expires_at().as_millis(),
                ));
                self.cluster.reservations.push(new);
            }
        }

        // The cycle: decide in order, then place what was admitted, and
        // what backfill lets through.
        let snapshot = self.cluster.snapshot();
        let decisions = {
            let mut order = OrderedQueues::build(
                &self.state,
                &priorities(),
                &self.queues,
                &self.ledger,
                &self.history,
                &self.capacity,
                &self.config,
                now,
            )
            .unwrap();
            admit_cycle(&mut order, &self.queues, &snapshot, now, u32::MAX)
        };
        for (id, decision) in decisions {
            let waiting = self.state.pending()[&id].clone();
            let large = self.is_large(&id);
            let (ignore, backfilling) = match decision {
                AdmissionDecision::Admit { .. } => (Vec::new(), false),
                AdmissionDecision::Blocked {
                    kind: BlockKind::Capacity,
                    ..
                } if self.mode.backfill => {
                    let grant = BackfillAdvisor::grant(
                        &waiting,
                        &self.cluster.reservations,
                        &snapshot,
                        now,
                    );
                    if grant.is_empty() {
                        continue;
                    }
                    // It says how long it runs, so it will be gone.
                    let finish = self.now + waiting.expected_runtime.unwrap().as_millis();
                    assert!(grant.must_finish_by.is_some_and(|by| at(finish) <= by));
                    (grant.ignore_reservations, true)
                }
                _ => continue,
            };
            let group = if large { self.mode.group } else { 1 };
            let Some(gpus) = self.place(&waiting, group, &ignore) else {
                continue;
            };
            self.start(&waiting, &gpus);
            if large {
                // Its reservation has done its work.
                self.cluster.reservations.retain(|r| r.workload() != &id);
                let record = self.large.iter_mut().find(|l| l.id == id.as_str()).unwrap();
                record.started_at = Some(self.now);
            } else {
                self.small_started += 1;
                self.backfilled += u32::from(backfilling);
            }
        }

        // Nothing is held twice, and no claim of another is eaten into.
        let used = GPUS - self.cluster.free_gpus().len() as u32;
        assert_eq!(used, self.ledger.in_use(&common::qid("a"), &H100));
        self.in_use.push(used);
    }

    fn run(&mut self, hours: u64) {
        while self.now < hours * HOUR {
            self.cycle();
        }
    }

    /// The mean share of the cluster in use from `from` to `to`.
    fn utilization(&self, from: u64, to: u64) -> f64 {
        let cycles = &self.in_use[(from / TICK) as usize..(to / TICK) as usize];
        cycles.iter().map(|&used| f64::from(used)).sum::<f64>()
            / (cycles.len() as f64 * f64::from(GPUS))
    }
}

const SEEDS: [u64; 3] = [0x57A2_7E00, 0x0BAD_5EED, 0xFEED_F00D];

fn minutes(ms: u64) -> f64 {
    ms as f64 / MINUTE as f64
}

#[test]
fn without_a_reservation_a_large_workload_starves() {
    let mode = Mode {
        reserve: false,
        backfill: false,
        group: 1,
    };
    for seed in SEEDS {
        let mut sim = Sim::new(mode, vec![Large::new("big", 64, HOUR)], seed);
        sim.run(13);
        let big = &sim.large[0];
        // Twelve hours on, it has not started: the cluster was never
        // less than three quarters full.
        let least = *sim.in_use[(HOUR / TICK) as usize..].iter().min().unwrap();
        println!(
            "no reservations, seed {seed:#x}: big not started after 12 h; {} small workloads \
             started; the cluster was {:.1} % in use, never less than {least} GPUs",
            sim.small_started,
            sim.utilization(HOUR, 13 * HOUR) * 100.0
        );
        assert_eq!(big.started_at, None);
        assert!(sim.state.pending().contains_key(&wid("big")));
        assert!(least >= GPUS * 3 / 4, "{least} GPUs in use at the least");
        assert!(sim.small_started > 1_500);
    }
}

#[test]
fn a_reservation_starts_the_large_workload_when_promised() {
    let mode = Mode {
        reserve: true,
        backfill: true,
        group: 1,
    };
    for seed in SEEDS {
        // Three large workloads, three hours apart.
        let large = vec![
            Large::new("big-1", 64, HOUR),
            Large::new("big-2", 64, 4 * HOUR),
            Large::new("big-3", 96, 7 * HOUR),
        ];
        let mut sim = Sim::new(mode, large, seed);
        sim.run(10);
        for big in &sim.large {
            let (expected, expires) = big.promised.expect("it was given a reservation");
            let started = big.started_at.expect("it started");
            println!(
                "reserved, seed {seed:#x}: {} ({} GPUs) waited {:.1} min; promised for {:.1} min \
                 after it was submitted, started {:+.1} min from that; {} replacements",
                big.id,
                big.gpus,
                minutes(big.wait().unwrap()),
                minutes(expected - big.submit_at),
                minutes(started) - minutes(expected),
                big.replaced
            );
            // Reserved in the cycle it was submitted in.
            assert!(expected >= big.submit_at && expires == expected + SLIP);
            // It starts when promised: in the cycle its capacity has
            // drained, well within the tolerance.
            assert!(started <= expected + TICK, "{} started late", big.id);
            assert!(started <= expires);
            // The promise never had to be changed.
            assert_eq!(big.replaced, 0, "{}", big.id);
            // And the promise was worth having: no further off than
            // the longest small workload runs.
            assert!(expected - big.submit_at <= LONGEST_SMALL);
            assert!(big.wait().unwrap() <= LONGEST_SMALL + TICK);
        }
        // Nothing is left reserved, and small work went on.
        assert!(sim.cluster.reservations.is_empty());
        assert!(sim.small_started > 1_000);
    }
}

#[test]
fn backfill_keeps_the_cluster_busy_while_a_reservation_drains() {
    for seed in SEEDS {
        let run = |backfill: bool| {
            let mode = Mode {
                reserve: true,
                backfill,
                group: 1,
            };
            let mut sim = Sim::new(mode, vec![Large::new("big", 96, 2 * HOUR)], seed);
            sim.run(5);
            sim
        };
        let (plain, filled) = (run(false), run(true));
        let wait = |sim: &Sim| {
            let big = &sim.large[0];
            (big.submit_at, big.started_at.expect("it started"))
        };
        let during = |sim: &Sim| {
            let (from, to) = wait(sim);
            sim.utilization(from, to)
        };
        println!(
            "backfill, seed {seed:#x}: while the reservation drained the cluster was {:.1} % in \
             use without backfill and {:.1} % with it ({} workloads backfilled); big waited \
             {:.1} min and {:.1} min",
            during(&plain) * 100.0,
            during(&filled) * 100.0,
            filled.backfilled,
            minutes(plain.large[0].wait().unwrap()),
            minutes(filled.large[0].wait().unwrap())
        );
        // Backfill costs the large workload nothing: it starts when it
        // was promised either way.
        for sim in [&plain, &filled] {
            let big = &sim.large[0];
            let (expected, _) = big.promised.unwrap();
            assert!(big.started_at.unwrap() <= expected + TICK);
            assert_eq!(big.replaced, 0);
        }
        assert_eq!(plain.backfilled, 0);
        assert!(
            filled.backfilled >= 10,
            "only {} backfilled",
            filled.backfilled
        );
        // And it keeps the capacity in use meanwhile.
        assert!(
            during(&filled) >= during(&plain) + 0.05,
            "{:.3} with backfill, {:.3} without",
            during(&filled),
            during(&plain)
        );
    }
}

#[test]
fn two_large_workloads_waiting_at_once_both_start_when_promised() {
    let mode = Mode {
        reserve: true,
        backfill: true,
        group: 1,
    };
    for seed in SEEDS {
        let large = vec![Large::new("big-a", 64, HOUR), Large::new("big-b", 48, HOUR)];
        let mut sim = Sim::new(mode, large, seed);
        sim.run(4);
        for big in &sim.large {
            let (expected, _) = big.promised.unwrap();
            let started = big.started_at.expect("it started");
            println!(
                "two at once, seed {seed:#x}: {} promised {:.1} min, started after {:.1} min, \
                 {} replacements",
                big.id,
                minutes(expected - big.submit_at),
                minutes(big.wait().unwrap()),
                big.replaced
            );
            assert!(started <= expected + TICK, "{} started late", big.id);
            assert_eq!(big.replaced, 0);
        }
        // The second was planned beside the first's claim: its promise
        // is the later one.
        assert!(sim.large[1].promised.unwrap().0 >= sim.large[0].promised.unwrap().0);
    }
}

#[test]
fn a_large_workload_that_needs_whole_nodes_is_not_starved_though_its_start_slips() {
    // Eight whole nodes. The small workloads fill nodes from the
    // fullest, so nodes drain one at a time.
    //
    // Seen over these seeds: started 5 to 38 minutes after the first
    // promise, after 32 to 65 minutes of waiting, with 0 to 2
    // replacements; 2 of the 6 started after their first reservation
    // had lapsed.
    let mode = Mode {
        reserve: true,
        backfill: true,
        group: 8,
    };
    let (mut late, mut longest) = (0, 0);
    for seed in SEEDS {
        let large = vec![
            Large::new("big-1", 64, HOUR),
            Large::new("big-2", 64, 5 * HOUR),
        ];
        let mut sim = Sim::new(mode, large, seed);
        sim.run(9);
        for big in &sim.large {
            let (expected, expires) = big.promised.unwrap();
            let started = big.started_at.expect("it started");
            println!(
                "whole nodes, seed {seed:#x}: {} promised {:.1} min, started {:+.1} min from \
                 that, after {:.1} min; {} replacements",
                big.id,
                minutes(expected - big.submit_at),
                minutes(started) - minutes(expected),
                minutes(big.wait().unwrap()),
                big.replaced
            );
            late += u32::from(started > expires);
            longest = longest.max(big.wait().unwrap());
            // The promise counted whole nodes: it is never early.
            assert!(started >= expected);
            // It sits on eight whole nodes.
            let id = format!("alloc-{}", big.id).parse().unwrap();
            if let Some(allocation) = sim.cluster.allocations.get(&id) {
                let mut nodes: Vec<u32> = allocation.gpus().iter().map(|g| g.get() / 8).collect();
                nodes.dedup();
                assert_eq!(nodes.len(), 8, "{}", big.id);
            }
        }
    }
    println!(
        "whole nodes: {late} of 6 started after their first reservation had lapsed; the longest \
         wait was {:.1} min",
        minutes(longest)
    );
    // Not starved: every one started, within two hours, where without
    // a reservation none starts in twelve.
    assert!(
        longest <= 2 * HOUR,
        "one waited {:.1} min",
        minutes(longest)
    );
}
