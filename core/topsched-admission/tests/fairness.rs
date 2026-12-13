//! Long-run fairness and safety, measured.
//!
//! A small cluster is run for days of simulated time, a scheduling cycle
//! every 30 seconds: workloads arrive, the cycle builds the order, fills
//! the free GPUs through it, workloads run for their time and leave. The
//! harness does only what a scheduler would do with this crate; every
//! decision about who goes next and whether a queue may take more is the
//! crate's.
//!
//! # What is asserted
//!
//! * **Safety, every cycle.** No queue holds more than its limit. The
//!   cluster holds no more than it has. No admission that borrows leaves
//!   a cohort above what it is guaranteed. No queue is refused, by quota,
//!   GPUs its own guarantee covers. The ledger kept by charges and
//!   releases equals one rebuilt from the running workloads.
//! * **Fairness, in the long run.** Each queue's share of the GPU time
//!   handed out is compared with the share it is entitled to: in
//!   proportion to its weight, after queues that want less than their
//!   share, or are capped by their limit, have had what they can use.
//!   The deviation is asserted over the whole run and over every
//!   four-hour window of it, and printed.
//! * **Guarantees.** A queue that lent its guarantee gets it back within
//!   the time the borrowers' workloads take to finish, and keeps it: a
//!   borrower with a better standing does not take it again.
//! * **The cost of aging.** A step of aging shorter than workloads wait
//!   is shown to flatten the shares, so that the default is not chosen
//!   blind.
//!
//! The bounds are a few times what the runs show, printed beside them:
//! wide enough for another seed, tight enough to catch an ordering that
//! has stopped being fair.

mod common;

use std::collections::BTreeMap;

use common::{
    at, demand, entry, h100_queue, ms, priorities, qid, registry, Rng, H100, HOUR, MINUTE,
};
use topsched_admission::{
    AdmissionConfig, GpuDemand, OrderedQueues, OrderingPolicy, PriorityRegistry, QueueRegistry,
    QueueState, QuotaLedger, RunningEntry, UsageHistory,
};
use topsched_model::ids::{QueueId, WorkloadId};

/// The length of a scheduling cycle.
const TICK: u64 = 30_000;
/// The window fairness is also measured over.
const WINDOW: u64 = 4 * HOUR;

/// One queue of a scenario.
#[derive(Clone)]
struct Lane {
    name: &'static str,
    weight: u32,
    guaranteed: u32,
    limit: u32,
    cohort: Option<&'static str>,
    /// When the queue starts submitting.
    active_from: u64,
    /// The most GPUs the queue wants at once, running and waiting
    /// together; `None` if it always wants more.
    wants: Option<u32>,
}

impl Lane {
    /// A queue that always wants more and whose quota is the cluster.
    fn open(name: &'static str, weight: u32, cluster: u32) -> Self {
        Self {
            name,
            weight,
            guaranteed: cluster,
            limit: cluster,
            cohort: None,
            active_from: 0,
            wants: None,
        }
    }
}

/// What a run measured.
#[derive(Debug, Default)]
struct Report {
    /// GPU-milliseconds each queue ran, after the warm-up.
    served: BTreeMap<&'static str, u128>,
    /// The same per window.
    windows: Vec<BTreeMap<&'static str, u128>>,
    /// The most GPUs each queue held at once.
    peak: BTreeMap<&'static str, u32>,
    /// GPUs each queue held at the end of every cycle.
    held: BTreeMap<&'static str, Vec<u32>>,
    started: u32,
    /// Admissions that borrowed from a cohort.
    borrowing: u32,
    /// The longest any workload waited before it started.
    longest_wait: u64,
    /// The same per queue.
    waits: BTreeMap<&'static str, u64>,
    /// The GPU time the cluster could have run, after the warm-up.
    offered: u128,
    cycles: u32,
}

impl Report {
    fn total(&self) -> u128 {
        self.served.values().sum()
    }

    fn share(&self, queue: &str) -> f64 {
        self.served[queue] as f64 / self.total() as f64
    }

    /// The mean GPUs `queue` held from `from` to `to`.
    fn mean_held(&self, queue: &str, from: u64, to: u64) -> f64 {
        let cycles = &self.held[queue][(from / TICK) as usize..(to / TICK) as usize];
        cycles.iter().map(|&g| f64::from(g)).sum::<f64>() / cycles.len() as f64
    }

    /// The first time at or after `from` that `queue` held `gpus`.
    fn reached(&self, queue: &str, gpus: u32, from: u64) -> Option<u64> {
        let first = (from / TICK) as usize;
        self.held[queue][first..]
            .iter()
            .position(|&held| held >= gpus)
            .map(|cycle| (first + cycle + 1) as u64 * TICK)
    }
}

struct Sim {
    lanes: Vec<Lane>,
    cluster: u32,
    queues: QueueRegistry,
    priorities: PriorityRegistry,
    config: AdmissionConfig,
    capacity: GpuDemand,
    state: QueueState,
    ledger: QuotaLedger,
    history: UsageHistory,
    now: u64,
    rng: Rng,
    next_id: u32,
    /// The most GPUs a workload asks for.
    largest: u32,
}

impl Sim {
    fn new(lanes: Vec<Lane>, cluster: u32, seed: u64) -> Self {
        let queues = registry(
            lanes
                .iter()
                .map(|l| h100_queue(l.name, l.weight, l.guaranteed, l.limit, l.cohort))
                .collect(),
        );
        // The defaults, but for a half-life short enough that a run of
        // two days is the long run.
        let config = AdmissionConfig {
            half_life: ms(HOUR),
            default_policy: OrderingPolicy::Fifo,
            ..AdmissionConfig::default()
        };
        config.validate().unwrap();
        Self {
            ledger: QuotaLedger::new(&queues),
            history: UsageHistory::new(&config, at(0)),
            capacity: demand(&[(H100, cluster)]),
            state: QueueState::new(),
            priorities: priorities(),
            queues,
            config,
            lanes,
            cluster,
            now: 0,
            rng: Rng(seed),
            next_id: 0,
            largest: 8,
        }
    }

    fn in_use(&self, queue: &str) -> u32 {
        self.ledger.in_use(&qid(queue), &H100)
    }

    fn total_in_use(&self) -> u32 {
        self.lanes.iter().map(|l| self.in_use(l.name)).sum()
    }

    /// Keeps every active queue supplied with waiting workloads.
    fn arrivals(&mut self) {
        for lane in self.lanes.clone() {
            if self.now < lane.active_from {
                continue;
            }
            let queue = qid(lane.name);
            loop {
                let waiting: u32 = self
                    .state
                    .pending_in(&queue)
                    .map(|id| self.state.pending()[id].gpus)
                    .sum();
                let enough = match lane.wants {
                    // Always a backlog worth a quarter of the cluster.
                    None => waiting >= self.cluster / 4,
                    Some(wants) => waiting + self.in_use(lane.name) >= wants,
                };
                if enough {
                    break;
                }
                let gpus = self.rng.pick(&[1, 1, 2, 2, 4, self.largest]);
                // 5 to 40 minutes, in whole cycles.
                let runtime = (10 + u64::from(self.rng.below(71))) * TICK;
                let mut waiting = entry(
                    &format!("w{}", self.next_id),
                    lane.name,
                    ("normal", 200),
                    gpus,
                    self.now,
                );
                waiting.expected_runtime = Some(ms(runtime));
                self.next_id += 1;
                self.state.submit(waiting).unwrap();
            }
        }
    }

    /// One scheduling cycle: the order is built and the free GPUs are
    /// filled through it. Safety is checked at every admission.
    fn cycle(&mut self, report: &mut Report) {
        let mut free = self.cluster - self.total_in_use();
        let mut order = OrderedQueues::build(
            &self.state,
            &self.priorities,
            &self.queues,
            &self.ledger,
            &self.history,
            &self.capacity,
            &self.config,
            at(self.now),
        )
        .unwrap();
        let mut starts: Vec<(WorkloadId, u32)> = Vec::new();
        while free > 0 {
            let Some(waiting) = order.next() else { break };
            let queue = &waiting.queue;
            let headroom = order.ledger().guaranteed_headroom(queue, &H100);
            let allowed = order.admissible_models(waiting).any(|model| *model == H100);
            // A queue is never refused what its guarantee covers.
            assert!(
                allowed || waiting.gpus > headroom,
                "{queue} was refused {} GPUs with {headroom} of its guarantee unused",
                waiting.gpus
            );
            let admit = allowed && waiting.gpus <= free;
            order
                .on_tried(&waiting.workload, admit.then_some((H100, waiting.gpus)))
                .unwrap();
            if !admit {
                continue;
            }
            free -= waiting.gpus;
            let borrowed = waiting.gpus.saturating_sub(headroom);
            if borrowed > 0 {
                report.borrowing += 1;
                // Borrowing never overdraws the cohort.
                let cohort = self.queues.cohort_of(queue).expect("only cohorts lend");
                let (held, guaranteed) = self.queues.cohort_members(cohort).iter().fold(
                    (0, 0),
                    |(held, guaranteed), member| {
                        (
                            held + order.ledger().in_use(member, &H100),
                            guaranteed + order.ledger().guaranteed(member, &H100),
                        )
                    },
                );
                assert!(
                    held <= guaranteed,
                    "cohort {cohort} holds {held} of {guaranteed} after {queue} borrowed"
                );
            }
            let waited = self.now - waiting.submitted_at.as_millis();
            report.longest_wait = report.longest_wait.max(waited);
            let longest = report.waits.entry(self.name_of(queue)).or_default();
            *longest = (*longest).max(waited);
            starts.push((waiting.workload.clone(), borrowed));
        }
        let working = order.ledger().clone();
        drop(order);

        for (id, borrowed) in starts {
            let waiting = self.state.pending()[&id].clone();
            let running = RunningEntry::starting(
                &waiting,
                format!("alloc-{id}").parse().unwrap(),
                H100,
                waiting.gpus,
                borrowed,
                ms(0),
                at(self.now),
            );
            self.ledger
                .charge(&waiting.queue, &H100, waiting.gpus)
                .unwrap();
            self.state.start(&id, running).unwrap();
            report.started += 1;
        }
        // What the order charged is what was committed.
        assert_eq!(self.ledger, working);
    }

    /// Checks what must hold after every cycle.
    fn check(&self, report: &mut Report) {
        assert!(self.total_in_use() <= self.cluster);
        for lane in &self.lanes {
            let held = self.in_use(lane.name);
            assert!(
                held <= lane.limit,
                "{} holds {held}, over its limit of {}",
                lane.name,
                lane.limit
            );
            let peak = report.peak.entry(lane.name).or_default();
            *peak = (*peak).max(held);
            report.held.entry(lane.name).or_default().push(held);
        }
        if report.cycles.is_multiple_of(64) {
            let mut recounted = QuotaLedger::new(&self.queues);
            recounted.rebuild(&self.state).unwrap();
            assert_eq!(self.ledger, recounted);
        }
    }

    /// Runs for `hours`, measuring after `warm_up` hours.
    fn run(&mut self, hours: u64, warm_up: u64) -> Report {
        let mut report = Report::default();
        for lane in &self.lanes {
            report.served.insert(lane.name, 0);
        }
        while self.now < hours * HOUR {
            // Time passes: what runs is charged for it.
            self.now += TICK;
            self.history.advance(at(self.now));
            let measured = self.now > warm_up * HOUR;
            if measured {
                report.offered += u128::from(self.cluster) * u128::from(TICK);
                if (self.now - warm_up * HOUR - 1) / WINDOW >= report.windows.len() as u64 {
                    report.windows.push(BTreeMap::new());
                }
            }
            let mut ended = Vec::new();
            for running in self.state.running().values() {
                let used = u64::from(running.gpus) * TICK;
                self.history.charge(&running.queue, &running.model, used);
                if measured {
                    let name = self.name_of(&running.queue);
                    *report.served.entry(name).or_default() += u128::from(used);
                    let window = report.windows.last_mut().unwrap();
                    *window.entry(name).or_default() += u128::from(used);
                }
                if running.expected_end.is_some_and(|end| end <= at(self.now)) {
                    ended.push(running.workload.clone());
                }
            }
            for id in ended {
                let done = self.state.finish(&id, at(self.now)).unwrap().entry;
                self.ledger
                    .release(&done.queue, &done.model, done.gpus)
                    .unwrap();
            }
            self.arrivals();
            self.cycle(&mut report);
            self.check(&mut report);
            report.cycles += 1;
        }
        report
    }

    fn name_of(&self, queue: &QueueId) -> &'static str {
        self.lanes
            .iter()
            .map(|lane| lane.name)
            .find(|name| *name == queue.as_str())
            .unwrap()
    }
}

/// How far each queue's share is from the share it is entitled to, as a
/// fraction of the entitlement: over the whole run, and the worst over
/// any window.
fn deviations(report: &Report, entitled: &[(&'static str, f64)]) -> (f64, f64) {
    let off = |served: &BTreeMap<&'static str, u128>| {
        let total: u128 = entitled
            .iter()
            .map(|(queue, _)| served.get(queue).copied().unwrap_or(0))
            .sum();
        entitled
            .iter()
            .map(|&(queue, share)| {
                let got = served.get(queue).copied().unwrap_or(0) as f64 / total as f64;
                (got / share - 1.0).abs()
            })
            .fold(0.0, f64::max)
    };
    let whole = off(&report.served);
    let window = report.windows.iter().map(off).fold(0.0, f64::max);
    (whole, window)
}

/// Jain's fairness index of each queue's share over its entitlement: 1
/// when every queue has exactly what it is entitled to.
fn jain(report: &Report, entitled: &[(&'static str, f64)]) -> f64 {
    let total: u128 = entitled.iter().map(|(queue, _)| report.served[queue]).sum();
    let ratios: Vec<f64> = entitled
        .iter()
        .map(|&(queue, share)| report.served[queue] as f64 / total as f64 / share)
        .collect();
    let sum: f64 = ratios.iter().sum();
    let squares: f64 = ratios.iter().map(|r| r * r).sum();
    sum * sum / (ratios.len() as f64 * squares)
}

const SEEDS: [u64; 3] = [0x5EED_0001, 0xFA1E_5A7E, 0x0DD_C0FFEE];

fn describe(
    what: &str,
    seed: u64,
    report: &Report,
    entitled: &[(&'static str, f64)],
) -> (f64, f64) {
    let (whole, window) = deviations(report, entitled);
    let shares: Vec<String> = entitled
        .iter()
        .map(|&(queue, share)| {
            format!(
                "{queue} {:.2} % (entitled {:.2} %)",
                report.share(queue) * 100.0,
                share * 100.0
            )
        })
        .collect();
    println!(
        "{what}, seed {seed:#x}: {}; off by {:.2} % over the run, {:.2} % in the worst window; \
         Jain {:.5}; {} started, {} borrowing, longest wait {} min, {:.1} % of the cluster used",
        shares.join(", "),
        whole * 100.0,
        window * 100.0,
        jain(report, entitled),
        report.started,
        report.borrowing,
        report.longest_wait / MINUTE,
        report.total() as f64 / report.offered as f64 * 100.0
    );
    (whole, window)
}

/// The hours a scenario runs, and those before measuring starts.
const HOURS: u64 = 48;
const WARM_UP: u64 = 6;

/// Asserts the deviations of `describe` against their bounds.
#[track_caller]
fn assert_fair(what: &str, (whole, window): (f64, f64), most: f64, most_in_a_window: f64) {
    assert!(
        whole <= most,
        "{what}: shares are off by {:.2} % over the run; the bound is {:.0} %",
        whole * 100.0,
        most * 100.0
    );
    assert!(
        window <= most_in_a_window,
        "{what}: shares are off by {:.2} % in one window; the bound is {:.0} %",
        window * 100.0,
        most_in_a_window * 100.0
    );
}

#[test]
fn saturated_queues_share_the_cluster_by_weight() {
    // Three queues that always want more, weights 1 : 2 : 5, quotas that
    // never bind. Seen: off by at most 2.3 % over the run and 3.6 % in a
    // window; Jain's index 0.9998 or better.
    let entitled = [("a", 0.125), ("b", 0.25), ("c", 0.625)];
    for seed in SEEDS {
        let lanes = vec![
            Lane::open("a", 1, 256),
            Lane::open("b", 2, 256),
            Lane::open("c", 5, 256),
        ];
        let report = Sim::new(lanes, 256, seed).run(HOURS, WARM_UP);
        let off = describe("weights 1:2:5", seed, &report, &entitled);
        assert_fair("weights 1:2:5", off, 0.06, 0.10);
        assert!(jain(&report, &entitled) >= 0.999);
        // Fairness is not bought with idle GPUs or with starvation: the
        // cluster is full, and nothing waits more than four hours.
        // Seen: 100 %, and 105 minutes at most.
        assert!(report.total() * 100 >= report.offered * 99);
        assert!(report.longest_wait <= 4 * HOUR);
        assert!(report.started > 5_000 && report.cycles == (HOURS * HOUR / TICK) as u32);
    }
}

#[test]
fn a_queue_that_wants_less_gets_it_and_the_rest_is_shared_by_weight() {
    // Weights 1 : 1 : 2 would give `a` 64 of 256 GPUs; it wants 24. It
    // gets them, promptly, and `b` and `c` share what is left 1 : 2.
    // Seen: b : c off by at most 0.8 % over the run and 1.4 % in a
    // window; `a` holds 25.6 to 25.8 GPUs and waits 4 to 6 minutes at
    // most, where workloads of `b` and `c` wait up to 54.
    let entitled = [("b", 1.0 / 3.0), ("c", 2.0 / 3.0)];
    for seed in SEEDS {
        let modest = Lane {
            wants: Some(24),
            ..Lane::open("a", 1, 256)
        };
        let lanes = vec![modest, Lane::open("b", 1, 256), Lane::open("c", 2, 256)];
        let report = Sim::new(lanes, 256, seed).run(HOURS, WARM_UP);
        let off = describe("b:c beside a modest a", seed, &report, &entitled);
        assert_fair("b:c beside a modest a", off, 0.04, 0.06);
        let held = report.mean_held("a", WARM_UP * HOUR, HOURS * HOUR);
        let wait = report.waits["a"];
        println!(
            "   a held {held:.1} GPUs of the 24 it wants ({:.2} % of the GPU time), longest wait {} s",
            report.share("a") * 100.0,
            wait / 1_000
        );
        // It asks in workloads of up to 8, so it can be up to 7 over.
        assert!((22.0..=31.0).contains(&held), "a held {held}");
        // Furthest below its share, it is first in every cycle, and
        // waits only for enough GPUs to come free at once.
        assert!(wait <= 20 * MINUTE, "a waited {wait} ms");
        assert!(report.total() * 100 >= report.offered * 99);
    }
}

#[test]
fn a_limit_is_never_exceeded_and_what_it_leaves_is_shared_by_weight() {
    // `d` has ten times the weight of `a` and a limit of 32 GPUs. It is
    // held to 32, cycle by cycle, and `a` and `b` share the rest 1 : 3.
    // Seen: a : b off by at most 1.8 % over the run and 4.7 % in a
    // window; `d` holds 31.4 on average and 32 at most.
    let entitled = [("a", 0.25), ("b", 0.75)];
    for seed in SEEDS {
        let capped = Lane {
            guaranteed: 32,
            limit: 32,
            ..Lane::open("d", 10, 256)
        };
        let lanes = vec![Lane::open("a", 1, 256), Lane::open("b", 3, 256), capped];
        let report = Sim::new(lanes, 256, seed).run(HOURS, WARM_UP);
        let off = describe("a:b beside a capped d", seed, &report, &entitled);
        assert_fair("a:b beside a capped d", off, 0.05, 0.12);
        let held = report.mean_held("d", WARM_UP * HOUR, HOURS * HOUR);
        println!(
            "   d held {held:.1} GPUs of its limit of 32, {} at most",
            report.peak["d"]
        );
        // The harness asserts the limit every cycle; this is the sum.
        assert_eq!(report.peak["d"], 32);
        // The limit binds: without it `d` would be entitled to 183.
        assert!(held >= 29.0, "d held {held}");
        assert!(report.total() * 100 >= report.offered * 99);
    }
}

#[test]
fn a_lender_gets_its_guarantee_back_and_keeps_it() {
    // `a` and `b` are a cohort, each guaranteed 96 GPUs and allowed 192.
    // `c`, in no cohort, is guaranteed 64. For twelve hours `a` asks for
    // nothing and `b` borrows all of `a`'s guarantee. Then `a` wakes up.
    //
    // `b`'s workloads run for 40 minutes at most, so `a` must be back at
    // its guarantee by then; it gets every GPU `b` gives up. After that
    // both stay at 96: `a`, whose standing is far better, may not borrow
    // what `b` is waiting to use.
    //
    // Seen: `a` at 88 GPUs within 8 to 10 minutes. Afterwards both hold
    // 95.8 to 96.1 on average, are under 88 for 7 to 27 minutes of the
    // 21 hours, and never under 73. Before borrowing was kept off what a
    // lender waits to use, `b` fell to 9 GPUs and stayed under 88 for
    // nearly two hours.
    const WAKE: u64 = 12 * HOUR;
    const END: u64 = 36 * HOUR;
    for seed in SEEDS {
        let member = |name, active_from| Lane {
            name,
            weight: 1,
            guaranteed: 96,
            limit: 192,
            cohort: Some("pool"),
            active_from,
            wants: None,
        };
        let outsider = Lane {
            guaranteed: 64,
            limit: 64,
            ..Lane::open("c", 1, 256)
        };
        let lanes = vec![member("a", WAKE), member("b", 0), outsider];
        let report = Sim::new(lanes, 256, seed).run(END / HOUR, 2);

        // While `a` sleeps, `b` uses both guarantees and `c` its own.
        let before = |queue| report.mean_held(queue, 2 * HOUR, WAKE);
        println!(
            "lend and reclaim, seed {seed:#x}: before a wakes a {:.1}, b {:.1}, c {:.1}; {} admissions borrowed",
            before("a"),
            before("b"),
            before("c"),
            report.borrowing
        );
        // But for the cycle in which it wakes.
        assert!(before("a") < 0.1);
        assert!(before("b") >= 185.0 && report.peak["b"] <= 192);
        assert!(before("c") >= 60.0 && report.peak["c"] <= 64);
        assert!(report.borrowing > 1_000);

        // `a` is back within the longest runtime of a borrower, give or
        // take a cycle: 88 is its guarantee less one largest workload.
        let back = report
            .reached("a", 88, WAKE)
            .expect("a never got its guarantee back");
        println!(
            "   a held 88 GPUs {} min after it woke",
            (back - WAKE) / MINUTE
        );
        assert!(back - WAKE <= 40 * MINUTE + 2 * TICK);

        // From three hours on, both keep what they are guaranteed.
        let settled = WAKE + 3 * HOUR;
        let cycles = ((END - settled) / TICK) as usize;
        for queue in ["a", "b"] {
            let held = &report.held[queue][(settled / TICK) as usize..];
            let mean = report.mean_held(queue, settled, END);
            let low = held.iter().filter(|&&gpus| gpus < 88).count();
            let least = held.iter().min().unwrap();
            println!(
                "   {queue} then held {mean:.1} GPUs on average, {least} at least, under 88 for {} min of {}",
                low as u64 * TICK / MINUTE,
                cycles as u64 * TICK / MINUTE
            );
            assert!((93.0..=99.0).contains(&mean), "{queue} held {mean}");
            // Under its guarantee by more than a workload less than 5 %
            // of the time, and never by more than a third.
            assert!(low * 20 <= cycles, "{queue} was under 88 for {low} cycles");
            assert!(*least >= 64, "{queue} fell to {least}");
        }
        // The queue outside the cohort never noticed.
        assert!(report.mean_held("c", settled, END) >= 60.0);
    }
}

#[test]
fn a_short_aging_step_trades_fair_share_for_shorter_waits() {
    // The same three queues as in the first test, with a point of
    // priority for every 10 minutes of waiting instead of every 6
    // hours. Workloads here wait half an hour and more, so within the
    // class the order becomes first come, first served across queues,
    // and the weights 1 : 2 : 5 count for little. This is what the
    // order is specified to do; the test is here so that the price of a
    // short step is a number and not a surprise.
    //
    // Seen: `a` gets 27 % where it is entitled to 12.5 %, and `c` 40 %
    // for 62.5 %; the longest wait falls from about 90 minutes to 33.
    let entitled = [("a", 0.125), ("b", 0.25), ("c", 0.625)];
    let seed = SEEDS[0];
    let run = |step: Option<u64>| {
        let lanes = vec![
            Lane::open("a", 1, 256),
            Lane::open("b", 2, 256),
            Lane::open("c", 5, 256),
        ];
        let mut sim = Sim::new(lanes, 256, seed);
        if let Some(step) = step {
            sim.config.aging_step = ms(step);
        }
        sim.run(HOURS, WARM_UP)
    };
    let patient = run(None);
    let eager = run(Some(10 * MINUTE));
    describe("aging every 6 hours", seed, &patient, &entitled);
    let (off, _) = describe("aging every 10 minutes", seed, &eager, &entitled);
    // The lightest queue gets far more than its weight entitles it to.
    assert!(off > 0.5, "an eager step cost only {off}");
    assert!(eager.share("a") > 1.5 * 0.125 && eager.share("c") < 0.8 * 0.625);
    // What it buys: nobody waits as long.
    assert!(eager.longest_wait < patient.longest_wait);
    // Safety does not depend on the step: the harness checked every
    // cycle of both runs.
    assert!(eager.total() * 100 >= eager.offered * 99);
}
