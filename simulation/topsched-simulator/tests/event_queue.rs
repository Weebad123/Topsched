//! Event ordering: the [`EventQueue`] against a reference model.
//!
//! The reference is a sorted map from `(time, class, order scheduled)`
//! to the event, which calls an event off by taking it out at once:
//! a structure of another kind, plain enough to be right by reading
//! it. For each of 1 000 seeds, a run of at least 100 000 operations
//! is drawn — schedules, many at one moment and of every class, some
//! in the past; cancellations of events pending, taken, cancelled and
//! never scheduled; takes up to moments before, at and past the next
//! event; looks at the next time and the length — and every answer of
//! the queue is compared with the reference's. Not one may differ.
//!
//! The run goes through the testkit's [`PropertyRun`]: a seed that
//! fails prints the command that runs it again, and leaves a file with
//! the first difference.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};

use topsched_simulator::events::{EventClass, EventId, EventQueue, SimEvent, TimeError};
use topsched_simulator::topsched_core::cycle::Signal;
use topsched_simulator::topsched_core::model::ids::{AllocationId, LinkId, WorkloadId};
use topsched_testkit::harness::{Failure, PropertyRun};
use topsched_testkit::{Rng, Seed};

/// The seeds.
const CASES: u64 = 1_000;

/// The operations of one seed, at least.
const OPS: u64 = 100_000;

/// The reference: a sorted map, cancelling at once.
#[derive(Default)]
struct Reference {
    events: BTreeMap<(u64, EventClass, u64), SimEvent>,
    keys: HashMap<u64, (u64, EventClass, u64)>,
    next: u64,
    now: u64,
}

impl Reference {
    fn schedule(&mut self, at: u64, event: SimEvent) -> Result<EventId, TimeError> {
        if at < self.now {
            return Err(TimeError::Past { at, now: self.now });
        }
        let key = (at, event.class(), self.next);
        self.events.insert(key, event);
        self.keys.insert(self.next, key);
        self.next += 1;
        Ok(EventId(key.2))
    }

    fn cancel(&mut self, id: EventId) -> bool {
        match self.keys.remove(&id.0) {
            Some(key) => self.events.remove(&key).is_some(),
            None => false,
        }
    }

    fn pop_due(&mut self, now: u64) -> Option<(u64, SimEvent)> {
        let (&key, _) = self.events.first_key_value()?;
        if key.0 > now {
            return None;
        }
        let event = self.events.remove(&key)?;
        self.keys.remove(&key.2);
        self.now = key.0;
        Some((key.0, event))
    }

    fn peek_time(&self) -> Option<u64> {
        self.events.first_key_value().map(|(key, _)| key.0)
    }

    fn len(&self) -> usize {
        self.events.len()
    }
}

/// What the run of one seed covered.
#[derive(Default)]
struct Coverage {
    ops: u64,
    scheduled: u64,
    refused_past: u64,
    cancelled: u64,
    cancel_refused: u64,
    taken: u64,
    /// Events taken at the same moment as the one before them.
    ties: u64,
    /// Of those, the ones of a later class than the one before.
    tie_class_steps: u64,
}

/// The things an event may be about, made once.
struct Pool {
    workloads: Vec<WorkloadId>,
    allocations: Vec<AllocationId>,
}

impl Pool {
    fn new() -> Self {
        Self {
            workloads: (0..8)
                .map(|n| WorkloadId::new(format!("w-{n}")).unwrap())
                .collect(),
            allocations: (0..8)
                .map(|n| AllocationId::new(format!("w-{n}-c1")).unwrap())
                .collect(),
        }
    }

    /// An event of any kind.
    fn event(&self, rng: &mut Rng) -> SimEvent {
        let index = rng.below(1_000) as u32;
        let generation = rng.below(4) as u32;
        let n = rng.below(8) as usize;
        match rng.below(10) {
            0 => SimEvent::Arrival { index },
            1 => SimEvent::JobEnd {
                workload: self.workloads[n].clone(),
                generation,
            },
            2 => SimEvent::Checkpoint {
                workload: self.workloads[n].clone(),
                generation,
            },
            3 => SimEvent::AgentSignal {
                signal: Signal::Bound {
                    allocation: self.allocations[n].clone(),
                },
                generation,
            },
            4 => SimEvent::Fault { index },
            5 => SimEvent::Repair { index },
            6 => SimEvent::FlapToggle {
                link: LinkId::new(index),
                remaining: generation,
            },
            7 => SimEvent::EngineWake,
            8 => SimEvent::Sample,
            _ => SimEvent::End,
        }
    }
}

/// Runs `OPS` operations or more drawn from `rng` on a queue and the
/// reference, and returns the first difference, if there is one.
fn run(rng: &mut Rng, pool: &Pool, coverage: &mut Coverage) -> Result<(), String> {
    let mut queue = EventQueue::new();
    let mut reference = Reference::default();
    // How each seed draws: how wide the moments spread, how often an
    // event lands on the moment of the last one taken, how often one
    // is called off.
    let spread = 1 + rng.below(200);
    let tie_bp = 1_000 + rng.below(5_000) as u32;
    let cancel_bp = 500 + rng.below(2_000) as u32;
    let mut last_taken: Option<(u64, EventClass)> = None;
    // The IDs last given, to call off events that are likely pending.
    let mut recent: Vec<EventId> = Vec::with_capacity(64);

    let mut op = 0_u64;
    while op < OPS {
        op += 1;
        let now = reference.now;
        let pending = reference.len();
        // Keep the queue from running dry or growing without end.
        let roll = rng.below(10_000) as u32;
        let schedule_bp = if pending < 16 {
            6_500
        } else if pending > 4_096 {
            2_500
        } else {
            4_500
        };
        if roll < schedule_bp {
            let at = if now > 0 && rng.bernoulli_bp(300) {
                // In the past: both must refuse it.
                now - 1 - rng.below(now.min(spread))
            } else if rng.bernoulli_bp(tie_bp) {
                now
            } else {
                now + rng.below(spread)
                    + if rng.bernoulli_bp(200) {
                        rng.below(1_000_000)
                    } else {
                        0
                    }
            };
            let event = pool.event(rng);
            let got = queue.schedule(at, event.clone());
            let want = reference.schedule(at, event);
            if got != want {
                return Err(format!(
                    "op {op}: schedule at {at}: queue {got:?}, reference {want:?}"
                ));
            }
            match want {
                Ok(id) => {
                    coverage.scheduled += 1;
                    if recent.len() == 64 {
                        recent.swap_remove(rng.below(64) as usize);
                    }
                    recent.push(id);
                }
                Err(_) => coverage.refused_past += 1,
            }
        } else if roll < schedule_bp + cancel_bp {
            // Mostly one given lately, likely pending; else any ID:
            // pending, taken, cancelled, or not yet given.
            let id = match rng.pick(&recent) {
                Some(id) if rng.bernoulli_bp(7_000) => *id,
                _ => EventId(rng.below(reference.next + 4)),
            };
            let got = queue.cancel(id);
            let want = reference.cancel(id);
            if got != want {
                return Err(format!(
                    "op {op}: cancel {id}: queue {got}, reference {want}"
                ));
            }
            if want {
                coverage.cancelled += 1;
            } else {
                coverage.cancel_refused += 1;
            }
        } else if roll < 9_400 {
            // A take: up to before, at or past the next event; or
            // every event of the next moment.
            let next = reference.peek_time();
            let drain = rng.bernoulli_bp(2_000);
            let until = match next {
                Some(next) if drain => next,
                Some(next) => match rng.below(3) {
                    0 => next.saturating_sub(1 + rng.below(spread)),
                    1 => next,
                    _ => next + rng.below(spread),
                },
                None => now + rng.below(spread),
            };
            loop {
                let got = queue.pop_due(until);
                let want = reference.pop_due(until);
                if got != want {
                    return Err(format!(
                        "op {op}: pop_due({until}): queue {got:?}, reference {want:?}"
                    ));
                }
                let Some((time, event)) = want else { break };
                coverage.taken += 1;
                if let Some((last_time, last_class)) = last_taken {
                    if last_time == time {
                        coverage.ties += 1;
                        if event.class() > last_class {
                            coverage.tie_class_steps += 1;
                        }
                    }
                }
                last_taken = Some((time, event.class()));
                if !drain {
                    break;
                }
                op += 1;
            }
            if queue.now() != reference.now {
                return Err(format!(
                    "op {op}: now: queue {}, reference {}",
                    queue.now(),
                    reference.now
                ));
            }
        } else {
            let (got, want) = (queue.peek_time(), reference.peek_time());
            if got != want {
                return Err(format!(
                    "op {op}: peek_time: queue {got:?}, reference {want:?}"
                ));
            }
            let (got, want) = (queue.len(), reference.len());
            if got != want {
                return Err(format!("op {op}: len: queue {got}, reference {want}"));
            }
        }
    }
    // Then everything that is left, to the end.
    loop {
        op += 1;
        let (got, want) = (queue.pop_due(u64::MAX), reference.pop_due(u64::MAX));
        if got != want {
            return Err(format!(
                "op {op}: final pop_due: queue {got:?}, reference {want:?}"
            ));
        }
        if want.is_none() {
            break;
        }
        coverage.taken += 1;
    }
    if !queue.is_empty() || queue.peek_time().is_some() {
        return Err(format!("the queue still holds {} events", queue.len()));
    }
    coverage.ops += op;
    Ok(())
}

#[test]
fn the_queue_agrees_with_the_reference_over_a_thousand_seeds() {
    let pool = Pool::new();
    let totals: [AtomicU64; 8] = Default::default();
    let differences = AtomicU64::new(0);
    let report = PropertyRun::new("topsched-simulator", "the_queue_agrees_with_the_reference")
        .seeds(CASES)
        .try_run(|_seed: Seed, rng: &mut Rng| {
            let mut coverage = Coverage::default();
            let outcome = run(rng, &pool, &mut coverage);
            for (total, value) in totals.iter().zip([
                coverage.ops,
                coverage.scheduled,
                coverage.refused_past,
                coverage.cancelled,
                coverage.cancel_refused,
                coverage.taken,
                coverage.ties,
                coverage.tie_class_steps,
            ]) {
                total.fetch_add(value, Ordering::Relaxed);
            }
            // Every seed must have done what the test is for.
            let floor = |what: &str, value: u64, least: u64| {
                (value < least).then(|| format!("only {value} {what}, fewer than {least}"))
            };
            let thin = floor("operations", coverage.ops, OPS)
                .or_else(|| floor("cancellations", coverage.cancelled, 100))
                .or_else(|| floor("ties", coverage.ties, 100))
                .or_else(|| floor("refused schedules", coverage.refused_past, 10));
            match (outcome, thin) {
                (Ok(()), None) => Ok(()),
                (Err(difference), _) => {
                    differences.fetch_add(1, Ordering::Relaxed);
                    Err(Failure::because(difference))
                }
                (Ok(()), Some(thin)) => Err(Failure::because(thin)),
            }
        });
    let [ops, scheduled, refused, cancelled, cancel_refused, taken, ties, steps] =
        totals.map(|total| total.into_inner());
    println!(
        "event queue: {} seeds on {} threads, {ops} operations ({} a seed at least): {scheduled} \
         scheduled, {refused} refused as past, {cancelled} cancelled, {cancel_refused} \
         cancellations refused, {taken} taken, {ties} same-moment ties of which {steps} across \
         classes; {} differences",
        report.seeds.len(),
        report.threads,
        OPS,
        differences.into_inner(),
    );
    assert!(report.passed(), "{}", report.summary());
    assert_eq!(report.seeds.len() as u64, CASES);
    assert!(ops >= CASES * OPS, "{ops} operations");
}

/// A queue that loses the order of the classes, or of scheduling, is
/// caught: the reference is not blind.
#[test]
fn the_reference_catches_an_order_that_is_wrong() {
    // The reference and a queue keyed on (time, seq) alone part at the
    // first two events of one moment out of class order.
    let mut reference = Reference::default();
    reference.schedule(5, SimEvent::Sample).unwrap();
    reference.schedule(5, SimEvent::Fault { index: 1 }).unwrap();
    let mut naive: BTreeMap<(u64, u64), SimEvent> = BTreeMap::new();
    naive.insert((5, 0), SimEvent::Sample);
    naive.insert((5, 1), SimEvent::Fault { index: 1 });
    let first_naive = naive.pop_first().map(|((time, _), event)| (time, event));
    assert_ne!(first_naive, reference.pop_due(5));
    // And the queue agrees with the reference there.
    let mut queue = EventQueue::new();
    queue.schedule(5, SimEvent::Sample).unwrap();
    queue.schedule(5, SimEvent::Fault { index: 1 }).unwrap();
    assert_eq!(queue.pop_due(5), Some((5, SimEvent::Fault { index: 1 })));
}
