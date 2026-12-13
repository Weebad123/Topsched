//! The inputs of a cycle: signals, carried state, and the check that
//! the parts agree.
//!
//! # Coverage of the inputs
//!
//! `CycleInputs::validate` is what lets a cycle trust its inputs, so it
//! has to notice every way in which the parts can contradict each
//! other, and must not cry wolf over inputs that are fine. The tests
//! below measure both, three ways:
//!
//! * **By rule.** A table of corruptions, each breaking one rule in an
//!   otherwise consistent cluster. Every corruption must be reported,
//!   under its own rule and no other, naming what is wrong; and the
//!   table must reach every rule there is: 14 of 14.
//! * **By field.** Each field of `CycleInputs` in turn is replaced by
//!   one that does not fit the rest. Nine fields are checked and three
//!   are free by design (signals, epoch and seed); the test takes the
//!   struct apart by name, so a field added later has to be sorted
//!   into one group or the other.
//! * **At random.** Hundreds of random consistent clusters must pass
//!   with nothing reported, and every corruption of every one of them
//!   must be caught.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use common::{
    aid, alloc_id, allocation, at, classes, hgx, qid, queue, registry, spec, wid, Parts, Rng, H100,
    HOUR, MINUTE, NOW,
};
use topsched_admission::{
    AdmissionConfig, CheckState, PriorityRegistry, QueueState, QuotaLedger, UsageHistory,
};
use topsched_cycle::inputs::{
    CarryState, CycleInputs, InFlightPreemption, Inconsistency, InputRule, Signal,
};
use topsched_cycle::CycleError;
use topsched_model::allocation::AllocationState;
use topsched_model::ids::{Epoch, GpuId};
use topsched_model::workload::WorkloadKind;

use AllocationState::{Bound, Committed, FabricReady, Released, Releasing, RolledBack, Running};

// ---------------------------------------------------------------------
// Consistent inputs pass
// ---------------------------------------------------------------------

#[test]
fn a_consistent_cluster_passes() {
    let inputs = Parts::base().build();
    assert_eq!(inputs.inconsistencies(), Vec::<Inconsistency>::new());
    assert_eq!(inputs.validate(), Ok(()));
    // The fixture really is in the middle of things.
    assert_eq!(inputs.queues.running().len(), 6);
    assert_eq!(inputs.queues.pending().len(), 3);
    assert_eq!(inputs.workloads.len(), 10);
    assert_eq!(inputs.snapshot.allocations().len(), 8);
    assert_eq!(inputs.carry.deadlines.len(), 3);
    assert_eq!(inputs.signals.len(), 5);
    // Nothing at all is consistent too.
    assert_eq!(Parts::empty().build().validate(), Ok(()));
}

#[test]
fn what_is_allowed_is_not_reported() {
    // Each of these looks odd and is fine.
    let mut parts = Parts::base();
    // Specs of workloads that neither wait nor run: new submissions.
    parts.add_spec("fresh-2", "b", "low", 3);
    // Allocations that are being released or have ended, for workloads
    // the queues no longer know.
    parts
        .allocations
        .push(allocation("left", &[24, 25], Releasing));
    parts
        .allocations
        .push(allocation("failed", &[26, 27], RolledBack));
    // An ended allocation nobody has carried yet.
    parts
        .allocations
        .push(allocation("ended", &[28, 29], Released));
    // A ledger with a queue the registry does not have.
    parts.ledger_queues.push(queue("spare", 0, 8));
    // A class no queue allows.
    parts.classes.push(common::class("urgent", 5_000, false));
    // A preemption all of whose victims have acknowledged.
    let done = parts.preemption(
        "requester",
        &["victim-1", "victim-2"],
        &["victim-1", "victim-2"],
    );
    assert!(done.all_acked());
    parts
        .carry
        .preemptions_in_flight
        .insert(wid("requester"), done);
    // A cycle at the very time the history was last advanced to.
    parts.history_at = parts.now;
    assert_eq!(parts.build().inconsistencies(), []);
}

// ---------------------------------------------------------------------
// Coverage by rule
// ---------------------------------------------------------------------

/// The IDs of the workloads that wait and of those that run.
fn ids(parts: &Parts) -> (Vec<String>, Vec<String>) {
    let name = |entry: &topsched_admission::PendingEntry| entry.workload.to_string();
    (
        parts.pending.iter().map(name).collect(),
        parts.running.iter().map(|(entry, _)| name(entry)).collect(),
    )
}

/// Forgets what is carried about the allocation of `workload`, so that
/// breaking the allocation breaks one rule and not two.
fn uncarry(parts: &mut Parts, workload: &str) {
    parts.carry.deadlines.remove(&alloc_id(workload));
}

/// Makes sure a preemption is in flight, and returns its requester.
fn with_preemption(parts: &mut Parts, rng: &mut Rng) -> String {
    if let Some(requester) = parts.carry.preemptions_in_flight.keys().next() {
        return requester.to_string();
    }
    let (pending, running) = ids(parts);
    let requester = rng.pick(&pending);
    let victim = rng.pick(&running);
    let preemption = parts.preemption(&requester, &[&victim], &[]);
    parts
        .carry
        .preemptions_in_flight
        .insert(wid(&requester), preemption);
    requester
}

/// Replaces the allocation of `workload` by one in `state`.
fn set_state(parts: &mut Parts, workload: &str, state: AllocationState) {
    let id = alloc_id(workload);
    let old = parts
        .allocations
        .iter()
        .position(|a| a.id() == &id)
        .unwrap();
    let gpus: Vec<u32> = parts.allocations[old]
        .gpus()
        .iter()
        .map(|g| g.get())
        .collect();
    parts.allocations[old] = allocation(workload, &gpus, state);
}

/// One way of making consistent inputs inconsistent: its name, the one
/// rule it breaks, and the change. The change returns a word that the
/// report must contain: the name of what is wrong.
type Corruption = (&'static str, InputRule, fn(&mut Parts, &mut Rng) -> String);

/// The live states of an allocation before it is released.
const HOLDING: [AllocationState; 4] = [Committed, FabricReady, Bound, Running];

const CORRUPTIONS: [Corruption; 21] = [
    (
        "a waiting workload without a spec",
        InputRule::WorkloadHasSpec,
        |parts, rng| {
            let id = rng.pick(&ids(parts).0);
            parts.specs.remove(&wid(&id));
            id
        },
    ),
    (
        "a running workload without a spec",
        InputRule::WorkloadHasSpec,
        |parts, rng| {
            let id = rng.pick(&ids(parts).1);
            parts.specs.remove(&wid(&id));
            id
        },
    ),
    (
        "a spec under another workload's ID",
        InputRule::SpecUnderOwnId,
        |parts, rng| {
            let id = rng.pick(&ids(parts).0);
            let spec = parts.specs[&wid(&id)].clone();
            parts.specs.insert(wid("alias"), spec);
            "alias".into()
        },
    ),
    (
        "a waiting workload whose spec names another queue",
        InputRule::SpecNamesQueue,
        |parts, rng| {
            let id = rng.pick(&ids(parts).0);
            let entry = parts
                .pending
                .iter()
                .find(|e| e.workload == wid(&id))
                .unwrap();
            let other = if entry.queue == qid("a") { "b" } else { "a" };
            parts
                .specs
                .insert(wid(&id), spec(&id, other, "normal", WorkloadKind::Batch, 1));
            id
        },
    ),
    (
        "a running workload whose spec names another queue",
        InputRule::SpecNamesQueue,
        |parts, rng| {
            let id = rng.pick(&ids(parts).1);
            let (entry, _) = parts
                .running
                .iter()
                .find(|(e, _)| e.workload == wid(&id))
                .unwrap();
            let other = if entry.queue == qid("a") { "b" } else { "a" };
            parts
                .specs
                .insert(wid(&id), spec(&id, other, "normal", WorkloadKind::Batch, 1));
            id
        },
    ),
    (
        "a workload in a queue that is not registered",
        InputRule::QueueRegistered,
        |parts, rng| {
            let (pending, running) = ids(parts);
            let id = rng.pick(&[pending, running].concat());
            let queue = parts.specs[&wid(&id)].queue().clone();
            parts.queues.retain(|known| known.id() != &queue);
            id
        },
    ),
    (
        "a registered queue the ledger does not have",
        InputRule::LedgerHasQueue,
        |parts, rng| {
            let gone = rng.pick(&["a", "b"]);
            parts.ledger_queues.retain(|known| known.id() != &qid(gone));
            format!("queue {gone} ")
        },
    ),
    (
        "a class that a queue allows and nobody registered",
        InputRule::ClassRegistered,
        |parts, rng| {
            let gone = rng.pick(&["low", "normal", "high"]);
            parts.classes.retain(|class| class.name.as_str() != gone);
            format!("class {gone},")
        },
    ),
    (
        "a running workload whose allocation is gone",
        InputRule::RunningHasAllocation,
        |parts, rng| {
            let id = rng.pick(&ids(parts).1);
            parts.allocations.retain(|a| a.id() != &alloc_id(&id));
            uncarry(parts, &id);
            id
        },
    ),
    (
        "a running workload on another's allocation",
        InputRule::AllocationOfWorkload,
        |parts, rng| {
            let running = ids(parts).1;
            let at = rng.below(running.len() as u32) as usize;
            let other = &running[(at + 1) % running.len()];
            parts.running[at].1.allocation = alloc_id(other);
            running[at].clone()
        },
    ),
    (
        "a running workload whose allocation was released",
        InputRule::AllocationLive,
        |parts, rng| {
            let id = rng.pick(&ids(parts).1);
            set_state(parts, &id, Released);
            uncarry(parts, &id);
            id
        },
    ),
    (
        "a running workload whose allocation was rolled back",
        InputRule::AllocationLive,
        |parts, rng| {
            let id = rng.pick(&ids(parts).1);
            set_state(parts, &id, RolledBack);
            uncarry(parts, &id);
            id
        },
    ),
    (
        "hardware held for a workload nobody knows",
        InputRule::HeldByRunning,
        |parts, rng| {
            let state = rng.pick(&HOLDING);
            parts
                .allocations
                .push(allocation("ghost", &[30, 31], state));
            "alloc-ghost".into()
        },
    ),
    (
        "hardware held for a workload that waits",
        InputRule::HeldByRunning,
        |parts, rng| {
            let id = rng.pick(&ids(parts).0);
            let state = rng.pick(&HOLDING);
            parts.allocations.push(allocation(&id, &[30, 31], state));
            id
        },
    ),
    (
        "a deadline for an allocation that is not there",
        InputRule::DeadlineForLive,
        |parts, _| {
            let deadline = (Committed, at(parts.now + MINUTE));
            parts.carry.deadlines.insert(aid("alloc-nowhere"), deadline);
            "alloc-nowhere".into()
        },
    ),
    (
        "a deadline for an allocation that has ended",
        InputRule::DeadlineForLive,
        |parts, rng| {
            let state = rng.pick(&[Released, RolledBack]);
            parts.allocations.push(allocation("over", &[30, 31], state));
            let deadline = (Releasing, at(parts.now + MINUTE));
            parts.carry.deadlines.insert(alloc_id("over"), deadline);
            "alloc-over".into()
        },
    ),
    (
        "an allocation carried as ended that is live",
        InputRule::TerminalHasEnded,
        |parts, rng| {
            let id = rng.pick(&ids(parts).1);
            parts
                .carry
                .terminal_since
                .insert(alloc_id(&id), at(parts.now));
            id
        },
    ),
    (
        "an allocation carried as ended that is not there",
        InputRule::TerminalHasEnded,
        |parts, _| {
            parts
                .carry
                .terminal_since
                .insert(aid("alloc-nowhere"), at(parts.now));
            "alloc-nowhere".into()
        },
    ),
    (
        "a preemption filed under another workload",
        InputRule::PreemptionConsistent,
        |parts, rng| {
            let requester = with_preemption(parts, rng);
            let preemption = parts
                .carry
                .preemptions_in_flight
                .remove(&wid(&requester))
                .unwrap();
            // Filed under a workload the queues know, so that only the
            // filing is wrong.
            let other = ids(parts).1[0].clone();
            parts
                .carry
                .preemptions_in_flight
                .insert(wid(&other), preemption);
            format!("filed under {other}")
        },
    ),
    (
        "a preemption for a workload nobody knows",
        InputRule::PreemptionConsistent,
        |parts, rng| {
            let requester = with_preemption(parts, rng);
            parts
                .pending
                .retain(|entry| entry.workload != wid(&requester));
            requester
        },
    ),
    (
        "an acknowledgement from a workload that is no victim",
        InputRule::PreemptionConsistent,
        |parts, rng| {
            let requester = with_preemption(parts, rng);
            let preemption = parts
                .carry
                .preemptions_in_flight
                .get_mut(&wid(&requester))
                .unwrap();
            preemption.acked.insert(wid("stranger"));
            "stranger".into()
        },
    ),
];

/// The one corruption that needs no target: the clock ran backwards.
const TIME_RAN_BACKWARDS: Corruption = (
    "a cycle before the last one",
    InputRule::TimeMovesOn,
    |parts, rng| {
        parts.history_at = parts.now + 1 + u64::from(rng.below(1_000));
        parts.history_at.to_string()
    },
);

fn corruptions() -> Vec<Corruption> {
    let mut all = CORRUPTIONS.to_vec();
    all.push(TIME_RAN_BACKWARDS);
    all
}

/// Applies `corruption` to `parts` and checks that it is reported:
/// under its rule and no other, naming what is wrong, and first.
#[track_caller]
fn assert_caught(mut parts: Parts, corruption: Corruption, rng: &mut Rng, context: &str) {
    let (name, rule, change) = corruption;
    let needle = change(&mut parts, rng);
    let inputs = parts.build();
    let found = inputs.inconsistencies();
    assert!(!found.is_empty(), "{context}{name}: nothing was reported");
    for inconsistency in &found {
        assert_eq!(inconsistency.rule, rule, "{context}{name}: {inconsistency}");
    }
    assert!(
        found
            .iter()
            .any(|inconsistency| inconsistency.detail.contains(&needle)),
        "{context}{name}: no report names {needle:?}: {found:?}"
    );
    // `validate` gives the first of them, with its rule in front.
    let message = format!("{}: {}", rule.as_str(), found[0].detail);
    assert_eq!(found[0].to_string(), message);
    assert_eq!(
        inputs.validate(),
        Err(CycleError::InconsistentInputs(message)),
        "{context}{name}"
    );
}

#[test]
fn every_corruption_is_reported_under_its_own_rule() {
    let all = corruptions();
    let mut rng = Rng(0x1F2E_3D4C);
    for &corruption in &all {
        assert_caught(Parts::base(), corruption, &mut rng, "");
    }
    // And the table reaches every rule there is.
    let reached: BTreeSet<InputRule> = all.iter().map(|&(_, rule, _)| rule).collect();
    println!(
        "{} corruptions caught, covering {} of {} rules",
        all.len(),
        reached.len(),
        InputRule::ALL.len()
    );
    assert_eq!(reached, BTreeSet::from(InputRule::ALL));
    assert_eq!(InputRule::ALL.len(), 14);
}

#[test]
fn several_inconsistencies_are_all_reported_in_rule_order() {
    // Eight corruptions that have nothing to do with each other, at
    // once.
    let chosen = [
        "a spec under another workload's ID",
        "a registered queue the ledger does not have",
        "a class that a queue allows and nobody registered",
        "hardware held for a workload nobody knows",
        "a deadline for an allocation that is not there",
        "an allocation carried as ended that is not there",
        "an acknowledgement from a workload that is no victim",
        "a cycle before the last one",
    ];
    let mut parts = Parts::base();
    let mut rng = Rng(7);
    let mut expected = BTreeSet::new();
    for (name, rule, change) in corruptions() {
        if chosen.contains(&name) {
            change(&mut parts, &mut rng);
            expected.insert(rule);
        }
    }
    assert_eq!(expected.len(), 8);
    let inputs = parts.build();
    let found = inputs.inconsistencies();
    let rules: Vec<InputRule> = found
        .iter()
        .map(|inconsistency| inconsistency.rule)
        .collect();
    // Every one of them, and nothing else.
    assert_eq!(rules.iter().copied().collect::<BTreeSet<_>>(), expected);
    // In the order of the rules, which is the order of `ALL`.
    assert!(rules.is_sorted());
    let position = |rule: &InputRule| InputRule::ALL.iter().position(|r| r == rule).unwrap();
    assert!(rules.iter().map(position).is_sorted());
    // `validate` stops at the first.
    assert_eq!(
        inputs.validate(),
        Err(CycleError::InconsistentInputs(found[0].to_string()))
    );
    assert_eq!(found[0].rule, InputRule::SpecUnderOwnId);
    // The same inputs give the same report.
    assert_eq!(inputs.inconsistencies(), found);
}

#[test]
fn every_offender_is_listed_in_id_order() {
    // Queue b is not registered: every workload in it is reported,
    // those that wait first, each group by ID.
    let mut parts = Parts::base();
    parts.queues.retain(|known| known.id() != &qid("b"));
    let found = parts.build().inconsistencies();
    let named: Vec<&str> = found
        .iter()
        .map(|inconsistency| inconsistency.detail.split(' ').nth(1).unwrap())
        .collect();
    assert_eq!(
        named,
        ["p-2", "r-bound", "r-running", "victim-1", "victim-2"]
    );
    assert!(found.iter().all(|i| i.rule == InputRule::QueueRegistered));
    assert_eq!(
        found[0].detail,
        "workload p-2 is in queue b, which is not registered"
    );
}

#[test]
fn rules_have_stable_names() {
    let names: Vec<&str> = InputRule::ALL.iter().map(|rule| rule.as_str()).collect();
    assert_eq!(
        names,
        [
            "workload-has-spec",
            "spec-under-own-id",
            "spec-names-queue",
            "queue-registered",
            "ledger-has-queue",
            "class-registered",
            "running-has-allocation",
            "allocation-of-workload",
            "allocation-live",
            "held-by-running",
            "deadline-for-live",
            "terminal-has-ended",
            "preemption-consistent",
            "time-moves-on",
        ]
    );
    for rule in InputRule::ALL {
        // The name is the serialized form and the printed form.
        assert_eq!(serde_json::to_value(rule).unwrap(), rule.as_str());
        assert_eq!(rule.to_string(), rule.as_str());
        let read: InputRule = serde_json::from_value(rule.as_str().into()).unwrap();
        assert_eq!(read, rule);
    }
    assert!(InputRule::ALL.is_sorted());
}

// ---------------------------------------------------------------------
// Coverage by field
// ---------------------------------------------------------------------

#[test]
fn every_field_of_the_inputs_is_checked_or_free_by_design() {
    let base = Parts::base();
    // Another cluster altogether, to take mismatching parts from.
    let mut other = Parts::empty();
    other.run("elsewhere", "a", "normal", &[0, 1], Running);
    other.wait("waiting-elsewhere", "b", "low", 1);
    other
        .carry
        .deadlines
        .insert(alloc_id("elsewhere"), (Running, at(NOW)));
    let other = other.build();

    // Taken apart by name: a field added to `CycleInputs` does not
    // compile here until it is put in one of the two groups below.
    let CycleInputs {
        snapshot,
        workloads,
        queues,
        quota,
        history,
        priorities,
        queue_registry,
        signals,
        carry,
        now,
        epoch,
        seed,
    } = other;

    // Checked: with this one field from elsewhere, the inputs no
    // longer pass.
    type Swap = Box<dyn Fn(&mut CycleInputs)>;
    let checked: Vec<(&str, Swap)> = vec![
        (
            "snapshot",
            Box::new(move |inputs| inputs.snapshot = snapshot.clone()),
        ),
        (
            "workloads",
            Box::new(move |inputs| inputs.workloads = workloads.clone()),
        ),
        (
            "queues",
            Box::new(move |inputs| inputs.queues = queues.clone()),
        ),
        ("quota", {
            let empty = QuotaLedger::new(&registry(Vec::new()));
            assert_ne!(quota, empty);
            Box::new(move |inputs| inputs.quota = empty.clone())
        }),
        ("history", {
            let later = UsageHistory::new(&AdmissionConfig::default(), at(NOW + HOUR));
            assert_ne!(history, later);
            Box::new(move |inputs| inputs.history = later.clone())
        }),
        ("priorities", {
            let none = PriorityRegistry::new(Vec::new()).unwrap();
            assert_ne!(priorities, none);
            Box::new(move |inputs| inputs.priorities = none.clone())
        }),
        ("queue_registry", {
            let none = registry(Vec::new());
            assert_ne!(queue_registry, none);
            Box::new(move |inputs| inputs.queue_registry = none.clone())
        }),
        (
            "carry",
            Box::new(move |inputs| inputs.carry = carry.clone()),
        ),
        ("now", {
            assert_eq!(now, at(NOW));
            Box::new(|inputs| inputs.now = at(NOW - HOUR))
        }),
    ];
    for (field, swap) in &checked {
        let mut inputs = base.build();
        assert_eq!(inputs.validate(), Ok(()));
        swap(&mut inputs);
        assert!(
            matches!(inputs.validate(), Err(CycleError::InconsistentInputs(_))),
            "a mismatching `{field}` went unnoticed"
        );
    }

    // Free by design: any value will do.
    let free: Vec<(&str, Swap)> = vec![
        ("signals", {
            let about_nothing = vec![
                Signal::Bound {
                    allocation: aid("alloc-nobody"),
                },
                Signal::JobFinished {
                    workload: wid("nobody"),
                },
            ];
            assert_ne!(signals, about_nothing);
            Box::new(move |inputs| inputs.signals = about_nothing.clone())
        }),
        ("epoch", {
            assert_eq!(epoch, Epoch::new(3));
            Box::new(|inputs| inputs.epoch = Epoch::new(u64::MAX))
        }),
        ("seed", {
            assert_eq!(seed, 42);
            Box::new(|inputs| inputs.seed = u64::MAX)
        }),
    ];
    for (field, swap) in &free {
        let mut inputs = base.build();
        swap(&mut inputs);
        assert_eq!(inputs.validate(), Ok(()), "`{field}` is not checked");
    }
    println!(
        "{} of {} fields are checked against the others; {} are free",
        checked.len(),
        checked.len() + free.len(),
        free.len()
    );
    assert_eq!((checked.len(), free.len()), (9, 3));
}

// ---------------------------------------------------------------------
// Coverage at random
// ---------------------------------------------------------------------

/// A random consistent cluster: two to six workloads running, one to
/// five waiting, now and then allocations on their way out and a
/// preemption in flight. GPUs 30 and 31 are never used.
fn random_parts(rng: &mut Rng) -> Parts {
    let mut parts = Parts::empty();
    let queues = ["a", "b"];
    let class_names = ["low", "normal", "high"];
    let mut next_gpu = 0u32;
    let mut gpus = |count: u32| {
        let taken: Vec<u32> = (next_gpu..next_gpu + count).collect();
        next_gpu += count;
        taken
    };
    for index in 0..2 + rng.below(5) {
        let held = gpus(1 + rng.below(4));
        let state = rng.pick(&HOLDING);
        let id = format!("run-{index}");
        parts.run(&id, rng.pick(&queues), rng.pick(&class_names), &held, state);
        if state != Running && rng.chance(70) {
            let deadline = (state, at(parts.now + MINUTE));
            parts.carry.deadlines.insert(alloc_id(&id), deadline);
        }
    }
    for index in 0..1 + rng.below(5) {
        let id = format!("wait-{index}");
        parts.wait(
            &id,
            rng.pick(&queues),
            rng.pick(&class_names),
            1 + rng.below(8),
        );
    }
    if rng.chance(50) {
        parts
            .allocations
            .push(allocation("leaving", &gpus(2), Releasing));
        let deadline = (Releasing, at(parts.now + MINUTE));
        parts.carry.deadlines.insert(alloc_id("leaving"), deadline);
    }
    if rng.chance(50) {
        let state = rng.pick(&[Released, RolledBack]);
        parts.allocations.push(allocation("past", &gpus(2), state));
        parts
            .carry
            .terminal_since
            .insert(alloc_id("past"), at(parts.now - MINUTE));
    }
    if rng.chance(40) {
        with_preemption(&mut parts, rng);
    }
    for index in 0..rng.below(3) {
        parts.add_spec(&format!("new-{index}"), rng.pick(&queues), "normal", 1);
    }
    parts.carry.cycle_counter = rng.next();
    parts.history_at = parts.now - u64::from(rng.below(1_000));
    assert!(next_gpu <= 30);
    parts
}

#[test]
fn random_consistent_clusters_pass_and_every_corruption_of_them_is_caught() {
    const CLUSTERS: u32 = 300;
    let all = corruptions();
    let mut caught = 0u32;
    let mut per_rule: BTreeMap<InputRule, u32> = BTreeMap::new();
    for index in 0..CLUSTERS {
        let mut rng = Rng(0x00C0_FFEE_0000_0001 + u64::from(index));
        let parts = random_parts(&mut rng);
        // No false alarm.
        let inputs = parts.build();
        assert_eq!(inputs.inconsistencies(), [], "cluster {index}");
        assert_eq!(inputs.validate(), Ok(()), "cluster {index}");
        // No miss.
        for &corruption in &all {
            let context = format!("cluster {index}: ");
            assert_caught(parts.clone(), corruption, &mut rng, &context);
            caught += 1;
            *per_rule.entry(corruption.1).or_default() += 1;
        }
    }
    println!(
        "{CLUSTERS} random consistent clusters passed with nothing reported; {caught} corruptions \
         of them were all caught, each under its own rule, over {} rules",
        per_rule.len()
    );
    assert_eq!(caught, CLUSTERS * all.len() as u32);
    assert_eq!(per_rule.len(), InputRule::ALL.len());
    assert!(per_rule.values().all(|&count| count >= CLUSTERS));
}

#[test]
fn checking_a_large_cluster_is_quick() {
    // 20 480 GPUs with a workload running on every node and 20 000
    // waiting. The check looks things up; it recounts nothing.
    let mut parts = Parts::empty();
    parts.topology = hgx(80, 32);
    for node in 0..2_560u32 {
        let gpus: Vec<u32> = (node * 8..node * 8 + 8).collect();
        let queue = if node % 2 == 0 { "a" } else { "b" };
        parts.run(&format!("run-{node:04}"), queue, "normal", &gpus, Running);
    }
    for index in 0..20_000u32 {
        parts.wait(&format!("wait-{index:05}"), "a", "low", 1 + index % 8);
    }
    let inputs = parts.build();
    let start = Instant::now();
    assert_eq!(inputs.validate(), Ok(()));
    let took = start.elapsed();
    println!(
        "validated {} running and {} waiting workloads on {} GPUs in {took:?}",
        inputs.queues.running().len(),
        inputs.queues.pending().len(),
        inputs.snapshot.topology().gpu_count()
    );
    // About 90 ms in a debug build on the development machine.
    assert!(took.as_millis() < 2_000, "validation took {took:?}");
    // One workload out of 22 560 out of line is found.
    let mut broken = inputs.clone();
    broken.workloads.remove(&wid("wait-19999"));
    assert_eq!(
        broken.validate(),
        Err(CycleError::InconsistentInputs(
            "workload-has-spec: workload wait-19999 has no spec".into()
        ))
    );
    assert_eq!(broken.inconsistencies().len(), 1);
    let _ = (H100, classes(), QueueState::new());
}

// ---------------------------------------------------------------------
// Signals and carried state
// ---------------------------------------------------------------------

/// One signal of every kind.
fn one_of_each() -> Vec<Signal> {
    let allocation = || alloc_id("w");
    let workload = || wid("w");
    vec![
        Signal::FabricReady {
            allocation: allocation(),
        },
        Signal::FabricFailed {
            allocation: allocation(),
            detail: "partition key rejected".into(),
        },
        Signal::Bound {
            allocation: allocation(),
        },
        Signal::BindFailed {
            allocation: allocation(),
            detail: "node unreachable".into(),
        },
        Signal::Started {
            allocation: allocation(),
        },
        Signal::JobFinished {
            workload: workload(),
        },
        Signal::ReleaseConfirmed {
            allocation: allocation(),
        },
        Signal::CheckpointAck {
            workload: workload(),
        },
        Signal::Withdraw {
            workload: workload(),
        },
        Signal::AdmissionCheck {
            workload: workload(),
            check: "budget".into(),
            state: CheckState::Ready,
        },
        Signal::SpareSwap {
            allocation: allocation(),
            failed_gpu: GpuId::new(7),
        },
        Signal::ScaleReplicas {
            workload: workload(),
            replicas: 12,
        },
    ]
}

#[test]
fn signals_round_trip_and_name_what_they_are_about() {
    let signals = one_of_each();
    let mut kinds = BTreeSet::new();
    for signal in &signals {
        let json = serde_json::to_value(signal).unwrap();
        // Serialized as `{"<kind>": {…}}`, in kebab case.
        let fields = json.as_object().unwrap();
        assert_eq!(fields.keys().collect::<Vec<_>>(), [signal.kind()]);
        assert_eq!(&serde_json::from_value::<Signal>(json).unwrap(), signal);
        assert!(kinds.insert(signal.kind()));
        // About an allocation or about a workload, never both or
        // neither.
        assert_ne!(signal.allocation().is_some(), signal.workload().is_some());
    }
    assert_eq!(kinds.len(), 12);
    assert_eq!(
        serde_json::to_string(&signals[9]).unwrap(),
        r#"{"admission-check":{"workload":"w","check":"budget","state":"ready"}}"#
    );
    assert_eq!(signals[10].allocation(), Some(&alloc_id("w")));
    assert_eq!(signals[11].workload(), Some(&wid("w")));
    // A kind nobody knows is refused, not guessed at.
    assert!(serde_json::from_str::<Signal>(r#"{"exploded":{"allocation":"a"}}"#).is_err());
}

#[test]
fn carried_state_round_trips() {
    let carry = Parts::base().carry;
    let json = serde_json::to_string(&carry).unwrap();
    assert_eq!(serde_json::from_str::<CarryState>(&json).unwrap(), carry);
    assert_eq!(carry.cycle_counter, 7);
    // Nothing carried is the default.
    let nothing = CarryState::default();
    assert!(nothing.deadlines.is_empty() && nothing.preemptions_in_flight.is_empty());
    assert!(nothing.terminal_since.is_empty());
    assert_eq!(nothing.cycle_counter, 0);
    assert_eq!(
        serde_json::from_str::<CarryState>(&serde_json::to_string(&nothing).unwrap()).unwrap(),
        nothing
    );

    // A preemption is done when every victim has acknowledged.
    let preemption: &InFlightPreemption = &carry.preemptions_in_flight[&wid("requester")];
    assert_eq!(preemption.plan.victims.len(), 2);
    assert!(!preemption.all_acked());
    let mut done = preemption.clone();
    done.acked.insert(wid("victim-2"));
    assert!(done.all_acked());
    // One with no victims has nobody to wait for.
    done.plan.victims.clear();
    done.acked.clear();
    assert!(done.all_acked());
}
