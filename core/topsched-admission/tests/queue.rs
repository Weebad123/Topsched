//! The registries, the entries and the queue state.

mod common;

use std::collections::BTreeSet;

use common::{
    at, class, class_name, demand, h100_queue, models, ms, pending, priorities, qid, queue, quota,
    registry, run, tenant, wid, workload, workload_in, Spec, B200, H100, HOUR,
};
use topsched_admission::{
    AdmissionError, CheckState, PendingEntry, PriorityRegistry, QueueRegistry, QueueState,
    RunningEntry,
};
use topsched_model::constraints::{GpuSelector, SparePolicy};
use topsched_model::error::ModelError;
use topsched_model::gpu::GpuModel;
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::tenancy::Queue;
use topsched_model::workload::LifecyclePolicy;

fn two_queues() -> QueueRegistry {
    registry(vec![
        h100_queue("a", 1, 8, 16, None),
        h100_queue("b", 1, 8, 16, None),
    ])
}

// ---------------------------------------------------------------------
// PriorityRegistry
// ---------------------------------------------------------------------

#[test]
fn classes_are_found_by_name() {
    let registry = priorities();
    assert_eq!((registry.len(), registry.is_empty()), (3, false));
    assert_eq!(registry.get(&class_name("high")).unwrap().value, 1_000);
    assert_eq!(registry.class(&class_name("low")).unwrap().value, 100);
    assert!(registry.get(&class_name("gold")).is_none());
    assert_eq!(
        registry.class(&class_name("gold")),
        Err(AdmissionError::UnknownPriorityClass("gold".into()))
    );
    // Sorted by name.
    let names: Vec<&str> = registry.classes().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["high", "low", "normal"]);
    assert!(PriorityRegistry::new(vec![]).unwrap().is_empty());
}

#[test]
fn a_class_name_may_not_repeat_but_a_value_may() {
    let err = PriorityRegistry::new(vec![class("a", 1, true), class("a", 2, true)]).unwrap_err();
    assert_eq!(
        err,
        AdmissionError::Model(ModelError::DuplicateEntry {
            kind: "PriorityClassName",
            value: "a".into()
        })
    );
    let shared = PriorityRegistry::new(vec![class("a", 5, true), class("b", 5, false)]).unwrap();
    assert_eq!(shared.len(), 2);
    assert_eq!(shared.next_higher_value(4), Some(5));
    assert_eq!(shared.next_higher_value(5), None);
}

#[test]
fn the_next_higher_value_is_the_lowest_one_above() {
    let registry = priorities();
    for (value, next) in [
        (i32::MIN, Some(100)),
        (99, Some(100)),
        (100, Some(200)),
        (150, Some(200)),
        (199, Some(200)),
        (200, Some(1_000)),
        (999, Some(1_000)),
        (1_000, None),
        (i32::MAX, None),
    ] {
        assert_eq!(registry.next_higher_value(value), next, "above {value}");
    }
    assert_eq!(
        PriorityRegistry::new(vec![]).unwrap().next_higher_value(0),
        None
    );
    // Negative values and the extremes are values like any other.
    let wide = PriorityRegistry::new(vec![
        class("floor", i32::MIN, true),
        class("minus", -5, true),
        class("top", i32::MAX, false),
    ])
    .unwrap();
    assert_eq!(wide.next_higher_value(i32::MIN), Some(-5));
    assert_eq!(wide.next_higher_value(-5), Some(i32::MAX));
    assert_eq!(wide.next_higher_value(i32::MAX), None);
}

// ---------------------------------------------------------------------
// QueueRegistry
// ---------------------------------------------------------------------

#[test]
fn queues_are_sorted_and_found_by_id() {
    let registry = registry(vec![
        h100_queue("b", 2, 0, 8, Some("pool")),
        h100_queue("c", 3, 0, 8, None),
        h100_queue("a", 1, 0, 8, Some("pool")),
    ]);
    let ids: Vec<&str> = registry.queues().iter().map(|q| q.id().as_str()).collect();
    assert_eq!(ids, ["a", "b", "c"]);
    assert_eq!((registry.len(), registry.is_empty()), (3, false));
    assert_eq!(registry.index_of(&qid("b")), Some(1));
    assert_eq!(registry.index_of(&qid("z")), None);
    assert_eq!(registry.get(&qid("c")).unwrap().fair_share_weight(), 3);
    assert_eq!(registry.queue(&qid("a")).unwrap().fair_share_weight(), 1);
    assert_eq!(
        registry.queue(&qid("z")).unwrap_err(),
        AdmissionError::UnknownQueue(qid("z"))
    );
    assert_eq!(
        registry
            .tenant(&"acme".parse().unwrap())
            .unwrap()
            .display_name,
        "ACME"
    );
    assert_eq!(registry.tenants().count(), 1);
}

#[test]
fn cohorts_list_their_members_sorted() {
    let registry = registry(vec![
        h100_queue("d", 1, 0, 8, Some("pool")),
        h100_queue("b", 1, 0, 8, Some("pool")),
        h100_queue("c", 1, 0, 8, Some("other")),
        h100_queue("a", 1, 0, 8, None),
    ]);
    assert_eq!(registry.cohorts().collect::<Vec<_>>(), ["other", "pool"]);
    assert_eq!(registry.cohort_members("pool"), [qid("b"), qid("d")]);
    assert_eq!(registry.cohort_members("other"), [qid("c")]);
    assert!(registry.cohort_members("none").is_empty());
    assert_eq!(registry.cohort_of(&qid("b")), Some("pool"));
    assert_eq!(registry.cohort_of(&qid("a")), None);
    assert_eq!(registry.cohort_of(&qid("z")), None);
}

#[test]
fn the_registry_checks_what_spans_objects() {
    let q = |id: &str| h100_queue(id, 1, 0, 8, None);
    // Two queues with one ID.
    assert_eq!(
        QueueRegistry::new(vec![q("a"), q("b"), q("a")], vec![tenant("acme")]).unwrap_err(),
        AdmissionError::Model(ModelError::DuplicateEntry {
            kind: "QueueId",
            value: "a".into()
        })
    );
    // Two tenants with one ID.
    assert_eq!(
        QueueRegistry::new(vec![], vec![tenant("acme"), tenant("acme")]).unwrap_err(),
        AdmissionError::Model(ModelError::DuplicateEntry {
            kind: "TenantId",
            value: "acme".into()
        })
    );
    // A queue of a tenant nobody registered.
    let err = QueueRegistry::new(vec![q("a")], vec![tenant("globex")]).unwrap_err();
    assert!(
        matches!(&err, AdmissionError::Model(ModelError::Inconsistent { reason })
            if reason.contains("queue a") && reason.contains("tenant acme")),
        "{err:?}"
    );
    // No queues and no tenants is a registry too.
    assert!(QueueRegistry::new(vec![], vec![]).unwrap().is_empty());

    // Every class a queue allows must exist.
    let registry = registry(vec![q("a")]);
    assert_eq!(registry.check_classes(&priorities()), Ok(()));
    let fewer =
        PriorityRegistry::new(vec![class("low", 1, true), class("high", 9, false)]).unwrap();
    assert_eq!(
        registry.check_classes(&fewer),
        Err(AdmissionError::UnknownPriorityClass("normal".into()))
    );
}

// ---------------------------------------------------------------------
// PendingEntry
// ---------------------------------------------------------------------

#[test]
fn an_entry_is_read_off_its_workload() {
    let queues = two_queues();
    let spec = Spec {
        queue: "b",
        class: "normal",
        gpus: 16,
        spares: SparePolicy::new(Some((1, 8))).unwrap(),
        lifecycle: LifecyclePolicy::new(true, ms(30_000), None, None, Some(ms(HOUR))).unwrap(),
        submitted_ms: 5_000,
        ..Spec::default()
    };
    let entry = pending("train", &spec, &queues);
    assert_eq!(entry.workload, wid("train"));
    assert_eq!(entry.queue, qid("b"));
    assert_eq!(entry.tenant.as_str(), "acme");
    assert_eq!((entry.class.as_str(), entry.class_value), ("normal", 200));
    assert!(entry.preemptible);
    assert_eq!(entry.demand_models, models(&[H100]));
    // 16 GPUs and one spare per 8.
    assert_eq!(entry.gpus, 18);
    assert_eq!(entry.expected_runtime, Some(ms(HOUR)));
    assert_eq!(
        (entry.submitted_at, entry.pending_since),
        (at(5_000), at(5_000))
    );
    assert_eq!((entry.attempts, entry.attained_gpu_ms), (0, 0));
    assert!(entry.last_reasons.is_empty() && entry.last_attempt_at.is_none());
    assert!(entry.admission_checks.is_empty() && entry.checks_ready());

    // It survives a round trip through JSON.
    let json = serde_json::to_string(&entry).unwrap();
    assert_eq!(serde_json::from_str::<PendingEntry>(&json).unwrap(), entry);
}

#[test]
fn preemptible_needs_the_class_and_the_workload_to_agree() {
    let queues = two_queues();
    let willing = LifecyclePolicy::new(true, ms(0), None, None, None).unwrap();
    let unwilling = LifecyclePolicy::default();
    let of = |class: &'static str, lifecycle| {
        let spec = Spec {
            class,
            lifecycle,
            ..Spec::default()
        };
        pending("w", &spec, &queues).preemptible
    };
    assert!(of("normal", willing));
    assert!(!of("normal", unwilling));
    // `high` is not preemptible, whatever the workload says.
    assert!(!of("high", willing));
    assert!(!of("high", unwilling));
}

#[test]
fn demand_models_are_the_selector_on_this_cluster() {
    let queues = two_queues();
    let of = |selector: GpuSelector, cluster: &[GpuModel]| {
        let spec = Spec {
            selector,
            ..Spec::default()
        };
        PendingEntry::from_workload(
            &workload("w", &spec),
            &priorities(),
            &queues,
            &models(cluster),
        )
        .unwrap()
        .demand_models
    };
    let cluster = [H100, B200];
    assert_eq!(of(GpuSelector::Model(B200), &cluster), models(&[B200]));
    // A model the cluster does not have: nothing it can run on.
    assert_eq!(
        of(GpuSelector::Model(GpuModel::B300), &cluster),
        models(&[])
    );
    let any: BTreeSet<GpuModel> = models(&[H100, GpuModel::B300, GpuModel::Gb200]);
    assert_eq!(of(GpuSelector::AnyOf(any), &cluster), models(&[H100]));
    assert_eq!(
        of(GpuSelector::AnyOf(BTreeSet::new()), &cluster),
        models(&[])
    );
    // Memory cannot be told from a model name: any model may do.
    assert_eq!(
        of(GpuSelector::MinMemory { mib: 100_000 }, &cluster),
        models(&cluster)
    );
    assert_eq!(of(GpuSelector::MinMemory { mib: 1 }, &[]), models(&[]));
}

#[test]
fn a_workload_that_breaks_the_rules_is_refused() {
    let queues = two_queues();
    let submit = |workload| {
        PendingEntry::from_workload(&workload, &priorities(), &queues, &models(&[H100]))
            .unwrap_err()
    };
    let spec = Spec::default();
    assert_eq!(
        submit(workload_in("w", "nowhere", &spec)),
        AdmissionError::UnknownQueue(qid("nowhere"))
    );
    // A class nobody registered.
    let gold = Spec {
        class: "gold",
        ..Spec::default()
    };
    assert_eq!(
        submit(workload("w", &gold)),
        AdmissionError::UnknownPriorityClass("gold".into())
    );

    // A class the queue does not allow.
    let narrow = Queue::new(
        qid("narrow"),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        1,
        quota(&[], &[(H100, 8)]),
        vec![class_name("low")],
        None,
    )
    .unwrap();
    let narrow = registry(vec![narrow]);
    let err = PendingEntry::from_workload(
        &workload_in("w", "narrow", &spec),
        &priorities(),
        &narrow,
        &models(&[H100]),
    )
    .unwrap_err();
    assert_eq!(
        err,
        AdmissionError::ClassNotAllowed {
            queue: qid("narrow"),
            class: "normal".into()
        }
    );

    // A queue of another tenant, and one of another project.
    let foreign = |tenant_id: &str, project: &str| {
        let queue = Queue::new(
            qid("a"),
            tenant_id.parse().unwrap(),
            project.parse().unwrap(),
            1,
            quota(&[], &[(H100, 8)]),
            vec![class_name("normal")],
            None,
        )
        .unwrap();
        let queues = QueueRegistry::new(vec![queue], vec![tenant(tenant_id)]).unwrap();
        PendingEntry::from_workload(
            &workload("w", &spec),
            &priorities(),
            &queues,
            &models(&[H100]),
        )
        .unwrap_err()
    };
    for (err, needle) in [
        (foreign("globex", "research"), "tenant globex"),
        (foreign("acme", "sales"), "project sales"),
    ] {
        assert!(
            matches!(&err, AdmissionError::Model(ModelError::Inconsistent { reason })
                if reason.contains(needle)),
            "{err:?}"
        );
    }
}

#[test]
fn gpus_and_spares_that_overflow_are_refused() {
    let queues = two_queues();
    // A spare for every GPU, on more than half of u32.
    let spec = Spec {
        gpus: u32::MAX / 2 + 1,
        spares: SparePolicy::new(Some((1, 1))).unwrap(),
        ..Spec::default()
    };
    assert_eq!(
        PendingEntry::from_workload(
            &workload("w", &spec),
            &priorities(),
            &queues,
            &models(&[H100])
        ),
        Err(AdmissionError::Overflow("GPUs and spares"))
    );
    let fits = Spec {
        gpus: u32::MAX / 2,
        ..spec
    };
    assert_eq!(pending("w", &fits, &queues).gpus, u32::MAX - 1);
}

// ---------------------------------------------------------------------
// RunningEntry
// ---------------------------------------------------------------------

#[test]
fn a_running_entry_starts_from_its_pending_entry() {
    let queues = two_queues();
    let spec = Spec {
        gpus: 8,
        lifecycle: LifecyclePolicy::new(true, ms(30_000), None, None, Some(ms(HOUR))).unwrap(),
        ..Spec::default()
    };
    let waiting = pending("w", &spec, &queues);
    let entry = RunningEntry::starting(
        &waiting,
        "alloc-1".parse().unwrap(),
        H100,
        8,
        3,
        ms(30_000),
        at(10_000),
    );
    assert_eq!(
        (entry.workload.as_str(), entry.allocation.as_str()),
        ("w", "alloc-1")
    );
    assert_eq!((entry.queue.as_str(), entry.class_value), ("a", 200));
    assert!(entry.preemptible);
    assert_eq!((&entry.model, entry.gpus, entry.borrowed), (&H100, 8, 3));
    // It borrowed, so what it borrowed can be taken back.
    assert!(entry.can_be_reclaimed_from);
    assert_eq!(entry.started_at, at(10_000));
    assert_eq!(entry.expected_end, Some(at(10_000 + HOUR)));
    assert_eq!(entry.last_checkpoint_at, None);
    assert_eq!(entry.checkpoint_grace, ms(30_000));
    assert!(!entry.preemption_pending);

    let own = run(&waiting, 0);
    assert!(!own.can_be_reclaimed_from);
    // An end too late to represent is not known.
    let late = RunningEntry::starting(
        &waiting,
        "alloc-2".parse().unwrap(),
        H100,
        8,
        0,
        ms(0),
        at(u64::MAX),
    );
    assert_eq!(late.expected_end, None);

    // GPU time: GPUs × time since the start, never negative, never
    // wrapping.
    assert_eq!(entry.gpu_ms(at(10_000)), 0);
    assert_eq!(entry.gpu_ms(at(12_500)), 8 * 2_500);
    assert_eq!(entry.gpu_ms(at(0)), 0);
    assert_eq!(own.gpu_ms(at(u64::MAX)), u64::MAX);

    let json = serde_json::to_string(&entry).unwrap();
    assert_eq!(serde_json::from_str::<RunningEntry>(&json).unwrap(), entry);
}

// ---------------------------------------------------------------------
// QueueState
// ---------------------------------------------------------------------

fn spec_in(queue: &'static str, gpus: u32, submitted_ms: u64) -> Spec {
    Spec {
        queue,
        gpus,
        submitted_ms,
        ..Spec::default()
    }
}

/// The queue index, checked against the pending map.
fn assert_indexed(state: &QueueState) {
    let mut indexed = 0;
    for (queue, ids) in state.queues_with_pending() {
        assert!(!ids.is_empty(), "queue {queue} is indexed with nothing");
        assert_eq!(state.pending_count(queue), ids.len());
        assert!(state.pending_in(queue).eq(ids.iter()));
        for id in ids {
            assert_eq!(&state.pending()[id].queue, queue);
            indexed += 1;
        }
    }
    assert_eq!(indexed, state.pending().len());
    for id in state.pending().keys() {
        assert!(!state.running().contains_key(id), "{id} is in both maps");
    }
}

#[test]
fn submitting_and_withdrawing_keep_the_index() {
    let queues = two_queues();
    let mut state = QueueState::new();
    assert_eq!(state, QueueState::default());
    for (id, queue) in [("w3", "a"), ("w1", "b"), ("w2", "a")] {
        state
            .submit(pending(id, &spec_in(queue, 1, 0), &queues))
            .unwrap();
        assert_indexed(&state);
    }
    assert_eq!(state.pending().len(), 3);
    assert_eq!(
        state.pending_in(&qid("a")).collect::<Vec<_>>(),
        [&wid("w2"), &wid("w3")]
    );
    assert_eq!(state.pending_count(&qid("b")), 1);
    assert_eq!(state.pending_count(&qid("z")), 0);
    assert_eq!(state.pending_in(&qid("z")).count(), 0);

    // A second submission of the same workload changes nothing.
    let before = state.clone();
    assert_eq!(
        state.submit(pending("w1", &spec_in("a", 4, 9), &queues)),
        Err(AdmissionError::DuplicateWorkload(wid("w1")))
    );
    assert_eq!(state, before);

    let gone = state.withdraw(&wid("w1")).unwrap();
    assert_eq!(gone.queue, qid("b"));
    assert_indexed(&state);
    // Queue b has nothing pending and is out of the index.
    assert_eq!(state.queues_with_pending().count(), 1);
    assert_eq!(
        state.withdraw(&wid("w1")),
        Err(AdmissionError::UnknownWorkload(wid("w1")))
    );
    // Withdrawn, it can be submitted again.
    state.submit(gone).unwrap();
    assert_indexed(&state);
}

#[test]
fn attempts_and_checks_are_recorded_on_the_entry() {
    let queues = two_queues();
    let mut state = QueueState::new();
    state
        .submit(pending("w", &Spec::default(), &queues))
        .unwrap();
    let id = wid("w");

    let trail = |code| ReasonTrail::from(vec![Reason::new(code)]);
    state
        .record_attempt(&id, trail(ReasonCode::InsufficientCapacity), at(100))
        .unwrap();
    state
        .record_attempt(&id, trail(ReasonCode::QuotaExceeded), at(200))
        .unwrap();
    let entry = &state.pending()[&id];
    assert_eq!(entry.attempts, 2);
    // The latest reasons replace the earlier ones.
    assert_eq!(entry.last_reasons, trail(ReasonCode::QuotaExceeded));
    assert_eq!(entry.last_attempt_at, Some(at(200)));
    // Trying does not make it wait any less long.
    assert_eq!(entry.pending_since, at(0));

    state.set_check(&id, "budget", CheckState::Pending).unwrap();
    state.set_check(&id, "licence", CheckState::Ready).unwrap();
    assert!(!state.pending()[&id].checks_ready());
    state.set_check(&id, "budget", CheckState::Ready).unwrap();
    assert!(state.pending()[&id].checks_ready());
    state
        .set_check(&id, "licence", CheckState::Rejected)
        .unwrap();
    assert!(!state.pending()[&id].checks_ready());
    assert_eq!(state.pending()[&id].admission_checks.len(), 2);
    assert_eq!(CheckState::default(), CheckState::Pending);

    let nobody = wid("nobody");
    let unknown = Err(AdmissionError::UnknownWorkload(nobody.clone()));
    assert_eq!(
        state.record_attempt(&nobody, ReasonTrail::new(), at(0)),
        unknown
    );
    assert_eq!(
        state.set_check(&nobody, "budget", CheckState::Ready),
        unknown
    );
}

#[test]
fn a_running_workload_holds_what_it_is_set_to_hold() {
    let queues = two_queues();
    let mut state = QueueState::new();
    let waiting = pending("w", &spec_in("a", 4, 0), &queues);
    state.submit(waiting.clone()).unwrap();
    let id = wid("w");
    // Only a workload that runs holds anything.
    assert_eq!(
        state.set_held(&id, 2),
        Err(AdmissionError::UnknownWorkload(id.clone()))
    );
    state.start(&id, run(&waiting, 1_000)).unwrap();
    let before = state.running()[&id].clone();

    // Resized up, and down: the entry says so, and nothing else of it
    // changes.
    state.set_held(&id, 6).unwrap();
    assert_eq!(state.running()[&id].gpus, 6);
    state.set_held(&id, 2).unwrap();
    let after = &state.running()[&id];
    assert_eq!(after.gpus, 2);
    // It has borrowed no more than it holds.
    assert!(after.borrowed <= 2);
    assert_eq!(
        (&after.allocation, &after.queue, after.started_at),
        (&before.allocation, &before.queue, before.started_at)
    );
    assert_indexed(&state);
    // What it holds is what its run is charged for.
    assert_eq!(state.finish(&id, at(11_000)).unwrap().entry.gpus, 2);
}

#[test]
fn a_workload_starts_runs_and_finishes() {
    let queues = two_queues();
    let mut state = QueueState::new();
    let waiting = pending("w", &spec_in("a", 4, 0), &queues);
    state.submit(waiting.clone()).unwrap();
    let id = wid("w");

    state.start(&id, run(&waiting, 1_000)).unwrap();
    assert!(state.pending().is_empty());
    assert_eq!(state.running()[&id].started_at, at(1_000));
    assert_indexed(&state);
    assert_eq!(state.queues_with_pending().count(), 0);
    // Running, it can be neither submitted, withdrawn nor started again.
    assert_eq!(
        state.submit(waiting.clone()),
        Err(AdmissionError::DuplicateWorkload(id.clone()))
    );
    let unknown = AdmissionError::UnknownWorkload(id.clone());
    assert_eq!(state.withdraw(&id), Err(unknown.clone()));
    assert_eq!(state.start(&id, run(&waiting, 2_000)), Err(unknown.clone()));
    assert_eq!(
        state.record_attempt(&id, ReasonTrail::new(), at(0)),
        Err(unknown.clone())
    );

    state.record_checkpoint(&id, at(3_000)).unwrap();
    state.set_preemption_pending(&id, true).unwrap();
    let entry = &state.running()[&id];
    assert_eq!(entry.last_checkpoint_at, Some(at(3_000)));
    assert!(entry.preemption_pending);

    let done = state.finish(&id, at(11_000)).unwrap();
    assert_eq!(done.entry.workload, id);
    // 4 GPUs for 10 seconds.
    assert_eq!(done.attained_gpu_ms, 40_000);
    assert_eq!(state, QueueState::new());
    assert_eq!(state.finish(&id, at(12_000)), Err(unknown.clone()));
    assert_eq!(state.requeue(&id, at(12_000)), Err(unknown.clone()));
    assert_eq!(state.record_checkpoint(&id, at(0)), Err(unknown.clone()));
    assert_eq!(state.set_preemption_pending(&id, false), Err(unknown));
    // Gone, its ID is free again.
    state.submit(waiting).unwrap();
}

#[test]
fn a_start_that_contradicts_the_entry_changes_nothing() {
    let queues = two_queues();
    let mut state = QueueState::new();
    let waiting = pending("w", &spec_in("a", 4, 0), &queues);
    let other = pending("other", &spec_in("b", 4, 0), &queues);
    state.submit(waiting.clone()).unwrap();
    state.submit(other.clone()).unwrap();
    let before = state.clone();
    let id = wid("w");

    let refused = |state: &mut QueueState, entry: RunningEntry, needle: &str| {
        let err = state.start(&id, entry).unwrap_err();
        assert!(
            matches!(&err, AdmissionError::Model(ModelError::Inconsistent { reason })
                if reason.contains(needle)),
            "expected {needle:?} in {err:?}"
        );
    };
    // The entry of another workload.
    refused(&mut state, run(&other, 0), "workload other");
    // The right workload in the wrong queue.
    let mut moved = run(&waiting, 0);
    moved.queue = qid("b");
    refused(&mut state, moved, "queue b");
    // More GPUs borrowed than held.
    let mut greedy = run(&waiting, 0);
    greedy.borrowed = 5;
    refused(&mut state, greedy, "borrowed 5");
    assert_eq!(state, before);
    // Borrowing all of them is the limit.
    let mut all = run(&waiting, 0);
    all.borrowed = 4;
    state.start(&id, all).unwrap();
}

#[test]
fn a_requeued_workload_comes_back_as_it_was_plus_its_run() {
    let queues = two_queues();
    let mut state = QueueState::new();
    let mut waiting = pending("w", &spec_in("a", 4, 500), &queues);
    waiting
        .admission_checks
        .insert("budget".into(), CheckState::Ready);
    state.submit(waiting.clone()).unwrap();
    let id = wid("w");
    state
        .record_attempt(
            &id,
            ReasonTrail::from(vec![Reason::new(ReasonCode::InsufficientCapacity)]),
            at(800),
        )
        .unwrap();
    let tried = state.pending()[&id].clone();

    // First run: 4 GPUs from 1 s to 6 s.
    state.start(&id, run(&tried, 1_000)).unwrap();
    let ended = state.requeue(&id, at(6_000)).unwrap();
    assert_eq!((ended.gpus, ended.started_at), (4, at(1_000)));
    assert!(state.running().is_empty());
    assert_indexed(&state);
    let back = state.pending()[&id].clone();
    assert_eq!(back.attained_gpu_ms, 20_000);
    // Aging starts afresh; its place under FIFO does not.
    assert_eq!(
        (back.pending_since, back.submitted_at),
        (at(6_000), at(500))
    );
    // The attempt is remembered, its reasons are not.
    assert_eq!(back.attempts, 1);
    assert!(back.last_reasons.is_empty() && back.last_attempt_at.is_none());
    // Everything else is as it was.
    let expected = PendingEntry {
        attained_gpu_ms: 20_000,
        pending_since: at(6_000),
        attempts: 1,
        ..waiting
    };
    assert_eq!(back, expected);
    assert_eq!(state.pending_in(&qid("a")).collect::<Vec<_>>(), [&id]);

    // Second run: 4 GPUs from 10 s to 12 s. The GPU time adds up.
    state.start(&id, run(&back, 10_000)).unwrap();
    assert_eq!(
        state.requeue(&id, at(12_000)).unwrap().started_at,
        at(10_000)
    );
    assert_eq!(state.pending()[&id].attained_gpu_ms, 28_000);
    // Third run to the end: the total is that of all three.
    let again = state.pending()[&id].clone();
    state.start(&id, run(&again, 20_000)).unwrap();
    let done = state.finish(&id, at(21_000)).unwrap();
    assert_eq!(done.attained_gpu_ms, 32_000);
    assert_eq!(state, QueueState::new());
}

#[test]
fn many_workloads_move_through_the_state_and_the_index_holds() {
    let queues = registry(vec![
        queue("a", 1, quota(&[], &[(H100, 8)]), None),
        queue("b", 1, quota(&[], &[(H100, 8)]), None),
        queue("c", 1, quota(&[], &[(H100, 8)]), None),
    ]);
    let mut rng = common::Rng(0x5EED_1234);
    let mut state = QueueState::new();
    let names = ["a", "b", "c"];
    let mut next = 0u32;
    let mut now = 0u64;
    let (mut submitted, mut finished, mut requeued) = (0u32, 0u32, 0u32);
    for _ in 0..3_000 {
        now += 10;
        match rng.below(6) {
            0 | 1 => {
                let queue = rng.pick(&names);
                let id = format!("w{next}");
                next += 1;
                state
                    .submit(pending(
                        &id,
                        &spec_in(queue, 1 + rng.below(4), now),
                        &queues,
                    ))
                    .unwrap();
                submitted += 1;
            }
            2 => {
                if let Some(entry) = state.pending().values().next().cloned() {
                    state
                        .start(&entry.workload.clone(), run(&entry, now))
                        .unwrap();
                }
            }
            3 => {
                if let Some(id) = state.running().keys().next_back().cloned() {
                    state.finish(&id, at(now)).unwrap();
                    finished += 1;
                }
            }
            4 => {
                if let Some(id) = state.running().keys().next().cloned() {
                    state.requeue(&id, at(now)).unwrap();
                    requeued += 1;
                }
            }
            _ => {
                if let Some(id) = state.pending().keys().next_back().cloned() {
                    state.withdraw(&id).unwrap();
                    finished += 1;
                }
            }
        }
        assert_indexed(&state);
    }
    assert!(submitted > 500 && finished > 300 && requeued > 100);
    // Nothing was lost: every workload is pending, running or gone.
    assert_eq!(
        (state.pending().len() + state.running().len()) as u32,
        submitted - finished
    );
    let _ = demand(&[]);
}

#[test]
fn a_saved_workload_is_restored_exactly() {
    let queues = two_queues();
    let mut state = QueueState::new();
    for (id, queue) in [("w1", "a"), ("w2", "a"), ("w3", "b")] {
        state
            .submit(pending(id, &spec_in(queue, 2, 0), &queues))
            .unwrap();
    }
    let w1 = wid("w1");
    state
        .start(&w1, run(&state.pending()[&w1].clone(), 10))
        .unwrap();
    let before = state.clone();

    // Whatever is done to the saved workloads, restoring undoes it: a
    // run ended, a waiting one tried, started and withdrawn, and one
    // that did not exist submitted.
    let w2 = wid("w2");
    let w9 = wid("w9");
    let saved: Vec<_> = [&w1, &w2, &w9].map(|id| (id, state.save(id))).into();
    state.requeue(&w1, at(500)).unwrap();
    state
        .record_attempt(&w2, ReasonTrail::new(), at(600))
        .unwrap();
    state
        .start(&w2, run(&state.pending()[&w2].clone(), 700))
        .unwrap();
    state.finish(&w2, at(800)).unwrap();
    state
        .submit(pending("w9", &spec_in("b", 1, 0), &queues))
        .unwrap();
    assert_ne!(state, before);
    for (id, saved) in saved.into_iter().rev() {
        state.restore(id, saved);
    }
    assert_eq!(state, before);
    assert_indexed(&state);
    // A requeue after the restore sees the run as it was: the entry
    // kept aside while it runs came back too.
    assert_eq!(state.requeue(&w1, at(1_010)).unwrap().started_at, at(10));
    assert_eq!(state.pending()[&w1].attained_gpu_ms, 2 * 1_000);
    // Saving is a copy: it compares equal to a second one.
    assert_eq!(before.save(&w1), before.save(&w1));
    assert_ne!(before.save(&w1), before.save(&w2));
}
