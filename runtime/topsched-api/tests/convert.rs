//! The engine's types as messages: golden messages for each mapping,
//! round trips through them, and the messages they refuse.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{classes, job, queues, tenants, H100, NOW};
use topsched_api::convert::{
    cluster_status_response, model_counts, model_counts_from, workload_view, ClusterStatus,
    TopologySummary, WorkloadPhase, WorkloadStatusView, WorkloadView,
};
use topsched_api::topsched_engine::engine::CycleSummary;
use topsched_api::topsched_engine::topsched_core::admission::{
    PendingEntry, PriorityRegistry, QueueRegistry, RunningEntry,
};
use topsched_api::topsched_engine::topsched_core::cycle::decisions::DecisionKind;
use topsched_api::topsched_engine::topsched_core::prelude::{DecisionRecord, Topology};
use topsched_api::topsched_engine::topsched_core::topology::loader::from_spec;
use topsched_api::topsched_engine::{EngineStatus, TriggerReason, WorkloadRecord, WorkloadStatus};
use topsched_api::topsched_model::gpu::GpuModel;
use topsched_api::topsched_model::ids::{AllocationId, DomainId, Revision, Timestamp};
use topsched_api::topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_api::topsched_model::topology::TopologyLevel;
use topsched_api::topsched_proto::convert::topology_summary;
use topsched_api::topsched_proto::{v1, ConvertError};

fn at(ms: u64) -> Timestamp {
    Timestamp::from_millis(ms)
}

fn entry(record_spec: &topsched_api::topsched_model::workload::Workload) -> PendingEntry {
    PendingEntry::from_workload(
        record_spec,
        &PriorityRegistry::new(classes()).unwrap(),
        &QueueRegistry::new(queues(), tenants()).unwrap(),
        &BTreeSet::from([H100]),
    )
    .unwrap()
}

fn trail() -> ReasonTrail {
    ReasonTrail::from(vec![
        Reason::new(ReasonCode::InsufficientCapacity).with_detail("3 of 8 free"),
        Reason::new(ReasonCode::QuotaExceeded),
    ])
}

fn decision(kind: DecisionKind, reasons: Vec<Reason>) -> DecisionRecord {
    DecisionRecord {
        cycle: 7,
        revision: Revision::new(40),
        policy_fingerprint: 99,
        workload: Some("w1".parse().unwrap()),
        kind,
        admission: None,
        scope: None,
        score: None,
        top_reasons: reasons,
        notes: Vec::new(),
    }
}

/// A record in each stored status, the pending and running ones with
/// waits and attempts that differ from the defaults.
fn records() -> (
    WorkloadRecord,
    WorkloadRecord,
    WorkloadRecord,
    WorkloadRecord,
) {
    let spec = job("w1", 4);
    let submitted = WorkloadRecord::submitted(spec.clone());

    let mut waiting = entry(&spec);
    waiting.attempts = 3;
    waiting.pending_since = at(NOW + 500);
    waiting.last_reasons = trail();
    let pending = WorkloadRecord {
        spec: spec.clone(),
        status: WorkloadStatus::Pending(waiting.clone()),
    };

    let running_entry = RunningEntry::starting(
        &waiting,
        AllocationId::new("w1-c7").unwrap(),
        H100,
        4,
        0,
        topsched_api::topsched_model::ids::DurationMs::from_millis(1_000),
        at(NOW + 9_000),
    );
    let running = WorkloadRecord {
        spec: spec.clone(),
        status: WorkloadStatus::Running {
            started: waiting,
            running: running_entry,
        },
    };
    let ended = WorkloadRecord {
        spec,
        status: WorkloadStatus::Ended,
    };
    (submitted, pending, running, ended)
}

fn status(message: &v1::WorkloadView) -> &v1::WorkloadStatus {
    message.status.as_ref().unwrap()
}

// ---------------------------------------------------------------------
// Phases
// ---------------------------------------------------------------------

#[test]
fn phases_map_one_to_one_onto_the_schemas() {
    let expected = [
        (
            WorkloadPhase::Pending,
            v1::WorkloadPhase::Pending,
            "pending",
        ),
        (
            WorkloadPhase::Running,
            v1::WorkloadPhase::Running,
            "running",
        ),
        (
            WorkloadPhase::Finished,
            v1::WorkloadPhase::Finished,
            "finished",
        ),
        (
            WorkloadPhase::Withdrawn,
            v1::WorkloadPhase::Withdrawn,
            "withdrawn",
        ),
        (
            WorkloadPhase::Rejected,
            v1::WorkloadPhase::Rejected,
            "rejected",
        ),
    ];
    assert_eq!(WorkloadPhase::ALL.len(), expected.len());
    for (phase, message, name) in expected {
        assert_eq!(v1::WorkloadPhase::from(phase), message);
        assert_eq!(WorkloadPhase::try_from(message), Ok(phase));
        assert_eq!(WorkloadPhase::from_i32(message as i32, "phase"), Ok(phase));
        assert_eq!(phase.to_string(), name);
        assert_eq!(
            phase.has_ended(),
            !matches!(phase, WorkloadPhase::Pending | WorkloadPhase::Running)
        );
    }
    assert_eq!(
        WorkloadPhase::try_from(v1::WorkloadPhase::Unspecified),
        Err(ConvertError::Unspecified {
            path: String::new()
        })
    );
    assert_eq!(
        WorkloadPhase::from_i32(0, "phases[1]"),
        Err(ConvertError::Unspecified {
            path: "phases[1]".into()
        })
    );
    assert_eq!(
        WorkloadPhase::from_i32(42, "phases[0]"),
        Err(ConvertError::UnknownEnum {
            path: "phases[0]".into(),
            value: 42
        })
    );
}

#[test]
fn a_records_phase_is_its_status_and_for_an_ended_one_its_last_decision() {
    let (submitted, pending, running, ended) = records();
    let any = decision(DecisionKind::Placed, Vec::new());
    for latest in [None, Some(&any)] {
        assert_eq!(
            WorkloadPhase::of(&submitted, latest),
            WorkloadPhase::Pending
        );
        assert_eq!(WorkloadPhase::of(&pending, latest), WorkloadPhase::Pending);
        assert_eq!(WorkloadPhase::of(&running, latest), WorkloadPhase::Running);
    }
    let cases = [
        (Some(DecisionKind::Withdrawn), WorkloadPhase::Withdrawn),
        (Some(DecisionKind::Rejected), WorkloadPhase::Rejected),
        (Some(DecisionKind::Released), WorkloadPhase::Finished),
        (
            Some(DecisionKind::LifecycleAdvanced),
            WorkloadPhase::Finished,
        ),
        (Some(DecisionKind::Placed), WorkloadPhase::Finished),
        // Nothing known of why: it finished.
        (None, WorkloadPhase::Finished),
    ];
    for (kind, phase) in cases {
        let latest = kind.map(|kind| decision(kind, Vec::new()));
        assert_eq!(
            WorkloadPhase::of(&ended, latest.as_ref()),
            phase,
            "{kind:?}"
        );
    }
}

// ---------------------------------------------------------------------
// Workloads: golden messages
// ---------------------------------------------------------------------

#[test]
fn golden_submitted() {
    let (submitted, ..) = records();
    let message = workload_view(&submitted, Revision::new(12), None);
    assert_eq!(message.revision, 12);
    assert_eq!(message.spec, Some(v1::Workload::from(&submitted.spec)));
    assert_eq!(
        status(&message),
        &v1::WorkloadStatus {
            phase: v1::WorkloadPhase::Pending as i32,
            allocation_id: None,
            attempts: 0,
            pending_since_ms: Some(NOW),
            started_at_ms: None,
            finished_at_ms: None,
            last_reasons: Some(v1::ReasonTrail { reasons: vec![] }),
            rejected_reason: None,
        }
    );
}

#[test]
fn golden_pending() {
    let (_, pending, ..) = records();
    let message = workload_view(&pending, Revision::new(13), None);
    assert_eq!(
        status(&message),
        &v1::WorkloadStatus {
            phase: v1::WorkloadPhase::Pending as i32,
            allocation_id: None,
            attempts: 3,
            pending_since_ms: Some(NOW + 500),
            started_at_ms: None,
            finished_at_ms: None,
            last_reasons: Some(v1::ReasonTrail {
                reasons: vec![
                    v1::Reason {
                        code: v1::ReasonCode::InsufficientCapacity as i32,
                        level: None,
                        domain_id: None,
                        detail: "3 of 8 free".into(),
                        count: 1,
                    },
                    v1::Reason {
                        code: v1::ReasonCode::QuotaExceeded as i32,
                        level: None,
                        domain_id: None,
                        detail: String::new(),
                        count: 1,
                    },
                ]
            }),
            rejected_reason: None,
        }
    );
}

#[test]
fn golden_running() {
    let (_, _, running, _) = records();
    let message = workload_view(&running, Revision::new(14), None);
    assert_eq!(
        status(&message),
        &v1::WorkloadStatus {
            phase: v1::WorkloadPhase::Running as i32,
            allocation_id: Some("w1-c7".into()),
            attempts: 3,
            pending_since_ms: None,
            started_at_ms: Some(NOW + 9_000),
            finished_at_ms: None,
            // What stopped earlier attempts is past.
            last_reasons: Some(v1::ReasonTrail { reasons: vec![] }),
            rejected_reason: None,
        }
    );
}

#[test]
fn golden_finished_withdrawn_and_rejected() {
    let (.., ended) = records();
    let blank = |phase: v1::WorkloadPhase| v1::WorkloadStatus {
        phase: phase as i32,
        allocation_id: None,
        attempts: 0,
        pending_since_ms: None,
        started_at_ms: None,
        finished_at_ms: None,
        last_reasons: Some(v1::ReasonTrail { reasons: vec![] }),
        rejected_reason: None,
    };

    let released = decision(DecisionKind::Released, Vec::new());
    let message = workload_view(&ended, Revision::new(15), Some(&released));
    assert_eq!(status(&message), &blank(v1::WorkloadPhase::Finished));
    let message = workload_view(&ended, Revision::new(15), None);
    assert_eq!(status(&message), &blank(v1::WorkloadPhase::Finished));

    let withdrawn = decision(DecisionKind::Withdrawn, Vec::new());
    let message = workload_view(&ended, Revision::new(16), Some(&withdrawn));
    assert_eq!(status(&message), &blank(v1::WorkloadPhase::Withdrawn));

    let why = Reason::new(ReasonCode::ConstraintUnsatisfiable).with_detail("no such model");
    let rejected = decision(
        DecisionKind::Rejected,
        vec![why.clone(), Reason::new(ReasonCode::QuotaExceeded)],
    );
    let message = workload_view(&ended, Revision::new(17), Some(&rejected));
    assert_eq!(
        status(&message),
        &v1::WorkloadStatus {
            rejected_reason: Some(v1::Reason {
                code: v1::ReasonCode::ConstraintUnsatisfiable as i32,
                level: None,
                domain_id: None,
                detail: "no such model".into(),
                count: 1,
            }),
            ..blank(v1::WorkloadPhase::Rejected)
        }
    );
    // Rejected for no reason the engine kept: none shown.
    let bare = decision(DecisionKind::Rejected, Vec::new());
    let message = workload_view(&ended, Revision::new(17), Some(&bare));
    assert_eq!(status(&message), &blank(v1::WorkloadPhase::Rejected));
}

#[test]
fn every_view_survives_a_round_trip() {
    let (submitted, pending, running, ended) = records();
    let rejected = decision(
        DecisionKind::Rejected,
        vec![Reason::new(ReasonCode::ConstraintUnsatisfiable)],
    );
    let withdrawn = decision(DecisionKind::Withdrawn, Vec::new());
    let cases = [
        (&submitted, None),
        (&pending, None),
        (&running, None),
        (&ended, None),
        (&ended, Some(&rejected)),
        (&ended, Some(&withdrawn)),
    ];
    for (revision, (record, latest)) in cases.into_iter().enumerate() {
        let view = WorkloadView::of(record, Revision::new(revision as u64 + 1), latest);
        let message = v1::WorkloadView::from(&view);
        assert_eq!(WorkloadView::try_from(message.clone()), Ok(view.clone()));
        // Through the wire as well.
        use topsched_api::topsched_proto::prost::Message;
        let bytes = message.encode_to_vec();
        let decoded = v1::WorkloadView::decode(bytes.as_slice()).unwrap();
        assert_eq!(WorkloadView::try_from(decoded), Ok(view));
    }
}

#[test]
fn a_view_with_a_finish_time_round_trips_too() {
    let (.., ended) = records();
    let mut view = WorkloadView::of(&ended, Revision::new(3), None);
    view.status.finished_at = Some(at(NOW + 77));
    let message = v1::WorkloadView::from(&view);
    assert_eq!(status(&message).finished_at_ms, Some(NOW + 77));
    assert_eq!(WorkloadView::try_from(message), Ok(view));
}

#[test]
fn statuses_that_contradict_their_phase_are_refused() {
    let (_, _, running, _) = records();
    let good = v1::WorkloadView::from(&WorkloadView::of(&running, Revision::new(1), None));
    let with = |change: fn(&mut v1::WorkloadStatus)| {
        let mut message = good.clone();
        change(message.status.as_mut().unwrap());
        WorkloadView::try_from(message).map(|_| ())
    };
    type Change = fn(&mut v1::WorkloadStatus);
    let cases: [(Change, ConvertError); 8] = [
        (
            |s| s.phase = 0,
            ConvertError::Unspecified {
                path: "status.phase".into(),
            },
        ),
        (
            |s| s.phase = 9,
            ConvertError::UnknownEnum {
                path: "status.phase".into(),
                value: 9,
            },
        ),
        (
            |s| s.allocation_id = None,
            ConvertError::missing("status.allocation_id"),
        ),
        (
            |s| {
                s.phase = v1::WorkloadPhase::Pending as i32;
                s.started_at_ms = None;
            },
            ConvertError::invalid("status.allocation_id", "set while the workload is pending"),
        ),
        (
            |s| s.pending_since_ms = Some(1),
            ConvertError::invalid(
                "status.pending_since_ms",
                "set while the workload is running",
            ),
        ),
        (
            |s| {
                s.phase = v1::WorkloadPhase::Finished as i32;
                s.allocation_id = None;
            },
            ConvertError::invalid("status.started_at_ms", "set while the workload is finished"),
        ),
        (
            |s| s.finished_at_ms = Some(1),
            ConvertError::invalid("status.finished_at_ms", "set while the workload is running"),
        ),
        (
            |s| s.rejected_reason = Some(v1::Reason::from(&Reason::new(ReasonCode::QuotaExceeded))),
            ConvertError::invalid(
                "status.rejected_reason",
                "set while the workload is running",
            ),
        ),
    ];
    for (change, expected) in cases {
        assert_eq!(with(change), Err(expected));
    }
    // A bad allocation ID, a missing spec and status.
    let error = with(|s| s.allocation_id = Some("Not An ID".into())).unwrap_err();
    assert_eq!(error.path(), "status.allocation_id");
    let mut message = good.clone();
    message.spec = None;
    assert_eq!(
        WorkloadView::try_from(message),
        Err(ConvertError::missing("spec"))
    );
    let mut message = good.clone();
    message.status = None;
    assert_eq!(
        WorkloadView::try_from(message),
        Err(ConvertError::missing("status"))
    );
    // An invalid spec is refused at its own path, under `spec`.
    let mut message = good;
    message.spec.as_mut().unwrap().id = "Bad Id".into();
    assert_eq!(
        WorkloadView::try_from(message).unwrap_err().path(),
        "spec.id"
    );
}

#[test]
fn a_status_view_is_built_from_the_record_alone_but_for_the_ending() {
    let (submitted, ..) = records();
    let view = WorkloadStatusView::of(&submitted, None);
    assert_eq!(view.phase, WorkloadPhase::Pending);
    assert_eq!(view.pending_since, Some(submitted.spec.submitted_at()));
    assert!(view.last_reasons.is_empty());
}

// ---------------------------------------------------------------------
// The topology and the cluster
// ---------------------------------------------------------------------

fn topology() -> Topology {
    from_spec(&common::topology_spec()).unwrap()
}

#[test]
fn golden_topology_summary() {
    let topology = topology();
    let summary = TopologySummary::of(&topology);
    assert_eq!(summary.gpu_count, 32);
    assert_eq!(summary.node_count, 4);
    assert_eq!(summary.gpu_models, BTreeMap::from([(H100, 32)]));
    assert_eq!(summary.levels.get(&TopologyLevel::Node), Some(&4));
    assert_eq!(summary.levels.get(&TopologyLevel::Gpu), None);
    assert_eq!(summary.levels.values().sum::<u32>(), summary.domain_count);
    // Widest level first.
    let levels: Vec<TopologyLevel> = summary.levels.keys().copied().collect();
    let mut sorted = levels.clone();
    sorted.sort();
    assert_eq!(levels, sorted);
    // The same message as the proto crate's own summary of a topology.
    assert_eq!(
        v1::TopologySummary::from(&summary),
        topology_summary(&topology)
    );
}

#[test]
fn a_topology_summary_round_trips_and_refuses_disorder() {
    let summary = TopologySummary::of(&topology());
    let message = v1::TopologySummary::from(&summary);
    assert_eq!(TopologySummary::try_from(message.clone()), Ok(summary));

    let mut swapped = message.clone();
    swapped.levels.swap(0, 1);
    assert_eq!(
        TopologySummary::try_from(swapped),
        Err(ConvertError::Unsorted {
            path: "levels[1]".into()
        })
    );
    let mut twice = message.clone();
    twice.levels.insert(1, twice.levels[0]);
    assert!(matches!(
        TopologySummary::try_from(twice),
        Err(ConvertError::Duplicate { path, .. }) if path == "levels[1]"
    ));
    let mut unspecified = message;
    unspecified.levels[0].level = 0;
    assert_eq!(
        TopologySummary::try_from(unspecified),
        Err(ConvertError::Unspecified {
            path: "levels[0].level".into()
        })
    );
}

#[test]
fn model_counts_are_sorted_and_unique_on_the_wire() {
    let counts = BTreeMap::from([(H100, 5), (GpuModel::B200, 2)]);
    let message = model_counts(&counts);
    assert_eq!(message.len(), 2);
    assert_eq!(model_counts_from(message.clone(), "free_gpus"), Ok(counts));
    let mut reversed = message.clone();
    reversed.reverse();
    assert_eq!(
        model_counts_from(reversed, "free_gpus"),
        Err(ConvertError::Unsorted {
            path: "free_gpus[1]".into()
        })
    );
    let twice = vec![message[0].clone(), message[0].clone()];
    assert!(matches!(
        model_counts_from(twice, "free_gpus"),
        Err(ConvertError::Duplicate { path, .. }) if path == "free_gpus[1]"
    ));
    let missing = vec![v1::GpuModelCount {
        model: None,
        count: 1,
    }];
    assert_eq!(
        model_counts_from(missing, "free_gpus"),
        Err(ConvertError::missing("free_gpus[0].model"))
    );
}

fn engine_status(leader: bool, epoch: Option<u64>, last: Option<u64>) -> EngineStatus {
    EngineStatus {
        leader,
        epoch,
        mirror_revision: Revision::new(321),
        last_cycle: last.map(|ms| CycleSummary {
            number: 4,
            at: at(ms),
            reason: TriggerReason::Timer,
            units: 2,
            units_committed: 2,
            conflict: false,
            duration_ms: 3,
            schedule_us: 1_000,
            commit_us: 2_000,
        }),
        pending: 6,
        running: 2,
        free_gpus: 24,
    }
}

#[test]
fn golden_cluster_status() {
    let summary = TopologySummary::of(&topology());
    let free = BTreeMap::from([(H100, 24)]);
    let message =
        cluster_status_response(&engine_status(true, Some(3), Some(NOW)), &summary, &free);
    assert_eq!(
        message,
        v1::GetClusterStatusResponse {
            leader: true,
            epoch: 3,
            mirror_revision: 321,
            last_cycle_ms: Some(NOW),
            pending: 6,
            running: 2,
            free_gpus: vec![v1::GpuModelCount {
                model: Some((&H100).into()),
                count: 24,
            }],
            topology: Some(v1::TopologySummary::from(&summary)),
        }
    );

    // A follower that has not run a cycle: no epoch, no cycle time.
    let message = cluster_status_response(&engine_status(false, None, None), &summary, &free);
    assert!(!message.leader);
    assert_eq!(message.epoch, 0);
    assert_eq!(message.last_cycle_ms, None);
}

#[test]
fn a_cluster_status_round_trips() {
    let summary = TopologySummary::of(&topology());
    for (leader, epoch, last) in [(true, Some(9), Some(5)), (false, None, None)] {
        let status = ClusterStatus::of(
            &engine_status(leader, epoch, last),
            summary.clone(),
            BTreeMap::from([(H100, 7)]),
        );
        let message = v1::GetClusterStatusResponse::from(&status);
        assert_eq!(ClusterStatus::try_from(message), Ok(status));
    }
    let mut message = v1::GetClusterStatusResponse::from(&ClusterStatus::of(
        &engine_status(true, Some(1), None),
        summary,
        BTreeMap::new(),
    ));
    message.topology = None;
    assert_eq!(
        ClusterStatus::try_from(message),
        Err(ConvertError::missing("topology"))
    );
}

#[test]
fn a_domain_id_survives_in_the_reason_of_a_rejection() {
    let (.., ended) = records();
    let why = Reason::new(ReasonCode::HealthExcluded).in_domain(DomainId::new(5));
    let rejected = decision(DecisionKind::Rejected, vec![why.clone()]);
    let view = WorkloadView::of(&ended, Revision::new(2), Some(&rejected));
    assert_eq!(view.status.rejected_reason, Some(why));
    let back = WorkloadView::try_from(v1::WorkloadView::from(&view)).unwrap();
    assert_eq!(back, view);
}
