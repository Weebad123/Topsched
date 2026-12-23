//! The stepped runtime: what a step does and in which order, what the
//! agent does to what is placed, and what the views and the log show.

use topsched_runtime::core::model::allocation::RankAssignment;
use topsched_runtime::core::model::health::{Placeability, RiskScore};
use topsched_runtime::embedded::agent::SignalKind;
use topsched_runtime::embedded::{
    AgentBehaviour, DelayRange, EmbeddedError, Event, EventLog, Sender, SteppedRuntime,
};
use topsched_runtime::engine::triggers::TriggerReason;
use topsched_runtime::prelude::*;
use topsched_runtime::testing::{
    BootstrapBundle, ClusterPreset, TenancyPreset, WorkloadFactory, WorkloadMix,
};

fn bundle() -> BootstrapBundle {
    BootstrapBundle::standard(ClusterPreset::HgxSu)
}

fn runtime(agent: Option<AgentBehaviour>) -> (SteppedRuntime, WorkloadFactory) {
    let bundle = bundle();
    let factory = WorkloadFactory::new(&bundle, 1);
    let runtime = SteppedRuntime::new(bundle, EngineConfig::default(), agent).unwrap();
    (runtime, factory)
}

fn ms(ms: u64) -> DurationMs {
    DurationMs::from_millis(ms)
}

/// Whether `id` has ended, as the runtime's views have it.
fn ended(runtime: &SteppedRuntime, id: &WorkloadId) -> bool {
    runtime.workload(id).is_some_and(|record| !record.is_live())
}

/// The kinds of the agent's signals in the log, in order.
fn agent_signals(log: &EventLog) -> Vec<&'static str> {
    log.signals()
        .filter(|(from, _)| *from == Sender::Agent)
        .map(|(_, signal)| signal.kind())
        .collect()
}

#[test]
fn a_workload_is_placed_started_run_and_released() {
    let (mut runtime, mut factory) = runtime(Some(AgentBehaviour::instant()));
    assert_eq!(runtime.now(), SteppedRuntime::START);
    let gang = factory.training(16, 8, 1, Some(ms(5_000))).unwrap();
    let id = gang.id().clone();
    runtime.submit(gang).unwrap();
    // Handed in, and in the views one step later.
    assert!(runtime.workload(&id).is_none());

    let placed = runtime
        .run_until(|runtime| runtime.allocation_of(&id).is_some(), 10, 1_000)
        .unwrap();
    assert!(placed.is_some(), "placed within ten steps");
    assert!(runtime.decided(&id, DecisionKind::Placed) || runtime.explain(&id).is_some());
    let allocation = runtime.allocation_of(&id).unwrap();
    assert_eq!(allocation.ranks().len(), 16);
    assert!(matches!(
        runtime.workload(&id).unwrap().status,
        WorkloadStatus::Running { .. }
    ));

    let done = runtime
        .run_until(
            |runtime| ended(runtime, &id) && runtime.live_allocations().count() == 0,
            60,
            1_000,
        )
        .unwrap();
    assert!(done.is_some(), "run and released within a minute");
    assert_eq!(runtime.check(), Vec::<String>::new());

    // Released, and kept for the record.
    let kept: Vec<AllocationState> = runtime
        .allocations()
        .values()
        .map(Allocation::state)
        .collect();
    assert_eq!(kept, [AllocationState::Released]);

    // The agent walked it through its life, in order, once each.
    assert_eq!(
        agent_signals(runtime.log()),
        [
            "fabric-ready",
            "bound",
            "started",
            "job-finished",
            "release-confirmed"
        ]
    );
    let stats = runtime.agent().unwrap().stats();
    assert_eq!(stats.total(), 5);
    assert_eq!(stats.of(SignalKind::FabricFailed), 0);
    // It ran for the five seconds it expected to, and not less.
    let at = |kind: &str| {
        runtime
            .log()
            .entries()
            .iter()
            .find(|entry| matches!(&entry.event, Event::Signal { signal, .. } if signal.kind() == kind))
            .unwrap()
            .at
    };
    let ran = at("job-finished").saturating_sub(at("started"));
    assert!((5_000..=7_000).contains(&ran.as_millis()), "{ran:?}");
}

#[test]
fn a_step_is_the_agent_then_the_engine_then_what_it_did() {
    let (mut runtime, mut factory) = runtime(Some(AgentBehaviour::instant()));
    for _ in 0..6 {
        runtime
            .submit(factory.training(8, 8, 1, Some(ms(2_000))).unwrap())
            .unwrap();
    }
    runtime.run_for(30_000, 500).unwrap();
    let log = runtime.log();
    assert!(log.counts()["notice"] >= 6, "{:?}", log.counts());

    // Within every step: the agent's signals, then the units and the
    // decisions of the cycle, then the notices.
    let rank = |event: &Event| match event {
        Event::Submission { .. } => 0,
        Event::Signal {
            from: Sender::Agent,
            ..
        } => 1,
        Event::Unit { .. } => 2,
        Event::Decision(_) | Event::Lost { .. } | Event::Note { .. } => 3,
        Event::Notice { .. } => 4,
        Event::Signal {
            from: Sender::Caller,
            ..
        } => 0,
    };
    for pair in log.entries().windows(2) {
        assert!(pair[0].step <= pair[1].step, "steps go on");
        assert!(pair[0].at <= pair[1].at, "time goes on");
        if pair[0].step == pair[1].step && pair[0].step > 0 {
            assert!(rank(&pair[0].event) <= rank(&pair[1].event), "{pair:?}");
        }
    }
    // One time a step: the clock does not move in one.
    let mut times = std::collections::BTreeMap::new();
    for entry in log.entries().iter().filter(|entry| entry.step > 0) {
        assert_eq!(*times.entry(entry.step).or_insert(entry.at), entry.at);
    }

    // A notice of one step is answered by the agent in a later one,
    // never the same: the agent ticks before the engine steps.
    let mut asked = std::collections::BTreeMap::new();
    for entry in log.entries() {
        match &entry.event {
            Event::Notice {
                notice: Notice::ReleaseRequested { allocation },
                ..
            } => {
                asked.insert(allocation.clone(), entry.step);
            }
            Event::Signal {
                signal: Signal::ReleaseConfirmed { allocation },
                ..
            } => {
                let step = asked
                    .get(allocation)
                    .expect("asked for before it is confirmed");
                assert_eq!(entry.step, step + 1, "confirmed in the very next step");
            }
            _ => {}
        }
    }
    assert_eq!(asked.len(), 6);
}

#[test]
fn without_an_agent_nothing_starts_until_the_signals_are_sent_by_hand() {
    let (mut runtime, mut factory) = runtime(None);
    assert!(runtime.agent().is_none());
    let gang = factory.training(8, 8, 1, None).unwrap();
    let id = gang.id().clone();
    runtime.submit(gang).unwrap();
    runtime.run_for(20_000, 1_000).unwrap();
    let allocation = runtime.allocation_of(&id).expect("placed").clone();
    assert_eq!(allocation.state(), AllocationState::Committed);

    let state = |runtime: &SteppedRuntime| runtime.allocation_of(&id).map(Allocation::state);
    let a = allocation.id().clone();
    for (signal, after) in [
        (
            Signal::FabricReady {
                allocation: a.clone(),
            },
            AllocationState::FabricReady,
        ),
        (
            Signal::Bound {
                allocation: a.clone(),
            },
            AllocationState::Bound,
        ),
        (
            Signal::Started {
                allocation: a.clone(),
            },
            AllocationState::Running,
        ),
        (
            Signal::JobFinished {
                workload: id.clone(),
            },
            AllocationState::Releasing,
        ),
    ] {
        runtime.push_signal(signal).unwrap();
        runtime.run_for(2_000, 1_000).unwrap();
        assert_eq!(state(&runtime), Some(after));
    }
    runtime
        .push_signal(Signal::ReleaseConfirmed { allocation: a })
        .unwrap();
    runtime.run_for(2_000, 1_000).unwrap();
    assert_eq!(state(&runtime), None);
    assert_eq!(
        runtime
            .allocations()
            .get(allocation.id())
            .map(Allocation::state),
        Some(AllocationState::Released)
    );
    assert!(ended(&runtime, &id));
    assert_eq!(runtime.check(), Vec::<String>::new());
    // Every signal in the log is the caller's.
    assert_eq!(runtime.log().signals().count(), 5);
    assert!(runtime
        .log()
        .signals()
        .all(|(from, _)| from == Sender::Caller));
}

#[test]
fn a_fabric_that_always_fails_rolls_every_allocation_back() {
    let behaviour = AgentBehaviour {
        fabric_failure_bp: 10_000,
        ..AgentBehaviour::instant()
    };
    let (mut runtime, mut factory) = runtime(Some(behaviour));
    let gang = factory.training(8, 8, 1, Some(ms(1_000))).unwrap();
    let id = gang.id().clone();
    runtime.submit(gang).unwrap();
    runtime.run_for(20_000, 1_000).unwrap();

    let stats = runtime.agent().unwrap().stats();
    assert!(stats.of(SignalKind::FabricFailed) >= 1);
    assert_eq!(stats.of(SignalKind::FabricReady), 0);
    assert_eq!(stats.of(SignalKind::Started), 0);
    assert!(runtime
        .log()
        .decisions()
        .any(|record| record.kind == DecisionKind::RolledBack
            && record.workload.as_ref() == Some(&id)));
    // It never ran, so it never finished.
    assert!(!agent_signals(runtime.log()).contains(&"job-finished"));
    assert_eq!(runtime.check(), Vec::<String>::new());
}

#[test]
fn what_is_refused_is_an_error_and_is_not_in_the_log() {
    let (mut runtime, mut factory) = runtime(None);
    let gang = factory.training(8, 8, 1, None).unwrap();
    let id = gang.id().clone();
    runtime.submit(gang.clone()).unwrap();
    let twice = runtime.submit(gang).unwrap_err();
    assert!(
        matches!(&twice, EmbeddedError::Engine(EngineError::Refused(why)) if why.contains("already exists")),
        "{twice}"
    );
    let unknown = runtime.withdraw(&"nobody".parse().unwrap()).unwrap_err();
    assert!(matches!(
        unknown,
        EmbeddedError::Engine(EngineError::Refused(_))
    ));
    assert_eq!(runtime.log().len(), 1);

    // A workload that waits is withdrawn by the next cycle.
    runtime.withdraw(&id).unwrap();
    runtime.run_for(3_000, 1_000).unwrap();
    assert!(ended(&runtime, &id));
    assert!(runtime.decided(&id, DecisionKind::Withdrawn));
    assert!(runtime.withdraw(&id).is_err(), "it has ended");
    assert_eq!(runtime.log().counts()["submission"], 1);
    assert_eq!(runtime.log().signals().count(), 1);
}

#[test]
fn run_until_and_run_for_step_and_move_the_clock_in_turns() {
    let (mut runtime, _) = runtime(None);
    // Held from the start: no step.
    assert_eq!(runtime.run_until(|_| true, 10, 1_000).unwrap(), Some(0));
    assert_eq!((runtime.steps(), runtime.now()), (0, SteppedRuntime::START));
    // Never: every step taken, and the clock moved after each.
    assert_eq!(runtime.run_until(|_| false, 7, 250).unwrap(), None);
    assert_eq!(runtime.steps(), 7);
    assert_eq!(runtime.now(), Timestamp::from_millis(1_000_000 + 7 * 250));
    // After a number of steps.
    let after = runtime
        .run_until(|runtime| runtime.steps() >= 10, 100, 1)
        .unwrap();
    assert_eq!(after, Some(3));
    // Holding only after the last step counts.
    assert_eq!(
        runtime
            .run_until(|runtime| runtime.steps() >= 12, 2, 1)
            .unwrap(),
        Some(2)
    );

    // For a time: a step every 400 ms of 1 000 is three steps, the
    // last of them 200 ms before the end.
    let before = runtime.now();
    let summary = runtime.run_for(1_000, 400).unwrap();
    assert_eq!(summary.steps, 3);
    assert_eq!(runtime.now().saturating_sub(before), ms(1_000));
    assert_eq!(runtime.run_for(0, 400).unwrap().steps, 0);
    assert_eq!(runtime.run_for(3, 0).unwrap().steps, 3);
    assert_eq!(runtime.advance(5), runtime.now());
}

#[test]
fn the_views_are_the_engines_mirror_and_agree_with_the_store() {
    let (mut runtime, mut factory) = runtime(Some(AgentBehaviour::default()));
    for _ in 0..40 {
        runtime
            .submit(factory.random(WorkloadMix::default()))
            .unwrap();
    }
    for _ in 0..40 {
        runtime.run_for(1_000, 250).unwrap();
        assert_eq!(runtime.check(), Vec::<String>::new());
        let view = runtime.mirror_view();
        assert_eq!(view.revision(), runtime.engine().mirror().revision);
        assert_eq!(
            view.snapshot.allocations().len(),
            runtime.allocations().len()
        );
        // No GPU is in two allocations that hold GPUs.
        let mut gpus = std::collections::BTreeSet::new();
        for allocation in runtime.live_allocations() {
            for gpu in allocation.gpus() {
                assert!(gpus.insert(gpu), "GPU {gpu} is allocated twice");
            }
        }
        assert!(gpus.len() <= 256);
    }
    assert!(runtime.store().current_revision() >= runtime.engine().mirror().revision);
    assert!(runtime.steps() == 160 && runtime.log().len() > 200);
}

#[test]
fn a_random_load_runs_dry() {
    // Training gangs only, that run a few seconds each: all of them
    // end, and the cluster is empty again.
    let behaviour = AgentBehaviour {
        fabric_delay_ms: DelayRange::new(10, 300),
        ..AgentBehaviour::default().with_seed(5)
    };
    let (mut runtime, mut factory) = runtime(Some(behaviour));
    let mix = WorkloadMix {
        training: 1,
        inference: 0,
        runtime_ms: (1_000, 8_000),
        ..WorkloadMix::default()
    };
    let ids: Vec<WorkloadId> = (0..60)
        .map(|_| {
            let workload = factory.random(mix.clone());
            let id = workload.id().clone();
            runtime.submit(workload).unwrap();
            id
        })
        .collect();
    let dry = runtime
        .run_until(
            |runtime| {
                ids.iter().all(|id| ended(runtime, id)) && runtime.live_allocations().count() == 0
            },
            2_000,
            500,
        )
        .unwrap();
    assert!(dry.is_some(), "{:?}", runtime.log().counts());
    assert_eq!(runtime.check(), Vec::<String>::new());
    let agent = runtime.agent().unwrap();
    assert_eq!(agent.pending(), 0);
    // Every one finished, once.
    assert_eq!(agent.stats().of(SignalKind::JobFinished), 60);
    println!(
        "stepped: 60 gangs ran dry in {} steps; {:?}; agent sent {}",
        runtime.steps(),
        runtime.log().counts(),
        agent.stats().total()
    );
}

#[test]
fn the_log_reads_back_as_it_was_written() {
    let (mut runtime, mut factory) = runtime(Some(AgentBehaviour::default()));
    for _ in 0..30 {
        runtime
            .submit(factory.random(WorkloadMix::default()))
            .unwrap();
    }
    runtime.run_for(30_000, 500).unwrap();
    let log = runtime.log();
    let text = log.to_json_lines();
    // One entry a line, each a JSON object with the three fields.
    assert_eq!(text.lines().count(), log.len());
    assert!(text.ends_with('\n'));
    for line in text.lines() {
        let value: serde_json::Value = serde_json::from_str(line).unwrap();
        let object = value.as_object().unwrap();
        assert_eq!(
            object.keys().map(String::as_str).collect::<Vec<_>>(),
            ["at", "event", "step"]
        );
    }
    let back = EventLog::from_json_lines(&text).unwrap();
    assert_eq!(&back, log);
    assert_eq!(back.to_json_lines(), text);
    let mut written = Vec::new();
    log.write_json_lines(&mut written).unwrap();
    assert_eq!(written, text.as_bytes());
    // Every kind of event is there.
    let counts = log.counts();
    for kind in ["submission", "signal", "unit", "notice", "decision"] {
        assert!(
            counts.get(kind).copied().unwrap_or(0) > 0,
            "{kind}: {counts:?}"
        );
    }
    assert!(!counts.contains_key("lost"));
    assert_eq!(counts["submission"], 30);
    assert!(EventLog::from_json_lines("{\"step\":1}\n").is_err());
    assert!(EventLog::from_json_lines("\n\n").unwrap().is_empty());
}

#[test]
fn every_small_preset_runs_a_workload_of_its_own_gpus() {
    for cluster in [
        ClusterPreset::Tiny,
        ClusterPreset::HgxSu,
        ClusterPreset::Nvl72Su,
        ClusterPreset::Nvl72Two,
    ] {
        let bundle =
            BootstrapBundle::new(cluster, TenancyPreset::Standard, PolicyConfig::default());
        let mut factory = WorkloadFactory::new(&bundle, 2);
        let mut runtime = SteppedRuntime::new(
            bundle,
            EngineConfig::default(),
            Some(AgentBehaviour::instant()),
        )
        .unwrap();
        let per_node = cluster.gpus_per_node();
        let gang = factory
            .training(per_node * 2, per_node, 1, Some(ms(2_000)))
            .unwrap();
        let id = gang.id().clone();
        runtime.submit(gang).unwrap();
        let done = runtime
            .run_until(|runtime| ended(runtime, &id), 60, 1_000)
            .unwrap();
        assert!(done.is_some(), "{cluster:?}: {:?}", runtime.explain(&id));
        assert_eq!(runtime.check(), Vec::<String>::new(), "{cluster:?}");
    }
}

#[test]
fn a_runtime_on_a_shared_clock_reads_and_moves_that_clock() {
    let bundle = bundle();
    let mut factory = WorkloadFactory::new(&bundle, 3);
    let clock = std::sync::Arc::new(ManualClock::new(Timestamp::from_millis(5_000_000)));
    let mut runtime = SteppedRuntime::with_clock(
        bundle,
        EngineConfig::default(),
        Some(AgentBehaviour::instant()),
        clock.clone(),
    )
    .unwrap();
    assert!(std::sync::Arc::ptr_eq(runtime.clock(), &clock));
    assert_eq!(runtime.now(), Timestamp::from_millis(5_000_000));

    // Moved from outside: the runtime sees it, and stamps what it does
    // with it.
    clock.advance(ms(1_500));
    assert_eq!(runtime.now(), Timestamp::from_millis(5_001_500));
    let gang = factory.training(8, 8, 1, None).unwrap();
    let id = gang.id().clone();
    runtime.submit(gang).unwrap();
    let submitted = runtime.log().entries().last().unwrap().at;
    assert_eq!(submitted, Timestamp::from_millis(5_001_500));

    // Moved by the runtime: the caller sees it.
    runtime.advance(500);
    assert_eq!(clock.now(), Timestamp::from_millis(5_002_000));
    let placed = runtime
        .run_until(|runtime| runtime.allocation_of(&id).is_some(), 10, 1_000)
        .unwrap();
    assert!(placed.is_some());
    assert_eq!(clock.now(), runtime.now());
}

#[test]
fn the_presets_are_written_by_their_names() {
    let names = ["tiny", "hgx-su", "nvl72-su", "nvl72-two", "hgx-large"];
    for (preset, name) in ClusterPreset::ALL.into_iter().zip(names) {
        let written = serde_json::to_string(&preset).unwrap();
        assert_eq!(written, format!("\"{name}\""));
        let read: ClusterPreset = serde_json::from_str(&written).unwrap();
        assert_eq!(read, preset);
    }
    assert_eq!(
        serde_json::to_string(&TenancyPreset::Standard).unwrap(),
        "\"standard\""
    );
    assert!(serde_json::from_str::<ClusterPreset>("\"HgxSu\"").is_err());
}

#[test]
fn health_is_written_as_the_api_writes_it_and_reaches_the_engine() {
    let (mut runtime, _) = runtime(None);
    runtime.step().unwrap();
    let gpu = GpuId::new(3);
    let record = HealthRecord::new(
        ComponentRef::Gpu(gpu),
        HealthState::Quarantined,
        RiskScore::MAX,
        vec!["fell off the bus".to_owned()],
        runtime.now(),
    );
    let written = runtime.set_health(&record).unwrap();
    // In the store at once, in the engine's view after a step.
    assert_eq!(runtime.store().current_revision(), written);
    let before = runtime.mirror_view();
    assert!(before
        .mirror()
        .snapshot
        .health()
        .record(ComponentRef::Gpu(gpu))
        .is_none());
    runtime.step().unwrap();
    let view = runtime.mirror_view();
    let health = view.mirror().snapshot.health();
    assert_eq!(health.record(ComponentRef::Gpu(gpu)), Some(&record));
    assert_eq!(health.gpu(gpu).0, Placeability::Excluded);
    // A component the cluster does not have is refused.
    let nowhere = HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(999_999)),
        HealthState::Quarantined,
        RiskScore::MAX,
        Vec::new(),
        runtime.now(),
    );
    assert!(matches!(
        runtime.set_health(&nowhere),
        Err(EmbeddedError::Engine(EngineError::Refused(_)))
    ));
    assert!(runtime.check().is_empty(), "{:?}", runtime.check());
}

/// A Running allocation of `workload` on the first GPUs of `node`.
fn running_on(workload: &Workload, topology: &Topology, node: u32) -> Allocation {
    let gpus = topology.node(NodeId::new(node)).unwrap().gpus().to_vec();
    let ranks = (0_u32..)
        .zip(&gpus[..workload.total_gpus() as usize])
        .map(|(rank, gpu)| RankAssignment {
            rank,
            role: workload.role_sets()[0].name().to_owned(),
            gpu: *gpu,
            nic: topology.nics_of(*gpu).first().copied(),
        })
        .collect();
    Allocation::new(
        format!("{}-pre", workload.id()).parse().unwrap(),
        workload.id().clone(),
        Attempt::new(1),
        Epoch::new(1),
        ranks,
        Vec::new(),
        None,
        Vec::new(),
        Vec::new(),
        AllocationState::Running,
    )
    .unwrap()
}

#[test]
fn a_preloaded_workload_runs_as_if_a_cycle_had_started_it() {
    let (mut runtime, mut factory) = runtime(Some(AgentBehaviour::instant()));
    let topology = runtime.mirror_view().mirror().topology.clone();
    let gang = factory.training(8, 8, 1, Some(ms(5_000))).unwrap();
    let id = gang.id().clone();
    let allocation = running_on(&gang, &topology, 4);
    runtime.preload_running(gang.clone(), &allocation).unwrap();

    // The engine takes it for a workload that runs.
    runtime.step().unwrap();
    assert!(matches!(
        runtime.workload(&id).unwrap().status,
        WorkloadStatus::Running { .. }
    ));
    assert_eq!(runtime.allocation_of(&id), Some(&allocation));
    assert!(runtime.check().is_empty(), "{:?}", runtime.check());
    let view = runtime.mirror_view();
    let mirror = view.mirror();
    assert_eq!(mirror.claims.len(), 8);
    assert_eq!(mirror.quota.in_use(gang.queue(), &GpuModel::H100Sxm), 8);
    assert_eq!(runtime.engine().status().free_gpus, 248);

    // The scheduler places around it, and it ends like any other.
    let other = factory.training(8, 8, 1, None).unwrap();
    runtime.submit(other.clone()).unwrap();
    let ended = runtime
        .run_until(|runtime| ended(runtime, &id), 30, 1_000)
        .unwrap();
    assert!(ended.is_some(), "the preloaded workload finishes");
    let placed = runtime.allocation_of(other.id()).unwrap().clone();
    assert!(placed
        .gpus()
        .iter()
        .all(|gpu| !allocation.gpus().contains(gpu)));
    assert!(runtime.check().is_empty(), "{:?}", runtime.check());

    // What cannot be: the same again, a GPU that is held, an
    // allocation of another workload, one that does not run.
    let refused = |runtime: &mut SteppedRuntime, workload: Workload, allocation: &Allocation| {
        let before = runtime.store().current_revision();
        let outcome = runtime.preload_running(workload, allocation);
        assert!(
            matches!(outcome, Err(EmbeddedError::Engine(EngineError::Refused(_)))),
            "{outcome:?}"
        );
        assert_eq!(
            runtime.store().current_revision(),
            before,
            "nothing is written"
        );
    };
    refused(&mut runtime, other.clone(), &placed);
    let third = factory.training(4, 4, 1, None).unwrap();
    let held = placed.ranks()[0].gpu;
    let node = topology.gpu(held).unwrap().node.get();
    let clash = running_on(&third, &topology, node);
    refused(&mut runtime, third.clone(), &clash);
    let fourth = factory.training(4, 4, 1, None).unwrap();
    refused(
        &mut runtime,
        fourth.clone(),
        &running_on(&third, &topology, 9),
    );
    let mut committed = running_on(&fourth, &topology, 9);
    committed = Allocation::new(
        committed.id().clone(),
        committed.workload().clone(),
        committed.attempt(),
        committed.epoch(),
        committed.ranks().to_vec(),
        Vec::new(),
        None,
        Vec::new(),
        Vec::new(),
        AllocationState::Committed,
    )
    .unwrap();
    refused(&mut runtime, fourth, &committed);
}

#[test]
fn an_engine_started_again_takes_up_where_the_store_is() {
    let (mut runtime, mut factory) = runtime(None);
    let gang = factory.training(8, 8, 1, None).unwrap();
    let id = gang.id().clone();
    runtime.submit(gang).unwrap();
    runtime
        .run_until(|runtime| runtime.allocation_of(&id).is_some(), 5, 1_000)
        .unwrap()
        .unwrap();
    let allocation = runtime.allocation_of(&id).unwrap().id().clone();
    assert!(runtime.engine().status().leader);
    let cycles_before = runtime.engine().status().last_cycle.unwrap().number;

    // A signal the engine has not acted on yet, and then the crash.
    runtime
        .push_signal(Signal::FabricReady {
            allocation: allocation.clone(),
        })
        .unwrap();
    let steps = runtime.steps();
    let log_before = runtime.log().len();
    runtime.restart_engine().unwrap();
    assert_eq!(runtime.steps(), steps);
    assert_eq!(runtime.log().len(), log_before, "the log stays");
    assert!(
        runtime.engine().inbox().is_empty(),
        "the signal went with the engine"
    );
    assert!(!runtime.engine().status().leader);
    assert!(runtime.engine().status().last_cycle.is_none());
    // The store has what was decided: the new engine sees it at once.
    assert_eq!(
        runtime.allocation_of(&id).unwrap().state(),
        AllocationState::Committed
    );

    // The old lease is still there: no cycle until it has run out.
    let ttl = runtime.engine().config().leader.ttl.as_millis();
    runtime.step().unwrap();
    assert!(!runtime.engine().status().leader);
    let led = runtime
        .run_until(|runtime| runtime.engine().status().leader, 40, 1_000)
        .unwrap()
        .expect("the new engine leads once the lease is gone");
    assert!(
        led * 1_000 <= ttl + 2_000,
        "after {led} s, with a lease of {ttl} ms"
    );
    // It carries on with the stored cycle counter, and with the work.
    runtime.step().unwrap();
    assert!(runtime.engine().status().last_cycle.unwrap().number > cycles_before);
    assert_eq!(
        runtime.allocation_of(&id).unwrap().state(),
        AllocationState::Committed
    );
    runtime
        .push_signal(Signal::FabricReady { allocation })
        .unwrap();
    runtime.advance(1_000);
    runtime.step().unwrap();
    runtime.step().unwrap();
    assert_eq!(
        runtime.allocation_of(&id).unwrap().state(),
        AllocationState::FabricReady
    );
    assert!(runtime.check().is_empty(), "{:?}", runtime.check());
}

#[test]
fn notices_are_kept_for_a_caller_that_is_its_own_agent() {
    let (mut runtime, mut factory) = runtime(None);
    assert!(runtime.take_notices().is_empty());
    let gang = factory.training(8, 8, 1, None).unwrap();
    let id = gang.id().clone();
    runtime.submit(gang).unwrap();
    runtime
        .run_until(|runtime| runtime.allocation_of(&id).is_some(), 5, 1_000)
        .unwrap()
        .unwrap();
    let allocation = runtime.allocation_of(&id).unwrap().id().clone();
    for signal in [
        Signal::FabricReady {
            allocation: allocation.clone(),
        },
        Signal::Bound {
            allocation: allocation.clone(),
        },
        Signal::Started {
            allocation: allocation.clone(),
        },
    ] {
        runtime.push_signal(signal).unwrap();
        runtime.advance(1_000);
        runtime.step().unwrap();
    }
    runtime.withdraw(&id).unwrap();
    runtime.advance(1_000);
    runtime.step().unwrap();
    // The release that was asked for, once: taken is taken.
    let notices = runtime.take_notices();
    assert!(
        notices.contains(&Notice::ReleaseRequested { allocation }),
        "{notices:?}"
    );
    assert_eq!(notices.len(), runtime.log().notices().count());
    assert!(runtime.take_notices().is_empty());
}

#[test]
fn a_runtime_stepped_lazily_passes_over_the_cycles_with_nothing_to_decide() {
    let (mut runtime, mut factory) = runtime(None);
    // The first step takes the lead and runs the first cycle.
    assert!(runtime.step_lazily().unwrap().ran_cycle);
    // When a step next has something to do is the engine's to say, as
    // of the time on the clock.
    assert_eq!(
        runtime.next_wakeup(),
        runtime.engine().next_wakeup(runtime.now())
    );
    assert!(runtime.next_wakeup() > runtime.now());

    // Ten seconds of nothing, a step every 200 ms: each is counted,
    // none runs a cycle, and nothing is written or taken down.
    let steps = runtime.steps();
    let revision = runtime.store().current_revision();
    let logged = runtime.log().len();
    for _ in 0..50 {
        runtime.advance(200);
        let report = runtime.step_lazily().unwrap();
        assert!(report.leader && !report.ran_cycle);
    }
    assert_eq!(runtime.steps(), steps + 50);
    assert_eq!(runtime.store().current_revision(), revision);
    assert_eq!(runtime.log().len(), logged);
    // A cycle a second was due, and passed over.
    assert_eq!(runtime.engine().cycles_passed_over(), 10);
    assert!(!runtime.engine().has_time_dependent_work(runtime.now()));

    // A plain step runs the cycle that is due, whatever it finds.
    runtime.advance(1_000);
    let report = runtime.step().unwrap();
    assert!(report.ran_cycle);
    assert_eq!(report.reason, Some(TriggerReason::Timer));
    assert_eq!(runtime.engine().cycles_passed_over(), 10);

    // Something to decide is decided, lazily or not: a workload is
    // handed in, and the next lazy step places it.
    let gang = factory.training(8, 8, 1, Some(ms(60_000))).unwrap();
    let id = gang.id().clone();
    runtime.submit(gang).unwrap();
    runtime.advance(200);
    let report = runtime.step_lazily().unwrap();
    assert!(report.ran_cycle);
    assert_eq!(report.reason, Some(TriggerReason::Change));
    assert_eq!(report.units_committed, 1);
    runtime.advance(200);
    runtime.step_lazily().unwrap();
    assert!(runtime.allocation_of(&id).is_some());
    assert!(runtime.decided(&id, DecisionKind::Placed));
    assert_eq!(runtime.engine().cycles_passed_over(), 10);
}
