//! The feed of a simulation: its frames are those of the simulation
//! at their times, its controls do what they say, and a poll never
//! does more than its budget allows.

#[path = "support/sim.rs"]
mod sim;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use topsched_testkit::{Rng, Seed};
use topsched_viz::model::{
    ControlCmd, Frame, FrameInput, FrameSource, JobSlots, Layout, PollBudget, SimCollector,
    SimFeed, SourceControls, SourceUpdate, Speed, StepKind,
};
use topsched_viz::topsched_core::cycle::DecisionKind;
use topsched_viz::topsched_core::model::allocation::AllocationState;
use topsched_viz::topsched_simulator::runner::{Reached, Runner, StepLimit, StopReason};
use topsched_viz::VizError;

/// A budget no poll of these runs comes near.
const AMPLE: PollBudget = PollBudget::events(1_000_000);

/// The decision to show for every workload, worked out here from the
/// event log of a world: the latest about it, but for those that only
/// moved its allocation on and say nothing of where it is. What the
/// feed's collector is to have collected, for the workloads it still
/// knows.
fn shown_decisions(runner: &Runner) -> BTreeMap<String, String> {
    let mut shown: BTreeMap<String, (bool, String)> = BTreeMap::new();
    for record in runner.world().event_log.decisions() {
        let Some(workload) = &record.workload else {
            continue;
        };
        let says_where = record.scope.is_some() || record.score.is_some();
        let moves_on = matches!(
            record.kind,
            DecisionKind::LifecycleAdvanced | DecisionKind::SpareSwapped
        );
        let kept = shown
            .get(workload.as_str())
            .is_some_and(|(where_, _)| *where_);
        if moves_on && !says_where && kept {
            continue;
        }
        shown.insert(workload.to_string(), (says_where, format!("{record:?}")));
    }
    shown
        .into_iter()
        .map(|(workload, (_, record))| (workload, record))
        .collect()
}

/// The measurement the crate is held to: frames built through the
/// feed at 100 random times equal frames built directly from a
/// separately run `Runner` stopped at those times, in 100 % of them —
/// compared as canonical JSON, of the frame and of the scheduler's
/// records behind it.
#[test]
fn frames_through_the_feed_equal_frames_built_directly_at_a_hundred_random_times() {
    const TIMES: usize = 100;
    let scenario = sim::scenario(41, 20);
    let mut rng = Rng::new(Seed(0x5eed));

    // Through the feed: polled with budgets of every size, and paused,
    // stepped and resumed on the way, as a person would.
    let mut feed = SimFeed::new(scenario.clone()).unwrap();
    let layout = Layout::new(feed.topology());
    let mut by_time: BTreeMap<u64, FrameInput> = BTreeMap::new();
    let (mut polls, mut steps) = (0_u64, 0_u64);
    let ended = loop {
        polls += 1;
        if rng.chance(1, 40) {
            // A step or two by hand, whose frames are of the middle of
            // a moment and are not compared; then on.
            feed.control(ControlCmd::Pause).unwrap();
            for _ in 0..=rng.below(2) {
                let kind = if rng.chance(1, 2) {
                    StepKind::Event
                } else {
                    StepKind::Cycle
                };
                if feed.control(ControlCmd::Step(kind)).is_err() {
                    break;
                }
                steps += 1;
                let _ = feed.poll(AMPLE);
            }
            feed.control(ControlCmd::Resume).unwrap();
            continue;
        }
        let budget = PollBudget::events(1 + rng.below(60));
        match feed.poll(budget) {
            SourceUpdate::NewInput(input) => {
                assert!(
                    by_time.insert(input.time_ms, input).is_none(),
                    "a time twice"
                );
            }
            SourceUpdate::NoChange => {}
            SourceUpdate::Ended(why) => break why,
        }
        assert!(feed.last_poll_events() <= budget.max_events);
    };
    assert_eq!(ended, None, "the run came to its horizon");
    assert!(
        steps > 10 && polls > 1_000,
        "{steps} steps in {polls} polls"
    );
    // A frame for every second of the twenty minutes but those a step
    // went past, and the last at the end.
    let whole_seconds = by_time.keys().filter(|time| *time % 1_000 == 0).count();
    assert!(
        (1_000..=1_200).contains(&whole_seconds),
        "{whole_seconds} frames"
    );
    assert_eq!(by_time.keys().next_back(), Some(&(20 * 60_000)));

    // A hundred of those times, at random; among them the last.
    let mut times: Vec<u64> = by_time
        .keys()
        .copied()
        .filter(|time| time % 1_000 == 0 && *time != 20 * 60_000)
        .collect();
    rng.shuffle(&mut times);
    times.truncate(TIMES - 1);
    times.push(20 * 60_000);
    times.sort_unstable();
    times.dedup();
    assert_eq!(times.len(), TIMES);

    // Directly: a runner of its own, watched by a collector of its
    // own, stopped at each of the times in turn.
    let collector = SimCollector::new();
    let mut runner = Runner::new(scenario)
        .unwrap()
        .observer(Box::new(collector.clone()));
    let direct_layout = Layout::new(runner.world().topology().clone());
    let (mut equal, mut allocations, mut decisions, mut placed_with_score) = (0, 0, 0, 0);
    for time in &times {
        let status = runner.step_until(StepLimit::time(*time)).unwrap();
        assert!(matches!(
            status.reached,
            Reached::Time | Reached::Stopped(StopReason::Horizon)
        ));
        let direct = SimFeed::input_of(runner.world(), &collector, *time);
        let through = &by_time[time];
        assert_eq!(through.time_ms, *time);

        // What the collector has is what the world's own log has.
        let logged = shown_decisions(&runner);
        for (workload, record) in direct.decisions.iter() {
            assert_eq!(logged.get(workload.as_str()), Some(&format!("{record:?}")));
        }
        allocations += direct.allocations.len();
        decisions += direct.decisions.len();
        // A workload that runs has the decision that placed it, with
        // its score, though the scheduler has said more of it since.
        let frame = Frame::build(&direct_layout, &direct, &mut JobSlots::new());
        for allocation in direct.allocations.values() {
            if allocation.state() != AllocationState::Running {
                continue;
            }
            if let Some(record) = direct.decisions.get(allocation.workload()) {
                let detail = frame.workload_detail(allocation.workload()).unwrap();
                assert_eq!(detail.score, record.score);
                placed_with_score += usize::from(detail.score.is_some() && detail.scope.is_some());
            }
        }

        let (a, b) = (
            sim::fingerprint(&layout, through),
            sim::fingerprint(&direct_layout, &direct),
        );
        assert_eq!(a, b, "at {time} ms");
        equal += 1;
    }
    println!(
        "{equal} of {} frames through the feed equal the frames built directly \
         ({allocations} allocations and {decisions} decisions among them; {polls} polls, {steps} steps)",
        times.len()
    );
    assert_eq!(equal, TIMES, "100 % of the times");
    // There was something to get wrong.
    assert!(allocations > 1_000 && decisions > 500);
    assert!(
        placed_with_score > 300,
        "{placed_with_score} running workloads with their score"
    );
}

/// A clock on the wall that moves when it is told to.
#[derive(Clone, Default)]
struct Wall(Arc<AtomicU64>);

impl Wall {
    fn advance(&self, ms: u64) {
        self.0.fetch_add(ms, Ordering::Relaxed);
    }

    fn clock(&self) -> impl FnMut() -> Duration + Send + 'static {
        let at = self.0.clone();
        move || Duration::from_millis(at.load(Ordering::Relaxed))
    }
}

#[test]
fn pause_step_and_speed_do_what_they_say() {
    let wall = Wall::default();
    let mut feed = SimFeed::new(sim::scenario(7, 10))
        .unwrap()
        .paused(true)
        .wall_clock(wall.clock());
    // The same run, stepped by hand beside it: what a step is held to.
    let mut beside = Runner::new(sim::scenario(7, 10)).unwrap();
    assert_eq!(
        feed.controls(),
        SourceControls {
            pause: true,
            step: true,
            speed: true,
            seek: false,
            stop: true
        }
    );
    assert!(feed.describe().contains("paused"), "{}", feed.describe());

    // Paused: nothing happens, however long it is polled.
    for _ in 0..5 {
        wall.advance(1_000);
        assert!(matches!(feed.poll(AMPLE), SourceUpdate::NoChange));
    }
    assert_eq!((feed.events(), feed.time_ms()), (0, 0));

    // A step of one event: exactly one, and the next poll shows the
    // cluster as it then is; then nothing again.
    feed.control(ControlCmd::Step(StepKind::Event)).unwrap();
    beside.step_until(StepLimit::events(1)).unwrap();
    assert_eq!(feed.events(), 1);
    let stepped = feed.poll(AMPLE).into_input().expect("the step's frame");
    assert_eq!(stepped.time_ms, feed.time_ms());
    assert_eq!(stepped.time_ms, beside.world().now_ms());
    assert_eq!(feed.last_poll_events(), 0, "the poll itself ran nothing");
    assert!(matches!(feed.poll(AMPLE), SourceUpdate::NoChange));
    assert!(feed.is_paused());

    // A step of one cycle: as far as the engine's next wake-up, and
    // through it, as the runner counts wake-ups.
    for _ in 0..3 {
        let events = feed.events();
        feed.control(ControlCmd::Step(StepKind::Cycle)).unwrap();
        let status = beside.step_until(StepLimit::wakes(1)).unwrap();
        assert_eq!((status.wakes, status.reached), (1, Reached::Wakes));
        assert_eq!(feed.events(), beside.events());
        assert!(feed.events() > events);
        let stepped = feed.poll(AMPLE).into_input().expect("the step's frame");
        assert_eq!(stepped.time_ms, beside.world().now_ms());
        assert!(matches!(feed.poll(AMPLE), SourceUpdate::NoChange));
    }

    // At a speed of two virtual seconds a second, with a frame every
    // virtual second: a frame is due every half second on the wall,
    // and not before.
    let from = feed.time_ms() / 1_000 * 1_000;
    feed.control(ControlCmd::SetSpeed(Speed::PerSecond(2_000)))
        .unwrap();
    feed.control(ControlCmd::Resume).unwrap();
    assert!(!feed.is_paused() && feed.current_speed() == Speed::PerSecond(2_000));
    assert!(
        matches!(feed.poll(AMPLE), SourceUpdate::NoChange),
        "no time has passed"
    );
    let mut frames = Vec::new();
    for _ in 0..100 {
        wall.advance(100);
        if let Some(input) = feed.poll(AMPLE).into_input() {
            frames.push(input.time_ms);
        }
    }
    // Ten seconds on the wall are twenty virtual seconds: twenty
    // frames, a virtual second apart, give or take the one the steps
    // left it in the middle of.
    assert!((19..=20).contains(&frames.len()), "{frames:?}");
    assert!(
        frames.windows(2).all(|pair| pair[1] == pair[0] + 1_000),
        "{frames:?}"
    );
    assert_eq!(frames[0], from + 1_000);
    assert!(
        feed.time_ms().abs_diff(from + 20_000) <= 1_000,
        "{}",
        feed.time_ms()
    );

    // Polled late, it skips to the frame that is due, but makes up
    // for no more than a second on the wall.
    let before = feed.time_ms();
    wall.advance(500);
    assert_eq!(
        feed.poll(AMPLE).into_input().map(|i| i.time_ms),
        Some(before + 1_000)
    );
    wall.advance(60_000);
    let late = feed
        .poll(AMPLE)
        .into_input()
        .expect("a frame is due")
        .time_ms;
    assert_eq!(
        late,
        before + 3_000,
        "two virtual seconds for the second that counts"
    );

    // Paused, time on the wall earns nothing; resumed, it is not made
    // up for.
    feed.control(ControlCmd::Pause).unwrap();
    wall.advance(30_000);
    assert!(matches!(feed.poll(AMPLE), SourceUpdate::NoChange));
    feed.control(ControlCmd::Resume).unwrap();
    assert!(matches!(feed.poll(AMPLE), SourceUpdate::NoChange));
    wall.advance(500);
    assert_eq!(
        feed.poll(AMPLE).into_input().map(|i| i.time_ms),
        Some(late + 1_000)
    );

    // As fast as possible: a frame for every poll, whatever the wall
    // says.
    feed.control(ControlCmd::SetSpeed(Speed::Max)).unwrap();
    let before = feed.time_ms();
    for n in 1..=10 {
        assert_eq!(
            feed.poll(AMPLE).into_input().map(|i| i.time_ms),
            Some(before + n * 1_000)
        );
    }

    // A simulation does not go back.
    let refused = feed.control(ControlCmd::Seek(0)).unwrap_err();
    assert!(matches!(refused, VizError::Sim(_)), "{refused:?}");

    // Stopped, it has ended, without a message, and stays so; its
    // result says who stopped it.
    feed.control(ControlCmd::Stop).unwrap();
    for _ in 0..3 {
        assert!(matches!(feed.poll(AMPLE), SourceUpdate::Ended(None)));
    }
    assert!(feed.control(ControlCmd::Step(StepKind::Event)).is_err());
    assert!(feed.describe().contains("ended"));
    let result = feed.into_result().expect("a result");
    assert_eq!(result.stop, StopReason::Interrupted);
}

#[test]
fn a_poll_never_carries_out_more_events_than_its_budget() {
    let scenario = sim::scenario(13, 10);
    let whole = Runner::new(scenario.clone()).unwrap().run().unwrap();
    let mut rng = Rng::new(Seed(99));

    let mut feed = SimFeed::new(scenario).unwrap().frame_every_ms(5_000);
    let (mut polls, mut most, mut at_budget, mut frames) = (0_u64, 0_u64, 0_u64, Vec::new());
    loop {
        // Budgets from nothing at all to more than a frame ever needs.
        let allowed = match rng.below(10) {
            0 => 0,
            1 => 500,
            _ => 1 + rng.below(8),
        };
        let before = feed.events();
        let update = feed.poll(PollBudget::events(allowed));
        polls += 1;
        // Counted twice: by the feed, and by the simulation itself.
        let carried = feed.events() - before;
        assert_eq!(feed.last_poll_events(), carried);
        assert!(
            carried <= allowed,
            "{carried} events on a budget of {allowed}"
        );
        most = most.max(carried);
        at_budget += u64::from(carried == allowed && allowed > 0);
        match update {
            SourceUpdate::NewInput(input) => frames.push(input.time_ms),
            SourceUpdate::NoChange => {}
            SourceUpdate::Ended(why) => break assert_eq!(why, None),
        }
        if allowed == 0 {
            assert_eq!(carried, 0);
        }
    }
    println!("{polls} polls, the largest of {most} events; {at_budget} spent their whole budget");
    assert!(at_budget > 20, "the budget was what held the polls back");
    // However it was cut up, it is the run: every event, and a frame
    // every five seconds, in order.
    assert_eq!(feed.events(), whole.event_count);
    assert_eq!(feed.result().unwrap().summary, whole.summary);
    assert_eq!(frames, (1..=120).map(|n| n * 5_000).collect::<Vec<u64>>());

    // A budget of time: the first batch is run, however short the
    // time, so that a poll gets somewhere; then it stops.
    let mut feed = SimFeed::new(sim::scenario(13, 10))
        .unwrap()
        .frame_every_ms(600_000);
    let budget = PollBudget::events(1_000_000).within(Duration::ZERO);
    let _ = feed.poll(budget);
    assert!(
        (1..=128).contains(&feed.last_poll_events()),
        "{}",
        feed.last_poll_events()
    );
}

#[test]
fn a_feed_is_a_frame_source_and_can_be_handed_to_another_thread() {
    let feed = SimFeed::new(sim::scenario(3, 2))
        .unwrap()
        .frame_every_ms(10_000);
    let mut source: Box<dyn FrameSource> = Box::new(feed);
    let gpus = source.topology().gpu_count();
    let times = std::thread::spawn(move || {
        let mut times = Vec::new();
        loop {
            match source.poll(PollBudget::default()) {
                SourceUpdate::NewInput(input) => {
                    assert_eq!(input.topology.gpu_count(), gpus);
                    assert!(input.health.is_some(), "a simulation knows its health");
                    assert_eq!(input.summary.gpus_total as usize, gpus);
                    times.push(input.time_ms);
                }
                SourceUpdate::NoChange => {}
                SourceUpdate::Ended(why) => break assert_eq!(why, None),
            }
        }
        assert!(!source.status().lagging && source.status().gaps == 0);
        times
    })
    .join()
    .unwrap();
    assert_eq!(times, (1..=12).map(|n| n * 10_000).collect::<Vec<u64>>());
}
