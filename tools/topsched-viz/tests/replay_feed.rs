//! The feed of a replay: sought to any time, forwards or backwards,
//! it shows what a simulation of the scenario shows at that time; and
//! it says when the run parts from its recording.

#[path = "support/sim.rs"]
mod sim;

use std::collections::BTreeMap;

use topsched_testkit::gen::FaultEvent;
use topsched_testkit::{Rng, Seed};
use topsched_viz::model::{
    ControlCmd, FrameSource, Layout, PollBudget, ReplayFeed, SimFeed, SourceControls, SourceUpdate,
    StepKind,
};
use topsched_viz::topsched_simulator::replay::ReplayFile;
use topsched_viz::topsched_simulator::runner::Runner;
use topsched_viz::topsched_simulator::scenario::Scenario;
use topsched_viz::VizError;

const MINUTES: u64 = 10;
const END_MS: u64 = MINUTES * 60_000;

/// A recording of a run of `scenario`, with a checkpoint every 50
/// events.
fn recording(scenario: &Scenario) -> ReplayFile {
    let result = Runner::new(scenario.clone())
        .unwrap()
        .checkpoint_every(50)
        .run()
        .unwrap();
    assert!(
        result.checkpoints.len() > 8,
        "{} checkpoints",
        result.checkpoints.len()
    );
    ReplayFile::new(scenario, &result).unwrap()
}

/// Polls `feed` until it hands out an input or ends.
fn next(feed: &mut dyn FrameSource, budget: PollBudget) -> SourceUpdate {
    loop {
        match feed.poll(budget) {
            SourceUpdate::NoChange => {}
            update => return update,
        }
    }
}

/// The measurement the crate is held to: a replay sought to 100
/// random times, forwards and backwards, shows at 100 % of them the
/// frame a simulation of the scenario shows at that time.
#[test]
fn seeking_to_a_hundred_random_times_gives_the_frames_of_the_simulation() {
    const TIMES: usize = 100;
    let scenario = sim::scenario(29, MINUTES);
    let file = recording(&scenario);
    let mut rng = Rng::new(Seed(0xfeed));

    // A hundred times, not all on a frame's second, in no order.
    let mut times: Vec<u64> = Vec::new();
    while times.len() < TIMES {
        let time = if rng.chance(1, 2) {
            rng.below(MINUTES * 60) * 1_000
        } else {
            rng.below(END_MS)
        };
        if !times.contains(&time) {
            times.push(time);
        }
    }

    // The simulation's own frames at those times: a `SimFeed`, run
    // forward to each in turn.
    let mut simulation = SimFeed::new(scenario).unwrap();
    let sim_layout = Layout::new(simulation.topology());
    let mut expected: BTreeMap<u64, String> = BTreeMap::new();
    let mut sorted = times.clone();
    sorted.sort_unstable();
    for time in sorted {
        let input = loop {
            match simulation.run_to(time, PollBudget::events(500)) {
                SourceUpdate::NewInput(input) => break input,
                SourceUpdate::NoChange => {}
                SourceUpdate::Ended(why) => panic!("the simulation ended at {time}: {why:?}"),
            }
        };
        assert_eq!(input.time_ms, time);
        expected.insert(time, sim::fingerprint(&sim_layout, &input));
    }
    // The frames differ from each other: there is something to find.
    let distinct: std::collections::BTreeSet<&String> = expected.values().collect();
    assert!(
        distinct.len() > 90,
        "only {} different frames",
        distinct.len()
    );

    // The replay, sought to each in the order they were drawn, with
    // budgets small enough that a seek takes many polls.
    let mut replay = ReplayFeed::new(file).unwrap().paused(true);
    assert_eq!(
        replay.controls(),
        SourceControls {
            pause: true,
            step: true,
            speed: true,
            seek: true,
            stop: true
        }
    );
    let layout = Layout::new(replay.topology());
    let (mut equal, mut backwards, mut forwards, mut polls) = (0, 0, 0, 0_u64);
    let mut at = 0;
    for time in &times {
        if *time < at {
            backwards += 1;
        } else {
            forwards += 1;
        }
        replay.control(ControlCmd::Seek(*time)).unwrap();
        let budget = PollBudget::events(20 + rng.below(200));
        let input = loop {
            polls += 1;
            match replay.poll(budget) {
                SourceUpdate::NewInput(input) => break input,
                SourceUpdate::NoChange => {
                    assert!(replay.last_poll_events() <= budget.max_events);
                    assert!(replay.describe().contains("seeking"));
                }
                SourceUpdate::Ended(why) => {
                    panic!("the replay ended on its way to {time}: {why:?}")
                }
            }
        };
        assert_eq!(input.time_ms, *time);
        // One cluster, however often the replay started again.
        assert!(std::sync::Arc::ptr_eq(&input.topology, layout.topology()));
        assert_eq!(
            sim::fingerprint(&layout, &input),
            expected[time],
            "at {time} ms"
        );
        equal += 1;
        at = *time;
        // Sought and paused, it stays where it is.
        assert!(matches!(replay.poll(budget), SourceUpdate::NoChange));
        assert_eq!(replay.time_ms(), *time);
    }
    println!(
        "{equal} of {TIMES} seeks show the simulation's frame: {forwards} forwards, {backwards} \
         backwards with {} restarts from time 0, in {polls} polls",
        replay.restarts()
    );
    assert_eq!(equal, TIMES, "100 % of the times");
    assert!(
        backwards > 30 && forwards > 30,
        "{backwards} back, {forwards} forth"
    );
    // Going back is starting again, unless nothing happened in
    // between; going forward never is.
    assert!(replay.restarts() <= backwards && replay.restarts() > 30);
}

#[test]
fn a_replay_that_keeps_to_its_recording_agrees_at_every_checkpoint() {
    let scenario = sim::scenario(29, MINUTES);
    let file = recording(&scenario);
    let checkpoints = file.checkpoints.len();
    let mut replay = ReplayFeed::new(file).unwrap().frame_every_ms(10_000);
    assert!(
        replay.describe().starts_with("replay of simulation feed"),
        "{}",
        replay.describe()
    );
    let mut frames = Vec::new();
    let mut verified = 0;
    let ended = loop {
        match replay.poll(PollBudget::events(40)) {
            SourceUpdate::NewInput(input) => frames.push(input.time_ms),
            SourceUpdate::NoChange => {}
            SourceUpdate::Ended(why) => break why,
        }
        // It verifies as it goes, not at the end.
        assert!(replay.checkpoints_verified() >= verified);
        verified = replay.checkpoints_verified();
    };
    assert_eq!(ended, None, "it came to the recording's end");
    assert_eq!(frames, (1..=60).map(|n| n * 10_000).collect::<Vec<u64>>());
    assert_eq!(replay.checkpoints_verified(), checkpoints);
    assert_eq!(replay.restarts(), 0);
    assert!(matches!(
        replay.poll(PollBudget::default()),
        SourceUpdate::Ended(None)
    ));

    // Ended, it can still be sought: it starts again.
    replay.control(ControlCmd::Seek(125_000)).unwrap();
    let input = next(&mut replay, PollBudget::default())
        .into_input()
        .unwrap();
    assert_eq!((input.time_ms, replay.restarts()), (125_000, 1));

    // Paused and stepped, it goes an event at a time; resumed, a
    // frame at a time.
    replay.control(ControlCmd::Pause).unwrap();
    assert!(matches!(
        replay.poll(PollBudget::default()),
        SourceUpdate::NoChange
    ));
    replay.control(ControlCmd::Step(StepKind::Cycle)).unwrap();
    let stepped = next(&mut replay, PollBudget::default())
        .into_input()
        .unwrap();
    assert!(
        stepped.time_ms > 125_000 && stepped.time_ms <= 135_000,
        "{}",
        stepped.time_ms
    );
    replay.control(ControlCmd::Resume).unwrap();
    let resumed = next(&mut replay, PollBudget::default())
        .into_input()
        .unwrap();
    assert_eq!(resumed.time_ms, (stepped.time_ms / 10_000 + 1) * 10_000);

    // Stopped, it has ended.
    replay.control(ControlCmd::Stop).unwrap();
    assert!(matches!(
        replay.poll(PollBudget::default()),
        SourceUpdate::Ended(None)
    ));
}

#[test]
fn a_planted_divergence_is_reported() {
    let scenario = sim::scenario(29, MINUTES);
    let file = recording(&scenario);

    // A fault the recording does not have, planted after 120 events:
    // the replay goes on as far as the checkpoint after it, the third,
    // and ends there saying where the two part.
    let mut replay = ReplayFeed::new(file.clone())
        .unwrap()
        .inject(120, FaultEvent::EngineCrash)
        .unwrap();
    let mut frames = 0;
    let parted = loop {
        match replay.poll(PollBudget::events(25)) {
            SourceUpdate::NewInput(_) => frames += 1,
            SourceUpdate::NoChange => {}
            SourceUpdate::Ended(why) => break why.expect("a divergence"),
        }
    };
    println!("{parted}");
    assert!(
        parted.contains("parts from the recording at checkpoint 2"),
        "{parted}"
    );
    assert!(parted.contains("after 150 events"), "{parted}");
    assert_eq!(replay.checkpoints_verified(), 2, "the two before it agreed");
    assert!(
        frames > 0,
        "it showed the run as far as it was the recording's"
    );
    // It has ended, and says the same again; and cannot be sought.
    assert!(matches!(
        replay.poll(PollBudget::default()),
        SourceUpdate::Ended(Some(again)) if again == parted
    ));
    let refused = replay.control(ControlCmd::Seek(0)).unwrap_err();
    assert!(matches!(refused, VizError::Sim(_)), "{refused:?}");

    // A recording that was tampered with: one digest changed. The
    // run is the scenario's, and it is the recording that is not.
    let mut tampered = file.clone();
    tampered.checkpoints[4].digest ^= 1;
    let mut replay = ReplayFeed::new(tampered).unwrap();
    let parted = match next(&mut replay, PollBudget::events(1_000_000)) {
        SourceUpdate::Ended(Some(parted)) => parted,
        other => loop {
            // Frames come until the checkpoint is reached.
            assert!(matches!(other, SourceUpdate::NewInput(_)));
            if let SourceUpdate::Ended(why) = next(&mut replay, PollBudget::events(1_000_000)) {
                break why.expect("a divergence");
            }
        },
    };
    assert!(parted.contains("at checkpoint 4"), "{parted}");
    assert_eq!(replay.checkpoints_verified(), 4);

    // A recording cut short: the replay goes on past its end.
    let mut short = file.clone();
    short.checkpoints.truncate(3);
    let mut replay = ReplayFeed::new(short).unwrap().frame_every_ms(60_000);
    let parted = loop {
        if let SourceUpdate::Ended(why) = next(&mut replay, PollBudget::events(1_000_000)) {
            break why.expect("a divergence");
        }
    };
    assert!(parted.contains("the recording ends"), "{parted}");

    // And one that goes on where the run stops: a checkpoint more.
    let mut long = file;
    let mut extra = *long.checkpoints.last().unwrap();
    extra.event_index += 50;
    extra.time_ms += 1;
    long.checkpoints.push(extra);
    let mut replay = ReplayFeed::new(long).unwrap().frame_every_ms(60_000);
    let parted = loop {
        if let SourceUpdate::Ended(why) = next(&mut replay, PollBudget::events(1_000_000)) {
            break why.expect("a divergence");
        }
    };
    assert!(parted.contains("the recording goes on"), "{parted}");
}
