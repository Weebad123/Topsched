//! What a key does: `handle_key`, for every key the help documents,
//! in every pane the focus can be in.
//!
//! The expectations are written down here a second time, key by key,
//! and not taken from the code: a table of what each key is to return
//! and to change. Every key of the help — `KEYS` — is run through it
//! with the focus in each of the three panes, and the share that does
//! as expected is counted and asserted to be all of them.

use topsched_viz::model::{
    ControlCmd, SourceControls, SourceMode, Speed, StepKind, WorkloadId, Zoom,
};
use topsched_viz::tui::app::{KEYS, MESSAGE_MS};
use topsched_viz::tui::{
    handle_key, AppState, Direction, Effect, Focus, Key, KindFilter, PendingSort, SourceInfo, Theme,
};

fn workload(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

fn simulation() -> SourceInfo {
    SourceInfo {
        description: "simulation".to_owned(),
        mode: SourceMode::Simulation,
        controls: SourceControls {
            pause: true,
            step: true,
            speed: true,
            seek: false,
            stop: true,
        },
        speed: Some(Speed::PerSecond(60_000)),
        ..SourceInfo::default()
    }
}

fn live() -> SourceInfo {
    SourceInfo {
        description: "live".to_owned(),
        mode: SourceMode::Live,
        controls: SourceControls {
            stop: true,
            ..SourceControls::default()
        },
        ..SourceInfo::default()
    }
}

/// A state in the middle of things: a simulation at 60x, 300 frames
/// of history of which the latest is followed, twelve workloads
/// waiting with the queue's cursor on the sixth, a workload selected
/// and a message in the status bar.
fn before(focus: Focus) -> AppState {
    let mut state = AppState::new(Theme::default(), Zoom::Cluster);
    state.focus = focus;
    state.source = simulation();
    state.history = (10, 310);
    state.pending_rows = 12;
    state.queue.row = 5;
    state.selection = Some(workload("job-7"));
    state.now_ms = 1_000;
    state.message = Some(("an old message".to_owned(), 500));
    state
}

/// The keys a line of the help stands for: the key it names, and the
/// ones it says are the same.
fn keys_of(scope: &str, name: &str) -> Vec<Key> {
    let chars = |chars: &str| chars.chars().map(Key::Char).collect::<Vec<_>>();
    match (scope, name) {
        (_, "Tab") => vec![Key::Tab],
        (_, "Space") => chars(" "),
        (_, "Esc") => vec![Key::Esc],
        (_, "Enter") => vec![Key::Enter],
        (_, "Backspace") => vec![Key::Backspace],
        (_, "End") => vec![Key::End],
        (_, "arrows") => [
            vec![Key::Left, Key::Right, Key::Up, Key::Down],
            chars("hjkl"),
        ]
        .concat(),
        ("queues", "Up") => vec![Key::Up, Key::Char('k')],
        ("queues", "Down") => vec![Key::Down, Key::Char('j')],
        ("events", "Up") => vec![Key::Up, Key::Char('k'), Key::PageUp, Key::Home],
        ("events", "Down") => vec![Key::Down, Key::Char('j'), Key::PageDown],
        (_, "n") => chars("nN"),
        (_, "+") => chars("+="),
        (_, "-") => chars("-_"),
        (_, name) if name.chars().count() == 1 => chars(name),
        (scope, name) => panic!("the help has a key this test does not know: {scope} {name}"),
    }
}

/// What `key` is to do to `before` with the focus where it is: the
/// effect, and the state afterwards.
fn expected(before: &AppState, key: Key) -> (Effect, AppState) {
    let mut after = before.clone();
    let none = Effect::None;
    let said = |state: &mut AppState, text: &str| {
        state.message = Some((text.to_owned(), state.now_ms));
    };
    // The keys that hold everywhere.
    let effect = match key {
        Key::Char('q') | Key::CtrlC => Effect::Quit,
        Key::Tab => {
            after.focus = match before.focus {
                Focus::Cluster => Focus::Queue,
                Focus::Queue => Focus::Events,
                Focus::Events => Focus::Cluster,
            };
            none
        }
        Key::Char('?') => {
            after.help = true;
            none
        }
        Key::Char(' ') => Effect::Control(ControlCmd::Pause),
        Key::Char('n') => Effect::Control(ControlCmd::Step(StepKind::Event)),
        Key::Char('N') => Effect::Control(ControlCmd::Step(StepKind::Cycle)),
        Key::Char('+' | '=') => Effect::Control(ControlCmd::SetSpeed(Speed::PerSecond(120_000))),
        Key::Char('-' | '_') => Effect::Control(ControlCmd::SetSpeed(Speed::PerSecond(30_000))),
        // Back from the latest frame, 309: to 308, and by sixty to 249.
        Key::Char('[') => {
            after.history_index = Some(308);
            none
        }
        Key::Char('{') => {
            after.history_index = Some(249);
            none
        }
        // Forward from the latest: there is nothing to go to.
        Key::Char(']' | '}') => none,
        Key::Char('z') => Effect::ZoomIn,
        Key::Char('Z') => Effect::ZoomOut,
        Key::Char('/') => {
            after.search = Some(String::new());
            none
        }
        Key::Char('f') => {
            after.history_index = Some(309);
            said(&mut after, "holding this frame; f follows again");
            none
        }
        Key::Char('e') => Effect::Export,
        Key::Esc => {
            after.selection = None;
            after.message = None;
            none
        }
        // The keys of the pane that has the focus.
        key => match before.focus {
            Focus::Cluster => match key {
                Key::Left | Key::Char('h') => Effect::MoveCursor(Direction::Left),
                Key::Down | Key::Char('j') => Effect::MoveCursor(Direction::Down),
                Key::Up | Key::Char('k') => Effect::MoveCursor(Direction::Up),
                Key::Right | Key::Char('l') => Effect::MoveCursor(Direction::Right),
                Key::Enter => Effect::ZoomIn,
                Key::Backspace => Effect::ZoomOut,
                Key::Char('w') => Effect::PickUnderCursor,
                _ => none,
            },
            Focus::Queue => match key {
                Key::Up | Key::Char('k') => {
                    after.queue.row = 4;
                    none
                }
                Key::Down | Key::Char('j') => {
                    after.queue.row = 6;
                    none
                }
                Key::PageUp | Key::Home => {
                    after.queue.row = 0;
                    none
                }
                // The last of the twelve.
                Key::PageDown | Key::End => {
                    after.queue.row = 11;
                    none
                }
                Key::Char('s') => {
                    after.queue.sort = PendingSort::Size;
                    after.queue.row = 0;
                    none
                }
                Key::Enter => Effect::PickPendingRow,
                _ => none,
            },
            Focus::Events => {
                // Scrolling up stops the log following; down, while
                // it follows, is nothing; End is where it is already.
                let up = |state: &mut AppState, lines: i32| {
                    state.events.follow = false;
                    state.events.scroll = lines;
                };
                match key {
                    Key::Up | Key::Char('k') => up(&mut after, -1),
                    Key::PageUp => up(&mut after, -10),
                    Key::Home => up(&mut after, -100_000),
                    Key::Char('0') => after.events.filter = KindFilter::All,
                    Key::Char('1') => after.events.filter = KindFilter::Decisions,
                    Key::Char('2') => after.events.filter = KindFilter::Notices,
                    Key::Char('3') => after.events.filter = KindFilter::Faults,
                    Key::Char('4') => after.events.filter = KindFilter::Warnings,
                    Key::Char('o') => after.events.only_selected = true,
                    _ => {}
                }
                none
            }
        },
    };
    (effect, after)
}

/// The measurement the crate is held to: every documented key, with
/// the focus in every pane, returns the effect and makes the change
/// it is to — 100 % of them.
#[test]
fn every_documented_key_does_what_it_is_to_in_every_focus() {
    let (mut cases, mut right) = (0, 0);
    let mut seen = std::collections::BTreeSet::new();
    for (scope, name, what) in KEYS {
        for key in keys_of(scope, name) {
            for focus in Focus::ALL {
                let start = before(focus);
                let (effect, after) = expected(&start, key);
                let mut state = start.clone();
                let got = handle_key(&mut state, key);
                cases += 1;
                if got == effect && state == after {
                    right += 1;
                } else {
                    panic!(
                        "{key:?} ({scope}: {what}) with the focus on {focus:?}:\n  returned \
                         {got:?}, and is to return {effect:?}\n  left {state:#?}\n  and is to \
                         leave {after:#?}"
                    );
                }
                seen.insert((format!("{key:?}"), format!("{focus:?}")));
            }
        }
    }
    println!(
        "{right} of {cases} cases — {} keys of the help, in each of {} panes — do as expected",
        KEYS.len(),
        Focus::ALL.len()
    );
    assert_eq!(right, cases, "100 % of the documented keys in every focus");
    // Every line of the help was run, with the focus in every pane.
    assert!(cases >= KEYS.len() * Focus::ALL.len());
    assert_eq!(KEYS.len(), 34);
    // A key of a pane does nothing when another has the focus, and
    // the same key may be another pane's: both are among the cases.
    assert!(seen.contains(&("Char('s')".to_owned(), "Cluster".to_owned())));
    assert!(seen.contains(&("Enter".to_owned(), "Events".to_owned())));
}

/// A key that is no key of the application does nothing, wherever the
/// focus is.
#[test]
fn a_key_that_means_nothing_changes_nothing() {
    for focus in Focus::ALL {
        for key in [
            Key::Char('x'),
            Key::Char('Q'),
            Key::Char('9'),
            Key::Char('~'),
        ] {
            let start = before(focus);
            let mut state = start.clone();
            assert_eq!(handle_key(&mut state, key), Effect::None, "{key:?}");
            assert_eq!(state, start, "{key:?} with the focus on {focus:?}");
        }
        // Control-C quits, and Shift-Tab goes the other way round.
        let mut state = before(focus);
        assert_eq!(handle_key(&mut state, Key::CtrlC), Effect::Quit);
        assert_eq!(handle_key(&mut state, Key::BackTab), Effect::None);
        assert_eq!(state.focus.next(), focus);
    }
}

/// The controls a source does not have say so, and do nothing else.
#[test]
fn a_control_the_source_has_not_says_it_is_not_available() {
    for focus in Focus::ALL {
        for (key, what) in [
            (Key::Char(' '), "pause"),
            (Key::Char('n'), "step"),
            (Key::Char('N'), "step"),
            (Key::Char('+'), "speed"),
            (Key::Char('-'), "speed"),
        ] {
            let mut start = before(focus);
            start.source = live();
            let mut state = start.clone();
            assert_eq!(handle_key(&mut state, key), Effect::None, "{key:?}");
            let message = format!("{what} is not available in live mode");
            assert_eq!(state.message, Some((message, 1_000)), "{key:?}");
            // Nothing else has changed.
            state.message.clone_from(&start.message);
            assert_eq!(state, start);
        }
        // What does not go to the source works as ever.
        let mut state = before(focus);
        state.source = live();
        assert_eq!(handle_key(&mut state, Key::Char('z')), Effect::ZoomIn);
        assert_eq!(handle_key(&mut state, Key::Char('[')), Effect::None);
        assert_eq!(state.history_index, Some(308));
        assert_eq!(handle_key(&mut state, Key::Char('q')), Effect::Quit);
    }
    // Another kind of source is called by its own name.
    let mut state = before(Focus::Cluster);
    state.source.controls.step = false;
    state.source.mode = SourceMode::Replay;
    handle_key(&mut state, Key::Char('n'));
    assert_eq!(
        state.message.unwrap().0,
        "step is not available in replay mode"
    );
}

#[test]
fn space_lets_a_paused_source_go_on_and_the_speed_stops_at_its_ends() {
    let mut state = before(Focus::Queue);
    state.source.paused = true;
    assert_eq!(
        handle_key(&mut state, Key::Char(' ')),
        Effect::Control(ControlCmd::Resume)
    );
    // At the fastest, faster says so; one slower is the last step.
    state.source.speed = Some(Speed::Max);
    assert_eq!(handle_key(&mut state, Key::Char('+')), Effect::None);
    assert_eq!(
        state.message.as_ref().unwrap().0,
        "the speed is max already"
    );
    assert_eq!(
        handle_key(&mut state, Key::Char('-')),
        Effect::Control(ControlCmd::SetSpeed(Speed::PerSecond(3_600_000)))
    );
    state.source.speed = Some(Speed::PerSecond(1_000));
    assert_eq!(handle_key(&mut state, Key::Char('-')), Effect::None);
    assert_eq!(state.message.as_ref().unwrap().0, "the speed is 1x already");
    assert_eq!(
        handle_key(&mut state, Key::Char('=')),
        Effect::Control(ControlCmd::SetSpeed(Speed::PerSecond(2_000)))
    );
}

#[test]
fn history_is_gone_through_frame_by_frame_and_in_jumps() {
    // From a frame in the middle: one either way, sixty either way.
    let at = |index: usize| {
        let mut state = before(Focus::Events);
        state.history_index = Some(index);
        state.message = None;
        state
    };
    let go = |index: usize, key: char| {
        let mut state = at(index);
        assert_eq!(handle_key(&mut state, Key::Char(key)), Effect::None);
        (state.history_index, state.message.map(|(text, _)| text))
    };
    assert_eq!(go(100, '['), (Some(99), None));
    assert_eq!(go(100, ']'), (Some(101), None));
    assert_eq!(go(100, '{'), (Some(40), None));
    assert_eq!(go(100, '}'), (Some(160), None));
    // The oldest frame the history keeps is 10: no further back, and
    // at it the bar says so.
    assert_eq!(go(40, '{'), (Some(10), None));
    assert_eq!(go(11, '['), (Some(10), None));
    let oldest = Some("this is the oldest frame the history keeps".to_owned());
    assert_eq!(go(10, '['), (Some(10), oldest.clone()));
    assert_eq!(go(10, '{'), (Some(10), oldest));
    // Forward onto the latest frame, 309, is following it again.
    let following = Some("following the latest frame".to_owned());
    assert_eq!(go(307, ']'), (Some(308), None));
    assert_eq!(go(308, ']'), (None, following.clone()));
    assert_eq!(go(260, '}'), (None, following.clone()));
    // f: back to the latest from anywhere, with the log following.
    let mut state = at(100);
    state.events.scroll_by(-5);
    assert!(!state.events.follow);
    assert_eq!(handle_key(&mut state, Key::Char('f')), Effect::None);
    assert_eq!((state.history_index, state.events.follow), (None, true));
    assert_eq!(state.message.map(|(text, _)| text), following);
    // With no history yet there is nowhere to go, and nothing to hold.
    for (key, said) in [
        ('[', "there is no history yet"),
        ('}', "there is no history yet"),
        ('f', "there is no frame to hold yet"),
    ] {
        let mut state = before(Focus::Cluster);
        state.history = (0, 0);
        assert_eq!(handle_key(&mut state, Key::Char(key)), Effect::None);
        assert_eq!(state.history_index, None);
        assert_eq!(state.message.unwrap().0, said);
    }
    // A frame the cap has dropped since: from the oldest that is kept.
    let mut state = at(3);
    handle_key(&mut state, Key::Char(']'));
    assert_eq!(state.history_index, Some(11));
}

#[test]
fn a_search_takes_every_key_until_it_is_entered_or_given_up() {
    for focus in Focus::ALL {
        let mut state = before(focus);
        assert_eq!(handle_key(&mut state, Key::Char('/')), Effect::None);
        // Keys that mean something elsewhere are letters here.
        for c in "q? n[z/f-7".chars() {
            assert_eq!(handle_key(&mut state, Key::Char(c)), Effect::None);
        }
        assert_eq!(state.search.as_deref(), Some("q? n[z/f-7"));
        assert_eq!(handle_key(&mut state, Key::Backspace), Effect::None);
        assert_eq!(handle_key(&mut state, Key::Tab), Effect::None);
        assert_eq!(handle_key(&mut state, Key::Up), Effect::None);
        assert_eq!(state.search.as_deref(), Some("q? n[z/f-"));
        assert_eq!(
            (state.focus, state.help, state.history_index),
            (focus, false, None)
        );
        // Enter hands the text on; the search is over.
        assert_eq!(
            handle_key(&mut state, Key::Enter),
            Effect::Search("q? n[z/f-".to_owned())
        );
        assert_eq!(state.search, None);
        // Esc gives up, and so does Enter on nothing; Control-C quits.
        handle_key(&mut state, Key::Char('/'));
        handle_key(&mut state, Key::Char('x'));
        assert_eq!(handle_key(&mut state, Key::Esc), Effect::None);
        assert_eq!(
            (state.search.clone(), state.selection.is_some()),
            (None, true)
        );
        handle_key(&mut state, Key::Char('/'));
        assert_eq!(handle_key(&mut state, Key::Enter), Effect::None);
        assert_eq!(state.search, None);
        handle_key(&mut state, Key::Char('/'));
        assert_eq!(handle_key(&mut state, Key::CtrlC), Effect::Quit);
    }
}

#[test]
fn the_help_goes_at_any_key() {
    for focus in Focus::ALL {
        for key in [
            Key::Char('?'),
            Key::Esc,
            Key::Enter,
            Key::Char(' '),
            Key::Tab,
            Key::Char('e'),
        ] {
            let mut state = before(focus);
            handle_key(&mut state, Key::Char('?'));
            assert!(state.help);
            // The key closes the help, and does nothing else.
            assert_eq!(handle_key(&mut state, key), Effect::None, "{key:?}");
            let mut closed = before(focus);
            closed.help = false;
            assert_eq!(state, closed, "{key:?}");
        }
        let mut state = before(focus);
        handle_key(&mut state, Key::Char('?'));
        assert_eq!(handle_key(&mut state, Key::Char('q')), Effect::Quit);
    }
}

#[test]
fn the_events_view_scrolls_filters_and_follows() {
    let mut state = before(Focus::Events);
    // Up stops it following; down then scrolls back; End follows.
    handle_key(&mut state, Key::Up);
    handle_key(&mut state, Key::PageUp);
    handle_key(&mut state, Key::Down);
    assert_eq!((state.events.follow, state.events.scroll), (false, -10));
    handle_key(&mut state, Key::PageDown);
    assert_eq!((state.events.follow, state.events.scroll), (false, 0));
    state.events.anchor = Some((5_000, 1));
    handle_key(&mut state, Key::End);
    assert_eq!(
        (
            state.events.follow,
            state.events.scroll,
            state.events.anchor
        ),
        (true, 0, None)
    );
    // A filter is one at a time; the selected workload's on top of it.
    for (key, filter) in ['1', '2', '3', '4', '0'].into_iter().zip([
        KindFilter::Decisions,
        KindFilter::Notices,
        KindFilter::Faults,
        KindFilter::Warnings,
        KindFilter::All,
    ]) {
        handle_key(&mut state, Key::Char(key));
        assert_eq!(state.events.filter, filter);
    }
    handle_key(&mut state, Key::Char('o'));
    handle_key(&mut state, Key::Char('3'));
    assert_eq!(
        (state.events.only_selected, state.events.filter),
        (true, KindFilter::Faults)
    );
    handle_key(&mut state, Key::Char('o'));
    assert!(!state.events.only_selected);
}

#[test]
fn the_queue_cursor_stays_among_the_rows() {
    let mut state = before(Focus::Queue);
    for _ in 0..30 {
        handle_key(&mut state, Key::Down);
    }
    assert_eq!(state.queue.row, 11);
    for _ in 0..30 {
        handle_key(&mut state, Key::Char('k'));
    }
    assert_eq!(state.queue.row, 0);
    // Nothing waits: the cursor has nowhere to go.
    state.pending_rows = 0;
    handle_key(&mut state, Key::Down);
    handle_key(&mut state, Key::End);
    assert_eq!(state.queue.row, 0);
    // Sorting the other way, and back.
    handle_key(&mut state, Key::Char('s'));
    handle_key(&mut state, Key::Char('s'));
    assert_eq!(state.queue.sort, PendingSort::Wait);
}

#[test]
fn a_message_goes_after_a_few_seconds() {
    let mut state = before(Focus::Cluster);
    state.say("just said");
    assert!(!state.tick(1_000 + MESSAGE_MS - 1));
    assert_eq!(state.message.as_ref().unwrap().0, "just said");
    assert!(state.tick(1_000 + MESSAGE_MS));
    assert_eq!(state.message, None);
    assert!(!state.tick(1_000_000));
}
