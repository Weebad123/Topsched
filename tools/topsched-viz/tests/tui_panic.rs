//! The terminal is given back however the loop ends: at its end, on
//! an error, and on a panic — and on a panic before the panic is
//! printed.
//!
//! The terminal here is a fake that writes down what is done to it,
//! and the loop is the real one, on ratatui's test backend. The panic
//! hook is the process's, so the tests take turns.

#[path = "support/scene.rs"]
mod scene;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use ratatui::backend::TestBackend;
use ratatui::Terminal;

use scene::Scripted;
use topsched_testkit::fixtures;
use topsched_viz::model::{
    ControlCmd, FrameInput, FrameSource, PollBudget, SourceControls, SourceUpdate,
};
use topsched_viz::topsched_core::topology::Topology;
use topsched_viz::tui::{
    guarded, run_with, AppOptions, Input, InputEvent, Key, RunReport, TerminalHandle,
};
use topsched_viz::{Result, VizError};

static TURN: Mutex<()> = Mutex::new(());

fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

type Log = Arc<Mutex<Vec<&'static str>>>;

/// A terminal that writes down what is done to it.
struct Fake {
    log: Log,
    refuse: bool,
}

impl TerminalHandle for Fake {
    fn enter(&self) -> std::io::Result<()> {
        self.log.lock().unwrap().push("enter");
        if self.refuse {
            return Err(std::io::Error::other("not a terminal"));
        }
        Ok(())
    }

    fn restore(&self) -> std::io::Result<()> {
        self.log.lock().unwrap().push("restore");
        Ok(())
    }
}

/// A source that hands out an empty cluster twice, and then panics.
struct Exploding {
    topology: Arc<Topology>,
    polls: u32,
}

impl FrameSource for Exploding {
    fn poll(&mut self, _budget: PollBudget) -> SourceUpdate {
        self.polls += 1;
        assert!(self.polls <= 2, "the source blew up");
        SourceUpdate::NewInput(FrameInput::new(self.topology.clone()))
    }

    fn controls(&self) -> SourceControls {
        SourceControls::default()
    }

    fn control(&mut self, _cmd: ControlCmd) -> Result<()> {
        Ok(())
    }

    fn topology(&self) -> Arc<Topology> {
        self.topology.clone()
    }

    fn describe(&self) -> String {
        "a source that will not last".to_owned()
    }
}

/// Keys, one a call, and then nothing.
struct Keys(Vec<Key>);

impl Input for Keys {
    fn next(&mut self, timeout: Duration) -> Result<Option<InputEvent>> {
        if self.0.is_empty() {
            std::thread::sleep(timeout.min(Duration::from_millis(1)));
            return Ok(None);
        }
        Ok(Some(InputEvent::Key(self.0.remove(0))))
    }
}

/// A key now and then, for ever: one a turn of the loop, so that the
/// loop draws between them.
#[derive(Default)]
struct Trickle {
    gave: bool,
}

impl Input for Trickle {
    fn next(&mut self, _timeout: Duration) -> Result<Option<InputEvent>> {
        self.gave = !self.gave;
        if self.gave {
            return Ok(Some(InputEvent::Key(Key::Tab)));
        }
        std::thread::sleep(Duration::from_millis(5));
        Ok(None)
    }
}

/// An input that fails.
struct Broken;

impl Input for Broken {
    fn next(&mut self, _timeout: Duration) -> Result<Option<InputEvent>> {
        Err(VizError::Terminal("the terminal is gone".to_owned()))
    }
}

fn topology() -> Arc<Topology> {
    Arc::new(fixtures::one_nvl72_rack().0)
}

/// Runs the real loop on a test backend, inside `guarded`, on a fake
/// terminal that writes into `log`.
fn run(log: &Log, source: Box<dyn FrameSource>, input: &mut dyn Input) -> Result<RunReport> {
    let fake = Arc::new(Fake {
        log: log.clone(),
        refuse: false,
    });
    guarded(fake, || {
        let mut terminal = Terminal::new(TestBackend::new(160, 48)).expect("a test backend");
        run_with(
            &mut terminal,
            input,
            source,
            AppOptions::default(),
            &mut |_| {},
        )
    })
}

/// Makes the process's panic hook one that writes "panic printed"
/// into `log`, in the place of the one that prints.
fn hook_into(log: &Log) {
    let log = log.clone();
    std::panic::set_hook(Box::new(move |_| {
        log.lock().unwrap().push("panic printed");
    }));
}

/// A panic inside the loop: the terminal is given back, once, and
/// before the panic is printed.
#[test]
fn a_panic_inside_the_loop_gives_the_terminal_back_before_it_is_printed() {
    let _turn = turn();
    let log: Log = Arc::default();
    hook_into(&log);
    let source = Box::new(Exploding {
        topology: topology(),
        polls: 0,
    });
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        run(&log, source, &mut Keys(Vec::new()))
    }));
    let _ = std::panic::take_hook();

    let payload = outcome.expect_err("the loop panicked");
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    assert!(message.contains("the source blew up"), "{message}");
    // Taken over; given back; and only then the panic printed. Given
    // back once: not again when the guard was dropped as the panic
    // unwound.
    assert_eq!(*log.lock().unwrap(), ["enter", "restore", "panic printed"]);
}

/// A panic on the loop's own thread — here, of whoever watches the
/// screens — does the same.
#[test]
fn a_panic_on_the_loops_own_thread_gives_the_terminal_back_too() {
    let _turn = turn();
    let log: Log = Arc::default();
    hook_into(&log);
    let fake = Arc::new(Fake {
        log: log.clone(),
        refuse: false,
    });
    let source = Box::new(Scripted::new(topology(), Vec::new(), scene::simulation()));
    let mut screens = 0;
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        guarded(fake, || {
            let mut terminal = Terminal::new(TestBackend::new(160, 48)).expect("a test backend");
            let mut keys = Trickle::default();
            run_with(
                &mut terminal,
                &mut keys,
                source,
                AppOptions::default(),
                &mut |_| {
                    screens += 1;
                    assert!(screens < 2, "the watcher blew up");
                },
            )
        })
    }));
    let _ = std::panic::take_hook();
    assert!(outcome.is_err());
    assert_eq!(*log.lock().unwrap(), ["enter", "restore", "panic printed"]);
}

/// A source run in the background hands on what it gets, says what
/// the source says of itself, and does as it is told.
#[test]
fn a_source_in_the_background_hands_on_its_inputs_and_takes_its_controls() {
    use topsched_viz::model::{SourceMode, Speed};
    use topsched_viz::tui::Background;

    let topology = topology();
    let inputs: Vec<FrameInput> = (1..=3)
        .map(|n| {
            let mut input = FrameInput::new(topology.clone());
            input.time_ms = n * 1_000;
            input
        })
        .collect();
    let source = Scripted::new(topology.clone(), inputs, scene::simulation());
    let told = source.told.clone();
    let mut background = Background::spawn(Box::new(source), PollBudget::default()).unwrap();
    assert!(Arc::ptr_eq(&background.topology(), &topology));
    assert_eq!(background.mode(), SourceMode::Simulation);
    assert_eq!(background.current_speed(), Some(Speed::PerSecond(60_000)));
    assert!(background.controls().pause && !background.controls().seek);
    assert_eq!(background.describe(), "simulation nvl72-mixed");

    // The inputs, in order; a poll with nothing there does not wait.
    let mut times = Vec::new();
    let began = std::time::Instant::now();
    while times.len() < 3 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "the inputs did not come"
        );
        let polled = std::time::Instant::now();
        if let SourceUpdate::NewInput(input) = background.poll(PollBudget::default()) {
            times.push(input.time_ms);
        }
        assert!(
            polled.elapsed() < Duration::from_millis(50),
            "a poll waited"
        );
    }
    assert_eq!(times, [1_000, 2_000, 3_000]);
    assert!(matches!(
        background.poll(PollBudget::default()),
        SourceUpdate::NoChange
    ));

    // What it is told, the source is told, and says so afterwards.
    background.control(ControlCmd::Pause).unwrap();
    background
        .control(ControlCmd::SetSpeed(Speed::Max))
        .unwrap();
    assert!(background.is_paused());
    assert_eq!(background.current_speed(), Some(Speed::Max));
    // What the source refuses comes back.
    let refused = background.control(ControlCmd::Seek(0)).unwrap_err();
    assert!(matches!(refused, VizError::Client(_)), "{refused:?}");
    drop(background);
    assert_eq!(
        *told.lock().unwrap(),
        [ControlCmd::Pause, ControlCmd::SetSpeed(Speed::Max)]
    );
}

/// The hook that was there is there again afterwards, and the
/// terminal is not touched by a later panic.
#[test]
fn the_panic_hook_is_put_back_when_the_loop_is_over() {
    let _turn = turn();
    let log: Log = Arc::default();
    hook_into(&log);
    let source = Box::new(Scripted::new(topology(), Vec::new(), scene::simulation()));
    let report = run(&log, source, &mut Keys(vec![Key::Tab, Key::Char('q')])).expect("it quits");
    assert_eq!(report.keys, 2);
    assert_eq!(*log.lock().unwrap(), ["enter", "restore"]);

    // A panic now is the old hook's alone.
    let outcome = catch_unwind(|| panic!("later, elsewhere"));
    let _ = std::panic::take_hook();
    assert!(outcome.is_err());
    assert_eq!(*log.lock().unwrap(), ["enter", "restore", "panic printed"]);
}

/// At the loop's end and on an error the terminal is given back,
/// once; and a terminal that cannot be taken over is given back what
/// was taken of it.
#[test]
fn the_terminal_is_given_back_at_the_end_and_on_an_error() {
    let _turn = turn();
    // The end: q.
    let log: Log = Arc::default();
    let source = Box::new(Scripted::new(topology(), Vec::new(), scene::simulation()));
    run(&log, source, &mut Keys(vec![Key::Char('q')])).expect("it quits");
    assert_eq!(*log.lock().unwrap(), ["enter", "restore"]);

    // An error: the input fails.
    let log: Log = Arc::default();
    let source = Box::new(Scripted::new(topology(), Vec::new(), scene::simulation()));
    let failed = run(&log, source, &mut Broken).expect_err("the input fails");
    assert_eq!(
        failed,
        VizError::Terminal("the terminal is gone".to_owned())
    );
    assert_eq!(*log.lock().unwrap(), ["enter", "restore"]);

    // A terminal that refuses: the body is never run.
    let log: Log = Arc::default();
    let fake = Arc::new(Fake {
        log: log.clone(),
        refuse: true,
    });
    let mut ran = false;
    let refused = guarded(fake, || {
        ran = true;
        Ok(())
    });
    assert_eq!(
        refused,
        Err(VizError::Terminal("not a terminal".to_owned()))
    );
    assert!(!ran);
    assert_eq!(*log.lock().unwrap(), ["enter", "restore"]);

    // The source is told to stop as the loop leaves.
    let source = Scripted::new(topology(), Vec::new(), scene::simulation());
    let told = source.told.clone();
    let log: Log = Arc::default();
    run(
        &log,
        Box::new(source),
        &mut Keys(vec![Key::Char(' '), Key::Char('q')]),
    )
    .unwrap();
    assert_eq!(*told.lock().unwrap(), [ControlCmd::Pause, ControlCmd::Stop]);
}
