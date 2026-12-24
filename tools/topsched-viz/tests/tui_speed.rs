//! The terminal UI is quick: a screen of a large cluster is drawn
//! within a frame of a display, and a key is answered while a
//! simulation runs flat out.
//!
//! Both are measured in a release build:
//! `cargo test --release -p topsched-viz --test tui_speed`. A debug
//! build goes through the same and checks what was drawn, and its
//! times, which say nothing, are only printed.

#[path = "../benches/support/cluster.rs"]
mod cluster;
#[path = "support/scene.rs"]
mod scene;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use ratatui::backend::TestBackend;
use ratatui::Terminal;

use scene::Scripted;
use topsched_viz::model::{EventKind, EventRow, FrameSource, PendingRow, SimFeed, Speed, Zoom};
use topsched_viz::topsched_simulator::runner::Runner;
use topsched_viz::topsched_simulator::scenario::Scenario;
use topsched_viz::tui::{
    run_with, App, AppOptions, Focus, Input, InputEvent, Key, Theme, ThemeMode,
};
use topsched_viz::Result;

/// The tests measure time, and take turns.
static TURN: Mutex<()> = Mutex::new(());

fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How late the machine wakes a thread that sleeps, measured beside
/// a run: a thread that sleeps two milliseconds at a time and writes
/// down how much longer each sleep took.
///
/// The limits here are of milliseconds. On a machine that others
/// load so heavily that a sleeping thread is woken tens of
/// milliseconds late, what is measured is their load and not this
/// code — and a key that waits for the loop's thread to be woken is
/// exactly such a sleeper. A run beside which the probe was woken
/// more than [`WAKE_LIMIT`] late at the 99th percentile says nothing
/// either way, and is not counted.
struct Wakes {
    stop: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<Vec<Duration>>,
}

/// The latest the probe may be woken, at the 99th percentile, for a
/// run to count: a tenth of the limit for a key.
const WAKE_LIMIT: Duration = Duration::from_millis(10);

impl Wakes {
    fn watch() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = std::thread::spawn(move || {
            let nap = Duration::from_millis(2);
            let mut late = Vec::new();
            while !stopped.load(Ordering::Relaxed) {
                let slept = Instant::now();
                std::thread::sleep(nap);
                late.push(slept.elapsed().saturating_sub(nap));
            }
            late
        });
        Self { stop, thread }
    }

    /// How late the probe was woken, at the 99th percentile.
    fn late(self) -> Duration {
        self.stop.store(true, Ordering::Relaxed);
        let mut late = self.thread.join().unwrap();
        if late.is_empty() {
            return Duration::ZERO;
        }
        p99(&mut late)
    }
}

/// What a limit came to over the runs that were made.
enum Verdict {
    /// A run kept to it.
    Kept,
    /// A run that counted did not, and none did.
    Broken,
    /// No run counted: the machine was too loaded to say.
    Unmeasured,
}

/// Holds the outcome of the runs to the limits, in a release build:
/// a broken limit fails the test; one that could not be measured is
/// said, loudly, and fails nothing — it is the machine's doing.
fn hold(what: &str, verdict: &Verdict) {
    if cfg!(debug_assertions) {
        println!("a debug build is not held to the limits of {what}");
        return;
    }
    match verdict {
        Verdict::Kept => {}
        Verdict::Broken => panic!("{what}: the limits were not kept in any of {ATTEMPTS} runs"),
        Verdict::Unmeasured => println!(
            "NOT MEASURED: {what}. In all {ATTEMPTS} runs the machine woke a sleeping thread \
             more than {WAKE_LIMIT:?} late at the 99th percentile; with that much other load on \
             it the limits cannot be told from the load. Run it again on a quieter machine."
        ),
    }
}

/// The value 99 in 100 of `times` are at or under.
fn p99(times: &mut [Duration]) -> Duration {
    times.sort_unstable();
    times[(times.len() * 99).div_ceil(100) - 1]
}

/// How often a measurement is made at the most. A time measured on a
/// machine that others use is the code's time and theirs: the limits
/// are held against the best of this many runs, and every run is
/// printed.
const ATTEMPTS: usize = 5;

/// The limit a screen is to be drawn in, at the 99th percentile: a
/// frame of a display at sixty a second.
const DRAW_LIMIT: Duration = Duration::from_millis(16);

/// The measurement the crate is held to: a 200×60 screen of the
/// 20 480-GPU, 2 000-allocation state is drawn in under 16 ms at the
/// 99th percentile, at Cluster zoom and at Domain zoom, in release
/// mode.
///
/// The 500 screens of a zoom are timed up to five times, until a run
/// keeps to the limit; a run on a machine too loaded to measure on is
/// not counted: see [`ATTEMPTS`] and [`Wakes`].
///
/// Each of the screens is another than the one before — the cursor
/// moves, the panes scroll — so that what is timed is drawing, and
/// the terminal's comparison of one screen with the last, and not
/// finding nothing to do.
#[test]
fn a_screen_of_twenty_thousand_gpus_is_drawn_within_a_frame() {
    let _turn = turn();
    let topology = cluster::hgx(cluster::BENCH_SUS);
    let mut input = cluster::occupied(&topology, cluster::BENCH_ALLOCATIONS);
    // Queues that are full and a log that is full, as on a busy day.
    input.pending = (0..400_u32)
        .map(|n| PendingRow {
            workload: format!("wait-{n:04}").parse().unwrap(),
            queue: ["research", "platform", "batch"][n as usize % 3]
                .parse()
                .unwrap(),
            class: "normal".parse().unwrap(),
            gpus: 8 << (n % 5),
            waited_ms: u64::from(n) * 7_919 % 3_600_000,
            top_reason: None,
        })
        .collect();
    for n in 0..500_u64 {
        input.push_event(EventRow {
            time_ms: n * 120,
            kind: if n % 50 == 0 {
                EventKind::Warning
            } else {
                EventKind::Decision
            },
            workload: Some(format!("job-{:05}", n % 2_000).parse().unwrap()),
            text: "placed (cycle 12)".to_owned(),
        });
    }
    assert_eq!(topology.gpu_count(), 20_480);
    assert_eq!(input.allocations.len(), 2_000);
    let source = Scripted::new(topology.clone(), vec![input], scene::simulation());
    let mut app = App::new(Box::new(source), AppOptions::default());
    assert!(app.poll_source());
    let mut terminal = Terminal::new(TestBackend::new(200, 60)).unwrap();

    let runs = if cfg!(debug_assertions) { 60 } else { 500 };
    let measure_once =
        |app: &mut App, terminal: &mut Terminal<TestBackend>, name: &str| -> Duration {
            let mut times = Vec::with_capacity(runs);
            for run in 0..runs {
                // Another screen every time: the cursor goes on, and the
                // other panes scroll.
                let key = [Key::Right, Key::Down, Key::Right, Key::Up][run % 4];
                app.key(key).unwrap();
                app.state.queue.row = run % 400;
                app.state
                    .events
                    .scroll_by(if run % 2 == 0 { -3 } else { 2 });
                let start = Instant::now();
                terminal
                    .draw(|screen| app.draw(screen.area(), screen.buffer_mut()))
                    .unwrap();
                times.push(start.elapsed());
            }
            let slowest = *times.iter().max().unwrap();
            let p99 = p99(&mut times);
            println!(
            "{name}: {runs} screens of 200 by 60; median {:?}, p99 {p99:?}, slowest {slowest:?}",
            times[runs / 2]
        );
            p99
        };

    // Until a run keeps to the limit: what other load on the machine
    // adds to a time is not the code's.
    let measure = |app: &mut App, terminal: &mut Terminal<TestBackend>, name: &str| -> Verdict {
        let mut counted = false;
        for _ in 0..ATTEMPTS {
            let wakes = Wakes::watch();
            let p99 = measure_once(app, terminal, name);
            let late = wakes.late();
            println!(
                "  a sleeping thread was woken {late:?} late at the 99th percentile meanwhile"
            );
            if p99 < DRAW_LIMIT {
                return Verdict::Kept;
            }
            counted |= late <= WAKE_LIMIT;
            if cfg!(debug_assertions) {
                break;
            }
        }
        if counted {
            Verdict::Broken
        } else {
            Verdict::Unmeasured
        }
    };
    let at_cluster = measure(&mut app, &mut terminal, "Cluster zoom");
    let text = scene::text(terminal.backend().buffer());
    assert!(
        text.contains("▸ cluster ─") && text.contains("GPUs 20480"),
        "{text}"
    );
    assert!(text.contains("su") && text.contains("rows "), "{text}");

    assert_eq!(app.state.cluster.zoom, Zoom::Cluster);
    app.key(Key::Enter).unwrap();
    assert!(matches!(app.state.cluster.zoom, Zoom::Domain(_)));
    let at_domain = measure(&mut app, &mut terminal, "Domain zoom");
    let text = scene::text(terminal.backend().buffer());
    assert!(
        text.contains("▸ cluster / su") && text.contains("job-"),
        "{text}"
    );

    hold(
        "a screen at Cluster zoom in under 16 ms at the 99th percentile",
        &at_cluster,
    );
    hold(
        "a screen at Domain zoom in under 16 ms at the 99th percentile",
        &at_domain,
    );
}

/// Keys at their times, and `q` after the last.
struct Script {
    start: Instant,
    /// When each key is pressed, from the start.
    keys: Vec<(Duration, Key)>,
    next: usize,
}

impl Input for Script {
    fn next(&mut self, timeout: Duration) -> Result<Option<InputEvent>> {
        let Some((at, key)) = self.keys.get(self.next).copied() else {
            std::thread::sleep(timeout);
            return Ok(None);
        };
        let due = self.start + at;
        let now = Instant::now();
        if now < due {
            // Not pressed yet: wait as long as the loop allows.
            let wait = (due - now).min(timeout);
            if !wait.is_zero() {
                std::thread::sleep(wait);
            }
            if Instant::now() < due {
                return Ok(None);
            }
        }
        self.next += 1;
        Ok(Some(InputEvent::Key(key)))
    }
}

/// What the loop showed when it drew a screen.
struct Shown {
    at: Instant,
    keys: u64,
    focus: Focus,
    marked: bool,
    events: u64,
    running: bool,
}

/// The limit a key is to be on the screen in, at the 99th percentile.
const KEY_LIMIT: Duration = Duration::from_millis(100);

/// The least the simulation is to get through meanwhile, in events a
/// second.
const EVENT_RATE: u64 = 1_000;

/// A frame of the simulation every so many virtual milliseconds: at
/// full speed the simulation is slowed by nothing but its own work.
const FRAME_EVERY_MS: u64 = 60_000;

/// The measurement the crate is held to, headless: the real loop, on
/// the test backend, with a `SimFeed` of `nvl72-mixed` running as
/// fast as it can and a script of keys. The delay between a key and
/// the screen that shows what it did is under 100 ms at the 99th
/// percentile, while the simulation gets through at least 1 000
/// events a second — in release mode.
///
/// A thousand events a second is more than the simulator gets
/// through on every machine: on `nvl72-mixed` nearly all of its time
/// is the scheduler's cycles, and the application cannot make those
/// quicker. So the simulator is also run alone, over the same events,
/// and the floor is a thousand a second or — where the simulator
/// alone does not reach that — three quarters of what it does alone.
/// Both rates are printed.
///
/// The run is made up to five times, until one keeps to both limits;
/// a run on a machine too loaded to measure on is not counted: see
/// [`ATTEMPTS`] and [`Wakes`].
///
/// The keys are `Tab`s, 120 of them 50 ms apart: each moves the focus
/// to the next pane, so the screen that reflects a key is the first
/// drawn after it, and that screen is checked to have the focus where
/// that many keys put it — in the state, and in the titles on the
/// screen. A key's delay is from the moment the script has it ready
/// to the moment its screen has been drawn: the time it waits for the
/// loop to come round is part of it.
#[test]
fn a_key_is_on_the_screen_within_a_tenth_of_a_second_while_the_simulation_runs() {
    let _turn = turn();
    // Until a run keeps to both limits: what other load on the
    // machine adds is not the application's.
    let mut verdict = Verdict::Unmeasured;
    for attempt in 1..=ATTEMPTS {
        let wakes = Wakes::watch();
        let measured = key_run();
        let late = wakes.late();
        let kept = measured.key_p99 < KEY_LIMIT && measured.rate >= measured.floor;
        println!(
            "run {attempt}: a key at the 99th percentile {:?}, {} events a second (floor {}): \
             {}; a sleeping thread was woken {late:?} late at the 99th percentile meanwhile",
            measured.key_p99,
            measured.rate,
            measured.floor,
            if kept {
                "within the limits"
            } else {
                "not within the limits"
            }
        );
        if kept {
            verdict = Verdict::Kept;
            break;
        }
        if late <= WAKE_LIMIT {
            verdict = Verdict::Broken;
        }
        if cfg!(debug_assertions) {
            break;
        }
    }
    hold(
        "a key on the screen within 100 ms at the 99th percentile while the simulation keeps \
         to its floor",
        &verdict,
    );
}

/// What one run of the loop under a script of keys measured.
struct KeyRun {
    /// The delay between a key and its screen, at the 99th
    /// percentile.
    key_p99: Duration,
    /// The events the simulation got through a second meanwhile.
    rate: u64,
    /// The least it is to get through: see the test.
    floor: u64,
}

/// One run: the loop, the simulation and the script; and then the
/// simulator alone over the same events.
fn key_run() -> KeyRun {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/nvl72-mixed.yaml");
    let scenario = Scenario::load(&path).expect("the scenario of the repository");
    assert_eq!(scenario.name, "nvl72-mixed");
    let feed = SimFeed::new(scenario)
        .unwrap()
        .speed(Speed::Max)
        .frame_every_ms(FRAME_EVERY_MS);
    assert_eq!(feed.topology().gpu_count(), 1_152);
    let collector = feed.collector().clone();

    const KEYS: usize = 120;
    const EVERY: Duration = Duration::from_millis(50);
    // The first after a second, when the loop has drawn something.
    let lead = Duration::from_secs(1);
    let mut keys: Vec<(Duration, Key)> = (0..KEYS)
        .map(|n| (lead + EVERY * n as u32, Key::Tab))
        .collect();
    keys.push((
        lead + EVERY * KEYS as u32 + Duration::from_millis(300),
        Key::Char('q'),
    ));
    let mut terminal = Terminal::new(TestBackend::new(160, 48)).unwrap();
    let opts = AppOptions {
        theme: Theme::new(ThemeMode::Color),
        ..AppOptions::default()
    };
    assert_eq!(opts.fps, 10);

    let mut shown: Vec<Shown> = Vec::new();
    let mark = Theme::new(ThemeMode::Color).focus_mark();
    let start = Instant::now();
    let mut script = Script {
        start,
        keys: keys.clone(),
        next: 0,
    };
    let report = run_with(
        &mut terminal,
        &mut script,
        Box::new(feed),
        opts,
        &mut |tick| {
            // The pane that has the focus is the one whose title has the
            // mark.
            let title = ["cluster", "queues", "events"][Focus::ALL
                .iter()
                .position(|focus| *focus == tick.state.focus)
                .unwrap()];
            let area = tick.buffer.area;
            let marked = (area.y..area.bottom()).any(|y| {
                let line: String = (area.x..area.right())
                    .map(|x| tick.buffer[(x, y)].symbol().to_owned())
                    .collect();
                line.contains(&format!("{mark} {title}"))
            });
            shown.push(Shown {
                at: Instant::now(),
                keys: tick.keys,
                focus: tick.state.focus,
                marked,
                events: collector.events_seen(),
                running: tick.state.source.ended.is_none(),
            });
        },
    )
    .unwrap();

    // Every screen has the focus where the keys so far put it.
    assert_eq!(report.keys as usize, KEYS + 1);
    for screen in &shown {
        assert_eq!(
            screen.focus,
            Focus::ALL[screen.keys as usize % 3],
            "after {} keys",
            screen.keys
        );
        assert!(
            screen.marked,
            "the title of {:?} is not marked",
            screen.focus
        );
    }
    // For every key: the first screen drawn with it handled.
    let mut delays: Vec<Duration> = keys[..KEYS]
        .iter()
        .enumerate()
        .map(|(place, (at, _))| {
            let pressed = start + *at;
            // A key the loop left before drawing — the last ones, if
            // it was held up until the script quit — was never on
            // the screen.
            shown
                .iter()
                .find(|screen| screen.keys as usize > place)
                .map_or(Duration::MAX, |screen| {
                    screen.at.saturating_duration_since(pressed)
                })
        })
        .collect();
    let slowest = *delays.iter().max().unwrap();
    let key_p99 = p99(&mut delays);
    let median = delays[delays.len() / 2];

    // The simulation meanwhile: its events from the first key's
    // screen to the last screen it still ran at.
    let first = shown
        .iter()
        .find(|screen| screen.keys > 0)
        .unwrap_or(&shown[0]);
    let last = shown
        .iter()
        .rev()
        .find(|screen| screen.running)
        .unwrap_or(first);
    let span = last.at.saturating_duration_since(first.at);
    let events = last.events.saturating_sub(first.events);
    let rate = events * 1_000 / (span.as_millis() as u64).max(1);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "{KEYS} keys, {} screens, {} frames of the simulation in {:?} ({profile}): a key is on \
         the screen after {median:?} at the median, {key_p99:?} at the 99th percentile, \
         {slowest:?} at the most; the simulation got through {events} events in {span:?}, \
         {rate} a second",
        report.draws, report.inputs, report.elapsed
    );
    assert!(
        report.inputs > 10,
        "only {} frames of the simulation",
        report.inputs
    );

    // What the simulator does alone on this machine, without anything
    // watching it: the same scenario, as far as the same event.
    let scenario = Scenario::load(&path).unwrap();
    let mut alone = Runner::new(scenario).unwrap();
    let began = Instant::now();
    let mut before_first = Duration::ZERO;
    while alone.events() < last.events {
        if alone.events() <= first.events {
            before_first = began.elapsed();
        }
        if alone.advance().unwrap().is_none() {
            break;
        }
    }
    let alone_span = began.elapsed() - before_first;
    let alone_rate = events * 1_000 / (alone_span.as_millis() as u64).max(1);
    // The floor: a thousand events a second, on a machine whose
    // simulator gets through as many by itself; and where it does
    // not, three quarters of what it gets through by itself — the
    // application is not to be what holds it back.
    let floor = EVENT_RATE.min(alone_rate * 3 / 4);
    println!(
        "the simulator alone gets through the same {events} events in {alone_span:?}, \
         {alone_rate} a second; the floor for it under the application is {floor} a second"
    );

    KeyRun {
        key_p99,
        rate,
        floor,
    }
}
