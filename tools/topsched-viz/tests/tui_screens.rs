//! The screens of the terminal UI, drawn on ratatui's test backend
//! and held against golden files as text; and going back in history.
//!
//! The golden screens are in `tests/golden/tui/`, 160 columns by 48
//! rows but for two that are of another size on purpose. After a
//! change that is meant to move things, rewrite them with
//! `UPDATE_GOLDEN=1 cargo test -p topsched-viz --test tui_screens`
//! and read the difference.

#[path = "../benches/support/cluster.rs"]
mod cluster;
#[path = "support/scene.rs"]
mod scene;
#[path = "support/sim.rs"]
mod sim;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Modifier;

use scene::{Scene, Scripted};
use topsched_runtime::testing::ClusterPreset;
use topsched_testkit::fixtures;
use topsched_testkit::golden::Golden;
use topsched_testkit::{Rng, Seed};
use topsched_viz::model::{CellTarget, PollBudget, SimFeed, Speed, WorkloadId, Zoom};
use topsched_viz::topsched_core::topology::Topology;
use topsched_viz::tui::{
    draw, App, AppOptions, Focus, Key, KindFilter, PendingSort, Theme, ThemeMode,
};

const WIDTH: u16 = 160;
const HEIGHT: u16 = 48;

/// An application on a source that hands out `scene`'s one input, in
/// the theme `mode`, with that input taken in.
fn app_on(scene: &Scene, mode: ThemeMode, info: scene::SourceInfoOf) -> App {
    let info = match info {
        scene::SourceInfoOf::Simulation => scene::simulation(),
        scene::SourceInfoOf::Large => scene::simulation_of("large-20k"),
        scene::SourceInfoOf::Live => scene::live(),
    };
    let source = Scripted::new(scene.topology.clone(), vec![scene.input.clone()], info);
    let opts = AppOptions {
        theme: Theme::new(mode),
        ..AppOptions::default()
    };
    let mut app = App::new(Box::new(source), opts);
    assert!(app.poll_source(), "the source hands its input out");
    app.refresh();
    app
}

fn sim_app(scene: &Scene) -> App {
    app_on(scene, ThemeMode::Color, scene::SourceInfoOf::Simulation)
}

/// The screen of `app`, `width` by `height`.
fn screen_of(app: &mut App, width: u16, height: u16) -> Buffer {
    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    app.draw(area, &mut buffer);
    buffer
}

fn screen(app: &mut App) -> String {
    scene::text(&screen_of(app, WIDTH, HEIGHT))
}

fn keys(app: &mut App, keys: &[Key]) {
    for key in keys {
        assert!(!app.key(*key).unwrap(), "{key:?} quits");
    }
}

fn typed(app: &mut App, text: &str) {
    let keys: Vec<Key> = text.chars().map(Key::Char).collect();
    keys_of(app, &keys);
}

fn keys_of(app: &mut App, pressed: &[Key]) {
    keys(app, pressed);
}

fn fixture(topology: Topology, seed: u64, occupancy_bp: u32) -> Scene {
    Scene::of(Arc::new(topology), seed, occupancy_bp)
}

fn nvl72_two() -> Scene {
    Scene::of(scene::preset(ClusterPreset::Nvl72Two), 7, 6_000)
}

/// Every golden screen, by the name of its file.
fn screens() -> Vec<(&'static str, String)> {
    let mut made: Vec<(&'static str, String)> = Vec::new();

    // --- Each zoom on fixtures.
    let rack = fixture(fixtures::one_nvl72_rack().0, 3, 5_000);
    let mut app = sim_app(&rack);
    made.push(("rack.cluster", screen(&mut app)));
    keys(&mut app, &[Key::Right, Key::Enter]);
    assert!(matches!(app.state.cluster.zoom, Zoom::Domain(_)));
    made.push(("rack.domain", screen(&mut app)));
    keys(&mut app, &[Key::Enter, Key::Right]);
    assert!(matches!(app.state.cluster.zoom, Zoom::Node(_)));
    assert!(matches!(app.state.cluster.cursor, Some(CellTarget::Nic(_))));
    made.push(("rack.node", screen(&mut app)));

    let planes = fixture(fixtures::dual_plane_small().0, 4, 6_000);
    let mut app = sim_app(&planes);
    keys(&mut app, &[Key::Char('z'), Key::Char('z'), Key::Down]);
    made.push(("dual_plane.node", screen(&mut app)));

    let zones = fixture(fixtures::oversubscribed_two_zone().0, 5, 6_000);
    let mut app = sim_app(&zones);
    made.push(("two_zone.cluster", screen(&mut app)));
    keys(&mut app, &[Key::Char('l'), Key::Char('l'), Key::Enter]);
    made.push(("two_zone.domain", screen(&mut app)));

    // --- Each zoom on two scalable units of NVL72 racks.
    let two = nvl72_two();
    let mut app = sim_app(&two);
    made.push(("nvl72_two.cluster", screen(&mut app)));
    // The details of a domain: the cursor on an NVLink domain.
    keys(&mut app, &[Key::Right, Key::Right]);
    made.push(("nvl72_two.details_domain", screen(&mut app)));
    keys(&mut app, &[Key::Enter]);
    made.push(("nvl72_two.domain", screen(&mut app)));
    // The details of a GPU: the cursor on one a rank runs on.
    keys(&mut app, &[Key::Down, Key::Right]);
    made.push(("nvl72_two.details_gpu", screen(&mut app)));
    keys(&mut app, &[Key::Enter]);
    made.push(("nvl72_two.node", screen(&mut app)));

    // --- A selected workload: its details, and its cells outlined at
    //     every zoom.
    let job = scene::job_of(&two.input, 0);
    let mut app = sim_app(&two);
    keys(&mut app, &[Key::Char('/')]);
    typed(&mut app, job.as_str());
    made.push(("nvl72_two.search", screen(&mut app)));
    keys(&mut app, &[Key::Enter]);
    assert_eq!(app.state.selection.as_ref(), Some(&job));
    made.push(("nvl72_two.highlight_cluster", screen(&mut app)));
    keys(&mut app, &[Key::Right, Key::Char('z')]);
    made.push(("nvl72_two.highlight_domain", screen(&mut app)));
    keys(&mut app, &[Key::Char('z')]);
    made.push(("nvl72_two.highlight_node", screen(&mut app)));

    // --- The other themes, of the same screen.
    for (name, mode) in [
        ("nvl72_two.mono", ThemeMode::Mono),
        ("nvl72_two.ascii", ThemeMode::Ascii),
    ] {
        let mut app = app_on(&two, mode, scene::SourceInfoOf::Simulation);
        app.state.selection = Some(job.clone());
        keys(&mut app, &[Key::Right, Key::Enter, Key::Down]);
        made.push((name, screen(&mut app)));
    }

    // --- The queue view: sorted both ways, and a workload of it
    //     selected, with what is known of it and why it waits.
    let mut app = sim_app(&two);
    keys(&mut app, &[Key::Tab, Key::Down, Key::Down]);
    assert_eq!(
        (app.state.focus, app.state.queue.sort),
        (Focus::Queue, PendingSort::Wait)
    );
    made.push(("queue.by_wait", screen(&mut app)));
    keys(&mut app, &[Key::Char('s'), Key::Down]);
    assert_eq!(app.state.queue.sort, PendingSort::Size);
    made.push(("queue.by_size", screen(&mut app)));
    keys(&mut app, &[Key::Char('s'), Key::Down, Key::Enter]);
    assert_eq!(
        app.state.selection.as_ref().map(WorkloadId::as_str),
        Some("wait-00")
    );
    made.push(("queue.details_workload", screen(&mut app)));

    // --- The event log: filtered by kind, by the selected workload,
    //     and held where it was scrolled to.
    keys(&mut app, &[Key::Tab, Key::Char('4')]);
    assert_eq!(
        (app.state.focus, app.state.events.filter),
        (Focus::Events, KindFilter::Warnings)
    );
    made.push(("events.warnings", screen(&mut app)));
    keys(&mut app, &[Key::Char('0'), Key::Char('o')]);
    made.push(("events.selected", screen(&mut app)));
    keys(&mut app, &[Key::Char('o'), Key::PageUp, Key::Up]);
    assert!(!app.state.events.follow);
    made.push(("events.held", screen(&mut app)));

    // --- The help.
    let mut app = sim_app(&two);
    keys(&mut app, &[Key::Char('?')]);
    made.push(("help", screen(&mut app)));
    let mut app = app_on(&two, ThemeMode::Ascii, scene::SourceInfoOf::Simulation);
    keys(&mut app, &[Key::Char('?')]);
    made.push(("help.ascii", screen(&mut app)));

    // --- A live server: health unknown, and no control but to stop.
    let mut input = two.input.clone();
    input.health = None;
    input.time_ms = 1_798_107_302_000;
    for (place, row) in input.recent.iter_mut().enumerate() {
        row.time_ms = 1_798_107_302_000 - 40_000 + place as u64 * 1_000;
    }
    let live = Scene::with(two.topology.clone(), input);
    let mut app = app_on(&live, ThemeMode::Color, scene::SourceInfoOf::Live);
    keys(&mut app, &[Key::Char(' ')]);
    made.push(("live.not_available", screen(&mut app)));

    // --- A cluster of 20 480 GPUs, at Cluster zoom.
    let topology = cluster::hgx(cluster::BENCH_SUS);
    let mut input = cluster::occupied(&topology, cluster::BENCH_ALLOCATIONS);
    // The summary a source would hand over with it: what the frame
    // itself counts.
    let counts = Scene::with(topology.clone(), input.clone()).frame.counts();
    input.summary.gpus_running = counts.running;
    input.summary.gpus_committing = counts.committing;
    input.summary.gpus_down = counts.down;
    let large = Scene::with(topology.clone(), input);
    assert_eq!(counts.occupied(), 14_336, "70 % of 20 480");
    let mut app = app_on(&large, ThemeMode::Color, scene::SourceInfoOf::Large);
    keys(&mut app, &[Key::Down, Key::Down, Key::Right]);
    made.push(("large.cluster", screen(&mut app)));
    // Scrolled: the cursor far down the layout is kept on show.
    keys(&mut app, &[Key::Down; 40]);
    made.push(("large.cluster_scrolled", screen(&mut app)));

    // --- Other sizes: wide and low, where the details are beside the
    //     cells; and too small.
    let mut app = sim_app(&two);
    app.state.selection = Some(job);
    keys(&mut app, &[Key::Right, Key::Enter]);
    made.push(("wide_220x40", scene::text(&screen_of(&mut app, 220, 40))));
    made.push(("small_50x10", scene::text(&screen_of(&mut app, 50, 10))));
    made
}

/// The measurement the crate is held to: every golden screen — more
/// than twenty of them — matches its file.
#[test]
fn every_screen_matches_its_golden_file() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/tui");
    let made = screens();
    let names: BTreeSet<&str> = made.iter().map(|(name, _)| *name).collect();
    assert_eq!(names.len(), made.len(), "a golden screen twice");
    let mut matched = 0;
    for (name, text) in &made {
        let lines: Vec<&str> = text.lines().collect();
        // 160 by 48, but for the two that say otherwise.
        let (width, height) = match *name {
            "wide_220x40" => (220, 40),
            "small_50x10" => (50, 10),
            _ => (WIDTH, HEIGHT),
        };
        assert_eq!(lines.len(), usize::from(height), "{name}");
        assert!(
            lines
                .iter()
                .all(|line| line.chars().count() <= usize::from(width)),
            "{name}"
        );
        Golden::new(&dir, name).assert_eq_text(text);
        matched += 1;
    }
    println!(
        "{matched} of {} screens match their golden files",
        made.len()
    );
    assert_eq!(matched, made.len());
    assert!(made.len() >= 20, "{} golden screens", made.len());
    // What was asked for is among them.
    for needed in [
        "rack.cluster",
        "rack.domain",
        "rack.node",
        "nvl72_two.cluster",
        "nvl72_two.domain",
        "nvl72_two.node",
        "nvl72_two.mono",
        "nvl72_two.ascii",
        "nvl72_two.details_gpu",
        "nvl72_two.details_domain",
        "queue.details_workload",
        "nvl72_two.highlight_domain",
        "queue.by_wait",
        "queue.by_size",
        "events.warnings",
        "help",
        "live.not_available",
        "large.cluster",
    ] {
        assert!(names.contains(needed), "{needed}");
    }
}

/// What the screens say, beside matching their files.
#[test]
fn the_screens_say_what_they_show() {
    let made: std::collections::BTreeMap<&str, String> = screens().into_iter().collect();
    let has = |name: &str, text: &str| {
        assert!(
            made[name].contains(text),
            "{name} has no {text:?}:\n{}",
            made[name]
        );
    };
    let lacks = |name: &str, text: &str| {
        assert!(!made[name].contains(text), "{name} has {text:?}");
    };
    // The zooms, by their titles; and the names of the groups' boxes.
    has("rack.cluster", "▸ cluster ─");
    has("rack.domain", "▸ cluster / su0 ─");
    has("rack.node", "▸ cluster / su0 / node 0 ─");
    has("nvl72_two.cluster", "┌su0─");
    has("nvl72_two.cluster", "┌su1─");
    has("nvl72_two.domain", "┌su0/rack0─");
    // The details: of a domain, of a GPU, of a NIC, of a workload.
    has("nvl72_two.details_domain", "(nvlink-domain): 72 GPUs");
    has("nvl72_two.details_gpu", "gb200 on node");
    has("nvl72_two.details_gpu", "health: ");
    has("rack.node", "rail ");
    has("queue.details_workload", "workload wait-00");
    has("queue.details_workload", "decision: pending");
    has(
        "queue.details_workload",
        "why: over quota x3 at nvlink-domain: largest free group is 4",
    );
    has("queue.details_workload", "why: reserved for another");
    // The selected workload between brackets, at every zoom.
    for name in [
        "nvl72_two.highlight_cluster",
        "nvl72_two.highlight_domain",
        "nvl72_two.highlight_node",
    ] {
        has(name, "[");
        has(name, "]");
        has(name, "selected");
    }
    // Without a selection there is no bracket in the cluster pane:
    // the first 96 columns.
    let cluster_pane = |name: &str| -> String {
        made[name]
            .lines()
            .map(|line| line.chars().take(96).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(!cluster_pane("nvl72_two.domain").contains('['));
    assert!(cluster_pane("nvl72_two.highlight_domain").contains("[██|██|██|██]"));
    // The themes: one glyph more in Mono — a slot's label — and
    // nothing but ASCII in Ascii.
    has("nvl72_two.mono", "█0");
    has("nvl72_two.ascii", "#0");
    assert!(
        made["nvl72_two.ascii"].is_ascii(),
        "the Ascii theme draws something that is not"
    );
    assert!(made["help.ascii"].is_ascii());
    has("nvl72_two.ascii", "+su0/rack0-");
    // The queue: both orders, with the mark on the column sorted by.
    has("queue.by_wait", "by wait");
    has("queue.by_wait", "wait▼");
    has("queue.by_size", "by size");
    has("queue.by_size", "gpus▼");
    has("queue.by_wait", "72.5%");
    has("queue.by_wait", "128.7%");
    let first_row = |name: &str| {
        let text = &made[name];
        let at = text.find("why it waits").unwrap();
        text[at..].lines().nth(1).unwrap().to_owned()
    };
    assert!(
        first_row("queue.by_wait").contains("wait-10"),
        "{}",
        first_row("queue.by_wait")
    );
    assert!(
        first_row("queue.by_size").contains("wait-03"),
        "{}",
        first_row("queue.by_size")
    );
    // The events: only warnings and violations, marked and in
    // capitals; only the selected workload's; and held.
    has("events.warnings", "warnings only");
    has("events.warnings", "!  ");
    has("events.warnings", "!! ");
    has("events.warnings", "WARNING");
    has("events.warnings", "VIOLATION");
    let events = |name: &str| {
        let text = &made[name];
        let at = text.find(" events: ").unwrap();
        text[at..].to_owned()
    };
    assert!(!events("events.warnings").contains(" decide "));
    assert!(!events("events.warnings").contains(" fault "));
    has("events.selected", "about wait-00");
    assert!(events("events.selected").contains(" decide "));
    assert!(!events("events.selected").contains("WARNING"));
    has("events.held", "held (End follows)");
    has("events.warnings", "following");
    // The help lists every key.
    for (_, key, what) in topsched_viz::tui::app::KEYS {
        has("help", key);
        has("help", &what[..what.len().min(40)]);
    }
    // A live server: what it cannot be told, and what is not known.
    has("live.not_available", "pause is not available in live mode");
    has("live.not_available", "(∘ × health unknown)");
    has("live.not_available", "│ health unknown");
    has("live.not_available", "10:15:02Z");
    lacks("live.not_available", "speed");
    // The large cluster: all 80 scalable units are there to scroll
    // to, and the view says where it is.
    has("large.cluster", "┌su0─");
    has("large.cluster", "rows 1-");
    has("large.cluster", "GPUs 20480");
    has("large.cluster_scrolled", "rows ");
    lacks("large.cluster_scrolled", "┌su0─");
    // The status bar.
    has(
        "nvl72_two.cluster",
        "simulation nvl72-mixed │ t 0:12:05 │ speed 60x │ running │ following │ lag none",
    );
    has("nvl72_two.cluster", "GPUs 1152: ");
    has("nvl72_two.cluster", "12 pending │ fragmentation 12.5%");
    has("nvl72_two.search", "/bg-");
    has("small_50x10", "the terminal is 50 by 10");
    // Wide and low: the details are beside the cells, not under.
    let wide = &made["wide_220x40"];
    let detail_row = wide
        .lines()
        .position(|line| line.contains("gb200 on node"))
        .unwrap();
    assert!(detail_row < 6, "the details are at row {detail_row}");
}

/// Nothing is said by colour alone, and without colour there is none.
#[test]
fn styles_are_bold_dim_and_reverse_and_colour_only_in_colour() {
    let two = nvl72_two();
    let job = scene::job_of(&two.input, 0);
    for mode in [ThemeMode::Color, ThemeMode::Mono, ThemeMode::Ascii] {
        let mut app = app_on(&two, mode, scene::SourceInfoOf::Simulation);
        app.state.selection = Some(job.clone());
        keys(
            &mut app,
            &[Key::Right, Key::Enter, Key::Down, Key::Tab, Key::Tab],
        );
        let buffer = screen_of(&mut app, WIDTH, HEIGHT);
        let coloured = buffer
            .content()
            .iter()
            .filter(|cell| {
                let style = cell.style();
                style
                    .fg
                    .is_some_and(|fg| fg != ratatui::style::Color::Reset)
                    || style
                        .bg
                        .is_some_and(|bg| bg != ratatui::style::Color::Reset)
            })
            .count();
        if mode == ThemeMode::Color {
            assert!(coloured > 100, "only {coloured} cells are in colour");
        } else {
            assert_eq!(coloured, 0, "{mode:?} has colour");
        }
        // The cursor is in reverse video: the two columns of its cell.
        let reversed = buffer
            .content()
            .iter()
            .filter(|cell| cell.style().add_modifier.contains(Modifier::REVERSED))
            .count();
        assert_eq!(reversed, 2, "{mode:?}");
        // A warning's line is bold from its mark on, and a decision's
        // is not.
        let text = scene::text(&buffer);
        let row_of =
            |needle: &str| text.lines().position(|line| line.contains(needle)).unwrap() as u16;
        let bold_at = |row: u16, needle: &str| {
            let line: String = (0..WIDTH)
                .map(|x| buffer[(x, row)].symbol().to_owned())
                .collect();
            let column = line
                .find(needle)
                .map(|at| line[..at].chars().count())
                .unwrap() as u16;
            buffer[(column, row)]
                .style()
                .add_modifier
                .contains(Modifier::BOLD)
        };
        assert!(bold_at(row_of("WARNING"), "WARNING"), "{mode:?}");
        assert!(bold_at(row_of("VIOLATION"), "VIOLATION"), "{mode:?}");
        assert!(!bold_at(row_of(" notice "), "notice"), "{mode:?}");
        // The pane with the focus has the mark in its title.
        let mark = Theme::new(mode).focus_mark();
        let marked: Vec<&str> = ["cluster", "queues", "events"]
            .into_iter()
            .filter(|title| text.contains(&format!(" {mark} {title}")))
            .collect();
        assert_eq!(marked, ["events"], "{mode:?}");
    }
}

/// After 300 frames from a `SimFeed`, `[` and `]` move through the
/// history, and the screen at each frame is a fresh drawing of the
/// frame the history has stored — and, pane for pane, the screen that
/// was drawn when that frame was the latest.
#[test]
fn going_back_in_history_shows_the_frames_as_they_were() {
    const FRAMES: usize = 300;
    let feed = SimFeed::new(sim::scenario(17, 10))
        .unwrap()
        .speed(Speed::Max);
    let opts = AppOptions {
        poll_budget: PollBudget::events(1_000_000),
        ..AppOptions::default()
    };
    let mut app = App::new(Box::new(feed), opts);
    // The panes of every frame as it was drawn when it was the
    // latest: the screen without the two rows of the status bar.
    let panes = |text: &str| -> String {
        text.lines()
            .take(usize::from(HEIGHT) - 2)
            .collect::<Vec<_>>()
            .join("\n")
    };
    let mut live: Vec<String> = Vec::new();
    while live.len() < FRAMES {
        if app.poll_source() {
            live.push(panes(&screen(&mut app)));
        }
    }
    assert_eq!(app.history().len(), FRAMES);
    assert_eq!(app.state.history, (0, FRAMES));
    assert!(app.state.following());
    let distinct: BTreeSet<&String> = live.iter().collect();
    assert!(
        distinct.len() > 100,
        "only {} different screens",
        distinct.len()
    );

    // The frame at `index` is on show, and its screen is the stored
    // frame's, drawn afresh.
    let check = |app: &mut App, index: usize| {
        assert_eq!(app.state.history_index, Some(index));
        let shown = screen_of(app, WIDTH, HEIGHT);
        assert!(app.frame().same_view(&app.history().get(index).unwrap()));
        let stored = app.history().get(index).expect("the history has the frame");
        let mut state = app.state.clone();
        let area = Rect::new(0, 0, WIDTH, HEIGHT);
        let mut fresh = Buffer::empty(area);
        draw(area, &mut fresh, &mut state, app.layout(), &stored);
        assert_eq!(shown, fresh, "frame {index}");
        let text = scene::text(&shown);
        assert_eq!(
            panes(&text),
            live[index],
            "frame {index} is not as it was drawn live"
        );
        assert!(
            text.contains(&format!("history {} of {FRAMES}", index + 1)),
            "{text}"
        );
    };

    // Back one at a time, then forward again.
    let mut index = FRAMES - 1;
    for _ in 0..5 {
        keys(&mut app, &[Key::Char('[')]);
        index -= 1;
        check(&mut app, index);
    }
    for _ in 0..3 {
        keys(&mut app, &[Key::Char(']')]);
        index += 1;
        check(&mut app, index);
    }
    // In jumps of sixty; and at random, back and forth.
    keys(&mut app, &[Key::Char('{')]);
    index -= 60;
    check(&mut app, index);
    keys(&mut app, &[Key::Char('{'), Key::Char('{')]);
    index -= 120;
    check(&mut app, index);
    keys(&mut app, &[Key::Char('}')]);
    index += 60;
    check(&mut app, index);
    let mut rng = Rng::new(Seed(300));
    for _ in 0..40 {
        let steps = 1 + rng.below(25) as usize;
        let back = rng.chance(1, 2);
        for _ in 0..steps {
            let (key, to) = if back {
                ('[', index.saturating_sub(1))
            } else {
                (']', (index + 1).min(FRAMES - 2))
            };
            // Stopping short of the latest frame, which is followed.
            if to == index && !back {
                break;
            }
            keys(&mut app, &[Key::Char(key)]);
            index = to;
        }
        check(&mut app, index);
    }
    // At the oldest frame, back goes no further, and says so.
    keys(&mut app, &[Key::Char('{'); 6]);
    check(&mut app, 0);
    assert!(scene::text(&screen_of(&mut app, WIDTH, HEIGHT)).contains("the oldest frame"));

    // Forward past the latest frame: it is followed again, and the
    // screen is the latest's.
    keys(&mut app, &[Key::Char('}'); 5]);
    assert!(app.state.following());
    assert_eq!(panes(&screen(&mut app)), live[FRAMES - 1]);
    assert!(screen(&mut app).contains("following"));
    // Held with f, new frames do not move the screen; f again does.
    keys(&mut app, &[Key::Char('f')]);
    assert_eq!(app.state.history_index, Some(FRAMES - 1));
    let held = panes(&screen(&mut app));
    while !app.poll_source() {}
    assert_eq!(app.history().len(), FRAMES + 1);
    assert_eq!(panes(&screen(&mut app)), held);
    keys(&mut app, &[Key::Char('f')]);
    assert!(app.state.following());
    assert_ne!(
        app.frame().time_ms,
        app.history().get(FRAMES - 1).unwrap().time_ms
    );
}

/// `e` writes the frame, and the selected workload's placement, to
/// files with the time in their names.
#[test]
fn an_export_writes_the_frame_and_the_selected_placement() {
    let two = nvl72_two();
    let mut app = sim_app(&two);
    let dir = std::env::temp_dir().join(format!("topsched-viz-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Nothing selected: the frame alone.
    let written = app.export(&dir, "20261224-101502").unwrap();
    assert_eq!(written, [dir.join("topsched-frame-20261224-101502.json")]);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&written[0]).unwrap()).unwrap();
    assert_eq!(json["schema"], "topsched.viz.frame/v1");
    assert_eq!(json["zoom"]["kind"], "cluster");

    // A workload selected: its placement too. The same second again:
    // another name, and nothing is overwritten.
    let job = scene::job_of(&two.input, 0);
    app.state.selection = Some(job.clone());
    keys(&mut app, &[Key::Right, Key::Enter]);
    let written = app.export(&dir, "20261224-101502").unwrap();
    assert_eq!(
        written,
        [
            dir.join("topsched-frame-20261224-101502-2.json"),
            dir.join(format!("topsched-placement-{job}-20261224-101502.svg")),
        ]
    );
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&written[0]).unwrap()).unwrap();
    assert_eq!(json["zoom"]["kind"], "domain");
    let svg = std::fs::read_to_string(&written[1]).unwrap();
    assert!(svg.starts_with("<svg ") && svg.contains(&format!("placement of {job}")));
    // A workload that only waits has no placement to draw.
    app.state.selection = Some("wait-00".parse().unwrap());
    assert_eq!(app.export(&dir, "20261224-101503").unwrap().len(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What a key cannot do alone: the cursor on the layout, the zooms,
/// picking a workload, searching, and telling the source.
#[test]
fn effects_move_the_cursor_zoom_pick_and_tell_the_source() {
    let two = nvl72_two();
    let source = Scripted::new(
        two.topology.clone(),
        vec![two.input.clone()],
        scene::simulation(),
    );
    let told = source.told.clone();
    let mut app = App::new(Box::new(source), AppOptions::default());
    assert!(app.poll_source());
    let _ = screen(&mut app);

    // The cursor: onto the first cell, then cell by cell; at the edge
    // it stays.
    assert_eq!(app.state.cluster.cursor, None);
    keys(&mut app, &[Key::Right]);
    let first = app.state.cluster.cursor.expect("the first cell");
    assert!(matches!(first, CellTarget::NvlinkDomain(_)));
    keys(&mut app, &[Key::Left]);
    assert_eq!(
        app.state.cluster.cursor,
        Some(first),
        "nothing is to the left of the first"
    );
    keys(&mut app, &[Key::Right, Key::Left]);
    assert_eq!(app.state.cluster.cursor, Some(first));
    keys(
        &mut app,
        &[
            Key::Char('l'),
            Key::Char('h'),
            Key::Char('j'),
            Key::Char('k'),
        ],
    );
    assert_eq!(app.state.cluster.cursor, Some(first), "hjkl are the arrows");

    // Zooming in and out takes the cursor along, there and back.
    keys(&mut app, &[Key::Right, Key::Right]);
    let CellTarget::NvlinkDomain(rack) = app.state.cluster.cursor.unwrap() else {
        panic!("an NVLink domain");
    };
    keys(&mut app, &[Key::Enter]);
    let block = two.layout.block_of_nvlink_domain(rack).unwrap();
    assert_eq!(app.state.cluster.zoom, Zoom::Domain(block));
    let CellTarget::Gpu(gpu) = app.state.cluster.cursor.expect("a GPU of the rack") else {
        panic!("a GPU");
    };
    assert_eq!(two.frame.gpu_detail(gpu).unwrap().nvlink_domain, rack);
    keys(&mut app, &[Key::Char('z')]);
    let node = two.frame.gpu_detail(gpu).unwrap().node;
    assert_eq!(app.state.cluster.zoom, Zoom::Node(node));
    assert_eq!(app.state.cluster.cursor, Some(CellTarget::Gpu(gpu)));
    // At a node, Enter picks the workload under the cursor.
    keys(&mut app, &[Key::Enter]);
    let holder = two.frame.gpu_detail(gpu).unwrap().workload;
    assert_eq!(app.state.cluster.zoom, Zoom::Node(node));
    assert_eq!(app.state.selection, holder);
    keys(&mut app, &[Key::Backspace]);
    assert_eq!(app.state.cluster.zoom, Zoom::Domain(block));
    assert_eq!(app.state.cluster.cursor, Some(CellTarget::Gpu(gpu)));
    keys(&mut app, &[Key::Char('Z')]);
    assert_eq!(app.state.cluster.zoom, Zoom::Cluster);
    assert_eq!(
        app.state.cluster.cursor,
        Some(CellTarget::NvlinkDomain(rack))
    );
    keys(&mut app, &[Key::Backspace]);
    assert_eq!(app.state.cluster.zoom, Zoom::Cluster);
    assert!(screen(&mut app).contains("this is the whole cluster"));

    // w picks; Esc clears.
    keys(&mut app, &[Key::Esc, Key::Enter, Key::Char('w')]);
    let under = app.state.cluster.cursor.and_then(|target| match target {
        CellTarget::Gpu(gpu) => two.frame.gpu_detail(gpu).unwrap().workload,
        _ => None,
    });
    assert_eq!(app.state.selection, under);
    keys(&mut app, &[Key::Esc]);
    assert_eq!(app.state.selection, None);

    // A search: by a whole ID, by a part that is one workload's, by a
    // part that is several's, by nothing there is.
    let search = |app: &mut App, text: &str| {
        keys(app, &[Key::Esc, Key::Char('/')]);
        typed(app, text);
        keys(app, &[Key::Enter]);
        app.state
            .selection
            .clone()
            .map(|workload| workload.to_string())
    };
    assert_eq!(search(&mut app, "wait-07").as_deref(), Some("wait-07"));
    assert_eq!(search(&mut app, "it-11").as_deref(), Some("wait-11"));
    assert_eq!(search(&mut app, "wait-"), None);
    assert!(screen(&mut app).contains("12 workloads have 'wait-' in their IDs"));
    assert_eq!(search(&mut app, "nobody"), None);
    assert!(screen(&mut app).contains("no workload on show has 'nobody'"));

    // The source is told what the keys say, in order.
    keys(
        &mut app,
        &[
            Key::Char(' '),
            Key::Char(' '),
            Key::Char('n'),
            Key::Char('N'),
            Key::Char('+'),
            Key::Char('-'),
            Key::Char('-'),
        ],
    );
    use topsched_viz::model::{ControlCmd, StepKind};
    assert_eq!(
        *told.lock().unwrap(),
        [
            ControlCmd::Pause,
            ControlCmd::Resume,
            ControlCmd::Step(StepKind::Event),
            ControlCmd::Step(StepKind::Cycle),
            ControlCmd::SetSpeed(Speed::PerSecond(120_000)),
            ControlCmd::SetSpeed(Speed::PerSecond(60_000)),
            ControlCmd::SetSpeed(Speed::PerSecond(30_000)),
        ]
    );
    assert!(screen(&mut app).contains("speed 30x"));
    // And q leaves.
    assert!(app.key(Key::Char('q')).unwrap());
}
