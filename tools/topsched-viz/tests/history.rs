//! The history: every frame comes back as it was shown, the cap is
//! kept, a moment is found by its time — and a day of a large
//! cluster, a frame a second, fits.

#[path = "../benches/support/cluster.rs"]
mod cluster;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use topsched_testkit::gen::allocation_of;
use topsched_testkit::{Rng, Seed};
use topsched_viz::model::{
    CellState, EventKind, EventRow, Frame, FrameInput, History, JobSlots, Layout, PendingRow,
    QueueRow, DEFAULT_CAP_BYTES, DEFAULT_KEYFRAME_EVERY,
};
use topsched_viz::topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_viz::topsched_core::model::health::{
    ComponentRef, HealthRecord, HealthState, RiskScore,
};
use topsched_viz::topsched_core::model::ids::{AllocationId, GpuId, Revision, Timestamp};
use topsched_viz::topsched_core::topology::Topology;

/// A cluster that changes at random from frame to frame: jobs come,
/// move on and go, GPUs fail and are repaired, workloads queue up,
/// things happen — and sometimes nothing does.
struct Walk {
    topology: Arc<Topology>,
    layout: Layout,
    slots: JobSlots,
    rng: Rng,
    input: FrameInput,
    allocations: BTreeMap<AllocationId, Allocation>,
    health: BTreeMap<ComponentRef, HealthRecord>,
    held: Vec<bool>,
    jobs: u64,
}

impl Walk {
    fn new(seed: u64) -> Self {
        let topology = cluster::hgx(1);
        let mut input = FrameInput::new(topology.clone());
        input.health = Some(BTreeMap::new());
        Self {
            layout: Layout::new(topology.clone()),
            slots: JobSlots::new(),
            rng: Rng::new(Seed(seed)),
            held: vec![false; topology.gpu_count()],
            input,
            allocations: BTreeMap::new(),
            health: BTreeMap::new(),
            topology,
            jobs: 0,
        }
    }

    fn event(&mut self, text: String) {
        let kind = *self
            .rng
            .pick(&[
                EventKind::Decision,
                EventKind::Signal,
                EventKind::Fault,
                EventKind::Note,
            ])
            .unwrap();
        self.input.push_event(EventRow {
            time_ms: self.input.time_ms,
            kind,
            workload: None,
            text,
        });
    }

    /// The next frame: with one chance in eight the same as the last
    /// but for nothing at all.
    fn next(&mut self) -> Frame {
        if self.rng.chance(1, 8) {
            return Frame::build(&self.layout, &self.input, &mut self.slots);
        }
        self.input.time_ms += self.rng.below(2_000);
        if self.rng.chance(1, 2) {
            self.input.revision = Revision::new(self.input.revision.get() + 1);
        }
        for _ in 0..self.rng.below(4) {
            match self.rng.below(10) {
                // A job starts, on a few free GPUs.
                0..=3 => {
                    let wanted = 1 + self.rng.below(8) as usize;
                    let from = self.rng.below(self.held.len() as u64) as usize;
                    let gpus: Vec<GpuId> = (from..self.held.len())
                        .filter(|gpu| !self.held[*gpu])
                        .take(wanted)
                        .map(|gpu| GpuId::new(gpu as u32))
                        .collect();
                    if gpus.is_empty() {
                        continue;
                    }
                    self.jobs += 1;
                    let id: AllocationId = format!("alloc-{:05}", self.jobs).parse().unwrap();
                    let workload = format!("job-{:05}", self.jobs).parse().unwrap();
                    let state = *self
                        .rng
                        .pick(&[
                            AllocationState::Committed,
                            AllocationState::Bound,
                            AllocationState::Running,
                        ])
                        .unwrap();
                    let allocation =
                        allocation_of(&self.topology, id.clone(), workload, &gpus, state).unwrap();
                    for gpu in &gpus {
                        self.held[gpu.get() as usize] = true;
                    }
                    self.allocations.insert(id, allocation);
                    self.event(format!("job {} starts on {} GPUs", self.jobs, gpus.len()));
                }
                // A job moves on, or goes.
                4..=6 => {
                    let ids: Vec<AllocationId> = self.allocations.keys().cloned().collect();
                    let Some(id) = self.rng.pick(&ids).cloned() else {
                        continue;
                    };
                    let had = self.allocations.remove(&id).unwrap();
                    let next = match had.state() {
                        AllocationState::Committed | AllocationState::FabricReady => {
                            Some(AllocationState::Bound)
                        }
                        AllocationState::Bound => Some(AllocationState::Running),
                        AllocationState::Running => Some(AllocationState::Releasing),
                        _ => None,
                    };
                    match next {
                        Some(state) => {
                            let moved = allocation_of(
                                &self.topology,
                                id.clone(),
                                had.workload().clone(),
                                &had.rank_gpus(),
                                state,
                            )
                            .unwrap();
                            self.allocations.insert(id, moved);
                        }
                        None => {
                            for gpu in had.rank_gpus() {
                                self.held[gpu.get() as usize] = false;
                            }
                            self.event(format!("{} is gone", had.workload()));
                        }
                    }
                }
                // A GPU or a node fails, or is repaired.
                7 => {
                    let gpu = GpuId::new(self.rng.below(self.held.len() as u64) as u32);
                    let component = if self.rng.chance(1, 4) {
                        ComponentRef::Node(self.topology.gpu(gpu).unwrap().node)
                    } else {
                        ComponentRef::Gpu(gpu)
                    };
                    if self.health.remove(&component).is_none() {
                        let state = *self.rng.pick(&HealthState::ALL).unwrap();
                        let record = HealthRecord::new(
                            component,
                            state,
                            RiskScore::MAX,
                            vec!["walk".to_owned()],
                            Timestamp::UNIX_EPOCH,
                        );
                        self.health.insert(component, record);
                        self.event(format!("{component:?} is {state:?}"));
                    }
                }
                // The queue of those that wait changes.
                8 => {
                    let rows = &mut self.input.pending;
                    match self.rng.below(3) {
                        0 if !rows.is_empty() => {
                            let place = self.rng.below(rows.len() as u64) as usize;
                            rows.remove(place);
                        }
                        1 if !rows.is_empty() => {
                            let place = self.rng.below(rows.len() as u64) as usize;
                            rows[place].waited_ms += 1_000;
                        }
                        _ => rows.push(PendingRow {
                            workload: format!("wait-{}", self.jobs).parse().unwrap(),
                            queue: "research".parse().unwrap(),
                            class: "normal".parse().unwrap(),
                            gpus: 1 + self.rng.below(64) as u32,
                            waited_ms: self.rng.below(100_000),
                            top_reason: None,
                        }),
                    }
                    self.input.queues = vec![QueueRow {
                        queue: "research".parse().unwrap(),
                        pending: self.input.pending.len() as u32,
                        running: self.allocations.len() as u32,
                        standing_bp: self.rng.below(20_000) as u32,
                    }];
                }
                // The health is known, or is not; or the event log
                // starts afresh, as after a seek; or a great many
                // things happen at once.
                _ => match self.rng.below(12) {
                    0 => self.input.health = None,
                    1 => self.input.recent.clear(),
                    2 => {
                        for n in 0..self.rng.below(700) {
                            self.event(format!("burst {n}"));
                        }
                    }
                    _ => self.input.summary.fragmentation_bp = Some(self.rng.below(10_000) as u32),
                },
            }
        }
        if self.input.health.is_some() || self.rng.chance(1, 3) {
            self.input.health = Some(self.health.clone());
        }
        self.input.allocations = Arc::new(self.allocations.clone());
        self.input.summary.gpus_running = self.held.iter().filter(|held| **held).count() as u32;
        self.input.summary.pending = self.input.pending.len() as u32;
        Frame::build(&self.layout, &self.input, &mut self.slots)
    }
}

/// Whether `got` shows exactly what `pushed` showed: by the frame's
/// own comparison, and by what the two are written out as.
fn exact(got: &Frame, pushed: &Frame) -> bool {
    got.same_view(pushed)
        && serde_json::to_string(got).unwrap() == serde_json::to_string(pushed).unwrap()
}

/// The measurement the crate is held to: over 10 000 pushes with
/// random changes, `get(i)` returns the exact frame that was pushed,
/// for 100 % of them.
#[test]
fn every_frame_comes_back_as_it_was_pushed_over_ten_thousand_pushes() {
    const PUSHES: usize = 10_000;
    let mut walk = Walk::new(1);
    let mut history = History::default();
    assert_eq!(
        (history.keyframe_every, history.cap_bytes),
        (DEFAULT_KEYFRAME_EVERY, DEFAULT_CAP_BYTES)
    );
    let mut pushed: Vec<Frame> = Vec::with_capacity(PUSHES);
    for place in 0..PUSHES {
        let frame = walk.next();
        assert_eq!(history.push(frame.clone()), place);
        pushed.push(frame);
        // Now and then, while it grows: the latest, and one at random.
        if place % 97 == 0 {
            let at = walk.rng.below(place as u64 + 1) as usize;
            assert!(
                exact(&history.get(at).unwrap(), &pushed[at]),
                "frame {at} of {place}"
            );
            assert!(exact(&history.get(place).unwrap(), &pushed[place]));
        }
    }
    assert_eq!(
        (history.len(), history.first_index(), history.end_index()),
        (PUSHES, 0, PUSHES)
    );
    assert_eq!(history.frames_dropped(), 0);
    assert_eq!(history.keyframes(), PUSHES.div_ceil(60));
    assert!(history.get(PUSHES).is_none());
    // The latest is at hand without rebuilding it; of what was behind
    // it the history has let go.
    let latest = history.latest().unwrap();
    assert!(latest.is_detached() && latest.same_view(&pushed[PUSHES - 1]));
    assert!(!pushed[PUSHES - 1].is_detached());

    let mut same = 0;
    let (mut changed, mut unchanged) = (0, 0);
    for (place, frame) in pushed.iter().enumerate() {
        let got = history.get(place).expect("every frame is kept");
        assert!(
            exact(&got, frame),
            "frame {place} came back other than it was pushed"
        );
        assert_eq!(history.time_of(place), Some(frame.time_ms));
        // What comes back is what was shown, and nothing behind it.
        assert!(got.is_detached());
        assert!(Arc::ptr_eq(got.topology(), frame.topology()));
        same += 1;
        if place > 0 {
            if frame.same_view(&pushed[place - 1]) {
                unchanged += 1;
            } else {
                changed += 1;
            }
        }
    }
    let states = pushed.iter().fold([0_u64; 8], |mut seen, frame| {
        let counts = frame.counts();
        for (total, count) in seen.iter_mut().zip([
            counts.free,
            counts.free_avoid,
            counts.down,
            counts.reserved,
            counts.committing,
            counts.running,
            counts.spare,
            counts.releasing,
        ]) {
            *total += u64::from(count);
        }
        seen
    });
    println!(
        "{same} of {PUSHES} frames came back exactly as pushed ({changed} changed from the one \
         before, {unchanged} did not); {} keyframes, {} bytes by the history's count",
        history.keyframes(),
        history.size_estimate()
    );
    assert_eq!(same, PUSHES, "100 % of the frames");
    // The frames were worth telling apart.
    assert!(
        changed > 8_000 && unchanged > 500,
        "{changed} changed, {unchanged} not"
    );
    assert!(
        states[0] > 0 && states[1] > 0 && states[2] > 0,
        "{states:?}"
    );
    assert!(
        states[4] > 0 && states[5] > 0 && states[7] > 0,
        "{states:?}"
    );
    assert!(pushed.iter().any(|frame| frame.recent.len() == 500));
    assert!(pushed.iter().any(|frame| !frame.health_known));
}

#[test]
fn frames_come_back_whatever_the_distance_between_keyframes() {
    for every in [0, 1, 2, 7, 500] {
        let mut walk = Walk::new(u64::from(every) + 10);
        let mut history = History::new(every, DEFAULT_CAP_BYTES);
        let pushed: Vec<Frame> = (0..400).map(|_| walk.next()).collect();
        for frame in &pushed {
            history.push(frame.clone());
        }
        assert_eq!(
            history.keyframes(),
            400_usize.div_ceil(every.max(1) as usize)
        );
        for (place, frame) in pushed.iter().enumerate() {
            assert!(
                exact(&history.get(place).unwrap(), frame),
                "every {every}: frame {place}"
            );
        }
        // Fewer keyframes weigh less.
        if every == 500 {
            let mut each = History::new(1, DEFAULT_CAP_BYTES);
            pushed.iter().for_each(|frame| {
                each.push(frame.clone());
            });
            assert!(history.size_estimate() < each.size_estimate() / 2);
        }
        history.clear();
        assert!(history.is_empty() && history.get(0).is_none());
        assert_eq!(
            history.push(pushed[5].clone()),
            0,
            "cleared, it starts again"
        );
    }
}

/// A frame of another cluster is kept whole: nothing of the frame
/// before says anything about it.
#[test]
fn a_frame_of_another_cluster_starts_afresh() {
    let mut walk = Walk::new(3);
    let mut history = History::default();
    let mut pushed: Vec<Frame> = (0..20).map(|_| walk.next()).collect();
    let (rack, _) = topsched_testkit::fixtures::one_nvl72_rack();
    let rack = Arc::new(rack);
    let layout = Layout::new(rack.clone());
    for time in 0..5 {
        let mut input = FrameInput::new(rack.clone());
        input.time_ms = 1_000_000 + time;
        pushed.push(Frame::build(&layout, &input, &mut JobSlots::new()));
    }
    pushed.extend((0..20).map(|_| walk.next()));
    for frame in &pushed {
        history.push(frame.clone());
    }
    // One for the start, one for the rack, one for the way back.
    assert_eq!(history.keyframes(), 3);
    for (place, frame) in pushed.iter().enumerate() {
        let got = history.get(place).unwrap();
        assert!(exact(&got, frame), "frame {place}");
        assert_eq!(got.cells.len(), frame.topology().gpu_count());
        assert!(Arc::ptr_eq(got.topology(), frame.topology()));
    }
}

#[test]
fn the_cap_is_enforced_and_the_oldest_frames_go() {
    const CAP: usize = 256 * 1024;
    let mut walk = Walk::new(2);
    let mut history = History::new(20, CAP);
    let mut pushed: Vec<Frame> = Vec::new();
    let (mut most, mut checked, mut over) = (0, 0_u64, 0_u64);
    for place in 0..3_000 {
        let frame = walk.next();
        assert_eq!(history.push(frame.clone()), place, "indices are for good");
        pushed.push(frame);

        // Under the cap after every push, unless the newest keyframe
        // and what hangs on it are all that is left; what is kept is
        // the latest frames, without a hole; and what went is gone.
        let weight = history.size_estimate();
        assert!(
            weight <= CAP || history.keyframes() == 1,
            "{weight} bytes in {} keyframes at push {place}",
            history.keyframes()
        );
        most = most.max(weight);
        over += u64::from(weight > CAP);
        let first = history.first_index();
        assert_eq!(history.end_index(), place + 1);
        assert_eq!(history.len(), place + 1 - first);
        assert_eq!(history.frames_dropped(), first as u64);
        if first > 0 {
            assert!(history.get(first - 1).is_none() && history.time_of(first - 1).is_none());
        }
        // Whole keyframes go: what is kept starts at one.
        assert_eq!(first % 20, 0);
        // What is kept comes back exactly, the oldest too.
        if place % 149 == 0 {
            for (at, frame) in pushed.iter().enumerate().skip(first) {
                assert!(
                    exact(&history.get(at).unwrap(), frame),
                    "frame {at} at {place}"
                );
                checked += 1;
            }
        }
    }
    println!(
        "a cap of {CAP} bytes: at most {most} held; {} of 3000 frames kept in {} keyframes, {} \
         dropped; {checked} looked at",
        history.len(),
        history.keyframes(),
        history.frames_dropped()
    );
    assert!(most > CAP / 2, "the cap was what held it");
    assert!(
        over < 30,
        "{over} pushes left it over its cap with one keyframe"
    );
    assert!(history.frames_dropped() > 2_000 && history.len() >= 20);
    assert!(history.keyframes() >= 2);

    // The newest keyframe is never dropped, however small the cap.
    history.cap_bytes = 1;
    history.push(walk.next());
    assert_eq!(history.keyframes(), 1);
    assert!((1..=20).contains(&history.len()));
    let last = history.end_index() - 1;
    assert!(history
        .get(last)
        .unwrap()
        .same_view(history.latest().unwrap()));
    // A cap that is raised holds from the next push on.
    history.cap_bytes = DEFAULT_CAP_BYTES;
    let before = history.first_index();
    for _ in 0..200 {
        history.push(walk.next());
    }
    assert_eq!(history.first_index(), before);
}

/// The history counts what it holds itself, from its cells, its
/// changes and its rows.
#[test]
fn the_weight_is_counted_from_cells_and_rows() {
    let topology = cluster::hgx(4);
    let layout = Layout::new(topology.clone());
    let gpus = topology.gpu_count();
    let build = |input: &FrameInput| Frame::build(&layout, input, &mut JobSlots::new());
    let mut input = FrameInput::new(topology.clone());

    // An empty cluster: a keyframe is two bytes a cell, and the frame
    // kept to compare the next with is eight.
    let mut history = History::new(1_000, DEFAULT_CAP_BYTES);
    history.push(build(&input));
    let one = history.size_estimate();
    let cells = gpus * (2 + std::mem::size_of::<CellState>());
    assert!(
        (cells..cells + 64 * 1024).contains(&one),
        "{one} bytes for {gpus} GPUs"
    );

    // Frames that differ by the time alone weigh next to nothing.
    for second in 1..=100 {
        input.time_ms = second * 1_000;
        history.push(build(&input));
    }
    let hundred = history.size_estimate() - one;
    assert!(hundred < 100 * 64, "{hundred} bytes for 100 ticks");

    // An event weighs its text, once: the keyframes that follow do
    // not each hold the log again.
    let before = history.size_estimate();
    let text = "x".repeat(10_000);
    input.push_event(EventRow {
        time_ms: 0,
        kind: EventKind::Note,
        workload: None,
        text,
    });
    history.push(build(&input));
    // In the log, and in the frame kept to compare the next with.
    let with_event = history.size_estimate() - before;
    assert!(
        (20_000..21_000).contains(&with_event),
        "{with_event} bytes for the event"
    );
    let mut each = History::new(1, DEFAULT_CAP_BYTES);
    for second in 0..50 {
        input.time_ms = second;
        each.push(build(&input));
    }
    // Fifty keyframes of an event of 10 000 bytes: the event once in
    // the log and once in the latest frame, and not fifty times.
    let fifty = each.size_estimate();
    let cells_only = 50 * gpus * 2 + gpus * std::mem::size_of::<CellState>();
    assert!(fifty < cells_only + 20_000 + 64 * 1024, "{fifty} bytes");

    // A cell that changes weighs a change; a rank that runs, four
    // bytes more in a keyframe.
    let mut history = History::new(1_000, DEFAULT_CAP_BYTES);
    history.push(build(&input));
    let before = history.size_estimate();
    let all: Vec<GpuId> = (0..gpus as u32).map(GpuId::new).collect();
    let id: AllocationId = "alloc-all".parse().unwrap();
    let job = allocation_of(
        &topology,
        id.clone(),
        "all".parse().unwrap(),
        &all,
        AllocationState::Running,
    )
    .unwrap();
    input.allocations = Arc::new([(id, job)].into());
    history.push(build(&input));
    let changed = history.size_estimate() - before;
    assert!(
        changed >= gpus * 16,
        "{changed} bytes for {gpus} cells that changed"
    );
    let mut keyed = History::new(1, DEFAULT_CAP_BYTES);
    keyed.push(build(&input));
    assert!(keyed.size_estimate() >= gpus * (2 + 4 + std::mem::size_of::<CellState>()));
}

#[test]
fn a_moment_is_found_by_its_time() {
    let mut walk = Walk::new(5);
    let mut history = History::new(30, DEFAULT_CAP_BYTES);
    assert_eq!(history.index_at(0), None);
    let pushed: Vec<Frame> = (0..2_000).map(|_| walk.next()).collect();
    for frame in &pushed {
        history.push(frame.clone());
    }
    let times: Vec<u64> = pushed.iter().map(|frame| frame.time_ms).collect();
    assert!(times.windows(2).all(|pair| pair[0] <= pair[1]));
    assert!(
        times.windows(2).any(|pair| pair[0] == pair[1]),
        "some frames share a time"
    );
    let latest_at = |time: u64, from: usize| {
        times
            .iter()
            .enumerate()
            .skip(from)
            .filter(|(_, at)| **at <= time)
            .map(|(place, _)| place)
            .next_back()
    };

    // At random times, and at the time of every frame, the latest
    // frame at or before it: the one that was on show then.
    let end = *times.last().unwrap();
    let mut rng = Rng::new(Seed(8));
    let mut found = 0;
    for query in 0..4_000_usize {
        let time = match query {
            0..2_000 => times[query],
            _ => rng.below(end + 5_000),
        };
        let index = history.index_at(time);
        assert_eq!(index, latest_at(time, 0), "at {time} ms");
        if let Some(index) = index {
            assert!(history.time_of(index).unwrap() <= time);
            assert!(history.time_of(index + 1).is_none_or(|next| next > time));
            assert_eq!(history.get(index).unwrap().time_ms, times[index]);
            found += 1;
        }
    }
    assert!(found > 3_900);
    // Before the first frame there is none; after the last, the last.
    let first_time = times[0];
    if first_time > 0 {
        assert_eq!(history.index_at(first_time - 1), None);
    }
    assert_eq!(history.index_at(u64::MAX), Some(1_999));

    // Of what the cap has dropped, nothing is found.
    let mut capped = History::new(30, 64 * 1024);
    for frame in &pushed {
        capped.push(frame.clone());
    }
    let first = capped.first_index();
    assert!(first > 0);
    for _ in 0..500 {
        let time = rng.below(end + 5_000);
        assert_eq!(
            capped.index_at(time),
            latest_at(time, first),
            "at {time} ms"
        );
    }
    assert_eq!(
        capped.index_at(times[first] - 1).filter(|at| *at < first),
        None
    );

    // Times that go back, as when a replay is sought back while it is
    // recorded: the last pushed of those at or before the time.
    let mut back = History::default();
    let topology = cluster::hgx(1);
    let layout = Layout::new(topology.clone());
    let order = [10_u64, 20, 30, 40, 15, 25, 35, 5, 50];
    for time in order {
        let mut input = FrameInput::new(topology.clone());
        input.time_ms = time;
        back.push(Frame::build(&layout, &input, &mut JobSlots::new()));
    }
    for (time, expected) in [
        (4, None),
        (5, Some(7)),
        (12, Some(7)),
        (17, Some(7)),
        (26, Some(7)),
    ] {
        assert_eq!(back.index_at(time), expected, "at {time}");
    }
    assert_eq!(back.index_at(49), Some(7));
    assert_eq!(back.index_at(50), Some(8));
    let mut forward = History::default();
    for time in [10_u64, 20, 30] {
        let mut input = FrameInput::new(topology.clone());
        input.time_ms = time;
        forward.push(Frame::build(&layout, &input, &mut JobSlots::new()));
    }
    assert_eq!((forward.index_at(9), forward.index_at(25)), (None, Some(1)));
}

// ---------------------------------------------------------------------
// A day
// ---------------------------------------------------------------------

/// The limit the average push is held to on the benchmark's cluster,
/// in a release build.
const PUSH_LIMIT: Duration = Duration::from_millis(1);

/// The measurement the crate is held to: a day of frames a second
/// apart on the 20 480-GPU, 2 000-allocation benchmark stays under
/// 256 MiB, with a push averaging under 1 ms, in release mode:
/// `cargo test --release -p topsched-viz --test history`.
///
/// The whole day is kept: the cap is never what holds the history
/// under 256 MiB, and no frame is dropped. A debug build goes through
/// ten minutes of the same day and checks what comes back, and its
/// times, which say nothing, are only printed.
#[test]
fn a_day_of_frames_a_second_apart_stays_under_its_cap_on_twenty_thousand_gpus() {
    let seconds = if cfg!(debug_assertions) {
        600
    } else {
        cluster::DAY_SECONDS
    };
    let topology = cluster::hgx(cluster::BENCH_SUS);
    let layout = Layout::new(topology.clone());
    let mut day = cluster::Day::new(&topology, cluster::BENCH_ALLOCATIONS);
    let mut slots = JobSlots::new();
    let mut history = History::default();
    assert_eq!(history.cap_bytes, 256 * 1024 * 1024);

    // Some of the frames are kept aside, to see that they come back.
    let mut rng = Rng::new(Seed(24));
    let mut aside: BTreeMap<usize, Frame> = BTreeMap::new();
    let (mut pushing, mut slowest, mut heaviest) = (Duration::ZERO, Duration::ZERO, 0);
    let mut changed = 0_u64;
    let started = Instant::now();
    for second in 0..seconds {
        let frame = Frame::build(&layout, day.next(), &mut slots);
        if history
            .latest()
            .is_some_and(|last| last.cells != frame.cells)
        {
            changed += 1;
        }
        if rng.chance(40, seconds) || second + 1 == seconds {
            aside.insert(second as usize, frame.clone());
        }
        let begun = Instant::now();
        let index = history.push(frame);
        let took = begun.elapsed();
        pushing += took;
        slowest = slowest.max(took);
        assert_eq!(index as u64, second);
        if second % 600 == 0 || second + 1 == seconds {
            heaviest = heaviest.max(history.size_estimate());
        }
    }
    let average = pushing / seconds as u32;
    let weight = history.size_estimate();
    heaviest = heaviest.max(weight);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "{seconds} frames of 20 480 GPUs with 2 000 allocations ({profile}), {changed} of them \
         with cells that changed: {:.1} MiB by the history's count, {:.1} MiB at the most, of a \
         cap of 256 MiB; {} frames kept in {} keyframes, {} dropped; a push takes {average:?} on \
         average, {slowest:?} at the most; the whole run took {:?}",
        weight as f64 / 1_048_576.0,
        heaviest as f64 / 1_048_576.0,
        history.len(),
        history.keyframes(),
        history.frames_dropped(),
        started.elapsed(),
    );

    // Under the cap, with the whole day kept.
    assert!(heaviest < DEFAULT_CAP_BYTES, "{heaviest} bytes");
    assert_eq!(
        history.frames_dropped(),
        0,
        "the cap dropped frames of the day"
    );
    assert_eq!(history.len() as u64, seconds);
    assert_eq!(history.keyframes() as u64, seconds.div_ceil(60));
    assert!(changed > seconds / 8, "only {changed} frames changed");
    if cfg!(debug_assertions) {
        println!("a debug build is not held to the {PUSH_LIMIT:?} limit");
    } else {
        assert!(
            average < PUSH_LIMIT,
            "a push took {average:?} on average, and is to take under {PUSH_LIMIT:?}"
        );
    }

    // What was kept aside comes back as it was, from any part of the
    // day; and a moment of the day is found by its time.
    assert!(aside.len() > 20);
    for (index, frame) in &aside {
        let got = history.get(*index).expect("the whole day is kept");
        assert!(got.same_view(frame), "frame {index} of the day");
        assert_eq!(history.index_at(frame.time_ms + 500), Some(*index));
    }
}
