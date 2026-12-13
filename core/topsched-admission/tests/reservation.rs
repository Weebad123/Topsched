//! The reservation planner on clusters small enough to work out by hand.
//!
//! Most tests run on an HGX pod of 2 units of 2 nodes of 8 H100s: GPUs
//! 0–15 are unit 0 (nodes 0 and 1) and GPUs 16–31 unit 1 (nodes 2 and
//! 3). A unit is a Leaf-level domain; a node is its own NVLink domain.

mod common;

use common::cluster::{start_on, Cluster};
use common::{at, entry, h100_queue, ms, registry, wid, B200, H100, HOUR, MINUTE};
use topsched_admission::reservation::{release_estimate, ReservationAction, ReservationPlanner};
use topsched_admission::{AdmissionConfig, PendingEntry, QueueState, QuotaLedger};
use topsched_model::ids::{DomainId, Timestamp};
use topsched_model::reasons::ReasonCode;
use topsched_model::reservation::{Reservation, ReservationState};

const SLIP: u64 = 10 * MINUTE;

/// A cluster with workloads running on it.
struct World {
    cluster: Cluster,
    state: QueueState,
    ledger: QuotaLedger,
    config: AdmissionConfig,
}

impl World {
    fn on(cluster: Cluster) -> Self {
        let queues = registry(vec![h100_queue("a", 1, 10_000, 10_000, None)]);
        Self {
            cluster,
            state: QueueState::new(),
            ledger: QuotaLedger::new(&queues),
            config: AdmissionConfig::default(),
        }
    }

    fn new() -> Self {
        Self::on(Cluster::hgx(2, 2))
    }

    /// Runs workload `id` on `gpus` from `started_ms`, for `runtime_ms`
    /// if it says how long it runs.
    fn run(&mut self, id: &str, gpus: &[u32], started_ms: u64, runtime_ms: Option<u64>) {
        let mut waiting = entry(id, "a", ("normal", 200), gpus.len() as u32, 0);
        waiting.expected_runtime = runtime_ms.map(ms);
        start_on(
            &mut self.cluster,
            &mut self.state,
            &mut self.ledger,
            &waiting,
            gpus,
            0,
            started_ms,
        );
    }

    /// Runs one workload on each whole node, ending at the given times.
    fn fill_nodes(&mut self, ends_ms: &[u64]) {
        for (node, &end) in (0u32..).zip(ends_ms) {
            let gpus: Vec<u32> = (node * 8..node * 8 + 8).collect();
            self.run(&format!("job{node}"), &gpus, 0, Some(end));
        }
    }

    fn plan(&self, waiting: &PendingEntry, group: u32, now_ms: u64) -> ReservationAction {
        ReservationPlanner::plan(
            waiting,
            &H100,
            group,
            &self.cluster.snapshot(),
            &self.state,
            &self.cluster.reservations,
            &self.config,
            at(now_ms),
        )
    }
}

fn big(gpus: u32) -> PendingEntry {
    entry("big", "a", ("normal", 200), gpus, 0)
}

/// The domain, GPUs, expected start and expiry of a new reservation.
#[track_caller]
fn created(action: &ReservationAction) -> (DomainId, u32, u64, u64) {
    match action {
        ReservationAction::Create(new) => facts(new),
        other => panic!("expected a new reservation, got {other:?}"),
    }
}

fn facts(reservation: &Reservation) -> (DomainId, u32, u64, u64) {
    let [claim] = reservation.claims() else {
        panic!("one claim expected: {reservation:?}");
    };
    (
        claim.domain(),
        claim.gpus(),
        reservation.expected_start().as_millis(),
        reservation.expires_at().as_millis(),
    )
}

#[track_caller]
fn none(action: &ReservationAction) -> ReasonCode {
    match action {
        ReservationAction::None(reason) => reason.code,
        other => panic!("expected no reservation, got {other:?}"),
    }
}

// ---------------------------------------------------------------------
// Where and when
// ---------------------------------------------------------------------

#[test]
fn room_that_is_free_now_is_reserved_from_now_in_the_narrowest_domain() {
    let world = World::new();
    let leaves = world.cluster.leaves();
    let action = world.plan(&big(8), 8, 5_000);
    // Both units and the site have room now: the narrowest, lowest.
    assert_eq!(created(&action), (leaves[0], 8, 5_000, 5_000 + SLIP));
    let ReservationAction::Create(new) = action else {
        unreachable!()
    };
    assert_eq!(new.workload(), &wid("big"));
    assert_eq!(new.id().as_str(), "rsv-big-5000");
    assert_eq!(new.created_at(), at(5_000));
    assert_eq!(new.state(), ReservationState::Active);
    // More than a unit holds goes to the site.
    assert_eq!(
        created(&world.plan(&big(24), 8, 0)),
        (world.cluster.root(), 24, 0, SLIP)
    );
}

#[test]
fn the_earliest_start_follows_the_release_timeline() {
    // Every node is in use. Node 0 comes free after 1 h, node 1 after
    // 2 h, node 2 after 30 min and node 3 after 3 h.
    let mut world = World::new();
    world.fill_nodes(&[HOUR, 2 * HOUR, HOUR / 2, 3 * HOUR]);
    let leaves = world.cluster.leaves();
    let root = world.cluster.root();
    // One node: node 2 at 30 min. Unit 1 and the site both have it
    // then; the unit is the narrower.
    assert_eq!(
        created(&world.plan(&big(8), 8, 0)),
        (leaves[1], 8, HOUR / 2, HOUR / 2 + SLIP)
    );
    // Two nodes: unit 0 has them at 2 h, unit 1 at 3 h, and the site,
    // with nodes 2 and 0, at 1 h.
    assert_eq!(
        created(&world.plan(&big(16), 8, 0)),
        (root, 16, HOUR, HOUR + SLIP)
    );
    // Three nodes: the site at 2 h. Four: at 3 h. Five: never.
    assert_eq!(created(&world.plan(&big(24), 8, 0)).2, 2 * HOUR);
    assert_eq!(created(&world.plan(&big(32), 8, 0)).2, 3 * HOUR);
    assert_eq!(
        none(&world.plan(&big(40), 8, 0)),
        ReasonCode::InsufficientCapacity
    );
    // Planned later, the same releases are as far off as they are.
    assert_eq!(
        created(&world.plan(&big(16), 8, 45 * MINUTE)),
        (root, 16, HOUR, HOUR + SLIP)
    );
}

#[test]
fn released_gpus_count_in_whole_groups_where_they_are() {
    // On every node GPUs 0–3 are free and GPUs 4–7 in use, until 1 h,
    // 2 h, 3 h and 4 h.
    let mut world = World::new();
    for node in 0..4u32 {
        let gpus: Vec<u32> = (node * 8 + 4..node * 8 + 8).collect();
        world.run(
            &format!("half{node}"),
            &gpus,
            0,
            Some(u64::from(node + 1) * HOUR),
        );
    }
    let leaves = world.cluster.leaves();
    // Single GPUs: unit 0 has 8 free now.
    assert_eq!(created(&world.plan(&big(8), 1, 0)), (leaves[0], 8, 0, SLIP));
    // Groups of 4: the same.
    assert_eq!(created(&world.plan(&big(8), 4, 0)).2, 0);
    // A group of 8 needs a whole node: node 0 at 1 h. The 16 GPUs that
    // are free now are no use to it.
    assert_eq!(
        created(&world.plan(&big(8), 8, 0)),
        (leaves[0], 8, HOUR, HOUR + SLIP)
    );
    // Two whole nodes: unit 0 at 2 h.
    assert_eq!(
        created(&world.plan(&big(16), 8, 0)),
        (leaves[0], 16, 2 * HOUR, 2 * HOUR + SLIP)
    );
    // 12 single GPUs: unit 0 at 1 h (8 free and 4 released); the site
    // has them now.
    assert_eq!(
        created(&world.plan(&big(12), 1, 0)),
        (world.cluster.root(), 12, 0, SLIP)
    );
    // A group size of zero counts as 1.
    assert_eq!(created(&world.plan(&big(12), 0, 0)).2, 0);
}

#[test]
fn capacity_reserved_for_others_is_not_planned_with() {
    let mut world = World::new();
    let leaves = world.cluster.leaves();
    let root = world.cluster.root();
    let far = (0, 5 * HOUR, 6 * HOUR);
    // 12 of unit 0's 16 GPUs are held for another workload.
    world
        .cluster
        .reserve("r-other", "other", leaves[0], 12, far);
    assert_eq!(created(&world.plan(&big(4), 1, 0)).0, leaves[0]);
    assert_eq!(created(&world.plan(&big(5), 1, 0)).0, leaves[1]);
    // The site has 32 − 12 = 20 beyond the claim.
    assert_eq!(created(&world.plan(&big(20), 1, 0)).0, root);
    assert_eq!(
        none(&world.plan(&big(21), 1, 0)),
        ReasonCode::InsufficientCapacity
    );

    // A claim on the site counts against every domain inside it.
    let mut world = World::new();
    world.cluster.reserve("r-other", "other", root, 28, far);
    assert_eq!(created(&world.plan(&big(4), 1, 0)).0, leaves[0]);
    assert_eq!(
        none(&world.plan(&big(5), 1, 0)),
        ReasonCode::InsufficientCapacity
    );

    // A claim on a node counts in the unit around it.
    let mut world = World::new();
    let node = world.cluster.nvlinks()[0];
    world.cluster.reserve("r-other", "other", node, 8, far);
    assert_eq!(created(&world.plan(&big(8), 1, 0)).0, leaves[0]);
    assert_eq!(created(&world.plan(&big(9), 1, 0)).0, leaves[1]);

    // A reservation whose time is up claims nothing; nor does one that
    // is no longer active.
    let mut world = World::new();
    world
        .cluster
        .reserve("r-lapsed", "other", root, 30, (0, HOUR, 2 * HOUR));
    assert_eq!(
        none(&world.plan(&big(8), 1, 2 * HOUR - 1)),
        ReasonCode::InsufficientCapacity
    );
    assert_eq!(created(&world.plan(&big(8), 1, 2 * HOUR)).2, 2 * HOUR);
    world.cluster.reservations[0].cancel().unwrap();
    assert_eq!(created(&world.plan(&big(8), 1, 0)).2, 0);
}

#[test]
fn claims_delay_a_start_until_enough_has_drained_beside_them() {
    // Every node in use; they come free at 1, 2, 3 and 4 h. Another
    // workload holds a claim of 8 on unit 0.
    let mut world = World::new();
    world.fill_nodes(&[HOUR, 2 * HOUR, 3 * HOUR, 4 * HOUR]);
    let leaves = world.cluster.leaves();
    world
        .cluster
        .reserve("r-other", "other", leaves[0], 8, (0, HOUR, 9 * HOUR));
    // One node: unit 0 has 8 beyond the claim only at 2 h; unit 1 has
    // node 2 at 3 h; the site has 16 − 8 at 2 h too. Unit 0.
    assert_eq!(
        created(&world.plan(&big(8), 8, 0)),
        (leaves[0], 8, 2 * HOUR, 2 * HOUR + SLIP)
    );
    // Two nodes: unit 0 never has 16 beyond a claim of 8. Unit 1 at
    // 4 h; the site at 3 h (24 released, 8 claimed).
    assert_eq!(
        created(&world.plan(&big(16), 8, 0)),
        (world.cluster.root(), 16, 3 * HOUR, 3 * HOUR + SLIP)
    );
}

#[test]
fn only_what_a_release_really_frees_is_counted() {
    // A cluster with H100s and B200s; workloads of both run.
    let mut world = World::on(Cluster::hgx_with_b200(1, 2));
    world.run("h-job", &(0..16).collect::<Vec<_>>(), 0, Some(HOUR));
    world.run("b-job", &[16, 17, 18, 19], 0, Some(MINUTE));
    // The B200s coming free at one minute are no H100s.
    assert_eq!(created(&world.plan(&big(4), 1, 0)).2, HOUR);
    let plan_b200 = |world: &World| {
        let mut waiting = big(4);
        waiting.demand_models = common::models(&[B200]);
        ReservationPlanner::plan(
            &waiting,
            &B200,
            1,
            &world.cluster.snapshot(),
            &world.state,
            &[],
            &world.config,
            at(0),
        )
    };
    assert_eq!(created(&plan_b200(&world)).2, MINUTE);

    // A GPU that is out of service does not come back with its
    // workload: of node 0's eight, seven.
    let mut world = World::new();
    world.fill_nodes(&[HOUR, 2 * HOUR, 3 * HOUR, 4 * HOUR]);
    world.cluster.quarantine(3);
    assert_eq!(created(&world.plan(&big(7), 1, 0)).2, HOUR);
    assert_eq!(created(&world.plan(&big(8), 1, 0)).2, 2 * HOUR);
    assert_eq!(created(&world.plan(&big(8), 8, 0)).2, 2 * HOUR);

    // A running workload whose allocation the snapshot does not have
    // cannot be counted on.
    let mut world = World::new();
    world.fill_nodes(&[HOUR, 2 * HOUR, 3 * HOUR, 4 * HOUR]);
    let mut snapshot_without = world.cluster.clone();
    snapshot_without.release(&wid("job0"));
    snapshot_without.hold("stranger", &(0..8).collect::<Vec<_>>());
    let action = ReservationPlanner::plan(
        &big(8),
        &H100,
        8,
        &snapshot_without.snapshot(),
        &world.state,
        &[],
        &world.config,
        at(0),
    );
    assert_eq!(created(&action).2, 2 * HOUR);
}

// ---------------------------------------------------------------------
// Release estimates
// ---------------------------------------------------------------------

#[test]
fn release_estimates() {
    let mut world = World::new();
    world.run("timed", &[0], 1_000, Some(HOUR));
    world.run("open", &[1], 1_000, None);
    let config = AdmissionConfig::default();
    let estimate = |world: &World, id: &str, now_ms: u64| {
        release_estimate(&world.state.running()[&wid(id)], &config, at(now_ms)).as_millis()
    };
    // What it said; or four hours from its start if it said nothing.
    assert_eq!(estimate(&world, "timed", 2_000), 1_000 + HOUR);
    assert_eq!(estimate(&world, "open", 2_000), 1_000 + 4 * HOUR);
    // Still there when its time is up: one slip tolerance from now,
    // whenever it is asked.
    assert_eq!(estimate(&world, "timed", 1_000 + HOUR), 1_000 + HOUR + SLIP);
    assert_eq!(estimate(&world, "timed", 9 * HOUR), 9 * HOUR + SLIP);
    assert_eq!(estimate(&world, "open", 9 * HOUR), 9 * HOUR + SLIP);
    // Told to stop: when its checkpoint grace is up, if that is sooner.
    for id in ["timed", "open"] {
        world.state.set_preemption_pending(&wid(id), true).unwrap();
    }
    assert_eq!(estimate(&world, "open", 2_000), 2_000);
    let mut graced = world.state.running()[&wid("open")].clone();
    graced.checkpoint_grace = ms(5 * MINUTE);
    assert_eq!(
        release_estimate(&graced, &config, at(2_000)).as_millis(),
        2_000 + 5 * MINUTE
    );
    graced.checkpoint_grace = ms(9 * HOUR);
    assert_eq!(
        release_estimate(&graced, &config, at(2_000)).as_millis(),
        1_000 + 4 * HOUR
    );
    // Times too late to write down stop at the end of time.
    let never = AdmissionConfig {
        default_runtime_estimate: ms(u64::MAX),
        ..AdmissionConfig::default()
    };
    let open = world.state.running()[&wid("timed")].clone();
    let mut unknown = open.clone();
    unknown.expected_end = None;
    unknown.preemption_pending = false;
    assert_eq!(
        release_estimate(&unknown, &never, at(2_000)),
        Timestamp::from_millis(u64::MAX)
    );
    assert_eq!(
        release_estimate(&unknown, &config, at(u64::MAX)),
        Timestamp::from_millis(u64::MAX)
    );
}

#[test]
fn the_planner_uses_the_estimates() {
    let mut world = World::new();
    // Node 0 is held by a workload that did not say how long it runs;
    // the other nodes by workloads that run for a day.
    world.run("open", &(0..8).collect::<Vec<_>>(), 0, None);
    for node in 1..4u32 {
        let gpus: Vec<u32> = (node * 8..node * 8 + 8).collect();
        world.run(&format!("long{node}"), &gpus, 0, Some(24 * HOUR));
    }
    // Four hours is the default guess.
    assert_eq!(created(&world.plan(&big(8), 8, 0)).2, 4 * HOUR);
    world.config.default_runtime_estimate = ms(HOUR);
    assert_eq!(created(&world.plan(&big(8), 8, 0)).2, HOUR);
    // Past the guess, the start is always one slip tolerance away.
    assert_eq!(
        created(&world.plan(&big(8), 8, 2 * HOUR)),
        (
            world.cluster.leaves()[0],
            8,
            2 * HOUR + SLIP,
            2 * HOUR + 2 * SLIP
        )
    );
    // Told to stop, it is as good as gone.
    world
        .state
        .set_preemption_pending(&wid("open"), true)
        .unwrap();
    assert_eq!(created(&world.plan(&big(8), 8, 2 * HOUR)).2, 2 * HOUR);
}

// ---------------------------------------------------------------------
// A workload that already has a reservation
// ---------------------------------------------------------------------

/// Nodes come free at 1, 2, 3 and 4 h; `big` wants one node and holds
/// a reservation in `domain` from `start_ms`.
fn reserved(domain_of: impl Fn(&Cluster) -> DomainId, gpus: u32, start_ms: u64) -> World {
    let mut world = World::new();
    world.fill_nodes(&[HOUR, 2 * HOUR, 3 * HOUR, 4 * HOUR]);
    let domain = domain_of(&world.cluster);
    world
        .cluster
        .reserve("r-big", "big", domain, gpus, (0, start_ms, start_ms + SLIP));
    world
}

#[track_caller]
fn kept(action: &ReservationAction) {
    assert_eq!(
        action,
        &ReservationAction::Keep("r-big".parse().unwrap()),
        "expected the reservation to be kept"
    );
}

#[track_caller]
fn replaced(action: &ReservationAction) -> (DomainId, u32, u64, u64) {
    match action {
        ReservationAction::Replace { old, new } => {
            assert_eq!(old.as_str(), "r-big");
            assert_ne!(new.id(), old);
            facts(new)
        }
        other => panic!("expected a replacement, got {other:?}"),
    }
}

#[test]
fn a_reservation_that_still_stands_is_kept() {
    // Unit 0 has a node at 1 h: exactly what the reservation says.
    let world = reserved(|c| c.leaves()[0], 8, HOUR);
    kept(&world.plan(&big(8), 8, 0));
    kept(&world.plan(&big(8), 8, HOUR - 1));
    // The workload's own claim is not in its way.
    let unit_0 = world.cluster.leaves()[0];
    assert_eq!(world.cluster.reservations[0].claims()[0].domain(), unit_0);

    // Promised for 50 min, expected at 1 h: within the tolerance.
    let world = reserved(|c| c.leaves()[0], 8, 50 * MINUTE);
    kept(&world.plan(&big(8), 8, 0));
    // Promised for 1 h 5 min, expected at 1 h: a little early is kept.
    let world = reserved(|c| c.leaves()[0], 8, 65 * MINUTE);
    kept(&world.plan(&big(8), 8, 0));
    // One on the site, which has a node at 1 h, is kept though unit 0
    // is the narrower domain: it stands, and that is enough.
    let world = reserved(Cluster::root, 8, 65 * MINUTE);
    kept(&world.plan(&big(8), 8, 0));
}

#[test]
fn a_reservation_that_no_longer_fits_is_replaced() {
    let unit = |index: usize| move |c: &Cluster| c.leaves()[index];
    // Promised for 45 min; the node comes free at 1 h, past the 55 min
    // the reservation lasts.
    let world = reserved(unit(0), 8, 45 * MINUTE);
    let leaves = world.cluster.leaves();
    assert_eq!(
        replaced(&world.plan(&big(8), 8, 0)),
        (leaves[0], 8, HOUR, HOUR + SLIP)
    );
    // Held in unit 1 for 3 h, while unit 0 has a node at 1 h: earlier
    // than promised by far more than the tolerance.
    let world = reserved(unit(1), 8, 3 * HOUR);
    assert_eq!(
        replaced(&world.plan(&big(8), 8, 0)),
        (leaves[0], 8, HOUR, HOUR + SLIP)
    );
    // Earlier by exactly the tolerance is not "more than".
    let world = reserved(unit(0), 8, HOUR + SLIP);
    kept(&world.plan(&big(8), 8, 0));
    let world = reserved(unit(0), 8, HOUR + SLIP + 1);
    assert_eq!(replaced(&world.plan(&big(8), 8, 0)).2, HOUR);
    // Its time is up: replaced, though the snapshot still has it.
    let world = reserved(unit(0), 8, HOUR);
    assert_eq!(
        replaced(&world.plan(&big(8), 8, HOUR + SLIP)),
        (leaves[0], 8, HOUR + 2 * SLIP, HOUR + 3 * SLIP)
    );
    // It claims another number of GPUs than the workload now wants.
    let world = reserved(unit(0), 16, 2 * HOUR);
    assert_eq!(replaced(&world.plan(&big(8), 8, 0)).1, 8);
    // The new reservation is planned as if the old were not there.
    let world = reserved(Cluster::root, 30, 5 * HOUR);
    assert_eq!(replaced(&world.plan(&big(8), 8, 0)).2, HOUR);
}

#[test]
fn a_reservation_is_left_alone_when_nothing_can_be_planned() {
    let world = reserved(|c| c.leaves()[0], 8, HOUR);
    assert_eq!(
        none(&world.plan(&big(40), 8, 0)),
        ReasonCode::InsufficientCapacity
    );
    // A reservation that is no longer active is no reservation.
    let mut world = reserved(|c| c.leaves()[0], 8, HOUR);
    world.cluster.reservations[0].cancel().unwrap();
    assert_eq!(created(&world.plan(&big(8), 8, 0)).2, HOUR);
}

// ---------------------------------------------------------------------
// Seniority
// ---------------------------------------------------------------------

#[test]
fn a_reservation_is_senior_to_those_made_after_it() {
    use topsched_admission::reservation::{seniority, standing_against};
    let mut cluster = Cluster::hgx(2, 2);
    let root = cluster.root();
    // Made at 0 for 1 h; made at 0 for 2 h; made later for 30 min; and
    // one whose time is up.
    let a = cluster.reserve("r-a", "big-a", root, 8, (0, HOUR, 9 * HOUR));
    let c = cluster.reserve("r-c", "big-c", root, 8, (0, 2 * HOUR, 9 * HOUR));
    let b = cluster.reserve("r-b", "big-b", root, 8, (10, HOUR / 2, 9 * HOUR));
    cluster.reserve("r-old", "old", root, 8, (0, 1, 2));
    // By when they were made, then by expected start.
    assert!(seniority(&a) < seniority(&c) && seniority(&c) < seniority(&b));

    let now = at(MINUTE);
    let against = |workload: &str| -> Vec<&str> {
        standing_against(&cluster.reservations, &wid(workload), now)
            .iter()
            .map(|held| held.id().as_str())
            .collect()
    };
    let yielding = |workload: &str| -> Vec<String> {
        ReservationPlanner::yielding(&wid(workload), &cluster.reservations, now)
            .iter()
            .map(ToString::to_string)
            .collect()
    };
    // A workload with no reservation gives way to all that hold.
    assert_eq!(against("small"), ["r-a", "r-c", "r-b"]);
    assert!(yielding("small").is_empty());
    // The most senior gives way to none; both others yield to it.
    assert!(against("big-a").is_empty());
    assert_eq!(yielding("big-a"), ["r-b", "r-c"]);
    assert_eq!(against("big-c"), ["r-a"]);
    assert_eq!(yielding("big-c"), ["r-b"]);
    assert_eq!(against("big-b"), ["r-a", "r-c"]);
    assert!(yielding("big-b").is_empty());
    // A reservation whose time is up neither holds nor ranks.
    assert_eq!(against("old"), ["r-a", "r-c", "r-b"]);
    assert!(yielding("old").is_empty());
    assert!(ReservationPlanner::yielding(&wid("big-a"), &[], now).is_empty());
}

#[test]
fn a_later_reservation_does_not_hold_up_an_earlier_one() {
    // Nodes come free at 1, 2, 3 and 4 h. `big` holds two nodes at the
    // site from 2 h. Then another workload reserves two more.
    let mut world = reserved(Cluster::root, 16, 2 * HOUR);
    let root = world.cluster.root();
    world
        .cluster
        .reserve("r-later", "later", root, 16, (MINUTE, 4 * HOUR, 5 * HOUR));
    // Beside the later claim, `big` would have room only at 4 h. Its
    // reservation is the senior and stands.
    kept(&world.plan(&big(16), 8, 2 * MINUTE));
    // The later workload was planned beside `big`'s claim, and still
    // is: it stands too.
    let later = entry("later", "a", ("normal", 200), 16, 0);
    assert_eq!(
        world.plan(&later, 8, 2 * MINUTE),
        ReservationAction::Keep("r-later".parse().unwrap())
    );
    // A reservation made *before* `big`'s does count against it.
    let mut world = reserved(Cluster::root, 16, 2 * HOUR);
    world.cluster.reservations.insert(
        0,
        topsched_model::reservation::Reservation::new(
            "r-earlier".parse().unwrap(),
            wid("earlier"),
            vec![topsched_model::reservation::DomainClaim::new(root, 16).unwrap()],
            at(0),
            at(HOUR),
            at(5 * HOUR),
            ReservationState::Active,
        )
        .unwrap(),
    );
    // Same instant, earlier start: senior. `big` now has room at 4 h.
    assert_eq!(replaced(&world.plan(&big(16), 8, 2 * MINUTE)).2, 4 * HOUR);
    // A new reservation is junior to all: planned beside every claim.
    let newcomer = entry("newcomer", "a", ("normal", 200), 8, 0);
    assert_eq!(
        none(&world.plan(&newcomer, 8, 2 * MINUTE)),
        ReasonCode::InsufficientCapacity
    );
}

// ---------------------------------------------------------------------
// Edges
// ---------------------------------------------------------------------

#[test]
fn reservation_ids_are_valid_and_new() {
    let mut world = World::new();
    let long = "w".repeat(63);
    let waiting = entry(&long, "a", ("normal", 200), 8, 0);
    let ReservationAction::Create(new) = world.plan(&waiting, 8, 1_765_152_000_000) else {
        panic!("a reservation is made");
    };
    // The workload's name is cut to make room: 63 characters in all.
    assert_eq!(new.id().as_str().len(), 63);
    assert!(new.id().as_str().starts_with("rsv-wwww"));
    assert!(new.id().as_str().ends_with("-1765152000000"));

    // An ID that is taken is not given again.
    let first = match world.plan(&big(8), 8, 7) {
        ReservationAction::Create(new) => new,
        other => panic!("{other:?}"),
    };
    assert_eq!(first.id().as_str(), "rsv-big-7");
    world
        .cluster
        .reserve("rsv-big-7", "someone", world.cluster.root(), 1, (0, 1, 2));
    world.cluster.reserve(
        "rsv-big-7-1",
        "someone-else",
        world.cluster.root(),
        1,
        (0, 1, 2),
    );
    let second = match world.plan(&big(8), 8, 7) {
        ReservationAction::Create(new) => new,
        other => panic!("{other:?}"),
    };
    assert_eq!(second.id().as_str(), "rsv-big-7-2");
}

#[test]
fn a_reservation_that_cannot_be_written_down_is_not_made() {
    let world = World::new();
    // No GPUs to hold.
    assert_eq!(
        none(&world.plan(&big(0), 8, 0)),
        ReasonCode::ConstraintUnsatisfiable
    );
    // A start so late that its expiry does not fit.
    let action = world.plan(&big(8), 8, u64::MAX - 5);
    let ReservationAction::None(reason) = action else {
        panic!("{action:?}");
    };
    assert_eq!(reason.code, ReasonCode::ConstraintUnsatisfiable);
    assert_eq!(reason.domain, Some(world.cluster.leaves()[0]));
    // Planning changes nothing.
    assert!(world.cluster.reservations.is_empty());
}

#[test]
fn plans_are_the_same_every_time_and_narrow_levels_come_first() {
    // A fat tree: 4 pods of 2 edges of 2 nodes of 4 H100s. Everything
    // is free: a job of 4 goes to the first edge, one of 12 to the
    // first pod, one of 20 to the site.
    let world = World::on(Cluster::fat_tree(4));
    let cluster = &world.cluster;
    let pods = cluster.domains(topsched_model::topology::TopologyLevel::SpineGroup);
    assert_eq!(created(&world.plan(&big(4), 4, 0)).0, cluster.leaves()[0]);
    assert_eq!(created(&world.plan(&big(12), 4, 0)).0, pods[0]);
    assert_eq!(created(&world.plan(&big(20), 4, 0)).0, cluster.root());
    for gpus in [4, 12, 20, 64] {
        assert_eq!(world.plan(&big(gpus), 4, 9), world.plan(&big(gpus), 4, 9));
    }
    assert_eq!(
        none(&world.plan(&big(68), 4, 0)),
        ReasonCode::InsufficientCapacity
    );
}
