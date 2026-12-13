//! Usage history, standing and aging.

mod common;

use common::{
    at, config, demand, entry, h100_queue, ms, priorities, qid, queue, quota, registry, B200, H100,
    HOUR, MINUTE,
};
use topsched_admission::aging::effective_priority;
use topsched_admission::fairshare::{standing_bp, STANDING_SCALE, STEPS_PER_HALF_LIFE};
use topsched_admission::{AdmissionConfig, PriorityRegistry, QuotaLedger, UsageHistory};
use topsched_model::gpu::GpuModel;

// ---------------------------------------------------------------------
// UsageHistory
// ---------------------------------------------------------------------

#[test]
fn use_halves_every_half_life() {
    let a = qid("a");
    let mut history = UsageHistory::new(&config(), at(1_000));
    assert_eq!(history.half_life(), ms(HOUR));
    assert_eq!(history.last_update(), at(1_000));
    history.charge(&a, &H100, 1 << 40);
    history.charge(&a, &B200, 1_000);
    assert_eq!(history.decayed(&a, &H100), 1 << 40);

    history.advance(at(1_000 + HOUR));
    assert_eq!(history.decayed(&a, &H100), 1 << 39);
    assert_eq!(history.decayed(&a, &B200), 500);
    assert_eq!(history.last_update(), at(1_000 + HOUR));
    history.advance(at(1_000 + 4 * HOUR));
    assert_eq!(history.decayed(&a, &H100), 1 << 36);
    assert_eq!(history.decayed(&a, &B200), 62);
    assert_eq!(
        history.usage_of(&a).collect::<Vec<_>>(),
        [(&H100, 1 << 36), (&B200, 62)]
    );
    // Half a half-life: 1/√2.
    history.advance(at(1_000 + 4 * HOUR + HOUR / 2));
    // 2^36 × 3 037 000 500 / 2^32.
    assert_eq!(history.decayed(&a, &H100), 48_592_008_000);
    // Use that has decayed to nothing is forgotten; so is everything
    // after 64 half-lives.
    history.advance(at(1_000 + 100 * HOUR));
    assert_eq!(history.decayed(&a, &H100), 0);
    assert_eq!(history.usage_of(&a).count(), 0);
}

#[test]
fn time_that_does_not_fill_a_step_is_carried_not_lost() {
    // A step is 1/64 of an hour: 56 250 ms.
    let step = HOUR / STEPS_PER_HALF_LIFE;
    assert_eq!(step, 56_250);
    let a = qid("a");
    let mut history = UsageHistory::new(&config(), at(0));
    history.charge(&a, &H100, 1_000_000_000);

    // Less than a step: nothing decays, though the clock moves.
    history.advance(at(step - 1));
    assert_eq!(history.decayed(&a, &H100), 1_000_000_000);
    assert_eq!(history.last_update(), at(step - 1));
    // The same time again changes nothing.
    history.advance(at(step - 1));
    assert_eq!(history.decayed(&a, &H100), 1_000_000_000);
    // One millisecond more completes the step.
    history.advance(at(step));
    assert_eq!(history.last_update(), at(step));
    // 2^(−1/64) of a billion, rounded down.
    assert_eq!(history.decayed(&a, &H100), 989_228_013);
    // Two and a half steps on: two are applied, half is carried.
    history.advance(at(step * 7 / 2));
    let after_three = history.decayed(&a, &H100);
    assert!(after_three < 989_228_013);
    // The other half completes the fourth.
    history.advance(at(step * 4 - 1));
    assert_eq!(history.decayed(&a, &H100), after_three);
    history.advance(at(step * 4));
    assert!(history.decayed(&a, &H100) < after_three);
    // Four steps one at a time are four steps at once, to the rounding.
    let mut once = UsageHistory::new(&config(), at(0));
    once.charge(&a, &H100, 1_000_000_000);
    once.advance(at(step * 4));
    assert!(once.decayed(&a, &H100).abs_diff(history.decayed(&a, &H100)) <= 4);
    // A time in the past changes nothing.
    let before = history.clone();
    history.advance(at(10));
    assert_eq!(history, before);
}

#[test]
fn many_small_advances_decay_like_one_large_one() {
    // Advancing every 7 seconds for six hours, against once.
    let a = qid("a");
    let start = 1u64 << 50;
    let mut slow = UsageHistory::new(&config(), at(0));
    let mut fast = slow.clone();
    slow.charge(&a, &H100, start);
    fast.charge(&a, &H100, start);
    let end = 6 * HOUR;
    let mut now = 0;
    while now < end {
        now = (now + 7_000).min(end);
        slow.advance(at(now));
    }
    fast.advance(at(end));
    assert_eq!(fast.decayed(&a, &H100), start >> 6);
    assert_eq!(slow.last_update(), fast.last_update());
    // Each of the 384 steps rounds down by less than one unit, and the
    // table entries are within half a unit in 2^32 of exact.
    let (slow, fast) = (slow.decayed(&a, &H100), fast.decayed(&a, &H100));
    let apart = slow.abs_diff(fast);
    println!("stepwise {slow}, at once {fast}: {apart} apart of {fast}");
    assert!(apart * 10_000_000 < fast, "{apart} apart");
}

#[test]
fn a_half_life_that_is_not_a_multiple_of_64_does_not_drift() {
    // 1 000 ms: a step is 15.625 ms. Advancing a millisecond at a time
    // for ten half-lives must come to 2^-10, not to more decay or less.
    let config = AdmissionConfig {
        half_life: ms(1_000),
        ..config()
    };
    let a = qid("a");
    let mut history = UsageHistory::new(&config, at(0));
    history.charge(&a, &H100, 1 << 40);
    for now in 1..=10_000u64 {
        history.advance(at(now));
        assert_eq!(history.last_update(), at(now));
    }
    let left = history.decayed(&a, &H100);
    let exact = 1u64 << 30;
    println!("after 10 half-lives in 10 000 calls: {left}, exact {exact}");
    assert!(
        left.abs_diff(exact) * 1_000 < exact,
        "{left} against {exact}"
    );

    // A half-life shorter than 64 ms: steps are shorter than the clock's
    // tick, and still nothing is applied twice.
    let tiny = AdmissionConfig {
        half_life: ms(10),
        ..config
    };
    let mut history = UsageHistory::new(&tiny, at(0));
    history.charge(&a, &H100, 1 << 40);
    for now in 1..=100u64 {
        history.advance(at(now));
        history.advance(at(now));
    }
    let left = history.decayed(&a, &H100);
    assert!(
        left.abs_diff(exact) * 1_000 < exact,
        "{left} against {exact}"
    );
}

#[test]
fn steady_use_settles_at_half_life_over_ln_2() {
    // 10 GPUs, charged every 30 seconds, for 20 half-lives.
    let a = qid("a");
    let mut history = UsageHistory::new(&config(), at(0));
    let tick = 30_000u64;
    let mut now = 0;
    while now < 20 * HOUR {
        now += tick;
        history.advance(at(now));
        history.charge(&a, &H100, 10 * tick);
    }
    let settled = history.decayed(&a, &H100) as f64;
    let exact = 10.0 * HOUR as f64 / std::f64::consts::LN_2;
    let off = (settled / exact - 1.0).abs();
    println!(
        "steady use: {settled:.0} GPU-ms, exact {exact:.0}, off by {:.3} %",
        off * 100.0
    );
    // Decay in steps of 1/64 half-life and charging in ticks leave it
    // within one percent.
    assert!(off < 0.01, "off by {off}");
}

#[test]
fn charges_add_up_and_stop_at_the_top() {
    let (a, b) = (qid("a"), qid("b"));
    let mut history = UsageHistory::new(&config(), at(0));
    history.charge(&a, &H100, 5);
    history.charge(&a, &H100, 7);
    history.charge(&b, &H100, 1);
    history.charge(&b, &B200, 0);
    assert_eq!(history.decayed(&a, &H100), 12);
    assert_eq!(history.decayed(&b, &H100), 1);
    assert_eq!(history.decayed(&b, &B200), 0);
    assert_eq!(history.usage_of(&b).count(), 1);
    assert_eq!(history.decayed(&qid("z"), &H100), 0);
    history.charge(&a, &H100, u64::MAX);
    assert_eq!(history.decayed(&a, &H100), u64::MAX);
    history.forget(&a);
    assert_eq!(history.decayed(&a, &H100), 0);
    assert_eq!(history.decayed(&b, &H100), 1);
}

#[test]
fn a_half_life_of_zero_remembers_nothing() {
    let none = AdmissionConfig {
        half_life: ms(0),
        ..config()
    };
    let a = qid("a");
    let mut history = UsageHistory::new(&none, at(0));
    history.charge(&a, &H100, 1_000);
    assert_eq!(history.decayed(&a, &H100), 1_000);
    history.advance(at(1));
    assert_eq!(history.decayed(&a, &H100), 0);
    assert_eq!(history.last_update(), at(1));
}

// ---------------------------------------------------------------------
// standing_bp
// ---------------------------------------------------------------------

/// One queue `a` that may use H100s and B200s, on a cluster of 100 H100s
/// and 50 B200s.
struct Standing {
    ledger: QuotaLedger,
    history: UsageHistory,
    config: AdmissionConfig,
}

impl Standing {
    fn new() -> Self {
        let queues = registry(vec![queue(
            "a",
            1,
            quota(&[], &[(H100, 100), (B200, 50)]),
            None,
        )]);
        Self {
            ledger: QuotaLedger::new(&queues),
            history: UsageHistory::new(&config(), at(0)),
            config: config(),
        }
    }

    fn of(&self, weight: u32) -> u64 {
        let capacity = demand(&[(H100, 100), (B200, 50)]);
        standing_bp(
            &qid("a"),
            &self.history,
            &self.ledger,
            &capacity,
            &self.config,
            weight,
        )
    }
}

#[test]
fn standing_follows_the_formula() {
    let a = qid("a");
    let mut s = Standing::new();
    // Nothing held, nothing used.
    assert_eq!(s.of(1), 0);

    // 25 of 100 H100s: a current share of 2 500 bp, no history. Blended
    // with equal weights: 1 250. Times 1 000, over the weight.
    s.ledger.charge(&a, &H100, 25).unwrap();
    assert_eq!(s.of(1), 1_250 * STANDING_SCALE);
    assert_eq!(s.of(2), 625_000);
    assert_eq!(s.of(3), 416_666);
    assert_eq!(s.of(10_000), 125);
    // A weight of zero, which a queue cannot have, counts as 1.
    assert_eq!(s.of(0), s.of(1));

    // History: 100 GPUs for one half-life is a share of 10 000 bp. Half
    // of that on H100s: 5 000 bp. Blended: (2 500 + 5 000) / 2.
    s.history.charge(&a, &H100, 50 * HOUR);
    assert_eq!(s.of(1), 3_750_000);

    // The blend weights: current only, history only, three to one.
    let with = |s: &mut Standing, current, past| {
        s.config.current_weight = current;
        s.config.history_weight = past;
        s.of(1)
    };
    assert_eq!(with(&mut s, 1, 0), 2_500_000);
    assert_eq!(with(&mut s, 0, 1), 5_000_000);
    assert_eq!(with(&mut s, 3, 1), 3_125_000);
    // Both zero, which validation refuses: no standing at all.
    assert_eq!(with(&mut s, 0, 0), 0);
}

#[test]
fn the_dominant_model_decides() {
    let a = qid("a");
    let mut s = Standing::new();
    s.config.history_weight = 0;
    // 10 of 100 H100s is 1 000 bp; 10 of 50 B200s is 2 000 bp.
    s.ledger.charge(&a, &H100, 10).unwrap();
    assert_eq!(s.of(1), 1_000_000);
    s.ledger.charge(&a, &B200, 10).unwrap();
    assert_eq!(s.of(1), 2_000_000);
    // More H100s do not matter until they dominate.
    s.ledger.charge(&a, &H100, 9).unwrap();
    assert_eq!(s.of(1), 2_000_000);
    s.ledger.charge(&a, &H100, 2).unwrap();
    assert_eq!(s.of(1), 2_100_000);

    // The same for history, model by model.
    s.config.current_weight = 0;
    s.config.history_weight = 1;
    s.history.charge(&a, &H100, 30 * HOUR);
    assert_eq!(s.of(1), 3_000_000);
    s.history.charge(&a, &B200, 20 * HOUR);
    assert_eq!(s.of(1), 4_000_000);
}

#[test]
fn shares_round_down_and_missing_capacity_counts_for_nothing() {
    let a = qid("a");
    let queues = registry(vec![queue(
        "a",
        1,
        quota(&[], &[(H100, 100), (B200, 50), (GpuModel::B300, 9)]),
        None,
    )]);
    let mut ledger = QuotaLedger::new(&queues);
    let history = UsageHistory::new(&config(), at(0));
    let current_only = AdmissionConfig {
        history_weight: 0,
        ..config()
    };
    let of = |ledger: &QuotaLedger, capacity: &[(GpuModel, u32)]| {
        standing_bp(&a, &history, ledger, &demand(capacity), &current_only, 1)
    };
    // 1 of 3: 3 333 bp, not 3 334.
    ledger.charge(&a, &H100, 1).unwrap();
    assert_eq!(of(&ledger, &[(H100, 3)]), 3_333_000);
    // A model with no capacity entry, or a capacity of zero, is skipped.
    ledger.charge(&a, &GpuModel::B300, 5).unwrap();
    assert_eq!(of(&ledger, &[(H100, 3)]), 3_333_000);
    assert_eq!(of(&ledger, &[(H100, 3), (GpuModel::B300, 0)]), 3_333_000);
    assert_eq!(of(&ledger, &[]), 0);
    // More in use than there is capacity is a share above the whole.
    assert_eq!(of(&ledger, &[(GpuModel::B300, 2)]), 25_000_000);
    // A queue nobody knows has had nothing.
    assert_eq!(
        standing_bp(
            &qid("z"),
            &history,
            &ledger,
            &demand(&[(H100, 3)]),
            &current_only,
            1
        ),
        0
    );
}

#[test]
fn standing_does_not_overflow() {
    let a = qid("a");
    let queues = registry(vec![h100_queue("a", 1, 0, u32::MAX, None)]);
    let mut ledger = QuotaLedger::new(&queues);
    ledger.charge(&a, &H100, u32::MAX).unwrap();
    // The shortest half-life, the smallest cluster, the largest use.
    let config = AdmissionConfig {
        half_life: ms(1),
        current_weight: u32::MAX,
        history_weight: u32::MAX,
        ..config()
    };
    let mut history = UsageHistory::new(&config, at(0));
    history.charge(&a, &H100, u64::MAX);
    let capacity = demand(&[(H100, 1)]);
    assert_eq!(
        standing_bp(&a, &history, &ledger, &capacity, &config, 1),
        u64::MAX
    );
    // With a weight that brings it back into range it is exact:
    // (u32::MAX + u64::MAX) × 10 000 / 2 × 1 000 / 10 000.
    let exact = (u128::from(u32::MAX) + u128::from(u64::MAX)) * 10_000 / 2 * 1_000 / 10_000;
    assert!(exact > u128::from(u64::MAX));
    let small = AdmissionConfig {
        half_life: ms(1 << 20),
        ..config
    };
    let expected = (u128::from(u32::MAX) * 10_000 + u128::from(u64::MAX) * 10_000 / (1 << 20)) / 2
        * 1_000
        / 10_000;
    assert_eq!(
        u128::from(standing_bp(
            &a, &history, &ledger, &capacity, &small, 10_000
        )),
        expected
    );
}

// ---------------------------------------------------------------------
// Aging
// ---------------------------------------------------------------------

#[test]
fn priority_grows_with_waiting_up_to_the_cap() {
    // `normal` is 200; the next class is 1 000. One point a minute, up
    // to 50.
    let registry = priorities();
    let config = config();
    let mut waiting = entry("w", "a", ("normal", 200), 1, 0);
    waiting.pending_since = at(10 * MINUTE);
    let at_minute =
        |minute: u64| effective_priority(&waiting, &registry, &config, at(minute * MINUTE));
    // Before it was pending, and in its first minute: no gain.
    assert_eq!(at_minute(0), 200);
    assert_eq!(at_minute(10), 200);
    assert_eq!(
        effective_priority(&waiting, &registry, &config, at(11 * MINUTE - 1)),
        200
    );
    assert_eq!(at_minute(11), 201);
    assert_eq!(at_minute(40), 230);
    assert_eq!(at_minute(60), 250);
    assert_eq!(at_minute(61), 250);
    assert_eq!(
        effective_priority(&waiting, &registry, &config, at(u64::MAX)),
        250
    );

    // Aging counts from `pending_since`, not from submission.
    let mut earlier = waiting.clone();
    earlier.pending_since = at(0);
    assert_eq!(
        effective_priority(&earlier, &registry, &config, at(40 * MINUTE)),
        240
    );
}

#[test]
fn waiting_never_reaches_the_next_class() {
    // `low` is 100 and `normal` 200: the gap is 100, so the gain stops
    // at 99 however large the cap.
    let registry = priorities();
    let generous = AdmissionConfig {
        aging_cap: u32::MAX,
        ..config()
    };
    let low = entry("w", "a", ("low", 100), 1, 0);
    let fresh_normal = entry("n", "a", ("normal", 200), 1, 0);
    for minutes in [0u64, 1, 50, 98, 99, 100, 1_000, u64::MAX / MINUTE] {
        let now = at(minutes.saturating_mul(MINUTE));
        let aged = effective_priority(&low, &registry, &generous, now);
        assert_eq!(
            aged,
            100 + minutes.min(99) as i64,
            "after {minutes} minutes"
        );
        // A workload of the next class that has not waited at all still
        // comes first.
        assert!(aged < effective_priority(&fresh_normal, &registry, &generous, at(0)));
    }
    // The top class has no class above it: the cap alone bounds it.
    let high = entry("h", "a", ("high", 1_000), 1, 0);
    assert_eq!(
        effective_priority(&high, &registry, &generous, at(u64::MAX)),
        1_000 + i64::from(u32::MAX)
    );
    assert_eq!(
        effective_priority(&high, &registry, &config(), at(u64::MAX)),
        1_050
    );

    // Classes one apart leave no room to age at all.
    let tight = PriorityRegistry::new(vec![
        common::class("a", 5, true),
        common::class("b", 6, true),
    ])
    .unwrap();
    let five = entry("w", "a", ("a", 5), 1, 0);
    assert_eq!(
        effective_priority(&five, &tight, &generous, at(u64::MAX)),
        5
    );
    // A value between classes is bounded by the class above it.
    let between = entry("w", "a", ("gone", 150), 1, 0);
    assert_eq!(
        effective_priority(&between, &registry, &generous, at(u64::MAX)),
        199
    );
}

#[test]
fn aging_can_be_switched_off_and_handles_the_extremes() {
    let registry = priorities();
    let waiting = entry("w", "a", ("normal", 200), 1, 0);
    let off = AdmissionConfig {
        aging_cap: 0,
        ..config()
    };
    assert_eq!(
        effective_priority(&waiting, &registry, &off, at(u64::MAX)),
        200
    );
    // A step of zero, which validation refuses, gains nothing.
    let no_step = AdmissionConfig {
        aging_step: ms(0),
        ..config()
    };
    assert_eq!(
        effective_priority(&waiting, &registry, &no_step, at(u64::MAX)),
        200
    );
    // The lowest and highest values there are.
    let wide = PriorityRegistry::new(vec![
        common::class("floor", i32::MIN, true),
        common::class("top", i32::MAX, false),
    ])
    .unwrap();
    let generous = AdmissionConfig {
        aging_cap: u32::MAX,
        aging_step: ms(1),
        ..config()
    };
    let floor = entry("w", "a", ("floor", i32::MIN), 1, 0);
    // The gap is the whole range of values: it stops one below the top.
    assert_eq!(
        effective_priority(&floor, &wide, &generous, at(u64::MAX)),
        i64::from(i32::MAX) - 1
    );
    let top = entry("w", "a", ("top", i32::MAX), 1, 0);
    assert_eq!(
        effective_priority(&top, &wide, &generous, at(u64::MAX)),
        i64::from(i32::MAX) + i64::from(u32::MAX)
    );
}
