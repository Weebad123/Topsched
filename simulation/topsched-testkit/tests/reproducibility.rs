//! Pinned seeds reproduce.
//!
//! * The generator's outputs for pinned seeds are written down here,
//!   number by number, and so are the seeds derived from them: a
//!   change to either is a change to every recorded failure.
//! * Every strategy, drawn twice with one seed, gives the same values
//!   to the last byte, and other values with another seed.
//! * A seed that went through its printed form, a repro line or the
//!   environment is the same seed.

use std::fmt::Debug;

use proptest::prelude::*;

use topsched_testkit::seed::SEED_ENV;
use topsched_testkit::strategies::*;
use topsched_testkit::topsched_runtime::testing::ClusterPreset;
use topsched_testkit::{ReproLine, Rng, Seed};

// ---------------------------------------------------------------------
// The generator
// ---------------------------------------------------------------------

#[test]
fn the_generator_is_splitmix64_as_published() {
    // The reference outputs of SplitMix64 for the seeds 0 and 1234567.
    let mut rng = Rng::new(Seed::new(0));
    let drawn: Vec<u64> = (0..3).map(|_| rng.next_u64()).collect();
    assert_eq!(
        drawn,
        [
            0xE220_A839_7B1D_CDAF,
            0x6E78_9E6A_A1B9_65F4,
            0x06C4_5D18_8009_454F
        ]
    );
    let mut rng = Rng::new(Seed::new(1_234_567));
    let drawn: Vec<u64> = (0..5).map(|_| rng.next_u64()).collect();
    assert_eq!(
        drawn,
        [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
            4_593_380_528_125_082_431,
            16_408_922_859_458_223_821,
        ]
    );
}

/// Every kind of draw, once each, in a fixed order.
fn every_draw(seed: Seed) -> String {
    let mut rng = Rng::new(seed);
    let mut deck: Vec<u32> = (0..10).collect();
    let items = ["a", "b", "c", "d", "e"];
    let weights = [("rare", 1), ("often", 6), ("never", 0), ("some", 3)];
    let mut out = Vec::new();
    out.push(format!("next {:#018x}", rng.next_u64()));
    out.push(format!("below {}", rng.below(1_000_000)));
    out.push(format!("range {}", rng.range_inclusive(10, 20)));
    out.push(format!("range32 {}", rng.range_inclusive_u32(100, 200)));
    out.push(format!(
        "coin {}",
        (0..16)
            .map(|_| u8::from(rng.bernoulli_bp(5_000)).to_string())
            .collect::<String>()
    ));
    out.push(format!(
        "pick {}",
        (0..8)
            .map(|_| *rng.pick(&items).unwrap())
            .collect::<String>()
    ));
    out.push(format!(
        "weighted {}",
        (0..6)
            .map(|_| *rng.weighted(&weights).unwrap())
            .collect::<Vec<_>>()
            .join(",")
    ));
    rng.shuffle(&mut deck);
    out.push(format!("shuffle {deck:?}"));
    out.push(format!("sample {:?}", rng.sample_distinct(100, 6)));
    out.push(format!(
        "log {:?}",
        (0..8)
            .map(|_| rng.log_uniform(1, 1_000_000))
            .collect::<Vec<_>>()
    ));
    out.join("\n")
}

#[test]
fn every_draw_of_a_pinned_seed_is_what_it_was() {
    let pinned = [
        (Seed::new(0), PINNED_DRAWS_OF_0),
        (Seed::new(42), PINNED_DRAWS_OF_42),
        (Seed::new(0xdead_beef), PINNED_DRAWS_OF_DEADBEEF),
    ];
    for (seed, expected) in pinned {
        let drawn = every_draw(seed);
        assert_eq!(
            drawn,
            expected.trim(),
            "the draws of {seed} changed:\n{drawn}"
        );
        // And twice the same, of course.
        assert_eq!(every_draw(seed), drawn);
    }
    assert_ne!(every_draw(Seed::new(1)), every_draw(Seed::new(2)));
}

const PINNED_DRAWS_OF_0: &str = r"
next 0xe220a8397b1dcdaf
below 355700
range 11
range32 112
coin 1100111100111101
pick ebdabeac
weighted some,some,often,often,often,some
shuffle [8, 9, 0, 2, 6, 5, 1, 3, 4, 7]
sample [17, 24, 40, 45, 65, 90]
log [24241, 119, 2, 11969, 1, 79, 819161, 763]
";
const PINNED_DRAWS_OF_42: &str = r"
next 0xbdd732262feb6e95
below 892291
range 12
range32 105
coin 1010101011101101
pick cbaecacb
weighted often,often,often,often,often,some
shuffle [8, 0, 3, 2, 6, 4, 9, 1, 7, 5]
sample [38, 52, 76, 83, 94, 98]
log [47937, 292, 181, 9, 30640, 20502, 6, 282814]
";
const PINNED_DRAWS_OF_DEADBEEF: &str = r"
next 0x4adfb90f68c9eb9b
below 553954
range 11
range32 122
coin 1110110101011000
pick bcdcdbeb
weighted often,often,often,often,some,often
shuffle [3, 9, 8, 4, 6, 2, 5, 1, 7, 0]
sample [1, 9, 37, 42, 85, 86]
log [453, 409037, 213798, 5, 111, 15, 21, 29966]
";

#[test]
fn the_seeds_derived_from_a_pinned_seed_are_what_they_were() {
    let derived = |seed: u64, label: &str| Seed::new(seed).derive(label).to_string();
    let found = [
        derived(0, ""),
        derived(0, "arrivals"),
        derived(42, "arrivals"),
        derived(42, "faults"),
        derived(42, "occupancy"),
        derived(0xdead_beef, "proptest-0"),
        derived(u64::MAX, "arrivals"),
    ];
    assert_eq!(
        found, PINNED_DERIVED,
        "the derived seeds changed: {found:#?}"
    );
    // A chain of derivations is pinned by its links.
    let chain = Seed::new(42).derive("arrivals").derive("sizes");
    assert_eq!(chain, Seed::new(42).derive("arrivals").derive("sizes"));
    assert_ne!(chain, Seed::new(42).derive("sizes").derive("arrivals"));
}

const PINNED_DERIVED: [&str; 7] = [
    "0xd84d1f8ea453246e",
    "0x0f564d08567f95ed",
    "0x4f5769b612c5e6a7",
    "0x1fefd9851bc643f2",
    "0xf8ae9902e63a2b15",
    "0x90e70de2792526a0",
    "0x2efa5ac06f4213ab",
];

// ---------------------------------------------------------------------
// The strategies
// ---------------------------------------------------------------------

/// What `strategy` gives for `seed`, as text to the last byte.
fn drawn<S: Strategy>(strategy: &S, seed: Seed, count: usize) -> String
where
    S::Value: Debug,
{
    format!("{:#?}", sample(strategy, seed, count))
}

/// That `make()`, made afresh each time, gives for one seed what it
/// gave before, and for another seed something else.
#[track_caller]
fn reproduces<S: Strategy>(name: &str, count: usize, make: impl Fn() -> S) -> usize
where
    S::Value: Debug,
{
    let mut bytes = 0;
    for seed in [Seed::new(0), Seed::new(42), Seed::new(0xdead_beef)] {
        let first = drawn(&make(), seed, count);
        let second = drawn(&make(), seed, count);
        assert!(
            first == second,
            "{name}: two runs of seed {seed} differ\n  {}",
            ReproLine::new(seed, "reproducible", "topsched-testkit")
        );
        // A strategy that is kept gives the same as one made afresh.
        let kept = make();
        assert!(drawn(&kept, seed, count) == first, "{name}: seed {seed}");
        assert!(
            drawn(&kept, seed, count) == first,
            "{name}: seed {seed}, drawn again"
        );
        bytes += first.len();
    }
    assert!(
        drawn(&make(), Seed::new(1), count) != drawn(&make(), Seed::new(2), count),
        "{name}: two seeds give the same"
    );
    println!("reproducible: {name}: {count} values of 3 seeds, {bytes} bytes, twice the same");
    bytes
}

#[test]
fn every_strategy_gives_the_same_values_for_the_same_seed() {
    let preset = ClusterPreset::HgxSu;
    let topology = std::sync::Arc::new(
        topsched_testkit::topsched_core::topology::loader::from_spec(&preset.topology_spec())
            .unwrap(),
    );
    let ctx = TenancyCtx::standard(preset);
    let mut bytes = 0;

    bytes += reproduces("workload_id", 40, workload_id);
    bytes += reproduces("allocation_id", 40, allocation_id);
    bytes += reproduces("reservation_id", 40, reservation_id);
    bytes += reproduces("tenant_id", 40, tenant_id);
    bytes += reproduces("project_id", 40, project_id);
    bytes += reproduces("queue_id", 40, queue_id);
    bytes += reproduces("priority_class_name", 40, priority_class_name);
    bytes += reproduces("gpu_id", 40, gpu_id);
    bytes += reproduces("nic_id", 40, nic_id);
    bytes += reproduces("node_id", 40, node_id);
    bytes += reproduces("domain_id", 40, domain_id);
    bytes += reproduces("link_id", 40, link_id);
    bytes += reproduces("switch_id", 40, switch_id);
    bytes += reproduces("plane_id", 40, plane_id);
    bytes += reproduces("rail_id", 40, rail_id);
    bytes += reproduces("gpu_model", 40, gpu_model);
    bytes += reproduces("gpu_spec", 40, gpu_spec);
    bytes += reproduces("parallelism_shape", 40, || parallelism_shape(512, 8));
    bytes += reproduces("comm_profile", 40, || {
        parallelism_shape(512, 8).prop_flat_map(comm_profile)
    });
    bytes += reproduces("constraints", 40, || constraints(&topology));
    bytes += reproduces("constraints_for", 40, || constraints_for(ctx.models()));
    bytes += reproduces("preferences", 40, preferences);
    bytes += reproduces("preferences_on", 40, || preferences_on(&topology));
    bytes += reproduces("spare_policy", 40, spare_policy);
    bytes += reproduces("lifecycle_policy", 40, lifecycle_policy);
    bytes += reproduces("workload", 40, || workload(&ctx));
    bytes += reproduces("health_record", 40, || health_record(&topology));
    bytes += reproduces("policy_config", 20, policy_config);
    bytes += reproduces("cluster_state", 6, || cluster_state(preset));
    bytes += reproduces("cluster_state_on", 6, || cluster_state_on(topology.clone()));

    // What depends on a drawn cluster: its IDs, and an allocation on
    // what it has free.
    let (_, snapshot) = &sample(&cluster_state(preset), Seed::new(7), 1)[0];
    let ids = SignalIds::of(snapshot);
    bytes += reproduces("signal", 40, || signal(&ids));
    bytes += reproduces("signal(no ids)", 40, || signal(&SignalIds::default()));
    let free = topology
        .gpus()
        .map(|gpu| gpu.id)
        .filter(|gpu| snapshot.occupancy(*gpu).is_free())
        .collect();
    let small = sample(&workload(&ctx), Seed::new(7), 60)
        .into_iter()
        .find(|workload| (2..=8).contains(&workload.total_gpus()))
        .expect("a small workload among sixty");
    bytes += reproduces("allocation_on", 20, || {
        allocation_on(&topology, &free, &small).unwrap()
    });

    println!("reproducible: {bytes} bytes of values compared in all");
}

#[test]
fn the_values_of_pinned_seeds_are_what_they_were() {
    // Small values of the simplest strategies, written down. They hold
    // for the proptest the workspace locks: its generator is part of
    // what a seed means.
    let shapes: Vec<(u32, u32, u32, u32, u32)> =
        sample(&parallelism_shape(64, 8), Seed::new(42), 6)
            .into_iter()
            .map(|shape| (shape.tp(), shape.pp(), shape.dp(), shape.ep(), shape.cp()))
            .collect();
    assert_eq!(
        format!("{shapes:?}"),
        PINNED_SHAPES,
        "the shapes of seed 42 changed"
    );
    let gpus: Vec<u32> = sample(&gpu_id(), Seed::new(42), 4)
        .into_iter()
        .map(|gpu| gpu.get())
        .collect();
    assert_eq!(
        format!("{gpus:?}"),
        PINNED_GPU_IDS,
        "the GPU IDs of seed 42 changed"
    );
    let models: Vec<String> = sample(&gpu_model(), Seed::new(42), 6)
        .into_iter()
        .map(|model| model.to_string())
        .collect();
    assert_eq!(
        format!("{models:?}"),
        PINNED_MODELS,
        "the models of seed 42 changed"
    );
}

const PINNED_SHAPES: &str = "[(1, 2, 1, 1, 1), (4, 1, 4, 2, 1), (1, 1, 1, 1, 2), (8, 1, 1, 1, 1), (1, 1, 34, 17, 1), (1, 1, 1, 1, 1)]";
const PINNED_GPU_IDS: &str = "[873313487, 2413580756, 123644931, 1564544671]";
const PINNED_MODELS: &str = r#"["h200-sxm", "b200", "h200-sxm", "b300", "h100-sxm", "b300"]"#;

// ---------------------------------------------------------------------
// A seed that travelled
// ---------------------------------------------------------------------

#[test]
fn a_seed_that_went_through_text_reproduces_the_run() {
    let ctx = TenancyCtx::standard(ClusterPreset::Nvl72Su);
    for seed in [Seed::new(0), Seed::new(42), Seed::new(u64::MAX)] {
        let original = drawn(&workload(&ctx), seed, 20);
        // Printed and read back.
        let printed: Seed = seed.to_string().parse().unwrap();
        assert_eq!(printed, seed);
        assert!(drawn(&workload(&ctx), printed, 20) == original);
        // As a decimal number, as somebody might type it.
        let typed: Seed = seed.get().to_string().parse().unwrap();
        assert!(drawn(&workload(&ctx), typed, 20) == original);
        // Out of a repro line.
        let line = ReproLine::new(seed, "a_seed_that_went_through_text", "topsched-testkit");
        let said = line.to_string();
        let value = said
            .strip_prefix(&format!("{SEED_ENV}="))
            .and_then(|rest| rest.split(' ').next())
            .expect("the line sets the seed");
        let read: Seed = value.parse().unwrap();
        assert!(drawn(&workload(&ctx), read, 20) == original);
        assert!(said.ends_with("-p topsched-testkit a_seed_that_went_through_text -- --nocapture"));
    }
}

#[test]
fn a_seed_in_the_environment_is_the_seed_of_the_run() {
    // A variable of this test alone: tests share the environment.
    const VAR: &str = "TOPSCHED_TESTKIT_REPRODUCIBILITY_SEED";
    let default = Seed::new(5);
    assert_eq!(Seed::from_env_or(&[VAR], default), default);
    let unset = drawn(
        &parallelism_shape(64, 8),
        Seed::from_env_or(&[VAR], default),
        10,
    );

    std::env::set_var(VAR, "0x000000000000002a");
    let seed = Seed::from_env_or(&[VAR], default);
    assert_eq!(seed, Seed::new(42));
    let pinned = drawn(&parallelism_shape(64, 8), seed, 10);
    assert!(pinned == drawn(&parallelism_shape(64, 8), Seed::new(42), 10));
    assert!(pinned != unset);
    // The first variable that is set wins, and decimal reads too.
    std::env::set_var(VAR, "42");
    assert_eq!(
        Seed::from_env_or(&["TOPSCHED_TESTKIT_NEVER_SET", VAR], default),
        Seed::new(42)
    );

    // One that is set and is no seed is not passed over.
    std::env::set_var(VAR, "forty-two");
    assert!(Seed::try_from_env(&[VAR]).is_err());
    let refused = std::panic::catch_unwind(|| Seed::from_env_or(&[VAR], default));
    assert!(refused.is_err());
    std::env::remove_var(VAR);
    assert_eq!(Seed::from_env_or(&[VAR], default), default);
}

// ---------------------------------------------------------------------
// Shrinking
// ---------------------------------------------------------------------

/// The value a property that fails wherever `fails` says is shrunk to.
fn shrunk<S: Strategy>(strategy: &S, seed: Seed, fails: impl Fn(&S::Value) -> bool) -> S::Value
where
    S::Value: Clone,
{
    use proptest::test_runner::{TestCaseError, TestError};
    let mut runner = runner(seed, 512);
    let outcome = runner.run(strategy, |value| {
        if fails(&value) {
            Err(TestCaseError::fail("as asked"))
        } else {
            Ok(())
        }
    });
    match outcome {
        Err(TestError::Fail(_, value)) => value,
        other => panic!("the property did not fail: {other:?}"),
    }
}

#[test]
fn failing_cases_shrink_toward_small_values() {
    let seed = Seed::new(42);
    // A shape: every degree one; and with a condition, the smallest
    // that meets it.
    let shape = shrunk(&parallelism_shape(512, 8), seed, |_| true);
    assert!(shape.is_single_gpu() && shape.ep() == 1, "{shape:?}");
    let shape = shrunk(&parallelism_shape(512, 8), seed, |shape| {
        shape.world_size() >= 16
    });
    assert_eq!(shape.world_size(), 16, "{shape:?}");

    // Names: one character. Numbers: zero.
    assert_eq!(shrunk(&workload_id(), seed, |_| true).as_str().len(), 1);
    assert_eq!(shrunk(&gpu_id(), seed, |_| true).get(), 0);

    // A workload: one worker of one GPU, with nothing asked for.
    let ctx = TenancyCtx::standard(ClusterPreset::HgxSu);
    let least = shrunk(&workload(&ctx), seed, |_| true);
    assert_eq!(least.total_gpus(), 1, "{least:?}");
    assert_eq!(least.role_sets().len(), 1);
    assert_eq!(least.role_sets()[0].name(), "worker");
    assert!(least.spares().spares_per_gpus().is_none());
    assert!(least.constraints().spread_across().is_none());
    assert_eq!(least.id().as_str().len(), 1);
    let gang = shrunk(&workload(&ctx), seed, |workload| {
        workload.total_gpus() >= 32
    });
    assert_eq!(gang.total_gpus(), 32, "{gang:?}");

    // A cluster: empty and healthy; with a condition, just past it.
    let (_, empty) = shrunk(&cluster_state(ClusterPreset::HgxSu), seed, |_| true);
    assert!(empty.allocations().is_empty());
    assert_eq!(empty.health().records().count(), 0);
    let (_, some) = shrunk(
        &cluster_state(ClusterPreset::HgxSu),
        seed,
        |(_, snapshot)| snapshot.allocations().len() >= 3,
    );
    assert!(
        (3..=6).contains(&some.allocations().len()),
        "{}",
        some.allocations().len()
    );

    // A signal: the first kind. A policy: the smallest of everything.
    let signal = shrunk(&signal(&SignalIds::default()), seed, |_| true);
    assert_eq!(signal.kind(), "fabric-ready");
    let policy = shrunk(&policy_config(), seed, |_| true);
    assert_eq!((policy.name.len(), policy.version), (1, 1));
    assert!(policy.admission.queue_policies.is_empty());
    assert!(!policy.preemption_enabled && !policy.tie_shuffle);
}
