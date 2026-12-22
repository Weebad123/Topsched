//! Validity of the generators, measured and asserted across 10 000
//! seeds each: every output is put through the core's own checks, and
//! none fails.
//!
//! | Generator | Valid means |
//! | --- | --- |
//! | `random_spec` | The loader builds it, its GPU count is within the bounds, and its parameters are a legal combination. |
//! | `irregular` | The loader builds it; only switch-to-switch links are gone, exactly as many as asked; or it says it cannot, only where the fabric has no redundancy to lose. |
//! | `occupancy` | A snapshot takes every allocation and its recount agrees; every job runs, has its tensor groups inside NVLink domains, started before now and ends after; the target is met within one job; the pattern's layout holds. |
//! | `health_noise` | Exact counts of each kind and class, on components the cluster has, none twice; a snapshot takes them. |
//! | `generate` | Admission takes every workload; the placer plans it; its shape, traffic, spares, replicas and runtime are what the distribution allows. |
//! | `shape_for` | The model takes the shape, and it is the one the rule gives. |
//! | traps | Admission and the placer take every workload; each set is what it says. |
//! | `generate_plan` | In order, within the horizon, on components the cluster has, every repair after its fault; and every record `expand` makes is taken by a snapshot, in order. |
//!
//! The generators run on small clusters here, so that ten thousand of
//! each take seconds; `gen_scale` runs them on a large one. The seeds
//! are `TOPSCHED_SEED` and those after it if that is set; a failure
//! names the seed.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use topsched_testkit::gen::LogUniform;
use topsched_testkit::gen::{
    expand, fragmentation_trap, generate, generate_plan, health_noise, irregular, occupancy,
    quota_storm, random_spec, shape_for, starvation_trap, to_explicit, BackgroundJob, Family,
    FaultEvent, FaultModel, GenConfig, InferenceDist, OccupancyPattern, ScaleBounds, SizeDist,
    WorkloadCtx, WorkloadDist,
};
use topsched_testkit::seed::SEED_ENV;
use topsched_testkit::topsched_core::admission::PendingEntry;
use topsched_testkit::topsched_core::index::{ClusterSnapshot, Delta, DeltaBatch, IndexConfig};
use topsched_testkit::topsched_core::model::allocation::AllocationState;
use topsched_testkit::topsched_core::model::health::{ComponentRef, HealthState, Placeability};
use topsched_testkit::topsched_core::model::ids::{Revision, Timestamp};
use topsched_testkit::topsched_core::model::shape::ParallelDim;
use topsched_testkit::topsched_core::model::topology::{Endpoint, TopologyLevel};
use topsched_testkit::topsched_core::model::workload::{Workload, WorkloadKind};
use topsched_testkit::topsched_core::placement::request::{plan_workload, WorkloadPlan};
use topsched_testkit::topsched_core::topology::loader::from_spec;
use topsched_testkit::topsched_core::topology::{Topology, TopologySpec};
use topsched_testkit::topsched_runtime::testing::TenancyPreset;
use topsched_testkit::{ReproLine, Rng, Seed, TestkitError};

/// How many seeds each generator is run with.
const SEEDS: u64 = 10_000;

/// The first seed.
fn base() -> u64 {
    Seed::from_env_or(&[SEED_ENV], Seed::new(0)).get()
}

/// Runs `check` for every seed of the sweep, on all cores, and fails
/// with every seed whose output was invalid. Returns what the checks
/// counted, added up.
fn sweep(
    name: &str,
    check: impl Fn(Seed, &mut BTreeMap<&'static str, u64>) -> Result<(), String> + Sync,
) -> BTreeMap<&'static str, u64> {
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8) as u64;
    let next = AtomicU64::new(0);
    let results: Vec<(Vec<String>, BTreeMap<&'static str, u64>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut failures = Vec::new();
                    let mut counts = BTreeMap::new();
                    loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        if n >= SEEDS {
                            break;
                        }
                        let seed = Seed::new(base().wrapping_add(n));
                        if let Err(why) = check(seed, &mut counts) {
                            failures.push(format!("seed {seed}: {why}"));
                        }
                    }
                    (failures, counts)
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    });
    let mut failures: Vec<String> = Vec::new();
    let mut counts: BTreeMap<&'static str, u64> = BTreeMap::new();
    for (found, counted) in results {
        failures.extend(found);
        for (key, value) in counted {
            *counts.entry(key).or_default() += value;
        }
    }
    failures.sort();
    println!(
        "validity: {name}: {} of {SEEDS} seeds valid; {counts:?}",
        SEEDS - failures.len() as u64
    );
    assert!(
        failures.is_empty(),
        "{name}: {} of {SEEDS} seeds gave invalid output; the first:\n  {}\n  {}",
        failures.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n  "),
        ReproLine::new(Seed::new(base()), "gen_validity", "topsched-testkit")
    );
    counts
}

fn ensure(holds: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    if holds {
        Ok(())
    } else {
        Err(why())
    }
}

fn count(counts: &mut BTreeMap<&'static str, u64>, key: &'static str, by: u64) {
    *counts.entry(key).or_default() += by;
}

// ---------------------------------------------------------------------
// A pool of small clusters, for the generators that run on one
// ---------------------------------------------------------------------

/// Small clusters of every family, built once and shared by the sweeps
/// that run on a cluster: seed `n` uses cluster `n mod 64`.
fn pool() -> &'static [Arc<Topology>] {
    static POOL: std::sync::OnceLock<Vec<Arc<Topology>>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let mut rng = Rng::new(Seed::new(0xc1_u64).derive("pool"));
        (0..64)
            .map(|n| {
                let family = Family::ALL[n % 4];
                let spec = random_spec(&mut rng, family, ScaleBounds::new(8, 768)).unwrap();
                Arc::new(from_spec(&spec).unwrap())
            })
            .collect()
    })
}

fn cluster_of(seed: Seed) -> &'static Arc<Topology> {
    let pool = pool();
    &pool[(seed.get() % pool.len() as u64) as usize]
}

// ---------------------------------------------------------------------
// Specifications
// ---------------------------------------------------------------------

/// A size of `family` known to be legal, by the family's own formula,
/// drawn independently of the generator.
fn legal_size(family: Family, rng: &mut Rng) -> u64 {
    match family {
        Family::FatTree => {
            let k = 2 * rng.range_inclusive(1, 4);
            k * k * k / 4 * *rng.pick(&[1, 2, 4, 8]).unwrap()
        }
        Family::Hgx => 8 * rng.range_inclusive(1, 4) * rng.range_inclusive(1, 16),
        Family::Nvl72 => {
            rng.range_inclusive(1, 2)
                * rng.range_inclusive(1, 4)
                * rng.range_inclusive(1, 18)
                * *rng.pick(&[2, 4]).unwrap()
        }
        Family::DualPlane => {
            rng.range_inclusive(1, 8) * rng.range_inclusive(1, 16) * *rng.pick(&[4, 8]).unwrap()
        }
    }
}

#[test]
fn every_random_spec_builds_within_its_bounds() {
    sweep("random_spec", |seed, counts| {
        let mut rng = Rng::new(seed.derive("bounds"));
        let family = Family::ALL[(seed.get() % 4) as usize];
        let size = legal_size(family, &mut rng);
        // Bounds around a size the family can have: never unmeetable.
        let bounds = ScaleBounds::new(
            size / rng.range_inclusive(1, 3),
            size * rng.range_inclusive(1, 2),
        );
        let config = GenConfig::new(seed);
        let spec = random_spec(&mut config.topology_rng(), family, bounds)
            .map_err(|error| format!("{family:?} {bounds:?}: {error}"))?;
        let built = from_spec(&spec).map_err(|error| format!("{family:?}: {error}"))?;
        let gpus = built.gpu_count() as u64;
        ensure(bounds.contains(gpus), || {
            format!("{gpus} GPUs, not within {bounds:?}")
        })?;
        // The family is the one asked for, and its combination legal.
        let TopologySpec::Generated { generator } = &spec else {
            return Err("not a generated specification".into());
        };
        use topsched_testkit::topsched_core::topology::generators::GeneratorSpec as G;
        let legal = match (family, generator) {
            (Family::FatTree, G::FatTree(p)) => p.k % 2 == 0 && p.k >= 2,
            (Family::Hgx, G::HgxSuperpod(p)) => 8 % p.pcie_switches_per_node == 0,
            (Family::Nvl72, G::Nvl72Su(p)) => p.leaves_per_rail == p.racks_per_su,
            (Family::DualPlane, G::DualPlane(p)) => p.gpus_per_node % 4 == 0,
            _ => false,
        };
        ensure(legal, || format!("{family:?}: {generator:?}"))?;
        count(counts, "gpus", gpus);
        Ok(())
    });
}

#[test]
fn a_built_cluster_written_out_explicitly_is_the_same_cluster() {
    for topology in pool().iter().take(16) {
        let again = from_spec(&to_explicit(topology)).unwrap();
        assert_eq!(again.gpu_count(), topology.gpu_count());
        assert_eq!(again.link_count(), topology.link_count());
        assert_eq!(again.domain_count(), topology.domain_count());
        let a: Vec<_> = topology
            .gpus()
            .map(|g| (g.id, g.node, g.nvlink_domain))
            .collect();
        let b: Vec<_> = again
            .gpus()
            .map(|g| (g.id, g.node, g.nvlink_domain))
            .collect();
        assert_eq!(a, b);
        for (x, y) in topology.links().zip(again.links()) {
            assert_eq!(
                (x.a(), x.b(), x.bandwidth_mbps()),
                (y.a(), y.b(), y.bandwidth_mbps())
            );
        }
    }
}

/// The switch-to-switch links of `topology` that are more than a
/// spanning forest of its switches needs: how many can go without
/// cutting it in two.
fn cycle_rank(topology: &Topology) -> u64 {
    let mut parent: Vec<usize> = (0..topology.switch_count()).collect();
    fn root(parent: &mut [usize], mut at: usize) -> usize {
        while parent[at] != at {
            parent[at] = parent[parent[at]];
            at = parent[at];
        }
        at
    }
    let mut spare = 0;
    for link in topology.links() {
        if let (Endpoint::Switch(a), Endpoint::Switch(b)) = (link.a(), link.b()) {
            let (a, b) = (
                root(&mut parent, a.get() as usize),
                root(&mut parent, b.get() as usize),
            );
            if a == b {
                spare += 1;
            } else {
                parent[a] = b;
            }
        }
    }
    spare
}

fn switch_links(topology: &Topology) -> Vec<(Endpoint, Endpoint)> {
    topology
        .links()
        .filter(|l| matches!((l.a(), l.b()), (Endpoint::Switch(_), Endpoint::Switch(_))))
        .map(|l| (l.a(), l.b()))
        .collect()
}

#[test]
fn every_irregular_cluster_builds_and_lost_only_switch_links() {
    sweep("irregular", |seed, counts| {
        let config = GenConfig::new(seed);
        let mut rng = config.topology_rng();
        let family = Family::ALL[(seed.get() % 4) as usize];
        let spec =
            random_spec(&mut rng, family, ScaleBounds::new(8, 256)).map_err(|e| e.to_string())?;
        let original = from_spec(&spec).map_err(|e| e.to_string())?;
        let drop_bp = rng.range_inclusive_u32(0, 4_000);
        let between = switch_links(&original).len() as u64;
        let wanted = between * u64::from(drop_bp) / 10_000;
        match irregular(&spec, &mut rng, drop_bp) {
            Ok(irregular) => {
                let built = from_spec(&irregular).map_err(|e| format!("does not build: {e}"))?;
                ensure(built.gpu_count() == original.gpu_count(), || {
                    "GPUs changed".into()
                })?;
                ensure(built.nic_count() == original.nic_count(), || {
                    "NICs changed".into()
                })?;
                ensure(
                    built.link_count() as u64 == original.link_count() as u64 - wanted,
                    || {
                        format!(
                            "{} links of {}, {wanted} to go",
                            built.link_count(),
                            original.link_count()
                        )
                    },
                )?;
                ensure(
                    switch_links(&built).len() as u64 == between - wanted,
                    || "links other than switch-to-switch went".into(),
                )?;
                // Every NIC still has its link.
                for nic in built.nics() {
                    ensure(!built.links_of(Endpoint::Nic(nic.id())).is_empty(), || {
                        format!("NIC {} lost its link", nic.id())
                    })?;
                }
                count(counts, "built", 1);
                count(counts, "links dropped", wanted);
            }
            Err(TestkitError::Unsatisfiable(why)) => {
                // Only where there was not that much to lose.
                let spare = cycle_rank(&original);
                ensure(wanted > spare, || {
                    format!("refused {wanted} of {between} links with {spare} to spare: {why}")
                })?;
                count(counts, "no redundancy to lose", 1);
            }
            Err(other) => return Err(other.to_string()),
        }
        Ok(())
    });
}

// ---------------------------------------------------------------------
// Occupancy and health
// ---------------------------------------------------------------------

/// The zones a clustered layout fills: as `occupancy` defines them.
fn zones(topology: &Topology) -> Option<TopologyLevel> {
    [TopologyLevel::SpineGroup, TopologyLevel::Leaf]
        .into_iter()
        .find(|level| topology.domains_at(*level).len() >= 2)
}

fn check_jobs(
    topology: &Arc<Topology>,
    jobs: &[BackgroundJob],
    pattern: OccupancyPattern,
    target_bp: u32,
    now: Timestamp,
) -> Result<(), String> {
    let total = topology.gpu_count() as u64;
    let snapshot = ClusterSnapshot::from_parts(
        topology.clone(),
        Arc::new(IndexConfig::default()),
        Revision::new(1),
        [],
        BackgroundJob::allocations(jobs),
        [],
    )
    .map_err(|error| format!("a snapshot refuses the jobs: {error}"))?;
    ensure(snapshot.check().is_empty(), || {
        "the recount disagrees".into()
    })?;
    let mut held = 0;
    for (n, job) in jobs.iter().enumerate() {
        let allocation = &job.allocation;
        ensure(allocation.id().as_str() == format!("bg-{n}"), || {
            format!("job {n} is {}", allocation.id())
        })?;
        ensure(allocation.workload().as_str() == format!("bg-{n}"), || {
            "its workload".into()
        })?;
        ensure(allocation.state() == AllocationState::Running, || {
            "not running".into()
        })?;
        ensure(job.started_at <= now && job.expected_end > now, || {
            format!(
                "{n}: {:?} to {:?} around {now:?}",
                job.started_at, job.expected_end
            )
        })?;
        let runtime = job.expected_end.saturating_sub(job.started_at).as_millis();
        ensure((1_800_000..=604_800_000).contains(&runtime), || {
            format!("runtime {runtime}")
        })?;
        // Every `group` ranks in one NVLink domain.
        let gpus = allocation.rank_gpus();
        ensure(
            job.group >= 1 && job.group <= 8 && job.group.is_power_of_two(),
            || format!("group {}", job.group),
        )?;
        for chunk in gpus.chunks(job.group as usize) {
            let domains: BTreeSet<_> = chunk
                .iter()
                .map(|gpu| topology.gpu(*gpu).unwrap().nvlink_domain)
                .collect();
            ensure(domains.len() == 1, || {
                format!("job {n}: a group over {domains:?}")
            })?;
        }
        held += gpus.len() as u64;
    }
    let domains = topology.domains_at(TopologyLevel::NvlinkDomain);
    let whole = domains
        .iter()
        .filter(|d| {
            snapshot.free(
                **d,
                &topology
                    .gpu(topology.gpus_in(**d)[0])
                    .unwrap()
                    .spec
                    .model()
                    .clone(),
            ) == topology.gpus_in(**d).len() as u32
        })
        .count();
    match pattern {
        OccupancyPattern::Adversarial => {
            // One GPU in every domain.
            ensure(held == domains.len() as u64, || {
                format!("{held} held of {} domains", domains.len())
            })?;
            ensure(whole == 0, || format!("{whole} domains whole"))?;
            ensure(
                jobs.iter().all(|job| job.allocation.ranks().len() <= 8),
                || "a job above 8".into(),
            )?;
        }
        _ => {
            // The target, within one job.
            let target = (total * u64::from(target_bp)).div_ceil(10_000);
            let last = jobs
                .last()
                .map_or(0, |job| job.allocation.ranks().len() as u64);
            ensure(
                held >= target && held - last < target.max(1) || (target == 0 && held == 0),
                || format!("{held} held for a target of {target}, the last job {last}"),
            )?;
            let sizes = match pattern {
                OccupancyPattern::Fragmented => 1..=4,
                _ => 1..=64,
            };
            for job in jobs {
                ensure(
                    sizes.contains(&(job.allocation.ranks().len() as u64)),
                    || format!("a job of {}", job.allocation.ranks().len()),
                )?;
            }
            if pattern == OccupancyPattern::Fragmented {
                // Few stay whole: at most those no job could reach.
                let untouched = (domains.len()).saturating_sub(jobs.len());
                ensure(whole <= untouched, || {
                    format!("{whole} whole after {} jobs", jobs.len())
                })?;
            }
            if pattern == OccupancyPattern::Clustered {
                if let Some(level) = zones(topology) {
                    // As few zones as the GPUs held need, and one more.
                    let used: BTreeSet<_> = jobs
                        .iter()
                        .flat_map(|job| job.allocation.gpus())
                        .filter_map(|gpu| topology.gpu_ancestor(gpu, level))
                        .collect();
                    // What a zone holds in tensor groups of the
                    // largest size: a domain of 30 GPUs holds three of
                    // eight, not thirty.
                    let largest = topology
                        .domains_at(TopologyLevel::NvlinkDomain)
                        .iter()
                        .map(|d| topology.gpus_in(*d).len() as u64)
                        .max()
                        .unwrap_or(1);
                    let group = 1_u64 << largest.min(8).ilog2();
                    let per_zone = topology
                        .domains_at(level)
                        .iter()
                        .map(|zone| {
                            topology
                                .domains_at(TopologyLevel::NvlinkDomain)
                                .iter()
                                .filter(|d| topology.ancestor(**d, level) == Some(*zone))
                                .map(|d| topology.gpus_in(*d).len() as u64 / group * group)
                                .sum::<u64>()
                        })
                        .min()
                        .unwrap_or(total);
                    let needed = held.div_ceil(per_zone.max(1));
                    ensure(used.len() as u64 <= needed + 1, || {
                        format!("{} zones for {held} GPUs, {per_zone} a zone", used.len())
                    })?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn every_occupancy_is_running_jobs_a_snapshot_takes_at_its_target() {
    sweep("occupancy", |seed, counts| {
        let config = GenConfig::new(seed);
        let topology = cluster_of(seed);
        let mut rng = config.occupancy_rng();
        let pattern = OccupancyPattern::ALL[(seed.get() / 64 % 4) as usize];
        let target_bp = rng.range_inclusive_u32(0, 9_800);
        let now = Timestamp::from_millis(1_000_000_000 + rng.below(1_000_000_000));
        let jobs =
            occupancy(topology, &mut rng, target_bp, pattern, now).map_err(|e| e.to_string())?;
        check_jobs(topology, &jobs, pattern, target_bp, now)?;
        count(counts, "jobs", jobs.len() as u64);
        count(
            counts,
            "gpus held",
            jobs.iter().map(|j| j.allocation.gpus().len() as u64).sum(),
        );
        Ok(())
    });
}

#[test]
fn every_health_noise_is_exact_and_a_snapshot_takes_it() {
    sweep("health_noise", |seed, counts| {
        let config = GenConfig::new(seed);
        let topology = cluster_of(seed);
        let mut rng = config.topology_rng();
        let degraded_bp = rng.range_inclusive_u32(0, 2_000);
        let excluded_bp = rng.range_inclusive_u32(0, 1_000);
        let records = health_noise(topology, &mut rng, degraded_bp, excluded_bp)
            .map_err(|e| e.to_string())?;
        let components: BTreeSet<ComponentRef> = records.iter().map(|r| r.component()).collect();
        ensure(components.len() == records.len(), || {
            "a component twice".into()
        })?;
        for (kind, total) in [
            ("gpu", topology.gpu_count()),
            ("nic", topology.nic_count()),
            ("link", topology.link_count()),
        ] {
            let of_kind = |r: &&_| {
                matches!(
                    (kind, r),
                    ("gpu", ComponentRef::Gpu(_))
                        | ("nic", ComponentRef::Nic(_))
                        | ("link", ComponentRef::Link(_))
                )
            };
            let mine: Vec<_> = records
                .iter()
                .filter(|r| of_kind(&&r.component()))
                .collect();
            let avoid = mine
                .iter()
                .filter(|r| r.placeability() == Placeability::Avoid)
                .count() as u64;
            let out = mine
                .iter()
                .filter(|r| r.placeability() == Placeability::Excluded)
                .count() as u64;
            let total = total as u64;
            ensure(avoid == total * u64::from(degraded_bp) / 10_000, || {
                format!("{kind}: {avoid} avoided")
            })?;
            ensure(out == total * u64::from(excluded_bp) / 10_000, || {
                format!("{kind}: {out} out")
            })?;
            ensure(
                mine.iter().all(|r| r.state() != HealthState::Healthy),
                || "a healthy record".into(),
            )?;
        }
        ClusterSnapshot::from_parts(
            topology.clone(),
            Arc::new(IndexConfig::default()),
            Revision::new(1),
            records.clone(),
            [],
            [],
        )
        .map_err(|e| format!("a snapshot refuses the records: {e}"))?;
        count(counts, "records", records.len() as u64);
        Ok(())
    });
}

// ---------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------

/// That `workload` is one the core takes for `ctx`.
fn check_workload(workload: &Workload, ctx: &WorkloadCtx) -> Result<(), String> {
    let (priorities, queues) = ctx.registries();
    let models = BTreeSet::from([ctx.model().clone()]);
    let entry = PendingEntry::from_workload(workload, &priorities, &queues, &models)
        .map_err(|e| format!("admission: {e}"))?;
    ensure(!entry.demand_models.is_empty(), || {
        "no model the cluster has".into()
    })?;
    let plan = plan_workload(workload).map_err(|e| format!("the plan: {e}"))?;
    let requests = match &plan {
        WorkloadPlan::Gang(gang) => gang.requests().to_vec(),
        WorkloadPlan::Replicas { request, .. } => vec![request.clone()],
    };
    for request in &requests {
        request.validate().map_err(|e| format!("a request: {e}"))?;
    }
    ensure(plan.total_gpus() == workload.total_gpus(), || {
        "the plan's GPUs".into()
    })?;
    // Deserializing goes through the constructor.
    let text = serde_json::to_string(workload).map_err(|e| e.to_string())?;
    let back: Workload = serde_json::from_str(&text).map_err(|e| format!("refused: {e}"))?;
    ensure(&back == workload, || "came back otherwise".into())
}

/// A distribution drawn from `rng`, within what the standard tenancy
/// allows.
fn random_dist(rng: &mut Rng) -> WorkloadDist {
    let min_exp = rng.range_inclusive_u32(0, 3);
    let max_exp = min_exp + rng.range_inclusive_u32(0, 5);
    let size = if rng.bernoulli_bp(5_000) {
        SizeDist::Pow2 {
            min_exp,
            max_exp,
            weights: (min_exp..=max_exp)
                .map(|_| rng.range_inclusive_u32(0, 9))
                .chain([1])
                .take((max_exp - min_exp + 1) as usize)
                .collect(),
        }
    } else {
        SizeDist::Explicit(
            (0..rng.range_inclusive(1, 5))
                .map(|_| {
                    (
                        rng.range_inclusive_u32(1, 96),
                        rng.range_inclusive_u32(1, 9),
                    )
                })
                .collect(),
        )
    };
    let mut size = size;
    if let SizeDist::Pow2 { weights, .. } = &mut size {
        if weights.iter().all(|w| *w == 0) {
            weights[0] = 1;
        }
    }
    WorkloadDist {
        training_bp: rng.range_inclusive_u32(0, 10_000),
        size,
        runtime_ms: LogUniform::new(1_000, 1_000 + rng.below(86_400_000)),
        priority_mix: vec![
            ("low".into(), rng.range_inclusive_u32(0, 5)),
            ("normal".into(), rng.range_inclusive_u32(1, 5)),
            ("high".into(), rng.range_inclusive_u32(0, 5)),
        ],
        queue_mix: vec![
            ("research-batch".into(), rng.range_inclusive_u32(0, 5)),
            ("research-prod".into(), rng.range_inclusive_u32(0, 5)),
            ("platform".into(), rng.range_inclusive_u32(1, 5)),
        ],
        inference: InferenceDist {
            replicas: (1, rng.range_inclusive_u32(1, 16)),
            tp_choices: vec![1, 2, 4, 8, 16],
        },
        spares_bp: rng.range_inclusive_u32(0, 10_000),
    }
}

#[test]
fn every_generated_workload_passes_admission_and_the_placer() {
    sweep("generate", |seed, counts| {
        let config = GenConfig::new(seed);
        let topology = cluster_of(seed);
        let mut ctx = WorkloadCtx::new(&config, topology, TenancyPreset::Standard)
            .map_err(|e| e.to_string())?;
        let mut rng = config.workloads_rng();
        let dist = if seed.get() % 2 == 0 {
            WorkloadDist::default()
        } else {
            random_dist(&mut rng)
        };
        let workloads =
            generate(&dist, &mut ctx, &mut rng, 20).map_err(|e| format!("{e}: {dist:?}"))?;
        let domain = ctx.gpus_per_nvlink_domain();
        for (i, workload) in workloads.iter().enumerate() {
            check_workload(workload, &ctx)?;
            ensure(
                workload.id().as_str() == format!("w-{:x}-{i}", seed.get()),
                || format!("ID {}", workload.id()),
            )?;
            let set = &workload.role_sets()[0];
            let shape = set.shape().ok_or("no shape")?;
            let comm = set.comm().ok_or("no traffic")?;
            let dims: Vec<ParallelDim> = comm.entries().keys().copied().collect();
            let degrees: Vec<ParallelDim> = ParallelDim::ALL
                .into_iter()
                .filter(|d| shape.degree(*d) > 1)
                .collect();
            ensure(dims == degrees, || {
                format!("traffic in {dims:?} for {shape:?}")
            })?;
            match workload.kind() {
                WorkloadKind::Training => {
                    let gpus = workload.total_gpus();
                    let sizes: Vec<u32> = match &dist.size {
                        SizeDist::Pow2 {
                            min_exp, max_exp, ..
                        } => (*min_exp..=*max_exp).map(|e| 1 << e).collect(),
                        SizeDist::Explicit(list) => list.iter().map(|(g, _)| *g).collect(),
                    };
                    ensure(sizes.contains(&gpus), || format!("{gpus} GPUs"))?;
                    let tp = shape.tp();
                    ensure(
                        tp.is_power_of_two() && tp <= domain.min(8) && gpus % tp == 0,
                        || format!("tp {tp}"),
                    )?;
                    ensure(
                        gpus / tp % 2 == 1
                            || tp == domain.min(8).next_power_of_two().min(8)
                            || tp * 2 > domain.min(8)
                            || gpus % (tp * 2) != 0,
                        || format!("tp {tp} is not the largest for {gpus} on {domain}"),
                    )?;
                    ensure([1, 2, 4, 8].contains(&shape.pp()), || "pp".into())?;
                    let runtime = workload
                        .lifecycle()
                        .expected_runtime()
                        .ok_or("no runtime")?;
                    ensure(
                        dist.runtime_ms.contains(runtime.as_millis()) || runtime.as_millis() == 1,
                        || "runtime".into(),
                    )?;
                    let spares = workload.spares().spares_per_gpus();
                    ensure(spares.is_none() || spares == Some((1, 64)), || {
                        format!("{spares:?}")
                    })?;
                    count(counts, "training", 1);
                    count(counts, "with spares", u64::from(spares.is_some()));
                }
                WorkloadKind::Inference => {
                    let (lo, hi) = dist.inference.replicas;
                    ensure((lo..=hi).contains(&set.replicas()), || "replicas".into())?;
                    ensure(set.gpus_per_replica() <= domain.max(1), || {
                        "a replica beyond a domain".into()
                    })?;
                    count(counts, "inference", 1);
                }
                other => return Err(format!("a {other:?} workload")),
            }
        }
        // A second call goes on numbering.
        let more = generate(&dist, &mut ctx, &mut rng, 1).map_err(|e| e.to_string())?;
        ensure(
            more[0].id().as_str() == format!("w-{:x}-20", seed.get()),
            || "numbering".into(),
        )?;
        Ok(())
    });
}

#[test]
fn every_shape_is_the_rules() {
    sweep("shape_for", |seed, counts| {
        let mut rng = Rng::new(seed);
        for _ in 0..50 {
            let gpus = rng.log_uniform(1, 4_096) as u32;
            let domain = *rng.pick(&[1, 2, 4, 8, 36, 72]).unwrap();
            let shape = shape_for(gpus, domain, &mut rng);
            ensure(shape.world_size() == gpus, || {
                format!("{shape:?} for {gpus}")
            })?;
            // tp: the largest power of two up to min(8, domain) that divides.
            let most = domain.min(8);
            let expected = (0..=3)
                .map(|e| 1u32 << e)
                .filter(|t| *t <= most && gpus.is_multiple_of(*t))
                .max()
                .unwrap();
            ensure(shape.tp() == expected, || {
                format!("tp {} for {gpus} on {domain}", shape.tp())
            })?;
            ensure(
                [1, 2, 4, 8].contains(&shape.pp())
                    && (gpus / shape.tp()).is_multiple_of(shape.pp()),
                || "pp".into(),
            )?;
            ensure(shape.ep() == 1 && shape.cp() == 1, || "ep or cp".into())?;
            count(counts, "shapes", 1);
        }
        Ok(())
    });
}

#[test]
fn every_trap_is_valid_and_what_it_says() {
    sweep("traps", |seed, counts| {
        let config = GenConfig::new(seed);
        let topology = cluster_of(seed);
        let mut ctx = WorkloadCtx::new(&config, topology, TenancyPreset::Standard)
            .map_err(|e| e.to_string())?;
        let domains = topology.domains_at(TopologyLevel::NvlinkDomain).len();
        let size = ctx.gpus_per_nvlink_domain();
        let set = match seed.get() % 3 {
            0 => {
                let set = fragmentation_trap(&mut ctx, topology).map_err(|e| e.to_string())?;
                ensure(set.len() == domains + 1, || {
                    format!("{} for {domains} domains", set.len())
                })?;
                ensure(set[..domains].iter().all(|w| w.total_gpus() == 1), || {
                    "a small job above 1".into()
                })?;
                let gang = set.last().unwrap();
                ensure(gang.role_sets()[0].gpus_per_replica() == size, || {
                    "the gang's groups".into()
                })?;
                set
            }
            1 => {
                let small = (seed.get() % 50) as u32;
                let set = starvation_trap(&mut ctx, topology, small).map_err(|e| e.to_string())?;
                ensure(set.len() == small as usize + 1, || "count".into())?;
                let classes: BTreeSet<_> = set[1..]
                    .iter()
                    .map(|w| w.priority_class().as_str().to_owned())
                    .collect();
                ensure(classes.iter().all(|c| c == "high"), || {
                    format!("{classes:?}")
                })?;
                ensure(set[0].priority_class().as_str() == "normal", || {
                    "the gang's class".into()
                })?;
                ensure(
                    set[0].total_gpus() as usize * 2 >= topology.gpu_count() - size as usize,
                    || "half the cluster".into(),
                )?;
                set
            }
            _ => {
                let set = quota_storm(&mut ctx).map_err(|e| e.to_string())?;
                for queue in ctx.queues() {
                    let asked: u32 = set
                        .iter()
                        .filter(|w| w.queue() == queue.id())
                        .map(Workload::total_gpus)
                        .sum();
                    ensure(asked == queue.quota().limit_for(ctx.model()), || {
                        format!("{} asked {asked}", queue.id())
                    })?;
                }
                ensure(
                    set.iter()
                        .all(|w| w.submitted_at() == set[0].submitted_at()),
                    || "not at once".into(),
                )?;
                set
            }
        };
        for workload in &set {
            check_workload(workload, &ctx)?;
        }
        count(counts, "workloads", set.len() as u64);
        Ok(())
    });
}

// ---------------------------------------------------------------------
// Faults
// ---------------------------------------------------------------------

/// Whether `component` is part of `topology`.
fn exists(topology: &Topology, component: ComponentRef) -> bool {
    match component {
        ComponentRef::Gpu(id) => topology.gpu(id).is_some(),
        ComponentRef::Nic(id) => topology.nic(id).is_some(),
        ComponentRef::Node(id) => topology.node(id).is_some(),
        ComponentRef::Link(id) => topology.link(id).is_some(),
        ComponentRef::Switch(id) => topology.switch(id).is_some(),
        ComponentRef::Plane(id) => topology.nics().any(|nic| nic.plane() == id),
        ComponentRef::Domain(id) => topology.domain(id).is_some(),
    }
}

#[test]
fn every_fault_plan_is_in_order_on_the_cluster_and_expands_into_records_a_snapshot_takes() {
    sweep("generate_plan", |seed, counts| {
        let config = GenConfig::new(seed);
        let topology = cluster_of(seed);
        // A rate high enough that a small cluster sees many faults in
        // two days, and the default now and then.
        let model = if seed.get() % 10 == 0 {
            FaultModel::default()
        } else {
            FaultModel {
                rate_per_million_gpu_hours: 20_000,
                correlated_bp: 1_000,
                mass_events_per_billion_gpu_hours: 500_000,
                ..FaultModel::default()
            }
        };
        let horizon = 2 * 24 * 60 * 60 * 1_000;
        let plan = generate_plan(&model, topology, horizon, &mut config.faults_rng());
        ensure(plan.is_sorted(), || "not in order".into())?;
        let mut snapshot = ClusterSnapshot::empty(
            topology.clone(),
            Arc::new(IndexConfig::default()),
            Revision::new(1),
        )
        .map_err(|e| e.to_string())?;
        let mut broken: BTreeMap<ComponentRef, u64> = BTreeMap::new();
        let mut revision = 1;
        for (time, event) in &plan.events {
            ensure(*time < horizon, || format!("{time} beyond the horizon"))?;
            match event {
                FaultEvent::GpuHealth { gpu, .. } => {
                    ensure(topology.gpu(*gpu).is_some(), || format!("GPU {gpu}"))?;
                    broken.insert(ComponentRef::Gpu(*gpu), *time);
                }
                FaultEvent::LinkDown { link } => {
                    ensure(topology.link(*link).is_some(), || format!("link {link}"))?;
                    broken.insert(ComponentRef::Link(*link), *time);
                }
                FaultEvent::NodeDown { node } => {
                    ensure(topology.node(*node).is_some(), || format!("node {node}"))?;
                    broken.insert(ComponentRef::Node(*node), *time);
                }
                FaultEvent::RackPower { nvlink_domain } => {
                    let found = topology.domain(*nvlink_domain).ok_or("no such rack")?;
                    ensure(found.level() == TopologyLevel::NvlinkDomain, || {
                        "not a rack".into()
                    })?;
                    for gpu in topology.gpus_in(*nvlink_domain) {
                        broken.insert(ComponentRef::Node(topology.gpu(*gpu).unwrap().node), *time);
                    }
                }
                FaultEvent::PlaneDown { plane } => {
                    ensure(exists(topology, ComponentRef::Plane(*plane)), || {
                        format!("plane {plane}")
                    })?;
                    broken.insert(ComponentRef::Plane(*plane), *time);
                }
                FaultEvent::FirmwareWave { model, share_bp } => {
                    ensure(topology.gpus().any(|g| g.spec.model() == model), || {
                        "a model not here".into()
                    })?;
                    ensure((1_000..=5_000).contains(share_bp), || "share".into())?;
                }
                FaultEvent::Repair { component } => {
                    ensure(exists(topology, *component), || format!("{component}"))?;
                    let since = broken
                        .get(component)
                        .ok_or_else(|| format!("{component} repaired before it broke"))?;
                    ensure(since <= time, || "a repair before its fault".into())?;
                }
                other => return Err(format!("an event no model makes: {other:?}")),
            }
            let records = expand(event, topology, Timestamp::from_millis(*time));
            if !records.is_empty() {
                revision += 1;
                let batch = DeltaBatch {
                    revision: Revision::new(revision),
                    deltas: records.into_iter().map(Delta::Health).collect(),
                };
                snapshot
                    .apply_in_place(&batch)
                    .map_err(|e| format!("{event:?}: {e}"))?;
            }
        }
        ensure(snapshot.check().is_empty(), || {
            "the recount disagrees".into()
        })?;
        // Arrivals are in time and within the horizon.
        ensure(
            plan.arrivals
                .windows(2)
                .all(|p| p[0].time_ms <= p[1].time_ms),
            || "arrivals".into(),
        )?;
        count(counts, "events", plan.events.len() as u64);
        count(counts, "arrivals", plan.arrivals.len() as u64);
        count(counts, "health records applied", revision - 1);
        Ok(())
    });
}
