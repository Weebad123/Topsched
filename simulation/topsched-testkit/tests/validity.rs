//! Validity of what the strategies produce, measured and asserted:
//! every value of every strategy is put through the core's own
//! validation, and all of them pass.
//!
//! "The core's validation" is, for each type, what the core itself
//! does before it trusts a value of it: the constructor, the
//! deserializer (which goes through the constructor), `validate`
//! where there is one, admission's check of a submission, the
//! placer's plan of a workload, and a snapshot's recount of a cluster.
//!
//! The seed is `TOPSCHED_SEED` if that is set; a failure prints the
//! line that runs the test again with it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::sync::Arc;

use proptest::prelude::*;
use serde::de::DeserializeOwned;
use serde::Serialize;

use topsched_testkit::seed::SEED_ENV;
use topsched_testkit::strategies::*;
use topsched_testkit::topsched_core::admission::PendingEntry;
use topsched_testkit::topsched_core::cycle::{PolicyRegistry, PolicySet, Signal};
use topsched_testkit::topsched_core::index::{ClusterSnapshot, Delta, DeltaBatch, IndexConfig};
use topsched_testkit::topsched_core::model::allocation::Allocation;
use topsched_testkit::topsched_core::model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, SparePolicy,
};
use topsched_testkit::topsched_core::model::gpu::{GpuModel, GpuSlice, GpuSpec};
use topsched_testkit::topsched_core::model::health::ComponentRef;
use topsched_testkit::topsched_core::model::ids::*;
use topsched_testkit::topsched_core::model::shape::{ParallelDim, ParallelismShape};
use topsched_testkit::topsched_core::model::tenancy::{PriorityClass, Queue, Quota, Tenant};
use topsched_testkit::topsched_core::model::workload::{LifecyclePolicy, Workload, WorkloadKind};
use topsched_testkit::topsched_core::placement::request::{plan_workload, WorkloadPlan};
use topsched_testkit::topsched_core::topology::loader::from_spec;
use topsched_testkit::topsched_core::topology::Topology;
use topsched_testkit::topsched_runtime::testing::ClusterPreset;
use topsched_testkit::{ReproLine, Seed, TestkitError};

/// The clusters small enough to draw many states of.
const SMALL: [ClusterPreset; 4] = [
    ClusterPreset::Tiny,
    ClusterPreset::HgxSu,
    ClusterPreset::Nvl72Su,
    ClusterPreset::Nvl72Two,
];

fn seed() -> Seed {
    Seed::from_env_or(&[SEED_ENV], Seed::new(0x7e57_ab1e))
}

fn topology(preset: ClusterPreset) -> Arc<Topology> {
    Arc::new(from_spec(&preset.topology_spec()).unwrap())
}

/// Draws `cases` values of `strategy`, checks each with `check`,
/// prints how many passed, and fails unless all did.
#[track_caller]
fn measure<S: Strategy>(
    name: &str,
    strategy: &S,
    cases: usize,
    check: impl Fn(&S::Value) -> Result<(), String>,
) -> Vec<S::Value> {
    let seed = seed().derive(name);
    let values = sample(strategy, seed, cases);
    let failures: Vec<String> = values
        .iter()
        .filter_map(|value| check(value).err().map(|why| format!("{why}: {value:?}")))
        .collect();
    println!(
        "validity: {name}: {} of {cases} valid",
        cases - failures.len()
    );
    assert!(
        failures.is_empty(),
        "{name}: {} of {cases} invalid; the first: {}\n  {}",
        failures.len(),
        failures[0].chars().take(2_000).collect::<String>(),
        ReproLine::new(crate::seed(), "validity", "topsched-testkit")
    );
    values
}

/// That `value` comes back from JSON as itself. Deserializing goes
/// through the type's constructor, so this is the constructor's
/// verdict on the value too.
fn round_trip<T: Serialize + DeserializeOwned + PartialEq + Debug>(
    value: &T,
) -> Result<(), String> {
    let text = serde_json::to_string(value).map_err(|error| format!("not written: {error}"))?;
    let back: T = serde_json::from_str(&text).map_err(|error| format!("refused: {error}"))?;
    if &back == value {
        Ok(())
    } else {
        Err(format!("came back as {back:?}"))
    }
}

fn ensure(holds: bool, what: impl FnOnce() -> String) -> Result<(), String> {
    if holds {
        Ok(())
    } else {
        Err(what())
    }
}

// ---------------------------------------------------------------------
// IDs and GPUs
// ---------------------------------------------------------------------

#[test]
fn every_name_id_is_a_name_its_type_takes() {
    macro_rules! check {
        ($($function:ident => $id:ident),*) => {$(
            let ids = measure(stringify!($function), &$function(), 300, |id| {
                let again = $id::new(id.as_str()).map_err(|error| error.to_string())?;
                ensure(&again == id, || "the constructor made another".into())?;
                ensure((1..=63).contains(&id.as_str().len()), || "the length".into())?;
                round_trip(id)
            });
            // Short and long, with hyphens and without.
            let lengths: BTreeSet<usize> = ids.iter().map(|id| id.as_str().len()).collect();
            assert!(lengths.contains(&1) || lengths.iter().next() < Some(&4), "{lengths:?}");
            assert!(lengths.iter().next_back() > Some(&50), "{lengths:?}");
            assert!(ids.iter().any(|id| id.as_str().contains('-')));
        )*};
    }
    check!(
        workload_id => WorkloadId,
        allocation_id => AllocationId,
        reservation_id => ReservationId,
        tenant_id => TenantId,
        project_id => ProjectId,
        queue_id => QueueId,
        priority_class_name => PriorityClassName
    );
}

#[test]
fn every_numeric_id_is_an_id() {
    macro_rules! check {
        ($($function:ident => $id:ident),*) => {$(
            let ids = measure(stringify!($function), &$function(), 300, |id| {
                ensure($id::new(id.get()) == *id, || "the constructor made another".into())?;
                round_trip(id)
            });
            let distinct: BTreeSet<_> = ids.iter().collect();
            assert!(distinct.len() > 250, "{} distinct", distinct.len());
        )*};
    }
    check!(
        gpu_id => GpuId,
        nic_id => NicId,
        node_id => NodeId,
        domain_id => DomainId,
        link_id => LinkId,
        switch_id => SwitchId,
        plane_id => PlaneId,
        rail_id => RailId
    );
}

#[test]
fn every_gpu_model_and_spec_is_one_the_model_takes() {
    let models = measure("gpu_model", &gpu_model(), 600, |model| {
        if let GpuModel::Other(name) = model {
            let again = GpuModel::other(name.clone()).map_err(|error| error.to_string())?;
            ensure(&again == model, || "the constructor made another".into())?;
        }
        round_trip(model)
    });
    let others = models
        .iter()
        .filter(|model| matches!(model, GpuModel::Other(_)))
        .count();
    // One in six, of 600: 100, and three standard deviations are 27.
    assert!((60..=140).contains(&others), "{others} other models");
    let distinct: BTreeSet<&GpuModel> = models.iter().collect();
    assert!(distinct.len() >= 5 + 50, "{} distinct", distinct.len());

    measure("gpu_spec", &gpu_spec(), 600, |spec| {
        let again = GpuSpec::new(
            spec.model().clone(),
            spec.memory_mib(),
            spec.nvlink_bandwidth_mbps(),
            spec.mig_capable(),
        )
        .map_err(|error| error.to_string())?;
        ensure(&again == spec, || "the constructor made another".into())?;
        ensure(spec.memory_mib() >= 1, || "no memory".into())?;
        round_trip(spec)
    });
}

// ---------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------

#[test]
fn every_shape_is_one_the_model_takes_within_its_world() {
    for (max_world, max_tp) in [
        (1, 1),
        (1, 8),
        (2, 8),
        (7, 4),
        (64, 8),
        (64, 1),
        (512, 8),
        (20_480, 8),
        (100, 1_000),
        (0, 0),
        (u32::MAX, u32::MAX),
    ] {
        let name = format!("parallelism_shape({max_world}, {max_tp})");
        let shapes = measure(&name, &parallelism_shape(max_world, max_tp), 400, |shape| {
            let again =
                ParallelismShape::new(shape.tp(), shape.pp(), shape.dp(), shape.ep(), shape.cp())
                    .map_err(|error| error.to_string())?;
            ensure(&again == shape, || "the constructor made another".into())?;
            ensure(shape.world_size() <= max_world.max(1), || {
                "the world".into()
            })?;
            ensure(shape.tp().is_power_of_two(), || {
                "tp is no power of two".into()
            })?;
            ensure(shape.tp() <= max_tp.max(1), || "tp above max_tp".into())?;
            ensure(
                shape.pp() >= 1 && shape.cp() >= 1 && shape.dp() >= 1,
                || "a zero".into(),
            )?;
            ensure(shape.dp() % shape.ep() == 0, || {
                "ep does not divide dp".into()
            })?;
            round_trip(shape)
        });
        // The room is used: the largest tp and a world near the bound
        // are both reached, where there is room for more than one
        // shape.
        if max_world >= 64 && max_tp >= 8 && max_world < u32::MAX {
            let top = max_tp.min(max_world);
            let top = 1 << top.ilog2();
            assert!(shapes.iter().any(|shape| shape.tp() == top), "{name}");
            assert!(shapes.iter().any(|shape| shape.is_single_gpu()), "{name}");
            assert!(
                shapes
                    .iter()
                    .any(|shape| shape.world_size() > max_world / 4),
                "{name}"
            );
            assert!(shapes.iter().any(|shape| shape.ep() > 1), "{name}");
            assert!(
                shapes.iter().any(|shape| shape.pp() > 1 && shape.cp() > 1),
                "{name}"
            );
        }
    }
}

#[test]
fn every_comm_profile_has_an_entry_for_each_dimension_above_one_and_no_other() {
    let pairs = parallelism_shape(512, 8)
        .prop_flat_map(|shape| comm_profile(shape).prop_map(move |profile| (shape, profile)));
    let drawn = measure("comm_profile", &pairs, 600, |(shape, profile)| {
        let expected: Vec<ParallelDim> = ParallelDim::ALL
            .into_iter()
            .filter(|dim| shape.degree(*dim) > 1)
            .collect();
        let found: Vec<ParallelDim> = profile.entries().keys().copied().collect();
        ensure(found == expected, || {
            format!("entries for {found:?}, not {expected:?}")
        })?;
        round_trip(profile)
    });
    assert!(drawn
        .iter()
        .any(|(_, profile)| profile.entries().is_empty()));
    assert!(drawn
        .iter()
        .any(|(_, profile)| profile.entries().len() == 5));
    assert!(drawn
        .iter()
        .flat_map(|(_, profile)| profile.entries().values())
        .any(|entry| entry.bytes_per_step > 1 << 30));
}

// ---------------------------------------------------------------------
// Constraints, preferences and the policies of a workload
// ---------------------------------------------------------------------

/// That `constraints` are valid, and that what they name is in
/// `topology`, if one is given.
fn check_constraints(constraints: &Constraints, topology: Option<&Topology>) -> Result<(), String> {
    constraints.validate().map_err(|error| error.to_string())?;
    round_trip(constraints)?;
    let Some(topology) = topology else {
        return ensure(
            constraints.require_domains().is_empty()
                && constraints.forbid_domains().is_empty()
                && constraints.plane().is_none()
                && constraints.slice().is_whole(),
            || "names what only a topology has".into(),
        );
    };
    ensure(
        topology
            .gpus()
            .any(|gpu| constraints.gpu().matches(&gpu.spec)),
        || "the selector matches no GPU".into(),
    )?;
    let domains = constraints
        .require_domains()
        .iter()
        .chain(constraints.forbid_domains());
    for selector in domains {
        check_selector(selector, topology)?;
    }
    if let Some(plane) = constraints.plane() {
        ensure(topology.nics().any(|nic| nic.plane() == plane), || {
            format!("there is no plane {plane}")
        })?;
    }
    if let GpuSlice::Mig(profile) = constraints.slice() {
        ensure(
            topology.gpus().any(|gpu| profile.fits_in(&gpu.spec)),
            || "the MIG slice fits no GPU".into(),
        )?;
        ensure(constraints.isolation() == IsolationLevel::Shared, || {
            "a MIG slice with isolation".into()
        })?;
    }
    Ok(())
}

fn check_selector(selector: &DomainSelector, topology: &Topology) -> Result<(), String> {
    let known = match selector {
        DomainSelector::ById(id) => topology.domain(*id).is_some(),
        DomainSelector::ByLabel { level, key, value } => topology
            .domains()
            .any(|domain| domain.level() == *level && domain.labels().get(key) == Some(value)),
    };
    ensure(known, || format!("there is no {selector}"))
}

#[test]
fn every_constraint_is_valid_and_names_what_its_topology_has() {
    for preset in SMALL {
        let topology = topology(preset);
        let name = format!("constraints({preset:?})");
        let drawn = measure(&name, &constraints(&topology), 400, |constraints| {
            check_constraints(constraints, Some(&topology))
        });
        // Domains are named, on both sides; planes too.
        assert!(
            drawn.iter().any(|c| !c.require_domains().is_empty()),
            "{name}"
        );
        assert!(
            drawn.iter().any(|c| !c.forbid_domains().is_empty()),
            "{name}"
        );
        assert!(drawn.iter().any(|c| c.plane().is_some()), "{name}");
        assert!(
            drawn
                .iter()
                .any(|c| c.isolation() != IsolationLevel::Shared),
            "{name}"
        );
        assert!(drawn.iter().any(|c| c.min_firmware().is_some()), "{name}");
        assert!(drawn.iter().any(|c| c.spread_across().is_some()), "{name}");
        assert!(
            drawn
                .iter()
                .any(|c| matches!(c.gpu(), GpuSelector::MinMemory { .. })),
            "{name}"
        );
        let mig = topology.gpus().any(|gpu| gpu.spec.mig_capable());
        assert_eq!(drawn.iter().any(|c| !c.slice().is_whole()), mig, "{name}");
    }

    let models = BTreeSet::from([GpuModel::H100Sxm, GpuModel::Gb200]);
    let drawn = measure(
        "constraints_for",
        &constraints_for(&models),
        400,
        |constraints| {
            check_constraints(constraints, None)?;
            let matches = |model: &GpuModel| match constraints.gpu() {
                GpuSelector::Model(asked) => asked == model,
                GpuSelector::AnyOf(asked) => asked.contains(model),
                GpuSelector::MinMemory { .. } => true,
            };
            ensure(models.iter().any(matches), || {
                "asks for a model the cluster lacks".into()
            })
        },
    );
    assert!(drawn
        .iter()
        .any(|c| matches!(c.gpu(), GpuSelector::AnyOf(_))));
    // With no model to go by, any model does.
    measure(
        "constraints_for(no models)",
        &constraints_for(&BTreeSet::new()),
        100,
        |c| check_constraints(c, None),
    );
}

#[test]
fn every_preference_names_only_what_its_topology_has() {
    let drawn = measure("preferences", &preferences(), 300, |preferences| {
        ensure(preferences.preferred_domains.is_empty(), || {
            "names a domain".into()
        })?;
        round_trip(preferences)
    });
    assert!(drawn
        .iter()
        .any(|p| p.max_oversubscribed_crossings.is_some()));
    for preset in SMALL {
        let topology = topology(preset);
        let name = format!("preferences_on({preset:?})");
        let drawn = measure(&name, &preferences_on(&topology), 300, |preferences| {
            for selector in &preferences.preferred_domains {
                check_selector(selector, &topology)?;
            }
            ensure(preferences.preferred_domains.len() <= 3, || {
                "too many".into()
            })?;
            round_trip(preferences)
        });
        assert!(
            drawn.iter().any(|p| !p.preferred_domains.is_empty()),
            "{name}"
        );
    }
}

#[test]
fn every_spare_and_lifecycle_policy_is_one_the_model_takes() {
    let drawn = measure("spare_policy", &spare_policy(), 400, |policy| {
        let again =
            SparePolicy::new(policy.spares_per_gpus()).map_err(|error| error.to_string())?;
        ensure(&again == policy, || "the constructor made another".into())?;
        round_trip(policy)
    });
    assert!(drawn.contains(&SparePolicy::NONE));
    assert!(drawn
        .iter()
        .any(|policy| policy.spares_per_gpus().is_some()));

    let drawn = measure("lifecycle_policy", &lifecycle_policy(), 400, |policy| {
        let again = LifecyclePolicy::new(
            policy.preemptible(),
            policy.checkpoint_grace(),
            policy.min_replicas(),
            policy.max_replicas(),
            policy.expected_runtime(),
        )
        .map_err(|error| error.to_string())?;
        ensure(&again == policy, || "the constructor made another".into())?;
        if let (Some(min), Some(max)) = (policy.min_replicas(), policy.max_replicas()) {
            ensure(min <= max, || "min above max".into())?;
        }
        round_trip(policy)
    });
    assert!(drawn
        .iter()
        .any(|policy| policy.min_replicas().is_some() && policy.max_replicas().is_some()));
    assert!(drawn
        .iter()
        .any(|policy| policy.expected_runtime().is_some()));
}

// ---------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------

/// That `workload` is one the core takes for `ctx`: the model, then
/// admission, then the placer.
fn check_workload(workload: &Workload, ctx: &TenancyCtx) -> Result<(), String> {
    // The model: deserializing goes through `Workload::new`.
    round_trip(workload)?;
    // Admission: the check of a submission.
    let (priorities, queues) = ctx.registries();
    let entry = PendingEntry::from_workload(workload, &priorities, &queues, ctx.models())
        .map_err(|error| format!("admission: {error}"))?;
    ensure(!entry.demand_models.is_empty(), || {
        "asks for no model the cluster has".into()
    })?;
    // The placer: the plan, and every request of it.
    let plan = plan_workload(workload).map_err(|error| format!("the plan: {error}"))?;
    let requests = match &plan {
        WorkloadPlan::Gang(gang) => gang.requests().to_vec(),
        WorkloadPlan::Replicas { request, .. } => vec![request.clone()],
    };
    for request in &requests {
        request
            .validate()
            .map_err(|error| format!("a request: {error}"))?;
    }
    ensure(plan.total_gpus() == workload.total_gpus(), || {
        "the plan is for another number of GPUs".into()
    })?;
    // The context's bounds.
    ensure(workload.total_gpus() <= ctx.max_gpus(), || {
        format!("{} GPUs", workload.total_gpus())
    })?;
    for set in workload.role_sets() {
        ensure(set.gpus_per_replica() <= ctx.max_tp(), || {
            "tp above max_tp".into()
        })?;
        ensure(set.gpus_per_replica().is_power_of_two(), || {
            "an odd group".into()
        })?;
        if let (Some(shape), Some(comm)) = (set.shape(), set.comm()) {
            for dim in comm.entries().keys() {
                ensure(shape.degree(*dim) > 1, || {
                    format!("traffic in {dim:?} of degree one")
                })?;
            }
        }
    }
    if workload.kind() == WorkloadKind::Inference {
        let replicas = workload.role_sets()[0].replicas();
        let lifecycle = workload.lifecycle();
        ensure(
            lifecycle.min_replicas().is_none_or(|min| min <= replicas)
                && lifecycle.max_replicas().is_none_or(|max| max >= replicas),
            || "replicas outside the lifecycle's bounds".into(),
        )?;
    }
    Ok(())
}

#[test]
fn every_workload_passes_the_model_admission_and_the_placer() {
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for preset in ClusterPreset::ALL {
        let ctx = TenancyCtx::standard(preset);
        let name = format!("workload({preset:?})");
        let drawn = measure(&name, &workload(&ctx), 500, |workload| {
            check_workload(workload, &ctx)
        });
        for workload in &drawn {
            *kinds.entry(format!("{:?}", workload.kind())).or_default() += 1;
        }
        // Every queue is used, and every class a queue allows.
        let queues: BTreeSet<&QueueId> = drawn.iter().map(Workload::queue).collect();
        assert_eq!(queues.len(), ctx.queues().len(), "{name}");
        let classes: BTreeSet<&PriorityClassName> =
            drawn.iter().map(Workload::priority_class).collect();
        assert_eq!(classes.len(), ctx.classes().len(), "{name}");
        // One role set and two; a shape given and left out; traffic
        // and none; spares and none.
        let sets = |n: usize| drawn.iter().any(|w| w.role_sets().len() == n);
        assert!(sets(1) && (sets(2) || ctx.max_gpus() < 2), "{name}");
        let any_set =
            |f: fn(&&topsched_testkit::topsched_core::model::workload::RoleSet) -> bool| {
                drawn.iter().flat_map(|w| w.role_sets()).any(|set| f(&set))
            };
        assert!(any_set(|set| set.shape().is_some()), "{name}");
        assert!(any_set(|set| set.shape().is_none()), "{name}");
        assert!(any_set(|set| set.comm().is_some()), "{name}");
        assert!(
            drawn.iter().any(|w| w.spares().spares_per_gpus().is_some()),
            "{name}"
        );
        // Small and large.
        assert!(drawn.iter().any(|w| w.total_gpus() == 1), "{name}");
        assert!(
            drawn
                .iter()
                .any(|w| w.total_gpus() > ctx.max_gpus() / 2 || ctx.max_gpus() < 4),
            "{name}"
        );
    }
    assert_eq!(kinds.len(), 4, "{kinds:?}");
    println!("validity: workload kinds over all presets: {kinds:?}");

    // A tenancy of the test's own: one queue that allows one of two
    // classes, two GPU models, and room for a single GPU.
    let model = GpuModel::other("lab-gpu").unwrap();
    let quota = Quota::new(
        BTreeMap::from([(model.clone(), 1)]),
        BTreeMap::from([(model.clone(), 2)]),
    )
    .unwrap();
    let class = |name: &str, value| PriorityClass {
        name: name.parse().unwrap(),
        value,
        preemptible: true,
        can_preempt: false,
    };
    let ctx = TenancyCtx::new(
        vec![Tenant {
            id: "lab".parse().unwrap(),
            display_name: "Lab".into(),
        }],
        vec![Queue::new(
            "bench".parse().unwrap(),
            "lab".parse().unwrap(),
            "bring-up".parse().unwrap(),
            1,
            quota,
            vec!["only".parse().unwrap()],
            None,
        )
        .unwrap()],
        vec![class("only", 1), class("other", 2)],
        BTreeSet::from([model, GpuModel::B300]),
        1,
        4,
    )
    .unwrap();
    let drawn = measure(
        "workload(one GPU, one class)",
        &workload(&ctx),
        300,
        |workload| {
            check_workload(workload, &ctx)?;
            ensure(workload.priority_class().as_str() == "only", || {
                "a class not allowed".into()
            })?;
            ensure(
                workload.total_gpus() == 1 && workload.role_sets().len() == 1,
                || "more than the one GPU".into(),
            )
        },
    );
    assert_eq!(drawn.len(), 300);
}

#[test]
fn a_tenancy_nothing_can_be_made_for_is_refused() {
    let good = TenancyCtx::standard(ClusterPreset::Tiny);
    let make = |queues: Vec<Queue>, classes: Vec<PriorityClass>, models, max_gpus, max_tp| {
        TenancyCtx::new(
            good.tenants().to_vec(),
            queues,
            classes,
            models,
            max_gpus,
            max_tp,
        )
    };
    let queues = || good.queues().to_vec();
    let classes = || good.classes().to_vec();
    let models = || good.models().clone();
    assert!(make(queues(), classes(), models(), 16, 1).is_ok());
    for (what, made) in [
        ("no queue", make(Vec::new(), classes(), models(), 16, 1)),
        (
            "no model",
            make(queues(), classes(), BTreeSet::new(), 16, 1),
        ),
        ("no GPU", make(queues(), classes(), models(), 0, 1)),
        ("no group", make(queues(), classes(), models(), 16, 0)),
        // The queues allow classes that are not there.
        ("no class", make(queues(), Vec::new(), models(), 16, 1)),
    ] {
        assert!(
            matches!(made, Err(TestkitError::Unsatisfiable(_))),
            "{what}: {made:?}"
        );
    }
}

// ---------------------------------------------------------------------
// Health, signals, policy
// ---------------------------------------------------------------------

#[test]
fn every_health_record_is_of_a_component_its_topology_has() {
    for preset in [
        ClusterPreset::Tiny,
        ClusterPreset::HgxSu,
        ClusterPreset::Nvl72Su,
    ] {
        let topology = topology(preset);
        let config = Arc::new(IndexConfig::default());
        let empty =
            ClusterSnapshot::empty(topology.clone(), config.clone(), Revision::new(1)).unwrap();
        let name = format!("health_record({preset:?})");
        let drawn = measure(&name, &health_record(&topology), 300, |record| {
            round_trip(record)?;
            // A snapshot takes it, as a delta and as a part.
            let batch = DeltaBatch {
                revision: Revision::new(2),
                deltas: vec![Delta::Health(record.clone())],
            };
            let applied = empty
                .apply(&batch)
                .map_err(|error| format!("as a delta: {error}"))?;
            ensure(applied.check().is_empty(), || "the indexes disagree".into())?;
            ClusterSnapshot::from_parts(
                topology.clone(),
                config.clone(),
                Revision::new(1),
                [record.clone()],
                [],
                [],
            )
            .map(|_| ())
            .map_err(|error| format!("as a part: {error}"))
        });
        // Every kind of component is reached.
        let kinds: BTreeSet<&'static str> = drawn
            .iter()
            .map(|record| match record.component() {
                ComponentRef::Gpu(_) => "gpu",
                ComponentRef::Nic(_) => "nic",
                ComponentRef::Node(_) => "node",
                ComponentRef::Link(_) => "link",
                ComponentRef::Switch(_) => "switch",
                ComponentRef::Plane(_) => "plane",
                ComponentRef::Domain(_) => "domain",
            })
            .collect();
        assert_eq!(kinds.len(), 7, "{name}: {kinds:?}");
    }
}

#[test]
fn every_signal_is_about_the_ids_it_was_given() {
    // The IDs of a cluster with allocations in it.
    let states = sample(
        &cluster_state(ClusterPreset::HgxSu),
        seed().derive("signal-ids"),
        8,
    );
    let (_, snapshot) = states
        .iter()
        .max_by_key(|(_, snapshot)| snapshot.allocations().len())
        .unwrap();
    let ids = SignalIds::of(snapshot);
    assert!(!ids.allocations.is_empty() && !ids.workloads.is_empty() && !ids.gpus.is_empty());

    let drawn = measure("signal", &signal(&ids), 600, |signal| {
        round_trip(signal)?;
        if let Some(allocation) = signal.allocation() {
            ensure(ids.allocations.contains(allocation), || {
                "an unknown allocation".into()
            })?;
        }
        if let Some(workload) = signal.workload() {
            ensure(ids.workloads.contains(workload), || {
                "an unknown workload".into()
            })?;
        }
        match signal {
            Signal::SpareSwap { failed_gpu, .. } => {
                ensure(ids.gpus.contains(failed_gpu), || "an unknown GPU".into())
            }
            Signal::ScaleReplicas { replicas, .. } => {
                ensure(*replicas >= 1, || "no replicas".into())
            }
            _ => Ok(()),
        }
    });
    let kinds: BTreeSet<&'static str> = drawn.iter().map(Signal::kind).collect();
    assert_eq!(kinds.len(), 12, "{kinds:?}");

    // With no IDs to go by, a signal is about any.
    let drawn = measure(
        "signal(no ids)",
        &signal(&SignalIds::default()),
        300,
        round_trip,
    );
    let kinds: BTreeSet<&'static str> = drawn.iter().map(Signal::kind).collect();
    assert_eq!(kinds.len(), 12, "{kinds:?}");
}

#[test]
fn every_policy_passes_its_own_check_and_makes_a_registry() {
    let drawn = measure("policy_config", &policy_config(), 500, |policy| {
        policy.validate().map_err(|error| error.to_string())?;
        round_trip(policy)?;
        // What an engine does with a stored policy.
        PolicyRegistry::new(PolicySet::builtin(policy.clone()))
            .map(|_| ())
            .map_err(|error| format!("no registry: {error}"))
    });
    // Both ways of every switch, and policies that differ.
    type Switch = fn(&topsched_testkit::topsched_core::cycle::PolicyConfig) -> bool;
    let switches: [Switch; 6] = [
        |p| p.preemption_enabled,
        |p| p.reservations_enabled,
        |p| p.backfill_enabled,
        |p| p.inference_first,
        |p| p.tie_shuffle,
        |p| p.placement.allow_avoid_gpus,
    ];
    for switch in switches {
        assert!(drawn.iter().any(switch) && !drawn.iter().all(switch));
    }
    let fingerprints: BTreeSet<u64> = drawn
        .iter()
        .map(|policy| PolicySet::builtin(policy.clone()).fingerprint())
        .collect();
    assert_eq!(
        fingerprints.len(),
        drawn.len(),
        "no two policies are the same"
    );
    assert!(drawn
        .iter()
        .any(|policy| !policy.admission.queue_policies.is_empty()));
    assert!(drawn
        .iter()
        .any(|policy| !policy.index.per_kind_share_bp.is_empty()));
}

// ---------------------------------------------------------------------
// Allocations and clusters
// ---------------------------------------------------------------------

/// The GPUs of `snapshot` nobody holds.
fn free_gpus(snapshot: &ClusterSnapshot) -> BTreeSet<GpuId> {
    snapshot
        .topology()
        .gpus()
        .map(|gpu| gpu.id)
        .filter(|gpu| snapshot.occupancy(*gpu).is_free())
        .collect()
}

/// That `allocation` is one of `workload` on GPUs of `free`, and one
/// `snapshot` takes.
fn check_allocation(
    allocation: &Allocation,
    workload: &Workload,
    free: &BTreeSet<GpuId>,
    snapshot: &ClusterSnapshot,
) -> Result<(), String> {
    let topology = snapshot.topology();
    // The model: deserializing goes through `Allocation::new`.
    round_trip(allocation)?;
    ensure(allocation.workload() == workload.id(), || {
        "another's".into()
    })?;
    // The workload's GPUs, role set by role set, and its spares.
    let ranks = allocation.ranks();
    ensure(ranks.len() as u32 == workload.total_gpus(), || {
        format!("{} ranks for {} GPUs", ranks.len(), workload.total_gpus())
    })?;
    let mut at = 0;
    for set in workload.role_sets() {
        for rank in &ranks[at..at + set.total_gpus() as usize] {
            ensure(rank.role == set.name(), || {
                format!("rank {} is a {}", rank.rank, rank.role)
            })?;
        }
        at += set.total_gpus() as usize;
    }
    let spares = workload.spares().spares_for(workload.total_gpus());
    ensure(allocation.spares().len() as u32 == spares, || {
        format!("{} spares, not {spares}", allocation.spares().len())
    })?;
    // Only free GPUs the workload accepts, each once.
    let gpus = allocation.gpus();
    let distinct: BTreeSet<&GpuId> = gpus.iter().collect();
    ensure(distinct.len() == gpus.len(), || "a GPU twice".into())?;
    for gpu in &gpus {
        ensure(free.contains(gpu), || format!("GPU {gpu} is not free"))?;
        let found = topology.gpu(*gpu).ok_or("a GPU the topology lacks")?;
        ensure(workload.constraints().gpu().matches(&found.spec), || {
            format!("GPU {gpu} is not of a model asked for")
        })?;
    }
    // Every rank's NIC is beside its GPU, and every rank GPU is in
    // the partition of its own NVLink domain.
    for rank in ranks {
        let nic = rank.nic.ok_or("a rank without a NIC")?;
        ensure(topology.nics_of(rank.gpu).contains(&nic), || {
            format!("NIC {nic} is not beside GPU {}", rank.gpu)
        })?;
        let domain = topology.gpu(rank.gpu).ok_or("no such GPU")?.nvlink_domain;
        let claimed = allocation
            .partitions()
            .iter()
            .any(|claim| claim.nvlink_domain() == domain && claim.gpus().contains(&rank.gpu));
        ensure(claimed, || {
            format!("GPU {} is in no partition of its domain", rank.gpu)
        })?;
    }
    // The snapshot takes it, and its indexes are right after.
    let batch = DeltaBatch {
        revision: snapshot
            .revision()
            .checked_next()
            .ok_or("no next revision")?,
        deltas: vec![Delta::AddAllocation(allocation.clone())],
    };
    let applied = snapshot
        .apply(&batch)
        .map_err(|error| format!("the snapshot refuses it: {error}"))?;
    ensure(applied.check().is_empty(), || "the indexes disagree".into())
}

#[test]
fn every_allocation_is_of_its_workload_on_free_gpus_and_a_snapshot_takes_it() {
    let seed = seed();
    let mut tally = (0_usize, 0_usize, 0_usize);
    let mut states_seen = BTreeSet::new();
    let mut scattered = 0;
    for preset in [ClusterPreset::HgxSu, ClusterPreset::Nvl72Su] {
        let ctx = TenancyCtx::standard(preset);
        let states = sample(&cluster_state(preset), seed.derive("allocation-states"), 24);
        let workloads = sample(&workload(&ctx), seed.derive("allocation-workloads"), 24 * 8);
        for (index, workload) in workloads.iter().enumerate() {
            let (topology, snapshot) = &states[index % states.len()];
            let free = free_gpus(snapshot);
            let needed =
                workload.total_gpus() + workload.spares().spares_for(workload.total_gpus());
            match allocation_on(topology, &free, workload) {
                // Refused exactly when the free GPUs do not suffice:
                // every GPU of a preset is of the one model.
                Err(TestkitError::Unsatisfiable(why)) => {
                    assert!(needed as usize > free.len(), "{why}");
                    tally.2 += 1;
                }
                Err(other) => panic!("{other}"),
                Ok(strategy) => {
                    assert!(needed as usize <= free.len());
                    let name = format!("allocation-{preset:?}-{index}");
                    for allocation in sample(&strategy, seed.derive(&name), 4) {
                        tally.0 += 1;
                        match check_allocation(&allocation, workload, &free, snapshot) {
                            Ok(()) => tally.1 += 1,
                            Err(why) => panic!(
                                "{name}: {why}: {allocation:?}\n  {}",
                                ReproLine::new(seed, "every_allocation", "topsched-testkit")
                            ),
                        }
                        states_seen.insert(format!("{:?}", allocation.state()));
                        let gpus = allocation.gpus();
                        let run = gpus
                            .windows(2)
                            .all(|pair| free.range(pair[0]..pair[1]).count() == 1);
                        scattered += usize::from(!run);
                    }
                }
            }
        }
    }
    println!(
        "validity: allocation_on: {} of {} valid; {} workloads did not fit what was free; {} \
         scattered; states {states_seen:?}",
        tally.1, tally.0, tally.2, scattered
    );
    assert_eq!(tally.0, tally.1);
    assert!(tally.0 >= 1_000, "{tally:?}");
    // Both outcomes occur, every state is drawn, and so are both
    // ways of choosing GPUs.
    assert!(tally.2 > 0, "{tally:?}");
    assert_eq!(states_seen.len(), 7, "{states_seen:?}");
    assert!(scattered > 100 && scattered < tally.0 - 100, "{scattered}");
}

/// That `snapshot` is a consistent state of `topology`.
fn check_state(topology: &Arc<Topology>, snapshot: &ClusterSnapshot) -> Result<(), String> {
    ensure(Arc::ptr_eq(topology, snapshot.topology()), || {
        "another topology".into()
    })?;
    // The indexes are what a recount gives.
    let mismatches = snapshot.check();
    ensure(mismatches.is_empty(), || {
        format!("{} index mismatches", mismatches.len())
    })?;
    // No GPU is held twice, and what is held is what is not free.
    let mut held = BTreeSet::new();
    for allocation in snapshot.allocations().values() {
        if allocation.state().is_terminal() {
            continue;
        }
        for gpu in allocation.gpus() {
            ensure(held.insert(gpu), || format!("GPU {gpu} is held twice"))?;
            ensure(!snapshot.occupancy(gpu).is_free(), || {
                format!("GPU {gpu} is held and free")
            })?;
        }
    }
    let free = free_gpus(snapshot);
    ensure(free.len() + held.len() == topology.gpu_count(), || {
        format!(
            "{} free and {} held of {}",
            free.len(),
            held.len(),
            topology.gpu_count()
        )
    })?;
    ensure(held.len() * 100 <= topology.gpu_count() * 95, || {
        "more than 95 % held".into()
    })?;
    ensure(snapshot.reservations().is_empty(), || {
        "a reservation".into()
    })?;
    // And the core builds the same from the same parts.
    let rebuilt = ClusterSnapshot::from_parts(
        topology.clone(),
        snapshot.config().clone(),
        snapshot.revision(),
        snapshot.health().records().cloned(),
        snapshot.allocations().values().cloned(),
        [],
    )
    .map_err(|error| format!("the parts are refused: {error}"))?;
    ensure(rebuilt.allocations() == snapshot.allocations(), || {
        "other allocations".into()
    })
}

#[test]
fn every_cluster_state_is_one_a_recount_agrees_with() {
    for (preset, cases) in [
        (ClusterPreset::Tiny, 150),
        (ClusterPreset::HgxSu, 80),
        (ClusterPreset::Nvl72Su, 50),
        (ClusterPreset::Nvl72Two, 30),
        (ClusterPreset::HgxLarge, 3),
    ] {
        let name = format!("cluster_state({preset:?})");
        let drawn = measure(
            &name,
            &cluster_state(preset),
            cases,
            |(topology, snapshot)| {
                ensure(topology.gpu_count() as u32 == preset.gpu_count(), || {
                    "the wrong cluster".into()
                })?;
                check_state(topology, snapshot)
            },
        );
        // One topology for all of them.
        assert!(drawn
            .iter()
            .all(|(topology, _)| Arc::ptr_eq(topology, &drawn[0].0)));
        let fill = |snapshot: &ClusterSnapshot| {
            (snapshot.topology().gpu_count() - free_gpus(snapshot).len()) * 100
                / snapshot.topology().gpu_count()
        };
        let fills: Vec<usize> = drawn.iter().map(|(_, snapshot)| fill(snapshot)).collect();
        let records: usize = drawn
            .iter()
            .map(|(_, snapshot)| snapshot.health().records().count())
            .sum();
        let allocations: usize = drawn.iter().map(|(_, s)| s.allocations().len()).sum();
        let ended = drawn
            .iter()
            .flat_map(|(_, snapshot)| snapshot.allocations().values())
            .filter(|allocation| allocation.state().is_terminal())
            .count();
        println!(
            "validity: {name}: {allocations} allocations ({ended} ended), {records} health \
             records; from {} % to {} % of the GPUs held",
            fills.iter().min().unwrap(),
            fills.iter().max().unwrap()
        );
        if cases >= 30 {
            // Nearly empty to nearly full, with health records.
            assert!(
                fills.iter().min() < Some(&20) && fills.iter().max() > Some(&75),
                "{name}"
            );
            assert!(ended > 0, "{name}");
            assert!(records > 0 || preset == ClusterPreset::Tiny, "{name}");
        }
    }
}

#[test]
fn a_state_is_drawn_of_any_topology_and_its_ids_are_its_own() {
    let topology = topology(ClusterPreset::Nvl72Su);
    let drawn = measure(
        "cluster_state_on",
        &cluster_state_on(topology.clone()),
        20,
        |state| {
            ensure(Arc::ptr_eq(&state.0, &topology), || {
                "another topology".into()
            })?;
            check_state(&state.0, &state.1)
        },
    );
    for (_, snapshot) in &drawn {
        let ids = SignalIds::of(snapshot);
        assert_eq!(ids.allocations.len(), snapshot.allocations().len());
        assert!(ids.workloads.len() <= ids.allocations.len());
        assert!(ids.gpus.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
