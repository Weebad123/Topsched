//! [proptest](mod@proptest) strategies for the core's types.
//!
//! Every strategy here is **valid by construction**: what it produces
//! passes the core's own checks, always, without anything being
//! filtered out and drawn again. And every one **shrinks toward small
//! values**: a failing case is reduced to short names, low numbers,
//! the first variant of an enum, an empty cluster.
//!
//! | Strategy | Produces | Valid means |
//! | --- | --- | --- |
//! | [`workload_id`] and the six other name IDs | A name ID | The type's own constructor takes it. |
//! | [`gpu_id`] and the seven other numeric IDs | A numeric ID | Any number is one. |
//! | [`gpu_model`], [`gpu_spec`] | A GPU model, a GPU specification | [`GpuModel::other`], [`GpuSpec::new`]. |
//! | [`parallelism_shape`] | A shape within a world size | [`ParallelismShape::new`]. |
//! | [`comm_profile`] | The traffic of a shape | An entry for every dimension of degree above one, and for no other. |
//! | [`constraints`], [`constraints_for`] | Constraints | [`Constraints::validate`]; what they name exists in the topology. |
//! | [`preferences`], [`preferences_on`] | Preferences | What they name exists in the topology. |
//! | [`spare_policy`], [`lifecycle_policy`] | The two policies of a workload | [`SparePolicy::new`], [`LifecyclePolicy::new`]. |
//! | [`workload`] | A workload for a tenancy | [`Workload::new`]; admission takes it into its queue; the placer can plan it. |
//! | [`health_record`] | The health of a component | The component is in the topology. |
//! | [`signal`] | A signal | It is about IDs that were given. |
//! | [`policy_config`] | A policy | [`PolicyConfig::validate`]. |
//! | [`allocation_on`] | An allocation of a workload on free GPUs | [`Allocation::new`]; only free GPUs the workload accepts; a snapshot takes it. |
//! | [`cluster_state`], [`cluster_state_on`] | A cluster with random occupancy and health | [`ClusterSnapshot::from_parts`] takes it, and its indexes are what a recount gives. |
//!
//! # Seeds
//!
//! [`runner`] makes a proptest runner that follows from a [`Seed`],
//! and [`sample`] draws values with one: the same seed, the same
//! values. Inside `proptest!` the strategies are used as any others.
//!
//! ```
//! use proptest::prelude::*;
//! use topsched_testkit::strategies::{parallelism_shape, sample};
//! use topsched_testkit::Seed;
//!
//! // Drawn by hand, from a seed.
//! let shapes = sample(&parallelism_shape(64, 8), Seed::new(1), 10);
//! assert!(shapes.iter().all(|shape| shape.world_size() <= 64));
//!
//! // Or in a property.
//! proptest!(|(shape in parallelism_shape(64, 8))| {
//!     prop_assert!(shape.tp().is_power_of_two());
//! });
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use proptest::collection::{btree_map, vec};
use proptest::prelude::*;
use proptest::sample::{select, subsequence};
use proptest::strategy::{Union, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

use topsched_core::admission::ordering::OrderingPolicy;
use topsched_core::admission::queue::CheckState;
use topsched_core::admission::{AdmissionConfig, PriorityRegistry, QueueRegistry};
use topsched_core::cycle::{PolicyConfig, Signal};
use topsched_core::index::{ClusterSnapshot, IndexConfig};
use topsched_core::placement::{Budget, PlacementConfig};
use topsched_model::allocation::{
    Allocation, AllocationState, IsolationClaim, PartitionClaim, RankAssignment,
};
use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, PlacementBias, Preferences,
    SparePolicy,
};
use topsched_model::gpu::{GpuModel, GpuSlice, GpuSpec, MigProfile};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, DurationMs, Epoch, GpuId, LinkId, NicId, NodeId, PlaneId,
    PriorityClassName, ProjectId, QueueId, RailId, ReservationId, Revision, SwitchId, TenantId,
    Timestamp, WorkloadId,
};
use topsched_model::shape::{Collective, CommEntry, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::tenancy::{PriorityClass, Queue, Tenant};
use topsched_model::topology::{LinkKind, TopologyLevel};
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset};
use topsched_topology::Topology;

use crate::seed::{Rng, Seed};
use crate::{Result, TestkitError};

/// What a strategy says when the core refuses a value it built: a bug
/// in the strategy, never in what was drawn.
const VALID: &str = "valid by construction";

// ---------------------------------------------------------------------
// Seeds
// ---------------------------------------------------------------------

/// A proptest runner whose every draw follows from `seed`, for `cases`
/// cases. It keeps no file of failures: the seed is the record.
#[must_use]
pub fn runner(seed: Seed, cases: u32) -> TestRunner {
    let mut bytes = [0_u8; 32];
    for (part, chunk) in bytes.chunks_mut(8).enumerate() {
        let word = seed.derive(&format!("proptest-{part}")).get();
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    let config = Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    };
    TestRunner::new_with_rng(config, TestRng::from_seed(RngAlgorithm::ChaCha, &bytes))
}

/// `count` values of `strategy`, drawn with a [`runner`] of `seed`:
/// the same seed, the same values.
///
/// # Panics
///
/// If the strategy rejects what it draws too often to produce a
/// value. None of this module's does: they filter nothing.
pub fn sample<S: Strategy>(strategy: &S, seed: Seed, count: usize) -> Vec<S::Value> {
    let mut runner = runner(seed, u32::try_from(count).unwrap_or(u32::MAX));
    (0..count)
        .map(|_| {
            strategy
                .new_tree(&mut runner)
                .expect("the strategy produces a value")
                .current()
        })
        .collect()
}

// ---------------------------------------------------------------------
// IDs
// ---------------------------------------------------------------------

/// A name as the model's name IDs have it: 1 to 63 characters of
/// `[a-z0-9-]` that begin and end with a letter or digit.
const NAME: &str = "[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?";

/// A short name of the same form, for what is only a label.
const SHORT_NAME: &str = "[a-z0-9]([a-z0-9-]{0,10}[a-z0-9])?";

fn name() -> impl Strategy<Value = String> {
    proptest::string::string_regex(NAME).expect("the pattern is a regular expression")
}

fn short_name() -> impl Strategy<Value = String> {
    proptest::string::string_regex(SHORT_NAME).expect("the pattern is a regular expression")
}

macro_rules! name_ids {
    ($($(#[$meta:meta])* $function:ident => $id:ident;)*) => {$(
        $(#[$meta])*
        pub fn $function() -> impl Strategy<Value = $id> {
            name().prop_map(|name| $id::new(name).expect(VALID))
        }
    )*};
}

name_ids! {
    /// Any workload ID.
    workload_id => WorkloadId;
    /// Any allocation ID.
    allocation_id => AllocationId;
    /// Any reservation ID.
    reservation_id => ReservationId;
    /// Any tenant ID.
    tenant_id => TenantId;
    /// Any project ID.
    project_id => ProjectId;
    /// Any queue ID.
    queue_id => QueueId;
    /// Any priority class name.
    priority_class_name => PriorityClassName;
}

macro_rules! numeric_ids {
    ($($(#[$meta:meta])* $function:ident => $id:ident($int:ty);)*) => {$(
        $(#[$meta])*
        pub fn $function() -> impl Strategy<Value = $id> {
            any::<$int>().prop_map($id::new)
        }
    )*};
}

numeric_ids! {
    /// Any GPU ID: of no topology in particular.
    gpu_id => GpuId(u32);
    /// Any NIC ID: of no topology in particular.
    nic_id => NicId(u32);
    /// Any node ID: of no topology in particular.
    node_id => NodeId(u32);
    /// Any domain ID: of no topology in particular.
    domain_id => DomainId(u32);
    /// Any link ID: of no topology in particular.
    link_id => LinkId(u32);
    /// Any switch ID: of no topology in particular.
    switch_id => SwitchId(u32);
    /// Any plane ID: of no topology in particular.
    plane_id => PlaneId(u32);
    /// Any rail ID: of no topology in particular.
    rail_id => RailId(u16);
}

// ---------------------------------------------------------------------
// GPUs
// ---------------------------------------------------------------------

/// The models the core names itself, in the order a failing case
/// shrinks through them.
const BUILTIN_MODELS: [GpuModel; 5] = [
    GpuModel::H100Sxm,
    GpuModel::H200Sxm,
    GpuModel::B200,
    GpuModel::Gb200,
    GpuModel::B300,
];

/// A GPU model: one of the built-in ones five times in six, and
/// otherwise a model of another name.
pub fn gpu_model() -> impl Strategy<Value = GpuModel> {
    prop_oneof![
        5 => select(BUILTIN_MODELS.to_vec()),
        1 => "[a-z0-9-]{1,32}".prop_map(|name| GpuModel::other(name).expect(VALID)),
    ]
}

/// A GPU specification: any [`gpu_model`], from one mebibyte of
/// memory to a tebibyte, any NVLink bandwidth up to 20 Tb/s, with MIG
/// or without.
pub fn gpu_spec() -> impl Strategy<Value = GpuSpec> {
    (
        gpu_model(),
        1_u64..=1 << 20,
        0_u64..=20_000_000,
        any::<bool>(),
    )
        .prop_map(|(model, memory_mib, nvlink_mbps, mig)| {
            GpuSpec::new(model, memory_mib, nvlink_mbps, mig).expect(VALID)
        })
}

// ---------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------

/// How finely a share of a range is drawn.
const SHARES: u32 = 1 << 16;

/// The most pipeline stages a drawn shape has.
const MAX_PP: u32 = 8;

/// The most context-parallel groups a drawn shape has.
const MAX_CP: u32 = 4;

/// A share of a range, from none of it to all but all of it.
fn share() -> impl Strategy<Value = u32> {
    0..SHARES
}

/// The number at `share` of the way from 1 to `most`: 1 for no share,
/// never less for a larger share, and every number up to `most` as
/// often as any other. A `most` beyond the shares there are is
/// reached to within one part in 65 536.
fn scale(share: u32, most: u32) -> u32 {
    let most = u64::from(most.max(1));
    let at = most * u64::from(share) / u64::from(SHARES);
    // Below `most`, which is a `u32`.
    1 + u32::try_from(at).unwrap_or(0)
}

/// `share` to the power `power`, as a share: small shares become
/// much smaller, and the largest stays nearly the largest. Half of
/// all shares come out below `1 / 2^power`.
fn skew(share: u32, power: u32) -> u32 {
    let whole = u128::from(SHARES);
    let skewed = u128::from(share).pow(power) / whole.pow(power - 1);
    // Below the share itself.
    u32::try_from(skewed).unwrap_or(share)
}

/// The numbers that divide `n`, smallest first.
fn divisors(n: u32) -> Vec<u32> {
    let mut low = Vec::new();
    let mut high = Vec::new();
    let mut d = 1;
    while u64::from(d) * u64::from(d) <= u64::from(n) {
        if n.is_multiple_of(d) {
            low.push(d);
            if d != n / d {
                high.push(n / d);
            }
        }
        d += 1;
    }
    low.extend(high.into_iter().rev());
    low
}

/// A parallelism shape of at most `max_world` GPUs.
///
/// * `tp` is a power of two, at most `max_tp` and at most `max_world`,
///   every one as often as the others.
/// * `pp` is 1 to 8 and `cp` 1 to 4, as far as the world has room;
///   each is 1 about half the time.
/// * `dp` takes what room is left, small values far more often than
///   large ones: a shape is as likely to use a sixteenth of its room
///   as all the rest of it.
/// * `ep` divides `dp`.
///
/// Small shapes are common and the largest are reached: of the shapes
/// of up to 512 GPUs, one in sixty is a single GPU and one in six
/// uses more than half the room.
///
/// A `max_world` or `max_tp` of zero counts as one. A failing case
/// shrinks toward the shape of one GPU: every degree one.
pub fn parallelism_shape(max_world: u32, max_tp: u32) -> impl Strategy<Value = ParallelismShape> {
    let max_world = max_world.max(1);
    // The largest power of two that `tp` may be, as an exponent.
    let exponents = max_tp.clamp(1, max_world).ilog2();
    (0..=exponents, share(), share(), share(), share()).prop_map(
        move |(exponent, pp, cp, dp, ep)| {
            let tp = 1_u32 << exponent;
            let mut room = max_world / tp;
            let pp = scale(skew(pp, 3), room.min(MAX_PP));
            room /= pp;
            let cp = scale(skew(cp, 3), room.min(MAX_CP));
            room /= cp;
            let dp = scale(skew(dp, 4), room);
            let divisors = divisors(dp);
            let index = divisors.len() * ep as usize / SHARES as usize;
            let ep = divisors[index.min(divisors.len() - 1)];
            ParallelismShape::new(tp, pp, dp, ep, cp).expect(VALID)
        },
    )
}

/// A collective, [`Collective::AllReduce`] first.
fn collective() -> impl Strategy<Value = Collective> {
    select(vec![
        Collective::AllReduce,
        Collective::AllGather,
        Collective::ReduceScatter,
        Collective::AllToAll,
        Collective::PointToPoint,
    ])
}

/// What is drawn for a comm profile before the shape is known: an
/// entry for each of the five dimensions.
fn comm_entries() -> impl Strategy<Value = [(Collective, u64); 5]> {
    proptest::array::uniform5((collective(), 0_u64..=1 << 34))
}

/// The profile of `shape` out of `entries`: those of the dimensions
/// whose degree is above one.
fn profile_of(shape: &ParallelismShape, entries: [(Collective, u64); 5]) -> CommProfile {
    let entries = ParallelDim::ALL
        .into_iter()
        .zip(entries)
        .filter(|(dim, _)| shape.degree(*dim) > 1)
        .map(|(dim, (collective, bytes_per_step))| {
            (
                dim,
                CommEntry {
                    collective,
                    bytes_per_step,
                },
            )
        })
        .collect();
    CommProfile::new(entries)
}

/// The traffic of `shape`: an entry for every dimension whose degree
/// is above one, and for no other, each with any collective and from
/// nothing to 16 GiB a step.
pub fn comm_profile(shape: ParallelismShape) -> impl Strategy<Value = CommProfile> {
    comm_entries().prop_map(move |entries| profile_of(&shape, entries))
}

// ---------------------------------------------------------------------
// Constraints and preferences
// ---------------------------------------------------------------------

/// The levels domains exist at: every level but that of the GPU.
fn domain_levels() -> Vec<TopologyLevel> {
    TopologyLevel::ALL
        .into_iter()
        .filter(|level| *level != TopologyLevel::Gpu)
        .collect()
}

/// A selector that at least one GPU of the `models` matches: one of
/// the models, a set with one or more of them in it, or a memory that
/// `max_memory_mib` reaches.
fn gpu_selector(
    models: &BTreeSet<GpuModel>,
    max_memory_mib: Option<u64>,
) -> BoxedStrategy<GpuSelector> {
    let models: Vec<GpuModel> = models.iter().cloned().collect();
    if models.is_empty() {
        // Nothing to match: any model, as good as any other.
        return gpu_model().prop_map(GpuSelector::Model).boxed();
    }
    let count = models.len();
    let one = select(models.clone()).prop_map(GpuSelector::Model);
    let some = (
        subsequence(models, 1..=count),
        proptest::option::of(gpu_model()),
    )
        .prop_map(|(chosen, other)| GpuSelector::AnyOf(chosen.into_iter().chain(other).collect()));
    match max_memory_mib {
        Some(most) => prop_oneof![
            3 => one,
            1 => some,
            1 => (0..=most).prop_map(|mib| GpuSelector::MinMemory { mib }),
        ]
        .boxed(),
        None => prop_oneof![3 => one, 1 => some].boxed(),
    }
}

/// The isolation levels, [`IsolationLevel::Shared`] first.
fn isolation_level() -> impl Strategy<Value = IsolationLevel> {
    select(vec![
        IsolationLevel::Shared,
        IsolationLevel::ExclusiveNode,
        IsolationLevel::ExclusiveNvlinkDomain,
    ])
}

/// A whole GPU with any isolation, or, if a GPU with MIG has as much
/// memory as `mig_memory_mib`, now and then a MIG slice, which shares
/// its GPU.
fn slice_and_isolation(mig_memory_mib: Option<u64>) -> BoxedStrategy<(GpuSlice, IsolationLevel)> {
    let whole = (Just(GpuSlice::Whole), isolation_level());
    let Some(most) = mig_memory_mib else {
        return whole.boxed();
    };
    let slice = (1_u8..=7, 1..=most).prop_map(|(slices, memory_mib)| {
        let name = format!("{slices}g.{memory_mib}mb");
        let profile = MigProfile::new(name, slices, memory_mib).expect(VALID);
        (GpuSlice::Mig(profile), IsolationLevel::Shared)
    });
    prop_oneof![5 => whole, 1 => slice].boxed()
}

/// A firmware version, or none.
fn min_firmware() -> impl Strategy<Value = Option<String>> {
    proptest::option::of("[0-9]{1,2}\\.[0-9]{1,2}\\.[0-9]{1,2}")
}

/// Up to four of `selectors`, each either required or forbidden and
/// none both.
fn domain_lists(
    selectors: Vec<DomainSelector>,
) -> impl Strategy<Value = (Vec<DomainSelector>, Vec<DomainSelector>)> {
    let most = selectors.len().min(4);
    (subsequence(selectors, 0..=most), any::<[bool; 4]>()).prop_map(|(chosen, forbid)| {
        let mut lists = (Vec::new(), Vec::new());
        for (selector, forbid) in chosen.into_iter().zip(forbid) {
            if forbid {
                lists.1.push(selector);
            } else {
                lists.0.push(selector);
            }
        }
        lists
    })
}

/// What a topology has for constraints and preferences to name.
#[derive(Clone, Debug)]
struct Named {
    models: BTreeSet<GpuModel>,
    max_memory_mib: Option<u64>,
    mig_memory_mib: Option<u64>,
    selectors: Vec<DomainSelector>,
    planes: Vec<PlaneId>,
}

impl Named {
    fn of(topology: &Topology) -> Self {
        let mut selectors: BTreeSet<DomainSelector> = BTreeSet::new();
        for domain in topology.domains() {
            selectors.insert(DomainSelector::ById(domain.id()));
            for (key, value) in domain.labels() {
                selectors.insert(DomainSelector::ByLabel {
                    level: domain.level(),
                    key: key.clone(),
                    value: value.clone(),
                });
            }
        }
        let planes: BTreeSet<PlaneId> = topology.nics().map(|nic| nic.plane()).collect();
        Self {
            models: topology
                .gpus()
                .map(|gpu| gpu.spec.model().clone())
                .collect(),
            max_memory_mib: topology.gpus().map(|gpu| gpu.spec.memory_mib()).max(),
            mig_memory_mib: topology
                .gpus()
                .filter(|gpu| gpu.spec.mig_capable())
                .map(|gpu| gpu.spec.memory_mib())
                .max(),
            selectors: selectors.into_iter().collect(),
            planes: planes.into_iter().collect(),
        }
    }
}

/// A plane of `planes`, or none; none if there are none.
fn plane_of(planes: Vec<PlaneId>) -> BoxedStrategy<Option<PlaneId>> {
    if planes.is_empty() {
        Just(None).boxed()
    } else {
        proptest::option::of(select(planes)).boxed()
    }
}

/// Constraints that `topology` can be asked for: the GPU selector
/// matches a GPU it has, the domains required and forbidden are
/// domains of its own, by ID or by a label one of them carries, and
/// none is both; the plane is one of its planes; a MIG slice is asked
/// for only if it has a GPU with MIG, and then without isolation.
///
/// That the topology *knows* what is named does not mean a placement
/// exists: a workload may be told to stay in two racks at once.
/// Shrinks toward a whole GPU of the first model and nothing else.
pub fn constraints(topology: &Topology) -> BoxedStrategy<Constraints> {
    let named = Named::of(topology);
    (
        gpu_selector(&named.models, named.max_memory_mib),
        slice_and_isolation(named.mig_memory_mib),
        domain_lists(named.selectors),
        plane_of(named.planes),
        proptest::option::of(select(domain_levels())),
        min_firmware(),
    )
        .prop_map(
            |(gpu, (slice, isolation), (require, forbid), plane, spread_across, firmware)| {
                Constraints::new(
                    gpu,
                    slice,
                    require,
                    forbid,
                    plane,
                    isolation,
                    spread_across,
                    firmware,
                )
            },
        )
        .boxed()
}

/// Constraints for a cluster of which only the GPU `models` are
/// known: a selector that matches one of them, whole GPUs with any
/// isolation, perhaps a level to spread across and a firmware
/// minimum, and no domain or plane, which only a topology has.
pub fn constraints_for(models: &BTreeSet<GpuModel>) -> BoxedStrategy<Constraints> {
    (
        gpu_selector(models, None),
        isolation_level(),
        proptest::option::of(select(domain_levels())),
        min_firmware(),
    )
        .prop_map(|(gpu, isolation, spread_across, firmware)| {
            Constraints::new(
                gpu,
                GpuSlice::Whole,
                Vec::new(),
                Vec::new(),
                None,
                isolation,
                spread_across,
                firmware,
            )
        })
        .boxed()
}

/// The two biases, [`PlacementBias::Pack`] first.
fn bias() -> impl Strategy<Value = PlacementBias> {
    select(vec![PlacementBias::Pack, PlacementBias::Spread])
}

/// Preferences that name no domain, which only a topology has: a
/// bias, and perhaps a limit on oversubscribed crossings.
pub fn preferences() -> impl Strategy<Value = Preferences> {
    (bias(), proptest::option::of(0_u32..=8)).prop_map(|(bias, crossings)| Preferences {
        bias,
        preferred_domains: Vec::new(),
        max_oversubscribed_crossings: crossings,
    })
}

/// [`preferences`] that also prefer up to three domains of
/// `topology`.
pub fn preferences_on(topology: &Topology) -> BoxedStrategy<Preferences> {
    let selectors = Named::of(topology).selectors;
    let most = selectors.len().min(3);
    (preferences(), subsequence(selectors, 0..=most))
        .prop_map(|(preferences, preferred_domains)| Preferences {
            preferred_domains,
            ..preferences
        })
        .boxed()
}

/// A spare policy: none, or one to four spares for every one to 64
/// GPUs.
pub fn spare_policy() -> impl Strategy<Value = SparePolicy> {
    prop_oneof![
        3 => Just(SparePolicy::NONE),
        1 => (1_u32..=4, 1_u32..=64)
            .prop_map(|ratio| SparePolicy::new(Some(ratio)).expect(VALID)),
    ]
}

/// A lifecycle policy: preemptible or not, up to ten minutes to
/// checkpoint, replica bounds of which the lower is not above the
/// upper, and perhaps an expected runtime of up to a day.
pub fn lifecycle_policy() -> impl Strategy<Value = LifecyclePolicy> {
    (
        any::<bool>(),
        0_u64..=600_000,
        proptest::option::of(1_u32..=8),
        proptest::option::of(0_u32..=8),
        proptest::option::of(1_u64..=86_400_000),
    )
        .prop_map(|(preemptible, grace, min, more, runtime)| {
            LifecyclePolicy::new(
                preemptible,
                DurationMs::from_millis(grace),
                min,
                more.map(|more| min.unwrap_or(1) + more),
                runtime.map(DurationMs::from_millis),
            )
            .expect(VALID)
        })
}

// ---------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------

/// Who a workload can be submitted as, and to what: the tenants,
/// queues and priority classes of a cluster, the GPU models it has,
/// and how large a workload may be.
#[derive(Clone, Debug)]
pub struct TenancyCtx {
    tenants: Vec<Tenant>,
    queues: Vec<Queue>,
    classes: Vec<PriorityClass>,
    models: BTreeSet<GpuModel>,
    max_gpus: u32,
    max_tp: u32,
}

impl TenancyCtx {
    /// A context of the given tenants, queues and classes, on a
    /// cluster with the GPU `models`, for workloads of at most
    /// `max_gpus` GPUs in NVLink groups of at most `max_tp`.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Unsatisfiable`] if no workload can be made for
    /// it: there is no queue, no model or no GPU to ask for; the
    /// tenants, queues and classes do not make registries; or a queue
    /// allows none of the classes.
    pub fn new(
        tenants: Vec<Tenant>,
        queues: Vec<Queue>,
        classes: Vec<PriorityClass>,
        models: BTreeSet<GpuModel>,
        max_gpus: u32,
        max_tp: u32,
    ) -> Result<Self> {
        let unsatisfiable = |why: String| TestkitError::Unsatisfiable(why);
        if queues.is_empty() {
            return Err(unsatisfiable("a tenancy needs a queue".into()));
        }
        if models.is_empty() {
            return Err(unsatisfiable("a cluster needs a GPU model".into()));
        }
        if max_gpus == 0 || max_tp == 0 {
            return Err(unsatisfiable(format!(
                "a workload needs a GPU: max_gpus {max_gpus}, max_tp {max_tp}"
            )));
        }
        let ctx = Self {
            tenants,
            queues,
            classes,
            models,
            max_gpus,
            max_tp,
        };
        let (priorities, registry) = ctx
            .try_registries()
            .map_err(|error| unsatisfiable(format!("the tenancy: {error}")))?;
        registry
            .check_classes(&priorities)
            .map_err(|error| unsatisfiable(format!("the tenancy: {error}")))?;
        Ok(ctx)
    }

    /// The standard tenancy of the runtime's fixtures on `preset`: two
    /// tenants, three queues, three priority classes, and workloads
    /// of up to a quarter of the cluster, 512 GPUs at most, in NVLink
    /// groups of up to a node.
    #[must_use]
    pub fn standard(preset: ClusterPreset) -> Self {
        let bundle = BootstrapBundle::standard(preset);
        Self::new(
            bundle.tenants,
            bundle.queues,
            bundle.classes,
            BTreeSet::from([preset.gpu_model()]),
            (preset.gpu_count() / 4).clamp(1, 512),
            preset.gpus_per_node(),
        )
        .expect("the standard tenancy is one")
    }

    fn try_registries(
        &self,
    ) -> core::result::Result<
        (PriorityRegistry, QueueRegistry),
        topsched_core::admission::AdmissionError,
    > {
        Ok((
            PriorityRegistry::new(self.classes.clone())?,
            QueueRegistry::new(self.queues.clone(), self.tenants.clone())?,
        ))
    }

    /// The registries admission checks a workload against.
    #[must_use]
    pub fn registries(&self) -> (PriorityRegistry, QueueRegistry) {
        self.try_registries()
            .expect("the context was checked when it was made")
    }

    /// The queues.
    #[must_use]
    pub fn queues(&self) -> &[Queue] {
        &self.queues
    }

    /// The tenants.
    #[must_use]
    pub fn tenants(&self) -> &[Tenant] {
        &self.tenants
    }

    /// The priority classes.
    #[must_use]
    pub fn classes(&self) -> &[PriorityClass] {
        &self.classes
    }

    /// The GPU models of the cluster.
    #[must_use]
    pub fn models(&self) -> &BTreeSet<GpuModel> {
        &self.models
    }

    /// The most GPUs a workload asks for, hot spares not counted.
    #[must_use]
    pub fn max_gpus(&self) -> u32 {
        self.max_gpus
    }

    /// The largest NVLink group a workload asks for.
    #[must_use]
    pub fn max_tp(&self) -> u32 {
        self.max_tp
    }
}

/// The kinds of workload, [`WorkloadKind::Training`] first.
fn workload_kind() -> impl Strategy<Value = WorkloadKind> {
    select(WorkloadKind::ALL.to_vec())
}

/// What is drawn for one role set.
type RoleDraw = (ParallelismShape, bool, Option<[(Collective, u64); 5]>);

fn role_draw(max_world: u32, max_tp: u32) -> impl Strategy<Value = RoleDraw> {
    // As clusters see them: a quarter of the role sets are one GPU, a
    // quarter fit a node, and the rest are of any size there is room
    // for.
    let shape = prop_oneof![
        1 => parallelism_shape(1, 1),
        1 => parallelism_shape(max_world.min(8), max_tp),
        2 => parallelism_shape(max_world, max_tp),
    ];
    (shape, any::<bool>(), proptest::option::of(comm_entries()))
}

/// The role set called `name` of a workload of `kind`, out of what
/// was drawn for it.
fn role_set(name: &str, kind: WorkloadKind, (drawn, explicit, comm): RoleDraw) -> RoleSet {
    // Replicas of one NVLink group each. A training gang's shape spans
    // them all; an inference replica's shape is the replica's own.
    let gpus_per_replica = drawn.tp();
    let replicas = drawn.world_size() / drawn.tp();
    let own = match kind {
        WorkloadKind::Inference => {
            ParallelismShape::new(gpus_per_replica, 1, 1, 1, 1).expect(VALID)
        }
        _ => drawn,
    };
    // Without a shape, the placer reads the role set as data-parallel
    // replicas of tensor-parallel groups: that is the shape its
    // traffic is of.
    let read_as = if explicit || kind == WorkloadKind::Inference {
        own
    } else {
        ParallelismShape::new(gpus_per_replica, 1, replicas, 1, 1).expect(VALID)
    };
    RoleSet::new(
        name,
        replicas,
        gpus_per_replica,
        explicit.then_some(own),
        comm.map(|entries| profile_of(&read_as, entries)),
    )
    .expect(VALID)
}

/// A workload that `ctx` takes: for one of its queues, as that queue's
/// tenant and project, with a priority class the queue allows, asking
/// for a GPU model the cluster has.
///
/// * Its kind is any of the four. A Training, Batch or Interactive
///   workload has one role set or two; an Inference workload has one,
///   which is all the placer places.
/// * A role set is replicas of one NVLink group each, of at most
///   [`max_tp`](TenancyCtx::max_tp) GPUs, and all role sets together
///   ask for at most [`max_gpus`](TenancyCtx::max_gpus). A quarter of
///   the role sets are a single GPU, a quarter are of up to eight,
///   and the rest of any size there is room for. Its shape is
///   given or left out, and if given agrees with the replica counts
///   as the kind reads them; so does its traffic, if it has any.
/// * The replica bounds of an Inference workload's lifecycle have its
///   replicas between them.
///
/// Shrinks toward one worker of one GPU.
pub fn workload(ctx: &TenancyCtx) -> BoxedStrategy<Workload> {
    let targets: Vec<(Queue, Vec<PriorityClassName>)> = ctx
        .queues
        .iter()
        .map(|queue| {
            let allowed = ctx
                .classes
                .iter()
                .map(|class| class.name.clone())
                .filter(|class| queue.allows(class))
                .collect();
            (queue.clone(), allowed)
        })
        .collect();
    // Two role sets share the GPUs between them.
    let (max_gpus, max_tp) = (ctx.max_gpus, ctx.max_tp);
    let roles = (
        role_draw(max_gpus.div_ceil(2), max_tp),
        proptest::option::of(role_draw((max_gpus / 2).max(1), max_tp)),
    );
    (
        (workload_id(), select(targets), share(), workload_kind()),
        roles,
        (
            constraints_for(&ctx.models),
            preferences(),
            spare_policy(),
            lifecycle_policy(),
        ),
        0_u64..=1_000_000_000_000,
    )
        .prop_map(
            move |((id, (queue, classes), class, kind), (first, second), policies, at)| {
                let (constraints, preferences, spares, lifecycle) = policies;
                let class = classes[classes.len() * class as usize / SHARES as usize].clone();
                // One role set that fills the room the two would
                // share, if there is to be only one.
                let second = second.filter(|_| kind != WorkloadKind::Inference && max_gpus >= 2);
                let mut role_sets = vec![role_set("worker", kind, first)];
                role_sets.extend(second.map(|drawn| role_set("helper", kind, drawn)));
                let lifecycle = if kind == WorkloadKind::Inference {
                    let replicas = role_sets[0].replicas();
                    LifecyclePolicy::new(
                        lifecycle.preemptible(),
                        lifecycle.checkpoint_grace(),
                        lifecycle.min_replicas().map(|min| min.min(replicas)),
                        lifecycle.max_replicas().map(|max| max.max(replicas)),
                        lifecycle.expected_runtime(),
                    )
                    .expect(VALID)
                } else {
                    lifecycle
                };
                Workload::new(
                    id,
                    queue.tenant().clone(),
                    queue.project().clone(),
                    queue.id().clone(),
                    class,
                    kind,
                    role_sets,
                    constraints,
                    preferences,
                    spares,
                    lifecycle,
                    Timestamp::from_millis(at),
                )
                .expect(VALID)
            },
        )
        .boxed()
}

// ---------------------------------------------------------------------
// Health, signals, policy
// ---------------------------------------------------------------------

/// A component of `topology`: a GPU, NIC, node, link, switch, plane or
/// domain it has. A GPU first, for a failing case to shrink to.
fn component(topology: &Topology) -> BoxedStrategy<ComponentRef> {
    fn below(count: usize) -> Option<std::ops::Range<u32>> {
        let count = u32::try_from(count).unwrap_or(u32::MAX);
        (count > 0).then_some(0..count)
    }
    let planes: BTreeSet<PlaneId> = topology.nics().map(|nic| nic.plane()).collect();
    let planes: Vec<PlaneId> = planes.into_iter().collect();
    let mut kinds: Vec<BoxedStrategy<ComponentRef>> = Vec::new();
    let mut kind = |ids: Option<std::ops::Range<u32>>, of: fn(u32) -> ComponentRef| {
        if let Some(ids) = ids {
            kinds.push(ids.prop_map(of).boxed());
        }
    };
    kind(below(topology.gpu_count()), |id| {
        ComponentRef::Gpu(GpuId::new(id))
    });
    kind(below(topology.node_count()), |id| {
        ComponentRef::Node(NodeId::new(id))
    });
    kind(below(topology.nic_count()), |id| {
        ComponentRef::Nic(NicId::new(id))
    });
    kind(below(topology.link_count()), |id| {
        ComponentRef::Link(LinkId::new(id))
    });
    kind(below(topology.switch_count()), |id| {
        ComponentRef::Switch(SwitchId::new(id))
    });
    kind(below(topology.domain_count()), |id| {
        ComponentRef::Domain(DomainId::new(id))
    });
    if !planes.is_empty() {
        kinds.push(select(planes).prop_map(ComponentRef::Plane).boxed());
    }
    // A topology has a site domain at the least.
    Union::new(kinds).boxed()
}

/// The health states, [`HealthState::Healthy`] first.
fn health_state() -> impl Strategy<Value = HealthState> {
    select(HealthState::ALL.to_vec())
}

/// The health of a component `topology` has: any state, any risk, up
/// to three reasons.
pub fn health_record(topology: &Topology) -> BoxedStrategy<HealthRecord> {
    (
        component(topology),
        health_state(),
        0_u16..=RiskScore::MAX.get(),
        vec(short_name(), 0..=3),
        0_u64..=1_000_000_000_000,
    )
        .prop_map(|(component, state, risk, reasons, since)| {
            HealthRecord::new(
                component,
                state,
                RiskScore::new(risk).expect(VALID),
                reasons,
                Timestamp::from_millis(since),
            )
        })
        .boxed()
}

/// The IDs a [`signal`] is about.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SignalIds {
    /// The allocations signals may be about.
    pub allocations: Vec<AllocationId>,
    /// The workloads signals may be about.
    pub workloads: Vec<WorkloadId>,
    /// The GPUs that may be said to have failed.
    pub gpus: Vec<GpuId>,
}

impl SignalIds {
    /// The IDs of what `snapshot` holds: its allocations, their
    /// workloads and their GPUs.
    #[must_use]
    pub fn of(snapshot: &ClusterSnapshot) -> Self {
        let allocations = snapshot.allocations();
        let workloads: BTreeSet<WorkloadId> = allocations
            .values()
            .map(|allocation| allocation.workload().clone())
            .collect();
        let gpus: BTreeSet<GpuId> = allocations.values().flat_map(Allocation::gpus).collect();
        Self {
            allocations: allocations.keys().cloned().collect(),
            workloads: workloads.into_iter().collect(),
            gpus: gpus.into_iter().collect(),
        }
    }
}

/// One of `known`, or, if there are none, whatever `any` gives.
fn known_or<T: Clone + core::fmt::Debug + 'static>(
    known: &[T],
    any: impl Strategy<Value = T> + 'static,
) -> BoxedStrategy<T> {
    if known.is_empty() {
        any.boxed()
    } else {
        select(known.to_vec()).boxed()
    }
}

/// A signal of any kind about the allocations, workloads and GPUs of
/// `ids`. A list of `ids` that is empty stands for any ID of its
/// kind: the signal is then about something the scheduler has never
/// heard of, which it must take as well.
///
/// A failing case shrinks toward [`Signal::FabricReady`].
pub fn signal(ids: &SignalIds) -> BoxedStrategy<Signal> {
    let allocation = || known_or(&ids.allocations, allocation_id());
    let workload = || known_or(&ids.workloads, workload_id());
    let gpu = known_or(&ids.gpus, gpu_id());
    let detail = || "[a-z0-9 ]{0,24}";
    let check_state = select(vec![
        CheckState::Pending,
        CheckState::Ready,
        CheckState::Rejected,
    ]);
    prop_oneof![
        allocation().prop_map(|allocation| Signal::FabricReady { allocation }),
        (allocation(), detail())
            .prop_map(|(allocation, detail)| Signal::FabricFailed { allocation, detail }),
        allocation().prop_map(|allocation| Signal::Bound { allocation }),
        (allocation(), detail())
            .prop_map(|(allocation, detail)| Signal::BindFailed { allocation, detail }),
        allocation().prop_map(|allocation| Signal::Started { allocation }),
        workload().prop_map(|workload| Signal::JobFinished { workload }),
        allocation().prop_map(|allocation| Signal::ReleaseConfirmed { allocation }),
        workload().prop_map(|workload| Signal::CheckpointAck { workload }),
        workload().prop_map(|workload| Signal::Withdraw { workload }),
        (workload(), short_name(), check_state).prop_map(|(workload, check, state)| {
            Signal::AdmissionCheck {
                workload,
                check,
                state,
            }
        }),
        (allocation(), gpu).prop_map(|(allocation, failed_gpu)| Signal::SpareSwap {
            allocation,
            failed_gpu,
        }),
        (workload(), 1_u32..=64)
            .prop_map(|(workload, replicas)| Signal::ScaleReplicas { workload, replicas }),
    ]
    .boxed()
}

/// A time span of 1 to `most` milliseconds.
fn span(most: u64) -> impl Strategy<Value = DurationMs> {
    (1..=most).prop_map(DurationMs::from_millis)
}

/// The two ordering policies, FIFO first.
fn ordering() -> impl Strategy<Value = OrderingPolicy> {
    select(vec![
        OrderingPolicy::Fifo,
        OrderingPolicy::LeastAttainedService,
    ])
}

const DAY_MS: u64 = 86_400_000;
const HOUR_MS: u64 = 3_600_000;

fn admission_config() -> impl Strategy<Value = AdmissionConfig> {
    (
        (
            span(7 * DAY_MS),
            0_u32..=10,
            0_u32..=10,
            span(DAY_MS),
            0_u32..=10_000,
        ),
        (ordering(), btree_map(queue_id(), ordering(), 0..=3)),
        (span(HOUR_MS), span(DAY_MS), 0_u32..=64, 0_u64..=600_000),
    )
        .prop_map(
            |(
                (half_life, current_weight, history_weight, aging_step, aging_cap),
                (default_policy, queue_policies),
                (slip, runtime_estimate, max_victims, min_runtime),
            )| AdmissionConfig {
                half_life,
                // Not both zero.
                current_weight: if current_weight == 0 && history_weight == 0 {
                    1
                } else {
                    current_weight
                },
                history_weight,
                aging_step,
                aging_cap,
                default_policy,
                queue_policies,
                reservation_slip_tolerance: slip,
                default_runtime_estimate: runtime_estimate,
                max_preemption_victims: max_victims,
                min_runtime_before_preemption: DurationMs::from_millis(min_runtime),
            },
        )
}

fn placement_config() -> impl Strategy<Value = PlacementConfig> {
    // The whole cluster first: the default, and the least surprising.
    let levels = domain_levels();
    (0_u32..=10_000, any::<bool>(), select(levels)).prop_map(|(share, avoid, level)| {
        PlacementConfig {
            cross_domain_share_bp: share,
            allow_avoid_gpus: avoid,
            max_scope_level: level,
        }
    })
}

fn budget() -> impl Strategy<Value = Budget> {
    (1_u32..=64, 1_u64..=1_000_000, 1_u32..=64, 1_u64..=10_000).prop_map(
        |(beam_width, max_expansions, max_candidates, fast_path_max_expansions)| Budget {
            beam_width,
            max_expansions,
            max_candidates,
            fast_path_max_expansions,
        },
    )
}

fn index_config() -> impl Strategy<Value = IndexConfig> {
    let kinds = select(vec![
        LinkKind::Nvlink,
        LinkKind::Infiniband,
        LinkKind::Ethernet,
        LinkKind::Pcie,
    ]);
    (
        0_u32..=10_000,
        btree_map(kinds, 0_u32..=10_000, 0..=4),
        0_u32..=10_000,
    )
        .prop_map(|(admissible, per_kind, degraded)| IndexConfig {
            admissible_share_bp: admissible,
            per_kind_share_bp: per_kind,
            degraded_share_bp: degraded,
        })
}

/// A policy the cycle runs under: a name and a version, admission,
/// placement, search and index settings that each pass their own
/// check, every switch either way, and timeouts above zero.
pub fn policy_config() -> BoxedStrategy<PolicyConfig> {
    (
        (short_name(), 1_u32..=10_000),
        (
            admission_config(),
            placement_config(),
            budget(),
            index_config(),
        ),
        any::<[bool; 5]>(),
        (
            1_u32..=64,
            span(HOUR_MS),
            span(HOUR_MS),
            span(HOUR_MS),
            0_u64..=HOUR_MS,
            1_u64..=10_000_000,
        ),
    )
        .prop_map(
            |(
                (name, version),
                (admission, placement, budget, index),
                [preemption, reservations, backfill, inference_first, tie_shuffle],
                (min_gpus, fabric, bind, release, retain, work_units),
            )| PolicyConfig {
                name,
                version,
                admission,
                placement,
                budget,
                index,
                preemption_enabled: preemption,
                reservations_enabled: reservations,
                reservation_min_gpus: min_gpus,
                backfill_enabled: backfill,
                inference_first,
                tie_shuffle,
                fabric_ready_timeout: fabric,
                bind_timeout: bind,
                release_timeout: release,
                retain_terminal_for: DurationMs::from_millis(retain),
                max_cycle_work_units: work_units,
                weight_scale_bp: BTreeMap::new(),
            },
        )
        .boxed()
}

// ---------------------------------------------------------------------
// Allocations and clusters
// ---------------------------------------------------------------------

/// A GPU an allocation may take, with what the allocation says of it.
#[derive(Clone, Copy, Debug)]
struct Slot {
    gpu: GpuId,
    nvlink_domain: DomainId,
    nic: Option<NicId>,
}

impl Slot {
    /// The slot of `gpu`, if `topology` has it.
    fn of(topology: &Topology, gpu: GpuId) -> Option<Self> {
        let found = topology.gpu(gpu)?;
        Some(Self {
            gpu,
            nvlink_domain: found.nvlink_domain,
            nic: topology.nics_of(gpu).first().copied(),
        })
    }
}

/// The ID of attempt `attempt` at placing `workload`: the workload's,
/// cut short if it must be, and `-a` and the attempt.
fn allocation_id_of(workload: &WorkloadId, attempt: u32) -> AllocationId {
    let suffix = format!("-a{attempt}");
    let room = topsched_model::ids::MAX_NAME_LEN - suffix.len();
    let name = workload.as_str();
    // A name is ASCII, and begins with a letter or digit.
    let kept = name[..name.len().min(room)].trim_end_matches('-');
    AllocationId::new(format!("{kept}{suffix}")).expect(VALID)
}

/// What an allocation is, beside the GPUs it is on.
#[derive(Clone, Debug)]
struct Shell {
    workload: WorkloadId,
    /// The role sets, each with how many ranks it has, in rank order.
    /// The GPUs it is put on beyond those are its hot spares.
    roles: Vec<(String, u32)>,
    attempt: u32,
    epoch: u64,
    isolation: Option<IsolationClaim>,
    state: AllocationState,
}

impl Shell {
    fn ranks(&self) -> u32 {
        self.roles.iter().map(|(_, ranks)| ranks).sum()
    }

    /// The allocation on `slots`: the ranks on the first of them in
    /// order, the spares on the rest; each rank with the first NIC
    /// beside its GPU; and the rank GPUs of every NVLink domain as one
    /// partition.
    fn on(&self, slots: &[Slot]) -> Allocation {
        let ranks = self.ranks() as usize;
        let (rank_slots, spare_slots) = slots.split_at(ranks.min(slots.len()));
        let roles = self
            .roles
            .iter()
            .flat_map(|(role, count)| (0..*count).map(move |_| role));
        let mut partitions: BTreeMap<DomainId, Vec<GpuId>> = BTreeMap::new();
        let assignments = (0_u32..)
            .zip(roles.zip(rank_slots))
            .map(|(rank, (role, slot))| {
                partitions
                    .entry(slot.nvlink_domain)
                    .or_default()
                    .push(slot.gpu);
                RankAssignment {
                    rank,
                    role: role.clone(),
                    gpu: slot.gpu,
                    nic: slot.nic,
                }
            })
            .collect();
        let partitions = partitions
            .into_iter()
            .map(|(domain, gpus)| PartitionClaim::new(domain, gpus).expect(VALID))
            .collect();
        Allocation::new(
            allocation_id_of(&self.workload, self.attempt),
            self.workload.clone(),
            Attempt::new(self.attempt),
            Epoch::new(self.epoch),
            assignments,
            partitions,
            self.isolation,
            Vec::new(),
            spare_slots.iter().map(|slot| slot.gpu).collect(),
            self.state,
        )
        .expect(VALID)
    }
}

/// A network isolation claim, or none.
fn isolation_claim() -> impl Strategy<Value = Option<IsolationClaim>> {
    proptest::option::of(prop_oneof![
        any::<u16>().prop_map(|pkey| IsolationClaim::IbPartition { pkey }),
        any::<u32>().prop_map(|vni| IsolationClaim::TenantNetwork { vni }),
    ])
}

/// The states of an allocation, [`AllocationState::Committed`] first.
fn allocation_state() -> impl Strategy<Value = AllocationState> {
    select(AllocationState::ALL.to_vec())
}

/// An allocation of `workload` on GPUs of `free`: a rank for every GPU
/// the workload asks for, role set by role set, and the hot spares
/// its spare policy asks for, all on GPUs of `topology` that are in
/// `free` and that the workload's GPU selector accepts. Each rank has
/// the first NIC beside its GPU, and the rank GPUs of every NVLink
/// domain are claimed as one partition. The state is any of the
/// seven.
///
/// The GPUs are a run of the free ones in ID order, or scattered
/// among them. Whether they suit the workload beyond its selector —
/// its isolation, its domains, its NVLink groups — is not looked at:
/// the allocation is one the store may hold, not one the placer would
/// have made.
///
/// Shrinks toward the first free GPUs and a Committed allocation.
///
/// # Errors
///
/// [`TestkitError::Unsatisfiable`] if fewer GPUs of `free` suit the
/// workload than it asks for.
pub fn allocation_on(
    topology: &Topology,
    free: &BTreeSet<GpuId>,
    workload: &Workload,
) -> Result<BoxedStrategy<Allocation>> {
    let selector = workload.constraints().gpu();
    let slots: Vec<Slot> = free
        .iter()
        .filter_map(|gpu| Slot::of(topology, *gpu))
        .filter(|slot| {
            topology
                .gpu(slot.gpu)
                .is_some_and(|gpu| selector.matches(&gpu.spec))
        })
        .collect();
    let ranks = workload.total_gpus();
    let spares = workload.spares().spares_for(ranks);
    let needed = ranks.checked_add(spares).map(|needed| needed as usize);
    let Some(needed) = needed.filter(|needed| *needed <= slots.len()) else {
        return Err(TestkitError::Unsatisfiable(format!(
            "workload {} asks for {ranks} GPU(s) and {spares} spare(s), and {} of the {} free \
             GPU(s) suit it",
            workload.id(),
            slots.len(),
            free.len()
        )));
    };
    let roles: Vec<(String, u32)> = workload
        .role_sets()
        .iter()
        .map(|set| (set.name().to_owned(), set.total_gpus()))
        .collect();
    let id = workload.id().clone();
    let last_start = slots.len() - needed;
    Ok((
        0..=last_start,
        proptest::option::of(any::<u64>()),
        (
            allocation_state(),
            0_u32..=3,
            1_u64..=1_000,
            isolation_claim(),
        ),
    )
        .prop_map(
            move |(start, scatter, (state, attempt, epoch, isolation))| {
                let chosen: Vec<Slot> = match scatter {
                    None => slots[start..start + needed].to_vec(),
                    Some(seed) => Rng::new(Seed::new(seed))
                        .sample_distinct(slots.len() as u64, needed as u64)
                        .into_iter()
                        .map(|index| slots[index as usize])
                        .collect(),
                };
                Shell {
                    workload: id.clone(),
                    roles: roles.clone(),
                    attempt,
                    epoch,
                    isolation,
                    state,
                }
                .on(&chosen)
            },
        )
        .boxed())
}

/// The most of a cluster a drawn state has allocated, in basis points.
const MAX_FILL_BP: u32 = 9_500;

/// The most of a cluster's GPUs a drawn state has unhealthy, in basis
/// points.
const MAX_FAULT_BP: u32 = 300;

/// The largest allocation of a drawn state, in GPUs.
const MAX_ALLOCATION: u64 = 64;

/// The cluster of `preset`.
fn topology_of(preset: ClusterPreset) -> Topology {
    topsched_core::topology::loader::from_spec(&preset.topology_spec())
        .expect("the presets are valid clusters")
}

/// The state of `topology` with `fill_bp` of its GPUs allocated and
/// `fault_bp` of them unhealthy, as `seed` has it.
fn state_of(topology: &Arc<Topology>, fill_bp: u32, fault_bp: u32, seed: Seed) -> ClusterSnapshot {
    let total = topology.gpu_count() as u64;
    let mut rng = Rng::new(seed.derive("occupancy"));

    // Allocations, until the share asked for is held.
    let mut free: BTreeSet<u32> = (0..u32::try_from(total).unwrap_or(u32::MAX)).collect();
    let target = total * u64::from(fill_bp) / 10_000;
    let states = [
        (AllocationState::Running, 60),
        (AllocationState::Committed, 8),
        (AllocationState::FabricReady, 6),
        (AllocationState::Bound, 6),
        (AllocationState::Releasing, 8),
        (AllocationState::Released, 6),
        (AllocationState::RolledBack, 6),
    ];
    let mut allocations = Vec::new();
    let mut held = 0;
    while held < target {
        let size = rng.log_uniform(1, MAX_ALLOCATION).min(target - held);
        // A run of free GPUs from anywhere, round the end to the
        // start; or GPUs from all over.
        let gpus: Vec<u32> = if rng.bernoulli_bp(8_000) {
            let from = u32::try_from(rng.below(total)).unwrap_or(0);
            free.range(from..)
                .chain(free.range(..from))
                .take(size as usize)
                .copied()
                .collect()
        } else {
            let all: Vec<u32> = free.iter().copied().collect();
            rng.sample_distinct(all.len() as u64, size)
                .into_iter()
                .map(|index| all[index as usize])
                .collect()
        };
        let slots: Vec<Slot> = gpus
            .iter()
            .filter_map(|gpu| Slot::of(topology, GpuId::new(*gpu)))
            .collect();
        let state = *rng.weighted(&states).unwrap_or(&AllocationState::Running);
        // One GPU in a while is a hot spare, if there are two.
        let spares = u32::from(slots.len() >= 2 && rng.bernoulli_bp(1_000));
        let number = allocations.len();
        let shell = Shell {
            workload: WorkloadId::new(format!("w-{number}")).expect(VALID),
            roles: vec![("worker".to_owned(), slots.len() as u32 - spares)],
            attempt: u32::try_from(rng.below(3)).unwrap_or(0),
            epoch: 1 + rng.below(8),
            isolation: None,
            state,
        };
        allocations.push(shell.on(&slots));
        // One that has ended holds nothing: its GPUs stay free.
        if !state.is_terminal() {
            for gpu in &gpus {
                free.remove(gpu);
            }
            held += gpus.len() as u64;
        }
    }

    // Health: some GPUs, and a node for every eight of them, in any
    // state but healthy.
    let mut rng = Rng::new(seed.derive("health"));
    let unhealthy = [
        (HealthState::Suspect, 3),
        (HealthState::Degraded, 3),
        (HealthState::Quarantined, 2),
        (HealthState::InRepair, 1),
        (HealthState::BurnIn, 1),
    ];
    let faulty = total * u64::from(fault_bp) / 10_000;
    let gpus = rng
        .sample_distinct(total, faulty)
        .into_iter()
        .map(|gpu| ComponentRef::Gpu(GpuId::new(gpu as u32)));
    let nodes = rng
        .sample_distinct(topology.node_count() as u64, faulty / 8)
        .into_iter()
        .map(|node| ComponentRef::Node(NodeId::new(node as u32)));
    let components: Vec<ComponentRef> = gpus.chain(nodes).collect();
    let records: Vec<HealthRecord> = components
        .into_iter()
        .map(|component| {
            let state = *rng.weighted(&unhealthy).unwrap_or(&HealthState::Suspect);
            let risk = RiskScore::new(rng.range_inclusive(1, 1_000) as u16).expect(VALID);
            let since = Timestamp::from_millis(rng.below(1_000_000));
            HealthRecord::new(component, state, risk, vec!["drawn".to_owned()], since)
        })
        .collect();

    ClusterSnapshot::from_parts(
        Arc::clone(topology),
        Arc::new(IndexConfig::default()),
        Revision::new(1 + rng.below(1_000)),
        records,
        allocations,
        [],
    )
    .expect(VALID)
}

/// A state of the cluster `topology`: the topology itself, and a
/// snapshot of it with some of its GPUs allocated and some of its
/// hardware unhealthy.
///
/// * From none to 95 % of the GPUs are held, by allocations of 1 to
///   64 GPUs, small ones as often as large, most on a run of
///   neighbouring GPUs and some scattered. No GPU is held twice.
/// * Most allocations run; some are on their way there or on their
///   way out; some have ended, and hold nothing.
/// * Up to 3 % of the GPUs, and a node for every eight of those, have
///   a health record that is not healthy.
/// * There are no reservations and no bandwidth is reserved.
///
/// The topology is shared by every state drawn. Shrinks toward the
/// empty, healthy cluster.
pub fn cluster_state_on(
    topology: Arc<Topology>,
) -> BoxedStrategy<(Arc<Topology>, ClusterSnapshot)> {
    (0..=MAX_FILL_BP, 0..=MAX_FAULT_BP, any::<u64>())
        .prop_map(move |(fill_bp, fault_bp, seed)| {
            let snapshot = state_of(&topology, fill_bp, fault_bp, Seed::new(seed));
            (Arc::clone(&topology), snapshot)
        })
        .boxed()
}

/// A state of the cluster of `preset`: see [`cluster_state_on`]. The
/// topology is built once, when the strategy is made.
pub fn cluster_state(preset: ClusterPreset) -> BoxedStrategy<(Arc<Topology>, ClusterSnapshot)> {
    cluster_state_on(Arc::new(topology_of(preset)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_share_scales_from_one_to_the_most_and_never_back() {
        for most in [1, 2, 3, 8, 1_000, u32::MAX] {
            assert_eq!(scale(0, most), 1);
            let top = scale(SHARES - 1, most);
            if most <= SHARES {
                assert_eq!(top, most, "{most}");
            } else {
                assert!(top <= most && most - top <= most / SHARES, "{most}: {top}");
            }
            let mut last = 0;
            for share in (0..SHARES).step_by(97) {
                let scaled = scale(share, most);
                assert!(scaled >= last && (1..=most).contains(&scaled));
                last = scaled;
            }
        }
        assert_eq!(scale(SHARES - 1, 0), 1);
        // Every number of a small range is reached.
        let reached: BTreeSet<u32> = (0..SHARES).map(|share| scale(share, 5)).collect();
        assert_eq!(reached.into_iter().collect::<Vec<_>>(), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn a_skewed_share_is_smaller_and_keeps_its_order() {
        for power in [1, 2, 3, 4] {
            assert_eq!(skew(0, power), 0);
            let mut last = 0;
            for share in (0..SHARES).step_by(61) {
                let skewed = skew(share, power);
                assert!(skewed <= share && skewed >= last, "{share}^{power}");
                last = skewed;
            }
            // The largest stays within a part in a thousand per power
            // of the largest.
            assert!(skew(SHARES - 1, power) >= SHARES - 1 - power * (SHARES / 1_000 + 1));
            // Half of all shares are below 1 / 2^power.
            assert_eq!(skew(SHARES / 2, power), SHARES >> power);
        }
        assert_eq!(skew(12_345, 1), 12_345);
    }

    #[test]
    fn divisors_are_all_of_them_in_order() {
        assert_eq!(divisors(1), [1]);
        assert_eq!(divisors(7), [1, 7]);
        assert_eq!(divisors(12), [1, 2, 3, 4, 6, 12]);
        assert_eq!(divisors(36), [1, 2, 3, 4, 6, 9, 12, 18, 36]);
        assert_eq!(divisors(1 << 20).len(), 21);
        for n in 1..500_u32 {
            let found = divisors(n);
            let expected: Vec<u32> = (1..=n).filter(|d| n % d == 0).collect();
            assert_eq!(found, expected, "{n}");
        }
    }

    #[test]
    fn an_allocation_id_is_a_name_whatever_the_workloads_length() {
        for (workload, attempt, expected) in [
            ("w", 0, "w-a0".to_owned()),
            ("train-llm", 3, "train-llm-a3".to_owned()),
            // 63 characters: cut to make room.
            (&"a".repeat(63), 0, format!("{}-a0", "a".repeat(60))),
            // Cut at a hyphen, which a name may not end a part with.
            (
                &format!("{}-{}", "a".repeat(59), "bbb"),
                12,
                format!("{}-a12", "a".repeat(59)),
            ),
        ] {
            let id = allocation_id_of(&workload.parse().unwrap(), attempt);
            assert_eq!(id.as_str(), expected);
            assert!(id.as_str().len() <= 63);
        }
    }

    #[test]
    fn a_runner_of_a_seed_draws_what_another_of_that_seed_draws() {
        let draw = |seed: u64| sample(&any::<u64>(), Seed::new(seed), 8);
        assert_eq!(draw(1), draw(1));
        assert_ne!(draw(1), draw(2));
        assert_eq!(sample(&any::<u64>(), Seed::new(1), 0), Vec::<u64>::new());
    }
}
