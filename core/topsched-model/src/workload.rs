//! Workloads: what a user asks the scheduler to run.
//!
//! A [`Workload`] is made of one or more [`RoleSet`]s (for example a set of
//! training workers), the [`Constraints`] and [`Preferences`] for placing
//! them, a [`SparePolicy`] and a [`LifecyclePolicy`]. [`Workload::new`] is
//! the only way to build one and runs every check, so a `Workload` that
//! exists is internally consistent.
//!
//! [`Workload::spec_hash`] fingerprints the request itself, so callers can
//! tell cheaply whether two submissions ask for the same thing.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, PlacementBias, Preferences,
    SparePolicy,
};
use crate::error::{ModelError, Result};
use crate::gpu::{GpuModel, GpuSlice};
use crate::ids::{
    validate_name, DurationMs, PriorityClassName, ProjectId, QueueId, TenantId, Timestamp,
    WorkloadId,
};
use crate::shape::{Collective, CommProfile, ParallelDim, ParallelismShape};
use crate::topology::TopologyLevel;

/// The broad category of a workload, which decides how its shape is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkloadKind {
    /// A training gang: every replica of a role set is one rank group of a
    /// single job.
    Training,
    /// Independent inference replicas, each a complete copy of the model.
    Inference,
    /// Non-interactive work with no particular structure.
    Batch,
    /// A user-attended session such as a notebook.
    Interactive,
}

impl WorkloadKind {
    /// Every kind, in declaration order.
    pub const ALL: [Self; 4] = [
        Self::Training,
        Self::Inference,
        Self::Batch,
        Self::Interactive,
    ];
}

/// A group of identical replicas within a workload.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RoleSetRepr")]
pub struct RoleSet {
    name: String,
    replicas: u32,
    gpus_per_replica: u32,
    shape: Option<ParallelismShape>,
    comm: Option<CommProfile>,
}

impl RoleSet {
    /// Creates a role set.
    ///
    /// Whether `shape` agrees with the replica counts depends on the kind
    /// of workload, so it is checked separately by
    /// [`RoleSet::validate_for`].
    ///
    /// # Errors
    ///
    /// * [`ModelError::InvalidId`] unless `name` is 1–63 characters from
    ///   `[a-z0-9-]`, starting and ending with an alphanumeric character.
    /// * [`ModelError::InvalidQuantity`] if `replicas` or
    ///   `gpus_per_replica` is zero, or their product overflows `u32`.
    pub fn new(
        name: impl Into<String>,
        replicas: u32,
        gpus_per_replica: u32,
        shape: Option<ParallelismShape>,
        comm: Option<CommProfile>,
    ) -> Result<Self> {
        let name = name.into();
        validate_name("role set", &name)?;
        for (field, value) in [
            ("replicas", replicas),
            ("gpus_per_replica", gpus_per_replica),
        ] {
            if value == 0 {
                return Err(ModelError::InvalidQuantity {
                    field,
                    value: 0,
                    reason: "must be at least 1",
                });
            }
        }
        if replicas.checked_mul(gpus_per_replica).is_none() {
            return Err(ModelError::InvalidQuantity {
                field: "replicas",
                value: u64::from(replicas),
                reason: "replicas x gpus_per_replica overflows u32",
            });
        }
        Ok(Self {
            name,
            replicas,
            gpus_per_replica,
            shape,
            comm,
        })
    }

    /// Checks the shape against the replica counts, as `kind` reads them.
    ///
    /// * [`WorkloadKind::Training`]: the shape spans the whole role set, so
    ///   its world size must equal `replicas × gpus_per_replica`.
    /// * [`WorkloadKind::Inference`]: the shape describes one replica, so
    ///   its world size must equal `gpus_per_replica`.
    /// * Other kinds, and role sets with no shape, always pass.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidShape`] on a mismatch.
    pub fn validate_for(&self, kind: WorkloadKind) -> Result<()> {
        let Some(shape) = &self.shape else {
            return Ok(());
        };
        let (expected, scope) = match kind {
            WorkloadKind::Training => (self.total_gpus(), "replicas x gpus_per_replica"),
            WorkloadKind::Inference => (self.gpus_per_replica, "gpus_per_replica"),
            WorkloadKind::Batch | WorkloadKind::Interactive => return Ok(()),
        };
        if shape.world_size() != expected {
            return Err(ModelError::InvalidShape {
                reason: format!(
                    "role set {}: shape world size {} does not equal {scope} = {expected}",
                    self.name,
                    shape.world_size(),
                ),
            });
        }
        Ok(())
    }

    /// The role's name, unique within its workload.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Number of replicas. Never zero.
    #[must_use]
    pub fn replicas(&self) -> u32 {
        self.replicas
    }

    /// GPUs (or GPU slices) each replica needs. Never zero.
    #[must_use]
    pub fn gpus_per_replica(&self) -> u32 {
        self.gpus_per_replica
    }

    /// How the role is parallelized, if known.
    #[must_use]
    pub fn shape(&self) -> Option<&ParallelismShape> {
        self.shape.as_ref()
    }

    /// How the role's ranks communicate, if known.
    #[must_use]
    pub fn comm(&self) -> Option<&CommProfile> {
        self.comm.as_ref()
    }

    /// GPUs the whole role set needs: `replicas × gpus_per_replica`.
    #[must_use]
    pub fn total_gpus(&self) -> u32 {
        // `new` proved that the product fits.
        self.replicas.saturating_mul(self.gpus_per_replica)
    }
}

/// Wire form of [`RoleSet`].
#[derive(Deserialize)]
struct RoleSetRepr {
    name: String,
    replicas: u32,
    gpus_per_replica: u32,
    #[serde(default)]
    shape: Option<ParallelismShape>,
    #[serde(default)]
    comm: Option<CommProfile>,
}

impl TryFrom<RoleSetRepr> for RoleSet {
    type Error = ModelError;

    fn try_from(r: RoleSetRepr) -> Result<Self> {
        Self::new(r.name, r.replicas, r.gpus_per_replica, r.shape, r.comm)
    }
}

/// How a workload may be interrupted, resized and timed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "LifecyclePolicyRepr")]
pub struct LifecyclePolicy {
    preemptible: bool,
    checkpoint_grace: DurationMs,
    min_replicas: Option<u32>,
    max_replicas: Option<u32>,
    expected_runtime: Option<DurationMs>,
}

impl LifecyclePolicy {
    /// Creates a policy.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidQuantity`] if both replica bounds are
    /// given and `min_replicas` exceeds `max_replicas`.
    pub fn new(
        preemptible: bool,
        checkpoint_grace: DurationMs,
        min_replicas: Option<u32>,
        max_replicas: Option<u32>,
        expected_runtime: Option<DurationMs>,
    ) -> Result<Self> {
        if let (Some(min), Some(max)) = (min_replicas, max_replicas) {
            if min > max {
                return Err(ModelError::InvalidQuantity {
                    field: "min_replicas",
                    value: u64::from(min),
                    reason: "must not exceed max_replicas",
                });
            }
        }
        Ok(Self {
            preemptible,
            checkpoint_grace,
            min_replicas,
            max_replicas,
            expected_runtime,
        })
    }

    /// Whether the scheduler may preempt the workload.
    #[must_use]
    pub fn preemptible(&self) -> bool {
        self.preemptible
    }

    /// How long the workload gets to checkpoint before it is stopped.
    #[must_use]
    pub fn checkpoint_grace(&self) -> DurationMs {
        self.checkpoint_grace
    }

    /// Fewest replicas the workload can run with, if it is elastic.
    #[must_use]
    pub fn min_replicas(&self) -> Option<u32> {
        self.min_replicas
    }

    /// Most replicas the workload can use, if it is elastic.
    #[must_use]
    pub fn max_replicas(&self) -> Option<u32> {
        self.max_replicas
    }

    /// How long the workload expects to run, if it knows.
    #[must_use]
    pub fn expected_runtime(&self) -> Option<DurationMs> {
        self.expected_runtime
    }
}

/// Wire form of [`LifecyclePolicy`].
#[derive(Deserialize)]
struct LifecyclePolicyRepr {
    #[serde(default)]
    preemptible: bool,
    #[serde(default)]
    checkpoint_grace: DurationMs,
    #[serde(default)]
    min_replicas: Option<u32>,
    #[serde(default)]
    max_replicas: Option<u32>,
    #[serde(default)]
    expected_runtime: Option<DurationMs>,
}

impl TryFrom<LifecyclePolicyRepr> for LifecyclePolicy {
    type Error = ModelError;

    fn try_from(r: LifecyclePolicyRepr) -> Result<Self> {
        Self::new(
            r.preemptible,
            r.checkpoint_grace,
            r.min_replicas,
            r.max_replicas,
            r.expected_runtime,
        )
    }
}

/// A request to run something on the cluster.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "WorkloadRepr")]
pub struct Workload {
    id: WorkloadId,
    tenant: TenantId,
    project: ProjectId,
    queue: QueueId,
    priority_class: PriorityClassName,
    kind: WorkloadKind,
    role_sets: Vec<RoleSet>,
    constraints: Constraints,
    preferences: Preferences,
    spares: SparePolicy,
    lifecycle: LifecyclePolicy,
    submitted_at: Timestamp,
}

impl Workload {
    /// Creates a workload, running every check a workload can run on
    /// itself. Role sets keep the order given.
    ///
    /// # Errors
    ///
    /// * [`ModelError::InvalidQuantity`] if `role_sets` is empty or the
    ///   GPUs of all role sets together overflow `u32`.
    /// * [`ModelError::DuplicateEntry`] if two role sets share a name.
    /// * [`ModelError::InvalidShape`] if a role set fails
    ///   [`RoleSet::validate_for`] for `kind`.
    /// * [`ModelError::ConstraintConflict`] if `constraints` fails
    ///   [`Constraints::validate`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: WorkloadId,
        tenant: TenantId,
        project: ProjectId,
        queue: QueueId,
        priority_class: PriorityClassName,
        kind: WorkloadKind,
        role_sets: Vec<RoleSet>,
        constraints: Constraints,
        preferences: Preferences,
        spares: SparePolicy,
        lifecycle: LifecyclePolicy,
        submitted_at: Timestamp,
    ) -> Result<Self> {
        if role_sets.is_empty() {
            return Err(ModelError::InvalidQuantity {
                field: "role_sets",
                value: 0,
                reason: "a workload needs at least one role set",
            });
        }
        let mut names = BTreeSet::new();
        for role_set in &role_sets {
            if !names.insert(role_set.name()) {
                return Err(ModelError::DuplicateEntry {
                    kind: "role set",
                    value: role_set.name().to_owned(),
                });
            }
            role_set.validate_for(kind)?;
        }
        checked_total_gpus(&role_sets)?;
        constraints.validate()?;
        Ok(Self {
            id,
            tenant,
            project,
            queue,
            priority_class,
            kind,
            role_sets,
            constraints,
            preferences,
            spares,
            lifecycle,
            submitted_at,
        })
    }

    /// The workload's ID.
    #[must_use]
    pub fn id(&self) -> &WorkloadId {
        &self.id
    }

    /// The tenant that submitted the workload.
    #[must_use]
    pub fn tenant(&self) -> &TenantId {
        &self.tenant
    }

    /// The project the workload belongs to.
    #[must_use]
    pub fn project(&self) -> &ProjectId {
        &self.project
    }

    /// The queue the workload waits in.
    #[must_use]
    pub fn queue(&self) -> &QueueId {
        &self.queue
    }

    /// The workload's priority class.
    #[must_use]
    pub fn priority_class(&self) -> &PriorityClassName {
        &self.priority_class
    }

    /// The workload's kind.
    #[must_use]
    pub fn kind(&self) -> WorkloadKind {
        self.kind
    }

    /// The workload's role sets, in the order submitted. Never empty, and
    /// no two share a name.
    #[must_use]
    pub fn role_sets(&self) -> &[RoleSet] {
        &self.role_sets
    }

    /// The hard placement requirements. Always free of conflicts.
    #[must_use]
    pub fn constraints(&self) -> &Constraints {
        &self.constraints
    }

    /// The soft placement wishes.
    #[must_use]
    pub fn preferences(&self) -> &Preferences {
        &self.preferences
    }

    /// How many hot spares to hold beside the workload.
    #[must_use]
    pub fn spares(&self) -> SparePolicy {
        self.spares
    }

    /// How the workload may be interrupted, resized and timed.
    #[must_use]
    pub fn lifecycle(&self) -> &LifecyclePolicy {
        &self.lifecycle
    }

    /// When the workload was submitted.
    #[must_use]
    pub fn submitted_at(&self) -> Timestamp {
        self.submitted_at
    }

    /// GPUs (or GPU slices) all role sets need together. Spares are not
    /// included; see [`SparePolicy::spares_for`].
    #[must_use]
    pub fn total_gpus(&self) -> u32 {
        // `new` proved with checked arithmetic that the sum fits.
        self.role_sets
            .iter()
            .fold(0, |sum, role_set| sum.saturating_add(role_set.total_gpus()))
    }

    /// A 64-bit fingerprint of what the workload asks for.
    ///
    /// The hash covers every field except `id` and `submitted_at`, which
    /// say which submission this is rather than what it requests. Two
    /// workloads whose remaining fields are equal always hash the same, on
    /// every platform and in every release that keeps the same encoding
    /// version.
    ///
    /// The hash is FNV-1a (64-bit) over the following byte encoding, with
    /// fields written in declaration order:
    ///
    /// * integers are fixed-width little-endian, and `bool` is one byte;
    /// * a string is its byte length as `u64`, then its UTF-8 bytes;
    /// * a list is its element count as `u64`, then its elements;
    /// * an `Option` is `0`, or `1` followed by the value;
    /// * an enum is a one-byte tag followed by the variant's fields.
    ///
    /// The encoding starts with a version byte, currently `1`.
    ///
    /// This is a fingerprint for change detection, not a cryptographic
    /// hash: do not use it where an adversary chooses the input.
    #[must_use]
    pub fn spec_hash(&self) -> u64 {
        let mut encoder = Encoder(Fnv1a::new());
        encoder.workload(self);
        encoder.0.finish()
    }
}

/// Sums the GPUs of `role_sets`, failing instead of wrapping.
fn checked_total_gpus(role_sets: &[RoleSet]) -> Result<u32> {
    role_sets
        .iter()
        .try_fold(0u32, |sum, role_set| sum.checked_add(role_set.total_gpus()))
        .ok_or(ModelError::InvalidQuantity {
            field: "role_sets",
            value: u64::from(u32::MAX),
            reason: "total GPUs across role sets overflow u32",
        })
}

/// Wire form of [`Workload`].
#[derive(Deserialize)]
struct WorkloadRepr {
    id: WorkloadId,
    tenant: TenantId,
    project: ProjectId,
    queue: QueueId,
    priority_class: PriorityClassName,
    kind: WorkloadKind,
    role_sets: Vec<RoleSet>,
    constraints: Constraints,
    #[serde(default)]
    preferences: Preferences,
    #[serde(default)]
    spares: SparePolicy,
    #[serde(default)]
    lifecycle: LifecyclePolicy,
    submitted_at: Timestamp,
}

impl TryFrom<WorkloadRepr> for Workload {
    type Error = ModelError;

    fn try_from(r: WorkloadRepr) -> Result<Self> {
        Self::new(
            r.id,
            r.tenant,
            r.project,
            r.queue,
            r.priority_class,
            r.kind,
            r.role_sets,
            r.constraints,
            r.preferences,
            r.spares,
            r.lifecycle,
            r.submitted_at,
        )
    }
}

// ---------------------------------------------------------------------------
// Spec hashing
// ---------------------------------------------------------------------------

/// Version of the byte encoding behind [`Workload::spec_hash`]. Bump it
/// whenever the encoding changes, so old and new hashes never collide by
/// accident.
const SPEC_ENCODING_VERSION: u8 = 1;

/// Somewhere to write the canonical encoding.
trait Sink {
    fn put(&mut self, bytes: &[u8]);
}

/// The 64-bit FNV-1a hash function.
struct Fnv1a(u64);

impl Fnv1a {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    const fn finish(&self) -> u64 {
        self.0
    }
}

impl Sink for Fnv1a {
    fn put(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }
}

/// Writes the canonical encoding of a workload's spec to a [`Sink`].
///
/// Every enum is matched exhaustively and given an explicit tag, so adding
/// a variant anywhere fails to compile here until it is given a tag, and
/// reordering variants cannot silently change hashes.
struct Encoder<S>(S);

impl<S: Sink> Encoder<S> {
    fn u8(&mut self, value: u8) {
        self.0.put(&[value]);
    }

    fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    fn u32(&mut self, value: u32) {
        self.0.put(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.put(&value.to_le_bytes());
    }

    fn len(&mut self, len: usize) {
        // usize is at most 64 bits on every supported target.
        self.u64(len as u64);
    }

    fn str(&mut self, value: &str) {
        self.len(value.len());
        self.0.put(value.as_bytes());
    }

    fn opt<T>(&mut self, value: Option<T>, write: impl FnOnce(&mut Self, T)) {
        match value {
            None => self.u8(0),
            Some(inner) => {
                self.u8(1);
                write(self, inner);
            }
        }
    }

    fn seq<T>(&mut self, items: &[T], mut write: impl FnMut(&mut Self, &T)) {
        self.len(items.len());
        for item in items {
            write(self, item);
        }
    }

    fn workload(&mut self, workload: &Workload) {
        self.u8(SPEC_ENCODING_VERSION);
        self.str(workload.tenant.as_str());
        self.str(workload.project.as_str());
        self.str(workload.queue.as_str());
        self.str(workload.priority_class.as_str());
        self.u8(match workload.kind {
            WorkloadKind::Training => 0,
            WorkloadKind::Inference => 1,
            WorkloadKind::Batch => 2,
            WorkloadKind::Interactive => 3,
        });
        self.seq(&workload.role_sets, Self::role_set);
        self.constraints(&workload.constraints);
        self.preferences(&workload.preferences);
        self.opt(workload.spares.spares_per_gpus(), |e, (spares, gpus)| {
            e.u32(spares);
            e.u32(gpus);
        });
        self.lifecycle(&workload.lifecycle);
    }

    fn role_set(&mut self, role_set: &RoleSet) {
        self.str(&role_set.name);
        self.u32(role_set.replicas);
        self.u32(role_set.gpus_per_replica);
        self.opt(role_set.shape.as_ref(), |e, shape| {
            for degree in [shape.tp(), shape.pp(), shape.dp(), shape.ep(), shape.cp()] {
                e.u32(degree);
            }
        });
        self.opt(role_set.comm.as_ref(), |e, comm| {
            e.len(comm.entries().len());
            for (dim, entry) in comm.entries() {
                e.u8(match dim {
                    ParallelDim::Tensor => 0,
                    ParallelDim::Pipeline => 1,
                    ParallelDim::Data => 2,
                    ParallelDim::Expert => 3,
                    ParallelDim::Context => 4,
                });
                e.u8(match entry.collective {
                    Collective::AllReduce => 0,
                    Collective::AllGather => 1,
                    Collective::ReduceScatter => 2,
                    Collective::AllToAll => 3,
                    Collective::PointToPoint => 4,
                });
                e.u64(entry.bytes_per_step);
            }
        });
    }

    fn constraints(&mut self, constraints: &Constraints) {
        match constraints.gpu() {
            GpuSelector::Model(model) => {
                self.u8(0);
                self.gpu_model(model);
            }
            GpuSelector::AnyOf(models) => {
                self.u8(1);
                self.len(models.len());
                for model in models {
                    self.gpu_model(model);
                }
            }
            GpuSelector::MinMemory { mib } => {
                self.u8(2);
                self.u64(*mib);
            }
        }
        match constraints.slice() {
            GpuSlice::Whole => self.u8(0),
            GpuSlice::Mig(profile) => {
                self.u8(1);
                self.str(profile.name());
                self.u8(profile.compute_slices());
                self.u64(profile.memory_mib());
            }
        }
        self.seq(constraints.require_domains(), Self::domain_selector);
        self.seq(constraints.forbid_domains(), Self::domain_selector);
        self.opt(constraints.plane(), |e, plane| e.u32(plane.get()));
        self.u8(match constraints.isolation() {
            IsolationLevel::Shared => 0,
            IsolationLevel::ExclusiveNode => 1,
            IsolationLevel::ExclusiveNvlinkDomain => 2,
        });
        self.opt(constraints.spread_across(), Self::level);
        self.opt(constraints.min_firmware(), Self::str);
    }

    fn preferences(&mut self, preferences: &Preferences) {
        self.u8(match preferences.bias {
            PlacementBias::Pack => 0,
            PlacementBias::Spread => 1,
        });
        self.seq(&preferences.preferred_domains, Self::domain_selector);
        self.opt(preferences.max_oversubscribed_crossings, Self::u32);
    }

    fn lifecycle(&mut self, lifecycle: &LifecyclePolicy) {
        self.bool(lifecycle.preemptible);
        self.u64(lifecycle.checkpoint_grace.as_millis());
        self.opt(lifecycle.min_replicas, Self::u32);
        self.opt(lifecycle.max_replicas, Self::u32);
        self.opt(lifecycle.expected_runtime, |e, runtime| {
            e.u64(runtime.as_millis());
        });
    }

    fn gpu_model(&mut self, model: &GpuModel) {
        match model {
            GpuModel::H100Sxm => self.u8(0),
            GpuModel::H200Sxm => self.u8(1),
            GpuModel::B200 => self.u8(2),
            GpuModel::Gb200 => self.u8(3),
            GpuModel::B300 => self.u8(4),
            GpuModel::Other(name) => {
                self.u8(255);
                self.str(name);
            }
        }
    }

    fn domain_selector(&mut self, selector: &DomainSelector) {
        match selector {
            DomainSelector::ById(id) => {
                self.u8(0);
                self.u32(id.get());
            }
            DomainSelector::ByLabel { level, key, value } => {
                self.u8(1);
                self.level(*level);
                self.str(key);
                self.str(value);
            }
        }
    }

    fn level(&mut self, level: TopologyLevel) {
        self.u8(match level {
            TopologyLevel::Site => 0,
            TopologyLevel::Plane => 1,
            TopologyLevel::SpineGroup => 2,
            TopologyLevel::Leaf => 3,
            TopologyLevel::NvlinkDomain => 4,
            TopologyLevel::Node => 5,
            TopologyLevel::PcieSwitch => 6,
            TopologyLevel::Gpu => 7,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{DomainId, PlaneId};

    impl Sink for Vec<u8> {
        fn put(&mut self, bytes: &[u8]) {
            self.extend_from_slice(bytes);
        }
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        let mut hash = Fnv1a::new();
        hash.put(bytes);
        hash.finish()
    }

    fn encoding(workload: &Workload) -> Vec<u8> {
        let mut encoder = Encoder(Vec::new());
        encoder.workload(workload);
        encoder.0
    }

    fn role(name: &str, replicas: u32, gpus: u32, shape: Option<ParallelismShape>) -> RoleSet {
        RoleSet::new(name, replicas, gpus, shape, None).unwrap()
    }

    fn workload_with(kind: WorkloadKind, role_sets: Vec<RoleSet>) -> Result<Workload> {
        Workload::new(
            "w".parse().unwrap(),
            "t".parse().unwrap(),
            "p".parse().unwrap(),
            "q".parse().unwrap(),
            "normal".parse().unwrap(),
            kind,
            role_sets,
            Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm)),
            Preferences::default(),
            SparePolicy::NONE,
            LifecyclePolicy::default(),
            Timestamp::UNIX_EPOCH,
        )
    }

    /// The smallest possible workload: one single-GPU batch role.
    fn minimal() -> Workload {
        workload_with(WorkloadKind::Batch, vec![role("r", 1, 1, None)]).unwrap()
    }

    #[test]
    fn fnv1a_matches_published_test_vectors() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn fnv1a_is_the_same_fed_whole_or_in_pieces() {
        let mut pieces = Fnv1a::new();
        pieces.put(b"foo");
        pieces.put(b"");
        pieces.put(b"bar");
        assert_eq!(pieces.finish(), fnv1a(b"foobar"));
    }

    #[test]
    fn spec_hash_is_fnv1a_of_the_encoding() {
        let w = minimal();
        assert_eq!(w.spec_hash(), fnv1a(&encoding(&w)));
    }

    #[test]
    fn minimal_workload_encoding_is_pinned_byte_for_byte() {
        let str1 = |c: u8| [vec![1, 0, 0, 0, 0, 0, 0, 0], vec![c]].concat();
        let expected = [
            vec![1],                      // encoding version
            str1(b't'),                   // tenant
            str1(b'p'),                   // project
            str1(b'q'),                   // queue
            vec![6, 0, 0, 0, 0, 0, 0, 0], // priority class length
            b"normal".to_vec(),           //
            vec![2],                      // kind: batch
            vec![1, 0, 0, 0, 0, 0, 0, 0], // one role set
            str1(b'r'),                   //   name
            vec![1, 0, 0, 0],             //   replicas
            vec![1, 0, 0, 0],             //   gpus_per_replica
            vec![0],                      //   no shape
            vec![0],                      //   no comm profile
            vec![0, 0],                   // gpu: model, h100-sxm
            vec![0],                      // slice: whole
            vec![0; 8],                   // no required domains
            vec![0; 8],                   // no forbidden domains
            vec![0],                      // no plane
            vec![0],                      // isolation: shared
            vec![0],                      // no spread
            vec![0],                      // no firmware
            vec![0],                      // bias: pack
            vec![0; 8],                   // no preferred domains
            vec![0],                      // no crossing limit
            vec![0],                      // no spares
            vec![0],                      // not preemptible
            vec![0; 8],                   // checkpoint grace
            vec![0],                      // no min replicas
            vec![0],                      // no max replicas
            vec![0],                      // no expected runtime
        ]
        .concat();
        assert_eq!(encoding(&minimal()), expected);
    }

    #[test]
    fn encoding_keeps_adjacent_strings_apart() {
        // "ab" + "c" and "a" + "bc" must not encode to the same bytes.
        let with = |tenant: &str, project: &str| {
            Workload::new(
                "w".parse().unwrap(),
                tenant.parse().unwrap(),
                project.parse().unwrap(),
                "q".parse().unwrap(),
                "normal".parse().unwrap(),
                WorkloadKind::Batch,
                vec![role("r", 1, 1, None)],
                Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm)),
                Preferences::default(),
                SparePolicy::NONE,
                LifecyclePolicy::default(),
                Timestamp::UNIX_EPOCH,
            )
            .unwrap()
        };
        assert_ne!(encoding(&with("ab", "c")), encoding(&with("a", "bc")));
        assert_ne!(with("ab", "c").spec_hash(), with("a", "bc").spec_hash());
    }

    #[test]
    fn encoding_keeps_required_and_forbidden_domains_apart() {
        let with = |require: Vec<DomainSelector>, forbid: Vec<DomainSelector>| {
            let constraints = Constraints::new(
                GpuSelector::Model(GpuModel::H100Sxm),
                GpuSlice::Whole,
                require,
                forbid,
                Some(PlaneId::new(0)),
                IsolationLevel::Shared,
                None,
                None,
            );
            Workload::new(
                "w".parse().unwrap(),
                "t".parse().unwrap(),
                "p".parse().unwrap(),
                "q".parse().unwrap(),
                "normal".parse().unwrap(),
                WorkloadKind::Batch,
                vec![role("r", 1, 1, None)],
                constraints,
                Preferences::default(),
                SparePolicy::NONE,
                LifecyclePolicy::default(),
                Timestamp::UNIX_EPOCH,
            )
            .unwrap()
        };
        let d = |n| DomainSelector::ById(DomainId::new(n));
        assert_ne!(
            encoding(&with(vec![d(1)], vec![])),
            encoding(&with(vec![], vec![d(1)]))
        );
    }

    #[test]
    fn role_set_rejects_bad_names_and_zero_counts() {
        assert!(matches!(
            RoleSet::new("Worker", 1, 1, None, None).unwrap_err(),
            ModelError::InvalidId {
                kind: "role set",
                ..
            }
        ));
        assert!(RoleSet::new("", 1, 1, None, None).is_err());
        assert!(matches!(
            RoleSet::new("w", 0, 1, None, None).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "replicas",
                value: 0,
                ..
            }
        ));
        assert!(matches!(
            RoleSet::new("w", 1, 0, None, None).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "gpus_per_replica",
                value: 0,
                ..
            }
        ));
    }

    #[test]
    fn role_set_total_overflow_boundary() {
        assert_eq!(role("w", u32::MAX, 1, None).total_gpus(), u32::MAX);
        assert_eq!(role("w", 65_535, 65_537, None).total_gpus(), u32::MAX);
        assert!(RoleSet::new("w", 65_536, 65_536, None, None).is_err());
        assert!(RoleSet::new("w", u32::MAX, 2, None, None).is_err());
    }

    #[test]
    fn shape_check_depends_on_kind() {
        let shape = |tp, dp| Some(ParallelismShape::new(tp, 1, dp, 1, 1).unwrap());
        // 2 replicas x 4 GPUs, shape world size 8: a training gang.
        let gang = role("w", 2, 4, shape(4, 2));
        assert!(gang.validate_for(WorkloadKind::Training).is_ok());
        assert!(matches!(
            gang.validate_for(WorkloadKind::Inference).unwrap_err(),
            ModelError::InvalidShape { .. }
        ));
        // 2 replicas x 4 GPUs, shape world size 4: inference replicas.
        let replicas = role("w", 2, 4, shape(4, 1));
        assert!(replicas.validate_for(WorkloadKind::Inference).is_ok());
        assert!(replicas.validate_for(WorkloadKind::Training).is_err());
        // Batch and interactive do not read the shape; no shape always passes.
        let odd = role("w", 2, 4, shape(3, 1));
        for kind in WorkloadKind::ALL {
            let unconstrained = matches!(kind, WorkloadKind::Batch | WorkloadKind::Interactive);
            assert_eq!(odd.validate_for(kind).is_ok(), unconstrained, "{kind:?}");
            assert!(role("w", 2, 4, None).validate_for(kind).is_ok(), "{kind:?}");
        }
    }

    #[test]
    fn lifecycle_replica_bounds() {
        let policy = |min, max| LifecyclePolicy::new(false, DurationMs::ZERO, min, max, None);
        assert!(policy(None, None).is_ok());
        assert!(policy(Some(9), None).is_ok());
        assert!(policy(None, Some(0)).is_ok());
        assert!(policy(Some(2), Some(3)).is_ok());
        assert!(policy(Some(3), Some(3)).is_ok());
        assert_eq!(
            policy(Some(4), Some(3)).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "min_replicas",
                value: 4,
                reason: "must not exceed max_replicas"
            }
        );
    }

    #[test]
    fn workload_needs_role_sets_with_unique_names() {
        assert!(matches!(
            workload_with(WorkloadKind::Batch, vec![]).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "role_sets",
                value: 0,
                ..
            }
        ));
        assert_eq!(
            workload_with(
                WorkloadKind::Batch,
                vec![
                    role("a", 1, 1, None),
                    role("b", 1, 1, None),
                    role("a", 2, 2, None)
                ]
            )
            .unwrap_err(),
            ModelError::DuplicateEntry {
                kind: "role set",
                value: "a".into()
            }
        );
    }

    #[test]
    fn workload_total_gpus_and_overflow() {
        let w = workload_with(
            WorkloadKind::Batch,
            vec![role("a", 2, 4, None), role("b", 3, 1, None)],
        )
        .unwrap();
        assert_eq!(w.total_gpus(), 11);

        let max = workload_with(
            WorkloadKind::Batch,
            vec![role("a", u32::MAX - 1, 1, None), role("b", 1, 1, None)],
        )
        .unwrap();
        assert_eq!(max.total_gpus(), u32::MAX);
        assert!(matches!(
            workload_with(
                WorkloadKind::Batch,
                vec![role("a", u32::MAX, 1, None), role("b", 1, 1, None)]
            )
            .unwrap_err(),
            ModelError::InvalidQuantity {
                field: "role_sets",
                ..
            }
        ));
    }

    #[test]
    fn workload_runs_the_shape_check_for_its_kind() {
        let shaped = || {
            vec![role(
                "w",
                2,
                4,
                Some(ParallelismShape::new(4, 1, 2, 1, 1).unwrap()),
            )]
        };
        assert!(workload_with(WorkloadKind::Training, shaped()).is_ok());
        assert!(matches!(
            workload_with(WorkloadKind::Inference, shaped()).unwrap_err(),
            ModelError::InvalidShape { .. }
        ));
    }
}
