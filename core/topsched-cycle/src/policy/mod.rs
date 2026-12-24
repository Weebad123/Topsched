//! The policy of a cycle: its settings, its hooks and their fingerprint.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`traits`] | The hooks: [`WeightsPolicy`], [`PreemptionGate`] and [`AdmissionLimits`]. |
//! | [`builtin`] | The hooks that come with the scheduler. |
//!
//! * A [`PolicyConfig`] is the settings: those of admission, placement
//!   and the indexes, and the cycle's own switches and timeouts.
//! * A [`PolicySet`] is a configuration with its three hooks: everything
//!   that shapes what a cycle decides.
//! * A [`PolicyRegistry`] holds the sets an operator has defined, by
//!   name and version, and says which one is in force.
//!
//! # The fingerprint
//!
//! [`PolicySet::fingerprint`] is a 64-bit number that identifies a
//! policy. A cycle's output records it, so that a decision can always be
//! traced to the exact policy it was made under, and a replay can refuse
//! to run under another.
//!
//! It is the FNV-1a hash of a canonical encoding of the set:
//!
//! * an encoding version byte, currently `2`;
//! * every field of the [`PolicyConfig`], in declaration order, nested
//!   configurations field by field in theirs;
//! * for each hook, its name and its parameters.
//!
//! One field is encoded only when it says something:
//! [`weight_scale_bp`](PolicyConfig::weight_scale_bp), the last, adds
//! its entries if it has any and nothing if it is empty, so that a
//! policy that scales no weight has the fingerprint it had before
//! weights could be scaled.
//!
//! Integers are fixed-width little-endian, `bool` is one byte, a string
//! is its byte length as `u64` and then its UTF-8 bytes, a map is its
//! entry count as `u64` and then its entries in key order, and an enum
//! is a one-byte tag given here, not its position in the source. The
//! encoding of a set is therefore unique: sets that differ in any field
//! have different encodings, and, short of a hash collision, different
//! fingerprints.
//!
//! Nothing in it depends on the platform, the process or the order in
//! which a map was filled: the fingerprint of a policy is the same on
//! every run. Changing the encoding means changing the version byte.
//!
//! This is a fingerprint for telling policies apart, not a
//! cryptographic hash.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use topsched_admission::{AdmissionConfig, OrderingPolicy};
use topsched_index::IndexConfig;
use topsched_model::error::ModelError;
use topsched_model::ids::DurationMs;
use topsched_model::topology::{LinkKind, TopologyLevel};
use topsched_model::workload::Workload;
use topsched_placement::{Budget, PlacementConfig, ScoreTerm, Weights};

use crate::{CycleError, Fnv1a};

pub mod traits;

pub mod builtin;

pub use builtin::{AllowAllGate, FixedLimits, KindWeights, MaxLostWorkGate};
pub use traits::{AdmissionLimits, PreemptionGate, WeightsPolicy};

/// The version of the byte encoding behind
/// [`PolicySet::fingerprint`]. Bump it whenever the encoding changes,
/// so that old and new fingerprints never agree by accident.
pub const FINGERPRINT_ENCODING_VERSION: u8 = 2;

/// The settings of a policy.
///
/// Deserialization fills in missing fields from [`Default`] and refuses
/// fields it does not know. The fields are public, so a value built or
/// changed by hand should be checked with [`validate`](Self::validate).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PolicyConfig {
    /// The policy's name. Not empty. Default `default`.
    pub name: String,
    /// The policy's version. A changed policy keeps its name and gets a
    /// new version. Default 1.
    pub version: u32,
    /// The settings of admission.
    pub admission: AdmissionConfig,
    /// The settings of placement.
    pub placement: PlacementConfig,
    /// The limits of one placement search.
    pub budget: Budget,
    /// The settings of the indexes.
    pub index: IndexConfig,
    /// Whether the cycle may stop running workloads for waiting ones.
    /// Default true.
    pub preemption_enabled: bool,
    /// Whether the cycle holds capacity for workloads that cannot
    /// start. Default true.
    pub reservations_enabled: bool,
    /// The fewest GPUs a workload must ask for to have capacity
    /// reserved for it. Smaller workloads find room as it comes free;
    /// holding capacity for each of them would only get in the way.
    /// Default 8.
    pub reservation_min_gpus: u32,
    /// Whether workloads may use reserved capacity until it is needed.
    /// Default true.
    pub backfill_enabled: bool,
    /// Whether inference replicas are placed before everything else in
    /// a cycle, on the fast path. Default true.
    pub inference_first: bool,
    /// Whether workloads that tie in the order of a cycle are shuffled,
    /// with the cycle's seed, rather than taken by ID. Default false.
    pub tie_shuffle: bool,
    /// How long an allocation may stay Committed before its fabric is
    /// reported ready. After that it is rolled back. Above zero.
    /// Default 2 minutes.
    pub fabric_ready_timeout: DurationMs,
    /// How long an allocation may stay FabricReady before its processes
    /// are reported bound. Above zero. Default 5 minutes.
    pub bind_timeout: DurationMs,
    /// How long an allocation may stay Releasing before its release is
    /// taken as done. Above zero. Default 5 minutes.
    pub release_timeout: DurationMs,
    /// How long an allocation that has ended is kept in the snapshot,
    /// for explanations, before it is removed. Default 10 minutes.
    pub retain_terminal_for: DurationMs,
    /// The work one cycle may do, in the units the cycle counts: the
    /// expansions of its searches and the entries it looks at. Above
    /// zero. Default 2 000 000.
    pub max_cycle_work_units: u64,
    /// The weight of a term of the placement score, in basis points
    /// of what the set's weights hook gives the workload: 0 turns the
    /// term off, 10 000 leaves it, 20 000 doubles it. A term that is
    /// not named is left as the hook gives it. It is how a policy file
    /// says what a placement is scored by — `weight_scale_bp = { hops
    /// = 0 }` scores without regard to switch hops — without a hook of
    /// its own. Default empty, which is not written when the policy is
    /// serialized.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub weight_scale_bp: BTreeMap<ScoreTerm, u32>,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            name: "default".to_owned(),
            version: 1,
            admission: AdmissionConfig::default(),
            placement: PlacementConfig::default(),
            budget: Budget::default(),
            index: IndexConfig::default(),
            preemption_enabled: true,
            reservations_enabled: true,
            reservation_min_gpus: 8,
            backfill_enabled: true,
            inference_first: true,
            tie_shuffle: false,
            fabric_ready_timeout: DurationMs::from_millis(120_000),
            bind_timeout: DurationMs::from_millis(300_000),
            release_timeout: DurationMs::from_millis(300_000),
            retain_terminal_for: DurationMs::from_millis(600_000),
            max_cycle_work_units: 2_000_000,
            weight_scale_bp: BTreeMap::new(),
        }
    }
}

impl PolicyConfig {
    /// Checks the configuration: the name is not empty; the admission,
    /// placement and index settings pass their own checks; the three
    /// lifecycle timeouts and `max_cycle_work_units` are above zero.
    ///
    /// # Errors
    ///
    /// * [`CycleError::Model`] holding a [`ModelError::InvalidQuantity`]
    ///   that names the first offending field of this configuration, or
    ///   whatever the admission and index checks refused.
    /// * [`CycleError::InconsistentInputs`] with what the placement
    ///   check refused.
    pub fn validate(&self) -> Result<(), CycleError> {
        let zero = |field: &'static str, reason: &'static str| {
            Err(CycleError::Model(ModelError::InvalidQuantity {
                field,
                value: 0,
                reason,
            }))
        };
        if self.name.is_empty() {
            return zero("name", "a policy needs a name");
        }
        self.admission.validate()?;
        self.placement.validate()?;
        self.index.validate()?;
        for (field, timeout) in [
            ("fabric_ready_timeout", self.fabric_ready_timeout),
            ("bind_timeout", self.bind_timeout),
            ("release_timeout", self.release_timeout),
        ] {
            if timeout == DurationMs::ZERO {
                return zero(field, "must be above zero");
            }
        }
        if self.max_cycle_work_units == 0 {
            return zero("max_cycle_work_units", "must be above zero");
        }
        Ok(())
    }

    /// The policy written as `name@version`.
    #[must_use]
    pub fn label(&self) -> String {
        label(&self.name, self.version)
    }
}

fn label(name: &str, version: u32) -> String {
    format!("{name}@{version}")
}

/// Writes the canonical encoding of `config`. See
/// [the module documentation](self#the-fingerprint).
///
/// Every struct is taken apart by name, with no `..`: a field added to
/// any of them fails to compile here until it is encoded. Every enum is
/// matched exhaustively and given an explicit tag, so that a new
/// variant needs a tag and reordering variants changes nothing.
fn encode_config(h: &mut Fnv1a, config: &PolicyConfig) {
    let PolicyConfig {
        name,
        version,
        admission,
        placement,
        budget,
        index,
        preemption_enabled,
        reservations_enabled,
        reservation_min_gpus,
        backfill_enabled,
        inference_first,
        tie_shuffle,
        fabric_ready_timeout,
        bind_timeout,
        release_timeout,
        retain_terminal_for,
        max_cycle_work_units,
        weight_scale_bp,
    } = config;
    h.str(name);
    h.u32(*version);

    let ordering = |h: &mut Fnv1a, policy: OrderingPolicy| {
        h.u8(match policy {
            OrderingPolicy::Fifo => 0,
            OrderingPolicy::LeastAttainedService => 1,
        });
    };
    let AdmissionConfig {
        half_life,
        current_weight,
        history_weight,
        aging_step,
        aging_cap,
        default_policy,
        queue_policies,
        reservation_slip_tolerance,
        default_runtime_estimate,
        max_preemption_victims,
        min_runtime_before_preemption,
    } = admission;
    h.u64(half_life.as_millis());
    h.u32(*current_weight);
    h.u32(*history_weight);
    h.u64(aging_step.as_millis());
    h.u32(*aging_cap);
    ordering(h, *default_policy);
    h.len(queue_policies.len());
    for (queue, policy) in queue_policies {
        h.str(queue.as_str());
        ordering(h, *policy);
    }
    h.u64(reservation_slip_tolerance.as_millis());
    h.u64(default_runtime_estimate.as_millis());
    h.u32(*max_preemption_victims);
    h.u64(min_runtime_before_preemption.as_millis());

    let PlacementConfig {
        cross_domain_share_bp,
        allow_avoid_gpus,
        max_scope_level,
    } = placement;
    h.u32(*cross_domain_share_bp);
    h.bool(*allow_avoid_gpus);
    h.u8(match max_scope_level {
        TopologyLevel::Site => 0,
        TopologyLevel::Plane => 1,
        TopologyLevel::SpineGroup => 2,
        TopologyLevel::Leaf => 3,
        TopologyLevel::NvlinkDomain => 4,
        TopologyLevel::Node => 5,
        TopologyLevel::PcieSwitch => 6,
        TopologyLevel::Gpu => 7,
    });

    let Budget {
        beam_width,
        max_expansions,
        max_candidates,
        fast_path_max_expansions,
    } = budget;
    h.u32(*beam_width);
    h.u64(*max_expansions);
    h.u32(*max_candidates);
    h.u64(*fast_path_max_expansions);

    let IndexConfig {
        admissible_share_bp,
        per_kind_share_bp,
        degraded_share_bp,
    } = index;
    h.u32(*admissible_share_bp);
    h.len(per_kind_share_bp.len());
    for (kind, share) in per_kind_share_bp {
        h.u8(match kind {
            LinkKind::Nvlink => 0,
            LinkKind::Infiniband => 1,
            LinkKind::Ethernet => 2,
            LinkKind::Pcie => 3,
        });
        h.u32(*share);
    }
    h.u32(*degraded_share_bp);

    h.bool(*preemption_enabled);
    h.bool(*reservations_enabled);
    h.u32(*reservation_min_gpus);
    h.bool(*backfill_enabled);
    h.bool(*inference_first);
    h.bool(*tie_shuffle);
    h.u64(fabric_ready_timeout.as_millis());
    h.u64(bind_timeout.as_millis());
    h.u64(release_timeout.as_millis());
    h.u64(retain_terminal_for.as_millis());
    h.u64(*max_cycle_work_units);
    // Nothing for no scale at all: a policy that scales no weight has
    // the fingerprint it had before weights could be scaled.
    if !weight_scale_bp.is_empty() {
        h.len(weight_scale_bp.len());
        for (term, scale) in weight_scale_bp {
            h.u8(match term {
                ScoreTerm::Hops => 0,
                ScoreTerm::OversubCrossings => 1,
                ScoreTerm::Fragmentation => 2,
                ScoreTerm::HealthRisk => 3,
                ScoreTerm::RailMisalignment => 4,
                ScoreTerm::Spread => 5,
                ScoreTerm::Perf => 6,
            });
            h.u32(*scale);
        }
    }
}

/// A configuration with its three hooks: everything that shapes what a
/// cycle decides.
#[derive(Debug)]
pub struct PolicySet {
    config: PolicyConfig,
    weights: Box<dyn WeightsPolicy>,
    gate: Box<dyn PreemptionGate>,
    limits: Box<dyn AdmissionLimits>,
}

impl PolicySet {
    /// A set with the given hooks.
    #[must_use]
    pub fn new(
        config: PolicyConfig,
        weights: Box<dyn WeightsPolicy>,
        gate: Box<dyn PreemptionGate>,
        limits: Box<dyn AdmissionLimits>,
    ) -> Self {
        Self {
            config,
            weights,
            gate,
            limits,
        }
    }

    /// A set with the hooks that come with the scheduler:
    /// [`KindWeights`], [`AllowAllGate`] and the default
    /// [`FixedLimits`].
    #[must_use]
    pub fn builtin(config: PolicyConfig) -> Self {
        Self::new(
            config,
            Box::new(KindWeights),
            Box::new(AllowAllGate),
            Box::new(FixedLimits::default()),
        )
    }

    /// The settings.
    #[must_use]
    pub fn config(&self) -> &PolicyConfig {
        &self.config
    }

    /// The hook that chooses scoring weights.
    #[must_use]
    pub fn weights(&self) -> &dyn WeightsPolicy {
        &*self.weights
    }

    /// The weights `workload` is placed by: those the
    /// [hook](Self::weights) gives it, each scaled as the
    /// configuration's
    /// [`weight_scale_bp`](PolicyConfig::weight_scale_bp) says.
    #[must_use]
    pub fn weights_for(&self, workload: &Workload) -> Weights {
        let mut weights = self.weights.weights(workload);
        for (term, scale_bp) in &self.config.weight_scale_bp {
            let scaled = u128::from(weights.get(*term)) * u128::from(*scale_bp) / 10_000;
            weights.set(*term, u64::try_from(scaled).unwrap_or(u64::MAX));
        }
        weights
    }

    /// The hook that allows or refuses preemptions.
    #[must_use]
    pub fn gate(&self) -> &dyn PreemptionGate {
        &*self.gate
    }

    /// The hook that bounds the admissions of a cycle.
    #[must_use]
    pub fn limits(&self) -> &dyn AdmissionLimits {
        &*self.limits
    }

    /// The set's name: its configuration's.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.config.name
    }

    /// The set's version: its configuration's.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.config.version
    }

    /// The number that identifies this policy. See
    /// [the module documentation](self#the-fingerprint).
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut h = Fnv1a::new();
        h.u8(FINGERPRINT_ENCODING_VERSION);
        encode_config(&mut h, &self.config);
        for (name, params) in [
            (self.weights.name(), self.weights.params()),
            (self.gate.name(), self.gate.params()),
            (self.limits.name(), self.limits.params()),
        ] {
            h.str(name);
            h.u64(params);
        }
        h.finish()
    }
}

impl Default for PolicySet {
    /// The built-in hooks with the default configuration.
    fn default() -> Self {
        Self::builtin(PolicyConfig::default())
    }
}

/// The policies an operator has defined, by name and version, and the
/// one in force.
///
/// A registry always has an active policy: it is made with one.
#[derive(Debug)]
pub struct PolicyRegistry {
    sets: BTreeMap<(String, u32), PolicySet>,
    active: (String, u32),
}

impl PolicyRegistry {
    /// A registry holding `initial`, which is active.
    ///
    /// # Errors
    ///
    /// As [`PolicyConfig::validate`], for the set's configuration.
    pub fn new(initial: PolicySet) -> Result<Self, CycleError> {
        initial.config.validate()?;
        let key = (initial.config.name.clone(), initial.config.version);
        Ok(Self {
            sets: BTreeMap::from([(key.clone(), initial)]),
            active: key,
        })
    }

    /// Adds a set under its configuration's name and version. The
    /// active policy does not change.
    ///
    /// # Errors
    ///
    /// * As [`PolicyConfig::validate`], for the set's configuration.
    /// * [`CycleError::Model`] holding a [`ModelError::DuplicateEntry`]
    ///   if a set with that name and version is registered already: a
    ///   policy that is changed gets a new version.
    ///
    /// Nothing changes on an error.
    pub fn register(&mut self, set: PolicySet) -> Result<(), CycleError> {
        set.config.validate()?;
        let key = (set.config.name.clone(), set.config.version);
        if self.sets.contains_key(&key) {
            return Err(CycleError::Model(ModelError::DuplicateEntry {
                kind: "policy",
                value: label(&key.0, key.1),
            }));
        }
        self.sets.insert(key, set);
        Ok(())
    }

    /// Puts the set `name` at `version` in force.
    ///
    /// # Errors
    ///
    /// Returns [`CycleError::UnknownPolicy`] if no such set is
    /// registered. The active policy is then unchanged.
    pub fn activate(&mut self, name: &str, version: u32) -> Result<(), CycleError> {
        let key = (name.to_owned(), version);
        if !self.sets.contains_key(&key) {
            return Err(CycleError::UnknownPolicy(label(name, version)));
        }
        self.active = key;
        Ok(())
    }

    /// The policy in force.
    #[must_use]
    pub fn active(&self) -> &PolicySet {
        // The active key is only ever set to a key of the map, and
        // nothing is removed from the map.
        &self.sets[&self.active]
    }

    /// The set `name` at `version`, if it is registered.
    #[must_use]
    pub fn get(&self, name: &str, version: u32) -> Option<&PolicySet> {
        self.sets.get(&(name.to_owned(), version))
    }

    /// The latest registered version of `name`, if there is one.
    #[must_use]
    pub fn latest(&self, name: &str) -> Option<&PolicySet> {
        self.sets
            .range((name.to_owned(), 0)..=(name.to_owned(), u32::MAX))
            .next_back()
            .map(|(_, set)| set)
    }

    /// Every registered set, by name and then version.
    pub fn sets(&self) -> impl ExactSizeIterator<Item = &PolicySet> + '_ {
        self.sets.values()
    }

    /// The number of registered sets. Never zero.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sets.len()
    }

    /// Whether the registry holds no set. Never true: it is made with
    /// one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }
}

impl Default for PolicyRegistry {
    /// A registry holding the default [`PolicySet`], active.
    fn default() -> Self {
        let initial = PolicySet::default();
        let key = (initial.config.name.clone(), initial.config.version);
        Self {
            sets: BTreeMap::from([(key.clone(), initial)]),
            active: key,
        }
    }
}
