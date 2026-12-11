//! A request's hard constraints, compiled once and checked per GPU.
//!
//! [`FilterSet::compile`] resolves everything about a request that can be
//! resolved against the topology alone: which domains its selectors mean,
//! which GPUs lie inside them, and which nodes run new enough firmware.
//! The checks the search then makes per GPU and per domain are lookups.
//!
//! # Domains
//!
//! A [`DomainSelector::ById`] names one domain; a
//! [`DomainSelector::ByLabel`] names every domain at its level whose
//! label has the given value, found by scanning that level.
//!
//! * With required domains, a GPU must be inside **at least one** of
//!   them. Required selectors that match no domain leave nowhere to
//!   place.
//! * A GPU must be outside **every** forbidden domain.
//!
//! # Firmware
//!
//! `min_firmware` is compared with the label `firmware` on the GPU's
//! Node-level domain. Both are dot-separated non-negative integers, such
//! as `1.10.2`; components are compared as numbers from the left and
//! missing ones count as zero, so `1.2` equals `1.2.0` and `1.10` is
//! newer than `1.9`. A node whose label is missing or is not such a
//! version fails the check.
//!
//! # Reason codes
//!
//! | Check | Code |
//! | --- | --- |
//! | GPU model, memory or slice | `CONSTRAINT_UNSATISFIABLE` |
//! | Held by an allocation, or taken in the overlay | `INSUFFICIENT_CAPACITY` |
//! | Health | `HEALTH_EXCLUDED` |
//! | Required and forbidden domains | `CONSTRAINT_UNSATISFIABLE` |
//! | Plane | `PLANE_UNAVAILABLE` |
//! | Firmware | `CONSTRAINT_UNSATISFIABLE` |

use std::cmp::Ordering;

use topsched_index::ClusterSnapshot;
use topsched_model::constraints::{DomainSelector, GpuSelector, IsolationLevel};
use topsched_model::gpu::{GpuSlice, GpuSpec};
use topsched_model::health::Placeability;
use topsched_model::ids::{DomainId, GpuId, PlaneId};
use topsched_model::reasons::ReasonCode;
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use crate::candidate::Overlay;
use crate::request::PlacementRequest;
use crate::{Bits, PlacementConfig, PlacementError};

/// The label on a Node-level domain that holds its firmware version.
pub const FIRMWARE_LABEL: &str = "firmware";

/// Whether a GPU with this specification suits `selector` and `slice`:
/// the selector matches and, for a MIG slice, the profile fits the GPU.
#[must_use]
pub fn gpu_acceptable(selector: &GpuSelector, slice: &GpuSlice, spec: &GpuSpec) -> bool {
    selector.matches(spec)
        && match slice {
            GpuSlice::Whole => true,
            GpuSlice::Mig(profile) => profile.fits_in(spec),
        }
}

/// Parses a dot-separated numeric version such as `1.10.2`.
fn parse_version(text: &str) -> Option<Vec<u64>> {
    text.split('.').map(parse_component).collect()
}

/// One component of a version: ASCII digits only, so no sign and no
/// whitespace.
fn parse_component(part: &str) -> Option<u64> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    part.parse().ok()
}

/// Whether the version written in `text` is at least `min`. False if
/// `text` is not a version. Does not allocate.
fn version_at_least(text: &str, min: &[u64]) -> bool {
    let mut parts = text.split('.');
    let mut wanted = min.iter();
    let mut order = Ordering::Equal;
    loop {
        let (part, want) = (parts.next(), wanted.next());
        if part.is_none() && want.is_none() {
            return order != Ordering::Less;
        }
        let have = match part {
            Some(part) => match parse_component(part) {
                Some(value) => value,
                None => return false,
            },
            None => 0,
        };
        // Keep reading after the answer is known: the rest of `text`
        // must still be a version.
        if order == Ordering::Equal {
            order = have.cmp(want.unwrap_or(&0));
        }
    }
}

/// The hard constraints of one request, resolved against one topology.
///
/// See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct FilterSet {
    gpu: GpuSelector,
    slice: GpuSlice,
    /// Whether the request has required selectors, matched or not.
    has_required: bool,
    /// The domains the required selectors resolved to: sorted, unique.
    required: Vec<DomainId>,
    /// The domains the forbidden selectors resolved to: sorted, unique.
    forbidden: Vec<DomainId>,
    /// Per GPU: inside a required domain (if any are required) and
    /// outside every forbidden one. `None` when neither is set.
    in_domains: Option<Bits>,
    /// Per domain: the lookups behind
    /// [`domain_admissible`](Self::domain_admissible). `None` when no
    /// domains are required or forbidden.
    domain_marks: Option<DomainMarks>,
    plane: Option<PlaneId>,
    isolation: IsolationLevel,
    /// Per GPU: on a node with new enough firmware. `None` when the
    /// request has no minimum.
    firmware_ok: Option<Bits>,
    allow_avoid: bool,
}

/// Per-domain marks, so that pruning a domain costs a few bit tests
/// however many domains are required or forbidden.
#[derive(Clone, Debug)]
struct DomainMarks {
    /// The domain is forbidden.
    forbidden: Bits,
    /// The domain is required.
    required: Bits,
    /// The domain is required or contains a required domain.
    holds_required: Bits,
}

impl DomainMarks {
    fn new(topology: &Topology, required: &[DomainId], forbidden: &[DomainId]) -> Self {
        let none = || Bits::new(topology.domain_count(), false);
        let mut marks = Self {
            forbidden: none(),
            required: none(),
            holds_required: none(),
        };
        for &domain in forbidden {
            marks.forbidden.set(domain.get());
        }
        for &domain in required {
            marks.required.set(domain.get());
            // `ancestor` gives the domain itself at its own level.
            for level in TopologyLevel::ALL {
                if let Some(holder) = topology.ancestor(domain, level) {
                    marks.holds_required.set(holder.get());
                }
            }
        }
        marks
    }
}

impl FilterSet {
    /// Resolves the constraints of `request` against `topology`.
    ///
    /// Takes time proportional to the domains at the levels the label
    /// selectors name, plus the GPUs inside the selected domains, plus,
    /// with a firmware minimum, the nodes. A request with no domain
    /// constraints and no firmware minimum compiles in constant time.
    ///
    /// # Errors
    ///
    /// Returns [`PlacementError::InvalidRequest`] if `config` is invalid,
    /// if a [`DomainSelector::ById`] names a domain the topology does not
    /// have, or if `min_firmware` is not a dot-separated numeric version.
    pub fn compile(
        topology: &Topology,
        request: &PlacementRequest,
        config: &PlacementConfig,
    ) -> Result<Self, PlacementError> {
        config.validate()?;
        let constraints = &request.constraints;
        let required = resolve(topology, constraints.require_domains())?;
        let forbidden = resolve(topology, constraints.forbid_domains())?;
        let has_required = !constraints.require_domains().is_empty();

        let constrained = has_required || !forbidden.is_empty();
        let domain_marks = constrained.then(|| DomainMarks::new(topology, &required, &forbidden));
        let in_domains = constrained.then(|| {
            let mut inside = Bits::new(topology.gpu_count(), !has_required);
            for &domain in &required {
                for gpu in topology.gpus_in(domain) {
                    inside.set(gpu.get());
                }
            }
            for &domain in &forbidden {
                for gpu in topology.gpus_in(domain) {
                    inside.clear(gpu.get());
                }
            }
            inside
        });

        let firmware_ok = match constraints.min_firmware() {
            None => None,
            Some(text) => {
                let min = parse_version(text).ok_or_else(|| {
                    PlacementError::InvalidRequest(format!(
                        "min_firmware {text:?} is not a dot-separated numeric version"
                    ))
                })?;
                let mut ok = Bits::new(topology.gpu_count(), false);
                for node in topology.nodes() {
                    let new_enough = topology
                        .domain(node.domain())
                        .and_then(|domain| domain.labels().get(FIRMWARE_LABEL))
                        .is_some_and(|label| version_at_least(label, &min));
                    if new_enough {
                        for gpu in node.gpus() {
                            ok.set(gpu.get());
                        }
                    }
                }
                Some(ok)
            }
        };

        Ok(Self {
            gpu: request.gpu.clone(),
            slice: request.slice.clone(),
            has_required,
            required,
            forbidden,
            in_domains,
            domain_marks,
            plane: constraints.plane(),
            isolation: constraints.isolation(),
            firmware_ok,
            allow_avoid: config.allow_avoid_gpus,
        })
    }

    /// The domains the placement must stay inside one of: sorted, with no
    /// duplicates. Empty both when nothing is required and when the
    /// required selectors matched nothing; see
    /// [`has_required`](Self::has_required).
    #[must_use]
    pub fn required(&self) -> &[DomainId] {
        &self.required
    }

    /// Whether the request requires domains at all.
    #[must_use]
    pub fn has_required(&self) -> bool {
        self.has_required
    }

    /// The domains the placement must stay out of: sorted, with no
    /// duplicates.
    #[must_use]
    pub fn forbidden(&self) -> &[DomainId] {
        &self.forbidden
    }

    /// The fabric plane the placement must use, if it is pinned to one.
    #[must_use]
    pub fn plane(&self) -> Option<PlaneId> {
        self.plane
    }

    /// The isolation the request asks for.
    #[must_use]
    pub fn isolation(&self) -> IsolationLevel {
        self.isolation
    }

    /// Whether `gpu` may run a rank of the request, given the snapshot
    /// and what the overlay has already taken. Does not allocate.
    ///
    /// The checks run in this order, and the first to fail decides the
    /// code:
    ///
    /// 1. the GPU's model and memory suit the selector and the slice;
    /// 2. no allocation holds the GPU and the overlay has not taken it;
    /// 3. the GPU's health is not Excluded, nor Avoid when the
    ///    configuration does not allow Avoid GPUs;
    /// 4. the GPU is inside a required domain, when any are required, and
    ///    outside every forbidden one;
    /// 5. under a plane constraint, the GPU has a NIC on that plane whose
    ///    health is not Excluded;
    /// 6. under a firmware minimum, the GPU's node is new enough.
    ///
    /// # Errors
    ///
    /// Returns the [`ReasonCode`] of the first failed check; see the
    /// [module documentation](self#reason-codes).
    ///
    /// # Panics
    ///
    /// Panics if `gpu` is not from the snapshot's topology, or if the
    /// filter set or the overlay was made for a different topology.
    #[track_caller]
    pub fn gpu_ok(
        &self,
        snapshot: &ClusterSnapshot,
        overlay: &Overlay,
        gpu: GpuId,
    ) -> Result<(), ReasonCode> {
        let topology = snapshot.topology();
        let Some(device) = topology.gpu(gpu) else {
            panic!("ID {gpu} does not belong to this topology");
        };
        if !gpu_acceptable(&self.gpu, &self.slice, &device.spec) {
            return Err(ReasonCode::ConstraintUnsatisfiable);
        }
        if !snapshot.occupancy(gpu).is_free() || overlay.is_taken(gpu) {
            return Err(ReasonCode::InsufficientCapacity);
        }
        match snapshot.gpu_health(gpu).0 {
            Placeability::Placeable => {}
            Placeability::Avoid if self.allow_avoid => {}
            Placeability::Avoid | Placeability::Excluded => {
                return Err(ReasonCode::HealthExcluded);
            }
        }
        if self
            .in_domains
            .as_ref()
            .is_some_and(|inside| !inside.get(gpu.get()))
        {
            return Err(ReasonCode::ConstraintUnsatisfiable);
        }
        if let Some(plane) = self.plane {
            let health = snapshot.health();
            let reachable = topology.nics_of(gpu).iter().any(|&nic| {
                topology.nic(nic).is_some_and(|n| n.plane() == plane)
                    && health.nic(nic).0 != Placeability::Excluded
            });
            if !reachable {
                return Err(ReasonCode::PlaneUnavailable);
            }
        }
        if self
            .firmware_ok
            .as_ref()
            .is_some_and(|ok| !ok.get(gpu.get()))
        {
            return Err(ReasonCode::ConstraintUnsatisfiable);
        }
        Ok(())
    }

    /// Whether the search should look inside `domain` at all. Does not
    /// allocate.
    ///
    /// A domain is not admissible if
    ///
    /// * it lies entirely inside a forbidden domain: it is one, or one of
    ///   its ancestors is; or
    /// * domains are required and it is none of them, contains none of
    ///   them and lies inside none of them.
    ///
    /// An admissible domain may still hold GPUs that
    /// [`gpu_ok`](Self::gpu_ok) refuses: this prunes, it does not decide.
    ///
    /// # Errors
    ///
    /// Returns [`ReasonCode::ConstraintUnsatisfiable`].
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from `topology`.
    #[track_caller]
    pub fn domain_admissible(
        &self,
        topology: &Topology,
        domain: DomainId,
    ) -> Result<(), ReasonCode> {
        if topology.domain(domain).is_none() {
            panic!("ID {domain} does not belong to this topology");
        }
        let Some(marks) = &self.domain_marks else {
            return Ok(());
        };
        // `ancestor` gives the domain itself at its own level, so this
        // asks about the domain and everything that contains it.
        let inside_any = |set: &Bits| {
            TopologyLevel::ALL.into_iter().any(|level| {
                topology
                    .ancestor(domain, level)
                    .is_some_and(|holder| set.get(holder.get()))
            })
        };
        if inside_any(&marks.forbidden) {
            return Err(ReasonCode::ConstraintUnsatisfiable);
        }
        if self.has_required
            && !marks.holds_required.get(domain.get())
            && !inside_any(&marks.required)
        {
            return Err(ReasonCode::ConstraintUnsatisfiable);
        }
        Ok(())
    }

    /// Whether the request's isolation can be had on the node or NVLink
    /// domain `domain`. Does not allocate.
    ///
    /// * Under [`IsolationLevel::Shared`], always.
    /// * Under [`IsolationLevel::ExclusiveNode`], if every GPU on the
    ///   node is free.
    /// * Under [`IsolationLevel::ExclusiveNvlinkDomain`], if every GPU in
    ///   the NVLink domain is free.
    ///
    /// Free means held by no allocation and not taken in the overlay,
    /// whatever its health. `domain` may be the node, the NVLink domain or
    /// anything inside them: the check moves up to the level the isolation
    /// is about. Given a wider domain, it covers all of that domain.
    ///
    /// # Panics
    ///
    /// Panics if `domain` is not from the snapshot's topology, or if the
    /// overlay was made for a different topology.
    #[must_use]
    #[track_caller]
    pub fn isolation_ok(
        &self,
        snapshot: &ClusterSnapshot,
        overlay: &Overlay,
        domain: DomainId,
    ) -> bool {
        let level = match self.isolation {
            IsolationLevel::Shared => return true,
            IsolationLevel::ExclusiveNode => TopologyLevel::Node,
            IsolationLevel::ExclusiveNvlinkDomain => TopologyLevel::NvlinkDomain,
        };
        let topology = snapshot.topology();
        let whole = topology.ancestor(domain, level).unwrap_or(domain);
        topology
            .gpus_in(whole)
            .iter()
            .all(|&gpu| snapshot.occupancy(gpu).is_free() && !overlay.is_taken(gpu))
    }
}

/// The domains `selectors` mean in `topology`: sorted, with no duplicates.
pub(crate) fn resolve(
    topology: &Topology,
    selectors: &[DomainSelector],
) -> Result<Vec<DomainId>, PlacementError> {
    let mut domains = Vec::new();
    for selector in selectors {
        match selector {
            DomainSelector::ById(id) => {
                if topology.domain(*id).is_none() {
                    return Err(PlacementError::InvalidRequest(format!(
                        "{selector} is not in the topology"
                    )));
                }
                domains.push(*id);
            }
            DomainSelector::ByLabel { level, key, value } => {
                domains.extend(topology.domains_at(*level).iter().copied().filter(|&id| {
                    topology
                        .domain(id)
                        .is_some_and(|domain| domain.labels().get(key) == Some(value))
                }));
            }
        }
    }
    domains.sort_unstable();
    domains.dedup();
    Ok(domains)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_parse_strictly() {
        assert_eq!(parse_version("1.10.2"), Some(vec![1, 10, 2]));
        assert_eq!(parse_version("7"), Some(vec![7]));
        assert_eq!(parse_version("007.0"), Some(vec![7, 0]));
        for bad in [
            "", "1.", ".1", "1..2", "v1.2", "1.2-rc1", "+1", "-1", " 1", "1.x",
        ] {
            assert_eq!(parse_version(bad), None, "{bad:?}");
        }
        // A component too large for u64 is not a version.
        assert_eq!(parse_version("99999999999999999999"), None);
    }

    #[test]
    fn versions_compare_numerically() {
        let at_least = |have: &str, min: &str| version_at_least(have, &parse_version(min).unwrap());
        assert!(at_least("1.2.0", "1.2.0"));
        assert!(at_least("1.10", "1.9"));
        assert!(!at_least("1.9", "1.10"));
        assert!(at_least("2", "1.99.99"));
        assert!(!at_least("1.99.99", "2"));
        // Missing components are zero.
        assert!(at_least("1.2", "1.2.0"));
        assert!(at_least("1.2.0", "1.2"));
        assert!(at_least("1.2.0.1", "1.2"));
        assert!(!at_least("1.2", "1.2.0.1"));
        assert!(at_least("0", "0.0.0"));
    }

    #[test]
    fn a_malformed_version_is_never_new_enough() {
        let min = parse_version("1.0").unwrap();
        for bad in ["", "abc", "2.x", "2.", "9.9-beta", "2..0"] {
            assert!(!version_at_least(bad, &min), "{bad:?}");
        }
        // Even when its leading components already exceed the minimum.
        assert!(!version_at_least("5.0.oops", &min));
    }
}
