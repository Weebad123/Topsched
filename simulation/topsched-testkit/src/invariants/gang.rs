//! Invariants of a workload's allocation: that it is all there, laid
//! out as its shape needs, alone where it asked to be alone, and where
//! its constraints allow.
//!
//! | Invariant | Holds if |
//! | --- | --- |
//! | [`GangComplete`] | A gang's live allocation has a rank for every GPU of every role set, role set by role set, and the spares its spare policy asks for. |
//! | [`TensorGroupsLocal`] | Every tensor-parallel group of a gang sits inside one NVLink domain. |
//! | [`ReplicasLocal`] | An inference allocation is whole replicas, and each replica sits inside one NVLink domain. |
//! | [`IsolationRespected`] | A workload that asked for a node or an NVLink domain to itself shares none with another live allocation. |
//! | [`ConstraintsRespected`] | Every GPU is inside a required domain and outside every forbidden one, every rank sends on the plane asked for, and every node runs firmware new enough. |
//! | [`OneLiveAllocation`] | No workload has two live allocations. |
//!
//! All are [`Severity::Safety`], but for one case of [`GangComplete`]:
//! see there. An allocation whose workload has no spec in the subject
//! is passed over by all but [`OneLiveAllocation`].
//!
//! # The rank layout
//!
//! The ranks of a gang are its role sets one after the other, each a
//! run of ranks with the role set's name. Within a run, rank `r` (from
//! 0) of a shape `(tp, pp, dp, cp)` has the coordinates
//!
//! ```text
//! r = tp_i + tp × (cp_i + cp × (dp_i + dp × pp_i))
//! ```
//!
//! so a tensor group is `tp` neighbouring ranks: `k × tp` to
//! `(k + 1) × tp − 1`. A role set with no shape is read as the placer
//! reads it: tensor parallel within a replica, `tp = gpus_per_replica`.
//!
//! An inference allocation is its replicas one after the other, each
//! `gpus_per_replica` neighbouring ranks; a resize adds replicas at the
//! end and takes them from the end.

use std::collections::{BTreeMap, BTreeSet};

use topsched_model::allocation::Allocation;
use topsched_model::constraints::{DomainSelector, IsolationLevel};
use topsched_model::ids::{AllocationId, DomainId, GpuId, NodeId, WorkloadId};
use topsched_model::workload::{RoleSet, Workload, WorkloadKind};
use topsched_topology::Topology;

use super::{Invariant, Severity, StateSubject, Violation};

/// The label on a Node-level domain that holds its firmware version.
const FIRMWARE_LABEL: &str = "firmware";

/// Whether `workload` is placed as a gang: every kind but inference.
fn is_gang(workload: &Workload) -> bool {
    workload.kind() != WorkloadKind::Inference
}

/// The live allocations of the subject with the spec of their
/// workload, for those that have one.
fn with_specs<'a>(
    subject: &StateSubject<'a>,
) -> impl Iterator<Item = (&'a Allocation, &'a Workload)> + 'a {
    let workloads = subject.workloads;
    subject
        .occupying()
        .filter_map(move |allocation| Some((allocation, workloads.get(allocation.workload())?)))
}

/// The runs of neighbouring ranks with one role name: the name, and
/// the GPUs in rank order.
fn runs(allocation: &Allocation) -> Vec<(&str, Vec<GpuId>)> {
    let mut runs: Vec<(&str, Vec<GpuId>)> = Vec::new();
    for rank in allocation.ranks() {
        match runs.last_mut() {
            Some((role, gpus)) if *role == rank.role => gpus.push(rank.gpu),
            _ => runs.push((&rank.role, vec![rank.gpu])),
        }
    }
    runs
}

/// The tensor degree of `role_set`: its shape's, or its GPUs per
/// replica if it has no shape.
fn tensor_degree(role_set: &RoleSet) -> u32 {
    role_set
        .shape()
        .map_or(role_set.gpus_per_replica(), |shape| shape.tp())
        .max(1)
}

/// The NVLink domains of `gpus`, for those the cluster has.
fn nvlink_domains(topology: &Topology, gpus: &[GpuId]) -> BTreeSet<DomainId> {
    gpus.iter()
        .filter_map(|gpu| topology.gpu(*gpu).map(|found| found.nvlink_domain))
        .collect()
}

fn violation(
    invariant: &'static str,
    severity: Severity,
    allocation: &Allocation,
    message: String,
) -> Violation {
    Violation::new(invariant, severity, message)
        .about(format!("allocation/{}", allocation.id()))
        .about(format!("workload/{}", allocation.workload()))
}

/// A gang's live allocation is the whole gang.
///
/// * It has one run of ranks for each role set, of the role set's
///   GPUs: its shape's world size, which is `replicas ×
///   gpus_per_replica`. Together that is the sum of the world sizes.
/// * It holds the spares its [`SparePolicy`] asks for. The placer
///   gives each role set the spares of its own GPUs, so for a workload
///   of several role sets the number may be anything from
///   `spares_for(total)` to the sum over the role sets; for one role
///   set the two are the same.
///
/// More ranks or fewer, a role set missing or doubled, or more spares
/// than the policy allows, is a [`Severity::Safety`] violation. Fewer
/// spares than the policy asks for is reported as
/// [`Severity::Quality`]: a spare that took over from a failed GPU,
/// or was dropped when it failed itself, is not replaced, and the gang
/// runs on unprotected.
///
/// Inference allocations are [`ReplicasLocal`]'s.
///
/// [`SparePolicy`]: topsched_model::constraints::SparePolicy
#[derive(Clone, Copy, Debug, Default)]
pub struct GangComplete;

impl Invariant<StateSubject<'_>> for GangComplete {
    fn name(&self) -> &'static str {
        "gang_complete"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        for (allocation, workload) in with_specs(subject) {
            if !is_gang(workload) {
                continue;
            }
            let mut wrong = |severity, what: String| {
                out.push(violation(
                    self.name(),
                    severity,
                    allocation,
                    format!(
                        "allocation {} of gang {}: {what}",
                        allocation.id(),
                        workload.id()
                    ),
                ));
            };
            let total: u32 = workload.role_sets().iter().map(RoleSet::total_gpus).sum();
            let ranks = allocation.ranks().len();
            if ranks != total as usize {
                wrong(
                    Severity::Safety,
                    format!("{ranks} rank(s) for a gang of {total}"),
                );
            }
            // One run for each role set, of its size.
            let mut seen = BTreeSet::new();
            for (role, gpus) in runs(allocation) {
                let Some(set) = workload.role_sets().iter().find(|set| set.name() == role) else {
                    wrong(
                        Severity::Safety,
                        format!(
                            "{} rank(s) of role {role}, which the gang does not have",
                            gpus.len()
                        ),
                    );
                    continue;
                };
                if !seen.insert(role) {
                    wrong(
                        Severity::Safety,
                        format!("the ranks of role {role} are in two runs"),
                    );
                }
                if gpus.len() != set.total_gpus() as usize {
                    wrong(
                        Severity::Safety,
                        format!(
                            "{} rank(s) of role {role}, which has {}",
                            gpus.len(),
                            set.total_gpus()
                        ),
                    );
                }
            }
            for set in workload.role_sets() {
                if !seen.contains(set.name()) {
                    wrong(Severity::Safety, format!("no rank of role {}", set.name()));
                }
            }
            // Spares.
            let spares = allocation.spares().len() as u32;
            let least = workload.spares().spares_for(total);
            let most: u32 = workload
                .role_sets()
                .iter()
                .map(|set| workload.spares().spares_for(set.total_gpus()))
                .sum();
            if spares > most.max(least) {
                wrong(
                    Severity::Safety,
                    format!(
                        "{spares} spare(s) where the spare policy allows {}",
                        most.max(least)
                    ),
                );
            } else if spares < least {
                wrong(
                    Severity::Quality,
                    format!("{spares} spare(s) where the spare policy asks for {least}"),
                );
            }
        }
    }
}

/// Every tensor-parallel group of a gang sits inside one NVLink
/// domain: of each role set's run of ranks, every `tp` neighbouring
/// ranks. See [the rank layout](self#the-rank-layout).
#[derive(Clone, Copy, Debug, Default)]
pub struct TensorGroupsLocal;

impl Invariant<StateSubject<'_>> for TensorGroupsLocal {
    fn name(&self) -> &'static str {
        "tensor_groups_local"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        for (allocation, workload) in with_specs(subject) {
            if !is_gang(workload) {
                continue;
            }
            for (role, gpus) in runs(allocation) {
                let Some(set) = workload.role_sets().iter().find(|set| set.name() == role) else {
                    continue;
                };
                let tp = tensor_degree(set) as usize;
                for (group, members) in gpus.chunks(tp).enumerate() {
                    let domains = nvlink_domains(subject.topology, members);
                    if domains.len() > 1 {
                        let mut found = violation(
                            self.name(),
                            self.severity(),
                            allocation,
                            format!(
                                "allocation {}: tensor group {group} of role {role} (ranks of \
                                 GPUs {members:?}) is spread over NVLink domains {domains:?}",
                                allocation.id()
                            ),
                        );
                        for gpu in members {
                            found = found.about(format!("gpu/{gpu}"));
                        }
                        out.push(found);
                    }
                }
            }
        }
    }
}

/// An inference allocation is whole replicas, and each replica's
/// tensor groups sit inside one NVLink domain.
///
/// A replica is `gpus_per_replica` neighbouring ranks. Its shape
/// describes the replica alone; with no shape, or with a shape that is
/// tensor parallel all through (`tp = gpus_per_replica`, as every
/// generator of this crate and of the runtime makes them), the whole
/// replica sits inside one NVLink domain. A replica whose shape has a
/// smaller tensor degree may spread, group by group, as a gang may.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReplicasLocal;

impl Invariant<StateSubject<'_>> for ReplicasLocal {
    fn name(&self) -> &'static str {
        "replicas_local"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        for (allocation, workload) in with_specs(subject) {
            if is_gang(workload) {
                continue;
            }
            let Some(set) = workload.role_sets().first() else {
                continue;
            };
            let per_replica = set.gpus_per_replica().max(1) as usize;
            let gpus: Vec<GpuId> = allocation.ranks().iter().map(|rank| rank.gpu).collect();
            if !gpus.len().is_multiple_of(per_replica) {
                out.push(violation(
                    self.name(),
                    self.severity(),
                    allocation,
                    format!(
                        "allocation {} has {} rank(s), which is not a whole number of replicas \
                         of {per_replica}",
                        allocation.id(),
                        gpus.len()
                    ),
                ));
            }
            if let Some(stray) = allocation
                .ranks()
                .iter()
                .find(|rank| rank.role != set.name())
            {
                out.push(violation(
                    self.name(),
                    self.severity(),
                    allocation,
                    format!(
                        "allocation {}: rank {} is of role {}, and the service has only {}",
                        allocation.id(),
                        stray.rank,
                        stray.role,
                        set.name()
                    ),
                ));
            }
            let tp = tensor_degree(set) as usize;
            for (replica, members) in gpus.chunks(per_replica).enumerate() {
                for group in members.chunks(tp) {
                    let domains = nvlink_domains(subject.topology, group);
                    if domains.len() > 1 {
                        let mut found = violation(
                            self.name(),
                            self.severity(),
                            allocation,
                            format!(
                                "allocation {}: replica {replica} (GPUs {members:?}) is spread \
                                 over NVLink domains {domains:?}",
                                allocation.id()
                            ),
                        );
                        for gpu in group {
                            found = found.about(format!("gpu/{gpu}"));
                        }
                        out.push(found);
                        break;
                    }
                }
            }
        }
    }
}

/// A workload that asked for exclusive nodes shares no node, and one
/// that asked for exclusive NVLink domains no NVLink domain, with any
/// other live allocation.
///
/// It holds both ways round: the exclusive workload did not land
/// beside another, and nothing landed beside it afterwards.
#[derive(Clone, Copy, Debug, Default)]
pub struct IsolationRespected;

impl Invariant<StateSubject<'_>> for IsolationRespected {
    fn name(&self) -> &'static str {
        "isolation_respected"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let topology = subject.topology;
        // Which allocations hold a GPU on each node and in each NVLink
        // domain.
        let mut on_node: BTreeMap<NodeId, BTreeSet<&AllocationId>> = BTreeMap::new();
        let mut in_domain: BTreeMap<DomainId, BTreeSet<&AllocationId>> = BTreeMap::new();
        for allocation in subject.occupying() {
            for gpu in allocation.gpus() {
                if let Some(found) = topology.gpu(gpu) {
                    on_node
                        .entry(found.node)
                        .or_default()
                        .insert(allocation.id());
                    in_domain
                        .entry(found.nvlink_domain)
                        .or_default()
                        .insert(allocation.id());
                }
            }
        }
        for (allocation, workload) in with_specs(subject) {
            let isolation = workload.constraints().isolation();
            if isolation == IsolationLevel::Shared {
                continue;
            }
            let mut shared: BTreeMap<String, BTreeSet<&AllocationId>> = BTreeMap::new();
            for gpu in allocation.gpus() {
                let Some(found) = topology.gpu(gpu) else {
                    continue;
                };
                let (place, holders) = match isolation {
                    IsolationLevel::ExclusiveNode => {
                        (format!("node/{}", found.node), on_node.get(&found.node))
                    }
                    _ => (
                        format!("domain/{}", found.nvlink_domain),
                        in_domain.get(&found.nvlink_domain),
                    ),
                };
                let others: BTreeSet<&AllocationId> = holders
                    .into_iter()
                    .flatten()
                    .copied()
                    .filter(|other| *other != allocation.id())
                    .collect();
                if !others.is_empty() {
                    shared.entry(place).or_default().extend(others);
                }
            }
            for (place, others) in shared {
                let mut found = violation(
                    self.name(),
                    self.severity(),
                    allocation,
                    format!(
                        "workload {} asked for {isolation:?} and its allocation {} shares {place} \
                         with {} other allocation(s): {}",
                        workload.id(),
                        allocation.id(),
                        others.len(),
                        others
                            .iter()
                            .take(4)
                            .map(|other| other.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )
                .about(&place);
                for other in others {
                    found = found.about(format!("allocation/{other}"));
                }
                out.push(found);
            }
        }
    }
}

/// The domains `selectors` mean in `topology`.
fn resolve(topology: &Topology, selectors: &[DomainSelector]) -> BTreeSet<DomainId> {
    let mut domains = BTreeSet::new();
    for selector in selectors {
        match selector {
            DomainSelector::ById(id) => {
                domains.insert(*id);
            }
            DomainSelector::ByLabel { level, key, value } => {
                domains.extend(
                    topology
                        .domains()
                        .filter(|domain| {
                            domain.level() == *level && domain.labels().get(key) == Some(value)
                        })
                        .map(|domain| domain.id()),
                );
            }
        }
    }
    domains
}

/// Whether the GPU whose PCIe switch domain is `from` is inside one of
/// `domains`: whether one of them is that domain or above it.
fn inside(topology: &Topology, from: DomainId, domains: &BTreeSet<DomainId>) -> bool {
    let mut at = Some(from);
    // A tree of eight levels: the bound only guards against a loop.
    for _ in 0..64 {
        let Some(domain) = at else {
            return false;
        };
        if domains.contains(&domain) {
            return true;
        }
        at = topology.domain(domain).and_then(|found| found.parent());
    }
    false
}

/// A version as dot-separated numbers; `None` if it is not one.
fn version(text: &str) -> Option<Vec<u64>> {
    text.split('.').map(|part| part.parse().ok()).collect()
}

/// Whether version `have` is at least `need`: compared number by
/// number from the left, missing ones counting as zero.
fn at_least(have: &[u64], need: &[u64]) -> bool {
    for index in 0..have.len().max(need.len()) {
        let (h, n) = (
            have.get(index).copied().unwrap_or(0),
            need.get(index).copied().unwrap_or(0),
        );
        if h != n {
            return h > n;
        }
    }
    true
}

/// Every GPU and NIC of a live allocation is where its workload's
/// constraints allow:
///
/// * with required domains, every GPU is inside at least one of them;
/// * every GPU is outside every forbidden domain;
/// * with a plane, every rank sends through a NIC on that plane;
/// * with a firmware minimum, every GPU's node carries a `firmware`
///   label that is a version at least as new.
///
/// The GPU model is [`GpuModelMatches`](super::allocation::GpuModelMatches)'s,
/// and isolation [`IsolationRespected`]'s.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstraintsRespected;

impl Invariant<StateSubject<'_>> for ConstraintsRespected {
    fn name(&self) -> &'static str {
        "constraints_respected"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let topology = subject.topology;
        for (allocation, workload) in with_specs(subject) {
            let constraints = workload.constraints();
            let mut wrong = |what: String, gpu: GpuId| {
                out.push(
                    violation(
                        self.name(),
                        self.severity(),
                        allocation,
                        format!(
                            "allocation {} of workload {}: {what}",
                            allocation.id(),
                            workload.id()
                        ),
                    )
                    .about(format!("gpu/{gpu}")),
                );
            };
            let required = resolve(topology, constraints.require_domains());
            let forbidden = resolve(topology, constraints.forbid_domains());
            let need = constraints.min_firmware().map(|text| (text, version(text)));
            let domains = !constraints.require_domains().is_empty() || !forbidden.is_empty();
            if domains || need.is_some() {
                for gpu in allocation.gpus() {
                    let Some(found) = topology.gpu(gpu) else {
                        continue;
                    };
                    if !constraints.require_domains().is_empty()
                        && !inside(topology, found.pcie_switch, &required)
                    {
                        wrong(format!("GPU {gpu} is in none of the required domains"), gpu);
                    }
                    if inside(topology, found.pcie_switch, &forbidden) {
                        wrong(format!("GPU {gpu} is in a forbidden domain"), gpu);
                    }
                    if let Some((text, need)) = &need {
                        let label = topology
                            .node(found.node)
                            .and_then(|node| topology.domain(node.domain()))
                            .and_then(|domain| domain.labels().get(FIRMWARE_LABEL));
                        let new_enough = match (label.and_then(|label| version(label)), need) {
                            (Some(have), Some(need)) => at_least(&have, need),
                            _ => false,
                        };
                        if !new_enough {
                            wrong(
                                format!(
                                    "GPU {gpu} is on node {} with firmware {label:?}, and {text} \
                                     is asked for",
                                    found.node
                                ),
                                gpu,
                            );
                        }
                    }
                }
            }
            if let Some(plane) = constraints.plane() {
                for rank in allocation.ranks() {
                    let on = rank
                        .nic
                        .and_then(|nic| topology.nic(nic))
                        .map(|nic| nic.plane());
                    if on != Some(plane) {
                        wrong(
                            format!(
                                "rank {} sends through NIC {:?} on plane {on:?}, and plane {plane} \
                                 is asked for",
                                rank.rank, rank.nic
                            ),
                            rank.gpu,
                        );
                    }
                }
            }
        }
    }
}

/// No workload has two live allocations.
#[derive(Clone, Copy, Debug, Default)]
pub struct OneLiveAllocation;

impl Invariant<StateSubject<'_>> for OneLiveAllocation {
    fn name(&self) -> &'static str {
        "one_live_allocation"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let mut live: BTreeMap<&WorkloadId, Vec<&AllocationId>> = BTreeMap::new();
        for allocation in subject.occupying() {
            live.entry(allocation.workload())
                .or_default()
                .push(allocation.id());
        }
        for (workload, allocations) in live {
            if allocations.len() > 1 {
                let mut found = Violation::new(
                    self.name(),
                    self.severity(),
                    format!(
                        "workload {workload} has {} live allocations: {allocations:?}",
                        allocations.len()
                    ),
                )
                .about(format!("workload/{workload}"));
                for allocation in allocations {
                    found = found.about(format!("allocation/{allocation}"));
                }
                out.push(found);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_number_by_number() {
        let v = |text: &str| version(text).unwrap();
        assert!(at_least(&v("1.10"), &v("1.9")));
        assert!(at_least(&v("1.2"), &v("1.2.0")));
        assert!(at_least(&v("1.2.0"), &v("1.2")));
        assert!(!at_least(&v("1.2"), &v("1.2.1")));
        assert!(at_least(&v("2"), &v("1.99.99")));
        assert!(!at_least(&v("0.9"), &v("1")));
        assert_eq!(version("1.x"), None);
        assert_eq!(version(""), None);
        assert_eq!(version("7"), Some(vec![7]));
    }
}
