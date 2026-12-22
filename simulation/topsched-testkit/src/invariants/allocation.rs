//! Invariants of allocations: who holds which GPU, and whether an
//! allocation is one at all.
//!
//! | Invariant | Holds if |
//! | --- | --- |
//! | [`NoDoubleOccupancy`] | Every GPU is in at most one occupying allocation, as a rank or as a spare. |
//! | [`OccupancyMatchesAllocations`] | The snapshot says of every GPU what the allocations say: free, a rank of this one, a spare of that one. |
//! | [`AllocationWellFormed`] | Ranks run from 0 without gaps; every GPU exists; spares are no ranks; partitions claim rank GPUs, each under the NVLink domain it is in. |
//! | [`GpuModelMatches`] | Every GPU an allocation holds is one its workload's selector accepts. |
//!
//! All four are [`Severity::Safety`].

use std::collections::BTreeSet;

use topsched_core::index::capacity::Occupancy;
use topsched_model::allocation::Allocation;
use topsched_model::ids::{AllocationId, GpuId};

use super::{Invariant, Severity, StateSubject, Violation};

/// What an allocation holds a GPU as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held<'a> {
    Rank(&'a AllocationId),
    Spare(&'a AllocationId),
}

impl<'a> Held<'a> {
    fn by(self) -> &'a AllocationId {
        match self {
            Self::Rank(id) | Self::Spare(id) => id,
        }
    }
}

/// Every GPU an allocation holds, with what it holds it as: its ranks
/// in rank order, then its spares.
fn holdings(allocation: &Allocation) -> impl Iterator<Item = (GpuId, Held<'_>)> + '_ {
    let id = allocation.id();
    let ranks = allocation
        .ranks()
        .iter()
        .map(move |rank| (rank.gpu, Held::Rank(id)));
    let spares = allocation
        .spares()
        .iter()
        .map(move |gpu| (*gpu, Held::Spare(id)));
    ranks.chain(spares)
}

/// Per GPU of the topology, what the occupying allocations hold it
/// as: the first that does, in ID order.
fn holders<'a>(subject: &StateSubject<'a>) -> Vec<Option<Held<'a>>> {
    let mut holders = vec![None; subject.topology.gpu_count()];
    for allocation in subject.occupying() {
        for (gpu, held) in holdings(allocation) {
            if let Some(slot) = holders.get_mut(gpu.get() as usize) {
                slot.get_or_insert(held);
            }
        }
    }
    holders
}

/// Every GPU is in at most one occupying allocation, counting ranks
/// and spares.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoDoubleOccupancy;

impl Invariant<StateSubject<'_>> for NoDoubleOccupancy {
    fn name(&self) -> &'static str {
        "no_double_occupancy"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let mut first: Vec<Option<&AllocationId>> = vec![None; subject.topology.gpu_count()];
        for allocation in subject.occupying() {
            for (gpu, held) in holdings(allocation) {
                // A GPU the cluster does not have is another
                // invariant's to report.
                let Some(slot) = first.get_mut(gpu.get() as usize) else {
                    continue;
                };
                match slot {
                    None => *slot = Some(held.by()),
                    Some(other) => out.push(
                        Violation::new(
                            self.name(),
                            self.severity(),
                            format!(
                                "GPU {gpu} is held by allocation {other} and by allocation {}",
                                held.by()
                            ),
                        )
                        .about(format!("gpu/{gpu}"))
                        .about(format!("allocation/{other}"))
                        .about(format!("allocation/{}", held.by())),
                    ),
                }
            }
        }
    }
}

/// The snapshot's occupancy of every GPU is what the allocations say.
///
/// This holds the snapshot's index against a recount: the index is
/// asked what it says, and the allocations decide what is right.
#[derive(Clone, Copy, Debug, Default)]
pub struct OccupancyMatchesAllocations;

impl Invariant<StateSubject<'_>> for OccupancyMatchesAllocations {
    fn name(&self) -> &'static str {
        "occupancy_matches_allocations"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let expected = holders(subject);
        for gpu in subject.topology.gpus() {
            let said = subject.snapshot.occupancy(gpu.id);
            let expected = expected[gpu.id.get() as usize];
            let agrees = match (said, expected) {
                (Occupancy::Free, None) => true,
                (Occupancy::Rank(said), Some(Held::Rank(expected)))
                | (Occupancy::Spare(said), Some(Held::Spare(expected))) => said == expected,
                _ => false,
            };
            if agrees {
                continue;
            }
            let describe = |held: Option<Held<'_>>| match held {
                None => "free".to_owned(),
                Some(Held::Rank(id)) => format!("a rank of allocation {id}"),
                Some(Held::Spare(id)) => format!("a spare of allocation {id}"),
            };
            let said_as = match said {
                Occupancy::Free => "free".to_owned(),
                Occupancy::Rank(id) => format!("a rank of allocation {id}"),
                Occupancy::Spare(id) => format!("a spare of allocation {id}"),
            };
            let mut violation = Violation::new(
                self.name(),
                self.severity(),
                format!(
                    "GPU {} is {said_as} by the snapshot's index and {} by the allocations",
                    gpu.id,
                    describe(expected)
                ),
            )
            .about(format!("gpu/{}", gpu.id));
            if let Some(id) = said.holder() {
                violation = violation.about(format!("allocation/{id}"));
            }
            if let Some(held) = expected {
                violation = violation.about(format!("allocation/{}", held.by()));
            }
            out.push(violation);
        }
    }
}

/// Every allocation is one: its ranks run from 0 without gaps, its
/// GPUs exist, its spares are no ranks, and its partitions claim rank
/// GPUs, each under the NVLink domain those GPUs are in.
///
/// Allocations in every state are checked: one that has ended was
/// well-formed while it held hardware.
#[derive(Clone, Copy, Debug, Default)]
pub struct AllocationWellFormed;

impl Invariant<StateSubject<'_>> for AllocationWellFormed {
    fn name(&self) -> &'static str {
        "allocation_well_formed"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let topology = subject.topology;
        for (key, allocation) in subject.allocations() {
            let id = allocation.id();
            let mut wrong = |what: String, gpu: Option<GpuId>| {
                let mut violation = Violation::new(
                    self.name(),
                    self.severity(),
                    format!("allocation {id}: {what}"),
                )
                .about(format!("allocation/{id}"));
                if let Some(gpu) = gpu {
                    violation = violation.about(format!("gpu/{gpu}"));
                }
                out.push(violation);
            };
            if key != id {
                wrong(format!("is kept under the ID {key}"), None);
            }
            if allocation.ranks().is_empty() {
                wrong("has no ranks".to_owned(), None);
            }
            // Ranks 0..n, in order, with no gaps.
            for (expected, rank) in (0_u32..).zip(allocation.ranks()) {
                if rank.rank != expected {
                    wrong(
                        format!("rank {} is where rank {expected} should be", rank.rank),
                        Some(rank.gpu),
                    );
                    break;
                }
            }
            let rank_gpus: BTreeSet<GpuId> =
                allocation.ranks().iter().map(|rank| rank.gpu).collect();
            if rank_gpus.len() != allocation.ranks().len() {
                wrong("two ranks are on one GPU".to_owned(), None);
            }
            // Every GPU exists, and a rank's NIC is beside its GPU.
            for rank in allocation.ranks() {
                if topology.gpu(rank.gpu).is_none() {
                    wrong(
                        format!(
                            "rank {} is on GPU {}, which the cluster does not have",
                            rank.rank, rank.gpu
                        ),
                        Some(rank.gpu),
                    );
                    continue;
                }
                if let Some(nic) = rank.nic {
                    if topology.nic(nic).is_none() {
                        wrong(
                            format!(
                                "rank {} sends through NIC {nic}, which the cluster does not have",
                                rank.rank
                            ),
                            Some(rank.gpu),
                        );
                    }
                }
            }
            let mut spares = BTreeSet::new();
            for spare in allocation.spares() {
                if topology.gpu(*spare).is_none() {
                    wrong(
                        format!("spare GPU {spare} is one the cluster does not have"),
                        Some(*spare),
                    );
                }
                if rank_gpus.contains(spare) {
                    wrong(format!("GPU {spare} is a spare and a rank"), Some(*spare));
                }
                if !spares.insert(*spare) {
                    wrong(format!("GPU {spare} is a spare twice"), Some(*spare));
                }
            }
            // Partitions: rank GPUs, under their own NVLink domain,
            // each claimed once.
            let mut claimed = BTreeSet::new();
            for partition in allocation.partitions() {
                let domain = partition.nvlink_domain();
                for gpu in partition.gpus() {
                    if !rank_gpus.contains(gpu) {
                        wrong(
                            format!("the partition in domain {domain} claims GPU {gpu}, which no rank is on"),
                            Some(*gpu),
                        );
                    }
                    if !claimed.insert(*gpu) {
                        wrong(format!("GPU {gpu} is in two partitions"), Some(*gpu));
                    }
                    match topology.gpu(*gpu) {
                        Some(found) if found.nvlink_domain != domain => wrong(
                            format!(
                                "the partition in domain {domain} claims GPU {gpu}, which is in \
                                 NVLink domain {}",
                                found.nvlink_domain
                            ),
                            Some(*gpu),
                        ),
                        _ => {}
                    }
                }
            }
        }
    }
}

/// Every GPU an occupying allocation holds, rank or spare, is one its
/// workload's GPU selector accepts.
///
/// An allocation whose workload has no spec in the subject is passed
/// over.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuModelMatches;

impl Invariant<StateSubject<'_>> for GpuModelMatches {
    fn name(&self) -> &'static str {
        "gpu_model_matches"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        for allocation in subject.occupying() {
            let Some(workload) = subject.workloads.get(allocation.workload()) else {
                continue;
            };
            let selector = workload.constraints().gpu();
            for (gpu, _) in holdings(allocation) {
                let Some(found) = subject.topology.gpu(gpu) else {
                    continue;
                };
                if !selector.matches(&found.spec) {
                    out.push(
                        Violation::new(
                            self.name(),
                            self.severity(),
                            format!(
                                "allocation {} holds GPU {gpu}, a {} with {} MiB, which workload \
                                 {} did not ask for: {selector:?}",
                                allocation.id(),
                                found.spec.model(),
                                found.spec.memory_mib(),
                                workload.id()
                            ),
                        )
                        .about(format!("allocation/{}", allocation.id()))
                        .about(format!("gpu/{gpu}"))
                        .about(format!("workload/{}", workload.id())),
                    );
                }
            }
        }
    }
}
