//! Allocations: the concrete hardware a workload was given.
//!
//! An [`Allocation`] maps every rank of a workload to a GPU, and lists the
//! NVLink partitions, network isolation, link bandwidth and hot spares that
//! go with it. It moves through the states of [`AllocationState`], which
//! allow a commit to be rolled back at any point before the workload runs.

use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::ids::{AllocationId, Attempt, DomainId, Epoch, GpuId, LinkId, NicId, WorkloadId};
use crate::topology::sorted_unique;

/// Where an allocation is in its life.
///
/// ```text
/// Committed ──► FabricReady ──► Bound ──► Running ──► Releasing ──► Released
///     │              │            │
///     └──────────────┴────────────┴──► RolledBack
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AllocationState {
    /// The decision is recorded; nothing is programmed yet.
    Committed,
    /// Partitions, isolation and bandwidth are programmed in the fabric.
    FabricReady,
    /// The workload's processes are bound to their GPUs.
    Bound,
    /// The workload is running.
    Running,
    /// The workload has stopped and its resources are being torn down.
    Releasing,
    /// Everything is torn down. Final.
    Released,
    /// The allocation was abandoned before the workload ran. Final.
    RolledBack,
}

impl AllocationState {
    /// Every state, in declaration order.
    pub const ALL: [Self; 7] = [
        Self::Committed,
        Self::FabricReady,
        Self::Bound,
        Self::Running,
        Self::Releasing,
        Self::Released,
        Self::RolledBack,
    ];

    /// Whether an allocation in this state may move to `next`.
    ///
    /// A state may not move to itself.
    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Committed, Self::FabricReady | Self::RolledBack)
                | (Self::FabricReady, Self::Bound | Self::RolledBack)
                | (Self::Bound, Self::Running | Self::RolledBack)
                | (Self::Running, Self::Releasing)
                | (Self::Releasing, Self::Released)
        )
    }

    /// Moves to `next`, returning it.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidTransition`] if the move is not legal.
    pub fn transition(self, next: Self) -> Result<Self> {
        if self.can_transition_to(next) {
            Ok(next)
        } else {
            Err(ModelError::InvalidTransition {
                from: self.to_string(),
                to: next.to_string(),
            })
        }
    }

    /// Whether no further move is possible: [`AllocationState::Released`]
    /// or [`AllocationState::RolledBack`].
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Released | Self::RolledBack)
    }

    /// The state's name as serialized, for example `fabric-ready`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Committed => "committed",
            Self::FabricReady => "fabric-ready",
            Self::Bound => "bound",
            Self::Running => "running",
            Self::Releasing => "releasing",
            Self::Released => "released",
            Self::RolledBack => "rolled-back",
        }
    }
}

impl fmt::Display for AllocationState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Where one rank of a workload runs.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RankAssignment {
    /// The rank's index within the workload, starting at zero.
    pub rank: u32,
    /// The name of the role set the rank belongs to.
    pub role: String,
    /// The GPU the rank runs on.
    pub gpu: GpuId,
    /// The NIC the rank sends through, if it uses the network.
    #[serde(default)]
    pub nic: Option<NicId>,
}

/// GPUs to be joined into one NVLink partition.
///
/// Sorts by domain, then by GPU list.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "PartitionClaimRepr")]
pub struct PartitionClaim {
    nvlink_domain: DomainId,
    gpus: Vec<GpuId>,
}

impl PartitionClaim {
    /// Creates a claim. `gpus` may be in any order; it is stored sorted.
    ///
    /// # Errors
    ///
    /// * [`ModelError::InvalidQuantity`] if `gpus` is empty.
    /// * [`ModelError::DuplicateEntry`] if `gpus` repeats a GPU.
    pub fn new(nvlink_domain: DomainId, gpus: Vec<GpuId>) -> Result<Self> {
        if gpus.is_empty() {
            return Err(ModelError::InvalidQuantity {
                field: "gpus",
                value: 0,
                reason: "a partition claim needs at least one GPU",
            });
        }
        Ok(Self {
            nvlink_domain,
            gpus: sorted_unique("GpuId", gpus)?,
        })
    }

    /// The NVLink domain the partition is carved from.
    #[must_use]
    pub fn nvlink_domain(&self) -> DomainId {
        self.nvlink_domain
    }

    /// The partition's GPUs: sorted, unique and never empty.
    #[must_use]
    pub fn gpus(&self) -> &[GpuId] {
        &self.gpus
    }
}

/// Wire form of [`PartitionClaim`].
#[derive(Deserialize)]
struct PartitionClaimRepr {
    nvlink_domain: DomainId,
    gpus: Vec<GpuId>,
}

impl TryFrom<PartitionClaimRepr> for PartitionClaim {
    type Error = ModelError;

    fn try_from(r: PartitionClaimRepr) -> Result<Self> {
        Self::new(r.nvlink_domain, r.gpus)
    }
}

/// The network isolation an allocation holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IsolationClaim {
    /// An InfiniBand partition.
    IbPartition {
        /// The partition key.
        pkey: u16,
    },
    /// An overlay network for one tenant.
    TenantNetwork {
        /// The virtual network identifier.
        vni: u32,
    },
}

/// Bandwidth held on one link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "BandwidthReservationRepr")]
pub struct BandwidthReservation {
    link: LinkId,
    mbps: u64,
}

impl BandwidthReservation {
    /// Creates a reservation.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidQuantity`] if `mbps` is zero.
    pub fn new(link: LinkId, mbps: u64) -> Result<Self> {
        if mbps == 0 {
            return Err(ModelError::InvalidQuantity {
                field: "mbps",
                value: 0,
                reason: "a bandwidth reservation must reserve something",
            });
        }
        Ok(Self { link, mbps })
    }

    /// The link the bandwidth is held on.
    #[must_use]
    pub fn link(&self) -> LinkId {
        self.link
    }

    /// Bandwidth held, in megabits per second. Never zero.
    #[must_use]
    pub fn mbps(&self) -> u64 {
        self.mbps
    }
}

/// Wire form of [`BandwidthReservation`].
#[derive(Deserialize)]
struct BandwidthReservationRepr {
    link: LinkId,
    mbps: u64,
}

impl TryFrom<BandwidthReservationRepr> for BandwidthReservation {
    type Error = ModelError;

    fn try_from(r: BandwidthReservationRepr) -> Result<Self> {
        Self::new(r.link, r.mbps)
    }
}

/// The hardware given to one workload by one scheduling attempt.
///
/// Stored in a canonical order whatever order it was built in: ranks by
/// rank, partitions by domain then GPUs, bandwidth by link, spares by ID.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "AllocationRepr")]
pub struct Allocation {
    id: AllocationId,
    workload: WorkloadId,
    attempt: Attempt,
    epoch: Epoch,
    ranks: Vec<RankAssignment>,
    partitions: Vec<PartitionClaim>,
    isolation: Option<IsolationClaim>,
    bandwidth: Vec<BandwidthReservation>,
    spares: Vec<GpuId>,
    state: AllocationState,
}

impl Allocation {
    /// Creates an allocation, checking that it is internally consistent.
    ///
    /// # Errors
    ///
    /// * [`ModelError::Inconsistent`] if there are no ranks, if the ranks
    ///   are not exactly `0..n` (a gap), or if a partition names a GPU that
    ///   no rank runs on.
    /// * [`ModelError::DuplicateEntry`] if a rank number repeats, if a GPU
    ///   appears twice among the ranks and spares taken together, if a GPU
    ///   is in two partitions, or if a link has two bandwidth reservations.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: AllocationId,
        workload: WorkloadId,
        attempt: Attempt,
        epoch: Epoch,
        mut ranks: Vec<RankAssignment>,
        mut partitions: Vec<PartitionClaim>,
        isolation: Option<IsolationClaim>,
        mut bandwidth: Vec<BandwidthReservation>,
        spares: Vec<GpuId>,
        state: AllocationState,
    ) -> Result<Self> {
        if ranks.is_empty() {
            return Err(ModelError::Inconsistent {
                reason: format!("allocation {id} has no ranks"),
            });
        }
        ranks.sort_by_key(|assignment| assignment.rank);
        let mut previous = None;
        for (expected, assignment) in (0u32..).zip(&ranks) {
            if previous == Some(assignment.rank) {
                return Err(ModelError::DuplicateEntry {
                    kind: "rank",
                    value: assignment.rank.to_string(),
                });
            }
            if assignment.rank != expected {
                return Err(ModelError::Inconsistent {
                    reason: format!("allocation {id} has a rank gap: rank {expected} is missing"),
                });
            }
            previous = Some(assignment.rank);
        }

        // One sorted pass over ranks and spares together catches a GPU used
        // by two ranks, listed as a spare twice, or used as both.
        let spares = sorted_unique("GpuId", spares)?;
        let rank_gpus = sorted_unique("GpuId", ranks.iter().map(|a| a.gpu).collect())?;
        sorted_unique("GpuId", rank_gpus.iter().chain(&spares).copied().collect())?;

        sorted_unique(
            "GpuId",
            partitions.iter().flat_map(|p| p.gpus()).copied().collect(),
        )?;
        for partition in &partitions {
            if let Some(stray) = partition
                .gpus()
                .iter()
                .find(|gpu| rank_gpus.binary_search(gpu).is_err())
            {
                return Err(ModelError::Inconsistent {
                    reason: format!(
                        "allocation {id}: partition in domain {} claims GPU {stray}, \
                         which no rank runs on",
                        partition.nvlink_domain()
                    ),
                });
            }
        }
        partitions.sort_unstable();

        bandwidth.sort_unstable_by_key(BandwidthReservation::link);
        if let Some(pair) = bandwidth.windows(2).find(|w| w[0].link == w[1].link) {
            return Err(ModelError::DuplicateEntry {
                kind: "LinkId",
                value: pair[0].link.to_string(),
            });
        }

        Ok(Self {
            id,
            workload,
            attempt,
            epoch,
            ranks,
            partitions,
            isolation,
            bandwidth,
            spares,
            state,
        })
    }

    /// The allocation's ID.
    #[must_use]
    pub fn id(&self) -> &AllocationId {
        &self.id
    }

    /// The workload the hardware was given to.
    #[must_use]
    pub fn workload(&self) -> &WorkloadId {
        &self.workload
    }

    /// The scheduling attempt that produced the allocation.
    #[must_use]
    pub fn attempt(&self) -> Attempt {
        self.attempt
    }

    /// The scheduler epoch in which the allocation was made.
    #[must_use]
    pub fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// The rank assignments, in rank order: rank `i` is at index `i`.
    #[must_use]
    pub fn ranks(&self) -> &[RankAssignment] {
        &self.ranks
    }

    /// The NVLink partitions to program, sorted by domain.
    #[must_use]
    pub fn partitions(&self) -> &[PartitionClaim] {
        &self.partitions
    }

    /// The network isolation held, if any.
    #[must_use]
    pub fn isolation(&self) -> Option<IsolationClaim> {
        self.isolation
    }

    /// The bandwidth held, sorted by link, one entry per link.
    #[must_use]
    pub fn bandwidth(&self) -> &[BandwidthReservation] {
        &self.bandwidth
    }

    /// The hot spares held, sorted. Disjoint from the rank GPUs.
    #[must_use]
    pub fn spares(&self) -> &[GpuId] {
        &self.spares
    }

    /// The allocation's current state.
    #[must_use]
    pub fn state(&self) -> AllocationState {
        self.state
    }

    /// Every GPU the allocation holds, rank GPUs and spares alike, sorted.
    #[must_use]
    pub fn gpus(&self) -> Vec<GpuId> {
        let mut gpus: Vec<GpuId> = self.rank_gpus();
        gpus.extend_from_slice(&self.spares);
        gpus.sort_unstable();
        gpus
    }

    /// The GPU of each rank, in rank order: rank `i`'s GPU is at index `i`.
    #[must_use]
    pub fn rank_gpus(&self) -> Vec<GpuId> {
        self.ranks.iter().map(|assignment| assignment.gpu).collect()
    }

    /// Moves the allocation to `next`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidTransition`] if the move is not legal;
    /// the allocation is then unchanged.
    pub fn transition_to(&mut self, next: AllocationState) -> Result<()> {
        self.state = self.state.transition(next)?;
        Ok(())
    }
}

/// Wire form of [`Allocation`].
#[derive(Deserialize)]
struct AllocationRepr {
    id: AllocationId,
    workload: WorkloadId,
    attempt: Attempt,
    epoch: Epoch,
    ranks: Vec<RankAssignment>,
    #[serde(default)]
    partitions: Vec<PartitionClaim>,
    #[serde(default)]
    isolation: Option<IsolationClaim>,
    #[serde(default)]
    bandwidth: Vec<BandwidthReservation>,
    #[serde(default)]
    spares: Vec<GpuId>,
    state: AllocationState,
}

impl TryFrom<AllocationRepr> for Allocation {
    type Error = ModelError;

    fn try_from(r: AllocationRepr) -> Result<Self> {
        Self::new(
            r.id,
            r.workload,
            r.attempt,
            r.epoch,
            r.ranks,
            r.partitions,
            r.isolation,
            r.bandwidth,
            r.spares,
            r.state,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use AllocationState::*;

    fn rank(rank: u32, gpu: u32) -> RankAssignment {
        RankAssignment {
            rank,
            role: "worker".into(),
            gpu: GpuId::new(gpu),
            nic: None,
        }
    }

    fn gpus(ids: &[u32]) -> Vec<GpuId> {
        ids.iter().copied().map(GpuId::new).collect()
    }

    fn alloc(
        ranks: Vec<RankAssignment>,
        partitions: Vec<PartitionClaim>,
        spares: &[u32],
    ) -> Result<Allocation> {
        Allocation::new(
            "a".parse().unwrap(),
            "w".parse().unwrap(),
            Attempt::ZERO,
            Epoch::ZERO,
            ranks,
            partitions,
            None,
            vec![],
            gpus(spares),
            Committed,
        )
    }

    #[test]
    fn transition_matrix_is_exactly_the_legal_moves() {
        let legal = [
            (Committed, FabricReady),
            (Committed, RolledBack),
            (FabricReady, Bound),
            (FabricReady, RolledBack),
            (Bound, Running),
            (Bound, RolledBack),
            (Running, Releasing),
            (Releasing, Released),
        ];
        for from in AllocationState::ALL {
            for to in AllocationState::ALL {
                let expected = legal.contains(&(from, to));
                assert_eq!(from.can_transition_to(to), expected, "{from} -> {to}");
                match from.transition(to) {
                    Ok(next) => {
                        assert!(expected, "{from} -> {to}");
                        assert_eq!(next, to);
                    }
                    Err(err) => {
                        assert!(!expected, "{from} -> {to}");
                        assert_eq!(
                            err,
                            ModelError::InvalidTransition {
                                from: from.to_string(),
                                to: to.to_string()
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn terminal_states_are_exactly_those_with_no_way_out() {
        for state in AllocationState::ALL {
            let has_exit = AllocationState::ALL
                .into_iter()
                .any(|next| state.can_transition_to(next));
            assert_eq!(state.is_terminal(), !has_exit, "{state}");
        }
        assert!(Released.is_terminal() && RolledBack.is_terminal());
    }

    #[test]
    fn ranks_are_stored_in_rank_order() {
        let a = alloc(vec![rank(2, 30), rank(0, 10), rank(1, 20)], vec![], &[5]).unwrap();
        assert_eq!(a.rank_gpus(), gpus(&[10, 20, 30]));
        assert_eq!(a.gpus(), gpus(&[5, 10, 20, 30]));
        assert_eq!(a.ranks()[1].rank, 1);
    }

    #[test]
    fn rejects_empty_gapped_and_duplicate_ranks() {
        assert!(matches!(
            alloc(vec![], vec![], &[]).unwrap_err(),
            ModelError::Inconsistent { .. }
        ));
        // Missing rank 0.
        assert!(matches!(
            alloc(vec![rank(1, 1)], vec![], &[]).unwrap_err(),
            ModelError::Inconsistent { .. }
        ));
        // Missing rank 1.
        let err = alloc(vec![rank(0, 1), rank(2, 2)], vec![], &[]).unwrap_err();
        assert!(
            matches!(&err, ModelError::Inconsistent { reason } if reason.contains("rank 1 is missing"))
        );
        assert_eq!(
            alloc(vec![rank(0, 1), rank(1, 2), rank(1, 3)], vec![], &[]).unwrap_err(),
            ModelError::DuplicateEntry {
                kind: "rank",
                value: "1".into()
            }
        );
        assert_eq!(
            alloc(vec![rank(0, 1), rank(0, 2)], vec![], &[]).unwrap_err(),
            ModelError::DuplicateEntry {
                kind: "rank",
                value: "0".into()
            }
        );
    }

    #[test]
    fn rejects_a_gpu_used_twice() {
        let dup = |value: &str| ModelError::DuplicateEntry {
            kind: "GpuId",
            value: value.into(),
        };
        // Two ranks on one GPU.
        assert_eq!(
            alloc(vec![rank(0, 7), rank(1, 7)], vec![], &[]).unwrap_err(),
            dup("7")
        );
        // The same spare twice.
        assert_eq!(
            alloc(vec![rank(0, 1)], vec![], &[9, 9]).unwrap_err(),
            dup("9")
        );
        // A spare that is also a rank GPU.
        assert_eq!(
            alloc(vec![rank(0, 1), rank(1, 2)], vec![], &[3, 2]).unwrap_err(),
            dup("2")
        );
    }

    #[test]
    fn partitions_may_only_claim_rank_gpus() {
        let part =
            |domain, ids: &[u32]| PartitionClaim::new(DomainId::new(domain), gpus(ids)).unwrap();
        let ranks = || vec![rank(0, 1), rank(1, 2), rank(2, 3), rank(3, 4)];

        let a = alloc(ranks(), vec![part(9, &[4, 3]), part(8, &[2, 1])], &[5]).unwrap();
        assert_eq!(a.partitions(), [part(8, &[1, 2]), part(9, &[3, 4])]);

        // GPU 6 belongs to nothing; GPU 5 is only a spare.
        for stray in [6, 5] {
            let err = alloc(ranks(), vec![part(8, &[1, stray])], &[5]).unwrap_err();
            assert!(
                matches!(err, ModelError::Inconsistent { .. }),
                "GPU {stray}: {err}"
            );
        }
        // One GPU in two partitions.
        assert_eq!(
            alloc(ranks(), vec![part(8, &[1, 2]), part(9, &[2, 3])], &[]).unwrap_err(),
            ModelError::DuplicateEntry {
                kind: "GpuId",
                value: "2".into()
            }
        );
    }

    #[test]
    fn partition_claim_rules() {
        assert!(matches!(
            PartitionClaim::new(DomainId::new(0), vec![]).unwrap_err(),
            ModelError::InvalidQuantity { field: "gpus", .. }
        ));
        assert_eq!(
            PartitionClaim::new(DomainId::new(0), gpus(&[1, 1])).unwrap_err(),
            ModelError::DuplicateEntry {
                kind: "GpuId",
                value: "1".into()
            }
        );
        assert_eq!(
            PartitionClaim::new(DomainId::new(0), gpus(&[3, 1]))
                .unwrap()
                .gpus(),
            gpus(&[1, 3])
        );
    }

    #[test]
    fn bandwidth_is_positive_sorted_and_one_per_link() {
        assert!(matches!(
            BandwidthReservation::new(LinkId::new(0), 0).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "mbps",
                value: 0,
                ..
            }
        ));
        let bw = |link, mbps| BandwidthReservation::new(LinkId::new(link), mbps).unwrap();
        let build = |bandwidth| {
            Allocation::new(
                "a".parse().unwrap(),
                "w".parse().unwrap(),
                Attempt::ZERO,
                Epoch::ZERO,
                vec![rank(0, 0)],
                vec![],
                Some(IsolationClaim::IbPartition { pkey: 0x8001 }),
                bandwidth,
                vec![],
                Committed,
            )
        };
        let a = build(vec![bw(5, 100), bw(2, 200)]).unwrap();
        assert_eq!(a.bandwidth(), [bw(2, 200), bw(5, 100)]);
        assert_eq!(
            build(vec![bw(5, 100), bw(5, 200)]).unwrap_err(),
            ModelError::DuplicateEntry {
                kind: "LinkId",
                value: "5".into()
            }
        );
    }

    #[test]
    fn transition_to_leaves_the_state_alone_on_failure() {
        let mut a = alloc(vec![rank(0, 0)], vec![], &[]).unwrap();
        assert!(a.transition_to(Running).is_err());
        assert_eq!(a.state(), Committed);
        a.transition_to(FabricReady).unwrap();
        assert_eq!(a.state(), FabricReady);
    }
}
