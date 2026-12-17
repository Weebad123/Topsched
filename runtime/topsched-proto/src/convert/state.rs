//! `state.proto`: allocations and reservations, scores and decisions,
//! and the signals the scheduler takes in and the notices it sends.

use topsched_admission::queue::CheckState;
use topsched_cycle::{CycleError, DecisionKind, DecisionRecord, Notice, Signal};
use topsched_model::allocation::{
    Allocation, AllocationState, BandwidthReservation, IsolationClaim, PartitionClaim,
    RankAssignment,
};
use topsched_model::ids::{
    Attempt, DomainId, Epoch, GpuId, LinkId, NicId, Revision, Timestamp, WorkloadId,
};
use topsched_model::reasons::Reason;
use topsched_model::reservation::{BackfillWindow, DomainClaim, Reservation, ReservationState};
use topsched_placement::{ScoreBreakdown, ScoreTerm};

use super::{core_enum, list, model_error, name_id, narrow, req, sorted_unique, unit_enum, By};
use crate::error::{ConvertError, ConvertResult, ConvertResultExt};
use crate::v1;

/// The largest InfiniBand partition key: 16 bits.
const MAX_PKEY: u32 = u16::MAX as u32;

fn gpu_ids(gpus: &[GpuId]) -> Vec<u32> {
    gpus.iter().map(|gpu| gpu.get()).collect()
}

// ---------------------------------------------------------------------
// Allocations
// ---------------------------------------------------------------------

unit_enum!(AllocationState {
    Committed => Committed,
    FabricReady => FabricReady,
    Bound => Bound,
    Running => Running,
    Releasing => Releasing,
    Released => Released,
    RolledBack => RolledBack,
});

impl From<&RankAssignment> for v1::RankAssignment {
    fn from(assignment: &RankAssignment) -> Self {
        Self {
            rank: assignment.rank,
            role: assignment.role.clone(),
            gpu_id: assignment.gpu.get(),
            nic_id: assignment.nic.map(NicId::get),
        }
    }
}

impl TryFrom<v1::RankAssignment> for RankAssignment {
    type Error = ConvertError;

    /// Never fails: every field is the core's own. Whether the ranks of
    /// an allocation fit together is the allocation's to say.
    fn try_from(assignment: v1::RankAssignment) -> ConvertResult<Self> {
        Ok(Self {
            rank: assignment.rank,
            role: assignment.role,
            gpu: GpuId::new(assignment.gpu_id),
            nic: assignment.nic_id.map(NicId::new),
        })
    }
}

impl From<&PartitionClaim> for v1::PartitionClaim {
    fn from(claim: &PartitionClaim) -> Self {
        Self {
            nvlink_domain_id: claim.nvlink_domain().get(),
            gpu_ids: gpu_ids(claim.gpus()),
        }
    }
}

impl TryFrom<v1::PartitionClaim> for PartitionClaim {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `gpu_ids[i]` for GPUs out of order or one twice, and at
    /// `gpu_ids` for none.
    fn try_from(claim: v1::PartitionClaim) -> ConvertResult<Self> {
        sorted_unique(&claim.gpu_ids, |id| *id, "gpu_ids")?;
        Self::new(
            DomainId::new(claim.nvlink_domain_id),
            claim.gpu_ids.into_iter().map(GpuId::new).collect(),
        )
        .map_err(|source| model_error(source, "", &[("gpus", "gpu_ids"), ("GpuId", "gpu_ids")]))
    }
}

impl From<IsolationClaim> for v1::IsolationClaim {
    fn from(claim: IsolationClaim) -> Self {
        use v1::isolation_claim::Kind;
        Self {
            kind: Some(match claim {
                IsolationClaim::IbPartition { pkey } => Kind::IbPkey(u32::from(pkey)),
                IsolationClaim::TenantNetwork { vni } => Kind::TenantVni(vni),
            }),
        }
    }
}

impl From<&IsolationClaim> for v1::IsolationClaim {
    fn from(claim: &IsolationClaim) -> Self {
        Self::from(*claim)
    }
}

impl TryFrom<v1::IsolationClaim> for IsolationClaim {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if nothing is set, and
    /// [`ConvertError::OutOfRange`] at `ib_pkey` for a key of more than
    /// 16 bits.
    fn try_from(claim: v1::IsolationClaim) -> ConvertResult<Self> {
        use v1::isolation_claim::Kind;
        Ok(match req(claim.kind, "kind")? {
            Kind::IbPkey(pkey) => Self::IbPartition {
                pkey: narrow(pkey, MAX_PKEY, "ib_pkey")?,
            },
            Kind::TenantVni(vni) => Self::TenantNetwork { vni },
        })
    }
}

impl From<&BandwidthReservation> for v1::BandwidthReservation {
    fn from(reservation: &BandwidthReservation) -> Self {
        Self {
            link_id: reservation.link().get(),
            mbps: reservation.mbps(),
        }
    }
}

impl TryFrom<v1::BandwidthReservation> for BandwidthReservation {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `mbps` for a reservation of nothing.
    fn try_from(reservation: v1::BandwidthReservation) -> ConvertResult<Self> {
        Self::new(LinkId::new(reservation.link_id), reservation.mbps)
            .map_err(|source| model_error(source, "", &[("mbps", "mbps")]))
    }
}

impl From<&Allocation> for v1::Allocation {
    fn from(allocation: &Allocation) -> Self {
        Self {
            id: allocation.id().as_str().to_owned(),
            workload_id: allocation.workload().as_str().to_owned(),
            attempt: allocation.attempt().get(),
            epoch: allocation.epoch().get(),
            ranks: allocation.ranks().iter().map(Into::into).collect(),
            partitions: allocation.partitions().iter().map(Into::into).collect(),
            isolation: allocation.isolation().map(Into::into),
            bandwidth: allocation.bandwidth().iter().map(Into::into).collect(),
            spares: gpu_ids(allocation.spares()),
            state: v1::AllocationState::from(allocation.state()).into(),
        }
    }
}

impl TryFrom<v1::Allocation> for Allocation {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `id` or `workload_id` for a name the core refuses; under
    /// `ranks[i]`, `partitions[i]`, `isolation` and `bandwidth[i]` for
    /// theirs; at `ranks[i]`, `partitions[i]`, `bandwidth[i]` or
    /// `spares[i]` for an entry out of the order the schema gives its
    /// list, or there twice; at `state` for a state that is unknown or
    /// unspecified; and what the core refuses of the allocation as a
    /// whole: no ranks, a gap in them, a GPU used twice, a partition of
    /// GPUs no rank runs on.
    fn try_from(allocation: v1::Allocation) -> ConvertResult<Self> {
        let id = name_id(allocation.id, "id")?;
        let workload = name_id(allocation.workload_id, "workload_id")?;
        let ranks = list(allocation.ranks, "ranks", RankAssignment::try_from)?;
        sorted_unique(&ranks, |assignment| assignment.rank, "ranks")?;
        let partitions = list(
            allocation.partitions,
            "partitions",
            PartitionClaim::try_from,
        )?;
        sorted_unique(
            &partitions,
            |claim| By(claim, claim.nvlink_domain()),
            "partitions",
        )?;
        let isolation = allocation
            .isolation
            .map(IsolationClaim::try_from)
            .transpose()
            .at("isolation")?;
        let bandwidth = list(
            allocation.bandwidth,
            "bandwidth",
            BandwidthReservation::try_from,
        )?;
        sorted_unique(&bandwidth, BandwidthReservation::link, "bandwidth")?;
        sorted_unique(&allocation.spares, |id| *id, "spares")?;
        let state = core_enum::<v1::AllocationState, _>(allocation.state, "state")?;
        Self::new(
            id,
            workload,
            Attempt::new(allocation.attempt),
            Epoch::new(allocation.epoch),
            ranks,
            partitions,
            isolation,
            bandwidth,
            allocation.spares.into_iter().map(GpuId::new).collect(),
            state,
        )
        .map_err(|source| model_error(source, "", &[("rank", "ranks"), ("LinkId", "bandwidth")]))
    }
}

// ---------------------------------------------------------------------
// Reservations
// ---------------------------------------------------------------------

unit_enum!(ReservationState {
    Active => Active,
    Consumed => Consumed,
    Expired => Expired,
    Cancelled => Cancelled,
});

impl From<&DomainClaim> for v1::DomainClaim {
    fn from(claim: &DomainClaim) -> Self {
        Self {
            domain_id: claim.domain().get(),
            gpus: claim.gpus(),
        }
    }
}

impl TryFrom<v1::DomainClaim> for DomainClaim {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `gpus` for a claim of none.
    fn try_from(claim: v1::DomainClaim) -> ConvertResult<Self> {
        Self::new(DomainId::new(claim.domain_id), claim.gpus)
            .map_err(|source| model_error(source, "", &[("gpus", "gpus")]))
    }
}

impl From<&Reservation> for v1::Reservation {
    fn from(reservation: &Reservation) -> Self {
        Self {
            id: reservation.id().as_str().to_owned(),
            workload_id: reservation.workload().as_str().to_owned(),
            claims: reservation.claims().iter().map(Into::into).collect(),
            created_at_ms: reservation.created_at().as_millis(),
            expected_start_ms: reservation.expected_start().as_millis(),
            expires_at_ms: reservation.expires_at().as_millis(),
            state: v1::ReservationState::from(reservation.state()).into(),
        }
    }
}

impl TryFrom<v1::Reservation> for Reservation {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `id` or `workload_id` for a name the core refuses; at
    /// `claims[i].gpus` for a claim of none, at `claims[i]` for claims
    /// out of the order of their domains or a domain twice, and at
    /// `claims` for none or too many GPUs; at `state` for a state that
    /// is unknown or unspecified; and at the reservation as a whole for
    /// times out of order.
    fn try_from(reservation: v1::Reservation) -> ConvertResult<Self> {
        let id = name_id(reservation.id, "id")?;
        let workload = name_id(reservation.workload_id, "workload_id")?;
        let claims = list(reservation.claims, "claims", DomainClaim::try_from)?;
        sorted_unique(&claims, DomainClaim::domain, "claims")?;
        let state = core_enum::<v1::ReservationState, _>(reservation.state, "state")?;
        Self::new(
            id,
            workload,
            claims,
            Timestamp::from_millis(reservation.created_at_ms),
            Timestamp::from_millis(reservation.expected_start_ms),
            Timestamp::from_millis(reservation.expires_at_ms),
            state,
        )
        .map_err(|source| model_error(source, "", &[("claims", "claims"), ("DomainId", "claims")]))
    }
}

impl From<&BackfillWindow> for v1::BackfillWindow {
    fn from(window: &BackfillWindow) -> Self {
        Self {
            domain_id: window.domain.get(),
            free_until_ms: window.free_until.as_millis(),
            gpus: window.gpus,
        }
    }
}

impl TryFrom<v1::BackfillWindow> for BackfillWindow {
    type Error = ConvertError;

    /// Never fails: every field is the core's own.
    fn try_from(window: v1::BackfillWindow) -> ConvertResult<Self> {
        Ok(Self {
            domain: DomainId::new(window.domain_id),
            free_until: Timestamp::from_millis(window.free_until_ms),
            gpus: window.gpus,
        })
    }
}

// ---------------------------------------------------------------------
// Decisions
// ---------------------------------------------------------------------

unit_enum!(ScoreTerm {
    Hops => Hops,
    OversubCrossings => OversubCrossings,
    Fragmentation => Fragmentation,
    HealthRisk => HealthRisk,
    RailMisalignment => RailMisalignment,
    Spread => Spread,
    Perf => Perf,
});

impl From<&ScoreBreakdown> for v1::ScoreBreakdown {
    fn from(score: &ScoreBreakdown) -> Self {
        Self {
            terms: score
                .terms
                .iter()
                .map(|(term, value)| v1::ScoreTermValue {
                    term: v1::ScoreTerm::from(*term).into(),
                    value: *value,
                })
                .collect(),
            total: score.total,
        }
    }
}

impl TryFrom<v1::ScoreBreakdown> for ScoreBreakdown {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `terms[i].term` for a term that is unknown or unspecified, and
    /// at `terms[i]` for terms out of order or one twice.
    fn try_from(score: v1::ScoreBreakdown) -> ConvertResult<Self> {
        let terms = list(score.terms, "terms", |entry| {
            let term: ScoreTerm = core_enum::<v1::ScoreTerm, _>(entry.term, "term")?;
            Ok((term, entry.value))
        })?;
        sorted_unique(
            &terms,
            |(term, _)| By(*term, v1::ScoreTerm::from(*term).as_str_name()),
            "terms",
        )?;
        Ok(Self {
            terms: terms.into_iter().collect(),
            total: score.total,
        })
    }
}

unit_enum!(DecisionKind {
    Placed => Placed,
    Pending => Pending,
    Rejected => Rejected,
    Reserved => Reserved,
    Backfilled => Backfilled,
    PreemptionPlanned => PreemptionPlanned,
    PreemptionExecuted => PreemptionExecuted,
    RolledBack => RolledBack,
    Released => Released,
    Resized => Resized,
    SpareSwapped => SpareSwapped,
    Withdrawn => Withdrawn,
    LifecycleAdvanced => LifecycleAdvanced,
});

impl From<&DecisionRecord> for v1::DecisionRecord {
    fn from(record: &DecisionRecord) -> Self {
        Self {
            cycle: record.cycle,
            revision: record.revision.get(),
            policy_fingerprint: record.policy_fingerprint,
            workload_id: record
                .workload
                .as_ref()
                .map(|workload| workload.as_str().to_owned()),
            kind: v1::DecisionKind::from(record.kind).into(),
            admission: record.admission.clone(),
            scope_domain_id: record.scope.map(DomainId::get),
            score: record.score.as_ref().map(Into::into),
            top_reasons: record.top_reasons.iter().map(Into::into).collect(),
            notes: record.notes.clone(),
        }
    }
}

impl TryFrom<v1::DecisionRecord> for DecisionRecord {
    type Error = ConvertError;

    /// # Errors
    ///
    /// At `workload_id` for a name the core refuses, at `kind` for a
    /// kind that is unknown or unspecified, under `score` and
    /// `top_reasons[i]` for theirs, and [`ConvertError::Invalid`] at
    /// `top_reasons` for a record the core's own rule refuses: a
    /// pending, rejected or reserved decision with no reason, or more
    /// than five reasons.
    fn try_from(record: v1::DecisionRecord) -> ConvertResult<Self> {
        let record = Self {
            cycle: record.cycle,
            revision: Revision::new(record.revision),
            policy_fingerprint: record.policy_fingerprint,
            workload: record
                .workload_id
                .map(|workload| name_id::<WorkloadId>(workload, "workload_id"))
                .transpose()?,
            kind: core_enum::<v1::DecisionKind, _>(record.kind, "kind")?,
            admission: record.admission,
            scope: record.scope_domain_id.map(DomainId::new),
            score: record
                .score
                .map(ScoreBreakdown::try_from)
                .transpose()
                .at("score")?,
            top_reasons: list(record.top_reasons, "top_reasons", Reason::try_from)?,
            notes: record.notes,
        };
        record.validate().map_err(|error| {
            // What the rule says, without the cycle's heading for it.
            let reason = match error {
                CycleError::InconsistentInputs(reason) => reason,
                other => other.to_string(),
            };
            ConvertError::invalid("top_reasons", reason)
        })?;
        Ok(record)
    }
}

// ---------------------------------------------------------------------
// Signals
// ---------------------------------------------------------------------

impl From<CheckState> for v1::CheckState {
    fn from(state: CheckState) -> Self {
        use v1::check_state::{Kind, Pending, Ready, Rejected};
        Self {
            kind: Some(match state {
                CheckState::Pending => Kind::Pending(Pending {}),
                CheckState::Ready => Kind::Ready(Ready {}),
                CheckState::Rejected => Kind::Rejected(Rejected {}),
            }),
        }
    }
}

impl From<&CheckState> for v1::CheckState {
    fn from(state: &CheckState) -> Self {
        Self::from(*state)
    }
}

impl TryFrom<v1::CheckState> for CheckState {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if no state is set.
    fn try_from(state: v1::CheckState) -> ConvertResult<Self> {
        use v1::check_state::Kind;
        Ok(match req(state.kind, "kind")? {
            Kind::Pending(_) => Self::Pending,
            Kind::Ready(_) => Self::Ready,
            Kind::Rejected(_) => Self::Rejected,
        })
    }
}

impl From<&Signal> for v1::Signal {
    fn from(signal: &Signal) -> Self {
        use v1::signal::{self, Kind};
        let id = |id: &dyn AsRef<str>| id.as_ref().to_owned();
        let kind = match signal {
            Signal::FabricReady { allocation } => Kind::FabricReady(signal::FabricReady {
                allocation_id: id(allocation),
            }),
            Signal::FabricFailed { allocation, detail } => {
                Kind::FabricFailed(signal::FabricFailed {
                    allocation_id: id(allocation),
                    detail: detail.clone(),
                })
            }
            Signal::Bound { allocation } => Kind::Bound(signal::Bound {
                allocation_id: id(allocation),
            }),
            Signal::BindFailed { allocation, detail } => Kind::BindFailed(signal::BindFailed {
                allocation_id: id(allocation),
                detail: detail.clone(),
            }),
            Signal::Started { allocation } => Kind::Started(signal::Started {
                allocation_id: id(allocation),
            }),
            Signal::JobFinished { workload } => Kind::JobFinished(signal::JobFinished {
                workload_id: id(workload),
            }),
            Signal::ReleaseConfirmed { allocation } => {
                Kind::ReleaseConfirmed(signal::ReleaseConfirmed {
                    allocation_id: id(allocation),
                })
            }
            Signal::CheckpointAck { workload } => Kind::CheckpointAck(signal::CheckpointAck {
                workload_id: id(workload),
            }),
            Signal::Withdraw { workload } => Kind::Withdraw(signal::Withdraw {
                workload_id: id(workload),
            }),
            Signal::AdmissionCheck {
                workload,
                check,
                state,
            } => Kind::AdmissionCheck(signal::AdmissionCheck {
                workload_id: id(workload),
                check: check.clone(),
                state: Some(state.into()),
            }),
            Signal::SpareSwap {
                allocation,
                failed_gpu,
            } => Kind::SpareSwap(signal::SpareSwap {
                allocation_id: id(allocation),
                failed_gpu_id: failed_gpu.get(),
            }),
            Signal::ScaleReplicas { workload, replicas } => {
                Kind::ScaleReplicas(signal::ScaleReplicas {
                    workload_id: id(workload),
                    replicas: *replicas,
                })
            }
            // The core's enum is non-exhaustive. A signal added to it is
            // added to the schema and here in the same change:
            // `tests/convert_round_trip.rs` fails until it is, so no
            // signal ever travels as this.
            _ => return Self { kind: None },
        };
        Self { kind: Some(kind) }
    }
}

impl TryFrom<v1::Signal> for Signal {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if no signal is set, and
    /// under the signal's own name for what is wrong inside it: a name
    /// the core refuses at `fabric_ready.allocation_id`, a check state
    /// that is missing at `admission_check.state`.
    fn try_from(signal: v1::Signal) -> ConvertResult<Self> {
        use v1::signal::Kind;
        let allocation = |id: String| name_id(id, "allocation_id");
        let workload = |id: String| name_id(id, "workload_id");
        match req(signal.kind, "kind")? {
            Kind::FabricReady(signal) => allocation(signal.allocation_id)
                .map(|allocation| Self::FabricReady { allocation })
                .at("fabric_ready"),
            Kind::FabricFailed(signal) => allocation(signal.allocation_id)
                .map(|allocation| Self::FabricFailed {
                    allocation,
                    detail: signal.detail,
                })
                .at("fabric_failed"),
            Kind::Bound(signal) => allocation(signal.allocation_id)
                .map(|allocation| Self::Bound { allocation })
                .at("bound"),
            Kind::BindFailed(signal) => allocation(signal.allocation_id)
                .map(|allocation| Self::BindFailed {
                    allocation,
                    detail: signal.detail,
                })
                .at("bind_failed"),
            Kind::Started(signal) => allocation(signal.allocation_id)
                .map(|allocation| Self::Started { allocation })
                .at("started"),
            Kind::JobFinished(signal) => workload(signal.workload_id)
                .map(|workload| Self::JobFinished { workload })
                .at("job_finished"),
            Kind::ReleaseConfirmed(signal) => allocation(signal.allocation_id)
                .map(|allocation| Self::ReleaseConfirmed { allocation })
                .at("release_confirmed"),
            Kind::CheckpointAck(signal) => workload(signal.workload_id)
                .map(|workload| Self::CheckpointAck { workload })
                .at("checkpoint_ack"),
            Kind::Withdraw(signal) => workload(signal.workload_id)
                .map(|workload| Self::Withdraw { workload })
                .at("withdraw"),
            Kind::AdmissionCheck(signal) => (|| {
                Ok(Self::AdmissionCheck {
                    workload: workload(signal.workload_id)?,
                    check: signal.check,
                    state: CheckState::try_from(req(signal.state, "state")?).at("state")?,
                })
            })()
            .at("admission_check"),
            Kind::SpareSwap(signal) => allocation(signal.allocation_id)
                .map(|allocation| Self::SpareSwap {
                    allocation,
                    failed_gpu: GpuId::new(signal.failed_gpu_id),
                })
                .at("spare_swap"),
            Kind::ScaleReplicas(signal) => workload(signal.workload_id)
                .map(|workload| Self::ScaleReplicas {
                    workload,
                    replicas: signal.replicas,
                })
                .at("scale_replicas"),
        }
    }
}

// ---------------------------------------------------------------------
// Notices
// ---------------------------------------------------------------------

impl From<&Notice> for v1::Notice {
    fn from(notice: &Notice) -> Self {
        use v1::notice::{self, Kind};
        let id = |id: &dyn AsRef<str>| id.as_ref().to_owned();
        Self {
            kind: Some(match notice {
                Notice::CheckpointRequested {
                    workload,
                    deadline,
                    reason,
                } => Kind::CheckpointRequested(notice::CheckpointRequested {
                    workload_id: id(workload),
                    deadline_ms: deadline.as_millis(),
                    reason: Some(reason.into()),
                }),
                Notice::PreemptRequested {
                    victim,
                    allocation,
                    requester,
                    deadline,
                } => Kind::PreemptRequested(notice::PreemptRequested {
                    victim_id: id(victim),
                    allocation_id: id(allocation),
                    requester_id: id(requester),
                    deadline_ms: deadline.as_millis(),
                }),
                Notice::ReleaseRequested { allocation } => {
                    Kind::ReleaseRequested(notice::ReleaseRequested {
                        allocation_id: id(allocation),
                    })
                }
                Notice::RebindRequired {
                    allocation,
                    added,
                    removed,
                } => Kind::RebindRequired(notice::RebindRequired {
                    allocation_id: id(allocation),
                    added: gpu_ids(added),
                    removed: gpu_ids(removed),
                }),
                Notice::ReservationCreated(reservation) => {
                    Kind::ReservationCreated(notice::ReservationCreated {
                        reservation_id: id(reservation),
                    })
                }
                Notice::Warning { code, detail } => Kind::Warning(notice::Warning {
                    code: code.clone(),
                    detail: detail.clone(),
                }),
            }),
        }
    }
}

impl TryFrom<v1::Notice> for Notice {
    type Error = ConvertError;

    /// # Errors
    ///
    /// [`ConvertError::Missing`] at `kind` if no notice is set, and
    /// under the notice's own name for what is wrong inside it: a name
    /// the core refuses at `preempt_requested.victim_id`, a reason that
    /// is missing at `checkpoint_requested.reason`.
    fn try_from(notice: v1::Notice) -> ConvertResult<Self> {
        use v1::notice::Kind;
        let gpus = |ids: Vec<u32>| ids.into_iter().map(GpuId::new).collect();
        match req(notice.kind, "kind")? {
            Kind::CheckpointRequested(notice) => (|| {
                Ok(Self::CheckpointRequested {
                    workload: name_id(notice.workload_id, "workload_id")?,
                    deadline: Timestamp::from_millis(notice.deadline_ms),
                    reason: Reason::try_from(req(notice.reason, "reason")?).at("reason")?,
                })
            })()
            .at("checkpoint_requested"),
            Kind::PreemptRequested(notice) => (|| {
                Ok(Self::PreemptRequested {
                    victim: name_id(notice.victim_id, "victim_id")?,
                    allocation: name_id(notice.allocation_id, "allocation_id")?,
                    requester: name_id(notice.requester_id, "requester_id")?,
                    deadline: Timestamp::from_millis(notice.deadline_ms),
                })
            })()
            .at("preempt_requested"),
            Kind::ReleaseRequested(notice) => name_id(notice.allocation_id, "allocation_id")
                .map(|allocation| Self::ReleaseRequested { allocation })
                .at("release_requested"),
            Kind::RebindRequired(notice) => name_id(notice.allocation_id, "allocation_id")
                .map(|allocation| Self::RebindRequired {
                    allocation,
                    added: gpus(notice.added),
                    removed: gpus(notice.removed),
                })
                .at("rebind_required"),
            Kind::ReservationCreated(notice) => name_id(notice.reservation_id, "reservation_id")
                .map(Self::ReservationCreated)
                .at("reservation_created"),
            Kind::Warning(notice) => Ok(Self::Warning {
                code: notice.code,
                detail: notice.detail,
            }),
        }
    }
}

impl From<(u64, u32, u32, &Notice)> for v1::NoticeEvent {
    /// A notice with the numbers that tell it apart from every other:
    /// the cycle that decided it, the sequence number of the commit that
    /// carried it, and its index among that commit's notices.
    fn from((cycle, seq, index, notice): (u64, u32, u32, &Notice)) -> Self {
        Self {
            cycle,
            seq,
            index,
            notice: Some(notice.into()),
        }
    }
}

impl TryFrom<v1::NoticeEvent> for (u64, u32, u32, Notice) {
    type Error = ConvertError;

    /// The cycle, the sequence number, the index and the notice.
    ///
    /// # Errors
    ///
    /// At `notice` for a notice that is missing or does not convert.
    fn try_from(event: v1::NoticeEvent) -> ConvertResult<Self> {
        let notice = Notice::try_from(req(event.notice, "notice")?).at("notice")?;
        Ok((event.cycle, event.seq, event.index, notice))
    }
}
