//! Invariants of the bandwidth reserved on links.
//!
//! | Invariant | Holds if |
//! | --- | --- |
//! | [`LedgerMatches`] | The snapshot's bandwidth ledger says of every link what the occupying allocations have reserved on it. |
//! | [`WithinAdmissible`] | No link has more reserved on it than it admits. |
//! | [`LinksExist`] | Every link bandwidth is reserved on exists, and joins a NIC to a switch or two switches. |
//!
//! # The recount
//!
//! What is committed on a link is the sum of the
//! [`BandwidthReservation`]s that name it, over the allocations that
//! hold hardware. What a link admits is worked out from the raw facts:
//!
//! ```text
//! admissible = bandwidth_mbps × share / 10 000
//! ```
//!
//! with the share the index settings give the link's kind; times
//! `degraded_share_bp / 10 000` if the link is to be avoided; zero if
//! it is excluded. Whether it is, is read off the health records: the
//! link's own, and those that take a switch at either end out of
//! service — the switch's own, one of a domain the switch's domain
//! lies in, one of its plane — since a link of an excluded switch is
//! excluded. The bandwidth ledger and the health view are not asked.
//!
//! [`BandwidthReservation`]: topsched_model::allocation::BandwidthReservation

use std::collections::BTreeMap;

use topsched_model::health::{ComponentRef, HealthRecord, Placeability};
use topsched_model::ids::{AllocationId, LinkId, SwitchId, Timestamp};
use topsched_model::topology::Endpoint;
use topsched_topology::Topology;

use super::{Invariant, Severity, StateSubject, Violation};

/// Per link that something is reserved on: how much, and by which
/// allocations.
fn committed<'a>(subject: &StateSubject<'a>) -> BTreeMap<LinkId, (u64, Vec<&'a AllocationId>)> {
    let mut committed: BTreeMap<LinkId, (u64, Vec<&AllocationId>)> = BTreeMap::new();
    for allocation in subject.occupying() {
        for reserved in allocation.bandwidth() {
            let entry = committed.entry(reserved.link()).or_default();
            entry.0 = entry.0.saturating_add(reserved.mbps());
            entry.1.push(allocation.id());
        }
    }
    committed
}

/// The health records of the subject's snapshot, by component.
fn records<'a>(subject: &StateSubject<'a>) -> BTreeMap<ComponentRef, &'a HealthRecord> {
    subject
        .snapshot
        .health()
        .records()
        .map(|record| (record.component(), record))
        .collect()
}

/// The worst of the records that apply to switch `id`, and since when:
/// its own, those of the domains its domain lies in, and its plane's.
fn switch_health(
    topology: &Topology,
    records: &BTreeMap<ComponentRef, &HealthRecord>,
    id: SwitchId,
) -> (Placeability, Option<Timestamp>) {
    let Some(switch) = topology.switch(id) else {
        return (Placeability::Placeable, None);
    };
    let mut components = vec![ComponentRef::Switch(id)];
    if let Some(plane) = switch.plane {
        components.push(ComponentRef::Plane(plane));
    }
    let mut at = Some(switch.domain);
    for _ in 0..64 {
        let Some(domain) = at else { break };
        components.push(ComponentRef::Domain(domain));
        at = topology.domain(domain).and_then(|found| found.parent());
    }
    worst(
        components
            .iter()
            .filter_map(|component| records.get(component).copied()),
    )
}

/// The worst placeability among `records`, and the latest time one of
/// the records that is not placeable was made.
fn worst<'a>(records: impl Iterator<Item = &'a HealthRecord>) -> (Placeability, Option<Timestamp>) {
    let mut found = (Placeability::Placeable, None);
    for record in records {
        let placeability = record.placeability();
        if placeability == Placeability::Placeable {
            continue;
        }
        found.0 = found.0.max(placeability);
        found.1 = found.1.max(Some(record.since()));
    }
    found
}

/// Whether link `id` is to be avoided or excluded, by the records, and
/// since when at the latest.
fn link_health(
    topology: &Topology,
    records: &BTreeMap<ComponentRef, &HealthRecord>,
    id: LinkId,
) -> (Placeability, Option<Timestamp>) {
    let own = worst(records.get(&ComponentRef::Link(id)).copied().into_iter());
    let Some(link) = topology.link(id) else {
        return own;
    };
    let mut found = own;
    for end in [link.a(), link.b()] {
        if let Endpoint::Switch(switch) = end {
            // Only a switch that is out takes its links with it.
            let (placeability, since) = switch_health(topology, records, switch);
            if placeability == Placeability::Excluded {
                found.0 = Placeability::Excluded;
                found.1 = found.1.max(since);
            }
        }
    }
    found
}

/// The snapshot's bandwidth ledger says of every link what the
/// occupying allocations have reserved on it.
///
/// This holds the ledger against the recount: the ledger is asked what
/// it says, and the reservations decide what is right.
#[derive(Clone, Copy, Debug, Default)]
pub struct LedgerMatches;

impl Invariant<StateSubject<'_>> for LedgerMatches {
    fn name(&self) -> &'static str {
        "ledger_matches"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let committed = committed(subject);
        let ledger = subject.snapshot.bandwidth();
        for link in subject.topology.links() {
            let id = link.id();
            let counted = committed.get(&id).map_or(0, |entry| entry.0);
            let said = ledger.committed(id);
            if said != counted {
                out.push(
                    Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "the ledger says {said} Mbps are committed on link {id}, and the \
                             allocations have reserved {counted}"
                        ),
                    )
                    .about(format!("link/{id}")),
                );
            }
        }
    }
}

/// No link has more reserved on it than it admits.
///
/// How bad it is depends on how it came about:
///
/// * [`Severity::Safety`] if the link is healthy, or if a reservation
///   on it was committed after the link last changed for the worse:
///   that reservation should have been refused.
/// * [`Severity::Quality`] if every reservation was committed before
///   the link degraded, or when that cannot be told: health never
///   touches what is committed, and a link that degrades under its
///   commitments simply has no headroom until enough is released.
///
/// When a reservation was committed is when its workload started to
/// run on the allocation, by the subject's queues.
#[derive(Clone, Copy, Debug, Default)]
pub struct WithinAdmissible;

impl Invariant<StateSubject<'_>> for WithinAdmissible {
    fn name(&self) -> &'static str {
        "within_admissible"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        let topology = subject.topology;
        let config = subject.snapshot.config();
        let committed = committed(subject);
        if committed.is_empty() {
            return;
        }
        let records = records(subject);
        // When each allocation was committed, where the queues say.
        let since: BTreeMap<&AllocationId, Timestamp> = subject
            .queues
            .into_iter()
            .flat_map(|queues| queues.running().values())
            .map(|entry| (&entry.allocation, entry.started_at))
            .collect();
        let share = |mbps: u64, bp: u32| -> u64 {
            u64::try_from(u128::from(mbps) * u128::from(bp) / 10_000).unwrap_or(u64::MAX)
        };
        for (id, (mbps, by)) in &committed {
            let Some(link) = topology.link(*id) else {
                continue;
            };
            let healthy = share(link.bandwidth_mbps(), config.share_bp(link.kind()));
            let (placeability, degraded_at) = link_health(topology, &records, *id);
            let admissible = match placeability {
                Placeability::Placeable => healthy,
                Placeability::Avoid => share(healthy, config.degraded_share_bp),
                Placeability::Excluded => 0,
            };
            if *mbps <= admissible {
                continue;
            }
            // A reservation made after the link degraded should have
            // been refused. One made before, or nobody knows when,
            // was overtaken by the link's health.
            let after_degrading = match degraded_at {
                None => true,
                Some(degraded_at) => by
                    .iter()
                    .any(|allocation| since.get(allocation).is_some_and(|at| *at > degraded_at)),
            };
            let severity = if after_degrading {
                Severity::Safety
            } else {
                Severity::Quality
            };
            let state = match placeability {
                Placeability::Placeable => "healthy",
                Placeability::Avoid => "to be avoided",
                Placeability::Excluded => "excluded",
            };
            let mut found = Violation::new(
                self.name(),
                severity,
                format!(
                    "{mbps} Mbps are reserved on link {id}, which is {state} and admits \
                     {admissible}"
                ),
            )
            .about(format!("link/{id}"));
            for allocation in by {
                found = found.about(format!("allocation/{allocation}"));
            }
            out.push(found);
        }
    }
}

/// Every link bandwidth is reserved on exists, and is a link of the
/// fabric: from a NIC to a switch, or between two switches.
///
/// Allocations in every state are checked.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinksExist;

impl Invariant<StateSubject<'_>> for LinksExist {
    fn name(&self) -> &'static str {
        "links_exist"
    }

    fn severity(&self) -> Severity {
        Severity::Safety
    }

    fn check(&self, subject: &StateSubject<'_>, out: &mut Vec<Violation>) {
        for allocation in subject.allocations().values() {
            for reserved in allocation.bandwidth() {
                let id = reserved.link();
                let what = match subject.topology.link(id) {
                    None => "which the cluster does not have".to_owned(),
                    Some(link) => match (link.a(), link.b()) {
                        (Endpoint::Switch(_), Endpoint::Switch(_))
                        | (Endpoint::Nic(_), Endpoint::Switch(_))
                        | (Endpoint::Switch(_), Endpoint::Nic(_)) => continue,
                        (a, b) => {
                            format!("which joins {a:?} and {b:?} and is no link of the fabric")
                        }
                    },
                };
                out.push(
                    Violation::new(
                        self.name(),
                        self.severity(),
                        format!(
                            "allocation {} reserves {} Mbps on link {id}, {what}",
                            allocation.id(),
                            reserved.mbps()
                        ),
                    )
                    .about(format!("allocation/{}", allocation.id()))
                    .about(format!("link/{id}")),
                );
            }
        }
    }
}
