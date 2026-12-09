//! The reference implementation: every index rebuilt from scratch, and a
//! comparison of two sets of indexes.
//!
//! The indexes are normally kept up to date one small change at a time.
//! [`recount`] ignores all of that and builds them from the cluster's
//! durable facts — its health records, allocations and reservations —
//! using the index constructors rather than the update paths. [`diff`]
//! then says exactly where two sets of indexes disagree. Together they
//! check incremental maintenance: see
//! [`ClusterSnapshot::check`](crate::snapshot::ClusterSnapshot::check).

use std::fmt;

use topsched_model::allocation::Allocation;
use topsched_model::error::ModelError;
use topsched_model::health::{ComponentRef, HealthRecord};
use topsched_model::ids::DomainId;
use topsched_model::reservation::{Reservation, ReservationState};
use topsched_topology::Topology;

use crate::bandwidth::BandwidthLedger;
use crate::capacity::{CapacityIndex, Occupancy};
use crate::health_view::HealthView;
use crate::rails::RailIndex;
use crate::{occupies, IndexConfig, IndexError};

/// The four indexes of one cluster.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Indices {
    /// Effective health.
    pub health: HealthView,
    /// GPU occupancy and capacity counters.
    pub capacity: CapacityIndex,
    /// Free GPUs per rail.
    pub rails: RailIndex,
    /// Committed and admissible bandwidth.
    pub bandwidth: BandwidthLedger,
}

impl Indices {
    /// Borrows the four indexes.
    pub(crate) fn view(&self) -> IndicesRef<'_> {
        IndicesRef {
            health: &self.health,
            capacity: &self.capacity,
            rails: &self.rails,
            bandwidth: &self.bandwidth,
        }
    }
}

/// Four borrowed indexes, wherever they are kept.
#[derive(Clone, Copy)]
pub(crate) struct IndicesRef<'a> {
    pub(crate) health: &'a HealthView,
    pub(crate) capacity: &'a CapacityIndex,
    pub(crate) rails: &'a RailIndex,
    pub(crate) bandwidth: &'a BandwidthLedger,
}

/// Builds every index of `topology` from scratch.
///
/// 1. The health records, in the order given; a later record of a
///    component replaces an earlier one.
/// 2. The allocations that [occupy](occupies) their hardware, in
///    [`AllocationId`](topsched_model::ids::AllocationId) order: for each
///    its ranks, then its spares, then its bandwidth. Allocations in a
///    final state are skipped.
/// 3. The claims of the Active reservations, in
///    [`ReservationId`](topsched_model::ids::ReservationId) order, counted
///    for every GPU model. Other reservations are skipped.
///
/// Bandwidth is taken as committed, without asking whether it is still
/// admissible: a link that degraded keeps what it carries.
///
/// # Errors
///
/// * [`IndexError::GpuOccupied`] if two allocations claim the same GPU.
/// * [`IndexError::UnknownComponent`] if a record, allocation or
///   reservation names something `topology` does not hold.
/// * [`IndexError::Model`] if `config` is invalid, if two occupying
///   allocations or two Active reservations share an ID, or if a counter
///   overflows.
pub fn recount<'a>(
    topology: &Topology,
    config: &IndexConfig,
    records: impl IntoIterator<Item = &'a HealthRecord>,
    allocations: impl IntoIterator<Item = &'a Allocation>,
    reservations: impl IntoIterator<Item = &'a Reservation>,
) -> Result<Indices, IndexError> {
    let mut health = HealthView::new(topology);
    for record in records {
        health.try_apply(topology, record.clone())?;
    }
    let mut capacity = CapacityIndex::new(topology, &health);
    let mut bandwidth = BandwidthLedger::new(topology, &health, config)?;

    let mut occupying: Vec<&Allocation> = allocations
        .into_iter()
        .filter(|allocation| occupies(allocation.state()))
        .collect();
    occupying.sort_by_key(|allocation| allocation.id());
    reject_repeats("AllocationId", occupying.iter().map(|a| a.id().as_str()))?;
    for allocation in occupying {
        let id = allocation.id();
        for assignment in allocation.ranks() {
            capacity.occupy(topology, assignment.gpu, Occupancy::Rank(id.clone()))?;
        }
        for &spare in allocation.spares() {
            capacity.occupy(topology, spare, Occupancy::Spare(id.clone()))?;
        }
        bandwidth.restore(allocation.bandwidth())?;
    }

    let mut active: Vec<&Reservation> = reservations
        .into_iter()
        .filter(|reservation| reservation.state() == ReservationState::Active)
        .collect();
    active.sort_by_key(|reservation| reservation.id());
    reject_repeats("ReservationId", active.iter().map(|r| r.id().as_str()))?;
    for reservation in active {
        for claim in reservation.claims() {
            capacity.add_claim(topology, claim, None)?;
        }
    }

    let rails = RailIndex::new(topology, &health, &capacity);
    Ok(Indices {
        health,
        capacity,
        rails,
        bandwidth,
    })
}

/// Fails if two neighbours of the sorted `ids` are equal.
fn reject_repeats<'a>(
    kind: &'static str,
    ids: impl Iterator<Item = &'a str>,
) -> Result<(), IndexError> {
    let mut previous = None;
    for id in ids {
        if previous == Some(id) {
            return Err(ModelError::DuplicateEntry {
                kind,
                value: id.to_owned(),
            }
            .into());
        }
        previous = Some(id);
    }
    Ok(())
}

/// Which index a [`Mismatch`] was found in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexKind {
    /// The [`HealthView`].
    Health,
    /// The [`CapacityIndex`].
    Capacity,
    /// The [`RailIndex`].
    Rails,
    /// The [`BandwidthLedger`].
    Bandwidth,
}

impl fmt::Display for IndexKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Health => "health",
            Self::Capacity => "capacity",
            Self::Rails => "rails",
            Self::Bandwidth => "bandwidth",
        })
    }
}

/// What a [`Mismatch`] is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Subject {
    /// A GPU, NIC, link, switch or other single component.
    Component(ComponentRef),
    /// A domain's counters.
    Domain(DomainId),
    /// The index as a whole.
    Cluster,
}

impl fmt::Display for Subject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Component(component) => component.fmt(f),
            Self::Domain(domain) => write!(f, "domain/{domain}"),
            Self::Cluster => f.write_str("cluster"),
        }
    }
}

/// One value on which two sets of indexes disagree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mismatch {
    /// The index the value belongs to.
    pub index: IndexKind,
    /// The component or domain the value describes.
    pub subject: Subject,
    /// Which value, for example `free[h100-sxm]` or `committed`.
    pub quantity: String,
    /// The value in the first set of indexes.
    pub a: String,
    /// The value in the second set.
    pub b: String,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            index,
            subject,
            quantity,
            a,
            b,
        } = self;
        write!(f, "{index}: {quantity} of {subject}: {a} != {b}")
    }
}

/// Every value on which `a` and `b` disagree: effective health and stored
/// records, occupancy, every counter of every domain, rail counts, and
/// committed and admissible bandwidth. Empty if they agree.
///
/// Mismatches come index by index — health, capacity, rails, bandwidth —
/// and within an index in ID order.
///
/// # Panics
///
/// Panics unless both `a` and `b` were built for `topology`.
#[must_use]
pub fn diff(a: &Indices, b: &Indices, topology: &Topology) -> Vec<Mismatch> {
    diff_views(a.view(), b.view(), topology)
}

/// Collects the mismatches of one index.
struct Collector {
    index: IndexKind,
    found: Vec<Mismatch>,
}

impl Collector {
    fn compare<T: PartialEq + fmt::Debug>(
        &mut self,
        subject: Subject,
        a: T,
        b: T,
        quantity: impl FnOnce() -> String,
    ) {
        if a != b {
            self.found.push(Mismatch {
                index: self.index,
                subject,
                quantity: quantity(),
                a: format!("{a:?}"),
                b: format!("{b:?}"),
            });
        }
    }

    /// Runs `detail` unless the two indexes are equal outright. If they
    /// differ and `detail` cannot say where, says so in general terms, so
    /// that a difference never goes unreported.
    fn index<T: PartialEq>(
        &mut self,
        index: IndexKind,
        a: &T,
        b: &T,
        detail: impl FnOnce(&mut Self),
    ) {
        if a == b {
            return;
        }
        self.index = index;
        let before = self.found.len();
        detail(self);
        if self.found.len() == before {
            self.found.push(Mismatch {
                index,
                subject: Subject::Cluster,
                quantity: "internal state".into(),
                a: "differs".into(),
                b: "differs".into(),
            });
        }
    }
}

pub(crate) fn diff_views(
    a: IndicesRef<'_>,
    b: IndicesRef<'_>,
    topology: &Topology,
) -> Vec<Mismatch> {
    let mut c = Collector {
        index: IndexKind::Health,
        found: Vec::new(),
    };
    c.index(IndexKind::Health, a.health, b.health, |c| {
        diff_health(c, a.health, b.health, topology);
    });
    c.index(IndexKind::Capacity, a.capacity, b.capacity, |c| {
        diff_capacity(c, a.capacity, b.capacity, topology);
    });
    c.index(IndexKind::Rails, a.rails, b.rails, |c| {
        diff_rails(c, a.rails, b.rails, topology);
    });
    c.index(IndexKind::Bandwidth, a.bandwidth, b.bandwidth, |c| {
        diff_bandwidth(c, a.bandwidth, b.bandwidth, topology);
    });
    c.found
}

fn diff_health(c: &mut Collector, a: &HealthView, b: &HealthView, topology: &Topology) {
    let effective = || "effective health".to_owned();
    for gpu in topology.gpus() {
        let subject = Subject::Component(ComponentRef::Gpu(gpu.id));
        c.compare(subject, a.gpu(gpu.id), b.gpu(gpu.id), effective);
    }
    for nic in topology.nics() {
        let subject = Subject::Component(ComponentRef::Nic(nic.id()));
        c.compare(subject, a.nic(nic.id()), b.nic(nic.id()), effective);
    }
    for link in topology.links() {
        let subject = Subject::Component(ComponentRef::Link(link.id()));
        c.compare(subject, a.link(link.id()), b.link(link.id()), effective);
    }
    for switch in topology.switches() {
        let subject = Subject::Component(ComponentRef::Switch(switch.id));
        c.compare(subject, a.switch(switch.id), b.switch(switch.id), effective);
    }
    let stored = || "stored record".to_owned();
    for record in a.records() {
        let component = record.component();
        let subject = Subject::Component(component);
        c.compare(subject, Some(record), b.record(component), stored);
    }
    for record in b.records() {
        let component = record.component();
        if a.record(component).is_none() {
            c.compare(Subject::Component(component), None, Some(record), stored);
        }
    }
}

fn diff_capacity(c: &mut Collector, a: &CapacityIndex, b: &CapacityIndex, topology: &Topology) {
    c.compare(Subject::Cluster, a.models(), b.models(), || {
        "model table".to_owned()
    });
    for gpu in topology.gpus() {
        let subject = Subject::Component(ComponentRef::Gpu(gpu.id));
        c.compare(subject, a.occupancy(gpu.id), b.occupancy(gpu.id), || {
            "occupancy".to_owned()
        });
    }
    for domain in topology.domains() {
        let d = domain.id();
        let subject = Subject::Domain(d);
        // A model only one side knows counts zero on the other.
        let only_b = b.models().iter().filter(|m| a.model_index(m).is_none());
        for model in a.models().iter().chain(only_b) {
            let mut counter = |name: &str, x: u32, y: u32| {
                c.compare(subject, x, y, || format!("{name}[{model}]"));
            };
            counter("free", a.free(d, model), b.free(d, model));
            counter("free_avoid", a.free_avoid(d, model), b.free_avoid(d, model));
            counter("excluded", a.excluded(d, model), b.excluded(d, model));
            counter("total", a.total(d, model), b.total(d, model));
            counter(
                "reserved_claims",
                a.reserved_claims(d, model),
                b.reserved_claims(d, model),
            );
        }
        let mut aggregate = |name: &str, x: u32, y: u32| {
            c.compare(subject, x, y, || name.to_owned());
        };
        aggregate(
            "free_all_models",
            a.free_all_models(d),
            b.free_all_models(d),
        );
        aggregate(
            "max_free_in_nvlink_domain",
            a.max_free_in_nvlink_domain(d),
            b.max_free_in_nvlink_domain(d),
        );
        aggregate(
            "fully_free_nodes",
            a.fully_free_nodes(d),
            b.fully_free_nodes(d),
        );
        aggregate(
            "fully_free_nvlink_domains",
            a.fully_free_nvlink_domains(d),
            b.fully_free_nvlink_domains(d),
        );
    }
}

fn diff_rails(c: &mut Collector, a: &RailIndex, b: &RailIndex, topology: &Topology) {
    for domain in topology.domains() {
        let d = domain.id();
        let subject = Subject::Domain(d);
        if !a.planes_in(d).eq(b.planes_in(d)) {
            let planes = |index: &RailIndex| index.planes_in(d).collect::<Vec<_>>();
            c.compare(subject, planes(a), planes(b), || "planes".to_owned());
        }
        for plane in a.planes_in(d) {
            c.compare(subject, a.rails_in(d, plane), b.rails_in(d, plane), || {
                format!("rails[plane {plane}]")
            });
            c.compare(
                subject,
                a.min_rail_free(d, plane),
                b.min_rail_free(d, plane),
                || format!("min_rail_free[plane {plane}]"),
            );
            for &rail in a.rails_in(d, plane) {
                c.compare(
                    subject,
                    a.free_on_rail(d, plane, rail),
                    b.free_on_rail(d, plane, rail),
                    || format!("free_on_rail[plane {plane}, rail {rail}]"),
                );
            }
        }
    }
}

fn diff_bandwidth(
    c: &mut Collector,
    a: &BandwidthLedger,
    b: &BandwidthLedger,
    topology: &Topology,
) {
    for link in topology.links() {
        let id = link.id();
        let subject = Subject::Component(ComponentRef::Link(id));
        c.compare(subject, a.committed(id), b.committed(id), || {
            "committed".to_owned()
        });
        c.compare(subject, a.admissible(id), b.admissible(id), || {
            "admissible".to_owned()
        });
    }
}
