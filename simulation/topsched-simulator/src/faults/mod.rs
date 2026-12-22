//! Faults: what is down, and how it gets that way.
//!
//! | Item | What it is |
//! | --- | --- |
//! | [`ActiveFaults`] | The faults that are active, counted per component, and what they add up to for every GPU, NIC and link. |
//! | [`injector`] | Carrying out the events of a fault plan on a [`World`](crate::world::World). |
//!
//! # Counting
//!
//! Faults overlap: a GPU fails while its host is down, a link flaps
//! while a repair of an earlier fault is under way. A component is
//! therefore not marked failed or healthy; the faults on it are
//! *counted*. A fault adds one, a repair takes one away, and the
//! component is healthy again when the count is back at zero — not
//! when the first repair comes. While the count is above zero the
//! component's record is that of the worst fault it has had since it
//! was last healthy.
//!
//! # Effective health
//!
//! What a record does to the hardware around its component is worked
//! out by the index's own [`HealthView`], as the scheduler works it
//! out: a host that is down takes its GPUs and NICs with it, a plane
//! its NICs and switches, a switch its links, and a NIC whose links
//! are all down is down. A GPU, NIC or link is *down* here if its
//! effective placeability is `Excluded`: the scheduler will not place
//! on it, and nothing runs on it.

use std::collections::BTreeMap;
use std::sync::Arc;

use topsched_core::index::health_view::{Changed, HealthView};
use topsched_core::model::allocation::Allocation;
use topsched_core::model::health::{ComponentRef, HealthRecord, HealthState, Placeability};
use topsched_core::model::ids::{GpuId, LinkId, NicId};
use topsched_core::topology::Topology;

pub mod injector;

/// How bad a state is: the worse, the larger.
fn severity(state: HealthState) -> (Placeability, usize) {
    let place = HealthState::ALL
        .iter()
        .position(|known| *known == state)
        .unwrap_or(0);
    (state.placeability(), place)
}

/// The faults on one component.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Active {
    count: u32,
    /// The record of the worst of them.
    record: HealthRecord,
}

/// What a fault or a repair changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HealthChange {
    /// The record the component has now: what is to be written to the
    /// store.
    pub record: HealthRecord,
    /// The GPUs, NICs and links whose effective health changed.
    pub changed: Changed,
}

/// The faults that are active, per component, and the effective
/// health they add up to. See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct ActiveFaults {
    topology: Arc<Topology>,
    view: HealthView,
    active: BTreeMap<ComponentRef, Active>,
}

impl ActiveFaults {
    /// No faults, on `topology`.
    #[must_use]
    pub fn new(topology: Arc<Topology>) -> Self {
        Self {
            view: HealthView::new(&topology),
            topology,
            active: BTreeMap::new(),
        }
    }

    /// How many faults are active on `component`.
    #[must_use]
    pub fn count(&self, component: ComponentRef) -> u32 {
        self.active.get(&component).map_or(0, |active| active.count)
    }

    /// The components with a fault, each with its count.
    pub fn active(&self) -> impl Iterator<Item = (ComponentRef, u32)> + '_ {
        self.active
            .iter()
            .map(|(component, active)| (*component, active.count))
    }

    /// The effective health of everything, as the faults make it.
    #[must_use]
    pub fn view(&self) -> &HealthView {
        &self.view
    }

    /// One more fault: `record` is what it makes of its component. The
    /// component's record becomes `record`, unless a fault that is
    /// still active left it in a worse state. A record that says
    /// healthy is no fault, and changes nothing while a fault is
    /// active.
    pub fn raise(&mut self, record: &HealthRecord) -> HealthChange {
        let component = record.component();
        let written = if record.state() == HealthState::Healthy {
            match self.active.get(&component) {
                Some(active) => active.record.clone(),
                None => record.clone(),
            }
        } else {
            let active = self.active.entry(component).or_insert_with(|| Active {
                count: 0,
                record: record.clone(),
            });
            active.count += 1;
            if severity(record.state()) >= severity(active.record.state()) {
                active.record = record.clone();
            }
            active.record.clone()
        };
        HealthChange {
            changed: self.view.apply(&self.topology, written.clone()),
            record: written,
        }
    }

    /// One fault fewer on the component of `healthy`, a record that
    /// says it is healthy. If that was the last, the component is
    /// healthy again and `healthy` is its record; if faults remain,
    /// nothing changes and `None` is returned. A component with no
    /// fault is healthy already, and is said to be once more.
    pub fn lower(&mut self, healthy: &HealthRecord) -> Option<HealthChange> {
        let component = healthy.component();
        if let Some(active) = self.active.get_mut(&component) {
            active.count -= 1;
            if active.count > 0 {
                return None;
            }
            self.active.remove(&component);
        }
        Some(HealthChange {
            changed: self.view.apply(&self.topology, healthy.clone()),
            record: healthy.clone(),
        })
    }

    /// Whether `gpu` is down.
    #[must_use]
    pub fn gpu_down(&self, gpu: GpuId) -> bool {
        self.topology.gpu(gpu).is_some() && self.view.gpu(gpu).0 == Placeability::Excluded
    }

    /// Whether `nic` is down.
    #[must_use]
    pub fn nic_down(&self, nic: NicId) -> bool {
        self.topology.nic(nic).is_some() && self.view.nic(nic).0 == Placeability::Excluded
    }

    /// Whether `link` is down.
    #[must_use]
    pub fn link_down(&self, link: LinkId) -> bool {
        self.topology.link(link).is_some() && self.view.link(link).0 == Placeability::Excluded
    }

    /// The first GPU of `allocation` that cannot be run on, and why:
    /// in rank order, the GPU of a rank that is down (`"gpu"`) or
    /// whose NIC is (`"nic"`); and after the ranks, a spare that is
    /// down (`"spare"`). `None` if the allocation's hardware is up.
    #[must_use]
    pub fn failed_gpu(&self, allocation: &Allocation) -> Option<(GpuId, &'static str)> {
        for rank in allocation.ranks() {
            if self.gpu_down(rank.gpu) {
                return Some((rank.gpu, "gpu"));
            }
            if rank.nic.is_some_and(|nic| self.nic_down(nic)) {
                return Some((rank.gpu, "nic"));
            }
        }
        allocation
            .spares()
            .iter()
            .find(|spare| self.gpu_down(**spare))
            .map(|spare| (*spare, "spare"))
    }

    /// What of `allocation` is down that its processes are bound to: a
    /// GPU, rank or spare, or the NIC of a rank. `None` if all is up.
    #[must_use]
    pub fn blocks_bind(&self, allocation: &Allocation) -> Option<String> {
        for gpu in allocation.gpus() {
            if self.gpu_down(gpu) {
                return Some(format!("GPU {gpu} is down"));
            }
        }
        allocation
            .ranks()
            .iter()
            .filter_map(|rank| rank.nic)
            .find(|nic| self.nic_down(*nic))
            .map(|nic| format!("NIC {nic} is down"))
    }

    /// What of `allocation` is down that its fabric is programmed on:
    /// what [`blocks_bind`](Self::blocks_bind), or a link it has
    /// bandwidth reserved on. `None` if all is up.
    #[must_use]
    pub fn blocks_fabric(&self, allocation: &Allocation) -> Option<String> {
        self.blocks_bind(allocation).or_else(|| {
            allocation
                .bandwidth()
                .iter()
                .map(|reserved| reserved.link())
                .find(|link| self.link_down(*link))
                .map(|link| format!("link {link} is down"))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topsched_core::model::health::RiskScore;
    use topsched_core::model::ids::{NodeId, Timestamp};
    use topsched_testkit::fixtures::{dual_plane_small, oversubscribed_two_zone};

    fn record(component: ComponentRef, state: HealthState) -> HealthRecord {
        let risk = if state == HealthState::Healthy {
            RiskScore::MIN
        } else {
            RiskScore::MAX
        };
        HealthRecord::new(
            component,
            state,
            risk,
            Vec::new(),
            Timestamp::from_millis(5),
        )
    }

    #[test]
    fn overlapping_faults_heal_when_the_last_is_repaired() {
        let (topology, facts) = oversubscribed_two_zone();
        let mut faults = ActiveFaults::new(Arc::new(topology));
        let gpu = facts.gpu("n0g1");
        let component = ComponentRef::Gpu(gpu);
        let quarantined = record(component, HealthState::Quarantined);
        let healthy = record(component, HealthState::Healthy);

        let first = faults.raise(&quarantined);
        assert_eq!(first.record, quarantined);
        assert_eq!(first.changed.gpus(), [gpu]);
        assert!(faults.gpu_down(gpu));
        // A second fault on it, milder: counted, and the record stays.
        let second = faults.raise(&record(component, HealthState::Suspect));
        assert_eq!(second.record, quarantined);
        assert!(second.changed.is_empty());
        assert_eq!(faults.count(component), 2);

        // The first repair heals nothing.
        assert_eq!(faults.lower(&healthy), None);
        assert!(faults.gpu_down(gpu));
        assert_eq!(faults.count(component), 1);
        // The second does.
        let healed = faults.lower(&healthy).unwrap();
        assert_eq!(healed.record, healthy);
        assert_eq!(healed.changed.gpus(), [gpu]);
        assert!(!faults.gpu_down(gpu));
        assert_eq!(faults.count(component), 0);
        assert_eq!(faults.active().count(), 0);
        // A repair of what is healthy says healthy again.
        assert!(faults.lower(&healthy).unwrap().changed.is_empty());
        // And a record that says healthy is no fault.
        faults.raise(&quarantined);
        assert_eq!(faults.raise(&healthy).record, quarantined);
        assert_eq!(faults.count(component), 1);
    }

    #[test]
    fn a_worse_fault_takes_the_record_and_a_host_takes_its_gpus() {
        let (topology, facts) = oversubscribed_two_zone();
        let topology = Arc::new(topology);
        let mut faults = ActiveFaults::new(topology.clone());
        let gpu = facts.gpu("n2g0");
        let node = topology.gpu(gpu).unwrap().node;
        // Degraded, then quarantined: the worse is what it is.
        let degraded = faults.raise(&record(ComponentRef::Gpu(gpu), HealthState::Degraded));
        assert_eq!(degraded.record.state(), HealthState::Degraded);
        assert!(!faults.gpu_down(gpu), "degraded is not down");
        let worse = faults.raise(&record(ComponentRef::Gpu(gpu), HealthState::Quarantined));
        assert_eq!(worse.record.state(), HealthState::Quarantined);
        assert!(faults.gpu_down(gpu));

        // The host goes down: its four GPUs and their NICs with it.
        let down = faults.raise(&record(ComponentRef::Node(node), HealthState::Quarantined));
        assert_eq!(down.changed.gpus().len(), 3, "the fourth was down already");
        assert_eq!(down.changed.nics().len(), 4);
        for name in ["n2g0", "n2g1", "n2g2", "n2g3"] {
            assert!(faults.gpu_down(facts.gpu(name)), "{name}");
        }
        assert!(!faults.gpu_down(facts.gpu("n3g0")));
        // The host comes back: the GPU with a fault of its own stays.
        let healthy = record(ComponentRef::Node(node), HealthState::Healthy);
        let back = faults.lower(&healthy).unwrap();
        assert_eq!(back.changed.gpus().len(), 3);
        assert!(faults.gpu_down(gpu));
        assert!(!faults.gpu_down(facts.gpu("n2g1")));
        // Components the cluster does not have are not down.
        assert!(!faults.gpu_down(GpuId::new(9_999)));
        assert!(!faults.nic_down(NicId::new(9_999)));
        assert!(!faults.link_down(LinkId::new(9_999)));
        let _ = NodeId::new(0);
    }

    #[test]
    fn a_link_that_goes_down_takes_the_nic_that_has_no_other() {
        let (topology, facts) = oversubscribed_two_zone();
        let topology = Arc::new(topology);
        let mut faults = ActiveFaults::new(topology.clone());
        let gpu = facts.gpu("n1g2");
        let nic = topology.nics_of(gpu)[0];
        let link = topology.links_of(topsched_core::model::topology::Endpoint::Nic(nic))[0];
        let down = faults.raise(&record(ComponentRef::Link(link), HealthState::Quarantined));
        assert_eq!(down.changed.links(), [link]);
        assert_eq!(down.changed.nics(), [nic]);
        assert!(faults.link_down(link) && faults.nic_down(nic));
        assert!(!faults.gpu_down(gpu), "the GPU itself is up");
        // An uplink takes no NIC with it.
        let uplink = facts.link("leaf0-spine1");
        let up = faults.raise(&record(
            ComponentRef::Link(uplink),
            HealthState::Quarantined,
        ));
        assert_eq!(
            (up.changed.links(), up.changed.nics().len()),
            (&[uplink][..], 0)
        );
        // Where every GPU has a NIC on each of two planes, a plane
        // that goes down takes one of the two, and the other stays.
        let (dual, facts) = dual_plane_small();
        let dual = Arc::new(dual);
        let mut faults = ActiveFaults::new(dual.clone());
        let nics = dual.nics_of(facts.gpu("n1g3")).to_vec();
        let plane = dual.nic(nics[0]).unwrap().plane();
        let down = faults.raise(&record(
            ComponentRef::Plane(plane),
            HealthState::Quarantined,
        ));
        assert_eq!(down.changed.nics().len(), 8, "the plane's half of sixteen");
        for nic in &nics {
            let on_plane = dual.nic(*nic).unwrap().plane() == plane;
            assert_eq!(faults.nic_down(*nic), on_plane, "NIC {nic}");
        }
        assert!(nics.iter().any(|nic| !faults.nic_down(*nic)));
    }
}
