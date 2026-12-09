//! Effective health: what every component's own state and the states it
//! inherits add up to.
//!
//! A [`HealthView`] keeps the latest [`HealthRecord`] of every component
//! and derives from them, for every GPU, NIC, link and switch, an
//! effective [`Placeability`] and an effective [`RiskScore`].
//!
//! # Inheritance
//!
//! 1. A Domain record applies to every GPU, NIC and switch in that
//!    domain's subtree. A GPU or NIC is in the subtree if its PCIe switch
//!    domain is; a switch is if the domain it serves is.
//! 2. A Node record applies to the node's GPUs and NICs.
//! 3. A Plane record applies to every NIC and switch on that plane.
//! 4. An Excluded switch makes every link touching it Excluded.
//! 5. A NIC whose links are all Excluded becomes Excluded.
//! 6. A NIC whose links are all Avoid or worse becomes at least Avoid.
//!
//! A component's effective placeability is the worst of its own and of
//! everything the rules above give it. Its effective risk is the largest
//! of its own risk and the risk of every record that applies to it under
//! rules 1 to 3. Rules 4 to 6 derive placeability from the fabric's shape
//! and carry no risk with them.
//!
//! # Cost
//!
//! Lookups are O(1). [`HealthView::apply`] recomputes only what the record
//! can reach: one GPU or NIC, one node's devices, one link and the NICs on
//! it, one switch with its links and their NICs, one plane's NICs and
//! switches, or one domain's subtree.

use std::collections::BTreeMap;

use topsched_model::health::{ComponentRef, HealthRecord, Placeability, RiskScore};
use topsched_model::ids::{DomainId, GpuId, LinkId, NicId, PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, TopologyLevel};
use topsched_topology::Topology;

use crate::{at, IndexError, Rows};

/// A placeability and a risk: a component's own, or its effective ones.
type State = (Placeability, RiskScore);

/// The state of a component nothing is known against.
const CLEAR: State = (Placeability::Placeable, RiskScore::MIN);

/// Marks a switch that is on no plane.
const NO_PLANE: u32 = u32::MAX;

/// The worse placeability and the larger risk of two states.
fn worst(a: State, b: State) -> State {
    (a.0.max(b.0), a.1.max(b.1))
}

/// The GPUs, NICs and links whose effective placeability or risk changed.
///
/// Each list is sorted by ID and has no duplicates. Switches are not
/// listed: nothing is placed on a switch, and whatever a switch does to
/// placement shows up in its links and their NICs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Changed {
    gpus: Vec<GpuId>,
    nics: Vec<NicId>,
    links: Vec<LinkId>,
}

impl Changed {
    /// The GPUs that changed, sorted.
    #[must_use]
    pub fn gpus(&self) -> &[GpuId] {
        &self.gpus
    }

    /// The NICs that changed, sorted.
    #[must_use]
    pub fn nics(&self) -> &[NicId] {
        &self.nics
    }

    /// The links that changed, sorted.
    #[must_use]
    pub fn links(&self) -> &[LinkId] {
        &self.links
    }

    /// Whether nothing changed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.gpus.is_empty() && self.nics.is_empty() && self.links.is_empty()
    }
}

/// The components whose effective state a record may have changed.
#[derive(Default)]
struct Scope {
    gpus: Vec<GpuId>,
    nics: Vec<NicId>,
    links: Vec<LinkId>,
    switches: Vec<SwitchId>,
}

/// The effective health of every GPU, NIC, link and switch of a topology.
///
/// See the [module documentation](self) for the rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HealthView {
    /// The latest record of every component that has one.
    records: BTreeMap<ComponentRef, HealthRecord>,

    // Each component's own state, by ID; planes by index into `planes`.
    own_gpu: Vec<State>,
    own_nic: Vec<State>,
    own_node: Vec<State>,
    own_link: Vec<State>,
    own_switch: Vec<State>,
    own_plane: Vec<State>,
    own_domain: Vec<State>,

    // Effective states, by ID.
    gpu: Vec<State>,
    nic: Vec<State>,
    link: Vec<State>,
    switch: Vec<State>,

    /// Every plane a NIC or switch is on, sorted.
    planes: Vec<PlaneId>,
    /// Per NIC: the index of its plane in `planes`.
    nic_plane: Vec<u32>,
    /// Per switch: the index of its plane in `planes`, or [`NO_PLANE`].
    switch_plane: Vec<u32>,
    /// Per plane index: the NICs on it, sorted.
    plane_nics: Rows<NicId>,
    /// Per plane index: the switches on it, sorted.
    plane_switches: Rows<SwitchId>,
    /// Per domain: every NIC in its subtree, sorted.
    domain_nics: Rows<NicId>,
    /// Per domain: every switch in its subtree, sorted.
    domain_switches: Rows<SwitchId>,
}

impl HealthView {
    /// Creates a view of `topology` with no records: every component is
    /// Placeable with no risk.
    #[must_use]
    pub fn new(topology: &Topology) -> Self {
        let mut planes: Vec<PlaneId> = topology
            .nics()
            .map(|nic| nic.plane())
            .chain(topology.switches().filter_map(|switch| switch.plane))
            .collect();
        planes.sort_unstable();
        planes.dedup();
        let plane_index = |plane: PlaneId| {
            let index = planes.binary_search(&plane).expect("the plane was listed");
            u32::try_from(index).expect("fewer than 2^32 planes")
        };

        let domain_count = topology.domain_count();
        let mut plane_nics = vec![Vec::new(); planes.len()];
        let mut domain_nics = vec![Vec::new(); domain_count];
        let mut nic_plane = Vec::with_capacity(topology.nic_count());
        for nic in topology.nics() {
            let plane = plane_index(nic.plane());
            nic_plane.push(plane);
            plane_nics[plane as usize].push(nic.id());
            for holder in holders(topology, nic.pcie_switch()) {
                domain_nics[holder.get() as usize].push(nic.id());
            }
        }

        let mut plane_switches = vec![Vec::new(); planes.len()];
        let mut domain_switches = vec![Vec::new(); domain_count];
        let mut switch_plane = Vec::with_capacity(topology.switch_count());
        for switch in topology.switches() {
            let plane = switch.plane.map_or(NO_PLANE, plane_index);
            switch_plane.push(plane);
            if plane != NO_PLANE {
                plane_switches[plane as usize].push(switch.id);
            }
            for holder in holders(topology, switch.domain) {
                domain_switches[holder.get() as usize].push(switch.id);
            }
        }

        Self {
            records: BTreeMap::new(),
            own_gpu: vec![CLEAR; topology.gpu_count()],
            own_nic: vec![CLEAR; topology.nic_count()],
            own_node: vec![CLEAR; topology.node_count()],
            own_link: vec![CLEAR; topology.link_count()],
            own_switch: vec![CLEAR; topology.switch_count()],
            own_plane: vec![CLEAR; planes.len()],
            own_domain: vec![CLEAR; domain_count],
            gpu: vec![CLEAR; topology.gpu_count()],
            nic: vec![CLEAR; topology.nic_count()],
            link: vec![CLEAR; topology.link_count()],
            switch: vec![CLEAR; topology.switch_count()],
            planes,
            nic_plane,
            switch_plane,
            plane_nics: Rows::new(plane_nics),
            plane_switches: Rows::new(plane_switches),
            domain_nics: Rows::new(domain_nics),
            domain_switches: Rows::new(domain_switches),
        }
    }

    /// Stores `record` in place of any earlier record of the same
    /// component and returns what changed as a result.
    ///
    /// A record of a component `topology` does not hold is dropped and
    /// nothing changes; use [`try_apply`](Self::try_apply) to be told. To
    /// clear a component, apply a Healthy record with no risk.
    ///
    /// `topology` must be the topology the view was created from.
    pub fn apply(&mut self, topology: &Topology, record: HealthRecord) -> Changed {
        self.try_apply(topology, record).unwrap_or_default()
    }

    /// Like [`apply`](Self::apply), but reports a record that cannot be
    /// stored.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::UnknownComponent`] if `topology` does not hold
    /// the record's component. A plane is held if a NIC or switch is on it.
    /// The view is left untouched.
    pub fn try_apply(
        &mut self,
        topology: &Topology,
        record: HealthRecord,
    ) -> Result<Changed, IndexError> {
        let component = record.component();
        let own = (record.placeability(), record.risk());
        let slot = self
            .own_slot(component)
            .ok_or_else(|| IndexError::UnknownComponent(component.to_string()))?;
        let unchanged = *slot == own;
        *slot = own;
        self.records.insert(component, record);
        if unchanged {
            // Only the reasons or the timestamp differ.
            return Ok(Changed::default());
        }

        let mut scope = Scope::default();
        match component {
            ComponentRef::Gpu(id) => scope.gpus.push(id),
            ComponentRef::Nic(id) => scope.nics.push(id),
            ComponentRef::Node(id) => {
                let node = topology.node(id).expect("the node has a state slot");
                scope.gpus.extend_from_slice(node.gpus());
                scope.nics.extend_from_slice(node.nics());
            }
            ComponentRef::Link(id) => scope.links.push(id),
            ComponentRef::Switch(id) => scope.switches.push(id),
            ComponentRef::Plane(id) => {
                let plane = self.plane_index(id).expect("the plane has a state slot");
                scope.nics.extend_from_slice(self.plane_nics.row(plane));
                scope
                    .switches
                    .extend_from_slice(self.plane_switches.row(plane));
            }
            ComponentRef::Domain(id) => {
                scope.gpus.extend_from_slice(topology.gpus_in(id));
                scope.nics.extend_from_slice(self.domain_nics.row(id.get()));
                scope
                    .switches
                    .extend_from_slice(self.domain_switches.row(id.get()));
            }
        }
        Ok(self.recompute(topology, scope))
    }

    /// The effective placeability and risk of a GPU.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not from the view's topology.
    #[must_use]
    #[track_caller]
    pub fn gpu(&self, id: GpuId) -> (Placeability, RiskScore) {
        *at(&self.gpu, id.get())
    }

    /// The effective placeability and risk of a NIC.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not from the view's topology.
    #[must_use]
    #[track_caller]
    pub fn nic(&self, id: NicId) -> (Placeability, RiskScore) {
        *at(&self.nic, id.get())
    }

    /// The effective placeability and risk of a link.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not from the view's topology.
    #[must_use]
    #[track_caller]
    pub fn link(&self, id: LinkId) -> (Placeability, RiskScore) {
        *at(&self.link, id.get())
    }

    /// The effective placeability and risk of a switch.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not from the view's topology.
    #[must_use]
    #[track_caller]
    pub fn switch(&self, id: SwitchId) -> (Placeability, RiskScore) {
        *at(&self.switch, id.get())
    }

    /// The stored records, in [`ComponentRef`] order.
    pub fn records(&self) -> impl Iterator<Item = &HealthRecord> + '_ {
        self.records.values()
    }

    /// The stored record of `component`, if it has one.
    #[must_use]
    pub fn record(&self, component: ComponentRef) -> Option<&HealthRecord> {
        self.records.get(&component)
    }

    fn plane_index(&self, plane: PlaneId) -> Option<u32> {
        // The index fits: `new` already converted every one of them.
        self.planes.binary_search(&plane).ok().map(|i| i as u32)
    }

    /// Where `component`'s own state is stored, if the topology holds it.
    fn own_slot(&mut self, component: ComponentRef) -> Option<&mut State> {
        match component {
            ComponentRef::Gpu(id) => self.own_gpu.get_mut(id.get() as usize),
            ComponentRef::Nic(id) => self.own_nic.get_mut(id.get() as usize),
            ComponentRef::Node(id) => self.own_node.get_mut(id.get() as usize),
            ComponentRef::Link(id) => self.own_link.get_mut(id.get() as usize),
            ComponentRef::Switch(id) => self.own_switch.get_mut(id.get() as usize),
            ComponentRef::Plane(id) => {
                let plane = self.plane_index(id)?;
                self.own_plane.get_mut(plane as usize)
            }
            ComponentRef::Domain(id) => self.own_domain.get_mut(id.get() as usize),
        }
    }

    /// The combined state of `domain` and all of its ancestors (rule 1).
    fn domain_state(&self, topology: &Topology, domain: DomainId) -> State {
        holders(topology, domain).fold(CLEAR, |state, holder| {
            worst(state, self.own_domain[holder.get() as usize])
        })
    }

    fn gpu_state(&self, topology: &Topology, id: GpuId) -> State {
        let gpu = topology.gpu(id).expect("the GPU is from this topology");
        let own = self.own_gpu[id.get() as usize];
        let node = self.own_node[gpu.node.get() as usize];
        worst(
            worst(own, node),
            self.domain_state(topology, gpu.pcie_switch),
        )
    }

    fn switch_state(&self, topology: &Topology, id: SwitchId) -> State {
        let switch = topology
            .switch(id)
            .expect("the switch is from this topology");
        let mut state = worst(
            self.own_switch[id.get() as usize],
            self.domain_state(topology, switch.domain),
        );
        let plane = self.switch_plane[id.get() as usize];
        if plane != NO_PLANE {
            state = worst(state, self.own_plane[plane as usize]);
        }
        state
    }

    /// Needs the effective state of the link's switches to be current.
    fn link_state(&self, topology: &Topology, id: LinkId) -> State {
        let link = topology.link(id).expect("the link is from this topology");
        let (mut placeability, risk) = self.own_link[id.get() as usize];
        let on_excluded_switch = [link.a(), link.b()]
            .into_iter()
            .any(|endpoint| match endpoint {
                Endpoint::Switch(switch) => {
                    self.switch[switch.get() as usize].0 == Placeability::Excluded
                }
                _ => false,
            });
        if on_excluded_switch {
            placeability = Placeability::Excluded;
        }
        (placeability, risk)
    }

    /// Needs the effective state of the NIC's links to be current.
    fn nic_state(&self, topology: &Topology, id: NicId) -> State {
        let nic = topology.nic(id).expect("the NIC is from this topology");
        let index = id.get() as usize;
        let mut state = worst(
            self.own_nic[index],
            self.own_node[nic.node().get() as usize],
        );
        state = worst(state, self.domain_state(topology, nic.pcie_switch()));
        state = worst(state, self.own_plane[self.nic_plane[index] as usize]);
        // Rules 5 and 6 in one: the NIC is no better than its best link.
        let best_link = topology
            .links_of(Endpoint::Nic(id))
            .iter()
            .map(|link| self.link[link.get() as usize].0)
            .min();
        if let Some(best_link) = best_link {
            state.0 = state.0.max(best_link);
        }
        state
    }

    /// Recomputes the effective state of everything in `scope` and of
    /// whatever depends on it, in dependency order: switches, then links,
    /// then NICs. GPUs depend on none of those.
    fn recompute(&mut self, topology: &Topology, scope: Scope) -> Changed {
        let Scope {
            gpus,
            mut nics,
            mut links,
            switches,
        } = scope;
        let mut changed = Changed::default();

        for switch in switches {
            let index = switch.get() as usize;
            let (old, new) = (self.switch[index], self.switch_state(topology, switch));
            self.switch[index] = new;
            let was_excluded = old.0 == Placeability::Excluded;
            if was_excluded != (new.0 == Placeability::Excluded) {
                links.extend_from_slice(topology.links_of(Endpoint::Switch(switch)));
            }
        }

        links.sort_unstable();
        links.dedup();
        for link in links {
            let index = link.get() as usize;
            let (old, new) = (self.link[index], self.link_state(topology, link));
            if old == new {
                continue;
            }
            self.link[index] = new;
            changed.links.push(link);
            if old.0 != new.0 {
                let link = topology.link(link).expect("the link is from this topology");
                for endpoint in [link.a(), link.b()] {
                    if let Endpoint::Nic(nic) = endpoint {
                        nics.push(nic);
                    }
                }
            }
        }

        nics.sort_unstable();
        nics.dedup();
        for nic in nics {
            let index = nic.get() as usize;
            let new = self.nic_state(topology, nic);
            if self.nic[index] != new {
                self.nic[index] = new;
                changed.nics.push(nic);
            }
        }

        // Every source of GPUs is a single sorted list.
        for gpu in gpus {
            let index = gpu.get() as usize;
            let new = self.gpu_state(topology, gpu);
            if self.gpu[index] != new {
                self.gpu[index] = new;
                changed.gpus.push(gpu);
            }
        }
        changed
    }
}

/// `domain` and its ancestors, at most one per level.
fn holders(topology: &Topology, domain: DomainId) -> impl Iterator<Item = DomainId> + '_ {
    TopologyLevel::ALL
        .into_iter()
        .filter_map(move |level| topology.ancestor(domain, level))
}
