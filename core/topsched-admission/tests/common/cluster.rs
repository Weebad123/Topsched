//! A cluster to run admission against: a real topology, allocations on
//! its GPUs, and the snapshot they make.

use std::collections::BTreeMap;
use std::sync::Arc;

use topsched_admission::{PendingEntry, QueueState, QuotaLedger, RunningEntry};
use topsched_index::{ClusterSnapshot, IndexConfig};
use topsched_model::allocation::{Allocation, AllocationState, RankAssignment};
use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, Epoch, GpuId, PlaneId, RailId, Revision, Timestamp, WorkloadId,
};
use topsched_model::reservation::{DomainClaim, Reservation, ReservationState};
use topsched_model::topology::{Endpoint, LinkKind, SwitchRole, TopologyLevel};
use topsched_topology::generators::{fat_tree, hgx_superpod, FatTreeParams, HgxSuperpodParams};
use topsched_topology::Topology;

use super::{at, ms};

/// A cluster and what is held and reserved on it.
#[derive(Clone)]
pub struct Cluster {
    pub topology: Arc<Topology>,
    pub allocations: BTreeMap<AllocationId, Allocation>,
    pub reservations: Vec<Reservation>,
    pub records: Vec<HealthRecord>,
}

impl Cluster {
    pub fn on(topology: Topology) -> Self {
        Self {
            topology: Arc::new(topology),
            allocations: BTreeMap::new(),
            reservations: Vec::new(),
            records: Vec::new(),
        }
    }

    /// An HGX SuperPOD of `sus` units of `nodes_per_su` nodes of 8
    /// H100s. A unit is a Leaf-level domain and a node its own NVLink
    /// domain; GPU `g` is on node `g / 8`, and node `n` in unit
    /// `n / nodes_per_su`.
    pub fn hgx(sus: u32, nodes_per_su: u32) -> Self {
        let params = HgxSuperpodParams {
            num_sus: sus,
            nodes_per_su,
            ..HgxSuperpodParams::default()
        };
        Self::on(hgx_superpod::generate(&params).unwrap())
    }

    /// As [`hgx`](Self::hgx), with one more unit, `b200-unit`, of one
    /// node of 4 B200s: GPUs `8 × sus × nodes_per_su ..` and 3 more.
    pub fn hgx_with_b200(sus: u32, nodes_per_su: u32) -> Self {
        let params = HgxSuperpodParams {
            num_sus: sus,
            nodes_per_su,
            ..HgxSuperpodParams::default()
        };
        let mut b = hgx_superpod::builder(&params).unwrap();
        let none = BTreeMap::new;
        // The generator's first domain is the site.
        let site = DomainId::new(0);
        let unit = b.add_domain(TopologyLevel::Leaf, Some(site), "b200-unit", none());
        let nvlink = b.add_domain(TopologyLevel::NvlinkDomain, Some(unit), "b200-nvl", none());
        let node_domain = b.add_domain(TopologyLevel::Node, Some(nvlink), "b200-node", none());
        let pcie = b.add_domain(
            TopologyLevel::PcieSwitch,
            Some(node_domain),
            "b200-pcie",
            none(),
        );
        let node = b.add_node(node_domain);
        let spec = GpuSpec::new(GpuModel::B200, 196_608, 14_400_000, false).unwrap();
        for _ in 0..4 {
            b.add_gpu(node, spec.clone(), nvlink, pcie, 0);
        }
        // A node needs a NIC, and a NIC a leaf switch to hang off. On a
        // plane of its own, the switch needs no spines.
        let plane = PlaneId::new(8);
        let nic = b.add_nic(node, RailId::new(0), plane, pcie, 0, 400_000);
        let leaf = b.add_switch(SwitchRole::Leaf, Some(plane), unit);
        b.add_link(
            Endpoint::Nic(nic),
            Endpoint::Switch(leaf),
            LinkKind::Infiniband,
            400_000,
            10_000,
        );
        Self::on(b.build().expect("the two-model cluster is valid"))
    }

    /// A fat tree of 4 pods (SpineGroup) of 2 edges (Leaf) of 2 nodes,
    /// each node its own NVLink domain of `gpus_per_node` H100s.
    pub fn fat_tree(gpus_per_node: u32) -> Self {
        let params = FatTreeParams {
            gpus_per_node,
            ..FatTreeParams::default()
        };
        Self::on(fat_tree::generate(&params).unwrap())
    }

    pub fn snapshot(&self) -> ClusterSnapshot {
        ClusterSnapshot::from_parts(
            Arc::clone(&self.topology),
            Arc::new(IndexConfig::default()),
            Revision::ZERO,
            self.records.clone(),
            self.allocations.values().cloned(),
            self.reservations.clone(),
        )
        .unwrap()
    }

    pub fn root(&self) -> DomainId {
        self.topology.root()
    }

    pub fn domains(&self, level: TopologyLevel) -> Vec<DomainId> {
        self.topology.domains_at(level).to_vec()
    }

    pub fn leaves(&self) -> Vec<DomainId> {
        self.domains(TopologyLevel::Leaf)
    }

    pub fn nvlinks(&self) -> Vec<DomainId> {
        self.domains(TopologyLevel::NvlinkDomain)
    }

    /// The GPUs inside `domain`, in ID order.
    pub fn gpus_in(&self, domain: DomainId) -> Vec<u32> {
        let mut gpus: Vec<u32> = self
            .topology
            .gpus_in(domain)
            .iter()
            .map(|gpu| gpu.get())
            .collect();
        gpus.sort_unstable();
        gpus
    }

    /// The GPUs no allocation holds, in ID order.
    pub fn free_gpus(&self) -> Vec<u32> {
        let mut held = vec![false; self.topology.gpu_count()];
        for allocation in self.allocations.values() {
            for gpu in allocation.gpus() {
                held[gpu.get() as usize] = true;
            }
        }
        (0..held.len() as u32)
            .filter(|&gpu| !held[gpu as usize])
            .collect()
    }

    /// Gives workload `workload` a running allocation `alloc-<workload>`
    /// on `gpus`.
    pub fn hold(&mut self, workload: &str, gpus: &[u32]) -> AllocationId {
        let id: AllocationId = format!("alloc-{workload}").parse().unwrap();
        let ranks = (0u32..)
            .zip(gpus)
            .map(|(rank, &gpu)| RankAssignment {
                rank,
                role: "worker".into(),
                gpu: GpuId::new(gpu),
                nic: None,
            })
            .collect();
        let allocation = Allocation::new(
            id.clone(),
            workload.parse().unwrap(),
            Attempt::ZERO,
            Epoch::ZERO,
            ranks,
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            AllocationState::Running,
        )
        .unwrap();
        assert!(
            self.allocations.insert(id.clone(), allocation).is_none(),
            "{workload} is already held"
        );
        id
    }

    /// Ends the allocation of `workload`.
    pub fn release(&mut self, workload: &WorkloadId) {
        let id: AllocationId = format!("alloc-{workload}").parse().unwrap();
        assert!(
            self.allocations.remove(&id).is_some(),
            "{workload} holds nothing"
        );
    }

    /// Takes `gpu` out of service.
    pub fn quarantine(&mut self, gpu: u32) {
        self.records.push(HealthRecord::new(
            ComponentRef::Gpu(GpuId::new(gpu)),
            HealthState::Quarantined,
            RiskScore::MIN,
            Vec::new(),
            Timestamp::from_millis(0),
        ));
    }

    /// Adds an active reservation of `gpus` GPUs in `domain` for
    /// `workload`, made at `created_ms`, expected to start at `start_ms`
    /// and lapsing at `expires_ms`.
    pub fn reserve(
        &mut self,
        id: &str,
        workload: &str,
        domain: DomainId,
        gpus: u32,
        (created_ms, start_ms, expires_ms): (u64, u64, u64),
    ) -> Reservation {
        let reservation = Reservation::new(
            id.parse().unwrap(),
            workload.parse().unwrap(),
            vec![DomainClaim::new(domain, gpus).unwrap()],
            at(created_ms),
            at(start_ms),
            at(expires_ms),
            ReservationState::Active,
        )
        .unwrap();
        self.reservations.push(reservation.clone());
        reservation
    }
}

/// Starts `entry` on `gpus` at `now_ms`, `borrowed` of them beyond its
/// queue's guarantee: an allocation in the cluster, a running entry in
/// the state and a charge in the ledger. Returns the running entry.
pub fn start_on(
    cluster: &mut Cluster,
    state: &mut QueueState,
    ledger: &mut QuotaLedger,
    entry: &PendingEntry,
    gpus: &[u32],
    borrowed: u32,
    now_ms: u64,
) -> RunningEntry {
    start_with(
        cluster,
        state,
        ledger,
        entry,
        gpus,
        borrowed,
        now_ms,
        |_| {},
    )
}

/// As [`start_on`], with the running entry changed by `tweak` before it
/// is recorded.
#[allow(clippy::too_many_arguments)]
pub fn start_with(
    cluster: &mut Cluster,
    state: &mut QueueState,
    ledger: &mut QuotaLedger,
    entry: &PendingEntry,
    gpus: &[u32],
    borrowed: u32,
    now_ms: u64,
    tweak: impl FnOnce(&mut RunningEntry),
) -> RunningEntry {
    assert_eq!(gpus.len() as u32, entry.gpus, "{}", entry.workload);
    let allocation = cluster.hold(entry.workload.as_str(), gpus);
    let model = cluster
        .topology
        .gpu(GpuId::new(gpus[0]))
        .unwrap()
        .spec
        .model()
        .clone();
    let mut running = RunningEntry::starting(
        entry,
        allocation,
        model.clone(),
        entry.gpus,
        borrowed,
        ms(0),
        at(now_ms),
    );
    tweak(&mut running);
    state.submit(entry.clone()).unwrap();
    state.start(&entry.workload, running.clone()).unwrap();
    ledger.charge(&entry.queue, &model, entry.gpus).unwrap();
    running
}
