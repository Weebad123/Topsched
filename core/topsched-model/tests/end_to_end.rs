//! End-to-end tests: the whole crate working together.
//!
//! These tests build a small cluster, submit workloads to it as JSON,
//! admit them against a queue, place them with a deliberately naive placer
//! written here, and drive the results through their life cycles. Every
//! module of the crate takes part, and everything is finally written to
//! JSON and read back.
//!
//! The cluster: one site, plane, spine group and leaf; two NVLink domains
//! of eight H100s each; four nodes of four GPUs and one NIC each.
//!
//! ```text
//! NVLink domain 4: node 0 = GPUs 0-3    node 1 = GPUs 4-7
//! NVLink domain 5: node 2 = GPUs 8-11   node 3 = GPUs 12-15
//! ```
//!
//! GPU 5 is quarantined and GPU 6 is suspect.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::json;

use topsched_model::allocation::{
    BandwidthReservation, IsolationClaim, PartitionClaim, RankAssignment,
};
use topsched_model::constraints::{GpuSelector, IsolationLevel};
use topsched_model::gpu::{GpuSlice, MigProfile};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability, RiskScore};
use topsched_model::prelude::*;
use topsched_model::reasons::{Reason, ReasonTrail};
use topsched_model::reservation::{BackfillWindow, DomainClaim, ReservationState};
use topsched_model::tenancy::{PriorityClass, Project, Queue, Quota, Tenant};
use topsched_model::topology::{
    Domain, Endpoint, Gpu, Link, LinkKind, Nic, Node, Switch, SwitchRole, NO_OVERSUBSCRIPTION_BP,
};
use topsched_model::workload::WorkloadKind;

// ---------------------------------------------------------------------------
// The cluster
// ---------------------------------------------------------------------------

const GPUS_PER_NODE: u32 = 4;
const NODES: u32 = 4;
const NVLINK_DOMAINS: [u32; 2] = [4, 5];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Cluster {
    domains: Vec<Domain>,
    nodes: Vec<Node>,
    gpus: Vec<Gpu>,
    nics: Vec<Nic>,
    switches: Vec<Switch>,
    links: Vec<Link>,
    health: Vec<HealthRecord>,
}

impl Cluster {
    fn build() -> Result<Self> {
        let domain = |id: u32, level, parent: Option<u32>, name: &str| {
            let labels: BTreeMap<String, String> = if level == TopologyLevel::Leaf {
                [("rack".to_owned(), "r1".to_owned())].into()
            } else {
                BTreeMap::new()
            };
            Domain::new(
                DomainId::new(id),
                level,
                parent.map(DomainId::new),
                name,
                labels,
            )
        };
        let mut domains = vec![
            domain(0, TopologyLevel::Site, None, "dc-1")?,
            domain(1, TopologyLevel::Plane, Some(0), "plane-a")?,
            domain(2, TopologyLevel::SpineGroup, Some(1), "spines-1")?,
            domain(3, TopologyLevel::Leaf, Some(2), "leaf-1")?,
            domain(4, TopologyLevel::NvlinkDomain, Some(3), "nvl-1")?,
            domain(5, TopologyLevel::NvlinkDomain, Some(3), "nvl-2")?,
        ];
        let (mut nodes, mut gpus, mut nics, mut links) = (vec![], vec![], vec![], vec![]);
        let spec = GpuSpec::new(GpuModel::H100Sxm, 81_559, 900_000, true)?;

        for n in 0..NODES {
            let (node_domain, pcie_domain) = (6 + n, 10 + n);
            domains.push(domain(
                node_domain,
                TopologyLevel::Node,
                Some(NVLINK_DOMAINS[(n / 2) as usize]),
                &format!("node-{n}"),
            )?);
            domains.push(domain(
                pcie_domain,
                TopologyLevel::PcieSwitch,
                Some(node_domain),
                &format!("pcie-{n}"),
            )?);

            let node_gpus: Vec<GpuId> = (n * GPUS_PER_NODE..(n + 1) * GPUS_PER_NODE)
                .map(GpuId::new)
                .collect();
            for &id in &node_gpus {
                gpus.push(Gpu {
                    id,
                    node: NodeId::new(n),
                    spec: spec.clone(),
                    nvlink_domain: DomainId::new(NVLINK_DOMAINS[(n / 2) as usize]),
                    pcie_switch: DomainId::new(pcie_domain),
                    numa_node: 0,
                });
            }
            nics.push(Nic::new(
                NicId::new(n),
                NodeId::new(n),
                RailId::new(0),
                PlaneId::new(0),
                DomainId::new(pcie_domain),
                0,
                400_000,
            )?);
            links.push(Link::new(
                LinkId::new(n),
                Endpoint::Nic(NicId::new(n)),
                Endpoint::Switch(SwitchId::new(0)),
                LinkKind::Infiniband,
                400_000,
                NO_OVERSUBSCRIPTION_BP,
            )?);
            // Listed backwards on purpose: Node::new must sort them.
            nodes.push(Node::new(
                NodeId::new(n),
                DomainId::new(node_domain),
                node_gpus.into_iter().rev().collect(),
                vec![NicId::new(n)],
            )?);
        }

        let since = Timestamp::from_millis(500);
        let health = vec![
            HealthRecord::new(
                ComponentRef::Gpu(GpuId::new(5)),
                HealthState::Quarantined,
                RiskScore::new(900)?,
                vec!["xid-79".into(), "ecc-uncorrectable".into()],
                since,
            ),
            HealthRecord::new(
                ComponentRef::Gpu(GpuId::new(6)),
                HealthState::Suspect,
                RiskScore::new(300)?,
                vec!["ecc-correctable".into()],
                since,
            ),
        ];
        let switches = vec![Switch {
            id: SwitchId::new(0),
            role: SwitchRole::Leaf,
            plane: Some(PlaneId::new(0)),
            domain: DomainId::new(3),
        }];
        Ok(Self {
            domains,
            nodes,
            gpus,
            nics,
            switches,
            links,
            health,
        })
    }

    fn domain(&self, id: DomainId) -> &Domain {
        self.domains
            .iter()
            .find(|d| d.id() == id)
            .expect("domain exists")
    }

    fn placeability(&self, component: ComponentRef) -> Placeability {
        self.health
            .iter()
            .find(|record| record.component() == component)
            .map_or(Placeability::Placeable, HealthRecord::placeability)
    }

    /// Returns every unhealthy component to service.
    fn repair_everything(&mut self) {
        self.health.clear();
    }
}

// ---------------------------------------------------------------------------
// Tenancy and submission
// ---------------------------------------------------------------------------

fn queue(h100_limit: u32) -> Queue {
    let quota = Quota::new(
        [(GpuModel::H100Sxm, 8)].into(),
        [(GpuModel::H100Sxm, h100_limit)].into(),
    )
    .unwrap();
    Queue::new(
        "gpu-queue".parse().unwrap(),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        100,
        quota,
        vec!["low".parse().unwrap(), "high".parse().unwrap()],
        Some("ml".into()),
    )
    .unwrap()
}

/// A training job as a user would submit it: `replicas` workers of
/// `tp` GPUs, tensor-parallel within a worker and data-parallel across.
fn training_submission(id: &str, tp: u32, replicas: u32) -> serde_json::Value {
    json!({
        "id": id,
        "tenant": "acme",
        "project": "research",
        "queue": "gpu-queue",
        "priority_class": "high",
        "kind": "training",
        "role_sets": [{
            "name": "worker",
            "replicas": replicas,
            "gpus_per_replica": tp,
            "shape": {"tp": tp, "pp": 1, "dp": replicas, "ep": 1, "cp": 1},
        }],
        "constraints": {
            "gpu": {"model": "h100-sxm"},
            "require_domains": [{"by-label": {"level": "leaf", "key": "rack", "value": "r1"}}],
            "isolation": "exclusive-nvlink-domain",
        },
        "spares": {"spares_per_gpus": [1, 8]},
        "lifecycle": {"preemptible": true, "checkpoint_grace": 60_000, "expected_runtime": 3_000},
        "submitted_at": 1_000,
    })
}

/// What an admission layer would check, using only this crate's types.
fn admit(queue: &Queue, workload: &Workload) -> std::result::Result<(), Reason> {
    assert_eq!(workload.queue(), queue.id());
    assert_eq!(workload.tenant(), queue.tenant());
    assert_eq!(workload.project(), queue.project());
    assert!(queue.allows(workload.priority_class()));

    let total = workload.total_gpus();
    let wanted = total + workload.spares().spares_for(total);
    let limit = queue.quota().limit_for(&GpuModel::H100Sxm);
    if wanted > limit {
        return Err(Reason::new(ReasonCode::QuotaExceeded)
            .with_detail(format!("wants {wanted} GPUs, limit is {limit}")));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// A naive placer
// ---------------------------------------------------------------------------

/// Places each NVLink group of the workload in the first NVLink domain with
/// room, using only healthy GPUs that match the constraints.
fn place(
    cluster: &Cluster,
    workload: &Workload,
    allocation_id: &str,
) -> std::result::Result<Allocation, ReasonTrail> {
    let mut trail = ReasonTrail::new();
    let mut free: BTreeMap<DomainId, Vec<GpuId>> = BTreeMap::new();
    for gpu in &cluster.gpus {
        free.entry(gpu.nvlink_domain).or_default();
        if !workload.constraints().gpu().matches(&gpu.spec) {
            trail.push(Reason::new(ReasonCode::ConstraintUnsatisfiable));
        } else if cluster.placeability(ComponentRef::Gpu(gpu.id)) != Placeability::Placeable {
            trail.push(
                Reason::new(ReasonCode::HealthExcluded)
                    .at_level(TopologyLevel::NvlinkDomain)
                    .in_domain(gpu.nvlink_domain),
            );
        } else {
            free.get_mut(&gpu.nvlink_domain).unwrap().push(gpu.id);
        }
    }

    let role = &workload.role_sets()[0];
    let group = role
        .shape()
        .map_or(role.gpus_per_replica(), |s| s.nvlink_group_size()) as usize;
    let groups = workload.total_gpus() as usize / group;

    let mut placed: Vec<(DomainId, Vec<GpuId>)> = Vec::new();
    for _ in 0..groups {
        let Some((&domain, gpus)) = free.iter_mut().find(|(_, gpus)| gpus.len() >= group) else {
            for (&domain, gpus) in &free {
                trail.push(
                    Reason::new(ReasonCode::NoNvlinkDomainFits)
                        .at_level(TopologyLevel::NvlinkDomain)
                        .in_domain(domain)
                        .with_detail(format!("needs {group}, has {}", gpus.len())),
                );
            }
            trail.push(Reason::new(ReasonCode::InsufficientCapacity));
            return Err(trail);
        };
        placed.push((domain, gpus.drain(..group).collect()));
    }

    let spares_needed = workload.spares().spares_for(workload.total_gpus()) as usize;
    let spares: Vec<GpuId> = free
        .values()
        .flatten()
        .copied()
        .take(spares_needed)
        .collect();
    if spares.len() < spares_needed {
        trail.push(Reason::new(ReasonCode::InsufficientCapacity).with_detail("no room for spares"));
        return Err(trail);
    }

    let nic_of = |gpu: GpuId| cluster.nodes[(gpu.get() / GPUS_PER_NODE) as usize].nics()[0];
    let ranks: Vec<RankAssignment> = placed
        .iter()
        .flat_map(|(_, gpus)| gpus)
        .zip(0u32..)
        .map(|(&gpu, rank)| RankAssignment {
            rank,
            role: role.name().to_owned(),
            gpu,
            nic: Some(nic_of(gpu)),
        })
        .collect();
    let partitions = placed
        .iter()
        .map(|(domain, gpus)| PartitionClaim::new(*domain, gpus.clone()).unwrap())
        .collect();
    let nics: BTreeSet<NicId> = ranks.iter().filter_map(|r| r.nic).collect();
    let bandwidth = nics
        .into_iter()
        .map(|nic| BandwidthReservation::new(LinkId::new(nic.get()), 100_000).unwrap())
        .collect();

    Ok(Allocation::new(
        allocation_id.parse().unwrap(),
        workload.id().clone(),
        Attempt::new(1),
        Epoch::new(1),
        ranks,
        partitions,
        Some(IsolationClaim::IbPartition { pkey: 0x8001 }),
        bandwidth,
        spares,
        AllocationState::Committed,
    )
    .expect("the placer builds consistent allocations"))
}

fn ids(gpus: &[u32]) -> Vec<GpuId> {
    gpus.iter().copied().map(GpuId::new).collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn the_cluster_is_structurally_sound() {
    let cluster = Cluster::build().unwrap();
    assert_eq!(cluster.gpus.len(), 16);
    assert_eq!(cluster.domains.len(), 14);

    // Every domain's parent is exactly one level wider, and walking up
    // from any domain ends at the site.
    for domain in &cluster.domains {
        match domain.parent() {
            None => assert_eq!(domain.level(), TopologyLevel::Site),
            Some(parent) => {
                assert_eq!(
                    Some(cluster.domain(parent).level()),
                    domain.level().parent_level()
                );
            }
        }
        let mut current = domain;
        let mut steps = 0;
        while let Some(parent) = current.parent() {
            current = cluster.domain(parent);
            steps += 1;
        }
        assert_eq!(current.id(), DomainId::new(0));
        let depth = TopologyLevel::ALL
            .iter()
            .position(|l| *l == domain.level())
            .unwrap();
        assert_eq!(
            steps,
            depth,
            "{} is {depth} levels below the site",
            domain.name()
        );
    }

    // Nodes and GPUs agree with each other, and node lists are sorted.
    for node in &cluster.nodes {
        assert!(node.gpus().windows(2).all(|w| w[0] < w[1]));
        assert_eq!(cluster.domain(node.domain()).level(), TopologyLevel::Node);
        for gpu in node.gpus() {
            let gpu = &cluster.gpus[gpu.get() as usize];
            assert_eq!(gpu.node, node.id());
            assert_eq!(
                cluster.domain(gpu.nvlink_domain).level(),
                TopologyLevel::NvlinkDomain
            );
            assert_eq!(
                cluster.domain(gpu.pcie_switch).parent(),
                Some(node.domain())
            );
        }
        // The node's NIC reaches the leaf switch over exactly one link.
        let nic = Endpoint::Nic(node.nics()[0]);
        let uplinks: Vec<&Link> = cluster.links.iter().filter(|l| l.touches(nic)).collect();
        assert_eq!(uplinks.len(), 1);
        assert!(uplinks[0].touches(Endpoint::Switch(cluster.switches[0].id)));
    }

    // Health: two GPUs are not freely placeable.
    let placeable = cluster
        .gpus
        .iter()
        .filter(|g| cluster.placeability(ComponentRef::Gpu(g.id)) == Placeability::Placeable)
        .count();
    assert_eq!(placeable, 14);
    assert_eq!(
        cluster.placeability(ComponentRef::Gpu(GpuId::new(5))),
        Placeability::Excluded
    );
    assert_eq!(
        cluster.placeability(ComponentRef::Gpu(GpuId::new(6))),
        Placeability::Avoid
    );
    assert_eq!(cluster.health[0].reasons(), ["ecc-uncorrectable", "xid-79"]);
}

#[test]
fn a_training_job_goes_from_submission_to_release() {
    let cluster = Cluster::build().unwrap();
    let queue = queue(12);

    // Submission: JSON in, validated workload out.
    let workload: Workload =
        serde_json::from_value(training_submission("train-llm", 4, 2)).unwrap();
    assert_eq!(workload.kind(), WorkloadKind::Training);
    assert_eq!(workload.total_gpus(), 8);
    assert_eq!(workload.spares().spares_for(8), 1);
    assert_eq!(
        workload.constraints().isolation(),
        IsolationLevel::ExclusiveNvlinkDomain
    );
    let shape = workload.role_sets()[0].shape().unwrap();
    assert_eq!((shape.world_size(), shape.nvlink_group_size()), (8, 4));

    // Admission: 8 GPUs plus 1 spare fit the limit of 12.
    admit(&queue, &workload).unwrap();

    // Placement.
    let mut allocation = place(&cluster, &workload, "alloc-1").unwrap();
    assert_eq!(allocation.workload(), workload.id());
    assert_eq!(allocation.ranks().len() as u32, workload.total_gpus());
    // The first group fills node 0. Domain 4 then has only GPUs 4 and 7
    // left (5 and 6 are unhealthy), so the second group goes to domain 5.
    assert_eq!(allocation.rank_gpus(), ids(&[0, 1, 2, 3, 8, 9, 10, 11]));
    assert_eq!(allocation.spares(), ids(&[4]));
    assert_eq!(allocation.gpus(), ids(&[0, 1, 2, 3, 4, 8, 9, 10, 11]));
    assert_eq!(
        allocation.partitions(),
        [
            PartitionClaim::new(DomainId::new(4), ids(&[0, 1, 2, 3])).unwrap(),
            PartitionClaim::new(DomainId::new(5), ids(&[8, 9, 10, 11])).unwrap(),
        ]
    );
    let links: Vec<u32> = allocation
        .bandwidth()
        .iter()
        .map(|b| b.link().get())
        .collect();
    assert_eq!(links, [0, 2]);

    // The placement honours the workload and the cluster.
    for gpu in allocation.gpus() {
        let gpu = &cluster.gpus[gpu.get() as usize];
        assert!(workload.constraints().gpu().matches(&gpu.spec));
        assert_eq!(
            cluster.placeability(ComponentRef::Gpu(gpu.id)),
            Placeability::Placeable
        );
    }
    for group in allocation
        .rank_gpus()
        .chunks(shape.nvlink_group_size() as usize)
    {
        let domains: BTreeSet<DomainId> = group
            .iter()
            .map(|g| cluster.gpus[g.get() as usize].nvlink_domain)
            .collect();
        assert_eq!(
            domains.len(),
            1,
            "an NVLink group must sit in one NVLink domain"
        );
    }

    // Life cycle.
    use AllocationState::*;
    assert!(
        allocation.transition_to(Running).is_err(),
        "cannot skip the fabric"
    );
    for next in [FabricReady, Bound, Running, Releasing, Released] {
        allocation.transition_to(next).unwrap();
    }
    assert!(allocation.state().is_terminal());
    assert!(matches!(
        allocation.transition_to(Committed),
        Err(ModelError::InvalidTransition { .. })
    ));
}

#[test]
fn a_job_over_quota_is_refused_with_a_reason() {
    let workload: Workload =
        serde_json::from_value(training_submission("train-big", 8, 2)).unwrap();
    assert_eq!(workload.total_gpus(), 16);

    let reason = admit(&queue(12), &workload).unwrap_err();
    assert_eq!(reason.code.as_str(), "QUOTA_EXCEEDED");
    assert_eq!(reason.detail, "wants 18 GPUs, limit is 12");
    assert!(admit(&queue(18), &workload).is_ok());
}

#[test]
fn a_job_that_does_not_fit_is_explained_reserved_and_backfilled() {
    let mut cluster = Cluster::build().unwrap();
    let queue = queue(32);
    let now = Timestamp::from_millis(1_000);

    // Two groups of eight need both NVLink domains whole, but domain 4 has
    // two unhealthy GPUs.
    // It asks for no spares: on this cluster 16 GPUs leave room for none.
    let mut submission = training_submission("train-big", 8, 2);
    submission.as_object_mut().unwrap().remove("spares");
    let big: Workload = serde_json::from_value(submission).unwrap();
    admit(&queue, &big).unwrap();
    let trail = place(&cluster, &big, "alloc-big").unwrap_err();

    let summary: Vec<_> = trail
        .reasons()
        .iter()
        .map(|r| (r.code.as_str(), r.domain.map(DomainId::get), r.count))
        .collect();
    assert_eq!(
        summary,
        [
            ("HEALTH_EXCLUDED", Some(4), 2),
            ("NO_NVLINK_DOMAIN_FITS", Some(4), 1),
            ("NO_NVLINK_DOMAIN_FITS", Some(5), 1),
            ("INSUFFICIENT_CAPACITY", None, 1),
        ]
    );
    let top = trail.top(1);
    assert_eq!((top[0].code, top[0].count), (ReasonCode::HealthExcluded, 2));
    assert_eq!(trail.reasons()[1].detail, "needs 8, has 6");

    // Hold both domains for it until the repair is expected to be done.
    let claims = NVLINK_DOMAINS
        .iter()
        .map(|&d| DomainClaim::new(DomainId::new(d), 8))
        .collect::<Result<Vec<_>>>()
        .unwrap();
    let expected_start = now.checked_add(DurationMs::from_millis(4_000)).unwrap();
    let mut reservation = Reservation::new(
        "hold-big".parse().unwrap(),
        big.id().clone(),
        claims,
        now,
        expected_start,
        Timestamp::from_millis(9_000),
        ReservationState::Active,
    )
    .unwrap();
    assert_eq!(reservation.total_gpus(), big.total_gpus());
    assert!(reservation.is_active_at(now));

    // A second hold on domain 5 would compete; one elsewhere would not.
    let other_hold = |domain: u32| {
        Reservation::new(
            "hold-other".parse().unwrap(),
            "other-job".parse().unwrap(),
            vec![DomainClaim::new(DomainId::new(domain), 1).unwrap()],
            now,
            now,
            Timestamp::from_millis(2_000),
            ReservationState::Active,
        )
        .unwrap()
    };
    assert!(reservation.overlaps(&other_hold(5)));
    assert!(!reservation.overlaps(&other_hold(3)));

    // Meanwhile domain 5 is idle until the expected start: a small job
    // that will be gone in time may run there.
    let window = BackfillWindow {
        domain: DomainId::new(5),
        free_until: reservation.expected_start(),
        gpus: 8,
    };
    let small: Workload = serde_json::from_value(training_submission("train-small", 4, 2)).unwrap();
    let runtime = small.lifecycle().expected_runtime().unwrap();
    assert_eq!(runtime, DurationMs::from_millis(3_000));
    assert!(window.admits(runtime, now, small.total_gpus()));
    assert!(!window.admits(DurationMs::from_millis(4_001), now, small.total_gpus()));
    assert!(!window.admits(runtime, now, big.total_gpus()));
    // Started too late, the same job no longer fits.
    assert!(!window.admits(runtime, Timestamp::from_millis(2_001), small.total_gpus()));

    // The reservation cannot be expired early.
    assert!(reservation.expire(expected_start).is_err());
    assert_eq!(reservation.state(), ReservationState::Active);

    // After the repair the big job fits, and uses its reservation.
    cluster.repair_everything();
    let allocation = place(&cluster, &big, "alloc-big").unwrap();
    assert_eq!(allocation.rank_gpus(), ids(&(0..16).collect::<Vec<_>>()));
    assert!(allocation.spares().is_empty());
    reservation.consume().unwrap();
    assert_eq!(reservation.state(), ReservationState::Consumed);
    assert!(!reservation.is_active_at(expected_start));
    assert!(reservation.cancel().is_err());
}

#[test]
fn spares_are_part_of_what_must_fit() {
    // 16 rank GPUs leave nothing for the 2 spares the policy asks for.
    let mut cluster = Cluster::build().unwrap();
    cluster.repair_everything();
    let big: Workload = serde_json::from_value(training_submission("train-big", 8, 2)).unwrap();
    assert_eq!(big.spares().spares_for(big.total_gpus()), 2);

    let trail = place(&cluster, &big, "alloc-big").unwrap_err();
    assert_eq!(trail.len(), 1);
    assert_eq!(trail.reasons()[0].code, ReasonCode::InsufficientCapacity);
    assert_eq!(trail.reasons()[0].detail, "no room for spares");

    // Without a spare policy the same job fits exactly.
    let mut submission = training_submission("train-big", 8, 2);
    submission.as_object_mut().unwrap().remove("spares");
    let no_spares: Workload = serde_json::from_value(submission).unwrap();
    let allocation = place(&cluster, &no_spares, "alloc-big").unwrap();
    assert_eq!(allocation.gpus().len(), 16);
    assert!(allocation.spares().is_empty());
    // Asking for spares is part of the spec, so the hash differs.
    assert_ne!(no_spares.spec_hash(), big.spec_hash());
}

#[test]
fn inference_replicas_on_mig_slices() {
    let cluster = Cluster::build().unwrap();
    let submission = |isolation: &str| {
        json!({
            "id": "serve-llm",
            "tenant": "acme",
            "project": "research",
            "queue": "gpu-queue",
            "priority_class": "low",
            "kind": "inference",
            "role_sets": [{
                "name": "replica",
                "replicas": 3,
                "gpus_per_replica": 1,
                "shape": {"tp": 1, "pp": 1, "dp": 1, "ep": 1, "cp": 1},
            }],
            "constraints": {
                "gpu": {"min-memory": {"mib": 40_000}},
                "slice": {"mig": {"name": "3g.40gb", "compute_slices": 3, "memory_mib": 40_000}},
                "isolation": isolation,
                "spread_across": "node",
            },
            "submitted_at": 2_000,
        })
    };

    let workload: Workload = serde_json::from_value(submission("shared")).unwrap();
    assert_eq!(workload.total_gpus(), 3);
    assert!(workload.role_sets()[0].shape().unwrap().is_single_gpu());
    assert_eq!(workload.spares().spares_for(3), 0);
    assert_eq!(
        workload.constraints().spread_across(),
        Some(TopologyLevel::Node)
    );

    // The slice fits the cluster's GPUs, and the selector accepts them.
    let GpuSlice::Mig(profile) = workload.constraints().slice() else {
        panic!("expected a MIG slice");
    };
    assert_eq!(profile, &MigProfile::new("3g.40gb", 3, 40_000).unwrap());
    for gpu in &cluster.gpus {
        assert!(profile.fits_in(&gpu.spec));
        assert!(workload.constraints().gpu().matches(&gpu.spec));
    }
    assert!(!GpuSelector::MinMemory { mib: 90_000 }.matches(&cluster.gpus[0].spec));

    // A slice shares its GPU, so it cannot ask for the node to itself.
    let err = serde_json::from_value::<Workload>(submission("exclusive-node")).unwrap_err();
    assert!(err.to_string().contains("conflicting constraints"), "{err}");

    // Inference reads the shape per replica: the same shape on a training
    // job of three GPUs is wrong.
    let mut as_training = submission("shared");
    as_training["kind"] = json!("training");
    let err = serde_json::from_value::<Workload>(as_training).unwrap_err();
    assert!(err.to_string().contains("invalid shape"), "{err}");
}

/// Everything a scheduler would persist.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Snapshot {
    cluster: Cluster,
    tenant: Tenant,
    project: Project,
    priority_classes: Vec<PriorityClass>,
    queue: Queue,
    workloads: Vec<Workload>,
    allocations: Vec<Allocation>,
    reservations: Vec<Reservation>,
    pending: ReasonTrail,
    revision: Revision,
}

fn snapshot() -> Snapshot {
    let cluster = Cluster::build().unwrap();
    let small: Workload = serde_json::from_value(training_submission("train-llm", 4, 2)).unwrap();
    let big: Workload = serde_json::from_value(training_submission("train-big", 8, 2)).unwrap();
    let mut allocation = place(&cluster, &small, "alloc-1").unwrap();
    allocation
        .transition_to(AllocationState::FabricReady)
        .unwrap();
    let pending = place(&cluster, &big, "alloc-big").unwrap_err();
    let reservation = Reservation::new(
        "hold-big".parse().unwrap(),
        big.id().clone(),
        vec![
            DomainClaim::new(DomainId::new(5), 8).unwrap(),
            DomainClaim::new(DomainId::new(4), 8).unwrap(),
        ],
        Timestamp::from_millis(1_000),
        Timestamp::from_millis(5_000),
        Timestamp::from_millis(9_000),
        ReservationState::Active,
    )
    .unwrap();
    let class = |name: &str, value, preemptible, can_preempt| PriorityClass {
        name: name.parse().unwrap(),
        value,
        preemptible,
        can_preempt,
    };
    Snapshot {
        cluster,
        tenant: Tenant {
            id: "acme".parse().unwrap(),
            display_name: "Acme Corp.".into(),
        },
        project: Project {
            id: "research".parse().unwrap(),
            tenant: "acme".parse().unwrap(),
        },
        priority_classes: vec![
            class("high", 1_000, false, true),
            class("low", 10, true, false),
        ],
        queue: queue(32),
        workloads: vec![small, big],
        allocations: vec![allocation],
        reservations: vec![reservation],
        pending,
        revision: Revision::new(42),
    }
}

#[test]
fn the_whole_state_survives_a_json_round_trip() {
    let original = snapshot();
    let text = serde_json::to_string_pretty(&original).unwrap();
    let restored: Snapshot = serde_json::from_str(&text).unwrap();
    assert_eq!(restored, original);

    // Writing it again gives the same bytes: the encoding is canonical.
    assert_eq!(serde_json::to_string_pretty(&restored).unwrap(), text);

    // Derived values agree too.
    for (a, b) in original.workloads.iter().zip(&restored.workloads) {
        assert_eq!(a.spec_hash(), b.spec_hash());
        assert_eq!(a.total_gpus(), b.total_gpus());
    }
    assert_eq!(
        restored.allocations[0].state(),
        AllocationState::FabricReady
    );
    assert_eq!(
        restored.allocations[0].gpus(),
        original.allocations[0].gpus()
    );
    assert_eq!(restored.reservations[0].total_gpus(), 16);
    assert_eq!(restored.pending.top(1)[0].code, ReasonCode::HealthExcluded);
}

#[test]
fn building_the_state_twice_gives_identical_bytes() {
    let first = serde_json::to_vec(&snapshot()).unwrap();
    let second = serde_json::to_vec(&snapshot()).unwrap();
    assert_eq!(first, second);
}

#[test]
fn a_corrupted_snapshot_is_rejected_wherever_the_damage_is() {
    let good = serde_json::to_value(snapshot()).unwrap();
    assert!(serde_json::from_value::<Snapshot>(good.clone()).is_ok());

    let damage: Vec<(&str, &str, serde_json::Value)> = vec![
        // ids
        ("tenant id", "/tenant/id", json!("Acme")),
        ("queue cohort", "/queue/cohort", json!("ML Research")),
        (
            "priority class name",
            "/priority_classes/0/name",
            json!("high!"),
        ),
        (
            "numeric id out of range",
            "/cluster/gpus/0/id",
            json!(4_294_967_296_u64),
        ),
        (
            "rail id out of range",
            "/cluster/nics/0/rail",
            json!(65_536),
        ),
        // gpu
        (
            "gpu without memory",
            "/cluster/gpus/3/spec/memory_mib",
            json!(0),
        ),
        (
            "unknown gpu model",
            "/cluster/gpus/3/spec/model",
            json!("h100"),
        ),
        // health
        ("risk out of range", "/cluster/health/0/risk", json!(1_001)),
        (
            "unknown health state",
            "/cluster/health/0/state",
            json!("broken"),
        ),
        // topology
        ("site with a parent", "/cluster/domains/0/parent", json!(1)),
        (
            "leaf without a parent",
            "/cluster/domains/3/parent",
            json!(null),
        ),
        (
            "node lists a gpu twice",
            "/cluster/nodes/0/gpus",
            json!([0, 1, 1, 3]),
        ),
        (
            "nic without bandwidth",
            "/cluster/nics/1/bandwidth_mbps",
            json!(0),
        ),
        ("link to itself", "/cluster/links/0/b", json!({"nic": 0})),
        (
            "undersubscribed link",
            "/cluster/links/0/oversubscription_bp",
            json!(9_999),
        ),
        // tenancy
        (
            "weight out of range",
            "/queue/fair_share_weight",
            json!(10_001),
        ),
        (
            "guarantee above limit",
            "/queue/quota/guaranteed/0/gpus",
            json!(33),
        ),
        (
            "queue without classes",
            "/queue/allowed_priority_classes",
            json!([]),
        ),
        // shape and workload
        (
            "zero parallelism",
            "/workloads/0/role_sets/0/shape/tp",
            json!(0),
        ),
        (
            "ep not dividing dp",
            "/workloads/0/role_sets/0/shape/ep",
            json!(3),
        ),
        (
            "shape disagreeing with replicas",
            "/workloads/0/role_sets/0/replicas",
            json!(5),
        ),
        (
            "workload without role sets",
            "/workloads/1/role_sets",
            json!([]),
        ),
        (
            "unknown workload kind",
            "/workloads/0/kind",
            json!("service"),
        ),
        // constraints
        (
            "required and forbidden",
            "/workloads/0/constraints/forbid_domains",
            json!([{"by-label": {"level": "leaf", "key": "rack", "value": "r1"}}]),
        ),
        (
            "mig with exclusive isolation",
            "/workloads/0/constraints/slice",
            json!({"mig": {"name": "1g.10gb", "compute_slices": 1, "memory_mib": 9_728}}),
        ),
        (
            "zero spare ratio",
            "/workloads/0/spares/spares_per_gpus",
            json!([1, 0]),
        ),
        (
            "min replicas above max",
            "/workloads/0/lifecycle",
            json!({"min_replicas": 2, "max_replicas": 1}),
        ),
        // reasons
        (
            "unknown reason code",
            "/pending/0/code",
            json!("OUT_OF_LUCK"),
        ),
        // allocation
        ("duplicate rank", "/allocations/0/ranks/1/rank", json!(0)),
        ("rank gap", "/allocations/0/ranks/7/rank", json!(9)),
        ("gpu on two ranks", "/allocations/0/ranks/1/gpu", json!(0)),
        (
            "spare that is a rank gpu",
            "/allocations/0/spares",
            json!([3]),
        ),
        (
            "partition gpu with no rank",
            "/allocations/0/partitions/0/gpus",
            json!([0, 1, 2, 15]),
        ),
        (
            "zero bandwidth",
            "/allocations/0/bandwidth/0/mbps",
            json!(0),
        ),
        (
            "unknown allocation state",
            "/allocations/0/state",
            json!("ready"),
        ),
        // reservation
        (
            "reservation without claims",
            "/reservations/0/claims",
            json!([]),
        ),
        (
            "claim without gpus",
            "/reservations/0/claims/0/gpus",
            json!(0),
        ),
        (
            "claims on one domain twice",
            "/reservations/0/claims/1/domain",
            json!(4),
        ),
        (
            "start before creation",
            "/reservations/0/expected_start",
            json!(999),
        ),
        (
            "expiry not after start",
            "/reservations/0/expires_at",
            json!(5_000),
        ),
    ];

    for (what, pointer, value) in &damage {
        let mut doc = good.clone();
        *doc.pointer_mut(pointer)
            .unwrap_or_else(|| panic!("no {pointer} in the snapshot")) = value.clone();
        assert!(
            serde_json::from_value::<Snapshot>(doc).is_err(),
            "accepted: {what}"
        );
    }
    // Every module with rules is represented.
    assert_eq!(damage.len(), 40);
}

#[test]
fn every_failure_is_a_model_error_with_a_useful_message() {
    let failures: Vec<(ModelError, &str)> = vec![
        (
            "Bad Name".parse::<WorkloadId>().unwrap_err(),
            "invalid WorkloadId",
        ),
        (
            GpuSpec::new(GpuModel::B200, 0, 0, false).unwrap_err(),
            "invalid quantity for memory_mib",
        ),
        (
            ParallelismShape::new(1, 1, 6, 4, 1).unwrap_err(),
            "invalid shape",
        ),
        (
            serde_json::from_value::<Workload>(training_submission("w", 4, 2))
                .unwrap()
                .role_sets()[0]
                .validate_for(WorkloadKind::Inference)
                .unwrap_err(),
            "invalid shape",
        ),
        (
            AllocationState::Running
                .transition(AllocationState::Bound)
                .unwrap_err(),
            "invalid transition from running to bound",
        ),
        (
            Node::new(NodeId::new(0), DomainId::new(0), ids(&[1, 1]), vec![]).unwrap_err(),
            "duplicate GpuId: 1",
        ),
        (
            Domain::new(
                DomainId::new(1),
                TopologyLevel::Leaf,
                None,
                "x",
                BTreeMap::new(),
            )
            .unwrap_err(),
            "inconsistent model",
        ),
        (
            "NOPE".parse::<ReasonCode>().unwrap_err(),
            "invalid ReasonCode",
        ),
    ];
    for (err, expected) in failures {
        let message = err.to_string();
        assert!(
            message.contains(expected),
            "{message:?} should mention {expected:?}"
        );
        // Usable as a boxed std error by the crates above this one.
        let boxed: Box<dyn std::error::Error + Send + Sync> = Box::new(err);
        assert_eq!(boxed.to_string(), message);
    }
}
