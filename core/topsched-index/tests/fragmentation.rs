//! Fragmentation: placeable capacity, largest gangs and the report.

mod common;

use topsched_index::fragmentation::{
    fragmentation_bp, largest_placeable_gang, placeable, report, REPORT_GROUP_SIZES, REPORT_LEVELS,
};
use topsched_index::{CapacityIndex, FragmentationReport, HealthView, Occupancy};
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthState, Placeability};
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::topology::TopologyLevel;
use topsched_topology::Topology;

use common::{alloc, mixed, nvl72_racks, record, small_clusters};

use GpuModel::{Gb200, H100Sxm, B200};
use TopologyLevel::{Leaf, Node, NvlinkDomain, PcieSwitch, Plane, Site, SpineGroup};

fn fresh(topology: &Topology) -> (HealthView, CapacityIndex) {
    let health = HealthView::new(topology);
    let capacity = CapacityIndex::new(topology, &health);
    (health, capacity)
}

fn take(topology: &Topology, capacity: &mut CapacityIndex, gpus: &[GpuId]) {
    for &gpu in gpus {
        capacity
            .occupy(topology, gpu, Occupancy::Rank(alloc("job")))
            .unwrap();
    }
}

/// Whether `domain` is `ancestor` or below it, by walking parent pointers.
fn inside(topology: &Topology, ancestor: DomainId, domain: DomainId) -> bool {
    let mut at = Some(domain);
    while let Some(id) = at {
        if id == ancestor {
            return true;
        }
        at = topology.domain(id).unwrap().parent();
    }
    false
}

/// [`placeable`] by its definition, from single GPUs: no counters, no
/// aggregates and no pruning.
fn placeable_by_definition(
    topology: &Topology,
    health: &HealthView,
    capacity: &CapacityIndex,
    domain: DomainId,
    model: &GpuModel,
    group_size: u32,
) -> u32 {
    if group_size == 0 {
        return 0;
    }
    let free_in = |holder: DomainId| {
        topology
            .gpus()
            .filter(|gpu| {
                inside(topology, holder, gpu.pcie_switch)
                    && inside(topology, domain, gpu.pcie_switch)
                    && gpu.spec.model() == model
                    && capacity.occupancy(gpu.id).is_free()
                    && health.gpu(gpu.id).0 != Placeability::Excluded
            })
            .count() as u32
    };
    if topology.domain(domain).unwrap().level() >= NvlinkDomain {
        return free_in(domain) / group_size * group_size;
    }
    topology
        .domains()
        .filter(|d| d.level() == NvlinkDomain && inside(topology, domain, d.id()))
        .map(|d| free_in(d.id()) / group_size * group_size)
        .sum()
}

// ---- The measured tests ----

/// Racks of 72 with 0, 10, 20, … 70 GPUs taken: every number worked out
/// by hand.
#[test]
fn fragmentation_of_a_partly_used_nvl72_cluster_is_measured_exactly() {
    let topology = nvl72_racks();
    let (_, mut capacity) = fresh(&topology);
    let site = topology.root();
    let su = topology.domains_at(Leaf)[0];
    let racks = topology.domains_at(NvlinkDomain).to_vec();
    assert_eq!(racks.len(), 8);
    for (r, &rack) in racks.iter().enumerate() {
        take(&topology, &mut capacity, &topology.gpus_in(rack)[..r * 10]);
    }
    // Free per rack: 72 62 52 42 32 22 12 2, 296 in all.
    let free: Vec<u32> = racks.iter().map(|&r| capacity.free(r, &Gb200)).collect();
    assert_eq!(free, [72, 62, 52, 42, 32, 22, 12, 2]);
    assert_eq!(capacity.free(site, &Gb200), 296);

    // (group size, placeable per rack, their sum, site-level fragmentation)
    let expected: [(u32, [u32; 8], u32, u32); 4] = [
        (1, [72, 62, 52, 42, 32, 22, 12, 2], 296, 0),
        (4, [72, 60, 52, 40, 32, 20, 12, 0], 288, 270), // 8 of 296 stranded
        (8, [72, 56, 48, 40, 32, 16, 8, 0], 272, 810),  // 24 of 296
        (72, [72, 0, 0, 0, 0, 0, 0, 0], 72, 7567),      // 224 of 296
    ];
    for (group, per_rack, sum, site_bp) in expected {
        let measured: Vec<u32> = racks
            .iter()
            .map(|&rack| placeable(&topology, &capacity, rack, &Gb200, group))
            .collect();
        let frag = |level| fragmentation_bp(&topology, &capacity, level, &Gb200, group);
        println!(
            "group {group:>2}: placeable per rack {measured:?}, cluster {}, \
             fragmentation site {} bp, rack {} bp",
            placeable(&topology, &capacity, site, &Gb200, group),
            frag(Site),
            frag(NvlinkDomain),
        );
        assert_eq!(measured, per_rack, "group {group}");
        assert_eq!(placeable(&topology, &capacity, site, &Gb200, group), sum);
        assert_eq!(placeable(&topology, &capacity, su, &Gb200, group), sum);
        let gang = |level| largest_placeable_gang(&topology, &capacity, level, &Gb200, group);
        assert_eq!(gang(Site), (site, sum));
        assert_eq!(gang(Leaf), (su, sum));
        assert_eq!(gang(NvlinkDomain), (racks[0], 72), "the untouched rack");
        assert_eq!(frag(Site), site_bp);
        assert_eq!(frag(Leaf), site_bp, "one scalable unit holds everything");
        assert_eq!(frag(NvlinkDomain), 7567, "the best rack holds 72 of 296");
    }

    // One GPU out of the last whole rack: no group of 72 fits anywhere.
    take(&topology, &mut capacity, &topology.gpus_in(racks[0])[..1]);
    assert_eq!(capacity.free(site, &Gb200), 295);
    assert_eq!(placeable(&topology, &capacity, site, &Gb200, 72), 0);
    assert_eq!(
        largest_placeable_gang(&topology, &capacity, NvlinkDomain, &Gb200, 72),
        (racks[0], 0),
        "nothing placeable: the first domain, with a count of zero"
    );
    assert_eq!(
        fragmentation_bp(&topology, &capacity, Site, &Gb200, 72),
        10_000
    );
    // Groups of 8: rack 0 now gives 64, so 264 of 295; 31 stranded.
    assert_eq!(placeable(&topology, &capacity, site, &Gb200, 8), 264);
    assert_eq!(
        fragmentation_bp(&topology, &capacity, Site, &Gb200, 8),
        1050
    );
    // The best single rack for 8s is still rack 0, by 64 to 56.
    assert_eq!(
        largest_placeable_gang(&topology, &capacity, NvlinkDomain, &Gb200, 8),
        (racks[0], 64)
    );
}

/// On every cluster shape, with scattered occupancy and failures, every
/// answer equals the definition worked out from single GPUs. The run is
/// counted, printed, and must find no mismatch.
#[test]
fn fragmentation_matches_its_definition_on_every_cluster() {
    let mut clusters = small_clusters();
    clusters.push(("nvl72_racks", nvl72_racks()));
    let (mut compared, mut mismatches) = (0u64, Vec::new());

    for (name, topology) in &clusters {
        let mut health = HealthView::new(topology);
        let mut capacity = CapacityIndex::new(topology, &health);
        // Take about 4 GPUs in 10 and fail about 1 in 20, by a fixed
        // pseudo-random sequence.
        let mut seed = 0x9e37_79b9_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        for gpu in topology.gpus() {
            if next() % 10 < 4 {
                take(topology, &mut capacity, &[gpu.id]);
            }
            if next() % 20 == 0 {
                let failed = record(ComponentRef::Gpu(gpu.id), HealthState::Quarantined, 1);
                let changed = health.apply(topology, failed);
                capacity.on_health_changed(topology, &health, &changed);
            }
        }

        let mut models = capacity.models().to_vec();
        models.push(GpuModel::other("not-in-this-cluster").unwrap());
        let by_definition = |domain, model: &GpuModel, group| {
            placeable_by_definition(topology, &health, &capacity, domain, model, group)
        };
        for model in &models {
            let total = by_definition(topology.root(), model, 1);
            for group in [0, 1, 2, 3, 4, 5, 8, 16, 72] {
                for domain in topology.domains() {
                    let got = placeable(topology, &capacity, domain.id(), model, group);
                    let want = by_definition(domain.id(), model, group);
                    compared += 1;
                    if got != want {
                        mismatches.push(format!(
                            "{name}: placeable({}, {model}, {group}) = {got}, want {want}",
                            domain.id()
                        ));
                    }
                }
                for level in TopologyLevel::ALL {
                    let want_gang = topology
                        .domains_at(level)
                        .iter()
                        .map(|&d| (d, by_definition(d, model, group)))
                        // The most GPUs; of equals, the lowest ID.
                        .min_by_key(|&(d, gang)| (std::cmp::Reverse(gang), d))
                        .unwrap_or((topology.root(), 0));
                    let want_bp = match total {
                        0 => 0,
                        _ => {
                            let stranded = u64::from(total - want_gang.1);
                            (stranded * 10_000 / u64::from(total)) as u32
                        }
                    };
                    let got_gang = largest_placeable_gang(topology, &capacity, level, model, group);
                    let got_bp = fragmentation_bp(topology, &capacity, level, model, group);
                    compared += 2;
                    if got_gang != want_gang {
                        mismatches.push(format!(
                            "{name}: largest gang at {level:?} of {model} in {group}s = \
                             {got_gang:?}, want {want_gang:?}"
                        ));
                    }
                    if got_bp != want_bp {
                        mismatches.push(format!(
                            "{name}: fragmentation at {level:?} of {model} in {group}s = \
                             {got_bp}, want {want_bp}"
                        ));
                    }
                }
            }
        }
        let model = &capacity.models()[0];
        println!(
            "{name}: {} of {} {model} free; fragmentation for groups of 4: \
             site {} bp, NVLink domain {} bp",
            capacity.free(topology.root(), model),
            capacity.total(topology.root(), model),
            fragmentation_bp(topology, &capacity, Site, model, 4),
            fragmentation_bp(topology, &capacity, NvlinkDomain, model, 4),
        );
    }
    println!(
        "fragmentation: {} clusters, {compared} answers compared, {} mismatches",
        clusters.len(),
        mismatches.len()
    );
    assert_eq!(mismatches.len(), 0, "first: {:?}", mismatches.first());
    assert!(compared > 10_000, "the comparison really ran");
}

// ---- Scenarios ----

#[test]
fn a_group_size_of_one_is_free_and_zero_forms_no_group() {
    let m = mixed();
    let (_, mut capacity) = fresh(&m.topology);
    take(&m.topology, &mut capacity, &[m.gpus[0][0], m.gpus[2][1]]);
    for domain in m.topology.domains() {
        for model in [H100Sxm, B200, Gb200] {
            assert_eq!(
                placeable(&m.topology, &capacity, domain.id(), &model, 1),
                capacity.free(domain.id(), &model)
            );
            assert_eq!(placeable(&m.topology, &capacity, domain.id(), &model, 0), 0);
        }
    }
}

#[test]
fn groups_do_not_span_nvlink_domains() {
    let m = mixed();
    let (_, mut capacity) = fresh(&m.topology);
    // Leaf 0 has two NVLink domains of 4 H100s. Take one GPU from each.
    take(&m.topology, &mut capacity, &[m.gpus[0][0], m.gpus[1][3]]);
    assert_eq!(capacity.free(m.leaves[0], &H100Sxm), 6);
    let leaf = |group| placeable(&m.topology, &capacity, m.leaves[0], &H100Sxm, group);
    assert_eq!(leaf(2), 4, "3 free in each: one pair each");
    assert_eq!(leaf(3), 6);
    assert_eq!(leaf(4), 0, "6 are free, but no 4 share NVLink");
    assert_eq!(
        fragmentation_bp(&m.topology, &capacity, Site, &H100Sxm, 4),
        10_000
    );
}

#[test]
fn a_model_is_judged_on_its_own_gpus_not_on_the_all_model_aggregate() {
    let m = mixed();
    let (_, capacity) = fresh(&m.topology);
    // NVLink domain 2 has 8 free GPUs, but 4 B200s and 4 GB200s.
    assert_eq!(capacity.max_free_in_nvlink_domain(m.site), 8);
    assert_eq!(placeable(&m.topology, &capacity, m.site, &B200, 4), 4);
    assert_eq!(placeable(&m.topology, &capacity, m.site, &B200, 8), 0);
    assert_eq!(placeable(&m.topology, &capacity, m.site, &Gb200, 3), 3);
    assert_eq!(
        placeable(&m.topology, &capacity, m.site, &GpuModel::B300, 1),
        0
    );
}

#[test]
fn domains_inside_an_nvlink_domain_round_their_own_free_gpus() {
    let m = mixed();
    let (_, mut capacity) = fresh(&m.topology);
    take(&m.topology, &mut capacity, &[m.gpus[0][0]]);
    let at = |domain, group| placeable(&m.topology, &capacity, domain, &H100Sxm, group);
    assert_eq!(at(m.node_domains[0], 2), 2, "3 free");
    assert_eq!(at(m.node_domains[0], 3), 3);
    assert_eq!(at(m.pcie[0][0], 2), 0, "1 free");
    assert_eq!(at(m.pcie[0][1], 2), 2);
    assert_eq!(
        largest_placeable_gang(&m.topology, &capacity, Node, &H100Sxm, 4),
        (m.node_domains[1], 4)
    );
    assert_eq!(
        largest_placeable_gang(&m.topology, &capacity, PcieSwitch, &H100Sxm, 2),
        (m.pcie[0][1], 2)
    );
}

#[test]
fn excluded_gpus_are_not_placeable_and_avoid_gpus_are() {
    let m = mixed();
    let (mut health, mut capacity) = fresh(&m.topology);
    let mut set = |component, state| {
        let changed = health.apply(&m.topology, record(component, state, 1));
        capacity.on_health_changed(&m.topology, &health, &changed);
    };
    set(ComponentRef::Gpu(m.gpus[0][0]), HealthState::Suspect);
    set(ComponentRef::Node(m.nodes[1]), HealthState::Quarantined);
    assert_eq!(
        placeable(&m.topology, &capacity, m.leaves[0], &H100Sxm, 4),
        4
    );
    assert_eq!(
        largest_placeable_gang(&m.topology, &capacity, NvlinkDomain, &H100Sxm, 4),
        (m.nvlinks[0], 4)
    );
}

#[test]
fn the_largest_gang_prefers_the_lowest_id_among_equals() {
    let m = mixed();
    let (_, mut capacity) = fresh(&m.topology);
    let gang = |capacity: &CapacityIndex, level| {
        largest_placeable_gang(&m.topology, capacity, level, &H100Sxm, 4)
    };
    assert_eq!(gang(&capacity, NvlinkDomain), (m.nvlinks[0], 4));
    assert_eq!(gang(&capacity, Leaf), (m.leaves[0], 8));
    take(&m.topology, &mut capacity, &[m.gpus[0][0]]);
    assert_eq!(gang(&capacity, NvlinkDomain), (m.nvlinks[1], 4));
    // A level the topology skips, and one that holds no domains at all.
    assert_eq!(gang(&capacity, Plane), (m.site, 0));
    assert_eq!(gang(&capacity, TopologyLevel::Gpu), (m.site, 0));
}

#[test]
fn a_cluster_with_nothing_free_is_not_fragmented() {
    let m = mixed();
    let (_, mut capacity) = fresh(&m.topology);
    let all: Vec<GpuId> = m.topology.gpus().map(|gpu| gpu.id).collect();
    take(&m.topology, &mut capacity, &all);
    for level in REPORT_LEVELS {
        assert_eq!(
            fragmentation_bp(&m.topology, &capacity, level, &H100Sxm, 4),
            0
        );
    }
}

#[test]
fn the_report_covers_every_present_level_and_group_size() {
    let m = mixed();
    let (_, mut capacity) = fresh(&m.topology);
    take(&m.topology, &mut capacity, &[m.gpus[0][0]]);
    let found = report(&m.topology, &capacity, &H100Sxm);
    assert_eq!(found.model, H100Sxm);
    assert_eq!(found.total_free, 7);

    // The fixture has no Plane-level domain; the other four levels do.
    let levels = [Site, SpineGroup, Leaf, NvlinkDomain];
    assert_eq!(found.entries.len(), levels.len() * REPORT_GROUP_SIZES.len());
    let mut entries = found.entries.iter();
    for level in levels {
        for group in REPORT_GROUP_SIZES {
            let entry = entries.next().unwrap();
            assert_eq!((entry.level, entry.group_size), (level, group));
            assert_eq!(
                (entry.domain, entry.largest_gang),
                largest_placeable_gang(&m.topology, &capacity, level, &H100Sxm, group)
            );
            assert_eq!(
                entry.fragmentation_bp,
                fragmentation_bp(&m.topology, &capacity, level, &H100Sxm, group)
            );
        }
    }
    assert!(found.entry(Plane, 1).is_none());
    let site4 = found.entry(Site, 4).unwrap();
    assert_eq!((site4.domain, site4.largest_gang), (m.site, 4));
    assert_eq!(site4.fragmentation_bp, 4285, "3 of 7 stranded");
    let nvl1 = found.entry(NvlinkDomain, 1).unwrap();
    assert_eq!((nvl1.domain, nvl1.largest_gang), (m.nvlinks[1], 4));
    assert_eq!(found.entry(Site, 72).unwrap().fragmentation_bp, 10_000);

    let json = serde_json::to_string(&found).unwrap();
    assert_eq!(
        serde_json::from_str::<FragmentationReport>(&json).unwrap(),
        found
    );
}
