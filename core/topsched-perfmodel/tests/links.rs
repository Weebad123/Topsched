//! Path classification and bottleneck bandwidth, on hand-checked paths.

mod common;

use common::mini;
use topsched_model::ids::GpuId;
use topsched_perfmodel::calibration::TierParams;
use topsched_perfmodel::links::PathClass;
use topsched_perfmodel::{PerfContext, PerfError, PerfParams, Tier};
use topsched_topology::generators::{fat_tree, hgx_superpod, FatTreeParams, HgxSuperpodParams};

fn ctx() -> PerfContext {
    PerfContext::new(&mini(), PerfParams::default()).unwrap()
}

fn path(ctx: &PerfContext, a: u32, b: u32) -> PathClass {
    ctx.path(GpuId::new(a), GpuId::new(b)).unwrap()
}

fn class(tier: Tier, hops: u8, bandwidth_mbps: u64, oversubscription_bp: u32) -> PathClass {
    PathClass {
        tier,
        hops,
        bandwidth_mbps,
        oversubscription_bp,
    }
}

#[test]
fn nvlink_takes_the_smaller_nvlink_bandwidth() {
    let ctx = ctx();
    assert_eq!(path(&ctx, 0, 1), class(Tier::Nvlink, 0, 7_200_000, 10_000));
    assert_eq!(path(&ctx, 2, 3), class(Tier::Nvlink, 0, 3_600_000, 10_000));
}

#[test]
fn a_gpu_to_itself_is_nvlink_at_its_own_bandwidth() {
    let ctx = ctx();
    assert_eq!(path(&ctx, 0, 0), class(Tier::Nvlink, 0, 7_200_000, 10_000));
    assert_eq!(path(&ctx, 3, 3), class(Tier::Nvlink, 0, 3_600_000, 10_000));
}

#[test]
fn leaf_takes_the_smaller_nic_bandwidth() {
    let ctx = ctx();
    // Nodes 0 and 1 share leaf L0: one hop, no oversubscription.
    assert_eq!(path(&ctx, 0, 2), class(Tier::Leaf, 1, 400_000, 10_000));
    assert_eq!(path(&ctx, 1, 3), class(Tier::Leaf, 1, 400_000, 10_000));
}

#[test]
fn spine_divides_by_the_worst_leaf_uplink() {
    let ctx = ctx();
    // L0–S0–L1: 3 hops. Worst uplink of L0 or L1 is L0–S0 at 15 000 bp:
    // 400 000 × 10 000 / 15 000 = 266 666.
    assert_eq!(path(&ctx, 0, 4), class(Tier::Spine, 3, 266_666, 15_000));
    assert_eq!(path(&ctx, 5, 3), class(Tier::Spine, 3, 266_666, 15_000));
}

#[test]
fn core_also_counts_the_spines_uplinks() {
    let ctx = ctx();
    // L1–S0–C0–S1–L2: 5 hops. L1's spine S0 has the 20 000 bp core link:
    // 400 000 × 10 000 / 20 000 = 200 000.
    assert_eq!(path(&ctx, 4, 6), class(Tier::Core, 5, 200_000, 20_000));
    // GPU 7's NIC is 200 000, so the pair's NIC bottleneck is 200 000,
    // halved by the same 20 000 bp: 100 000.
    assert_eq!(path(&ctx, 0, 7), class(Tier::Core, 5, 100_000, 20_000));
    assert_eq!(path(&ctx, 7, 5), class(Tier::Core, 5, 100_000, 20_000));
}

#[test]
fn path_is_symmetric() {
    let ctx = ctx();
    for a in 0..8 {
        for b in 0..8 {
            assert_eq!(path(&ctx, a, b), path(&ctx, b, a), "{a} {b}");
        }
    }
}

#[test]
fn hops_agree_with_the_topology() {
    let topology = mini();
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    for a in 0..10 {
        for b in 0..10 {
            let (ga, gb) = (GpuId::new(a), GpuId::new(b));
            let ours = ctx.path(ga, gb).ok().map(|p| p.hops);
            assert_eq!(ours, topology.network_hops(ga, gb), "{a} {b}");
        }
    }
}

#[test]
fn different_planes_are_unreachable() {
    let ctx = ctx();
    let (a, b) = (GpuId::new(0), GpuId::new(8));
    assert_eq!(ctx.path(a, b), Err(PerfError::Unreachable { a, b }));
    // Same NVLink domain still works off-fabric.
    assert_eq!(path(&ctx, 8, 9).tier, Tier::Nvlink);
}

#[test]
fn foreign_gpus_are_unreachable() {
    let ctx = ctx();
    let (a, b) = (GpuId::new(0), GpuId::new(1_000));
    assert_eq!(ctx.path(a, b), Err(PerfError::Unreachable { a, b }));
    assert_eq!(ctx.path(b, a), Err(PerfError::Unreachable { a: b, b: a }));
}

#[test]
fn oversubscribed_only_beyond_leaf() {
    let ctx = ctx();
    assert!(!path(&ctx, 0, 2).is_oversubscribed());
    assert!(path(&ctx, 0, 4).is_oversubscribed());
    assert!(path(&ctx, 4, 6).is_oversubscribed());
}

#[test]
fn fat_tree_tiers_and_oversubscription() {
    // k = 4, one GPU per node, every fabric link 20 000 bp. Two hosts per
    // edge switch, two edges per pod.
    let mut params = FatTreeParams::default();
    params.fabric.oversubscription_bp = 20_000;
    let topology = fat_tree::generate(&params).unwrap();
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    assert_eq!(path(&ctx, 0, 1), class(Tier::Leaf, 1, 400_000, 10_000));
    assert_eq!(path(&ctx, 0, 2), class(Tier::Spine, 3, 200_000, 20_000));
    assert_eq!(path(&ctx, 0, 4), class(Tier::Core, 5, 200_000, 20_000));
}

#[test]
fn hgx_rails_reach_within_and_across_units() {
    let params = HgxSuperpodParams {
        num_sus: 2,
        nodes_per_su: 2,
        ..HgxSuperpodParams::default()
    };
    let topology = hgx_superpod::generate(&params).unwrap();
    let ctx = PerfContext::new(&topology, PerfParams::default()).unwrap();
    assert_eq!(path(&ctx, 0, 7), class(Tier::Nvlink, 0, 7_200_000, 10_000));
    assert_eq!(path(&ctx, 0, 8), class(Tier::Leaf, 1, 400_000, 10_000));
    assert_eq!(path(&ctx, 0, 16), class(Tier::Spine, 3, 400_000, 10_000));
    // GPU 0 has rails 0 and 1 on its PCIe switch; GPU 13 (local 5) has
    // rails 4 and 5. No shared plane.
    assert!(ctx.path(GpuId::new(0), GpuId::new(13)).is_err());
}

#[test]
fn context_refuses_invalid_params() {
    let mut params = PerfParams::default();
    params.tiers.insert(
        Tier::Leaf,
        TierParams {
            alpha_ns: 0,
            efficiency_bp: 9_000,
        },
    );
    assert!(matches!(
        PerfContext::new(&mini(), params),
        Err(PerfError::InvalidParams(_))
    ));
}
